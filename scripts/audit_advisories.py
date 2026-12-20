import argparse
import http.client
import json
import re
import sys
import time
import tomllib
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from urllib.parse import quote

from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, ConfigDict

ROOT = Path(__file__).resolve().parent.parent
EXCEPTIONS = "scripts/advisory_exceptions.toml"
LOCKS = {
    "main": "uv.lock",
    "sidecar-mlx": "sidecar/uv.lock",
    "sidecar-paddle": "sidecar/paddle/uv.lock",
    "sidecar-vllm": "sidecar/vllm/uv.lock",
    "sidecar-search": "sidecar/search/uv.lock",
}
SEVERITIES = ("CRITICAL", "HIGH", "MODERATE", "LOW", "UNRATED")
NO_FIX = "no fix listed"
_HOST = "api.osv.dev"
_ECOSYSTEM = "PyPI"
_BATCH = 500
_TIMEOUT_S = 40.0
_WORKERS = 8
_SUMMARY_LIMIT = 100
_ATTEMPTS = 3
_BACKOFF_S = 1.0
_RETRY_STATUSES = frozenset(
    {
        HTTPStatus.TOO_MANY_REQUESTS,
        HTTPStatus.INTERNAL_SERVER_ERROR,
        HTTPStatus.BAD_GATEWAY,
        HTTPStatus.SERVICE_UNAVAILABLE,
        HTTPStatus.GATEWAY_TIMEOUT,
    }
)

type Fetch = Callable[[str, bytes | None], bytes]
type Span = tuple[str, str | None, str | None]


@dataclass(frozen=True, slots=True, order=True)
class Pin:
    name: str
    version: str


@dataclass(frozen=True, slots=True)
class Inventory:
    pins: Mapping[Pin, tuple[str, ...]]
    unchecked: Mapping[Pin, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class Advisory:
    ids: tuple[str, ...]
    severity: str
    fixed: tuple[str, ...]
    summary: str
    spans: tuple[Span, ...] = ()
    versions: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Finding:
    pin: Pin
    sources: tuple[str, ...]
    advisories: tuple[Advisory, ...]


@dataclass(frozen=True, slots=True)
class AdvisoryException:
    pin: Pin
    advisory_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class Waived:
    exception: AdvisoryException
    sources: tuple[str, ...]
    advisories: tuple[Advisory, ...]


@dataclass(frozen=True, slots=True)
class ExceptionProblem:
    pin: Pin
    advisory_ids: tuple[str, ...]
    detail: str


@dataclass(frozen=True, slots=True)
class Evaluation:
    findings: tuple[Finding, ...]
    waived: tuple[Waived, ...]
    problems: tuple[ExceptionProblem, ...]


class _ExceptionEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    package: str
    version: str
    advisory_ids: list[str]
    reason: str


class _ExceptionsFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exceptions: list[_ExceptionEntry] = []


class _Listed(BaseModel):
    id: str


class _Result(BaseModel):
    vulns: list[_Listed] = []
    next_page_token: str | None = None


class _Batch(BaseModel):
    results: list[_Result] = []


class _Event(BaseModel):
    introduced: str | None = None
    fixed: str | None = None
    last_affected: str | None = None


class _Range(BaseModel):
    type: str = ""
    events: list[_Event] = []


class _Package(BaseModel):
    name: str = ""
    ecosystem: str = ""


class _Affected(BaseModel):
    package: _Package = _Package()
    ranges: list[_Range] = []
    versions: list[str] = []


class _Specific(BaseModel):
    severity: object = None


class Record(BaseModel):
    id: str
    aliases: list[str] = []
    summary: str = ""
    details: str = ""
    withdrawn: str | None = None
    database_specific: _Specific | None = None
    affected: list[_Affected] = []


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def locked(path: Path) -> tuple[list[Pin], list[Pin]]:
    checked: list[Pin] = []
    unchecked: list[Pin] = []
    for package in tomllib.loads(path.read_text()).get("package", []):
        source = package.get("source", {})
        if "version" not in package or "virtual" in source or "editable" in source:
            continue
        pin = Pin(normalize(package["name"]), package["version"])
        (checked if "registry" in source else unchecked).append(pin)
    return checked, unchecked


def read_inventory(root: Path) -> Inventory:
    pins: dict[Pin, dict[str, None]] = {}
    unchecked: dict[Pin, dict[str, None]] = {}
    for source, relative in LOCKS.items():
        checked, skipped = locked(root / relative)
        for pin in checked:
            pins.setdefault(pin, {})[source] = None
        for pin in skipped:
            unchecked.setdefault(pin, {})[source] = None
    return Inventory(
        pins={pin: tuple(pins[pin]) for pin in sorted(pins)},
        unchecked={pin: tuple(unchecked[pin]) for pin in sorted(unchecked)},
    )


def listed(pins: Sequence[Pin], fetch: Fetch) -> dict[Pin, list[str]]:
    found: dict[Pin, list[str]] = {pin: [] for pin in pins}
    pending: list[tuple[Pin, str | None]] = [(pin, None) for pin in pins]
    while pending:
        chunk, pending = pending[:_BATCH], pending[_BATCH:]
        body = json.dumps({"queries": [_query(pin, token) for pin, token in chunk]}).encode()
        reply = _Batch.model_validate_json(fetch("/v1/querybatch", body))
        if len(reply.results) != len(chunk):
            raise ValueError(f"OSV answered {len(reply.results)} results for {len(chunk)} queries")
        for (pin, _), result in zip(chunk, reply.results, strict=True):
            found[pin].extend(vuln.id for vuln in result.vulns)
            if result.next_page_token:
                pending.append((pin, result.next_page_token))
    return found


def records(identifiers: Iterable[str], fetch: Fetch) -> dict[str, Record]:
    wanted = sorted(set(identifiers))

    def read(identifier: str) -> Record:
        return Record.model_validate_json(fetch(f"/v1/vulns/{quote(identifier, safe='')}", None))

    with ThreadPoolExecutor(_WORKERS) as pool:
        fetched = dict(zip(wanted, pool.map(read, wanted), strict=True))
    return {identifier: record for identifier, record in fetched.items() if record.withdrawn is None}


def advisories(pin: Pin, found: Iterable[Record]) -> tuple[Advisory, ...]:
    groups: list[tuple[set[str], list[Record]]] = []
    for record in found:
        names = {record.id, *record.aliases}
        members = [record]
        apart: list[tuple[set[str], list[Record]]] = []
        for known, grouped in groups:
            if known & names:
                names |= known
                members = [*grouped, *members]
            else:
                apart.append((known, grouped))
        groups = [*apart, (names, members)]
    made = (_advisory(pin, names, members) for names, members in groups)
    return tuple(sorted(made, key=lambda advisory: (SEVERITIES.index(advisory.severity), advisory.ids)))


def clear_from(pin: Pin, found: Iterable[Advisory]) -> str:
    listed = list(found)
    if not listed:
        return ""
    current = _parsed(pin.version)
    later = {
        version: fixed
        for advisory in listed
        for fixed in advisory.fixed
        if (version := _parsed(fixed)) is not None and (current is None or version > current)
    }
    for version in sorted(later):
        if not any(_affects(advisory, version) for advisory in listed):
            return later[version]
    return NO_FIX


def audit(pins: Mapping[Pin, tuple[str, ...]], fetch: Fetch) -> list[Finding]:
    found = listed(sorted(pins), fetch)
    known = records((identifier for identifiers in found.values() for identifier in identifiers), fetch)
    findings: list[Finding] = []
    for pin, identifiers in found.items():
        grouped = advisories(pin, (known[identifier] for identifier in identifiers if identifier in known))
        if grouped:
            findings.append(Finding(pin, pins[pin], grouped))
    return sorted(findings, key=_rank)


def load_exceptions(path: Path) -> tuple[AdvisoryException, ...]:
    if not path.exists():
        return ()
    parsed = _ExceptionsFile.model_validate(tomllib.loads(path.read_text()))
    seen: set[tuple[Pin, str]] = set()
    entries: list[AdvisoryException] = []
    for entry in parsed.exceptions:
        package = _require_token(entry.package, "package")
        version = _require_token(entry.version, "version")
        reason = entry.reason.strip()
        if not reason:
            raise ValueError(f"exception for {package} {version} requires a non-empty reason")
        pin = Pin(normalize(package), version)
        if not entry.advisory_ids:
            raise ValueError(f"exception for {pin.name} {pin.version} must list at least one advisory_id")
        ids = tuple(_require_token(identifier, "advisory_id") for identifier in entry.advisory_ids)
        for identifier in ids:
            if (pin, identifier) in seen:
                raise ValueError(f"duplicate exception for {pin.name} {pin.version} ({identifier})")
            seen.add((pin, identifier))
        entries.append(AdvisoryException(pin=pin, advisory_ids=ids, reason=reason))
    return tuple(entries)


def apply_exceptions(
    findings: Sequence[Finding],
    exceptions: Sequence[AdvisoryException],
) -> Evaluation:
    by_pin: dict[Pin, list[AdvisoryException]] = {}
    for entry in exceptions:
        by_pin.setdefault(entry.pin, []).append(entry)

    remaining: list[Finding] = []
    waived_by_entry: dict[AdvisoryException, list[Advisory]] = {}
    sources_by_pin: dict[Pin, tuple[str, ...]] = {}
    problems: list[ExceptionProblem] = []
    matched: set[tuple[Pin, str]] = set()

    for finding in findings:
        sources_by_pin[finding.pin] = finding.sources
        entries = by_pin.get(finding.pin)
        if not entries:
            remaining.append(finding)
            continue
        kept, waived, found_problems, hits = _match_finding(finding, entries)
        if kept is not None:
            remaining.append(kept)
        for entry, items in waived.items():
            waived_by_entry.setdefault(entry, []).extend(items)
        problems.extend(found_problems)
        matched.update(hits)

    for entry in exceptions:
        unused = tuple(
            identifier for identifier in entry.advisory_ids if (entry.pin, identifier) not in matched
        )
        if unused:
            problems.append(ExceptionProblem(entry.pin, unused, "unused exception"))

    waived_list = tuple(
        Waived(entry, sources_by_pin[entry.pin], tuple(waived_by_entry[entry]))
        for entry in exceptions
        if entry in waived_by_entry
    )
    return Evaluation(tuple(sorted(remaining, key=_rank)), waived_list, tuple(problems))


def render(
    findings: Sequence[Finding],
    inventory: Inventory,
    *,
    details: bool,
    waived: Sequence[Waived] = (),
    problems: Sequence[ExceptionProblem] = (),
) -> list[str]:
    sources = {source for named in inventory.pins.values() for source in named}
    total = sum(len(finding.advisories) for finding in findings)
    excepted = len({(item.exception.pin, advisory.ids) for item in waived for advisory in item.advisories})
    checked = f"{len(inventory.pins)} package versions from {len(sources)} sources checked against OSV"
    suffix = f" ({excepted} excepted)" if excepted else ""
    lines = [f"{checked}: {len(findings)} with advisories, {total} advisories{suffix}"]
    if findings:
        lines.extend(_render_findings(findings, details=details))
    if waived:
        lines.extend(_render_waived(waived, details=details))
    if problems:
        lines.append("")
        lines.extend(
            f"exception problem: {problem.pin.name} {problem.pin.version} "
            f"({', '.join(problem.advisory_ids)}): {problem.detail}"
            for problem in problems
        )
    if inventory.unchecked:
        lines.append("")
        lines.extend(
            f"not checked, no registry source: {pin.name} {pin.version} ({', '.join(named)})"
            for pin, named in inventory.unchecked.items()
        )
    return lines


def fetch_osv(path: str, body: bytes | None) -> bytes:
    for attempt in range(_ATTEMPTS):
        if attempt:
            time.sleep(_BACKOFF_S * (2 ** (attempt - 1)))
        try:
            status, payload = _request_osv(path, body)
        except (OSError, http.client.HTTPException):
            if attempt + 1 == _ATTEMPTS:
                raise
            continue
        if status == HTTPStatus.OK:
            return payload
        if status not in _RETRY_STATUSES or attempt + 1 == _ATTEMPTS:
            raise OSError(f"{_HOST}{path} answered {status}")
    raise OSError(f"{_HOST}{path} failed after {_ATTEMPTS} attempts")


def main(argv: Sequence[str] | None = None, fetch: Fetch = fetch_osv, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(
        description="Check every locked package version against the OSV advisory database."
    )
    parser.add_argument("--details", action="store_true", help="list each advisory under its package")
    arguments = parser.parse_args(argv)
    inventory = read_inventory(root)
    try:
        exceptions = load_exceptions(root / EXCEPTIONS)
    except (OSError, ValueError) as error:
        print(f"advisory exceptions invalid: {error}", file=sys.stderr)
        return 2
    try:
        findings = audit(inventory.pins, fetch)
    except (OSError, http.client.HTTPException, ValueError) as error:
        print(f"advisory lookup failed: {error}", file=sys.stderr)
        return 2
    evaluation = apply_exceptions(findings, exceptions)
    for line in render(
        evaluation.findings,
        inventory,
        details=arguments.details,
        waived=evaluation.waived,
        problems=evaluation.problems,
    ):
        print(line)
    return 1 if evaluation.findings or evaluation.problems else 0


def _query(pin: Pin, token: str | None) -> dict[str, object]:
    query: dict[str, object] = {
        "package": {"name": pin.name, "ecosystem": _ECOSYSTEM},
        "version": pin.version,
    }
    if token:
        query["page_token"] = token
    return query


def _advisory(pin: Pin, names: set[str], members: Sequence[Record]) -> Advisory:
    ours = [
        [
            affected
            for affected in record.affected
            if affected.package.ecosystem == _ECOSYSTEM and normalize(affected.package.name) == pin.name
        ]
        for record in members
    ]
    fixed = {
        event.fixed
        for affecting in ours
        for affected in affecting
        for span in affected.ranges
        if span.type != "GIT"
        for event in span.events
        if event.fixed
    }
    spans = [[span for affected in affecting for span in _spans(affected)] for affecting in ours]
    closed = [found for found in spans if any(fix is not None or last is not None for _, fix, last in found)]
    texts = [record.summary or record.details for record in members]
    return Advisory(
        ids=tuple(sorted(names)),
        severity=min((_severity(record) for record in members), key=SEVERITIES.index),
        fixed=tuple(sorted(fixed, key=_order)),
        summary=" ".join(next((text for text in texts if text), "").split()),
        spans=tuple(sorted({span for found in closed or spans for span in found}, key=str)),
        versions=tuple(
            sorted({version for affecting in ours for affected in affecting for version in affected.versions})
        ),
    )


def _spans(affected: _Affected) -> list[Span]:
    spans: list[Span] = []
    for span in affected.ranges:
        if span.type == "GIT":
            continue
        start: str | None = None
        for event in _ordered(span.events):
            if event.introduced is not None:
                start = event.introduced
            elif start is not None and (event.fixed is not None or event.last_affected is not None):
                spans.append((start, event.fixed, None if event.fixed is not None else event.last_affected))
                start = None
        if start is not None:
            spans.append((start, None, None))
    return spans


def _ordered(events: list[_Event]) -> list[_Event]:
    keys = [_event_key(event) for event in events]
    known = [key for key in keys if key is not None]
    if len(known) < len(keys):
        return events
    return [event for _, event in sorted(zip(known, events, strict=True), key=lambda pair: pair[0])]


def _event_key(event: _Event) -> tuple[Version, int] | None:
    for rank, value in enumerate((event.introduced, event.fixed, event.last_affected)):
        if value is not None:
            parsed = _parsed(value)
            return None if parsed is None else (parsed, rank)
    return None


def _affects(advisory: Advisory, version: Version) -> bool:
    if not advisory.spans and not advisory.versions:
        return True
    if any(_parsed(listed) == version for listed in advisory.versions):
        return True
    return any(_within(span, version) for span in advisory.spans)


def _within(span: Span, version: Version) -> bool:
    introduced, fixed, last = span
    start = None if introduced == "0" else _parsed(introduced)
    if start is not None and version < start:
        return False
    if fixed is not None:
        end = _parsed(fixed)
        return end is None or version < end
    if last is not None:
        end = _parsed(last)
        return end is None or version <= end
    return True


def _severity(record: Record) -> str:
    label = None if record.database_specific is None else record.database_specific.severity
    return label.upper() if isinstance(label, str) and label.upper() in SEVERITIES else SEVERITIES[-1]


def _parsed(version: str) -> Version | None:
    try:
        return Version(version)
    except InvalidVersion:
        return None


def _order(version: str) -> tuple[int, Version | str]:
    parsed = _parsed(version)
    return (1, version) if parsed is None else (0, parsed)


def _rank(finding: Finding) -> tuple[int, int, Pin]:
    worst = min(SEVERITIES.index(advisory.severity) for advisory in finding.advisories)
    return worst, -len(finding.advisories), finding.pin


def _row(finding: Finding) -> tuple[str, ...]:
    counts = [
        sum(advisory.severity == severity for advisory in finding.advisories) for severity in SEVERITIES
    ]
    return (
        finding.pin.name,
        finding.pin.version,
        *(str(count) for count in counts),
        clear_from(finding.pin, finding.advisories),
        ", ".join(finding.sources),
    )


def _request_osv(path: str, body: bytes | None) -> tuple[int, bytes]:
    connection = http.client.HTTPSConnection(_HOST, timeout=_TIMEOUT_S)
    try:
        method = "GET" if body is None else "POST"
        connection.request(method, path, body=body, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def _require_token(value: str, field: str) -> str:
    if not value or any(character.isspace() for character in value):
        raise ValueError(f"{field} must be a non-empty token without whitespace")
    return value


def _match_finding(
    finding: Finding,
    entries: Sequence[AdvisoryException],
) -> tuple[
    Finding | None,
    dict[AdvisoryException, list[Advisory]],
    list[ExceptionProblem],
    set[tuple[Pin, str]],
]:
    kept: list[Advisory] = []
    waived: dict[AdvisoryException, list[Advisory]] = {}
    problems: list[ExceptionProblem] = []
    matched: set[tuple[Pin, str]] = set()
    for advisory in finding.advisories:
        hits = [
            (entry, identifier)
            for entry in entries
            for identifier in entry.advisory_ids
            if identifier in advisory.ids
        ]
        if not hits:
            kept.append(advisory)
            continue
        matched.update((entry.pin, identifier) for entry, identifier in hits)
        fixed = clear_from(finding.pin, [advisory])
        if fixed != NO_FIX:
            kept.append(advisory)
            ids = tuple(dict.fromkeys(identifier for _, identifier in hits))
            problems.append(ExceptionProblem(finding.pin, ids, f"fix listed in OSV ({fixed})"))
        else:
            for entry in dict.fromkeys(entry for entry, _ in hits):
                waived.setdefault(entry, []).append(advisory)
    remaining = Finding(finding.pin, finding.sources, tuple(kept)) if kept else None
    return remaining, waived, problems, matched


def _render_findings(findings: Sequence[Finding], *, details: bool) -> list[str]:
    header = ("package", "version", *(severity.lower() for severity in SEVERITIES), "clear from", "where")
    rows = [header, *(_row(finding) for finding in findings)]
    widths = [max(len(row[column]) for row in rows) for column in range(len(header))]
    lines = [""]
    for finding, row in zip((None, *findings), rows, strict=True):
        lines.append("  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip())
        if details and finding is not None:
            lines.extend(_detail(advisory) for advisory in finding.advisories)
    return lines


def _render_waived(waived: Sequence[Waived], *, details: bool) -> list[str]:
    lines = [""]
    for item in waived:
        pin = item.exception.pin
        waived_ids = ", ".join(
            identifier
            for identifier in item.exception.advisory_ids
            if any(identifier in advisory.ids for advisory in item.advisories)
        )
        lines.append(
            f"excepted: {pin.name} {pin.version} ({', '.join(item.sources)}) "
            f"[{waived_ids}]: {item.exception.reason}"
        )
        if details:
            lines.extend(_detail(advisory) for advisory in item.advisories)
    return lines


def _detail(advisory: Advisory) -> str:
    fixed = f"fixed in {', '.join(advisory.fixed)}" if advisory.fixed else NO_FIX
    summary = advisory.summary[:_SUMMARY_LIMIT]
    return f"    {advisory.severity.lower():<9} {' '.join(advisory.ids)}  {fixed}  {summary}".rstrip()


if __name__ == "__main__":
    sys.exit(main())
