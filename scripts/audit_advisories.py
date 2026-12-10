import argparse
import http.client
import json
import re
import sys
import tomllib
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from urllib.parse import quote

from packaging.version import InvalidVersion, Version
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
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


def render(findings: Sequence[Finding], inventory: Inventory, *, details: bool) -> list[str]:
    sources = {source for named in inventory.pins.values() for source in named}
    total = sum(len(finding.advisories) for finding in findings)
    checked = f"{len(inventory.pins)} package versions from {len(sources)} sources checked against OSV"
    lines = [f"{checked}: {len(findings)} with advisories, {total} advisories"]
    if findings:
        header = ("package", "version", *(severity.lower() for severity in SEVERITIES), "clear from", "where")
        rows = [header, *(_row(finding) for finding in findings)]
        widths = [max(len(row[column]) for row in rows) for column in range(len(header))]
        lines.append("")
        for finding, row in zip((None, *findings), rows, strict=True):
            lines.append(
                "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
            )
            if details and finding is not None:
                lines.extend(_detail(advisory) for advisory in finding.advisories)
    if inventory.unchecked:
        lines.append("")
        lines.extend(
            f"not checked, no registry source: {pin.name} {pin.version} ({', '.join(named)})"
            for pin, named in inventory.unchecked.items()
        )
    return lines


def fetch_osv(path: str, body: bytes | None) -> bytes:
    connection = http.client.HTTPSConnection(_HOST, timeout=_TIMEOUT_S)
    try:
        method = "GET" if body is None else "POST"
        connection.request(method, path, body=body, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        payload = response.read()
    finally:
        connection.close()
    if response.status != HTTPStatus.OK:
        raise OSError(f"{_HOST}{path} answered {response.status}")
    return payload


def main(argv: Sequence[str] | None = None, fetch: Fetch = fetch_osv, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(
        description="Check every locked package version against the OSV advisory database."
    )
    parser.add_argument("--details", action="store_true", help="list each advisory under its package")
    arguments = parser.parse_args(argv)
    inventory = read_inventory(root)
    try:
        findings = audit(inventory.pins, fetch)
    except (OSError, http.client.HTTPException, ValueError) as error:
        print(f"advisory lookup failed: {error}", file=sys.stderr)
        return 2
    for line in render(findings, inventory, details=arguments.details):
        print(line)
    return 1 if findings else 0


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


def _detail(advisory: Advisory) -> str:
    fixed = f"fixed in {', '.join(advisory.fixed)}" if advisory.fixed else NO_FIX
    summary = advisory.summary[:_SUMMARY_LIMIT]
    return f"    {advisory.severity.lower():<9} {' '.join(advisory.ids)}  {fixed}  {summary}".rstrip()


if __name__ == "__main__":
    sys.exit(main())
