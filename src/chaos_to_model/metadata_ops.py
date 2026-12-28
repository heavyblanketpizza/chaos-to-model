import json
import shlex
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import duckdb

from chaos_to_model.adapters import chat_http
from chaos_to_model.adapters.web import USER_AGENT, Web
from chaos_to_model.config import DescribeConfig
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.core.metadata import FieldSource, MetadataField
from chaos_to_model.editions import WriteResult, record_of
from chaos_to_model.pipeline.runner import RunReport
from chaos_to_model.stages.describe import KNOWN_IN_FILE
from chaos_to_model.stages.describe.checks import ValueChecks
from chaos_to_model.store.arrow import table_to_rows
from chaos_to_model.store.rows import CreatorName, MetadataDecisionRow, MetadataWriteRow, make_event, utcnow

_FIELDS = tuple(MetadataField)
_FOUND = (FieldSource.HUMAN, FieldSource.MODEL, FieldSource.EMBEDDED)
_TOUCHED = frozenset({"written", "restored"})


def write_exit_code(results: Iterable[WriteResult]) -> int:
    return int(any(result.outcome == "skipped" for result in results))


@dataclass(frozen=True, slots=True)
class DescribeReport:
    run: RunReport
    writes: tuple[WriteResult, ...]

    @property
    def exit_code(self) -> int:
        return self.run.exit_code or write_exit_code(self.writes)


@dataclass(frozen=True, slots=True)
class DocumentMetadata:
    doc_sha256: str
    title: str | None
    title_source: FieldSource | None
    creators: tuple[CreatorName, ...]
    creators_source: FieldSource | None
    publisher: str | None
    publisher_source: FieldSource | None
    issued: str | None
    issued_source: FieldSource | None
    language: str | None
    language_source: FieldSource | None
    described_by: str | None


@dataclass(frozen=True, slots=True)
class EditionState:
    path: str
    action: Literal["write", "restore"] | None
    at: datetime | None
    by: str | None
    current: bool | None


@dataclass(frozen=True, slots=True)
class MetadataShown:
    effective: DocumentMetadata
    editions: tuple[EditionState, ...]
    web: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MetadataReport:
    documents: int
    sources: dict[str, dict[str, int]]
    require: tuple[str, ...]
    missing_in_file: int
    still_missing: int
    described: int
    failures: dict[str, int]
    prompt_tokens: int
    completion_tokens: int
    written: int
    restored: int


def _search_command(root: Path | None = None) -> str:
    from chaos_to_model.adapters.serving import resolve_serve  # noqa: PLC0415

    resolved = resolve_serve(("sidecar/search.sh",), root or Path.cwd())
    return shlex.join(resolved) if resolved is not None else "sidecar/search.sh"


def describe_window(settings: DescribeConfig, *, root: Path | None = None) -> int:
    ready, detail, window = chat_http.probe_model(settings.base_url, settings.model)
    if not ready:
        raise ConfigError(
            f"the describe model is not ready: {detail}; start the model server, or fix [describe] in "
            "c2m.toml"
        )
    if settings.web.search != "off":
        with closing(search(settings)) as web:
            ready, detail = web.probe()
        if not ready:
            search_cmd = _search_command(root)
            raise ConfigError(
                f'web search is not ready: {detail}; run {search_cmd}, or set search = "off" under '
                "[describe.web] in c2m.toml"
            )
    return min(settings.context_tokens, window or settings.context_tokens)


def describe_checks(settings: DescribeConfig, *, root: Path | None = None) -> list[tuple[str, bool, str]]:
    ok, detail, window = chat_http.probe_model(settings.base_url, settings.model)
    if window is not None:
        detail = f"{detail}; context {min(settings.context_tokens, window)} tokens"
    checks = [("describe model (optional)", ok, detail)]
    if settings.web.search != "off":
        with closing(search(settings)) as web:
            ok, detail = web.probe()
        search_cmd = _search_command(root)
        checks.append(("search (optional)", ok, detail if ok else f"{detail}; start it with {search_cmd}"))
    return checks


def search(settings: DescribeConfig) -> Web:
    return Web(settings.web.searxng_url, user_agent=USER_AGENT)


def decision(  # noqa: PLR0913
    doc: str,
    *,
    title: str | None,
    creators: Sequence[CreatorName] | None,
    publisher: str | None,
    issued: str | None,
    clear: Iterable[MetadataField | str],
    note: str,
    decided_by: str,
    regions: Sequence[str],
    today: date,
) -> MetadataDecisionRow:
    if not note.strip():
        raise ConfigError("a metadata decision needs a note saying why")
    checks = ValueChecks(regions, today)
    cleared = checks.fields(clear)
    given = {
        MetadataField.TITLE: title,
        MetadataField.CREATORS: creators,
        MetadataField.PUBLISHER: publisher,
        MetadataField.ISSUED: issued,
    }
    if not cleared and not checks.problems and all(value is None for value in given.values()):
        raise ConfigError(
            "nothing to decide: give a title, creators, a publisher, or a date issued, or clear a field"
        )
    checks.problems += [
        f"{field}: set and cleared at once; choose one" for field in cleared if given[field] is not None
    ]
    title, creators = checks.title(title), checks.creators(creators)
    publisher, issued = checks.name("publisher", publisher), checks.issued(issued)
    if checks.problems:
        raise ConfigError("; ".join(checks.problems))
    return make_event(
        MetadataDecisionRow,
        doc_sha256=doc,
        title=title,
        creators=creators,
        publisher=publisher,
        issued=issued,
        cleared=cleared,
        decided_by=decided_by,
        decided_at=utcnow(),
        note=note.strip(),
    )


def described_in(connection: duckdb.DuckDBPyConnection, run_id: str) -> list[str]:
    return [str(doc) for (doc,) in connection.execute(_DESCRIBED, [run_id]).fetchall()]


def touched_paths(results: Iterable[WriteResult]) -> list[Path]:
    paths = dict.fromkeys(Path(result.path) for result in results if result.outcome in _TOUCHED)
    return [path for path in paths if path.exists()]


def effective_metadata(connection: duckdb.DuckDBPyConnection, doc: str) -> DocumentMetadata | None:
    row = _metadata_row(connection, doc)
    return None if row is None else _effective(row)


def shown_metadata(
    connection: duckdb.DuckDBPyConnection, doc: str, paths: Sequence[str]
) -> MetadataShown | None:
    row = _metadata_row(connection, doc)
    if row is None:
        return None
    calls = connection.execute(_WEB_CALLS, [doc]).fetchone()
    web = tuple(_web_call(call) for call in (calls[0] if calls else ()))
    return MetadataShown(_effective(row), _editions(connection, doc, row, paths), web)


def metadata_report(
    connection: duckdb.DuckDBPyConnection, require: Sequence[MetadataField]
) -> MetadataReport:
    sources = {field: Counter[str]() for field in _FIELDS}
    found = connection.execute(_SOURCES).fetchall()
    for row in found:
        for field, source in zip(_FIELDS, row, strict=True):
            sources[field][source or "missing"] += 1
    required = tuple(dict.fromkeys(require))
    in_file = " or ".join(f"not coalesce({KNOWN_IN_FILE[field]}, false)" for field in required) or "false"
    settled = ", ".join(f"'{source}'" for source in _FOUND)
    after = " or ".join(f"coalesce(m.{field}_source, '') not in ({settled})" for field in required) or "false"
    missing = _MISSING.format(in_file=in_file, after=after)
    missing_in_file, still_missing = _one(connection, missing)
    described, prompt_tokens, completion_tokens = _one(connection, _DESCRIPTIONS)
    written, restored = _one(connection, _FILES)
    return MetadataReport(
        documents=len(found),
        sources={field.value: dict(counts) for field, counts in sources.items()},
        require=tuple(field.value for field in required),
        missing_in_file=missing_in_file,
        still_missing=still_missing,
        described=described,
        failures=dict(connection.execute(_FAILURES).fetchall()),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        written=written,
        restored=restored,
    )


def _metadata_row(connection: duckdb.DuckDBPyConnection, doc: str) -> dict[str, Any] | None:
    rows = connection.execute(_METADATA, [doc]).to_arrow_table().to_pylist()
    return rows[0] if rows else None


def _effective(row: Mapping[str, Any]) -> DocumentMetadata:
    def source(field: str) -> FieldSource | None:
        found = row[f"{field}_source"]
        return None if found is None else FieldSource(found)

    return DocumentMetadata(
        doc_sha256=row["doc_sha256"],
        title=row["title"],
        title_source=source("title"),
        creators=tuple(CreatorName.model_validate(creator) for creator in row["creators"] or ()),
        creators_source=source("creators"),
        publisher=row["publisher"],
        publisher_source=source("publisher"),
        issued=row["issued"],
        issued_source=source("issued"),
        language=row["language"],
        language_source=source("language"),
        described_by=row["described_by"],
    )


def _web_call(call: Mapping[str, str]) -> str:
    verb, key = ("search", "query") if call["tool"] == "web_search" else ("open", "url")
    try:
        value = json.loads(call["arguments"])[key]
    except (ValueError, KeyError, TypeError):
        value = call["arguments"]
    return f"{verb} {value}{' (refused)' if call['outcome'] != 'ok' else ''}"


def _editions(
    connection: duckdb.DuckDBPyConnection, doc: str, row: Mapping[str, Any], paths: Sequence[str]
) -> tuple[EditionState, ...]:
    events = table_to_rows(connection.execute(_EVENTS, [doc]).to_arrow_table(), MetadataWriteRow)
    record = digest_of(record_of(row)[1])
    states: list[EditionState] = []
    for path in paths:
        latest = next((event for event in events if event.path == path), None)
        if latest is None:
            states.append(EditionState(path, None, None, None, None))
            continue
        current = latest.record_sha256 == record if latest.action == "write" else None
        states.append(EditionState(path, latest.action, latest.written_at, latest.written_by, current))
    return tuple(states)


def _one(connection: duckdb.DuckDBPyConnection, query: str) -> tuple[int, ...]:
    found = connection.execute(query).fetchone()
    return tuple(int(value or 0) for value in found or ())


_DESCRIBED = (
    "select distinct unit_key from t_ledger "
    "where run_id = ? and stage = 'describe' and status = 'ok' order by 1"
)
_METADATA = "select * from document_metadata where doc_sha256 = ?"
_EVENTS = "select * from t_metadata_writes where doc_sha256 = ? order by written_at desc, id"
_WEB_CALLS = """
    select list_filter(
        calls, lambda c: (c.tool = 'web_search' and c.outcome = 'ok') or c.tool = 'open_url'
    )
    from current_descriptions where doc_sha256 = ?
"""
_SOURCES = (
    "select title_source, creators_source, publisher_source, issued_source from document_metadata "
    "order by doc_sha256"
)
_MISSING = """
    select count(*) filter (where {in_file}), count(*) filter (where {after})
    from document_metadata m left join current_catalog k on k.doc_sha256 = m.doc_sha256
"""
_DESCRIPTIONS = "select count(*), sum(prompt_tokens), sum(completion_tokens) from current_descriptions"
_FAILURES = (
    "select error_code, count(*) from ledger_latest where stage = 'describe' and status = 'failed' "
    "group by 1 order by 1"
)
_FILES = """
    select count(*) filter (where action = 'write'), count(*) filter (where action = 'restore') from (
        select action, row_number() over (partition by path order by written_at desc, id) as rank
        from t_metadata_writes
    ) where rank = 1
"""

__all__ = [
    "DescribeReport",
    "DocumentMetadata",
    "EditionState",
    "MetadataReport",
    "MetadataShown",
    "decision",
    "describe_checks",
    "describe_window",
    "described_in",
    "effective_metadata",
    "metadata_report",
    "search",
    "shown_metadata",
    "touched_paths",
    "write_exit_code",
]
