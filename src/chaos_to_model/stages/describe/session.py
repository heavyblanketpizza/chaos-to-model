import hashlib
import json
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from itertools import accumulate
from typing import Any, Literal, cast

from pydantic import ValidationError

from chaos_to_model.adapters.agent import Tool, ToolError
from chaos_to_model.adapters.web import MAX_BODY, Web, WebPage, WebRefusedError
from chaos_to_model.config import DescribeWebConfig
from chaos_to_model.core.metadata import CreatorKind, CreatorRole
from chaos_to_model.stages.describe.checks import ValueChecks
from chaos_to_model.stages.describe.dossier import DocumentView, one_line
from chaos_to_model.stages.describe.prompt import (
    FIND_HITS,
    QUERY_MAX,
    QUERY_MIN,
    TEXT_MAX,
    TEXT_MIN,
    tool_specs,
)
from chaos_to_model.stages.pii import detect
from chaos_to_model.store.rows import CreatorName, ToolCall, WebSource, utcnow
from chaos_to_model.text import MatchKey, match_key, occurrences

type _Arguments = Mapping[str, Any]

ARGUMENTS_MAX = 1000
DETAIL_MAX = 300
SHOWN_CHARS = 2000
FIND_CONTEXT = 60
_SHOWN = 40
_WITHHELD = {"query": "[withheld: refused query]"}
_FIELDS = ("title", "creators", "publisher", "issued", "notes")


class _UnsentQueryError(ToolError): ...


@dataclass(frozen=True, slots=True)
class _Seen:
    source: WebSource
    text: str


@dataclass(frozen=True, slots=True)
class Submission:
    title: str | None
    creators: tuple[CreatorName, ...]
    publisher: str | None
    issued: str | None
    notes: str | None


class DescribeSession:
    def __init__(
        self,
        view: DocumentView,
        *,
        web: Web | None,
        settings: DescribeWebConfig,
        today: date,
        phone_regions: Sequence[str],
    ) -> None:
        self._view = view
        self._web = web
        self._settings = settings
        self._today = today
        self._regions = tuple(phone_regions)
        self._keys: dict[int, tuple[str, MatchKey, tuple[int, ...]]] = {}
        self._seen: dict[str, _Seen] = {}
        self._refs: dict[tuple[str, str, str], str] = {}
        self._allowed = set[str]()
        self._used = Counter[str]()
        self._calls: list[ToolCall] = []
        self.accepted: Submission | None = None
        self.problems: tuple[str, ...] = ()

    def tools(self) -> list[Tool]:
        runs: dict[str, Callable[[_Arguments], str]] = {
            "read_page": self._read_page,
            "find": self._find,
            "web_search": self._search,
            "open_url": self._open,
            "submit": self._submit,
        }
        return [
            Tool(name, description, parameters, run=self._logged(name, runs[name]), finishes=name == "submit")
            for name, description, parameters in tool_specs(web_on=self._web is not None)
        ]

    @property
    def calls(self) -> tuple[ToolCall, ...]:
        return tuple(self._calls)

    @property
    def sources(self) -> tuple[WebSource, ...]:
        return tuple(seen.source for seen in self._seen.values())

    def _read_page(self, arguments: _Arguments) -> str:
        pages, unit = self._view.pages, self._view.unit
        if not pages:
            raise ToolError("the document has no text to read")
        number = _whole(arguments, "page", None)
        if not 1 <= number <= len(pages):
            raise ToolError(f"there is no {unit} {number}: the document has {_counted(len(pages), unit)}")
        parts = pages[number - 1]
        part = _whole(arguments, "part", 1)
        if not 1 <= part <= len(parts):
            raise ToolError(f"{unit} {number} has {_counted(len(parts), 'part')}")
        text = parts[part - 1]
        label = f"{unit.capitalize()} {number} of {len(pages)}"
        if len(parts) > 1:
            label += f", part {part} of {len(parts)}"
        return f"{label}:\n{text if text.strip() else f'No text on this {unit}.'}"

    def _find(self, arguments: _Arguments) -> str:
        wanted = one_line(_string(arguments, "text"))
        if not TEXT_MIN <= len(wanted) <= TEXT_MAX:
            raise ToolError(f"give text of {TEXT_MIN} to {TEXT_MAX} characters, not {len(wanted)}")
        if not match_key(wanted).key:
            raise ToolError("give text with letters or digits in it")
        source = arguments.get("source")
        if source is None or source == "":
            places, where = self._document_places(wanted), "the document"
        elif not isinstance(source, str):
            raise ToolError("source must be a web source such as W7, or left out")
        else:
            places, where = self._web_places(source, wanted), source
        total = len(places)
        if not total:
            return f'No match for "{wanted}" in {where}.'
        lines = [f"{label}: {context}" for label, context in places[:FIND_HITS]]
        if total > FIND_HITS:
            lines.append(f"Showing {FIND_HITS} of {total} places; give longer text to narrow it down.")
        return "\n".join(lines)

    def _document_places(self, wanted: str) -> list[tuple[str, str]]:
        places: list[tuple[str, str]] = []
        for number in range(1, len(self._view.pages) + 1):
            text, key, starts = self._page_key(number)
            for start, end in occurrences(key, wanted):
                label = f"{self._view.unit} {number}"
                if len(starts) > 1:
                    label += f", part {sum(1 for begin in starts if begin <= start)}"
                places.append((label, _context(text, start, end)))
        return places

    def _web_places(self, ref: str, wanted: str) -> list[tuple[str, str]]:
        if (seen := self._seen.get(ref)) is None:
            raise ToolError(f"there is no web source {ref[:_SHOWN]!r}; use the ref of a page you opened")
        if seen.source.kind != "page":
            raise ToolError(
                f"{ref} is a search result, shown whole; find searches the document and opened pages"
            )
        text = unicodedata.normalize("NFC", seen.text)
        return [(ref, _context(text, start, end)) for start, end in occurrences(match_key(text), wanted)]

    def _page_key(self, number: int) -> tuple[str, MatchKey, tuple[int, ...]]:
        if number not in self._keys:
            parts = [unicodedata.normalize("NFC", part) for part in self._view.pages[number - 1]]
            text = "".join(parts)
            self._keys[number] = (text, match_key(text), tuple(accumulate(map(len, parts[:-1]), initial=0)))
        return self._keys[number]

    def _search(self, arguments: _Arguments) -> str:
        web = self._online()
        raw = arguments.get("query")
        if not isinstance(raw, str):
            raise _UnsentQueryError("query must be a string")
        query = one_line(raw)
        if not QUERY_MIN <= len(query) <= QUERY_MAX:
            raise _UnsentQueryError(f"a query has {QUERY_MIN} to {QUERY_MAX} characters, not {len(query)}")
        if found := detect(query, self._regions):
            kinds = ", ".join(sorted({span.kind.value for span in found}))
            raise _UnsentQueryError(f"the query holds personal data ({kinds}); remove it")
        self._spend("searches", self._settings.max_searches, _UnsentQueryError)
        try:
            results = web.search(query, language=self._view.language)
        except WebRefusedError as error:
            raise ToolError(str(error)) from None
        if not results:
            return "No results. Try other words, or report what you cannot find as null."
        retrieved = utcnow()
        shown: list[str] = []
        for result in results:
            text = "\n".join(part for part in (result.title, result.snippet) if part)
            ref = self._source(
                "search",
                result.url,
                title=result.title or None,
                text=text,
                retrieved_at=retrieved,
                content_sha256=hashlib.sha256(text.encode()).hexdigest(),
            )
            self._allowed.add(_fragmentless(result.url))
            line = f"[{ref}] {result.title or '(no title)'} — {result.url}"
            shown.append(f"{line}\n{result.snippet}" if result.snippet else line)
        return "\n\n".join(shown)

    def _open(self, arguments: _Arguments) -> str:
        web = self._online()
        url = _fragmentless(_string(arguments, "url"))
        if url not in self._allowed:
            raise ToolError("open only an address a search result gave; search for it first")
        self._spend("pages", self._settings.max_fetches, ToolError)
        try:
            page = web.fetch(url)
        except WebRefusedError as error:
            raise ToolError(f"{error}; use the search result's snippet instead") from None
        meta = "\n".join(f"{key}: {value}" for key, value in page.meta)
        text = "\n".join(filter(None, (meta, page.text)))
        ref = self._source(
            "page",
            page.final_url,
            title=page.title,
            text=text,
            retrieved_at=page.retrieved_at,
            content_sha256=page.sha256,
        )
        self._allowed.add(_fragmentless(page.final_url))
        return _opened(ref, page, meta)

    def _spend(self, what: str, limit: int, refusal: type[ToolError]) -> None:
        if self._used[what] >= limit:
            raise refusal(f"no more {what} for this document (the limit is {limit}); submit what you have")
        self._used[what] += 1

    def _online(self) -> Web:
        if self._web is None:
            raise ToolError("the web is off for this document")
        return self._web

    def _source(  # noqa: PLR0913
        self,
        kind: Literal["search", "page"],
        url: str,
        *,
        title: str | None,
        text: str,
        retrieved_at: datetime,
        content_sha256: str,
    ) -> str:
        seen = (kind, url, content_sha256)
        if seen in self._refs:
            return self._refs[seen]
        ref = self._refs[seen] = f"W{len(self._seen) + 1}"
        source = WebSource(
            ref=ref, kind=kind, url=url, title=title, retrieved_at=retrieved_at, content_sha256=content_sha256
        )
        self._seen[ref] = _Seen(source, text)
        return ref

    def _submit(self, arguments: _Arguments) -> str:
        checks = ValueChecks(self._regions, self._today)
        for key in arguments:
            if key not in _FIELDS:
                checks.problems.append(
                    f"{key[:_SHOWN]!r}: unknown field; the fields are {', '.join(_FIELDS)}"
                )
        record = Submission(
            title=checks.title(_optional(checks, arguments, "title")),
            creators=checks.creators(_creators(checks, arguments.get("creators"))) or (),
            publisher=checks.name("publisher", _optional(checks, arguments, "publisher")),
            issued=checks.issued(_optional(checks, arguments, "issued")),
            notes=checks.notes(_optional(checks, arguments, "notes")),
        )
        self.problems = tuple(checks.problems)
        if self.problems:
            listed = "\n".join(f"- {problem}" for problem in self.problems)
            raise ToolError(f"the record was not recorded; fix every problem and submit again:\n{listed}")
        self.accepted = record
        return "Recorded."

    def _logged(self, name: str, run: Callable[[_Arguments], str]) -> Callable[[_Arguments], str]:
        def logged(arguments: _Arguments) -> str:
            try:
                reply = run(arguments)
            except ToolError as error:
                kept = _WITHHELD if isinstance(error, _UnsentQueryError) else arguments
                self._log(name, kept, "rejected", f"error: {error}")
                raise
            self._log(name, arguments, "ok", reply)
            return reply

        return logged

    def _log(self, tool: str, arguments: _Arguments, outcome: Literal["ok", "rejected"], reply: str) -> None:
        shown = json.dumps(arguments, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        self._calls.append(
            ToolCall(tool=tool, arguments=shown[:ARGUMENTS_MAX], outcome=outcome, detail=reply[:DETAIL_MAX])
        )


def _whole(arguments: _Arguments, name: str, default: int | None) -> int:
    value = arguments.get(name)
    value = default if value is None else value
    if value is None:
        raise ToolError(f"give {name}, a whole number")
    if not isinstance(value, int) or isinstance(value, bool):
        raise ToolError(f"{name} must be a whole number")
    return value


def _string(arguments: _Arguments, name: str) -> str:
    value = arguments.get(name)
    if not isinstance(value, str):
        raise ToolError(f"{name} must be a string")
    return value


def _counted(count: int, unit: str) -> str:
    return f"{count} {unit}" if count == 1 else f"{count} {unit}s"


def _context(text: str, start: int, end: int) -> str:
    left, right = max(0, start - FIND_CONTEXT), min(len(text), end + FIND_CONTEXT)
    return f"{'…' if left else ''}{' '.join(text[left:right].split())}{'…' if right < len(text) else ''}"


def _fragmentless(url: str) -> str:
    return url.strip().split("#", 1)[0]


def _optional(checks: ValueChecks, arguments: _Arguments, name: str) -> str | None:
    value = arguments.get(name)
    if value is not None and not isinstance(value, str):
        checks.problems.append(f"{name}: must be a string or null")
        return None
    return value


def _creators(checks: ValueChecks, raw: object) -> list[CreatorName]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        checks.problems.append("creators: must be a list")
        return []
    creators: list[CreatorName] = []
    for index, item in enumerate(cast("list[Any]", raw)):
        try:
            creators.append(CreatorName.model_validate(item))
        except ValidationError:
            kinds, roles = ", ".join(CreatorKind), ", ".join(CreatorRole)
            checks.problems.append(
                f"creators[{index}]: needs a name, a kind ({kinds}), and a role ({roles}), and nothing else"
            )
    return creators


def _opened(ref: str, page: WebPage, meta: str) -> str:
    lines = [f"[{ref}] {page.final_url}", f"Title: {page.title or 'none'}"]
    if meta:
        cut = len(meta) > SHOWN_CHARS
        lines += [
            "Metadata:",
            meta[:SHOWN_CHARS] + (f' […; find with source "{ref}" searches the rest]' if cut else ""),
        ]
    if page.truncated:
        lines.append(
            f"The page was longer than {MAX_BODY >> 20} MiB and was cut there: what follows is what was read."
        )
    length = len(page.text)
    if length > SHOWN_CHARS:
        lines.append(
            f"Text, the first {SHOWN_CHARS:,} of {length:,} characters "
            f'(find with source "{ref}" searches the rest):'
        )
    else:
        lines.append("Text:")
    lines.append(page.text[:SHOWN_CHARS] or "(no visible text)")
    return "\n".join(lines)
