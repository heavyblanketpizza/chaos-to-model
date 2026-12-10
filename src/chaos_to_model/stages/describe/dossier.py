import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from chaos_to_model.core.curation import SEPARATOR
from chaos_to_model.core.metadata import colophon_pages
from chaos_to_model.stages.describe.prompt import TASK
from chaos_to_model.store.rows import BlockRow, CatalogRow, Identifier

MAX_HEADINGS = 30
CONTENTS_CHARS = 1000

_MISSING = "missing"
_IN_THE_FILE = "In the file  "
_FIRST_LINE_FIELDS = 5
_MORE = " …"
_HEADING_JOIN = " · "


@dataclass(frozen=True, slots=True)
class DocumentView:
    media_type: str
    names: tuple[str, ...]
    pages: tuple[tuple[str, ...], ...]
    paginated: bool
    language: str | None
    language_share: float | None
    catalog: CatalogRow
    headings: tuple[str, ...]
    web_off: str | None

    @property
    def unit(self) -> Literal["page", "part"]:
        return "page" if self.paginated else "part"


def page_texts(
    blocks: Sequence[BlockRow], *, paginated: bool, page_chars: int
) -> tuple[tuple[str, ...], ...]:
    if not paginated:
        whole = SEPARATOR.join(block.text for block in blocks)
        return tuple((part,) for part in _parts(whole, page_chars)) if whole else ()
    return tuple(_parts(text, page_chars) for text in _pages(blocks))


def _pages(blocks: Sequence[BlockRow]) -> list[str]:
    if not blocks:
        return []
    pieces: defaultdict[int, list[str]] = defaultdict(list)
    page = last = 1
    for block in blocks:
        marks = [(start.page, start.start) for start in block.page_starts or ()]
        marks = marks or [(block.pages[0] if block.pages else page, 0)]
        ends = [*(offset for _, offset in marks[1:]), len(block.text)]
        runs: list[tuple[int, str]] = []
        for (listed, _), begin, end in zip(marks, [0, *ends[:-1]], ends, strict=True):
            page = max(page, listed)
            text = block.text[begin:end]
            if runs and runs[-1][0] == page:
                runs[-1] = (page, runs[-1][1] + text)
            else:
                runs.append((page, text))
        for number, text in runs:
            if trimmed := text.rstrip():
                pieces[number].append(trimmed)
        last = max(last, page, *block.pages)
    return [SEPARATOR.join(pieces.get(number, [])) for number in range(1, last + 1)]


def _parts(text: str, size: int) -> tuple[str, ...]:
    parts: list[str] = []
    start = 0
    while len(text) - start > size:
        limit = start + size
        end = next((index + 1 for index in range(limit - 1, start, -1) if text[index].isspace()), limit)
        parts.append(text[start:end])
        start = end
    parts.append(text[start:])
    return tuple(parts)


def render(view: DocumentView) -> str:
    unit = view.unit
    likely = colophon_pages(["".join(parts) for parts in view.pages])
    candidates = f"likely: {', '.join(map(str, likely))}" if likely else "none found"
    web = (
        "available: search and open pages"
        if view.web_off is None
        else f"off for this document: {view.web_off}"
    )
    return "\n".join(
        [
            f"Document  {_document(view, unit)}",
            _in_the_file(view.catalog),
            f"Found in the text  {_identifiers(view.catalog)}",
            f"Metadata {unit}s  {candidates}",
            f"Contents  {_contents(view.headings)}",
            f"Web  {web}",
            *_page_lines(view, unit, likely),
            f"Task  {TASK}",
        ]
    )


def one_line(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _document(view: DocumentView, unit: str) -> str:
    count = len(view.pages)
    if view.language is None or view.language_share is None:
        language = "language unknown"
    else:
        language = f"language {view.language} ({view.language_share:.0%})"
    names = ", ".join(unicodedata.normalize("NFC", name) for name in view.names) or _MISSING
    return f"{names} · {view.media_type} · {count} {unit}{'' if count == 1 else 's'} · {language}"


def _in_the_file(row: CatalogRow) -> str:
    made_with = " / ".join(
        filter(None, (one_line(tool) for tool in (row.creator_tool or "", row.pdf_producer or "")))
    )
    shown = {
        "title": one_line(row.title or ""),
        "author": "; ".join(filter(None, map(one_line, row.authors))),
        "publisher": one_line(row.publisher or ""),
        "date": one_line(row.issued or ""),
        "subject": one_line(row.subject or ""),
        "keywords": ", ".join(filter(None, map(one_line, row.keywords or ()))),
        "made with": made_with,
        "created": one_line(row.created or ""),
        "modified": one_line(row.modified or ""),
    }
    if shown["title"]:
        shown["title"] += f" ({'first heading' if row.title_source == 'heading' else 'embedded'})"
    cells = [f"{label}: {value or _MISSING}" for label, value in shown.items()]
    first, rest = cells[:_FIRST_LINE_FIELDS], cells[_FIRST_LINE_FIELDS:]
    return f"{_IN_THE_FILE}{' | '.join(first)} |\n{' ' * len(_IN_THE_FILE)}{' | '.join(rest)}"


def _identifiers(row: CatalogRow) -> str:
    found = (
        row.identifiers
        if row.identifiers is not None
        else tuple(Identifier(scheme="isbn", value=isbn) for isbn in row.isbns)
    )
    return (
        " · ".join(f"{identifier.scheme.upper()} {identifier.value}" for identifier in found) or "none found"
    )


def _contents(headings: Sequence[str]) -> str:
    lines = [line for line in map(one_line, headings) if line]
    if not lines:
        return "none found"
    shown = lines[:MAX_HEADINGS]
    joined = _HEADING_JOIN.join(shown)
    if len(shown) == len(lines) and len(joined) <= CONTENTS_CHARS:
        return joined
    room = CONTENTS_CHARS - len(_MORE)
    kept: list[str] = []
    for line in shown:
        if len(_HEADING_JOIN.join([*kept, line])) > room:
            break
        kept.append(line)
    return (_HEADING_JOIN.join(kept) or lines[0][:room]) + _MORE


def _page_lines(view: DocumentView, unit: str, likely: Sequence[int]) -> list[str]:
    if not any(part.strip() for parts in view.pages for part in parts):
        return [f"{unit.capitalize()}s  No text could be read from this document."]
    second = likely[0] if likely else len(view.pages)
    return [_page_line(view, number, unit) for number in dict.fromkeys((1, second))]


def _page_line(view: DocumentView, number: int, unit: str) -> str:
    first, *later = view.pages[number - 1]
    label = f"{unit.capitalize()} {number} of {len(view.pages)}"
    if later:
        label += f", part 1 of {len(later) + 1}"
    line = f"{label}  {first.rstrip() or f'No text on this {unit}.'}"
    if number == 1 and not later:
        line += f"  (This {unit} is shown in full; do not read it again.)"
    return line
