import bisect
import hashlib
import re
import statistics
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import groupby, pairwise
from typing import ClassVar, cast

from chaos_to_model.adapters.docling_json import OCR_SCALE, VLM_SCALE, page_sizes, raster_dpi
from chaos_to_model.adapters.pdfium import PdfCorruptError, text_layers
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.adapters.textfix import fix_text
from chaos_to_model.config import ComposeConfig
from chaos_to_model.core.curation import (
    CHART,
    FIGURE,
    HEADER,
    HEADINGS,
    SEPARATOR,
    TITLE,
    FigureKind,
    SectionKind,
)
from chaos_to_model.core.digest import Digest
from chaos_to_model.core.lineage import Lineage, Step
from chaos_to_model.core.multimodal import (
    AssetRole,
    Segment,
    asset_segment,
    estimated_image_tokens,
    text_segment,
)
from chaos_to_model.linebreaks import Breaks, LineEnds, breaks, line_ends, trusted
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from chaos_to_model.scripts import HAN_AND_KANA, script_of
from chaos_to_model.stages.common import PROCESS_WORKERS, document_lineage, step
from chaos_to_model.store.arrow import table_to_rows
from chaos_to_model.store.rows import (
    AssetRow,
    BlockRow,
    ChunkRow,
    CompositionRow,
    ElementRow,
    FigureRow,
    ObjectRow,
    PageFrame,
    PageStart,
    SectionRow,
    TableName,
    make_object,
)
from chaos_to_model.text import normalize

COMPOSE_VERSION = 10

_BODY = "body"
_PICTURE = "picture"
_TABLE = "table"
_PAGE_FIGURE = "page:"
_FIGURE_TEXT = frozenset({FigureKind.CHART, FigureKind.TABLE, FigureKind.DIAGRAM, FigureKind.MAP})
_PAGE_TEXT = frozenset({FigureKind.PHOTOGRAPH, FigureKind.ILLUSTRATION})
_DATA_KINDS = frozenset({FigureKind.CHART, FigureKind.TABLE})
_WITH_ITS_PICTURE = frozenset({"caption", "footnote"})
_SPACELESS = HAN_AND_KANA | {"Hangul"}
_PROSE = 2
_CONTINUABLE = frozenset({"text", "paragraph", "list_item"})
_KEEP_LINES = frozenset({"code", _TABLE, CHART})
_WRAPPED = frozenset({"text", "paragraph", "list_item", "caption", "footnote"})
_TERMINAL = frozenset('.!?。！？…:"”’)]」』')  # noqa: RUF001
_SENTENCE_END = re.compile(r"[.!?](?=\s)|[。！？]")  # noqa: RUF001
_WHITESPACE = re.compile(r"\s+")
_LEADER = re.compile("�{2,}(?=[ \t]*\\d{1,4}(?!\\d))")
_NOT_A_LETTER = re.compile(r"[\W\d_]+")
_EDGE = 0.1
_TAB_CHARS = 3
_TAB_PAGES = 3
_TAB_ALIGNMENT = 0.02
_SEAM_MARKS = tuple(map(chr, range(0xFDD0, 0xFDF0)))

type PageStarts = tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class BlockDraft:
    element_ids: tuple[str, ...]
    label: str
    level: int | None
    pages: tuple[int, ...]
    text: str
    lineage: Lineage
    page_starts: PageStarts
    floats: bool = False
    segments: tuple[Segment, ...] = ()
    asset_ids: tuple[str, ...] = ()
    image_tokens: int = 0
    picture_ref: str | None = None


@dataclass(frozen=True, slots=True)
class SectionDraft:
    section_no: int
    parent_no: int | None
    level: int
    title: str | None
    path: tuple[str, ...]
    kind: SectionKind
    first_block: int
    last_block: int


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    section_no: int
    first_block: int
    last_block: int


def build_blocks(  # noqa: PLR0913
    elements: Sequence[ElementRow],
    *,
    max_chars: int,
    widths: Mapping[tuple[str, int], float] | None = None,
    ends: Mapping[int, LineEnds] | None = None,
    figures: Sequence[FigureRow] = (),
    assets: Sequence[AssetRow] = (),
    include_page_assets: bool = False,
) -> list[BlockDraft]:
    order = _in_reading_order(
        elements, widths or {}, figures, assets, include_page_assets=include_page_assets
    )
    drafts = [
        first if isinstance(first, BlockDraft) else _item_block(cast("list[ElementRow]", [first, *rest]))
        for _, (first, *rest) in groupby(order, key=_item_of)
    ]
    joined = close_up(
        _join_continuations([draft for draft in drafts if draft.text or draft.asset_ids]), ends or {}
    )
    return [piece for draft in joined for piece in _split(draft, max_chars)]


class _AssetIndex:
    def __init__(self, assets: Sequence[AssetRow]) -> None:
        self._by_page: dict[tuple[str | None, str, int | None], AssetRow] = {}
        self._by_parse: dict[tuple[str, str], AssetRow] = {}
        self._unscoped: dict[str, AssetRow] = {}
        self.page_assets: defaultdict[int, list[AssetRow]] = defaultdict(list)
        for asset in assets:
            if asset.role is AssetRole.PAGE:
                continue
            self._by_page.setdefault((asset.parse_id, asset.anchor, asset.page_no), asset)
            if asset.parse_id is not None:
                self._by_parse.setdefault((asset.parse_id, asset.anchor), asset)
            else:
                self._unscoped.setdefault(asset.anchor, asset)
            if asset.anchor.startswith("vector:") and asset.page_no is not None:
                self.page_assets[asset.page_no].append(asset)

    def match(self, parse_id: str, anchor: str, page_no: int | None) -> AssetRow | None:
        exact = self._by_page.get((parse_id, anchor, page_no))
        if exact is not None:
            return exact
        if page_no is not None:
            unpaged = self._by_page.get((parse_id, anchor, None))
            if unpaged is not None:
                return unpaged
        else:
            parsed = self._by_parse.get((parse_id, anchor))
            if parsed is not None:
                return parsed
        return self._unscoped.get(anchor)


def _index_figure_drafts(
    figures: Sequence[FigureRow],
    index: _AssetIndex,
) -> tuple[defaultdict[int, list[BlockDraft]], defaultdict[tuple[str, str, int | None], list[BlockDraft]]]:
    anchored: defaultdict[tuple[str, str, int | None], list[BlockDraft]] = defaultdict(list)
    pages: defaultdict[int, list[BlockDraft]] = defaultdict(list)
    for row in sorted(figures, key=lambda row: (row.parse_id, row.anchor, row.part != "description")):
        if index.match(row.parse_id, row.anchor, row.page_no) is not None:
            continue
        label = FIGURE if row.part == "description" else CHART if row.kind is FigureKind.CHART else _TABLE
        text = _tidy(fix_text(row.text), label)
        located = () if row.page_no is None else (row.page_no,)
        draft = BlockDraft(
            element_ids=(),
            label=label,
            level=None,
            pages=located,
            text=text,
            lineage=row.lineage,
            page_starts=_page_starts([(page, 0) for page in located], len(text)),
            floats=True,
        )
        if row.anchor.startswith(_PAGE_FIGURE) and row.page_no is not None:
            pages[row.page_no].append(draft)
        else:
            anchored[row.parse_id, row.anchor, row.page_no].append(draft)
    return pages, anchored


def _flush_before(
    page_no: int,
    pages: defaultdict[int, list[BlockDraft]],
    page_assets: defaultdict[int, list[AssetRow]],
    order: list[ElementRow | BlockDraft],
) -> None:
    for page in sorted(page for page in pages if page < page_no):
        order.extend(pages.pop(page))
    for page in sorted(page for page in page_assets if page < page_no):
        order.extend(_asset_block(asset) for asset in page_assets.pop(page))


def _append_picture_item(
    element: ElementRow,
    index: _AssetIndex,
    anchored: defaultdict[tuple[str, str, int | None], list[BlockDraft]],
    emitted_assets: set[str],
    order: list[ElementRow | BlockDraft],
) -> None:
    matched = index.match(element.parse_id, element.self_ref, element.page_no)
    if matched is not None and matched.id not in emitted_assets:
        emitted_assets.add(matched.id)
        order.append(_asset_block(matched, element_id=element.id))
        return
    drafts = anchored.pop((element.parse_id, element.self_ref, element.page_no), ()) or (
        anchored.pop((element.parse_id, element.self_ref, None), ()) if element.page_no is not None else ()
    )
    if drafts:
        order.extend(replace(draft, element_ids=(element.id,)) for draft in drafts)


def _append_trailing_assets(
    assets: Sequence[AssetRow],
    emitted_assets: set[str],
    *,
    include_page_assets: bool,
    order: list[ElementRow | BlockDraft],
) -> None:
    for asset in assets:
        if (
            asset.role is not AssetRole.PAGE
            and asset.id not in emitted_assets
            and not asset.anchor.startswith("vector:")
            and (asset.role is AssetRole.FIGURE or asset.anchor.startswith(("markup:", "epub:")))
        ):
            emitted_assets.add(asset.id)
            order.append(_asset_block(asset))
    if include_page_assets and not emitted_assets:
        for asset in assets:
            if asset.role is AssetRole.PAGE and asset.id not in emitted_assets:
                emitted_assets.add(asset.id)
                order.append(_asset_block(asset))


def _in_reading_order(
    elements: Sequence[ElementRow],
    widths: Mapping[tuple[str, int], float],
    figures: Sequence[FigureRow],
    assets: Sequence[AssetRow] = (),
    *,
    include_page_assets: bool = False,
) -> list[ElementRow | BlockDraft]:
    tabs = thumb_tabs(elements, widths)
    read = {(row.parse_id, row.anchor) for row in figures if row.part == "data"}
    kinds = {
        (row.parse_id, row.anchor): row.kind
        for row in figures
        if row.kind not in _DATA_KINDS or (row.parse_id, row.anchor) in read
    }
    index = _AssetIndex(assets)
    page_assets = index.page_assets
    pages, anchored = _index_figure_drafts(figures, index)
    order: list[ElementRow | BlockDraft] = []
    emitted_assets: set[str] = set()
    for element in elements:
        if element.page_no is not None:
            _flush_before(element.page_no, pages, page_assets, order)
        if _admitted(element, kinds) and element.id not in tabs:
            order.append(element)
        if element.label == _PICTURE:
            _append_picture_item(element, index, anchored, emitted_assets, order)
    for page in sorted(pages):
        order.extend(pages[page])
    for page in sorted(page_assets):
        order.extend(_asset_block(asset) for asset in page_assets[page])
    _append_trailing_assets(assets, emitted_assets, include_page_assets=include_page_assets, order=order)
    return order


def _asset_block(asset: AssetRow, *, element_id: str | None = None) -> BlockDraft:
    located = () if asset.page_no is None else (asset.page_no,)
    segment = asset_segment(
        asset.asset_sha256,
        asset.role,
        caption_text=asset.caption_text,
        raw_bbox=asset.raw_bbox,
        element_ref=asset.anchor,
    )
    return BlockDraft(
        element_ids=() if element_id is None else (element_id,),
        label=asset.role.value,
        level=None,
        pages=located,
        text="",
        lineage=asset.lineage,
        page_starts=(),
        floats=True,
        segments=(segment,),
        asset_ids=(asset.asset_sha256,),
        image_tokens=estimated_image_tokens(asset.width, asset.height),
        picture_ref=asset.anchor,
    )


def _item_of(entry: ElementRow | BlockDraft) -> tuple[str, ...]:
    return ("figure", str(id(entry))) if isinstance(entry, BlockDraft) else (entry.parse_id, entry.self_ref)


def thumb_tabs(elements: Sequence[ElementRow], widths: Mapping[tuple[str, int], float]) -> frozenset[str]:
    places: defaultdict[str, list[tuple[float, ElementRow]]] = defaultdict(list)
    for element in elements:
        text = element.text.strip()
        width = widths.get((element.parse_id, element.page_no)) if element.page_no is not None else None
        if not width or element.bbox is None or not 0 < len(text) <= _TAB_CHARS:
            continue
        left, right = element.bbox.l / width, element.bbox.r / width
        if right > _EDGE and left < 1 - _EDGE:
            continue
        places[text].append((left, element))
    tabs: set[str] = set()
    for placed in places.values():
        centre = statistics.median(left for left, _ in placed)
        aligned = [element for left, element in placed if abs(left - centre) <= _TAB_ALIGNMENT]
        if len({element.page_no for element in aligned}) >= _TAB_PAGES:
            tabs.update(element.id for element in aligned)
    return frozenset(tabs)


def close_up(drafts: Sequence[BlockDraft], ends: Mapping[int, LineEnds]) -> list[BlockDraft]:
    found = [
        breaks(draft.text, draft.page_starts, ends) if ends and draft.label in _WRAPPED else Breaks((), 0)
        for draft in drafts
    ]
    if not trusted(found):
        return list(drafts)
    return [_without(draft, spaces.bare) for draft, spaces in zip(drafts, found, strict=True)]


def _without(draft: BlockDraft, spaces: Sequence[int]) -> BlockDraft:
    if not spaces:
        return draft
    dropped = set(spaces)
    text = "".join(char for index, char in enumerate(draft.text) if index not in dropped)
    starts = tuple((page, start - bisect.bisect_left(spaces, start)) for page, start in draft.page_starts)
    return replace(draft, text=text, page_starts=starts)


def _admitted(element: ElementRow, kinds: Mapping[tuple[str, str], FigureKind]) -> bool:
    if element.content_layer != _BODY or element.label == _PICTURE or not element.text.strip():
        return False
    if element.picture_ref is None or element.label in _WITH_ITS_PICTURE:
        return True
    kind = kinds.get((element.parse_id, element.picture_ref))
    return kind not in _FIGURE_TEXT and (kind in _PAGE_TEXT or reads_as_prose(element.text))


def reads_as_prose(text: str) -> bool:
    words = sum(any(char.isalpha() for char in word) for word in text.split())
    return words >= _PROSE or sum(char.isalpha() and script_of(char) in _SPACELESS for char in text) >= _PROSE


def _item_block(parts: Sequence[ElementRow]) -> BlockDraft:
    first = parts[0]
    pages = tuple(sorted({part.page_no for part in parts if part.page_no is not None}))
    if len(parts) > 1 and all(part.char_span is not None for part in parts):
        text, starts = _join_slices(parts)
    else:
        text = _tidy(fix_text(first.text), first.label)
        starts = _page_starts([(pages[0], 0)] if pages else [], len(text))
    return BlockDraft(
        element_ids=tuple(part.id for part in parts),
        label=first.label,
        level=first.level,
        pages=pages,
        text=text,
        lineage=Lineage.merge(part.lineage for part in parts),
        page_starts=starts,
        floats=first.picture_ref is not None and first.label in _WITH_ITS_PICTURE,
        picture_ref=first.picture_ref,
    )


def _join_slices(parts: Sequence[ElementRow]) -> tuple[str, PageStarts]:
    joiners = ["", *(" " if _gap(before, after) else "" for before, after in pairwise(parts))]
    texts = [joiner + part.text for joiner, part in zip(joiners, parts, strict=True)]
    label = parts[0].label
    mark = next((mark for mark in _SEAM_MARKS if not any(mark in text for text in texts)), None)
    pieces = [] if mark is None else fix_text(mark.join(texts)).split(mark)
    if len(pieces) != len(parts):
        text = _tidy(fix_text("".join(texts)), label)
        return text, _page_starts([(parts[0].page_no, 0)], len(text))
    text = _tidy("".join(pieces), label)
    starts = (
        (part.page_no, _visible_from(text, len(_tidy("".join(pieces[:index]), label))))
        for index, part in enumerate(parts)
    )
    return text, _page_starts(starts, len(text))


def _gap(before: ElementRow, after: ElementRow) -> bool:
    return (
        before.char_span is not None
        and after.char_span is not None
        and after.char_span[0] > before.char_span[1]
    )


def _tidy(text: str, label: str) -> str:
    text = _LEADER.sub(lambda leader: "…" * len(leader[0]), text)
    if label not in _KEEP_LINES:
        return _WHITESPACE.sub(" ", text).strip()
    return "\n".join(line.rstrip() for line in text.split("\n")).strip("\n")


def _visible_from(text: str, offset: int) -> int:
    while offset < len(text) and text[offset].isspace():
        offset += 1
    return offset


def _page_starts(starts: Iterable[tuple[int | None, int]], length: int) -> PageStarts:
    kept: list[tuple[int, int]] = []
    for page, start in starts:
        if page is None or start >= length:
            continue
        if kept and kept[-1][1] == start:
            kept.pop()
        if not kept or kept[-1][0] != page:
            kept.append((page, start))
    return tuple(kept)


def _join_continuations(drafts: Sequence[BlockDraft]) -> list[BlockDraft]:
    joined: list[BlockDraft] = []
    held: list[BlockDraft] = []
    for draft in drafts:
        if draft.floats:
            held.append(draft)
            continue
        continued = _continuation(joined[-1], draft) if joined else None
        if continued is None:
            joined.extend(held)
            held.clear()
            joined.append(draft)
        else:
            joined[-1] = continued
    joined.extend(held)
    return joined


def _continuation(before: BlockDraft, after: BlockDraft) -> BlockDraft | None:
    if before.label not in _CONTINUABLE or after.label not in _CONTINUABLE:
        return None
    if not before.pages or not after.pages or after.pages[0] != before.pages[-1] + 1:
        return None
    if (text := join_across_break(before.text, after.text)) is None:
        return None
    offset = len(text) - len(after.text)
    shifted = ((page, offset + start) for page, start in after.page_starts)
    return replace(
        before,
        element_ids=before.element_ids + after.element_ids,
        pages=tuple(sorted({*before.pages, *after.pages})),
        text=text,
        lineage=Lineage.merge([before.lineage, after.lineage]),
        page_starts=_page_starts([*before.page_starts, *shifted], len(text)),
    )


def join_across_break(before: str, after: str) -> str | None:
    last, first = before[-1], after[0]
    if last in _TERMINAL:
        return None
    if unicodedata.category(first) == "Ll":
        if last == "-" and len(before) > 1 and before[-2].isalpha():
            return before[:-1] + after
        return f"{before} {after}"
    scripts = {script_of(last), script_of(first)}
    if scripts == {"Hangul"}:
        return f"{before} {after}"
    if scripts <= HAN_AND_KANA:
        return before + after
    return None


def _split(draft: BlockDraft, max_chars: int) -> Iterator[BlockDraft]:
    if len(draft.text) <= max_chars:
        yield draft
        return
    lines = draft.label in _KEEP_LINES
    rest, offset = draft.text, 0
    while len(rest) > max_chars:
        cut = _cut(rest[:max_chars], lines=lines)
        if piece := rest[:cut].rstrip():
            yield _piece(draft, piece, offset)
        at_line = lines and rest[cut : cut + 1] == "\n"
        kept = rest[cut:].lstrip("\n" if at_line else None)
        offset += len(rest) - len(kept)
        rest = kept
    if rest:
        yield _piece(draft, rest, offset)


def _piece(draft: BlockDraft, text: str, offset: int) -> BlockDraft:
    starts = _page_starts(((page, max(start - offset, 0)) for page, start in draft.page_starts), len(text))
    pages = tuple(sorted({page for page, _ in starts})) or draft.pages
    return replace(draft, text=text, page_starts=starts, pages=pages)


def _cut(window: str, *, lines: bool) -> int:
    if lines and (newline := window.rfind("\n")) > 0:
        return newline
    if ends := [match.end() for match in _SENTENCE_END.finditer(window)]:
        return ends[-1]
    space = window.rfind(" ")
    return space if space > 0 else len(window)


_KIND_TITLES: dict[SectionKind, tuple[str, ...]] = {
    SectionKind.TOC: (
        "contents", "tableofcontents", "목차", "차례", "目次", "目录", "目錄", "inhalt", "inhaltsverzeichnis",
        "tabledesmatières", "sommaire", "contenido", "contenidos", "indice", "índice", "sumario",
    ),
    SectionKind.INDEX: (
        "index", "subjectindex", "nameindex", "indexofnames", "generalindex", "찾아보기", "색인", "索引",
        "register", "sachregister", "stichwortverzeichnis", "personenregister",
    ),
    SectionKind.REFERENCES: (
        "references", "bibliography", "workscited", "literaturecited", "참고문헌", "参考文献", "literatur",
        "literaturverzeichnis", "bibliographie", "références", "bibliografía", "bibliografia",
    ),
}  # fmt: skip
_KINDS = {title: kind for kind, titles in _KIND_TITLES.items() for title in titles}
_COPYRIGHT_MARKERS = (
    "©", "ⓒ", "copyright", "all rights reserved", "isbn",
    "저작권", "무단 전재", "무단전재", "版权所有", "著作権",
)  # fmt: skip
_FRONT_MAX_CHARS = 4_000


def section_kind(title: str | None) -> SectionKind:
    return _KINDS.get(_NOT_A_LETTER.sub("", (title or "").casefold()), SectionKind.BODY)


def build_sections(blocks: Sequence[BlockDraft], *, h1_titles: bool = False) -> list[SectionDraft]:
    sections: list[SectionDraft] = []
    headers: list[SectionDraft] = []
    below_titles = int(h1_titles and sum(block.label == TITLE for block in blocks) > 1)
    for index, block in enumerate(blocks):
        if block.label not in HEADINGS:
            if sections:
                sections[-1] = replace(sections[-1], last_block=index)
            else:
                sections.append(SectionDraft(0, None, 0, None, (), SectionKind.BODY, index, index))
            continue
        level = 1 if block.label == TITLE else (block.level or 1) + below_titles
        while headers and headers[-1].level >= level:
            headers.pop()
        parent = headers[-1] if headers else None
        kind = section_kind(block.text)
        if kind is SectionKind.BODY and parent is not None:
            kind = parent.kind
        section = SectionDraft(
            section_no=len(sections),
            parent_no=None if parent is None else parent.section_no,
            level=level,
            title=block.text,
            path=(block.text,) if parent is None else (*parent.path, block.text),
            kind=kind,
            first_block=index,
            last_block=index,
        )
        sections.append(section)
        headers.append(section)
    if len(sections) > 1 and sections[0].kind is SectionKind.BODY and _front_matter(blocks, sections[0]):
        sections[0] = replace(sections[0], kind=SectionKind.FRONT)
    return sections


def _front_matter(blocks: Sequence[BlockDraft], section: SectionDraft) -> bool:
    text = " ".join(block.text for block in blocks[section.first_block : section.last_block + 1]).casefold()
    return len(text) <= _FRONT_MAX_CHARS and any(marker in text for marker in _COPYRIGHT_MARKERS)


def build_chunks(
    blocks: Sequence[BlockDraft], sections: Sequence[SectionDraft], target: int
) -> list[ChunkDraft]:
    chunks: list[ChunkDraft] = []
    for section in sections:
        current: list[int] = []
        size = 0
        for unit in _bound_units(blocks, section.first_block, section.last_block):
            length = _unit_length(blocks, unit)
            only_headers = all(blocks[member].label in HEADINGS for member in current)
            if current and size + len(SEPARATOR) + length > target and not only_headers:
                chunks.append(ChunkDraft(section.section_no, current[0], current[-1]))
                current, size = [], 0
            size = size + len(SEPARATOR) + length if current else length
            current.extend(unit)
        if current:
            chunks.append(ChunkDraft(section.section_no, current[0], current[-1]))
    return chunks


def _bound_units(blocks: Sequence[BlockDraft], first: int, last: int) -> list[list[int]]:
    units: list[list[int]] = []
    index = first
    while index <= last:
        block = blocks[index]
        if block.label == "caption" and index + 1 <= last and blocks[index + 1].asset_ids:
            unit = [index, index + 1]
            fig_ref = blocks[index + 1].picture_ref
            cursor = index + 2
            while cursor <= last and fig_ref is not None and blocks[cursor].picture_ref == fig_ref:
                unit.append(cursor)
                cursor += 1
            units.append(unit)
            index = cursor
        elif block.asset_ids:
            unit = [index]
            fig_ref = block.picture_ref
            cursor = index + 1
            while cursor <= last:
                nxt = blocks[cursor]
                if fig_ref is not None and nxt.picture_ref == fig_ref:
                    unit.append(cursor)
                    cursor += 1
                elif (
                    nxt.label == "caption"
                    and nxt.picture_ref is None
                    and not (cursor + 1 <= last and blocks[cursor + 1].asset_ids)
                ):
                    unit.append(cursor)
                    cursor += 1
                    break
                else:
                    break
            units.append(unit)
            index = cursor
        else:
            units.append([index])
            index += 1
    return units


def _unit_length(blocks: Sequence[BlockDraft], unit: Sequence[int]) -> int:
    return sum(len(blocks[idx].text) + blocks[idx].image_tokens * 2 for idx in unit) + len(SEPARATOR) * (
        len(unit) - 1
    )


@dataclass(frozen=True, slots=True)
class ParseFrame:
    route: str
    sizes: Mapping[int, tuple[float, float]]


def render_dpi_for(route: str, media: MediaType) -> float | None:
    if route.startswith("vlm:"):
        return raster_dpi(VLM_SCALE)
    if route == "standard_force_ocr" or media.image:
        return raster_dpi(OCR_SCALE)
    return None


def page_frames(
    elements: Sequence[ElementRow],
    parses: Mapping[str, ParseFrame],
    rotations: Mapping[int, int],
    media: MediaType,
) -> tuple[PageFrame, ...]:
    read_by: dict[int, str] = {}
    for element in elements:
        if element.page_no is not None:
            read_by.setdefault(element.page_no, element.parse_id)
    return tuple(
        PageFrame(
            page=page,
            width=size[0],
            height=size[1],
            rotation=rotations.get(page, 0),
            render_dpi=render_dpi_for(parse.route, media),
        )
        for page, parse_id in sorted(read_by.items())
        if (parse := parses.get(parse_id)) is not None and (size := parse.sizes.get(page)) is not None
    )


def digest_text(text: str) -> str:
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def composition_rows(  # noqa: PLR0913
    doc_sha256: str,
    blocks: Sequence[BlockDraft],
    sections: Sequence[SectionDraft],
    chunks: Sequence[ChunkDraft],
    *,
    producer: str,
    compose_step: Step,
    document: Lineage,
    frames: Sequence[PageFrame],
) -> dict[TableName, Sequence[ObjectRow]]:
    section_of = {
        index: section.section_no
        for section in sections
        for index in range(section.first_block, section.last_block + 1)
    }

    def _block_segments(block: BlockDraft) -> tuple[Segment, ...]:
        if block.segments:
            return block.segments
        return (text_segment(block.text),) if block.text else ()

    block_rows = [
        make_object(
            BlockRow,
            producer=producer,
            lineage=block.lineage.extend(compose_step),
            doc_sha256=doc_sha256,
            block_no=index,
            section_no=section_of[index],
            element_ids=block.element_ids,
            label=block.label,
            pages=block.pages,
            text=block.text,
            norm_sha256=digest_text(block.text),
            page_starts=tuple(PageStart(page=page, start=start) for page, start in block.page_starts),
            segments=_block_segments(block),
            asset_ids=block.asset_ids,
        )
        for index, block in enumerate(blocks)
    ]
    section_rows = [
        make_object(
            SectionRow,
            producer=producer,
            lineage=Lineage.merge(
                row.lineage for row in block_rows[section.first_block : section.last_block + 1]
            ),
            doc_sha256=doc_sha256,
            **asdict(section),
        )
        for section in sections
    ]
    chunk_rows: list[ChunkRow] = []
    for number, chunk in enumerate(chunks):
        members = block_rows[chunk.first_block : chunk.last_block + 1]
        text = SEPARATOR.join(row.text for row in members if row.text)
        segments = tuple(seg for row in members for seg in (row.segments or ()))
        asset_ids = tuple(dict.fromkeys(aid for row in members for aid in (row.asset_ids or ())))
        chunk_rows.append(
            make_object(
                ChunkRow,
                producer=producer,
                lineage=Lineage.merge(row.lineage for row in members),
                doc_sha256=doc_sha256,
                chunk_no=number,
                **asdict(chunk),
                pages=tuple(sorted({page for row in members for page in row.pages})),
                text=text,
                norm_sha256=digest_text(text),
                segments=segments,
                asset_ids=asset_ids,
            )
        )
    title = next((block.text for label in (TITLE, HEADER) for block in blocks if block.label == label), None)
    non_empty_texts = [block.text for block in blocks if block.text]
    summary = make_object(
        CompositionRow,
        producer=producer,
        lineage=document.extend(compose_step),
        doc_sha256=doc_sha256,
        chars=len(SEPARATOR.join(non_empty_texts)),
        blocks=len(blocks),
        sections=len(sections),
        chunks=len(chunks),
        text_sha256=hashlib.sha256(
            SEPARATOR.join(normalize(t) for t in non_empty_texts).encode()
        ).hexdigest(),
        title=title,
        page_frames=tuple(frames),
    )
    return {"compositions": [summary], "blocks": block_rows, "sections": section_rows, "chunks": chunk_rows}


_PENDING = """
select
    docs.doc_sha256,
    e.elements,
    h.producer,
    f.figures,
    a.assets
from (
    select distinct doc_sha256 from resolved_elements
    union
    select a.doc_sha256
    from current_assets a
    join current_documents d using (doc_sha256)
    where d.media_type in ('png', 'jpeg', 'tiff', 'webp')
) docs
left join (
    select doc_sha256, sha256(string_agg(id, ',' order by id)) as elements
    from resolved_elements group by 1
) e on e.doc_sha256 = docs.doc_sha256
left join t_heads h on h.entity = 'pages' and h.key = docs.doc_sha256
left join (
    select doc_sha256, sha256(string_agg(id, ',' order by id)) as figures
    from current_figures group by 1
) f on f.doc_sha256 = docs.doc_sha256
left join (
    select a.doc_sha256, sha256(string_agg(a.id, ',' order by a.id)) as assets
    from current_assets a
    join current_documents d using (doc_sha256)
    where a.role <> 'page' or d.media_type in ('png', 'jpeg', 'tiff', 'webp')
    group by 1
) a on a.doc_sha256 = docs.doc_sha256
order by docs.doc_sha256
"""
_ELEMENTS = "select * from resolved_elements where doc_sha256 = ? order by coalesce(page_no, 0), seq"
_FIGURES = "select * from current_figures where doc_sha256 = ?"
_ASSETS = "select * from current_assets where doc_sha256 = ? and role <> 'page'"
_ALL_ASSETS = "select * from current_assets where doc_sha256 = ?"
_MEDIA = "select media_type from current_documents where doc_sha256 = ?"
_PARSE_PAGES = (
    "select id, route, json_extract(docling_json, '$.pages') from current_parses where list_contains(?, id)"
)
_ROTATIONS = "select page_no, rotation from current_pages where doc_sha256 = ?"
_TEXT_LAYER = "standard"
_OCR = ParseFrame(route="standard_force_ocr", sizes={})
_H1_TITLES = frozenset({MediaType.HTML, MediaType.EPUB, MediaType.MARKDOWN})


class ComposeStage:
    name: ClassVar[str] = "compose"
    version: ClassVar[int] = COMPOSE_VERSION
    fingerprint_keys: ClassVar[tuple[str, ...]] = ("ftfy", "pypdfium2")
    owns: ClassVar[tuple[str, ...]] = ("composition",)

    def __init__(self, config: ComposeConfig) -> None:
        self.config = config
        self.executor = ExecutorSpec(kind="sandbox", workers=PROCESS_WORKERS)

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        for doc, elements, pages, figures, assets in ctx.sql().execute(_PENDING).fetchall():
            inputs = {
                "doc_sha256": doc,
                "elements": elements,
                "pages": pages,
                "figures": figures,
                "assets": assets,
            }
            yield Unit(key=doc, inputs=inputs)

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        doc = str(unit.inputs["doc_sha256"])
        elements = table_to_rows(ctx.sql().execute(_ELEMENTS, [doc]).to_arrow_table(), ElementRow)
        row = ctx.sql().execute(_MEDIA, [doc]).fetchone()
        media = MediaType(row[0]) if row is not None else None
        is_image = media is not None and media.image
        parses = _parses(ctx, elements, media)
        blocks = build_blocks(
            elements,
            max_chars=self.config.max_chunk_chars,
            widths={
                (parse_id, page): width
                for parse_id, parse in parses.items()
                for page, (width, _) in parse.sizes.items()
            },
            ends=_line_ends(ctx, doc, elements, parses, media),
            figures=table_to_rows(ctx.sql().execute(_FIGURES, [doc]).to_arrow_table(), FigureRow),
            assets=table_to_rows(
                ctx.sql().execute(_ALL_ASSETS if is_image else _ASSETS, [doc]).to_arrow_table(), AssetRow
            ),
            include_page_assets=is_image,
        )
        sections = build_sections(blocks, h1_titles=media in _H1_TITLES)
        chunks = build_chunks(blocks, sections, self.config.chunk_chars)
        rows = composition_rows(
            doc,
            blocks,
            sections,
            chunks,
            producer=key,
            compose_step=step(ctx, self, tool="ftfy"),
            document=document_lineage(ctx, doc),
            frames=page_frames(elements, parses, dict(ctx.sql().execute(_ROTATIONS, [doc]).fetchall()), media)
            if media is not None and media.paginated
            else (),
        )
        return Output(
            rows=rows,
            heads=[HeadUpdate(entity="composition", key=doc, producer=key)],
            pages=len({page for block in blocks for page in block.pages}) or None,
        )


def _parses(
    ctx: StageContext, elements: Sequence[ElementRow], media: MediaType | None
) -> dict[str, ParseFrame]:
    if media is None or not media.paginated:
        return {}
    parse_ids = sorted({element.parse_id for element in elements if element.page_no is not None})
    return {
        parse_id: ParseFrame(route=route, sizes=page_sizes(pages))
        for parse_id, route, pages in ctx.sql().execute(_PARSE_PAGES, [parse_ids]).fetchall()
    }


def _line_ends(
    ctx: StageContext,
    doc: str,
    elements: Sequence[ElementRow],
    parses: Mapping[str, ParseFrame],
    media: MediaType | None,
) -> dict[int, LineEnds]:
    if media is not MediaType.PDF:
        return {}
    pages = {
        element.page_no
        for element in elements
        if element.page_no is not None and parses.get(element.parse_id, _OCR).route == _TEXT_LAYER
    }
    if not pages:
        return {}
    try:
        layers = text_layers(ctx.objects.path_of(doc))
    except PdfCorruptError:
        return {}
    return {page: line_ends(layers[page - 1]) for page in sorted(pages) if page <= len(layers)}
