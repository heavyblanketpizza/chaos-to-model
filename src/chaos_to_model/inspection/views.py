from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import Any

import duckdb

from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.config import WorkspaceConfig
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.core.multimodal import AssetRole
from chaos_to_model.stages.escalate import vlm_reasons
from chaos_to_model.stages.profile import PageFlag
from chaos_to_model.stages.screen import effective_route
from chaos_to_model.store.arrow import table_to_rows
from chaos_to_model.store.rows import (
    AssetRow,
    BlockRow,
    ChunkRow,
    CompositionRow,
    ElementRow,
    FigureRow,
    PageFrame,
    PageSummary,
    ResolutionRow,
    ReviewRow,
    SectionRow,
)

PAGE_LEVEL = (
    "Read by {reader}, a page reader in the escalation cascade: its text carries page-level provenance and "
    "no boxes, so the page and its text are shown side by side rather than overlaid."
)
NO_PAGES = (
    "This {media} document has no pages: its elements carry no boxes, so its view is its structure and text."
)


@dataclass(frozen=True, slots=True)
class Placement:
    block_no: int
    section_no: int
    chunk_no: int | None


@dataclass(frozen=True, slots=True)
class PageView:
    doc_sha256: str
    media_type: str
    title: str | None
    page_no: int
    page_count: int
    reader: str
    selected_by: str
    needs_review: bool
    parse_id: str | None
    parse_route: str | None
    profile_route: str | None
    route_reason: str | None
    flags: tuple[str, ...]
    screen: str | None
    ocr: bool
    base_summary: PageSummary | None
    summary: PageSummary | None
    reasons: tuple[str, ...]
    resolution: ResolutionRow | None
    review: ReviewRow | None
    frame: PageFrame | None
    elements: tuple[ElementRow, ...]
    figures: tuple[FigureRow, ...]
    placed: Mapping[str, Placement] = field(default_factory=dict[str, Placement])
    assets: tuple[AssetRow, ...] = ()

    @property
    def page_level(self) -> bool:
        return (
            self.parse_route is not None
            and self.parse_route.startswith("vlm:")
            and all(element.bbox is None for element in self.elements)
        )

    @property
    def escalation(self) -> str:
        if not self.ocr:
            return "Not an OCR page: escalation does not apply."
        if self.base_summary is None:
            return "An OCR page whose parse kept no summary: escalation had nothing to weigh."
        if not self.reasons:
            return "An OCR page with no reason to escalate."
        count = len(self.reasons)
        return f"An OCR page that escalates, for {count} reason{'s' if count > 1 else ''}:"


@dataclass(frozen=True, slots=True)
class DocumentView:
    doc_sha256: str
    media_type: str
    composition: CompositionRow
    sections: tuple[SectionRow, ...]
    blocks: tuple[BlockRow, ...]
    chunks: tuple[ChunkRow, ...]
    elements: Mapping[str, ElementRow]
    pages: tuple[PageView, ...]
    assets: tuple[AssetRow, ...] = ()

    @property
    def title(self) -> str | None:
        return self.composition.title


type Covered = Callable[[], frozenset[str]]


def paged(connection: duckdb.DuckDBPyConnection, doc: str, page: int | None = None) -> tuple[MediaType, int]:
    media, count = _document(connection, doc)
    if not media.paginated:
        raise ConfigError(f"{NO_PAGES.format(media=media.value)} Inspect it whole: `c2m inspect {doc[:12]}`")
    if page is not None and not 1 <= page <= count:
        raise ConfigError(f"page {page} is outside 1..{count} of document {doc[:12]}")
    return media, count


def page_view(
    connection: duckdb.DuckDBPyConnection, config: WorkspaceConfig, doc: str, page: int, covered: Covered
) -> PageView:
    paged(connection, doc, page)
    [view] = _page_views(connection, config, doc, covered, only=page)
    return view


def document_view(
    connection: duckdb.DuckDBPyConnection, config: WorkspaceConfig, doc: str, covered: Covered
) -> DocumentView:
    media, _ = _document(connection, doc)
    compositions = _rows(connection, _COMPOSITION, doc, CompositionRow)
    if not compositions:
        raise ConfigError(f"document {doc[:12]} is not composed yet: run `c2m run` first")
    elements = _rows(connection, _ELEMENTS, doc, ElementRow)
    assets = tuple(_rows(connection, _ASSETS, doc, AssetRow))
    return DocumentView(
        doc_sha256=doc,
        media_type=media.value,
        composition=compositions[0],
        sections=tuple(_rows(connection, _SECTIONS, doc, SectionRow)),
        blocks=tuple(_rows(connection, _BLOCKS, doc, BlockRow)),
        chunks=tuple(_rows(connection, _CHUNKS, doc, ChunkRow)),
        elements={element.id: element for element in elements},
        pages=_page_views(connection, config, doc, covered) if media.paginated else (),
        assets=assets,
    )


def _document(connection: duckdb.DuckDBPyConnection, doc: str) -> tuple[MediaType, int]:
    found = connection.execute(_DOCUMENT, [doc]).fetchone()
    if found is None:
        raise ConfigError(f"no document {doc}")
    return MediaType(str(found[0])), int(found[1] or 0)


def placements(blocks: Sequence[BlockRow], chunks: Sequence[ChunkRow]) -> dict[str, Placement]:
    chunk_of = {
        block_no: chunk.chunk_no
        for chunk in chunks
        for block_no in range(chunk.first_block, chunk.last_block + 1)
    }
    return {
        element_id: Placement(block.block_no, block.section_no, chunk_of.get(block.block_no))
        for block in blocks
        for element_id in block.element_ids
    }


def _page_views(
    connection: duckdb.DuckDBPyConnection,
    config: WorkspaceConfig,
    doc: str,
    covered: Covered,
    *,
    only: int | None = None,
) -> tuple[PageView, ...]:
    covered = cache(covered)
    media, count = paged(connection, doc)
    composed = next(iter(_rows(connection, _COMPOSITION, doc, CompositionRow)), None)
    profiles = {row[0]: row[1:] for row in connection.execute(_PAGES, [doc]).fetchall()}
    screens = dict(connection.execute(_SCREENS, [doc]).fetchall())
    selections = {row[0]: row[1:] for row in connection.execute(_SELECTION, [doc]).fetchall()}
    parses = {row[0]: row[1:] for row in connection.execute(_PARSES, [doc]).fetchall()}
    resolutions = {row.page_no: row for row in _rows(connection, _RESOLUTIONS, doc, ResolutionRow)}
    reviews = {row.resolution_id: row for row in _rows(connection, _REVIEWS, doc, ReviewRow)}
    elements = _by_page(_rows(connection, _ELEMENTS, doc, ElementRow))
    figures = _by_page(_rows(connection, _FIGURES, doc, FigureRow))
    assets = _by_page(_rows(connection, _ASSETS, doc, AssetRow))
    frames = {} if composed is None else {frame.page: frame for frame in composed.page_frames or ()}
    placed = placements(_rows(connection, _BLOCKS, doc, BlockRow), _rows(connection, _CHUNKS, doc, ChunkRow))
    views: list[PageView] = []
    for page in range(1, count + 1) if only is None else (only,):
        route, route_reason, listed = profiles.get(page, (None, None, None))
        flags = tuple(str(flag) for flag in listed or ())
        screen: str | None = screens.get(page)
        parse_id, reader, selected_by, needs_review, base_id = selections.get(
            page, (None, "base", "base", False, None)
        )
        parse_route = parses[parse_id][0] if parse_id in parses else None
        base_summary = _summary(parses, base_id, page)
        summary = _summary(parses, parse_id, page) if parse_id != base_id else None
        effective = None if route is None else effective_route(route, screen, flags)
        ocr = effective == "force_ocr" or (route is not None and PageFlag.SCANNED.value in flags)
        reasons = (
            vlm_reasons(flags, effective, base_summary, config.escalate, covered())
            if ocr and effective is not None and base_summary is not None
            else ()
        )
        resolution = resolutions.get(page)
        on_page = tuple(element for element in elements.get(page, ()) if element.parse_id == parse_id)
        views.append(
            PageView(
                doc_sha256=doc,
                media_type=media.value,
                title=None if composed is None else composed.title,
                page_no=page,
                page_count=count,
                reader=str(reader),
                selected_by=str(selected_by),
                needs_review=bool(needs_review),
                parse_id=parse_id,
                parse_route=parse_route,
                profile_route=route,
                route_reason=route_reason,
                flags=flags,
                screen=screen,
                ocr=ocr,
                base_summary=base_summary,
                summary=summary,
                reasons=reasons,
                resolution=resolution,
                review=None if resolution is None else reviews.get(resolution.id),
                frame=frames.get(page),
                elements=on_page,
                figures=tuple(figure for figure in figures.get(page, ()) if figure.parse_id == parse_id),
                placed={element.id: placed[element.id] for element in on_page if element.id in placed},
                assets=tuple(
                    sorted(
                        (
                            asset
                            for asset in assets.get(page, ())
                            if asset.parse_id is None or asset.parse_id == parse_id
                        ),
                        key=lambda asset: (asset.role is AssetRole.PAGE, asset.anchor),
                    )
                ),
            )
        )
    return tuple(views)


def _summary(
    parses: Mapping[str | None, tuple[Any, ...]], parse_id: str | None, page: int
) -> PageSummary | None:
    _, summaries = parses.get(parse_id, (None, None))
    found = next((summary for summary in summaries or () if summary["page_no"] == page), None)
    return None if found is None else PageSummary.model_validate(found)


def _by_page[R: ElementRow | FigureRow | AssetRow](rows: Sequence[R]) -> dict[int, list[R]]:
    pages: dict[int, list[R]] = {}
    for row in rows:
        if row.page_no is not None:
            pages.setdefault(row.page_no, []).append(row)
    return pages


def _rows[
    M: (
        AssetRow,
        BlockRow,
        ChunkRow,
        CompositionRow,
        ElementRow,
        FigureRow,
        ResolutionRow,
        ReviewRow,
        SectionRow,
    )
](connection: duckdb.DuckDBPyConnection, query: str, doc: str, model: type[M]) -> list[M]:
    return table_to_rows(connection.execute(query, [doc]).to_arrow_table(), model)


_DOCUMENT = (
    "select d.media_type, coalesce("
    "(select max(page_no) from current_pages p where p.doc_sha256 = d.doc_sha256), d.page_count) "
    "from current_documents d where d.doc_sha256 = ?"
)
_COMPOSITION = "select * from current_compositions where doc_sha256 = ?"
_PAGES = "select page_no, route, route_reason, flags from current_pages where doc_sha256 = ?"
_SCREENS = "select page_no, verdict from current_screens where doc_sha256 = ?"
_SELECTION = (
    "select s.page_no, s.parse_id, s.reader, s.selected_by, s.needs_review, b.base_parse_id "
    "from page_selection s join page_base b using (doc_sha256, page_no) where s.doc_sha256 = ?"
)
_PARSES = "select id, route, page_summaries from current_parses where doc_sha256 = ?"
_RESOLUTIONS = "select * from current_resolutions where doc_sha256 = ?"
_REVIEWS = (
    "select * from t_reviews where doc_sha256 = ? "
    "qualify row_number() over (partition by resolution_id order by decided_at desc, id) = 1"
)
_ELEMENTS = "select * from resolved_elements where doc_sha256 = ? order by coalesce(page_no, 0), seq"
_ASSETS = "select * from current_assets where doc_sha256 = ? order by coalesce(page_no, 0), anchor"
_FIGURES = "select * from current_figures where doc_sha256 = ? order by page_no, anchor, part"
_BLOCKS = "select * from current_blocks where doc_sha256 = ? order by block_no"
_SECTIONS = "select * from current_sections where doc_sha256 = ? order by section_no"
_CHUNKS = "select * from current_chunks where doc_sha256 = ? order by chunk_no"
