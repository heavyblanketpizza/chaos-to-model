import base64
import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import duckdb

from chaos_to_model.adapters.credentials import mining_policy, read_bytes_credentials, read_credentials
from chaos_to_model.adapters.docling import extract_embedded_pictures
from chaos_to_model.adapters.docling_json import page_sizes
from chaos_to_model.adapters.epub_images import epub_extract, epub_images
from chaos_to_model.adapters.figure_images import (
    Box,
    Crop,
    ImageQuality,
    crop_bytes,
    cut_asset,
    measure_quality_bytes,
    phash64_bytes,
    render_page_asset,
)
from chaos_to_model.adapters.office_images import match_office_media, office_media
from chaos_to_model.adapters.pdfium import vector_regions
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.config import AssetsConfig
from chaos_to_model.core.digest import Digest
from chaos_to_model.core.errors import InvalidOutputError
from chaos_to_model.core.lineage import BBox, Lineage, SourceRef, Step
from chaos_to_model.core.multimodal import (
    AssetRole,
    MiningPolicy,
    NormBBox,
    citation_targets,
    strictest_policy,
)
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from chaos_to_model.stages.common import PROCESS_WORKERS, document_lineage, page_lineage, step
from chaos_to_model.store.rows import AssetOwnerRow, AssetRow, make_object

ASSETS_VERSION = 2

_DOCS = """
select
    d.doc_sha256,
    d.media_type,
    p.parses,
    e.elements,
    s.selection,
    pg.producer
from current_documents d
join (
    select doc_sha256, sha256(string_agg(id, ',' order by id)) as parses
    from current_parses
    group by 1
) p on p.doc_sha256 = d.doc_sha256
left join (
    select doc_sha256, sha256(string_agg(id, ',' order by id)) as elements
    from resolved_elements
    group by 1
) e on e.doc_sha256 = d.doc_sha256
left join (
    select doc_sha256, sha256(string_agg(page_no || ':' || coalesce(parse_id, ''), ',' order by page_no))
        as selection
    from page_selection
    group by 1
) s on s.doc_sha256 = d.doc_sha256
left join t_heads pg on pg.entity = 'pages' and pg.key = d.doc_sha256
where d.triage.verdict = 'accepted'
order by d.doc_sha256
"""
_ELEMENTS = """
select parse_id, self_ref, label, content_layer, page_no, bbox, text, html, latex, lineage
from resolved_elements
where doc_sha256 = ?
order by coalesce(page_no, 0), seq
"""
_PDF_SIZES = """
select page_no, width_pt, height_pt from current_pages where doc_sha256 = ? order by page_no
"""
_PARSES = "select id, route, docling_json from current_parses where doc_sha256 = ?"
_PAGES = "select page_no, parse_id from page_selection where doc_sha256 = ? order by page_no"
_DATA_IMG = re.compile(
    r"data:(image/(?:png|jpeg|webp));base64,([A-Za-z0-9+/=\s]+)",
    re.IGNORECASE,
)
_OFFICE = frozenset(
    {
        MediaType.DOCX,
        MediaType.PPTX,
        MediaType.XLSX,
        MediaType.ODT,
        MediaType.ODP,
        MediaType.ODS,
    }
)
_LABEL_ROLES: Mapping[str, AssetRole] = {
    "picture": AssetRole.FIGURE,
    "table": AssetRole.TABLE,
    "formula": AssetRole.FORMULA,
}


type _Recorder = Callable[[AssetRow, bytes], None]


class ExtractAssetsStage:
    name: ClassVar[str] = "assets"
    version: ClassVar[int] = ASSETS_VERSION
    fingerprint_keys: ClassVar[tuple[str, ...]] = ("pypdfium2", "pillow", "docling-core", "c2pa-python")
    owns: ClassVar[tuple[str, ...]] = ("asset",)

    def __init__(self, config: AssetsConfig) -> None:
        self.config = config
        self.executor = ExecutorSpec(kind="sandbox", workers=PROCESS_WORKERS)

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        if not self.config.enabled:
            return
        for doc_sha256, media_type, parses, elements, selection, pages in ctx.sql().execute(_DOCS).fetchall():
            yield Unit(
                key=str(doc_sha256),
                inputs={
                    "doc_sha256": str(doc_sha256),
                    "media_type": str(media_type),
                    "parses": parses,
                    "elements": elements,
                    "selection": selection,
                    "pages": pages,
                },
            )

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        doc = str(unit.inputs["doc_sha256"])
        media = MediaType(str(unit.inputs["media_type"]))
        path = ctx.objects.path_of(doc)
        connection = ctx.sql()
        doc_signals, _ = read_credentials(path, media)
        doc_policy = mining_policy(doc_signals)
        elements = connection.execute(_ELEMENTS, [doc]).fetchall()
        citations = _citing_index(elements)

        assets: list[AssetRow] = []
        owners: list[AssetOwnerRow] = []
        blobs: dict[str, bytes] = {}
        seen_owners: set[tuple[str, AssetRole]] = set()
        stage_step = step(ctx, self, tool="pillow")

        def record(row: AssetRow, data: bytes) -> None:
            assets.append(row)
            blobs[row.asset_sha256] = data
            pair = (row.asset_sha256, row.role)
            if pair not in seen_owners:
                seen_owners.add(pair)
                owners.append(
                    make_object(
                        AssetOwnerRow,
                        producer=key,
                        lineage=row.lineage,
                        doc_sha256=doc,
                        asset_sha256=row.asset_sha256,
                        role=row.role,
                    )
                )

        job = _DocExtraction(
            ctx=ctx,
            doc=doc,
            media=media,
            path=path,
            key=key,
            doc_policy=doc_policy,
            elements=elements,
            citations=citations,
            stage_step=stage_step,
            record=record,
        )
        if media.paginated:
            self._extract_paginated(job, connection)
        elif media is MediaType.EPUB:
            self._extract_epub(job)
        elif media in _OFFICE:
            self._extract_office(job, connection)
        elif media in {MediaType.HTML, MediaType.MARKDOWN}:
            self._extract_markup(job)

        head = HeadUpdate(entity="asset", key=doc, producer=key)
        return Output(
            rows={"assets": assets, "asset_owners": owners},
            heads=[head],
            pages=len({row.page_no for row in assets if row.page_no is not None}) or None,
            label=media.value,
            objects=blobs,
        )

    def _extract_paginated(self, job: "_DocExtraction", connection: duckdb.DuckDBPyConnection) -> None:
        sizes = _page_sizes(connection, job.doc, job.media)
        page_parses = {
            int(page_no): str(parse_id)
            for page_no, parse_id in connection.execute(_PAGES, [job.doc]).fetchall()
        }
        page_elements: defaultdict[int, list[tuple[str, Box]]] = defaultdict(list)
        for _parse_id, self_ref, _label, _layer, page_no, bbox, *_rest in job.elements:
            if page_no is not None and bbox is not None:
                page_elements[int(page_no)].append(
                    (
                        str(self_ref),
                        (float(bbox["l"]), float(bbox["t"]), float(bbox["r"]), float(bbox["b"])),
                    )
                )
        state = _PageState(sizes=sizes, page_parses=page_parses, page_elements=page_elements, page_digests={})
        self._extract_page_assets(job, state)
        self._extract_body_elements(job, state)
        if job.media is MediaType.PDF and self.config.detect_vectors:
            self._extract_vector_regions(job, state)

    def _extract_page_assets(self, job: "_DocExtraction", state: "_PageState") -> None:
        if not self.config.include_pages:
            return
        for page_no, parse_id in sorted(state.page_parses.items()):
            size = state.sizes.get(page_no)
            crop = render_page_asset(
                job.path,
                job.media,
                page_no,
                dpi=self.config.dpi,
                max_side=self.config.page_max_side,
                fmt=self.config.format,
            )
            state.page_digests[page_no] = crop.sha256
            quality = measure_quality_bytes(crop.png)
            asset_policy = _asset_policy(crop.png, crop.mime_type)
            upstream = page_lineage(job.ctx, job.doc, page_no)
            source = SourceRef(
                doc_sha256=job.doc,
                page=page_no,
                bbox_precision="page",
                element_ref=f"page:{page_no}",
                asset_sha256=crop.sha256,
            )
            job.record(
                _asset_row(
                    job,
                    crop,
                    _AssetSpec(
                        quality=quality,
                        asset_policy=asset_policy,
                        lineage=upstream.extend(job.stage_step, sources=(*upstream.sources, source)),
                        parse_id=parse_id,
                        anchor=f"page:{page_no}",
                        role=AssetRole.PAGE,
                        parent_page_sha256=crop.sha256,
                        page_no=page_no,
                        raw_bbox=NormBBox(l=0.0, t=0.0, r=1.0, b=1.0),
                        crop_bbox=NormBBox(l=0.0, t=0.0, r=1.0, b=1.0),
                        size=size,
                        render_dpi=self.config.dpi,
                    ),
                ),
                crop.png,
            )

    def _extract_body_elements(self, job: "_DocExtraction", state: "_PageState") -> None:
        allowed_labels = {"picture"}
        if self.config.include_tables:
            allowed_labels.add("table")
        if self.config.include_formulas:
            allowed_labels.add("formula")

        for parse_id, self_ref, label, layer, page_no, bbox, text, html, latex, lineage_raw in job.elements:
            if layer != "body" or label not in allowed_labels or page_no is None or bbox is None:
                continue
            size = state.sizes.get(int(page_no))
            if size is None:
                continue
            box: Box = (float(bbox["l"]), float(bbox["t"]), float(bbox["r"]), float(bbox["b"]))
            neighbors = tuple(
                other_box
                for other_ref, other_box in state.page_elements.get(int(page_no), ())
                if other_ref != str(self_ref)
            )
            role = _LABEL_ROLES[str(label)]
            dpi = (
                self.config.chart_dpi
                if role in {AssetRole.FIGURE, AssetRole.TABLE, AssetRole.FORMULA}
                else self.config.dpi
            )
            try:
                crop, raw_norm, crop_norm = cut_asset(
                    job.path,
                    job.media,
                    int(page_no),
                    box,
                    size,
                    dpi=dpi,
                    max_side=self.config.max_side,
                    pad_ratio=self.config.pad_ratio,
                    fmt=self.config.format,
                    neighbors=neighbors,
                )
            except ValueError:
                continue
            quality = self._accepted_quality(crop)
            if quality is None:
                continue
            asset_policy = _asset_policy(crop.png, crop.mime_type)
            caption = str(text or "") if role is AssetRole.FIGURE else ""
            base_lineage = Lineage.model_validate(lineage_raw)
            source = SourceRef(
                doc_sha256=job.doc,
                page=int(page_no),
                bbox=BBox(l=box[0], t=box[1], r=box[2], b=box[3]),
                bbox_precision="element",
                element_ref=str(self_ref),
                asset_sha256=crop.sha256,
            )
            job.record(
                _asset_row(
                    job,
                    crop,
                    _AssetSpec(
                        quality=quality,
                        asset_policy=asset_policy,
                        lineage=base_lineage.extend(job.stage_step, sources=(*base_lineage.sources, source)),
                        parse_id=str(parse_id),
                        anchor=str(self_ref),
                        role=role,
                        parent_page_sha256=state.page_digests.get(int(page_no)),
                        page_no=int(page_no),
                        raw_bbox=raw_norm,
                        crop_bbox=crop_norm,
                        size=size,
                        render_dpi=dpi,
                        caption_text=caption,
                        citing_element_refs=_matched_citations(caption, role, job.citations),
                        structured_html=None if html is None else str(html),
                        structured_latex=None if latex is None else str(latex),
                        structured_table_md=str(text) if role is AssetRole.TABLE and text else None,
                    ),
                ),
                crop.png,
            )

    def _extract_vector_regions(self, job: "_DocExtraction", state: "_PageState") -> None:
        for page_no, parse_id in sorted(state.page_parses.items()):
            size = state.sizes.get(page_no)
            if size is None:
                continue
            excluded = tuple(other_box for _, other_box in state.page_elements.get(page_no, ()))
            detected = vector_regions(job.path, page_no, excluded=excluded)
            for idx, box in enumerate(detected):
                neighbors = (
                    *excluded,
                    *(other for other_idx, other in enumerate(detected) if other_idx != idx),
                )
                try:
                    crop, raw_norm, crop_norm = cut_asset(
                        job.path,
                        job.media,
                        page_no,
                        box,
                        size,
                        dpi=self.config.chart_dpi,
                        max_side=self.config.max_side,
                        pad_ratio=self.config.pad_ratio,
                        fmt=self.config.format,
                        neighbors=neighbors,
                    )
                except ValueError:
                    continue
                quality = self._accepted_quality(crop)
                if quality is None:
                    continue
                asset_policy = _asset_policy(crop.png, crop.mime_type)
                anchor = f"vector:{page_no}:{idx}"
                upstream = page_lineage(job.ctx, job.doc, page_no)
                source = SourceRef(
                    doc_sha256=job.doc,
                    page=page_no,
                    bbox=BBox(l=box[0], t=box[1], r=box[2], b=box[3]),
                    bbox_precision="element",
                    element_ref=anchor,
                    asset_sha256=crop.sha256,
                )
                job.record(
                    _asset_row(
                        job,
                        crop,
                        _AssetSpec(
                            quality=quality,
                            asset_policy=asset_policy,
                            lineage=upstream.extend(job.stage_step, sources=(*upstream.sources, source)),
                            parse_id=parse_id,
                            anchor=anchor,
                            role=AssetRole.DIAGRAM,
                            parent_page_sha256=state.page_digests.get(page_no),
                            page_no=page_no,
                            raw_bbox=raw_norm,
                            crop_bbox=crop_norm,
                            size=size,
                            render_dpi=self.config.chart_dpi,
                        ),
                    ),
                    crop.png,
                )

    def _extract_epub(self, job: "_DocExtraction") -> None:
        images = epub_images(job.path)
        pictures = [row for row in job.elements if row[2] == "picture" and row[3] == "body"]
        upstream = document_lineage(job.ctx, job.doc)
        for index, image in enumerate(images):
            try:
                extracted = epub_extract(
                    job.path, image.member, max_side=self.config.max_side, fmt=self.config.format
                )
            except InvalidOutputError:
                continue
            crop = extracted.crop
            quality = self._accepted_quality(crop)
            if quality is None:
                continue
            asset_policy = _asset_policy(extracted.raw_bytes, extracted.raw_mime)
            matched = pictures[index] if index < len(pictures) else None
            anchor = str(matched[1]) if matched is not None else f"epub:{image.member}"
            parse_id = str(matched[0]) if matched is not None else None
            caption = image.caption or image.alt or (str(matched[6]) if matched is not None else "")
            source = SourceRef(
                doc_sha256=job.doc,
                element_ref=anchor,
                asset_sha256=crop.sha256,
                member_path=image.member,
            )
            job.record(
                _asset_row(
                    job,
                    crop,
                    _AssetSpec(
                        quality=quality,
                        asset_policy=asset_policy,
                        lineage=upstream.extend(job.stage_step, sources=(*upstream.sources, source)),
                        parse_id=parse_id,
                        anchor=anchor,
                        role=AssetRole.FIGURE,
                        caption_text=caption,
                        citing_element_refs=_matched_citations(caption, AssetRole.FIGURE, job.citations),
                    ),
                ),
                crop.png,
            )

    def _extract_office(self, job: "_DocExtraction", connection: duckdb.DuckDBPyConnection) -> None:
        upstream = document_lineage(job.ctx, job.doc)
        archive_media = office_media(job.path)
        used_media: set[str] = set()
        for parse_id, _route, document_json in connection.execute(_PARSES, [job.doc]).fetchall():
            for embedded in extract_embedded_pictures(str(document_json)):
                if embedded.image_bytes is None:
                    continue
                try:
                    crop = crop_bytes(
                        embedded.image_bytes, max_side=self.config.max_side, fmt=self.config.format
                    )
                except (OSError, ValueError):
                    continue
                quality = self._accepted_quality(crop)
                if quality is None:
                    continue
                crop_phash = phash64_bytes(crop.png)
                matched_media = match_office_media(
                    embedded.image_bytes, crop_phash, (crop.width, crop.height), archive_media, used_media
                )
                raw_policy = _asset_policy(embedded.image_bytes, embedded.mime_type or crop.mime_type)
                member_path: str | None = None
                if matched_media is not None:
                    used_media.add(matched_media.member)
                    member_path = matched_media.member
                    raw_policy = strictest_policy(
                        raw_policy, _asset_policy(matched_media.raw_bytes, matched_media.mime_type)
                    )
                role = AssetRole.CHART if embedded.tabular_chart_md else AssetRole.FIGURE
                source = SourceRef(
                    doc_sha256=job.doc,
                    element_ref=embedded.self_ref,
                    asset_sha256=crop.sha256,
                    member_path=member_path,
                )
                job.record(
                    _asset_row(
                        job,
                        crop,
                        _AssetSpec(
                            quality=quality,
                            asset_policy=raw_policy,
                            lineage=upstream.extend(job.stage_step, sources=(*upstream.sources, source)),
                            parse_id=str(parse_id),
                            anchor=embedded.self_ref,
                            role=role,
                            caption_text=embedded.caption,
                            citing_element_refs=_matched_citations(embedded.caption, role, job.citations),
                            structured_table_md=embedded.tabular_chart_md,
                            phash64=crop_phash,
                        ),
                    ),
                    crop.png,
                )

    def _extract_markup(self, job: "_DocExtraction") -> None:
        raw = job.path.read_text(encoding="utf-8", errors="replace")
        pictures = [row for row in job.elements if row[2] == "picture" and row[3] == "body"]
        upstream = document_lineage(job.ctx, job.doc)
        for index, match in enumerate(_DATA_IMG.finditer(raw)):
            mime, encoded = match.group(1).lower(), match.group(2)
            try:
                data = base64.b64decode(encoded)
                crop = crop_bytes(data, max_side=self.config.max_side, fmt=self.config.format)
            except (ValueError, OSError):
                continue
            quality = self._accepted_quality(crop)
            if quality is None:
                continue
            asset_policy = _asset_policy(data, mime)
            matched = pictures[index] if index < len(pictures) else None
            anchor = str(matched[1]) if matched is not None else f"markup:image:{index}"
            parse_id = str(matched[0]) if matched is not None else None
            caption = str(matched[6] or "") if matched is not None else ""
            base_lineage = Lineage.model_validate(matched[9]) if matched is not None else upstream
            source = SourceRef(doc_sha256=job.doc, element_ref=anchor, asset_sha256=crop.sha256)
            job.record(
                _asset_row(
                    job,
                    crop,
                    _AssetSpec(
                        quality=quality,
                        asset_policy=asset_policy,
                        lineage=base_lineage.extend(job.stage_step, sources=(*base_lineage.sources, source)),
                        parse_id=parse_id,
                        anchor=anchor,
                        role=AssetRole.FIGURE,
                        caption_text=caption,
                        citing_element_refs=_matched_citations(caption, AssetRole.FIGURE, job.citations),
                    ),
                ),
                crop.png,
            )

    def _accepted_quality(self, crop: Crop) -> ImageQuality | None:
        if not self._accepts(crop):
            return None
        quality = measure_quality_bytes(crop.png)
        if quality.aspect_ratio > self.config.max_aspect_ratio or quality.is_low_info:
            return None
        return quality

    def _accepts(self, crop: Crop) -> bool:
        return (
            crop.width * crop.height >= self.config.min_pixels
            and min(crop.width, crop.height) >= self.config.min_side
        )


@dataclass(frozen=True, slots=True)
class _DocExtraction:
    ctx: StageContext
    doc: str
    media: MediaType
    path: Path
    key: Digest
    doc_policy: MiningPolicy
    elements: Sequence[tuple[Any, ...]]
    citations: Mapping[tuple[str, str], tuple[str, ...]]
    stage_step: Step
    record: _Recorder


@dataclass(slots=True)
class _PageState:
    sizes: Mapping[int, tuple[float, float]]
    page_parses: Mapping[int, str]
    page_elements: Mapping[int, Sequence[tuple[str, Box]]]
    page_digests: dict[int, str]


@dataclass(frozen=True, slots=True)
class _AssetSpec:
    quality: ImageQuality
    asset_policy: MiningPolicy
    lineage: Lineage
    parse_id: str | None
    anchor: str
    role: AssetRole
    parent_page_sha256: str | None = None
    page_no: int | None = None
    raw_bbox: NormBBox | None = None
    crop_bbox: NormBBox | None = None
    size: tuple[float, float] | None = None
    render_dpi: int | None = None
    caption_text: str = ""
    citing_element_refs: tuple[str, ...] = ()
    structured_html: str | None = None
    structured_latex: str | None = None
    structured_table_md: str | None = None
    phash64: str | None = None


def _asset_row(job: _DocExtraction, crop: Crop, spec: _AssetSpec) -> AssetRow:
    return make_object(
        AssetRow,
        producer=job.key,
        lineage=spec.lineage,
        doc_sha256=job.doc,
        parse_id=spec.parse_id,
        anchor=spec.anchor,
        role=spec.role,
        asset_sha256=crop.sha256,
        parent_page_sha256=spec.parent_page_sha256,
        mime_type=crop.mime_type,
        width=crop.width,
        height=crop.height,
        byte_size=len(crop.png),
        page_no=spec.page_no,
        raw_bbox=spec.raw_bbox,
        crop_bbox=spec.crop_bbox,
        page_width_pt=None if spec.size is None else spec.size[0],
        page_height_pt=None if spec.size is None else spec.size[1],
        render_dpi=spec.render_dpi,
        caption_text=spec.caption_text,
        citing_element_refs=spec.citing_element_refs,
        structured_html=spec.structured_html,
        structured_latex=spec.structured_latex,
        structured_table_md=spec.structured_table_md,
        svg_source=None,
        phash64=phash64_bytes(crop.png) if spec.phash64 is None else spec.phash64,
        entropy=spec.quality.entropy,
        blur_variance=spec.quality.blur_variance,
        aspect_ratio=spec.quality.aspect_ratio,
        c2pa_mining_policy=spec.asset_policy,
        effective_rights=strictest_policy(job.doc_policy, spec.asset_policy),
    )


def _asset_policy(data: bytes, mime: str) -> MiningPolicy:
    signals, _ = read_bytes_credentials(data, mime)
    return mining_policy(signals)


def _page_sizes(
    connection: duckdb.DuckDBPyConnection, doc: str, media: MediaType
) -> dict[int, tuple[float, float]]:
    if media is MediaType.PDF:
        return {
            int(page_no): (float(width), float(height))
            for page_no, width, height in connection.execute(_PDF_SIZES, [doc]).fetchall()
        }
    sizes: dict[int, tuple[float, float]] = {}
    for _parse_id, _route, document_json in connection.execute(_PARSES, [doc]).fetchall():
        pages = json.dumps(json.loads(str(document_json)).get("pages", {}))
        sizes |= page_sizes(pages)
    return sizes


def _citing_index(elements: Sequence[tuple[Any, ...]]) -> dict[tuple[str, str], tuple[str, ...]]:
    refs: defaultdict[tuple[str, str], list[str]] = defaultdict(list)
    for _parse_id, self_ref, label, layer, _page, _bbox, text, _html, _latex, _lineage in elements:
        if layer != "body" or label in {"picture", "caption"} or not text:
            continue
        for target in citation_targets(str(text)):
            refs[target].append(str(self_ref))
    return {target: tuple(dict.fromkeys(listed)) for target, listed in refs.items()}


def _matched_citations(
    caption: str, role: AssetRole, citations: Mapping[tuple[str, str], tuple[str, ...]]
) -> tuple[str, ...]:
    if not caption:
        return ()
    expected = "table" if role is AssetRole.TABLE else "figure"
    found: list[str] = []
    for kind, number in citation_targets(caption):
        if kind == expected:
            found.extend(citations.get((kind, number), ()))
    return tuple(dict.fromkeys(found))
