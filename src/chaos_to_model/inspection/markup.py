import html
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from chaos_to_model.core.lineage import BBox
from chaos_to_model.core.multimodal import AssetRole
from chaos_to_model.inspection.views import NO_PAGES, PAGE_LEVEL, DocumentView, PageView
from chaos_to_model.store.rows import AssetRow, BlockRow, ChunkRow, ElementRow, PageSummary

_POLICY = (
    "default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
    "base-uri 'none'; form-action 'none'"
)
_FRAME_SLACK = 1.0
_KINDS: Mapping[str, str] = {
    "title": "heading",
    "section_header": "heading",
    "text": "text",
    "paragraph": "text",
    "reference": "text",
    "handwritten_text": "text",
    "list_item": "list",
    "table": "table",
    "document_index": "table",
    "key_value_region": "table",
    "form": "table",
    "picture": "picture",
    "chart": "picture",
    "figure": "picture",
    "caption": "caption",
    "footnote": "caption",
    "formula": "formula",
    "code": "formula",
    "page_header": "furniture",
    "page_footer": "furniture",
}
_FAMILIES = ("heading", "text", "list", "table", "picture", "caption", "formula", "furniture", "other")
_LEGEND = "".join(f'<span class="swatch k-{family}">{family}</span>' for family in _FAMILIES)
_SEP = '<span class="sep">&rsaquo;</span>'
_TO = "&ndash;"
_SELECTED_BY = {
    "base": "the base parse",
    "resolution": "agreement between readers",
    "review": "a person's review",
}
_SUMMARY_HEAD = "".join(
    f"<th>{name}</th>" for name in ("reading", "OCR", "layout", "chars", "script", "table", "formula")
)


@dataclass(frozen=True, slots=True)
class Shown:
    href: str
    page_width: float
    page_height: float
    how: str


@dataclass(frozen=True, slots=True)
class ShownAsset:
    href: str | None
    hash_ok: bool


@dataclass(frozen=True, slots=True)
class Nav:
    previous: str | None
    next: str | None
    index: str


_NO_ASSETS: Mapping[str, "ShownAsset"] = MappingProxyType({})


def page_html(
    view: PageView,
    shown: Shown | None,
    *,
    problem: str | None = None,
    nav: Nav | None = None,
    assets: Mapping[str, ShownAsset] = _NO_ASSETS,
) -> str:
    name = view.title or view.doc_sha256[:12]
    where = f"{_SEP} page {view.page_no} of {view.page_count}"
    crumbs = f'<a href="{_e(nav.index)}">{_e(name)}</a> {where}' if nav is not None else f"{_e(name)} {where}"
    links = "" if nav is None else _neighbours(nav)
    body = f"""
<header class="bar"><div class="crumbs">{crumbs}</div>{links}</header>
<section class="facts">
  <h1>Page {view.page_no} <small>of {view.page_count}</small></h1>
  <p class="doc">{_doc_line(view.doc_sha256, view.media_type, view.title)}</p>
  <div class="facts-grid">
    <div>{_reading(view)}{_confidences(view)}</div>
    <div>{_escalation(view)}{_resolution(view)}</div>
  </div>
  {_notes(view, shown)}
</section>
<div class="split">
  {_sheet(view, shown, problem)}
  <section class="reading">
    <div class="reading-head"><h2>Text in reading order</h2>{_controls(view)}</div>
    {_element_list(view)}
    {_extracted_assets(view.assets, assets)}
    {_figures(view)}
  </section>
</div>"""
    return _document(f"p. {view.page_no} · {name}", body)


def _reading(view: PageView) -> str:
    boxed = sum(element.bbox is not None for element in view.elements)
    crops = sum(asset.role is not AssetRole.PAGE for asset in view.assets)
    route, by = _code(view.parse_route or "—"), _e(_SELECTED_BY.get(view.selected_by, view.selected_by))
    reason = f' <span class="muted">· {_e(view.route_reason)}</span>' if view.route_reason else ""
    asset_line = (
        f"{len(view.assets)} · {crops} figure/crop{'s' if crops != 1 else ''}"
        if view.assets
        else '<span class="muted">none</span>'
    )
    rows = (
        ("Reading", f'{_e(view.reader)} <span class="muted">· parse route {route} · selected by {by}</span>'),
        ("Profile", f"route {_code(view.profile_route or '—')}{reason}"),
        ("Flags", ", ".join(_code(flag) for flag in view.flags) or '<span class="muted">none</span>'),
        ("Screen", _e(view.screen) if view.screen else '<span class="muted">not screened</span>'),
        ("Elements", f"{len(view.elements)}" + (f" · {boxed} boxed" if view.elements else "")),
        ("Assets", asset_line),
    )
    items = "".join(f"<dt>{label}</dt><dd>{value}</dd>" for label, value in rows)
    return f'<dl class="facts-list">{items}</dl>'


def _confidences(view: PageView) -> str:
    readings = [("base parse", view.base_summary)]
    if view.selected_by != "base":
        readings.append((view.reader, view.summary))
    rows = "".join(f"<tr><th>{_e(name)}</th>{_summary_cells(summary)}</tr>" for name, summary in readings)
    return f'<table class="conf"><caption>Confidences</caption><tr>{_SUMMARY_HEAD}</tr>{rows}</table>'


def _summary_cells(summary: PageSummary | None) -> str:
    if summary is None:
        return '<td colspan="6" class="muted">no summary kept</td>'
    cells = (
        _score(summary.ocr_score),
        _score(summary.layout_score),
        f"{summary.char_count:,}",
        _e(summary.dominant_script or "—"),
        "yes" if summary.has_table else "no",
        "yes" if summary.has_formula else "no",
    )
    return "".join(f"<td>{cell}</td>" for cell in cells)


def _score(score: float | None) -> str:
    return "—" if score is None else f"{score:.2f}"


def _escalation(view: PageView) -> str:
    reasons = "".join(f"<li>{_e(reason)}</li>" for reason in view.reasons)
    listed = f"<ul>{reasons}</ul>" if reasons else ""
    tone = "warn" if view.reasons else "calm"
    return f'<div class="escalation {tone}"><h2>Escalation</h2><p>{_e(view.escalation)}</p>{listed}</div>'


def _resolution(view: PageView) -> str:
    if (resolution := view.resolution) is None:
        return ""
    readers = ", ".join(_e(candidate.reader) for candidate in resolution.candidates)
    scores = "".join(
        f"<tr><td>{_e(score.a)}</td><td>{_e(score.b)}</td><td>{score.sim:.2f}</td></tr>"
        for score in resolution.scores
    )
    review = ""
    if view.review is not None:
        note = f": {_e(view.review.note)}" if view.review.note else ""
        review = f"<p>{_e(view.review.reviewer)} picked {_e(view.review.picked_reader)}{note}</p>"
    pending = '<p class="warn">Waiting for review: no two readers agreed.</p>' if view.needs_review else ""
    chosen = _e(resolution.selected_reader)
    outcome = (
        f"no two agreed, so {chosen} is provisional"
        if resolution.needs_review
        else f"settled on {chosen} by {_e(resolution.method)}"
    )
    return (
        f'<div class="resolution"><h2>Resolution</h2><p>Read by {readers}; {outcome}.</p>'
        f'<table class="conf"><tr><th>reader</th><th>reader</th><th>agreement</th></tr>{scores}</table>'
        f"{pending}{review}</div>"
    )


def _notes(view: PageView, shown: Shown | None) -> str:
    notes: list[str] = []
    if view.page_level:
        notes.append(PAGE_LEVEL.format(reader=view.reader))
    frame = view.frame
    if shown is not None and frame is not None and not view.page_level:
        off = max(abs(frame.width - shown.page_width), abs(frame.height - shown.page_height))
        if off > _FRAME_SLACK:
            notes.append(
                f"The parse measured this page as {frame.width:g} by {frame.height:g} points, but it renders "
                f"as {shown.page_width:.2f} by {shown.page_height:.2f}: its boxes are drawn in the parse's "
                "frame, stretched over the render, and may not land on the ink."
            )
    return "".join(f'<p class="note">{_e(note)}</p>' for note in notes)


def _sheet(view: PageView, shown: Shown | None, problem: str | None) -> str:
    if shown is None:
        why = problem or "no image"
        return f'<figure class="sheet missing"><p>The page could not be rendered: {_e(why)}</p></figure>'
    width, height = _frame_size(view, shown)
    element_boxes = (
        "" if view.page_level else _boxes(enumerate(view.elements, start=1), width, height, labels=True)
    )
    boxes = element_boxes + _asset_boxes(view.assets, width, height)
    rotation = view.frame.rotation if view.frame is not None else 0
    turned = f", turned by its /Rotate of {rotation}°" if rotation else ""
    frame = (
        "No boxes: the page reader's text belongs to the page as a whole."
        if view.page_level
        else f"Boxes in points from the top-left corner of the page as shown, {width:g} by {height:g}."
    )
    caption = f"{shown.how[:1].upper()}{shown.how[1:]}{turned}. {frame}"
    return (
        f'<figure class="sheet">{_svg(shown, width, height, boxes, page_level=view.page_level)}'
        f"<figcaption>{_e(caption)}</figcaption></figure>"
    )


def _frame_size(view: PageView, shown: Shown) -> tuple[float, float]:
    if view.frame is not None and not view.page_level:
        return view.frame.width, view.frame.height
    return shown.page_width, shown.page_height


def _svg(shown: Shown, width: float, height: float, content: str, *, page_level: bool) -> str:
    outline = f'<rect class="whole" x="0" y="0" width="{width:g}" height="{height:g}"/>' if page_level else ""
    font = max(width, height) / 95
    return (
        f'<svg class="page" viewBox="0 0 {width:g} {height:g}" style="--font:{font:.2f}px" role="img">'
        f'<image href="{_e(shown.href)}" x="0" y="0" width="{width:g}" height="{height:g}" '
        f'preserveAspectRatio="none"/>{content}{outline}</svg>'
    )


def _boxes(
    elements: Iterable[tuple[int, ElementRow]],
    width: float,
    height: float,
    *,
    labels: bool,
    ghost: bool = False,
) -> str:
    font = max(width, height) / 95
    parts: list[str] = []
    for number, element in elements:
        if (box := element.bbox) is None:
            continue
        layer = " furniture" if element.content_layer == "furniture" else ""
        caption = _tag(f"{number} {element.label}", box, font) if labels else ""
        parts.append(
            f'<g class="{"ghost" if ghost else "box"} k-{_family(element.label)}{layer}" '
            f'data-el="{_e(element.id)}">'
            f"{_rect(box)}<title>{number} · {_e(element.label)} · {_box_text(box)}</title>{caption}</g>"
        )
    return "".join(parts)


def _tag(text: str, box: BBox, font: float) -> str:
    height = font * 1.25
    width = font * (0.62 * len(text) + 0.6)
    top = box.t - height if box.t >= height else box.t
    return (
        f'<g class="tag"><rect x="{box.l:.1f}" y="{top:.1f}" width="{width:.1f}" height="{height:.1f}"/>'
        f'<text x="{box.l + font * 0.3:.1f}" y="{top + font * 0.95:.1f}">{_e(text)}</text></g>'
    )


def _rect(box: BBox) -> str:
    return (
        f'<rect x="{box.l:.1f}" y="{box.t:.1f}" width="{max(box.r - box.l, 0.5):.1f}" '
        f'height="{max(box.b - box.t, 0.5):.1f}"/>'
    )


def _box_text(box: BBox) -> str:
    return f"l {box.l:.1f}, t {box.t:.1f}, r {box.r:.1f}, b {box.b:.1f} pt"


def _controls(view: PageView) -> str:
    if view.page_level or not any(element.bbox is not None for element in view.elements):
        return ""
    return '<label class="toggle"><input type="checkbox" id="labels" checked> box labels</label>'


def _element_list(view: PageView) -> str:
    if not view.elements:
        return '<p class="muted">The page has no elements in its reading.</p>'
    items: list[str] = []
    for number, element in enumerate(view.elements, start=1):
        if (place := view.placed.get(element.id)) is None:
            where = '<span class="where dropped">not in the composed text</span>'
        else:
            chunk = " · in no chunk" if place.chunk_no is None else f" · chunk {place.chunk_no}"
            where = f'<span class="where">block {place.block_no} · §{place.section_no}{chunk}</span>'
        layer = '<span class="layer">furniture</span>' if element.content_layer == "furniture" else ""
        box = f' title="{_e(_box_text(element.bbox))}"' if element.bbox is not None else ""
        text = (
            f'<p class="t">{_e(element.text)}</p>'
            if element.text.strip()
            else '<p class="t muted">(no text)</p>'
        )
        items.append(
            f'<li class="el k-{_family(element.label)}" data-el="{_e(element.id)}"{box}>'
            f'<div class="meta"><span class="n">{number}</span><span class="kind">{_e(element.label)}</span>'
            f"{layer}{where}</div>{text}</li>"
        )
    return f'<ol class="elements">{"".join(items)}</ol>'


def _asset_boxes(assets: Sequence[AssetRow], width: float, height: float) -> str:
    font = max(width, height) / 95
    parts: list[str] = []
    for index, asset in enumerate(assets, start=1):
        if asset.role is AssetRole.PAGE:
            continue
        norm = asset.crop_bbox or asset.raw_bbox
        if norm is None:
            continue
        box = BBox(l=norm.l * width, t=norm.t * height, r=norm.r * width, b=norm.b * height)
        tag = _tag(f"A{index} {asset.role.value} {asset.asset_sha256[:8]}", box, font)
        parts.append(
            f'<g class="box asset-box k-{_asset_family(asset.role)}" '
            f'data-el="asset:{_e(asset.asset_sha256)}">'
            f"{_rect(box)}<title>asset {asset.role.value} · {_e(asset.asset_sha256[:12])} · "
            f"{_e(asset.anchor)} · {asset.width}x{asset.height}px</title>{tag}</g>"
        )
    return "".join(parts)


def _asset_family(role: AssetRole) -> str:
    return {
        AssetRole.TABLE: "table",
        AssetRole.FORMULA: "formula",
        AssetRole.PAGE: "other",
    }.get(role, "picture")


def _hash_badge(shown: ShownAsset | None) -> str:
    if shown is None:
        return '<span class="badge muted">not staged</span>'
    if shown.href is None:
        return '<span class="badge warn">missing in CAS</span>'
    if shown.hash_ok:
        return '<span class="badge ok">sha256 verified</span>'
    return '<span class="badge warn">SHA256 MISMATCH</span>'


def _extracted_assets(assets: Sequence[AssetRow], staged: Mapping[str, ShownAsset]) -> str:
    if not assets:
        return ""
    items: list[str] = []
    for index, asset in enumerate(assets, start=1):
        shown = staged.get(asset.asset_sha256)
        thumb = (
            f'<a class="asset-img" href="{_e(shown.href)}" target="_blank">'
            f'<img src="{_e(shown.href)}" alt="{_e(asset.role.value)} {_e(asset.asset_sha256[:12])}" '
            f'loading="lazy"/></a>'
            if shown is not None and shown.href is not None
            else '<div class="asset-img missing">image unavailable</div>'
        )
        dpi = f" · {asset.render_dpi} dpi" if asset.render_dpi else ""
        norm = asset.crop_bbox or asset.raw_bbox
        box_info = (
            f" · norm ({norm.l:.3f}, {norm.t:.3f}, {norm.r:.3f}, {norm.b:.3f})" if norm is not None else ""
        )
        caption = f'<p class="t">{_e(asset.caption_text)}</p>' if asset.caption_text.strip() else ""
        items.append(
            f'<li class="el asset-card k-{_asset_family(asset.role)}" '
            f'data-el="asset:{_e(asset.asset_sha256)}">'
            f'<div class="asset-row">{thumb}<div class="asset-info">'
            f'<div class="meta"><span class="n">A{index}</span>'
            f'<span class="kind">{_e(asset.role.value)}</span>'
            f'<span class="where">{_e(asset.anchor)} · {asset.width}x{asset.height}px{dpi} · '
            f"{asset.byte_size:,} B{box_info}</span>{_hash_badge(shown)}</div>"
            f'<div class="meta"><span>sha256 <code class="sha">{_e(asset.asset_sha256)}</code></span>'
            f"<span>phash <code>{_e(asset.phash64)}</code></span>"
            f"<span>rights <code>{_e(asset.effective_rights)}</code></span></div>"
            f"{caption}</div></div></li>"
        )
    return (
        f'<h2>Extracted visual assets ({len(assets)})</h2><ul class="elements assets">{"".join(items)}</ul>'
    )


def _figures(view: PageView) -> str:
    if not view.figures:
        return ""
    items = "".join(
        f'<li class="k-picture"><div class="meta">'
        f'<span class="kind">{_e(figure.kind.value)} {_e(figure.part)}'
        f'</span><span class="where">{_e(figure.model)}</span></div><p class="t">{_e(figure.text)}</p></li>'
        for figure in view.figures
    )
    return f'<h2>Figures described</h2><ul class="elements figures">{items}</ul>'


def _neighbours(nav: Nav) -> str:
    previous, following = _link(nav.previous, "&larr; previous"), _link(nav.next, "next &rarr;")
    return f'<nav class="neighbours">{previous}<a href="{_e(nav.index)}">document</a>{following}</nav>'


def _link(href: str | None, text: str) -> str:
    return f'<a href="{_e(href)}">{text}</a>' if href else f'<span class="muted">{text}</span>'


def document_html(
    view: DocumentView,
    shown: Mapping[int, Shown],
    pages: Mapping[int, str],
    *,
    assets: Mapping[str, ShownAsset] = _NO_ASSETS,
) -> str:
    name = view.title or view.doc_sha256[:12]
    composition = view.composition
    visual_crops = [asset for asset in view.assets if asset.role is not AssetRole.PAGE]
    asset_summary = (
        f" · {len(view.assets):,} assets ({len(visual_crops):,} figure/crop"
        f"{'s' if len(visual_crops) != 1 else ''})"
        if view.assets
        else ""
    )
    counts = (f"{len(view.pages)} pages · " if view.pages else "") + (
        f"{composition.blocks:,} blocks · {composition.sections:,} sections · "
        f"{composition.chunks:,} chunks · {composition.chars:,} characters{asset_summary}"
    )
    paged = (
        _page_strip(view, pages)
        if view.pages
        else f'<p class="note">{_e(NO_PAGES.format(media=view.media_type))}</p>'
    )
    inventory = _asset_inventory(view.assets, assets, pages)
    flow = _Flow(view, {page.page_no: page for page in view.pages}, shown, pages, assets).html()
    body = f"""
<header class="bar"><div class="crumbs">{_e(name)}</div><div class="legend">{_LEGEND}</div></header>
<section class="facts">
  <h1>{_e(name)}</h1>
  <p class="doc">{_doc_line(view.doc_sha256, view.media_type, None)}</p>
  <p class="counts">{counts}</p>
  {paged}
  {inventory}
</section>
<div class="layout">
  <aside class="toc"><h2>Sections</h2>{_toc(view)}</aside>
  <main class="flow">{flow}</main>
</div>"""
    return _document(f"{name} — document view", body)


def _asset_inventory(
    assets: Sequence[AssetRow], staged: Mapping[str, ShownAsset], pages: Mapping[int, str]
) -> str:
    crops = [asset for asset in assets if asset.role is not AssetRole.PAGE]
    if not crops:
        return ""
    rows: list[str] = []
    for index, asset in enumerate(crops, start=1):
        shown = staged.get(asset.asset_sha256)
        img = (
            f'<a href="{_e(shown.href)}" target="_blank"><img class="inv-thumb" src="{_e(shown.href)}" '
            f'alt="{_e(asset.role.value)}" loading="lazy"/></a>'
            if shown is not None and shown.href is not None
            else '<span class="muted">—</span>'
        )
        page_cell = "—"
        if asset.page_no is not None:
            href = pages.get(asset.page_no)
            page_cell = f'<a href="{_e(href)}">p. {asset.page_no}</a>' if href else f"p. {asset.page_no}"
        rows.append(
            f'<tr><td>A{index}</td><td>{img}</td><td><span class="kind k-{_asset_family(asset.role)}">'
            f"{_e(asset.role.value)}</span></td><td>{page_cell}</td>"
            f"<td><code>{_e(asset.anchor)}</code></td>"
            f"<td>{asset.width}x{asset.height}</td>"
            f'<td><code title="{_e(asset.asset_sha256)}">{_e(asset.asset_sha256[:12])}</code> '
            f"{_hash_badge(shown)}</td>"
            f"<td><code>{_e(asset.phash64)}</code></td>"
            f"<td><code>{_e(asset.effective_rights)}</code></td>"
            f"<td>{_e(asset.caption_text[:140])}</td></tr>"
        )
    return (
        f'<details class="inventory" open><summary>Parsed visual assets audit ({len(crops)} items)</summary>'
        '<table class="conf inv"><tr><th>#</th><th>Crop</th><th>Role</th><th>Page</th><th>Anchor</th>'
        "<th>Size</th><th>SHA-256</th><th>pHash</th><th>Rights</th><th>Caption</th></tr>"
        f"{''.join(rows)}</table></details>"
    )


def _page_strip(view: DocumentView, pages: Mapping[int, str]) -> str:
    vlm = ' class="vlm"'
    links = "".join(
        f'<a href="{_e(pages[page.page_no])}"{vlm if page.page_level else ""}'
        f' title="read by {_e(page.reader)}">{page.page_no}</a>'
        for page in view.pages
        if page.page_no in pages
    )
    return f'<nav class="pages"><span class="muted">pages</span>{links}</nav>'


def _toc(view: DocumentView) -> str:
    chunks = Counter(chunk.section_no for chunk in view.chunks)
    items = "".join(
        f'<li class="lvl-{_level(section.level)}"><a href="#section-{section.section_no}">'
        f'{_e(section.title or "(untitled opening)")}</a> <span class="kind">{_e(section.kind.value)}</span>'
        f' <span class="muted">{chunks[section.section_no]} ch.</span></li>'
        for section in view.sections
    )
    return f'<ol class="sections">{items}</ol>'


@dataclass(frozen=True, slots=True)
class _Flow:
    view: DocumentView
    pages: Mapping[int, PageView]
    shown: Mapping[int, Shown]
    links: Mapping[int, str]
    assets: Mapping[str, ShownAsset] = field(default_factory=lambda: _NO_ASSETS)

    def html(self) -> str:
        sections = {section.first_block: section for section in self.view.sections}
        starts = {chunk.first_block: chunk for chunk in self.view.chunks}
        ends = {chunk.last_block: chunk for chunk in self.view.chunks}
        parts: list[str] = []
        current: ChunkRow | None = None
        for block in self.view.blocks:
            if (section := sections.get(block.block_no)) is not None:
                parts.append(
                    f'<h2 class="section lvl-{_level(section.level)}" id="section-{section.section_no}">'
                    f'<span class="sno">§{section.section_no}</span> '
                    f"{_e(section.title or '(untitled opening)')}"
                    f' <span class="kind">{_e(section.kind.value)}</span></h2>'
                )
            if (chunk := starts.get(block.block_no)) is not None:
                current = chunk
                parts.append(self._begin(chunk))
            parts.append(self._block(block, loose=current is None))
            if current is not None and ends.get(block.block_no) is current:
                parts.append(_end(current))
                current = None
        if current is not None:
            parts.append(_end(current))
        return "".join(parts)

    def _begin(self, chunk: ChunkRow) -> str:
        return (
            f'<article class="chunk" id="chunk-{chunk.chunk_no}">'
            f'<div class="mark begin"><span>chunk {chunk.chunk_no} begins</span>'
            f'<span class="muted">§{chunk.section_no} · blocks {chunk.first_block}{_TO}{chunk.last_block} · '
            f"{_pages_text(chunk.pages)} · {len(chunk.text):,} characters</span></div>"
            f'<div class="chunk-body">{self._provenance(chunk)}<div class="blocks">'
        )

    def _provenance(self, chunk: ChunkRow) -> str:
        if not chunk.pages:
            return ""
        blocks = [
            block for block in self.view.blocks if chunk.first_block <= block.block_no <= chunk.last_block
        ]
        mine = {element_id for block in blocks for element_id in block.element_ids}
        figures = [block for block in blocks if not block.element_ids]
        thumbs = "".join(self._thumb(number, mine, figures) for number in sorted(set(chunk.pages)))
        return f'<div class="prov">{thumbs}</div>'

    def _thumb(self, number: int, mine: set[str], figures: Sequence[BlockRow]) -> str:
        page, image, link = self.pages.get(number), self.shown.get(number), self.links.get(number)
        if page is None or image is None:
            missing = '<span class="muted">no image</span>'
            return f'<div class="thumb missing"><span>p. {number}</span>{missing}</div>'
        width, height = _frame_size(page, image)
        content = ""
        if not page.page_level:
            numbered = list(enumerate(page.elements, start=1))
            others = ((n, element) for n, element in numbered if element.id not in mine)
            ours = ((n, element) for n, element in numbered if element.id in mine)
            content = (
                _boxes(others, width, height, labels=False, ghost=True)
                + _boxes(ours, width, height, labels=False)
                + _figure_boxes(figures, number)
            )
        label = f"p. {number}" + (" · page-level" if page.page_level else "")
        inner = f"{_svg(image, width, height, content, page_level=page.page_level)}<span>{_e(label)}</span>"
        return (
            f'<a class="thumb" href="{_e(link)}">{inner}</a>' if link else f'<div class="thumb">{inner}</div>'
        )

    def _block(self, block: BlockRow, *, loose: bool) -> str:
        ids = block.element_ids or (block.id,)
        labels = {self.view.elements[ref].label for ref in block.element_ids if ref in self.view.elements}
        kinds = sorted(labels - {block.label})
        joined = f' <span class="muted">joins {", ".join(_e(kind) for kind in kinds)}</span>' if kinds else ""
        pages = f'<span class="pp">{_pages_text(block.pages)}</span>' if block.pages else ""
        note = '<span class="where dropped">in no chunk</span>' if loose else ""
        body = self._block_body(block)
        return (
            f'<div class="block k-{_family(block.label)}{" loose" if loose else ""}" '
            f'data-els="{_e(" ".join(ids))}">'
            f'<div class="meta"><span class="kind">{_e(block.label)}</span>'
            f'<span class="bno">block {block.block_no}</span>{pages}{note}{joined}</div>'
            f"{body}</div>"
        )

    def _block_body(self, block: BlockRow) -> str:
        asset_by_sha = {asset.asset_sha256: asset for asset in self.view.assets}
        if block.segments:
            parts: list[str] = []
            for segment in block.segments:
                if segment.kind == "text" and segment.text:
                    parts.append(f'<p class="t">{_e(segment.text)}</p>')
                elif segment.kind == "asset" and segment.asset_sha256:
                    parts.append(
                        self._inline_asset(segment.asset_sha256, asset_by_sha.get(segment.asset_sha256))
                    )
            if parts:
                return "".join(parts)
        text = f'<p class="t">{_e(block.text)}</p>' if block.text else ""
        attached = "".join(self._inline_asset(sha, asset_by_sha.get(sha)) for sha in (block.asset_ids or ()))
        return text + attached or f'<p class="t">{_e(block.text)}</p>'

    def _inline_asset(self, sha: str, asset: AssetRow | None) -> str:
        shown = self.assets.get(sha)
        role = asset.role.value if asset is not None else "asset"
        dims = f"{asset.width}x{asset.height}px" if asset is not None else ""
        anchor = f" · {asset.anchor}" if asset is not None else ""
        caption = f'<span class="cap">{_e(asset.caption_text)}</span>' if asset and asset.caption_text else ""
        img = (
            f'<a href="{_e(shown.href)}" target="_blank">'
            f'<img src="{_e(shown.href)}" alt="{_e(role)} {_e(sha[:12])}" loading="lazy"/></a>'
            if shown is not None and shown.href is not None
            else '<div class="asset-img missing">image unavailable</div>'
        )
        return (
            f'<figure class="inline-asset" data-el="asset:{_e(sha)}">{img}'
            f'<figcaption><span class="kind">{_e(role)}</span> '
            f'<code title="{_e(sha)}">{_e(sha[:12])}</code> '
            f'<span class="muted">{_e(dims)}{_e(anchor)}</span> '
            f"{_hash_badge(shown)}{caption}</figcaption></figure>"
        )


def _end(chunk: ChunkRow) -> str:
    return f'</div></div><div class="mark end"><span>chunk {chunk.chunk_no} ends</span></div></article>'


def _figure_boxes(blocks: Sequence[BlockRow], page: int) -> str:
    return "".join(
        f'<g class="box k-{_family(block.label)}" data-el="{_e(block.id)}">{_rect(source.bbox)}'
        f"<title>block {block.block_no} · {_e(block.label)}</title></g>"
        for block in blocks
        for source in block.lineage.sources
        if source.page == page and source.bbox is not None
    )


def _pages_text(pages: Sequence[int]) -> str:
    if not pages:
        return "no page"
    first, last = min(pages), max(pages)
    return f"p. {first}" if first == last else f"pp. {first}{_TO}{last}"


def _doc_line(doc: str, media: str, title: str | None) -> str:
    named = f"{_e(title)} · " if title else ""
    return f'{named}<code class="sha">{_e(doc)}</code> · {_e(media)}'


def _level(level: int) -> int:
    return min(max(level, 0), 6)


def _family(label: str) -> str:
    return _KINDS.get(label, "other")


def _code(text: str) -> str:
    return f"<code>{_e(text)}</code>"


def _e(text: str | None) -> str:
    return html.escape(text or "", quote=True)


def _document(title: str, body: str) -> str:
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<meta http-equiv="Content-Security-Policy" content="{_POLICY}">'
        '<meta name="referrer" content="no-referrer">'
        f"<title>{_e(title)} — c2m inspect</title><style>{_STYLE}</style></head>"
        f'<body class="labels">{body}<script>{_SCRIPT}</script></body></html>\n'
    )


def _minified(text: str) -> str:
    return re.sub(r"\s*\n\s*", "", text)


_STYLE = _minified(
    """
:root{--paper:#fbfaf7;--ink:#1d1f23;--muted:#6b6f78;--line:#dedbd3;--panel:#ffffff;--accent:#2f5bd3;
--warn:#a4441b;--calm:#2f7a4a;--heading:#7a3fc4;--text:#2563eb;--list:#0f8a8a;--table:#d9730d;
--picture:#2f8f3a;--caption:#9a7b12;--formula:#c2378a;--furniture:#7d8590;--other:#56606e;color-scheme:light}
@media (prefers-color-scheme:dark){:root{--paper:#15171b;--ink:#e6e4df;--muted:#9aa0aa;--line:#2c3038;
--panel:#1c1f24;--accent:#7b9cff;--warn:#f08a5d;--calm:#6cc48a;--heading:#b48cf2;--text:#6ea0ff;
--list:#45c6c6;--table:#f5a35c;--picture:#6fcf7a;--caption:#e0c048;--formula:#f07ac0;--furniture:#9aa3ad;
--other:#a3adbb;color-scheme:dark}}
*{box-sizing:border-box}
html,body{margin:0;background:var(--paper);color:var(--ink)}
body{font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}
a{color:var(--accent)}
code{font:12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace}
.sha{word-break:break-all}
.muted{color:var(--muted)}
.bar{position:sticky;top:0;z-index:5;display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;
justify-content:space-between;padding:10px 16px;background:var(--panel);border-bottom:1px solid var(--line)}
.crumbs{font-weight:600;overflow-wrap:anywhere}.sep{color:var(--muted);margin:0 4px}
.neighbours,.legend{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center}
.facts{padding:16px;max-width:1400px;margin:0 auto}
.facts-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:0 32px}
h1{font-size:22px;margin:0 0 4px;overflow-wrap:anywhere}h1 small{color:var(--muted);font-weight:400}
h2{font-size:15px;margin:16px 0 6px}
.doc{margin:0 0 12px;color:var(--muted)}
.facts-list{display:grid;grid-template-columns:max-content 1fr;gap:4px 14px;margin:0 0 12px}
.facts-list dt{color:var(--muted)}.facts-list dd{margin:0;overflow-wrap:anywhere}
table.conf{border-collapse:collapse;margin:8px 0;font-variant-numeric:tabular-nums;display:block;
overflow-x:auto}
table.conf caption{text-align:left;font-weight:600;padding-bottom:4px}
table.conf th,table.conf td{border:1px solid var(--line);padding:3px 8px;text-align:left}
table.conf th{background:var(--panel);font-weight:600}
.escalation,.resolution{border-left:3px solid var(--line);padding:2px 12px;margin:10px 0}
.escalation h2,.resolution h2{margin-top:4px}
.escalation.warn{border-color:var(--warn)}.escalation.calm{border-color:var(--calm)}
.escalation ul{margin:4px 0 8px;padding-left:20px}
p.warn{color:var(--warn)}
.note{background:var(--panel);border:1px solid var(--line);border-left:3px solid var(--accent);
padding:8px 12px;border-radius:4px;max-width:900px}
.split{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:16px;padding:0 16px 32px;
max-width:1400px;margin:0 auto;align-items:start}
.sheet{margin:0;position:sticky;top:56px}
.sheet figcaption{color:var(--muted);font-size:12px;margin-top:6px}
.sheet.missing{border:1px dashed var(--line);padding:24px;color:var(--muted)}
svg.page{display:block;width:100%;height:auto;background:#fff;border:1px solid var(--line);
box-shadow:0 1px 3px rgba(0,0,0,.12)}
svg.page rect{fill:transparent;stroke-width:calc(var(--font) / 7)}
svg.page .box>rect{stroke:var(--c);fill:color-mix(in srgb,var(--c) 7%,transparent)}
svg.page .ghost>rect{stroke:var(--c);stroke-opacity:.35;stroke-dasharray:calc(var(--font) / 3)}
svg.page .furniture>rect{stroke-dasharray:calc(var(--font) / 2)}
svg.page .tag{display:none}
body.labels svg.page .box .tag{display:inline}
svg.page .tag rect{fill:var(--c);stroke:none;opacity:.9}
svg.page .tag text{font:600 var(--font) -apple-system,system-ui,sans-serif;fill:#fff}
svg.page .hot>rect{stroke-width:calc(var(--font) / 3);fill:color-mix(in srgb,var(--c) 22%,transparent)}
svg.page rect.whole{stroke:var(--accent);stroke-width:calc(var(--font) / 2);stroke-dasharray:var(--font)}
.reading-head{display:flex;justify-content:space-between;align-items:baseline;gap:12px}
.toggle{color:var(--muted);font-size:12px;white-space:nowrap}
ol.elements,ul.elements{list-style:none;margin:0;padding:0}
.el,.block,.figures li{border:1px solid var(--line);border-left:4px solid var(--c);background:var(--panel);
border-radius:4px;padding:6px 10px;margin:0 0 6px}
.el.hot,.block.hot{outline:2px solid var(--c);outline-offset:1px}
.meta{display:flex;flex-wrap:wrap;gap:4px 10px;align-items:baseline;font-size:12px;color:var(--muted)}
.n{font-weight:700;color:var(--c);min-width:1.5em}
.kind{font:600 11px ui-monospace,Menlo,monospace;color:var(--c)}
.layer{font-size:11px;border:1px solid var(--line);border-radius:3px;padding:0 4px}
.where.dropped{color:var(--warn)}
p.t{margin:4px 0 0;white-space:pre-wrap;overflow-wrap:anywhere}
.k-heading{--c:var(--heading)}.k-text{--c:var(--text)}.k-list{--c:var(--list)}.k-table{--c:var(--table)}
.k-picture{--c:var(--picture)}.k-caption{--c:var(--caption)}.k-formula{--c:var(--formula)}
.k-furniture{--c:var(--furniture)}.k-other{--c:var(--other)}
.swatch{font-size:11px;color:var(--c)}.swatch::before{content:"";display:inline-block;width:9px;height:9px;
margin-right:4px;border:2px solid var(--c);border-radius:2px;vertical-align:-1px}
.counts{margin:0 0 10px}
nav.pages{display:flex;flex-wrap:wrap;gap:4px;align-items:center}
nav.pages a{min-width:2.2em;text-align:center;border:1px solid var(--line);border-radius:3px;padding:0 4px;
text-decoration:none;background:var(--panel)}
nav.pages a.vlm{border-color:var(--accent);border-style:dashed}
.layout{display:grid;grid-template-columns:260px minmax(0,1fr);gap:16px;max-width:1400px;margin:0 auto;
padding:0 16px 48px}
.toc{position:sticky;top:56px;max-height:calc(100vh - 72px);overflow:auto;font-size:13px}
.toc h2{margin-top:0}
ol.sections{list-style:none;margin:0;padding:0}
ol.sections li{margin:2px 0}
.lvl-2{padding-left:12px}.lvl-3{padding-left:24px}.lvl-4{padding-left:36px}.lvl-5{padding-left:48px}
.lvl-6{padding-left:60px}
h2.section{font-size:18px;margin:28px 0 10px;padding:0 0 4px;border-bottom:1px solid var(--line)}
h2.section.lvl-2{font-size:16px}
h2.section.lvl-3,h2.section.lvl-4,h2.section.lvl-5,h2.section.lvl-6{font-size:15px}
.sno{color:var(--muted);font-weight:400}
h2.section,.chunk{scroll-margin-top:64px}
.chunk{border:1px solid var(--line);border-radius:6px;margin:12px 0;
background:color-mix(in srgb,var(--panel) 60%,transparent)}
.mark{display:flex;flex-wrap:wrap;justify-content:space-between;gap:4px 12px;padding:5px 10px;font-size:12px;
font-weight:600}
.mark.begin{border-bottom:1px dashed var(--line);color:var(--accent)}
.mark.begin span:first-child::before{content:"\\25B6  "}
.mark.end{border-top:1px dashed var(--line);color:var(--muted)}
.mark.end span::before{content:"\\25C0  "}
.chunk-body{display:grid;grid-template-columns:minmax(0,1fr) 200px;gap:12px;padding:10px}
.chunk-body .prov{order:2}
.prov{display:flex;flex-direction:column;gap:8px}
.thumb{display:block;text-decoration:none;color:var(--muted);font-size:12px}
.thumb span{display:block;margin-top:2px}
.thumb.missing{border:1px dashed var(--line);padding:12px}
.block.loose{border-style:dashed}
.blocks .block:last-child{margin-bottom:0}
svg.page .asset-box>rect{stroke-dasharray:calc(var(--font) / 2) calc(var(--font) / 4);
stroke-width:calc(var(--font) / 5)}
.badge{font:600 11px ui-monospace,Menlo,monospace;border-radius:3px;padding:1px 5px;
border:1px solid var(--line)}
.badge.ok{color:var(--calm);border-color:var(--calm)}.badge.warn{color:var(--warn);border-color:var(--warn)}
.asset-row{display:flex;gap:10px;align-items:flex-start}
.asset-img{flex:0 0 110px;display:block;border:1px solid var(--line);border-radius:4px;overflow:hidden;
background:#fff}
.asset-img img{display:block;width:110px;max-height:110px;object-fit:contain}
.asset-img.missing{padding:12px 6px;text-align:center;font-size:11px;color:var(--muted)}
.asset-info{min-width:0;flex:1}
.inventory{margin:12px 0;border:1px solid var(--line);border-radius:6px;padding:8px 12px;
background:var(--panel)}
.inventory summary{cursor:pointer;font-weight:600}
.inv-thumb{display:block;width:72px;max-height:72px;object-fit:contain;background:#fff;
border:1px solid var(--line);border-radius:3px}
.inline-asset{margin:8px 0 4px;padding:8px;border:1px solid var(--line);border-radius:6px;
background:var(--paper)}
.inline-asset img{display:block;max-width:100%;max-height:360px;object-fit:contain;background:#fff;
border:1px solid var(--line);border-radius:4px}
.inline-asset figcaption{margin-top:6px;display:flex;flex-wrap:wrap;gap:4px 8px;align-items:center;
font-size:12px}
.inline-asset .cap{display:block;flex-basis:100%;color:var(--ink);margin-top:2px}
@media (max-width:900px){.split,.layout{grid-template-columns:minmax(0,1fr)}.sheet{position:static}
.toc{position:static;max-height:40vh}}
@media (max-width:700px){.bar{position:static}.chunk-body{grid-template-columns:minmax(0,1fr)}
.prov{flex-direction:row;flex-wrap:wrap}.thumb{width:140px}}
"""
)

_SCRIPT = _minified(
    """
(function(){
var labels=document.getElementById("labels");
if(labels){labels.addEventListener("change",function(){document.body.classList.toggle("labels",labels.checked);});}
function ids(node){var one=node.getAttribute("data-el");
return one?[one]:(node.getAttribute("data-els")||"").split(" ");}
function mark(node,on){
var scope=node.closest(".chunk")||document;
ids(node).forEach(function(id){if(!id){return;}
scope.querySelectorAll('[data-el="'+id+'"]').forEach(function(hit){hit.classList.toggle("hot",on);});});
if(node.hasAttribute("data-els")){node.classList.toggle("hot",on);}}
document.addEventListener("mouseover",function(event){var node=event.target.closest("[data-el],[data-els]");
if(node){mark(node,true);}});
document.addEventListener("mouseout",function(event){var node=event.target.closest("[data-el],[data-els]");
if(node){mark(node,false);}});
})();
"""
)
