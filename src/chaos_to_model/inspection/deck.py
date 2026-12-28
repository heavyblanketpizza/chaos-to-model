"""Workspace snapshot loader for the Grand Signal Deck Live TUI."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import duckdb

from chaos_to_model.store.cas import ObjectStore

type ProofMode = Literal["dual", "visual_only", "text_only", "metadata"]

_STAGE_BY_TABLE: dict[str, int] = {
    "files": 0,
    "documents": 0,
    "rights": 0,
    "pages": 1,
    "screens": 2,
    "parses": 3,
    "resolutions": 4,
    "elements": 5,
    "assets": 5,
    "figures": 5,
    "compositions": 6,
    "blocks": 6,
    "sections": 6,
    "chunks": 6,
    "languages": 7,
    "pii": 8,
    "sensitivity": 8,
    "quality": 9,
    "quality_scores": 9,
    "sketches": 10,
    "catalog": 11,
    "works": 12,
    "contexts": 13,
    "generations": 14,
    "synthetic_texts": 14,
    "qa_pairs": 14,
    "vettings": 15,
    "judgments": 16,
}

_DEFAULT_W_PT = 538.0
_DEFAULT_H_PT = 737.0
_SHORT_ID = 16
_HASH_SHORT = 10
_SHORT_FILE_MAX = 34
_SHORT_MODEL_MAX = 28
_SUMMARY_MAX = 80
_EPUB_TOP_H = 0.42
_EPUB_BLOCK_STEP = 0.14
_EPUB_MAX_TEXT_BOXES = 4
_MIN_WORD_LEN = 2
_TIMES = "\u00d7"
PAGED_MEDIA_TYPES: frozenset[str] = frozenset({"pdf", "jpeg", "png", "tiff", "webp"})


@dataclass(frozen=True, slots=True)
class DeckCheck:
    """One deterministic recipe or provenance check shown in the CHECKS panel."""

    name: str
    passed: bool
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class DeckJudge:
    """Judge consensus state (or unjudged status) shown in the JUDGE panel."""

    model: str
    verdict: str
    passed_votes: int
    total_votes: int
    detail: str
    judged: bool = True


@dataclass(frozen=True, slots=True)
class DeckHop:
    """One provenance chain hop shown in the LINEAGE panel."""

    name: str
    target: str
    payload: str
    tool: str
    highlight: bool = False


@dataclass(frozen=True, slots=True)
class DeckElement:
    """One page layout element with coordinates in page points (`0..width_pt`, `0..height_pt`)."""

    ref: str
    label: str
    text: str
    left: float
    top: float
    right: float
    bottom: float
    active: bool = False
    tag: str = ""


@dataclass(frozen=True, slots=True)
class DeckVisualProof:
    """Visual figure/plate evidence metadata and optional CAS image path."""

    ref: str
    asset_sha256: str
    size_str: str
    box_str: str
    norm_str: str
    caption: str
    y_frac: float
    asset_path: Path | None = None
    y0_frac: float | None = None
    y1_frac: float | None = None


@dataclass(frozen=True, slots=True)
class DeckTextProof:
    """Verbatim text evidence metadata anchored to a page element when available."""

    ref: str
    quote: str
    span_str: str
    box_str: str
    precision: str
    y_frac: float
    y0_frac: float | None = None
    y1_frac: float | None = None


@dataclass(frozen=True, slots=True)
class DeckSnapshot:
    """Complete universal domain snapshot driving Grand Signal Deck Live on any workspace row."""

    table: str
    row_id: str
    row_full: str
    doc_sha256: str
    filename: str
    short_file: str
    media_type: str
    recipe: str
    language: str
    language_confidence: float | None
    signed: bool
    signer: str
    question: str
    answer: str
    key_summary: str
    generator_model: str
    proof_mode: ProofMode
    visual_proof: DeckVisualProof | None
    text_proof: DeckTextProof | None
    checks: tuple[DeckCheck, ...]
    judge: DeckJudge
    hops: tuple[DeckHop, ...]
    breadcrumb: str
    page_no: int
    total_pages: int
    printed_page: str
    subject_heading: str
    width_pt: float
    height_pt: float
    route_short: str
    page_engine: str
    elements: tuple[DeckElement, ...]
    stage_index: int
    can_render_page: bool
    page_asset_path: Path | None = None
    row_index: int = 0
    row_total: int = 1


@dataclass(frozen=True, slots=True)
class _AssetRecord:
    anchor: str
    asset_sha256: str
    role: str
    width: int
    height: int
    page_no: int | None
    raw_bbox: Mapping[str, Any] | None
    page_width_pt: float | None
    page_height_pt: float | None
    caption: str
    path: Path | None


@dataclass(frozen=True, slots=True)
class _DocContext:
    doc_sha256: str
    media_type: str
    total_pages: int
    filename: str
    short_file: str
    title: str | None
    lang: str
    lang_conf: float | None


@dataclass(frozen=True, slots=True)
class _DocFrame:
    con: duckdb.DuckDBPyConnection
    objects: ObjectStore
    doc: _DocContext
    signed: bool
    signer: str


@dataclass(frozen=True, slots=True)
class _PageFrame:
    page_no: int
    width_pt: float
    height_pt: float
    route_short: str
    page_engine: str
    assets: tuple[_AssetRecord, ...]
    elements: tuple[DeckElement, ...]


@dataclass(frozen=True, slots=True)
class _QaContext:
    context_id: str
    pages: tuple[int, ...]
    asset_shas: tuple[str, ...]
    block_ids: tuple[str, ...]


class DeckShowInput(Protocol):
    """Structural view of `Workspace.show()` results consumed by `build_deck_snapshot`."""

    @property
    def table(self) -> str: ...
    @property
    def row(self) -> Mapping[str, Any]: ...
    @property
    def steps(self) -> Sequence[Mapping[str, Any]]: ...
    @property
    def paths(self) -> Sequence[str]: ...
    @property
    def rights(self) -> Mapping[str, Any] | None: ...


def build_deck_snapshot(
    con: duckdb.DuckDBPyConnection,
    objects: ObjectStore,
    shown: DeckShowInput,
    *,
    signer_fingerprint: str | None = None,
) -> DeckSnapshot:
    """Build a universal `DeckSnapshot` for any row returned by `Workspace.show()`."""
    doc_sha = _resolve_doc_sha(shown.row)
    doc = _load_doc_context(con, doc_sha, shown.paths)
    signed, signer = _resolve_signer(con, doc_sha, signer_fingerprint)
    frame = _DocFrame(con=con, objects=objects, doc=doc, signed=signed, signer=signer)

    if shown.table == "qa_pairs":
        return _build_qa_snapshot(frame, shown.row)
    return _build_generic_snapshot(
        frame, table=shown.table, row=shown.row, steps=shown.steps, rights=shown.rights
    )


def _proof_mode(
    visual_proof: DeckVisualProof | None,
    text_proof: DeckTextProof | None,
) -> ProofMode:
    if visual_proof is not None and text_proof is not None:
        return "dual"
    if visual_proof is not None:
        return "visual_only"
    if text_proof is not None:
        return "text_only"
    return "metadata"


def _load_qa_context(con: duckdb.DuckDBPyConnection, context_id: str) -> _QaContext:
    ctx_row = (
        con.execute(
            "select pages, asset_ids, block_ids from current_contexts where id = ?",
            [context_id],
        ).fetchone()
        if context_id
        else None
    )
    if ctx_row is None:
        return _QaContext(context_id=context_id, pages=(), asset_shas=(), block_ids=())
    return _QaContext(
        context_id=context_id,
        pages=tuple(int(p) for p in (ctx_row[0] or ())),
        asset_shas=tuple(str(a) for a in (ctx_row[1] or ())),
        block_ids=tuple(str(b) for b in (ctx_row[2] or ())),
    )


def _resolve_page_frame(
    frame: _DocFrame,
    page_no: int,
    *,
    ctx_blocks: Sequence[str],
    assets: tuple[_AssetRecord, ...],
) -> _PageFrame:
    width_pt, height_pt, route_short, page_engine = _load_page_info(
        frame.con, frame.doc.doc_sha256, page_no, frame.doc.media_type
    )
    if not width_pt or not height_pt:
        if assets and assets[0].width > 0 and assets[0].height > 0:
            width_pt, height_pt = float(assets[0].width), float(assets[0].height)
        else:
            width_pt, height_pt = _DEFAULT_W_PT, _DEFAULT_H_PT
    raw_elements = _load_page_elements(
        frame, page_no, ctx_blocks=ctx_blocks, assets=assets, size_pt=(width_pt, height_pt)
    )
    return _PageFrame(
        page_no=page_no,
        width_pt=width_pt,
        height_pt=height_pt,
        route_short=route_short,
        page_engine=page_engine,
        assets=assets,
        elements=raw_elements,
    )


def _tag_qa_elements(
    raw_elements: Sequence[DeckElement],
    assets: Sequence[_AssetRecord],
    visual_proof: DeckVisualProof | None,
    text_proof: DeckTextProof | None,
) -> tuple[DeckElement, ...]:
    active_tags: dict[str, str] = {}
    if visual_proof is not None:
        active_tags[visual_proof.ref] = f"PROOF 1 · {visual_proof.ref}"
        for extra in assets[1:]:
            if extra.anchor and extra.anchor not in active_tags:
                active_tags[extra.anchor] = f"ASSET · {extra.anchor}"
    if text_proof is not None:
        tag_num = 2 if visual_proof is not None else 1
        active_tags[text_proof.ref] = f"PROOF {tag_num} · {text_proof.ref}"
    return tuple(
        replace(el, active=el.ref in active_tags, tag=active_tags.get(el.ref, "")) for el in raw_elements
    )


def _qa_hops(
    frame: _DocFrame,
    page: _PageFrame,
    qa_ctx: _QaContext,
    row: Mapping[str, Any],
    proofs: tuple[DeckVisualProof | None, DeckTextProof | None],
) -> tuple[DeckHop, ...]:
    visual_proof, text_proof = proofs
    row_full = str(row.get("id") or "")
    recipe = str(row.get("recipe") or "qa")
    lang = str(row.get("language") or frame.doc.lang or "und")
    gen_model = _short_model(str(row.get("generator_model") or "generator"))
    sample = int(row.get("sample") or 0) + 1
    page_short = f"p.{page.page_no:03d} / {frame.doc.total_pages:03d}"
    size_str = f"{round(page.width_pt)}{_TIMES}{round(page.height_pt)} pt"
    ctx_desc = f"p.{page.page_no} · {max(1, len(qa_ctx.block_ids))} blk" + (
        f" + {len(page.assets)} fig" if page.assets else ""
    )
    return (
        DeckHop("pair", f"{row_full[:_HASH_SHORT]}…", f"{recipe} · sample {sample} · {lang}", gen_model),
        DeckHop("context", f"{qa_ctx.context_id[:_HASH_SHORT]}…", ctx_desc, "contexts · v2"),
        DeckHop(
            "elements",
            _proof_refs_label(visual_proof, text_proof),
            _proof_desc_label(_proof_mode(visual_proof, text_proof)),
            page.route_short,
            highlight=True,
        ),
        DeckHop(
            "page",
            page_short,
            f"{size_str} · {len(page.elements)} boxed elements",
            page.page_engine,
            highlight=True,
        ),
        DeckHop(
            "file",
            f"{frame.doc.doc_sha256[:_HASH_SHORT]}…",
            frame.doc.short_file,
            f"c2m {_pkg_version()} · {'signed' if frame.signed else 'local'}",
        ),
    )


def _build_qa_snapshot(frame: _DocFrame, row: Mapping[str, Any]) -> DeckSnapshot:
    doc = frame.doc
    row_full = str(row.get("id") or "")
    qa_ctx = _load_qa_context(frame.con, str(row.get("context_id") or ""))
    assets = _load_assets(frame.con, frame.objects, doc.doc_sha256, qa_ctx.asset_shas)
    page_no = _pick_page_no(qa_ctx.pages, assets, doc.total_pages)
    page = _resolve_page_frame(frame, page_no, ctx_blocks=qa_ctx.block_ids, assets=assets)

    visual_proof = _build_visual_proof(assets, page.elements, page.width_pt, page.height_pt)
    text_proof = _build_text_proof(row.get("evidence"), page.elements, page.width_pt, page.height_pt)
    elements = _tag_qa_elements(page.elements, assets, visual_proof, text_proof)
    tagged_page = replace(page, elements=elements)

    judge = _load_judge(frame.con, row_full)
    has_vetting = bool(
        frame.con.execute(
            "select 1 from current_vettings where candidate_id = ? limit 1", [row_full]
        ).fetchone()
    )
    answer = _clean_line(str(row.get("answer") or ""))
    raw_short = row.get("short_answer")
    accepted_raw = row.get("accepted")
    accepted = accepted_raw if isinstance(accepted_raw, bool) else None
    key_summary = (
        (
            f"rejected · {_clean_line(str(raw_short))}"[:_SUMMARY_MAX]
            if accepted is False
            else _clean_line(str(raw_short))
        )
        if raw_short
        else _derive_key_summary(answer, accepted=accepted)
    )
    page_asset_path = _find_page_asset_path(frame.con, frame.objects, doc.doc_sha256, page_no, visual_proof)

    return DeckSnapshot(
        table="qa_pairs",
        row_id=row_full[:_SHORT_ID],
        row_full=row_full,
        doc_sha256=doc.doc_sha256,
        filename=doc.filename,
        short_file=doc.short_file,
        media_type=doc.media_type,
        recipe=str(row.get("recipe") or "qa"),
        language=str(row.get("language") or doc.lang or "und"),
        language_confidence=doc.lang_conf,
        signed=frame.signed,
        signer=frame.signer,
        question=_clean_line(str(row.get("question") or "")),
        answer=answer,
        key_summary=key_summary,
        generator_model=_short_model(str(row.get("generator_model") or "generator")),
        proof_mode=_proof_mode(visual_proof, text_proof),
        visual_proof=visual_proof,
        text_proof=text_proof,
        checks=_parse_checks(row.get("checks")),
        judge=judge,
        hops=_qa_hops(frame, tagged_page, qa_ctx, row, (visual_proof, text_proof)),
        breadcrumb="pair → context → elements+asset → page → file",
        page_no=page_no,
        total_pages=doc.total_pages,
        printed_page=_printed_page_label(doc.media_type, page_no, visual_proof),
        subject_heading=_pick_subject_heading(elements, doc.title, doc.short_file),
        width_pt=page.width_pt,
        height_pt=page.height_pt,
        route_short=page.route_short,
        page_engine=page.page_engine,
        elements=elements,
        stage_index=16 if judge.judged else (15 if has_vetting else 14),
        can_render_page=doc.media_type in PAGED_MEDIA_TYPES or page_asset_path is not None,
        page_asset_path=page_asset_path,
    )


def _build_generic_snapshot(
    frame: _DocFrame,
    *,
    table: str,
    row: Mapping[str, Any],
    steps: Sequence[Mapping[str, Any]],
    rights: Mapping[str, Any] | None,
) -> DeckSnapshot:
    doc = frame.doc
    row_full = str(row.get("id") or row.get("doc_sha256") or "")
    row_id = row_full[:_SHORT_ID] if row_full else table
    page_no = _generic_page_no(row)

    asset_shas: list[str] = []
    if table == "assets" and row.get("asset_sha256"):
        asset_shas.append(str(row["asset_sha256"]))
    else:
        asset_shas.extend(str(a) for a in _as_seq(row.get("asset_ids")) if a)
    assets = _load_assets(frame.con, frame.objects, doc.doc_sha256, asset_shas)
    page = _resolve_page_frame(frame, page_no, ctx_blocks=(), assets=assets)

    self_ref = str(row.get("self_ref") or row.get("anchor") or "")
    elements = tuple(
        replace(
            el,
            active=bool(self_ref and el.ref == self_ref),
            tag=f"ROW · {el.ref}" if self_ref and el.ref == self_ref else "",
        )
        for el in page.elements
    )
    tagged_page = replace(page, elements=elements)

    visual_proof = _build_visual_proof(assets, page.elements, page.width_pt, page.height_pt)
    row_text = _clean_line(
        str(
            row.get("text")
            or row.get("caption_text")
            or row.get("question")
            or doc.title
            or doc.filename
            or row_id
        )
    )
    row_y0, row_y1 = _y_span_from_row(row.get("bbox"), page.height_pt)
    text_proof = (
        DeckTextProof(
            ref=self_ref or f"{table}:{row_id[:8]}",
            quote=row_text[:220],
            span_str=f"0..{len(row_text)}",
            box_str=_format_box_from_row(row.get("bbox"), page.width_pt, page.height_pt),
            precision="element" if row.get("bbox") else "page",
            y_frac=_y_frac_from_row(row.get("bbox"), page.height_pt),
            y0_frac=row_y0,
            y1_frac=row_y1,
        )
        if row_text
        else None
    )

    rights_status = str((rights or {}).get("status") or "unknown")
    triage = _as_map(row.get("triage"))
    triage_verdict = str(triage.get("verdict")) if triage is not None else "stored"
    checks = _generic_checks(table, row, rights_status, doc, signed=frame.signed)
    judge = DeckJudge(
        model=f"table · {table}",
        verdict="VERIFIED" if triage_verdict != "quarantined" else "QUARANTINED",
        passed_votes=sum(1 for c in checks if c.passed),
        total_votes=max(1, len(checks)),
        detail=_generic_detail(row, rights, doc),
        judged=False,
    )

    hops = _generic_hops(frame, tagged_page, table=table, row_full=row_full, steps=steps)
    page_asset_path = _find_page_asset_path(frame.con, frame.objects, doc.doc_sha256, page_no, visual_proof)

    return DeckSnapshot(
        table=table,
        row_id=row_id,
        row_full=row_full,
        doc_sha256=doc.doc_sha256,
        filename=doc.filename,
        short_file=doc.short_file,
        media_type=doc.media_type,
        recipe=table,
        language=str(row.get("language") or doc.lang or "und"),
        language_confidence=doc.lang_conf,
        signed=frame.signed,
        signer=frame.signer,
        question=f"{table.upper()} · {doc.title or doc.short_file}",
        answer=row_text or f"{doc.media_type} · {doc.total_pages} pages · rights {rights_status}",
        key_summary=f"{table} · {doc.media_type} · rights {rights_status} · {triage_verdict}",
        generator_model=f"c2m {_pkg_version()}",
        proof_mode=_proof_mode(visual_proof, text_proof),
        visual_proof=visual_proof,
        text_proof=text_proof,
        checks=checks,
        judge=judge,
        hops=hops,
        breadcrumb=" → ".join(hop.name for hop in hops),
        page_no=page_no,
        total_pages=doc.total_pages,
        printed_page=_printed_page_label(doc.media_type, page_no, visual_proof),
        subject_heading=_pick_subject_heading(elements, doc.title, doc.short_file),
        width_pt=page.width_pt,
        height_pt=page.height_pt,
        route_short=page.route_short,
        page_engine=page.page_engine,
        elements=elements,
        stage_index=_STAGE_BY_TABLE.get(table, 6),
        can_render_page=doc.media_type in PAGED_MEDIA_TYPES or page_asset_path is not None,
        page_asset_path=page_asset_path,
    )


def _generic_page_no(row: Mapping[str, Any]) -> int:
    raw_page = row.get("page_no")
    if isinstance(raw_page, int) and raw_page > 0:
        return raw_page
    pages_field = _as_seq(row.get("pages"))
    if pages_field:
        first_page = pages_field[0]
        return int(first_page) if isinstance(first_page, int | str) else 1
    return 1


def _resolve_doc_sha(row: Mapping[str, Any]) -> str:
    direct = row.get("doc_sha256")
    if isinstance(direct, str) and direct:
        return direct
    lineage = _as_map(row.get("lineage"))
    if lineage is not None:
        sources = _as_seq(lineage.get("sources"))
        if sources:
            first = _as_map(sources[0])
            if first is not None and first.get("doc_sha256"):
                return str(first["doc_sha256"])
    return ""


def _load_doc_context(
    con: duckdb.DuckDBPyConnection,
    doc_sha: str,
    paths: Sequence[str],
) -> _DocContext:
    media_type = "pdf"
    page_count: int | None = None
    title: str | None = None
    lang = "und"
    lang_conf: float | None = None

    if doc_sha:
        doc_row = con.execute(
            "select media_type, page_count from current_documents where doc_sha256 = ? limit 1",
            [doc_sha],
        ).fetchone()
        if doc_row is not None:
            media_type = str(doc_row[0] or "pdf")
            page_count = int(doc_row[1]) if doc_row[1] is not None else None

        cat_row = con.execute(
            "select title, language from current_catalog where doc_sha256 = ? limit 1",
            [doc_sha],
        ).fetchone()
        if cat_row is not None:
            title = str(cat_row[0]).strip() if cat_row[0] else None
            if cat_row[1]:
                lang = str(cat_row[1])

        lang_row = con.execute(
            "select language, avg(confidence) from current_languages "
            "where doc_sha256 = ? group by 1 order by count(*) desc limit 1",
            [doc_sha],
        ).fetchone()
        if lang_row is not None and lang_row[0]:
            lang = str(lang_row[0])
            lang_conf = float(lang_row[1]) if lang_row[1] is not None else None

        if page_count is None:
            sec_row = con.execute(
                "select greatest(coalesce(max(page_no), 0), 1) from current_pages where doc_sha256 = ?",
                [doc_sha],
            ).fetchone()
            page_count = int(sec_row[0]) if sec_row and sec_row[0] else 1

    raw_path = paths[0] if paths else ""
    if not raw_path and doc_sha:
        file_row = con.execute(
            "select path from t_files where doc_sha256 = ? order by path limit 1",
            [doc_sha],
        ).fetchone()
        if file_row is not None and file_row[0]:
            raw_path = str(file_row[0])

    filename = Path(raw_path).name if raw_path else (f"{doc_sha[:12]}.doc" if doc_sha else "workspace")
    short_file = _shorten_filename(filename)
    return _DocContext(
        doc_sha256=doc_sha,
        media_type=media_type,
        total_pages=max(1, page_count or 1),
        filename=filename,
        short_file=short_file,
        title=title,
        lang=lang,
        lang_conf=lang_conf,
    )


def _resolve_signer(
    con: duckdb.DuckDBPyConnection,
    doc_sha: str,
    signer_fingerprint: str | None,
) -> tuple[bool, str]:
    export_row = (
        con.execute(
            "select signed_by from t_exports where signed_by is not null "
            "and list_contains(documents, ?) order by created_at desc limit 1",
            [doc_sha],
        ).fetchone()
        if doc_sha
        else None
    )
    if export_row is not None and export_row[0]:
        fp = str(export_row[0])
        return True, fp[:16]
    if signer_fingerprint:
        return True, signer_fingerprint[:16]
    return False, "unsigned"


def _load_assets(
    con: duckdb.DuckDBPyConnection,
    objects: ObjectStore,
    doc_sha: str,
    asset_shas: Sequence[str],
) -> tuple[_AssetRecord, ...]:
    if not doc_sha or not asset_shas:
        return ()
    rows = con.execute(
        "select anchor, asset_sha256, role, width, height, page_no, raw_bbox, "
        "page_width_pt, page_height_pt, caption_text "
        "from current_assets where doc_sha256 = ? and list_contains(?, asset_sha256)",
        [doc_sha, list(asset_shas)],
    ).fetchall()
    by_sha: dict[str, _AssetRecord] = {}
    for row in rows:
        sha = str(row[1])
        path = objects.path_of(sha)
        by_sha.setdefault(
            sha,
            _AssetRecord(
                anchor=str(row[0] or f"asset:{sha[:8]}"),
                asset_sha256=sha,
                role=str(row[2] or "figure"),
                width=int(row[3] or 0),
                height=int(row[4] or 0),
                page_no=int(row[5]) if row[5] is not None else None,
                raw_bbox=_as_map(row[6]),
                page_width_pt=float(row[7]) if row[7] is not None else None,
                page_height_pt=float(row[8]) if row[8] is not None else None,
                caption=_clean_line(str(row[9] or "")),
                path=path if path.is_file() else None,
            ),
        )
    return tuple(by_sha[sha] for sha in asset_shas if sha in by_sha)


def _pick_page_no(ctx_pages: Sequence[int], assets: Sequence[_AssetRecord], total_pages: int) -> int:
    for page in ctx_pages:
        if page > 0:
            return min(page, max(1, total_pages))
    for asset in assets:
        if asset.page_no is not None and asset.page_no > 0:
            return min(asset.page_no, max(1, total_pages))
    return 1


def _load_page_info(
    con: duckdb.DuckDBPyConnection,
    doc_sha: str,
    page_no: int,
    media_type: str,
) -> tuple[float, float, str, str]:
    if doc_sha and media_type == "pdf":
        row = con.execute(
            "select width_pt, height_pt, route from current_pages "
            "where doc_sha256 = ? and page_no = ? limit 1",
            [doc_sha, page_no],
        ).fetchone()
        if row is not None:
            route = str(row[2] or "standard")
            return (
                float(row[0] or _DEFAULT_W_PT),
                float(row[1] or _DEFAULT_H_PT),
                f"docling · {route}",
                "docling · pdf",
            )
    if media_type == "epub":
        return 0.0, 0.0, "epub · plate", "docling · epub"
    return _DEFAULT_W_PT, _DEFAULT_H_PT, f"{media_type} · native", f"c2m · {media_type}"


def _load_page_elements(
    frame: _DocFrame,
    page_no: int,
    *,
    ctx_blocks: Sequence[str],
    assets: Sequence[_AssetRecord],
    size_pt: tuple[float, float],
) -> tuple[DeckElement, ...]:
    doc_sha = frame.doc.doc_sha256
    if not doc_sha:
        return ()
    rows = frame.con.execute(
        "select self_ref, label, text, bbox from current_elements "
        "where doc_sha256 = ? and page_no = ? order by seq",
        [doc_sha, page_no],
    ).fetchall()
    parsed: list[DeckElement] = []
    for ref, label, text, raw_bbox in rows:
        bbox = _as_map(raw_bbox)
        if bbox is None:
            continue
        parsed.append(
            DeckElement(
                ref=str(ref),
                label=str(label or "text"),
                text=_clean_line(str(text or "")),
                left=float(bbox["l"]),
                top=float(bbox["t"]),
                right=float(bbox["r"]),
                bottom=float(bbox["b"]),
            )
        )
    if parsed:
        return tuple(parsed)
    return _synthesize_epub_elements(frame, ctx_blocks=ctx_blocks, assets=assets, size_pt=size_pt)


def _synthesize_epub_elements(
    frame: _DocFrame,
    *,
    ctx_blocks: Sequence[str],
    assets: Sequence[_AssetRecord],
    size_pt: tuple[float, float],
) -> tuple[DeckElement, ...]:
    width_pt, height_pt = size_pt
    doc_sha = frame.doc.doc_sha256
    out: list[DeckElement] = []
    margin = width_pt * 0.08
    top_y = height_pt * 0.06
    if assets:
        primary = assets[0]
        pic_bottom = height_pt * (0.06 + _EPUB_TOP_H)
        out.append(
            DeckElement(
                ref=primary.anchor,
                label="picture",
                text=primary.caption or f"plate {primary.width}{_TIMES}{primary.height}",
                left=margin,
                top=top_y,
                right=width_pt - margin,
                bottom=pic_bottom,
            )
        )
        top_y = pic_bottom + height_pt * 0.04

    block_texts: list[tuple[str, str, str]] = []
    if ctx_blocks:
        b_rows = frame.con.execute(
            "select id, label, text, element_ids from current_blocks "
            "where doc_sha256 = ? and list_contains(?, id) order by block_no",
            [doc_sha, list(ctx_blocks)],
        ).fetchall()
        for bid, label, text, el_ids in b_rows[:_EPUB_MAX_TEXT_BOXES]:
            ref = f"#/texts/{el_ids[0][:6]}" if el_ids else f"#/blocks/{str(bid)[:6]}"
            block_texts.append((ref, str(label or "text"), _clean_line(str(text or ""))))
    if not block_texts:
        e_rows = frame.con.execute(
            "select self_ref, label, text from current_elements "
            "where doc_sha256 = ? and length(text) > 0 order by seq limit ?",
            [doc_sha, _EPUB_MAX_TEXT_BOXES],
        ).fetchall()
        block_texts = [(str(r[0]), str(r[1] or "text"), _clean_line(str(r[2] or ""))) for r in e_rows]

    step = height_pt * _EPUB_BLOCK_STEP
    for idx, (ref, label, text) in enumerate(block_texts):
        y0 = min(height_pt * 0.88, top_y + idx * step)
        y1 = min(height_pt * 0.96, y0 + step * 0.78)
        out.append(
            DeckElement(
                ref=ref,
                label=label,
                text=text,
                left=margin,
                top=y0,
                right=width_pt - margin,
                bottom=max(y0 + 12.0, y1),
            )
        )
    return tuple(out)


def _build_visual_proof(
    assets: Sequence[_AssetRecord],
    elements: Sequence[DeckElement],
    width_pt: float,
    height_pt: float,
) -> DeckVisualProof | None:
    if not assets:
        return None
    primary = assets[0]
    match = next((el for el in elements if el.ref == primary.anchor), None)
    if match is not None:
        left, top, right, bottom = match.left, match.top, match.right, match.bottom
    elif primary.raw_bbox is not None:
        left = float(primary.raw_bbox["l"]) * width_pt
        top = float(primary.raw_bbox["t"]) * height_pt
        right = float(primary.raw_bbox["r"]) * width_pt
        bottom = float(primary.raw_bbox["b"]) * height_pt
    else:
        left, top, right, bottom = width_pt * 0.08, height_pt * 0.06, width_pt * 0.92, height_pt * 0.48

    norm_str = (
        f"{left / max(1.0, width_pt):.2f},{top / max(1.0, height_pt):.2f}"
        f"→{right / max(1.0, width_pt):.2f},{bottom / max(1.0, height_pt):.2f}"
    )
    box_str = f"{left:.0f},{top:.0f}→{right:.0f},{bottom:.0f} pt"
    size_str = f"{primary.width}{_TIMES}{primary.height} px" if primary.width and primary.height else "asset"
    caption = primary.caption or (match.text if match is not None else f"{primary.role} {primary.anchor}")
    y_frac = max(0.05, min(0.95, ((top + bottom) / 2.0) / max(1.0, height_pt)))
    y0_frac, y1_frac = _clamp_y_span(top, bottom, height_pt)
    return DeckVisualProof(
        ref=primary.anchor,
        asset_sha256=primary.asset_sha256,
        size_str=size_str,
        box_str=box_str,
        norm_str=norm_str,
        caption=caption,
        y_frac=y_frac,
        asset_path=primary.path,
        y0_frac=y0_frac,
        y1_frac=y1_frac,
    )


def _build_text_proof(
    raw_evidence: object,
    elements: Sequence[DeckElement],
    width_pt: float,
    height_pt: float,
) -> DeckTextProof | None:
    items = _as_seq(raw_evidence)
    if not items:
        return None
    first = _as_map(items[0])
    if first is None:
        return None
    quote = _clean_line(str(first.get("quote") or ""))
    if not quote:
        return None
    start = int(first.get("start") or 0)
    end = int(first.get("end") or len(quote))
    span_str = f"{start}..{end}"

    matched = _match_quote_element(quote, elements)
    if matched is not None:
        box_str = f"{matched.left:.0f},{matched.top:.0f}→{matched.right:.0f},{matched.bottom:.0f} pt"
        y_frac = max(0.05, min(0.95, ((matched.top + matched.bottom) / 2.0) / max(1.0, height_pt)))
        y0_frac, y1_frac = _clamp_y_span(matched.top, matched.bottom, height_pt)
        return DeckTextProof(
            ref=matched.ref,
            quote=quote,
            span_str=span_str,
            box_str=box_str,
            precision="element",
            y_frac=y_frac,
            y0_frac=y0_frac,
            y1_frac=y1_frac,
        )
    fallback_box = f"0,0→{width_pt:.0f},{height_pt:.0f} pt"
    return DeckTextProof(
        ref="context:span",
        quote=quote,
        span_str=span_str,
        box_str=fallback_box,
        precision="page",
        y_frac=0.62,
    )


def _match_quote_element(quote: str, elements: Sequence[DeckElement]) -> DeckElement | None:
    needle = _norm(quote)
    if not needle:
        return None
    text_els = [el for el in elements if el.label != "picture" and el.text]
    for el in text_els:
        if needle in _norm(el.text):
            return el
    probe = needle[: min(24, len(needle))]
    for el in text_els:
        if probe and probe in _norm(el.text):
            return el
    words = [word for word in needle.split() if len(word) >= _MIN_WORD_LEN]
    if not words:
        return text_els[0] if text_els else None
    best: tuple[int, DeckElement] | None = None
    for el in text_els:
        hay = _norm(el.text)
        hits = sum(1 for word in words if word in hay)
        if hits > 0 and (best is None or hits > best[0]):
            best = (hits, el)
    if best is not None:
        return best[1]
    return text_els[0] if text_els else None


def _parse_checks(raw: object) -> tuple[DeckCheck, ...]:
    items = (_as_map(item) for item in _as_seq(raw))
    return tuple(
        DeckCheck(
            name=str(item.get("name") or "check"),
            passed=bool(item.get("passed", False)),
            detail=str(item["detail"]) if item.get("detail") is not None else None,
        )
        for item in items
        if item is not None
    )


def _load_judge(con: duckdb.DuckDBPyConnection, pair_id: str) -> DeckJudge:
    row = con.execute(
        "select judge, verdict, votes from current_judgments where pair_id = ? limit 1",
        [pair_id],
    ).fetchone()
    if row is None:
        return DeckJudge(
            model="not judged yet",
            verdict="UNJUDGED",
            passed_votes=0,
            total_votes=3,
            detail="Run `c2m judge` to grade this pair against its evidence with a second model family.",
            judged=False,
        )
    model = _short_model(str(row[0] or "judge"))
    verdict_map = _as_map(row[1]) or {}
    votes_raw = [vote for item in _as_seq(row[2]) if (vote := _as_map(item)) is not None]
    if votes_raw:
        passed_votes = sum(1 for vote in votes_raw if vote.get("passed"))
        total_votes = len(votes_raw)
    else:
        passed_votes = 1 if verdict_map.get("passed") else 0
        total_votes = 1
    passed = bool(verdict_map.get("passed"))
    verdict = "SUPPORTED" if passed else "REJECTED"
    detail = _clean_line(str(verdict_map.get("detail") or "")) or f"{passed_votes} of {total_votes} votes"
    return DeckJudge(
        model=model,
        verdict=verdict,
        passed_votes=passed_votes,
        total_votes=total_votes,
        detail=detail,
        judged=True,
    )


def _generic_checks(
    table: str,
    row: Mapping[str, Any],
    rights_status: str,
    doc: _DocContext,
    *,
    signed: bool,
) -> tuple[DeckCheck, ...]:
    triage = _as_map(row.get("triage"))
    accepted = triage is None or bool(triage.get("verdict") == "accepted")
    return (
        DeckCheck("stored", passed=True),
        DeckCheck("lineage", passed=bool(row.get("lineage"))),
        DeckCheck("triage", passed=accepted),
        DeckCheck("rights", passed=rights_status != "unknown"),
        DeckCheck("language", passed=doc.lang != "und"),
        DeckCheck("signed", passed=signed or table != "exports"),
    )


def _generic_detail(
    row: Mapping[str, Any],
    rights: Mapping[str, Any] | None,
    doc: _DocContext,
) -> str:
    parts = [f"{doc.media_type} ({doc.total_pages}p)"]
    if rights and rights.get("status"):
        parts.append(f"rights {rights['status']}")
    if row.get("size"):
        parts.append(f"{int(row['size']):,} bytes")
    return " · ".join(parts)


def _generic_hops(
    frame: _DocFrame,
    page: _PageFrame,
    *,
    table: str,
    row_full: str,
    steps: Sequence[Mapping[str, Any]],
) -> tuple[DeckHop, ...]:
    doc = frame.doc
    hops: list[DeckHop] = [
        DeckHop(table[:8], f"{row_full[:_HASH_SHORT]}…", f"{doc.media_type} · p.{page.page_no}", "c2m")
    ]
    for step in steps[-3:]:
        op = str(step.get("op") or "step")
        tool = str(step.get("tool") or "c2m")
        model = str(step.get("model") or "")
        cfg = str(step.get("config_sha256") or "")[:_HASH_SHORT]
        hops.append(
            DeckHop(
                op[:8],
                f"{cfg}…" if cfg else op,
                model or f"op v{step.get('op_version', 1)}",
                tool,
                highlight=op in ("parse", "flatten", "compose"),
            )
        )
    hops.append(
        DeckHop(
            "file",
            f"{doc.doc_sha256[:_HASH_SHORT]}…" if doc.doc_sha256 else row_full[:_HASH_SHORT],
            f"{doc.short_file} · {len(page.elements)} el",
            f"{page.page_engine} · {'signed' if frame.signed else 'local'}",
            highlight=True,
        )
    )
    return tuple(hops[:5])


def _find_page_asset_path(
    con: duckdb.DuckDBPyConnection,
    objects: ObjectStore,
    doc_sha: str,
    page_no: int,
    visual_proof: DeckVisualProof | None,
) -> Path | None:
    if doc_sha:
        row = con.execute(
            "select asset_sha256 from current_assets where doc_sha256 = ? and anchor = ? limit 1",
            [doc_sha, f"page:{page_no}"],
        ).fetchone()
        if row is not None and row[0]:
            path = objects.path_of(str(row[0]))
            if path.is_file():
                return path
    if visual_proof is not None and visual_proof.asset_path is not None:
        return visual_proof.asset_path
    return None


def _pick_subject_heading(
    elements: Sequence[DeckElement],
    title: str | None,
    short_file: str,
) -> str:
    for el in elements:
        if el.label in ("section_header", "title") and el.text:
            return el.text
    if title:
        return title
    for el in elements:
        if el.text:
            return el.text
    return short_file


def _printed_page_label(
    media_type: str,
    page_no: int,
    visual_proof: DeckVisualProof | None,
) -> str:
    if media_type == "epub":
        if visual_proof is not None and "/" in visual_proof.ref:
            num = visual_proof.ref.rsplit("/", 1)[-1]
            return f"plate {num}"
        return f"sec {page_no:02d}"
    return f"p.{page_no:03d}"


def _proof_refs_label(
    visual: DeckVisualProof | None,
    text: DeckTextProof | None,
) -> str:
    if visual is not None and text is not None:
        return f"{visual.ref} + {text.ref}"
    if visual is not None:
        return visual.ref
    if text is not None:
        return text.ref
    return "row metadata"


def _proof_desc_label(mode: ProofMode) -> str:
    match mode:
        case "dual":
            return "text quote + figure proof"
        case "visual_only":
            return "visual crop proof only"
        case "text_only":
            return "verbatim text quote proof"
        case "metadata":
            return "row provenance metadata"


def _derive_key_summary(answer: str, *, accepted: bool | None = None) -> str:
    if not answer:
        return "rejected (no answer)" if accepted is False else "no answer"
    for sep in (". ", "。", "\n"):
        if sep in answer:
            first = answer.split(sep, 1)[0].strip()
            if first:
                summary = first[:_SUMMARY_MAX]
                return f"rejected · {summary}"[:_SUMMARY_MAX] if accepted is False else summary
    summary = answer[:_SUMMARY_MAX]
    return f"rejected · {summary}"[:_SUMMARY_MAX] if accepted is False else summary


def _shorten_filename(name: str) -> str:
    if len(name) <= _SHORT_FILE_MAX:
        return name
    stem = Path(name).stem
    suffix = Path(name).suffix
    keep = max(8, _SHORT_FILE_MAX - len(suffix) - 1)
    return f"{stem[:keep]}…{suffix}"


def _short_model(model: str) -> str:
    cleaned = model.split("@", 1)[0]
    if "/" in cleaned:
        cleaned = cleaned.rsplit("/", 1)[-1]
    if len(cleaned) <= _SHORT_MODEL_MAX:
        return cleaned
    return cleaned[: _SHORT_MODEL_MAX - 1] + "…"


def _format_box_from_row(raw_bbox: object, width_pt: float, height_pt: float) -> str:
    bbox = _as_map(raw_bbox)
    if bbox is not None and all(k in bbox for k in ("l", "t", "r", "b")):
        left, top = float(bbox["l"]), float(bbox["t"])
        right, bottom = float(bbox["r"]), float(bbox["b"])
        return f"{left:.0f},{top:.0f}→{right:.0f},{bottom:.0f} pt"
    return f"0,0→{width_pt:.0f},{height_pt:.0f} pt"


def _clamp_y_span(top: float, bottom: float, height_pt: float) -> tuple[float, float]:
    denom = max(1.0, height_pt)
    lo = min(top, bottom)
    hi = max(top, bottom)
    y0 = max(0.0, min(1.0, lo / denom))
    y1 = max(y0, min(1.0, hi / denom))
    return y0, y1


def _y_frac_from_row(raw_bbox: object, height_pt: float) -> float:
    bbox = _as_map(raw_bbox)
    if bbox is not None and "t" in bbox and "b" in bbox:
        mid = (float(bbox["t"]) + float(bbox["b"])) / 2.0
        return max(0.05, min(0.95, mid / max(1.0, height_pt)))
    return 0.5


def _y_span_from_row(raw_bbox: object, height_pt: float) -> tuple[float | None, float | None]:
    bbox = _as_map(raw_bbox)
    if bbox is not None and "t" in bbox and "b" in bbox:
        return _clamp_y_span(float(bbox["t"]), float(bbox["b"]), height_pt)
    return None, None


def _as_map(value: object) -> Mapping[str, Any] | None:
    return cast("Mapping[str, Any]", value) if isinstance(value, Mapping) else None


def _as_seq(value: object) -> Sequence[Any]:
    return cast("Sequence[Any]", value) if isinstance(value, list | tuple) else ()


def _clean_line(text: str) -> str:
    return " ".join(text.split())


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _pkg_version() -> str:
    try:
        return version("chaos-to-model")
    except PackageNotFoundError:
        return "0.1.1"
