"""Act 6 Verify & Audit Console renderer matching the v4_r3 Signal Deck design."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from chaos_to_model.cli.deck import canvas as cv
from chaos_to_model.cli.deck import palette as pal
from chaos_to_model.cli.deck.cassette_model import STAGE_SPECS

if TYPE_CHECKING:
    from chaos_to_model.export.bundle import ExportAudit
    from chaos_to_model.workspace import Status

VERIFY_MIN_W = 80
VERIFY_MIN_H = 24
VERIFY_FULL_W = 160
VERIFY_FULL_H = 45

_FULL_LAYOUT_MIN_W = 120
_FULL_LAYOUT_MIN_H = 30
_TALL_BODY_MIN_H = 38
_SPACER_TOP_MIN_H = 36
_FULL_PROOF_MIN_BODY_H = 34
_FULL_PROOF_H = 15
_COMPACT_PROOF_MIN_H = 12
_COMPACT_PROOF_MAX_H = 14
_LEFT_MIN_W = 56
_LEFT_MAX_W = 74
_LEFT_RATIO_PCT = 48
_PCT_BASE = 100
_MAX_LEDGER_ROWS = 9
_MAX_LEDGER_STAGES = 18
_KPI_COUNT = 4
_KPI_H = 3
_KIB = 1024
_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024
_THOUSAND = 1_000
_MILLION = 1_000_000
_SECONDS_PER_MIN = 60
_SHORT_ID_HEAD = 18
_SHORT_ID_TAIL = 10
_SHORT_SIG_CHARS = 24
_MIN_TILE_W = 2
_MIN_TILE_DOT_W = 10
_MIN_TILE_VAL_H = 2
_MIN_STAGE_CELL_W = 4
_MIN_LEDGER_H = 3
_MIN_LEDGER_W = 16
_MIN_CREST_BOX_W = 28
_MIN_CREST_H = 2
_MIN_CREST_FULL_H = 4
_MIN_SIG_TAG_W = 34
_MIN_FOOTER_SPARE = 3
_MIN_TREE_ROWS = 1
_MIN_NARROW_PANEL_H = 4
_MIN_COMPACT_2COL_STAGE_W = 36
_MIN_LANG_BAR_W = 12
_MAX_LANG_LEGEND = 4
_MAX_MODEL_LINES = 3
_PROMPT_GLYPH = "\u276f"

_REVEAL_VERIFIED_AT = 0.42
_REVEAL_CREST_AT = 0.58
_REVEAL_CORPUS_AT = 0.46
_REVEAL_MODELS_AT = 0.68
_REVEAL_TREE_START = 0.55
_REVEAL_TREE_SPAN = 0.37
_REVEAL_FOOTER_AT = 0.88
_REVEAL_STAGE_START = 0.14
_REVEAL_STAGE_SPAN = 0.42
_REVEAL_KPI_START = 0.04
_REVEAL_KPI_STEP = 0.05

_LANG_COLORS: tuple[int, ...] = (pal.CYAN, pal.TEAL, pal.LILAC, pal.GOLD, pal.BLUE)
_SUFFIX_COLORS: Mapping[str, int] = {
    ".parquet": pal.TEAL,
    ".jsonl": pal.GOLD,
    ".json": pal.LILAC,
    ".md": pal.ICE,
    ".py": pal.ORANGE,
}
_STAGE_CODE_BY_NAME: Mapping[str, str] = {name: code for code, name, _ in STAGE_SPECS}
_STAGE_ORDER_BY_NAME: Mapping[str, int] = {name: idx for idx, (_, name, _) in enumerate(STAGE_SPECS)}
_TRAINING_TARGETS = "mlx-vlm · TRL · Croissant 1.1 · HF Parquet · RL verifier"
_LINEAGE_NOTE = "Every row traces back to source file, page coords, crop SHA & votes."


@dataclass(frozen=True, slots=True)
class VerifyStageRow:
    """One pipeline stage summary row rendered inside the Verify & Audit ledger."""

    code: str
    name: str
    count_label: str
    duration: str = ""
    ok: bool = True


@dataclass(frozen=True, slots=True)
class VerifyFileItem:
    """One directory, file, or signature entry rendered in the export contents tree."""

    path: str
    size_bytes: int
    kind: Literal["dir", "file", "sig"] = "file"


@dataclass(frozen=True, slots=True)
class VerifyState:
    """Complete immutable state snapshot for the Act 6 Verify & Audit Console."""

    workspace_label: str
    profile: str
    export_dir: str
    export_id: str
    signed_by: str | None
    verified_files: int
    total_bytes: int
    signature_bytes: int = 0
    documents: int = 0
    works: int = 0
    chars: int = 0
    rows_total: int = 0
    rows_by_split: Mapping[str, int] = field(default_factory=dict[str, int])
    sets_by_kind: Mapping[str, int] = field(default_factory=dict[str, int])
    image_count: int = 0
    languages: Mapping[str, int] = field(default_factory=dict[str, int])
    stages: tuple[VerifyStageRow, ...] = ()
    models: tuple[str, ...] = ()
    files: tuple[VerifyFileItem, ...] = ()
    can_return_to_cassette: bool = False
    can_return_to_show: bool = False
    interactive: bool = False
    reveal_u: float = 1.0


@dataclass(frozen=True, slots=True)
class _Rect:
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True, slots=True)
class _FullGeom:
    left: _Rect
    proof: _Rect
    tree: _Rect
    sep_x: int
    lock_y: int
    body_y: int
    body_h: int


@dataclass(frozen=True, slots=True)
class _CompactGeom:
    status: _Rect
    proof: _Rect
    stages: _Rect
    tree: _Rect
    sep_x: int
    lock_y: int
    body_y: int
    body_h: int


@dataclass(frozen=True, slots=True)
class _BulkheadSpec:
    sep_x: int
    top_y: int
    height: int
    lock_y: int


@dataclass(frozen=True, slots=True)
class _TreeRow:
    item: VerifyFileItem
    prefix: str
    leaf: str


def _fmt_int(value: int) -> str:
    return f"{value:,}"


def _fmt_compact(value: int) -> str:
    if value >= _MILLION:
        return f"{value / _MILLION:.1f}M"
    if value >= _THOUSAND:
        return f"{value / _THOUSAND:.1f}K"
    return str(value)


def _fmt_bytes(size: int) -> str:
    if size >= _GIB:
        return f"{size / _GIB:.2f} GB"
    if size >= _MIB:
        return f"{size / _MIB:.1f} MB"
    if size >= _KIB:
        return f"{size / _KIB:.1f} KB"
    return f"{size} B"


def _fmt_duration(seconds: float) -> str:
    if seconds <= 0.0:
        return ""
    if seconds >= _SECONDS_PER_MIN:
        mins, rem = divmod(round(seconds), _SECONDS_PER_MIN)
        return f"{mins}m{rem:02d}s"
    return f"{seconds:.1f}s"


def _display_export_dir(raw: str) -> str:
    if not raw:
        return "export"
    normalized = raw.replace("\\", "/").rstrip("/")
    parts = Path(normalized).parts
    if "exports" in parts:
        idx = parts.index("exports")
        return "/".join(parts[idx:])
    return normalized


def _format_export_id(export_id: str, max_w: int) -> str:
    if not export_id:
        return "—"
    if len(export_id) <= max_w:
        return export_id
    if max_w >= _SHORT_ID_HEAD + _SHORT_ID_TAIL + 1:
        return f"{export_id[:_SHORT_ID_HEAD]}…{export_id[-_SHORT_ID_TAIL:]}"
    return cv.fit(export_id, max_w)


def _signer_short(signed_by: str | None, *, limit: int = _SHORT_SIG_CHARS) -> str:
    if not signed_by:
        return "unsigned"
    if len(signed_by) <= limit:
        return signed_by
    return f"{signed_by[:limit]}…"


def _build_stage_rows(status: Status | None) -> tuple[VerifyStageRow, ...]:
    if status is None or not status.stages:
        return ()
    durations: defaultdict[str, float] = defaultdict(float)
    for tp in status.throughput:
        durations[tp.stage] += tp.seconds
    ordered = sorted(
        status.stages,
        key=lambda item: (_STAGE_ORDER_BY_NAME.get(item.name, len(STAGE_SPECS)), item.name),
    )
    rows: list[VerifyStageRow] = []
    for stage in ordered:
        code = _STAGE_CODE_BY_NAME.get(stage.name, stage.name[:3].upper())
        count_label = str(stage.ok) if stage.failed == 0 else f"{stage.ok}/{stage.ok + stage.failed}"
        rows.append(
            VerifyStageRow(
                code=code,
                name=stage.name,
                count_label=count_label,
                duration=_fmt_duration(durations.get(stage.name, 0.0)),
                ok=stage.failed == 0,
            )
        )
    return tuple(rows)


def _build_file_tree(audit: ExportAudit) -> tuple[VerifyFileItem, ...]:
    entries_bytes = sum(entry.size_bytes for entry in audit.entries)
    manifest_bytes = max(0, audit.total_bytes - entries_bytes - audit.signature_bytes)
    root_pinned: list[VerifyFileItem] = [
        VerifyFileItem(path="manifest.json", size_bytes=manifest_bytes, kind="file")
    ]
    if audit.signature_present:
        root_pinned.append(VerifyFileItem(path="model.sig", size_bytes=audit.signature_bytes, kind="sig"))

    root_files: list[VerifyFileItem] = []
    dir_files: defaultdict[str, list[VerifyFileItem]] = defaultdict(list)
    dir_children: defaultdict[str, set[str]] = defaultdict(set)
    dir_sizes: defaultdict[str, int] = defaultdict(int)

    for entry in sorted(audit.entries, key=lambda item: item.path):
        rel = entry.path.strip("/")
        parts = rel.split("/")
        item = VerifyFileItem(path=rel, size_bytes=entry.size_bytes, kind="file")
        if len(parts) == 1:
            root_files.append(item)
            continue
        parent = "/".join(parts[:-1])
        dir_files[parent].append(item)
        for depth in range(1, len(parts)):
            cur = "/".join(parts[:depth])
            dir_sizes[cur] += entry.size_bytes
            ancestor = "/".join(parts[: depth - 1])
            dir_children[ancestor].add(cur)

    ordered: list[VerifyFileItem] = [*root_pinned, *root_files]

    def _emit_dir(dir_path: str) -> None:
        ordered.append(VerifyFileItem(path=f"{dir_path}/", size_bytes=dir_sizes[dir_path], kind="dir"))
        ordered.extend(dir_files.get(dir_path, ()))
        for child_dir in sorted(dir_children.get(dir_path, ())):
            _emit_dir(child_dir)

    for top_dir in sorted(dir_children.get("", ())):
        _emit_dir(top_dir)
    return tuple(ordered)


def build_verify_state(  # noqa: PLR0913
    audit: ExportAudit,
    *,
    status: Status | None = None,
    workspace_label: str = "",
    stages: Sequence[VerifyStageRow] = (),
    interactive: bool = False,
    can_return_to_cassette: bool = False,
    can_return_to_show: bool = False,
) -> VerifyState:
    """Build a renderable `VerifyState` from an `ExportAudit` and optional workspace `Status`."""
    stage_rows = tuple(stages) if stages else _build_stage_rows(status)
    rows_total = sum(audit.rows_by_split.values()) or sum(audit.sets_by_kind.values())
    docs = audit.documents or (status.documents if status is not None else 0)
    label = workspace_label or audit.profile or audit.directory.name or "workspace"
    return VerifyState(
        workspace_label=label,
        profile=audit.profile or "export",
        export_dir=str(audit.directory),
        export_id=audit.verification.export_id,
        signed_by=audit.verification.signed_by,
        verified_files=audit.verification.files,
        total_bytes=audit.total_bytes,
        signature_bytes=audit.signature_bytes,
        documents=docs,
        works=audit.works,
        chars=audit.chars,
        rows_total=rows_total,
        rows_by_split=dict(audit.rows_by_split),
        sets_by_kind=dict(audit.sets_by_kind),
        image_count=audit.image_count or audit.set_assets,
        languages=dict(audit.languages),
        stages=stage_rows,
        models=audit.models,
        files=_build_file_tree(audit),
        can_return_to_cassette=can_return_to_cassette,
        can_return_to_show=can_return_to_show,
        interactive=interactive,
        reveal_u=1.0,
    )


def _compute_tree_rows(items: Sequence[VerifyFileItem]) -> tuple[_TreeRow, ...]:
    parsed: list[tuple[VerifyFileItem, tuple[str, ...]]] = []
    for item in items:
        clean = item.path.strip("/")
        parts = tuple(clean.split("/")) if clean else (item.path,)
        parsed.append((item, parts))

    has_next_at_parent: list[bool] = [False] * len(parsed)
    for idx, (_, parts) in enumerate(parsed):
        parent = parts[:-1]
        for nxt in range(idx + 1, len(parsed)):
            nxt_parts = parsed[nxt][1]
            if len(nxt_parts) < len(parts):
                break
            if nxt_parts[:-1] == parent:
                has_next_at_parent[idx] = True
                break

    parent_continues: dict[tuple[str, ...], bool] = {}
    rows: list[_TreeRow] = []
    for idx, (item, parts) in enumerate(parsed):
        guides = [
            "│  " if parent_continues.get(parts[:level], False) else "   " for level in range(1, len(parts))
        ]
        branch = "├─ " if has_next_at_parent[idx] else "└─ "
        prefix = "".join(guides) + branch
        parent_continues[parts] = has_next_at_parent[idx]
        leaf = f"{parts[-1]}/" if item.kind == "dir" else parts[-1]
        rows.append(_TreeRow(item=item, prefix=prefix, leaf=leaf))
    return tuple(rows)


def _file_color(item: VerifyFileItem) -> tuple[int, bool]:
    if item.kind == "sig":
        return pal.GREEN, True
    if item.kind == "dir":
        return pal.BLUE, True
    name = item.path.rsplit("/", 1)[-1]
    if name == "manifest.json":
        return pal.CYAN, True
    return _SUFFIX_COLORS.get(Path(name).suffix.lower(), pal.BODY), False


def _verify_keys(state: VerifyState) -> tuple[tuple[str, str], ...]:
    if state.interactive:
        keys: list[tuple[str, str]] = []
        if state.can_return_to_cassette:
            keys.append(("b", "deck"))
        if state.can_return_to_show:
            keys.append(("i", "show"))
        keys.append(("q", "quit"))
        return tuple(keys)
    return (
        ("c2m verify", f"{state.verified_files}/{state.verified_files} ok"),
        ("c2m show -i", "browse"),
    )


def _draw_top_bar(scr: cv.DeckCanvas, state: VerifyState, u: float) -> None:
    signed = state.signed_by is not None
    accent = pal.GREEN if signed else pal.CYAN
    scr.fill(0, 0, scr.width, 1, " ", pal.ICE, pal.DEEP)
    x = scr.pill(1, 0, "C2M", pal.CYAN, pal.DEEP, bold=True)
    badge = "VERIFY & AUDIT" if scr.width >= VERIFY_MIN_W else "VERIFY"
    x = scr.pill(x + 1, 0, badge, accent, pal.DEEP, bold=True)

    right_label = "ECDSA VERIFIED" if signed else "SHA-256 VERIFIED"
    if scr.width < VERIFY_MIN_W:
        right_label = "ECDSA OK" if signed else "SHA-256 OK"
    lit = u >= _REVEAL_VERIFIED_AT
    right_w = cv.cell_w(right_label) + 2
    right_x = max(x + 2, scr.width - right_w - 1)
    scr.pill(
        right_x,
        0,
        right_label,
        accent if lit else pal.STORM,
        pal.DEEP if lit else pal.DIM,
        bold=True,
    )

    avail = right_x - x - 4
    if avail > 0:
        short_dir = _display_export_dir(state.export_dir)
        cmd = f"{state.workspace_label} · c2m verify {short_dir}"
        scr.put(x + 2, 0, _PROMPT_GLYPH, accent, pal.DEEP, bold=True)
        scr.put(x + 4, 0, cv.fit(cmd, avail), pal.ICE, pal.DEEP)


def _draw_bottom_bar(scr: cv.DeckCanvas, state: VerifyState) -> None:
    signed = state.signed_by is not None
    signer_tag = f"ECDSA P-256 {_signer_short(state.signed_by, limit=16)}" if signed else "unsigned"
    msg = (
        f"{state.verified_files}/{state.verified_files} SHA-256 · "
        f"{signer_tag} · {_fmt_bytes(state.total_bytes)}"
    )
    cv.draw_status_bar(
        scr,
        pill_label="VERIFIED",
        pill_bg=pal.GREEN if signed else pal.CYAN,
        msg=msg,
        keys=_verify_keys(state),
    )


def _draw_bulkhead(
    scr: cv.DeckCanvas,
    spec: _BulkheadSpec,
    *,
    signed: bool,
    u: float,
) -> None:
    if spec.sep_x <= 0 or spec.sep_x >= scr.width - 1 or spec.height <= 0:
        return
    lit_factor = cv.clamp(cv.span(u, 0.15, 0.45))
    for offset in range(spec.height):
        ry = spec.top_y + offset
        if ry == spec.lock_y:
            continue
        frac = offset / max(1, spec.height - 1)
        grad = pal.mix(pal.GREEN, pal.CYAN, frac)
        colour = pal.mix(pal.GUTTER, grad, 0.35 + 0.65 * lit_factor)
        scr.put(spec.sep_x, ry, "│", colour, pal.BG)

    if spec.top_y <= spec.lock_y < spec.top_y + spec.height:
        lock_col = (pal.GREEN if signed else pal.CYAN) if u >= _REVEAL_VERIFIED_AT else pal.DIM
        tick_col = pal.mix(pal.GUTTER, lock_col, 0.65)
        scr.put(spec.sep_x - 1, spec.lock_y, "─", tick_col, pal.BG)
        scr.put(spec.sep_x, spec.lock_y, "◈", lock_col, pal.BG, bold=True)
        scr.put(spec.sep_x + 1, spec.lock_y, "─", tick_col, pal.BG)


def _draw_kpi_tiles(scr: cv.DeckCanvas, rect: _Rect, state: VerifyState, u: float) -> None:
    signed = state.signed_by is not None
    signed_val = "ECDSA P-256" if signed else "SHA-256"
    signed_sub = _signer_short(state.signed_by, limit=12) if signed else "unsigned"
    splits_note = f"{len(state.rows_by_split)} splits" if state.rows_by_split else f"{state.image_count} imgs"
    tiles: tuple[tuple[str, str, str, int], ...] = (
        ("DOCS", _fmt_int(state.documents), f"{_fmt_compact(state.chars)} ch", pal.CYAN),
        ("WORKS", _fmt_int(state.works), f"{len(state.languages)} lang", pal.BLUE),
        ("ROWS", _fmt_int(state.rows_total), splits_note, pal.TEAL),
        ("SIGNED", signed_val, signed_sub, pal.GREEN if signed else pal.GOLD),
    )
    gaps = _KPI_COUNT - 1
    base_w = max(6, (rect.w - gaps) // _KPI_COUNT)
    rem = max(0, rect.w - gaps - base_w * _KPI_COUNT)
    cx = rect.x
    for idx, (label, value, sub, accent) in enumerate(tiles):
        tw = base_w + (1 if idx < rem else 0)
        if cx + tw > rect.x + rect.w:
            tw = rect.x + rect.w - cx
        if tw <= _MIN_TILE_W:
            break
        scr.fill(cx, rect.y, tw, min(_KPI_H, rect.h), " ", pal.ICE, pal.DEEP)
        if u >= _REVEAL_KPI_START + idx * _REVEAL_KPI_STEP:
            if tw >= _MIN_TILE_DOT_W:
                scr.put(cx + 1, rect.y, "●", accent, pal.DEEP)
                scr.put(cx + 3, rect.y, cv.fit(label, tw - 4), pal.DIM, pal.DEEP, bold=True)
            else:
                scr.put(cx + 1, rect.y, cv.fit(label, max(1, tw - 1)), pal.DIM, pal.DEEP, bold=True)
            if rect.h >= _MIN_TILE_VAL_H:
                scr.put(cx + 1, rect.y + 1, cv.fit(value, max(1, tw - 1)), accent, pal.DEEP, bold=True)
            if rect.h >= _KPI_H:
                scr.put(cx + 1, rect.y + 2, cv.fit(sub, max(1, tw - 2)), pal.SLATE, pal.DEEP)
        cx += tw + 1


def _draw_stage_cell(scr: cv.DeckCanvas, x: int, y: int, width: int, stage: VerifyStageRow) -> None:
    if width <= _MIN_STAGE_CELL_W:
        return
    glyph = "✓" if stage.ok else "✗"
    status_col = pal.GREEN if stage.ok else pal.CORAL
    code_col = pal.CYAN if stage.ok else pal.CORAL
    scr.put(x, y, glyph, status_col, pal.BG, bold=True)
    scr.put(x + 2, y, f"{stage.code[:3]:<3}", code_col, pal.BG, bold=True)

    right_parts = [stage.count_label]
    if stage.duration:
        right_parts.append(stage.duration)
    right_str = " ".join(right_parts)
    right_w = cv.cell_w(right_str)
    name_x = x + 6
    name_w = max(0, width - 6 - right_w - 1)
    if name_w > 0:
        scr.put(name_x, y, cv.fit(stage.name, name_w), pal.BODY, pal.BG)

    rx = x + width
    if stage.duration and right_w < width - 6:
        rx = scr.rput(rx, y, stage.duration, pal.DIM, pal.BG) - 1
    if stage.count_label and rx > name_x:
        scr.rput(rx, y, cv.fit(stage.count_label, max(1, rx - name_x)), status_col, pal.BG, bold=True)


def _draw_stage_ledger(
    scr: cv.DeckCanvas,
    rect: _Rect,
    stages: Sequence[VerifyStageRow],
    u: float,
    *,
    show_header: bool = True,
) -> int:
    min_h = _MIN_LEDGER_H if show_header else _MIN_TILE_VAL_H
    if rect.h < min_h or rect.w < _MIN_LEDGER_W:
        return rect.y
    y = rect.y
    if show_header:
        total = len(stages)
        ok_count = sum(1 for item in stages if item.ok)
        all_ok = ok_count == total
        extra = f" · +{total - _MAX_LEDGER_STAGES}" if total > _MAX_LEDGER_STAGES else ""
        hdr_col = pal.LILAC if all_ok else pal.CORAL
        hdr = f"STAGES ({ok_count}/{total} ok{extra})" if total else "STAGES (export-only audit)"
        scr.put(rect.x, y, cv.fit(hdr, rect.w), hdr_col, pal.BG, bold=True)
        y += 1
    if not stages:
        scr.put(rect.x, y, cv.fit("no workspace ledger rows recorded", rect.w), pal.DIM, pal.BG)
        return y + 1

    shown = stages[:_MAX_LEDGER_STAGES]
    avail_rows = max(1, rect.y + rect.h - y - 1)
    use_two_cols = rect.w >= _MIN_COMPACT_2COL_STAGE_W and len(shown) > 1
    row_budget = min(_MAX_LEDGER_ROWS, avail_rows)

    scr.fill(rect.x, y, rect.w, 1, " ", pal.DIM, pal.DEEP)
    if use_two_cols:
        col_w = (rect.w - 2) // 2
        col2_x = rect.x + col_w + 2
        col2_w = rect.w - col_w - 2
        scr.put(rect.x, y, "STAGE", pal.DIM, pal.DEEP, bold=True)
        scr.rput(rect.x + col_w, y, "UNITS", pal.DIM, pal.DEEP, bold=True)
        scr.put(col2_x, y, "STAGE", pal.DIM, pal.DEEP, bold=True)
        scr.rput(col2_x + col2_w, y, "UNITS", pal.DIM, pal.DEEP, bold=True)
        split = min(row_budget, (len(shown) + 1) // 2)
        visible_rows = min(row_budget, split)
        reveal_n = round(cv.span(u, _REVEAL_STAGE_START, _REVEAL_STAGE_SPAN) * visible_rows)
        for idx in range(min(visible_rows, reveal_n)):
            ry = y + 1 + idx
            _draw_stage_cell(scr, rect.x, ry, col_w, shown[idx])
            if split + idx < len(shown):
                _draw_stage_cell(scr, col2_x, ry, col2_w, shown[split + idx])
        return y + 1 + visible_rows

    scr.put(rect.x, y, "STAGE", pal.DIM, pal.DEEP, bold=True)
    scr.rput(rect.x + rect.w, y, "UNITS", pal.DIM, pal.DEEP, bold=True)
    visible_rows = min(avail_rows, len(shown))
    reveal_n = round(cv.span(u, _REVEAL_STAGE_START, _REVEAL_STAGE_SPAN) * visible_rows)
    for idx in range(min(visible_rows, reveal_n)):
        _draw_stage_cell(scr, rect.x, y + 1 + idx, rect.w, shown[idx])
    return y + 1 + visible_rows


def _draw_language_bar(scr: cv.DeckCanvas, x: int, y: int, width: int, languages: Mapping[str, int]) -> int:
    if not languages or width < _MIN_LANG_BAR_W:
        return y
    ordered = sorted(languages.items(), key=lambda item: (-item[1], item[0]))
    total = sum(count for _, count in ordered)
    if total <= 0:
        return y
    bar_w = min(width, max(_MIN_LANG_BAR_W, width))
    filled = 0
    for idx, (_, count) in enumerate(ordered[: len(_LANG_COLORS)]):
        seg_w = max(1, round(count / total * bar_w)) if idx < len(ordered) - 1 else max(0, bar_w - filled)
        seg_w = min(seg_w, bar_w - filled)
        if seg_w <= 0:
            break
        scr.put(x + filled, y, "█" * seg_w, _LANG_COLORS[idx % len(_LANG_COLORS)], pal.BG)
        filled += seg_w
    if filled < bar_w:
        scr.put(x + filled, y, "░" * (bar_w - filled), pal.GUTTER, pal.BG)

    legend_parts = [f"{code} {round(count * 100 / total)}%" for code, count in ordered[:_MAX_LANG_LEGEND]]
    if len(ordered) > _MAX_LANG_LEGEND:
        legend_parts.append(f"+{len(ordered) - _MAX_LANG_LEGEND}")
    scr.put(x, y + 1, cv.fit(" · ".join(legend_parts), width), pal.BODY, pal.BG)
    return y + 2


def _draw_corpus_block(scr: cv.DeckCanvas, rect: _Rect, state: VerifyState) -> int:
    y = rect.y
    limit = rect.y + rect.h
    scr.hline(rect.x, y, rect.w, "─", pal.LINE, pal.BG)
    y += 1
    if y < limit:
        scr.put(rect.x, y, cv.fit("CORPUS BREAKDOWN", rect.w), pal.BLUE, pal.BG, bold=True)
        y += 1
    if y + 1 < limit and state.languages:
        y = _draw_language_bar(scr, rect.x, y, rect.w, state.languages)
    elif y < limit:
        scr.put(rect.x, y, cv.fit("languages · unrecorded", rect.w), pal.DIM, pal.BG)
        y += 1

    splits = (
        " · ".join(f"{k} {_fmt_int(v)}" for k, v in state.rows_by_split.items())
        if state.rows_by_split
        else "none"
    )
    sets = (
        " · ".join(f"{k} {_fmt_int(v)}" for k, v in state.sets_by_kind.items())
        if state.sets_by_kind
        else "corpus shards only"
    )
    assets_line = (
        f"{_fmt_int(state.image_count)} images · {_fmt_int(state.chars)} chars · "
        f"{_fmt_bytes(state.total_bytes)}"
    )
    for label, text, color in (
        ("SPLITS ", splits, pal.ICE),
        ("SETS   ", sets, pal.TEAL),
        ("ASSETS ", assets_line, pal.BODY),
    ):
        if y >= limit:
            break
        scr.put(rect.x, y, label, pal.DIM, pal.BG, bold=True)
        scr.put(rect.x + 8, y, cv.fit(text, rect.w - 8), color, pal.BG)
        y += 1
    return y


def _draw_models_block(scr: cv.DeckCanvas, rect: _Rect, state: VerifyState) -> None:
    y = rect.y
    limit = rect.y + rect.h
    if y + 2 > limit:
        return
    if y + 3 <= limit:
        y += 1
    scr.hline(rect.x, y, rect.w, "─", pal.LINE, pal.BG)
    y += 1
    if y < limit:
        model_text = " · ".join(state.models) if state.models else "native extraction · no generator"
        scr.put(rect.x, y, "MODELS ", pal.LILAC, pal.BG, bold=True)
        lines_avail = min(_MAX_MODEL_LINES, max(1, limit - y - 1))
        used = scr.wrap_text(rect.x + 8, y, max(4, rect.w - 8), lines_avail, model_text, pal.ICE, pal.BG)
        y += max(1, used)
    if y < limit:
        signed = state.signed_by is not None
        signer_val = (
            f"ECDSA P-256 · {_signer_short(state.signed_by, limit=32)}"
            if signed
            else "unsigned · SHA-256 manifest only"
        )
        scr.put(rect.x, y, "SIGNER ", pal.GREEN if signed else pal.GOLD, pal.BG, bold=True)
        scr.put(rect.x + 8, y, cv.fit(signer_val, rect.w - 8), pal.TEAL if signed else pal.GOLD, pal.BG)


def _draw_corpus_and_models(scr: cv.DeckCanvas, rect: _Rect, state: VerifyState, u: float) -> None:
    if rect.h <= 0:
        return
    y = _draw_corpus_block(scr, rect, state) if u >= _REVEAL_CORPUS_AT else rect.y
    if u >= _REVEAL_MODELS_AT:
        _draw_models_block(scr, _Rect(rect.x, y, rect.w, max(0, rect.y + rect.h - y)), state)


def _draw_crest(scr: cv.DeckCanvas, rect: _Rect, *, signed: bool) -> None:
    if rect.w < _MIN_CREST_BOX_W or rect.h < _MIN_CREST_H:
        return
    accent = pal.GREEN if signed else pal.CYAN
    title = "◈ SHA-256 · ECDSA ◈" if signed else "◈ SHA-256 INTEGRITY ◈"
    sub = "READY FOR TRAINING"
    if rect.h >= _MIN_CREST_FULL_H:
        box_w = min(rect.w, max(cv.cell_w(title) + 8, cv.cell_w(sub) + 8, 36))
        bx = rect.x + max(0, (rect.w - box_w) // 2)
        scr.box(bx, rect.y, box_w, _MIN_CREST_FULL_H, accent, pal.DEEP, style="double")
        tx = bx + max(1, (box_w - cv.cell_w(title)) // 2)
        sx = bx + max(1, (box_w - cv.cell_w(sub)) // 2)
        scr.put(tx, rect.y + 1, cv.fit(title, box_w - 2), pal.WHITE, pal.DEEP, bold=True)
        scr.put(sx, rect.y + 2, cv.fit(sub, box_w - 2), accent, pal.DEEP, bold=True)
        return
    scr.fill(rect.x, rect.y, rect.w, 2, " ", pal.WHITE, pal.DEEP)
    tx = rect.x + max(0, (rect.w - cv.cell_w(title)) // 2)
    sx = rect.x + max(0, (rect.w - cv.cell_w(sub)) // 2)
    scr.put(tx, rect.y, cv.fit(title, rect.w), pal.WHITE, pal.DEEP, bold=True)
    scr.put(sx, rect.y + 1, cv.fit(sub, rect.w), accent, pal.DEEP, bold=True)


def _draw_proof_panel(scr: cv.DeckCanvas, rect: _Rect, state: VerifyState, u: float) -> None:
    signed = state.signed_by is not None
    accent = pal.GREEN if signed else pal.CYAN
    border_col = accent if u >= _REVEAL_CREST_AT else pal.GUTTER
    right_tag = f"{state.verified_files} files · {'SHA-256 + ECDSA' if signed else 'SHA-256'}"
    scr.panel(
        rect.x,
        rect.y,
        rect.w,
        rect.h,
        "c2m verify · CRYPTOGRAPHIC PROOF",
        accent,
        right=right_tag,
        right_fg=pal.TEAL,
        border=border_col,
        bg=pal.BG,
    )
    ix = rect.x + 2
    iw = max(4, rect.w - 4)
    y = rect.y + 1
    limit = rect.y + rect.h - 1
    if y >= limit:
        return

    short_dir = _display_export_dir(state.export_dir)
    scr.put(ix, y, _PROMPT_GLYPH, pal.NEON, pal.BG, bold=True)
    scr.put(ix + 2, y, cv.fit(f"c2m verify {short_dir}", iw - 2), pal.ICE, pal.BG, bold=True)
    y += 2 if rect.h >= _FULL_PROOF_H else 1

    if u >= _REVEAL_VERIFIED_AT:
        label_w = 11
        val_w = max(4, iw - label_w)
        sig_text = (
            f"model.sig ({_fmt_bytes(state.signature_bytes)}) · ECDSA P-256 {_signer_short(state.signed_by)}"
            if signed
            else "unsigned · SHA-256 manifest only"
        )
        rows: tuple[tuple[str, str, int, bool], ...] = (
            ("EXPORT ID", _format_export_id(state.export_id, val_w), pal.CYAN, True),
            ("MANIFEST", "✓ manifest.json validated (canonical JSON)", pal.BODY, False),
            (
                "FILES",
                f"✓ {state.verified_files}/{state.verified_files} SHA-256 OK",
                pal.GREEN,
                True,
            ),
            ("SIGNATURE", sig_text, pal.TEAL if signed else pal.GOLD, signed),
            ("PROFILE", f"{state.profile} · {_fmt_bytes(state.total_bytes)}", pal.ICE, False),
        )
        for label, value, color, is_bold in rows:
            if y >= limit:
                break
            scr.put(ix, y, f"{label:<9}", pal.DIM, pal.BG, bold=True)
            scr.put(ix + label_w, y, cv.fit(value, val_w), color, pal.BG, bold=is_bold)
            y += 1

    if u >= _REVEAL_CREST_AT:
        crest_y = y + 1 if y + _MIN_CREST_FULL_H + 1 <= limit else y
        rem_h = limit - crest_y
        if rem_h >= _MIN_CREST_H:
            crest_h = _MIN_CREST_FULL_H if rem_h >= _MIN_CREST_FULL_H else _MIN_CREST_H
            _draw_crest(scr, _Rect(ix, crest_y, iw, crest_h), signed=signed)
            note_y = crest_y + crest_h
            if note_y < limit:
                scr.put(ix, note_y, cv.fit(_LINEAGE_NOTE, iw), pal.DIM, pal.BG)


def _draw_file_tree_panel(scr: cv.DeckCanvas, rect: _Rect, state: VerifyState, u: float) -> None:
    signed = state.signed_by is not None
    right_tag = f"{state.verified_files} signed files" if signed else f"{state.verified_files} verified files"
    scr.panel(
        rect.x,
        rect.y,
        rect.w,
        rect.h,
        "EXPORT CONTENTS",
        pal.LILAC,
        right=right_tag,
        right_fg=pal.GOLD,
        border=pal.GUTTER,
        bg=pal.BG,
    )
    ix = rect.x + 2
    iw = max(4, rect.w - 4)
    y = rect.y + 1
    limit = rect.y + rect.h - 1
    if y >= limit:
        return

    header_dir = f"{_display_export_dir(state.export_dir)}/"
    total_str = _fmt_bytes(state.total_bytes)
    scr.put(ix, y, cv.fit(header_dir, max(4, iw - len(total_str) - 2)), pal.CYAN, pal.BG, bold=True)
    scr.rput(ix + iw, y, total_str, pal.DIM, pal.BG)
    y += 1

    avail_rows = limit - y
    if avail_rows < _MIN_TREE_ROWS:
        return
    if not state.files:
        scr.put(ix, y, cv.fit("(no files recorded)", iw), pal.DIM, pal.BG)
        return

    tree_rows = _compute_tree_rows(state.files)
    show_footer = len(tree_rows) + _MIN_FOOTER_SPARE <= avail_rows and u >= _REVEAL_FOOTER_AT
    list_budget = avail_rows - _MIN_FOOTER_SPARE if show_footer else avail_rows
    has_overflow = len(tree_rows) > list_budget
    visible_slots = max(1, list_budget - 1) if has_overflow else len(tree_rows)
    reveal_n = round(cv.span(u, _REVEAL_TREE_START, _REVEAL_TREE_SPAN) * visible_slots)

    for idx in range(min(visible_slots, reveal_n)):
        row = tree_rows[idx]
        ry = y + idx
        if ry >= limit:
            break
        size_str = (
            "" if row.item.kind == "dir" and row.item.size_bytes <= 0 else _fmt_bytes(row.item.size_bytes)
        )
        tag = " [ECDSA]" if row.item.kind == "sig" and iw >= _MIN_SIG_TAG_W else ""
        fg, is_bold = _file_color(row.item)
        size_fg = pal.SLATE if row.item.kind == "dir" else pal.DIM
        cx = scr.put(ix, ry, row.prefix, pal.SLATE, pal.BG)
        size_pad = len(size_str) + 2 if size_str else 0
        name_budget = max(2, iw - (cx - ix) - size_pad - len(tag))
        cx = scr.put(cx, ry, cv.fit(row.leaf, name_budget), fg, pal.BG, bold=is_bold)
        if tag:
            scr.put(cx, ry, tag, pal.TEAL, pal.BG)
        if size_str:
            scr.rput(ix + iw, ry, size_str, size_fg, pal.BG)

    if has_overflow and reveal_n >= visible_slots:
        overflow_items = tree_rows[visible_slots:]
        overflow_files = sum(1 for item in overflow_items if item.item.kind != "dir") or len(overflow_items)
        overflow_bytes = sum(item.item.size_bytes for item in overflow_items if item.item.kind != "dir")
        summary = f"└─ +{overflow_files} more files ({_fmt_bytes(overflow_bytes)})"
        scr.put(ix, min(limit - 1, y + visible_slots), cv.fit(summary, iw), pal.DIM, pal.BG)
    elif show_footer:
        fy = limit - _MIN_FOOTER_SPARE
        scr.hline(ix, fy, iw, "─", pal.LINE, pal.BG)
        scr.put(ix, fy + 1, "READY FOR TRAINING", pal.GOLD, pal.BG, bold=True)
        scr.put(ix, fy + 2, cv.fit(_TRAINING_TARGETS, iw), pal.BODY, pal.BG)


def _full_geometry(width: int, height: int) -> _FullGeom:
    left_w = max(_LEFT_MIN_W, min(_LEFT_MAX_W, (width - 4) * _LEFT_RATIO_PCT // _PCT_BASE))
    sep_x = 1 + left_w + 1
    right_x = sep_x + 2
    right_w = max(20, width - right_x - 1)

    body_y = 2 if height >= _SPACER_TOP_MIN_H else 1
    body_h = height - 4 if height >= _TALL_BODY_MIN_H else height - 2
    proof_h = (
        _FULL_PROOF_H
        if body_h >= _FULL_PROOF_MIN_BODY_H
        else max(_COMPACT_PROOF_MIN_H, min(_COMPACT_PROOF_MAX_H, body_h // 2))
    )
    lock_y = body_y + proof_h
    tree_y = lock_y + 1
    tree_h = max(4, body_y + body_h - tree_y)
    return _FullGeom(
        left=_Rect(1, body_y, left_w, body_h),
        proof=_Rect(right_x, body_y, right_w, proof_h),
        tree=_Rect(right_x, tree_y, right_w, tree_h),
        sep_x=sep_x,
        lock_y=lock_y,
        body_y=body_y,
        body_h=body_h,
    )


def _render_full(state: VerifyState, width: int, height: int) -> cv.DeckCanvas:
    u = cv.clamp(state.reveal_u)
    scr = cv.DeckCanvas(width, height, fill_bg=pal.BG)
    geom = _full_geometry(width, height)
    _draw_top_bar(scr, state, u)

    scr.panel(
        geom.left.x,
        geom.left.y,
        geom.left.w,
        geom.left.h,
        f"c2m status · {state.profile.upper()}",
        pal.CYAN,
        right=state.workspace_label,
        right_fg=pal.DIM,
        border=pal.GUTTER,
        bg=pal.BG,
    )
    lx = geom.left.x + 2
    lw = geom.left.w - 4
    cursor_y = geom.left.y + 1
    if geom.left.h >= _SPACER_TOP_MIN_H:
        scr.put(lx, cursor_y, _PROMPT_GLYPH, pal.NEON, pal.BG, bold=True)
        scr.put(
            lx + 2,
            cursor_y,
            cv.fit(f"c2m --workspace {state.workspace_label} status", lw - 2),
            pal.ICE,
            pal.BG,
            bold=True,
        )
        cursor_y += 1

    _draw_kpi_tiles(scr, _Rect(lx, cursor_y, lw, _KPI_H), state, u)
    cursor_y += _KPI_H + (1 if geom.left.h >= _SPACER_TOP_MIN_H else 0)

    left_bottom = geom.left.y + geom.left.h - 1
    corpus_reserve = 9 if geom.left.h >= _SPACER_TOP_MIN_H else 7
    stage_h = max(3, min(_MAX_LEDGER_ROWS + 2, left_bottom - cursor_y - corpus_reserve))
    after_stages = _draw_stage_ledger(scr, _Rect(lx, cursor_y, lw, stage_h), state.stages, u)
    corpus_y = after_stages + (1 if after_stages + corpus_reserve < left_bottom else 0)
    _draw_corpus_and_models(scr, _Rect(lx, corpus_y, lw, max(0, left_bottom - corpus_y)), state, u)

    _draw_bulkhead(
        scr,
        _BulkheadSpec(geom.sep_x, geom.body_y, geom.body_h, geom.lock_y),
        signed=state.signed_by is not None,
        u=u,
    )
    _draw_proof_panel(scr, geom.proof, state, u)
    _draw_file_tree_panel(scr, geom.tree, state, u)
    _draw_bottom_bar(scr, state)
    return scr


def _compact_geometry(width: int, height: int) -> _CompactGeom:
    body_y = 1
    body_h = max(8, height - 2)
    left_w = max(34, (width - 5) // 2)
    sep_x = 1 + left_w + 1
    right_x = sep_x + 2
    right_w = max(34, width - right_x - 1)
    top_h = max(8, min(11, body_h // 2))
    lock_y = body_y + top_h
    bot_y = lock_y
    bot_h = max(4, body_y + body_h - bot_y)
    return _CompactGeom(
        status=_Rect(1, body_y, left_w, top_h),
        proof=_Rect(right_x, body_y, right_w, top_h),
        stages=_Rect(1, bot_y, left_w, bot_h),
        tree=_Rect(right_x, bot_y, right_w, bot_h),
        sep_x=sep_x,
        lock_y=lock_y,
        body_y=body_y,
        body_h=body_h,
    )


def _render_compact(state: VerifyState, width: int, height: int) -> cv.DeckCanvas:
    u = cv.clamp(state.reveal_u)
    scr = cv.DeckCanvas(width, height, fill_bg=pal.BG)
    geom = _compact_geometry(width, height)
    signed = state.signed_by is not None
    _draw_top_bar(scr, state, u)

    scr.panel(
        geom.status.x,
        geom.status.y,
        geom.status.w,
        geom.status.h,
        f"c2m status · {state.profile}",
        pal.CYAN,
        right=state.workspace_label,
        right_fg=pal.DIM,
        border=pal.GUTTER,
        bg=pal.BG,
    )
    sx, sw = geom.status.x + 2, max(4, geom.status.w - 4)
    sy, slim = geom.status.y + 1, geom.status.y + geom.status.h - 1
    _draw_kpi_tiles(scr, _Rect(sx, sy, sw, min(2, max(1, slim - sy))), state, u)
    cy = sy + 3
    if cy < slim:
        langs = (
            " · ".join(f"{k}" for k, _ in sorted(state.languages.items(), key=lambda kv: (-kv[1], kv[0]))[:4])
            if state.languages
            else "unrecorded"
        )
        scr.put(sx, cy, cv.fit(f"LANGS  {langs}", sw), pal.BODY, pal.BG)
        cy += 1
    if cy < slim:
        splits = (
            " · ".join(f"{k}:{_fmt_int(v)}" for k, v in state.rows_by_split.items())
            if state.rows_by_split
            else "shards"
        )
        scr.put(sx, cy, cv.fit(f"SPLITS {splits}", sw), pal.TEAL, pal.BG)
        cy += 1
    if cy < slim:
        models_txt = " · ".join(state.models) if state.models else "native"
        scr.put(sx, cy, cv.fit(f"MODELS {models_txt}", sw), pal.LILAC, pal.BG)

    scr.panel(
        geom.stages.x,
        geom.stages.y,
        geom.stages.w,
        geom.stages.h,
        "STAGES",
        pal.LILAC,
        right=f"{sum(s.ok for s in state.stages)}/{len(state.stages)} ok",
        right_fg=pal.GREEN,
        border=pal.GUTTER,
        bg=pal.BG,
    )
    _draw_stage_ledger(
        scr,
        _Rect(geom.stages.x + 2, geom.stages.y + 1, max(4, geom.stages.w - 4), max(1, geom.stages.h - 2)),
        state.stages,
        u,
        show_header=False,
    )

    _draw_bulkhead(
        scr,
        _BulkheadSpec(geom.sep_x, geom.body_y, geom.body_h, geom.lock_y),
        signed=signed,
        u=u,
    )
    _draw_proof_panel(scr, geom.proof, state, u)
    _draw_file_tree_panel(scr, geom.tree, state, u)
    _draw_bottom_bar(scr, state)
    return scr


def _draw_narrow_proof(scr: cv.DeckCanvas, rect: _Rect, state: VerifyState) -> None:
    signed = state.signed_by is not None
    accent = pal.GREEN if signed else pal.CYAN
    scr.panel(rect.x, rect.y, rect.w, rect.h, "c2m verify", accent, border=accent, bg=pal.BG)
    ix, iw = rect.x + 2, max(2, rect.w - 4)
    limit = rect.y + rect.h - 1
    crest = "◈ SHA-256 · ECDSA ◈" if signed else "◈ SHA-256 INTEGRITY ◈"
    files_line = f"{state.verified_files}/{state.verified_files} SHA-256 OK · {_fmt_bytes(state.total_bytes)}"
    id_line = f"id {_format_export_id(state.export_id, max(4, iw - 3))}"
    sig_line = f"ECDSA P-256 {_signer_short(state.signed_by, limit=16)}" if signed else "unsigned"
    lines: tuple[tuple[str, int, bool], ...] = (
        (crest, accent, True),
        (files_line, pal.GREEN, True),
        (id_line, pal.CYAN, False),
        (sig_line, pal.TEAL if signed else pal.GOLD, False),
        ("READY FOR TRAINING", pal.GREEN, True),
    )
    for offset, (text, color, is_bold) in enumerate(lines, start=1):
        ry = rect.y + offset
        if ry >= limit:
            break
        scr.put(ix, ry, cv.fit(text, iw), color, pal.BG, bold=is_bold)


def _draw_narrow_status(scr: cv.DeckCanvas, rect: _Rect, state: VerifyState) -> None:
    scr.panel(
        rect.x,
        rect.y,
        rect.w,
        rect.h,
        f"c2m status · {state.profile}",
        pal.CYAN,
        border=pal.GUTTER,
        bg=pal.BG,
    )
    ix, iw = rect.x + 2, max(2, rect.w - 4)
    limit = rect.y + rect.h - 1
    kpi_line = (
        f"DOCS {_fmt_int(state.documents)} · "
        f"WORKS {_fmt_int(state.works)} · "
        f"ROWS {_fmt_int(state.rows_total)}"
    )
    ok_n = sum(1 for item in state.stages if item.ok)
    st_line = f"STAGES {ok_n}/{len(state.stages)} ok" if state.stages else f"PROFILE {state.profile}"
    for offset, (text, color, is_bold) in enumerate(
        ((kpi_line, pal.ICE, True), (st_line, pal.LILAC, False)), 1
    ):
        ry = rect.y + offset
        if ry >= limit:
            break
        scr.put(ix, ry, cv.fit(text, iw), color, pal.BG, bold=is_bold)


def _render_narrow(state: VerifyState, width: int, height: int) -> cv.DeckCanvas:
    u = cv.clamp(state.reveal_u)
    scr = cv.DeckCanvas(width, height, fill_bg=pal.BG)
    _draw_top_bar(scr, state, u)
    pw = max(4, width - 2)
    y = 1
    limit = max(2, height - 1)
    proof_h = min(max(_MIN_NARROW_PANEL_H, limit - y), 8)
    if proof_h >= _MIN_NARROW_PANEL_H:
        _draw_narrow_proof(scr, _Rect(1, y, pw, proof_h), state)
        y += proof_h
    if limit - y >= _MIN_NARROW_PANEL_H:
        status_h = min(limit - y, 5)
        _draw_narrow_status(scr, _Rect(1, y, pw, status_h), state)
        y += status_h
    if limit - y >= _MIN_NARROW_PANEL_H:
        _draw_file_tree_panel(scr, _Rect(1, y, pw, limit - y), state, u)
    _draw_bottom_bar(scr, state)
    return scr


def render_verify(
    state: VerifyState,
    *,
    width: int = VERIFY_FULL_W,
    height: int = VERIFY_FULL_H,
) -> cv.DeckCanvas:
    """Render the Act 6 Verify & Audit Console across FULL, COMPACT, and NARROW viewports."""
    w = max(1, width)
    h = max(1, height)
    if w >= _FULL_LAYOUT_MIN_W and h >= _FULL_LAYOUT_MIN_H:
        return _render_full(state, w, h)
    if w >= VERIFY_MIN_W:
        return _render_compact(state, w, h)
    return _render_narrow(state, w, h)


__all__ = [
    "VERIFY_FULL_H",
    "VERIFY_FULL_W",
    "VERIFY_MIN_H",
    "VERIFY_MIN_W",
    "VerifyFileItem",
    "VerifyStageRow",
    "VerifyState",
    "build_verify_state",
    "render_verify",
]
