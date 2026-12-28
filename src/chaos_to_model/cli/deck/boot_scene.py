"""Act 1 Opening Boot screen: Boss Cabinet + unified lower POST & TAPE LOADER bay."""

from __future__ import annotations

import platform
from dataclasses import dataclass

from chaos_to_model.cli.deck import canvas as cv
from chaos_to_model.cli.deck import palette as pal
from chaos_to_model.cli.deck.cassette_model import Rect
from chaos_to_model.cli.opening import scene as opening_scene

_TALL_MIN_H = 43
_CAB_MARGIN = 2
_TAG_WIDTH = 13
_BAR_MIN_W = 14
_BAR_MAX_W = 46
_PROMPT_GLYPH = "\u276f"
_SHADE_TAIL = ("▓", "▒", "░")
_TAPE_BAR_STOPS: tuple[int, ...] = (pal.BLUE, pal.LILAC, pal.CYAN)
_TAPE_SUBCELL = "▏▎▍▌▋▊▉"
_TAPE_SUBCELL_MIN = 0.06
_SIG_COLORS = (pal.NEON, pal.CORAL, pal.ORANGE)
_BAY_FOOTER_TEXT = "AUTO RESUME · SANDBOX · SIGNED · LINEAGE"
_BAY_SIDE_LABEL = "SIDE A 13 · SIDE B 4"
_BAY_READY_LABEL = "READY FOR DECK"

_ONLINE_AT = 0.04
_LIFT_START = 0.30
_LIFT_END = 0.42
_BAY_OPEN_START = 0.33
_BAY_OPEN_END = 0.47
_POST_REVEAL_START = 0.49
_POST_REVEAL_SPAN = 0.32
_TAPE_START = 0.72
_TAPE_END = 0.94
_TAPE_NOTE_AT = 0.76
_SETTLED_AT = 0.96
_BEZEL_SWAP_AT = 0.25
_BEZEL_MIN_INNER = 44
_BEZEL_MIN_SPAN = 24
_SHELL_MIN_INNER = 2
_FOOTER_TRIM_MIN_W = 64
_SIG_START = 0.25
_SIG_MIN_X = 2
_BAY_CHROME_ROWS = 6


@dataclass(frozen=True, slots=True)
class BootCheck:
    """One Power-On Self-Test (`POST`) diagnostic row inside the lower cabinet bay."""

    tag: str
    detail: str
    accent: int
    status: str = "config"


@dataclass(frozen=True, slots=True)
class BootRuntimeInfo:
    """Instantaneous runtime and workspace metadata used to populate Act 1 POST checks."""

    sandbox: bool = True
    read_model: str = "docling"
    gen_model: str = ""
    judge_model: str = ""
    workspace_label: str = ""
    profile: str = ""
    signer_fp: str = ""


@dataclass(frozen=True, slots=True)
class BootScreenState:
    """Complete Act 1 opening boot state for Boss Cabinet + lower POST + TAPE LOADER bay."""

    command: str
    checks: tuple[BootCheck, ...]
    tape_note: str
    subtitle: str = "folder in, dataset out  ·  every row keeps its way back"
    right_label: str = "workspace config"
    track_label: str = "17 tracks"
    signature: str = "a west of the sun signal"


def default_boot_checks(info: BootRuntimeInfo | None = None) -> tuple[BootCheck, ...]:
    """Build real, instantaneous runtime POST diagnostics for Act 1 boot."""
    cfg = info or BootRuntimeInfo()
    sys_name = platform.system() or "OS"
    release = platform.release() or ""
    machine = platform.machine() or ""
    host_detail = " ".join(part for part in (sys_name, release, f"· {machine}" if machine else "") if part)

    is_apple_arm = sys_name == "Darwin" and machine.lower() in ("arm64", "aarch64")
    accel_tag = "MPS" if is_apple_arm else "COMPUTE"
    accel_detail = (
        "Docling models run on the Apple GPU when available"
        if is_apple_arm
        else f"local {machine or 'cpu'} execution · deterministic workers"
    )

    if sys_name != "Darwin":
        sandbox_detail = "unconfined workers (Seatbelt sandbox is macOS-only)"
    elif cfg.sandbox:
        sandbox_detail = "workers read with local GPU; network, home, writes denied"
    else:
        sandbox_detail = "sandbox disabled by workspace configuration"
    ws_note = f"{cfg.workspace_label} · " if cfg.workspace_label else ""
    storage_detail = f"{ws_note}Lance tables + DuckDB SQL + SHA-256 object store"
    readers_detail = f"{cfg.read_model or 'docling'} · paddleocr-vl / glm-ocr on escalate"

    prof_note = f" · profile {cfg.profile}" if cfg.profile else ""
    gen_detail = (
        f"{cfg.gen_model} · serve on call{prof_note}"
        if cfg.gen_model
        else f"synthesis ready on call{prof_note}"
    )
    judge_detail = (
        f"{cfg.judge_model} · cross-family 3-vote grounding"
        if cfg.judge_model
        else "cross-family grounding judge · 3 votes per pair"
    )
    signer_detail = (
        f"ECDSA P-256 key {cfg.signer_fp[:16]}… · deterministic manifest + model.sig"
        if cfg.signer_fp
        else "ECDSA P-256 detached signature · deterministic manifest + model.sig"
    )

    return (
        BootCheck(tag=sys_name.upper()[:11], detail=host_detail, accent=pal.LILAC, status="local"),
        BootCheck(tag=accel_tag, detail=accel_detail, accent=pal.BLUE, status="config"),
        BootCheck(
            tag="SANDBOX",
            detail=sandbox_detail,
            accent=pal.GOLD,
            status="enabled" if cfg.sandbox else "disabled",
        ),
        BootCheck(tag="TABLES", detail=storage_detail, accent=pal.BLUE, status="config"),
        BootCheck(tag="READERS", detail=readers_detail, accent=pal.CYAN, status="on demand"),
        BootCheck(tag="GENERATOR", detail=gen_detail, accent=pal.BLUE, status="on demand"),
        BootCheck(
            tag="JUDGE",
            detail=judge_detail,
            accent=pal.LILAC,
            status="off" if cfg.judge_model == "off" else "on demand",
        ),
        BootCheck(
            tag="SIGNER",
            detail=signer_detail,
            accent=pal.TEAL,
            status="key ready" if cfg.signer_fp else "on demand",
        ),
    )


def banner_origin(width: int, height: int, banner_w: int, banner_h: int) -> tuple[int, int]:
    """Compute settled top-left `(bx, by)` placing Boss Cabinet above the lower POST cabinet."""
    bx = max(0, (width - banner_w) // 2)
    by = 4 if height >= _TALL_MIN_H else 1
    by = min(by, max(0, height - banner_h))
    return bx, by


def _animated_banner_origin(
    width: int,
    height: int,
    banner_w: int,
    banner_h: int,
    progress: float,
) -> tuple[int, int]:
    bx, by_top = banner_origin(width, height, banner_w, banner_h)
    by_center = max(by_top, (height - banner_h) // 2)
    lift_k = cv.smooth(cv.clamp((progress - _LIFT_START) / (_LIFT_END - _LIFT_START)))
    by = round(by_center + (by_top - by_center) * lift_k)
    return bx, by


def _draw_top_command(scr: cv.DeckCanvas, command: str, *, tall: bool, progress: float) -> None:
    cmd = cv.fit(command, max(12, scr.width - 36))
    if tall:
        scr.put(2, 1, _PROMPT_GLYPH, pal.LILAC, pal.BG, bold=True)
        scr.put(4, 1, cmd, pal.ICE, pal.BG)
        if progress >= _ONLINE_AT:
            scr.pill(2, 2, "C2M // SIGNAL DECK ONLINE", pal.CYAN, pal.DEEP, bold=True)
        return
    scr.put(2, 0, _PROMPT_GLYPH, pal.LILAC, pal.BG, bold=True)
    scr.put(4, 0, cmd, pal.ICE, pal.BG)
    if progress >= _ONLINE_AT:
        badge = " C2M // SIGNAL DECK ONLINE "
        bx = max(6 + len(cmd), scr.width - len(badge) - 2)
        if bx + len(badge) <= scr.width:
            scr.put(bx, 0, badge, pal.DEEP, pal.CYAN, bold=True)


def _update_cabinet_bezel(
    scr: cv.DeckCanvas,
    banner_rect: Rect,
    state: BootScreenState,
    *,
    bay_k: float,
    progress: float,
) -> None:
    if bay_k < _BEZEL_SWAP_AT:
        return
    bx, by, bw, bh = banner_rect
    inner_w = bw - 2 * _CAB_MARGIN
    if inner_w < _BEZEL_MIN_INNER:
        return
    foot_y = by + bh - 2
    if foot_y < 0 or foot_y >= scr.height:
        return
    left_x = bx + _CAB_MARGIN + 22
    right_x = bx + bw - _CAB_MARGIN - 22
    span_w = right_x - left_x
    if span_w < _BEZEL_MIN_SPAN:
        return
    scr.fill(left_x, foot_y, span_w, 1, " ", pal.ICE, pal.BG)
    if progress >= _SETTLED_AT:
        label = f"▸ READY · {state.track_label.upper()}"
        accent = pal.TEAL
    else:
        label = f"▸ LOADING C-17 · {state.track_label.upper()}"
        accent = pal.ORANGE
    mid_x = left_x + (span_w - len(label)) // 2
    scr.put(mid_x, foot_y, label[:1], accent, pal.BG, bold=True)
    scr.put(mid_x + 1, foot_y, label[1:], pal.ICE, pal.BG, bold=True)


@dataclass(frozen=True, slots=True)
class _BayBox:
    x0: int
    right_x: int
    floor_y: int


def _draw_cabinet_shell(
    scr: cv.DeckCanvas,
    *,
    col_l: int,
    col_r: int,
    div_y: int,
    vis_rows: int,
) -> None:
    inner_span = max(0, col_r - col_l - 1)
    if inner_span < _SHELL_MIN_INNER or vis_rows < 1:
        return
    floor_y = min(scr.height - 1, div_y + vis_rows)
    if div_y >= scr.height:
        return
    scr.put(col_l, div_y, "┠", pal.BLUE, pal.BG)
    scr.hline(col_l + 1, div_y, inner_span, "─", pal.BLUE, pal.BG)
    scr.put(col_r, div_y, "┨", pal.BLUE, pal.BG)
    for ry in range(div_y + 1, floor_y):
        scr.put(col_l, ry, "┃", pal.BLUE, pal.BG)
        scr.fill(col_l + 1, ry, inner_span, 1, " ", pal.ICE, pal.BG)
        scr.put(col_r, ry, "┃", pal.BLUE, pal.BG)
    if floor_y > div_y:
        scr.put(col_l, floor_y, "┗", pal.BLUE, pal.BG)
        scr.hline(col_l + 1, floor_y, inner_span, "━", pal.BLUE, pal.BG)
        scr.put(col_r, floor_y, "┛", pal.BLUE, pal.BG)


def _count_done_checks(n_checks: int, progress: float) -> int:
    if n_checks <= 0:
        return 0
    if progress >= _SETTLED_AT:
        return n_checks
    step = _POST_REVEAL_SPAN / n_checks
    done = 0
    for idx in range(n_checks):
        t0 = _POST_REVEAL_START + idx * step
        if progress >= t0 + max(0.03, step * 0.85):
            done += 1
    return done


def _draw_post_header(
    scr: cv.DeckCanvas,
    state: BootScreenState,
    bay: _BayBox,
    *,
    row_y: int,
    progress: float,
) -> None:
    x0, right_x = bay.x0, bay.right_x
    n_checks = len(state.checks)
    done = _count_done_checks(n_checks, progress)
    all_done = done >= n_checks > 0
    scr.put(x0, row_y, " POST ", pal.ICE, pal.BLUE0, bold=True)
    for idx, ch in enumerate(_SHADE_TAIL):
        scr.put(x0 + 6 + idx, row_y, ch, pal.BLUE0, pal.BG)

    status_txt = f"{done}/{n_checks} LOADED" if all_done else f"{done}/{n_checks}"
    status_col = pal.CYAN if all_done else pal.DIM
    prefix_txt = f" {state.right_label} · "
    status_x = right_x - len(status_txt)
    prefix_x = status_x - len(prefix_txt)
    rule_x = x0 + 10
    if prefix_x > rule_x + 1:
        scr.hline(rule_x, row_y, prefix_x - rule_x - 1, "─", pal.GUTTER, pal.BG)
        scr.put(prefix_x, row_y, prefix_txt, pal.DIM, pal.BG)
    scr.put(status_x, row_y, status_txt, status_col, pal.BG, bold=all_done)


def _draw_post_checks(
    scr: cv.DeckCanvas,
    checks: tuple[BootCheck, ...],
    bay: _BayBox,
    *,
    y_first: int,
    progress: float,
) -> None:
    x0, right_x, floor_y = bay.x0, bay.right_x, bay.floor_y
    n_checks = max(1, len(checks))
    step = _POST_REVEAL_SPAN / n_checks
    detail_x = x0 + _TAG_WIDTH + 5
    for idx, item in enumerate(checks):
        row_y = y_first + idx
        if row_y >= floor_y:
            break
        t0 = _POST_REVEAL_START + idx * step
        if progress < t0:
            continue
        tag_str = f" {item.tag.upper():<{_TAG_WIDTH}} "
        scr.put(x0, row_y, tag_str, pal.DEEP, item.accent, bold=True)
        scr.put(x0 + _TAG_WIDTH + 3, row_y, "▸", pal.LILAC, pal.BG, bold=True)
        status_str = item.status
        max_detail = max(4, right_x - detail_x - len(status_str) - 3)
        full_detail = cv.fit(item.detail, max_detail)
        row_u = 1.0 if progress >= _SETTLED_AT else cv.clamp((progress - t0) / max(0.03, step * 0.85))
        n_chars = len(full_detail) if row_u >= 1.0 else round(len(full_detail) * row_u)
        typed_detail = full_detail[:n_chars]
        scr.put(detail_x, row_y, typed_detail, pal.ICE, pal.BG)
        if n_chars < len(full_detail):
            scr.put(detail_x + len(typed_detail), row_y, "█", pal.NEON, pal.BG)
        else:
            status_col = pal.DIM if status_str in ("on demand", "off", "disabled") else pal.CYAN
            scr.rput(right_x, row_y, status_str, status_col, pal.BG, bold=status_col == pal.CYAN)


def _draw_loading_tape(
    scr: cv.DeckCanvas,
    state: BootScreenState,
    bay: _BayBox,
    *,
    y_div: int,
    progress: float,
) -> None:
    x0, right_x, floor_y = bay.x0, bay.right_x, bay.floor_y
    inner_w = right_x - x0
    if y_div < floor_y:
        hdr = "◇ TAPE LOADER ◇"
        scr.put(x0 + max(0, (inner_w - len(hdr)) // 2), y_div, hdr, pal.DIM, pal.BG)

    tape_y = y_div + 1
    if tape_y >= floor_y:
        return

    loading = progress >= _TAPE_START
    tape_k = (
        1.0
        if progress >= _SETTLED_AT
        else cv.smooth(cv.clamp((progress - _TAPE_START) / (_TAPE_END - _TAPE_START)))
        if loading
        else 0.0
    )
    pill_bg = pal.LILAC if loading else pal.STORM
    pill_fg = pal.DEEP if loading else pal.DIM
    pill_txt = " LOADING TAPE " if loading else " TAPE LOADER  "
    scr.put(x0, tape_y, pill_txt, pill_fg, pill_bg, bold=loading)

    pct_label = f"{tape_k * 100.0:5.1f}% · {state.track_label}"
    bar_x = x0 + len(pill_txt) + 2
    bar_room = right_x - bar_x - len(pct_label) - 4
    bar_w = max(_BAR_MIN_W, min(_BAR_MAX_W, bar_room))
    if bar_x + bar_w + 2 < right_x - len(pct_label):
        exact_fill = tape_k * bar_w
        full_cols = int(exact_fill)
        frac = exact_fill - full_cols
        bracket_col = pal.BLUE if loading else pal.GUTTER
        scr.put(bar_x, tape_y, "[", bracket_col, pal.BG, bold=loading)
        dim_col = pal.mix(pal.BLUE, pal.BG, 0.55) if loading else pal.GUTTER
        for i in range(bar_w):
            u = i / max(1, bar_w - 1)
            col = pal.ramp(_TAPE_BAR_STOPS, u)
            if i < full_cols:
                scr.put(bar_x + 1 + i, tape_y, "█", col, pal.BG)
            elif i == full_cols and frac > _TAPE_SUBCELL_MIN:
                sub = _TAPE_SUBCELL[min(len(_TAPE_SUBCELL) - 1, int(frac * len(_TAPE_SUBCELL)))]
                scr.put(bar_x + 1 + i, tape_y, sub, col, pal.BG)
            else:
                scr.put(bar_x + 1 + i, tape_y, "░", dim_col, pal.BG)
        scr.put(bar_x + 1 + bar_w, tape_y, "]", bracket_col, pal.BG, bold=loading)

    pct_col = pal.CYAN if tape_k >= _SETTLED_AT else pal.BLUE if loading else pal.SLATE
    scr.rput(right_x, tape_y, pct_label, pct_col, pal.BG, bold=loading)

    note_y = tape_y + 1
    if note_y < floor_y:
        right_tag = _BAY_READY_LABEL if progress >= _SETTLED_AT else _BAY_SIDE_LABEL
        right_col = pal.TEAL if progress >= _SETTLED_AT else pal.DIM if loading else pal.GUTTER
        scr.rput(right_x, note_y, right_tag, right_col, pal.BG, bold=progress >= _SETTLED_AT)
        if state.tape_note and progress >= _TAPE_NOTE_AT:
            avail = max(8, right_x - len(right_tag) - bar_x - 3)
            scr.put(bar_x, note_y, "▸", pal.ORANGE if progress < _SETTLED_AT else pal.TEAL, pal.BG, bold=True)
            scr.put(bar_x + 2, note_y, cv.fit(state.tape_note, avail), pal.CYAN, pal.BG)


def _draw_bay_footer(scr: cv.DeckCanvas, bay: _BayBox, *, row_y: int) -> None:
    if row_y >= bay.floor_y:
        return
    x0, right_x = bay.x0, bay.right_x
    inner_w = right_x - x0
    mid_x = x0 + max(0, (inner_w - len(_BAY_FOOTER_TEXT)) // 2)
    scr.put(mid_x, row_y, cv.fit(_BAY_FOOTER_TEXT, inner_w), pal.SLATE, pal.BG)
    if inner_w >= _FOOTER_TRIM_MIN_W:
        scr.put(x0 + 1, row_y, "░░░░  ◇", pal.GUTTER, pal.BG)
        scr.rput(right_x - 1, row_y, "◇  ░░░░", pal.GUTTER, pal.BG)


def _draw_lower_cabinet(
    scr: cv.DeckCanvas,
    state: BootScreenState,
    banner_rect: Rect,
    *,
    progress: float,
) -> float:
    bay_k = cv.smooth(cv.clamp((progress - _BAY_OPEN_START) / (_BAY_OPEN_END - _BAY_OPEN_START)))
    if bay_k <= 0.0:
        return 0.0
    bx, by, bw, bh = banner_rect
    col_l = bx + _CAB_MARGIN
    col_r = bx + bw - _CAB_MARGIN - 1
    div_y = by + bh - 1
    max_bay_rows = max(0, scr.height - div_y - 2)
    if max_bay_rows < _BAY_CHROME_ROWS:
        return 0.0

    shown_checks = state.checks[: max(0, max_bay_rows - _BAY_CHROME_ROWS)]
    shown_state = BootScreenState(
        command=state.command,
        checks=shown_checks,
        tape_note=state.tape_note,
        subtitle=state.subtitle,
        right_label=state.right_label,
        track_label=state.track_label,
        signature=state.signature,
    )
    total_bay_rows = len(shown_checks) + _BAY_CHROME_ROWS
    vis_rows = max(1, round(bay_k * total_bay_rows))
    floor_y = min(scr.height - 1, div_y + vis_rows)

    _draw_cabinet_shell(scr, col_l=col_l, col_r=col_r, div_y=div_y, vis_rows=vis_rows)

    bay = _BayBox(x0=col_l + 2, right_x=col_r - 2, floor_y=floor_y)
    if div_y + 1 < floor_y:
        _draw_post_header(scr, shown_state, bay, row_y=div_y + 1, progress=progress)
    _draw_post_checks(scr, shown_checks, bay, y_first=div_y + 2, progress=progress)
    y_loader = div_y + 2 + len(shown_checks)
    _draw_loading_tape(scr, shown_state, bay, y_div=y_loader, progress=progress)
    _draw_bay_footer(scr, bay, row_y=y_loader + 3)
    return bay_k


def _draw_signature(scr: cv.DeckCanvas, signature: str, *, progress: float) -> None:
    if not signature or scr.height < _TALL_MIN_H or progress < _SIG_START:
        return
    sig_y = scr.height - 2
    sig_k = cv.clamp((progress - _SIG_START) / _SIG_START)
    scr.rput(scr.width - 2, sig_y, signature, pal.mix(pal.BG, pal.DIM, sig_k), pal.BG)
    bar_x = scr.width - 2 - len(signature) - 5
    if bar_x > _SIG_MIN_X:
        for idx, col in enumerate(_SIG_COLORS):
            scr.put(bar_x + idx, sig_y, "▬", pal.mix(pal.BG, col, sig_k), pal.BG)


def render_opening_boot(
    picture: opening_scene.Frame,
    state: BootScreenState,
    *,
    width: int,
    height: int,
    progress: float = 1.0,
) -> tuple[cv.DeckCanvas, Rect]:
    """Render Act 1 Boss Cabinet + unified lower POST & TAPE LOADER cabinet bay."""
    scr = cv.DeckCanvas(width, height, fill_bg=pal.BG)
    p = cv.clamp(progress)
    tall = height >= _TALL_MIN_H
    _draw_top_command(scr, state.command, tall=tall, progress=p)

    bx, by = _animated_banner_origin(width, height, picture.width, picture.height, p)
    cv.paint_opening_frame(scr, picture, x=bx, y=by)
    banner_rect: Rect = (bx, by, picture.width, picture.height)

    bay_k = _draw_lower_cabinet(scr, state, banner_rect, progress=p)
    _update_cabinet_bezel(scr, banner_rect, state, bay_k=bay_k, progress=p)
    _draw_signature(scr, state.signature, progress=p)
    return scr, banner_rect
