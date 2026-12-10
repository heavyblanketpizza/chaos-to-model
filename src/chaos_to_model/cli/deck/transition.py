from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from chaos_to_model.cli.deck import canvas as cv
from chaos_to_model.cli.deck import palette as pal
from chaos_to_model.cli.deck._layout import (
    FULL_MIN_W,
    HOP_COUNT,
    STAGE_COUNT,
    DeckLayout,
    Rect,
    build_layout,
)

TRANSITION_NAME = "Ledger Tile Cascade"
CASCADE_DURATION = 1.85
OPEN_CASCADE_DURATION = 1.40
BROWSE_CASCADE_DURATION = 0.72

type _Edge = Literal["top", "bottom", "left", "right"]
type _TraceMode = Literal["split_h", "opposite"]
type _RevealMode = Literal["calm_fade", "rows"]

_REF_W = 160.0
_REF_H = 45.0

_ALPHA_EPS = 0.008
_ALPHA_OPAQUE = 0.995
_TRACE_EPS = 0.004
_TRACE_SPARK_CUT = 0.97
_TRACE_TAIL_FRAC = 0.18
_TRACE_TIP_CELLS = 3
_MIN_BOX_DIM = 3
_GLINT_MIN = 0.12
_BRIDGE_BOLD_MIN = 0.70
_FULL_RAIL_MIN_W = 68
_COMPACT_RAIL_MIN_W = 51

_VOID_T0 = 0.20
_VOID_LEN = 1.12
_VOID_ALPHA = 0.34
_TICK_STEP_C = 10
_TICK_STEP_R = 5

_CHROME_T0 = 0.02
_CHROME_LEN = 1.14
_CHROME_OLD_END = 0.38
_CHROME_NEW_START = 0.50
_CHROME_NEW_LEN = 0.48

_CROWN_BG_T0 = 0.98
_CROWN_BG_LEN = 0.40
_CROWN_RAIL_T0 = 0.58
_CROWN_RAIL_LEN = 0.34
_CROWN_RAIL_FADE_T0 = 1.04
_CROWN_RAIL_FADE_LEN = 0.34
_CROWN_ORGANS_T0 = 0.20
_CROWN_ORGANS_LEN = 0.58
_REELS_T0 = 0.14
_REELS_LEN = 0.68
_REEL_SPIN_HZ = 6.5

_BRIDGE_T0 = 0.36
_BRIDGE_LEN = 0.92
_BRIDGE_GROW_LEN = 0.34
_BRIDGE_CORE_WHITE = 0.32
_BRIDGE_POWER = 0.92

_STAGE_LAST = float(STAGE_COUNT - 1)
_J_SIDE_A = 13
_J_SIDE_B = 4
_J_TRACK_A0 = 21.5
_J_TRACK_B0 = 36.5
_TILE_T0 = 0.14
_TILE_STAGGER = 0.30
_TILE_DUR = 1.02
_TILE_ARRIVE_FRAC = 0.72
_TILE_WAKE_END = 0.76
_TILE_WAKE_SPAN = 0.18
_TILE_FADE_IN = 0.14
_TILE_FADE_OUT_START = 0.90
_TILE_FADE_OUT_LEN = 0.10
_TILE_DIAMOND_IDS = (0, 8, 16)
_TILE_DIAMOND_LO = 0.10
_TILE_DIAMOND_HI = 0.74
_TILE_SOLID_ALPHA = 0.58
_TILE_MID_ALPHA = 0.28

_HOP_LAST = float(HOP_COUNT - 1)
_HOP_T0 = 0.16
_HOP_STAGGER = 0.15
_HOP_SUB_DELAY = 0.09
_HOP_DUR = 0.86
_HOP_WAKE_SPAN = 0.24
_HOP_FADE_IN = 0.14
_HOP_FADE_OUT_START = 0.80
_HOP_FADE_OUT_LEN = 0.20
_HOP_DIAMOND_LO = 0.10
_HOP_DIAMOND_HI = 0.90
_HOP_SRC_ROWS: tuple[tuple[float, float], ...] = (
    (32.1, 33.1),
    (34.3, 35.3),
    (36.5, 37.5),
    (38.7, 39.7),
    (40.9, 41.9),
)

_CONDUIT_T0 = 1.24
_CONDUIT_LEN = 0.54
_CONDUIT_FADE_T0 = 0.74
_CONDUIT_FADE_LEN = 0.26
_CONDUIT_LEAD_GAIN = 1.25
_CONDUIT_MIN_ALPHA = 0.02

_RETRACT_DIM = 0.55
_HAIRLINE_MIN = 0.04
_HALO_MIX = 0.24
_WAKE_BG_MIX = 0.12
_WAKE_STEPS = (1.0, 0.66, 0.33, 0.0)


@dataclass(frozen=True, slots=True)
class _TraceStyle:
    accent: int
    mode: _TraceMode
    alpha: float = 1.0
    flip_start: bool = False
    spark: bool = True


@dataclass(frozen=True, slots=True)
class _TileDraw:
    pos: tuple[float, float]
    width: int
    colour: int
    alpha: float


@dataclass(frozen=True, slots=True)
class _VoidGlyph:
    ch: str
    fg: int
    bg: int = pal.KEEP
    bold: bool = False
    overwrite_text: bool = False


@dataclass(frozen=True, slots=True)
class _BaySpec:
    rect: Rect
    start: float
    length: float
    trace_end: float
    fill_start: float
    accent: int
    mode: _TraceMode
    flip_start: bool = False
    reveal: _RevealMode = "calm_fade"


@dataclass(frozen=True, slots=True)
class _RetractSpec:
    rect: Rect
    start: float
    length: float
    edge: _Edge
    hairline: int
    accent: int


def _choreography_for(layout: DeckLayout) -> tuple[tuple[_RetractSpec, ...], tuple[_BaySpec, ...]]:
    if layout.mode == "full":
        return _full_choreography(layout)
    if layout.mode == "compact":
        return _compact_choreography(layout)
    return _narrow_choreography(layout)


def _full_choreography(layout: DeckLayout) -> tuple[tuple[_RetractSpec, ...], tuple[_BaySpec, ...]]:
    retracts: list[_RetractSpec] = []
    if layout.crown is not None:
        retracts.append(_RetractSpec(layout.crown, 0.00, 0.34, "top", pal.CYAN, pal.BLUE))
    retracts.extend(
        (
            _RetractSpec(layout.qa_panel, 0.02, 0.36, "left", pal.BLUE, pal.CYAN),
            _RetractSpec(layout.proof_panel, 0.04, 0.40, "left", pal.MAGENTA, pal.CORAL),
            _RetractSpec(layout.checks_panel, 0.04, 0.42, "left", pal.GOLD, pal.CORAL),
        )
    )
    if layout.judge_panel is not None:
        retracts.append(_RetractSpec(layout.judge_panel, 0.03, 0.38, "bottom", pal.LILAC, pal.BLUE))
    retracts.append(_RetractSpec(layout.lineage_panel, 0.05, 0.44, "left", pal.GOLD, pal.CYAN))
    if layout.page_panel is not None:
        retracts.append(_RetractSpec(layout.page_panel, 0.03, 0.44, "right", pal.LILAC, pal.CYAN))

    bays: list[_BaySpec] = []
    if layout.page_panel is not None:
        bays.append(_BaySpec(layout.page_panel, 0.62, 0.84, 0.50, 0.34, pal.CYAN, "split_h"))
    bays.extend(
        (
            _BaySpec(layout.qa_panel, 0.86, 0.72, 0.54, 0.38, pal.BLUE, "opposite"),
            _BaySpec(layout.proof_panel, 0.94, 0.72, 0.54, 0.40, pal.MAGENTA, "opposite"),
            _BaySpec(layout.checks_panel, 1.06, 0.68, 0.54, 0.38, pal.TEAL, "opposite"),
        )
    )
    if layout.judge_panel is not None:
        bays.append(
            _BaySpec(layout.judge_panel, 1.10, 0.68, 0.54, 0.38, pal.LILAC, "opposite", flip_start=True)
        )
    bays.append(_BaySpec(layout.lineage_panel, 0.96, 0.84, 0.50, 0.42, pal.CYAN, "split_h", reveal="rows"))
    return tuple(retracts), tuple(bays)


def _compact_choreography(layout: DeckLayout) -> tuple[tuple[_RetractSpec, ...], tuple[_BaySpec, ...]]:
    qx, qy, left_w, qa_h = layout.qa_panel
    _, _, _, prf_h = layout.proof_panel
    _, cj_y, _, cj_h = layout.checks_panel
    _, _, _, lin_h = layout.lineage_panel
    retracts: list[_RetractSpec] = []
    if layout.crown is not None:
        retracts.append(_RetractSpec(layout.crown, 0.00, 0.34, "top", pal.CYAN, pal.BLUE))
    retracts.extend(
        (
            _RetractSpec((qx, qy, left_w, qa_h + prf_h), 0.04, 0.42, "left", pal.GOLD, pal.CORAL),
            _RetractSpec((qx, cj_y, left_w, cj_h + lin_h), 0.05, 0.44, "left", pal.GOLD, pal.LILAC),
        )
    )
    if layout.page_panel is not None:
        retracts.append(_RetractSpec(layout.page_panel, 0.03, 0.42, "right", pal.LILAC, pal.CYAN))

    bays: list[_BaySpec] = []
    if layout.page_panel is not None:
        bays.append(_BaySpec(layout.page_panel, 0.70, 0.88, 0.54, 0.42, pal.CYAN, "split_h"))
    bays.extend(
        (
            _BaySpec(layout.qa_panel, 0.88, 0.72, 0.54, 0.38, pal.BLUE, "opposite"),
            _BaySpec(layout.proof_panel, 0.96, 0.72, 0.54, 0.40, pal.MAGENTA, "opposite"),
            _BaySpec(layout.checks_panel, 1.08, 0.68, 0.54, 0.38, pal.TEAL, "opposite"),
        )
    )
    if layout.judge_panel is not None:
        bays.append(
            _BaySpec(layout.judge_panel, 1.12, 0.68, 0.54, 0.38, pal.LILAC, "opposite", flip_start=True)
        )
    bays.append(_BaySpec(layout.lineage_panel, 0.96, 0.84, 0.50, 0.42, pal.CYAN, "split_h", reveal="rows"))
    return tuple(retracts), tuple(bays)


def _narrow_choreography(layout: DeckLayout) -> tuple[tuple[_RetractSpec, ...], tuple[_BaySpec, ...]]:
    qx, qy, inner_w, qa_h = layout.qa_panel
    _, _, _, prf_h = layout.proof_panel
    _, cj_y, _, _ = layout.checks_panel
    narrow_retracts = (
        _RetractSpec((0, 1, layout.width, 1), 0.00, 0.30, "top", pal.CYAN, pal.BLUE),
        _RetractSpec((qx, qy, inner_w, qa_h + prf_h), 0.03, 0.40, "left", pal.GOLD, pal.CORAL),
        _RetractSpec(
            (qx, cj_y, inner_w, max(1, layout.height - cj_y - 1)), 0.05, 0.44, "right", pal.LILAC, pal.CYAN
        ),
    )
    narrow_bays = (
        _BaySpec(layout.qa_panel, 0.78, 0.74, 0.54, 0.38, pal.BLUE, "opposite"),
        _BaySpec(layout.proof_panel, 0.90, 0.72, 0.54, 0.40, pal.MAGENTA, "opposite"),
        _BaySpec(layout.checks_panel, 1.02, 0.68, 0.54, 0.38, pal.TEAL, "opposite"),
        _BaySpec(layout.lineage_panel, 0.96, 0.84, 0.50, 0.42, pal.CYAN, "split_h", reveal="rows"),
    )
    return narrow_retracts, narrow_bays


def _clone_canvas(source: cv.DeckCanvas) -> cv.DeckCanvas:
    out = cv.DeckCanvas(source.width, source.height, fill_bg=pal.BG)
    out.ch[:] = source.ch
    out.fg[:] = source.fg
    out.bg[:] = source.bg
    out.bold[:] = source.bold
    out.wide_lead[:] = source.wide_lead
    out.wide_trail[:] = source.wide_trail
    out.slots[:] = source.slots
    return out


def _repair_wide_row(canvas: cv.DeckCanvas, row: int) -> None:
    if row < 0 or row >= canvas.height:
        return
    width = canvas.width
    base = row * width
    for col in range(width):
        idx = base + col
        if canvas.wide_lead[idx] and (col + 1 >= width or not canvas.wide_trail[idx + 1]):
            canvas.ch[idx] = " "
            canvas.wide_lead[idx] = False
        elif canvas.wide_trail[idx] and (col == 0 or not canvas.wide_lead[idx - 1]):
            canvas.ch[idx] = " "
            canvas.wide_trail[idx] = False


def _copy_rect_fade(
    out: cv.DeckCanvas,
    src: cv.DeckCanvas,
    rect: Rect,
    alpha: float,
    *,
    dim_to: int = pal.BG,
) -> None:
    a = cv.clamp(alpha)
    if a <= _ALPHA_EPS:
        return
    rx, ry, rw, rh = rect
    x0, y0, x1, y1 = max(0, rx), max(0, ry), min(out.width, rx + rw), min(out.height, ry + rh)
    if x1 <= x0 or y1 <= y0:
        return

    opaque = a >= _ALPHA_OPAQUE
    width = out.width
    for row in range(y0, y1):
        base = row * width
        for col in range(x0, x1):
            idx = base + col
            out.ch[idx] = src.ch[idx]
            out.fg[idx] = src.fg[idx] if opaque else pal.mix(dim_to, src.fg[idx], a)
            out.bg[idx] = src.bg[idx] if opaque else pal.mix(dim_to, src.bg[idx], a)
            out.bold[idx] = src.bold[idx] if opaque else (src.bold[idx] and a > _TILE_SOLID_ALPHA)
            out.wide_lead[idx] = src.wide_lead[idx]
            out.wide_trail[idx] = src.wide_trail[idx]
        _repair_wide_row(out, row)


def _mirror_x(col: float, width: int, *, ltr: bool) -> float:
    return col if ltr else (width - 1.0) - col


def _mirror_edge(edge: _Edge, *, ltr: bool) -> _Edge:
    if ltr:
        return edge
    if edge == "left":
        return "right"
    if edge == "right":
        return "left"
    return edge


def _retract_clip_and_seams(
    rect: Rect,
    edge: _Edge,
    rem: float,
) -> tuple[Rect, tuple[tuple[bool, int, int, int], ...]]:
    rx, ry, rw, rh = rect
    if edge == "top":
        vis_h = max(0, round(rh * rem))
        return (rx, ry, rw, vis_h), ((True, rx, ry + vis_h, rw),)
    if edge == "bottom":
        vis_h = max(0, round(rh * rem))
        top_y = ry + rh - vis_h
        return (rx, top_y, rw, vis_h), ((True, rx, top_y - 1, rw),)
    if edge == "left":
        vis_w = max(0, round(rw * rem))
        return (rx, ry, vis_w, rh), ((False, rx + vis_w, ry, rh),)
    vis_w = max(0, round(rw * rem))
    left_x = rx + rw - vis_w
    return (left_x, ry, vis_w, rh), ((False, left_x - 1, ry, rh),)


def _retract_quiet(
    out: cv.DeckCanvas,
    src: cv.DeckCanvas,
    spec: _RetractSpec,
    tau: float,
    *,
    ltr: bool,
) -> None:
    k = cv.smooth(cv.span(tau, spec.start, spec.length))
    if k <= _ALPHA_EPS:
        _copy_rect_fade(out, src, spec.rect, 1.0)
        return
    if k >= _ALPHA_OPAQUE:
        return

    alpha = max(0.0, 1.0 - (k**1.8) * 0.85) * (1.0 - (1.0 - _RETRACT_DIM) * k * k)
    power = math.sin(math.pi * k) ** 0.75
    edge = _mirror_edge(spec.edge, ltr=ltr)
    clip, seams = _retract_clip_and_seams(spec.rect, edge, 1.0 - k)
    _copy_rect_fade(out, src, clip, alpha)
    if power <= _HAIRLINE_MIN:
        return
    hair_fg = pal.mix(pal.BG, pal.mix(spec.hairline, spec.accent, 0.35), power)
    for is_horiz, sx, sy, length in seams:
        if is_horiz and 0 <= sy < out.height:
            out.hline(sx, sy, length, "─", hair_fg, pal.KEEP)
        elif not is_horiz and 0 <= sx < out.width:
            out.vline(sx, sy, length, "│", hair_fg, pal.KEEP)


def _perimeter_cells(rect: Rect) -> list[tuple[int, int, str]]:
    rx, ry, rw, rh = rect
    x1, y1 = rx + rw - 1, ry + rh - 1
    cells: list[tuple[int, int, str]] = [(rx, ry, "╭")]
    cells.extend((cx, ry, "─") for cx in range(rx + 1, x1))
    cells.append((x1, ry, "╮"))
    cells.extend((x1, cy, "│") for cy in range(ry + 1, y1))
    cells.append((x1, y1, "╯"))
    cells.extend((cx, y1, "─") for cx in range(x1 - 1, rx, -1))
    cells.append((rx, y1, "╰"))
    cells.extend((rx, cy, "│") for cy in range(y1 - 1, ry, -1))
    return cells


def _draw_trace_stroke(
    out: cv.DeckCanvas,
    stroke: list[tuple[int, int, str]],
    frac: float,
    style: _TraceStyle,
) -> None:
    count = round(len(stroke) * cv.clamp(frac))
    if count <= 0 or style.alpha <= _ALPHA_EPS:
        return
    tail_n = max(4, round(len(stroke) * _TRACE_TAIL_FRAC))
    body_col = pal.mix(pal.BG, pal.SLATE, style.alpha * 0.85)
    acc_col = pal.mix(pal.BG, style.accent, style.alpha * 0.92)
    tip_col = pal.mix(pal.BG, pal.WHITE, style.alpha)
    halo_bg = pal.mix(pal.BG, style.accent, style.alpha * _HALO_MIX)
    active = frac < _TRACE_SPARK_CUT

    for idx in range(count):
        cx, cy, glyph = stroke[idx]
        if cx < 0 or cx >= out.width or cy < 0 or cy >= out.height:
            continue
        dist = count - 1 - idx
        if active and dist == 0 and style.spark:
            out.put(cx, cy, "◈", tip_col, halo_bg, bold=True)
        elif active and dist < _TRACE_TIP_CELLS:
            out.put(cx, cy, glyph, tip_col, pal.KEEP, bold=True)
        elif active and dist < tail_n:
            blend = 1.0 - dist / tail_n
            out.put(cx, cy, glyph, pal.mix(body_col, acc_col, blend), pal.KEEP, bold=False)
        else:
            out.put(cx, cy, glyph, body_col, pal.KEEP, bold=False)


def _trace_box(out: cv.DeckCanvas, rect: Rect, k: float, style: _TraceStyle) -> None:
    _, _, rw, rh = rect
    if rw < _MIN_BOX_DIM or rh < _MIN_BOX_DIM or k <= _TRACE_EPS or style.alpha <= _ALPHA_EPS:
        return
    ring = _perimeter_cells(rect)
    total = len(ring)

    if style.mode == "split_h":
        start_idx = rw // 2
        cw = ring[start_idx:] + ring[:start_idx]
        ccw = [cw[0], *reversed(cw[1:])]
        half = (total // 2) + 1
        _draw_trace_stroke(out, cw[:half], k, style)
        _draw_trace_stroke(out, ccw[:half], k, style)
        return

    anchor_a = (rw - 1) if style.flip_start else 0
    anchor_b = (anchor_a + total // 2) % total
    half = (total // 2) + 1
    arc_a = (ring[anchor_a:] + ring[:anchor_a])[:half]
    arc_b = (ring[anchor_b:] + ring[:anchor_b])[:half]
    _draw_trace_stroke(out, arc_a, k, style)
    _draw_trace_stroke(out, arc_b, k, style)


def _materialize_bay(out: cv.DeckCanvas, new: cv.DeckCanvas, spec: _BaySpec, tau: float) -> None:
    k = cv.span(tau, spec.start, spec.length)
    if k <= _TRACE_EPS:
        return
    if k >= _ALPHA_OPAQUE:
        _copy_rect_fade(out, new, spec.rect, 1.0)
        return

    tk = cv.ease_out(cv.span(k, 0.0, spec.trace_end), 2.0)
    fk = cv.smooth(cv.span(k, spec.fill_start, 1.0 - spec.fill_start))

    if fk > _ALPHA_EPS:
        if spec.reveal == "rows":
            rx, ry, rw, rh = spec.rect
            for row_off in range(rh):
                rk = cv.smooth(cv.span(fk, (row_off / max(1, rh)) * 0.55, 0.45))
                if rk > _ALPHA_EPS:
                    _copy_rect_fade(out, new, (rx, ry + row_off, rw, 1), rk)
        else:
            _copy_rect_fade(out, new, spec.rect, fk)

    border_alpha = 1.0 - cv.smooth(cv.span(k, 0.76, 0.24))
    if tk > _TRACE_EPS and border_alpha > _ALPHA_EPS:
        style = _TraceStyle(
            accent=spec.accent,
            mode=spec.mode,
            alpha=border_alpha,
            flip_start=spec.flip_start,
            spark=tk < _TRACE_SPARK_CUT,
        )
        _trace_box(out, spec.rect, tk, style)


def _bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    u: float,
) -> tuple[float, float]:
    m = 1.0 - u
    m2 = m * m
    u2 = u * u
    x = m2 * m * p0[0] + 3.0 * m2 * u * p1[0] + 3.0 * m * u2 * p2[0] + u2 * u * p3[0]
    y = m2 * m * p0[1] + 3.0 * m2 * u * p1[1] + 3.0 * m * u2 * p2[1] + u2 * u * p3[1]
    return x, y


def _put_void_safe(out: cv.DeckCanvas, col: int, row: int, glyph: _VoidGlyph) -> None:
    if col < 0 or col >= out.width or row < 0 or row >= out.height:
        return
    idx = row * out.width + col
    if not glyph.overwrite_text and (out.ch[idx] != " " or out.wide_trail[idx]):
        return
    out.put(col, row, glyph.ch, glyph.fg, glyph.bg, bold=glyph.bold)


def _paint_void_ticks(out: cv.DeckCanvas, layout: DeckLayout, tau: float) -> None:
    void_u = cv.span(tau, _VOID_T0, _VOID_LEN)
    if void_u <= 0.0 or void_u >= 1.0:
        return
    env = math.sin(math.pi * void_u) ** 1.1
    if env <= _HAIRLINE_MIN:
        return
    tick = _VoidGlyph("·", pal.mix(pal.BG, pal.LINE, _VOID_ALPHA * env))
    max_col = min(out.width - 4, 94) if layout.width >= FULL_MIN_W else out.width - 4
    for ry in range(6, out.height - 2, _TICK_STEP_R):
        for cx in range(4, max_col, _TICK_STEP_C):
            _put_void_safe(out, cx, ry, tick)


def _paint_crown_organs(
    out: cv.DeckCanvas,
    new: cv.DeckCanvas,
    layout: DeckLayout,
    tau: float,
    *,
    ltr: bool,
) -> None:
    if not layout.has_crown or layout.crown is None:
        return

    organ_k = cv.smooth(cv.span(tau, _CROWN_ORGANS_T0, _CROWN_ORGANS_LEN))
    for rect, lock_col in (
        (layout.crown_fft, pal.TEAL),
        (layout.crown_lcd, pal.GOLD),
        (layout.crown_reels, pal.ORANGE),
    ):
        if rect is None or organ_k <= _ALPHA_EPS:
            continue
        _copy_rect_fade(out, new, rect, organ_k)
        glint = math.sin(math.pi * organ_k) ** 0.85
        if glint > _GLINT_MIN:
            rx, ry, rw, rh = rect
            dg = pal.mix(pal.BG, pal.ICE, glint)
            dbg = pal.mix(pal.DEEP, lock_col, glint * _HALO_MIX)
            out.put(rx, ry, "◈", dg, dbg, bold=True)
            out.put(min(out.width - 1, rx + rw - 1), ry + rh - 1, "◈", dg, dbg, bold=True)

    rk = cv.span(tau, _REELS_T0, _REELS_LEN)
    if layout.crown_reels is not None and 0.0 < rk < 1.0:
        rm = cv.ease_io(rk)
        env = math.sin(math.pi * rk) ** 0.55
        rx, ry, rw, _ = layout.crown_reels
        dst_lx = float(rx + 1)
        dst_rx = float(min(out.width - 2, rx + rw - 2))
        dst_y = float(ry + 1)
        src_lx = _mirror_x(layout.width * 0.35, layout.width, ltr=ltr)
        src_rx = _mirror_x(layout.width * 0.65, layout.width, ltr=ltr)
        src_y = layout.height * 0.45
        lx = round(src_lx + (dst_lx - src_lx) * rm)
        rx_cur = round(src_rx + (dst_rx - src_rx) * rm)
        ly = round(src_y + (dst_y - src_y) * rm - math.sin(math.pi * rm) * 2.0)
        ry_cur = round(src_y + (dst_y - src_y) * rm - math.sin(math.pi * rm) * 1.4)
        glyph = _VoidGlyph(
            cv.REEL_FRAMES[int(tau * _REEL_SPIN_HZ) % len(cv.REEL_FRAMES)],
            pal.mix(pal.BG, pal.ORANGE, env),
            bold=True,
            overwrite_text=True,
        )
        _put_void_safe(out, lx, ly, glyph)
        _put_void_safe(out, rx_cur, ry_cur, glyph)

    crown_bg_k = cv.smooth(cv.span(tau, _CROWN_BG_T0, _CROWN_BG_LEN))
    if crown_bg_k > _ALPHA_EPS:
        _copy_rect_fade(out, new, layout.crown, crown_bg_k)

    tk_rail = cv.ease_out(cv.span(tau, _CROWN_RAIL_T0, _CROWN_RAIL_LEN), 2.0)
    rail_fade = 1.0 - cv.smooth(cv.span(tau, _CROWN_RAIL_FADE_T0, _CROWN_RAIL_FADE_LEN))
    if tk_rail > _TRACE_EPS and rail_fade > _ALPHA_EPS:
        _trace_box(
            out,
            layout.crown_rail,
            tk_rail,
            _TraceStyle(accent=pal.CYAN, mode="split_h", alpha=rail_fade, spark=tk_rail < _TRACE_SPARK_CUT),
        )


def _paint_spectrum_bridge(out: cv.DeckCanvas, layout: DeckLayout, tau: float) -> None:
    bk = cv.span(tau, _BRIDGE_T0, _BRIDGE_LEN)
    if bk <= 0.0 or bk >= 1.0:
        return
    power = (math.sin(math.pi * bk) ** 0.72) * _BRIDGE_POWER
    grow = cv.ease_out(cv.span(bk, 0.0, _BRIDGE_GROW_LEN), 2.2)
    rx, _, rw, _ = layout.crown_rail
    mid = rx + rw * 0.5
    half = max(2.0, (rw * 0.5) * grow)
    x0 = max(1, round(mid - half))
    x1 = min(out.width - 2, round(mid + half))
    span_x = max(1, x1 - x0)
    row = layout.bridge_row

    for cx in range(x0, x1 + 1):
        frac = (cx - x0) / span_x
        base_col = pal.ramp(pal.TRACE_RAMP, frac)
        lift = (math.sin(math.pi * frac) ** 1.6) * _BRIDGE_CORE_WHITE
        core = pal.mix(base_col, pal.WHITE, lift)
        fg = pal.mix(pal.BG, core, power)
        bg = pal.mix(pal.BG, base_col, power * _WAKE_BG_MIX)
        out.put(cx, row, "━" if power > _TILE_SOLID_ALPHA else "─", fg, bg, bold=power > _BRIDGE_BOLD_MIN)

    cap_fg = pal.mix(pal.BG, pal.WHITE, power)
    out.put(x0, row, "◈", cap_fg, pal.mix(pal.BG, pal.GOLD, power * _HALO_MIX), bold=True)
    out.put(x1, row, "◈", cap_fg, pal.mix(pal.BG, pal.CYAN, power * _HALO_MIX), bold=True)


def _paint_tile_block(out: cv.DeckCanvas, tile: _TileDraw) -> None:
    if tile.alpha <= _ALPHA_EPS:
        return
    cx, cy = tile.pos
    row = round(cy)
    if row < 0 or row >= out.height:
        return
    x0 = round(cx - tile.width * 0.5)
    glyph = "█" if tile.alpha >= _TILE_SOLID_ALPHA else ("▓" if tile.alpha >= _TILE_MID_ALPHA else "▒")
    fg = pal.mix(pal.BG, tile.colour, tile.alpha)
    bg = pal.mix(pal.BG, tile.colour, tile.alpha * _HALO_MIX)
    for dx in range(tile.width):
        px = x0 + dx
        if 0 <= px < out.width:
            out.put(px, row, glyph, fg, bg, bold=tile.alpha >= _TILE_SOLID_ALPHA)


def _paint_crown_cascade(out: cv.DeckCanvas, layout: DeckLayout, tau: float, *, ltr: bool) -> None:
    sx = layout.width / _REF_W
    sy = layout.height / _REF_H
    rail_x, _, rail_w, _ = layout.crown_rail
    full_rail = rail_w >= _FULL_RAIL_MIN_W
    compact_rail = rail_w >= _COMPACT_RAIL_MIN_W
    step_c = 4.0 if full_rail else (3.0 if compact_rail else rail_w / float(STAGE_COUNT))
    tile_w = 3 if full_rail else 2
    rail_origin = float(rail_x + 1) if (full_rail or compact_rail) else float(rail_x)
    j_rows = [(_J_TRACK_A0 + i) * sy for i in range(_J_SIDE_A)] + [
        (_J_TRACK_B0 + i) * sy for i in range(_J_SIDE_B)
    ]

    for idx in range(STAGE_COUNT):
        frac = idx / _STAGE_LAST
        tk = cv.span(tau, _TILE_T0 + frac * _TILE_STAGGER, _TILE_DUR)
        if tk <= _TRACE_EPS or tk >= _ALPHA_OPAQUE:
            continue

        col = pal.TILE_17_COLS[idx]
        u = cv.ease_io(cv.span(tk, 0.0, _TILE_ARRIVE_FRAC))
        raw_src_x = (10.0 + frac * 14.0) * sx
        src_x = _mirror_x(raw_src_x, layout.width, ltr=ltr)
        src_y = min(layout.height - 2.0, j_rows[idx])
        dst_x = rail_origin + idx * step_c + tile_w * 0.5
        dst_y = float(layout.tile_row)

        dx_dir = 1.0 if ltr else -1.0
        ctrl1 = (src_x + dx_dir * (18.0 + frac * 12.0) * sx, src_y - 8.5 * sy)
        ctrl2 = (dst_x - dx_dir * (14.0 - frac * 6.0) * sx, (10.5 + 12.0 * frac) * sy)
        cx, cy = _bezier((src_x, src_y), ctrl1, ctrl2, (dst_x, dst_y), u)

        wake_a = math.sin(math.pi * cv.span(tk, 0.0, _TILE_WAKE_END)) ** 0.85
        if wake_a > _HAIRLINE_MIN:
            wake_base = pal.mix(col, pal.SLATE, 0.45)
            for step_i, s_frac in enumerate(_WAKE_STEPS[:-1]):
                wx, wy = _bezier(
                    (src_x, src_y), ctrl1, ctrl2, (dst_x, dst_y), max(0.0, u - _TILE_WAKE_SPAN * s_frac)
                )
                w_fg = pal.mix(pal.BG, wake_base, 0.48 * wake_a * (0.45 + 0.25 * step_i))
                _put_void_safe(out, round(wx), round(wy), _VoidGlyph("·" if step_i == 0 else "┄", w_fg))

        fade_in = cv.smooth(cv.span(tk, 0.0, _TILE_FADE_IN))
        fade_out = 1.0 - cv.smooth(cv.span(tk, _TILE_FADE_OUT_START, _TILE_FADE_OUT_LEN))
        _paint_tile_block(out, _TileDraw((cx, cy), tile_w, col, 0.92 * fade_in * fade_out))

        if idx in _TILE_DIAMOND_IDS and _TILE_DIAMOND_LO < tk < _TILE_DIAMOND_HI:
            diamond = _VoidGlyph(
                "◈",
                pal.mix(pal.BG, pal.ICE, 0.85 * wake_a),
                pal.mix(pal.BG, col, 0.28 * wake_a),
                bold=True,
                overwrite_text=True,
            )
            _put_void_safe(out, round(cx), round(cy) - 1, diamond)


def _paint_lineage_cascade(out: cv.DeckCanvas, layout: DeckLayout, tau: float, *, ltr: bool) -> None:
    sx = layout.width / _REF_W
    sy = layout.height / _REF_H

    for idx in range(HOP_COUNT):
        frac = idx / _HOP_LAST
        hop_col = pal.CASCADE_HOP_COLORS[idx]
        dst_y = float(layout.lineage_rows[idx])
        r_a, r_b = _HOP_SRC_ROWS[idx]
        for sub, raw_y in enumerate((r_a, r_b)):
            tk = cv.span(tau, _HOP_T0 + frac * _HOP_STAGGER + sub * _HOP_SUB_DELAY, _HOP_DUR)
            if tk <= _TRACE_EPS or tk >= _ALPHA_OPAQUE:
                continue

            u = cv.ease_io(tk)
            src_x = _mirror_x((131.6 + sub * 2.2) * sx, layout.width, ltr=ltr)
            src_y = min(layout.height - 2.0, raw_y * sy)
            dst_x = float(layout.lineage_x + sub * 4)
            arch_drop = (3.4 + frac * 1.2 + sub * 1.2) * sy
            ctrl1 = (
                _mirror_x((98.0 - frac * 5.0) * sx, layout.width, ltr=ltr),
                src_y - (3.6 - sub * 1.4) * sy,
            )
            ctrl2 = (_mirror_x((44.0 + frac * 7.0) * sx, layout.width, ltr=ltr), dst_y - arch_drop)
            cx, cy = _bezier((src_x, src_y), ctrl1, ctrl2, (dst_x, dst_y), u)

            env = math.sin(math.pi * tk) ** 0.75
            if sub == 0 and env > _HAIRLINE_MIN:
                wake_col = pal.mix(hop_col, pal.SLATE, 0.35)
                for step_i, s_frac in enumerate(_WAKE_STEPS[:-1]):
                    wx, wy = _bezier(
                        (src_x, src_y), ctrl1, ctrl2, (dst_x, dst_y), max(0.0, u - _HOP_WAKE_SPAN * s_frac)
                    )
                    w_fg = pal.mix(pal.BG, wake_col, 0.52 * env * (0.45 + 0.25 * step_i))
                    _put_void_safe(out, round(wx), round(wy), _VoidGlyph("·" if step_i == 0 else "─", w_fg))

            fade_in = cv.smooth(cv.span(tk, 0.0, _HOP_FADE_IN))
            fade_out = 1.0 - cv.smooth(cv.span(tk, _HOP_FADE_OUT_START, _HOP_FADE_OUT_LEN))
            tile_col = hop_col if sub == 0 else pal.mix(hop_col, pal.ICE, 0.28)
            _paint_tile_block(
                out, _TileDraw((cx, cy), 3 if sub == 0 else 2, tile_col, 0.88 * fade_in * fade_out)
            )

            if sub == 0 and _HOP_DIAMOND_LO < tk < _HOP_DIAMOND_HI:
                lead_col = round(cx - 2) if ltr else round(cx + 2)
                diamond = _VoidGlyph(
                    "◈",
                    pal.mix(pal.BG, pal.ICE, 0.90 * env),
                    pal.mix(pal.BG, hop_col, 0.26 * env),
                    bold=True,
                    overwrite_text=True,
                )
                _put_void_safe(out, lead_col, round(cy), diamond)


def _paint_chrome_calm_void(
    out: cv.DeckCanvas,
    old: cv.DeckCanvas | None,
    new: cv.DeckCanvas,
    tau: float,
) -> None:
    ck = cv.span(tau, _CHROME_T0, _CHROME_LEN)
    for row in (0, out.height - 1):
        rect = (0, row, out.width, 1)
        if ck <= _ALPHA_EPS:
            if old is not None:
                _copy_rect_fade(out, old, rect, 1.0)
        elif ck >= _ALPHA_OPAQUE:
            _copy_rect_fade(out, new, rect, 1.0)
        else:
            ka = 1.0 - cv.smooth(cv.span(ck, 0.0, _CHROME_OLD_END))
            kb = cv.smooth(cv.span(ck, _CHROME_NEW_START, _CHROME_NEW_LEN))
            if old is not None and ka > _ALPHA_EPS:
                _copy_rect_fade(out, old, rect, ka, dim_to=pal.DEEP)
            if kb > _ALPHA_EPS:
                _copy_rect_fade(out, new, rect, kb, dim_to=pal.DEEP)


def _paint_conduits(out: cv.DeckCanvas, layout: DeckLayout, tau: float) -> None:
    kc = cv.span(tau, _CONDUIT_T0, _CONDUIT_LEN)
    if kc <= 0.0 or kc >= 1.0 or not layout.conduits:
        return
    c_fade = 1.0 - cv.smooth(cv.span(kc, _CONDUIT_FADE_T0, _CONDUIT_FADE_LEN))
    if c_fade <= _CONDUIT_MIN_ALPHA:
        return
    prog = min(1.0, kc * _CONDUIT_LEAD_GAIN)
    for idx, (x0, x1, row, col) in enumerate(layout.conduits):
        sub_k = cv.smooth(cv.span(prog, idx * 0.14, 0.72))
        if sub_k > _ALPHA_EPS:
            lit_col = pal.mix(col, pal.WHITE, 0.35 * c_fade)
            cv.draw_conduit(out, x0, x1, row, color=lit_col, bg=pal.BG, progress=sub_k)


def ledger_tile_cascade(
    old: cv.DeckCanvas | None,
    new: cv.DeckCanvas,
    progress: float,
    *,
    ltr: bool = True,
) -> cv.DeckCanvas:
    """Composite `old` -> `new` via **Ledger Tile Cascade** at `progress` in `[0, 1]`.

    Endpoints are bit-exact: `progress <= 0.0` yields pure `old` (or blank Tokyo Night `BG`
    canvas when `old is None`), and `progress >= 1.0` returns `new` untouched with `slots` intact.
    """
    width, height = new.width, new.height
    has_old = old is not None and old.width == width and old.height == height
    src_old = old if has_old and old is not None else cv.DeckCanvas(width, height, fill_bg=pal.BG)
    if progress <= 0.0:
        return _clone_canvas(src_old)
    if progress >= 1.0:
        return new

    tau = cv.clamp(progress) * CASCADE_DURATION
    layout = build_layout(width, height)
    retracts, bays = _choreography_for(layout)
    out = cv.DeckCanvas(width, height, fill_bg=pal.BG)

    _paint_void_ticks(out, layout, tau)
    if has_old:
        for retract in retracts:
            _retract_quiet(out, src_old, retract, tau, ltr=ltr)

    _paint_crown_organs(out, new, layout, tau, ltr=ltr)
    for bay in bays:
        _materialize_bay(out, new, bay, tau)

    _paint_spectrum_bridge(out, layout, tau)
    _paint_crown_cascade(out, layout, tau, ltr=ltr)
    _paint_lineage_cascade(out, layout, tau, ltr=ltr)
    _paint_conduits(out, layout, tau)
    _paint_chrome_calm_void(out, src_old if has_old else None, new, tau)
    return out
