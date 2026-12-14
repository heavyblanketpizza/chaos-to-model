"""Data-driven Signal Deck choreography plans and CJK-safe transition renderer."""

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
from chaos_to_model.cli.deck.cassette_model import CassetteLayout, build_cassette_layout
from chaos_to_model.cli.deck.palette import TILE_17_COLS

TRANSITION_NAME = "Ledger Tile Cascade"
CASCADE_DURATION = 1.85
OPEN_CASCADE_DURATION = 1.40
BROWSE_CASCADE_DURATION = 0.72
OPENING_TO_CASSETTE_DURATION = 1.25
CASSETTE_TO_SHOW_DURATION = 1.85

type Edge = Literal["top", "bottom", "left", "right"]
type TraceMode = Literal["split_h", "opposite"]
type RevealMode = Literal["calm_fade", "rows"]
type OrganKind = Literal["rect_morph", "reel_marker", "crown_lock"]
type MirrorMode = Literal["none", "src_and_ctrls", "crown"]

_REF_W = 160.0
_REF_H = 45.0

_ALPHA_EPS = 0.008
_ALPHA_OPAQUE = 0.995
_TRACE_EPS = 0.004
_TRACE_SPARK_CUT = 0.97
_TRACE_TAIL_FRAC = 0.18
_TRACE_TIP_CELLS = 3
_MIN_BOX_DIM = 3
_MIN_SPLIT_BANNER_H = 4
_MIN_MORPH_INNER_H = 2
_MIN_MORPH_BAR_W = 4
_MIN_VU_MORPH_W = 6
_GLINT_MIN = 0.12
_BRIDGE_BOLD_MIN = 0.70
_FULL_RAIL_MIN_W = 68
_COMPACT_RAIL_MIN_W = 51

_VOID_T0 = 0.20
_VOID_LEN = 1.12
_VOID_ALPHA = 0.34
_VOID_FULL_MAX_COL = 94
_VOID_MARGIN_COL = 4
_VOID_START_ROW = 6
_VOID_END_MARGIN = 2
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
_CROWN_RAIL_TOTAL = _CROWN_RAIL_FADE_T0 + _CROWN_RAIL_FADE_LEN - _CROWN_RAIL_T0
_CROWN_RAIL_TRACE_END = _CROWN_RAIL_LEN / _CROWN_RAIL_TOTAL
_CROWN_RAIL_FADE_START = (_CROWN_RAIL_FADE_T0 - _CROWN_RAIL_T0) / _CROWN_RAIL_TOTAL
_CROWN_RAIL_FADE_FRAC = _CROWN_RAIL_FADE_LEN / _CROWN_RAIL_TOTAL

_CROWN_ORGANS_T0 = 0.20
_CROWN_ORGANS_LEN = 0.58
_REELS_T0 = 0.14
_REELS_LEN = 0.68
_C2S_REELS_LEN = 0.56
_C2S_CROWN_REELS_T0 = 0.46
_C2S_CROWN_REELS_LEN = 0.50
_REEL_SPIN_HZ = 6.5
_REEL_ENV_POW = 0.55
_REEL_SETTLE_FRAC = 0.72
_REEL_MARKER_W = 3
_MORPH_ENV_POW = 0.72
_MORPH_EDGE_GAIN = 0.92
_MORPH_REVEAL_START = 0.36
_MORPH_REVEAL_LEN = 0.64

_BAY_TRACE_FADE_START = 0.76
_BAY_TRACE_FADE_LEN = 0.24

_BRIDGE_T0 = 0.36
_BRIDGE_LEN = 0.92
_BRIDGE_GROW_LEN = 0.34
_BRIDGE_CORE_WHITE = 0.32
_BRIDGE_POWER = 0.92

_OPEN_BRIDGE_T0 = 0.16
_OPEN_BRIDGE_LEN = 0.62
_OPEN_BRIDGE_GROW = 0.32

_BANNER_SPLIT_FRAC = 0.60
_BANNER_WORD_Y_FRAC = 0.36
_BANNER_WORD_X0_FRAC = 0.08
_BANNER_WORD_X_SPAN = 0.84
_BANNER_REEL_Y_FRAC = 0.77
_BANNER_REEL_L_FRAC = 0.13
_BANNER_REEL_R_FRAC = 0.87
_BANNER_VU_Y_FRAC = 0.72
_BANNER_VU_W_FRAC = 0.56
_BANNER_VU_H = 2

_OPEN_TILE_T0 = 0.08
_OPEN_TILE_STAGGER = 0.10
_OPEN_TILE_DUR = 0.50
_OPEN_TILE_ARRIVE = 0.62
_OPEN_TILE_W = 2
_OPEN_TUNER_STATION_ROW = 3
_OPEN_TUNER_INSET_L = 4.0
_OPEN_TUNER_INSET_SPAN = 9.0
_OPEN_REEL_T0 = 0.14
_OPEN_REEL_LEN = 0.58
_OPEN_VU_T0 = 0.16
_OPEN_VU_LEN = 0.56
_OPEN_TRANSPORT_T0 = 0.72
_OPEN_TRANSPORT_STAGGER = 0.04
_OPEN_TRANSPORT_LEN = 0.36

_STAGE_LAST = float(STAGE_COUNT - 1)
_J_SIDE_A = 13
_J_SIDE_B = 4
_J_TRACK_A0 = 21.5
_J_TRACK_B0 = 36.5
_JCARD_SIDE_A_OFFSET = 2
_JCARD_SIDE_B_OFFSET = 17
_TILE_T0 = 0.14
_TILE_STAGGER = 0.30
_TILE_DUR = 1.02
_TILE_ARRIVE_FRAC = 0.72
_TILE_WAKE_END = 0.76
_TILE_WAKE_SPAN = 0.18
_TILE_WAKE_POW = 0.85
_TILE_WAKE_SLATE = 0.45
_TILE_WAKE_GAIN = 0.48
_TILE_FADE_IN = 0.14
_TILE_FADE_OUT_START = 0.90
_TILE_FADE_OUT_LEN = 0.10
_TILE_ALPHA_GAIN = 0.92
_TILE_DIAMOND_IDS = (0, 8, 16)
_TILE_DIAMOND_LO = 0.10
_TILE_DIAMOND_HI = 0.74
_TILE_DIAMOND_FG = 0.85
_TILE_DIAMOND_BG = 0.28
_TILE_SOLID_ALPHA = 0.58
_TILE_MID_ALPHA = 0.28

_HOP_LAST = float(HOP_COUNT - 1)
_HOP_T0 = 0.16
_HOP_STAGGER = 0.15
_HOP_SUB_DELAY = 0.09
_HOP_DUR = 0.86
_HOP_WAKE_SPAN = 0.24
_HOP_WAKE_POW = 0.75
_HOP_WAKE_SLATE = 0.35
_HOP_WAKE_GAIN = 0.52
_HOP_FADE_IN = 0.14
_HOP_FADE_OUT_START = 0.80
_HOP_FADE_OUT_LEN = 0.20
_HOP_ALPHA_GAIN = 0.88
_HOP_DIAMOND_LO = 0.10
_HOP_DIAMOND_HI = 0.90
_HOP_DIAMOND_FG = 0.90
_HOP_DIAMOND_BG = 0.26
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
    mode: TraceMode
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
class RetractSpec:
    """Source panel retraction into Tokyo Night background along a receding hairline."""

    rect: Rect
    start: float
    length: float
    edge: Edge
    hairline: int
    accent: int


@dataclass(frozen=True, slots=True)
class BridgeSpec:
    """Horizontal spectrum bulkhead bridge with hollow `◈` diamond endcaps."""

    row: int
    col_start: int
    col_end: int
    start: float
    length: float
    grow_frac: float = _BRIDGE_GROW_LEN
    left_cap: int = pal.GOLD
    right_cap: int = pal.CYAN
    power: float = _BRIDGE_POWER


@dataclass(frozen=True, slots=True)
class TileItem:
    """Single phosphor tile trajectory along a cubic Bezier arc."""

    src: tuple[float, float]
    ctrl1: tuple[float, float]
    ctrl2: tuple[float, float]
    dst: tuple[float, float]
    colour: int
    start: float
    duration: float
    width: int = 3
    has_wake: bool = True
    has_diamond: bool = False
    diamond_offset: tuple[int, int] = (0, -1)
    alpha_gain: float = _TILE_ALPHA_GAIN


@dataclass(frozen=True, slots=True)
class TileCascadeSpec:
    """Wave of cubic-Bezier phosphor tiles sweeping between source and target bays."""

    name: str
    tiles: tuple[TileItem, ...]
    arrive_frac: float = _TILE_ARRIVE_FRAC
    wake_end: float = _TILE_WAKE_END
    wake_span: float = _TILE_WAKE_SPAN
    wake_pow: float = _TILE_WAKE_POW
    wake_slate_mix: float = _TILE_WAKE_SLATE
    wake_gain: float = _TILE_WAKE_GAIN
    wake_glyph: str = "┄"
    fade_in: float = _TILE_FADE_IN
    fade_out_start: float = _TILE_FADE_OUT_START
    fade_out_len: float = _TILE_FADE_OUT_LEN
    diamond_lo: float = _TILE_DIAMOND_LO
    diamond_hi: float = _TILE_DIAMOND_HI
    diamond_fg_gain: float = _TILE_DIAMOND_FG
    diamond_bg_gain: float = _TILE_DIAMOND_BG
    mirror_mode: MirrorMode = "crown"


@dataclass(frozen=True, slots=True)
class OrganGlideSpec:
    """Living deck organ gliding or morphing from a source rect into a destination rect."""

    name: str
    src_rect: Rect
    dst_rect: Rect
    start: float
    length: float
    accent: int
    kind: OrganKind = "rect_morph"
    arc_y: float = 0.0
    framed_marker: bool = False
    mirror_src_x: bool = False
    persist_dst: bool = False
    interior_bars: bool = False


@dataclass(frozen=True, slots=True)
class BayRevealSpec:
    """Destination bay perimeter plot and interior materialization schedule."""

    rect: Rect
    start: float
    length: float
    trace_end: float
    fill_start: float
    accent: int
    mode: TraceMode = "opposite"
    flip_start: bool = False
    reveal: RevealMode = "calm_fade"
    trace_only: bool = False
    trace_fade_start: float = _BAY_TRACE_FADE_START
    trace_fade_len: float = _BAY_TRACE_FADE_LEN


@dataclass(frozen=True, slots=True)
class TransitionPlan:
    """Declarative choreography schedule executed by `run_transition`."""

    name: str
    duration: float
    width: int
    height: int
    retracts: tuple[RetractSpec, ...] = ()
    bridge: BridgeSpec | None = None
    cascades: tuple[TileCascadeSpec, ...] = ()
    organs: tuple[OrganGlideSpec, ...] = ()
    bays: tuple[BayRevealSpec, ...] = ()
    conduits: tuple[tuple[int, int, int, int], ...] = ()
    conduit_start: float = _CONDUIT_T0
    conduit_length: float = _CONDUIT_LEN
    void_start: float = _VOID_T0
    void_length: float = _VOID_LEN
    void_max_col: int | None = None
    chrome_rows: tuple[int, ...] = (0, -1)
    chrome_start: float = _CHROME_T0
    chrome_length: float = _CHROME_LEN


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
    x0 = max(0, rx)
    y0 = max(0, ry)
    x1 = min(out.width, src.width, rx + rw)
    y1 = min(out.height, src.height, ry + rh)
    if x1 <= x0 or y1 <= y0:
        return

    opaque = a >= _ALPHA_OPAQUE
    out_w = out.width
    src_w = src.width
    for row in range(y0, y1):
        out_base = row * out_w
        src_base = row * src_w
        for col in range(x0, x1):
            oidx = out_base + col
            sidx = src_base + col
            out.ch[oidx] = src.ch[sidx]
            out.fg[oidx] = src.fg[sidx] if opaque else pal.mix(dim_to, src.fg[sidx], a)
            out.bg[oidx] = src.bg[sidx] if opaque else pal.mix(dim_to, src.bg[sidx], a)
            out.bold[oidx] = src.bold[sidx] if opaque else (src.bold[sidx] and a > _TILE_SOLID_ALPHA)
            out.wide_lead[oidx] = src.wide_lead[sidx]
            out.wide_trail[oidx] = src.wide_trail[sidx]
        _repair_wide_row(out, row)


def _clamp_rect(rect: Rect, width: int, height: int) -> Rect:
    rx, ry, rw, rh = rect
    x0 = max(0, min(width - 1, rx))
    y0 = max(0, min(height - 1, ry))
    x1 = max(x0 + 1, min(width, rx + max(1, rw)))
    y1 = max(y0 + 1, min(height, ry + max(1, rh)))
    return (x0, y0, x1 - x0, y1 - y0)


def _mirror_x(col: float, width: int, *, ltr: bool) -> float:
    return col if ltr else (width - 1.0) - col


def _mirror_edge(edge: Edge, *, ltr: bool) -> Edge:
    if ltr:
        return edge
    if edge == "left":
        return "right"
    if edge == "right":
        return "left"
    return edge


def _retract_clip_and_seams(
    rect: Rect,
    edge: Edge,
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
    spec: RetractSpec,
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


def _fill_bay_interior(out: cv.DeckCanvas, new: cv.DeckCanvas, spec: BayRevealSpec, k: float) -> None:
    if spec.trace_only:
        return
    fk = cv.smooth(cv.span(k, spec.fill_start, max(_TRACE_EPS, 1.0 - spec.fill_start)))
    if fk <= _ALPHA_EPS:
        return
    if spec.reveal == "rows":
        rx, ry, rw, rh = spec.rect
        for row_off in range(rh):
            rk = cv.smooth(cv.span(fk, (row_off / max(1, rh)) * 0.55, 0.45))
            if rk > _ALPHA_EPS:
                _copy_rect_fade(out, new, (rx, ry + row_off, rw, 1), rk)
        return
    _copy_rect_fade(out, new, spec.rect, fk)


def _materialize_bay(out: cv.DeckCanvas, new: cv.DeckCanvas, spec: BayRevealSpec, tau: float) -> None:
    k = cv.span(tau, spec.start, spec.length)
    if k <= _TRACE_EPS:
        return
    if k >= _ALPHA_OPAQUE:
        if not spec.trace_only:
            _copy_rect_fade(out, new, spec.rect, 1.0)
        return

    _fill_bay_interior(out, new, spec, k)
    if spec.trace_end <= 0.0:
        return
    tk = cv.ease_out(cv.span(k, 0.0, spec.trace_end), 2.0)
    border_alpha = 1.0 - cv.smooth(cv.span(k, spec.trace_fade_start, spec.trace_fade_len))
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


def _paint_void_ticks(out: cv.DeckCanvas, plan: TransitionPlan, tau: float) -> None:
    if plan.void_length <= 0.0:
        return
    void_u = cv.span(tau, plan.void_start, plan.void_length)
    if void_u <= 0.0 or void_u >= 1.0:
        return
    env = math.sin(math.pi * void_u) ** 1.1
    if env <= _HAIRLINE_MIN:
        return
    tick = _VoidGlyph("·", pal.mix(pal.BG, pal.LINE, _VOID_ALPHA * env))
    limit = out.width - _VOID_MARGIN_COL
    max_col = min(limit, plan.void_max_col) if plan.void_max_col is not None else limit
    for ry in range(_VOID_START_ROW, out.height - _VOID_END_MARGIN, _TICK_STEP_R):
        for cx in range(_VOID_MARGIN_COL, max_col, _TICK_STEP_C):
            _put_void_safe(out, cx, ry, tick)


def _paint_crown_lock(out: cv.DeckCanvas, new: cv.DeckCanvas, spec: OrganGlideSpec, tau: float) -> None:
    organ_k = cv.smooth(cv.span(tau, spec.start, spec.length))
    if organ_k <= _ALPHA_EPS:
        return
    _copy_rect_fade(out, new, spec.dst_rect, organ_k)
    glint = math.sin(math.pi * organ_k) ** 0.85
    if glint <= _GLINT_MIN:
        return
    rx, ry, rw, rh = spec.dst_rect
    dg = pal.mix(pal.BG, pal.ICE, glint)
    dbg = pal.mix(pal.DEEP, spec.accent, glint * _HALO_MIX)
    out.put(rx, ry, "◈", dg, dbg, bold=True)
    out.put(min(out.width - 1, rx + rw - 1), min(out.height - 1, ry + rh - 1), "◈", dg, dbg, bold=True)


def _paint_reel_marker(out: cv.DeckCanvas, spec: OrganGlideSpec, tau: float, *, ltr: bool) -> None:
    rk = cv.span(tau, spec.start, spec.length)
    if rk <= 0.0 or rk >= 1.0:
        return
    rm = cv.ease_io(rk)
    env = math.sin(math.pi * rk) ** _REEL_ENV_POW
    sx, sy, sw, sh = spec.src_rect
    dx, dy, dw, dh = spec.dst_rect
    raw_src_x = sx + (sw - 1) * 0.5
    src_x = _mirror_x(raw_src_x, out.width, ltr=ltr) if spec.mirror_src_x else raw_src_x
    src_y = sy + (sh - 1) * 0.5
    dst_x = dx + (dw - 1) * 0.5
    dst_y = dy + (dh - 1) * 0.5
    cx = round(src_x + (dst_x - src_x) * rm)
    cy = round(src_y + (dst_y - src_y) * rm + math.sin(math.pi * rm) * spec.arc_y)
    spin = cv.REEL_FRAMES[int(tau * _REEL_SPIN_HZ) % len(cv.REEL_FRAMES)]
    fg = pal.mix(pal.BG, spec.accent, env)
    if spec.framed_marker:
        center_ch = cv.REEL_IDLE if rm > _REEL_SETTLE_FRAC else spin
        br_fg = pal.mix(pal.BG, spec.accent, env * 0.88)
        out.put(cx - 1, cy, "(", br_fg, pal.KEEP, bold=True)
        out.put(cx, cy, center_ch, fg, pal.KEEP, bold=True)
        out.put(cx + 1, cy, ")", br_fg, pal.KEEP, bold=True)
        return
    _put_void_safe(out, cx, cy, _VoidGlyph(spin, fg, bold=True, overwrite_text=True))


def _draw_morph_bars(out: cv.DeckCanvas, rect: Rect, env: float, tau: float) -> None:
    rx, ry, rw, rh = rect
    bar_w = rw - 2
    if bar_w < _MIN_MORPH_BAR_W or rh < _MIN_BOX_DIM:
        return
    mid_y = ry + rh // 2
    for offset in range(bar_w):
        frac = offset / max(1, bar_w - 1)
        wave = 0.5 + 0.5 * math.sin(tau * 8.0 + offset * 0.65)
        bell = math.exp(-(((frac - 0.5) / 0.32) ** 2))
        lvl = cv.clamp(0.22 + 0.65 * bell * (0.55 + 0.45 * wave))
        ch = cv.VU_BLOCKS[min(len(cv.VU_BLOCKS) - 1, int(lvl * len(cv.VU_BLOCKS)))]
        col = pal.mix(pal.BG, pal.ramp(pal.VU_RAMP, lvl), env * _MORPH_EDGE_GAIN)
        out.put(rx + 1 + offset, mid_y, ch, col, pal.KEEP)


def _draw_morph_frame(
    out: cv.DeckCanvas,
    rect: Rect,
    spec: OrganGlideSpec,
    env: float,
    tau: float,
) -> None:
    rx, ry, rw, rh = rect
    x0 = max(0, rx)
    y0 = max(0, ry)
    x1 = min(out.width - 1, rx + rw - 1)
    y1 = min(out.height - 1, ry + rh - 1)
    if x1 <= x0 or y0 >= out.height or y1 < 0:
        return
    edge_fg = pal.mix(pal.BG, spec.accent, env * _MORPH_EDGE_GAIN)
    tip_fg = pal.mix(pal.BG, pal.ICE, env)
    halo_bg = pal.mix(pal.BG, spec.accent, env * _HALO_MIX)
    span_w = x1 - x0 + 1
    if y1 == y0:
        out.hline(x0, y0, span_w, "━", edge_fg, pal.KEEP)
        out.put(x0, y0, "◈", tip_fg, halo_bg, bold=True)
        out.put(x1, y0, "◈", tip_fg, halo_bg, bold=True)
        return
    if span_w > _MIN_MORPH_INNER_H:
        out.hline(x0 + 1, y0, span_w - 2, "─", edge_fg, pal.KEEP)
        out.hline(x0 + 1, y1, span_w - 2, "─", edge_fg, pal.KEEP)
    if y1 - y0 >= _MIN_MORPH_INNER_H:
        out.vline(x0, y0 + 1, y1 - y0 - 1, "│", edge_fg, pal.KEEP)
        out.vline(x1, y0 + 1, y1 - y0 - 1, "│", edge_fg, pal.KEEP)
    out.put(x1, y0, "╮", edge_fg, pal.KEEP)
    out.put(x0, y1, "╰", edge_fg, pal.KEEP)
    if spec.interior_bars:
        _draw_morph_bars(out, (x0, y0, span_w, y1 - y0 + 1), env, tau)
    out.put(x0, y0, "◈", tip_fg, halo_bg, bold=True)
    out.put(x1, y1, "◈", tip_fg, halo_bg, bold=True)


def _paint_rect_morph(
    out: cv.DeckCanvas,
    new: cv.DeckCanvas,
    spec: OrganGlideSpec,
    tau: float,
    *,
    ltr: bool,
) -> None:
    rk = cv.span(tau, spec.start, spec.length)
    if rk <= _TRACE_EPS:
        return
    if rk >= _ALPHA_OPAQUE:
        if spec.persist_dst:
            _copy_rect_fade(out, new, spec.dst_rect, 1.0)
        return

    if spec.persist_dst:
        dst_a = cv.smooth(cv.span(rk, _MORPH_REVEAL_START, _MORPH_REVEAL_LEN))
        if dst_a > _ALPHA_EPS:
            _copy_rect_fade(out, new, spec.dst_rect, dst_a)

    env = math.sin(math.pi * rk) ** _MORPH_ENV_POW
    if env <= _HAIRLINE_MIN:
        return
    rm = cv.ease_io(rk)
    sx, sy, sw, sh = spec.src_rect
    dx, dy, dw, dh = spec.dst_rect
    sx_eff = float((out.width - sw) - sx) if (spec.mirror_src_x and not ltr) else float(sx)
    mx = round(sx_eff + (dx - sx_eff) * rm)
    my = round(sy + (dy - sy) * rm + math.sin(math.pi * rm) * spec.arc_y)
    mw = max(2, round(sw + (dw - sw) * rm))
    mh = max(1, round(sh + (dh - sh) * rm))
    _draw_morph_frame(out, (mx, my, mw, mh), spec, env, tau)


def _paint_organ_glide(
    out: cv.DeckCanvas,
    new: cv.DeckCanvas,
    spec: OrganGlideSpec,
    tau: float,
    *,
    ltr: bool,
) -> None:
    if spec.kind == "crown_lock":
        _paint_crown_lock(out, new, spec, tau)
        return
    if spec.kind == "reel_marker":
        _paint_reel_marker(out, spec, tau, ltr=ltr)
        return
    _paint_rect_morph(out, new, spec, tau, ltr=ltr)


def _paint_spectrum_bridge(out: cv.DeckCanvas, spec: BridgeSpec, tau: float) -> None:
    if spec.row < 0 or spec.row >= out.height:
        return
    bk = cv.span(tau, spec.start, spec.length)
    if bk <= 0.0 or bk >= 1.0:
        return
    power = (math.sin(math.pi * bk) ** 0.72) * spec.power
    grow = cv.ease_out(cv.span(bk, 0.0, spec.grow_frac), 2.2)
    mid = (spec.col_start + spec.col_end) * 0.5
    half = max(2.0, ((spec.col_end - spec.col_start) * 0.5) * grow)
    x0 = max(1, round(mid - half))
    x1 = min(out.width - 2, round(mid + half))
    if x1 <= x0:
        return
    span_x = max(1, x1 - x0)
    row = spec.row

    for cx in range(x0, x1 + 1):
        frac = (cx - x0) / span_x
        base_col = pal.ramp(pal.TRACE_RAMP, frac)
        lift = (math.sin(math.pi * frac) ** 1.6) * _BRIDGE_CORE_WHITE
        core = pal.mix(base_col, pal.WHITE, lift)
        fg = pal.mix(pal.BG, core, power)
        bg = pal.mix(pal.BG, base_col, power * _WAKE_BG_MIX)
        out.put(cx, row, "━" if power > _TILE_SOLID_ALPHA else "─", fg, bg, bold=power > _BRIDGE_BOLD_MIN)

    cap_fg = pal.mix(pal.BG, pal.WHITE, power)
    out.put(x0, row, "◈", cap_fg, pal.mix(pal.BG, spec.left_cap, power * _HALO_MIX), bold=True)
    out.put(x1, row, "◈", cap_fg, pal.mix(pal.BG, spec.right_cap, power * _HALO_MIX), bold=True)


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


def _resolve_tile_curve(
    item: TileItem,
    width: int,
    mode: MirrorMode,
    *,
    ltr: bool,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
    if ltr or mode == "none":
        return item.src, item.ctrl1, item.ctrl2, item.dst
    src = (_mirror_x(item.src[0], width, ltr=False), item.src[1])
    ctrl1 = (_mirror_x(item.ctrl1[0], width, ltr=False), item.ctrl1[1])
    if mode == "crown":
        ctrl2 = (2.0 * item.dst[0] - item.ctrl2[0], item.ctrl2[1])
    else:
        ctrl2 = (_mirror_x(item.ctrl2[0], width, ltr=False), item.ctrl2[1])
    return src, ctrl1, ctrl2, item.dst


@dataclass(frozen=True, slots=True)
class _WakeSample:
    curve: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]
    u: float
    alpha: float


def _paint_tile_wake(
    out: cv.DeckCanvas,
    sample: _WakeSample,
    item: TileItem,
    spec: TileCascadeSpec,
) -> None:
    src, ctrl1, ctrl2, dst = sample.curve
    wake_base = pal.mix(item.colour, pal.SLATE, spec.wake_slate_mix)
    for step_i, s_frac in enumerate(_WAKE_STEPS[:-1]):
        wx, wy = _bezier(src, ctrl1, ctrl2, dst, max(0.0, sample.u - spec.wake_span * s_frac))
        w_fg = pal.mix(pal.BG, wake_base, spec.wake_gain * sample.alpha * (0.45 + 0.25 * step_i))
        _put_void_safe(out, round(wx), round(wy), _VoidGlyph("·" if step_i == 0 else spec.wake_glyph, w_fg))


def _paint_tile_item(
    out: cv.DeckCanvas,
    item: TileItem,
    spec: TileCascadeSpec,
    tau: float,
    *,
    ltr: bool,
) -> None:
    tk = cv.span(tau, item.start, item.duration)
    if tk <= _TRACE_EPS or tk >= _ALPHA_OPAQUE:
        return
    curve = _resolve_tile_curve(item, out.width, spec.mirror_mode, ltr=ltr)
    u = cv.ease_io(cv.span(tk, 0.0, spec.arrive_frac))
    cx, cy = _bezier(*curve, u)
    wake_a = math.sin(math.pi * cv.span(tk, 0.0, spec.wake_end)) ** spec.wake_pow

    if item.has_wake and wake_a > _HAIRLINE_MIN:
        _paint_tile_wake(out, _WakeSample(curve, u, wake_a), item, spec)

    fade_in = cv.smooth(cv.span(tk, 0.0, spec.fade_in))
    fade_out = 1.0 - cv.smooth(cv.span(tk, spec.fade_out_start, spec.fade_out_len))
    _paint_tile_block(out, _TileDraw((cx, cy), item.width, item.colour, item.alpha_gain * fade_in * fade_out))

    if item.has_diamond and spec.diamond_lo < tk < spec.diamond_hi:
        dx_off, dy_off = item.diamond_offset
        col_off = dx_off if ltr else -dx_off
        diamond = _VoidGlyph(
            "◈",
            pal.mix(pal.BG, pal.ICE, spec.diamond_fg_gain * wake_a),
            pal.mix(pal.BG, item.colour, spec.diamond_bg_gain * wake_a),
            bold=True,
            overwrite_text=True,
        )
        _put_void_safe(out, round(cx) + col_off, round(cy) + dy_off, diamond)


def _paint_tile_cascade(out: cv.DeckCanvas, spec: TileCascadeSpec, tau: float, *, ltr: bool) -> None:
    for item in spec.tiles:
        _paint_tile_item(out, item, spec, tau, ltr=ltr)


def _paint_chrome_calm_void(
    out: cv.DeckCanvas,
    old: cv.DeckCanvas | None,
    new: cv.DeckCanvas,
    plan: TransitionPlan,
    tau: float,
) -> None:
    if not plan.chrome_rows or plan.chrome_length <= 0.0:
        return
    ck = cv.span(tau, plan.chrome_start, plan.chrome_length)
    for raw_row in plan.chrome_rows:
        row = out.height + raw_row if raw_row < 0 else raw_row
        if row < 0 or row >= out.height:
            continue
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


def _paint_conduits(out: cv.DeckCanvas, plan: TransitionPlan, tau: float) -> None:
    if not plan.conduits or plan.conduit_length <= 0.0:
        return
    kc = cv.span(tau, plan.conduit_start, plan.conduit_length)
    if kc <= 0.0 or kc >= 1.0:
        return
    c_fade = 1.0 - cv.smooth(cv.span(kc, _CONDUIT_FADE_T0, _CONDUIT_FADE_LEN))
    if c_fade <= _CONDUIT_MIN_ALPHA:
        return
    prog = min(1.0, kc * _CONDUIT_LEAD_GAIN)
    for idx, (x0, x1, row, col) in enumerate(plan.conduits):
        sub_k = cv.smooth(cv.span(prog, idx * 0.14, 0.72))
        if sub_k > _ALPHA_EPS:
            lit_col = pal.mix(col, pal.WHITE, 0.35 * c_fade)
            cv.draw_conduit(out, x0, x1, row, color=lit_col, bg=pal.BG, progress=sub_k)


def _rail_metrics(crown_rail: Rect) -> tuple[float, float, int]:
    rail_x, _, rail_w, _ = crown_rail
    full_rail = rail_w >= _FULL_RAIL_MIN_W
    compact_rail = rail_w >= _COMPACT_RAIL_MIN_W
    step_c = 4.0 if full_rail else (3.0 if compact_rail else rail_w / float(STAGE_COUNT))
    tile_w = 3 if full_rail else 2
    rail_origin = float(rail_x + 1) if (full_rail or compact_rail) else float(rail_x)
    return rail_origin, step_c, tile_w


def _show_retracts_for(layout: DeckLayout) -> tuple[RetractSpec, ...]:
    if layout.mode == "full":
        retracts: list[RetractSpec] = []
        if layout.crown is not None:
            retracts.append(RetractSpec(layout.crown, 0.00, 0.34, "top", pal.CYAN, pal.BLUE))
        retracts.extend(
            (
                RetractSpec(layout.qa_panel, 0.02, 0.36, "left", pal.BLUE, pal.CYAN),
                RetractSpec(layout.proof_panel, 0.04, 0.40, "left", pal.MAGENTA, pal.CORAL),
                RetractSpec(layout.checks_panel, 0.04, 0.42, "left", pal.GOLD, pal.CORAL),
            )
        )
        if layout.judge_panel is not None:
            retracts.append(RetractSpec(layout.judge_panel, 0.03, 0.38, "bottom", pal.LILAC, pal.BLUE))
        retracts.append(RetractSpec(layout.lineage_panel, 0.05, 0.44, "left", pal.GOLD, pal.CYAN))
        if layout.page_panel is not None:
            retracts.append(RetractSpec(layout.page_panel, 0.03, 0.44, "right", pal.LILAC, pal.CYAN))
        return tuple(retracts)

    qx, qy, left_w, qa_h = layout.qa_panel
    _, _, _, prf_h = layout.proof_panel
    _, cj_y, _, cj_h = layout.checks_panel
    _, _, _, lin_h = layout.lineage_panel
    if layout.mode == "compact":
        comp: list[RetractSpec] = []
        if layout.crown is not None:
            comp.append(RetractSpec(layout.crown, 0.00, 0.34, "top", pal.CYAN, pal.BLUE))
        comp.extend(
            (
                RetractSpec((qx, qy, left_w, qa_h + prf_h), 0.04, 0.42, "left", pal.GOLD, pal.CORAL),
                RetractSpec((qx, cj_y, left_w, cj_h + lin_h), 0.05, 0.44, "left", pal.GOLD, pal.LILAC),
            )
        )
        if layout.page_panel is not None:
            comp.append(RetractSpec(layout.page_panel, 0.03, 0.42, "right", pal.LILAC, pal.CYAN))
        return tuple(comp)

    return (
        RetractSpec((0, 1, layout.width, 1), 0.00, 0.30, "top", pal.CYAN, pal.BLUE),
        RetractSpec((qx, qy, left_w, qa_h + prf_h), 0.03, 0.40, "left", pal.GOLD, pal.CORAL),
        RetractSpec(
            (qx, cj_y, left_w, max(1, layout.height - cj_y - 1)),
            0.05,
            0.44,
            "right",
            pal.LILAC,
            pal.CYAN,
        ),
    )


def _show_bays_for(layout: DeckLayout) -> tuple[BayRevealSpec, ...]:
    bays: list[BayRevealSpec] = []
    if layout.has_crown and layout.crown is not None:
        bays.append(BayRevealSpec(layout.crown, _CROWN_BG_T0, _CROWN_BG_LEN, 0.0, 0.0, pal.CYAN))
        bays.append(
            BayRevealSpec(
                layout.crown_rail,
                _CROWN_RAIL_T0,
                _CROWN_RAIL_TOTAL,
                _CROWN_RAIL_TRACE_END,
                1.0,
                pal.CYAN,
                mode="split_h",
                trace_only=True,
                trace_fade_start=_CROWN_RAIL_FADE_START,
                trace_fade_len=_CROWN_RAIL_FADE_FRAC,
            )
        )
    if layout.mode == "full":
        if layout.page_panel is not None:
            bays.append(BayRevealSpec(layout.page_panel, 0.62, 0.84, 0.50, 0.34, pal.CYAN, mode="split_h"))
        bays.extend(
            (
                BayRevealSpec(layout.qa_panel, 0.86, 0.72, 0.54, 0.38, pal.BLUE),
                BayRevealSpec(layout.proof_panel, 0.94, 0.72, 0.54, 0.40, pal.MAGENTA),
                BayRevealSpec(layout.checks_panel, 1.06, 0.68, 0.54, 0.38, pal.TEAL),
            )
        )
        if layout.judge_panel is not None:
            bays.append(BayRevealSpec(layout.judge_panel, 1.10, 0.68, 0.54, 0.38, pal.LILAC, flip_start=True))
    elif layout.mode == "compact":
        if layout.page_panel is not None:
            bays.append(BayRevealSpec(layout.page_panel, 0.70, 0.88, 0.54, 0.42, pal.CYAN, mode="split_h"))
        bays.extend(
            (
                BayRevealSpec(layout.qa_panel, 0.88, 0.72, 0.54, 0.38, pal.BLUE),
                BayRevealSpec(layout.proof_panel, 0.96, 0.72, 0.54, 0.40, pal.MAGENTA),
                BayRevealSpec(layout.checks_panel, 1.08, 0.68, 0.54, 0.38, pal.TEAL),
            )
        )
        if layout.judge_panel is not None:
            bays.append(BayRevealSpec(layout.judge_panel, 1.12, 0.68, 0.54, 0.38, pal.LILAC, flip_start=True))
    else:
        bays.extend(
            (
                BayRevealSpec(layout.qa_panel, 0.78, 0.74, 0.54, 0.38, pal.BLUE),
                BayRevealSpec(layout.proof_panel, 0.90, 0.72, 0.54, 0.40, pal.MAGENTA),
                BayRevealSpec(layout.checks_panel, 1.02, 0.68, 0.54, 0.38, pal.TEAL),
            )
        )
    bays.append(
        BayRevealSpec(layout.lineage_panel, 0.96, 0.84, 0.50, 0.42, pal.CYAN, mode="split_h", reveal="rows")
    )
    return tuple(bays)


def _opening_retracts(banner: Rect) -> tuple[RetractSpec, ...]:
    bx, by, bw, bh = banner
    if bh < _MIN_SPLIT_BANNER_H:
        return (RetractSpec(banner, 0.00, 0.36, "top", pal.GOLD, pal.CYAN),)
    top_h = max(1, round(bh * _BANNER_SPLIT_FRAC))
    bot_h = max(1, bh - top_h)
    return (
        RetractSpec((bx, by, bw, top_h), 0.00, 0.34, "top", pal.GOLD, pal.CYAN),
        RetractSpec((bx, by + top_h, bw, bot_h), 0.02, 0.36, "bottom", pal.BLUE, pal.LILAC),
    )


def _opening_tile_cascade(banner: Rect, tuner: Rect) -> TileCascadeSpec:
    bx, by, bw, bh = banner
    tx, ty, tw, _ = tuner
    src_y = by + bh * _BANNER_WORD_Y_FRAC
    dst_y = float(ty + _OPEN_TUNER_STATION_ROW)
    station_span = max(1.0, float(tw) - _OPEN_TUNER_INSET_SPAN)
    items: list[TileItem] = []
    for idx in range(STAGE_COUNT):
        frac = idx / _STAGE_LAST
        src_x = bx + bw * (_BANNER_WORD_X0_FRAC + _BANNER_WORD_X_SPAN * frac)
        dst_x = tx + _OPEN_TUNER_INSET_L + frac * station_span
        mid_y = min(src_y, dst_y) - 1.5
        ctrl1 = (src_x + (dst_x - src_x) * 0.28, (src_y + dst_y) * 0.52)
        ctrl2 = (dst_x - (dst_x - src_x) * 0.22, mid_y + 2.2)
        items.append(
            TileItem(
                src=(src_x, src_y),
                ctrl1=ctrl1,
                ctrl2=ctrl2,
                dst=(dst_x, dst_y),
                colour=TILE_17_COLS[idx],
                start=_OPEN_TILE_T0 + frac * _OPEN_TILE_STAGGER,
                duration=_OPEN_TILE_DUR,
                width=_OPEN_TILE_W,
                has_diamond=idx in _TILE_DIAMOND_IDS,
            )
        )
    return TileCascadeSpec(
        name="opening_wordmark_to_tuner",
        tiles=tuple(items),
        arrive_frac=_OPEN_TILE_ARRIVE,
        mirror_mode="none",
    )


def _opening_organs(banner: Rect, layout: CassetteLayout) -> tuple[OrganGlideSpec, ...]:
    bx, by, bw, bh = banner
    reel_y = by + round(bh * _BANNER_REEL_Y_FRAC)
    reel_l_x = bx + round(bw * _BANNER_REEL_L_FRAC)
    reel_r_x = bx + max(0, round(bw * _BANNER_REEL_R_FRAC) - _REEL_MARKER_W)
    vu_w = max(_MIN_VU_MORPH_W, round(bw * _BANNER_VU_W_FRAC))
    vu_x = bx + max(0, (bw - vu_w) // 2)
    vu_y = by + round(bh * _BANNER_VU_Y_FRAC)
    return (
        OrganGlideSpec(
            name="reel_l",
            src_rect=(reel_l_x, reel_y, _REEL_MARKER_W, 1),
            dst_rect=layout.reel_l,
            start=_OPEN_REEL_T0,
            length=_OPEN_REEL_LEN,
            accent=pal.ORANGE,
            kind="reel_marker",
            arc_y=-1.2,
            framed_marker=True,
        ),
        OrganGlideSpec(
            name="reel_r",
            src_rect=(reel_r_x, reel_y, _REEL_MARKER_W, 1),
            dst_rect=layout.reel_r,
            start=_OPEN_REEL_T0,
            length=_OPEN_REEL_LEN,
            accent=pal.ORANGE,
            kind="reel_marker",
            arc_y=-1.2,
            framed_marker=True,
        ),
        OrganGlideSpec(
            name="fft_win",
            src_rect=(vu_x, vu_y, vu_w, _BANNER_VU_H),
            dst_rect=layout.fft_win,
            start=_OPEN_VU_T0,
            length=_OPEN_VU_LEN,
            accent=pal.TEAL,
            kind="rect_morph",
            arc_y=-0.8,
            interior_bars=True,
        ),
    )


def _opening_bays(layout: CassetteLayout) -> tuple[BayRevealSpec, ...]:
    bays: list[BayRevealSpec] = [
        BayRevealSpec(layout.header, 0.04, 0.34, 0.0, 0.0, pal.CYAN),
        BayRevealSpec(layout.tuner, 0.10, 0.52, 0.52, 0.32, pal.CYAN, mode="split_h"),
        BayRevealSpec(layout.deck, 0.14, 0.56, 0.50, 0.30, pal.LILAC, mode="split_h"),
        BayRevealSpec(layout.manifest, 0.42, 0.52, 0.52, 0.38, pal.BLUE),
        BayRevealSpec(layout.levels, 0.44, 0.52, 0.52, 0.38, pal.CYAN, flip_start=True),
        BayRevealSpec(layout.live_page, 0.54, 0.54, 0.52, 0.40, pal.GOLD, mode="split_h"),
        BayRevealSpec(layout.jcard, 0.58, 0.56, 0.52, 0.42, pal.LILAC, reveal="rows"),
        BayRevealSpec(layout.ticker, 0.64, 0.54, 0.50, 0.40, pal.BLUE, flip_start=True, reveal="rows"),
        BayRevealSpec(layout.lcd, 0.68, 0.48, 0.52, 0.40, pal.GOLD),
    ]
    for idx, key_rect in enumerate(layout.transport):
        accent = pal.CYAN if idx == 0 else pal.BLUE
        start = _OPEN_TRANSPORT_T0 + idx * _OPEN_TRANSPORT_STAGGER
        bays.append(BayRevealSpec(key_rect, start, _OPEN_TRANSPORT_LEN, 0.50, 0.36, accent, mode="split_h"))
    bays.append(BayRevealSpec(layout.progress, 0.76, 0.46, 0.48, 0.36, pal.TEAL, mode="split_h"))
    bays.append(BayRevealSpec(layout.status, 0.66, 0.44, 0.0, 0.0, pal.BLUE))
    return tuple(bays)


def opening_to_cassette_plan(width: int, height: int, *, banner_rect: Rect) -> TransitionPlan:
    """Build the Act 1 Boss Cabinet to Act 3 Cassette Deck choreography plan."""
    layout = build_cassette_layout(width, height)
    clamped_banner = _clamp_rect(banner_rect, layout.width, layout.height)
    deck_x, deck_y, deck_w, _ = layout.deck
    bridge = BridgeSpec(
        row=deck_y,
        col_start=deck_x,
        col_end=deck_x + deck_w - 1,
        start=_OPEN_BRIDGE_T0,
        length=_OPEN_BRIDGE_LEN,
        grow_frac=_OPEN_BRIDGE_GROW,
    )
    return TransitionPlan(
        name="Opening to Cassette",
        duration=OPENING_TO_CASSETTE_DURATION,
        width=layout.width,
        height=layout.height,
        retracts=_opening_retracts(clamped_banner),
        bridge=bridge,
        cascades=(_opening_tile_cascade(clamped_banner, layout.tuner),),
        organs=_opening_organs(clamped_banner, layout),
        bays=_opening_bays(layout),
        void_length=0.0,
        chrome_rows=(),
    )


def _cassette_retracts_for(cas: CassetteLayout) -> tuple[RetractSpec, ...]:
    retracts: list[RetractSpec] = [
        RetractSpec(cas.tuner, 0.00, 0.32, "top", pal.CYAN, pal.BLUE),
        RetractSpec(cas.manifest, 0.02, 0.36, "left", pal.BLUE, pal.CYAN),
        RetractSpec(cas.jcard, 0.04, 0.40, "left", pal.GOLD, pal.CORAL),
        RetractSpec(cas.deck, 0.03, 0.38, "top", pal.LILAC, pal.BLUE),
        RetractSpec(cas.lcd, 0.04, 0.34, "bottom", pal.GOLD, pal.ORANGE),
    ]
    if cas.transport:
        first_x, first_y, _, first_h = cas.transport[0]
        last_x, _, last_w, _ = cas.transport[-1]
        strip_rect = (first_x, first_y, last_x + last_w - first_x, first_h)
        retracts.append(RetractSpec(strip_rect, 0.05, 0.34, "bottom", pal.BLUE, pal.CYAN))
    retracts.extend(
        (
            RetractSpec(cas.progress, 0.04, 0.36, "bottom", pal.TEAL, pal.CYAN),
            RetractSpec(cas.levels, 0.02, 0.36, "right", pal.MAGENTA, pal.CYAN),
            RetractSpec(cas.live_page, 0.03, 0.42, "right", pal.GOLD, pal.CYAN),
            RetractSpec(cas.ticker, 0.05, 0.42, "right", pal.LILAC, pal.CYAN),
        )
    )
    return tuple(retracts)


def _jcard_to_crown_cascade(jcard: Rect, show: DeckLayout) -> TileCascadeSpec:
    jx, jy, jw, jh = jcard
    sx = show.width / _REF_W
    sy = show.height / _REF_H
    rail_origin, step_c, tile_w = _rail_metrics(show.crown_rail)
    max_y = float(min(show.height - 2, jy + jh - 2))
    items: list[TileItem] = []
    for idx in range(STAGE_COUNT):
        frac = idx / _STAGE_LAST
        row_off = _JCARD_SIDE_A_OFFSET + idx if idx < _J_SIDE_A else _JCARD_SIDE_B_OFFSET + (idx - _J_SIDE_A)
        src_x = jx + min(10.0, jw * 0.28) + frac * min(14.0, jw * 0.36)
        src_y = min(max_y, float(jy + row_off))
        dst_x = rail_origin + idx * step_c + tile_w * 0.5
        dst_y = float(show.tile_row)
        ctrl1 = (src_x + (18.0 + frac * 12.0) * sx, src_y - 8.5 * sy)
        ctrl2 = (dst_x - (14.0 - frac * 6.0) * sx, (10.5 + 12.0 * frac) * sy)
        items.append(
            TileItem(
                src=(src_x, src_y),
                ctrl1=ctrl1,
                ctrl2=ctrl2,
                dst=(dst_x, dst_y),
                colour=TILE_17_COLS[idx],
                start=_TILE_T0 + frac * _TILE_STAGGER,
                duration=_TILE_DUR,
                width=tile_w,
                has_diamond=idx in _TILE_DIAMOND_IDS,
            )
        )
    return TileCascadeSpec(name="jcard_to_crown_rail", tiles=tuple(items), mirror_mode="crown")


def _ticker_to_lineage_cascade(ticker: Rect, show: DeckLayout) -> TileCascadeSpec:
    tx, ty, tw, th = ticker
    sx = show.width / _REF_W
    sy = show.height / _REF_H
    span_h = max(1.0, float(th - 4))
    max_y = float(min(show.height - 2, ty + th - 2))
    items: list[TileItem] = []
    for idx in range(HOP_COUNT):
        frac = idx / _HOP_LAST
        hop_col = pal.CASCADE_HOP_COLORS[idx]
        dst_y = float(show.lineage_rows[idx])
        base_y = ty + 2.0 + frac * span_h
        for sub in (0, 1):
            src_x = min(float(tx + tw - 2), tx + min(9.0, tw * 0.25) + sub * 2.2)
            src_y = min(max_y, base_y + float(sub))
            dst_x = float(show.lineage_x + sub * 4)
            arch_drop = (3.4 + frac * 1.2 + sub * 1.2) * sy
            ctrl1 = ((98.0 - frac * 5.0) * sx, src_y - (3.6 - sub * 1.4) * sy)
            ctrl2 = ((44.0 + frac * 7.0) * sx, dst_y - arch_drop)
            tile_col = hop_col if sub == 0 else pal.mix(hop_col, pal.ICE, 0.28)
            items.append(
                TileItem(
                    src=(src_x, src_y),
                    ctrl1=ctrl1,
                    ctrl2=ctrl2,
                    dst=(dst_x, dst_y),
                    colour=tile_col,
                    start=_HOP_T0 + frac * _HOP_STAGGER + sub * _HOP_SUB_DELAY,
                    duration=_HOP_DUR,
                    width=3 if sub == 0 else 2,
                    has_wake=sub == 0,
                    has_diamond=sub == 0,
                    diamond_offset=(-2, 0),
                    alpha_gain=_HOP_ALPHA_GAIN,
                )
            )
    return TileCascadeSpec(
        name="ticker_to_lineage",
        tiles=tuple(items),
        arrive_frac=1.0,
        wake_end=1.0,
        wake_span=_HOP_WAKE_SPAN,
        wake_pow=_HOP_WAKE_POW,
        wake_slate_mix=_HOP_WAKE_SLATE,
        wake_gain=_HOP_WAKE_GAIN,
        wake_glyph="─",
        fade_in=_HOP_FADE_IN,
        fade_out_start=_HOP_FADE_OUT_START,
        fade_out_len=_HOP_FADE_OUT_LEN,
        diamond_lo=_HOP_DIAMOND_LO,
        diamond_hi=_HOP_DIAMOND_HI,
        diamond_fg_gain=_HOP_DIAMOND_FG,
        diamond_bg_gain=_HOP_DIAMOND_BG,
        mirror_mode="src_and_ctrls",
    )


def _cassette_to_show_organs(cas: CassetteLayout, show: DeckLayout) -> tuple[OrganGlideSpec, ...]:
    organs: list[OrganGlideSpec] = []
    if show.crown_fft is not None:
        organs.append(
            OrganGlideSpec(
                name="fft_win_to_crown",
                src_rect=cas.fft_win,
                dst_rect=show.crown_fft,
                start=0.16,
                length=0.62,
                accent=pal.TEAL,
                kind="rect_morph",
                arc_y=-1.5,
                persist_dst=True,
                interior_bars=True,
            )
        )
    if show.crown_lcd is not None:
        organs.append(
            OrganGlideSpec(
                name="lcd_to_crown",
                src_rect=cas.lcd,
                dst_rect=show.crown_lcd,
                start=0.20,
                length=0.60,
                accent=pal.GOLD,
                kind="rect_morph",
                arc_y=-2.0,
                persist_dst=True,
            )
        )
    if show.crown_reels is not None:
        rx, ry, rw, _ = show.crown_reels
        reel_dst_y = ry + 1
        src_l_cy = cas.reel_l[1] + (cas.reel_l[3] - 1) * 0.5
        src_r_cy = cas.reel_r[1] + (cas.reel_r[3] - 1) * 0.5
        arc_l = (float(reel_dst_y) - src_l_cy) / math.pi
        arc_r = (float(reel_dst_y) - src_r_cy) / math.pi
        organs.extend(
            (
                OrganGlideSpec(
                    name="crown_reels_lock",
                    src_rect=cas.deck,
                    dst_rect=show.crown_reels,
                    start=_C2S_CROWN_REELS_T0,
                    length=_C2S_CROWN_REELS_LEN,
                    accent=pal.ORANGE,
                    kind="crown_lock",
                ),
                OrganGlideSpec(
                    name="reel_l_to_crown",
                    src_rect=cas.reel_l,
                    dst_rect=(rx, reel_dst_y, _REEL_MARKER_W, 1),
                    start=_REELS_T0,
                    length=_C2S_REELS_LEN,
                    accent=pal.ORANGE,
                    kind="reel_marker",
                    arc_y=arc_l,
                    framed_marker=True,
                ),
                OrganGlideSpec(
                    name="reel_r_to_crown",
                    src_rect=cas.reel_r,
                    dst_rect=(max(rx, rx + rw - _REEL_MARKER_W), reel_dst_y, _REEL_MARKER_W, 1),
                    start=_REELS_T0,
                    length=_C2S_REELS_LEN,
                    accent=pal.ORANGE,
                    kind="reel_marker",
                    arc_y=arc_r,
                    framed_marker=True,
                ),
            )
        )
    if show.page_panel is not None:
        organs.append(
            OrganGlideSpec(
                name="live_page_to_show",
                src_rect=cas.live_page,
                dst_rect=show.page_panel,
                start=0.26,
                length=0.64,
                accent=pal.CYAN,
                kind="rect_morph",
                arc_y=-0.6,
            )
        )
    return tuple(organs)


def cassette_to_show_plan(width: int, height: int) -> TransitionPlan:
    """Build the Act 3 Cassette Deck to Act 4 Grand Signal Deck Show choreography plan."""
    cas = build_cassette_layout(width, height)
    show = build_layout(width, height)
    rail_x, _, rail_w, _ = show.crown_rail
    bridge = BridgeSpec(
        row=show.bridge_row,
        col_start=rail_x,
        col_end=rail_x + rail_w,
        start=_BRIDGE_T0,
        length=_BRIDGE_LEN,
    )
    void_max = _VOID_FULL_MAX_COL if show.width >= FULL_MIN_W else None
    return TransitionPlan(
        name="Cassette to Show",
        duration=CASSETTE_TO_SHOW_DURATION,
        width=show.width,
        height=show.height,
        retracts=_cassette_retracts_for(cas),
        bridge=bridge,
        cascades=(
            _jcard_to_crown_cascade(cas.jcard, show),
            _ticker_to_lineage_cascade(cas.ticker, show),
        ),
        organs=_cassette_to_show_organs(cas, show),
        bays=_show_bays_for(show),
        conduits=show.conduits,
        void_max_col=void_max,
    )


def _ledger_crown_cascade(layout: DeckLayout) -> TileCascadeSpec:
    sx = layout.width / _REF_W
    sy = layout.height / _REF_H
    rail_origin, step_c, tile_w = _rail_metrics(layout.crown_rail)
    j_rows = [(_J_TRACK_A0 + i) * sy for i in range(_J_SIDE_A)] + [
        (_J_TRACK_B0 + i) * sy for i in range(_J_SIDE_B)
    ]
    items: list[TileItem] = []
    for idx in range(STAGE_COUNT):
        frac = idx / _STAGE_LAST
        src_x = (10.0 + frac * 14.0) * sx
        src_y = min(layout.height - 2.0, j_rows[idx])
        dst_x = rail_origin + idx * step_c + tile_w * 0.5
        dst_y = float(layout.tile_row)
        ctrl1 = (src_x + (18.0 + frac * 12.0) * sx, src_y - 8.5 * sy)
        ctrl2 = (dst_x - (14.0 - frac * 6.0) * sx, (10.5 + 12.0 * frac) * sy)
        items.append(
            TileItem(
                src=(src_x, src_y),
                ctrl1=ctrl1,
                ctrl2=ctrl2,
                dst=(dst_x, dst_y),
                colour=TILE_17_COLS[idx],
                start=_TILE_T0 + frac * _TILE_STAGGER,
                duration=_TILE_DUR,
                width=tile_w,
                has_diamond=idx in _TILE_DIAMOND_IDS,
            )
        )
    return TileCascadeSpec(name="ledger_crown", tiles=tuple(items), mirror_mode="crown")


def _ledger_lineage_cascade(layout: DeckLayout) -> TileCascadeSpec:
    sx = layout.width / _REF_W
    sy = layout.height / _REF_H
    items: list[TileItem] = []
    for idx in range(HOP_COUNT):
        frac = idx / _HOP_LAST
        hop_col = pal.CASCADE_HOP_COLORS[idx]
        dst_y = float(layout.lineage_rows[idx])
        r_a, r_b = _HOP_SRC_ROWS[idx]
        for sub, raw_y in enumerate((r_a, r_b)):
            src_x = (131.6 + sub * 2.2) * sx
            src_y = min(layout.height - 2.0, raw_y * sy)
            dst_x = float(layout.lineage_x + sub * 4)
            arch_drop = (3.4 + frac * 1.2 + sub * 1.2) * sy
            ctrl1 = ((98.0 - frac * 5.0) * sx, src_y - (3.6 - sub * 1.4) * sy)
            ctrl2 = ((44.0 + frac * 7.0) * sx, dst_y - arch_drop)
            tile_col = hop_col if sub == 0 else pal.mix(hop_col, pal.ICE, 0.28)
            items.append(
                TileItem(
                    src=(src_x, src_y),
                    ctrl1=ctrl1,
                    ctrl2=ctrl2,
                    dst=(dst_x, dst_y),
                    colour=tile_col,
                    start=_HOP_T0 + frac * _HOP_STAGGER + sub * _HOP_SUB_DELAY,
                    duration=_HOP_DUR,
                    width=3 if sub == 0 else 2,
                    has_wake=sub == 0,
                    has_diamond=sub == 0,
                    diamond_offset=(-2, 0),
                    alpha_gain=_HOP_ALPHA_GAIN,
                )
            )
    return TileCascadeSpec(
        name="ledger_lineage",
        tiles=tuple(items),
        arrive_frac=1.0,
        wake_end=1.0,
        wake_span=_HOP_WAKE_SPAN,
        wake_pow=_HOP_WAKE_POW,
        wake_slate_mix=_HOP_WAKE_SLATE,
        wake_gain=_HOP_WAKE_GAIN,
        wake_glyph="─",
        fade_in=_HOP_FADE_IN,
        fade_out_start=_HOP_FADE_OUT_START,
        fade_out_len=_HOP_FADE_OUT_LEN,
        diamond_lo=_HOP_DIAMOND_LO,
        diamond_hi=_HOP_DIAMOND_HI,
        diamond_fg_gain=_HOP_DIAMOND_FG,
        diamond_bg_gain=_HOP_DIAMOND_BG,
        mirror_mode="src_and_ctrls",
    )


def _ledger_organs(layout: DeckLayout) -> tuple[OrganGlideSpec, ...]:
    if not layout.has_crown or layout.crown is None:
        return ()
    organs: list[OrganGlideSpec] = []
    for name, rect, accent in (
        ("crown_fft", layout.crown_fft, pal.TEAL),
        ("crown_lcd", layout.crown_lcd, pal.GOLD),
        ("crown_reels", layout.crown_reels, pal.ORANGE),
    ):
        if rect is not None:
            organs.append(
                OrganGlideSpec(
                    name=name,
                    src_rect=rect,
                    dst_rect=rect,
                    start=_CROWN_ORGANS_T0,
                    length=_CROWN_ORGANS_LEN,
                    accent=accent,
                    kind="crown_lock",
                )
            )
    if layout.crown_reels is not None:
        rx, ry, rw, _ = layout.crown_reels
        src_y = round(layout.height * 0.45)
        src_lx = round(layout.width * 0.35)
        src_rx = round(layout.width * 0.65)
        organs.extend(
            (
                OrganGlideSpec(
                    name="reel_l",
                    src_rect=(src_lx, src_y, 1, 1),
                    dst_rect=(rx + 1, ry + 1, 1, 1),
                    start=_REELS_T0,
                    length=_REELS_LEN,
                    accent=pal.ORANGE,
                    kind="reel_marker",
                    arc_y=-2.0,
                    mirror_src_x=True,
                ),
                OrganGlideSpec(
                    name="reel_r",
                    src_rect=(src_rx, src_y, 1, 1),
                    dst_rect=(min(layout.width - 2, rx + rw - 2), ry + 1, 1, 1),
                    start=_REELS_T0,
                    length=_REELS_LEN,
                    accent=pal.ORANGE,
                    kind="reel_marker",
                    arc_y=-1.4,
                    mirror_src_x=True,
                ),
            )
        )
    return tuple(organs)


def _ledger_cascade_plan(width: int, height: int) -> TransitionPlan:
    layout = build_layout(width, height)
    rail_x, _, rail_w, _ = layout.crown_rail
    bridge = BridgeSpec(
        row=layout.bridge_row,
        col_start=rail_x,
        col_end=rail_x + rail_w,
        start=_BRIDGE_T0,
        length=_BRIDGE_LEN,
    )
    void_max = _VOID_FULL_MAX_COL if layout.width >= FULL_MIN_W else None
    return TransitionPlan(
        name=TRANSITION_NAME,
        duration=CASCADE_DURATION,
        width=layout.width,
        height=layout.height,
        retracts=_show_retracts_for(layout),
        bridge=bridge,
        cascades=(_ledger_crown_cascade(layout), _ledger_lineage_cascade(layout)),
        organs=_ledger_organs(layout),
        bays=_show_bays_for(layout),
        conduits=layout.conduits,
        void_max_col=void_max,
    )


def run_transition(
    old: cv.DeckCanvas | None,
    new: cv.DeckCanvas,
    progress: float,
    plan: TransitionPlan,
    *,
    ltr: bool = True,
) -> cv.DeckCanvas:
    """Render one CJK-safe frame of `plan` from `old` to `new` at normalized `progress` in `[0, 1]`.

    Clamps `progress` safely, returns an exact copy of `old` (or blank `pal.BG` when `old is None`)
    at `progress <= 0.0`, returns an exact copy of `new` at `progress >= 1.0`, and never mutates
    either input canvas.
    """
    width, height = new.width, new.height
    has_old = old is not None and old.width == width and old.height == height
    src_old = old if has_old and old is not None else cv.DeckCanvas(width, height, fill_bg=pal.BG)
    clamped = 0.0 if math.isnan(progress) else cv.clamp(progress)
    if clamped <= 0.0:
        return _clone_canvas(src_old)
    if clamped >= 1.0:
        return _clone_canvas(new)

    tau = clamped * max(0.0, plan.duration)
    out = cv.DeckCanvas(width, height, fill_bg=pal.BG)

    _paint_void_ticks(out, plan, tau)
    if has_old:
        for retract in plan.retracts:
            _retract_quiet(out, src_old, retract, tau, ltr=ltr)

    for bay in plan.bays:
        _materialize_bay(out, new, bay, tau)

    for organ in plan.organs:
        _paint_organ_glide(out, new, organ, tau, ltr=ltr)

    if plan.bridge is not None:
        _paint_spectrum_bridge(out, plan.bridge, tau)

    for cascade in plan.cascades:
        _paint_tile_cascade(out, cascade, tau, ltr=ltr)

    _paint_conduits(out, plan, tau)
    _paint_chrome_calm_void(out, src_old if has_old else None, new, plan, tau)
    return out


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
    if progress >= 1.0:
        return new
    plan = _ledger_cascade_plan(new.width, new.height)
    return run_transition(old, new, progress, plan, ltr=ltr)


__all__ = [
    "BROWSE_CASCADE_DURATION",
    "CASCADE_DURATION",
    "CASSETTE_TO_SHOW_DURATION",
    "OPENING_TO_CASSETTE_DURATION",
    "OPEN_CASCADE_DURATION",
    "TILE_17_COLS",
    "TRANSITION_NAME",
    "BayRevealSpec",
    "BridgeSpec",
    "OrganGlideSpec",
    "RetractSpec",
    "TileCascadeSpec",
    "TileItem",
    "TransitionPlan",
    "cassette_to_show_plan",
    "ledger_tile_cascade",
    "opening_to_cassette_plan",
    "run_transition",
]
