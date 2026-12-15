"""Data-driven Signal Deck choreography plans and CJK-safe transition renderer."""

from __future__ import annotations

import functools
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
from chaos_to_model.cli.deck.cassette_model import (
    CASSETTE_MIN_H,
    CASSETTE_MIN_W,
    CassetteLayout,
    build_cassette_layout,
)
from chaos_to_model.cli.deck.fft_engine import (
    eval_fft_at,
    fft_bar_color,
    resample_fft_area,
)
from chaos_to_model.cli.deck.palette import TILE_17_COLS

TRANSITION_NAME = "Ledger Tile Cascade"
CASCADE_DURATION = 1.85
OPEN_CASCADE_DURATION = 0.38
BROWSE_CASCADE_DURATION = 0.0
OPENING_TO_CASSETTE_DURATION = 1.25
CASSETTE_TO_SHOW_DURATION = 0.55
PROVENANCE_SEAL_DURATION = 1.25

type Edge = Literal["top", "bottom", "left", "right"]
type TraceMode = Literal["split_h", "opposite", "cw"]
type RevealMode = Literal["calm_fade", "rows"]
type OrganKind = Literal["rect_morph", "reel_marker", "crown_lock", "fft_glide", "lcd_glide"]
type MirrorMode = Literal["none", "src_and_ctrls", "crown"]
type TransitionKind = Literal["cascade", "opening_to_cassette", "provenance_seal"]
type VerifySource = Literal["show", "cassette"]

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
_OPEN_CAB_MARGIN = 2
_OPEN_BULKHEAD_ROW_OFF = 11
_OPEN_REEL_ROW_OFF = 14
_OPEN_REEL_L_OFF = 15
_OPEN_REEL_R_OFF = 18
_OPEN_BEZEL_MIN_W = 44
_OPEN_BEZEL_ARM_START = 0.04
_OPEN_BEZEL_ARM_END = 0.38
_OPEN_POST_ROLL_LEN = 0.16
_OPEN_POST_FALLBACK_ROWS = 14
_OPEN_CMD_FADE_LEN = 0.14
_OPEN_LIFT_T0 = 0.12
_OPEN_LIFT_LEN = 0.16
_OPEN_BAY_FADE_T0 = 0.24
_OPEN_BAY_FADE_LEN = 0.12
_OPEN_DECK_UNFOLD_T0 = 0.26
_OPEN_DECK_UNFOLD_LEN = 0.26
_OPEN_DECK_MIN_VIS_H = 6
_OPEN_DECK_SHIFT_MAX = 5
_OPEN_DECK_ORBIT_T0 = 0.50
_OPEN_DECK_ORBIT_LEN = 0.16
_OPEN_WIPE_T0 = 0.42
_OPEN_WIPE_LEN = 0.15
_OPEN_TILES_IN_T0 = 0.48
_OPEN_TILES_IN_LEN = 0.06
_OPEN_TILES_OUT_T0 = 0.62
_OPEN_TILES_OUT_LEN = 0.10
_OPEN_BULK_IN_T0 = 0.08
_OPEN_BULK_IN_LEN = 0.08
_OPEN_BULK_OUT_T0 = 0.48
_OPEN_BULK_OUT_LEN = 0.10
_OPEN_TENSION_T0 = 0.24
_OPEN_TENSION_PEAK = 0.36
_OPEN_TENSION_END = 0.50
_OPEN_HDR_T0 = 0.38
_OPEN_HDR_LEN = 0.16
_OPEN_WORD_ROW_OFF = 3
_OPEN_WORD_ROWS = 7
_OPEN_WORD_X_INSET = 4
_OPEN_STAGE_TILE_STEP = 4
_OPEN_SIDE_B_GAP = 2
_OPEN_SIDE_A_COUNT = 13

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
_FFT_GLIDE_BASE_T = 38.20
_FFT_GLIDE_ACTIVITY = 0.85
_FFT_BAR_MIN_REM = 0.05
_FFT_FRAME_MIN_A = 0.02
_FFT_FRAME_MIN_Y = 2
_LCD_MORPH_SPLIT = 0.46
_LCD_FLY_MIN_A = 0.03
_LCD_FRAME_MIN_Y = 3
_LCD_FRAME_H = 5
_LCD_GLYPHS = frozenset("┏━┓┃┗┛┣┫╸╻╹\u2571▄")
_REEL_TETHER_MIN_GAP = 4
_BRIDGE_KEEP_LEGEND_TAU = 1.02
_SKIP_SNAP_MIN_FK = 0.06
_TOP_BORDER_GLYPHS = frozenset(("─", "╭", "╮"))
_BEZEL_KEEP_GLYPHS = frozenset(("─", "┴"))

_VERIFY_FULL_MIN_W = 120
_VERIFY_FULL_MIN_H = 30
_VERIFY_SPACER_MIN_H = 36
_VERIFY_TALL_BODY_MIN_H = 38
_VERIFY_FULL_PROOF_MIN_BODY_H = 34
_VERIFY_FULL_PROOF_H = 15
_VERIFY_COMPACT_PROOF_MIN_H = 12
_VERIFY_COMPACT_PROOF_MAX_H = 14
_VERIFY_LEFT_MIN_W = 56
_VERIFY_LEFT_MAX_W = 74
_VERIFY_LEFT_PCT = 48
_VERIFY_PCT_BASE = 100
_VERIFY_ARTIFACT_COUNT = 11
_VERIFY_CREST_FULL_MIN_W = 34
_VERIFY_CREST_FULL_MIN_H = 6
_VERIFY_CREST_COMPACT_MIN_W = 24
_VERIFY_BULK_START = 0.18
_VERIFY_BULK_LEN = 0.50
_VERIFY_BULK_HEAVY_MIN = 0.56
_VERIFY_BULK_NODE_MIN = 0.20
_VERIFY_MORPH_START = 0.26
_VERIFY_MORPH_LEN = 0.28
_VERIFY_REELS_START = 0.26
_VERIFY_REELS_LEN = 0.48
_VERIFY_SEAL_START = 0.44
_VERIFY_SEAL_LEN = 0.30
_VERIFY_REEL_SPIN_STOP = 0.80
_VERIFY_TILE_MIN_ALPHA = 0.06
_VERIFY_STAGE_CUT = 0.94
_VERIFY_STAGE_SPLIT = 9
_VERIFY_STAGE_DIAMOND_LO = 0.10
_VERIFY_STAGE_DIAMOND_HI = 0.64
_VERIFY_DIAMOND_MIN_Y = 2
_VERIFY_HOP_DIAMOND_LO = 0.08
_VERIFY_HOP_DIAMOND_HI = 0.88
_VERIFY_ART_CUT = 0.96
_VERIFY_ART_DIAMOND_LO = 0.12
_VERIFY_ART_DIAMOND_HI = 0.84
_VERIFY_TETHER_THIN_MIN = 0.45
_VERIFY_GUTTER_END = 0.06
_VERIFY_TILE_17_COLS: tuple[int, ...] = (
    0xD8B47C,
    0xD0BA7D,
    0xC8C07E,
    0xC0C67E,
    0xB8CB7F,
    0xAFCE81,
    0xA7D082,
    0x9ED284,
    0x96D486,
    0x8ED594,
    0x86D5A2,
    0x7ED6B0,
    0x76D6BE,
    0x78D2CA,
    0x79CFD5,
    0x7BCBE0,
    0x7CC8EB,
)
_VERIFY_ARTIFACT_COLS: tuple[int, ...] = (
    pal.CYAN,
    pal.LILAC,
    pal.NEON,
    pal.BLUE,
    pal.TEAL,
    pal.GOLD,
    pal.ICE,
    pal.ICE,
    pal.BODY,
    pal.BODY,
    pal.GREEN,
)
_VERIFY_BULK_STOPS: tuple[int, ...] = (pal.GREEN, pal.TEAL, pal.CYAN, pal.BLUE)
_VERIFY_MORPH_STOPS: tuple[int, ...] = (pal.CYAN, pal.BLUE, pal.LILAC)


@dataclass(frozen=True, slots=True)
class _TraceStyle:
    accent: int
    mode: TraceMode
    alpha: float = 1.0
    flip_start: bool = False
    spark: bool = True
    skip_snap: cv.DeckCanvas | None = None
    top_row: int = -1
    skip_row: int = -1


@dataclass(frozen=True, slots=True)
class _VerifyTargetGeom:
    is_full: bool
    left: Rect
    stages: Rect | None
    proof: Rect
    tree: Rect
    sep_x: int
    lock_y: int
    body_y: int
    body_h: int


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
    skip_row4_while_bridge: bool = False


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
    opening_banner: Rect | None = None
    kind: TransitionKind = "cascade"
    verify_source: VerifySource = "show"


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
        if cx < 0 or cx >= out.width or cy < 0 or cy >= out.height or cy == style.skip_row:
            continue
        q = cy * out.width + cx
        if style.skip_snap is not None and cy == style.top_row:
            snap_ch = style.skip_snap.ch[cy * style.skip_snap.width + cx]
            if snap_ch not in _TOP_BORDER_GLYPHS:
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
            fg = (
                pal.mix(out.fg[q], pal.SLATE, style.alpha * 0.85)
                if (style.skip_snap is not None and out.ch[q] == glyph)
                else body_col
            )
            out.put(cx, cy, glyph, fg, pal.KEEP, bold=False)


def _trace_box(out: cv.DeckCanvas, rect: Rect, k: float, style: _TraceStyle) -> None:
    _, _, rw, rh = rect
    if rw < _MIN_BOX_DIM or rh < _MIN_BOX_DIM or k <= _TRACE_EPS or style.alpha <= _ALPHA_EPS:
        return
    ring = _perimeter_cells(rect)
    total = len(ring)

    if style.mode == "cw":
        _draw_trace_stroke(out, ring, k, style)
        return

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


def _fill_bay_interior(out: cv.DeckCanvas, new: cv.DeckCanvas, spec: BayRevealSpec, k: float) -> float:
    if spec.trace_only:
        return 0.0
    fk = cv.smooth(cv.span(k, spec.fill_start, max(_TRACE_EPS, 1.0 - spec.fill_start)))
    if fk <= _ALPHA_EPS:
        return 0.0
    if spec.reveal == "rows":
        rx, ry, rw, rh = spec.rect
        for row_off in range(rh):
            rk = cv.smooth(cv.span(fk, (row_off / max(1, rh)) * 0.55, 0.45))
            if rk > _ALPHA_EPS:
                _copy_rect_fade(out, new, (rx, ry + row_off, rw, 1), rk)
        return cv.smooth(cv.span(fk, 0.0, 0.45))
    _copy_rect_fade(out, new, spec.rect, fk)
    return fk


def _materialize_bay(
    out: cv.DeckCanvas,
    new: cv.DeckCanvas,
    spec: BayRevealSpec,
    tau: float,
    *,
    bridge_skip_row: int = -1,
) -> None:
    k = cv.span(tau, spec.start, spec.length)
    if k <= _TRACE_EPS:
        return
    if k >= _ALPHA_OPAQUE:
        if not spec.trace_only:
            _copy_rect_fade(out, new, spec.rect, 1.0)
        return

    top_fk = _fill_bay_interior(out, new, spec, k)
    if spec.trace_end <= 0.0:
        return
    tk = cv.ease_out(cv.span(k, 0.0, spec.trace_end), 2.0)
    border_alpha = 1.0 - cv.smooth(cv.span(k, spec.trace_fade_start, spec.trace_fade_len))
    if tk > _TRACE_EPS and border_alpha > _ALPHA_EPS:
        skip_snap = new if (not spec.trace_only and top_fk > _SKIP_SNAP_MIN_FK) else None
        skip_row = bridge_skip_row if spec.skip_row4_while_bridge else -1
        style = _TraceStyle(
            accent=spec.accent,
            mode=spec.mode,
            alpha=border_alpha,
            flip_start=spec.flip_start,
            spark=tk < _TRACE_SPARK_CUT,
            skip_snap=skip_snap,
            top_row=spec.rect[1],
            skip_row=skip_row,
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


def _reel_marker_state(
    spec: OrganGlideSpec,
    width: int,
    tau: float,
    *,
    ltr: bool,
) -> tuple[int, int, float, float] | None:
    rk = cv.span(tau, spec.start, spec.length)
    if rk <= 0.0 or rk >= 1.0:
        return None
    rm = cv.ease_io(rk)
    env = math.sin(math.pi * rk) ** _REEL_ENV_POW
    sx, sy, sw, sh = spec.src_rect
    dx, dy, dw, dh = spec.dst_rect
    raw_src_x = sx + (sw - 1) * 0.5
    src_x = _mirror_x(raw_src_x, width, ltr=ltr) if spec.mirror_src_x else raw_src_x
    src_y = sy + (sh - 1) * 0.5
    dst_x = dx + (dw - 1) * 0.5
    dst_y = dy + (dh - 1) * 0.5
    cx = round(src_x + (dst_x - src_x) * rm)
    cy = round(src_y + (dst_y - src_y) * rm + math.sin(math.pi * rm) * spec.arc_y)
    return cx, cy, rm, env


def _paint_reel_marker(out: cv.DeckCanvas, spec: OrganGlideSpec, tau: float, *, ltr: bool) -> None:
    state = _reel_marker_state(spec, out.width, tau, ltr=ltr)
    if state is None:
        return
    cx, cy, rm, env = state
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


def _paint_paired_reel_tether(
    out: cv.DeckCanvas,
    organs: tuple[OrganGlideSpec, ...],
    tau: float,
    *,
    ltr: bool,
) -> None:
    reel_l = next((item for item in organs if item.name == "reel_l_to_crown"), None)
    reel_r = next((item for item in organs if item.name == "reel_r_to_crown"), None)
    if reel_l is None or reel_r is None:
        return
    st_l = _reel_marker_state(reel_l, out.width, tau, ltr=ltr)
    st_r = _reel_marker_state(reel_r, out.width, tau, ltr=ltr)
    if st_l is None or st_r is None:
        return
    lx, ly, _rm_l, env_l = st_l
    rx, ry, _rm_r, env_r = st_r
    env = min(env_l, env_r)
    if env <= _LCD_FLY_MIN_A or rx - lx <= _REEL_TETHER_MIN_GAP:
        return
    t_col = pal.mix(pal.BG, pal.SLATE, env * 0.52)
    span_x = max(1, (rx - 2) - (lx + 2))
    for tx in range(lx + 2, rx - 1):
        frac = (tx - (lx + 2)) / span_x
        ty = round(ly + (ry - ly) * frac)
        _put_void_safe(out, tx, ty, _VoidGlyph("─", t_col))


def _paint_rta_fft_bars(
    out: cv.DeckCanvas,
    rect: Rect,
    tau: float,
    *,
    bg: int,
    alpha: float,
) -> None:
    rx, ry, rw, rh = rect
    if rw <= 0 or rh <= 0 or alpha <= _ALPHA_EPS:
        return
    snap = eval_fft_at(_FFT_GLIDE_BASE_T + tau, mode="play", activity=_FFT_GLIDE_ACTIVITY)
    if alpha >= _ALPHA_OPAQUE:
        cv.draw_blended_fft(
            out, rx, ry, rw, rh, _FFT_GLIDE_BASE_T + tau, 0.0, bg=bg, mode="play", snapshot=snap
        )
        return
    out.fill(rx, ry, rw, rh, " ", pal.ICE, bg)
    levels = resample_fft_area(snap.levels, rw)
    denom_x = max(1, rw - 1)
    for col_off, lvl in enumerate(levels):
        cx = rx + col_off
        if cx < 0 or cx >= out.width:
            continue
        filled = cv.clamp(lvl) * rh
        full_rows = int(filled)
        col_u = col_off / denom_x if rw > 1 else 0.5
        for r_idx in range(rh):
            rem = filled - r_idx
            if rem <= _FFT_BAR_MIN_REM:
                continue
            cy = ry + rh - 1 - r_idx
            if cy < 0 or cy >= out.height:
                continue
            g_idx = min(len(cv.VU_BLOCKS) - 1, max(0, int(cv.clamp(rem) * len(cv.VU_BLOCKS))))
            if r_idx < full_rows or g_idx == len(cv.VU_BLOCKS) - 1:
                y_bot = cv.clamp((r_idx + 0.25) / rh)
                y_top = cv.clamp((r_idx + 0.75) / rh)
                fg = pal.mix(bg, fft_bar_color(col_u, y_top, mode="play"), alpha)
                cell_bg = pal.mix(bg, fft_bar_color(col_u, y_bot, mode="play"), alpha)
                out.put(cx, cy, "▀", fg, cell_bg)
            else:
                y_tip = cv.clamp((r_idx + rem * 0.5) / rh)
                fg = pal.mix(bg, fft_bar_color(col_u, y_tip, mode="play"), alpha)
                out.put(cx, cy, cv.VU_BLOCKS[g_idx], fg, bg)


def _draw_morph_bars(out: cv.DeckCanvas, rect: Rect, env: float, tau: float) -> None:
    rx, ry, rw, rh = rect
    bar_w = rw - 2
    bar_h = rh - 2
    if bar_w < _MIN_MORPH_BAR_W or bar_h < 1:
        return
    _paint_rta_fft_bars(out, (rx + 1, ry + 1, bar_w, bar_h), tau, bg=pal.BG, alpha=env * _MORPH_EDGE_GAIN)


def _paint_fft_glide(
    out: cv.DeckCanvas,
    spec: OrganGlideSpec,
    tau: float,
    *,
    ltr: bool,
) -> None:
    rk = cv.span(tau, spec.start, spec.length)
    if rk <= _TRACE_EPS:
        return
    crown_bg = pal.mix(pal.BG, pal.DEEP, cv.smooth(cv.span(tau, _CROWN_BG_T0, _CROWN_BG_LEN)))
    if rk >= _ALPHA_OPAQUE:
        if spec.persist_dst:
            _paint_rta_fft_bars(out, spec.dst_rect, tau, bg=crown_bg, alpha=1.0)
        return

    rm = cv.ease_io(cv.span(rk, 0.0, 0.62))
    sx, sy, sw, sh = spec.src_rect
    dx, dy, dw, dh = spec.dst_rect
    sx_eff = float((out.width - sw) - sx) if (spec.mirror_src_x and not ltr) else float(sx)
    bar_x = round(sx_eff + (dx - sx_eff) * rm)
    bar_y = max(1, min(out.height - 4, round(sy + (dy - sy) * rm + math.sin(math.pi * rm) * spec.arc_y)))
    bar_w = max(2, round(sw + (dw - sw) * rm))
    bar_h = max(1, round(sh + (dh - sh) * rm))
    fft_a = cv.span(rk, 0.0, 0.22) ** _MORPH_ENV_POW
    frame_a = (cv.span(rk, 0.0, 0.18) ** _MORPH_ENV_POW) * (1.0 - cv.smooth(cv.span(rk, 0.38, 0.20)))
    if frame_a > _FFT_FRAME_MIN_A and bar_y >= _FFT_FRAME_MIN_Y:
        _draw_morph_frame(out, (bar_x - 1, bar_y - 1, bar_w + 2, bar_h + 2), spec, frame_a, tau)
    if fft_a > _ALPHA_EPS:
        _paint_rta_fft_bars(out, (bar_x, bar_y, bar_w, bar_h), tau, bg=crown_bg, alpha=fft_a)


def _rect_has_lcd_glyphs(canvas: cv.DeckCanvas, rect: Rect) -> bool:
    rx, ry, rw, rh = rect
    x0, x1 = max(0, rx), min(canvas.width, rx + rw)
    y0, y1 = max(0, ry), min(canvas.height, ry + rh)
    for row in range(y0, y1):
        base = row * canvas.width
        for col in range(x0, x1):
            if canvas.ch[base + col] in _LCD_GLYPHS:
                return True
    return False


def _blit_clipped_lcd_source(
    out: cv.DeckCanvas,
    src: cv.DeckCanvas,
    src_rect: Rect,
    dst_rect: Rect,
    alpha: float,
) -> None:
    sx, sy, sw, sh = src_rect
    dx, dy, dw, dh = dst_rect
    copy_w = min(sw, dw)
    copy_h = min(sh, dh)
    for ro in range(copy_h):
        src_y = sy + ro
        dst_y = dy + ro
        if not (0 <= src_y < src.height and 0 <= dst_y < out.height):
            continue
        s_base = src_y * src.width
        for co in range(copy_w):
            src_x = sx + co
            dst_x = dx + co
            if not (0 <= src_x < src.width and 0 <= dst_x < out.width):
                continue
            ch = src.ch[s_base + src_x]
            if ch == " " or src.wide_trail[s_base + src_x] or src.wide_lead[s_base + src_x]:
                continue
            fg = pal.mix(pal.BG, pal.GOLD, alpha)
            out.put(dst_x, dst_y, ch, fg, pal.BG, bold=True)


def _draw_clipped_lcd_text(out: cv.DeckCanvas, rect: Rect, text: str, fg: int) -> None:
    dx, dy, dw, dh = rect
    if dw <= 0 or dh < _MIN_BOX_DIM:
        return
    x = dx
    limit_x = dx + dw
    for ch in text:
        glyph = cv.LCD_3.get(ch, cv.LCD_3[" "])
        gw = len(glyph[0])
        for row_off, line in enumerate(glyph):
            cy = dy + row_off
            if cy < 0 or cy >= out.height:
                continue
            for col_off, cell_ch in enumerate(line):
                cx = x + col_off
                if cell_ch != " " and dx <= cx < limit_x and 0 <= cx < out.width:
                    out.put(cx, cy, cell_ch, fg, pal.BG, bold=True)
        x += gw + 1
        if x >= limit_x:
            break


def _paint_lcd_digits(
    out: cv.DeckCanvas,
    src_canvas: cv.DeckCanvas,
    rects: tuple[Rect, Rect],
    *,
    fallback: tuple[str, int],
    alpha: float,
) -> None:
    if alpha <= _FFT_FRAME_MIN_A:
        return
    src_inner, inner_rect = rects
    if _rect_has_lcd_glyphs(src_canvas, src_inner):
        _blit_clipped_lcd_source(out, src_canvas, src_inner, inner_rect, alpha)
        return
    ix, iy, iw, ih = inner_rect
    text, text_w = fallback
    pad_x = max(0, (iw - text_w) // 2)
    _draw_clipped_lcd_text(
        out,
        (ix + pad_x, iy, max(1, iw - pad_x), ih),
        text,
        pal.mix(pal.BG, pal.GOLD, alpha),
    )


def _paint_lcd_glide(  # noqa: PLR0913
    out: cv.DeckCanvas,
    src_old: cv.DeckCanvas,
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

    dst_a = cv.smooth(cv.span(rk, 0.58, 0.36))
    env = math.sin(math.pi * rk) ** _MORPH_ENV_POW
    fly_a = env * (1.0 - cv.smooth(cv.span(rk, 0.62, 0.22)))
    if dst_a > fly_a:
        if dst_a > _ALPHA_EPS:
            _copy_rect_fade(out, new, spec.dst_rect, dst_a)
        return
    if fly_a <= _LCD_FLY_MIN_A:
        return

    rm = cv.ease_io(cv.span(rk, 0.0, 0.78))
    sx, sy, sw, _sh = spec.src_rect
    dx, dy, dw, _dh = spec.dst_rect
    sx_eff = float((out.width - sw) - sx) if (spec.mirror_src_x and not ltr) else float(sx)
    mx = round(sx_eff + (dx - sx_eff) * rm)
    raw_y = (sy + 1) + (dy - (sy + 1)) * rm + math.sin(math.pi * rm) * spec.arc_y
    dig_y = max(1, min(out.height - 4, round(raw_y)))
    mw = max(sw, round(sw + (max(sw, dw - 2) - sw) * cv.smooth(cv.span(rm, 0.0, 0.62))))
    frame_a = fly_a * (1.0 - cv.smooth(cv.span(rm, 0.50, 0.18)))
    if frame_a > _FFT_FRAME_MIN_A and dig_y >= _LCD_FRAME_MIN_Y:
        _draw_morph_frame(out, (mx, dig_y - 1, mw, _LCD_FRAME_H), spec, frame_a, tau)

    inner_w = max(1, mw - 2)
    out.fill(mx + 1, dig_y, inner_w, 3, " ", pal.ICE, pal.BG)
    inner_rect = (mx + 1, dig_y, inner_w, 3)
    if rm < _LCD_MORPH_SPLIT:
        fade = 1.0 - cv.smooth(cv.span(rm, 0.35, 0.11))
        _paint_lcd_digits(
            out,
            src_old,
            ((sx + 1, sy + 1, max(1, sw - 2), 3), inner_rect),
            fallback=("08:42", 19),
            alpha=fly_a * _MORPH_EDGE_GAIN * fade,
        )
    else:
        fade = cv.smooth(cv.span(rm, _LCD_MORPH_SPLIT, 0.12))
        _paint_lcd_digits(
            out,
            new,
            ((dx + 2, dy, max(1, dw - 4), 3), inner_rect),
            fallback=("001/256", 27),
            alpha=fly_a * _MORPH_EDGE_GAIN * fade,
        )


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


def _paint_organ_glide(  # noqa: PLR0913
    out: cv.DeckCanvas,
    src_old: cv.DeckCanvas,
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
    if spec.kind == "fft_glide":
        _paint_fft_glide(out, spec, tau, ltr=ltr)
        return
    if spec.kind == "lcd_glide":
        _paint_lcd_glide(out, src_old, new, spec, tau, ltr=ltr)
        return
    _paint_rect_morph(out, new, spec, tau, ltr=ltr)


def _paint_spectrum_bridge(
    out: cv.DeckCanvas,
    spec: BridgeSpec,
    tau: float,
    *,
    new: cv.DeckCanvas | None = None,
) -> None:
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
    keep_legend = new is not None and tau > _BRIDGE_KEEP_LEGEND_TAU

    def _can_paint(col: int) -> bool:
        if not keep_legend or new is None:
            return True
        return new.ch[row * new.width + col] in _BEZEL_KEEP_GLYPHS

    for cx in range(x0, x1 + 1):
        if not _can_paint(cx):
            continue
        frac = (cx - x0) / span_x
        base_col = pal.ramp(pal.TRACE_RAMP, frac)
        lift = (math.sin(math.pi * frac) ** 1.6) * _BRIDGE_CORE_WHITE
        core = pal.mix(base_col, pal.WHITE, lift)
        fg = pal.mix(pal.BG, core, power)
        bg = pal.mix(pal.BG, base_col, power * _WAKE_BG_MIX)
        out.put(cx, row, "━" if power > _TILE_SOLID_ALPHA else "─", fg, bg, bold=power > _BRIDGE_BOLD_MIN)

    cap_fg = pal.mix(pal.BG, pal.WHITE, power)
    if _can_paint(x0):
        out.put(x0, row, "◈", cap_fg, pal.mix(pal.BG, spec.left_cap, power * _HALO_MIX), bold=True)
    if _can_paint(x1):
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
                skip_row4_while_bridge=True,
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


def _opening_retracts(banner: Rect, width: int, height: int) -> tuple[RetractSpec, ...]:
    bx, by, bw, bh = banner
    items: list[RetractSpec] = []
    if by > 0:
        items.append(RetractSpec((0, 0, width, by), 0.00, 0.24, "top", pal.CYAN, pal.BLUE))
    if bh < _MIN_SPLIT_BANNER_H:
        items.append(RetractSpec(banner, 0.00, 0.36, "top", pal.GOLD, pal.CYAN))
    else:
        top_h = max(1, round(bh * _BANNER_SPLIT_FRAC))
        bot_h = max(1, bh - top_h)
        items.append(RetractSpec((bx, by, bw, top_h), 0.00, 0.34, "top", pal.GOLD, pal.CYAN))
        items.append(RetractSpec((bx, by + top_h, bw, bot_h), 0.02, 0.36, "bottom", pal.BLUE, pal.LILAC))
    below_y = by + bh
    if below_y < height:
        items.append(
            RetractSpec((0, below_y, width, height - below_y), 0.02, 0.34, "bottom", pal.CYAN, pal.LILAC)
        )
    return tuple(items)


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
    dur = OPENING_TO_CASSETTE_DURATION
    bays: list[BayRevealSpec] = [
        BayRevealSpec(layout.levels, 0.56 * dur, 0.22 * dur, 0.62, 0.40, pal.CYAN, mode="cw"),
        BayRevealSpec(layout.manifest, 0.60 * dur, 0.22 * dur, 0.62, 0.40, pal.BLUE, mode="cw"),
        BayRevealSpec(layout.jcard, 0.64 * dur, 0.22 * dur, 0.60, 0.42, pal.LILAC, mode="cw", reveal="rows"),
        BayRevealSpec(layout.live_page, 0.68 * dur, 0.20 * dur, 0.60, 0.42, pal.GOLD, mode="cw"),
        BayRevealSpec(layout.lcd, 0.70 * dur, 0.18 * dur, 0.58, 0.42, pal.CYAN, mode="cw"),
        BayRevealSpec(layout.ticker, 0.72 * dur, 0.20 * dur, 0.58, 0.42, pal.BLUE, mode="cw", reveal="rows"),
    ]
    for idx, key_rect in enumerate(layout.transport):
        accent = pal.CYAN if idx == 0 else pal.BLUE
        start = (0.72 + idx * 0.025) * dur
        bays.append(BayRevealSpec(key_rect, start, 0.18 * dur, 0.56, 0.40, accent, mode="cw"))
    bays.append(BayRevealSpec(layout.progress, 0.78 * dur, 0.18 * dur, 0.54, 0.40, pal.BLUE, mode="cw"))
    bays.append(BayRevealSpec(layout.status, 0.74 * dur, 0.20 * dur, 0.0, 0.0, pal.BLUE))
    return tuple(bays)


@functools.lru_cache(maxsize=8)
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
        retracts=_opening_retracts(clamped_banner, layout.width, layout.height),
        bridge=bridge,
        cascades=(_opening_tile_cascade(clamped_banner, layout.tuner),),
        organs=_opening_organs(clamped_banner, layout),
        bays=_opening_bays(layout),
        void_length=0.0,
        chrome_rows=(),
        opening_banner=clamped_banner,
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
        fx, fy, fw, fh = cas.fft_win
        inner_fft = (fx + 1, fy + 1, max(4, fw - 2), max(3, fh - 2))
        organs.append(
            OrganGlideSpec(
                name="fft_win_to_crown",
                src_rect=inner_fft,
                dst_rect=show.crown_fft,
                start=0.18,
                length=0.60,
                accent=pal.TEAL,
                kind="fft_glide",
                arc_y=-3.0,
                persist_dst=True,
            )
        )
    if show.crown_lcd is not None:
        organs.append(
            OrganGlideSpec(
                name="lcd_to_crown",
                src_rect=cas.lcd,
                dst_rect=show.crown_lcd,
                start=0.15,
                length=0.55,
                accent=pal.GOLD,
                kind="lcd_glide",
                arc_y=-4.5,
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
                start=0.22,
                length=0.50,
                accent=pal.CYAN,
                kind="rect_morph",
                arc_y=-0.6,
            )
        )
    return tuple(organs)


@functools.lru_cache(maxsize=8)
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
        duration=CASCADE_DURATION,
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


@functools.lru_cache(maxsize=8)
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


def _find_post_floor_row(src_old: cv.DeckCanvas, banner: Rect) -> int:
    bx, by, bw, bh = banner
    below_y = by + bh
    x0 = max(0, bx)
    x1 = min(src_old.width, bx + bw)
    for row in range(src_old.height - 1, below_y - 1, -1):
        row_off = row * src_old.width
        for col in range(x0, x1):
            if src_old.ch[row_off + col] in ("┗", "┛", "╰", "╯"):
                return row
    return min(src_old.height - 2, below_y + _OPEN_POST_FALLBACK_ROWS)


def _paint_opening_lower_roll(
    out: cv.DeckCanvas,
    src_old: cv.DeckCanvas,
    banner: Rect,
    p: float,
) -> None:
    bx, by, bw, bh = banner
    if by > 0:
        cmd_a = 1.0 - cv.smooth(cv.span(p, 0.0, _OPEN_CMD_FADE_LEN))
        _copy_rect_fade(out, src_old, (0, 0, out.width, by), cmd_a)

    below_y = by + bh
    post_floor = _find_post_floor_row(src_old, banner)
    post_h = post_floor - below_y + 1
    if post_h <= 0:
        return
    roll_k = cv.smooth(cv.span(p, 0.0, _OPEN_POST_ROLL_LEN))
    if roll_k >= _ALPHA_OPAQUE:
        return
    vis_h = max(0, round(post_h * (1.0 - roll_k)))
    if vis_h <= 0:
        return
    _copy_rect_fade(out, src_old, (bx, below_y, bw, vis_h), 1.0 - 0.12 * roll_k)
    cab_x0 = max(0, bx + _OPEN_CAB_MARGIN)
    cab_x1 = min(out.width - 1, bx + bw - _OPEN_CAB_MARGIN - 1)
    floor_y = below_y + vis_h - 1
    if cab_x1 - cab_x0 >= _MIN_BOX_DIM and below_y <= floor_y < out.height:
        out.put(cab_x0, floor_y, "┗", pal.BLUE, pal.BG)
        out.hline(cab_x0 + 1, floor_y, cab_x1 - cab_x0 - 1, "━", pal.BLUE, pal.BG)
        out.put(cab_x1, floor_y, "┛", pal.BLUE, pal.BG)


def _copy_rect_shift_fade(
    dst: cv.DeckCanvas,
    src: cv.DeckCanvas,
    rect: Rect,
    shift_bounds: tuple[int, int, int],
    alpha: float,
) -> None:
    clamped = cv.clamp(alpha)
    if clamped <= _ALPHA_EPS:
        return
    rx, ry, rw, rh = rect
    dy_shift, min_dst_y, max_dst_y = shift_bounds
    x0 = max(0, rx)
    x1 = min(dst.width, rx + rw)
    opaque = clamped >= _ALPHA_OPAQUE
    lo_y = max(0, min_dst_y)
    hi_y = min(dst.height, max_dst_y)
    for off in range(rh):
        sy = ry + off
        ty = sy + dy_shift
        if not (0 <= sy < src.height and lo_y <= ty < hi_y):
            continue
        s_row = sy * src.width
        d_row = ty * dst.width
        for col in range(x0, x1):
            si = s_row + col
            di = d_row + col
            dst.ch[di] = src.ch[si]
            dst.fg[di] = src.fg[si] if opaque else pal.mix(pal.BG, src.fg[si], clamped)
            dst.bg[di] = src.bg[si] if opaque else pal.mix(pal.BG, src.bg[si], clamped)
            dst.bold[di] = src.bold[si] if opaque else False


def _paint_opening_boss_wordmark(
    out: cv.DeckCanvas,
    src_old: cv.DeckCanvas,
    banner: Rect,
    layout: CassetteLayout,
    p: float,
) -> None:
    bx, by, bw, bh = banner
    tx, ty, tw, th = layout.tuner
    bulk_y = min(by + bh - 1, by + _OPEN_BULKHEAD_ROW_OFF)
    lift_k = cv.smooth(cv.span(p, _OPEN_LIFT_T0, _OPEN_LIFT_LEN))
    wipe_k = cv.smooth(cv.span(p, _OPEN_WIPE_T0, _OPEN_WIPE_LEN))
    if wipe_k < _ALPHA_OPAQUE:
        seam_y = ty + round(wipe_k * th)
        min_y = seam_y + 1 if wipe_k > _ALPHA_EPS else 0
        max_y = layout.deck[1] if lift_k >= _ALPHA_OPAQUE else out.height
        if lift_k <= _ALPHA_EPS:
            _copy_rect_shift_fade(out, src_old, (bx, by, bw, bulk_y - by), (0, min_y, max_y), 1.0)
        else:
            src_word_y = by + _OPEN_WORD_ROW_OFF
            word_h = min(_OPEN_WORD_ROWS, max(1, bulk_y - src_word_y))
            dst_word_y = min(layout.deck[1] - word_h, ty + 1)
            shift_y = round((dst_word_y - src_word_y) * lift_k)
            word_rect = (bx + _OPEN_WORD_X_INSET, src_word_y, max(1, bw - 2 * _OPEN_WORD_X_INSET), word_h)
            _copy_rect_shift_fade(out, src_old, word_rect, (shift_y, min_y, max_y), 1.0)
            hdr_y = max(0, ty - 2)
            if wipe_k <= _ALPHA_EPS and 0 <= hdr_y < out.height:
                hdr_txt = "◇ CHAOS-TO-MODEL · SIGNAL DECK ◇"
                hx = tx + max(0, (tw - len(hdr_txt)) // 2)
                out.put(hx, hdr_y, hdr_txt, pal.mix(pal.BG, pal.DIM, 1.0 - wipe_k), pal.BG)

    bay_a = 1.0 - cv.smooth(cv.span(p, _OPEN_BAY_FADE_T0, _OPEN_BAY_FADE_LEN))
    if bay_a <= _ALPHA_EPS:
        return
    bay_shift = round((layout.deck[1] - bulk_y) * lift_k)
    _copy_rect_shift_fade(out, src_old, (bx, bulk_y, bw, by + bh - bulk_y), (bay_shift, 0, out.height), bay_a)
    if _OPEN_BEZEL_ARM_START <= p <= _OPEN_BEZEL_ARM_END and bw >= _OPEN_BEZEL_MIN_W:
        foot_y = by + bh - 2 + bay_shift
        left_x = bx + _OPEN_CAB_MARGIN + 22
        span_w = (bx + bw - _OPEN_CAB_MARGIN - 22) - left_x
        if 0 <= foot_y < out.height and span_w >= _OPEN_BEZEL_MIN_W // 2:
            out.fill(left_x, foot_y, span_w, 1, " ", pal.ICE, pal.BG)
            lbl = "◇  BULKHEAD · ARMED  ◇"
            mx = left_x + max(0, (span_w - len(lbl)) // 2)
            out.put(mx, foot_y, lbl, pal.mix(pal.BG, pal.ICE, bay_a), pal.BG, bold=True)


def _paint_opening_tuner_wipe(
    out: cv.DeckCanvas,
    new: cv.DeckCanvas,
    tuner: Rect,
    p: float,
) -> None:
    tx, ty, tw, th = tuner
    wipe_k = cv.smooth(cv.span(p, _OPEN_WIPE_T0, _OPEN_WIPE_LEN))
    if wipe_k > _ALPHA_EPS:
        seam_y = ty + round(wipe_k * th)
        revealed_h = min(th, max(0, seam_y - ty))
        if revealed_h > 0:
            _copy_rect_fade(out, new, (tx, ty, tw, revealed_h), 1.0)
        if wipe_k < _ALPHA_OPAQUE and ty <= seam_y < ty + th:
            span = max(1, tw - 1)
            for col in range(tx, tx + tw):
                u = (col - tx) / span
                beam_col = pal.mix(pal.ramp(pal.TRACE_RAMP, u), pal.WHITE, 0.55)
                out.put(col, seam_y, "━", beam_col, pal.mix(pal.BG, pal.CYAN, 0.25), bold=True)
    _paint_opening_tuner_tiles(out, tuner, p)


def _paint_opening_tuner_tiles(out: cv.DeckCanvas, tuner: Rect, p: float) -> None:
    tx, ty, tw, _ = tuner
    tile_in = cv.smooth(cv.span(p, _OPEN_TILES_IN_T0, _OPEN_TILES_IN_LEN))
    tile_out = 1.0 - cv.smooth(cv.span(p, _OPEN_TILES_OUT_T0, _OPEN_TILES_OUT_LEN))
    tile_a = tile_in * tile_out
    station_y = ty + _OPEN_TUNER_STATION_ROW + 1
    if tile_a <= _ALPHA_EPS or not (0 <= station_y < out.height):
        return
    rail_y = station_y - 1
    if rail_y > ty and tw >= _MIN_BOX_DIM + 2:
        rail_fg = pal.mix(pal.PANEL, pal.CYAN2, tile_a * 0.85)
        cap_fg = pal.mix(pal.PANEL, pal.ICE, tile_a)
        out.put(tx + 1, rail_y, "◇", cap_fg, pal.PANEL, bold=True)
        out.hline(tx + 2, rail_y, tw - 4, "─", rail_fg, pal.PANEL)
        out.put(tx + tw - 2, rail_y, "◇", cap_fg, pal.PANEL, bold=True)
    base_x = tx + 5
    for idx in range(STAGE_COUNT):
        col_x = base_x + idx * _OPEN_STAGE_TILE_STEP + (_OPEN_SIDE_B_GAP if idx >= _OPEN_SIDE_A_COUNT else 0)
        if col_x + 1 < tx + tw - 2:
            out.put(col_x, station_y, "██", pal.mix(pal.PANEL, TILE_17_COLS[idx], tile_a), pal.PANEL)


def _paint_opening_deck_unfold(
    out: cv.DeckCanvas,
    new: cv.DeckCanvas,
    layout: CassetteLayout,
    p: float,
) -> None:
    hdr_a = cv.smooth(cv.span(p, _OPEN_HDR_T0, _OPEN_HDR_LEN))
    if hdr_a > _ALPHA_EPS:
        _copy_rect_fade(out, new, layout.header, hdr_a)

    deck_k = cv.smooth(cv.span(p, _OPEN_DECK_UNFOLD_T0, _OPEN_DECK_UNFOLD_LEN))
    if deck_k <= _ALPHA_EPS:
        return
    dx, dy, dw, dh = layout.deck
    vis_dh = min(
        dh, max(_OPEN_DECK_MIN_VIS_H, round(_OPEN_DECK_MIN_VIS_H + (dh - _OPEN_DECK_MIN_VIS_H) * deck_k))
    )
    deck_alpha = min(1.0, 0.55 + 0.45 * deck_k)
    # Early in unfold (ref 8.58s), lift the cassette's Braille reels + FFT directly below the bulkhead,
    # then glide smoothly down into the full DECK bay revealing the SIDE A header and lower trapezoid.
    core_shift = -round((1.0 - deck_k) * _OPEN_DECK_SHIFT_MAX)
    if core_shift == 0:
        _copy_rect_fade(out, new, (dx, dy, dw, vis_dh), deck_alpha)
    else:
        _copy_rect_shift_fade(out, new, (dx, dy, dw, dh), (core_shift, dy, dy + vis_dh), deck_alpha)
        if dw >= _MIN_BOX_DIM:
            border_col = pal.mix(pal.BG, pal.CYAN, deck_alpha)
            for ry in range(dy, min(out.height, dy + vis_dh)):
                out.put(dx, ry, "│", border_col, pal.BG)
                out.put(dx + dw - 1, ry, "│", border_col, pal.BG)

    if vis_dh < dh and dw >= _MIN_BOX_DIM:
        lip_y = dy + vis_dh - 1
        lip_col = pal.mix(pal.BG, pal.CYAN, deck_alpha)
        out.put(dx, lip_y, "╰", lip_col, pal.BG)
        out.hline(dx + 1, lip_y, dw - 2, "─", lip_col, pal.BG)
        out.put(dx + dw - 1, lip_y, "╯", lip_col, pal.BG)

    orbit_k = cv.ease_out(cv.span(p, _OPEN_DECK_ORBIT_T0, _OPEN_DECK_ORBIT_LEN), 1.8)
    if _TRACE_EPS < orbit_k < _ALPHA_OPAQUE:
        style = _TraceStyle(
            pal.CYAN,
            "cw",
            math.sin(math.pi * orbit_k) ** 0.7,
            flip_start=False,
            spark=orbit_k < _TRACE_SPARK_CUT,
        )
        _trace_box(out, layout.deck, orbit_k, style)


def _paint_opening_bulkhead_and_organs(
    out: cv.DeckCanvas,
    banner: Rect,
    layout: CassetteLayout,
    p: float,
) -> None:
    bx, by, bw, _bh = banner
    dx, dy, dw, _ = layout.deck
    bulk_in = cv.smooth(cv.span(p, _OPEN_BULK_IN_T0, _OPEN_BULK_IN_LEN))
    bulk_out = 1.0 - cv.smooth(cv.span(p, _OPEN_BULK_OUT_T0, _OPEN_BULK_OUT_LEN))
    bulk_a = bulk_in * bulk_out
    if bulk_a > _ALPHA_EPS:
        lift_k = cv.smooth(cv.span(p, _OPEN_LIFT_T0, _OPEN_LIFT_LEN))
        row_y = round((by + _OPEN_BULKHEAD_ROW_OFF) + (dy - (by + _OPEN_BULKHEAD_ROW_OFF)) * lift_k)
        x0 = round((bx + _OPEN_CAB_MARGIN) + (dx - (bx + _OPEN_CAB_MARGIN)) * lift_k)
        x1 = round(
            (bx + bw - _OPEN_CAB_MARGIN - 1) + ((dx + dw - 1) - (bx + bw - _OPEN_CAB_MARGIN - 1)) * lift_k
        )
        if 0 <= row_y < out.height and x1 - x0 >= _MIN_BOX_DIM:
            span = max(1, x1 - x0)
            for col in range(x0, x1 + 1):
                u = (col - x0) / span
                hue = pal.mix(pal.BG, pal.ramp(pal.TRACE_RAMP, u), bulk_a)
                out.put(
                    col,
                    row_y,
                    "━" if bulk_a > _BRIDGE_BOLD_MIN else "─",
                    hue,
                    pal.KEEP,
                    bold=bulk_a > _BRIDGE_BOLD_MIN,
                )
            out.put(x0, row_y, "◇", pal.mix(pal.BG, pal.GOLD, bulk_a), pal.KEEP, bold=True)
            out.put(x1, row_y, "◇", pal.mix(pal.BG, pal.CYAN, bulk_a), pal.KEEP, bold=True)

    if _OPEN_TENSION_T0 <= p <= _OPEN_TENSION_END:
        deck_k = cv.smooth(cv.span(p, _OPEN_DECK_UNFOLD_T0, _OPEN_DECK_UNFOLD_LEN))
        core_shift = -round((1.0 - deck_k) * _OPEN_DECK_SHIFT_MAX)
        org_in = cv.smooth(cv.span(p, _OPEN_TENSION_T0, _OPEN_TENSION_PEAK - _OPEN_TENSION_T0))
        org_out = 1.0 - cv.smooth(cv.span(p, _OPEN_TENSION_PEAK, _OPEN_TENSION_END - _OPEN_TENSION_PEAK))
        org_a = org_in * org_out
        if org_a > _ALPHA_EPS:
            rlx, rly, rlw, rlh = layout.reel_l
            rrx, _rry, rrw, _rrh = layout.reel_r
            ry = max(dy + 1, min(out.height - 2, rly + rlh // 2 + core_shift))
            lx = rlx + rlw // 2 - 1
            rx = rrx + rrw // 2 - 1
            if 0 <= ry < out.height and rx > lx + 4:
                reel_fg = pal.mix(pal.CAS_VOID, pal.ORANGE, org_a)
                out.put(lx, ry, "(◎)", reel_fg, pal.KEEP, bold=True)
                out.put(rx, ry, "(◎)", reel_fg, pal.KEEP, bold=True)


def _render_opening_to_cassette(
    out: cv.DeckCanvas,
    src_old: cv.DeckCanvas,
    new: cv.DeckCanvas,
    plan: TransitionPlan,
    p: float,
) -> None:
    banner = plan.opening_banner
    if banner is None:
        return
    layout = build_cassette_layout(plan.width, plan.height)
    tau = p * max(0.0, plan.duration)

    _paint_opening_lower_roll(out, src_old, banner, p)
    _paint_opening_boss_wordmark(out, src_old, banner, layout, p)
    _paint_opening_deck_unfold(out, new, layout, p)
    _paint_opening_tuner_wipe(out, new, layout.tuner, p)
    _paint_opening_bulkhead_and_organs(out, banner, layout, p)
    for bay in plan.bays:
        _materialize_bay(out, new, bay, tau)


def _verify_target_geom(width: int, height: int) -> _VerifyTargetGeom:
    w = max(1, width)
    h = max(1, height)
    if w >= _VERIFY_FULL_MIN_W and h >= _VERIFY_FULL_MIN_H:
        left_w = max(
            _VERIFY_LEFT_MIN_W, min(_VERIFY_LEFT_MAX_W, (w - 4) * _VERIFY_LEFT_PCT // _VERIFY_PCT_BASE)
        )
        sep_x = 1 + left_w + 1
        right_x = sep_x + 2
        right_w = max(20, w - right_x - 1)
        body_y = 2 if h >= _VERIFY_SPACER_MIN_H else 1
        body_h = h - 4 if h >= _VERIFY_TALL_BODY_MIN_H else h - 2
        proof_h = (
            _VERIFY_FULL_PROOF_H
            if body_h >= _VERIFY_FULL_PROOF_MIN_BODY_H
            else max(_VERIFY_COMPACT_PROOF_MIN_H, min(_VERIFY_COMPACT_PROOF_MAX_H, body_h // 2))
        )
        lock_y = body_y + proof_h
        tree_y = lock_y + 1
        tree_h = max(4, body_y + body_h - tree_y)
        return _VerifyTargetGeom(
            is_full=True,
            left=(1, body_y, left_w, body_h),
            stages=None,
            proof=(right_x, body_y, right_w, proof_h),
            tree=(right_x, tree_y, right_w, tree_h),
            sep_x=sep_x,
            lock_y=lock_y,
            body_y=body_y,
            body_h=body_h,
        )
    body_y = 1
    body_h = max(8, h - 2)
    left_w = max(20, min(max(20, w - 26), max(34, (w - 5) // 2)))
    sep_x = min(w - 4, 1 + left_w + 1)
    right_x = min(w - 2, sep_x + 2)
    right_w = max(4, w - right_x - 1)
    top_h = max(6, min(11, body_h // 2))
    lock_y = body_y + top_h
    bot_h = max(4, body_y + body_h - lock_y)
    return _VerifyTargetGeom(
        is_full=False,
        left=(1, body_y, left_w, top_h),
        stages=(1, lock_y, left_w, bot_h),
        proof=(right_x, body_y, right_w, top_h),
        tree=(right_x, lock_y, right_w, bot_h),
        sep_x=sep_x,
        lock_y=lock_y,
        body_y=body_y,
        body_h=body_h,
    )


def _verify_show_retracts(show: DeckLayout, width: int, height: int, dur: float) -> tuple[RetractSpec, ...]:
    def _clip(rect: Rect) -> Rect:
        return _clamp_rect(rect, width, height)

    retracts: list[RetractSpec] = []
    if show.crown is not None:
        cx, cy, cw, ch = show.crown
        retracts.append(
            RetractSpec(
                _clip((max(1, cx), cy, max(1, cw - 2), ch)), 0.00 * dur, 0.24 * dur, "top", pal.LINE, pal.TEAL
            )
        )
    else:
        retracts.append(
            RetractSpec(_clip((0, 1, width, 1)), 0.00 * dur, 0.22 * dur, "top", pal.LINE, pal.TEAL)
        )

    retracts.append(RetractSpec(_clip(show.qa_panel), 0.01 * dur, 0.26 * dur, "left", pal.LINE, pal.CYAN))
    retracts.append(RetractSpec(_clip(show.proof_panel), 0.02 * dur, 0.28 * dur, "left", pal.LINE, pal.NEON))

    ckx, cky, ckw, ckh = show.checks_panel
    if show.judge_panel is not None:
        jx, _, jw, _ = show.judge_panel
        cj_rect = (ckx, cky, max(ckw, jx + jw - ckx), ckh)
    else:
        cj_rect = show.checks_panel
    retracts.append(RetractSpec(_clip(cj_rect), 0.02 * dur, 0.26 * dur, "left", pal.LINE, pal.GREEN))
    retracts.append(
        RetractSpec(_clip(show.lineage_panel), 0.03 * dur, 0.24 * dur, "left", pal.LINE, pal.BLUE)
    )

    if show.page_panel is not None:
        retracts.append(
            RetractSpec(_clip(show.page_panel), 0.01 * dur, 0.31 * dur, "right", pal.LINE, pal.GOLD)
        )
    return tuple(retracts)


def _verify_cassette_retracts(
    cas: CassetteLayout, width: int, height: int, dur: float
) -> tuple[RetractSpec, ...]:
    def _clip(rect: Rect) -> Rect:
        return _clamp_rect(rect, width, height)

    return (
        RetractSpec(_clip(cas.manifest), 0.00 * dur, 0.25 * dur, "left", pal.LINE, pal.CYAN),
        RetractSpec(_clip(cas.jcard), 0.02 * dur, 0.27 * dur, "left", pal.LINE, pal.LILAC),
        RetractSpec(_clip(cas.tuner), 0.00 * dur, 0.23 * dur, "top", pal.LINE, pal.TEAL),
        RetractSpec(_clip(cas.deck), 0.01 * dur, 0.28 * dur, "top", pal.LINE, pal.NEON),
        RetractSpec(_clip(cas.progress), 0.03 * dur, 0.24 * dur, "bottom", pal.LINE, pal.BLUE),
        RetractSpec(_clip(cas.levels), 0.01 * dur, 0.25 * dur, "right", pal.LINE, pal.GREEN),
        RetractSpec(_clip(cas.live_page), 0.01 * dur, 0.31 * dur, "right", pal.LINE, pal.GOLD),
        RetractSpec(_clip(cas.ticker), 0.03 * dur, 0.26 * dur, "right", pal.LINE, pal.CYAN),
    )


def _verify_bays(geom: _VerifyTargetGeom, dur: float) -> tuple[BayRevealSpec, ...]:
    bays: list[BayRevealSpec] = [
        BayRevealSpec(geom.left, 0.56 * dur, 0.42 * dur, 0.54, 0.36, pal.CYAN, mode="split_h", reveal="rows"),
    ]
    if geom.stages is not None:
        bays.append(
            BayRevealSpec(
                geom.stages, 0.58 * dur, 0.40 * dur, 0.54, 0.36, pal.LILAC, mode="split_h", reveal="rows"
            )
        )
    bays.extend(
        (
            BayRevealSpec(geom.proof, 0.60 * dur, 0.38 * dur, 0.56, 0.38, pal.GREEN, mode="opposite"),
            BayRevealSpec(
                geom.tree,
                0.62 * dur,
                0.36 * dur,
                0.58,
                0.38,
                pal.LILAC,
                mode="opposite",
                flip_start=True,
                reveal="rows",
            ),
        )
    )
    return tuple(bays)


@functools.lru_cache(maxsize=16)
def provenance_seal_cascade_plan(width: int, height: int, *, source: VerifySource = "show") -> TransitionPlan:
    """Build the Act 6 Show or Cassette -> Verify Architectural Provenance Seal Cascade plan."""
    w = max(1, width)
    h = max(1, height)
    geom = _verify_target_geom(w, h)
    dur = PROVENANCE_SEAL_DURATION
    use_cassette = source == "cassette" and w >= CASSETTE_MIN_W and h >= CASSETTE_MIN_H
    retracts = (
        _verify_cassette_retracts(build_cassette_layout(w, h), w, h, dur)
        if use_cassette
        else _verify_show_retracts(build_layout(w, h), w, h, dur)
    )
    return TransitionPlan(
        name="Provenance Seal Cascade",
        duration=dur,
        width=w,
        height=h,
        retracts=retracts,
        bays=_verify_bays(geom, dur),
        void_start=0.08 * dur,
        void_length=0.64 * dur,
        chrome_rows=(0, -1),
        chrome_start=0.04 * dur,
        chrome_length=0.78 * dur,
        kind="provenance_seal",
        verify_source="cassette" if use_cassette else "show",
    )


def _paint_verify_tile_block(out: cv.DeckCanvas, tile: _TileDraw) -> None:
    if tile.alpha <= _VERIFY_TILE_MIN_ALPHA:
        return
    cx, cy = tile.pos
    row = round(cy)
    if row < 1 or row >= out.height - 1:
        return
    x0 = round(cx - tile.width * 0.5)
    fg = pal.mix(pal.BG, tile.colour, tile.alpha)
    is_bold = tile.alpha >= _TILE_SOLID_ALPHA
    for dx in range(tile.width):
        px = x0 + dx
        if 1 <= px < out.width - 1:
            out.put(px, row, "█", fg, pal.BG, bold=is_bold)


def _paint_verify_bulkhead(out: cv.DeckCanvas, geom: _VerifyTargetGeom, p: float) -> None:
    bk = cv.span(p, _VERIFY_BULK_START, _VERIFY_BULK_LEN)
    if bk <= _TRACE_EPS or bk >= _ALPHA_OPAQUE:
        return
    seam_col = geom.sep_x
    if seam_col <= 0 or seam_col >= out.width - 1:
        return
    power = (math.sin(math.pi * bk) ** 0.72) * _BRIDGE_POWER
    grow = 1.0 - (1.0 - cv.span(bk, 0.0, _BRIDGE_GROW_LEN)) ** 2.2
    top_y = max(1, geom.body_y)
    bot_y = min(out.height - 2, geom.body_y + geom.body_h - 1)
    mid_y = (top_y + bot_y) * 0.5
    half_y = max(1.5, ((bot_y - top_y) * 0.5) * grow)
    y0 = max(top_y, min(round(mid_y), round(mid_y - half_y)))
    y1 = min(bot_y, max(round(mid_y), round(mid_y + half_y)))
    if y1 <= y0:
        return

    span_y = max(1, y1 - y0)
    ch = "┃" if power > _VERIFY_BULK_HEAVY_MIN else "│"
    is_bold = power > _BRIDGE_BOLD_MIN
    for ry in range(y0, y1 + 1):
        frac = (ry - y0) / span_y
        base_col = pal.ramp(_VERIFY_BULK_STOPS, frac)
        lift = (math.sin(math.pi * frac) ** 1.6) * 0.28
        core = pal.mix(base_col, pal.WHITE, lift)
        out.put(
            seam_col,
            ry,
            ch,
            pal.mix(pal.BG, core, power),
            pal.mix(pal.BG, base_col, power * 0.13),
            bold=is_bold,
        )

    if y0 < geom.lock_y < y1 and power > _VERIFY_BULK_NODE_MIN:
        node_core = pal.mix(pal.mix(pal.CYAN, pal.GREEN, 0.50), pal.WHITE, 0.55)
        node_fg = pal.mix(pal.BG, node_core, power)
        node_bg = pal.mix(pal.BG, pal.TEAL, power * 0.20)
        tick_fg = pal.mix(pal.BG, pal.TEAL, power * 0.78)
        out.put(seam_col - 1, geom.lock_y, "─", tick_fg, pal.BG, bold=True)
        out.put(seam_col, geom.lock_y, "◈", node_fg, node_bg, bold=True)
        out.put(seam_col + 1, geom.lock_y, "─", tick_fg, pal.BG, bold=True)

    cap_fg = pal.mix(pal.BG, pal.WHITE, power)
    out.put(seam_col, y0, "◈", cap_fg, pal.mix(pal.BG, pal.GREEN, power * 0.22), bold=True)
    out.put(seam_col, y1, "◈", cap_fg, pal.mix(pal.BG, pal.BLUE, power * 0.22), bold=True)


def _paint_verify_stage_cascade(
    out: cv.DeckCanvas, show: DeckLayout, geom: _VerifyTargetGeom, p: float
) -> None:
    rail_origin, step_c, _ = _rail_metrics(show.crown_rail)
    tile_w = 3 if out.width >= _VERIFY_FULL_MIN_W else 2
    stage_box = geom.stages if geom.stages is not None else geom.left
    sx_box, sy_box, sw_box, sh_box = stage_box
    row_base = sy_box + (min(12, sh_box // 3) if geom.is_full else 2)
    max_row_off = max(1, min(8, sy_box + sh_box - 2 - row_base))
    col_l = float(sx_box + max(4, sw_box // 6))
    col_r = float(sx_box + max(8, (sw_box * 2) // 3))

    for idx in range(STAGE_COUNT):
        frac = idx / _STAGE_LAST
        p_start = 0.22 + frac * 0.16
        tk = cv.span(p, p_start, 0.32)
        if tk <= _TRACE_EPS or tk >= _VERIFY_STAGE_CUT:
            continue
        col = _VERIFY_TILE_17_COLS[idx]
        u = cv.ease_io(cv.span(tk, 0.0, 0.80))
        src = (min(float(out.width - 3), rail_origin + idx * step_c + 1.5), float(show.tile_row))
        in_right = idx >= _VERIFY_STAGE_SPLIT
        row_off = (idx - _VERIFY_STAGE_SPLIT) if in_right else idx
        dst_y = float(min(sy_box + sh_box - 2, row_base + min(max_row_off, row_off)))
        dst = (col_r if in_right else col_l, dst_y)
        ctrl1 = (src[0] - (2.0 if in_right else 4.0), src[1] + max(2.0, (dst[1] - src[1]) * 0.38))
        ctrl2 = (dst[0] + min(12.0, sw_box * 0.18), max(2.0, dst[1] - 4.0))
        cx, cy = _bezier(src, ctrl1, ctrl2, dst, u)

        wake_a = math.sin(math.pi * cv.span(tk, 0.0, 0.84)) ** _TILE_WAKE_POW
        if wake_a > _HAIRLINE_MIN:
            w_base = pal.mix(col, pal.SLATE, _TILE_WAKE_SLATE)
            for s_idx, s_frac in enumerate(_WAKE_STEPS[:-1]):
                wx, wy = _bezier(src, ctrl1, ctrl2, dst, max(0.0, u - _TILE_WAKE_SPAN * s_frac))
                w_fg = pal.mix(pal.BG, w_base, _TILE_WAKE_GAIN * wake_a * (0.45 + 0.25 * s_idx))
                _put_void_safe(out, round(wx), round(wy), _VoidGlyph("·" if s_idx == 0 else "┄", w_fg))

        fade_in = cv.smooth(cv.span(tk, 0.0, _TILE_FADE_IN))
        fade_out = 1.0 - cv.smooth(cv.span(tk, 0.74, 0.18))
        _paint_verify_tile_block(out, _TileDraw((cx, cy), tile_w, col, _TILE_ALPHA_GAIN * fade_in * fade_out))

        if idx in _TILE_DIAMOND_IDS and _VERIFY_STAGE_DIAMOND_LO < tk < _VERIFY_STAGE_DIAMOND_HI:
            dy = round(cy) - 1
            d_a = wake_a * (1.0 - cv.smooth(cv.span(tk, 0.48, 0.16)))
            if dy >= _VERIFY_DIAMOND_MIN_Y and d_a > _HAIRLINE_MIN:
                diamond = _VoidGlyph(
                    "◈", pal.mix(pal.BG, pal.ICE, 0.85 * d_a), pal.mix(pal.BG, col, 0.24 * d_a), bold=True
                )
                _put_void_safe(out, round(cx), dy, diamond)


def _paint_verify_hop_cascade(
    out: cv.DeckCanvas, show: DeckLayout, geom: _VerifyTargetGeom, p: float
) -> None:
    px, py, pw, ph = geom.proof
    dst_span = max(4.0, float(pw - 14))
    dst_mid_y = float(py + max(2, min(ph - 3, ph // 2)))

    for idx in range(HOP_COUNT):
        frac = idx / _HOP_LAST
        hop_col = pal.HOP_COLORS[idx % len(pal.HOP_COLORS)]
        src_base_x = float(show.lineage_x + 5) + frac * min(24.0, show.lineage_panel[2] * 0.28)
        src_y = float(show.lineage_rows[idx] if idx < len(show.lineage_rows) else out.height - 6 + idx)
        dst_x = float(px + 6) + frac * dst_span
        dst_y = min(float(py + ph - 2), dst_mid_y + (frac - 0.5) * min(3.0, float(ph - 4)))

        for sub in (0, 1):
            p_start = 0.26 + frac * 0.14 + sub * 0.04
            tk = cv.span(p, p_start, 0.30)
            if tk <= _TRACE_EPS or tk >= _ALPHA_OPAQUE:
                continue
            u = cv.ease_io(tk)
            src = (max(2.0, src_base_x - sub * 2.4), src_y)
            dst = (max(float(px + 2), dst_x - sub * 3.0), dst_y)
            mid_x = (src[0] + dst[0]) * 0.5
            ctrl1 = (src[0] + (mid_x - src[0]) * 0.65, max(2.0, src[1] - 4.0 - idx * 0.9 + sub * 1.0))
            ctrl2 = (mid_x + (dst[0] - mid_x) * 0.35, min(float(out.height - 2), dst[1] + 2.5))
            cx, cy = _bezier(src, ctrl1, ctrl2, dst, u)

            env = math.sin(math.pi * tk) ** _HOP_WAKE_POW
            if sub == 0 and env > _HAIRLINE_MIN:
                w_base = pal.mix(hop_col, pal.SLATE, _HOP_WAKE_SLATE)
                for s_idx, s_frac in enumerate(_WAKE_STEPS[:-1]):
                    wx, wy = _bezier(src, ctrl1, ctrl2, dst, max(0.0, u - 0.22 * s_frac))
                    w_fg = pal.mix(pal.BG, w_base, _HOP_WAKE_GAIN * env * (0.45 + 0.25 * s_idx))
                    _put_void_safe(out, round(wx), round(wy), _VoidGlyph("·" if s_idx == 0 else "─", w_fg))

            fade_in = cv.smooth(cv.span(tk, 0.0, _HOP_FADE_IN))
            fade_out = 1.0 - cv.smooth(cv.span(tk, 0.78, 0.20))
            tile_col = hop_col if sub == 0 else pal.mix(hop_col, pal.ICE, 0.28)
            _paint_verify_tile_block(
                out,
                _TileDraw((cx, cy), 3 if sub == 0 else 2, tile_col, _HOP_ALPHA_GAIN * fade_in * fade_out),
            )

            if sub == 0 and _VERIFY_HOP_DIAMOND_LO < tk < _VERIFY_HOP_DIAMOND_HI:
                diamond = _VoidGlyph(
                    "◈",
                    pal.mix(pal.BG, pal.ICE, _HOP_DIAMOND_FG * env),
                    pal.mix(pal.BG, hop_col, 0.24 * env),
                    bold=True,
                    overwrite_text=True,
                )
                _put_void_safe(out, round(cx) + 2, round(cy), diamond)


def _paint_verify_artifact_cascade(
    out: cv.DeckCanvas, show: DeckLayout, geom: _VerifyTargetGeom, p: float
) -> None:
    tx, ty, tw, th = geom.tree
    if show.page_panel is not None:
        pg_x, pg_y, pg_w, pg_h = show.page_panel
    else:
        pg_x, pg_y, pg_w, pg_h = (out.width * 3) // 5, 5, max(12, out.width // 3), max(10, out.height - 8)
    src_base_x = float(pg_x + max(4, pg_w // 3))
    dst_x = float(tx + min(8, max(3, tw // 8)))
    dst_y0 = float(ty + 2)
    dst_span_y = max(1.0, float(min(_VERIFY_ARTIFACT_COUNT - 1, max(1, th - 4))))

    for idx in range(_VERIFY_ARTIFACT_COUNT):
        frac = idx / float(_VERIFY_ARTIFACT_COUNT - 1)
        p_start = 0.25 + frac * 0.21
        tk = cv.span(p, p_start, 0.32)
        if tk <= _TRACE_EPS or tk >= _VERIFY_ART_CUT:
            continue
        col = _VERIFY_ARTIFACT_COLS[idx]
        u = cv.ease_io(cv.span(tk, 0.0, 0.84))
        src = (
            min(float(out.width - 3), src_base_x + (idx % 3) * 4.0),
            min(float(out.height - 3), float(pg_y + 3) + frac * max(4.0, float(pg_h - 8))),
        )
        dst = (dst_x, min(float(ty + th - 2), dst_y0 + frac * dst_span_y))
        bow = math.sin(math.pi * frac) * 5.0
        ctrl1 = (src[0] - 8.0, src[1] + (dst[1] - src[1]) * 0.28 - 1.4)
        ctrl2 = (dst[0] + 12.0 + bow * 0.5, dst[1] + 1.6 * (frac - 0.5))
        cx, cy = _bezier(src, ctrl1, ctrl2, dst, u)

        wake_a = math.sin(math.pi * cv.span(tk, 0.0, 0.86)) ** _TILE_WAKE_POW
        if wake_a > _HAIRLINE_MIN:
            w_base = pal.mix(col, pal.SLATE, 0.42)
            for s_idx in range(2):
                wx, wy = _bezier(src, ctrl1, ctrl2, dst, max(0.0, u - 0.16 * (s_idx + 1)))
                w_fg = pal.mix(pal.BG, w_base, 0.46 * wake_a * (0.55 + 0.25 * s_idx))
                _put_void_safe(out, round(wx), round(wy), _VoidGlyph("┄" if s_idx == 0 else "·", w_fg))

        fade_in = cv.smooth(cv.span(tk, 0.0, _TILE_FADE_IN))
        fade_out = 1.0 - cv.smooth(cv.span(tk, 0.78, 0.18))
        is_sig = idx == _VERIFY_ARTIFACT_COUNT - 1
        _paint_verify_tile_block(
            out,
            _TileDraw((cx, cy), 3 if is_sig else 2, col, (0.94 if is_sig else 0.86) * fade_in * fade_out),
        )

        if is_sig and _VERIFY_ART_DIAMOND_LO < tk < _VERIFY_ART_DIAMOND_HI:
            diamond = _VoidGlyph(
                "◈",
                pal.mix(pal.BG, pal.ICE, 0.90 * wake_a),
                pal.mix(pal.BG, pal.GREEN, 0.24 * wake_a),
                bold=True,
                overwrite_text=True,
            )
            _put_void_safe(out, round(cx) - 2, round(cy), diamond)


def _paint_verify_page_morph(
    out: cv.DeckCanvas, src_page: Rect | None, geom: _VerifyTargetGeom, p: float
) -> None:
    km = cv.span(p, _VERIFY_MORPH_START, _VERIFY_MORPH_LEN)
    if km <= _TRACE_EPS or km >= _ALPHA_OPAQUE:
        return
    env = cv.smooth(cv.span(km, 0.0, 0.22)) * (1.0 - cv.smooth(cv.span(km, 0.64, 0.36))) * 0.48
    if env <= _FFT_FRAME_MIN_A:
        return
    rm = cv.ease_io(cv.span(km, 0.0, 0.88))
    if src_page is not None:
        pg_x, pg_y, pg_w, pg_h = src_page
        sx, sy, sw, sh = pg_x + 5, pg_y + 3, max(8, pg_w - 7), max(6, pg_h - 7)
    else:
        sx, sy, sw, sh = (out.width * 3) // 5, 6, max(10, out.width // 3), max(6, out.height // 2)
    tx, ty, tw, th = geom.tree
    mx = round(sx + (tx - sx) * rm)
    my = round(sy + (ty - sy) * rm)
    mw = max(4, round(sw + (tw - sw) * rm))
    mh = max(3, round(sh + (th - sh) * rm))
    accent = pal.ramp(_VERIFY_MORPH_STOPS, rm)
    x0, y0 = max(0, mx), max(0, my)
    x1, y1 = min(out.width - 1, mx + mw - 1), min(out.height - 1, my + mh - 1)
    if x1 <= x0 or y1 <= y0:
        return
    edge_fg = pal.mix(pal.BG, accent, env * 0.85)
    tip_fg = pal.mix(pal.BG, pal.ICE, env * 0.92)
    halo_bg = pal.mix(pal.BG, accent, env * 0.18)
    for cx in range(x0 + 1, x1):
        _put_void_safe(out, cx, y0, _VoidGlyph("─", edge_fg, pal.BG))
        _put_void_safe(out, cx, y1, _VoidGlyph("─", edge_fg, pal.BG))
    for cy in range(y0 + 1, y1):
        _put_void_safe(out, x0, cy, _VoidGlyph("│", edge_fg, pal.BG))
        _put_void_safe(out, x1, cy, _VoidGlyph("│", edge_fg, pal.BG))
    _put_void_safe(out, x1, y0, _VoidGlyph("╮", edge_fg, pal.BG))
    _put_void_safe(out, x0, y1, _VoidGlyph("╰", edge_fg, pal.BG))
    _put_void_safe(out, x0, y0, _VoidGlyph("◈", tip_fg, halo_bg, bold=True))
    _put_void_safe(out, x1, y1, _VoidGlyph("◈", tip_fg, halo_bg, bold=True))


def _paint_verify_crest(out: cv.DeckCanvas, proof: Rect, center: tuple[int, int], p: float) -> None:
    k_seal = cv.span(p, _VERIFY_SEAL_START, _VERIFY_SEAL_LEN)
    if k_seal <= _TRACE_EPS or k_seal >= _ALPHA_OPAQUE:
        return
    env = cv.smooth(cv.span(k_seal, 0.0, 0.24)) * (1.0 - cv.smooth(cv.span(k_seal, 0.62, 0.38)))
    if env <= _FFT_FRAME_MIN_A:
        return
    crest_cx, crest_cy = center
    em_ink = pal.mix(pal.BG, pal.GREEN, env)
    teal_ink = pal.mix(pal.BG, pal.TEAL, env * 0.88)
    tip_ink = pal.mix(pal.BG, pal.ICE, env)
    crest_bg = pal.mix(pal.BG, pal.GREEN, env * 0.14)
    frame_col = pal.mix(pal.BG, pal.TEAL, env * 0.65)
    px, _py, pw, ph = proof
    if pw >= _VERIFY_CREST_FULL_MIN_W and ph >= _VERIFY_CREST_FULL_MIN_H:
        bx = max(px + 2, min(px + pw - 27, crest_cx - 12))
        out.put(bx, crest_cy - 1, "╭" + "─" * 23 + "╮", frame_col, pal.BG)
        out.put(bx, crest_cy + 1, "╰" + "─" * 23 + "╯", frame_col, pal.BG)
        out.put(bx, crest_cy, "┤", frame_col, pal.BG)
        out.put(bx + 24, crest_cy, "├", frame_col, pal.BG)
        out.fill(bx + 1, crest_cy, 23, 1, " ", em_ink, crest_bg)
        out.put(bx + 2, crest_cy, "◈", tip_ink, crest_bg, bold=True)
        out.put(bx + 4, crest_cy, "SHA-256", em_ink, crest_bg, bold=True)
        out.put(bx + 12, crest_cy, "·", teal_ink, crest_bg, bold=True)
        out.put(bx + 14, crest_cy, "Ed25519", em_ink, crest_bg, bold=True)
        out.put(bx + 22, crest_cy, "◈", tip_ink, crest_bg, bold=True)
        return
    label = "◈ SHA-256 · Ed25519 ◈" if pw >= _VERIFY_CREST_COMPACT_MIN_W else "◈ SHA-256 ◈"
    lw = cv.cell_w(label)
    tx = max(px + 1, min(px + pw - lw - 1, crest_cx - lw // 2))
    out.put(tx, crest_cy, cv.fit(label, max(4, pw - 2)), em_ink, crest_bg, bold=True)


def _paint_verify_reels_and_seal(
    out: cv.DeckCanvas, reel_src: tuple[int, int, int], geom: _VerifyTargetGeom, p: float
) -> None:
    px, py, pw, ph = geom.proof
    crest_cx = px + pw // 2
    crest_cy = max(py + 2, min(py + ph - 3, py + ph // 2 - 1))
    crest_half = (
        12
        if (pw >= _VERIFY_CREST_FULL_MIN_W and ph >= _VERIFY_CREST_FULL_MIN_H)
        else min(10, max(4, (pw - 10) // 2))
    )
    crest_x0 = crest_cx - crest_half
    crest_x1 = crest_cx + crest_half

    k_reels = cv.span(p, _VERIFY_REELS_START, _VERIFY_REELS_LEN)
    if _TRACE_EPS < k_reels < _ALPHA_OPAQUE:
        glide_u = cv.ease_io(cv.span(p, _VERIFY_REELS_START, 0.26))
        reel_a = cv.smooth(cv.span(p, _VERIFY_REELS_START, 0.08)) * (1.0 - cv.smooth(cv.span(p, 0.62, 0.12)))
        if reel_a > _FFT_FRAME_MIN_A:
            src_lx, src_rx, src_y = reel_src
            dst_lx = max(px + 2, crest_x0 - 4)
            dst_rx = min(px + pw - 3, crest_x1 + 4)
            lx = round(src_lx + (dst_lx - src_lx) * glide_u)
            rx = round(src_rx + (dst_rx - src_rx) * glide_u)
            ry = max(
                2,
                min(
                    out.height - 3,
                    round(src_y + (crest_cy - src_y) * glide_u + math.sin(math.pi * glide_u) * 1.1),
                ),
            )
            lock_mix = cv.smooth(cv.span(p, 0.44, 0.14))

            if rx - lx > _REEL_TETHER_MIN_GAP:
                t_col = pal.mix(
                    pal.BG, pal.mix(pal.SLATE, pal.TEAL, lock_mix), reel_a * (0.55 + 0.25 * lock_mix)
                )
                t_ch = "─" if lock_mix > _VERIFY_TETHER_THIN_MIN else "━"
                for tx in range(lx + 2, rx - 1):
                    if p >= _VERIFY_SEAL_START and crest_x0 <= tx <= crest_x1:
                        continue
                    _put_void_safe(out, tx, ry, _VoidGlyph(t_ch, t_col))

            spin_ch = (
                cv.REEL_FRAMES[int(p * 16.0) % len(cv.REEL_FRAMES)]
                if glide_u < _VERIFY_REEL_SPIN_STOP
                else cv.REEL_IDLE
            )
            r_fg = pal.mix(pal.BG, pal.mix(pal.ORANGE, pal.GREEN, lock_mix), reel_a)
            b_fg = pal.mix(pal.BG, pal.mix(pal.GOLD, pal.TEAL, lock_mix), reel_a * 0.88)
            for cx in (lx, rx):
                out.put(cx - 1, ry, "(", b_fg, pal.BG, bold=True)
                out.put(cx, ry, spin_ch, r_fg, pal.BG, bold=True)
                out.put(cx + 1, ry, ")", b_fg, pal.BG, bold=True)

    _paint_verify_crest(out, geom.proof, (crest_cx, crest_cy), p)


def _paint_verify_bay_interiors(
    out: cv.DeckCanvas,
    new: cv.DeckCanvas,
    plan: TransitionPlan,
    tau: float,
) -> list[float]:
    top_fks: list[float] = []
    for bay in plan.bays:
        k = cv.span(tau, bay.start, bay.length)
        if k >= _ALPHA_OPAQUE:
            _copy_rect_fade(out, new, bay.rect, 1.0)
            top_fks.append(1.0)
        elif k > _TRACE_EPS:
            top_fks.append(_fill_bay_interior(out, new, bay, k))
        else:
            top_fks.append(0.0)
    return top_fks


def _paint_verify_bay_borders(
    out: cv.DeckCanvas,
    new: cv.DeckCanvas,
    plan: TransitionPlan,
    top_fks: list[float],
    tau: float,
) -> None:
    for bay, top_fk in zip(plan.bays, top_fks, strict=True):
        k = cv.span(tau, bay.start, bay.length)
        if k <= _TRACE_EPS or k >= _ALPHA_OPAQUE or bay.trace_end <= 0.0:
            continue
        tk = cv.ease_out(cv.span(k, 0.0, bay.trace_end), 2.0)
        border_alpha = 1.0 - cv.smooth(cv.span(k, bay.trace_fade_start, bay.trace_fade_len))
        if tk > _TRACE_EPS and border_alpha > _ALPHA_EPS:
            style = _TraceStyle(
                accent=bay.accent,
                mode=bay.mode,
                alpha=border_alpha,
                flip_start=bay.flip_start,
                spark=tk < _TRACE_SPARK_CUT,
                skip_snap=new if top_fk > _SKIP_SNAP_MIN_FK else None,
                top_row=bay.rect[1],
            )
            _trace_box(out, bay.rect, tk, style)


def _verify_source_anchors(
    width: int, height: int, show: DeckLayout, source: VerifySource
) -> tuple[Rect | None, tuple[int, int, int]]:
    if source == "cassette" and width >= CASSETTE_MIN_W and height >= CASSETTE_MIN_H:
        cas = build_cassette_layout(width, height)
        rlx, rly, rlw, rlh = cas.reel_l
        rrx, _, rrw, _ = cas.reel_r
        return cas.live_page, (rlx + rlw // 2, rrx + rrw // 2, rly + rlh // 2)
    if show.crown_reels is not None:
        rx0, ry0, rw0, _ = show.crown_reels
        reels = (rx0 + 1, rx0 + rw0 - 2, ry0 + 1)
    else:
        reels = (max(2, width - 18), max(6, width - 4), 2)
    return show.page_panel, reels


def _render_provenance_seal(  # noqa: PLR0913
    out: cv.DeckCanvas,
    src_old: cv.DeckCanvas,
    new: cv.DeckCanvas,
    plan: TransitionPlan,
    p: float,
    *,
    has_old: bool,
    ltr: bool,
) -> None:
    show = build_layout(out.width, out.height)
    geom = _verify_target_geom(out.width, out.height)
    src_page, reel_src = _verify_source_anchors(out.width, out.height, show, plan.verify_source)
    tau = p * max(0.0, plan.duration)

    _paint_void_ticks(out, plan, tau)
    if has_old:
        if plan.verify_source == "show" and show.page_panel is not None and p < _VERIFY_GUTTER_END:
            gut_a = 1.0 - cv.smooth(cv.span(p, 0.0, 0.05))
            if gut_a > _ALPHA_EPS:
                pg_x, pg_y, _pg_w, pg_h = show.page_panel
                _copy_rect_fade(out, src_old, (max(0, pg_x - 3), pg_y, 3, pg_h), gut_a)
        for retract in plan.retracts:
            _retract_quiet(out, src_old, retract, tau, ltr=ltr)

    top_fks = _paint_verify_bay_interiors(out, new, plan, tau)
    seam_a = cv.smooth(cv.span(p, 0.64, 0.32))
    if seam_a > _ALPHA_EPS and 1 <= geom.sep_x < out.width - 1:
        _copy_rect_fade(out, new, (geom.sep_x - 1, geom.body_y, 3, geom.body_h), seam_a)

    _paint_verify_page_morph(out, src_page, geom, p)
    _paint_verify_bay_borders(out, new, plan, top_fks, tau)
    _paint_verify_stage_cascade(out, show, geom, p)
    _paint_verify_hop_cascade(out, show, geom, p)
    _paint_verify_artifact_cascade(out, show, geom, p)
    _paint_verify_bulkhead(out, geom, p)
    _paint_verify_reels_and_seal(out, reel_src, geom, p)
    _paint_chrome_calm_void(out, src_old if has_old else None, new, plan, tau)


def _render_cascade(  # noqa: PLR0913
    out: cv.DeckCanvas,
    src_old: cv.DeckCanvas,
    new: cv.DeckCanvas,
    plan: TransitionPlan,
    tau: float,
    *,
    has_old: bool,
    ltr: bool,
) -> None:
    bridge_skip_row = (
        plan.bridge.row
        if (plan.bridge is not None and plan.bridge.start <= tau < plan.bridge.start + plan.bridge.length)
        else -1
    )

    _paint_void_ticks(out, plan, tau)
    if has_old:
        for retract in plan.retracts:
            _retract_quiet(out, src_old, retract, tau, ltr=ltr)

    for bay in plan.bays:
        _materialize_bay(out, new, bay, tau, bridge_skip_row=bridge_skip_row)

    _paint_paired_reel_tether(out, plan.organs, tau, ltr=ltr)
    for organ in plan.organs:
        _paint_organ_glide(out, src_old, new, organ, tau, ltr=ltr)

    for cascade in plan.cascades:
        _paint_tile_cascade(out, cascade, tau, ltr=ltr)

    if plan.bridge is not None:
        _paint_spectrum_bridge(out, plan.bridge, tau, new=new)

    _paint_conduits(out, plan, tau)
    _paint_chrome_calm_void(out, src_old if has_old else None, new, plan, tau)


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

    out = cv.DeckCanvas(width, height, fill_bg=pal.BG)
    if plan.opening_banner is not None or plan.kind == "opening_to_cassette":
        _render_opening_to_cassette(out, src_old, new, plan, clamped)
        return out
    if plan.kind == "provenance_seal":
        _render_provenance_seal(out, src_old, new, plan, clamped, has_old=has_old, ltr=ltr)
        return out

    tau = clamped * max(0.0, plan.duration)
    _render_cascade(out, src_old, new, plan, tau, has_old=has_old, ltr=ltr)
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
    "PROVENANCE_SEAL_DURATION",
    "TILE_17_COLS",
    "TRANSITION_NAME",
    "BayRevealSpec",
    "BridgeSpec",
    "OrganGlideSpec",
    "RetractSpec",
    "TileCascadeSpec",
    "TileItem",
    "TransitionPlan",
    "VerifySource",
    "cassette_to_show_plan",
    "ledger_tile_cascade",
    "opening_to_cassette_plan",
    "provenance_seal_cascade_plan",
    "run_transition",
]
