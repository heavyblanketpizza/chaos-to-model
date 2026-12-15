"""Full-screen Cassette Signal Deck renderer (`140..160` x `40..45`)."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

from chaos_to_model.cli.deck import canvas as cv
from chaos_to_model.cli.deck import fft_engine
from chaos_to_model.cli.deck import palette as pal
from chaos_to_model.cli.deck.cassette_model import (
    CASSETTE_FULL_H,
    CASSETTE_FULL_W,
    CASSETTE_MIN_H,
    CASSETTE_MIN_W,
    STAGE_SPECS,
    CassetteDoc,
    CassetteLayout,
    CassetteLevels,
    CassetteLivePage,
    CassetteStage,
    CassetteState,
    CassetteTickerEntry,
    Rect,
    ReelStyle,
    TransportMode,
    build_cassette_layout,
)

__all__ = [
    "CASSETTE_FULL_H",
    "CASSETTE_FULL_W",
    "CASSETTE_MIN_H",
    "CASSETTE_MIN_W",
    "STAGE_SPECS",
    "CassetteDoc",
    "CassetteLayout",
    "CassetteLevels",
    "CassetteLivePage",
    "CassetteStage",
    "CassetteState",
    "CassetteTickerEntry",
    "Rect",
    "ReelStyle",
    "TransportMode",
    "build_cassette_layout",
    "render_cassette",
]

_STAGE_COUNT = len(STAGE_SPECS)
_SIDE_A_COUNT = 13
_SECONDS_PER_MINUTE = 60
_SECONDS_PER_HOUR = 3600
_HUNDRED_HOURS_S = 360_000
_MAX_COMPACT_HOURS = 999
_MAX_COMPACT_MINS = 59
_MAX_CLOCK_S = _MAX_COMPACT_HOURS * _SECONDS_PER_HOUR + _MAX_COMPACT_MINS * _SECONDS_PER_MINUTE
_MAX_EXACT_COUNT = 99_999
_COMPACT_NUM_THRESHOLD = 10_000
_MAX_COMPACT_PREFIX = 999
_BILLION = 1_000_000_000
_MILLION = 1_000_000
_THOUSAND = 1_000
_MINUTE_FORMAT_THRESHOLD_S = 60.0
_SUBSECOND_THRESHOLD_S = 10.0

_FFT_RATE_NORM = 12.0
_FFT_BLOCK_STEPS = 8
_FFT_MIN_REM = 0.04
_FFT_HALF_LO = 0.25
_FFT_HALF_HI = 0.75
_FFT_SPEC_LIVE = 0.22
_FFT_SPEC_CALM = 0.10
_FFT_SPEC_BASE = 0.55
_FFT_SPEC_SLOPE = 0.45
_FFT_PEAK_GAP = 0.025
_FFT_PEAK_ALPHA_MIN = 0.02
_FFT_ALPHA_FULL = 0.999
_FFT_PEAK_IVORY_MIX = 0.28
_FFT_BEZEL_PEAK_WEIGHT = 0.90
_FFT_HOT_PK = 0.78
_FFT_HOT_LV = 0.76
_FFT_FRAME_COL = 0x3A3842
_FFT_BOT_COL = 0x202129
_WARM_IVORY = 0xFFF6E5
_FFT_FLIP_GRAD_MIN = 0.38
_FFT_FLIP_GRAD_GAIN = 1.12
_FFT_SCALE_WIDE_W = 24
_FFT_SCALE_MED_W = 20
_FFT_SCALE_MIN_W = 14
_ACT_STANDBY = 0.15
_ACT_DONE = 0.50
_ACT_BASE = 0.58
_ACT_RATE_SPAN = 0.42
_ACT_MIN = 0.20
_PK_DB_HOT = -3.0
_PK_DB_WARM = -10.0

_FM_MIN_MHZ = 88.0
_FM_SPAN_MHZ = 20.0
_FM_MAJOR_TICKS = 11
_TUNER_DIAL_W = 74
_TUNER_FULL_H = 7
_TUNER_STAGE_STEP = 4
_TUNER_SIDE_B_GAP = 2
_TUNER_FLIP_MID_TOL = 0.04
_NEEDLE_LEFT_THIRD = 0.33
_NEEDLE_RIGHT_THIRD = 0.67
_TUNER_WAVE_BLOCKS = "▁▂▃▄▅▆▇"
_TUNER_PEAK_SIGMA = 5.5
_TUNER_SIDEBAND_SIGMA = 15.0
_TUNER_PEAK_CYAN2 = 0.30
_TUNER_PEAK_ICE = 0.68
_TUNER_GLOW_BOLD = 0.72
_TUNER_MAJOR_COLS: frozenset[int] = frozenset(
    round(idx * (_TUNER_DIAL_W - 1) / (_FM_MAJOR_TICKS - 1)) for idx in range(_FM_MAJOR_TICKS)
)
_TUNER_HALF_COLS: frozenset[int] = frozenset(
    round((idx + 0.5) * (_TUNER_DIAL_W - 1) / (_FM_MAJOR_TICKS - 1)) for idx in range(_FM_MAJOR_TICKS - 1)
)

_SHELL_BANNER_INSET = 4
_SHELL_WING_W = 3
_SHELL_WIN_INSET = 2
_SHELL_WIN_Y_OFF = 5
_SHELL_TALL_REEL_H = 10
_SHELL_TRAP_ROWS = 6
_SHELL_TRAP_TOP_W = 34
_SHELL_HEAD_W = 16
_SHELL_HEAD_H = 3
_SHELL_HEAD_RETRACT_OFF = 2
_SHELL_HEAD_BLOCK_W = 8
_SHELL_HEAD_BLOCK_MIN_W = 4
_SHELL_HEAD_BLOCK_MIN_BAY_W = 8
_SHELL_HEAD_CORE_W = 2
_SHELL_HEAD_TOP_ROW_OFF = 2
_SHELL_HEAD_BOT_ROW_OFF = 3
_SHELL_MINI_VU_SEGS = 10
_MINI_VU_MIN_LVL = 0.02
_MINI_VU_MIN_RAIL_W = 10
_SHELL_DEDICATED_CHEVRON_MIN_H = 8

_FLIP_MIDPOINT = 0.5
_FLIP_LINEAR_WEIGHT = 0.35
_FLIP_SMOOTH_WEIGHT = 0.65
_FLIP_EDGE_PEAK_COLS = 2.6
_FLIP_OBLIQUE_TEXT_S = 0.88
_FLIP_EDGE_ONLY_S = 0.04
_FLIP_RIM_START = 0.10
_FLIP_RIM_SPAN = 0.80
_FLIP_BORDER_MIX = 0.38
_FLIP_FROZEN_ANG_L = 0.38
_FLIP_FROZEN_ANG_R = 0.92
_FLIP_FACE_MIN_WIDE = 66
_FLIP_FACE_SCREW_MIN = 26
_FLIP_FACE_INSET_MED = 20
_FLIP_FACE_HEADER_FULL_BW = 58
_FLIP_FACE_BANNER_FULL_BW = 56
_FLIP_FACE_META_FULL_BW = 62
_FLIP_FACE_PILL_FULL_BW = 10
_FLIP_FACE_PILL_MINI_BW = 4
_FLIP_FACE_LOWER_FULL_W = 68
_FLIP_FACE_LOWER_WING_W = 34
_FLIP_FACE_TRAP_MIN_W = 6
_FLIP_FACE_TRAP_HOLES_W = 16
_FLIP_FACE_TRAP_SLOTS_W = 24
_FLIP_FACE_BAY_MIN_W = 4
_FLIP_FACE_FFT_BAY_MIN_W = 10
_FLIP_FACE_FFT_MIN_W = 4
_FLIP_FACE_FFT_TITLE_W = 22
_FLIP_HEAD_MIN_STRIP_W = 4
_FLIP_HEAD_RETRACT_DIM = 0.35
_FLIP_FLANK_TWO_COLS = 2
_FLIP_FLANK_THREE_COLS = 3
_FLIP_SCREW_ROW_TOP = 2
_FLIP_SCREW_ROW_BOT_OFF = 3

_PRIO_NONE = 0
_PRIO_CAVITY_RIM = 1
_PRIO_COLLAR = 2
_PRIO_TAPE_DARK = 3
_PRIO_TAPE_HI = 4
_PRIO_TAPE_EDGE = 5
_PRIO_HUB_FLANGE = 7
_PRIO_HUB_TEETH = 8

_BRAILLE_BASE = 0x2800
_BRAILLE_BITS: tuple[tuple[int, int], ...] = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)
_QUADRANT_BITS: tuple[tuple[int, int], ...] = (
    (0x01, 0x02),
    (0x04, 0x08),
)
_QUADRANT_CHARS = " ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█"
_SUB_X = 2
_BRAILLE_SUB_Y = 4
_QUAD_SUB_Y = 2
_QUAD_Y_ASPECT = 2.0
_HALF_STEP = 0.5

_REEL_L_CX = 22.0
_REEL_ROLLER_L_X = 44.0
_REEL_TALL_CY_VIS = 18.4
_REEL_SHORT_CY_VIS = 16.0
_REEL_NOMINAL_VEL = 2.4
_REEL_RIGHT_PHASE_OFF = 0.45
_REEL_MIN_SQUASH = 0.05
_REEL_ROLLER_MIN_SQUASH = 0.55
_REEL_CHEVRON_MIN_W = 14
_REEL_CAVITY_VOID_PAD = 0.72
_REEL_CAVITY_BEVEL_PAD = 1.35
_REEL_CAVITY_BEVEL_MIX = 0.72
_REEL_TROUGH_PAD = 1.2

_REEL_BR_TALL_CAVITY = 18.8
_REEL_BR_SHORT_CAVITY = 15.6
_REEL_BR_TALL_HUB = 8.4
_REEL_BR_SHORT_HUB = 7.2
_REEL_BR_RIM_THICK = 0.85
_REEL_BR_SPINDLE_R = 2.65
_REEL_BR_HUB_THICK = 0.88
_REEL_BR_COLLAR_R = 3.75
_REEL_BR_COLLAR_BAND = 0.55
_REEL_BR_TEETH = 6
_REEL_BR_TOOTH_HALF_W = 0.42
_REEL_BR_PACK_GAP = 0.45
_REEL_BR_PACK_MIN_OFF = 1.10
_REEL_BR_PACK_MAX_INSET = 0.60
_REEL_BR_PACK_EDGE = 0.90
_REEL_BR_GROOVE_START = 0.80
_REEL_BR_GROOVE_PERIOD = 1.75
_REEL_BR_GROOVE_W = 0.44
_REEL_BR_RING_BIAS = 0.28
_REEL_BR_RIBBON_Y_OFF = 3
_REEL_BR_PULSE_STEP = 3
_REEL_BR_PULSE_MOD = 6

_REEL_QUAD_TALL_CAVITY = 17.2
_REEL_QUAD_SHORT_CAVITY = 15.2
_REEL_QUAD_TALL_HUB = 8.0
_REEL_QUAD_SHORT_HUB = 7.0
_REEL_QUAD_RIM_THICK = 2.35
_REEL_QUAD_SPINDLE_R = 2.15
_REEL_QUAD_HUB_THICK = 2.25
_REEL_QUAD_TEETH = 3
_REEL_QUAD_TOOTH_HALF_W = 1.05
_REEL_QUAD_TOOTH_IN_OFF = 0.35
_REEL_QUAD_COLLAR_OFF = 1.45
_REEL_QUAD_PACK_GAP = 0.80
_REEL_QUAD_PACK_MIN_OFF = 2.05
_REEL_QUAD_PACK_MAX_INSET = 3.20
_REEL_QUAD_PACK_EDGE = 1.55
_REEL_QUAD_GROOVE_STEP = 2.10
_REEL_QUAD_RIBBON_Y_OFF = 2

_VU_MAX_SEGS = 21
_VU_WIDE_SCALE_SEGS = 19
_VU_FADE_S = 0.30
_VU_FLOOR_EPS = 0.001
_VU_LOG_MIN = 0.01
_VU_LOG_SCALE = 20.0
_VU_LOG_OFFSET = 3.0
_VU_HOT_FRAC = 0.86
_VU_WARM_FRAC = 0.68
_VU_SCALE_HOT_V = 0.89
_VU_PEAK_TOL = 1e-6
_VU_FULL_MARKS: tuple[tuple[str, float], ...] = (
    ("-20", 0.10),
    ("-10", 0.316),
    ("-5", 0.562),
    ("-3", 0.708),
    ("0", 0.891),
    ("+3", 1.0),
)
_VU_COMPACT_MARKS: tuple[tuple[str, float], ...] = (
    ("-20", 0.10),
    ("-5", 0.562),
    ("0", 0.85),
    ("+3", 1.0),
)
_LEVELS_WIDE_COL_W = 15

_MANIFEST_WIDE_INNER = 33
_MANIFEST_MIN_ROWS = 1
_JCARD_WIDE_INNER = 33
_JCARD_COMPACT_FOOTER_W = 30
_JCARD_SPACER_MIN_H = 21
_JCARD_RULE_MIN_H = 22
_JCARD_MIN_NAME_GAP = 5
_JCARD_MIN_RIGHT_W = 4
_LIVE_PAGE_WIDE_W = 33
_LIVE_PAGE_MAX_CHIPS = 4
_LIVE_PAGE_LOCK_MIN_ROW = 13
_TICKER_WIDE_W = 33
_TICKER_FULL_TS_LEN = 8
_HEADER_WIDE_W = 152
_HEADER_MODEL_WIDE_MAX = 16
_HEADER_MODEL_NARROW_MAX = 11
_HEADER_MIN_CMD_W = 10
_PROG_CAPTION_MIN_H = 4
_PROG_SUB_STEPS = 8
_PROG_BAR_BRACKETS = 2
_STOPPING_RPM_MIN_RATE = 0.05
_STOPPING_RPM_MAX = 110.0
_ACTIVE_KEY_LED = "▬▬▬▬"
_INACTIVE_KEY_LED = "────"
_OFF_MODELS = frozenset({"", "off", "none", "-"})

_SUB_BLOCKS: tuple[str, ...] = ("", "▏", "▎", "▍", "▌", "▋", "▊", "▉", "█")
_SPECTRUM_STOPS: tuple[int, ...] = (
    pal.GOLD,
    pal.ORANGE,
    pal.CORAL,
    pal.MAGENTA,
    pal.LILAC,
    pal.BLUE,
    pal.CYAN,
)
_REC_BANNER_STOPS: tuple[int, ...] = (pal.CORAL, pal.MAGENTA, pal.LILAC, pal.MAGENTA, pal.CORAL)
_REW_BANNER_STOPS: tuple[int, ...] = (pal.BLUE, pal.LILAC, pal.CYAN)
_PLAY_HAIRLINE_STOPS: tuple[int, ...] = (pal.CYAN, pal.BLUE, pal.LILAC, pal.CYAN)
_REC_HAIRLINE_STOPS: tuple[int, ...] = (pal.CORAL, pal.MAGENTA, pal.LILAC, pal.CORAL)
_REW_HAIRLINE_STOPS: tuple[int, ...] = (pal.BLUE, pal.LILAC, pal.CYAN)

_TRANSPORT_KEYS: tuple[tuple[str, str, int], ...] = (
    ("▸ PLAY", "side A", pal.CYAN),
    ("┃┃ HOLD", "pause", pal.ORANGE),
    ("● REC", "side B", pal.CORAL),
    ("◂◂ REW", "verify", pal.LILAC),
    ("▲ EJECT", "flip", pal.GOLD),
)

_BADGE_COLORS: dict[str, int] = {
    "ING": pal.BLUE,
    "PRO": pal.BLUE,
    "SCR": pal.BLUE,
    "PAR": pal.CYAN,
    "ESC": pal.CYAN,
    "FLA": pal.CYAN,
    "COM": pal.TEAL,
    "LAN": pal.TEAL,
    "PII": pal.TEAL,
    "QUA": pal.TEAL,
    "SKE": pal.GREEN,
    "CAT": pal.GREEN,
    "CLU": pal.GREEN,
    "CTX": pal.MAGENTA,
    "SYN": pal.MAGENTA,
    "VET": pal.GOLD,
    "JDG": pal.ORANGE,
    "C2M": pal.LILAC,
}

_ELEMENT_CHIPS: dict[str, tuple[int, str]] = {
    "picture": (pal.BLUE, "pic"),
    "text": (pal.TEAL, "txt"),
    "list_item": (pal.TEAL, "txt"),
    "title": (pal.LILAC, "hdr"),
    "section_header": (pal.LILAC, "hdr"),
    "table": (pal.CYAN, "tbl"),
    "caption": (pal.GOLD, "cap"),
}


@dataclass(frozen=True, slots=True)
class _ModeTheme:
    status_pill: str
    deck_badge: str
    mode_tag: str
    tuner_tag: str
    accent: int
    active_key: int
    rpm_base: int
    spin_dir: float
    fft_energy: float
    banner_suffix: str
    direction_tag: str


_MODE_THEMES: dict[TransportMode, _ModeTheme] = {
    "standby": _ModeTheme(
        status_pill="STANDBY",
        deck_badge="STANDBY",
        mode_tag="IDLE",
        tuner_tag="STANDBY",
        accent=pal.SLATE,
        active_key=-1,
        rpm_base=0,
        spin_dir=0.0,
        fft_energy=0.18,
        banner_suffix="FFT-22 BRIDGE",
        direction_tag="",
    ),
    "play": _ModeTheme(
        status_pill="PLAY",
        deck_badge="PLAY",
        mode_tag="PLAY",
        tuner_tag="READ · CURATE",
        accent=pal.CYAN,
        active_key=0,
        rpm_base=112,
        spin_dir=-1.0,
        fft_energy=0.90,
        banner_suffix="FFT-22 BRIDGE",
        direction_tag="▸▸ PLAY",
    ),
    "rec": _ModeTheme(
        status_pill="REC",
        deck_badge="REC",
        mode_tag="REC",
        tuner_tag="WRITE · CHECK",
        accent=pal.CORAL,
        active_key=2,
        rpm_base=118,
        spin_dir=-1.0,
        fft_energy=1.02,
        banner_suffix="REC FFT-22",
        direction_tag="● REC",
    ),
    "flip": _ModeTheme(
        status_pill="FLIP",
        deck_badge="FLIP",
        mode_tag="HOLD",
        tuner_tag="AUTO REVERSE",
        accent=pal.GOLD,
        active_key=1,
        rpm_base=0,
        spin_dir=0.0,
        fft_energy=0.34,
        banner_suffix="FFT-22 BRIDGE",
        direction_tag="┃┃ HOLD",
    ),
    "rew": _ModeTheme(
        status_pill="REWIND",
        deck_badge="REWIND",
        mode_tag="REW",
        tuner_tag="REWIND",
        accent=pal.LILAC,
        active_key=3,
        rpm_base=734,
        spin_dir=1.0,
        fft_energy=0.54,
        banner_suffix="REW FFT-22",
        direction_tag="◂◂ REWIND",
    ),
    "stopping": _ModeTheme(
        status_pill="STOPPING",
        deck_badge="STOPPING",
        mode_tag="HOLD",
        tuner_tag="SAVING BATCH",
        accent=pal.ORANGE,
        active_key=1,
        rpm_base=22,
        spin_dir=-0.15,
        fft_energy=0.36,
        banner_suffix="FFT-22 BRIDGE",
        direction_tag="┃┃ SAVING",
    ),
    "done": _ModeTheme(
        status_pill="LOCKED",
        deck_badge="LOCKED",
        mode_tag="DONE",
        tuner_tag="LOCKED",
        accent=pal.GREEN,
        active_key=3,
        rpm_base=0,
        spin_dir=0.0,
        fft_energy=0.34,
        banner_suffix="FFT-22 LOCKED",
        direction_tag="✓ LOCKED",
    ),
    "error": _ModeTheme(
        status_pill="ERROR",
        deck_badge="FAULT",
        mode_tag="ERR",
        tuner_tag="SIGNAL LOSS",
        accent=pal.CORAL,
        active_key=4,
        rpm_base=0,
        spin_dir=0.0,
        fft_energy=0.20,
        banner_suffix="SIGNAL FAULT",
        direction_tag="✗ FAULT",
    ),
}


@dataclass(frozen=True, slots=True)
class _RenderFrame:
    state: CassetteState
    layout: CassetteLayout
    theme: _ModeTheme
    stages: tuple[CassetteStage, ...]
    elapsed: float
    active_stage_idx: int
    wind_frac: float
    side_accent: int
    peak_db: float
    mini_vu_l: float
    mini_vu_r: float
    vu_read: float
    vu_write: float
    vu_read_peak: float
    vu_write_peak: float
    fft_snap: fft_engine.FftSnapshot


@dataclass(frozen=True, slots=True)
class _ReelSpec:
    cx: float
    cy: float
    r_cavity: float
    r_hub: float
    r_pack: float
    angle: float
    spoke_color: int
    squash_x: float = 1.0
    mode: TransportMode = "play"


@dataclass(frozen=True, slots=True)
class _FlipKinematics:
    p: float
    u: float
    theta: float
    s: float
    edge_cols: int
    side: Literal["A", "B"]
    flank_on_right: bool
    rim_u: float


@dataclass(frozen=True, slots=True)
class _FaceParams:
    side: Literal["A", "B"]
    s: float
    wind: float
    is_flip: bool


@dataclass(frozen=True, slots=True)
class _BayParams:
    side: Literal["A", "B"]
    wind: float
    squash_x: float
    fft_w: int
    oblique: bool
    is_flip: bool


@dataclass(frozen=True, slots=True)
class _CavitySpec:
    cx_l_dot: float
    cx_r_dot: float
    cy_vis: float
    r_cavity: float
    fft_rel_x: int
    fft_w: int
    fft_h: int
    squash_x: float


@dataclass(frozen=True, slots=True)
class _VuSpec:
    col: int
    row: int
    width: int
    label: str
    pill_bg: int
    level: float
    peak: float
    cool_start: int
    cool_end: int


def render_cassette(
    state: CassetteState,
    *,
    width: int = CASSETTE_FULL_W,
    height: int = CASSETTE_FULL_H,
) -> cv.DeckCanvas:
    """Render the full-screen Cassette Signal Deck onto a deterministic `DeckCanvas`."""
    layout = build_cassette_layout(width, height)
    frame = _build_frame(state, layout)
    scr = cv.DeckCanvas(layout.width, layout.height, fill_bg=pal.BG)

    _draw_header(scr, frame)
    _draw_manifest(scr, frame)
    _draw_jcard(scr, frame)
    _draw_tuner(scr, frame)
    _draw_deck(scr, frame)
    _draw_lcd(scr, frame)
    _draw_transport_keys(scr, frame)
    _draw_progress(scr, frame)
    _draw_levels(scr, frame)
    _draw_live_page(scr, frame)
    _draw_ticker(scr, frame)
    _draw_status_bar(scr, frame)
    return scr


def _finite(value: float, default: float = 0.0) -> float:
    return value if math.isfinite(value) else default


def _sanitize_live_page(lp: CassetteLivePage | None) -> CassetteLivePage | None:
    if lp is None:
        return None
    elements = tuple(
        replace(
            el,
            left=_finite(el.left),
            top=_finite(el.top),
            right=_finite(el.right),
            bottom=_finite(el.bottom),
        )
        for el in lp.elements
    )
    return replace(
        lp,
        width_pt=max(0.0, _finite(lp.width_pt)),
        height_pt=max(0.0, _finite(lp.height_pt)),
        elements=elements,
    )


def _sanitize_state(state: CassetteState) -> CassetteState:
    stages = tuple(replace(st, duration_s=max(0.0, _finite(st.duration_s))) for st in state.stages)
    return replace(
        state,
        flip_progress=cv.clamp(_finite(state.flip_progress)),
        started_at=_finite(state.started_at),
        now=_finite(state.now),
        recent_rate=max(0.0, _finite(state.recent_rate)),
        wind_frac=cv.clamp(_finite(state.wind_frac)),
        stages=stages,
        live_page=_sanitize_live_page(state.live_page),
        angle_l=None if state.angle_l is None else _finite(state.angle_l),
        angle_r=None if state.angle_r is None else _finite(state.angle_r),
        mode_age=max(0.0, _finite(state.mode_age, 1.0)),
    )


def _activity_for(state: CassetteState) -> float:
    if state.mode == "standby":
        return _ACT_STANDBY
    if state.mode == "done":
        return _ACT_DONE
    rate_u = cv.clamp(state.recent_rate / _FFT_RATE_NORM)
    return cv.clamp(_ACT_BASE + _ACT_RATE_SPAN * rate_u, _ACT_MIN, 1.0)


def _compute_levels_vu(state: CassetteState, activity: float) -> tuple[float, float, float, float]:
    now = state.now
    mode = state.mode
    r_raw = fft_engine.vu_raw(now, mode=mode, activity=activity, channel=0)
    w_raw = fft_engine.vu_raw(now, mode=mode, activity=activity, channel=1)
    r_pk = fft_engine.vu_peak(now, mode=mode, activity=activity, channel=0)
    w_pk = fft_engine.vu_peak(now, mode=mode, activity=activity, channel=1)
    prev = state.prev_mode
    if prev is not None and prev != mode and state.mode_age < _VU_FADE_S:
        mix_u = cv.smooth(state.mode_age / _VU_FADE_S)
        inv_u = 1.0 - mix_u
        pr_raw = fft_engine.vu_raw(now, mode=prev, activity=activity, channel=0)
        pw_raw = fft_engine.vu_raw(now, mode=prev, activity=activity, channel=1)
        pr_pk = fft_engine.vu_peak(now, mode=prev, activity=activity, channel=0)
        pw_pk = fft_engine.vu_peak(now, mode=prev, activity=activity, channel=1)
        r_raw = pr_raw * inv_u + r_raw * mix_u
        w_raw = pw_raw * inv_u + w_raw * mix_u
        r_pk = pr_pk * inv_u + r_pk * mix_u
        w_pk = pw_pk * inv_u + w_pk * mix_u
    return r_raw, w_raw, max(r_raw, r_pk), max(w_raw, w_pk)


def _build_frame(state: CassetteState, layout: CassetteLayout) -> _RenderFrame:
    clean = _sanitize_state(state)
    theme = _MODE_THEMES[clean.mode]
    stages = _normalize_stages(clean.stages)
    elapsed = max(0.0, _finite(clean.now - clean.started_at))
    active_idx = max(0, min(_STAGE_COUNT - 1, clean.active_stage_idx))
    wind = clean.wind_frac
    side_accent = pal.CYAN if clean.side == "A" else pal.MAGENTA

    activity = _activity_for(clean)
    fft_snap = (
        clean.fft_snapshot
        if clean.fft_snapshot is not None
        else fft_engine.eval_fft_at(
            clean.now,
            mode=clean.mode,
            activity=activity,
            mode_age=clean.mode_age,
            prev_mode=clean.prev_mode,
        )
    )
    mini_vu_l, mini_vu_r, peak_db = fft_engine.fft_stereo_vu(fft_snap)
    vu_read, vu_write, vu_read_peak, vu_write_peak = _compute_levels_vu(clean, activity)

    return _RenderFrame(
        state=clean,
        layout=layout,
        theme=theme,
        stages=stages,
        elapsed=elapsed,
        active_stage_idx=active_idx,
        wind_frac=wind,
        side_accent=side_accent,
        peak_db=peak_db,
        mini_vu_l=mini_vu_l,
        mini_vu_r=mini_vu_r,
        vu_read=vu_read,
        vu_write=vu_write,
        vu_read_peak=vu_read_peak,
        vu_write_peak=vu_write_peak,
        fft_snap=fft_snap,
    )


def _normalize_stages(stages: tuple[CassetteStage, ...]) -> tuple[CassetteStage, ...]:
    by_idx = {st.index: st for st in stages if 0 <= st.index < _STAGE_COUNT}
    ordered: list[CassetteStage] = []
    for idx, (code, name, side) in enumerate(STAGE_SPECS):
        existing = by_idx.get(idx)
        if existing is not None:
            ordered.append(existing)
        else:
            ordered.append(
                CassetteStage(
                    index=idx,
                    code=code,
                    name=name,
                    side=side,
                    done=0,
                    total=0,
                    cached=0,
                    failed=0,
                    duration_s=0.0,
                    status="pending",
                )
            )
    return tuple(ordered)


def _split_compact_hours(whole: int) -> tuple[int, int]:
    capped = min(whole, _MAX_CLOCK_S)
    hours = capped // _SECONDS_PER_HOUR
    mins = (capped % _SECONDS_PER_HOUR) // _SECONDS_PER_MINUTE
    return hours, mins


def _fmt_header_clock(elapsed: float) -> str:
    whole = max(0, int(_finite(elapsed)))
    if whole >= _HUNDRED_HOURS_S:
        hours, mins = _split_compact_hours(whole)
        return f"T+ {hours:03d}:{mins:02d}"
    if whole >= _SECONDS_PER_HOUR:
        hours, rem = divmod(whole, _SECONDS_PER_HOUR)
        mins, secs = divmod(rem, _SECONDS_PER_MINUTE)
        return f"T+ {hours:02d}:{mins:02d}:{secs:02d}"
    mins, secs = divmod(whole, _SECONDS_PER_MINUTE)
    return f"T+ {mins:02d}:{secs:02d}"


def _fmt_stage_duration(seconds: float) -> str:
    safe_s = _finite(seconds)
    if safe_s <= 0.0:
        return "0.0s"
    if safe_s < _SUBSECOND_THRESHOLD_S:
        return f"{safe_s:.2f}s"
    if safe_s < _MINUTE_FORMAT_THRESHOLD_S:
        return f"{safe_s:.1f}s"
    whole = int(safe_s)
    if whole >= _SECONDS_PER_HOUR:
        hours = whole // _SECONDS_PER_HOUR
        mins = (whole % _SECONDS_PER_HOUR) // _SECONDS_PER_MINUTE
        return f"{hours}h{mins:02d}m"
    mins, secs = divmod(whole, _SECONDS_PER_MINUTE)
    return f"{mins:02d}:{secs:02d}"


def _fmt_compact_num(value: int) -> str:
    val = max(0, value)
    if val < _COMPACT_NUM_THRESHOLD:
        return str(val)
    if val < _MILLION:
        return f"{val // _THOUSAND}k"
    if val < _BILLION:
        return f"{val // _MILLION}M"
    return f"{min(_MAX_COMPACT_PREFIX, val // _BILLION)}G"


def _fmt_count(value: int) -> str:
    val = max(0, value)
    if val <= _MAX_EXACT_COUNT:
        return f"{val:,}"
    if val < _MILLION:
        return f"{val / _THOUSAND:.1f}k"
    if val < _BILLION:
        return f"{val / _MILLION:.2f}M"
    return f"{val / _BILLION:.2f}B"


# ---------------------------------------------------------------------------
# 1. Header Bar
# ---------------------------------------------------------------------------


def _draw_header(scr: cv.DeckCanvas, frame: _RenderFrame) -> None:
    _, y, w, _ = frame.layout.header
    state = frame.state
    scr.fill(0, y, w, 1, " ", pal.ICE, pal.DEEP)

    x = scr.put(0, y, "◢", pal.CYAN, pal.DEEP)
    x = scr.put(x, y, " C2M ", pal.DEEP, pal.CYAN, bold=True)
    x = scr.put(x, y, "◤", pal.CYAN, pal.LILAC)
    x = scr.put(x, y, " SIGNAL DECK ", pal.DEEP, pal.LILAC, bold=True)
    x = scr.put(x, y, "◤", pal.LILAC, pal.DEEP)
    x = scr.put(x, y, " \u276f ", pal.LILAC, pal.DEEP, bold=True)

    clock_txt = f" {_fmt_header_clock(frame.elapsed)} "
    clock_x = w - cv.cell_w(clock_txt)
    scr.put(clock_x - 1, y, "◢", pal.BLUE, pal.DEEP)
    scr.put(clock_x, y, clock_txt, pal.DEEP, pal.BLUE, bold=True)

    models_left = _draw_model_pills(scr, frame, right_limit=clock_x - 3)
    cmd_room = max(_HEADER_MIN_CMD_W, models_left - x - 2)
    cmd_str = state.command or "c2m make"
    scr.put(x, y, cv.fit(cmd_str, cmd_room), pal.ICE, pal.DEEP)


def _draw_model_pills(scr: cv.DeckCanvas, frame: _RenderFrame, *, right_limit: int) -> int:
    state = frame.state
    y = frame.layout.header[1]
    max_name = _HEADER_MODEL_WIDE_MAX if frame.layout.width >= _HEADER_WIDE_W else _HEADER_MODEL_NARROW_MAX
    stage_code = STAGE_SPECS[frame.active_stage_idx][0]
    specs: tuple[tuple[str, str, int, bool], ...] = (
        ("READ", state.read_model, pal.CYAN, state.side == "A"),
        ("GEN", state.gen_model, pal.MAGENTA, stage_code in ("CTX", "SYN")),
        ("JUDGE", state.judge_model, pal.GOLD, stage_code in ("VET", "JDG")),
    )
    rx = right_limit
    for label, raw_model, dot_col, hot in reversed(specs):
        model = raw_model.strip()
        is_off = model.lower() in _OFF_MODELS
        shown = cv.fit(model or "off", max_name)
        name_fg = pal.SLATE if is_off else (pal.ICE if hot else pal.BODY)
        dot_ch = "○" if is_off else "●"
        dot_fg = pal.SLATE if is_off else dot_col

        rx = scr.rput(rx, y, shown, name_fg, pal.DEEP, bold=hot and not is_off) - 1
        rx = scr.rput(rx, y, dot_ch, dot_fg, pal.DEEP, bold=not is_off) - 1
        rx = scr.rput(rx, y, label, pal.DIM, pal.DEEP) - 2
    return rx


# ---------------------------------------------------------------------------
# 2. Manifest Panel
# ---------------------------------------------------------------------------


def _draw_manifest(scr: cv.DeckCanvas, frame: _RenderFrame) -> None:
    mx, my, mw, mh = frame.layout.manifest
    state = frame.state
    right_lbl = state.workspace_label or "inbox/"
    scr.panel(mx, my, mw, mh, "MANIFEST", pal.BLUE, right=right_lbl, right_fg=pal.DIM, bg=pal.PANEL)

    inner_w = mw - 2
    wide = inner_w >= _MANIFEST_WIDE_INNER
    hdr_y = my + 1
    scr.put(mx + 2, hdr_y, "FILE", pal.SLATE, pal.PANEL)
    if wide:
        scr.put(mx + mw - 16, hdr_y, "  PP KIND LANG", pal.SLATE, pal.PANEL)
    else:
        scr.put(mx + mw - 11, hdr_y, "  PP KIND", pal.SLATE, pal.PANEL)

    docs = state.docs
    if not docs:
        cy = my + mh // 2
        placeholder = "awaiting workspace manifest"
        if inner_w >= len(placeholder):
            _put_centered(scr, (mx + 1, cy - 1, inner_w), placeholder, (pal.DIM, pal.PANEL, False))
        else:
            _put_centered(scr, (mx + 1, cy - 2, inner_w), "awaiting workspace", (pal.DIM, pal.PANEL, False))
            _put_centered(scr, (mx + 1, cy - 1, inner_w), "manifest", (pal.DIM, pal.PANEL, False))
        _put_centered(
            scr, (mx + 1, cy + 1, inner_w), "pdf · epub · scan · html", (pal.SLATE, pal.PANEL, False)
        )
        return

    max_rows = max(_MANIFEST_MIN_ROWS, mh - 4)
    visible = _visible_docs(docs, max_rows)
    for idx, doc in enumerate(visible):
        _draw_manifest_row(scr, doc, (mx, my + 2 + idx, mw), wide=wide, side_accent=frame.side_accent)

    total_pages = sum(doc.pages or 0 for doc in docs)
    langs = _unique_langs(docs)
    lang_tail = f" · {' '.join(langs[:3])}" if langs and wide else ""
    summary = f"{len(docs)} files · {total_pages:,} pages{lang_tail}"
    scr.put(mx + 2, my + mh - 2, cv.fit(summary, inner_w - 2), pal.DIM, pal.PANEL)


def _visible_docs(docs: tuple[CassetteDoc, ...], max_rows: int) -> tuple[CassetteDoc, ...]:
    if len(docs) <= max_rows:
        return docs
    active_idx = next((idx for idx, doc in enumerate(docs) if doc.status == "active"), -1)
    if active_idx < 0:
        return docs[-max_rows:]
    half = max_rows // 2
    start = max(0, min(len(docs) - max_rows, active_idx - half))
    return docs[start : start + max_rows]


def _unique_langs(docs: tuple[CassetteDoc, ...]) -> list[str]:
    seen: list[str] = []
    for doc in docs:
        code = doc.lang.strip()
        if code and code not in seen:
            seen.append(code)
    return seen


def _draw_manifest_row(
    scr: cv.DeckCanvas,
    doc: CassetteDoc,
    row_rect: tuple[int, int, int],
    *,
    wide: bool,
    side_accent: int,
) -> None:
    mx, ry, mw = row_rect
    is_active = doc.status == "active"
    row_bg = pal.SEL if is_active else pal.PANEL
    if is_active:
        scr.fill(mx + 1, ry, mw - 2, 1, " ", pal.ICE, row_bg)

    icon, icon_fg, name_fg = _manifest_row_style(doc.status, side_accent)
    scr.put(mx + 2, ry, icon, icon_fg, row_bg, bold=is_active or doc.status == "quarantined")

    tail_w = 17 if wide else 12
    name_w = max(6, mw - tail_w - 4)
    scr.put(mx + 4, ry, cv.fit(doc.name, name_w), name_fg, row_bg, bold=is_active)

    pp_str = f"{_fmt_compact_num(doc.pages):>4}" if doc.pages is not None else "   \u2013"
    pp_fg = pal.CYAN if doc.pages is not None else pal.SLATE
    kind_str = cv.fit(doc.kind or "doc", 4)
    kind_fg = pal.GOLD if (is_active or doc.kind == "scan") else pal.DIM

    if wide:
        scr.put(mx + mw - 16, ry, pp_str, pp_fg, row_bg, bold=is_active)
        scr.put(mx + mw - 11, ry, kind_str, kind_fg, row_bg, bold=is_active)
        scr.put(mx + mw - 6, ry, cv.fit(doc.lang or "\u2013", 3), pal.DIM, row_bg)
    else:
        scr.put(mx + mw - 11, ry, pp_str, pp_fg, row_bg, bold=is_active)
        scr.put(mx + mw - 6, ry, kind_str, kind_fg, row_bg, bold=is_active)


def _manifest_row_style(
    status: Literal["done", "active", "pending", "quarantined"],
    side_accent: int,
) -> tuple[str, int, int]:
    if status == "done":
        return "✓", pal.GREEN, pal.BODY
    if status == "active":
        return "▸", side_accent, pal.WHITE
    if status == "quarantined":
        return "✗", pal.CORAL, pal.CORAL
    return "○", pal.SLATE, pal.DIM


# ---------------------------------------------------------------------------
# 3. J-CARD · C-17 Panel
# ---------------------------------------------------------------------------


def _draw_jcard(scr: cv.DeckCanvas, frame: _RenderFrame) -> None:
    jx, jy, jw, jh = frame.layout.jcard
    scr.panel(jx, jy, jw, jh, "J-CARD", pal.LILAC, right="C-17", right_fg=pal.GOLD, bg=pal.PANEL)

    inner_h = jh - 2
    inner_w = jw - 2
    wide = inner_w >= _JCARD_WIDE_INNER

    row = jy + 1
    _draw_jcard_side_header(scr, (jx, row, jw), side="A")
    row += 1
    for st in frame.stages[:_SIDE_A_COUNT]:
        _draw_jcard_row(scr, st, (jx, row, jw), wide=wide, side_accent=frame.side_accent)
        row += 1

    if inner_h >= _JCARD_SPACER_MIN_H:
        row += 1

    _draw_jcard_side_header(scr, (jx, row, jw), side="B")
    row += 1
    for st in frame.stages[_SIDE_A_COUNT:]:
        _draw_jcard_row(scr, st, (jx, row, jw), wide=wide, side_accent=frame.side_accent)
        row += 1

    footer_y = jy + jh - 2
    if inner_h >= _JCARD_RULE_MIN_H and row < footer_y:
        scr.hline(jx + 1, footer_y - 1, jw - 2, "─", pal.LINE, pal.PANEL)

    compact_footer = inner_w < _JCARD_COMPACT_FOOTER_W
    clock_str = _fmt_header_clock(frame.elapsed)[3:]
    total_str = f"T+ {clock_str}" if compact_footer else f"total {clock_str}"
    status_lbl, status_fg = _jcard_footer_status(frame, compact=compact_footer)
    right_x = scr.rput(jx + jw - 2, footer_y, status_lbl, status_fg, pal.PANEL, bold=status_fg != pal.DIM)
    scr.put(jx + 2, footer_y, cv.fit(total_str, max(4, right_x - (jx + 2) - 1)), pal.DIM, pal.PANEL)


def _draw_jcard_side_header(
    scr: cv.DeckCanvas, row_rect: tuple[int, int, int], *, side: Literal["A", "B"]
) -> None:
    jx, ry, jw = row_rect
    pill_bg = pal.BLUE if side == "A" else pal.LILAC
    desc = " read · curate" if side == "A" else " write · check"
    count_str = "13" if side == "A" else "4"
    x = scr.pill(jx + 2, ry, f"SIDE {side}", pill_bg, pal.DEEP, bold=True)
    count_x = scr.rput(jx + jw - 2, ry, count_str, pal.SLATE, pal.PANEL)
    desc_room = max(0, count_x - x - 1)
    if desc_room > 0:
        scr.put(x, ry, cv.fit(desc, desc_room), pal.DIM, pal.PANEL)


def _draw_jcard_row(
    scr: cv.DeckCanvas,
    st: CassetteStage,
    row_rect: tuple[int, int, int],
    *,
    wide: bool,
    side_accent: int,
) -> None:
    jx, ry, jw = row_rect
    is_active = st.status == "active"
    row_bg = pal.SEL if is_active else pal.PANEL
    if is_active:
        scr.fill(jx + 1, ry, jw - 2, 1, " ", pal.ICE, row_bg)

    icon, icon_fg, name_fg = _jcard_row_style(st.status, side_accent)
    num_fg = side_accent if is_active else (pal.DIM if st.status == "done" else pal.SLATE)
    scr.put(jx + 2, ry, icon, icon_fg, row_bg, bold=is_active or st.status == "failed")
    scr.put(jx + 4, ry, f"{st.index + 1:02d}", num_fg, row_bg, bold=is_active)

    right_txt, right_fg = _jcard_right_metric(st, wide=wide, side_accent=side_accent)
    max_right = max(_JCARD_MIN_RIGHT_W, (jx + jw - 2) - (jx + 7) - _JCARD_MIN_NAME_GAP)
    right_txt = cv.fit(right_txt, max_right)
    right_x = scr.rput(jx + jw - 2, ry, right_txt, right_fg, row_bg, bold=is_active or st.status == "failed")
    name_w = max(_JCARD_MIN_RIGHT_W, right_x - (jx + 7) - 1)
    scr.put(jx + 7, ry, cv.fit(st.name, name_w), name_fg, row_bg, bold=is_active)


def _jcard_row_style(
    status: Literal["pending", "active", "done", "failed"],
    side_accent: int,
) -> tuple[str, int, int]:
    if status == "done":
        return "✓", pal.GREEN, pal.BODY
    if status == "active":
        return "▸", side_accent, pal.WHITE
    if status == "failed":
        return "✗", pal.CORAL, pal.CORAL
    return "·", pal.SLATE, pal.SLATE


def _jcard_right_metric(
    st: CassetteStage,
    *,
    wide: bool,
    side_accent: int,
) -> tuple[str, int]:
    if st.status == "active":
        counter = f"{_fmt_compact_num(st.done)}/{_fmt_compact_num(st.total)}" if st.total > 0 else "live"
        if wide and st.duration_s > 0.0:
            return f"{counter} {_fmt_stage_duration(st.duration_s)}", side_accent
        return counter, side_accent
    if st.status == "done":
        dur = _fmt_stage_duration(st.duration_s)
        if wide and st.done > 0:
            return f"{_fmt_compact_num(st.done)} {dur}", pal.DIM
        return dur, pal.DIM
    if st.status == "failed":
        return f"{_fmt_compact_num(st.failed)} err" if st.failed > 0 else "fail", pal.CORAL
    return "—", pal.GUTTER


def _jcard_footer_status(frame: _RenderFrame, *, compact: bool) -> tuple[str, int]:
    done_n = sum(1 for st in frame.stages if st.status == "done")
    failed_n = sum(1 for st in frame.stages if st.status == "failed")
    if failed_n > 0:
        return f"{failed_n} fault", pal.CORAL
    if frame.state.mode == "done" or done_n == _STAGE_COUNT:
        return "settled" if compact else "17/17 settled", pal.GREEN
    if frame.state.mode == "standby":
        return "standby", pal.DIM
    if compact:
        return f"{done_n}/17 · {frame.state.side}", frame.side_accent
    return f"{done_n}/17 · side {frame.state.side}", frame.side_accent


# ---------------------------------------------------------------------------
# 4. TUNER · 88-108 FM Panel
# ---------------------------------------------------------------------------


def _flip_ease(progress: float) -> float:
    pc = cv.clamp(progress)
    return _FLIP_LINEAR_WEIGHT * pc + _FLIP_SMOOTH_WEIGHT * cv.smooth(pc)


def _compute_flip_kinematics(progress: float) -> _FlipKinematics:
    pc = cv.clamp(progress)
    u = _flip_ease(pc)
    theta = math.pi * u
    s = abs(math.cos(theta))
    edge_cols = round(_FLIP_EDGE_PEAK_COLS * math.sin(theta))
    side: Literal["A", "B"] = "A" if pc < _FLIP_MIDPOINT else "B"
    flank_on_right = pc < _FLIP_MIDPOINT
    rim_u = cv.smooth(cv.clamp((pc - _FLIP_RIM_START) / _FLIP_RIM_SPAN))
    return _FlipKinematics(
        p=pc,
        u=u,
        theta=theta,
        s=s,
        edge_cols=edge_cols,
        side=side,
        flank_on_right=flank_on_right,
        rim_u=rim_u,
    )


def _tuner_freq(frame: _RenderFrame) -> float:
    step = _FM_SPAN_MHZ / (_STAGE_COUNT - 1)
    if frame.state.mode == "flip":
        u = _flip_ease(frame.state.flip_progress)
        freq_a = _FM_MIN_MHZ + (_SIDE_A_COUNT - 1) * step
        freq_b = _FM_MIN_MHZ + _SIDE_A_COUNT * step
        return freq_a + (freq_b - freq_a) * u
    return _FM_MIN_MHZ + frame.active_stage_idx * step


def _tuner_station_frame(frame: _RenderFrame) -> tuple[_RenderFrame, bool]:
    if frame.state.mode != "flip":
        return frame, False
    p = frame.state.flip_progress
    if abs(p - _FLIP_MIDPOINT) < _TUNER_FLIP_MID_TOL:
        return replace(frame, active_stage_idx=-1), True
    idx = _SIDE_A_COUNT - 1 if p < _FLIP_MIDPOINT else _SIDE_A_COUNT
    accent = pal.CYAN if p < _FLIP_MIDPOINT else pal.MAGENTA
    return replace(frame, active_stage_idx=idx, side_accent=accent), False


def _draw_tuner(scr: cv.DeckCanvas, frame: _RenderFrame) -> None:
    tx, ty, tw, th = frame.layout.tuner
    freq = _tuner_freq(frame)
    state = frame.state
    tuner_tag = (
        state.active_stage_name.upper()
        if state.mode in ("play", "rec") and state.active_stage_name
        else frame.theme.tuner_tag
    )
    right_lbl = f"{freq:5.1f} FM // {tuner_tag}"
    right_fg = pal.DIM if state.mode == "standby" else pal.LILAC
    scr.panel(tx, ty, tw, th, "TUNER", pal.CYAN, right=right_lbl, right_fg=right_fg, bg=pal.PANEL)

    dial_x = tx + 3
    needle_f = _tuner_needle_col(dial_x, frame)
    needle_col = math.floor(needle_f)
    needle_ch = _subcell_needle_char(needle_f - needle_col)

    _draw_tuner_scale(scr, dial_x, ty + 1, needle_col)
    _draw_tuner_ruler(scr, dial_x, ty + 2, needle_col, braille=state.reel_style != "blocks")

    station_frame, at_mid = _tuner_station_frame(frame)
    div_x = dial_x + 2 + _SIDE_A_COUNT * _TUNER_STAGE_STEP
    if th >= _TUNER_FULL_H:
        _draw_tuner_markers(scr, station_frame, dial_x, ty + 3)
        _draw_tuner_codes(scr, station_frame, dial_x, ty + 4)
        if at_mid:
            scr.put(div_x, ty + 3, "▲", pal.GOLD, pal.PANEL, bold=True)
            scr.put(div_x, ty + 4, "┊", pal.GOLD, pal.PANEL, bold=True)
        _draw_tuner_wave(scr, frame, dial_x, ty + 5, needle_col)
    else:
        _draw_tuner_codes(scr, station_frame, dial_x, ty + 3)
        if at_mid:
            scr.put(div_x, ty + 3, "┊", pal.GOLD, pal.PANEL, bold=True)
        _draw_tuner_wave(scr, frame, dial_x, ty + 4, needle_col)

    if tx + 1 < needle_col < tx + tw - 1 and scr.ch[ty * scr.width + needle_col] == "─":
        scr.put(needle_col, ty, "┬", pal.CORAL, pal.PANEL, bold=True)
    if scr.ch[(ty + 1) * scr.width + needle_col] == " ":
        scr.put(needle_col, ty + 1, needle_ch, pal.CORAL, pal.PANEL, bold=True)
    scr.put(needle_col, ty + 2, needle_ch, pal.CORAL, pal.PANEL, bold=True)
    if th >= _TUNER_FULL_H and scr.ch[(ty + 3) * scr.width + needle_col] == " ":
        scr.put(needle_col, ty + 3, needle_ch, pal.CORAL, pal.PANEL, bold=True)


def _station_center_col(dial_x: int, stage_idx: int) -> int:
    base = dial_x + 2
    if stage_idx < _SIDE_A_COUNT:
        return base + stage_idx * _TUNER_STAGE_STEP + 1
    side_b_start = base + _SIDE_A_COUNT * _TUNER_STAGE_STEP + _TUNER_SIDE_B_GAP
    return side_b_start + (stage_idx - _SIDE_A_COUNT) * _TUNER_STAGE_STEP + 1


def _tuner_needle_col(dial_x: int, frame: _RenderFrame) -> float:
    state = frame.state
    if state.mode == "flip":
        x0 = float(_station_center_col(dial_x, _SIDE_A_COUNT - 1)) + _HALF_STEP
        x1 = float(_station_center_col(dial_x, _SIDE_A_COUNT)) + _HALF_STEP
        return x0 + (x1 - x0) * _flip_ease(state.flip_progress)
    return float(_station_center_col(dial_x, frame.active_stage_idx)) + _HALF_STEP


def _subcell_needle_char(frac: float) -> str:
    if frac < _NEEDLE_LEFT_THIRD:
        return "▏"
    if frac < _NEEDLE_RIGHT_THIRD:
        return "┃"
    return "▕"


def _draw_tuner_scale(scr: cv.DeckCanvas, dial_x: int, row: int, needle_col: int) -> None:
    for idx in range(_FM_MAJOR_TICKS):
        mhz = int(_FM_MIN_MHZ) + idx * 2
        cx = dial_x + round(idx * (_TUNER_DIAL_W - 1) / (_FM_MAJOR_TICKS - 1))
        lbl = str(mhz)
        x0 = max(dial_x, min(dial_x + _TUNER_DIAL_W - len(lbl), cx - len(lbl) // 2))
        near = abs(cx - needle_col) <= _TUNER_STAGE_STEP
        scr.put(x0, row, lbl, pal.CYAN if near else pal.BLUE, pal.PANEL, bold=near)


def _braille_tuner_cell(offset: int) -> int:
    span_cols = _TUNER_DIAL_W * _SUB_X - 1
    step = _FM_SPAN_MHZ / span_cols
    tol = step * _HALF_STEP + 1e-9
    bits = 0
    for dc in (0, 1):
        freq = _FM_MIN_MHZ + ((offset * _SUB_X + dc) / span_cols) * _FM_SPAN_MHZ
        if abs(freq - round(freq / 2.0) * 2.0) < tol:
            hgt = _BRAILLE_SUB_Y
        elif abs(freq - round(freq)) < tol:
            hgt = _BRAILLE_SUB_Y - 1
        elif abs(freq - round(freq * 2.0) / 2.0) < tol:
            hgt = _SUB_X
        elif abs(freq - round(freq * _BRAILLE_SUB_Y) / _BRAILLE_SUB_Y) < tol:
            hgt = 1
        else:
            hgt = 0
        for row_idx in range(_BRAILLE_SUB_Y - hgt, _BRAILLE_SUB_Y):
            bits |= _BRAILLE_BITS[row_idx][dc]
    return bits


def _draw_tuner_ruler(
    scr: cv.DeckCanvas,
    dial_x: int,
    row: int,
    needle_col: int,
    *,
    braille: bool = True,
) -> None:
    if braille:
        base_fg = pal.mix(pal.BLUE, pal.BG, 0.45)
        for offset in range(_TUNER_DIAL_W):
            bits = _braille_tuner_cell(offset)
            if not bits:
                continue
            col = dial_x + offset
            near = abs(col - needle_col) <= _TUNER_STAGE_STEP
            scr.put(col, row, chr(_BRAILLE_BASE + bits), pal.CYAN2 if near else base_fg, pal.PANEL)
        return
    for offset in range(_TUNER_DIAL_W):
        col = dial_x + offset
        near = abs(col - needle_col) <= _TUNER_STAGE_STEP
        if offset in _TUNER_MAJOR_COLS:
            scr.put(col, row, "│", pal.CYAN2 if near else pal.BLUE, pal.PANEL)
        elif offset in _TUNER_HALF_COLS:
            scr.put(col, row, "╷", pal.BLUE if near else pal.DIM, pal.PANEL)
        else:
            scr.put(col, row, "▁", pal.CYAN if near else pal.SLATE, pal.PANEL)


def _draw_tuner_markers(scr: cv.DeckCanvas, frame: _RenderFrame, dial_x: int, row: int) -> None:
    for st in frame.stages:
        cx = _station_center_col(dial_x, st.index)
        side_col = pal.LILAC if st.index >= _SIDE_A_COUNT else pal.BLUE
        if st.index == frame.active_stage_idx:
            scr.put(cx, row, "▲", pal.CYAN, pal.PANEL, bold=True)
        elif st.status == "done":
            scr.put(cx, row, "▴", side_col, pal.PANEL)
        elif st.status == "failed":
            scr.put(cx, row, "▴", pal.CORAL, pal.PANEL)
        else:
            scr.put(cx, row, "▴", pal.LINE, pal.PANEL)


def _draw_tuner_codes(scr: cv.DeckCanvas, frame: _RenderFrame, dial_x: int, row: int) -> None:
    divider_x = dial_x + 2 + _SIDE_A_COUNT * _TUNER_STAGE_STEP
    scr.put(divider_x, row, "┊", pal.GUTTER, pal.PANEL)
    for st in frame.stages:
        cx = _station_center_col(dial_x, st.index) - 1
        is_now = st.index == frame.active_stage_idx
        side_col = pal.LILAC if st.index >= _SIDE_A_COUNT else pal.BLUE
        fg = _tuner_code_color(st.status, is_now=is_now, side_col=side_col)
        scr.put(cx, row, st.code, fg, pal.PANEL, bold=is_now or st.status == "done")


def _tuner_code_color(
    status: Literal["pending", "active", "done", "failed"],
    *,
    is_now: bool,
    side_col: int,
) -> int:
    if is_now:
        return pal.CYAN
    if status == "failed":
        return pal.CORAL
    if status == "done":
        return side_col
    return pal.mix(side_col, pal.BG, 0.42)


def _draw_tuner_wave(
    scr: cv.DeckCanvas,
    frame: _RenderFrame,
    dial_x: int,
    row: int,
    needle_col: int,
) -> None:
    state = frame.state
    now = state.now
    live = state.mode in ("play", "rec", "rew")
    amp_base = (
        0.74 + 0.22 * math.sin(now * 1.7) * math.sin(now * 0.63)
        if state.mode in ("play", "rec")
        else (0.85 if state.mode == "rew" else 0.04)
    )
    steps = len(_TUNER_WAVE_BLOCKS)

    for offset in range(_TUNER_DIAL_W):
        col = dial_x + offset
        dx = abs(col - needle_col)
        peak = math.exp(-((dx / _TUNER_PEAK_SIGMA) ** 2))
        if not live:
            scr.put(col, row, _TUNER_WAVE_BLOCKS[0], pal.mix(pal.CYAN, pal.BG, 0.70), pal.PANEL)
            continue
        ph = offset * 0.42 - now * 7.5
        raw = (
            0.55 * math.sin(ph) + 0.30 * math.sin(ph * 2.7 + 1.3) + 0.15 * math.sin(ph * 6.1 + now * 3.0)
        ) * (0.75 + 0.25 * math.sin(offset * 0.074 + now))
        jitter = 0.78 + 0.22 * (0.5 + 0.5 * math.sin(offset * 1.93 + int(now * 12) * 0.71))
        carrier = cv.clamp(abs(raw) * amp_base * jitter + 0.40 * peak, 0.08, 0.98)
        glyph = _TUNER_WAVE_BLOCKS[min(steps - 1, int(carrier * steps))]
        fg = _tuner_wave_color(carrier, peak)
        scr.put(col, row, glyph, fg, pal.PANEL, bold=peak >= _TUNER_GLOW_BOLD)


def _tuner_wave_color(amp: float, peak: float) -> int:
    base = pal.mix(pal.BLUE, pal.CYAN, cv.clamp(0.25 + 0.75 * amp))
    if peak >= _TUNER_PEAK_ICE:
        glow = (peak - _TUNER_PEAK_ICE) / (1.0 - _TUNER_PEAK_ICE)
        return pal.mix(pal.CYAN2, pal.ICE, glow * 0.75)
    if peak >= _TUNER_PEAK_CYAN2:
        glow = (peak - _TUNER_PEAK_CYAN2) / (_TUNER_PEAK_ICE - _TUNER_PEAK_CYAN2)
        return pal.mix(base, pal.CYAN2, glow)
    return base


# ---------------------------------------------------------------------------
# 5. DECK — Hero Centerpiece Cassette Shell
# ---------------------------------------------------------------------------


_DECK_BORDER_COLORS: dict[TransportMode, int] = {
    "standby": pal.mix(pal.BLUE, pal.BORDER, 0.55),
    "play": pal.mix(pal.CYAN, pal.BLUE, 0.35),
    "rec": pal.mix(pal.mix(pal.CORAL, pal.NEON, 0.30), pal.BORDER, 0.35),
    "flip": pal.mix(pal.GOLD, pal.BORDER, 0.40),
    "rew": pal.mix(pal.LILAC, pal.BORDER, 0.40),
    "stopping": pal.mix(pal.ORANGE, pal.BORDER, 0.40),
    "done": pal.mix(pal.TEAL, pal.GREEN, 0.45),
    "error": pal.mix(pal.CORAL, pal.BORDER, 0.25),
}

_REEL_SPOKE_COLORS: dict[TransportMode, int] = {
    "standby": pal.BODY,
    "play": pal.WHITE,
    "rec": pal.CORAL,
    "flip": pal.WHITE,
    "rew": pal.mix(pal.LILAC, pal.WHITE, 0.35),
    "stopping": pal.mix(pal.ORANGE, pal.WHITE, 0.30),
    "done": pal.mix(pal.GREEN, pal.WHITE, 0.35),
    "error": pal.CORAL,
}


def _deck_border_color(mode: TransportMode) -> int:
    return _DECK_BORDER_COLORS[mode]


def _draw_deck(scr: cv.DeckCanvas, frame: _RenderFrame) -> None:
    dx, dy, dw, dh = frame.layout.deck
    sx, sy = frame.layout.shell[:2]
    state = frame.state
    border_col = _deck_border_color(state.mode)

    if state.mode == "flip":
        kin = _compute_flip_kinematics(state.flip_progress)
        is_edge = kin.s < _FLIP_EDGE_ONLY_S
        right_fg = pal.LILAC if is_edge else pal.DIM
        scr.panel(dx, dy, dw, dh, "DECK", pal.LILAC, right="FLIP", right_fg=right_fg, border=border_col)
        _draw_flip_cassette_shell(scr, frame, (sx, sy), kin)
        return

    right_lbl = "REWIND" if state.mode == "rew" else f"SIDE {state.side} · {frame.theme.deck_badge}"
    if state.mode == "standby":
        right_fg = pal.DIM
    elif state.mode == "play":
        right_fg = pal.BLUE
    else:
        right_fg = frame.theme.accent
    scr.panel(dx, dy, dw, dh, "DECK", pal.LILAC, right=right_lbl, right_fg=right_fg, border=border_col)
    _draw_cassette_shell(scr, frame, (sx, sy))


def _draw_cassette_shell(target: cv.DeckCanvas, frame: _RenderFrame, origin: tuple[int, int]) -> None:
    ox, oy = origin
    sw, sh = frame.layout.shell[2], frame.layout.shell[3]
    face = _FaceParams(side=frame.state.side, s=1.0, wind=frame.wind_frac, is_flip=False)
    _draw_cassette_face(target, frame, (ox, oy, sw, sh), face)


def _draw_flip_cassette_shell(
    target: cv.DeckCanvas,
    frame: _RenderFrame,
    origin: tuple[int, int],
    kin: _FlipKinematics,
) -> None:
    sx, sy = origin
    full_sw, sh = frame.layout.shell[2], frame.layout.shell[3]
    reel_h = frame.layout.reel_l[3]

    raw_total = round(full_sw * kin.s + _FLIP_EDGE_PEAK_COLS * math.sin(kin.theta))
    clamped_total = max(kin.edge_cols, min(full_sw, raw_total))
    face_w = 0 if kin.s < _FLIP_EDGE_ONLY_S else (clamped_total - kin.edge_cols)
    if face_w == 1:
        face_w = 0
    total_w = face_w + kin.edge_cols
    x0 = sx + (full_sw - total_w) // 2

    if kin.flank_on_right:
        fx = x0
        ex = x0 + face_w
    else:
        ex = x0
        fx = x0 + kin.edge_cols

    if face_w > 0:
        wind = frame.wind_frac if frame.state.side == kin.side else (1.0 - frame.wind_frac)
        face = _FaceParams(side=kin.side, s=kin.s, wind=wind, is_flip=True)
        _draw_cassette_face(target, frame, (fx, sy, face_w, sh), face)

    _draw_dark_molded_flank(target, (ex, sy, kin.edge_cols, sh), kin, reel_h)


def _draw_cassette_face(
    target: cv.DeckCanvas,
    frame: _RenderFrame,
    face_rect: Rect,
    face: _FaceParams,
) -> None:
    fx, oy, face_w, sh = face_rect
    reel_h = frame.layout.reel_l[3]

    target.fill(fx, oy, face_w, sh, " ", pal.ICE, pal.SHELL)
    if face_w >= _FLIP_FLANK_THREE_COLS:
        target.hline(fx + 1, oy, face_w - 2, "▔", pal.SHELL_HI, pal.SHELL)
    if not face.is_flip and face_w >= _FLIP_FACE_MIN_WIDE:
        if frame.state.mode == "rec":
            tally_w = 5
            tally_x = fx + face_w - _SHELL_BANNER_INSET - tally_w - 1
            target.put(tally_x, oy, "▀" * tally_w, pal.CORAL, pal.PANEL, bold=True)
        for cx, cy in (
            (fx, oy),
            (fx + face_w - 1, oy),
            (fx, oy + sh - 1),
            (fx + face_w - 1, oy + sh - 1),
        ):
            target.put(cx, cy, " ", pal.ICE, pal.PANEL)

    if face_w >= _FLIP_FACE_SCREW_MIN:
        screw_off = 2 if face_w >= _FLIP_FACE_MIN_WIDE else 1
        for scx, scy in (
            (fx + screw_off, oy + 1),
            (fx + face_w - 1 - screw_off, oy + 1),
            (fx + screw_off, oy + sh - 2),
            (fx + face_w - 1 - screw_off, oy + sh - 2),
        ):
            target.put(scx, scy, "⊕", pal.HUB_DIM, pal.SHELL)

    _draw_face_header(target, frame, (fx, oy, face_w), face)

    bay_inset = _SHELL_WIN_INSET if face_w >= _FLIP_FACE_INSET_MED else 1
    win_x = fx + bay_inset
    win_w = face_w - 2 * bay_inset
    win_y = oy + _SHELL_WIN_Y_OFF
    if win_w >= _FLIP_FACE_BAY_MIN_W:
        full_win_w = frame.layout.shell[2] - 2 * _SHELL_WIN_INSET
        scale_x = 1.0 if not face.is_flip else win_w / max(1, full_win_w)
        full_fft_w = frame.layout.fft_win[2]
        fft_w = (
            full_fft_w
            if not face.is_flip
            else (
                min(win_w - 2, max(_FLIP_FACE_FFT_MIN_W, round(full_fft_w * face.s)))
                if win_w >= _FLIP_FACE_FFT_BAY_MIN_W
                else 0
            )
        )
        bay = _BayParams(
            side=face.side,
            wind=face.wind,
            squash_x=scale_x,
            fft_w=fft_w,
            oblique=face.s < _FLIP_OBLIQUE_TEXT_S,
            is_flip=face.is_flip,
        )
        _draw_reel_bay(target, frame, (win_x, win_y, win_w, reel_h), bay)

    _draw_face_lower(target, frame, face_rect, face)


def _draw_face_header(
    target: cv.DeckCanvas,
    frame: _RenderFrame,
    face_span: tuple[int, int, int],
    face: _FaceParams,
) -> None:
    fx, oy, face_w = face_span
    if face_w < _FLIP_FACE_PILL_MINI_BW:
        return

    inset = (
        _SHELL_BANNER_INSET
        if face_w >= _FLIP_FACE_MIN_WIDE
        else (_SHELL_WIN_INSET if face_w >= _FLIP_FACE_INSET_MED else 1)
    )
    bx = fx + inset
    bw = face_w - 2 * inset
    if bw < _FLIP_FLANK_TWO_COLS:
        return

    oblique = face.s < _FLIP_OBLIQUE_TEXT_S
    if not oblique and bw >= _FLIP_FACE_BANNER_FULL_BW:
        _draw_face_banner_full(target, frame, (bx, oy, bw))
    else:
        _draw_face_banner_oblique(target, (bx, oy, bw))

    target.fill(bx, oy + 2, bw, 2, " ", pal.ICE, pal.DEEP)
    if not oblique and bw >= _FLIP_FACE_HEADER_FULL_BW:
        _draw_face_label_full(target, frame, (bx, oy, bw), face)
    else:
        _draw_face_label_oblique(target, (bx, oy, bw), face)

    if not face.is_flip and frame.state.mode == "rec":
        hair_stops = _REC_HAIRLINE_STOPS
    elif not face.is_flip and frame.state.mode == "rew":
        hair_stops = _REW_HAIRLINE_STOPS
    else:
        hair_stops = _PLAY_HAIRLINE_STOPS
    for idx in range(bw):
        bar_col = pal.ramp(hair_stops, idx / max(1, bw - 1))
        target.put(bx + idx, oy + 4, "▀", bar_col, pal.SHELL)


def _draw_face_banner_full(
    target: cv.DeckCanvas,
    frame: _RenderFrame,
    band: tuple[int, int, int],
) -> None:
    bx, oy, bw = band
    center_w = bw - 2 * _SHELL_WING_W
    mode = frame.state.mode
    if mode == "rec":
        stops = _REC_BANNER_STOPS
        left_wing_col, right_wing_col = pal.CORAL, pal.CORAL
        banner_txt = f"• CHAOS ▸ TO ▸ MODEL · {frame.theme.banner_suffix} •"
    elif mode == "rew":
        stops = _REW_BANNER_STOPS
        left_wing_col, right_wing_col = pal.BLUE, pal.CYAN
        banner_txt = f"◂ CHAOS ▸ TO ▸ MODEL · {frame.theme.banner_suffix} ◂"
    else:
        stops = _SPECTRUM_STOPS
        left_wing_col, right_wing_col = pal.GOLD, pal.CYAN
        banner_txt = f"◈ CHAOS ▸ TO ▸ MODEL · {frame.theme.banner_suffix} ◈"

    target.put(bx, oy + 1, "░▒▓", left_wing_col, pal.SHELL)
    pad_left = max(0, (center_w - cv.cell_w(banner_txt)) // 2)
    padded = (" " * pad_left + banner_txt).ljust(center_w)
    for idx in range(center_w):
        grad_bg = pal.ramp(stops, idx / max(1, center_w - 1))
        ch = padded[idx] if idx < len(padded) else " "
        target.put(bx + _SHELL_WING_W + idx, oy + 1, ch, pal.DEEP, grad_bg, bold=True)
    target.put(bx + _SHELL_WING_W + center_w, oy + 1, "▓▒░", right_wing_col, pal.SHELL)


def _draw_face_banner_oblique(target: cv.DeckCanvas, band: tuple[int, int, int]) -> None:
    bx, oy, bw = band
    dash_len = max(0, min(bw - 4, round(bw * 0.42)))
    d0 = (bw - dash_len) // 2
    d1 = d0 + dash_len
    for idx in range(bw):
        grad_bg = pal.ramp(_SPECTRUM_STOPS, idx / max(1, bw - 1))
        ch = "─" if (d0 <= idx < d1 and bw >= _FLIP_FACE_PILL_FULL_BW) else " "
        ink = pal.mix(pal.DEEP, grad_bg, 0.35)
        target.put(bx + idx, oy + 1, ch, ink, grad_bg)


def _peak_db_color(peak_db: float, mode: TransportMode) -> int:
    if mode == "done":
        return pal.ICE
    if peak_db >= _PK_DB_HOT:
        return pal.CORAL
    if peak_db >= _PK_DB_WARM:
        return pal.GOLD
    return pal.CYAN


def _draw_face_label_full(
    target: cv.DeckCanvas,
    frame: _RenderFrame,
    band: tuple[int, int, int],
    face: _FaceParams,
) -> None:
    bx, oy, bw = band
    is_rec_b = face.side == "B" and frame.state.mode == "rec" and not face.is_flip
    side_bg = pal.BLUE if face.side == "A" else (pal.CORAL if is_rec_b else pal.MAGENTA)
    side_accent = pal.CYAN if face.side == "A" else (pal.CORAL if is_rec_b else pal.MAGENTA)
    side_lbl = "● REC B" if is_rec_b else f"SIDE {face.side}"
    x = target.pill(bx, oy + 2, side_lbl, side_bg, pal.DEEP, bold=True)
    if bw >= _FLIP_FACE_META_FULL_BW:
        x = target.put(x + 1, oy + 2, "22-BAND FFT", pal.BODY, pal.DEEP)
        pk_fg = _peak_db_color(frame.peak_db, frame.state.mode)
        target.put(x + 2, oy + 2, f"PK {frame.peak_db:+5.1f}dB", pk_fg, pal.DEEP, bold=True)

    c17_x = bx + bw - 6
    target.pill(c17_x, oy + 2, "C-17", pal.GOLD, pal.DEEP, bold=True)
    tracks_lbl = "13T · READ" if face.side == "A" else "4T · WRITE"
    target.rput(c17_x - 2, oy + 2, tracks_lbl, side_accent, pal.DEEP, bold=True)

    dir_col = pal.mix(pal.GOLD, pal.ORANGE, 0.35) if face.is_flip else frame.theme.accent
    if not face.is_flip and frame.state.mode in ("play", "rec") and frame.state.active_stage_name:
        dir_txt = f"▸ {frame.active_stage_idx + 1:02d} {frame.state.active_stage_name.upper()}"
    else:
        dir_txt = frame.theme.direction_tag
    dir_x = target.rput(bx + bw - 1, oy + 3, dir_txt, dir_col, pal.DEEP, bold=True) if dir_txt else bx + bw
    if frame.state.active_doc:
        subtitle = frame.state.active_doc
    elif frame.state.mode == "standby":
        subtitle = "inbox · waiting"
    else:
        subtitle = frame.state.workspace_label or "workspace"
    target.put(bx + 1, oy + 3, cv.fit(subtitle, max(8, dir_x - bx - 3)), pal.CYAN, pal.DEEP)


def _draw_face_label_oblique(
    target: cv.DeckCanvas,
    band: tuple[int, int, int],
    face: _FaceParams,
) -> None:
    bx, oy, bw = band
    side_bg = pal.BLUE if face.side == "A" else pal.MAGENTA
    side_accent = pal.CYAN if face.side == "A" else pal.MAGENTA
    fade_u = cv.smooth(cv.clamp((_FLIP_OBLIQUE_TEXT_S - face.s) / 0.35))
    dash_fg = pal.mix(pal.BODY, pal.SLATE, 0.35 + 0.45 * fade_u)
    sub_fg = pal.mix(pal.CYAN, pal.SLATE, 0.40 + 0.40 * fade_u)
    accent_dash = pal.mix(side_accent, pal.SLATE, 0.35 + 0.40 * fade_u)
    gold_dash = pal.mix(pal.GOLD, pal.SLATE, 0.30 + 0.40 * fade_u)

    if bw >= _FLIP_FACE_PILL_FULL_BW:
        pill_lbl = f"SIDE {face.side}"
        pill_w = len(pill_lbl) + 2
        pill_x = bx + (bw - pill_w) // 2
        left_span = pill_x - (bx + 1)
        if left_span >= _FLIP_FLANK_THREE_COLS:
            target.put(bx + 1, oy + 2, "─" * max(2, left_span - 2), dash_fg, pal.DEEP)
        target.pill(pill_x, oy + 2, pill_lbl, side_bg, pal.DEEP, bold=True)
        right_start = pill_x + pill_w + 1
        right_span = (bx + bw - 1) - right_start
        if right_span >= _SHELL_WIN_Y_OFF:
            target.put(right_start, oy + 2, "─" * (right_span - 3), accent_dash, pal.DEEP)
            target.put(bx + bw - 3, oy + 2, "━━", gold_dash, pal.DEEP)
        elif right_span >= _FLIP_FLANK_TWO_COLS:
            target.put(right_start, oy + 2, "─" * (right_span - 1), accent_dash, pal.DEEP)
    elif bw >= _FLIP_FACE_PILL_MINI_BW:
        pill_x = bx + (bw - 3) // 2
        target.pill(pill_x, oy + 2, face.side, side_bg, pal.DEEP, bold=True)
    else:
        target.fill(bx, oy + 2, bw, 1, " ", pal.DEEP, side_bg)

    if bw >= _FLIP_FACE_PILL_FULL_BW:
        left_dash = max(3, round(bw * 0.46))
        right_dash = max(2, round(bw * 0.16))
        target.put(bx + 1, oy + 3, "─" * left_dash, sub_fg, pal.DEEP)
        target.put(bx + bw - 1 - right_dash, oy + 3, "─" * right_dash, accent_dash, pal.DEEP)
    elif bw >= _FLIP_FACE_PILL_MINI_BW:
        target.put(bx + 1, oy + 3, "─" * (bw - 2), sub_fg, pal.DEEP)


class _PriorityDotBuffer:
    """Single-pass priority-ranked 2x4 Braille or 2x2 Quadrant buffer rendered over pure CAS_VOID."""

    def __init__(self, width: int, height: int, *, quadrants: bool = False) -> None:
        self.width = max(1, width)
        self.height = max(1, height)
        self.quadrants = quadrants
        self.sub_x = _SUB_X
        self.sub_y = _QUAD_SUB_Y if quadrants else _BRAILLE_SUB_Y
        self.y_aspect = _QUAD_Y_ASPECT if quadrants else 1.0
        self.px_w = self.width * self.sub_x
        self.px_h = self.height * self.sub_y
        total = self.px_w * self.px_h
        self._prio: list[int] = [0] * total
        self._col: list[int] = [0] * total

    def set_px(self, x: int, y: int, prio: int, color: int) -> None:
        if 0 <= x < self.px_w and 0 <= y < self.px_h:
            idx = y * self.px_w + x
            if prio == _PRIO_NONE:
                self._prio[idx] = _PRIO_NONE
                self._col[idx] = 0
            elif prio >= self._prio[idx]:
                self._prio[idx] = prio
                self._col[idx] = color

    def line(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        prio: int,
        color: int,
    ) -> None:
        x0, y0 = start
        x1, y1 = end
        steps = max(1, math.ceil(max(abs(x1 - x0), abs(y1 - y0)) * 2.0))
        for idx in range(steps + 1):
            frac = idx / steps
            self.set_px(round(x0 + (x1 - x0) * frac), round(y0 + (y1 - y0) * frac), prio, color)

    def _sample_cell(self, cx: int, cy: int) -> tuple[int, int]:
        bits = _QUADRANT_BITS if self.quadrants else _BRAILLE_BITS
        row_start = cy * self.sub_y
        col_start = cx * self.sub_x
        mask = 0
        best_prio = _PRIO_NONE
        best_col = pal.ICE
        for sy in range(self.sub_y):
            base = (row_start + sy) * self.px_w + col_start
            for sx in range(self.sub_x):
                prio = self._prio[base + sx]
                if prio > _PRIO_NONE:
                    mask |= bits[sy][sx]
                    if prio > best_prio:
                        best_prio = prio
                        best_col = self._col[base + sx]
        return mask, best_col

    def blit(
        self,
        target: cv.DeckCanvas,
        origin: tuple[int, int],
        *,
        bg: int = pal.CAS_VOID,
        void_art: cv.ArtBuffer | None = None,
    ) -> None:
        x, y = origin
        for cy in range(self.height):
            dst_y = y + cy
            if dst_y < 0 or dst_y >= target.height:
                continue
            for cx in range(self.width):
                dst_x = x + cx
                if dst_x < 0 or dst_x >= target.width:
                    continue
                if void_art is not None and (
                    void_art.get_px(cx, cy * 2) is not None or void_art.get_px(cx, cy * 2 + 1) is not None
                ):
                    continue
                mask, best_col = self._sample_cell(cx, cy)
                if mask == 0:
                    continue
                glyph = _QUADRANT_CHARS[mask] if self.quadrants else chr(_BRAILLE_BASE | mask)
                target.put(dst_x, dst_y, glyph, best_col, bg, bold=False)


def _braille_pack_colors(mode: TransportMode, frac: float) -> tuple[int, int, int]:
    if mode == "rec":
        return (
            pal.mix(pal.CORAL, pal.GOLD, 0.35),
            pal.mix(pal.CORAL, pal.ICE, 0.16 + 0.22 * frac),
            pal.mix(pal.MAGENTA, pal.SLATE, 0.35 + 0.25 * frac),
        )
    if mode == "rew":
        return (
            pal.mix(pal.LILAC, pal.GOLD, 0.30),
            pal.mix(pal.LILAC, pal.ICE, 0.28 + 0.24 * frac),
            pal.mix(pal.MAGENTA, pal.BLUE, 0.50),
        )
    if mode == "standby":
        return (
            pal.GOLD,
            pal.mix(pal.TAPE_HI, pal.ICE, 0.22 + 0.25 * frac),
            pal.mix(pal.BLUE, pal.TAPE, 0.45 + 0.35 * frac),
        )
    return (
        pal.mix(pal.CYAN, pal.ICE, 0.35),
        pal.mix(pal.CYAN, pal.ICE, 0.24 + 0.34 * frac),
        pal.mix(pal.BLUE, pal.SLATE, 0.32 + 0.32 * frac),
    )


def _braille_pack_sample(spec: _ReelSpec, dist: float) -> tuple[int, int]:
    pack_start = spec.r_hub + _REEL_BR_PACK_GAP
    if dist < pack_start or dist > spec.r_pack:
        return _PRIO_NONE, 0
    wind_r = dist - pack_start
    pack_span = max(1.0, spec.r_pack - pack_start)
    frac = cv.clamp(wind_r / pack_span)
    edge_col, hi_col, dark_col = _braille_pack_colors(spec.mode, frac)
    if dist >= spec.r_pack - _REEL_BR_PACK_EDGE:
        return _PRIO_TAPE_EDGE, edge_col
    if (
        wind_r >= _REEL_BR_GROOVE_START
        and ((wind_r - _REEL_BR_GROOVE_START) % _REEL_BR_GROOVE_PERIOD) < _REEL_BR_GROOVE_W
    ):
        return _PRIO_NONE, 0
    ring_idx = int((wind_r + _REEL_BR_RING_BIAS) // _REEL_BR_GROOVE_PERIOD)
    if ring_idx % 2 == 0:
        return _PRIO_TAPE_HI, hi_col
    return _PRIO_TAPE_DARK, dark_col


def _braille_reel_sample(spec: _ReelSpec, dx: float, dy: float, dist: float) -> tuple[int, int]:
    if dist > spec.r_cavity or dist <= _REEL_BR_SPINDLE_R:
        return _PRIO_NONE, 0
    if dist >= spec.r_cavity - _REEL_BR_RIM_THICK:
        return _PRIO_CAVITY_RIM, pal.mix(pal.BORDER, pal.DIM, 0.35)
    hub_inner = spec.r_hub - _REEL_BR_HUB_THICK
    if hub_inner <= dist <= spec.r_hub:
        return _PRIO_HUB_FLANGE, pal.ICE
    if dist < hub_inner:
        return _braille_hub_interior_sample(spec, dx, dy, dist)
    return _braille_pack_sample(spec, dist)


def _braille_hub_interior_sample(spec: _ReelSpec, dx: float, dy: float, dist: float) -> tuple[int, int]:
    sector = math.tau / _REEL_BR_TEETH
    rel = (math.atan2(dy, dx) - spec.angle) % sector
    ang_dist = min(rel, sector - rel)
    if dist >= _REEL_BR_COLLAR_R - 0.10 and dist * math.sin(ang_dist) <= _REEL_BR_TOOTH_HALF_W:
        return _PRIO_HUB_TEETH, spec.spoke_color
    if abs(dist - _REEL_BR_COLLAR_R) <= _REEL_BR_COLLAR_BAND:
        if spec.mode == "rec":
            collar_col = pal.CORAL
        elif spec.mode == "rew":
            collar_col = pal.mix(pal.LILAC, pal.ICE, 0.45)
        else:
            collar_col = pal.SLATE
        return _PRIO_COLLAR, collar_col
    return _PRIO_NONE, 0


def _quad_pack_sample(spec: _ReelSpec, dist: float) -> tuple[int, int]:
    pack_start = spec.r_hub + _REEL_QUAD_PACK_GAP
    if dist < pack_start or dist > spec.r_pack:
        return _PRIO_NONE, 0
    if dist >= spec.r_pack - _REEL_QUAD_PACK_EDGE:
        return _PRIO_TAPE_EDGE, pal.GOLD
    band_idx = int((dist - pack_start) // _REEL_QUAD_GROOVE_STEP)
    return (_PRIO_TAPE_HI, pal.TAPE_HI) if band_idx % 2 == 0 else (_PRIO_TAPE_DARK, pal.TAPE)


def _quad_reel_sample(spec: _ReelSpec, dx: float, dy: float, dist: float) -> tuple[int, int]:
    if dist > spec.r_cavity or dist <= _REEL_QUAD_SPINDLE_R:
        return _PRIO_NONE, 0
    if dist >= spec.r_cavity - _REEL_QUAD_RIM_THICK:
        return _PRIO_CAVITY_RIM, pal.BORDER
    hub_inner = spec.r_hub - _REEL_QUAD_HUB_THICK
    if hub_inner <= dist <= spec.r_hub:
        return _PRIO_HUB_FLANGE, pal.ICE
    if dist < hub_inner:
        return _quad_hub_interior_sample(spec, dx, dy, dist)
    return _quad_pack_sample(spec, dist)


def _quad_hub_interior_sample(spec: _ReelSpec, dx: float, dy: float, dist: float) -> tuple[int, int]:
    sector = math.tau / _REEL_QUAD_TEETH
    rel = (math.atan2(dy, dx) - spec.angle) % sector
    ang_dist = min(rel, sector - rel)
    if (
        dist >= _REEL_QUAD_SPINDLE_R + _REEL_QUAD_TOOTH_IN_OFF
        and dist * math.sin(ang_dist) <= _REEL_QUAD_TOOTH_HALF_W
    ):
        return _PRIO_HUB_TEETH, spec.spoke_color
    if dist <= _REEL_QUAD_SPINDLE_R + _REEL_QUAD_COLLAR_OFF:
        return _PRIO_COLLAR, pal.SLATE
    return _PRIO_NONE, 0


def _draw_reel_priority(buf: _PriorityDotBuffer, spec: _ReelSpec) -> None:
    squash_x = max(_REEL_MIN_SQUASH, spec.squash_x)
    rx = spec.r_cavity * squash_x
    ry = spec.r_cavity / buf.y_aspect
    x0 = max(0, math.floor(spec.cx - rx))
    x1 = min(buf.px_w - 1, math.ceil(spec.cx + rx))
    y0 = max(0, math.floor(spec.cy - ry))
    y1 = min(buf.px_h - 1, math.ceil(spec.cy + ry))
    sampler = _quad_reel_sample if buf.quadrants else _braille_reel_sample

    for py in range(y0, y1 + 1):
        dy = (py + _HALF_STEP - spec.cy) * buf.y_aspect
        for px in range(x0, x1 + 1):
            dx = (px + _HALF_STEP - spec.cx) / squash_x
            dist = math.hypot(dx, dy)
            if dist > spec.r_cavity:
                continue
            prio, col = sampler(spec, dx, dy, dist)
            if prio > _PRIO_NONE:
                buf.set_px(px, py, prio, col)


def _external_tangent_point(
    reel: _ReelSpec,
    roller: tuple[float, float],
    *,
    is_left: bool,
    y_aspect: float,
) -> tuple[float, float]:
    sx = max(_REEL_MIN_SQUASH, reel.squash_x)
    vx = (roller[0] - reel.cx) / sx
    vy = (roller[1] - reel.cy) * y_aspect
    dist = math.hypot(vx, vy)
    radius = min(reel.r_pack, max(1.0, dist - _HALF_STEP))
    phi = math.atan2(vy, vx)
    alpha = math.acos(cv.clamp(radius / max(dist, radius + 1e-4), -1.0, 1.0))
    ang = phi + alpha if is_left else phi - alpha
    tx = reel.cx + (radius * math.cos(ang)) * sx
    ty = reel.cy + (radius * math.sin(ang)) / y_aspect
    return tx, ty


def _draw_tangent_ribbon(
    buf: _PriorityDotBuffer,
    left: _ReelSpec,
    right: _ReelSpec,
    roller_xs: tuple[float, float],
) -> None:
    roller_l_x, roller_r_x = roller_xs
    if buf.quadrants:
        roller_y = float(buf.px_h - _REEL_QUAD_RIBBON_Y_OFF)
        l_rol = (roller_l_x, roller_y)
        r_rol = (roller_r_x, roller_y)
        l_tan = _external_tangent_point(left, l_rol, is_left=True, y_aspect=buf.y_aspect)
        r_tan = _external_tangent_point(right, r_rol, is_left=False, y_aspect=buf.y_aspect)
        buf.line(l_tan, l_rol, _PRIO_TAPE_HI, pal.TAPE_HI)
        buf.line(l_rol, r_rol, _PRIO_TAPE_HI, pal.TAPE_HI)
        buf.line(r_rol, r_tan, _PRIO_TAPE_HI, pal.TAPE_HI)
        return

    roller_y = float(buf.px_h - _REEL_BR_RIBBON_Y_OFF)
    l_rol = (roller_l_x, roller_y)
    r_rol = (roller_r_x, roller_y)
    l_tan = _external_tangent_point(left, l_rol, is_left=True, y_aspect=1.0)
    r_tan = _external_tangent_point(right, r_rol, is_left=False, y_aspect=1.0)
    if left.mode == "rec":
        ribbon_hi = pal.mix(pal.CORAL, pal.ICE, 0.28)
        pulse_col = pal.mix(pal.CORAL, pal.NEON_HOT, 0.35)
        shadow_col = pal.mix(pal.MAGENTA, pal.SLATE, 0.40)
    elif left.mode == "rew":
        ribbon_hi = pal.mix(pal.LILAC, pal.ICE, 0.32)
        pulse_col = pal.LILAC
        shadow_col = pal.mix(pal.BLUE, pal.SLATE, 0.45)
    elif left.mode == "standby":
        ribbon_hi = pal.mix(pal.TAPE_HI, pal.ICE, 0.35)
        pulse_col = pal.CYAN
        shadow_col = pal.mix(pal.BLUE, pal.SLATE, 0.45)
    else:
        ribbon_hi = pal.mix(pal.CYAN, pal.ICE, 0.42)
        pulse_col = pal.CYAN2
        shadow_col = pal.mix(pal.BLUE, pal.SLATE, 0.45)
    for dy, prio, col in ((0.0, _PRIO_TAPE_HI, ribbon_hi), (1.0, _PRIO_TAPE_DARK, shadow_col)):
        buf.line((l_tan[0], l_tan[1] + dy), (l_rol[0], l_rol[1] + dy), prio, col)
        buf.line((l_rol[0], l_rol[1] + dy), (r_rol[0], r_rol[1] + dy), prio, col)
        buf.line((r_rol[0], r_rol[1] + dy), (r_tan[0], r_tan[1] + dy), prio, col)
    span_x = max(1, round(roller_r_x - roller_l_x))
    phase_px = round(abs(left.angle) * 7.0)
    for off in range(0, span_x, _REEL_BR_PULSE_STEP):
        if (off + phase_px) % _REEL_BR_PULSE_MOD < _REEL_BR_PULSE_STEP:
            buf.set_px(round(roller_l_x) + off, round(roller_y) - 2, _PRIO_TAPE_EDGE, pulse_col)


def _draw_roller_pins(
    target: cv.DeckCanvas,
    bay_rect: Rect,
    roller_xs: tuple[float, float],
    *,
    squash_x: float,
    void_art: cv.ArtBuffer,
) -> None:
    if squash_x < _REEL_ROLLER_MIN_SQUASH:
        return
    win_x, win_y, win_w, reel_h = bay_rect
    row_rel = reel_h - 1
    dst_y = win_y + row_rel
    pin_col = pal.mix(pal.ICE, pal.GOLD, 0.35)
    for rx in roller_xs:
        cx = round(rx / 2.0)
        if (
            1 <= cx < win_w - 1
            and void_art.get_px(cx, row_rel * 2) is None
            and void_art.get_px(cx, row_rel * 2 + 1) is None
        ):
            target.put(win_x + cx, dst_y, "◦", pin_col, pal.CAS_VOID, bold=True)


def _draw_recessed_cavities_bg(
    target: cv.DeckCanvas,
    bay_rect: Rect,
    cav: _CavitySpec,
) -> cv.ArtBuffer:
    win_x, win_y, win_w, reel_h = bay_rect
    target.fill(win_x, win_y, win_w, reel_h, " ", pal.ICE, pal.CAS_VOID)
    art = cv.ArtBuffer(win_w, reel_h, fill=pal.SHELL)
    sx = max(_REEL_MIN_SQUASH, cav.squash_x)
    hcx_l = cav.cx_l_dot / 2.0
    hcx_r = cav.cx_r_dot / 2.0
    hcy = cav.cy_vis / 2.0
    hr_void_sq = (cav.r_cavity / 2.0 + _REEL_CAVITY_VOID_PAD) ** 2
    hr_bevel_sq = (cav.r_cavity / 2.0 + _REEL_CAVITY_BEVEL_PAD) ** 2
    bevel_col = pal.mix(pal.SHELL, pal.LINE, _REEL_CAVITY_BEVEL_MIX)
    trough_top_hy = (reel_h - 2) * 2
    fft_bot_hy = max(2, cav.fft_h * 2)

    for hy in range(art.px_h):
        dy = (hy + _HALF_STEP) - hcy
        dy_sq = dy * dy
        for hx in range(art.px_w):
            if cav.fft_w > 0 and cav.fft_rel_x <= hx < cav.fft_rel_x + cav.fft_w and hy < fft_bot_hy:
                art.set_px(hx, hy, None)
                continue
            if hy >= trough_top_hy and (
                (hcx_l - _REEL_TROUGH_PAD * sx) <= (hx + _HALF_STEP) <= (hcx_r + _REEL_TROUGH_PAD * sx)
            ):
                art.set_px(hx, hy, None)
                continue
            dxl = (hx + _HALF_STEP - hcx_l) / sx
            dxr = (hx + _HALF_STEP - hcx_r) / sx
            d_sq = min(dxl * dxl + dy_sq, dxr * dxr + dy_sq)
            if d_sq <= hr_void_sq:
                art.set_px(hx, hy, None)
            elif d_sq <= hr_bevel_sq:
                art.set_px(hx, hy, bevel_col)

    art.blit(target, win_x, win_y, bg=pal.CAS_VOID)
    return art


def _reel_spoke_color(mode: TransportMode, side: Literal["A", "B"]) -> int:
    if mode == "flip" and side == "B":
        return pal.mix(pal.LILAC, pal.BLUE, 0.35)
    return _REEL_SPOKE_COLORS[mode]


def _reel_angles_and_color(
    frame: _RenderFrame,
    radii: tuple[float, float, float],
    *,
    side: Literal["A", "B"],
) -> tuple[float, float, int]:
    r_left, r_right, r_max = radii
    state = frame.state
    if state.mode == "flip":
        default_l = -_FLIP_FROZEN_ANG_R if side == "B" else _FLIP_FROZEN_ANG_L
        default_r = -_FLIP_FROZEN_ANG_L if side == "B" else _FLIP_FROZEN_ANG_R
    else:
        base_vel = frame.theme.spin_dir * _REEL_NOMINAL_VEL
        default_l = frame.elapsed * base_vel * (r_max / max(1.0, r_left))
        default_r = frame.elapsed * base_vel * (r_max / max(1.0, r_right)) + _REEL_RIGHT_PHASE_OFF
    ang_l = state.angle_l if state.angle_l is not None else default_l
    ang_r = state.angle_r if state.angle_r is not None else default_r
    return ang_l, ang_r, _reel_spoke_color(state.mode, side)


def _reel_radii_params(*, tall: bool, quads: bool) -> tuple[float, float, float, float]:
    if quads:
        r_cavity = _REEL_QUAD_TALL_CAVITY if tall else _REEL_QUAD_SHORT_CAVITY
        r_hub = _REEL_QUAD_TALL_HUB if tall else _REEL_QUAD_SHORT_HUB
        return r_cavity, r_hub, r_hub + _REEL_QUAD_PACK_MIN_OFF, r_cavity - _REEL_QUAD_PACK_MAX_INSET
    r_cavity = _REEL_BR_TALL_CAVITY if tall else _REEL_BR_SHORT_CAVITY
    r_hub = _REEL_BR_TALL_HUB if tall else _REEL_BR_SHORT_HUB
    return r_cavity, r_hub, r_hub + _REEL_BR_PACK_MIN_OFF, r_cavity - _REEL_BR_PACK_MAX_INSET


def _draw_reel_bay(
    target: cv.DeckCanvas,
    frame: _RenderFrame,
    bay_rect: Rect,
    bay: _BayParams,
) -> None:
    win_x, win_y, win_w, reel_h = bay_rect
    quads = frame.state.reel_style == "blocks"
    scale_x = max(_REEL_MIN_SQUASH, bay.squash_x)
    px_w = win_w * _SUB_X
    tall = reel_h >= _SHELL_TALL_REEL_H
    cy_vis = _REEL_TALL_CY_VIS if tall else _REEL_SHORT_CY_VIS
    y_aspect = _QUAD_Y_ASPECT if quads else 1.0
    cy = cy_vis / y_aspect

    r_cavity, r_hub, r_min, r_max = _reel_radii_params(tall=tall, quads=quads)
    span_sq = max(1.0, r_max * r_max - r_min * r_min)
    r_left = math.sqrt(r_min * r_min + (1.0 - bay.wind) * span_sq)
    r_right = math.sqrt(r_min * r_min + bay.wind * span_sq)
    ang_l, ang_r, spoke_col = _reel_angles_and_color(frame, (r_left, r_right, r_max), side=bay.side)

    cx_l = _REEL_L_CX * scale_x
    cx_r = px_w - _REEL_L_CX * scale_x
    rol_l = _REEL_ROLLER_L_X * scale_x
    rol_r = px_w - _REEL_ROLLER_L_X * scale_x

    fft_h = (
        max(_FLIP_FACE_FFT_MIN_W, reel_h - 2)
        if reel_h >= _SHELL_DEDICATED_CHEVRON_MIN_H
        else max(_FLIP_FACE_FFT_MIN_W, reel_h - 1)
    )
    eff_fft_w = min(win_w - 2, bay.fft_w) if bay.fft_w >= _FLIP_FACE_FFT_MIN_W else 0
    fft_rel_x = (win_w - eff_fft_w) // 2 if eff_fft_w > 0 else 0

    cav = _CavitySpec(cx_l, cx_r, cy_vis, r_cavity, fft_rel_x, eff_fft_w, fft_h, scale_x)
    void_art = _draw_recessed_cavities_bg(target, bay_rect, cav)

    buf = _PriorityDotBuffer(win_w, reel_h, quadrants=quads)
    reel_mode: TransportMode = "play" if bay.is_flip else frame.state.mode
    left_spec = _ReelSpec(
        cx_l, cy, r_cavity, r_hub, r_left, ang_l, spoke_col, squash_x=scale_x, mode=reel_mode
    )
    right_spec = _ReelSpec(
        cx_r, cy, r_cavity, r_hub, r_right, ang_r, spoke_col, squash_x=scale_x, mode=reel_mode
    )
    _draw_reel_priority(buf, left_spec)
    _draw_reel_priority(buf, right_spec)
    _draw_tangent_ribbon(buf, left_spec, right_spec, (rol_l, rol_r))
    buf.blit(target, (win_x, win_y), bg=pal.CAS_VOID, void_art=void_art)

    _draw_roller_pins(target, bay_rect, (rol_l, rol_r), squash_x=scale_x, void_art=void_art)

    if eff_fft_w >= _FLIP_FACE_FFT_MIN_W:
        _draw_fft_window(target, frame, (win_x + fft_rel_x, win_y, eff_fft_w, fft_h), oblique=bay.oblique)

    if not bay.is_flip and win_w >= _REEL_CHEVRON_MIN_W:
        _draw_tape_chevrons(target, frame, (win_x, win_y + reel_h - 2, win_w))


def _draw_tape_chevrons(target: cv.DeckCanvas, frame: _RenderFrame, band_rect: tuple[int, int, int]) -> None:
    win_x, row, win_w = band_rect
    mid = win_x + win_w // 2
    mode = frame.state.mode
    phase = int(frame.state.now * 6.0) % 5
    if mode in ("play", "rec"):
        target.put(mid - 3 + phase, row, "▸▸", frame.theme.accent, pal.CAS_VOID, bold=True)
    elif mode == "rew":
        target.put(mid + 1 - phase, row, "◂◂", pal.LILAC, pal.CAS_VOID, bold=True)


@dataclass(frozen=True, slots=True)
class _FftDrawCtx:
    snap: fft_engine.FftSnapshot
    cav_bgs: tuple[int, ...]
    grad_h: float
    flip_u: float
    is_flip: bool


def _fft_freq_label(fft_w: int) -> str:
    if fft_w >= _FFT_SCALE_WIDE_W:
        return " 60  250  1k  4k 16k "
    if fft_w >= _FFT_SCALE_MED_W:
        return " 60 250 1k 4k 16k "
    if fft_w >= _FFT_SCALE_MIN_W:
        return " 60 1k 16k "
    return ""


def _draw_fft_window(
    target: cv.DeckCanvas,
    frame: _RenderFrame,
    rect: Rect,
    *,
    oblique: bool,
) -> None:
    fft_x, fft_y, fft_w, fft_h = rect
    target.box(fft_x, fft_y, fft_w, fft_h, _FFT_FRAME_COL, pal.CAS_VOID, style="round")
    bot_y = fft_y + fft_h - 1
    target.put(fft_x, bot_y, "╰", _FFT_BOT_COL, pal.CAS_VOID)
    target.put(fft_x + fft_w - 1, bot_y, "╯", _FFT_BOT_COL, pal.CAS_VOID)
    target.hline(fft_x + 1, bot_y, max(0, fft_w - 2), "─", _FFT_BOT_COL, pal.CAS_VOID)

    if not oblique and fft_h >= _FLIP_HEAD_MIN_STRIP_W:
        freq_lbl = _fft_freq_label(fft_w)
        if freq_lbl:
            _put_centered(
                target,
                (fft_x + 1, fft_y, fft_w - 2),
                freq_lbl,
                (pal.mix(pal.BODY, pal.DIM, 0.35), pal.CAS_VOID, False),
            )

    bar_cols = max(0, fft_w - 2)
    bar_y0 = fft_y + 1
    bar_h = max(1, fft_h - 2)
    bar_x0 = fft_x + 1
    cav_bgs = tuple(fft_engine.fft_cavity_bg(row_idx, bar_h) for row_idx in range(bar_h))
    for row_idx, cav_bg in enumerate(cav_bgs):
        target.fill(bar_x0, bar_y0 + row_idx, bar_cols, 1, " ", pal.ICE, cav_bg)
    if bar_cols == 0:
        return

    snap = frame.fft_snap
    sampled_lv = fft_engine.resample_fft_area(snap.levels, bar_cols)
    sampled_pk = fft_engine.resample_fft_max(snap.peaks, bar_cols)
    is_flip = frame.state.mode == "flip"
    flip_u = _flip_ease(frame.state.flip_progress) if is_flip else 0.0
    if is_flip:
        flip_max = max(sampled_lv) if sampled_lv else 1.0
        grad_h = min(float(bar_h), max(bar_h * _FFT_FLIP_GRAD_MIN, flip_max * bar_h * _FFT_FLIP_GRAD_GAIN))
    else:
        grad_h = float(bar_h)

    ctx = _FftDrawCtx(snap=snap, cav_bgs=cav_bgs, grad_h=grad_h, flip_u=flip_u, is_flip=is_flip)
    denom = max(1, bar_cols - 1)
    for col_idx in range(bar_cols):
        col_u = col_idx / denom if bar_cols > 1 else _HALF_STEP
        lv = sampled_lv[col_idx] if col_idx < len(sampled_lv) else 0.0
        pk = max(lv, sampled_pk[col_idx]) if col_idx < len(sampled_pk) else lv
        _draw_fft_column(target, (bar_x0 + col_idx, bar_y0, bar_h), col_u, (lv, pk), ctx)

    if not oblique:
        _draw_fft_bezel_leds(target, (bar_x0, bot_y, bar_cols), sampled_lv, sampled_pk, frame)


def _draw_fft_column(
    target: cv.DeckCanvas,
    col_rect: tuple[int, int, int],
    col_u: float,
    reading: tuple[float, float],
    ctx: _FftDrawCtx,
) -> None:
    col, top_y, bar_h = col_rect
    level, peak = reading
    snap = ctx.snap
    filled = cv.clamp(level) * bar_h
    full_rows = int(filled)
    has_partial = full_rows < bar_h and (filled - full_rows) > _FFT_MIN_REM
    drawn_top = full_rows if has_partial else (full_rows - 1)
    spec_scale = _FFT_SPEC_CALM if snap.mode in ("standby", "done") else _FFT_SPEC_LIVE

    for step in range(bar_h):
        rem = filled - step
        if rem <= _FFT_MIN_REM:
            continue
        row_idx = bar_h - 1 - step
        ry = top_y + row_idx
        cav_bg = ctx.cav_bgs[row_idx]
        g_idx = min(_FFT_BLOCK_STEPS - 1, max(0, int(cv.clamp(rem) * _FFT_BLOCK_STEPS)))
        if step < full_rows or g_idx == _FFT_BLOCK_STEPS - 1:
            y_bot = cv.clamp((step + _FFT_HALF_LO) / ctx.grad_h)
            y_top = cv.clamp((step + _FFT_HALF_HI) / ctx.grad_h)
            fg = fft_engine.fft_bar_color(
                col_u,
                y_top,
                mode=snap.mode,
                palette_from=snap.palette_from,
                palette_mix=snap.palette_mix,
                flip_u=ctx.flip_u,
            )
            bg = fft_engine.fft_bar_color(
                col_u,
                y_bot,
                mode=snap.mode,
                palette_from=snap.palette_from,
                palette_mix=snap.palette_mix,
                flip_u=ctx.flip_u,
            )
            if step == drawn_top:
                fg = pal.mix(fg, _WARM_IVORY, spec_scale * (_FFT_SPEC_BASE + _FFT_SPEC_SLOPE * y_top))
            target.put(col, ry, "▀", fg, bg)
        else:
            y_tip = cv.clamp((step + rem * _HALF_STEP) / ctx.grad_h)
            tip_col = fft_engine.fft_bar_color(
                col_u,
                y_tip,
                mode=snap.mode,
                palette_from=snap.palette_from,
                palette_mix=snap.palette_mix,
                flip_u=ctx.flip_u,
            )
            fg = pal.mix(tip_col, _WARM_IVORY, spec_scale * (_FFT_SPEC_BASE + _FFT_SPEC_SLOPE * y_tip))
            target.put(col, ry, cv.VU_BLOCKS[g_idx], fg, cav_bg)

    if snap.peak_alpha > _FFT_PEAK_ALPHA_MIN and (peak - level) > _FFT_PEAK_GAP:
        pk_step = min(bar_h - 1, int(cv.clamp(peak) * bar_h))
        if pk_step > drawn_top:
            pk_row_idx = bar_h - 1 - pk_step
            pk_y = top_y + pk_row_idx
            pk_cav_bg = ctx.cav_bgs[pk_row_idx]
            pk_y_u = cv.clamp((peak * bar_h) / ctx.grad_h) if ctx.is_flip else cv.clamp(peak)
            pk_col = fft_engine.fft_bar_color(
                col_u,
                pk_y_u,
                mode=snap.mode,
                palette_from=snap.palette_from,
                palette_mix=snap.palette_mix,
                flip_u=ctx.flip_u,
            )
            pk_col = pal.mix(pk_col, _WARM_IVORY, _FFT_PEAK_IVORY_MIX)
            if snap.peak_alpha < _FFT_ALPHA_FULL:
                pk_col = pal.mix(pk_cav_bg, pk_col, snap.peak_alpha)
            target.put(col, pk_y, "▔", pk_col, pk_cav_bg, bold=snap.peak_alpha >= _HALF_STEP)


def _draw_fft_bezel_leds(
    target: cv.DeckCanvas,
    span: tuple[int, int, int],
    sampled_lv: tuple[float, ...],
    sampled_pk: tuple[float, ...],
    frame: _RenderFrame,
) -> None:
    bar_x0, bot_y, bar_cols = span
    snap = frame.fft_snap
    mode = frame.state.mode
    if mode in {"standby", "flip"}:
        return
    if mode == "done" and snap.peak_alpha <= _FFT_PEAK_ALPHA_MIN:
        target.hline(bar_x0, bot_y, bar_cols, "━", pal.mix(pal.TEAL, pal.CYAN, 0.45), pal.CAS_VOID)
        return
    denom = max(1, bar_cols - 1)
    for col_idx in range(bar_cols):
        col_u = col_idx / denom if bar_cols > 1 else _HALF_STEP
        lv = sampled_lv[col_idx] if col_idx < len(sampled_lv) else 0.0
        pk = max(lv, sampled_pk[col_idx]) if col_idx < len(sampled_pk) else lv
        drive = max(lv, pk * _FFT_BEZEL_PEAK_WEIGHT)
        led_col = fft_engine.fft_bezel_led(
            drive,
            col_u,
            mode=snap.mode,
            palette_from=snap.palette_from,
            palette_mix=snap.palette_mix,
        )
        is_hot = pk > _FFT_HOT_PK or lv > _FFT_HOT_LV
        target.put(bar_x0 + col_idx, bot_y, "━" if is_hot else "─", led_col, pal.CAS_VOID, bold=is_hot)


def _draw_face_lower(
    target: cv.DeckCanvas,
    frame: _RenderFrame,
    face_rect: Rect,
    face: _FaceParams,
) -> None:
    fx, oy, face_w, _sh = face_rect
    reel_h = frame.layout.reel_l[3]
    row_vu = oy + _SHELL_WIN_Y_OFF + reel_h
    oblique = face.s < _FLIP_OBLIQUE_TEXT_S

    if not oblique and face_w >= _FLIP_FACE_LOWER_FULL_W:
        _draw_face_telemetry_full(target, frame, (fx, row_vu, face_w), face=face)
    else:
        _draw_face_telemetry_oblique(target, (fx, row_vu, face_w))

    _draw_face_trapezoid(target, frame, (fx, row_vu + 2, face_w), face)


def _draw_face_telemetry_full(
    target: cv.DeckCanvas,
    frame: _RenderFrame,
    span: tuple[int, int, int],
    *,
    face: _FaceParams,
) -> None:
    fx, row_vu, face_w = span
    row_tel = row_vu + 1
    full_sw = frame.layout.shell[2]
    vu_segs = (
        _SHELL_MINI_VU_SEGS
        if face_w >= full_sw - 1
        else max(6, _SHELL_MINI_VU_SEGS - (full_sw - face_w) // 2)
    )

    bx = fx + _SHELL_BANNER_INSET
    bw = max(1, face_w - 2 * _SHELL_BANNER_INSET)
    vu_bg = pal.DEEP
    target.fill(bx, row_vu, bw, 1, " ", pal.ICE, vu_bg)

    is_side_b = face.side == "B"
    is_rec_b = is_side_b and frame.state.mode == "rec" and not face.is_flip

    target.put(bx + 1, row_vu, "L", pal.CYAN, vu_bg, bold=True)
    l_vu_x = bx + 3
    _draw_mini_vu(target, (l_vu_x, row_vu, vu_segs), frame.mini_vu_l, bg=vu_bg, reverse=False)

    r_lbl_x = bx + bw - 2
    r_vu_x = r_lbl_x - 1 - vu_segs
    _draw_mini_vu(target, (r_vu_x, row_vu, vu_segs), frame.mini_vu_r, bg=vu_bg, reverse=True)
    target.put(r_lbl_x, row_vu, "R", pal.CORAL if is_rec_b else pal.CYAN, vu_bg, bold=True)

    side_stages = frame.stages[_SIDE_A_COUNT:] if is_side_b else frame.stages[:_SIDE_A_COUNT]
    first_lbl = "14" if is_side_b else "01"
    last_lbl = "17" if is_side_b else "13"
    rail_left = l_vu_x + vu_segs + 2
    rail_right = r_vu_x - 2
    rail_span = rail_right - rail_left
    if rail_span >= _MINI_VU_MIN_RAIL_W:
        target.put(rail_left, row_vu, first_lbl, pal.DIM, vu_bg)
        line_x0 = rail_left + 3
        line_w = max(1, rail_span - 6)
        target.hline(line_x0, row_vu, line_w, "─", pal.LINE, vu_bg)
        n_side = max(1, len(side_stages))
        for i, st in enumerate(side_stages):
            pos = line_x0 + round(i * (line_w - 1) / max(1, n_side - 1)) if n_side > 1 else line_x0
            ch, fg = _micro_stage_dot(st, frame.active_stage_idx, frame.theme.accent)
            target.put(pos, row_vu, ch, fg, vu_bg, bold=st.index == frame.active_stage_idx)
        target.put(rail_right - 2, row_vu, last_lbl, pal.DIM, vu_bg)

    rpm = _compute_rpm(frame)
    target.put(fx + 3, row_tel, f"RPM {rpm:03d}", pal.BODY, pal.SHELL)
    center_lbl = "REC BIAS · HARMONIC SYNTHESIS" if is_rec_b else "SIGNAL DECK · 22-BAND LIVE FFT"
    center_col = pal.mix(pal.CORAL, pal.DIM, 0.45) if is_rec_b else pal.DIM
    _put_centered(
        target,
        (fx + 15, row_tel, face_w - 30),
        center_lbl,
        (center_col, pal.SHELL, False),
    )
    bias_lbl = "METAL IV" if is_rec_b else "CrO2 II"
    bias_col = pal.mix(pal.CORAL, pal.BODY, 0.50) if is_rec_b else pal.BODY
    target.rput(fx + face_w - 4, row_tel, bias_lbl, bias_col, pal.SHELL)


def _draw_face_telemetry_oblique(target: cv.DeckCanvas, span: tuple[int, int, int]) -> None:
    fx, row_vu, face_w = span
    inner_w = max(0, face_w - 4)
    if inner_w < _FLIP_FACE_PILL_MINI_BW:
        return
    center_x = fx + face_w // 2
    dash_col = pal.mix(pal.DIM, pal.SHELL_HI, 0.55)
    target.hline(fx + 2, row_vu, inner_w, "─", pal.SHELL_HI, pal.SHELL)
    if inner_w >= _SHELL_DEDICATED_CHEVRON_MIN_H:
        target.put(center_x, row_vu, "┊", pal.mix(pal.GOLD, pal.SHELL_HI, 0.45), pal.SHELL)
    tel_w = max(2, round(inner_w * 0.52))
    target.hline(center_x - tel_w // 2, row_vu + 1, tel_w, "┄", dash_col, pal.SHELL)


def _draw_mini_vu(
    target: cv.DeckCanvas,
    span: tuple[int, int, int],
    level: float,
    *,
    bg: int,
    reverse: bool = False,
) -> None:
    col, row, segs = span
    lvl = cv.clamp(level)
    lit = max(1, min(segs, round(lvl * segs))) if lvl > _MINI_VU_MIN_LVL else 0
    dim_col = pal.mix(pal.GUTTER, bg, 0.35)
    for idx in range(segs):
        cx = (col + segs - 1 - idx) if reverse else (col + idx)
        if idx < lit:
            fg = pal.ramp(pal.VU_RAMP, idx / max(1, segs - 1))
            target.put(cx, row, "▮", fg, bg)
        else:
            target.put(cx, row, "▯", dim_col, bg)


def _micro_stage_dot(st: CassetteStage, active_idx: int, accent: int) -> tuple[str, int]:
    if st.index == active_idx:
        return "◆", accent
    if st.status == "done":
        return "•", pal.mix(pal.CYAN, pal.BLUE, 0.35)
    if st.status == "failed":
        return "✗", pal.CORAL
    return "·", pal.LINE


def _compute_rpm(frame: _RenderFrame) -> int:
    base = frame.theme.rpm_base
    if base <= 0:
        return 0
    rate = frame.state.recent_rate
    if frame.state.mode == "stopping":
        if rate < _STOPPING_RPM_MIN_RATE:
            return 0
        return round(min(_STOPPING_RPM_MAX, rate * base))
    jitter = round(min(68.0, rate * 6.5) + 4.0 * math.sin(frame.state.now * 3.1))
    return max(0, base + jitter)


def _draw_face_trapezoid(
    target: cv.DeckCanvas,
    frame: _RenderFrame,
    span: tuple[int, int, int],
    face: _FaceParams,
) -> None:
    fx, trap_y, face_w = span
    center_x = fx + face_w // 2
    oblique = face.s < _FLIP_OBLIQUE_TEXT_S

    if face_w >= _FLIP_FACE_TRAP_MIN_W:
        top_w = max(2, min(face_w - 2, round(_SHELL_TRAP_TOP_W * face.s)))
        for dy in range(_SHELL_TRAP_ROWS):
            row = trap_y + dy
            row_w = min(face_w - 2, top_w + round(dy * 2 * max(0.35, face.s)))
            left_x = center_x - row_w // 2
            if left_x - 1 > fx:
                target.put(left_x - 1, row, "◢", pal.TRAP, pal.SHELL)
            target.fill(left_x, row, row_w, 1, " ", pal.ICE, pal.TRAP)
            if left_x + row_w < fx + face_w - 1:
                target.put(left_x + row_w, row, "◣", pal.TRAP, pal.SHELL)

        if top_w >= _FLIP_HEAD_MIN_STRIP_W:
            target.put(center_x, trap_y, "⊕", pal.HUB_DIM, pal.TRAP)
            _draw_trapezoid_head(target, frame, (fx, trap_y, face_w), top_w=top_w, face=face)

    _draw_trapezoid_wings(target, frame, (fx, trap_y, face_w), face=face, oblique=oblique)


def _draw_engaged_magnetic_head(
    target: cv.DeckCanvas,
    mode: TransportMode,
    bay: tuple[int, int, int],
    *,
    scale_x: float,
) -> None:
    center_x, trap_y, head_w = bay
    if mode not in ("play", "rec") or head_w < _SHELL_HEAD_BLOCK_MIN_BAY_W:
        return
    block_w = max(_SHELL_HEAD_BLOCK_MIN_W, min(head_w - 4, round(_SHELL_HEAD_BLOCK_W * scale_x)))
    block_x = center_x - block_w // 2
    core_w = min(_SHELL_HEAD_CORE_W, max(1, block_w - 2))
    core_x0 = block_x + (block_w - core_w) // 2
    core_x1 = core_x0 + core_w

    if mode == "rec":
        flank_top = pal.mix(pal.BODY, pal.CORAL, 0.42)
        flank_bot = pal.mix(pal.BODY, pal.CORAL, 0.38)
        core_top = pal.mix(pal.CORAL, pal.NEON_HOT, 0.18)
        core_bot = pal.mix(pal.CORAL, pal.WHITE, 0.42)
    else:
        flank_top = pal.BODY
        flank_bot = pal.mix(pal.BODY, pal.BLUE, 0.14)
        core_top = pal.CYAN2
        core_bot = pal.mix(pal.CYAN2, pal.WHITE, 0.35)

    top_row = trap_y + _SHELL_HEAD_TOP_ROW_OFF
    bot_row = trap_y + _SHELL_HEAD_BOT_ROW_OFF
    for col in range(block_x, block_x + block_w):
        in_core = core_x0 <= col < core_x1
        target.put(col, top_row, " ", pal.DEEP, core_top if in_core else flank_top)
        target.put(col, bot_row, " ", pal.DEEP, core_bot if in_core else flank_bot)


def _draw_trapezoid_head(
    target: cv.DeckCanvas,
    frame: _RenderFrame,
    span: tuple[int, int, int],
    *,
    top_w: int,
    face: _FaceParams,
) -> None:
    fx, trap_y, face_w = span
    center_x = fx + face_w // 2
    head_w = max(2, min(top_w - 2, round(_SHELL_HEAD_W * face.s)))
    head_x = center_x - head_w // 2
    target.fill(head_x, trap_y + 1, head_w, _SHELL_HEAD_H, " ", pal.ICE, pal.CAS_VOID)
    if head_w >= _FLIP_HEAD_MIN_STRIP_W:
        if face.is_flip:
            retracted_fg = pal.mix(pal.BORDER, pal.CAS_VOID, _FLIP_HEAD_RETRACT_DIM)
            retract_row = trap_y + _SHELL_HEAD_RETRACT_OFF
            target.hline(head_x + 1, retract_row, head_w - 2, "─", retracted_fg, pal.CAS_VOID)
        else:
            tape_col = pal.mix(pal.TAPE_HI, pal.CORAL, 0.35) if frame.state.mode == "rec" else pal.TAPE_HI
            target.hline(head_x + 1, trap_y + 1, head_w - 2, "━", tape_col, pal.CAS_VOID)
            _draw_engaged_magnetic_head(
                target,
                frame.state.mode,
                (center_x, trap_y, head_w),
                scale_x=face.s,
            )

    if top_w >= _FLIP_FACE_TRAP_HOLES_W:
        hole_off = max(2, round(7 * face.s))
        if head_x - hole_off > fx + 2:
            target.put(head_x - hole_off, trap_y + 2, "●", pal.CAS_VOID, pal.TRAP)
        if head_x + head_w + hole_off - 1 < fx + face_w - 3:
            target.put(head_x + head_w + hole_off - 1, trap_y + 2, "●", pal.CAS_VOID, pal.TRAP)
        if top_w >= _FLIP_FACE_TRAP_SLOTS_W:
            slot_off = max(1, round(4 * face.s))
            target.put(head_x - slot_off, trap_y + 3, "▬", pal.CAS_VOID, pal.TRAP)
            target.put(head_x + head_w + slot_off - 1, trap_y + 3, "▬", pal.CAS_VOID, pal.TRAP)


def _draw_trapezoid_wings(
    target: cv.DeckCanvas,
    frame: _RenderFrame,
    span: tuple[int, int, int],
    *,
    face: _FaceParams,
    oblique: bool,
) -> None:
    fx, trap_y, face_w = span
    if not oblique and face_w >= _FLIP_FACE_LOWER_FULL_W:
        target.put(fx + 4, trap_y + 1, "WIND", pal.DIM, pal.SHELL)
        target.put(fx + 4, trap_y + 2, f"{round(face.wind * 100):02d}%", pal.ICE, pal.SHELL, bold=True)
        mode_col = pal.mix(pal.GOLD, pal.ORANGE, 0.35) if face.is_flip else frame.theme.accent
        target.rput(fx + face_w - 4, trap_y + 1, "MODE", pal.DIM, pal.SHELL)
        target.rput(fx + face_w - 4, trap_y + 2, frame.theme.mode_tag, mode_col, pal.SHELL, bold=True)
    elif face_w >= _FLIP_FACE_LOWER_WING_W:
        wing_dash = pal.mix(pal.DIM, pal.SHELL, 0.50)
        target.put(fx + 3, trap_y + 1, "──", wing_dash, pal.SHELL)
        target.put(fx + 3, trap_y + 2, "──", pal.mix(pal.ICE, pal.SHELL, 0.55), pal.SHELL)
        target.put(fx + face_w - 5, trap_y + 1, "──", wing_dash, pal.SHELL)
        target.put(fx + face_w - 5, trap_y + 2, "──", pal.mix(pal.GOLD, pal.SHELL, 0.55), pal.SHELL)


@dataclass(frozen=True, slots=True)
class _FlankPalette:
    rim_hue: int
    rim_hairline: int
    outer_edge: int
    body: int
    hi: int
    trap: int
    slot_lip: int
    tape_hint: int
    slot_y0: int
    slot_y1: int
    trap_y0: int
    screw_rows: tuple[int, int]
    seam_rows: tuple[int, int, int]


def _build_flank_palette(kin: _FlipKinematics, sh: int, reel_h: int) -> _FlankPalette:
    rim_hue = pal.mix(pal.BLUE, pal.MAGENTA, kin.rim_u)
    spec_strength = 0.55 + 0.35 * math.sin(kin.theta)
    return _FlankPalette(
        rim_hue=rim_hue,
        rim_hairline=pal.mix(pal.SHELL_HI, rim_hue, spec_strength),
        outer_edge=pal.mix(pal.BORDER, pal.SHELL_HI, 0.45),
        body=pal.mix(pal.SHELL, pal.RIM, 0.35),
        hi=pal.mix(pal.SHELL, pal.SHELL_HI, 0.55),
        trap=pal.mix(pal.TRAP, pal.SHELL, 0.30),
        slot_lip=pal.mix(pal.BORDER, pal.CAS_VOID, 0.55),
        tape_hint=pal.mix(pal.CAS_VOID, pal.TAPE, 0.50),
        slot_y0=_SHELL_WIN_Y_OFF + 1,
        slot_y1=_SHELL_WIN_Y_OFF + reel_h - 2,
        trap_y0=_SHELL_WIN_Y_OFF + reel_h + 2,
        screw_rows=(_FLIP_SCREW_ROW_TOP, sh - _FLIP_SCREW_ROW_BOT_OFF),
        seam_rows=(_SHELL_WIN_Y_OFF, _SHELL_WIN_Y_OFF + reel_h - 1, _SHELL_WIN_Y_OFF + reel_h + 1),
    )


def _draw_dark_molded_flank(
    target: cv.DeckCanvas,
    flank_rect: Rect,
    kin: _FlipKinematics,
    reel_h: int,
) -> None:
    ex, sy, edge_cols, sh = flank_rect
    if edge_cols <= 0:
        return
    fp = _build_flank_palette(kin, sh, reel_h)
    if edge_cols == 1:
        _draw_flank_1col(target, (ex, sy, sh), kin, fp)
    elif edge_cols == _FLIP_FLANK_TWO_COLS:
        _draw_flank_2col(target, (ex, sy, sh), kin, fp)
    else:
        _draw_flank_3col(target, (ex, sy, sh), fp)


def _draw_flank_1col(
    target: cv.DeckCanvas,
    span: tuple[int, int, int],
    kin: _FlipKinematics,
    fp: _FlankPalette,
) -> None:
    ex, sy, sh = span
    ch = "▏" if kin.flank_on_right else "▕"
    for ry in range(sh):
        row = sy + ry
        is_slot = fp.slot_y0 <= ry <= fp.slot_y1
        is_trap = fp.trap_y0 <= ry < sh - 1
        bg = pal.CAS_VOID if is_slot else (fp.trap if is_trap else (fp.hi if ry == 0 else fp.body))
        if ry == 0:
            target.put(ex, row, "▔", fp.rim_hairline, bg)
        elif ry in fp.screw_rows:
            target.put(ex, row, "·", pal.DIM, bg)
        elif is_slot:
            target.put(ex, row, ch, pal.mix(fp.rim_hairline, pal.BORDER, 0.45), pal.CAS_VOID)
        else:
            target.put(ex, row, ch, pal.RIM if ry == sh - 1 else fp.rim_hairline, bg)


def _draw_flank_2col(
    target: cv.DeckCanvas,
    span: tuple[int, int, int],
    kin: _FlipKinematics,
    fp: _FlankPalette,
) -> None:
    ex, sy, sh = span
    seam_x = ex if kin.flank_on_right else ex + 1
    outer_x = ex + 1 if kin.flank_on_right else ex
    seam_ch = "▏" if kin.flank_on_right else "▕"
    outer_ch = "▕" if kin.flank_on_right else "▏"

    for ry in range(sh):
        row = sy + ry
        if ry == 0:
            target.put(seam_x, row, "▔", fp.rim_hairline, fp.hi)
            target.put(outer_x, row, "▔", pal.SHELL_HI, fp.body)
        elif ry == sh - 1:
            target.put(seam_x, row, "▁", pal.RIM, fp.body)
            target.put(outer_x, row, "▁", pal.RIM, pal.RIM)
        elif ry in fp.screw_rows:
            pin_bg = fp.trap if ry >= fp.trap_y0 else fp.body
            target.put(seam_x, row, seam_ch, fp.rim_hairline, pin_bg)
            target.put(outer_x, row, "·", pal.HUB_DIM, pin_bg)
        elif fp.slot_y0 <= ry <= fp.slot_y1:
            target.put(seam_x, row, seam_ch, fp.rim_hairline, pal.CAS_VOID)
            target.put(outer_x, row, outer_ch, fp.slot_lip, pal.CAS_VOID)
        elif ry in (1, 4):
            target.put(seam_x, row, seam_ch, fp.rim_hairline, pal.mix(fp.hi, fp.rim_hue, 0.35))
            target.put(outer_x, row, outer_ch, fp.outer_edge, fp.body)
        elif fp.trap_y0 <= ry < sh - 1:
            target.put(seam_x, row, seam_ch, pal.mix(fp.rim_hairline, pal.BORDER, 0.35), fp.trap)
            target.put(outer_x, row, outer_ch, pal.BORDER, fp.trap)
        else:
            target.put(seam_x, row, seam_ch, fp.rim_hairline, fp.body)
            target.put(outer_x, row, outer_ch, fp.outer_edge, fp.body)


def _draw_flank_3col(
    target: cv.DeckCanvas,
    span: tuple[int, int, int],
    fp: _FlankPalette,
) -> None:
    ex, sy, sh = span
    c0, c1, c2 = ex, ex + 1, ex + 2
    left_rim = pal.mix(pal.BORDER, pal.BLUE, 0.45)
    slot_cheek = pal.mix(pal.SHELL, pal.CAS_VOID, 0.55)

    for ry in range(sh):
        row = sy + ry
        if ry == 0:
            target.put(c0, row, "▄", pal.SHELL_HI, pal.PANEL)
            target.put(c1, row, "▄", pal.SHELL_HI, pal.PANEL)
            target.put(c2, row, "▄", pal.mix(pal.SHELL_HI, fp.rim_hairline, 0.55), pal.PANEL)
        elif ry == sh - 1:
            target.put(c0, row, "▀", pal.RIM, pal.PANEL)
            target.put(c1, row, "▀", pal.RIM, pal.PANEL)
            target.put(c2, row, "▀", pal.mix(pal.RIM, fp.rim_hairline, 0.35), pal.PANEL)
        elif ry in fp.screw_rows:
            pin_bg = fp.trap if ry >= fp.trap_y0 else fp.body
            target.put(c0, row, "▏", left_rim, pin_bg)
            target.put(c1, row, "⊕", pal.HUB_DIM, pin_bg)
            target.put(c2, row, "▕", fp.rim_hairline, pin_bg)
        elif fp.slot_y0 <= ry <= fp.slot_y1:
            slot_ch = "┆" if ry in (fp.slot_y0 + 1, fp.slot_y1 - 1) else "│"
            target.put(c0, row, "▏", left_rim, slot_cheek)
            target.put(c1, row, slot_ch, fp.tape_hint, pal.CAS_VOID)
            target.put(c2, row, "▕", fp.rim_hairline, slot_cheek)
        elif ry in (1, 4):
            target.put(c0, row, "▏", left_rim, fp.hi)
            target.put(c1, row, "─", pal.mix(pal.SHELL_HI, fp.rim_hue, 0.35), pal.SHELL)
            target.put(c2, row, "▕", fp.rim_hairline, fp.hi)
        elif ry in fp.seam_rows:
            target.put(c0, row, "▏", left_rim, fp.body)
            target.put(c1, row, "─", pal.BORDER, fp.body)
            target.put(c2, row, "▕", fp.rim_hairline, fp.body)
        elif fp.trap_y0 <= ry < sh - 1:
            target.put(c0, row, "▏", pal.BORDER, fp.trap)
            target.put(c1, row, "─" if ry % 2 == 1 else " ", pal.SHELL_HI, fp.trap)
            target.put(c2, row, "▕", pal.mix(fp.rim_hairline, pal.SHELL_HI, 0.35), fp.trap)
        else:
            target.put(c0, row, "▏", left_rim, fp.body)
            target.put(c1, row, " ", pal.ICE, fp.body)
            target.put(c2, row, "▕", fp.rim_hairline, fp.body)


# ---------------------------------------------------------------------------
# 6. T+ LCD, 5 Native Transport Keys, and Progress Panel
# ---------------------------------------------------------------------------


def _draw_lcd(scr: cv.DeckCanvas, frame: _RenderFrame) -> None:
    lx, ly, lw, lh = frame.layout.lcd
    whole = max(0, int(frame.elapsed))
    right_lbl = _lcd_right_title(whole)
    scr.panel(lx, ly, lw, lh, "T+", pal.LILAC, bg=pal.PANEL)
    scr.rput(lx + lw - 1, ly, f" {right_lbl} ", pal.DIM, pal.PANEL)

    digit_fg = _lcd_color(frame.state.mode)
    if whole >= _HUNDRED_HOURS_S:
        hours, mins = _split_compact_hours(whole)
        cv.draw_lcd(scr, lx + 2, ly + 1, f"{hours:03d}", digit_fg, pal.PANEL, gap=1)
        scr.put(lx + 14, ly + 1, "HR", pal.GOLD, pal.PANEL, bold=True)
        scr.put(lx + 14, ly + 3, f"{mins:02d}m", pal.DIM, pal.PANEL)
        return

    if whole >= _SECONDS_PER_HOUR:
        left_two = f"{whole // _SECONDS_PER_HOUR:02d}"
        right_two = f"{(whole % _SECONDS_PER_HOUR) // _SECONDS_PER_MINUTE:02d}"
    else:
        left_two = f"{whole // _SECONDS_PER_MINUTE:02d}"
        right_two = f"{whole % _SECONDS_PER_MINUTE:02d}"

    cv.draw_lcd(scr, lx + 3, ly + 1, left_two, digit_fg, pal.PANEL, gap=0)
    colon_on = frame.state.mode not in ("play", "rec", "rew") or int(frame.state.now * 2.0) % 2 == 0
    colon_fg = digit_fg if colon_on else pal.mix(digit_fg, pal.PANEL, 0.42)
    scr.put(lx + 9, ly + 1, "╻", colon_fg, pal.PANEL, bold=True)
    scr.put(lx + 9, ly + 3, "╹", colon_fg, pal.PANEL, bold=True)
    cv.draw_lcd(scr, lx + 10, ly + 1, right_two, digit_fg, pal.PANEL, gap=0)


def _lcd_right_title(whole_seconds: int) -> str:
    if whole_seconds >= _HUNDRED_HOURS_S:
        return "100h+"
    if whole_seconds >= _SECONDS_PER_HOUR:
        return "overnight"
    return "recorded"


def _lcd_color(mode: TransportMode) -> int:
    if mode == "done":
        return pal.GREEN
    if mode == "error":
        return pal.CORAL
    if mode in ("flip", "stopping"):
        return pal.GOLD
    if mode == "standby":
        return pal.DIM
    return pal.CYAN


def _draw_transport_keys(scr: cv.DeckCanvas, frame: _RenderFrame) -> None:
    active_key = frame.theme.active_key
    soft_flip_hold = frame.state.mode == "flip"
    for idx, (rect, (label, sub, idle_tint)) in enumerate(
        zip(frame.layout.transport, _TRANSPORT_KEYS, strict=True)
    ):
        kx, ky, kw, kh = rect
        is_lit = idx == active_key
        if is_lit:
            accent = pal.mix(pal.GOLD, pal.ORANGE, 0.35) if soft_flip_hold else frame.theme.accent
            sub_txt = "FLIPPING" if soft_flip_hold else sub.upper()
            sub_col = pal.mix(accent, pal.ICE, 0.45)
            scr.box(kx, ky, kw, kh, accent, pal.PANEL, style="round")
            _put_centered(scr, (kx + 1, ky + 1, kw - 2), label, (accent, pal.PANEL, True))
            _put_centered(scr, (kx + 1, ky + 2, kw - 2), sub_txt, (sub_col, pal.PANEL, False))
            _put_centered(scr, (kx + 1, ky + 3, kw - 2), _ACTIVE_KEY_LED, (accent, pal.PANEL, True))
        else:
            scr.box(kx, ky, kw, kh, pal.LINE, pal.PANEL, style="round")
            _put_centered(scr, (kx + 1, ky + 1, kw - 2), label, (pal.BODY, pal.PANEL, False))
            _put_centered(scr, (kx + 1, ky + 2, kw - 2), sub, (pal.SLATE, pal.PANEL, False))
            _put_centered(
                scr,
                (kx + 1, ky + 3, kw - 2),
                _INACTIVE_KEY_LED,
                (pal.mix(pal.GUTTER, idle_tint, 0.25), pal.PANEL, False),
            )


def _progress_pill_spec(frame: _RenderFrame) -> tuple[str, int]:
    state = frame.state
    stage_lbl = (state.active_stage_name or "ready").upper()
    side_a_step = min(_SIDE_A_COUNT, frame.active_stage_idx + 1)
    side_b_total = max(1, _STAGE_COUNT - _SIDE_A_COUNT)
    side_b_step = max(1, min(side_b_total, frame.active_stage_idx - _SIDE_A_COUNT + 1))
    specs: dict[TransportMode, tuple[str, int]] = {
        "standby": ("STANDBY", pal.STORM),
        "play": (f"SIDE A · {side_a_step:02d}/{_SIDE_A_COUNT:02d} {stage_lbl}", pal.BLUE),
        "rec": (f"SIDE B · {side_b_step:02d}/{side_b_total:02d} {stage_lbl}", pal.LILAC),
        "rew": ("REWIND · TO THE SOURCE", pal.LILAC),
        "flip": ("SIDE A · DONE · FLIP", pal.BLUE),
        "done": (f"LOCKED · {_STAGE_COUNT}/{_STAGE_COUNT} DONE", pal.GREEN),
    }
    return specs.get(state.mode, (f"{frame.theme.status_pill} · {stage_lbl}", frame.theme.accent))


def _draw_progress(scr: cv.DeckCanvas, frame: _RenderFrame) -> None:
    px, py, pw, ph = frame.layout.progress
    state = frame.state

    pill_txt, prog_accent = _progress_pill_spec(frame)
    pill_fg = pal.BODY if state.mode == "standby" else pal.DEEP
    scr.pill(px, py, pill_txt, prog_accent, pill_fg, bold=True)

    bar_frac = (
        0.0 if state.mode == "standby" else (1.0 if state.mode in ("done", "flip") else frame.wind_frac)
    )
    pct_txt = f"{bar_frac * 100:5.1f} %"
    pct_fg = pal.DIM if state.mode == "standby" else pal.BLUE
    scr.rput(px + pw - 1, py, pct_txt, pct_fg, pal.BG, bold=True)

    bar_col = pal.DIM if state.mode == "standby" else prog_accent
    _draw_subcell_bar(scr, (px, py + 1, pw), bar_frac, bar_col)
    _draw_mono_stage_track(scr, frame, (px, py + 2, pw))

    if ph >= _PROG_CAPTION_MIN_H:
        cap = "tracks: the stages of c2m make · counter: this file's time, side B estimated"
        scr.put(px, py + 3, cv.fit(cap, pw), pal.SLATE, pal.BG)


def _draw_subcell_bar(
    scr: cv.DeckCanvas,
    bar_rect: tuple[int, int, int],
    frac: float,
    accent: int,
) -> None:
    px, row, pw = bar_rect
    bar_w = max(2, pw - _PROG_BAR_BRACKETS)
    scr.put(px, row, "[", pal.BLUE, pal.BG, bold=True)
    scr.put(px + pw - 1, row, "]", pal.BLUE, pal.BG, bold=True)

    exact = cv.clamp(frac) * bar_w
    full_cells = int(exact)
    eighth = min(_PROG_SUB_STEPS, int((exact - full_cells) * _PROG_SUB_STEPS))
    empty_col = pal.mix(accent, pal.BG, 0.50)

    for idx in range(bar_w):
        col = px + 1 + idx
        if idx < full_cells:
            scr.put(col, row, "█", accent, pal.BG)
        elif idx == full_cells and eighth > 0:
            scr.put(col, row, _SUB_BLOCKS[eighth], accent, pal.BG)
        else:
            scr.put(col, row, "░", empty_col, pal.BG)


def _draw_mono_stage_track(
    scr: cv.DeckCanvas,
    frame: _RenderFrame,
    track_rect: tuple[int, int, int],
) -> None:
    px, row, pw = track_rect
    span = max(1, pw - 2)
    step = span / _STAGE_COUNT
    for idx, st in enumerate(frame.stages):
        x0 = px + 1 + round(idx * step)
        x1 = px + 1 + round((idx + 1) * step) - 1
        if x1 <= x0:
            continue
        side_col = pal.LILAC if st.index >= _SIDE_A_COUNT else pal.BLUE
        if st.index == frame.active_stage_idx and frame.state.mode in ("play", "rec"):
            scr.hline(x0, row, x1 - x0, "━", side_col, pal.BG)
        elif st.status == "done" or frame.state.mode == "rew":
            scr.hline(x0, row, x1 - x0, "─", pal.mix(side_col, pal.BG, 0.45), pal.BG)
        else:
            scr.hline(x0, row, x1 - x0, "─", pal.GUTTER, pal.BG)


# ---------------------------------------------------------------------------
# 7. LEVELS Panel (Stereo VU Meters + 6 Corpus Counters)
# ---------------------------------------------------------------------------


def _draw_levels(scr: cv.DeckCanvas, frame: _RenderFrame) -> None:
    lx, ly, lw, lh = frame.layout.levels
    scr.panel(lx, ly, lw, lh, "LEVELS", pal.CYAN, right="VU", right_fg=pal.DIM, bg=pal.PANEL)

    inner_w = lw - 2
    seg_w = max(8, min(_VU_MAX_SEGS, inner_w - 14))
    _draw_vu_row(
        scr,
        _VuSpec(
            col=lx + 1,
            row=ly + 1,
            width=seg_w,
            label="READ ",
            pill_bg=pal.BLUE,
            level=frame.vu_read,
            peak=frame.vu_read_peak,
            cool_start=pal.BLUE,
            cool_end=pal.CYAN,
        ),
        right_col=lx + lw - 1,
    )
    _draw_vu_row(
        scr,
        _VuSpec(
            col=lx + 1,
            row=ly + 2,
            width=seg_w,
            label="WRITE",
            pill_bg=pal.LILAC,
            level=frame.vu_write,
            peak=frame.vu_write_peak,
            cool_start=pal.LILAC,
            cool_end=pal.MAGENTA,
        ),
        right_col=lx + lw - 1,
    )

    _draw_vu_scale(scr, (lx + 7, ly + 3, seg_w), right_limit=lx + lw - 1)

    scr.hline(lx + 1, ly + 4, inner_w, "─", pal.LINE, pal.PANEL)
    grid_pad = 1 if inner_w >= _MANIFEST_WIDE_INNER else 0
    _draw_counter_grid(scr, frame.state.levels, (lx + 1 + grid_pad, ly + 5, inner_w - 2 * grid_pad))


def _draw_vu_scale(scr: cv.DeckCanvas, span: tuple[int, int, int], *, right_limit: int) -> None:
    scale_x, row, seg_w = span
    marks = _VU_FULL_MARKS if seg_w >= _VU_WIDE_SCALE_SEGS else _VU_COMPACT_MARKS
    min_col = scale_x - 1
    for label, frac in marks:
        center = scale_x + round(frac * seg_w - _HALF_STEP)
        start = max(min_col, center - len(label) // 2)
        if start + len(label) > right_limit:
            continue
        is_hot = frac >= _VU_SCALE_HOT_V
        fg = pal.CORAL if is_hot else pal.mix(pal.BLUE, pal.DIM, 0.45)
        scr.put(start, row, label, fg, pal.PANEL, bold=is_hot)
        min_col = start + len(label) + 1


def _draw_vu_row(scr: cv.DeckCanvas, spec: _VuSpec, *, right_col: int) -> None:
    scr.put(spec.col, spec.row, spec.label, pal.DEEP, spec.pill_bg, bold=True)
    bar_x = spec.col + 6
    level = cv.clamp(spec.level)
    peak = cv.clamp(spec.peak)
    half_bin = _HALF_STEP / max(1, spec.width)

    for idx in range(spec.width):
        frac = (idx + _HALF_STEP) / max(1, spec.width)
        lit = frac <= level
        is_peak = peak > _FFT_MIN_REM and abs(frac - peak) < half_bin + _VU_PEAK_TOL
        if lit:
            fg = _vu_segment_color(frac, spec.cool_start, spec.cool_end)
            scr.put(bar_x + idx, spec.row, "▮", fg, pal.PANEL)
        elif is_peak:
            pk_fg = (
                pal.WHITE if frac >= _VU_HOT_FRAC else _vu_segment_color(frac, spec.cool_start, spec.cool_end)
            )
            scr.put(bar_x + idx, spec.row, "▮", pk_fg, pal.PANEL, bold=True)
        else:
            scr.put(bar_x + idx, spec.row, "▮", pal.LINE, pal.PANEL)

    if level <= _VU_FLOOR_EPS:
        db_str = "-∞ dB"
        db_fg = pal.DIM
    else:
        db_val = round(_VU_LOG_SCALE * math.log10(max(_VU_LOG_MIN, level)) + _VU_LOG_OFFSET)
        db_str = f"{db_val:+d} dB" if db_val > 0 else f"{db_val:d} dB"
        db_fg = pal.CORAL if db_val >= 0 else pal.DIM
    scr.rput(right_col, spec.row, db_str, db_fg, pal.PANEL)


def _vu_segment_color(frac: float, cool_start: int, cool_end: int) -> int:
    if frac >= _VU_HOT_FRAC:
        return pal.CORAL
    if frac >= _VU_WARM_FRAC:
        return pal.GOLD
    return pal.mix(cool_start, cool_end, frac / _VU_WARM_FRAC)


def _draw_counter_grid(scr: cv.DeckCanvas, lv: CassetteLevels, grid_rect: tuple[int, int, int]) -> None:
    gx, gy, gw = grid_rect
    gap = 2 if gw >= _MANIFEST_WIDE_INNER - 2 else 1
    col_w = (gw - gap) // 2
    right_x = gx + col_w + gap
    compact = col_w < _LEVELS_WIDE_COL_W

    rows: tuple[tuple[tuple[str, int, int], tuple[str, int, int]], ...] = (
        (("pages", lv.pages, pal.CYAN), ("scrns" if compact else "screens", lv.screens, pal.CYAN)),
        (
            ("blks" if compact else "blocks", lv.blocks, pal.CYAN),
            ("elems" if compact else "elements", lv.elements, pal.CYAN),
        ),
        (("pairs", lv.pairs, pal.LILAC), ("accpt" if compact else "accepted", lv.accepted, pal.GREEN)),
    )
    for dy, (left_item, right_item) in enumerate(rows):
        ry = gy + dy
        _draw_counter_cell(scr, gx, ry, col_w, left_item)
        _draw_counter_cell(scr, right_x, ry, gw - (right_x - gx), right_item)


def _draw_counter_cell(
    scr: cv.DeckCanvas,
    col: int,
    row: int,
    width: int,
    item: tuple[str, int, int],
) -> None:
    label, count, accent = item
    num_str = cv.fit(_fmt_count(count), max(3, width - 3))
    num_fg = accent if count > 0 else pal.SLATE
    num_x = scr.rput(col + width, row, num_str, num_fg, pal.PANEL, bold=count > 0)
    lbl_room = max(2, num_x - col - 1)
    scr.put(col, row, cv.fit(label, lbl_room), pal.DIM, pal.PANEL)


# ---------------------------------------------------------------------------
# 8. LIVE PAGE Panel
# ---------------------------------------------------------------------------


def _draw_live_page(scr: cv.DeckCanvas, frame: _RenderFrame) -> None:
    px, py, pw, ph = frame.layout.live_page
    state = frame.state
    lp = state.live_page
    if lp is None:
        right_lbl = f"waiting {state.workspace_label or 'inbox/'}"
        scr.panel(px, py, pw, ph, "LIVE PAGE", pal.GOLD, right=right_lbl, right_fg=pal.DIM, bg=pal.PANEL)
        cy = py + ph // 2
        if state.mode == "standby":
            _put_centered(scr, (px + 1, cy - 1, pw - 2), "INBOX READY", (pal.DIM, pal.PANEL, True))
            _put_centered(
                scr, (px + 1, cy + 1, pw - 2), "drop pdf / epub / scan", (pal.SLATE, pal.PANEL, False)
            )
        else:
            _put_centered(scr, (px + 1, cy - 1, pw - 2), "AWAITING PAGE", (pal.GOLD, pal.PANEL, True))
            stage_note = f"stage · {state.active_stage_name or 'standby'}"
            _put_centered(
                scr, (px + 1, cy + 1, pw - 2), cv.fit(stage_note, pw - 4), (pal.DIM, pal.PANEL, False)
            )
            _put_centered(scr, (px + 1, cy + 2, pw - 2), "pdf · epub · scan", (pal.SLATE, pal.PANEL, False))
        return

    right_lbl = (
        f"p.{lp.page_no:02d}/{lp.total_pages:02d} · {lp.lang or '—'}"
        if pw >= _LIVE_PAGE_WIDE_W
        else f"p.{lp.page_no}/{lp.total_pages}"
    )
    if state.mode == "rec":
        lp_pill = pal.CORAL
    elif state.mode == "rew":
        lp_pill = pal.LILAC
    elif state.mode == "done":
        lp_pill = pal.GREEN
    else:
        lp_pill = pal.CYAN
    scr.panel(px, py, pw, ph, "LIVE PAGE", lp_pill, right=right_lbl, right_fg=pal.DIM, bg=pal.PANEL)

    prev_w = 18 if pw >= _LIVE_PAGE_WIDE_W else 13
    prev_h = max(4, ph - 2)
    prev_rect = (px + 2, py + 1, prev_w, prev_h)
    use_inline = state.inline_images and lp.can_render_png
    if use_inline:
        scr.box(prev_rect[0], prev_rect[1], prev_rect[2], prev_rect[3], pal.GUTTER, pal.VOID, style="single")
        scr.add_slot("page", prev_rect[0] + 1, prev_rect[1] + 1, prev_rect[2] - 2, prev_rect[3] - 2)
    else:
        cv.paint_page_wireframe(
            scr,
            prev_rect,
            lp.elements,
            (lp.width_pt, lp.height_pt),
            show_boxes=True,
            show_active=True,
        )

    meta_x = px + 2 + prev_w + 1
    meta_w = max(6, px + pw - 1 - meta_x)
    _draw_live_page_meta(scr, lp, (meta_x, py + 1, meta_w, prev_h), inline=use_inline)


def _draw_live_page_meta(
    scr: cv.DeckCanvas,
    lp: CassetteLivePage,
    meta_rect: Rect,
    *,
    inline: bool,
) -> None:
    mx, my, mw, mh = meta_rect
    scr.put(mx, my, cv.fit(lp.doc_name, mw), pal.WHITE, pal.PANEL, bold=True)
    scr.put(mx, my + 1, cv.fit(f"p.{lp.page_no}/{lp.total_pages}", mw), pal.CYAN, pal.PANEL)
    dims = f"{round(lp.width_pt)}\u00d7{round(lp.height_pt)} pt"
    scr.put(mx, my + 2, cv.fit(dims, mw), pal.DIM, pal.PANEL)

    for idx, (kind, count) in enumerate(lp.element_summary[:_LIVE_PAGE_MAX_CHIPS]):
        ry = my + 4 + idx
        if ry >= my + mh - 4:
            break
        chip_col, short_lbl = _ELEMENT_CHIPS.get(kind, (pal.DIM, kind[:3]))
        scr.put(mx, ry, "■", chip_col, pal.PANEL)
        scr.put(mx + 2, ry, cv.fit(f"{count} {short_lbl}", max(2, mw - 2)), pal.BODY, pal.PANEL)

    lang_row = min(my + mh - 5, my + 9)
    scr.put(mx, lang_row, cv.fit(f"lang {lp.lang or '—'}", mw), pal.CYAN, pal.PANEL)
    scr.put(mx, lang_row + 1, cv.fit(f"sha {lp.sha_short[:8]}", mw), pal.DIM, pal.PANEL)

    lock_row = min(my + mh - 2, my + _LIVE_PAGE_LOCK_MIN_ROW)
    lock_txt = cv.fit(lp.lock_label or "PARSED", max(3, mw - 2))
    lock_upper = lock_txt.upper()
    lock_bg = pal.GOLD if ("PROOF" in lock_upper or "LOCK" in lock_upper) else pal.TEAL
    scr.pill(mx, lock_row, lock_txt, lock_bg, pal.DEEP, bold=True)

    if my + mh - 1 > lock_row:
        scr.put(mx, my + mh - 1, cv.fit("INLINE PNG" if inline else "WIREFRAME", mw), pal.SLATE, pal.PANEL)


# ---------------------------------------------------------------------------
# 9. TICKER Panel
# ---------------------------------------------------------------------------


def _draw_ticker(scr: cv.DeckCanvas, frame: _RenderFrame) -> None:
    tx, ty, tw, th = frame.layout.ticker
    scr.panel(tx, ty, tw, th, "TICKER", pal.BLUE, right="ledger", right_fg=pal.DIM, bg=pal.PANEL)

    entries = frame.state.ticker
    if not entries:
        scr.put(tx + 2, ty + 1, cv.fit("awaiting pipeline events", tw - 4), pal.SLATE, pal.PANEL)
        return

    max_rows = max(1, th - 2)
    visible = entries[-max_rows:]
    wide = tw >= _TICKER_WIDE_W
    newest_idx = len(visible) - 1
    top_pad = max_rows - len(visible)

    for idx, entry in enumerate(visible):
        ry = ty + 1 + top_pad + idx
        raw_ts = entry.timestamp
        ts = raw_ts[3:8] if raw_ts.startswith("00:") and len(raw_ts) >= _TICKER_FULL_TS_LEN else raw_ts[:8]
        badge_code = entry.badge.upper()[:3] or "C2M"
        badge_bg = _ticker_badge_color(badge_code, entry.level)
        msg_fg = _ticker_msg_color(entry.level, newest=idx == newest_idx)

        x = scr.put(tx + 2, ry, ts, pal.SLATE, pal.PANEL)
        if wide:
            x = scr.pill(x + 1, ry, badge_code, badge_bg, pal.DEEP, bold=True)
        else:
            x = scr.put(x + 1, ry, badge_code, pal.DEEP, badge_bg, bold=True)
        is_newest = idx == newest_idx
        msg_room = max(4, tx + tw - 2 - (x + 1) - (1 if is_newest else 0))
        clipped_msg = cv.fit(entry.message, msg_room)
        end_x = scr.put(x + 1, ry, clipped_msg, msg_fg, pal.PANEL, bold=is_newest)
        if is_newest and end_x < tx + tw - 1 and int(frame.state.now * 3.0) % 2 == 0:
            scr.put(end_x, ry, "█", pal.NEON, pal.PANEL)


def _ticker_badge_color(code: str, level: Literal["info", "ok", "warn", "error"]) -> int:
    if level == "error":
        return pal.CORAL
    if level == "warn":
        return pal.GOLD
    return _BADGE_COLORS.get(code, pal.GREEN if level == "ok" else pal.BLUE)


def _ticker_msg_color(level: Literal["info", "ok", "warn", "error"], *, newest: bool) -> int:
    if level == "error":
        return pal.CORAL
    if level == "warn":
        return pal.GOLD
    if level == "ok":
        return pal.GREEN if newest else pal.TEAL
    return pal.ICE if newest else pal.BODY


# ---------------------------------------------------------------------------
# 10. Status Bar
# ---------------------------------------------------------------------------


def _draw_status_bar(scr: cv.DeckCanvas, frame: _RenderFrame) -> None:
    _, y, w, _ = frame.layout.status
    theme = frame.theme
    scr.fill(0, y, w, 1, " ", pal.BODY, pal.DEEP)
    pill_col = pal.BLUE if frame.state.mode == "play" else theme.accent
    x = scr.pill(1, y, theme.status_pill, pill_col, pal.DEEP, bold=True)
    scr.put(x, y, "▓▒░", pill_col, pal.DEEP)
    x += 4

    rx = w - 2
    if frame.state.mode == "done" and (frame.state.can_show_rows or frame.state.can_verify_export):
        rx = scr.rput(rx, y, "quit", pal.SLATE, pal.DEEP) - 1
        rx = scr.rput(rx, y, "q", pal.BODY, pal.DEEP, bold=True) - 1
        if frame.state.can_verify_export:
            rx = scr.rput(rx, y, "·", pal.GUTTER, pal.DEEP) - 1
            rx = scr.rput(rx, y, "verify", pal.SLATE, pal.DEEP) - 1
            rx = scr.rput(rx, y, "v", pal.GREEN, pal.DEEP, bold=True) - 1
        if frame.state.can_show_rows:
            rx = scr.rput(rx, y, "·", pal.GUTTER, pal.DEEP) - 1
            rx = scr.rput(rx, y, "inspect", pal.SLATE, pal.DEEP) - 1
            rx = scr.rput(rx, y, "i", pal.CYAN, pal.DEEP, bold=True) - 1
        rx -= 1
    else:
        rx = scr.rput(rx, y, "C2M_DECK=compact", pal.BODY, pal.DEEP, bold=True) - 1
        rx = scr.rput(rx, y, "·", pal.GUTTER, pal.DEEP) - 1
        rx = scr.rput(rx, y, "stop", pal.SLATE, pal.DEEP) - 1
        rx = scr.rput(rx, y, "Ctrl-C", pal.BODY, pal.DEEP, bold=True) - 2

    detail = frame.state.status_detail or f"{frame.state.active_stage_name or 'signal deck'} · ready"
    scr.put(x, y, cv.fit(detail, max(8, rx - x)), pal.BODY, pal.DEEP)


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _put_centered(
    scr: cv.DeckCanvas,
    span: tuple[int, int, int],
    text: str,
    style: tuple[int, int, bool],
) -> None:
    col, row, width = span
    fg, bg, bold = style
    clipped = cv.fit(text, width)
    x0 = col + max(0, (width - cv.cell_w(clipped)) // 2)
    scr.put(x0, row, clipped, fg, bg, bold=bold)
