"""Full-screen Cassette Signal Deck renderer (`140..160` x `40..45`)."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

from chaos_to_model.cli.deck import canvas as cv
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

_FFT_BANDS = 22
_FFT_PEAK_SAMPLES = 5
_FFT_PEAK_STEP_S = 0.14
_FFT_PEAK_DECAY = 0.045
_FFT_MIN_DB = -42.0
_FFT_DB_SPAN = 42.0
_FFT_RATE_NORM = 12.0
_FFT_BLOCK_STEPS = 8
_FFT_MIN_REM = 0.05
_FFT_GRID_STEP = 2

_FM_MIN_MHZ = 88.0
_FM_SPAN_MHZ = 20.0
_FM_MAJOR_TICKS = 11
_FM_SUB_DIVS = 2
_TUNER_DIAL_W = 74
_TUNER_FULL_H = 7
_TUNER_STAGE_STEP = 4
_TUNER_SIDE_B_GAP = 2
_NEEDLE_LEFT_THIRD = 0.33
_NEEDLE_RIGHT_THIRD = 0.67
_TUNER_MAJOR_TOL = 0.6
_TUNER_WAVE_BLOCKS = "▁▂▃▄▅▆▇"
_TUNER_PEAK_SIGMA = 5.5
_TUNER_SIDEBAND_SIGMA = 15.0
_TUNER_GLOW_VIOLET = 0.30
_TUNER_GLOW_CORAL = 0.68
_TUNER_GLOW_BOLD = 0.72

_SHELL_BANNER_INSET = 4
_SHELL_WING_W = 3
_SHELL_WIN_INSET = 2
_SHELL_WIN_Y_OFF = 5
_SHELL_TALL_REEL_H = 10
_SHELL_TRAP_ROWS = 6
_SHELL_TRAP_TOP_W = 34
_SHELL_HEAD_W = 16
_SHELL_MINI_VU_SEGS = 9
_SHELL_FLIP_FULL_THRESH = 0.85
_SHELL_FLIP_EDGE_THRESH = 0.22
_SHELL_FLIP_BODY_MIN_W = 14
_SHELL_FLIP_EDGE_MIN_W = 4
_SHELL_FLIP_BADGE_WIDE_W = 24
_SHELL_FLIP_SCREW_MIN_W = 20
_SHELL_FLIP_INSET_WIDE_W = 20
_SHELL_FLIP_TRAP_HOLE_MIN_W = 18
_SHELL_FLIP_FFT_MIN_W = 4
_SHELL_FLIP_TRAP_MIN_W = 6
_SHELL_FLIP_HEAD_MIN_W = 4
_SHELL_FLIP_DIVIDER_MIN_W = 9

_REEL_SPOKES = 6
_REEL_L_CX = 22.0
_REEL_R_CX = 118.0
_REEL_ROLLER_L_X = 43.0
_REEL_ROLLER_R_X = 97.0
_REEL_TALL_CY = 18.5
_REEL_TALL_CAVITY = 17.5
_REEL_TALL_HUB = 7.6
_REEL_SHORT_CY = 16.5
_REEL_SHORT_CAVITY = 15.0
_REEL_SHORT_HUB = 6.6
_REEL_BRAILLE_TALL_HUB = 8.6
_REEL_BRAILLE_SHORT_HUB = 7.4
_REEL_GROOVE_STEP = 1.65
_REEL_SPINDLE_R = 2.2
_REEL_RATE_CAP = 10.0
_REEL_HUB_SILVER = 0xE6ECFF
_REEL_BRAILLE_RIM_THICK = 1.8
_REEL_BRAILLE_HUB_THICK = 2.0
_REEL_BRAILLE_SPINDLE_R = 2.6
_REEL_BRAILLE_PACK_GAP = 0.6
_REEL_BRAILLE_PACK_EDGE = 1.3
_REEL_BRAILLE_GROOVE_PERIOD = 4.0
_REEL_BRAILLE_GROOVE_W = 0.65
_REEL_BRAILLE_GROOVE_START = 2.2
_REEL_BRAILLE_BAND_STEP = 2.0
_REEL_BRAILLE_SPOKE_HALF_ANG = 0.20
_REEL_BRAILLE_FULL_DOTS = 8
_REEL_BRAILLE_NEAR_DOTS = 7
_REEL_BRAILLE_HUB_FULL_DOTS = 7
_REEL_BRAILLE_HUB_MID_DOTS = 5
_BRAILLE_BASE = 0x2800
_BYTE_MASK = 0xFF
_RED_SHIFT = 16
_GREEN_SHIFT = 8
_REEL_QUAD_RIM_THICK = 1.95
_REEL_QUAD_HUB_THICK = 2.0
_REEL_QUAD_SLATE_THICK = 0.8
_REEL_QUAD_SPOKE_HALF_W = 0.70

_VU_MAX_SEGS = 21
_VU_WIDE_SCALE_SEGS = 20
_VU_MIN_DB = -24.0
_VU_DB_SPAN = 27.0
_VU_HOT_FRAC = 0.82
_VU_WARM_FRAC = 0.65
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
_HEADER_WIDE_W = 152
_HEADER_MODEL_WIDE_MAX = 16
_HEADER_MODEL_NARROW_MAX = 11
_HEADER_MIN_CMD_W = 10
_PROG_CAPTION_MIN_H = 4
_PROG_SUB_STEPS = 8
_PROG_BAR_BRACKETS = 2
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
_FFT_COLOR_STOPS: tuple[int, ...] = (pal.GREEN, pal.GOLD, pal.ORANGE, pal.CORAL, pal.NEON)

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
        tuner_tag="CARRIER SYNC",
        accent=pal.SLATE,
        active_key=1,
        rpm_base=0,
        spin_dir=0.0,
        fft_energy=0.28,
        banner_suffix="FFT-24 BRIDGE",
        direction_tag="┃┃ HOLD",
    ),
    "play": _ModeTheme(
        status_pill="PLAY",
        deck_badge="PLAYING",
        mode_tag="PLAY",
        tuner_tag="READ · CURATE",
        accent=pal.CYAN,
        active_key=0,
        rpm_base=1040,
        spin_dir=1.0,
        fft_energy=0.95,
        banner_suffix="FFT-24 BRIDGE",
        direction_tag="▸▸ PLAY",
    ),
    "rec": _ModeTheme(
        status_pill="REC",
        deck_badge="RECORDING",
        mode_tag="REC",
        tuner_tag="WRITE · CHECK",
        accent=pal.CORAL,
        active_key=2,
        rpm_base=1180,
        spin_dir=1.0,
        fft_energy=1.12,
        banner_suffix="REC FFT-24",
        direction_tag="● REC",
    ),
    "flip": _ModeTheme(
        status_pill="FLIP",
        deck_badge="SIDE FLIP",
        mode_tag="FLIP",
        tuner_tag="AUTO REVERSE",
        accent=pal.GOLD,
        active_key=4,
        rpm_base=480,
        spin_dir=0.35,
        fft_energy=0.65,
        banner_suffix="AUTO-REV 24",
        direction_tag="◈ FLIP",
    ),
    "rew": _ModeTheme(
        status_pill="REWIND",
        deck_badge="REWIND",
        mode_tag="REW",
        tuner_tag="REWIND",
        accent=pal.LILAC,
        active_key=3,
        rpm_base=1420,
        spin_dir=-1.0,
        fft_energy=0.88,
        banner_suffix="REW FFT-24",
        direction_tag="◂◂ REWIND",
    ),
    "stopping": _ModeTheme(
        status_pill="STOPPING",
        deck_badge="STOPPING",
        mode_tag="HOLD",
        tuner_tag="SAVING BATCH",
        accent=pal.ORANGE,
        active_key=1,
        rpm_base=220,
        spin_dir=0.15,
        fft_energy=0.42,
        banner_suffix="HOLDING",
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
        banner_suffix="FFT-24 LOCKED",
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
    vu_read: float
    vu_write: float
    vu_read_peak: float
    vu_write_peak: float
    fft_bars: tuple[float, ...]
    fft_peaks: tuple[float, ...]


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
    )


def _build_frame(state: CassetteState, layout: CassetteLayout) -> _RenderFrame:
    clean = _sanitize_state(state)
    theme = _MODE_THEMES[clean.mode]
    stages = _normalize_stages(clean.stages)
    elapsed = max(0.0, _finite(clean.now - clean.started_at))
    active_idx = max(0, min(_STAGE_COUNT - 1, clean.active_stage_idx))
    wind = clean.wind_frac
    side_accent = pal.CYAN if clean.side == "A" else pal.MAGENTA

    fft_bars, fft_peaks = _compute_fft(clean, theme, active_idx)
    max_peak = max(fft_peaks)
    peak_db = _FFT_MIN_DB + _FFT_DB_SPAN * max_peak

    low_avg = sum(fft_bars[:11]) / 11.0
    high_avg = sum(fft_bars[11:]) / 11.0
    low_pk = sum(fft_peaks[:11]) / 11.0
    high_pk = sum(fft_peaks[11:]) / 11.0

    read_gain = 1.08 if clean.side == "A" else 0.72
    write_gain = 1.12 if clean.side == "B" else 0.45
    vu_read = cv.clamp(low_avg * read_gain)
    vu_write = cv.clamp(high_avg * write_gain)
    vu_read_peak = cv.clamp(max(vu_read, low_pk * read_gain))
    vu_write_peak = cv.clamp(max(vu_write, high_pk * write_gain))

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
        vu_read=vu_read,
        vu_write=vu_write,
        vu_read_peak=vu_read_peak,
        vu_write_peak=vu_write_peak,
        fft_bars=fft_bars,
        fft_peaks=fft_peaks,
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


def _fft_band_level(band: int, t: float, stage_idx: int, energy: float) -> float:
    u = band / (_FFT_BANDS - 1)
    env = 0.20 + 0.56 * math.exp(-(((u - 0.34) / 0.28) ** 2)) + 0.32 * math.exp(-(((u - 0.72) / 0.22) ** 2))
    phase = stage_idx * 0.41
    mod1 = 0.5 + 0.5 * math.sin(t * (4.1 + band * 0.27) + band * 0.63 + phase)
    mod2 = 0.5 + 0.5 * math.cos(t * (2.5 + (_FFT_BANDS - 1 - band) * 0.19) - band * 0.47)
    return cv.clamp((env * 0.48 + mod1 * 0.34 + mod2 * 0.18) * energy, 0.04, 0.99)


def _compute_fft(
    state: CassetteState,
    theme: _ModeTheme,
    active_idx: int,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    rate_boost = cv.clamp(state.recent_rate / _FFT_RATE_NORM)
    energy = theme.fft_energy * (0.68 + 0.52 * rate_boost)
    now = state.now
    bars: list[float] = []
    peaks: list[float] = []
    for band in range(_FFT_BANDS):
        cur = _fft_band_level(band, now, active_idx, energy)
        peak = cur
        for step in range(1, _FFT_PEAK_SAMPLES):
            prior = _fft_band_level(band, now - step * _FFT_PEAK_STEP_S, active_idx, energy)
            peak = max(peak, prior - step * _FFT_PEAK_DECAY)
        bars.append(cur)
        peaks.append(cv.clamp(peak, cur, 0.99))
    return tuple(bars), tuple(peaks)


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


def _fmt_eta(done: int, total: int, rate: float) -> str:
    safe_rate = _finite(rate)
    if total <= 0 or done >= total or safe_rate <= 0.0:
        return "--:--"
    rem = (total - done) / safe_rate
    if not math.isfinite(rem):
        return "--:--"
    rem_s = max(0, round(rem))
    if rem_s >= _SECONDS_PER_HOUR:
        hours, rem_after = divmod(rem_s, _SECONDS_PER_HOUR)
        mins = rem_after // _SECONDS_PER_MINUTE
        return f"{hours}h{mins:02d}m"
    mins, secs = divmod(rem_s, _SECONDS_PER_MINUTE)
    return f"{mins:02d}:{secs:02d}"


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


def _draw_tuner(scr: cv.DeckCanvas, frame: _RenderFrame) -> None:
    tx, ty, tw, th = frame.layout.tuner
    freq = _FM_MIN_MHZ + frame.active_stage_idx * (_FM_SPAN_MHZ / (_STAGE_COUNT - 1))
    right_lbl = f"{freq:5.1f} FM // {frame.theme.tuner_tag}"
    scr.panel(tx, ty, tw, th, "TUNER", pal.CYAN, right=right_lbl, right_fg=pal.CYAN, bg=pal.PANEL)

    dial_x = tx + 3
    needle_f = _tuner_needle_col(dial_x, frame)
    needle_col = math.floor(needle_f)
    needle_ch = _subcell_needle_char(needle_f - needle_col)

    _draw_tuner_scale(scr, dial_x, ty + 1, needle_col)
    _draw_tuner_ruler(scr, frame, dial_x, ty + 2, needle_col)

    if th >= _TUNER_FULL_H:
        _draw_tuner_markers(scr, frame, dial_x, ty + 3)
        _draw_tuner_codes(scr, frame, dial_x, ty + 4)
        _draw_tuner_wave(scr, frame, dial_x, ty + 5, needle_col)
    else:
        _draw_tuner_codes(scr, frame, dial_x, ty + 3)
        _draw_tuner_wave(scr, frame, dial_x, ty + 4, needle_col)

    scr.put(needle_col, ty + 2, needle_ch, pal.CORAL, pal.PANEL, bold=True)


def _station_center_col(dial_x: int, stage_idx: int) -> int:
    base = dial_x + 2
    if stage_idx < _SIDE_A_COUNT:
        return base + stage_idx * _TUNER_STAGE_STEP + 1
    side_b_start = base + _SIDE_A_COUNT * _TUNER_STAGE_STEP + _TUNER_SIDE_B_GAP
    return side_b_start + (stage_idx - _SIDE_A_COUNT) * _TUNER_STAGE_STEP + 1


def _tuner_needle_col(dial_x: int, frame: _RenderFrame) -> float:
    state = frame.state
    if state.mode == "flip" and 0.0 < state.flip_progress < 1.0:
        x0 = float(_station_center_col(dial_x, _SIDE_A_COUNT - 1)) + 0.5
        x1 = float(_station_center_col(dial_x, _SIDE_A_COUNT)) + 0.5
        return x0 + (x1 - x0) * cv.smooth(state.flip_progress)
    return float(_station_center_col(dial_x, frame.active_stage_idx)) + 0.5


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


def _draw_tuner_ruler(
    scr: cv.DeckCanvas,
    frame: _RenderFrame,
    dial_x: int,
    row: int,
    needle_col: int,
) -> None:
    quads = frame.state.reel_style == "blocks"
    buf = cv.DotBuffer(_TUNER_DIAL_W, 1, quadrants=quads)
    max_y = buf.px_h - 1
    major_step = (buf.px_w - 1) / (_FM_MAJOR_TICKS - 1)
    needle_px = (needle_col - dial_x) * buf.sub_x

    for px in range(buf.px_w):
        near = abs(px - needle_px) <= _TUNER_STAGE_STEP * _FM_SUB_DIVS
        tint = pal.CYAN if near else pal.SLATE
        if px % _FM_SUB_DIVS == 0:
            buf.set_px(px, max_y, tint)
        dist_major = abs(px - round(px / major_step) * major_step)
        dist_half = abs(px - (round(px / major_step - 0.5) + 0.5) * major_step)
        if dist_major < _TUNER_MAJOR_TOL:
            for py in range(buf.px_h):
                buf.set_px(px, py, pal.CYAN2 if near else pal.BLUE)
        elif dist_half < _TUNER_MAJOR_TOL:
            buf.set_px(px, max_y, pal.BLUE if near else pal.DIM)
            buf.set_px(px, max(0, max_y - 1), pal.BLUE if near else pal.DIM)

    buf.blit(scr, dial_x, row, bg=pal.PANEL)


def _draw_tuner_markers(scr: cv.DeckCanvas, frame: _RenderFrame, dial_x: int, row: int) -> None:
    for st in frame.stages:
        cx = _station_center_col(dial_x, st.index)
        if st.index == frame.active_stage_idx:
            scr.put(cx, row, "▲", pal.CORAL, pal.PANEL, bold=True)
        elif st.status == "done":
            scr.put(cx, row, "▴", pal.CYAN, pal.PANEL)
        elif st.status == "failed":
            scr.put(cx, row, "▴", pal.CORAL, pal.PANEL)
        else:
            scr.put(cx, row, "·", pal.GUTTER, pal.PANEL)


def _draw_tuner_codes(scr: cv.DeckCanvas, frame: _RenderFrame, dial_x: int, row: int) -> None:
    divider_x = dial_x + 2 + _SIDE_A_COUNT * _TUNER_STAGE_STEP
    scr.put(divider_x, row, "┊", pal.GOLD, pal.PANEL)
    for st in frame.stages:
        cx = _station_center_col(dial_x, st.index) - 1
        is_now = st.index == frame.active_stage_idx
        fg = _tuner_code_color(st.status, is_now=is_now, side_accent=frame.side_accent)
        scr.put(cx, row, st.code, fg, pal.PANEL, bold=is_now)


def _tuner_code_color(
    status: Literal["pending", "active", "done", "failed"],
    *,
    is_now: bool,
    side_accent: int,
) -> int:
    if is_now:
        return side_accent
    if status == "failed":
        return pal.CORAL
    if status == "done":
        return pal.BODY
    return pal.SLATE


def _draw_tuner_wave(
    scr: cv.DeckCanvas,
    frame: _RenderFrame,
    dial_x: int,
    row: int,
    needle_col: int,
) -> None:
    state = frame.state
    now = state.now
    rate_norm = cv.clamp(state.recent_rate / _FFT_RATE_NORM)
    speed = 1.0 + 0.8 * rate_norm
    activity = 0.68 + 0.32 * rate_norm
    mode_gain = cv.clamp(0.48 + 0.56 * frame.theme.fft_energy, 0.55, 1.05)
    stage_phase = frame.active_stage_idx * 0.7
    steps = len(_TUNER_WAVE_BLOCKS)

    for offset in range(_TUNER_DIAL_W):
        col = dial_x + offset
        dx = abs(col - needle_col)
        peak = math.exp(-((dx / _TUNER_PEAK_SIGMA) ** 2))
        sideband = math.exp(-((dx / _TUNER_SIDEBAND_SIGMA) ** 2)) * (
            0.5 + 0.5 * math.cos(dx * 0.65 - now * 4.2)
        )
        h1 = 0.5 + 0.5 * math.sin(now * 5.6 * speed + offset * 0.48)
        h2 = 0.5 + 0.5 * math.cos(now * 3.3 * speed - offset * 0.83 + stage_phase)
        h3 = 0.5 + 0.5 * math.sin(now * 8.7 * speed + offset * 0.23)
        ripple = 0.50 * h1 + 0.32 * h2 + 0.18 * h3

        floor_wave = (0.04 + 0.44 * (ripple**1.25)) * (0.68 + 0.32 * mode_gain)
        carrier_peak = (0.66 * peak + 0.24 * sideband) * (0.68 + 0.32 * h1) * (0.74 + 0.26 * activity)
        amp = cv.clamp(floor_wave + carrier_peak, 0.04, 0.99)
        glyph = _TUNER_WAVE_BLOCKS[min(steps - 1, int(amp * steps))]
        fg = _tuner_wave_color(amp, peak)
        scr.put(col, row, glyph, fg, pal.PANEL, bold=peak >= _TUNER_GLOW_BOLD)


def _tuner_wave_color(amp: float, peak: float) -> int:
    base = pal.mix(pal.BLUE, pal.CYAN2 if amp > _TUNER_GLOW_CORAL else pal.CYAN, cv.clamp(0.25 + 0.75 * amp))
    if peak >= _TUNER_GLOW_CORAL:
        glow = (peak - _TUNER_GLOW_CORAL) / (1.0 - _TUNER_GLOW_CORAL)
        return pal.mix(pal.MAGENTA, pal.CORAL, glow)
    if peak >= _TUNER_GLOW_VIOLET:
        glow = (peak - _TUNER_GLOW_VIOLET) / (_TUNER_GLOW_CORAL - _TUNER_GLOW_VIOLET)
        return pal.mix(base, pal.LILAC, glow)
    return base


# ---------------------------------------------------------------------------
# 5. DECK — Hero Centerpiece Cassette Shell
# ---------------------------------------------------------------------------


def _draw_deck(scr: cv.DeckCanvas, frame: _RenderFrame) -> None:
    dx, dy, dw, dh = frame.layout.deck
    sx, sy = frame.layout.shell[:2]
    state = frame.state

    title_bg = pal.LILAC if state.side == "B" else pal.BLUE
    right_lbl = f"SIDE {state.side} · {frame.theme.deck_badge}"
    border = pal.CYAN if state.mode in ("play", "rec") else pal.LINE
    scr.panel(dx, dy, dw, dh, "DECK", title_bg, right=right_lbl, right_fg=frame.theme.accent, border=border)

    is_flipping = state.mode == "flip" and 0.0 < state.flip_progress < 1.0
    if is_flipping:
        squash = abs(math.cos(math.pi * state.flip_progress))
        if squash >= _SHELL_FLIP_FULL_THRESH:
            _draw_cassette_shell(scr, frame, (sx, sy))
        elif squash >= _SHELL_FLIP_EDGE_THRESH:
            _draw_squashed_cassette_shell(scr, frame, (sx, sy), squash)
        else:
            _draw_cassette_spine_edge(scr, frame, (sx, sy), squash)
    else:
        _draw_cassette_shell(scr, frame, (sx, sy))


def _draw_cassette_shell(target: cv.DeckCanvas, frame: _RenderFrame, origin: tuple[int, int]) -> None:
    ox, oy = origin
    sw, sh = frame.layout.shell[2], frame.layout.shell[3]

    target.fill(ox, oy, sw, sh, " ", pal.ICE, pal.SHELL)
    target.hline(ox + 1, oy, sw - 2, "▔", pal.SHELL_HI, pal.SHELL)
    target.vline(ox, oy, sh, "▏", pal.RIM, pal.SHELL)
    target.vline(ox + sw - 1, oy, sh, "▕", pal.RIM, pal.SHELL)

    target.put(ox + 2, oy + 1, "⊕", pal.HUB_DIM, pal.SHELL)
    target.put(ox + sw - 3, oy + 1, "⊕", pal.HUB_DIM, pal.SHELL)
    target.put(ox + 2, oy + sh - 2, "⊕", pal.HUB_DIM, pal.SHELL)
    target.put(ox + sw - 3, oy + sh - 2, "⊕", pal.HUB_DIM, pal.SHELL)

    _draw_shell_header(target, frame, origin)
    _draw_shell_reels_and_ribbon(target, frame, origin)
    _draw_shell_fft(target, frame, origin)
    _draw_shell_lower_deck(target, frame, origin)
    _draw_shell_trapezoid(target, frame, origin)


def _draw_shell_header(target: cv.DeckCanvas, frame: _RenderFrame, origin: tuple[int, int]) -> None:
    ox, oy = origin
    sw = frame.layout.shell[2]
    state = frame.state

    bx = ox + _SHELL_BANNER_INSET
    bw = sw - 2 * _SHELL_BANNER_INSET
    center_w = bw - 2 * _SHELL_WING_W

    target.put(bx, oy + 1, "░▒▓", pal.GOLD, pal.SHELL)
    banner_txt = f"◈ CHAOS ▸ TO ▸ MODEL · {frame.theme.banner_suffix} ◈"
    pad_left = max(0, (center_w - cv.cell_w(banner_txt)) // 2)
    padded = (" " * pad_left + banner_txt).ljust(center_w)
    for idx in range(center_w):
        grad_bg = pal.ramp(_SPECTRUM_STOPS, idx / max(1, center_w - 1))
        ch = padded[idx] if idx < len(padded) else " "
        target.put(bx + _SHELL_WING_W + idx, oy + 1, ch, pal.DEEP, grad_bg, bold=True)
    target.put(bx + _SHELL_WING_W + center_w, oy + 1, "▓▒░", pal.CYAN, pal.SHELL)

    target.fill(bx, oy + 2, bw, 2, " ", pal.ICE, pal.DEEP)
    side_bg = pal.BLUE if state.side == "A" else pal.MAGENTA
    x = target.pill(bx, oy + 2, f"SIDE {state.side}", side_bg, pal.DEEP, bold=True)
    x = target.put(x + 1, oy + 2, "22-BAND FFT", pal.BODY, pal.DEEP)
    target.put(x + 3, oy + 2, f"PK {frame.peak_db:+5.1f}dB", pal.ICE, pal.DEEP, bold=True)

    c17_x = bx + bw - 6
    target.pill(c17_x, oy + 2, "C-17", pal.GOLD, pal.DEEP, bold=True)
    tracks_lbl = "13T · READ" if state.side == "A" else "4T · WRITE"
    target.rput(c17_x - 2, oy + 2, tracks_lbl, frame.side_accent, pal.DEEP, bold=True)

    dir_tag = frame.theme.direction_tag
    dir_x = target.rput(bx + bw - 1, oy + 3, dir_tag, frame.theme.accent, pal.DEEP, bold=True)
    subtitle = _shell_subtitle(state)
    target.put(bx + 1, oy + 3, cv.fit(subtitle, max(8, dir_x - bx - 3)), pal.CYAN, pal.DEEP)

    for idx in range(bw):
        bar_col = pal.ramp(_SPECTRUM_STOPS, idx / max(1, bw - 1))
        target.put(bx + idx, oy + 4, "▀", bar_col, pal.SHELL)


def _shell_subtitle(state: CassetteState) -> str:
    if state.active_doc:
        return (
            f"{state.active_stage_name} · {state.active_doc}" if state.active_stage_name else state.active_doc
        )
    if state.mode == "standby":
        return "inbox · waiting"
    return f"{state.active_stage_name} · {state.workspace_label or 'workspace'}"


def _draw_shell_reels_and_ribbon(target: cv.DeckCanvas, frame: _RenderFrame, origin: tuple[int, int]) -> None:
    ox, oy = origin
    sw = frame.layout.shell[2]
    reel_h = frame.layout.reel_l[3]
    win_x = ox + _SHELL_WIN_INSET
    win_y = oy + _SHELL_WIN_Y_OFF
    win_w = sw - 2 * _SHELL_WIN_INSET

    target.fill(win_x, win_y, win_w, reel_h, " ", pal.ICE, pal.CAS_VOID)

    quads = frame.state.reel_style == "blocks"
    buf = cv.DotBuffer(win_w, reel_h, quadrants=quads)
    tall = reel_h >= _SHELL_TALL_REEL_H
    cy_vis = _REEL_TALL_CY if tall else _REEL_SHORT_CY
    cy = cy_vis / buf.y_aspect
    r_cavity = _REEL_TALL_CAVITY if tall else _REEL_SHORT_CAVITY
    r_hub = (
        (_REEL_TALL_HUB if tall else _REEL_SHORT_HUB)
        if quads
        else (_REEL_BRAILLE_TALL_HUB if tall else _REEL_BRAILLE_SHORT_HUB)
    )

    r_min = r_hub + 1.4
    r_max = r_cavity - 1.3
    span_sq = r_max * r_max - r_min * r_min
    r_left = math.sqrt(r_min * r_min + (1.0 - frame.wind_frac) * span_sq)
    r_right = math.sqrt(r_min * r_min + frame.wind_frac * span_sq)

    ang_l, ang_r, spoke_col = _reel_angles_and_color(frame, r_left, r_right, r_max)
    left_spec = _ReelSpec(_REEL_L_CX, cy, r_cavity, r_hub, r_left, ang_l, spoke_col)
    right_spec = _ReelSpec(_REEL_R_CX, cy, r_cavity, r_hub, r_right, ang_r, spoke_col)

    _render_reels_into_window(target, (win_x, win_y, win_w, reel_h), (left_spec, right_spec), quads=quads)

    _draw_tape_chevrons(target, frame, (win_x, win_y + reel_h - 1, win_w))


def _reel_angles_and_color(
    frame: _RenderFrame,
    r_left: float,
    r_right: float,
    r_max: float,
) -> tuple[float, float, int]:
    state = frame.state
    base_vel = frame.theme.spin_dir * (1.8 + 0.55 * min(_REEL_RATE_CAP, state.recent_rate))
    ang_l = state.now * base_vel * (r_max / max(1.0, r_left))
    ang_r = state.now * base_vel * (r_max / max(1.0, r_right)) + 0.45
    if state.mode == "flip":
        pulse = 0.5 + 0.5 * math.sin(state.now * 16.0)
        return ang_l, ang_r, pal.mix(pal.ORANGE, pal.GOLD, pulse)
    return ang_l, ang_r, pal.WHITE


def _render_reels_into_window(
    target: cv.DeckCanvas,
    win_rect: Rect,
    specs: tuple[_ReelSpec, _ReelSpec],
    *,
    quads: bool,
    roller_xs: tuple[float, float] = (_REEL_ROLLER_L_X, _REEL_ROLLER_R_X),
) -> None:
    win_x, win_y, win_w, reel_h = win_rect
    left_spec, right_spec = specs
    if quads:
        buf = cv.DotBuffer(win_w, reel_h, quadrants=True)
        _draw_one_reel(buf, left_spec)
        _draw_one_reel(buf, right_spec)
        _draw_tape_ribbon(buf, left_spec, right_spec, roller_l_x=roller_xs[0], roller_r_x=roller_xs[1])
        buf.blit(target, win_x, win_y, bg=pal.CAS_VOID)
        return

    tape_buf = cv.DotBuffer(win_w, reel_h, quadrants=False)
    _draw_braille_tape_layer(tape_buf, left_spec)
    _draw_braille_tape_layer(tape_buf, right_spec)
    _draw_tape_ribbon(tape_buf, left_spec, right_spec, roller_l_x=roller_xs[0], roller_r_x=roller_xs[1])
    _blit_braille_tape_layer(target, tape_buf, (win_x, win_y))

    hub_buf = cv.DotBuffer(win_w, reel_h, quadrants=False)
    _draw_braille_hub_layer(hub_buf, left_spec)
    _draw_braille_hub_layer(hub_buf, right_spec)
    _blit_braille_hub_layer(target, hub_buf, (win_x, win_y))


def _draw_one_reel(buf: cv.DotBuffer, spec: _ReelSpec) -> None:
    if spec.squash_x < 1.0:
        _draw_squashed_quad_reel(buf, spec)
        return

    center = (spec.cx, spec.cy)
    rim_thick = _REEL_QUAD_RIM_THICK
    hub_thick = _REEL_QUAD_HUB_THICK
    buf.ring(center, (spec.r_cavity - rim_thick, spec.r_cavity), pal.BORDER)

    radius = spec.r_hub + 0.6
    band_idx = 0
    while radius < spec.r_pack:
        next_r = min(spec.r_pack, radius + _REEL_GROOVE_STEP)
        tape_col = pal.TAPE_HI if band_idx % 2 == 0 else pal.TAPE
        buf.ring(center, (radius, next_r), tape_col)
        radius = next_r
        band_idx += 1
    buf.ring(center, (max(spec.r_hub, spec.r_pack - rim_thick * 0.8), spec.r_pack), pal.GOLD)

    buf.ring(center, (spec.r_hub - hub_thick, spec.r_hub), pal.ICE)
    buf.ring(center, (spec.r_hub - hub_thick - _REEL_QUAD_SLATE_THICK, spec.r_hub - hub_thick), pal.SLATE)

    r_in = _REEL_SPINDLE_R + 0.3
    r_out = spec.r_hub - 1.2
    for idx in range(_REEL_SPOKES):
        theta = spec.angle + idx * (math.tau / _REEL_SPOKES)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta) / buf.y_aspect
        p0 = (spec.cx + r_in * cos_t, spec.cy + r_in * sin_t)
        p1 = (spec.cx + r_out * cos_t, spec.cy + r_out * sin_t)
        buf.line(p0, p1, spec.spoke_color)

    buf.disc(center, _REEL_SPINDLE_R, None)


def _is_on_spoke(dx: float, dy: float, dist: float, angle: float, half_w: float) -> bool:
    sector = math.tau / _REEL_SPOKES
    rel = (math.atan2(dy, dx) - angle) % sector
    ang_dist = min(rel, sector - rel)
    return dist * math.sin(ang_dist) <= half_w


def _is_on_braille_spoke(dx: float, dy: float, angle: float) -> bool:
    sector = math.tau / _REEL_SPOKES
    rel = (math.atan2(dy, dx) - angle) % sector
    ang_dist = min(rel, sector - rel)
    return ang_dist <= _REEL_BRAILLE_SPOKE_HALF_ANG


def _braille_tape_pixel(spec: _ReelSpec, dist: float) -> int | None:
    if dist > spec.r_cavity:
        return None
    if dist >= spec.r_cavity - _REEL_BRAILLE_RIM_THICK:
        return pal.BORDER
    pack_start = spec.r_hub + _REEL_BRAILLE_PACK_GAP
    if dist < pack_start or dist > spec.r_pack:
        return None
    if dist >= spec.r_pack - _REEL_BRAILLE_PACK_EDGE:
        return pal.GOLD
    wind_r = dist - pack_start
    if (
        wind_r >= _REEL_BRAILLE_GROOVE_START
        and (wind_r % _REEL_BRAILLE_GROOVE_PERIOD) < _REEL_BRAILLE_GROOVE_W
    ):
        return None
    bright_tape = pal.mix(pal.TAPE_HI, pal.GOLD, 0.45)
    warm_tape = pal.mix(pal.TAPE, pal.TAPE_HI, 0.40)
    return bright_tape if int(wind_r // _REEL_BRAILLE_BAND_STEP) % 2 == 0 else warm_tape


def _draw_braille_tape_layer(buf: cv.DotBuffer, spec: _ReelSpec) -> None:
    squash_x = max(0.05, spec.squash_x)
    rx = spec.r_cavity * squash_x
    ry = spec.r_cavity / buf.y_aspect
    x0 = max(0, math.floor(spec.cx - rx))
    x1 = min(buf.px_w - 1, math.ceil(spec.cx + rx))
    y0 = max(0, math.floor(spec.cy - ry))
    y1 = min(buf.px_h - 1, math.ceil(spec.cy + ry))

    for py in range(y0, y1 + 1):
        dy = (py + 0.5 - spec.cy) * buf.y_aspect
        for px in range(x0, x1 + 1):
            dx = (px + 0.5 - spec.cx) / squash_x
            dist = math.hypot(dx, dy)
            col = _braille_tape_pixel(spec, dist)
            if col is not None:
                buf.set_px(px, py, col)


def _draw_braille_hub_layer(buf: cv.DotBuffer, spec: _ReelSpec) -> None:
    squash_x = max(0.05, spec.squash_x)
    rx = spec.r_hub * squash_x
    ry = spec.r_hub / buf.y_aspect
    x0 = max(0, math.floor(spec.cx - rx))
    x1 = min(buf.px_w - 1, math.ceil(spec.cx + rx))
    y0 = max(0, math.floor(spec.cy - ry))
    y1 = min(buf.px_h - 1, math.ceil(spec.cy + ry))
    hub_inner = spec.r_hub - _REEL_BRAILLE_HUB_THICK

    for py in range(y0, y1 + 1):
        dy = (py + 0.5 - spec.cy) * buf.y_aspect
        for px in range(x0, x1 + 1):
            dx = (px + 0.5 - spec.cx) / squash_x
            dist = math.hypot(dx, dy)
            if dist <= _REEL_BRAILLE_SPINDLE_R or dist > spec.r_hub:
                continue
            if dist >= hub_inner:
                buf.set_px(px, py, _REEL_HUB_SILVER)
            elif _is_on_braille_spoke(dx, dy, spec.angle):
                buf.set_px(px, py, spec.spoke_color)


def _blit_braille_tape_layer(
    target: cv.DeckCanvas,
    buf: cv.DotBuffer,
    origin: tuple[int, int],
) -> None:
    win_x, win_y = origin
    for cy in range(buf.height):
        dst_y = win_y + cy
        if dst_y < 0 or dst_y >= target.height:
            continue
        for cx in range(buf.width):
            dst_x = win_x + cx
            if dst_x < 0 or dst_x >= target.width:
                continue
            mask, fg = _sample_braille_cell(buf, cx, cy)
            if mask == 0:
                continue
            dots = mask.bit_count()
            cell_bg = pal.CAS_VOID
            if fg != pal.BORDER:
                if dots >= _REEL_BRAILLE_FULL_DOTS:
                    cell_bg = pal.mix(pal.CAS_VOID, fg, 0.28)
                elif dots >= _REEL_BRAILLE_NEAR_DOTS:
                    cell_bg = pal.mix(pal.CAS_VOID, fg, 0.14)
            target.put(dst_x, dst_y, chr(_BRAILLE_BASE | mask), fg, cell_bg)


def _blit_braille_hub_layer(
    target: cv.DeckCanvas,
    buf: cv.DotBuffer,
    origin: tuple[int, int],
) -> None:
    win_x, win_y = origin
    for cy in range(buf.height):
        dst_y = win_y + cy
        if dst_y < 0 or dst_y >= target.height:
            continue
        for cx in range(buf.width):
            dst_x = win_x + cx
            if dst_x < 0 or dst_x >= target.width:
                continue
            mask, fg = _sample_braille_cell(buf, cx, cy)
            if mask == 0:
                continue
            dots = mask.bit_count()
            cell_bg = pal.CAS_VOID
            if dots >= _REEL_BRAILLE_HUB_FULL_DOTS:
                cell_bg = pal.mix(pal.CAS_VOID, fg, 0.34)
            elif dots >= _REEL_BRAILLE_HUB_MID_DOTS:
                cell_bg = pal.mix(pal.CAS_VOID, fg, 0.18)
            target.put(dst_x, dst_y, chr(_BRAILLE_BASE | mask), fg, cell_bg, bold=True)


def _sample_braille_cell(buf: cv.DotBuffer, cx: int, cy: int) -> tuple[int, int]:
    bits = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))
    mask = 0
    red = green = blue = count = 0
    row_start = cy * buf.sub_y
    col_start = cx * buf.sub_x
    for sy in range(buf.sub_y):
        for sx in range(buf.sub_x):
            col = buf.get_px(col_start + sx, row_start + sy)
            if col is not None:
                mask |= bits[sy][sx]
                red += col >> _RED_SHIFT
                green += (col >> _GREEN_SHIFT) & _BYTE_MASK
                blue += col & _BYTE_MASK
                count += 1
    if count == 0:
        return 0, pal.ICE
    return mask, (round(red / count) << _RED_SHIFT) | (round(green / count) << _GREEN_SHIFT) | round(
        blue / count
    )


def _quad_reel_pixel(spec: _ReelSpec, dx: float, dy: float, dist: float) -> int | None:
    color: int | None = None
    hub_inner = spec.r_hub - _REEL_QUAD_HUB_THICK
    pack_start = spec.r_hub + _REEL_BRAILLE_PACK_GAP
    if dist <= _REEL_SPINDLE_R or dist > spec.r_cavity:
        color = None
    elif dist >= spec.r_cavity - _REEL_QUAD_RIM_THICK:
        color = pal.BORDER
    elif dist < hub_inner:
        if _is_on_spoke(dx, dy, dist, spec.angle, _REEL_QUAD_SPOKE_HALF_W):
            color = spec.spoke_color
        elif dist >= hub_inner - _REEL_QUAD_SLATE_THICK:
            color = pal.SLATE
    elif dist <= spec.r_hub:
        color = pal.ICE
    elif pack_start <= dist <= spec.r_pack:
        if dist >= spec.r_pack - _REEL_QUAD_RIM_THICK * 0.8:
            color = pal.GOLD
        else:
            band_idx = int((dist - pack_start) // _REEL_GROOVE_STEP)
            color = pal.TAPE_HI if band_idx % 2 == 0 else pal.TAPE
    return color


def _draw_squashed_quad_reel(buf: cv.DotBuffer, spec: _ReelSpec) -> None:
    squash_x = max(0.05, spec.squash_x)
    rx = spec.r_cavity * squash_x
    ry = spec.r_cavity / buf.y_aspect
    x0 = max(0, math.floor(spec.cx - rx))
    x1 = min(buf.px_w - 1, math.ceil(spec.cx + rx))
    y0 = max(0, math.floor(spec.cy - ry))
    y1 = min(buf.px_h - 1, math.ceil(spec.cy + ry))

    for py in range(y0, y1 + 1):
        dy = (py + 0.5 - spec.cy) * buf.y_aspect
        for px in range(x0, x1 + 1):
            dx = (px + 0.5 - spec.cx) / squash_x
            dist = math.hypot(dx, dy)
            if dist > spec.r_cavity:
                continue
            buf.set_px(px, py, _quad_reel_pixel(spec, dx, dy, dist))


def _draw_tape_ribbon(
    buf: cv.DotBuffer,
    left: _ReelSpec,
    right: _ReelSpec,
    *,
    roller_l_x: float = _REEL_ROLLER_L_X,
    roller_r_x: float = _REEL_ROLLER_R_X,
) -> None:
    roller_y = float(buf.px_h - 2)
    l_tan = (left.cx + left.r_pack * 0.28 * left.squash_x, left.cy + (left.r_pack * 0.94) / buf.y_aspect)
    r_tan = (right.cx - right.r_pack * 0.28 * right.squash_x, right.cy + (right.r_pack * 0.94) / buf.y_aspect)
    l_rol = (roller_l_x, roller_y)
    r_rol = (roller_r_x, roller_y)

    for dy, col in ((0.0, pal.TAPE_HI), (1.0, pal.TAPE)):
        buf.line((l_tan[0], l_tan[1] + dy), (l_rol[0], l_rol[1] + dy), col)
        buf.line((l_rol[0], l_rol[1] + dy), (r_rol[0], r_rol[1] + dy), col)
        buf.line((r_rol[0], r_rol[1] + dy), (r_tan[0], r_tan[1] + dy), col)

    roller_r = max(0.8, 1.3 * left.squash_x)
    buf.disc(l_rol, roller_r, pal.ICE)
    buf.disc(r_rol, roller_r, pal.ICE)


def _draw_tape_chevrons(target: cv.DeckCanvas, frame: _RenderFrame, band_rect: tuple[int, int, int]) -> None:
    win_x, row, win_w = band_rect
    mid = win_x + win_w // 2
    mode = frame.state.mode
    phase = int(frame.state.now * 6.0) % 5
    if mode in ("play", "rec"):
        target.put(mid - 3 + phase, row, "▸▸", frame.theme.accent, pal.CAS_VOID, bold=True)
    elif mode == "rew":
        target.put(mid + 1 - phase, row, "◂◂", pal.LILAC, pal.CAS_VOID, bold=True)
    elif mode == "flip":
        target.put(mid - 1, row, "◈◈", pal.GOLD, pal.CAS_VOID, bold=True)


def _draw_shell_fft(target: cv.DeckCanvas, frame: _RenderFrame, origin: tuple[int, int]) -> None:
    ox, oy = origin
    fft_x = ox + (frame.layout.fft_win[0] - frame.layout.shell[0])
    fft_y = oy + (frame.layout.fft_win[1] - frame.layout.shell[1])
    fft_w = frame.layout.fft_win[2]
    fft_h = max(4, frame.layout.fft_win[3] - 1)

    target.box(fft_x, fft_y, fft_w, fft_h, pal.BORDER, pal.CAS_VOID, style="round")
    _put_centered(
        target, (fft_x + 1, fft_y, fft_w - 2), " 22-BAND LIVE FFT ", (pal.CYAN, pal.CAS_VOID, False)
    )
    _put_centered(
        target,
        (fft_x + 1, fft_y + fft_h - 1, fft_w - 2),
        " 60  250  1k  4k 16k ",
        (pal.DIM, pal.CAS_VOID, False),
    )

    bar_h = fft_h - 2
    bar_x0 = fft_x + 1
    bar_y0 = fft_y + 1
    for dy in range(bar_h):
        if dy % _FFT_GRID_STEP == 1:
            target.hline(bar_x0, bar_y0 + dy, _FFT_BANDS, "─", pal.RIM, pal.CAS_VOID)

    for band in range(_FFT_BANDS):
        _draw_fft_column(
            target,
            (bar_x0 + band, bar_y0, bar_h),
            level=frame.fft_bars[band],
            peak=frame.fft_peaks[band],
        )


def _draw_fft_column(
    target: cv.DeckCanvas,
    col_rect: tuple[int, int, int],
    *,
    level: float,
    peak: float,
) -> None:
    col, top_y, bar_h = col_rect
    filled = level * bar_h
    for step in range(bar_h):
        ry = top_y + bar_h - 1 - step
        rem = filled - step
        if rem <= _FFT_MIN_REM:
            continue
        glyph = cv.VU_BLOCKS[min(_FFT_BLOCK_STEPS - 1, int(cv.clamp(rem) * _FFT_BLOCK_STEPS))]
        fg = pal.ramp(_FFT_COLOR_STOPS, step / max(1, bar_h - 1))
        target.put(col, ry, glyph, fg, pal.CAS_VOID)

    peak_step = min(bar_h - 1, int(peak * bar_h))
    peak_y = top_y + bar_h - 1 - peak_step
    if peak_step >= int(filled):
        target.put(col, peak_y, "▔", pal.GOLD if peak < _VU_HOT_FRAC else pal.WHITE, pal.CAS_VOID, bold=True)


def _draw_shell_lower_deck(target: cv.DeckCanvas, frame: _RenderFrame, origin: tuple[int, int]) -> None:
    ox, oy = origin
    sw = frame.layout.shell[2]
    reel_h = frame.layout.reel_l[3]
    row_vu = oy + _SHELL_WIN_Y_OFF + reel_h
    row_tel = row_vu + 1

    target.put(ox + 3, row_vu, "L", pal.CYAN, pal.SHELL, bold=True)
    _draw_mini_vu(target, ox + 5, row_vu, frame.vu_read, bg=pal.SHELL)

    rail_x = ox + 16
    target.put(rail_x, row_vu, "01", pal.DIM, pal.SHELL)
    dot_x = rail_x + 3
    for st in frame.stages:
        if st.index == _SIDE_A_COUNT:
            target.put(dot_x, row_vu, "┊", pal.GOLD, pal.SHELL)
            dot_x += 2
        ch, fg = _micro_stage_dot(st, frame.active_stage_idx, frame.theme.accent)
        target.put(dot_x, row_vu, ch, fg, pal.SHELL, bold=st.index == frame.active_stage_idx)
        dot_x += 2
    target.put(dot_x, row_vu, "17", pal.DIM, pal.SHELL)

    r_vu_x = ox + sw - 3 - _SHELL_MINI_VU_SEGS - 2
    _draw_mini_vu(target, r_vu_x, row_vu, frame.vu_write, bg=pal.SHELL)
    target.put(ox + sw - 4, row_vu, "R", pal.CYAN, pal.SHELL, bold=True)

    rpm = _compute_rpm(frame)
    target.put(ox + 4, row_tel, f"RPM {rpm:04d}", pal.LILAC, pal.SHELL)
    _put_centered(
        target,
        (ox + 16, row_tel, sw - 32),
        "SIGNAL DECK · 22-BAND LIVE FFT",
        (pal.DIM, pal.SHELL, False),
    )
    target.rput(ox + sw - 4, row_tel, "CrO2 II", pal.BODY, pal.SHELL)


def _draw_mini_vu(target: cv.DeckCanvas, col: int, row: int, level: float, *, bg: int) -> None:
    lit = round(cv.clamp(level) * _SHELL_MINI_VU_SEGS)
    for idx in range(_SHELL_MINI_VU_SEGS):
        fg = pal.ramp(pal.VU_RAMP, idx / (_SHELL_MINI_VU_SEGS - 1)) if idx < lit else pal.GUTTER
        target.put(col + idx, row, "▮", fg, bg)


def _micro_stage_dot(st: CassetteStage, active_idx: int, accent: int) -> tuple[str, int]:
    if st.index == active_idx:
        return "◆", accent
    if st.status == "done":
        return "●", pal.GREEN
    if st.status == "failed":
        return "✗", pal.CORAL
    return "·", pal.SLATE


def _compute_rpm(frame: _RenderFrame) -> int:
    base = frame.theme.rpm_base
    if base <= 0:
        return 0
    jitter = round(min(280.0, frame.state.recent_rate * 22.0) + 12.0 * math.sin(frame.state.now * 3.1))
    return max(0, base + jitter)


def _draw_shell_trapezoid(target: cv.DeckCanvas, frame: _RenderFrame, origin: tuple[int, int]) -> None:
    ox, oy = origin
    sw = frame.layout.shell[2]
    reel_h = frame.layout.reel_l[3]
    trap_y = oy + _SHELL_WIN_Y_OFF + reel_h + 2
    center_x = ox + sw // 2

    for dy in range(_SHELL_TRAP_ROWS):
        row = trap_y + dy
        row_w = _SHELL_TRAP_TOP_W + dy * 2
        left_x = center_x - row_w // 2
        target.put(left_x - 1, row, "◢", pal.TRAP, pal.SHELL)
        target.fill(left_x, row, row_w, 1, " ", pal.ICE, pal.TRAP)
        target.put(left_x + row_w, row, "◣", pal.TRAP, pal.SHELL)

    target.put(center_x, trap_y, "⊕", pal.HUB_DIM, pal.TRAP)

    head_x = center_x - _SHELL_HEAD_W // 2
    target.fill(head_x, trap_y + 1, _SHELL_HEAD_W, 4, " ", pal.ICE, pal.CAS_VOID)
    target.hline(head_x + 1, trap_y + 1, _SHELL_HEAD_W - 2, "━", pal.TAPE_HI, pal.CAS_VOID)

    target.put(head_x - 7, trap_y + 2, "●", pal.CAS_VOID, pal.TRAP)
    target.put(head_x - 4, trap_y + 3, "▬", pal.CAS_VOID, pal.TRAP)
    target.put(head_x + _SHELL_HEAD_W + 6, trap_y + 2, "●", pal.CAS_VOID, pal.TRAP)
    target.put(head_x + _SHELL_HEAD_W + 3, trap_y + 3, "▬", pal.CAS_VOID, pal.TRAP)

    target.put(ox + 4, trap_y + 1, "WIND", pal.DIM, pal.SHELL)
    target.put(ox + 4, trap_y + 2, f"{round(frame.wind_frac * 100):>2d}%", pal.ICE, pal.SHELL, bold=True)

    target.rput(ox + sw - 4, trap_y + 1, "MODE", pal.DIM, pal.SHELL)
    target.rput(ox + sw - 4, trap_y + 2, frame.theme.mode_tag, frame.theme.accent, pal.SHELL, bold=True)


def _draw_squashed_cassette_shell(
    scr: cv.DeckCanvas,
    frame: _RenderFrame,
    origin: tuple[int, int],
    squash: float,
) -> None:
    sx, sy = origin
    full_sw, sh = frame.layout.shell[2], frame.layout.shell[3]
    vis_w = max(_SHELL_FLIP_BODY_MIN_W, round(full_sw * squash))
    ox = sx + (full_sw - vis_w) // 2

    scr.fill(ox, sy, vis_w, sh, " ", pal.ICE, pal.SHELL)
    scr.hline(ox + 1, sy, vis_w - 2, "▔", pal.SHELL_HI, pal.SHELL)
    bevel_col = pal.mix(pal.RIM, pal.GOLD, 1.0 - squash)
    scr.vline(ox, sy, sh, "▏", bevel_col, pal.SHELL)
    scr.vline(ox + vis_w - 1, sy, sh, "▕", bevel_col, pal.SHELL)

    if vis_w >= _SHELL_FLIP_SCREW_MIN_W:
        scr.put(ox + 1, sy + 1, "⊕", pal.HUB_DIM, pal.SHELL)
        scr.put(ox + vis_w - 2, sy + 1, "⊕", pal.HUB_DIM, pal.SHELL)
        scr.put(ox + 1, sy + sh - 2, "⊕", pal.HUB_DIM, pal.SHELL)
        scr.put(ox + vis_w - 2, sy + sh - 2, "⊕", pal.HUB_DIM, pal.SHELL)

    inset = 2 if vis_w >= _SHELL_FLIP_INSET_WIDE_W else 1
    bx = ox + inset
    bw = vis_w - 2 * inset
    _draw_squashed_header(scr, (bx, sy, bw), vis_w=vis_w)
    _draw_squashed_bay(scr, frame, (bx, sy + _SHELL_WIN_Y_OFF, bw), squash=squash)
    _draw_squashed_lower(scr, frame, (ox, sy, vis_w), squash=squash)


def _draw_squashed_header(
    scr: cv.DeckCanvas,
    band: tuple[int, int, int],
    *,
    vis_w: int,
) -> None:
    bx, sy, bw = band
    for idx in range(bw):
        grad_bg = pal.ramp(_SPECTRUM_STOPS, idx / max(1, bw - 1))
        scr.put(bx + idx, sy + 1, " ", pal.DEEP, grad_bg)

    scr.fill(bx, sy + 2, bw, 2, " ", pal.ICE, pal.DEEP)
    badge = "SIDE A ▸ SIDE B" if vis_w >= _SHELL_FLIP_BADGE_WIDE_W else "FLIP"
    pill_w = cv.cell_w(badge) + 2
    pill_x = bx + max(0, (bw - pill_w) // 2)
    scr.pill(pill_x, sy + 2, badge, pal.GOLD, pal.DEEP, bold=True)

    if bw >= _SHELL_FLIP_DIVIDER_MIN_W:
        arm_w = max(1, (bw - 5) // 2)
        divider = f"{'─' * arm_w} ◈ {'─' * arm_w}"
        _put_centered(scr, (bx, sy + 3, bw), divider, (pal.TAPE_HI, pal.DEEP, False))
    else:
        _put_centered(scr, (bx, sy + 3, bw), "◈", (pal.GOLD, pal.DEEP, True))

    for idx in range(bw):
        bar_col = pal.ramp(_SPECTRUM_STOPS, idx / max(1, bw - 1))
        scr.put(bx + idx, sy + 4, "▀", bar_col, pal.SHELL)


def _draw_squashed_bay(
    scr: cv.DeckCanvas,
    frame: _RenderFrame,
    bay: tuple[int, int, int],
    *,
    squash: float,
) -> None:
    win_x, win_y, win_w = bay
    reel_h = frame.layout.reel_l[3]
    full_win_w = frame.layout.shell[2] - 2 * _SHELL_WIN_INSET
    scale_x = win_w / max(1, full_win_w)

    scr.fill(win_x, win_y, win_w, reel_h, " ", pal.ICE, pal.CAS_VOID)

    quads = frame.state.reel_style == "blocks"
    y_aspect = 2.0 if quads else 1.0
    px_w = win_w * 2
    tall = reel_h >= _SHELL_TALL_REEL_H
    cy_vis = _REEL_TALL_CY if tall else _REEL_SHORT_CY
    cy = cy_vis / y_aspect
    r_cavity = _REEL_TALL_CAVITY if tall else _REEL_SHORT_CAVITY
    r_hub = (
        (_REEL_TALL_HUB if tall else _REEL_SHORT_HUB)
        if quads
        else (_REEL_BRAILLE_TALL_HUB if tall else _REEL_BRAILLE_SHORT_HUB)
    )

    r_min = r_hub + 1.4
    r_max = r_cavity - 1.3
    span_sq = r_max * r_max - r_min * r_min
    r_left = math.sqrt(r_min * r_min + (1.0 - frame.wind_frac) * span_sq)
    r_right = math.sqrt(r_min * r_min + frame.wind_frac * span_sq)

    ang_l, ang_r, spoke_col = _reel_angles_and_color(frame, r_left, r_right, r_max)
    cx_l = _REEL_L_CX * scale_x
    cx_r = px_w - _REEL_L_CX * scale_x
    left_spec = _ReelSpec(cx_l, cy, r_cavity, r_hub, r_left, ang_l, spoke_col, squash_x=scale_x)
    right_spec = _ReelSpec(cx_r, cy, r_cavity, r_hub, r_right, ang_r, spoke_col, squash_x=scale_x)

    _render_reels_into_window(
        scr,
        (win_x, win_y, win_w, reel_h),
        (left_spec, right_spec),
        quads=quads,
        roller_xs=(_REEL_ROLLER_L_X * scale_x, px_w - _REEL_ROLLER_L_X * scale_x),
    )

    fft_w = min(win_w - 2, max(_SHELL_FLIP_FFT_MIN_W, round(frame.layout.fft_win[2] * squash)))
    if fft_w >= _SHELL_FLIP_FFT_MIN_W:
        _draw_squashed_fft(scr, frame, (win_x + (win_w - fft_w) // 2, win_y, fft_w, max(4, reel_h - 1)))

    _draw_tape_chevrons(scr, frame, (win_x, win_y + reel_h - 1, win_w))


def _draw_squashed_fft(scr: cv.DeckCanvas, frame: _RenderFrame, rect: Rect) -> None:
    fft_x, fft_y, fft_w, fft_h = rect
    scr.box(fft_x, fft_y, fft_w, fft_h, pal.BORDER, pal.CAS_VOID, style="round")
    bar_cols = fft_w - 2
    bar_h = fft_h - 2
    bar_x0 = fft_x + 1
    bar_y0 = fft_y + 1
    for dy in range(bar_h):
        if dy % _FFT_GRID_STEP == 1:
            scr.hline(bar_x0, bar_y0 + dy, bar_cols, "─", pal.RIM, pal.CAS_VOID)

    for col_idx in range(bar_cols):
        band = round(col_idx * (_FFT_BANDS - 1) / max(1, bar_cols - 1))
        _draw_fft_column(
            scr,
            (bar_x0 + col_idx, bar_y0, bar_h),
            level=frame.fft_bars[band],
            peak=frame.fft_peaks[band],
        )


def _draw_squashed_lower(
    scr: cv.DeckCanvas,
    frame: _RenderFrame,
    shell_span: tuple[int, int, int],
    *,
    squash: float,
) -> None:
    ox, sy, vis_w = shell_span
    reel_h = frame.layout.reel_l[3]
    row_vu = sy + _SHELL_WIN_Y_OFF + reel_h
    trap_y = row_vu + 2
    center_x = ox + vis_w // 2

    if vis_w >= _SHELL_FLIP_FFT_MIN_W + 2:
        scr.hline(ox + 2, row_vu, vis_w - 4, "─", pal.SHELL_HI, pal.SHELL)
        scr.put(center_x, row_vu, "◆", pal.GOLD, pal.SHELL, bold=True)

    top_w = max(_SHELL_FLIP_TRAP_MIN_W, min(vis_w - 4, round(_SHELL_TRAP_TOP_W * squash)))
    for dy in range(_SHELL_TRAP_ROWS):
        row = trap_y + dy
        row_w = min(vis_w - 2, top_w + dy * 2)
        left_x = center_x - row_w // 2
        if left_x - 1 > ox:
            scr.put(left_x - 1, row, "◢", pal.TRAP, pal.SHELL)
        scr.fill(left_x, row, row_w, 1, " ", pal.ICE, pal.TRAP)
        if left_x + row_w < ox + vis_w - 1:
            scr.put(left_x + row_w, row, "◣", pal.TRAP, pal.SHELL)

    scr.put(center_x, trap_y, "⊕", pal.HUB_DIM, pal.TRAP)
    head_w = max(_SHELL_FLIP_HEAD_MIN_W, min(top_w - 2, round(_SHELL_HEAD_W * squash)))
    head_x = center_x - head_w // 2
    scr.fill(head_x, trap_y + 1, head_w, 4, " ", pal.ICE, pal.CAS_VOID)
    if head_w >= _SHELL_FLIP_HEAD_MIN_W:
        scr.hline(head_x + 1, trap_y + 1, head_w - 2, "━", pal.TAPE_HI, pal.CAS_VOID)

    if top_w >= _SHELL_FLIP_TRAP_HOLE_MIN_W:
        scr.put(head_x - 3, trap_y + 2, "●", pal.CAS_VOID, pal.TRAP)
        scr.put(head_x + head_w + 2, trap_y + 2, "●", pal.CAS_VOID, pal.TRAP)


def _draw_cassette_spine_edge(
    scr: cv.DeckCanvas,
    frame: _RenderFrame,
    origin: tuple[int, int],
    squash: float,
) -> None:
    sx, sy = origin
    full_sw, sh = frame.layout.shell[2], frame.layout.shell[3]
    edge_w = max(_SHELL_FLIP_EDGE_MIN_W, round(full_sw * squash))
    ox = sx + (full_sw - edge_w) // 2
    mid_col = edge_w // 2
    mid_row = sh // 2
    inner_span = max(1, edge_w - 3)
    rib_rows = frozenset({2, 3, sh - 4, sh - 3})

    scr.put(ox, sy, "┏" + "━" * (edge_w - 2) + "┓", pal.GOLD, pal.TAPE, bold=True)
    scr.put(ox, sy + sh - 1, "┗" + "━" * (edge_w - 2) + "┛", pal.TAPE_HI, pal.SHELL, bold=True)

    for ry in range(1, sh - 1):
        row = sy + ry
        scr.put(ox, row, "┃", pal.WHITE, pal.GOLD, bold=True)
        scr.put(ox + edge_w - 1, row, "┃", pal.TAPE_HI, pal.TAPE, bold=True)
        for cx in range(1, edge_w - 1):
            u = (cx - 1) / inner_span
            sheen = math.sin(math.pi * u) if edge_w > _SHELL_FLIP_EDGE_MIN_W else 0.75
            bg = pal.mix(pal.TAPE, pal.GOLD, 0.30 + 0.70 * sheen)
            if ry == mid_row and cx == mid_col:
                scr.put(ox + cx, row, "◈", pal.WHITE, pal.GOLD, bold=True)
            elif ry in rib_rows:
                scr.put(ox + cx, row, "─", pal.CAS_VOID, bg)
            elif cx == mid_col:
                scr.put(ox + cx, row, "│", pal.WHITE, pal.GOLD, bold=True)
            else:
                scr.put(ox + cx, row, " ", pal.DEEP, bg)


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

    cv.draw_lcd(scr, lx + 2, ly + 1, left_two, digit_fg, pal.PANEL, gap=1)
    colon_on = frame.state.mode not in ("play", "rec", "rew") or int(frame.state.now * 2.0) % 2 == 0
    colon_fg = digit_fg if colon_on else pal.GUTTER
    scr.put(lx + 9, ly + 1, "·", colon_fg, pal.PANEL, bold=True)
    scr.put(lx + 9, ly + 3, "·", colon_fg, pal.PANEL, bold=True)
    cv.draw_lcd(scr, lx + 10, ly + 1, right_two, digit_fg, pal.PANEL, gap=1)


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
    for idx, (rect, (label, sub, idle_tint)) in enumerate(
        zip(frame.layout.transport, _TRANSPORT_KEYS, strict=True)
    ):
        kx, ky, kw, kh = rect
        is_lit = idx == active_key
        if is_lit:
            accent = frame.theme.accent
            scr.box(kx, ky, kw, kh, accent, accent, style="heavy")
            _put_centered(scr, (kx + 1, ky + 1, kw - 2), label, (pal.DEEP, accent, True))
            _put_centered(scr, (kx + 1, ky + 2, kw - 2), sub.upper(), (pal.DEEP, accent, False))
            _put_centered(scr, (kx + 1, ky + 3, kw - 2), _ACTIVE_KEY_LED, (pal.WHITE, accent, True))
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


def _draw_progress(scr: cv.DeckCanvas, frame: _RenderFrame) -> None:
    px, py, pw, ph = frame.layout.progress
    state = frame.state

    stage_lbl = (state.active_stage_name or "ready").upper()
    pill_txt = f"{frame.theme.status_pill} · {stage_lbl}"
    x = scr.pill(px, py, pill_txt, frame.theme.accent, pal.DEEP, bold=True)

    pct_txt = f"{frame.wind_frac * 100:5.1f} %"
    pct_x = scr.rput(px + pw - 1, py, pct_txt, frame.theme.accent, pal.BG, bold=True)

    eta = _fmt_eta(state.active_done, state.active_total, state.recent_rate)
    rate_txt = f" {state.recent_rate:4.1f} u/s · ETA {eta}"
    if pct_x - x > len(rate_txt) + 2:
        scr.put(x + 1, py, rate_txt, pal.DIM, pal.BG)

    _draw_subcell_bar(scr, (px, py + 1, pw), frame.wind_frac, frame.theme.accent)
    _draw_stage_strip(scr, frame, (px, py + 2, pw))

    if ph >= _PROG_CAPTION_MIN_H:
        done_stages = sum(1 for st in frame.stages if st.status == "done")
        detail = state.active_doc or state.workspace_label or "workspace"
        cap = f"tracks: 17-stage c2m pipeline · {done_stages}/17 settled · {detail}"
        scr.put(px, py + 3, cv.fit(cap, pw), pal.SLATE, pal.BG)


def _draw_subcell_bar(
    scr: cv.DeckCanvas,
    bar_rect: tuple[int, int, int],
    frac: float,
    accent: int,
) -> None:
    px, row, pw = bar_rect
    bar_w = max(2, pw - _PROG_BAR_BRACKETS)
    scr.put(px, row, "[", pal.DIM, pal.DEEP)
    scr.put(px + pw - 1, row, "]", pal.DIM, pal.DEEP)

    exact = cv.clamp(frac) * bar_w
    full_cells = int(exact)
    eighth = min(_PROG_SUB_STEPS, int((exact - full_cells) * _PROG_SUB_STEPS))

    for idx in range(bar_w):
        col = px + 1 + idx
        fill_col = pal.mix(pal.BLUE, accent, idx / max(1, bar_w - 1))
        if idx < full_cells:
            scr.put(col, row, "█", fill_col, pal.DEEP)
        elif idx == full_cells and eighth > 0:
            scr.put(col, row, _SUB_BLOCKS[eighth], fill_col, pal.DEEP)
        else:
            scr.put(col, row, "░", pal.GUTTER, pal.DEEP)


def _draw_stage_strip(scr: cv.DeckCanvas, frame: _RenderFrame, strip_rect: tuple[int, int, int]) -> None:
    px, row, pw = strip_rect
    x = px
    for st in frame.stages:
        if st.index == _SIDE_A_COUNT:
            scr.put(x, row, "┊", pal.GOLD, pal.BG)
            x += 2
        if st.status == "done":
            scr.put(x, row, "━━━", pal.GREEN, pal.BG)
        elif st.status == "active":
            scr.put(x, row, "━━━", frame.theme.accent, pal.BG, bold=True)
        elif st.status == "failed":
            scr.put(x, row, "━━━", pal.CORAL, pal.BG, bold=True)
        else:
            scr.put(x, row, "───", pal.LINE, pal.BG)
        x += 4
    tag = f"C-17 · {frame.state.side}"
    if px + pw - x >= len(tag):
        scr.rput(px + pw, row, tag, pal.DIM, pal.BG)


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
            pill_bg=pal.CYAN,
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

    scale_x = lx + 7
    if seg_w >= _VU_WIDE_SCALE_SEGS:
        scr.put(scale_x, ly + 3, "-20 -10 -5 -3 ", pal.DIM, pal.PANEL)
        scr.put(scale_x + 14, ly + 3, "0 +3", pal.CORAL, pal.PANEL, bold=True)
    else:
        scr.put(scale_x, ly + 3, "-20  -5 ", pal.DIM, pal.PANEL)
        scr.put(scale_x + 8, ly + 3, "0 +3", pal.CORAL, pal.PANEL, bold=True)

    scr.hline(lx + 1, ly + 4, inner_w, "─", pal.LINE, pal.PANEL)
    grid_pad = 1 if inner_w >= _MANIFEST_WIDE_INNER else 0
    _draw_counter_grid(scr, frame.state.levels, (lx + 1 + grid_pad, ly + 5, inner_w - 2 * grid_pad))


def _draw_vu_row(scr: cv.DeckCanvas, spec: _VuSpec, *, right_col: int) -> None:
    scr.put(spec.col, spec.row, spec.label, pal.DEEP, spec.pill_bg, bold=True)
    bar_x = spec.col + 6
    lit = round(cv.clamp(spec.level) * spec.width)
    peak_idx = min(spec.width - 1, round(cv.clamp(spec.peak) * (spec.width - 1)))

    for idx in range(spec.width):
        frac = idx / max(1, spec.width - 1)
        if idx < lit:
            fg = _vu_segment_color(frac, spec.cool_start, spec.cool_end)
            scr.put(bar_x + idx, spec.row, "▮", fg, pal.PANEL)
        elif idx == peak_idx and spec.peak > _FFT_MIN_REM:
            scr.put(bar_x + idx, spec.row, "▮", pal.WHITE if frac >= _VU_HOT_FRAC else pal.GOLD, pal.PANEL)
        else:
            scr.put(bar_x + idx, spec.row, "▮", pal.LINE, pal.PANEL)

    db_val = round(_VU_MIN_DB + _VU_DB_SPAN * cv.clamp(spec.level))
    db_str = f"{db_val:+d} dB" if db_val > 0 else f"{db_val:d} dB"
    scr.rput(right_col, spec.row, db_str, pal.CORAL if db_val >= 0 else pal.DIM, pal.PANEL)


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
        _put_centered(scr, (px + 1, cy - 1, pw - 2), "AWAITING PAGE", (pal.GOLD, pal.PANEL, True))
        stage_note = f"stage · {state.active_stage_name or 'standby'}"
        _put_centered(scr, (px + 1, cy + 1, pw - 2), cv.fit(stage_note, pw - 4), (pal.DIM, pal.PANEL, False))
        _put_centered(scr, (px + 1, cy + 2, pw - 2), "pdf · epub · scan", (pal.SLATE, pal.PANEL, False))
        return

    right_lbl = (
        f"p.{lp.page_no:02d}/{lp.total_pages:02d} · {lp.lang or '—'}"
        if pw >= _LIVE_PAGE_WIDE_W
        else f"p.{lp.page_no}/{lp.total_pages}"
    )
    scr.panel(px, py, pw, ph, "LIVE PAGE", pal.LILAC, right=right_lbl, right_fg=pal.DIM, bg=pal.PANEL)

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

    for idx, entry in enumerate(visible):
        ry = ty + 1 + idx
        ts = entry.timestamp[:8]
        badge_code = entry.badge.upper()[:3] or "C2M"
        badge_bg = _ticker_badge_color(badge_code, entry.level)
        msg_fg = _ticker_msg_color(entry.level, newest=idx == newest_idx)

        x = scr.put(tx + 2, ry, ts, pal.SLATE, pal.PANEL)
        if wide:
            x = scr.pill(x + 1, ry, badge_code, badge_bg, pal.DEEP, bold=True)
        else:
            x = scr.put(x + 1, ry, badge_code, pal.DEEP, badge_bg, bold=True)
        msg_room = max(4, tx + tw - 2 - (x + 1))
        scr.put(x + 1, ry, cv.fit(entry.message, msg_room), msg_fg, pal.PANEL, bold=idx == newest_idx)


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

    x = scr.pill(1, y, theme.status_pill, theme.accent, pal.DEEP, bold=True)
    scr.put(x, y, "▓▒░", theme.accent, pal.DEEP)
    x += 4

    rx = w - 2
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
