"""Typed domain model and adaptive viewport layout for the full-screen Cassette Deck."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from chaos_to_model.cli.deck.fft_engine import FftSnapshot

if TYPE_CHECKING:
    from chaos_to_model.inspection.deck import DeckElement, DeckSnapshot

CASSETTE_FULL_W = 160
CASSETTE_FULL_H = 45
CASSETTE_MIN_W = 140
CASSETTE_MIN_H = 40

STAGE_SPECS: tuple[tuple[str, str, Literal["A", "B"]], ...] = (
    ("ING", "ingest", "A"),
    ("PRO", "profile", "A"),
    ("SCR", "screen", "A"),
    ("PAR", "parse", "A"),
    ("ESC", "escalate", "A"),
    ("FLA", "flatten", "A"),
    ("COM", "compose", "A"),
    ("LAN", "language", "A"),
    ("PII", "pii", "A"),
    ("QUA", "quality", "A"),
    ("SKE", "sketch", "A"),
    ("CAT", "catalog", "A"),
    ("CLU", "cluster", "A"),
    ("CTX", "contexts", "B"),
    ("SYN", "synthesize", "B"),
    ("VET", "vet", "B"),
    ("JDG", "judge", "B"),
)

type Rect = tuple[int, int, int, int]
type TransportMode = Literal["standby", "play", "rec", "flip", "rew", "stopping", "done", "error"]
type ReelStyle = Literal["braille", "blocks"]

_CENTER_W = 80
_BAY_CHROME_W = 86
_LEFT_X = 1
_GUTTER_W = 2
_RIGHT_MARGIN = 1

_TOP_SPACER_MIN_H = 44
_TOP_Y_FULL = 2
_TOP_Y_TIGHT = 1
_FULL_BODY_H = 41
_TUNER_FULL_BODY_H = 40
_TUNER_H_FULL = 7
_TUNER_H_TIGHT = 6
_PROG_FULL_BODY_H = 39
_PROG_H_FULL = 4
_PROG_H_TIGHT = 3
_LCD_H = 5
_LCD_W = 19
_TRANSPORT_OFFSET_X = 20
_TRANSPORT_KEY_W = 12
_TRANSPORT_KEY_COUNT = 5

_SHELL_INSET_X = 3
_SHELL_INSET_Y = 1
_SHELL_W = 74
_SHELL_FULL_H = 23
_REEL_OFFSET_Y = 5
_REEL_L_OFFSET_X = 2
_REEL_W = 22
_FFT_OFFSET_X = 25
_FFT_W = 24
_REEL_R_OFFSET_X = 50
_REEL_H_FULL = 10
_REEL_H_TIGHT = 9

_JCARD_MAX_H = 24
_MANIFEST_MIN_H = 14
_LEVELS_H = 9
_TICKER_MIN_H = 10
_TICKER_FULL_H = 13
_TICKER_PCT = 40
_PCT_BASE = 100


@dataclass(frozen=True, slots=True)
class CassetteDoc:
    """One document entry rendered in the left-wing MANIFEST panel."""

    name: str
    pages: int | None
    kind: str
    lang: str
    status: Literal["done", "active", "pending", "quarantined"]


@dataclass(frozen=True, slots=True)
class CassetteStage:
    """Per-stage progress and timing entry rendered in the J-CARD C-17 ledger."""

    index: int
    code: str
    name: str
    side: Literal["A", "B"]
    done: int
    total: int
    cached: int
    failed: int
    duration_s: float
    status: Literal["pending", "active", "done", "failed"]


@dataclass(frozen=True, slots=True)
class CassetteLevels:
    """Live corpus counter totals shown below the READ/WRITE VU meters."""

    pages: int = 0
    screens: int = 0
    blocks: int = 0
    elements: int = 0
    pairs: int = 0
    accepted: int = 0


@dataclass(frozen=True, slots=True)
class CassetteLivePage:
    """Active page wireframe or inline-graphic preview shown in the LIVE PAGE bay."""

    doc_name: str
    page_no: int
    total_pages: int
    width_pt: float
    height_pt: float
    lang: str
    sha_short: str
    elements: tuple[DeckElement, ...]
    active_ids: tuple[str, ...]
    element_summary: tuple[tuple[str, int], ...]
    lock_label: str
    can_render_png: bool
    snapshot: DeckSnapshot | None = None


@dataclass(frozen=True, slots=True)
class CassetteTickerEntry:
    """One timestamped event line rendered in the scrolling right-wing TICKER."""

    timestamp: str
    badge: str
    message: str
    level: Literal["info", "ok", "warn", "error"] = "info"


@dataclass(frozen=True, slots=True)
class CassetteState:
    """Complete immutable state snapshot rendered by the full-screen Cassette Deck."""

    command: str
    profile: str
    workspace_label: str
    read_model: str
    gen_model: str
    judge_model: str
    mode: TransportMode
    side: Literal["A", "B"]
    flip_progress: float
    active_stage_idx: int
    active_stage_name: str
    active_done: int
    active_total: int
    active_doc: str
    started_at: float
    now: float
    recent_rate: float
    total_updates: int
    wind_frac: float
    docs: tuple[CassetteDoc, ...]
    stages: tuple[CassetteStage, ...]
    levels: CassetteLevels
    live_page: CassetteLivePage | None
    ticker: tuple[CassetteTickerEntry, ...]
    status_detail: str
    inline_images: bool = False
    reel_style: ReelStyle = "braille"
    can_show_rows: bool = False
    export_id: str = ""
    angle_l: float | None = None
    angle_r: float | None = None
    fft_snapshot: FftSnapshot | None = None
    prev_mode: TransportMode | None = None
    mode_age: float = 1.0
    can_verify_export: bool = False
    signer_fp: str = ""


@dataclass(frozen=True, slots=True)
class CassetteLayout:
    """Non-overlapping panel and cassette-shell geometry for one terminal viewport."""

    width: int
    height: int
    header: Rect
    manifest: Rect
    jcard: Rect
    tuner: Rect
    deck: Rect
    shell: Rect
    reel_l: Rect
    fft_win: Rect
    reel_r: Rect
    lcd: Rect
    transport: tuple[Rect, ...]
    progress: Rect
    levels: Rect
    live_page: Rect
    ticker: Rect
    status: Rect


def build_cassette_layout(
    width: int = CASSETTE_FULL_W,
    height: int = CASSETTE_FULL_H,
) -> CassetteLayout:
    """Compute adaptive non-overlapping Cassette Deck rects clamped to `140..160` x `40..45`."""
    w = max(CASSETTE_MIN_W, min(CASSETTE_FULL_W, width))
    h = max(CASSETTE_MIN_H, min(CASSETTE_FULL_H, height))

    wing_w = (w - _BAY_CHROME_W) // 2
    center_x = _LEFT_X + wing_w + _GUTTER_W
    right_x = center_x + _CENTER_W + _GUTTER_W
    right_w = w - right_x - _RIGHT_MARGIN

    top_y = _TOP_Y_FULL if h >= _TOP_SPACER_MIN_H else _TOP_Y_TIGHT
    bot_pad = 1 if h >= CASSETTE_FULL_H else 0
    body_h = h - 1 - top_y - bot_pad

    tuner_h = _TUNER_H_FULL if body_h >= _TUNER_FULL_BODY_H else _TUNER_H_TIGHT
    prog_h = _PROG_H_FULL if body_h >= _PROG_FULL_BODY_H else _PROG_H_TIGHT
    deck_h = body_h - tuner_h - _LCD_H - prog_h
    shell_h = deck_h - 2 * _SHELL_INSET_Y
    reel_h = _REEL_H_FULL if shell_h >= _SHELL_FULL_H else _REEL_H_TIGHT

    deck_y = top_y + tuner_h
    shell_x = center_x + _SHELL_INSET_X
    shell_y = deck_y + _SHELL_INSET_Y
    reel_y = shell_y + _REEL_OFFSET_Y
    lcd_y = deck_y + deck_h
    prog_y = lcd_y + _LCD_H

    jcard_h = min(_JCARD_MAX_H, body_h - _MANIFEST_MIN_H)
    manifest_h = body_h - jcard_h

    ticker_h = (
        _TICKER_FULL_H
        if body_h >= _FULL_BODY_H
        else max(_TICKER_MIN_H, min(_TICKER_FULL_H, (body_h - _LEVELS_H) * _TICKER_PCT // _PCT_BASE))
    )
    live_page_h = body_h - _LEVELS_H - ticker_h

    header_rect: Rect = (0, 0, w, 1)
    manifest_rect: Rect = (_LEFT_X, top_y, wing_w, manifest_h)
    jcard_rect: Rect = (_LEFT_X, top_y + manifest_h, wing_w, jcard_h)
    tuner_rect: Rect = (center_x, top_y, _CENTER_W, tuner_h)
    deck_rect: Rect = (center_x, deck_y, _CENTER_W, deck_h)
    shell_rect: Rect = (shell_x, shell_y, _SHELL_W, shell_h)
    reel_l_rect: Rect = (shell_x + _REEL_L_OFFSET_X, reel_y, _REEL_W, reel_h)
    fft_win_rect: Rect = (shell_x + _FFT_OFFSET_X, reel_y, _FFT_W, reel_h)
    reel_r_rect: Rect = (shell_x + _REEL_R_OFFSET_X, reel_y, _REEL_W, reel_h)
    lcd_rect: Rect = (center_x, lcd_y, _LCD_W, _LCD_H)
    transport_rects: tuple[Rect, ...] = tuple(
        (center_x + _TRANSPORT_OFFSET_X + idx * _TRANSPORT_KEY_W, lcd_y, _TRANSPORT_KEY_W, _LCD_H)
        for idx in range(_TRANSPORT_KEY_COUNT)
    )
    progress_rect: Rect = (center_x, prog_y, _CENTER_W, prog_h)
    levels_rect: Rect = (right_x, top_y, right_w, _LEVELS_H)
    live_page_rect: Rect = (right_x, top_y + _LEVELS_H, right_w, live_page_h)
    ticker_rect: Rect = (right_x, top_y + _LEVELS_H + live_page_h, right_w, ticker_h)
    status_rect: Rect = (0, h - 1, w, 1)

    return CassetteLayout(
        w,
        h,
        header_rect,
        manifest_rect,
        jcard_rect,
        tuner_rect,
        deck_rect,
        shell_rect,
        reel_l_rect,
        fft_win_rect,
        reel_r_rect,
        lcd_rect,
        transport_rects,
        progress_rect,
        levels_rect,
        live_page_rect,
        ticker_rect,
        status_rect,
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
]
