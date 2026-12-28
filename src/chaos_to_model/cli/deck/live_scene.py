"""Live Pipeline Execution Grand Signal Deck renderer (`c2m make`, `c2m run`, `synthesize`, `judge`)."""

from __future__ import annotations

from dataclasses import dataclass

from chaos_to_model.cli.deck import canvas as cv
from chaos_to_model.cli.deck import palette as pal

LIVE_HEIGHT = 15
LIVE_MIN_W = 100
LIVE_MAX_W = 160
LIVE_MIN_H = 26

STAGE_TO_RAIL: dict[str, int] = {
    "ingest": 0,
    "profile": 1,
    "screen": 2,
    "parse": 3,
    "escalate": 4,
    "flatten": 5,
    "assets": 5,
    "figures": 5,
    "compose": 6,
    "language": 7,
    "pii": 8,
    "quality": 9,
    "quality_score": 9,
    "quality_label": 9,
    "sketch": 10,
    "catalog": 11,
    "cluster": 12,
    "contexts": 13,
    "synthesize": 14,
    "questions": 14,
    "vet": 15,
    "judge": 16,
    "export": 16,
    "verify": 16,
    "describe": 11,
    "write": 11,
    "pages": 5,
    "index": 12,
    "search": 12,
}

_FULL_CROWN_W = 148
_SECONDS_PER_HOUR = 3600
_SECONDS_PER_MINUTE = 60
_LCD_MAX_COUNT = 999
_MIN_RATE_ELAPSED_S = 0.05
_REELS_MIN_ROOM = 18
_LEDGER_ROWS = 7


@dataclass(frozen=True, slots=True)
class LiveStageState:
    """Progress snapshot for one pipeline stage inside an active live run."""

    name: str
    done: int
    total: int
    started_at: float
    updated_at: float
    finished: bool = False


@dataclass(frozen=True, slots=True)
class LiveDeckState:
    """Immutable snapshot passed into `render_live()` at each animation tick."""

    command: str
    active_stage: str
    stages: tuple[LiveStageState, ...]
    started_at: float
    now: float
    total_updates: int
    recent_rate: float


def rail_index_for(stage_name: str) -> int:
    """Map a real stage name (including prefixed names like `1/2 train`) to rail index `0..16`."""
    tail = stage_name.strip().lower().rsplit(" ", 1)[-1]
    if tail in STAGE_TO_RAIL:
        return STAGE_TO_RAIL[tail]
    for prefix, idx in STAGE_TO_RAIL.items():
        if tail.startswith(prefix):
            return idx
    return 14


@dataclass(frozen=True, slots=True)
class _LiveFrame:
    state: LiveDeckState
    active: LiveStageState | None
    elapsed: float
    done: int
    total: int
    frac: float
    rail_idx: int
    all_done: bool


def render_live(state: LiveDeckState, *, width: int = 120) -> cv.DeckCanvas:
    """Render the compact 15-row in-place **Grand Signal Deck Live** pipeline monitor."""
    w = max(LIVE_MIN_W, min(width, LIVE_MAX_W))
    scr = cv.DeckCanvas(w, LIVE_HEIGHT, fill_bg=pal.BG)
    active = _find_active(state)
    done = active.done if active else 0
    total = active.total if active else 0
    frame = _LiveFrame(
        state=state,
        active=active,
        elapsed=max(0.0, state.now - state.started_at),
        done=done,
        total=total,
        frac=(done / total) if total > 0 else (1.0 if active and active.finished else 0.0),
        rail_idx=rail_index_for(active.name) if active else 0,
        all_done=bool(state.stages) and all(st.finished for st in state.stages),
    )

    _draw_live_crown(scr, frame)
    left_w = max(56, round(w * 0.56))
    right_x = left_w + 3
    right_w = w - right_x - 1
    _draw_live_telemetry(scr, frame, left_w=left_w)
    cv.draw_conduit(scr, left_w + 1, right_x, 9, color=pal.CYAN if frame.all_done else pal.NEON)
    _draw_live_ledger(scr, frame, right_x=right_x, right_w=right_w)

    cv.draw_status_bar(
        scr,
        pill_label="LIVE RUN" if not frame.all_done else "SETTLED",
        pill_bg=pal.NEON if not frame.all_done else pal.GREEN,
        msg=f"{active.name if active else 'pipeline'} · {done}/{total} · Ctrl-C saves finished batches",
        keys=(("Ctrl-C", "graceful stop"), ("C2M_DECK=plain", "plain output")),
    )
    return scr


def _draw_live_crown(scr: cv.DeckCanvas, frame: _LiveFrame) -> None:
    w = scr.width
    state = frame.state
    scr.fill(0, 0, w, 1, " ", pal.ICE, pal.DEEP)
    x = scr.pill(1, 0, "C2M", pal.CYAN, pal.DEEP, bold=True)
    scr.put(x, 0, "▌", pal.BLUE, pal.DEEP)
    x = scr.pill(x + 1, 0, "SIGNAL DECK", pal.LILAC, pal.DEEP, bold=True)
    x = scr.put(x + 1, 0, "\u276f ", pal.LILAC, pal.DEEP, bold=True)
    cmd = state.command or "c2m pipeline"
    scr.put(x, 0, cv.fit(cmd, max(16, w - x - 34)), pal.ICE, pal.DEEP)

    badge_lbl = "LOCKED" if frame.all_done else "LIVE"
    badge_bg = pal.GREEN if frame.all_done else pal.NEON
    scr.pill(w - 28, 0, badge_lbl, badge_bg, pal.DEEP, bold=True)
    scr.pill(w - 19, 0, cv.STAGES_17[frame.rail_idx], pal.CYAN, pal.DEEP, bold=True)
    scr.rput(w - 2, 0, _fmt_clock(frame.elapsed), pal.GOLD, pal.DEEP, bold=True)

    scr.fill(1, 1, w - 2, 3, " ", pal.ICE, pal.DEEP)
    compact_rail = w < _FULL_CROWN_W
    fft_w = 18 if not compact_rail else 12
    rail_w = 67 if not compact_rail else 50
    lcd_text = (
        f"{min(_LCD_MAX_COUNT, frame.done):03d}/{min(_LCD_MAX_COUNT, frame.total):03d}"
        if frame.total <= _LCD_MAX_COUNT
        else f"{round(frame.frac * 100):03d}%"
    )
    lcd_w = len(lcd_text) * 4

    energy = 0.45 + min(0.85, state.recent_rate * 0.14)
    cv.draw_blended_fft(
        scr,
        2,
        1,
        fft_w,
        3,
        frame.elapsed,
        1.0 if frame.all_done else 0.0,
        bg=pal.VOID,
        energy=energy,
    )
    sep1 = 2 + fft_w + 1
    scr.vline(sep1, 1, 3, "│", pal.LINE, pal.DEEP)

    rail_x = sep1 + 2
    cv.draw_stage_rail(scr, rail_x, 1, frame.rail_idx, bg=pal.DEEP, compact=compact_rail)
    sep2 = rail_x + rail_w + 1
    scr.vline(sep2, 1, 3, "│", pal.LINE, pal.DEEP)

    lcd_x = sep2 + 2
    if lcd_x + lcd_w + 2 < w - 2:
        cv.draw_lcd(scr, lcd_x, 1, lcd_text, pal.GOLD if not frame.all_done else pal.GREEN, pal.DEEP)

    reels_x = lcd_x + lcd_w + 2
    if reels_x + _REELS_MIN_ROOM < w - 2:
        scr.vline(reels_x - 1, 1, 3, "│", pal.LINE, pal.DEEP)
        rw = min(26, w - reels_x - 2)
        scr.put(reels_x, 1, "C-17 · CrO2", pal.ORANGE, pal.DEEP, bold=True)
        cv.draw_reels(
            scr, reels_x, 2, rw, frame.elapsed, settled=frame.all_done, bead_u=frame.frac, bg=pal.DEEP
        )
        scr.put(
            reels_x,
            3,
            cv.fit(f"{len(state.stages)} stg · {state.recent_rate:4.1f} u/s", rw),
            pal.DIM,
            pal.DEEP,
        )

    scr.hline(1, 4, w - 2, "─", pal.GUTTER, pal.BG)
    scr.put(3, 4, " FFT · LIVE ", pal.TEAL, pal.BG, bold=True)
    scr.put(rail_x, 4, " 17-STAGE FM RAIL · ING..JDG ", pal.BLUE, pal.BG, bold=True)
    if lcd_x + 12 < w - 2:
        scr.put(lcd_x, 4, " UNIT LCD ", pal.GOLD, pal.BG, bold=True)


def _draw_live_telemetry(scr: cv.DeckCanvas, frame: _LiveFrame, *, left_w: int) -> None:
    active = frame.active
    state = frame.state
    stage_title = f"ACTIVE STAGE · {(active.name if active else 'starting').upper()}"
    scr.panel(
        1,
        5,
        left_w,
        9,
        stage_title,
        pal.NEON if not frame.all_done else pal.GREEN,
        right=f"{frame.done}/{frame.total}" if frame.total else "ready",
        right_fg=pal.CYAN,
        border=pal.NEON if not frame.all_done else pal.GUTTER,
        bg=pal.PANEL,
    )
    if active is None:
        scr.put(3, 7, "Initializing workspace pipeline stages…", pal.DIM, pal.PANEL)
        return

    stage_elapsed = max(0.0, state.now - active.started_at)
    eta_str = _fmt_eta(frame.done, frame.total, stage_elapsed)
    rate = (frame.done / stage_elapsed) if stage_elapsed > _MIN_RATE_ELAPSED_S and frame.done > 0 else 0.0
    scr.pill(3, 6, cv.fit(active.name, 18), pal.BLUE, pal.DEEP, bold=True)
    scr.put(
        24,
        6,
        cv.fit(f"{frame.done:,}/{frame.total:,} units · {rate:5.1f} u/s", max(10, left_w - 26)),
        pal.ICE,
        pal.PANEL,
        bold=True,
    )
    cv.draw_vu(
        scr,
        3,
        8,
        left_w - 4,
        frame.frac,
        label=f"{frame.done}/{frame.total}",
        label_bg=pal.GREEN if frame.all_done else pal.CYAN,
        bg=pal.PANEL,
    )
    scr.put(
        3,
        10,
        cv.fit(
            f"elapsed {_fmt_clock(stage_elapsed)} · remaining {eta_str} · run {_fmt_clock(frame.elapsed)}",
            left_w - 6,
        ),
        pal.BODY,
        pal.PANEL,
    )
    completed_count = sum(1 for st in state.stages if st.finished)
    footer = (
        f"★ {completed_count} stage(s) settled · {state.total_updates:,} ticks · batches saved incrementally"
    )
    scr.put(3, 12, cv.fit(footer, left_w - 6), pal.TEAL, pal.PANEL)


def _draw_live_ledger(scr: cv.DeckCanvas, frame: _LiveFrame, *, right_x: int, right_w: int) -> None:
    state = frame.state
    active = frame.active
    scr.panel(
        right_x,
        5,
        right_w,
        9,
        "STAGE LEDGER",
        pal.LILAC,
        right=f"{len(state.stages)} active",
        right_fg=pal.DIM,
        border=pal.GUTTER,
        bg=pal.PANEL,
    )
    for idx, st in enumerate(state.stages[-_LEDGER_ROWS:]):
        ry = 6 + idx
        is_now = active is not None and st.name == active.name and not st.finished
        icon = "●" if is_now else ("✓" if st.finished else "○")
        icon_col = pal.NEON if is_now else (pal.GREEN if st.finished else pal.SLATE)
        row_bg = pal.SEL if is_now else pal.PANEL
        if row_bg != pal.PANEL:
            scr.fill(right_x + 1, ry, right_w - 2, 1, " ", pal.ICE, row_bg)
        scr.put(right_x + 2, ry, icon, icon_col, row_bg, bold=is_now)
        scr.put(
            right_x + 4,
            ry,
            cv.fit(st.name, max(8, right_w - 22)),
            pal.ICE if is_now else pal.BODY,
            row_bg,
            bold=is_now,
        )
        st_dur = max(0.0, st.updated_at - st.started_at)
        scr.rput(
            right_x + right_w - 2,
            ry,
            f"{st.done}/{st.total} · {st_dur:4.1f}s",
            pal.CYAN if is_now else pal.DIM,
            row_bg,
        )


def _find_active(state: LiveDeckState) -> LiveStageState | None:
    for st in reversed(state.stages):
        if st.name == state.active_stage:
            return st
    return state.stages[-1] if state.stages else None


def _fmt_clock(seconds: float) -> str:
    whole = max(0, round(seconds))
    hours, rem = divmod(whole, _SECONDS_PER_HOUR)
    mins, secs = divmod(rem, _SECONDS_PER_MINUTE)
    return f"{hours}:{mins:02d}:{secs:02d}"


def _fmt_eta(done: int, total: int, elapsed: float) -> str:
    if total <= 0 or done <= 0 or elapsed <= 0.0:
        return "-:--:--"
    if done >= total:
        return "0:00:00"
    remaining = elapsed * (total - done) / done
    return _fmt_clock(remaining)
