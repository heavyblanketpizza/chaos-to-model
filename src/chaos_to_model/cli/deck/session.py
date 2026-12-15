"""Four-Act Signal Deck fullscreen session orchestrator (Opening -> Transition -> Cassette -> Show)."""

from __future__ import annotations

import logging
import os
import signal
import sys
import termios
import threading
import time
from collections import deque
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, TYPE_CHECKING, Literal, cast

from rich.console import Console

from chaos_to_model.adapters.deck_media import clear_kitty, encode_iterm2, encode_kitty
from chaos_to_model.cli import _tty as tty_io
from chaos_to_model.cli.deck import canvas as cv
from chaos_to_model.cli.deck import palette as pal
from chaos_to_model.cli.deck.boot_scene import (
    BootRuntimeInfo,
    BootScreenState,
    default_boot_checks,
    render_opening_boot,
)
from chaos_to_model.cli.deck.cassette_model import (
    CASSETTE_FULL_H,
    CASSETTE_FULL_W,
    CASSETTE_MIN_H,
    CASSETTE_MIN_W,
    CassetteState,
    Rect,
    ReelStyle,
    TransportMode,
)
from chaos_to_model.cli.deck.cassette_scene import render_cassette
from chaos_to_model.cli.deck.fft_engine import RtaFftState
from chaos_to_model.cli.deck.live_scene import LIVE_HEIGHT, LIVE_MIN_W, LiveDeckState, render_live
from chaos_to_model.cli.deck.telemetry import CassetteTracker
from chaos_to_model.cli.deck.terminal import (
    KEY_EOF,
    InitialTransition,
    InlineProtocol,
    MediaLoader,
    alt_offsets,
    browse_show,
    browse_verify,
    can_browse_interactive,
    deck_mode,
    inline_protocol,
    keys_fd,
    read_key,
    reel_style,
    viewport_size,
)
from chaos_to_model.cli.deck.terminal import (
    BrowseRequest as TerminalBrowseRequest,
)
from chaos_to_model.cli.deck.transition import (
    OPENING_TO_CASSETTE_DURATION,
    opening_to_cassette_plan,
    run_transition,
)
from chaos_to_model.cli.deck.verify_scene import VerifyState
from chaos_to_model.cli.opening import scene as opening_scene

if TYPE_CHECKING:
    from types import FrameType, TracebackType

    from chaos_to_model.inspection.deck import DeckSnapshot

type _Geom = tuple[int, int, int, int, int, int]
type _ImageKey = tuple[str, int, str, tuple[str, ...], int, int, int, int]
type _ModeKind = Literal["none", "cassette", "compact", "mini"]
type PostShowFactory = Callable[[], BrowseRequest | TerminalBrowseRequest | None]
type PostVerifyFactory = Callable[[], VerifyState | None]
type _SignalHandler = Callable[[int, FrameType | None], object] | int | signal.Handlers | None

ACT1_DURATION = 3.2
_ACT1_BANNER_LOCK_FRAC = 0.36
ACT2_DURATION = OPENING_TO_CASSETTE_DURATION
SETTLE_HOLD_DURATION = 0.20

_ACT1_TICK = 1.0 / 30.0
_ACT2_TICK = 1.0 / 30.0
_LIVE_TICK = 0.05
_FLIP_TICK = 1.0 / 60.0
_SETTLE_KEY_TIMEOUT_S = 0.25
_INSPECT_KEYS = frozenset(("i", "I", "e", "E", "\r", "\n"))
_VERIFY_KEYS = frozenset(("v", "V"))
_SETTLED_QUIT_KEYS = frozenset(("q", "Q", "\x1b", "\x03"))
_FFT_RATE_NORM = 12.0
_ACT_STANDBY = 0.15
_ACT_DONE = 0.50
_ACT_BASE = 0.58
_ACT_RATE_SPAN = 0.42
_ACT_MIN = 0.20
_JOIN_TIMEOUT_S = 1.5
_CLOSE_LOCK_TIMEOUT_S = 0.3
_OPENING_ENV = "C2M_OPENING"
_CELL_PX_W = 10
_CELL_PX_H = 21
_LIVE_PAGE_IMAGE_ID = 1
_FALLBACK_TABLES: tuple[str, ...] = ("qa_pairs", "elements", "pages", "assets", "documents")
_STDERR_CAPTURE_MAX_LINES = 64
_STDERR_PARTIAL_MAX_CHARS = 4096
_TERM_SIGNALS: tuple[signal.Signals, ...] = (
    (signal.SIGTERM, signal.SIGHUP) if hasattr(signal, "SIGHUP") else (signal.SIGTERM,)
)
_MINI_BOX_MIN_W = 20
_MINI_BOX_MIN_H = 5
_MINI_CARD_MAX_H = 7
_MINI_CARD_HINT_H = 6
_MINI_CARD_FULL_H = 7
_MINI_INNER_PAD_X = 4
_MINI_CMD_OFFSET = 4
_MINI_BADGE_GAP = 5
_MINI_ROW_STAGE = 2
_MINI_ROW_BAR = 3
_MINI_ROW_STATS = 4
_MINI_ROW_HINT = 5
_MINI_UNBOXED_BAR_H = 2
_MINI_UNBOXED_HINT_H = 3
_MINI_PCT_SCALE = 100
_SECONDS_PER_MINUTE = 60


class _AltStderrCapture:
    """Thread-safe bounded stderr buffer active while the alternate screen is open."""

    closed: bool = False

    def __init__(self, raw: IO[str], *, max_lines: int = _STDERR_CAPTURE_MAX_LINES) -> None:
        self._raw = raw
        self._lock = threading.Lock()
        self._lines: deque[str] = deque(maxlen=max_lines)
        self._partial = ""

    @property
    def encoding(self) -> str:
        raw_enc = getattr(self._raw, "encoding", None)
        return raw_enc if isinstance(raw_enc, str) and raw_enc else "utf-8"

    @property
    def errors(self) -> str | None:
        raw_err = getattr(self._raw, "errors", None)
        return raw_err if isinstance(raw_err, str) else None

    def isatty(self) -> bool:
        return bool(self._raw.isatty())

    def fileno(self) -> int:
        return self._raw.fileno()

    def writable(self) -> bool:
        return True

    def readable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return False

    def write(self, s: str, /) -> int:
        if not s:
            return 0
        with self._lock:
            combined = self._partial + s
            parts = combined.splitlines(keepends=True)
            if parts and not parts[-1].endswith(("\n", "\r")):
                tail = parts.pop()
                self._partial = tail[-_STDERR_PARTIAL_MAX_CHARS:]
            else:
                self._partial = ""
            for line in parts:
                self._lines.append(line)
        return len(s)

    def writelines(self, lines: Iterable[str], /) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        return

    def drain(self) -> list[str]:
        with self._lock:
            lines = list(self._lines)
            if self._partial:
                lines.append(self._partial)
            self._lines.clear()
            self._partial = ""
            return lines


def _iter_logging_handlers() -> list[logging.Handler]:
    handlers: list[logging.Handler] = list(logging.getLogger().handlers)
    for candidate in list(logging.Logger.manager.loggerDict.values()):
        if isinstance(candidate, logging.Logger):
            handlers.extend(candidate.handlers)
    return handlers


def _is_mutable_stream_handler(handler: logging.Handler) -> bool:
    handler_cls: type[object] = type(handler)
    if isinstance(getattr(handler_cls, "stream", None), property):
        return False
    return isinstance(handler, logging.StreamHandler)


@dataclass(frozen=True, slots=True)
class _MiniMetrics:
    stage_name: str
    count_label: str
    clock: str
    frac: float
    has_total: bool
    stages_done: int
    stages_total: int


def _mini_metrics(state: LiveDeckState) -> _MiniMetrics:
    active = next((st for st in state.stages if st.name == state.active_stage), None)
    if active is None and state.stages:
        active = state.stages[-1]
    stage_name = active.name if active is not None else (state.active_stage or "starting")
    done = active.done if active is not None else 0
    total = active.total if active is not None else 0
    frac = cv.clamp((done / total) if total > 0 else (1.0 if active is not None and active.finished else 0.0))
    elapsed = max(0, int(state.now - state.started_at))
    mins, secs = divmod(elapsed, _SECONDS_PER_MINUTE)
    clock = f"{mins:02d}:{secs:02d}"
    pct = f" {round(frac * _MINI_PCT_SCALE):3d}%" if total > 0 else ""
    count_label = f"{done}/{total}{pct}" if total > 0 else f"{done}"
    stages_done = sum(1 for st in state.stages if st.finished)
    return _MiniMetrics(
        stage_name=stage_name,
        count_label=count_label,
        clock=clock,
        frac=frac,
        has_total=total > 0,
        stages_done=stages_done,
        stages_total=len(state.stages),
    )


def _draw_mini_bar(scr: cv.DeckCanvas, col: int, row: int, width: int, metrics: _MiniMetrics) -> None:
    bar_w = max(1, width)
    filled = round(bar_w * metrics.frac) if metrics.has_total else (bar_w if metrics.frac >= 1.0 else 0)
    if filled > 0:
        scr.put(col, row, "━" * filled, pal.NEON, pal.KEEP)
    rem = bar_w - filled
    if rem > 0:
        scr.put(col + filled, row, "─" * rem, pal.LINE, pal.KEEP)


def _render_mini_fallback(state: LiveDeckState, cols: int, rows: int) -> cv.DeckCanvas:
    w, h = max(1, cols), max(1, rows)
    scr = cv.DeckCanvas(w, h, fill_bg=pal.BG)
    metrics = _mini_metrics(state)
    hint = f"Resize >= {LIVE_MIN_W}x{LIVE_HEIGHT} (full {CASSETTE_MIN_W}x{CASSETTE_MIN_H})"
    if w >= _MINI_BOX_MIN_W and h >= _MINI_BOX_MIN_H:
        card_w = min(w, max(_MINI_BOX_MIN_W, w - 2))
        card_h = min(h, _MINI_CARD_MAX_H)
        cx = (w - card_w) // 2
        cy = (h - card_h) // 2
        scr.box(cx, cy, card_w, card_h, border=pal.BORDER, bg=pal.DEEP)
        ix = cx + 2
        iw = max(1, card_w - _MINI_INNER_PAD_X)
        right_edge = ix + iw
        scr.put(ix, cy + 1, "C2M", pal.NEON, pal.DEEP, bold=True)
        cmd_room = iw - _MINI_BADGE_GAP - len(metrics.clock)
        if cmd_room > 0:
            scr.put(ix + _MINI_CMD_OFFSET, cy + 1, cv.fit(state.command, cmd_room), pal.ICE, pal.DEEP)
        scr.rput(right_edge, cy + 1, metrics.clock, pal.CYAN, pal.DEEP)

        stage_room = max(1, iw - len(metrics.count_label) - 1)
        stage_text = cv.fit(metrics.stage_name.upper(), stage_room)
        scr.put(ix, cy + _MINI_ROW_STAGE, stage_text, pal.GOLD, pal.DEEP, bold=True)
        scr.rput(right_edge, cy + _MINI_ROW_STAGE, cv.fit(metrics.count_label, iw), pal.BODY, pal.DEEP)
        _draw_mini_bar(scr, ix, cy + _MINI_ROW_BAR, iw, metrics)

        if card_h >= _MINI_CARD_FULL_H:
            stats = f"stages {metrics.stages_done}/{metrics.stages_total}"
            scr.put(ix, cy + _MINI_ROW_STATS, cv.fit(stats, iw), pal.DIM, pal.DEEP)
            scr.put(ix, cy + _MINI_ROW_HINT, cv.fit(hint, iw), pal.DIM, pal.DEEP)
        elif card_h >= _MINI_CARD_HINT_H:
            scr.put(ix, cy + _MINI_ROW_STATS, cv.fit(hint, iw), pal.DIM, pal.DEEP)
        return scr

    summary = f"C2M {metrics.stage_name} {metrics.count_label} {metrics.clock}"
    scr.put(0, 0, cv.fit(summary, w), pal.ICE, pal.BG, bold=True)
    if h >= _MINI_UNBOXED_BAR_H:
        _draw_mini_bar(scr, 0, 1, w, metrics)
    if h >= _MINI_UNBOXED_HINT_H:
        scr.put(0, 2, cv.fit(hint, w), pal.DIM, pal.BG)
    return scr


@dataclass(frozen=True, slots=True)
class BrowseRequest:
    """Lazy per-page browser specification for Act 4 handoff after a settled Cassette run."""

    load_ids: Callable[[str], Sequence[str]]
    load_snapshot: Callable[[str], DeckSnapshot]
    render_page: Callable[[DeckSnapshot, int, int], bytes | None] | None = None
    render_crop: Callable[[DeckSnapshot, int, int], bytes | None] | None = None
    initial_id: str | None = None
    inline_images: bool | None = None
    on_inspect: Callable[[DeckSnapshot], str | None] | None = None
    load_verify: PostVerifyFactory | None = None


@dataclass(frozen=True, slots=True)
class SessionConfig:
    """Configuration governing one Four-Act `CassetteSession` lifecycle."""

    command: str = "c2m pipeline"
    workspace_root: Path | None = None
    input_paths: Sequence[Path] = ()
    profile: str = ""
    sandbox: bool = True
    post_show: PostShowFactory | None = None
    post_verify: PostVerifyFactory | None = None
    skip_opening: bool = False
    env: Mapping[str, str] | None = None


def can_cassette_deck(
    console: Console,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return whether `render.progress()` should launch the fullscreen Four-Act Cassette Deck."""
    source = os.environ if env is None else env
    mode = deck_mode(source)
    if mode in ("off", "plain", "static", "compact"):
        return False
    if not console.is_terminal or console.is_dumb_terminal:
        return False
    if source.get("CI") and mode not in ("cassette", "live"):
        return False
    if "utf" not in (console.encoding or "").lower():
        return False
    width, height = viewport_size(console)
    return width >= CASSETTE_MIN_W and height >= CASSETTE_MIN_H


def _cassette_canvas_size(cols: int, rows: int) -> tuple[int, int]:
    return (
        max(CASSETTE_MIN_W, min(CASSETTE_FULL_W, cols)),
        max(CASSETTE_MIN_H, min(CASSETTE_FULL_H, rows)),
    )


def _should_skip_opening(config: SessionConfig) -> bool:
    if config.skip_opening:
        return True
    source = os.environ if config.env is None else config.env
    return source.get(_OPENING_ENV, "").strip().lower() == "off"


def _resolve_initial_id(req: BrowseRequest) -> str | None:
    if req.initial_id:
        return req.initial_id
    for table in _FALLBACK_TABLES:
        ids = tuple(req.load_ids(table))
        if ids:
            return ids[0]
    return None


def _build_media_loader(req: BrowseRequest) -> MediaLoader | None:
    if req.render_page is None and req.render_crop is None:
        return None
    render_page = req.render_page
    render_crop = req.render_crop

    def _load(snap: DeckSnapshot, kind: Literal["page", "crop"], max_w: int, max_h: int) -> bytes | None:
        if kind == "page":
            return None if render_page is None else render_page(snap, max_w, max_h)
        return None if render_crop is None else render_crop(snap, max_w, max_h)

    return _load


def _cassette_activity(state: CassetteState) -> float:
    if state.mode == "standby":
        return _ACT_STANDBY
    if state.mode == "done":
        return _ACT_DONE
    rate_u = cv.clamp(state.recent_rate / _FFT_RATE_NORM)
    return cv.clamp(_ACT_BASE + _ACT_RATE_SPAN * rate_u, _ACT_MIN, 1.0)


def _materialize_browse_request(
    raw: BrowseRequest | TerminalBrowseRequest,
    console: Console,
    *,
    default_verify: PostVerifyFactory | None = None,
) -> TerminalBrowseRequest | None:
    if isinstance(raw, TerminalBrowseRequest):
        load_verify = raw.load_verify if raw.load_verify is not None else default_verify
        return replace(raw, console=console, still=False, load_verify=load_verify)
    target_id = _resolve_initial_id(raw)
    if target_id is None:
        return None
    snapshot = raw.load_snapshot(target_id)
    row_ids = tuple(raw.load_ids(snapshot.table))
    if not row_ids:
        row_ids = (snapshot.row_full or snapshot.row_id,)
    load_verify = raw.load_verify if raw.load_verify is not None else default_verify
    return TerminalBrowseRequest(
        snapshot=snapshot,
        console=console,
        row_ids=row_ids,
        load_snapshot=raw.load_snapshot,
        still=False,
        images=raw.inline_images,
        media=_build_media_loader(raw),
        on_inspect=raw.on_inspect,
        load_verify=load_verify,
    )


def _write_fd_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    while written < len(view):
        written += os.write(fd, view[written:])


def _write_stream_safe(stream: IO[str], payload: str, *, prefer_fd: bool = False) -> None:
    if not payload:
        return
    if prefer_fd:
        try:
            fd = stream.fileno()
        except (AttributeError, OSError, ValueError):
            fd = -1
        if fd >= 0:
            with suppress(OSError):
                _write_fd_all(fd, payload.encode("utf-8"))
            return
    try:
        stream.write(payload)
        stream.flush()
    except RuntimeError:
        with suppress(AttributeError, OSError, ValueError):
            _write_fd_all(stream.fileno(), payload.encode("utf-8"))
    except OSError:
        return


class CassetteSession:
    """Context manager driving Acts 1-4 inside one alternate screen without mutating stdin during runs."""

    def __init__(self, console: Console, config: SessionConfig | None = None) -> None:
        """Initialize the fullscreen Cassette Deck session on `console`."""
        cfg = config or SessionConfig()
        self._console = console
        self._raw_stream: IO[str] = console.file
        self._config = cfg
        self._env = cfg.env
        self._proto: InlineProtocol = inline_protocol(cfg.env)
        self._use_inline = self._proto != "none"
        self._reel_style: ReelStyle = reel_style(cfg.env)
        self._pen = cv.pen_for(console)
        self._rta = RtaFftState(initial_mode="standby")
        self._tracker = CassetteTracker(
            command=cfg.command,
            profile=cfg.profile,
            workspace_root=cfg.workspace_root,
            input_paths=cfg.input_paths,
            sandbox=cfg.sandbox,
        )

        self._draw_lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._render_thread: threading.Thread | None = None
        self._alt_entered = False
        self._mode_kind: _ModeKind = "none"
        self._geom: _Geom | None = None
        self._shown: cv.DeckCanvas | None = None
        self._last_cassette_canvas: cv.DeckCanvas | None = None
        self._placed_image_key: _ImageKey | None = None
        self._used_kitty_graphics = False
        self._saved_signals: dict[signal.Signals, _SignalHandler] = {}
        self._handling_term_signal = False
        self._stderr_capture: _AltStderrCapture | None = None
        self._saved_stderr: IO[str] | None = None
        self._redirected_log_handlers: list[tuple[logging.StreamHandler[IO[str]], IO[str]]] = []

    @property
    def tracker(self) -> CassetteTracker:
        """Return the active dual-protocol `CassetteTracker` (`ProgressCallback` + `StageEventSink`)."""
        return self._tracker

    def __enter__(self) -> CassetteTracker:
        """Enter alternate screen, play Acts 1-2, and start the Act 3 live 20fps render loop."""
        self._enter_alt_screen()
        try:
            self._install_signals()
            self._install_stderr_capture()
            opening_canvas, banner_rect, opening_geom = self._run_act1()
            self._run_act2(opening_canvas, banner_rect, opening_geom)
            self._start_act3()
        except BaseException:
            self.close()
            raise
        return self._tracker

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        _exc_tb: TracebackType | None,
    ) -> Literal[False]:
        """Settle Act 3, optionally hand off to Act 4 in the same alt screen, and restore the terminal."""
        try:
            self._stop_render_thread()
            if exc_type is not None:
                if not issubclass(exc_type, KeyboardInterrupt):
                    detail = str(exc_val) if exc_val is not None else exc_type.__name__
                    self._tracker.mark_failed(detail or exc_type.__name__)
                return False
            self._finish_clean_exit()
        finally:
            self.close()
        return False

    def close(self) -> None:
        """Stop background threads, clear Kitty images, exit alternate screen, and restore the TTY."""
        self._stop_evt.set()
        try:
            try:
                self._stop_render_thread()
            finally:
                self._tracker.stop_polling(timeout=_JOIN_TIMEOUT_S)
        finally:
            try:
                self._teardown_alt_screen()
            finally:
                try:
                    self._restore_signals()
                finally:
                    self._restore_stderr_and_replay()

    def _teardown_alt_screen(self) -> None:
        acquired = self._draw_lock.acquire(timeout=_CLOSE_LOCK_TIMEOUT_S)
        try:
            if not self._alt_entered:
                return
            self._alt_entered = False
            seq = ""
            if self._used_kitty_graphics or self._placed_image_key is not None:
                seq += clear_kitty()
                self._placed_image_key = None
                self._used_kitty_graphics = False
            seq += f"{tty_io.ALT_EXIT}{tty_io.RESTORE_TTY}"
            _write_stream_safe(self._raw_stream, seq, prefer_fd=self._handling_term_signal)
        finally:
            if acquired:
                self._draw_lock.release()

    def _install_signals(self) -> None:
        if threading.current_thread() is not threading.main_thread() or self._saved_signals:
            return
        saved: dict[signal.Signals, _SignalHandler] = {}
        for sig in _TERM_SIGNALS:
            saved[sig] = signal.signal(sig, self._handle_term_signal)
        self._saved_signals = saved

    def _restore_signals(self) -> None:
        if not self._saved_signals:
            return
        saved = self._saved_signals
        self._saved_signals = {}
        if threading.current_thread() is not threading.main_thread():
            return
        for sig, handler in saved.items():
            signal.signal(sig, signal.SIG_DFL if handler is None else handler)

    def _handle_term_signal(self, signum: int, _frame: FrameType | None) -> None:
        if self._handling_term_signal:
            return
        self._handling_term_signal = True
        try:
            self.close()
        finally:
            self._restore_signals()
        signal.raise_signal(signum)

    def _install_stderr_capture(self) -> None:
        if not self._alt_entered or self._stderr_capture is not None:
            return
        raw = self._raw_stream
        if raw is not sys.stderr:
            return
        capture = _AltStderrCapture(raw)
        self._stderr_capture = capture
        self._saved_stderr = sys.stderr
        sys.stderr = cast("IO[str]", capture)
        redirected: list[tuple[logging.StreamHandler[IO[str]], IO[str]]] = []
        for handler in _iter_logging_handlers():
            if _is_mutable_stream_handler(handler):
                stream_handler = cast("logging.StreamHandler[IO[str]]", handler)
                if stream_handler.stream is raw:
                    stream_handler.setStream(cast("IO[str]", capture))
                    redirected.append((stream_handler, raw))
        self._redirected_log_handlers = redirected

    def _restore_stderr_and_replay(self) -> None:
        capture = self._stderr_capture
        saved = self._saved_stderr
        redirected = self._redirected_log_handlers
        self._stderr_capture = None
        self._saved_stderr = None
        self._redirected_log_handlers = []
        if capture is None:
            return
        capture_io = cast("IO[str]", capture)
        restore_target = saved if saved is not None else self._raw_stream
        for handler, prev_stream in redirected:
            if handler.stream is capture_io:
                with suppress(OSError, ValueError):
                    handler.setStream(prev_stream)
        for handler in _iter_logging_handlers():
            if _is_mutable_stream_handler(handler):
                stream_handler = cast("logging.StreamHandler[IO[str]]", handler)
                if stream_handler.stream is capture_io:
                    with suppress(OSError, ValueError):
                        stream_handler.setStream(restore_target)
        if saved is not None and sys.stderr is capture_io:
            sys.stderr = saved
        lines = capture.drain()
        if lines:
            payload = "".join(lines)
            if not payload.endswith("\n"):
                payload += "\n"
            _write_stream_safe(self._raw_stream, payload, prefer_fd=self._handling_term_signal)

    def _browse_console(self) -> Console:
        if self._console.file is self._raw_stream:
            return self._console
        return Console(
            file=self._raw_stream,
            color_system=cast(
                "Literal['auto', 'standard', '256', 'truecolor', 'windows'] | None",
                self._console.color_system,
            ),
            force_terminal=self._console.is_terminal,
            no_color=self._console.no_color,
            soft_wrap=True,
            emoji=False,
        )

    def _enter_alt_screen(self) -> None:
        with self._draw_lock, suppress(OSError):
            out = self._console.file
            self._raw_stream = out
            out.write(f"{tty_io.ALT_ENTER}{tty_io.HIDE_CURSOR}")
            out.flush()
            self._alt_entered = True

    def _build_boot_state(self) -> BootScreenState:
        snap = self._tracker.snapshot(inline_images=self._use_inline, reel_style=self._reel_style)
        checks = default_boot_checks(
            BootRuntimeInfo(
                sandbox=self._config.sandbox,
                read_model=snap.read_model,
                gen_model=snap.gen_model,
                judge_model=snap.judge_model,
                workspace_label=snap.workspace_label,
                profile=snap.profile,
                signer_fp=snap.signer_fp,
            )
        )
        n_docs = len(snap.docs) or len(self._config.input_paths)
        doc_part = f"{n_docs} inputs · " if n_docs > 0 else ""
        tape_note = f"spooling manifest · {doc_part}arming deck"
        return BootScreenState(
            command=self._config.command,
            checks=checks,
            tape_note=tape_note,
        )

    def _run_act1(self) -> tuple[cv.DeckCanvas | None, Rect | None, _Geom | None]:
        if _should_skip_opening(self._config):
            return None, None, None
        cols, rows = viewport_size(self._console)
        if cols < CASSETTE_MIN_W or rows < CASSETTE_MIN_H:
            return None, None, None
        w, h = _cassette_canvas_size(cols, rows)
        row_off, col_off = alt_offsets(cols, rows, w, h)
        geom: _Geom = (cols, rows, w, h, row_off, col_off)

        opening_sc = opening_scene.scene(
            opening_scene.Layout.FULL, time.time_ns(), caption=self._config.command
        )
        boot_state = self._build_boot_state()

        began = due = time.monotonic()
        prev: cv.DeckCanvas | None = None
        while True:
            cur_cols, cur_rows = viewport_size(self._console)
            if (cur_cols, cur_rows) != (cols, rows):
                return None, None, None
            elapsed = time.monotonic() - began
            last = ACT1_DURATION <= 0.0 or elapsed >= ACT1_DURATION
            progress = 1.0 if last else cv.clamp(elapsed / ACT1_DURATION)
            at = (
                None
                if last or progress >= _ACT1_BANNER_LOCK_FRAC
                else (progress / _ACT1_BANNER_LOCK_FRAC) * opening_sc.end
            )
            picture = opening_scene.frame(opening_sc, at)
            canvas, banner_rect = render_opening_boot(
                picture,
                boot_state,
                width=w,
                height=h,
                progress=progress,
            )
            self._write_abs_frame(prev, canvas, row_offset=row_off, col_offset=col_off)
            prev = canvas
            if last:
                return canvas, banner_rect, geom
            due = max(due + _ACT1_TICK, time.monotonic() - _ACT1_TICK)
            wait = due - time.monotonic()
            if wait > 0.0:
                time.sleep(wait)

    def _run_act2(
        self,
        opening_canvas: cv.DeckCanvas | None,
        banner_rect: Rect | None,
        opening_geom: _Geom | None,
    ) -> None:
        cols, rows = viewport_size(self._console)
        if cols < CASSETTE_MIN_W or rows < CASSETTE_MIN_H:
            self._paint_live_tick()
            return
        w, h = _cassette_canvas_size(cols, rows)
        row_off, col_off = alt_offsets(cols, rows, w, h)
        geom: _Geom = (cols, rows, w, h, row_off, col_off)

        state = self._tracker.snapshot(inline_images=self._use_inline, reel_style=self._reel_style)
        fft_snap = self._rta.step(state.now, mode=state.mode, activity=_cassette_activity(state))
        target = render_cassette(replace(state, fft_snapshot=fft_snap), width=w, height=h)

        if opening_canvas is None or banner_rect is None or opening_geom != geom or ACT2_DURATION <= 0.0:
            with self._draw_lock:
                self._write_clear_locked()
                self._write_abs_frame_locked(None, target, row_offset=row_off, col_offset=col_off)
                self._mode_kind = "cassette"
                self._geom = geom
                self._shown = target
                self._last_cassette_canvas = target
            return

        plan = opening_to_cassette_plan(w, h, banner_rect=banner_rect)
        began = due = time.monotonic()
        prev: cv.DeckCanvas = opening_canvas
        while True:
            cur_cols, cur_rows = viewport_size(self._console)
            if (cur_cols, cur_rows) != (cols, rows):
                self._paint_live_tick()
                return
            elapsed = time.monotonic() - began
            last = elapsed >= ACT2_DURATION
            progress = 1.0 if last else elapsed / ACT2_DURATION
            frame = target if last else run_transition(opening_canvas, target, progress, plan, ltr=True)
            self._write_abs_frame(prev, frame, row_offset=row_off, col_offset=col_off)
            prev = frame
            if last:
                break
            due = max(due + _ACT2_TICK, time.monotonic() - _ACT2_TICK)
            wait = due - time.monotonic()
            if wait > 0.0:
                time.sleep(wait)

        with self._draw_lock:
            self._mode_kind = "cassette"
            self._geom = geom
            self._shown = prev
            self._last_cassette_canvas = prev

    def _start_act3(self) -> None:
        self._tracker.start_polling(inline_images=self._use_inline)
        self._stop_evt.clear()
        worker = threading.Thread(target=self._render_loop, name="c2m-cassette-render", daemon=True)
        self._render_thread = worker
        worker.start()

    def _stop_render_thread(self) -> None:
        self._stop_evt.set()
        worker = self._render_thread
        self._render_thread = None
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=_JOIN_TIMEOUT_S)

    def _render_loop(self) -> None:
        tick = _LIVE_TICK
        while not self._stop_evt.wait(tick):
            mode = self._paint_live_tick()
            tick = _FLIP_TICK if mode == "flip" else _LIVE_TICK

    def _paint_live_tick(self) -> TransportMode | None:
        with self._draw_lock:
            if not self._alt_entered:
                return None
            cols, rows = viewport_size(self._console)
            if cols >= CASSETTE_MIN_W and rows >= CASSETTE_MIN_H:
                return self._paint_cassette_locked(cols, rows)
            if cols >= LIVE_MIN_W and rows >= LIVE_HEIGHT:
                self._paint_compact_locked(cols, rows)
            else:
                self._paint_mini_locked(cols, rows)
            return None

    def _paint_cassette_locked(self, cols: int, rows: int) -> TransportMode:
        w, h = _cassette_canvas_size(cols, rows)
        row_off, col_off = alt_offsets(cols, rows, w, h)
        geom: _Geom = (cols, rows, w, h, row_off, col_off)
        if self._mode_kind != "cassette" or self._geom != geom:
            self._clear_live_image_locked()
            self._write_clear_locked()
            self._shown = None
            self._mode_kind = "cassette"
            self._geom = geom
        state = self._tracker.snapshot(inline_images=self._use_inline, reel_style=self._reel_style)
        fft_snap = self._rta.step(state.now, mode=state.mode, activity=_cassette_activity(state))
        picture = render_cassette(replace(state, fft_snapshot=fft_snap), width=w, height=h)
        self._write_abs_frame_locked(self._shown, picture, row_offset=row_off, col_offset=col_off)
        self._sync_live_page_image_locked(picture, state, row_offset=row_off, col_offset=col_off)
        self._shown = picture
        self._last_cassette_canvas = picture
        return state.mode

    def _paint_compact_locked(self, cols: int, rows: int) -> None:
        picture = render_live(self._tracker.live_state(), width=cols)
        row_off, col_off = alt_offsets(cols, rows, picture.width, picture.height)
        geom: _Geom = (cols, rows, picture.width, picture.height, row_off, col_off)
        if self._mode_kind != "compact" or self._geom != geom:
            self._clear_live_image_locked()
            self._write_clear_locked()
            self._shown = None
            self._mode_kind = "compact"
            self._geom = geom
        self._write_abs_frame_locked(self._shown, picture, row_offset=row_off, col_offset=col_off)
        self._shown = picture

    def _paint_mini_locked(self, cols: int, rows: int) -> None:
        picture = _render_mini_fallback(self._tracker.live_state(), cols, rows)
        geom: _Geom = (cols, rows, picture.width, picture.height, 1, 1)
        if self._mode_kind != "mini" or self._geom != geom:
            self._clear_live_image_locked()
            self._write_clear_locked()
            self._shown = None
            self._mode_kind = "mini"
            self._geom = geom
        self._write_abs_frame_locked(self._shown, picture, row_offset=1, col_offset=1)
        self._shown = picture

    def _sync_live_page_image_locked(
        self,
        picture: cv.DeckCanvas,
        state: CassetteState,
        *,
        row_offset: int,
        col_offset: int,
    ) -> None:
        slot = next((item for item in picture.slots if item.kind == "page"), None)
        lp = state.live_page
        snap = lp.snapshot if lp is not None else None
        if not self._use_inline or slot is None or lp is None or snap is None:
            self._clear_live_image_locked()
            return
        px_w = slot.width * _CELL_PX_W
        px_h = slot.height * _CELL_PX_H
        self._tracker.set_live_page_target_px(px_w, px_h)
        abs_row = row_offset + slot.row
        abs_col = col_offset + slot.col
        img_key: _ImageKey = (
            snap.doc_sha256,
            snap.page_no,
            snap.row_id,
            lp.active_ids,
            abs_row,
            abs_col,
            slot.width,
            slot.height,
        )
        if img_key == self._placed_image_key:
            return
        png = self._tracker.live_page_png(px_w, px_h)
        if not png:
            self._clear_live_image_locked()
            return
        seq = (
            encode_kitty(png, cols=slot.width, rows=slot.height, image_id=_LIVE_PAGE_IMAGE_ID)
            if self._proto == "kitty"
            else encode_iterm2(png, cols=slot.width, rows=slot.height)
        )
        if not seq:
            return
        out = self._raw_stream
        with suppress(OSError):
            if self._proto == "kitty" and self._placed_image_key is not None:
                out.write(clear_kitty())
            out.write(f"\x1b[{abs_row};{abs_col}H{seq}")
            out.flush()
            self._placed_image_key = img_key
            if self._proto == "kitty":
                self._used_kitty_graphics = True

    def _clear_live_image_locked(self) -> None:
        if self._placed_image_key is None:
            return
        self._placed_image_key = None
        if self._proto == "kitty":
            with suppress(OSError):
                out = self._raw_stream
                out.write(clear_kitty())
                out.flush()

    def _write_clear_locked(self) -> None:
        with suppress(OSError):
            self._raw_stream.write(tty_io.CLEAR_SCREEN)

    def _write_abs_frame(
        self,
        old: cv.DeckCanvas | None,
        new: cv.DeckCanvas,
        *,
        row_offset: int,
        col_offset: int,
    ) -> None:
        with self._draw_lock:
            self._write_abs_frame_locked(old, new, row_offset=row_offset, col_offset=col_offset)

    def _write_abs_frame_locked(
        self,
        old: cv.DeckCanvas | None,
        new: cv.DeckCanvas,
        *,
        row_offset: int,
        col_offset: int,
    ) -> None:
        diff = cv.strokes_abs(old, new, self._pen, row_offset=row_offset, col_offset=col_offset)
        if not diff:
            return
        with suppress(OSError):
            out = self._raw_stream
            out.write(f"{tty_io.HOLD}{diff}{tty_io.RELEASE}")
            out.flush()

    def _finish_clean_exit(self) -> None:
        snap = self._tracker.snapshot(inline_images=self._use_inline, reel_style=self._reel_style)
        if snap.mode in ("stopping", "error"):
            return
        self._tracker.stop_polling(timeout=_JOIN_TIMEOUT_S)
        if snap.mode != "done":
            self._tracker.mark_settled()
        self._paint_live_tick()
        self._maybe_run_act4()

    def _wait_for_settled_action(
        self,
        console: Console,
        *,
        can_inspect: bool = True,
        can_verify: bool = False,
    ) -> Literal["inspect", "verify", "quit"]:
        keys = keys_fd()
        if keys is None:
            return "quit"
        last_size = viewport_size(console)
        try:
            with tty_io.held_signals() as caught, tty_io.cbreak_keys(keys):
                try:
                    while not any(sig != tty_io.RESIZED for sig in caught):
                        cur_size = viewport_size(console)
                        if tty_io.RESIZED in caught or cur_size != last_size:
                            caught[:] = [sig for sig in caught if sig != tty_io.RESIZED]
                            last_size = cur_size
                            self._paint_live_tick()
                        key = read_key(keys, timeout=_SETTLE_KEY_TIMEOUT_S)
                        if key is None:
                            continue
                        if can_inspect and key in _INSPECT_KEYS:
                            return "inspect"
                        if can_verify and key in _VERIFY_KEYS:
                            return "verify"
                        if key == KEY_EOF or key in _SETTLED_QUIT_KEYS:
                            return "quit"
                finally:
                    caught[:] = [sig for sig in caught if sig != signal.SIGINT]
        except (OSError, termios.error):
            return "quit"
        return "quit"

    def _repaint_settled_cassette(self) -> None:
        with self._draw_lock:
            self._shown = None
            self._placed_image_key = None
            self._write_clear_locked()
        self._paint_live_tick()

    def _prepare_post_actions(
        self,
        browse_console: Console,
    ) -> tuple[TerminalBrowseRequest | None, PostVerifyFactory | None]:
        raw_req = self._config.post_show() if self._config.post_show is not None else None
        term_req = (
            _materialize_browse_request(raw_req, browse_console, default_verify=self._config.post_verify)
            if raw_req is not None
            else None
        )
        raw_verify = self._config.post_verify or (term_req.load_verify if term_req is not None else None)
        cached_verify: list[VerifyState | None] = []

        def _cached_loader() -> VerifyState | None:
            if raw_verify is None:
                return None
            if not cached_verify:
                cached_verify.append(raw_verify())
            return cached_verify[0]

        snap = self._tracker.snapshot(inline_images=self._use_inline, reel_style=self._reel_style)
        verify_loader: PostVerifyFactory | None = None
        if raw_verify is not None and (snap.can_verify_export or _cached_loader() is not None):
            verify_loader = _cached_loader
        if term_req is not None:
            term_req = replace(term_req, load_verify=verify_loader)
        return term_req, verify_loader

    def _run_settled_show(
        self,
        term_req: TerminalBrowseRequest,
        *,
        from_cassette: bool,
        transition_shown: bool,
    ) -> tuple[Literal["quit", "back"], bool]:
        if from_cassette:
            with self._draw_lock:
                self._clear_live_image_locked()
                initial_canvas = self._last_cassette_canvas if self._mode_kind == "cassette" else None
        else:
            with self._draw_lock:
                self._write_clear_locked()
            initial_canvas = None
        transition: InitialTransition = (
            "cassette" if from_cassette and not transition_shown and initial_canvas is not None else "none"
        )
        next_shown = transition_shown or transition == "cassette"
        outcome = browse_show(
            term_req,
            env=self._env,
            initial_canvas=initial_canvas,
            initial_transition=transition,
            alt_screen=True,
            allow_back=True,
        )
        return outcome, next_shown

    def _run_settled_verify(
        self,
        browse_console: Console,
        load_verify: PostVerifyFactory,
        *,
        allow_show: bool,
    ) -> Literal["quit", "back", "show"] | None:
        verify_state = load_verify()
        if verify_state is None:
            return None
        with self._draw_lock:
            self._clear_live_image_locked()
            initial_canvas = self._last_cassette_canvas if self._mode_kind == "cassette" else None
        return browse_verify(
            replace(
                verify_state,
                interactive=True,
                can_return_to_cassette=True,
                can_return_to_show=allow_show,
            ),
            browse_console,
            env=self._env,
            initial_canvas=initial_canvas,
            alt_screen=True,
            allow_back=True,
            allow_show=allow_show,
            source="cassette",
        )

    def _maybe_run_act4(self) -> None:
        if self._config.post_show is None and self._config.post_verify is None:
            return
        browse_console = self._browse_console()
        if not can_browse_interactive(browse_console, env=self._env):
            return
        with suppress(KeyboardInterrupt):
            term_req, load_verify = self._prepare_post_actions(browse_console)
            if term_req is None and load_verify is None:
                return
            snap = self._tracker.snapshot(inline_images=self._use_inline, reel_style=self._reel_style)
            want_show = term_req is not None
            want_verify = load_verify is not None
            if (want_show and not snap.can_show_rows) or (want_verify and not snap.can_verify_export):
                self._tracker.mark_settled(
                    export_id=snap.export_id,
                    can_show_rows=want_show or snap.can_show_rows,
                    can_verify_export=want_verify or snap.can_verify_export,
                )
                self._paint_live_tick()
            self._run_settled_loop(browse_console, term_req, load_verify)

    def _run_settled_loop(
        self,
        browse_console: Console,
        term_req: TerminalBrowseRequest | None,
        load_verify: PostVerifyFactory | None,
    ) -> None:
        transition_shown = False
        next_view: Literal["cassette", "show", "verify"] = "cassette"
        from_cassette = True
        while True:
            if next_view == "cassette":
                action = self._wait_for_settled_action(
                    browse_console,
                    can_inspect=term_req is not None,
                    can_verify=load_verify is not None,
                )
                if action == "quit":
                    return
                from_cassette = True
                next_view = "show" if action == "inspect" else "verify"
            elif next_view == "show" and term_req is not None:
                outcome, transition_shown = self._run_settled_show(
                    term_req,
                    from_cassette=from_cassette,
                    transition_shown=transition_shown,
                )
                if outcome != "back":
                    return
                self._repaint_settled_cassette()
                next_view = "cassette"
            else:
                v_outcome = (
                    self._run_settled_verify(browse_console, load_verify, allow_show=term_req is not None)
                    if load_verify is not None
                    else None
                )
                if v_outcome == "quit":
                    return
                if v_outcome == "show" and term_req is not None:
                    from_cassette = False
                    next_view = "show"
                else:
                    if v_outcome == "back":
                        self._repaint_settled_cassette()
                    next_view = "cassette"


@contextmanager
def cassette_progress(  # noqa: PLR0913
    console: Console,
    *,
    command: str = "c2m pipeline",
    workspace_root: Path | None = None,
    input_paths: Sequence[Path] = (),
    profile: str = "",
    sandbox: bool = True,
    post_show: PostShowFactory | None = None,
    post_verify: PostVerifyFactory | None = None,
    skip_opening: bool = False,
    env: Mapping[str, str] | None = None,
) -> Generator[CassetteTracker]:
    """Run the fullscreen Four-Act Cassette Signal Deck session around a pipeline command."""
    config = SessionConfig(
        command=command,
        workspace_root=workspace_root,
        input_paths=input_paths,
        profile=profile,
        sandbox=sandbox,
        post_show=post_show,
        post_verify=post_verify,
        skip_opening=skip_opening,
        env=env,
    )
    with CassetteSession(console, config) as tracker:
        yield tracker


__all__ = [
    "ACT1_DURATION",
    "ACT2_DURATION",
    "SETTLE_HOLD_DURATION",
    "BrowseRequest",
    "CassetteSession",
    "PostShowFactory",
    "PostVerifyFactory",
    "SessionConfig",
    "can_cassette_deck",
    "cassette_progress",
]
