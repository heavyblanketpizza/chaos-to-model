"""TTY driver, inline graphics placement, interactive browser, and live progress loop for Signal Deck."""

from __future__ import annotations

import os
import termios
import threading
import time
from collections import deque
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from typing import IO, TYPE_CHECKING, Literal

from chaos_to_model.adapters.deck_media import clear_kitty, encode_iterm2, encode_kitty
from chaos_to_model.cli import _tty as tty_io
from chaos_to_model.cli.deck import canvas as cv
from chaos_to_model.cli.deck._layout import build_layout
from chaos_to_model.cli.deck.live_scene import (
    LIVE_HEIGHT,
    LIVE_MIN_H,
    LIVE_MIN_W,
    LiveDeckState,
    LiveStageState,
    render_live,
)
from chaos_to_model.cli.deck.show_scene import (
    FULL_MIN_H,
    FULL_MIN_W,
    NARROW_MIN_H,
    NARROW_MIN_W,
    RenderOptions,
    render_show,
)
from chaos_to_model.cli.deck.transition import (
    BROWSE_CASCADE_DURATION,
    OPEN_CASCADE_DURATION,
    ledger_tile_cascade,
)

if TYPE_CHECKING:
    from rich.console import Console

    from chaos_to_model.inspection.deck import DeckSnapshot

type InlineProtocol = Literal["kitty", "iterm", "none"]
type MediaLoader = Callable[[DeckSnapshot, Literal["page", "crop"], int, int], bytes | None]

_TICK = 1.0 / 30.0
_LIVE_TICK = 0.05
_LIVE_GRACE_S = 0.04
_LIVE_JOIN_TIMEOUT_S = 1.0
_BROWSE_KEY_TIMEOUT_S = 0.25
_ESC_SEQ_WAIT_S = 0.02
_PROMPT_RESERVE_ROWS = 1
_DECK_ENV = "C2M_DECK"
_IMAGES_ENV = "C2M_INLINE_IMAGES"
_CELL_PX_W = 10
_CELL_PX_H = 21
_RATE_WINDOW_S = 3.0


@dataclass(frozen=True, slots=True)
class ShowRequest:
    """Parameters governing a `c2m show` Signal Deck presentation."""

    snapshot: DeckSnapshot
    console: Console
    still: bool = False
    images: bool | None = None
    media: MediaLoader | None = None


@dataclass(frozen=True, slots=True)
class BrowseRequest:
    """Parameters governing an interactive `c2m show` Signal Deck browser session."""

    snapshot: DeckSnapshot
    console: Console
    row_ids: tuple[str, ...]
    load_snapshot: Callable[[str], DeckSnapshot]
    still: bool = False
    images: bool | None = None
    media: MediaLoader | None = None
    on_inspect: Callable[[DeckSnapshot], str | None] | None = None


def deck_mode(env: Mapping[str, str] | None = None) -> str:
    """Return normalized `C2M_DECK` preference (`auto`, `live`, `static`, `plain`, or `off`)."""
    source = os.environ if env is None else env
    raw = source.get(_DECK_ENV, "auto").strip().lower()
    if raw in ("off", "0", "false", "no"):
        return "off"
    if raw in ("plain", "text"):
        return "plain"
    if raw in ("static", "still"):
        return "static"
    if raw in ("live", "on", "1", "true", "yes"):
        return "live"
    return "auto"


def inline_protocol(
    env: Mapping[str, str] | None = None,
    *,
    force: bool | None = None,
) -> InlineProtocol:
    """Detect whether the current terminal supports Kitty or iTerm2 inline graphics."""
    source = os.environ if env is None else env
    pref = source.get(_IMAGES_ENV, "auto").strip().lower()
    result: InlineProtocol = "none"
    if force is False or (pref in ("off", "0", "false", "none") and force is not True):
        return "none"
    if pref == "kitty":
        result = "kitty"
    elif pref in ("iterm", "iterm2"):
        result = "iterm"
    elif not source.get("TMUX") or force is True:
        term_prog = source.get("TERM_PROGRAM", "")
        term = source.get("TERM", "")
        if source.get("KITTY_WINDOW_ID") or term == "xterm-kitty" or term_prog.lower() == "ghostty":
            result = "kitty"
        elif term_prog in ("iTerm.app", "WezTerm") or source.get("ITERM_SESSION_ID"):
            result = "iterm"
        elif force is True:
            result = "kitty"
    return result


def can_show_deck(
    console: Console,
    *,
    force: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return whether `c2m show` should render Grand Signal Deck Live instead of classic plain text."""
    if force is False:
        return False
    if force is True:
        return True
    mode = deck_mode(env)
    if mode in ("off", "plain"):
        return False
    if not console.is_terminal or console.is_dumb_terminal:
        return False
    if "utf" not in (console.encoding or "").lower():
        return False
    width, _ = viewport_size(console)
    return width >= NARROW_MIN_W


def can_live_deck(
    console: Console,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return whether `render.progress()` should display the live Grand Signal Deck execution crown."""
    source = os.environ if env is None else env
    mode = deck_mode(source)
    if mode in ("off", "plain", "static"):
        return False
    if not console.is_terminal or console.is_dumb_terminal:
        return False
    if source.get("CI") and mode != "live":
        return False
    if "utf" not in (console.encoding or "").lower():
        return False
    width, height = viewport_size(console)
    if mode == "live":
        return width >= LIVE_MIN_W and height >= LIVE_HEIGHT + _PROMPT_RESERVE_ROWS
    return width >= LIVE_MIN_W and height >= LIVE_MIN_H


def viewport_size(
    console: Console,
    *,
    width: int | None = None,
    height: int | None = None,
) -> tuple[int, int]:
    """Resolve terminal `(columns, lines)` preferring the live OS tty ioctl, then env vars, then Rich."""
    if width is not None and height is not None:
        return max(1, width), max(1, height)
    size = tty_io.terminal_size(console.file)
    env_cols = _positive_int(os.environ.get("COLUMNS"))
    env_rows = _positive_int(os.environ.get("LINES"))
    cols = width if width is not None else (size.columns if size is not None else (env_cols or console.width))
    rows = (
        height if height is not None else (size.lines if size is not None else (env_rows or console.height))
    )
    return max(1, cols), max(1, rows)


def _positive_int(raw: str | None) -> int | None:
    if raw is not None and raw.strip().isdigit():
        val = int(raw.strip())
        return val if val > 0 else None
    return None


def show_still(
    snapshot: DeckSnapshot,
    console: Console,
    *,
    options: RenderOptions,
    media: MediaLoader | None = None,
    protocol: InlineProtocol = "none",
) -> None:
    """Print Grand Signal Deck Live immediately at rest (supporting Rich consoles and inline images)."""
    use_inline = options.inline_images and protocol != "none" and media is not None
    opts = replace(options, inline_images=use_inline)
    picture = render_show(snapshot, at=None, options=opts)
    if use_inline and console.is_terminal:
        pen = cv.pen_for(console)
        out = console.file
        out.write("\n" * picture.height)
        out.write(f"{tty_io.HOLD}{cv.strokes(None, picture, pen)}{tty_io.RELEASE}")
        _place_inline_images(out, picture, snapshot, media=media, protocol=protocol)
        out.flush()
        return
    console.print(cv.still(picture), soft_wrap=True)


@dataclass(frozen=True, slots=True)
class _TtySession:
    out: IO[str]
    pen: cv.DeckPen
    keys: int
    caught: list[int]


def play_show(
    request: ShowRequest,
    *,
    env: Mapping[str, str] | None = None,
) -> None:
    """Present Grand Signal Deck Live for `request.snapshot`: animated on live TTYs, static otherwise."""
    mode = deck_mode(env)
    cols, rows = viewport_size(request.console)
    fit_w, fit_h = _target_size_for(cols, rows)
    proto = inline_protocol(env, force=request.images)
    use_inline = proto != "none" and request.media is not None and request.images is not False
    opts = RenderOptions(width=fit_w, height=fit_h, inline_images=use_inline, interactive=False)

    keys = _keys_fd()
    animate = (
        not request.still
        and mode not in ("static", "plain", "off")
        and tty_io.is_foreground_tty(request.console, keys, env=env)
        and rows > fit_h
    )
    if not animate or keys is None:
        show_still(request.snapshot, request.console, options=opts, media=request.media, protocol=proto)
        return

    out = request.console.file
    pen = cv.pen_for(request.console)
    resized = False
    rendered = False
    try:
        with tty_io.held_signals() as caught, tty_io.cbreak_keys(keys):
            try:
                out.write(tty_io.HIDE_CURSOR + "\n" * fit_h)
                out.flush()
                session = _TtySession(out=out, pen=pen, keys=keys, caught=caught)
                shown = _roll_show(request.snapshot, session, opts=opts)
                rendered = True
                if shown is None:
                    resized = tty_io.RESIZED in caught
                elif use_inline:
                    _place_inline_images(out, shown, request.snapshot, media=request.media, protocol=proto)
            finally:
                out.write(tty_io.RESTORE_TTY)
                out.flush()
    except (OSError, termios.error):
        if not rendered:
            with suppress(OSError):
                show_still(
                    request.snapshot, request.console, options=opts, media=request.media, protocol=proto
                )
        return

    if resized:
        new_w, new_h = _target_size(request.console)
        new_opts = RenderOptions(width=new_w, height=new_h, inline_images=use_inline, interactive=False)
        show_still(request.snapshot, request.console, options=new_opts, media=request.media, protocol=proto)


@dataclass(slots=True)
class _BrowseState:
    ids: list[str]
    pos: int
    snap: DeckSnapshot
    proto: InlineProtocol
    inline_on: bool
    sweep_ltr: bool | None = None


@dataclass(frozen=True, slots=True)
class _BrowseRuntime:
    out: IO[str]
    pen: cv.DeckPen
    media: MediaLoader | None
    keys: int
    caught: list[int]


def _static_browse_fallback(request: BrowseRequest, *, env: Mapping[str, str] | None) -> None:
    play_show(
        ShowRequest(
            snapshot=request.snapshot,
            console=request.console,
            still=True,
            images=request.images,
            media=request.media,
        ),
        env=env,
    )


def browse_show(
    request: BrowseRequest,
    *,
    env: Mapping[str, str] | None = None,
) -> None:
    """Run the interactive Signal Deck browser (`j/k` rows, `i` inline/ssh, `e` inspect, `q` quit)."""
    keys = _keys_fd()
    if request.still or keys is None or not tty_io.is_foreground_tty(request.console, keys, env=env):
        _static_browse_fallback(request, env=env)
        return

    state = _init_browse(request, env=env)
    out = request.console.file
    pen = cv.pen_for(request.console)
    rendered = False
    try:
        with tty_io.held_signals() as caught, tty_io.cbreak_keys(keys):
            runtime = _BrowseRuntime(out=out, pen=pen, media=request.media, keys=keys, caught=caught)
            fit_w, fit_h = _target_size(request.console)
            out.write(tty_io.HIDE_CURSOR + "\n" * fit_h)
            shown: cv.DeckCanvas | None = None
            try:
                while not _stopped_by_signal(caught):
                    if _consume_resize(caught):
                        _clear_region(out, shown.height if shown is not None else fit_h)
                        fit_w, fit_h = _target_size(request.console)
                        out.write("\n" * fit_h)
                        shown = None
                        state.sweep_ltr = None
                    opts = RenderOptions(
                        width=fit_w,
                        height=fit_h,
                        inline_images=state.inline_on and state.proto != "none" and request.media is not None,
                        interactive=True,
                    )
                    shown = _paint_browse_frame(runtime, shown, state, opts=opts)
                    rendered = True
                    state.sweep_ltr = None
                    key = _read_key(keys, timeout=_BROWSE_KEY_TIMEOUT_S)
                    if key is None:
                        continue
                    if key in ("q", "Q", "\x1b", "\x03"):
                        break
                    if _handle_browse_key(
                        key, state, request.load_snapshot, on_inspect=request.on_inspect, env=env
                    ):
                        shown = None
            finally:
                _teardown_browse(out, state.proto)
    except (OSError, termios.error):
        if not rendered:
            with suppress(OSError):
                _static_browse_fallback(request, env=env)


def _init_browse(
    request: BrowseRequest,
    *,
    env: Mapping[str, str] | None,
) -> _BrowseState:
    initial = request.snapshot
    ids = list(request.row_ids) if request.row_ids else [initial.row_full or initial.row_id]
    try:
        pos = next(
            i for i, item in enumerate(ids) if item == initial.row_full or item.startswith(initial.row_id)
        )
    except StopIteration:
        ids.insert(0, initial.row_full or initial.row_id)
        pos = 0
    proto = inline_protocol(env, force=request.images)
    inline_on = proto != "none" and request.media is not None and request.images is not False
    return _BrowseState(
        ids=ids,
        pos=pos,
        snap=replace(initial, row_index=pos, row_total=len(ids)),
        proto=proto,
        inline_on=inline_on,
    )


def _fit_bounds(cols: int, rows: int) -> tuple[int, int]:
    return (
        max(NARROW_MIN_W, min(FULL_MIN_W, cols)),
        max(NARROW_MIN_H, min(FULL_MIN_H, rows - _PROMPT_RESERVE_ROWS)),
    )


def _target_size_for(cols: int, rows: int) -> tuple[int, int]:
    layout = build_layout(*_fit_bounds(cols, rows))
    return layout.width, layout.height


def _target_size(console: Console) -> tuple[int, int]:
    return _target_size_for(*viewport_size(console))


def _consume_resize(caught: list[int]) -> bool:
    if tty_io.RESIZED not in caught:
        return False
    caught[:] = [sig for sig in caught if sig != tty_io.RESIZED]
    return True


def _stopped_by_signal(caught: Sequence[int]) -> bool:
    return any(sig != tty_io.RESIZED for sig in caught)


def _clear_region(out: IO[str], height: int) -> None:
    if height > 0:
        out.write(f"\x1b[{height}A\r\x1b[0J")


def _cascade_browse_canvas(
    runtime: _BrowseRuntime,
    shown: cv.DeckCanvas,
    target: cv.DeckCanvas,
    *,
    ltr: bool,
    clear_inline: bool,
) -> tuple[cv.DeckCanvas, bool]:
    began = due = time.monotonic()
    current = shown
    cleared = False
    while not _stopped_by_signal(runtime.caught) and tty_io.RESIZED not in runtime.caught:
        if tty_io.key_ready(runtime.keys, 0.0):
            break
        elapsed = time.monotonic() - began
        progress = (elapsed + _TICK) / BROWSE_CASCADE_DURATION
        if progress >= 1.0:
            break
        blended = ledger_tile_cascade(shown, target, progress, ltr=ltr)
        prefix = clear_kitty() if not cleared and clear_inline else ""
        cleared = True
        runtime.out.write(f"{tty_io.HOLD}{prefix}{cv.strokes(current, blended, runtime.pen)}{tty_io.RELEASE}")
        runtime.out.flush()
        current = blended
        due = max(due + _TICK, time.monotonic() - _TICK)
        if tty_io.key_ready(runtime.keys, due - time.monotonic()):
            break
    return current, cleared


def _paint_browse_frame(
    runtime: _BrowseRuntime,
    shown: cv.DeckCanvas | None,
    state: _BrowseState,
    *,
    opts: RenderOptions,
) -> cv.DeckCanvas:
    picture = render_show(state.snap, at=None, options=opts)
    clear_inline = state.proto == "kitty"
    current = shown
    cleared = False
    if (
        state.sweep_ltr is not None
        and shown is not None
        and shown.width == picture.width
        and shown.height == picture.height
        and BROWSE_CASCADE_DURATION > 0.0
    ):
        current, cleared = _cascade_browse_canvas(
            runtime, shown, picture, ltr=state.sweep_ltr, clear_inline=clear_inline
        )
    prefix = clear_kitty() if clear_inline and not cleared else ""
    runtime.out.write(f"{tty_io.HOLD}{prefix}{cv.strokes(current, picture, runtime.pen)}{tty_io.RELEASE}")
    if opts.inline_images:
        _place_inline_images(runtime.out, picture, state.snap, media=runtime.media, protocol=state.proto)
    runtime.out.flush()
    return picture


def _handle_browse_key(
    key: str,
    state: _BrowseState,
    load_snapshot: Callable[[str], DeckSnapshot],
    *,
    on_inspect: Callable[[DeckSnapshot], str | None] | None,
    env: Mapping[str, str] | None,
) -> bool:
    state.sweep_ltr = None
    if key in ("j", "n", "DOWN", "RIGHT") and len(state.ids) > 1:
        state.pos = (state.pos + 1) % len(state.ids)
        state.snap = replace(
            load_snapshot(state.ids[state.pos]), row_index=state.pos, row_total=len(state.ids)
        )
        state.sweep_ltr = True
        return False
    if key in ("k", "p", "UP", "LEFT") and len(state.ids) > 1:
        state.pos = (state.pos - 1) % len(state.ids)
        state.snap = replace(
            load_snapshot(state.ids[state.pos]), row_index=state.pos, row_total=len(state.ids)
        )
        state.sweep_ltr = False
        return False
    if key in ("i", "I"):
        if state.proto == "none":
            state.proto = inline_protocol(env, force=True)
        state.inline_on = not state.inline_on
        return True
    if key in ("e", "E", "o", "O") and on_inspect is not None:
        with suppress(Exception):
            on_inspect(state.snap)
    return False


def _teardown_browse(out: IO[str], proto: InlineProtocol) -> None:
    if proto == "kitty":
        with suppress(OSError):
            out.write(clear_kitty())
    with suppress(OSError):
        out.write(tty_io.RESTORE_TTY)
        out.flush()


class _LiveTracker:
    def __init__(self, command: str) -> None:
        self._command = command
        self._lock = threading.Lock()
        self._started = time.monotonic()
        self._stages: dict[str, LiveStageState] = {}
        self._order: list[str] = []
        self._active = ""
        self._updates = 0
        self._ticks: deque[float] = deque()

    def update(self, stage: str, done: int, total: int) -> None:
        now = time.monotonic()
        with self._lock:
            self._active = stage
            self._updates += 1
            self._ticks.append(now)
            self._prune_ticks(now)
            prev = self._stages.get(stage)
            reset = prev is None or done < prev.done or prev.finished
            st_start = now if prev is None or reset else prev.started_at
            if stage not in self._stages:
                self._order.append(stage)
            self._stages[stage] = LiveStageState(
                name=stage,
                done=done,
                total=total,
                started_at=st_start,
                updated_at=now,
                finished=total > 0 and done >= total,
            )

    def snapshot(self) -> LiveDeckState:
        now = time.monotonic()
        with self._lock:
            self._prune_ticks(now)
            return LiveDeckState(
                command=self._command,
                active_stage=self._active,
                stages=tuple(self._stages[name] for name in self._order),
                started_at=self._started,
                now=now,
                total_updates=self._updates,
                recent_rate=len(self._ticks) / _RATE_WINDOW_S,
            )

    def _prune_ticks(self, now: float) -> None:
        cutoff = now - _RATE_WINDOW_S
        while self._ticks and self._ticks[0] < cutoff:
            self._ticks.popleft()


@contextmanager
def live_progress(
    console: Console,
    *,
    command: str = "c2m pipeline",
) -> Generator[Callable[[str, int, int], None]]:
    """Run the 15-row in-place **Grand Signal Deck Live** execution monitor during a pipeline run."""
    tracker = _LiveTracker(command)
    stop_evt = threading.Event()
    out = console.file
    pen = cv.pen_for(console)
    drawn_height = 0
    shown: cv.DeckCanvas | None = None
    draw_lock = threading.Lock()

    def paint() -> None:
        nonlocal drawn_height, shown
        with draw_lock:
            state = tracker.snapshot()
            if not state.stages and state.now - state.started_at < _LIVE_GRACE_S:
                return
            cols, _ = viewport_size(console)
            picture = render_live(state, width=cols)
            with suppress(OSError):
                if drawn_height == 0:
                    out.write(tty_io.HIDE_CURSOR + "\n" * picture.height)
                    drawn_height = picture.height
                elif shown is not None and shown.width != picture.width:
                    _clear_region(out, drawn_height)
                    out.write("\n" * picture.height)
                    shown = None
                out.write(f"{tty_io.HOLD}{cv.strokes(shown, picture, pen)}{tty_io.RELEASE}")
                out.flush()
                shown = picture

    def loop() -> None:
        while not stop_evt.wait(_LIVE_TICK):
            paint()

    worker = threading.Thread(target=loop, name="c2m-signal-deck-live", daemon=True)
    worker.start()
    try:
        yield tracker.update
        paint()
    finally:
        stop_evt.set()
        worker.join(timeout=_LIVE_JOIN_TIMEOUT_S)
        with draw_lock, suppress(OSError):
            if drawn_height > 0:
                out.write(tty_io.HOLD)
                _clear_region(out, drawn_height)
                out.write(f"{tty_io.PLAIN}{tty_io.SHOW_CURSOR}{tty_io.RELEASE}")
            else:
                out.write(tty_io.RESTORE_TTY)
            out.flush()


def _roll_show(
    snapshot: DeckSnapshot,
    session: _TtySession,
    *,
    opts: RenderOptions,
) -> cv.DeckCanvas | None:
    target = render_show(snapshot, at=None, options=opts)
    began = due = time.monotonic()
    shown: cv.DeckCanvas | None = None
    hurried = tty_io.key_ready(session.keys, 0.0)
    while True:
        if tty_io.RESIZED in session.caught:
            session.out.write(tty_io.HOLD)
            _clear_region(session.out, target.height)
            session.out.write(tty_io.RELEASE)
            session.out.flush()
            return None
        now = time.monotonic() - began
        last = hurried or bool(session.caught) or OPEN_CASCADE_DURATION <= 0.0 or now >= OPEN_CASCADE_DURATION
        picture = target if last else ledger_tile_cascade(None, target, now / OPEN_CASCADE_DURATION, ltr=True)
        session.out.write(f"{tty_io.HOLD}{cv.strokes(shown, picture, session.pen)}{tty_io.RELEASE}")
        session.out.flush()
        if last:
            return picture
        shown = picture
        due = max(due + _TICK, time.monotonic() - _TICK)
        hurried = tty_io.key_ready(session.keys, due - time.monotonic())


def _place_inline_images(
    out: IO[str],
    canvas: cv.DeckCanvas,
    snapshot: DeckSnapshot,
    *,
    media: MediaLoader | None,
    protocol: InlineProtocol,
) -> None:
    if media is None or protocol == "none" or not canvas.slots:
        return
    for idx, slot in enumerate(canvas.slots, start=1):
        png = media(snapshot, slot.kind, slot.width * _CELL_PX_W, slot.height * _CELL_PX_H)
        if not png:
            continue
        seq = (
            encode_kitty(png, cols=slot.width, rows=slot.height, image_id=idx)
            if protocol == "kitty"
            else encode_iterm2(png, cols=slot.width, rows=slot.height)
        )
        if not seq:
            continue
        dy = canvas.height - slot.row
        out.write(f"\x1b[{dy}A\x1b[{slot.col + 1}G{seq}\x1b[{dy}B\r")


def _keys_fd() -> int | None:
    return tty_io.stdin_fd()


def _read_key(keys: int, *, timeout: float) -> str | None:
    if not tty_io.key_ready(keys, timeout):
        return None
    try:
        first = os.read(keys, 1)
    except OSError:
        return None
    if not first:
        return None
    if first == b"\x1b":
        if tty_io.key_ready(keys, _ESC_SEQ_WAIT_S):
            rest = os.read(keys, 2)
            arrows = {b"[A": "UP", b"[B": "DOWN", b"[C": "RIGHT", b"[D": "LEFT"}
            return arrows.get(rest, "\x1b")
        return "\x1b"
    return first.decode("utf-8", errors="ignore")
