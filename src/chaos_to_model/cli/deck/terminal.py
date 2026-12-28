"""TTY driver, inline graphics placement, interactive browser, and live progress loop for Signal Deck."""

from __future__ import annotations

import os
import signal
import termios
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from typing import IO, TYPE_CHECKING, Literal

from chaos_to_model.adapters.deck_media import clear_kitty, encode_iterm2, encode_kitty
from chaos_to_model.cli import _tty as tty_io
from chaos_to_model.cli.deck import canvas as cv
from chaos_to_model.cli.deck import palette as pal
from chaos_to_model.cli.deck._layout import build_layout
from chaos_to_model.cli.deck.cassette_model import ReelStyle
from chaos_to_model.cli.deck.fft_engine import FftSnapshot, RtaFftState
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
    CASSETTE_TO_SHOW_DURATION,
    OPEN_CASCADE_DURATION,
    PROVENANCE_SEAL_DURATION,
    TransitionPlan,
    VerifySource,
    cassette_to_show_plan,
    ledger_tile_cascade,
    provenance_seal_cascade_plan,
    run_transition,
)
from chaos_to_model.cli.deck.verify_scene import (
    VERIFY_FULL_H,
    VERIFY_FULL_W,
    VERIFY_MIN_H,
    VERIFY_MIN_W,
    VerifyState,
    render_verify,
)

if TYPE_CHECKING:
    from rich.console import Console

    from chaos_to_model.inspection.deck import DeckSnapshot

type InlineProtocol = Literal["kitty", "iterm", "none"]
type InitialTransition = Literal["open", "cassette", "none"]
type BrowseExit = Literal["quit", "back"]
type VerifyLoader = Callable[[], VerifyState | None]
type VerifyExit = Literal["quit", "back", "show"]
type MediaLoader = Callable[[DeckSnapshot, Literal["page", "crop"], int, int], bytes | None]
type _MediaCacheKey = tuple[str, Literal["page", "crop"], int, int]
type _SlotSpec = tuple[Literal["page", "crop"], int, int]

_TICK = 1.0 / 60.0
_SNAP_CACHE_MAX = 64
_MEDIA_CACHE_MAX = 32
_LIVE_TICK = 0.05
_LIVE_GRACE_S = 0.04
_LIVE_JOIN_TIMEOUT_S = 1.0
_BROWSE_KEY_TIMEOUT_S = 0.05
_BROWSE_FFT_ACTIVITY = 0.72
_TOAST_DURATION_S = 0.65
_VERIFY_REVEAL_DURATION = 0.45
_VERIFY_REVEAL_TICK = 1.0 / 30.0
_VERIFY_KEY_TIMEOUT_S = 0.20
_ESC_SEQ_WAIT_S = 0.02
_PROMPT_RESERVE_ROWS = 1
_DECK_ENV = "C2M_DECK"
_IMAGES_ENV = "C2M_INLINE_IMAGES"
_REELS_ENV = "C2M_DECK_REELS"
_DECK_MODES: Mapping[str, str] = {
    "off": "off",
    "0": "off",
    "false": "off",
    "no": "off",
    "plain": "plain",
    "text": "plain",
    "static": "static",
    "still": "static",
    "cassette": "cassette",
    "compact": "compact",
    "live": "live",
    "on": "live",
    "1": "live",
    "true": "live",
    "yes": "live",
}
_CELL_PX_W = 10
_CELL_PX_H = 21
_RATE_WINDOW_S = 3.0
_KEY_EOF = "<EOF>"
KEY_EOF = _KEY_EOF
_QUIT_KEYS = frozenset(("q", "Q", "\x1b", "\x03"))
_BACK_KEYS = frozenset(("b", "B", "\t"))
_VERIFY_KEYS = frozenset(("v", "V"))
_VERIFY_SHOW_KEYS = frozenset(("i", "I"))
_BROWSE_TOO_SMALL_MSG = f"Resize terminal >= {NARROW_MIN_W}x{NARROW_MIN_H} to view Signal Deck (q to quit)"
_SHOW_TOO_SMALL_MSG = (
    f"Resize terminal >= {NARROW_MIN_W}x{NARROW_MIN_H + _PROMPT_RESERVE_ROWS} to view Signal Deck"
)
_TOO_SMALL_BOX_MIN_W = 12
_TOO_SMALL_BOX_MIN_H = 5
_TOO_SMALL_PAD_X = 4
_TOO_SMALL_MAX_PAD_Y = 4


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
    load_verify: VerifyLoader | None = None


@dataclass(frozen=True, slots=True)
class VerifyRequest:
    """Parameters governing a `c2m verify` Act 6 Verify & Audit Console presentation."""

    state: VerifyState
    console: Console
    still: bool = False
    interactive: bool = False


def deck_mode(env: Mapping[str, str] | None = None) -> str:
    """Return normalized `C2M_DECK` mode (`auto`, `cassette`, `compact`, `live`, `static`, `plain`, `off`)."""
    source = os.environ if env is None else env
    raw = source.get(_DECK_ENV, "auto").strip().lower()
    return _DECK_MODES.get(raw, "auto")


def reel_style(env: Mapping[str, str] | None = None) -> ReelStyle:
    """Return the Cassette Deck reel rendering style (`braille` by default, or `blocks`)."""
    source = os.environ if env is None else env
    raw = source.get(_REELS_ENV, "braille").strip().lower()
    if raw in ("blocks", "quadrants"):
        return "blocks"
    return "braille"


def alt_offsets(cols: int, rows: int, width: int, height: int) -> tuple[int, int]:
    """Return 1-based `(row_offset, col_offset)` centering a `(width, height)` canvas in `(cols, rows)`."""
    return max(1, (rows - height) // 2 + 1), max(1, (cols - width) // 2 + 1)


def can_browse_interactive(
    console: Console,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return whether stdin and `console` form a foreground TTY suitable for interactive browsing."""
    keys = _keys_fd()
    return keys is not None and tty_io.is_foreground_tty(console, keys, env=env)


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
    width, height = viewport_size(console)
    return width >= NARROW_MIN_W and height >= NARROW_MIN_H + _PROMPT_RESERVE_ROWS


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
    if source.get("CI") and mode not in ("live", "compact", "cassette"):
        return False
    if "utf" not in (console.encoding or "").lower():
        return False
    width, height = viewport_size(console)
    if mode in ("live", "compact"):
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
        _place_inline_images(out, picture, snapshot, _InlineTarget(media=media, protocol=protocol))
        out.flush()
        return
    console.print(cv.still(picture), soft_wrap=True)


@dataclass(frozen=True, slots=True)
class _InlineTarget:
    media: MediaLoader | None
    protocol: InlineProtocol
    abs_offset: tuple[int, int] | None = None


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
    reserve = _PROMPT_RESERVE_ROWS if request.console.is_terminal else 0
    if request.console.is_terminal and _is_too_small_for_browse(cols, rows, reserve_rows=reserve):
        picture = _render_browse_too_small(cols, max(1, rows - reserve), msg=_SHOW_TOO_SMALL_MSG)
        request.console.print(cv.still(picture), soft_wrap=True)
        return
    fit_w, fit_h = _target_size_for(cols, rows, reserve_rows=reserve)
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
                    _place_inline_images(
                        out, shown, request.snapshot, _InlineTarget(media=request.media, protocol=proto)
                    )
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
        new_cols, new_rows = viewport_size(request.console)
        if request.console.is_terminal and _is_too_small_for_browse(new_cols, new_rows, reserve_rows=reserve):
            picture = _render_browse_too_small(new_cols, max(1, new_rows - reserve), msg=_SHOW_TOO_SMALL_MSG)
            request.console.print(cv.still(picture), soft_wrap=True)
            return
        new_w, new_h = _target_size_for(new_cols, new_rows, reserve_rows=reserve)
        new_opts = RenderOptions(width=new_w, height=new_h, inline_images=use_inline, interactive=False)
        show_still(request.snapshot, request.console, options=new_opts, media=request.media, protocol=proto)


def _verify_size_for(cols: int, rows: int, *, reserve_rows: int = _PROMPT_RESERVE_ROWS) -> tuple[int, int]:
    avail_h = max(1, rows - reserve_rows)
    fit_w = max(VERIFY_MIN_W, min(VERIFY_FULL_W, cols)) if cols >= VERIFY_MIN_W else max(1, cols)
    fit_h = max(VERIFY_MIN_H, min(VERIFY_FULL_H, avail_h)) if avail_h >= VERIFY_MIN_H else avail_h
    return fit_w, fit_h


def _verify_viewport(
    console: Console,
    *,
    alt_screen: bool,
    size: tuple[int, int] | None = None,
) -> tuple[int, int, tuple[int, int]]:
    cols, rows = viewport_size(console) if size is None else size
    reserve = 0 if alt_screen else _PROMPT_RESERVE_ROWS
    fit_w, fit_h = _verify_size_for(cols, rows, reserve_rows=reserve)
    offsets = alt_offsets(cols, rows, fit_w, fit_h) if alt_screen else (1, 1)
    return fit_w, fit_h, offsets


def _verify_stroke_diff(
    old: cv.DeckCanvas | None,
    new: cv.DeckCanvas,
    pen: cv.DeckPen,
    *,
    alt_screen: bool,
    offsets: tuple[int, int],
) -> str:
    if alt_screen:
        return cv.strokes_abs(old, new, pen, row_offset=offsets[0], col_offset=offsets[1])
    return cv.strokes(old, new, pen)


def verify_still(
    state: VerifyState,
    console: Console,
    *,
    width: int | None = None,
    height: int | None = None,
) -> None:
    """Print the settled Act 6 Verify & Audit Console immediately at rest."""
    cols, rows = viewport_size(console, width=width, height=height)
    reserve = _PROMPT_RESERVE_ROWS if console.is_terminal else 0
    fit_w = max(1, width) if width is not None else min(VERIFY_FULL_W, cols)
    fit_h = max(1, height) if height is not None else min(VERIFY_FULL_H, max(1, rows - reserve))
    settled = state if state.reveal_u >= 1.0 else replace(state, reveal_u=1.0)
    picture = render_verify(settled, width=fit_w, height=fit_h)
    console.print(cv.still(picture), soft_wrap=True)


def _roll_verify(
    state: VerifyState,
    session: _TtySession,
    *,
    width: int,
    height: int,
) -> cv.DeckCanvas | None:
    began = due = time.monotonic()
    shown: cv.DeckCanvas | None = None
    hurried = tty_io.key_ready(session.keys, 0.0)
    while True:
        if tty_io.RESIZED in session.caught:
            session.out.write(tty_io.HOLD)
            _clear_region(session.out, height)
            session.out.write(tty_io.RELEASE)
            session.out.flush()
            return None
        elapsed = time.monotonic() - began
        last = (
            hurried
            or bool(session.caught)
            or _VERIFY_REVEAL_DURATION <= 0.0
            or elapsed >= _VERIFY_REVEAL_DURATION
        )
        reveal_u = 1.0 if last else cv.clamp(elapsed / _VERIFY_REVEAL_DURATION)
        picture = render_verify(replace(state, reveal_u=reveal_u), width=width, height=height)
        diff = cv.strokes(shown, picture, session.pen)
        if diff:
            session.out.write(f"{tty_io.HOLD}{diff}{tty_io.RELEASE}")
            session.out.flush()
        if last:
            return picture
        shown = picture
        due = max(due + _VERIFY_REVEAL_TICK, time.monotonic() - _VERIFY_REVEAL_TICK)
        hurried = tty_io.key_ready(session.keys, due - time.monotonic())


def play_verify(
    request: VerifyRequest,
    *,
    env: Mapping[str, str] | None = None,
) -> None:
    """Present the Act 6 Verify & Audit Console: progressive reveal on live TTYs, static otherwise."""
    mode = deck_mode(env)
    cols, rows = viewport_size(request.console)
    fit_w, fit_h = _verify_size_for(cols, rows)
    keys = _keys_fd()
    animate = (
        not request.still
        and mode not in ("static", "plain", "off")
        and tty_io.is_foreground_tty(request.console, keys, env=env)
        and rows > fit_h
    )
    if not animate or keys is None:
        verify_still(request.state, request.console, width=fit_w, height=fit_h)
        return
    if request.interactive:
        browse_verify(
            replace(request.state, interactive=True),
            request.console,
            env=env,
            alt_screen=False,
        )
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
                shown = _roll_verify(request.state, session, width=fit_w, height=fit_h)
                rendered = True
                if shown is None:
                    resized = tty_io.RESIZED in caught
            finally:
                out.write(tty_io.RESTORE_TTY)
                out.flush()
    except (OSError, termios.error):
        if not rendered:
            with suppress(OSError):
                verify_still(request.state, request.console, width=fit_w, height=fit_h)
        return

    if resized:
        new_w, new_h = _verify_size_for(*viewport_size(request.console))
        verify_still(request.state, request.console, width=new_w, height=new_h)


@dataclass(frozen=True, slots=True)
class _VerifyLoopCtx:
    console: Console
    out: IO[str]
    pen: cv.DeckPen
    keys: int
    caught: list[int]
    alt_screen: bool
    allow_back: bool
    allow_show: bool
    allow_motion: bool
    source: VerifySource = "show"


def _animate_verify_seal(
    ctx: _VerifyLoopCtx,
    initial: cv.DeckCanvas,
    target: cv.DeckCanvas,
    *,
    offsets: tuple[int, int],
) -> cv.DeckCanvas:
    plan = provenance_seal_cascade_plan(target.width, target.height, source=ctx.source)
    began = due = time.monotonic()
    current = initial
    while not _stopped_by_signal(ctx.caught) and tty_io.RESIZED not in ctx.caught:
        if tty_io.key_ready(ctx.keys, 0.0):
            break
        elapsed = time.monotonic() - began
        progress = (elapsed + _TICK) / PROVENANCE_SEAL_DURATION
        if progress >= 1.0:
            break
        blended = run_transition(initial, target, progress, plan, ltr=True)
        diff = _verify_stroke_diff(current, blended, ctx.pen, alt_screen=ctx.alt_screen, offsets=offsets)
        if diff:
            ctx.out.write(f"{tty_io.HOLD}{diff}{tty_io.RELEASE}")
            ctx.out.flush()
        current = blended
        due = max(due + _TICK, time.monotonic() - _TICK)
        if tty_io.key_ready(ctx.keys, due - time.monotonic()):
            break
    return current


def _prepare_verify_canvas(
    ctx: _VerifyLoopCtx,
    settled_state: VerifyState,
    *,
    initial_canvas: cv.DeckCanvas | None,
    fit: tuple[int, int],
    offsets: tuple[int, int],
) -> cv.DeckCanvas:
    fit_w, fit_h = fit
    target = render_verify(settled_state, width=fit_w, height=fit_h)
    matches = initial_canvas is not None and initial_canvas.width == fit_w and initial_canvas.height == fit_h
    if ctx.alt_screen:
        if not matches:
            ctx.out.write(tty_io.CLEAR_SCREEN)
    elif initial_canvas is None:
        ctx.out.write(tty_io.HIDE_CURSOR + "\n" * fit_h)
    elif not matches:
        _clear_region(ctx.out, initial_canvas.height)
        ctx.out.write("\n" * fit_h)

    current: cv.DeckCanvas | None = initial_canvas if matches else None
    if matches and initial_canvas is not None and ctx.allow_motion:
        current = _animate_verify_seal(ctx, initial_canvas, target, offsets=offsets)
    diff = _verify_stroke_diff(current, target, ctx.pen, alt_screen=ctx.alt_screen, offsets=offsets)
    if diff:
        ctx.out.write(f"{tty_io.HOLD}{diff}{tty_io.RELEASE}")
        ctx.out.flush()
    return target


def _run_verify_loop(
    ctx: _VerifyLoopCtx,
    settled_state: VerifyState,
    *,
    initial_canvas: cv.DeckCanvas | None,
) -> tuple[VerifyExit, int]:
    last_size = viewport_size(ctx.console)
    fit_w, fit_h, offsets = _verify_viewport(ctx.console, alt_screen=ctx.alt_screen, size=last_size)
    shown = _prepare_verify_canvas(
        ctx,
        settled_state,
        initial_canvas=initial_canvas,
        fit=(fit_w, fit_h),
        offsets=offsets,
    )
    while not _stopped_by_signal(ctx.caught):
        cur_size = viewport_size(ctx.console)
        if _consume_resize(ctx.caught) or cur_size != last_size:
            last_size = cur_size
            if ctx.alt_screen:
                ctx.out.write(tty_io.CLEAR_SCREEN)
            else:
                _clear_region(ctx.out, shown.height)
            fit_w, fit_h, offsets = _verify_viewport(ctx.console, alt_screen=ctx.alt_screen, size=cur_size)
            if not ctx.alt_screen:
                ctx.out.write("\n" * fit_h)
            shown = render_verify(settled_state, width=fit_w, height=fit_h)
            diff = _verify_stroke_diff(None, shown, ctx.pen, alt_screen=ctx.alt_screen, offsets=offsets)
            if diff:
                ctx.out.write(f"{tty_io.HOLD}{diff}{tty_io.RELEASE}")
                ctx.out.flush()
        key = _read_key(ctx.keys, timeout=_VERIFY_KEY_TIMEOUT_S)
        if key is None:
            continue
        if key == _KEY_EOF or key in _QUIT_KEYS:
            return "quit", shown.height
        if ctx.allow_back and key in _BACK_KEYS:
            return "back", shown.height
        if ctx.allow_show and key in _VERIFY_SHOW_KEYS:
            return "show", shown.height
    return "quit", shown.height


def browse_verify(  # noqa: PLR0913
    state: VerifyState,
    console: Console,
    *,
    env: Mapping[str, str] | None = None,
    initial_canvas: cv.DeckCanvas | None = None,
    alt_screen: bool = True,
    allow_back: bool = False,
    allow_show: bool = False,
    source: VerifySource = "show",
) -> VerifyExit:
    """Run the interactive Act 6 Verify & Audit Console (`b` deck, `i` show, `q` quit)."""
    keys = _keys_fd()
    if keys is None or not tty_io.is_foreground_tty(console, keys, env=env):
        if not alt_screen:
            verify_still(state, console)
        return "quit"

    settled_state = replace(
        state,
        interactive=True,
        can_return_to_cassette=allow_back,
        can_return_to_show=allow_show,
        reveal_u=1.0,
    )
    mode = deck_mode(env)
    allow_motion = mode not in ("static", "plain", "off") and PROVENANCE_SEAL_DURATION > 0.0
    out = console.file
    pen = cv.pen_for(console)
    rendered = False
    outcome: VerifyExit = "quit"
    drawn_h = 0
    try:
        with tty_io.held_signals() as caught, tty_io.cbreak_keys(keys):
            ctx = _VerifyLoopCtx(
                console=console,
                out=out,
                pen=pen,
                keys=keys,
                caught=caught,
                alt_screen=alt_screen,
                allow_back=allow_back,
                allow_show=allow_show,
                allow_motion=allow_motion,
                source=source,
            )
            try:
                outcome, drawn_h = _run_verify_loop(ctx, settled_state, initial_canvas=initial_canvas)
                rendered = True
            finally:
                if alt_screen:
                    caught[:] = [sig for sig in caught if sig != signal.SIGINT]
                with suppress(OSError):
                    if not alt_screen and outcome == "show" and drawn_h > 0:
                        _clear_region(out, drawn_h)
                        out.write(tty_io.RELEASE + tty_io.PLAIN)
                    elif alt_screen:
                        out.write(tty_io.RELEASE + tty_io.PLAIN)
                    else:
                        out.write(tty_io.RESTORE_TTY)
                    out.flush()
    except (OSError, termios.error):
        if not rendered and not alt_screen:
            with suppress(OSError):
                verify_still(settled_state, console)
    return outcome


@dataclass(slots=True)
class _BrowseState:
    ids: list[str]
    pos: int
    snap: DeckSnapshot
    proto: InlineProtocol
    inline_on: bool
    has_media: bool = False
    entry_transition: InitialTransition | None = None
    row_offset: int = 1
    col_offset: int = 1
    viewport: tuple[int, int] = (0, 0)
    rta: RtaFftState = field(default_factory=lambda: RtaFftState(initial_mode="play"))
    clock_t0: float = field(default_factory=time.monotonic)
    toast_text: str = ""
    toast_until: float = 0.0


def _put_lru[K, V](cache: OrderedDict[K, V], key: K, value: V, max_items: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > max_items:
        cache.popitem(last=False)


class _BrowseCache:
    """Thread-safe bounded LRU snapshot/media cache with single-worker neighbor prefetch."""

    def __init__(
        self,
        initial_id: str,
        initial_snap: DeckSnapshot,
        load_snapshot: Callable[[str], DeckSnapshot],
        media: MediaLoader | None,
    ) -> None:
        self._load_snapshot = load_snapshot
        self._media = media
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._snaps: OrderedDict[str, DeckSnapshot] = OrderedDict()
        self._media_pngs: OrderedDict[_MediaCacheKey, bytes | None] = OrderedDict()
        self._inflight_snaps: dict[str, Future[DeckSnapshot]] = {}
        self._inflight_media: dict[_MediaCacheKey, Future[bytes | None]] = {}
        self._pending_prefetch: set[tuple[str, tuple[_SlotSpec, ...]]] = set()
        self._pool: ThreadPoolExecutor | None = None

        self._snaps[initial_id] = initial_snap
        if initial_snap.row_full and initial_snap.row_full != initial_id:
            self._snaps[initial_snap.row_full] = initial_snap

    def get_snapshot(self, row_id: str) -> DeckSnapshot:
        with self._lock:
            cached = self._snaps.get(row_id)
            if cached is not None:
                self._snaps.move_to_end(row_id)
                return cached
            existing = self._inflight_snaps.get(row_id)
            if existing is None:
                inflight: Future[DeckSnapshot] = Future()
                self._inflight_snaps[row_id] = inflight
                owner = True
            else:
                inflight = existing
                owner = False
        if not owner:
            return inflight.result()
        try:
            loaded = self._load_snapshot(row_id)
        except BaseException as exc:
            with self._lock:
                self._inflight_snaps.pop(row_id, None)
            inflight.set_exception(exc)
            raise
        with self._lock:
            _put_lru(self._snaps, row_id, loaded, _SNAP_CACHE_MAX)
            self._inflight_snaps.pop(row_id, None)
        inflight.set_result(loaded)
        return loaded

    def get_media(
        self,
        snap: DeckSnapshot,
        kind: Literal["page", "crop"],
        max_w: int,
        max_h: int,
    ) -> bytes | None:
        if self._media is None:
            return None
        row_key = snap.row_full or snap.row_id
        key: _MediaCacheKey = (row_key, kind, max_w, max_h)
        with self._lock:
            if key in self._media_pngs:
                self._media_pngs.move_to_end(key)
                return self._media_pngs[key]
            existing = self._inflight_media.get(key)
            if existing is None:
                inflight: Future[bytes | None] = Future()
                self._inflight_media[key] = inflight
                owner = True
            else:
                inflight = existing
                owner = False
        if not owner:
            return inflight.result()
        try:
            png = self._media(snap, kind, max_w, max_h)
        except BaseException as exc:
            with self._lock:
                self._inflight_media.pop(key, None)
            inflight.set_exception(exc)
            raise
        with self._lock:
            _put_lru(self._media_pngs, key, png, _MEDIA_CACHE_MAX)
            self._inflight_media.pop(key, None)
        inflight.set_result(png)
        return png

    def prefetch_neighbors(
        self,
        ids: Sequence[str],
        pos: int,
        slot_specs: tuple[_SlotSpec, ...],
    ) -> None:
        if self._closed.is_set() or len(ids) <= 1:
            return
        targets: list[str] = []
        for offset in (1, -1):
            idx = (pos + offset) % len(ids)
            if idx != pos and ids[idx] not in targets:
                targets.append(ids[idx])
        if not targets:
            return
        with self._lock:
            if self._closed.is_set():
                return
            to_submit = [rid for rid in targets if self._needs_prefetch_locked(rid, slot_specs)]
            if not to_submit:
                return
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="c2m-deck-prefetch")
            pool = self._pool
            for rid in to_submit:
                self._pending_prefetch.add((rid, slot_specs))
        for rid in to_submit:
            with suppress(RuntimeError):
                pool.submit(self._prefetch_one, rid, slot_specs)

    def _needs_prefetch_locked(self, rid: str, slot_specs: tuple[_SlotSpec, ...]) -> bool:
        if (rid, slot_specs) in self._pending_prefetch:
            return False
        if rid not in self._snaps and rid not in self._inflight_snaps:
            return True
        if self._media is None or not slot_specs:
            return False
        cached = self._snaps.get(rid)
        row_key = (cached.row_full or cached.row_id) if cached is not None else rid
        return any(
            (cached is None or _slot_renderable(cached, kind))
            and (row_key, kind, bw, bh) not in self._media_pngs
            and (row_key, kind, bw, bh) not in self._inflight_media
            for kind, bw, bh in slot_specs
        )

    def _prefetch_one(self, rid: str, slot_specs: tuple[_SlotSpec, ...]) -> None:
        token = (rid, slot_specs)
        try:
            if self._closed.is_set():
                return
            snap = self.get_snapshot(rid)
            if self._closed.is_set() or self._media is None or not slot_specs:
                return
            for kind, box_w, box_h in slot_specs:
                if self._closed.is_set():
                    return
                if not _slot_renderable(snap, kind):
                    continue
                self.get_media(snap, kind, box_w, box_h)
        except Exception:  # noqa: BLE001
            return
        finally:
            with self._lock:
                self._pending_prefetch.discard(token)

    def close(self) -> None:
        self._closed.set()
        with self._lock:
            pool = self._pool
            self._pool = None
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)


def _slot_renderable(snap: DeckSnapshot, kind: Literal["page", "crop"]) -> bool:
    if kind == "page":
        return snap.can_render_page
    return snap.visual_proof is not None and snap.visual_proof.asset_path is not None


@dataclass(frozen=True, slots=True)
class _BrowseRuntime:
    out: IO[str]
    pen: cv.DeckPen
    media: MediaLoader | None
    keys: int
    caught: list[int]
    cache: _BrowseCache
    alt_screen: bool = False
    allow_back: bool = False


@dataclass(frozen=True, slots=True)
class _TransitionRun:
    plan: TransitionPlan | None
    duration: float
    ltr: bool
    clear_inline: bool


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


def browse_show(  # noqa: PLR0913
    request: BrowseRequest,
    *,
    env: Mapping[str, str] | None = None,
    initial_canvas: cv.DeckCanvas | None = None,
    initial_transition: InitialTransition = "open",
    alt_screen: bool = False,
    manage_alt_screen: bool = False,
    allow_back: bool = False,
) -> BrowseExit:
    """Run the interactive Signal Deck browser (`j/k` rows, `i` inline/ssh, `e` inspect, `q` quit)."""
    effective_alt = alt_screen or manage_alt_screen
    keys = _keys_fd()
    if request.still or keys is None or not tty_io.is_foreground_tty(request.console, keys, env=env):
        if not effective_alt or manage_alt_screen:
            _static_browse_fallback(request, env=env)
        return "quit"

    state = _init_browse(request, env=env)
    state.entry_transition = initial_transition if initial_canvas is not None else None
    out = request.console.file
    pen = cv.pen_for(request.console)
    cache = _BrowseCache(state.ids[state.pos], state.snap, request.load_snapshot, request.media)
    rendered = False
    exit_reason: BrowseExit = "quit"
    try:
        with tty_io.held_signals() as caught, tty_io.cbreak_keys(keys):
            entered_alt = False
            if manage_alt_screen:
                out.write(f"{tty_io.ALT_ENTER}{tty_io.HIDE_CURSOR}")
                out.flush()
                entered_alt = True
            runtime = _BrowseRuntime(
                out=out,
                pen=pen,
                media=cache.get_media if request.media is not None else None,
                keys=keys,
                caught=caught,
                cache=cache,
                alt_screen=effective_alt,
                allow_back=allow_back,
            )
            try:
                rendered, exit_reason = _run_browse_loop(
                    request, runtime, state, initial_canvas=initial_canvas, env=env
                )
            finally:
                if effective_alt:
                    caught[:] = [sig for sig in caught if sig != signal.SIGINT]
                _teardown_browse(out, state.proto, alt_screen=effective_alt, exit_alt_screen=entered_alt)
    except (OSError, termios.error):
        if not rendered and (not effective_alt or manage_alt_screen):
            with suppress(OSError):
                _static_browse_fallback(request, env=env)
    finally:
        cache.close()
    return exit_reason


def _browse_render_options(  # noqa: PLR0913
    fit_w: int,
    fit_h: int,
    state: _BrowseState,
    *,
    has_media: bool,
    allow_back: bool = False,
    can_verify: bool = False,
    fft_snapshot: FftSnapshot | None = None,
    live_clock: float | None = None,
    toast_text: str = "",
) -> RenderOptions:
    return RenderOptions(
        width=fit_w,
        height=fit_h,
        inline_images=state.inline_on and state.proto != "none" and has_media,
        interactive=True,
        can_return_to_cassette=allow_back,
        can_verify_export=can_verify,
        fft_snapshot=fft_snapshot,
        live_clock=live_clock,
        toast_text=toast_text,
    )


def _step_browse_live_options(
    request: BrowseRequest,
    runtime: _BrowseRuntime,
    state: _BrowseState,
    *,
    fit: tuple[int, int],
) -> RenderOptions:
    now = time.monotonic()
    if state.toast_text and now >= state.toast_until:
        state.toast_text = ""
    elapsed = max(0.0, now - state.clock_t0)
    fft_snap = state.rta.step(elapsed, mode="play", activity=_BROWSE_FFT_ACTIVITY)
    return _browse_render_options(
        fit[0],
        fit[1],
        state,
        has_media=request.media is not None,
        allow_back=runtime.allow_back,
        can_verify=request.load_verify is not None,
        fft_snapshot=fft_snap,
        live_clock=elapsed,
        toast_text=state.toast_text,
    )


def _tick_browse_live(
    request: BrowseRequest,
    runtime: _BrowseRuntime,
    state: _BrowseState,
    shown: cv.DeckCanvas | None,
    *,
    fit: tuple[int, int],
) -> cv.DeckCanvas | None:
    if shown is None or _browse_too_small(state.viewport, alt_screen=runtime.alt_screen):
        return shown
    opts = _step_browse_live_options(request, runtime, state, fit=fit)
    next_pic = render_show(state.snap, at=None, options=opts)
    if next_pic.width != shown.width or next_pic.height != shown.height:
        return shown
    diff = _stroke_diff(runtime, shown, next_pic, state)
    if diff:
        runtime.out.write(diff)
        runtime.out.flush()
    return next_pic


def _open_verify_from_browse(
    request: BrowseRequest,
    runtime: _BrowseRuntime,
    state: _BrowseState,
    shown: cv.DeckCanvas | None,
    *,
    env: Mapping[str, str] | None,
) -> VerifyExit | None:
    if request.load_verify is None:
        return None
    verify_state = request.load_verify()
    if verify_state is None:
        return None
    if state.proto == "kitty":
        runtime.out.write(clear_kitty())
        runtime.out.flush()
    return browse_verify(
        replace(
            verify_state,
            interactive=True,
            can_return_to_cassette=runtime.allow_back,
            can_return_to_show=True,
        ),
        request.console,
        env=env,
        initial_canvas=shown,
        alt_screen=runtime.alt_screen,
        allow_back=runtime.allow_back,
        allow_show=True,
    )


def _restore_browse_after_verify(
    console: Console,
    runtime: _BrowseRuntime,
    state: _BrowseState,
) -> tuple[tuple[int, int], tuple[int, int]]:
    cur_size = viewport_size(console)
    fit = _browse_viewport(console, state, alt_screen=runtime.alt_screen, size=cur_size)
    if runtime.alt_screen:
        runtime.out.write(tty_io.CLEAR_SCREEN)
    else:
        runtime.out.write(tty_io.HIDE_CURSOR + "\n" * fit[1])
    runtime.out.flush()
    state.entry_transition = None
    return cur_size, fit


def _slot_specs_for(picture: cv.DeckCanvas, *, inline_images: bool) -> tuple[_SlotSpec, ...]:
    if not inline_images or not picture.slots:
        return ()
    return tuple((slot.kind, slot.width * _CELL_PX_W, slot.height * _CELL_PX_H) for slot in picture.slots)


def _paint_browse_dirty(
    request: BrowseRequest,
    runtime: _BrowseRuntime,
    state: _BrowseState,
    shown: cv.DeckCanvas | None,
    *,
    fit: tuple[int, int],
) -> cv.DeckCanvas:
    opts = _step_browse_live_options(request, runtime, state, fit=fit)
    next_shown = _paint_browse_frame(runtime, shown, state, opts=opts)
    state.entry_transition = None
    runtime.cache.prefetch_neighbors(
        state.ids,
        state.pos,
        _slot_specs_for(next_shown, inline_images=opts.inline_images),
    )
    return next_shown


def _browse_exit_for_key(key: str, *, allow_back: bool) -> BrowseExit | None:
    if key == _KEY_EOF or key in _QUIT_KEYS:
        return "quit"
    if allow_back and key in _BACK_KEYS:
        return "back"
    return None


def _run_browse_loop(
    request: BrowseRequest,
    runtime: _BrowseRuntime,
    state: _BrowseState,
    *,
    initial_canvas: cv.DeckCanvas | None,
    env: Mapping[str, str] | None,
) -> tuple[bool, BrowseExit]:
    fit_w, fit_h, shown = _prepare_browse_screen(
        request.console, runtime, state, initial_canvas=initial_canvas
    )
    rendered = False
    dirty = True
    last_size = state.viewport
    while not _stopped_by_signal(runtime.caught):
        cur_size = viewport_size(request.console)
        if _consume_resize(runtime.caught) or cur_size != last_size:
            last_size = cur_size
            fit_w, fit_h = _handle_browse_resize(
                request.console,
                runtime,
                state,
                prev_height=shown.height if shown is not None else fit_h,
                size=cur_size,
            )
            shown = None
            dirty = True
        if dirty:
            shown = _paint_browse_dirty(request, runtime, state, shown, fit=(fit_w, fit_h))
            rendered = True
            dirty = False
        key = _read_key(runtime.keys, timeout=_BROWSE_KEY_TIMEOUT_S)
        if key is None:
            shown = _tick_browse_live(request, runtime, state, shown, fit=(fit_w, fit_h))
            continue
        exit_action = _browse_exit_for_key(key, allow_back=runtime.allow_back)
        if exit_action is not None:
            return rendered, exit_action
        if key in _VERIFY_KEYS:
            outcome = _open_verify_from_browse(request, runtime, state, shown, env=env)
            if outcome in ("quit", "back"):
                return rendered, outcome
            if outcome == "show":
                last_size, (fit_w, fit_h) = _restore_browse_after_verify(request.console, runtime, state)
                shown = None
                dirty = True
            continue
        changed, reset_shown = _handle_browse_key(
            key, state, runtime.cache.get_snapshot, on_inspect=request.on_inspect, env=env
        )
        shown = None if reset_shown else shown
        dirty = dirty or changed
    return rendered, "quit"


def _is_too_small_for_browse(cols: int, rows: int, *, reserve_rows: int = 0) -> bool:
    return cols < NARROW_MIN_W or rows - reserve_rows < NARROW_MIN_H


def _browse_too_small(viewport: tuple[int, int], *, alt_screen: bool) -> bool:
    return _is_too_small_for_browse(
        viewport[0], viewport[1], reserve_rows=0 if alt_screen else _PROMPT_RESERVE_ROWS
    )


def _render_browse_too_small(width: int, height: int, *, msg: str = _BROWSE_TOO_SMALL_MSG) -> cv.DeckCanvas:
    w, h = max(1, width), max(1, height)
    scr = cv.DeckCanvas(w, h, fill_bg=pal.BG)
    if w >= _TOO_SMALL_BOX_MIN_W and h >= _TOO_SMALL_BOX_MIN_H:
        inner_w = max(1, w - _TOO_SMALL_PAD_X)
        lines = cv.wrap_cjk(msg, inner_w, max(1, h - _TOO_SMALL_MAX_PAD_Y))
        box_h = min(h, len(lines) + 2)
        max_line_w = max((cv.cell_w(line) for line in lines), default=1)
        box_w = min(w, max_line_w + _TOO_SMALL_PAD_X)
        bx = (w - box_w) // 2
        by = (h - box_h) // 2
        scr.box(bx, by, box_w, box_h, border=pal.BORDER, bg=pal.DEEP)
        for idx, line in enumerate(lines):
            lx = bx + max(1, (box_w - cv.cell_w(line)) // 2)
            scr.put(lx, by + 1 + idx, line, pal.GOLD, pal.DEEP, bold=idx == 0)
        return scr
    lines = cv.wrap_cjk(msg, w, h)
    start_y = max(0, (h - len(lines)) // 2)
    for idx, line in enumerate(lines):
        lx = max(0, (w - cv.cell_w(line)) // 2)
        scr.put(lx, start_y + idx, cv.fit(line, w), pal.GOLD, pal.BG, bold=idx == 0)
    return scr


def _prepare_browse_screen(
    console: Console,
    runtime: _BrowseRuntime,
    state: _BrowseState,
    *,
    initial_canvas: cv.DeckCanvas | None,
) -> tuple[int, int, cv.DeckCanvas | None]:
    fit_w, fit_h = _browse_viewport(console, state, alt_screen=runtime.alt_screen)
    too_small = _browse_too_small(state.viewport, alt_screen=runtime.alt_screen)
    matches = (
        not too_small
        and initial_canvas is not None
        and initial_canvas.width == fit_w
        and initial_canvas.height == fit_h
    )
    if runtime.alt_screen:
        if matches:
            return fit_w, fit_h, initial_canvas
        runtime.out.write(tty_io.CLEAR_SCREEN)
        state.entry_transition = None
        return fit_w, fit_h, None
    runtime.out.write(tty_io.HIDE_CURSOR + "\n" * fit_h)
    if matches:
        return fit_w, fit_h, initial_canvas
    state.entry_transition = None
    return fit_w, fit_h, None


def _handle_browse_resize(
    console: Console,
    runtime: _BrowseRuntime,
    state: _BrowseState,
    *,
    prev_height: int,
    size: tuple[int, int] | None = None,
) -> tuple[int, int]:
    cur_cols, cur_rows = viewport_size(console) if size is None else size
    if runtime.alt_screen:
        if state.proto == "kitty":
            runtime.out.write(clear_kitty())
        runtime.out.write(tty_io.CLEAR_SCREEN)
    else:
        _clear_region(runtime.out, min(prev_height, max(0, cur_rows - _PROMPT_RESERVE_ROWS)))
    fit_w, fit_h = _browse_viewport(console, state, alt_screen=runtime.alt_screen, size=(cur_cols, cur_rows))
    if not runtime.alt_screen:
        runtime.out.write("\n" * fit_h)
    state.entry_transition = None
    return fit_w, fit_h


def _browse_viewport(
    console: Console,
    state: _BrowseState,
    *,
    alt_screen: bool,
    size: tuple[int, int] | None = None,
) -> tuple[int, int]:
    cols, rows = viewport_size(console) if size is None else size
    state.viewport = (cols, rows)
    reserve = 0 if alt_screen else _PROMPT_RESERVE_ROWS
    if _is_too_small_for_browse(cols, rows, reserve_rows=reserve):
        state.row_offset, state.col_offset = 1, 1
        return max(1, cols), max(1, rows - reserve)
    fit_w, fit_h = _target_size_for(cols, rows, reserve_rows=reserve)
    if alt_screen:
        state.row_offset, state.col_offset = alt_offsets(cols, rows, fit_w, fit_h)
    else:
        state.row_offset, state.col_offset = 1, 1
    return fit_w, fit_h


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
        has_media=request.media is not None,
    )


def _fit_bounds(cols: int, rows: int, *, reserve_rows: int = _PROMPT_RESERVE_ROWS) -> tuple[int, int]:
    return (
        max(NARROW_MIN_W, min(FULL_MIN_W, cols)),
        max(NARROW_MIN_H, min(FULL_MIN_H, rows - reserve_rows)),
    )


def _target_size_for(cols: int, rows: int, *, reserve_rows: int = _PROMPT_RESERVE_ROWS) -> tuple[int, int]:
    layout = build_layout(*_fit_bounds(cols, rows, reserve_rows=reserve_rows))
    return layout.width, layout.height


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


def _stroke_diff(
    runtime: _BrowseRuntime,
    old: cv.DeckCanvas | None,
    new: cv.DeckCanvas,
    state: _BrowseState,
) -> str:
    if runtime.alt_screen:
        return cv.strokes_abs(old, new, runtime.pen, row_offset=state.row_offset, col_offset=state.col_offset)
    return cv.strokes(old, new, runtime.pen)


def _animate_browse_canvas(
    runtime: _BrowseRuntime,
    shown: cv.DeckCanvas,
    target: cv.DeckCanvas,
    state: _BrowseState,
    spec: _TransitionRun,
) -> tuple[cv.DeckCanvas, bool]:
    began = due = time.monotonic()
    current = shown
    cleared = False
    while not _stopped_by_signal(runtime.caught) and tty_io.RESIZED not in runtime.caught:
        if tty_io.key_ready(runtime.keys, 0.0):
            break
        elapsed = time.monotonic() - began
        progress = (elapsed + _TICK) / spec.duration
        if progress >= 1.0:
            break
        if spec.plan is not None:
            blended = run_transition(shown, target, progress, spec.plan, ltr=spec.ltr)
        else:
            blended = ledger_tile_cascade(shown, target, progress, ltr=spec.ltr)
        prefix = clear_kitty() if not cleared and spec.clear_inline else ""
        cleared = True
        diff = _stroke_diff(runtime, current, blended, state)
        runtime.out.write(f"{tty_io.HOLD}{prefix}{diff}{tty_io.RELEASE}")
        runtime.out.flush()
        current = blended
        due = max(due + _TICK, time.monotonic() - _TICK)
        if tty_io.key_ready(runtime.keys, due - time.monotonic()):
            break
    return current, cleared


def _run_browse_transition(
    runtime: _BrowseRuntime,
    shown: cv.DeckCanvas | None,
    target: cv.DeckCanvas,
    state: _BrowseState,
    *,
    clear_inline: bool,
) -> tuple[cv.DeckCanvas | None, bool]:
    if shown is None or shown.width != target.width or shown.height != target.height:
        return shown, False
    if state.entry_transition == "cassette":
        if CASSETTE_TO_SHOW_DURATION <= 0.0:
            return shown, False
        plan = cassette_to_show_plan(target.width, target.height)
        spec = _TransitionRun(
            plan=plan, duration=CASSETTE_TO_SHOW_DURATION, ltr=True, clear_inline=clear_inline
        )
        return _animate_browse_canvas(runtime, shown, target, state, spec)
    if state.entry_transition == "open" and OPEN_CASCADE_DURATION > 0.0:
        spec = _TransitionRun(plan=None, duration=OPEN_CASCADE_DURATION, ltr=True, clear_inline=clear_inline)
        return _animate_browse_canvas(runtime, shown, target, state, spec)
    return shown, False


def _paint_browse_frame(
    runtime: _BrowseRuntime,
    shown: cv.DeckCanvas | None,
    state: _BrowseState,
    *,
    opts: RenderOptions,
) -> cv.DeckCanvas:
    if _browse_too_small(state.viewport, alt_screen=runtime.alt_screen):
        picture = _render_browse_too_small(opts.width, opts.height)
        prefix = clear_kitty() if state.proto == "kitty" else ""
        diff = _stroke_diff(runtime, shown, picture, state)
        runtime.out.write(f"{tty_io.HOLD}{prefix}{diff}{tty_io.RELEASE}")
        runtime.out.flush()
        return picture
    picture = render_show(state.snap, at=None, options=opts)
    clear_inline = state.proto == "kitty"
    current, cleared = _run_browse_transition(runtime, shown, picture, state, clear_inline=clear_inline)
    prefix = clear_kitty() if clear_inline and not cleared else ""
    diff = _stroke_diff(runtime, current, picture, state)
    runtime.out.write(f"{tty_io.HOLD}{prefix}{diff}{tty_io.RELEASE}")
    if opts.inline_images:
        abs_offset = (state.row_offset, state.col_offset) if runtime.alt_screen else None
        _place_inline_images(
            runtime.out,
            picture,
            state.snap,
            _InlineTarget(media=runtime.media, protocol=state.proto, abs_offset=abs_offset),
        )
    runtime.out.flush()
    return picture


def _handle_browse_key(
    key: str,
    state: _BrowseState,
    load_snapshot: Callable[[str], DeckSnapshot],
    *,
    on_inspect: Callable[[DeckSnapshot], str | None] | None,
    env: Mapping[str, str] | None,
) -> tuple[bool, bool]:
    if key in ("j", "n", "DOWN", "RIGHT") and len(state.ids) > 1:
        state.pos = (state.pos + 1) % len(state.ids)
        state.snap = replace(
            load_snapshot(state.ids[state.pos]), row_index=state.pos, row_total=len(state.ids)
        )
        state.toast_text = f"j next · p.{state.snap.page_no:03d}"
        state.toast_until = time.monotonic() + _TOAST_DURATION_S
        return True, False
    if key in ("k", "p", "UP", "LEFT") and len(state.ids) > 1:
        state.pos = (state.pos - 1) % len(state.ids)
        state.snap = replace(
            load_snapshot(state.ids[state.pos]), row_index=state.pos, row_total=len(state.ids)
        )
        state.toast_text = f"k prev · p.{state.snap.page_no:03d}"
        state.toast_until = time.monotonic() + _TOAST_DURATION_S
        return True, False
    if key in ("i", "I"):
        if not state.has_media:
            state.inline_on = False
            state.toast_text = "i wireframe only"
            state.toast_until = time.monotonic() + _TOAST_DURATION_S
            return True, False
        if state.proto == "none":
            state.proto = inline_protocol(env, force=True)
        state.inline_on = not state.inline_on
        state.toast_text = "i inline PNG" if state.inline_on else "i SSH wireframe"
        state.toast_until = time.monotonic() + _TOAST_DURATION_S
        return True, True
    if key in ("e", "E", "o", "O") and on_inspect is not None:
        with suppress(Exception):
            on_inspect(state.snap)
    return False, False


def _teardown_browse(
    out: IO[str],
    proto: InlineProtocol,
    *,
    alt_screen: bool,
    exit_alt_screen: bool = False,
) -> None:
    if proto == "kitty":
        with suppress(OSError):
            out.write(clear_kitty())
    with suppress(OSError):
        if exit_alt_screen:
            out.write(tty_io.ALT_EXIT + tty_io.RESTORE_TTY)
        elif alt_screen:
            out.write(tty_io.RELEASE + tty_io.PLAIN)
        else:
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
    target: _InlineTarget,
) -> None:
    if target.media is None or target.protocol == "none" or not canvas.slots:
        return
    for idx, slot in enumerate(canvas.slots, start=1):
        png = target.media(snapshot, slot.kind, slot.width * _CELL_PX_W, slot.height * _CELL_PX_H)
        if not png:
            continue
        seq = (
            encode_kitty(png, cols=slot.width, rows=slot.height, image_id=idx)
            if target.protocol == "kitty"
            else encode_iterm2(png, cols=slot.width, rows=slot.height)
        )
        if not seq:
            continue
        if target.abs_offset is not None:
            row_off, col_off = target.abs_offset
            out.write(f"\x1b[{row_off + slot.row};{col_off + slot.col}H{seq}")
        else:
            dy = canvas.height - slot.row
            out.write(f"\x1b[{dy}A\x1b[{slot.col + 1}G{seq}\x1b[{dy}B\r")


def keys_fd() -> int | None:
    """Return the active TTY file descriptor for interactive Signal Deck keyboard polling."""
    return _keys_fd()


def read_key(keys: int, *, timeout: float) -> str | None:
    """Read one key or escape-decoded arrow from `keys` within `timeout` seconds."""
    return _read_key(keys, timeout=timeout)


def _keys_fd() -> int | None:
    return tty_io.stdin_fd()


def _read_escape_key(keys: int) -> str:
    if not tty_io.key_ready(keys, _ESC_SEQ_WAIT_S):
        return "\x1b"
    try:
        rest = os.read(keys, 2)
    except OSError:
        return "\x1b"
    arrows = {b"[A": "UP", b"[B": "DOWN", b"[C": "RIGHT", b"[D": "LEFT"}
    return arrows.get(rest, "\x1b")


def _read_key(keys: int, *, timeout: float) -> str | None:
    if not tty_io.key_ready(keys, timeout):
        return None
    try:
        first = os.read(keys, 1)
    except OSError:
        return _KEY_EOF
    if not first:
        return _KEY_EOF
    if first == b"\x1b":
        return _read_escape_key(keys)
    return first.decode("utf-8", errors="ignore") or None
