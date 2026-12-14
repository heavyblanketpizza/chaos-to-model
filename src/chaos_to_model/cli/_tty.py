from __future__ import annotations

import os
import selectors
import signal
import sys
import termios
import threading
import tty
from contextlib import contextmanager, suppress
from typing import IO, TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping
    from types import FrameType

    from rich.console import Console

HELD_SIGNALS: tuple[signal.Signals, ...] = (
    signal.SIGINT,
    signal.SIGTERM,
    signal.SIGHUP,
    signal.SIGTSTP,
    signal.SIGWINCH,
)
RESIZED = signal.SIGWINCH

HIDE_CURSOR = "\x1b[?25l"
SHOW_CURSOR = "\x1b[?25h"
PLAIN = "\x1b[0m"
HOLD = "\x1b[?2026h"
RELEASE = "\x1b[?2026l"
ALT_ENTER = "\x1b[?1049h\x1b[2J\x1b[H"
ALT_EXIT = "\x1b[?1049l"
CLEAR_SCREEN = "\x1b[2J\x1b[H"
RESTORE_TTY = RELEASE + PLAIN + SHOW_CURSOR


def stdin_fd() -> int | None:
    try:
        return sys.stdin.fileno()
    except (AttributeError, OSError, ValueError):
        return None


def terminal_size(out: IO[str]) -> os.terminal_size | None:
    try:
        return os.get_terminal_size(out.fileno())
    except (AttributeError, OSError, ValueError):
        return None


def is_foreground_tty(
    console: Console,
    keys: int | None,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    source = os.environ if env is None else env
    if keys is None or console.is_dumb_terminal or source.get("CI"):
        return False
    if threading.current_thread() is not threading.main_thread():
        return False
    try:
        out_fd = console.file.fileno()
        return os.isatty(out_fd) and os.isatty(keys) and os.tcgetpgrp(keys) == os.getpgrp()
    except (AttributeError, OSError, ValueError):
        return False


def key_ready(keys: int, wait: float) -> bool:
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(keys, selectors.EVENT_READ)
            return bool(selector.select(max(wait, 0.0)))
    except (OSError, ValueError):
        return False


@contextmanager
def held_signals() -> Generator[list[int]]:
    caught: list[int] = []
    if threading.current_thread() is not threading.main_thread():
        yield caught
        return

    def note(signum: int, _frame: FrameType | None) -> None:
        caught.append(signum)

    before = {held: signal.signal(held, note) for held in HELD_SIGNALS}
    try:
        yield caught
    finally:
        for held, handler in before.items():
            signal.signal(held, signal.SIG_DFL if handler is None else handler)
        for signum in dict.fromkeys(caught):
            if signum != RESIZED:
                signal.raise_signal(signum)


@contextmanager
def cbreak_keys(keys: int) -> Generator[None]:
    before = tty.setcbreak(keys, termios.TCSADRAIN)
    try:
        yield
    finally:
        with suppress(termios.error):
            termios.tcsetattr(keys, termios.TCSADRAIN, before)
