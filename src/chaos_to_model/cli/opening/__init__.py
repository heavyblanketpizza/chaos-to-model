"""The Signal Deck Boss Cabinet opening for `c2m`.

CHAOS erupts out of warm turbulent static, locks through a keystone-bracketed TO bridge, and sweeps
MODEL into cool cyan focus above a recessed cassette tape bay with ballistic stereo VU meters and
spinning amber reels. Nothing paints behind the cells, so the opening sits cleanly on dark or light
terminal grounds.
"""

import os
import sys
import time
from importlib.metadata import version

from rich.console import Console

from chaos_to_model.cli.opening import scene, terminal

_SWITCH = "C2M_OPENING"
_BARE_TERMINALS = ("", "dumb", "linux")


def _caption() -> str:
    return f"c2m {version('chaos-to-model')}"


def _ascii_only(console: Console) -> bool:
    return "utf" not in (console.encoding or "").lower()


def _dimensions(console: Console, *, animate: bool) -> tuple[int, int]:
    """Measure real PTY dimensions when animating so `COLUMNS`/`LINES` cannot cause line wraps."""
    if animate:
        try:
            size = os.get_terminal_size(console.file.fileno())
        except (AttributeError, OSError, ValueError):
            pass
        else:
            return size.columns, size.lines
    return console.width, console.height


def _selected_layout(console: Console, *, width: int, height: int) -> scene.Layout | None:
    """Choose the Boss Cabinet layout for `console`, or `None` when the terminal lacks room or UTF-8."""
    if _ascii_only(console) or os.environ.get("TERM", "").strip().lower() in _BARE_TERMINALS:
        return None
    return scene.layout_for(width, height)


def _keys() -> int | None:
    """Return the terminal's stdin file descriptor when available."""
    try:
        return sys.stdin.fileno()
    except (AttributeError, OSError, ValueError):
        return None


def perform(console: Console, *, seed: int | None = None, still: bool = False) -> None:
    """Play the Signal Deck Boss Cabinet opening on `console`, or print it at rest.

    Each seed produces a different chaotic opening for CHAOS and VU-L while MODEL always locks to the
    same cyan precision. A console narrower than 80 columns or shorter than 18 lines gets a one-line
    mark instead.
    """
    keys = _keys()
    animate = not still and keys is not None and terminal.can_play(console, keys)
    width, height = _dimensions(console, animate=animate)
    chosen = _selected_layout(console, width=width, height=height)
    if chosen is None:
        console.print(
            terminal.mark(_caption(), ascii_only=_ascii_only(console), max_width=min(width, console.width)),
            soft_wrap=True,
        )
        return
    opening = scene.scene(chosen, time.time_ns() if seed is None else seed, caption=_caption())
    if animate and keys is not None:
        terminal.play(opening, console, keys)
    else:
        terminal.show(opening, console)


def greet(console: Console, *, front_door: bool) -> None:
    """Open `c2m` on `console`: the full Boss Cabinet at the front door, one line above other help.

    Nothing is printed to a pipe or file, and `C2M_OPENING=off` suppresses output everywhere.
    """
    wish = os.environ.get(_SWITCH, "").strip().lower()
    if wish == "off" or not console.is_terminal:
        return
    if front_door:
        perform(console, still=wish == "static")
    else:
        console.print(
            terminal.mark(_caption(), ascii_only=_ascii_only(console), max_width=console.width),
            soft_wrap=True,
        )
