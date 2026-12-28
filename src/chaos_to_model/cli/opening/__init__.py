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
    if _ascii_only(console) or os.environ.get("TERM", "").strip().lower() in _BARE_TERMINALS:
        return None
    return scene.layout_for(width, height)


def _keys() -> int | None:
    try:
        return sys.stdin.fileno()
    except (AttributeError, OSError, ValueError):
        return None


def perform(console: Console, *, seed: int | None = None, still: bool = False) -> None:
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
