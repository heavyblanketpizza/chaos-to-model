"""Putting the opening on a terminal: drawn in place, a frame at a time, and never in the way.

The moving picture is drawn in the rows just above the cursor, so nothing is taken from the scrollback
and nothing has to be put back afterwards. Keys typed while it plays are not read: the first of them
ends the motion at once, and every one is still there for the shell. A signal waits for the frame in
hand, and is passed on once the terminal is as it was found.
"""

import termios
import time
from contextlib import suppress
from typing import IO

from rich.color import Color, ColorSystem
from rich.console import Console
from rich.style import Style
from rich.text import Text

from chaos_to_model.cli import _tty as tty_io
from chaos_to_model.cli.opening.palette import (
    CHASSIS,
    CYAN,
    FAINT,
    LILAC,
    PLAIN,
    SLATE,
    TEAL,
    WARM_STOPS,
    mix,
    ramp,
)
from chaos_to_model.cli.opening.scene import Frame, Scene, frame

_TICK = 1 / 60
_MARK_FULL_WIDTH = 42
_MARK_MIN_WIDTH = 26
_DEPTHS = {"standard": ColorSystem.STANDARD, "256": ColorSystem.EIGHT_BIT, "truecolor": ColorSystem.TRUECOLOR}


class Pen:
    """Says colours and emphasis in the codes of a terminal of one depth, only when they change."""

    def __init__(self, depth: ColorSystem | None) -> None:
        self._depth = depth
        self._said: dict[int, str] = {}
        self._state: tuple[int, bool] = (PLAIN, False)

    def _code(self, colour: int) -> str:
        red, green, blue = colour >> 16, colour >> 8 & 255, colour & 255
        if self._depth is ColorSystem.TRUECOLOR:
            return f"38;2;{red};{green};{blue}"
        said = self._said.get(colour)
        if said is None:
            near = Color.from_rgb(red, green, blue).downgrade(self._depth or ColorSystem.STANDARD)
            said = self._said[colour] = ";".join(near.get_ansi_codes())
        return said

    def _sgr(self, colour: int, *, bold: bool) -> str:
        if colour == FAINT:
            return "\x1b[0;2m"
        if colour == PLAIN:
            return "\x1b[0;1m" if bold else "\x1b[0m"
        prefix = "0;1;" if bold else "0;"
        return f"\x1b[{prefix}{self._code(colour)}m"

    def run(self, picture: Frame, first: int, last: int) -> str:
        """The cells of `picture` from `first` up to `last`, with whatever style changes they need."""
        if self._depth is None:
            return "".join(picture.chars[first:last])
        out: list[str] = []
        for cell in range(first, last):
            char = picture.chars[cell]
            if char != " ":
                state = (picture.ink[cell], picture.bold[cell])
                if state != self._state:
                    self._state = state
                    out.append(self._sgr(state[0], bold=state[1]))
            out.append(char)
        return "".join(out)

    def lift(self) -> str:
        """Go back to the terminal's own colour and weight."""
        self._state = (PLAIN, False)
        return tty_io.PLAIN if self._depth is not None else ""


def pen_for(console: Console) -> Pen:
    """A pen for what `console` can show: no colour at all if it has none, or has been asked for none."""
    return Pen(None if console.no_color else _DEPTHS.get(console.color_system or ""))


def _spans(old: Frame | None, new: Frame, base: int) -> list[tuple[int, int]]:
    """The runs of cells that differ in the row starting at `base`: non-blank prefix if there is no `old`."""
    end = base + new.width
    if old is None:
        while end > base and new.chars[end - 1] == " ":
            end -= 1
        return [] if end == base else [(base, end)]
    if (
        old.chars[base:end] == new.chars[base:end]
        and old.ink[base:end] == new.ink[base:end]
        and old.bold[base:end] == new.bold[base:end]
    ):
        return []
    spans: list[tuple[int, int]] = []
    start = -1
    for cell in range(base, end):
        char = new.chars[cell]
        same = char == old.chars[cell] and (
            char == " " or (new.ink[cell] == old.ink[cell] and new.bold[cell] == old.bold[cell])
        )
        if same and start >= 0:
            spans.append((start, cell))
            start = -1
        elif not same and start < 0:
            start = cell
    if start >= 0:
        spans.append((start, end))
    return spans


def strokes(old: Frame | None, new: Frame, pen: Pen) -> str:
    """What to send a terminal showing `old`, its cursor on the line below, so that it shows `new`.

    Only the cells that differ are sent, and the cursor is left where it was.
    """
    out: list[str] = []
    at = new.height
    for row in range(new.height):
        base = row * new.width
        for first, last in _spans(old, new, base):
            if row != at:
                out.append(f"\x1b[{at - row}A" if row < at else f"\x1b[{row - at}B")
                at = row
            out.append(f"\x1b[{first - base + 1}G{pen.run(new, first, last)}")
    if at != new.height:
        out.append(f"{pen.lift()}\x1b[{new.height - at}B\r")
    return "".join(out)


def _colour(colour: int) -> Color | None:
    return None if colour < 0 else Color.from_rgb(colour >> 16, colour >> 8 & 255, colour & 255)


def still(picture: Frame) -> Text:
    """A frame as text for Rich to print, which fits the colours to whatever its terminal can show."""
    text = Text(no_wrap=True, overflow="ignore")
    styles: dict[tuple[int, bool], Style] = {}
    for base in range(0, len(picture.chars), picture.width):
        end = base + picture.width
        while end > base and picture.chars[end - 1] == " ":
            end -= 1
        start, key = base, (PLAIN, False)
        for cell in range(base, end + 1):
            here = key
            if cell < end and picture.chars[cell] != " ":
                here = (picture.ink[cell], picture.bold[cell])
            if here != key or cell == end:
                colour, is_bold = key
                style = styles.setdefault(
                    key, Style(color=_colour(colour), bold=is_bold, dim=colour == FAINT)
                )
                text.append("".join(picture.chars[start:cell]), style)
                start, key = cell, here
        if base + picture.width < len(picture.chars):
            text.append("\n")
    return text


def _append_caption(text: Text, caption: str, sep: str) -> None:
    if not caption:
        return
    name, _, rest = caption.partition(" ")
    if sep:
        text.append(sep, Style(color=_colour(SLATE)))
    text.append(name, Style(color=_colour(LILAC), bold=True))
    if rest:
        text.append(f" {rest}", Style(bold=True))


def _full_mark(caption: str, lamp: str, sep: str) -> Text:
    text = Text(no_wrap=True, overflow="ignore")
    text.append("  ")
    text.append(lamp, Style(color=_colour(TEAL), bold=True))
    text.append("  ")
    for place, letter in enumerate("CHAOS"):
        text.append(f"{letter} ", Style(color=_colour(ramp(WARM_STOPS, place / 4)), bold=True))
    text.append(" TO  ", Style(color=_colour(LILAC), bold=True))
    for place, letter in enumerate("MODEL"):
        text.append(f"{letter} ", Style(color=_colour(mix(CHASSIS, CYAN, place / 4)), bold=True))
    _append_caption(text, caption, sep)
    return text


def _compact_mark(caption: str, lamp: str, sep: str, *, padded: bool) -> Text:
    text = Text(no_wrap=True, overflow="ignore")
    if padded:
        text.append("  ")
    text.append(lamp, Style(color=_colour(TEAL), bold=True))
    text.append("  " if padded else " ")
    text.append("CHAOS", Style(color=_colour(WARM_STOPS[1]), bold=True))
    text.append(" TO ", Style(color=_colour(LILAC), bold=True))
    text.append("MODEL", Style(color=_colour(CYAN), bold=True))
    _append_caption(text, caption, sep)
    return text


def mark(caption: str, *, ascii_only: bool = False, max_width: int | None = None) -> Text:
    """The Signal Deck mark in one line: for a small terminal and for the head of subcommand help."""
    clean = caption.encode("ascii", "replace").decode("ascii") if ascii_only else caption
    lamp = "*" if ascii_only else "◉"
    sep = " - " if ascii_only else " · "
    if max_width is None:
        return _full_mark(clean, lamp, sep)
    if max_width >= _MARK_FULL_WIDTH:
        full = _full_mark(clean, lamp, sep)
        if full.cell_len <= max_width:
            return full
    if max_width >= _MARK_MIN_WIDTH:
        for padded in (True, False):
            compact = _compact_mark(clean, lamp, sep, padded=padded)
            if compact.cell_len <= max_width:
                return compact
    tiny = Text(no_wrap=True, overflow="ignore")
    tiny.append(lamp, Style(color=_colour(TEAL), bold=True))
    if clean:
        tiny.append(" ")
        _append_caption(tiny, clean, "")
    tiny.truncate(max(max_width, 0), overflow="crop")
    return tiny


def show(opening: Scene, console: Console) -> None:
    """Print `opening` at rest."""
    console.print(still(frame(opening)), soft_wrap=True)


def can_play(console: Console, keys: int | None) -> bool:
    """Whether the opening may move: only on a real terminal, in the foreground, with someone at it."""
    return tty_io.is_foreground_tty(console, keys)


def _room(out: IO[str], target: Scene | Frame) -> bool:
    size = tty_io.terminal_size(out)
    return size is not None and size.columns >= target.width and size.lines > target.height


def _fallback_mark(opening: Scene, console: Console) -> None:
    size = tty_io.terminal_size(console.file)
    width = size.columns if size is not None and size.columns > 0 else console.width
    ascii_only = "utf" not in (console.encoding or "").lower()
    with suppress(OSError):
        console.print(mark(opening.caption, ascii_only=ascii_only, max_width=width), soft_wrap=True)


def _roll(opening: Scene, out: IO[str], pen: Pen, keys: int, caught: list[int]) -> bool:
    began = due = time.monotonic()
    shown: Frame | None = None
    hurried = tty_io.key_ready(keys, 0.0)
    while True:
        now = time.monotonic() - began
        last = hurried or bool(caught) or now >= opening.end
        picture = frame(opening, None if last else now)
        if tty_io.RESIZED in caught:
            if _room(out, picture):
                clear = f"\x1b[{opening.height}A" + "\x1b[2K\r\n" * opening.height
                out.write(f"{tty_io.HOLD}{clear}{strokes(None, picture, pen)}{tty_io.RELEASE}")
                out.flush()
                return False
            out.write(f"{tty_io.HOLD}\x1b[{opening.height}A\r\x1b[0J{tty_io.RELEASE}")
            out.flush()
            return True
        out.write(f"{tty_io.HOLD}{strokes(shown, picture, pen)}{tty_io.RELEASE}")
        out.flush()
        if last:
            return False
        shown = picture
        due = max(due + _TICK, time.monotonic() - _TICK)
        hurried = tty_io.key_ready(keys, due - time.monotonic())


def play(opening: Scene, console: Console, keys: int) -> None:
    """Play `opening` in the rows below the cursor, and leave it at rest with the cursor under it.

    `keys` is the terminal's input. It is watched, and never read.
    """
    out = console.file
    if not _room(out, opening):
        _fallback_mark(opening, console)
        return
    shrunk = False
    with suppress(OSError, termios.error), tty_io.held_signals() as caught, tty_io.cbreak_keys(keys):
        try:
            out.write(tty_io.HIDE_CURSOR + "\n" * opening.height)
            shrunk = _roll(opening, out, pen_for(console), keys, caught)
        finally:
            out.write(tty_io.RESTORE_TTY)
            out.flush()
    if shrunk:
        _fallback_mark(opening, console)
