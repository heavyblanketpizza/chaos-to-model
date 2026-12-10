import fcntl
import io
import os
import pty
import re
import select
import signal
import struct
import termios
import threading
import time
from collections.abc import Callable, Generator
from importlib.metadata import version
from types import FrameType
from typing import IO, Any, cast

import pytest
from rich.color import ColorSystem
from rich.console import Console
from typer.testing import CliRunner

from chaos_to_model.cli import opening
from chaos_to_model.cli.app import app
from chaos_to_model.cli.opening import face, scene, terminal
from chaos_to_model.cli.opening.palette import TEAL

runner = CliRunner()
_SEQUENCE = re.compile(r"\x1b\[([?0-9;]*)([A-Za-z])")
_COLOUR = re.compile(r"\x1b\[[0-9;]*m")
_FRAME = "\x1b[?2026h"
_GROUND = re.compile(r"\x1b\[(?:[0-9;]*;)?4[0-9]")
_TICKS = 60


class _Screen:
    """Minimal terminal emulator to replay opening strokes: text and cursor moves."""

    def __init__(self, width: int, below: int = 0) -> None:
        self.width = width
        self.lines = [[" "] * width for _ in range(below + 1)]
        self.row, self.col = below, 0
        self.cursor_shown = True

    def feed(self, text: str) -> None:
        at = 0
        while at < len(text):
            match = _SEQUENCE.match(text, at)
            if match:
                self._command(match.group(1), match.group(2))
                at = match.end()
                continue
            char = text[at]
            if char == "\r":
                self.col = 0
            elif char == "\n":
                self.row += 1
                if self.row == len(self.lines):
                    self.lines.append([" "] * self.width)
            else:
                self.lines[self.row][self.col] = char
                self.col += 1
            at += 1

    def _command(self, argument: str, final: str) -> None:
        count = int(argument) if argument.isdigit() else 1
        if final == "A":
            self.row -= count
        elif final == "B":
            self.row += count
        elif final == "G":
            self.col = count - 1
        elif argument == "?25":
            self.cursor_shown = final == "h"
        else:
            assert final == "m" or argument == "?2026", f"unexpected \\x1b[{argument}{final}"
        assert 0 <= self.row < len(self.lines)

    def text(self, top: int, rows: int) -> str:
        return "\n".join("".join(line).rstrip() for line in self.lines[top : top + rows])


def _console(*, width: int = 100, height: int = 40) -> tuple[Console, io.StringIO]:
    buffer = io.StringIO()
    console = Console(file=buffer, width=width, height=height, force_terminal=True, color_system="truecolor")
    return console, buffer


def _scene(columns: int = 100, lines: int = 40, seed: int = 7, caption: str = "c2m 0.0.0") -> scene.Scene:
    layout = scene.layout_for(columns, lines)
    assert layout is not None
    return scene.scene(layout, seed, caption=caption)


def test_both_arcade_faces_are_cut_in_quarters_with_uniform_letter_widths() -> None:
    for cut, expected_rows in ((face.ARCADE_7, 7), (face.COMPACT_5, 5)):
        assert set(cut) == set("CHAOSMDELT")
        for letter, rows in cut.items():
            assert len(rows) == expected_rows, letter
            assert len({len(row) for row in rows}) == 1, letter
            assert set("".join(rows)) <= set(face.QUARTERS), letter
            assert rows[-1].strip(), letter


def test_layout_picks_full_compact_or_none_for_terminal_room() -> None:
    assert scene.layout_for(120, 40) is scene.Layout.FULL
    assert scene.layout_for(100, 20) is scene.Layout.FULL
    assert scene.layout_for(99, 30) is scene.Layout.COMPACT
    assert scene.layout_for(80, 18) is scene.Layout.COMPACT
    assert scene.layout_for(79, 40) is None
    assert scene.layout_for(100, 17) is None


@pytest.mark.parametrize(("columns", "lines"), [(100, 40), (80, 24)])
def test_one_seed_gives_one_opening_and_converges_to_still_rest_frame(columns: int, lines: int) -> None:
    first = _scene(columns=columns, lines=lines, seed=5, caption="c2m 9.9.9")
    again = _scene(columns=columns, lines=lines, seed=5, caption="c2m 9.9.9")
    other = _scene(columns=columns, lines=lines, seed=6, caption="c2m 9.9.9")

    for at in (0.0, 0.35, 1.3, None):
        assert scene.frame(first, at) == scene.frame(again, at)

    assert scene.frame(first, 0.35).chars != scene.frame(other, 0.35).chars

    rest = scene.frame(first)
    assert scene.frame(first, first.end) == rest
    assert scene.frame(first, first.end + 5.0) == rest
    assert rest == scene.frame(other)

    text = rest.text()
    assert "CHAOS-TO-MODEL" in text
    assert "SIGNAL DECK" in text
    assert "LOCKED" in text
    assert "READY · c2m 9.9.9" in text
    assert "(◎)" in text
    assert not text.splitlines()[0].strip()

    early_text = scene.frame(first, 0.25).text()
    assert "SYNCING" in early_text
    assert "LOAD" in early_text
    assert any(reel in early_text for reel in ("(◴)", "(◷)", "(◶)", "(◵)"))

    lamp = rest.chars.index("◉")
    assert rest.ink[lamp] == TEAL


@pytest.mark.parametrize(("columns", "lines"), [(100, 40), (80, 24)])
def test_oversized_caption_stays_inside_the_trapezoid_bay(columns: int, lines: int) -> None:
    sc = _scene(columns=columns, lines=lines, caption="c2m 0.1.0.dev12+g1a2b3c4d5e6f7")
    rest = scene.frame(sc)
    footer_row = sc.height - 2
    line = "".join(rest.chars[footer_row * sc.width : (footer_row + 1) * sc.width])
    assert line.count("\u2571") == 1
    assert line.count("\u2572") == 1
    assert line.count("◈") == 2
    assert "READY · c2m" in line


@pytest.mark.parametrize(("columns", "lines"), [(100, 40), (80, 24)])
def test_strokes_replayed_frame_by_frame_leave_exactly_the_rest_frame(columns: int, lines: int) -> None:
    sc = _scene(columns=columns, lines=lines)
    pen = terminal.Pen(ColorSystem.TRUECOLOR)
    screen = _Screen(sc.width, below=sc.height)
    shown: scene.Frame | None = None
    for tick in range(round(sc.end * _TICKS) + 1):
        picture = scene.frame(sc, tick / _TICKS)
        screen.feed(terminal.strokes(shown, picture, pen))
        assert (screen.row, screen.col) == (sc.height, 0)
        shown = picture
    rest = scene.frame(sc)
    screen.feed(terminal.strokes(shown, rest, pen))
    assert screen.text(0, sc.height) == rest.text()
    assert terminal.strokes(rest, rest, pen) == ""


def test_the_pen_speaks_only_the_colours_a_terminal_has_and_never_paints_the_ground() -> None:
    sc = _scene(seed=1)
    for picture in (scene.frame(sc, 0.5), scene.frame(sc, 1.3), scene.frame(sc)):
        truecolor = terminal.strokes(None, picture, terminal.Pen(ColorSystem.TRUECOLOR))
        assert "38;2;" in truecolor
        assert not _GROUND.search(truecolor)
        eight_bit = terminal.strokes(None, picture, terminal.Pen(ColorSystem.EIGHT_BIT))
        assert "38;5;" in eight_bit
        assert "38;2;" not in eight_bit
        assert not _GROUND.search(eight_bit)
        assert not _COLOUR.search(terminal.strokes(None, picture, terminal.Pen(None)))


def test_at_rest_through_rich_and_in_one_line() -> None:
    sc = _scene(seed=2, caption="c2m 1.2.3")
    rest = scene.frame(sc)
    still = terminal.still(rest)
    assert "\n".join(line.rstrip() for line in still.plain.split("\n")) == rest.text()
    console, buffer = _console()
    terminal.show(sc, console)
    assert "38;2;" in buffer.getvalue()
    assert not _GROUND.search(buffer.getvalue())
    line = terminal.mark("c2m 1.2.3").plain
    assert "C H A O S" in line
    assert " TO " in line
    assert "M O D E L" in line
    assert line.endswith("c2m 1.2.3")


@pytest.fixture
def plain_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("C2M_OPENING", "CI", "NO_COLOR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")


@pytest.mark.usefixtures("plain_environment")
def test_greet_holds_still_where_it_cannot_move_and_steps_aside_where_it_should(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipe = io.StringIO()
    opening.greet(Console(file=pipe, width=100), front_door=True)
    assert not pipe.getvalue()

    console, buffer = _console(width=100, height=40)
    opening.greet(console, front_door=True)
    assert _FRAME not in buffer.getvalue()
    assert "38;2;" in buffer.getvalue()
    assert not _GROUND.search(buffer.getvalue())
    assert buffer.getvalue().count("\n") == 18

    console, buffer = _console(width=80, height=24)
    opening.greet(console, front_door=True)
    assert buffer.getvalue().count("\n") == 16
    assert "SIGNAL DECK" in _COLOUR.sub("", buffer.getvalue())

    console, buffer = _console()
    opening.greet(console, front_door=False)
    assert buffer.getvalue().count("\n") == 1
    assert "M O D E L" in _COLOUR.sub("", buffer.getvalue())

    for small in (_console(width=60), _console(height=12)):
        console, buffer = small
        opening.greet(console, front_door=True)
        assert buffer.getvalue().count("\n") == 1

    monkeypatch.setenv("TERM", "dumb")
    console, buffer = _console()
    opening.greet(console, front_door=True)
    assert buffer.getvalue().count("\n") == 1
    monkeypatch.setenv("TERM", "xterm-256color")

    monkeypatch.setenv("C2M_OPENING", "off")
    console, buffer = _console()
    opening.greet(console, front_door=True)
    opening.greet(console, front_door=False)
    assert not buffer.getvalue()


@pytest.mark.usefixtures("plain_environment")
def test_the_opening_command_its_old_name_and_bare_c2m_off_a_terminal() -> None:
    for name in ("opening", "banner"):
        result = runner.invoke(app, [name, "--seed", "4"])
        assert result.exit_code == 0, result.output
        assert "SIGNAL DECK" in result.output
        assert "c2m " in result.output
        assert "\u2588\u2588" in result.output
        assert not _COLOUR.search(result.output)
    listed = runner.invoke(app, ["--help"]).output
    assert "opening" in listed
    assert "banner" not in listed

    bare = runner.invoke(app, [])
    assert bare.exit_code == 2
    plain_bare = _COLOUR.sub("", bare.output).lstrip()
    assert plain_bare.startswith("Usage")
    assert "SIGNAL DECK" not in plain_bare


@pytest.fixture
def terminal_pair() -> Generator[tuple[int, int]]:
    """A pseudo-terminal 100 wide and 40 high: the side a terminal reads from, and the program's side."""
    screen_side, program_side = pty.openpty()
    fcntl.ioctl(program_side, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 100, 0, 0))
    yield screen_side, program_side
    os.close(screen_side)
    os.close(program_side)


def _play(sc: scene.Scene, screen_side: int, program_side: int) -> str:
    received = bytearray()
    finished = threading.Event()

    def watch() -> None:
        while True:
            if select.select([screen_side], [], [], 0.05)[0]:
                received.extend(os.read(screen_side, 65536))
            elif finished.is_set():
                return

    watcher = threading.Thread(target=watch)
    watcher.start()
    with os.fdopen(os.dup(program_side), "w", encoding="utf-8") as out:
        console = Console(file=out, width=100, height=40, force_terminal=True, color_system="truecolor")
        terminal.play(sc, console, program_side)
    finished.set()
    watcher.join()
    return received.decode()


def _modes(fd: int) -> list[Any]:
    """A terminal's modes, less the note macOS makes when it goes back to lines that input is waiting."""
    modes = termios.tcgetattr(fd)
    modes[3] &= ~getattr(termios, "PENDIN", 0)
    return modes


def _after(seconds: float, action: Callable[[], object]) -> threading.Timer:
    timer = threading.Timer(seconds, action)
    timer.start()
    return timer


def _read_line(fd: int, *, timeout: float = 2.0) -> bytes:
    buf = bytearray()
    deadline = time.monotonic() + timeout
    while not buf.endswith(b"\n"):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
            break
        chunk = os.read(fd, 16)
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def test_it_plays_in_place_and_leaves_the_terminal_as_it_found_it(terminal_pair: tuple[int, int]) -> None:
    screen_side, program_side = terminal_pair
    sc = _scene()
    modes = _modes(program_side)
    interrupt = signal.getsignal(signal.SIGINT)
    began = time.monotonic()
    sent = _play(sc, screen_side, program_side)
    assert time.monotonic() - began >= sc.end
    assert sent.count(_FRAME) > sc.end * _TICKS / 2
    screen = _Screen(sc.width)
    screen.feed(sent)
    assert screen.text(0, sc.height) == scene.frame(sc).text()
    assert (screen.row, screen.col) == (sc.height, 0)
    assert screen.cursor_shown
    assert _modes(program_side) == modes
    assert signal.getsignal(signal.SIGINT) is interrupt


def test_keys_typed_before_it_starts_skip_the_motion_and_are_kept(terminal_pair: tuple[int, int]) -> None:
    screen_side, program_side = terminal_pair
    os.write(screen_side, b"ls\n")
    sent = _play(_scene(), screen_side, program_side)
    assert sent.count(_FRAME) == 1
    assert os.read(program_side, 16) == b"ls\n"


def test_a_key_in_the_middle_ends_the_motion_at_once_and_is_kept(terminal_pair: tuple[int, int]) -> None:
    screen_side, program_side = terminal_pair
    sc = _scene()
    _after(0.4, lambda: os.write(screen_side, b"q"))
    began = time.monotonic()
    sent = _play(sc, screen_side, program_side)
    assert time.monotonic() - began < sc.end / 2
    screen = _Screen(sc.width)
    screen.feed(sent)
    assert screen.text(0, sc.height) == scene.frame(sc).text()
    os.write(screen_side, b"\n")
    assert _read_line(program_side) == b"q\n"


def test_a_signal_waits_for_the_frame_in_hand_and_is_then_passed_on(terminal_pair: tuple[int, int]) -> None:
    screen_side, program_side = terminal_pair
    sc = _scene()
    heard: list[int] = []

    def listen(signum: int, _frame: FrameType | None) -> None:
        heard.append(signum)

    before = signal.signal(signal.SIGTERM, listen)
    try:
        _after(0.4, lambda: os.kill(os.getpid(), signal.SIGTERM))
        sent = _play(sc, screen_side, program_side)
    finally:
        signal.signal(signal.SIGTERM, before)
    assert heard == [signal.SIGTERM]
    screen = _Screen(sc.width)
    screen.feed(sent)
    assert screen.text(0, sc.height) == scene.frame(sc).text()
    assert screen.cursor_shown


class _ResizableScreen(_Screen):
    """Terminal emulator that also understands erase-line (`2K`) and erase-below (`0J`)."""

    def _command(self, argument: str, final: str) -> None:
        if final == "K" and argument in ("", "0", "2"):
            start = 0 if argument == "2" else self.col
            self.lines[self.row][start:] = [" "] * (self.width - start)
            return
        if final == "J" and argument in ("", "0"):
            self.lines[self.row][self.col :] = [" "] * (self.width - self.col)
            for row in range(self.row + 1, len(self.lines)):
                self.lines[row] = [" "] * self.width
            return
        super()._command(argument, final)


class _TrackingScreen(_Screen):
    """Terminal emulator that records every row, rightmost column, and rightmost char written to."""

    def __init__(self, width: int, below: int = 0) -> None:
        super().__init__(width, below=below)
        self.touched_rows: set[int] = set()
        self.max_col = -1
        self.last_written: dict[int, tuple[int, str]] = {}

    def feed(self, text: str) -> None:
        at = 0
        while at < len(text):
            match = _SEQUENCE.match(text, at)
            if match:
                self._command(match.group(1), match.group(2))
                at = match.end()
                continue
            char = text[at]
            if char == "\r":
                self.col = 0
            elif char == "\n":
                self.row += 1
            else:
                self.touched_rows.add(self.row)
                self.max_col = max(self.max_col, self.col)
                prev = self.last_written.get(self.row)
                if prev is None or self.col >= prev[0]:
                    self.last_written[self.row] = (self.col, char)
                self.lines[self.row][self.col] = char
                self.col += 1
            at += 1


class _NoFileno:
    encoding = "utf-8"

    def write(self, _text: str) -> int:
        return 0

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return True


def _set_pty_size(fd: int, columns: int, lines: int) -> None:
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", lines, columns, 0, 0))


def _capture_pty(screen_side: int, action: Callable[[], object]) -> str:
    received = bytearray()
    finished = threading.Event()

    def watch() -> None:
        while True:
            if select.select([screen_side], [], [], 0.05)[0]:
                received.extend(os.read(screen_side, 65536))
            elif finished.is_set():
                return

    watcher = threading.Thread(target=watch)
    watcher.start()
    try:
        action()
    finally:
        finished.set()
        watcher.join()
    return received.decode()


@pytest.mark.usefixtures("plain_environment")
def test_non_utf8_console_renders_pure_ascii_mark_without_encoding_error() -> None:
    runners: tuple[Callable[[Console], None], ...] = (
        lambda c: opening.perform(c, seed=3),
        lambda c: opening.greet(c, front_door=False),
    )
    for run in runners:
        raw = io.BytesIO()
        stream = io.TextIOWrapper(raw, encoding="ascii", errors="strict")
        console = Console(file=stream, width=100, height=40, force_terminal=True, color_system="truecolor")
        run(console)
        stream.flush()
        rendered = _COLOUR.sub("", raw.getvalue().decode("ascii"))
        assert rendered.isascii()
        assert rendered.count("\n") == 1
        assert "*" in rendered
        assert " - " in rendered
        assert "c2m " in rendered
        assert "◉" not in rendered
        assert "·" not in rendered


@pytest.mark.usefixtures("plain_environment")
def test_narrow_mark_fits_within_console_width() -> None:
    for width in (30, 25, 16, 8):
        for ascii_only in (False, True):
            line = terminal.mark("c2m 0.1.0", ascii_only=ascii_only, max_width=width).plain
            assert len(line) <= width
            assert "\n" not in line
            if ascii_only:
                assert line.isascii()
    compact = terminal.mark("c2m 0.1.0", max_width=30).plain
    assert "CHAOS TO MODEL" in compact
    assert "c2m 0.1.0" in compact
    long_caption = terminal.mark("c2m 0.1.0.dev12+g1a2b3c4d5e6f7", max_width=30).plain
    assert len(long_caption) <= 30

    runners: tuple[Callable[[Console], None], ...] = (
        lambda c: opening.perform(c, seed=1),
        lambda c: opening.greet(c, front_door=False),
    )
    for run in runners:
        console, buffer = _console(width=30, height=20)
        run(console)
        stripped = _COLOUR.sub("", buffer.getvalue())
        assert stripped.count("\n") == 1
        assert len(stripped.rstrip("\n")) <= 30


@pytest.mark.usefixtures("plain_environment")
def test_columns_and_lines_env_mismatch_uses_real_pty_size_for_animated_play(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    screen_side, program_side = pty.openpty()

    def same_pgrp(_fd: int) -> int:
        return os.getpgrp()

    try:
        _set_pty_size(program_side, columns=80, lines=24)
        monkeypatch.setenv("COLUMNS", "120")
        monkeypatch.setenv("LINES", "40")
        monkeypatch.setattr(opening, "_keys", lambda: program_side)
        monkeypatch.setattr(os, "tcgetpgrp", same_pgrp)

        def run() -> None:
            with os.fdopen(os.dup(program_side), "w", encoding="utf-8") as out:
                console = Console(file=out, force_terminal=True, color_system="truecolor")
                assert (console.width, console.height) == (120, 40)
                opening.perform(console, seed=7)

        timer = _after(0.15, lambda: os.write(screen_side, b"q"))
        try:
            sent = _capture_pty(screen_side, run)
        finally:
            timer.cancel()
        assert _FRAME in sent
        screen = _Screen(80)
        screen.feed(sent)
        caption = f"c2m {version('chaos-to-model')}"
        expected = scene.frame(_scene(columns=80, lines=24, seed=7, caption=caption)).text()
        assert screen.text(0, 16) == expected
        assert screen.cursor_shown
        os.write(screen_side, b"\n")
        assert _read_line(program_side) == b"q\n"
    finally:
        os.close(screen_side)
        os.close(program_side)


def test_play_falls_back_to_mark_without_hiding_cursor_when_pty_lacks_room(
    terminal_pair: tuple[int, int],
) -> None:
    screen_side, program_side = terminal_pair
    _set_pty_size(program_side, columns=60, lines=15)
    sent = _play(_scene(columns=100, lines=40), screen_side, program_side)
    assert _FRAME not in sent
    assert "\x1b[?25l" not in sent
    stripped = _COLOUR.sub("", sent).replace("\r\n", "\n")
    assert stripped.count("\n") == 1
    assert len(stripped.rstrip("\n")) <= 60
    assert "c2m 0.0.0" in stripped


def test_sigwinch_shrinking_below_room_clears_frame_and_renders_fallback_mark(
    terminal_pair: tuple[int, int],
) -> None:
    screen_side, program_side = terminal_pair
    sc = _scene()
    modes = _modes(program_side)
    previous = signal.getsignal(signal.SIGWINCH)

    def shrink() -> None:
        _set_pty_size(program_side, columns=60, lines=14)
        os.kill(os.getpid(), signal.SIGWINCH)

    timer = _after(0.25, shrink)
    try:
        sent = _play(sc, screen_side, program_side)
    finally:
        timer.cancel()

    assert "\x1b[0J" in sent
    screen = _ResizableScreen(sc.width)
    screen.feed(sent)
    row_zero = "".join(screen.lines[0]).rstrip()
    assert "C H A O S" in row_zero
    assert "M O D E L" in row_zero
    assert "c2m 0.0.0" in row_zero
    assert len(row_zero) <= 60
    below = screen.text(1, sc.height)
    assert not below.strip()
    assert screen.cursor_shown
    assert _modes(program_side) == modes
    assert signal.getsignal(signal.SIGWINCH) is previous


def test_sigwinch_keeping_room_redraws_clean_rest_frame(terminal_pair: tuple[int, int]) -> None:
    screen_side, program_side = terminal_pair
    sc = _scene()
    modes = _modes(program_side)

    def widen() -> None:
        _set_pty_size(program_side, columns=110, lines=30)
        os.kill(os.getpid(), signal.SIGWINCH)

    timer = _after(0.25, widen)
    try:
        sent = _play(sc, screen_side, program_side)
    finally:
        timer.cancel()

    assert "\x1b[2K" in sent
    screen = _ResizableScreen(sc.width)
    screen.feed(sent)
    rendered = screen.text(0, sc.height)
    assert rendered == scene.frame(sc).text()
    assert "LOCKED" in rendered
    assert "SYNCING" not in rendered
    assert (screen.row, screen.col) == (sc.height, 0)
    assert screen.cursor_shown
    assert _modes(program_side) == modes


@pytest.mark.parametrize(("columns", "lines"), [(100, 40), (80, 24)])
def test_frame_zero_spans_trim_trailing_spaces_and_skip_blank_top_row(columns: int, lines: int) -> None:
    sc = _scene(columns=columns, lines=lines)
    pen = terminal.Pen(ColorSystem.TRUECOLOR)
    for picture in (scene.frame(sc, 0.0), scene.frame(sc)):
        screen = _TrackingScreen(picture.width, below=picture.height)
        screen.feed(terminal.strokes(None, picture, pen))
        assert 0 not in screen.touched_rows
        assert screen.max_col < picture.width - 1
        assert screen.last_written
        for col, char in screen.last_written.values():
            assert col < picture.width - 1
            assert char != " "


@pytest.mark.usefixtures("plain_environment")
def test_empty_term_falls_back_to_mark_and_can_play_tolerates_missing_fileno(
    monkeypatch: pytest.MonkeyPatch,
    terminal_pair: tuple[int, int],
) -> None:
    _screen_side, program_side = terminal_pair

    for term in ("", None):
        if term is None:
            monkeypatch.delenv("TERM", raising=False)
        else:
            monkeypatch.setenv("TERM", term)
        console, buffer = _console()
        opening.greet(console, front_door=True)
        assert buffer.getvalue().count("\n") == 1
        assert "M O D E L" in _COLOUR.sub("", buffer.getvalue())

    monkeypatch.setenv("TERM", "xterm-256color")
    no_fileno_console = Console(file=cast("IO[str]", _NoFileno()), force_terminal=True)
    assert terminal.can_play(no_fileno_console, program_side) is False
