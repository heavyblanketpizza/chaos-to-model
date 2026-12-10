"""Quarter-block retro-arcade display faces for the Signal Deck Boss Cabinet opening."""

from collections.abc import Mapping
from dataclasses import dataclass

QUARTERS = " ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█"


@dataclass(frozen=True, slots=True)
class GlyphCell:
    """One inked character cell inside a rendered word."""

    row: int
    col: int
    char: str
    letter: int
    dy: int


ARCADE_7: dict[str, tuple[str, ...]] = {
    "C": (
        "▗█████",
        "██▛▀▀▀",
        "██    ",
        "██    ",
        "██    ",
        "██▙▄▄▄",
        "▝█████",
    ),
    "H": (
        "██  ██",
        "██  ██",
        "██  ██",
        "██████",
        "██  ██",
        "██  ██",
        "██  ██",
    ),
    "A": (
        "▗████▖",
        "██  ██",
        "██  ██",
        "██████",
        "██  ██",
        "██  ██",
        "██  ██",
    ),
    "O": (
        "▗████▖",
        "██  ██",
        "██  ██",
        "██  ██",
        "██  ██",
        "██  ██",
        "▝████▘",
    ),
    "S": (
        "▗█████",
        "██▛▀▀▀",
        "██▄▄▄ ",
        " ▀▀▀██",
        "    ██",
        "▄▄▄▟██",
        "█████▘",
    ),
    "T": (
        "██████",
        "▀▀██▀▀",
        "  ██  ",
        "  ██  ",
        "  ██  ",
        "  ██  ",
        "  ██  ",
    ),
    "M": (
        "██▙ ▟██",
        "███████",
        "██▜█▛██",
        "██ ▀ ██",
        "██   ██",
        "██   ██",
        "██   ██",
    ),
    "D": (
        "█████▖",
        "██  ██",
        "██  ██",
        "██  ██",
        "██  ██",
        "██  ██",
        "█████▘",
    ),
    "E": (
        "██████",
        "██    ",
        "██    ",
        "█████ ",
        "██    ",
        "██    ",
        "██████",
    ),
    "L": (
        "██   ",
        "██   ",
        "██   ",
        "██   ",
        "██   ",
        "██   ",
        "█████",
    ),
}

COMPACT_5: dict[str, tuple[str, ...]] = {
    "C": (
        "▗████",
        "██▛▀▀",
        "██   ",
        "██▙▄▄",
        "▝████",
    ),
    "H": (
        "██ ██",
        "██ ██",
        "█████",
        "██ ██",
        "██ ██",
    ),
    "A": (
        "▗███▖",
        "██ ██",
        "█████",
        "██ ██",
        "██ ██",
    ),
    "O": (
        "▗███▖",
        "██ ██",
        "██ ██",
        "██ ██",
        "▝███▘",
    ),
    "S": (
        "▗████",
        "██▄▄ ",
        " ▀▀██",
        "▄▄▄██",
        "████▘",
    ),
    "T": (
        "██████",
        "  ██  ",
        "  ██  ",
        "  ██  ",
        "  ██  ",
    ),
    "M": (
        "██▖▗██",
        "██▙▟██",
        "██▝▘██",
        "██  ██",
        "██  ██",
    ),
    "D": (
        "████▖",
        "██ ██",
        "██ ██",
        "██ ██",
        "████▘",
    ),
    "E": (
        "█████",
        "██   ",
        "████ ",
        "██   ",
        "█████",
    ),
    "L": (
        "██  ",
        "██  ",
        "██  ",
        "██  ",
        "████",
    ),
}


def word_cells(
    text: str,
    row: int,
    col: int,
    face: Mapping[str, tuple[str, ...]],
    *,
    gap: int = 1,
) -> tuple[GlyphCell, ...]:
    """Return every inked cell of `text` laid out in `face` starting at `(row, col)`."""
    cells: list[GlyphCell] = []
    cursor = col
    for index, letter in enumerate(text):
        art = face[letter]
        for dy, line in enumerate(art):
            for dx, char in enumerate(line):
                if char != " ":
                    cells.append(GlyphCell(row=row + dy, col=cursor + dx, char=char, letter=index, dy=dy))
        cursor += len(art[0]) + gap
    return tuple(cells)
