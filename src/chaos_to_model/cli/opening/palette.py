"""Tokyo Night Signal Deck color tokens and RGB interpolation helpers for the CLI opening."""

from collections.abc import Sequence

NIGHT = 0x1A1B26
GUTTER = 0x3B4261
SLATE = 0x565F89
CHASSIS = 0x7AA2F7
CYAN = 0x7DCFFF
ICE = 0xC0CAF5
LILAC = 0xBB9AF7
IRIS = 0x9AA0F7
ORANGE = 0xFF9E64
GOLD = 0xE0AF68
CORAL = 0xF7768E
MAGENTA = 0xE687CA
TEAL = 0x73DACA
GREEN = 0x9ECE6A
WHITE = 0xFFFFFF

PLAIN = -1
FAINT = -2
UNPAINTED = PLAIN

WARM_STOPS = (GOLD, ORANGE, CORAL, MAGENTA)
TO_STOPS = (MAGENTA, LILAC, IRIS, CHASSIS)
VU_STOPS = (TEAL, GREEN, GOLD, ORANGE, CORAL)


def mix(first: int, second: int, amount: float) -> int:
    """Linearly blend two 24-bit RGB colors."""
    weight = min(1.0, max(0.0, amount))
    red = (first >> 16) + ((second >> 16) - (first >> 16)) * weight
    green = (first >> 8 & 255) + ((second >> 8 & 255) - (first >> 8 & 255)) * weight
    blue = (first & 255) + ((second & 255) - (first & 255)) * weight
    return round(red) << 16 | round(green) << 8 | round(blue)


def ramp(stops: Sequence[int], position: float) -> int:
    """Interpolate evenly along a sequence of 24-bit RGB stops."""
    if len(stops) == 1:
        return stops[0]
    along = min(1.0, max(0.0, position)) * (len(stops) - 1)
    index = min(int(along), len(stops) - 2)
    return mix(stops[index], stops[index + 1], along - index)


COOL_STOPS = (CHASSIS, CYAN, mix(CYAN, ICE, 0.24))
