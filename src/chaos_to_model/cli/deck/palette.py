from chaos_to_model.cli.opening.palette import (
    CHASSIS as BLUE,
)
from chaos_to_model.cli.opening.palette import (
    CORAL,
    CYAN,
    FAINT,
    GOLD,
    GREEN,
    GUTTER,
    ICE,
    IRIS,
    LILAC,
    MAGENTA,
    ORANGE,
    PLAIN,
    SLATE,
    TEAL,
    WHITE,
    mix,
    ramp,
)
from chaos_to_model.cli.opening.palette import (
    NIGHT as BG,
)

DEEP = 0x16161E
VOID = 0x11121A
STORM = 0x1F2335
PANEL = BG
SEL = 0x283457
LINE = 0x292E42
DIM = 0x737AA2
BODY = 0xA9B1D6
CYAN2 = 0x94D7FF
NEON = 0xFF2E97
NEON_HOT = 0xFF6EC0
SHELL = 0x24283B
SHELL_HI = 0x394B70
BLUE0 = 0x3D59A1
BORDER = 0x414868
HUB_DIM = 0x545C7E
CAS_VOID = 0x0D0D13
TAPE = 0x7B6343
TAPE_HI = 0xBA935B
TRAP = 0x2E3853
RIM = 0x1C1D2A
KEEP = -1

WARM_RAMP = (GOLD, ORANGE, CORAL, NEON)
COOL_RAMP = (BLUE, CYAN, ICE)
TRACE_RAMP = (GOLD, ORANGE, CORAL, NEON, LILAC, BLUE, CYAN)
VU_RAMP = (TEAL, GREEN, GOLD, ORANGE, CORAL)
HOP_COLORS = (GOLD, ORANGE, NEON, LILAC, CYAN)
CASCADE_HOP_COLORS = (ORANGE, GOLD, MAGENTA, BLUE, CYAN)
TILE_17_COLS: tuple[int, ...] = (
    0xD4A27E,
    0xDA9A82,
    0xDF9288,
    0xE18B92,
    0xDF879D,
    0xDA86A8,
    0xD387B5,
    0xC88CC4,
    0xBC92D4,
    0xAE99E0,
    0x9FA1E8,
    0x90AAEC,
    0x85B2EC,
    0x7FB9E8,
    0x7EBFE3,
    0x80C4DF,
    0x86C9DB,
)

__all__ = [
    "BG",
    "BLUE",
    "BLUE0",
    "BODY",
    "BORDER",
    "CASCADE_HOP_COLORS",
    "CAS_VOID",
    "COOL_RAMP",
    "CORAL",
    "CYAN",
    "CYAN2",
    "DEEP",
    "DIM",
    "FAINT",
    "GOLD",
    "GREEN",
    "GUTTER",
    "HOP_COLORS",
    "HUB_DIM",
    "ICE",
    "IRIS",
    "KEEP",
    "LILAC",
    "LINE",
    "MAGENTA",
    "NEON",
    "NEON_HOT",
    "ORANGE",
    "PANEL",
    "PLAIN",
    "RIM",
    "SEL",
    "SHELL",
    "SHELL_HI",
    "SLATE",
    "STORM",
    "TAPE",
    "TAPE_HI",
    "TEAL",
    "TILE_17_COLS",
    "TRACE_RAMP",
    "TRAP",
    "VOID",
    "VU_RAMP",
    "WARM_RAMP",
    "WHITE",
    "mix",
    "ramp",
]
