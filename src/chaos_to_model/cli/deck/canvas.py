"""CJK-safe terminal canvas, ANSI fg/bg encoder, and retro-arcade Signal Deck widgets."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from rich.cells import get_character_cell_size
from rich.color import Color, ColorSystem
from rich.console import Console
from rich.style import Style
from rich.text import Text

from chaos_to_model.cli.deck import fft_engine
from chaos_to_model.cli.deck import palette as pal
from chaos_to_model.cli.deck.fft_engine import FftMode, FftSnapshot
from chaos_to_model.inspection.deck import DeckElement

if TYPE_CHECKING:
    from chaos_to_model.cli.opening.scene import Frame as OpeningFrame

_PLAIN_SGR = "\x1b[0m"
_DEPTHS = {"standard": ColorSystem.STANDARD, "256": ColorSystem.EIGHT_BIT, "truecolor": ColorSystem.TRUECOLOR}

_BOX_STYLES: dict[str, tuple[str, str, str, str, str, str]] = {
    "round": ("╭", "╮", "╰", "╯", "─", "│"),
    "single": ("┌", "┐", "└", "┘", "─", "│"),
    "heavy": ("┏", "┓", "┗", "┛", "━", "┃"),
    "double": ("╔", "╗", "╚", "╝", "═", "║"),
}

STAGES_17: tuple[str, ...] = (
    "ING",
    "PRO",
    "SCR",
    "PAR",
    "ESC",
    "FLA",
    "COM",
    "LAN",
    "PII",
    "QUA",
    "SKE",
    "CAT",
    "CLU",
    "CTX",
    "SYN",
    "VET",
    "JDG",
)

REEL_FRAMES: tuple[str, ...] = ("◴", "◷", "◶", "◵")
REEL_IDLE = "◎"
VU_BLOCKS = "▁▂▃▄▅▆▇█"

LCD_3: dict[str, tuple[str, str, str]] = {
    "0": ("┏━┓", "┃ ┃", "┗━┛"),
    "1": (" ╻ ", " ┃ ", " ╹ "),
    "2": ("╺━┓", "┏━┛", "┗━╸"),
    "3": ("╺━┓", " ━┫", "╺━┛"),
    "4": ("╻ ╻", "┗━┫", "  ╹"),
    "5": ("┏━╸", "┗━┓", "╺━┛"),
    "6": ("┏━╸", "┣━┓", "┗━┛"),
    "7": ("╺━┓", "  ┃", "  ╹"),
    "8": ("┏━┓", "┣━┫", "┗━┛"),
    "9": ("┏━┓", "┗━┫", "╺━┛"),
    "/": ("  \u2571", " \u2571 ", "\u2571  "),
    ":": (" · ", "   ", " · "),
    ".": ("   ", "   ", " ▄ "),
    "%": ("╻ \u2571", " \u2571 ", "\u2571 ╹"),
    "-": ("   ", "━━━", "   "),
    " ": ("  ", "  ", "  "),
}

_EL_COLORS: dict[str, int] = {
    "picture": pal.BLUE,
    "section_header": pal.LILAC,
    "title": pal.LILAC,
    "caption": pal.GOLD,
    "text": pal.TEAL,
    "list_item": pal.TEAL,
    "table": pal.CYAN,
    "page_header": pal.SLATE,
    "page_footer": pal.SLATE,
}

_HALF_RATIO = 0.5
_MIN_BOX_DIM = 2
_MIN_WIDE_PAIR = 2
_MIN_ACTIVE_BOX_W = 20
_MIN_ACTIVE_BOX_H = 3
_MIN_CROP_LABEL_H = 3
_MIN_CROP_SHA_H = 4
_MIN_CROP_NORM_H = 5
_MIN_CROP_HINT_H = 6
_MIN_CROP_TEXT_W = 12
_FFT_MIN_REM = 0.04
_FFT_BLOCK_STEPS = 8
_FFT_ACT_SCALE = 0.72
_FFT_ACT_MIN = 0.1
_FFT_SETTLE_EPS = 1e-4
_FFT_SETTLE_ACT_SCALE = 0.65
_FFT_HALF_LO = 0.25
_FFT_HALF_HI = 0.75
_FFT_SPEC_LIVE = 0.22
_FFT_SPEC_CALM = 0.10
_FFT_SPEC_BASE = 0.55
_FFT_SPEC_SLOPE = 0.45
_FFT_PEAK_GAP = 0.025
_FFT_PEAK_ALPHA_MIN = 0.02
_FFT_ALPHA_FULL = 0.999
_FFT_PEAK_LOW_SPLIT = 0.45
_FFT_PEAK_IVORY_MIX = 0.28
_WARM_IVORY = 0xFFF6E5
_MIN_WIREFRAME_DIM = 4
_MIN_PREVIEW_BOX_W = 6
_WF_NARROW_W = 30
_WF_NOISE_MIN_W = 2
_WF_NOISE_MIN_H = 1
_WF_NOISE_AREA = 0.008
_WF_NOISE_THIN_W = 0.16
_WF_NOISE_THIN_H = 0.05
_WF_INLINE_H_WIDE = 2.2
_WF_INLINE_H_NARROW = 2.8
_WF_INLINE_MIN_W = 3
_WF_PIC_CLIP_MIN_W = 5
_WF_PIC_FULL_LBL_W = 10
_WF_PIC_SHORT_LBL_W = 6
_WF_FIG_FULL_W = 8
_WF_FIG_SHORT_W = 5
_WF_BOX_MIN_W = 4
_WF_BOX_MIN_H = 3
_WF_WRAP_MIN_H = 4
_WF_PAD_WIDE_W = 10
_HALF_BLOCK_SCALE = 2
_BRAILLE_BASE = 0x2800
_BRAILLE_SUB_X = 2
_BRAILLE_SUB_Y = 4
_QUADRANT_SUB_Y = 2
_QUADRANT_Y_ASPECT = 2.0
_MIN_Y_SCALE = 0.01
_BRAILLE_BITS: tuple[tuple[int, int], ...] = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)
_QUADRANT_BITS: tuple[tuple[int, int], ...] = (
    (0x01, 0x02),
    (0x04, 0x08),
)
_QUADRANT_CHARS = " ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█"
_BYTE_MASK = 0xFF
_RGB_SHIFT_R = 16
_RGB_SHIFT_G = 8
_ASCII_LIMIT = 0x80
_C0_LIMIT = 0x20
_DEL_CODE = 0x7F
_C1_LIMIT = 0x9F
_MIN_PIN_GAP = 3
_ANSI_RE = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_COMBINING_CATEGORIES = frozenset(("Mn", "Me"))
_ZERO_WIDTH_CATEGORIES = frozenset(("Mn", "Me", "Cf"))


@dataclass(frozen=True, slots=True)
class _OpeningCell:
    ch: str
    fg: int
    bold: bool
    width: int


@dataclass(frozen=True, slots=True)
class _OpeningRun:
    col: int
    cells: tuple[_OpeningCell, ...]
    width: int
    has_wide: bool


@dataclass(frozen=True, slots=True)
class ImageSlot:
    """Cell rectangle where an inline terminal graphic (Kitty/iTerm2 PNG) can be placed."""

    kind: Literal["page", "crop"]
    col: int
    row: int
    width: int
    height: int


def _finite(value: float, default: float = 0.0) -> float:
    return value if math.isfinite(value) else default


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    if not math.isfinite(value):
        return lo if math.isnan(value) or value < 0 else hi
    return lo if value < lo else min(value, hi)


def smooth(value: float) -> float:
    x = clamp(value)
    return x * x * (3.0 - 2.0 * x)


def ease_out(value: float, power: float = 3.0) -> float:
    return 1.0 - (1.0 - clamp(value)) ** power


def ease_io(value: float) -> float:
    x = clamp(value)
    return 4.0 * x * x * x if x < _HALF_RATIO else 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0


def span(now: float, start: float, length: float) -> float:
    if not math.isfinite(length) or length <= 0:
        return float(math.isfinite(now) and math.isfinite(start) and now >= start)
    return clamp((now - start) / length)


def typed(text: str, now: float, start: float, *, cps: float = 140.0) -> str:
    if not (math.isfinite(now) and math.isfinite(start) and math.isfinite(cps)) or now <= start or cps <= 0:
        return ""
    elapsed = (now - start) * cps
    if not math.isfinite(elapsed) or elapsed >= len(text):
        return text
    return text[: int(elapsed)]


def _sanitize_text(text: str) -> str:
    if not text or (text.isascii() and text.isprintable()):
        return text
    cleaned = _CTRL_RE.sub(" ", _ANSI_RE.sub("", text))
    normalized = unicodedata.normalize("NFC", cleaned)
    return "".join(
        ch
        for ch in normalized
        if unicodedata.category(ch) not in _ZERO_WIDTH_CATEGORIES and get_character_cell_size(ch) > 0
    )


def _fill_char(ch: str) -> str:
    if ch == " ":
        return " "
    clean = _sanitize_text(ch)
    if not clean:
        return " "
    first = clean[0]
    return " " if is_wide(first) else first


def _char_width(ch: str) -> int:
    if ord(ch) < _ASCII_LIMIT:
        return 1
    return _MIN_WIDE_PAIR if get_character_cell_size(ch) == _MIN_WIDE_PAIR else 1


def _clean_cell_w(clean: str) -> int:
    return sum(_char_width(ch) for ch in clean)


def is_wide(ch: str) -> bool:
    if not ch or ord(ch) < _ASCII_LIMIT:
        return False
    return get_character_cell_size(ch) == _MIN_WIDE_PAIR


def cell_w(text: str) -> int:
    return _clean_cell_w(_sanitize_text(text))


def fit(text: str, max_cols: int) -> str:
    if max_cols <= 0:
        return ""
    clean = _sanitize_text(text)
    if _clean_cell_w(clean) <= max_cols:
        return clean
    if max_cols == 1:
        return "…"
    out: list[str] = []
    used = 0
    for ch in clean:
        width = _char_width(ch)
        if used + width > max_cols - 1:
            out.append("…")
            break
        out.append(ch)
        used += width
    return "".join(out)


def wrap_cjk(text: str, max_cols: int, max_lines: int) -> list[str]:
    if not text or max_cols <= 0 or max_lines <= 0:
        return []
    stripped = _ANSI_RE.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = [_sanitize_text(part) for part in stripped.split("\n")]
    lines: list[str] = []
    for para_idx, para in enumerate(paragraphs):
        if para_idx > 0 and len(lines) >= max_lines:
            return lines
        if not para:
            if para_idx < len(paragraphs) - 1:
                lines.append("")
            continue
        _wrap_clean_paragraph(para, max_cols, max_lines, lines)
        if len(lines) >= max_lines:
            return lines[:max_lines]
    return lines[:max_lines]


def _wrap_clean_paragraph(para: str, max_cols: int, max_lines: int, lines: list[str]) -> None:
    cur = ""
    cur_w = 0
    for ch in para:
        width = _char_width(ch)
        if cur_w + width > max_cols:
            space = cur.rfind(" ")
            if space > len(cur) // 2 and space > 0:
                lines.append(cur[:space].rstrip())
                rem = cur[space + 1 :] + ch
                cur, cur_w = rem, _clean_cell_w(rem)
            else:
                lines.append(cur.rstrip())
                cur = "" if ch == " " else ch
                cur_w = 0 if ch == " " else width
            if len(lines) >= max_lines:
                lines[-1] = fit(lines[-1], max_cols)
                return
        else:
            if not cur and ch == " ":
                continue
            cur += ch
            cur_w += width
    if cur and len(lines) < max_lines:
        lines.append(cur.rstrip())


class DeckCanvas:
    """CJK-aware 2D terminal cell grid with 24-bit foreground, background, bold, and inline image slots."""

    def __init__(self, width: int, height: int, *, fill_bg: int = pal.BG) -> None:
        self.width = max(1, width)
        self.height = max(1, height)
        total = self.width * self.height
        self.ch: list[str] = [" "] * total
        self.fg: list[int] = [pal.ICE] * total
        self.bg: list[int] = [fill_bg] * total
        self.bold: list[bool] = [False] * total
        self.wide_lead: list[bool] = [False] * total
        self.wide_trail: list[bool] = [False] * total
        self.slots: list[ImageSlot] = []

    def put(  # noqa: PLR0913
        self,
        col: int,
        row: int,
        text: str,
        fg: int = pal.ICE,
        bg: int = pal.KEEP,
        *,
        bold: bool = False,
    ) -> int:
        clean = _sanitize_text(text)
        if row < 0 or row >= self.height:
            return col + _clean_cell_w(clean)
        x = col
        base = row * self.width
        style = (fg, bg, bold)
        for ch in clean:
            width = _char_width(ch)
            if x >= self.width or (width == _MIN_WIDE_PAIR and x + 1 >= self.width):
                break
            if x >= 0:
                self._write_cell(base, x, ch, style, wide=width == _MIN_WIDE_PAIR)
            x += width
        return x

    def _write_cell(
        self,
        base: int,
        col: int,
        ch: str,
        style: tuple[int, int, bool],
        *,
        wide: bool,
    ) -> None:
        fg, bg, bold = style
        idx = base + col
        if self.wide_trail[idx] and col > 0:
            self.ch[idx - 1] = " "
            self.wide_lead[idx - 1] = False
        if self.wide_lead[idx] and col + 1 < self.width:
            self.ch[idx + 1] = " "
            self.wide_trail[idx + 1] = False
        self.ch[idx] = ch
        self.fg[idx] = fg
        if bg != pal.KEEP:
            self.bg[idx] = bg
        self.bold[idx] = bold
        self.wide_lead[idx] = wide
        self.wide_trail[idx] = False
        if wide:
            idx2 = idx + 1
            if self.wide_lead[idx2] and col + 2 < self.width:
                self.ch[idx2 + 1] = " "
                self.wide_trail[idx2 + 1] = False
            self.ch[idx2] = " "
            self.fg[idx2] = fg
            if bg != pal.KEEP:
                self.bg[idx2] = bg
            self.bold[idx2] = bold
            self.wide_lead[idx2] = False
            self.wide_trail[idx2] = True

    def put_transparent(  # noqa: PLR0913
        self,
        col: int,
        row: int,
        text: str,
        fg: int = pal.ICE,
        bg: int = pal.KEEP,
        *,
        bold: bool = False,
    ) -> int:
        clean = _sanitize_text(text)
        if row < 0 or row >= self.height:
            return col + _clean_cell_w(clean)
        x = col
        base = row * self.width
        style = (fg, bg, bold)
        for ch in clean:
            width = _char_width(ch)
            if ch != " " and 0 <= x < self.width and (width == 1 or x + 1 < self.width):
                self._write_cell(base, x, ch, style, wide=width == _MIN_WIDE_PAIR)
            x += width
        return x

    def rput(  # noqa: PLR0913
        self,
        right_col: int,
        row: int,
        text: str,
        fg: int = pal.ICE,
        bg: int = pal.KEEP,
        *,
        bold: bool = False,
    ) -> int:
        clean = _sanitize_text(text)
        x0 = right_col - _clean_cell_w(clean)
        self.put(x0, row, clean, fg, bg, bold=bold)
        return x0

    def fill(  # noqa: PLR0913, PLR0917
        self,
        col: int,
        row: int,
        width: int,
        height: int,
        ch: str = " ",
        fg: int = pal.ICE,
        bg: int = pal.KEEP,
        *,
        bold: bool = False,
    ) -> None:
        r0, r1 = max(0, row), min(self.height, row + height)
        c0, c1 = max(0, col), min(self.width, col + width)
        if r1 <= r0 or c1 <= c0:
            return
        safe_ch = _fill_char(ch)
        for ry in range(r0, r1):
            base = ry * self.width
            if c0 > 0 and self.wide_trail[base + c0]:
                self.ch[base + c0 - 1] = " "
                self.wide_lead[base + c0 - 1] = False
            if c1 < self.width and self.wide_lead[base + c1 - 1]:
                self.ch[base + c1] = " "
                self.wide_trail[base + c1] = False
            for cx in range(c0, c1):
                idx = base + cx
                self.ch[idx] = safe_ch
                self.fg[idx] = fg
                if bg != pal.KEEP:
                    self.bg[idx] = bg
                self.bold[idx] = bold
                self.wide_lead[idx] = False
                self.wide_trail[idx] = False

    def hline(  # noqa: PLR0913, PLR0917
        self,
        col: int,
        row: int,
        width: int,
        ch: str = "─",
        fg: int = pal.LINE,
        bg: int = pal.KEEP,
    ) -> None:
        if 0 <= row < self.height and width > 0:
            self.put(col, row, ch * width, fg, bg)

    def vline(  # noqa: PLR0913, PLR0917
        self,
        col: int,
        row: int,
        height: int,
        ch: str = "│",
        fg: int = pal.LINE,
        bg: int = pal.KEEP,
    ) -> None:
        if 0 <= col < self.width and height > 0:
            for ry in range(max(0, row), min(self.height, row + height)):
                self.put(col, ry, ch, fg, bg)

    def box(  # noqa: PLR0913, PLR0917
        self,
        col: int,
        row: int,
        width: int,
        height: int,
        border: int = pal.LINE,
        bg: int = pal.KEEP,
        *,
        style: str = "round",
    ) -> None:
        if width < _MIN_BOX_DIM or height < _MIN_BOX_DIM:
            return
        if bg != pal.KEEP:
            self.fill(col, row, width, height, " ", pal.ICE, bg)
        tl, tr, bl, br, hz, vt = _BOX_STYLES.get(style, _BOX_STYLES["round"])
        self.put(col, row, tl + hz * (width - 2) + tr, border, bg)
        self.put(col, row + height - 1, bl + hz * (width - 2) + br, border, bg)
        for ry in range(row + 1, row + height - 1):
            self.put(col, ry, vt, border, bg)
            self.put(col + width - 1, ry, vt, border, bg)

    def pill(  # noqa: PLR0913
        self,
        col: int,
        row: int,
        label: str,
        bg: int,
        fg: int = pal.DEEP,
        *,
        bold: bool = True,
        pad: int = 1,
    ) -> int:
        padded = (" " * pad) + label + (" " * pad)
        return self.put(col, row, padded, fg, bg, bold=bold)

    def panel(  # noqa: PLR0913, PLR0917
        self,
        col: int,
        row: int,
        width: int,
        height: int,
        title: str = "",
        title_bg: int = pal.BLUE,
        *,
        title_fg: int = pal.DEEP,
        right: str = "",
        right_fg: int = pal.DIM,
        border: int = pal.LINE,
        bg: int = pal.PANEL,
        style: str = "round",
    ) -> None:
        self.box(col, row, width, height, border, bg, style=style)
        if title:
            max_title = max(4, width - 6)
            self.pill(col + 2, row, fit(title, max_title), title_bg, title_fg, bold=True)
        if right:
            max_right = max(4, width - cell_w(title) - 10)
            rt = f" {fit(right, max_right)} "
            x0 = col + width - 2 - cell_w(rt)
            if x0 > col + cell_w(title) + 4:
                self.put(x0, row, rt, right_fg, bg)

    def wrap_text(  # noqa: PLR0913, PLR0917
        self,
        col: int,
        row: int,
        width: int,
        max_lines: int,
        text: str,
        fg: int = pal.BODY,
        bg: int = pal.KEEP,
        *,
        bold: bool = False,
    ) -> int:
        lines = wrap_cjk(text, width, max_lines)
        for index, line in enumerate(lines):
            self.put(col, row + index, line, fg, bg, bold=bold)
        return len(lines)

    def add_slot(self, kind: Literal["page", "crop"], col: int, row: int, width: int, height: int) -> None:
        if width > 0 and height > 0:
            self.slots.append(ImageSlot(kind=kind, col=col, row=row, width=width, height=height))

    def text(self) -> str:
        lines: list[str] = []
        for row in range(self.height):
            base = row * self.width
            chars = [self.ch[base + col] for col in range(self.width) if not self.wide_trail[base + col]]
            lines.append("".join(chars).rstrip())
        return "\n".join(lines)


class DeckPen:
    """ANSI SGR encoder for `DeckCanvas` supporting truecolor, 256-color, standard, and plain output."""

    def __init__(self, depth: ColorSystem | None) -> None:
        self._depth = depth
        self._code_cache: dict[tuple[int, bool], str] = {}
        self._state: tuple[int, int, bool] = (pal.PLAIN, pal.PLAIN, False)

    def _color_code(self, colour: int, *, foreground: bool) -> str:
        if self._depth is ColorSystem.TRUECOLOR:
            prefix = 38 if foreground else 48
            return f"{prefix};2;{colour >> 16};{colour >> 8 & 255};{colour & 255}"
        key = (colour, foreground)
        cached = self._code_cache.get(key)
        if cached is None:
            near = Color.from_rgb(colour >> 16, colour >> 8 & 255, colour & 255).downgrade(
                self._depth or ColorSystem.STANDARD
            )
            cached = self._code_cache[key] = ";".join(near.get_ansi_codes(foreground=foreground))
        return cached

    def _sgr(self, fg: int, bg: int, *, bold: bool) -> str:
        parts = ["0"]
        if bold:
            parts.append("1")
        if fg == pal.FAINT:
            parts.append("2")
        elif fg >= 0:
            parts.append(self._color_code(fg, foreground=True))
        if bg >= 0:
            parts.append(self._color_code(bg, foreground=False))
        return f"\x1b[{';'.join(parts)}m"

    def run(self, canvas: DeckCanvas, first: int, last: int) -> str:
        if self._depth is None:
            return "".join(canvas.ch[cell] for cell in range(first, last) if not canvas.wide_trail[cell])
        out: list[str] = []
        for cell in range(first, last):
            if canvas.wide_trail[cell]:
                continue
            state = (canvas.fg[cell], canvas.bg[cell], canvas.bold[cell])
            if state != self._state:
                self._state = state
                out.append(self._sgr(state[0], state[1], bold=state[2]))
            out.append(canvas.ch[cell])
        return "".join(out)

    def lift(self) -> str:
        self._state = (pal.PLAIN, pal.PLAIN, False)
        return _PLAIN_SGR if self._depth is not None else ""


def pen_for(console: Console) -> DeckPen:
    return DeckPen(None if console.no_color else _DEPTHS.get(console.color_system or ""))


def _diff_spans(old: DeckCanvas | None, new: DeckCanvas, base: int) -> list[tuple[int, int]]:
    end = base + new.width
    if old is None or old.width != new.width or old.height != new.height:
        return [(base, end)]
    if (
        old.ch[base:end] == new.ch[base:end]
        and old.fg[base:end] == new.fg[base:end]
        and old.bg[base:end] == new.bg[base:end]
        and old.bold[base:end] == new.bold[base:end]
    ):
        return []
    spans: list[tuple[int, int]] = []
    start = -1
    for cell in range(base, end):
        same = (
            new.ch[cell] == old.ch[cell]
            and new.fg[cell] == old.fg[cell]
            and new.bg[cell] == old.bg[cell]
            and new.bold[cell] == old.bold[cell]
            and new.wide_lead[cell] == old.wide_lead[cell]
            and new.wide_trail[cell] == old.wide_trail[cell]
        )
        if same and start >= 0:
            spans.append(_expand_wide_span(new, base, end, start, cell))
            start = -1
        elif not same and start < 0:
            start = cell
    if start >= 0:
        spans.append(_expand_wide_span(new, base, end, start, end))
    return _merge_spans(spans)


def _expand_wide_span(canvas: DeckCanvas, base: int, end: int, start: int, stop: int) -> tuple[int, int]:
    if start > base and canvas.wide_trail[start]:
        start -= 1
    if stop < end and stop > base and canvas.wide_lead[stop - 1]:
        stop += 1
    return start, stop


def _merge_spans(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    merged: list[tuple[int, int]] = [spans[0]]
    for first, last in spans[1:]:
        prev_first, prev_last = merged[-1]
        if first <= prev_last:
            merged[-1] = (prev_first, max(prev_last, last))
        else:
            merged.append((first, last))
    return merged


def strokes(old: DeckCanvas | None, new: DeckCanvas, pen: DeckPen) -> str:
    """Emit minimal differential ANSI cursor/color updates from `old` to `new` (cursor ends below frame)."""
    out: list[str] = []
    at = new.height
    for row in range(new.height):
        base = row * new.width
        for first, last in _diff_spans(old, new, base):
            if row != at:
                out.append(f"\x1b[{at - row}A" if row < at else f"\x1b[{row - at}B")
                at = row
            out.append(f"\x1b[{first - base + 1}G{pen.run(new, first, last)}")
    if at != new.height:
        out.append(f"{pen.lift()}\x1b[{new.height - at}B\r")
    return "".join(out)


def strokes_abs(
    old: DeckCanvas | None,
    new: DeckCanvas,
    pen: DeckPen,
    *,
    row_offset: int = 1,
    col_offset: int = 1,
) -> str:
    """Emit minimal differential ANSI updates using 1-based absolute cursor addressing."""
    out: list[str] = []
    for row in range(new.height):
        base = row * new.width
        for first, last in _diff_spans(old, new, base):
            col = first - base
            out.append(f"\x1b[{row_offset + row};{col_offset + col}H{pen.run(new, first, last)}")
    if out:
        out.append(pen.lift())
    return "".join(out)


def _opening_fg(raw_ink: int) -> int:
    if raw_ink == pal.PLAIN:
        return pal.ICE
    return pal.SLATE if raw_ink == pal.FAINT else raw_ink


def _is_control_char(ch: str) -> bool:
    code = ord(ch)
    return code < _C0_LIMIT or _DEL_CODE <= code <= _C1_LIMIT


def _build_opening_cells(
    raw_span: str,
    inks: Sequence[int],
    bolds: Sequence[bool],
    start: int,
) -> tuple[_OpeningCell, ...]:
    cleaned = _ANSI_RE.sub("", raw_span)
    same_len = len(cleaned) == len(raw_span)
    cells: list[_OpeningCell] = []
    idx = 0
    while idx < len(cleaned):
        ch = cleaned[idx]
        src_idx = start + idx if same_len else start
        fg = _opening_fg(inks[src_idx])
        is_bold = bolds[src_idx]
        cluster = ch
        idx += 1
        while idx < len(cleaned) and unicodedata.category(cleaned[idx]) in _COMBINING_CATEGORIES:
            cluster += cleaned[idx]
            idx += 1
        for out_ch in unicodedata.normalize("NFC", cluster):
            if unicodedata.category(out_ch) in _ZERO_WIDTH_CATEGORIES:
                continue
            width = get_character_cell_size(out_ch)
            if width > 0:
                cells.append(_OpeningCell(out_ch, fg, is_bold, width))
    return tuple(cells)


def _tokenize_opening_row(frame: OpeningFrame, row: int) -> list[_OpeningRun]:
    base = row * frame.width
    end = base + frame.width
    chars = frame.chars[base:end]
    inks = frame.ink[base:end]
    bolds = frame.bold[base:end]
    runs: list[_OpeningRun] = []
    col = 0
    while col < frame.width:
        if chars[col] == " " or _is_control_char(chars[col]):
            col += 1
            continue
        start = col
        while col < frame.width and chars[col] != " " and not _is_control_char(chars[col]):
            col += 1
        cells = _build_opening_cells("".join(chars[start:col]), inks, bolds, start)
        if cells:
            total_w = sum(cell.width for cell in cells)
            has_wide = any(cell.width > 1 for cell in cells)
            runs.append(_OpeningRun(start, cells, total_w, has_wide))
    return runs


def _stamp_opening_cells(
    canvas: DeckCanvas,
    origin: tuple[int, int],
    cells: Sequence[_OpeningCell],
    *,
    limit_x: int | None = None,
) -> int:
    col, row = origin
    cx = col
    for cell in cells:
        if limit_x is not None and cx + cell.width > limit_x - 1:
            if cx < limit_x:
                canvas.put(cx, row, "…", cell.fg, pal.BG, bold=cell.bold)
                cx += 1
            break
        canvas.put(cx, row, cell.ch, cell.fg, pal.BG, bold=cell.bold)
        cx += cell.width
    return cx


def _paint_opening_wide_row(
    canvas: DeckCanvas,
    origin: tuple[int, int],
    frame_w: int,
    runs: Sequence[_OpeningRun],
    last_wide: int,
) -> None:
    x, dst_y = origin
    sim_x = 0
    sim_starts: list[int] = []
    for idx, run in enumerate(runs):
        sep = 1 if idx > 0 and idx <= last_wide and sim_x >= run.col else 0
        start_x = max(sim_x + sep, run.col)
        sim_starts.append(start_x)
        sim_x = start_x + run.width
    chrome_ok = (
        sim_x <= frame_w
        and (last_wide == len(runs) - 1 or sim_starts[-1] == runs[-1].col)
        and all(sim_starts[idx] == runs[idx].col for idx in range(last_wide + 2, len(runs)))
    )
    if chrome_ok:
        for start_x, run in zip(sim_starts, runs, strict=True):
            _stamp_opening_cells(canvas, (x + start_x, dst_y), run.cells)
        return

    cur_x = 0
    for idx, run in enumerate(runs[:last_wide]):
        sep = 1 if idx > 0 and cur_x >= run.col else 0
        cur_x = _stamp_opening_cells(canvas, (x + max(cur_x + sep, run.col), dst_y), run.cells) - x
    wide_run = runs[last_wide]
    wide_sep = 1 if last_wide > 0 and cur_x >= wide_run.col else 0
    wide_start = max(cur_x + wide_sep, wide_run.col)
    pin_idx = next(
        (idx for idx in range(last_wide + 1, len(runs)) if runs[idx].col >= wide_start + _MIN_PIN_GAP),
        len(runs),
    )
    limit = runs[pin_idx].col - 1 if pin_idx < len(runs) else frame_w
    clip_limit = None if wide_start + wide_run.width <= limit else x + limit
    _stamp_opening_cells(canvas, (x + wide_start, dst_y), wide_run.cells, limit_x=clip_limit)
    for run in runs[pin_idx:]:
        _stamp_opening_cells(canvas, (x + run.col, dst_y), run.cells)


def _row_needs_wide_layout(frame: OpeningFrame, src_base: int) -> bool:
    for offset in range(frame.width):
        ch = frame.chars[src_base + offset]
        if ch == " ":
            continue
        if (
            _is_control_char(ch)
            or is_wide(ch)
            or unicodedata.category(ch) in _ZERO_WIDTH_CATEGORIES
            or get_character_cell_size(ch) <= 0
        ):
            return True
    return False


def paint_opening_frame(canvas: DeckCanvas, frame: OpeningFrame, *, x: int, y: int) -> None:
    """Stamp an Opening Boss Cabinet `frame` onto `canvas` at `(x, y)` over `pal.BG`."""
    canvas.fill(x, y, frame.width, frame.height, " ", pal.ICE, pal.BG)
    for row in range(frame.height):
        dst_y = y + row
        if dst_y < 0 or dst_y >= canvas.height:
            continue
        src_base = row * frame.width
        if not _row_needs_wide_layout(frame, src_base):
            for col in range(frame.width):
                dst_x = x + col
                if dst_x < 0 or dst_x >= canvas.width:
                    continue
                src_idx = src_base + col
                ch = frame.chars[src_idx]
                if ch == " ":
                    continue
                fg = _opening_fg(frame.ink[src_idx])
                canvas.put(dst_x, dst_y, ch, fg, pal.BG, bold=frame.bold[src_idx])
            continue
        runs = _tokenize_opening_row(frame, row)
        last_wide = max((idx for idx, run in enumerate(runs) if run.has_wide), default=-1)
        if last_wide < 0:
            for run in runs:
                _stamp_opening_cells(canvas, (x + run.col, dst_y), run.cells)
        else:
            _paint_opening_wide_row(canvas, (x, dst_y), frame.width, runs, last_wide)


def _rgb(colour: int) -> Color | None:
    return None if colour < 0 else Color.from_rgb(colour >> 16, colour >> 8 & 255, colour & 255)


def still(canvas: DeckCanvas) -> Text:
    """Convert `canvas` into a Rich `Text` block preserving fg/bg/bold and CJK widths."""
    text = Text(no_wrap=True, overflow="ignore")
    styles: dict[tuple[int, int, bool], Style] = {}
    for row in range(canvas.height):
        base = row * canvas.width
        end = base + canvas.width
        run_chars: list[str] = []
        run_key: tuple[int, int, bool] | None = None
        for cell in range(base, end):
            if canvas.wide_trail[cell]:
                continue
            key = (canvas.fg[cell], canvas.bg[cell], canvas.bold[cell])
            if key != run_key and run_chars and run_key is not None:
                text.append("".join(run_chars), _style_for(styles, run_key))
                run_chars = []
            run_key = key
            run_chars.append(canvas.ch[cell])
        if run_chars and run_key is not None:
            text.append("".join(run_chars), _style_for(styles, run_key))
        if row + 1 < canvas.height:
            text.append("\n")
    return text


def _style_for(cache: dict[tuple[int, int, bool], Style], key: tuple[int, int, bool]) -> Style:
    hit = cache.get(key)
    if hit is None:
        fg, bg, is_bold = key
        hit = cache[key] = Style(
            color=_rgb(fg),
            bgcolor=_rgb(bg),
            bold=is_bold,
            dim=fg == pal.FAINT,
        )
    return hit


def draw_lcd(  # noqa: PLR0913, PLR0917
    canvas: DeckCanvas,
    col: int,
    row: int,
    text: str,
    fg: int = pal.CYAN,
    bg: int = pal.KEEP,
    *,
    gap: int = 1,
) -> int:
    x = col
    for ch in text:
        glyph = LCD_3.get(ch, LCD_3[" "])
        for dy, line in enumerate(glyph):
            canvas.put_transparent(x, row + dy, line, fg, bg, bold=True)
        x += len(glyph[0]) + gap
    return x


def draw_stage_rail(  # noqa: PLR0913
    canvas: DeckCanvas,
    col: int,
    row: int,
    active_idx: int,
    *,
    bg: int = pal.DEEP,
    compact: bool = False,
    failed_indices: frozenset[int] = frozenset(),
) -> None:
    step = 3 if compact else 4
    link = "━━" if compact else "━━━"
    dim_link = "──" if compact else "───"
    for idx, code in enumerate(STAGES_17):
        sx = col + idx * step
        done = idx < active_idx
        now = idx == active_idx
        failed = idx in failed_indices
        marker_top = "▼" if now else "·"
        top_fg = pal.NEON if now else pal.GUTTER
        canvas.put(sx, row, marker_top, top_fg, bg, bold=now)
        if failed:
            node_ch, node_fg = "✗", pal.CORAL
        elif now:
            node_ch, node_fg = "●", pal.NEON
        elif done:
            node_ch, node_fg = "✓", pal.GREEN
        else:
            node_ch, node_fg = "○", pal.SLATE
        canvas.put(sx, row + 1, node_ch, node_fg, bg, bold=now or failed)
        label = code[:2] if compact else code
        canvas.put(sx, row + 2, label, pal.CYAN if now else pal.BODY if done else pal.SLATE, bg, bold=now)
        if idx < len(STAGES_17) - 1:
            canvas.put(sx + 1, row + 1, link if done else dim_link, pal.BLUE if done else pal.LINE, bg)


def _resolve_blended_fft_snapshot(
    now: float,
    settle_u: float,
    *,
    energy: float,
    mode: FftMode,
    snapshot: FftSnapshot | None,
) -> FftSnapshot:
    if snapshot is not None:
        return snapshot
    t_safe = _finite(now)
    su = clamp(settle_u)
    act = clamp(energy * _FFT_ACT_SCALE, _FFT_ACT_MIN, 1.0)
    live = fft_engine.eval_fft_at(t_safe, mode=mode, activity=act)
    if su <= _FFT_SETTLE_EPS:
        return live
    calm_act = clamp(act * _FFT_SETTLE_ACT_SCALE, _FFT_ACT_MIN, 1.0)
    calm = fft_engine.eval_fft_at(t_safe, mode="done", activity=calm_act)
    inv_s = 1.0 - su
    levels = tuple(live.levels[i] * inv_s + calm.levels[i] * su for i in range(len(live.levels)))
    peaks = tuple(max(levels[i], live.peaks[i] * inv_s + calm.peaks[i] * su) for i in range(len(live.peaks)))
    avg_energy = sum(levels) / max(1, len(levels))
    return FftSnapshot(
        levels=levels,
        peaks=peaks,
        energy=clamp(avg_energy),
        mode="done",
        palette_from=mode,
        palette_to="done",
        palette_mix=su,
        peak_alpha=clamp(live.peak_alpha * inv_s),
    )


@dataclass(frozen=True, slots=True)
class _BlendedFftStyle:
    snap: FftSnapshot
    bg: int
    show_peaks: bool


def _draw_blended_fft_column(
    canvas: DeckCanvas,
    col_rect: tuple[int, int, int],
    col_u: float,
    reading: tuple[float, float],
    style: _BlendedFftStyle,
) -> None:
    col_x, row, height = col_rect
    level, peak = reading
    snap = style.snap
    bg = style.bg
    filled = clamp(level) * height
    full_rows = int(filled)
    has_partial = full_rows < height and (filled - full_rows) > _FFT_MIN_REM
    drawn_top = full_rows if has_partial else (full_rows - 1)
    spec_scale = _FFT_SPEC_CALM if snap.mode in ("standby", "done") else _FFT_SPEC_LIVE

    for r_idx in range(height):
        ry = row + height - 1 - r_idx
        rem = filled - r_idx
        if rem <= _FFT_MIN_REM:
            continue
        g_idx = min(_FFT_BLOCK_STEPS - 1, max(0, int(clamp(rem) * _FFT_BLOCK_STEPS)))
        if r_idx < full_rows or g_idx == _FFT_BLOCK_STEPS - 1:
            y_bot = clamp((r_idx + _FFT_HALF_LO) / height)
            y_top = clamp((r_idx + _FFT_HALF_HI) / height)
            fg = fft_engine.fft_bar_color(
                col_u,
                y_top,
                mode=snap.mode,
                palette_from=snap.palette_from,
                palette_mix=snap.palette_mix,
            )
            cell_bg = fft_engine.fft_bar_color(
                col_u,
                y_bot,
                mode=snap.mode,
                palette_from=snap.palette_from,
                palette_mix=snap.palette_mix,
            )
            if r_idx == drawn_top:
                fg = pal.mix(fg, _WARM_IVORY, spec_scale * (_FFT_SPEC_BASE + _FFT_SPEC_SLOPE * y_top))
            canvas.put(col_x, ry, "▀", fg, cell_bg)
        else:
            y_tip = clamp((r_idx + rem * _HALF_RATIO) / height)
            tip_col = fft_engine.fft_bar_color(
                col_u,
                y_tip,
                mode=snap.mode,
                palette_from=snap.palette_from,
                palette_mix=snap.palette_mix,
            )
            fg = pal.mix(tip_col, _WARM_IVORY, spec_scale * (_FFT_SPEC_BASE + _FFT_SPEC_SLOPE * y_tip))
            canvas.put(col_x, ry, VU_BLOCKS[g_idx], fg, bg)

    if style.show_peaks and snap.peak_alpha > _FFT_PEAK_ALPHA_MIN and (peak - level) > _FFT_PEAK_GAP:
        pk_step = min(height - 1, int(clamp(peak) * height))
        if pk_step > drawn_top:
            pk_y = row + height - 1 - pk_step
            pk_frac = clamp(peak) * height - pk_step
            pk_glyph = "▁" if pk_frac < _FFT_PEAK_LOW_SPLIT else "▔"
            pk_col = fft_engine.fft_bar_color(
                col_u,
                clamp(peak),
                mode=snap.mode,
                palette_from=snap.palette_from,
                palette_mix=snap.palette_mix,
            )
            pk_col = pal.mix(pk_col, _WARM_IVORY, _FFT_PEAK_IVORY_MIX)
            if snap.peak_alpha < _FFT_ALPHA_FULL:
                pk_col = pal.mix(bg, pk_col, snap.peak_alpha)
            canvas.put(col_x, pk_y, pk_glyph, pk_col, bg, bold=snap.peak_alpha >= _HALF_RATIO)


def draw_blended_fft(  # noqa: PLR0913, PLR0917
    canvas: DeckCanvas,
    col: int,
    row: int,
    width: int,
    height: int,
    now: float,
    settle_u: float,
    *,
    bg: int = pal.DEEP,
    energy: float = 1.0,
    mode: FftMode = "play",
    snapshot: FftSnapshot | None = None,
    show_peaks: bool = False,
) -> None:
    if width <= 0 or height <= 0:
        return
    canvas.fill(col, row, width, height, " ", pal.ICE, bg)
    snap = _resolve_blended_fft_snapshot(now, settle_u, energy=energy, mode=mode, snapshot=snapshot)
    levels = fft_engine.resample_fft_area(snap.levels, width)
    peaks = fft_engine.resample_fft_max(snap.peaks, width)
    style = _BlendedFftStyle(snap=snap, bg=bg, show_peaks=show_peaks)
    denom = max(1, width - 1)
    for i in range(width):
        col_u = i / denom if width > 1 else _HALF_RATIO
        lv = levels[i] if i < len(levels) else 0.0
        pk = max(lv, peaks[i]) if i < len(peaks) else lv
        _draw_blended_fft_column(canvas, (col + i, row, height), col_u, (lv, pk), style)


def draw_reels(  # noqa: PLR0913
    canvas: DeckCanvas,
    col: int,
    row: int,
    width: int,
    now: float,
    *,
    settled: bool = False,
    bead_u: float = 0.85,
    bg: int = pal.DEEP,
) -> None:
    glyph = REEL_IDLE if settled else REEL_FRAMES[int(_finite(now) * 9.0) % len(REEL_FRAMES)]
    canvas.put(col, row, f"({glyph})", pal.ORANGE, bg, bold=True)
    canvas.put(col + width - 3, row, f"({glyph})", pal.ORANGE, bg, bold=True)
    rx = col + 4
    rw = max(4, width - 8)
    canvas.hline(rx, row, rw, "━", pal.SLATE, bg)
    pos = rx + int(clamp(bead_u) * max(0, rw - 5))
    canvas.put(pos, row, "━", pal.CORAL, bg)
    canvas.put(pos + 1, row, "━", pal.NEON, bg)
    canvas.put(pos + 2, row, "━", pal.LILAC, bg)
    canvas.put(pos + 3, row, "━▸", pal.CYAN, bg, bold=True)


def draw_vu(  # noqa: PLR0913
    canvas: DeckCanvas,
    col: int,
    row: int,
    width: int,
    level: float,
    *,
    label: str = "",
    label_bg: int = pal.BLUE,
    bg: int = pal.PANEL,
) -> None:
    x = col
    if label:
        x = canvas.pill(x, row, label, label_bg, pal.DEEP, bold=True) + 1
    bar_w = max(4, width - (x - col) - 5)
    lit = round(clamp(level) * bar_w)
    for i in range(bar_w):
        u = i / max(1, bar_w - 1)
        colour = pal.ramp(pal.VU_RAMP, u)
        canvas.put(x + i, row, "█" if i < lit else "░", colour if i < lit else pal.GUTTER, bg)
    canvas.rput(col + width, row, f"{round(clamp(level) * 100):3d}%", pal.DIM, bg)


def draw_conduit(  # noqa: PLR0913
    canvas: DeckCanvas,
    x_start: int,
    x_end: int,
    row: int,
    *,
    color: int = pal.NEON,
    bg: int = pal.BG,
    progress: float = 1.0,
) -> None:
    if progress <= 0.0 or x_start == x_end:
        return
    span_n = abs(x_end - x_start)
    lit = max(1, round(span_n * clamp(progress)))
    if x_start < x_end:
        canvas.put(x_start, row, "┣", color, bg, bold=True)
        for i in range(1, lit):
            canvas.put(x_start + i, row, "▸" if i == span_n - 1 else "━", color, bg, bold=True)
    else:
        canvas.put(x_start, row, "┫", color, bg, bold=True)
        for i in range(1, lit):
            canvas.put(x_start - i, row, "◂" if i == span_n - 1 else "━", color, bg, bold=True)


def draw_status_bar(
    canvas: DeckCanvas,
    *,
    pill_label: str,
    pill_bg: int,
    msg: str,
    keys: Sequence[tuple[str, str]],
) -> None:
    y = canvas.height - 1
    canvas.fill(0, y, canvas.width, 1, " ", pal.BODY, pal.DEEP)
    x = canvas.pill(1, y, pill_label, pill_bg, pal.DEEP, bold=True)
    canvas.put(x, y, "▓▒░", pill_bg, pal.DEEP)
    x += 4
    rx = canvas.width - 2
    for key_label, desc in reversed(keys):
        rx = canvas.rput(rx, y, desc, pal.SLATE, pal.DEEP) - 1
        rx = canvas.rput(rx, y, key_label, pal.BODY, pal.DEEP, bold=True) - 3
    canvas.put(x, y, fit(msg, max(8, rx - x - 1)), pal.BODY, pal.DEEP)


@dataclass(frozen=True, slots=True)
class _WireframeContext:
    rect: tuple[int, int, int, int]
    page_size: tuple[float, float]
    narrow: bool
    active_rects: Sequence[tuple[int, int, int, int]]
    active_text_rects: Sequence[tuple[int, int, int, int]]
    foreground_rects: Sequence[tuple[int, int, int, int]]
    figure_size_str: str


def _compact_proof_tag(ref: str) -> str:
    compact = ref.replace("#/pictures/", "pic/").replace("#/texts/", "txt/")
    return f"★ {compact}"


def _is_wireframe_noise(el: DeckElement, page_size: tuple[float, float], inner: tuple[int, int]) -> bool:
    pw, ph = page_size
    iw, ih = inner
    left = _finite(el.left)
    top = _finite(el.top)
    right = _finite(el.right, left)
    bottom = _finite(el.bottom, top)
    dx = max(0.0, right - left) / pw
    dy = max(0.0, bottom - top) / ph
    raw_w = round(dx * iw)
    raw_h = round(dy * ih)
    if raw_w < _WF_NOISE_MIN_W or raw_h < _WF_NOISE_MIN_H:
        return True
    return (dx * dy < _WF_NOISE_AREA) or (dx < _WF_NOISE_THIN_W and dy < _WF_NOISE_THIN_H)


def _project_box_with_min(
    el: DeckElement,
    rect: tuple[int, int, int, int],
    page_size: tuple[float, float],
    min_dims: tuple[int, int],
) -> tuple[int, int, int, int]:
    mx, my, mw, mh = rect
    pw, ph = page_size
    min_w, min_h = min_dims
    iw = max(1, mw - 2)
    ih = max(1, mh - 2)
    left = _finite(el.left)
    top = _finite(el.top)
    right = _finite(el.right, left)
    bottom = _finite(el.bottom, top)
    x0 = mx + 1 + round((left / pw) * iw)
    y0 = my + 1 + round((top / ph) * ih)
    x1 = mx + 1 + round((right / pw) * iw)
    y1 = my + 1 + round((bottom / ph) * ih)
    eff_min_w = max(1, min(min_w, iw))
    eff_min_h = max(1, min(min_h, ih))
    x0 = max(mx + 1, min(mx + mw - 1 - eff_min_w, x0))
    y0 = max(my + 1, min(my + mh - 1 - eff_min_h, y0))
    bw = max(eff_min_w, min(mx + mw - 1 - x0, x1 - x0))
    bh = max(eff_min_h, min(my + mh - 1 - y0, y1 - y0))
    if x0 + bw > mx + mw - 1:
        x0 = max(mx + 1, mx + mw - 1 - bw)
    if y0 + bh > my + mh - 1:
        y0 = max(my + 1, my + mh - 1 - bh)
    return x0, y0, bw, bh


def _compute_active_wireframe_boxes(
    active_els: Sequence[DeckElement],
    rect: tuple[int, int, int, int],
    page_size: tuple[float, float],
    *,
    narrow: bool,
) -> list[tuple[int, int, int, int]]:
    iw = max(1, rect[2] - 2)
    if not narrow:
        min_w = min(_MIN_ACTIVE_BOX_W, iw)
        return [_project_box_with_min(el, rect, page_size, (min_w, _MIN_ACTIVE_BOX_H)) for el in active_els]
    base_boxes = [
        _project_box_with_min(el, rect, page_size, (_WF_BOX_MIN_W, _WF_BOX_MIN_H)) for el in active_els
    ]
    out: list[tuple[int, int, int, int]] = []
    for idx, (el, base) in enumerate(zip(active_els, base_boxes, strict=True)):
        _, by0, _, bh = base
        by1 = by0 + bh
        shares_row = any(
            oi != idx and ob[1] < by1 and (ob[1] + ob[3]) > by0 for oi, ob in enumerate(base_boxes)
        )
        raw_w = cell_w(f"★ {el.ref}") + 2
        compact_w = cell_w(_compact_proof_tag(el.ref)) + 2
        wanted_w = min(max(_WF_BOX_MIN_W, iw // 2), compact_w) if shares_row else min(iw, raw_w)
        out.append(_project_box_with_min(el, rect, page_size, (max(_WF_BOX_MIN_W, wanted_w), _WF_BOX_MIN_H)))
    return out


def _clip_box_against_foreground(
    box: tuple[int, int, int, int],
    foreground_rects: Sequence[tuple[int, int, int, int]],
) -> tuple[int, int, int, int] | None:
    bx0, by0, bw, bh = box
    bx1 = bx0 + bw
    by1 = by0 + bh
    for fx0, fy0, fx1, fy1 in foreground_rects:
        if fy0 < by1 and fy1 > by0:
            if fx0 <= bx0 and fx1 >= bx1:
                return None
            if bx0 < fx0 < bx1:
                bx1 = min(bx1, fx0)
            elif bx0 < fx1 < bx1:
                bx0 = max(bx0, fx1)
    if bx1 - bx0 < _WF_PIC_CLIP_MIN_W:
        return None
    return bx0, by0, bx1 - bx0, bh


def _partition_wireframe_elements(
    elements: Sequence[DeckElement],
    norm_size: tuple[float, float],
    inner: tuple[int, int],
    *,
    show_active: bool,
) -> tuple[list[DeckElement], list[DeckElement], list[DeckElement]]:
    active_els: list[DeckElement] = []
    inactive_pics: list[DeckElement] = []
    inactive_texts: list[DeckElement] = []
    for el in elements:
        if show_active and el.active:
            active_els.append(el)
        elif not _is_wireframe_noise(el, norm_size, inner):
            if el.label == "picture":
                inactive_pics.append(el)
            else:
                inactive_texts.append(el)
    active_els.sort(key=lambda item: 0 if item.label == "picture" else 1)
    return active_els, inactive_pics, inactive_texts


def _collect_foreground_rects(
    active_rects: Sequence[tuple[int, int, int, int]],
    inactive_texts: Sequence[DeckElement],
    rect: tuple[int, int, int, int],
    norm_size: tuple[float, float],
    *,
    narrow: bool,
) -> list[tuple[int, int, int, int]]:
    foreground_rects = list(active_rects)
    if not narrow:
        return foreground_rects
    ph = norm_size[1]
    ih = rect[3] - 2
    for el in inactive_texts:
        prop_h = (max(0.0, _finite(el.bottom, _finite(el.top)) - _finite(el.top)) / ph) * ih
        if prop_h >= _WF_INLINE_H_NARROW:
            bx0, by0, bw, bh = _project_box_with_min(el, rect, norm_size, (_WF_BOX_MIN_W, _WF_BOX_MIN_H))
            foreground_rects.append((bx0, by0, bx0 + bw, by0 + bh))
    return foreground_rects


def paint_page_wireframe(  # noqa: PLR0913
    canvas: DeckCanvas,
    rect: tuple[int, int, int, int],
    elements: Sequence[DeckElement],
    page_size: tuple[float, float],
    *,
    figure_size_str: str = "",
    show_boxes: bool = True,
    show_active: bool = True,
) -> None:
    mx, my, mw, mh = rect
    if mw < _MIN_WIREFRAME_DIM or mh < _MIN_WIREFRAME_DIM:
        return
    canvas.box(mx, my, mw, mh, pal.GUTTER, pal.VOID, style="single")
    for ry in range(my + 2, my + mh - 1, 3):
        for cx in range(mx + 2, mx + mw - 2, 6):
            canvas.put(cx, ry, "·", pal.LINE, pal.VOID)
    if not show_boxes or not elements:
        return

    norm_size = (max(1.0, _finite(page_size[0], 1.0)), max(1.0, _finite(page_size[1], 1.0)))
    narrow = mw < _WF_NARROW_W
    active_els, inactive_pics, inactive_texts = _partition_wireframe_elements(
        elements, norm_size, (mw - 2, mh - 2), show_active=show_active
    )
    active_boxes = _compute_active_wireframe_boxes(active_els, rect, norm_size, narrow=narrow)
    active_rects = [(bx0, by0, bx0 + bw, by0 + bh) for bx0, by0, bw, bh in active_boxes]
    active_text_rects = [
        (bx0, by0, bx0 + bw, by0 + bh)
        for el, (bx0, by0, bw, bh) in zip(active_els, active_boxes, strict=True)
        if el.label != "picture"
    ]
    foreground_rects = _collect_foreground_rects(active_rects, inactive_texts, rect, norm_size, narrow=narrow)
    ctx = _WireframeContext(
        rect=rect,
        page_size=norm_size,
        narrow=narrow,
        active_rects=active_rects,
        active_text_rects=active_text_rects,
        foreground_rects=foreground_rects,
        figure_size_str=figure_size_str,
    )
    used_spans: dict[int, list[tuple[int, int]]] = {}
    for el in inactive_pics:
        _draw_inactive_picture_box(canvas, el, ctx)
    for el in inactive_texts:
        _draw_inactive_text_element(canvas, el, ctx, used_spans)
    for el, box in zip(active_els, active_boxes, strict=True):
        _draw_active_wireframe_box(canvas, el, box, ctx)


def _draw_inactive_picture_box(canvas: DeckCanvas, el: DeckElement, ctx: _WireframeContext) -> None:
    box = _project_box_with_min(el, ctx.rect, ctx.page_size, (_WF_BOX_MIN_W, _WF_BOX_MIN_H))
    bx0, by0, bw, bh = box
    if ctx.narrow and any(ar[1] < by0 + bh and ar[3] > by0 for ar in ctx.active_rects):
        return
    clipped = _clip_box_against_foreground(box, ctx.foreground_rects)
    if clipped is None:
        return
    bx0, by0, bw, bh = clipped
    colour = _EL_COLORS.get(el.label, pal.BLUE)
    fill_bg = pal.mix(pal.VOID, pal.STORM, 0.32)
    canvas.box(bx0, by0, bw, bh, colour, pal.VOID, style="round")
    canvas.fill(bx0 + 1, by0 + 1, bw - 2, bh - 2, " ", colour, fill_bg)
    lbl = "picture" if bw >= _WF_PIC_FULL_LBL_W else ("pic" if bw >= _WF_PIC_SHORT_LBL_W else "")
    if lbl:
        canvas.put(bx0 + 1, by0, fit(lbl, max(1, bw - 2)), colour, pal.VOID)
    if bh >= _WF_BOX_MIN_H and bw >= _MIN_PREVIEW_BOX_W:
        inner_w = bw - 2
        fig_txt = (
            f"[FIGURE {ctx.figure_size_str}]"
            if ctx.figure_size_str and inner_w >= _WF_FIG_FULL_W + len(ctx.figure_size_str) + 1
            else (
                "[FIGURE]" if inner_w >= _WF_FIG_FULL_W else ("[FIG]" if inner_w >= _WF_FIG_SHORT_W else "")
            )
        )
        if fig_txt:
            canvas.put(bx0 + 1, by0 + 1, fit(fig_txt, inner_w), pal.mix(colour, pal.DIM, 0.45), fill_bg)


def _draw_inactive_text_element(
    canvas: DeckCanvas,
    el: DeckElement,
    ctx: _WireframeContext,
    used_spans: dict[int, list[tuple[int, int]]],
) -> None:
    mx, my, mw, mh = ctx.rect
    pw, ph = ctx.page_size
    iw, ih = mw - 2, mh - 2
    top = _finite(el.top)
    bottom = _finite(el.bottom, top)
    prop_h = (max(0.0, bottom - top) / ph) * ih
    inline_thresh = _WF_INLINE_H_NARROW if ctx.narrow else _WF_INLINE_H_WIDE
    colour = _EL_COLORS.get(el.label, pal.TEAL)
    is_hdr = el.label in ("section_header", "title")

    if prop_h < inline_thresh:
        left = _finite(el.left)
        right = _finite(el.right, left)
        ly = max(my + 1, min(my + mh - 2, my + 1 + round((top / ph) * ih)))
        lx0 = max(mx + 1, min(mx + mw - 3, mx + 1 + round((left / pw) * iw)))
        lx1 = max(lx0 + 1, min(mx + mw - 2, mx + 1 + round((right / pw) * iw) - 1))
        lw = lx1 - lx0 + 1
        snippet = (el.text or "").strip()
        if not snippet or lw < _WF_INLINE_MIN_W:
            return
        if _overlaps_any((lx0, ly, lx1 + 1, ly + 1), ctx.active_rects):
            return
        row_spans = used_spans.setdefault(ly, [])
        if any(lx0 <= end and lx1 >= start for start, end in row_spans):
            return
        row_spans.append((lx0, lx1))
        lcol = pal.mix(colour, pal.BODY if is_hdr else pal.DIM, 0.35)
        end_x = canvas.put(lx0, ly, fit(snippet, lw), lcol, pal.VOID, bold=is_hdr)
        if not ctx.narrow and end_x + 1 <= lx1:
            canvas.hline(end_x + 1, ly, lx1 - end_x, "─", pal.mix(pal.VOID, colour, 0.42), pal.VOID)
        return

    bx0, by0, bw, bh = _project_box_with_min(el, ctx.rect, ctx.page_size, (_WF_BOX_MIN_W, _WF_BOX_MIN_H))
    if _overlaps_any((bx0, by0, bx0 + bw, by0 + bh), ctx.active_rects):
        return
    canvas.box(bx0, by0, bw, bh, colour, pal.VOID, style="round")
    lbl = "hdr" if (is_hdr and bw >= _WF_PIC_SHORT_LBL_W) else ("" if ctx.narrow else el.label)
    if lbl:
        canvas.put(bx0 + 1, by0, fit(lbl, max(1, bw - 2)), colour, pal.VOID)
    if bh >= _WF_BOX_MIN_H and bw >= _MIN_PREVIEW_BOX_W and el.text:
        inner_col = pal.mix(colour, pal.DIM, 0.45)
        inner_w = max(1, bw - 2)
        if not ctx.narrow and bh >= _WF_WRAP_MIN_H:
            canvas.wrap_text(bx0 + 1, by0 + 1, inner_w, bh - 2, el.text, inner_col, pal.VOID)
        else:
            canvas.put(bx0 + 1, by0 + 1, fit(el.text, inner_w), inner_col, pal.VOID)


def _draw_active_wireframe_box(
    canvas: DeckCanvas,
    el: DeckElement,
    box: tuple[int, int, int, int],
    ctx: _WireframeContext,
) -> None:
    bx0, by0, bw, bh = box
    canvas.box(bx0, by0, bw, bh, pal.NEON, pal.SEL, style="heavy")
    raw_tag = f"★ {el.ref}"
    chosen_tag = raw_tag if cell_w(raw_tag) <= max(1, bw - 2) else _compact_proof_tag(el.ref)
    canvas.put(bx0 + 1, by0, fit(chosen_tag, max(1, bw - 2)), pal.WHITE, pal.NEON, bold=True)
    if bh < _MIN_ACTIVE_BOX_H or bw < _MIN_PREVIEW_BOX_W:
        return
    pad_x = 2 if bw >= _WF_PAD_WIDE_W else 1
    inner_w = max(1, bw - 2 * pad_x)
    if el.label == "picture":
        interior_rect = (bx0 + 1, by0 + 1, bx0 + bw - 1, by0 + 2)
        if _overlaps_any(interior_rect, ctx.active_text_rects):
            return
        preview = el.text or (
            f"[FIGURE {ctx.figure_size_str}]"
            if ctx.figure_size_str and inner_w >= _WF_FIG_FULL_W + len(ctx.figure_size_str) + 1
            else ("[FIGURE]" if inner_w >= _WF_FIG_FULL_W else "[FIG]")
        )
        canvas.put(bx0 + pad_x, by0 + 1, fit(preview, inner_w), pal.ICE, pal.SEL, bold=True)
        return
    preview = el.text or el.ref
    if not ctx.narrow and bh >= _WF_WRAP_MIN_H:
        canvas.wrap_text(bx0 + pad_x, by0 + 1, inner_w, bh - 2, preview, pal.ICE, pal.SEL, bold=True)
    else:
        canvas.put(bx0 + pad_x, by0 + 1, fit(preview, inner_w), pal.ICE, pal.SEL, bold=True)


def paint_crop_wireframe(  # noqa: PLR0913
    canvas: DeckCanvas,
    rect: tuple[int, int, int, int],
    *,
    label: str,
    sha_short: str,
    norm_str: str,
    size_str: str,
) -> None:
    cx, cy, cw, ch = rect
    canvas.box(cx, cy, cw, ch, pal.NEON, pal.VOID, style="round")
    if cw < _MIN_CROP_TEXT_W:
        return
    inner = cw - 4
    if ch >= _MIN_CROP_LABEL_H:
        canvas.put(cx + 2, cy + 1, fit(label, inner), pal.NEON, pal.VOID, bold=True)
    if ch >= _MIN_CROP_SHA_H:
        canvas.put(cx + 2, cy + 2, fit(f"sha {sha_short}", inner), pal.ICE, pal.VOID)
    if ch >= _MIN_CROP_NORM_H:
        canvas.put(cx + 2, cy + 3, fit(f"crop {norm_str}", inner), pal.DIM, pal.VOID)
    if ch >= _MIN_CROP_HINT_H:
        canvas.put(cx + 2, cy + 4, fit(f"img {size_str}", inner), pal.CYAN, pal.VOID)


def _overlaps_any(
    box: tuple[int, int, int, int],
    others: Sequence[tuple[int, int, int, int]],
) -> bool:
    x0, y0, x1, y1 = box
    return any(not (y1 <= oy0 or y0 >= oy1) and not (x1 <= ox0 or x0 >= ox1) for ox0, oy0, ox1, oy1 in others)


def _axis_gap(value: float, lo: float, hi: float) -> float:
    if value < lo:
        return lo - value
    if value > hi:
        return value - hi
    return 0.0


def _blit_half_cell(
    canvas: DeckCanvas,
    col: int,
    row: int,
    colors: tuple[int | None, int | None, int],
) -> None:
    top, bot, bg = colors
    if top is None and bot is None:
        return
    if top is not None and bot is not None:
        if top == bot:
            canvas.put(col, row, "█", top, top)
        else:
            canvas.put(col, row, "▀", top, bot)
        return
    if top is not None:
        canvas.put(col, row, "▀", top, bg)
    elif bot is not None:
        canvas.put(col, row, "▄", bot, bg)


class ArtBuffer:
    """Half-block (`▀▄█`) sub-cell pixel rasterizer with `(width, height * 2)` resolution."""

    def __init__(self, width: int, height: int, *, fill: int | None = None) -> None:
        self.width = max(1, width)
        self.height = max(1, height)
        self.px_w = self.width
        self.px_h = self.height * _HALF_BLOCK_SCALE
        self._px: list[int | None] = [fill] * (self.px_w * self.px_h)

    def set_px(self, x: int, y: int, color: int | None) -> None:
        """Set pixel `(x, y)` to a 24-bit RGB color or `None` for transparency."""
        if 0 <= x < self.px_w and 0 <= y < self.px_h:
            self._px[y * self.px_w + x] = color

    def get_px(self, x: int, y: int) -> int | None:
        """Return the color at pixel `(x, y)`, or `None` when unset or out of bounds."""
        if 0 <= x < self.px_w and 0 <= y < self.px_h:
            return self._px[y * self.px_w + x]
        return None

    def rect(self, bounds: tuple[int, int, int, int], color: int | None) -> None:
        """Fill pixel rectangle `(x, y, w, h)` with `color`."""
        x, y, w, h = bounds
        x0, x1 = max(0, x), min(self.px_w, x + w)
        y0, y1 = max(0, y), min(self.px_h, y + h)
        if x1 <= x0 or y1 <= y0:
            return
        span_len = x1 - x0
        for py in range(y0, y1):
            base = py * self.px_w
            self._px[base + x0 : base + x1] = [color] * span_len

    def stadium(self, bounds: tuple[int, int, int, int], color: int | None) -> None:
        """Fill a capsule/pill shape inside pixel rectangle `(x, y, w, h)`."""
        x, y, w, h = bounds
        if w <= 0 or h <= 0:
            return
        radius = min(w, h) * _HALF_RATIO
        cx0, cx1 = x + radius, x + w - radius
        cy0, cy1 = y + radius, y + h - radius
        r_sq = radius * radius
        x0, x1 = max(0, x), min(self.px_w, x + w)
        y0, y1 = max(0, y), min(self.px_h, y + h)
        for py in range(y0, y1):
            dy = _axis_gap(py + _HALF_RATIO, cy0, cy1)
            dy_sq = dy * dy
            base = py * self.px_w
            for px in range(x0, x1):
                dx = _axis_gap(px + _HALF_RATIO, cx0, cx1)
                if dx * dx + dy_sq <= r_sq:
                    self._px[base + px] = color

    def rrect(self, bounds: tuple[int, int, int, int], color: int | None, *, radius: int = 1) -> None:
        """Fill a rounded pixel rectangle `(x, y, w, h)` with corner `radius`."""
        x, y, w, h = bounds
        if w <= 0 or h <= 0:
            return
        if radius <= 0:
            self.rect(bounds, color)
            return
        if radius * _HALF_BLOCK_SCALE >= min(w, h):
            self.stadium(bounds, color)
            return
        ix0, ix1 = x + radius, x + w - 1 - radius
        iy0, iy1 = y + radius, y + h - 1 - radius
        r_sq = float(radius * radius)
        x0, x1 = max(0, x), min(self.px_w, x + w)
        y0, y1 = max(0, y), min(self.px_h, y + h)
        for py in range(y0, y1):
            dy = _axis_gap(float(py), float(iy0), float(iy1))
            dy_sq = dy * dy
            base = py * self.px_w
            for px in range(x0, x1):
                dx = _axis_gap(float(px), float(ix0), float(ix1))
                if dx * dx + dy_sq <= r_sq:
                    self._px[base + px] = color

    def blit(self, canvas: DeckCanvas, x: int, y: int, *, bg: int = pal.KEEP) -> None:
        """Composite half-block pixel pairs onto `canvas` at top-left cell `(x, y)`."""
        for cy in range(self.height):
            dst_y = y + cy
            if dst_y < 0 or dst_y >= canvas.height:
                continue
            top_base = (cy * _HALF_BLOCK_SCALE) * self.px_w
            bot_base = top_base + self.px_w
            for cx in range(self.width):
                dst_x = x + cx
                if dst_x < 0 or dst_x >= canvas.width:
                    continue
                _blit_half_cell(canvas, dst_x, dst_y, (self._px[top_base + cx], self._px[bot_base + cx], bg))


class DotBuffer:
    """Sub-cell dot rasterizer supporting 2x4 Braille (`0x2800..0x28FF`) and 2x2 Quadrant blocks."""

    def __init__(self, width: int, height: int, *, quadrants: bool = False) -> None:
        self.width = max(1, width)
        self.height = max(1, height)
        self.quadrants = quadrants
        self.sub_x = _BRAILLE_SUB_X
        self.sub_y = _QUADRANT_SUB_Y if quadrants else _BRAILLE_SUB_Y
        self.y_aspect = _QUADRANT_Y_ASPECT if quadrants else 1.0
        self.px_w = self.width * self.sub_x
        self.px_h = self.height * self.sub_y
        self._px: list[int | None] = [None] * (self.px_w * self.px_h)

    def clear(self) -> None:
        """Reset every sub-cell dot to transparent."""
        self._px[:] = [None] * len(self._px)

    def set_px(self, x: int, y: int, color: int | None) -> None:
        """Set sub-cell dot `(x, y)` to a 24-bit RGB color or `None` to clear it."""
        if 0 <= x < self.px_w and 0 <= y < self.px_h:
            self._px[y * self.px_w + x] = color

    def get_px(self, x: int, y: int) -> int | None:
        """Return the color at sub-cell dot `(x, y)`, or `None` when unset or out of bounds."""
        if 0 <= x < self.px_w and 0 <= y < self.px_h:
            return self._px[y * self.px_w + x]
        return None

    def line(self, start: tuple[float, float], end: tuple[float, float], color: int | None) -> None:
        """Draw a sub-cell line segment from `start` to `end` in `color`."""
        x0, y0 = start
        x1, y1 = end
        steps = max(1, math.ceil(max(abs(x1 - x0), abs(y1 - y0))))
        for idx in range(steps + 1):
            frac = idx / steps
            self.set_px(round(x0 + (x1 - x0) * frac), round(y0 + (y1 - y0) * frac), color)

    def ring(
        self,
        center: tuple[float, float],
        radii: tuple[float, float],
        color: int | None,
        *,
        y_scale: float | None = None,
    ) -> None:
        """Fill an annulus around `center` with `(r_inner, r_outer)` aspect-corrected by `y_scale`."""
        cx, cy = center
        r_in, r_out = radii
        if r_out <= 0.0 or r_out < r_in:
            return
        scale = self.y_aspect if y_scale is None else y_scale
        in_sq = max(0.0, r_in) ** 2
        out_sq = r_out * r_out
        x0 = max(0, math.floor(cx - r_out))
        x1 = min(self.px_w - 1, math.ceil(cx + r_out))
        ry = r_out / max(scale, _MIN_Y_SCALE)
        y0 = max(0, math.floor(cy - ry))
        y1 = min(self.px_h - 1, math.ceil(cy + ry))
        for py in range(y0, y1 + 1):
            dy = (py + _HALF_RATIO - cy) * scale
            dy_sq = dy * dy
            base = py * self.px_w
            for px in range(x0, x1 + 1):
                dx = px + _HALF_RATIO - cx
                dist_sq = dx * dx + dy_sq
                if in_sq <= dist_sq <= out_sq:
                    self._px[base + px] = color

    def disc(
        self,
        center: tuple[float, float],
        radius: float,
        color: int | None,
        *,
        y_scale: float | None = None,
    ) -> None:
        """Fill a circle around `center` of `radius` aspect-corrected by `y_scale`."""
        self.ring(center, (0.0, radius), color, y_scale=y_scale)

    def _sample_cell(self, cx: int, cy: int) -> tuple[int, int]:
        bits = _QUADRANT_BITS if self.quadrants else _BRAILLE_BITS
        mask = 0
        red = green = blue = count = 0
        row_start = cy * self.sub_y
        col_start = cx * self.sub_x
        for sy in range(self.sub_y):
            base = (row_start + sy) * self.px_w + col_start
            for sx in range(self.sub_x):
                colour = self._px[base + sx]
                if colour is not None:
                    mask |= bits[sy][sx]
                    red += colour >> _RGB_SHIFT_R
                    green += (colour >> _RGB_SHIFT_G) & _BYTE_MASK
                    blue += colour & _BYTE_MASK
                    count += 1
        if count == 0:
            return 0, pal.ICE
        fg = (
            (round(red / count) << _RGB_SHIFT_R)
            | (round(green / count) << _RGB_SHIFT_G)
            | round(blue / count)
        )
        return mask, fg

    def blit(
        self,
        canvas: DeckCanvas,
        x: int,
        y: int,
        *,
        bg: int = pal.KEEP,
        bold: bool = False,
    ) -> None:
        """Composite lit Braille or Quadrant cells onto `canvas` at top-left cell `(x, y)`."""
        for cy in range(self.height):
            dst_y = y + cy
            if dst_y < 0 or dst_y >= canvas.height:
                continue
            for cx in range(self.width):
                dst_x = x + cx
                if dst_x < 0 or dst_x >= canvas.width:
                    continue
                mask, fg = self._sample_cell(cx, cy)
                if mask == 0:
                    continue
                glyph = _QUADRANT_CHARS[mask] if self.quadrants else chr(_BRAILLE_BASE | mask)
                canvas.put(dst_x, dst_y, glyph, fg, bg, bold=bold)
