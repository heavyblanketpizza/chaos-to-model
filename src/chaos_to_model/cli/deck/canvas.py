"""CJK-safe terminal canvas, ANSI fg/bg encoder, and retro-arcade Signal Deck widgets."""

import math
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from rich.color import Color, ColorSystem
from rich.console import Console
from rich.style import Style
from rich.text import Text

from chaos_to_model.cli.deck import palette as pal
from chaos_to_model.inspection.deck import DeckElement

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
_FFT_MIN_REM = 0.05
_MIN_WIREFRAME_DIM = 4
_MIN_PREVIEW_BOX_W = 6


@dataclass(frozen=True, slots=True)
class ImageSlot:
    """Cell rectangle where an inline terminal graphic (Kitty/iTerm2 PNG) can be placed."""

    kind: Literal["page", "crop"]
    col: int
    row: int
    width: int
    height: int


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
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
    return clamp((now - start) / length) if length > 0 else float(now >= start)


def typed(text: str, now: float, start: float, *, cps: float = 140.0) -> str:
    if now <= start:
        return ""
    count = int((now - start) * cps)
    return text if count >= len(text) else text[:count]


def is_wide(ch: str) -> bool:
    return bool(ch) and unicodedata.east_asian_width(ch) in ("W", "F")


def cell_w(text: str) -> int:
    return sum(2 if is_wide(ch) else 1 for ch in text)


def fit(text: str, max_cols: int) -> str:
    if max_cols <= 0:
        return ""
    if cell_w(text) <= max_cols:
        return text
    if max_cols == 1:
        return "…"
    out: list[str] = []
    used = 0
    for ch in text:
        width = 2 if is_wide(ch) else 1
        if used + width > max_cols - 1:
            out.append("…")
            break
        out.append(ch)
        used += width
    return "".join(out)


def wrap_cjk(text: str, max_cols: int, max_lines: int) -> list[str]:
    if not text or max_cols <= 0 or max_lines <= 0:
        return []
    lines: list[str] = []
    cur = ""
    cur_w = 0
    for ch in text:
        if ch == "\n":
            lines.append(cur.rstrip())
            cur, cur_w = "", 0
            if len(lines) >= max_lines:
                return lines
            continue
        width = 2 if is_wide(ch) else 1
        if cur_w + width > max_cols:
            space = cur.rfind(" ")
            if space > len(cur) // 2 and space > 0:
                lines.append(cur[:space].rstrip())
                rem = cur[space + 1 :] + ch
                cur, cur_w = rem, cell_w(rem)
            else:
                lines.append(cur.rstrip())
                cur = "" if ch == " " else ch
                cur_w = 0 if ch == " " else width
            if len(lines) >= max_lines:
                lines[-1] = fit(lines[-1], max_cols)
                return lines
        else:
            if not cur and ch == " ":
                continue
            cur += ch
            cur_w += width
    if cur and len(lines) < max_lines:
        lines.append(cur.rstrip())
    return lines[:max_lines]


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
        if row < 0 or row >= self.height:
            return col + cell_w(text)
        x = col
        base = row * self.width
        style = (fg, bg, bold)
        for ch in text:
            width = 2 if is_wide(ch) else 1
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
        x = col
        for ch in text:
            width = 2 if is_wide(ch) else 1
            if ch != " ":
                self.put(x, row, ch, fg, bg, bold=bold)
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
        x0 = right_col - cell_w(text)
        self.put(x0, row, text, fg, bg, bold=bold)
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
        for ry in range(r0, r1):
            base = ry * self.width
            if c0 > 0 and self.wide_trail[base + c0]:
                self.ch[base + c0 - 1] = " "
                self.wide_lead[base + c0 - 1] = False
            if c1 < self.width and c1 > 0 and self.wide_lead[base + c1 - 1]:
                self.ch[base + c1] = " "
                self.wide_trail[base + c1] = False
            for cx in range(c0, c1):
                idx = base + cx
                self.ch[idx] = ch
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


def draw_blended_fft(  # noqa: PLR0913, PLR0917
    canvas: DeckCanvas,
    col: int,
    row: int,
    width: int,
    height: int,
    now: float,
    settle_u: float,
    *,
    bg: int = pal.VOID,
    energy: float = 1.0,
) -> None:
    canvas.fill(col, row, width, height, " ", pal.ICE, bg)
    stops = pal.VU_RAMP
    su = clamp(settle_u)
    en = clamp(energy, 0.25, 1.35)
    for i in range(width):
        u = i / max(1, width - 1)
        bell = math.exp(-(((u - 0.5) / 0.28) ** 2)) * 0.78 + 0.14
        lvl_settled = clamp(bell + 0.06 * math.sin(i * 1.7))
        wave = 0.5 + 0.5 * math.sin(now * 7.2 + i * 0.65) * math.cos(now * 3.1 - i * 0.31)
        lvl_live = clamp((bell * 0.55 + wave * 0.45) * en)
        lvl = lvl_live * (1.0 - su) + lvl_settled * su
        full = lvl * height
        for r_idx in range(height):
            y = row + height - 1 - r_idx
            rem = full - r_idx
            if rem <= _FFT_MIN_REM:
                continue
            ch = VU_BLOCKS[min(7, int(clamp(rem) * 8))]
            colour = pal.ramp(stops, r_idx / max(1, height - 1))
            canvas.put(col + i, y, ch, colour, bg)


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
    glyph = REEL_IDLE if settled else REEL_FRAMES[int(now * 9.0) % len(REEL_FRAMES)]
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
    active_rects: Sequence[tuple[int, int, int, int]]
    figure_size_str: str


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
    pw, ph = max(1.0, page_size[0]), max(1.0, page_size[1])
    active_rects: list[tuple[int, int, int, int]] = []
    for el in elements:
        if show_active and el.active:
            bx0, by0, bw, bh = _project_box(el, rect, pw, ph, active=True)
            active_rects.append((bx0, by0, bx0 + bw, by0 + bh))

    ctx = _WireframeContext(
        rect=rect,
        page_size=(pw, ph),
        active_rects=active_rects,
        figure_size_str=figure_size_str,
    )
    ordered = sorted(elements, key=lambda item: 1 if (show_active and item.active) else 0)
    for el in ordered:
        _draw_wireframe_element(canvas, el, ctx, is_act=show_active and el.active)


def _draw_wireframe_element(
    canvas: DeckCanvas,
    el: DeckElement,
    ctx: _WireframeContext,
    *,
    is_act: bool,
) -> None:
    bx0, by0, bw, bh = _project_box(el, ctx.rect, ctx.page_size[0], ctx.page_size[1], active=is_act)
    if not is_act and _overlaps_any((bx0, by0, bx0 + bw, by0 + bh), ctx.active_rects):
        return
    colour = pal.NEON if is_act else _EL_COLORS.get(el.label, pal.BLUE)
    if bh <= _MIN_BOX_DIM and not is_act:
        canvas.put(bx0, by0, "─" * bw, colour, pal.VOID)
        canvas.put(bx0, by0, fit(el.text or el.label, bw), pal.DIM, pal.VOID)
        return
    box_bg = pal.SEL if is_act else pal.VOID
    canvas.box(bx0, by0, bw, bh, colour, box_bg, style="heavy" if is_act else "round")
    lbl = f"★ {el.ref}" if is_act else el.label
    canvas.put(
        bx0 + 1,
        by0,
        fit(lbl, max(1, bw - 2)),
        pal.WHITE if is_act else colour,
        pal.NEON if is_act else pal.VOID,
        bold=is_act,
    )
    if bh >= _MIN_ACTIVE_BOX_H and bw >= _MIN_PREVIEW_BOX_W:
        preview = el.text or (f"[FIGURE {ctx.figure_size_str}]" if ctx.figure_size_str else "[FIGURE]")
        canvas.put(
            bx0 + 2,
            by0 + 1,
            fit(preview, max(1, bw - 4)),
            pal.ICE if is_act else pal.DIM,
            box_bg,
            bold=is_act,
        )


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


def _project_box(
    el: DeckElement,
    rect: tuple[int, int, int, int],
    pw: float,
    ph: float,
    *,
    active: bool,
) -> tuple[int, int, int, int]:
    mx, my, mw, mh = rect
    x0 = mx + 1 + round((el.left / pw) * (mw - 2))
    y0 = my + 1 + round((el.top / ph) * (mh - 2))
    x1 = mx + 1 + round((el.right / pw) * (mw - 2))
    y1 = my + 1 + round((el.bottom / ph) * (mh - 2))
    x0 = max(mx + 1, min(mx + mw - 3, x0))
    y0 = max(my + 1, min(my + mh - 3, y0))
    min_w = min(_MIN_ACTIVE_BOX_W, mw - 2) if active else 4
    min_h = _MIN_ACTIVE_BOX_H if active else 2
    bw = max(min_w, min(mx + mw - 1 - x0, x1 - x0))
    bh = max(min_h, min(my + mh - 1 - y0, y1 - y0))
    if x0 + bw > mx + mw - 1:
        x0 = max(mx + 1, mx + mw - 1 - bw)
    if y0 + bh > my + mh - 1:
        y0 = max(my + 1, my + mh - 1 - bh)
    return x0, y0, bw, bh


def _overlaps_any(
    box: tuple[int, int, int, int],
    others: Sequence[tuple[int, int, int, int]],
) -> bool:
    x0, y0, x1, y1 = box
    return any(not (y1 <= oy0 or y0 >= oy1) and not (x1 <= ox0 or x0 >= ox1) for ox0, oy0, ox1, oy1 in others)
