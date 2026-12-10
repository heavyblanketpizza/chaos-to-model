"""Boss Cabinet opening choreography for Signal Deck in full (100x18) and compact (80x16) cuts."""

import math
from dataclasses import dataclass
from enum import StrEnum

from chaos_to_model.cli.opening.face import ARCADE_7, COMPACT_5, GlyphCell, word_cells
from chaos_to_model.cli.opening.palette import (
    CHASSIS,
    COOL_STOPS,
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
    NIGHT,
    ORANGE,
    PLAIN,
    SLATE,
    TEAL,
    TO_STOPS,
    VU_STOPS,
    WARM_STOPS,
    WHITE,
    mix,
    ramp,
)

DURATION = 2.6
_LOCK_AT = 2.22
_LOCKING_AT = 0.80
_SHEEN_START = 2.00
_SHEEN_LEN = 0.52

_LED_GLYPH = "◉"
_REEL_FRAMES = ("◴", "◷", "◶", "◵")
_REEL_IDLE = "◎"
_VU_BLOCKS = "▁▂▃▄▅▆▇█"
_DIAG_L = "\u2571"
_DIAG_R = "\u2572"
_INNER_PAD = 2
_GLITCH_GLYPHS = ("░", "▒", "▓", "▀", "▄", "▌", "▐", _DIAG_L, _DIAG_R, "━")
_STATIC_GLYPHS = ("░", "▒", _DIAG_L, _DIAG_R, "┄")

_VU_REST_FULL = (
    0.20,
    0.34,
    0.52,
    0.68,
    0.80,
    0.88,
    0.76,
    0.62,
    0.72,
    0.58,
    0.46,
    0.38,
    0.30,
    0.22,
    0.16,
)
_VU_REST_COMPACT = (0.22, 0.44, 0.68, 0.84, 0.72, 0.62, 0.50, 0.36, 0.24, 0.16)
_VU_PEAK_OFFSETS = (0.04, 0.09, 0.15, 0.22, 0.30, 0.38)
_BEVEL_7 = (
    (WHITE, 0.18),
    (WHITE, 0.08),
    (NIGHT, 0.08),
    (WHITE, 0.15),
    (WHITE, 0.0),
    (NIGHT, 0.14),
    (NIGHT, 0.22),
)
_BEVEL_5 = (
    (WHITE, 0.18),
    (WHITE, 0.08),
    (WHITE, 0.14),
    (NIGHT, 0.12),
    (NIGHT, 0.22),
)

_MASK32 = 0xFFFFFFFF
_HASH_SEED = 0x9E3779B9
_HASH_MUL_KEY = 0x85EBCA6B
_HASH_MUL_A = 0x7FEB352D
_HASH_MUL_B = 0x846CA68B
_RANGE32 = 4294967296.0


class Layout(StrEnum):
    """Responsive cabinet sizes matched to terminal dimensions."""

    FULL = "full"
    COMPACT = "compact"


@dataclass(frozen=True, slots=True)
class _Geometry:
    width: int
    height: int
    margin: int
    inner: int
    hero_row: int
    hero_rows: int
    chaos_col: int
    chaos_width: int
    to_col: int
    to_width: int
    model_col: int
    model_width: int
    bulkhead_row: int
    bay_top: int
    vu_row: int
    reel_row: int
    roof_row: int
    foot_row: int
    plinth_row: int
    vu_bands: int
    vu_rest: tuple[float, ...]
    chaos_cells: tuple[GlyphCell, ...]
    to_cells: tuple[GlyphCell, ...]
    model_cells: tuple[GlyphCell, ...]


_FULL_GEOM = _Geometry(
    width=100,
    height=18,
    margin=2,
    inner=96,
    hero_row=3,
    hero_rows=7,
    chaos_col=4,
    chaos_width=34,
    to_col=41,
    to_width=14,
    model_col=58,
    model_width=34,
    bulkhead_row=11,
    bay_top=12,
    vu_row=13,
    reel_row=14,
    roof_row=15,
    foot_row=16,
    plinth_row=17,
    vu_bands=15,
    vu_rest=_VU_REST_FULL,
    chaos_cells=word_cells("CHAOS", 3, 4, ARCADE_7, gap=1),
    to_cells=word_cells("TO", 3, 41, ARCADE_7, gap=2),
    model_cells=word_cells("MODEL", 3, 58, ARCADE_7, gap=1),
)

_COMPACT_GEOM = _Geometry(
    width=80,
    height=16,
    margin=1,
    inner=78,
    hero_row=3,
    hero_rows=5,
    chaos_col=2,
    chaos_width=29,
    to_col=33,
    to_width=12,
    model_col=47,
    model_width=29,
    bulkhead_row=9,
    bay_top=10,
    vu_row=11,
    reel_row=12,
    roof_row=13,
    foot_row=14,
    plinth_row=15,
    vu_bands=10,
    vu_rest=_VU_REST_COMPACT,
    chaos_cells=word_cells("CHAOS", 3, 2, COMPACT_5, gap=1),
    to_cells=word_cells("TO", 3, 33, COMPACT_5, gap=1),
    model_cells=word_cells("MODEL", 3, 47, COMPACT_5, gap=1),
)

_GEOMS: dict[Layout, _Geometry] = {Layout.FULL: _FULL_GEOM, Layout.COMPACT: _COMPACT_GEOM}


@dataclass(frozen=True, slots=True)
class Scene:
    """One opening performance: chosen cabinet layout, deterministic seed, caption, and duration."""

    layout: Layout
    seed: int
    caption: str
    width: int
    height: int
    end: float


@dataclass(frozen=True, slots=True)
class Frame:
    """One rendered terminal frame: flat row-major character, color, and bold buffers."""

    width: int
    height: int
    chars: list[str]
    ink: list[int]
    bold: list[bool]

    def text(self) -> str:
        """Plain characters alone, one trimmed line per row."""
        lines = ("".join(self.chars[at : at + self.width]) for at in range(0, len(self.chars), self.width))
        return "\n".join(line.rstrip() for line in lines)


class _Canvas:
    def __init__(self, geom: _Geometry) -> None:
        self._geom = geom
        size = geom.width * geom.height
        self.chars = [" "] * size
        self.ink = [PLAIN] * size
        self.bold = [False] * size

    def put(self, row: int, col: int, text: str, ink: int = PLAIN, *, bold: bool = False) -> None:
        geom = self._geom
        if not (0 <= row < geom.height):
            return
        base = row * geom.width + geom.margin
        for offset, char in enumerate(text):
            target = col + offset
            if 0 <= target < geom.inner and char != " ":
                cell = base + target
                self.chars[cell] = char
                self.ink[cell] = ink
                self.bold[cell] = bold

    def at(self, row: int, col: int) -> str:
        geom = self._geom
        if 0 <= row < geom.height and 0 <= col < geom.inner:
            return self.chars[row * geom.width + geom.margin + col]
        return " "

    def finish(self) -> Frame:
        return Frame(
            width=self._geom.width,
            height=self._geom.height,
            chars=self.chars,
            ink=self.ink,
            bold=self.bold,
        )


def layout_for(columns: int, lines: int) -> Layout | None:
    """Pick the best Boss Cabinet layout for a terminal of `columns` by `lines`, or `None` if too small."""
    if columns >= _FULL_GEOM.width and lines >= _FULL_GEOM.height + 2:
        return Layout.FULL
    if columns >= _COMPACT_GEOM.width and lines >= _COMPACT_GEOM.height + 2:
        return Layout.COMPACT
    return None


def scene(layout: Layout, seed: int = 0, *, caption: str = "") -> Scene:
    """Create a deterministic Boss Cabinet opening scene."""
    geom = _GEOMS[layout]
    return Scene(
        layout=layout, seed=seed, caption=caption, width=geom.width, height=geom.height, end=DURATION
    )


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return low if value < low else min(value, high)


def _smooth(value: float) -> float:
    clamped = _clamp(value)
    return clamped * clamped * (3.0 - 2.0 * clamped)


def _ease_out(value: float, power: float) -> float:
    return 1.0 - (1.0 - _clamp(value)) ** power


def _ease_io(value: float) -> float:
    clamped = _clamp(value)
    return 4.0 * clamped**3 if clamped < 0.5 else 1.0 - (-2.0 * clamped + 2.0) ** 3 / 2.0  # noqa: PLR2004


def _span(now: float, start: float, length: float) -> float:
    return _clamp((now - start) / length) if length > 0.0 else float(now >= start)


def _hash32(value: int) -> int:
    mixed = value & _MASK32
    mixed = ((mixed ^ (mixed >> 16)) * _HASH_MUL_A) & _MASK32
    mixed = ((mixed ^ (mixed >> 15)) * _HASH_MUL_B) & _MASK32
    return mixed ^ (mixed >> 16)


def _rnd(*keys: int) -> float:
    acc = _HASH_SEED
    for key in keys:
        acc = _hash32(acc ^ ((key * _HASH_MUL_KEY) & _MASK32))
    return acc / _RANGE32


def _pick(items: tuple[str, ...], *keys: int) -> str:
    return items[int(_rnd(*keys) * len(items))]


def _bevel_ink(base: int, dy: int, rows: int) -> int:
    table = _BEVEL_7 if rows == _FULL_GEOM.hero_rows else _BEVEL_5
    target, amount = table[min(dy, len(table) - 1)]
    return mix(base, target, amount) if amount > 0.0 else base


def _sheen(ink: int, col: int, dy: int, now: float, width: int) -> int:
    progress = _span(now, _SHEEN_START, _SHEEN_LEN)
    if progress <= 0.0 or progress >= 1.0:
        return ink
    sheen_x = -4.0 + progress * (width + 12.0)
    diag = col - dy * 1.35
    primary = abs(diag - sheen_x)
    boost = 0.0
    if primary < 6.8:  # noqa: PLR2004
        shoulder = (1.0 - primary / 6.8) ** 2 * 0.42
        core = (1.0 - primary / 2.2) * 0.48 if primary < 2.2 else 0.0  # noqa: PLR2004
        boost = min(0.76, shoulder + core)
    trail = abs(diag - (sheen_x - 7.5))
    if trail < 2.2:  # noqa: PLR2004
        boost = max(boost, (1.0 - trail / 2.2) ** 2 * 0.34)
    if boost <= 0.0:
        return ink
    target = WHITE if boost > 0.44 else mix(ICE, WHITE, 0.62)  # noqa: PLR2004
    return mix(ink, target, boost)


def _led_color(now: float) -> int:
    if now >= _LOCK_AT:
        return TEAL
    if now >= _LOCKING_AT:
        return LILAC if int(now * 10.0) % 2 == 0 else CYAN
    return ORANGE if int(now * 8.0) % 2 == 0 else GOLD


def _draw_outer_cabinet(canvas: _Canvas, geom: _Geometry, now: float) -> None:
    locked = now >= _LOCK_AT
    locking = _LOCKING_AT <= now < _LOCK_AT
    led_ink = _led_color(now)
    right = geom.inner - 1

    canvas.put(1, 0, "┏━━", CHASSIS)
    canvas.put(1, right - 2, "━━┓", CHASSIS)
    canvas.put(1, 4, _LED_GLYPH, led_ink, bold=True)
    canvas.put(1, 6, "CHAOS-TO-MODEL", PLAIN, bold=True)

    center_col = (geom.inner - 20) // 2 if geom.inner >= _FULL_GEOM.inner else (geom.inner - 11) // 2
    canvas.put(1, 21, "━" * (center_col - 22), CHASSIS)
    if geom.inner >= _FULL_GEOM.inner:
        canvas.put(1, center_col, "SIGNAL DECK", CHASSIS, bold=True)
        canvas.put(1, center_col + 12, "·", FAINT)
        canvas.put(1, center_col + 14, "SIDE A", LILAC, bold=True)
        center_end = center_col + 20
    else:
        canvas.put(1, center_col, "SIGNAL DECK", CHASSIS, bold=True)
        center_end = center_col + 11

    badge_glyph, badge_ink, word, word_ink = (
        ("✓", TEAL, "LOCKED", PLAIN)
        if locked
        else ("◈", LILAC, "LOCKING", CHASSIS)
        if locking
        else ("▸", ORANGE, "SYNCING", GOLD)
    )
    led_col = right - 4
    badge_start = led_col - len(word) - 3
    canvas.put(1, center_end + 1, "━" * (badge_start - center_end - 2), CHASSIS)
    canvas.put(1, badge_start, badge_glyph, badge_ink, bold=True)
    canvas.put(1, badge_start + 2, word, word_ink, bold=True)
    canvas.put(1, led_col, _LED_GLYPH, TEAL if locked else led_ink, bold=True)

    for row in range(2, geom.plinth_row):
        if row != geom.bulkhead_row:
            canvas.put(row, 0, "┃", CHASSIS)
            canvas.put(row, right, "┃", CHASSIS)
    canvas.put(geom.bulkhead_row, 0, "┠" + "─" * (geom.inner - 2) + "┨", CHASSIS)
    canvas.put(geom.plinth_row, 0, "┗" + "━" * (geom.inner - 2) + "┛", CHASSIS)


def _draw_keystone(canvas: _Canvas, geom: _Geometry, now: float) -> None:
    to_lit = _span(now, 0.72, 0.40)
    if to_lit <= 0.0:
        return
    top_trim = geom.hero_row - 1
    bot_trim = geom.hero_row + geom.hero_rows
    lock_spike = max(0.0, 1.0 - abs(now - 1.08) / 0.14) if 0.94 <= now <= 1.22 else 0.0  # noqa: PLR2004
    twinkle_a = max(0.0, 1.0 - abs(now - 2.26) / 0.10) if 2.16 <= now <= 2.36 else 0.0  # noqa: PLR2004
    twinkle_b = max(0.0, 1.0 - abs(now - 2.36) / 0.10) if 2.26 <= now <= 2.46 else 0.0  # noqa: PLR2004
    twinkle = max(twinkle_a, twinkle_b)

    frame_ink = IRIS if to_lit >= 1.0 else mix(LILAC, WHITE, (1.0 - to_lit) * 0.55)
    core_ink = LILAC if to_lit >= 1.0 else WHITE
    if lock_spike > 0.0:
        frame_ink = mix(frame_ink, WHITE, lock_spike * 0.65)
        core_ink = mix(core_ink, WHITE, lock_spike * 0.85)
    elif twinkle > 0.0:
        core_ink = mix(mix(core_ink, GOLD, 0.35), WHITE, twinkle * 0.82)

    left_edge = geom.to_col - 1
    side_len = (geom.to_width + 2 - 4) // 2
    right_start = left_edge + side_len + 4
    for row, dy_k, corner_l, corner_r in (
        (top_trim, -1, "╭", "╮"),
        (bot_trim, geom.hero_rows, "╰", "╯"),
    ):
        left_bar = corner_l + "─" * (side_len - 1)
        right_bar = "─" * (side_len - 1) + corner_r
        for idx, char in enumerate(left_bar):
            col = left_edge + idx
            canvas.put(row, col, char, _sheen(frame_ink, col, dy_k, now, geom.inner))
        for idx, char in enumerate("▸━━◂"):
            col = left_edge + side_len + idx
            canvas.put(row, col, char, _sheen(core_ink, col, dy_k, now, geom.inner), bold=True)
        for idx, char in enumerate(right_bar):
            col = right_start + idx
            canvas.put(row, col, char, _sheen(frame_ink, col, dy_k, now, geom.inner))

    spark_l = left_edge + side_len - 1
    spark_r = right_start
    if twinkle_a > 0.35:  # noqa: PLR2004
        j_ink = mix(GOLD, WHITE, twinkle_a * 0.85)
        canvas.put(top_trim, spark_l, "✦", j_ink, bold=True)
        canvas.put(bot_trim, spark_r, "✦", j_ink, bold=True)
    if twinkle_b > 0.35:  # noqa: PLR2004
        j_ink = mix(ICE, WHITE, twinkle_b * 0.85)
        canvas.put(top_trim, spark_r, "✦", j_ink, bold=True)
        canvas.put(bot_trim, spark_l, "✦", j_ink, bold=True)


def _draw_hero_trim(canvas: _Canvas, geom: _Geometry, now: float) -> None:
    top_trim = geom.hero_row - 1
    bot_trim = geom.hero_row + geom.hero_rows
    canvas.put(top_trim, _INNER_PAD, "┌", FAINT)
    canvas.put(top_trim, geom.inner - 3, "┐", FAINT)
    canvas.put(bot_trim, _INNER_PAD, "└", FAINT)
    canvas.put(bot_trim, geom.inner - 3, "┘", FAINT)

    _draw_keystone(canvas, geom, now)

    mid_row = geom.hero_row + geom.hero_rows // 2
    mid_dy = geom.hero_rows // 2
    if now >= 0.82:  # noqa: PLR2004
        c_left = MAGENTA if now >= 1.18 else WHITE  # noqa: PLR2004
        col_l = geom.to_col - 2
        canvas.put(mid_row, col_l, "▸", _sheen(c_left, col_l, mid_dy, now, geom.inner), bold=True)
    if now >= 1.16:  # noqa: PLR2004
        c_right = CYAN if now >= 1.48 else WHITE  # noqa: PLR2004
        col_r = geom.to_col + geom.to_width + 1
        canvas.put(mid_row, col_r, "▸", _sheen(c_right, col_r, mid_dy, now, geom.inner), bold=True)


def _draw_chaos(canvas: _Canvas, geom: _Geometry, now: float, seed: int) -> None:
    turb = 1.0 - _smooth(_span(now, 0.62, 0.50))
    tick = int(now * 20.0)
    zone_right = geom.chaos_col + geom.chaos_width + 1
    if turb > 0.04:  # noqa: PLR2004
        for row in range(geom.hero_row, geom.hero_row + geom.hero_rows):
            for col in range(2, zone_right):
                if _rnd(seed, row * 41, col * 19, tick) < 0.22 * turb:
                    glyph = _pick(_STATIC_GLYPHS, seed, row, col, tick)
                    ink = ramp(WARM_STOPS, _clamp((col - 2) / max(1.0, zone_right - 3.0)))
                    canvas.put(row, col, glyph, ink)

    min_row, max_row = geom.hero_row - 1, geom.hero_row + geom.hero_rows
    for cell in geom.chaos_cells:
        jitter = (_rnd(seed, cell.letter, cell.dy, 5) - 0.5) * 0.14
        start = 0.02 + cell.letter * 0.105 + jitter
        progress = _span(now, start, 0.42)
        if progress <= 0.0:
            continue
        base = ramp(WARM_STOPS, (cell.col - geom.chaos_col) / max(1.0, geom.chaos_width - 1.0))
        ink = _bevel_ink(base, cell.dy, geom.hero_rows)
        if progress < 1.0:
            ease = 1.0 - _ease_out(progress, 2.5)
            row_at = cell.row + round(ease * (_rnd(seed, cell.row, cell.col, 17) * 4.0 - 2.0))
            col_at = cell.col + round(ease * (_rnd(seed, cell.row, cell.col, 13) * 6.0 - 3.0))
            if min_row <= row_at <= max_row and _INNER_PAD <= col_at <= zone_right:
                if progress < 0.52 and _rnd(seed, cell.row, cell.col, tick) > progress:  # noqa: PLR2004
                    glitch = _pick(_GLITCH_GLYPHS, seed, cell.row, cell.col, tick)
                    canvas.put(row_at, col_at, glitch, mix(ink, WHITE, 0.28))
                else:
                    canvas.put(row_at, col_at, cell.char, mix(ink, WHITE, (1.0 - progress) * 0.35))
        else:
            flash = max(0.0, 1.0 - (now - (start + 0.42)) / 0.20) if now < 1.5 else 0.0  # noqa: PLR2004
            final_ink = _sheen(mix(ink, WHITE, flash * 0.34), cell.col, cell.dy, now, geom.inner)
            canvas.put(cell.row, cell.col, cell.char, final_ink)


def _draw_to(canvas: _Canvas, geom: _Geometry, now: float) -> None:
    to_p = _span(now, 0.74, 0.46)
    if to_p <= 0.0:
        return
    center_dy = (geom.hero_rows - 1) / 2.0
    open_dist = _ease_out(to_p, 2.2) * (center_dy + 0.6)
    to_flash = max(0.0, 1.0 - _span(now, 1.04, 0.36)) if to_p >= 0.55 else 0.0  # noqa: PLR2004
    for cell in geom.to_cells:
        if abs(cell.dy - center_dy) > open_dist:
            continue
        across = (cell.col - geom.to_col) / max(1.0, geom.to_width - 1.0)
        ink = _bevel_ink(ramp(TO_STOPS, across * 0.82), cell.dy, geom.hero_rows)
        if to_p < 1.0:
            ink = mix(ink, WHITE, (1.0 - to_p) * 0.56)
        elif to_flash > 0.0 and now < 1.55:  # noqa: PLR2004
            ink = mix(ink, WHITE, to_flash * 0.44)
        canvas.put(cell.row, cell.col, cell.char, _sheen(ink, cell.col, cell.dy, now, geom.inner))


def _draw_model(canvas: _Canvas, geom: _Geometry, now: float) -> None:
    mod_p = _ease_out(_span(now, 1.18, 0.84), 1.65)
    if mod_p <= 0.0:
        return
    front = geom.model_col + mod_p * (geom.model_width + 1.5)
    scan_col = int(front)
    scanning = mod_p < 1.0
    for cell in geom.model_cells:
        delta = front - cell.col
        if delta < -2.2:  # noqa: PLR2004
            continue
        base = ramp(COOL_STOPS, (cell.col - geom.model_col) / max(1.0, geom.model_width - 1.0))
        ink = _bevel_ink(base, cell.dy, geom.hero_rows)
        if delta < 0.0:
            canvas.put(cell.row, cell.col, "░", mix(CYAN, WHITE, 0.45))
        elif delta < 3.2 and scanning:  # noqa: PLR2004
            boost = (1.0 - delta / 3.2) ** 1.2
            canvas.put(cell.row, cell.col, cell.char, mix(ink, WHITE, boost * 0.86))
        else:
            canvas.put(cell.row, cell.col, cell.char, _sheen(ink, cell.col, cell.dy, now, geom.inner))

    scan_limit = geom.model_col + geom.model_width
    if scanning and geom.model_col <= scan_col <= scan_limit:
        for row in range(geom.hero_row, geom.hero_row + geom.hero_rows):
            if scan_col - 1 >= geom.model_col and canvas.at(row, scan_col - 1) == " ":
                canvas.put(row, scan_col - 1, "░", mix(CYAN, CHASSIS, 0.45))
            canvas.put(row, scan_col, "┃", WHITE, bold=True)
        if scan_col < scan_limit:
            pip = mix(CYAN, WHITE, 0.72)
            canvas.put(geom.hero_row - 1, scan_col, "▾", pip, bold=True)
            canvas.put(geom.hero_row + geom.hero_rows, scan_col, "▴", pip, bold=True)


def _vu_raw_level(geom: _Geometry, channel: int, band: int, now: float, seed: int) -> float:
    clamped = _clamp(now, 0.0, DURATION)
    rest_v = geom.vu_rest[band]
    chaos_env = 1.0 - _smooth(_span(clamped, 0.76, 0.32))
    to_atk = _smooth(_span(clamped, 0.92, 0.16))
    to_dec = math.exp(-max(0.0, clamped - 1.11) * 5.6) if clamped >= 1.11 else 1.0  # noqa: PLR2004
    to_spike = to_atk * to_dec * (1.0 - _smooth(_span(clamped, 1.38, 0.16)))
    peak_band = (geom.vu_bands - 1) * 0.39
    bell = math.exp(-(((band - peak_band) / (geom.vu_bands * 0.28)) ** 2))
    sync_burst = to_spike * (0.46 + 0.56 * bell)
    settle = _smooth(_span(clamped, 1.96, 0.52))

    if channel == 0:
        p1 = _rnd(seed, band, 11) * math.tau
        p2 = _rnd(seed, band, 23) * math.tau
        f1 = 8.5 + _rnd(seed, band, 31) * 5.5
        f2 = 13.0 + _rnd(seed, band, 41) * 6.0
        center = (geom.vu_bands - 1) * 0.46 + (geom.vu_bands * 0.35) * math.sin(
            clamped * 7.8 + _rnd(seed, 77) * math.tau
        )
        lump = math.exp(-(((band - center) / (geom.vu_bands * 0.22)) ** 2))
        pulse = (0.5 + 0.5 * math.sin(clamped * f1 + p1)) ** 2.1
        spark = (0.5 + 0.5 * math.sin(clamped * f2 + p2)) ** 3.2
        chaos_l = _clamp(0.12 + 0.46 * lump + 0.44 * pulse * (0.45 + 0.55 * lump) + 0.32 * spark)
        mid_wave = 0.09 * math.sin(clamped * 9.0 + band * 0.65) * (1.0 - settle)
        base_l = rest_v * (1.0 - chaos_env) + chaos_l * chaos_env + mid_wave
        return _clamp(max(base_l, sync_burst) * (1.0 - settle) + rest_v * settle)

    standby_r = 0.07 + 0.07 * (0.5 + 0.5 * math.sin(clamped * 6.5 + band * 0.72))
    mod_p = _ease_out(_span(clamped, 1.18, 0.84), 1.65)
    across = (geom.vu_bands - 1 - band) / max(1.0, geom.vu_bands - 1.0)
    band_prog = _smooth(_clamp(mod_p * 1.38 - across * 0.42))
    climb_front = (
        math.exp(-((across - mod_p * 1.05) ** 2) / 0.035) * (1.0 - settle) * _span(clamped, 1.18, 0.10)
    )
    r_wave = 0.10 * math.sin(clamped * 10.5 - band * 0.62) * band_prog * (1.0 - settle)
    climbed_r = standby_r * (1.0 - band_prog) + (rest_v + r_wave + 0.42 * climb_front) * band_prog
    return _clamp(max(climbed_r, sync_burst) * (1.0 - settle) + rest_v * settle)


def _draw_vu_row(canvas: _Canvas, geom: _Geometry, now: float, seed: int) -> None:
    locked = now >= _LOCK_AT
    vent = "░░░" if geom.inner >= _FULL_GEOM.inner else "░░"
    canvas.put(geom.vu_row, 5, vent, GUTTER)
    canvas.put(geom.vu_row, geom.inner - 5 - len(vent), vent, GUTTER)

    vu_l_label = 10 if geom.inner >= _FULL_GEOM.inner else 8
    vu_r_label = geom.inner - vu_l_label - 4
    canvas.put(geom.vu_row, vu_l_label, "VU-L", SLATE, bold=True)
    canvas.put(geom.vu_row, vu_r_label, "VU-R", SLATE, bold=True)

    left_start = vu_l_label + 5
    right_end = vu_r_label - 2
    hold_env = 1.0 - _smooth(_span(now, 2.34, 0.18))
    l_hot = _clamp(1.0 - _span(now, 0.85, 0.80))
    to_hot = _smooth(_span(now, 0.92, 0.14)) * (1.0 - _smooth(_span(now, 1.14, 0.24)))

    for channel in (0, 1):
        ch_hot = max(l_hot if channel == 0 else 0.18, to_hot * 0.85) * hold_env
        for band in range(geom.vu_bands):
            lvl = _vu_raw_level(geom, channel, band, now, seed)
            peak = lvl
            if hold_env > 0.02:  # noqa: PLR2004
                for dt in _VU_PEAK_OFFSETS:
                    if now - dt >= 0.0:
                        peak = max(peak, _vu_raw_level(geom, channel, band, now - dt, seed) - dt * 0.42)
            col = left_start + band if channel == 0 else right_end - band
            idx = min(7, max(0, int(lvl * 7.99)))
            if hold_env > 0.06 and peak >= 0.72 and peak - lvl >= 0.30 and lvl < 0.34:  # noqa: PLR2004
                cap = mix(GOLD, WHITE, (0.55 + 0.35 * _clamp((peak - 0.72) / 0.28)) * hold_env)
                canvas.put(geom.vu_row, col, "▔", cap, bold=True)
            elif hold_env > 0.06 and lvl >= 0.84:  # noqa: PLR2004
                cap = mix(GOLD, WHITE, (0.45 + 0.48 * _clamp((lvl - 0.84) / 0.16)) * hold_env)
                canvas.put(geom.vu_row, col, _VU_BLOCKS[idx], cap, bold=True)
            else:
                ink = ramp(VU_STOPS, _clamp(lvl * (0.72 + 0.38 * ch_hot)))
                if hold_env > 0.06 and peak >= 0.78 and peak - lvl >= 0.18:  # noqa: PLR2004
                    ink = mix(ink, GOLD, 0.42 * hold_env)
                canvas.put(geom.vu_row, col, _VU_BLOCKS[idx], ink)

    timer_str = f"00:0{now:.1f}"
    status_code = "OK" if locked else "--"
    status_ink = GREEN if locked else GOLD
    if geom.inner >= _FULL_GEOM.inner:
        canvas.put(geom.vu_row, 35, "[", SLATE)
        canvas.put(geom.vu_row, 37, timer_str, GOLD, bold=True)
        canvas.put(geom.vu_row, 45, "·", FAINT)
        canvas.put(geom.vu_row, 47, "HI-BIAS", CHASSIS, bold=True)
        canvas.put(geom.vu_row, 55, "·", FAINT)
        canvas.put(geom.vu_row, 57, status_code, status_ink, bold=True)
        canvas.put(geom.vu_row, 60, "]", SLATE)
    else:
        start = (geom.inner - 16) // 2
        canvas.put(geom.vu_row, start, "[", SLATE)
        canvas.put(geom.vu_row, start + 2, timer_str, GOLD, bold=True)
        canvas.put(geom.vu_row, start + 10, "·", FAINT)
        canvas.put(geom.vu_row, start + 12, status_code, status_ink, bold=True)
        canvas.put(geom.vu_row, start + 15, "]", SLATE)


def _draw_cassette_bay(canvas: _Canvas, geom: _Geometry, now: float, seed: int, caption: str) -> None:
    locked = now >= _LOCK_AT
    spinning = now < DURATION
    bay_right = geom.inner - 4

    badge_col = (geom.inner - 26) // 2
    canvas.put(geom.bay_top, 3, "╭" + "─" * (badge_col - 5), CHASSIS)
    canvas.put(geom.bay_top, badge_col, "◈", LILAC, bold=True)
    canvas.put(geom.bay_top, badge_col + 2, "SIGNAL DECK", CHASSIS, bold=True)
    canvas.put(geom.bay_top, badge_col + 14, "·", FAINT)
    canvas.put(geom.bay_top, badge_col + 16, "TAPE BAY", IRIS, bold=True)
    canvas.put(geom.bay_top, badge_col + 25, "◈", CYAN, bold=True)
    right_rail = badge_col + 27
    canvas.put(geom.bay_top, right_rail, "─" * (bay_right - right_rail) + "╮", CHASSIS)

    for row in (geom.vu_row, geom.reel_row, geom.roof_row):
        canvas.put(row, 3, "│", CHASSIS)
        canvas.put(row, bay_right, "│", CHASSIS)

    _draw_vu_row(canvas, geom, now, seed)

    vent = "░░░" if geom.inner >= _FULL_GEOM.inner else "░░"
    canvas.put(geom.reel_row, 5, vent, GUTTER)
    canvas.put(geom.reel_row, geom.inner - 5 - len(vent), vent, GUTTER)

    reel_l = 11 if geom.inner >= _FULL_GEOM.inner else 9
    reel_r = geom.inner - reel_l - 3
    reel_glyph = _REEL_FRAMES[int(now * 7.5) % 4] if spinning else _REEL_IDLE
    canvas.put(geom.reel_row, reel_l, f"({reel_glyph})", ORANGE, bold=True)
    canvas.put(geom.reel_row, reel_r, f"({reel_glyph})", ORANGE, bold=True)

    rail_start = reel_l + 4
    rail_len = reel_r - 1 - rail_start
    canvas.put(geom.reel_row, rail_start, "━" * rail_len, SLATE)
    bead_p = 0.04 + 0.74 * _ease_io(_span(now, 0.08, 2.14))
    bead_col = rail_start + int(_clamp(bead_p) * (rail_len - 6))
    canvas.put(geom.reel_row, bead_col, "━━", CORAL)
    canvas.put(geom.reel_row, bead_col + 2, "━━", LILAC)
    canvas.put(geom.reel_row, bead_col + 4, "━▸", CYAN, bold=True)

    roof_l = 26 if geom.inner >= _FULL_GEOM.inner else 18
    roof_r = geom.inner - 1 - roof_l
    canvas.put(geom.roof_row, roof_l, _DIAG_L, CHASSIS)
    canvas.put(geom.roof_row, roof_l + 1, "▔" * (roof_r - roof_l - 1), CHASSIS)
    canvas.put(geom.roof_row, roof_r, _DIAG_R, CHASSIS)

    leg_l = roof_l - 1
    leg_r = roof_r + 1
    canvas.put(geom.foot_row, 3, "╰" + "─" * (leg_l - 5) + "╴", CHASSIS)
    canvas.put(geom.foot_row, leg_l, _DIAG_L, CHASSIS)
    canvas.put(geom.foot_row, leg_r, _DIAG_R, CHASSIS)
    canvas.put(geom.foot_row, leg_r + 1, "╶" + "─" * (bay_right - leg_r - 2) + "╯", CHASSIS)

    pin_l = leg_l + 5
    pin_r = leg_r - 5
    pin_glint = max(0.0, 1.0 - abs(now - 2.30) / 0.14) if 2.16 <= now <= 2.44 else 0.0  # noqa: PLR2004
    pin_ink = mix(TEAL, WHITE, pin_glint * 0.72) if locked else SLATE
    canvas.put(geom.foot_row, pin_l, "◈", pin_ink, bold=pin_glint > 0.35)  # noqa: PLR2004
    canvas.put(geom.foot_row, pin_r, "◈", pin_ink, bold=pin_glint > 0.35)  # noqa: PLR2004

    _draw_footer_caption(canvas, geom, now, caption, pin_r - pin_l - 3)


def _draw_footer_caption(
    canvas: _Canvas,
    geom: _Geometry,
    now: float,
    caption: str,
    room: int,
) -> None:
    locked = now >= _LOCK_AT
    clean = caption.strip()
    name, _, rest = clean.partition(" ")
    prefix = "▶ READY" if locked else "▸ LOAD "
    suffix = f" · {clean}" if clean else ""
    max_cap = max(0, room - len(prefix) - 3)
    if clean and len(clean) > max_cap:
        trimmed = clean[:max_cap]
        name, _, rest = trimmed.partition(" ")
        suffix = f" · {trimmed}" if trimmed else ""
    total_len = len(prefix) + len(suffix)
    start = (geom.inner - total_len) // 2

    if locked:
        canvas.put(geom.foot_row, start, "▶", TEAL, bold=True)
        canvas.put(geom.foot_row, start + 2, "READY", CHASSIS, bold=True)
    else:
        canvas.put(geom.foot_row, start, "▸", ORANGE, bold=True)
        canvas.put(geom.foot_row, start + 2, "LOAD ", GOLD, bold=True)

    if not name:
        return
    at = start + len(prefix)
    canvas.put(geom.foot_row, at + 1, "·", FAINT)
    canvas.put(geom.foot_row, at + 3, name, LILAC, bold=True)
    if rest:
        canvas.put(geom.foot_row, at + 4 + len(name), rest, PLAIN, bold=True)


def frame(opening: Scene, at: float | None = None) -> Frame:
    """Render `opening` at `at` seconds in, or at rest when `at` is `None` or past `opening.end`."""
    geom = _GEOMS[opening.layout]
    now = opening.end if at is None else _clamp(at, 0.0, opening.end)
    canvas = _Canvas(geom)
    _draw_outer_cabinet(canvas, geom, now)
    _draw_hero_trim(canvas, geom, now)
    _draw_chaos(canvas, geom, now, opening.seed)
    _draw_to(canvas, geom, now)
    _draw_model(canvas, geom, now)
    _draw_cassette_bay(canvas, geom, now, opening.seed, opening.caption)
    return canvas.finish()
