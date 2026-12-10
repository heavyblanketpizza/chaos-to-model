"""Image annotation and terminal inline-graphics encoding for the Signal Deck TUI."""

import base64
import io
from collections.abc import Sequence
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from chaos_to_model.adapters.page_image import PageImage

type RGB = tuple[int, int, int]

_NEON: RGB = (255, 46, 151)
_CYAN: RGB = (125, 207, 255)
_BLUE: RGB = (122, 162, 247)
_TEAL: RGB = (115, 218, 202)
_LILAC: RGB = (187, 154, 247)
_GOLD: RGB = (224, 175, 104)
_SLATE: RGB = (86, 95, 137)
_WHITE: RGB = (255, 255, 255)

_LABEL_COLORS: dict[str, RGB] = {
    "picture": _BLUE,
    "section_header": _LILAC,
    "title": _LILAC,
    "caption": _GOLD,
    "text": _TEAL,
    "list_item": _TEAL,
    "table": _CYAN,
    "page_header": _SLATE,
    "page_footer": _SLATE,
}

_KITTY_CHUNK = 4096
_MIN_PIXELS = 8
_RETICLE_MIN = 6


@dataclass(frozen=True, slots=True)
class DeckBox:
    """One layout element bounding box in page-point coordinates for inline page annotation."""

    ref: str
    label: str
    left: float
    top: float
    right: float
    bottom: float
    active: bool = False
    tag: str = ""


def annotate_page_png(
    page: PageImage,
    boxes: Sequence[DeckBox],
    *,
    max_width: int,
    max_height: int,
) -> bytes:
    """Render a `PageImage` scaled to fit `(max_width, max_height)` with bounding boxes and proof reticles."""
    base = Image.frombytes("RGB", (page.width, page.height), page.rgb)
    resized, overlay, draw = _prepare_overlay(base, max_width=max_width, max_height=max_height)
    target_w, target_h = resized.size
    sx = target_w / max(1.0, page.page_width)
    sy = target_h / max(1.0, page.page_height)

    ordered = sorted(boxes, key=lambda item: 1 if item.active else 0)
    for item in ordered:
        x0 = max(0, min(target_w - 1, round(item.left * sx)))
        y0 = max(0, min(target_h - 1, round(item.top * sy)))
        x1 = max(x0 + 1, min(target_w - 1, round(item.right * sx)))
        y1 = max(y0 + 1, min(target_h - 1, round(item.bottom * sy)))
        if item.active:
            draw.rectangle([x0, y0, x1, y1], fill=(*_NEON, 44), outline=(*_NEON, 255), width=3)
            _draw_reticle(draw, (x0, y0, x1, y1), (target_w, target_h))
            if item.tag:
                _draw_tag(draw, (x0, max(0, y0 - 15)), item.tag, bg_rgb=_NEON, bounds=(target_w, target_h))
        else:
            rgb = _LABEL_COLORS.get(item.label, _BLUE)
            draw.rectangle([x0, y0, x1, y1], fill=(*rgb, 18), outline=(*rgb, 175), width=1)

    return _compose_png(resized, overlay)


def frame_asset_png(
    raw_bytes: bytes,
    *,
    max_width: int,
    max_height: int,
    border_rgb: RGB = _NEON,
    label: str = "",
) -> bytes | None:
    """Decode raw figure/plate bytes, scale to fit `(max_width, max_height)`, and add a Signal Deck frame."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            image = opened.convert("RGB")
    except (OSError, UnidentifiedImageError, ValueError):
        return None
    resized, overlay, draw = _prepare_overlay(image, max_width=max_width, max_height=max_height)
    target_w, target_h = resized.size
    draw.rectangle([0, 0, target_w - 1, target_h - 1], outline=(*border_rgb, 255), width=2)
    if label:
        _draw_tag(draw, (3, 3), label, bg_rgb=border_rgb, bounds=(target_w, target_h))
    return _compose_png(resized, overlay)


def _prepare_overlay(
    image: Image.Image,
    *,
    max_width: int,
    max_height: int,
) -> tuple[Image.Image, Image.Image, ImageDraw.ImageDraw]:
    scale = min(
        max(_MIN_PIXELS, max_width) / max(1, image.width),
        max(_MIN_PIXELS, max_height) / max(1, image.height),
    )
    target_w = max(_MIN_PIXELS, round(image.width * scale))
    target_h = max(_MIN_PIXELS, round(image.height * scale))
    resized = image.resize((target_w, target_h), Image.Resampling.LANCZOS).convert("RGBA")
    overlay = Image.new("RGBA", resized.size, (0, 0, 0, 0))
    return resized, overlay, ImageDraw.Draw(overlay, "RGBA")


def _compose_png(base: Image.Image, overlay: Image.Image) -> bytes:
    composed = Image.alpha_composite(base, overlay).convert("RGB")
    buf = io.BytesIO()
    composed.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def encode_kitty(png_bytes: bytes, *, cols: int, rows: int, image_id: int = 1) -> str:
    """Encode PNG bytes as chunked Kitty Graphics Protocol APC escape sequences."""
    payload = base64.b64encode(png_bytes).decode("ascii")
    if not payload:
        return ""
    chunks = [payload[pos : pos + _KITTY_CHUNK] for pos in range(0, len(payload), _KITTY_CHUNK)]
    parts: list[str] = []
    last = len(chunks) - 1
    for index, chunk in enumerate(chunks):
        more = 1 if index < last else 0
        if index == 0:
            header = f"a=T,f=100,i={image_id},c={max(1, cols)},r={max(1, rows)},q=2,m={more}"
        else:
            header = f"m={more}"
        parts.append(f"\x1b_G{header};{chunk}\x1b\\")
    return "".join(parts)


def clear_kitty() -> str:
    """Return the Kitty Graphics Protocol escape sequence that clears all placed images."""
    return "\x1b_Ga=d,d=A,q=2\x1b\\"


def encode_iterm2(png_bytes: bytes, *, cols: int, rows: int) -> str:
    """Encode PNG bytes as an iTerm2 / WezTerm OSC 1337 inline image sequence."""
    payload = base64.b64encode(png_bytes).decode("ascii")
    if not payload:
        return ""
    return (
        f"\x1b]1337;File=inline=1;size={len(png_bytes)};"
        f"width={max(1, cols)};height={max(1, rows)};preserveAspectRatio=1:{payload}\x07"
    )


def _draw_reticle(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    bounds: tuple[int, int],
) -> None:
    x0, y0, x1, y1 = rect
    width, height = bounds
    arm = max(_RETICLE_MIN, round(min(x1 - x0, y1 - y0) * 0.25))
    color = (*_CYAN, 255)
    corners = (
        (max(0, x0 - 2), max(0, y0 - 2), 1, 1),
        (min(width - 1, x1 + 2), max(0, y0 - 2), -1, 1),
        (max(0, x0 - 2), min(height - 1, y1 + 2), 1, -1),
        (min(width - 1, x1 + 2), min(height - 1, y1 + 2), -1, -1),
    )
    for cx, cy, dx, dy in corners:
        draw.line([(cx, cy), (cx + dx * arm, cy)], fill=color, width=2)
        draw.line([(cx, cy), (cx, cy + dy * arm)], fill=color, width=2)


def _draw_tag(
    draw: ImageDraw.ImageDraw,
    origin: tuple[int, int],
    tag: str,
    *,
    bg_rgb: RGB,
    bounds: tuple[int, int],
) -> None:
    x, y = origin
    max_w, max_h = bounds
    font = ImageFont.load_default()
    box = draw.textbbox((0, 0), tag, font=font)
    tw = (box[2] - box[0]) + 8
    th = (box[3] - box[1]) + 4
    x0 = max(0, min(max_w - tw, x))
    y0 = max(0, min(max_h - th, y))
    draw.rectangle([x0, y0, min(max_w - 1, x0 + tw), min(max_h - 1, y0 + th)], fill=(*bg_rgb, 238))
    draw.text((x0 + 4, y0 + 2), tag, fill=(*_WHITE, 255), font=font)
