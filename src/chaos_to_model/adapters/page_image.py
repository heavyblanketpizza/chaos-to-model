# pyright: reportUnknownMemberType=false

import base64
import binascii
import io
import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from chaos_to_model.adapters.geometry import POINTS_PER_INCH
from chaos_to_model.adapters.images import fitted, shown_frame
from chaos_to_model.adapters.pdfium import Box, render_shown
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.core.model import Frozen


class RenderedPage(Frozen):
    width: int
    height: int
    rgb: str
    page_width: float
    page_height: float
    dpi: float


@dataclass(frozen=True, slots=True)
class PageImage:
    width: int
    height: int
    rgb: bytes
    page_width: float
    page_height: float
    dpi: float


def render_page_image(  # noqa: PLR0913, PLR0917
    path: Path, media: MediaType, page_no: int, dpi: float, max_side: int, crop: Box | None = None
) -> RenderedPage:
    if not media.paginated:
        raise ValueError(f"a {media.value} document has no pages to render")
    if media is MediaType.PDF:
        image, (page_width, page_height), per_point = render_shown(
            path,
            page_no,
            lambda width, height: _scale(width, height, dpi, max_side, crop=crop is not None),
            crop,
        )
    else:
        try:
            image, (per_x, per_y) = shown_frame(path, page_no)
            page_width, page_height = image.width / per_x, image.height / per_y
            if crop is not None:
                image = image.crop(_pixels(crop, image, per_x, per_y))
            before = image.width
            image = fitted(image, max_side, fill=crop is not None)
            per_point = per_x * image.width / before
        except Image.DecompressionBombError as error:
            raise ValueError(f"raster image exceeds decompression limit: {error}") from None
    before = image.width
    image = fitted(image, max_side, fill=False)
    per_point *= image.width / before
    return RenderedPage(
        width=image.width,
        height=image.height,
        rgb=base64.b64encode(image.tobytes()).decode("ascii"),
        page_width=page_width,
        page_height=page_height,
        dpi=per_point * POINTS_PER_INCH,
    )


def page_image_of(value: object, *, max_side: int) -> PageImage:
    reply = RenderedPage.model_validate(value)
    if not (1 <= reply.width <= max_side and 1 <= reply.height <= max_side):
        raise ValueError(f"a {reply.width} by {reply.height} image is outside 1..{max_side} pixels a side")
    for name, measure in (
        ("page_width", reply.page_width),
        ("page_height", reply.page_height),
        ("dpi", reply.dpi),
    ):
        if not (math.isfinite(measure) and measure > 0):
            raise ValueError(f"{name} must be a positive number, got {measure}")
    try:
        rgb = base64.b64decode(reply.rgb, validate=True)
    except binascii.Error as error:
        raise ValueError(f"the pixels are not base64: {error}") from None
    if len(rgb) != reply.width * reply.height * 3:
        raise ValueError(f"{len(rgb)} bytes are not {reply.width} by {reply.height} RGB pixels")
    return PageImage(reply.width, reply.height, rgb, reply.page_width, reply.page_height, reply.dpi)


def load_raster_page_image(path: Path, *, page_no: int = 1, max_side: int = 1200) -> PageImage:
    """Load an already-ingested CAS raster page image in-process without subprocess overhead."""
    try:
        image, (per_x, per_y) = shown_frame(path, page_no)
        page_width, page_height = image.width / per_x, image.height / per_y
        before = image.width
        image = fitted(image, max_side, fill=False)
        per_point = per_x * image.width / max(1, before)
        rgb = image.tobytes()
    except Image.DecompressionBombError as error:
        raise ValueError(f"raster image exceeds decompression limit: {error}") from None
    return PageImage(
        width=image.width,
        height=image.height,
        rgb=rgb,
        page_width=page_width,
        page_height=page_height,
        dpi=per_point * POINTS_PER_INCH,
    )


def png_of(page: PageImage) -> bytes:
    buffer = io.BytesIO()
    Image.frombytes("RGB", (page.width, page.height), page.rgb).save(buffer, format="PNG")
    return buffer.getvalue()


def _scale(width: float, height: float, dpi: float, max_side: int, *, crop: bool) -> float:
    fit = max_side / max(width, height)
    return fit if crop else min(dpi / POINTS_PER_INCH, fit)


def _pixels(crop: Box, image: Image.Image, per_x: float, per_y: float) -> tuple[int, int, int, int]:
    left = max(0, round(crop[0] * per_x))
    top = max(0, round(crop[1] * per_y))
    right = min(image.width, round(crop[2] * per_x))
    bottom = min(image.height, round(crop[3] * per_y))
    if right <= left or bottom <= top:
        raise ValueError(f"the crop {crop} covers no part of the page")
    return left, top, right, bottom
