# pyright: reportUnknownMemberType=false

import math
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

from PIL import ExifTags, Image, ImageOps, ImageSequence

from chaos_to_model.adapters.geometry import POINTS_PER_INCH, PageProfile
from chaos_to_model.store.rows import PageFeatures

_DEFAULT_DPI = 72.0
_SIXTEEN_BIT = "I;16"
_EIGHT_BIT_PEAK = 255
_SIXTEEN_TO_EIGHT = 256
_ALPHA_MODES = frozenset({"RGBA", "LA", "PA"})
_WHITE = (255, 255, 255, 255)
RASTER_FORMATS = ("BMP", "GIF", "JPEG", "PNG", "TIFF", "WEBP")
_TURNED = frozenset({5, 6, 7, 8})


@contextmanager
def open_image(path: Path) -> Generator[Image.Image]:
    with path.open("rb") as stream, Image.open(stream, formats=RASTER_FORMATS) as image:
        yield image


def has_turned_frame(path: Path) -> bool:
    with open_image(path) as image:
        return any(
            getattr(frame, "tag_v2", {}).get(ExifTags.Base.Orientation) in _TURNED
            for frame in ImageSequence.Iterator(image)
        )


def image_pages(path: Path) -> list[PageProfile]:
    with open_image(path) as image:
        return [_profile(frame, index + 1) for index, frame in enumerate(ImageSequence.Iterator(image))]


def eight_bit(image: Image.Image) -> Image.Image:
    if not (image.mode.startswith(_SIXTEEN_BIT) or (image.mode == "I" and _peak(image) > _EIGHT_BIT_PEAK)):
        return image
    grey = image.convert("I").point(lambda level: level / _SIXTEEN_TO_EIGHT).convert("L")
    clear = image.info.get("transparency")
    if isinstance(clear, int):
        grey.info["transparency"] = clear // _SIXTEEN_TO_EIGHT
    return grey


def rgb_of(image: Image.Image) -> Image.Image:
    eight = eight_bit(image)
    if eight.mode not in _ALPHA_MODES and "transparency" not in eight.info:
        return eight.convert("RGB")
    rgba = eight.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", rgba.size, _WHITE), rgba).convert("RGB")


def valid_dpi(stated: object) -> tuple[float, float]:
    if not isinstance(stated, tuple):
        return (_DEFAULT_DPI, _DEFAULT_DPI)
    values = cast("tuple[object, ...]", stated)
    if len(values) != 2:  # noqa: PLR2004
        return (_DEFAULT_DPI, _DEFAULT_DPI)
    raw_x, raw_y = values
    try:
        dpi_x, dpi_y = float(cast("float", raw_x)), float(cast("float", raw_y))
    except (TypeError, ValueError):
        return (_DEFAULT_DPI, _DEFAULT_DPI)
    if (dpi_x, dpi_y) == (1.0, 1.0):
        return (_DEFAULT_DPI, _DEFAULT_DPI)
    if not (math.isfinite(dpi_x) and math.isfinite(dpi_y) and dpi_x > 0 and dpi_y > 0):
        return (_DEFAULT_DPI, _DEFAULT_DPI)
    return (dpi_x, dpi_y)


def shown_frame(path: Path, page_no: int) -> tuple[Image.Image, tuple[float, float]]:
    with open_image(path) as source:
        frames = getattr(source, "n_frames", 1)
        if not 1 <= page_no <= frames:
            raise IndexError(f"page {page_no} is outside 1..{frames} of {path}")
        source.seek(page_no - 1)
        dpi_x, dpi_y = valid_dpi(source.info.get("dpi"))
        oriented = ImageOps.exif_transpose(source)
        if oriented.size != source.size:
            dpi_x, dpi_y = dpi_y, dpi_x
        return rgb_of(oriented), (dpi_x / POINTS_PER_INCH, dpi_y / POINTS_PER_INCH)


def fitted(image: Image.Image, max_side: int, *, fill: bool) -> Image.Image:
    longest = max(image.size)
    if longest == max_side or (longest < max_side and not fill):
        return image
    factor = max_side / longest
    size = (max(1, round(image.width * factor)), max(1, round(image.height * factor)))
    return image.resize(size, Image.Resampling.LANCZOS)


def _peak(image: Image.Image) -> float:
    return cast("tuple[float, float]", image.getextrema())[1]


def _profile(frame: Image.Image, page_no: int) -> PageProfile:
    dpi_x, dpi_y = valid_dpi(frame.info.get("dpi"))
    oriented = ImageOps.exif_transpose(frame)
    width_px, height_px = oriented.size
    if oriented.size != frame.size:
        dpi_x, dpi_y = dpi_y, dpi_x
    features = PageFeatures(
        char_count=0,
        text_area_ratio=0.0,
        image_area_ratio=1.0,
        image_count=1,
        replacement_char_ratio=0.0,
        script_hist=(),
        invisible_chars=0,
        offpage_chars=0,
        tiny_font_chars=0,
    )
    return PageProfile(
        page_no=page_no,
        width_pt=round(width_px * POINTS_PER_INCH / dpi_x, 3),
        height_pt=round(height_px * POINTS_PER_INCH / dpi_y, 3),
        rotation=0,
        features=features,
    )
