# pyright: reportUnknownMemberType=false

import hashlib
import io
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from chaos_to_model.adapters.geometry import POINTS_PER_INCH
from chaos_to_model.adapters.images import fitted, rgb_of, shown_frame
from chaos_to_model.adapters.pdfium import render_page, render_shown
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.core.multimodal import NormBBox

type Box = tuple[float, float, float, float]
type ImageFormat = Literal["png", "webp"]
type _Pixels = tuple[int, int, int, int]

_INK_DELTA = 48
_NEIGHBOURHOOD = 11
_SHRINK = 4
_SPARSE = 1000
_TRIM = (1.0, 99.0)
_PAD = 0.02
_PAGE_SHARE = 0.15
_DCT_SIZE = 32
_HASH_SIZE = 8
_LOW_ENTROPY = 0.75
_NEIGHBOR_GAP_PT = 1.0
_NEIGHBOR_TOUCH_PT = 2.0


@dataclass(frozen=True, slots=True)
class Crop:
    png: bytes
    width: int
    height: int
    sha256: str
    mime_type: Literal["image/png", "image/webp"] = "image/png"


@dataclass(frozen=True, slots=True)
class ImageQuality:
    width: int
    height: int
    aspect_ratio: float
    entropy: float
    blur_variance: float
    is_low_info: bool


@dataclass(frozen=True, slots=True)
class _Page:
    image: Image.Image
    per_point: tuple[float, float]


def cut_figure(  # noqa: PLR0913
    path: Path, media: MediaType, page_no: int, box: Box, *, dpi: int, max_side: int, fmt: ImageFormat = "png"
) -> Crop:
    if media is MediaType.PDF:
        return cut_pdf_region(path, page_no, box, dpi=dpi, max_side=max_side, fmt=fmt)
    page = _page(path, media, page_no, dpi)
    return crop_of(page.image.crop(_pixels(page, box)), max_side, fmt=fmt)


def cut_pdf_region(  # noqa: PLR0913
    path: Path, page_no: int, box: Box, *, dpi: int, max_side: int, fmt: ImageFormat = "png"
) -> Crop:
    """Crop a PDF region directly in PDFium at ``dpi``, then downscale with Lanczos."""
    target_scale = dpi / POINTS_PER_INCH
    try:
        image, _, _ = render_shown(
            path,
            page_no,
            lambda _width, _height: target_scale,
            crop=box,
        )
    except ValueError:
        page = _page(path, MediaType.PDF, page_no, dpi)
        return crop_of(page.image.crop(_pixels(page, box)), max_side, fmt=fmt)
    return crop_of(image, max_side, fmt=fmt)


def cut_asset(  # noqa: PLR0913
    path: Path,
    media: MediaType,
    page_no: int,
    box: Box,
    page_size: tuple[float, float],
    *,
    dpi: int,
    max_side: int,
    pad_ratio: float = 0.015,
    fmt: ImageFormat = "png",
    neighbors: Sequence[Box] = (),
) -> tuple[Crop, NormBBox, NormBBox]:
    """Crop a padded asset and return (Crop, raw_bbox, crop_bbox) in canonical [0.0, 1.0] space."""
    page_w, page_h = page_size
    raw_norm = NormBBox.from_frame(box, page_w, page_h)
    desired_norm = raw_norm.padded(pad_ratio, pad_ratio)
    raw_pt: Box = (
        raw_norm.l * page_w,
        raw_norm.t * page_h,
        raw_norm.r * page_w,
        raw_norm.b * page_h,
    )
    desired_pt: Box = (
        desired_norm.l * page_w,
        desired_norm.t * page_h,
        desired_norm.r * page_w,
        desired_norm.b * page_h,
    )
    clamped_pt = _clamp_padding(raw_pt, desired_pt, neighbors) if neighbors else desired_pt
    crop_norm = desired_norm if clamped_pt == desired_pt else NormBBox.from_frame(clamped_pt, page_w, page_h)
    padded_pt: Box = (
        crop_norm.l * page_w,
        crop_norm.t * page_h,
        crop_norm.r * page_w,
        crop_norm.b * page_h,
    )
    crop = cut_figure(path, media, page_no, padded_pt, dpi=dpi, max_side=max_side, fmt=fmt)
    return crop, raw_norm, crop_norm


def _clamp_padding(
    raw: Box,
    desired: Box,
    neighbors: Sequence[Box],
    *,
    gap_pt: float = _NEIGHBOR_GAP_PT,
    touch_pt: float = _NEIGHBOR_TOUCH_PT,
) -> Box:
    """Stop outward padding clear of adjacent page elements without ever shrinking raw."""
    raw_l, raw_t, raw_r, raw_b = raw
    crop_l, crop_t, crop_r, crop_b = desired
    for n_l, n_t, n_r, n_b in neighbors:
        if n_r < n_l or n_b < n_t:
            continue
        if min(raw_r, n_r) > max(raw_l, n_l):
            mid_y = (n_t + n_b) * 0.5
            if n_b <= raw_t + touch_pt and mid_y < raw_t:
                crop_t = max(crop_t, min(raw_t, n_b + gap_pt))
            if n_t >= raw_b - touch_pt and mid_y > raw_b:
                crop_b = min(crop_b, max(raw_b, n_t - gap_pt))
        if min(raw_b, n_b) > max(raw_t, n_t):
            mid_x = (n_l + n_r) * 0.5
            if n_r <= raw_l + touch_pt and mid_x < raw_l:
                crop_l = max(crop_l, min(raw_l, n_r + gap_pt))
            if n_l >= raw_r - touch_pt and mid_x > raw_r:
                crop_r = min(crop_r, max(raw_r, n_l - gap_pt))
    return (crop_l, crop_t, crop_r, crop_b)


def render_page_asset(  # noqa: PLR0913
    path: Path, media: MediaType, page_no: int, *, dpi: int, max_side: int, fmt: ImageFormat = "png"
) -> Crop:
    page = _page(path, media, page_no, dpi)
    return crop_of(page.image, max_side, fmt=fmt)


def page_figure(  # noqa: PLR0913
    path: Path, media: MediaType, page_no: int, boxes: Sequence[Box], *, dpi: int, max_side: int, ink: float
) -> tuple[Crop, Box] | None:
    page = _page(path, media, page_no, dpi)
    found = _uncovered(page.image, [_pixels(page, box) for box in boxes], ink)
    if found is None:
        return None
    sx, sy = page.per_point
    left, top, right, bottom = found
    return crop_of(page.image.crop(found), max_side), (left / sx, top / sy, right / sx, bottom / sy)


def crop_of(image: Image.Image, max_side: int, *, fmt: ImageFormat = "png") -> Crop:
    rgb = fitted(rgb_of(image), max_side, fill=False)
    buffer = io.BytesIO()
    if fmt == "webp":
        rgb.save(buffer, format="WEBP", lossless=True)
        mime: Literal["image/png", "image/webp"] = "image/webp"
    else:
        rgb.save(buffer, format="PNG")
        mime = "image/png"
    data = buffer.getvalue()
    return Crop(
        png=data, width=rgb.width, height=rgb.height, sha256=hashlib.sha256(data).hexdigest(), mime_type=mime
    )


def crop_bytes(data: bytes, *, max_side: int, fmt: ImageFormat = "png") -> Crop:
    try:
        with Image.open(io.BytesIO(data)) as image:
            return crop_of(ImageOps.exif_transpose(image), max_side, fmt=fmt)
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError(f"image exceeds decompression bomb limit: {error}") from None


def fit_image_bytes(data: bytes, *, max_pixels: int, mime_type: str = "image/png") -> tuple[bytes, str]:
    """Proportionally downscale an encoded image when its pixel count exceeds ``max_pixels``."""
    if max_pixels <= 0:
        return data, mime_type
    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
            if width <= 0 or height <= 0 or width * height <= max_pixels:
                return data, mime_type
            scale = math.sqrt(max_pixels / (width * height))
            new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
            resized = rgb_of(image).resize(new_size, Image.Resampling.LANCZOS)
    except (OSError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        return data, mime_type
    buffer = io.BytesIO()
    if mime_type == "image/webp":
        resized.save(buffer, format="WEBP", lossless=True)
        return buffer.getvalue(), "image/webp"
    if mime_type == "image/jpeg":
        resized.save(buffer, format="JPEG", quality=92)
        return buffer.getvalue(), "image/jpeg"
    resized.save(buffer, format="PNG")
    return buffer.getvalue(), "image/png"


def phash64(image: Image.Image) -> str:
    """Pure NumPy+Pillow 64-bit 2D DCT perceptual hash (16 lowercase hex chars)."""
    small = image.convert("L").resize((_DCT_SIZE, _DCT_SIZE), Image.Resampling.LANCZOS)
    pixels = np.asarray(small, dtype=np.float64)
    dct = _DCT_MATRIX @ pixels @ _DCT_MATRIX.T
    low = dct[:_HASH_SIZE, :_HASH_SIZE].flatten()
    median = float(np.median(low[1:]))
    bits = 0
    for bit_index, value in enumerate(low):
        if value > median:
            bits |= 1 << (63 - bit_index)
    return f"{bits:016x}"


def phash64_bytes(data: bytes) -> str:
    with Image.open(io.BytesIO(data)) as image:
        return phash64(image)


def hamming64(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def measure_quality(image: Image.Image) -> ImageQuality:
    rgb = image.convert("RGB")
    width, height = rgb.size
    ratio = max(width, height) / max(1, min(width, height))
    grey = rgb.convert("L")
    hist = np.asarray(grey.histogram(), dtype=np.float64)
    probs = hist / max(float(hist.sum()), 1.0)
    nz = probs[probs > 0]
    entropy = float(-np.sum(nz * np.log2(nz))) if nz.size else 0.0
    arr = np.asarray(grey, dtype=np.float64)
    if arr.shape[0] >= 3 and arr.shape[1] >= 3:  # noqa: PLR2004
        lap = arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:] - 4.0 * arr[1:-1, 1:-1]
        blur_var = float(np.var(lap))
    else:
        blur_var = 0.0
    return ImageQuality(
        width=width,
        height=height,
        aspect_ratio=round(ratio, 4),
        entropy=round(entropy, 4),
        blur_variance=round(blur_var, 4),
        is_low_info=entropy < _LOW_ENTROPY,
    )


def measure_quality_bytes(data: bytes) -> ImageQuality:
    with Image.open(io.BytesIO(data)) as image:
        return measure_quality(image)


def neutral_grey_image(width: int = 224, height: int = 224) -> bytes:
    """Return a neutral mid-grey PNG placeholder used for blind-image ablation checks."""
    buf = io.BytesIO()
    Image.new("RGB", (max(1, width), max(1, height)), (128, 128, 128)).save(buf, format="PNG")
    return buf.getvalue()


def _dct_basis(size: int) -> np.ndarray:
    grid = np.arange(size, dtype=np.float64)
    matrix = np.cos(math.pi * (2.0 * grid[None, :] + 1.0) * grid[:, None] / (2.0 * size))
    matrix[0, :] *= math.sqrt(1.0 / size)
    matrix[1:, :] *= math.sqrt(2.0 / size)
    return matrix


_DCT_MATRIX = _dct_basis(_DCT_SIZE)


def _page(path: Path, media: MediaType, page_no: int, dpi: int) -> _Page:
    if media is MediaType.PDF:
        per_point = dpi / POINTS_PER_INCH
        return _Page(render_page(path, page_no, dpi), (per_point, per_point))
    return _Page(*shown_frame(path, page_no))


def _pixels(page: _Page, box: Box) -> _Pixels:
    sx, sy = page.per_point
    width, height = page.image.size
    left = min(max(0, round(box[0] * sx)), width - 1)
    top = min(max(0, round(box[1] * sy)), height - 1)
    right = min(width, max(left + 1, round(box[2] * sx)))
    bottom = min(height, max(top + 1, round(box[3] * sy)))
    return left, top, right, bottom


def _uncovered(image: Image.Image, boxes: Sequence[_Pixels], share: float) -> _Pixels | None:
    shrunk = image.convert("L").reduce(_SHRINK)
    grey = np.asarray(shrunk, dtype=np.int16)
    local = np.asarray(shrunk.filter(ImageFilter.MedianFilter(_NEIGHBOURHOOD)), dtype=np.int16)
    ink = np.abs(grey - local) > _INK_DELTA
    total = int(ink.sum())
    if total < grey.size // _SPARSE:
        return None
    covered = np.zeros_like(ink)
    for left, top, right, bottom in boxes:
        covered[top // _SHRINK : bottom // _SHRINK + 1, left // _SHRINK : right // _SHRINK + 1] = True
    outside = ink & ~covered
    if int(outside.sum()) < share * total:
        return None
    rows, columns = np.nonzero(outside)
    top, bottom = (float(value) * _SHRINK for value in np.percentile(rows, _TRIM))
    left, right = (float(value) * _SHRINK for value in np.percentile(columns, _TRIM))
    width, height = image.size
    pad_x, pad_y = _PAD * width, _PAD * height
    found = (
        max(0, int(left - pad_x)),
        max(0, int(top - pad_y)),
        min(width, int(right + _SHRINK + pad_x)),
        min(height, int(bottom + _SHRINK + pad_y)),
    )
    return found if (found[2] - found[0]) * (found[3] - found[1]) >= _PAGE_SHARE * width * height else None
