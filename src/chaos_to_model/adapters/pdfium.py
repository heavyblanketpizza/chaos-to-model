# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import ctypes
from collections import Counter
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image

from chaos_to_model.adapters.geometry import POINTS_PER_INCH, PageProfile, clipped_area
from chaos_to_model.scripts import script_histogram
from chaos_to_model.store.rows import PageFeatures, ScriptCount

type Box = tuple[float, float, float, float]
type _Matrix = tuple[float, float, float, float, float, float]

_INVISIBLE = 3
_REPLACEMENT = {0x0000, 0xFFFD}
_IDENTITY: _Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
_MAX_FORM_DEPTH = 8
_MAX_BG_SIDE_SHARE = 0.85


class PdfEncryptedError(Exception): ...


class PdfCorruptError(Exception): ...


@dataclass(frozen=True, slots=True)
class PdfProbe:
    page_count: int
    permissions: int


def probe_pdf(path: Path) -> PdfProbe:
    try:
        document = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as error:
        if error.err_code in {pdfium_c.FPDF_ERR_PASSWORD, pdfium_c.FPDF_ERR_SECURITY}:
            raise PdfEncryptedError(str(error)) from None
        raise PdfCorruptError(str(error)) from None
    try:
        page_count = len(document)
        if page_count == 0:
            raise PdfCorruptError("the PDF has no pages")
        return PdfProbe(page_count, int(pdfium_c.FPDF_GetDocPermissions(document)) & 0xFFFFFFFF)
    finally:
        document.close()


def page_features(path: Path, tiny_font_pt: float) -> list[PageProfile]:
    with _document(path) as document:
        return [_profile(document[index], index + 1, tiny_font_pt) for index in range(len(document))]


def render_page(path: Path, page_no: int, dpi: int) -> Image.Image:
    with _page(path, page_no) as page:
        scale = dpi / POINTS_PER_INCH
        return page.render(scale=scale).to_pil().convert("RGB")  # pyright: ignore[reportArgumentType]


def render_shown(
    path: Path, page_no: int, scale: Callable[[float, float], float], crop: Box | None = None
) -> tuple[Image.Image, tuple[float, float], float]:
    with _page(path, page_no) as page:
        width, height = (float(side) for side in page.get_size())
        left, top, right, bottom = (0.0, 0.0, width, height) if crop is None else crop
        left, right = max(0.0, left), min(width, right)
        top, bottom = max(0.0, top), min(height, bottom)
        if right <= left or bottom <= top:
            raise ValueError(f"the crop {crop} covers no part of page {page_no}, {width} by {height} points")
        cut = (left, height - bottom, width - right, top)
        factor = scale(right - left, bottom - top)
        bitmap = page.render(scale=factor, crop=cut)  # pyright: ignore[reportArgumentType]
        return bitmap.to_pil().convert("RGB"), (width, height), factor


def text_layer(path: Path, page_no: int) -> str:
    with _document(path) as document:
        return _bounded_text(document, page_no)


def text_layers(path: Path) -> list[str]:
    try:
        with _document(path) as document:
            return [_bounded_text(document, page_no) for page_no in range(1, len(document) + 1)]
    except pdfium.PdfiumError as error:
        raise PdfCorruptError(str(error)) from None


def _bounded_text(document: pdfium.PdfDocument, page_no: int) -> str:
    page = document[page_no - 1]
    textpage = page.get_textpage()
    try:
        return textpage.get_text_bounded()
    finally:
        textpage.close()
        page.close()


@contextmanager
def _document(path: Path) -> Generator[pdfium.PdfDocument]:
    document = pdfium.PdfDocument(path)
    try:
        yield document
    finally:
        document.close()


@contextmanager
def _page(path: Path, page_no: int) -> Generator[pdfium.PdfPage]:
    with _document(path) as document:
        if not 1 <= page_no <= len(document):
            raise IndexError(f"page {page_no} is outside 1..{len(document)} of {path}")
        page = document[page_no - 1]
        try:
            yield page
        finally:
            page.close()


def _profile(page: pdfium.PdfPage, page_no: int, tiny_font_pt: float) -> PageProfile:
    try:
        width, height = page.get_size()
        box = cast("Box", page.get_cropbox())
        area = width * height
        chars = _CharStats.measure(page, box, tiny_font_pt)
        image_count, image_area = _images(page, box)
        features = PageFeatures(
            char_count=chars.count,
            text_area_ratio=min(chars.area / area, 1.0) if area > 0 else 0.0,
            image_area_ratio=min(image_area / area, 1.0) if area > 0 else 0.0,
            image_count=image_count,
            replacement_char_ratio=chars.replacement / chars.count if chars.count else 0.0,
            script_hist=tuple(ScriptCount(script=s, count=n) for s, n in sorted(chars.scripts.items())),
            invisible_chars=chars.invisible,
            offpage_chars=chars.offpage,
            tiny_font_chars=chars.tiny,
        )
        return PageProfile(page_no, float(width), float(height), int(page.get_rotation()), features)
    finally:
        page.close()


@dataclass(slots=True)
class _CharStats:
    count: int = 0
    area: float = 0.0
    replacement: int = 0
    invisible: int = 0
    offpage: int = 0
    tiny: int = 0
    scripts: Counter[str] = field(default_factory=Counter[str])

    @classmethod
    def measure(cls, page: pdfium.PdfPage, box: Box, tiny_font_pt: float) -> "_CharStats":
        stats = cls()
        textpage = page.get_textpage()
        left, right, bottom, top = (ctypes.c_double() for _ in range(4))
        loose = pdfium_c.FS_RECTF()
        text: list[str] = []
        try:
            for index in range(textpage.count_chars()):
                if pdfium_c.FPDFText_IsGenerated(textpage, index):
                    continue
                point = pdfium_c.FPDFText_GetUnicode(textpage, index)
                char = chr(point) if point not in _REPLACEMENT else "\ufffd"
                if char.isspace():
                    continue
                stats.count += 1
                stats.replacement += point in _REPLACEMENT
                text.append(char)
                pdfium_c.FPDFText_GetLooseCharBox(textpage, index, loose)
                stats.tiny += 0 < loose.top - loose.bottom < tiny_font_pt
                text_object = pdfium_c.FPDFText_GetTextObject(textpage, index)
                stats.invisible += (
                    bool(text_object) and pdfium_c.FPDFTextObj_GetTextRenderMode(text_object) == _INVISIBLE
                )
                pdfium_c.FPDFText_GetCharBox(textpage, index, left, right, bottom, top)
                stats.area += clipped_area(left.value, bottom.value, right.value, top.value, box)
                stats.offpage += (
                    right.value < box[0] or left.value > box[2] or top.value < box[1] or bottom.value > box[3]
                )
        finally:
            textpage.close()
        stats.scripts.update(script_histogram("".join(text)))
        return stats


def vector_regions(  # noqa: PLR0913
    path: Path,
    page_no: int,
    *,
    excluded: tuple[Box, ...] = (),
    gap_pt: float = 12.0,
    min_share: float = 0.02,
    min_paths: int = 8,
) -> tuple[Box, ...]:
    """Cluster unboxed PDF vector drawing paths into top-left point-space candidate boxes."""
    with _page(path, page_no) as page:
        width, height = (float(side) for side in page.get_size())
        if width <= 0 or height <= 0:
            return ()
        cropbox = _visible_box(page)
        rotation = int(page.get_rotation())
        raw_boxes: list[Box] = []
        count = pdfium_c.FPDFPage_CountObjects(page)
        for index in range(count):
            obj = pdfium_c.FPDFPage_GetObject(page, index)
            if obj:
                _collect_path_bounds(obj, _IDENTITY, 0, raw_boxes)
        boxes: list[Box] = []
        for raw_box in raw_boxes:
            tl_box = _user_to_shown(raw_box, cropbox, rotation, width, height)
            box_w = tl_box[2] - tl_box[0]
            box_h = tl_box[3] - tl_box[1]
            if box_w <= 0 or box_h <= 0:
                continue
            if box_w >= _MAX_BG_SIDE_SHARE * width and box_h >= _MAX_BG_SIDE_SHARE * height:
                continue
            if _overlaps_any(tl_box, excluded):
                continue
            boxes.append(tl_box)
        if len(boxes) < min_paths:
            return ()
        clusters = _merge_boxes(boxes, gap_pt)
        page_area = width * height
        return tuple(
            box
            for box, path_count in clusters
            if path_count >= min_paths and (box[2] - box[0]) * (box[3] - box[1]) >= min_share * page_area
        )


def _visible_box(page: pdfium.PdfPage) -> Box:
    cb = cast("Box", page.get_cropbox())
    mb = cast("Box", page.get_mediabox())
    clipped = (max(cb[0], mb[0]), max(cb[1], mb[1]), min(cb[2], mb[2]), min(cb[3], mb[3]))
    if clipped[2] > clipped[0] and clipped[3] > clipped[1]:
        return clipped
    return cb


def _compose_matrix(outer: _Matrix, inner: _Matrix) -> _Matrix:
    a1, b1, c1, d1, e1, f1 = outer
    a2, b2, c2, d2, e2, f2 = inner
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _transform_bounds(box: Box, ctm: _Matrix) -> Box:
    a, b, c, d, e, f = ctm
    left, bottom, right, top = box
    xs = (
        a * left + c * bottom + e,
        a * left + c * top + e,
        a * right + c * bottom + e,
        a * right + c * top + e,
    )
    ys = (
        b * left + d * bottom + f,
        b * left + d * top + f,
        b * right + d * bottom + f,
        b * right + d * top + f,
    )
    return (min(xs), min(ys), max(xs), max(ys))


def _collect_path_bounds(obj: object, ctm: _Matrix, depth: int, out: list[Box]) -> None:
    otype = pdfium_c.FPDFPageObj_GetType(obj)
    if otype == pdfium_c.FPDF_PAGEOBJ_PATH:
        left, bottom, right, top = (ctypes.c_float() for _ in range(4))
        if pdfium_c.FPDFPageObj_GetBounds(
            obj, ctypes.byref(left), ctypes.byref(bottom), ctypes.byref(right), ctypes.byref(top)
        ):
            raw: Box = (float(left.value), float(bottom.value), float(right.value), float(top.value))
            out.append(raw if ctm == _IDENTITY else _transform_bounds(raw, ctm))
    elif otype == pdfium_c.FPDF_PAGEOBJ_FORM and depth < _MAX_FORM_DEPTH:
        mat = pdfium_c.FS_MATRIX()
        if pdfium_c.FPDFPageObj_GetMatrix(obj, ctypes.byref(mat)):
            form_ctm: _Matrix = (
                float(mat.a),
                float(mat.b),
                float(mat.c),
                float(mat.d),
                float(mat.e),
                float(mat.f),
            )
            child_ctm = _compose_matrix(ctm, form_ctm)
        else:
            child_ctm = ctm
        for index in range(pdfium_c.FPDFFormObj_CountObjects(obj)):
            child = pdfium_c.FPDFFormObj_GetObject(obj, index)
            if child:
                _collect_path_bounds(child, child_ctm, depth + 1, out)


def _user_to_shown(box: Box, cropbox: Box, rotation: int, width: float, height: float) -> Box:
    crop_l, crop_b, crop_r, crop_t = cropbox
    left, bottom, right, top = box
    u0, u1 = left - crop_l, right - crop_l
    v0, v1 = bottom - crop_b, top - crop_b
    crop_w = crop_r - crop_l
    crop_h = crop_t - crop_b
    rot = rotation % 360
    if rot == 90:  # noqa: PLR2004
        sx0, sy0, sx1, sy1 = v0, u0, v1, u1
    elif rot == 180:  # noqa: PLR2004
        sx0, sy0, sx1, sy1 = crop_w - u1, v0, crop_w - u0, v1
    elif rot == 270:  # noqa: PLR2004
        sx0, sy0, sx1, sy1 = crop_h - v1, crop_w - u1, crop_h - v0, crop_w - u0
    else:
        sx0, sy0, sx1, sy1 = u0, crop_h - v1, u1, crop_h - v0
    return (
        max(0.0, min(sx0, sx1)),
        max(0.0, min(sy0, sy1)),
        min(width, max(sx0, sx1)),
        min(height, max(sy0, sy1)),
    )


def _overlaps_any(box: Box, excluded: tuple[Box, ...]) -> bool:
    for other in excluded:
        inter_l, inter_t = max(box[0], other[0]), max(box[1], other[1])
        inter_r, inter_b = min(box[2], other[2]), min(box[3], other[3])
        if inter_r > inter_l and inter_b > inter_t:
            inter = (inter_r - inter_l) * (inter_b - inter_t)
            area = (box[2] - box[0]) * (box[3] - box[1])
            if area > 0 and inter / area >= 0.5:  # noqa: PLR2004
                return True
    return False


def _merge_boxes(boxes: list[Box], gap: float) -> list[tuple[Box, int]]:
    groups: list[tuple[Box, int]] = [(box, 1) for box in boxes]
    changed = True
    while changed:
        changed = False
        merged: list[tuple[Box, int]] = []
        for box, count in groups:
            for index, (existing, ex_count) in enumerate(merged):
                if (
                    box[0] - gap <= existing[2]
                    and existing[0] - gap <= box[2]
                    and box[1] - gap <= existing[3]
                    and existing[1] - gap <= box[3]
                ):
                    merged[index] = (
                        (
                            min(box[0], existing[0]),
                            min(box[1], existing[1]),
                            max(box[2], existing[2]),
                            max(box[3], existing[3]),
                        ),
                        count + ex_count,
                    )
                    changed = True
                    break
            else:
                merged.append((box, count))
        groups = merged
    return groups


def _images(page: pdfium.PdfPage, box: Box) -> tuple[int, float]:
    count, area = 0, 0.0
    for image in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE], max_depth=15):
        count += 1
        area += clipped_area(*image.get_bounds(), page=box)
    return count, area
