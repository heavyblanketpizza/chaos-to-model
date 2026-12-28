import base64
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from chaos_to_model.adapters.page_image import (
    PageImage,
    RenderedPage,
    page_image_of,
    png_of,
    render_page_image,
)
from chaos_to_model.adapters.pdfium import Box
from chaos_to_model.adapters.sniff import MediaType
from tests import corpus, figures
from tests.figures import BLUE, ILLUSTRATION, RED
from tests.pdfs import turned_pdf

A4_WIDTH, A4_HEIGHT = 595.2756, 841.8898


def shown(
    path: Path,
    media: MediaType,
    page: int = 1,
    *,
    dpi: float = 72.0,
    max_side: int = 4000,
) -> PageImage:
    rendered = render_page_image(path, media, page, dpi=dpi, max_side=max_side)
    return page_image_of(rendered.model_dump(mode="json"), max_side=max_side)


def shown_crop(path: Path, media: MediaType, crop: Box, *, max_side: int = 4000) -> PageImage:
    rendered = render_page_image(path, media, 1, dpi=72.0, max_side=max_side, crop=crop)
    return page_image_of(rendered.model_dump(mode="json"), max_side=max_side)


def image(page: PageImage) -> Image.Image:
    return Image.frombytes("RGB", (page.width, page.height), page.rgb)


def ink(picture: Image.Image, box: tuple[int, int, int, int]) -> int:
    return int((np.asarray(picture.convert("L").crop(box)) < 128).sum())


def about(actual: tuple[int, int], expected: tuple[float, float]) -> bool:
    return all(abs(side - want) <= 1 for side, want in zip(actual, expected, strict=True))


def near(actual: float | tuple[int, ...] | None, expected: tuple[int, int, int]) -> bool:
    assert isinstance(actual, tuple)
    return all(abs(a - b) <= 40 for a, b in zip(actual, expected, strict=True))


def test_a_pdf_page_renders_at_the_stated_dpi_with_its_size_in_points(tmp_path: Path) -> None:
    page = shown(corpus.born_digital_pdf(tmp_path / "a.pdf"), MediaType.PDF, dpi=144.0)
    assert about((page.width, page.height), (A4_WIDTH * 2, A4_HEIGHT * 2))
    assert page.page_width == pytest.approx(A4_WIDTH, abs=0.01)
    assert page.page_height == pytest.approx(A4_HEIGHT, abs=0.01)
    assert page.dpi == pytest.approx(144.0)
    assert len(page.rgb) == page.width * page.height * 3
    assert ink(image(page), (144, 0, page.width, page.height)) > 0


def test_a_render_larger_than_max_side_is_made_at_a_lower_dpi(tmp_path: Path) -> None:
    page = shown(corpus.born_digital_pdf(tmp_path / "a.pdf"), MediaType.PDF, dpi=300.0, max_side=500)
    assert page.height == 500
    assert page.dpi == pytest.approx(500 * 72 / A4_HEIGHT, rel=1e-3)


def test_a_turned_page_renders_as_it_is_shown_so_its_boxes_land_on_its_ink(tmp_path: Path) -> None:
    path = tmp_path / "turned.pdf"
    path.write_bytes(turned_pdf("A line that reads across the page as shown."))
    page = shown(path, MediaType.PDF)
    assert about((page.width, page.height), (A4_HEIGHT, A4_WIDTH))
    assert page.page_width == pytest.approx(A4_HEIGHT, abs=0.01)
    picture = image(page)
    assert ink(picture, (72, 88, 300, 101)) > 50
    assert ink(picture, (0, 0, page.width, 80)) == 0


def test_a_crop_is_rendered_to_fill_max_side(tmp_path: Path) -> None:
    page = shown_crop(figures.illustrated_pdf(tmp_path / "a.pdf"), MediaType.PDF, ILLUSTRATION, max_side=400)
    assert (page.width, page.height) == (400, 300)
    assert page.dpi == pytest.approx(72.0)
    picture = image(page)
    assert near(picture.getpixel((120, 150)), RED)
    assert near(picture.getpixel((280, 150)), BLUE)


def test_a_crop_of_a_turned_page_is_cut_from_the_page_as_shown(tmp_path: Path) -> None:
    pdf = figures.illustrated_pdf(tmp_path / "a.pdf", rotate=90)
    left, top, right, bottom = ILLUSTRATION
    turned = (figures.HEIGHT - bottom, left, figures.HEIGHT - top, right)
    page = shown_crop(pdf, MediaType.PDF, turned, max_side=400)
    assert about((page.width, page.height), (300, 400))
    assert page.height == 400
    picture = image(page)
    assert near(picture.getpixel((150, 120)), RED)
    assert near(picture.getpixel((150, 280)), BLUE)


def test_an_image_document_is_shown_as_it_is_at_its_own_resolution(tmp_path: Path) -> None:
    scan = corpus.png(tmp_path / "scan.png")
    page = shown(scan, MediaType.PNG, dpi=150.0)
    assert (page.width, page.height) == (1654, 2339)
    assert page.dpi == pytest.approx(200.0, rel=1e-4)
    assert page.page_width == pytest.approx(1654 * 72 / 200, rel=1e-4)
    smaller = shown(scan, MediaType.PNG, max_side=1000)
    assert smaller.height == 1000
    assert smaller.page_height == pytest.approx(page.page_height)


def test_an_image_is_turned_by_its_exif_orientation_as_docling_measures_it(tmp_path: Path) -> None:
    path = tmp_path / "photo.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (300, 200), "white").save(path, exif=exif, dpi=(72, 72))
    page = shown(path, MediaType.JPEG)
    assert (page.width, page.height) == (200, 300)
    assert (page.page_width, page.page_height) == (pytest.approx(200.0), pytest.approx(300.0))


def test_each_frame_of_a_tiff_is_a_page(tmp_path: Path) -> None:
    tiff = corpus.multipage_tiff(tmp_path / "fax.tiff", frames=2)
    assert shown(tiff, MediaType.TIFF, page=2).width == 1654
    with pytest.raises(IndexError):
        shown(tiff, MediaType.TIFF, page=3)
    pdf = corpus.born_digital_pdf(tmp_path / "a.pdf")
    with pytest.raises(IndexError):
        shown(pdf, MediaType.PDF, page=2)


def test_a_document_without_pages_has_no_image(tmp_path: Path) -> None:
    book = corpus.epub(tmp_path / "book.epub")
    with pytest.raises(ValueError, match="no pages"):
        shown(book, MediaType.EPUB)


def _reply(**changes: object) -> dict[str, object]:
    reply: dict[str, object] = {
        "width": 2,
        "height": 1,
        "rgb": base64.b64encode(bytes(6)).decode(),
        "page_width": 144.0,
        "page_height": 72.0,
        "dpi": 72.0,
    }
    return reply | changes


@pytest.mark.parametrize(
    "changes",
    [
        {"rgb": base64.b64encode(bytes(5)).decode()},
        {"width": 0},
        {"height": 5000},
        {"page_width": 0.0},
        {"dpi": -1.0},
        {"rgb": "not base64!"},
        {"extra": 1},
    ],
)
def test_the_parent_refuses_a_reply_that_is_not_the_pixels_it_says(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"."):
        page_image_of(_reply(**changes), max_side=4000)


def test_the_parent_keeps_a_reply_whose_sizes_add_up() -> None:
    page = page_image_of(_reply(), max_side=4000)
    assert page == PageImage(width=2, height=1, rgb=bytes(6), page_width=144.0, page_height=72.0, dpi=72.0)
    assert RenderedPage.model_validate(_reply()).width == 2


def test_png_of_encodes_the_pixels_as_they_are() -> None:
    rgb = bytes((255, 0, 0, 0, 0, 255))
    data = png_of(PageImage(width=2, height=1, rgb=rgb, page_width=2.0, page_height=1.0, dpi=72.0))
    with Image.open(io.BytesIO(data)) as decoded:
        assert decoded.format == "PNG"
        assert decoded.convert("RGB").tobytes() == rgb
