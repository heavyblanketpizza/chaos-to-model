import hashlib
import io
from pathlib import Path

from PIL import Image

from chaos_to_model.adapters.figure_images import Crop, cut_figure, page_figure
from chaos_to_model.adapters.sniff import MediaType
from tests import figures
from tests.figures import BLUE, HEIGHT, ILLUSTRATION, RED, STORY, WIDTH


def colour(crop: Crop, x: float, y: float) -> tuple[int, ...]:
    with Image.open(io.BytesIO(crop.png)) as image:
        rgb = image.convert("RGB")
        pixel = rgb.getpixel((int(x * (rgb.width - 1)), int(y * (rgb.height - 1))))
    assert isinstance(pixel, tuple)
    return pixel


def near(actual: tuple[int, ...], expected: tuple[int, int, int]) -> bool:
    return all(abs(a - b) <= 40 for a, b in zip(actual, expected, strict=True))


def test_cut_figure_cuts_the_box_and_scales_it_to_fit(tmp_path: Path) -> None:
    pdf = figures.illustrated_pdf(tmp_path / "a.pdf")
    crop = cut_figure(pdf, MediaType.PDF, 1, ILLUSTRATION, dpi=200, max_side=512)
    assert max(crop.width, crop.height) == 512
    assert abs(crop.width / crop.height - 4 / 3) < 0.01
    assert near(colour(crop, 0.3, 0.5), RED)
    assert near(colour(crop, 0.7, 0.5), BLUE)
    assert crop.sha256 == hashlib.sha256(crop.png).hexdigest()
    assert crop == cut_figure(pdf, MediaType.PDF, 1, ILLUSTRATION, dpi=200, max_side=512), "the same PNG"


def test_a_turned_page_is_cut_as_it_is_shown(tmp_path: Path) -> None:
    pdf = figures.illustrated_pdf(tmp_path / "a.pdf", rotate=90)
    left, top, right, bottom = ILLUSTRATION
    shown = (HEIGHT - bottom, left, HEIGHT - top, right)
    crop = cut_figure(pdf, MediaType.PDF, 1, shown, dpi=200, max_side=512)
    assert abs(crop.height / crop.width - 4 / 3) < 0.01
    assert near(colour(crop, 0.5, 0.3), RED)
    assert near(colour(crop, 0.5, 0.7), BLUE)


def test_cut_figure_cuts_an_image_document_at_its_own_resolution(tmp_path: Path) -> None:
    scan = Image.new("RGB", (2480, 3508), "white")
    scan.paste(figures.illustration(800, 600), (300, 600))
    path = tmp_path / "scan.png"
    scan.save(path, dpi=(300, 300))
    box = (300 * 72 / 300, 600 * 72 / 300, 1100 * 72 / 300, 1200 * 72 / 300)
    crop = cut_figure(path, MediaType.PNG, 1, box, dpi=200, max_side=2000)
    assert (crop.width, crop.height) == (800, 600)
    assert near(colour(crop, 0.3, 0.5), RED)
    assert near(colour(crop, 0.7, 0.5), BLUE)


def test_a_box_with_no_area_or_off_the_page_cuts_a_pixel(tmp_path: Path) -> None:
    pdf = figures.illustrated_pdf(tmp_path / "a.pdf")
    flat = cut_figure(pdf, MediaType.PDF, 1, (100, 150, 100, 150), dpi=200, max_side=512)
    beyond = cut_figure(pdf, MediaType.PDF, 1, (900, 1200, 950, 1300), dpi=200, max_side=512)
    assert (flat.width, flat.height) == (beyond.width, beyond.height) == (1, 1)


def test_page_figure_finds_a_full_bleed_illustration(tmp_path: Path) -> None:
    pdf = tmp_path / "bleed.pdf"
    story = figures.full_bleed_pdf(pdf)
    found = page_figure(pdf, MediaType.PDF, 1, [story], dpi=100, max_side=512, ink=0.5)
    assert found is not None
    crop, (left, top, right, bottom) = found
    assert (right - left) * (bottom - top) >= 0.5 * WIDTH * HEIGHT
    assert max(crop.width, crop.height) == 512


def test_page_figure_finds_nothing_on_a_scanned_page_of_text(tmp_path: Path) -> None:
    path = tmp_path / "scan.png"
    lines = figures.text_scan_png(path)
    assert page_figure(path, MediaType.PNG, 1, lines, dpi=200, max_side=512, ink=0.5) is None


def test_page_figure_leaves_out_the_ink_inside_the_elements_boxes(tmp_path: Path) -> None:
    pdf = figures.illustrated_pdf(tmp_path / "a.pdf")
    assert page_figure(pdf, MediaType.PDF, 1, [ILLUSTRATION, STORY], dpi=100, max_side=512, ink=0.5) is None
    found = page_figure(pdf, MediaType.PDF, 1, [STORY], dpi=100, max_side=512, ink=0.5)
    assert found is not None
    left, top, right, bottom = found[1]
    assert (left, top) <= (ILLUSTRATION[0], ILLUSTRATION[1])
    assert (right, bottom) >= (ILLUSTRATION[2], ILLUSTRATION[3])


def test_page_figure_finds_nothing_on_a_blank_page(tmp_path: Path) -> None:
    path = tmp_path / "blank.png"
    Image.new("RGB", (1654, 2339), "white").save(path, dpi=(200, 200))
    assert page_figure(path, MediaType.PNG, 1, [], dpi=200, max_side=512, ink=0.5) is None
