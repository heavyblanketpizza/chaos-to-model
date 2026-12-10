import io
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from docling.utils.image_utils import to_rgb
from PIL import Image

from chaos_to_model.adapters.epub_images import epub_crop
from chaos_to_model.adapters.figure_images import cut_figure
from chaos_to_model.adapters.images import eight_bit, image_pages, rgb_of, shown_frame
from chaos_to_model.adapters.page_image import page_image_of, png_of, render_page_image
from chaos_to_model.adapters.page_reader import read_layout_page
from chaos_to_model.adapters.sniff import MediaType, sniff, triage
from chaos_to_model.config import IngestConfig, ReaderConfig
from tests import corpus, figures
from tests.stub_pages import stub_pages

WIDTH, HEIGHT = 800, 300
WHOLE = (0.0, 0.0, WIDTH * 72 / 200, HEIGHT * 72 / 200)
INK, PAPER = corpus.DEEP_INK // 256, corpus.DEEP_PAPER // 256
DEEP = {
    "a 16-bit PNG": ("scan.png", "I;16"),
    "a 16-bit TIFF": ("scan.tiff", "I;16"),
    "a 32-bit TIFF": ("scan.tiff", "I"),
}
LEVELS = (0, 100, 255, 256, 1000, 5000, 20000, 50000, 65535)
SCALED = (0, 0, 0, 1, 3, 19, 78, 195, 255)
WITHIN_EIGHT_BITS = (0, 1, 100, 254, 255)
FRACTIONS = (0.0, 0.5, 1.0, 100.9, 255.0, 65535.0)


@pytest.fixture
def scan(tmp_path: Path) -> Path:
    return corpus.integer_tiff(tmp_path / "scan.tiff", ["Thirty-two bits a pixel."], size=(WIDTH, HEIGHT))


@pytest.fixture(params=list(DEEP.values()), ids=list(DEEP))
def deep(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    name, mode = request.param
    return corpus.deep_scan(tmp_path / name, mode, ["Ink at three thousand."], size=(WIDTH, HEIGHT))


def no_blocks(width: int, height: int) -> list[dict[str, Any]]:
    del width, height
    return []


def layout(base_url: str) -> ReaderConfig:
    return ReaderConfig(
        kind="layout", base_url=base_url, model="stub/paddle-layout", license="Apache-2.0", dpi=144
    )


def decoded(png: bytes) -> tuple[str | None, str, tuple[int, int]]:
    with Image.open(io.BytesIO(png)) as image:
        return image.format, image.mode, image.size


def greys(png: bytes) -> tuple[object, object]:
    with Image.open(io.BytesIO(png)) as image:
        grey = image.convert("L")
        return grey.getextrema(), grey.getpixel((0, 0))


def strip(mode: str, levels: Sequence[float] = LEVELS) -> Image.Image:
    image = Image.new("F" if mode == "F" else "I", (len(levels), 1))
    image.putdata(levels)
    return image.convert(mode)


def shown(image: Image.Image) -> tuple[int, ...]:
    red, green, blue = rgb_of(image).split()
    assert red.tobytes() == green.tobytes() == blue.tobytes()
    return tuple(red.tobytes())


def test_a_32_bit_integer_tiff_opens_in_a_mode_pillow_does_not_write_as_png(scan: Path) -> None:
    with Image.open(scan) as image:
        assert image.mode == "I"
        with pytest.raises(OSError, match="cannot write mode I as PNG"):
            image.save(io.BytesIO(), format="PNG")


def test_a_32_bit_integer_tiff_is_accepted_as_one_page_and_shown_in_rgb_with_its_ink(scan: Path) -> None:
    verdict = triage(scan, sniff(scan), scan.stat().st_size, IngestConfig())
    assert (sniff(scan), verdict.verdict, verdict.page_count) == (MediaType.TIFF, "accepted", 1)
    [page] = image_pages(scan)
    assert (page.width_pt, page.height_pt) == pytest.approx(WHOLE[2:], abs=0.5)
    image, _ = shown_frame(scan, 1)
    assert (image.mode, image.size) == ("RGB", (WIDTH, HEIGHT))
    assert image.getextrema() == ((0, 255), (0, 255), (0, 255))


def test_a_32_bit_integer_tiff_page_is_rendered_and_encoded_as_png(scan: Path) -> None:
    rendered = render_page_image(scan, MediaType.TIFF, 1, dpi=200, max_side=2000)
    png = png_of(page_image_of(rendered.model_dump(), max_side=2000))
    assert decoded(png) == ("PNG", "RGB", (WIDTH, HEIGHT))


def test_a_figure_cut_from_a_32_bit_integer_tiff_is_a_png(scan: Path) -> None:
    crop = cut_figure(scan, MediaType.TIFF, 1, WHOLE, dpi=200, max_side=400)
    assert decoded(crop.png) == ("PNG", "RGB", (400, 150))


def test_an_epub_illustration_of_32_bit_integers_is_a_png(tmp_path: Path, scan: Path) -> None:
    book = figures.epub(tmp_path / "b.epub", ['<img src="a.tiff"/>'], {"text/a.tiff": scan.read_bytes()})
    crop = epub_crop(book, "OEBPS/text/a.tiff", max_side=400)
    assert decoded(crop.png) == ("PNG", "RGB", (400, 150))


def test_a_32_bit_integer_tiff_page_reaches_the_layout_reader_as_a_png(scan: Path) -> None:
    with stub_pages(no_blocks) as server:
        conversion = read_layout_page(scan, MediaType.TIFF, 1, layout(server.base_url))
    assert conversion.status == "success"
    assert server.sizes == [(WIDTH, HEIGHT)]


def test_pillows_own_conversion_turns_a_deep_grey_scan_into_a_white_page(deep: Path) -> None:
    verdict = triage(deep, sniff(deep), deep.stat().st_size, IngestConfig())
    assert (verdict.verdict, verdict.page_count) == ("accepted", 1)
    with Image.open(deep) as image:
        assert image.getextrema() == (corpus.DEEP_INK, corpus.DEEP_PAPER)
        assert image.convert("RGB").getextrema() == ((255, 255), (255, 255), (255, 255))


def test_a_deep_grey_scan_is_shown_with_dark_ink_on_a_light_page(deep: Path) -> None:
    image, _ = shown_frame(deep, 1)
    assert (image.mode, image.size) == ("RGB", (WIDTH, HEIGHT))
    assert image.getextrema() == ((INK, PAPER), (INK, PAPER), (INK, PAPER))
    assert image.getpixel((0, 0)) == (PAPER, PAPER, PAPER)


def test_a_deep_grey_page_is_rendered_with_dark_ink_on_a_light_page(deep: Path) -> None:
    rendered = render_page_image(deep, sniff(deep), 1, dpi=200, max_side=2000)
    png = png_of(page_image_of(rendered.model_dump(), max_side=2000))
    assert decoded(png) == ("PNG", "RGB", (WIDTH, HEIGHT))
    assert greys(png) == ((INK, PAPER), PAPER)


def test_a_figure_cut_from_a_deep_grey_scan_keeps_dark_ink_on_a_light_page(deep: Path) -> None:
    crop = cut_figure(deep, sniff(deep), 1, WHOLE, dpi=200, max_side=WIDTH)
    assert decoded(crop.png) == ("PNG", "RGB", (WIDTH, HEIGHT))
    assert greys(crop.png) == ((INK, PAPER), PAPER)


def test_a_deep_grey_page_reaches_the_layout_reader_with_dark_ink_on_a_light_page(deep: Path) -> None:
    with stub_pages(no_blocks) as server:
        conversion = read_layout_page(deep, sniff(deep), 1, layout(server.base_url))
    assert conversion.status == "success"
    [page] = server.posted
    assert decoded(page) == ("PNG", "RGB", (WIDTH, HEIGHT))
    assert greys(page) == ((INK, PAPER), PAPER)


def test_a_deep_grey_epub_illustration_keeps_dark_ink_on_a_light_page(tmp_path: Path, deep: Path) -> None:
    book = figures.epub(
        tmp_path / "b.epub", [f'<img src="{deep.name}"/>'], {f"text/{deep.name}": deep.read_bytes()}
    )
    crop = epub_crop(book, f"OEBPS/text/{deep.name}", max_side=WIDTH)
    assert greys(crop.png) == ((INK, PAPER), PAPER)


def test_the_transparent_level_of_a_16_bit_illustration_is_shown_on_white(tmp_path: Path) -> None:
    scan = corpus.deep_scan(tmp_path / "scan.png", "I;16", size=(WIDTH, HEIGHT))
    with Image.open(scan) as image:
        image.save(tmp_path / "a.png", transparency=corpus.DEEP_PAPER)
    book = figures.epub(
        tmp_path / "b.epub", ['<img src="a.png"/>'], {"text/a.png": (tmp_path / "a.png").read_bytes()}
    )
    crop = epub_crop(book, "OEBPS/text/a.png", max_side=WIDTH)
    assert greys(crop.png) == ((INK, 255), 255)


def test_a_figure_cut_from_a_16_bit_page_shows_its_transparent_level_on_white(tmp_path: Path) -> None:
    scan = corpus.deep_scan(tmp_path / "scan.png", "I;16", size=(WIDTH, HEIGHT))
    with Image.open(scan) as image:
        image.save(tmp_path / "a.png", transparency=corpus.DEEP_PAPER, dpi=(200, 200))
    crop = cut_figure(tmp_path / "a.png", MediaType.PNG, 1, WHOLE, dpi=200, max_side=WIDTH)
    assert greys(crop.png) == ((INK, 255), 255)


@pytest.mark.parametrize("mode", ["I;16", "I;16L", "I;16B", "I;16N", "I"])
def test_integer_grey_is_scaled_from_sixteen_bits_to_eight(mode: str) -> None:
    assert shown(strip(mode)) == SCALED


def test_32_bit_levels_already_within_eight_bits_are_kept() -> None:
    assert shown(strip("I", WITHIN_EIGHT_BITS)) == WITHIN_EIGHT_BITS


def test_32_bit_levels_outside_sixteen_bits_end_at_black_and_at_white() -> None:
    assert shown(strip("I", (-70000, -1, 0, 65535, 65536, 2**31 - 1))) == (0, 0, 0, 255, 255, 255)


def test_float_grey_is_read_on_the_8_bit_scale_as_pillow_reads_it() -> None:
    assert shown(strip("F", FRACTIONS)) == (0, 0, 1, 100, 255, 255)


@pytest.mark.parametrize(
    ("mode", "levels"),
    [
        ("I;16", LEVELS),
        ("I;16B", LEVELS),
        ("I", LEVELS),
        ("I", WITHIN_EIGHT_BITS),
        ("F", FRACTIONS),
        ("L", WITHIN_EIGHT_BITS),
    ],
)
def test_grey_of_every_depth_is_converted_as_docling_converts_it(mode: str, levels: Sequence[float]) -> None:
    assert rgb_of(strip(mode, levels)).tobytes() == to_rgb(strip(mode, levels)).tobytes()


@pytest.mark.parametrize("mode", ["1", "L", "LA", "P", "RGB", "RGBA", "CMYK", "YCbCr"])
def test_an_opaque_8_bit_image_is_converted_exactly_as_pillow_converts_it(mode: str) -> None:
    image = figures.scene(64, 48).convert(mode)
    assert eight_bit(image) is image
    assert rgb_of(image).tobytes() == image.convert("RGB").tobytes()
