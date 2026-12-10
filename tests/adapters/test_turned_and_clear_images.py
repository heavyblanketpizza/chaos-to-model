import io
from pathlib import Path

import pytest
from docling.utils.image_utils import to_rgb
from PIL import Image

from chaos_to_model.adapters.figure_images import cut_figure
from chaos_to_model.adapters.images import has_turned_frame, image_pages, rgb_of, shown_frame
from chaos_to_model.adapters.page_image import page_image_of, png_of, render_page_image
from chaos_to_model.adapters.page_reader import read_layout_page
from chaos_to_model.adapters.sniff import MediaType, sniff, triage
from chaos_to_model.config import IngestConfig, ReaderConfig
from tests import corpus, figures
from tests.stub_pages import stub_pages

WIDTH, HEIGHT = 900, 400
WHOLE = (0.0, 0.0, WIDTH * 72 / 200, HEIGHT * 72 / 200)
WHITE = (255, 255, 255)
TURNED = ["A turned page."]


@pytest.fixture(params=["L", "I;16", "P", "CMYK"])
def turned(request: pytest.FixtureRequest, tmp_path: Path) -> tuple[Path, Path]:
    mode = str(request.param)
    raw = corpus.turned_tiff(
        tmp_path / "raw.tiff", mode, compression="raw", lines=TURNED, size=(WIDTH, HEIGHT)
    )
    packed = corpus.turned_tiff(
        tmp_path / "packed.tiff", mode, compression="tiff_lzw", lines=TURNED, size=(WIDTH, HEIGHT)
    )
    return raw, packed


@pytest.fixture
def clear(tmp_path: Path) -> Path:
    return corpus.clear_page(tmp_path / "clear.png", ["Dark ink on nothing."], size=(WIDTH, HEIGHT))


def no_blocks(width: int, height: int) -> list[dict[str, object]]:
    del width, height
    return []


def layout(base_url: str) -> ReaderConfig:
    return ReaderConfig(
        kind="layout", base_url=base_url, model="stub/paddle-layout", license="Apache-2.0", dpi=144
    )


def posted(path: Path, media: MediaType) -> Image.Image:
    with stub_pages(no_blocks) as server:
        read_layout_page(path, media, 1, layout(server.base_url))
    [png] = server.posted
    with Image.open(io.BytesIO(png)) as image:
        return image.convert("RGB")


def darkest(image: Image.Image) -> int:
    low, _ = image.convert("L").getextrema()
    assert isinstance(low, int)
    return low


def test_an_uncompressed_turned_tiff_is_shown_upright_as_its_compressed_twin_is(
    turned: tuple[Path, Path],
) -> None:
    raw, packed = turned
    shown, scale = shown_frame(raw, 1)
    twin, twin_scale = shown_frame(packed, 1)
    assert shown.size == (WIDTH, HEIGHT)
    assert (shown.tobytes(), scale) == (twin.tobytes(), twin_scale)
    assert [(page.width_pt, page.height_pt) for page in image_pages(raw)] == [WHOLE[2:]]
    verdict = triage(raw, sniff(raw), raw.stat().st_size, IngestConfig())
    assert (verdict.verdict, verdict.page_count) == ("accepted", 1)


def test_an_uncompressed_turned_tiff_reaches_the_layout_reader_upright(turned: tuple[Path, Path]) -> None:
    raw, packed = turned
    page = posted(raw, MediaType.TIFF)
    assert page.size == (WIDTH, HEIGHT)
    assert page.tobytes() == posted(packed, MediaType.TIFF).tobytes()


def test_a_figure_and_a_page_image_of_an_uncompressed_turned_tiff_are_upright(
    turned: tuple[Path, Path],
) -> None:
    raw, packed = turned
    crops = [cut_figure(path, MediaType.TIFF, 1, WHOLE, dpi=200, max_side=WIDTH) for path in (raw, packed)]
    assert (crops[0].width, crops[0].height) == (WIDTH, HEIGHT)
    assert crops[0].sha256 == crops[1].sha256
    rendered = render_page_image(raw, MediaType.TIFF, 1, dpi=200, max_side=WIDTH)
    assert png_of(page_image_of(rendered.model_dump(), max_side=WIDTH)) == png_of(
        page_image_of(
            render_page_image(packed, MediaType.TIFF, 1, dpi=200, max_side=WIDTH).model_dump(), max_side=WIDTH
        )
    )


def test_a_transparent_page_is_shown_on_white_with_its_ink(clear: Path) -> None:
    shown, _ = shown_frame(clear, 1)
    assert shown.getpixel((0, 0)) == WHITE
    assert darkest(shown) < 64


def test_a_transparent_page_reaches_the_layout_reader_on_white(clear: Path) -> None:
    page = posted(clear, MediaType.PNG)
    assert page.getpixel((0, 0)) == WHITE
    assert darkest(page) < 64


def test_a_figure_cut_from_a_transparent_page_is_on_white(clear: Path) -> None:
    crop = cut_figure(clear, MediaType.PNG, 1, WHOLE, dpi=200, max_side=WIDTH)
    with Image.open(io.BytesIO(crop.png)) as image:
        assert image.convert("RGB").getpixel((0, 0)) == WHITE
        assert darkest(image) < 64


def test_a_transparent_page_is_shown_as_docling_shows_it(clear: Path) -> None:
    with Image.open(clear) as image:
        assert rgb_of(image).tobytes() == to_rgb(image).tobytes()


@pytest.mark.parametrize("mode", ["RGBA", "LA", "PA"])
def test_partly_transparent_pixels_are_laid_on_white_as_docling_lays_them(mode: str) -> None:
    scene = figures.scene(64, 48).convert("RGBA")
    scene.putalpha(Image.linear_gradient("L").resize(scene.size))
    image = scene if mode == "RGBA" else scene.convert(mode)
    assert rgb_of(image).tobytes() == to_rgb(image).tobytes()


@pytest.mark.parametrize("mode", ["P", "L", "RGB"])
def test_a_transparent_colour_is_laid_on_white_as_docling_lays_it(mode: str) -> None:
    image = figures.scene(64, 48).convert(mode)
    image.info["transparency"] = image.getpixel((0, 0))
    shown = rgb_of(image)
    assert shown.getpixel((0, 0)) == WHITE
    assert shown.tobytes() == to_rgb(image).tobytes()


def test_only_a_tiff_with_a_turned_frame_counts_as_turned(tmp_path: Path, turned: tuple[Path, Path]) -> None:
    raw, packed = turned
    assert has_turned_frame(raw)
    assert has_turned_frame(packed)
    assert not has_turned_frame(corpus.multipage_tiff(tmp_path / "fax.tiff", frames=2))
    assert not has_turned_frame(corpus.png(tmp_path / "scan.png"))
