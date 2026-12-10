from pathlib import Path

import pytest

from chaos_to_model.adapters.images import image_pages, valid_dpi
from tests import corpus


def test_an_image_is_one_page_measured_in_points_at_its_dpi(tmp_path: Path) -> None:
    [page] = image_pages(corpus.png(tmp_path / "scan.png"))
    assert page.page_no == 1
    assert page.features.image_area_ratio == 1.0
    assert page.features.char_count == 0
    assert page.width_pt == pytest.approx(1654 * 72 / 200, abs=0.5)
    assert page.height_pt == pytest.approx(2339 * 72 / 200, abs=0.5)


def test_missing_dpi_defaults_to_72(tmp_path: Path) -> None:
    path = tmp_path / "plain.png"
    corpus.scan_image(size=(300, 400)).save(path, format="PNG")
    [page] = image_pages(path)
    assert (page.width_pt, page.height_pt) == (300.0, 400.0)


def test_multiframe_tiff_pages(tmp_path: Path) -> None:
    path = corpus.multipage_tiff(tmp_path / "fax.tiff", frames=3)
    assert [page.page_no for page in image_pages(path)] == [1, 2, 3]


@pytest.mark.parametrize(
    ("stated", "expected"),
    [
        (None, (72.0, 72.0)),
        ((0, 0), (72.0, 72.0)),
        ((1, 1), (72.0, 72.0)),
        ((-10, 200), (72.0, 72.0)),
        ((float("nan"), 200), (72.0, 72.0)),
        ((200, 300), (200.0, 300.0)),
    ],
)
def test_valid_dpi_guards_degenerate_values(stated: object, expected: tuple[float, float]) -> None:
    assert valid_dpi(stated) == expected
