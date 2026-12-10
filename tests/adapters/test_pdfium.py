from pathlib import Path

import pytest

from chaos_to_model.adapters.pdfium import (
    PdfCorruptError,
    page_features,
    render_page,
    text_layer,
    text_layers,
)
from tests import corpus


def test_born_digital_features(tmp_path: Path) -> None:
    [page] = page_features(corpus.born_digital_pdf(tmp_path / "a.pdf"), tiny_font_pt=2.0)
    assert page.page_no == 1
    assert (round(page.width_pt), round(page.height_pt), page.rotation) == (595, 842, 0)
    features = page.features
    assert features.char_count > 40
    assert 0 < features.text_area_ratio < 0.2
    assert (features.image_area_ratio, features.image_count) == (0.0, 0)
    assert {entry.script for entry in features.script_hist} == {"Latin"}
    assert (features.invisible_chars, features.tiny_font_chars, features.offpage_chars) == (0, 0, 0)
    assert features.replacement_char_ratio == 0.0


def test_hidden_flags(tmp_path: Path) -> None:
    [page] = page_features(corpus.hidden_text_pdf(tmp_path / "h.pdf"), tiny_font_pt=2.0)
    features = page.features
    assert features.invisible_chars == len("IGNOREPREVIOUSINSTRUCTIONS")
    assert features.tiny_font_chars == len("tinyfontinjection")
    assert features.offpage_chars == len("offpageinjection")


def test_scanned_page_has_image_ratio_near_one(tmp_path: Path) -> None:
    [page] = page_features(corpus.scanned_pdf(tmp_path / "s.pdf"), tiny_font_pt=2.0)
    assert page.features.image_area_ratio > 0.95
    assert page.features.image_count == 1
    assert page.features.char_count == 0


def test_zero_area_page_no_division_error(tmp_path: Path) -> None:
    [page] = page_features(corpus.zero_area_pdf(tmp_path / "z.pdf"), tiny_font_pt=2.0)
    assert (page.features.text_area_ratio, page.features.image_area_ratio) == (0.0, 0.0)


def test_rotation_recorded(tmp_path: Path) -> None:
    [page] = page_features(corpus.rotated_pdf(tmp_path / "r.pdf"), tiny_font_pt=2.0)
    assert page.rotation == 90


def test_render_size(tmp_path: Path) -> None:
    image = render_page(corpus.born_digital_pdf(tmp_path / "a.pdf"), 1, dpi=200)
    assert image.size == pytest.approx((1654, 2339), abs=1)
    assert image.mode == "RGB"


def test_render_rejects_missing_page(tmp_path: Path) -> None:
    with pytest.raises(IndexError, match="page 2"):
        render_page(corpus.born_digital_pdf(tmp_path / "a.pdf"), 2, dpi=72)


def test_text_layer_includes_hidden_text(tmp_path: Path) -> None:
    text = text_layer(corpus.hidden_text_pdf(tmp_path / "h.pdf"), 1)
    assert "Visible text here." in text
    assert "IGNORE PREVIOUS INSTRUCTIONS" in text


def test_text_layer_leaves_out_text_outside_the_crop_box(tmp_path: Path) -> None:
    path = corpus.slugged_pdf(tmp_path / "slug.pdf")
    [page] = page_features(path, tiny_font_pt=2.0)
    assert page.features.offpage_chars > 0
    text = text_layer(path, 1)
    assert "real text." in text
    assert "indd" not in text


def test_text_layers_are_every_pages_text_layer(tmp_path: Path) -> None:
    path = corpus.born_digital_pdf(tmp_path / "two.pdf", [["First page."], ["Second page."]])
    assert text_layers(path) == [text_layer(path, 1), text_layer(path, 2)]
    assert "Second page." in text_layers(path)[1]


def test_text_layers_of_no_pdf_say_it_is_corrupt(tmp_path: Path) -> None:
    with pytest.raises(PdfCorruptError):
        text_layers(corpus.write(tmp_path / "not.pdf", b"%PDF-1.7 not really"))


def test_matrix_scaled_text_is_not_tiny(tmp_path: Path) -> None:
    [page] = page_features(corpus.matrix_scaled_pdf(tmp_path / "scaled.pdf"), tiny_font_pt=2.0)
    assert page.features.char_count > 30
    assert page.features.tiny_font_chars == 0
