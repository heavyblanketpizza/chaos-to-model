from pathlib import Path

import pytest

from chaos_to_model.adapters.docling_ocr import (
    _Reader,  # pyright: ignore[reportPrivateUsage]
    register_engines,
)
from tests import corpus

pytestmark = pytest.mark.docling


def test_registration_is_idempotent() -> None:
    register_engines()
    register_engines()


@pytest.mark.darwin
def test_the_reader_reads_a_regions_image_or_its_file(tmp_path: Path) -> None:
    image = corpus.scan_image(["Hello Vision"], size=(800, 300))
    path = tmp_path / "region.png"
    image.save(path)
    given = _Reader(image, "accurate", "vision", None).recognize()
    saved = _Reader(str(path), "accurate", "vision", None).recognize()
    assert [text for text, _, _ in given] == ["Hello Vision"]
    assert given == saved
