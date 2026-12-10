import io
from pathlib import Path

import pytest
from PIL import Image

from chaos_to_model.adapters.epub_images import EpubImage, epub_crop, epub_images
from chaos_to_model.core.errors import InvalidOutputError
from tests import figures

ART = figures.png(figures.illustration(80, 60))


def test_epub_images_lists_the_spines_images_in_order_with_their_text(tmp_path: Path) -> None:
    book = figures.epub(
        tmp_path / "b.epub",
        [
            '<p>Once upon a time.</p><img src="../images/a.png" alt="A bear"/>',
            (
                '<figure><img src="../images/b%20c.png" alt=""/>'
                "<figcaption>Figure 2.\n  <em>The</em> river.</figcaption></figure>"
                '<img src="../images/a.png" aria-hidden="true" alt="a flourish"/>'
                '<div hidden=""><img src="../images/a.png" alt="hidden"/></div>'
                '<p style="display: none"><img src="../images/a.png" alt="unseen"/></p>'
                '<p>The end.<img src="../images/a.png" alt="again"></img></p>'
            ),
        ],
        {"images/a.png": ART, "images/b c.png": ART},
    )
    assert epub_images(book) == [
        EpubImage(member="OEBPS/images/a.png", alt="A bear", caption=""),
        EpubImage(member="OEBPS/images/b c.png", alt="", caption="Figure 2. The river."),
        EpubImage(member="OEBPS/images/a.png", alt="again", caption=""),
    ]


def test_images_docling_makes_no_picture_of_are_left_out(tmp_path: Path) -> None:
    book = figures.epub(
        tmp_path / "b.epub",
        [
            (
                '<img src="a.png" style="OPACITY: 0"/><img src="a.png" style="visibility: collapse"/>'
                '<img src="a.png" style="opacity: 0.5" alt="half seen"/>'
                '<dl><dt><img src="a.png" alt="in a term"/>Bear</dt><img src="a.png" alt="loose"/>'
                '<dd><img src="a.png" alt="in a description"/></dd>'
                '<dt>Cub<dd><img src="a.png" alt="after an open term"/></dl>'
            )
        ],
        {"text/a.png": ART},
    )
    shown = ["half seen", "in a description", "after an open term"]
    assert [image.alt for image in epub_images(book)] == shown


def test_a_spine_document_docling_cannot_read_is_skipped(tmp_path: Path) -> None:
    book = figures.epub(
        tmp_path / "b.epub",
        ['<img src="a.png" alt="read"/>', '<p>Caf\xe9</p><img src="a.png" alt="latin-1"/>'],
        {"text/a.png": ART},
    )
    page = "OEBPS/text/page1.xhtml"
    latin = figures.rewritten(book, tmp_path / "l.epub", page, lambda data: data.decode().encode("latin-1"))
    missing = figures.rewritten(book, tmp_path / "m.epub", page, lambda _: None)
    assert [image.alt for image in epub_images(latin)] == ["read"]
    assert [image.alt for image in epub_images(missing)] == ["read"]


def test_a_utf_16_spine_document_is_read(tmp_path: Path) -> None:
    book = figures.epub(tmp_path / "b.epub", ['<img src="a.png" alt="wide"/>'], {"text/a.png": ART})
    wide = figures.rewritten(
        book, tmp_path / "wide.epub", "OEBPS/text/page0.xhtml", lambda data: data.decode().encode("utf-16")
    )
    assert [image.alt for image in epub_images(wide)] == ["wide"]


def test_epub_crop_reads_a_member_as_it_is(tmp_path: Path) -> None:
    book = figures.epub(tmp_path / "b.epub", ['<img src="i.png"/>'], {"text/i.png": ART})
    [image] = epub_images(book)
    crop = epub_crop(book, image.member, max_side=1536)
    assert (image.member, crop.width, crop.height) == ("OEBPS/text/i.png", 80, 60)


def test_a_transparent_illustration_is_shown_on_white(tmp_path: Path) -> None:
    art = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    art.paste((220, 30, 30, 255), (10, 10, 30, 30))
    book = figures.epub(tmp_path / "b.epub", ['<img src="a.png"/>'], {"text/a.png": figures.png(art)})
    crop = epub_crop(book, "OEBPS/text/a.png", max_side=512)
    with Image.open(io.BytesIO(crop.png)) as image:
        assert image.convert("RGB").getpixel((0, 0)) == (255, 255, 255)
        assert image.convert("RGB").getpixel((20, 20)) == (220, 30, 30)


def test_epub_crop_reads_a_jpeg_2000_picture_as_docling_does(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    figures.illustration(80, 60).save(buffer, format="JPEG2000")
    book = figures.epub(tmp_path / "b.epub", ['<img src="a.jp2"/>'], {"text/a.jp2": buffer.getvalue()})
    crop = epub_crop(book, "OEBPS/text/a.jp2", max_side=512)
    assert (crop.width, crop.height) == (80, 60)


def test_epub_crop_refuses_a_postscript_member_without_running_ghostscript(tmp_path: Path) -> None:
    postscript = b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\nshowpage\n"
    book = figures.epub(tmp_path / "b.epub", ['<img src="x.eps"/>'], {"text/x.eps": postscript})
    with pytest.raises(InvalidOutputError, match=r"OEBPS/text/x\.eps"):
        epub_crop(book, "OEBPS/text/x.eps", max_side=512)


def test_epub_crop_refuses_a_missing_or_unreadable_member(tmp_path: Path) -> None:
    book = figures.epub(tmp_path / "b.epub", ["<p>x</p>"], {"images/x.svg": b"<svg/>"})
    with pytest.raises(InvalidOutputError, match=r"OEBPS/images/nope\.png"):
        epub_crop(book, "OEBPS/images/nope.png", max_side=512)
    with pytest.raises(InvalidOutputError, match=r"OEBPS/images/x\.svg"):
        epub_crop(book, "OEBPS/images/x.svg", max_side=512)
