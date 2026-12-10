from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image

from chaos_to_model.adapters.sniff import ARCHIVE_LIMITS, MediaType, QuarantineReason, sniff, triage
from chaos_to_model.config import IngestConfig
from tests import corpus
from tests.corpus import holding

type Build = Callable[[Path], Path]

CASES: list[tuple[str, Build, MediaType, QuarantineReason | None]] = [
    ("plain.pdf", corpus.born_digital_pdf, MediaType.PDF, None),
    ("locked.pdf", corpus.encrypted_pdf, MediaType.PDF, QuarantineReason.ENCRYPTED),
    ("broken.pdf", holding(b"%PDF-1.7\n" + b"\x00garbage" * 50), MediaType.PDF, QuarantineReason.CORRUPT),
    ("book.epub", corpus.epub, MediaType.EPUB, None),
    ("drm.epub", lambda p: corpus.epub(p, rights=True), MediaType.EPUB, QuarantineReason.DRM),
    ("fonts.epub", lambda p: corpus.epub(p, encryption=corpus.FONT_OBFUSCATION), MediaType.EPUB, None),
    (
        "adept.epub",
        lambda p: corpus.epub(p, encryption="http://www.w3.org/2001/04/xmlenc#aes128-cbc"),
        MediaType.EPUB,
        QuarantineReason.DRM,
    ),
    ("notes.docx", corpus.docx, MediaType.DOCX, None),
    ("secret.docx", holding(corpus.OLE_MAGIC + bytes(504)), MediaType.UNKNOWN, QuarantineReason.ENCRYPTED),
    (
        "legacy.doc",
        holding(corpus.OLE_MAGIC + bytes(504)),
        MediaType.UNKNOWN,
        QuarantineReason.UNSUPPORTED_FORMAT,
    ),
    ("bad.zip", holding(b"PK\x03\x04" + b"\x00" * 64), MediaType.UNKNOWN, QuarantineReason.CORRUPT),
    ("empty.pdf", holding(b""), MediaType.UNKNOWN, QuarantineReason.EMPTY),
    ("page.html", holding("﻿  <!DOCTYPE html><html><body><p>Hi</p></body></html>"), MediaType.HTML, None),
    (
        "paper.tex",
        holding("\\documentclass{article}\\begin{document}Hi\\end{document}"),
        MediaType.LATEX,
        None,
    ),
    ("readme.md", holding("# Title\n\nBody text.\n"), MediaType.MARKDOWN, None),
    ("gutenberg.txt", holding("THE ADVENTURES OF A BOOK\n\nChapter I.\n"), MediaType.TEXT, None),
    (
        "latin1.txt",
        holding("caf\xe9".encode("latin-1")),
        MediaType.UNKNOWN,
        QuarantineReason.UNSUPPORTED_FORMAT,
    ),
    ("scan.png", corpus.png, MediaType.PNG, None),
    (
        "cut.png",
        lambda p: corpus.write(p, corpus.png(p).read_bytes()[:120]),
        MediaType.PNG,
        QuarantineReason.CORRUPT,
    ),
    ("noise.bin", holding(bytes(range(256)) * 4), MediaType.UNKNOWN, QuarantineReason.UNSUPPORTED_FORMAT),
]


@pytest.mark.parametrize(("name", "build", "media", "reason"), CASES, ids=[case[0] for case in CASES])
def test_sniff_and_triage(
    tmp_path: Path, name: str, build: Build, media: MediaType, reason: QuarantineReason | None
) -> None:
    path = build(tmp_path / name)
    assert sniff(path) is media
    verdict = triage(path, sniff(path), path.stat().st_size, IngestConfig())
    assert verdict.reason is reason
    assert verdict.verdict == ("accepted" if reason is None else "quarantined")


def test_too_large(tmp_path: Path) -> None:
    path = corpus.born_digital_pdf(tmp_path / "big.pdf")
    verdict = triage(path, MediaType.PDF, path.stat().st_size, IngestConfig(max_file_bytes=10))
    assert verdict.reason is QuarantineReason.TOO_LARGE
    assert verdict.detail is not None
    assert "10" in verdict.detail


def test_pdf_facts_recorded(tmp_path: Path) -> None:
    path = corpus.born_digital_pdf(tmp_path / "two.pdf", pages=[["one"], ["two"]])
    verdict = triage(path, MediaType.PDF, path.stat().st_size, IngestConfig())
    assert (verdict.page_count, verdict.pdf_permissions) == (2, 0xFFFFFFFF)


def test_image_page_count(tmp_path: Path) -> None:
    path = corpus.png(tmp_path / "scan.png")
    assert triage(path, MediaType.PNG, path.stat().st_size, IngestConfig()).page_count == 1


def test_paginated_media() -> None:
    assert {media for media in MediaType if media.paginated} == {
        MediaType.PDF,
        MediaType.PNG,
        MediaType.JPEG,
        MediaType.TIFF,
        MediaType.WEBP,
    }


def test_utf8_character_straddling_the_read_boundary(tmp_path: Path) -> None:
    assert sniff(corpus.write(tmp_path / "long.txt", "a" * 8191 + "é" + "tail")) is MediaType.TEXT


def test_decompression_bomb_is_quarantined(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = corpus.png(tmp_path / "scan.png")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    assert triage(path, MediaType.PNG, path.stat().st_size, IngestConfig()).reason is QuarantineReason.CORRUPT


def test_a_deck_with_a_member_over_the_parsers_limit_is_quarantined_before_it_is_read(tmp_path: Path) -> None:
    limit = ARCHIVE_LIMITS[MediaType.PPTX].max_file_bytes
    deck = corpus.office_archive(
        tmp_path / "talk.pptx", "ppt/presentation.xml", {"ppt/media/film.mp4": limit + 1}
    )
    verdict = triage(deck, sniff(deck), deck.stat().st_size, IngestConfig())
    assert (sniff(deck), verdict.reason) == (MediaType.PPTX, QuarantineReason.TOO_LARGE)
    assert verdict.detail is not None
    assert "ppt/media/film.mp4" in verdict.detail


def test_a_document_with_more_members_than_the_parser_reads_is_quarantined(tmp_path: Path) -> None:
    count = ARCHIVE_LIMITS[MediaType.DOCX].max_member_count
    members = {f"word/media/image{index}.png": 0 for index in range(count)}
    document = corpus.office_archive(tmp_path / "many.docx", "word/document.xml", members)
    verdict = triage(document, sniff(document), document.stat().st_size, IngestConfig())
    assert (sniff(document), verdict.reason) == (MediaType.DOCX, QuarantineReason.TOO_LARGE)
    assert verdict.detail is not None
    assert "max_member_count" in verdict.detail


def test_a_workbook_within_the_parsers_limits_is_accepted(tmp_path: Path) -> None:
    book = corpus.office_archive(tmp_path / "small.xlsx", "xl/workbook.xml", {"xl/media/chart.png": 1 << 20})
    verdict = triage(book, sniff(book), book.stat().st_size, IngestConfig())
    assert (sniff(book), verdict.verdict) == (MediaType.XLSX, "accepted")
