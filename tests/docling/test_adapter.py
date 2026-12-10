import json
import re
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest

from chaos_to_model.adapters.docling import Conversion, DoclingAdapter, read_document
from chaos_to_model.adapters.docling_json import page_sizes
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.config import ReaderConfig
from chaos_to_model.core.curation import SectionKind
from chaos_to_model.core.errors import ModelUnavailableError
from chaos_to_model.stages.compose import build_blocks, build_sections
from chaos_to_model.stages.flatten import flatten
from chaos_to_model.store.rows import ElementRow
from tests import corpus, factories
from tests.factories import PRODUCER
from tests.stub_vlm import stub_vlm

pytestmark = pytest.mark.docling


def texts(document_json: str) -> str:
    return "\n".join(element.text for element in read_document(document_json).elements)


def flattened(document_json: str) -> list[ElementRow]:
    return flatten(
        document_json, parse=factories.parse_row(), producer=PRODUCER, step=factories.step("flatten")
    )


def test_convert_standard_mixed_pdf(adapter: DoclingAdapter, tmp_path: Path) -> None:
    born = corpus.mixed_pdf(tmp_path / "mixed.pdf")
    conversion = adapter.convert(born, MediaType.PDF, page_range=None, full_page_ocr=False)
    assert conversion.status == "success"
    assert {element.page_no for element in read_document(conversion.document_json).elements} == {1, 2}
    text = texts(conversion.document_json)
    assert "A born-digital first page." in text
    assert "quick brown fox" in text
    assert "데이터 합성" in text
    assert conversion.confidence[2].ocr_score is not None


def test_text_outside_the_crop_box_is_not_parsed(adapter: DoclingAdapter, tmp_path: Path) -> None:
    conversion = adapter.convert(
        corpus.slugged_pdf(tmp_path / "slug.pdf"), MediaType.PDF, page_range=None, full_page_ocr=False
    )
    text = texts(conversion.document_json)
    assert "real text." in text
    assert "indd" not in text


def test_full_page_ocr_page_range(adapter: DoclingAdapter, tmp_path: Path) -> None:
    path = corpus.born_digital_pdf(tmp_path / "two.pdf", pages=[["First page."], ["Second page words."]])
    conversion = adapter.convert(path, MediaType.PDF, page_range=(2, 2), full_page_ocr=True)
    assert {element.page_no for element in read_document(conversion.document_json).elements} == {2}
    assert "Second page words." in texts(conversion.document_json)


@pytest.mark.parametrize(
    ("name", "media", "expected"),
    [
        ("book.epub", MediaType.EPUB, "printing presses"),
        ("page.html", MediaType.HTML, "Hello from HTML"),
        ("notes.docx", MediaType.DOCX, "optical character recognition"),
        ("readme.md", MediaType.MARKDOWN, "Markdown body"),
        ("gutenberg.txt", MediaType.TEXT, "Chapter I"),
        ("scan.png", MediaType.PNG, "quick brown fox"),
        ("deep.tiff", MediaType.TIFF, "quick brown fox"),
        ("turned.tiff", MediaType.TIFF, "A turned page."),
        ("report.odt", MediaType.ODT, "forty crates of tea"),
        ("talk.odp", MediaType.ODP, "first slide speaks"),
        ("ledger.ods", MediaType.ODS, "| Crates | 40 |"),
        ("sixteen.png", MediaType.PNG, "quick brown fox"),
        ("sixteen.tiff", MediaType.TIFF, "quick brown fox"),
        ("thirty-two.tiff", MediaType.TIFF, "quick brown fox"),
    ],
)
def test_native_and_image_formats(
    adapter: DoclingAdapter, tmp_path: Path, name: str, media: MediaType, expected: str
) -> None:
    builders: dict[str, Callable[[Path], Path]] = {
        "book.epub": corpus.epub,
        "page.html": corpus.holding("<!DOCTYPE html><html><body><p>Hello from HTML</p></body></html>"),
        "notes.docx": corpus.docx,
        "readme.md": corpus.holding("# Title\n\nMarkdown body.\n"),
        "gutenberg.txt": corpus.holding("THE BOOK\n\nChapter I\n\nIt was a dark night.\n"),
        "scan.png": corpus.png,
        "deep.tiff": corpus.integer_tiff,
        "turned.tiff": partial(corpus.turned_tiff, lines=["A turned page."]),
        "report.odt": corpus.odt,
        "talk.odp": corpus.odp,
        "ledger.ods": corpus.ods,
        "sixteen.png": partial(corpus.deep_scan, mode="I;16"),
        "sixteen.tiff": partial(corpus.deep_scan, mode="I;16"),
        "thirty-two.tiff": partial(corpus.deep_scan, mode="I"),
    }
    blob = builders[name](tmp_path / name)
    stored = tmp_path / "0123abcd"
    stored.write_bytes(blob.read_bytes())
    conversion = adapter.convert(stored, media, page_range=None, full_page_ocr=False)
    assert expected in texts(conversion.document_json)


def test_latex_cut_short_by_doclings_macro_budget_is_a_partial_parse(
    adapter: DoclingAdapter, tmp_path: Path
) -> None:
    body = "word"
    for _ in range(19):
        body = f"\\twice{{{body}}}"
    preamble = "\\documentclass{article}\n\\newcommand{\\twice}[1]{#1 #1}\n\\begin{document}\n"
    source = f"{preamble}Before the macros.\n\n{body}\n\nAfter the macros.\n\\end{{document}}\n"
    path = corpus.write(tmp_path / "macros.tex", source)
    conversion = adapter.convert(path, MediaType.LATEX, page_range=None, full_page_ocr=False)
    assert conversion.status == "partial_success"
    assert any("LaTeX macro expansion limit reached" in error for error in conversion.errors)
    text = texts(conversion.document_json)
    assert "Before the macros." in text
    assert "After the macros." in text


def test_vlm_against_stub(adapter: DoclingAdapter, tmp_path: Path) -> None:
    path = corpus.scanned_pdf(tmp_path / "scan.pdf")
    with stub_vlm({"paddle": corpus.SCAN_TEXT}) as server:
        reader = ReaderConfig(base_url=server.base_url, model="paddle", prompt="OCR:", license="Apache-2.0")
        conversion = adapter.convert_vlm(path, MediaType.PDF, 1, reader)
        assert server.calls["paddle"] == 1
    elements = read_document(conversion.document_json).elements
    assert {element.page_no for element in elements} == {1}
    assert all(element.bbox is None for element in elements)
    assert "데이터 합성" in texts(conversion.document_json)


def test_vlm_server_down_is_model_unavailable(adapter: DoclingAdapter, tmp_path: Path) -> None:
    path = corpus.scanned_pdf(tmp_path / "scan.pdf")
    reader = ReaderConfig(
        base_url="http://127.0.0.1:9/v1", model="paddle", prompt="OCR:", license="Apache-2.0"
    )
    with pytest.raises(ModelUnavailableError, match=re.escape("127.0.0.1:9")):
        adapter.convert_vlm(path, MediaType.PDF, 1, reader)


FOOT = "the café paragraph runs on toward the foot of this page and does not end"
HEAD = "but continues at the top of the next page with lowercase words here."


@pytest.fixture
def crossing(adapter: DoclingAdapter, tmp_path: Path) -> Conversion:
    pdf = corpus.page_crossing_pdf(tmp_path / "crossing.pdf", foot=FOOT, head=HEAD)
    return adapter.convert(pdf, MediaType.PDF, page_range=None, full_page_ocr=False)


def test_char_span_indexes_the_readers_item_text_in_code_points(crossing: Conversion) -> None:
    [item] = [text for text in json.loads(crossing.document_json)["texts"] if len(text["prov"]) == 2]
    elements = read_document(crossing.document_json).elements
    first, second = (element for element in elements if element.self_ref == item["self_ref"])
    assert (first.page_no, second.page_no) == (1, 2)
    for element in (first, second):
        assert element.char_span is not None
        start, end = element.char_span
        assert item["text"][start:end] == element.text
    assert first.char_span is not None
    assert second.char_span is not None
    assert item["text"][first.char_span[1] : second.char_span[0]] == " "


def test_a_paragraph_crossing_a_page_composes_with_its_space(crossing: Conversion) -> None:
    blocks = build_blocks(flattened(crossing.document_json), max_chars=100_000)
    [block] = [block for block in blocks if 2 in dict(block.page_starts)]
    page_two = dict(block.page_starts)[2]
    assert block.text[:page_two].endswith("does not end ")
    assert block.text[page_two:].startswith("but continues")


def test_html_subsections_nest_under_their_chapters(adapter: DoclingAdapter, tmp_path: Path) -> None:
    page = corpus.write(
        tmp_path / "0123abcd",
        "<!DOCTYPE html><html><body><h1>Chapter One</h1><p>Opening prose.</p><h2>A Part</h2><p>More.</p>"
        "<h1>Index</h1><h2>A</h2><p>apples, 3</p></body></html>",
    )
    conversion = adapter.convert(page, MediaType.HTML, page_range=None, full_page_ocr=False)
    blocks = build_blocks(flattened(conversion.document_json), max_chars=100_000)
    sections = build_sections(blocks, h1_titles=True)
    assert [(s.title, s.parent_no, s.kind) for s in sections] == [
        ("Chapter One", None, SectionKind.BODY),
        ("A Part", 0, SectionKind.BODY),
        ("Index", None, SectionKind.INDEX),
        ("A", 2, SectionKind.INDEX),
    ]


def test_page_sizes_are_the_frame_flatten_measures_boxes_in(crossing: Conversion) -> None:
    sizes = page_sizes(json.dumps(json.loads(crossing.document_json)["pages"]))
    assert set(sizes) == set(read_document(crossing.document_json).pages) == {1, 2}
    for element in read_document(crossing.document_json).elements:
        assert element.bbox is not None
        assert element.page_no is not None
        width, height = sizes[element.page_no]
        left, top, right, bottom = element.bbox
        assert 0 <= left <= right <= width
        assert 0 <= top <= bottom <= height
