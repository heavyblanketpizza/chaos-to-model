import json
from pathlib import Path
from typing import Any

import pytest

from chaos_to_model.adapters.docling import DoclingAdapter, read_document
from chaos_to_model.adapters.epub_images import epub_images
from chaos_to_model.adapters.figure_images import Box, cut_figure, page_figure
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.config import (
    ComposeConfig,
    DescriberConfig,
    FiguresConfig,
    ParseConfig,
    ReaderConfig,
    ScreenConfig,
    WorkspaceConfig,
)
from chaos_to_model.stages.compose import ComposeStage
from chaos_to_model.stages.figures.stage import FigureStage
from chaos_to_model.stages.flatten import FlattenStage
from chaos_to_model.stages.parse import ParseStage
from chaos_to_model.stages.profile import ProfileStage
from chaos_to_model.stages.screen import ScreenStage
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from chaos_to_model.text import match_key
from tests import figures
from tests.adapters.test_figure_images import colour, near
from tests.pipeline.helpers import ingest, new_workspace, run
from tests.stub_chat import stub_chat
from tests.stub_pages import stub_pages

pytestmark = pytest.mark.docling

DESCRIBER = "stub/describer"
REPLIES = (
    {
        "kind": "illustration",
        "description": "A small brown bear stands beneath a leafy tree on a green hill.",
    },
    {"kind": "chart", "description": "A bar chart of apples sold each month, highest in April."},
)


def boxes(document_json: str) -> list[tuple[str, Box]]:
    return [
        (element.label, element.bbox)
        for element in read_document(document_json, pictures=True).elements
        if element.bbox is not None
    ]


def test_a_rotated_pages_picture_is_cut_where_docling_found_it(
    tmp_path: Path, adapter: DoclingAdapter
) -> None:
    pdf = figures.illustrated_pdf(tmp_path / "turned.pdf", rotate=90)
    found = adapter.convert(pdf, MediaType.PDF, page_range=None, full_page_ocr=False)
    [picture] = [box for label, box in boxes(found.document_json) if label == "picture"]
    crop = cut_figure(pdf, MediaType.PDF, 1, picture, dpi=200, max_side=512)
    assert near(colour(crop, 0.5, 0.3), figures.RED)
    assert near(colour(crop, 0.5, 0.7), figures.BLUE)


def test_a_rotated_scan_of_text_is_no_page_figure(tmp_path: Path, adapter: DoclingAdapter) -> None:
    pdf = figures.scanned_text_pdf(tmp_path / "turned-scan.pdf", rotate=90)
    found = adapter.convert(pdf, MediaType.PDF, page_range=None, full_page_ocr=True)
    assert any("quick brown fox" in element.text for element in read_document(found.document_json).elements)
    text = [box for _, box in boxes(found.document_json)]
    assert page_figure(pdf, MediaType.PDF, 1, text, dpi=200, max_side=512, ink=0.5) is None


def test_an_epubs_images_are_the_pictures_docling_makes(tmp_path: Path, adapter: DoclingAdapter) -> None:
    book = figures.epub(
        tmp_path / "b.epub",
        [
            (
                '<img src="a.png" style="OPACITY: 0"/><img src="a.png" style="visibility: collapse"/>'
                '<dl><dt><img src="a.png" alt="in a term"/>Bear</dt><img src="a.png" alt="loose"/>'
                '<dd><img src="a.png" alt="in a description"/></dd>'
                '<dt>Cub<dd><img src="a.png" alt="after an open term"/></dl>'
                '<img src="a.png" alt="Bear\u2019s tree\u00a0house"/>'
                '<figure><img src="a.png"/>'
                "<figcaption><b>Figure 2.</b>A bear<br/>by a tree</figcaption></figure>"
            ),
            '<p>Caf\xe9</p><img src="a.png" alt="not UTF-8"/>',
        ],
        {"text/a.png": figures.png(figures.illustration(80, 60))},
    )
    latin = figures.rewritten(
        book, tmp_path / "latin.epub", "OEBPS/text/page1.xhtml", lambda data: data.decode().encode("latin-1")
    )
    found = adapter.convert(latin, MediaType.EPUB, page_range=None, full_page_ocr=False)
    pictures = [
        match_key(element.text).key
        for element in read_document(found.document_json, pictures=True).elements
        if element.label == "picture"
    ]
    images = [match_key(image.caption or image.alt).key for image in epub_images(latin)]
    assert pictures == images
    assert images == ["inadescription", "afteranopenterm", "bearstreehouse", "figure2abearbyatree"]


def no_blocks(width: int, height: int) -> list[dict[str, Any]]:
    del width, height
    return []


def test_a_picture_book_page_keeps_its_story_and_a_chart_gains_its_data(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    figures.picture_book_pdf(inbox / "book.pdf")
    workspace = new_workspace(tmp_path / "ws")
    ingest(workspace, inbox)
    replies = iter(REPLIES)
    rows = "Month | Value\nJan | 12\nFeb | 30\nMar | 22\nApr | 41"
    with (
        stub_chat(lambda _: {"content": json.dumps(next(replies))}, models=[DESCRIBER]) as chat,
        stub_pages(no_blocks, regions=lambda _: rows) as pages,
    ):
        reader = ReaderConfig(kind="layout", base_url=pages.base_url, model="stub/paddle", license="MIT")
        config = FiguresConfig(
            enabled=True, describer=DescriberConfig(base_url=chat.base_url, model=DESCRIBER)
        )
        report = run(
            workspace,
            ProfileStage(WorkspaceConfig().profile),
            ScreenStage(ScreenConfig(sample_rate=0.0)),
            ParseStage(ParseConfig(), lambda: DoclingAdapter(ParseConfig())),
            FlattenStage(),
            FigureStage(config, {"paddleocr-vl": reader}),
            ComposeStage(ComposeConfig()),
        )
    assert report.exit_code == 0, report
    blocks = (
        connect(TableStore(workspace))
        .execute("select label, text from current_blocks order by block_no")
        .fetchall()
    )
    texts = [text for _, text in blocks]
    assert figures.STORY_LINE.removesuffix(".") in " ".join(texts)
    assert ("figure", REPLIES[0]["description"]) in blocks
    [chart] = [text for label, text in blocks if label == "chart"]
    assert "| Feb | 30 |" in chart
    assert not any(text in {"Jan", "12", "40"} for text in texts)
    assert pages.tasks == ["chart"]
