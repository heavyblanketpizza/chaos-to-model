import re
from pathlib import Path

import pytest
import typer
from click import unstyle
from typer.testing import CliRunner

from chaos_to_model.cli.app import app
from chaos_to_model.config import load_config
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.core.lineage import BBox, Lineage, SourceRef, Step
from chaos_to_model.stages.flatten import FlattenStage
from chaos_to_model.store.rows import (
    Candidate,
    HeadRow,
    PageRange,
    PageSummary,
    PairScore,
    ParseRow,
    ResolutionRow,
    make_object,
    utcnow,
)
from chaos_to_model.store.tables import TableStore
from chaos_to_model.workspace import Workspace
from tests import corpus, docs
from tests.curation import Seed, curate, native, paginated, seed_workspace
from tests.pipeline.helpers import inline, run

runner = CliRunner()

FIRST = "The first paragraph of the book, on its first page."
ESCAPED = "A second paragraph that <b>escapes</b> & stays text."
BOOK = (
    [("h1", "Chapter One"), FIRST, ESCAPED],
    [("h2", "A Section"), "Text on the second page, in a section of its own."],
)
SCANNED = "Scanned words that the OCR engine read badly."
VLM_TEXT = "Scanned words that the page reader read well."
_STEP = Step(op="escalate", op_version=1, tool="seed@0", model=None, config_sha256="0" * 64, run_id="seed")


def _read_by_a_vlm(root: Path, doc: str) -> None:
    con = Workspace.open(root).sql("select id from base_parses where doc_sha256 = ?", [doc])
    assert con is not None
    [(base_id,)] = con.fetchall()
    source = SourceRef(doc_sha256=doc, page=1, bbox_precision="page")
    lineage = Lineage(sources=(source,), steps=(_STEP,))
    vlm = make_object(
        ParseRow,
        producer=digest_of({"seed": "vlm", "doc": doc}),
        lineage=lineage,
        doc_sha256=doc,
        route="vlm:paddleocr-vl",
        reader="paddleocr-vl",
        page_range=PageRange(first=1, last=1),
        status="success",
        errors=(),
        docling_json=docs.vlm_document(VLM_TEXT, page=1),
        page_summaries=(),
        duration_s=0.0,
    )
    resolution = make_object(
        ResolutionRow,
        producer=digest_of({"seed": "resolution", "doc": doc}),
        lineage=lineage,
        doc_sha256=doc,
        page_no=1,
        candidates=(
            Candidate(reader="base", parse_id=base_id),
            Candidate(reader="paddleocr-vl", parse_id=vlm.id),
        ),
        scores=(PairScore(a="paddleocr-vl", b="base", sim=0.91),),
        selected_reader="paddleocr-vl",
        selected_parse_id=vlm.id,
        method="agree",
        needs_review=False,
    )
    tables = TableStore(root)
    tables.insert_if_absent("parses", [vlm])
    tables.insert_if_absent("resolutions", [resolution])
    head = HeadRow(
        entity="resolution", key=f"{doc}:1", producer=resolution.producer, run_id="seed", updated_at=utcnow()
    )
    tables.upsert_heads([head])
    assert run(root, inline(FlattenStage())).exit_code == 0


@pytest.fixture(scope="module")
def library(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, str]]:
    tmp = tmp_path_factory.mktemp("inspect")
    root = tmp / "library"
    assert runner.invoke(app, ["init", str(root)]).exit_code == 0
    book = corpus.born_digital_pdf(tmp / "book.pdf", pages=[["Chapter One"], ["A Section"]]).read_bytes()
    scan = corpus.scanned_pdf(tmp / "scan.pdf", lines=[SCANNED]).read_bytes()
    summary = PageSummary(
        page_no=1,
        ocr_score=0.5,
        layout_score=0.9,
        has_table=True,
        has_formula=False,
        char_count=400,
        dominant_script="Latin",
    )
    seeds = {
        "book.pdf": Seed(paginated(*BOOK), media_type="pdf", route="standard", original=book, page_count=2),
        "scan.pdf": Seed(
            paginated([SCANNED]),
            media_type="pdf",
            route="standard_force_ocr",
            original=scan,
            page_count=1,
            summaries=(summary,),
        ),
        "essay.html": Seed(native(("title", "An Essay"), "Its only paragraph, with no page at all.")),
    }
    names = seed_workspace(root, seeds)
    _read_by_a_vlm(root, names["scan.pdf"])
    assert curate(root, load_config(root / "c2m.toml")).exit_code == 0
    return root, names


@pytest.fixture(scope="module")
def root(library: tuple[Path, dict[str, str]]) -> Path:
    return library[0]


@pytest.fixture(scope="module")
def names(library: tuple[Path, dict[str, str]]) -> dict[str, str]:
    return library[1]


@pytest.fixture
def workspace(root: Path) -> Workspace:
    return Workspace.open(root)


def c2m(root: Path, *args: str) -> tuple[int, str]:
    result = runner.invoke(app, ["--workspace", str(root), *args])
    return result.exit_code, unstyle(result.output)


def test_a_page_shows_each_element_boxed_and_labelled_in_reading_order(
    root: Path, workspace: Workspace, names: dict[str, str]
) -> None:
    book = names["book.pdf"]
    inspected = workspace.inspect_page(book, 1)
    view = inspected.view
    assert [element.text for element in view.elements] == ["Chapter One", FIRST, ESCAPED]
    assert [element.label for element in view.elements] == ["section_header", "text", "text"]
    assert all(element.bbox is not None for element in view.elements)
    assert (view.page_no, view.page_count, view.reader, view.selected_by) == (1, 2, "base", "base")
    assert not view.page_level
    assert view.frame is not None
    assert (view.frame.width, view.frame.height) == (595.0, 842.0)
    assert inspected.html == root / "inspect" / book / "page-0001.html"
    assert inspected.image is not None
    assert inspected.image.read_bytes().startswith(b"\x89PNG")
    html = inspected.html.read_text(encoding="utf-8")
    assert html.count('<g class="box') == 3
    assert "section_header" in html
    assert "150 dpi" in html
    assert inspected.image.name in html


def test_a_page_escapes_the_text_it_shows(workspace: Workspace, names: dict[str, str]) -> None:
    html = workspace.inspect_page(names["book.pdf"], 1).html.read_text(encoding="utf-8")
    assert "A second paragraph that &lt;b&gt;escapes&lt;/b&gt; &amp; stays text." in html
    assert "<b>escapes" not in html


def test_a_page_says_which_block_and_chunk_each_element_went_into(
    workspace: Workspace, names: dict[str, str]
) -> None:
    view = workspace.inspect_page(names["book.pdf"], 2).view
    placed = [view.placed.get(element.id) for element in view.elements]
    assert all(place is not None for place in placed)
    blocks = [place.block_no for place in placed if place is not None]
    assert blocks == sorted(blocks)
    html = workspace.inspect_page(names["book.pdf"], 2).html.read_text(encoding="utf-8")
    assert f"block {blocks[0]}" in html


def test_a_born_digital_page_says_escalation_does_not_apply(
    workspace: Workspace, names: dict[str, str]
) -> None:
    inspected = workspace.inspect_page(names["book.pdf"], 1)
    assert inspected.view.reasons == ()
    assert not inspected.view.ocr
    assert "escalation does not apply" in inspected.html.read_text(encoding="utf-8")


def test_a_page_read_by_a_vlm_shows_image_and_text_side_by_side_and_says_why(
    workspace: Workspace, names: dict[str, str]
) -> None:
    inspected = workspace.inspect_page(names["scan.pdf"], 1)
    view = inspected.view
    assert (view.reader, view.selected_by) == ("paddleocr-vl", "resolution")
    assert view.page_level
    assert [element.text for element in view.elements] == [VLM_TEXT]
    assert all(element.bbox is None for element in view.elements)
    assert view.resolution is not None
    assert view.resolution.method == "agree"
    html = inspected.html.read_text(encoding="utf-8")
    assert "page-level provenance" in html
    assert '<g class="box' not in html
    assert "0.91" in html
    assert VLM_TEXT in html


def test_an_escalated_page_lists_every_reason_and_its_confidences(
    workspace: Workspace, names: dict[str, str]
) -> None:
    inspected = workspace.inspect_page(names["scan.pdf"], 1)
    view = inspected.view
    assert view.ocr
    assert view.reasons == ("a table on an OCR page", "OCR confidence 0.5 below 0.8")
    assert view.base_summary is not None
    assert view.base_summary.ocr_score == 0.5
    html = inspected.html.read_text(encoding="utf-8")
    for reason in view.reasons:
        assert reason in html
    assert "0.50" in html
    assert "0.90" in html


@pytest.mark.parametrize("page", [0, 3])
def test_a_page_the_document_does_not_have_is_a_usage_error(
    workspace: Workspace, names: dict[str, str], page: int
) -> None:
    with pytest.raises(ConfigError, match="outside"):
        workspace.inspect_page(names["book.pdf"], page)


def test_a_document_without_pages_has_only_a_document_view(
    workspace: Workspace, names: dict[str, str]
) -> None:
    with pytest.raises(ConfigError, match="no pages"):
        workspace.inspect_page(names["essay.html"], 1)
    with pytest.raises(ConfigError, match="no pages"):
        workspace.page_image(names["essay.html"], 1)


def test_page_image_renders_the_page_as_shown_in_a_sandboxed_worker(
    workspace: Workspace, names: dict[str, str]
) -> None:
    image = workspace.page_image(names["book.pdf"], 2, max_side=300)
    assert image.height == 300
    assert len(image.rgb) == image.width * image.height * 3
    assert image.page_height == pytest.approx(841.89, abs=0.01)
    zoomed = workspace.page_image(names["book.pdf"], 1, max_side=400, crop=BBox(l=72, t=72, r=272, b=172))
    assert (zoomed.width, zoomed.height) == (400, 200)
    assert zoomed.dpi == pytest.approx(144.0)


def test_the_document_view_walks_sections_and_chunks_in_reading_order(
    root: Path, workspace: Workspace, names: dict[str, str]
) -> None:
    book = names["book.pdf"]
    inspected = workspace.inspect_document(book)
    view = inspected.view
    assert inspected.html == root / "inspect" / book / "index.html"
    assert len(view.chunks) == view.composition.chunks
    assert [section.title for section in view.sections] == ["Chapter One", "A Section"]
    html = inspected.html.read_text(encoding="utf-8")
    for chunk in view.chunks:
        assert f"chunk {chunk.chunk_no} begins" in html
        assert f"chunk {chunk.chunk_no} ends" in html
    body = html[html.index("<main") :]
    assert body.index("Chapter One") < body.index(FIRST) < body.index("A Section")
    assert "&lt;b&gt;escapes&lt;/b&gt;" in html
    assert "<b>escapes" not in html


def test_the_document_view_traces_every_chunk_to_its_pages_and_element_boxes(
    workspace: Workspace, names: dict[str, str]
) -> None:
    inspected = workspace.inspect_document(names["book.pdf"])
    view = inspected.view
    html = inspected.html.read_text(encoding="utf-8")
    for block in view.blocks:
        for element_id in block.element_ids:
            assert f'data-el="{element_id}"' in html
    pages = {page for chunk in view.chunks for page in chunk.pages}
    assert pages == {1, 2}
    for page in pages:
        assert (inspected.html.parent / f"page-{page:04d}.html").is_file()
        assert f"page-{page:04d}.html" in html
    assert inspected.pages == tuple(inspected.html.parent / f"page-{page:04d}.html" for page in (1, 2))
    images = sorted(path.name for path in (inspected.html.parent / "pages").glob("*@100dpi.png"))
    assert images == ["0001@100dpi.png", "0002@100dpi.png"]


def test_the_document_view_marks_a_page_read_by_a_vlm(workspace: Workspace, names: dict[str, str]) -> None:
    html = workspace.inspect_document(names["scan.pdf"]).html.read_text(encoding="utf-8")
    assert "page-level" in html
    assert VLM_TEXT in html


def test_the_document_view_of_a_document_without_pages_is_its_structure_alone(
    workspace: Workspace, names: dict[str, str]
) -> None:
    inspected = workspace.inspect_document(names["essay.html"])
    html = inspected.html.read_text(encoding="utf-8")
    assert inspected.pages == ()
    assert "no pages" in html
    assert "An Essay" in html
    assert "<img" not in html
    assert "<image" not in html


def test_the_document_view_writes_where_it_is_asked(
    workspace: Workspace, names: dict[str, str], tmp_path: Path
) -> None:
    inspected = workspace.inspect_document(names["essay.html"], out=tmp_path / "review")
    assert inspected.html == tmp_path / "review" / "index.html"
    assert inspected.html.is_file()


def test_the_views_are_self_contained_and_load_nothing_from_elsewhere(
    workspace: Workspace, names: dict[str, str]
) -> None:
    for path in (
        workspace.inspect_document(names["book.pdf"]).html,
        workspace.inspect_page(names["book.pdf"], 1).html,
    ):
        html = path.read_text(encoding="utf-8")
        assert "Content-Security-Policy" in html
        assert not re.search(r"(src|href)=\"(https?:)?//", html)


@pytest.mark.parametrize(
    ("document", "expected"),
    [
        ("book.pdf", ("page 1 of 2", "Chapter One", "section_header", "escalation does not apply")),
        (
            "scan.pdf",
            ("paddleocr-vl", "OCR confidence 0.5 below 0.8", "a table on an OCR page", "page-level"),
        ),
    ],
)
def test_cli_inspect_prints_the_page_and_writes_its_view(
    root: Path, names: dict[str, str], document: str, expected: tuple[str, ...]
) -> None:
    code, output = c2m(root, "inspect", names[document][:12], "1")
    assert code == 0, output
    for text in expected:
        assert text in output
    assert str(root / "inspect" / names[document] / "page-0001.html") in output


def test_cli_inspect_without_a_page_writes_the_document_view(root: Path, names: dict[str, str]) -> None:
    code, output = c2m(root, "inspect", names["book.pdf"][:12], "--dpi", "60")
    assert code == 0, output
    assert str(root / "inspect" / names["book.pdf"] / "index.html") in output
    assert (root / "inspect" / names["book.pdf"] / "pages" / "0002@60dpi.png").is_file()


@pytest.mark.parametrize(
    ("document", "page", "message"),
    [("book.pdf", "9", "outside"), ("essay.html", "1", "no pages"), (None, "1", "no document")],
)
def test_cli_inspect_reports_what_cannot_be_inspected(
    root: Path, names: dict[str, str], document: str | None, page: str, message: str
) -> None:
    target = "0" * 12 if document is None else names[document][:12]
    code, output = c2m(root, "inspect", target, page)
    assert code == 2
    assert message in output


def test_cli_inspect_open_opens_the_view(
    root: Path, names: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[str] = []

    def launch(url: str, *_: object, **__: object) -> int:
        opened.append(url)
        return 0

    monkeypatch.setattr(typer, "launch", launch)
    code, output = c2m(root, "inspect", names["essay.html"][:12], "--open")
    assert code == 0, output
    assert opened == [str(root / "inspect" / names["essay.html"] / "index.html")]
