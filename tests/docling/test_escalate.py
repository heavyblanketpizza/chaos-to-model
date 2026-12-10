from collections.abc import Callable
from pathlib import Path

import pytest

from chaos_to_model.adapters.docling import DoclingAdapter
from chaos_to_model.config import EscalateConfig, ParseConfig, ReaderConfig, ScreenConfig, WorkspaceConfig
from chaos_to_model.stages import escalate as escalate_module
from chaos_to_model.stages.escalate import EscalateStage
from chaos_to_model.stages.parse import ParseStage
from chaos_to_model.stages.profile import ProfileStage
from chaos_to_model.stages.screen import ScreenStage
from chaos_to_model.store.rows import ParseRow, ResolutionRow
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from tests import corpus
from tests.corpus import SCAN_TEXT
from tests.pipeline.helpers import ingest, new_workspace, run
from tests.stub_pages import stub_pages
from tests.stub_vlm import StubServer, stub_vlm

pytestmark = pytest.mark.docling

PADDLE, GLM = "stub/paddle", "stub/glm"


def readers(base_url: str) -> dict[str, ReaderConfig]:
    return {
        "paddleocr-vl": ReaderConfig(base_url=base_url, model=PADDLE, prompt="OCR:", license="Apache-2.0"),
        "glm-ocr": ReaderConfig(base_url=base_url, model=GLM, prompt="Text Recognition:", license="MIT"),
    }


def parsed(tmp_path: Path, adapter: DoclingAdapter, build: Callable[[Path], Path]) -> Path:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    build(inbox / "scan.pdf")
    workspace = new_workspace(tmp_path / "ws")
    ingest(workspace, inbox)
    run(
        workspace,
        ProfileStage(WorkspaceConfig().profile),
        ScreenStage(ScreenConfig(sample_rate=0.0)),
        ParseStage(ParseConfig(), lambda: adapter),
    )
    return workspace


def escalate(server: StubServer | str, adapter: DoclingAdapter, concurrency: int = 4) -> EscalateStage:
    base_url = server if isinstance(server, str) else server.base_url
    config = EscalateConfig(mode="vlm-all", concurrency=concurrency)
    return EscalateStage(config, readers(base_url), ParseConfig(), lambda: adapter)


def resolutions(workspace: Path) -> list[ResolutionRow]:
    return TableStore(workspace).rows("resolutions", ResolutionRow)


def test_escalate_agree_makes_one_call(tmp_path: Path, adapter: DoclingAdapter) -> None:
    workspace = parsed(tmp_path, adapter, corpus.scanned_pdf)
    with stub_vlm({PADDLE: SCAN_TEXT, GLM: "unused"}) as server:
        report = run(workspace, escalate(server, adapter))
        assert (server.calls[PADDLE], server.calls[GLM]) == (1, 0)
    assert report.stages[0].executed == 1
    [resolution] = resolutions(workspace)
    assert (resolution.selected_reader, resolution.method, resolution.needs_review) == (
        "paddleocr-vl",
        "agree",
        False,
    )
    vlm = [row for row in TableStore(workspace).rows("parses", ParseRow) if row.route == "vlm:paddleocr-vl"]
    assert [(row.reader, row.page_range.first if row.page_range else None) for row in vlm] == [
        ("paddleocr-vl", 1)
    ]
    assert connect(TableStore(workspace)).execute("select reader from page_selection").fetchall() == [
        ("paddleocr-vl",)
    ]


def test_escalate_disagree_calls_glm(tmp_path: Path, adapter: DoclingAdapter) -> None:
    workspace = parsed(tmp_path, adapter, corpus.scanned_pdf)
    with stub_vlm({PADDLE: "Lorem ipsum dolor sit amet, consectetur.", GLM: SCAN_TEXT}) as server:
        run(workspace, escalate(server, adapter))
        assert (server.calls[PADDLE], server.calls[GLM]) == (1, 1)
    [resolution] = resolutions(workspace)
    assert (resolution.selected_reader, resolution.method) == ("glm-ocr", "majority")
    assert [candidate.reader for candidate in resolution.candidates] == ["base", "paddleocr-vl", "glm-ocr"]


def test_escalate_review_queued(tmp_path: Path, adapter: DoclingAdapter) -> None:
    workspace = parsed(tmp_path, adapter, corpus.scanned_pdf)
    with stub_vlm({PADDLE: "Lorem ipsum dolor sit amet.", GLM: "Zebras quietly graze at dawn."}) as server:
        run(workspace, escalate(server, adapter))
    [resolution] = resolutions(workspace)
    assert (resolution.selected_reader, resolution.method, resolution.needs_review) == (
        "paddleocr-vl",
        "review",
        True,
    )
    selection = connect(TableStore(workspace)).execute("select needs_review from page_selection").fetchall()
    assert selection == [(True,)]


def test_reads_memoized_on_flatten_bump(
    tmp_path: Path, adapter: DoclingAdapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = parsed(tmp_path, adapter, corpus.scanned_pdf)
    with stub_vlm({PADDLE: "Lorem ipsum dolor sit amet.", GLM: SCAN_TEXT}) as server:
        run(workspace, escalate(server, adapter))
        monkeypatch.setattr(escalate_module, "FLATTEN_VERSION", 999)
        report = run(workspace, escalate(server, adapter))
        assert report.stages[0].executed == 1, "a new flatten version re-runs the comparison"
        assert (server.calls[PADDLE], server.calls[GLM]) == (1, 1), "but never repeats a model read"
    assert len(resolutions(workspace)) == 2


@pytest.mark.parametrize("answers", [False, True], ids=["unreachable", "http-503"])
def test_server_down_trips_breaker(tmp_path: Path, adapter: DoclingAdapter, *, answers: bool) -> None:
    workspace = parsed(tmp_path, adapter, lambda path: corpus.scanned_pages(path, 7))
    with stub_vlm({PADDLE: SCAN_TEXT, GLM: SCAN_TEXT}) as server:
        server.down()
        report = run(
            workspace, escalate(server if answers else "http://127.0.0.1:9/v1", adapter, concurrency=1)
        )
    stage = report.stages[0]
    assert stage.tripped
    assert stage.transient_failed >= 5
    assert stage.executed < 7


def test_a_layout_reader_reads_the_page_through_its_service(tmp_path: Path, adapter: DoclingAdapter) -> None:
    workspace = parsed(tmp_path, adapter, corpus.scanned_pdf)

    def blocks(width: int, height: int) -> list[dict[str, object]]:
        del height
        return [
            {"block_label": "text", "block_content": SCAN_TEXT, "block_bbox": [100, 100, width - 100, 400]}
        ]

    with stub_pages(blocks) as server:
        layout = ReaderConfig(
            kind="layout", base_url=server.base_url, model=server.model, license="Apache-2.0"
        )
        config = EscalateConfig(mode="vlm-all", preference=("paddleocr-vl", "base"))
        run(workspace, EscalateStage(config, {"paddleocr-vl": layout}, ParseConfig(), lambda: adapter))
        assert len(server.sizes) == 1
    [resolution] = resolutions(workspace)
    assert (resolution.selected_reader, resolution.method) == ("paddleocr-vl", "agree")
    [read] = [
        row for row in TableStore(workspace).rows("parses", ParseRow) if row.route == "vlm:paddleocr-vl"
    ]
    assert read.page_range is not None
    assert read.page_range.first == 1
    assert read.lineage.steps[-1].model == f"{server.model}@unpinned"
