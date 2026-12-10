from pathlib import Path

import pytest

from chaos_to_model.config import EscalateConfig, ScreenConfig, WorkspaceConfig
from chaos_to_model.core.rights import Rights, RightsStatus
from chaos_to_model.pipeline.fingerprint import collect_fingerprint
from chaos_to_model.pipeline.runner import Runner, RunReport
from chaos_to_model.stages import escalate as escalate_module
from chaos_to_model.stages.flatten import FLATTEN_VERSION, FlattenStage
from chaos_to_model.stages.ingest import IngestStage
from chaos_to_model.stages.order import build_stages
from chaos_to_model.store.rows import ElementRow
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from tests import corpus
from tests.docling.test_escalate import readers
from tests.pipeline.helpers import executed, new_workspace
from tests.stub_vlm import StubServer, stub_vlm

pytestmark = pytest.mark.docling


def config(server: StubServer) -> WorkspaceConfig:
    return WorkspaceConfig(
        screen=ScreenConfig(sample_rate=0.0),
        escalate=EscalateConfig(mode="vlm-all"),
        readers=readers(server.base_url),
    )


def pipeline(workspace: Path, settings: WorkspaceConfig, roots: tuple[Path, ...] = ()) -> RunReport:
    ingest = IngestStage(settings.ingest, roots, Rights(status=RightsStatus.UNKNOWN), settings.rights)
    stages = build_stages(settings, ingest)
    runner = Runner(workspace, stages, settings.runner, collect_fingerprint(settings.readers))
    return runner.run(until="flatten")


@pytest.fixture
def inbox(tmp_path: Path) -> Path:
    folder = tmp_path / "inbox"
    folder.mkdir()
    corpus.scanned_pdf(folder / "scan.pdf")
    corpus.born_digital_pdf(folder / "prose.pdf")
    corpus.epub(folder / "book.epub")
    return folder


def test_build_stages_order() -> None:
    assert [stage.name for stage in build_stages(WorkspaceConfig())] == [
        "ingest",
        "profile",
        "screen",
        "parse",
        "escalate",
        "flatten",
        "assets",
        "figures",
        "compose",
        "language",
        "pii",
        "quality",
        "quality_score",
        "sketch",
        "catalog",
        "cluster",
    ]


def test_flatten_stage_all_current_parses(tmp_path: Path, inbox: Path) -> None:
    workspace = new_workspace(tmp_path / "ws")
    with stub_vlm({"stub/paddle": corpus.SCAN_TEXT, "stub/glm": "unused"}) as server:
        report = pipeline(workspace, config(server), roots=(inbox,))
    assert executed(report) == {
        "ingest": 3,
        "profile": 2,
        "screen": 0,
        "parse": 3,
        "escalate": 1,
        "flatten": 4,
    }
    tables = TableStore(workspace)
    parse_ids = {row.parse_id for row in tables.rows("elements", ElementRow)}
    assert len(parse_ids) == 4, "three base parses and one VLM parse"
    con = connect(tables)
    resolved = con.execute("select count(distinct parse_id), count(*) from resolved_elements").fetchone()
    assert resolved is not None
    assert resolved[0] == 3, "the scanned page resolves to the VLM parse; prose and the EPUB to their own"
    vlm_text = con.execute(
        "select string_agg(e.text, ' ') from resolved_elements e join current_parses p on p.id = e.parse_id "
        "where p.route like 'vlm:%'"
    ).fetchone()
    assert vlm_text is not None
    assert "데이터 합성" in str(vlm_text[0])


def test_flatten_version_bump_reflattens_without_parse(
    tmp_path: Path, inbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = new_workspace(tmp_path / "ws")
    with stub_vlm({"stub/paddle": corpus.SCAN_TEXT, "stub/glm": "unused"}) as server:
        settings = config(server)
        pipeline(workspace, settings, roots=(inbox,))
        calls = dict(server.calls)
        monkeypatch.setattr(FlattenStage, "version", FLATTEN_VERSION + 1)
        monkeypatch.setattr(escalate_module, "FLATTEN_VERSION", FLATTEN_VERSION + 1)
        report = pipeline(workspace, settings)
        assert dict(server.calls) == calls, "no model call is repeated"
    assert executed(report) == {
        "ingest": 0,
        "profile": 0,
        "screen": 0,
        "parse": 0,
        "escalate": 1,
        "flatten": 4,
    }
