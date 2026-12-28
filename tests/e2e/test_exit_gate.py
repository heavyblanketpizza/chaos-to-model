import re
from pathlib import Path

import pytest

from chaos_to_model import Workspace
from chaos_to_model.config import default_config_toml, load_config
from chaos_to_model.stages import escalate as escalate_module
from chaos_to_model.stages.flatten import FlattenStage
from chaos_to_model.store.cas import ObjectStore
from tests.corpus import PARSED, build_corpus
from tests.pipeline.helpers import executed
from tests.stub_pages import PagesStub
from tests.stub_vlm import StubServer
from tests.typed import sql_relation

pytestmark = pytest.mark.docling

type Gate = tuple[Workspace, Path, dict[str, str]]


def configure(root: Path, server: StubServer, pages: PagesStub, *, agree_threshold: str = "0.8") -> None:
    text = (
        default_config_toml()
        .replace("http://127.0.0.1:8002/v1", pages.base_url)
        .replace("http://127.0.0.1:8001/v1", server.base_url)
        .replace("PaddlePaddle/PaddleOCR-VL-1.8", pages.model)
        .replace("mlx-community/GLM-OCR-bf16", "stub/glm")
        .replace('mode = "cascade"', 'mode = "vlm-all"')
    )
    text = re.sub(r"(?m)^agree_threshold = [0-9.]+", f"agree_threshold = {agree_threshold}", text)
    (root / "c2m.toml").write_text(text)
    cfg = load_config(root / "c2m.toml")
    served = {reader.base_url for reader in cfg.readers.values()}
    assert served == {pages.base_url, server.base_url}, "a reader is no longer where the gate expects it"
    assert cfg.readers["paddleocr-vl"].model == pages.model


@pytest.fixture(scope="module")
def gate(tmp_path_factory: pytest.TempPathFactory, server: StubServer, pages: PagesStub) -> Gate:
    base = tmp_path_factory.mktemp("gate")
    manifest = build_corpus(base / "Downloads")
    Workspace.init(base / "library")
    configure(base / "library", server, pages)
    workspace = Workspace.open(base / "library")
    assert workspace.ingest([base / "Downloads"]).exit_code == 0
    report = workspace.run()
    assert report.exit_code == 0, report
    return workspace, base / "Downloads", manifest


def test_gate_1_every_file_in_exactly_one_terminal_state(gate: Gate) -> None:
    workspace, inbox, manifest = gate
    states: dict[str, str] = {}
    for path, verdict, reason, parsed in sql_relation(
        workspace,
        "select f.path, d.triage.verdict, d.triage.reason, "
        "exists (select 1 from base_parses p where p.doc_sha256 = d.doc_sha256) "
        "from t_files f join current_documents d using (doc_sha256)",
    ).fetchall():
        states[Path(path).name] = PARSED if verdict == "accepted" and parsed else f"quarantined:{reason}"
    assert states == manifest
    assert all(count == 0 for count in workspace.status(outstanding=True).outstanding.values())
    assert inbox.exists()


def test_gate_2_immediate_rerun_executes_nothing(gate: Gate) -> None:
    workspace, _, _ = gate
    assert set(executed(workspace.run()).values()) == {0}


def test_gate_4_every_element_traces_to_an_original(gate: Gate) -> None:
    workspace, _, _ = gate
    objects = ObjectStore(workspace.root)
    sources = sql_relation(
        workspace, "select distinct lineage.sources[1].doc_sha256 from resolved_elements"
    ).fetchall()
    assert sources
    assert all(objects.exists(str(doc)) for (doc,) in sources)
    imprecise = sql_relation(
        workspace,
        "select count(*) from resolved_elements e join current_parses p on p.id = e.parse_id "
        "join current_documents d on d.doc_sha256 = e.doc_sha256 "
        "where d.media_type = 'pdf' and p.route in ('standard', 'standard_force_ocr') "
        "and e.bbox_precision <> 'element'",
    ).fetchone()
    assert imprecise == (0,)


def test_gate_5_throughput_per_route(gate: Gate) -> None:
    workspace, _, _ = gate
    routes = {(entry.stage, entry.label): entry for entry in workspace.status().throughput}
    assert routes[("parse", "pdf")].pages_per_hour > 0
    assert routes[("escalate", "vlm")].pages_per_hour > 0


def test_gate_6_cascade_and_review(gate: Gate) -> None:
    workspace, _, _ = gate
    methods = dict(
        sql_relation(workspace, "select method, count(*) from current_resolutions group by 1").fetchall()
    )
    assert methods.get("agree", 0) >= 2, "the scanned pages agree with the primary reader"
    assert methods.get("review", 0) >= 1, "pages the stub misreads go to review"
    readers = sql_relation(
        workspace,
        "select distinct unnest(candidates).reader from current_resolutions where method = 'review'",
    ).fetchall()
    assert {reader for (reader,) in readers} == {"base", "paddleocr-vl", "glm-ocr"}
    [item, *_] = workspace.review_queue()
    workspace.resolve_review(item.doc_sha256, item.page_no, "base", note="exit gate")
    selected = sql_relation(
        workspace,
        "select reader, selected_by from page_selection where doc_sha256 = ? and page_no = ?",
        [item.doc_sha256, item.page_no],
    ).fetchone()
    assert selected == ("base", "review")


def test_gate_7_every_eligible_page_is_screened(gate: Gate) -> None:
    workspace, _, _ = gate
    unscreened = sql_relation(
        workspace,
        "select count(*) from current_pages p join current_documents d using (doc_sha256) "
        "where d.media_type = 'pdf' and len(list_filter(p.flags, lambda f: f like 'hidden_%')) > 0 "
        "and not exists "
        "(select 1 from current_screens s where s.doc_sha256 = p.doc_sha256 and s.page_no = p.page_no)",
    ).fetchone()
    assert unscreened == (0,)
    assert ("suspicious",) in sql_relation(workspace, "select verdict from current_screens").fetchall()


def test_gate_3_flatten_bump_reruns_flatten_only(
    gate: Gate, server: StubServer, pages: PagesStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, _, _ = gate
    reads = (dict(server.calls), len(pages.sizes))
    monkeypatch.setattr(FlattenStage, "version", 99)
    monkeypatch.setattr(escalate_module, "FLATTEN_VERSION", 99)
    counts = executed(workspace.run())
    assert counts["parse"] == 0
    assert counts["flatten"] > 0
    assert (dict(server.calls), len(pages.sizes)) == reads, "no model read is repeated"


def test_gate_8_reverting_a_config_change_is_free(gate: Gate, server: StubServer, pages: PagesStub) -> None:
    workspace, _, _ = gate
    workspace.run()
    resolved = "select doc_sha256, page_no, producer from current_resolutions order by 1, 2"
    original = sql_relation(workspace, resolved).fetchall()
    configure(workspace.root, server, pages, agree_threshold="0.2")
    changed = Workspace.open(workspace.root)
    assert executed(changed.run())["escalate"] > 0
    assert sql_relation(changed, resolved).fetchall() != original
    configure(workspace.root, server, pages)
    reverted = Workspace.open(workspace.root)
    assert set(executed(reverted.run()).values()) == {0}
    assert sql_relation(reverted, resolved).fetchall() == original
