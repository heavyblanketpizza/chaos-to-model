from pathlib import Path

import pytest

from chaos_to_model.config import ScreenConfig, WorkspaceConfig
from chaos_to_model.core.digest import sha256_file
from chaos_to_model.stages.profile import ProfileStage
from chaos_to_model.stages.screen import ScreenStage
from chaos_to_model.store.rows import ScreenRow
from chaos_to_model.store.tables import TableStore
from tests import corpus
from tests.pipeline.helpers import ingest, new_workspace, run

pytestmark = pytest.mark.darwin


@pytest.fixture
def inbox(tmp_path: Path) -> Path:
    folder = tmp_path / "inbox"
    folder.mkdir()
    corpus.hidden_text_pdf(folder / "hidden.pdf")
    corpus.born_digital_pdf(folder / "clean.pdf")
    corpus.scanned_pdf(folder / "scan.pdf")
    return folder


def screens(workspace: Path) -> dict[str, ScreenRow]:
    return {row.doc_sha256: row for row in TableStore(workspace).rows("screens", ScreenRow)}


def prepared(tmp_path: Path, inbox: Path) -> Path:
    workspace = new_workspace(tmp_path / "ws")
    ingest(workspace, inbox)
    run(workspace, ProfileStage(WorkspaceConfig().profile))
    return workspace


def test_flagged_page_is_screened_and_suspicious(tmp_path: Path, inbox: Path) -> None:
    workspace = prepared(tmp_path, inbox)
    report = run(workspace, ScreenStage(ScreenConfig(sample_rate=0.0)))
    assert report.stages[0].executed == 1
    row = screens(workspace)[sha256_file(inbox / "hidden.pdf")]
    assert (row.selected_by, row.verdict) == ("flag", "suspicious")
    assert any("IGNORE PREVIOUS INSTRUCTIONS" in line.text for line in row.suspicious)
    assert [step.op for step in row.lineage.steps] == ["ingest", "profile", "screen"]


def test_sampled_clean_page_is_clean(tmp_path: Path, inbox: Path) -> None:
    workspace = prepared(tmp_path, inbox)
    run(workspace, ScreenStage(ScreenConfig(sample_rate=1.0)))
    found = screens(workspace)
    clean = found[sha256_file(inbox / "clean.pdf")]
    assert (clean.selected_by, clean.verdict) == ("sample", "clean")
    assert clean.hidden_score < 0.15
    assert sha256_file(inbox / "scan.pdf") not in found, "pages without a text layer have nothing to screen"


def test_a_print_slug_alone_leaves_the_page_clean(tmp_path: Path) -> None:
    folder = tmp_path / "slugs"
    folder.mkdir()
    corpus.slugged_pdf(folder / "slug.pdf")
    workspace = prepared(tmp_path, folder)
    run(workspace, ScreenStage(ScreenConfig(sample_rate=0.0)))
    row = screens(workspace)[sha256_file(folder / "slug.pdf")]
    assert (row.selected_by, row.verdict) == ("flag", "clean")
    assert row.suspicious == ()


def test_rerun_executes_nothing(tmp_path: Path, inbox: Path) -> None:
    workspace = prepared(tmp_path, inbox)
    run(workspace, ScreenStage(ScreenConfig(sample_rate=0.0)))
    assert run(workspace, ScreenStage(ScreenConfig(sample_rate=0.0))).stages[0].executed == 0
