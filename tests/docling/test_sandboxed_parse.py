import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest

from chaos_to_model.adapters.docling import model_cache_dirs
from chaos_to_model.config import ParseConfig, SandboxConfig, ScreenConfig, WorkspaceConfig
from chaos_to_model.core.digest import sha256_file
from chaos_to_model.pipeline.fingerprint import collect_fingerprint
from chaos_to_model.pipeline.runner import Runner
from chaos_to_model.pipeline.sandbox import Sandbox
from chaos_to_model.pipeline.stage import Stage
from chaos_to_model.probe import sandbox_check
from chaos_to_model.stages.catalog import CatalogStage
from chaos_to_model.stages.compose import ComposeStage
from chaos_to_model.stages.flatten import FlattenStage
from chaos_to_model.stages.parse import ParseStage
from chaos_to_model.stages.profile import ProfileStage
from chaos_to_model.stages.screen import ScreenStage
from chaos_to_model.store.rows import CatalogRow, LedgerRow, PageRow, PageSummary, ParseRow, ScreenRow
from chaos_to_model.store.tables import TableStore
from tests import corpus
from tests.pipeline.helpers import ingest, inline, new_workspace

pytestmark = [pytest.mark.docling, pytest.mark.darwin]

CONFIG = WorkspaceConfig()
SCORES = ("ocr_score", "layout_score")


def assert_same_pages(ours: Sequence[PageSummary], theirs: Sequence[PageSummary]) -> None:
    unscored: dict[str, None] = dict.fromkeys(SCORES)
    assert [page.model_copy(update=unscored) for page in ours] == [
        page.model_copy(update=unscored) for page in theirs
    ]
    for mine, other in zip(ours, theirs, strict=True):
        for score in SCORES:
            expected = getattr(other, score)
            assert getattr(mine, score) == (None if expected is None else pytest.approx(expected, rel=1e-6))


def sandbox(workspace: Path, *, enabled: bool = True) -> Sandbox:
    readable = (workspace / "objects", workspace / "tables", *model_cache_dirs())
    return Sandbox(SandboxConfig(enabled=enabled), readable, ())


def prepared(tmp_path: Path, name: str) -> tuple[Path, Path]:
    fixtures = tmp_path / "fixtures"
    if not fixtures.exists():
        fixtures.mkdir()
        corpus.three_pages_middle_hidden(fixtures / "mixed.pdf")
        corpus.scanned_pdf(fixtures / "scan.pdf")
    inbox = tmp_path / name / "inbox"
    inbox.mkdir(parents=True)
    for fixture in fixtures.iterdir():
        shutil.copyfile(fixture, inbox / fixture.name)
    workspace = new_workspace(tmp_path / name / "ws")
    ingest(workspace, inbox)
    return workspace, inbox


def run(workspace: Path, live: Sandbox | None, *stages: Stage) -> None:
    report = Runner(workspace, stages, CONFIG.runner, collect_fingerprint({}), sandbox=live).run()
    assert report.exit_code == 0, TableStore(workspace).rows("ledger", LedgerRow)


def spine(workspace: Path, live: Sandbox | None) -> None:
    run(
        workspace,
        live,
        ProfileStage(CONFIG.profile),
        ScreenStage(ScreenConfig(sample_rate=0.0)),
        ParseStage(ParseConfig()),
    )


def rows_by_route(workspace: Path, doc: str) -> dict[str, ParseRow]:
    return {row.route: row for row in TableStore(workspace).rows("parses", ParseRow) if row.doc_sha256 == doc}


def page_ids(workspace: Path) -> list[str]:
    return sorted(row.id for row in TableStore(workspace).rows("pages", PageRow))


def screen_ids(workspace: Path) -> list[str]:
    return sorted(row.id for row in TableStore(workspace).rows("screens", ScreenRow))


def test_the_sandboxed_spine_writes_what_the_inline_spine_writes(tmp_path: Path) -> None:
    confined, inbox = prepared(tmp_path, "confined")
    with sandbox(confined) as live:
        spine(confined, live)
    unconfined, _ = prepared(tmp_path, "unconfined")
    spine(unconfined, None)
    for name in ("mixed.pdf", "scan.pdf"):
        doc = sha256_file(inbox / name)
        ours, theirs = rows_by_route(confined, doc), rows_by_route(unconfined, doc)
        assert set(ours) == set(theirs)
        for route in ours:
            assert ours[route].docling_json == theirs[route].docling_json, f"{name} {route}"
            assert_same_pages(ours[route].page_summaries, theirs[route].page_summaries)
            assert (ours[route].status, ours[route].errors) == (theirs[route].status, theirs[route].errors)
    assert page_ids(confined) == page_ids(unconfined)
    assert screen_ids(confined) == screen_ids(unconfined)
    assert screen_ids(confined), "the hidden page was screened"


def test_catalog_reads_the_original_inside_the_sandbox(tmp_path: Path) -> None:
    workspace, _ = prepared(tmp_path, "catalog")
    with sandbox(workspace) as live:
        spine(workspace, live)
        run(workspace, None, inline(FlattenStage()), inline(ComposeStage(CONFIG.compose)))
        run(workspace, live, CatalogStage(CONFIG.catalog))
    catalog = TableStore(workspace).rows("catalog", CatalogRow)
    assert len(catalog) == 2
    assert all(not row.errors for row in catalog)


def test_the_doctor_probe_passes_under_the_profile_and_fails_without_it(tmp_path: Path) -> None:
    root = new_workspace(tmp_path / "ws")
    with sandbox(root) as live:
        ok, detail = sandbox_check(live)
    assert ok, detail
    assert sandbox_check(sandbox(root, enabled=False)) == (False, "disabled: documents are parsed unconfined")
