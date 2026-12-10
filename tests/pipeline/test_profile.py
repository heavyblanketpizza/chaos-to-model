from pathlib import Path

import pytest

from chaos_to_model.config import WorkspaceConfig
from chaos_to_model.core.digest import sha256_file
from chaos_to_model.stages.profile import ProfileStage
from chaos_to_model.store.rows import PageRow
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from tests import corpus
from tests.pipeline.helpers import ingest, new_workspace, run


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    corpus.born_digital_pdf(inbox / "two.pdf", pages=[["Page one text."], ["Page two text."]])
    corpus.hidden_text_pdf(inbox / "hidden.pdf")
    corpus.scanned_pdf(inbox / "scan.pdf")
    corpus.png(inbox / "photo.png")
    corpus.epub(inbox / "book.epub")
    corpus.encrypted_pdf(inbox / "locked.pdf")
    root = new_workspace(tmp_path / "ws")
    ingest(root, inbox)
    return root


def by_doc(workspace: Path) -> dict[str, list[PageRow]]:
    pages: dict[str, list[PageRow]] = {}
    for row in sorted(TableStore(workspace).rows("pages", PageRow), key=lambda row: row.page_no):
        pages.setdefault(row.doc_sha256, []).append(row)
    return pages


def test_profiles_paginated_accepted_documents_only(workspace: Path, tmp_path: Path) -> None:
    report = run(workspace, ProfileStage(WorkspaceConfig().profile))
    assert report.stages[0].executed == 4, (
        "two.pdf, hidden.pdf, scan.pdf, photo.png — not the EPUB or locked PDF"
    )
    pages = by_doc(workspace)
    two = pages[sha256_file(tmp_path / "inbox" / "two.pdf")]
    assert [page.page_no for page in two] == [1, 2]
    assert all(page.route == "standard" and page.flags == () for page in two)


def test_routes_and_flags(workspace: Path, tmp_path: Path) -> None:
    run(workspace, ProfileStage(WorkspaceConfig().profile))
    pages = by_doc(workspace)
    [hidden] = pages[sha256_file(tmp_path / "inbox" / "hidden.pdf")]
    assert hidden.route == "standard", "hidden-text signals send a page to the screen, which decides"
    assert set(hidden.flags) == {"hidden_invisible", "hidden_offpage", "hidden_tinyfont"}
    assert "screen" in hidden.route_reason
    [scan] = pages[sha256_file(tmp_path / "inbox" / "scan.pdf")]
    assert (scan.route, scan.flags) == ("standard", ("scanned",))
    [photo] = pages[sha256_file(tmp_path / "inbox" / "photo.png")]
    assert photo.flags == ("scanned",)


def test_lineage_points_at_the_page(workspace: Path) -> None:
    run(workspace, ProfileStage(WorkspaceConfig().profile))
    for rows in by_doc(workspace).values():
        for row in rows:
            [source] = row.lineage.sources
            assert (source.doc_sha256, source.page) == (row.doc_sha256, row.page_no)
            assert source.bbox_precision == "page"
            assert [step.op for step in row.lineage.steps] == ["ingest", "profile"]


def test_current_pages_view_and_rerun(workspace: Path) -> None:
    run(workspace, ProfileStage(WorkspaceConfig().profile))
    assert connect(TableStore(workspace)).execute("select count(*) from current_pages").fetchone() == (5,)
    assert run(workspace, ProfileStage(WorkspaceConfig().profile)).stages[0].executed == 0
