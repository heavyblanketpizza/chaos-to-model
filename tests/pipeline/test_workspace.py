import importlib.machinery
import importlib.util
import re
import shutil
import sys
import types
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest

from chaos_to_model import (
    AcquisitionMethod,
    CreatorKind,
    CreatorName,
    CreatorRole,
    MetadataField,
    Rights,
    RightsStatus,
    SensitivityLevel,
    Workspace,
    WriteResult,
)
from chaos_to_model.adapters.embedding_server import Embedding
from chaos_to_model.adapters.pdfmeta import read_back
from chaos_to_model.config import load_config
from chaos_to_model.core.digest import sha256_file
from chaos_to_model.core.errors import ConfigError, WorkspaceError
from chaos_to_model.metadata_ops import describe_window
from chaos_to_model.pipeline.seatbelt import endpoint_of
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import (
    Annotations,
    Candidate,
    HeadRow,
    LedgerRow,
    MetadataDecisionRow,
    PageSummary,
    make_event,
)
from chaos_to_model.store.tables import TableStore
from chaos_to_model.workspace import Check, embedding_server
from tests import corpus, factories, figures
from tests.curation import Seed, seed_workspace
from tests.describing import (
    BOOK,
    BOOK_RECORD,
    DOWN,
    MODEL,
    calling,
    close_services,
    configure,
    copy_library,
    scripted,
    searxng,
    seed_library,
)
from tests.factories import DOC, NOW
from tests.stub_chat import stub_chat
from tests.stub_web import stub_web


@pytest.fixture
def inbox(tmp_path: Path) -> Path:
    folder = tmp_path / "Downloads"
    folder.mkdir()
    corpus.born_digital_pdf(folder / "prose.pdf", pages=[["One."], ["Two."]])
    corpus.write(folder / "empty.pdf", b"")
    corpus.epub(folder / "book.epub")
    return folder


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    return Workspace.init(tmp_path / "library")


@pytest.fixture
def doc(workspace: Workspace, inbox: Path) -> str:
    workspace.ingest([inbox])
    return sha256_file(inbox / "prose.pdf")


@pytest.fixture
def offline(tmp_path: Path) -> Path:
    root = tmp_path / "lib"
    Workspace.init(root)
    close_services(root)
    return root


def doctor(root: Path) -> dict[str, Check]:
    return {check.name: check for check in Workspace.open(root).doctor()}


def test_init_creates_layout_tables_and_an_empty_inbox(workspace: Workspace) -> None:
    assert (workspace.root / "c2m.toml").is_file()
    assert (workspace.root / "tables" / "documents.lance").is_dir()
    assert workspace.sql("select count(*) from current_documents").fetchone() == (0,)
    assert workspace.inbox == workspace.root / "raw"
    assert workspace.inbox.is_dir()
    assert not any(workspace.inbox.iterdir())


def test_run_ingests_whatever_is_in_the_inbox(workspace: Workspace) -> None:
    corpus.epub(workspace.inbox / "book.epub")
    assert workspace.status(outstanding=True).outstanding["ingest"] == 1
    assert workspace.run(until="ingest").exit_code == 0
    assert workspace.status().documents == 1
    assert workspace.status(outstanding=True).outstanding["ingest"] == 0


def test_a_bare_ingest_reads_the_inbox(workspace: Workspace) -> None:
    corpus.epub(workspace.inbox / "book.epub")
    assert workspace.ingest().exit_code == 0
    assert workspace.status().documents == 1


def test_the_inbox_can_be_a_folder_elsewhere(workspace: Workspace, inbox: Path) -> None:
    config = workspace.root / "c2m.toml"
    config.write_text(config.read_text().replace('inbox = "raw"', f'inbox = "{inbox}"'))
    elsewhere = Workspace.open(workspace.root)
    assert elsewhere.inbox == inbox
    assert elsewhere.run(until="ingest").exit_code == 0
    assert elsewhere.status().documents == 3


def test_without_an_inbox_run_still_runs_and_a_bare_ingest_says_why(workspace: Workspace) -> None:
    workspace.inbox.rmdir()
    assert workspace.run(until="ingest").exit_code == 0
    with pytest.raises(ConfigError, match="nothing to ingest"):
        workspace.ingest()


def test_init_twice_fails(workspace: Workspace) -> None:
    with pytest.raises(WorkspaceError, match="already"):
        Workspace.init(workspace.root)


def test_open_requires_a_workspace(tmp_path: Path) -> None:
    with pytest.raises(WorkspaceError, match="not a c2m workspace"):
        Workspace.open(tmp_path)


def test_find_walks_up(workspace: Workspace) -> None:
    deep = workspace.root / "notes" / "drafts"
    deep.mkdir(parents=True)
    assert Workspace.find(deep).root == workspace.root
    with pytest.raises(WorkspaceError, match="no c2m workspace"):
        Workspace.find(workspace.root.parent)


def test_ingest_and_status(workspace: Workspace, inbox: Path) -> None:
    report = workspace.ingest([inbox])
    assert report.exit_code == 0
    status = workspace.status()
    assert (status.documents, status.accepted) == (3, 2)
    assert status.quarantined == {"empty": 1}
    ingest = next(stage for stage in status.stages if stage.name == "ingest")
    assert (ingest.ok, ingest.failed) == (3, 0)


def test_ingest_missing_path(workspace: Workspace, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="nothing to ingest"):
        workspace.ingest([tmp_path / "absent"])


def test_status_invariant_and_throughput(workspace: Workspace, inbox: Path) -> None:
    workspace.ingest([inbox])
    workspace.run(until="profile")
    status = workspace.status(outstanding=True)
    assert status.outstanding["profile"] == 0
    profile = [entry for entry in status.throughput if entry.stage == "profile"]
    assert profile
    assert profile[0].pages == 2
    assert profile[0].pages_per_hour > 0


def test_set_rights_requires_evidence(workspace: Workspace, doc: str) -> None:
    with pytest.raises(ConfigError, match="requires evidence"):
        workspace.set_rights(doc, Rights(status=RightsStatus.LICENSED))


def test_set_rights_appends_and_wins(workspace: Workspace, doc: str) -> None:
    bought = Rights(
        status=RightsStatus.UNKNOWN,
        jurisdiction="KR",
        acquisition_method=AcquisitionMethod.PURCHASE,
        acquisition="bookshop",
        evidence="receipt:7",
    )
    workspace.set_rights(doc, bought)
    row = workspace.sql(
        "select status, jurisdiction, acquisition_method, acquisition, evidence from current_rights "
        "where doc_sha256 = ?",
        [doc],
    ).fetchone()
    assert row == ("unknown", "KR", "purchase", "bookshop", "receipt:7")


def test_decisions_on_an_unknown_document_are_refused(workspace: Workspace) -> None:
    with pytest.raises(ConfigError, match="no document"):
        workspace.set_rights("0" * 64, Rights(status=RightsStatus.UNKNOWN))
    with pytest.raises(ConfigError, match="no document"):
        workspace.set_sensitivity(DOC, SensitivityLevel.PUBLIC, note="test numbers only")


def _document(workspace: Workspace) -> None:
    TableStore(workspace.root).insert_if_absent("documents", [factories.document_row()])
    TableStore(workspace.root).upsert_heads(
        [HeadRow(entity="document", key=DOC, producer=factories.PRODUCER, run_id="r", updated_at=NOW)]
    )


def _queued_review(workspace: Workspace) -> str:
    _document(workspace)
    tables = TableStore(workspace.root)
    main = factories.parse_row(producer="1" * 64)
    tables.insert_if_absent("parses", [main])
    tables.insert_if_absent("pages", [factories.page_row(1, producer="1" * 64)])
    queued = factories.resolution_row(selected_parse_id="v" * 64, producer="2" * 64)
    candidates = (
        Candidate(reader="base", parse_id=main.id),
        Candidate(reader="paddleocr-vl", parse_id="v" * 64),
    )
    resolution = queued.model_copy(
        update={"needs_review": True, "method": "review", "candidates": candidates}
    )
    tables.insert_if_absent("resolutions", [resolution])
    tables.upsert_heads(
        [
            HeadRow(entity=entity, key=key, producer=producer, run_id="r", updated_at=NOW)
            for entity, key, producer in (
                ("parse", DOC, "1" * 64),
                ("pages", DOC, "1" * 64),
                ("resolution", f"{DOC}:1", "2" * 64),
            )
        ]
    )
    return main.id


def test_review_resolve_changes_selection(workspace: Workspace) -> None:
    base_id = _queued_review(workspace)
    [item] = workspace.review_queue()
    assert (item.doc_sha256, item.page_no, item.readers) == (DOC, 1, ("base", "paddleocr-vl"))
    workspace.resolve_review(DOC, 1, "base", note="the scan is fine")
    assert workspace.review_queue() == []
    assert workspace.sql("select parse_id, selected_by from page_selection").fetchone() == (base_id, "review")


def test_resolve_review_rejects_unknown_reader(workspace: Workspace) -> None:
    _queued_review(workspace)
    with pytest.raises(ConfigError, match="glm-ocr"):
        workspace.resolve_review(DOC, 1, "glm-ocr")


def test_resolve_review_without_resolution(workspace: Workspace) -> None:
    _document(workspace)
    with pytest.raises(ConfigError, match="no resolution"):
        workspace.resolve_review(DOC[:8], 9, "base")


def test_show_resolves_document(workspace: Workspace, inbox: Path, doc: str) -> None:
    shown = workspace.show(doc)
    assert shown.table == "documents"
    assert shown.row["media_type"] == "pdf"
    assert shown.paths == (str((inbox / "prose.pdf").resolve()),)
    assert shown.rights is not None
    assert shown.rights["status"] == "unknown"
    assert [step["op"] for step in shown.steps] == ["ingest"]


def test_show_any_row_by_id(workspace: Workspace, inbox: Path) -> None:
    workspace.ingest([inbox])
    workspace.run(until="profile")
    [(page_id,)] = workspace.sql("select id from current_pages order by page_no limit 1").fetchall()
    shown = workspace.show(str(page_id))
    assert shown.table == "pages"
    assert [step["op"] for step in shown.steps] == ["ingest", "profile"]


def test_show_unknown(workspace: Workspace) -> None:
    with pytest.raises(WorkspaceError, match="no row"):
        workspace.show("f" * 64)


def test_doctor_reports_unreachable_readers_and_marks_the_describe_checks_optional(offline: Path) -> None:
    checks = doctor(offline)
    assert checks["reader paddleocr-vl"].ok is False
    assert "127.0.0.1:9" in checks["reader paddleocr-vl"].detail
    assert "sidecar/serve.sh paddleocr-vl" in checks["reader paddleocr-vl"].detail
    assert checks["tables"].ok
    assert checks["apple vision" if sys.platform == "darwin" else "ocr"].ok
    expected_gen_hint = (
        "mlx_lm.server --model"
        if sys.platform == "darwin"
        else "uv run python -m scripts.serve_model run --role generator"
    )
    expected_judge_hint = (
        "sidecar/serve.sh judge"
        if sys.platform == "darwin"
        else "uv run python -m scripts.serve_model run --role judge"
    )
    assert expected_gen_hint in checks["generator"].detail
    assert expected_judge_hint in checks["judge"].detail
    for name in ("describe model (optional)", "search (optional)"):
        assert (checks[name].ok, checks[name].optional) == (False, True)
    assert "sidecar/search.sh" in checks["search (optional)"].detail
    assert not checks["macos" if sys.platform == "darwin" else "linux"].optional


def test_doctor_accepts_a_stopped_reader_that_escalate_serves(offline: Path) -> None:
    (offline / "serve-reader.sh").write_text("#!/bin/sh\n")
    (offline / "serve-reader.sh").chmod(0o755)
    text = (
        (offline / "c2m.toml")
        .read_text()
        .replace('kind = "layout"', 'kind = "layout"\nserve = ["./serve-reader.sh", "paddleocr-vl"]')
        .replace(
            'prompt = "Text Recognition:"', 'prompt = "Text Recognition:"\nserve = ["no-such-command-c2m"]'
        )
    )
    (offline / "c2m.toml").write_text(text)
    checks = doctor(offline)
    assert checks["reader paddleocr-vl"].ok
    assert "escalate starts it" in checks["reader paddleocr-vl"].detail
    assert checks["reader glm-ocr"].ok is False
    assert "no-such-command-c2m" in checks["reader glm-ocr"].detail


def test_doctor_checks_the_figures_describer_while_figures_are_on(offline: Path) -> None:
    text = (offline / "c2m.toml").read_text()
    describer = doctor(offline)["figures describer"]
    assert (describer.ok, describer.optional) == (False, True)
    assert "127.0.0.1:9" in describer.detail
    assert "sidecar/serve.sh describer" in describer.detail
    on = text.replace('enabled = false\nreader = "paddleocr-vl"', 'enabled = true\nreader = "paddleocr-vl"')
    (offline / "c2m.toml").write_text(on)
    describer = doctor(offline)["figures describer"]
    assert (describer.ok, describer.optional) == (False, False)


def test_doctor_checks_the_span_checker_only_while_it_is_on(offline: Path) -> None:
    assert "span checker" not in doctor(offline)
    text = (offline / "c2m.toml").read_text()
    (offline / "c2m.toml").write_text(re.sub(r"(\[spans\][^\n]*\nenabled = )false", r"\1true", text))
    checker = doctor(offline)["span checker"]
    assert (checker.ok, checker.optional) == (False, False)
    assert "127.0.0.1:9" in checker.detail


def test_doctor_checks_each_generator_role_a_table_names(offline: Path) -> None:
    assert "deep generator" not in doctor(offline)
    text = (offline / "c2m.toml").read_text()
    (offline / "c2m.toml").write_text(f'{text}\n[generators.deep]\nbase_url = "http://127.0.0.1:9/v1"\n')
    deep = doctor(offline)["deep generator"]
    assert (deep.ok, deep.optional) == (False, False)
    assert "127.0.0.1:9" in deep.detail


def test_doctor_accepts_a_stopped_describer_that_the_figures_stage_serves(offline: Path) -> None:
    (offline / "serve-describer.sh").write_text("#!/bin/sh\n")
    (offline / "serve-describer.sh").chmod(0o755)
    text = (
        (offline / "c2m.toml")
        .read_text()
        .replace('# serve = ["sidecar/serve.sh", "describer"]', 'serve = ["./serve-describer.sh"]')
    )
    (offline / "c2m.toml").write_text(text)
    describer = doctor(offline)["figures describer"]
    assert describer.ok
    assert "the figures stage starts it" in describer.detail


_SIDECAR_SERVE = {
    "generator": '# serve = ["sidecar/serve.sh", "teacher"]',
    "judge": '# serve = ["sidecar/serve.sh", "judge"]',
}


def serving(root: Path, generator: str, judge: str = _SIDECAR_SERVE["judge"]) -> None:
    text = (root / "c2m.toml").read_text()
    assert text.count(_SIDECAR_SERVE["generator"]) == text.count(_SIDECAR_SERVE["judge"]) == 1
    (root / "c2m.toml").write_text(
        text.replace(_SIDECAR_SERVE["generator"], generator).replace(_SIDECAR_SERVE["judge"], judge)
    )


def test_doctor_accepts_a_stopped_generator_that_its_stages_serve_and_names_a_missing_command(
    offline: Path,
) -> None:
    (offline / "serve-model.sh").write_text("#!/bin/sh\n")
    (offline / "serve-model.sh").chmod(0o755)
    serving(offline, 'serve = ["./serve-model.sh"]', 'serve = ["no-such-command-c2m"]')
    checks = doctor(offline)
    assert checks["generator"].ok
    assert (
        "the stage that needs it starts it (./serve-model.sh) when it has work" in checks["generator"].detail
    )
    assert checks["judge"].ok is False
    assert "no-such-command-c2m" in checks["judge"].detail


def test_a_model_stage_with_no_work_needs_no_model_and_starts_none(offline: Path) -> None:
    assert Workspace.open(offline).vet().exit_code == 0
    serving(offline, 'serve = ["no-such-command-c2m"]')
    workspace = Workspace.open(offline)
    assert (workspace.vet().exit_code, workspace.judge().exit_code, workspace.label_quality().exit_code) == (
        0,
        0,
        0,
    )
    assert not (offline / "logs").exists(), (
        "no pairs to vet or judge and no chunks to label, so nothing started"
    )


@pytest.mark.darwin
def test_sandboxed_workers_may_reach_the_describer(tmp_path: Path) -> None:
    root = tmp_path / "lib"
    Workspace.init(root)
    default_sandbox = Workspace.open(root)._sandbox(())  # pyright: ignore[reportPrivateUsage]
    assert endpoint_of("http://127.0.0.1:8003/v1") not in default_sandbox._endpoints  # pyright: ignore[reportPrivateUsage]
    config = root / "c2m.toml"
    config.write_text(
        config.read_text().replace(
            'enabled = false\nreader = "paddleocr-vl"', 'enabled = true\nreader = "paddleocr-vl"'
        )
    )
    sandbox = Workspace.open(root)._sandbox(())  # pyright: ignore[reportPrivateUsage]
    endpoints = sandbox._endpoints  # pyright: ignore[reportPrivateUsage]
    assert endpoint_of("http://127.0.0.1:8003/v1") in endpoints


def test_expand_document_prefix(workspace: Workspace, doc: str) -> None:
    assert workspace.expand(doc[:10]) == doc
    assert workspace.expand(doc) == doc
    with pytest.raises(ConfigError, match="no document"):
        workspace.expand("ffff0000")
    with pytest.raises(ConfigError, match="at least 6"):
        workspace.expand("ab")


def test_a_workspace_never_ingests_itself_but_its_inbox(inbox: Path) -> None:
    workspace = Workspace.init(inbox / "library")
    corpus.write(workspace.inbox / "note.md", "# A note\n\nDropped in the inbox.\n")
    report = workspace.ingest([inbox])
    assert report.exit_code == 0
    paths = [Path(path) for (path,) in workspace.sql("select path from t_files").fetchall()]
    assert [path for path in paths if path.is_relative_to(workspace.root)] == [workspace.inbox / "note.md"]
    assert workspace.status().documents == 4


def test_open_upgrades_an_older_workspace(workspace: Workspace) -> None:
    store = TableStore(workspace.root)
    store.insert_if_absent("documents", [factories.document_row()])
    for name in ("compositions", "blocks", "exports"):
        shutil.rmtree(store.path(name))
    reopened = Workspace.open(workspace.root)
    assert reopened.sql("select count(*) from t_blocks").fetchone() == (0,)
    assert reopened.sql("select count(*) from t_documents").fetchone() == (1,)


def test_set_sensitivity_needs_a_note(workspace: Workspace) -> None:
    _document(workspace)
    with pytest.raises(ConfigError, match="note"):
        workspace.set_sensitivity(DOC, SensitivityLevel.PUBLIC, note="  ")


def test_corpus_of_an_empty_workspace(workspace: Workspace) -> None:
    report = workspace.corpus()
    assert (report.documents, report.works, report.chars, report.boilerplate_share) == (0, 0, 0, 0.0)
    assert report.chars_per_work == (0, 0)


AUTHOR = CreatorName(name="김가람", kind=CreatorKind.PERSON, role=CreatorRole.AUTHOR)
DESCRIBES = (calling("web_search", {"query": "홍계월전 김가람"}), calling("submit", BOOK_RECORD))


@pytest.fixture(scope="module")
def book_template(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    root = tmp_path_factory.mktemp("metadata") / "library"
    return root, seed_library(root)[BOOK]


@pytest.fixture
def books(book_template: tuple[Path, str], tmp_path: Path) -> tuple[Path, str]:
    template, book = book_template
    root = tmp_path / "books"
    copy_library(template, root)
    configure(root, f"{DOWN}/v1")
    return root, book


def inbox_book(root: Path) -> Path:
    return (root / "inbox" / BOOK).resolve()


def test_describe_end_to_end_with_stubs(books: tuple[Path, str]) -> None:
    root, book = books
    path = inbox_book(root)
    with stub_web({}) as site:
        site.routes["/search"] = searxng(
            (f"{site.base_url}/book", "홍계월전 | 가상출판", "작자 미상 고전소설")
        )
        with stub_chat(scripted(*DESCRIBES), models=(MODEL,)) as chat:
            configure(root, chat.base_url, site.base_url)
            workspace = Workspace.open(root)
            report = workspace.describe(argv=("c2m", "metadata", "describe"))
            again = workspace.describe()
    assert report.exit_code == 0, report
    [stage] = report.run.stages
    assert (stage.name, stage.executed, stage.failed) == ("describe", 1, 0)
    assert report.writes == (WriteResult(book, str(path), "written", None),)
    original = ObjectStore(root).path_of(book).read_bytes()
    written = path.read_bytes()
    assert written.startswith(original)
    assert len(written) > len(original)
    found = read_back(path)
    assert (found.title, found.author, found.xmp_title) == ("홍계월전", "김가람", "홍계월전")
    editions = workspace.sql(
        "select edition_sha256 from t_files where path = ? and edition_sha256 is not null", [str(path)]
    ).fetchall()
    assert editions == [(sha256_file(path),)], "the written file was ingested as an edition of the book"
    assert [stage.executed for stage in again.run.stages] == [0]
    assert again.writes == (), "a document not described in this run is not written"
    metadata = workspace.metadata(book[:10])
    assert (metadata.title, metadata.title_source) == ("홍계월전", "model")
    assert (metadata.creators, metadata.creators_source) == ((AUTHOR,), "model")
    assert (metadata.issued, metadata.described_by) == ("2021-03-15", f"{MODEL}@unpinned")
    shown = workspace.show(book).metadata
    assert shown is not None
    assert shown.web == ("search 홍계월전 김가람",), "show says what left the machine"


def test_set_metadata_validates_and_writes(books: tuple[Path, str]) -> None:
    root, book = books
    workspace = Workspace.open(root)
    path = inbox_book(root)
    translator = CreatorName(name="Jane  Doe", kind=CreatorKind.PERSON, role=CreatorRole.TRANSLATOR)
    [result] = workspace.set_metadata(
        book[:8],
        title=" 홍계월전 ",
        creators=[AUTHOR, translator],
        issued="2021-03",
        clear=[MetadataField.PUBLISHER],
        note="read from the colophon",
        decided_by="tester",
    )
    assert (result.path, result.outcome) == (str(path), "written")
    found = read_back(path)
    assert (found.title, found.author) == ("홍계월전", "김가람")
    [decision] = TableStore(root).rows("metadata_decisions", MetadataDecisionRow)
    assert (decision.doc_sha256, decision.title, decision.issued) == (book, "홍계월전", "2021-03")
    assert [creator.name for creator in decision.creators or ()] == ["김가람", "Jane Doe"]
    assert (decision.cleared, decision.decided_by) == ((MetadataField.PUBLISHER,), "tester")
    metadata = workspace.metadata(book)
    assert (metadata.title_source, metadata.publisher, metadata.publisher_source) == ("human", None, "human")
    decide = partial(workspace.set_metadata, book, note="a note")
    refusals: list[tuple[str, Callable[[], object]]] = [
        ("title: the title ends in a file extension", lambda: decide(title="보고서.hwp")),
        ("issued: '2024-13' is not", lambda: decide(issued="2024-13")),
        ("publisher: holds personal data", lambda: decide(publisher="문의 010-1234-5678")),
        ("nothing to decide", decide),
    ]
    for message, refused in refusals:
        with pytest.raises(ConfigError, match=message):
            refused()
    assert len(TableStore(root).rows("metadata_decisions", MetadataDecisionRow)) == 1


@pytest.mark.linux
def test_doctor_checks_linux_its_gpu_and_the_engines_that_stand_in_for_apples(tmp_path: Path) -> None:
    checks = {check.name: check for check in Workspace.init(tmp_path / "library").doctor()}
    assert checks["linux"].ok
    assert checks["ocr"].ok, checks["ocr"].detail
    assert "RapidOCR" in checks["ocr"].detail
    assert checks["language"].ok, checks["language"].detail
    assert checks["cuda"].optional
    assert checks["mlx"].optional
    assert "macos" not in checks
    assert not checks["sandbox"].ok
    assert "--no-sandbox" in checks["sandbox"].detail or "disabled" in checks["sandbox"].detail


def test_deck_row_ids_unknown_table_and_first_browse_row_id(workspace: Workspace, inbox: Path) -> None:
    assert workspace.first_browse_row_id() is None
    assert workspace.deck_row_ids("nonexistent_table") == ()
    assert workspace.deck_row_ids("synthetic_texts") == ()
    workspace.ingest([inbox])
    first = workspace.first_browse_row_id()
    assert first is not None
    assert first in workspace.deck_row_ids("documents")


def test_status_populates_failure_details_from_ledger(workspace: Workspace) -> None:
    tables = TableStore(workspace.root)
    row = make_event(
        LedgerRow,
        stage="figures",
        unit_key="u1",
        cache_key="c1",
        run_id="r1",
        status="failed",
        error_code="describer_down",
        error_message="connection refused\non :8003",
        traceback_sha256=None,
        retryable=True,
        started_at=NOW,
        duration_s=0.1,
        pages=None,
        label=None,
        heads=(),
    )
    tables.insert_if_absent("ledger", [row])
    snapshot = workspace.status()
    assert snapshot.failures == {"figures:describer_down": 1}
    assert snapshot.failure_details == {"figures:describer_down": "connection refused on :8003"}


def test_doctor_linux_start_hint_uses_serve_model_roles_and_sidecar(
    offline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    checks = doctor(offline)
    gen_detail = checks["generator"].detail
    judge_detail = checks["judge"].detail
    assert f"uv run python -m scripts.serve_model run --role generator --workspace {offline}" in gen_detail
    assert '--then "uv run c2m synthesize"' in gen_detail
    assert "c2m.linux.toml" in gen_detail
    assert "sidecar/serve.sh teacher" in gen_detail
    assert f"uv run python -m scripts.serve_model run --role judge --workspace {offline}" in judge_detail
    assert '--then "uv run c2m judge"' in judge_detail
    assert "c2m.linux.toml" in judge_detail
    assert "sidecar/serve.sh judge" in judge_detail


def test_doctor_linux_parity_exits_zero_with_overlay_and_fails_when_sandbox_forced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = Path(__file__).resolve().parents[2]
    root = tmp_path / "linux_ws"
    root.mkdir()
    (root / "c2m.toml").write_text("", encoding="utf-8")
    shutil.copyfile(repo / "sidecar" / "c2m.linux.toml", root / "c2m.linux.toml")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("chaos_to_model.workspace.load_config", load_config)
    monkeypatch.setattr(
        "chaos_to_model.workspace._linux_checks",
        lambda: [Check("linux", ok=True, detail="Linux test"), Check("ocr", ok=True, detail="RapidOCR")],
    )
    with stub_chat(lambda _: {"content": "ok"}, models=("Qwen/Qwen4-35B-A3B-FP8",)) as chat:
        (root / "c2m.toml").write_text(
            f'[generator]\nbase_url = "{chat.base_url}"\n',
            encoding="utf-8",
        )
        checks = doctor(root)
    assert checks["sandbox"].ok is False
    assert checks["sandbox"].optional is True
    assert "proxy student family" not in checks
    assert checks["figures describer"].optional is True
    assert all(check.ok or check.optional for check in checks.values()), [
        (c.name, c.detail) for c in checks.values() if not c.ok and not c.optional
    ]

    (root / "c2m.linux.toml").write_text(
        (root / "c2m.linux.toml").read_text(encoding="utf-8").replace("enabled = false", "enabled = true", 1),
        encoding="utf-8",
    )
    forced = doctor(root)
    assert forced["sandbox"].ok is False
    assert forced["sandbox"].optional is False


def test_doctor_and_hints_cover_vision_embeddings_vlm_resolved_paths_and_busy_port(
    offline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        "chaos_to_model.workspace._macos_checks",
        lambda: [Check("macos", ok=True, detail="macOS test")],
    )
    real_find_spec = importlib.util.find_spec

    def _find_spec(name: str, package: str | None = None) -> importlib.machinery.ModuleSpec | None:
        return None if name == "mlx_vlm" else real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _find_spec)
    checks = doctor(offline)
    assert "uv sync --frozen --extra vlm" in checks["mlx-vlm"].detail
    match = re.search(r"`([^`]+) paddleocr-vl`", checks["reader paddleocr-vl"].detail)
    assert match is not None
    assert Path(match.group(1)).is_file()
    search_match = re.search(r"start it with ([^\s]+)", checks["search (optional)"].detail)
    assert search_match is not None
    assert Path(search_match.group(1)).is_file()

    with stub_chat(lambda _: {"content": "ok"}, models=("other/model",)) as busy:
        ws = Workspace.open(offline)
        cfg = ws.config.describe.model_copy(update={"base_url": busy.base_url, "model": "other/model"})
        with pytest.raises(ConfigError, match=r"sidecar/search\.sh") as err:
            describe_window(cfg, root=offline)
        desc_match = re.search(r"run ([^,]+), or set", str(err.value))
        assert desc_match is not None
        assert Path(desc_match.group(1)).is_file()

        busy_judge = ws.config.judge.model_copy(update={"base_url": busy.base_url})
        with pytest.raises(ConfigError, match="another model is already serving") as judge_err:
            ws._ready(busy_judge, "the judge", "[judge]")  # pyright: ignore[reportPrivateUsage]
        assert "stop it first" in str(judge_err.value)
        assert "configure serve on both roles" in str(judge_err.value)

    text = (offline / "c2m.toml").read_text(encoding="utf-8")
    head, marker, tail = text.partition("[decontamination.embedding]")
    assert marker
    vision_toml = (
        head
        + "\n[recipes.interleaved_qa]\nkind = 'interleaved_qa'\n\n"
        + marker
        + tail.replace("enabled = false", "enabled = true", 1)
    )
    (offline / "c2m.toml").write_text(vision_toml, encoding="utf-8")
    vision_checks = doctor(offline)
    gen_detail = vision_checks["generator"].detail
    assert "sidecar/serve.sh teacher" in gen_detail
    assert "mlx_lm.server" not in gen_detail
    teacher_match = re.search(r"`([^`]+) teacher`", gen_detail)
    assert teacher_match is not None
    assert Path(teacher_match.group(1)).is_file()
    assert "c2m serve-embeddings" in vision_checks["decontamination embedding"].detail

    serving(offline, 'serve = ["mlx_lm.server", "--model", "mlx-community/gemma-4-26B-A4B-it-qat-4bit"]')
    warned = doctor(offline)
    assert "generator vision" in warned
    assert warned["generator vision"].ok is False
    assert warned["generator vision"].optional is True
    assert "sidecar/serve.sh teacher" in warned["generator vision"].detail


def test_embedding_server_uses_mlx_backend_check_for_linux_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FakeEmbedder:
        revision = "0" * 40

        def __call__(self, text: str) -> Embedding:
            return Embedding(vector=[float(len(text))], tokens=1)

    def _load_embedder(_model: str, _rev: str | None) -> _FakeEmbedder:
        return _FakeEmbedder()

    fake = types.ModuleType("chaos_to_model.adapters.mlx_embedding")
    fake.load_embedder = _load_embedder  # pyright: ignore[reportAttributeAccessIssue]
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    monkeypatch.setattr(sys, "platform", "linux")

    ws = Workspace.init(tmp_path / "emb")
    cfg = ws.config.decontamination.embedding.model_copy(update={"base_url": "http://127.0.0.1:0/v1"})

    monkeypatch.setattr(
        "chaos_to_model.adapters.accelerators.mlx_backend",
        lambda: (True, "mlx 0.32.4 on Device(gpu, 0)"),
    )
    with embedding_server(cfg) as server:
        assert server.model == cfg.model

    monkeypatch.setattr(
        "chaos_to_model.adapters.accelerators.mlx_backend",
        lambda: (False, "MLX is not installed; `uv sync --extra cuda` on a GPU, `--extra cpu` without one"),
    )
    with pytest.raises(ConfigError, match=r"--extra cuda.*--extra cpu"):
        embedding_server(cfg)


def test_run_preflights_escalate_and_figures_before_launching_workers(tmp_path: Path) -> None:
    root = tmp_path / "escalate_ws"
    Workspace.init(root)
    close_services(root)
    tables = TableStore(root)
    tables.insert_if_absent("documents", [factories.document_row()])
    page = factories.page_row(1, producer="1" * 64).model_copy(
        update={"flags": ("scanned",), "route": "standard_force_ocr"}
    )
    summary = PageSummary(
        page_no=1,
        char_count=100,
        has_table=True,
        has_formula=False,
        layout_score=0.9,
        ocr_score=0.95,
        dominant_script="Latin",
    )
    parse = factories.parse_row(route="standard_force_ocr", producer="1" * 64).model_copy(
        update={"page_summaries": (summary,)}
    )
    tables.insert_if_absent("pages", [page])
    tables.insert_if_absent("parses", [parse])
    tables.upsert_heads(
        [
            HeadRow(entity="document", key=DOC, producer=factories.PRODUCER, run_id="r", updated_at=NOW),
            HeadRow(entity="pages", key=DOC, producer="1" * 64, run_id="r", updated_at=NOW),
            HeadRow(entity="parse", key=DOC, producer="1" * 64, run_id="r", updated_at=NOW),
        ]
    )
    ws = Workspace.open(root, sandbox=False)
    with pytest.raises(ConfigError, match=r"escalate needs reader 'paddleocr-vl'") as esc_err:
        ws.run(only="escalate")
    esc_match = re.search(r"`([^`]+) paddleocr-vl`", str(esc_err.value))
    assert esc_match is not None
    assert Path(esc_match.group(1)).is_file()
    assert tables.rows("ledger", LedgerRow) == []

    esc_cfg = root / "c2m.toml"
    esc_cfg.write_text(
        esc_cfg.read_text(encoding="utf-8").replace(
            '# serve = ["sidecar/serve.sh", "paddleocr-vl"]',
            'serve = ["no-such-reader-cmd"]',
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match=r"no-such-reader-cmd"):
        Workspace.open(root, sandbox=False).run(only="escalate")
    assert tables.rows("ledger", LedgerRow) == []

    fig_root = tmp_path / "figures_ws"
    Workspace.init(fig_root)
    pdf = figures.illustrated_pdf(tmp_path / "a.pdf").read_bytes()
    seed = Seed(
        document=figures.parsed_pages([("picture", figures.ILLUSTRATION, "")]),
        media_type="pdf",
        original=pdf,
        route="standard",
    )
    seed_workspace(fig_root, {"a.pdf": seed})
    close_services(fig_root)
    config_path = fig_root / "c2m.toml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace(
            'enabled = false\nreader = "paddleocr-vl"', 'enabled = true\nreader = "paddleocr-vl"'
        ),
        encoding="utf-8",
    )
    fig_ws = Workspace.open(fig_root, sandbox=False)
    with pytest.raises(ConfigError, match=r"figures needs the figures describer") as fig_err:
        fig_ws.run(only="figures")
    assert "enabled = false" in str(fig_err.value)
    fig_match = re.search(r"`([^`]+) describer`", str(fig_err.value))
    assert fig_match is not None
    assert Path(fig_match.group(1)).is_file()
    assert [row for row in TableStore(fig_root).rows("ledger", LedgerRow) if row.stage == "figures"] == []

    with stub_chat(lambda _: {"content": "{}"}, models=(fig_ws.config.figures.describer.model,)) as chat:
        config_path.write_text(
            config_path.read_text(encoding="utf-8").replace(
                f'base_url = "{DOWN}/v1"  # sidecar/serve.sh describer',
                f'base_url = "{chat.base_url}"  # sidecar/serve.sh describer',
            ),
            encoding="utf-8",
        )
        with pytest.raises(ConfigError, match=r"figures needs reader 'paddleocr-vl'") as reader_err:
            Workspace.open(fig_root, sandbox=False).run(only="figures")
        assert 'reader = ""' in str(reader_err.value)


def test_deck_browse_filters_rejected_qa_pairs_and_quarantined_documents(
    books: tuple[Path, str], inbox: Path, tmp_path: Path
) -> None:
    ws = Workspace.init(tmp_path / "doc_browse")
    ws.ingest([inbox])
    empty_sha = sha256_file(inbox / "empty.pdf")
    prose_sha = sha256_file(inbox / "prose.pdf")
    doc_ids = ws.deck_row_ids("documents")
    assert prose_sha in doc_ids
    assert empty_sha not in doc_ids

    root, book = books
    tables = TableStore(root)
    curated_ws = Workspace.open(root)
    heads = {
        str(entity): str(producer)
        for entity, producer in curated_ws.sql(
            "select entity, producer from t_heads where key = ?", [book]
        ).fetchall()
    }
    ctx_row = factories.context_row(producer="c" * 64, composition=heads["composition"]).model_copy(
        update={
            "doc_sha256": book,
            "annotations": Annotations(
                language=heads["language"], pii=heads["pii"], quality=heads["quality"]
            ),
        }
    )
    rejected = factories.qa_pair_row(context_id=ctx_row.id, producer="a" * 64, accepted=False).model_copy(
        update={"doc_sha256": book, "question": "", "answer": "", "sample": 0}
    )
    accepted = factories.qa_pair_row(context_id=ctx_row.id, producer="a" * 64, accepted=True).model_copy(
        update={"doc_sha256": book, "sample": 1}
    )
    tables.insert_if_absent("contexts", [ctx_row])
    tables.insert_if_absent("qa_pairs", [rejected, accepted])
    tables.upsert_heads(
        [
            HeadRow(entity="contexts", key=f"research:{book}", producer="c" * 64, run_id="r", updated_at=NOW),
            HeadRow(
                entity="synthesis", key=f"qa:{ctx_row.id}", producer="a" * 64, run_id="r", updated_at=NOW
            ),
        ]
    )
    assert curated_ws.deck_row_ids("qa_pairs") == (accepted.id,)
    assert curated_ws.first_browse_row_id() == accepted.id

    junk_dir = tmp_path / "junk"
    junk_dir.mkdir()
    corpus.write(junk_dir / "empty.txt", b"")
    junk_ws = Workspace.init(tmp_path / "junk_ws")
    junk_ws.ingest([junk_dir])
    assert junk_ws.deck_row_ids("documents") == ()
    assert junk_ws.first_browse_row_id() is None


def test_doctor_accepts_sidecar_and_legacy_checkout_serve_from_separate_workspace(
    offline: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("C2M_SIDECAR_DIR", raising=False)
    text = (
        (offline / "c2m.toml")
        .read_text()
        .replace(
            '# serve = ["sidecar/serve.sh", "paddleocr-vl"]', 'serve = ["sidecar/serve.sh", "paddleocr-vl"]'
        )
        .replace(
            '# serve = ["sidecar/serve.sh", "describer"]',
            'serve = ["<checkout>/sidecar/serve.sh", "describer"]',
        )
        .replace('# serve = ["sidecar/serve.sh", "teacher"]', 'serve = ["sidecar/serve.sh", "teacher"]')
        .replace('# serve = ["sidecar/serve.sh", "judge"]', 'serve = ["sidecar/serve.sh", "judge"]')
    )
    (offline / "c2m.toml").write_text(text)
    checks = doctor(offline)
    for name in ("reader paddleocr-vl", "figures describer", "generator", "judge"):
        assert checks[name].ok, f"{name}: {checks[name].detail}"

    repo = Path(__file__).resolve().parents[2]
    shutil.copyfile(repo / "sidecar" / "c2m.linux.toml", offline / "c2m.linux.toml")
    monkeypatch.setattr(sys, "platform", "linux")
    linux_checks = doctor(offline)
    for name in ("reader paddleocr-vl", "reader glm-ocr", "figures describer"):
        assert linux_checks[name].ok, f"{name}: {linux_checks[name].detail}"


def test_init_on_linux_writes_linux_models_and_doctor_warns_not_fails_on_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr("chaos_to_model.workspace.load_config", load_config)
    monkeypatch.setattr(
        "chaos_to_model.workspace._linux_checks", lambda: [Check("linux", ok=True, detail="ok")]
    )
    root = tmp_path / "linux-ws"
    ws = Workspace.init(root)
    assert not (root / "c2m.linux.toml").exists()
    assert ws.config.sandbox.enabled is False
    assert ws.config.generator.model == "Qwen/Qwen4-35B-A3B-FP8"
    assert ws.config.judge.model == "google/gemma-4-26B-A4B-it"
    assert ws.config.readers["glm-ocr"].model == "zai-org/GLM-OCR"

    close_services(root)
    checks = doctor(root)
    assert not checks["sandbox"].ok
    assert checks["sandbox"].optional is True
    assert "disabled" in checks["sandbox"].detail

    (root / "c2m.toml").write_text(
        (root / "c2m.toml").read_text(encoding="utf-8").replace("enabled = false", "enabled = true", 1),
        encoding="utf-8",
    )
    strict_checks = doctor(root)
    assert not strict_checks["sandbox"].ok
    assert strict_checks["sandbox"].optional is False
    assert "--no-sandbox" in strict_checks["sandbox"].detail
