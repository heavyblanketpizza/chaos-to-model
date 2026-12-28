from collections.abc import Sequence
from pathlib import Path

import pytest

from chaos_to_model.adapters.docling import Conversion, DoclingAdapter
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.config import ParseConfig, ScreenConfig, WorkspaceConfig
from chaos_to_model.core.digest import sha256_file
from chaos_to_model.core.errors import ParseError
from chaos_to_model.stages.flatten import page_texts
from chaos_to_model.stages.parse import ParseStage
from chaos_to_model.stages.profile import ProfileStage
from chaos_to_model.stages.screen import ScreenStage
from chaos_to_model.store.rows import EventRow, LedgerRow, ObjectRow, PageRange, ParseRow
from chaos_to_model.store.tables import TableName, TableStore
from tests import corpus
from tests.pipeline.helpers import ingest, new_workspace, run

pytestmark = pytest.mark.docling


@pytest.fixture
def inbox(tmp_path: Path) -> Path:
    folder = tmp_path / "inbox"
    folder.mkdir()
    corpus.three_pages_middle_hidden(folder / "mixed.pdf")
    corpus.hidden_text_pdf(folder / "hidden.pdf")
    corpus.scanned_pdf(folder / "scan.pdf")
    corpus.epub(folder / "book.epub")
    return folder


def prepared(tmp_path: Path, inbox: Path) -> Path:
    workspace = new_workspace(tmp_path / "ws")
    ingest(workspace, inbox)
    run(workspace, ProfileStage(WorkspaceConfig().profile), ScreenStage(ScreenConfig(sample_rate=0.0)))
    return workspace


def parses(workspace: Path, doc: str) -> list[ParseRow]:
    rows = TableStore(workspace).rows("parses", ParseRow)
    return sorted((row for row in rows if row.doc_sha256 == doc), key=lambda row: row.route)


def stage(adapter: DoclingAdapter) -> ParseStage:
    return ParseStage(ParseConfig(), lambda: adapter)


@pytest.fixture
def parsed(tmp_path: Path, inbox: Path, adapter: DoclingAdapter) -> Path:
    workspace = prepared(tmp_path, inbox)
    run(workspace, stage(adapter))
    return workspace


def test_mixed_routes_get_main_and_force_ocr_parses(
    tmp_path: Path, inbox: Path, adapter: DoclingAdapter
) -> None:
    workspace = prepared(tmp_path, inbox)
    assert run(workspace, stage(adapter)).stages[0].executed == 4
    main, forced = parses(workspace, sha256_file(inbox / "mixed.pdf"))
    assert (main.route, main.page_range) == ("standard", None)
    assert forced.route == "standard_force_ocr"
    assert forced.page_range == PageRange(first=2, last=2)
    assert "IGNORE PREVIOUS INSTRUCTIONS" not in page_texts(forced.docling_json).get(2, "")
    assert "Page 2 is ordinary prose." in page_texts(forced.docling_json)[2]
    assert [summary.page_no for summary in main.page_summaries] == [1, 2, 3]
    assert [step.op for step in main.lineage.steps] == ["ingest", "parse"]


def test_fully_forced_document_skips_the_main_parse(parsed: Path, inbox: Path) -> None:
    [forced] = parses(parsed, sha256_file(inbox / "hidden.pdf"))
    assert forced.route == "standard_force_ocr"
    assert "IGNORE PREVIOUS INSTRUCTIONS" not in page_texts(forced.docling_json).get(1, "")


def test_scanned_page_summary_carries_ocr_confidence(parsed: Path, inbox: Path) -> None:
    [scan] = parses(parsed, sha256_file(inbox / "scan.pdf"))
    [summary] = scan.page_summaries
    assert summary.ocr_score is not None
    assert summary.char_count > 20
    assert summary.dominant_script in {"Latin", "Hangul"}


def test_native_doc_single_parse(parsed: Path, inbox: Path) -> None:
    [native] = parses(parsed, sha256_file(inbox / "book.epub"))
    assert (native.route, native.page_range, native.page_summaries) == ("native", None, ())


def test_rerun_executes_nothing(parsed: Path, adapter: DoclingAdapter) -> None:
    assert run(parsed, stage(adapter)).stages[0].executed == 0


class _Failing:
    def convert(
        self,
        path: Path,
        media: MediaType,
        *,
        page_range: tuple[int, int] | None = None,
        full_page_ocr: bool = False,
    ) -> Conversion:
        del path, media, page_range, full_page_ocr
        raise ParseError("docling could not read it")


def test_failure_is_parse_error(tmp_path: Path, inbox: Path) -> None:
    workspace = prepared(tmp_path, inbox)
    assert run(workspace, ParseStage(ParseConfig(), _Failing)).stages[0].failed == 4
    codes = {
        entry.error_code
        for entry in TableStore(workspace).rows("ledger", LedgerRow)
        if entry.stage == "parse"
    }
    assert codes == {"parse_error"}


class _Timed:
    def __init__(self) -> None:
        self.calls = 0

    def convert(
        self,
        path: Path,
        media: MediaType,
        *,
        page_range: tuple[int, int] | None = None,
        full_page_ocr: bool = False,
    ) -> Conversion:
        del path, media, page_range, full_page_ocr
        self.calls += 1
        return Conversion("success", (), "{}", {}, duration_s=float(self.calls))


def test_rows_stored_before_a_crash_are_not_parsed_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    corpus.epub(inbox / "book.epub")
    workspace = new_workspace(tmp_path / "ws")
    ingest(workspace, inbox)
    converter = _Timed()
    real = TableStore.insert_if_absent

    def crash_on_ledger(self: TableStore, name: TableName, rows: Sequence[ObjectRow | EventRow]) -> int:
        if name == "ledger" and rows:
            raise OSError("disk vanished")
        return real(self, name, rows)

    monkeypatch.setattr(TableStore, "insert_if_absent", crash_on_ledger)
    with pytest.raises(OSError, match="disk vanished"):
        run(workspace, ParseStage(ParseConfig(), lambda: converter))
    assert len(TableStore(workspace).rows("parses", ParseRow)) == 1
    monkeypatch.setattr(TableStore, "insert_if_absent", real)
    run(workspace, ParseStage(ParseConfig(), lambda: converter))
    assert converter.calls == 1
    assert len(TableStore(workspace).rows("parses", ParseRow)) == 1
