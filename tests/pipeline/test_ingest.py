import os
from pathlib import Path

import pytest

from chaos_to_model.config import IngestConfig, WorkspaceConfig
from chaos_to_model.core.digest import sha256_file
from chaos_to_model.core.errors import ConfigError, SourceVanishedError
from chaos_to_model.core.lineage import SourceRef
from chaos_to_model.core.rights import AcquisitionMethod, Rights, RightsPolicy, RightsStatus
from chaos_to_model.pipeline.fingerprint import collect_fingerprint
from chaos_to_model.pipeline.runner import Runner, RunReport
from chaos_to_model.stages import ingest as ingest_module
from chaos_to_model.stages.ingest import IngestStage
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import DocumentRow, FileRow, LedgerRow, MetadataWriteRow, RightsRow, make_event
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from tests import corpus
from tests.factories import NOW

UNKNOWN = Rights(status=RightsStatus.UNKNOWN)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    TableStore(root).create_all()
    return root


@pytest.fixture
def inbox(tmp_path: Path) -> Path:
    folder = tmp_path / "Downloads"
    folder.mkdir()
    return folder


def ingest(
    workspace: Path, *roots: Path, rights: Rights = UNKNOWN, config: IngestConfig | None = None
) -> RunReport:
    stage = IngestStage(config or IngestConfig(), roots, rights, RightsPolicy())
    return Runner(workspace, [stage], WorkspaceConfig().runner, collect_fingerprint({})).run()


def documents(workspace: Path) -> list[DocumentRow]:
    return TableStore(workspace).rows("documents", DocumentRow)


def test_ingest_records_files_documents_rights(workspace: Path, inbox: Path) -> None:
    pdf = corpus.born_digital_pdf(inbox / "a.pdf")
    corpus.epub(inbox / "b.epub")
    report = ingest(workspace, inbox)
    assert report.stages[0].executed == 2
    tables = TableStore(workspace)
    assert {row.media_type for row in documents(workspace)} == {"pdf", "epub"}
    assert len(tables.rows("files", FileRow)) == 2
    assert {row.status for row in tables.rows("rights", RightsRow)} == {RightsStatus.UNKNOWN}
    digest = sha256_file(pdf)
    assert ObjectStore(workspace).exists(digest)
    [pdf_doc] = [row for row in documents(workspace) if row.doc_sha256 == digest]
    assert (pdf_doc.triage.verdict, pdf_doc.page_count) == ("accepted", 1)
    assert pdf_doc.lineage.sources[0].doc_sha256 == digest
    assert connect(tables).execute("select count(*) from current_documents").fetchone() == (2,)


def test_duplicates_share_document(workspace: Path, inbox: Path) -> None:
    original = corpus.born_digital_pdf(inbox / "book.pdf")
    (inbox / "book (1).pdf").write_bytes(original.read_bytes())
    ingest(workspace, inbox)
    assert len(documents(workspace)) == 1
    assert len(TableStore(workspace).rows("files", FileRow)) == 2
    assert len(TableStore(workspace).rows("rights", RightsRow)) == 1


def test_bytes_read_by_name_two_ways_are_one_current_document(workspace: Path, inbox: Path) -> None:
    for name in ("notes.md", "notes.txt", "notes"):
        (inbox / name).write_text("# 홍계월전\n\n김가람 지음, 가상출판.\n")
    ingest(workspace, inbox)
    current = connect(TableStore(workspace)).execute(
        "select media_type, triage.verdict from current_documents"
    )
    assert current.fetchall() in ([("markdown", "accepted")], [("text", "accepted")])


def test_quarantine_reasons_recorded(workspace: Path, inbox: Path) -> None:
    corpus.write(inbox / "empty.pdf", b"")
    corpus.encrypted_pdf(inbox / "locked.pdf")
    corpus.epub(inbox / "drm.epub", rights=True)
    ingest(workspace, inbox)
    reasons = {row.triage.reason for row in documents(workspace)}
    assert reasons == {"empty", "encrypted", "drm"}
    assert all(row.triage.verdict == "quarantined" for row in documents(workspace))


def test_rerun_zero_units(workspace: Path, inbox: Path) -> None:
    corpus.born_digital_pdf(inbox / "a.pdf")
    ingest(workspace, inbox)
    report = ingest(workspace, inbox)
    assert (report.stages[0].executed, report.stages[0].cached) == (0, 1)


def test_modified_file_is_a_new_sighting(workspace: Path, inbox: Path) -> None:
    path = corpus.born_digital_pdf(inbox / "a.pdf")
    ingest(workspace, inbox)
    corpus.born_digital_pdf(path, pages=[["Revised edition."]])
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000))
    assert ingest(workspace, inbox).stages[0].executed == 1
    assert len(documents(workspace)) == 2


def test_excludes_dotfiles_and_skips_symlinks(workspace: Path, inbox: Path) -> None:
    corpus.born_digital_pdf(inbox / "keep.pdf")
    corpus.write(inbox / ".DS_Store", b"\x00\x01")
    (inbox / ".git").mkdir()
    corpus.write(inbox / ".git" / "config", "[core]\n")
    (inbox / "link.pdf").symlink_to(inbox / "keep.pdf")
    ingest(workspace, inbox)
    assert [Path(row.path).name for row in TableStore(workspace).rows("files", FileRow)] == ["keep.pdf"]


def test_single_file_root(workspace: Path, inbox: Path) -> None:
    corpus.born_digital_pdf(inbox / "a.pdf")
    corpus.born_digital_pdf(inbox / "b.pdf", pages=[["Other."]])
    ingest(workspace, inbox / "b.pdf")
    assert [Path(row.path).name for row in TableStore(workspace).rows("files", FileRow)] == ["b.pdf"]


def test_path_with_spaces_and_unicode(workspace: Path, inbox: Path) -> None:
    folder = inbox / "My Books"
    folder.mkdir()
    path = corpus.born_digital_pdf(folder / "한국어 책 (2nd ed).pdf")
    ingest(workspace, inbox)
    [row] = TableStore(workspace).rows("files", FileRow)
    assert row.path == str(path.resolve())


def test_suffix_of_original_name_is_used(workspace: Path, inbox: Path) -> None:
    corpus.write(inbox / "secret.docx", corpus.OLE_MAGIC + bytes(504))
    ingest(workspace, inbox)
    assert documents(workspace)[0].triage.reason == "encrypted"


def test_file_vanishing_mid_ingest_is_failed_unit(
    workspace: Path, inbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus.born_digital_pdf(inbox / "a.pdf")

    def vanish(_self: ObjectStore, src: Path, expected: str | None = None) -> str:
        del expected
        raise SourceVanishedError(f"{src} disappeared")

    monkeypatch.setattr(ObjectStore, "put", vanish)
    report = ingest(workspace, inbox)
    assert report.stages[0].failed == 1
    [entry] = TableStore(workspace).rows("ledger", LedgerRow)
    assert (entry.error_code, entry.retryable) == ("source_vanished", False)


def test_initial_rights_inserted_once(workspace: Path, inbox: Path) -> None:
    pdf = corpus.born_digital_pdf(inbox / "a.pdf")
    ingest(workspace, inbox)
    elsewhere = workspace.parent / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "a copy.pdf").write_bytes(pdf.read_bytes())
    licensed = Rights(status=RightsStatus.LICENSED, evidence="contract:42")
    ingest(workspace, elsewhere, rights=licensed)
    assert [row.status for row in TableStore(workspace).rows("rights", RightsRow)] == [RightsStatus.UNKNOWN]


def test_initial_rights_from_flags(workspace: Path, inbox: Path) -> None:
    corpus.born_digital_pdf(inbox / "a.pdf")
    rights = Rights(
        status=RightsStatus.PUBLIC_DOMAIN,
        evidence="published 1890",
        license="CC0-1.0",
        jurisdiction="US",
        acquisition_method=AcquisitionMethod.DOWNLOAD,
    )
    ingest(workspace, inbox, rights=rights)
    [row] = TableStore(workspace).rows("rights", RightsRow)
    assert (row.status, row.evidence) == (RightsStatus.PUBLIC_DOMAIN, "published 1890")
    assert (row.license, row.jurisdiction) == ("CC0-1.0", "US")
    assert (row.acquisition_method, row.asserted_by) == (AcquisitionMethod.DOWNLOAD, "ingest")


def test_rights_require_evidence() -> None:
    with pytest.raises(ConfigError, match="requires evidence"):
        IngestStage(IngestConfig(), [], Rights(status=RightsStatus.LICENSED), RightsPolicy())


def test_missing_root_is_config_error(tmp_path: Path) -> None:
    stage = IngestStage(IngestConfig(), [tmp_path / "absent"], UNKNOWN, RightsPolicy())
    with pytest.raises(ConfigError, match="absent"):
        stage.check_roots()


def test_quarantined_files_are_recorded_but_never_stored(workspace: Path, inbox: Path) -> None:
    corpus.write(inbox / "server.key", "-----BEGIN PRIVATE KEY-----\nMIIEvQ\n-----END PRIVATE KEY-----\n")
    corpus.encrypted_pdf(inbox / "locked.pdf")
    accepted = corpus.born_digital_pdf(inbox / "fine.pdf")
    ingest(workspace, inbox)
    reasons = {row.doc_sha256: row.triage.reason for row in documents(workspace)}
    assert len(reasons) == 3, "every file is recorded"
    store = ObjectStore(workspace)
    assert not store.exists(sha256_file(inbox / "server.key")), (
        "a quarantined file's bytes never enter the store"
    )
    assert not store.exists(sha256_file(inbox / "locked.pdf"))
    assert store.exists(sha256_file(accepted))


def test_source_changed_between_triage_and_store_is_source_vanished(
    workspace: Path, inbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = corpus.born_digital_pdf(inbox / "a.pdf")
    real_inspect = ingest_module.inspect_file

    def mutate_after_inspection(*args: object, **kwargs: object) -> object:
        found = real_inspect(*args, **kwargs)  # pyright: ignore[reportArgumentType]
        corpus.born_digital_pdf(path, pages=[["Rewritten while ingesting."]])
        return found

    monkeypatch.setattr(ingest_module, "inspect_file", mutate_after_inspection)
    report = ingest(workspace, inbox)
    assert report.stages[0].failed == 1
    [entry] = TableStore(workspace).rows("ledger", LedgerRow)
    assert entry.error_code == "source_vanished"


def log_write(workspace: Path, doc: str, path: Path, after: str) -> None:
    event = make_event(
        MetadataWriteRow,
        doc_sha256=doc,
        path=str(path),
        action="write",
        before_sha256=doc,
        after_sha256=after,
        original_bytes=1,
        appended_bytes=1,
        record=None,
        record_sha256=None,
        written_by="test",
        written_at=NOW,
    )
    TableStore(workspace).insert_if_absent("metadata_writes", [event])


def latest_sighting(workspace: Path) -> FileRow:
    return max(TableStore(workspace).rows("files", FileRow), key=lambda row: row.created_at)


def test_an_edition_is_a_sighting_of_its_original(workspace: Path, inbox: Path) -> None:
    path = corpus.born_digital_pdf(inbox / "a.pdf")
    ingest(workspace, inbox)
    doc = sha256_file(path)
    path.write_bytes(path.read_bytes() + b"% an update c2m appended\n")
    edition = sha256_file(path)
    log_write(workspace, doc, path, edition)
    tables = TableStore(workspace)
    rights = tables.rows("rights", RightsRow)
    report = ingest(workspace, inbox)
    assert report.stages[0].executed == 1
    sighting = latest_sighting(workspace)
    assert (sighting.path, sighting.doc_sha256, sighting.edition_sha256) == (str(path), doc, edition)
    assert sighting.lineage.sources == (SourceRef(doc_sha256=doc),)
    assert [row.doc_sha256 for row in documents(workspace)] == [doc]
    assert not ObjectStore(workspace).exists(edition)
    assert tables.rows("rights", RightsRow) == rights
    assert connect(tables).execute("select count(*) from t_heads where key = ?", [edition]).fetchone() == (0,)
    labels = [row.label for row in tables.rows("ledger", LedgerRow)]
    assert labels.count("edition") == 1


def test_files_c2m_stages_are_never_ingested(workspace: Path, inbox: Path) -> None:
    pdf = corpus.born_digital_pdf(inbox / "a.pdf")
    (inbox / f".a.pdf.c2m-{'0' * 32}.tmp").write_bytes(pdf.read_bytes() + b"% half an edition\n")
    corpus.born_digital_pdf(inbox / ".hidden.pdf", pages=[["A hidden file the owner wants ingested."]])
    ingest(workspace, inbox, config=IngestConfig(exclude=("**/.DS_Store",)))
    names = {Path(row.path).name for row in TableStore(workspace).rows("files", FileRow)}
    assert names == {"a.pdf", ".hidden.pdf"}
