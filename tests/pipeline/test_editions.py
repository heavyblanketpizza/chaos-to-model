import os
import shutil
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path

import pytest

from chaos_to_model import editions
from chaos_to_model.adapters.pdfmeta import (
    PdfMetadata,
    Readback,
    incremental_update,
    read_back,
)
from chaos_to_model.config import WorkspaceConfig
from chaos_to_model.core.digest import digest_of, sha256_file
from chaos_to_model.core.lineage import SourceRef
from chaos_to_model.core.metadata import CreatorKind, CreatorRole
from chaos_to_model.core.rights import Rights, RightsStatus
from chaos_to_model.editions import WriteResult, restore_editions, write_editions
from chaos_to_model.pipeline.runner import RunReport
from chaos_to_model.stages.flatten import FlattenStage
from chaos_to_model.stages.ingest import IngestStage
from chaos_to_model.stages.order import build_stages
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import (
    CreatorName,
    DocumentRow,
    FileRow,
    LedgerRow,
    MetadataDecisionRow,
    MetadataWriteRow,
    WrittenRecord,
    make_event,
    utcnow,
)
from chaos_to_model.store.tables import TableStore
from tests.curation import Seed, curate, paginated, seed_workspace
from tests.pdfs import make_pdf
from tests.pipeline.helpers import executed, ingest, inline, run

CONFIG = WorkspaceConfig()
COLOPHON = ("지은이 김가람", "펴낸곳 (주)가상출판")
AUTHOR = CreatorName(name="김가람", kind=CreatorKind.PERSON, role=CreatorRole.AUTHOR)
TRANSLATOR = CreatorName(name="Jane Doe", kind=CreatorKind.PERSON, role=CreatorRole.TRANSLATOR)
CHANGED = "changed since ingest; run c2m run first"
BOOK = make_pdf(["홍계월전", "\n".join(COLOPHON)], info={"Title": "Untitled", "Author": "Administrator"})
SEEDS = {
    "book.pdf": Seed(
        paginated(("홍계월전", "작자 미상 고전소설"), COLOPHON),
        media_type="pdf",
        route="standard",
        original=BOOK,
        page_count=2,
    )
}


@dataclass(frozen=True, slots=True)
class Library:
    root: Path
    docs: dict[str, str]

    @property
    def inbox(self) -> Path:
        return self.root / "inbox"

    def path(self, name: str) -> Path:
        return self.inbox / name

    def original(self, name: str) -> bytes:
        return ObjectStore(self.root).path_of(self.docs[name]).read_bytes()


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, str]]:
    root = tmp_path_factory.mktemp("editions") / "library"
    names = seed_workspace(root, SEEDS)
    assert curate(root, CONFIG).exit_code == 0
    return root, names


@pytest.fixture
def library(template: tuple[Path, dict[str, str]], tmp_path: Path) -> Library:
    root = shutil.copytree(template[0], tmp_path / "library")
    assert ingest(root, root / "inbox").exit_code == 0
    return Library(root, template[1])


def rerun(root: Path) -> RunReport:
    stages = build_stages(CONFIG)
    curation = stages[[stage.name for stage in stages].index("compose") :]
    stage = IngestStage(CONFIG.ingest, (root / "inbox",), Rights(status=RightsStatus.UNKNOWN), CONFIG.rights)
    return run(root, stage, inline(FlattenStage()), *(inline(each) for each in curation), config=CONFIG)


def decide(  # noqa: PLR0913
    root: Path,
    doc: str,
    *,
    title: str | None = None,
    creators: tuple[CreatorName, ...] | None = None,
    publisher: str | None = None,
    issued: str | None = None,
) -> None:
    decision = make_event(
        MetadataDecisionRow,
        doc_sha256=doc,
        title=title,
        creators=creators,
        publisher=publisher,
        issued=issued,
        cleared=(),
        decided_by="test",
        decided_at=utcnow(),
        note="checked by a test",
    )
    TableStore(root).insert_if_absent("metadata_decisions", [decision])


def write(library: Library, *names: str, explicit: bool = False) -> dict[str, WriteResult]:
    docs = [library.docs[name] for name in names] or None
    results = write_editions(
        library.root, library.inbox, docs, explicit=explicit, written_by="test", sandbox=None
    )
    return {Path(result.path).name: result for result in results}


def restore(library: Library, *names: str) -> dict[str, WriteResult]:
    docs = [library.docs[name] for name in names] or None
    results = restore_editions(library.root, library.inbox, docs, written_by="test")
    return {Path(result.path).name: result for result in results}


def outcome(result: WriteResult) -> tuple[str, str | None]:
    return result.outcome, result.detail


def events(root: Path) -> list[MetadataWriteRow]:
    return sorted(TableStore(root).rows("metadata_writes", MetadataWriteRow), key=lambda row: row.written_at)


def sightings(root: Path, path: Path) -> list[FileRow]:
    rows = TableStore(root).rows("files", FileRow)
    return sorted((row for row in rows if row.path == str(path)), key=lambda row: row.created_at)


def documents(root: Path) -> int:
    return len(TableStore(root).rows("documents", DocumentRow))


def strays(folder: Path) -> list[str]:
    return sorted(entry.name for entry in folder.iterdir() if ".c2m-" in entry.name)


def test_write_then_run_keeps_one_document(library: Library) -> None:
    doc, path = library.docs["book.pdf"], library.path("book.pdf")
    decide(library.root, doc, title="홍계월전", creators=(AUTHOR,))
    rerun(library.root)
    before = documents(library.root)
    assert outcome(write(library, "book.pdf")["book.pdf"]) == ("written", None)
    counts = executed(rerun(library.root))
    assert counts.pop("ingest") == 1
    assert set(counts.values()) == {0}
    assert documents(library.root) == before
    edition = sightings(library.root, path)[-1]
    assert (edition.doc_sha256, edition.edition_sha256) == (doc, sha256_file(path))
    assert edition.lineage.sources == (SourceRef(doc_sha256=doc),)
    assert not ObjectStore(library.root).exists(sha256_file(path))
    labels = [
        row.label for row in TableStore(library.root).rows("ledger", LedgerRow) if row.stage == "ingest"
    ]
    assert labels.count("edition") == 1


def test_prefix_is_original(library: Library) -> None:
    doc, path, original = library.docs["book.pdf"], library.path("book.pdf"), library.original("book.pdf")
    decide(
        library.root,
        doc,
        title="홍계월전",
        creators=(AUTHOR, TRANSLATOR),
        publisher="가상출판",
        issued="2021-03-15",
    )
    write(library, "book.pdf")
    data = path.read_bytes()
    assert data.startswith(original)
    [event] = events(library.root)
    record = WrittenRecord(
        title="홍계월전",
        creators=(AUTHOR, TRANSLATOR),
        publisher="가상출판",
        issued="2021-03-15",
        language="ko",
    )
    assert (event.path, event.action) == (str(path), "write")
    assert (event.before_sha256, event.after_sha256) == (doc, sha256_file(path))
    assert (event.record, event.record_sha256) == (record, digest_of(record))
    assert read_back(path) == Readback(pages=2, title="홍계월전", author="김가람", xmp_title="홍계월전")


def test_rewrite_builds_from_original(library: Library) -> None:
    doc, path, original = library.docs["book.pdf"], library.path("book.pdf"), library.original("book.pdf")
    decide(library.root, doc, title="홍계월전", creators=(AUTHOR,))
    write(library, "book.pdf")
    first = sha256_file(path)
    decide(library.root, doc, title="The Tale of Hong Gyewol")
    assert outcome(write(library, "book.pdf")["book.pdf"]) == ("written", None)
    metadata = PdfMetadata(
        title="The Tale of Hong Gyewol",
        authors=("김가람",),
        contributors=(),
        publisher=None,
        issued=None,
        language="ko",
    )
    assert path.read_bytes() == original + incremental_update(original, metadata)
    second = events(library.root)[-1]
    assert (second.before_sha256, second.after_sha256) == (first, sha256_file(path))
    assert read_back(path).title == "The Tale of Hong Gyewol"


def test_owner_change_skipped(library: Library) -> None:
    path, original = library.path("book.pdf"), library.original("book.pdf")
    decide(library.root, library.docs["book.pdf"], title="홍계월전")
    path.write_bytes(original + b"% the owner's note\n")
    assert outcome(write(library, "book.pdf")["book.pdf"]) == ("skipped", CHANGED)
    assert path.read_bytes() == original + b"% the owner's note\n"
    assert events(library.root) == []
    path.write_bytes(original)
    write(library, "book.pdf")
    edited = path.read_bytes() + b"% annotated in Preview\n"
    path.write_bytes(edited)
    assert outcome(restore(library, "book.pdf")["book.pdf"]) == ("skipped", CHANGED)
    assert path.read_bytes() == edited


def test_change_during_write_skipped(library: Library, monkeypatch: pytest.MonkeyPatch) -> None:
    path, original = library.path("book.pdf"), library.original("book.pdf")
    decide(library.root, library.docs["book.pdf"], title="홍계월전")
    place = editions._place  # pyright: ignore[reportPrivateUsage]

    def save_in_preview_then_place(staged: Path, target: Path, seen: tuple[int, int, int, int]) -> None:
        with target.open("ab") as stream:
            stream.write(b"\n")
        place(staged, target, seen)

    monkeypatch.setattr(editions, "_place", save_in_preview_then_place)
    result = write(library, "book.pdf")["book.pdf"]
    assert outcome(result) == ("skipped", "changed during the write")
    assert path.read_bytes() == original + b"\n"
    assert strays(library.inbox) == []
    [event] = events(library.root)
    assert event.after_sha256 != sha256_file(path)


def test_crash_after_log_before_place(library: Library, monkeypatch: pytest.MonkeyPatch) -> None:
    path, original = library.path("book.pdf"), library.original("book.pdf")
    decide(library.root, library.docs["book.pdf"], title="홍계월전")

    def killed(_src: object, _dst: object) -> None:
        raise RuntimeError("killed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", killed)
        with pytest.raises(RuntimeError, match="killed"):
            write(library, "book.pdf")
    assert path.read_bytes() == original
    assert len(events(library.root)) == 1
    stray = library.inbox / f".book.pdf.c2m-{uuid.uuid4().hex}.tmp"
    stray.write_bytes(original[:100])
    assert outcome(write(library, "book.pdf")["book.pdf"]) == ("written", None)
    assert strays(library.inbox) == []
    before = documents(library.root)
    assert executed(ingest(library.root, library.inbox)) == {"ingest": 1}
    assert sightings(library.root, path)[-1].edition_sha256 == sha256_file(path)
    assert documents(library.root) == before


def test_a_copy_outside_the_inbox_is_never_written(library: Library, tmp_path: Path) -> None:
    elsewhere = tmp_path / "Downloads"
    elsewhere.mkdir()
    copy = elsewhere / "book.pdf"
    copy.write_bytes(library.original("book.pdf"))
    assert ingest(library.root, elsewhere).exit_code == 0
    decide(library.root, library.docs["book.pdf"], title="홍계월전")
    results = write_editions(
        library.root, library.inbox, None, explicit=False, written_by="test", sandbox=None
    )
    found = {(Path(result.path).parent.name, result.outcome) for result in results}
    assert found == {("inbox", "written"), ("Downloads", "outside")}
    assert copy.read_bytes() == library.original("book.pdf")


@pytest.mark.darwin
def test_a_locked_file_is_unsupported(library: Library) -> None:
    path, original = library.path("book.pdf"), library.original("book.pdf")
    decide(library.root, library.docs["book.pdf"], title="홍계월전")
    os.chflags(path, stat.UF_IMMUTABLE)
    try:
        assert outcome(write(library, "book.pdf")["book.pdf"]) == ("unsupported", "locked")
        assert path.read_bytes() == original
        assert (events(library.root), strays(library.inbox)) == ([], [])
    finally:
        os.chflags(path, 0)


def test_restore_returns_original_bytes(library: Library) -> None:
    doc, path, original = library.docs["book.pdf"], library.path("book.pdf"), library.original("book.pdf")
    decide(library.root, doc, title="홍계월전")
    write(library, "book.pdf")
    edition = sha256_file(path)
    assert {name: outcome(result) for name, result in restore(library).items()} == {
        "book.pdf": ("restored", None)
    }
    assert path.read_bytes() == original
    event = events(library.root)[-1]
    assert (event.action, event.path) == ("restore", str(path))
    assert (event.before_sha256, event.after_sha256) == (edition, doc)
    assert outcome(restore(library, "book.pdf")["book.pdf"]) == ("unchanged", None)
    assert len(events(library.root)) == 2


def test_restore_sticks_until_named(library: Library) -> None:
    doc, path, original = library.docs["book.pdf"], library.path("book.pdf"), library.original("book.pdf")
    decide(library.root, doc, title="홍계월전")
    write(library, "book.pdf")
    restore(library, "book.pdf")
    decide(library.root, doc, title="The Tale of Hong Gyewol")
    assert outcome(write(library)["book.pdf"]) == ("restored-skip", None)
    assert outcome(write(library, "book.pdf")["book.pdf"]) == ("restored-skip", None)
    assert path.read_bytes() == original
    assert outcome(write(library, "book.pdf", explicit=True)["book.pdf"]) == ("written", None)
    assert read_back(path).title == "The Tale of Hong Gyewol"
