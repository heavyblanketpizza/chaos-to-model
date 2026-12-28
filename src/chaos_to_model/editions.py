import base64
import fcntl
import hashlib
import os
import stat
import sys
import unicodedata
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path, PurePath
from typing import Any, Literal

from pydantic import TypeAdapter

from chaos_to_model.adapters.pdfmeta import (
    PdfMetadata,
    PdfWriteError,
    Readback,
    Update,
    plan_update,
    read_back,
)
from chaos_to_model.core.digest import Digest, digest_of, sha256_file
from chaos_to_model.core.errors import UnitError
from chaos_to_model.core.metadata import CreatorRole
from chaos_to_model.pipeline.protocol import WorkerError
from chaos_to_model.pipeline.sandbox import Sandbox
from chaos_to_model.store.arrow import table_to_rows
from chaos_to_model.store.cas import ObjectStore, copy_with_attributes, is_staging, staging_path
from chaos_to_model.store.rows import CreatorName, MetadataWriteRow, WrittenRecord, make_event, utcnow
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect

type WriteOutcome = Literal[
    "written", "unchanged", "restored", "restored-skip", "missing", "skipped", "unsupported", "outside"
]

CHANGED = "changed since ingest; run c2m run first"
CHANGED_DURING = "changed during the write"
UNREADABLE_XMP = "unreadable XMP replaced"

_LOCKED = stat.UF_IMMUTABLE | stat.UF_APPEND | stat.SF_IMMUTABLE | stat.SF_APPEND
_TO_WRITE = """
    select m.*, d.media_type, d.page_count from document_metadata m
    join current_documents d on d.doc_sha256 = m.doc_sha256
    where list_has_any(
        [m.title_source, m.creators_source, m.publisher_source, m.issued_source], ['model', 'human']
    )
    order by m.doc_sha256
"""
_HELD = """
    select doc_sha256, path from (
        select doc_sha256, path, row_number() over (partition by path order by created_at desc, id) as rank
        from t_files
    ) where rank = 1 and list_contains(?, doc_sha256)
    order by path
"""
_EVENTS = "select * from t_metadata_writes where list_contains(?, doc_sha256) order by written_at desc, id"
_WRITTEN = "select distinct doc_sha256 from t_metadata_writes where action = 'write' order by 1"

type _Identity = tuple[int, int, int, int]
_UPDATE = TypeAdapter(Update)
_READBACK = TypeAdapter(Readback)


@dataclass(frozen=True, slots=True)
class WriteResult:
    doc_sha256: str
    path: str
    outcome: WriteOutcome
    detail: str | None


class _Verdict(Exception):  # noqa: N818
    def __init__(self, outcome: WriteOutcome, detail: str | None = None) -> None:
        super().__init__(outcome, detail)
        self.outcome: WriteOutcome = outcome
        self.detail = detail


def record_of(row: Mapping[str, Any]) -> tuple[PdfMetadata, WrittenRecord]:
    creators = tuple(CreatorName.model_validate(creator) for creator in row["creators"] or ())
    record = WrittenRecord(
        title=row["title"],
        creators=creators,
        publisher=row["publisher"],
        issued=row["issued"],
        language=row["language"],
    )
    metadata = PdfMetadata(
        title=record.title,
        authors=tuple(creator.name for creator in creators if creator.role == CreatorRole.AUTHOR),
        contributors=tuple(creator.name for creator in creators if creator.role != CreatorRole.AUTHOR),
        publisher=record.publisher,
        issued=record.issued,
        language=record.language,
    )
    return metadata, record


def write_editions(  # noqa: PLR0913
    root: Path,
    inbox: Path,
    docs: Sequence[str] | None,
    *,
    explicit: bool,
    written_by: str,
    sandbox: Sandbox | None,
) -> tuple[WriteResult, ...]:
    session = _Session(root, inbox, written_by)
    rows = session.connection.execute(_TO_WRITE).to_arrow_table().to_pylist()
    if docs is not None:
        named = set(docs)
        rows = [row for row in rows if row["doc_sha256"] in named]
    session.load([row["doc_sha256"] for row in rows])
    results: list[WriteResult] = []
    for row in rows:
        edition = _Edition(session.store.path_of(row["doc_sha256"]), row, sandbox)
        for path in session.paths(edition.doc):
            try:
                outcome, detail = _write(session, edition, Path(path), explicit=explicit)
            except _Verdict as verdict:
                outcome, detail = verdict.outcome, verdict.detail
            results.append(WriteResult(edition.doc, path, outcome, detail))
    return tuple(results)


def restore_editions(
    root: Path, inbox: Path, docs: Sequence[str] | None, *, written_by: str
) -> tuple[WriteResult, ...]:
    session = _Session(root, inbox, written_by)
    if docs is None:
        docs = [doc for (doc,) in session.connection.execute(_WRITTEN).fetchall()]
    session.load(docs)
    results: list[WriteResult] = []
    for doc in sorted(set(docs)):
        for path in session.paths(doc):
            try:
                outcome, detail = _restore(session, doc, Path(path))
            except _Verdict as verdict:
                outcome, detail = verdict.outcome, verdict.detail
            results.append(WriteResult(doc, path, outcome, detail))
    return tuple(results)


def _write(
    session: "_Session", edition: "_Edition", path: Path, *, explicit: bool
) -> tuple[WriteOutcome, str | None]:
    session.check_inside(path)
    if not edition.pdf:
        raise _Verdict("unsupported", "not a PDF")
    latest = session.latest(edition.doc, path)
    if latest is not None and latest.action == "restore" and not explicit:
        return "restored-skip", None
    seen, digest, _ = session.hold(edition.doc, path)
    if latest is not None and (latest.action, latest.record_sha256, latest.after_sha256) == (
        "write",
        edition.record_sha256,
        digest,
    ):
        return "unchanged", None
    appended, note = edition.update()
    with _staging(path) as staged:
        with _as_outcomes():
            after = _stage(path, staged, edition.size, edition.doc, appended)
        edition.verify(staged)
        session.log(
            make_event(
                MetadataWriteRow,
                doc_sha256=edition.doc,
                path=str(path),
                action="write",
                before_sha256=digest,
                after_sha256=after,
                original_bytes=edition.size,
                appended_bytes=len(appended),
                record=edition.record,
                record_sha256=edition.record_sha256,
                written_by=session.written_by,
                written_at=utcnow(),
            )
        )
        with _as_outcomes():
            place_staged(staged, path, seen)
    _sync(path.parent)
    return "written", note


def _restore(session: "_Session", doc: str, path: Path) -> tuple[WriteOutcome, str | None]:
    session.check_inside(path)
    seen, digest, written = session.hold(doc, path)
    if written is None:
        latest = session.latest(doc, path)
        if latest is None or latest.action == "restore":
            return "unchanged", None
        session.log(_restore_event(session, doc, path, digest, latest.original_bytes))
        return "restored", None
    with _staging(path) as staged:
        with _as_outcomes():
            _stage(path, staged, written.original_bytes, doc, b"")
        session.log(_restore_event(session, doc, path, digest, written.original_bytes))
        with _as_outcomes():
            place_staged(staged, path, seen)
    _sync(path.parent)
    return "restored", None


def _restore_event(session: "_Session", doc: str, path: Path, before: str, size: int) -> MetadataWriteRow:
    return make_event(
        MetadataWriteRow,
        doc_sha256=doc,
        path=str(path),
        action="restore",
        before_sha256=before,
        after_sha256=doc,
        original_bytes=size,
        appended_bytes=0,
        record=None,
        record_sha256=None,
        written_by=session.written_by,
        written_at=utcnow(),
    )


@contextmanager
def _as_outcomes() -> Generator[None]:
    try:
        yield
    except FileNotFoundError:
        raise _Verdict("missing") from None
    except OSError as error:
        raise _Verdict("skipped", error.strerror or str(error)) from None


@contextmanager
def _staging(path: Path) -> Generator[Path]:
    staged = staging_path(path)
    try:
        yield staged
    finally:
        _remove(staged)


def _remove(path: Path) -> None:
    if sys.platform == "darwin":
        with suppress(OSError):
            os.chflags(path, 0, follow_symlinks=False)
    with suppress(OSError):
        path.unlink(missing_ok=True)


def _stage(path: Path, staged: Path, size: int, doc: str, appended: bytes) -> Digest:
    copy_with_attributes(path, staged)
    found = staged.lstat()
    if not stat.S_ISREG(found.st_mode):
        raise _Verdict("skipped", CHANGED_DURING)
    mode = stat.S_IMODE(found.st_mode)
    staged.chmod(mode | stat.S_IWUSR)
    hasher = hashlib.sha256()
    with staged.open("r+b") as stream:
        stream.truncate(size)
        while block := stream.read(1 << 20):
            hasher.update(block)
        if hasher.hexdigest() != doc:
            raise _Verdict("skipped", CHANGED_DURING)
        stream.write(appended)
        stream.flush()
        os.fchmod(stream.fileno(), mode)
        _flush(stream.fileno())
    hasher.update(appended)
    return Digest(hasher.hexdigest())


def place_staged(staged: Path, path: Path, seen: _Identity) -> None:
    if _identity(path.lstat()) != seen:
        raise _Verdict("skipped", CHANGED_DURING)
    staged.replace(path)


def _sync(folder: Path) -> None:
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        _flush(descriptor)
    finally:
        os.close(descriptor)


def _flush(descriptor: int) -> None:
    if sys.platform == "darwin":
        with suppress(OSError):
            fcntl.fcntl(descriptor, fcntl.F_FULLFSYNC)
            return
    os.fsync(descriptor)


def _identity(found: os.stat_result) -> _Identity:
    return found.st_ino, found.st_size, found.st_mtime_ns, found.st_ctime_ns


def _parsed[R](
    sandbox: Sandbox | None, fn: Callable[..., R], *args: object, decode: Callable[[object], R]
) -> R:
    return fn(*args) if sandbox is None else sandbox.call(fn, *args, decode=decode)


def _nfc(path: str | Path) -> PurePath:
    return PurePath(unicodedata.normalize("NFC", str(path)))


class _Edition:
    def __init__(self, original: Path, row: Mapping[str, Any], sandbox: Sandbox | None) -> None:
        self.doc: str = row["doc_sha256"]
        self.original = original
        self.pdf = row["media_type"] == "pdf"
        self.pages: int | None = row["page_count"]
        self.metadata, self.record = record_of(row)
        self.record_sha256 = digest_of(self.record)
        self._sandbox = sandbox

    @cached_property
    def size(self) -> int:
        return self.original.stat().st_size

    @cached_property
    def _plan(self) -> Update | _Verdict:
        try:
            return _parsed(
                self._sandbox, plan_update, self.original, self.metadata, decode=_UPDATE.validate_python
            )
        except (UnitError, WorkerError) as error:
            return _Verdict("skipped", str(error))

    def update(self) -> tuple[bytes, str | None]:
        plan = self._plan
        if isinstance(plan, _Verdict):
            raise _Verdict(plan.outcome, plan.detail)
        if plan.appended is None:
            raise _Verdict("unsupported", plan.refused)
        return base64.b64decode(plan.appended), UNREADABLE_XMP if plan.replaced_xmp else None

    def verify(self, staged: Path) -> None:
        expected = {
            "pages": self.pages,
            "title": self.metadata.title,
            "author": self.metadata.author,
            "xmp_title": self.metadata.title,
        }
        try:
            found = _parsed(self._sandbox, read_back, staged, decode=_READBACK.validate_python)
        except (PdfWriteError, UnitError, WorkerError) as error:
            raise _Verdict("skipped", str(error)) from None
        wrong = [
            f"{name} {getattr(found, name)!r}"
            for name, value in expected.items()
            if getattr(found, name) != value
        ]
        if wrong:
            raise _Verdict("skipped", f"the written file does not read back as written: {', '.join(wrong)}")


class _Session:
    def __init__(self, root: Path, inbox: Path, written_by: str) -> None:
        self.tables = TableStore(root)
        self.store = ObjectStore(root)
        self.connection = connect(self.tables)
        self.inbox = _nfc(os.path.realpath(inbox))
        self.written_by = written_by
        self._paths: dict[str, list[str]] = {}
        self._events: dict[str, list[MetadataWriteRow]] = {}
        self._listed: dict[Path, frozenset[str]] = {}

    def load(self, docs: Sequence[str]) -> None:
        for doc, path in self.connection.execute(_HELD, [list(docs)]).fetchall():
            self._paths.setdefault(doc, []).append(path)
        found = self.connection.execute(_EVENTS, [list(docs)]).to_arrow_table()
        for event in table_to_rows(found, MetadataWriteRow):
            self._events.setdefault(event.doc_sha256, []).append(event)

    def paths(self, doc: str) -> list[str]:
        return self._paths.get(doc, [])

    def latest(self, doc: str, path: Path) -> MetadataWriteRow | None:
        return next((event for event in self._events.get(doc, ()) if event.path == str(path)), None)

    def log(self, event: MetadataWriteRow) -> None:
        self.tables.insert_if_absent("metadata_writes", [event])
        self._events.setdefault(event.doc_sha256, []).insert(0, event)

    def check_inside(self, path: Path) -> None:
        if not _nfc(os.path.realpath(path)).is_relative_to(self.inbox):
            raise _Verdict("outside")

    def hold(self, doc: str, path: Path) -> tuple[_Identity, Digest, MetadataWriteRow | None]:
        with _as_outcomes():
            if path.name not in self._names(path.parent):
                raise _Verdict("missing")
            seen = path.lstat()
            if stat.S_ISLNK(seen.st_mode):
                raise _Verdict("unsupported", "a symbolic link")
            if getattr(seen, "st_flags", 0) & _LOCKED:
                raise _Verdict("unsupported", "locked")
            digest = sha256_file(path)
        if digest == doc:
            return _identity(seen), digest, None
        written = next(
            (
                event
                for event in self._events.get(doc, ())
                if event.action == "write" and event.after_sha256 == digest
            ),
            None,
        )
        if written is None:
            raise _Verdict("skipped", CHANGED)
        return _identity(seen), digest, written

    def _names(self, folder: Path) -> frozenset[str]:
        names = self._listed.get(folder)
        if names is None:
            listed = [entry.name for entry in folder.iterdir()]
            names = self._listed[folder] = frozenset(listed)
            for name in filter(is_staging, listed):
                _remove(folder / name)
        return names
