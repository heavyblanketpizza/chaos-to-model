import os
from collections.abc import Iterator, Sequence
from pathlib import Path, PurePosixPath
from typing import ClassVar

from pydantic import TypeAdapter

from chaos_to_model.adapters.sniff import Inspection, MediaType, TriageVerdict, inspect_file
from chaos_to_model.config import IngestConfig
from chaos_to_model.core.digest import Digest, digest_of, sha256_file
from chaos_to_model.core.errors import ConfigError, SourceVanishedError
from chaos_to_model.core.lineage import Lineage, SourceRef
from chaos_to_model.core.rights import Rights, RightsPolicy, validate_rights
from chaos_to_model.pipeline.sandbox import Sandbox
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from chaos_to_model.stages.common import step
from chaos_to_model.store.cas import is_staging
from chaos_to_model.store.rows import (
    DocumentRow,
    FileRow,
    MetadataWriteRow,
    RightsRow,
    Triage,
    make_event,
    make_object,
    utcnow,
)
from chaos_to_model.store.tables import quote

TRIAGE_VERSION = 2
_INSPECTION = TypeAdapter(Inspection)


class IngestStage:
    name: ClassVar[str] = "ingest"
    version: ClassVar[int] = 2
    fingerprint_keys: ClassVar[tuple[str, ...]] = ("pypdfium2", "pillow", "docling")
    owns: ClassVar[tuple[str, ...]] = ()

    def __init__(  # noqa: PLR0913
        self,
        config: IngestConfig,
        roots: Sequence[Path],
        rights: Rights,
        policy: RightsPolicy,
        *,
        skip: Sequence[Path] = (),
        keep: Sequence[Path] = (),
        sandbox: Sandbox | None = None,
    ) -> None:
        self.config = config
        self.roots = tuple(root.expanduser().resolve() for root in roots)
        self.skip = tuple(path.expanduser().resolve() for path in skip)
        self.keep = tuple(path.expanduser().resolve() for path in keep)
        self.rights = validate_rights(rights, policy)
        self.executor = ExecutorSpec()
        self._sandbox = sandbox

    def check_roots(self) -> None:
        if missing := [str(root) for root in self.roots if not root.exists()]:
            raise ConfigError(f"nothing to ingest at {missing}")

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        del ctx
        self.check_roots()
        for path in self._files():
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            yield Unit(
                key=str(path),
                inputs={"path": str(path), "size": stat.st_size, "mtime_ns": str(stat.st_mtime_ns)},
            )

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        path = Path(str(unit.inputs["path"]))
        try:
            digest = sha256_file(path)
            size = path.stat().st_size
        except FileNotFoundError as error:
            raise SourceVanishedError(f"{path} disappeared while it was being ingested") from error
        if (original := _edition_of(digest, ctx)) is not None:
            return Output(rows={"files": [self._sighting(unit, key, ctx, original, digest)]}, label="edition")
        media, verdict = self._inspect(path, size)
        if verdict.verdict == "accepted":
            ctx.objects.put(path, expected=digest)
        triage_key = ctx.key(
            "triage", TRIAGE_VERSION, self.config, {"doc_sha256": digest}, self.fingerprint_keys
        )
        sighting = self._sighting(unit, key, ctx, digest, None)
        document = make_object(
            DocumentRow,
            producer=triage_key,
            lineage=sighting.lineage,
            doc_sha256=digest,
            media_type=media.value,
            size=size,
            triage=Triage(
                verdict=verdict.verdict,
                reason=None if verdict.reason is None else verdict.reason.value,
                detail=verdict.detail,
            ),
            page_count=verdict.page_count,
            pdf_permissions=verdict.pdf_permissions,
        )
        return Output(
            rows={"files": [sighting], "documents": [document], "rights": [self._initial_rights(digest)]},
            heads=[HeadUpdate(entity="document", key=digest, producer=triage_key)],
            pages=verdict.page_count,
            label=media.value,
        )

    def _sighting(self, unit: Unit, key: Digest, ctx: StageContext, doc: str, edition: str | None) -> FileRow:
        return make_object(
            FileRow,
            producer=key,
            lineage=Lineage(
                sources=(SourceRef(doc_sha256=doc),), steps=(step(ctx, self, tool="chaos-to-model"),)
            ),
            path=str(unit.inputs["path"]),
            size=unit.inputs["size"],
            mtime_ns=str(unit.inputs["mtime_ns"]),
            doc_sha256=doc,
            edition_sha256=edition,
        )

    def _inspect(self, path: Path, size: int) -> tuple[MediaType, TriageVerdict]:
        if self._sandbox is None:
            found = inspect_file(path, size, self.config)
        else:
            found = self._sandbox.call(
                inspect_file, path, size, self.config, decode=_INSPECTION.validate_python
            )
        return found.media, found.verdict

    def _files(self) -> Iterator[Path]:
        for root in self.roots:
            if self._skipped(root):
                continue
            if root.is_file():
                yield root
                continue
            for directory, subdirectories, files in os.walk(root, followlinks=self.config.follow_symlinks):
                base = Path(directory)
                subdirectories[:] = sorted(name for name in subdirectories if self._wanted(root, base / name))
                for name in sorted(files):
                    path = base / name
                    if self._wanted(root, path) and path.is_file():
                        yield path

    def _wanted(self, root: Path, path: Path) -> bool:
        unfollowed = path.is_symlink() and not self.config.follow_symlinks
        if is_staging(path.name) or unfollowed or self._skipped(path):
            return False
        relative = PurePosixPath(path.relative_to(root).as_posix())
        return not any(relative.full_match(pattern) for pattern in self.config.exclude)

    def _skipped(self, path: Path) -> bool:
        return any(path.is_relative_to(skipped) for skipped in self.skip) and not any(
            path.is_relative_to(kept) or kept.is_relative_to(path) for kept in self.keep
        )

    def _initial_rights(self, digest: str) -> RightsRow:
        return make_event(
            RightsRow,
            id=digest_of({"kind": "rights.initial", "doc_sha256": digest}),
            doc_sha256=digest,
            **self.rights.model_dump(),
            asserted_by=self.name,
            asserted_at=utcnow(),
        )


def _edition_of(digest: str, ctx: StageContext) -> str | None:
    writes = ctx.tables.rows(
        "metadata_writes", MetadataWriteRow, filter=f"action = 'write' AND after_sha256 = {quote(digest)}"
    )
    return writes[0].doc_sha256 if writes else None
