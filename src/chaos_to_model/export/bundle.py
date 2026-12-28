import hashlib
import json
import shutil
import uuid
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from importlib.metadata import version
from pathlib import Path
from types import MappingProxyType
from typing import cast

import duckdb
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from chaos_to_model.adapters.embeddings import Embedder
from chaos_to_model.adapters.generator import probe_model
from chaos_to_model.adapters.signing import key_fingerprint, public_key_path, sign_directory, verify_directory
from chaos_to_model.adapters.tokens import load_tokenizer
from chaos_to_model.config import QUESTIONS as QUESTIONS_PREFIX
from chaos_to_model.config import (
    ExportProfile,
    JudgeConfig,
    SpansConfig,
    WorkspaceConfig,
    questions_recipe,
)
from chaos_to_model.core.curation import AIPREF_VOCABULARY, QUALITY_SIGNAL_SET
from chaos_to_model.core.digest import canonical_json, digest_of, sha256_file
from chaos_to_model.core.errors import ConfigError, IntegrityError
from chaos_to_model.core.lineage import Step
from chaos_to_model.core.synthesis import SPANS, RecipeKind, SetKind
from chaos_to_model.export import verifier
from chaos_to_model.export.cards import (
    Conventions,
    DocumentEntry,
    JudgeSummary,
    Manifest,
    MetadataSummary,
    QualityClassifierSummary,
    RecipeSummary,
    SetsSummary,
    SetSummary,
    SpansSummary,
    Summary,
    TokensSummary,
    croissant,
    dataset_card,
    disclosure,
)
from chaos_to_model.export.decontamination import (
    BenchmarkFile,
    Decontamination,
    Screening,
    VisualAsset,
    benchmark_file,
)
from chaos_to_model.export.records import (
    CHAR_SPAN,
    EXPORT_VERSION,
    METADATA_ISSUED,
    ROTATION,
    ChosenDocument,
    ExportRecord,
    HfImage,
    check_issued,
    clean_metadata,
    created_at_of,
    group_units,
    majority_language,
    make_record,
    make_synthetic_record,
)
from chaos_to_model.export.select import (
    TRAIN,
    Admission,
    Selection,
    Tally,
    admit_synthetic,
    admitted_documents,
    best_editions,
    boilerplate_hashes,
    document_blocks,
    judge_agreements,
    judge_agreements_by_language,
    verdicts_of,
)
from chaos_to_model.export.sets import (
    QUESTIONS,
    RENDERER,
    VARIANTS,
    PairFacts,
    SetRecord,
    SetRow,
    Sets,
    build_sets,
    renderer_digest,
    split_file,
)
from chaos_to_model.export.shards import ID_DTYPE, export_file, write_parquet, write_shards, write_tokens
from chaos_to_model.store.arrow import table_to_rows
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import (
    AssetRow,
    Check,
    ContextRow,
    ExportFile,
    ExportRow,
    QaPairRow,
    QualityClassifierRow,
    SyntheticTextRow,
    make_event,
)
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect

MANIFEST = "manifest.json"
SET_META = "meta.parquet"
DECONTAMINATION = "decontamination.json"
SIGNATURE = "model.sig"
STAGING_PREFIX = ".tmp-"
_CARDS = ("README.md", "croissant.json", "disclosure.json")
_INGESTED = (
    "select strftime(timezone('UTC', min(created_at)), '%Y-%m-%d'), "
    "strftime(timezone('UTC', max(created_at)), '%Y-%m-%d') from t_files "
    "where list_contains(?, doc_sha256) and edition_sha256 is null"
)
_DESCRIBED_WEB = (
    "select coalesce(bool_or(len(list_filter(calls, lambda c: (c.tool = 'web_search' and c.outcome = 'ok') "
    "or c.tool = 'open_url')) > 0), false) from current_descriptions where list_contains(?, doc_sha256)"
)


@dataclass(frozen=True, slots=True)
class ExportResult:
    export_id: str
    profile: str
    path: Path
    rows: Mapping[str, int]
    documents: int
    works: int
    chars: int
    signed: bool
    unchanged: bool
    sets: Mapping[str, int] = field(default_factory=dict[str, int])
    missing_recipes: tuple[str, ...] = ()
    unlisted_recipes: tuple[str, ...] = ()
    judge: JudgeSummary | None = None
    unjudged: int = 0
    tokens: Mapping[str, int] = field(default_factory=dict[str, int])
    excluded: Mapping[str, int] = field(default_factory=dict[str, int])
    unchecked_rights: int = 0
    image_count: int = 0
    set_assets: int = 0
    trainer: str = ""
    verifiers: Mapping[str, int] = field(default_factory=dict[str, int])
    visual_decontaminated: int = 0
    missing_images_pairs: int = 0


@dataclass(frozen=True, slots=True)
class Verification:
    export_id: str
    files: int
    signed_by: str | None


@dataclass(frozen=True, slots=True)
class ExportFileEntry:
    path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True, slots=True)
class ExportAudit:
    directory: Path
    verification: Verification
    profile: str
    toolkit: str
    documents: int
    works: int
    chars: int
    rows_by_split: Mapping[str, int]
    sets_by_kind: Mapping[str, int]
    image_count: int
    set_assets: int
    languages: Mapping[str, int]
    models: tuple[str, ...]
    entries: tuple[ExportFileEntry, ...]
    signature_present: bool
    signature_bytes: int
    total_bytes: int


class _Verifiable(BaseModel):
    model_config = ConfigDict(frozen=True)

    format: str = Field(pattern=r"^chaos-to-model/export/\d+$")
    files: tuple[ExportFile, ...]
    signed_by: str | None


class _AuditShard(BaseModel):
    model_config = ConfigDict(frozen=True)

    path: str
    rows: int | None = None


class _AuditDoc(BaseModel):
    model_config = ConfigDict(frozen=True)

    work_id: str = ""
    chars: int = 0


class _AuditSet(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    splits: dict[str, int] = Field(default_factory=dict[str, int])


class _AuditSets(BaseModel):
    model_config = ConfigDict(frozen=True)

    sets: tuple[_AuditSet, ...] = ()
    assets: tuple[ExportFile, ...] = ()


class _AuditRecipe(BaseModel):
    model_config = ConfigDict(frozen=True)

    generators: tuple[str, ...] = ()


class _AuditMetadata(BaseModel):
    model_config = ConfigDict(frozen=True)

    models: tuple[str, ...] = ()


class _AuditAgreement(BaseModel):
    model_config = ConfigDict(frozen=True)

    judge: str


class _AuditJudge(BaseModel):
    model_config = ConfigDict(frozen=True)

    judges: tuple[_AuditAgreement, ...] = ()


class _AuditSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    profile: str = ""
    toolkit: str = ""
    shards: tuple[_AuditShard, ...] = ()
    documents: tuple[_AuditDoc, ...] = ()
    languages: dict[str, int] = Field(default_factory=dict[str, int])
    image_count: int = 0
    sets: _AuditSets | None = None
    synthesis: tuple[_AuditRecipe, ...] = ()
    metadata: _AuditMetadata = Field(default_factory=_AuditMetadata)
    judge: _AuditJudge | None = None


class _Auditable(_Verifiable):
    summary: _AuditSummary | None = None


@dataclass(slots=True)
class _Assembly:
    name: str
    profile: ExportProfile
    selection: Selection
    tally: Tally = field(default_factory=Tally)
    records: list[ExportRecord] = field(default_factory=list[ExportRecord])
    entries: list[DocumentEntry] = field(default_factory=list[DocumentEntry])
    sets: Sets = field(default_factory=Sets)
    judge: JudgeSummary | None = None
    spans: SpansSummary | None = None
    recipes: list[RecipeSummary] = field(default_factory=list[RecipeSummary])
    missing_recipes: tuple[str, ...] = ()
    unlisted_recipes: tuple[str, ...] = ()
    first_ingested: str | None = None
    last_ingested: str | None = None
    classifier: QualityClassifierRow | None = None
    set_assets: dict[str, bytes] = field(default_factory=dict[str, bytes])


class Exporter:
    def __init__(self, root: Path, config: WorkspaceConfig) -> None:
        self._root = root
        self._config = config

    def _screening(self, profile: ExportProfile) -> Screening | None:
        if not profile.sets or not profile.recipes:
            return None
        settings = self._config.decontamination
        files: list[BenchmarkFile] = []
        items: list[tuple[str, str]] = []
        for named in settings.benchmarks:
            path = (self._root / Path(named).expanduser()).resolve()
            try:
                found, read = benchmark_file(path)
            except (OSError, UnicodeDecodeError, ValueError) as error:
                raise ConfigError(f"[decontamination] benchmarks: {named}: {error}") from error
            files.append(found)
            items.extend(read)
        screening = Screening(benchmarks=tuple(files), items=tuple(items))
        embedding = settings.embedding
        if not embedding.enabled:
            return screening
        ready, detail = probe_model(embedding.base_url, embedding.model)
        if not ready:
            raise ConfigError(
                f"the embedding model is not ready: {detail}; start it, or set [decontamination.embedding] "
                "enabled = false"
            )
        embed = Embedder(
            embedding.base_url, embedding.model, batch=embedding.batch, timeout_s=embedding.timeout_s
        )
        return replace(screening, embed=embed, model=embedding.label, threshold=embedding.threshold)

    def export(self, name: str, out: Path | None = None) -> ExportResult:
        if name not in self._config.exports:
            raise ConfigError(f"no export profile {name!r}; profiles are {sorted(self._config.exports)}")
        profile = self._config.exports[name]
        key = self._signing_key(name, profile)
        signer = None if key is None else key_fingerprint(public_key_path(key))
        screening = self._screening(profile)
        connection = connect(TableStore(self._root))
        objects = ObjectStore(self._root)
        assembly = _assemble(connection, name, profile, self._config, screening, objects=objects)
        if not assembly.records and not assembly.sets.rows and not assembly.sets.alt:
            raise ConfigError(_nothing_selected(assembly))
        base = (out or self._root / "exports") / name
        base.mkdir(parents=True, exist_ok=True)
        for stale in base.glob(f"{STAGING_PREFIX}*"):
            shutil.rmtree(stale)
        staging = base / f"{STAGING_PREFIX}{uuid.uuid4().hex}"
        try:
            bounds = {"shard_rows": profile.shard_rows, "shard_bytes": profile.shard_bytes}
            shards = write_shards(staging, assembly.records, **bounds)
            tokens = (
                write_tokens(staging, assembly.records, load_tokenizer(profile.tokenizer), **bounds)
                if profile.tokens and assembly.records
                else None
            )
            summary = self._summary(connection, assembly, shards, tokens, _write_sets(staging, assembly))
            manifest_bytes = _describe(staging, summary, signer)
            export_id = hashlib.sha256(manifest_bytes).hexdigest()
            final = base / export_id[:16]
            unchanged = final.exists()
            if unchanged:
                shutil.rmtree(staging)
                self._recheck(final, key, export_id)
            else:
                if key is not None:
                    sign_directory(staging, key, staging / SIGNATURE)
                staging.rename(final)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        self._record(export_id, final, summary, signer)
        return ExportResult(
            export_id=export_id,
            profile=name,
            path=final,
            rows=summary.splits,
            documents=len(summary.documents),
            works=summary.works,
            chars=summary.chars,
            signed=key is not None,
            unchanged=unchanged,
            sets={kind.value: len(rows) for kind, rows in sorted(assembly.sets.rows.items())},
            missing_recipes=assembly.missing_recipes,
            unlisted_recipes=assembly.unlisted_recipes,
            judge=assembly.judge,
            unjudged=assembly.tally.synthetic["pairs_unjudged"],
            tokens={} if summary.tokens is None else summary.tokens.splits,
            excluded=summary.excluded,
            unchecked_rights=summary.unchecked_rights,
            image_count=summary.image_count,
            set_assets=len(summary.sets.assets) if summary.sets is not None else 0,
            trainer=summary.sets.trainer if summary.sets is not None else profile.trainer,
            verifiers=_rl_verifiers(assembly.sets),
            visual_decontaminated=(
                summary.sets.decontamination.visual.removed
                if summary.sets is not None
                and summary.sets.decontamination is not None
                and summary.sets.decontamination.visual is not None
                else 0
            ),
            missing_images_pairs=assembly.tally.synthetic["pairs_missing_images"],
        )

    def verify(self, directory: Path, public_key: Path | None = None) -> Verification:
        try:
            manifest_bytes = (directory / MANIFEST).read_bytes()
        except FileNotFoundError:
            raise IntegrityError(f"{directory} has no {MANIFEST}; it is not an export") from None
        try:
            manifest = _Verifiable.model_validate_json(manifest_bytes)
        except ValidationError as error:
            raise IntegrityError(f"{directory / MANIFEST} is not a valid manifest: {error}") from None
        expected = {file.path: file for file in manifest.files}
        present = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}
        present -= {MANIFEST, SIGNATURE}
        if present != set(expected):
            missing, extra = sorted(set(expected) - present), sorted(present - set(expected))
            raise IntegrityError(
                f"{directory} differs from its manifest: missing {missing}, unexpected {extra}"
            )
        for path, file in sorted(expected.items()):
            if sha256_file(directory / path) != file.sha256:
                raise IntegrityError(f"{path} does not match its SHA-256 in the manifest")
        if manifest.signed_by is not None:
            key = public_key or public_key_path(self._config.signing.path)
            if not key.is_file():
                raise ConfigError(f"the export is signed; no public key at {key} to check it with")
            if key_fingerprint(key) != manifest.signed_by:
                raise IntegrityError(f"the export was signed by key {manifest.signed_by[:16]}…, not by {key}")
            if not (directory / SIGNATURE).is_file():
                raise IntegrityError(f"{directory} is signed, but its {SIGNATURE} is missing")
            verify_directory(directory, key, directory / SIGNATURE)
        return Verification(
            export_id=hashlib.sha256(manifest_bytes).hexdigest(),
            files=len(expected),
            signed_by=manifest.signed_by,
        )

    def audit(self, directory: Path, public_key: Path | None = None) -> ExportAudit:
        verification = self.verify(directory, public_key=public_key)
        manifest_bytes = (directory / MANIFEST).read_bytes()
        parsed = _Auditable.model_validate_json(manifest_bytes)
        summary = parsed.summary or _AuditSummary()
        splits = Counter[str]()
        for shard in summary.shards:
            splits[shard.path.removeprefix("data/").split("-")[0]] += shard.rows or 0
        entries = tuple(
            ExportFileEntry(
                path=entry.path,
                size_bytes=(directory / entry.path).stat().st_size,
                sha256=entry.sha256,
            )
            for entry in sorted(parsed.files, key=lambda item: item.path)
        )
        sig_path = directory / SIGNATURE
        signature_present = sig_path.is_file()
        signature_bytes = sig_path.stat().st_size if signature_present else 0
        sets = summary.sets or _AuditSets()
        judge = summary.judge or _AuditJudge()
        models = tuple(
            sorted(
                {
                    *(gen for recipe in summary.synthesis for gen in recipe.generators),
                    *summary.metadata.models,
                    *(agreement.judge for agreement in judge.judges),
                }
            )
        )
        return ExportAudit(
            directory=directory,
            verification=verification,
            profile=summary.profile,
            toolkit=summary.toolkit,
            documents=len(summary.documents),
            works=len({doc.work_id for doc in summary.documents}),
            chars=sum(doc.chars for doc in summary.documents),
            rows_by_split=dict(sorted(splits.items())),
            sets_by_kind=dict(sorted((each.name, sum(each.splits.values())) for each in sets.sets)),
            image_count=summary.image_count,
            set_assets=len(sets.assets),
            languages=dict(sorted(summary.languages.items())),
            models=models,
            entries=entries,
            signature_present=signature_present,
            signature_bytes=signature_bytes,
            total_bytes=sum(entry.size_bytes for entry in entries) + len(manifest_bytes) + signature_bytes,
        )

    def _recheck(self, final: Path, key: Path | None, export_id: str) -> None:
        if self.verify(final, None if key is None else public_key_path(key)).export_id != export_id:
            raise IntegrityError(f"{final / MANIFEST} is not the manifest this export writes")

    def _licenses(self, name: str) -> dict[str, str]:
        licenses = dict(self._config.generator_licenses)
        if self._config.exports[name].questions is not None:
            writer = self._config.question_writer(name)
            licenses[writer.label] = writer.license
        return licenses

    def _signing_key(self, name: str, profile: ExportProfile) -> Path | None:
        if not profile.sign:
            return None
        key = self._config.signing.path
        missing = [path for path in (key, public_key_path(key)) if not path.is_file()]
        if missing:
            raise ConfigError(
                f"profile {name!r} signs its exports, but the signing key pair is incomplete: no "
                f"{' or '.join(str(path) for path in missing)} (the private key and its public key); "
                "run `c2m keygen`, or set sign = false in the profile"
            )
        return key

    def _summary(
        self,
        connection: duckdb.DuckDBPyConnection,
        assembly: _Assembly,
        shards: tuple[ExportFile, ...],
        tokens: tuple[ExportFile, ...] | None,
        sets: SetsSummary | None,
    ) -> Summary:
        languages = Counter[str]()
        for record in assembly.records:
            languages[record.language] += record.chars
        tokenizer = load_tokenizer(assembly.profile.tokenizer)
        return Summary(
            profile=assembly.name,
            policy=assembly.profile,
            toolkit=f"chaos-to-model {version('chaos-to-model')}",
            shards=shards,
            documents=tuple(assembly.entries),
            languages=dict(sorted(languages.items())),
            excluded=dict(sorted((assembly.selection.excluded | dict(assembly.tally.excluded)).items())),
            dropped_blocks=dict(sorted(assembly.tally.dropped.items())),
            redactions=dict(sorted(assembly.tally.redactions.items())),
            first_ingested=assembly.first_ingested,
            last_ingested=assembly.last_ingested,
            synthetic_rows=sum(record.synthesis is not None for record in assembly.records),
            synthetic_chars=sum(record.chars for record in assembly.records if record.synthesis is not None),
            synthesis=tuple(assembly.recipes),
            synthetic_excluded=dict(sorted(assembly.tally.synthetic.items())),
            generator_licenses={
                generator: licenses[generator]
                for recipe in assembly.recipes
                for generator in recipe.generators
                if generator in (licenses := self._licenses(assembly.name))
            },
            sets=sets,
            quality_classifier=_classifier_summary(assembly),
            conventions=Conventions(
                export_version=EXPORT_VERSION,
                offsets="codepoint",
                char_span=CHAR_SPAN,
                bbox_unit="pt",
                coord_origin="TOPLEFT",
                rotation=ROTATION,
                tokenizer=tokenizer.name,
                tokenizer_sha256=tokenizer.sha256,
                quality_signal_set=QUALITY_SIGNAL_SET,
                aipref_vocabulary=AIPREF_VOCABULARY,
                metadata_issued=METADATA_ISSUED,
            ),
            metadata=_metadata_summary(connection, assembly),
            judge=assembly.judge if assembly.judge is not None and assembly.judge.judges else None,
            tokens=None
            if tokens is None
            else TokensSummary(dtype=ID_DTYPE, end_of_text=tokenizer.end_of_text, files=tokens),
            image_count=sum(len(record.images) for record in assembly.records if record.images),
        )

    def _record(self, export_id: str, final: Path, summary: Summary, signer: str | None) -> None:
        event = make_event(
            ExportRow,
            export_id=export_id,
            profile=summary.profile,
            path=str(final),
            rows=summary.rows,
            documents=tuple(entry.doc_sha256 for entry in summary.documents),
            works=summary.works,
            chars=summary.chars,
            files=Manifest.model_validate_json((final / MANIFEST).read_bytes()).files,
            signed_by=signer,
        )
        TableStore(self._root).insert_if_absent("exports", [event])


CLASSIFIER_VERSION_HEX = 16


def _classifier(connection: duckdb.DuckDBPyConnection, name: str | None) -> QualityClassifierRow | None:
    if name is None:
        return None
    query = "select * from t_quality_classifiers where name = ? order by created_at, id limit 1"
    rows = table_to_rows(connection.execute(query, [name]).to_arrow_table(), QualityClassifierRow)
    if not rows:
        raise ConfigError(
            f"[quality] classifier names {name!r}, which no `c2m quality train` stored: train it, or unset it"
        )
    return rows[0]


_EXT_BY_MIME = {
    "image/png": "png",
    "image/webp": "webp",
    "image/jpeg": "jpg",
}


def _document_assets(
    connection: duckdb.DuckDBPyConnection,
    doc_sha256: str,
    profile: ExportProfile,
    objects: ObjectStore | None,
) -> dict[str, HfImage]:
    if objects is None:
        return {}
    rows = table_to_rows(
        connection.execute(
            "select * from current_assets where doc_sha256 = ?", [doc_sha256]
        ).to_arrow_table(),
        AssetRow,
    )
    resolved: dict[str, HfImage] = {}
    for asset in rows:
        if profile.honor_optouts and asset.effective_rights == "notAllowed":
            continue
        if not objects.exists(asset.asset_sha256):
            continue
        ext = _EXT_BY_MIME.get(asset.mime_type, "png")
        resolved[asset.asset_sha256] = HfImage(
            bytes=objects.read_bytes(asset.asset_sha256),
            path=f"assets/{asset.asset_sha256}.{ext}",
        )
    return resolved


def _assemble(  # noqa: PLR0913
    connection: duckdb.DuckDBPyConnection,
    name: str,
    profile: ExportProfile,
    config: WorkspaceConfig,
    screening: Screening | None = None,
    *,
    objects: ObjectStore | None = None,
) -> _Assembly:
    admission = admitted_documents(connection, profile)
    assembly = _Assembly(
        name=name,
        profile=profile,
        selection=best_editions(admission),
        classifier=_classifier(connection, config.quality.classifier),
    )
    found = assembly.classifier
    scored_by = None if found is None else (found.name, found.weights_sha256[:CLASSIFIER_VERSION_HEX])
    classifier = None if scored_by is None else scored_by[0]
    export_step = Step(
        op="export",
        op_version=EXPORT_VERSION,
        tool=f"chaos-to-model@{version('chaos-to-model')}",
        model=None,
        config_sha256=digest_of(profile),
        run_id=f"export:{name}",
    )
    boilerplate = boilerplate_hashes(connection, profile)
    current = _Current(connection, profile, boilerplate)
    corpus = () if profile.control_work is not None else assembly.selection.chosen
    for chosen in corpus:
        tokenizer = load_tokenizer(profile.tokenizer)
        metadata, dropped = clean_metadata(chosen.metadata, config.pii.phone_regions)
        document = replace(chosen, metadata=metadata)
        blocks = document_blocks(
            connection, document.doc_sha256, profile, boilerplate, assembly.tally, classifier=classifier
        )
        current.blocks[document.doc_sha256] = frozenset(block.block_id for block in blocks)
        assets = _document_assets(connection, document.doc_sha256, profile, objects)
        made = [
            make_record(unit, document, export_step, tokenizer=tokenizer, classifier=scored_by, assets=assets)
            for unit in group_units(blocks, unit=profile.unit, min_chars=profile.min_chars)
        ]
        rows = [row for row in made if row.chars >= profile.min_chars or row.images]
        if rows:
            assembly.records.extend(rows)
            assembly.tally.metadata += dropped
        else:
            assembly.tally.excluded["too_short"] += 1
    if profile.recipes:
        licenses = config.generator_licenses
        assembly.records.extend(
            _synthetic(connection, assembly, admission, current, export_step, licenses=licenses)
        )
    if (profile.recipes and profile.sets) or profile.questions is not None:
        recipe_kinds = {recipe_name: recipe.kind for recipe_name, recipe in config.recipes.items()}
        pairs = _pairs(
            connection,
            assembly,
            admission,
            current,
            config.judge,
            objects=objects,
            recipe_kinds=recipe_kinds,
        )
        assembly.sets = build_sets(pairs, profile, export_step, screening)
    assembly.missing_recipes, assembly.unlisted_recipes = _recipes(connection, profile)
    assembly.records.sort(key=lambda row: (row.split, row.work_id, row.doc_sha256, row.synthesis is not None))
    assembly.entries = _entries(assembly, admission)
    ingested = connection.execute(_INGESTED, [[entry.doc_sha256 for entry in assembly.entries]]).fetchone()
    assembly.first_ingested, assembly.last_ingested = ingested or (None, None)
    if assembly.last_ingested is not None:
        today = date.fromisoformat(assembly.last_ingested)
        created = {document.doc_sha256: document.created for document in assembly.selection.chosen}
        assembly.records = [
            _dates_checked(record, today, created.get(record.doc_sha256)) for record in assembly.records
        ]
    return assembly


def _dates_checked(record: ExportRecord, today: date, created: str | None) -> ExportRecord:
    if record.metadata is None:
        return record
    checked = check_issued(record.metadata, today)
    created_at = created_at_of(checked, created, today)
    if checked is record.metadata and created_at == record.created_at:
        return record
    return record.model_copy(update={"metadata": checked, "created_at": created_at})


def _metadata_summary(connection: duckdb.DuckDBPyConnection, assembly: _Assembly) -> MetadataSummary:
    described = [
        (record.doc_sha256, record.metadata)
        for record in assembly.records
        if record.metadata is not None and record.metadata.sources.described
    ]
    documents = sorted({doc for doc, _ in described})
    web = connection.execute(_DESCRIBED_WEB, [documents]).fetchone()
    return MetadataSummary(
        described_rows=len(described),
        described_documents=len(documents),
        models=tuple(sorted({model for _, metadata in described if (model := metadata.described_by)})),
        web_lookup=bool(web and web[0]),
        dropped=assembly.tally.metadata,
    )


def _counts(report: Decontamination) -> Decontamination:
    embedding = None if report.embedding is None else report.embedding.model_copy(update={"hits": ()})
    visual = None if report.visual is None else report.visual.model_copy(update={"hits": ()})
    return report.model_copy(update={"hits": (), "embedding": embedding, "visual": visual})


def _classifier_summary(assembly: _Assembly) -> QualityClassifierSummary | None:
    found = assembly.classifier
    if found is None:
        return None
    return QualityClassifierSummary(
        name=found.name,
        version=found.weights_sha256[:CLASSIFIER_VERSION_HEX],
        weights_sha256=found.weights_sha256,
        rubric_id=found.rubric_id,
        labeller=found.labeller,
        labels=found.labels,
        metrics=found.metrics,
        scored_rows=sum(record.quality_score is not None for record in assembly.records),
    )


def _entries(assembly: _Assembly, admission: Admission) -> list[DocumentEntry]:
    rows: defaultdict[str, list[ExportRecord]] = defaultdict(list)
    for record in assembly.records:
        rows[record.doc_sha256].append(record)
    rows_of_sets = (*assembly.sets.rows.values(), assembly.sets.alt)
    sources = {doc for kind in rows_of_sets for row in kind for doc in row.meta.doc_sha256s}
    return [_entry(admission.documents[doc], rows[doc]) for doc in sorted(rows.keys() | sources)]


@dataclass(slots=True)
class _Current:
    connection: duckdb.DuckDBPyConnection
    profile: ExportProfile
    boilerplate: frozenset[str]
    blocks: dict[str, frozenset[str]] = field(default_factory=dict[str, frozenset[str]])

    def holds(self, doc: str, block_ids: Sequence[str]) -> bool:
        if doc not in self.blocks:
            found = document_blocks(self.connection, doc, self.profile, self.boilerplate, Tally())
            self.blocks[doc] = frozenset(block.block_id for block in found)
        return self.blocks[doc].issuperset(block_ids)


_PASSAGE_BLOCKS = "select id, block_ids from current_contexts where policy = ?"
_SYNTHETIC_TEXTS = (
    "select t.* from current_synthetic_texts t join current_contexts c on c.id = t.context_id "
    "where t.accepted and c.policy = ? and list_contains(?, t.recipe) order by t.id"
)


def _synthetic(  # noqa: PLR0913
    connection: duckdb.DuckDBPyConnection,
    assembly: _Assembly,
    admission: Admission,
    current: _Current,
    export_step: Step,
    *,
    licenses: Mapping[str, str],
) -> list[ExportRecord]:
    profile, tally = assembly.profile, assembly.tally
    policy = digest_of(profile.view)
    passages = dict(connection.execute(_PASSAGE_BLOCKS, [policy]).fetchall())
    found = connection.execute(_SYNTHETIC_TEXTS, [policy, list(profile.recipes)])
    records: dict[str, tuple[ExportRecord, SyntheticTextRow]] = {}
    for row in table_to_rows(found.to_arrow_table(), SyntheticTextRow):
        document = admission.documents.get(row.doc_sha256)
        if document is None:
            tally.synthetic["not_admitted"] += 1
            continue
        if not current.holds(row.doc_sha256, passages[row.context_id]):
            tally.synthetic["stale"] += 1
            continue
        record = make_synthetic_record(
            row,
            document,
            export_step,
            tokenizer=load_tokenizer(profile.tokenizer),
            generator_license=licenses.get(f"{row.generator_model}@{row.revision}"),
        )
        records[record.id] = (record, row)
    kept = admit_synthetic(
        [record for record, _ in records.values()],
        train_chars=sum(record.chars for record in assembly.records if record.split == TRAIN),
        share=profile.max_synthetic_share,
        tally=tally,
    )
    assembly.recipes.extend(_recipe_summaries([records[record.id][1] for record in kept]))
    return kept


_VETTINGS = 'select candidate_id, "check".name, "check".passed from current_vettings order by 1, 2'
_QA_PAIRS = (
    "select p.* from current_qa_pairs p join current_contexts c on c.id = p.context_id "
    "where p.accepted and c.policy = ? and list_contains(?, p.recipe) order by p.id"
)
_PAIR_CONTEXTS = (
    "select c.* from current_contexts c where c.policy = $policy and c.id in "
    "(select p.context_id from current_qa_pairs p where p.accepted and list_contains($recipes, p.recipe) "
    "union select p.partner_context_id from current_qa_pairs p "
    "where p.accepted and list_contains($recipes, p.recipe) and p.partner_context_id is not null)"
)
_RECIPES_WITH_OUTPUT = (
    "select distinct t.recipe from current_synthetic_texts t join current_contexts c on c.id = t.context_id "
    "where t.accepted and c.policy = $policy union "
    "select distinct p.recipe from current_qa_pairs p join current_contexts c on c.id = p.context_id "
    "where p.accepted and c.policy = $policy"
)


@dataclass(frozen=True, slots=True)
class _Judging:
    summary: JudgeSummary | None
    verdicts: Mapping[tuple[str, str], Check]
    judges: Mapping[str, tuple[str, ...]]
    ungated: Counter[str] = field(default_factory=Counter[str])

    @classmethod
    def read(cls, connection: duckdb.DuckDBPyConnection, policy: JudgeConfig) -> "_Judging":
        agreements = judge_agreements(connection)
        gate = policy.gate
        if not agreements:
            return cls(
                JudgeSummary(
                    judges=(),
                    trusted=(),
                    min_labels=gate.min_labels,
                    min_kappa=gate.min_kappa,
                    licenses={},
                    min_ac1=gate.min_ac1,
                    per_language_labels=gate.per_language_labels,
                    min_specificity=gate.min_specificity,
                    min_negatives=gate.min_negatives,
                    languages=(),
                    trusted_languages={},
                    max_position_bias=gate.max_position_bias,
                ),
                {},
                {},
            )
        by_language = judge_agreements_by_language(connection)
        trusted_languages = {
            agreement.judge_id: languages
            for agreement in agreements
            if (
                languages := gate.languages(
                    agreement, tuple(found for found in by_language if found.judge_id == agreement.judge_id)
                )
            )
        }
        judges: dict[str, list[str]] = {}
        for judge_id, languages in sorted(trusted_languages.items()):
            for language in languages:
                judges.setdefault(language, []).append(judge_id)
        summary = JudgeSummary(
            judges=agreements,
            trusted=tuple(sorted(trusted_languages)),
            min_labels=gate.min_labels,
            min_kappa=gate.min_kappa,
            licenses={
                agreement.judge: policy.license for agreement in agreements if agreement.judge == policy.label
            },
            min_ac1=gate.min_ac1,
            per_language_labels=gate.per_language_labels,
            min_specificity=gate.min_specificity,
            min_negatives=gate.min_negatives,
            languages=by_language,
            trusted_languages=trusted_languages,
            max_position_bias=gate.max_position_bias,
        )
        verdicts = verdicts_of(connection, trusted_languages) if trusted_languages else {}
        return cls(summary, verdicts, {language: tuple(ids) for language, ids in judges.items()})

    def judged(self, pair: QaPairRow, tally: Tally) -> QaPairRow | None:
        judges = self.judges.get(pair.language, ())
        if not judges:
            if self.summary is not None:
                self.ungated[pair.language] += 1
            return pair
        verdict = next(
            (found for judge_id in judges if (found := self.verdicts.get((judge_id, pair.id))) is not None),
            None,
        )
        if verdict is None or not verdict.passed:
            tally.synthetic["pairs_unjudged" if verdict is None else "pairs_unsupported"] += 1
            return None
        return pair.model_copy(update={"checks": (*pair.checks, verdict)})

    @property
    def outcome(self) -> JudgeSummary | None:
        if self.summary is None:
            return None
        return self.summary.model_copy(update={"ungated": dict(sorted(self.ungated.items()))})


def _load_doc_assets(
    connection: duckdb.DuckDBPyConnection,
    doc: str,
    profile: ExportProfile,
    objects: ObjectStore,
) -> dict[str, tuple[HfImage, VisualAsset]]:
    rows = table_to_rows(
        connection.execute("select * from current_assets where doc_sha256 = ?", [doc]).to_arrow_table(),
        AssetRow,
    )
    found: dict[str, tuple[HfImage, VisualAsset]] = {}
    for asset in rows:
        if (profile.honor_optouts and asset.effective_rights == "notAllowed") or not objects.exists(
            asset.asset_sha256
        ):
            continue
        ext = _EXT_BY_MIME.get(asset.mime_type, "png")
        img = HfImage(bytes=objects.read_bytes(asset.asset_sha256), path=f"assets/{asset.asset_sha256}.{ext}")
        found[asset.asset_sha256] = (img, VisualAsset(asset_sha256=asset.asset_sha256, phash=asset.phash64))
    return found


@dataclass(slots=True)
class _PairAssets:
    connection: duckdb.DuckDBPyConnection
    profile: ExportProfile
    objects: ObjectStore | None
    staged: dict[str, bytes]
    cache: dict[str, dict[str, tuple[HfImage, VisualAsset]]] = field(default_factory=dict)

    def resolve(
        self, context: ContextRow, partner: tuple[ContextRow, ChosenDocument] | None
    ) -> tuple[tuple[str, ...], tuple[VisualAsset, ...]]:
        if self.objects is None:
            return (), ()
        ids = [*(context.asset_ids or ()), *((partner[0].asset_ids or ()) if partner is not None else ())]
        if not ids:
            return (), ()
        docs = [context.doc_sha256, *((partner[0].doc_sha256,) if partner is not None else ())]
        for doc in docs:
            if doc not in self.cache:
                self.cache[doc] = _load_doc_assets(self.connection, doc, self.profile, self.objects)
        images: list[str] = []
        visuals: list[VisualAsset] = []
        for asset_id in dict.fromkeys(ids):
            entry = next((self.cache[doc][asset_id] for doc in docs if asset_id in self.cache[doc]), None)
            if entry is None:
                continue
            img, visual = entry
            images.append(img.path)
            visuals.append(visual)
            self.staged[img.path] = img.bytes
        return tuple(images), tuple(visuals)


_MULTIMODAL_QA_RECIPES = frozenset(
    {
        RecipeKind.INTERLEAVED_QA.value,
        RecipeKind.CROSS_MODAL_BRIDGE.value,
        RecipeKind.VISUAL_SOLVE.value,
        RecipeKind.VISUAL_GROUND.value,
        RecipeKind.CONTRASTIVE_ABSTAIN.value,
    }
)


def _is_multimodal_pair(pair: QaPairRow, recipe_kinds: Mapping[str, str]) -> bool:
    if pair.recipe in _MULTIMODAL_QA_RECIPES:
        return True
    if recipe_kinds.get(pair.recipe) in _MULTIMODAL_QA_RECIPES:
        return True
    return any(facet.name == "multimodal" for facet in pair.facets)


def _pairs(  # noqa: PLR0913
    connection: duckdb.DuckDBPyConnection,
    assembly: _Assembly,
    admission: Admission,
    current: _Current,
    judge: JudgeConfig,
    *,
    objects: ObjectStore | None = None,
    recipe_kinds: Mapping[str, str] = MappingProxyType({}),
) -> list[PairFacts]:
    profile = assembly.profile
    alt = questions_recipe(assembly.name)
    recipes = [
        *(profile.recipes if profile.sets else ()),
        *((alt,) if profile.questions is not None else ()),
    ]
    policy = digest_of(profile.view)
    pairs = table_to_rows(connection.execute(_QA_PAIRS, [policy, recipes]).to_arrow_table(), QaPairRow)
    if not pairs:
        return []
    judging = _Judging.read(connection, judge) if profile.judge else _Judging(None, {}, {})
    vetted: dict[str, dict[str, bool]] = defaultdict(dict)
    for pair_id, check, passed in connection.execute(_VETTINGS).fetchall():
        vetted[pair_id][check] = passed
    passages = connection.execute(_PAIR_CONTEXTS, {"policy": policy, "recipes": recipes}).to_arrow_table()
    contexts = {context.id: context for context in table_to_rows(passages, ContextRow)}
    resolver = _PairAssets(connection, profile, objects, assembly.set_assets)
    found: list[PairFacts] = []
    for pair in pairs:
        document = admission.documents.get(pair.doc_sha256)
        if document is None:
            assembly.tally.synthetic["pairs_not_admitted"] += 1
            continue
        context = contexts[pair.context_id]
        if not current.holds(pair.doc_sha256, context.block_ids):
            assembly.tally.synthetic["pairs_stale"] += 1
            continue
        partner = _partner_of(
            pair, document, contexts=contexts, admission=admission, current=current, tally=assembly.tally
        )
        if pair.partner_context_id is not None and partner is None:
            continue
        if (judged := judging.judged(pair, assembly.tally)) is not None:
            if _is_multimodal_pair(judged, recipe_kinds):
                images, visuals = resolver.resolve(context, partner)
                if not images:
                    assembly.tally.synthetic["pairs_missing_images"] += 1
                    continue
            else:
                images, visuals = (), ()
            verifier_type = next(
                (facet.value for facet in judged.facets if facet.name == "verifier_type"), None
            )
            found.append(
                PairFacts(
                    pair=judged,
                    context=context,
                    document=document,
                    vetted=vetted.get(pair.id, {}),
                    partner=partner,
                    source="alt" if pair.recipe == alt else "own",
                    images=images,
                    visual_assets=visuals,
                    verifier_type=verifier_type,
                )
            )
    assembly.judge = judging.outcome
    assembly.spans = spans_summary(connection, [facts.pair for facts in found])
    assembly.recipes.extend(_recipe_summaries([facts.pair for facts in found], recipe_kinds))
    return found


def _partner_of(  # noqa: PLR0913
    pair: QaPairRow,
    document: ChosenDocument,
    *,
    contexts: Mapping[str, ContextRow],
    admission: Admission,
    current: _Current,
    tally: Tally,
) -> tuple[ContextRow, ChosenDocument] | None:
    if pair.partner_context_id is None or pair.partner_doc_sha256 is None:
        return None
    partner = contexts.get(pair.partner_context_id)
    second = admission.documents.get(pair.partner_doc_sha256)
    if partner is None or second is None or not current.holds(second.doc_sha256, partner.block_ids):
        tally.synthetic["bridges_partner_stale"] += 1
        return None
    if second.split != document.split:
        tally.synthetic["bridges_across_splits"] += 1
        return None
    return partner, second


_RUN_CONFIGS = (
    "select run_id, config_json from t_runs where run_id in (select unnest(?::varchar[])) order by 1"
)
UNRECORDED = "unrecorded"


def spans_summary(connection: duckdb.DuckDBPyConnection, pairs: Sequence[QaPairRow]) -> SpansSummary | None:
    checked, unchecked = Counter[str](), Counter[str]()
    runs: set[str] = set()
    for pair in pairs:
        if any(check.name == SPANS for check in pair.checks):
            checked[pair.language] += 1
            runs.add(pair.lineage.steps[-1].run_id)
        else:
            unchecked[pair.language] += 1
    if not checked:
        return None
    checkers: dict[str, str] = {}
    opinions: dict[str, str] = {}
    configs = dict(connection.execute(_RUN_CONFIGS, [sorted(runs)]).fetchall())
    for run in sorted(runs):
        try:
            spans = SpansConfig.model_validate(json.loads(configs[run])["spans"])
        except (KeyError, ValueError):
            checkers[UNRECORDED] = UNRECORDED
            continue
        checkers[spans.label] = spans.license
        if (opinion := spans.second_opinion) is not None:
            opinions[opinion.label] = opinion.license
    return SpansSummary(
        checkers=dict(sorted(checkers.items())),
        second_opinions=dict(sorted(opinions.items())),
        checked=dict(sorted(checked.items())),
        unchecked=dict(sorted(unchecked.items())),
    )


def _recipes(
    connection: duckdb.DuckDBPyConnection, profile: ExportProfile
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    found = connection.execute(_RECIPES_WITH_OUTPUT, {"policy": digest_of(profile.view)}).fetchall()
    present = {name for (name,) in found if not name.startswith(f"{QUESTIONS_PREFIX}.")}
    return tuple(sorted(set(profile.recipes) - present)), tuple(sorted(present - set(profile.recipes)))


type _Made = SyntheticTextRow | QaPairRow


def _recipe_summaries(
    rows: Sequence[_Made], recipe_kinds: Mapping[str, str] = MappingProxyType({})
) -> list[RecipeSummary]:
    names = sorted({row.recipe for row in rows})
    return [recipe_summary(name, [row for row in rows if row.recipe == name], recipe_kinds) for name in names]


def recipe_summary(
    name: str, rows: Sequence[_Made], recipe_kinds: Mapping[str, str] = MappingProxyType({})
) -> RecipeSummary:
    first = rows[0]
    passed = set[str].intersection(*({check.name for check in row.checks if check.passed} for row in rows))
    kind = (
        first.kind.value
        if isinstance(first, SyntheticTextRow)
        else recipe_kinds.get(name, RecipeKind.QA.value)
    )
    return RecipeSummary(
        name=name,
        kind=kind,
        generators=tuple(sorted({f"{row.generator_model}@{row.revision}" for row in rows})),
        prompt_ids=tuple(sorted({row.prompt_id for row in rows})),
        rows=len(rows),
        checks=tuple(sorted(passed)),
    )


def _rl_verifiers(sets: Sets) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in sets.rows.get(SetKind.RL, ()):
        vtype: object = row.row.get("verifier_type")
        if not isinstance(vtype, str) or not vtype:
            extra = row.row.get("extra_info")
            vtype = (
                cast("Mapping[str, object]", extra).get("verifier_type")
                if isinstance(extra, Mapping)
                else None
            )
        counts[vtype if isinstance(vtype, str) and vtype else "exact"] += 1
    return dict(sorted(counts.items()))


def _write_sets(staging: Path, assembly: _Assembly) -> SetsSummary | None:
    sets = assembly.sets
    written: list[SetSummary] = []
    for kind in (kind for kind in SetKind if kind in sets.rows):
        rows = sets.rows[kind]
        folder = staging / kind.value
        folder.mkdir(parents=True)
        files: list[ExportFile] = []
        splits: dict[str, int] = {}
        for split in sorted({row.split for row in rows}):
            chosen = [row for row in rows if row.split == split]
            files.append(_write_rows(staging, folder / f"{split_file(split)}.jsonl", chosen))
            splits[split] = len(chosen)
        files.append(_write_meta(staging, folder, rows))
        if kind is SetKind.RL:
            scorer = folder / "verifier.py"
            scorer.write_bytes(Path(verifier.__file__).read_bytes())
            files.append(export_file(staging, scorer, None))
        written.append(SetSummary(name=kind, files=tuple(files), splits=splits))
    alt = _write_rl(staging, QUESTIONS, sets.alt)
    if not written and not alt:
        return None
    staged_assets = _write_set_assets(staging, assembly)
    return SetsSummary(
        renderer=RENDERER,
        renderer_sha256=renderer_digest(),
        trainer=assembly.profile.trainer,
        verifier=verifier.VERIFIER if SetKind.RL in sets.rows else None,
        abstention=dict(sorted(sets.abstention.items())),
        variation=dict(sorted(sets.variation.items())),
        vetting=dict(sorted(sets.vetting.items())),
        questions=dict(sorted(sets.questions.items())),
        spans=assembly.spans,
        decontamination=None if sets.decontamination is None else _counts(sets.decontamination),
        decontaminated=write_decontamination(staging, sets),
        variants=_write_rl(staging, VARIANTS, sets.variants),
        sets=tuple(written),
        alt=alt,
        alt_questions=dict(sorted(sets.alt_tally.items())),
        assets=staged_assets,
    )


def _message_asset_paths(messages: object) -> Iterator[str]:
    if not isinstance(messages, list):
        return
    for message in cast("list[object]", messages):
        if not isinstance(message, Mapping):
            continue
        content = cast("Mapping[str, object]", message).get("content")
        if not isinstance(content, list):
            continue
        for part in cast("list[object]", content):
            if not isinstance(part, Mapping):
                continue
            mapping = cast("Mapping[str, object]", part)
            if mapping.get("type") != "image_url":
                continue
            image_url = mapping.get("image_url")
            if isinstance(image_url, Mapping):
                url = cast("Mapping[str, object]", image_url).get("url")
                if isinstance(url, str):
                    yield url


def _row_asset_paths(row: Mapping[str, object]) -> Iterator[str]:
    for key in ("images", "images_rejected"):
        items = row.get(key)
        if isinstance(items, list | tuple):
            for rel in cast("Sequence[object]", items):
                yield str(rel)
    for key in ("messages", "prompt"):
        yield from _message_asset_paths(row.get(key))
    nested = row.get("input")
    if isinstance(nested, Mapping):
        yield from _message_asset_paths(cast("Mapping[str, object]", nested).get("messages"))


def _write_set_assets(staging: Path, assembly: _Assembly) -> tuple[ExportFile, ...]:
    if not assembly.set_assets:
        return ()
    referenced: set[str] = set()
    for rows in (*assembly.sets.rows.values(), assembly.sets.variants, assembly.sets.alt):
        for row in rows:
            referenced.update(_row_asset_paths(row.row))
    written: list[ExportFile] = []
    for rel in sorted(referenced):
        payload = assembly.set_assets.get(rel)
        if payload is None:
            continue
        target = staging / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        written.append(export_file(staging, target, None))
    return tuple(written)


def write_decontamination(staging: Path, sets: Sets) -> ExportFile | None:
    if sets.decontamination is None:
        return None
    report = sets.decontamination
    path = staging / DECONTAMINATION
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    hits = (
        len(report.hits)
        + (len(report.embedding.hits) if report.embedding is not None else 0)
        + (len(report.visual.hits) if report.visual is not None else 0)
    )
    return export_file(staging, path, hits)


def _write_rl(staging: Path, name: str, rows: Sequence[SetRow]) -> tuple[ExportFile, ...]:
    if not rows:
        return ()
    folder = staging / name
    folder.mkdir(parents=True)
    path = folder / f"{SetKind.RL.value}.jsonl"
    return _write_rows(staging, path, rows), _write_meta(staging, folder, rows)


def _write_rows(staging: Path, path: Path, rows: Sequence[SetRow]) -> ExportFile:
    lines = (json.dumps(row.row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
    path.write_bytes("".join(lines).encode())
    return export_file(staging, path, len(rows))


def _write_meta(staging: Path, folder: Path, rows: Sequence[SetRow]) -> ExportFile:
    write_parquet(folder / SET_META, [row.meta for row in rows], SetRecord)
    return export_file(staging, folder / SET_META, len(rows))


def _entry(document: ChosenDocument, rows: Sequence[ExportRecord]) -> DocumentEntry:
    return DocumentEntry(
        doc_sha256=document.doc_sha256,
        work_id=document.work_id,
        split=document.split,
        media_type=document.media_type,
        language=majority_language((row.chars, row.language) for row in rows)
        if rows
        else document.language or "und",
        rows=len(rows),
        chars=sum(row.chars for row in rows),
        rights=document.rights,
        sensitivity=document.sensitivity,
        synthetic_chars=sum(row.chars for row in rows if row.synthesis is not None),
    )


def _describe(staging: Path, summary: Summary, signed_by: str | None) -> bytes:
    (staging / "README.md").write_text(dataset_card(summary), encoding="utf-8")
    for name, content in (("croissant.json", croissant(summary)), ("disclosure.json", disclosure(summary))):
        (staging / name).write_text(
            json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    cards = tuple(export_file(staging, staging / name, None) for name in _CARDS)
    sets = () if summary.sets is None else summary.sets.files
    tokens = () if summary.tokens is None else summary.tokens.files
    files = tuple(sorted((*summary.shards, *tokens, *sets, *cards), key=lambda file: file.path))
    manifest_bytes = canonical_json(Manifest(summary=summary, files=files, signed_by=signed_by))
    (staging / MANIFEST).write_bytes(manifest_bytes)
    return manifest_bytes


_NO_DOCUMENTS_HINT = (
    "check the input folder and supported formats, or run `c2m status` to see quarantined files"
)


def no_documents_message(profile: str) -> str:
    return f"profile {profile!r} selects no rows: no documents; {_NO_DOCUMENTS_HINT}"


def _nothing_selected(assembly: _Assembly) -> str:
    raw = {
        **assembly.selection.excluded,
        **assembly.tally.excluded,
        **{f"dropped {reason}": count for reason, count in assembly.tally.dropped.items()},
    }
    reasons = {reason: count for reason, count in raw.items() if count > 0}
    if not reasons:
        return no_documents_message(assembly.name)
    explained = ", ".join(f"{count} {reason}" for reason, count in sorted(reasons.items()))
    hints: list[str] = []
    if "uncurated" in reasons:
        hints.append("run `c2m run` to finish curating them")
    if "rights:unknown" in reasons:
        hints.append("assert rights with `c2m rights set DOC --status ... --evidence ...`")
    if "too_short" in reasons:
        hints.append(f"lower `min_chars` under `[exports.{assembly.name}]` in c2m.toml")
    hint = f"; {'; '.join(hints)}" if hints else ""
    return f"profile {assembly.name!r} selects no rows: {explained}{hint}"
