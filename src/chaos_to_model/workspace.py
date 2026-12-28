from __future__ import annotations

import getpass
import importlib.util
import platform as platform_mod
import re
import shlex
import sys
import threading
from contextlib import closing, suppress
from dataclasses import dataclass, field, replace
from functools import partial
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from urllib.parse import urlsplit

from chaos_to_model.config import (
    CLASSIFIER_NAME,
    ChatModelConfig,
    EmbeddingScreenConfig,
    ExportProfile,
    ServedConfig,
    SigningConfig,
    WorkspaceConfig,
    default_config_toml,
    load_config,
    platform_config_toml,
)
from chaos_to_model.core.curation import HEADINGS, SensitivityLevel
from chaos_to_model.core.errors import ConfigError, UnitError, WorkspaceError
from chaos_to_model.core.proxy import family_warning
from chaos_to_model.core.rights import Rights, RightsStatus, validate_rights
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import (
    TABLES,
    CreatorName,
    LabelRow,
    ObjectRow,
    PairScore,
    QaPairRow,
    QualityClassifierRow,
    ReviewRow,
    RightsRow,
    SensitivityDecisionRow,
    TableName,
    make_event,
    utcnow,
)
from chaos_to_model.store.tables import TableStore, quote
from chaos_to_model.store.views import connect

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import duckdb

    from chaos_to_model.adapters.embedding_server import EmbeddingServer
    from chaos_to_model.adapters.page_image import PageImage
    from chaos_to_model.adapters.sniff import MediaType
    from chaos_to_model.core.lineage import BBox
    from chaos_to_model.core.metadata import MetadataField
    from chaos_to_model.core.model import Frozen
    from chaos_to_model.editions import WriteResult
    from chaos_to_model.export.bundle import ExportAudit, ExportResult, Verification
    from chaos_to_model.inspection import DeckSnapshot, InspectedDocument, InspectedPage
    from chaos_to_model.inspection.write import Progress
    from chaos_to_model.library import Library
    from chaos_to_model.metadata_ops import (
        DescribeReport,
        DocumentMetadata,
        MetadataReport,
        MetadataShown,
    )
    from chaos_to_model.pipeline.runner import ProgressCallback, Runner, RunReport
    from chaos_to_model.pipeline.sandbox import Sandbox
    from chaos_to_model.pipeline.stage import Stage
    from chaos_to_model.proxy import ProxyReport
    from chaos_to_model.stages.ingest import IngestStage
    from chaos_to_model.synthesis.judge import JudgeReport
    from chaos_to_model.synthesis.quality import LabelReport
    from chaos_to_model.synthesis.questions import QuestionsStage
    from chaos_to_model.synthesis.report import SynthesisReport
    from chaos_to_model.synthesis.synthesize import SynthesizeStage
    from chaos_to_model.synthesis.vet import VetReport

CONFIG_FILE = "c2m.toml"
_HIDDEN_COLUMNS = {"docling_json"}
_SUMMARIZED_COLUMNS = ("svg_source", "structured_html")
_SUMMARIZE_AFTER = 200
INSPECT_DIR = "inspect"
PAGE_DPI = 150.0
DOCUMENT_DPI = 100.0
MAX_SIDE = 5000
_DECK_PAGE_MAX_SIDE = 1200
_RASTER_MEDIA_TYPES: frozenset[str] = frozenset({"jpeg", "png", "tiff", "webp"})


@dataclass(frozen=True, slots=True)
class StageStatus:
    name: str
    ok: int
    failed: int


@dataclass(frozen=True, slots=True)
class Throughput:
    stage: str
    label: str | None
    units: int
    pages: int
    seconds: float

    @property
    def pages_per_hour(self) -> float:
        return self.pages / self.seconds * 3600 if self.seconds > 0 else 0.0


@dataclass(frozen=True, slots=True)
class Status:
    documents: int
    accepted: int
    quarantined: dict[str, int]
    stages: tuple[StageStatus, ...]
    failures: dict[str, int]
    throughput: tuple[Throughput, ...]
    needs_review: int
    outstanding: dict[str, int] = field(default_factory=dict[str, int])
    assets: dict[str, int] = field(default_factory=dict[str, int])
    opted_out_assets: int = 0
    failure_details: dict[str, str] = field(default_factory=dict[str, str])

    @property
    def settled(self) -> bool:
        return bool(self.outstanding) and not any(self.outstanding.values())


@dataclass(frozen=True, slots=True)
class PairAsset:
    asset_sha256: str
    role: str
    caption: str | None
    path: Path | None


@dataclass(frozen=True, slots=True)
class ShowResult:
    table: str
    row: dict[str, Any]
    steps: tuple[dict[str, Any], ...]
    paths: tuple[str, ...]
    rights: dict[str, Any] | None
    metadata: MetadataShown | None = None


@dataclass(frozen=True, slots=True)
class ReviewItem:
    doc_sha256: str
    page_no: int
    resolution_id: str
    selected_reader: str
    readers: tuple[str, ...]
    scores: tuple[PairScore, ...]


@dataclass(frozen=True, slots=True)
class Check:
    name: str
    ok: bool
    detail: str
    optional: bool = False


type Quantiles = tuple[float, float, float]


def _macos_checks() -> list[Check]:
    from chaos_to_model.adapters.docling import mps_available  # noqa: PLC0415
    from chaos_to_model.adapters.ocr import supported_languages  # noqa: PLC0415

    checks = [
        Check(
            "macos", platform_mod.system() == "Darwin", f"{platform_mod.system()} {platform_mod.mac_ver()[0]}"
        )
    ]
    checks.append(Check("mps", mps_available(), "Docling's models run on the Apple GPU when available"))
    try:
        languages = supported_languages()
        checks.append(Check("apple vision", bool(languages), f"{len(languages)} recognition languages"))
    except RuntimeError as error:
        checks.append(Check("apple vision", ok=False, detail=str(error)))
    return checks


def _linux_checks() -> list[Check]:
    from chaos_to_model.adapters.accelerators import cuda_device, mlx_backend  # noqa: PLC0415
    from chaos_to_model.adapters.engine import LANGUAGE, OCR  # noqa: PLC0415
    from chaos_to_model.adapters.language import identify  # noqa: PLC0415
    from chaos_to_model.adapters.ocr import ensure_models as ensure_ocr_models  # noqa: PLC0415
    from chaos_to_model.adapters.ocr import supported_languages  # noqa: PLC0415

    libc, version = platform_mod.libc_ver()
    checks = [
        Check("linux", ok=True, detail=f"{platform_mod.system()} {platform_mod.release()}, {libc} {version}")
    ]
    gpu = cuda_device()
    detail = gpu or "no NVIDIA GPU: Docling, RapidOCR and MLX run on the CPU"
    checks.append(Check("cuda", gpu is not None, detail, optional=True))
    try:
        ensure_ocr_models()
        detail = f"{OCR.name}: models cached, {len(supported_languages())} recognition languages"
        checks.append(Check("ocr", ok=True, detail=detail))
    except (OSError, RuntimeError, ValueError) as error:
        checks.append(Check("ocr", ok=False, detail=f"{OCR.name} could not load its models: {error}"))
    guesses = identify("Documents become datasets on this machine, with their lineage kept.")
    ok = bool(guesses) and guesses[0].language == "en"
    checks.append(Check("language", ok, f"{LANGUAGE.name}: {guesses[0].language if guesses else 'no guess'}"))
    checks.append(Check("mlx", *mlx_backend(), optional=True))
    return checks


@dataclass(frozen=True, slots=True)
class CorpusReport:
    documents: int
    works: int
    duplicate_documents: int
    chars: int
    languages: dict[str, int]
    splits: dict[str, int]
    sensitivity: dict[str, int]
    pii: dict[str, int]
    boilerplate_share: float
    quality: dict[str, Quantiles]
    chars_per_work: tuple[int, int]
    rights: dict[str, int]
    opted_out: int
    rights_hints: int
    assets: dict[str, int] = field(default_factory=dict[str, int])
    opted_out_assets: int = 0


@dataclass(frozen=True, slots=True)
class SigningKey:
    private: Path
    public: Path
    fingerprint: str


def generate_signing_key(signing: SigningConfig, *, force: bool = False) -> SigningKey:
    from chaos_to_model.adapters.signing import generate_key, key_fingerprint  # noqa: PLC0415

    public = generate_key(signing.path, force=force)
    return SigningKey(private=signing.path, public=public, fingerprint=key_fingerprint(public))


def ensure_signing_key(signing: SigningConfig) -> SigningKey | None:
    from chaos_to_model.adapters.signing import public_key_path  # noqa: PLC0415

    if signing.path.exists() or public_key_path(signing.path).exists():
        return None
    return generate_signing_key(signing)


def nearest(start: Path | str = ".") -> Path | None:
    here = Path(start).expanduser().resolve()
    return next(
        (candidate for candidate in (here, *here.parents) if (candidate / CONFIG_FILE).is_file()), None
    )


def embedding_server(config: EmbeddingScreenConfig) -> EmbeddingServer:
    from chaos_to_model.adapters.accelerators import mlx_backend  # noqa: PLC0415

    ok, detail = mlx_backend()
    if not ok:
        raise ConfigError(
            f"c2m serve-embeddings needs MLX ({detail}); or point "
            "[decontamination.embedding] base_url at another OpenAI-compatible embeddings server"
        )
    from chaos_to_model.adapters.embedding_server import EmbeddingServer  # noqa: PLC0415
    from chaos_to_model.adapters.mlx_embedding import load_embedder  # noqa: PLC0415

    return EmbeddingServer(load_embedder(config.model, config.revision), config.model, config.base_url)


class Workspace:
    def __init__(self, root: Path, config: WorkspaceConfig) -> None:
        self.root = root
        self.config = config
        self._tables = TableStore(root)
        self._objects = ObjectStore(root)
        self._deck_lock = threading.Lock()
        self._deck_con: duckdb.DuckDBPyConnection | None = None
        self._deck_sig: tuple[tuple[int, int], ...] | None = None
        self._last_deck_table: TableName | None = None

    @classmethod
    def init(cls, path: Path | str, *, sandbox: bool = True) -> Workspace:
        root = Path(path).expanduser().resolve()
        if (root / CONFIG_FILE).exists():
            raise WorkspaceError(f"{root} is already a c2m workspace")
        root.mkdir(parents=True, exist_ok=True)
        (root / CONFIG_FILE).write_text(platform_config_toml(default_config_toml()), encoding="utf-8")
        TableStore(root).create_all()
        workspace = cls.open(root, sandbox=sandbox)
        workspace.inbox.mkdir(parents=True, exist_ok=True)
        return workspace

    @classmethod
    def open(cls, path: Path | str, *, sandbox: bool = True) -> Workspace:
        root = Path(path).expanduser().resolve()
        if not (root / CONFIG_FILE).is_file():
            raise WorkspaceError(f"{root} is not a c2m workspace (no {CONFIG_FILE}); run `c2m init`")
        config = load_config(root / CONFIG_FILE)
        if not sandbox:
            config = config.model_copy(
                update={"sandbox": config.sandbox.model_copy(update={"enabled": False})}
            )
        tables = TableStore(root)
        tables.create_all()
        tables.verify_schemas()
        return cls(root, config)

    @classmethod
    def find(cls, start: Path | str = ".", *, sandbox: bool = True) -> Workspace:
        root = nearest(start)
        if root is None:
            raise WorkspaceError(
                f"no c2m workspace at or above {Path(start).expanduser().resolve()}; run `c2m init`"
            )
        return cls.open(root, sandbox=sandbox)

    @property
    def inbox(self) -> Path:
        return (self.root / Path(self.config.inbox).expanduser()).resolve()

    def library(self, on_progress: ProgressCallback | None = None) -> Library:
        from chaos_to_model.library import Library  # noqa: PLC0415

        return Library(self.root, on_progress)

    def ingest(
        self,
        paths: Sequence[Path | str] = (),
        rights: Rights | None = None,
        *,
        argv: Sequence[str] = (),
        on_progress: ProgressCallback | None = None,
    ) -> RunReport:
        roots = [Path(path).expanduser() for path in paths] or [self.inbox]
        sandbox = self._sandbox(roots)
        stage = self._ingest(roots, rights, sandbox)
        stage.check_roots()
        return self._runner([stage], argv, on_progress, sandbox).run()

    def run(  # noqa: PLR0913
        self,
        *,
        until: str | None = None,
        only: str | None = None,
        retry_failed: bool = False,
        limit: int | None = None,
        argv: Sequence[str] = (),
        on_progress: ProgressCallback | None = None,
    ) -> RunReport:
        from chaos_to_model.store.quality import classifier_named  # noqa: PLC0415

        classifier = self.config.quality.classifier
        if classifier is not None and classifier_named(self._tables, classifier) is None:
            raise ConfigError(
                f"[quality] classifier names {classifier!r}, which no `c2m quality train` stored: train it, "
                "or unset it"
            )
        roots = [self.inbox] if self.inbox.is_dir() else []
        sandbox = self._sandbox(roots)
        report = self._runner(self._stages(sandbox), argv, on_progress, sandbox).run(
            until=until, only=only, retry_failed=retry_failed, limit=limit, ready=self._ready_for_run
        )
        if not report.interrupted:
            self.library(on_progress).refresh()
        return report

    def _ready_for_run(self, stage: Stage) -> None:
        if stage.name == "escalate":
            self._ready_escalate()
        elif stage.name == "figures":
            self._ready_figures()

    def _probe_reader_ready(
        self, name: str, *, stage: Literal["escalate", "figures"]
    ) -> tuple[bool, str, bool]:
        from chaos_to_model.adapters.docling import probe_reader  # noqa: PLC0415

        reader = self.config.readers[name]
        ok, detail = probe_reader(reader)
        if ok:
            return True, detail, False
        if reader.serve:
            starter = "escalate starts it" if stage == "escalate" else "the figures stage starts it"
            when = "when it has pages" if stage == "escalate" else "for its figures"
            ok, detail = self._servable(reader.serve, starter, when)
            return ok, detail, True
        return False, detail, False

    def _ready_escalate(self) -> None:
        readers = self.config.escalate.readers[:2]
        unready: list[tuple[str, str, bool]] = []
        for name in readers:
            ok, detail, has_serve = self._probe_reader_ready(name, stage="escalate")
            if not ok:
                unready.append((name, detail, has_serve))
        if not unready:
            return
        name, detail, has_serve = unready[0]
        reader = self.config.readers[name]
        port_busy = _port_in_use_hint(reader.base_url, detail, fix=f"[readers.{name}]")
        start = (
            ""
            if has_serve
            else _start_hint(reader.base_url, reader.model, kind="reader", sidecar=name, root=self.root)
        )
        also = ""
        if len(unready) > 1:
            other, _, other_serve = unready[1]
            other_cmd = _sidecar_command("serve.sh", self.root, other)
            also = (
                f" (also not ready: {other!r}; fix [readers.{other}] or drop it from [escalate] preference)"
                if other_serve
                else f" (also not ready: {other!r}; start with `{other_cmd}`, set serve under "
                f"[readers.{other}], or drop {other!r} from [escalate] preference)"
            )
        if start:
            tail = (
                f", or drop {name!r} from [escalate] preference in c2m.toml"
                if name != readers[0]
                else f", or fix [readers.{name}] in c2m.toml"
            )
            raise ConfigError(f"escalate needs reader {name!r}: {detail}{port_busy}{start}{tail}{also}")
        raise ConfigError(
            f"escalate needs reader {name!r}: {detail}{port_busy}; fix [readers.{name}] in c2m.toml{also}"
        )

    def _ready_figures(self) -> None:
        describer = self.config.figures.describer
        ok, detail = self._answers(describer, "the figures stage starts it", "for its figures")
        if not ok:
            port_busy = _port_in_use_hint(describer.base_url, detail, fix="[figures.describer]")
            start = (
                ""
                if describer.serve
                else _start_hint(
                    describer.base_url,
                    describer.model,
                    kind="describer",
                    sidecar="describer",
                    root=self.root,
                )
            )
            if start:
                raise ConfigError(
                    f"figures needs the figures describer: {detail}{port_busy}{start}, "
                    "or set [figures] enabled = false in c2m.toml"
                )
            raise ConfigError(
                f"figures needs the figures describer: {detail}{port_busy}; "
                "fix [figures.describer] or set [figures] enabled = false in c2m.toml"
            )
        if not self.config.figures.reader:
            return
        name = self.config.figures.reader
        ok, detail, has_serve = self._probe_reader_ready(name, stage="figures")
        if ok:
            return
        reader = self.config.readers[name]
        port_busy = _port_in_use_hint(reader.base_url, detail, fix=f"[readers.{name}]")
        start = (
            ""
            if has_serve
            else _start_hint(reader.base_url, reader.model, kind="reader", sidecar=name, root=self.root)
        )
        if start:
            raise ConfigError(
                f"figures needs reader {name!r}: {detail}{port_busy}{start}, "
                'or set reader = "" (or enabled = false) under [figures] in c2m.toml'
            )
        raise ConfigError(
            f"figures needs reader {name!r}: {detail}{port_busy}; "
            f'fix [readers.{name}] or set reader = "" (or enabled = false) under [figures] in c2m.toml'
        )

    def synthesize(
        self,
        *,
        limit: int | None = None,
        retry_failed: bool = False,
        argv: Sequence[str] = (),
        on_progress: ProgressCallback | None = None,
    ) -> RunReport:
        from chaos_to_model.synthesis import build_synthesis_stages  # noqa: PLC0415

        contexts, synthesize = build_synthesis_stages(self.config)

        def ready() -> None:
            for table, generator in synthesize.used().items():
                who = "the generator" if table == "generator" else f"the {table.split('.')[1]} generator"
                self.check_model_ready(generator, who, f"[{table}]")

        return self._after_contexts(
            (contexts, synthesize), ready, argv, on_progress, retry_failed=retry_failed, limit=limit
        )

    def questions(
        self,
        *,
        limit: int | None = None,
        retry_failed: bool = False,
        argv: Sequence[str] = (),
        on_progress: ProgressCallback | None = None,
    ) -> RunReport:
        from chaos_to_model.synthesis import build_questions_stages  # noqa: PLC0415

        contexts, questions = build_questions_stages(self.config)
        if not questions.writers:
            raise ConfigError(
                "no export profile names a second question writer: add [exports.<profile>.questions]"
            )

        def ready() -> None:
            for table, writer in questions.used().items():
                self.check_model_ready(writer, f"the question writer of [{table}]", "it")

        return self._after_contexts(
            (contexts, questions), ready, argv, on_progress, retry_failed=retry_failed, limit=limit
        )

    def _after_contexts(  # noqa: PLR0913
        self,
        stages: tuple[Stage, SynthesizeStage | QuestionsStage],
        ready: Callable[[], None],
        argv: Sequence[str],
        on_progress: ProgressCallback | None,
        *,
        retry_failed: bool,
        limit: int | None,
    ) -> RunReport:
        def models(_: Stage) -> None:
            if self.config.spans.enabled:
                self.check_model_ready(self.config.spans, "the span checker", "[spans]")
            ready()

        with closing(stages[1]) as stage:
            runner = self._runner(stages, argv, on_progress)
            cut = runner.run(only="contexts", retry_failed=retry_failed)
            if cut.interrupted:
                return cut
            done = runner.run(only=stage.name, retry_failed=retry_failed, limit=limit, ready=models)
        return replace(done, stages=(*cut.stages, *done.stages))

    def judge(
        self,
        *,
        limit: int | None = None,
        retry_failed: bool = False,
        argv: Sequence[str] = (),
        on_progress: ProgressCallback | None = None,
    ) -> RunReport:
        from chaos_to_model.synthesis.judge import JudgeStage  # noqa: PLC0415

        self.config.validate_judge_family()
        with closing(JudgeStage(self.config.judge)) as stage:
            return self._runner([stage], argv, on_progress).run(
                retry_failed=retry_failed,
                limit=limit,
                ready=lambda _: self.check_model_ready(self.config.judge, "the judge", "[judge]"),
            )

    def vet(
        self,
        *,
        limit: int | None = None,
        retry_failed: bool = False,
        argv: Sequence[str] = (),
        on_progress: ProgressCallback | None = None,
    ) -> RunReport:
        from chaos_to_model.synthesis.vet import VetStage  # noqa: PLC0415

        generator = self.config.generator_for("bulk")
        with closing(VetStage(generator, self.config.vet, roles=self.config.generator_roles)) as stage:

            def ready(_: Stage) -> None:
                for table, model in stage.used().items():
                    who = "the generator" if table == "generator" else f"the {table.split('.')[1]} generator"
                    self.check_model_ready(model, who, f"[{table}]")

            return self._runner([stage], argv, on_progress).run(
                retry_failed=retry_failed,
                limit=limit,
                ready=ready,
            )

    def vet_report(self) -> VetReport:
        from chaos_to_model.synthesis.vet import vet_report  # noqa: PLC0415

        return vet_report(connect(self._tables))

    def label_quality(
        self,
        *,
        limit: int | None = None,
        retry_failed: bool = False,
        argv: Sequence[str] = (),
        on_progress: ProgressCallback | None = None,
    ) -> RunReport:
        from chaos_to_model.synthesis.quality import QualityLabelStage  # noqa: PLC0415

        generator = self.config.generator
        with closing(QualityLabelStage(generator, self.config.quality.label)) as stage:
            return self._runner([stage], argv, on_progress).run(
                retry_failed=retry_failed,
                limit=limit,
                ready=lambda _: self.check_model_ready(generator, "the generator", "[generator]"),
            )

    def quality_labels(self) -> LabelReport:
        from chaos_to_model.synthesis.quality import label_report  # noqa: PLC0415

        return label_report(connect(self._tables))

    def train_quality(self, name: str) -> QualityClassifierRow:
        from chaos_to_model.pipeline.lock import workspace_lock  # noqa: PLC0415
        from chaos_to_model.synthesis.quality import train_classifier  # noqa: PLC0415

        if re.fullmatch(CLASSIFIER_NAME, name) is None:
            raise ConfigError(
                f"{name!r} is not a classifier name: lowercase letters, digits, '.', '_' and '-'"
            )
        with workspace_lock(self.root):
            return train_classifier(
                connect(self._tables),
                self._tables,
                ObjectStore(self.root),
                self.root,
                name=name,
                labeller=self.config.generator.label,
                seed=self.config.quality.label.seed,
            )

    def quality_classifiers(self) -> list[QualityClassifierRow]:
        return sorted(
            self._tables.rows("quality_classifiers", QualityClassifierRow),
            key=lambda row: (row.created_at, row.id),
        )

    def describe(  # noqa: PLR0913
        self,
        docs: Sequence[str] = (),
        *,
        every: bool = False,
        limit: int | None = None,
        retry_failed: bool = False,
        write: bool = True,
        argv: Sequence[str] = (),
        on_progress: ProgressCallback | None = None,
    ) -> DescribeReport:
        from chaos_to_model.adapters.agent import chat_client  # noqa: PLC0415
        from chaos_to_model.editions import write_editions  # noqa: PLC0415
        from chaos_to_model.metadata_ops import (  # noqa: PLC0415
            DescribeReport,
            describe_window,
            described_in,
            search,
        )
        from chaos_to_model.stages.describe import DescribeStage, documents_to_describe  # noqa: PLC0415

        if docs and every:
            raise ConfigError("give documents or --all, not both")
        named = [self.expand(doc) for doc in docs]
        settings = self.config.describe
        window = describe_window(settings, root=self.root)
        stage = DescribeStage(
            settings,
            docs=documents_to_describe(connect(self._tables), settings, docs=named, every=every),
            context_tokens=window,
            web_factory=partial(search, settings),
            client_factory=partial(chat_client, settings.base_url, timeout_s=settings.timeout_s),
            phone_regions=self.config.pii.phone_regions,
            today=utcnow().date(),
        )
        with closing(stage):
            run = self._runner([stage], argv, on_progress).run(retry_failed=retry_failed, limit=limit)
        described = described_in(connect(self._tables), run.run_id)
        if not (write and described) or run.interrupted:
            return DescribeReport(run, ())
        writer = _user()
        if on_progress is not None:
            on_progress("write", 0, len(described))
        results = self._write_back(
            lambda sandbox: write_editions(
                self.root, self.inbox, described, explicit=bool(named), written_by=writer, sandbox=sandbox
            )
        )
        if on_progress is not None:
            on_progress("write", len(described), len(described))
        return DescribeReport(run, results)

    def sql(self, query: str, params: Sequence[object] = ()) -> duckdb.DuckDBPyRelation | None:
        return connect(self._tables).sql(query, params=list(params) if params else None)

    def maintain(self) -> None:
        from chaos_to_model.pipeline.lock import workspace_lock  # noqa: PLC0415

        with workspace_lock(self.root):
            self._tables.maintain()
            self.library().refresh()

    def export(self, profile: str, *, out: Path | None = None) -> ExportResult:
        from chaos_to_model.export.bundle import Exporter  # noqa: PLC0415
        from chaos_to_model.pipeline.lock import workspace_lock  # noqa: PLC0415

        chosen = self.config.exports.get(profile)
        if chosen is not None and chosen.judge:
            self.config.validate_judge_family()
        with workspace_lock(self.root):
            exporter = Exporter(self.root, self.config)
            return exporter.export(profile, None if out is None else Path(out).expanduser())

    def verify_export(self, path: Path, *, public_key: Path | None = None) -> Verification:
        from chaos_to_model.export.bundle import Exporter  # noqa: PLC0415

        key = None if public_key is None else Path(public_key).expanduser()
        return Exporter(self.root, self.config).verify(Path(path).expanduser(), key)

    def audit_export(self, path: Path, *, public_key: Path | None = None) -> ExportAudit:
        from chaos_to_model.export.bundle import Exporter  # noqa: PLC0415

        key = None if public_key is None else Path(public_key).expanduser()
        return Exporter(self.root, self.config).audit(Path(path).expanduser(), key)

    def latest_export_path(self) -> Path | None:
        from chaos_to_model.export.bundle import MANIFEST, STAGING_PREFIX  # noqa: PLC0415

        for (raw_path,) in connect(self._tables).execute(_EXPORT_PATHS).fetchall():
            if not raw_path:
                continue
            candidate = Path(str(raw_path)).expanduser()
            if not candidate.is_absolute():
                candidate = self.root / candidate
            if candidate.is_dir() and (candidate / MANIFEST).is_file():
                return candidate
        exports_root = self.root / "exports"
        if not exports_root.is_dir():
            return None
        manifests = [
            path
            for path in exports_root.rglob(MANIFEST)
            if path.is_file()
            and not any(part.startswith(STAGING_PREFIX) for part in path.relative_to(exports_root).parts)
        ]
        if not manifests:
            return None
        newest = max(manifests, key=lambda path: (path.stat().st_mtime_ns, str(path)))
        return newest.parent

    def proxy(self, exports: Sequence[Path], *, on_progress: ProgressCallback | None = None) -> ProxyReport:
        from chaos_to_model.proxy import Proxy, ProxyReport, compare  # noqa: PLC0415

        proxy = Proxy(self.root, self.config)
        runs = tuple(
            proxy.run(
                Path(path).expanduser(),
                on_progress
                if len(exports) <= 1
                else _prefixed_progress(on_progress, f"{idx}/{len(exports)}"),
            )
            for idx, path in enumerate(exports, start=1)
        )
        compared = compare(runs[0].run, runs[1].run) if len(runs) == 2 else None  # noqa: PLR2004
        return ProxyReport(runs=runs, comparison=compared, family_warnings=self._proxy_family_warnings())

    def compare_arms(  # noqa: PLR0913
        self,
        figure_dir: Path,
        caption_dir: Path,
        page_dir: Path,
        *,
        metric: Literal["exact", "contains", "loglik"] = "exact",
        baseline: Literal["caption", "figure", "page"] = "caption",
        on_progress: ProgressCallback | None = None,
    ) -> ProxyReport:
        from chaos_to_model.proxy import Proxy, ProxyReport, compare_representation_arms  # noqa: PLC0415

        proxy = Proxy(self.root, self.config)
        arm_paths = (("figure", figure_dir), ("caption", caption_dir), ("page", page_dir))
        runs = tuple(
            proxy.run(Path(path).expanduser(), _prefixed_progress(on_progress, name))
            for name, path in arm_paths
        )
        arms = compare_representation_arms(
            runs[0].run, runs[1].run, runs[2].run, metric=metric, baseline=baseline
        )
        return ProxyReport(
            runs=runs,
            comparison=None,
            arm_comparisons=arms,
            family_warnings=self._proxy_family_warnings(),
        )

    def _proxy_family_warnings(self) -> tuple[str, ...]:
        generators = [model.model for model in (self.config.generator, *self.config.generator_roles.values())]
        warning = family_warning(self.config.proxy.model, generators)
        return () if warning is None else (warning,)

    def status(self, *, outstanding: bool = False) -> Status:
        con = connect(self._tables)
        documents, accepted = _one(con, _DOCUMENT_COUNTS)
        counts: dict[str, dict[str, int]] = {}
        for stage, outcome, count in con.execute(_OUTCOMES).fetchall():
            counts.setdefault(stage, {})[outcome] = count
        (needs_review,) = _one(con, "select count(*) from page_selection where needs_review")
        assets = {str(role): int(count) for role, count in con.execute(_ASSETS_BY_ROLE).fetchall()}
        (opted_out_assets,) = _one(con, _OPTED_OUT_ASSETS)
        failure_details = {
            f"{stage}:{code}": " ".join(str(message).split())
            for stage, code, message in con.execute(_FAILURE_DETAILS).fetchall()
        }
        return Status(
            documents=documents,
            accepted=accepted,
            quarantined=dict(con.execute(_QUARANTINED).fetchall()),
            stages=tuple(
                StageStatus(name, values.get("ok", 0), values.get("failed", 0))
                for name, values in sorted(counts.items())
            ),
            failures={f"{stage}:{code}": count for stage, code, count in con.execute(_FAILURES).fetchall()},
            throughput=_throughput(con),
            needs_review=needs_review,
            outstanding=self._runner(self._stages(), (), None).outstanding() if outstanding else {},
            assets=assets,
            opted_out_assets=int(opted_out_assets),
            failure_details=failure_details,
        )

    def show(self, ident: str) -> ShowResult:
        return self._show_internal(ident)

    def _show_internal(
        self,
        ident: str,
        *,
        table_hint: str | None = None,
        con: duckdb.DuckDBPyConnection | None = None,
        include_metadata: bool = True,
    ) -> ShowResult:
        literal = quote(ident)
        ordered: list[TableName] = []
        if table_hint is not None and table_hint in TABLES and table_hint != "heads":
            ordered.append(cast("TableName", table_hint))
        ordered.extend(name for name in TABLES if name != "heads" and name not in ordered)
        for name in ordered:
            model = TABLES[name]
            column = "doc_sha256" if name == "documents" else "id"
            matches = self._tables.dataset(name).to_table(filter=f"{column} = {literal}").to_pylist()
            if name == "documents" and matches:
                active_con = connect(self._tables) if con is None else con
                current = active_con.execute(_CURRENT_DOCUMENT, [ident]).fetchall()
                matches = [row for row in matches if (row["id"],) in current] or matches
            if matches:
                return self._shown(
                    name,
                    model.model_validate(matches[-1]),
                    con=con,
                    include_metadata=include_metadata,
                )
        if len(ident) >= _MIN_PREFIX:
            found = self._match_document_prefix(ident, con=con)
            if len(found) > 1:
                raise ConfigError(f"{ident!r} matches {len(found)} documents; give more characters")
            if found:
                return self._show_internal(
                    found[0],
                    table_hint="documents",
                    con=con,
                    include_metadata=include_metadata,
                )
        if len(ident) >= _MIN_ROW_PREFIX:
            matched_id = self._expand_row_id(ident, con=con)
            if matched_id is not None:
                return self._show_internal(
                    matched_id,
                    table_hint=table_hint,
                    con=con,
                    include_metadata=include_metadata,
                )
        raise WorkspaceError(f"no row has id or doc_sha256 {ident}")

    def _expand_row_id(self, prefix: str, *, con: duckdb.DuckDBPyConnection | None = None) -> str | None:
        active_con = connect(self._tables) if con is None else con
        pattern = prefix.lower() + "%"
        found: list[str] = []
        for query in _ROW_PREFIX_QUERIES:
            rows = active_con.execute(query, [pattern]).fetchall()
            for (row_id,) in rows:
                sid = str(row_id)
                if sid not in found:
                    found.append(sid)
            if len(found) > 1:
                raise WorkspaceError(f"{prefix!r} matches multiple rows; give more characters")
        return found[0] if found else None

    def _tables_signature(self) -> tuple[tuple[int, int], ...]:
        sig: list[tuple[int, int]] = []
        for name in TABLES:
            versions = self._tables.path(name) / "_versions"
            try:
                st = versions.stat()
                count = sum(1 for _ in versions.iterdir())
            except OSError:
                sig.append((0, 0))
            else:
                sig.append((st.st_mtime_ns, count))
        return tuple(sig)

    def _deck_connection_locked(self) -> duckdb.DuckDBPyConnection:
        sig = self._tables_signature()
        if self._deck_con is None or self._deck_sig != sig:
            old = self._deck_con
            self._deck_con = connect(self._tables)
            self._deck_sig = sig
            if old is not None:
                with suppress(Exception):
                    old.close()
        return self._deck_con

    def deck_snapshot(
        self,
        ident: str,
        *,
        table_hint: str | None = None,
        con: duckdb.DuckDBPyConnection | None = None,
    ) -> DeckSnapshot:
        from chaos_to_model.adapters.signing import key_fingerprint, public_key_path  # noqa: PLC0415
        from chaos_to_model.inspection.deck import build_deck_snapshot  # noqa: PLC0415

        signer_fp: str | None = None
        pub = public_key_path(self.config.signing.path)
        if pub.is_file():
            signer_fp = key_fingerprint(pub)

        if con is not None:
            hint = table_hint or self._last_deck_table
            shown = self._show_internal(ident, table_hint=hint, con=con, include_metadata=False)
            if shown.table in TABLES and shown.table != "heads":
                self._last_deck_table = cast("TableName", shown.table)
            return build_deck_snapshot(con, self._objects, shown, signer_fingerprint=signer_fp)

        with self._deck_lock:
            active_con = self._deck_connection_locked()
            hint = table_hint or self._last_deck_table
            shown = self._show_internal(ident, table_hint=hint, con=active_con, include_metadata=False)
            if shown.table in TABLES and shown.table != "heads":
                self._last_deck_table = cast("TableName", shown.table)
            return build_deck_snapshot(active_con, self._objects, shown, signer_fingerprint=signer_fp)

    def deck_row_ids(self, table: str = "qa_pairs", *, limit: int = 200) -> tuple[str, ...]:
        query = _BROWSE_QUERIES.get(table)
        if query is None:
            return ()
        with self._deck_lock:
            con = self._deck_connection_locked()
            rows = con.execute(query, [max(1, limit)]).fetchall()
        return tuple(str(row[0]) for row in rows)

    def first_browse_row_id(self) -> str | None:
        with self._deck_lock:
            con = self._deck_connection_locked()
            for table in _FIRST_BROWSE_TABLES:
                row = con.execute(_BROWSE_QUERIES[table], [1]).fetchone()
                if row is not None:
                    return str(row[0])
        return None

    def _load_deck_page_image(self, snapshot: DeckSnapshot) -> PageImage | None:
        from chaos_to_model.adapters.page_image import load_raster_page_image  # noqa: PLC0415
        from chaos_to_model.pipeline.protocol import WorkerError  # noqa: PLC0415

        if snapshot.media_type in _RASTER_MEDIA_TYPES:
            try:
                raster_path = self._objects.path_of(snapshot.doc_sha256)
                if raster_path.is_file():
                    return load_raster_page_image(
                        raster_path,
                        page_no=snapshot.page_no,
                        max_side=_DECK_PAGE_MAX_SIDE,
                    )
            except (OSError, IndexError, ValueError, SyntaxError):
                pass
        try:
            return self.page_image(
                snapshot.doc_sha256,
                snapshot.page_no,
                dpi=110.0,
                max_side=_DECK_PAGE_MAX_SIDE,
            )
        except (ConfigError, UnitError, WorkerError, WorkspaceError, OSError, ValueError, SyntaxError):
            return None

    def deck_page_png(
        self,
        snapshot: DeckSnapshot,
        *,
        max_width: int = 560,
        max_height: int = 700,
    ) -> bytes | None:
        from chaos_to_model.adapters.deck_media import (  # noqa: PLC0415
            DeckBox,
            annotate_page_png,
            frame_asset_png,
        )
        from chaos_to_model.inspection.deck import PAGED_MEDIA_TYPES  # noqa: PLC0415

        if snapshot.media_type in PAGED_MEDIA_TYPES and snapshot.doc_sha256:
            page_img = self._load_deck_page_image(snapshot)
            if page_img is not None:
                boxes = tuple(
                    DeckBox(
                        ref=el.ref,
                        label=el.label,
                        left=el.left_pt,
                        top=el.top_pt,
                        right=el.right_pt,
                        bottom=el.bottom_pt,
                        active=el.active,
                        tag=el.tag,
                    )
                    for el in snapshot.elements
                )
                return annotate_page_png(page_img, boxes, max_width=max_width, max_height=max_height)
        if snapshot.page_asset_path is not None and snapshot.page_asset_path.is_file():
            return frame_asset_png(
                snapshot.page_asset_path.read_bytes(),
                max_width=max_width,
                max_height=max_height,
                label=snapshot.printed_page,
            )
        return None

    def deck_crop_png(
        self,
        snapshot: DeckSnapshot,
        *,
        max_width: int = 320,
        max_height: int = 200,
    ) -> bytes | None:
        from chaos_to_model.adapters.deck_media import frame_asset_png  # noqa: PLC0415

        proof = snapshot.visual_proof
        if proof is None or proof.asset_path is None or not proof.asset_path.is_file():
            return None
        return frame_asset_png(
            proof.asset_path.read_bytes(),
            max_width=max_width,
            max_height=max_height,
            label=f"PROOF 1 · {proof.ref}",
        )

    def synthesis_report(self) -> SynthesisReport:
        from chaos_to_model.pipeline.fingerprint import collect_fingerprint  # noqa: PLC0415
        from chaos_to_model.pipeline.stage import StageContext  # noqa: PLC0415
        from chaos_to_model.synthesis import build_synthesis_stages  # noqa: PLC0415
        from chaos_to_model.synthesis.report import changed_defaults, synthesis_report  # noqa: PLC0415

        _, synthesize = build_synthesis_stages(self.config)
        ctx = StageContext(self.root, "report", collect_fingerprint(self.config.readers))
        return replace(synthesis_report(ctx, synthesize), defaults=changed_defaults(self.config))

    def judge_report(self) -> JudgeReport:
        from chaos_to_model.synthesis.judge import JudgeStage, judge_report  # noqa: PLC0415

        return judge_report(
            connect(self._tables), JudgeStage(self.config.judge), self.config.generator_for("bulk")
        )

    def calibration_queue(self) -> list[QaPairRow]:
        from chaos_to_model.synthesis.judge import unlabelled  # noqa: PLC0415

        return unlabelled(connect(self._tables), min_per_language=self.config.judge.per_language_labels)

    def pair_assets(self, pair: QaPairRow) -> tuple[PairAsset, ...]:
        con = connect(self._tables)
        targets: list[tuple[str | None, str]] = [(pair.doc_sha256, pair.context_id)]
        if pair.partner_context_id is not None:
            targets.append((pair.partner_doc_sha256, pair.partner_context_id))
        refs: list[tuple[str, str]] = []
        seen: set[str] = set()
        for doc_sha256, context_id in targets:
            row = (
                con.execute(_CONTEXT_ASSETS_DOC, [doc_sha256, context_id]).fetchone()
                if doc_sha256 is not None
                else con.execute(_CONTEXT_ASSETS_ID, [context_id]).fetchone()
            )
            if row is None:
                continue
            found_doc, asset_ids = str(row[0]), row[1] or ()
            for sha in asset_ids:
                sha_str = str(sha)
                if sha_str not in seen:
                    seen.add(sha_str)
                    refs.append((found_doc, sha_str))
        if not refs:
            return ()
        docs = sorted({doc for doc, _ in refs})
        meta: dict[tuple[str, str], tuple[str, str | None]] = {}
        for doc, sha, role, caption in con.execute(_ASSET_META, [docs]).fetchall():
            text = str(caption).strip() if caption is not None else ""
            meta.setdefault((str(doc), str(sha)), (str(role), text or None))
        objects = ObjectStore(self.root)
        resolved: list[PairAsset] = []
        for doc, sha in refs:
            role, caption = meta.get((doc, sha), ("asset", None))
            candidate = objects.path_of(sha)
            resolved.append(
                PairAsset(
                    asset_sha256=sha,
                    role=role,
                    caption=caption,
                    path=candidate if candidate.is_file() else None,
                )
            )
        return tuple(resolved)

    def metadata(self, doc: str) -> DocumentMetadata:
        from chaos_to_model.metadata_ops import effective_metadata  # noqa: PLC0415

        full = self.expand(doc)
        found = effective_metadata(connect(self._tables), full)
        if found is None:
            raise ConfigError(f"document {full} has no metadata: it is not accepted and composed")
        return found

    def metadata_report(self) -> MetadataReport:
        from chaos_to_model.metadata_ops import metadata_report  # noqa: PLC0415

        return metadata_report(connect(self._tables), self.config.describe.require)

    def review_queue(self) -> list[ReviewItem]:
        rows = connect(self._tables).execute(
            "select s.doc_sha256, s.page_no, r.id, r.selected_reader, r.candidates, r.scores "
            "from page_selection s join current_resolutions r using (doc_sha256, page_no) "
            "where s.needs_review order by 1, 2"
        )
        return [
            ReviewItem(
                doc_sha256=doc,
                page_no=page,
                resolution_id=resolution_id,
                selected_reader=selected,
                readers=tuple(candidate["reader"] for candidate in candidates),
                scores=tuple(PairScore.model_validate(score) for score in scores),
            )
            for doc, page, resolution_id, selected, candidates, scores in rows.fetchall()
        ]

    def page_image(
        self,
        doc: str,
        page: int,
        *,
        dpi: float = PAGE_DPI,
        max_side: int = MAX_SIDE,
        crop: BBox | None = None,
    ) -> PageImage:
        from chaos_to_model.inspection import paged  # noqa: PLC0415

        full = self.expand(doc)
        media, _ = paged(connect(self._tables), full, page)
        with self._sandbox(()) as sandbox:
            return self._renderer(sandbox, full, media, dpi=dpi, max_side=max_side, crop=crop)(page)

    def inspect_page(
        self, doc: str, page: int, *, dpi: float = PAGE_DPI, out: Path | None = None
    ) -> InspectedPage:
        from chaos_to_model.adapters.sniff import MediaType  # noqa: PLC0415
        from chaos_to_model.inspection import page_view, write_page  # noqa: PLC0415

        full = self.expand(doc)
        view = page_view(connect(self._tables), self.config, full, page, self._covered)
        media = MediaType(view.media_type)
        with self._sandbox(()) as sandbox:
            render = self._renderer(sandbox, full, media, dpi=dpi, max_side=MAX_SIDE)
            return write_page(
                out or self.root / INSPECT_DIR / full,
                view,
                render,
                dpi=dpi,
                asset_bytes=self._asset_reader(),
            )

    def inspect_document(
        self,
        doc: str,
        *,
        dpi: float = DOCUMENT_DPI,
        out: Path | None = None,
        on_progress: Progress | None = None,
    ) -> InspectedDocument:
        from chaos_to_model.adapters.sniff import MediaType  # noqa: PLC0415
        from chaos_to_model.inspection import document_view, write_document  # noqa: PLC0415

        full = self.expand(doc)
        view = document_view(connect(self._tables), self.config, full, self._covered)
        folder = out or self.root / INSPECT_DIR / full
        if not view.pages:
            return write_document(
                folder,
                view,
                _no_pages,
                dpi=dpi,
                on_progress=on_progress,
                asset_bytes=self._asset_reader(),
            )
        media = MediaType(view.media_type)
        with self._sandbox(()) as sandbox:
            render = self._renderer(sandbox, full, media, dpi=dpi, max_side=MAX_SIDE)
            return write_document(
                folder,
                view,
                render,
                dpi=dpi,
                on_progress=on_progress,
                asset_bytes=self._asset_reader(),
            )

    def _asset_reader(self) -> Callable[[str], bytes | None]:
        objects = ObjectStore(self.root)

        def read(sha: str) -> bytes | None:
            path = objects.path_of(sha)
            return path.read_bytes() if path.is_file() else None

        return read

    def doctor(self, *, platform: str | None = None) -> list[Check]:
        from chaos_to_model.metadata_ops import describe_checks  # noqa: PLC0415
        from chaos_to_model.pipeline.protocol import WorkerError  # noqa: PLC0415
        from chaos_to_model.probe import sandbox_check  # noqa: PLC0415

        target_platform = sys.platform if platform is None else platform
        checks = _macos_checks() if target_platform == "darwin" else _linux_checks()
        try:
            with self._sandbox(()) as sandbox:
                ok, detail = sandbox_check(sandbox)
        except (UnitError, WorkerError) as error:
            ok, detail = False, f"the probe failed: {error}"
        except ConfigError as error:
            ok, detail = False, str(error)
        sandbox_optional = target_platform != "darwin" and not self.config.sandbox.enabled
        checks.append(Check("sandbox", ok, detail, optional=sandbox_optional))
        try:
            self._tables.verify_schemas()
            checks.append(Check("tables", ok=True, detail="every table matches its row model"))
        except WorkspaceError as error:
            checks.append(Check("tables", ok=False, detail=str(error)))
        checks.extend(self._service_checks())
        needs_vlm = any(profile.trainer == "mlx-vlm" for profile in self.config.exports.values())
        checks.append(_mlx_vlm_check(optional=not needs_vlm))
        for warning in self._proxy_family_warnings():
            checks.append(Check("proxy student family", ok=False, detail=warning, optional=True))
        describe = describe_checks(self.config.describe, root=self.root)
        checks.extend(Check(name, ok, detail, optional=True) for name, ok, detail in describe)
        return checks

    def _service_checks(self) -> list[Check]:
        from chaos_to_model.adapters.docling import probe_reader  # noqa: PLC0415

        checks: list[Check] = []
        for name, reader in self.config.readers.items():
            ok, detail = probe_reader(reader)
            if not ok and reader.serve:
                ok, detail = self._servable(reader.serve, "escalate starts it", "when it has pages")
            elif not ok:
                detail += _port_in_use_hint(reader.base_url, detail, fix=f"[readers.{name}]")
                detail += _start_hint(
                    reader.base_url, reader.model, kind="reader", sidecar=name, root=self.root
                )
            checks.append(Check(f"reader {name}", ok, detail))
        describer = self.config.figures.describer
        ok, detail = self._answers(describer, "the figures stage starts it", "for its figures")
        if not ok and not describer.serve:
            detail += _port_in_use_hint(describer.base_url, detail, fix="[figures.describer]")
            detail += _start_hint(
                describer.base_url, describer.model, kind="describer", sidecar="describer", root=self.root
            )
        checks.append(Check("figures describer", ok, detail, optional=not self.config.figures.enabled))
        checks.extend(self._model_service_checks())
        checks.extend(self._aux_service_checks())
        return checks

    def _model_service_checks(self) -> list[Check]:
        vision = _vision_enabled(self.config)
        checks: list[Check] = []
        generators = {
            "generator": self.config.generator,
            **{f"{role} generator": model for role, model in self.config.generator_roles.items()},
        }
        for who, model in generators.items():
            ok, detail = self._answers(model)
            if not ok and not model.serve:
                table = "[generator]" if who == "generator" else f"[generators.{who.split()[0]}]"
                detail += _port_in_use_hint(model.base_url, detail, fix=table)
                detail += _start_hint(
                    model.base_url, model.model, kind="model", root=self.root, vision=vision
                )
            checks.append(Check(who, ok, detail))
            if vision and _uses_mlx_lm_server(model.serve):
                cmd = _sidecar_command("serve.sh", self.root, "teacher")
                checks.append(
                    Check(
                        f"{who} vision",
                        ok=False,
                        detail=(
                            f"{who} serve uses text-only mlx_lm.server, which rejects image_url inputs; "
                            f'use `{cmd}` (or serve = ["sidecar/serve.sh", "teacher"]) for vision recipes'
                        ),
                        optional=True,
                    )
                )
        ok, detail = self._answers(self.config.judge)
        if not ok and not self.config.judge.serve:
            detail += _port_in_use_hint(self.config.judge.base_url, detail, fix="[judge]")
            detail += _start_hint(
                self.config.judge.base_url,
                self.config.judge.model,
                kind="model",
                role="judge",
                root=self.root,
            )
        checks.append(Check("judge", ok, detail, optional=True))
        return checks

    def _aux_service_checks(self) -> list[Check]:
        from chaos_to_model.adapters.generator import probe_model  # noqa: PLC0415

        checks: list[Check] = []
        if self.config.spans.enabled:
            ok, detail = probe_model(self.config.spans.base_url, self.config.spans.model)
            checks.append(Check("span checker", ok, detail))
        if self.config.decontamination.embedding.enabled:
            embedding = self.config.decontamination.embedding
            ok, detail = probe_model(embedding.base_url, embedding.model)
            if not ok and urlsplit(embedding.base_url).hostname in _LOCAL_HOSTS:
                detail += (
                    "; start it with `c2m serve-embeddings` or point [decontamination.embedding] base_url "
                    "at another OpenAI-compatible embeddings server"
                )
            checks.append(Check("decontamination embedding", ok, detail))
        return checks

    def check_model_ready(self, model: ChatModelConfig, who: str, fix: str) -> None:
        from chaos_to_model.adapters.generator import probe_model  # noqa: PLC0415

        startable = isinstance(model, ServedConfig)
        ready, detail = self._answers(model) if startable else probe_model(model.base_url, model.model)
        if not ready:
            role: Literal["generator", "judge"] = "judge" if fix == "[judge]" else "generator"
            port_busy = _port_in_use_hint(model.base_url, detail, fix=fix)
            start = (
                _start_hint(
                    model.base_url,
                    model.model,
                    kind="model",
                    role=role,
                    root=self.root,
                    vision=_vision_enabled(self.config),
                )
                if startable and not model.serve
                else ""
            )
            if start:
                raise ConfigError(f"{who} is not ready: {detail}{port_busy}{start}, or fix {fix} in c2m.toml")
            hint = " (with a serve command there, c2m starts it)" if startable and not model.serve else ""
            raise ConfigError(
                f"{who} is not ready: {detail}{port_busy}; start it, or fix {fix} in c2m.toml{hint}"
            )

    def _answers(
        self,
        model: ServedConfig,
        starter: str = "the stage that needs it starts it",
        when: str = "when it has work",
    ) -> tuple[bool, str]:
        from chaos_to_model.adapters.generator import probe_model  # noqa: PLC0415

        ok, detail = probe_model(model.base_url, model.model)
        if ok or not model.serve:
            return ok, detail
        return self._servable(model.serve, starter, when)

    def _servable(self, command: Sequence[str], starter: str, when: str) -> tuple[bool, str]:
        from chaos_to_model.adapters.serving import resolve_serve  # noqa: PLC0415

        if resolve_serve(command, self.root) is None:
            return False, f"not running, and its serve command {command[0]!r} is not found from {self.root}"
        return True, f"not running; {starter} ({' '.join(command)}) {when}, and stops it after"

    def _match_document_prefix(
        self, prefix: str, *, con: duckdb.DuckDBPyConnection | None = None
    ) -> list[str]:
        active_con = connect(self._tables) if con is None else con
        rows = active_con.execute(_EXPAND, [prefix.lower() + "%"]).fetchall()
        return [str(row[0]) for row in rows]

    def expand(self, prefix: str) -> str:
        if len(prefix) < _MIN_PREFIX:
            raise ConfigError(f"a document prefix needs at least {_MIN_PREFIX} characters, got {prefix!r}")
        found = self._match_document_prefix(prefix)
        if not found:
            raise ConfigError(f"no document matches {prefix!r}")
        if len(found) > 1:
            raise ConfigError(f"{prefix!r} matches {len(found)} documents; give more characters")
        return found[0]

    def corpus(self) -> CorpusReport:
        con = connect(self._tables)
        documents, chars = _one(con, "select count(*), coalesce(sum(chars), 0) from current_compositions")
        works, clustered = _one(con, "select count(distinct work_id), count(*) from current_works")
        defaults = ExportProfile()
        boilerplate, total = _one(
            con, _BOILERPLATE, [defaults.boilerplate_works, sorted(HEADINGS), defaults.boilerplate_min_chars]
        )
        median, largest = _one(con, _CHARS_PER_WORK)
        (opted_out,) = _one(con, "select count(*) from current_catalog where opted_out")
        (hints,) = _one(con, "select count(*) from rights_hints")
        assets = {str(role): int(count) for role, count in con.execute(_ASSETS_BY_ROLE).fetchall()}
        (opted_out_assets,) = _one(con, _OPTED_OUT_ASSETS)
        return CorpusReport(
            documents=documents,
            works=works,
            duplicate_documents=clustered - works,
            chars=chars,
            languages=dict(con.execute(_LANGUAGES).fetchall()),
            splits=dict(con.execute(_SPLITS).fetchall()),
            sensitivity=dict(con.execute(_SENSITIVITY).fetchall()),
            pii=dict(con.execute("select kind, count(*) from current_pii group by 1 order by 1").fetchall()),
            boilerplate_share=round(boilerplate / total, 6) if total else 0.0,
            quality={
                signal: tuple(quantiles)
                for signal, quantiles in con.execute(_QUALITY).fetchall()
                if quantiles is not None
            },
            chars_per_work=(int(median or 0), int(largest or 0)),
            rights=dict(con.execute(_CORPUS_RIGHTS).fetchall()),
            opted_out=opted_out,
            rights_hints=hints,
            assets=assets,
            opted_out_assets=int(opted_out_assets),
        )

    def set_rights(self, doc: str, rights: Rights, *, asserted_by: str | None = None) -> None:
        from chaos_to_model.pipeline.lock import workspace_lock  # noqa: PLC0415

        validate_rights(rights, self.config.rights)
        doc = self.expand(doc)
        assertion = make_event(
            RightsRow,
            doc_sha256=doc,
            **rights.model_dump(),
            asserted_by=asserted_by or _user(),
            asserted_at=utcnow(),
        )
        with workspace_lock(self.root):
            self._tables.insert_if_absent("rights", [assertion])

    def set_sensitivity(
        self, doc: str, level: SensitivityLevel, *, note: str, decided_by: str | None = None
    ) -> None:
        from chaos_to_model.pipeline.lock import workspace_lock  # noqa: PLC0415

        if not note.strip():
            raise ConfigError("a sensitivity decision needs a note saying why")
        doc = self.expand(doc)
        decision = make_event(
            SensitivityDecisionRow,
            doc_sha256=doc,
            level=level,
            decided_by=decided_by or _user(),
            decided_at=utcnow(),
            note=note.strip(),
        )
        with workspace_lock(self.root):
            self._tables.insert_if_absent("sensitivity_decisions", [decision])

    def resolve_review(
        self, doc: str, page: int, pick: str, *, note: str | None = None, reviewer: str | None = None
    ) -> None:
        from chaos_to_model.pipeline.lock import workspace_lock  # noqa: PLC0415

        doc = self.expand(doc)
        found = connect(self._tables).execute(_RESOLUTION, [doc, page]).fetchone()
        if found is None:
            raise ConfigError(f"no resolution for page {page} of {doc}")
        resolution_id, candidates = found
        chosen = next((candidate for candidate in candidates if candidate["reader"] == pick), None)
        if chosen is None:
            readers = [candidate["reader"] for candidate in candidates]
            raise ConfigError(f"{pick!r} did not read page {page} of {doc}; choose one of {readers}")
        decision = make_event(
            ReviewRow,
            doc_sha256=doc,
            page_no=page,
            resolution_id=resolution_id,
            picked_reader=pick,
            picked_parse_id=chosen["parse_id"],
            reviewer=reviewer or _user(),
            decided_at=utcnow(),
            note=note,
        )
        with workspace_lock(self.root):
            self._tables.insert_if_absent("reviews", [decision])

    def label(
        self,
        pair_id: str,
        *,
        supported: bool | None,
        correct: bool | None = None,
        labelled_by: str | None = None,
    ) -> None:
        from chaos_to_model.pipeline.lock import workspace_lock  # noqa: PLC0415

        if not self._tables.rows("qa_pairs", QaPairRow, filter=f"id = {quote(pair_id)} AND accepted"):
            raise ConfigError(f"no accepted question-answer pair has id {pair_id}")
        label = make_event(
            LabelRow,
            pair_id=pair_id,
            supported=supported,
            labelled_by=labelled_by or _user(),
            labelled_at=utcnow(),
            correct=correct,
        )
        with workspace_lock(self.root):
            self._tables.insert_if_absent("labels", [label])

    def set_metadata(  # noqa: PLR0913
        self,
        doc: str,
        *,
        title: str | None = None,
        creators: Sequence[CreatorName] | None = None,
        publisher: str | None = None,
        issued: str | None = None,
        clear: Sequence[MetadataField] = (),
        note: str,
        decided_by: str | None = None,
        write: bool = True,
    ) -> tuple[WriteResult, ...]:
        from chaos_to_model.editions import write_editions  # noqa: PLC0415
        from chaos_to_model.metadata_ops import decision  # noqa: PLC0415

        full = self.expand(doc)
        by = decided_by or _user()
        row = decision(
            full,
            title=title,
            creators=creators,
            publisher=publisher,
            issued=issued,
            clear=clear,
            note=note,
            decided_by=by,
            regions=self.config.pii.phone_regions,
            today=utcnow().date(),
        )

        def decide(sandbox: Sandbox) -> tuple[WriteResult, ...]:
            self._tables.insert_if_absent("metadata_decisions", [row])
            if not write:
                return ()
            return write_editions(
                self.root, self.inbox, [full], explicit=True, written_by=by, sandbox=sandbox
            )

        return self._write_back(decide)

    def write_metadata(self, docs: Sequence[str] = ()) -> tuple[WriteResult, ...]:
        from chaos_to_model.editions import write_editions  # noqa: PLC0415

        named = [self.expand(doc) for doc in docs]
        writer = _user()
        return self._write_back(
            lambda sandbox: write_editions(
                self.root, self.inbox, named or None, explicit=bool(named), written_by=writer, sandbox=sandbox
            )
        )

    def restore_metadata(self, docs: Sequence[str] = (), *, every: bool = False) -> tuple[WriteResult, ...]:
        from chaos_to_model.editions import restore_editions  # noqa: PLC0415

        if bool(docs) == every:
            raise ConfigError(
                "give documents or --all, not both"
                if every
                else "name the documents to restore, or pass --all"
            )
        named = [self.expand(doc) for doc in docs]
        writer = _user()
        return self._write_back(
            lambda _: restore_editions(self.root, self.inbox, named or None, written_by=writer)
        )

    def _write_back(self, write: Callable[[Sandbox], tuple[WriteResult, ...]]) -> tuple[WriteResult, ...]:
        from chaos_to_model.metadata_ops import touched_paths  # noqa: PLC0415
        from chaos_to_model.pipeline.lock import workspace_lock  # noqa: PLC0415

        with workspace_lock(self.root), self._sandbox([self.inbox]) as sandbox:
            results = write(sandbox)
        if touched := touched_paths(results):
            self.ingest(touched)
        return results

    def _ingest(
        self, roots: Sequence[Path], rights: Rights | None, sandbox: Sandbox | None = None
    ) -> IngestStage:
        from chaos_to_model.stages.ingest import IngestStage  # noqa: PLC0415

        return IngestStage(
            self.config.ingest,
            roots,
            rights or Rights(status=RightsStatus.UNKNOWN),
            self.config.rights,
            skip=(self.root,),
            keep=(self.inbox,),
            sandbox=sandbox,
        )

    def _stages(self, sandbox: Sandbox | None = None) -> list[Stage]:
        from chaos_to_model.stages.order import build_stages  # noqa: PLC0415

        roots = [self.inbox] if self.inbox.is_dir() else []
        return build_stages(self.config, self._ingest(roots, None, sandbox))

    def sandbox_endpoints(self, roots: Sequence[Path] = ()) -> tuple[object, ...]:
        return self._sandbox(roots).endpoints

    def _sandbox(self, roots: Sequence[Path]) -> Sandbox:
        from chaos_to_model.adapters.docling import model_cache_dirs  # noqa: PLC0415
        from chaos_to_model.pipeline.sandbox import Sandbox  # noqa: PLC0415
        from chaos_to_model.pipeline.seatbelt import endpoint_of  # noqa: PLC0415

        readable = (self.root / "objects", self.root / "tables", *model_cache_dirs(), *roots)
        urls = [reader.base_url for reader in self.config.readers.values()]
        if self.config.figures.enabled:
            urls.append(self.config.figures.describer.base_url)
        endpoints = tuple(endpoint_of(url) for url in urls) if self.config.sandbox.enabled else ()
        return Sandbox(self.config.sandbox, readable, endpoints)

    def _renderer(  # noqa: PLR0913
        self,
        sandbox: Sandbox,
        doc: str,
        media: MediaType,
        *,
        dpi: float,
        max_side: int,
        crop: BBox | None = None,
    ) -> Callable[[int], PageImage]:
        from chaos_to_model.adapters.page_image import (  # noqa: PLC0415
            RenderedPage,
            page_image_of,
            render_page_image,
        )

        path = ObjectStore(self.root).path_of(doc)
        box = None if crop is None else (crop.l, crop.t, crop.r, crop.b)

        def render(page: int) -> PageImage:
            reply = sandbox.call(
                render_page_image, path, media, page, dpi, max_side, box, decode=RenderedPage.model_validate
            )
            return page_image_of(reply, max_side=max_side)

        return render

    def _covered(self) -> frozenset[str]:
        from chaos_to_model.adapters.ocr import supported_languages  # noqa: PLC0415
        from chaos_to_model.scripts import scripts_covered  # noqa: PLC0415

        return scripts_covered(self.config.parse.ocr_languages or supported_languages())

    def _runner(
        self,
        stages: Sequence[Stage],
        argv: Sequence[str],
        on_progress: ProgressCallback | None,
        sandbox: Sandbox | None = None,
    ) -> Runner:
        from chaos_to_model.pipeline.events import StageEventSink  # noqa: PLC0415
        from chaos_to_model.pipeline.fingerprint import collect_fingerprint  # noqa: PLC0415
        from chaos_to_model.pipeline.runner import Runner  # noqa: PLC0415

        return Runner(
            self.root,
            stages,
            self.config.runner,
            collect_fingerprint(self.config.readers),
            config_json=self.config.model_dump_json(),
            argv=argv,
            on_progress=on_progress,
            event_sink=on_progress if isinstance(on_progress, StageEventSink) else None,
            sandbox=sandbox,
        )

    def _shown(
        self,
        table: str,
        row: Frozen,
        *,
        con: duckdb.DuckDBPyConnection | None = None,
        include_metadata: bool = True,
    ) -> ShowResult:
        lineage = row.lineage if isinstance(row, ObjectRow) else None
        doc: str | None = getattr(row, "doc_sha256", None)
        if doc is None and lineage is not None and lineage.sources:
            doc = lineage.sources[0].doc_sha256
        paths: tuple[str, ...] = ()
        rights: dict[str, Any] | None = None
        metadata: MetadataShown | None = None
        if doc is not None:
            active_con = connect(self._tables) if con is None else con
            paths = tuple(str(path) for (path,) in active_con.execute(_PATHS, [doc]).fetchall())
            current = active_con.execute(_RIGHTS, [doc]).to_arrow_table().to_pylist()
            if current:
                rights = {key: None if value is None else str(value) for key, value in current[0].items()}
            if include_metadata and table == "documents":
                from chaos_to_model.metadata_ops import shown_metadata  # noqa: PLC0415

                metadata = shown_metadata(active_con, doc, paths)
        visible = row.model_dump(mode="json", exclude=_HIDDEN_COLUMNS)
        for column in _SUMMARIZED_COLUMNS:
            value = visible.get(column)
            if isinstance(value, str) and len(value) > _SUMMARIZE_AFTER:
                visible[column] = f"<{len(value):,} chars>"
        steps = tuple(step.model_dump(mode="json") for step in lineage.steps) if lineage is not None else ()
        return ShowResult(table, visible, steps, paths, rights, metadata)


_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_DEFAULT_MLX_PORT = 8080
_VISION_RECIPES = frozenset(
    {
        "interleaved_qa",
        "cross_modal_bridge",
        "visual_solve",
        "figure_to_code",
        "visual_ground",
        "contrastive_abstain",
    }
)
_VISION_VET_CHECKS = frozenset({"visual_necessary", "prose_necessary"})


def _vision_enabled(config: WorkspaceConfig) -> bool:
    return any(recipe.kind in _VISION_RECIPES for recipe in config.recipes.values()) or any(
        check in _VISION_VET_CHECKS for check in config.vet.checks
    )


def _uses_mlx_lm_server(command: Sequence[str]) -> bool:
    if not command:
        return False
    return Path(command[0]).name == "mlx_lm.server" or "mlx_lm.server" in command


def _sidecar_command(script: str, root: Path | None, *args: str) -> str:
    from chaos_to_model.adapters.serving import resolve_serve  # noqa: PLC0415

    raw = (f"sidecar/{script}", *args)
    resolved = resolve_serve(raw, root or Path.cwd())
    return shlex.join(resolved if resolved is not None else raw)


def _port_in_use_hint(base_url: str, detail: str, *, fix: str) -> str:
    if "does not list" not in detail:
        return ""
    parsed = urlsplit(base_url)
    try:
        port = parsed.port
    except ValueError:
        port = None
    where = f" on :{port}" if port is not None else ""
    return (
        f" (another model is already serving{where}; stop it first, give {fix} its own port, "
        "or configure serve on both roles so c2m swaps them)"
    )


def _darwin_model_hint(
    port_num: int | None,
    model: str,
    *,
    role: Literal["generator", "judge"],
    root: Path | None,
    vision: bool,
) -> str:
    if vision and role == "generator":
        cmd = _sidecar_command("serve.sh", root, "teacher")
        return f"; start it with `{cmd}` (for vision recipes) or uncomment serve in c2m.toml"
    if role == "judge" and "qwen4" in model.lower():
        cmd = _sidecar_command("serve.sh", root, "judge")
        return f"; start it with `{cmd}` or uncomment serve in c2m.toml"
    port = f" --port {port_num}" if port_num is not None and port_num != _DEFAULT_MLX_PORT else ""
    return f"; start it with `mlx_lm.server --model {model}{port}` or uncomment serve in c2m.toml"


def _start_hint(  # noqa: PLR0913
    base_url: str,
    model: str,
    *,
    kind: Literal["reader", "describer", "model"],
    sidecar: str | None = None,
    role: Literal["generator", "judge"] = "generator",
    root: Path | None = None,
    vision: bool = False,
) -> str:
    parsed = urlsplit(base_url)
    if parsed.hostname not in _LOCAL_HOSTS:
        return ""
    if kind == "reader":
        name = sidecar or "paddleocr-vl"
        cmd = _sidecar_command("serve.sh", root, name)
        return f"; start it with `{cmd}` or uncomment serve under [readers.{name}] in c2m.toml"
    if kind == "describer":
        name = sidecar or "describer"
        cmd = _sidecar_command("serve.sh", root, name)
        return f"; start it with `{cmd}` or uncomment serve under [figures.describer] in c2m.toml"
    if sys.platform == "darwin":
        try:
            port_num = parsed.port
        except ValueError:
            port_num = None
        return _darwin_model_hint(port_num, model, role=role, root=root, vision=vision)
    sidecar_role = "judge" if role == "judge" else "teacher"
    cmd = _sidecar_command("serve.sh", root, sidecar_role)
    workspace_arg = shlex.quote(str(root)) if root is not None else "<workspace>"
    then_cmd = "uv run c2m judge" if role == "judge" else "uv run c2m synthesize"
    return (
        f"; start it with `{cmd}` or `uv run python -m scripts.serve_model run --role {role} "
        f'--workspace {workspace_arg} --then "{then_cmd}"`, or uncomment serve in c2m.linux.toml'
    )


def _prefixed_progress(on_progress: ProgressCallback | None, prefix: str) -> ProgressCallback | None:
    if on_progress is None:
        return None
    return lambda stage, done, total: on_progress(f"{prefix} {stage}", done, total)


def _no_pages(page: int) -> PageImage:
    raise UnitError("no_pages", f"cannot render page {page} of a document without pages")


def _mlx_vlm_check(*, optional: bool) -> Check:
    if importlib.util.find_spec("mlx_vlm") is None:
        return Check(
            "mlx-vlm",
            ok=False,
            detail="not installed; run `uv sync --frozen --extra vlm` for multimodal proxy evaluation",
            optional=optional,
        )
    try:
        detail = f"mlx-vlm {version('mlx-vlm')}"
    except PackageNotFoundError:
        detail = "installed"
    return Check("mlx-vlm", ok=True, detail=detail, optional=optional)


def _user() -> str:
    return f"cli:{getpass.getuser()}"


def busy_seconds(intervals: Sequence[tuple[float, float]]) -> float:
    total, reach = 0.0, float("-inf")
    for start, duration in sorted(intervals):
        end = start + duration
        if end > reach:
            total += end - max(start, reach)
            reach = end
    return total


def _throughput(connection: duckdb.DuckDBPyConnection) -> tuple[Throughput, ...]:
    groups: dict[tuple[str, str | None], list[tuple[str, float, float, int]]] = {}
    for stage, label, run_id, start, duration, pages in connection.execute(_UNIT_TIMES).fetchall():
        groups.setdefault((stage, label), []).append((run_id, float(start), float(duration), int(pages or 0)))
    report: list[Throughput] = []
    for (stage, label), units in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1] or "")):
        runs: dict[str, list[tuple[float, float]]] = {}
        for run_id, start, duration, _ in units:
            runs.setdefault(run_id, []).append((start, duration))
        seconds = sum(busy_seconds(intervals) for intervals in runs.values())
        report.append(Throughput(stage, label, len(units), sum(unit[3] for unit in units), seconds))
    return tuple(report)


def _one(
    connection: duckdb.DuckDBPyConnection, query: str, parameters: Sequence[object] = ()
) -> tuple[Any, ...]:
    row = connection.execute(query, list(parameters)).fetchone()
    if row is None:
        raise WorkspaceError(f"query returned no row: {query}")
    return tuple(row)


_DOCUMENT_COUNTS = (
    "select count(*), count(*) filter (where triage.verdict = 'accepted') from current_documents"
)
_QUARANTINED = (
    "select triage.reason, count(*) from current_documents where triage.verdict = 'quarantined' "
    "group by 1 order by 1"
)
_OUTCOMES = "select stage, status, count(*) from ledger_latest group by 1, 2"
_FAILURES = (
    "select stage, error_code, count(*) from ledger_latest where status = 'failed' group by 1, 2 "
    "union all select 'parse', 'partial', count(distinct doc_sha256) from current_parses "
    "where status = 'partial_success' having count(*) > 0 order by 1, 2"
)
_FAILURE_DETAILS = (
    "select stage, error_code, error_message from ledger_latest "
    "where status = 'failed' and error_message is not null and trim(error_message) <> '' "
    "qualify row_number() over (partition by stage, error_code order by started_at desc, id) = 1"
)
_UNIT_TIMES = (
    "select stage, label, run_id, epoch(started_at), duration_s, pages from t_ledger where status = 'ok'"
)
_PATHS = "select distinct path from t_files where doc_sha256 = ? order by 1"
_EXPORT_PATHS = "select path from t_exports order by created_at desc, id desc"
_EXPAND = "select doc_sha256 from current_documents where doc_sha256 like ? limit 2"
_CURRENT_DOCUMENT = "select id from current_documents where doc_sha256 = ?"
_RESOLUTION = "select id, candidates from current_resolutions where doc_sha256 = ? and page_no = ?"
_MIN_PREFIX = 6
_MIN_ROW_PREFIX = 8
_ROW_PREFIX_QUERIES = (
    "select distinct id from current_qa_pairs where id like ? limit 2",
    "select distinct id from current_contexts where id like ? limit 2",
    "select distinct id from current_chunks where id like ? limit 2",
    "select distinct id from current_elements where id like ? limit 2",
    "select distinct id from current_assets where id like ? limit 2",
    "select distinct id from current_pages where id like ? limit 2",
    "select distinct id from current_synthetic_texts where id like ? limit 2",
)
_BROWSE_QUERIES = {
    "qa_pairs": "select id from current_qa_pairs where accepted order by 1 limit ?",
    "documents": (
        "select doc_sha256 from current_documents where triage.verdict = 'accepted' order by 1 limit ?"
    ),
    "contexts": "select id from current_contexts order by 1 limit ?",
    "chunks": "select id from current_chunks order by 1 limit ?",
    "pages": "select id from current_pages order by 1 limit ?",
    "elements": "select id from current_elements order by 1 limit ?",
    "assets": "select id from current_assets order by 1 limit ?",
    "synthetic_texts": "select id from current_synthetic_texts order by 1 limit ?",
    "blocks": "select id from current_blocks order by 1 limit ?",
    "sections": "select id from current_sections order by 1 limit ?",
    "parses": "select id from current_parses order by 1 limit ?",
}
_FIRST_BROWSE_TABLES = ("qa_pairs", "documents", "assets", "synthetic_texts")
_RIGHTS = "select * from current_rights where doc_sha256 = ?"
_LANGUAGES = (
    "select coalesce(l.language, 'und'), sum(length(c.text)) from current_chunks c "
    "left join current_languages l on l.chunk_id = c.id group by 1 order by 2 desc, 1"
)
_SPLITS = "select split, count(distinct work_id) from current_works group by 1 order by 1"
_SENSITIVITY = "select level, count(*) from document_sensitivity group by 1 order by 1"
_BOILERPLATE = (
    "select coalesce(sum(length(b.text)) filter "
    "(where s.works >= ? and not list_contains(?, b.label) and length(b.text) >= ?), 0), "
    "coalesce(sum(length(b.text)), 0) from current_blocks b join block_spread s using (norm_sha256)"
)
_QUALITY = (
    "select 'letter_ratio', quantile_cont(signals.letter_ratio, [0.1, 0.5, 0.9]) from current_quality "
    "union all select 'replacement_ratio', quantile_cont(signals.replacement_ratio, [0.1, 0.5, 0.9]) "
    "from current_quality "
    "union all select 'repetition', quantile_cont(signals.repetition, [0.1, 0.5, 0.9]) from current_quality"
)
_CHARS_PER_WORK = (
    "select median(chars), max(chars) from ("
    "select w.work_id, max(c.chars) as chars from current_works w "
    "join current_compositions c using (doc_sha256) group by 1)"
)
_CORPUS_RIGHTS = (
    "select r.status, count(*) from current_compositions c join current_rights r using (doc_sha256) "
    "group by 1 order by 1"
)
_ASSETS_BY_ROLE = "select role, count(*) from current_assets group by 1 order by 1"
_OPTED_OUT_ASSETS = "select count(*) from current_assets where effective_rights = 'notAllowed'"
_CONTEXT_ASSETS_DOC = "select doc_sha256, asset_ids from current_contexts where doc_sha256 = ? and id = ?"
_CONTEXT_ASSETS_ID = "select doc_sha256, asset_ids from current_contexts where id = ?"
_ASSET_META = (
    "select doc_sha256, asset_sha256, role, caption_text from current_assets "
    "where list_contains(?, doc_sha256)"
)

_LAZY_EXPORTS: dict[str, str] = {
    "DeckSnapshot": "chaos_to_model.inspection.deck",
    "InspectedDocument": "chaos_to_model.inspection.write",
    "InspectedPage": "chaos_to_model.inspection.write",
    "PageImage": "chaos_to_model.adapters.page_image",
}


def __getattr__(name: str) -> object:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is not None:
        return getattr(import_module(module_name), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DOCUMENT_DPI",
    "PAGE_DPI",
    "Check",
    "CorpusReport",
    "DeckSnapshot",
    "InspectedDocument",
    "InspectedPage",
    "PageImage",
    "PairAsset",
    "ReviewItem",
    "ShowResult",
    "SigningKey",
    "StageStatus",
    "Status",
    "Throughput",
    "Workspace",
    "ensure_signing_key",
    "generate_signing_key",
    "nearest",
]
