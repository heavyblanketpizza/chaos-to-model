import hashlib
import inspect
import json
import shutil
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from itertools import groupby
from math import ceil, fsum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import Field, ValidationError

from chaos_to_model.adapters.figure_images import neutral_grey_image
from chaos_to_model.config import ProxyConfig, WorkspaceConfig
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.core.model import Frozen
from chaos_to_model.core.proxy import (
    ArmComparison,
    Estimate,
    MultimodalDelta,
    clustered_mean,
    multimodal_delta,
)
from chaos_to_model.core.proxy import compare_arms as core_compare_arms
from chaos_to_model.core.synthesis import TWINS, SetKind, Variant, refuses
from chaos_to_model.export import verifier
from chaos_to_model.export.bundle import MANIFEST, SET_META, Exporter
from chaos_to_model.export.cards import Manifest
from chaos_to_model.export.scoring import anls, contains, relaxed_numeric
from chaos_to_model.export.sets import (
    CLOSED_INSTRUCTION,
    QUESTIONS,
    RL_BBOX_INSTRUCTION,
    RL_INSTRUCTION,
    RL_MULTIMODAL_INSTRUCTION,
    VARIANTS,
    split_file,
)
from chaos_to_model.export.shards import export_file
from chaos_to_model.store.rows import ExportFile
from chaos_to_model.text import match_key

if TYPE_CHECKING:
    from chaos_to_model.adapters.student import Message

PROXY_VERSION = "c2m.proxy/2"
RUN_FORMAT = "chaos-to-model/proxy/2"
FOLDER = "proxy"
RUN = "run.json"
LOG = "train.log"
ADAPTERS = "adapters"
STAGING_PREFIX = ".tmp-"
TRAIN = "train"
HELD_OUT = ("validation", "test")
METRICS = ("loglik", "exact", "contains")
WINDOW = 32
PREFIX_SHARE = 0.6
MIN_REMAINDER = 8

type Progress = Callable[[str, int, int], None]


class SnapshotInfo(Protocol):
    @property
    def model(self) -> str: ...

    @property
    def path(self) -> Path: ...

    @property
    def revision(self) -> str: ...


class TrainingInfo(Protocol):
    @property
    def loss(self) -> float | None: ...

    @property
    def tokens(self) -> int: ...


class Answers(Protocol):
    def reply(self, messages: "Sequence[Message]", max_tokens: int) -> str: ...

    def loglik(self, messages: "Sequence[Message]", answer: str) -> float: ...


class Student[S: SnapshotInfo](Protocol):
    def version(self) -> str: ...

    def snapshot(self, model: str, revision: str | None) -> S: ...

    def tune(  # noqa: PLR0913
        self,
        snapshot: S,
        rows: Sequence[Any],
        *,
        adapters: Path,
        config: ProxyConfig,
        log: Path,
        on_step: Callable[[int], None] | None = None,
    ) -> AbstractContextManager[tuple[Answers, TrainingInfo]]: ...


class StudentIdentity(Frozen):
    model: str
    revision: str
    license: str


class QuestionScore(Frozen):
    key: str
    row_id: str
    qa_id: str
    work_id: str
    split: str
    variant: str
    of: str | None
    abstain: bool
    contaminated: bool
    reply: str
    refused: bool
    loglik: float
    exact: float
    contains: float
    source: Literal["own", "alt"] = "own"


class Abstention(Frozen):
    gold_abstain: int
    gold_answer: int
    refused: int
    precision: float | None
    recall: float | None
    f1: float | None


class Contamination(Frozen):
    window: int
    checked: int
    flagged: int
    by_variant: dict[str, int]


class ProxyRun(Frozen):
    format: Literal["chaos-to-model/proxy/2"] = RUN_FORMAT
    run_id: str
    export_id: str
    export_path: str
    profile: str
    student: StudentIdentity
    config: ProxyConfig
    trainer: str
    verifier: str
    sets: tuple[ExportFile, ...]
    train_rows: int
    train_loss: float | None
    trained_tokens: int
    adapter: ExportFile | None = None
    scores: dict[str, dict[str, Estimate]]
    clean: dict[str, dict[str, Estimate]]
    gaps: dict[str, dict[str, Estimate]]
    abstention: Abstention | None
    sources: dict[str, dict[str, Estimate]] = Field(default_factory=dict[str, dict[str, Estimate]])
    contamination: Contamination
    memorization: Estimate | None
    multimodal_delta: MultimodalDelta | None = None
    questions: tuple[QuestionScore, ...]


@dataclass(frozen=True, slots=True)
class RunResult:
    run: ProxyRun
    path: Path
    reused: bool


class MetricDifference(Frozen):
    metric: str
    first: float
    second: float
    difference: Estimate


class VariantComparison(Frozen):
    variant: str
    paired: int
    only_first: int
    only_second: int
    metrics: tuple[MetricDifference, ...]


class Comparison(Frozen):
    first: str
    second: str
    variants: tuple[VariantComparison, ...]


@dataclass(frozen=True, slots=True)
class ProxyReport:
    runs: tuple[RunResult, ...]
    comparison: Comparison | None
    arm_comparisons: tuple[ArmComparison, ...] = ()
    family_warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Question:
    key: str
    row_id: str
    messages: "list[Message]"
    answer: str
    qa_id: str
    work_id: str
    split: str
    variant: str
    of: str | None
    abstain: bool
    passage: str | None
    question: str
    source: Literal["own", "alt"] = "own"
    images: tuple[bytes, ...] = ()
    verifier_type: str = "exact"


@dataclass(frozen=True, slots=True)
class _Export:
    export_id: str
    path: Path
    profile: str
    files: tuple[ExportFile, ...]
    train: list[Any]
    questions: list[Question]
    has_images: bool = False
    trainer: str | None = None


class Proxy:
    def __init__(self, root: Path, config: WorkspaceConfig, student: Student[Any] | None = None) -> None:
        self._root = root
        self._config = config
        self._student = student

    def run(self, directory: Path, on_progress: Progress | None = None) -> RunResult:
        found = self.load_export(directory)
        config = self._config.proxy
        if self._student is not None:
            student: Student[Any] = self._student
        elif found.has_images or found.trainer == "mlx-vlm":
            student = _mlx_vlm()
        else:
            student = _mlx()
        trainer = student.version()
        snapshot = student.snapshot(config.model, config.revision)
        run_id = digest_of(
            {
                "proxy": PROXY_VERSION,
                "export_id": found.export_id,
                "student": {"model": snapshot.model, "revision": snapshot.revision},
                "config": config.model_dump(exclude={"model", "revision", "license"}),
                "trainer": trainer,
                "verifier": verifier.VERIFIER,
            }
        )
        base = self._root / FOLDER
        final = base / run_id[:16]
        if (final / RUN).is_file():
            try:
                return RunResult(ProxyRun.model_validate_json((final / RUN).read_bytes()), final, reused=True)
            except ValidationError:
                raise ConfigError(f"{final / RUN} is not a proxy run; remove {final} to run again") from None
        base.mkdir(parents=True, exist_ok=True)
        staging = base / f"{STAGING_PREFIX}{uuid.uuid4().hex}"
        staging.mkdir()
        try:
            run = self._make(
                found, student, snapshot, trainer, run_id, staging=staging, on_progress=on_progress
            )
            (staging / RUN).write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8")
            staging.rename(final)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return RunResult(run, final, reused=False)

    def compare_arms(  # noqa: PLR0913
        self,
        figure_dir: Path,
        caption_dir: Path,
        page_dir: Path,
        *,
        metric: Literal["exact", "contains", "loglik"] = "exact",
        baseline: Literal["caption", "figure", "page"] = "caption",
        on_progress: Progress | None = None,
    ) -> tuple[ArmComparison, ...]:
        figure_run = self.run(figure_dir, on_progress=on_progress).run
        caption_run = self.run(caption_dir, on_progress=on_progress).run
        page_run = self.run(page_dir, on_progress=on_progress).run
        return compare_representation_arms(
            figure_run, caption_run, page_run, metric=metric, baseline=baseline
        )

    def _make(  # noqa: PLR0913
        self,
        found: _Export,
        student: Student[Any],
        snapshot: SnapshotInfo,
        trainer: str,
        run_id: str,
        *,
        staging: Path,
        on_progress: Progress | None,
    ) -> ProxyRun:
        config = steps_for(self._config.proxy, len(found.train))
        report = on_progress or _quiet
        adapters = staging / ADAPTERS
        tainted = contaminated(found.train, [q for q in found.questions if q.variant == Variant.OPEN.value])
        report("train", 0, config.iters)
        with student.tune(
            snapshot,
            found.train,
            adapters=adapters,
            config=config,
            log=staging / LOG,
            on_step=lambda step: report("train", step, config.iters),
        ) as (answers, training):
            scored: list[QuestionScore] = []
            for done, question in enumerate(found.questions):
                report("score", done, len(found.questions))
                scored.append(_score(answers, question, config.max_tokens, tainted))
            report("score", len(found.questions), len(found.questions))
            delta = _blind_delta(answers, found.questions, scored, config.max_tokens, on_progress=report)
            completed = memorization(answers, found.questions, config.max_tokens, on_progress=report)
        adapter_path = adapters / "adapters.safetensors"
        adapter = export_file(staging, adapter_path, None) if adapter_path.is_file() else None
        return ProxyRun(
            run_id=run_id,
            export_id=found.export_id,
            export_path=str(found.path),
            profile=found.profile,
            student=StudentIdentity(model=snapshot.model, revision=snapshot.revision, license=config.license),
            config=config,
            trainer=trainer,
            verifier=verifier.VERIFIER,
            sets=found.files,
            train_rows=len(found.train),
            train_loss=training.loss,
            trained_tokens=training.tokens,
            adapter=adapter,
            scores=by_variant(scored),
            clean=by_variant([question for question in scored if not question.contaminated]),
            gaps=twin_gaps(scored),
            abstention=abstention(scored),
            sources=by_source(scored),
            contamination=Contamination(
                window=WINDOW,
                checked=len(scored),
                flagged=sum(question.contaminated for question in scored),
                by_variant={
                    variant: sum(q.contaminated for q in scored if q.variant == variant)
                    for variant in sorted({q.variant for q in scored})
                },
            ),
            memorization=completed,
            multimodal_delta=delta,
            questions=tuple(scored),
        )

    def load_export(self, directory: Path) -> _Export:
        verification = Exporter(self._root, self._config).verify(directory)
        try:
            manifest = Manifest.model_validate_json((directory / MANIFEST).read_bytes())
        except ValidationError:
            raise ConfigError(
                f"{directory} was written by an older chaos-to-model; export it again"
            ) from None
        summary = manifest.summary.sets
        export_trainer = None if summary is None else summary.trainer
        trl = export_trainer == "trl"
        listed = {file.path: file for file in manifest.files}
        train_file, held_out, variants_file, alt_file = _export_paths(listed)
        meta, variants_meta, alt_meta = (
            f"{SetKind.RL.value}/{SET_META}",
            f"{VARIANTS}/{SET_META}",
            f"{QUESTIONS}/{SET_META}",
        )
        train = sorted(
            (
                _train_row(row, trl=trl, directory=directory)
                for row in _read_rows(directory, train_file, listed)
            ),
            key=_train_sort_key,
        )
        if self._config.proxy.iters > 0 and len(train) < self._config.proxy.batch_size:
            raise ConfigError(
                f"{directory} has {len(train)} sft training rows, fewer than [proxy] batch_size "
                f"({self._config.proxy.batch_size}): export a profile whose recipes include qa"
            )
        questions = _load_questions(
            directory,
            listed,
            held_out=held_out,
            variants_file=variants_file,
            alt_file=alt_file,
            trl=trl,
        )
        files = tuple(
            listed[path]
            for path in (
                train_file,
                *(path for _, path in held_out),
                meta,
                variants_file,
                variants_meta,
                alt_file,
                alt_meta,
            )
            if path is not None and path in listed
        )
        has_images = any(isinstance(entry, Mapping) and bool(entry.get("images")) for entry in train) or any(
            bool(question.images) for question in questions
        )
        return _Export(
            verification.export_id,
            directory.resolve(),
            manifest.summary.profile,
            files,
            train,
            questions,
            has_images=has_images,
            trainer=export_trainer,
        )


def steps_for(config: ProxyConfig, rows: int) -> ProxyConfig:
    if config.epochs is None:
        return config
    wanted = ceil(config.epochs * rows / config.batch_size)
    return config if wanted <= config.iters else config.model_copy(update={"iters": wanted})


def compare(first: ProxyRun, second: ProxyRun) -> Comparison:
    ones = {question.key: question for question in first.questions}
    twos = {question.key: question for question in second.questions}
    compared: list[VariantComparison] = []
    for variant in dict.fromkeys(q.variant for q in (*first.questions, *second.questions)):
        mine = {key for key, q in ones.items() if q.variant == variant}
        theirs = {key for key, q in twos.items() if q.variant == variant}
        keys = sorted(mine & theirs)
        if not keys:
            continue
        works = [ones[key].work_id for key in keys]
        metrics: list[MetricDifference] = []
        for metric in METRICS:
            a = [float(getattr(ones[key], metric)) for key in keys]
            b = [float(getattr(twos[key], metric)) for key in keys]
            metrics.append(
                MetricDifference(
                    metric=metric,
                    first=fsum(a) / len(a),
                    second=fsum(b) / len(b),
                    difference=clustered_mean([y - x for x, y in zip(a, b, strict=True)], works),
                )
            )
        compared.append(
            VariantComparison(
                variant=variant,
                paired=len(keys),
                only_first=len(mine - theirs),
                only_second=len(theirs - mine),
                metrics=tuple(metrics),
            )
        )
    if not compared or compared[0].variant != Variant.OPEN.value:
        raise ConfigError(
            "the two exports share no held-out question: compare exports of one workspace, whose works are "
            "held out alike"
        )
    return Comparison(first=first.run_id, second=second.run_id, variants=tuple(compared))


def compare_representation_arms(
    figure_run: ProxyRun,
    caption_run: ProxyRun,
    page_run: ProxyRun,
    *,
    metric: Literal["exact", "contains", "loglik"] = "exact",
    baseline: Literal["caption", "figure", "page"] = "caption",
) -> tuple[ArmComparison, ...]:
    runs = {"figure": figure_run, "caption": caption_run, "page": page_run}
    opened = {
        name: [question for question in run.questions if question.variant == Variant.OPEN.value]
        for name, run in runs.items()
    }
    indexed: dict[str, dict[str, QuestionScore]] | None = None
    shared: list[str] = []
    if all(len({q.qa_id for q in items}) == len(items) for items in opened.values()):
        by_qa = {name: {q.qa_id: q for q in items} for name, items in opened.items()}
        common_qa = sorted(set(by_qa["figure"]) & set(by_qa["caption"]) & set(by_qa["page"]))
        if common_qa:
            indexed, shared = by_qa, common_qa
    if indexed is None:
        by_key = {name: {q.key: q for q in items} for name, items in opened.items()}
        common_key = sorted(set(by_key["figure"]) & set(by_key["caption"]) & set(by_key["page"]))
        indexed, shared = by_key, common_key
    if not shared:
        raise ConfigError(
            "the three representation arms share no held-out open question: compare exports of one workspace"
        )
    clusters = [indexed["figure"][item_id].work_id for item_id in shared]
    scores = {
        name: [float(getattr(mapping[item_id], metric)) for item_id in shared]
        for name, mapping in indexed.items()
    }
    return core_compare_arms(scores, clusters, baseline=baseline)


def by_variant(scored: Sequence[QuestionScore]) -> dict[str, dict[str, Estimate]]:
    ordered = sorted(scored, key=lambda q: (q.variant != Variant.OPEN.value, q.variant))
    return {variant: _means(list(group)) for variant, group in groupby(ordered, key=lambda q: q.variant)}


def by_source(scored: Sequence[QuestionScore]) -> dict[str, dict[str, Estimate]]:
    opened = [question for question in scored if question.variant == Variant.OPEN.value]
    sources = sorted({question.source for question in opened}, key=lambda source: source != "own")
    if len(sources) < 2:  # noqa: PLR2004
        return {}
    return {source: _means([q for q in opened if q.source == source]) for source in sources}


def _means(questions: Sequence[QuestionScore]) -> dict[str, Estimate]:
    works = [question.work_id for question in questions]
    return {metric: clustered_mean([getattr(q, metric) for q in questions], works) for metric in METRICS}


def twin_gaps(scored: Sequence[QuestionScore]) -> dict[str, dict[str, Estimate]]:
    opened = {q.key: q for q in scored if q.variant == Variant.OPEN.value}
    gaps: dict[str, dict[str, Estimate]] = {}
    for twin in TWINS:
        if pairs := [(opened[q.of], q) for q in scored if q.variant == twin.value and q.of in opened]:
            works = [base.work_id for base, _ in pairs]
            gaps[twin.value] = {
                metric: clustered_mean(
                    [getattr(base, metric) - getattr(other, metric) for base, other in pairs], works
                )
                for metric in METRICS
            }
    return gaps


def abstention(scored: Sequence[QuestionScore]) -> Abstention | None:
    judged = [q for q in scored if q.variant in {Variant.OPEN.value, Variant.DISTRACTOR.value}]
    gold_abstain = sum(q.abstain for q in judged)
    if not gold_abstain:
        return None
    refused = sum(q.refused for q in judged)
    right = sum(q.refused and q.abstain for q in judged)
    precision = right / refused if refused else None
    recall = right / gold_abstain
    return Abstention(
        gold_abstain=gold_abstain,
        gold_answer=len(judged) - gold_abstain,
        refused=refused,
        precision=precision,
        recall=recall,
        f1=None if precision is None or right == 0 else 2 * precision * recall / (precision + recall),
    )


def contaminated(train: Sequence[Any], questions: Sequence[Question]) -> set[str]:
    seen = {
        window
        for row in train
        for message in _train_messages(row)
        for text in said_texts(message)
        for window in _windows(text)
    }
    return {
        question.key
        for question in questions
        if any(not seen.isdisjoint(_windows(text)) for text in (question.question, question.passage or ""))
    }


type _TrainEntry = Sequence[Message] | Mapping[str, Any]


def _train_messages(row: _TrainEntry) -> "Sequence[Message]":
    if isinstance(row, Mapping):
        return cast("Sequence[Message]", row.get("messages", ()))
    return row


def _windows(text: str) -> Iterable[str]:
    key = match_key(text).key
    return (key[i : i + WINDOW] for i in range(len(key) - WINDOW + 1))


def _parquet_table(path: Path, columns: list[str] | None = None) -> pa.Table:
    read = cast("Callable[..., pa.Table]", pq.read_table)
    return read(path) if columns is None else read(path, columns=columns)


def _content_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in cast("list[object]", content):
            if isinstance(part, Mapping):
                entry = cast("Mapping[str, object]", part)
                if entry.get("type") == "text":
                    parts.append(str(entry.get("text", "")))
        return "\n".join(parts)
    return str(content or "")


def said_texts(message: "Message") -> list[str]:
    content = _content_text(message["content"])
    if message["role"] == "user":
        return list(filter(None, parts(content)))
    return [content] if message["role"] == "assistant" else []


def parts(user: str) -> tuple[str | None, str]:
    body = (
        user.removesuffix(f"\n\n{RL_INSTRUCTION}")
        .removesuffix(f"\n\n{RL_MULTIMODAL_INSTRUCTION}")
        .removesuffix(f"\n\n{RL_BBOX_INSTRUCTION}")
        .removesuffix(f"\n\n{CLOSED_INSTRUCTION}")
    )
    if body.startswith("Passage:\n\n") and "\n\nQuestion: " in body:
        passage, question = body.removeprefix("Passage:\n\n").rsplit("\n\nQuestion: ", 1)
        return passage, question
    if "\n\nQuestion: " in body:
        return None, body.rsplit("\n\nQuestion: ", 1)[1]
    return None, body


def memorization(
    answers: Answers,
    questions: Sequence[Question],
    max_tokens: int,
    on_progress: Progress | None = None,
) -> Estimate | None:
    candidates: list[tuple[Question, int, str]] = []
    for question in questions:
        if question.variant != Variant.OPEN.value:
            continue
        cut = int(len(question.question) * PREFIX_SHARE)
        remainder = verifier.key(question.question[cut:])
        if len(remainder) < MIN_REMAINDER or not cut:
            continue
        candidates.append((question, cut, remainder))
    if not candidates:
        return None
    report = on_progress or _quiet
    completed: list[float] = []
    works: list[str] = []
    for done, (question, cut, remainder) in enumerate(candidates):
        report("memo", done, len(candidates))
        reply = answers.reply([{"role": "user", "content": question.question[:cut]}], max_tokens)
        completed.append(1.0 if remainder in verifier.key(reply) else 0.0)
        works.append(question.work_id)
    report("memo", len(candidates), len(candidates))
    return clustered_mean(completed, works)


def _quiet(stage: str, done: int, total: int) -> None:
    del stage, done, total


def _mlx() -> Student[Any]:
    from chaos_to_model.adapters.student import MlxStudent  # noqa: PLC0415

    return MlxStudent()


def _mlx_vlm() -> Student[Any]:
    from chaos_to_model.adapters.vlm_student import MlxVlmStudent  # noqa: PLC0415

    return MlxVlmStudent()


def _accepts_images(fn: Callable[..., Any]) -> bool:
    try:
        parameters = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "images" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )


def _reply(
    answers: Answers,
    messages: "Sequence[Message]",
    max_tokens: int,
    *,
    images: Sequence[bytes] = (),
) -> str:
    if images and _accepts_images(answers.reply):
        return str(cast("Any", answers.reply)(messages, max_tokens, images=images))
    return answers.reply(messages, max_tokens)


def _loglik(
    answers: Answers,
    messages: "Sequence[Message]",
    answer: str,
    *,
    images: Sequence[bytes] = (),
) -> float:
    if images and _accepts_images(answers.loglik):
        return float(cast("Any", answers.loglik)(messages, answer, images=images))
    return answers.loglik(messages, answer)


def _score(answers: Answers, question: Question, max_tokens: int, tainted: set[str]) -> QuestionScore:
    reply = _reply(answers, question.messages, max_tokens, images=question.images)
    loglik = _loglik(answers, question.messages, question.answer, images=question.images)
    return QuestionScore(
        key=question.key,
        row_id=question.row_id,
        qa_id=question.qa_id,
        work_id=question.work_id,
        split=question.split,
        variant=question.variant,
        of=question.of,
        abstain=question.abstain,
        contaminated=question.key in tainted or question.of in tainted,
        reply=reply,
        refused=refuses(reply),
        loglik=loglik / max(len(question.answer), 1),
        exact=score_multimodal_reply(reply, question.answer, verifier_type=question.verifier_type),
        contains=contains(reply, question.answer),
        source=question.source,
    )


def _blind_delta(
    answers: Answers,
    questions: Sequence[Question],
    scored: Sequence[QuestionScore],
    max_tokens: int,
    *,
    on_progress: Progress | None = None,
) -> MultimodalDelta | None:
    pairs = [
        (question, score)
        for question, score in zip(questions, scored, strict=True)
        if question.variant == Variant.OPEN.value and question.images
    ]
    if not pairs:
        pairs = [
            (question, score) for question, score in zip(questions, scored, strict=True) if question.images
        ]
    if not pairs:
        return None
    report = on_progress or _quiet
    grey = neutral_grey_image()
    blind_scores: list[float] = []
    for done, (question, _) in enumerate(pairs):
        report("blind", done, len(pairs))
        blind_scores.append(
            score_multimodal_reply(
                _reply(answers, question.messages, max_tokens, images=(grey,) * len(question.images)),
                question.answer,
                verifier_type=question.verifier_type,
            )
        )
    report("blind", len(pairs), len(pairs))
    return multimodal_delta(
        [score.exact for _, score in pairs],
        blind_scores,
        [question.work_id for question, _ in pairs],
    )


def _facts(sidecar: Path) -> dict[str, dict[str, Any]]:
    records = _parquet_table(sidecar, columns=["id", "qa_ids", "work_ids", "split"]).to_pylist()
    return {record["id"]: record for record in records}


def _row_facts(
    row: Mapping[str, Any],
    facts: Mapping[str, Mapping[str, Any]],
    *,
    default_split: str,
    fallback: Question | None = None,
) -> Mapping[str, Any]:
    row_id = str(row["id"])
    if row_id in facts:
        return facts[row_id]
    qa_id = row.get("qa_id") or (fallback.qa_id if fallback is not None else row_id)
    work_id = row.get("work_id") or (fallback.work_id if fallback is not None else "unknown")
    split = row.get("split") or default_split
    return {"qa_ids": [str(qa_id)], "work_ids": [str(work_id)], "split": str(split)}


def _export_paths(
    listed: Mapping[str, ExportFile],
) -> tuple[str | None, list[tuple[str, str]], str | None, str | None]:
    train_file = _pick_file(
        listed,
        f"{SetKind.SFT.value}/{split_file(TRAIN)}.parquet",
        f"{SetKind.SFT.value}/{split_file(TRAIN)}.jsonl",
    )
    held_out: list[tuple[str, str]] = []
    for split in HELD_OUT:
        chosen = _pick_file(
            listed,
            f"{SetKind.RL.value}/{split}.parquet",
            f"{SetKind.RL.value}/{split_file(split)}.parquet",
            f"{SetKind.RL.value}/{split}.jsonl",
            f"{SetKind.RL.value}/{split_file(split)}.jsonl",
        )
        if chosen is not None:
            held_out.append((split, chosen))
    variants_file = _pick_file(
        listed,
        f"{VARIANTS}/{SetKind.RL.value}.parquet",
        f"{VARIANTS}/{SetKind.RL.value}.jsonl",
    )
    alt_file = _pick_file(
        listed,
        f"{QUESTIONS}/{SetKind.RL.value}.parquet",
        f"{QUESTIONS}/{SetKind.RL.value}.jsonl",
    )
    return train_file, held_out, variants_file, alt_file


def _load_questions(  # noqa: PLR0913
    directory: Path,
    listed: Mapping[str, ExportFile],
    *,
    held_out: Sequence[tuple[str, str]],
    variants_file: str | None,
    alt_file: str | None,
    trl: bool,
) -> list[Question]:
    meta, variants_meta, alt_meta = (
        f"{SetKind.RL.value}/{SET_META}",
        f"{VARIANTS}/{SET_META}",
        f"{QUESTIONS}/{SET_META}",
    )
    rl_rows = [(split, row) for split, path in held_out for row in _read_rows(directory, path, listed)]
    facts = _facts(directory / meta) if meta in listed else {}
    alt = _read_rows(directory, alt_file, listed)
    if alt:
        if alt_meta in listed:
            facts.update(_facts(directory / alt_meta))
        alt = [row for row in alt if _row_facts(row, facts, default_split="test")["split"] in HELD_OUT]
    if not rl_rows and not alt:
        raise ConfigError(
            f"{directory} holds no held-out question with a short answer: its validation and test splits "
            "have no rl rows (whole works are held out by [cluster] splits)"
        )
    opened = {
        str(row["id"]): question_from_row(
            row, _row_facts(row, facts, default_split=split), trl=trl, directory=directory
        )
        for split, row in rl_rows
    }
    opened.update(
        {
            str(row["id"]): question_from_row(
                row,
                _row_facts(row, facts, default_split="test"),
                trl=trl,
                source="alt",
                directory=directory,
            )
            for row in alt
        }
    )
    questions = list(opened.values())
    varied = _read_rows(directory, variants_file, listed)
    if varied and variants_meta in listed:
        facts.update(_facts(directory / variants_meta))
    for row in varied:
        base = opened.get(str(row["of"]))
        if base is not None:
            questions.append(
                question_from_row(
                    row,
                    _row_facts(row, facts, default_split=base.split, fallback=base),
                    trl=trl,
                    of=base,
                    source=base.source,
                    directory=directory,
                )
            )
    questions.sort(key=lambda q: (q.variant != Variant.OPEN.value, q.variant, q.key))
    return questions


def _pick_file(listed: Mapping[str, ExportFile], *candidates: str) -> str | None:
    for path in candidates:
        if path in listed:
            return path
    return None


def _read_rows(directory: Path, path: str | None, listed: Mapping[str, ExportFile]) -> list[dict[str, Any]]:
    if path is None or path not in listed:
        return []
    target = directory / path
    if path.endswith(".parquet"):
        return list(_parquet_table(target).to_pylist())
    return [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]


def score_multimodal_reply(reply: str, answer: str, *, verifier_type: str = "exact") -> float:
    if verifier_type == "anls":
        return anls(reply, answer)
    if verifier_type == "numeric":
        return relaxed_numeric(reply, answer)
    return verifier.score_by(reply, answer, verifier_type)


def _normalize_message(message: Mapping[str, Any]) -> dict[str, Any]:
    content = message.get("content")
    if isinstance(content, list):
        cleaned: list[Any] = [
            {k: v for k, v in cast("Mapping[str, Any]", part).items() if v is not None}
            if isinstance(part, Mapping)
            else part
            for part in cast("list[Any]", content)
        ]
        return {**message, "content": cleaned}
    return dict(message)


def _parse_messages(raw: object) -> list[dict[str, Any]] | None:
    if isinstance(raw, list):
        return [
            _normalize_message(cast("Mapping[str, Any]", item))
            for item in cast("list[object]", raw)
            if isinstance(item, Mapping)
        ]
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("["):
            try:
                parsed: object = json.loads(stripped)
            except ValueError:
                return None
            if isinstance(parsed, list):
                items = cast("list[object]", parsed)
                if all(isinstance(item, Mapping) and "role" in item for item in items):
                    return [_normalize_message(cast("Mapping[str, Any]", item)) for item in items]
    return None


_URI_PREFIXES = ("data:", "http://", "https://")


def _image_url_paths(raw: object) -> Iterator[str]:
    messages = _parse_messages(raw)
    if not messages:
        return
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in cast("list[Any]", content):
            if not isinstance(part, Mapping):
                continue
            part_map = cast("Mapping[str, Any]", part)
            if part_map.get("type") != "image_url":
                continue
            image_url = part_map.get("image_url")
            if isinstance(image_url, Mapping):
                url = cast("Mapping[str, Any]", image_url).get("url")
                if isinstance(url, str) and url and not url.strip().lower().startswith(_URI_PREFIXES):
                    yield url


def extract_images(row: Mapping[str, Any], directory: Path | None = None) -> tuple[bytes, ...]:  # noqa: C901, PLR0912
    resolved: list[bytes] = []
    raw: Any = row.get("images")
    if raw:
        items: Sequence[Any] = cast("Sequence[Any]", raw) if isinstance(raw, list | tuple) else (raw,)
        for item in items:
            if isinstance(item, bytes | bytearray | memoryview):
                resolved.append(bytes(cast("bytes | bytearray | memoryview[Any]", item)))
            elif isinstance(item, Mapping):
                entry = cast("Mapping[str, Any]", item)
                payload = entry.get("bytes")
                if isinstance(payload, bytes | bytearray | memoryview):
                    resolved.append(bytes(cast("bytes | bytearray | memoryview[Any]", payload)))
                elif isinstance(entry.get("path"), str) and directory is not None:
                    candidate = directory / str(entry["path"])
                    if candidate.is_file():
                        resolved.append(candidate.read_bytes())
            elif isinstance(item, str) and directory is not None:
                candidate = directory / item
                if candidate.is_file():
                    resolved.append(candidate.read_bytes())
    if directory is not None:
        sources: list[Any] = [row.get("messages"), row.get("prompt")]
        nested = row.get("input")
        if isinstance(nested, Mapping):
            sources.append(cast("Mapping[str, Any]", nested).get("messages"))
        for source in sources:
            for rel in _image_url_paths(source):
                candidate = directory / rel
                if candidate.is_file():
                    resolved.append(candidate.read_bytes())
    return tuple(dict.fromkeys(resolved))


def _verifier_type(row: Mapping[str, Any]) -> str:
    value = row.get("verifier_type")
    if isinstance(value, str) and value:
        return value
    extra = row.get("extra_info")
    if isinstance(extra, Mapping):
        nested = cast("Mapping[str, Any]", extra).get("verifier_type")
        if isinstance(nested, str) and nested:
            return nested
    return "exact"


def conversation(row: Mapping[str, Any], *, trl: bool) -> "list[Message]":
    if "prompt" in row and "completion" in row:
        prompt_msgs = _parse_messages(row.get("prompt")) or list(row["prompt"])
        completion_msgs = _parse_messages(row.get("completion")) or list(row["completion"])
        return [*prompt_msgs, *completion_msgs]
    if "messages" in row or not trl:
        parsed = _parse_messages(row.get("messages"))
        return list(parsed) if parsed is not None else list(row["messages"])
    return [*row["prompt"], *row["completion"]]


def _train_row(row: Mapping[str, Any], *, trl: bool, directory: Path | None = None) -> _TrainEntry:
    messages = conversation(row, trl=trl)
    images = extract_images(row, directory)
    return {"messages": messages, "images": images} if images else messages


def _train_sort_key(entry: _TrainEntry) -> str:
    if isinstance(entry, Mapping):
        return digest_of(
            {
                "messages": entry["messages"],
                "images": [hashlib.sha256(img).hexdigest() for img in entry.get("images", ())],
            }
        )
    return digest_of(entry)


def question_from_row(  # noqa: PLR0913
    row: Mapping[str, Any],
    facts: Mapping[str, Any],
    *,
    trl: bool,
    of: Question | None = None,
    source: Literal["own", "alt"] = "own",
    directory: Path | None = None,
) -> Question:
    parsed_prompt = _parse_messages(row.get("prompt"))
    parsed_messages = _parse_messages(row.get("messages"))
    if parsed_prompt is not None and (trl or "system" not in row or row.get("system") is None):
        messages: list[Message] = list(parsed_prompt)
    elif parsed_messages is not None:
        messages = list(parsed_messages)
    else:
        messages = [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["prompt"]}]
    raw_answer = row.get("answer")
    if raw_answer is None and isinstance(row.get("reward_model"), Mapping):
        raw_answer = row["reward_model"].get("ground_truth", "")
    answer = str(raw_answer)
    images = extract_images(row, directory)
    vtype = _verifier_type(row)
    user_msg = next((msg for msg in reversed(messages) if msg.get("role") == "user"), messages[-1])
    passage, question = parts(_content_text(user_msg["content"]))
    key_payload: dict[str, Any] = {"messages": messages, "answer": answer}
    if images:
        key_payload["images"] = [hashlib.sha256(img).hexdigest() for img in images]
    return Question(
        key=digest_of(key_payload),
        row_id=str(row["id"]),
        messages=messages,
        answer=answer,
        qa_id=str(facts["qa_ids"][0]),
        work_id=str(facts["work_ids"][0]),
        split=str(facts["split"]),
        variant=str(row["variant"]) if of is not None else Variant.OPEN.value,
        of=None if of is None else of.key,
        abstain=bool(row.get("abstain", False)),
        passage=passage,
        question=question,
        source=source,
        images=images,
        verifier_type=vtype,
    )
