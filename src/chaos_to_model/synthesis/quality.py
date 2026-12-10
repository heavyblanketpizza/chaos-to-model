import math
import tempfile
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Any, ClassVar

import duckdb
import numpy as np
from pydantic import Field

from chaos_to_model.adapters.generator import ChatRequest
from chaos_to_model.adapters.quality_model import fit, library
from chaos_to_model.config import CompletionIdentity, GeneratorConfig, QualityLabelConfig
from chaos_to_model.core.digest import Digest, digest_of
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.core.model import Frozen
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from chaos_to_model.stages.common import serving, step
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import (
    ChunkRow,
    ClassifierMetrics,
    LinearFeatures,
    QualityClassifierRow,
    QualityLabelRow,
    make_event,
    make_object,
    utcnow,
)
from chaos_to_model.store.tables import TableStore
from chaos_to_model.synthesis.memo import Replies
from chaos_to_model.synthesis.prompts import object_schema
from chaos_to_model.synthesis.recipes import chat_request, parse_reply

SYSTEM = (
    "You rate how much a passage from a document would teach a reader who wants the knowledge in documents "
    "like it. Start at 0 and add a point for each of these that holds:\n"
    "1. It carries some information on a subject: facts, data, instructions or explanations, even if mixed "
    "with navigation, advertising, form fields or broken text.\n"
    "2. It treats a subject coherently, though it may be incomplete, list-like or loosely organized.\n"
    "3. It states its concepts, methods or data clearly enough to learn from, not merely mentions them.\n"
    "4. It is well organized and nearly complete for its topic, as a section of a textbook, manual or "
    "technical guide is, with little that is off the subject.\n"
    "5. It is outstanding to learn from: precise and thorough, with reasoning, worked examples or data a "
    "reader could act on.\n"
    "A passage that is mostly an index, a table of contents, references, contact details, a form or garbled "
    "text scores 0 or 1. Judge the passage in its own language; its language earns and costs nothing. Reply "
    'in JSON with "reason", one or two sentences, then "score", the points from 0 to 5.'
)
USER = "Passage:\n{text}"
SCHEMA: Mapping[str, Any] = MappingProxyType(
    object_schema({"reason": {"type": "string"}, "score": {"type": "integer", "minimum": 0, "maximum": 5}})
)
RUBRIC_ID = digest_of({"system": SYSTEM, "user": USER, "schema": SCHEMA})

FEATURES = LinearFeatures()
ALPHA = 1.0
THRESHOLD = 3
HELD_OUT = 0.1
MIN_LABELS = 20
_MIN_SCORES = 2

_DETAIL = 300

_PENDING = """
select c.id, c.doc_sha256 from current_chunks c
where length(c.text) >= $min_chars
order by sha256(cast($seed as varchar) || ':' || c.norm_sha256), c.id
limit $chunks
"""
_LABELS = """
select l.chunk_id, l.doc_sha256, l.score, c.text
from current_quality_labels l
join (select distinct id, doc_sha256, text from t_chunks) c
    on c.id = l.chunk_id and c.doc_sha256 = l.doc_sha256
where l.rubric_id = $rubric and l.model = $model and l.score is not null
order by l.chunk_id
"""
_TALLY = """
select
    model, rubric_id = $rubric, count(*), count(score),
    list(score order by score) filter (score is not null)
from current_quality_labels group by all order by 1, 2
"""


class _Rating(Frozen):
    reason: str
    score: Annotated[int, Field(ge=0, le=5)]


def rating_request(text: str, max_tokens: int) -> ChatRequest:
    return chat_request(SYSTEM, USER.format(text=text), max_tokens, SCHEMA)


def rating(content: str, finish_reason: str | None) -> tuple[int | None, str | None]:
    if finish_reason != "stop":
        return None, f"no score: the reply did not finish ({finish_reason})"
    try:
        found = parse_reply(content, _Rating)
    except ValueError as error:
        return None, f"no score: {error}"[:_DETAIL]
    return found.score, found.reason.strip()[:_DETAIL] or None


class LabelPlan(Frozen):
    generator: CompletionIdentity
    max_tokens: int
    rubric_id: str


class QualityLabelStage:
    name: ClassVar[str] = "quality_label"
    version: ClassVar[int] = 1
    fingerprint_keys: ClassVar[tuple[str, ...]] = ()
    owns: ClassVar[tuple[str, ...]] = ("quality_label",)

    def __init__(self, generator: GeneratorConfig, label: QualityLabelConfig) -> None:
        self.generator = generator
        self.label = label
        self.config = LabelPlan(
            generator=generator.identity, max_tokens=label.max_tokens, rubric_id=RUBRIC_ID
        )
        self.executor = ExecutorSpec(
            kind="threads", workers=generator.concurrency, session=partial(serving, {"generator": generator})
        )
        self._replies = Replies(generator)

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        sample = {"min_chars": self.label.min_chars, "seed": self.label.seed, "chunks": self.label.chunks}
        for chunk_id, doc in ctx.sql().execute(_PENDING, sample).fetchall():
            yield Unit(key=chunk_id, inputs={"chunk_id": chunk_id, "doc_sha256": doc})

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        chunk_id, doc = str(unit.inputs["chunk_id"]), str(unit.inputs["doc_sha256"])
        chunk = ctx.tables.row("chunks", ChunkRow, doc, chunk_id)
        lineage = chunk.lineage.extend(step(ctx, self, tool="chaos-to-model", model=self.generator.label))
        memo = self._replies.memo(ctx.tables, lineage)
        reply = memo.reply(rating_request(chunk.text, self.label.max_tokens), RUBRIC_ID)
        score, reason = rating(reply.content, reply.finish_reason)
        label = make_object(
            QualityLabelRow,
            producer=key,
            lineage=lineage,
            doc_sha256=doc,
            chunk_id=chunk.id,
            rubric_id=RUBRIC_ID,
            model=self.generator.label,
            score=score,
            reason=reason,
            generation_id=reply.id,
        )
        return Output(
            rows={"generations": memo.made, "quality_labels": [label]},
            heads=[HeadUpdate(entity="quality_label", key=chunk.id, producer=key)],
            label="no score" if score is None else f"score {score}",
        )

    def close(self) -> None:
        self._replies.close()


@dataclass(frozen=True, slots=True)
class LabelReport:
    labellers: tuple[tuple[str, bool, int, int, dict[int, int]], ...]


def label_report(connection: duckdb.DuckDBPyConnection) -> LabelReport:
    rows = connection.execute(_TALLY, {"rubric": RUBRIC_ID}).fetchall()
    return LabelReport(
        labellers=tuple(
            (str(model), bool(current), int(labels), int(scored), dict(sorted(Counter(scores or []).items())))
            for model, current, labels, scored, scores in rows
        )
    )


def held_out_documents(counts: Mapping[str, int], seed: int) -> frozenset[str]:
    ordered = sorted(counts, key=lambda doc: digest_of({"seed": seed, "doc": doc}))
    target = max(1, round(HELD_OUT * sum(counts.values())))
    held: list[str] = []
    for doc in ordered[:-1]:
        if sum(counts[found] for found in held) >= target:
            break
        held.append(doc)
    return frozenset(held)


def _ranks(values: np.ndarray[Any, np.dtype[np.float64]]) -> np.ndarray[Any, np.dtype[np.float64]]:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    _, inverse = np.unique(values, return_inverse=True)
    return (np.bincount(inverse, weights=ranks) / np.bincount(inverse))[inverse]


def _correlation(
    left: np.ndarray[Any, np.dtype[np.float64]], right: np.ndarray[Any, np.dtype[np.float64]]
) -> float | None:
    if len(left) < _MIN_SCORES or np.ptp(left) == 0 or np.ptp(right) == 0:
        return None
    return round(float(np.corrcoef(left, right)[0, 1]), 4)


def _ratio(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def classifier_metrics(truth: Sequence[int], scores: Sequence[float]) -> ClassifierMetrics:
    labels = np.asarray(truth, dtype=np.float64)
    found = np.asarray(scores, dtype=np.float64)
    good = labels >= THRESHOLD
    called = np.floor(found + 0.5) >= THRESHOLD
    hits = int(np.sum(good & called))
    precision, recall = _ratio(hits, int(np.sum(called))), _ratio(hits, int(np.sum(good)))
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if precision is not None and recall is not None and precision + recall > 0
        else None
    )
    return ClassifierMetrics(
        labels=len(labels),
        mae=round(float(np.mean(np.abs(labels - found))), 4) if len(labels) else math.nan,
        pearson=_correlation(labels, found),
        spearman=_correlation(_ranks(labels), _ranks(found)),
        threshold=THRESHOLD,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def train_classifier(  # noqa: PLR0913
    connection: duckdb.DuckDBPyConnection,
    tables: TableStore,
    objects: ObjectStore,
    root: Path,
    *,
    name: str,
    labeller: str,
    seed: int,
) -> QualityClassifierRow:
    taken = connection.execute("select count(*) from t_quality_classifiers where name = ?", [name]).fetchone()
    if taken and taken[0]:
        raise ConfigError(
            f"a quality classifier named {name!r} exists: a new rubric, new labels or new settings are a "
            "new name"
        )
    labels = connection.execute(_LABELS, {"rubric": RUBRIC_ID, "model": labeller}).fetchall()
    if len(labels) < MIN_LABELS or len({score for _, _, score, _ in labels}) < _MIN_SCORES:
        raise ConfigError(
            f"{len(labels)} scored labels by {labeller} under this rubric: a classifier needs {MIN_LABELS} "
            "or more, with at least two different scores; run `c2m quality label` first"
        )
    counts = Counter(str(doc) for _, doc, _, _ in labels)
    held = held_out_documents(counts, seed)
    train = [(str(text), int(score)) for _, doc, score, text in labels if doc not in held]
    test = [(str(text), int(score)) for _, doc, score, text in labels if doc in held]
    scorer = fit([text for text, _ in train], [score for _, score in train], FEATURES, ALPHA)
    metrics = (
        classifier_metrics([score for _, score in test], scorer.score([text for text, _ in test]))
        if test
        else None
    )
    with tempfile.TemporaryDirectory(dir=root) as staging:
        weights = Path(staging) / "weights"
        weights.write_bytes(scorer.to_bytes())
        weights_sha256 = objects.put(weights)
    record = make_event(
        QualityClassifierRow,
        name=name,
        rubric_id=RUBRIC_ID,
        labeller=labeller,
        labels=len(labels),
        labels_sha256=digest_of([[str(chunk), int(score)] for chunk, _, score, _ in labels]),
        trained_on=len(train),
        held_out=len(test),
        weights_sha256=weights_sha256,
        features=FEATURES,
        alpha=ALPHA,
        metrics=metrics,
        library=library(),
        trained_at=utcnow(),
    )
    tables.insert_if_absent("quality_classifiers", [record])
    return record
