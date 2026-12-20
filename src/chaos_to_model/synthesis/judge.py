import heapq
from collections import defaultdict, deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Any, ClassVar, Literal

import duckdb
from pydantic import BaseModel

from chaos_to_model.adapters.generator import ChatRequest, ImageAttachment
from chaos_to_model.config import CompletionIdentity, GeneratorConfig, JudgeConfig
from chaos_to_model.core.digest import Digest, digest_of
from chaos_to_model.core.judging import (
    CORRECT,
    CORRECTNESS,
    CRITERIA,
    SUPPORTED,
    Agreement,
    Gate,
    model_family,
)
from chaos_to_model.core.model import Frozen
from chaos_to_model.export.select import (
    judge_agreements,
    judge_agreements_by_family,
    judge_agreements_by_language,
)
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from chaos_to_model.stages.common import serving, step
from chaos_to_model.store.arrow import table_to_rows
from chaos_to_model.store.rows import Check, ContextRow, JudgmentRow, QaPairRow, make_object
from chaos_to_model.synthesis.memo import Replies
from chaos_to_model.synthesis.prompts import object_schema
from chaos_to_model.synthesis.recipes import chat_request, parse_reply
from chaos_to_model.synthesis.synthesize import context_images

SYSTEM = "\n".join(
    (
        (
            "You grade question-answer pairs written from documents. Each pair quotes its evidence from its "
            "document. A pair is supported only when all of these hold:"
        ),
        *(f"{number}. {criterion}" for number, criterion in enumerate(CRITERIA, 1)),
        (
            'Judge by the evidence alone, whatever its language. Reply in JSON with "reason", one or two '
            'sentences on what decides it; then "correct", true only when this holds: '
            f'{CORRECTNESS} Then "supported", true only when all three criteria hold.'
        ),
    )
)
USER = "Question: {question}\n\nEvidence:\n{evidence}\n\nAnswer: {answer}\n\nShort answer: {short_answer}"
SCHEMA: Mapping[str, Any] = MappingProxyType(
    object_schema(
        {"reason": {"type": "string"}, "correct": {"type": "boolean"}, "supported": {"type": "boolean"}}
    )
)
PROMPT_ID = digest_of({"system": SYSTEM, "user": USER, "schema": SCHEMA})

MULTIMODAL_SYSTEM = "\n".join(
    (
        (
            "You grade multimodal question-answer pairs written from document passages and attached figure "
            "image(s). Decompose the answer into atomic claims, tag each claim as text or visual, and check "
            "every visual claim directly against the attached image(s) before scoring."
        ),
        *(f"{number}. {criterion}" for number, criterion in enumerate(CRITERIA, 1)),
        (
            'Reply in JSON with "atomic_claims" (list of {"claim", "modality": "text"|"visual", '
            '"supported"}), "reason" (one or two sentences), "correct" (boolean), and "supported" '
            "(true only when every atomic claim is supported and all three criteria hold)."
        ),
    )
)
MULTIMODAL_SCHEMA: Mapping[str, Any] = MappingProxyType(
    object_schema(
        {
            "atomic_claims": {
                "type": "array",
                "items": object_schema(
                    {
                        "claim": {"type": "string"},
                        "modality": {"type": "string", "enum": ["text", "visual"]},
                        "supported": {"type": "boolean"},
                    }
                ),
                "minItems": 1,
            },
            "reason": {"type": "string"},
            "correct": {"type": "boolean"},
            "supported": {"type": "boolean"},
        }
    )
)
MULTIMODAL_PROMPT_ID = digest_of({"system": MULTIMODAL_SYSTEM, "user": USER, "schema": MULTIMODAL_SCHEMA})

VOTES: tuple[tuple[bool, float], ...] = ((False, 0.0), (True, 0.0), (False, 0.7))

_NO_SHORT_ANSWER = "(none)"
_DETAIL = 300

_PENDING = """
select id, doc_sha256 from current_qa_pairs where accepted
union
select p.id, p.doc_sha256 from t_qa_pairs p
join current_labels l on l.pair_id = p.id and l.supported is not null
order by id
"""
_UNLABELLED = (
    "select * from current_qa_pairs where accepted and id not in (select pair_id from t_labels) order by id"
)
_PROGRESS = """
select
    count(*),
    count(*) filter (where j.judge_id = $judge),
    count(*) filter (where j.judge_id = $judge and j.verdict.passed),
    count(*) filter (
        where j.judge_id = $judge
        and exists (select 1 from t_generations g where g.id = j.generation_id and g.prompt_id = $mm_prompt)
    ),
    count(*) filter (
        where j.judge_id = $judge and j.verdict.passed
        and exists (select 1 from t_generations g where g.id = j.generation_id and g.prompt_id = $mm_prompt)
    )
from current_qa_pairs p left join current_judgments j on j.pair_id = p.id
where p.accepted
"""
_LABELS = (
    "select count(*) filter (where supported is not null), count(*) filter (where supported is null), "
    "count(*) filter (where correct is not null) from current_labels"
)
_SPLIT = """
select count(*) from current_judgments
where judge_id = $judge and len(list_distinct([vote.passed for vote in votes])) > 1
"""
_LABELLED_LANGUAGES = """
select p.language, count(*) from current_labels l join pair_facts p using (pair_id)
where l.supported is not null group by 1 order by 1
"""


class JudgePlan(Frozen):
    judge: CompletionIdentity
    max_tokens: int
    prompt_id: str
    multimodal_prompt_id: str = MULTIMODAL_PROMPT_ID


class _Verdict(BaseModel):
    reason: str
    correct: bool
    supported: bool


class _AtomicClaim(BaseModel):
    claim: str
    modality: Literal["text", "visual"]
    supported: bool


class _MultimodalVerdict(BaseModel):
    atomic_claims: tuple[_AtomicClaim, ...]
    reason: str
    correct: bool
    supported: bool


def judge_request(
    pair: QaPairRow, max_tokens: int, *, reverse: bool = False, temperature: float = 0.0
) -> ChatRequest:
    quotes = [cited.quote for cited in (*pair.evidence, *(pair.partner_evidence or ()))]
    evidence = "\n".join(
        f"{number}. {quote}" for number, quote in enumerate(reversed(quotes) if reverse else quotes, 1)
    )
    user = USER.format(
        question=pair.question,
        evidence=evidence,
        answer=pair.answer,
        short_answer=pair.short_answer or _NO_SHORT_ANSWER,
    )
    return chat_request(SYSTEM, user, max_tokens, SCHEMA, temperature)


def multimodal_judge_request(  # noqa: PLR0913
    pair: QaPairRow,
    images: Sequence[ImageAttachment],
    max_tokens: int,
    *,
    reverse: bool = False,
    temperature: float = 0.0,
    seed: int = 0,
) -> ChatRequest:
    quotes = [cited.quote for cited in (*pair.evidence, *(pair.partner_evidence or ()))]
    evidence = (
        "\n".join(
            f"{number}. {quote}" for number, quote in enumerate(reversed(quotes) if reverse else quotes, 1)
        )
        or "(see attached figure image(s))"
    )
    user = USER.format(
        question=pair.question,
        evidence=evidence,
        answer=pair.answer,
        short_answer=pair.short_answer or _NO_SHORT_ANSWER,
    )
    ordered_images = tuple(reversed(images)) if reverse else tuple(images)
    return chat_request(
        MULTIMODAL_SYSTEM,
        user,
        max_tokens,
        MULTIMODAL_SCHEMA,
        temperature,
        images=ordered_images,
        seed=seed,
    )


def judge_requests(pair: QaPairRow, max_tokens: int) -> tuple[ChatRequest, ...]:
    return tuple(
        judge_request(pair, max_tokens, reverse=reverse, temperature=temperature)
        for reverse, temperature in VOTES
    )


def multimodal_judge_requests(
    pair: QaPairRow, images: Sequence[ImageAttachment], max_tokens: int
) -> tuple[ChatRequest, ...]:
    return tuple(
        multimodal_judge_request(
            pair, images, max_tokens, reverse=reverse, temperature=temperature, seed=index
        )
        for index, (reverse, temperature) in enumerate(VOTES)
    )


def verdict(content: str, finish_reason: str | None) -> tuple[Check, Check]:
    if finish_reason != "stop":
        detail = f"no verdict: the reply did not finish ({finish_reason})"
    else:
        try:
            found = parse_reply(content, _Verdict)
        except ValueError as error:
            detail = f"no verdict: {error}"[:_DETAIL]
        else:
            return (
                Check(name=SUPPORTED, passed=found.supported, detail=found.reason.strip()[:_DETAIL] or None),
                Check(name=CORRECT, passed=found.correct, detail=None),
            )
    return Check(name=SUPPORTED, passed=False, detail=detail), Check(
        name=CORRECT, passed=False, detail=detail
    )


def multimodal_verdict(content: str, finish_reason: str | None) -> tuple[Check, Check]:
    """Parse critique-before-score atomic claims; fail support if any atomic claim is unsupported."""
    if finish_reason != "stop":
        detail = f"no verdict: the reply did not finish ({finish_reason})"
    else:
        try:
            found = parse_reply(content, _MultimodalVerdict)
        except ValueError as error:
            detail = f"no verdict: {error}"[:_DETAIL]
        else:
            all_claims = bool(found.atomic_claims) and all(claim.supported for claim in found.atomic_claims)
            supported = found.supported and all_claims
            return (
                Check(name=SUPPORTED, passed=supported, detail=found.reason.strip()[:_DETAIL] or None),
                Check(name=CORRECT, passed=found.correct, detail=None),
            )
    return Check(name=SUPPORTED, passed=False, detail=detail), Check(
        name=CORRECT, passed=False, detail=detail
    )


def majority(votes: Sequence[Check]) -> Check:
    passed = 2 * sum(vote.passed for vote in votes) > len(votes)
    first = next(vote for vote in votes if vote.passed == passed)
    return Check(name=first.name, passed=passed, detail=first.detail)


class JudgeStage:
    name: ClassVar[str] = "judge"
    version: ClassVar[int] = 3
    fingerprint_keys: ClassVar[tuple[str, ...]] = ()
    owns: ClassVar[tuple[str, ...]] = ("judgment",)

    def __init__(self, judge: JudgeConfig) -> None:
        self.judge = judge
        self.config = JudgePlan(
            judge=judge.identity,
            max_tokens=judge.max_tokens,
            prompt_id=PROMPT_ID,
            multimodal_prompt_id=MULTIMODAL_PROMPT_ID,
        )
        self.executor = ExecutorSpec(
            kind="threads", workers=judge.concurrency, session=partial(serving, {"judge": judge})
        )
        self._replies = Replies(judge)

    @property
    def judge_id(self) -> Digest:
        return digest_of({"version": self.version, "plan": self.config})

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        for pair_id, doc in ctx.sql().execute(_PENDING).fetchall():
            yield Unit(key=pair_id, inputs={"pair_id": pair_id, "doc_sha256": doc})

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        pair_id, doc = str(unit.inputs["pair_id"]), str(unit.inputs["doc_sha256"])
        pair = ctx.tables.row("qa_pairs", QaPairRow, doc, pair_id)
        lineage = pair.lineage.extend(step(ctx, self, tool="chaos-to-model", model=self.judge.label))
        memo = self._replies.memo(ctx.tables, lineage)
        images = _pair_images(ctx, pair, max_images=self.judge.max_images)
        if images:
            replies = [
                memo.reply(request, MULTIMODAL_PROMPT_ID)
                for request in multimodal_judge_requests(pair, images, self.judge.max_tokens)
            ]
            votes, correct = zip(
                *(multimodal_verdict(reply.content, reply.finish_reason) for reply in replies), strict=True
            )
        else:
            replies = [
                memo.reply(request, PROMPT_ID) for request in judge_requests(pair, self.judge.max_tokens)
            ]
            votes, correct = zip(
                *(verdict(reply.content, reply.finish_reason) for reply in replies), strict=True
            )
        judgment = make_object(
            JudgmentRow,
            producer=key,
            lineage=lineage,
            pair_id=pair.id,
            doc_sha256=pair.doc_sha256,
            judge=self.judge.label,
            judge_id=self.judge_id,
            verdict=majority(votes),
            generation_id=replies[0].id,
            votes=votes,
            correct=majority(correct),
        )
        return Output(
            rows={"generations": memo.made, "judgments": [judgment]},
            heads=[HeadUpdate(entity="judgment", key=unit.key, producer=key)],
            label=pair.recipe,
        )

    def close(self) -> None:
        self._replies.close()


def _pair_images(
    ctx: StageContext, pair: QaPairRow, *, max_images: int | None = None
) -> tuple[ImageAttachment, ...]:
    targets: list[tuple[str, str]] = [(pair.doc_sha256, pair.context_id)]
    if pair.partner_doc_sha256 is not None and pair.partner_context_id is not None:
        targets.append((pair.partner_doc_sha256, pair.partner_context_id))
    seen: set[str] = set()
    attachments: list[ImageAttachment] = []
    for doc_sha256, context_id in targets:
        if max_images is not None and len(attachments) >= max_images:
            break
        try:
            context = ctx.tables.row("contexts", ContextRow, doc_sha256, context_id)
        except (LookupError, ValueError):
            continue
        remaining = None if max_images is None else max_images - len(attachments)
        for image in context_images(ctx, context, max_images=remaining):
            if image.sha256 not in seen:
                seen.add(image.sha256)
                attachments.append(image)
                if max_images is not None and len(attachments) >= max_images:
                    return tuple(attachments)
    return tuple(attachments)


_DEFAULT_PER_LANGUAGE = JudgeConfig().per_language_labels


def unlabelled(
    connection: duckdb.DuckDBPyConnection, *, min_per_language: int = _DEFAULT_PER_LANGUAGE
) -> list[QaPairRow]:
    pairs = table_to_rows(connection.execute(_UNLABELLED).to_arrow_table(), QaPairRow)
    return stratified(pairs, labelled_languages(connection), min_per_language=min_per_language)


def labelled_languages(connection: duckdb.DuckDBPyConnection) -> dict[str, int]:
    return {
        str(language): int(count) for language, count in connection.execute(_LABELLED_LANGUAGES).fetchall()
    }


def stratified(
    pairs: Sequence[QaPairRow], labelled: Mapping[str, int], *, min_per_language: int = 0
) -> list[QaPairRow]:
    queues: dict[str, deque[QaPairRow]] = defaultdict(deque)
    for pair in pairs:
        queues[pair.language].append(pair)
    turns = [
        (
            0 if labelled.get(language, 0) + len(queue) >= min_per_language else 1,
            labelled.get(language, 0),
            language,
        )
        for language, queue in queues.items()
    ]
    heapq.heapify(turns)
    ordered: list[QaPairRow] = []
    while turns:
        tier, count, language = heapq.heappop(turns)
        queue = queues[language]
        ordered.append(queue.popleft())
        if queue:
            heapq.heappush(turns, (tier, count + 1, language))
    return ordered


@dataclass(frozen=True, slots=True)
class JudgeReport:
    judge: str
    judge_id: str
    pairs: int
    judged: int
    passed: int
    split: int
    labels: int
    unsure: int
    correct_labels: int
    labelled_languages: Mapping[str, int]
    agreements: tuple[Agreement, ...]
    languages: tuple[Agreement, ...]
    families: Mapping[str, Mapping[str, Agreement]]
    gate: Gate
    same_model: bool
    same_family: str | None
    multimodal_judged: int = 0
    multimodal_passed: int = 0

    @property
    def agreement(self) -> Agreement | None:
        return next((found for found in self.agreements if found.judge_id == self.judge_id), None)

    def by_language(self, judge_id: str) -> tuple[Agreement, ...]:
        return tuple(found for found in self.languages if found.judge_id == judge_id)

    def trusted_languages(self, found: Agreement) -> tuple[str, ...]:
        return self.gate.languages(found, self.by_language(found.judge_id))

    @property
    def trusted(self) -> tuple[str, ...]:
        agreement = self.agreement
        return () if agreement is None else self.trusted_languages(agreement)


def judge_report(
    connection: duckdb.DuckDBPyConnection, stage: JudgeStage, generator: GeneratorConfig
) -> JudgeReport:
    pairs, judged, passed, mm_judged, mm_passed = connection.execute(
        _PROGRESS, {"judge": stage.judge_id, "mm_prompt": MULTIMODAL_PROMPT_ID}
    ).fetchone() or (0, 0, 0, 0, 0)
    (split,) = connection.execute(_SPLIT, {"judge": stage.judge_id}).fetchone() or (0,)
    labels, unsure, correct_labels = connection.execute(_LABELS).fetchone() or (0, 0, 0)
    judge = stage.judge
    family = judge.model_family
    return JudgeReport(
        judge=f"{judge.label} at {judge.base_url}",
        judge_id=stage.judge_id,
        pairs=int(pairs),
        judged=int(judged),
        passed=int(passed),
        split=int(split),
        labels=int(labels),
        unsure=int(unsure),
        correct_labels=int(correct_labels),
        labelled_languages=labelled_languages(connection),
        agreements=judge_agreements(connection),
        languages=judge_agreements_by_language(connection),
        families=judge_agreements_by_family(connection, lambda model: model_family(model) or model),
        gate=judge.gate,
        same_model=judge.model == generator.model,
        same_family=family if family is not None and family == generator.model_family else None,
        multimodal_judged=int(mm_judged),
        multimodal_passed=int(mm_passed),
    )
