import hashlib
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import ClassVar

import duckdb

from chaos_to_model.adapters.figure_images import neutral_grey_image
from chaos_to_model.adapters.generator import ChatRequest, ImageAttachment
from chaos_to_model.config import (
    CompletionIdentity,
    GeneratorConfig,
    GeneratorRole,
    VetCheck,
    VetConfig,
)
from chaos_to_model.core.digest import Digest, digest_of
from chaos_to_model.core.errors import IntegrityError
from chaos_to_model.core.model import Frozen
from chaos_to_model.core.synthesis import RecipeKind
from chaos_to_model.export import verifier
from chaos_to_model.export.scoring import contains
from chaos_to_model.export.sets import (
    closed_prompt,
    rl_instruction,
    rl_system,
    task_prompt,
    without_sentences,
)
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from chaos_to_model.stages.common import serving, step
from chaos_to_model.store.rows import Check, ContextRow, QaPairRow, VettingRow, make_object
from chaos_to_model.synthesis.memo import Memo, Replies, ReplyStore
from chaos_to_model.synthesis.recipes import chat_request
from chaos_to_model.synthesis.synthesize import context_images, served

PROMPT_IDS: dict[VetCheck, str] = {
    "answerable_without": digest_of(
        {"check": "answerable_without", "prompt": closed_prompt("{title}", "{q}")}
    ),
    "necessary": digest_of({"check": "necessary", "prompt": task_prompt("{passage}", "{q}")}),
    "visual_necessary": digest_of(
        {
            "check": "visual_necessary",
            "prompt": task_prompt("{passage}", "{q}", multimodal=True),
            "image": "neutral_grey",
        }
    ),
    "prose_necessary": digest_of(
        {
            "check": "prose_necessary",
            "prompt": task_prompt("(figure only)", "{q}", multimodal=True),
            "image": "figure",
        }
    ),
    "difficulty_band": digest_of({"check": "difficulty_band", "prompt": task_prompt("{passage}", "{q}")}),
}

_DETAIL = 300
_DIFFICULTY_ROLLOUTS = 4
_DIFFICULTY_TEMPERATURE = 0.7
_PURE_NUMBER = re.compile(
    r"^\s*[-+]?(?:\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?%?\s*$"
)
_PURE_BBOX = re.compile(
    r"^\s*[\[\(]\s*[-+]?(?:\d+(?:\.\d+)?|\.\d+)\s*,\s*[-+]?(?:\d+(?:\.\d+)?|\.\d+)\s*,"
    r"\s*[-+]?(?:\d+(?:\.\d+)?|\.\d+)\s*,\s*[-+]?(?:\d+(?:\.\d+)?|\.\d+)\s*[\]\)]\s*$"
)
_VET_CHECKS: dict[str, VetCheck] = {
    "answerable_without": "answerable_without",
    "necessary": "necessary",
    "visual_necessary": "visual_necessary",
    "prose_necessary": "prose_necessary",
    "difficulty_band": "difficulty_band",
}
_VISION_ONLY_CHECKS: frozenset[VetCheck] = frozenset({"visual_necessary", "prose_necessary"})
_TEXT_CAPABLE_CHECKS: frozenset[VetCheck] = frozenset({"answerable_without", "necessary", "difficulty_band"})
_VISION_CAPABLE_CHECKS: frozenset[VetCheck] = frozenset(
    {"visual_necessary", "prose_necessary", "difficulty_band"}
)
_MULTIMODAL_QA_RECIPES: frozenset[str] = frozenset(
    {
        RecipeKind.INTERLEAVED_QA.value,
        RecipeKind.CROSS_MODAL_BRIDGE.value,
        RecipeKind.VISUAL_SOLVE.value,
        RecipeKind.VISUAL_GROUND.value,
        RecipeKind.CONTRASTIVE_ABSTAIN.value,
    }
)
_PROSE_AND_VISUAL_RECIPES: frozenset[str] = frozenset({RecipeKind.CROSS_MODAL_BRIDGE.value})

_PENDING = """
select
    p.id,
    p.doc_sha256,
    m.title,
    p.partner_context_id is not null,
    coalesce(len(c.asset_ids), 0) > 0,
    coalesce(len(pc.asset_ids), 0) > 0,
    coalesce(len(p.evidence), 0) > 0,
    p.facets,
    p.recipe
from current_qa_pairs p
left join document_metadata m using (doc_sha256)
left join current_contexts c on c.id = p.context_id and c.doc_sha256 = p.doc_sha256
left join current_contexts pc on pc.id = p.partner_context_id and pc.doc_sha256 = p.partner_doc_sha256
where p.accepted and p.short_answer is not null and p.recipe not like 'questions.%'
order by p.id
"""
_PAIRS = """
select
    count(*) filter (where accepted),
    count(*) filter (where accepted and short_answer is null)
from current_qa_pairs where recipe not like 'questions.%'
"""
_VERDICTS = """
select v."check".name, count(*), count(*) filter (where v."check".passed)
from current_vettings v join current_qa_pairs p on p.id = v.candidate_id and p.accepted
group by 1 order by 1
"""


class VetPlan(Frozen):
    generator: CompletionIdentity
    max_tokens: int


def closed_request(question: str, title: str, max_tokens: int) -> ChatRequest:
    return chat_request(*closed_prompt(title, question), max_tokens)


def remainder_request(
    pair: QaPairRow,
    passage: str,
    max_tokens: int,
    *,
    verifier_type: str | None = None,
) -> ChatRequest | None:
    left = without_sentences(passage, [(quoted.start, quoted.end) for quoted in pair.evidence])
    return (
        chat_request(*task_prompt(left, pair.question, verifier_type=verifier_type), max_tokens)
        if left
        else None
    )


def visual_necessary_request(
    pair: QaPairRow,
    passage: str,
    max_tokens: int,
    *,
    grey_image: ImageAttachment | None = None,
    verifier_type: str | None = None,
) -> ChatRequest:
    if grey_image is None:
        raw = neutral_grey_image()
        grey_image = ImageAttachment(sha256=hashlib.sha256(raw).hexdigest(), data=raw, mime_type="image/png")
    return chat_request(
        *task_prompt(passage, pair.question, verifier_type=verifier_type, multimodal=True),
        max_tokens,
        images=(grey_image,),
    )


def prose_necessary_request(
    pair: QaPairRow,
    images: Sequence[ImageAttachment],
    max_tokens: int,
    *,
    verifier_type: str | None = None,
) -> ChatRequest | None:
    if not images:
        return None
    return chat_request(
        *task_prompt("(figure only)", pair.question, verifier_type=verifier_type, multimodal=True),
        max_tokens,
        images=images,
    )


def difficulty_band_requests(  # noqa: PLR0913
    pair: QaPairRow,
    passage: str,
    max_tokens: int,
    *,
    images: Sequence[ImageAttachment] = (),
    partner_passage: str | None = None,
    verifier_type: str | None = None,
    rollouts: int = _DIFFICULTY_ROLLOUTS,
    temperature: float = _DIFFICULTY_TEMPERATURE,
) -> tuple[ChatRequest, ...]:
    has_images = bool(images)
    if partner_passage is None:
        system, user = task_prompt(passage, pair.question, verifier_type=verifier_type, multimodal=has_images)
    else:
        system = rl_system(verifier_type, multimodal=has_images)
        user = (
            f"Passage 1:\n\n{passage}\n\nPassage 2:\n\n{partner_passage}\n\n"
            f"Question: {pair.question}\n\n{rl_instruction(verifier_type, multimodal=has_images)}"
        )
    return tuple(
        chat_request(system, user, max_tokens, temperature=temperature, images=images, seed=seed)
        for seed in range(rollouts)
    )


def without_answer(
    check: VetCheck,
    reply: str,
    short_answer: str,
    *,
    verifier_type: str | None = None,
) -> Check:
    gave = contains(reply, short_answer) > 0
    if not gave:
        if verifier_type is not None:
            gave = verifier.score_by(reply, short_answer, verifier_type) >= 1.0
        elif _PURE_BBOX.match(short_answer):
            gave = verifier.score_bbox_iou(reply, short_answer) >= 1.0
        elif _PURE_NUMBER.match(short_answer):
            gave = verifier.score_numeric(reply, short_answer) >= 1.0
    return Check(name=check, passed=not gave, detail=reply.strip()[:_DETAIL] or None)


def difficulty_band_check(
    replies: Sequence[str],
    short_answer: str,
    *,
    verifier_type: str = "exact",
    min_rate: float = 0.1,
    max_rate: float = 0.9,
) -> Check:
    if not replies:
        return Check(name="difficulty_band", passed=False, detail="0 rollouts")
    solved = sum(verifier.score_by(reply, short_answer, verifier_type) >= 0.5 for reply in replies)  # noqa: PLR2004
    rate = solved / len(replies)
    passed = min_rate <= rate <= max_rate
    return Check(name="difficulty_band", passed=passed, detail=f"{solved}/{len(replies)} ({rate:.2f})")


def _pair_context_images(
    ctx: StageContext,
    context: ContextRow,
    partner: ContextRow | None,
    *,
    max_images: int | None = None,
) -> tuple[ImageAttachment, ...]:
    seen: set[str] = set()
    found: list[ImageAttachment] = []
    for source in (context, *(context_pair for context_pair in (partner,) if context_pair is not None)):
        remaining = None if max_images is None else max_images - len(found)
        if remaining is not None and remaining <= 0:
            break
        for image in context_images(ctx, source):
            if image.sha256 not in seen:
                seen.add(image.sha256)
                found.append(image)
                if max_images is not None and len(found) >= max_images:
                    return tuple(found)
    return tuple(found)


class VetStage:
    name: ClassVar[str] = "vet"
    version: ClassVar[int] = 1
    fingerprint_keys: ClassVar[tuple[str, ...]] = ()
    owns: ClassVar[tuple[str, ...]] = ("vetting",)

    def __init__(
        self,
        generator: GeneratorConfig,
        vet: VetConfig,
        *,
        roles: Mapping[GeneratorRole, GeneratorConfig] | None = None,
    ) -> None:
        self.generator = generator
        self.roles = dict(roles or {})
        self.vet = vet
        self.config = VetPlan(generator=generator.identity, max_tokens=vet.max_tokens)
        models = [generator, *self.roles.values()]
        self.executor = ExecutorSpec(
            kind="threads",
            workers=max(model.concurrency for model in models),
            session=partial(serving, self.used()),
        )
        self._replies: dict[str, ReplyStore] = {served(model): Replies(model) for model in models}

    def use_replies(self, replies: Mapping[str, ReplyStore]) -> None:
        self._replies = dict(replies)

    def model_for_check(self, check: VetCheck, *, has_images: bool) -> GeneratorConfig:
        if check in _VISION_ONLY_CHECKS or (check == "difficulty_band" and has_images):
            return self.roles.get("deep", self.generator)
        return self.generator

    def used(self) -> dict[str, GeneratorConfig]:
        needs_text = any(check in _TEXT_CAPABLE_CHECKS for check in self.vet.checks)
        needs_vision = any(check in _VISION_CAPABLE_CHECKS for check in self.vet.checks)
        tables: dict[str, GeneratorConfig] = {}
        if needs_text or "deep" not in self.roles:
            bulk_key = "generators.bulk" if "bulk" in self.roles else "generator"
            tables[bulk_key] = self.generator
        if needs_vision and "deep" in self.roles:
            tables["generators.deep"] = self.roles["deep"]
        return tables

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        for (
            pair_id,
            doc,
            title,
            bridge,
            has_assets,
            has_partner_assets,
            has_evidence,
            facets,
            recipe,
        ) in ctx.sql().execute(_PENDING).fetchall():
            verifier_type = next(
                (str(facet["value"]) for facet in (facets or ()) if facet["name"] == "verifier_type"),
                None,
            )
            multimodal_facet = next(
                (str(facet["value"]) for facet in (facets or ()) if facet["name"] == "multimodal"),
                None,
            )
            recipe_name = str(recipe)
            is_multimodal = _multimodal_kind(recipe_name, multimodal_facet) is not None
            for check in self.vet.checks:
                if skip_check(
                    check,
                    title=title,
                    bridge=bool(bridge),
                    has_assets=bool(has_assets),
                    verifier_type=verifier_type,
                    has_evidence=bool(has_evidence),
                    recipe=recipe_name,
                    multimodal_kind=multimodal_facet,
                ):
                    continue
                has_images = is_multimodal and (
                    bool(has_assets) or (check == "difficulty_band" and bool(has_partner_assets))
                )
                model = self.model_for_check(check, has_images=has_images)
                inputs = {
                    "check": check,
                    "pair_id": pair_id,
                    "doc_sha256": doc,
                    "prompt_id": vet_prompt_id(check, verifier_type, multimodal=has_images),
                }
                if check == "answerable_without":
                    inputs["title"] = title
                if model != self.generator:
                    inputs["generator"] = digest_of(model.identity)
                yield Unit(key=f"{check}:{pair_id}", inputs=inputs)

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        check = _VET_CHECKS[str(unit.inputs["check"])]
        pair_id, doc = str(unit.inputs["pair_id"]), str(unit.inputs["doc_sha256"])
        pair = ctx.tables.row("qa_pairs", QaPairRow, doc, pair_id)
        if pair.short_answer is None:
            raise IntegrityError(f"qa pair {pair.id!r} scheduled for {check} has no short_answer")
        short_answer = pair.short_answer
        verifier_type = next((facet.value for facet in pair.facets if facet.name == "verifier_type"), None)
        if check == "difficulty_band":
            context = ctx.tables.row("contexts", ContextRow, pair.doc_sha256, pair.context_id)
            partner = (
                ctx.tables.row("contexts", ContextRow, pair.partner_doc_sha256, pair.partner_context_id)
                if pair.partner_doc_sha256 is not None and pair.partner_context_id is not None
                else None
            )
            expects_images = _pair_is_multimodal(pair) and (
                bool(context.asset_ids) or (partner is not None and bool(partner.asset_ids))
            )
            prompt_id = vet_prompt_id(check, verifier_type, multimodal=expects_images)
            model = self.model_for_check(check, has_images=expects_images)
            lineage = pair.lineage.extend(step(ctx, self, tool="chaos-to-model", model=model.label))
            memo = self._replies[served(model)].memo(ctx.tables, lineage)
            verdict, generation_id = self._difficulty_band(
                pair,
                context,
                partner,
                ctx,
                memo,
                short_answer=short_answer,
                verifier_type=verifier_type,
                prompt_id=prompt_id,
                max_images=model.max_images,
                expects_images=expects_images,
            )
        else:
            is_vision = check in _VISION_ONLY_CHECKS
            prompt_id = vet_prompt_id(check, verifier_type, multimodal=is_vision)
            model = self.model_for_check(check, has_images=is_vision)
            lineage = pair.lineage.extend(step(ctx, self, tool="chaos-to-model", model=model.label))
            memo = self._replies[served(model)].memo(ctx.tables, lineage)
            request = _vet_request(
                check,
                pair,
                unit,
                ctx,
                self.vet.max_tokens,
                verifier_type=verifier_type,
                max_images=model.max_images,
            )
            if request is None:
                if check == "prose_necessary":
                    verdict = Check(name=check, passed=False, detail="context images unavailable in CAS")
                else:
                    verdict = Check(
                        name=check, passed=True, detail="the evidence's sentences are the whole passage"
                    )
                generation_id = None
            else:
                reply = memo.reply(request, prompt_id)
                verdict = without_answer(check, reply.content, pair.short_answer, verifier_type=verifier_type)
                generation_id = reply.id
        vetting = make_object(
            VettingRow,
            producer=key,
            lineage=lineage,
            candidate_id=pair.id,
            doc_sha256=pair.doc_sha256,
            check=verdict,
            model=model.label,
            prompt_id=prompt_id,
            generation_id=generation_id,
        )
        return Output(
            rows={"generations": memo.made, "vettings": [vetting]},
            heads=[HeadUpdate(entity="vetting", key=unit.key, producer=key)],
            label=check,
        )

    def _difficulty_band(  # noqa: PLR0913
        self,
        pair: QaPairRow,
        context: ContextRow,
        partner: ContextRow | None,
        ctx: StageContext,
        memo: Memo,
        *,
        short_answer: str,
        verifier_type: str | None,
        prompt_id: str,
        max_images: int | None,
        expects_images: bool,
    ) -> tuple[Check, str | None]:
        images = _pair_context_images(ctx, context, partner, max_images=max_images) if expects_images else ()
        if expects_images and not images:
            return (
                Check(name="difficulty_band", passed=False, detail="context images unavailable in CAS"),
                None,
            )
        requests = difficulty_band_requests(
            pair,
            context.text,
            self.vet.max_tokens,
            images=images,
            partner_passage=None if partner is None else partner.text,
            verifier_type=verifier_type,
        )
        replies = [memo.reply(req, prompt_id) for req in requests]
        verdict = difficulty_band_check(
            [reply.content for reply in replies],
            short_answer,
            verifier_type=verifier_type or "exact",
        )
        return verdict, (replies[0].id if replies else None)

    def close(self) -> None:
        for replies in self._replies.values():
            replies.close()


def vet_prompt_id(check: VetCheck, verifier_type: str | None = None, *, multimodal: bool = False) -> str:
    if check in {"answerable_without", "necessary"}:
        return PROMPT_IDS[check]
    effective_multimodal = multimodal or check in _VISION_ONLY_CHECKS
    effective_bbox = verifier_type == "bbox_iou" and effective_multimodal
    if not effective_bbox and (check in _VISION_ONLY_CHECKS or not effective_multimodal):
        return PROMPT_IDS[check]
    passage = "(figure only)" if check == "prose_necessary" else "{passage}"
    prompt = task_prompt(passage, "{q}", verifier_type=verifier_type, multimodal=effective_multimodal)
    payload: dict[str, object] = {"check": check, "prompt": prompt}
    if effective_bbox:
        payload["verifier_type"] = verifier_type
    if check == "visual_necessary":
        payload["image"] = "neutral_grey"
    elif check == "prose_necessary":
        payload["image"] = "figure"
    return digest_of(payload)


def _multimodal_kind(recipe: str | None, multimodal_facet: str | None) -> str | None:
    if multimodal_facet is not None:
        return multimodal_facet
    return recipe if recipe in _MULTIMODAL_QA_RECIPES else None


def _pair_is_multimodal(pair: QaPairRow) -> bool:
    facet = next((f.value for f in pair.facets if f.name == "multimodal"), None)
    return _multimodal_kind(pair.recipe, facet) is not None


def skip_check(  # noqa: PLR0913
    check: VetCheck,
    *,
    title: object,
    bridge: bool,
    has_assets: bool,
    verifier_type: str | None = None,
    has_evidence: bool = True,
    recipe: str | None = None,
    multimodal_kind: str | None = None,
) -> bool:
    if check == "answerable_without":
        return title is None or verifier_type == "bbox_iou"
    if check == "necessary":
        return bridge or not has_evidence
    kind = _multimodal_kind(recipe, multimodal_kind)
    if check == "visual_necessary":
        return not has_assets or kind is None
    if check == "prose_necessary":
        return not has_assets or kind not in _PROSE_AND_VISUAL_RECIPES
    return False


def _vet_request(  # noqa: PLR0913
    check: VetCheck,
    pair: QaPairRow,
    unit: Unit,
    ctx: StageContext,
    max_tokens: int,
    *,
    verifier_type: str | None = None,
    max_images: int | None = None,
) -> ChatRequest | None:
    if check == "answerable_without":
        return closed_request(pair.question, str(unit.inputs["title"]), max_tokens)
    context = ctx.tables.row("contexts", ContextRow, pair.doc_sha256, pair.context_id)
    if check == "necessary":
        return remainder_request(pair, context.text, max_tokens, verifier_type=verifier_type)
    if check == "visual_necessary":
        return visual_necessary_request(pair, context.text, max_tokens, verifier_type=verifier_type)
    if check == "prose_necessary":
        images = context_images(ctx, context)
        if max_images is not None:
            images = images[:max_images]
        return prose_necessary_request(pair, images, max_tokens, verifier_type=verifier_type)
    return None


@dataclass(frozen=True, slots=True)
class VetReport:
    pairs: int
    unanswered: int
    checks: dict[str, tuple[int, int]]

    def failed(self, check: str) -> int:
        done, passed = self.checks.get(check, (0, 0))
        return done - passed


def vet_report(connection: duckdb.DuckDBPyConnection) -> VetReport:
    pairs, unanswered = connection.execute(_PAIRS).fetchone() or (0, 0)
    found = connection.execute(_VERDICTS).fetchall()
    return VetReport(
        pairs=int(pairs),
        unanswered=int(unanswered),
        checks={str(name): (int(done), int(passed)) for name, done, passed in found},
    )
