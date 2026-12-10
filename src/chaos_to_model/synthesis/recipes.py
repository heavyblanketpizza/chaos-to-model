from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, Field, StringConstraints

from chaos_to_model.adapters.generator import ChatRequest, ImageAttachment
from chaos_to_model.config import (
    BridgeRecipe,
    ContrastiveAbstainRecipe,
    CrossModalBridgeRecipe,
    DialogueRecipe,
    EntiGraphRecipe,
    FigureToCodeRecipe,
    FocalRecipe,
    GeneratorRole,
    InterleavedQaRecipe,
    QaRecipe,
    Recipe,
    RecipeConfig,
    RephraseRecipe,
    SolveRecipe,
    SpaRecipe,
    VisualGroundRecipe,
    VisualSolveRecipe,
)
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.synthesis import QuestionKind, RecipeKind, refuses
from chaos_to_model.export.scoring import contains
from chaos_to_model.export.sets import task_prompt
from chaos_to_model.scripts import script_histogram, scripts_covered
from chaos_to_model.stages.language import UNDETERMINED
from chaos_to_model.store.rows import Check, ContextRow, Evidence, Facet
from chaos_to_model.synthesis import checks
from chaos_to_model.synthesis.checks import Verifier
from chaos_to_model.synthesis.contexts import Partners, whole_word
from chaos_to_model.synthesis.prompts import (
    BRIDGE,
    BRIDGE_QUESTIONS,
    BRIDGE_QUESTIONS_SCHEMA,
    BRIDGE_SCHEMA,
    CONTRASTIVE_SCHEMA,
    FIGURE_TO_CODE_SCHEMA,
    FOCAL,
    FOCAL_SCHEMA,
    MULTIMODAL_SYSTEM,
    PROCEDURE,
    PROCEDURE_SCHEMA,
    QA_RATIONALE_SCHEMA,
    QA_SCHEMA,
    RELATION,
    SOLVE,
    SOLVE_SCHEMA,
    SYSTEM,
    VISUAL_GROUND_SCHEMA,
    VISUAL_QA_SCHEMA,
    VISUAL_SOLVE_SCHEMA,
    bridge_message,
    bridge_questions_task,
    bridge_task,
    contrastive_abstain_task,
    cross_modal_bridge_task,
    dialogue_task,
    entities_task,
    figure_to_code_task,
    focal_task,
    interleaved_qa_task,
    listing_schema,
    multimodal_prompt_id,
    prompt_id,
    qa_task,
    questions_task,
    relation_task,
    rephrase_task,
    spa_task,
    user_message,
    visual_ground_task,
    visual_solve_task,
)
from chaos_to_model.synthesis.spans import CheckSpans
from chaos_to_model.text import MatchKey, locate, match_key, occurrences

_SEED_BITS = 31
_MIN_RELATION = 100
_MIN_QUESTION = 5
_FRACTION = 2**256


@dataclass(frozen=True, slots=True)
class Ask:
    request: ChatRequest
    prompt_id: str
    role: GeneratorRole | None = None


@dataclass(frozen=True, slots=True)
class Reply:
    generation_id: str
    content: str
    finish_reason: str | None


type Generate = Callable[[Ask], Reply]


@dataclass(frozen=True, slots=True)
class TextCandidate:
    kind: RecipeKind
    sample: int
    facets: tuple[Facet, ...]
    text: str
    language: str
    language_score: float
    prompt_id: str
    seed: int
    generation_ids: tuple[str, ...]
    finish_reason: str | None
    checks: tuple[Check, ...]

    @property
    def accepted(self) -> bool:
        return all(check.passed for check in self.checks)


@dataclass(frozen=True, slots=True)
class QaCandidate:
    sample: int
    facets: tuple[Facet, ...]
    question: str
    answer: str
    short_answer: str | None
    evidence: tuple[Evidence, ...]
    language: str
    prompt_id: str
    seed: int
    generation_id: str
    finish_reason: str | None
    checks: tuple[Check, ...]
    rationale: str | None = None

    @property
    def accepted(self) -> bool:
        return all(check.passed for check in self.checks)


@dataclass(frozen=True, slots=True)
class BridgeCandidate:
    pair: QaCandidate
    partner: ContextRow | None
    partner_evidence: tuple[Evidence, ...]

    @property
    def accepted(self) -> bool:
        return self.pair.accepted

    @property
    def checks(self) -> tuple[Check, ...]:
        return self.pair.checks


type Candidate = TextCandidate | QaCandidate | BridgeCandidate

type _Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _QaReply(BaseModel):
    question: _Text
    answer: _Text
    short_answer: str | None = None
    evidence: Annotated[tuple[str, ...], Field(min_length=1)]
    rationale: str | None = None


class _EntitiesReply(BaseModel):
    entities: tuple[str, ...]


class _QuestionsReply(BaseModel):
    questions: tuple[str, ...]


class _ProcedureReply(BaseModel):
    has_procedure: bool


class _SolveReply(BaseModel):
    problem: _Text
    solution: _Text
    final_answer: _Text
    evidence: Annotated[tuple[str, ...], Field(min_length=1)]


class _BridgeQuestions(BaseModel):
    first: _Text
    second: _Text


class _Quote(BaseModel):
    passage: int
    quote: str


class _BridgeReply(BaseModel):
    question: _Text
    answer: _Text
    short_answer: str | None = None
    evidence: Annotated[tuple[_Quote, ...], Field(min_length=1)]
    rationale: str | None = None


class _FocalReply(BaseModel):
    rewrite: _Text
    answer: _Text


class _VisualCite(BaseModel):
    image_index: int
    bbox: tuple[float, ...] | None = None
    label: str | None = None


class _VisualQaReply(BaseModel):
    question: _Text
    answer: _Text
    short_answer: str | None = None
    evidence: tuple[str, ...] = ()
    visual_evidence: Annotated[tuple[_VisualCite, ...], Field(min_length=1)]


class _VisualSolveReply(BaseModel):
    problem: _Text
    solution: _Text
    final_answer: _Text
    visual_evidence: Annotated[tuple[_VisualCite, ...], Field(min_length=1)]


class _FigureToCodeReply(BaseModel):
    format: _Text
    code: _Text
    summary: _Text


class _VisualGroundReply(BaseModel):
    question: _Text
    answer: _Text
    image_index: int
    bbox: tuple[float, ...]
    label: _Text


class _ContrastiveReply(BaseModel):
    question: _Text
    answer: _Text
    short_answer: str | None = None
    unanswerable_question: _Text
    abstention_reply: _Text
    visual_evidence: Annotated[tuple[_VisualCite, ...], Field(min_length=1)]


def seed_for(name: str, recipe: RecipeConfig, text_sha256: str, sample: int, step: str) -> int:
    drawn = digest_of(
        {"recipe": name, "seed": recipe.seed, "text": text_sha256, "sample": sample, "step": step}
    )
    return int(drawn, 16) >> (256 - _SEED_BITS)


def permutation[T](name: str, recipe: RecipeConfig, text_sha256: str, items: Sequence[T]) -> list[T]:
    def rank(item: T) -> str:
        return digest_of({"recipe": name, "seed": recipe.seed, "text": text_sha256, "item": str(item)})

    return sorted(items, key=rank)


def selects(name: str, recipe: RecipeConfig, text_sha256: str) -> bool:
    drawn = int(digest_of({"recipe": name, "seed": recipe.seed, "text": text_sha256}), 16)
    return drawn < recipe.share * _FRACTION


def produce(  # noqa: C901, PLR0911, PLR0912, PLR0913
    name: str,
    recipe: Recipe,
    context: ContextRow,
    generate: Generate,
    verifier: Verifier,
    *,
    spans: CheckSpans | None = None,
    partners: Partners | None = None,
    images: Sequence[ImageAttachment] = (),
) -> list[Candidate]:
    unit = _Unit(name, context, match_key(context.text), generate, verifier, spans, tuple(images))
    match recipe:
        case RephraseRecipe():
            return list(_framed(unit, recipe, "style", recipe.styles, rephrase_task))
        case EntiGraphRecipe():
            return list(_entigraph(unit, recipe))
        case QaRecipe():
            return list(_qa(unit, recipe))
        case SpaRecipe():
            return list(_framed(unit, recipe, "template", recipe.templates, spa_task))
        case FocalRecipe():
            return list(_focal(unit, recipe))
        case DialogueRecipe():
            return list(_framed(unit, recipe, "roles", recipe.roles, dialogue_task))
        case SolveRecipe():
            return list(_solve(unit, recipe))
        case BridgeRecipe():
            return list(_bridge(unit, recipe, partners or Partners([])))
        case InterleavedQaRecipe():
            return list(_interleaved_qa(unit, recipe, require_prose=False))
        case CrossModalBridgeRecipe():
            return list(_interleaved_qa(unit, recipe, require_prose=True))
        case VisualSolveRecipe():
            return list(_visual_solve(unit, recipe))
        case FigureToCodeRecipe():
            return list(_figure_to_code(unit, recipe))
        case VisualGroundRecipe():
            return list(_visual_ground(unit, recipe))
        case ContrastiveAbstainRecipe():
            return list(_contrastive_abstain(unit, recipe))


@dataclass(frozen=True, slots=True)
class _Unit:
    name: str
    context: ContextRow
    key: MatchKey
    generate: Generate
    verifier: Verifier
    spans: CheckSpans | None = None
    images: tuple[ImageAttachment, ...] = ()

    @property
    def asset_ids(self) -> tuple[str, ...]:
        return tuple(image.sha256 for image in self.images)

    def seed(self, recipe: RecipeConfig, sample: int, step: str) -> int:
        return seed_for(self.name, recipe, self.context.text_sha256, sample, step)

    def ask(  # noqa: PLR0913
        self,
        recipe: RecipeConfig,
        task: str,
        prompt: str,
        seed: int,
        schema: Mapping[str, Any] | None = None,
        *,
        role: GeneratorRole | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        message: str | None = None,
        system: str = SYSTEM,
        attach_images: bool = False,
    ) -> Reply:
        request = ChatRequest(
            messages=(("system", system), ("user", message or user_message(self.context.text, task))),
            schema=schema,
            temperature=recipe.temperature if temperature is None else temperature,
            max_tokens=recipe.max_tokens if max_tokens is None else max_tokens,
            seed=seed,
            images=self.images if attach_images else (),
        )
        return self.generate(Ask(request=request, prompt_id=prompt, role=role))

    def text(  # noqa: PLR0913
        self,
        kind: RecipeKind,
        reply: Reply,
        *,
        sample: int,
        facet: Facet,
        prompt: str,
        seed: int,
        generations: tuple[str, ...],
        minimum: int,
        max_copy: float,
        extra: Sequence[Check] = (),
        seen: set[str],
    ) -> TextCandidate:
        passage, text = self.context.text, reply.content.strip()
        language, detected, score = checks.language(text, self.context.language, self.verifier.language)
        return TextCandidate(
            kind=kind,
            sample=sample,
            facets=(facet,),
            text=text,
            language=detected,
            language_score=score,
            prompt_id=prompt,
            seed=seed,
            generation_ids=generations,
            finish_reason=reply.finish_reason,
            checks=(
                checks.finished(reply.finish_reason),
                checks.length(text, minimum),
                language,
                checks.preamble(text),
                checks.invented_numbers(text, passage),
                checks.copy(text, passage, max_copy),
                checks.personal_data(text, self.key, self.verifier.regions),
                *extra,
                checks.unique(text, seen),
            ),
        )


def _framed[F: StrEnum](
    unit: _Unit,
    recipe: RephraseRecipe | SpaRecipe | DialogueRecipe,
    facet: str,
    frames: Sequence[F],
    task_of: Callable[[F], str],
) -> list[TextCandidate]:
    kind = RecipeKind(recipe.kind)
    drawn = permutation(unit.name, recipe, unit.context.text_sha256, frames)
    rounds = recipe.rounds if isinstance(recipe, SpaRecipe) else 1
    seen: set[str] = set()
    made: list[TextCandidate] = []
    for sample in range(recipe.samples * rounds):
        frame = drawn[sample % recipe.samples % len(drawn)]
        task, seed = task_of(frame), unit.seed(recipe, sample, kind.value)
        prompt = prompt_id(kind, task)
        reply = unit.ask(recipe, task, prompt, seed)
        extra = (
            (checks.turns(reply.content, recipe.min_turns), checks.two_speakers(reply.content))
            if isinstance(recipe, DialogueRecipe)
            else ()
        )
        made.append(
            unit.text(
                kind,
                reply,
                sample=sample,
                facet=Facet(name=facet, value=frame.value),
                prompt=prompt,
                seed=seed,
                generations=(reply.generation_id,),
                minimum=len(unit.context.text) // 4,
                max_copy=recipe.max_copy,
                extra=extra,
                seen=seen,
            )
        )
    return made


def _rejected(  # noqa: PLR0913
    unit: _Unit, kind: RecipeKind, reply: Reply, failed: Check, *, prompt: str, seed: int
) -> TextCandidate:
    return TextCandidate(
        kind=kind,
        sample=0,
        facets=(),
        text="",
        language=unit.context.language,
        language_score=0.0,
        prompt_id=prompt,
        seed=seed,
        generation_ids=(reply.generation_id,),
        finish_reason=reply.finish_reason,
        checks=(checks.finished(reply.finish_reason), failed),
    )


def _entigraph(unit: _Unit, recipe: EntiGraphRecipe) -> list[TextCandidate]:
    listing_task, listing_seed = entities_task(recipe.max_entities), unit.seed(recipe, 0, "entities")
    listing_prompt = prompt_id(RecipeKind.ENTIGRAPH, listing_task)
    listing = unit.ask(
        recipe, listing_task, listing_prompt, listing_seed, listing_schema("entities", recipe.max_entities)
    )

    def nothing(failed: Check) -> list[TextCandidate]:
        return [
            _rejected(unit, RecipeKind.ENTIGRAPH, listing, failed, prompt=listing_prompt, seed=listing_seed)
        ]

    try:
        named = parse_reply(listing.content, _EntitiesReply).entities
    except ValueError as error:
        return nothing(checks.parsed(str(error)))
    found = _found(unit.context.text, unit.key, named)
    if len(found) < 2:  # noqa: PLR2004
        detail = f"{len(found)} of {len(named)} entities found in the passage"
        return nothing(Check(name="entities", passed=False, detail=detail))
    pairs = [(a, b) for index, a in enumerate(found) for b in found[index + 1 :]]
    prompt = prompt_id(RecipeKind.ENTIGRAPH, RELATION)
    seen: set[str] = set()
    made: list[TextCandidate] = []
    for sample, pair in enumerate(
        permutation(unit.name, recipe, unit.context.text_sha256, pairs)[: recipe.samples]
    ):
        seed = unit.seed(recipe, sample, "relation")
        reply = unit.ask(recipe, relation_task(*pair), prompt, seed)
        made.append(
            unit.text(
                RecipeKind.ENTIGRAPH,
                reply,
                sample=sample,
                facet=Facet(name="entities", value=f"{pair[0]} | {pair[1]}"),
                prompt=prompt,
                seed=seed,
                generations=(listing.generation_id, reply.generation_id),
                minimum=_MIN_RELATION,
                max_copy=recipe.max_copy,
                extra=(checks.entities(reply.content, pair),),
                seen=seen,
            )
        )
    return made


def _focal(unit: _Unit, recipe: FocalRecipe) -> list[TextCandidate]:
    listing_task, listing_seed = questions_task(recipe.n_questions), unit.seed(recipe, 0, "questions")
    listing_prompt = prompt_id(RecipeKind.FOCAL, listing_task)
    listing = unit.ask(
        recipe, listing_task, listing_prompt, listing_seed, listing_schema("questions", recipe.n_questions)
    )
    try:
        asked = parse_reply(listing.content, _QuestionsReply).questions
    except ValueError as error:
        failed = checks.parsed(str(error))
        return [_rejected(unit, RecipeKind.FOCAL, listing, failed, prompt=listing_prompt, seed=listing_seed)]
    questions = _distinct(asked)[: recipe.samples]
    if not questions:
        failed = Check(name="questions", passed=False, detail=f"{len(asked)} listed, none usable")
        return [_rejected(unit, RecipeKind.FOCAL, listing, failed, prompt=listing_prompt, seed=listing_seed)]
    prompt = prompt_id(RecipeKind.FOCAL, FOCAL)
    seen: set[str] = set()
    made: list[TextCandidate] = []
    for sample, question in enumerate(questions):
        seed = unit.seed(recipe, sample, "focal")
        reply = unit.ask(recipe, focal_task(question), prompt, seed, FOCAL_SCHEMA)
        facet = Facet(name="question", value=question)
        generations = (listing.generation_id, reply.generation_id)
        try:
            parsed = parse_reply(reply.content, _FocalReply)
        except ValueError as error:
            failed = checks.parsed(str(error))
            rejected = _rejected(unit, RecipeKind.FOCAL, reply, failed, prompt=prompt, seed=seed)
            made.append(replace(rejected, sample=sample, facets=(facet,), generation_ids=generations))
            continue
        text = f"{parsed.rewrite}\n\n{_one_line(question)}\n{_one_line(parsed.answer)}"
        made.append(
            unit.text(
                RecipeKind.FOCAL,
                Reply(generation_id=reply.generation_id, content=text, finish_reason=reply.finish_reason),
                sample=sample,
                facet=facet,
                prompt=prompt,
                seed=seed,
                generations=generations,
                minimum=len(unit.context.text) // 4,
                max_copy=recipe.max_copy,
                extra=(checks.qa_appended(text),),
                seen=seen,
            )
        )
    return made


def _distinct(questions: Sequence[str]) -> list[str]:
    keys: set[str] = set()
    kept: list[str] = []
    for question in (_one_line(question) for question in questions):
        key = match_key(question).key
        if len(key) >= _MIN_QUESTION and key not in keys:
            keys.add(key)
            kept.append(question)
    return kept


def _one_line(text: str) -> str:
    return " ".join(text.split())


_CLASSIFIER_TOKENS = 32
_LISTING_TOKENS = 512
_SHORTCUT_TOKENS = 64


def _bridge(unit: _Unit, recipe: BridgeRecipe, partners: Partners) -> list[BridgeCandidate]:
    seed = unit.seed(recipe, 0, "entities")
    listing_task = entities_task(recipe.max_entities)
    listing_prompt = prompt_id(RecipeKind.BRIDGE, listing_task)
    listing = unit.ask(
        recipe,
        listing_task,
        listing_prompt,
        seed,
        listing_schema("entities", recipe.max_entities),
        role="bulk",
        temperature=0.0,
        max_tokens=_LISTING_TOKENS,
    )

    def nothing(failed: Check) -> list[BridgeCandidate]:
        alone = _unanswered(unit, listing, failed, prompt=listing_prompt, seed=seed)
        return [BridgeCandidate(pair=alone, partner=None, partner_evidence=())]

    try:
        named = parse_reply(listing.content, _EntitiesReply).entities
    except ValueError as error:
        return nothing(checks.parsed(str(error)))
    found = _found(unit.context.text, unit.key, named)
    joins: list[tuple[str, ContextRow]] = []
    for entity in permutation(unit.name, recipe, unit.context.text_sha256, found):
        candidates = {
            partner.context.id: partner.context
            for partner in partners.find(unit.context, entity, cross_work=recipe.cross_work)
        }
        if candidates:
            drawn = permutation(unit.name, recipe, f"{unit.context.text_sha256}:{entity}", sorted(candidates))
            joins.append((entity, candidates[drawn[0]]))
        if len(joins) == recipe.samples:
            break
    if not joins:
        detail = f"{len(found)} entities found; no passage of the split names one"
        return nothing(Check(name="partner", passed=False, detail=detail))
    seen: set[str] = set()
    return [
        _bridged(unit, recipe, entity, partner, sample=sample, seen=seen)
        for sample, (entity, partner) in enumerate(joins)
    ]


def _bridged(  # noqa: PLR0913
    unit: _Unit, recipe: BridgeRecipe, entity: str, partner: ContextRow, *, sample: int, seen: set[str]
) -> BridgeCandidate:
    first, second = unit.context.text, partner.text
    facet = Facet(name="bridge", value=entity)
    seed = unit.seed(recipe, sample, "bridge-questions")
    prompt = prompt_id(RecipeKind.BRIDGE, BRIDGE_QUESTIONS)
    asked = bridge_questions_task(entity)
    questions = unit.ask(
        recipe, asked, prompt, seed, BRIDGE_QUESTIONS_SCHEMA, message=bridge_message(first, second, asked)
    )

    def rejected(reply: Reply, failed: Check, prompt: str, seed: int) -> BridgeCandidate:
        pair = replace(
            _unanswered(unit, reply, failed, prompt=prompt, seed=seed), sample=sample, facets=(facet,)
        )
        return BridgeCandidate(pair=pair, partner=partner, partner_evidence=())

    try:
        parsed_questions = parse_reply(questions.content, _BridgeQuestions)
    except ValueError as error:
        return rejected(questions, checks.parsed(str(error)), prompt, seed)
    seed = unit.seed(recipe, sample, "bridge")
    prompt = prompt_id(RecipeKind.BRIDGE, BRIDGE)
    asked = bridge_task(entity, parsed_questions.first, parsed_questions.second)
    reply = unit.ask(recipe, asked, prompt, seed, BRIDGE_SCHEMA, message=bridge_message(first, second, asked))
    try:
        parsed = parse_reply(reply.content, _BridgeReply)
    except ValueError as error:
        return rejected(reply, checks.parsed(str(error)), prompt, seed)
    theirs = match_key(second)
    both = match_key(f"{first}\n\n{second}")
    question, answer = parsed.question, parsed.answer
    short = (parsed.short_answer or "").strip() or None
    rationale = (parsed.rationale or "").strip() or None
    evidence_check, mine, partner_evidence = checks.bridge_evidence(
        [(quote.passage, quote.quote) for quote in parsed.evidence], unit.key, theirs
    )
    language_check, language, _ = checks.language(
        f"{question}\n{answer}", unit.context.language, unit.verifier.language
    )
    said = "\n".join(part for part in (question, answer, short) if part)
    found = (
        checks.finished(reply.finish_reason),
        checks.parsed(None),
        checks.length(question, _MIN_QUESTION),
        language_check,
        checks.invented_numbers(said, f"{first}\n\n{second}"),
        checks.personal_data(said, both, unit.verifier.regions),
        evidence_check,
        _short_in_either(short, (first, mine), (second, partner_evidence)),
        checks.hidden(question, entity),
        checks.refusal(answer),
        checks.rationale_quotes(rationale, both),
        checks.unique(question, seen),
    )
    if all(check.passed for check in found) and short is not None:
        found = (*found, _no_shortcut(unit, question, short, (first, second)))
    pair = QaCandidate(
        sample=sample,
        facets=(facet,),
        question=question,
        answer=answer,
        short_answer=short,
        evidence=mine,
        language=language,
        prompt_id=prompt,
        seed=seed,
        generation_id=reply.generation_id,
        finish_reason=reply.finish_reason,
        checks=found,
        rationale=rationale,
    )
    return BridgeCandidate(pair=pair, partner=partner, partner_evidence=partner_evidence)


def _short_in_either(short: str | None, *passages: tuple[str, Sequence[Evidence]]) -> Check:
    if short is None:
        return Check(name="short_answer", passed=False, detail="none: no_shortcut needs one")
    held = [checks.short_answer(short, text, evidence) for text, evidence in passages if evidence]
    return next(
        (check for check in held if check.passed), held[0] if held else checks.short_answer(short, "", ())
    )


def _no_shortcut(unit: _Unit, question: str, short: str, passages: Sequence[str]) -> Check:
    for number, text in enumerate(passages, 1):
        request = chat_request(*task_prompt(text, question), _SHORTCUT_TOKENS)
        reply = unit.generate(Ask(request=request, prompt_id=_SHORTCUT_PROMPT, role="bulk"))
        if contains(reply.content, short) > 0:
            return Check(
                name="no_shortcut", passed=False, detail=f"passage {number} alone: {reply.content[:80]}"
            )
    return Check(name="no_shortcut", passed=True, detail=None)


_SHORTCUT_PROMPT = digest_of({"check": "no_shortcut", "prompt": task_prompt("{passage}", "{q}")})


def _solve(unit: _Unit, recipe: SolveRecipe) -> list[QaCandidate]:
    seed = unit.seed(recipe, 0, "procedure")
    prompt = prompt_id(RecipeKind.SOLVE, PROCEDURE)
    classified = unit.ask(
        recipe,
        PROCEDURE,
        prompt,
        seed,
        PROCEDURE_SCHEMA,
        role="bulk",
        temperature=0.0,
        max_tokens=_CLASSIFIER_TOKENS,
    )
    try:
        stated = parse_reply(classified.content, _ProcedureReply).has_procedure
    except ValueError as error:
        return [_unanswered(unit, classified, checks.parsed(str(error)), prompt=prompt, seed=seed)]
    if not stated:
        failed = Check(name="has_procedure", passed=False, detail="no procedure")
        return [_unanswered(unit, classified, failed, prompt=prompt, seed=seed)]
    prompt = prompt_id(RecipeKind.SOLVE, SOLVE)
    seen: set[str] = set()
    made: list[QaCandidate] = []
    for sample in range(recipe.samples):
        seed = unit.seed(recipe, sample, "solve")
        reply = unit.ask(recipe, SOLVE, prompt, seed, SOLVE_SCHEMA)
        made.append(_solved(unit, reply, sample=sample, prompt=prompt, seed=seed, seen=seen))
    return made


def _unanswered(unit: _Unit, reply: Reply, failed: Check, *, prompt: str, seed: int) -> QaCandidate:
    return QaCandidate(
        sample=0,
        facets=(),
        question="",
        answer="",
        short_answer=None,
        evidence=(),
        language=unit.context.language,
        prompt_id=prompt,
        seed=seed,
        generation_id=reply.generation_id,
        finish_reason=reply.finish_reason,
        checks=(checks.finished(reply.finish_reason), failed),
    )


def _solved(  # noqa: PLR0913
    unit: _Unit, reply: Reply, *, sample: int, prompt: str, seed: int, seen: set[str]
) -> QaCandidate:
    context = unit.context
    facet = Facet(name="procedure", value="worked")
    try:
        parsed = parse_reply(reply.content, _SolveReply)
    except ValueError as error:
        unparsed = _unanswered(unit, reply, checks.parsed(str(error)), prompt=prompt, seed=seed)
        return replace(unparsed, sample=sample, facets=(facet,))
    problem, solution, final = parsed.problem, parsed.solution, parsed.final_answer.strip()
    evidence_check, evidence = checks.evidence(parsed.evidence, unit.key)
    language_check, language, _ = checks.language(
        f"{problem}\n{solution}", context.language, unit.verifier.language
    )
    said = f"{problem}\n{solution}\n{final}"
    found = (
        checks.finished(reply.finish_reason),
        checks.parsed(None),
        checks.length(problem, _MIN_QUESTION),
        language_check,
        checks.derived_numbers(said, context.text),
        checks.personal_data(said, unit.key, unit.verifier.regions),
        evidence_check,
        checks.final_answer(solution, final),
        checks.refusal(solution),
        checks.unique(problem, seen),
    )
    return QaCandidate(
        sample=sample,
        facets=(facet,),
        question=problem,
        answer=solution,
        short_answer=final if locate(unit.key, final) is not None else None,
        evidence=evidence,
        language=language,
        prompt_id=prompt,
        seed=seed,
        generation_id=reply.generation_id,
        finish_reason=reply.finish_reason,
        checks=found,
    )


def _found(text: str, passage: MatchKey, named: Sequence[str]) -> list[str]:
    keys: set[str] = set()
    found: list[str] = []
    for entity in (name.strip() for name in named):
        key = match_key(entity).key
        if key and key not in keys and any(whole_word(text, *span) for span in occurrences(passage, entity)):
            keys.add(key)
            found.append(entity)
    return found


def _qa(unit: _Unit, recipe: QaRecipe) -> list[QaCandidate]:
    kinds = permutation(unit.name, recipe, unit.context.text_sha256, recipe.kinds)
    seen: set[str] = set()
    made: list[QaCandidate] = []
    for sample in range(recipe.samples):
        kind = kinds[sample % len(kinds)]
        reasons = recipe.rationale and kind is not QuestionKind.FACT
        task, seed = qa_task(kind, rationale=reasons), unit.seed(recipe, sample, "qa")
        prompt = prompt_id(RecipeKind.QA, task)
        reply = unit.ask(recipe, task, prompt, seed, QA_RATIONALE_SCHEMA if reasons else QA_SCHEMA)
        facet = Facet(name="question", value=kind.value)
        made.append(
            _pair(
                unit, reply, sample=sample, facet=facet, prompt=prompt, seed=seed, seen=seen, reasons=reasons
            )
        )
    return made


def _pair(  # noqa: PLR0913
    unit: _Unit,
    reply: Reply,
    *,
    sample: int,
    facet: Facet,
    prompt: str,
    seed: int,
    seen: set[str],
    reasons: bool = False,
) -> QaCandidate:
    context = unit.context
    try:
        parsed = parse_reply(reply.content, _QaReply)
    except ValueError as error:
        unparsed = _unanswered(unit, reply, checks.parsed(str(error)), prompt=prompt, seed=seed)
        return replace(unparsed, sample=sample, facets=(facet,))
    question, answer = parsed.question, parsed.answer
    rationale = ((parsed.rationale or "").strip() or None) if reasons else None
    short = (parsed.short_answer or "").strip() or None
    evidence_check, evidence = checks.evidence(parsed.evidence, unit.key)
    language_check, language, _ = checks.language(
        f"{question}\n{answer}", context.language, unit.verifier.language
    )
    said = "\n".join(part for part in (question, answer, short) if part)
    found = (
        checks.finished(reply.finish_reason),
        checks.parsed(None),
        checks.length(question, _MIN_QUESTION),
        language_check,
        checks.invented_numbers(said, context.text),
        checks.personal_data(said, unit.key, unit.verifier.regions),
        evidence_check,
        checks.short_answer(short, context.text, evidence),
        checks.refusal(answer),
        *((checks.rationale_quotes(rationale, unit.key),) if reasons else ()),
        checks.unique(question, seen),
    )
    if unit.spans is not None and all(check.passed for check in found):
        spanned = unit.spans(question, evidence, answer, language)
        found = found if spanned is None else (*found, spanned)
    return QaCandidate(
        sample=sample,
        facets=(facet,),
        question=question,
        answer=answer,
        short_answer=short,
        evidence=evidence,
        language=language,
        prompt_id=prompt,
        seed=seed,
        generation_id=reply.generation_id,
        finish_reason=reply.finish_reason,
        checks=found,
        rationale=rationale,
    )


def _resolve_asset(image_index: int, asset_ids: tuple[str, ...]) -> str:
    return asset_ids[image_index - 1] if 1 <= image_index <= len(asset_ids) else f"image_index:{image_index}"


def _visual_items(
    cites: Sequence[_VisualCite], asset_ids: tuple[str, ...]
) -> list[tuple[str, Sequence[float] | None, str | None]]:
    return [(_resolve_asset(cite.image_index, asset_ids), cite.bbox, cite.label) for cite in cites]


def _interleaved_qa(
    unit: _Unit, recipe: InterleavedQaRecipe | CrossModalBridgeRecipe, *, require_prose: bool
) -> list[QaCandidate]:
    if not unit.images:
        return []
    kind = RecipeKind.CROSS_MODAL_BRIDGE if require_prose else RecipeKind.INTERLEAVED_QA
    lang = unit.context.language
    task = (
        cross_modal_bridge_task(unit.asset_ids, language=lang)
        if require_prose
        else interleaved_qa_task(unit.asset_ids, language=lang)
    )
    prompt = multimodal_prompt_id(kind, task)
    seen: set[str] = set()
    made: list[QaCandidate] = []
    for sample in range(recipe.samples):
        seed = unit.seed(recipe, sample, kind.value)
        reply = unit.ask(
            recipe, task, prompt, seed, VISUAL_QA_SCHEMA, system=MULTIMODAL_SYSTEM, attach_images=True
        )
        made.append(
            _visual_qa_candidate(
                unit,
                reply,
                sample=sample,
                kind=kind,
                prompt=prompt,
                seed=seed,
                seen=seen,
                require_prose=require_prose,
            )
        )
    return made


def _visual_qa_candidate(  # noqa: PLR0913
    unit: _Unit,
    reply: Reply,
    *,
    sample: int,
    kind: RecipeKind,
    prompt: str,
    seed: int,
    seen: set[str],
    require_prose: bool,
) -> QaCandidate:
    facet = Facet(name="multimodal", value=kind.value)
    try:
        parsed = parse_reply(reply.content, _VisualQaReply)
    except ValueError as error:
        return replace(
            _unanswered(unit, reply, checks.parsed(str(error)), prompt=prompt, seed=seed),
            sample=sample,
            facets=(facet,),
        )
    vis_check, _ = checks.visual_evidence(
        _visual_items(parsed.visual_evidence, unit.asset_ids), unit.asset_ids
    )
    evidence_check: tuple[Check, tuple[Evidence, ...]] = (
        checks.evidence(parsed.evidence, unit.key)
        if require_prose or parsed.evidence
        else (Check(name="evidence", passed=True, detail=None), ())
    )
    language_check, language, _ = checks.language(
        f"{parsed.question}\n{parsed.answer}", unit.context.language, unit.verifier.language
    )
    short = (parsed.short_answer or "").strip() or None
    said = "\n".join(part for part in (parsed.question, parsed.answer, short) if part)
    found = (
        checks.finished(reply.finish_reason),
        checks.parsed(None),
        checks.length(parsed.question, _MIN_QUESTION),
        language_check,
        checks.personal_data(said, unit.key, unit.verifier.regions),
        evidence_check[0],
        vis_check,
        checks.refusal(parsed.answer),
        checks.unique(parsed.question, seen),
    )
    return QaCandidate(
        sample=sample,
        facets=(facet,),
        question=parsed.question,
        answer=parsed.answer,
        short_answer=short,
        evidence=evidence_check[1],
        language=language,
        prompt_id=prompt,
        seed=seed,
        generation_id=reply.generation_id,
        finish_reason=reply.finish_reason,
        checks=found,
    )


def _visual_solve(unit: _Unit, recipe: VisualSolveRecipe) -> list[QaCandidate]:
    if not unit.images:
        return []
    task = visual_solve_task(unit.asset_ids, language=unit.context.language)
    prompt = multimodal_prompt_id(RecipeKind.VISUAL_SOLVE, task)
    seen: set[str] = set()
    made: list[QaCandidate] = []
    for sample in range(recipe.samples):
        seed = unit.seed(recipe, sample, RecipeKind.VISUAL_SOLVE.value)
        reply = unit.ask(
            recipe, task, prompt, seed, VISUAL_SOLVE_SCHEMA, system=MULTIMODAL_SYSTEM, attach_images=True
        )
        facet = Facet(name="multimodal", value=RecipeKind.VISUAL_SOLVE.value)
        try:
            parsed = parse_reply(reply.content, _VisualSolveReply)
        except ValueError as error:
            made.append(
                replace(
                    _unanswered(unit, reply, checks.parsed(str(error)), prompt=prompt, seed=seed),
                    sample=sample,
                    facets=(facet,),
                )
            )
            continue
        vis_check, _ = checks.visual_evidence(
            _visual_items(parsed.visual_evidence, unit.asset_ids), unit.asset_ids
        )
        language_check, language, _ = checks.language(
            f"{parsed.problem}\n{parsed.solution}", unit.context.language, unit.verifier.language
        )
        final = parsed.final_answer.strip()
        found = (
            checks.finished(reply.finish_reason),
            checks.parsed(None),
            checks.length(parsed.problem, _MIN_QUESTION),
            language_check,
            checks.personal_data(
                f"{parsed.problem}\n{parsed.solution}\n{final}", unit.key, unit.verifier.regions
            ),
            vis_check,
            checks.final_answer(parsed.solution, final),
            checks.refusal(parsed.solution),
            checks.unique(parsed.problem, seen),
        )
        made.append(
            QaCandidate(
                sample=sample,
                facets=(facet, Facet(name="verifier_type", value="numeric")),
                question=parsed.problem,
                answer=parsed.solution,
                short_answer=final,
                evidence=(),
                language=language,
                prompt_id=prompt,
                seed=seed,
                generation_id=reply.generation_id,
                finish_reason=reply.finish_reason,
                checks=found,
            )
        )
    return made


def _figure_to_code(unit: _Unit, recipe: FigureToCodeRecipe) -> list[TextCandidate]:
    if not unit.images:
        return []
    task = figure_to_code_task(unit.asset_ids, language=unit.context.language)
    prompt = multimodal_prompt_id(RecipeKind.FIGURE_TO_CODE, task)
    seen: set[str] = set()
    made: list[TextCandidate] = []
    for sample in range(recipe.samples):
        seed = unit.seed(recipe, sample, RecipeKind.FIGURE_TO_CODE.value)
        reply = unit.ask(
            recipe, task, prompt, seed, FIGURE_TO_CODE_SCHEMA, system=MULTIMODAL_SYSTEM, attach_images=True
        )
        try:
            parsed = parse_reply(reply.content, _FigureToCodeReply)
        except ValueError as error:
            made.append(
                replace(
                    _rejected(
                        unit,
                        RecipeKind.FIGURE_TO_CODE,
                        reply,
                        checks.parsed(str(error)),
                        prompt=prompt,
                        seed=seed,
                    ),
                    sample=sample,
                )
            )
            continue
        rendered = f"{parsed.summary}\n\n```{parsed.format}\n{parsed.code}\n```"
        language_check, language, language_score = checks.language(
            parsed.summary, unit.context.language, unit.verifier.language
        )
        if language == UNDETERMINED and unit.context.language != UNDETERMINED:
            expected_scripts = scripts_covered((unit.context.language,))
            histogram = script_histogram(parsed.summary)
            summary_script = max(histogram, key=histogram.__getitem__) if histogram else None
            matches_script = (
                bool(expected_scripts.intersection(histogram))
                if "Latin" not in expected_scripts
                else summary_script in expected_scripts
            )
            if expected_scripts and summary_script is not None and not matches_script:
                language_check = Check(name="language", passed=False, detail=f"script:{summary_script}")
            else:
                language = unit.context.language
        found = (
            checks.finished(reply.finish_reason),
            checks.parsed(None),
            language_check,
            checks.code_syntax(parsed.code, parsed.format),
            checks.unique(rendered, seen),
        )
        made.append(
            TextCandidate(
                kind=RecipeKind.FIGURE_TO_CODE,
                sample=sample,
                facets=(Facet(name="code_format", value=parsed.format),),
                text=rendered,
                language=language,
                language_score=language_score,
                prompt_id=prompt,
                seed=seed,
                generation_ids=(reply.generation_id,),
                finish_reason=reply.finish_reason,
                checks=found,
            )
        )
    return made


def _visual_ground(unit: _Unit, recipe: VisualGroundRecipe) -> list[QaCandidate]:
    if not unit.images:
        return []
    task = visual_ground_task(unit.asset_ids, language=unit.context.language)
    prompt = multimodal_prompt_id(RecipeKind.VISUAL_GROUND, task)
    seen: set[str] = set()
    made: list[QaCandidate] = []
    for sample in range(recipe.samples):
        seed = unit.seed(recipe, sample, RecipeKind.VISUAL_GROUND.value)
        reply = unit.ask(
            recipe, task, prompt, seed, VISUAL_GROUND_SCHEMA, system=MULTIMODAL_SYSTEM, attach_images=True
        )
        facet = Facet(name="multimodal", value=RecipeKind.VISUAL_GROUND.value)
        try:
            parsed = parse_reply(reply.content, _VisualGroundReply)
        except ValueError as error:
            made.append(
                replace(
                    _unanswered(unit, reply, checks.parsed(str(error)), prompt=prompt, seed=seed),
                    sample=sample,
                    facets=(facet,),
                )
            )
            continue
        vis_check, boxes = checks.visual_evidence(
            [(_resolve_asset(parsed.image_index, unit.asset_ids), parsed.bbox, parsed.label)], unit.asset_ids
        )
        box_text = (
            f"[{boxes[0].bbox.l:.4f}, {boxes[0].bbox.t:.4f}, {boxes[0].bbox.r:.4f}, {boxes[0].bbox.b:.4f}]"
            if boxes and boxes[0].bbox is not None
            else None
        )
        found = (
            checks.finished(reply.finish_reason),
            checks.parsed(None),
            checks.length(parsed.question, _MIN_QUESTION),
            vis_check,
            checks.refusal(parsed.answer),
            checks.unique(parsed.question, seen),
        )
        made.append(
            QaCandidate(
                sample=sample,
                facets=(facet, Facet(name="verifier_type", value="bbox_iou")),
                question=parsed.question,
                answer=parsed.answer,
                short_answer=box_text,
                evidence=(),
                language=unit.context.language,
                prompt_id=prompt,
                seed=seed,
                generation_id=reply.generation_id,
                finish_reason=reply.finish_reason,
                checks=found,
            )
        )
    return made


def _contrastive_abstain(unit: _Unit, recipe: ContrastiveAbstainRecipe) -> list[QaCandidate]:
    if not unit.images:
        return []
    task = contrastive_abstain_task(unit.asset_ids, language=unit.context.language)
    prompt = multimodal_prompt_id(RecipeKind.CONTRASTIVE_ABSTAIN, task)
    seen: set[str] = set()
    made: list[QaCandidate] = []
    for sample in range(recipe.samples):
        seed = unit.seed(recipe, sample, RecipeKind.CONTRASTIVE_ABSTAIN.value)
        reply = unit.ask(
            recipe, task, prompt, seed, CONTRASTIVE_SCHEMA, system=MULTIMODAL_SYSTEM, attach_images=True
        )
        facet = Facet(name="multimodal", value=RecipeKind.CONTRASTIVE_ABSTAIN.value)
        try:
            parsed = parse_reply(reply.content, _ContrastiveReply)
        except ValueError as error:
            made.append(
                replace(
                    _unanswered(unit, reply, checks.parsed(str(error)), prompt=prompt, seed=seed),
                    sample=sample * 2,
                    facets=(facet,),
                )
            )
            continue
        vis_check, _ = checks.visual_evidence(
            _visual_items(parsed.visual_evidence, unit.asset_ids), unit.asset_ids
        )
        short = (parsed.short_answer or "").strip() or None
        answerable_checks = (
            checks.finished(reply.finish_reason),
            checks.parsed(None),
            checks.length(parsed.question, _MIN_QUESTION),
            vis_check,
            checks.refusal(parsed.answer),
            checks.unique(parsed.question, seen),
        )
        abstain_checks = (
            checks.finished(reply.finish_reason),
            checks.parsed(None),
            checks.length(parsed.unanswerable_question, _MIN_QUESTION),
            vis_check,
            Check(
                name="abstains", passed=refuses(parsed.abstention_reply), detail=parsed.abstention_reply[:80]
            ),
            checks.unique(parsed.unanswerable_question, seen),
        )
        made.append(
            QaCandidate(
                sample=sample * 2,
                facets=(facet, Facet(name="contrastive", value="answerable")),
                question=parsed.question,
                answer=parsed.answer,
                short_answer=short,
                evidence=(),
                language=unit.context.language,
                prompt_id=prompt,
                seed=seed,
                generation_id=reply.generation_id,
                finish_reason=reply.finish_reason,
                checks=answerable_checks,
            )
        )
        made.append(
            QaCandidate(
                sample=sample * 2 + 1,
                facets=(facet, Facet(name="contrastive", value="unanswerable")),
                question=parsed.unanswerable_question,
                answer=parsed.abstention_reply,
                short_answer=None,
                evidence=(),
                language=unit.context.language,
                prompt_id=prompt,
                seed=seed,
                generation_id=reply.generation_id,
                finish_reason=reply.finish_reason,
                checks=abstain_checks,
            )
        )
    return made


def parse_reply[M: BaseModel](content: str, model: type[M]) -> M:
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end < start:
        raise ValueError("the reply holds no JSON object")
    return model.model_validate_json(content[start : end + 1])


def chat_request(  # noqa: PLR0913
    system: str,
    user: str,
    max_tokens: int,
    schema: Mapping[str, Any] | None = None,
    temperature: float = 0.0,
    *,
    images: Sequence[ImageAttachment] = (),
    seed: int = 0,
) -> ChatRequest:
    return ChatRequest(
        messages=(("system", system), ("user", user)),
        schema=schema,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
        images=tuple(images),
    )
