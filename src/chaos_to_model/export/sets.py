import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, cast

from chaos_to_model.config import ExportProfile
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.lineage import Lineage, Step
from chaos_to_model.core.model import Frozen
from chaos_to_model.core.synthesis import ABSTENTIONS, SetKind, Variant
from chaos_to_model.export.decontamination import (
    HELD_OUT,
    Decontamination,
    Screening,
    Targets,
    VisualAsset,
    screen,
    semantic_screen,
    visual_screen,
)
from chaos_to_model.export.records import ChosenDocument, ExportLineage, RowRights, Synthesis, export_lineage
from chaos_to_model.store.rows import ContextRow, QaPairRow
from chaos_to_model.text import match_key, numbers

RENDERER = "c2m.sets/6"
SYSTEM = "Answer the question from the passage alone. If the passage does not contain the answer, say so."
MULTIMODAL_SYSTEM = (
    "Answer the question from the attached image(s) and passage. If they do not contain the answer, say so."
)
BBOX_SYSTEM = (
    "Locate the requested region in the attached image(s) using the passage for context. "
    "If the image(s) do not show it, say so."
)
RL_INSTRUCTION = "Reply with only the answer, copied exactly from the passage."
RL_MULTIMODAL_INSTRUCTION = "Reply with only the answer, concise and exact."
RL_BBOX_INSTRUCTION = (
    "Reply with only the normalized top-left bounding box [x1, y1, x2, y2] with coordinates in [0.0, 1.0]."
)
CLOSED_SYSTEM = "Answer the question about the work named, from what you know of it."
CLOSED_INSTRUCTION = "Reply with only the answer, in a few words."
VARIANTS = "variants"
QUESTIONS = "questions"

type Source = Literal["own", "alt"]
PROBES = 8
_FRACTION = 2**256
_MIN_INSERT, _MAX_INSERT = 20, 200

type Message = dict[str, Any]


@dataclass(frozen=True, slots=True)
class PairFacts:
    pair: QaPairRow
    context: ContextRow
    document: ChosenDocument
    vetted: Mapping[str, bool] = field(default_factory=dict[str, bool])
    partner: "tuple[ContextRow, ChosenDocument] | None" = None
    source: Source = "own"
    images: tuple[str, ...] = ()
    visual_assets: tuple[VisualAsset, ...] = ()
    verifier_type: str | None = None

    @property
    def passages(self) -> "tuple[tuple[ContextRow, ChosenDocument], ...]":
        own = (self.context, self.document)
        return (own,) if self.partner is None else (own, self.partner)

    def prompt(self) -> str:
        if self.partner is None:
            return _user(self.context.text, self.pair.question)
        return _bridge_user(self.context.text, self.partner[0].text, self.pair.question)

    @property
    def trivial(self) -> bool | None:
        passed = self.vetted.get("answerable_without")
        return None if passed is None else not passed

    @property
    def necessary(self) -> bool | None:
        return self.vetted.get("necessary")

    @property
    def visual_necessary(self) -> bool | None:
        return self.vetted.get("visual_necessary")

    @property
    def prose_necessary(self) -> bool | None:
        return self.vetted.get("prose_necessary")

    @property
    def difficulty_band(self) -> bool | None:
        return self.vetted.get("difficulty_band")

    @property
    def withheld(self) -> str | None:
        if self.trivial:
            return "trivial"
        if self.necessary is False:
            return "unnecessary"
        if self.visual_necessary is False:
            return "visual_unnecessary"
        if self.prose_necessary is False:
            return "prose_unnecessary"
        if self.difficulty_band is False:
            return "difficulty_band"
        return None


class SourceRights(Frozen):
    doc_sha256: str
    rights: RowRights


class SetRecord(Frozen):
    id: str
    split: str
    variant: str
    qa_ids: tuple[str, ...]
    context_ids: tuple[str, ...]
    doc_sha256s: tuple[str, ...]
    work_ids: tuple[str, ...]
    recipe: str
    language: str
    synthesis: Synthesis
    rights: tuple[SourceRights, ...]
    checks: tuple[str, ...]
    lineage: ExportLineage
    trivial: bool | None = None
    necessary: bool | None = None
    source: Source | None = "own"


@dataclass(frozen=True, slots=True)
class SetRow:
    split: str
    row: dict[str, Any]
    meta: SetRecord


@dataclass(slots=True)
class Sets:
    rows: dict[SetKind, list[SetRow]] = field(default_factory=dict[SetKind, list[SetRow]])
    abstention: Counter[str] = field(default_factory=Counter[str])
    variants: list[SetRow] = field(default_factory=list[SetRow])
    variation: Counter[str] = field(default_factory=Counter[str])
    decontamination: Decontamination | None = None
    vetting: Counter[str] = field(default_factory=Counter[str])
    questions: Counter[str] = field(default_factory=Counter[str])
    alt: list[SetRow] = field(default_factory=list[SetRow])
    alt_tally: Counter[str] = field(default_factory=Counter[str])


def split_file(split: str) -> str:
    return "valid" if split == "validation" else split


def renderer_digest() -> str:
    return digest_of(
        {
            "renderer": RENDERER,
            "system": SYSTEM,
            "multimodal_system": MULTIMODAL_SYSTEM,
            "bbox_system": BBOX_SYSTEM,
            "user": _user("{passage}", "{question}"),
            "rl": RL_INSTRUCTION,
            "rl_multimodal": RL_MULTIMODAL_INSTRUCTION,
            "rl_bbox": RL_BBOX_INSTRUCTION,
            "closed": {"system": CLOSED_SYSTEM, "user": _closed("{title}", "{question}")},
            "abstentions": dict(ABSTENTIONS),
        }
    )


def _maybe_abstain(  # noqa: PLR0913
    builder: "SetBuilder",
    facts: PairFacts,
    pool: Mapping[tuple[str, str], list["_Passage"]],
    context_images: Mapping[str, tuple[str, ...]],
    *,
    abstaining: bool,
    abstain_share: float,
) -> None:
    if facts.partner is not None:
        if abstaining:
            builder.sets.abstention["no_single_passage"] += 1
        return
    if _is_unanswerable(facts):
        if abstaining:
            builder.sets.abstention["already_unanswerable"] += 1
        return
    if not abstaining or _draw(facts.pair, "abstain") >= abstain_share * _FRACTION:
        return
    builder.sets.abstention["drawn"] += 1
    phrase = ABSTENTIONS.get(facts.context.language)
    if phrase is None:
        builder.sets.abstention["no_phrase"] += 1
        return
    partner = _partner(facts, pool)
    if partner is None:
        builder.sets.abstention["no_partner"] += 1
        return
    builder.abstain(facts, partner, phrase, partner_images=context_images.get(partner[0].id, ()))


def build_sets(
    pairs: Sequence[PairFacts], profile: ExportProfile, export_step: Step, screening: Screening | None = None
) -> Sets:
    screening = screening or Screening()
    builder = SetBuilder(profile, export_step)
    alt = _first_asked([facts for facts in pairs if facts.source == "alt"], builder.sets.alt_tally)
    pairs = _first_asked([facts for facts in pairs if facts.source == "own"], builder.sets.questions)
    pool = _pool(pairs)
    context_images = {facts.context.id: facts.images for facts in pairs if facts.images}
    abstaining = not {SetKind.SFT, SetKind.PREFERENCE}.isdisjoint(profile.sets)
    for facts in sorted(pairs, key=lambda facts: facts.pair.id):
        _count_vetting(facts, builder.sets.vetting)
        builder.answer(facts)
        if facts.pair.short_answer is not None:
            short_answer = facts.pair.short_answer
            task = builder.exact(facts, short_answer)
            if task is not None and facts.partner is not None:
                builder.sets.variation["no_single_passage"] += 1
            elif task is not None:
                builder.variants(facts, short_answer, task, _distractor(facts, pool))
        _maybe_abstain(
            builder,
            facts,
            pool,
            context_images,
            abstaining=abstaining,
            abstain_share=profile.abstain_share,
        )
    _ask_alt(builder, alt, _pool([*pairs, *alt]))
    return builder.done(_targets([*pairs, *alt], screening), screening, _visual_targets([*pairs, *alt]))


def _ask_alt(
    builder: "SetBuilder", pairs: Sequence[PairFacts], pool: Mapping[tuple[str, str], list["_Passage"]]
) -> None:
    for facts in sorted(pairs, key=lambda facts: facts.pair.id):
        task = builder.alt(facts)
        if task is not None and facts.pair.short_answer is not None:
            builder.variants(facts, facts.pair.short_answer, task, _distractor(facts, pool))


def _first_asked(pairs: Sequence[PairFacts], tally: Counter[str]) -> list[PairFacts]:
    seen: set[tuple[str, str]] = set()
    kept: list[PairFacts] = []
    order = sorted(
        pairs,
        key=lambda facts: (
            facts.document.work_id,
            facts.document.doc_sha256,
            facts.context.context_no,
            facts.pair.recipe,
            facts.pair.sample,
            facts.pair.id,
        ),
    )
    for facts in order:
        asked = (facts.document.work_id, match_key(facts.pair.question).key)
        if asked in seen:
            tally["repeated"] += 1
            continue
        seen.add(asked)
        kept.append(facts)
    return kept


def _targets(pairs: Sequence[PairFacts], screening: Screening) -> Targets:
    targets = Targets()
    for facts in sorted(pairs, key=lambda facts: facts.pair.id):
        if facts.document.split in HELD_OUT:
            pair = facts.pair
            targets.add(
                pair.id,
                (
                    *(context.text for context, _ in facts.passages),
                    pair.question,
                    pair.answer,
                    pair.short_answer or "",
                ),
                meaning=_meaning(pair.question, pair.answer),
            )
    for item_id, text in screening.items:
        targets.add_item(item_id, text)
    return targets


def _visual_targets(pairs: Sequence[PairFacts]) -> dict[str, tuple[VisualAsset, ...]]:
    return {
        facts.pair.id: facts.visual_assets
        for facts in sorted(pairs, key=lambda item: item.pair.id)
        if facts.document.split in HELD_OUT and facts.visual_assets
    }


def _meaning(question: str, answer: str) -> str:
    return f"{question}\n{answer}"


def _is_unanswerable(facts: PairFacts) -> bool:
    return any(facet.name == "contrastive" and facet.value == "unanswerable" for facet in facts.pair.facets)


def _count_vetting(facts: PairFacts, tally: Counter[str]) -> None:
    if facts.vetted:
        tally["vetted"] += 1
    if facts.trivial:
        tally["trivial"] += 1
    if facts.necessary is False:
        tally["unnecessary"] += 1
    if facts.visual_necessary is False:
        tally["visual_unnecessary"] += 1
    if facts.prose_necessary is False:
        tally["prose_unnecessary"] += 1
    if facts.difficulty_band is False:
        tally["difficulty_band"] += 1


def _draw(pair: QaPairRow, purpose: str) -> int:
    return int(
        digest_of({"recipe": pair.recipe, "context": pair.context_id, "sample": pair.sample, purpose: True}),
        16,
    )


type _Passage = tuple[ContextRow, ChosenDocument]


def _pool(pairs: Sequence[PairFacts]) -> dict[tuple[str, str], list[_Passage]]:
    passages = {facts.context.id: (facts.context, facts.document) for facts in pairs}
    pool: defaultdict[tuple[str, str], list[_Passage]] = defaultdict(list)
    for context_id in sorted(passages):
        context, document = passages[context_id]
        pool[(document.split, context.language)].append((context, document))
    return dict(pool)


def _partner(facts: PairFacts, pool: Mapping[tuple[str, str], list[_Passage]]) -> _Passage | None:
    group = pool.get((facts.document.split, facts.context.language), [])
    if not group:
        return None
    pair = facts.pair
    said = [*(quote.quote for quote in pair.evidence), *([pair.short_answer] if pair.short_answer else [])]
    keys = [key for key in (match_key(text).key for text in said) if key]
    figures = numbers(pair.answer)
    topic = _words(pair.question) - _COMMON
    start = _draw(pair, "partner") % len(group)
    for offset in range(min(PROBES, len(group))):
        context, document = group[(start + offset) % len(group)]
        if document.work_id == facts.document.work_id:
            continue
        passage = match_key(context.text).key
        if any(key in passage for key in keys) or figures & numbers(context.text):
            continue
        if topic and 2 * len(topic & _words(context.text)) >= len(topic):
            continue
        return context, document
    return None


def _distractor(facts: PairFacts, pool: Mapping[tuple[str, str], list[_Passage]]) -> _Passage | None:
    pair = facts.pair
    said = [*(quote.quote for quote in pair.evidence), *([pair.short_answer] if pair.short_answer else [])]
    keys = [key for key in (match_key(text).key for text in said) if key]
    figures = numbers(pair.answer)
    own = [
        passage
        for group in pool.values()
        for passage in group
        if passage[1].work_id == facts.document.work_id and passage[0].id != facts.context.id
    ]
    start = _draw(pair, "distractor") % len(own) if own else 0
    for offset in range(len(own)):
        context, document = own[(start + offset) % len(own)]
        text = match_key(context.text).key
        if not any(key in text for key in keys) and not figures & numbers(context.text):
            return context, document
    partner = _partner(facts, pool)
    if partner is not None:
        return partner
    language = facts.context.language
    for (split, tongue), group in pool.items():
        if tongue != language or split == facts.document.split:
            continue
        widened = PairFacts(pair, facts.context, replace(facts.document, split=split))
        partner = _partner(widened, {(split, language): group})
        if partner is not None:
            return partner
    return None


_WORD = re.compile(r"[^\W\d_]{5,}")
_COMMON = frozenset(
    {"about", "after", "before", "which", "where", "there", "their", "these", "those", "would"}
)


def _words(text: str) -> set[str]:
    return {word.casefold() for word in _WORD.findall(text)}


def _user(passage: str, question: str) -> str:
    return f"Passage:\n\n{passage}\n\nQuestion: {question}"


def _bridge_user(first: str, second: str, question: str) -> str:
    return f"Passage 1:\n\n{first}\n\nPassage 2:\n\n{second}\n\nQuestion: {question}"


def rl_system(verifier_type: str | None = None, *, multimodal: bool = False) -> str:
    if verifier_type == "bbox_iou" and multimodal:
        return BBOX_SYSTEM
    return MULTIMODAL_SYSTEM if multimodal else SYSTEM


def rl_instruction(verifier_type: str | None = None, *, multimodal: bool = False) -> str:
    if verifier_type == "bbox_iou" and multimodal:
        return RL_BBOX_INSTRUCTION
    return RL_MULTIMODAL_INSTRUCTION if multimodal else RL_INSTRUCTION


def _task(passage: str, question: str, *, verifier_type: str | None = None, multimodal: bool = False) -> str:
    return f"{_user(passage, question)}\n\n{rl_instruction(verifier_type, multimodal=multimodal)}"


def _closed(title: str, question: str) -> str:
    return f"Work: {title}\n\nQuestion: {question}\n\n{CLOSED_INSTRUCTION}"


def task_prompt(
    passage: str, question: str, *, verifier_type: str | None = None, multimodal: bool = False
) -> tuple[str, str]:
    return (
        rl_system(verifier_type, multimodal=multimodal),
        _task(passage, question, verifier_type=verifier_type, multimodal=multimodal),
    )


def closed_prompt(title: str, question: str) -> tuple[str, str]:
    return CLOSED_SYSTEM, _closed(title, question)


_DIGITS = re.compile(r"\d+(?:[.,]\d+)*")
_SEPARATORS = str.maketrans("", "", ".,")
_SENTENCE_END = re.compile(r"(?<=[.!?\u3002\uff01\uff1f])\s+")


def renumber(passage: str, question: str, answer: str, draw: int) -> tuple[str, str, str] | None:
    found = sorted(numbers(answer))
    if not found:
        return None
    old = found[0]
    taken = numbers(passage) | numbers(question) | numbers(answer)
    new = _other_number(old, taken, draw)

    def swap(text: str) -> str:
        def one(match: re.Match[str]) -> str:
            surface = match.group()
            if unicodedata.normalize("NFKC", surface).translate(_SEPARATORS) != old:
                return surface
            digits = iter(new)
            return "".join(next(digits) if char.isdigit() else char for char in surface)

        return _DIGITS.sub(one, text)

    return swap(passage), swap(question), swap(answer)


def _other_number(old: str, taken: frozenset[str], draw: int) -> str:
    width = len(old)
    span = 10**width
    candidate = (int(old) + 1 + draw % (span - 1)) % span
    for _ in range(span):
        text = str(candidate).zfill(width)
        if text not in taken and (width == 1 or text[0] != "0"):
            return text
        candidate = (candidate + 1) % span
    return old


def sentences(text: str) -> list[str]:
    return [part for part in _SENTENCE_END.split(text) if part]


def without_sentences(text: str, spans: Sequence[tuple[int, int]]) -> str:
    kept: list[str] = []
    start = 0
    for boundary in [*(match.start() for match in _SENTENCE_END.finditer(text)), len(text)]:
        sentence = text[start:boundary]
        if sentence.strip() and not any(begin < boundary and end > start for begin, end in spans):
            kept.append(sentence.strip())
        start = boundary
        match = _SENTENCE_END.match(text, boundary)
        if match is not None:
            start = match.end()
    return " ".join(kept)


def insert_sentence(passage: str, sentence: str) -> str:
    parts = sentences(passage)
    if len(parts) < 2:  # noqa: PLR2004
        return f"{passage}\n\n{sentence}"
    middle = len(passage) / 2
    seen, best, distance = 0, 1, float("inf")
    for index, part in enumerate(parts[:-1], 1):
        seen += len(part) + 1
        if abs(seen - middle) < distance:
            best, distance = index, abs(seen - middle)
    return " ".join([*parts[:best], sentence, *parts[best:]])


def _insertable(partner: str, answer: str) -> str | None:
    wanted = match_key(answer).key
    for sentence in sentences(partner):
        if _MIN_INSERT <= len(sentence) <= _MAX_INSERT and wanted not in match_key(sentence).key:
            return sentence
    return None


class SetBuilder:
    def __init__(self, profile: ExportProfile, export_step: Step) -> None:
        self.profile = profile
        self.export_step = export_step
        self.sets = Sets()
        self._seen: set[str] = set()
        self._texts: dict[str, tuple[str, ...]] = {}
        self._meanings: dict[str, str] = {}
        self._visuals: dict[str, tuple[VisualAsset, ...]] = {}

    def answer(self, facts: PairFacts) -> None:
        pair = facts.pair
        reply = pair.answer
        if self.profile.rationale == "inline" and pair.rationale:
            reply = f"{pair.rationale}\n\n{reply}"
        system = rl_system(facts.verifier_type, multimodal=bool(facts.images))
        self._sft(facts, "answer", facts.prompt(), reply, *facts.passages, system=system)

    def exact(self, facts: PairFacts, short_answer: str) -> str | None:
        has_images = bool(facts.images)
        system = rl_system(facts.verifier_type, multimodal=has_images)
        user = f"{facts.prompt()}\n\n{rl_instruction(facts.verifier_type, multimodal=has_images)}"
        self._sft(facts, "short", user, short_answer, *facts.passages, system=system)
        withheld = facts.withheld
        if withheld is not None and facts.document.split == "train" and SetKind.RL in self.profile.sets:
            self.sets.vetting[f"rl_{withheld}"] += 1
            return None
        content = self._rl(
            user,
            short_answer,
            system=system,
            images=facts.images,
            verifier_type=facts.verifier_type,
        )
        return self._add(SetKind.RL, "exact", content, facts, *facts.passages)

    def alt(self, facts: PairFacts) -> str | None:
        pair = facts.pair
        if pair.short_answer is None:
            self.sets.alt_tally["no_short_answer"] += 1
            return None
        has_images = bool(facts.images)
        content = self._rl(
            f"{facts.prompt()}\n\n{rl_instruction(facts.verifier_type, multimodal=has_images)}",
            pair.short_answer,
            system=rl_system(facts.verifier_type, multimodal=has_images),
            images=facts.images,
            verifier_type=facts.verifier_type,
        )
        row_id = digest_of({"set": SetKind.RL.value, "row": content})
        if row_id in self._seen:
            self.sets.alt_tally["same_as_own"] += 1
            return None
        self._seen.add(row_id)
        meta = _meta(row_id, "exact", facts, facts.passages, self.export_step)
        split = facts.document.split
        self.sets.alt.append(SetRow(split=split, row={"id": row_id, **content}, meta=meta))
        self.sets.alt_tally[split] += 1
        return row_id

    def variants(self, facts: PairFacts, answer: str, task: str, partner: _Passage | None) -> None:
        pair, context = facts.pair, facts.context
        own = (context, facts.document)
        is_bbox = facts.verifier_type == "bbox_iou"
        has_images = bool(facts.images)
        system = rl_system(facts.verifier_type, multimodal=has_images)
        title = facts.document.metadata.title
        if is_bbox:
            self.sets.variation["bbox_no_closed"] += 1
        elif title is None:
            self.sets.variation["no_title"] += 1
        else:
            closed = self._rl(
                _closed(title, pair.question),
                answer,
                system=CLOSED_SYSTEM,
                verifier_type=facts.verifier_type,
            )
            self._variant(Variant.CLOSED, task, closed, facts, own)
        twin = None if is_bbox else renumber(context.text, pair.question, answer, _draw(pair, "renumber"))
        if twin is None or twin[2] == answer:
            self.sets.variation["no_number"] += 1
        else:
            passage, question, renumbered = twin
            self._variant(
                Variant.TWIN_NUMBER,
                task,
                self._rl(
                    _task(passage, question, verifier_type=facts.verifier_type, multimodal=has_images),
                    renumbered,
                    system=system,
                    images=facts.images,
                    verifier_type=facts.verifier_type,
                ),
                facts,
                own,
            )
        if partner is None:
            self.sets.variation["no_partner"] += 1
            return
        elsewhere, _ = partner
        phrase = ABSTENTIONS.get(context.language)
        if phrase is None:
            self.sets.variation["no_phrase"] += 1
        else:
            distractor = self._rl(
                _task(elsewhere.text, pair.question, verifier_type=facts.verifier_type),
                phrase,
                system=rl_system(facts.verifier_type),
            )
            self._variant(Variant.DISTRACTOR, task, distractor, facts, own, partner, abstain=True)
        sentence = _insertable(elsewhere.text, answer)
        if sentence is None:
            self.sets.variation["no_sentence"] += 1
        else:
            twinned = _task(
                insert_sentence(context.text, sentence),
                pair.question,
                verifier_type=facts.verifier_type,
                multimodal=has_images,
            )
            self._variant(
                Variant.TWIN_INSERT,
                task,
                self._rl(
                    twinned,
                    answer,
                    system=system,
                    images=facts.images,
                    verifier_type=facts.verifier_type,
                ),
                facts,
                own,
                partner,
            )

    def _rl(
        self,
        user: str,
        answer: str,
        *,
        system: str = SYSTEM,
        images: Sequence[str] = (),
        verifier_type: str | None = None,
    ) -> dict[str, Any]:
        trainer = self.profile.trainer
        if trainer == "trl":
            row: dict[str, Any] = {"prompt": _prompt(user, system, images=images), "answer": answer}
        elif trainer == "verl":
            row = {
                "prompt": _prompt(user, system, images=images),
                "data_source": "chaos-to-model",
                "reward_model": {"style": "rule", "ground_truth": answer},
                "answer": answer,
            }
        elif trainer == "openai":
            row = {"messages": _prompt(user, system, images=images, openai=True), "answer": answer}
        elif trainer == "mlx-vlm":
            row = {"messages": _prompt(user, system, images=images), "answer": answer}
        else:
            row = {"system": system, "prompt": user, "answer": answer}
        if images and trainer != "openai":
            row["images"] = list(images)
        if verifier_type not in (None, "exact"):
            if trainer == "verl":
                row["extra_info"] = {"verifier_type": verifier_type}
            else:
                row["verifier_type"] = verifier_type
        return row

    def _variant(
        self,
        variant: Variant,
        task: str,
        content: dict[str, Any],
        facts: PairFacts,
        *passages: _Passage,
        abstain: bool = False,
    ) -> None:
        content = {"of": task, "variant": variant.value, "abstain": abstain, **content}
        row_id = digest_of({"set": SetKind.RL.value, "variant": content})
        if row_id in self._seen:
            return
        self._seen.add(row_id)
        meta = _meta(row_id, variant.value, facts, passages, self.export_step)
        row = SetRow(split=facts.document.split, row={"id": row_id, **content}, meta=meta)
        self.sets.variants.append(row)
        self.sets.variation[variant.value] += 1

    def abstain(
        self, facts: PairFacts, partner: _Passage, phrase: str, *, partner_images: Sequence[str] = ()
    ) -> None:
        if _is_unanswerable(facts):
            return
        pair, (context, _) = facts.pair, partner
        own = (facts.context, facts.document)
        elsewhere = _user(context.text, pair.question)
        partner_system = rl_system(facts.verifier_type, multimodal=bool(partner_images))
        if self.profile.sft_abstain:
            self._sft(
                facts,
                "abstain",
                elsewhere,
                phrase,
                own,
                partner,
                system=partner_system,
                images=partner_images,
            )
        if facts.necessary is False:
            if SetKind.PREFERENCE in self.profile.sets:
                self.sets.vetting["preference_unnecessary"] += 2
            return
        if facts.visual_necessary is False or facts.prose_necessary is False:
            reason = "visual_unnecessary" if facts.visual_necessary is False else "prose_unnecessary"
            if SetKind.PREFERENCE in self.profile.sets:
                self.sets.vetting[f"preference_{reason}"] += 2
            return
        self.add_preference(
            facts,
            "prefer_abstain",
            elsewhere,
            phrase,
            pair.answer,
            own,
            partner,
            system=partner_system,
            images=partner_images,
        )
        here = _user(facts.context.text, pair.question)
        self.add_preference(
            facts,
            "prefer_answer",
            here,
            pair.answer,
            phrase,
            own,
            system=rl_system(facts.verifier_type, multimodal=bool(facts.images)),
            images=facts.images,
        )

    def done(
        self,
        targets: Targets,
        screening: Screening,
        visual_targets: Mapping[str, Sequence[VisualAsset]] | None = None,
    ) -> Sets:
        if self.sets.rows:
            removed, report = screen(
                {
                    kind.value: [
                        (row.meta.id, row.split, row.meta.variant, row.meta.qa_ids, self._texts[row.meta.id])
                        for row in rows
                    ]
                    for kind, rows in self.sets.rows.items()
                },
                targets,
            )
            for kind, rows in self.sets.rows.items():
                self.sets.rows[kind] = [row for row in rows if row.row["id"] not in removed]
            report = self._semantic(report, targets, screening)
            if visual_targets:
                train_visual = [
                    (row.row["id"], self._visuals[row.row["id"]])
                    for rows in self.sets.rows.values()
                    for row in rows
                    if row.split == "train" and row.row["id"] in self._visuals
                ]
                vis_removed, vis_report = visual_screen(train_visual, visual_targets)
                for kind, rows in self.sets.rows.items():
                    self.sets.rows[kind] = [row for row in rows if row.row["id"] not in vis_removed]
                report = report.model_copy(update={"visual": vis_report})
            self.sets.decontamination = report
        rl_ids: dict[str, str] = {}
        for kind, rows in list(self.sets.rows.items()):
            self.sets.rows[kind] = self._normalize_set(
                rows,
                set_name=kind.value,
                id_map=rl_ids if kind is SetKind.RL else None,
            )
        if self.sets.alt:
            self.sets.alt = self._normalize_set(self.sets.alt, set_name=SetKind.RL.value, id_map=rl_ids)
        if self.sets.variants:
            self.sets.variants = self._normalize_variants(self.sets.variants, rl_ids)
        for rows in (*self.sets.rows.values(), self.sets.variants, self.sets.alt):
            rows.sort(key=lambda row: row.row["id"])
        return self.sets

    def _normalize_set(
        self,
        rows: list[SetRow],
        *,
        set_name: str,
        id_map: dict[str, str] | None = None,
    ) -> list[SetRow]:
        if not any(_row_has_images(row.row) for row in rows):
            return rows
        include_images_rejected = any(bool(row.row.get("images_rejected")) for row in rows)
        normalized: list[SetRow] = []
        for row in rows:
            old_id = str(row.row["id"])
            content = {k: v for k, v in row.row.items() if k != "id"}
            updated = _normalize_row(
                content,
                trainer=self.profile.trainer,
                include_images=True,
                include_images_rejected=include_images_rejected,
            )
            new_id = digest_of({"set": set_name, "row": updated})
            if id_map is not None:
                id_map[old_id] = new_id
            normalized.append(
                SetRow(
                    split=row.split,
                    row={"id": new_id, **updated},
                    meta=row.meta.model_copy(update={"id": new_id}),
                )
            )
        return normalized

    def _normalize_variants(self, rows: list[SetRow], id_map: Mapping[str, str]) -> list[SetRow]:
        has_images = any(_row_has_images(row.row) for row in rows)
        if not has_images and not id_map:
            return rows
        normalized: list[SetRow] = []
        for row in rows:
            content = {k: v for k, v in row.row.items() if k != "id"}
            changed = False
            of = str(content["of"])
            if of in id_map and id_map[of] != of:
                content["of"] = id_map[of]
                changed = True
            if has_images:
                content = _normalize_row(
                    content,
                    trainer=self.profile.trainer,
                    include_images=True,
                    include_images_rejected=False,
                )
                changed = True
            if not changed:
                normalized.append(row)
                continue
            new_id = digest_of({"set": SetKind.RL.value, "variant": content})
            normalized.append(
                SetRow(
                    split=row.split,
                    row={"id": new_id, **content},
                    meta=row.meta.model_copy(update={"id": new_id}),
                )
            )
        return normalized

    def _semantic(self, report: Decontamination, targets: Targets, screening: Screening) -> Decontamination:
        update: dict[str, object] = {"benchmarks": screening.benchmarks}
        if screening.embed is not None and SetKind.SFT in self.sets.rows:
            sft = self.sets.rows[SetKind.SFT]
            rows = [
                (row.row["id"], row.meta.qa_ids, self._meanings[row.row["id"]])
                for row in sft
                if row.split == "train"
            ]
            removed, update["embedding"] = semantic_screen(rows, targets.meanings, screening)
            self.sets.rows[SetKind.SFT] = [row for row in sft if row.row["id"] not in removed]
        return report.model_copy(update=update)

    def _sft(  # noqa: PLR0913
        self,
        facts: PairFacts,
        variant: str,
        user: str,
        reply: str,
        *passages: _Passage,
        system: str | None = None,
        images: Sequence[str] | None = None,
    ) -> None:
        attached = (facts.images if variant in ("answer", "short") else ()) if images is None else images
        prompt_system = (MULTIMODAL_SYSTEM if attached else SYSTEM) if system is None else system
        trainer = self.profile.trainer
        if trainer == "trl":
            content: dict[str, Any] = {
                "prompt": _prompt(user, prompt_system, images=attached),
                "completion": [_message("assistant", reply)],
            }
            if attached:
                content["images"] = list(attached)
        elif trainer == "openai":
            content = {
                "messages": [
                    *_prompt(user, prompt_system, images=attached, openai=True),
                    _message("assistant", reply),
                ]
            }
        else:
            content = {
                "messages": [*_prompt(user, prompt_system, images=attached), _message("assistant", reply)]
            }
            if attached:
                content["images"] = list(attached)
        self._add(SetKind.SFT, variant, content, facts, *passages)

    def add_preference(  # noqa: PLR0913
        self,
        facts: PairFacts,
        variant: str,
        user: str,
        chosen: str,
        rejected: str,
        *passages: _Passage,
        system: str | None = None,
        images: Sequence[str] = (),
        images_rejected: Sequence[str] = (),
    ) -> None:
        prompt_system = (MULTIMODAL_SYSTEM if images else SYSTEM) if system is None else system
        trainer = self.profile.trainer
        if trainer in ("trl", "verl"):
            content: dict[str, Any] = {
                "prompt": _prompt(user, prompt_system, images=images),
                "chosen": [_message("assistant", chosen)],
                "rejected": [_message("assistant", rejected)],
            }
            if images:
                content["images"] = list(images)
            if images_rejected:
                content["images_rejected"] = list(images_rejected)
        elif trainer == "openai":
            content = {
                "input": {"messages": _prompt(user, prompt_system, images=images, openai=True)},
                "preferred_output": [_message("assistant", chosen)],
                "non_preferred_output": [_message("assistant", rejected)],
            }
        else:
            content = {"system": prompt_system, "prompt": user, "chosen": chosen, "rejected": rejected}
            if images:
                content["images"] = list(images)
            if images_rejected:
                content["images_rejected"] = list(images_rejected)
        self._add(SetKind.PREFERENCE, variant, content, facts, *passages)

    def _add(
        self, kind: SetKind, variant: str, content: dict[str, Any], facts: PairFacts, *passages: _Passage
    ) -> str | None:
        if kind not in self.profile.sets:
            return None
        row_id = digest_of({"set": kind.value, "row": content})
        if row_id in self._seen:
            return None
        self._seen.add(row_id)
        meta = _meta(row_id, variant, facts, passages, self.export_step)
        row = SetRow(split=facts.document.split, row={"id": row_id, **content}, meta=meta)
        self.sets.rows.setdefault(kind, []).append(row)
        pair = facts.pair
        own = (pair.question, pair.answer, pair.short_answer or "")
        self._texts[row_id] = (*(context.text for context, _ in passages), *own)
        self._meanings[row_id] = _meaning(pair.question, pair.answer)
        if facts.visual_assets:
            self._visuals[row_id] = facts.visual_assets
        return row_id


_MESSAGE_FIELDS = (
    "prompt",
    "messages",
    "completion",
    "chosen",
    "rejected",
    "preferred_output",
    "non_preferred_output",
)


def _text_block(text: str) -> dict[str, str]:
    return {"type": "text", "text": text}


def _messages_have_images(messages: object) -> bool:
    if not isinstance(messages, list):
        return False
    return any(
        part.get("type") in ("image", "image_url")
        for message in cast("list[Message]", messages)
        if isinstance(content := message.get("content"), list)
        for part in cast("list[dict[str, Any]]", content)
    )


def _row_has_images(row: Mapping[str, Any]) -> bool:
    if row.get("images") or row.get("images_rejected"):
        return True
    if _messages_have_images(row.get("prompt")) or _messages_have_images(row.get("messages")):
        return True
    nested = row.get("input")
    return isinstance(nested, Mapping) and _messages_have_images(
        cast("Mapping[str, object]", nested).get("messages")
    )


def _typed_messages(messages: list[Message]) -> list[Message]:
    return [
        {**message, "content": [_text_block(message["content"])]}
        if isinstance(message.get("content"), str)
        else dict(message)
        for message in messages
    ]


def _normalize_row(
    content: dict[str, Any],
    *,
    trainer: str,
    include_images: bool,
    include_images_rejected: bool,
) -> dict[str, Any]:
    updated = dict(content)
    for field_name in _MESSAGE_FIELDS:
        value = updated.get(field_name)
        if isinstance(value, list):
            updated[field_name] = _typed_messages(cast("list[Message]", value))
    nested = updated.get("input")
    if isinstance(nested, dict):
        nested_map = cast("dict[str, Any]", nested)
        updated["input"] = {
            **nested_map,
            "messages": _typed_messages(cast("list[Message]", nested_map["messages"])),
        }
    if include_images and trainer != "openai" and "images" not in updated:
        updated["images"] = []
    if include_images_rejected and trainer != "openai" and "images_rejected" not in updated:
        updated["images_rejected"] = []
    return updated


def _message(role: str, content: str | Sequence[Mapping[str, Any]]) -> Message:
    return {"role": role, "content": content}


def _prompt(
    user: str, system: str = SYSTEM, *, images: Sequence[str] = (), openai: bool = False
) -> list[Message]:
    if not images:
        return [_message("system", system), _message("user", user)]
    parts: list[dict[str, Any]] = (
        [{"type": "image_url", "image_url": {"url": path}} for path in images]
        if openai
        else [{"type": "image"} for _ in images]
    )
    parts.append(_text_block(user))
    return [_message("system", [_text_block(system)]), _message("user", parts)]


def _meta(
    row_id: str, variant: str, facts: PairFacts, passages: Sequence[_Passage], export_step: Step
) -> SetRecord:
    pair = facts.pair
    contexts = tuple(context.id for context, _ in passages)
    documents = {document.doc_sha256: document for _, document in passages}
    lineage = Lineage.merge([pair.lineage, *(context.lineage for context, _ in passages[1:])])
    return SetRecord(
        id=row_id,
        split=facts.document.split,
        variant=variant,
        qa_ids=(pair.id,),
        context_ids=contexts,
        doc_sha256s=tuple(documents),
        work_ids=tuple(dict.fromkeys(document.work_id for document in documents.values())),
        recipe=pair.recipe,
        language=facts.context.language,
        synthesis=Synthesis(
            kind="qa",
            generator_model=pair.generator_model,
            revision=pair.revision,
            prompt_id=pair.prompt_id,
            seed=pair.seed,
            source_ids=contexts,
            finish_reason=pair.finish_reason,
        ),
        rights=tuple(
            SourceRights(doc_sha256=doc, rights=document.rights) for doc, document in documents.items()
        ),
        checks=tuple(check.name for check in pair.checks if check.passed),
        trivial=facts.trivial,
        necessary=facts.necessary,
        source=facts.source,
        lineage=export_lineage(
            lineage.extend(export_step), {doc: document.frames for doc, document in documents.items()}
        ),
    )
