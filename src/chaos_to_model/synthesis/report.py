import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import duckdb

from chaos_to_model.adapters.tokens import load_tokenizer
from chaos_to_model.config import (
    DialogueRecipe,
    ExportProfile,
    GeneratorConfig,
    QaRecipe,
    Recipe,
    SpaRecipe,
    WorkspaceConfig,
)
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.synthesis import SetKind
from chaos_to_model.export.select import select_documents
from chaos_to_model.pipeline.stage import StageContext
from chaos_to_model.synthesis.synthesize import SynthesizeStage, recipe_requirements
from chaos_to_model.text import match_key

_GRAM = 5
_OUTCOMES = """
select recipe, context_id, accepted, checks, text as said, facets, text as body from current_synthetic_texts
union all
select recipe, context_id, accepted, checks, question as said, facets, question || '\n' || answer as body
from current_qa_pairs
"""
_COSTS = """
select model, count(*), coalesce(sum(prompt_tokens), 0), coalesce(sum(completion_tokens), 0),
    coalesce(sum(duration_s), 0.0)
from t_generations where lineage.steps[-1].op = 'synthesize' group by 1 order by 1
"""
_SOURCE_TEXTS = (
    "select doc_sha256, text, coalesce(len(asset_ids), 0) > 0, chars > 0 "
    "from current_contexts where profile = $profile and policy = $policy"
)

OPENING_REPEAT_WARNING = 0.2
_OPENING = 40
_BLEU_SAMPLE = 200
_BLEU_ORDER = 4
_TOKEN = re.compile(r"\w+")
_TOKENS = """
with used as (
    select distinct recipe, id from (
        select recipe, unnest(generation_ids) as id from current_synthetic_texts
        union all
        select recipe, generation_id as id from current_qa_pairs
    )
)
select u.recipe, coalesce(sum(g.prompt_tokens), 0), coalesce(sum(g.completion_tokens), 0)
from used u join t_generations g on g.id = u.id group by 1
"""


@dataclass(frozen=True, slots=True)
class RecipeReport:
    recipe: str
    kind: str
    source: str
    admitted: int
    passages: int
    selected: int
    done: int
    candidates: int
    accepted: int
    rejections: dict[str, int]
    prompt_tokens: int
    completion_tokens: int
    diversity: float | None
    reason: str | None
    opening_repeat: float | None = None
    self_bleu: float | None = None
    templates: float | None = None
    synthetic_tokens: int = 0
    ratio: float | None = None


@dataclass(frozen=True, slots=True)
class GeneratorCost:
    model: str
    requests: int
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    hours: float
    usd: float | None

    @classmethod
    def of(
        cls,
        generator: GeneratorConfig,
        *,
        requests: int,
        prompt_tokens: int,
        completion_tokens: int,
        seconds: float,
    ) -> "GeneratorCost":
        hours = seconds / generator.concurrency / 3600
        rate = generator.usd_per_hour
        return cls(
            model=generator.label,
            requests=requests,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            seconds=seconds,
            hours=round(hours, 4),
            usd=None if rate is None else round(hours * rate, 2),
        )


@dataclass(frozen=True, slots=True)
class SynthesisReport:
    generator: str
    recipes: tuple[RecipeReport, ...]
    defaults: tuple[str, ...] = ()
    source_tokens: int = 0
    costs: tuple[GeneratorCost, ...] = ()


def changed_defaults(config: WorkspaceConfig) -> tuple[str, ...]:
    said: list[str] = []
    if not any(recipe.kind == "rephrase" for recipe in config.recipes.values()):
        said.append(
            "rephrase is off by default since phase 5: add [recipes.rephrase], and list it in a profile, to "
            "run it"
        )
    unset = [
        name
        for name, profile in config.exports.items()
        if profile.recipes and SetKind.SFT in profile.sets and "sft_abstain" not in profile.model_fields_set
    ]
    if unset:
        said.append(
            f"abstention stays out of sft by default (sft_abstain = false) in {', '.join(unset)}: set "
            "sft_abstain = true under the profile to teach it there too"
        )
    if any(
        isinstance(recipe, QaRecipe) and "samples" not in recipe.model_fields_set
        for recipe in config.recipes.values()
    ):
        said.append(
            "qa asks 8 questions a passage by default since phase 5 (it asked 2): set samples to change it"
        )
    return tuple(said)


def synthesis_report(ctx: StageContext, stage: SynthesizeStage) -> SynthesisReport:
    selected = Counter(str(unit.inputs["recipe"]) for unit in stage.pending(ctx))
    connection = ctx.sql()
    sources = {name: _Source.of(connection, name, profile) for name, profile in stage.sources.items()}
    contexts: defaultdict[str, set[str]] = defaultdict(set)
    accepted: Counter[str] = Counter()
    rejections: defaultdict[str, Counter[str]] = defaultdict(Counter)
    openings: defaultdict[str, list[tuple[str, str]]] = defaultdict(list)
    bodies: defaultdict[str, list[str]] = defaultdict(list)
    frames: defaultdict[str, set[str]] = defaultdict(set)
    for recipe, context_id, passed, checks, said, facets, body in connection.execute(_OUTCOMES).fetchall():
        contexts[recipe].add(context_id)
        if passed:
            accepted[recipe] += 1
            openings[recipe].append((context_id, said))
            bodies[recipe].append(body)
            frames[recipe].update(facet["value"] for facet in facets)
        else:
            rejections[recipe][next(check["name"] for check in checks if not check["passed"])] += 1
    tokens = {
        recipe: (int(read), int(written)) for recipe, read, written in connection.execute(_TOKENS).fetchall()
    }
    generator = stage.generator
    written = {
        name: sum(map(load_tokenizer(stage.sources[recipe.source].tokenizer).count, bodies[name]))
        for name, recipe in stage.recipes.items()
    }
    return SynthesisReport(
        generator=f"{generator.label} at {generator.base_url}",
        source_tokens=sum(source.tokens for source in sources.values()),
        costs=_costs(connection, stage),
        recipes=tuple(
            RecipeReport(
                recipe=name,
                kind=recipe.kind,
                source=recipe.source,
                admitted=sources[recipe.source].admitted,
                passages=sources[recipe.source].passages,
                selected=selected[name],
                done=len(contexts[name]),
                candidates=accepted[name] + sum(rejections[name].values()),
                accepted=accepted[name],
                rejections=dict(sorted(rejections[name].items())),
                prompt_tokens=tokens.get(name, (0, 0))[0],
                completion_tokens=tokens.get(name, (0, 0))[1],
                diversity=diversity(said for _, said in openings[name]),
                reason=None if selected[name] else _reason(sources[recipe.source], recipe),
                opening_repeat=opening_repeat(openings[name]),
                self_bleu=self_bleu(bodies[name]),
                templates=_frame_share(recipe, frames[name]),
                synthetic_tokens=written[name],
                ratio=round(written[name] / sources[recipe.source].tokens, 4)
                if sources[recipe.source].tokens
                else None,
            )
            for name, recipe in stage.recipes.items()
        ),
    )


def _frame_share(recipe: object, seen: set[str]) -> float | None:
    if isinstance(recipe, SpaRecipe):
        frames = {template.value for template in recipe.templates}
    elif isinstance(recipe, DialogueRecipe):
        frames = {roles.value for roles in recipe.roles}
    else:
        return None
    return round(len(frames & seen) / len(frames), 4)


def _costs(connection: duckdb.DuckDBPyConnection, stage: SynthesizeStage) -> tuple[GeneratorCost, ...]:
    configured = {model.label: model for model in (stage.generator, *stage.roles.values())}
    return tuple(
        GeneratorCost.of(
            configured[model],
            requests=int(requests),
            prompt_tokens=int(read),
            completion_tokens=int(written),
            seconds=float(seconds),
        )
        for model, requests, read, written, seconds in connection.execute(_COSTS).fetchall()
        if model in configured
    )


def opening_repeat(outputs: Sequence[tuple[str, str]]) -> float | None:
    if not outputs:
        return None
    passages: defaultdict[str, set[str]] = defaultdict(set)
    keyed = [(passage, match_key(text).key[:_OPENING]) for passage, text in outputs]
    for passage, opening in keyed:
        passages[opening].add(passage)
    return round(sum(len(passages[opening]) > 1 for _, opening in keyed) / len(outputs), 6)


def self_bleu(outputs: Sequence[str]) -> float | None:
    sample = sorted(outputs, key=lambda text: digest_of({"self_bleu": text}))[:_BLEU_SAMPLE]
    if len(sample) < 2:  # noqa: PLR2004
        return None
    tokens = [_TOKEN.findall(text.casefold()) for text in sample]
    grams = [[Counter(_ngrams(words, n)) for n in range(1, _BLEU_ORDER + 1)] for words in tokens]
    tops = [_top_two(grams, n) for n in range(_BLEU_ORDER)]
    lengths = [len(words) for words in tokens]
    scores: list[float] = []
    for index, words in enumerate(tokens):
        if not words:
            scores.append(0.0)
            continue
        logs = 0.0
        for n in range(_BLEU_ORDER):
            own, top = grams[index][n], tops[n]
            total = sum(own.values())
            matched = sum(min(count, _max_other(top, gram, index)) for gram, count in own.items())
            logs += math.log((matched or 0.1) / total) if total else math.log(0.1 / 1)
        others = lengths[:index] + lengths[index + 1 :]
        closest = min(others, key=lambda length: (abs(length - len(words)), length))
        brevity = 1.0 if len(words) > closest else math.exp(1 - closest / len(words))
        scores.append(brevity * math.exp(logs / _BLEU_ORDER))
    return round(sum(scores) / len(scores), 6)


def _ngrams(words: Sequence[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(words[start : start + n]) for start in range(len(words) - n + 1)]


type _Top = dict[tuple[str, ...], tuple[tuple[int, int], int]]


def _top_two(grams: Sequence[Sequence[Counter[tuple[str, ...]]]], n: int) -> _Top:
    top: _Top = {}
    for index, text in enumerate(grams):
        for gram, count in text[n].items():
            (best, owner), second = top.get(gram, ((0, -1), 0))
            if count > best:
                top[gram] = ((count, index), best)
            elif count > second:
                top[gram] = ((best, owner), count)
    return top


def _max_other(top: _Top, gram: tuple[str, ...], index: int) -> int:
    found = top.get(gram)
    if found is None:
        return 0
    (best, owner), second = found
    return second if owner == index else best


_CUT = "select count(*) from t_heads where entity = 'contexts' and starts_with(key, $profile || ':')"


@dataclass(frozen=True, slots=True)
class _Source:
    name: str
    admitted: int
    excluded: dict[str, int]
    passages: int
    cut: int
    tokens: int
    with_assets: int = 0
    with_text: int = 0
    with_both: int = 0

    @classmethod
    def of(cls, connection: duckdb.DuckDBPyConnection, name: str, profile: ExportProfile) -> "_Source":
        selection = select_documents(connection, profile)
        chosen = {document.doc_sha256 for document in selection.chosen}
        parameters = {"profile": name, "policy": digest_of(profile.view)}
        rows = [
            (str(text), bool(has_assets), bool(has_text))
            for doc, text, has_assets, has_text in connection.execute(_SOURCE_TEXTS, parameters).fetchall()
            if doc in chosen
        ]
        (cut,) = connection.execute(_CUT, {"profile": name}).fetchone() or (0,)
        tokenizer = load_tokenizer(profile.tokenizer)
        tokens = sum(tokenizer.count(text) for text, _, _ in rows)
        return cls(
            name,
            len(chosen),
            selection.excluded,
            len(rows),
            int(cut),
            tokens,
            with_assets=sum(has_assets for _, has_assets, _ in rows),
            with_text=sum(has_text for _, _, has_text in rows),
            with_both=sum(has_assets and has_text for _, has_assets, has_text in rows),
        )

    def reason(self, share: float, *, requires_assets: bool = False, requires_text: bool = True) -> str:
        if not self.admitted:
            excluded = (
                ", ".join(f"{reason} {count}" for reason, count in self.excluded.items()) or "no documents"
            )
            return f"profile {self.name!r} admits no document: {excluded}"
        if not self.passages:
            if not self.cut:
                return "no passage is cut yet: run `c2m synthesize`"
            return "no admitted document has a passage long enough: see [synthesis] min_context_chars"
        eligible, missing = (
            (self.with_both, "no passage has both text and extracted visual assets")
            if requires_assets and requires_text
            else (self.with_assets, "no passage has extracted visual assets")
            if requires_assets
            else (self.with_text, "no passage has text")
        )
        if not eligible:
            return missing
        return f"share {share} selects none of {eligible} passages"


def _reason(source: _Source, recipe: Recipe) -> str:
    requires_assets, requires_text = recipe_requirements(recipe)
    return source.reason(recipe.share, requires_assets=requires_assets, requires_text=requires_text)


def diversity(texts: Iterable[str]) -> float | None:
    windows = [
        key[i : i + _GRAM]
        for key in (match_key(text).key for text in texts)
        for i in range(len(key) - _GRAM + 1)
    ]
    return round(len(set(windows)) / len(windows), 6) if windows else None
