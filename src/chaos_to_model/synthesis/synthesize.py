import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from functools import partial
from itertools import chain, zip_longest
from typing import ClassVar, NamedTuple

from chaos_to_model.adapters.engine import LANGUAGE
from chaos_to_model.adapters.generator import ImageAttachment
from chaos_to_model.config import (
    BridgeRecipe,
    CompletionIdentity,
    ContrastiveAbstainRecipe,
    CrossModalBridgeRecipe,
    ExportProfile,
    FigureToCodeRecipe,
    GeneratorConfig,
    GeneratorRole,
    InterleavedQaRecipe,
    LanguageConfig,
    PiiConfig,
    Recipe,
    SolveRecipe,
    SpansConfig,
    VisualGroundRecipe,
    VisualSolveRecipe,
)
from chaos_to_model.core.digest import Digest, JSONValue, digest_of
from chaos_to_model.core.lineage import Lineage, SourceRef, Step
from chaos_to_model.core.model import Frozen
from chaos_to_model.core.synthesis import RecipeKind
from chaos_to_model.export.select import select_documents
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from chaos_to_model.stages.common import serving, step
from chaos_to_model.stages.quality import quality_signals
from chaos_to_model.store.rows import (
    BlockRow,
    ContextRow,
    Evidence,
    ObjectRow,
    QaPairRow,
    SyntheticTextRow,
    TableName,
    make_object,
)
from chaos_to_model.store.tables import quote
from chaos_to_model.synthesis.checks import Verifier
from chaos_to_model.synthesis.contexts import Partners, partner_passages
from chaos_to_model.synthesis.memo import Memo, Replies, ReplyStore
from chaos_to_model.synthesis.prompts import PROMPT_VERSION
from chaos_to_model.synthesis.recipes import (
    Ask,
    BridgeCandidate,
    QaCandidate,
    Reply,
    TextCandidate,
    produce,
    selects,
)
from chaos_to_model.synthesis.spans import SpanChecker, SpansPlan

_CONTEXTS = (
    "select id, doc_sha256, profile, policy, text_sha256, coalesce(len(asset_ids), 0) > 0, chars > 0 "
    "from current_contexts order by doc_sha256, profile, context_no"
)
_MULTIMODAL_RECIPES = (
    InterleavedQaRecipe,
    CrossModalBridgeRecipe,
    VisualSolveRecipe,
    FigureToCodeRecipe,
    VisualGroundRecipe,
    ContrastiveAbstainRecipe,
)


class RecipeRequirements(NamedTuple):
    assets: bool
    text: bool


def recipe_requirements(recipe: Recipe) -> RecipeRequirements:
    if isinstance(recipe, CrossModalBridgeRecipe):
        return RecipeRequirements(assets=True, text=True)
    if isinstance(recipe, _MULTIMODAL_RECIPES):
        return RecipeRequirements(assets=True, text=False)
    return RecipeRequirements(assets=False, text=True)


class SynthesizePlan(Frozen):
    generator: CompletionIdentity
    language: LanguageConfig
    pii: PiiConfig


class SpannedPlan(SynthesizePlan):
    spans: SpansPlan


class SynthesizeStage:
    name: ClassVar[str] = "synthesize"
    version: ClassVar[int] = 2
    fingerprint_keys: ClassVar[tuple[str, ...]] = (*LANGUAGE.binding, *LANGUAGE.keys, "phonenumbers")
    owns: ClassVar[tuple[str, ...]] = ("synthesis",)

    def __init__(  # noqa: PLR0913
        self,
        generator: GeneratorConfig,
        recipes: Mapping[str, Recipe],
        sources: Mapping[str, ExportProfile],
        *,
        language: LanguageConfig,
        pii: PiiConfig,
        spans: SpansConfig | None = None,
        roles: Mapping[GeneratorRole, GeneratorConfig] | None = None,
        control_works: Iterable[str] = (),
    ) -> None:
        self.generator = generator
        self.roles = dict(roles or {})
        self.recipes = dict(sorted(recipes.items()))
        self.sources = dict(sources)
        self.control_works = frozenset(control_works)
        self.spans = SpanChecker(spans) if spans is not None and spans.enabled else None
        plan = SynthesizePlan(generator=generator.identity, language=language, pii=pii)
        self.config = plan if self.spans is None else SpannedPlan(**dict(plan), spans=self.spans.plan)
        models = [generator, *self.roles.values()]
        self.executor = ExecutorSpec(
            kind="threads",
            workers=max(model.concurrency for model in models),
            session=partial(serving, self.used()),
        )
        self._verifier = Verifier(language=language, regions=pii.phone_regions)
        self._replies: dict[str, ReplyStore] = {served(model): Replies(model) for model in models}
        self._pools: dict[str, Partners] = {}
        self._pools_lock = threading.Lock()

    def use_replies(self, replies: ReplyStore) -> None:
        for key in list(self._replies):
            self._replies[key] = replies

    def partners(self, ctx: StageContext, source: str) -> Partners:
        with self._pools_lock:
            if source not in self._pools:
                found = partner_passages(ctx.sql(), source, self.sources[source])
                self._pools[source] = Partners(
                    [passage for passage in found.passages if passage.work_id not in self.control_works]
                )
            return self._pools[source]

    def model_for(self, role: GeneratorRole) -> GeneratorConfig:
        return self.roles.get(role, self.generator)

    def used(self) -> dict[str, GeneratorConfig]:
        roles: set[GeneratorRole] = {recipe.generator for recipe in self.recipes.values()}
        if any(isinstance(recipe, BridgeRecipe | SolveRecipe) for recipe in self.recipes.values()):
            roles.add("bulk")
        return {
            "generator" if role not in self.roles else f"generators.{role}": self.model_for(role)
            for role in sorted(roles)
        }

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        connection = ctx.sql()
        admitted = {
            name: {
                document.doc_sha256
                for document in select_documents(connection, profile).chosen
                if document.work_id not in self.control_works
            }
            for name, profile in self.sources.items()
        }
        policies = {name: digest_of(profile.view) for name, profile in self.sources.items()}
        contexts = connection.execute(_CONTEXTS).fetchall()
        by_recipe: list[list[Unit]] = []
        for name, recipe in self.recipes.items():
            needs_assets, needs_text = recipe_requirements(recipe)
            by_recipe.append(
                [
                    self._unit(name, recipe, context_id, doc)
                    for context_id, doc, profile, policy, text_sha256, has_assets, has_text in contexts
                    if profile == recipe.source
                    and policy == policies[profile]
                    and doc in admitted[profile]
                    and (not needs_assets or has_assets)
                    and (not needs_text or has_text)
                    and selects(name, recipe, text_sha256)
                ]
            )
        yield from (unit for unit in chain.from_iterable(zip_longest(*by_recipe)) if unit is not None)

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        name = str(unit.inputs["recipe"])
        doc, context_id = str(unit.inputs["doc_sha256"]), str(unit.inputs["context_id"])
        context = ctx.tables.row("contexts", ContextRow, doc, context_id)
        recipe = self.recipes[name]
        writer = self.model_for(recipe.generator)
        made = step(ctx, self, tool="chaos-to-model", model=writer.label)
        memos: dict[str, Memo] = {}

        def generate(ask: Ask) -> Reply:
            model = self.model_for(ask.role or recipe.generator)
            asking = served(model)
            if asking not in memos:
                asked = made if model is writer else step(ctx, self, tool="chaos-to-model", model=model.label)
                memos[asking] = self._replies[asking].memo(ctx.tables, context.lineage.extend(asked))
            reply = memos[asking].reply(ask.request, ask.prompt_id)
            return Reply(generation_id=reply.id, content=reply.content, finish_reason=reply.finish_reason)

        spans = None if self.spans is None else self.spans.unit(ctx, self, context.lineage)
        partners = self.partners(ctx, recipe.source) if isinstance(recipe, BridgeRecipe) else None
        images = context_images(ctx, context, max_images=writer.max_images)
        candidates = produce(
            name, recipe, context, generate, self._verifier, spans=spans, partners=partners, images=images
        )
        rows: dict[TableName, list[ObjectRow]] = {
            "generations": [
                *(row for memo in memos.values() for row in memo.made),
                *(() if spans is None else spans.made),
            ]
        }
        texts = [candidate for candidate in candidates if isinstance(candidate, TextCandidate)]
        pairs = [candidate for candidate in candidates if isinstance(candidate, QaCandidate)]
        bridges = [candidate for candidate in candidates if isinstance(candidate, BridgeCandidate)]
        if texts:
            rows["synthetic_texts"] = [
                self._text(name, context, text, producer=key, made=made, writer=writer) for text in texts
            ]
        if pairs or bridges:
            blocks = blocks_of(ctx, context, [*pairs, *(bridge.pair for bridge in bridges)])
            rows["qa_pairs"] = [
                *(
                    pair_row(name, context, pair, producer=key, made=made, blocks=blocks, writer=writer)
                    for pair in pairs
                ),
                *(
                    self._bridge(
                        name, context, bridge, producer=key, made=made, blocks=blocks, writer=writer, ctx=ctx
                    )
                    for bridge in bridges
                ),
            ]
        return Output(
            rows=rows, heads=[HeadUpdate(entity="synthesis", key=unit.key, producer=key)], label=name
        )

    def close(self) -> None:
        for replies in self._replies.values():
            replies.close()
        if self.spans is not None:
            self.spans.close()

    def _unit(self, name: str, recipe: Recipe, context_id: str, doc: str) -> Unit:
        role = self.roles.get(recipe.generator)
        extra = {} if role is None else {"generator": digest_of(role.identity)}
        return recipe_unit(name, recipe, context_id, doc, **extra)

    def _text(  # noqa: PLR0913
        self,
        name: str,
        context: ContextRow,
        text: TextCandidate,
        *,
        producer: Digest,
        made: Step,
        writer: GeneratorConfig,
    ) -> SyntheticTextRow:
        return make_object(
            SyntheticTextRow,
            producer=producer,
            lineage=context.lineage.extend(made),
            recipe=name,
            kind=text.kind,
            context_id=context.id,
            doc_sha256=context.doc_sha256,
            sample=text.sample,
            facets=text.facets,
            text=text.text,
            language=text.language,
            language_score=text.language_score,
            quality=quality_signals(text.text),
            generator_model=writer.model,
            revision=writer.revision_label,
            prompt_id=text.prompt_id,
            seed=text.seed,
            generation_ids=text.generation_ids,
            finish_reason=text.finish_reason,
            checks=text.checks,
            accepted=text.accepted,
        )

    def _bridge(  # noqa: PLR0913
        self,
        name: str,
        context: ContextRow,
        bridge: BridgeCandidate,
        *,
        producer: Digest,
        made: Step,
        blocks: Mapping[str, BlockRow],
        writer: GeneratorConfig,
        ctx: StageContext,
    ) -> QaPairRow:
        partner = bridge.partner
        cited = [(context, bridge.pair.evidence, blocks)]
        if partner is not None and bridge.partner_evidence:
            asked = replace(bridge.pair, evidence=bridge.partner_evidence)
            cited.append((partner, bridge.partner_evidence, blocks_of(ctx, partner, [asked])))
        row = pair_row(name, context, bridge.pair, producer=producer, made=made, blocks=blocks, writer=writer)
        return make_object(
            QaPairRow,
            producer=producer,
            **{
                **row.model_dump(exclude={"id", "producer", "created_at", "lineage"}),
                "lineage": context.lineage.extend(made, sources=_evidence_sources(cited)),
                "partner_context_id": None if partner is None else partner.id,
                "partner_doc_sha256": None if partner is None else partner.doc_sha256,
                "partner_evidence": bridge.partner_evidence if partner is not None else None,
            },
        )


def pair_row(  # noqa: PLR0913
    name: str,
    context: ContextRow,
    pair: QaCandidate,
    *,
    producer: Digest,
    made: Step,
    blocks: Mapping[str, BlockRow],
    writer: GeneratorConfig,
) -> QaPairRow:
    return make_object(
        QaPairRow,
        producer=producer,
        lineage=context.lineage.extend(made, sources=_evidence_sources([(context, pair.evidence, blocks)])),
        recipe=name,
        context_id=context.id,
        doc_sha256=context.doc_sha256,
        sample=pair.sample,
        facets=pair.facets,
        question=pair.question,
        answer=pair.answer,
        short_answer=pair.short_answer,
        evidence=pair.evidence,
        language=pair.language,
        generator_model=writer.model,
        revision=writer.revision_label,
        prompt_id=pair.prompt_id,
        seed=pair.seed,
        generation_id=pair.generation_id,
        finish_reason=pair.finish_reason,
        checks=pair.checks,
        accepted=pair.accepted,
        rationale=pair.rationale,
    )


def recipe_unit(name: str, recipe: Recipe, context_id: str, doc: str, **extra: JSONValue) -> Unit:
    inputs: dict[str, JSONValue] = {
        "recipe": name,
        "context_id": context_id,
        "doc_sha256": doc,
        "prompt_version": PROMPT_VERSION[RecipeKind(recipe.kind)],
        "settings": digest_of(recipe.model_dump(mode="json", exclude={"share", "source", "generator"})),
        **extra,
    }
    return Unit(key=f"{name}:{context_id}", inputs=inputs)


def served(model: GeneratorConfig) -> str:
    return digest_of(model)


def blocks_of(ctx: StageContext, context: ContextRow, pairs: Sequence[QaCandidate]) -> dict[str, BlockRow]:
    wanted = {block for pair in pairs for block in _evidence_blocks(context, pair.evidence)}
    if not wanted:
        return {}
    listed = ", ".join(quote(block) for block in sorted(wanted))
    found = ctx.tables.rows(
        "blocks", BlockRow, filter=f"doc_sha256 = {quote(context.doc_sha256)} AND id IN ({listed})"
    )
    return {block.id: block for block in found}


def _evidence_blocks(context: ContextRow, evidence: Sequence[Evidence]) -> list[str]:
    ends = (*context.block_starts[1:], len(context.text))
    return [
        block
        for block, start, end in zip(context.block_ids, context.block_starts, ends, strict=True)
        if any(span.start < end and span.end > start for span in evidence)
    ]


def context_images(
    ctx: StageContext, context: ContextRow, *, max_images: int | None = None
) -> tuple[ImageAttachment, ...]:
    if not context.asset_ids:
        return ()
    rows = (
        ctx.sql()
        .execute(
            "select asset_sha256, mime_type, effective_rights from current_assets where doc_sha256 = ?",
            [context.doc_sha256],
        )
        .fetchall()
    )
    blocked = {str(sha) for sha, _, rights in rows if rights == "notAllowed"}
    mimes = {str(sha): str(mime) for sha, mime, rights in rows if rights != "notAllowed"}
    attachments: list[ImageAttachment] = []
    for sha in context.asset_ids:
        if max_images is not None and len(attachments) >= max_images:
            break
        if sha in blocked or not ctx.objects.exists(sha):
            continue
        attachments.append(
            ImageAttachment(
                sha256=sha,
                data=ctx.objects.read_bytes(sha),
                mime_type=mimes.get(sha, "image/png"),
            )
        )
    return tuple(attachments)


_context_images = context_images


def _evidence_sources(
    cited: Iterable[tuple[ContextRow, Sequence[Evidence], Mapping[str, BlockRow]]],
) -> tuple[SourceRef, ...] | None:
    found = [
        blocks[block]
        for context, evidence, blocks in cited
        for block in _evidence_blocks(context, evidence)
        if block in blocks
    ]
    return Lineage.merge(block.lineage for block in found).sources if found else None
