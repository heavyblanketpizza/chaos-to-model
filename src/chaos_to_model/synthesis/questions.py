from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import partial
from typing import ClassVar

from chaos_to_model.config import (
    ExportProfile,
    GeneratorConfig,
    LanguageConfig,
    PiiConfig,
    QaRecipe,
    SpansConfig,
    questions_recipe,
)
from chaos_to_model.core.digest import Digest, digest_of
from chaos_to_model.core.model import Frozen
from chaos_to_model.export.select import select_documents
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from chaos_to_model.stages.common import serving, step
from chaos_to_model.store.rows import ContextRow, ObjectRow, TableName
from chaos_to_model.synthesis.checks import Verifier
from chaos_to_model.synthesis.memo import Replies
from chaos_to_model.synthesis.recipes import Ask, QaCandidate, Reply, produce
from chaos_to_model.synthesis.spans import SpanChecker, SpansPlan
from chaos_to_model.synthesis.synthesize import SynthesizeStage, blocks_of, pair_row, recipe_unit, served

ENTITY = "questions"
_CONTEXTS = (
    "select id, doc_sha256, policy from current_contexts "
    "where profile = ? and chars > 0 order by doc_sha256, context_no"
)


@dataclass(frozen=True, slots=True)
class Writer:
    profile: str
    recipe: QaRecipe
    model: GeneratorConfig
    splits: frozenset[str]
    control_work: str | None = None

    @property
    def name(self) -> str:
        return questions_recipe(self.profile)


class QuestionsPlan(Frozen):
    language: LanguageConfig
    pii: PiiConfig


class SpannedQuestionsPlan(QuestionsPlan):
    spans: SpansPlan


class QuestionsStage:
    name: ClassVar[str] = "questions"
    version: ClassVar[int] = 1
    fingerprint_keys: ClassVar[tuple[str, ...]] = SynthesizeStage.fingerprint_keys
    owns: ClassVar[tuple[str, ...]] = (ENTITY,)

    def __init__(  # noqa: PLR0913
        self,
        writers: Iterable[Writer],
        sources: Mapping[str, ExportProfile],
        *,
        language: LanguageConfig,
        pii: PiiConfig,
        spans: SpansConfig | None = None,
        control_works: Iterable[str] = (),
    ) -> None:
        self.writers = {writer.name: writer for writer in sorted(writers, key=lambda writer: writer.name)}
        self.sources = dict(sources)
        self.control_works = frozenset(control_works)
        self.spans = SpanChecker(spans) if spans is not None and spans.enabled else None
        plan = QuestionsPlan(language=language, pii=pii)
        self.config = (
            plan if self.spans is None else SpannedQuestionsPlan(**dict(plan), spans=self.spans.plan)
        )
        models = [writer.model for writer in self.writers.values()]
        self.executor = ExecutorSpec(
            kind="threads",
            workers=max((model.concurrency for model in models), default=1),
            session=partial(serving, self.used()),
        )
        self._verifier = Verifier(language=language, regions=pii.phone_regions)
        self._replies = {served(model): Replies(model) for model in models}

    def used(self) -> dict[str, GeneratorConfig]:
        return {f"exports.{writer.profile}.questions": writer.model for writer in self.writers.values()}

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        connection = ctx.sql()
        for name, writer in self.writers.items():
            profile = self.sources[writer.profile]
            policy = digest_of(profile.view)
            asked = {
                document.doc_sha256
                for document in select_documents(connection, profile).chosen
                if self._asks(writer, document.work_id, document.split)
            }
            for context_id, doc, cut in connection.execute(_CONTEXTS, [writer.profile]).fetchall():
                if cut == policy and doc in asked:
                    yield recipe_unit(
                        name, writer.recipe, context_id, doc, writer=digest_of(writer.model.identity)
                    )

    def _asks(self, writer: Writer, work_id: str, split: str) -> bool:
        if writer.control_work is not None:
            return work_id == writer.control_work
        return work_id not in self.control_works and split in writer.splits

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        name = str(unit.inputs["recipe"])
        doc, context_id = str(unit.inputs["doc_sha256"]), str(unit.inputs["context_id"])
        context = ctx.tables.row("contexts", ContextRow, doc, context_id)
        writer = self.writers[name]
        made = step(ctx, self, tool="chaos-to-model", model=writer.model.label)
        memo = self._replies[served(writer.model)].memo(ctx.tables, context.lineage.extend(made))

        def generate(ask: Ask) -> Reply:
            reply = memo.reply(ask.request, ask.prompt_id)
            return Reply(generation_id=reply.id, content=reply.content, finish_reason=reply.finish_reason)

        spans = None if self.spans is None else self.spans.unit(ctx, self, context.lineage)
        pairs = [
            candidate
            for candidate in produce(name, writer.recipe, context, generate, self._verifier, spans=spans)
            if isinstance(candidate, QaCandidate)
        ]
        rows: dict[TableName, list[ObjectRow]] = {
            "generations": [*memo.made, *(() if spans is None else spans.made)]
        }
        if pairs:
            blocks = blocks_of(ctx, context, pairs)
            rows["qa_pairs"] = [
                pair_row(name, context, pair, producer=key, made=made, blocks=blocks, writer=writer.model)
                for pair in pairs
            ]
        return Output(rows=rows, heads=[HeadUpdate(entity=ENTITY, key=unit.key, producer=key)], label=name)

    def close(self) -> None:
        for replies in self._replies.values():
            replies.close()
        if self.spans is not None:
            self.spans.close()
