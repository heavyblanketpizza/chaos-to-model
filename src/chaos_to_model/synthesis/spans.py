import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from chaos_to_model.adapters.generator import ChatReply, ChatRequest
from chaos_to_model.adapters.spans import (
    Hhem,
    Span,
    hhem_request,
    lettucedetect_version,
    span_request,
    unsupported,
)
from chaos_to_model.config import CompletionIdentity, SecondOpinionConfig, SpansConfig
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.lineage import Lineage
from chaos_to_model.core.model import Frozen
from chaos_to_model.core.synthesis import SPANS
from chaos_to_model.pipeline.stage import Stage, StageContext
from chaos_to_model.stages.common import step
from chaos_to_model.store.rows import Check, Evidence, GenerationRow
from chaos_to_model.synthesis.memo import Memo, Replies

_DETAIL = 80
_SCORE_PROMPT_ID = digest_of({"second_opinion": ["premise", "hypothesis"]})

type CheckSpans = Callable[[str, Sequence[Evidence], str, str], Check | None]


class SpansPlan(Frozen):
    checker: CompletionIdentity
    prompt: str
    max_tokens: int
    languages: tuple[str, ...]
    second_opinion: SecondOpinionConfig | None


class Scores:
    def __init__(self, opinion: SecondOpinionConfig) -> None:
        self.model = opinion
        self._hhem = Hhem(opinion.model, opinion.revision)

    def complete(self, key: str, request: ChatRequest) -> ChatReply:  # noqa: ARG002
        (_, premise), (_, hypothesis) = request.messages
        score = self._hhem.score(premise, hypothesis)
        return ChatReply(
            content=json.dumps({"score": round(score, 6)}),
            reasoning=None,
            finish_reason="stop",
            prompt_tokens=None,
            completion_tokens=None,
        )


class SpanChecker:
    def __init__(self, config: SpansConfig) -> None:
        self.config = config
        self.plan = SpansPlan(
            checker=config.identity,
            prompt=f"lettucedetect {lettucedetect_version()}",
            max_tokens=config.max_tokens,
            languages=config.languages,
            second_opinion=config.second_opinion,
        )
        self.prompt_id = digest_of({"spans": self.plan.prompt})
        self._replies = Replies(config)
        opinion = config.second_opinion
        self._scores = None if opinion is None else Scores(opinion)

    def unit(self, ctx: StageContext, stage: Stage, lineage: Lineage) -> "UnitSpans":
        def made(model: str) -> Lineage:
            return lineage.extend(step(ctx, stage, tool="chaos-to-model", model=model))

        scores = self._scores
        return UnitSpans(
            checker=self,
            replies=self._replies.memo(ctx.tables, made(self.config.label)),
            scores=None if scores is None else Memo(scores, ctx.tables, made(scores.model.label)),
        )

    def close(self) -> None:
        self._replies.close()


@dataclass(frozen=True, slots=True)
class UnitSpans:
    checker: SpanChecker
    replies: Memo
    scores: Memo | None

    @property
    def made(self) -> list[GenerationRow]:
        return [*self.replies.made, *(() if self.scores is None else self.scores.made)]

    def __call__(  # noqa: PLR0911
        self, question: str, evidence: Sequence[Evidence], answer: str, language: str
    ) -> Check | None:
        config = self.checker.config
        if language not in config.languages:
            return None
        quotes = [cited.quote for cited in evidence]
        request = span_request(quotes, question, answer, language, config.max_tokens)
        reply = self.replies.reply(request, self.checker.prompt_id)
        if reply.finish_reason != "stop":
            return _failed(f"no answer: the reply did not finish ({reply.finish_reason})")
        try:
            found = unsupported(answer, reply.content)
        except ValueError as error:
            return _failed(f"no answer: {error}")
        if not found:
            return Check(name=SPANS, passed=True, detail=None)
        flagged = _flagged(found)
        opinion, scores = config.second_opinion, self.scores
        if opinion is None or scores is None or language not in opinion.languages:
            return _failed(flagged)
        stored = scores.reply(hhem_request("\n".join(quotes), answer), _SCORE_PROMPT_ID)
        score = float(json.loads(stored.content)["score"])
        if score >= opinion.threshold:
            return Check(name=SPANS, passed=True, detail=f"hhem {score:.2f} overrules; {flagged}"[:_DETAIL])
        return _failed(f"hhem {score:.2f}; {flagged}")


def _flagged(spans: Sequence[Span]) -> str:
    first = spans[0]
    more = f" (+{len(spans) - 1})" if len(spans) > 1 else ""
    return f"{first.category or 'unsupported'}{more}: {first.text.strip()}"


def _failed(detail: str) -> Check:
    return Check(name=SPANS, passed=False, detail=detail[:_DETAIL])
