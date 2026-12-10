import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from chaos_to_model.adapters.figure_images import cut_figure
from chaos_to_model.adapters.generator import Generator, ImageAttachment
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.config import (
    ContrastiveAbstainRecipe,
    CrossModalBridgeRecipe,
    FigureToCodeRecipe,
    GeneratorConfig,
    InterleavedQaRecipe,
    LanguageConfig,
    VisualGroundRecipe,
    VisualSolveRecipe,
)
from chaos_to_model.store.rows import ContextRow, QaPairRow
from chaos_to_model.synthesis.checks import Verifier
from chaos_to_model.synthesis.judge import multimodal_judge_request, multimodal_verdict
from chaos_to_model.synthesis.recipes import Ask, QaCandidate, Reply, TextCandidate, produce
from chaos_to_model.synthesis.vet import visual_necessary_request, without_answer
from tests import factories, figures

pytestmark = pytest.mark.server

_PASSAGE = (
    "The regional orchard tracked monthly retail performance across the first four months of the season. "
    "Sales grew fastest in April, when the orchard opened its new stand near the highway."
)


def _teacher_config() -> GeneratorConfig:
    base_url = os.environ.get("C2M_TEST_TEACHER_URL")
    if not base_url:
        pytest.skip("C2M_TEST_TEACHER_URL is not set")
    model = os.environ.get("C2M_TEST_TEACHER_MODEL", "Qwen/Qwen4-35B-A3B-FP8")
    return GeneratorConfig(base_url=base_url, model=model, concurrency=2, timeout_s=180.0)


def _chart_context(tmp_path: Path) -> tuple[ImageAttachment, ContextRow]:
    pdf = figures.picture_book_pdf(tmp_path / "book.pdf")
    chart_crop = cut_figure(pdf, MediaType.PDF, 2, (70.0, 60.0, 520.0, 455.0), dpi=200, max_side=1024)
    chart = ImageAttachment(sha256=chart_crop.sha256, data=chart_crop.png, mime_type="image/png")
    context = factories.context_row(_PASSAGE).model_copy(
        update={"language": "en", "chars": len(_PASSAGE), "asset_ids": (chart.sha256,)}
    )
    return chart, context


def _append_log(tag: str, finish_reason: str | None, content: str) -> None:
    if out_path := os.environ.get("C2M_TEST_VLM_LOG"):
        entry = {"tag": tag, "finish_reason": str(finish_reason), "content": content}
        with Path(out_path).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")


def _live_generate(generator: Generator, tag: str) -> Callable[[Ask], Reply]:
    def generate(ask: Ask) -> Reply:
        reply = generator.complete(ask.request)
        _append_log(tag, reply.finish_reason, reply.content)
        return Reply(
            generation_id=hashlib.sha256(reply.content.encode()).hexdigest(),
            content=reply.content,
            finish_reason=reply.finish_reason,
        )

    return generate


@pytest.mark.parametrize(
    ("name", "recipe", "expected_count", "expected_type"),
    [
        ("interleaved_qa", InterleavedQaRecipe(samples=1, temperature=0.2), 1, QaCandidate),
        ("cross_modal_bridge", CrossModalBridgeRecipe(samples=1, temperature=0.2), 1, QaCandidate),
        ("visual_solve", VisualSolveRecipe(samples=1, temperature=0.2), 1, QaCandidate),
        ("figure_to_code", FigureToCodeRecipe(samples=1, temperature=0.2), 1, TextCandidate),
        ("visual_ground", VisualGroundRecipe(samples=1, temperature=0.2), 1, QaCandidate),
        ("contrastive_abstain", ContrastiveAbstainRecipe(samples=1, temperature=0.2), 2, QaCandidate),
    ],
    ids=lambda item: item if isinstance(item, str) else "",
)
def test_live_multimodal_recipe(
    tmp_path: Path,
    name: str,
    recipe: (
        InterleavedQaRecipe
        | CrossModalBridgeRecipe
        | VisualSolveRecipe
        | FigureToCodeRecipe
        | VisualGroundRecipe
        | ContrastiveAbstainRecipe
    ),
    expected_count: int,
    expected_type: type[QaCandidate | TextCandidate],
) -> None:
    cfg = _teacher_config()
    chart, context = _chart_context(tmp_path)
    verifier = Verifier(language=LanguageConfig(), regions=("US", "KR"))

    with Generator(cfg) as generator:
        candidates = produce(
            name, recipe, context, _live_generate(generator, name), verifier, images=(chart,)
        )

    assert len(candidates) == expected_count
    assert all(isinstance(c, expected_type) for c in candidates)
    assert all(c.accepted for c in candidates), [c.checks for c in candidates]


def test_live_multimodal_vet_and_judge(tmp_path: Path) -> None:
    cfg = _teacher_config()
    chart, context = _chart_context(tmp_path)
    april_pair: QaPairRow = factories.qa_pair_row(context.id).model_copy(
        update={
            "question": "According to the chart, exactly how many apples were sold in April?",
            "answer": "The chart shows 41 apples sold in April.",
            "short_answer": "41",
            "evidence": (),
        }
    )

    with Generator(cfg) as generator:
        blind_reply = generator.complete(visual_necessary_request(april_pair, _PASSAGE, max_tokens=64))
        _append_log("blind_vet", blind_reply.finish_reason, blind_reply.content)
        assert without_answer("visual_necessary", blind_reply.content, "41").passed, blind_reply.content

        judge_ok = generator.complete(multimodal_judge_request(april_pair, (chart,), max_tokens=512))
        _append_log("judge_ok", judge_ok.finish_reason, judge_ok.content)
        sup_ok, cor_ok = multimodal_verdict(judge_ok.content, judge_ok.finish_reason)
        assert sup_ok.passed, f"judge rejected grounded visual pair: {judge_ok.content}"
        assert cor_ok.passed, f"judge marked grounded visual pair incorrect: {judge_ok.content}"

        wrong_pair = april_pair.model_copy(
            update={"answer": "The chart shows 99 apples sold in April.", "short_answer": "99"}
        )
        judge_bad = generator.complete(multimodal_judge_request(wrong_pair, (chart,), max_tokens=512))
        _append_log("judge_bad", judge_bad.finish_reason, judge_bad.content)
        sup_bad, _ = multimodal_verdict(judge_bad.content, judge_bad.finish_reason)
        assert not sup_bad.passed, f"judge accepted hallucinated visual value 99: {judge_bad.content}"
