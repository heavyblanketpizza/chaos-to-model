from dataclasses import replace

from chaos_to_model.adapters.generator import ImageAttachment
from chaos_to_model.config import GeneratorConfig, VetConfig
from chaos_to_model.core.synthesis import SetKind
from chaos_to_model.export.scoring import contains
from chaos_to_model.export.sets import (
    BBOX_SYSTEM,
    CLOSED_SYSTEM,
    MULTIMODAL_SYSTEM,
    RL_BBOX_INSTRUCTION,
    RL_INSTRUCTION,
    RL_MULTIMODAL_INSTRUCTION,
    SYSTEM,
    PairFacts,
    without_sentences,
)
from chaos_to_model.store.rows import Evidence
from chaos_to_model.synthesis.vet import (
    PROMPT_IDS,
    VetStage,
    _prompt_id,  # pyright: ignore[reportPrivateUsage]
    _skip_check,  # pyright: ignore[reportPrivateUsage]
    closed_request,
    difficulty_band_requests,
    prose_necessary_request,
    remainder_request,
    visual_necessary_request,
    without_answer,
)
from tests import factories
from tests.unit.test_sets import NEVER, OTHER, PASSAGE, QUOTE, built, facts, variants

EVIDENCE = (Evidence(quote=QUOTE, start=0, end=len(QUOTE)),)


def vetted(number: int, found: dict[str, bool], **fact: str) -> PairFacts:
    made = facts(number, **fact)
    pair = made.pair.model_copy(update={"question": f"{made.pair.question} (copy {number})"})
    return replace(made, pair=pair, vetted=found)


def test_a_sentence_any_span_overlaps_is_taken_out_and_the_rest_kept_in_order() -> None:
    text = "One fact. Two facts here! 세 번째 문장입니다。 Four."
    assert without_sentences(text, [(10, 14)]) == "One fact. 세 번째 문장입니다。 Four."
    assert without_sentences(text, [(5, 12)]) == "세 번째 문장입니다。 Four.", (
        "a span across a boundary takes both"
    )
    assert without_sentences(text, []) == text
    assert without_sentences(text, [(0, len(text))]) == ""


def test_answerable_without_asks_the_closed_book_question_with_the_title_and_no_passage() -> None:
    pair = factories.qa_pair_row()
    request = closed_request(pair.question, "The Pamphlets of Town 12", max_tokens=64)
    (system_role, system), (_, user) = request.messages
    assert (system_role, system) == ("system", CLOSED_SYSTEM)
    assert "Work: The Pamphlets of Town 12" in user
    assert pair.question in user
    assert "36 pamphlets" not in user
    assert (request.temperature, request.max_tokens, request.schema) == (0.0, 64, None)


def test_necessary_asks_the_rl_task_of_the_passage_less_its_evidence() -> None:
    pair = factories.qa_pair_row().model_copy(update={"evidence": EVIDENCE})
    request = remainder_request(pair, PASSAGE, max_tokens=64)
    assert request is not None
    (_, system), (_, user) = request.messages
    assert system == SYSTEM
    assert QUOTE not in user
    assert "Readers argued about pamphlet 7 for days." in user
    assert user.endswith(RL_INSTRUCTION)
    assert remainder_request(pair, QUOTE, max_tokens=64) is None, "nothing is left to answer from"


def test_a_check_passes_when_the_reply_does_not_give_the_short_answer() -> None:
    gave = without_answer("answerable_without", "36 pamphlets.", "36 pamphlets")
    assert (gave.name, gave.passed, gave.detail) == ("answerable_without", False, "36 pamphlets.")
    other = without_answer("necessary", "  Twelve.  ", "36 pamphlets")
    assert (other.passed, other.detail) == (True, "Twelve.")
    assert without_answer("necessary", "", "36 pamphlets").detail is None
    copied = PASSAGE * 3
    assert contains(copied, "36 pamphlets") == 0.0, "a copy of the passage holds it but does not answer"
    assert without_answer("necessary", copied, "36 pamphlets").passed


def test_a_trivial_or_unnecessary_training_pair_keeps_its_sft_rows_but_no_rl_task() -> None:
    trivial = vetted(1, {"answerable_without": False, "necessary": True})
    unnecessary = vetted(2, {"necessary": False}, work="w2")
    clean = vetted(3, {"answerable_without": True, "necessary": True}, work="w3")
    sets = built([trivial, unnecessary, clean], NEVER)
    assert variants(sets) == {"answer": 3, "short": 3, "exact": 1}
    [task] = sets.rows[SetKind.RL]
    assert task.meta.qa_ids == (clean.pair.id,)
    assert (task.meta.trivial, task.meta.necessary) == (False, True)
    assert sets.vetting == {"vetted": 3, "trivial": 1, "unnecessary": 1, "rl_trivial": 1, "rl_unnecessary": 1}
    by_pair = {row.meta.qa_ids[0]: row.meta for row in sets.rows[SetKind.SFT] if row.meta.variant == "answer"}
    assert (by_pair[trivial.pair.id].trivial, by_pair[unnecessary.pair.id].necessary) == (True, False)
    assert by_pair[unnecessary.pair.id].trivial is None, "not asked"


def test_a_held_out_pair_keeps_its_rl_task_whatever_the_generator_found() -> None:
    held_out = vetted(1, {"answerable_without": False, "necessary": False}, split="validation")
    sets = built([held_out], NEVER)
    [task] = sets.rows[SetKind.RL]
    assert (task.meta.trivial, task.meta.necessary) == (True, False)
    assert "rl_trivial" not in sets.vetting


def test_an_unnecessary_pair_gets_no_preference_pair_but_keeps_its_abstention() -> None:
    unnecessary = vetted(1, {"necessary": False})
    sets = built([unnecessary, facts(2, OTHER, work="w2")])
    own = [row for rows in sets.rows.values() for row in rows if row.meta.qa_ids == (unnecessary.pair.id,)]
    assert {row.meta.variant for row in own} == {"answer", "short", "abstain"}
    assert sets.vetting["preference_unnecessary"] == 2


def test_an_unvetted_pair_is_built_as_before() -> None:
    sets = built([facts(1)], NEVER)
    assert variants(sets) == {"answer": 1, "short": 1, "exact": 1}
    assert not sets.vetting
    assert all(
        row.meta.trivial is None and row.meta.necessary is None for rows in sets.rows.values() for row in rows
    )


def test_bbox_iou_vet_requests_use_bounding_box_prompt() -> None:
    pair = factories.qa_pair_row().model_copy(
        update={
            "question": "Locate the scale bar in image 1.",
            "short_answer": "[0.1000, 0.8500, 0.4000, 0.9500]",
        }
    )
    img = ImageAttachment(sha256="a" * 64, data=b"png", mime_type="image/png")

    vis = visual_necessary_request(pair, PASSAGE, max_tokens=64, verifier_type="bbox_iou")
    assert vis.messages[0] == ("system", BBOX_SYSTEM)
    assert vis.messages[1][1].endswith(RL_BBOX_INSTRUCTION)
    assert RL_INSTRUCTION not in vis.messages[1][1]

    prose = prose_necessary_request(pair, (img,), max_tokens=64, verifier_type="bbox_iou")
    assert prose is not None
    assert prose.messages[0] == ("system", BBOX_SYSTEM)
    assert prose.messages[1][1].endswith(RL_BBOX_INSTRUCTION)

    band = difficulty_band_requests(
        pair, PASSAGE, max_tokens=64, images=(img,), verifier_type="bbox_iou", rollouts=2
    )
    assert len(band) == 2
    assert all(req.messages[0] == ("system", BBOX_SYSTEM) for req in band)
    assert all(req.messages[1][1].endswith(RL_BBOX_INSTRUCTION) for req in band)


def test_multimodal_vet_requests_use_multimodal_prompts_and_distinct_prompt_ids() -> None:
    pair = factories.qa_pair_row()
    img = ImageAttachment(sha256="a" * 64, data=b"png", mime_type="image/png")

    vis = visual_necessary_request(pair, PASSAGE, max_tokens=64)
    assert vis.messages[0] == ("system", MULTIMODAL_SYSTEM)
    assert vis.messages[1][1].endswith(RL_MULTIMODAL_INSTRUCTION)

    prose = prose_necessary_request(pair, (img,), max_tokens=64)
    assert prose is not None
    assert prose.messages[0] == ("system", MULTIMODAL_SYSTEM)
    assert prose.messages[1][1].endswith(RL_MULTIMODAL_INSTRUCTION)

    mm_band = difficulty_band_requests(pair, PASSAGE, max_tokens=64, images=(img,), rollouts=2)
    assert all(req.messages[0] == ("system", MULTIMODAL_SYSTEM) for req in mm_band)
    assert all(req.messages[1][1].endswith(RL_MULTIMODAL_INSTRUCTION) for req in mm_band)

    mm_bridge = difficulty_band_requests(
        pair, PASSAGE, max_tokens=64, images=(img,), partner_passage=OTHER, rollouts=1
    )
    assert mm_bridge[0].messages[0] == ("system", MULTIMODAL_SYSTEM)
    assert mm_bridge[0].messages[1][1].endswith(RL_MULTIMODAL_INSTRUCTION)

    text_band = difficulty_band_requests(pair, PASSAGE, max_tokens=64, rollouts=1)
    assert text_band[0].messages[0] == ("system", SYSTEM)
    assert text_band[0].messages[1][1].endswith(RL_INSTRUCTION)

    text_bridge = difficulty_band_requests(pair, PASSAGE, max_tokens=64, partner_passage=OTHER, rollouts=1)
    assert text_bridge[0].messages[0] == ("system", SYSTEM)
    assert text_bridge[0].messages[1][1].endswith(RL_INSTRUCTION)

    assert _prompt_id("difficulty_band", multimodal=False) == PROMPT_IDS["difficulty_band"]
    mm_band_id = _prompt_id("difficulty_band", multimodal=True)
    bbox_band_id = _prompt_id("difficulty_band", "bbox_iou", multimodal=True)
    assert len({PROMPT_IDS["difficulty_band"], mm_band_id, bbox_band_id}) == 3
    assert _prompt_id("visual_necessary") == PROMPT_IDS["visual_necessary"]
    assert _prompt_id("visual_necessary", "bbox_iou") != PROMPT_IDS["visual_necessary"]
    assert _prompt_id("prose_necessary") == PROMPT_IDS["prose_necessary"]
    assert _prompt_id("prose_necessary", "bbox_iou") != PROMPT_IDS["prose_necessary"]
    assert _prompt_id("necessary") == PROMPT_IDS["necessary"]
    assert _prompt_id("answerable_without") == PROMPT_IDS["answerable_without"]


def test_skip_check_skips_necessary_when_evidence_is_empty() -> None:
    assert _skip_check("necessary", title="T", bridge=False, has_assets=True, has_evidence=False)
    assert not _skip_check("necessary", title="T", bridge=False, has_assets=True, has_evidence=True)
    assert _skip_check("necessary", title="T", bridge=True, has_assets=False, has_evidence=True)
    assert not _skip_check("necessary", title="T", bridge=False, has_assets=False)


def test_skip_check_scopes_visual_and_prose_necessary_by_recipe_modality() -> None:
    for text_recipe in ("qa", "bridge", "solve"):
        assert _skip_check(
            "visual_necessary", title="T", bridge=text_recipe == "bridge", has_assets=True, recipe=text_recipe
        )
        assert _skip_check(
            "prose_necessary", title="T", bridge=text_recipe == "bridge", has_assets=True, recipe=text_recipe
        )
    for visual_recipe in ("interleaved_qa", "visual_solve", "visual_ground", "contrastive_abstain"):
        assert not _skip_check(
            "visual_necessary",
            title="T",
            bridge=False,
            has_assets=True,
            recipe=visual_recipe,
            multimodal_kind=visual_recipe,
        )
        assert _skip_check(
            "visual_necessary",
            title="T",
            bridge=False,
            has_assets=False,
            recipe=visual_recipe,
            multimodal_kind=visual_recipe,
        )
        assert _skip_check(
            "prose_necessary",
            title="T",
            bridge=False,
            has_assets=True,
            recipe=visual_recipe,
            multimodal_kind=visual_recipe,
        )
    assert not _skip_check(
        "visual_necessary",
        title="T",
        bridge=False,
        has_assets=True,
        recipe="custom_bridge",
        multimodal_kind="cross_modal_bridge",
    )
    assert not _skip_check(
        "prose_necessary",
        title="T",
        bridge=False,
        has_assets=True,
        recipe="custom_bridge",
        multimodal_kind="cross_modal_bridge",
    )
    assert not _skip_check(
        "prose_necessary",
        title="T",
        bridge=False,
        has_assets=True,
        recipe="cross_modal_bridge",
    )


def test_vet_stage_routes_image_checks_to_deep_role_and_tracks_used_models() -> None:
    bulk = GeneratorConfig(model="stub/bulk", base_url="http://127.0.0.1:8080/v1")
    deep = GeneratorConfig(model="stub/deep-vlm", base_url="http://127.0.0.1:8081/v1")

    # Backward-compatible default (roles=None) keeps {"generator": bulk}
    legacy = VetStage(bulk, VetConfig(checks=("answerable_without", "visual_necessary")))
    assert legacy.used() == {"generator": bulk}
    assert legacy.model_for_check("visual_necessary", has_images=True) == bulk
    legacy.close()

    # Text-only checks with roles configured do not require deep
    text_only = VetStage(
        bulk, VetConfig(checks=("answerable_without", "necessary")), roles={"bulk": bulk, "deep": deep}
    )
    assert text_only.used() == {"generators.bulk": bulk}
    assert text_only.model_for_check("answerable_without", has_images=False) == bulk
    assert text_only.model_for_check("necessary", has_images=True) == bulk
    text_only.close()

    # Mixed checks route vision checks and image-bearing difficulty_band to deep, text checks to bulk
    mixed = VetStage(
        bulk,
        VetConfig(checks=("answerable_without", "visual_necessary", "prose_necessary", "difficulty_band")),
        roles={"bulk": bulk, "deep": deep},
    )
    assert mixed.used() == {"generators.bulk": bulk, "generators.deep": deep}
    assert mixed.model_for_check("answerable_without", has_images=True) == bulk
    assert mixed.model_for_check("visual_necessary", has_images=True) == deep
    assert mixed.model_for_check("prose_necessary", has_images=True) == deep
    assert mixed.model_for_check("difficulty_band", has_images=True) == deep
    assert mixed.model_for_check("difficulty_band", has_images=False) == bulk
    mixed.close()

    # Vision-only checks with deep configured only require deep
    vision_only = VetStage(
        bulk,
        VetConfig(checks=("visual_necessary", "prose_necessary")),
        roles={"bulk": bulk, "deep": deep},
    )
    assert vision_only.used() == {"generators.deep": deep}
    vision_only.close()
