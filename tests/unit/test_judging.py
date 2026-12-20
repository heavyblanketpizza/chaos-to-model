import json

from chaos_to_model.config import JudgeConfig
from chaos_to_model.core.judging import (
    CORRECT,
    CORRECTNESS,
    CRITERIA,
    SUPPORTED,
    Agreement,
    Gate,
    model_family,
)
from chaos_to_model.store.rows import Check, Evidence, QaPairRow
from chaos_to_model.synthesis.judge import (
    SCHEMA,
    judge_request,
    judge_requests,
    majority,
    stratified,
    verdict,
)
from tests import factories

GATE = Gate(
    min_labels=100, min_kappa=0.6, min_ac1=0.7, per_language_labels=50, min_specificity=0.7, min_negatives=20
)


def agreement(
    true_pass: int,
    false_pass: int,
    false_fail: int,
    true_fail: int,
    correct: tuple[int, int, int, int] | None = None,
) -> Agreement:
    cells = correct or (true_pass, false_pass, false_fail, true_fail)
    return Agreement(
        judge="judge@unpinned",
        judge_id="j" * 64,
        verdicts=1000,
        true_pass=true_pass,
        false_pass=false_pass,
        false_fail=false_fail,
        true_fail=true_fail,
        correct_true_pass=cells[0],
        correct_false_pass=cells[1],
        correct_false_fail=cells[2],
        correct_true_fail=cells[3],
    )


def test_kappa_discounts_the_agreement_chance_would_give() -> None:
    measured = agreement(40, 5, 10, 45)
    assert measured.labels == 100
    assert measured.kappa == 0.7
    assert agreement(25, 25, 25, 25).kappa == 0.0
    assert agreement(0, 50, 50, 0).kappa == -1.0


def test_kappa_is_undefined_without_labels_or_without_a_second_verdict_and_never_trusted() -> None:
    for unanimous in (agreement(0, 0, 0, 0), agreement(200, 0, 0, 0), agreement(0, 0, 0, 200)):
        assert unanimous.kappa is None
        assert not unanimous.trusted(min_labels=1, min_kappa=0.1)


def test_a_judge_is_trusted_at_enough_labels_and_enough_kappa() -> None:
    measured = agreement(40, 5, 10, 45)
    assert measured.trusted(min_labels=100, min_kappa=0.7)
    assert not measured.trusted(min_labels=101, min_kappa=0.7)
    assert not measured.trusted(min_labels=100, min_kappa=0.71)


def test_the_judge_reads_the_rubric_then_the_pair_with_its_evidence_numbered() -> None:
    pair = factories.qa_pair_row()
    request = judge_request(pair, max_tokens=512)
    (system_role, system), (user_role, user) = request.messages
    assert (system_role, user_role) == ("system", "user")
    assert all(criterion in system for criterion in CRITERIA)
    assert CORRECTNESS in system, "the second label set's criterion is asked too"
    assert f"Question: {pair.question}" in user
    assert "Evidence:\n1. The press in town 12 printed 36 pamphlets that week." in user
    assert "Short answer: 36 pamphlets" in user
    assert (request.schema, request.temperature, request.seed, request.max_tokens) == (SCHEMA, 0.0, 0, 512)
    unanswered = judge_request(pair.model_copy(update={"short_answer": None}), max_tokens=512)
    assert unanswered.messages[1][1].endswith("Short answer: (none)")


def test_a_verdict_is_read_from_the_reply_and_a_reply_without_one_fails() -> None:
    reply = {"reason": "Quote 1 states it.", "correct": True, "supported": True}
    supported, correct = verdict(json.dumps(reply), "stop")
    assert (supported.name, supported.passed, supported.detail) == (SUPPORTED, True, "Quote 1 states it.")
    assert (correct.name, correct.passed, correct.detail) == (CORRECT, True, None)
    fenced = verdict(
        '```json\n{"reason": "It adds a date.", "correct": true, "supported": false}\n```', "stop"
    )
    assert [(found.passed, found.detail) for found in fenced] == [(False, "It adds a date."), (True, None)]
    for content, finish in (
        ('{"reason": "The ev', "length"),
        ("Supported.", "stop"),
        ('{"reason": "x"}', "stop"),
        ('{"reason": "x", "supported": true}', "stop"),
    ):
        for failed in verdict(content, finish):
            assert not failed.passed
            assert (failed.detail or "").startswith("no verdict"), failed


def test_pabak_ac1_and_prevalence_beside_kappa() -> None:
    balanced = agreement(40, 5, 10, 45)
    assert (balanced.prevalence, balanced.pabak, balanced.ac1) == (0.5, 0.7, 0.700748)
    assert not balanced.skewed
    assert not balanced.agrees(min_kappa=0.71, min_ac1=0.7), "AC1 decides only under skew"
    empty = agreement(0, 0, 0, 0)
    assert (empty.prevalence, empty.pabak, empty.ac1) == (None, None, None)


def test_under_skew_ac1_trusts_a_judge_kappa_would_not() -> None:
    skewed = agreement(93, 3, 2, 2)
    assert skewed.skewed
    assert skewed.kappa == 0.418605
    assert skewed.ac1 == 0.945298
    assert not skewed.trusted(min_labels=100, min_kappa=0.6)
    assert skewed.trusted(min_labels=100, min_kappa=0.6, min_ac1=0.7)
    assert not skewed.trusted(min_labels=100, min_kappa=0.6, min_ac1=0.95)
    assert agreement(2, 2, 3, 93).skewed, "skew either way: 5 % supported"


def test_a_judge_that_passes_everything_is_never_trusted_whatever_its_ac1() -> None:
    always = agreement(95, 5, 0, 0)
    assert (always.kappa, always.ac1) == (0.0, 0.947438)
    assert not always.decisive
    assert not always.trusted(min_labels=1, min_kappa=0.6, min_ac1=0.7)
    for unanimous in (agreement(200, 0, 0, 0), agreement(0, 0, 0, 200)):
        assert not unanimous.trusted(min_labels=1, min_kappa=0.1, min_ac1=0.1)


def test_correctness_is_measured_on_its_own_labels() -> None:
    measured = agreement(40, 5, 10, 45, correct=(80, 2, 3, 5))
    assert measured.correctness.labels == 90
    assert measured.correctness.kappa == 0.636511
    assert (measured.correctness.judge_id, measured.correctness.language) == (measured.judge_id, None)
    assert agreement(40, 5, 10, 45, correct=(0, 0, 0, 0)).correctness.kappa is None


def test_p_first_counts_the_order_votes_the_evidences_own_order_won() -> None:
    def leaning(ordered: int, first_only: int, second_only: int) -> Agreement:
        return agreement(40, 5, 10, 45).model_copy(
            update={"ordered": ordered, "first_only": first_only, "second_only": second_only}
        )

    assert (leaning(0, 0, 0).p_first, leaning(0, 0, 0).position_bias) == (None, None)
    assert leaning(100, 0, 0).p_first == 0.5, "orders that never sway the judge sit at one half"
    assert leaning(100, 15, 15).p_first == 0.5, "nor do orders swaying it both ways alike"
    assert (leaning(100, 30, 6).p_first, leaning(100, 30, 6).position_bias) == (0.62, 0.12)
    assert leaning(100, 6, 30).p_first == 0.38
    assert leaning(10, 10, 0).p_first == 1.0


def test_specificity_is_the_share_of_the_pairs_you_reject_that_the_judge_rejects_too() -> None:
    measured = agreement(40, 5, 10, 45)
    assert (measured.negatives, measured.specificity) == (50, 0.9)
    assert (agreement(10, 0, 2, 0).negatives, agreement(10, 0, 2, 0).specificity) == (0, None)


def test_under_skew_a_judge_that_passes_most_pairs_you_reject_is_not_trusted_however_high_its_ac1() -> None:
    lax = agreement(171, 14, 9, 6)
    assert lax.skewed
    assert lax.decisive
    assert (lax.kappa, lax.ac1) == (0.28125, 0.863146)
    assert lax.specificity == 0.3
    assert lax.trusted(min_labels=200, min_kappa=0.6, min_ac1=0.7), "the gate before the floor trusted it"
    assert not lax.trusted(min_labels=200, min_kappa=0.6, min_ac1=0.7, min_specificity=0.7)
    strict = agreement(171, 6, 9, 14)
    assert strict.specificity == 0.7
    assert strict.trusted(min_labels=200, min_kappa=0.6, min_ac1=0.7, min_specificity=0.7, min_negatives=20)
    assert not strict.trusted(
        min_labels=200, min_kappa=0.6, min_ac1=0.7, min_specificity=0.7, min_negatives=21
    ), "too few pairs you reject to measure it on"


def test_the_specificity_floor_holds_against_kappa_too_and_zero_turns_it_off() -> None:
    lenient = agreement(48, 17, 2, 33)
    assert not lenient.skewed
    assert lenient.kappa == 0.62
    assert lenient.trusted(min_labels=100, min_kappa=0.6)
    assert not lenient.trusted(min_labels=100, min_kappa=0.6, min_specificity=0.7)
    assert lenient.trusted(min_labels=100, min_kappa=0.6, min_specificity=0.0)


def test_the_gate_trusts_a_judge_per_language_once_it_has_enough_labels_in_all() -> None:
    gate = GATE.model_copy(update={"min_negatives": 0})
    english = agreement(25, 2, 3, 30).model_copy(update={"language": "en"})
    korean = agreement(20, 6, 6, 8).model_copy(update={"language": "ko"})
    pooled = agreement(45, 8, 9, 38)
    assert gate.languages(pooled, (english, korean)) == ("en",)
    assert gate.languages(pooled, (korean.model_copy(update={"true_pass": 30, "true_fail": 18}),)) == ()
    short = gate.model_copy(update={"min_labels": 101})
    assert short.languages(pooled, (english, korean)) == (), "too few labels in all"
    assert gate.model_copy(update={"per_language_labels": 61}).languages(pooled, (english,)) == ()


def test_the_gate_needs_enough_pairs_you_reject_in_each_language() -> None:
    english = agreement(25, 2, 3, 30).model_copy(update={"language": "en"})
    korean = agreement(45, 1, 1, 13).model_copy(update={"language": "ko"})
    pooled = agreement(70, 3, 4, 43)
    assert GATE.languages(pooled, (english, korean)) == ("en",)
    assert GATE.model_copy(update={"min_negatives": 10}).languages(pooled, (english, korean)) == ("en", "ko")


def test_the_default_gate_has_the_specificity_floor() -> None:
    gate = JudgeConfig().gate
    assert (gate.min_specificity, gate.min_negatives) == (0.7, 20)


def test_the_gate_needs_both_label_sets_and_no_lean_towards_an_evidence_order() -> None:
    english = agreement(25, 2, 3, 30).model_copy(update={"language": "en"})
    pooled = agreement(45, 8, 9, 38)
    assert GATE.languages(pooled, (english,)) == ("en",)
    unlabelled = agreement(25, 2, 3, 30, correct=(0, 0, 0, 0)).model_copy(update={"language": "en"})
    assert GATE.languages(pooled, (unlabelled,)) == (), "no correctness labels in the language"
    assert GATE.languages(agreement(45, 8, 9, 38, correct=(40, 5, 5, 40)), (english,)) == (), "nor in all"
    wrong = agreement(25, 2, 3, 30, correct=(20, 10, 10, 20)).model_copy(update={"language": "en"})
    assert GATE.languages(pooled, (wrong,)) == (), "kappa 0.33 on correctness"
    order = {"ordered": 40, "first_only": 10, "second_only": 2}
    assert GATE.languages(pooled, (english.model_copy(update=order),)) == ("en",)
    order["first_only"] = 11
    assert GATE.languages(pooled, (english.model_copy(update=order),)) == (), "P(first) 0.6125"
    lenient = GATE.model_copy(update={"max_position_bias": 0.5})
    assert lenient.languages(pooled, (english.model_copy(update=order),)) == ("en",)


def test_the_specificity_floor_holds_on_support_whose_verdicts_filter_not_on_correctness() -> None:
    gate = JudgeConfig().gate
    english = agreement(25, 2, 3, 30, correct=(80, 6, 1, 3)).model_copy(update={"language": "en"})
    assert (english.correctness.specificity, english.correctness.negatives) == (0.333333, 9)
    assert english.correctness.trusted(min_labels=50, min_kappa=0.6, min_ac1=0.7)
    assert gate.languages(agreement(140, 8, 14, 38), (english,)) == ("en",)


def test_a_models_family_is_read_from_its_name() -> None:
    assert model_family("mlx-community/Qwen3.8-27B-4bit") == model_family("Qwen/Qwen3-4B") == "qwen"
    assert model_family("mlx-community/gemma-4-26B-A4B-it-qat-4bit") == "gemma"
    assert model_family("mistralai/Ministral-3-3B-Instruct-2512") == "mistral"
    assert model_family("LGAI-EXAONE/EXAONE-4.0-32B") == "exaone"
    assert model_family("microsoft/Phi-4-mini-instruct") == "phi"
    assert model_family("acme/graphite-7b") is None
    assert model_family("acme/sapphire-7b") is None, "no family's name hides in another word"


def test_three_votes_put_the_evidence_both_ways_and_sample_once() -> None:
    first, second = "The press printed 36 pamphlets.", "It printed them that week."
    evidence = (Evidence(quote=first, start=0, end=31), Evidence(quote=second, start=32, end=58))
    pair = factories.qa_pair_row().model_copy(update={"evidence": evidence})
    requests = judge_requests(pair, max_tokens=512)
    assert [request.temperature for request in requests] == [0.0, 0.0, 0.7]
    in_order, reversed_, sampled = (request.messages[1][1] for request in requests)
    assert f"1. {first}\n2. {second}" in in_order
    assert f"1. {second}\n2. {first}" in reversed_
    assert sampled == in_order
    assert requests[0] == judge_request(pair, max_tokens=512)


def test_a_bridge_is_judged_by_the_quotes_of_both_its_passages() -> None:
    partner = (Evidence(quote="Readers argued about pamphlet 7 for days.", start=0, end=41),)
    update = {"partner_context_id": "y" * 64, "partner_evidence": partner}
    pair = factories.qa_pair_row().model_copy(update=update)
    user = judge_request(pair, max_tokens=512).messages[1][1]
    assert (
        "Evidence:\n1. The press in town 12 printed 36 pamphlets that week.\n"
        "2. Readers argued about pamphlet 7 for days." in user
    )


def test_a_verdict_is_the_majority_of_its_votes_with_the_first_agreeing_reason() -> None:
    yes, no = (Check(name=SUPPORTED, passed=passed, detail=str(passed)) for passed in (True, False))
    other_yes = yes.model_copy(update={"detail": "also"})
    assert majority((no, yes, other_yes)) == yes
    assert majority((yes, no, no.model_copy(update={"detail": "later"}))) == no
    assert majority((yes, yes, yes)) == yes
    right = Check(name=CORRECT, passed=True, detail=None)
    assert majority((right, right.model_copy(update={"passed": False}), right)) == right, "named as voted"


def test_the_calibration_queue_keeps_the_languages_labels_level() -> None:
    def pair(number: int, language: str) -> QaPairRow:
        return factories.qa_pair_row().model_copy(update={"id": f"{number:064}", "language": language})

    pairs = [pair(1, "en"), pair(2, "en"), pair(3, "en"), pair(4, "ko"), pair(5, "ko"), pair(6, "ja")]
    order = [(found.id[-1], found.language) for found in stratified(pairs, {"en": 1})]
    assert order == [("6", "ja"), ("4", "ko"), ("1", "en"), ("5", "ko"), ("2", "en"), ("3", "en")]
    assert stratified([], {"en": 3}) == []


def test_the_calibration_queue_puts_qualifying_languages_ahead_of_tail_languages() -> None:
    def pair(number: int, language: str) -> QaPairRow:
        return factories.qa_pair_row().model_copy(update={"id": f"{number:064}", "language": language})

    pairs = [
        pair(1, "en"),
        pair(2, "en"),
        pair(3, "en"),
        pair(4, "ko"),
        pair(5, "ko"),
        pair(6, "ko"),
        pair(7, "fr"),
        pair(8, "fr"),
        pair(9, "und"),
        pair(10, "id"),
        pair(11, "ja"),
    ]
    ordered = stratified(pairs, {"en": 1, "fr": 1, "ja": 1}, min_per_language=3)
    got = [(int(found.id), found.language) for found in ordered]
    assert got == [
        (4, "ko"),
        (1, "en"),
        (7, "fr"),
        (5, "ko"),
        (2, "en"),
        (8, "fr"),
        (6, "ko"),
        (3, "en"),
        (10, "id"),
        (9, "und"),
        (11, "ja"),
    ]
    for language in ("en", "ko", "fr", "und", "id", "ja"):
        expected_ids = [found.id for found in pairs if found.language == language]
        actual_ids = [found.id for found in ordered if found.language == language]
        assert actual_ids == expected_ids, "within-language order is preserved"
    assert [found.language for found in stratified(pairs, {}, min_per_language=10)][:6] == [
        "en",
        "fr",
        "id",
        "ja",
        "ko",
        "und",
    ], "when no language reaches the threshold, all languages still interleave evenly"
