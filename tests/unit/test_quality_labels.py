import json

import pytest

from chaos_to_model.config import QualityConfig
from chaos_to_model.core.digest import digest_of
from chaos_to_model.stages.quality import QualityScoreStage, QualityStage
from chaos_to_model.synthesis.quality import (
    RUBRIC_ID,
    SCHEMA,
    SYSTEM,
    USER,
    classifier_metrics,
    held_out_documents,
    rating,
    rating_request,
)


def test_a_reply_gives_its_score_and_reason() -> None:
    assert rating(json.dumps({"reason": "A clear guide.", "score": 4}), "stop") == (4, "A clear guide.")
    assert rating('```json\n{"reason": "", "score": 0}\n```', "stop") == (0, None)


@pytest.mark.parametrize(
    ("content", "finish", "why"),
    [
        ('{"reason": "x", "score": 4}', "length", "did not finish (length)"),
        ('{"reason": "x", "score": 7}', "stop", "no score"),
        ("Four out of five.", "stop", "holds no JSON object"),
    ],
)
def test_a_reply_without_a_score_says_why(content: str, finish: str, why: str) -> None:
    score, reason = rating(content, finish)
    assert score is None
    assert reason is not None
    assert why in reason


def test_the_request_holds_the_passage_and_the_schema_at_temperature_zero() -> None:
    request = rating_request("토양 검정", 256)
    assert request.messages == (("system", SYSTEM), ("user", "Passage:\n토양 검정"))
    assert (request.schema, request.temperature, request.max_tokens) == (SCHEMA, 0.0, 256)
    assert digest_of({"system": SYSTEM, "user": USER, "schema": SCHEMA}) == RUBRIC_ID


def test_whole_documents_are_held_out_until_they_hold_a_tenth_of_the_labels() -> None:
    counts = {f"{index:02d}": 10 for index in range(20)}
    held = held_out_documents(counts, seed=0)
    assert sum(counts[doc] for doc in held) == 20, "20 of 200 labels, two documents"
    assert held != held_out_documents(counts, seed=1), "another seed holds out others"
    assert held_out_documents({"only": 50}, seed=0) == frozenset(), "a lone document is trained on"
    assert held_out_documents({"a": 1, "b": 99}, seed=0) in (frozenset({"a"}), frozenset({"b"}))


def test_metrics_measure_error_ranking_and_the_good_split() -> None:
    perfect = classifier_metrics([0, 1, 3, 5], [0.0, 1.0, 3.0, 5.0])
    assert (perfect.mae, perfect.pearson, perfect.spearman, perfect.f1) == (0.0, 1.0, 1.0, 1.0)
    found = classifier_metrics([1, 2, 3, 4], [2.6, 2.4, 3.0, 1.0])
    assert found.mae == 1.25
    assert found.spearman is not None
    assert found.spearman < 0
    assert (found.precision, found.recall) == (0.5, 0.5), "2.6 and 3.0 called good; 3 and 4 are"
    flat = classifier_metrics([3, 3, 3], [2.0, 3.0, 4.0])
    assert (flat.pearson, flat.spearman) == (None, None), "labels that do not vary rank nothing"
    none_good = classifier_metrics([0, 1], [0.0, 1.0])
    assert (none_good.precision, none_good.recall, none_good.f1) == (None, None, None)


def test_ties_share_their_rank() -> None:
    tied = classifier_metrics([1, 1, 2, 2], [1.0, 1.0, 2.0, 2.0])
    assert tied.spearman == 1.0


def test_the_signals_stage_is_what_it_was_before_d3_whatever_classifier_is_named() -> None:
    assert digest_of(QualityStage().config) == digest_of({}), "no chunk is annotated again"
    scored = QualityScoreStage(QualityConfig(classifier="edu-1"))
    assert digest_of(scored.config) == digest_of({"classifier": "edu-1"})
    assert QualityScoreStage(QualityConfig()).classifier is None


def test_a_classifier_name_is_lowercase_and_short() -> None:
    with pytest.raises(ValueError, match="pattern"):
        QualityConfig(classifier="Edu 1")
