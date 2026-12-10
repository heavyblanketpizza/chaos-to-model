import pytest

from chaos_to_model.adapters.quality_model import MAX_SCORE, MIN_SCORE, LinearScorer, fit, library
from chaos_to_model.store.rows import LinearFeatures

SMALL = LinearFeatures(n_features=1 << 12)
TEXTS = [
    "토양 검정은 해마다 봄에 하고, 산도와 양분을 확인한 뒤 비료를 준다.",
    "The orchard is pruned in late winter, before the buds swell, to open the canopy to light.",
    "목차 1 2 3 4 5 6",
    "asdf qwer zxcv",
]
SCORES = [5, 4, 1, 0]


def test_a_fit_repeats_to_the_byte_and_its_weights_read_back_score_the_same() -> None:
    scorer = fit(TEXTS, SCORES, SMALL, 0.1)
    assert scorer.to_bytes() == fit(TEXTS, SCORES, SMALL, 0.1).to_bytes()
    again = LinearScorer.from_bytes(scorer.to_bytes())
    assert again.score(TEXTS) == scorer.score(TEXTS)
    assert again.features == SMALL


def test_scores_keep_the_labels_order_and_the_rubrics_range() -> None:
    scores = fit(TEXTS * 5, SCORES * 5, SMALL, 0.1).score(TEXTS)
    assert scores == sorted(scores, reverse=True), "trained on them, it ranks them as their labels do"
    assert all(MIN_SCORE <= score <= MAX_SCORE for score in scores)
    assert fit(TEXTS, SCORES, SMALL, 1.0).score([]) == []


def test_other_bytes_are_refused() -> None:
    with pytest.raises(ValueError, match="no JSON header"):
        LinearScorer.from_bytes(b"\x80\x04 a pickle")
    with pytest.raises(ValueError, match=r"c2m\.linear/1"):
        LinearScorer.from_bytes(b'{"format": "other"}\n')
    weights = fit(TEXTS, SCORES, SMALL, 1.0).to_bytes()
    with pytest.raises(ValueError, match="do not match"):
        LinearScorer.from_bytes(weights[:-4])


def test_the_library_is_named_with_its_version() -> None:
    assert library().startswith("scikit-learn ")
