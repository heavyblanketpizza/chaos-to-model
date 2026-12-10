import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from chaos_to_model import minhash
from chaos_to_model.minhash import EMPTY, DisjointSet, bands_for, candidate_pairs, shingle_hashes, similarity
from tests.factories import signature

TEXT = "The quick brown fox jumps over the lazy dog, and the lazy dog sleeps on."


def test_shingles_are_unique_32_bit_values() -> None:
    hashes = shingle_hashes("abcdeabcde", 5)
    assert len(hashes) == len({"abcde", "bcdea", "cdeab", "deabc", "eabcd"}) == 5
    assert int(hashes.max()) < 1 << 32


def test_short_and_empty_texts() -> None:
    assert len(shingle_hashes("abc", 5)) == 1
    assert len(shingle_hashes("", 5)) == 0


def test_signature_is_deterministic_and_seeded() -> None:
    assert signature(TEXT) == signature(TEXT)
    assert signature(TEXT, seed=1) != signature(TEXT)
    assert len(signature(TEXT)) == 128
    assert all(0 <= value <= EMPTY for value in signature(TEXT))


def test_identical_texts_have_similarity_one() -> None:
    assert similarity(signature(TEXT), signature(TEXT)) == 1.0


def test_unrelated_texts_have_low_similarity() -> None:
    assert (
        similarity(signature(TEXT), signature("한국어 문장입니다. 데이터 합성은 문서에서 시작합니다.")) < 0.1
    )


def test_empty_text_signature_is_all_empty() -> None:
    assert signature("") == (EMPTY,) * 128


def _five_grams(text: str) -> set[str]:
    return {text[i : i + 5] for i in range(len(text) - 4)}


@settings(max_examples=25, deadline=None)
@given(st.integers(min_value=0, max_value=10_000), st.floats(min_value=0.0, max_value=1.0))
def test_estimate_tracks_true_jaccard(seed: int, overlap: float) -> None:
    rng = random.Random(seed)
    words = [f"w{rng.randrange(10**6)}" for _ in range(400)]
    shared = int(len(words) * overlap)
    a = " ".join(words[:shared] + [f"a{rng.randrange(10**6)}" for _ in range(200 - shared // 2)])
    b = " ".join(words[:shared] + [f"b{rng.randrange(10**6)}" for _ in range(200 - shared // 2)])
    grams_a, grams_b = _five_grams(a), _five_grams(b)
    truth = len(grams_a & grams_b) / len(grams_a | grams_b)
    assert abs(similarity(signature(a, 256), signature(b, 256)) - truth) < 0.15


def test_blocked_permutation_matches_unblocked(monkeypatch: pytest.MonkeyPatch) -> None:
    text = " ".join(f"token{i % 997}x{i}" for i in range(8_000))
    expected = signature(text)
    monkeypatch.setattr(minhash, "_PERMUTATION_BLOCK", 128)
    monkeypatch.setattr(minhash, "_SHINGLE_BLOCK", 1 << 20)
    assert signature(text) == expected


@pytest.mark.parametrize(("threshold", "expected"), [(0.8, (16, 8)), (0.9, (8, 16)), (0.5, (32, 4))])
def test_bands_for(threshold: float, expected: tuple[int, int]) -> None:
    bands, rows = bands_for(threshold, 128)
    assert (bands, rows) == expected
    assert (1 / bands) ** (1 / rows) <= threshold


def test_bands_for_a_threshold_below_every_midpoint() -> None:
    assert bands_for(0.0, 128) == (128, 1)


def test_candidate_pairs_pairs_bucket_members_with_first() -> None:
    signatures = {"c": (1, 2, 3, 4), "a": (1, 2, 9, 9), "b": (1, 2, 3, 4), "d": (7, 7, 7, 7)}
    assert candidate_pairs(signatures, bands=2, rows=2) == [("a", "b"), ("a", "c"), ("b", "c")]


def test_disjoint_set_groups() -> None:
    groups = DisjointSet(["e", "d", "c", "b", "a"])
    groups.union("d", "b")
    groups.union("b", "a")
    assert groups.find("d") == groups.find("a")
    assert groups.groups() == [["a", "b", "d"], ["c"], ["e"]]
