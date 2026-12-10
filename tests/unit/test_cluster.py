import random

import pytest

from chaos_to_model.minhash import shingle_hashes
from chaos_to_model.stages.cluster import cluster_documents, near_members, split_of
from tests.factories import signature

PROSE = " ".join(f"word{i} sentence{i % 7} clause{i % 11}" for i in range(400))
OTHER = " ".join(f"unrelated{i} token{i % 5}" for i in range(400))
NOISY = " ".join(word.upper() if i % 5 == 0 else word for i, word in enumerate(OTHER.split()))


def test_split_of_is_deterministic_and_proportional() -> None:
    splits = (("test", 0.2), ("train", 0.8))
    rng = random.Random(7)
    works = [f"{rng.getrandbits(256):064x}" for _ in range(10_000)]
    assigned = [split_of(work, 0, splits) for work in works]
    assert assigned == [split_of(work, 0, splits) for work in works]
    assert assigned.count("test") / len(works) == pytest.approx(0.2, abs=0.02)
    assert [split_of(work, 1, splits) for work in works] != assigned


@pytest.mark.parametrize(
    ("work", "expected"),
    [
        ("0" * 64, ["train", "train", "validation"]),
        ("f" * 64, ["train", "train", "validation"]),
        ("3b2a" * 16, ["validation", "test", "train"]),
        ("e5c1" * 16, ["train", "validation", "validation"]),
    ],
)
def test_split_of_keeps_the_splits_works_were_drawn_into(work: str, expected: list[str]) -> None:
    splits = (("test", 0.25), ("train", 0.5), ("validation", 0.25))
    assert [split_of(work, seed, splits) for seed in (0, 1, 331)] == expected


def test_cluster_links_exact_near_and_isbn() -> None:
    texts = {
        "a": PROSE,
        "a2": PROSE.replace("word7 ", "WORD-SEVEN ", 1),
        "a3": PROSE,
        "b": OTHER,
        "c": NOISY,
        "d": "x" * 200,
        "e": OTHER[: len(OTHER) // 4],
    }
    sketches = {doc: signature(text) for doc, text in texts.items()}
    shingles = {doc: len(shingle_hashes(text, 5)) for doc, text in texts.items()}
    digests = {doc: f"t-{doc}" for doc in texts} | {"a3": "t-a"}
    isbns: dict[str, tuple[str, ...]] = dict.fromkeys(("b", "c", "d", "e"), ("9783161484100",))
    groups, links = cluster_documents(sketches, digests, isbns, 0.8, shingles)
    assert groups.groups() == [["a", "a2", "a3"], ["b", "c", "e"], ["d"]]
    linked = {(link.doc_a, link.doc_b, link.reason) for link in links}
    assert linked == {("a", "a3", "exact"), ("a", "a2", "near"), ("b", "c", "isbn"), ("b", "e", "isbn")}
    near = next(link for link in links if link.reason == "near")
    assert 0.8 <= near.similarity < 1.0
    assert near_members(sketches, links) == {"a": 3, "a2": 3, "a3": 3, "b": 1, "c": 1, "d": 1, "e": 1}


def test_empty_texts_never_cluster() -> None:
    empty = signature("")
    groups, links = cluster_documents(
        {"e1": empty, "e2": empty}, {"e1": "t", "e2": "t"}, {}, 0.8, {"e1": 0, "e2": 0}
    )
    assert groups.groups() == [["e1"], ["e2"]]
    assert links == []


def test_mixed_signature_lengths_are_refused() -> None:
    with pytest.raises(ValueError, match="permutations"):
        cluster_documents({"a": (1, 2), "b": (1, 2, 3)}, {"a": "t1", "b": "t2"}, {}, 0.8, {})
