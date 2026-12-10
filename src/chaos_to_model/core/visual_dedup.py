import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Literal

type VisualReason = Literal["visual_exact", "visual_near"]


def phash_hamming(left: str, right: str) -> int:
    """Bitwise Hamming distance between two 64-bit hex perceptual hashes."""
    return (int(left, 16) ^ int(right, 16)).bit_count()


def boilerplate_assets(asset_docs: Mapping[str, frozenset[str]], *, min_works: int = 3) -> frozenset[str]:
    """Return asset SHA-256 digests appearing across at least min_works distinct documents."""
    if min_works <= 0:
        return frozenset()
    return frozenset(digest for digest, docs in asset_docs.items() if len(docs) >= min_works)


def visual_document_links(
    doc_assets: Mapping[str, Sequence[tuple[str, str]]],
    *,
    boilerplate_works: int = 3,
    phash_distance: int = 6,
    min_shared_ratio: float = 0.5,
    work_of: Mapping[str, str] | None = None,
) -> list[tuple[str, str, VisualReason, float]]:
    """Link documents sharing exact non-boilerplate assets or near-duplicate pHash assets."""
    if len(doc_assets) < 2:  # noqa: PLR2004
        return []
    work_digests: defaultdict[str, set[str]] = defaultdict(set)
    for doc, assets in doc_assets.items():
        work = work_of.get(doc, doc) if work_of is not None else doc
        for digest, _ in assets:
            work_digests[work].add(digest)
    asset_holders: defaultdict[str, set[str]] = defaultdict(set)
    for work, digests in work_digests.items():
        holder = (
            "set:" + ",".join(sorted(digests))
            if len(digests) >= 2  # noqa: PLR2004
            else f"work:{work}"
        )
        for digest in digests:
            asset_holders[digest].add(holder)
    boilerplate = boilerplate_assets(
        {digest: frozenset(holders) for digest, holders in asset_holders.items()},
        min_works=boilerplate_works,
    )
    filtered: dict[str, tuple[tuple[str, str], ...]] = {
        doc: tuple(dict.fromkeys(pair for pair in assets if pair[0] not in boilerplate))
        for doc, assets in doc_assets.items()
    }
    docs = sorted(doc for doc, items in filtered.items() if items)
    links: list[tuple[str, str, VisualReason, float]] = []
    for index, doc_a in enumerate(docs):
        for doc_b in docs[index + 1 :]:
            matched = _pair_match(filtered[doc_a], filtered[doc_b], phash_distance, min_shared_ratio)
            if matched is not None:
                links.append((doc_a, doc_b, matched[0], matched[1]))
    return links


def _pair_match(
    items_a: Sequence[tuple[str, str]],
    items_b: Sequence[tuple[str, str]],
    phash_distance: int,
    min_shared_ratio: float,
) -> tuple[VisualReason, float] | None:
    denom = min(len(items_a), len(items_b))
    if denom == 0:
        return None
    exact_shared = len({digest for digest, _ in items_a} & {digest for digest, _ in items_b})
    if exact_shared > 0 and exact_shared / denom >= min_shared_ratio:
        return ("visual_exact", round(exact_shared / denom, 6))
    hashes_a = sorted(phash for _, phash in items_a if phash)
    hashes_b = sorted(phash for _, phash in items_b if phash)
    if not hashes_a or not hashes_b:
        return None
    if hashes_a > hashes_b:
        hashes_a, hashes_b = hashes_b, hashes_a
    candidates = sorted(
        (dist, hash_a, hash_b, idx_a, idx_b)
        for idx_a, hash_a in enumerate(hashes_a)
        for idx_b, hash_b in enumerate(hashes_b)
        if (dist := phash_hamming(hash_a, hash_b)) <= phash_distance
    )
    used_a: set[int] = set()
    used_b: set[int] = set()
    matched: list[int] = []
    for dist, _, _, idx_a, idx_b in candidates:
        if idx_a in used_a or idx_b in used_b:
            continue
        used_a.add(idx_a)
        used_b.add(idx_b)
        matched.append(dist)
    if matched and len(matched) / denom >= min_shared_ratio:
        sim = sum(1.0 - dist / 64.0 for dist in matched) / len(matched)
        return ("visual_near", round(sim, 6))
    return None


def embedding_duplicate_pairs(
    vectors: Mapping[str, Sequence[float]], *, threshold: float = 0.92
) -> list[tuple[str, str, float]]:
    """Find pairs with cosine similarity >= threshold (SSCD, EmbeddingGemma 2, SigLIP 2)."""
    keys = sorted(vectors)
    normed: dict[str, tuple[float, ...]] = {}
    for key in keys:
        vec = tuple(float(x) for x in vectors[key])
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            normed[key] = tuple(x / norm for x in vec)
    valid = sorted(normed)
    found: list[tuple[str, str, float]] = []
    for index, left in enumerate(valid):
        vec_a = normed[left]
        for right in valid[index + 1 :]:
            vec_b = normed[right]
            if len(vec_a) != len(vec_b):
                continue
            sim = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
            if sim >= threshold:
                found.append((left, right, round(sim, 6)))
    return found
