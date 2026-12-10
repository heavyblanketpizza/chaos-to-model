import hashlib
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from functools import cache

import numpy as np
import numpy.typing as npt

type Hashes = npt.NDArray[np.uint64]

EMPTY = (1 << 32) - 1

_MASK32 = np.uint64(EMPTY)
_MERSENNE = np.uint64((1 << 61) - 1)
_BASE = np.uint64(1_000_003)
_PERMUTATION_BLOCK = 16
_SHINGLE_BLOCK = 1 << 16


def shingle_hashes(text: str, width: int) -> Hashes:
    if not text:
        return np.empty(0, dtype=np.uint64)
    codes = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32).astype(np.uint64)
    count = max(len(codes) - width + 1, 1)
    hashes = np.zeros(count, dtype=np.uint64)
    for offset in range(min(width, len(codes))):
        hashes = (hashes * _BASE + codes[offset : offset + count]) & _MASK32
    hashes ^= hashes >> np.uint64(16)
    hashes = (hashes * np.uint64(0x85EBCA6B)) & _MASK32
    hashes ^= hashes >> np.uint64(13)
    hashes = (hashes * np.uint64(0xC2B2AE35)) & _MASK32
    hashes ^= hashes >> np.uint64(16)
    return np.unique(hashes)


def signature_of(shingles: Hashes, *, permutations: int, seed: int) -> tuple[int, ...]:
    minimums = np.full(permutations, _MASK32, dtype=np.uint64)
    multipliers, offsets = _permutations(permutations, seed)
    for first in range(0, len(shingles), _SHINGLE_BLOCK):
        block = shingles[first : first + _SHINGLE_BLOCK]
        for start in range(0, permutations, _PERMUTATION_BLOCK):
            rows = slice(start, start + _PERMUTATION_BLOCK)
            permuted = (
                (multipliers[rows, None] * block[None, :] + offsets[rows, None]) % _MERSENNE
            ) & _MASK32
            np.minimum(minimums[rows], permuted.min(axis=1), out=minimums[rows])
    return tuple(int(value) for value in minimums)


@cache
def _permutations(count: int, seed: int) -> tuple[Hashes, Hashes]:
    def draw(index: int, which: str) -> int:
        digest = hashlib.sha256(f"{seed}:{index}:{which}".encode()).digest()
        return int.from_bytes(digest[:8], "big") % EMPTY

    multipliers = np.array([1 + draw(index, "a") for index in range(count)], dtype=np.uint64)
    offsets = np.array([draw(index, "b") for index in range(count)], dtype=np.uint64)
    return multipliers, offsets


def similarity(a: Sequence[int], b: Sequence[int]) -> float:
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def containment(similar: float, size_a: int, size_b: int) -> float:
    smaller = min(size_a, size_b)
    return similar * (size_a + size_b) / ((1 + similar) * smaller) if smaller else 0.0


def bands_for(threshold: float, permutations: int) -> tuple[int, int]:
    splits = [
        (bands, permutations // bands) for bands in range(1, permutations + 1) if permutations % bands == 0
    ]
    eligible = [split for split in splits if _midpoint(*split) <= threshold]
    if not eligible:
        return min(splits, key=lambda split: _midpoint(*split))
    return max(eligible, key=lambda split: _midpoint(*split))


def _midpoint(bands: int, rows: int) -> float:
    return (1 / bands) ** (1 / rows)


def candidate_pairs(signatures: Mapping[str, Sequence[int]], bands: int, rows: int) -> list[tuple[str, str]]:
    keys = sorted(signatures)
    pairs: set[tuple[str, str]] = set()
    for band in range(bands):
        buckets: defaultdict[tuple[int, ...], list[str]] = defaultdict(list)
        for key in keys:
            buckets[tuple(signatures[key][band * rows : (band + 1) * rows])].append(key)
        for first, *rest in buckets.values():
            pairs.update((first, other) for other in rest)
    return sorted(pairs)


class DisjointSet:
    def __init__(self, keys: Iterable[str]) -> None:
        self._parent = {key: key for key in keys}

    def find(self, key: str) -> str:
        parent = self._parent
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(self, a: str, b: str) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            self._parent[max(root_a, root_b)] = min(root_a, root_b)

    def groups(self) -> list[list[str]]:
        members: defaultdict[str, list[str]] = defaultdict(list)
        for key in sorted(self._parent):
            members[self.find(key)].append(key)
        return sorted(members.values())
