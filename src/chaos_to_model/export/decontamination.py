import json
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypeIs

import numpy as np
from numpy.typing import NDArray

from chaos_to_model.core.digest import sha256_file
from chaos_to_model.core.model import Frozen
from chaos_to_model.core.visual_dedup import phash_hamming

FLAG, LONG = 8, 13
CJK_FLAG, CJK_LONG = 16, 26
METHOD = "c2m.decontaminate/1"
EMBEDDING_METHOD = "c2m.decontaminate-embedding/1"
VISUAL_METHOD = "c2m.decontaminate-visual/1"
HELD_OUT = frozenset({"validation", "test"})

_WORD = re.compile(r"[^\W_]+")
_HANGUL_SPAN = re.compile(r"[\uac00-\ud7af]+")
_HAN_KANA_RANGES = ((0x3040, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF))


def _is_han_kana(char: str) -> bool:
    code = ord(char)
    return any(low <= code <= high for low, high in _HAN_KANA_RANGES)


def words(text: str) -> tuple[str, ...]:
    return tuple(_WORD.findall(unicodedata.normalize("NFKC", text).casefold()))


def runs(text: str, n: int) -> set[tuple[str, ...]]:
    found = words(text)
    return {found[start : start + n] for start in range(len(found) - n + 1)}


def cjk_runs(text: str, n: int) -> set[tuple[str, ...]]:
    folded = unicodedata.normalize("NFKC", text).casefold()
    found: set[tuple[str, ...]] = set()
    for match in _HANGUL_SPAN.finditer(folded):
        span = match.group()
        if len(span) >= n:
            for start in range(len(span) - n + 1):
                found.add((f"\x00cjk:{span[start : start + n]}",))
    if not any(_is_han_kana(char) for char in folded):
        return found
    compact = "".join(_WORD.findall(folded))
    if len(compact) < n:
        return found
    min_cjk = (n + 1) // 2
    cjk_count = sum(_is_han_kana(char) for char in compact[:n])
    if cjk_count >= min_cjk:
        found.add((f"\x00cjk:{compact[:n]}",))
    for start in range(1, len(compact) - n + 1):
        cjk_count += _is_han_kana(compact[start + n - 1]) - _is_han_kana(compact[start - 1])
        if cjk_count >= min_cjk:
            found.add((f"\x00cjk:{compact[start : start + n]}",))
    return found


class Hit(Frozen):
    id: str
    set: str
    variant: str
    qa_ids: tuple[str, ...]
    targets: tuple[str, ...]
    long: bool


class SetScreen(Frozen):
    screened: int
    removed: int
    long: int


class BenchmarkFile(Frozen):
    name: str
    sha256: str
    items: int


class EmbeddingHit(Frozen):
    id: str
    qa_ids: tuple[str, ...]
    targets: tuple[str, ...]
    similarity: float


class EmbeddingScreen(Frozen):
    method: str = EMBEDDING_METHOD
    model: str
    threshold: float
    targets: int
    screened: int
    removed: int
    hits: tuple[EmbeddingHit, ...]


class VisualAsset(Frozen):
    asset_sha256: str
    phash: str | None = None
    embedding: tuple[float, ...] | None = None


class VisualHit(Frozen):
    id: str
    targets: tuple[str, ...]
    kind: Literal["exact", "phash", "embedding"]
    distance: float


class VisualScreen(Frozen):
    method: str = VISUAL_METHOD
    phash_threshold: int = 6
    embedding_threshold: float = 0.92
    targets: int
    screened: int
    removed: int
    hits: tuple[VisualHit, ...]


class Decontamination(Frozen):
    method: str = METHOD
    flag: int = FLAG
    long: int = LONG
    targets: int
    sets: dict[str, SetScreen]
    hits: tuple[Hit, ...]
    benchmarks: tuple[BenchmarkFile, ...] = ()
    embedding: EmbeddingScreen | None = None
    visual: VisualScreen | None = None


type Embed = Callable[[Sequence[str]], NDArray[np.float32]]


@dataclass(frozen=True, slots=True)
class Screening:
    benchmarks: tuple[BenchmarkFile, ...] = ()
    items: tuple[tuple[str, str], ...] = ()
    embed: Embed | None = None
    model: str | None = None
    threshold: float = 1.0


@dataclass(slots=True)
class Targets:
    pairs: int = 0
    flag: dict[tuple[str, ...], set[str]] = field(default_factory=dict[tuple[str, ...], set[str]])
    long: set[tuple[str, ...]] = field(default_factory=set[tuple[str, ...]])
    meanings: dict[str, str] = field(default_factory=dict[str, str])

    def add(self, pair_id: str, texts: Iterable[str], *, meaning: str) -> None:
        self.pairs += 1
        self._runs(pair_id, texts)
        self.meanings[pair_id] = meaning

    def add_item(self, item_id: str, text: str) -> None:
        self._runs(item_id, (text,))
        if text.strip():
            self.meanings[item_id] = text

    def _runs(self, target: str, texts: Iterable[str]) -> None:
        for text in texts:
            for run in runs(text, FLAG) | cjk_runs(text, CJK_FLAG):
                self.flag.setdefault(run, set()).add(target)
            self.long |= runs(text, LONG) | cjk_runs(text, CJK_LONG)

    def hit(self, texts: Sequence[str]) -> tuple[tuple[str, ...], bool]:
        found = {
            target
            for text in texts
            for run in runs(text, FLAG) | cjk_runs(text, CJK_FLAG)
            for target in self.flag.get(run, ())
        }
        long = bool(found) and any(
            not self.long.isdisjoint(runs(text, LONG) | cjk_runs(text, CJK_LONG)) for text in texts
        )
        return tuple(sorted(found)), long


def screen(
    rows: Mapping[str, Sequence[tuple[str, str, str, tuple[str, ...], Sequence[str]]]], targets: Targets
) -> tuple[set[str], Decontamination]:
    removed: set[str] = set()
    hits: list[Hit] = []
    sets: dict[str, SetScreen] = {}
    for name, found in sorted(rows.items()):
        screened = flagged = long_runs = 0
        for row_id, split, variant, qa_ids, texts in found:
            if split != "train":
                continue
            screened += 1
            shared, long = targets.hit(texts)
            if not shared:
                continue
            flagged += 1
            long_runs += long
            removed.add(row_id)
            hits.append(Hit(id=row_id, set=name, variant=variant, qa_ids=qa_ids, targets=shared, long=long))
        sets[name] = SetScreen(screened=screened, removed=flagged, long=long_runs)
    return removed, Decontamination(
        targets=targets.pairs, sets=sets, hits=tuple(sorted(hits, key=lambda hit: hit.id))
    )


def semantic_screen(
    rows: Sequence[tuple[str, tuple[str, ...], str]], targets: Mapping[str, str], screening: Screening
) -> tuple[set[str], EmbeddingScreen]:
    if screening.embed is None or screening.model is None:
        raise ValueError("a semantic screen needs an embedding model")
    names = sorted(targets)
    removed: set[str] = set()
    hits: list[EmbeddingHit] = []
    if rows and names:
        texts = sorted({meaning for _, _, meaning in rows} | {targets[name] for name in names})
        vectors = dict(zip(texts, screening.embed(texts), strict=True))
        found = np.stack([vectors[targets[name]] for name in names])
        for row_id, qa_ids, meaning in rows:
            similarity = found @ vectors[meaning]
            near = np.flatnonzero(similarity >= screening.threshold)
            if near.size:
                removed.add(row_id)
                hits.append(
                    EmbeddingHit(
                        id=row_id,
                        qa_ids=qa_ids,
                        targets=tuple(names[index] for index in near),
                        similarity=round(float(similarity.max()), 4),
                    )
                )
    return removed, EmbeddingScreen(
        model=screening.model,
        threshold=screening.threshold,
        targets=len(names),
        screened=len(rows),
        removed=len(removed),
        hits=tuple(sorted(hits, key=lambda hit: hit.id)),
    )


def _cosine(first: tuple[float, ...], second: tuple[float, ...]) -> float:
    if len(first) != len(second) or not first:
        return 0.0
    a = np.asarray(first, dtype=np.float32)
    b = np.asarray(second, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 0.0 if denom == 0.0 else float(np.dot(a, b) / denom)


def visual_screen(
    rows: Sequence[tuple[str, Sequence[VisualAsset]]],
    targets: Mapping[str, Sequence[VisualAsset]],
    *,
    phash_threshold: int = 6,
    embedding_threshold: float = 0.92,
) -> tuple[set[str], VisualScreen]:
    by_sha: dict[str, set[str]] = {}
    target_phashes: list[tuple[str, str]] = []
    target_vecs: list[tuple[str, tuple[float, ...]]] = []
    for target_id, assets in sorted(targets.items()):
        for asset in assets:
            by_sha.setdefault(asset.asset_sha256, set()).add(target_id)
            if asset.phash is not None:
                target_phashes.append((target_id, asset.phash))
            if asset.embedding is not None:
                target_vecs.append((target_id, asset.embedding))
    removed: set[str] = set()
    hits: list[VisualHit] = []
    for row_id, assets in rows:
        hit = _visual_match(
            row_id,
            assets,
            by_sha=by_sha,
            target_phashes=target_phashes,
            target_vecs=target_vecs,
            phash_threshold=phash_threshold,
            embedding_threshold=embedding_threshold,
        )
        if hit is not None:
            removed.add(row_id)
            hits.append(hit)
    return removed, VisualScreen(
        phash_threshold=phash_threshold,
        embedding_threshold=embedding_threshold,
        targets=len(targets),
        screened=len(rows),
        removed=len(removed),
        hits=tuple(sorted(hits, key=lambda item: item.id)),
    )


def _phash_hit(
    row_id: str,
    assets: Sequence[VisualAsset],
    target_phashes: Sequence[tuple[str, str]],
    threshold: int,
) -> VisualHit | None:
    matched: set[str] = set()
    best = threshold + 1
    for asset in assets:
        if asset.phash is None:
            continue
        for target_id, target_hash in target_phashes:
            dist = phash_hamming(asset.phash, target_hash)
            if dist <= threshold:
                matched.add(target_id)
                best = min(best, dist)
    if not matched:
        return None
    return VisualHit(id=row_id, targets=tuple(sorted(matched)), kind="phash", distance=float(best))


def _embedding_hit(
    row_id: str,
    assets: Sequence[VisualAsset],
    target_vecs: Sequence[tuple[str, tuple[float, ...]]],
    threshold: float,
) -> VisualHit | None:
    matched: set[str] = set()
    best_sim = -1.0
    for asset in assets:
        if asset.embedding is None:
            continue
        for target_id, target_vec in target_vecs:
            sim = _cosine(asset.embedding, target_vec)
            if sim >= threshold:
                matched.add(target_id)
                best_sim = max(best_sim, sim)
    if not matched:
        return None
    return VisualHit(
        id=row_id, targets=tuple(sorted(matched)), kind="embedding", distance=round(1.0 - best_sim, 4)
    )


def _visual_match(  # noqa: PLR0913
    row_id: str,
    assets: Sequence[VisualAsset],
    *,
    by_sha: Mapping[str, set[str]],
    target_phashes: Sequence[tuple[str, str]],
    target_vecs: Sequence[tuple[str, tuple[float, ...]]],
    phash_threshold: int,
    embedding_threshold: float,
) -> VisualHit | None:
    exact = {target for asset in assets for target in by_sha.get(asset.asset_sha256, ())}
    if exact:
        return VisualHit(id=row_id, targets=tuple(sorted(exact)), kind="exact", distance=0.0)
    return _phash_hit(row_id, assets, target_phashes, phash_threshold) or _embedding_hit(
        row_id, assets, target_vecs, embedding_threshold
    )


def screen_corpus(
    records: Sequence[tuple[str, str, str]], targets: Targets
) -> tuple[set[str], SetScreen, tuple[Hit, ...]]:
    screened = flagged = long_runs = 0
    removed: set[str] = set()
    hits: list[Hit] = []
    for row_id, split, text in records:
        if split != "train":
            continue
        screened += 1
        shared, long = targets.hit((text,))
        if not shared:
            continue
        flagged += 1
        long_runs += long
        removed.add(row_id)
        hits.append(Hit(id=row_id, set="corpus", variant="corpus", qa_ids=(), targets=shared, long=long))
    return removed, SetScreen(screened=screened, removed=flagged, long=long_runs), tuple(hits)


def benchmark_file(path: Path) -> tuple[BenchmarkFile, tuple[tuple[str, str], ...]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    items: list[tuple[str, str]] = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        if path.suffix == ".jsonl":
            try:
                text = "\n".join(_strings(json.loads(line)))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path.name}, line {number}: not JSON ({error.msg})") from error
        else:
            text = line
        items.append((f"{path.name}:{number}", text))
    return BenchmarkFile(name=path.name, sha256=sha256_file(path), items=len(items)), tuple(items)


def _is_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value, list)


def _is_dict(value: object) -> TypeIs[dict[object, object]]:
    return isinstance(value, dict)


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif _is_list(value):
        for item in value:
            yield from _strings(item)
    elif _is_dict(value):
        for item in value.values():
            yield from _strings(item)
