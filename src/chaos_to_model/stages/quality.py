import functools
import unicodedata
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import ClassVar

from chaos_to_model.adapters.quality_model import LinearScorer
from chaos_to_model.config import QualityConfig
from chaos_to_model.core.digest import Digest
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.core.model import Frozen
from chaos_to_model.pipeline.stage import StageContext, Unit
from chaos_to_model.scripts import script_of
from chaos_to_model.stages.annotate import Composition, CompositionStage
from chaos_to_model.stages.common import step
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.quality import classifier_named
from chaos_to_model.store.rows import ObjectRow, QualityRow, QualityScoreRow, QualitySignals, TableName

REPEAT_GRAM = 16
_UNSPACED_SCRIPTS = frozenset({"Han", "Hiragana", "Katakana", "Thai", "Lao", "Khmer", "Myanmar", "Tibetan"})
_NOISE_CATEGORIES = frozenset({"Co", "Cn"})
_ALLOWED_CONTROLS = frozenset("\t\n\r")


def quality_signals(text: str) -> QualitySignals:
    visible = [char for char in text if not char.isspace()]
    categories = Counter(unicodedata.category(char) for char in visible)
    by_major = Counter(category[0] for category in categories.elements())

    def share(count: int, total: int) -> float:
        return round(count / total, 6) if total else 0.0

    return QualitySignals(
        chars=len(text),
        letter_ratio=share(by_major["L"] + by_major["M"], len(visible)),
        digit_ratio=share(categories["Nd"], len(visible)),
        punct_ratio=share(by_major["P"], len(visible)),
        symbol_ratio=share(by_major["S"], len(visible)),
        replacement_ratio=share(sum(_noise(char) for char in text), len(text)),
        repetition=share(_repeated_chars(text), len(text)),
        mean_word_chars=_mean_word_chars(text),
    )


def _noise(char: str) -> bool:
    category = unicodedata.category(char)
    return (
        char == "�" or category in _NOISE_CATEGORIES or (category == "Cc" and char not in _ALLOWED_CONTROLS)
    )


def _repeated_chars(text: str) -> int:
    starts = range(len(text) - REPEAT_GRAM + 1)
    counts = Counter(text[start : start + REPEAT_GRAM] for start in starts)
    covered, reach = 0, 0
    for start in starts:
        if counts[text[start : start + REPEAT_GRAM]] > 1:
            end = start + REPEAT_GRAM
            covered += end - max(start, reach)
            reach = end
    return covered


def _mean_word_chars(text: str) -> float | None:
    letters = [script_of(char) for char in text if unicodedata.category(char)[0] in "LM"]
    spaced = sum(script not in _UNSPACED_SCRIPTS for script in letters)
    if not letters or spaced * 2 < len(letters):
        return None
    words = [word for word in text.split() if any(unicodedata.category(char)[0] == "L" for char in word)]
    return round(sum(map(len, words)) / len(words), 6) if words else None


@functools.lru_cache(maxsize=2)
def _scorer(root: Path, weights_sha256: str) -> LinearScorer:
    return LinearScorer.from_bytes(ObjectStore(root).path_of(weights_sha256).read_bytes())


class _Signals(Frozen): ...


class QualityStage(CompositionStage[_Signals]):
    name: ClassVar[str] = "quality"
    version: ClassVar[int] = 2
    fingerprint_keys: ClassVar[tuple[str, ...]] = ("python",)

    def __init__(self) -> None:
        super().__init__(_Signals())

    def annotate(
        self, composition: Composition, producer: Digest, ctx: StageContext
    ) -> Mapping[TableName, Sequence[ObjectRow]]:
        quality_step = step(ctx, self, tool="python")
        return {
            "quality": [
                composition.make_row(
                    QualityRow,
                    producer,
                    lineage=chunk.lineage.extend(quality_step),
                    chunk_no=chunk.chunk_no,
                    chunk_id=chunk.id,
                    signals=quality_signals(chunk.text),
                )
                for chunk in composition.chunks
            ]
        }


class _Scored(Frozen):
    classifier: str


class _Unscored(Frozen): ...


class QualityScoreStage(CompositionStage[_Scored | _Unscored]):
    name: ClassVar[str] = "quality_score"
    version: ClassVar[int] = 1
    fingerprint_keys: ClassVar[tuple[str, ...]] = ("python", "numpy", "scikit-learn")

    def __init__(self, config: QualityConfig) -> None:
        super().__init__(_Unscored() if config.classifier is None else _Scored(classifier=config.classifier))
        self.classifier = config.classifier

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        if self.classifier is not None:
            yield from super().pending(ctx)

    def annotate(
        self, composition: Composition, producer: Digest, ctx: StageContext
    ) -> Mapping[TableName, Sequence[ObjectRow]]:
        if self.classifier is None:
            return {}
        if (record := classifier_named(ctx.tables, self.classifier)) is None:
            raise ConfigError(f"no quality classifier is named {self.classifier!r}: see `c2m quality train`")
        score_step = step(ctx, self, tool="scikit-learn", model=f"{record.name}@{record.weights_sha256[:16]}")
        scores = _scorer(ctx.root, record.weights_sha256).score([chunk.text for chunk in composition.chunks])
        return {
            "quality_scores": [
                composition.make_row(
                    QualityScoreRow,
                    producer,
                    lineage=chunk.lineage.extend(score_step),
                    chunk_no=chunk.chunk_no,
                    chunk_id=chunk.id,
                    classifier=self.classifier,
                    score=score,
                )
                for chunk, score in zip(composition.chunks, scores, strict=True)
            ]
        }
