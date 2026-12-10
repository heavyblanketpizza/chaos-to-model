import unicodedata
from collections.abc import Mapping, Sequence
from typing import ClassVar

from chaos_to_model.adapters.engine import LANGUAGE
from chaos_to_model.adapters.language import identify
from chaos_to_model.config import LanguageConfig
from chaos_to_model.core.digest import Digest
from chaos_to_model.pipeline.stage import StageContext
from chaos_to_model.scripts import COMMON, OTHER, dominant_script, script_histogram, script_of
from chaos_to_model.stages.annotate import Composition, CompositionStage
from chaos_to_model.stages.common import step
from chaos_to_model.store.rows import LanguageRow, LanguageScore, ObjectRow, TableName

UNDETERMINED = "und"
_QUOTED = frozenset({"Latin", COMMON, OTHER})


def language_of(text: str, config: LanguageConfig) -> tuple[str, float, tuple[LanguageScore, ...]]:
    letters = sum(unicodedata.category(char)[0] in "LM" for char in text)
    hypotheses = identify(text) if letters >= config.min_chars else ()
    if hypotheses and hypotheses[0].probability < config.min_confidence:
        hypotheses = _by_own_script(text, config) or hypotheses
    if not hypotheses:
        return UNDETERMINED, 0.0, hypotheses
    best = hypotheses[0]
    language = best.language if best.probability >= config.min_confidence else UNDETERMINED
    return language, best.probability, hypotheses


def _by_own_script(text: str, config: LanguageConfig) -> tuple[LanguageScore, ...]:
    counts = [(count, script) for script, count in script_histogram(text).items() if script not in _QUOTED]
    count, script = max(counts, default=(0, ""))
    if count < config.min_chars:
        return ()
    return identify("".join(char if script_of(char) in {script, COMMON} else " " for char in text))


class LanguageStage(CompositionStage[LanguageConfig]):
    name: ClassVar[str] = "language"
    version: ClassVar[int] = 3
    fingerprint_keys: ClassVar[tuple[str, ...]] = (*LANGUAGE.binding, *LANGUAGE.keys)

    def annotate(
        self, composition: Composition, producer: Digest, ctx: StageContext
    ) -> Mapping[TableName, Sequence[ObjectRow]]:
        language_step = step(ctx, self, tool=LANGUAGE.tool, model=LANGUAGE.model)
        rows: list[LanguageRow] = []
        for chunk in composition.chunks:
            language, confidence, hypotheses = language_of(chunk.text, self.config)
            rows.append(
                composition.make_row(
                    LanguageRow,
                    producer,
                    lineage=chunk.lineage.extend(language_step),
                    chunk_no=chunk.chunk_no,
                    chunk_id=chunk.id,
                    language=language,
                    confidence=confidence,
                    hypotheses=hypotheses,
                    script=dominant_script(chunk.text),
                )
            )
        return {"languages": rows}
