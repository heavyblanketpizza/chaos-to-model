from collections.abc import Mapping, Sequence
from typing import ClassVar

from chaos_to_model.config import SketchConfig
from chaos_to_model.core.digest import Digest
from chaos_to_model.minhash import shingle_hashes, signature_of
from chaos_to_model.pipeline.stage import StageContext
from chaos_to_model.stages.annotate import Composition, CompositionStage
from chaos_to_model.stages.common import step
from chaos_to_model.store.rows import ObjectRow, SketchRow, TableName
from chaos_to_model.text import normalize


class SketchStage(CompositionStage[SketchConfig]):
    name: ClassVar[str] = "sketch"
    version: ClassVar[int] = 2
    fingerprint_keys: ClassVar[tuple[str, ...]] = ("python",)

    def annotate(
        self, composition: Composition, producer: Digest, ctx: StageContext
    ) -> Mapping[TableName, Sequence[ObjectRow]]:
        text = " ".join(normalize(block.text) for block in composition.blocks)
        shingles = shingle_hashes(text, self.config.shingle_chars)
        row = composition.make_row(
            SketchRow,
            producer,
            lineage=composition.summary.lineage.extend(step(ctx, self, tool="python")),
            shingle_chars=self.config.shingle_chars,
            signature=signature_of(shingles, permutations=self.config.permutations, seed=self.config.seed),
            shingles=len(shingles),
        )
        return {"sketches": [row]}
