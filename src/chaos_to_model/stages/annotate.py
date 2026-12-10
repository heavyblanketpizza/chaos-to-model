from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from functools import cached_property
from typing import ClassVar

from chaos_to_model.core.digest import Digest
from chaos_to_model.core.model import Frozen
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from chaos_to_model.stages.common import PROCESS_WORKERS, one_value
from chaos_to_model.store.rows import (
    BlockRow,
    ChunkRow,
    CompositionRow,
    ObjectRow,
    SectionRow,
    TableName,
    make_object,
)
from chaos_to_model.store.tables import quote

_COMPOSITIONS = "select key, producer from t_heads where entity = 'composition' order by key"


class Composition:
    def __init__(self, ctx: StageContext, doc_sha256: str, producer: str) -> None:
        self.ctx = ctx
        self.doc_sha256 = doc_sha256
        self.producer = producer

    @cached_property
    def summary(self) -> CompositionRow:
        [row] = self._rows("compositions", CompositionRow)
        return row

    @cached_property
    def blocks(self) -> tuple[BlockRow, ...]:
        return tuple(sorted(self._rows("blocks", BlockRow), key=lambda row: row.block_no))

    @cached_property
    def sections(self) -> tuple[SectionRow, ...]:
        return tuple(sorted(self._rows("sections", SectionRow), key=lambda row: row.section_no))

    @cached_property
    def chunks(self) -> tuple[ChunkRow, ...]:
        return tuple(sorted(self._rows("chunks", ChunkRow), key=lambda row: row.chunk_no))

    @cached_property
    def media_type(self) -> str:
        query = "select media_type from current_documents where doc_sha256 = ?"
        missing = f"document {self.doc_sha256} has no current documents row"
        return str(one_value(self.ctx, query, [self.doc_sha256], missing))

    def make_row[O: ObjectRow](self, model: type[O], producer: str, **content: object) -> O:
        return make_object(
            model, producer=producer, doc_sha256=self.doc_sha256, composition=self.producer, **content
        )

    def _rows[R: ObjectRow](self, table: TableName, model: type[R]) -> list[R]:
        where = f"doc_sha256 = {quote(self.doc_sha256)} AND producer = {quote(self.producer)}"
        return self.ctx.tables.rows(table, model, filter=where)


class CompositionStage[C: Frozen](ABC):
    name: ClassVar[str]
    version: ClassVar[int]
    fingerprint_keys: ClassVar[tuple[str, ...]]
    owns: ClassVar[tuple[str, ...]]

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        if "name" in cls.__dict__:
            cls.owns = (cls.name,)

    def __init__(self, config: C) -> None:
        self.config = config
        self.executor = ExecutorSpec(kind="sandbox", workers=PROCESS_WORKERS)

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        for doc, producer in ctx.sql().execute(_COMPOSITIONS).fetchall():
            yield Unit(key=doc, inputs={"doc_sha256": doc, "composition": producer})

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        composition = Composition(ctx, str(unit.inputs["doc_sha256"]), str(unit.inputs["composition"]))
        rows = self.annotate(composition, key, ctx)
        return Output(
            rows=rows, heads=[HeadUpdate(entity=self.name, key=composition.doc_sha256, producer=key)]
        )

    @abstractmethod
    def annotate(
        self, composition: Composition, producer: Digest, ctx: StageContext
    ) -> Mapping[TableName, Sequence[ObjectRow]]: ...
