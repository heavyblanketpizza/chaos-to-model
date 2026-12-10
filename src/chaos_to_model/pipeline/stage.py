import base64
import binascii
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated, ClassVar, Literal, Protocol

import duckdb
from pydantic import BeforeValidator, Field, JsonValue, TypeAdapter

from chaos_to_model.core.digest import Digest, JSONValue
from chaos_to_model.core.model import Frozen
from chaos_to_model.pipeline.keys import computation_key
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import TABLES, EventRow, ObjectRow, TableName
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect

type Row = ObjectRow | EventRow


def _decoded(value: object) -> object:
    if not isinstance(value, str):
        return value
    try:
        return base64.b64decode(value, validate=True)
    except binascii.Error as error:
        raise ValueError(f"an object is not base64: {error}") from None


type _Base64 = Annotated[bytes, BeforeValidator(_decoded)]


@dataclass(frozen=True, slots=True)
class Unit:
    key: str
    inputs: Mapping[str, JSONValue]


@dataclass(frozen=True, slots=True)
class HeadUpdate:
    entity: str
    key: str
    producer: str


@dataclass(frozen=True, slots=True)
class Output:
    rows: Mapping[TableName, Sequence[Row]] = field(
        default_factory=dict[TableName, Sequence[ObjectRow | EventRow]]
    )
    heads: Sequence[HeadUpdate] = ()
    pages: int | None = None
    label: str | None = None
    objects: Mapping[str, bytes] = field(default_factory=dict[str, bytes])


@dataclass(frozen=True, slots=True)
class ExecutorSpec:
    kind: Literal["inline", "threads", "sandbox"] = "inline"
    workers: int = 1
    prepare: Callable[[], None] | None = None
    memo: frozenset[TableName] = frozenset()
    session: "Callable[[StageContext], AbstractContextManager[object]] | None" = None


class _OutputShape(Frozen):
    rows: dict[TableName, list[dict[str, JsonValue]]]
    heads: tuple[HeadUpdate, ...]
    pages: int | None
    label: str | None
    objects: Annotated[dict[str, str], Field(max_length=0)] = Field(default_factory=dict)


class _ShippedShape(Frozen):
    output: _OutputShape
    objects: dict[str, _Base64]


_OUTPUT_SHAPE = TypeAdapter(_OutputShape)
_SHIPPED_SHAPE = TypeAdapter(_ShippedShape)
_WORKER_TABLES: dict[TableName, type[ObjectRow]] = {
    name: model for name, model in TABLES.items() if issubclass(model, ObjectRow)
}


def decode_output(data: object) -> Output:
    if isinstance(data, Mapping) and "output" in data:
        parcel = _SHIPPED_SHAPE.validate_python(data)
        shape, objects = parcel.output, parcel.objects
    else:
        shape, objects = _OUTPUT_SHAPE.validate_python(data), {}
    rows: dict[TableName, list[Row]] = {}
    for name, listed in shape.rows.items():
        model = _WORKER_TABLES.get(name)
        if model is None:
            raise ValueError(f"a worker may write derived objects only, not rows of {name!r}")
        rows[name] = [model.model_validate(row) for row in listed]
    return Output(rows=rows, heads=shape.heads, pages=shape.pages, label=shape.label, objects=objects)


class StageContext:
    def __init__(
        self, root: Path, run_id: str, fingerprint: Mapping[str, str], stop: threading.Event | None = None
    ) -> None:
        self.root = root
        self.run_id = run_id
        self.fingerprint = dict(fingerprint)
        self._stop = stop

    def __getstate__(self) -> dict[str, object]:
        return {**self.__dict__, "_stop": None}

    def stopping(self) -> bool:
        return self._stop is not None and self._stop.is_set()

    @property
    def objects(self) -> ObjectStore:
        return ObjectStore(self.root)

    @property
    def tables(self) -> TableStore:
        return TableStore(self.root)

    def sql(self) -> duckdb.DuckDBPyConnection:
        return connect(self.tables)

    def key(
        self,
        op: str,
        op_version: int,
        config: Frozen | None,
        inputs: Mapping[str, JSONValue],
        fingerprint_keys: Sequence[str],
    ) -> Digest:
        missing = [name for name in fingerprint_keys if name not in self.fingerprint]
        if missing:
            raise KeyError(f"fingerprint has no {missing}")
        fingerprint = {name: self.fingerprint[name] for name in fingerprint_keys}
        return computation_key(op, op_version, config, inputs, fingerprint)


class Stage(Protocol):
    name: ClassVar[str]
    version: ClassVar[int]
    fingerprint_keys: ClassVar[tuple[str, ...]]
    owns: ClassVar[tuple[str, ...]]

    @property
    def config(self) -> Frozen: ...

    @property
    def executor(self) -> ExecutorSpec: ...

    def pending(self, ctx: StageContext) -> Iterator[Unit]: ...

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output: ...


@dataclass(frozen=True, slots=True)
class Shipped:
    output: Output
    objects: Mapping[str, str]


def shipped(stage: Stage, unit: Unit, key: Digest, ctx: StageContext) -> Shipped:
    output = stage.run(unit, key, ctx)
    encoded = {digest: base64.b64encode(data).decode("ascii") for digest, data in output.objects.items()}
    return Shipped(replace(output, objects={}), encoded)
