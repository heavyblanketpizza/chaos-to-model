import types
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, Literal, TypeAliasType, Union, get_args, get_origin

import pyarrow as pa
from pydantic import BaseModel


@dataclass(frozen=True, slots=True)
class ArrowType:
    type: pa.DataType


INT32 = ArrowType(pa.int32())
LARGE_STRING = ArrowType(pa.large_string())
LARGE_BINARY = ArrowType(pa.large_binary())

Int32 = Annotated[int, INT32]
LargeStr = Annotated[str, LARGE_STRING]
LargeBytes = Annotated[bytes, LARGE_BINARY]

_SCALARS: dict[object, pa.DataType] = {
    str: pa.string(),
    bytes: pa.binary(),
    int: pa.int64(),
    float: pa.float64(),
    bool: pa.bool_(),
    datetime: pa.timestamp("us", tz="UTC"),
    date: pa.date32(),
}

type _Field = pa.Field[pa.DataType]


def arrow_schema(model: type[BaseModel]) -> pa.Schema:
    return pa.schema(_fields(model))


def rows_to_table[M: BaseModel](rows: Sequence[M], model: type[M]) -> pa.Table:
    return pa.Table.from_pylist([row.model_dump() for row in rows], schema=arrow_schema(model))


def table_to_rows[M: BaseModel](table: pa.Table, model: type[M]) -> list[M]:
    return [model.model_validate(record) for record in table.to_pylist()]


def _fields(model: type[BaseModel]) -> list[_Field]:
    fields: list[_Field] = []
    for name, info in model.model_fields.items():
        override = next((meta for meta in info.metadata if isinstance(meta, ArrowType)), None)
        try:
            arrow_type, nullable = _resolve(info.annotation)
        except TypeError as error:
            raise TypeError(f"{model.__name__}.{name}: {error}") from None
        fields.append(pa.field(name, override.type if override else arrow_type, nullable=nullable))
    return fields


def _resolve(annotation: object) -> tuple[pa.DataType, bool]:
    if isinstance(annotation, TypeAliasType):
        return _resolve(annotation.__value__)
    origin = get_origin(annotation)
    if origin is not None:
        return _resolve_generic(annotation, origin, get_args(annotation))
    if annotation in _SCALARS:
        return _SCALARS[annotation], False
    if isinstance(annotation, type) and issubclass(annotation, StrEnum):
        return pa.string(), False
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return pa.struct(_fields(annotation)), False
    raise TypeError(f"unsupported annotation {annotation!r}")


def _resolve_generic(
    annotation: object, origin: object, args: tuple[object, ...]
) -> tuple[pa.DataType, bool]:
    if origin is Annotated:
        inner_type, nullable = _resolve(args[0])
        override = next((meta for meta in args[1:] if isinstance(meta, ArrowType)), None)
        return (override.type if override else inner_type), nullable
    if origin is Union or origin is types.UnionType:
        members = [arg for arg in args if arg is not type(None)]
        if len(members) != 1 or len(members) == len(args):
            raise TypeError(f"only `X | None` unions are storable, got {annotation}")
        return _resolve(members[0])[0], True
    if origin is Literal:
        if not all(isinstance(arg, str) for arg in args):
            raise TypeError(f"only string literals are storable, got {annotation}")
        return pa.string(), False
    if origin is tuple:
        return _sequence(annotation, args), False
    raise TypeError(f"unsupported annotation {annotation!r}")


def _sequence(annotation: object, args: tuple[object, ...]) -> pa.DataType:
    if len(args) == 2 and args[1] is Ellipsis:  # noqa: PLR2004
        item_type, nullable = _resolve(args[0])
        return pa.list_(pa.field("item", item_type, nullable=nullable))
    if args and all(arg == args[0] for arg in args):
        item_type, _ = _resolve(args[0])
        return pa.list_(pa.field("item", item_type, nullable=True), len(args))
    raise TypeError(f"only homogeneous tuples are storable, got {annotation}")
