from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import lance
import pyarrow as pa
import pyarrow.parquet as pq

if TYPE_CHECKING:
    import duckdb

    from chaos_to_model.workspace import Workspace


def parquet_table(path: Path, columns: list[str] | None = None) -> pa.Table:
    read = cast("Callable[..., pa.Table]", pq.read_table)
    return read(path) if columns is None else read(path, columns=columns)


def parquet_rows(path: Path, columns: list[str] | None = None) -> list[dict[str, Any]]:
    return parquet_table(path, columns=columns).to_pylist()


def parquet_schema(path: Path) -> pa.Schema:
    read = cast("Callable[[Path], pa.Schema]", pq.read_schema)
    return read(path)


def write_parquet(table: pa.Table, path: Path) -> None:
    write = cast("Callable[[pa.Table, Path], None]", pq.write_table)
    write(table, path)


def write_lance(
    data: Any,
    path: Path | str,
    *,
    schema: pa.Schema | None = None,
    mode: str | None = None,
) -> lance.LanceDataset:
    write = cast("Callable[..., lance.LanceDataset]", lance.write_dataset)
    kwargs: dict[str, Any] = {}
    if schema is not None:
        kwargs["schema"] = schema
    if mode is not None:
        kwargs["mode"] = mode
    return write(data, str(path), **kwargs)


def insert_lance(dataset: lance.LanceDataset, data: Any) -> None:
    insert = cast("Callable[[Any], None]", dataset.insert)
    insert(data)


def schema_fields(schema: pa.Schema) -> list[pa.Field[pa.DataType]]:
    return [
        cast("pa.Field[pa.DataType]", operator.methodcaller("field", i)(schema)) for i in range(len(schema))
    ]


def struct_fields(dtype: pa.StructType) -> list[pa.Field[pa.DataType]]:
    return [
        cast("pa.Field[pa.DataType]", operator.methodcaller("field", i)(dtype))
        for i in range(dtype.num_fields)
    ]


def as_dict(value: object) -> dict[str, Any]:
    assert isinstance(value, dict)
    return cast("dict[str, Any]", value)


def maybe_dict(value: object) -> dict[str, Any] | None:
    return cast("dict[str, Any]", value) if isinstance(value, dict) else None


def as_list(value: object) -> list[Any]:
    assert isinstance(value, list)
    return cast("list[Any]", value)


def maybe_list(value: object) -> list[Any] | None:
    return cast("list[Any]", value) if isinstance(value, list) else None


def sql_relation(workspace: Workspace, query: str, params: Sequence[object] = ()) -> duckdb.DuckDBPyRelation:
    relation = workspace.sql(query, params)
    assert relation is not None
    return relation
