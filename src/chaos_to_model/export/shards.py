import json
import operator
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel

from chaos_to_model.adapters.tokens import Tokenizer
from chaos_to_model.core.digest import sha256_file
from chaos_to_model.export.records import ExportRecord
from chaos_to_model.store.arrow import arrow_schema, rows_to_table
from chaos_to_model.store.rows import ExportFile

DATA = "data"
TOKENS = "tokens"
ID_DTYPE = "<u4"
ROW_GROUP_BYTES = 64 << 20


def _field_at(container: object, index: int) -> "_Field":
    return cast("_Field", operator.methodcaller("field", index)(container))


def _with_metadata(schema: pa.Schema, metadata: dict[bytes, bytes]) -> pa.Schema:
    return cast("pa.Schema", operator.methodcaller("with_metadata", metadata)(schema))


def portable(data_type: pa.DataType) -> pa.DataType:
    if isinstance(data_type, pa.FixedSizeListType):
        return pa.list_(portable(cast("pa.DataType", data_type.value_type)))
    if isinstance(data_type, pa.ListType):
        return pa.list_(_portable_field(cast("_Field", data_type.value_field)))
    if isinstance(data_type, pa.StructType):
        return pa.struct(
            [_portable_field(_field_at(data_type, index)) for index in range(data_type.num_fields)]
        )
    return data_type


type _Field = pa.Field[pa.DataType]


def _portable_field(field: _Field) -> _Field:
    return pa.field(field.name, portable(field.type), nullable=field.nullable)


def portable_schema(model: type[BaseModel]) -> pa.Schema:
    schema = arrow_schema(model)
    return pa.schema([_portable_field(_field_at(schema, index)) for index in range(len(schema))])


_SCHEMA = portable_schema(ExportRecord)

_HF_IMAGE_TYPE = pa.list_(pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())]))
_HF_IMAGE_METADATA = json.dumps(
    {
        "info": {
            "features": {
                "images": {"feature": {"_type": "Image"}, "_type": "Sequence"},
            }
        }
    }
).encode("utf-8")


def _schema_with_images(schema: pa.Schema) -> pa.Schema:
    fields: list[_Field] = [
        pa.field("images", _HF_IMAGE_TYPE, nullable=True)
        if _field_at(schema, index).name == "images"
        else _field_at(schema, index)
        for index in range(len(schema))
    ]
    existing = dict(schema.metadata or {})
    existing[b"huggingface"] = _HF_IMAGE_METADATA
    return _with_metadata(pa.schema(fields), existing)


def _row_bytes(row: ExportRecord) -> int:
    image_bytes = sum(len(image.bytes) for image in (row.images or ()))
    return len(row.text.encode()) + image_bytes


def write_parquet(path: Path, rows: Sequence[BaseModel], model: type[BaseModel]) -> None:
    table = rows_to_table(rows, model).cast(portable_schema(model))
    write = cast("Callable[..., None]", pq.write_table)
    write(table, path, compression="zstd", use_dictionary=True, write_statistics=True)


def plan_shards(text_bytes: Sequence[int], *, max_rows: int, max_bytes: int) -> list[range]:
    runs: list[range] = []
    start = size = 0
    for index, length in enumerate(text_bytes):
        if index > start and (index - start >= max_rows or size + length > max_bytes):
            runs.append(range(start, index))
            start, size = index, 0
        size += length
    if text_bytes:
        runs.append(range(start, len(text_bytes)))
    return runs


def shard_plan(
    records: Sequence[ExportRecord], *, shard_rows: int, shard_bytes: int
) -> list[tuple[str, Sequence[ExportRecord]]]:
    plan: list[tuple[str, Sequence[ExportRecord]]] = []
    for split in sorted({record.split for record in records}):
        rows = [record for record in records if record.split == split]
        runs = plan_shards([_row_bytes(row) for row in rows], max_rows=shard_rows, max_bytes=shard_bytes)
        plan.extend(
            (f"{split}-{index:05d}-of-{len(runs):05d}", rows[run.start : run.stop])
            for index, run in enumerate(runs)
        )
    return plan


def write_shards(
    directory: Path,
    records: Sequence[ExportRecord],
    *,
    shard_rows: int,
    shard_bytes: int,
    row_group_bytes: int = ROW_GROUP_BYTES,
) -> tuple[ExportFile, ...]:
    (directory / DATA).mkdir(parents=True, exist_ok=True)
    files: list[ExportFile] = []
    has_images = any(record.images for record in records)
    schema = _schema_with_images(_SCHEMA) if has_images else _SCHEMA
    for name, rows in shard_plan(records, shard_rows=shard_rows, shard_bytes=shard_bytes):
        path = directory / DATA / f"{name}.parquet"
        table = rows_to_table(rows, ExportRecord).cast(schema)
        groups = plan_shards(
            [_row_bytes(row) for row in rows], max_rows=shard_rows, max_bytes=row_group_bytes
        )
        with pq.ParquetWriter(
            path,
            schema,
            compression="zstd",
            use_dictionary=True,
            write_statistics=True,
            write_page_index=True,
            use_content_defined_chunking=True,
        ) as writer:
            for group in groups:
                writer.write_table(table.slice(group.start, len(group)), row_group_size=len(group))
        files.append(export_file(directory, path, len(rows)))
    return tuple(files)


def write_tokens(
    directory: Path,
    records: Sequence[ExportRecord],
    tokenizer: Tokenizer,
    *,
    shard_rows: int,
    shard_bytes: int,
) -> tuple[ExportFile, ...]:
    (directory / TOKENS).mkdir(parents=True, exist_ok=True)
    files: list[ExportFile] = []
    for name, rows in shard_plan(records, shard_rows=shard_rows, shard_bytes=shard_bytes):
        path = directory / TOKENS / f"{name}.bin"
        with path.open("wb") as out:
            for row in rows:
                ids = [*tokenizer.encode(row.text), tokenizer.end_of_text]
                out.write(np.asarray(ids, dtype=ID_DTYPE).tobytes())
        files.append(export_file(directory, path, len(rows)))
    return tuple(files)


def export_file(directory: Path, path: Path, rows: int | None) -> ExportFile:
    return ExportFile(
        path=path.relative_to(directory).as_posix(),
        sha256=sha256_file(path),
        bytes=path.stat().st_size,
        rows=rows,
    )
