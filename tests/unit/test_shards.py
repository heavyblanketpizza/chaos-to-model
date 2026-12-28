import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pyarrow as pa
import pyarrow.parquet as pq

from chaos_to_model.export.records import ExportRecord
from chaos_to_model.export.shards import plan_shards, portable, write_shards
from tests import factories
from tests.typed import parquet_schema, parquet_table


def record(split: str, number: int) -> ExportRecord:
    return factories.export_record(split, f"row {number}")


def test_shards_split_by_split_and_size(tmp_path: Path) -> None:
    records = [record("train", n) for n in range(5)] + [record("test", n) for n in range(2)]
    files = write_shards(tmp_path, records, shard_rows=2, shard_bytes=1 << 30)
    assert [(file.path, file.rows) for file in files] == [
        ("data/test-00000-of-00001.parquet", 2),
        ("data/train-00000-of-00003.parquet", 2),
        ("data/train-00001-of-00003.parquet", 2),
        ("data/train-00002-of-00003.parquet", 1),
    ]
    for file in files:
        assert hashlib.sha256((tmp_path / file.path).read_bytes()).hexdigest() == file.sha256
        assert (tmp_path / file.path).stat().st_size == file.bytes


def test_shards_use_only_portable_list_types(tmp_path: Path) -> None:
    [file] = write_shards(tmp_path, [record("train", 0)], shard_rows=10, shard_bytes=1 << 30)
    schema = parquet_schema(tmp_path / file.path)
    assert "fixed_size_list" not in str(schema)
    table = parquet_table(tmp_path / file.path)
    to_pandas = cast("Callable[[], Any]", table.to_pandas)
    assert to_pandas().shape == (1, len(schema))


def test_portable_rewrites_nested_fixed_size_lists() -> None:
    fixed = pa.struct([pa.field("span", pa.list_(pa.field("item", pa.int64(), nullable=True), 2))])
    assert portable(pa.list_(fixed)) == pa.list_(pa.struct([pa.field("span", pa.list_(pa.int64()))]))


MIB = 1 << 20


def test_shards_close_at_rows_or_bytes() -> None:
    assert plan_shards([300 * MIB, 300 * MIB, 10 * MIB], max_rows=50_000, max_bytes=512 * MIB) == [
        range(1),
        range(1, 3),
    ]
    assert plan_shards([1] * 5, max_rows=2, max_bytes=512 * MIB) == [range(2), range(2, 4), range(4, 5)]
    assert plan_shards([], max_rows=2, max_bytes=1) == []
    assert plan_shards([10, 700, 10], max_rows=50_000, max_bytes=512) == [range(1), range(1, 2), range(2, 3)]


def test_row_groups_and_shards_are_bounded_by_text(tmp_path: Path) -> None:
    records = [record("train", n) for n in range(6)]
    files = write_shards(tmp_path, records, shard_rows=100, shard_bytes=15, row_group_bytes=10)
    assert [file.rows for file in files] == [3, 3]
    assert [pq.ParquetFile(tmp_path / file.path).metadata.num_row_groups for file in files] == [2, 2]
    again = write_shards(tmp_path / "again", records, shard_rows=100, shard_bytes=15, row_group_bytes=10)
    assert [file.sha256 for file in again] == [file.sha256 for file in files]
