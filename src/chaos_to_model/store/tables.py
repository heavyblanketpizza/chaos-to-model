from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, cast

import lance
import pyarrow as pa
from pydantic import BaseModel

from chaos_to_model.core.errors import WorkspaceError
from chaos_to_model.store.arrow import arrow_schema, rows_to_table, table_to_rows
from chaos_to_model.store.rows import TABLES, EventRow, HeadRow, ObjectRow, TableName

_RETAIN_VERSIONS = timedelta(days=7)
_RETRACT_BATCH = 500
type _Field = pa.Field[Any]
type _Array = pa.Array[Any]
type _Chunked = pa.ChunkedArray[Any]


class TableStore:
    def __init__(self, root: Path) -> None:
        self._dir = root / "tables"

    def path(self, name: TableName) -> Path:
        return self._dir / f"{name}.lance"

    def create_all(self) -> None:
        for name, model in TABLES.items():
            path = self.path(name)
            if path.exists():
                self._add_missing_columns(name)
                continue
            try:
                lance.write_dataset(rows_to_table([], model), str(path))  # pyright: ignore[reportUnknownMemberType]
            except OSError:
                if not path.exists():
                    raise
                continue
            self._ensure_indexes(name)

    def dataset(self, name: TableName) -> lance.LanceDataset:
        if not self.path(name).exists():
            raise WorkspaceError(f"table {name!r} is missing from {self._dir}")
        return lance.dataset(str(self.path(name)))

    def insert_if_absent(self, name: TableName, rows: Sequence[ObjectRow | EventRow]) -> int:
        unique = list({row.id: row for row in rows}.values())
        if not unique:
            return 0
        table = rows_to_table(unique, TABLES[name])
        merge = self.dataset(name).merge_insert("id").when_not_matched_insert_all()
        result = merge.execute(table)  # pyright: ignore[reportUnknownMemberType]
        return int(result["num_inserted_rows"])

    def upsert_heads(self, heads: Sequence[HeadRow]) -> None:
        latest = list({(head.entity, head.key): head for head in heads}.values())
        if not latest:
            return
        table = rows_to_table(latest, HeadRow)
        merge = self.dataset("heads").merge_insert(["entity", "key"]).when_matched_update_all()
        merge.when_not_matched_insert_all().execute(table)  # pyright: ignore[reportUnknownMemberType]

    def retract_heads(self, refs: Iterable[tuple[str, str]]) -> int:
        by_entity: dict[str, list[str]] = {}
        for entity, key in refs:
            by_entity.setdefault(entity, []).append(key)
        dataset = self.dataset("heads")
        for entity, keys in by_entity.items():
            for start in range(0, len(keys), _RETRACT_BATCH):
                chunk = ", ".join(quote(key) for key in keys[start : start + _RETRACT_BATCH])
                dataset.delete(f"entity = {quote(entity)} AND key IN ({chunk})")
        return sum(len(keys) for keys in by_entity.values())

    def rows[M: BaseModel](self, name: TableName, model: type[M], filter: str | None = None) -> list[M]:  # noqa: A002
        return table_to_rows(self.dataset(name).to_table(filter=filter), model)

    def row[M: BaseModel](self, name: TableName, model: type[M], doc_sha256: str, row_id: str) -> M:
        [found] = self.rows(name, model, filter=f"doc_sha256 = {quote(doc_sha256)} AND id = {quote(row_id)}")
        return found

    def verify_schemas(self) -> None:
        for name, model in TABLES.items():
            stored, expected = self.dataset(name).schema, arrow_schema(model)
            if not stored.equals(expected):
                raise WorkspaceError(
                    f"table {name!r} schema drifted from its row model:\n{stored}\n!=\n{expected}"
                )

    def maintain(self) -> None:
        for name in TABLES:
            self._ensure_indexes(name)
            dataset = self.dataset(name)
            dataset.optimize.compact_files()
            if TABLES[name].indexed:
                dataset.optimize.optimize_indices()  # pyright: ignore[reportUnknownMemberType]
            dataset.cleanup_old_versions(older_than=_RETAIN_VERSIONS)

    def _add_missing_columns(self, name: TableName) -> None:
        stored, expected = self.dataset(name).schema, arrow_schema(TABLES[name])
        if stored.equals(expected):
            return
        plan = _check_additive_upgrade(stored, expected)
        if not plan.compatible:
            return
        if plan.required:
            raise WorkspaceError(
                f"table {name!r} lacks columns {plan.required} that are not nullable, "
                "so its rows cannot gain them"
            )
        if not plan.nested_changes:
            missing = cast("list[pa.Field[pa.DataType]]", list(expected))[len(stored) :]
            try:
                self.dataset(name).add_columns(missing)  # pyright: ignore[reportUnknownMemberType]
            except OSError:
                if not self.dataset(name).schema.equals(expected):
                    raise
            return
        padded = _pad_table(self.dataset(name).to_table(), expected)
        try:
            lance.write_dataset(padded, str(self.path(name)), schema=expected, mode="overwrite")  # pyright: ignore[reportUnknownMemberType]
        except OSError:
            if not self.dataset(name).schema.equals(expected):
                raise
        self._ensure_indexes(name)

    def _ensure_indexes(self, name: TableName) -> None:
        dataset = self.dataset(name)
        present = {tuple(index.field_names) for index in dataset.describe_indices()}
        for column in TABLES[name].indexed:
            if (column,) not in present:
                dataset.create_scalar_index(column, "BTREE")


@dataclass(frozen=True, slots=True)
class _UpgradePlan:
    compatible: bool
    required: tuple[str, ...]
    nested_changes: bool


_INCOMPATIBLE = _UpgradePlan(compatible=False, required=(), nested_changes=False)


def _check_additive_upgrade(stored: pa.Schema, expected: pa.Schema) -> _UpgradePlan:
    stored_fields = cast("list[_Field]", list(stored))
    expected_fields = cast("list[_Field]", list(expected))
    return _check_field_list(stored_fields, expected_fields, prefix="", nested=False)


def _check_field_list(
    stored_fields: Sequence[_Field],
    expected_fields: Sequence[_Field],
    *,
    prefix: str,
    nested: bool,
) -> _UpgradePlan:
    if len(stored_fields) > len(expected_fields):
        return _INCOMPATIBLE
    required: list[str] = []
    nested_changes = nested and len(stored_fields) < len(expected_fields)
    for sf, ef in zip(stored_fields, expected_fields[: len(stored_fields)], strict=True):
        if sf.name != ef.name or sf.nullable != ef.nullable:
            return _INCOMPATIBLE
        sub = _check_type(sf.type, ef.type, f"{prefix}{sf.name}")
        if not sub.compatible:
            return _INCOMPATIBLE
        required.extend(sub.required)
        nested_changes = nested_changes or sub.nested_changes
    required.extend(f"{prefix}{ef.name}" for ef in expected_fields[len(stored_fields) :] if not ef.nullable)
    return _UpgradePlan(compatible=True, required=tuple(required), nested_changes=nested_changes)


def _check_type(stored_t: pa.DataType, expected_t: pa.DataType, path: str) -> _UpgradePlan:
    if stored_t.equals(expected_t):
        return _UpgradePlan(compatible=True, required=(), nested_changes=False)
    if pa.types.is_struct(stored_t) and pa.types.is_struct(expected_t):
        return _check_field_list(
            cast("list[_Field]", list(stored_t)),
            cast("list[_Field]", list(expected_t)),
            prefix=f"{path}.",
            nested=True,
        )
    if (
        (pa.types.is_list(stored_t) and pa.types.is_list(expected_t))
        or (pa.types.is_large_list(stored_t) and pa.types.is_large_list(expected_t))
        or (
            pa.types.is_fixed_size_list(stored_t)
            and pa.types.is_fixed_size_list(expected_t)
            and stored_t.list_size == expected_t.list_size
        )
    ):
        sf = cast("Any", stored_t).value_field
        ef = cast("Any", expected_t).value_field
        if sf.name != ef.name or sf.nullable != ef.nullable:
            return _INCOMPATIBLE
        return _check_type(sf.type, ef.type, f"{path}.{sf.name}")
    return _INCOMPATIBLE


def _pad_table(table: pa.Table, expected: pa.Schema) -> pa.Table:
    columns: list[Any] = []
    stored_count = len(table.schema)
    for index, field in enumerate(cast("list[_Field]", list(expected))):
        if index < stored_count:
            columns.append(_pad_chunked(table.column(index), field.type))
        else:
            columns.append(pa.nulls(table.num_rows, type=field.type))
    return pa.table(columns, schema=expected)


def _pad_chunked(column: _Chunked, target: pa.DataType) -> _Chunked:
    if column.type.equals(target):
        return column
    pa_any: Any = pa
    if column.num_chunks == 0:
        return cast("_Chunked", pa_any.chunked_array([], type=target))
    return cast(
        "_Chunked", pa_any.chunked_array([_pad_array(chunk, target) for chunk in column.chunks], type=target)
    )


def _pad_array(array: _Array, target: pa.DataType) -> _Array:
    if array.type.equals(target):
        return array
    raw: Any = array
    mask = raw.is_null() if raw.null_count else None
    pa_any: Any = pa
    if pa.types.is_struct(target):
        target_fields = cast("list[_Field]", list(target))
        stored_count = len(cast("pa.StructType", array.type))
        children: list[Any] = [
            _pad_array(raw.field(i), field.type)
            if i < stored_count
            else pa.nulls(len(array), type=field.type)
            for i, field in enumerate(target_fields)
        ]
        return cast("_Array", pa_any.StructArray.from_arrays(children, fields=target_fields, mask=mask))
    if pa.types.is_list(target):
        return cast(
            "_Array",
            pa_any.ListArray.from_arrays(
                raw.offsets, _pad_array(raw.values, target.value_type), type=target, mask=mask
            ),
        )
    if pa.types.is_large_list(target):
        return cast(
            "_Array",
            pa_any.LargeListArray.from_arrays(
                raw.offsets, _pad_array(raw.values, target.value_type), type=target, mask=mask
            ),
        )
    if pa.types.is_fixed_size_list(target):
        flat = raw.values.slice(raw.offset * target.list_size, len(array) * target.list_size)
        return cast(
            "_Array",
            pa_any.FixedSizeListArray.from_arrays(
                _pad_array(flat, target.value_type), type=target, mask=mask
            ),
        )
    return array


def quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"
