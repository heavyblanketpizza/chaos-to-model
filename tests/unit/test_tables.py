import shutil
from pathlib import Path

import lance
import pyarrow as pa
import pytest

from chaos_to_model.core.errors import WorkspaceError
from chaos_to_model.store.arrow import arrow_schema
from chaos_to_model.store.rows import TABLES, HeadRow, PageRow, TableName
from chaos_to_model.store.tables import TableStore
from tests import factories


@pytest.fixture
def store(tmp_path: Path) -> TableStore:
    tables = TableStore(tmp_path)
    tables.create_all()
    return tables


def test_create_all_makes_empty_tables(store: TableStore) -> None:
    for name in TABLES:
        assert store.dataset(name).count_rows() == 0


def test_create_all_is_idempotent(store: TableStore) -> None:
    store.insert_if_absent("pages", [factories.page_row()])
    store.create_all()
    assert store.dataset("pages").count_rows() == 1


def test_insert_if_absent_is_idempotent_within_and_across_batches(store: TableStore) -> None:
    rows = [factories.page_row(1), factories.page_row(2), factories.page_row(1)]
    assert store.insert_if_absent("pages", rows) == 2
    assert store.insert_if_absent("pages", rows) == 0
    assert store.insert_if_absent("pages", []) == 0
    assert store.dataset("pages").count_rows() == 2


def test_rows_round_trip_with_filter(store: TableStore) -> None:
    store.insert_if_absent("pages", [factories.page_row(1), factories.page_row(2)])
    rows = store.rows("pages", PageRow, filter="page_no = 2")
    assert [row.page_no for row in rows] == [2]


def test_heads_upsert_replaces_producer_and_the_last_write_in_a_batch_wins(store: TableStore) -> None:
    first = factories.head_row()
    store.upsert_heads([first])
    store.upsert_heads([first.model_copy(update={"producer": "q" * 64})])
    assert [(head.key, head.producer) for head in store.rows("heads", HeadRow)] == [(first.key, "q" * 64)]
    store.upsert_heads([first, first.model_copy(update={"producer": "z" * 64})])
    assert [head.producer for head in store.rows("heads", HeadRow)] == ["z" * 64]


def test_schema_drift_detected(store: TableStore, tmp_path: Path) -> None:
    drifted = pa.table({"id": ["x"]})
    lance.write_dataset(drifted, str(tmp_path / "tables" / "pages.lance"), mode="overwrite")  # pyright: ignore[reportUnknownMemberType]
    with pytest.raises(WorkspaceError, match="pages"):
        store.verify_schemas()


def test_missing_table_is_workspace_error(tmp_path: Path) -> None:
    with pytest.raises(WorkspaceError, match="pages"):
        TableStore(tmp_path).dataset("pages")


def test_maintain_compacts_and_keeps_rows(store: TableStore) -> None:
    for page in range(1, 6):
        store.insert_if_absent("pages", [factories.page_row(page)])
    store.maintain()
    assert store.dataset("pages").count_rows() == 5


def test_create_all_adds_missing_tables_to_an_older_workspace(store: TableStore) -> None:
    shutil.rmtree(store.path("blocks"))
    store.create_all()
    store.verify_schemas()
    assert store.dataset("blocks").count_rows() == 0


def test_create_all_tolerates_a_concurrent_creator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = TableStore(tmp_path)
    real = lance.write_dataset  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]

    def racing(data: pa.Table, uri: str, *_args: object, **_kwargs: object) -> object:
        real(data, uri)
        raise OSError(f"Dataset already exists: {uri}")

    monkeypatch.setattr(lance, "write_dataset", racing)
    store.create_all()
    store.verify_schemas()


def test_create_all_still_raises_other_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(*_args: object, **_kwargs: object) -> object:
        raise OSError("disk full")

    monkeypatch.setattr(lance, "write_dataset", failing)
    with pytest.raises(OSError, match="disk full"):
        TableStore(tmp_path).create_all()


def test_indexed_columns_get_btree_indexes(store: TableStore) -> None:
    [index] = store.dataset("blocks").describe_indices()
    assert (list(index.field_names), index.index_type) == (["doc_sha256"], "BTree")


def test_maintain_creates_missing_indexes(store: TableStore) -> None:
    store.dataset("blocks").drop_index("doc_sha256_idx")
    assert store.dataset("blocks").describe_indices() == []
    store.maintain()
    indexes = store.dataset("blocks").describe_indices()
    assert [list(index.field_names) for index in indexes] == [["doc_sha256"]]


def _rewrite_without(store: TableStore, name: TableName, *columns: str) -> None:
    row = factories.SAMPLES[name]().model_dump()
    older = pa.Table.from_pylist([row], schema=arrow_schema(TABLES[name])).drop_columns(list(columns))
    lance.write_dataset(older, str(store.path(name)), mode="overwrite")  # pyright: ignore[reportUnknownMemberType]


_CATALOG_HINTS = (
    "title_source",
    "creator_tool",
    "pdf_producer",
    "created",
    "modified",
    "subject",
    "keywords",
)
_ADDED_TO_RIGHTS = ("jurisdiction", "acquisition_method", "acquisition_path", "use_profile", "destroyed_at")


def test_create_all_refuses_a_missing_required_column(store: TableStore) -> None:
    _rewrite_without(store, "pages", "route_reason")
    with pytest.raises(WorkspaceError, match=r"pages.*route_reason"):
        store.create_all()


def test_column_upgrade_tolerates_a_concurrent_upgrader(
    store: TableStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    _rewrite_without(store, "rights", *_ADDED_TO_RIGHTS)
    real = lance.LanceDataset.add_columns  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]

    def raced(self: lance.LanceDataset, *args: object, **kwargs: object) -> None:
        real(self, *args, **kwargs)  # pyright: ignore[reportArgumentType]
        raise OSError("Commit conflict: the schema changed concurrently")

    monkeypatch.setattr(lance.LanceDataset, "add_columns", raced)
    store.create_all()
    store.verify_schemas()


@pytest.mark.parametrize(
    ("name", "columns"),
    [
        ("rights", _ADDED_TO_RIGHTS),
        ("compositions", ("page_frames",)),
        ("blocks", ("page_starts", "segments", "asset_ids")),
        ("chunks", ("segments", "asset_ids")),
        ("contexts", ("segments", "asset_ids")),
        ("catalog", ("identifiers", "aipref", "composition", *_CATALOG_HINTS)),
        ("works", ("near_members", "composition")),
        ("qa_pairs", ("rationale", "partner_context_id", "partner_doc_sha256", "partner_evidence")),
    ],
)
def test_create_all_adds_nullable_and_nested_columns_that_older_rows_read_as_null(
    store: TableStore, name: TableName, columns: tuple[str, ...]
) -> None:
    _rewrite_without(store, name, *columns)
    store.create_all()
    store.verify_schemas()
    [row] = store.rows(name, TABLES[name])
    assert all(getattr(row, column) is None for column in columns)
