import time
from collections.abc import Callable

import pyarrow as pa
import pytest

from chaos_to_model.core.model import Frozen
from chaos_to_model.store.arrow import arrow_schema, rows_to_table, table_to_rows
from chaos_to_model.store.rows import (
    TABLES,
    DocumentRow,
    PageRow,
    PiiRow,
    SectionRow,
    SensitivityRow,
    SketchRow,
    make_event,
    make_object,
)
from chaos_to_model.store.rows import RightsRow as Rights
from tests import factories


def test_samples_cover_every_table() -> None:
    assert set(factories.SAMPLES) == set(TABLES)


@pytest.mark.parametrize(
    ("model", "build"),
    [(TABLES[name], build) for name, build in factories.SAMPLES.items()],
    ids=list(factories.SAMPLES),
)
def test_round_trip(model: type[Frozen], build: Callable[[], Frozen]) -> None:
    row = build()
    table = rows_to_table([row], model)
    assert table.schema.equals(arrow_schema(model))
    assert table_to_rows(table, model) == [row]


def test_large_string_annotation() -> None:
    assert _types(TABLES["parses"])["docling_json"] == pa.large_string()


def test_object_id_excludes_created_at_and_follows_producer_content_and_table() -> None:
    first = factories.page_row()
    time.sleep(0.002)
    second = factories.page_row()
    assert first.created_at != second.created_at
    assert first.id == second.id
    assert len(first.id) == 64
    assert factories.page_row(producer="a" * 64).id != factories.page_row(producer="b" * 64).id
    assert factories.page_row(page_no=2).id != first.id
    assert factories.document_row().id != first.id


def test_make_object_validates_content() -> None:
    with pytest.raises(ValueError, match="route"):
        make_object(
            PageRow,
            producer="p" * 64,
            **{**factories.page_row().model_dump(exclude={"id", "producer", "created_at"}), "route": "bogus"},
        )


def test_make_event_explicit_id() -> None:
    row = factories.rights_row()
    pinned = make_event(Rights, id="i" * 64, **row.model_dump(exclude={"id", "created_at"}))
    assert pinned.id == "i" * 64


def test_event_id_is_content_digest() -> None:
    assert factories.rights_row().id == factories.rights_row().id


def test_rows_to_table_empty() -> None:
    assert rows_to_table([], DocumentRow).num_rows == 0


def test_object_id_ignores_run_ids_in_lineage() -> None:
    first = factories.page_row()
    rerun_steps = tuple(step.model_copy(update={"run_id": "run-2"}) for step in first.lineage.steps)
    content = first.model_dump(exclude={"id", "producer", "created_at"})
    content["lineage"] = first.lineage.model_copy(update={"steps": rerun_steps})
    again = make_object(PageRow, producer=first.producer, **content)
    assert again.lineage.steps[0].run_id == "run-2"
    assert again.id == first.id


def _types(model: type[Frozen]) -> dict[str, pa.DataType]:
    schema = arrow_schema(model)
    return dict(zip(schema.names, schema.types, strict=True))


def test_sketch_signature_is_an_int64_list() -> None:
    item = pa.field("item", pa.int64(), nullable=False)
    assert _types(SketchRow)["signature"] == pa.list_(item)


def test_enums_are_stored_as_strings() -> None:
    assert _types(SectionRow)["kind"] == pa.string()
    assert _types(PiiRow)["kind"] == pa.string()
    assert _types(SensitivityRow)["level"] == pa.string()


def test_per_document_tables_are_indexed_by_document() -> None:
    indexed = {name: model.indexed for name, model in TABLES.items() if model.indexed}
    assert indexed.pop("generations") == ("producer",)
    assert indexed.pop("metadata_writes") == ("after_sha256",)
    assert set(indexed) == {
        "elements",
        "assets",
        "asset_owners",
        "figures",
        "figure_replies",
        "blocks",
        "chunks",
        "languages",
        "pii",
        "quality",
        "quality_scores",
        "contexts",
        "qa_pairs",
        "judgments",
        "descriptions",
        "vettings",
        "quality_labels",
    }
    assert set(indexed.values()) == {("doc_sha256",)}
