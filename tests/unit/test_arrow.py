from datetime import date, datetime
from typing import Annotated, Literal

import pyarrow as pa
import pytest

from chaos_to_model.core.lineage import BBoxPrecision
from chaos_to_model.core.model import Frozen
from chaos_to_model.core.rights import RightsStatus
from chaos_to_model.store.arrow import INT32, LARGE_STRING, arrow_schema, rows_to_table, table_to_rows


class Inner(Frozen):
    x: float


class Sample(Frozen):
    name: str
    count: int
    small: Annotated[int, INT32]
    maybe_small: Annotated[int, INT32] | None
    body: Annotated[str, LARGE_STRING]
    flag: bool
    when: datetime
    status: RightsStatus
    precision: BBoxPrecision
    kind: Literal["a", "b"]
    tags: tuple[str, ...]
    span: tuple[int, int] | None
    inner: Inner
    inners: tuple[Inner, ...]


def test_schema_mapping() -> None:
    schema = arrow_schema(Sample)
    expected = pa.schema(
        [
            pa.field("name", pa.string(), nullable=False),
            pa.field("count", pa.int64(), nullable=False),
            pa.field("small", pa.int32(), nullable=False),
            pa.field("maybe_small", pa.int32(), nullable=True),
            pa.field("body", pa.large_string(), nullable=False),
            pa.field("flag", pa.bool_(), nullable=False),
            pa.field("when", pa.timestamp("us", tz="UTC"), nullable=False),
            pa.field("status", pa.string(), nullable=False),
            pa.field("precision", pa.string(), nullable=False),
            pa.field("kind", pa.string(), nullable=False),
            pa.field("tags", pa.list_(pa.field("item", pa.string(), nullable=False)), nullable=False),
            pa.field("span", pa.list_(pa.field("item", pa.int64(), nullable=True), 2), nullable=True),
            pa.field("inner", pa.struct([pa.field("x", pa.float64(), nullable=False)]), nullable=False),
            pa.field(
                "inners",
                pa.list_(
                    pa.field("item", pa.struct([pa.field("x", pa.float64(), nullable=False)]), nullable=False)
                ),
                nullable=False,
            ),
        ]
    )
    assert schema.equals(expected), f"\n{schema}\n!=\n{expected}"


def test_unsupported_type_raises() -> None:
    class Bad(Frozen):
        mapping: dict[str, int]

    with pytest.raises(TypeError, match="mapping"):
        arrow_schema(Bad)


def test_heterogeneous_tuple_raises() -> None:
    class Bad(Frozen):
        pair: tuple[int, str]

    with pytest.raises(TypeError, match="pair"):
        arrow_schema(Bad)


class Dated(Frozen):
    on: date
    maybe: date | None


def test_a_date_is_a_day_not_a_timestamp() -> None:
    expected = pa.schema(
        [pa.field("on", pa.date32(), nullable=False), pa.field("maybe", pa.date32(), nullable=True)]
    )
    assert arrow_schema(Dated).equals(expected)
    row = Dated(on=date(2026, 10, 8), maybe=None)
    assert table_to_rows(rows_to_table([row], Dated), Dated) == [row]
