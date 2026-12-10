import pytest
from pydantic import ValidationError

from chaos_to_model.core.lineage import Lineage, SourceRef, Step

SHA = "a" * 64


def _step(op: str) -> Step:
    return Step(op=op, op_version=1, tool="test@1", model=None, config_sha256="b" * 64, run_id="run-1")


BOX = {"l": 0, "t": 0, "r": 1, "b": 1}


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"bbox": BOX, "bbox_precision": "element"}, "bbox requires a page"),
        ({"page": 1, "bbox": BOX, "bbox_precision": "page"}, "bbox requires bbox_precision 'element'"),
        ({"bbox_precision": "page"}, "'page' precision requires a page"),
        ({"page": 1, "bbox_precision": "element"}, "'element' precision requires a bbox"),
        ({"doc_sha256": "not-a-digest"}, "SHA-256"),
        ({"page": 1, "bbox": {**BOX, "l": 10, "r": 5}, "bbox_precision": "element"}, "edges must be ordered"),
        ({"char_span": (5, 2)}, "char_span"),
    ],
)
def test_a_source_that_cannot_be_located_is_rejected(fields: dict[str, object], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        SourceRef.model_validate({"doc_sha256": SHA, **fields})


def test_extend_appends_step_and_keeps_sources() -> None:
    sources = (SourceRef(doc_sha256=SHA, page=1, bbox_precision="page"),)
    base = Lineage(sources=sources, steps=(_step("parse"),))
    extended = base.extend(_step("flatten"))
    assert extended.sources == sources
    assert [step.op for step in extended.steps] == ["parse", "flatten"]
    assert [step.op for step in base.steps] == ["parse"]


def test_extend_replaces_sources_when_given() -> None:
    base = Lineage(sources=(SourceRef(doc_sha256=SHA),), steps=())
    narrowed = (SourceRef(doc_sha256=SHA, page=3, bbox_precision="page"),)
    assert base.extend(_step("flatten"), sources=narrowed).sources == narrowed


def test_merge_dedupes_sources_and_orders_steps() -> None:
    s1 = SourceRef(doc_sha256=SHA, page=1, bbox_precision="page")
    s2 = SourceRef(doc_sha256=SHA, page=2, bbox_precision="page")
    a, b, c = _step("a"), _step("b"), _step("c")
    merged = Lineage.merge([Lineage(sources=(s1,), steps=(a, b)), Lineage(sources=(s1, s2), steps=(b, c))])
    assert merged == Lineage(sources=(s1, s2), steps=(a, b, c))


def test_merge_of_one_is_identity() -> None:
    single = Lineage(sources=(SourceRef(doc_sha256=SHA),), steps=(_step("a"),))
    assert Lineage.merge([single]) == single


def test_merge_of_nothing_is_an_error() -> None:
    with pytest.raises(ValueError, match="at least one"):
        Lineage.merge([])
