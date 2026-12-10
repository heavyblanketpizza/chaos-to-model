from collections.abc import Iterable
from typing import Literal, Self

from pydantic import field_validator, model_validator

from chaos_to_model.core.digest import is_digest
from chaos_to_model.core.model import Frozen

type BBoxPrecision = Literal["element", "page", "none"]


class BBox(Frozen):
    l: float  # noqa: E741
    t: float
    r: float
    b: float

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.l > self.r or self.t > self.b:
            raise ValueError(f"bbox edges must be ordered (l <= r, t <= b), got {self}")
        return self


class SourceRef(Frozen):
    doc_sha256: str
    page: int | None = None
    bbox: BBox | None = None
    bbox_precision: BBoxPrecision = "none"
    element_ref: str | None = None
    char_span: tuple[int, int] | None = None
    asset_sha256: str | None = None
    member_path: str | None = None

    @field_validator("doc_sha256")
    @classmethod
    def _digest(cls, value: str) -> str:
        if not is_digest(value):
            raise ValueError(f"doc_sha256 must be a lowercase hex SHA-256, got {value!r}")
        return value

    @field_validator("asset_sha256")
    @classmethod
    def _asset_digest(cls, value: str | None) -> str | None:
        if value is not None and not is_digest(value):
            raise ValueError(f"asset_sha256 must be a lowercase hex SHA-256, got {value!r}")
        return value

    @field_validator("char_span")
    @classmethod
    def _span(cls, value: tuple[int, int] | None) -> tuple[int, int] | None:
        if value is not None and not 0 <= value[0] <= value[1]:
            raise ValueError(f"char_span must satisfy 0 <= start <= end, got {value}")
        return value

    @model_validator(mode="after")
    def _located(self) -> Self:
        if self.bbox is not None:
            if self.page is None:
                raise ValueError("a bbox requires a page")
            if self.bbox_precision != "element":
                raise ValueError("a bbox requires bbox_precision 'element'")
        if self.bbox_precision == "element" and self.bbox is None:
            raise ValueError("'element' precision requires a bbox")
        if self.bbox_precision == "page" and self.page is None:
            raise ValueError("'page' precision requires a page")
        return self


class Step(Frozen):
    op: str
    op_version: int
    tool: str
    model: str | None
    config_sha256: str
    run_id: str


class Lineage(Frozen):
    sources: tuple[SourceRef, ...]
    steps: tuple[Step, ...]

    def extend(self, step: Step, sources: tuple[SourceRef, ...] | None = None) -> "Lineage":
        return Lineage(sources=self.sources if sources is None else sources, steps=(*self.steps, step))

    @classmethod
    def merge(cls, lineages: Iterable["Lineage"]) -> "Lineage":
        merged = list(lineages)
        if not merged:
            raise ValueError("a merged lineage needs at least one lineage")
        sources = dict.fromkeys(source for lineage in merged for source in lineage.sources)
        steps = dict.fromkeys(step for lineage in merged for step in lineage.steps)
        return cls(sources=tuple(sources), steps=tuple(steps))
