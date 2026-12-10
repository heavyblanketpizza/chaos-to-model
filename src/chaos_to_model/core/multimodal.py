import math
import re
from enum import StrEnum
from typing import Literal, Self

from pydantic import field_validator, model_validator

from chaos_to_model.core.digest import is_digest
from chaos_to_model.core.model import Frozen

type MiningPolicy = Literal["allowed", "notAllowed", "constrained", "unspecified"]

_POLICY_RANK: dict[MiningPolicy, int] = {
    "unspecified": 0,
    "allowed": 1,
    "constrained": 2,
    "notAllowed": 3,
}

_CITATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("figure", re.compile(r"\b(?:fig(?:ure)?s?\.?)\s*(\d+(?:\.\d+)*[a-z]?)(?![A-Za-z0-9])", re.IGNORECASE)),
    ("table", re.compile(r"\b(?:table|tableau)s?\.?\s*(\d+(?:\.\d+)*[a-z]?)(?![A-Za-z0-9])", re.IGNORECASE)),
    ("figure", re.compile(r"그림\s*(\d+(?:[-.]\d+)*)")),
    ("table", re.compile(r"표\s*(\d+(?:[-.]\d+)*)")),
    ("figure", re.compile(r"图\s*(\d+(?:[-.]\d+)*)")),
    ("table", re.compile(r"表\s*(\d+(?:[-.]\d+)*)")),
)


class AssetRole(StrEnum):
    FIGURE = "figure"
    CHART = "chart"
    TABLE = "table"
    FORMULA = "formula"
    DIAGRAM = "diagram"
    SEAL = "seal"
    PAGE = "page"


class NormBBox(Frozen):
    """Canonical top-left bounding box normalized to [0.0, 1.0]."""

    l: float  # noqa: E741
    t: float
    r: float
    b: float

    @model_validator(mode="after")
    def _bounds(self) -> Self:
        edges = (self.l, self.t, self.r, self.b)
        if not all(math.isfinite(edge) and 0.0 <= edge <= 1.0 for edge in edges):
            raise ValueError(f"normalized bbox edges must lie in [0.0, 1.0], got {self}")
        if self.l > self.r or self.t > self.b:
            raise ValueError(f"normalized bbox edges must be ordered (l <= r, t <= b), got {self}")
        return self

    @property
    def area(self) -> float:
        return (self.r - self.l) * (self.b - self.t)

    @classmethod
    def from_frame(cls, bbox: tuple[float, float, float, float], width: float, height: float) -> "NormBBox":
        if width <= 0 or height <= 0:
            raise ValueError(f"frame dimensions must be positive, got ({width}, {height})")
        left = min(max(bbox[0] / width, 0.0), 1.0)
        top = min(max(bbox[1] / height, 0.0), 1.0)
        right = min(max(bbox[2] / width, left), 1.0)
        bottom = min(max(bbox[3] / height, top), 1.0)
        return cls(l=round(left, 6), t=round(top, 6), r=round(right, 6), b=round(bottom, 6))

    def padded(self, margin_x: float = 0.015, margin_y: float = 0.015) -> "NormBBox":
        return NormBBox(
            l=round(max(0.0, self.l - margin_x), 6),
            t=round(max(0.0, self.t - margin_y), 6),
            r=round(min(1.0, self.r + margin_x), 6),
            b=round(min(1.0, self.b + margin_y), 6),
        )

    def to_1000(self) -> tuple[int, int, int, int]:
        """Project to [0, 1000] integer coordinates (Qwen3-VL, Gemma 4)."""
        return (round(self.l * 1000), round(self.t * 1000), round(self.r * 1000), round(self.b * 1000))

    def to_500(self) -> tuple[int, int, int, int]:
        """Project to [0, 500] discrete coordinates (DocLang / Granite-Docling)."""
        return (round(self.l * 500), round(self.t * 500), round(self.r * 500), round(self.b * 500))

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        """Project to pixel coordinates for cropping or pixel-space trainers (Qwen2.5-VL)."""
        left = min(max(0, round(self.l * width)), max(0, width - 1))
        top = min(max(0, round(self.t * height)), max(0, height - 1))
        right = min(width, max(left + 1, round(self.r * width)))
        bottom = min(height, max(top + 1, round(self.b * height)))
        return (left, top, right, bottom)

    def iou(self, other: "NormBBox") -> float:
        inter_l = max(self.l, other.l)
        inter_t = max(self.t, other.t)
        inter_r = min(self.r, other.r)
        inter_b = min(self.b, other.b)
        if inter_r <= inter_l or inter_b <= inter_t:
            return 0.0
        inter = (inter_r - inter_l) * (inter_b - inter_t)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0


class Segment(Frozen):
    """Arrow-storable tagged segment representing ordered prose or a native visual asset."""

    kind: Literal["text", "asset"]
    text: str | None = None
    element_ref: str | None = None
    asset_sha256: str | None = None
    role: AssetRole | None = None
    caption_text: str | None = None
    raw_bbox: NormBBox | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.kind == "text":
            if self.text is None:
                raise ValueError("a text segment requires text")
            if self.asset_sha256 is not None or self.role is not None:
                raise ValueError("a text segment must not carry asset fields")
        else:
            if self.asset_sha256 is None or not is_digest(self.asset_sha256):
                raise ValueError(
                    f"an asset segment requires a valid SHA-256 digest, got {self.asset_sha256!r}"
                )
            if self.role is None:
                raise ValueError("an asset segment requires a role")
            if self.text is not None:
                raise ValueError("an asset segment must not carry prose text")
        return self


def text_segment(text: str, *, element_ref: str | None = None) -> Segment:
    return Segment(kind="text", text=text, element_ref=element_ref)


def asset_segment(
    asset_sha256: str,
    role: AssetRole,
    *,
    caption_text: str = "",
    raw_bbox: NormBBox | None = None,
    element_ref: str | None = None,
) -> Segment:
    return Segment(
        kind="asset",
        element_ref=element_ref,
        asset_sha256=asset_sha256,
        role=role,
        caption_text=caption_text or None,
        raw_bbox=raw_bbox,
    )


class VisualEvidence(Frozen):
    """Visual grounding citation pointing to an extracted asset and optional region or point."""

    asset_sha256: str
    bbox: NormBBox | None = None
    point_xy: tuple[float, float] | None = None
    label: str | None = None

    @field_validator("asset_sha256")
    @classmethod
    def _digest(cls, value: str) -> str:
        if not is_digest(value):
            raise ValueError(f"asset_sha256 must be a lowercase hex SHA-256, got {value!r}")
        return value

    @field_validator("point_xy")
    @classmethod
    def _point(cls, value: tuple[float, float] | None) -> tuple[float, float] | None:
        if value is not None and not (0.0 <= value[0] <= 1.0 and 0.0 <= value[1] <= 1.0):
            raise ValueError(f"point_xy must lie in [0.0, 1.0], got {value}")
        return value


def strictest_policy(doc_policy: MiningPolicy, asset_policy: MiningPolicy) -> MiningPolicy:
    return doc_policy if _POLICY_RANK[doc_policy] >= _POLICY_RANK[asset_policy] else asset_policy


def citation_targets(text: str) -> tuple[tuple[str, str], ...]:
    """Extract normalized (kind, number) callouts such as ('figure', '3') or ('table', '2')."""
    found: dict[tuple[str, str], None] = {}
    for kind, pattern in _CITATION_PATTERNS:
        for match in pattern.finditer(text):
            found[(kind, match.group(1).lower())] = None
    return tuple(found)


def estimated_image_tokens(width: int, height: int, *, patch: int = 32) -> int:
    """Estimate vision tokens using merged-patch NaViT sizing (32 px default for Qwen3-VL/Gemma 4)."""
    if width <= 0 or height <= 0 or patch <= 0:
        return 0
    return math.ceil(width / patch) * math.ceil(height / patch)
