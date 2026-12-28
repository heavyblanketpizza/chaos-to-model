import functools
import json
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from chaos_to_model.core.digest import canonical_json
from chaos_to_model.store.rows import LinearFeatures

if TYPE_CHECKING:
    from sklearn.feature_extraction.text import HashingVectorizer, SparseMatrix

MIN_SCORE = 0.0
MAX_SCORE = 5.0
_FORMAT = "c2m.linear/1"
_DTYPE = "<f4"
_DIGITS = 4


def library() -> str:
    return f"scikit-learn {version('scikit-learn')}"


def _matrix(features: LinearFeatures, texts: Sequence[str]) -> "SparseMatrix":
    return _vectorizer(
        features.ngram_min, features.ngram_max, features.n_features, lowercase=features.lowercase
    ).transform(list(texts))


@functools.lru_cache(maxsize=4)
def _vectorizer(ngram_min: int, ngram_max: int, n_features: int, *, lowercase: bool) -> "HashingVectorizer":
    from sklearn.feature_extraction.text import HashingVectorizer  # noqa: PLC0415

    return HashingVectorizer(
        analyzer="char_wb",
        ngram_range=(ngram_min, ngram_max),
        n_features=n_features,
        lowercase=lowercase,
        alternate_sign=False,
        norm="l2",
        dtype=np.float64,
    )


@dataclass(frozen=True, slots=True, eq=False)
class LinearScorer:
    features: LinearFeatures
    coef: NDArray[np.float32]
    intercept: float

    def score(self, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        raw: NDArray[np.float64] = (
            _matrix(self.features, texts) @ self.coef.astype(np.float64) + self.intercept
        )
        return [round(float(np.clip(value, MIN_SCORE, MAX_SCORE)), _DIGITS) for value in raw]

    def to_bytes(self) -> bytes:
        header = {
            "format": _FORMAT,
            "features": self.features.model_dump(mode="json"),
            "intercept": self.intercept,
            "dtype": _DTYPE,
            "count": int(self.coef.size),
        }
        return canonical_json(header) + b"\n" + self.coef.astype(_DTYPE).tobytes()

    @classmethod
    def from_bytes(cls, data: bytes) -> "LinearScorer":
        head, separator, body = data.partition(b"\n")
        try:
            raw_header: Any = json.loads(head)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError("not quality classifier weights: no JSON header") from error
        if not separator or not isinstance(raw_header, dict):
            raise ValueError(f"not quality classifier weights in {_FORMAT}")
        header = cast("dict[str, Any]", raw_header)
        if header.get("format") != _FORMAT:
            raise ValueError(f"not quality classifier weights in {_FORMAT}")
        features = LinearFeatures.model_validate(header["features"])
        coef = np.frombuffer(body, dtype=_DTYPE)
        if coef.size != header["count"] or coef.size != features.n_features:
            raise ValueError("quality classifier weights do not match their header")
        return cls(features=features, coef=coef.astype(np.float32), intercept=float(header["intercept"]))


def fit(texts: Sequence[str], scores: Sequence[int], features: LinearFeatures, alpha: float) -> LinearScorer:
    from sklearn.linear_model import Ridge  # noqa: PLC0415

    model = Ridge(alpha=alpha, solver="sparse_cg", tol=1e-6)
    model.fit(_matrix(features, texts), np.asarray(scores, dtype=np.float64))
    return LinearScorer(features, model.coef_.astype(np.float32), float(model.intercept_))
