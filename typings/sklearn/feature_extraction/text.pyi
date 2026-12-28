from collections.abc import Iterable
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

class SparseMatrix(Protocol):
    def __matmul__(self, other: NDArray[np.float64]) -> NDArray[np.float64]: ...

class HashingVectorizer:
    def __init__(
        self,
        *,
        analyzer: str = ...,
        ngram_range: tuple[int, int] = ...,
        n_features: int = ...,
        lowercase: bool = ...,
        alternate_sign: bool = ...,
        norm: str | None = ...,
        dtype: Any = ...,
    ) -> None: ...
    def transform(self, raw_documents: Iterable[str]) -> SparseMatrix: ...
