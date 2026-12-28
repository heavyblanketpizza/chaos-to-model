import numpy as np
from numpy.typing import NDArray
from sklearn.feature_extraction.text import SparseMatrix

class Ridge:
    coef_: NDArray[np.float64]
    intercept_: float
    def __init__(
        self, *, alpha: float = ..., solver: str = ..., tol: float = ...
    ) -> None: ...
    def fit(self, X: SparseMatrix, y: NDArray[np.float64]) -> Ridge: ...
