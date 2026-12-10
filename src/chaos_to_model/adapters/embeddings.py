from collections.abc import Sequence

import httpx
import numpy as np
from numpy.typing import NDArray

from chaos_to_model.core.errors import ConfigError


class Embedder:
    def __init__(self, base_url: str, model: str, *, batch: int, timeout_s: float) -> None:
        self.url = f"{base_url.rstrip('/')}/embeddings"
        self.model = model
        self.batch = batch
        self.timeout_s = timeout_s

    def __call__(self, texts: Sequence[str]) -> NDArray[np.float32]:
        found: list[list[float]] = []
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                for start in range(0, len(texts), self.batch):
                    chunk = list(texts[start : start + self.batch])
                    response = client.post(self.url, json={"model": self.model, "input": chunk})
                    response.raise_for_status()
                    data = sorted(response.json()["data"], key=lambda item: int(item["index"]))
                    if len(data) != len(chunk):
                        raise ConfigError(
                            f"the embedding model answered {len(data)} vectors for {len(chunk)}"
                        )
                    found.extend([float(value) for value in item["embedding"]] for item in data)
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
            raise ConfigError(f"the embedding model at {self.url} failed: {error}") from error
        if not found:
            return np.zeros((0, 0), dtype=np.float32)
        matrix = np.asarray(found, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return (matrix / np.where(norms == 0, 1, norms)).astype(np.float32)
