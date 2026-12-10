import hashlib
import json
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from typing import Any

from tests.stub_web import QuietHandler, serving

DIMENSIONS = 64
MODEL = "stub/embedding"


def bag_of_words(text: str) -> list[float]:
    vector = [0.0] * DIMENSIONS
    for word in text.lower().split():
        vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % DIMENSIONS] += 1.0
    return vector


@dataclass
class EmbeddingStub:
    base_url: str
    requests: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    vectors: int | None = None


@contextmanager
def stub_embeddings(models: Sequence[str] = (MODEL,)) -> Generator[EmbeddingStub]:
    state = EmbeddingStub(base_url="")

    class Handler(QuietHandler, BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_json(
                200, {"object": "list", "data": [{"id": model, "object": "model"} for model in models]}
            )

        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.requests.append(request)
            texts = list(request["input"])[: state.vectors] if state.vectors is not None else request["input"]
            data = [{"index": index, "embedding": bag_of_words(text)} for index, text in enumerate(texts)]
            self.send_json(200, {"object": "list", "data": data, "model": request["model"]})

    with serving(Handler) as origin:
        state.base_url = f"{origin}/v1"
        yield state
