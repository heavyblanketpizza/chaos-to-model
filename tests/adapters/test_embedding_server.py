import base64
import struct
import sys
import threading
import types
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import httpx
import numpy as np
import pytest

from chaos_to_model.adapters.embedding_server import Embedding, EmbeddingServer
from chaos_to_model.adapters.embeddings import Embedder
from chaos_to_model.adapters.generator import probe_model
from chaos_to_model.config import EmbeddingScreenConfig, load_config
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.workspace import Workspace, embedding_server

MODEL = "fake/embedding"


class FakeEmbedder:
    revision = "0" * 40

    def __init__(self) -> None:
        self.asked: list[str] = []

    def __call__(self, text: str) -> Embedding:
        if "boom" in text:
            raise RuntimeError("the model failed")
        self.asked.append(text)
        return Embedding(vector=[float(len(text)), float(text.count(" ")), 1.0], tokens=len(text.split()) + 1)


@contextmanager
def serving(base_url: str = "http://127.0.0.1:0/v1") -> Generator[tuple[EmbeddingServer, FakeEmbedder]]:
    embedder = FakeEmbedder()
    with EmbeddingServer(embedder, MODEL, base_url) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield server, embedder
        finally:
            server.shutdown()
            thread.join()


def test_c2m_finds_the_model_and_gets_a_vector_for_each_text_in_order() -> None:
    texts = ["one", "two words", "three more words", "one"]
    with serving() as (server, embedder):
        assert server.url.endswith("/v1")
        assert probe_model(server.url, MODEL) == (True, f"{server.url} serves {MODEL}")
        assert not probe_model(server.url, "another/model")[0]
        vectors = Embedder(server.url, MODEL, batch=3, timeout_s=10.0)(texts)
    assert embedder.asked == texts, "one text at a time, in order"
    assert vectors.shape == (4, 3)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert np.allclose(vectors[0], vectors[3])


def test_an_answer_has_the_openai_shape() -> None:
    with serving() as (server, _):
        answer = httpx.post(f"{server.url}/embeddings", json={"model": MODEL, "input": ["a b", "c"]}).json()
        single = httpx.post(f"{server.url}/embeddings", json={"input": "a b", "encoding_format": None}).json()
        models = httpx.get(f"{server.url}/models").json()
    assert answer == {
        "object": "list",
        "model": MODEL,
        "data": [
            {"object": "embedding", "index": 0, "embedding": [3.0, 1.0, 1.0]},
            {"object": "embedding", "index": 1, "embedding": [1.0, 0.0, 1.0]},
        ],
        "usage": {"prompt_tokens": 5, "total_tokens": 5},
    }
    assert single["data"] == answer["data"][:1], "a lone text is a list of one"
    assert [entry["id"] for entry in models["data"]] == [MODEL]


def test_base64_vectors_are_little_endian_float32s() -> None:
    with serving() as (server, _):
        answer = httpx.post(
            f"{server.url}/embeddings", json={"model": MODEL, "input": "a b", "encoding_format": "base64"}
        ).json()
    assert struct.unpack("<3f", base64.b64decode(answer["data"][0]["embedding"])) == (3.0, 1.0, 1.0)


@pytest.mark.parametrize(
    ("body", "status", "message"),
    [
        ({"model": "another/model", "input": "a"}, 404, "not served here"),
        ({"model": MODEL, "input": []}, 400, "non-empty list of texts"),
        ({"model": MODEL, "input": [1, 2]}, 400, "non-empty list of texts"),
        ({"model": MODEL, "input": "a", "encoding_format": "int8"}, 400, "encoding_format"),
        ({"model": MODEL, "input": "a", "dimensions": 2}, 400, "dimensions"),
        (["not", "an", "object"], 400, "JSON object"),
        ({"model": MODEL, "input": ["fine", "boom"]}, 500, "the model failed"),
    ],
)
def test_a_request_it_cannot_answer_gets_an_openai_error(body: object, status: int, message: str) -> None:
    with serving() as (server, _):
        response = httpx.post(f"{server.url}/embeddings", json=body)
        after = httpx.post(f"{server.url}/embeddings", json={"model": MODEL, "input": "still here"})
    assert response.status_code == status
    assert message in response.json()["error"]["message"]
    assert after.status_code == 200, "a failed request does not stop the server"


def test_only_the_base_urls_paths_are_served() -> None:
    with serving("http://127.0.0.1:0/api/v2/") as (server, _):
        assert server.url.endswith("/api/v2")
        assert probe_model(server.url, MODEL)[0]
        assert httpx.get(server.url.removesuffix("/api/v2") + "/v1/models").status_code == 404
        assert httpx.post(f"{server.url}/chat/completions", json={}).status_code == 404
        assert httpx.post(f"{server.url}/embeddings", content=b"{").status_code == 400


def test_a_url_it_cannot_listen_at_is_a_config_error() -> None:
    with pytest.raises(ConfigError, match="http:// URL"):
        EmbeddingServer(FakeEmbedder(), MODEL, "https://127.0.0.1:8004/v1")
    with serving() as (server, _), pytest.raises(ConfigError, match="cannot listen"):
        EmbeddingServer(FakeEmbedder(), MODEL, server.url)


def test_the_workspace_serves_what_its_config_names(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    loaded: list[tuple[str, str | None]] = []

    def load_embedder(model: str, revision: str | None) -> FakeEmbedder:
        loaded.append((model, revision))
        return FakeEmbedder()

    fake = types.ModuleType("chaos_to_model.adapters.mlx_embedding")
    fake.load_embedder = load_embedder  # pyright: ignore[reportAttributeAccessIssue]
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    monkeypatch.setattr(sys, "platform", "darwin")
    config = load_config(Workspace.init(tmp_path).root / "c2m.toml").decontamination.embedding
    assert config.base_url == EmbeddingScreenConfig().base_url == "http://127.0.0.1:8004/v1"
    with embedding_server(config.model_copy(update={"base_url": "http://127.0.0.1:0/v1"})) as server:
        assert server.model == config.model
    assert loaded == [(config.model, config.revision)]
    assert config.revision == EmbeddingScreenConfig().revision is not None, "the calibrated snapshot"
    assert EmbeddingScreenConfig(model="another/model").revision is None, "another model is unpinned"

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        "chaos_to_model.adapters.accelerators.mlx_backend",
        lambda: (True, "mlx 0.32.4 on Device(cpu, 0)"),
    )
    with embedding_server(config.model_copy(update={"base_url": "http://127.0.0.1:0/v1"})) as server:
        assert server.model == config.model

    monkeypatch.setattr(
        "chaos_to_model.adapters.accelerators.mlx_backend",
        lambda: (False, "MLX is not installed; `uv sync --extra cuda` on a GPU, `--extra cpu` without one"),
    )
    with pytest.raises(ConfigError, match="MLX is not installed"):
        embedding_server(config)
