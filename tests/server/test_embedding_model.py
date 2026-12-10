from pathlib import Path

import numpy as np
import pytest

from chaos_to_model.config import default_config_toml, load_config

pytestmark = [pytest.mark.server, pytest.mark.darwin]

TASK = "Given a web search query, retrieve relevant passages that answer the query"
QUERIES = [
    f"Instruct: {TASK}\nQuery:{query}" for query in ("What is the capital of China?", "Explain gravity")
]
PASSAGES = [
    "The capital of China is Beijing.",
    (
        "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects "
        "and is responsible for the movement of planets around the sun."
    ),
]
SCORES = [[0.81, 0.17], [0.08, 0.65]]


def test_the_model_cards_example_scores_as_calibrated(tmp_path: Path) -> None:
    from chaos_to_model.adapters.mlx_embedding import load_embedder  # noqa: PLC0415

    path = tmp_path / "c2m.toml"
    path.write_text(default_config_toml(), encoding="utf-8")
    config = load_config(path).decontamination.embedding
    embed = load_embedder(config.model, config.revision)
    vectors = np.asarray([embed(text).vector for text in QUERIES + PASSAGES])
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)
    assert np.allclose(vectors[:2] @ vectors[2:].T, SCORES, atol=0.02)
    assert embed.tokens("x" * 100_000)[-1] == embed.tokens("x")[-1], "a long text keeps its end token"
    assert len(embed.tokens("x " * 100_000)) == 8192
