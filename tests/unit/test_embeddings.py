import numpy as np
import pytest

from chaos_to_model.adapters.embeddings import Embedder
from chaos_to_model.core.errors import ConfigError
from tests.stub_embeddings import MODEL, bag_of_words, stub_embeddings


def test_texts_are_embedded_in_batches_in_order_at_unit_length() -> None:
    texts = ["one two", "three", "one two", "four five six", "seven"]
    with stub_embeddings() as stub:
        vectors = Embedder(stub.base_url, MODEL, batch=2, timeout_s=10.0)(texts)
    assert len(stub.requests) == 3
    assert {request["model"] for request in stub.requests} == {MODEL}
    assert vectors.shape == (5, len(bag_of_words("x")))
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert np.allclose(vectors[0], vectors[2])
    assert float(vectors[0] @ vectors[1]) < 1.0


def test_a_server_that_answers_too_few_vectors_or_none_is_refused() -> None:
    with stub_embeddings() as stub:
        stub.vectors = 1
        with pytest.raises(ConfigError, match="1 vectors for 2"):
            Embedder(stub.base_url, MODEL, batch=8, timeout_s=10.0)(["a", "b"])
        url = stub.base_url
    with pytest.raises(ConfigError, match="failed"):
        Embedder(url, MODEL, batch=8, timeout_s=1.0)(["a"])
    assert Embedder(url, MODEL, batch=8, timeout_s=1.0)([]).shape == (0, 0)
