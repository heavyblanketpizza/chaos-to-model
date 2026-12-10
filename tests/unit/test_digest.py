import hashlib
import json
import os
import random
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from chaos_to_model.core.digest import canonical_json, digest_of, is_digest, sha256_file
from chaos_to_model.core.model import Frozen

_json_scalars = st.one_of(
    st.integers(min_value=-(2**53) + 1, max_value=2**53 - 1), st.text(), st.booleans(), st.none()
)


@given(st.dictionaries(st.text(), _json_scalars, max_size=12), st.randoms())
def test_canonical_json_key_order_invariant(mapping: dict[str, object], rnd: random.Random) -> None:
    items = list(mapping.items())
    rnd.shuffle(items)
    assert canonical_json(dict(items)) == canonical_json(mapping)


@pytest.mark.parametrize(
    ("value", "error", "match"),
    [
        (float("nan"), ValueError, "canonical JSON"),
        (float("inf"), ValueError, "canonical JSON"),
        ({"x": [float("-inf")]}, ValueError, "canonical JSON"),
        ({"mtime_ns": 1_791_382_890_000_000_000}, ValueError, "canonical JSON"),
        ({1: "x"}, TypeError, "mapping keys must be strings"),
        ({"x": {1, 2}}, TypeError, "unsupported type set"),
    ],
    ids=["nan", "infinity", "nested infinity", "unsafe integer", "non-string key", "set"],
)
def test_canonical_json_rejects_what_has_no_canonical_form(
    value: object, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        canonical_json(value)


def test_digest_of_known_vector() -> None:
    assert digest_of({"a": 1}) == hashlib.sha256(b'{"a":1}').hexdigest()


def test_canonical_json_accepts_models() -> None:
    class Point(Frozen):
        y: int
        x: int

    assert canonical_json(Point(y=2, x=1)) == b'{"x":1,"y":2}'
    assert json.loads(canonical_json([Point(y=2, x=1)])) == [{"x": 1, "y": 2}]


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    data = os.urandom(3 * 1024 * 1024 + 7)
    path = tmp_path / "blob.bin"
    path.write_bytes(data)
    assert sha256_file(path, chunk=64 * 1024) == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize(
    ("text", "expected"),
    [("a" * 64, True), ("A" * 64, False), ("a" * 63, False), ("g" * 64, False), ("", False)],
)
def test_is_digest(text: str, expected: bool) -> None:
    assert is_digest(text) is expected
