import hashlib
import re
from collections.abc import Mapping
from pathlib import Path
from typing import NewType, cast

import rfc8785
from pydantic import BaseModel

Digest = NewType("Digest", str)

type JSONValue = str | int | float | bool | list[JSONValue] | dict[str, JSONValue] | None

_DIGEST = re.compile(r"[0-9a-f]{64}")


def is_digest(text: str) -> bool:
    return _DIGEST.fullmatch(text) is not None


def canonical_json(value: object) -> bytes:
    try:
        return rfc8785.dumps(_jsonable(value))
    except rfc8785.CanonicalizationError as error:
        raise ValueError(f"value has no canonical JSON form: {error}") from error


def digest_of(value: object) -> Digest:
    return Digest(hashlib.sha256(canonical_json(value)).hexdigest())


def sha256_file(path: Path, chunk: int = 1 << 20) -> Digest:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(chunk):
            hasher.update(block)
    return Digest(hasher.hexdigest())


def _jsonable(value: object) -> JSONValue:
    match value:
        case BaseModel():
            return cast("dict[str, JSONValue]", value.model_dump(mode="json"))
        case Mapping():
            items: Mapping[object, object] = value  # pyright: ignore[reportUnknownVariableType]
            mapping: dict[str, JSONValue] = {}
            for key, item in items.items():
                if not isinstance(key, str):
                    raise TypeError("value has no canonical JSON form: mapping keys must be strings")
                mapping[key] = _jsonable(item)
            return mapping
        case list() | tuple():
            sequence: list[object] | tuple[object, ...] = value  # pyright: ignore[reportUnknownVariableType]
            return [_jsonable(item) for item in sequence]
        case str() | int() | float() | bool() | None:
            return value
        case _:
            raise TypeError(f"value has no canonical JSON form: unsupported type {type(value).__name__}")
