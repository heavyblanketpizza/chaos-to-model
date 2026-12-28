from collections.abc import Iterator
from typing import Any

class Issues:
    errors: set[Any]
    warnings: set[Any]

class Context:
    issues: Issues

class Metadata:
    ctx: Context

class Dataset:
    metadata: Metadata
    def __init__(self, jsonld: str | dict[str, Any]) -> None: ...
    def records(self, record_set: str) -> Iterator[dict[str, Any]]: ...
