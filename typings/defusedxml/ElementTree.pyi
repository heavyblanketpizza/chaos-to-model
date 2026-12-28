from collections.abc import Iterator, Sequence
from typing import Any
from xml.etree.ElementTree import Element, ParseError

def fromstring(text: str | bytes) -> Element: ...
def iterparse(
    source: Any, events: Sequence[str] | None = None
) -> Iterator[tuple[str, Any]]: ...

__all__ = ["Element", "ParseError", "fromstring", "iterparse"]
