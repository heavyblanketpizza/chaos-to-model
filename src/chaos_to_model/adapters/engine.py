import sys
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Engine:
    name: str
    tool: str
    model: str
    keys: tuple[str, ...]
    binding: tuple[str, ...] = ()


_APPLE_VISION = Engine(
    name="Apple Vision",
    tool="macos",
    model="apple-vision",
    keys=("macos",),
    binding=("pyobjc-framework-vision",),
)
_RAPIDOCR = Engine(name="RapidOCR", tool="rapidocr", model="pp-ocr", keys=("rapidocr", "torch"))
_NATURAL_LANGUAGE = Engine(
    name="Apple NaturalLanguage",
    tool="macos",
    model="apple-naturallanguage",
    keys=("macos",),
    binding=("pyobjc-framework-naturallanguage",),
)
_LINGUA = Engine(
    name="Lingua",
    tool="lingua-language-detector",
    model="lingua",
    keys=("lingua-language-detector", "hanzidentifier"),
)

OCR = _APPLE_VISION if sys.platform == "darwin" else _RAPIDOCR
LANGUAGE = _NATURAL_LANGUAGE if sys.platform == "darwin" else _LINGUA
