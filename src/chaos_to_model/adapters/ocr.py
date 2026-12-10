import sys
from collections.abc import Sequence
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True, slots=True)
class OcrLine:
    text: str
    confidence: float
    box: tuple[float, float, float, float]


def recognize(image: Image.Image, languages: Sequence[str] | None = None) -> list[OcrLine]:
    if sys.platform == "darwin":
        from chaos_to_model.adapters import vision  # noqa: PLC0415

        return vision.recognize(image, languages)
    from chaos_to_model.adapters import rapid  # noqa: PLC0415

    return rapid.recognize(image, languages)


def supported_languages() -> tuple[str, ...]:
    if sys.platform == "darwin":
        from chaos_to_model.adapters import vision  # noqa: PLC0415

        return vision.supported_languages()
    from chaos_to_model.adapters import rapid  # noqa: PLC0415

    return rapid.supported_languages()


def ensure_models() -> None:
    if sys.platform == "darwin":
        return
    from chaos_to_model.adapters import rapid  # noqa: PLC0415

    rapid.ensure_models()


def read_drawn(word: str) -> tuple[str, ...]:
    image = Image.new("RGB", (480, 120), "white")
    ImageDraw.Draw(image).text((24, 24), word, fill="black", font=ImageFont.load_default(size=64))
    return tuple(line.text for line in recognize(image))
