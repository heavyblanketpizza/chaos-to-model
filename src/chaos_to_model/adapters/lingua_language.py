# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportMissingTypeStubs=false

import functools
from collections.abc import Mapping

from hanzidentifier import helpers as hanzi
from lingua import IsoCode639_1, Language, LanguageDetector, LanguageDetectorBuilder

from chaos_to_model.scripts import dominant_script, script_histogram
from chaos_to_model.store.rows import LanguageScore

_HYPOTHESES = 3
NATURAL_LANGUAGE = (
    *("ar", "bg", "bn", "ca", "cs", "da", "de", "el", "en", "es", "fa", "fi", "fr", "gu", "he", "hi", "hr"),
    *("hu", "hy", "id", "is", "it", "ja", "ka", "kk", "ko", "mr", "ms", "nb", "nl", "pa", "pl", "pt", "ro"),
    *("ru", "sk", "sv", "ta", "te", "th", "tr", "uk", "ur", "vi", "zh"),
)
_TAGS: Mapping[str, str] = {"pa": "pa-Guru"}
_BY_SCRIPT: Mapping[str, str] = {
    "Ethiopic": "am",
    "Tibetan": "bo",
    "Khmer": "km",
    "Kannada": "kn",
    "Lao": "lo",
    "Malayalam": "ml",
    "Myanmar": "my",
    "Oriya": "or",
    "Sinhala": "si",
}
_TRADITIONAL_ONLY = frozenset(hanzi.TRADITIONAL_CHARACTERS - hanzi.SIMPLIFIED_CHARACTERS)
_SIMPLIFIED_ONLY = frozenset(hanzi.SIMPLIFIED_CHARACTERS - hanzi.TRADITIONAL_CHARACTERS)


def identify(text: str) -> tuple[LanguageScore, ...]:
    if not text.strip():
        return ()
    histogram = script_histogram(text)
    if histogram.get("Hangul", 0) * 2 >= sum(histogram.values()) > 0:
        return (LanguageScore(language="ko", probability=1.0),)
    by_script = _BY_SCRIPT.get(dominant_script(text) or "")
    if by_script is not None:
        return (LanguageScore(language=by_script, probability=1.0),)
    guesses = (
        LanguageScore(language=_tag(value.language, text), probability=round(float(value.value), 6))
        for value in _detector().compute_language_confidence_values(text)[:_HYPOTHESES]
        if value.value > 0
    )
    return tuple(sorted(guesses, key=lambda guess: (-guess.probability, guess.language)))


def chinese_tag(text: str) -> str:
    traditional = sum(char in _TRADITIONAL_ONLY for char in text)
    simplified = sum(char in _SIMPLIFIED_ONLY for char in text)
    return "zh-Hant" if traditional > simplified else "zh-Hans"


@functools.cache
def _detector() -> LanguageDetector:
    codes = (getattr(IsoCode639_1, code.upper()) for code in NATURAL_LANGUAGE)
    return LanguageDetectorBuilder.from_iso_codes_639_1(*codes).with_preloaded_language_models().build()


def _tag(language: Language, text: str) -> str:
    code = language.iso_code_639_1.name.lower()
    return chinese_tag(text) if code == "zh" else _TAGS.get(code, code)
