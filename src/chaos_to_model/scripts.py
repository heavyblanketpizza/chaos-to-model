import bisect
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping
from types import MappingProxyType

COMMON = "Common"
OTHER = "Other"

SCRIPT_RANGES: tuple[tuple[int, int, str], ...] = tuple(
    sorted(
        [
            (0x0041, 0x005A, "Latin"),
            (0x0061, 0x007A, "Latin"),
            (0x00AA, 0x00AA, "Latin"),
            (0x00BA, 0x00BA, "Latin"),
            (0x00C0, 0x024F, "Latin"),
            (0x0250, 0x02AF, "Latin"),
            (0x1D00, 0x1D7F, "Latin"),
            (0x1E00, 0x1EFF, "Latin"),
            (0x2C60, 0x2C7F, "Latin"),
            (0xA720, 0xA7FF, "Latin"),
            (0xAB30, 0xAB6F, "Latin"),
            (0xFF21, 0xFF3A, "Latin"),
            (0xFF41, 0xFF5A, "Latin"),
            (0x0370, 0x03FF, "Greek"),
            (0x1F00, 0x1FFF, "Greek"),
            (0x0400, 0x052F, "Cyrillic"),
            (0x1C80, 0x1C8F, "Cyrillic"),
            (0x2DE0, 0x2DFF, "Cyrillic"),
            (0xA640, 0xA69F, "Cyrillic"),
            (0x0530, 0x058F, "Armenian"),
            (0x0590, 0x05FF, "Hebrew"),
            (0xFB1D, 0xFB4F, "Hebrew"),
            (0x0600, 0x06FF, "Arabic"),
            (0x0750, 0x077F, "Arabic"),
            (0x0870, 0x08FF, "Arabic"),
            (0xFB50, 0xFDFF, "Arabic"),
            (0xFE70, 0xFEFF, "Arabic"),
            (0x0700, 0x074F, "Syriac"),
            (0x0780, 0x07BF, "Thaana"),
            (0x0900, 0x097F, "Devanagari"),
            (0xA8E0, 0xA8FF, "Devanagari"),
            (0x0980, 0x09FF, "Bengali"),
            (0x0A00, 0x0A7F, "Gurmukhi"),
            (0x0A80, 0x0AFF, "Gujarati"),
            (0x0B00, 0x0B7F, "Oriya"),
            (0x0B80, 0x0BFF, "Tamil"),
            (0x0C00, 0x0C7F, "Telugu"),
            (0x0C80, 0x0CFF, "Kannada"),
            (0x0D00, 0x0D7F, "Malayalam"),
            (0x0D80, 0x0DFF, "Sinhala"),
            (0x0E00, 0x0E7F, "Thai"),
            (0x0E80, 0x0EFF, "Lao"),
            (0x0F00, 0x0FFF, "Tibetan"),
            (0x1000, 0x109F, "Myanmar"),
            (0x10A0, 0x10FF, "Georgian"),
            (0x2D00, 0x2D2F, "Georgian"),
            (0x1100, 0x11FF, "Hangul"),
            (0x3130, 0x318F, "Hangul"),
            (0xA960, 0xA97F, "Hangul"),
            (0xAC00, 0xD7FF, "Hangul"),
            (0xFFA0, 0xFFDC, "Hangul"),
            (0x1200, 0x139F, "Ethiopic"),
            (0x13A0, 0x13FF, "Cherokee"),
            (0x1780, 0x17FF, "Khmer"),
            (0x1800, 0x18AF, "Mongolian"),
            (0x3040, 0x309F, "Hiragana"),
            (0x30A0, 0x30FF, "Katakana"),
            (0x31F0, 0x31FF, "Katakana"),
            (0xFF66, 0xFF9F, "Katakana"),
            (0x3100, 0x312F, "Bopomofo"),
            (0x2E80, 0x2FDF, "Han"),
            (0x3005, 0x3007, "Han"),
            (0x3021, 0x3029, "Han"),
            (0x3038, 0x303B, "Han"),
            (0x3400, 0x4DBF, "Han"),
            (0x4E00, 0x9FFF, "Han"),
            (0xF900, 0xFAFF, "Han"),
            (0x20000, 0x2FA1F, "Han"),
            (0x30000, 0x3134F, "Han"),
        ]
    )
)
_STARTS = tuple(start for start, _, _ in SCRIPT_RANGES)

VISION_SCRIPT_MAP: Mapping[str, frozenset[str]] = {
    **dict.fromkeys(
        [
            "en",
            "fr",
            "it",
            "de",
            "es",
            "pt",
            "tr",
            "id",
            "cs",
            "da",
            "nl",
            "no",
            "nn",
            "nb",
            "ms",
            "pl",
            "ro",
            "sv",
            "vi",
        ],
        frozenset({"Latin"}),
    ),
    "zh": frozenset({"Han"}),
    "yue": frozenset({"Han"}),
    "ko": frozenset({"Hangul", "Han"}),
    "ja": frozenset({"Han", "Hiragana", "Katakana"}),
    "ru": frozenset({"Cyrillic"}),
    "uk": frozenset({"Cyrillic"}),
    "th": frozenset({"Thai"}),
    "ar": frozenset({"Arabic"}),
    "ars": frozenset({"Arabic"}),
}


def script_of(char: str) -> str:
    if unicodedata.category(char)[0] not in "LM":
        return COMMON
    point = ord(char)
    index = bisect.bisect_right(_STARTS, point) - 1
    if index >= 0:
        start, end, script = SCRIPT_RANGES[index]
        if start <= point <= end:
            return script
    return OTHER


def script_histogram(text: str) -> dict[str, int]:
    counts = Counter(script_of(char) for char in text)
    del counts[COMMON]
    return dict(counts)


def dominant_script(text: str) -> str | None:
    histogram = script_histogram(text)
    return max(histogram, key=histogram.__getitem__) if histogram else None


ISO_15924: Mapping[str, str] = MappingProxyType(
    {
        "Arabic": "Arab", "Armenian": "Armn", "Bengali": "Beng", "Bopomofo": "Bopo", "Cherokee": "Cher",
        "Cyrillic": "Cyrl", "Devanagari": "Deva", "Ethiopic": "Ethi", "Georgian": "Geor", "Greek": "Grek",
        "Gujarati": "Gujr", "Gurmukhi": "Guru", "Han": "Hani", "Hangul": "Hang", "Hebrew": "Hebr",
        "Hiragana": "Hira", "Kannada": "Knda", "Katakana": "Kana", "Khmer": "Khmr", "Lao": "Laoo",
        "Latin": "Latn", "Malayalam": "Mlym", "Mongolian": "Mong", "Myanmar": "Mymr", "Oriya": "Orya",
        "Sinhala": "Sinh", "Syriac": "Syrc", "Tamil": "Taml", "Telugu": "Telu", "Thaana": "Thaa",
        "Thai": "Thai", "Tibetan": "Tibt", COMMON: "Zyyy", OTHER: "Zzzz",
    }
)  # fmt: skip
HAN_AND_KANA = frozenset({"Han", "Hiragana", "Katakana"})


def iso15924_of(script: str | None, language: str) -> str | None:
    subtags = language.split("-")
    stated = next((tag.title() for tag in subtags[1:] if len(tag) == 4 and tag.isalpha()), None)  # noqa: PLR2004
    if stated is not None:
        return stated
    if script is None:
        return None
    if subtags[0].lower() == "ja" and script in HAN_AND_KANA:
        return "Jpan"
    return ISO_15924.get(script, ISO_15924[OTHER])


def scripts_covered(languages: Iterable[str]) -> frozenset[str]:
    return frozenset(
        script for tag in languages for script in VISION_SCRIPT_MAP.get(tag.split("-")[0].lower(), ())
    )
