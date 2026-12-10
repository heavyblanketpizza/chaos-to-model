from itertools import pairwise

import pytest

from chaos_to_model.scripts import (
    SCRIPT_RANGES,
    VISION_SCRIPT_MAP,
    dominant_script,
    iso15924_of,
    script_histogram,
    script_of,
    scripts_covered,
)


@pytest.mark.parametrize(
    ("char", "script"),
    [
        ("A", "Latin"),
        ("é", "Latin"),
        ("한", "Hangul"),
        ("ᄀ", "Hangul"),
        ("漢", "Han"),
        ("ア", "Katakana"),
        ("あ", "Hiragana"),
        ("ب", "Arabic"),
        ("я", "Cyrillic"),
        ("ก", "Thai"),
        ("अ", "Devanagari"),
        ("א", "Hebrew"),
        ("Ω", "Greek"),
        ("1", "Common"),
        (" ", "Common"),
        ("。", "Common"),
    ],
)
def test_script_of(char: str, script: str) -> None:
    assert script_of(char) == script


def test_histogram_excludes_common() -> None:
    assert script_histogram("Hi 한국 123!") == {"Latin": 2, "Hangul": 2}


def test_dominant_script() -> None:
    assert dominant_script("데이터 합성 data") == "Hangul"
    assert dominant_script("123 ...") is None


def test_scripts_covered() -> None:
    covered = scripts_covered(["ko-KR", "en-US"])
    assert {"Hangul", "Latin", "Han"} <= covered
    assert "Devanagari" not in covered
    assert scripts_covered(["xx-YY"]) == frozenset(), "an unknown language contributes nothing"


def test_vision_map_covers_all_reported_languages() -> None:
    vision_languages = [
        "en-US",
        "fr-FR",
        "it-IT",
        "de-DE",
        "es-ES",
        "pt-BR",
        "zh-Hans",
        "zh-Hant",
        "yue-Hans",
        "yue-Hant",
        "ko-KR",
        "ja-JP",
        "ru-RU",
        "uk-UA",
        "th-TH",
        "vi-VT",
        "ar-SA",
        "ars-SA",
        "tr-TR",
        "id-ID",
        "cs-CZ",
        "da-DK",
        "nl-NL",
        "no-NO",
        "nn-NO",
        "nb-NO",
        "ms-MY",
        "pl-PL",
        "ro-RO",
        "sv-SE",
    ]
    assert all(tag.split("-")[0] in VISION_SCRIPT_MAP for tag in vision_languages)


def test_ranges_are_sorted_and_disjoint() -> None:
    assert all(start <= end for start, end, _ in SCRIPT_RANGES)
    assert all(prev_end < start for (_, prev_end, _), (start, _, _) in pairwise(SCRIPT_RANGES))


@pytest.mark.parametrize(
    ("script", "language", "code"),
    [
        ("Latin", "en", "Latn"),
        ("Hangul", "ko", "Hang"),
        ("Han", "und", "Hani"),
        ("Han", "zh-Hans", "Hans"),
        ("Han", "zh-Hant", "Hant"),
        ("Han", "ja", "Jpan"),
        ("Hiragana", "ja", "Jpan"),
        ("Katakana", "ja-JP", "Jpan"),
        ("Cyrillic", "sr-Latn", "Latn"),
        ("Other", "en", "Zzzz"),
        (None, "en", None),
    ],
)
def test_iso15924(script: str | None, language: str, code: str | None) -> None:
    assert iso15924_of(script, language) == code


def test_every_script_in_the_table_has_a_code() -> None:
    names = {name for _, _, name in SCRIPT_RANGES}
    assert all(iso15924_of(name, "und") not in {None, "Zzzz"} for name in names)
