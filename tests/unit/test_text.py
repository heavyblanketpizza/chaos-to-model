from collections import Counter

import pytest
from hypothesis import given
from hypothesis import strategies as st

from chaos_to_model.text import (
    copied_share,
    locate,
    match_key,
    normalize,
    numbers,
    occurrences,
    trigram_f1,
    trigrams,
)


def test_normalize_folds_and_strips_markdown() -> None:
    assert normalize("  # \uff34\uff48\uff45  **Quick**\n\n|  Brown | `fox` >  ") == "the quick brown fox"


def test_trigrams_short_strings_use_single_grams() -> None:
    assert trigrams("ab") == Counter({"ab": 1})
    assert trigrams("") == Counter()
    assert trigrams("abcd") == Counter({"abc": 1, "bcd": 1})


@given(st.text(), st.text())
def test_f1_symmetric_and_bounded(a: str, b: str) -> None:
    score = trigram_f1(a, b)
    assert score == trigram_f1(b, a)
    assert 0.0 <= score <= 1.0


@given(st.text())
def test_f1_identity(x: str) -> None:
    assert trigram_f1(x, x) == 1.0


@pytest.mark.parametrize(("a", "b", "expected"), [("", "", 1.0), ("", "text", 0.0), ("###", "", 1.0)])
def test_f1_empty_cases(a: str, b: str, expected: float) -> None:
    assert trigram_f1(a, b) == expected


def test_cjk_without_spaces() -> None:
    assert trigram_f1("데이터 합성입니다", "데이터합성입니다") > 0.6


def test_single_glyph_misread_lowers_score_without_collapsing_it() -> None:
    score = trigram_f1("한국어 문장입니다. 데이터 합성.", "한국어 문장입니다. 데이터 함성.")
    assert 0.7 < score < 1.0


def test_reading_order_robust() -> None:
    left = "The first column talks about the history of printing presses in Europe."
    right = "The second column describes optical character recognition on scanned pages."
    assert trigram_f1(f"{left} {right}", f"{right} {left}") > 0.9


def test_markdown_syntax_ignored() -> None:
    assert trigram_f1("# Title", "Title") == 1.0


def test_match_keys_ignore_case_punctuation_and_space_but_not_accents() -> None:
    assert (
        match_key("\u201cHello,  World!\u201d \u2014 Caf\u00e9").key
        == match_key("hello world cafe\u0301").key
    )
    assert match_key("caf\u00e9").key != match_key("cafe").key


def test_match_keys_keep_thai_and_devanagari_vowel_signs() -> None:
    assert match_key("\u0e01\u0e34").key != match_key("\u0e01").key
    assert match_key("\u0915\u093f").key != match_key("\u0915").key


def test_match_key_offsets_point_into_the_source() -> None:
    key = match_key("A-b c")
    assert key.key == "abc"
    assert key.offsets == (0, 2, 4)


def test_locate_maps_back_to_code_points() -> None:
    text = "Intro. The Treaty of \u201cGanghwa\u201d was\nsigned in 1876."
    span = locate(match_key(text), 'the treaty of "Ganghwa" was signed')
    assert span is not None
    assert text[span[0] : span[1]] == "The Treaty of \u201cGanghwa\u201d was\nsigned"


def test_locate_works_for_hangul_and_han() -> None:
    text = "Intro. 강화도 조약은 1876년에 체결되었다. 江華條約於一八七六年簽訂。"
    korean = locate(match_key(text), "조약은 1876년에")
    chinese = locate(match_key(text), "條約於一八七六年")
    assert korean is not None
    assert chinese is not None
    assert text[korean[0] : korean[1]] == "조약은 1876년에"
    assert text[chinese[0] : chinese[1]] == "條約於一八七六年"


@pytest.mark.parametrize(
    ("text", "quote", "span"),
    [
        ("각가", "가", (1, 2)),
        ("The treaty was signed in 1876.", "The treaty was sealed in 1876", None),
        ("Some passage.", " \u2014 ", None),
    ],
    ids=["never-inside-a-hangul-syllable", "a-changed-word", "an-empty-quote"],
)
def test_locate_finds_whole_characters_only(text: str, quote: str, span: tuple[int, int] | None) -> None:
    assert locate(match_key(text), quote) == span


@given(st.text(), st.integers(0, 50), st.integers(0, 50))
def test_a_slice_always_locates_to_the_same_key(text: str, i: int, j: int) -> None:
    piece = text[min(i, j) : max(i, j)]
    wanted = match_key(piece).key
    span = locate(match_key(text), piece)
    if not wanted:
        assert span is None
    else:
        assert span is not None
        assert match_key(text[span[0] : span[1]]).key == wanted


def test_copied_share_is_one_for_a_copy_and_low_for_a_rewrite() -> None:
    passage = " ".join(f"The press in town {i} printed {i * 3} pamphlets that week." for i in range(8))
    rewrite = " ".join(
        f"Pamphlets numbered {i * 3} came from a press in a town called {i}." for i in range(8)
    )
    assert copied_share(passage, passage) == 1.0
    assert copied_share(rewrite, passage) < 0.2


def test_copied_share_of_text_shorter_than_a_window() -> None:
    assert copied_share("printed pamphlets", "The press printed pamphlets that week.") == 1.0
    assert copied_share("printed leaflets", "The press printed pamphlets that week.") == 0.0
    assert copied_share("", "anything") == 0.0


def test_numbers_drop_separators_and_single_digits() -> None:
    assert numbers("In 1,876 and 3.5 and 7 and \uff12\uff10\uff12\uff16") == {"1876", "35", "2026"}


def test_occurrences_yields_every_whole_character_match() -> None:
    text = "Incheon and Inch, then INCH."
    assert list(occurrences(match_key(text), "inch")) == [(0, 4), (12, 16), (23, 27)]
