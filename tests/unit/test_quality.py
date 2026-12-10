import pytest
from hypothesis import given
from hypothesis import strategies as st

from chaos_to_model.stages.quality import quality_signals

RATIOS = ("letter_ratio", "digit_ratio", "punct_ratio", "symbol_ratio", "replacement_ratio", "repetition")


@given(st.text(max_size=400))
def test_signals_are_bounded(text: str) -> None:
    signals = quality_signals(text)
    assert signals.chars == len(text)
    for name in RATIOS:
        assert 0.0 <= getattr(signals, name) <= 1.0, name


def test_prose() -> None:
    signals = quality_signals("the cat sat")
    assert (signals.letter_ratio, signals.digit_ratio, signals.mean_word_chars) == (1.0, 0.0, 3.0)
    assert signals.repetition == 0.0


def test_composition_of_characters() -> None:
    signals = quality_signals("ab 12 !? +=")
    assert [getattr(signals, name) for name in RATIOS[:4]] == [0.25] * 4


def test_repetition() -> None:
    assert quality_signals("abcd" * 100).repetition == 1.0
    assert quality_signals("x" * 15).repetition == 0.0
    assert quality_signals("A unique sentence. " + "spam spam spam spam " * 5).repetition == pytest.approx(
        0.84, abs=0.01
    )


def test_replacement_noise() -> None:
    assert quality_signals("�" * 10).replacement_ratio == 1.0
    assert quality_signals("ok�").replacement_ratio == 0.5
    assert quality_signals("tab\tand\nnewline").replacement_ratio == 0.0


def test_mean_word_chars_only_for_spaced_scripts() -> None:
    assert quality_signals("数据合成从文档开始。").mean_word_chars is None
    assert quality_signals("한국어 문장입니다").mean_word_chars == 4.0
    assert quality_signals("12 34").mean_word_chars is None


def test_empty_text() -> None:
    signals = quality_signals("")
    assert (signals.chars, signals.letter_ratio, signals.repetition) == (0, 0.0, 0.0)
    assert signals.mean_word_chars is None
