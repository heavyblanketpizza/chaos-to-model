import unicodedata

import pytest

from chaos_to_model.adapters.textfix import fix_text


@pytest.mark.parametrize(
    ("text", "fixed"),
    [("cafÃ©", "café"), ("ﬁnal ﬂow", "final flow"), ("a\x00b\x07c", "abc")],
    ids=["repairs mojibake", "expands latin ligatures", "removes control characters"],
)
def test_repairs_mojibake_ligatures_and_control_characters(text: str, fixed: str) -> None:
    assert fix_text(text) == fixed


@pytest.mark.parametrize(
    "text",
    [
        "\uff21\uff22\uff23 \u201cquoted\u201d \u2018single\u2019",
        "한국어 문장입니다.",
        "数据合成。",
        "&amp; &lt;b&gt;",
    ],
)
def test_keeps_width_quotes_cjk_and_entities(text: str) -> None:
    assert fix_text(text) == text


def test_output_is_nfc() -> None:
    decomposed = unicodedata.normalize("NFD", "한국어 é")
    assert fix_text(decomposed) == unicodedata.normalize("NFC", decomposed)
