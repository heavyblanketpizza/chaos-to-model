import importlib
from collections.abc import Callable

import pytest

from chaos_to_model.adapters import lingua_language
from chaos_to_model.config import LanguageConfig
from chaos_to_model.stages import language as stage
from chaos_to_model.stages.language import language_of
from chaos_to_model.store.rows import LanguageScore

type Identify = Callable[[str], tuple[LanguageScore, ...]]


@pytest.fixture(params=[pytest.param("natural_language", marks=pytest.mark.darwin), "lingua_language"])
def identify(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Identify:
    backend: Identify = importlib.import_module(f"chaos_to_model.adapters.{request.param}").identify
    monkeypatch.setattr(stage, "identify", backend)
    return backend


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("한국어 문장입니다. 데이터 합성은 문서에서 시작합니다.", "ko"),
        ("The quick brown fox jumps over the lazy dog. Models learn from documents.", "en"),
        ("これは日本語の文章です。データ合成は文書から始まります。", "ja"),
        ("这是一个中文句子。数据合成从文档开始。", "zh-Hans"),
        ("這是一個中文句子。資料合成從文件開始。", "zh-Hant"),
        ("Dette er en norsk setning om databehandling, språk og dokumenter i arkivet.", "nb"),
    ],
)
def test_identifies_the_dominant_language(identify: Identify, text: str, language: str) -> None:
    assert identify(text)[0].language == language


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("한국어 문장입니다. 데이터 합성은 문서에서 시작하고 표와 그림을 함께 읽습니다.", "ko"),
        ("The quick brown fox jumps over the lazy dog. Models learn from documents.", "en"),
        ("Ceci est une phrase française sur la synthèse de données à partir de documents.", "fr"),
    ],
)
@pytest.mark.usefixtures("identify")
def test_a_chunk_with_enough_letters_gets_a_verdict(text: str, language: str) -> None:
    assert language_of(text, LanguageConfig())[0] == language


def test_guesses_are_ordered_and_bounded(identify: Identify) -> None:
    guesses = identify("Das ist ein deutscher Satz über Datensynthese aus Dokumenten.")
    assert 1 <= len(guesses) <= 3
    probabilities = [guess.probability for guess in guesses]
    assert probabilities == sorted(probabilities, reverse=True)
    assert all(isinstance(guess, LanguageScore) and 0.0 <= guess.probability <= 1.0 for guess in guesses)


def test_empty_text_and_text_without_letters_have_no_guess(identify: Identify) -> None:
    assert all(identify(text) == () for text in ("", "   ", "1234 !!! ---"))


def test_deterministic(identify: Identify) -> None:
    assert len({identify("Scanned page: The quick brown fox. 한국어 문장입니다.") for _ in range(20)}) == 1


def test_tags_are_natural_languages(identify: Identify) -> None:
    texts = (
        "Dette er en norsk setning om databehandling, språk og dokumenter i arkivet.",
        "ਇਹ ਪੰਜਾਬੀ ਭਾਸ਼ਾ ਵਿੱਚ ਲਿਖਿਆ ਇੱਕ ਵਾਕ ਹੈ ਅਤੇ ਇਹ ਦਸਤਾਵੇਜ਼ਾਂ ਬਾਰੇ ਹੈ।",
        "Ceci est une phrase française sur la synthèse de données à partir de documents.",
    )
    for text in texts:
        for guess in identify(text):
            assert guess.language != "und"
            assert guess.language.split("-")[0].islower()
    assert identify(texts[1])[0].language == "pa-Guru"


PESTS = (
    "| 시듦병 | Fusarium oxysporum | 뿌리, 줄기 |\n|---|---|---|\n"
    "| 풋마름병 | Ralstonia solanacearum | 뿌리, 줄기 |\n"
    "| 잎마름역병 | Phytophthora infestans | 잎, 줄기 |"
)


@pytest.mark.usefixtures("identify")
def test_a_korean_table_of_latin_names_is_korean() -> None:
    language, confidence, hypotheses = language_of(PESTS, LanguageConfig())
    assert (language, hypotheses[0].language) == ("ko", "ko")
    assert confidence >= 0.9


@pytest.mark.darwin
def test_naturallanguage_is_unsure_of_the_table_so_its_hangul_decides() -> None:
    from chaos_to_model.adapters.natural_language import identify  # noqa: PLC0415

    assert identify(PESTS)[0].probability < LanguageConfig().min_confidence


@pytest.mark.usefixtures("identify")
def test_too_few_letters_of_another_script_leave_an_uncertain_chunk_undetermined() -> None:
    text = "가. 온실가루이\n\n학명 : Trialeurodes vaporariorum (Westwood), 영명 : Greenhouse Whitefly"
    assert language_of(text, LanguageConfig())[0] == "und"


def test_korean_beside_its_hanja_is_korean() -> None:
    glossary = "| 호흡속박(呼吸速迫) | 숨가쁨 | 화아분화(花芽分化) | 꽃눈분화 |\n| 혼식(混植) | 섞어심기 |"
    assert lingua_language.identify(glossary)[0].language == "ko"


def test_a_script_lingua_has_no_model_for_decides_the_language() -> None:
    assert lingua_language.identify("នេះជាប្រយោគភាសាខ្មែរ")[0].language == "km"


@pytest.mark.parametrize(
    ("text", "tag"),
    [("这是简体中文。", "zh-Hans"), ("這是繁體中文。", "zh-Hant"), ("中文", "zh-Hans")],
)
def test_chinese_is_told_apart_by_the_characters_only_one_system_writes(text: str, tag: str) -> None:
    assert lingua_language.chinese_tag(text) == tag
