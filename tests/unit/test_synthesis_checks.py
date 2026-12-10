import pytest

from chaos_to_model.config import LanguageConfig
from chaos_to_model.store.rows import Evidence
from chaos_to_model.synthesis import checks
from chaos_to_model.text import match_key

PASSAGE = (
    "The Treaty of Ganghwa was signed in 1876 between Japan and Joseon. "
    "It opened three ports to Japanese trade and ended Joseon's isolation. "
    "Write to [EMAIL] for the archive's copy."
)
KOREAN = (
    "강화도 조약은 1876년에 일본과 조선 사이에 체결되었다. "
    "이 조약으로 세 개의 항구가 일본과의 무역에 개방되었다."
)
KEY = match_key(PASSAGE)


def test_finished_only_on_stop() -> None:
    assert checks.finished("stop").passed
    stopped = checks.finished("length")
    assert (stopped.passed, stopped.detail) == (False, "length")
    assert not checks.finished(None).passed


def test_numbers_rejects_an_invented_year() -> None:
    assert checks.invented_numbers("Signed in 1876, it opened three ports.", PASSAGE).passed
    invented = checks.invented_numbers("Signed in 1877 and again in 1878.", PASSAGE)
    assert (invented.passed, invented.detail) == (False, "1877, 1878")


def test_copy_rejects_a_verbatim_rephrase_and_passes_a_rewrite() -> None:
    assert not checks.copy(PASSAGE, PASSAGE, 0.5).passed
    rewrite = (
        "In 1876 Japan and Joseon agreed to a treaty at Ganghwa, which made three harbors open to trade."
    )
    passed = checks.copy(rewrite, PASSAGE, 0.5)
    assert (passed.passed, passed.detail) == (True, "0.000")


@pytest.mark.parametrize(
    "text",
    [
        "Here is the rewritten passage:\nThe treaty was signed in 1876.",
        "Here's a version.\nThe treaty was signed in 1876.",
        "Sure, here it is.\nThe treaty was signed in 1876.",
        "Certainly!\nThe treaty was signed in 1876.",
        "다음은 재작성한 글입니다.\nThe treaty was signed in 1876.",
        "以下是改写后的文章：\n江华条约于一八七六年签订。",  # noqa: RUF001
        "以下は書き直した文章です。\n江华条约于一八七六年签订。",
        "好的，这是改写。\n江华条约于一八七六年签订。",  # noqa: RUF001
        "Okay, let me think.</think>The treaty was signed in 1876.",
        "<think>x</think> y",
    ],
)
def test_preamble_rejects_meta_openers_and_leaked_reasoning(text: str) -> None:
    assert not checks.preamble(text).passed


def test_preamble_passes_prose_that_merely_begins_alike() -> None:
    assert checks.preamble("Hereford cattle were not part of the treaty.").passed
    assert checks.preamble("Surely the treaty mattered.").passed


def test_personal_data_rejects_an_invented_email_but_not_a_placeholder_or_a_copied_one() -> None:
    assert checks.personal_data("Write to [EMAIL] for a copy.", KEY, ("US",)).passed
    invented = checks.personal_data("Write to archive@example.org for a copy.", KEY, ("US",))
    assert (invented.passed, invented.detail) == (False, "email")
    holding = match_key("Write to archive@example.org for a copy.")
    assert checks.personal_data("Mail archive@example.org.", holding, ("US",)).passed


def test_evidence_locates_quotes() -> None:
    check, found = checks.evidence(["It opened three ports to Japanese trade"], KEY)
    assert check.passed
    [quote] = found
    assert PASSAGE[quote.start : quote.end] == "It opened three ports to Japanese trade"


@pytest.mark.parametrize(
    ("quotes", "detail"),
    [
        (["It opened four ports to Japanese trade"], "not in the passage"),
        (["in 1876"], "shorter than 20"),
        ([], "1 to 3 quotes"),
        (["The Treaty of Ganghwa was signed"] * 4, "1 to 3 quotes"),
    ],
)
def test_evidence_rejects_missing_short_or_too_many_quotes(quotes: list[str], detail: str) -> None:
    check, _ = checks.evidence(quotes, KEY)
    assert not check.passed
    assert detail in str(check.detail)


def test_a_short_answer_must_lie_inside_the_evidence() -> None:
    evidence = (Evidence(quote="signed in 1876 between Japan and Joseon", start=26, end=65),)
    assert PASSAGE[26:65] == "signed in 1876 between Japan and Joseon"
    assert checks.short_answer("1876", PASSAGE, evidence).passed
    assert checks.short_answer(None, PASSAGE, evidence).passed
    assert not checks.short_answer("three ports", PASSAGE, evidence).passed, (
        "in the passage, not the evidence"
    )
    assert not checks.short_answer("1877", PASSAGE, evidence).passed


@pytest.mark.parametrize(
    ("answer", "passes"),
    [
        ("The passage does not say when the treaty ended.", False),
        ("This is not mentioned in the text.", False),
        ("There is no information about the signatories.", False),
        ("지문에는 그 내용이 나와 있지 않습니다.", False),
        ("It opened three ports to Japanese trade.", True),
        ("It carries no information about the sender.", True),
        ("The town was not given a choice.", True),
        ("The merchant did not mention it to the governor.", True),
        ("그는 그 사실을 알 수 없었다.", True),
    ],
)
def test_refusal_rejects_answers_that_abstain_and_passes_those_that_only_sound_negative(
    answer: str, passes: bool
) -> None:
    assert checks.refusal(answer).passed is passes


def test_entities_needs_both_names() -> None:
    assert checks.entities("Joseon and Japan signed it.", ("Japan", "Joseon")).passed
    assert not checks.entities("Japan signed it.", ("Japan", "Joseon")).passed


def test_unique_rejects_a_repeat_ignoring_case_and_punctuation() -> None:
    seen: set[str] = set()
    assert checks.unique("Treaty signed.", seen).passed
    assert not checks.unique("treaty, signed!", seen).passed


def test_length_measures_characters() -> None:
    assert checks.length("abcd", 4).passed
    assert not checks.length("abc", 4).passed


@pytest.mark.darwin
def test_language_passes_und_and_rejects_a_wrong_language() -> None:
    config = LanguageConfig()
    check, language, score = checks.language("The treaty opened three ports to trade in 1876.", "ko", config)
    assert not check.passed
    assert language == "en"
    assert score > 0.5
    assert checks.language(KOREAN, "ko", config)[0].passed
    assert checks.language("ok", "ko", config)[0].passed, "too short to tell is und, which passes"
    assert checks.language(KOREAN, "und", config)[0].passed


CHINESE = (
    "江华条约于一八七六年在日本与朝鲜之间签订。"
    "该条约开放了三个港口与日本通商，结束了朝鲜长期的锁国状态。"  # noqa: RUF001
    "釜山最先开港，元山和仁川随后开放。"  # noqa: RUF001
)


def test_copy_measures_han_text_in_shorter_windows() -> None:
    copied = "该条约开放了三个港口与日本通商。此外，这是一段完全不同的新文字，用来说明别的事情。"  # noqa: RUF001
    check = checks.copy(copied, CHINESE, 0.1)
    assert not check.passed, "a copied clause of 16 Han characters is copying"
    assert float(str(check.detail)) > 0.1


PASSAGE_KEY = match_key("The treaty was signed in 1876. Busan opened first, and Wonsan followed.")


def test_rationale_quotes_locate_every_marked_span() -> None:
    good = "It is dated: «The treaty was signed in 1876». Then «Busan opened first»."
    assert checks.rationale_quotes(good, PASSAGE_KEY).passed
    missing = checks.rationale_quotes("It was signed in 1876.", PASSAGE_KEY)
    assert (missing.passed, missing.detail) == (False, "no «…» quote")
    wrong = checks.rationale_quotes("«The treaty was signed in 1877».", PASSAGE_KEY)
    assert (wrong.passed, wrong.detail) == (False, "not in the passage: The treaty was signed in 1877")
    assert not checks.rationale_quotes(None, PASSAGE_KEY).passed


def test_qa_appended_needs_a_question_line_and_an_answer_line() -> None:
    assert checks.qa_appended("A rewrite.\n\nWhen was it signed?\nIn 1876.").passed
    assert not checks.qa_appended("A rewrite.\n\nWhen was it signed?\n").passed
    assert not checks.qa_appended("A rewrite.").passed


def test_turns_and_two_speakers_read_speaker_labels() -> None:
    korean = (
        "학생: 조약은 언제 맺어졌나요?\n선생님: 1876년입니다.\n"
        "학생: 어디가 먼저 열렸나요?\n선생님: 부산입니다."
    )
    assert checks.turns(korean, 4).passed
    assert (checks.turns(korean, 5).passed, checks.turns(korean, 5).detail) == (False, "4")
    assert checks.two_speakers(korean).passed
    bold = "**Student:** When?\n**Teacher:** In 1876.\n\n**Student:** Where first?\n**Teacher:** Busan."
    assert checks.turns(bold, 4).passed
    assert checks.two_speakers(bold).passed
    alone = "Student: When?\nStudent: Where?"
    assert not checks.two_speakers(alone).passed


def test_derived_numbers_accepts_one_operation_on_two_passage_numbers() -> None:
    passage = "The port charged 15 coins a visit for 12 visits, and 2.5 coins of tax on each."
    assert checks.derived_numbers("12 visits at 15 coins make 180 coins.", passage).passed
    assert checks.derived_numbers("15 and 12 make 27; 15 less 12 is 3; 15 over 12 is 1.25.", passage).passed
    assert checks.derived_numbers("With tax a visit costs 17.5 coins.", passage).passed
    found = checks.derived_numbers("The dues were 181 coins.", passage)
    assert (found.name, found.passed, found.detail) == ("numbers", False, "181")


def test_final_answer_is_stated_on_the_last_line() -> None:
    assert checks.final_answer("Step one.\nSo the dues are 180 coins.\n", "180 coins").passed
    assert not checks.final_answer("So the dues are 180 coins.\nDone.", "180 coins").passed
    assert not checks.final_answer("So the dues are 180 coins.", "").passed
