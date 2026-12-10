import pytest

from chaos_to_model.library import SNIPPET_CHARS, cut_for, snippet
from chaos_to_model.store.fulltext import Cut

FILLER = " ".join(f"Sentence {number} is about something else entirely." for number in range(40))


@pytest.mark.parametrize(
    ("query", "cut"),
    [
        ("탄저병은 언제 발생합니까?", Cut.NGRAMS),
        ("LoRA 학습률", Cut.NGRAMS),
        ("ㅎㅏㄴ", Cut.NGRAMS),
        ("Who kept the ledger?", Cut.WORDS),
        ("Où le meunier ouvrait-il les vannes ?", Cut.WORDS),
        ("библиотека", Cut.WORDS),
        ("図書館で本を読む", Cut.WORDS),
        ("1984", Cut.WORDS),
        ("", Cut.WORDS),
    ],
    ids=[
        "korean",
        "hangul beside latin",
        "jamo",
        "english",
        "french",
        "cyrillic",
        "kanji and kana",
        "digits",
        "empty",
    ],
)
def test_a_query_with_hangul_is_cut_into_runs_and_any_other_into_words(query: str, cut: Cut) -> None:
    assert cut_for(query) is cut


def test_a_short_chunk_is_its_own_snippet_on_one_line() -> None:
    assert snippet("The Ledger\n\nIts owner kept  a ledger.", "ledger", Cut.WORDS) == (
        "The Ledger Its owner kept a ledger."
    )


def test_a_snippet_is_the_stretch_that_holds_most_of_the_query() -> None:
    text = f"{FILLER} The owner kept a ledger beside the type cases. {FILLER}"
    found = snippet(text, "Who kept the ledger beside the type cases?", Cut.WORDS)
    assert "owner kept a ledger beside the type cases" in found
    assert found.startswith("…")
    assert found.endswith("…")
    assert len(found) <= SNIPPET_CHARS + 26


def test_a_lone_early_word_does_not_win_over_a_later_stretch_that_holds_more() -> None:
    text = f"A ledger lay open. {FILLER} Ledger and type cases: the owner kept both beside him. {FILLER}"
    found = snippet(text, "Who kept the ledger beside the type cases?", Cut.WORDS)
    assert "Ledger and type cases: the owner kept both beside him." in found
    assert "lay open" not in found


def test_a_korean_snippet_follows_the_querys_runs_of_two() -> None:
    filler = " ".join(f"{number}번째 문장은 다른 이야기를 길게 늘어놓는다." for number in range(30))
    text = f"{filler} 탄저병은 6월 하순부터 발생하기 시작한다. {filler}"
    assert "탄저병은 6월 하순부터 발생" in snippet(text, "탄저병이 발생하는 시기", Cut.NGRAMS)


def test_a_snippet_opens_at_the_chunks_start_when_the_match_is_there() -> None:
    found = snippet(f"The owner kept a ledger. {FILLER}", "ledger owner", Cut.WORDS)
    assert found.startswith("The owner kept a ledger.")
    assert found.endswith("…")


def test_a_chunk_that_shares_nothing_with_the_query_shows_its_opening() -> None:
    assert snippet(FILLER, "zebra", Cut.WORDS).startswith("Sentence 0 is about")


def test_a_snippet_of_text_without_spaces_is_cut_where_it_must() -> None:
    text = "가" * 300 + "탄저병" + "나" * 300
    found = snippet(text, "탄저병", Cut.NGRAMS, width=40)
    assert "탄저병" in found
    assert len(found) <= 40 + 26
