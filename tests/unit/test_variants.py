from collections import Counter
from dataclasses import replace
from typing import cast

from chaos_to_model.config import ExportProfile
from chaos_to_model.core.synthesis import SetKind, Variant
from chaos_to_model.export.sets import CLOSED_SYSTEM, Sets, insert_sentence, renumber, sentences
from tests import factories
from tests.unit.test_sets import NEVER, OTHER, PASSAGE, built, facts

SAME_WORK = "The town's second press opened in 1903 and printed broadsides for the harvest fair every autumn."


def made(sets: Sets) -> Counter[str]:
    return Counter(row.meta.variant for row in sets.variants)


def variant(sets: Sets, name: Variant) -> dict[str, object]:
    [row] = [row for row in sets.variants if row.meta.variant == name.value]
    return row.row


def test_renumber_changes_the_answers_number_in_every_text_and_nowhere_else() -> None:
    passage, question, answer = renumber(
        PASSAGE, "How many pamphlets in town 12?", "36 pamphlets", draw=5
    ) or ("", "", "")
    assert answer != "36 pamphlets"
    assert answer.endswith(" pamphlets")
    new = answer.split()[0]
    assert len(new) == 2
    assert new not in {"36", "12"}
    assert passage == PASSAGE.replace("36", new)
    assert question == "How many pamphlets in town 12?"
    assert "12" in passage


def test_renumber_keeps_the_surfaces_separators_and_avoids_numbers_the_texts_hold() -> None:
    found = renumber("Sales reached 1,876 units in 1877; 1878 was worse.", "What of 1,876?", "1,876", draw=0)
    assert found is not None
    passage, question, answer = found
    assert answer != "1,876"
    assert answer[1] == ","
    assert answer.replace(",", "") not in {"1876", "1877", "1878"}
    assert passage.count(answer) == 1
    assert question == f"What of {answer}?"


def test_renumber_leaves_an_answer_without_a_number_alone() -> None:
    assert renumber(PASSAGE, "Who argued?", "Readers", draw=3) is None


def test_sentences_split_after_ascii_and_east_asian_sentence_ends() -> None:
    assert sentences("One. Two! Three? 넷。다섯！") == ["One.", "Two!", "Three?", "넷。다섯！"]  # noqa: RUF001
    assert sentences("No end") == ["No end"]


def test_insert_sentence_lands_on_the_boundary_nearest_the_middle_or_at_the_end() -> None:
    twin = insert_sentence(PASSAGE, "Carts rolled in from the farms.")
    first, second = sentences(PASSAGE)
    assert twin == f"{first} Carts rolled in from the farms. {second}"
    assert insert_sentence("One sentence only.", "Added.") == "One sentence only.\n\nAdded."


def test_every_rl_task_gets_a_closed_form_a_distractor_and_both_twins() -> None:
    sets = built([facts(1), facts(2, SAME_WORK, short=None)], NEVER)
    assert made(sets) == {"closed": 1, "distractor": 1, "twin_number": 1, "twin_insert": 1}
    assert sets.variation == {"closed": 1, "distractor": 1, "twin_number": 1, "twin_insert": 1}
    [task] = sets.rows[SetKind.RL]
    assert all(row.row["of"] == task.row["id"] for row in sets.variants)
    assert all(row.meta.qa_ids == task.meta.qa_ids for row in sets.variants)


def test_the_closed_form_names_the_work_and_shows_no_passage() -> None:
    sets = built([facts(1)], NEVER)
    closed = variant(sets, Variant.CLOSED)
    system, user = cast("list[dict[str, str]]", closed["prompt"])
    assert system == {"role": "system", "content": CLOSED_SYSTEM}
    assert user["content"].startswith("Work: The Pamphlets of Town 12\n\nQuestion: ")
    assert "Passage:" not in user["content"]
    assert closed["answer"] == "36 pamphlets"
    assert closed["abstain"] is False


def _user_prompt(row: dict[str, object]) -> str:
    prompt = cast("list[dict[str, str]]", row["prompt"])
    return prompt[1]["content"]


def test_the_distractor_prefers_another_passage_of_the_same_work_and_abstains() -> None:
    sets = built([facts(1), facts(2, SAME_WORK, short=None), facts(3, OTHER, work="w2", short=None)], NEVER)
    distractor = variant(sets, Variant.DISTRACTOR)
    user = _user_prompt(distractor)
    assert SAME_WORK in user
    assert distractor["answer"] == "The passage does not say."
    assert distractor["abstain"] is True
    [row] = [row for row in sets.variants if row.meta.variant == "distractor"]
    assert row.meta.work_ids == ("w1",)


def test_the_distractor_falls_back_to_another_work_in_any_split() -> None:
    sets = built([facts(1), facts(5, OTHER, work="w5", split="test", short=None)], NEVER)
    distractor = variant(sets, Variant.DISTRACTOR)
    assert OTHER in _user_prompt(distractor)
    [row] = [row for row in sets.variants if row.meta.variant == "distractor"]
    assert row.meta.work_ids == ("w1", "w5")
    assert row.split == "train", "a variant keeps its own task's split"


def test_twins_keep_the_question_answerable_from_the_twin_passage() -> None:
    sets = built([facts(1), facts(2, SAME_WORK, short=None)], NEVER)
    number = variant(sets, Variant.TWIN_NUMBER)
    user = _user_prompt(number)
    assert str(number["answer"]) in user
    assert "36 pamphlets" not in user
    inserted = variant(sets, Variant.TWIN_INSERT)
    user = _user_prompt(inserted)
    assert inserted["answer"] == "36 pamphlets"
    assert "36 pamphlets" in user
    assert sentences(SAME_WORK)[0] in user


def test_a_task_without_a_title_a_number_or_a_partner_says_so() -> None:
    alone = facts(1, short="Readers")
    untitled = replace(alone.document, metadata=factories.row_metadata(title=None))
    sets = built([replace(alone, document=untitled)], NEVER)
    assert made(sets) == {}
    assert sets.variation == {"no_title": 1, "no_number": 1, "no_partner": 1}


def test_variants_are_not_built_without_an_rl_set() -> None:
    sets = built([facts(1), facts(2, SAME_WORK, short=None)], ExportProfile(sets=(SetKind.SFT,)))
    assert sets.variants == []
    assert sets.variation == {}
