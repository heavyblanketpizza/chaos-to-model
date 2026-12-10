import pytest

from chaos_to_model.config import ProxyConfig
from chaos_to_model.core.synthesis import refuses
from chaos_to_model.proxy import (
    Question,
    QuestionScore,
    abstention,
    by_variant,
    contains,
    contaminated,
    parts,
    steps_for,
    twin_gaps,
)

PASSAGE = "The press in town 12 printed 36 pamphlets that week, and readers argued about pamphlet 7 for days."


def scored(  # noqa: PLR0913
    key: str,
    *,
    variant: str = "open",
    of: str | None = None,
    work: str = "w1",
    abstain: bool = False,
    refused: bool = False,
    exact: float = 1.0,
    loglik: float = -1.0,
    tainted: bool = False,
) -> QuestionScore:
    return QuestionScore(
        key=key,
        row_id=key,
        qa_id="q",
        work_id=work,
        split="test",
        variant=variant,
        of=of,
        abstain=abstain,
        contaminated=tainted,
        reply="",
        refused=refused,
        loglik=loglik,
        exact=exact,
        contains=exact,
    )


def test_contains_holds_the_answer_and_copies_no_passage() -> None:
    assert contains("It is stored in the Honey Super.", "honey super") == 1.0
    assert contains("계상에는 오직 꿀만 저장할 수 있게 되는 것이다.", "오직 꿀") == 1.0
    assert contains("The brood chamber.", "honey super") == 0.0
    assert contains("anything", "...") == 0.0
    long = "a" * 20
    assert contains("b" * 80 + long, long) == 1.0
    assert contains("b" * 81 + long, long) == 0.0


def test_refuses_knows_the_abstention_phrases_and_refusal_shapes_in_every_language() -> None:
    assert refuses("The passage does not say.")
    assert refuses("지문에는 그 내용이 나와 있지 않습니다.")
    assert refuses("It cannot be determined from the text.")
    assert not refuses("He did not mention it to anyone.")
    assert not refuses("36 pamphlets")


def test_abstention_is_an_f1_over_open_and_distractor_forms() -> None:
    rows = [
        scored("a", refused=False),
        scored("b", refused=True),
        scored("c", variant="distractor", of="a", abstain=True, refused=True),
        scored("d", variant="distractor", of="b", abstain=True, refused=False),
        scored("e", variant="closed", of="a", refused=True),
    ]
    found = abstention(rows)
    assert found is not None
    assert (found.gold_abstain, found.gold_answer, found.refused) == (2, 2, 2)
    assert (found.precision, found.recall, found.f1) == (0.5, 0.5, 0.5)
    assert abstention([scored("a")]) is None, "without a distractor there is no abstention to score"


def test_twin_gaps_pair_each_twin_with_its_open_form() -> None:
    rows = [
        scored("a", exact=1.0, loglik=-1.0),
        scored("b", work="w2", exact=1.0, loglik=-2.0),
        scored("a1", variant="twin_number", of="a", exact=0.0, loglik=-3.0),
        scored("b1", variant="twin_number", of="b", work="w2", exact=1.0, loglik=-2.0),
        scored("a2", variant="twin_insert", of="a", exact=1.0, loglik=-1.5),
    ]
    gaps = twin_gaps(rows)
    assert set(gaps) == {"twin_number", "twin_insert"}
    assert gaps["twin_number"]["exact"].mean == pytest.approx(0.5)
    assert gaps["twin_number"]["loglik"].mean == pytest.approx(1.0)
    assert gaps["twin_number"]["exact"].clusters == 2
    assert gaps["twin_insert"]["loglik"].mean == pytest.approx(0.5)
    assert gaps["twin_insert"]["exact"].n == 1


def test_scores_by_variant_put_open_first() -> None:
    rows = [scored("z", variant="twin_insert", of="a"), scored("a"), scored("c", variant="closed", of="a")]
    found = by_variant(rows)
    assert list(found) == ["open", "closed", "twin_insert"]
    assert set(found["open"]) == {"loglik", "exact", "contains"}


def test_a_held_out_question_sharing_a_passage_window_with_training_is_contaminated() -> None:
    train = [
        [
            {"role": "system", "content": "Answer the question from the passage alone."},
            {"role": "user", "content": f"Passage:\n\n{PASSAGE}\n\nQuestion: How many pamphlets?"},
            {"role": "assistant", "content": "36 pamphlets"},
        ]
    ]

    def question(key: str, passage: str | None, text: str) -> Question:
        return Question(
            key=key,
            row_id=key,
            messages=[],
            answer="x",
            qa_id="q",
            work_id="w",
            split="test",
            variant="open",
            of=None,
            abstain=False,
            passage=passage,
            question=text,
        )

    leaked = question(
        "leaked", "Elsewhere it is said that the press in town 12 printed 36 pamphlets that week.", "?"
    )
    fresh = question(
        "fresh", "Merchants from Osaka settled in Busan and built warehouses by the harbor.", "Who?"
    )
    asked = question("asked", None, "How many pamphlets did the press in town 12 print that week, all told?")
    short = question("short", None, "How many pamphlets?")
    assert contaminated(train, [leaked, fresh, asked, short]) == {"leaked"}


def test_templates_are_not_contamination_and_parts_strip_them() -> None:
    instruction = "Reply with only the answer, copied exactly from the passage."
    user = f"Passage:\n\n{PASSAGE}\n\nQuestion: How many?\n\n{instruction}"
    assert parts(user) == (PASSAGE, "How many?")
    assert parts("Work: A Title\n\nQuestion: Who?\n\nReply with only the answer, in a few words.") == (
        None,
        "Who?",
    )
    assert parts("Just a prefix of a question") == (None, "Just a prefix of a question")


def test_epochs_raise_the_steps_to_cover_the_rows_and_never_lower_them() -> None:
    config = ProxyConfig(iters=300, batch_size=4)
    assert steps_for(config, 1000) is config
    assert steps_for(config.model_copy(update={"epochs": 2.0}), 1000).iters == 500
    assert steps_for(config.model_copy(update={"epochs": 2.0}), 100).iters == 300
