import json
from collections.abc import Callable
from dataclasses import dataclass, field

import pytest

from chaos_to_model.config import (
    BridgeRecipe,
    DialogueRecipe,
    EntiGraphRecipe,
    FocalRecipe,
    LanguageConfig,
    QaRecipe,
    RephraseRecipe,
    SolveRecipe,
    SpaRecipe,
)
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.synthesis import DialogueRoles, QuestionKind, RecipeKind, RephraseStyle, SpaTemplate
from chaos_to_model.export.sets import SYSTEM as ANSWER_SYSTEM
from chaos_to_model.store.rows import ContextRow, Facet
from chaos_to_model.synthesis.checks import Verifier
from chaos_to_model.synthesis.contexts import Partner, Partners
from chaos_to_model.synthesis.prompts import SYSTEM, prompt_id, qa_task
from chaos_to_model.synthesis.recipes import (
    Ask,
    BridgeCandidate,
    QaCandidate,
    Reply,
    TextCandidate,
    permutation,
    produce,
    seed_for,
    selects,
)
from tests import factories

pytestmark = pytest.mark.darwin

ENGLISH = (
    "The Treaty of Ganghwa was signed in 1876 between Japan and Joseon. "
    "It opened three ports to Japanese trade and ended Joseon's long isolation from foreign commerce. "
    "Busan was the first of the ports to open, and Wonsan and Incheon followed within seven years. "
    "Merchants from Osaka and Nagasaki soon settled in Busan, where they built warehouses near the harbor."
)
KOREAN = (
    "강화도 조약은 1876년에 일본과 조선 사이에 체결되었다. "
    "이 조약으로 세 개의 항구가 일본과의 무역에 개방되었다. "
    "부산이 가장 먼저 개항하였고, 원산과 인천이 뒤를 이었다. "
    "오사카와 나가사키의 상인들이 부산에 정착하여 항구 근처에 창고를 지었다."
)
REWRITE = (
    "In 1876 Japan and Joseon concluded a treaty at Ganghwa. Three harbors became open to Japanese "
    "merchants, which brought Joseon's isolation from foreign trade to an end. Busan opened first; Wonsan "
    "and Incheon came within seven years, and traders from Osaka and Nagasaki put up warehouses beside "
    "Busan's harbor."
)
VERIFIER = Verifier(language=LanguageConfig(), regions=("US", "KR"))


def passage(text: str = ENGLISH, language: str = "en") -> ContextRow:
    return factories.context_row(text).model_copy(update={"language": language, "chars": len(text)})


@dataclass
class Scripted:
    answer: Callable[[Ask], tuple[str, str | None]]
    asks: list[Ask] = field(default_factory=list[Ask])

    def __call__(self, ask: Ask) -> Reply:
        self.asks.append(ask)
        content, finish_reason = self.answer(ask)
        return Reply(
            generation_id=digest_of({"request": repr(ask.request)}),
            content=content,
            finish_reason=finish_reason,
        )


def replying(content: str, finish_reason: str = "stop") -> Scripted:
    return Scripted(lambda _: (content, finish_reason))


def produce_pairs(
    recipe: QaRecipe | SolveRecipe, context: ContextRow, generate: Scripted
) -> list[QaCandidate]:
    made = produce(recipe.kind, recipe, context, generate, VERIFIER)
    assert all(isinstance(candidate, QaCandidate) for candidate in made)
    return [candidate for candidate in made if isinstance(candidate, QaCandidate)]


def produce_texts(
    name: str,
    recipe: RephraseRecipe | EntiGraphRecipe | SpaRecipe | FocalRecipe | DialogueRecipe,
    context: ContextRow,
    generate: Scripted,
) -> list[TextCandidate]:
    made = produce(name, recipe, context, generate, VERIFIER)
    assert all(isinstance(candidate, TextCandidate) for candidate in made)
    return [candidate for candidate in made if isinstance(candidate, TextCandidate)]


def task(ask: Ask) -> str:
    return ask.request.messages[-1][1].split("\n\n---\n\n")[-1]


def qa_reply(**fields: object) -> str:
    reply: dict[str, object] = {
        "question": "When was the Treaty of Ganghwa signed?",
        "answer": "It was signed in 1876, between Japan and Joseon.",
        "short_answer": "1876",
        "evidence": ["The Treaty of Ganghwa was signed in 1876 between Japan and Joseon."],
    }
    return json.dumps(reply | fields, ensure_ascii=False)


def test_qa_accepts_a_grounded_pair_and_locates_its_evidence() -> None:
    generate = replying(qa_reply())
    [pair, _] = produce_pairs(QaRecipe(samples=2), passage(), generate)
    assert pair.accepted, pair.checks
    [evidence] = pair.evidence
    assert ENGLISH[evidence.start : evidence.end] == evidence.quote.removesuffix("."), "words, not the stop"
    assert (pair.short_answer, pair.language) == ("1876", "en")
    assert pair.prompt_id == prompt_id(RecipeKind.QA, task(generate.asks[0]))


def test_qa_accepts_a_grounded_korean_pair() -> None:
    reply = qa_reply(
        question="강화도 조약은 언제 체결되었는가?",
        answer="강화도 조약은 1876년에 일본과 조선 사이에 체결되었다.",
        short_answer="1876년",
        evidence=["강화도 조약은 1876년에 일본과 조선 사이에 체결되었다."],
    )
    [pair, _] = produce_pairs(QaRecipe(samples=2), passage(KOREAN, "ko"), replying(reply))
    assert pair.accepted, pair.checks
    assert pair.language == "ko"


@pytest.mark.parametrize(
    "content",
    ["```json\n" + qa_reply() + "\n```", "Here is the pair:\n" + qa_reply()],
    ids=["code fence", "prose before"],
)
def test_qa_reads_json_wrapped_in_a_fence_or_prose(content: str) -> None:
    [pair, _] = produce_pairs(QaRecipe(samples=2), passage(), replying(content))
    assert pair.accepted, pair.checks


@pytest.mark.parametrize(
    "content",
    ["", "not json", qa_reply(evidence="The Treaty of Ganghwa was signed in 1876."), qa_reply(question="  ")],
    ids=["empty", "prose", "evidence as a string", "blank question"],
)
def test_qa_stores_unreadable_replies_as_rejected(content: str) -> None:
    [pair, _] = produce_pairs(QaRecipe(samples=2), passage(), replying(content))
    assert not pair.accepted
    assert [check.name for check in pair.checks if not check.passed] == ["parsed"]


def test_an_empty_short_answer_reads_as_none() -> None:
    [pair, _] = produce_pairs(QaRecipe(samples=2), passage(), replying(qa_reply(short_answer="")))
    assert pair.short_answer is None
    assert pair.accepted


def test_qa_question_kinds_follow_a_seeded_permutation() -> None:
    recipe = QaRecipe(samples=3)
    produced = produce_pairs(recipe, passage(), replying(qa_reply()))
    kinds = [candidate.facets[0].value for candidate in produced]
    assert kinds == [
        kind.value for kind in permutation("qa", recipe, passage().text_sha256, list(recipe.kinds))[:3]
    ]
    assert len(set(kinds)) == 3


def test_duplicate_questions_in_a_unit_fail_unique() -> None:
    first, second = produce_pairs(QaRecipe(samples=2), passage(), replying(qa_reply()))
    assert first.accepted
    assert [check.name for check in second.checks if not check.passed] == ["unique"]


def test_qa_rejects_an_unsupported_short_answer_and_an_abstaining_answer() -> None:
    reply = qa_reply(short_answer="seven years", answer="The passage does not say who signed it.")
    [pair, _] = produce_pairs(QaRecipe(samples=2), passage(), replying(reply))
    assert {check.name for check in pair.checks if not check.passed} == {"short_answer", "refusal"}


RATIONALE = (
    "The passage dates the treaty «signed in 1876 between Japan and Joseon». It names the first port: "
    "«Busan was the first of the ports to open»."
)


def test_qa_asks_six_kinds_of_question_once_each_in_six_samples() -> None:
    recipe = QaRecipe(samples=6, kinds=tuple(QuestionKind))
    generate = replying(qa_reply())
    produced = produce_pairs(recipe, passage(), generate)
    kinds = {candidate.facets[0].value for candidate in produced}
    assert kinds == {"fact", "explanation", "synthesis", "application", "counterfactual", "critique"}
    asked = {task(ask) for ask in generate.asks}
    assert any("new case the passage does not mention" in text for text in asked)
    assert any("if one stated condition were different" in text for text in asked)
    assert any("plausible but mistaken reading" in text for text in asked)


def test_qa_without_rationales_asks_what_version_two_asked() -> None:
    assert QaRecipe().rationale is False
    for kind in (QuestionKind.FACT, QuestionKind.EXPLANATION, QuestionKind.SYNTHESIS):
        assert "rationale" not in qa_task(kind)
        assert "«" not in qa_task(kind)
    generate = replying(qa_reply())
    [pair, _] = produce_pairs(QaRecipe(samples=2), passage(), generate)
    assert pair.rationale is None
    assert "rationale" not in str(generate.asks[0].request.schema)


def test_qa_with_rationales_asks_one_for_every_kind_but_fact() -> None:
    recipe = QaRecipe(samples=6, kinds=tuple(QuestionKind), rationale=True)
    generate = replying(qa_reply(rationale=RATIONALE))
    produced = produce_pairs(recipe, passage(), generate)
    asked_rationale = {
        candidate.facets[0].value: "rationale" in str(ask.request.schema)
        for candidate, ask in zip(produced, generate.asks, strict=True)
    }
    assert asked_rationale == {kind.value: kind is not QuestionKind.FACT for kind in QuestionKind}
    with_one = [candidate for candidate in produced if candidate.facets[0].value != "fact"]
    assert all(candidate.rationale == RATIONALE for candidate in with_one)
    assert all("rationale_quotes" in {check.name for check in candidate.checks} for candidate in with_one)
    [fact] = [candidate for candidate in produced if candidate.facets[0].value == "fact"]
    assert fact.rationale is None


@pytest.mark.parametrize(
    "rationale",
    [
        "It was signed in 1876, as the passage says.",
        "The passage says «signed in 1877 between Japan and Joseon».",
        None,
    ],
    ids=["no quote", "a quote not in the passage", "missing"],
)
def test_qa_rejects_a_rationale_that_does_not_quote_the_passage(rationale: str | None) -> None:
    recipe = QaRecipe(samples=1, kinds=(QuestionKind.EXPLANATION,), rationale=True)
    generate = replying(qa_reply(rationale=rationale))
    [pair] = produce_pairs(recipe, passage(), generate)
    assert [check.name for check in pair.checks if not check.passed] == ["rationale_quotes"]


def test_rephrase_styles_are_distinct_then_cycle() -> None:
    generate = replying(REWRITE)
    produced = produce_texts("rephrase", RephraseRecipe(samples=8), passage(), generate)
    styles = [candidate.facets[0].value for candidate in produced]
    assert len(set(styles[:6])) == 6
    assert styles[6:] == styles[:2]


def test_rephrase_accepts_a_faithful_rewrite() -> None:
    [candidate] = produce_texts("rephrase", RephraseRecipe(), passage(), replying(REWRITE))
    assert candidate.accepted, candidate.checks
    assert candidate.kind is RecipeKind.REPHRASE


@pytest.mark.parametrize(
    ("content", "finish_reason", "failing"),
    [
        (ENGLISH, "stop", {"copy"}),
        (REWRITE.replace("1876", "1877"), "stop", {"numbers"}),
        (REWRITE + " Write to treaty@example.org.", "stop", {"personal_data"}),
        ("Here is the rewritten passage:\n" + REWRITE, "stop", {"preamble"}),
        (REWRITE, "length", {"finished"}),
        ("Short.", "stop", {"length"}),
    ],
    ids=["copied", "invented number", "invented email", "preamble", "truncated", "too short"],
)
def test_rephrase_rejects_by_the_matching_check(content: str, finish_reason: str, failing: set[str]) -> None:
    [candidate] = produce_texts("rephrase", RephraseRecipe(), passage(), replying(content, finish_reason))
    assert {check.name for check in candidate.checks if not check.passed} == failing


def test_asks_share_the_passage_prefix_and_vary_only_the_task() -> None:
    generate = replying(REWRITE)
    produce_texts("rephrase", RephraseRecipe(samples=3), passage(), generate)
    for ask in generate.asks:
        assert ask.request.messages[0] == ("system", SYSTEM)
        assert ask.request.messages[1][1].startswith(f"Passage:\n\n{ENGLISH}\n\n---\n\n")
        assert ask.request.schema is None
        assert (ask.request.temperature, ask.request.max_tokens) == (0.8, 4096)
    assert len({ask.request.seed for ask in generate.asks}) == 3
    assert all(0 <= ask.request.seed < 2**31 for ask in generate.asks)


def test_prompt_ids_differ_per_style_and_ignore_the_passage() -> None:
    other = passage(KOREAN, "ko")
    first, second = replying(REWRITE), replying(REWRITE)
    produce_texts("rephrase", RephraseRecipe(styles=(RephraseStyle.FAQ,)), passage(), first)
    produce_texts("rephrase", RephraseRecipe(styles=(RephraseStyle.FAQ,)), other, second)
    assert first.asks[0].prompt_id == second.asks[0].prompt_id
    produce_texts("rephrase", RephraseRecipe(styles=(RephraseStyle.LECTURE,)), passage(), second)
    assert second.asks[-1].prompt_id != first.asks[0].prompt_id


def entities_then_relations(ask: Ask) -> tuple[str, str | None]:
    if ask.request.schema is not None:
        return json.dumps({"entities": ["Treaty of Ganghwa", "Japan", "Joseon", "Busan", "Atlantis"]}), "stop"
    a, b = ask.request.messages[-1][1].split("explaining how ")[1].split(" relate")[0].split(" and ")
    relation = (
        f"{a} and {b} meet in the passage's account of the opening of ports to Japanese trade in 1876, an "
        "agreement that brought merchants to new harbors and ended a long period of isolation."
    )
    return relation, "stop"


def test_entigraph_relates_distinct_pairs_of_found_entities() -> None:
    generate = Scripted(entities_then_relations)
    produced = produce_texts("entigraph", EntiGraphRecipe(samples=3), passage(), generate)
    pairs = [candidate.facets[0].value for candidate in produced]
    assert len(set(pairs)) == 3
    assert not any("Atlantis" in pair for pair in pairs), "an entity the passage never names is dropped"
    assert all(candidate.accepted for candidate in produced), [candidate.checks for candidate in produced]
    entities_ask = generate.asks[0]
    assert all(len(candidate.generation_ids) == 2 for candidate in produced)
    assert {candidate.prompt_id for candidate in produced} == {produced[0].prompt_id}
    assert produced[0].prompt_id != entities_ask.prompt_id


def test_entigraph_with_fewer_than_two_entities_yields_one_rejection() -> None:
    generate = replying(json.dumps({"entities": ["Atlantis", "Japan"]}))
    [candidate] = produce_texts("entigraph", EntiGraphRecipe(), passage(), generate)
    assert not candidate.accepted
    assert candidate.checks[-1].name == "entities"
    assert candidate.checks[-1].detail == "1 of 2 entities found in the passage"
    assert len(generate.asks) == 1


def test_seeds_and_permutations_are_deterministic() -> None:
    recipe = QaRecipe()
    assert seed_for("qa", recipe, "s" * 64, 0, "qa") == seed_for("qa", recipe, "s" * 64, 0, "qa")
    assert seed_for("qa", recipe, "s" * 64, 0, "qa") != seed_for("qa", recipe, "s" * 64, 1, "qa")
    items = list(QuestionKind)
    assert permutation("qa", recipe, "s" * 64, items) == permutation("qa", recipe, "s" * 64, items)
    assert sorted(permutation("qa", recipe, "s" * 64, items)) == sorted(items)


def test_selection_by_share_depends_only_on_the_passage_and_grows_with_share() -> None:
    texts = [f"{index:064x}" for index in range(2000)]
    small = {text for text in texts if selects("qa", QaRecipe(share=0.1), text)}
    large = {text for text in texts if selects("qa", QaRecipe(share=0.3), text)}
    assert small < large
    assert 120 < len(small) < 280
    assert not any(selects("qa", QaRecipe(share=0.0), text) for text in texts)
    assert all(selects("qa", QaRecipe(share=1.0), text) for text in texts)


@pytest.mark.parametrize(
    ("entities", "context", "found"),
    [
        (["Inch", "Japan", "Joseon"], passage(), "Japan | Joseon"),
        (["부산", "인천"], passage(KOREAN, "ko"), "부산 | 인천"),
    ],
    ids=["not inside a longer latin word", "korean with a particle attached"],
)
def test_an_entity_is_found_only_as_a_word(entities: list[str], context: ContextRow, found: str) -> None:
    def named(ask: Ask) -> tuple[str, str | None]:
        if ask.request.schema is not None:
            return json.dumps({"entities": entities}, ensure_ascii=False), "stop"
        return entities_then_relations(ask)

    produced = produce_texts("entigraph", EntiGraphRecipe(samples=3), context, Scripted(named))
    assert [candidate.facets[0].value for candidate in produced] == [found]


FAITHFUL = "Use only what the passage states; add no fact, name, number or date it does not contain."


def lettered(ask: Ask) -> str:
    return "".join(chr(ord("a") + int(digit)) for digit in str(ask.request.seed))


def varied(ask: Ask) -> tuple[str, str | None]:
    return f"{REWRITE} So it went, {lettered(ask)}.", "stop"


def test_spa_asks_each_template_once_a_round_with_the_faithfulness_constraint() -> None:
    generate = Scripted(varied)
    produced = produce_texts("spa", SpaRecipe(rounds=2), passage(), generate)
    templates = [candidate.facets[0].value for candidate in produced]
    assert len(produced) == 14
    assert sorted(templates[:7]) == sorted(template.value for template in SpaTemplate)
    assert templates[7:] == templates[:7]
    assert len({candidate.seed for candidate in produced}) == 14, "a second round asks anew"
    assert all(FAITHFUL in task(ask) for ask in generate.asks)
    assert all(candidate.kind is RecipeKind.SPA and candidate.accepted for candidate in produced)
    assert {candidate.facets[0].name for candidate in produced} == {"template"}


def test_spa_rejects_an_invented_number_as_rephrase_does() -> None:
    [candidate] = produce_texts(
        "spa", SpaRecipe(samples=1), passage(), replying(REWRITE.replace("1876", "1877"))
    )
    assert [check.name for check in candidate.checks if not check.passed] == ["numbers"]


QUESTIONS = ["When was the treaty signed?", "Which port opened first?", "when was the treaty SIGNED"]


def focal_reply(ask: Ask) -> tuple[str, str | None]:
    if "distinct questions" in task(ask):
        return json.dumps({"questions": QUESTIONS}), "stop"
    return json.dumps({"rewrite": REWRITE, "answer": "In 1876,\nbetween Japan and Joseon."}), "stop"


def test_focal_rewrites_toward_each_distinct_question_and_appends_it_with_its_answer() -> None:
    generate = Scripted(focal_reply)
    produced = produce_texts("focal", FocalRecipe(), passage(), generate)
    assert [candidate.facets[0].value for candidate in produced] == QUESTIONS[:2], "the repeat is dropped"
    first = produced[0]
    assert first.text == f"{REWRITE}\n\nWhen was the treaty signed?\nIn 1876, between Japan and Joseon."
    assert first.accepted, first.checks
    assert "qa_appended" in {check.name for check in first.checks}
    assert first.kind is RecipeKind.FOCAL
    assert len(first.generation_ids) == 2, "the listing and the rewrite"
    assert "When was the treaty signed?" in task(generate.asks[1])
    assert prompt_id(RecipeKind.FOCAL, task(generate.asks[1])) != first.prompt_id, "no question in the id"
    assert first.prompt_id == produced[1].prompt_id


def test_focal_without_questions_yields_one_rejection() -> None:
    [candidate] = produce_texts("focal", FocalRecipe(), passage(), replying("no json"))
    assert not candidate.accepted
    assert [check.name for check in candidate.checks if not check.passed] == ["parsed"]


def dialogue(turns: int, speakers: tuple[str, ...] = ("Student", "Teacher")) -> str:
    lines = [
        f"{speakers[index % len(speakers)]}: {sentence}"
        for index, sentence in enumerate((REWRITE.split(". ") * 4)[:turns])
    ]
    return "\n".join(lines)


def test_dialogue_is_deep_and_asks_each_role_frame() -> None:
    recipe = DialogueRecipe()
    assert (recipe.generator, recipe.samples) == ("deep", 2)
    generate = Scripted(lambda ask: (f"{dialogue(8)} So it went, {lettered(ask)}.", "stop"))
    produced = produce_texts("dialogue", DialogueRecipe(samples=4), passage(), generate)
    assert sorted(candidate.facets[0].value for candidate in produced) == sorted(
        role.value for role in DialogueRoles
    )
    assert all(candidate.accepted for candidate in produced), [candidate.checks for candidate in produced]
    assert all("eight to sixteen turns" in task(ask) for ask in generate.asks)


@pytest.mark.parametrize(
    ("content", "failing"),
    [
        (dialogue(5), {"turns"}),
        (dialogue(9, ("Student", "Teacher", "Parent")), {"two_speakers"}),
        (dialogue(8).replace("Teacher:", "Student:", 1), {"two_speakers"}),
    ],
    ids=["too few turns", "three speakers", "one speaker twice in a row"],
)
def test_dialogue_rejects_by_turns_and_speakers(content: str, failing: set[str]) -> None:
    [candidate] = produce_texts("dialogue", DialogueRecipe(samples=1), passage(), replying(content))
    assert {check.name for check in candidate.checks if not check.passed} == failing


PROCEDURE = (
    "To find a port's yearly dues, a clerk multiplied its 12 monthly visits by the 15 coins each visit cost. "
    "Busan paid its dues first, and Wonsan paid after the spring audit. "
    "A port that missed a payment paid twice the dues the next year, which the clerk recorded in red ink."
)


def solve_reply(ask: Ask, **fields: object) -> tuple[str, str | None]:
    if "has_procedure" in task(ask):
        return json.dumps({"has_procedure": True}), "stop"
    reply: dict[str, object] = {
        "problem": "A port is visited every month of the year. What are its yearly dues?",
        "solution": "It is visited 12 times a year.\nEach visit costs 15 coins.\n12 times 15 is 180.\n"
        "The yearly dues are 180 coins.",
        "final_answer": "180 coins",
        "evidence": ["a clerk multiplied its 12 monthly visits by the 15 coins each visit cost"],
    }
    return json.dumps(reply | fields), "stop"


def test_solve_asks_the_bulk_generator_whether_the_passage_states_a_procedure_first() -> None:
    generate = Scripted(solve_reply)
    [pair] = produce_pairs(SolveRecipe(), passage(PROCEDURE), generate)
    classify, solve = generate.asks
    assert (classify.role, classify.request.temperature) == ("bulk", 0.0)
    assert solve.role is None, "the recipe's own role: deep"
    assert SolveRecipe().generator == "deep"
    assert pair.accepted, pair.checks
    assert (pair.question, pair.facets[0].name) == (
        "A port is visited every month of the year. What are its yearly dues?",
        "procedure",
    )
    assert pair.answer.endswith("The yearly dues are 180 coins.")
    assert pair.short_answer is None, "180 is derived, not copied from the passage"
    assert {"final_answer", "numbers"} <= {check.name for check in pair.checks}


def test_a_passage_without_a_procedure_yields_one_rejection_and_no_solve_request() -> None:
    generate = replying(json.dumps({"has_procedure": False}))
    [pair] = produce_pairs(SolveRecipe(), passage(), generate)
    assert len(generate.asks) == 1
    assert [check.name for check in pair.checks if not check.passed] == ["has_procedure"]


def test_a_final_answer_the_passage_states_is_the_short_answer() -> None:
    fields = {"final_answer": "15 coins", "solution": "Each visit cost 15 coins.\nThe answer is 15 coins."}
    generate = Scripted(lambda ask: solve_reply(ask, **fields))
    [pair] = produce_pairs(SolveRecipe(), passage(PROCEDURE), generate)
    assert pair.accepted, pair.checks
    assert pair.short_answer == "15 coins"


@pytest.mark.parametrize(
    ("fields", "failing"),
    [
        (
            {"solution": "12 times 15 is 181.\nThe dues are 181 coins.", "final_answer": "181 coins"},
            {"numbers"},
        ),
        ({"solution": "12 times 15 is 180.\nSo it is done."}, {"final_answer"}),
        ({"problem": "A port pays 77 coins a visit. What are its dues?"}, {"numbers"}),
    ],
    ids=["an underivable number", "no final answer on the last line", "an invented number in the problem"],
)
def test_solve_rejects_by_the_matching_check(fields: dict[str, object], failing: set[str]) -> None:
    generate = Scripted(lambda ask: solve_reply(ask, **fields))
    [pair] = produce_pairs(SolveRecipe(), passage(PROCEDURE), generate)
    assert {check.name for check in pair.checks if not check.passed} == failing


HARBOR = (
    "The harbor of Busan was dredged in 1902 so that larger steamships could dock. "
    "Fishermen from Busan then sold their catch directly to the steamship companies, and the fish market "
    "moved closer to the pier."
)
HARBOR_QUOTE = "The harbor of Busan was dredged in 1902 so that larger steamships could dock."
FUSED: dict[str, object] = {
    "question": "In what year was the harbor of the first port opened under the Treaty of Ganghwa dredged?",
    "answer": "The first port to open was Busan, and its harbor was dredged in 1902.",
    "short_answer": "1902",
    "evidence": [
        {"passage": 1, "quote": "Busan was the first of the ports to open"},
        {"passage": 2, "quote": HARBOR_QUOTE},
    ],
    "rationale": "The first port was Busan: «Busan was the first of the ports to open». Its harbor was "
    "dredged in 1902: «The harbor of Busan was dredged in 1902».",
}


def placed(  # noqa: PLR0913
    text: str,
    *,
    doc: str = "d1",
    section: int = 1,
    work: str = "w1",
    split: str = "train",
    language: str = "en",
) -> Partner:
    context = passage(text, language).model_copy(update={"doc_sha256": doc * 32})
    return Partner(context=context, split=split, work_id=work, section=section)


def test_a_partner_shares_an_entity_as_a_word_and_the_split_but_not_the_section_or_an_edition() -> None:
    own = placed(ENGLISH)
    elsewhere = placed(HARBOR, doc="d2", work="w2")
    later = placed(HARBOR + " Later.", section=2)
    same_section = placed(HARBOR + " Again.")
    edition = placed(HARBOR + " An edition.", doc="d3")
    held_out = placed(HARBOR + " Held out.", doc="d4", work="w4", split="test")
    korean = placed(HARBOR + " 부산.", doc="d5", work="w5", language="ko")
    inside_a_word = placed(
        "The Busanese merchants of the harbor sold fish to steamship companies.", doc="d6", work="w6"
    )
    pool = Partners([own, elsewhere, later, same_section, edition, held_out, korean, inside_a_word])
    found = {partner.context.text for partner in pool.find(own.context, "Busan", cross_work=True)}
    assert found == {HARBOR, HARBOR + " Later."}
    within = {partner.context.text for partner in pool.find(own.context, "Busan", cross_work=False)}
    assert within == {HARBOR + " Later."}
    assert pool.find(own.context, "Osaka", cross_work=True) == []


def bridge_answer(*, shortcut: bool = False, **fused: object) -> Callable[[Ask], tuple[str, str | None]]:
    def answer(ask: Ask) -> tuple[str, str | None]:
        system, user = (content for _, content in ask.request.messages)
        if system == ANSWER_SYSTEM:
            return ("1902" if shortcut and HARBOR in user else "I do not know."), "stop"
        asked = task(ask)
        if asked.startswith("List up to"):
            return json.dumps({"entities": ["Busan", "Osaka"]}), "stop"
        if "Write two questions" in asked:
            first, second = "Which port opened first?", "When was the harbor of Busan dredged?"
            return json.dumps({"first": first, "second": second}), "stop"
        return json.dumps(FUSED | fused), "stop"

    return answer


def bridges(generate: Scripted, *partners: Partner) -> list[BridgeCandidate]:
    pool = Partners([placed(ENGLISH), *partners])
    made = produce("bridge", BridgeRecipe(), passage(), generate, VERIFIER, partners=pool)
    assert all(isinstance(candidate, BridgeCandidate) for candidate in made)
    return [candidate for candidate in made if isinstance(candidate, BridgeCandidate)]


def test_bridge_fuses_two_questions_about_an_entity_two_passages_share() -> None:
    generate = Scripted(bridge_answer())
    [bridge] = bridges(generate, placed(HARBOR, doc="d2", work="w2"))
    assert bridge.accepted, bridge.pair.checks
    assert bridge.partner is not None
    assert bridge.partner.text == HARBOR
    assert bridge.pair.facets == (Facet(name="bridge", value="Busan"),)
    assert bridge.pair.short_answer == "1902"
    [mine] = bridge.pair.evidence
    [theirs] = bridge.partner_evidence
    assert ENGLISH[mine.start : mine.end] == "Busan was the first of the ports to open"
    assert HARBOR[theirs.start : theirs.end].startswith("The harbor of Busan was dredged in 1902")
    assert bridge.pair.rationale == FUSED["rationale"]
    roles = [ask.role for ask in generate.asks]
    assert roles == ["bulk", None, None, "bulk", "bulk"], "list, ask, fuse; then each passage alone"
    messages = [ask.request.messages[-1][1] for ask in generate.asks]
    assert messages[1].startswith(f"Passage 1:\n\n{ENGLISH}\n\nPassage 2:\n\n{HARBOR}")
    alone = {message.split("\n\n")[1] for message in messages[3:]}
    assert alone == {ENGLISH, HARBOR}
    assert "Busan" not in bridge.pair.prompt_id
    assert {check.name for check in bridge.pair.checks} >= {"hidden", "no_shortcut", "rationale_quotes"}


def test_a_passage_without_a_partner_yields_one_rejection() -> None:
    generate = Scripted(bridge_answer())
    [bridge] = bridges(generate)
    assert bridge.partner is None
    assert [check.name for check in bridge.pair.checks if not check.passed] == ["partner"]
    assert len(generate.asks) == 1


@pytest.mark.parametrize(
    ("fused", "shortcut", "failing"),
    [
        ({"question": "In what year was the harbor of Busan dredged?"}, False, {"hidden"}),
        ({}, True, {"no_shortcut"}),
        ({"evidence": [{"passage": 2, "quote": HARBOR_QUOTE}]}, False, {"evidence", "short_answer"}),
        ({"short_answer": None}, False, {"short_answer"}),
        ({"rationale": "It was 1902."}, False, {"rationale_quotes"}),
    ],
    ids=[
        "names the entity",
        "one passage answers",
        "evidence from one passage",
        "no short answer",
        "unquoted",
    ],
)
def test_bridge_rejects_by_the_matching_check(
    fused: dict[str, object], shortcut: bool, failing: set[str]
) -> None:
    [bridge] = bridges(
        Scripted(bridge_answer(shortcut=shortcut, **fused)), placed(HARBOR, doc="d2", work="w2")
    )
    assert {check.name for check in bridge.pair.checks if not check.passed} == failing
