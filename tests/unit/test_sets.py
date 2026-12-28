import io
import json
from collections import Counter
from dataclasses import replace
from typing import Any

import pyarrow.json as paj
import pytest

from chaos_to_model.config import ExportProfile
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.synthesis import ABSTENTIONS, SetKind, Trainer
from chaos_to_model.export import verifier
from chaos_to_model.export.decontamination import Screening, Targets
from chaos_to_model.export.sets import (
    SYSTEM,
    PairFacts,
    SetRow,
    Sets,
    _Builder,  # pyright: ignore[reportPrivateUsage]
    build_sets,
    split_file,
)
from chaos_to_model.proxy import _conversation, _question, _said  # pyright: ignore[reportPrivateUsage]
from chaos_to_model.store.rows import Evidence
from tests import factories

PASSAGE = "The press in town 12 printed 36 pamphlets that week. Readers argued about pamphlet 7 for days."
OTHER = "Merchants from Osaka settled in Busan and built warehouses near the harbor within a decade."
ELSEWHERE = "Fishermen in Mokpo mended their nets each spring before the boats went out to the islands."
QUOTE = "The press in town 12 printed 36 pamphlets that week."
DRAW_ALL = ExportProfile(abstain_share=1.0, sft_abstain=True)
NEVER = ExportProfile(abstain_share=0.0)


def facts(  # noqa: PLR0913
    number: int,
    text: str = PASSAGE,
    *,
    work: str = "w1",
    split: str = "train",
    language: str = "en",
    short: str | None = "36 pamphlets",
) -> PairFacts:
    context = factories.context_row(text).model_copy(
        update={"id": f"c{number:063d}", "language": language, "doc_sha256": f"{number:064d}"}
    )
    pair = factories.qa_pair_row(context.id).model_copy(
        update={
            "id": f"p{number:063d}",
            "doc_sha256": context.doc_sha256,
            "language": language,
            "short_answer": short,
            "question": f"How many pamphlets ({chr(96 + number % 26)}) did the press in town 12 print?",
            "evidence": (Evidence(quote=QUOTE, start=0, end=len(QUOTE)),) if text == PASSAGE else (),
        }
    )
    document = factories.chosen_document(doc_sha256=context.doc_sha256, work_id=work, split=split)
    return PairFacts(pair=pair, context=context, document=document)


def built(pairs: list[PairFacts], profile: ExportProfile = DRAW_ALL) -> Sets:
    return build_sets(pairs, profile, factories.step("export"))


def variants(sets: Sets) -> Counter[str]:
    return Counter(row.meta.variant for rows in sets.rows.values() for row in rows)


def first_abstention(sets: Sets) -> SetRow:
    [row] = [
        row
        for row in sets.rows[SetKind.SFT]
        if row.meta.variant == "abstain" and row.meta.qa_ids == ("p" + f"{1:063d}",)
    ]
    return row


def test_every_pair_is_an_answer_and_a_short_answer_an_rl_task() -> None:
    sets = built([facts(1), facts(2, OTHER, short=None)], NEVER)
    assert variants(sets) == {"answer": 2, "short": 1, "exact": 1}
    [task] = sets.rows[SetKind.RL]
    assert task.row["answer"] == "36 pamphlets"


def test_a_short_answer_is_also_taught_as_the_rl_task_asks_for_it() -> None:
    sets = built([facts(1)], NEVER)
    [task] = sets.rows[SetKind.RL]
    [short] = [row for row in sets.rows[SetKind.SFT] if row.meta.variant == "short"]
    assert short.row["prompt"] == task.row["prompt"]
    assert short.row["completion"] == [{"role": "assistant", "content": "36 pamphlets"}]


def test_an_abstention_partner_shares_split_and_language_but_not_work_or_evidence() -> None:
    pairs = [
        facts(1),
        facts(2, OTHER, work="w2"),
        facts(3, PASSAGE.upper(), work="w3"),
        facts(4, OTHER, work="w1"),
        facts(5, ELSEWHERE, work="w5", split="test"),
        facts(6, OTHER, work="w6", language="de"),
    ]
    row = first_abstention(built(pairs))
    assert row.meta.context_ids == ("c" + f"{1:063d}", "c" + f"{2:063d}")
    assert OTHER in str(row.row["prompt"])
    assert row.row["completion"] == [{"role": "assistant", "content": ABSTENTIONS["en"]}]


def test_abstention_gives_up_without_a_partner_or_a_phrase() -> None:
    sets = built([facts(1), facts(2, OTHER, work="w1"), facts(3, language="sw", work="w3")])
    assert sets.abstention == {"drawn": 3, "no_partner": 2, "no_phrase": 1}
    assert variants(sets)["abstain"] == 0


def test_preference_pairs_balance_answering_and_abstaining() -> None:
    sets = built([facts(1), facts(2, OTHER, work="w2")])
    preference = sets.rows[SetKind.PREFERENCE]
    by_variant = {row.meta.variant: row.row for row in preference if row.meta.qa_ids == ("p" + f"{1:063d}",)}
    answer = by_variant["prefer_answer"]
    assert answer["chosen"] == [{"role": "assistant", "content": factories.qa_pair_row().answer}]
    assert answer["rejected"] == [{"role": "assistant", "content": ABSTENTIONS["en"]}]
    abstain = by_variant["prefer_abstain"]
    assert (abstain["chosen"], abstain["rejected"]) == (answer["rejected"], answer["chosen"])
    assert variants(sets)["prefer_answer"] == variants(sets)["prefer_abstain"]


def test_trl_rows_match_trls_documented_shapes() -> None:
    sets = built([facts(1), facts(2, OTHER, work="w2")])
    system = {"role": "system", "content": SYSTEM}
    for row in sets.rows[SetKind.SFT]:
        assert list(row.row) == ["id", "prompt", "completion"]
        assert row.row["prompt"][0] == system
        assert [message["role"] for message in row.row["prompt"]] == ["system", "user"]
    for row in sets.rows[SetKind.PREFERENCE]:
        assert list(row.row) == ["id", "prompt", "chosen", "rejected"]
    for row in sets.rows[SetKind.RL]:
        assert list(row.row) == ["id", "prompt", "answer"]
        assert row.row["prompt"][-1]["content"].endswith(
            "Reply with only the answer, copied exactly from the passage."
        )


def test_mlx_rows_match_mlx_lm_loras_documented_shapes() -> None:
    sets = built([facts(1), facts(2, OTHER, work="w2")], ExportProfile(abstain_share=1.0, trainer="mlx"))
    for row in sets.rows[SetKind.SFT]:
        assert list(row.row) == ["id", "messages"]
        assert [message["role"] for message in row.row["messages"]] == ["system", "user", "assistant"]
    for row in sets.rows[SetKind.PREFERENCE]:
        assert list(row.row) == ["id", "system", "prompt", "chosen", "rejected"]
        assert all(isinstance(row.row[key], str) for key in ("system", "prompt", "chosen", "rejected"))
    for row in sets.rows[SetKind.RL]:
        assert list(row.row) == ["id", "system", "prompt", "answer"]


def test_row_ids_are_content_digests_and_a_repeated_row_is_kept_once() -> None:
    sets = built([facts(1, short=None), facts(1, short=None)], NEVER)
    [row] = sets.rows[SetKind.SFT]
    content: dict[str, Any] = {key: value for key, value in row.row.items() if key != "id"}
    assert row.row["id"] == digest_of({"set": "sft", "row": content})
    assert row.meta.id == row.row["id"]


def test_meta_carries_rights_lineage_and_generation() -> None:
    row = first_abstention(built([facts(1), facts(2, OTHER, work="w2")]))
    assert row.meta.doc_sha256s == (f"{1:064d}", f"{2:064d}")
    assert [source.doc_sha256 for source in row.meta.rights] == list(row.meta.doc_sha256s)
    assert row.meta.synthesis.kind == "qa"
    assert row.meta.synthesis.source_ids == row.meta.context_ids
    assert row.meta.lineage.steps[-1].op == "export"


def test_only_the_sets_a_profile_names_are_built() -> None:
    assert set(built([facts(1)], ExportProfile(sets=(SetKind.RL,), abstain_share=0.0)).rows) == {SetKind.RL}


def test_validation_is_written_as_valid() -> None:
    assert [split_file(split) for split in ("train", "validation", "test")] == ["train", "valid", "test"]


def test_a_partner_on_the_questions_topic_is_skipped() -> None:
    on_topic = "The press of a far town printed pamphlets about the harbor; nobody counted them that year."
    row = first_abstention(built([facts(1), facts(2, on_topic, work="w2"), facts(3, OTHER, work="w3")]))
    assert row.meta.context_ids[1] == "c" + f"{3:063d}", "the question's own topic is not where to abstain"


def test_a_rationale_is_the_answers_first_paragraph_only_when_the_profile_says_inline() -> None:
    first, rationale = facts(1), "Because «36 pamphlets» were printed."
    reasoned = replace(first, pair=first.pair.model_copy(update={"rationale": rationale}))
    assert ExportProfile().rationale == "none", "rationales are tried as an arm first (§12.6)"
    plain = built([reasoned], NEVER)
    inline = built([reasoned], ExportProfile(abstain_share=0.0, rationale="inline"))
    answers = {
        name: [row.row["completion"][0]["content"] for row in sets.rows[SetKind.SFT]]
        for name, sets in (("none", plain), ("inline", inline))
    }
    answer = reasoned.pair.answer
    assert sorted(answers["none"]) == sorted([answer, "36 pamphlets"])
    assert sorted(answers["inline"]) == sorted(
        [f"Because «36 pamphlets» were printed.\n\n{answer}", "36 pamphlets"]
    ), "the short answer never carries one"
    [task] = inline.rows[SetKind.RL]
    assert task.row["answer"] == "36 pamphlets"


def bridged(number: int, partner: PairFacts) -> PairFacts:
    own = facts(number)
    pair = own.pair.model_copy(
        update={
            "recipe": "bridge",
            "partner_context_id": partner.context.id,
            "partner_doc_sha256": partner.context.doc_sha256,
            "partner_evidence": (Evidence(quote=OTHER, start=0, end=len(OTHER)),),
        }
    )
    return PairFacts(pair, own.context, own.document, partner=(partner.context, partner.document))


def test_a_bridge_asks_its_question_of_both_passages_and_gets_no_variants_or_abstention() -> None:
    second = facts(2, OTHER, work="w2")
    sets = built([bridged(1, second)], DRAW_ALL)
    assert variants(sets) == {"answer": 1, "short": 1, "exact": 1}
    [task] = sets.rows[SetKind.RL]
    prompt = task.row["prompt"][1]["content"]
    assert prompt.startswith(f"Passage 1:\n\n{PASSAGE}\n\nPassage 2:\n\n{OTHER}\n\nQuestion: ")
    assert task.meta.context_ids == (f"c{1:063d}", f"c{2:063d}")
    assert task.meta.work_ids == ("w1", "w2")
    assert not sets.variants
    assert sets.variation["no_single_passage"] == 1
    assert sets.abstention["no_single_passage"] == 1


def test_a_held_out_bridges_passages_are_both_decontamination_targets() -> None:
    held = facts(2, OTHER, work="w2", split="test")
    bridge = bridged(1, held)
    test_bridge = replace(bridge, document=replace(bridge.document, split="test"))
    leaking = facts(3, OTHER + " Again.", work="w3")
    sets = built([test_bridge, leaking], NEVER)
    assert sets.decontamination is not None
    assert all(row.split == "test" or "w3" not in row.meta.work_ids for row in sets.rows[SetKind.SFT])


def test_abstention_stays_out_of_sft_unless_the_profile_opts_in() -> None:
    pairs = [facts(1), facts(2, OTHER, work="w2")]
    default = built(pairs, ExportProfile(abstain_share=1.0))
    assert "abstain" not in variants(default)
    assert {"prefer_abstain", "prefer_answer"} <= set(variants(default))
    opted = built(pairs, ExportProfile(abstain_share=1.0, sft_abstain=True))
    assert variants(opted)["abstain"] == variants(default)["prefer_abstain"] > 0, "one a drawn pair"


def asking(number: int, question: str, *, work: str, context_no: int) -> PairFacts:
    own = facts(number, f"{PASSAGE} Passage {chr(96 + number)}.", work=work)
    return PairFacts(
        own.pair.model_copy(update={"question": question}),
        own.context.model_copy(update={"context_no": context_no}),
        own.document,
    )


def test_a_question_an_earlier_passage_of_the_same_work_asked_is_left_out() -> None:
    first = asking(1, "How many pamphlets were printed?", work="w1", context_no=0)
    again = asking(2, "how many pamphlets were PRINTED", work="w1", context_no=3)
    elsewhere = asking(3, "How many pamphlets were printed?", work="w2", context_no=1)
    sets = built([again, elsewhere, first], NEVER)
    asked = {row.meta.qa_ids[0] for row in sets.rows[SetKind.SFT] if row.meta.variant == "answer"}
    assert asked == {first.pair.id, elsewhere.pair.id}
    assert sets.questions == {"repeated": 1}


def alt(number: int, text: str = PASSAGE, **kwargs: Any) -> PairFacts:
    found = facts(number, text, **kwargs)
    pair = found.pair.model_copy(update={"recipe": "questions.research", "question": f"(alt {number})"})
    return replace(found, pair=pair, source="alt")


def test_a_second_writers_pair_is_an_rl_task_beside_the_sets_and_nothing_else() -> None:
    own = [facts(1), facts(2, OTHER, work="w2"), facts(5, ELSEWHERE, work="w5", split="test")]
    sets = built([*own, alt(3, split="test"), alt(4, OTHER, work="w2", split="validation")])
    assert {row.meta.source for rows in sets.rows.values() for row in rows} == {"own"}
    assert not {f"p{n:063d}" for n in (3, 4)} & {
        row.meta.qa_ids[0] for rows in sets.rows.values() for row in rows
    }
    assert Counter((row.meta.source, row.split, row.meta.variant) for row in sets.alt) == {
        ("alt", "test", "exact"): 1,
        ("alt", "validation", "exact"): 1,
    }
    assert {row.meta.qa_ids[0] for row in sets.alt} == {f"p{3:063d}", f"p{4:063d}"}
    assert sets.alt_tally == {"test": 1, "validation": 1}
    assert all(list(row.row) == ["id", "prompt", "answer"] for row in sets.alt)
    of_alt = [row for row in sets.variants if row.row["of"] in {row.row["id"] for row in sets.alt}]
    assert of_alt
    assert {row.meta.source for row in of_alt} == {"alt"}


def test_adding_a_second_writer_changes_none_of_the_generators_rows() -> None:
    own = [facts(1), facts(2, OTHER, work="w2"), facts(5, ELSEWHERE, work="w5", split="test")]
    before = built(own)
    after = built([*own, alt(3, ELSEWHERE, work="w5", split="test"), alt(4, OTHER, work="w2")])
    for kind, rows in before.rows.items():
        assert [row.row for row in after.rows[kind]] == [row.row for row in rows], kind
    assert before.abstention == after.abstention


def test_a_second_writers_pair_makes_no_task_without_a_short_answer_or_one_already_made() -> None:
    same = alt(2)
    same = replace(same, pair=same.pair.model_copy(update={"question": facts(1).pair.question}))
    sets = built([facts(1), alt(3, short=None), same, alt(4), alt(5)], NEVER)
    assert sets.alt_tally == {"no_short_answer": 1, "same_as_own": 1, "train": 2}
    again = replace(alt(6), pair=alt(6).pair.model_copy(update={"question": alt(4).pair.question}))
    repeated = built([alt(4), again], NEVER)
    assert repeated.alt_tally == {"repeated": 1, "train": 1}, "a writer's own repeat, not the generator's"


def test_a_second_writers_held_out_pairs_are_decontamination_targets() -> None:
    training = facts(1, ELSEWHERE, work="w1")
    sets = built([training, alt(2, ELSEWHERE, work="w5", split="test")], NEVER)
    assert sets.decontamination is not None
    assert sets.decontamination.targets == 1
    assert not [row for rows in sets.rows.values() for row in rows if row.split == "train"], (
        "the training row shares the held-out question's passage"
    )


def _read_arrow_rows(rows: list[SetRow]) -> int:
    payload = "".join(json.dumps(row.row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
    return paj.read_json(io.BytesIO(payload.encode("utf-8"))).num_rows


@pytest.mark.parametrize("trainer", ["trl", "verl", "mlx", "mlx-vlm", "openai"])
def test_mixed_text_and_multimodal_sets_are_arrow_safe_and_preserve_deterministic_ids(
    trainer: Trainer,
) -> None:
    text_pair = facts(1, PASSAGE, work="w1")
    mm_pair = replace(
        facts(2, OTHER, work="w2", short="12 warehouses"),
        pair=facts(2, OTHER, work="w2", short="12 warehouses").pair.model_copy(
            update={
                "question": "How many warehouses did merchants from Osaka build near the harbor?",
                "answer": "They built 12 warehouses near the harbor.",
            }
        ),
        images=("assets/fig1.png",),
    )
    alt_mm = replace(alt(3, ELSEWHERE, work="w5", split="test"), images=("assets/fig2.png",))
    alt_text = alt(
        4,
        "Carpenters in Jeonju carved wooden printing blocks for seasonal almanacs.",
        work="w6",
        split="validation",
    )
    profile = ExportProfile(
        trainer=trainer,
        sets=(SetKind.SFT, SetKind.PREFERENCE, SetKind.RL),
        abstain_share=1.0,
        sft_abstain=True,
    )
    first = built([text_pair, mm_pair, alt_mm, alt_text], profile)
    again = built([text_pair, mm_pair, alt_mm, alt_text], profile)

    for kind, rows in first.rows.items():
        assert [row.row for row in rows] == [row.row for row in again.rows[kind]]
        assert _read_arrow_rows(rows) == len(rows)
        for row in rows:
            content = {key: value for key, value in row.row.items() if key != "id"}
            assert row.row["id"] == digest_of({"set": kind.value, "row": content})
            assert row.meta.id == row.row["id"]
            if trainer != "openai":
                assert "images" in row.row

    assert _read_arrow_rows(first.alt) == len(first.alt)
    assert _read_arrow_rows(first.variants) == len(first.variants)
    rl_ids = {row.row["id"] for row in (*first.rows[SetKind.RL], *first.alt)}
    for variant in first.variants:
        assert variant.row["of"] in rl_ids
        content = {key: value for key, value in variant.row.items() if key != "id"}
        assert variant.row["id"] == digest_of({"set": SetKind.RL.value, "variant": content})
        assert variant.meta.id == variant.row["id"]

    # proxy.py and rl/verifier.py read the normalized rows cleanly
    trl = trainer == "trl"
    for row in first.rows[SetKind.SFT]:
        conv = _conversation(row.row, trl=trl)
        assert _said(conv[-1])
        expected = _said(conv[-1])[0]
        assert verifier.reward([conv[-1:]], [expected]) == [1.0]
    for row in first.rows[SetKind.RL]:
        question = _question(
            row.row,
            {"qa_ids": list(row.meta.qa_ids), "work_ids": list(row.meta.work_ids), "split": row.split},
            trl=trl,
        )
        assert question.question
        assert verifier.reward(
            [[{"role": "assistant", "content": [{"type": "text", "text": question.answer}]}]],
            [question.answer],
        ) == [1.0]


def test_preference_images_rejected_and_text_only_variants_of_normalized_rl_stay_consistent() -> None:
    profile = ExportProfile(trainer="trl", sets=(SetKind.PREFERENCE,), abstain_share=0.0)
    builder = _Builder(profile, factories.step("export"))
    one, two = facts(1, PASSAGE, work="w1"), facts(2, OTHER, work="w2")
    builder._preference(  # pyright: ignore[reportPrivateUsage]
        one,
        "prefer_answer",
        one.prompt(),
        one.pair.answer,
        ABSTENTIONS["en"],
        (one.context, one.document),
        images=("assets/a.png",),
        images_rejected=("assets/b.png",),
    )
    builder._preference(  # pyright: ignore[reportPrivateUsage]
        two,
        "prefer_answer",
        two.prompt(),
        two.pair.answer,
        ABSTENTIONS["en"],
        (two.context, two.document),
    )
    sets = builder.done(targets=Targets(), screening=Screening())
    pref_rows = sets.rows[SetKind.PREFERENCE]
    assert len(pref_rows) == 2
    assert _read_arrow_rows(pref_rows) == 2
    by_qa = {row.meta.qa_ids[0]: row.row for row in pref_rows}
    assert by_qa[one.pair.id]["images_rejected"] == ["assets/b.png"]
    assert by_qa[two.pair.id]["images"] == []
    assert by_qa[two.pair.id]["images_rejected"] == []

    # RL set normalized while variants have zero images: variant `of` still points to normalized RL id
    no_num = facts(1, OTHER, work="w1", short="Busan")
    no_num = replace(
        no_num,
        pair=no_num.pair.model_copy(update={"question": "Which port?", "answer": "Busan."}),
        document=replace(
            no_num.document, metadata=no_num.document.metadata.model_copy(update={"title": "Harbor History"})
        ),
    )
    mm_only = replace(
        facts(2, "Texte court sans chiffre.", work="w2", language="fr", short="rouge"),
        pair=facts(2, "Texte court sans chiffre.", work="w2", language="fr", short="rouge").pair.model_copy(
            update={"question": "Quelle couleur?", "answer": "Rouge."}
        ),
        images=("assets/fig.png",),
    )
    sets_v = built(
        [no_num, mm_only],
        ExportProfile(trainer="trl", sets=(SetKind.RL,), abstain_share=0.0),
    )
    assert sets_v.variants
    assert all("images" not in row.row for row in sets_v.variants)
    rl_ids = {row.row["id"] for row in sets_v.rows[SetKind.RL]}
    assert all(row.row["of"] in rl_ids for row in sets_v.variants)
