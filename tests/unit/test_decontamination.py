from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from chaos_to_model.core.digest import sha256_file
from chaos_to_model.core.synthesis import SetKind
from chaos_to_model.export.decontamination import (
    FLAG,
    LONG,
    BenchmarkFile,
    Screening,
    Targets,
    benchmark_file,
    runs,
    screen,
    semantic_screen,
    words,
)
from chaos_to_model.export.sets import PairFacts, build_sets
from tests import factories
from tests.stub_embeddings import bag_of_words
from tests.unit.test_sets import NEVER, OTHER, PASSAGE, built, facts

HELD_OUT = (
    "In 1894 the harbor master of Mokpo recorded that eleven ships from Nagasaki unloaded salt and cotton "
    "before the first frost of the year arrived."
)


def test_words_ignore_punctuation_spacing_case_and_width() -> None:
    assert words("The  Press, in TOWN-12; printed!") == ("the", "press", "in", "town", "12", "printed")
    full_width = "\uff21\uff22\uff23\u3000\uff11\uff12"
    assert words(full_width) == ("abc", "12"), "full-width forms fold"
    assert words("계월은 남자 옷을 입고") == ("계월은", "남자", "옷을", "입고")
    assert runs("one two three", 2) == {("one", "two"), ("two", "three")}
    assert runs("one two", 3) == set()


def test_a_training_row_sharing_an_eight_word_run_with_a_held_out_passage_leaves_the_train_split() -> None:
    copied = " ".join(HELD_OUT.split()[3:12])
    leaking = facts(1, f"{copied}. {PASSAGE}", work="w1")
    clean = facts(2, OTHER, work="w2")
    held_out = facts(3, HELD_OUT, work="w3", split="test")
    sets = built([leaking, clean, held_out], NEVER)
    report = sets.decontamination
    assert report is not None
    kept = {row.meta.qa_ids[0] for rows in sets.rows.values() for row in rows}
    assert leaking.pair.id not in kept, "every row of the leaking pair's passage is gone"
    assert {clean.pair.id, held_out.pair.id} <= kept, "the held-out pair's own rows are never screened"
    assert {hit.targets for hit in report.hits} == {(held_out.pair.id,)}
    assert not any(hit.long for hit in report.hits), f"{FLAG} words shared, not {LONG}"
    assert report.targets == 1
    assert report.sets[SetKind.SFT.value].removed == 2
    assert report.sets[SetKind.RL.value].removed == 1


def test_seven_shared_words_are_a_phrase_and_thirteen_are_a_copy() -> None:
    seven = facts(1, " ".join(HELD_OUT.split()[:7]) + ". " + PASSAGE, work="w1")
    thirteen = facts(2, " ".join(HELD_OUT.split()[:13]) + ". " + OTHER, work="w2")
    sets = built([seven, thirteen, facts(3, HELD_OUT, work="w3", split="validation")], NEVER)
    report = sets.decontamination
    assert report is not None
    assert {hit.qa_ids[0] for hit in report.hits} == {thirteen.pair.id}
    assert all(hit.long for hit in report.hits)


def test_a_question_shared_with_a_held_out_pair_is_a_leak() -> None:
    shared_question = "How many pamphlets did the press in town 12 print this week?"
    train = asked(1, PASSAGE, shared_question, "36 pamphlets.")
    held_out = asked(2, HELD_OUT, shared_question, "Eleven ships.", work="w2", split="test")
    sets = built([train, held_out], NEVER)
    report = sets.decontamination
    assert report is not None
    assert {hit.qa_ids[0] for hit in report.hits} == {train.pair.id}
    assert {hit.targets for hit in report.hits} == {(held_out.pair.id,)}
    assert report.sets[SetKind.SFT.value].removed == 2


def test_the_screen_reports_every_set_and_removes_nothing_without_held_out_works() -> None:
    targets = Targets()
    removed, report = screen({"sft": [("r1", "train", "answer", ("p1",), (PASSAGE,))]}, targets)
    assert removed == set()
    assert (report.targets, report.sets["sft"].screened, report.sets["sft"].removed) == (0, 1, 0)


def _unit(texts: Sequence[str]) -> NDArray[np.float32]:
    matrix = np.asarray([bag_of_words(text) for text in texts], dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def by_meaning(threshold: float = 0.999, items: tuple[tuple[str, str], ...] = ()) -> Screening:
    return Screening(items=items, embed=_unit, model="stub/embedding@unpinned", threshold=threshold)


def asked(number: int, text: str, question: str, answer: str, **changes: str) -> PairFacts:
    found = facts(number, text, **changes)
    return replace(found, pair=found.pair.model_copy(update={"question": question, "answer": answer}))


def test_a_reworded_copy_of_a_held_out_pair_leaves_the_sft_train_split() -> None:
    held_out = facts(3, HELD_OUT, work="w3", split="test")
    question, answer = held_out.pair.question, held_out.pair.answer
    reworded = asked(1, OTHER, " ".join(reversed(question.split())), " ".join(reversed(answer.split())))
    clean = asked(2, PASSAGE, "Where did the merchants settle?", "In Busan, near the harbor.", work="w2")
    sets = build_sets([reworded, clean, held_out], NEVER, factories.step("export"), by_meaning())
    report = sets.decontamination
    assert report is not None
    assert report.hits == (), "no run of eight words survives the rewording"
    assert report.embedding is not None
    hits = report.embedding.hits
    assert {(hit.qa_ids, hit.targets, hit.similarity) for hit in hits} == {
        ((reworded.pair.id,), (held_out.pair.id,), 1.0)
    }, "its answer row and its short-answer twin"
    assert (report.embedding.screened, report.embedding.removed, report.embedding.targets) == (4, 2, 1)
    sft = {row.meta.qa_ids[0] for row in sets.rows[SetKind.SFT]}
    assert reworded.pair.id not in sft
    assert clean.pair.id in sft
    rl = {row.meta.qa_ids[0] for row in sets.rows[SetKind.RL]}
    assert reworded.pair.id in rl, "the semantic pass is the sft set's only"


def test_a_benchmark_item_is_a_target_as_a_held_out_passage_is() -> None:
    copied = facts(1, PASSAGE)
    clean = facts(2, OTHER, work="w2")
    item = ("quiz.jsonl:4", f"Q: {PASSAGE}")
    bench = BenchmarkFile(name="quiz.jsonl", sha256="b" * 64, items=1)
    screening = Screening(benchmarks=(bench,), items=(item,))
    sets = build_sets([copied, clean], NEVER, factories.step("export"), screening)
    report = sets.decontamination
    assert report is not None
    assert {hit.targets for hit in report.hits} == {("quiz.jsonl:4",)}
    assert (report.targets, report.benchmarks, report.embedding) == (0, (bench,), None)
    kept = {row.meta.qa_ids[0] for rows in sets.rows.values() for row in rows}
    assert kept == {clean.pair.id}


def test_a_benchmark_item_is_matched_by_meaning_too() -> None:
    pair = asked(1, OTHER, "Where did the merchants settle?", "In Busan, near the harbor.")
    item = ("quiz.txt:2", "harbor. the near Busan, In settle? merchants the did Where")
    sets = build_sets([pair], NEVER, factories.step("export"), by_meaning(items=(item,)))
    report = sets.decontamination
    assert report is not None
    assert report.embedding is not None
    assert {hit.targets for hit in report.embedding.hits} == {("quiz.txt:2",)}, "its answer and short twin"


def test_the_semantic_screen_needs_a_model_and_finds_nothing_without_targets() -> None:
    with pytest.raises(ValueError, match="embedding model"):
        semantic_screen([("r", ("p",), "text")], {"t": "text"}, Screening())
    removed, report = semantic_screen([("r", ("p",), "text")], {}, by_meaning())
    assert (removed, report.screened, report.removed, report.targets) == (set(), 1, 0, 0)


def test_benchmark_files_are_json_lines_strings_or_lines_of_text(tmp_path: Path) -> None:
    lines = tmp_path / "quiz.jsonl"
    lines.write_text(
        '{"question": "Who printed it?", "choices": ["the press", "the mill"], "answer": 0}\n'
        '\n{"q": "Why?"}\n'
    )
    found, items = benchmark_file(lines)
    assert (found.name, found.items, found.sha256) == ("quiz.jsonl", 2, sha256_file(lines))
    assert items == (("quiz.jsonl:1", "Who printed it?\nthe press\nthe mill"), ("quiz.jsonl:3", "Why?"))
    text = tmp_path / "items.txt"
    text.write_text("first item\n\nsecond item\n")
    assert benchmark_file(text)[1] == (("items.txt:1", "first item"), ("items.txt:3", "second item"))
    broken = tmp_path / "broken.jsonl"
    broken.write_text("{not json\n")
    with pytest.raises(ValueError, match=r"broken\.jsonl, line 1"):
        benchmark_file(broken)


def test_unspaced_cjk_clauses_cannot_bypass_eight_word_decontamination() -> None:
    clause = "多模态语言模型数据合成与图表视觉定位训练语料库构建方法研究"
    targets = Targets()
    targets.add("held-cjk", (clause,), meaning=clause)
    shared, is_long = targets.hit((f"前缀文本{clause[:16]}后缀",))
    assert shared == ("held-cjk",)
    assert not is_long
    shared_long, is_long_hit = targets.hit((f"前缀{clause[:26]}后缀",))
    assert shared_long == ("held-cjk",)
    assert is_long_hit
    assert targets.hit(("完全不同的中文句子测试数据",)) == ((), False)
