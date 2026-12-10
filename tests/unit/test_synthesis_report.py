import pytest

from chaos_to_model.config import GeneratorConfig
from chaos_to_model.synthesis.report import OPENING_REPEAT_WARNING, GeneratorCost, opening_repeat, self_bleu

OPENING = "In this passage the author explains carefully that "


def test_opening_repeat_is_the_share_of_outputs_whose_first_40_key_characters_another_passages_share() -> (
    None
):
    outputs = [
        ("p1", OPENING + "the press printed pamphlets."),
        ("p2", OPENING.upper() + "readers argued for days."),
        ("p3", "Readers argued about the pamphlet for days on end, in every district of the town."),
        ("p4", "Ledgers of the harbor list crates of tea and bolts of silk, entry by entry."),
    ]
    assert opening_repeat(outputs) == 0.5
    assert opening_repeat(outputs[2:]) == 0.0
    assert opening_repeat([]) is None


def test_outputs_of_one_passage_opening_alike_are_no_template() -> None:
    same_passage = [("p1", OPENING + "the press printed pamphlets."), ("p1", OPENING + "readers argued.")]
    assert opening_repeat(same_passage) == 0.0
    assert opening_repeat([*same_passage, ("p2", OPENING + "ledgers listed tea.")]) == 1.0
    assert OPENING_REPEAT_WARNING == 0.2, "the Qwen3-1.7B template-collapse regime was 0.76"


def test_self_bleu_is_one_for_copies_and_near_zero_for_unrelated_texts() -> None:
    same = ["the press in town twelve printed many pamphlets that week"] * 5
    assert self_bleu(same) == pytest.approx(1.0)
    unrelated = [
        "the press in town twelve printed many pamphlets that week",
        "readers argued about one pamphlet for several long days",
        "harbor ledgers counted crates of tea and bolts of silk",
        "fishermen mended their nets each spring before sailing out",
    ]
    apart = self_bleu(unrelated)
    assert apart is not None
    assert apart < 0.1
    assert self_bleu(["alone"]) is None, "one text has nothing to be compared with"


def test_self_bleu_reads_a_seeded_sample_of_200() -> None:
    texts = [
        f"text number {'x' * (index % 7)} of many about pamphlets {chr(97 + index % 26)}"
        for index in range(500)
    ]
    assert self_bleu(texts) == self_bleu(list(reversed(texts))), "the sample is the texts', not their order's"


def test_a_generators_cost_is_its_request_time_over_its_concurrency_at_its_rate() -> None:
    generator = GeneratorConfig(model="google/gemma", concurrency=4, usd_per_hour=2.0)
    cost = GeneratorCost.of(generator, requests=10, prompt_tokens=1000, completion_tokens=500, seconds=7200.0)
    assert cost.hours == 0.5
    assert cost.usd == 1.0
    unpriced = GeneratorCost.of(
        GeneratorConfig(model="google/gemma"), requests=1, prompt_tokens=1, completion_tokens=1, seconds=1.0
    )
    assert unpriced.usd is None
