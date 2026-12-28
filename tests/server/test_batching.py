import os
from collections.abc import Callable, Sequence
from typing import Any, cast

import pytest

from chaos_to_model.config import ProxyConfig

pytestmark = pytest.mark.server

ASKED = "계월은 어려서 부모를 잃고 여공의 집에서 보국과 함께 자랐다. 계월은 누구와 함께 자랐는가?"
LONGEST = (
    "List three prime numbers greater than ten, separated by commas, and say in detail why each is prime."
)
NEIGHBOURS = (
    ("What is the capital of France?", "Write a haiku about a lighthouse in winter."),
    ("What is the capital of Italy?", "Write a haiku about a harbour in summer."),
)
TOKENS = 48


def test_a_request_is_answered_the_same_whoever_shares_its_batch() -> None:
    import mlx_lm  # noqa: PLC0415

    load = cast("Callable[[str], tuple[Any, Any]]", mlx_lm.load)
    model, tokenizer = load(os.environ.get("C2M_TEST_STUDENT_MODEL", ProxyConfig().model))
    generate = cast("Callable[..., Any]", mlx_lm.batch_generate)

    def prompt(question: str) -> list[int]:
        return cast(
            "list[int]",
            tokenizer.apply_chat_template(
                [{"role": "user", "content": question}], add_generation_prompt=True, enable_thinking=False
            ),
        )

    def run(questions: Sequence[str]) -> list[list[int]]:
        ids = generate(
            model, tokenizer, [prompt(q) for q in questions], max_tokens=TOKENS, return_token_ids=True
        ).token_ids
        assert ids is not None
        return cast("list[list[int]]", ids)

    first, other = (run((ASKED, LONGEST, *neighbours)) for neighbours in NEIGHBOURS)
    assert first[:2] == other[:2], "a neighbour changed another request's reply"
    assert run((ASKED, LONGEST, *NEIGHBOURS[0])) == first, "the same batch answered differently"
    moved = run((*NEIGHBOURS[0][::-1], LONGEST, ASKED))
    assert (moved[-1], moved[-2]) == (first[0], first[1]), "a request's slot changed its reply"
