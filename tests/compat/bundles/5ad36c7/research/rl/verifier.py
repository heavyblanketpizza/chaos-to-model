"""The reward of chaos-to-model RL rows, verifier ``c2m.exact/1``: standard library only, copied into exports.

A reply scores 1.0 when its key equals the answer's, else 0.0. A key is a text's letters, marks, and digits,
each decomposed (NFKD) and case-folded, in order: punctuation, quotation marks, spacing, and case never
matter, and a changed word or digit always does. TRL's GRPOTrainer passes each row's ``answer`` column to
``reward``; any other trainer, mlx-lm-lora's included, can register ``score`` as a custom reward.

It runs on every Python TRL supports, 3.9 and up: no syntax newer than that, and annotations stay strings.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from typing import Union

VERIFIER = "c2m.exact/1"

Completion = Union[str, Sequence[Mapping[str, object]]]  # noqa: UP007 — evaluated at import, on 3.9 too
"""A plain completion, or a conversational one: messages, the reply in the last assistant message."""


def key(text: str) -> str:
    """``text``'s letters, marks, and digits, decomposed one character at a time and case-folded."""
    return "".join(
        part
        for char in text
        for part in unicodedata.normalize("NFKD", char).casefold()
        if unicodedata.category(part)[0] in "LMN"
    )


def score(reply: str, answer: str) -> float:
    """1.0 when the reply is the answer, ignoring punctuation, spacing, and case; else 0.0."""
    wanted = key(answer)
    return 1.0 if wanted and key(reply) == wanted else 0.0


def reward(completions: Sequence[Completion], answer: Sequence[str], **kwargs: object) -> list[float]:
    """TRL's reward signature: one score per completion, against its row's ``answer``.

    Raises:
        ValueError: if the completions and answers are not one for one.
    """
    del kwargs  # TRL passes every other column too
    if len(completions) != len(answer):
        raise ValueError(f"{len(completions)} completions for {len(answer)} answers")
    pairs = zip(completions, answer)  # noqa: B905 — zip(strict=) is Python 3.10; the lengths are checked above
    return [score(_reply(completion), expected) for completion, expected in pairs]


def _reply(completion: Completion) -> str:
    if isinstance(completion, str):
        return completion
    replies = [message for message in completion if message.get("role", "assistant") == "assistant"]
    return str(replies[-1].get("content") or "") if replies else ""
