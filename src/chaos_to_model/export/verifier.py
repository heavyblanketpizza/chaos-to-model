"""The reward of chaos-to-model RL rows, verifier ``c2m.exact/1``: standard library only, copied into exports.

A reply scores 1.0 when its key equals the answer's, else 0.0. A key is a text's letters, marks, and digits,
each decomposed (NFKD) and case-folded, in order: punctuation, quotation marks, spacing, and case never
matter, and a changed word or digit always does. TRL's GRPOTrainer passes each row's ``answer`` column to
``reward``; any other trainer, mlx-lm-lora's included, can register ``score`` as a custom reward.

Multimodal RL tasks can also select ``numeric`` (ChartQA 5% relaxed tolerance), ``bbox_iou`` (bounding-box
IoU), or ``anls`` (normalized Levenshtein similarity) via ``score_by`` or a ``verifier_type`` column.

It runs on every Python TRL supports, 3.9 and up: no syntax newer than that, and annotations stay strings.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Union, cast

VERIFIER = "c2m.exact/1"

Completion = Union[str, Sequence[Mapping[str, object]]]  # noqa: UP007 — evaluated at import, on 3.9 too
"""A plain completion, or a conversational one: messages, the reply in the last assistant message."""

_NUMBER = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?%?")
_BOX = re.compile(
    r"[\[\(]\s*([-+]?(?:\d+(?:\.\d+)?|\.\d+))\s*,\s*([-+]?(?:\d+(?:\.\d+)?|\.\d+))\s*,\s*"
    r"([-+]?(?:\d+(?:\.\d+)?|\.\d+))\s*,\s*([-+]?(?:\d+(?:\.\d+)?|\.\d+))\s*[\]\)]"
)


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


def _parse_number(text: str) -> tuple[float, bool] | None:
    found = _NUMBER.findall(text.strip())
    if not found:
        return None
    token = found[-1]
    percent = token.endswith("%")
    raw = token[:-1] if percent else token
    try:
        value = float(raw.replace(",", ""))
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value, percent


_ZERO_TOL = 1e-9


def _close_numeric(pred: float, target: float, rel_tol: float) -> bool:
    if target == 0.0:
        return abs(pred) <= _ZERO_TOL
    return abs(pred - target) / abs(target) <= rel_tol


def score_numeric(reply: str, answer: str, rel_tol: float = 0.05) -> float:
    """1.0 when the reply's numeric value is within ``rel_tol`` of ``answer`` (ChartQA relaxed accuracy)."""
    got = _parse_number(reply)
    wanted = _parse_number(answer)
    if got is None or wanted is None:
        return score(reply, answer)
    g_val, g_pct = got
    w_val, w_pct = wanted
    if g_pct == w_pct:
        return 1.0 if _close_numeric(g_val, w_val, rel_tol) else 0.0
    scaled_g = g_val / 100.0 if g_pct else g_val
    scaled_w = w_val / 100.0 if w_pct else w_val
    if _close_numeric(g_val, w_val, rel_tol) or _close_numeric(scaled_g, scaled_w, rel_tol):
        return 1.0
    return 0.0


_BBOX_FLOAT_HINT = 10.0


def _parse_box(text: str, *, scale: float = 1000.0) -> tuple[float, float, float, float] | None:
    match = _BOX.search(text)
    if match is None:
        return None
    coords = tuple(float(group) for group in match.groups())
    if not all(math.isfinite(value) for value in coords):
        return None
    if max(coords) > _BBOX_FLOAT_HINT:
        coords = tuple(value / scale for value in coords)
    if any(value < 0.0 or value > 1.0 for value in coords):
        return None
    x1, y1, x2, y2 = coords
    if x1 >= x2 or y1 >= y2:
        return None
    return x1, y1, x2, y2


def score_bbox_iou(reply: str, answer: str, threshold: float = 0.5, scale: float = 1000.0) -> float:
    """1.0 when predicted ``[x1, y1, x2, y2]`` achieves IoU >= ``threshold`` against ``answer``."""
    got = _parse_box(reply, scale=scale)
    wanted = _parse_box(answer, scale=scale)
    if got is None or wanted is None:
        return 0.0
    ix1, iy1 = max(got[0], wanted[0]), max(got[1], wanted[1])
    ix2, iy2 = min(got[2], wanted[2]), min(got[3], wanted[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = (got[2] - got[0]) * (got[3] - got[1])
    area_b = (wanted[2] - wanted[0]) * (wanted[3] - wanted[1])
    union = area_a + area_b - inter
    return 1.0 if union > 0.0 and (inter / union) >= threshold else 0.0


def _edit_distance(first: str, second: str) -> int:
    if len(first) < len(second):
        first, second = second, first
    prev = list(range(len(second) + 1))
    for i, left in enumerate(first, 1):
        curr = [i]
        for j, right in enumerate(second, 1):
            cost = 0 if left == right else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def score_anls(reply: str, answer: str, threshold: float = 0.5) -> float:
    """Normalized Levenshtein similarity (ANLS) on keyed strings; 0.0 below ``threshold``."""
    got, wanted = key(reply), key(answer)
    if not wanted:
        return 0.0
    if not got:
        return 0.0
    dist = _edit_distance(got, wanted)
    sim = 1.0 - dist / max(len(got), len(wanted))
    return sim if sim >= threshold else 0.0


def score_by(reply: str, answer: str, verifier_type: str = "exact") -> float:
    """Score a reply using a named verifier: ``exact``, ``numeric``, ``bbox_iou``, or ``anls``."""
    if verifier_type == "numeric":
        return score_numeric(reply, answer)
    if verifier_type == "bbox_iou":
        return score_bbox_iou(reply, answer)
    if verifier_type == "anls":
        return score_anls(reply, answer)
    return score(reply, answer)


def reward(completions: Sequence[Completion], answer: Sequence[str], **kwargs: object) -> list[float]:
    """TRL's reward signature: one score per completion, against its row's ``answer``.

    Raises:
        ValueError: if the completions and answers are not one for one.
    """
    if len(completions) != len(answer):
        raise ValueError(f"{len(completions)} completions for {len(answer)} answers")
    vtypes = kwargs.get("verifier_type")
    if isinstance(vtypes, str):
        kinds: Sequence[str] = [vtypes] * len(completions)
    elif isinstance(vtypes, Sequence) and len(cast("Sequence[object]", vtypes)) == len(completions):
        kinds = [str(item) for item in cast("Sequence[object]", vtypes)]
    else:
        kinds = ["exact"] * len(completions)
    pairs = zip(completions, answer, kinds)  # noqa: B905 — zip(strict=) is Python 3.10; lengths checked above
    return [score_by(_reply(completion), expected, kind) for completion, expected, kind in pairs]


def _reply(completion: Completion) -> str:
    if isinstance(completion, str):
        return completion
    replies = [message for message in completion if message.get("role", "assistant") == "assistant"]
    if not replies:
        return ""
    content = replies[-1].get("content")
    if isinstance(content, list):
        parts = cast("Sequence[object]", content)
        texts: list[str] = []
        for part in parts:
            if not isinstance(part, Mapping):
                continue
            mapping = cast("Mapping[str, object]", part)
            if mapping.get("type", "text") != "text":
                continue
            text = mapping.get("text")
            if isinstance(text, str):
                texts.append(text)
        return "".join(texts)
    return "" if content is None else str(content)
