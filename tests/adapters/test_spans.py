import importlib
import json
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from chaos_to_model.adapters import spans
from chaos_to_model.core.errors import ConfigError

ANSWER = "The press printed 36 pamphlets in a week, and sold them all."
QUOTES = ("The press in town 12 printed 36 pamphlets that week.", "Readers argued for days.")


def test_the_checker_is_asked_with_the_prompt_it_was_trained_on() -> None:
    from lettucedetect.detectors.llm_client import (  # noqa: PLC0415
        build_generative_schema,  # pyright: ignore[reportUnknownVariableType]
    )
    from lettucedetect.prompts import generative  # noqa: PLC0415

    request = spans.span_request(QUOTES, "How many pamphlets?", ANSWER, "en", max_tokens=512)
    (system_role, system), (user_role, user) = request.messages
    assert (system_role, user_role) == ("system", "user")
    assert system == generative.SYSTEM_BASE
    assert "Briefly answer the following question:\nHow many pamphlets?" in user
    assert f"passage 1: {QUOTES[0]}\npassage 2: {QUOTES[1]}" in user
    assert user.endswith(f"Answer to verify:\n{ANSWER}")
    assert dict(request.schema or {}) == build_generative_schema(explain=False)  # pyright: ignore[reportUnknownArgumentType]
    assert (request.temperature, request.max_tokens, request.seed) == (0.0, 512, 0)
    chinese = spans.span_request(QUOTES, "几本?", ANSWER, "zh-Hans", max_tokens=512)
    assert "段落 1:" in chinese.messages[1][1], "Chinese pairs get lettucedetect's Chinese template"


def test_a_reply_names_the_spans_the_answer_holds_and_drops_the_rest() -> None:
    reply = json.dumps(
        {
            "hallucinated_spans": [
                {"text": "and sold them all", "category": "unsupported_addition", "subcategory": "claim"},
                {"text": "a span the answer never says", "category": "contradiction", "subcategory": "value"},
            ]
        }
    )
    [span] = spans.unsupported(ANSWER, f"```json\n{reply}\n```")
    assert ANSWER[span.start : span.end] == span.text == "and sold them all"
    assert (span.category, span.subcategory) == ("unsupported_addition", "claim")
    assert spans.unsupported(ANSWER, '{"hallucinated_spans": []}') == ()
    with pytest.raises(ValueError, match="no JSON object"):
        spans.unsupported(ANSWER, "Nothing is unsupported.")


def test_hhem_loads_once_at_its_snapshot_and_scores_a_pair_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []

    class Model:
        def eval(self) -> "Model":
            return self

        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            calls.append(pairs)
            return [0.25]

    class Auto:
        @staticmethod
        def from_pretrained(model: str, **options: object) -> Model:
            calls.append((model, options))
            return Model()

    real = importlib.import_module

    def import_module(name: str, package: str | None = None) -> object:
        if name == "transformers":
            return SimpleNamespace(AutoModelForSequenceClassification=Auto)
        return real(name, package)

    monkeypatch.setattr(importlib, "import_module", import_module)
    hhem = spans.Hhem("vectara/hallucination_evaluation_model", "abc123")
    assert hhem.score("premise", "hypothesis") == 0.25
    assert hhem.score("premise", "another") == 0.25
    assert calls == [
        ("vectara/hallucination_evaluation_model", {"revision": "abc123", "trust_remote_code": True}),
        [("premise", "hypothesis")],
        [("premise", "another")],
    ]
    request = spans.hhem_request("premise", "hypothesis")
    assert request.messages == (("premise", "premise"), ("hypothesis", "hypothesis"))


def test_without_the_spans_extra_each_use_says_how_to_install_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "lettucedetect.detectors", None)
    with pytest.raises(ConfigError, match="uv sync --extra spans --frozen"):
        spans.span_request(QUOTES, "How many?", ANSWER, "en", max_tokens=512)
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ConfigError, match="uv sync --extra spans --frozen"):
        spans.load_hhem("vectara/hallucination_evaluation_model", "abc123")
    assert spans.lettucedetect_version() == "0.2.3"
