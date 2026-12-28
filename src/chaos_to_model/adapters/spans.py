import importlib
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from types import MappingProxyType
from typing import Any, Protocol, cast

from chaos_to_model.adapters.generator import ChatRequest
from chaos_to_model.core.errors import ConfigError

PROMPT_LANGUAGES: Mapping[str, str] = MappingProxyType(
    {**{code: code for code in ("en", "de", "fr", "es", "it", "pl", "hu")}, "zh-Hans": "cn", "zh-Hant": "cn"}
)

_EXTRA = (
    "the span checker needs the spans extra: run `uv sync --extra spans --frozen`, "
    "or set [spans] enabled = false"
)


@dataclass(frozen=True, slots=True)
class Span:
    text: str
    start: int
    end: int
    category: str | None
    subcategory: str | None


def lettucedetect_version() -> str:
    try:
        return metadata.version("lettucedetect")
    except metadata.PackageNotFoundError:
        raise ConfigError(_EXTRA) from None


def span_request(
    passages: Sequence[str], question: str, answer: str, language: str, max_tokens: int
) -> ChatRequest:
    generative, prompts, schema = _lettucedetect()
    context = prompts.PromptUtils.format_context(list(passages), question, PROMPT_LANGUAGES[language])
    return ChatRequest(
        messages=(
            ("system", generative.SYSTEM_BASE),
            ("user", generative.build_user_message(context, answer)),
        ),
        schema=MappingProxyType(schema.build_generative_schema(explain=False)),
        temperature=0.0,
        max_tokens=max_tokens,
        seed=0,
    )


def unsupported(answer: str, content: str) -> tuple[Span, ...]:
    generative, _, _ = _lettucedetect()
    if "{" not in content:
        raise ValueError("the reply holds no JSON object")
    found: list[dict[str, Any]] = generative.spans_to_offsets(answer, generative.parse_spans(content))
    return tuple(
        Span(
            text=str(span["text"]),
            start=int(span["start"]),
            end=int(span["end"]),
            category=_label(span.get("category")),
            subcategory=_label(span.get("subcategory")),
        )
        for span in found
    )


def hhem_request(premise: str, hypothesis: str) -> ChatRequest:
    return ChatRequest(
        messages=(("premise", premise), ("hypothesis", hypothesis)),
        schema=None,
        temperature=0.0,
        max_tokens=1,
        seed=0,
    )


class _HhemModel(Protocol):
    def predict(self, pairs: Sequence[tuple[str, str]]) -> Sequence[float]: ...


class Hhem:
    def __init__(self, model: str, revision: str) -> None:
        self.model = model
        self.revision = revision
        self._lock = threading.Lock()
        self._loaded: _HhemModel | None = None

    def score(self, premise: str, hypothesis: str) -> float:
        with self._lock:
            if self._loaded is None:
                self._loaded = load_hhem(self.model, self.revision)
            return float(self._loaded.predict([(premise, hypothesis)])[0])


def load_hhem(model: str, revision: str) -> _HhemModel:
    try:
        transformers: Any = importlib.import_module("transformers")
    except ImportError:
        raise ConfigError(_EXTRA) from None
    return cast(
        "_HhemModel",
        transformers.AutoModelForSequenceClassification.from_pretrained(
            model, revision=revision, trust_remote_code=True
        ).eval(),
    )


def _label(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _lettucedetect() -> tuple[Any, Any, Any]:
    try:
        from lettucedetect.detectors import llm_client, prompt_utils  # noqa: PLC0415
        from lettucedetect.prompts import generative  # noqa: PLC0415
    except ImportError:
        raise ConfigError(_EXTRA) from None
    return generative, prompt_utils, llm_client
