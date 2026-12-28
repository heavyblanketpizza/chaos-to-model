import base64
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self

from chaos_to_model.adapters import chat_http
from chaos_to_model.adapters.agent import chat_client
from chaos_to_model.adapters.figure_images import fit_image_bytes
from chaos_to_model.config import CompletionConfig


@dataclass(frozen=True, slots=True)
class ImageAttachment:
    sha256: str
    data: bytes
    mime_type: str = "image/png"


@dataclass(frozen=True, slots=True)
class ChatRequest:
    messages: tuple[tuple[str, str], ...]
    schema: Mapping[str, Any] | None
    temperature: float
    max_tokens: int
    seed: int
    images: tuple[ImageAttachment, ...] = ()


@dataclass(frozen=True, slots=True)
class ChatReply:
    content: str
    reasoning: str | None
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None


class Generator:
    def __init__(self, config: CompletionConfig) -> None:
        self.config = config
        self._client = chat_client(config.base_url, timeout_s=config.timeout_s)

    def complete(self, request: ChatRequest) -> ChatReply:
        return reply_of(
            chat_http.post_completion(self._client, self.request_body(request), model=self.config.model)
        )

    @property
    def closed(self) -> bool:
        return self._client.is_closed

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def request_body(self, request: ChatRequest) -> dict[str, Any]:
        messages: list[dict[str, Any]] = [
            {"role": role, "content": content} for role, content in request.messages
        ]
        if request.images and messages:
            parts: list[dict[str, Any]] = []
            for image in request.images[: self.config.max_images]:
                fitted_data, fitted_mime = fit_image_bytes(
                    image.data, max_pixels=self.config.max_image_pixels, mime_type=image.mime_type
                )
                encoded = base64.b64encode(fitted_data).decode("ascii")
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{fitted_mime};base64,{encoded}"},
                    }
                )
            target = next(
                (idx for idx in range(len(messages) - 1, -1, -1) if messages[idx]["role"] == "user"),
                len(messages) - 1,
            )
            parts.append({"type": "text", "text": str(messages[target]["content"])})
            messages[target] = {"role": messages[target]["role"], "content": parts}
        body: dict[str, Any] = {
            **self.config.extra,
            "model": self.config.model,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.schema is not None and self.config.structured_output:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": dict(request.schema), "strict": True},
            }
        return body


def reply_of(completion: chat_http.Completion) -> ChatReply:
    choice = completion.choices[0]
    content = choice.message.content or ""
    reasoning = choice.message.reasoning_content or choice.message.reasoning
    if reasoning is None:
        reasoning, content = chat_http.split_think(content)
    usage = completion.usage or chat_http.Usage()
    return ChatReply(content, reasoning, choice.finish_reason, usage.prompt_tokens, usage.completion_tokens)


def probe_model(base_url: str, model: str) -> tuple[bool, str]:
    ready, detail, _ = chat_http.probe_model(base_url, model)
    return ready, detail
