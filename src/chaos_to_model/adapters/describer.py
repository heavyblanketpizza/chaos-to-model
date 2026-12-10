import base64
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from chaos_to_model.adapters import chat_http
from chaos_to_model.adapters.agent import chat_client
from chaos_to_model.adapters.generator import ChatReply, reply_of
from chaos_to_model.config import DescriberConfig


@dataclass(frozen=True, slots=True)
class FigureRequest:
    system: str
    text: str
    png: bytes
    schema: Mapping[str, Any]
    max_tokens: int


def describe(config: DescriberConfig, request: FigureRequest) -> ChatReply:
    image = "data:image/png;base64," + base64.b64encode(request.png).decode("ascii")
    body: dict[str, Any] = {
        **config.extra,
        "model": config.model,
        "messages": [
            {"role": "system", "content": request.system},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image}},
                    {"type": "text", "text": request.text},
                ],
            },
        ],
        "temperature": 0.0,
        "max_tokens": request.max_tokens,
    }
    if config.structured_output:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "figure", "schema": dict(request.schema), "strict": True},
        }
    with chat_client(config.base_url, timeout_s=config.timeout_s) as client:
        return reply_of(chat_http.post_completion(client, body, model=config.model))
