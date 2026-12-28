import re
from collections.abc import Mapping
from typing import Any

import httpx
from pydantic import BaseModel, Field, ValidationError

from chaos_to_model.core.errors import InvalidOutputError, ModelUnavailableError, UnitTimeoutError

_OK = 200
_SERVER_ERROR = 500
_TRANSIENT = frozenset({404, 408, 429})
_MAX_ERROR = 300
_PROBE_TIMEOUT_S = 5.0
_THINK = re.compile(r"\A\s*(?:<think>)?(.*?)</think>\s*", re.DOTALL)


class FunctionCall(BaseModel):
    name: str
    arguments: str = ""


class ToolCall(BaseModel):
    id: str = ""
    function: FunctionCall


class ReplyMessage(BaseModel):
    content: str | None = None
    reasoning_content: str | None = None
    reasoning: str | None = None
    tool_calls: list[ToolCall] | None = None


class Choice(BaseModel):
    message: ReplyMessage
    finish_reason: str | None = None


class Usage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class Completion(BaseModel):
    choices: list[Choice] = Field(min_length=1)
    usage: Usage | None = None


class _Served(BaseModel):
    id: str
    max_model_len: int | None = None


class _Listing(BaseModel):
    data: list[_Served] = Field(default_factory=list[_Served])


def post_completion(client: httpx.Client, body: Mapping[str, Any], *, model: str) -> Completion:
    try:
        response = client.post("chat/completions", json=body)
    except httpx.TimeoutException as error:
        raise UnitTimeoutError(f"{model} timed out: {error}") from None
    except httpx.TransportError as error:
        raise ModelUnavailableError(f"{model} at {client.base_url} is unreachable: {error}") from None
    if response.status_code != _OK:
        transient = response.status_code >= _SERVER_ERROR or response.status_code in _TRANSIENT
        failure = ModelUnavailableError if transient else InvalidOutputError
        raise failure(f"{model} answered {response.status_code}: {response.text[:_MAX_ERROR]}")
    try:
        return Completion.model_validate_json(response.content)
    except ValidationError as error:
        raise InvalidOutputError(f"{model} answered with an unreadable completion: {error}") from None


def split_think(content: str) -> tuple[str | None, str]:
    if "</think>" in content and (think := _THINK.match(content)):
        return think.group(1).strip(), content[think.end() :]
    return None, content


def probe_model(base_url: str, model: str) -> tuple[bool, str, int | None]:
    url = f"{base_url.rstrip('/')}/models"
    try:
        response = httpx.get(url, timeout=_PROBE_TIMEOUT_S, trust_env=False)
    except httpx.TransportError as error:
        return False, f"{base_url} is unreachable: {error}", None
    if response.status_code != _OK:
        return False, f"{url} answered {response.status_code}", None
    try:
        listing = _Listing.model_validate_json(response.content)
    except ValidationError:
        return False, f"{url} answered with an unreadable model list", None
    served = next((entry for entry in listing.data if entry.id == model), None)
    if served is None:
        if listing.data:
            listed = ", ".join(entry.id for entry in listing.data)
            return False, f"{base_url} does not list {model} (currently serving: {listed})", None
        return False, f"{base_url} does not list {model}", None
    return True, f"{base_url} serves {model}", served.max_model_len
