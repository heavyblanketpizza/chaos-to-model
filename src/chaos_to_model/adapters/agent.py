import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import httpx

from chaos_to_model.adapters.chat_http import ToolCall, Usage, post_completion, split_think
from chaos_to_model.core.errors import UnitInterruptedError

type Message = dict[str, Any]
type Arguments = Mapping[str, Any]
type ChatClient = httpx.Client

_NO_TOOL_CALL = "Answer by calling one of the tools."
_CUT = "\n[cut: context nearly full — submit what you have]"
_RESERVE = 512


class ToolError(Exception): ...


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    description: str
    parameters: Mapping[str, Any]
    run: Callable[[Arguments], str]
    finishes: bool = False

    def schema(self) -> Message:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": dict(self.parameters),
            },
        }


@dataclass(frozen=True, slots=True)
class AgentRun:
    turns: int
    prompt_tokens: int
    completion_tokens: int


def chat_client(base_url: str, *, timeout_s: float) -> ChatClient:
    return httpx.Client(base_url=f"{base_url.rstrip('/')}/", timeout=timeout_s, trust_env=False)


def run_agent(  # noqa: PLR0913
    client: ChatClient,
    *,
    model: str,
    system: str,
    task: str,
    tools: Sequence[Tool],
    max_turns: int,
    max_tokens: int,
    context_tokens: int,
    extra: Mapping[str, Any] = {},
    stopping: Callable[[], bool] = lambda: False,
) -> AgentRun:
    by_name = {tool.name: tool for tool in tools}
    request: dict[str, Any] = {
        **extra,
        "model": model,
        "tools": [tool.schema() for tool in tools],
        "tool_choice": "required",
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    messages: list[Message] = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    prompt_tokens = completion_tokens = 0
    for turn in range(1, max_turns + 1):
        if stopping():
            raise UnitInterruptedError(f"{model} was interrupted after {turn - 1} replies")
        completion = post_completion(client, {**request, "messages": messages}, model=model)
        message = completion.choices[0].message
        usage = completion.usage or Usage()
        replied = (usage.prompt_tokens or 0) + (usage.completion_tokens or 0)
        prompt_tokens += usage.prompt_tokens or 0
        completion_tokens += usage.completion_tokens or 0
        calls = message.tool_calls or []
        messages.append(_carried(message.content, calls))
        if not calls:
            messages.append({"role": "user", "content": _NO_TOOL_CALL})
            continue
        room = context_tokens - replied - max_tokens - _RESERVE
        for call in calls:
            tool, result = _invoke(by_name, call)
            result = _fit(result, room)
            room -= len(result)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
            if tool is not None and tool.finishes:
                return AgentRun(turn, prompt_tokens, completion_tokens)
    return AgentRun(max_turns, prompt_tokens, completion_tokens)


def _carried(content: str | None, calls: Sequence[ToolCall]) -> Message:
    reply: Message = {"role": "assistant", "content": split_think(content or "")[1]}
    if calls:
        reply["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.function.name, "arguments": call.function.arguments},
            }
            for call in calls
        ]
    return reply


def _fit(result: str, room: int) -> str:
    room = max(room, 0)
    return result if len(result) <= room else result[:room] + _CUT


def _invoke(tools: Mapping[str, Tool], call: ToolCall) -> tuple[Tool | None, str]:
    name = call.function.name
    tool = tools.get(name)
    if tool is None:
        return None, f"error: there is no tool {name!r}; use one of {sorted(tools)}"
    try:
        arguments = json.loads(call.function.arguments or "{}")
        json.dumps(arguments, ensure_ascii=False).encode()
    except json.JSONDecodeError as error:
        return None, f"error: the arguments are not valid JSON ({error}); call {tool.name} again"
    except (ValueError, RecursionError):
        return None, f"error: the arguments are not valid JSON; call {tool.name} again"
    if not isinstance(arguments, dict):
        return None, f"error: the arguments must be a JSON object; call {tool.name} again"
    try:
        return tool, tool.run(cast("Arguments", arguments))
    except ToolError as error:
        return None, f"error: {error}"
