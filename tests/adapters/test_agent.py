import json
from collections.abc import Callable, Mapping
from typing import Any

import httpx
import pytest

from chaos_to_model.adapters.agent import AgentRun, Tool, ToolError, run_agent
from chaos_to_model.core.errors import UnitInterruptedError
from tests.stub_chat import ChatStub, Responder, stub_chat

CUT_NOTE = "\n[cut: context nearly full — submit what you have]"
OBJECT: dict[str, Any] = {"type": "object", "properties": {}}


def call(name: str, arguments: object, call_id: str = "call-1") -> dict[str, Any]:
    text = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": text}}


def calling(*calls: dict[str, Any], **reply: Any) -> dict[str, Any]:
    return {"content": None, "tool_calls": list(calls), **reply}


def scripted(*replies: Mapping[str, Any]) -> Responder:
    queue = iter(replies)
    return lambda _request: next(queue)


def reader(result: str = "page text") -> Tool:
    return Tool("read_page", "Read a page.", OBJECT, run=lambda _: result)


def submitter() -> Tool:
    def submit(arguments: Mapping[str, Any]) -> str:
        if not arguments.get("title"):
            raise ToolError("title is required")
        return "Recorded."

    return Tool("submit", "Submit the record.", OBJECT, run=submit, finishes=True)


def run(
    stub: ChatStub,
    *tools: Tool,
    max_turns: int = 6,
    max_tokens: int = 1536,
    context_tokens: int = 32768,
    stopping: Callable[[], bool] = lambda: False,
) -> AgentRun:
    with httpx.Client(base_url=f"{stub.base_url}/", timeout=10.0) as client:
        return run_agent(
            client,
            model="stub/model",
            system="You catalogue.",
            task="Find the title.",
            tools=tools,
            max_turns=max_turns,
            max_tokens=max_tokens,
            context_tokens=context_tokens,
            extra={},
            stopping=stopping,
        )


def test_loop_runs_tools_then_finishes() -> None:
    replies = [
        calling(call("read_page", {"page": 1})),
        calling(call("submit", {"title": "홍계월전"}, "call-2")),
    ]
    with stub_chat(scripted(*replies)) as stub:
        result = run(stub, reader("홍계월전 지은이 김가람"), submitter())
    assert result.turns == 2
    first, second = stub.requests
    assert first["messages"] == [
        {"role": "system", "content": "You catalogue."},
        {"role": "user", "content": "Find the title."},
    ]
    assert second["messages"][2:] == [
        {"role": "assistant", "content": "", "tool_calls": [call("read_page", {"page": 1})]},
        {"role": "tool", "tool_call_id": "call-1", "content": "홍계월전 지은이 김가람"},
    ]
    assert first["tool_choice"] == "required"
    assert first["temperature"] == 0
    assert first["max_tokens"] == 1536
    assert [tool["function"]["name"] for tool in first["tools"]] == ["read_page", "submit"]


def test_tool_error_goes_back_and_the_model_fixes_it() -> None:
    replies = [calling(call("submit", {})), calling(call("submit", {"title": "홍계월전"}, "call-2"))]
    with stub_chat(scripted(*replies)) as stub:
        result = run(stub, submitter())
    assert result.turns == 2
    assert stub.requests[1]["messages"][-1]["content"] == "error: title is required"


def test_a_lone_surrogate_in_the_arguments_goes_back_as_invalid_json() -> None:
    replies = [
        calling(call("submit", '{"title": "\\ud800"}')),
        calling(call("submit", {"title": "홍계월전"})),
    ]
    with stub_chat(scripted(*replies)) as stub:
        assert run(stub, submitter()).turns == 2
    assert (
        stub.requests[1]["messages"][-1]["content"]
        == "error: the arguments are not valid JSON; call submit again"
    )


def test_out_of_turns_returns_unfinished() -> None:
    with stub_chat(lambda _: calling(call("read_page", {}))) as stub:
        result = run(stub, reader(), submitter(), max_turns=3)
    assert result.turns == 3
    assert len(stub.requests) == 3


@pytest.mark.parametrize(
    ("prompt_tokens", "completion_tokens", "kept"),
    [(31_000, 500, 0), (28_000, 500, 2_220), (1_000, 100, 5_000)],
    ids=["over budget", "partly fits", "fits"],
)
def test_tool_result_cut_to_budget(prompt_tokens: int, completion_tokens: int, kept: int) -> None:
    usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}
    replies = [calling(call("read_page", {}), usage=usage), calling(call("submit", {"title": "홍계월전"}))]
    with stub_chat(scripted(*replies)) as stub:
        run(stub, reader("x" * 5_000), submitter(), context_tokens=32_768, max_tokens=1_536)
    assert stub.requests[1]["messages"][-1]["content"] == "x" * kept + ("" if kept == 5_000 else CUT_NOTE)


def test_stopping_between_turns_raises_interrupted() -> None:
    with stub_chat(lambda _: calling(call("read_page", {}))) as stub, pytest.raises(UnitInterruptedError):
        run(stub, reader(), stopping=lambda: len(stub.requests) >= 2)
    assert len(stub.requests) == 2, "the loop checks before each turn, so a reply in flight completes"
