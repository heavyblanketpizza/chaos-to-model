import socket
import time
from typing import Any

import pytest

from chaos_to_model.adapters.generator import ChatReply, ChatRequest, Generator, probe_model
from chaos_to_model.config import GeneratorConfig
from chaos_to_model.core.errors import InvalidOutputError, ModelUnavailableError, UnitTimeoutError
from tests.stub_chat import ChatStub, Responder, stub_chat

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
REQUEST = ChatRequest(
    messages=(("system", "Answer briefly."), ("user", "Passage: …")),
    schema=SCHEMA,
    temperature=0.7,
    max_tokens=64,
    seed=7,
)


def generator(stub: ChatStub, **changes: Any) -> Generator:
    return Generator(GeneratorConfig(base_url=stub.base_url, model="stub/model", **changes))


def complete(
    respond: Responder, request: ChatRequest = REQUEST, **changes: Any
) -> tuple[ChatReply, ChatStub]:
    with stub_chat(respond) as stub:
        return generator(stub, **changes).complete(request), stub


def test_a_request_carries_messages_schema_settings_and_extras_but_never_its_seed() -> None:
    extra = {"chat_template_kwargs": {"enable_thinking": False}, "top_p": 0.9, "model": "ignored"}
    _, stub = complete(lambda _: {"content": '{"answer": "1876"}'}, extra=extra)
    [body] = stub.requests
    assert body["model"] == "stub/model", "an extra never overrides the request's own fields"
    assert body["messages"] == [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "Passage: …"},
    ]
    assert (body["temperature"], body["max_tokens"]) == (0.7, 64)
    assert "seed" not in body, "mlx-lm serves a seeded request alone, never in a batch"
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "reply", "schema": SCHEMA, "strict": True},
    }
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["top_p"] == 0.9


@pytest.mark.parametrize(
    ("structured", "schema"), [(False, SCHEMA), (True, None)], ids=["structured output off", "no schema"]
)
def test_no_response_format_is_sent_without_structured_output_or_a_schema(
    structured: bool, schema: dict[str, Any] | None
) -> None:
    request = ChatRequest(REQUEST.messages, schema, REQUEST.temperature, REQUEST.max_tokens, REQUEST.seed)
    _, stub = complete(lambda _: {"content": "text"}, request, structured_output=structured)
    assert "response_format" not in stub.requests[0]


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
def test_reasoning_is_read_under_either_name(field: str) -> None:
    reply, _ = complete(lambda _: {"content": "1876", field: "The passage gives the year."})
    assert (reply.content, reply.reasoning) == ("1876", "The passage gives the year.")


def test_a_leading_think_block_moves_to_reasoning() -> None:
    reply, _ = complete(lambda _: {"content": '<think>\nFind the year.\n</think>\n\n{"answer": "1876"}'})
    assert (reply.content, reply.reasoning) == ('{"answer": "1876"}', "Find the year.")


def test_a_think_block_stays_when_the_server_separated_reasoning() -> None:
    reply, _ = complete(lambda _: {"content": "<think>quoted</think> text", "reasoning_content": "real"})
    assert (reply.content, reply.reasoning) == ("<think>quoted</think> text", "real")


def test_finish_reason_and_usage_are_returned() -> None:
    usage = {"prompt_tokens": 120, "completion_tokens": 64, "total_tokens": 184}
    reply, _ = complete(lambda _: {"content": "cut", "finish_reason": "length", "usage": usage})
    assert (reply.finish_reason, reply.prompt_tokens, reply.completion_tokens) == ("length", 120, 64)


def test_a_missing_content_is_empty() -> None:
    reply, _ = complete(lambda _: {"finish_reason": "stop"})
    assert reply.content == ""


def test_an_unreachable_server_is_model_unavailable() -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = GeneratorConfig(base_url=f"http://127.0.0.1:{port}/v1", model="stub/model")
    with pytest.raises(ModelUnavailableError, match="unreachable"):
        Generator(config).complete(REQUEST)


@pytest.mark.parametrize("status", [500, 503, 404, 408, 429])
def test_server_errors_missing_endpoints_and_rate_limits_are_transient(status: int) -> None:
    with pytest.raises(ModelUnavailableError, match=str(status)):
        complete(lambda _: {"status": status, "body": "busy"})


@pytest.mark.parametrize("status", [400, 413, 422])
def test_other_client_errors_are_permanent(status: int) -> None:
    with pytest.raises(InvalidOutputError, match=f"{status}: prompt too long"):
        complete(lambda _: {"status": status, "body": "prompt too long"})


def test_a_slow_reply_is_a_unit_timeout() -> None:
    def slow(_: dict[str, Any]) -> dict[str, str]:
        time.sleep(0.5)
        return {"content": "late"}

    with pytest.raises(UnitTimeoutError):
        complete(slow, timeout_s=0.1)


@pytest.mark.parametrize("body", ["not json", '{"choices": []}', '{"choices": [{"message": "text"}]}'])
def test_an_unreadable_completion_is_invalid_output(body: str) -> None:
    with pytest.raises(InvalidOutputError, match="unreadable"):
        complete(lambda _: {"status": 200, "body": body})


def test_probe_model_names_what_is_served() -> None:
    with stub_chat(lambda _: {"content": ""}, models=["stub/model", "other"]) as stub:
        assert probe_model(stub.base_url, "stub/model") == (True, f"{stub.base_url} serves stub/model")
        ok, detail = probe_model(stub.base_url, "missing")
    assert not ok
    assert detail == f"{stub.base_url} does not list missing (currently serving: stub/model, other)"


def test_probe_model_reports_an_unreachable_server() -> None:
    ok, detail = probe_model("http://127.0.0.1:9/v1", "stub/model")
    assert not ok
    assert "unreachable" in detail


def test_a_generator_closes_its_connections_as_a_context_manager() -> None:
    with stub_chat(lambda _: {"content": "ok"}) as stub, generator(stub) as client:
        assert client.complete(REQUEST).content == "ok"
    assert client.closed


def test_a_closing_think_without_an_opening_one_ends_the_reasoning() -> None:
    reply, _ = complete(
        lambda _: {"content": "Okay, the year is in the first line.\n</think>\n\nIn 1876, Japan…"}
    )
    assert (reply.content, reply.reasoning) == ("In 1876, Japan…", "Okay, the year is in the first line.")
