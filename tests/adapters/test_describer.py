import base64

import pytest

from chaos_to_model.adapters.describer import FigureRequest, describe
from chaos_to_model.config import DescriberConfig
from chaos_to_model.core.errors import InvalidOutputError, ModelUnavailableError
from tests import figures
from tests.stub_chat import stub_chat

MODEL = "stub/describer"
PNG = figures.png(figures.illustration(40, 30))
REPLY = '{"kind": "photograph", "description": "A bear under an oak."}'
REQUEST = FigureRequest(system="Describe.", text="Caption: A bear.", png=PNG, schema={}, max_tokens=64)


def test_describe_sends_the_image_then_the_text_with_thinking_off() -> None:
    with stub_chat(lambda _: {"content": REPLY}, models=[MODEL]) as server:
        reply = describe(DescriberConfig(base_url=server.base_url, model=MODEL), REQUEST)
    [sent] = server.requests
    system, user = sent["messages"]
    assert system == {"role": "system", "content": "Describe."}
    image, text = user["content"]
    assert image == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(PNG).decode()},
    }
    assert text == {"type": "text", "text": "Caption: A bear."}
    assert (sent["temperature"], sent["max_tokens"], sent["model"]) == (0.0, 64, MODEL)
    assert sent["enable_thinking"] is False
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["response_format"]["type"] == "json_schema"
    assert reply.content == REPLY


def test_a_describer_without_structured_output_is_sent_no_schema() -> None:
    with stub_chat(lambda _: {"content": REPLY}, models=[MODEL]) as server:
        describe(DescriberConfig(base_url=server.base_url, model=MODEL, structured_output=False), REQUEST)
    assert "response_format" not in server.requests[0]


def test_a_describers_reasoning_is_kept_apart_from_its_reply() -> None:
    with stub_chat(lambda _: {"content": f"<think>a bear?</think>{REPLY}"}, models=[MODEL]) as server:
        reply = describe(DescriberConfig(base_url=server.base_url, model=MODEL), REQUEST)
    assert (reply.reasoning, reply.content) == ("a bear?", REPLY)


def test_an_overloaded_describer_is_unavailable_and_a_refusal_is_not() -> None:
    with stub_chat(lambda _: {"status": 400, "body": "image too large"}, models=[MODEL]) as server:
        config = DescriberConfig(base_url=server.base_url, model=MODEL)
        with pytest.raises(InvalidOutputError, match="image too large"):
            describe(config, REQUEST)
        server.down()
        with pytest.raises(ModelUnavailableError):
            describe(config, REQUEST)
