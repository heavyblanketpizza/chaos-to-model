import pytest
from pydantic import TypeAdapter, ValidationError

from chaos_to_model.core.errors import ErrorCode, ParseError
from chaos_to_model.pipeline.protocol import Job, Reply, perform


def shout(word: str) -> dict[str, str]:
    return {"word": word.upper()}


def fail_parse(message: str) -> None:
    raise ParseError(message)


def explode() -> None:
    raise RuntimeError("boom")


def test_a_value_comes_back_as_ok_with_its_json() -> None:
    reply = Reply.model_validate_json(perform(Job(shout, ("hi",))))
    assert (reply.status, reply.value) == ("ok", {"word": "HI"})
    assert TypeAdapter(dict[str, str]).validate_python(reply.value) == {"word": "HI"}


def test_a_unit_error_carries_its_code_and_message() -> None:
    reply = Reply.model_validate_json(perform(Job(fail_parse, ("torn page",))))
    assert (reply.status, reply.code, reply.message) == ("unit_error", ErrorCode.PARSE_ERROR, "torn page")


def test_any_other_exception_carries_its_name_and_the_traceback() -> None:
    reply = Reply.model_validate_json(perform(Job(explode, ())))
    assert (reply.status, reply.message) == ("error", "RuntimeError: boom")
    assert 'raise RuntimeError("boom")' in reply.traceback
    assert reply.code is None


def test_a_long_message_is_cut_before_it_crosses_the_pipe() -> None:
    reply = Reply.model_validate_json(perform(Job(fail_parse, ("x" * 50_000,))))
    assert len(reply.message) == 10_000


def test_the_parent_rejects_a_reply_of_the_wrong_shape() -> None:
    with pytest.raises(ValidationError):
        Reply.model_validate_json(b'{"status": "surprise"}')
    with pytest.raises(ValidationError):
        Reply.model_validate_json(b'{"status": "error", "message": ' + b'"' + b"y" * 20_000 + b'"}')
