from collections.abc import Mapping
from contextlib import AbstractContextManager

from tests.stub_chat import ChatStub, stub_chat

StubServer = ChatStub


def stub_vlm(replies: Mapping[str, str]) -> AbstractContextManager[ChatStub]:
    return stub_chat(
        lambda request: {"content": replies.get(str(request.get("model")), "")}, models=list(replies)
    )
