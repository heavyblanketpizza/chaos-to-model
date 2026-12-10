import json
from collections import Counter
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from typing import Any

from tests.stub_web import QuietHandler, StubResponse, serving

type Responder = Callable[[dict[str, Any]], Mapping[str, Any]]


@dataclass
class ChatStub:
    base_url: str
    models: list[str]
    requests: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    status: int | None = None

    @property
    def calls(self) -> Counter[str]:
        return Counter(str(request.get("model")) for request in self.requests)

    def down(self) -> None:
        self.status = 503


@contextmanager
def stub_chat(respond: Responder, models: Sequence[str] = ("stub/model",)) -> Generator[ChatStub]:
    state = ChatStub(base_url="", models=list(models))

    class Handler(QuietHandler, BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            listing = {"object": "list", "data": [{"id": model, "object": "model"} for model in state.models]}
            self.send_json(200, listing)

        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.requests.append(request)
            if state.status is not None:
                self.send_json(state.status, {"error": "unavailable"})
                return
            reply = respond(request)
            if "status" in reply:
                body = str(reply.get("body", "")).encode()
                self.send_reply(StubResponse(int(reply["status"]), body, "application/json"))
                return
            message = {"role": "assistant"} | {
                key: reply[key]
                for key in ("content", "reasoning_content", "reasoning", "tool_calls")
                if key in reply
            }
            usage = reply.get("usage", {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})
            completion = {
                "id": "stub",
                "object": "chat.completion",
                "created": 1_791_382_890,
                "model": request.get("model"),
                "choices": [
                    {"index": 0, "message": message, "finish_reason": reply.get("finish_reason", "stop")}
                ],
                "usage": usage,
            }
            self.send_json(200, completion)

    with serving(Handler, poll_interval=0.05) as origin:
        state.base_url = f"{origin}/v1"
        yield state
