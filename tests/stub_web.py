import json
import threading
from collections.abc import Generator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlsplit


@dataclass(frozen=True)
class StubResponse:
    status: int = 200
    body: bytes = b""
    content_type: str | None = "text/html"
    headers: Mapping[str, str] = field(default_factory=dict[str, str])


@dataclass(frozen=True)
class StubRequest:
    path: str
    query: dict[str, str]
    headers: dict[str, str]


@dataclass
class StubSite:
    base_url: str
    routes: dict[str, StubResponse]
    requests: list[StubRequest] = field(default_factory=list[StubRequest])

    @property
    def paths(self) -> list[str]:
        return [request.path for request in self.requests]


class QuietHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        del format, args

    def send_reply(self, reply: StubResponse) -> None:
        with suppress(ConnectionError):
            self.send_response(reply.status)
            if reply.content_type is not None:
                self.send_header("Content-Type", reply.content_type)
            self.send_header("Content-Length", str(len(reply.body)))
            for name, value in reply.headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(reply.body)

    def send_json(self, status: int, payload: object) -> None:
        self.send_reply(StubResponse(status, json.dumps(payload).encode(), "application/json"))


@contextmanager
def serving(handler: type[BaseHTTPRequestHandler], poll_interval: float = 0.5) -> Generator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": poll_interval}, daemon=True
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@contextmanager
def stub_web(routes: Mapping[str, StubResponse]) -> Generator[StubSite]:
    site = StubSite(base_url="", routes=dict(routes))

    class Handler(QuietHandler):
        def do_GET(self) -> None:
            split = urlsplit(self.path)
            headers = {name.lower(): value for name, value in self.headers.items()}
            site.requests.append(StubRequest(split.path, dict(parse_qsl(split.query)), headers))
            self.send_reply(site.routes.get(split.path, StubResponse(status=404, content_type="text/plain")))

    with serving(Handler, poll_interval=0.02) as origin:
        site.base_url = origin
        yield site
