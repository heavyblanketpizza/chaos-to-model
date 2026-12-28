import base64
import json
import logging
import socket
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import TCPServer
from typing import Protocol, cast
from urllib.parse import urlsplit

from chaos_to_model.core.errors import ConfigError

_log = logging.getLogger(__name__)
_ENCODINGS = ("float", "base64")


@dataclass(frozen=True, slots=True)
class Embedding:
    vector: Sequence[float]
    tokens: int


class TextEmbedder(Protocol):
    @property
    def revision(self) -> str: ...

    def __call__(self, text: str) -> Embedding: ...


class _RequestError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


class EmbeddingServer(HTTPServer):
    def __init__(self, embedder: TextEmbedder, model: str, base_url: str) -> None:
        parts = urlsplit(base_url)
        if parts.scheme != "http" or not parts.hostname:
            raise ConfigError(f"cannot serve at {base_url!r}: it must be an http:// URL with a host")
        self.embedder = embedder
        self.model = model
        self.prefix = parts.path.rstrip("/")
        if ":" in parts.hostname:
            self.address_family = socket.AF_INET6
        try:
            super().__init__((parts.hostname, 80 if parts.port is None else parts.port), _Handler)
        except OSError as error:
            raise ConfigError(f"cannot listen at {base_url}: {error}") from None

    def server_bind(self) -> None:
        TCPServer.server_bind(self)
        self.server_name = str(self.server_address[0])
        self.server_port = int(self.server_address[1])

    @property
    def url(self) -> str:
        host = f"[{self.server_name}]" if ":" in self.server_name else self.server_name
        return f"http://{host}:{self.server_port}{self.prefix}"

    def models(self) -> dict[str, object]:
        return {
            "object": "list",
            "data": [{"id": self.model, "object": "model", "owned_by": "chaos-to-model"}],
        }

    def embeddings(self, request: object) -> dict[str, object]:
        if not isinstance(request, dict):
            raise _RequestError(HTTPStatus.BAD_REQUEST, "the request must be a JSON object")
        fields = cast("dict[str, object]", request)
        if fields.get("model", self.model) != self.model:
            raise _RequestError(
                HTTPStatus.NOT_FOUND, f"model {fields['model']!r} is not served here; {self.model!r} is"
            )
        texts = _texts(fields.get("input"))
        encoding = fields.get("encoding_format") or "float"
        if encoding not in _ENCODINGS:
            raise _RequestError(HTTPStatus.BAD_REQUEST, f"encoding_format must be one of {_ENCODINGS}")
        if fields.get("dimensions") is not None:
            raise _RequestError(HTTPStatus.BAD_REQUEST, "dimensions is not supported: vectors come whole")
        data: list[dict[str, object]] = []
        tokens = 0
        for index, text in enumerate(texts):
            embedding = self.embedder(text)
            tokens += embedding.tokens
            data.append({"object": "embedding", "index": index, "embedding": _encoded(embedding, encoding)})
        usage = {"prompt_tokens": tokens, "total_tokens": tokens}
        return {"object": "list", "model": self.model, "data": data, "usage": usage}


def _texts(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if (
        isinstance(value, list)
        and value
        and all(isinstance(text, str) for text in cast("list[object]", value))
    ):
        return cast("list[str]", value)
    raise _RequestError(HTTPStatus.BAD_REQUEST, "input must be a text or a non-empty list of texts")


def _encoded(embedding: Embedding, encoding: object) -> list[float] | str:
    vector = [float(value) for value in embedding.vector]
    if encoding == "base64":
        return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")
    return vector


class _Handler(BaseHTTPRequestHandler):
    @property
    def _server(self) -> EmbeddingServer:
        return cast("EmbeddingServer", self.server)

    def _route(self) -> str:
        path = urlsplit(self.path).path.rstrip("/")
        prefix = self._server.prefix
        return path.removeprefix(prefix) if path.startswith(f"{prefix}/") else ""

    def do_GET(self) -> None:
        if self._route() == "/models":
            self._send(HTTPStatus.OK, self._server.models())
        else:
            self._error(HTTPStatus.NOT_FOUND, f"no such path: {self.path}")

    def _read_json_body(self) -> object:
        raw_length = self.headers.get("Content-Length") or "0"
        try:
            length = int(raw_length)
        except ValueError:
            raise _RequestError(HTTPStatus.BAD_REQUEST, "invalid Content-Length") from None
        if length < 0:
            raise _RequestError(HTTPStatus.BAD_REQUEST, "invalid Content-Length")
        body = self.rfile.read(length)
        try:
            return json.loads(body)
        except ValueError:
            raise _RequestError(HTTPStatus.BAD_REQUEST, "the body is not JSON") from None

    def do_POST(self) -> None:
        if self._route() != "/embeddings":
            self._error(HTTPStatus.NOT_FOUND, f"no such path: {self.path}")
            return
        try:
            request = self._read_json_body()
            answer = self._server.embeddings(request)
        except _RequestError as error:
            self._error(error.status, str(error))
            return
        except (RuntimeError, ValueError, OSError, MemoryError) as error:
            _log.exception("embedding failed")
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"embedding failed: {error}")
            return
        self._send(HTTPStatus.OK, answer)

    def _error(self, status: HTTPStatus, message: str) -> None:
        kind = "server_error" if status >= HTTPStatus.INTERNAL_SERVER_ERROR else "invalid_request_error"
        self._send(status, {"error": {"message": message, "type": kind, "code": status.value}})

    def _send(self, status: HTTPStatus, body: dict[str, object]) -> None:
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
