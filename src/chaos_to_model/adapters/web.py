import hashlib
import re
import socket
import ssl
import threading
import time
import zlib
from collections.abc import Callable, Generator, Iterable, Iterator, MutableMapping
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from http.cookiejar import CookieJar, DefaultCookiePolicy
from importlib.metadata import version
from ipaddress import IPv4Address, IPv6Address, IPv6Network, ip_address
from typing import Any, cast
from urllib.parse import quote, urlsplit

import httpcore
import httpx
from pydantic import BaseModel, Field, JsonValue, ValidationError

from chaos_to_model.adapters.html_reader import PageMeta, media_type, read_html
from chaos_to_model.core.errors import ModelUnavailableError

type AddressPolicy = Callable[[IPv4Address | IPv6Address], bool]

USER_AGENT = f"chaos-to-model/{version('chaos-to-model')} (bibliographic lookup)"
MAX_RESULTS = 8
MAX_TITLE = 300
MAX_SNIPPET = 300
MAX_REDIRECTS = 3
MAX_BODY = 2 << 20
TIMEOUT_S = 20.0
DEADLINE_S = 20.0
_ROBOTS_AGENT = "chaos-to-model"
_ROBOTS_SAFE = "/?=&;:@!$'()*+,~%-._"
_MAX_ROBOTS = 512 << 10
_READABLE = frozenset({
    "text/html", "application/xhtml+xml", "application/xml", "text/xml", "application/json", "text/plain",
})  # fmt: skip
_ACCEPT = "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
_CODINGS = {"gzip": 16 + zlib.MAX_WBITS, "x-gzip": 16 + zlib.MAX_WBITS, "deflate": zlib.MAX_WBITS}
_PROBE_TIMEOUT_S = 5.0
_FORBIDDEN = 403
_TOO_MANY_REQUESTS = 429
_MAX_ERROR = 300
_MAX_SHOWN = 100
_LANGUAGE = re.compile(r"[a-z]{2,3}(-[a-zA-Z]{2})?")
_NAT64 = IPv6Network("64:ff9b::/96")
_DEADLINE: ContextVar[float | None] = ContextVar("deadline", default=None)


@dataclass(frozen=True, slots=True)
class SearchResult:
    title: str
    url: str
    snippet: str


@dataclass(frozen=True, slots=True)
class WebPage:
    final_url: str
    title: str | None
    meta: PageMeta
    text: str
    sha256: str
    truncated: bool
    retrieved_at: datetime


class WebRefusedError(Exception): ...


class SearchUnavailableError(ModelUnavailableError): ...


def public_only(address: IPv4Address | IPv6Address) -> bool:
    if isinstance(address, IPv6Address):
        nat64 = IPv4Address(int(address) & 0xFFFF_FFFF) if address in _NAT64 else None
        embedded = address.ipv4_mapped or address.sixtofour or nat64
        if embedded is not None:
            return public_only(embedded)
        if address.is_site_local:
            return False
    return address.is_global and not (address.is_multicast or address.is_reserved)


class Web:
    def __init__(self, searxng_url: str, *, user_agent: str, allow: AddressPolicy = public_only) -> None:
        self._searxng = searxng_url.rstrip("/")
        self._search = httpx.Client(trust_env=False, timeout=TIMEOUT_S, headers={"User-Agent": user_agent})
        self._fetch = httpx.Client(
            trust_env=False,
            follow_redirects=False,
            timeout=TIMEOUT_S,
            transport=_GuardedTransport(allow),
            cookies=CookieJar(DefaultCookiePolicy(allowed_domains=[])),
            headers={
                "User-Agent": user_agent,
                "Accept": _ACCEPT,
                "Accept-Encoding": "gzip, deflate",
                "Upgrade-Insecure-Requests": "1",
            },
        )
        self._robots: dict[str, Robots] = {}

    def search(self, query: str, *, language: str | None) -> list[SearchResult]:
        params = {"q": query, "format": "json", "language": _search_language(language), "safesearch": "0"}
        try:
            response = self._search.get(f"{self._searxng}/search", params=params)
        except httpx.TimeoutException as error:
            raise SearchUnavailableError(f"search at {self._searxng} timed out: {error}") from None
        except httpx.TransportError as error:
            raise SearchUnavailableError(f"search at {self._searxng} is unreachable: {error}") from None
        if response.is_server_error or response.status_code == _TOO_MANY_REQUESTS:
            raise SearchUnavailableError(f"search answered {response.status_code}")
        if not response.is_success:
            raise WebRefusedError(
                f"search refused the query ({response.status_code}): {response.text[:_MAX_ERROR]}"
            )
        try:
            reply = _SearchReply.model_validate_json(response.content)
        except ValidationError:
            raise SearchUnavailableError("search answered with an unreadable reply") from None
        if not reply.results and reply.unresponsive_engines:
            engines = "; ".join(_engine_failure(engine) for engine in reply.unresponsive_engines)
            raise SearchUnavailableError(f"no search engine answered: {engines}")
        hits = [hit for hit in _hits(reply.results) if hit.url and _is_web_url(hit.url)][:MAX_RESULTS]
        return [
            SearchResult(_clean(hit.title)[:MAX_TITLE], hit.url or "", _clean(hit.content)[:MAX_SNIPPET])
            for hit in hits
        ]

    def fetch(self, url: str) -> WebPage:
        target = _checked(url)
        budget = DEADLINE_S
        for _ in range(MAX_REDIRECTS + 1):
            self._obey_robots(target)
            started = time.monotonic()
            try:
                answer = self._get(target, started + budget, _page_body)
            except httpx.HTTPError as error:
                cause = f"{type(error).__name__}: {_shown(str(error), _MAX_ERROR)}"
                raise WebRefusedError(f"could not fetch {_shown(str(target))}: {cause}") from None
            budget -= time.monotonic() - started
            if isinstance(answer, httpx.URL):
                target = answer
                continue
            title, meta, text = read_html(answer.data, content_type=answer.content_type)
            return WebPage(
                final_url=str(target),
                title=title,
                meta=meta,
                text=text,
                sha256=hashlib.sha256(answer.data).hexdigest(),
                truncated=answer.truncated,
                retrieved_at=datetime.now(UTC),
            )
        raise WebRefusedError(f"{_shown(url)} redirects more than {MAX_REDIRECTS} times")

    def probe(self) -> tuple[bool, str]:
        url = f"{self._searxng}/search"
        try:
            response = self._search.get(url, params={"format": "json"}, timeout=_PROBE_TIMEOUT_S)
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            return False, f"SearXNG at {self._searxng} is unreachable: {error}"
        if response.status_code == _FORBIDDEN:
            return False, f"SearXNG at {self._searxng} does not serve JSON: add json to search.formats"
        if media_type(response.headers.get("content-type")) == "application/json":
            return True, f"SearXNG answers at {self._searxng}"
        return False, f"{url} answered {response.status_code}, not with SearXNG's JSON"

    def close(self) -> None:
        self._search.close()
        self._fetch.close()

    def _get[T](self, url: httpx.URL, deadline: float, read: Callable[[httpx.Response], T]) -> httpx.URL | T:
        token = _DEADLINE.set(deadline)
        try:
            with self._fetch.stream("GET", url) as response:
                if response.next_request is not None:
                    return _checked(str(response.next_request.url))
                return read(response)
        except UnicodeError:
            raise WebRefusedError(f"{_shown(str(url))} redirects to a host that is no name") from None
        finally:
            _DEADLINE.reset(token)

    def _obey_robots(self, url: httpx.URL) -> None:
        origin = f"{url.scheme}://{url.netloc.decode('ascii')}"
        robots = self._robots.get(origin) or self._robots.setdefault(origin, self._read_robots(origin))
        if not robots.allows(url.raw_path.decode("ascii")):
            raise WebRefusedError(f"{origin}/robots.txt does not let {_ROBOTS_AGENT} read {_shown(str(url))}")

    def _read_robots(self, origin: str) -> "Robots":
        target = httpx.URL(f"{origin}/robots.txt")
        deadline = time.monotonic() + DEADLINE_S
        try:
            for _ in range(MAX_REDIRECTS + 1):
                answer = self._get(target, deadline, _robots)
                if not isinstance(answer, httpx.URL):
                    return answer
                target = answer
        except httpx.HTTPError:
            return DISALLOW_ALL
        return ALLOW_ALL


class _GuardedBackend(httpcore.SyncBackend):
    def __init__(self, allow: AddressPolicy) -> None:
        self._allow = allow

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[httpcore.SOCKET_OPTION] | None = None,
    ) -> httpcore.NetworkStream:
        with _bounded(timeout, httpcore.ConnectTimeout) as left:
            addresses = _resolve(host, port, left)
        for address in addresses:
            if not self._allow(address):
                raise WebRefusedError(
                    f"{host} is refused: it resolves to {address}, which is not a public address"
                )
        failure: Exception = httpcore.ConnectError(f"{host} has no address")
        for address in addresses:
            try:
                with _bounded(timeout, httpcore.ConnectTimeout) as left:
                    stream = super().connect_tcp(str(address), port, left, local_address, socket_options)
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as error:
                failure = error
                continue
            return _DeadlineStream(stream)
        raise failure


class _DeadlineStream(httpcore.NetworkStream):
    def __init__(self, stream: httpcore.NetworkStream) -> None:
        self._stream = stream

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        with _bounded(timeout, httpcore.ReadTimeout) as left:
            return self._stream.read(max_bytes, left)

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        with _bounded(timeout, httpcore.WriteTimeout) as left:
            self._stream.write(buffer, left)

    def close(self) -> None:
        self._stream.close()

    def start_tls(
        self, ssl_context: ssl.SSLContext, server_hostname: str | None = None, timeout: float | None = None
    ) -> httpcore.NetworkStream:
        with _bounded(timeout, httpcore.ConnectTimeout) as left:
            return _DeadlineStream(self._stream.start_tls(ssl_context, server_hostname, left))

    def get_extra_info(self, info: str) -> object:
        return self._stream.get_extra_info(info)


@contextmanager
def _bounded(timeout: float | None, expired: type[httpcore.TimeoutException]) -> Generator[float | None]:
    deadline = _DEADLINE.get()
    if deadline is None:
        yield timeout
        return
    left = deadline - time.monotonic()
    if left <= 0:
        raise expired(f"the {DEADLINE_S:g}-second deadline for this fetch passed")
    if timeout is not None and timeout < left:
        yield timeout
        return
    try:
        yield left
    except httpcore.TimeoutException as error:
        raise expired(f"the {DEADLINE_S:g}-second deadline for this fetch passed") from error


def _resolve(host: str, port: int, timeout: float | None) -> list[IPv4Address | IPv6Address]:
    answer: Future[list[str]] = Future()

    def resolve() -> None:
        try:
            answer.set_result(
                [str(info[4][0]) for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
            )
        except (OSError, UnicodeError, ValueError) as error:
            answer.set_exception(error)

    threading.Thread(target=resolve, name="c2m-resolve", daemon=True).start()
    try:
        found = answer.result(timeout)
    except TimeoutError:
        raise httpcore.ConnectTimeout(f"resolving {host} took too long") from None
    except (OSError, UnicodeError, ValueError) as error:
        raise httpcore.ConnectError(f"{host} does not resolve: {error}") from error
    if not found:
        raise httpcore.ConnectError(f"{host} has no address")
    return list(dict.fromkeys(ip_address(address) for address in found))


class _GuardedTransport(httpx.BaseTransport):
    def __init__(self, allow: AddressPolicy) -> None:
        self._pool = httpcore.ConnectionPool(
            ssl_context=httpx.create_ssl_context(trust_env=False), network_backend=_GuardedBackend(allow)
        )

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if not isinstance(request.stream, httpx.SyncByteStream):
            raise TypeError("the guarded transport is synchronous")
        url = request.url
        core = httpcore.Request(
            method=request.method,
            url=httpcore.URL(scheme=url.raw_scheme, host=url.raw_host, port=url.port, target=url.raw_path),
            headers=request.headers.raw,
            content=request.stream,
            extensions=cast("MutableMapping[str, Any]", getattr(request, "extensions", {})),
        )
        with _httpx_errors():
            response = self._pool.handle_request(core)
        if not isinstance(response.stream, Iterable):
            raise TypeError("the connection pool answered with an asynchronous stream")
        return httpx.Response(
            response.status,
            headers=response.headers,
            stream=_ResponseStream(response.stream),
            extensions=cast("MutableMapping[str, Any]", getattr(response, "extensions", {})),
        )

    def close(self) -> None:
        self._pool.close()


class _ResponseStream(httpx.SyncByteStream):
    def __init__(self, stream: Iterable[bytes]) -> None:
        self._stream = stream

    def __iter__(self) -> Iterator[bytes]:
        with _httpx_errors():
            yield from self._stream

    def close(self) -> None:
        close = getattr(self._stream, "close", None)
        if callable(close):
            close()


_ERRORS: dict[type[Exception], type[httpx.TransportError]] = {
    httpcore.ConnectTimeout: httpx.ConnectTimeout,
    httpcore.ReadTimeout: httpx.ReadTimeout,
    httpcore.WriteTimeout: httpx.WriteTimeout,
    httpcore.PoolTimeout: httpx.PoolTimeout,
    httpcore.ConnectError: httpx.ConnectError,
    httpcore.ReadError: httpx.ReadError,
    httpcore.WriteError: httpx.WriteError,
    httpcore.RemoteProtocolError: httpx.RemoteProtocolError,
    httpcore.LocalProtocolError: httpx.LocalProtocolError,
    httpcore.UnsupportedProtocol: httpx.UnsupportedProtocol,
}


@contextmanager
def _httpx_errors() -> Generator[None]:
    try:
        yield
    except tuple(_ERRORS) as error:
        raise _ERRORS.get(type(error), httpx.TransportError)(str(error)) from error


@dataclass(frozen=True, slots=True)
class _Body:
    data: bytes
    truncated: bool
    content_type: str | None


def _page_body(response: httpx.Response) -> _Body:
    shown = _shown(str(response.url))
    if not response.is_success:
        raise WebRefusedError(f"{shown} answered {response.status_code} {_shown(response.reason_phrase)}")
    content_type = response.headers.get("content-type")
    media = media_type(content_type)
    if media not in _READABLE:
        sent = _shown(media) or "no content type"
        raise WebRefusedError(f"{shown} sent {sent}; only HTML, XML, JSON, and plain text can be read")
    data, truncated = _read(response, MAX_BODY)
    if not data.strip():
        raise WebRefusedError(f"{shown} answered with an empty page")
    return _Body(data, truncated, content_type)


def _robots(response: httpx.Response) -> "Robots":
    if response.is_server_error:
        return DISALLOW_ALL
    if response.is_success:
        return Robots.parse(_read(response, _MAX_ROBOTS)[0].decode("utf-8-sig", errors="replace"))
    return ALLOW_ALL


@dataclass(frozen=True, slots=True)
class Robots:
    rules: tuple[tuple[str, bool], ...]

    @classmethod
    def parse(cls, text: str) -> "Robots":
        groups: list[tuple[set[str], list[tuple[str, bool]]]] = []
        for raw in text.splitlines():
            key, _, value = raw.split("#", 1)[0].partition(":")
            key, value = key.strip().lower(), value.strip()
            if key == "user-agent":
                if not groups or groups[-1][1]:
                    groups.append((set(), []))
                groups[-1][0].add(value.lower())
            elif key in {"allow", "disallow"} and groups:
                groups[-1][1].append((quote(value, safe=_ROBOTS_SAFE), key == "allow"))
        for agent in (_ROBOTS_AGENT, "*"):
            rules = [rule for agents, group in groups if agent in agents for rule in group]
            if rules:
                return cls(tuple(rules))
        return ALLOW_ALL

    def allows(self, path: str) -> bool:
        matched = [
            (len(pattern), allow) for pattern, allow in self.rules if pattern and _robots_match(pattern, path)
        ]
        return max(matched, default=(0, True))[1]


ALLOW_ALL = Robots(())
DISALLOW_ALL = Robots((("/", False),))


def _robots_match(pattern: str, path: str) -> bool:
    body = ".*".join(re.escape(part) for part in pattern.removesuffix("$").split("*"))
    return re.match(body + ("$" if pattern.endswith("$") else ""), path) is not None


def _read(response: httpx.Response, limit: int) -> tuple[bytes, bool]:
    inflate = _inflater(response)
    body = bytearray()
    for chunk in response.iter_raw():
        data = chunk
        while data and not inflate.eof and len(body) <= limit:
            out, data = inflate(data, limit + 1 - len(body))
            body += out
        if len(body) > limit:
            return bytes(body[:limit]), True
        if inflate.eof:
            break
    return bytes(body), False


class _Inflater:
    def __init__(self, coding: str | None, url: str) -> None:
        self._coding = coding
        self._url = url
        self._zlib = None if coding is None else zlib.decompressobj(_CODINGS[coding])
        self._started = False

    @property
    def eof(self) -> bool:
        return self._zlib is not None and self._zlib.eof

    def __call__(self, data: bytes, room: int) -> tuple[bytes, bytes]:
        if self._zlib is None:
            return data[:room], data[room:]
        try:
            out = self._zlib.decompress(data, room)
        except zlib.error:
            if self._coding != "deflate" or self._started:
                raise WebRefusedError(f"{_shown(self._url)} sent a corrupt {self._coding} body") from None
            self._zlib = zlib.decompressobj(-zlib.MAX_WBITS)
            self._started = True
            return self(data, room)
        self._started = True
        return out, self._zlib.unconsumed_tail


def _inflater(response: httpx.Response) -> _Inflater:
    codings = [coding.strip().lower() for coding in response.headers.get("content-encoding", "").split(",")]
    codings = [coding for coding in codings if coding and coding != "identity"]
    if len(codings) > 1 or (codings and codings[0] not in _CODINGS):
        raise WebRefusedError(
            f"{_shown(str(response.url))} sent the content coding {_shown(', '.join(codings))}; "
            "only one of gzip or deflate can be read"
        )
    return _Inflater(codings[0] if codings else None, str(response.url))


class _Hit(BaseModel):
    title: str | None = None
    url: str | None = None
    content: str | None = None


class _SearchReply(BaseModel):
    results: list[JsonValue] = Field(default_factory=list[JsonValue])
    unresponsive_engines: list[JsonValue] = Field(default_factory=list[JsonValue])


def _hits(results: list[JsonValue]) -> Iterator[_Hit]:
    for result in results:
        try:
            yield _Hit.model_validate(result)
        except ValidationError:
            continue


def _checked(url: str) -> httpx.URL:
    try:
        parsed = httpx.URL(url)
        host = parsed.host
    except (httpx.InvalidURL, ValueError):
        raise WebRefusedError(f"{_shown(url)!r} is not a URL") from None
    if parsed.scheme not in {"http", "https"}:
        raise WebRefusedError(f"only http and https URLs can be opened, not {_shown(url)}")
    if parsed.userinfo:
        raise WebRefusedError("a URL carrying user info is refused")
    if not host:
        raise WebRefusedError(f"{_shown(url)} names no host")
    return parsed


def _shown(text: str, limit: int = _MAX_SHOWN) -> str:
    return text if len(text) <= limit else f"{text[:limit]}…"


def _search_language(language: str | None) -> str:
    primary = (language or "").split("-", 1)[0].lower()
    if not _LANGUAGE.fullmatch(primary) or primary == "und":
        return "all"
    return language if language and _LANGUAGE.fullmatch(language) else primary


def _engine_failure(engine: JsonValue) -> str:
    return ": ".join(str(part) for part in engine) if isinstance(engine, list) else str(engine)


def _is_web_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme in {"http", "https"} and bool(parts.hostname)


def _clean(value: str | None) -> str:
    return " ".join(value.split()) if value else ""
