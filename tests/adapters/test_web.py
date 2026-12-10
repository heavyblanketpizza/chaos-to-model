import contextlib
import hashlib
import socket
from collections.abc import Mapping, Sequence
from ipaddress import IPv4Address, IPv6Address, ip_address
from typing import Any
from urllib.parse import urlsplit

import pytest

from chaos_to_model.adapters.web import (
    AddressPolicy,
    Robots,
    SearchResult,
    SearchUnavailableError,
    Web,
    WebRefusedError,
    public_only,
)
from tests.describing import AGENT, DOWN, anywhere, searxng
from tests.stub_web import StubResponse, StubSite, stub_web

MIB = 1 << 20


def loopback_only(address: IPv4Address | IPv6Address) -> bool:
    return address == IPv4Address("127.0.0.1")


def opened(site: StubSite, allow: AddressPolicy = anywhere) -> contextlib.closing[Web]:
    return contextlib.closing(Web(site.base_url, user_agent=AGENT, allow=allow))


def page(html: str, content_type: str = "text/html; charset=utf-8") -> StubResponse:
    return StubResponse(body=html.encode(), content_type=content_type)


def hop(location: str, status: int = 302) -> StubResponse:
    return StubResponse(status=status, headers={"Location": location})


def fake_dns(monkeypatch: pytest.MonkeyPatch, names: Mapping[str, Sequence[str]]) -> list[str]:
    real_getaddrinfo = socket.getaddrinfo
    resolved: list[str] = []

    def getaddrinfo(host: str, port: int, *args: Any, **kwargs: Any) -> Any:
        resolved.append(host)
        if host not in names:
            return real_getaddrinfo(host, port, *args, **kwargs)
        return [
            (socket.AF_INET6, socket.SOCK_STREAM, 6, "", (address, port, 0, 0))
            if ":" in address
            else (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))
            for address in names[host]
        ]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    return resolved


def test_searxng_results_parsed_and_cut() -> None:
    results = [(f"https://books.example/{n}", f" Book\n{n} ", "가" * 400) for n in range(12)]
    results.insert(0, ("mailto:editor@books.example", "Mail", "not a page"))
    with stub_web({"/search": searxng(*results)}) as site, opened(site) as web:
        found = web.search("김가람 홍계월전", language=None)
    assert len(found) == 8
    assert found[0] == SearchResult(title="Book 0", url="https://books.example/0", snippet="가" * 300)
    assert [result.url for result in found] == [f"https://books.example/{n}" for n in range(8)]
    assert site.requests[0].path == "/search"
    assert site.requests[0].query == {
        "q": "김가람 홍계월전",
        "format": "json",
        "language": "all",
        "safesearch": "0",
    }


@pytest.mark.parametrize("status", [500, 429])
def test_search_5xx_or_429_is_unavailable(status: int) -> None:
    with (
        stub_web({"/search": StubResponse(status=status)}) as site,
        opened(site) as web,
        pytest.raises(SearchUnavailableError, match=str(status)),
    ):
        web.search("q", language=None)


BOOK = """<!doctype html><html lang="ko"><head>
<meta charset="utf-8"><title>홍계월전 | 알라딘</title>
<meta name="citation_author" content="김가람">
<meta name="DC.Publisher" content=" 가상출판 ">
<script type="application/ld+json">
{"@context": "https://schema.org", "@type": "Book", "name": "홍계월전", "datePublished": "2013-07-24"}
</script>
<script>var hidden = "script text";</script>
</head><body><h1>홍계월전</h1><a href="/author/1">김가람</a></body></html>"""


def test_fetch_reads_jsonld_book_and_meta() -> None:
    with stub_web({"/book": page(BOOK)}) as site, opened(site) as web:
        fetched = web.fetch(f"{site.base_url}/book")
    assert fetched.title == "홍계월전 | 알라딘"
    assert fetched.meta == (
        ("citation_author", "김가람"),
        ("dc.publisher", "가상출판"),
        ("jsonld.0.datePublished", "2013-07-24"),
        ("jsonld.0.name", "홍계월전"),
        ("title", "홍계월전 | 알라딘"),
    )
    assert fetched.text == "홍계월전\n김가람"
    assert fetched.sha256 == hashlib.sha256(BOOK.encode()).hexdigest()


def test_fetch_decodes_euc_kr_without_header() -> None:
    html = '<html><head><meta charset="euc-kr"></head><body><p>지은이 김가람</p></body></html>'
    reply = StubResponse(body=html.encode("euc-kr"), content_type="text/html")
    with stub_web({"/kr": reply}) as site, opened(site) as web:
        fetched = web.fetch(f"{site.base_url}/kr")
    assert "김가람" in fetched.text


def test_body_stops_at_two_mebibytes() -> None:
    body = b"<p>" + b"x" * (3 * MIB) + b"</p>"
    exact = b"<p>" + b"x" * (2 * MIB - 7) + b"</p>"
    routes = {"/big": StubResponse(body=body), "/exact": StubResponse(body=exact)}
    with stub_web(routes) as site, opened(site) as web:
        fetched = web.fetch(f"{site.base_url}/big")
        whole = web.fetch(f"{site.base_url}/exact")
    assert fetched.sha256 == hashlib.sha256(body[: 2 * MIB]).hexdigest()
    assert fetched.text == "x" * (2 * MIB - 3)
    assert fetched.truncated
    assert len(exact) == 2 * MIB
    assert not whole.truncated


@pytest.mark.parametrize(
    "robots", [StubResponse(status=503), hop(f"{DOWN}/robots.txt")], ids=["5xx", "unreachable"]
)
def test_a_robots_txt_that_cannot_be_read_bars_the_site(robots: StubResponse) -> None:
    routes = {"/robots.txt": robots, "/page": page("<p>open</p>")}
    with stub_web(routes) as site, opened(site) as web, pytest.raises(WebRefusedError, match=r"robots\.txt"):
        web.fetch(f"{site.base_url}/page")
    assert "/page" not in site.paths


def test_robots_disallow_honored() -> None:
    robots = StubResponse(body=b"User-agent: chaos-to-model\nDisallow: /private\n", content_type="text/plain")
    routes = {"/robots.txt": robots, "/private/page": page("<p>secret</p>"), "/public": page("<p>open</p>")}
    with stub_web(routes) as site, opened(site) as web:
        with pytest.raises(WebRefusedError, match=r"robots\.txt"):
            web.fetch(f"{site.base_url}/private/page")
        assert web.fetch(f"{site.base_url}/public").text == "open"
    assert site.paths == ["/robots.txt", "/public"]


def test_robots_rules_read_as_rfc_9309_has_them() -> None:
    robots = Robots.parse(
        "User-agent: *\nAllow: /\nDisallow: /private/\nDisallow: /*/search\nAllow: /private/open$\n\n"
        "User-agent: other\nDisallow: /\n"
    )
    allowed = [robots.allows(path) for path in ("/", "/private/page", "/ko/search?q=1", "/private/open")]
    assert allowed == [True, False, False, True]
    assert not robots.allows("/private/open/more")
    named = Robots.parse("User-agent: Chaos-To-Model\nDisallow: /a\n\nUser-agent: *\nDisallow: /\n")
    assert (named.allows("/a/b"), named.allows("/b")) == (False, True)
    assert Robots.parse("User-agent: *\nDisallow:\n\nUser-agent: GPTBot\nDisallow: /\n").allows("/b")
    assert not Robots.parse("User-agent: *\nDisallow: /홍계월전\n").allows(
        "/%ED%99%8D%EA%B3%84%EC%9B%94%EC%A0%84"
    )


@pytest.mark.parametrize(
    ("address", "public"),
    [
        ("10.0.0.1", False),
        ("::ffff:127.0.0.1", False),
        ("64:ff9b::a00:1", False),
        ("2002:a00:1::1", False),
        ("fec0::1", False),
        ("8.8.8.8", True),
    ],
    ids=["private", "ipv4-mapped", "nat64", "6to4", "site-local", "public"],
)
def test_public_only(address: str, public: bool) -> None:
    assert public_only(ip_address(address)) is public


def test_fetch_refuses_a_host_that_is_no_name() -> None:
    nameless = "http://xn--.invalid/"
    with stub_web({"/start": hop(nameless)}) as site, opened(site) as web:
        with pytest.raises(WebRefusedError, match="is not a URL"):
            web.fetch(nameless)
        with pytest.raises(WebRefusedError, match="redirects to a host that is no name"):
            web.fetch(f"{site.base_url}/start")


def test_guard_refuses_loopback() -> None:
    with (
        stub_web({"/page": page("<p>local</p>")}) as site,
        opened(site, allow=public_only) as web,
        pytest.raises(WebRefusedError, match=r"127\.0\.0\.1"),
    ):
        web.fetch(f"{site.base_url}/page")
    assert site.requests == []


def test_guard_refuses_redirect_into_private_range() -> None:
    with (
        stub_web({"/start": hop("http://10.0.0.1/admin")}) as site,
        opened(site, allow=loopback_only) as web,
        pytest.raises(WebRefusedError, match=r"10\.0\.0\.1"),
    ):
        web.fetch(f"{site.base_url}/start")
    assert site.paths == ["/robots.txt", "/start"]


def test_guard_connects_to_the_address_it_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = fake_dns(monkeypatch, {"books.test": ["127.0.0.1"]})
    real_connect = socket.create_connection
    connected: list[str] = []

    def create_connection(address: tuple[str, int], *args: Any, **kwargs: Any) -> socket.socket:
        connected.append(address[0])
        return real_connect(address, *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", create_connection)
    with stub_web({"/page": page("<p>pinned</p>")}) as site, opened(site, allow=loopback_only) as web:
        port = urlsplit(site.base_url).port
        fetched = web.fetch(f"http://books.test:{port}/page")
    assert fetched.text == "pinned"
    assert connected == ["127.0.0.1", "127.0.0.1"]
    assert resolved.count("books.test") == 2
    assert {request.headers["host"] for request in site.requests} == {f"books.test:{port}"}
