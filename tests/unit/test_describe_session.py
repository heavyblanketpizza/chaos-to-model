from collections.abc import Generator
from contextlib import contextmanager

import pytest

from chaos_to_model.adapters.agent import Tool, ToolError
from chaos_to_model.adapters.web import Web
from chaos_to_model.config import DescribeWebConfig, PiiConfig
from chaos_to_model.core.metadata import CreatorKind, CreatorRole
from chaos_to_model.stages.describe.dossier import DocumentView
from chaos_to_model.stages.describe.session import DescribeSession, Submission
from chaos_to_model.store.rows import CreatorName
from tests import factories
from tests.describing import AGENT, TODAY, anywhere, html_page, searxng
from tests.describing import BOOK_RECORD as RECORD
from tests.stub_web import StubSite, stub_web

TITLE_PAGE = "홍계월전\n작자 미상 고전소설"
COLOPHON = "홍계월전\n지은이 김가람\n펴낸곳 (주)가상출판\n2021년 3월 15일 초판 1쇄 발행"


def session(web: Web | None = None) -> DescribeSession:
    view = DocumentView(
        media_type="pdf",
        names=("홍계월전.pdf",),
        pages=((TITLE_PAGE,), (COLOPHON,)),
        paginated=True,
        language="ko",
        language_share=0.97,
        catalog=factories.catalog_row(),
        headings=(),
        web_off=None,
    )
    regions = PiiConfig().phone_regions
    return DescribeSession(view, web=web, settings=DescribeWebConfig(), today=TODAY, phone_regions=regions)


def tools(described: DescribeSession) -> dict[str, Tool]:
    return {tool.name: tool for tool in described.tools()}


@contextmanager
def web_on(site: StubSite) -> Generator[Web]:
    web = Web(site.base_url, user_agent=AGENT, allow=anywhere)
    try:
        yield web
    finally:
        web.close()


def test_open_url_requires_provenance() -> None:
    with stub_web({}) as site, web_on(site) as web:
        base = site.base_url
        site.routes["/search"] = searxng((f"{base}/book#top", "홍계월전 — 가상출판", "작자 미상 고전소설"))
        site.routes["/book"] = html_page(
            "홍계월전", f'<p>지은이 김가람</p><a href="{base}/elsewhere">more</a>'
        )
        site.routes["/elsewhere"] = html_page("Elsewhere", "<p>nothing</p>")
        described = session(web=web)
        found = tools(described)
        with pytest.raises(ToolError, match="search for it first"):
            found["open_url"].run({"url": f"{base}/elsewhere"})
        assert found["web_search"].run({"query": "홍계월전 김가람"}).startswith("[W1] 홍계월전 — 가상출판")
        assert found["open_url"].run({"url": f"{base}/book"}).startswith(f"[W2] {base}/book")
        with pytest.raises(ToolError, match="search for it first"):
            found["open_url"].run({"url": f"{base}/elsewhere"})
        assert "/elsewhere" not in site.paths, "an address a page or the model gave is never fetched"
    assert [(source.ref, source.kind) for source in described.sources] == [("W1", "search"), ("W2", "page")]
    assert [call.outcome for call in described.calls] == ["rejected", "ok", "ok", "rejected"]


def test_query_with_personal_data_is_withheld() -> None:
    with stub_web({}) as site, web_on(site) as web:
        site.routes["/search"] = searxng()
        described = session(web=web)
        search = tools(described)["web_search"]
        with pytest.raises(ToolError, match=r"the query holds personal data \(phone\); remove it"):
            search.run({"query": "김가람 연락처 010-1234-5678"})
        assert "/search" not in site.paths
        search.run({"query": "김가람 홍계월전"})
    refused, sent = described.calls
    assert (refused.outcome, refused.arguments) == ("rejected", '{"query":"[withheld: refused query]"}')
    assert sent.arguments == '{"query":"김가람 홍계월전"}', "a query sent is logged in full"


def test_web_tools_are_offered_only_with_a_web() -> None:
    assert [tool.name for tool in session().tools()] == ["read_page", "find", "submit"]
    with stub_web({}) as site, web_on(site) as web:
        names = [tool.name for tool in session(web).tools()]
        assert names == ["read_page", "find", "web_search", "open_url", "submit"]


def test_submit_records_what_passes_its_checks() -> None:
    described = session()
    assert tools(described)["submit"].run(RECORD) == "Recorded."
    assert described.accepted == Submission(
        title="홍계월전",
        creators=(CreatorName(name="김가람", kind=CreatorKind.PERSON, role=CreatorRole.AUTHOR),),
        publisher="가상출판",
        issued="2021-03-15",
        notes=None,
    )


def test_submit_names_every_format_problem() -> None:
    described = session()
    wrong = {
        **RECORD,
        "title": "report.docx",
        "creators": [{"name": "김가람", "kind": "person"}],
        "publisher": "문의 hong@example.com",
        "issued": "March 2021",
    }
    with pytest.raises(ToolError, match="was not recorded"):
        tools(described)["submit"].run(wrong)
    assert described.accepted is None
    fields = [problem.split(":")[0] for problem in described.problems]
    assert fields == ["title", "creators[0]", "publisher", "issued"]
