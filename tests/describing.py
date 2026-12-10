import json
import re
import shutil
from collections.abc import Callable, Mapping
from datetime import date
from ipaddress import IPv4Address, IPv6Address
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from chaos_to_model.config import WorkspaceConfig, load_config
from tests.curation import Seed, curate, paginated, seed_workspace
from tests.pdfs import make_pdf
from tests.pipeline.helpers import ingest
from tests.stub_web import StubResponse

MODEL = "stub/model"
BOOK = "book.pdf"
TITLE_PAGE = ("홍계월전", "작자 미상 고전소설")
COLOPHON = ("지은이 김가람", "펴낸곳 (주)가상출판", "2021년 3월 15일 초판 1쇄 발행")
DOWN = "http://127.0.0.1:9"
AGENT = "chaos-to-model/test (bibliographic lookup)"
TODAY = date(2026, 10, 9)

type Reply = dict[str, Any]


def calling(name: str, arguments: Mapping[str, Any]) -> Reply:
    call = {
        "id": "call-1",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }
    return {"content": None, "tool_calls": [call]}


BOOK_RECORD: dict[str, Any] = {
    "title": "홍계월전",
    "creators": [{"name": "김가람", "kind": "person", "role": "author"}],
    "publisher": "가상출판",
    "issued": "2021-03-15",
}


def scripted(*replies: Reply) -> Callable[[dict[str, Any]], Reply]:
    def respond(request: dict[str, Any]) -> Reply:
        turn = sum(message["role"] == "assistant" for message in request["messages"])
        return replies[min(turn, len(replies) - 1)]

    return respond


def anywhere(_address: IPv4Address | IPv6Address) -> bool:
    return True


def searxng(*results: tuple[str, str, str]) -> StubResponse:
    hits = [{"url": url, "title": title, "content": snippet} for url, title, snippet in results]
    reply = {"query": "q", "results": hits, "unresponsive_engines": []}
    return StubResponse(body=json.dumps(reply).encode(), content_type="application/json")


def html_page(title: str, body: str) -> StubResponse:
    html = f"<html><head><title>{title}</title></head><body>{body}</body></html>"
    return StubResponse(body=html.encode(), content_type="text/html; charset=utf-8")


def seed_library(root: Path) -> dict[str, str]:
    original = make_pdf(["\n".join(TITLE_PAGE), "\n".join(COLOPHON)])
    seed = Seed(
        paginated(TITLE_PAGE, COLOPHON), media_type="pdf", route="standard", original=original, page_count=2
    )
    names = seed_workspace(root, {BOOK: seed})
    assert curate(root, WorkspaceConfig()).exit_code == 0
    return names


def copy_library(template: Path, root: Path) -> None:
    shutil.copytree(template, root)
    assert ingest(root, root / "inbox").exit_code == 0


def close_services(root: Path) -> None:
    path = root / "c2m.toml"
    path.write_text(re.sub(r"http://127\.0\.0\.1:\d+", DOWN, path.read_text()))
    urls: list[str] = re.findall(r'"(https?://[^"]+)"', load_config(path).model_dump_json())
    reachable = {url for url in urls if urlsplit(url).netloc != urlsplit(DOWN).netloc}
    assert not reachable, f"still reachable: {sorted(reachable)}"


def configure(root: Path, model_url: str, search_url: str | None = None) -> None:
    search = f'searxng_url = "{search_url}"' if search_url is not None else 'search = "off"'
    (root / "c2m.toml").write_text(
        f'inbox = "inbox"\n\n[describe]\nbase_url = "{model_url}"\nmodel = "{MODEL}"\n\n'
        f"[describe.web]\n{search}\n"
    )
