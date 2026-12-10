import io
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from typing import Any
from urllib.parse import parse_qs, urlsplit

from PIL import Image

from tests.stub_web import QuietHandler, serving

type Blocks = Callable[[int, int], list[dict[str, Any]]]
type Regions = Callable[[str], str | None]


@dataclass
class PagesStub:
    base_url: str
    model: str
    sizes: list[tuple[int, int]] = field(default_factory=list[tuple[int, int]])
    posted: list[bytes] = field(default_factory=list[bytes])
    tasks: list[str] = field(default_factory=list[str])
    status: int | None = None


def reading(text: str) -> Blocks:
    def blocks(width: int, height: int) -> list[dict[str, Any]]:
        box = [100, 100, width - 100, height - 100]
        return [{"block_label": "text", "block_content": text, "block_bbox": box}]

    return blocks


def page_result(width: int, height: int, blocks: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "input_path": None,
        "page_index": None,
        "page_count": None,
        "width": width,
        "height": height,
        "model_settings": {"use_layout_detection": True, "format_block_content": False},
        "parsing_res_list": [
            {"block_id": index, "block_order": index, **block} for index, block in enumerate(blocks)
        ],
    }


def _region_reply(state: PagesStub, regions: Regions | None, task: str) -> tuple[int, dict[str, Any]]:
    if regions is None:
        return 404, {"error": "no such path: /v1/regions"}
    if state.status is not None:
        return state.status, {"error": "the pipeline failed"}
    content = regions(task)
    reply: dict[str, Any] = {"task": task, "seconds": 0.1}
    return 200, reply if content is None else {**reply, "content": content}


@contextmanager
def stub_pages(
    blocks: Blocks, model: str = "stub/paddle-layout", regions: Regions | None = None
) -> Generator[PagesStub]:
    state = PagesStub(base_url="", model=model)

    class Handler(QuietHandler, BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_json(200, {"object": "list", "data": [{"id": state.model, "object": "model"}]})

        def do_POST(self) -> None:
            data = self.rfile.read(int(self.headers["Content-Length"]))
            with Image.open(io.BytesIO(data)) as image:
                size = image.size
            state.sizes.append(size)
            state.posted.append(data)
            url = urlsplit(self.path)
            if url.path.rstrip("/") == "/v1/regions":
                task = parse_qs(url.query).get("task", [""])[0]
                state.tasks.append(task)
                self.send_json(*_region_reply(state, regions, task))
            elif state.status is not None:
                self.send_json(state.status, {"error": "the pipeline failed"})
            else:
                self.send_json(200, {"res": page_result(*size, blocks(*size)), "seconds": 0.1})

    with serving(Handler) as origin:
        state.base_url = f"{origin}/v1"
        yield state
