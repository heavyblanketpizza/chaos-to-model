import io
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from chaos_to_model.adapters.docling import read_document
from chaos_to_model.adapters.docling_json import page_sizes
from chaos_to_model.adapters.page_reader import html_table, read_layout_page, read_region
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.config import ReaderConfig
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.errors import InvalidOutputError, ModelUnavailableError
from chaos_to_model.stages.flatten import page_texts
from tests import corpus
from tests.stub_pages import stub_pages

TABLE = "<table><tr><td>비료</td><td>총량</td></tr><tr><td>퇴비</td><td>2,500</td></tr></table>"


def layout(base_url: str, dpi: int = 144) -> ReaderConfig:
    return ReaderConfig(
        kind="layout", base_url=base_url, model="stub/paddle-layout", license="Apache-2.0", dpi=dpi
    )


def block(label: str, content: str, box: list[int]) -> dict[str, Any]:
    return {"block_label": label, "block_content": content, "block_bbox": box}


def blocks(width: int, height: int) -> list[dict[str, Any]]:
    del height
    return [
        block("paragraph_title", "제1장 일반현황", [144, 144, width - 144, 200]),
        block("text", "무화과는 뽕나무과에 속한다.", [144, 288, width - 144, 360]),
        block("table", TABLE, [144, 432, width - 144, 576]),
        block("table", "EC(dS/m)\n0.8 이하\n20 미만<nl>", [144, 720, 600, 864]),
    ]


def test_a_page_is_sent_at_the_reader_dpi_and_comes_back_in_points(tmp_path: Path) -> None:
    pdf = corpus.born_digital_pdf(tmp_path / "a.pdf", pages=[["one"], ["two"]])
    with stub_pages(blocks) as server:
        conversion = read_layout_page(pdf, MediaType.PDF, 2, layout(server.base_url, dpi=144))
    [(width_px, height_px)] = server.sizes
    assert (width_px, height_px) == (1191, 1684)
    assert conversion.status == "success"
    document = read_document(conversion.document_json)
    [(width_pt, height_pt)] = page_sizes_of(conversion.document_json).values()
    assert (width_pt, height_pt) == pytest.approx((595.28, 841.89), abs=0.5)
    [title] = [element for element in document.elements if element.label == "section_header"]
    assert title.page_no == 2
    assert title.bbox == pytest.approx((72.0, 72.0, width_px / 2 - 72.0, 100.0))


def test_tables_keep_their_structure_and_a_malformed_one_keeps_its_text(tmp_path: Path) -> None:
    pdf = corpus.born_digital_pdf(tmp_path / "a.pdf")
    with stub_pages(blocks) as server:
        conversion = read_layout_page(pdf, MediaType.PDF, 1, layout(server.base_url))
    elements = read_document(conversion.document_json).elements
    [table] = [element for element in elements if element.label == "table"]
    assert table.html is not None
    assert "퇴비" in table.html
    text = page_texts(conversion.document_json)[1]
    assert "무화과는 뽕나무과에 속한다." in text
    assert "0.8 이하" in text, "a table the model wrote as lines is kept as text"


def test_an_image_page_is_sent_as_it_is_and_measured_at_its_own_dpi(tmp_path: Path) -> None:
    png = corpus.png(tmp_path / "scan.png")
    with stub_pages(blocks) as server:
        conversion = read_layout_page(png, MediaType.PNG, 1, layout(server.base_url, dpi=300))
    assert server.sizes == [(1654, 2339)], "the reader's dpi is for rendering PDFs; an image is not resampled"
    [(page, size)] = page_sizes_of(conversion.document_json).items()
    assert (page, size) == (1, pytest.approx((1654 * 0.36, 2339 * 0.36), abs=0.01))


def test_an_unreachable_reader_is_unavailable(tmp_path: Path) -> None:
    pdf = corpus.born_digital_pdf(tmp_path / "a.pdf")
    with pytest.raises(ModelUnavailableError):
        read_layout_page(pdf, MediaType.PDF, 1, layout("http://127.0.0.1:9/v1"))


def test_a_failed_pipeline_is_unusable_output(tmp_path: Path) -> None:
    pdf = corpus.born_digital_pdf(tmp_path / "a.pdf")
    with stub_pages(blocks) as server:
        server.status = 500
        with pytest.raises(InvalidOutputError, match="the pipeline failed"):
            read_layout_page(pdf, MediaType.PDF, 1, layout(server.base_url))


def test_a_page_readers_identity_is_unchanged() -> None:
    reader = ReaderConfig(base_url="http://x/v1", model="m", prompt="OCR:", license="MIT")
    assert reader.identity.model_dump(mode="json") == {
        "model": "m",
        "revision": None,
        "prompt": "OCR:",
        "response_format": "markdown",
        "max_tokens": 4096,
    }
    assert digest_of(layout("http://x/v1").identity) != digest_of(layout("http://x/v1", dpi=300).identity)


def test_a_page_reader_needs_a_prompt() -> None:
    with pytest.raises(ValueError, match="prompt"):
        ReaderConfig(base_url="http://x/v1", model="m", license="MIT")


def png(width: int, height: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_a_layout_reader_reads_regions_beside_its_pages() -> None:
    assert layout("http://127.0.0.1:8002/v1/").regions_url == "http://127.0.0.1:8002/v1/regions"


def test_read_region_posts_the_crop_for_its_task_and_returns_what_was_read() -> None:
    with stub_pages(blocks, regions=lambda task: f"{task}: Month | Apples\nJan | 12") as server:
        content = read_region(layout(server.base_url), png(64, 48), "chart")
    assert content == "chart: Month | Apples\nJan | 12"
    assert (server.tasks, server.sizes) == (["chart"], [(64, 48)])


def test_read_region_failures() -> None:
    with stub_pages(blocks, regions=lambda _: None) as server:
        reader = layout(server.base_url)
        with pytest.raises(InvalidOutputError, match="no content"):
            read_region(reader, png(8, 8), "table")
        server.status = 500
        with pytest.raises(InvalidOutputError, match="the pipeline failed"):
            read_region(reader, png(8, 8), "table")
        server.status = 503
        with pytest.raises(ModelUnavailableError, match="503"):
            read_region(reader, png(8, 8), "table")
    with pytest.raises(ModelUnavailableError):
        read_region(layout("http://127.0.0.1:9/v1"), png(8, 8), "chart")


def test_a_page_reader_from_before_regions_is_unavailable_until_restarted() -> None:
    with stub_pages(blocks) as server, pytest.raises(ModelUnavailableError, match="/v1/regions"):
        read_region(layout(server.base_url), png(8, 8), "chart")


def test_html_table_writes_a_table_as_markdown_and_refuses_other_html() -> None:
    table = "<table><tr><td>Month</td><td>Apples</td></tr><tr><td>Jan</td><td>12</td></tr></table>"
    assert html_table(table) == "| Month | Apples |\n|---|---|\n| Jan | 12 |"
    assert html_table("<p>not a table</p>") is None
    assert html_table("") is None


def page_sizes_of(document_json: str) -> dict[int, tuple[float, float]]:
    return page_sizes(json.dumps(json.loads(document_json)["pages"]))


def test_page_reader_vlm_pid_aborts_immediately_when_vlm_process_dies(tmp_path: Path) -> None:
    from tests.served import free_port  # noqa: PLC0415

    page_reader = Path(__file__).resolve().parents[2] / "sidecar" / "paddle" / "page_reader.py"
    # Spawn a child that exits immediately and stay un-reaped (zombie) to prove zombie detection too
    vlm = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(1)"])
    try:
        time.sleep(0.2)
        began = time.monotonic()
        done = subprocess.run(
            [
                sys.executable,
                str(page_reader),
                "--host",
                "127.0.0.1",
                "--port",
                str(free_port()),
                "--vlm-url",
                f"http://127.0.0.1:{free_port()}/",
                "--model",
                "stub/paddle",
                "--vlm-timeout",
                "900",
                "--vlm-pid",
                str(vlm.pid),
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        elapsed = time.monotonic() - began
    finally:
        vlm.wait()
    assert done.returncode != 0
    assert elapsed < 3.0, f"page_reader hung for {elapsed:.2f}s after VLM exited"
    assert str(vlm.pid) in done.stderr
    assert "exited before answering" in done.stderr
