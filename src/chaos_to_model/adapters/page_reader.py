import io
import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import httpx
from PIL import Image, ImageOps

from chaos_to_model.adapters.docling import Conversion, preflight_reader, table_markdown
from chaos_to_model.adapters.geometry import POINTS_PER_INCH
from chaos_to_model.adapters.images import open_image, rgb_of, valid_dpi
from chaos_to_model.adapters.pdfium import render_page
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.config import ReaderConfig
from chaos_to_model.core.errors import InvalidOutputError, ModelUnavailableError, UnitTimeoutError

if TYPE_CHECKING:
    from docling_core.types.doc.common.reference import ProvenanceItem
    from docling_core.types.doc.document import DoclingDocument

_OK = 200
_NOT_FOUND = 404
_SERVER_ERROR = 500

type RegionTask = Literal["chart", "table"]


def read_layout_page(path: Path, media: MediaType, page_no: int, reader: ReaderConfig) -> Conversion:
    from docling.utils.paddleocr_vl_utils import parse_paddleocr_vl_result  # noqa: PLC0415

    preflight_reader(reader)
    image, scale = _page_image(path, media, page_no, reader.dpi)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    started = time.perf_counter()
    payload = _post(reader, buffer.getvalue())
    duration = time.perf_counter() - started
    try:
        document = parse_paddleocr_vl_result(_tables_checked(payload), filename=path.name, page_no=page_no)
    except ValueError as error:
        raise InvalidOutputError(f"reader {reader.model} returned an unusable page: {error}") from error
    _to_frame(document, scale)
    return Conversion(
        status="success",
        errors=(),
        document_json=document.model_dump_json(),
        confidence={},
        duration_s=duration,
    )


def _page_image(
    path: Path, media: MediaType, page_no: int, dpi: int
) -> tuple[Image.Image, tuple[float, float]]:
    if media is MediaType.PDF:
        return render_page(path, page_no, dpi), (POINTS_PER_INCH / dpi, POINTS_PER_INCH / dpi)
    with open_image(path) as image:
        image.seek(page_no - 1)
        dpi_x, dpi_y = valid_dpi(image.info.get("dpi"))
        oriented = ImageOps.exif_transpose(image)
        if oriented.size != image.size:
            dpi_x, dpi_y = dpi_y, dpi_x
        scale = (POINTS_PER_INCH / dpi_x, POINTS_PER_INCH / dpi_y)
        return rgb_of(oriented), scale


def read_region(reader: ReaderConfig, png: bytes, task: RegionTask) -> str:
    response, body = _posted(reader, reader.regions_url, png, what="region", params={"task": task})
    if response.status_code == _NOT_FOUND:
        raise ModelUnavailableError(
            f"reader {reader.model} serves no {reader.regions_url}: "
            "restart its sidecar from a current checkout"
        )
    content = body.get("content")
    if response.status_code != _OK or not isinstance(content, str):
        raise InvalidOutputError(
            f"reader {reader.model} answered {response.status_code} with no content: {response.text[:200]}"
        )
    return content


def html_table(html: str) -> str | None:
    from docling.utils.paddleocr_vl_utils import parse_paddleocr_vl_result  # noqa: PLC0415

    page: dict[str, Any] = {
        "width": 1.0,
        "height": 1.0,
        "model_settings": {},
        "parsing_res_list": [{"block_label": "table", "block_content": html, "block_bbox": [0, 0, 1, 1]}],
    }
    try:
        document = parse_paddleocr_vl_result(page, page_no=1)
    except ValueError:
        return None
    return table_markdown(document.tables[0]) if document.tables else None


def _post(reader: ReaderConfig, png: bytes) -> Mapping[str, Any]:
    response, body = _posted(reader, reader.pages_url, png, what="page")
    if response.status_code != _OK or not isinstance(body.get("res"), dict):
        raise InvalidOutputError(
            f"reader {reader.model} answered {response.status_code}: {response.text[:200]}"
        )
    return body["res"]


def _posted(
    reader: ReaderConfig, url: str, png: bytes, *, what: str, params: Mapping[str, str] | None = None
) -> tuple[httpx.Response, Mapping[str, Any]]:
    try:
        response = httpx.post(
            url,
            params=params,
            content=png,
            headers={"Content-Type": "image/png"},
            timeout=reader.timeout_s,
            trust_env=False,
        )
    except httpx.TimeoutException as error:
        raise UnitTimeoutError(f"reader {reader.model} timed out: {error}") from None
    except httpx.TransportError as error:
        raise ModelUnavailableError(f"reader {reader.model} at {reader.base_url} failed: {error}") from None
    body: Mapping[str, Any] = _json(response)
    if response.status_code == _SERVER_ERROR and "error" in body:
        raise InvalidOutputError(f"reader {reader.model} could not read the {what}: {body['error']}")
    if response.status_code >= _SERVER_ERROR:
        raise ModelUnavailableError(
            f"reader {reader.model} at {reader.base_url} answered {response.status_code}"
        )
    return response, body


def _json(response: httpx.Response) -> Mapping[str, Any]:
    try:
        body = response.json()
    except json.JSONDecodeError:
        return {}
    return cast("dict[str, Any]", body) if isinstance(body, dict) else {}


def _tables_checked(page: Mapping[str, Any]) -> dict[str, Any]:
    blocks = [
        block
        if block.get("block_label") != "table" or _a_table(page, block)
        else {**block, "block_label": "text"}
        for block in page.get("parsing_res_list", [])
    ]
    return {**page, "parsing_res_list": blocks}


def _a_table(page: Mapping[str, Any], block: Mapping[str, Any]) -> bool:
    from docling.utils.paddleocr_vl_utils import parse_paddleocr_vl_result  # noqa: PLC0415

    try:
        parse_paddleocr_vl_result({**page, "parsing_res_list": [block]}, page_no=1)
    except ValueError:
        return False
    return True


def _to_frame(document: "DoclingDocument", scale: tuple[float, float]) -> None:
    from docling_core.types.doc.base import BoundingBox, Size  # noqa: PLC0415

    sx, sy = scale
    for page in document.pages.values():
        page.size = Size(width=page.size.width * sx, height=page.size.height * sy)
    for item, _ in document.iterate_items(with_groups=False, traverse_pictures=True):
        provenance: list[ProvenanceItem] = getattr(item, "prov", [])
        for prov in provenance:
            box = prov.bbox
            prov.bbox = BoundingBox(
                l=box.l * sx, t=box.t * sy, r=box.r * sx, b=box.b * sy, coord_origin=box.coord_origin
            )
