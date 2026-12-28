import base64
import io
import logging
import math
import re
import tempfile
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import httpx
from pydantic import AnyUrl

from chaos_to_model.adapters.docling_json import OCR_SCALE, VLM_SCALE
from chaos_to_model.adapters.generator import probe_model
from chaos_to_model.adapters.images import has_turned_frame
from chaos_to_model.adapters.ocr import ensure_models as ensure_ocr_models
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.config import ParseConfig, ReaderConfig
from chaos_to_model.core.errors import (
    InvalidOutputError,
    ModelUnavailableError,
    ParseError,
    UnitError,
    UnitTimeoutError,
)

if TYPE_CHECKING:
    from docling.datamodel.base_models import DocumentStream
    from docling.datamodel.document import ConversionResult
    from docling.document_converter import DocumentConverter
    from docling_core.types.doc.common.reference import ProvenanceItem
    from docling_core.types.doc.document import DoclingDocument
    from docling_core.types.doc.items.node import DocItem
    from docling_core.types.doc.items.picture.picture import PictureItem
    from docling_core.types.doc.items.table.table import TableItem

_EXTENSIONS: dict[MediaType, str] = {
    MediaType.PDF: "pdf",
    MediaType.EPUB: "epub",
    MediaType.DOCX: "docx",
    MediaType.PPTX: "pptx",
    MediaType.XLSX: "xlsx",
    MediaType.ODT: "odt",
    MediaType.ODP: "odp",
    MediaType.ODS: "ods",
    MediaType.HTML: "html",
    MediaType.MARKDOWN: "md",
    MediaType.TEXT: "md",
    MediaType.LATEX: "tex",
    MediaType.PNG: "png",
    MediaType.JPEG: "jpg",
    MediaType.TIFF: "tiff",
    MediaType.WEBP: "webp",
}
_PREFLIGHT_TIMEOUT_S = 5.0
_CUT_SHORT = {
    "docling.backend.latex.context": ("LaTeX macro expansion limit reached",),
    "docling.backend.latex.backend": ("Using fallback text extraction", "raw text fallback"),
    "docling.backend.opendocument_backend": ("repeated cells were not converted",),
}
_SERVER_ERROR = 500
_SERVER_FAILURE = re.compile(r"\bHTTP 5\d\d\b")


@dataclass(frozen=True, slots=True)
class DocElement:
    self_ref: str
    parent_ref: str | None
    label: str
    content_layer: str
    text: str
    level: int | None
    html: str | None
    latex: str | None
    page_no: int | None
    bbox: tuple[float, float, float, float] | None
    char_span: tuple[int, int] | None
    picture_ref: str | None


@dataclass(frozen=True, slots=True)
class DocView:
    pages: tuple[int, ...]
    elements: tuple[DocElement, ...]


def read_document(document_json: str, *, pictures: bool = False) -> DocView:
    from docling_core.types.doc.common.content_layer import ContentLayer  # noqa: PLC0415
    from docling_core.types.doc.document import DoclingDocument  # noqa: PLC0415
    from docling_core.types.doc.items.node import DocItem  # noqa: PLC0415
    from docling_core.types.doc.items.picture.picture import PictureItem  # noqa: PLC0415

    document = DoclingDocument.model_validate_json(document_json)
    heights = {number: page.size.height for number, page in document.pages.items()}
    elements: list[DocElement] = []
    read: set[str] = set()
    for item, _ in document.iterate_items(
        with_groups=False, traverse_pictures=pictures, included_content_layers=set(ContentLayer)
    ):
        if not isinstance(item, DocItem) or item.self_ref in read:
            continue
        read.add(item.self_ref)
        elements.extend(_elements(item, document, heights))
        if isinstance(item, PictureItem):
            for caption in (ref.resolve(document) for ref in item.captions):
                if isinstance(caption, DocItem) and caption.self_ref not in read:
                    read.add(caption.self_ref)
                    elements.extend(_elements(caption, document, heights, captions=item.self_ref))
    return DocView(pages=tuple(sorted(heights)), elements=tuple(elements))


def _picture_of(item: "DocItem", document: "DoclingDocument") -> str | None:
    from docling_core.types.doc.items.picture.picture import PictureItem  # noqa: PLC0415

    parent = item.parent
    while parent is not None:
        node = parent.resolve(document)
        if isinstance(node, PictureItem):
            return node.self_ref
        parent = node.parent
    return None


def _elements(
    item: "DocItem", document: "DoclingDocument", heights: Mapping[int, float], *, captions: str | None = None
) -> list[DocElement]:
    from docling_core.types.doc.items.text import SectionHeaderItem, TextItem  # noqa: PLC0415

    text, html, latex = _content(item, document)
    template = DocElement(
        self_ref=item.self_ref,
        parent_ref=item.parent.cref if item.parent is not None else None,
        label=item.label.value,
        content_layer=item.content_layer.value,
        text=text,
        level=item.level if isinstance(item, SectionHeaderItem) else None,
        html=html,
        latex=latex,
        page_no=None,
        bbox=None,
        char_span=None,
        picture_ref=captions or _picture_of(item, document),
    )
    if not item.prov:
        return [template]
    split = len(item.prov) > 1 and isinstance(item, TextItem)
    elements: list[DocElement] = []
    for prov in item.prov:
        start, end = prov.charspan
        span = (start, end) if end > start else None
        elements.append(
            replace(
                template,
                text=text[start:end] if split and span is not None else text,
                page_no=prov.page_no,
                bbox=_bbox(prov, heights),
                char_span=span,
            )
        )
    return elements


def _content(item: "DocItem", document: "DoclingDocument") -> tuple[str, str | None, str | None]:
    from docling_core.types.doc.items.picture.picture import PictureItem  # noqa: PLC0415
    from docling_core.types.doc.items.table.table import TableItem  # noqa: PLC0415
    from docling_core.types.doc.items.text import TextItem  # noqa: PLC0415
    from docling_core.types.doc.labels import DocItemLabel  # noqa: PLC0415

    if isinstance(item, TableItem):
        return table_markdown(item), item.export_to_html(doc=document), None
    if isinstance(item, PictureItem):
        return item.caption_text(document), None, None
    text = item.text if isinstance(item, TextItem) else ""
    return text, None, text if item.label is DocItemLabel.FORMULA else None


def table_markdown(item: "TableItem") -> str:
    data = item.data
    grid = [[""] * data.num_cols for _ in range(data.num_rows)]
    for cell in data.table_cells:
        if 0 <= cell.start_row_offset_idx < data.num_rows and 0 <= cell.start_col_offset_idx < data.num_cols:
            text = " ".join(cell.text.split()).replace("|", "\\|")
            grid[cell.start_row_offset_idx][cell.start_col_offset_idx] = text
    lines = [f"| {' | '.join(row)} |" for row in grid]
    if lines:
        lines.insert(1, "|" + "|".join(["---"] * data.num_cols) + "|")
    return "\n".join(lines)


def _bbox(prov: "ProvenanceItem", heights: Mapping[int, float]) -> tuple[float, float, float, float] | None:
    box = prov.bbox
    if box.width <= 0 or box.height <= 0 or prov.page_no not in heights:
        return None
    top_left = box.to_top_left_origin(heights[prov.page_no])
    return (top_left.l, top_left.t, top_left.r, top_left.b)


@dataclass(frozen=True, slots=True)
class PageConfidence:
    ocr_score: float | None
    layout_score: float | None


@dataclass(frozen=True, slots=True)
class Conversion:
    status: Literal["success", "partial_success"]
    errors: tuple[str, ...]
    document_json: str
    confidence: Mapping[int, PageConfidence]
    duration_s: float


class DoclingAdapter:
    def __init__(self, config: ParseConfig) -> None:
        from chaos_to_model.adapters.docling_ocr import register_engines  # noqa: PLC0415

        register_engines()
        self._config = config
        self._standard: dict[bool, Any] = {}
        self._vlm: dict[ReaderConfig, Any] = {}

    def convert(
        self, path: Path, media: MediaType, *, page_range: tuple[int, int] | None, full_page_ocr: bool
    ) -> Conversion:
        converter = self._standard.get(full_page_ocr) or self._standard.setdefault(
            full_page_ocr, self._standard_converter(full_page_ocr=full_page_ocr)
        )
        with cut_short() as cut:
            result, duration = _run(converter, path, media, page_range)
        conversion = _conversion(result, duration, ParseError, cut)
        if any("timeout" in error.lower() for error in _errors(result)):
            raise ParseError(
                f"stopped at [parse] document_timeout_s ({self._config.document_timeout_s:g} s) with pages "
                f"unread; raise it to read them: {'; '.join(conversion.errors)}"
            )
        return conversion

    def convert_vlm(self, path: Path, media: MediaType, page_no: int, reader: ReaderConfig) -> Conversion:
        preflight_reader(reader)
        converter = self._vlm.get(reader) or self._vlm.setdefault(reader, _vlm_converter(reader))
        result, duration = _run(converter, path, media, (page_no, page_no))
        return _conversion(result, duration, partial(_vlm_failure, reader))

    def _standard_converter(self, *, full_page_ocr: bool) -> "DocumentConverter":
        from docling.datamodel.accelerator_options import AcceleratorOptions  # noqa: PLC0415
        from docling.datamodel.base_models import InputFormat  # noqa: PLC0415
        from docling.datamodel.pipeline_options import PdfPipelineOptions  # noqa: PLC0415
        from docling.document_converter import (  # noqa: PLC0415
            DocumentConverter,
            ImageFormatOption,
            PdfFormatOption,
        )

        from chaos_to_model.adapters.docling_ocr import ocr_options  # noqa: PLC0415

        options = PdfPipelineOptions(
            do_ocr=True,
            ocr_options=ocr_options(self._config.ocr_languages, full_page=full_page_ocr, scale=OCR_SCALE),
            document_timeout=self._config.document_timeout_s,
            accelerator_options=AcceleratorOptions(device=self._config.device),
        )
        return DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=options),
                InputFormat.IMAGE: ImageFormatOption(pipeline_options=options),
            }
        )


@dataclass(frozen=True, slots=True)
class EmbeddedPicture:
    self_ref: str
    caption: str
    image_bytes: bytes | None
    mime_type: str | None
    tabular_chart_md: str | None


def extract_embedded_pictures(document_json: str) -> tuple[EmbeddedPicture, ...]:
    from docling_core.types.doc.document import DoclingDocument  # noqa: PLC0415

    document = DoclingDocument.model_validate_json(document_json)
    found: list[EmbeddedPicture] = []
    for item in document.pictures:
        image_bytes, mime = _decode_image_ref(item)
        chart_md = _tabular_chart_markdown(item)
        if image_bytes is None and chart_md is None:
            continue
        found.append(
            EmbeddedPicture(
                self_ref=item.self_ref,
                caption=item.caption_text(document),
                image_bytes=image_bytes,
                mime_type=mime,
                tabular_chart_md=chart_md,
            )
        )
    return tuple(found)


def _decode_image_ref(item: "PictureItem") -> tuple[bytes | None, str | None]:
    image = item.image
    if image is None:
        return None, None
    uri = str(image.uri)
    if not uri.startswith("data:") or ";base64," not in uri:
        return None, None
    header, _, encoded = uri.partition(";base64,")
    mime = header[len("data:") :].strip() or "image/png"
    try:
        return base64.b64decode(encoded), mime
    except ValueError:
        return None, None


def _tabular_chart_markdown(item: "PictureItem") -> str | None:
    meta = getattr(item, "meta", None)
    chart = getattr(meta, "tabular_chart", None) if meta is not None else None
    chart_data = getattr(chart, "chart_data", None) if chart is not None else None
    if chart_data is None:
        return None
    rows = getattr(chart_data, "num_rows", 0)
    cols = getattr(chart_data, "num_cols", 0)
    cells = getattr(chart_data, "table_cells", ())
    if not rows or not cols or not cells:
        return None
    grid = [[""] * cols for _ in range(rows)]
    for cell in cells:
        r = getattr(cell, "start_row_offset_idx", -1)
        c = getattr(cell, "start_col_offset_idx", -1)
        if 0 <= r < rows and 0 <= c < cols:
            grid[r][c] = " ".join(str(getattr(cell, "text", "")).split()).replace("|", "\\|")
    lines = [f"| {' | '.join(row)} |" for row in grid]
    if lines:
        lines.insert(1, "|" + "|".join(["---"] * cols) + "|")
    return "\n".join(lines)


def _vlm_converter(reader: ReaderConfig) -> "DocumentConverter":
    from docling.datamodel.base_models import InputFormat  # noqa: PLC0415
    from docling.datamodel.pipeline_options import VlmPipelineOptions  # noqa: PLC0415
    from docling.datamodel.pipeline_options_vlm_model import ApiVlmOptions, ResponseFormat  # noqa: PLC0415
    from docling.document_converter import (  # noqa: PLC0415
        DocumentConverter,
        ImageFormatOption,
        PdfFormatOption,
    )
    from docling.pipeline.vlm_pipeline import VlmPipeline  # noqa: PLC0415

    fmt = ResponseFormat.DOCTAGS if reader.response_format == "doctags" else ResponseFormat.MARKDOWN
    options = VlmPipelineOptions(
        vlm_options=ApiVlmOptions(
            url=AnyUrl(reader.chat_completions_url),
            params={"model": reader.model, "max_tokens": reader.max_tokens},
            prompt=reader.prompt,
            timeout=reader.timeout_s,
            scale=VLM_SCALE,
            temperature=0.0,
            response_format=fmt,
        ),
        enable_remote_services=True,
    )
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_cls=VlmPipeline, pipeline_options=options),
            InputFormat.IMAGE: ImageFormatOption(pipeline_cls=VlmPipeline, pipeline_options=options),
        }
    )


def _run(
    converter: "DocumentConverter", path: Path, media: MediaType, page_range: tuple[int, int] | None
) -> "tuple[ConversionResult, float]":
    from docling.datamodel.settings import DEFAULT_PAGE_RANGE  # noqa: PLC0415

    with tempfile.TemporaryDirectory(prefix="c2m-") as directory:
        source = _source(path, media, Path(directory))
        started = time.perf_counter()
        result = converter.convert(source, raises_on_error=False, page_range=page_range or DEFAULT_PAGE_RANGE)
        return result, time.perf_counter() - started


def _source(path: Path, media: MediaType, directory: Path) -> "Path | DocumentStream":
    name = f"{path.name}.{_EXTENSIONS[media]}"
    if media is MediaType.TIFF and has_turned_frame(path):
        from docling.datamodel.base_models import DocumentStream  # noqa: PLC0415

        return DocumentStream(name=name, stream=io.BytesIO(path.read_bytes()))
    link = directory / name
    link.symlink_to(path)
    return link


class CutShort(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
        except (TypeError, ValueError, KeyError):
            self.handleError(record)
            return
        if any(marker in message for marker in _CUT_SHORT.get(record.name, ())):
            self.messages.append(message)


@contextmanager
def cut_short() -> Generator[list[str]]:
    handler = CutShort()
    loggers = [logging.getLogger(name) for name in _CUT_SHORT]
    for logger in loggers:
        logger.addHandler(handler)
    try:
        yield handler.messages
    finally:
        for logger in loggers:
            logger.removeHandler(handler)


def _conversion(
    result: "ConversionResult",
    duration: float,
    failure: Callable[[str], UnitError],
    cut: Sequence[str] = (),
) -> Conversion:
    from docling.datamodel.base_models import ConversionStatus  # noqa: PLC0415

    errors = (*_errors(result), *(f"cut short: {message}" for message in cut))
    if result.status not in {ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS}:
        raise failure("; ".join(errors) or f"conversion ended with status {result.status.value}")
    confidence = {
        number: PageConfidence(ocr_score=_finite(scores.ocr_score), layout_score=_finite(scores.layout_score))
        for number, scores in result.confidence.pages.items()
    }
    return Conversion(
        status="success" if result.status is ConversionStatus.SUCCESS and not cut else "partial_success",
        errors=errors,
        document_json=result.document.model_dump_json(),
        confidence=confidence,
        duration_s=duration,
    )


def _errors(result: "ConversionResult") -> tuple[str, ...]:
    return tuple(f"{error.component_type}: {error.error_message}" for error in result.errors)


def _vlm_failure(reader: ReaderConfig, message: str) -> UnitError:
    lowered = message.lower()
    if "timed out" in lowered or "timeout" in lowered:
        return UnitTimeoutError(f"reader {reader.model} timed out: {message}")
    if "connect" in lowered or _SERVER_FAILURE.search(message):
        return ModelUnavailableError(f"reader {reader.model} at {reader.base_url} failed: {message}")
    return InvalidOutputError(f"reader {reader.model} returned unusable output: {message}")


def preflight_reader(reader: ReaderConfig) -> None:
    try:
        response = httpx.get(
            f"{reader.base_url.rstrip('/')}/models", timeout=_PREFLIGHT_TIMEOUT_S, trust_env=False
        )
    except httpx.TransportError as error:
        raise ModelUnavailableError(
            f"reader {reader.model} at {reader.base_url} is unreachable: {error}"
        ) from None
    if response.status_code >= _SERVER_ERROR:
        raise ModelUnavailableError(
            f"reader {reader.model} at {reader.base_url} answered {response.status_code}"
        )


def _finite(score: float) -> float | None:
    return None if math.isnan(score) else float(score)


def probe_reader(reader: ReaderConfig) -> tuple[bool, str]:
    return probe_model(reader.base_url, reader.model)


def mps_available() -> bool:
    import torch  # noqa: PLC0415

    return bool(torch.backends.mps.is_available())


_SHARED: dict[ParseConfig, DoclingAdapter] = {}


def shared_adapter(config: ParseConfig) -> DoclingAdapter:
    return _SHARED.get(config) or _SHARED.setdefault(config, DoclingAdapter(config))


def model_cache_dirs() -> tuple[Path, ...]:
    from docling.datamodel.settings import settings  # noqa: PLC0415
    from huggingface_hub import constants  # noqa: PLC0415

    artifacts = () if settings.artifacts_path is None else (Path(settings.artifacts_path),)
    return (Path(constants.HF_HOME), Path(settings.cache_dir), *artifacts)


def ensure_models() -> None:
    from docling.datamodel.pipeline_options import LayoutOptions, PdfPipelineOptions  # noqa: PLC0415
    from docling.models.stages.table_structure.table_structure_model import (  # noqa: PLC0415
        TableStructureModel,
    )
    from docling.models.utils.hf_model_download import download_hf_model  # noqa: PLC0415

    layout_options = PdfPipelineOptions().layout_options
    if isinstance(layout_options, LayoutOptions):
        spec = layout_options.model_spec
        download_hf_model(repo_id=spec.repo_id, revision=spec.revision)
    TableStructureModel.download_models()
    ensure_ocr_models()
