from collections import defaultdict
from collections.abc import Iterator, Mapping
from typing import ClassVar

from chaos_to_model.adapters.docling import DocElement, PageConfidence, read_document
from chaos_to_model.core.digest import Digest
from chaos_to_model.core.lineage import BBox, BBoxPrecision, SourceRef, Step
from chaos_to_model.core.model import Frozen
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from chaos_to_model.scripts import dominant_script
from chaos_to_model.stages.common import PROCESS_WORKERS, step
from chaos_to_model.store.rows import ElementRow, PageSummary, ParseRow, make_object
from chaos_to_model.store.tables import quote

BODY = "body"
FLATTEN_VERSION = 4


def flatten(document_json: str, *, parse: ParseRow, producer: str, step: Step) -> list[ElementRow]:
    rows: list[ElementRow] = []
    for seq, element in enumerate(read_document(document_json, pictures=True).elements):
        bbox = (
            None
            if element.bbox is None
            else BBox(l=element.bbox[0], t=element.bbox[1], r=element.bbox[2], b=element.bbox[3])
        )
        precision: BBoxPrecision = (
            "none" if element.page_no is None else ("page" if bbox is None else "element")
        )
        source = SourceRef(
            doc_sha256=parse.doc_sha256,
            page=element.page_no,
            bbox=bbox,
            bbox_precision=precision,
            element_ref=element.self_ref,
            char_span=element.char_span,
        )
        rows.append(
            make_object(
                ElementRow,
                producer=producer,
                lineage=parse.lineage.extend(step, sources=(source,)),
                parse_id=parse.id,
                doc_sha256=parse.doc_sha256,
                page_no=element.page_no,
                seq=seq,
                self_ref=element.self_ref,
                parent_ref=element.parent_ref,
                label=element.label,
                content_layer=element.content_layer,
                text=element.text,
                level=element.level,
                html=element.html,
                latex=element.latex,
                bbox=bbox,
                bbox_precision=precision,
                char_span=element.char_span,
                picture_ref=element.picture_ref,
            )
        )
    return rows


def page_texts(document_json: str) -> dict[int, str]:
    return {
        page: "\n".join(element.text for element in elements)
        for page, elements in _body_by_page(document_json)[1].items()
    }


def page_summaries(document_json: str, confidence: Mapping[int, PageConfidence]) -> tuple[PageSummary, ...]:
    pages, body = _body_by_page(document_json)
    summaries: list[PageSummary] = []
    for page in pages:
        elements = body.get(page, [])
        text = "\n".join(element.text for element in elements)
        scores = confidence.get(page, PageConfidence(ocr_score=None, layout_score=None))
        summaries.append(
            PageSummary(
                page_no=page,
                ocr_score=scores.ocr_score,
                layout_score=scores.layout_score,
                has_table=any(element.label == "table" for element in elements),
                has_formula=any(element.label == "formula" for element in elements),
                char_count=sum(not char.isspace() for char in text),
                dominant_script=dominant_script(text),
            )
        )
    return tuple(summaries)


def _body_by_page(document_json: str) -> tuple[list[int], dict[int, list[DocElement]]]:
    view = read_document(document_json)
    body: defaultdict[int, list[DocElement]] = defaultdict(list)
    for element in view.elements:
        if element.content_layer == BODY and element.page_no is not None and element.text:
            body[element.page_no].append(element)
    return sorted(set(view.pages) | set(body)), dict(body)


class FlattenConfig(Frozen): ...


class FlattenStage:
    name: ClassVar[str] = "flatten"
    version: ClassVar[int] = FLATTEN_VERSION
    fingerprint_keys: ClassVar[tuple[str, ...]] = ("docling-core",)
    owns: ClassVar[tuple[str, ...]] = ("elements",)

    def __init__(self) -> None:
        self.config = FlattenConfig()
        self.executor = ExecutorSpec(kind="sandbox", workers=PROCESS_WORKERS)

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        for (parse_id,) in ctx.sql().execute("select id from current_parses order by id").fetchall():
            yield Unit(key=parse_id, inputs={"parse_id": parse_id})

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        [parse] = ctx.tables.rows("parses", ParseRow, filter=f"id = {quote(str(unit.inputs['parse_id']))}")
        rows = flatten(
            parse.docling_json, parse=parse, producer=key, step=step(ctx, self, tool="docling-core")
        )
        return Output(
            rows={"elements": rows},
            heads=[HeadUpdate(entity="elements", key=parse.id, producer=key)],
            pages=len({row.page_no for row in rows if row.page_no is not None}) or None,
            label=parse.route,
        )
