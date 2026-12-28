from collections.abc import Callable, Iterable, Iterator
from functools import partial
from pathlib import Path
from typing import ClassVar, Protocol, cast

from chaos_to_model.adapters.docling import Conversion, ensure_models, shared_adapter
from chaos_to_model.adapters.engine import OCR
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.config import ParseConfig
from chaos_to_model.core.digest import Digest, JSONValue
from chaos_to_model.core.lineage import SourceRef
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from chaos_to_model.stages.common import document_lineage, step
from chaos_to_model.stages.flatten import page_summaries
from chaos_to_model.stages.screen import effective_route
from chaos_to_model.store.rows import PageRange, ParseRow, make_object
from chaos_to_model.store.tables import quote

type Routes = list[tuple[int, str]]


class DocumentConverter(Protocol):
    def convert(
        self,
        path: Path,
        media: MediaType,
        *,
        page_range: tuple[int, int] | None,
        full_page_ocr: bool,
    ) -> Conversion: ...


def contiguous_runs(pages: Iterable[int]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    for page in sorted(set(pages)):
        if runs and runs[-1][1] == page - 1:
            runs[-1] = (runs[-1][0], page)
        else:
            runs.append((page, page))
    return runs


class ParseStage:
    name: ClassVar[str] = "parse"
    version: ClassVar[int] = 2
    fingerprint_keys: ClassVar[tuple[str, ...]] = (
        "docling",
        "docling-core",
        "docling-ibm-models",
        "docling-parse",
        *OCR.binding,
        *OCR.keys,
    )
    owns: ClassVar[tuple[str, ...]] = ("parse",)

    def __init__(
        self, config: ParseConfig, adapter_factory: Callable[[], DocumentConverter] | None = None
    ) -> None:
        self.config = config
        self.executor = ExecutorSpec(kind="sandbox", prepare=ensure_models)
        self._factory = adapter_factory or partial(shared_adapter, config)

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        connection = ctx.sql()
        routes: dict[str, Routes] = {}
        for doc, page_no, route, flags, verdict in connection.execute(
            "select p.doc_sha256, p.page_no, p.route, p.flags, s.verdict from current_pages p "
            "left join current_screens s on s.doc_sha256 = p.doc_sha256 and s.page_no = p.page_no "
            "order by p.doc_sha256, p.page_no"
        ).fetchall():
            routes.setdefault(doc, []).append((page_no, effective_route(route, verdict, flags)))
        for doc, media in connection.execute(
            "select doc_sha256, media_type from current_documents "
            "where triage.verdict = 'accepted' order by doc_sha256"
        ).fetchall():
            if MediaType(media).paginated and doc not in routes:
                continue
            pages: list[JSONValue] = [[page, route] for page, route in routes.get(doc, [])]
            yield Unit(key=doc, inputs={"doc_sha256": doc, "media_type": media, "routes": pages})

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        doc = str(unit.inputs["doc_sha256"])
        media = MediaType(str(unit.inputs["media_type"]))
        routes = cast("Routes", unit.inputs["routes"])
        rows = ctx.tables.rows("parses", ParseRow, filter=f"producer = {quote(key)}")
        if not rows:
            path = ctx.objects.path_of(doc)
            adapter = self._factory()
            source = SourceRef(doc_sha256=doc)
            lineage = document_lineage(ctx, doc).extend(step(ctx, self, tool="docling"), sources=(source,))
            whole = not media.paginated or any(route != "force_ocr" for _, route in routes)
            forced = contiguous_runs(page for page, route in routes if route == "force_ocr")
            for span in [None, *forced] if whole else forced:
                conversion = adapter.convert(path, media, page_range=span, full_page_ocr=span is not None)
                route = "standard_force_ocr" if span else "standard" if media.paginated else "native"
                rows.append(
                    make_object(
                        ParseRow,
                        producer=key,
                        lineage=lineage,
                        doc_sha256=doc,
                        route=route,
                        reader=None,
                        page_range=None if span is None else PageRange(first=span[0], last=span[1]),
                        status=conversion.status,
                        errors=conversion.errors,
                        docling_json=conversion.document_json,
                        page_summaries=page_summaries(conversion.document_json, conversion.confidence)
                        if route != "native"
                        else (),
                        duration_s=round(conversion.duration_s, 3),
                    )
                )
        return Output(
            rows={"parses": rows},
            heads=[HeadUpdate(entity="parse", key=doc, producer=key)],
            pages=len(routes) or None,
            label=media.value,
        )
