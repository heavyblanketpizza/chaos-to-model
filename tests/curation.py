from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from docling_core.types.doc.base import BoundingBox, CoordOrigin, Size
from docling_core.types.doc.common.content_layer import ContentLayer
from docling_core.types.doc.common.reference import ProvenanceItem
from docling_core.types.doc.document import DoclingDocument
from docling_core.types.doc.labels import DocItemLabel

from chaos_to_model.config import WorkspaceConfig
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.lineage import Lineage, SourceRef, Step
from chaos_to_model.core.rights import AcquisitionMethod, Rights, RightsStatus
from chaos_to_model.pipeline.runner import RunReport
from chaos_to_model.stages.flatten import FlattenStage
from chaos_to_model.stages.order import build_stages
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import (
    DocumentRow,
    HeadRow,
    PageFeatures,
    PageRange,
    PageRow,
    PageSummary,
    ParseRow,
    RightsRow,
    Triage,
    make_event,
    make_object,
    utcnow,
)
from chaos_to_model.store.tables import TableStore
from tests.pipeline.helpers import inline, run

type Item = str | tuple[str, str]


@dataclass(frozen=True, slots=True)
class Seed:
    document: str
    media_type: str = "html"
    original: bytes | None = None
    route: str = "native"
    rotations: Mapping[int, int] = field(default_factory=dict[int, int])
    page_count: int | None = None
    image_ratio: Mapping[int, float] = field(default_factory=dict[int, float])
    summaries: tuple[PageSummary, ...] = ()


def native(*items: Item) -> str:
    document = DoclingDocument(name="seed")
    for item in items:
        kind, text = ("text", item) if isinstance(item, str) else item
        if kind.startswith("h") and kind[1:].isdigit():
            document.add_heading(text=text, level=int(kind[1:]))
        elif kind == "title":
            document.add_title(text=text)
        elif kind == "code":
            document.add_code(text=text)
        elif kind == "picture":
            document.add_picture()
        elif kind == "furniture":
            document.add_text(label=DocItemLabel.PAGE_HEADER, text=text, content_layer=ContentLayer.FURNITURE)
        else:
            document.add_text(label=DocItemLabel.TEXT, text=text)
    return document.model_dump_json()


def paginated(*pages: Sequence[Item]) -> str:
    document = DoclingDocument(name="seed")
    width, height = 595.0, 842.0
    for number, items in enumerate(pages, start=1):
        document.add_page(page_no=number, size=Size(width=width, height=height))
        for line, item in enumerate(items):
            kind, text = ("text", item) if isinstance(item, str) else item
            top = height - 72.0 - 24.0 * line
            box = BoundingBox(
                l=72.0, t=top, r=width - 72.0, b=top - 14.0, coord_origin=CoordOrigin.BOTTOMLEFT
            )
            prov = ProvenanceItem(page_no=number, bbox=box, charspan=(0, len(text)))
            if kind.startswith("h") and kind[1:].isdigit():
                document.add_heading(text=text, level=int(kind[1:]), prov=prov)
            else:
                document.add_text(label=DocItemLabel.TEXT, text=text, prov=prov)
    return document.model_dump_json()


_SEED_STEP = Step(op="ingest", op_version=1, tool="seed@0", model=None, config_sha256="0" * 64, run_id="seed")


def seed_workspace(
    root: Path, seeds: Mapping[str, Seed], *, config: WorkspaceConfig | None = None
) -> dict[str, str]:
    tables = TableStore(root)
    tables.create_all()
    inbox = root / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    names: dict[str, str] = {}
    documents: list[DocumentRow] = []
    rights: list[RightsRow] = []
    parses: list[ParseRow] = []
    page_rows: list[PageRow] = []
    heads: list[HeadRow] = []
    for name, seed in seeds.items():
        path = inbox / name
        path.write_bytes(seed.original if seed.original is not None else seed.document.encode())
        doc = ObjectStore(root).put(path)
        names[name] = doc
        document_producer = digest_of({"seed": "document", "doc": doc})
        documents.append(
            make_object(
                DocumentRow,
                producer=document_producer,
                lineage=_lineage(doc),
                doc_sha256=doc,
                media_type=seed.media_type,
                size=path.stat().st_size,
                triage=Triage(verdict="accepted", reason=None, detail=None),
                page_count=seed.page_count,
                pdf_permissions=None,
            )
        )
        rights.append(
            make_event(
                RightsRow,
                id=digest_of({"kind": "rights.initial", "doc_sha256": doc}),
                doc_sha256=doc,
                **Rights(status=RightsStatus.UNKNOWN).model_dump(),
                asserted_by="seed",
                asserted_at=utcnow(),
            )
        )
        parses.append(_parse(doc, seed.document, route=seed.route, summaries=seed.summaries))
        heads += [_head("document", doc, document_producer), _head("parse", doc, parses[-1].producer)]
        if seed.route != "native":
            pages_producer = digest_of({"seed": "pages", "doc": doc})
            page_rows.extend(_pages(doc, seed, pages_producer))
            heads.append(_head("pages", doc, pages_producer))
    tables.insert_if_absent("documents", documents)
    tables.insert_if_absent("rights", rights)
    tables.insert_if_absent("parses", parses)
    tables.insert_if_absent("pages", page_rows)
    tables.upsert_heads(heads)
    report = run(root, inline(FlattenStage()), config=config)
    assert report.exit_code == 0, report
    return names


def _lineage(doc: str) -> Lineage:
    return Lineage(sources=(SourceRef(doc_sha256=doc),), steps=(_SEED_STEP,))


def _head(entity: str, doc: str, producer: str) -> HeadRow:
    return HeadRow(entity=entity, key=doc, producer=producer, run_id="seed", updated_at=utcnow())


def _pages(doc: str, seed: Seed, producer: str) -> list[PageRow]:
    route = "force_ocr" if seed.route == "standard_force_ocr" else "standard"
    nothing = PageFeatures(
        char_count=0,
        text_area_ratio=0.0,
        image_area_ratio=0.0,
        image_count=0,
        replacement_char_ratio=0.0,
        script_hist=(),
        invisible_chars=0,
        offpage_chars=0,
        tiny_font_chars=0,
    )
    return [
        make_object(
            PageRow,
            producer=producer,
            lineage=_lineage(doc),
            doc_sha256=doc,
            page_no=int(number),
            width_pt=page.size.width,
            height_pt=page.size.height,
            rotation=seed.rotations.get(int(number), 0),
            features=nothing.model_copy(update={"image_area_ratio": seed.image_ratio.get(int(number), 0.0)}),
            flags=(),
            route=route,
            route_reason="seed",
        )
        for number, page in DoclingDocument.model_validate_json(seed.document).pages.items()
    ]


def reparse(
    root: Path, doc: str, document: str, *, config: WorkspaceConfig | None = None, route: str = "native"
) -> None:
    parse = _parse(doc, document, route=route)
    tables = TableStore(root)
    tables.insert_if_absent("parses", [parse])
    tables.upsert_heads([_head("parse", doc, parse.producer)])
    report = run(root, inline(FlattenStage()), config=config)
    assert report.exit_code == 0, report


def _parse(doc: str, document: str, *, route: str, summaries: tuple[PageSummary, ...] = ()) -> ParseRow:
    pages = DoclingDocument.model_validate_json(document).pages
    forced = route == "standard_force_ocr" and pages
    return make_object(
        ParseRow,
        producer=digest_of({"seed": "parse", "doc": doc, "document": document}),
        lineage=_lineage(doc).extend(_SEED_STEP.model_copy(update={"op": "parse"})),
        doc_sha256=doc,
        route=route,
        reader=None,
        page_range=PageRange(first=min(pages), last=max(pages)) if forced else None,
        status="success",
        errors=(),
        docling_json=document,
        page_summaries=summaries,
        duration_s=0.0,
    )


def assert_rights(root: Path, doc: str, status: RightsStatus, license_id: str | None = None) -> None:
    bought = status is RightsStatus.PUBLIC_DOMAIN
    rights = Rights(
        status=status,
        license=license_id,
        acquisition="bought" if bought else None,
        evidence="checked by a test",
        acquisition_method=AcquisitionMethod.PURCHASE if bought else None,
    )
    row = make_event(
        RightsRow, doc_sha256=doc, **rights.model_dump(), asserted_by="test", asserted_at=utcnow()
    )
    TableStore(root).insert_if_absent("rights", [row])


def curate(root: Path, config: WorkspaceConfig) -> RunReport:
    stages = build_stages(config)
    start = [stage.name for stage in stages].index("compose")
    return run(root, *(inline(stage) for stage in stages[start:]), config=config)
