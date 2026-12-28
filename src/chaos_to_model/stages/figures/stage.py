import json
import time
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, cast

import duckdb

from chaos_to_model.adapters.describer import FigureRequest, describe
from chaos_to_model.adapters.docling import read_document
from chaos_to_model.adapters.docling_json import page_sizes
from chaos_to_model.adapters.epub_images import epub_crop, epub_images
from chaos_to_model.adapters.figure_images import Box, Crop, cut_figure, page_figure
from chaos_to_model.adapters.generator import ChatReply
from chaos_to_model.adapters.language import identify
from chaos_to_model.adapters.page_reader import RegionTask, html_table, read_region
from chaos_to_model.adapters.serving import Servable
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.config import UNPINNED, CompletionIdentity, FiguresConfig, ReaderConfig, ReaderIdentity
from chaos_to_model.core.curation import FigureKind
from chaos_to_model.core.digest import Digest, JSONValue, digest_of
from chaos_to_model.core.errors import InvalidOutputError
from chaos_to_model.core.lineage import BBox, Lineage, SourceRef
from chaos_to_model.core.model import Frozen
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from chaos_to_model.stages.common import page_lineage, serving, step
from chaos_to_model.stages.figures.data import chart_table
from chaos_to_model.stages.figures.prompt import (
    PROMPT_VERSION,
    REPLY_SCHEMA,
    SYSTEM,
    parse_reply,
    request_text,
    without_printed,
)
from chaos_to_model.store.rows import FigureReplyRow, FigureRow, make_object
from chaos_to_model.store.tables import quote
from chaos_to_model.text import match_key

_PAGE = "page:"
_PAGE_IMAGE = 0.5
_DOCLING_ROUTES = ("standard", "standard_force_ocr")
_TASKS: Mapping[FigureKind, RegionTask] = {FigureKind.CHART: "chart", FigureKind.TABLE: "table"}
_PAGE_TEXT = frozenset({FigureKind.PHOTOGRAPH, FigureKind.ILLUSTRATION})
_SAMPLE_ELEMENTS, _SAMPLE_CHARS = 40, 2000
_CONFIDENT = 0.5
_RECENT = 256

_PICTURES = """
select e.doc_sha256, d.media_type, e.parse_id, p.route, e.self_ref, e.page_no, e.bbox, e.text
from resolved_elements e
join current_documents d using (doc_sha256)
join current_parses p on p.id = e.parse_id
where e.label = 'picture' and e.content_layer = 'body' and e.picture_ref is null
order by e.doc_sha256, coalesce(e.page_no, 0), e.seq
"""
_PICTURE_COUNTS = "select parse_id, count(*) from resolved_elements where label = 'picture' group by 1"
_PRINTED = """
select parse_id, picture_ref, text from resolved_elements
where picture_ref is not null and label <> 'caption' and content_layer = 'body' and text <> ''
order by parse_id, seq
"""
_PAGES = """
select pg.doc_sha256, d.media_type, s.parse_id, p.route, pg.page_no
from current_pages pg
join current_documents d using (doc_sha256)
join page_selection s on s.doc_sha256 = pg.doc_sha256 and s.page_no = pg.page_no
join current_parses p on p.id = s.parse_id
where pg.features.image_area_ratio >= ? and list_contains(?, p.route)
order by pg.doc_sha256, pg.page_no
"""
_PAGE_ELEMENTS = """
select doc_sha256, parse_id, page_no, bbox, label, content_layer, text from resolved_elements
where list_contains(?, doc_sha256) and page_no is not null
order by doc_sha256, page_no, seq
"""
_PDF_SIZES = """
select p.id, pg.page_no, pg.width_pt, pg.height_pt
from current_parses p join current_pages pg using (doc_sha256)
where list_contains(?, p.id)
"""
_IMAGE_SIZES = (
    "select id, json_extract(docling_json, '$.pages') from current_parses where list_contains(?, id)"
)
_SAMPLES = """
select doc_sha256, text from resolved_elements
where list_contains(?, doc_sha256) and content_layer = 'body'
  and label in ('text', 'paragraph', 'list_item', 'section_header', 'title', 'caption') and text <> ''
qualify row_number() over (
  partition by doc_sha256 order by picture_ref is not null, coalesce(page_no, 0), seq
) <= ?
"""
_LINEAGE = "select lineage from resolved_elements where parse_id = ? and self_ref = ? order by seq limit 1"
_PARSE = "select docling_json from current_parses where id = ?"


class FiguresPlan(Frozen):
    dpi: int
    min_share: float
    min_pixels: int
    max_side: int
    page_ink: float
    describer: CompletionIdentity
    max_tokens: int
    reader: ReaderIdentity | None


def layout_box(document_json: str, self_ref: str) -> tuple[Box, float] | None:
    sizes = page_sizes(json.dumps(json.loads(document_json).get("pages", {})))
    for element in read_document(document_json).elements:
        if element.self_ref == self_ref and element.bbox is not None and element.page_no in sizes:
            width, height = sizes[element.page_no]
            left, top, right, bottom = element.bbox
            return element.bbox, (right - left) * (bottom - top) / (width * height)
    return None


class FigureStage:
    name: ClassVar[str] = "figures"
    version: ClassVar[int] = 3
    fingerprint_keys: ClassVar[tuple[str, ...]] = ("pypdfium2", "pillow")
    owns: ClassVar[tuple[str, ...]] = ("figure",)

    def __init__(self, config: FiguresConfig, readers: Mapping[str, ReaderConfig]) -> None:
        self.figures = config
        self.describer = config.describer
        self.reader = readers.get(config.reader) if config.reader else None
        self.config = FiguresPlan(
            dpi=config.dpi,
            min_share=config.min_share,
            min_pixels=config.min_pixels,
            max_side=config.max_side,
            page_ink=config.page_ink,
            describer=config.describer.identity,
            max_tokens=config.describer.max_tokens,
            reader=None if self.reader is None else self.reader.identity,
        )
        servers: dict[str, Servable] = {"describer": config.describer}
        if self.reader is not None:
            servers[config.reader] = self.reader
        self.executor = ExecutorSpec(
            kind="sandbox",
            workers=config.describer.concurrency,
            memo=frozenset({"figure_replies"}),
            session=partial(serving, servers),
        )

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        if not self.figures.enabled:
            return
        connection = ctx.sql()
        pictures = [row for row in connection.execute(_PICTURES).fetchall() if _figured(MediaType(row[1]))]
        pages = connection.execute(_PAGES, [_PAGE_IMAGE, list(_DOCLING_ROUTES)]).fetchall()
        docs = sorted({row[0] for row in pictures} | {row[0] for row in pages})
        languages = _languages(connection.execute(_SAMPLES, [docs, _SAMPLE_ELEMENTS]).fetchall())
        counts: dict[str, int] = dict(connection.execute(_PICTURE_COUNTS).fetchall())
        printed: defaultdict[tuple[str, str], list[JSONValue]] = defaultdict(list)
        for parse_id, picture_ref, text in connection.execute(_PRINTED).fetchall():
            printed[parse_id, picture_ref].append(text)
        sizes = _page_sizes(connection, pictures)
        for doc, media, parse_id, route, self_ref, page_no, bbox, caption in pictures:
            inputs: dict[str, JSONValue] = {
                "doc_sha256": doc,
                "media_type": media,
                "parse_id": parse_id,
                "route": route,
                "anchor": self_ref,
                "page_no": page_no,
                "bbox": None if bbox is None else [bbox["l"], bbox["t"], bbox["r"], bbox["b"]],
                "caption": caption,
                "printed": list(printed.get((parse_id, self_ref), [])),
                "language": languages.get(doc),
            }
            if MediaType(media) is MediaType.EPUB:
                inputs |= {"ordinal": int(self_ref.rsplit("/", 1)[1]), "pictures": counts.get(parse_id, 0)}
            elif bbox is not None and not self._large(bbox, sizes.get((parse_id, page_no))):
                continue
            yield Unit(key=f"{doc}:{parse_id}:{self_ref}", inputs=inputs)
        yield from self._pages(connection, pages, languages)

    def _large(self, bbox: Mapping[str, float], size: tuple[float, float] | None) -> bool:
        if size is None:
            return True
        width, height = size
        return (bbox["r"] - bbox["l"]) * (bbox["b"] - bbox["t"]) >= self.figures.min_share * width * height

    def _pages(
        self,
        connection: duckdb.DuckDBPyConnection,
        pages: Sequence[tuple[Any, ...]],
        languages: Mapping[str, str],
    ) -> Iterator[Unit]:
        if not pages:
            return
        boxes: defaultdict[tuple[str, str, int], list[JSONValue]] = defaultdict(list)
        texts: defaultdict[tuple[str, str, int], list[JSONValue]] = defaultdict(list)
        found = connection.execute(_PAGE_ELEMENTS, [sorted({row[0] for row in pages})]).fetchall()
        for doc, parse_id, page_no, bbox, label, layer, text in found:
            if bbox is not None:
                boxes[doc, parse_id, page_no].append([bbox["l"], bbox["t"], bbox["r"], bbox["b"]])
            if layer == "body" and label != "picture" and text:
                texts[doc, parse_id, page_no].append(text)
        for doc, media, parse_id, route, page_no in pages:
            anchor = f"{_PAGE}{page_no}"
            yield Unit(
                key=f"{doc}:{parse_id}:{anchor}",
                inputs={
                    "doc_sha256": doc,
                    "media_type": media,
                    "parse_id": parse_id,
                    "route": route,
                    "anchor": anchor,
                    "page_no": page_no,
                    "boxes": boxes.get((doc, parse_id, page_no), []),
                    "printed": texts.get((doc, parse_id, page_no), []),
                    "caption": "",
                    "language": languages.get(doc),
                },
            )

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        inputs = unit.inputs
        head = HeadUpdate(entity="figure", key=unit.key, producer=key)
        cut = self._cut(ctx, inputs)
        if cut is None or cut[0].width * cut[0].height < self.figures.min_pixels:
            return Output(heads=[head], label="none")
        crop, box = cut
        source = self._source(ctx, inputs, box)
        memo = _Memo(ctx, str(inputs["doc_sha256"]))
        language = cast("str | None", inputs["language"])
        printed = cast("list[str]", inputs["printed"])
        text = request_text(caption=str(inputs["caption"]), printed=printed, language=language)
        request = FigureRequest(
            system=SYSTEM, text=text, png=crop.png, schema=REPLY_SCHEMA, max_tokens=self.describer.max_tokens
        )
        reply = memo.reply(
            digest_of(
                {"describer": self.describer.identity, "request": _request(request), "image": crop.sha256}
            ),
            model=self.describer.label,
            prompt_id=f"figures/describe@{PROMPT_VERSION}",
            lineage=source.extend(step(ctx, self, tool="pillow", model=self.describer.label)),
            ask=partial(describe, self.describer, request),
        )
        kind, description = parse_reply(reply.content)
        if kind in _PAGE_TEXT:
            description = without_printed(description, printed)

        def figure(part: str, text: str, html: str | None, model: str) -> FigureRow:
            return make_object(
                FigureRow,
                producer=key,
                lineage=source.extend(step(ctx, self, tool="pillow", model=model)),
                doc_sha256=str(inputs["doc_sha256"]),
                parse_id=str(inputs["parse_id"]),
                anchor=str(inputs["anchor"]),
                page_no=inputs["page_no"],
                bbox=None if box is None else BBox(l=box[0], t=box[1], r=box[2], b=box[3]),
                kind=kind,
                part=part,
                text=text,
                html=html,
                language=language,
                model=model,
                image_sha256=crop.sha256,
                width=crop.width,
                height=crop.height,
            )

        rows: list[FigureRow] = []
        if description:
            rows.append(figure("description", description, None, self.describer.label))
        if (data := self._data(ctx, memo, crop, kind, source)) is not None:
            markdown, html, reader_label = data
            rows.append(figure("data", markdown, html, reader_label))
        return Output(
            rows={"figures": rows, "figure_replies": memo.made},
            heads=[head],
            label=kind.value,
            objects={crop.sha256: crop.png},
        )

    def _cut(self, ctx: StageContext, inputs: Mapping[str, JSONValue]) -> tuple[Crop, Box | None] | None:
        media = MediaType(str(inputs["media_type"]))
        path = ctx.objects.path_of(str(inputs["doc_sha256"]))
        if media is MediaType.EPUB:
            return self._epub(path, inputs), None
        anchor, page_no = str(inputs["anchor"]), int(cast("int", inputs["page_no"]))
        if anchor.startswith(_PAGE):
            boxes = [_box(item) for item in cast("list[JSONValue]", inputs["boxes"])]
            return page_figure(
                path,
                media,
                page_no,
                boxes,
                dpi=self.figures.dpi,
                max_side=self.figures.max_side,
                ink=self.figures.page_ink,
            )
        if inputs["bbox"] is not None:
            box = _box(inputs["bbox"])
        else:
            [(document_json,)] = ctx.sql().execute(_PARSE, [inputs["parse_id"]]).fetchall()
            found = layout_box(document_json, anchor)
            if found is None or found[1] < self.figures.min_share:
                return None
            box = found[0]
        return cut_figure(
            path, media, page_no, box, dpi=self.figures.dpi, max_side=self.figures.max_side
        ), box

    def _epub(self, path: Path, inputs: Mapping[str, JSONValue]) -> Crop:
        images = epub_images(path)
        ordinal, pictures = int(cast("int", inputs["ordinal"])), int(cast("int", inputs["pictures"]))
        if len(images) != pictures:
            raise InvalidOutputError(
                f"the EPUB shows {len(images)} images and its parse holds {pictures} pictures, so which "
                "image is which picture cannot be told"
            )
        image, caption = images[ordinal], str(inputs["caption"])
        key = match_key(caption).key
        if key and key not in {match_key(image.alt).key, match_key(image.caption).key}:
            raise InvalidOutputError(
                f"picture {ordinal} is captioned {caption!r}, but the EPUB's image {ordinal} reads "
                f"{image.caption or image.alt!r}"
            )
        return epub_crop(path, image.member, max_side=self.figures.max_side)

    def _source(self, ctx: StageContext, inputs: Mapping[str, JSONValue], box: Box | None) -> Lineage:
        doc, anchor = str(inputs["doc_sha256"]), str(inputs["anchor"])
        if not anchor.startswith(_PAGE):
            [(lineage,)] = ctx.sql().execute(_LINEAGE, [inputs["parse_id"], anchor]).fetchall()
            return Lineage.model_validate(lineage)
        page_no = int(cast("int", inputs["page_no"]))
        if box is None:
            raise InvalidOutputError(f"page figure {anchor!r} on page {page_no} has no bounding box")
        source = SourceRef(
            doc_sha256=doc,
            page=page_no,
            bbox=BBox(l=box[0], t=box[1], r=box[2], b=box[3]),
            bbox_precision="element",
            element_ref=anchor,
        )
        return Lineage(sources=(source,), steps=page_lineage(ctx, doc, page_no).steps)

    def _data(
        self, ctx: StageContext, memo: "_Memo", crop: Crop, kind: FigureKind, source: Lineage
    ) -> tuple[str, str, str] | None:
        task = _TASKS.get(kind)
        if task is None or self.reader is None:
            return None
        reader = self.reader
        label = f"{reader.model}@{reader.revision or UNPINNED}"
        read = memo.reply(
            digest_of({"reader": reader.identity, "task": task, "image": crop.sha256}),
            model=label,
            prompt_id=f"figures/{task}@1",
            lineage=source.extend(step(ctx, self, tool="pillow", model=label)),
            ask=lambda: _reply(read_region(reader, crop.png, task)),
        )
        if task == "chart":
            parsed = chart_table(read.content)
            return None if parsed is None else (*parsed, label)
        markdown = html_table(read.content)
        return None if markdown is None else (markdown, read.content, label)


_RECENT_REPLIES: OrderedDict[tuple[str, str, str], FigureReplyRow] = OrderedDict()


class _Memo:
    def __init__(self, ctx: StageContext, doc: str) -> None:
        self._tables = ctx.tables
        self._root = str(ctx.root)
        self._doc = doc
        self.made: list[FigureReplyRow] = []

    def reply(
        self, key: Digest, *, model: str, prompt_id: str, lineage: Lineage, ask: Callable[[], ChatReply]
    ) -> FigureReplyRow:
        if (recent := _RECENT_REPLIES.get((self._root, self._doc, key))) is not None:
            self.made.append(recent)
            return recent
        mine = f"doc_sha256 = {quote(self._doc)} and producer = {quote(key)}"
        if stored := self._tables.rows("figure_replies", FigureReplyRow, filter=mine):
            return min(stored, key=lambda found: (found.created_at, found.id))
        started = time.perf_counter()
        reply = ask()
        row = make_object(
            FigureReplyRow,
            producer=key,
            lineage=lineage,
            doc_sha256=self._doc,
            model=model,
            prompt_id=prompt_id,
            content=reply.content,
            reasoning=reply.reasoning,
            finish_reason=reply.finish_reason,
            prompt_tokens=reply.prompt_tokens,
            completion_tokens=reply.completion_tokens,
            duration_s=round(time.perf_counter() - started, 3),
        )
        self.made.append(row)
        _RECENT_REPLIES[self._root, self._doc, key] = row
        while len(_RECENT_REPLIES) > _RECENT:
            _RECENT_REPLIES.popitem(last=False)
        return row


def _figured(media: MediaType) -> bool:
    return media.paginated or media is MediaType.EPUB


def _page_sizes(
    connection: duckdb.DuckDBPyConnection, pictures: Sequence[tuple[Any, ...]]
) -> dict[tuple[str, int], tuple[float, float]]:
    pdfs = sorted({row[2] for row in pictures if MediaType(row[1]) is MediaType.PDF})
    images = sorted({row[2] for row in pictures if MediaType(row[1]).image})
    sizes: dict[tuple[str, int], tuple[float, float]] = {
        (parse_id, page_no): (width, height)
        for parse_id, page_no, width, height in connection.execute(_PDF_SIZES, [pdfs]).fetchall()
    }
    for parse_id, json_pages in connection.execute(_IMAGE_SIZES, [images]).fetchall():
        sizes |= {(parse_id, page_no): size for page_no, size in page_sizes(json_pages).items()}
    return sizes


def _languages(samples: Sequence[tuple[str, str]]) -> dict[str, str]:
    texts: defaultdict[str, list[str]] = defaultdict(list)
    for doc, text in samples:
        texts[doc].append(text)
    languages: dict[str, str] = {}
    for doc, parts in texts.items():
        guesses = identify(" ".join(parts)[:_SAMPLE_CHARS])
        if guesses and guesses[0].probability >= _CONFIDENT:
            languages[doc] = guesses[0].language
    return languages


def _box(value: JSONValue) -> Box:
    left, top, right, bottom = (float(cast("float", edge)) for edge in cast("list[JSONValue]", value))
    return left, top, right, bottom


def _request(request: FigureRequest) -> dict[str, JSONValue]:
    return {
        "system": request.system,
        "text": request.text,
        "schema": cast("JSONValue", dict(request.schema)),
        "max_tokens": request.max_tokens,
    }


def _reply(content: str) -> ChatReply:
    return ChatReply(
        content=content, reasoning=None, finish_reason=None, prompt_tokens=None, completion_tokens=None
    )
