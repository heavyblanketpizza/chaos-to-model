from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import combinations
from typing import ClassVar, Literal

from chaos_to_model.adapters.docling import DoclingAdapter, shared_adapter
from chaos_to_model.adapters.engine import OCR
from chaos_to_model.adapters.ocr import supported_languages
from chaos_to_model.adapters.page_reader import read_layout_page
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.config import BASE_READER, EscalateConfig, ParseConfig, ReaderConfig, ReaderIdentity
from chaos_to_model.core.digest import Digest
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.core.lineage import Lineage, SourceRef
from chaos_to_model.core.model import Frozen
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from chaos_to_model.scripts import scripts_covered
from chaos_to_model.stages.common import document_lineage, page_lineage, serving, step
from chaos_to_model.stages.flatten import FLATTEN_VERSION, page_summaries, page_texts
from chaos_to_model.stages.profile import PageFlag, Route
from chaos_to_model.stages.screen import effective_route
from chaos_to_model.store.rows import (
    Candidate,
    PageRange,
    PageSummary,
    PairScore,
    ParseRow,
    ResolutionRow,
    make_object,
)
from chaos_to_model.store.tables import quote
from chaos_to_model.text import normalize, trigram_f1

READ_VERSION = 3
_READ_FINGERPRINT = ("docling", "docling-core")

type Method = Literal["agree", "majority", "review"]


@dataclass(frozen=True, slots=True)
class Resolution:
    selected: str
    method: Method
    scores: tuple[PairScore, ...]
    needs_review: bool


def needs_vlm(
    flags: Sequence[str], route: Route, summary: PageSummary, config: EscalateConfig, covered: frozenset[str]
) -> str | None:
    return next(iter(vlm_reasons(flags, route, summary, config, covered)), None)


def vlm_reasons(
    flags: Sequence[str], route: Route, summary: PageSummary, config: EscalateConfig, covered: frozenset[str]
) -> tuple[str, ...]:
    if PageFlag.SCANNED.value not in flags and route != "force_ocr":
        return ()
    score = summary.ocr_score
    script = summary.dominant_script
    reasons = (
        (config.mode == "vlm-all", "vlm-all mode"),
        (summary.has_table, "a table on an OCR page"),
        (summary.has_formula, "a formula on an OCR page"),
        (
            score is not None and score < config.ocr_confidence_threshold,
            f"OCR confidence {score or 0:.3g} below {config.ocr_confidence_threshold}",
        ),
        (summary.char_count < config.min_chars, f"only {summary.char_count} characters recognized"),
        (script is not None and script not in covered, f"script {script} is not covered by {OCR.name}"),
    )
    return tuple(reason for applies, reason in reasons if applies)


def resolve(texts: Mapping[str, str], preference: Sequence[str], tau: float) -> Resolution:
    order = {name: rank for rank, name in enumerate(preference)}

    def rank(name: str) -> int:
        return order.get(name, len(order))

    names = sorted(texts, key=rank)
    scores = tuple(
        PairScore(a=a, b=b, sim=round(trigram_f1(texts[a], texts[b]), 6)) for a, b in combinations(names, 2)
    )
    if not any(normalize(text) for text in texts.values()):
        return Resolution(names[0], "review", scores, needs_review=True)
    agreeing = [score for score in scores if score.sim >= tau]
    if agreeing:
        best = max(agreeing, key=lambda score: (score.sim, -rank(score.a), -rank(score.b)))
        method: Method = "agree" if len(texts) == 2 else "majority"  # noqa: PLR2004
        return Resolution(min(best.a, best.b, key=rank), method, scores, needs_review=False)
    return Resolution(names[0], "review", scores, needs_review=True)


class EscalatePlan(Frozen):
    escalate: EscalateConfig
    readers: tuple[tuple[str, ReaderIdentity], ...]


class EscalateStage:
    name: ClassVar[str] = "escalate"
    version: ClassVar[int] = 3
    fingerprint_keys: ClassVar[tuple[str, ...]] = _READ_FINGERPRINT
    owns: ClassVar[tuple[str, ...]] = ("resolution",)

    def __init__(
        self,
        config: EscalateConfig,
        readers: Mapping[str, ReaderConfig],
        parse: ParseConfig,
        adapter_factory: Callable[[], DoclingAdapter] | None = None,
    ) -> None:
        self.escalate = config
        self.readers = {name: readers[name] for name in config.readers}
        self.parse = parse
        self.config = EscalatePlan(
            escalate=config, readers=tuple((name, reader.identity) for name, reader in self.readers.items())
        )
        self.executor = ExecutorSpec(
            kind="sandbox",
            workers=config.concurrency,
            memo=frozenset({"parses"}),
            session=partial(serving, self.readers),
        )
        self._factory = adapter_factory or partial(shared_adapter, parse)

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        connection = ctx.sql()
        parses = connection.execute("select id, page_summaries from base_parses").fetchall()
        summaries = {
            (parse_id, summary["page_no"]): PageSummary.model_validate(summary)
            for parse_id, page_summary_list in parses
            for summary in page_summary_list
        }
        covered = scripts_covered(self.parse.ocr_languages or supported_languages())
        rows = connection.execute(
            "select p.doc_sha256, p.page_no, p.route, p.flags, s.verdict, d.media_type, b.base_parse_id "
            "from current_pages p join current_documents d using (doc_sha256) "
            "join page_base b on b.doc_sha256 = p.doc_sha256 and b.page_no = p.page_no "
            "left join current_screens s on s.doc_sha256 = p.doc_sha256 and s.page_no = p.page_no "
            "where b.base_parse_id is not null order by p.doc_sha256, p.page_no"
        ).fetchall()
        for doc, page_no, route, flags, verdict, media, base_parse_id in rows:
            summary = summaries.get((base_parse_id, page_no))
            effective = effective_route(route, verdict, flags)
            if summary is None or needs_vlm(flags, effective, summary, self.escalate, covered) is None:
                continue
            yield Unit(
                key=f"{doc}:{page_no}",
                inputs={
                    "doc_sha256": doc,
                    "page_no": page_no,
                    "media_type": media,
                    "base_parse_id": base_parse_id,
                    "flatten_version": FLATTEN_VERSION,
                },
            )

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        doc, page_no = str(unit.inputs["doc_sha256"]), int(str(unit.inputs["page_no"]))
        media = MediaType(str(unit.inputs["media_type"]))
        base_parse_id = str(unit.inputs["base_parse_id"])
        [base] = ctx.tables.rows("parses", ParseRow, filter=f"id = {quote(base_parse_id)}")
        texts = {BASE_READER: page_texts(base.docling_json).get(page_no, "")}
        candidates = [Candidate(reader=BASE_READER, parse_id=base_parse_id)]
        new_parses: list[ParseRow] = []
        upstream = document_lineage(ctx, doc)
        resolution: Resolution | None = None
        for name in self.escalate.readers[:2]:
            if resolution is not None and not resolution.needs_review:
                break
            parse, fresh = self._read(ctx, upstream, doc=doc, page_no=page_no, media=media, name=name)
            if fresh:
                new_parses.append(parse)
            texts[name] = page_texts(parse.docling_json).get(page_no, "")
            candidates.append(Candidate(reader=name, parse_id=parse.id))
            resolution = resolve(texts, self.escalate.preference, self.escalate.agree_threshold)
        if resolution is None:
            raise ConfigError("escalate.readers must name at least one reader")
        selected = next(
            candidate.parse_id for candidate in candidates if candidate.reader == resolution.selected
        )
        row = make_object(
            ResolutionRow,
            producer=key,
            lineage=page_lineage(ctx, doc, page_no).extend(step(ctx, self, tool="docling")),
            doc_sha256=doc,
            page_no=page_no,
            candidates=tuple(candidates),
            scores=resolution.scores,
            selected_reader=resolution.selected,
            selected_parse_id=selected,
            method=resolution.method,
            needs_review=resolution.needs_review,
        )
        return Output(
            rows={"parses": new_parses, "resolutions": [row]},
            heads=[HeadUpdate(entity="resolution", key=unit.key, producer=key)],
            pages=1,
            label="vlm",
        )

    def _read(  # noqa: PLR0913
        self, ctx: StageContext, upstream: Lineage, *, doc: str, page_no: int, media: MediaType, name: str
    ) -> tuple[ParseRow, bool]:
        reader = self.readers[name]
        read_key = ctx.key(
            "read", READ_VERSION, reader.identity, {"doc_sha256": doc, "page_no": page_no}, _READ_FINGERPRINT
        )
        if existing := ctx.tables.rows("parses", ParseRow, filter=f"producer = {quote(read_key)}"):
            return existing[0], False
        path = ctx.objects.path_of(doc)
        conversion = (
            read_layout_page(path, media, page_no, reader)
            if reader.kind == "layout"
            else self._factory().convert_vlm(path, media, page_no, reader)
        )
        model = f"{reader.model}@{reader.revision or 'unpinned'}"
        source = SourceRef(doc_sha256=doc, page=page_no, bbox_precision="page")
        return make_object(
            ParseRow,
            producer=read_key,
            lineage=upstream.extend(step(ctx, self, tool="docling", model=model), sources=(source,)),
            doc_sha256=doc,
            route=f"vlm:{name}",
            reader=name,
            page_range=PageRange(first=page_no, last=page_no),
            status=conversion.status,
            errors=conversion.errors,
            docling_json=conversion.document_json,
            page_summaries=page_summaries(conversion.document_json, conversion.confidence),
            duration_s=round(conversion.duration_s, 3),
        ), True
