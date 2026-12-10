import hashlib
import unicodedata
from collections.abc import Iterable, Iterator
from typing import ClassVar

from chaos_to_model.adapters.engine import OCR
from chaos_to_model.adapters.ocr import ensure_models, recognize
from chaos_to_model.adapters.pdfium import render_page, text_layer
from chaos_to_model.config import ScreenConfig
from chaos_to_model.core.digest import Digest
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from chaos_to_model.stages.common import PROCESS_WORKERS, page_lineage, step
from chaos_to_model.stages.profile import HIDDEN, Route
from chaos_to_model.store.rows import ScreenRow, SuspiciousLine, make_object
from chaos_to_model.text import match_key, trigrams

_SAMPLE_SPACE = 10_000
_LINE_RECALL_FLOOR = 0.5
_MAX_LINE_CHARS = 200
_MIN_LINE_LETTERS = 6
_MAX_SPANS = 50


def sampled(doc_sha256: str, page_no: int, seed: int, rate: float) -> bool:
    digest = hashlib.sha256(f"{doc_sha256}:{page_no}:{seed}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % _SAMPLE_SPACE < round(rate * _SAMPLE_SPACE)


def hidden_report(text_layer: str, ocr_text: str) -> tuple[float, tuple[SuspiciousLine, ...]]:
    seen = trigrams(match_key(ocr_text).key)
    scored = hidden = 0
    lines: list[SuspiciousLine] = []
    for number, line in enumerate(text_layer.splitlines(), start=1):
        letters = sum(unicodedata.category(char)[0] == "L" for char in line)
        if letters < _MIN_LINE_LETTERS:
            continue
        scored += letters
        wanted = trigrams(match_key(line).key)
        if (wanted & seen).total() < _LINE_RECALL_FLOOR * wanted.total():
            hidden += letters
            lines.append(SuspiciousLine(line=number, text=line.strip()[:_MAX_LINE_CHARS]))
    return (hidden / scored if scored else 0.0), tuple(lines[:_MAX_SPANS])


def effective_route(route: Route, verdict: str | None, flags: Iterable[str]) -> Route:
    unscreened = verdict is None and not HIDDEN.isdisjoint(flags)
    return "force_ocr" if route == "force_ocr" or verdict == "suspicious" or unscreened else "standard"


class ScreenStage:
    name: ClassVar[str] = "screen"
    version: ClassVar[int] = 3
    fingerprint_keys: ClassVar[tuple[str, ...]] = ("pypdfium2", *OCR.keys)
    owns: ClassVar[tuple[str, ...]] = ("screen",)

    def __init__(self, config: ScreenConfig) -> None:
        self.config = config
        self.executor = ExecutorSpec(kind="sandbox", workers=PROCESS_WORKERS, prepare=ensure_models)

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        rows = ctx.sql().execute(
            "select p.doc_sha256, p.page_no, p.flags from current_pages p "
            "join current_documents d using (doc_sha256) "
            "where d.media_type = 'pdf' and p.features.char_count > 0 order by p.doc_sha256, p.page_no"
        )
        for doc_sha256, page_no, flags in rows.fetchall():
            if not HIDDEN.isdisjoint(flags):
                selected_by = "flag"
            elif sampled(doc_sha256, page_no, self.config.seed, self.config.sample_rate):
                selected_by = "sample"
            else:
                continue
            yield Unit(
                key=f"{doc_sha256}:{page_no}",
                inputs={"doc_sha256": doc_sha256, "page_no": page_no, "selected_by": selected_by},
            )

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        doc, page_no = str(unit.inputs["doc_sha256"]), int(str(unit.inputs["page_no"]))
        path = ctx.objects.path_of(doc)
        lines = recognize(render_page(path, page_no, self.config.dpi))
        score, suspicious = hidden_report(text_layer(path, page_no), "\n".join(line.text for line in lines))
        row = make_object(
            ScreenRow,
            producer=key,
            lineage=page_lineage(ctx, doc, page_no).extend(step(ctx, self, tool=OCR.tool, model=OCR.model)),
            doc_sha256=doc,
            page_no=page_no,
            selected_by=unit.inputs["selected_by"],
            hidden_score=round(score, 6),
            verdict="suspicious" if score >= self.config.suspicious_threshold else "clean",
            suspicious=suspicious,
        )
        return Output(
            rows={"screens": [row]}, heads=[HeadUpdate(entity="screen", key=unit.key, producer=key)], pages=1
        )
