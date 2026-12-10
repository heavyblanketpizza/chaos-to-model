from collections.abc import Iterator
from enum import StrEnum
from typing import ClassVar, Literal

from chaos_to_model.adapters.images import image_pages
from chaos_to_model.adapters.pdfium import page_features
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.config import ProfileConfig
from chaos_to_model.core.digest import Digest
from chaos_to_model.core.lineage import SourceRef
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from chaos_to_model.stages.common import PROCESS_WORKERS, document_lineage, step
from chaos_to_model.store.rows import PageFeatures, PageRow, make_object

type Route = Literal["standard", "force_ocr"]

_PAGINATED = tuple(media.value for media in MediaType if media.paginated)


class PageFlag(StrEnum):
    SCANNED = "scanned"
    GARBLED_TEXT_LAYER = "garbled_text_layer"
    HIDDEN_INVISIBLE = "hidden_invisible"
    HIDDEN_OFFPAGE = "hidden_offpage"
    HIDDEN_TINYFONT = "hidden_tinyfont"


HIDDEN = frozenset({PageFlag.HIDDEN_INVISIBLE, PageFlag.HIDDEN_OFFPAGE, PageFlag.HIDDEN_TINYFONT})


def decide(features: PageFeatures, config: ProfileConfig) -> tuple[frozenset[PageFlag], Route, str]:
    has_text = features.char_count >= config.min_text_chars
    garbled = has_text and features.replacement_char_ratio > config.garbled_ratio
    flags = frozenset(
        flag
        for flag, raised in (
            (PageFlag.SCANNED, not has_text and features.image_area_ratio >= config.scanned_image_ratio),
            (PageFlag.GARBLED_TEXT_LAYER, garbled),
            (PageFlag.HIDDEN_INVISIBLE, features.invisible_chars > 0),
            (PageFlag.HIDDEN_OFFPAGE, features.offpage_chars > 0),
            (PageFlag.HIDDEN_TINYFONT, features.tiny_font_chars > 0),
        )
        if raised
    )
    hidden = sorted(flag.value for flag in HIDDEN if flag in flags)
    if PageFlag.GARBLED_TEXT_LAYER in flags:
        return flags, "force_ocr", f"garbled text layer: {features.replacement_char_ratio:.0%} unmapped"
    if hidden and config.force_ocr_on_hidden:
        return flags, "force_ocr", f"hidden text signals: {', '.join(hidden)}"
    if PageFlag.SCANNED in flags:
        return flags, "standard", "scanned page: OCR reads the image"
    if hidden:
        return flags, "standard", f"hidden text signals ({', '.join(hidden)}); the screen decides"
    return flags, "standard", "text layer"


class ProfileStage:
    name: ClassVar[str] = "profile"
    version: ClassVar[int] = 2
    fingerprint_keys: ClassVar[tuple[str, ...]] = ("pypdfium2", "pillow")
    owns: ClassVar[tuple[str, ...]] = ("pages",)

    def __init__(self, config: ProfileConfig) -> None:
        self.config = config
        self.executor = ExecutorSpec(kind="sandbox", workers=PROCESS_WORKERS)

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        rows = ctx.sql().execute(
            "select doc_sha256, media_type from current_documents "
            "where triage.verdict = 'accepted' and list_contains(?, media_type) order by doc_sha256",
            [list(_PAGINATED)],
        )
        for doc_sha256, media_type in rows.fetchall():
            yield Unit(key=doc_sha256, inputs={"doc_sha256": doc_sha256, "media_type": media_type})

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        doc = str(unit.inputs["doc_sha256"])
        media = MediaType(str(unit.inputs["media_type"]))
        path = ctx.objects.path_of(doc)
        profiles = (
            page_features(path, self.config.tiny_font_pt) if media is MediaType.PDF else image_pages(path)
        )
        upstream = document_lineage(ctx, doc)
        profile_step = step(ctx, self, tool="pypdfium2")
        rows: list[PageRow] = []
        for profile in profiles:
            flags, route, reason = decide(profile.features, self.config)
            source = SourceRef(doc_sha256=doc, page=profile.page_no, bbox_precision="page")
            rows.append(
                make_object(
                    PageRow,
                    producer=key,
                    lineage=upstream.extend(profile_step, sources=(source,)),
                    doc_sha256=doc,
                    page_no=profile.page_no,
                    width_pt=profile.width_pt,
                    height_pt=profile.height_pt,
                    rotation=profile.rotation,
                    features=profile.features,
                    flags=tuple(sorted(flags)),
                    route=route,
                    route_reason=reason,
                )
            )
        return Output(
            rows={"pages": rows},
            heads=[HeadUpdate(entity="pages", key=doc, producer=key)],
            pages=len(rows),
            label=media.value,
        )
