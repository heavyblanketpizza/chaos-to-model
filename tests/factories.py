from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, Literal

from chaos_to_model.core.curation import (
    AIPREF_VOCABULARY,
    QUALITY_SIGNAL_SET,
    FigureKind,
    PiiKind,
    SectionKind,
    SensitivityLevel,
)
from chaos_to_model.core.lineage import BBox, Lineage, SourceRef, Step
from chaos_to_model.core.metadata import CreatorKind, CreatorRole, FieldSource, MetadataField
from chaos_to_model.core.model import Frozen
from chaos_to_model.core.multimodal import AssetRole, NormBBox
from chaos_to_model.core.rights import AcquisitionMethod, AcquisitionPath, RightsStatus, UseProfile
from chaos_to_model.core.synthesis import RecipeKind
from chaos_to_model.export.records import (
    Acquisition,
    ChosenDocument,
    ExportLineage,
    ExportRecord,
    ExportSource,
    Frame,
    KeptBlock,
    MetadataSources,
    OptOut,
    PageEnd,
    RowFlags,
    RowMetadata,
    RowQuality,
    RowRights,
    SectionInfo,
    SectionSpan,
    record_id,
)
from chaos_to_model.minhash import shingle_hashes, signature_of
from chaos_to_model.store.rows import (
    AiPref,
    Annotations,
    AssetOwnerRow,
    AssetRow,
    BlockRow,
    Candidate,
    CatalogRow,
    Check,
    ChunkRow,
    ClassifierMetrics,
    CompositionRow,
    ContextRow,
    CreatorName,
    DescriptionRow,
    DocumentRow,
    DuplicateRow,
    ElementRow,
    EventRow,
    Evidence,
    ExportFile,
    ExportRow,
    Facet,
    FigureReplyRow,
    FigureRow,
    FileRow,
    GenerationRow,
    HeadRow,
    HeadSpec,
    Identifier,
    JudgmentRow,
    KindCount,
    LabelRow,
    LanguageRow,
    LanguageScore,
    LedgerRow,
    LinearFeatures,
    MetadataDecisionRow,
    MetadataWriteRow,
    ObjectRow,
    PageFeatures,
    PageRange,
    PageRow,
    PageStart,
    PageSummary,
    PairScore,
    ParseRow,
    PiiRow,
    QaPairRow,
    QualityClassifierRow,
    QualityLabelRow,
    QualityRow,
    QualityScoreRow,
    QualitySignals,
    ResolutionRow,
    ReviewRow,
    RightsRow,
    RightsSignal,
    RunRow,
    ScreenRow,
    ScriptCount,
    SectionRow,
    SensitivityDecisionRow,
    SensitivityRow,
    SketchRow,
    SuspiciousLine,
    SyntheticTextRow,
    TableName,
    ToolCall,
    Triage,
    VettingRow,
    WebSource,
    WorkRow,
    WrittenRecord,
    make_event,
    make_object,
)

DOC = "d" * 64
PRODUCER = "p" * 64
NOW = datetime(2026, 10, 7, 12, 0, 0, 123456, tzinfo=UTC)
CAPTURED = datetime(2026, 10, 7, 14, 21, 30, tzinfo=UTC)
SOURCE = "b3d1db318671a024"


def step(op: str = "parse") -> Step:
    return Step(
        op=op, op_version=1, tool="docling@2.135.0", model=None, config_sha256="c" * 64, run_id="run-1"
    )


def lineage(page: int | None = None) -> Lineage:
    source = SourceRef(doc_sha256=DOC, page=page, bbox_precision="none" if page is None else "page")
    return Lineage(sources=(source,), steps=(step(),))


def _row[O: ObjectRow](
    model: type[O], /, *, page: int | None = None, producer: str = PRODUCER, **content: object
) -> O:
    return make_object(model, producer=producer, **{"lineage": lineage(page), "doc_sha256": DOC, **content})


def features() -> PageFeatures:
    return PageFeatures(
        char_count=120,
        text_area_ratio=0.4,
        image_area_ratio=0.0,
        image_count=0,
        replacement_char_ratio=0.0,
        script_hist=(ScriptCount(script="Latin", count=100),),
        invisible_chars=0,
        offpage_chars=0,
        tiny_font_chars=0,
    )


def file_row(
    path: str = "/x/a.pdf",
    *,
    mtime_ns: str = "1791382890000000000",
    doc_sha256: str = DOC,
    edition_sha256: str | None = None,
) -> FileRow:
    return _row(
        FileRow, path=path, size=10, mtime_ns=mtime_ns, doc_sha256=doc_sha256, edition_sha256=edition_sha256
    )


def document_row() -> DocumentRow:
    return _row(
        DocumentRow,
        media_type="pdf",
        size=10,
        triage=Triage(verdict="accepted", reason=None, detail=None),
        page_count=2,
        pdf_permissions=4294967295,
    )


def rights_row() -> RightsRow:
    return make_event(
        RightsRow,
        doc_sha256=DOC,
        status=RightsStatus.UNKNOWN,
        license=None,
        acquisition=None,
        evidence=None,
        note=None,
        asserted_by="test",
        asserted_at=NOW,
        jurisdiction=None,
        acquisition_method=None,
        acquisition_path=None,
        use_profile=None,
        destroyed_at=None,
    )


def page_row(page_no: int = 1, producer: str = PRODUCER) -> PageRow:
    return _row(
        PageRow,
        page=page_no,
        producer=producer,
        page_no=page_no,
        width_pt=595.0,
        height_pt=842.0,
        rotation=0,
        features=features(),
        flags=(),
        route="standard",
        route_reason="text layer",
    )


def screen_row() -> ScreenRow:
    return _row(
        ScreenRow,
        page=1,
        page_no=1,
        selected_by="flag",
        hidden_score=0.4,
        verdict="suspicious",
        suspicious=(SuspiciousLine(line=2, text="INVISIBLE INJECTION"),),
    )


def parse_row(
    route: str = "standard", page_range: PageRange | None = None, producer: str = PRODUCER
) -> ParseRow:
    return _row(
        ParseRow,
        producer=producer,
        route=route,
        reader=None,
        page_range=page_range,
        status="success",
        errors=(),
        docling_json='{"schema_name": "DoclingDocument"}',
        page_summaries=(
            PageSummary(
                page_no=1,
                ocr_score=None,
                layout_score=0.9,
                has_table=False,
                has_formula=False,
                char_count=100,
                dominant_script="Latin",
            ),
        ),
        duration_s=1.5,
    )


def element_row(
    parse_id: str = "e" * 64, page_no: int | None = 1, seq: int = 0, producer: str = PRODUCER
) -> ElementRow:
    located = page_no is not None
    bbox = BBox(l=72, t=50, r=300, b=70) if located else None
    precision = "element" if located else "none"
    span = (0, 5) if located else None
    source = SourceRef(
        doc_sha256=DOC,
        page=page_no,
        bbox=bbox,
        bbox_precision=precision,
        element_ref="#/texts/0",
        char_span=span,
    )
    return _row(
        ElementRow,
        producer=producer,
        lineage=Lineage(sources=(source,), steps=(step(), step("flatten"))),
        parse_id=parse_id,
        page_no=page_no,
        seq=seq,
        self_ref="#/texts/0",
        parent_ref="#/body",
        label="text",
        content_layer="body",
        text="Hello",
        level=None,
        html=None,
        latex=None,
        bbox=bbox,
        bbox_precision=precision,
        char_span=span,
        picture_ref=None,
    )


def figure_row(**changes: object) -> FigureRow:
    content: dict[str, Any] = {
        "parse_id": "e" * 64,
        "anchor": "#/pictures/0",
        "page_no": 1,
        "bbox": BBox(l=40, t=100, r=560, b=700),
        "kind": FigureKind.CHART,
        "part": "data",
        "text": "| Month | Apples |\n|---|---|\n| Jan | 12 |",
        "html": "<table><tr><th>Month</th><th>Apples</th></tr><tr><td>Jan</td><td>12</td></tr></table>",
        "language": "en",
        "model": "PaddlePaddle/PaddleOCR-VL-1.6@unpinned",
        "image_sha256": "c" * 64,
        "width": 1040,
        "height": 1200,
        **changes,
    }
    producer = str(content.pop("producer", PRODUCER))
    return _row(FigureRow, page=1, producer=producer, **content)


def figure_reply_row() -> FigureReplyRow:
    return _row(
        FigureReplyRow,
        page=1,
        model="mlx-community/Qwen3.8-27B-4bit@unpinned",
        prompt_id="figures/describe@1",
        content='{"kind": "photograph", "description": "A bear."}',
        reasoning=None,
        finish_reason="stop",
        prompt_tokens=1200,
        completion_tokens=40,
        duration_s=12.5,
    )


def resolution_row(
    selected_parse_id: str = "f" * 64, page_no: int = 1, producer: str = PRODUCER
) -> ResolutionRow:
    return _row(
        ResolutionRow,
        page=page_no,
        producer=producer,
        page_no=page_no,
        candidates=(
            Candidate(reader="base", parse_id="e" * 64),
            Candidate(reader="paddleocr-vl", parse_id=selected_parse_id),
        ),
        scores=(PairScore(a="base", b="paddleocr-vl", sim=0.95),),
        selected_reader="paddleocr-vl",
        selected_parse_id=selected_parse_id,
        method="agree",
        needs_review=False,
    )


def review_row(resolution_id: str = "r" * 64) -> ReviewRow:
    return make_event(
        ReviewRow,
        doc_sha256=DOC,
        page_no=1,
        resolution_id=resolution_id,
        picked_reader="glm-ocr",
        picked_parse_id="g" * 64,
        reviewer="test",
        decided_at=NOW,
        note=None,
    )


def ledger_row() -> LedgerRow:
    return make_event(
        LedgerRow,
        stage="parse",
        unit_key=DOC,
        cache_key="k" * 64,
        run_id="run-1",
        status="ok",
        error_code=None,
        error_message=None,
        traceback_sha256=None,
        retryable=False,
        started_at=NOW,
        duration_s=2.0,
        pages=2,
        label="pdf",
        heads=(HeadSpec(entity="parse", key=DOC, producer=PRODUCER),),
    )


def run_row() -> RunRow:
    return make_event(
        RunRow,
        run_id="run-1",
        started_at=NOW,
        ended_at=None,
        argv=("c2m", "run"),
        version="0.1.0",
        config_json="{}",
        fingerprint_json="{}",
        counts_json="{}",
    )


def head_row() -> HeadRow:
    return HeadRow(entity="parse", key=DOC, producer=PRODUCER, run_id="run-1", updated_at=NOW)


def composition_row(*, producer: str = PRODUCER, text_sha256: str = "t" * 64) -> CompositionRow:
    return _row(
        CompositionRow,
        producer=producer,
        chars=42,
        blocks=2,
        sections=1,
        chunks=1,
        text_sha256=text_sha256,
        title="Chapter One",
        page_frames=(),
    )


def block_row(block_no: int = 0, text: str = "First paragraph.") -> BlockRow:
    return _row(
        BlockRow,
        page=1,
        block_no=block_no,
        section_no=0,
        element_ids=("e" * 64,),
        label="text",
        pages=(1,),
        text=text,
        norm_sha256="n" * 64,
        page_starts=(PageStart(page=1, start=0),),
    )


def section_row() -> SectionRow:
    return _row(
        SectionRow,
        section_no=1,
        parent_no=None,
        level=1,
        title="Chapter One",
        path=("Chapter One",),
        kind=SectionKind.BODY,
        first_block=0,
        last_block=1,
    )


def chunk_row() -> ChunkRow:
    return _row(
        ChunkRow,
        page=1,
        chunk_no=0,
        section_no=1,
        first_block=0,
        last_block=1,
        pages=(1,),
        text="Chapter One\n\nFirst paragraph.",
        norm_sha256="n" * 64,
    )


def language_row() -> LanguageRow:
    return _row(
        LanguageRow,
        page=1,
        chunk_no=0,
        chunk_id="c" * 64,
        language="en",
        confidence=0.99,
        hypotheses=(LanguageScore(language="en", probability=0.99),),
        script="Latin",
        composition=PRODUCER,
    )


def pii_row() -> PiiRow:
    return _row(
        PiiRow,
        page=1,
        block_no=0,
        block_id="b" * 64,
        kind=PiiKind.EMAIL,
        start=5,
        end=17,
        detector="regex",
        composition=PRODUCER,
    )


def sensitivity_row() -> SensitivityRow:
    return _row(
        SensitivityRow,
        level=SensitivityLevel.PERSONAL,
        reason="2.0 contact findings per 1,000 characters",
        counts=(KindCount(kind=PiiKind.EMAIL, count=2),),
        contact_density=2.0,
        composition=PRODUCER,
    )


def sensitivity_decision_row() -> SensitivityDecisionRow:
    return make_event(
        SensitivityDecisionRow,
        doc_sha256=DOC,
        level=SensitivityLevel.PUBLIC,
        decided_by="test",
        decided_at=NOW,
        note="test card numbers in a programming book",
    )


def quality_signals() -> QualitySignals:
    return QualitySignals(
        chars=100,
        letter_ratio=0.8,
        digit_ratio=0.05,
        punct_ratio=0.1,
        symbol_ratio=0.0,
        replacement_ratio=0.0,
        repetition=0.0,
        mean_word_chars=4.5,
    )


def quality_row() -> QualityRow:
    return _row(
        QualityRow, page=1, chunk_no=0, chunk_id="c" * 64, signals=quality_signals(), composition=PRODUCER
    )


def quality_score_row() -> QualityScoreRow:
    return _row(
        QualityScoreRow,
        page=1,
        chunk_no=0,
        chunk_id="c" * 64,
        composition=PRODUCER,
        classifier="edu-1",
        score=3.25,
    )


def sketch_row() -> SketchRow:
    return _row(SketchRow, shingle_chars=5, signature=(1, 2, (1 << 32) - 1), shingles=3, composition=PRODUCER)


def catalog_row(  # noqa: PLR0913
    *,
    title: str | None = "A Book",
    title_source: Literal["embedded", "heading"] | None = "embedded",
    authors: tuple[str, ...] = ("Ada Lovelace",),
    publisher: str | None = "Example Press",
    issued: str | None = "1843",
    language: str | None = "en",
) -> CatalogRow:
    return _row(
        CatalogRow,
        title=title,
        authors=authors,
        publisher=publisher,
        issued=issued,
        language=language,
        isbns=("9783161484100",),
        signals=(RightsSignal(kind="tdm_reservation", value="1", source="epub-opf"),),
        opted_out=True,
        errors=(),
        identifiers=(Identifier(scheme="isbn", value="9783161484100"),),
        aipref=AiPref(vocabulary=AIPREF_VOCABULARY, train_ai="n", ai_use=None, search=None),
        composition=PRODUCER,
        title_source=title_source,
        creator_tool="Hwp 2020 11.0.0.5178",
        pdf_producer="Hancom PDF 1.3.0.538",
        created="2019-05-01T09:00:00+09:00",
        modified=None,
        subject=None,
        keywords=("history", "pamphlets"),
    )


def work_row() -> WorkRow:
    return _row(WorkRow, work_id=DOC, members=1, split="train", near_members=1, composition=PRODUCER)


def duplicate_row() -> DuplicateRow:
    return make_object(
        DuplicateRow,
        producer=PRODUCER,
        lineage=lineage(),
        doc_a=DOC,
        doc_b="e" * 64,
        reason="near",
        similarity=0.91,
    )


def export_row() -> ExportRow:
    return make_event(
        ExportRow,
        export_id="x" * 64,
        profile="public",
        path="/library/exports/public/xxxxxxxxxxxxxxxx",
        rows=3,
        documents=(DOC,),
        works=1,
        chars=1200,
        files=(ExportFile(path="data/train-00000-of-00001.parquet", sha256="f" * 64, bytes=2048, rows=3),),
        signed_by=None,
    )


PASSAGE = "Chapter One\n\nThe press in town 12 printed 36 pamphlets that week."


def context_row(
    text: str = PASSAGE, *, profile: str = "research", producer: str = PRODUCER, composition: str = PRODUCER
) -> ContextRow:
    return _row(
        ContextRow,
        page=1,
        producer=producer,
        profile=profile,
        policy="v" * 64,
        composition=composition,
        annotations=Annotations(language=PRODUCER, pii=PRODUCER, quality=PRODUCER),
        context_no=0,
        text=text,
        text_sha256="s" * 64,
        chars=len(text),
        language="en",
        block_ids=("b" * 64, "c" * 64),
        block_starts=(0, 13),
        pages=(1,),
        redactions=0,
    )


def generation_row() -> GenerationRow:
    return make_object(
        GenerationRow,
        producer=PRODUCER,
        lineage=lineage(1),
        model="qwen3.8-27b@unpinned",
        prompt_id="q" * 64,
        seed=7,
        content="A rewritten passage.",
        reasoning=None,
        finish_reason="stop",
        prompt_tokens=120,
        completion_tokens=40,
        duration_s=1.5,
    )


def synthetic_text_row(
    context_id: str = "x" * 64, *, recipe: str = "rephrase", producer: str = PRODUCER, accepted: bool = True
) -> SyntheticTextRow:
    return _row(
        SyntheticTextRow,
        page=1,
        producer=producer,
        recipe=recipe,
        kind=RecipeKind.REPHRASE,
        context_id=context_id,
        sample=0,
        facets=(Facet(name="style", value="encyclopedia"),),
        text="Pamphlets, 36 of them, came from the press in town 12 that week.",
        language="en",
        language_score=0.98,
        quality=quality_signals(),
        generator_model="qwen3.8-27b",
        revision="unpinned",
        prompt_id="q" * 64,
        seed=7,
        generation_ids=("g" * 64,),
        finish_reason="stop",
        checks=(Check(name="finished", passed=True, detail=None),),
        accepted=accepted,
    )


def qa_pair_row(
    context_id: str = "x" * 64, *, recipe: str = "qa", producer: str = PRODUCER, accepted: bool = True
) -> QaPairRow:
    return _row(
        QaPairRow,
        page=1,
        producer=producer,
        recipe=recipe,
        context_id=context_id,
        sample=0,
        facets=(Facet(name="question", value="fact"),),
        question="How many pamphlets did the press in town 12 print?",
        answer="It printed 36 pamphlets that week.",
        short_answer="36 pamphlets",
        evidence=(Evidence(quote="The press in town 12 printed 36 pamphlets that week.", start=13, end=65),),
        language="en",
        generator_model="qwen3.8-27b",
        revision="unpinned",
        prompt_id="q" * 64,
        seed=7,
        generation_id="g" * 64,
        finish_reason="stop",
        checks=(Check(name="evidence", passed=True, detail=None),),
        accepted=accepted,
    )


def judgment_row() -> JudgmentRow:
    return _row(
        JudgmentRow,
        page=1,
        pair_id="a" * 64,
        judge="qwen3.8-27b@unpinned",
        judge_id="j" * 64,
        verdict=Check(name="supported", passed=True, detail="The evidence states the number."),
        generation_id="g" * 64,
    )


def vetting_row() -> VettingRow:
    return _row(
        VettingRow,
        page=1,
        candidate_id="a" * 64,
        check=Check(name="necessary", passed=True, detail="36 pamphlets"),
        model="qwen3.8-27b@unpinned",
        prompt_id="v" * 64,
        generation_id="g" * 64,
    )


def quality_label_row() -> QualityLabelRow:
    return _row(
        QualityLabelRow,
        page=1,
        chunk_id="c" * 64,
        rubric_id="r" * 64,
        model="gemma-4-26b-a4b@unpinned",
        score=4,
        reason="A clear guide to soil testing.",
        generation_id="g" * 64,
    )


def quality_classifier_row() -> QualityClassifierRow:
    return make_event(
        QualityClassifierRow,
        name="edu-1",
        rubric_id="r" * 64,
        labeller="gemma-4-26b-a4b@unpinned",
        labels=120,
        labels_sha256="l" * 64,
        trained_on=108,
        held_out=12,
        weights_sha256="w" * 64,
        features=LinearFeatures(),
        alpha=1.0,
        metrics=ClassifierMetrics(
            labels=12, mae=0.71, pearson=0.62, spearman=0.6, threshold=3, precision=0.8, recall=0.67, f1=0.73
        ),
        library="scikit-learn 1.9.1",
        trained_at=NOW,
    )


def label_row() -> LabelRow:
    return make_event(LabelRow, pair_id="a" * 64, supported=True, labelled_by="test", labelled_at=NOW)


def description_row(  # noqa: PLR0913
    *,
    producer: str = PRODUCER,
    text_sha256: str = "t" * 64,
    title: str | None = "The Pamphlets of Town 12",
    creators: tuple[str, ...] = ("Kim Minsu",),
    publisher: str | None = None,
    issued: str | None = None,
) -> DescriptionRow:
    return _row(
        DescriptionRow,
        page=1,
        producer=producer,
        text_sha256=text_sha256,
        composition=PRODUCER,
        title=title,
        creators=tuple(
            CreatorName(name=name, kind=CreatorKind.PERSON, role=CreatorRole.AUTHOR) for name in creators
        ),
        publisher=publisher,
        issued=issued,
        notes=None,
        model="qwen3.8-27b@unpinned",
        prompt_id="p" * 64,
        web=True,
        turns=3,
        prompt_tokens=4200,
        completion_tokens=380,
        calls=(
            ToolCall(
                tool="web_search",
                arguments='{"query":"town 12 pamphlets"}',
                outcome="ok",
                detail="W1 Pamphlets of Town 12 — Example Library",
            ),
        ),
        sources=(
            WebSource(
                ref="W1",
                kind="search",
                url="https://library.example/pamphlets",
                title="Pamphlets of Town 12",
                retrieved_at=NOW,
                content_sha256="w" * 64,
            ),
        ),
    )


def metadata_decision_row(  # noqa: PLR0913
    *,
    title: str | None = None,
    creators: tuple[CreatorName, ...] | None = None,
    publisher: str | None = None,
    issued: str | None = None,
    cleared: tuple[MetadataField, ...] = (),
    decided_at: datetime = NOW,
) -> MetadataDecisionRow:
    return make_event(
        MetadataDecisionRow,
        doc_sha256=DOC,
        title=title,
        creators=creators,
        publisher=publisher,
        issued=issued,
        cleared=cleared,
        decided_by="test",
        decided_at=decided_at,
        note="checked against the colophon",
    )


def metadata_write_row() -> MetadataWriteRow:
    record = WrittenRecord(
        title="The Pamphlets of Town 12",
        creators=(CreatorName(name="Kim Minsu", kind=CreatorKind.PERSON, role=CreatorRole.AUTHOR),),
        publisher=None,
        issued="1890",
        language="ko",
    )
    return make_event(
        MetadataWriteRow,
        doc_sha256=DOC,
        path="/library/inbox/pamphlets.pdf",
        action="write",
        before_sha256=DOC,
        after_sha256="a" * 64,
        original_bytes=10,
        appended_bytes=2048,
        record=record,
        record_sha256="r" * 64,
        written_by="test",
        written_at=NOW,
    )


def asset_row(  # noqa: PLR0913
    *,
    doc_sha256: str = DOC,
    parse_id: str | None = "p" * 64,
    anchor: str = "#/pictures/0",
    role: AssetRole = AssetRole.FIGURE,
    asset_sha256: str = "9" * 64,
    page_no: int | None = 1,
    caption_text: str = "Figure 1. Apples sold.",
) -> AssetRow:
    return _row(
        AssetRow,
        page=page_no,
        doc_sha256=doc_sha256,
        parse_id=parse_id,
        anchor=anchor,
        role=role,
        asset_sha256=asset_sha256,
        parent_page_sha256="8" * 64 if page_no is not None else None,
        mime_type="image/png",
        width=640,
        height=480,
        byte_size=12345,
        page_no=page_no,
        raw_bbox=NormBBox(l=0.1, t=0.2, r=0.8, b=0.7) if page_no is not None else None,
        crop_bbox=NormBBox(l=0.085, t=0.185, r=0.815, b=0.715) if page_no is not None else None,
        page_width_pt=612.0 if page_no is not None else None,
        page_height_pt=792.0 if page_no is not None else None,
        render_dpi=300 if page_no is not None else None,
        caption_text=caption_text,
        citing_element_refs=("#/texts/0",),
        structured_html=None,
        structured_latex=None,
        structured_table_md=None,
        svg_source=None,
        phash64="0123456789abcdef",
        entropy=4.2,
        blur_variance=180.5,
        aspect_ratio=1.3333,
        c2pa_mining_policy="unspecified",
        effective_rights="unspecified",
    )


def asset_owner_row(
    *, doc_sha256: str = DOC, asset_sha256: str = "9" * 64, role: AssetRole = AssetRole.FIGURE
) -> AssetOwnerRow:
    return _row(AssetOwnerRow, doc_sha256=doc_sha256, asset_sha256=asset_sha256, role=role)


SAMPLES: dict[TableName, Callable[[], Frozen]] = {
    "files": file_row,
    "documents": document_row,
    "rights": rights_row,
    "pages": page_row,
    "screens": screen_row,
    "parses": parse_row,
    "elements": element_row,
    "assets": asset_row,
    "asset_owners": asset_owner_row,
    "figures": figure_row,
    "figure_replies": figure_reply_row,
    "resolutions": resolution_row,
    "reviews": review_row,
    "ledger": ledger_row,
    "runs": run_row,
    "heads": head_row,
    "compositions": composition_row,
    "blocks": block_row,
    "sections": section_row,
    "chunks": chunk_row,
    "languages": language_row,
    "pii": pii_row,
    "sensitivity": sensitivity_row,
    "sensitivity_decisions": sensitivity_decision_row,
    "quality": quality_row,
    "quality_scores": quality_score_row,
    "sketches": sketch_row,
    "catalog": catalog_row,
    "works": work_row,
    "duplicates": duplicate_row,
    "exports": export_row,
    "contexts": context_row,
    "generations": generation_row,
    "synthetic_texts": synthetic_text_row,
    "qa_pairs": qa_pair_row,
    "descriptions": description_row,
    "metadata_decisions": metadata_decision_row,
    "metadata_writes": metadata_write_row,
    "judgments": judgment_row,
    "labels": label_row,
    "vettings": vetting_row,
    "quality_labels": quality_label_row,
    "quality_classifiers": quality_classifier_row,
}


def remake_event[E: EventRow](row: E, **changes: object) -> E:
    content: dict[str, Any] = {**row.model_dump(exclude={"id", "created_at"}), **changes}
    return make_event(type(row), **content)


def row_rights(  # noqa: PLR0913
    status: RightsStatus = RightsStatus.PUBLIC_DOMAIN,
    license_id: str | None = None,
    *,
    method: AcquisitionMethod | None = None,
    detail: str | None = None,
    jurisdiction: str | None = "US",
    evidence: str | None = "published 1890",
    path: AcquisitionPath | None = None,
    use_profile: UseProfile | None = None,
) -> RowRights:
    return RowRights(
        status=status,
        license=license_id,
        jurisdiction=jurisdiction,
        acquisition=Acquisition(method=method, detail=detail, path=path),
        use_profile=use_profile,
        evidence=evidence,
        last_checked=NOW.date(),
        opt_out=OptOut(
            reserved=False,
            signals=(
                RightsSignal.model_validate({"kind": "tdm_reservation", "value": "0", "source": "epub-opf"}),
            ),
            aipref=AiPref(vocabulary=AIPREF_VOCABULARY, train_ai=None, ai_use=None, search=None),
        ),
    )


FRAME = Frame(coord_origin="TOPLEFT", page_width=595.0, page_height=842.0, page_rotation=0, render_dpi=None)


def row_metadata(**changes: object) -> RowMetadata:
    metadata = RowMetadata(
        title="The Pamphlets of Town 12",
        creators=(CreatorName(name="Kim Minsu", kind=CreatorKind.PERSON, role=CreatorRole.AUTHOR),),
        publisher="Example Press",
        issued="1890",
        sources=MetadataSources(
            title=FieldSource.MODEL,
            creators=FieldSource.MODEL,
            publisher=FieldSource.HUMAN,
            issued=FieldSource.EMBEDDED,
        ),
        described_by="qwen3.8-27b@unpinned",
    )
    return metadata.model_copy(update=changes)


def export_record(
    split: str = "train", text: str = "row", rights: RowRights | None = None, *, language: str = "en"
) -> ExportRecord:
    return ExportRecord(
        id=record_id(DOC, text, None),
        text=text,
        doc_sha256=DOC,
        work_id=DOC,
        split=split,
        identifiers=(Identifier(scheme="isbn", value="9783161484100"),),
        metadata=row_metadata(),
        work_size=1,
        near_duplicate_count=0,
        captured_at=CAPTURED,
        created_at="1890",
        source=SOURCE,
        quality_score=None,
        chars=len(text),
        token_count=len(text.split()),
        tokenizer="o200k_base",
        language=language,
        language_script="Hang" if language == "ko" else "Latn",
        language_score=0.99,
        language_share=1.0,
        section_spans=(
            SectionSpan(
                title="Chapter One",
                level=1,
                depth=0,
                kind=SectionKind.BODY,
                start=0,
                end=len(text),
                language=language,
                language_script="Hang" if language == "ko" else "Latn",
                language_score=0.99,
                quality=quality_signals(),
            ),
        ),
        page_ends=(PageEnd(page=1, end=len(text)),),
        quality=RowQuality(signal_set=QUALITY_SIGNAL_SET, mean=quality_signals(), classifiers=(), topic=None),
        rights=rights or row_rights(),
        synthesis=None,
        flags=RowFlags(sensitivity=SensitivityLevel.PUBLIC, redactions=0),
        lineage=ExportLineage(
            sources=(
                ExportSource(doc_sha256=DOC, page=1, bbox_precision="page", char_span=(0, 3), frame=FRAME),
                ExportSource(doc_sha256=DOC),
            ),
            steps=(),
        ),
    )


def chosen_document(**changes: object) -> ChosenDocument:
    chosen = ChosenDocument(
        doc_sha256=DOC,
        work_id=DOC,
        split="train",
        media_type="pdf",
        chars=1000,
        language="en",
        identifiers=(),
        metadata=row_metadata(),
        work_size=2,
        near_duplicate_count=1,
        rights=row_rights(),
        sensitivity=SensitivityLevel.PUBLIC,
        frames={},
    )
    return replace(chosen, **changes)


@dataclass(frozen=True, slots=True)
class WordCounter:
    name: str = "words"

    def count(self, text: str) -> int:
        return len(text.split())


def signature(text: str, permutations: int = 128, seed: int = 0) -> tuple[int, ...]:
    return signature_of(shingle_hashes(text, 5), permutations=permutations, seed=seed)


def section_info(number: int, *, ancestors: tuple[int, ...] = (), title: str | None = None) -> SectionInfo:
    return SectionInfo(
        number=number,
        title=title if title is not None else f"Section {number}",
        level=len(ancestors) + 1,
        kind=SectionKind.BODY,
        ancestors=ancestors,
    )


def kept_block(  # noqa: PLR0913
    text: str,
    place: SectionInfo | int = 0,
    *,
    language: str = "en",
    score: float = 0.99,
    script: str | None = "Latin",
    quality: QualitySignals | None = None,
    page_starts: tuple[tuple[int, int], ...] = (),
) -> KeptBlock:
    return KeptBlock(
        text=text,
        section=section_info(place) if isinstance(place, int) else place,
        language=language,
        language_score=score,
        script=script,
        quality=quality,
        redactions=0,
        page_starts=page_starts,
        lineage=Lineage(sources=(SourceRef(doc_sha256=DOC),), steps=()),
        block_id="b" * 64,
    )
