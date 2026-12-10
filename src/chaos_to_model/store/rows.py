from datetime import UTC, datetime
from typing import ClassVar, Literal

from chaos_to_model.core.curation import FigureKind, PiiKind, SectionKind, SensitivityLevel
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.lineage import BBox, BBoxPrecision, Lineage
from chaos_to_model.core.metadata import CreatorKind, CreatorRole, MetadataField
from chaos_to_model.core.model import Frozen
from chaos_to_model.core.multimodal import AssetRole, MiningPolicy, NormBBox, Segment
from chaos_to_model.core.rights import AcquisitionMethod, AcquisitionPath, RightsStatus, UseProfile
from chaos_to_model.core.synthesis import RecipeKind
from chaos_to_model.store.arrow import Int32, LargeStr

_PLACEHOLDER = "0" * 64
_OBJECT_IDENTITY_EXCLUDES = {
    "id": True,
    "producer": True,
    "created_at": True,
    "lineage": {"steps": {"__all__": {"run_id"}}},
}
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

_BY_DOCUMENT = ("doc_sha256",)


class ObjectRow(Frozen):
    indexed: ClassVar[tuple[str, ...]] = ()

    id: str
    producer: str
    lineage: Lineage
    created_at: datetime


class EventRow(Frozen):
    indexed: ClassVar[tuple[str, ...]] = ()

    id: str
    created_at: datetime


class HeadRow(Frozen):
    indexed: ClassVar[tuple[str, ...]] = ()

    entity: str
    key: str
    producer: str
    run_id: str
    updated_at: datetime


class Triage(Frozen):
    verdict: Literal["accepted", "quarantined"]
    reason: str | None
    detail: str | None


class ScriptCount(Frozen):
    script: str
    count: int


class PageFeatures(Frozen):
    char_count: int
    text_area_ratio: float
    image_area_ratio: float
    image_count: int
    replacement_char_ratio: float
    script_hist: tuple[ScriptCount, ...]
    invisible_chars: int
    offpage_chars: int
    tiny_font_chars: int


class SuspiciousLine(Frozen):
    line: Int32
    text: str


class PageRange(Frozen):
    first: Int32
    last: Int32


class PageSummary(Frozen):
    page_no: Int32
    ocr_score: float | None
    layout_score: float | None
    has_table: bool
    has_formula: bool
    char_count: int
    dominant_script: str | None


class Candidate(Frozen):
    reader: str
    parse_id: str


class PairScore(Frozen):
    a: str
    b: str
    sim: float


class HeadSpec(Frozen):
    entity: str
    key: str
    producer: str


class PageStart(Frozen):
    page: Int32
    start: int


class PageFrame(Frozen):
    page: Int32
    width: float
    height: float
    rotation: Int32
    render_dpi: float | None


class LanguageScore(Frozen):
    language: str
    probability: float


class KindCount(Frozen):
    kind: PiiKind
    count: int


class QualitySignals(Frozen):
    chars: int
    letter_ratio: float
    digit_ratio: float
    punct_ratio: float
    symbol_ratio: float
    replacement_ratio: float
    repetition: float
    mean_word_chars: float | None


type SignalKind = Literal[
    "tdm_reservation",
    "tdm_policy",
    "ai_training",
    "ai_generative_training",
    "ai_inference",
    "data_mining",
    "robots",
    "license",
    "public_domain",
    "copyright",
    "rights_marked",
]


class RightsSignal(Frozen):
    kind: SignalKind
    value: str
    source: str


type IdentifierScheme = Literal["isbn", "oclc", "lccn"]


class Identifier(Frozen):
    scheme: IdentifierScheme
    value: str


type Preference = Literal["y", "n"]


class AiPref(Frozen):
    vocabulary: str
    train_ai: Preference | None
    ai_use: Preference | None
    search: Preference | None


class ExportFile(Frozen):
    path: str
    sha256: str
    bytes: int
    rows: int | None


class Facet(Frozen):
    name: str
    value: str


class Check(Frozen):
    name: str
    passed: bool
    detail: str | None


class Annotations(Frozen):
    language: str
    pii: str
    quality: str


class Evidence(Frozen):
    quote: str
    start: int
    end: int


class CreatorName(Frozen):
    name: str
    kind: CreatorKind | None
    role: CreatorRole


class ToolCall(Frozen):
    tool: str
    arguments: str
    outcome: Literal["ok", "rejected"]
    detail: str


class WebSource(Frozen):
    ref: str
    kind: Literal["search", "page"]
    url: str
    title: str | None
    retrieved_at: datetime
    content_sha256: str


class WrittenRecord(Frozen):
    title: str | None
    creators: tuple[CreatorName, ...]
    publisher: str | None
    issued: str | None
    language: str | None


class FileRow(ObjectRow):
    path: str
    size: int
    mtime_ns: str
    doc_sha256: str
    edition_sha256: str | None


class DocumentRow(ObjectRow):
    doc_sha256: str
    media_type: str
    size: int
    triage: Triage
    page_count: Int32 | None
    pdf_permissions: int | None


class RightsRow(EventRow):
    doc_sha256: str
    status: RightsStatus
    license: str | None
    acquisition: str | None
    evidence: str | None
    note: str | None
    asserted_by: str
    asserted_at: datetime
    jurisdiction: str | None
    acquisition_method: AcquisitionMethod | None
    acquisition_path: AcquisitionPath | None
    use_profile: UseProfile | None
    destroyed_at: datetime | None


class PageRow(ObjectRow):
    doc_sha256: str
    page_no: Int32
    width_pt: float
    height_pt: float
    rotation: Int32
    features: PageFeatures
    flags: tuple[str, ...]
    route: Literal["standard", "force_ocr"]
    route_reason: str


class ScreenRow(ObjectRow):
    doc_sha256: str
    page_no: Int32
    selected_by: Literal["flag", "sample"]
    hidden_score: float
    verdict: Literal["clean", "suspicious"]
    suspicious: tuple[SuspiciousLine, ...]


class ParseRow(ObjectRow):
    doc_sha256: str
    route: str
    reader: str | None
    page_range: PageRange | None
    status: Literal["success", "partial_success"]
    errors: tuple[str, ...]
    docling_json: LargeStr
    page_summaries: tuple[PageSummary, ...]
    duration_s: float


class ElementRow(ObjectRow):
    indexed = _BY_DOCUMENT

    parse_id: str
    doc_sha256: str
    page_no: Int32 | None
    seq: Int32
    self_ref: str
    parent_ref: str | None
    label: str
    content_layer: str
    text: str
    level: Int32 | None
    html: str | None
    latex: str | None
    bbox: BBox | None
    bbox_precision: BBoxPrecision
    char_span: tuple[int, int] | None
    picture_ref: str | None


class AssetRow(ObjectRow):
    indexed = _BY_DOCUMENT

    doc_sha256: str
    parse_id: str | None
    anchor: str
    role: AssetRole
    asset_sha256: str
    parent_page_sha256: str | None
    mime_type: Literal["image/png", "image/webp", "image/jpeg"]
    width: Int32
    height: Int32
    byte_size: int
    page_no: Int32 | None
    raw_bbox: NormBBox | None
    crop_bbox: NormBBox | None
    page_width_pt: float | None
    page_height_pt: float | None
    render_dpi: Int32 | None
    caption_text: str
    citing_element_refs: tuple[str, ...]
    structured_html: LargeStr | None
    structured_latex: LargeStr | None
    structured_table_md: LargeStr | None
    svg_source: LargeStr | None
    phash64: str
    entropy: float
    blur_variance: float
    aspect_ratio: float
    c2pa_mining_policy: MiningPolicy
    effective_rights: MiningPolicy


class AssetOwnerRow(ObjectRow):
    indexed = _BY_DOCUMENT

    doc_sha256: str
    asset_sha256: str
    role: AssetRole


class FigureRow(ObjectRow):
    indexed = _BY_DOCUMENT

    doc_sha256: str
    parse_id: str
    anchor: str
    page_no: Int32 | None
    bbox: BBox | None
    kind: FigureKind
    part: Literal["description", "data"]
    text: str
    html: str | None
    language: str | None
    model: str
    image_sha256: str
    width: Int32
    height: Int32


class FigureReplyRow(ObjectRow):
    indexed = _BY_DOCUMENT

    doc_sha256: str
    model: str
    prompt_id: str
    content: LargeStr
    reasoning: LargeStr | None
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    duration_s: float


class ResolutionRow(ObjectRow):
    doc_sha256: str
    page_no: Int32
    candidates: tuple[Candidate, ...]
    scores: tuple[PairScore, ...]
    selected_reader: str
    selected_parse_id: str
    method: Literal["agree", "majority", "review"]
    needs_review: bool


class ReviewRow(EventRow):
    doc_sha256: str
    page_no: Int32
    resolution_id: str
    picked_reader: str
    picked_parse_id: str
    reviewer: str
    decided_at: datetime
    note: str | None


class LedgerRow(EventRow):
    stage: str
    unit_key: str
    cache_key: str
    run_id: str
    status: Literal["ok", "failed"]
    error_code: str | None
    error_message: str | None
    traceback_sha256: str | None
    retryable: bool
    started_at: datetime
    duration_s: float
    pages: int | None
    label: str | None
    heads: tuple[HeadSpec, ...]


class RunRow(EventRow):
    run_id: str
    started_at: datetime
    ended_at: datetime | None
    argv: tuple[str, ...]
    version: str
    config_json: LargeStr
    fingerprint_json: str
    counts_json: str


class CompositionRow(ObjectRow):
    doc_sha256: str
    chars: int
    blocks: Int32
    sections: Int32
    chunks: Int32
    text_sha256: str
    title: str | None
    page_frames: tuple[PageFrame, ...] | None


class BlockRow(ObjectRow):
    indexed = _BY_DOCUMENT

    doc_sha256: str
    block_no: Int32
    section_no: Int32
    element_ids: tuple[str, ...]
    label: str
    pages: tuple[Int32, ...]
    text: str
    norm_sha256: str
    page_starts: tuple[PageStart, ...] | None
    segments: tuple[Segment, ...] | None = None
    asset_ids: tuple[str, ...] | None = None


class SectionRow(ObjectRow):
    doc_sha256: str
    section_no: Int32
    parent_no: Int32 | None
    level: Int32
    title: str | None
    path: tuple[str, ...]
    kind: SectionKind
    first_block: Int32
    last_block: Int32


class ChunkRow(ObjectRow):
    indexed = _BY_DOCUMENT

    doc_sha256: str
    chunk_no: Int32
    section_no: Int32
    first_block: Int32
    last_block: Int32
    pages: tuple[Int32, ...]
    text: str
    norm_sha256: str
    segments: tuple[Segment, ...] | None = None
    asset_ids: tuple[str, ...] | None = None


class LanguageRow(ObjectRow):
    indexed = _BY_DOCUMENT

    doc_sha256: str
    chunk_no: Int32
    chunk_id: str
    language: str
    confidence: float
    hypotheses: tuple[LanguageScore, ...]
    script: str | None
    composition: str | None


class PiiRow(ObjectRow):
    indexed = _BY_DOCUMENT

    doc_sha256: str
    block_no: Int32
    block_id: str
    kind: PiiKind
    start: Int32
    end: Int32
    detector: str
    composition: str | None


class SensitivityRow(ObjectRow):
    doc_sha256: str
    level: SensitivityLevel
    reason: str
    counts: tuple[KindCount, ...]
    contact_density: float
    composition: str | None


class SensitivityDecisionRow(EventRow):
    doc_sha256: str
    level: SensitivityLevel
    decided_by: str
    decided_at: datetime
    note: str


class QualityRow(ObjectRow):
    indexed = _BY_DOCUMENT

    doc_sha256: str
    chunk_no: Int32
    chunk_id: str
    signals: QualitySignals
    composition: str | None
    score: float | None = None
    classifier: str | None = None


class QualityScoreRow(ObjectRow):
    indexed = _BY_DOCUMENT

    doc_sha256: str
    chunk_no: Int32
    chunk_id: str
    composition: str | None
    classifier: str
    score: float


class QualityLabelRow(ObjectRow):
    indexed = _BY_DOCUMENT

    doc_sha256: str
    chunk_id: str
    rubric_id: str
    model: str
    score: Int32 | None
    reason: str | None
    generation_id: str | None


class LinearFeatures(Frozen):
    ngram_min: Int32 = 2
    ngram_max: Int32 = 5
    n_features: Int32 = 1 << 20
    lowercase: bool = True


class ClassifierMetrics(Frozen):
    labels: Int32
    mae: float
    pearson: float | None
    spearman: float | None
    threshold: Int32
    precision: float | None
    recall: float | None
    f1: float | None


class QualityClassifierRow(EventRow):
    name: str
    rubric_id: str
    labeller: str
    labels: Int32
    labels_sha256: str
    trained_on: Int32
    held_out: Int32
    weights_sha256: str
    features: LinearFeatures
    alpha: float
    metrics: ClassifierMetrics | None
    library: str
    trained_at: datetime


class SketchRow(ObjectRow):
    doc_sha256: str
    shingle_chars: Int32
    signature: tuple[int, ...]
    shingles: int
    composition: str | None


class CatalogRow(ObjectRow):
    doc_sha256: str
    title: str | None
    authors: tuple[str, ...]
    publisher: str | None
    issued: str | None
    language: str | None
    isbns: tuple[str, ...]
    signals: tuple[RightsSignal, ...]
    opted_out: bool
    errors: tuple[str, ...]
    identifiers: tuple[Identifier, ...] | None
    aipref: AiPref | None
    composition: str | None
    title_source: Literal["embedded", "heading"] | None
    creator_tool: str | None
    pdf_producer: str | None
    created: str | None
    modified: str | None
    subject: str | None
    keywords: tuple[str, ...] | None


class WorkRow(ObjectRow):
    doc_sha256: str
    work_id: str
    members: Int32
    split: str
    near_members: Int32 | None
    composition: str | None


class DuplicateRow(ObjectRow):
    doc_a: str
    doc_b: str
    reason: Literal["exact", "near", "isbn", "visual_exact", "visual_near"]
    similarity: float


class ContextRow(ObjectRow):
    indexed = _BY_DOCUMENT

    doc_sha256: str
    profile: str
    policy: str
    composition: str
    annotations: Annotations
    context_no: Int32
    text: str
    text_sha256: str
    chars: int
    language: str
    block_ids: tuple[str, ...]
    block_starts: tuple[int, ...]
    pages: tuple[Int32, ...]
    redactions: int
    segments: tuple[Segment, ...] | None = None
    asset_ids: tuple[str, ...] | None = None


class GenerationRow(ObjectRow):
    indexed = ("producer",)

    model: str
    prompt_id: str
    seed: int
    content: LargeStr
    reasoning: LargeStr | None
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    duration_s: float


class SyntheticTextRow(ObjectRow):
    recipe: str
    kind: RecipeKind
    context_id: str
    doc_sha256: str
    sample: Int32
    facets: tuple[Facet, ...]
    text: str
    language: str
    language_score: float
    quality: QualitySignals
    generator_model: str
    revision: str
    prompt_id: str
    seed: int
    generation_ids: tuple[str, ...]
    finish_reason: str | None
    checks: tuple[Check, ...]
    accepted: bool


class QaPairRow(ObjectRow):
    indexed = _BY_DOCUMENT

    recipe: str
    context_id: str
    doc_sha256: str
    sample: Int32
    facets: tuple[Facet, ...]
    question: str
    answer: str
    short_answer: str | None
    evidence: tuple[Evidence, ...]
    language: str
    generator_model: str
    revision: str
    prompt_id: str
    seed: int
    generation_id: str
    finish_reason: str | None
    checks: tuple[Check, ...]
    accepted: bool
    rationale: str | None = None
    partner_context_id: str | None = None
    partner_doc_sha256: str | None = None
    partner_evidence: tuple[Evidence, ...] | None = None


class JudgmentRow(ObjectRow):
    indexed = _BY_DOCUMENT

    pair_id: str
    doc_sha256: str
    judge: str
    judge_id: str
    verdict: Check
    generation_id: str
    votes: tuple[Check, ...] | None = None
    correct: Check | None = None


class VettingRow(ObjectRow):
    indexed = _BY_DOCUMENT

    candidate_id: str
    doc_sha256: str
    check: Check
    model: str
    prompt_id: str
    generation_id: str | None


class LabelRow(EventRow):
    pair_id: str
    supported: bool | None
    labelled_by: str
    labelled_at: datetime
    correct: bool | None = None


class ExportRow(EventRow):
    export_id: str
    profile: str
    path: str
    rows: int
    documents: tuple[str, ...]
    works: int
    chars: int
    files: tuple[ExportFile, ...]
    signed_by: str | None


class DescriptionRow(ObjectRow):
    indexed = _BY_DOCUMENT

    doc_sha256: str
    text_sha256: str
    composition: str
    title: str | None
    creators: tuple[CreatorName, ...]
    publisher: str | None
    issued: str | None
    notes: str | None
    model: str
    prompt_id: str
    web: bool
    turns: Int32
    prompt_tokens: int
    completion_tokens: int
    calls: tuple[ToolCall, ...]
    sources: tuple[WebSource, ...]


class MetadataDecisionRow(EventRow):
    doc_sha256: str
    title: str | None
    creators: tuple[CreatorName, ...] | None
    publisher: str | None
    issued: str | None
    cleared: tuple[MetadataField, ...]
    decided_by: str
    decided_at: datetime
    note: str


class MetadataWriteRow(EventRow):
    indexed = ("after_sha256",)

    doc_sha256: str
    path: str
    action: Literal["write", "restore"]
    before_sha256: str
    after_sha256: str
    original_bytes: int
    appended_bytes: int
    record: WrittenRecord | None
    record_sha256: str | None
    written_by: str
    written_at: datetime


type TableName = Literal[
    "files",
    "documents",
    "rights",
    "pages",
    "screens",
    "parses",
    "elements",
    "assets",
    "asset_owners",
    "figures",
    "figure_replies",
    "resolutions",
    "reviews",
    "ledger",
    "runs",
    "heads",
    "compositions",
    "blocks",
    "sections",
    "chunks",
    "languages",
    "pii",
    "sensitivity",
    "sensitivity_decisions",
    "quality",
    "quality_scores",
    "sketches",
    "catalog",
    "works",
    "duplicates",
    "exports",
    "contexts",
    "generations",
    "synthetic_texts",
    "qa_pairs",
    "descriptions",
    "metadata_decisions",
    "metadata_writes",
    "judgments",
    "labels",
    "vettings",
    "quality_labels",
    "quality_classifiers",
]

TABLES: dict[TableName, type[ObjectRow | EventRow | HeadRow]] = {
    "files": FileRow,
    "documents": DocumentRow,
    "rights": RightsRow,
    "pages": PageRow,
    "screens": ScreenRow,
    "parses": ParseRow,
    "elements": ElementRow,
    "assets": AssetRow,
    "asset_owners": AssetOwnerRow,
    "figures": FigureRow,
    "figure_replies": FigureReplyRow,
    "resolutions": ResolutionRow,
    "reviews": ReviewRow,
    "ledger": LedgerRow,
    "runs": RunRow,
    "heads": HeadRow,
    "compositions": CompositionRow,
    "blocks": BlockRow,
    "sections": SectionRow,
    "chunks": ChunkRow,
    "languages": LanguageRow,
    "pii": PiiRow,
    "sensitivity": SensitivityRow,
    "sensitivity_decisions": SensitivityDecisionRow,
    "quality": QualityRow,
    "quality_scores": QualityScoreRow,
    "sketches": SketchRow,
    "catalog": CatalogRow,
    "works": WorkRow,
    "duplicates": DuplicateRow,
    "exports": ExportRow,
    "contexts": ContextRow,
    "generations": GenerationRow,
    "synthetic_texts": SyntheticTextRow,
    "qa_pairs": QaPairRow,
    "descriptions": DescriptionRow,
    "metadata_decisions": MetadataDecisionRow,
    "metadata_writes": MetadataWriteRow,
    "judgments": JudgmentRow,
    "labels": LabelRow,
    "vettings": VettingRow,
    "quality_labels": QualityLabelRow,
    "quality_classifiers": QualityClassifierRow,
}

_KIND: dict[type[Frozen], TableName] = {model: name for name, model in TABLES.items()}


def utcnow() -> datetime:
    return datetime.now(UTC)


def make_object[O: ObjectRow](model: type[O], /, *, producer: str, **content: object) -> O:
    draft = model.model_validate({**content, "id": _PLACEHOLDER, "producer": producer, "created_at": _EPOCH})
    payload = draft.model_dump(mode="json", exclude=_OBJECT_IDENTITY_EXCLUDES)
    row_id = digest_of({"kind": _KIND[model], "producer": producer, "content": payload})
    return draft.model_copy(update={"id": row_id, "created_at": utcnow()})


def make_event[E: EventRow](model: type[E], /, *, id: str | None = None, **content: object) -> E:  # noqa: A002
    draft = model.model_validate({**content, "id": id or _PLACEHOLDER, "created_at": _EPOCH})
    if id is None:
        payload = draft.model_dump(mode="json", exclude={"id", "created_at"})
        draft = draft.model_copy(update={"id": digest_of({"kind": _KIND[model], "content": payload})})
    return draft.model_copy(update={"created_at": utcnow()})
