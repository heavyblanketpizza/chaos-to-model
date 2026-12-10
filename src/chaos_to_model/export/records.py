import hashlib
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from itertools import groupby
from pathlib import PurePath
from types import MappingProxyType
from typing import Literal, NamedTuple, Protocol, Self

from pydantic import model_validator

from chaos_to_model.adapters.phones import find_phones
from chaos_to_model.core.curation import QUALITY_SIGNAL_SET, SEPARATOR, PiiKind, SectionKind, SensitivityLevel
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.lineage import Lineage, SourceRef, Step
from chaos_to_model.core.metadata import FieldSource, MetadataField, parse_issued
from chaos_to_model.core.model import Frozen
from chaos_to_model.core.multimodal import Segment
from chaos_to_model.core.rights import (
    AcquisitionMethod,
    AcquisitionPath,
    RightsStatus,
    UseProfile,
    derivative_clause,
)
from chaos_to_model.identifiers import find_identifiers
from chaos_to_model.scripts import dominant_script, iso15924_of
from chaos_to_model.store.arrow import LargeStr
from chaos_to_model.store.rows import (
    AiPref,
    CreatorName,
    Identifier,
    QualitySignals,
    RightsSignal,
    SectionRow,
    SyntheticTextRow,
)

EXPORT_VERSION = 8

PLACEHOLDERS: Mapping[PiiKind, str] = MappingProxyType(
    {
        PiiKind.EMAIL: "[EMAIL]",
        PiiKind.PHONE: "[PHONE]",
        PiiKind.IP_ADDRESS: "[IP]",
        PiiKind.PAYMENT_CARD: "[CARD]",
        PiiKind.IBAN: "[IBAN]",
        PiiKind.KR_RRN: "[NATIONAL_ID]",
        PiiKind.US_SSN: "[NATIONAL_ID]",
        PiiKind.PASSPORT_MRZ: "[MRZ]",
    }
)

_QUAD = 8

CHAR_SPAN = (
    "Unicode code points of the reader's item text (Docling's TextItem.text) before compose normalized it, "
    "[start, end); never an offset into a row's text"
)
ROTATION = "displayed"
METADATA_ISSUED = "EDTF level 0 (YYYY, YYYY-MM, YYYY-MM-DD)"
SOURCE_HEX = 16


class SectionSpan(Frozen):
    title: str | None
    level: int
    depth: int
    kind: SectionKind
    start: int
    end: int
    language: str
    language_script: str | None
    language_score: float
    quality: QualitySignals | None


class PageEnd(Frozen):
    page: int
    end: int


class ClassifierScore(Frozen):
    classifier_id: str
    version: str
    score: float
    bucket: int | None


class TopicLabel(Frozen):
    classifier_id: str
    version: str
    label: str
    score: float


class RowQuality(Frozen):
    signal_set: str
    mean: QualitySignals
    classifiers: tuple[ClassifierScore, ...]
    topic: TopicLabel | None


class Acquisition(Frozen):
    method: AcquisitionMethod | None
    detail: str | None
    path: AcquisitionPath | None = None


class OptOut(Frozen):
    reserved: bool
    signals: tuple[RightsSignal, ...]
    aipref: AiPref


class RowRights(Frozen):
    status: RightsStatus
    license: str | None
    jurisdiction: str | None
    acquisition: Acquisition
    evidence: str | None
    last_checked: date
    opt_out: OptOut
    use_profile: UseProfile | None = None


class Synthesis(Frozen):
    kind: str
    generator_model: str
    revision: str
    prompt_id: str
    seed: int | None
    source_ids: tuple[str, ...]
    finish_reason: str | None
    generator_license: str | None = None
    derivative_clause: bool | None = None


class MetadataSources(Frozen):
    title: FieldSource | None
    creators: FieldSource | None
    publisher: FieldSource | None
    issued: FieldSource | None

    @property
    def described(self) -> bool:
        return FieldSource.MODEL in (self.title, self.creators, self.publisher, self.issued)


class RowMetadata(Frozen):
    title: str | None
    creators: tuple[CreatorName, ...]
    publisher: str | None
    issued: str | None
    sources: MetadataSources
    described_by: str | None


class RowFlags(Frozen):
    sensitivity: SensitivityLevel
    redactions: int


class Frame(Frozen):
    coord_origin: Literal["TOPLEFT"]
    page_width: float
    page_height: float
    page_rotation: int
    render_dpi: float | None


class ExportSource(SourceRef):
    frame: Frame | None = None
    quad: tuple[float, ...] | None = None

    @model_validator(mode="after")
    def _quad(self) -> Self:
        if self.quad is not None and len(self.quad) != _QUAD:
            raise ValueError(f"a quad has eight coordinates, got {len(self.quad)}")
        return self


class ExportLineage(Frozen):
    sources: tuple[ExportSource, ...]
    steps: tuple[Step, ...]


class HfImage(Frozen):
    bytes: bytes
    path: str


class ExportBlock(Frozen):
    type: Literal["text", "image"]
    text: str | None = None
    image_index: int | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.type == "text":
            if self.text is None or self.image_index is not None:
                raise ValueError("text export block requires text and no image_index")
            return self
        if self.image_index is None or self.image_index < 0 or self.text is not None:
            raise ValueError("image export block requires non-negative image_index and no text")
        return self


class ExportRecord(Frozen):
    id: str
    text: LargeStr
    doc_sha256: str
    work_id: str
    split: str
    identifiers: tuple[Identifier, ...]
    metadata: RowMetadata | None
    work_size: int
    near_duplicate_count: int
    captured_at: datetime | None
    created_at: str | None
    source: str | None
    quality_score: float | None
    chars: int
    token_count: int
    tokenizer: str
    language: str
    language_script: str | None
    language_score: float
    language_share: float
    section_spans: tuple[SectionSpan, ...]
    page_ends: tuple[PageEnd, ...]
    quality: RowQuality
    rights: RowRights
    synthesis: Synthesis | None
    flags: RowFlags
    lineage: ExportLineage
    blocks: tuple[ExportBlock, ...] | None = None
    images: tuple[HfImage, ...] | None = None


@dataclass(frozen=True, slots=True)
class ChosenDocument:
    doc_sha256: str
    work_id: str
    split: str
    media_type: str
    chars: int
    language: str | None
    identifiers: tuple[Identifier, ...]
    metadata: RowMetadata
    work_size: int
    near_duplicate_count: int
    rights: RowRights
    sensitivity: SensitivityLevel
    frames: Mapping[int, Frame]
    captured_at: datetime | None = None
    source: str | None = None
    created: str | None = None
    destroyed: bool = False
    asset_count: int = 0


def captured_at_of(mtime_ns: int) -> datetime:
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=mtime_ns // 1000)


def source_of(path: str) -> str:
    return hashlib.sha256(str(PurePath(path).parent).encode()).hexdigest()[:SOURCE_HEX]


def created_at_of(metadata: RowMetadata | None, created: str | None, today: date | None) -> str | None:
    if metadata is None:
        return None
    if metadata.issued is not None:
        return metadata.issued
    if created is None or today is None:
        return created
    return parse_issued(created, today=today)


@dataclass(frozen=True, slots=True)
class SectionInfo:
    number: int
    title: str | None
    level: int
    kind: SectionKind
    ancestors: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class KeptBlock:
    text: str
    section: SectionInfo
    language: str
    language_score: float
    script: str | None
    quality: QualitySignals | None
    redactions: int
    page_starts: tuple[tuple[int, int], ...]
    lineage: Lineage
    block_id: str
    quality_score: float | None = None
    segments: tuple[Segment, ...] | None = None
    asset_ids: tuple[str, ...] | None = None


class TokenCounter(Protocol):
    @property
    def name(self) -> str: ...

    def count(self, text: str) -> int: ...


def record_id(
    doc_sha256: str, text: str, synthesis: Synthesis | None, *, image_paths: Sequence[str] = ()
) -> str:
    payload: dict[str, object] = {"doc_sha256": doc_sha256, "text": text}
    if synthesis is not None:
        payload.update(
            {
                "generator_model": synthesis.generator_model,
                "revision": synthesis.revision,
                "prompt_id": synthesis.prompt_id,
            }
        )
    if image_paths:
        payload["images"] = list(image_paths)
    return digest_of(payload)


class Redacted(NamedTuple):
    text: str
    replaced: int
    offsets: tuple[int, ...]


def redact(
    text: str,
    findings: Iterable[tuple[int, int, PiiKind]],
    kinds: frozenset[PiiKind],
    *,
    offsets: Sequence[int] = (),
) -> Redacted:
    replaced, moved = 0, list(offsets)
    for start, end, kind in sorted(findings, key=lambda finding: finding[0], reverse=True):
        if kind not in kinds:
            continue
        placeholder = PLACEHOLDERS[kind]
        text = text[:start] + placeholder + text[end:]
        shift = len(placeholder) - (end - start)
        moved = [
            offset + shift if offset >= end else start + len(placeholder) if offset > start else offset
            for offset in moved
        ]
        replaced += 1
    return Redacted(text, replaced, tuple(moved))


def redact_segments(
    text: str,
    segments: tuple[Segment, ...] | None,
    findings: Iterable[tuple[int, int, PiiKind]],
    kinds: frozenset[PiiKind],
) -> tuple[Segment, ...] | None:
    if segments is None or not kinds:
        return segments
    active = [(start, end, kind) for start, end, kind in findings if kind in kinds]
    if not active:
        return segments
    updated: list[Segment] = []
    pos = 0
    for segment in segments:
        if segment.kind != "text" or not segment.text:
            updated.append(segment)
            continue
        idx = text.find(segment.text, pos)
        if idx >= 0:
            seg_end = idx + len(segment.text)
            local = [
                (max(start, idx) - idx, min(end, seg_end) - idx, kind)
                for start, end, kind in active
                if start < seg_end and end > idx
            ]
            pos = seg_end
            if local:
                updated.append(segment.model_copy(update={"text": redact(segment.text, local, kinds).text}))
            else:
                updated.append(segment)
        else:
            new_text = segment.text
            for start, end, kind in sorted(active, key=lambda item: item[1] - item[0], reverse=True):
                raw = text[start:end]
                if raw:
                    new_text = new_text.replace(raw, PLACEHOLDERS[kind])
            updated.append(
                segment.model_copy(update={"text": new_text}) if new_text != segment.text else segment
            )
    return tuple(updated)


def section_ancestors(sections: Iterable[SectionRow]) -> dict[int, tuple[int, ...]]:
    parents = {section.section_no: section.parent_no for section in sections}

    def chain(number: int) -> tuple[int, ...]:
        found: list[int] = []
        while (parent := parents.get(number)) is not None:
            found.append(parent)
            number = parent
        return tuple(reversed(found))

    return {number: chain(number) for number in parents}


def block_starts(blocks: Sequence[KeptBlock]) -> list[int]:
    starts: list[int] = []
    offset = 0
    for block in blocks:
        starts.append(offset)
        offset += len(block.text) + len(SEPARATOR)
    return starts


def row_top(block: KeptBlock, present: set[int]) -> int:
    return next((number for number in block.section.ancestors if number in present), block.section.number)


def group_units(
    blocks: Sequence[KeptBlock], *, unit: Literal["document", "section"], min_chars: int
) -> list[list[KeptBlock]]:
    if not blocks:
        return []
    if unit == "document":
        return [list(blocks)]
    present = {block.section.number for block in blocks}
    units: list[list[KeptBlock]] = []
    pending: list[KeptBlock] = []
    for _, section in groupby(blocks, key=lambda block: row_top(block, present)):
        pending.extend(section)
        if joined_length(pending) >= min_chars:
            units.append(pending)
            pending = []
    if pending:
        if units:
            units[-1].extend(pending)
        else:
            units.append(pending)
    return units


def joined_length(blocks: Sequence[KeptBlock]) -> int:
    return sum(len(block.text) for block in blocks) + len(SEPARATOR) * max(len(blocks) - 1, 0)


def section_spans(blocks: Sequence[KeptBlock]) -> tuple[SectionSpan, ...]:
    present = {block.section.number for block in blocks}
    runs: list[tuple[int, list[KeptBlock]]] = []
    for offset, block in zip(block_starts(blocks), blocks, strict=True):
        if runs and runs[-1][1][-1].section.number == block.section.number:
            runs[-1][1].append(block)
        else:
            runs.append((offset, [block]))
    length = joined_length(blocks)
    spans: list[SectionSpan] = []
    for (start, run), end in zip(runs, [*(start for start, _ in runs[1:]), length], strict=True):
        info = run[0].section
        summary = language_summary(language_parts(run))
        quality = [(len(block.text), block.quality) for block in run if block.quality is not None]
        spans.append(
            SectionSpan(
                title=info.title,
                level=info.level,
                depth=sum(number in present for number in info.ancestors),
                kind=info.kind,
                start=start,
                end=end,
                language=summary.language,
                language_script=summary.script,
                language_score=summary.score,
                quality=weighted_quality(quality) if quality else None,
            )
        )
    return tuple(spans)


def page_ends(blocks: Sequence[KeptBlock]) -> tuple[PageEnd, ...]:
    begins: list[tuple[int, int]] = []
    for offset, block in zip(block_starts(blocks), blocks, strict=True):
        for page, start in block.page_starts:
            if begins and page <= begins[-1][0]:
                continue
            if begins and offset + start <= begins[-1][1]:
                begins.pop()
            begins.append((page, offset + start))
    if not begins:
        return ()
    ends = [start for _, start in begins[1:]] + [joined_length(blocks)]
    return tuple(PageEnd(page=page, end=end) for (page, _), end in zip(begins, ends, strict=True))


_RATIOS = ("letter_ratio", "digit_ratio", "punct_ratio", "symbol_ratio", "replacement_ratio", "repetition")


def weighted_score(parts: Sequence[tuple[int, float | None]]) -> float | None:
    scored = [(chars, score) for chars, score in parts if score is not None and chars > 0]
    if not scored:
        return None
    return round(sum(chars * score for chars, score in scored) / sum(chars for chars, _ in scored), 4)


def classifier_score(classifier: tuple[str, str], score: float) -> ClassifierScore:
    name, version = classifier
    return ClassifierScore(classifier_id=name, version=version, score=score, bucket=math.floor(score + 0.5))


def weighted_quality(parts: Sequence[tuple[int, QualitySignals]]) -> QualitySignals:
    total = sum(weight for weight, _ in parts)

    def mean(name: str) -> float:
        return (
            round(sum(weight * getattr(signals, name) for weight, signals in parts) / total, 6)
            if total
            else 0.0
        )

    worded = [
        (weight, signals.mean_word_chars) for weight, signals in parts if signals.mean_word_chars is not None
    ]
    worded_total = sum(weight for weight, _ in worded)
    return QualitySignals(
        chars=total,
        **{name: mean(name) for name in _RATIOS},
        mean_word_chars=round(sum(w * value for w, value in worded) / worded_total, 6)
        if worded_total
        else None,
    )


def majority_language(parts: Iterable[tuple[int, str]]) -> str:
    counts = Counter[str]()
    for chars, language in parts:
        counts[language] += chars
    known = {language: chars for language, chars in counts.items() if language != "und"}
    return max(sorted(known), key=known.__getitem__) if known else "und"


type LanguagePart = tuple[int, str, float, str | None]


class LanguageSummary(NamedTuple):
    language: str
    script: str | None
    score: float
    share: float


def language_summary(parts: Sequence[LanguagePart]) -> LanguageSummary:
    language = majority_language((chars, tag) for chars, tag, _, _ in parts)
    mine = [(chars, score, script) for chars, tag, score, script in parts if tag == language]
    weight = sum(chars for chars, _, _ in mine)
    total = sum(chars for chars, _, _, _ in parts)
    scripts = Counter[str]()
    for chars, _, script in mine:
        if script is not None:
            scripts[script] += chars
    dominant = max(sorted(scripts), key=scripts.__getitem__) if scripts else None
    return LanguageSummary(
        language=language,
        script=iso15924_of(dominant, language),
        score=round(sum(chars * score for chars, score, _ in mine) / weight, 6) if weight else 0.0,
        share=round(weight / total, 6) if total else 0.0,
    )


def language_parts(blocks: Iterable[KeptBlock]) -> list[LanguagePart]:
    return [(len(block.text), block.language, block.language_score, block.script) for block in blocks]


def export_lineage(lineage: Lineage, frames: Mapping[str, Mapping[int, Frame]]) -> ExportLineage:
    return ExportLineage(
        sources=tuple(
            ExportSource.model_validate(
                {
                    **source.model_dump(),
                    "frame": None
                    if source.page is None
                    else frames.get(source.doc_sha256, {}).get(source.page),
                }
            )
            for source in lineage.sources
        ),
        steps=lineage.steps,
    )


def clean_metadata(metadata: RowMetadata, regions: Sequence[str]) -> tuple[RowMetadata, int]:
    def personal(value: str | None) -> bool:
        return value is not None and bool(find_identifiers(value) or find_phones(value, regions))

    named = ((MetadataField.TITLE, metadata.title), (MetadataField.PUBLISHER, metadata.publisher))
    gone = [field for field, value in named if personal(value)]
    creators = tuple(creator for creator in metadata.creators if not personal(creator.name))
    dropped = len(gone) + len(metadata.creators) - len(creators)
    if not dropped:
        return metadata, 0
    if metadata.creators and not creators:
        gone.append(MetadataField.CREATORS)
    return _without(metadata, gone, creators), dropped


def check_issued(metadata: RowMetadata, today: date) -> RowMetadata:
    if (
        metadata.sources.issued is not FieldSource.EMBEDDED
        or metadata.issued is None
        or parse_issued(metadata.issued, today=today) is not None
    ):
        return metadata
    return _without(metadata, [MetadataField.ISSUED], metadata.creators)


def _without(
    metadata: RowMetadata, fields: Sequence[MetadataField], creators: tuple[CreatorName, ...]
) -> RowMetadata:
    gone = {field.value: None for field in fields}
    sources = metadata.sources.model_copy(update=gone)
    described_by = metadata.described_by if sources.described else None
    return metadata.model_copy(
        update={**gone, "creators": creators, "sources": sources, "described_by": described_by}
    )


def _append_block_segments(
    block: KeptBlock,
    assets: Mapping[str, HfImage],
    export_blocks: list[ExportBlock],
    export_images: list[HfImage],
) -> None:
    if block.segments:
        for segment in block.segments:
            if segment.kind == "text" and segment.text:
                export_blocks.append(ExportBlock(type="text", text=segment.text))
            elif segment.kind == "asset" and segment.asset_sha256 and segment.asset_sha256 in assets:
                export_blocks.append(ExportBlock(type="image", image_index=len(export_images)))
                export_images.append(assets[segment.asset_sha256])
        return
    if block.text:
        export_blocks.append(ExportBlock(type="text", text=block.text))
    for asset_id in block.asset_ids or ():
        if asset_id in assets:
            export_blocks.append(ExportBlock(type="image", image_index=len(export_images)))
            export_images.append(assets[asset_id])


def _interleaved_payload(
    unit: Sequence[KeptBlock], assets: Mapping[str, HfImage] | None
) -> tuple[tuple[ExportBlock, ...] | None, tuple[HfImage, ...] | None]:
    if not assets:
        return None, None
    export_blocks: list[ExportBlock] = []
    export_images: list[HfImage] = []
    for block in unit:
        _append_block_segments(block, assets, export_blocks, export_images)
    if not export_images:
        return None, None
    return tuple(export_blocks), tuple(export_images)


def make_record(  # noqa: PLR0913
    unit: Sequence[KeptBlock],
    document: ChosenDocument,
    export_step: Step,
    *,
    tokenizer: TokenCounter,
    classifier: tuple[str, str] | None = None,
    assets: Mapping[str, HfImage] | None = None,
) -> ExportRecord:
    text = SEPARATOR.join(block.text for block in unit)
    summary = language_summary(language_parts(unit))
    quality = [(len(block.text), block.quality) for block in unit if block.quality is not None]
    score = weighted_score([(len(block.text), block.quality_score) for block in unit])
    export_blocks, export_images = _interleaved_payload(unit, assets)
    image_paths = tuple(image.path for image in (export_images or ()))
    return ExportRecord(
        id=record_id(document.doc_sha256, text, None, image_paths=image_paths),
        text=text,
        doc_sha256=document.doc_sha256,
        work_id=document.work_id,
        split=document.split,
        identifiers=document.identifiers,
        metadata=document.metadata,
        work_size=document.work_size,
        near_duplicate_count=document.near_duplicate_count,
        captured_at=document.captured_at,
        created_at=created_at_of(document.metadata, document.created, None),
        source=document.source,
        quality_score=score,
        chars=len(text),
        token_count=tokenizer.count(text),
        tokenizer=tokenizer.name,
        language=summary.language,
        language_script=summary.script,
        language_score=summary.score,
        language_share=summary.share,
        section_spans=section_spans(unit),
        page_ends=page_ends(unit),
        quality=RowQuality(
            signal_set=QUALITY_SIGNAL_SET,
            mean=weighted_quality(quality),
            classifiers=() if classifier is None or score is None else (classifier_score(classifier, score),),
            topic=None,
        ),
        rights=document.rights,
        synthesis=None,
        flags=RowFlags(sensitivity=document.sensitivity, redactions=sum(block.redactions for block in unit)),
        lineage=export_lineage(
            Lineage.merge(block.lineage for block in unit).extend(export_step),
            {document.doc_sha256: document.frames},
        ),
        blocks=export_blocks,
        images=export_images,
    )


def make_synthetic_record(
    row: SyntheticTextRow,
    document: ChosenDocument,
    export_step: Step,
    *,
    tokenizer: TokenCounter,
    generator_license: str | None = None,
) -> ExportRecord:
    synthesis = Synthesis(
        kind=row.kind.value,
        generator_model=row.generator_model,
        revision=row.revision,
        prompt_id=row.prompt_id,
        seed=row.seed,
        source_ids=(row.context_id,),
        finish_reason=row.finish_reason,
        generator_license=generator_license,
        derivative_clause=derivative_clause(generator_license),
    )
    text = row.text
    script = iso15924_of(dominant_script(text), row.language)
    return ExportRecord(
        id=record_id(document.doc_sha256, text, synthesis),
        text=text,
        doc_sha256=document.doc_sha256,
        work_id=document.work_id,
        split=document.split,
        identifiers=document.identifiers,
        metadata=None,
        work_size=document.work_size,
        near_duplicate_count=document.near_duplicate_count,
        captured_at=document.captured_at,
        created_at=None,
        source=document.source,
        quality_score=None,
        chars=len(text),
        token_count=tokenizer.count(text),
        tokenizer=tokenizer.name,
        language=row.language,
        language_script=script,
        language_score=row.language_score,
        language_share=1.0,
        section_spans=(
            SectionSpan(
                title=None,
                level=0,
                depth=0,
                kind=SectionKind.BODY,
                start=0,
                end=len(text),
                language=row.language,
                language_script=script,
                language_score=row.language_score,
                quality=row.quality,
            ),
        ),
        page_ends=(),
        quality=RowQuality(signal_set=QUALITY_SIGNAL_SET, mean=row.quality, classifiers=(), topic=None),
        rights=document.rights,
        synthesis=synthesis,
        flags=RowFlags(sensitivity=document.sensitivity, redactions=0),
        lineage=export_lineage(row.lineage.extend(export_step), {document.doc_sha256: document.frames}),
    )
