from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

import duckdb

from chaos_to_model.config import ExportProfile
from chaos_to_model.core.curation import HEADINGS, PiiKind, SensitivityLevel
from chaos_to_model.core.judging import Agreement
from chaos_to_model.core.metadata import FieldSource
from chaos_to_model.core.model import Frozen
from chaos_to_model.core.rights import AcquisitionMethod, AcquisitionPath, RightsStatus, UseProfile
from chaos_to_model.export.records import (
    Acquisition,
    ChosenDocument,
    ExportRecord,
    Frame,
    KeptBlock,
    MetadataSources,
    OptOut,
    RowMetadata,
    RowRights,
    SectionInfo,
    captured_at_of,
    redact,
    redact_segments,
    section_ancestors,
    source_of,
)
from chaos_to_model.store.arrow import table_to_rows
from chaos_to_model.store.rows import (
    AiPref,
    BlockRow,
    Check,
    CreatorName,
    Identifier,
    PageFrame,
    QualitySignals,
    RightsSignal,
    SectionRow,
)
from chaos_to_model.text import match_key

_FORMAT_RANK = {"pdf": 1, "png": 2, "jpeg": 2, "tiff": 2, "webp": 2}

_RESERVATION_KINDS = frozenset(
    {
        "tdm_reservation",
        "tdm_policy",
        "ai_training",
        "ai_generative_training",
        "ai_inference",
        "data_mining",
        "robots",
    }
)

_CANDIDATES = """
select c.doc_sha256, d.media_type, c.chars, c.page_frames,
    c.chunks = (select count(*) from current_languages x where x.doc_sha256 = c.doc_sha256)
        and c.chunks = (select count(*) from current_quality x where x.doc_sha256 = c.doc_sha256)
        as annotated,
    r.status, r.license, r.jurisdiction, r.acquisition_method, r.acquisition, r.evidence, r.asserted_at,
    r.acquisition_path, r.use_profile, r.destroyed_at,
    s.level, k.opted_out, k.signals, k.aipref, k.identifiers, l.language,
    w.work_id, w.split, w.members, w.near_members,
    m.title, m.title_source, m.creators, m.creators_source, m.publisher, m.publisher_source,
    m.issued, m.issued_source, m.described_by,
    f.path as origin_path, f.mtime_ns as origin_mtime_ns, embedded_issued(k.created) as embedded_created,
    (select count(*) from current_assets a
     where a.doc_sha256 = c.doc_sha256
       and (a.role <> 'page' or d.media_type in ('png', 'jpeg', 'tiff', 'webp'))) as asset_count
from current_compositions c
join current_documents d using (doc_sha256)
left join current_rights r using (doc_sha256)
left join document_sensitivity s using (doc_sha256)
left join current_catalog k using (doc_sha256)
left join document_languages l using (doc_sha256)
left join current_works w using (doc_sha256)
left join document_metadata m using (doc_sha256)
left join document_capture f using (doc_sha256)
where d.triage.verdict = 'accepted'
order by c.doc_sha256
"""


@dataclass(frozen=True, slots=True)
class Admission:
    documents: dict[str, ChosenDocument]
    excluded: Counter[str]


@dataclass(frozen=True, slots=True)
class Selection:
    chosen: tuple[ChosenDocument, ...]
    excluded: dict[str, int]


@dataclass(slots=True)
class Tally:
    dropped: Counter[str] = field(default_factory=Counter[str])
    excluded: Counter[str] = field(default_factory=Counter[str])
    redactions: Counter[str] = field(default_factory=Counter[str])
    synthetic: Counter[str] = field(default_factory=Counter[str])
    metadata: int = 0


def admitted_documents(connection: duckdb.DuckDBPyConnection, profile: ExportProfile) -> Admission:
    excluded = Counter[str]()
    documents: dict[str, ChosenDocument] = {}
    for row in connection.execute(_CANDIDATES).to_arrow_table().to_pylist():
        document = _chosen(row)
        if document is None:
            excluded["uncurated"] += 1
            continue
        reason = _exclusion(document, profile)
        if reason is None:
            documents[document.doc_sha256] = document
        else:
            excluded[reason] += 1
    return Admission(documents=documents, excluded=excluded)


def select_documents(connection: duckdb.DuckDBPyConnection, profile: ExportProfile) -> Selection:
    return best_editions(admitted_documents(connection, profile))


def best_editions(admission: Admission) -> Selection:
    excluded = Counter(admission.excluded)
    by_work: defaultdict[str, list[ChosenDocument]] = defaultdict(list)
    for document in admission.documents.values():
        by_work[document.work_id].append(document)
    chosen: list[ChosenDocument] = []
    for members in by_work.values():
        best, *rest = sorted(members, key=_edition_rank)
        chosen.append(best)
        if rest:
            excluded["duplicate"] += len(rest)
    return Selection(
        chosen=tuple(sorted(chosen, key=lambda d: d.doc_sha256)), excluded=dict(sorted(excluded.items()))
    )


def _edition_rank(document: ChosenDocument) -> tuple[int, bool, float, int, str]:
    captured = document.captured_at
    return (
        _FORMAT_RANK.get(document.media_type, 0),
        captured is None,
        0.0 if captured is None else -captured.timestamp(),
        -document.chars,
        document.doc_sha256,
    )


_FINISHED_BY_CURATION = (
    "status", "level", "opted_out", "work_id", "near_members", "aipref", "identifiers", "page_frames",
)  # fmt: skip


class _Curated(Frozen):
    doc_sha256: str
    media_type: str
    chars: int
    page_frames: tuple[PageFrame, ...]
    annotated: bool
    status: RightsStatus
    license: str | None
    jurisdiction: str | None
    acquisition_method: AcquisitionMethod | None
    acquisition: str | None
    evidence: str | None
    asserted_at: datetime
    acquisition_path: AcquisitionPath | None
    use_profile: UseProfile | None
    destroyed_at: datetime | None
    level: SensitivityLevel
    opted_out: bool
    signals: tuple[RightsSignal, ...]
    aipref: AiPref
    identifiers: tuple[Identifier, ...]
    language: str | None
    work_id: str
    split: str
    members: int
    near_members: int
    title: str | None
    title_source: FieldSource | None
    creators: tuple[CreatorName, ...] | None
    creators_source: FieldSource | None
    publisher: str | None
    publisher_source: FieldSource | None
    issued: str | None
    issued_source: FieldSource | None
    described_by: str | None
    origin_path: str | None
    origin_mtime_ns: int | None
    embedded_created: str | None
    asset_count: int = 0


def _chosen(row: Mapping[str, object]) -> ChosenDocument | None:
    if not row["annotated"] or any(row[name] is None for name in _FINISHED_BY_CURATION):
        return None
    facts = _Curated.model_validate(row)
    return ChosenDocument(
        doc_sha256=facts.doc_sha256,
        work_id=facts.work_id,
        split=facts.split,
        media_type=facts.media_type,
        chars=facts.chars,
        language=facts.language,
        identifiers=facts.identifiers,
        metadata=_metadata(facts),
        work_size=facts.members,
        near_duplicate_count=facts.near_members - 1,
        rights=RowRights(
            status=facts.status,
            license=facts.license,
            jurisdiction=facts.jurisdiction,
            acquisition=Acquisition(
                method=facts.acquisition_method, detail=facts.acquisition, path=facts.acquisition_path
            ),
            evidence=facts.evidence,
            last_checked=facts.asserted_at.astimezone(UTC).date(),
            opt_out=OptOut(
                reserved=facts.opted_out,
                signals=tuple(signal for signal in facts.signals if signal.kind in _RESERVATION_KINDS),
                aipref=facts.aipref,
            ),
            use_profile=facts.use_profile,
        ),
        destroyed=facts.destroyed_at is not None,
        asset_count=facts.asset_count,
        sensitivity=facts.level,
        captured_at=None if facts.origin_mtime_ns is None else captured_at_of(facts.origin_mtime_ns),
        source=None if facts.origin_path is None else source_of(facts.origin_path),
        created=facts.embedded_created,
        frames={
            frame.page: Frame(
                coord_origin="TOPLEFT",
                page_width=frame.width,
                page_height=frame.height,
                page_rotation=frame.rotation,
                render_dpi=frame.render_dpi,
            )
            for frame in facts.page_frames
        },
    )


def _metadata(facts: _Curated) -> RowMetadata:
    sources = MetadataSources(
        title=facts.title_source,
        creators=facts.creators_source,
        publisher=facts.publisher_source,
        issued=facts.issued_source,
    )
    return RowMetadata(
        title=facts.title,
        creators=facts.creators or (),
        publisher=facts.publisher,
        issued=facts.issued,
        sources=sources,
        described_by=facts.described_by if sources.described else None,
    )


def _exclusion(document: ChosenDocument, profile: ExportProfile) -> str | None:
    if document.destroyed:
        return "destroyed"
    if profile.control_work is not None and document.work_id != profile.control_work:
        return "not_control"
    return _curated_out(document, profile)


def _curated_out(document: ChosenDocument, profile: ExportProfile) -> str | None:
    if document.chars == 0 and document.asset_count == 0:
        return "empty"
    if document.rights.status not in profile.rights:
        return f"rights:{document.rights.status.value}"
    if document.sensitivity not in profile.sensitivity:
        return f"sensitivity:{document.sensitivity.value}"
    if profile.honor_optouts and document.rights.opt_out.reserved:
        return "opted_out"
    if profile.languages and document.chars > 0 and document.language not in profile.languages:
        return f"language:{document.language or 'und'}"
    return None


def boilerplate_hashes(connection: duckdb.DuckDBPyConnection, profile: ExportProfile) -> frozenset[str]:
    if profile.boilerplate_works == 0:
        return frozenset()
    query = "select norm_sha256 from block_spread where works >= ?"
    return frozenset(norm for (norm,) in connection.execute(query, [profile.boilerplate_works]).fetchall())


_SECTIONS = "select * from current_sections where doc_sha256 = ?"
_BLOCKS = "select * from current_blocks where doc_sha256 = ? order by block_no"
_REVIEW = "select page_no from page_selection where doc_sha256 = ? and needs_review"


@dataclass(frozen=True, slots=True)
class DocumentFacts:
    blocks: Sequence[BlockRow]
    sections: Mapping[int, SectionRow]
    annotations: Mapping[int, "Annotation"]
    findings: Mapping[int, Sequence[tuple[int, int, PiiKind]]]
    review: frozenset[int]


def document_blocks(  # noqa: PLR0913
    connection: duckdb.DuckDBPyConnection,
    doc: str,
    profile: ExportProfile,
    boilerplate: frozenset[str],
    tally: Tally,
    *,
    classifier: str | None = None,
) -> list[KeptBlock]:
    sections = table_to_rows(connection.execute(_SECTIONS, [doc]).to_arrow_table(), SectionRow)
    blocks = table_to_rows(connection.execute(_BLOCKS, [doc]).to_arrow_table(), BlockRow)
    review = connection.execute(_REVIEW, [doc]).fetchall()
    facts = DocumentFacts(
        blocks=blocks,
        sections={section.section_no: section for section in sections},
        annotations=_chunk_annotations(connection, doc, classifier),
        findings=_findings(connection, doc),
        review=frozenset(page for (page,) in review),
    )
    return keep_blocks(facts, profile, boilerplate, tally)


def keep_blocks(
    facts: DocumentFacts, profile: ExportProfile, boilerplate: frozenset[str], tally: Tally
) -> list[KeptBlock]:
    ancestors = section_ancestors(facts.sections.values())
    kinds = frozenset(profile.redact)
    titles: dict[int, str] = {}
    kept: list[KeptBlock] = []
    for block in facts.blocks:
        section = facts.sections[block.section_no]
        language, score, script, quality, learned = facts.annotations.get(
            block.block_no, ("und", 0.0, None, None, None)
        )
        reason = _drop_reason(
            block, section, quality=quality, profile=profile, boilerplate=boilerplate, review=facts.review
        )
        if reason is not None:
            tally.dropped[reason] += 1
            continue
        findings = facts.findings.get(block.block_no, ())
        starts = block.page_starts or ()
        redacted = redact(block.text, findings, kinds, offsets=[start.start for start in starts])
        tally.redactions.update(kind.value for _, _, kind in findings if kind in kinds)
        if block.block_no == section.first_block and block.label in HEADINGS:
            titles[section.section_no] = redacted.text
        kept.append(
            KeptBlock(
                text=redacted.text,
                section=SectionInfo(
                    number=section.section_no,
                    title=titles.get(section.section_no),
                    level=section.level,
                    kind=section.kind,
                    ancestors=ancestors[section.section_no],
                ),
                language=language,
                language_score=score,
                script=script,
                quality=quality,
                quality_score=learned,
                redactions=redacted.replaced,
                page_starts=tuple(
                    (start.page, moved)
                    for start, moved in zip(starts, redacted.offsets, strict=True)
                    if moved < len(redacted.text)
                ),
                lineage=block.lineage,
                block_id=block.id,
                segments=redact_segments(block.text, block.segments, findings, kinds),
                asset_ids=block.asset_ids,
            )
        )
    return kept


type Annotation = tuple[str, float, str | None, QualitySignals | None, float | None]


def _chunk_annotations(
    connection: duckdb.DuckDBPyConnection, doc: str, classifier: str | None
) -> dict[int, Annotation]:
    rows = connection.execute(
        "select c.first_block, c.last_block, l.language, l.confidence, l.script, q.signals, s.score "
        "from current_chunks c "
        "left join current_languages l on l.chunk_id = c.id and l.doc_sha256 = c.doc_sha256 "
        "left join current_quality q on q.chunk_id = c.id and q.doc_sha256 = c.doc_sha256 "
        "left join current_quality_scores s "
        "on s.chunk_id = c.id and s.doc_sha256 = c.doc_sha256 and s.classifier = $classifier "
        "where c.doc_sha256 = $doc",
        {"doc": doc, "classifier": classifier},
    ).fetchall()
    annotations: dict[int, Annotation] = {}
    for first, last, language, confidence, script, signals, learned in rows:
        quality = None if signals is None else QualitySignals.model_validate(signals)
        for block_no in range(first, last + 1):
            annotations[block_no] = (language or "und", confidence or 0.0, script, quality, learned)
    return annotations


def _findings(
    connection: duckdb.DuckDBPyConnection, doc: str
) -> defaultdict[int, list[tuple[int, int, PiiKind]]]:
    found: defaultdict[int, list[tuple[int, int, PiiKind]]] = defaultdict(list)
    query = 'select block_no, start, "end", kind from current_pii where doc_sha256 = ?'
    for block_no, start, end, kind in connection.execute(query, [doc]).fetchall():
        found[block_no].append((start, end, PiiKind(kind)))
    return found


def _drop_reason(  # noqa: PLR0913
    block: BlockRow,
    section: SectionRow,
    *,
    quality: QualitySignals | None,
    profile: ExportProfile,
    boilerplate: frozenset[str],
    review: frozenset[int],
) -> str | None:
    if section.kind in profile.drop_sections:
        return f"section:{section.kind.value}"
    if block.label in profile.drop_labels:
        return f"label:{block.label}"
    if (
        block.label not in HEADINGS
        and len(block.text) >= profile.boilerplate_min_chars
        and block.norm_sha256 in boilerplate
    ):
        return "boilerplate"
    if profile.unresolved_pages == "exclude" and review.intersection(block.pages):
        return "unresolved_page"
    if (
        quality is not None
        and not (block.asset_ids and not block.text.strip())
        and not passes_quality(quality, profile)
    ):
        return "quality"
    return None


def passes_quality(signals: QualitySignals, profile: ExportProfile) -> bool:
    minimum, noise, repetition = (
        profile.min_letter_ratio,
        profile.max_replacement_ratio,
        profile.max_repetition,
    )
    return (
        (minimum is None or signals.letter_ratio >= minimum)
        and (noise is None or signals.replacement_ratio <= noise)
        and (repetition is None or signals.repetition <= repetition)
    )


TRAIN = "train"


def admit_synthetic(
    records: Sequence[ExportRecord], *, train_chars: int, share: float, tally: Tally
) -> list[ExportRecord]:
    seen: set[str] = set()
    unique: list[ExportRecord] = []
    for record in sorted(records, key=lambda record: record.id):
        if record.split != TRAIN:
            tally.synthetic["held_out"] += 1
        elif (key := match_key(record.text).key) in seen:
            tally.synthetic["duplicate"] += 1
        else:
            seen.add(key)
            unique.append(record)
    if share >= 1.0:
        return unique
    limit = share / (1.0 - share) * train_chars
    kept: list[ExportRecord] = []
    total = 0
    for index, record in enumerate(unique):
        if total + record.chars > limit:
            tally.synthetic["over_share"] += len(unique) - index
            break
        kept.append(record)
        total += record.chars
    return kept


_AGREEMENTS = (
    "select judge, judge_id, verdicts, true_pass, false_pass, false_fail, true_fail, "
    "correct_true_pass, correct_false_pass, correct_false_fail, correct_true_fail, "
    "ordered, first_only, second_only from judge_agreement order by judge_id"
)
_BY_LANGUAGE = (
    "select judge, judge_id, language, verdicts, true_pass, false_pass, false_fail, true_fail, "
    "correct_true_pass, correct_false_pass, correct_false_fail, correct_true_fail, "
    "ordered, first_only, second_only from judge_agreement_by_language order by judge_id, language"
)
_BY_GENERATOR = (
    "select judge, judge_id, generator_model, verdicts, true_pass, false_pass, false_fail, true_fail, "
    "correct_true_pass, correct_false_pass, correct_false_fail, correct_true_fail, "
    "ordered, first_only, second_only from judge_agreement_by_generator order by judge_id, generator_model"
)
_VERDICTS = "select judge_id, pair_id, verdict from current_judgments where list_contains(?, judge_id)"


def judge_agreements(connection: duckdb.DuckDBPyConnection) -> tuple[Agreement, ...]:
    found = connection.execute(_AGREEMENTS).to_arrow_table().to_pylist()
    return tuple(Agreement.model_validate(row) for row in found)


def judge_agreements_by_language(connection: duckdb.DuckDBPyConnection) -> tuple[Agreement, ...]:
    found = connection.execute(_BY_LANGUAGE).to_arrow_table().to_pylist()
    return tuple(Agreement.model_validate(row) for row in found)


def judge_agreements_by_family(
    connection: duckdb.DuckDBPyConnection, family: Callable[[str], str]
) -> dict[str, dict[str, Agreement]]:
    counted: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    for row in connection.execute(_BY_GENERATOR).to_arrow_table().to_pylist():
        key = (row.pop("judge"), row.pop("judge_id"), family(row.pop("generator_model")))
        counted[key].update(row)
    found: dict[str, dict[str, Agreement]] = defaultdict(dict)
    for (judge, judge_id, name), counts in sorted(counted.items()):
        found[judge_id][name] = Agreement.model_validate({"judge": judge, "judge_id": judge_id, **counts})
    return dict(found)


def verdicts_of(connection: duckdb.DuckDBPyConnection, judges: Iterable[str]) -> dict[tuple[str, str], Check]:
    found = connection.execute(_VERDICTS, [sorted(judges)]).fetchall()
    return {(judge_id, pair_id): Check.model_validate(verdict) for judge_id, pair_id, verdict in found}
