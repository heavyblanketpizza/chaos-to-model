from collections import Counter
from collections.abc import Mapping, Sequence
from typing import ClassVar

from chaos_to_model.adapters.phones import find_phones
from chaos_to_model.config import PiiConfig
from chaos_to_model.core.curation import PII_CLASS, PiiClass, PiiKind, SensitivityLevel
from chaos_to_model.core.digest import Digest
from chaos_to_model.identifiers import Span, catalog_spans, find_identifiers
from chaos_to_model.pipeline.stage import StageContext
from chaos_to_model.stages.annotate import Composition, CompositionStage
from chaos_to_model.stages.common import step
from chaos_to_model.store.rows import KindCount, ObjectRow, PiiRow, SensitivityRow, TableName


def detect(text: str, regions: Sequence[str]) -> list[Span]:
    catalog = catalog_spans(text)
    phones = (
        Span(PiiKind.PHONE, start, end, "phonenumbers")
        for start, end in find_phones(text, regions)
        if all(end <= first or last <= start for first, last in catalog)
    )
    candidates = sorted(
        [*find_identifiers(text), *phones],
        key=lambda span: (-PII_CLASS[span.kind].rank, span.start - span.end, span.start),
    )
    kept: list[Span] = []
    for span in candidates:
        if all(span.end <= other.start or other.end <= span.start for other in kept):
            kept.append(span)
    return sorted(kept, key=lambda span: (span.start, span.end))


def sensitivity_verdict(
    counts: Mapping[PiiKind, int], chars: int, config: PiiConfig
) -> tuple[SensitivityLevel, str, float]:
    contact = sum(count for kind, count in counts.items() if PII_CLASS[kind] is PiiClass.CONTACT)
    density = round(contact * 1000 / chars, 6) if chars else 0.0
    severe = sorted(
        kind.value for kind, count in counts.items() if count and PII_CLASS[kind] is not PiiClass.CONTACT
    )
    if severe:
        return SensitivityLevel.PRIVATE, f"identity or financial data: {', '.join(severe)}", density
    if not contact:
        return SensitivityLevel.PUBLIC, "no personal data found", density
    limit = config.personal_contact_density
    reason = f"{density:g} contact findings per 1,000 characters"
    if density >= limit:
        return SensitivityLevel.PERSONAL, f"{reason}, at or above {limit:g}", density
    return SensitivityLevel.PUBLIC, f"{reason}, below {limit:g}", density


class PiiStage(CompositionStage[PiiConfig]):
    name: ClassVar[str] = "pii"
    version: ClassVar[int] = 4
    fingerprint_keys: ClassVar[tuple[str, ...]] = ("phonenumbers",)

    def annotate(
        self, composition: Composition, producer: Digest, ctx: StageContext
    ) -> Mapping[TableName, Sequence[ObjectRow]]:
        pii_step = step(ctx, self, tool="phonenumbers")
        findings = [
            composition.make_row(
                PiiRow,
                producer,
                lineage=block.lineage.extend(pii_step),
                block_no=block.block_no,
                block_id=block.id,
                kind=span.kind,
                start=span.start,
                end=span.end,
                detector=span.detector,
            )
            for block in composition.blocks
            for span in detect(block.text, self.config.phone_regions)
        ]
        counts = Counter(finding.kind for finding in findings)
        level, reason, density = sensitivity_verdict(counts, composition.summary.chars, self.config)
        verdict = composition.make_row(
            SensitivityRow,
            producer,
            lineage=composition.summary.lineage.extend(pii_step),
            level=level,
            reason=reason,
            counts=tuple(KindCount(kind=kind, count=counts[kind]) for kind in sorted(counts)),
            contact_density=density,
        )
        return {"pii": findings, "sensitivity": [verdict]}
