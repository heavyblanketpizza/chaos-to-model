import hashlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import groupby
from typing import ClassVar

import duckdb

from chaos_to_model.config import ExportProfile, SynthesisConfig
from chaos_to_model.core.curation import SEPARATOR
from chaos_to_model.core.digest import Digest, digest_of
from chaos_to_model.core.lineage import Lineage, Step
from chaos_to_model.export.records import (
    KeptBlock,
    block_starts,
    joined_length,
    language_parts,
    language_summary,
    row_top,
)
from chaos_to_model.export.select import Tally, document_blocks, select_documents
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from chaos_to_model.scripts import script_of
from chaos_to_model.stages.common import step
from chaos_to_model.store.arrow import table_to_rows
from chaos_to_model.store.rows import Annotations, ContextRow, make_object
from chaos_to_model.text import MatchKey, match_key, occurrences

_ANNOTATED = ("language", "pii", "quality")
_HEADS = (
    "select entity, key, producer from t_heads where entity in ('composition', 'language', 'pii', 'quality')"
)
_BOILERPLATE = (
    "select b.doc_sha256, list_sort(list_distinct(list(b.norm_sha256))) "
    "from current_blocks b join block_spread s using (norm_sha256) where s.works >= ? group by 1"
)
_REVIEW = (
    "select doc_sha256, list_sort(list_distinct(list(page_no))) "
    "from page_selection where needs_review group by 1"
)


def windows(
    blocks: Sequence[KeptBlock], *, max_chars: int, min_chars: int, max_images: int | None = None
) -> list[list[KeptBlock]]:
    present = {block.section.number for block in blocks}
    packed: list[list[KeptBlock]] = []
    for _, section in groupby(blocks, key=lambda block: row_top(block, present)):
        window: list[KeptBlock] = []
        seen_assets: set[str] = set()
        for block in section:
            block_assets = block.asset_ids or ()
            over_chars = joined_length([*window, block]) > max_chars
            over_images = max_images is not None and len(seen_assets | set(block_assets)) > max_images
            if window and (over_chars or over_images):
                packed.append(window)
                window = []
                seen_assets = set()
            window.append(block)
            seen_assets.update(block_assets)
        packed.append(window)
    return [
        window
        for window in packed
        if joined_length(window) >= min_chars or any(block.asset_ids for block in window)
    ]


class ContextStage:
    name: ClassVar[str] = "contexts"
    version: ClassVar[int] = 3
    fingerprint_keys: ClassVar[tuple[str, ...]] = ()
    owns: ClassVar[tuple[str, ...]] = ("contexts",)

    def __init__(self, config: SynthesisConfig, profiles: Mapping[str, ExportProfile]) -> None:
        self.config = config
        self.profiles = dict(sorted(profiles.items()))
        self.executor = ExecutorSpec()

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        connection = ctx.sql()
        heads = {(entity, key): producer for entity, key, producer in connection.execute(_HEADS).fetchall()}
        review: dict[str, list[int]] = dict(connection.execute(_REVIEW).fetchall())
        for name, profile in self.profiles.items():
            boilerplate: dict[str, list[str]] = (
                dict(connection.execute(_BOILERPLATE, [profile.boilerplate_works]).fetchall())
                if profile.boilerplate_works
                else {}
            )
            for document in select_documents(connection, profile).chosen:
                doc = document.doc_sha256
                yield Unit(
                    key=f"{name}:{doc}",
                    inputs={
                        "doc_sha256": doc,
                        "profile": name,
                        "policy": digest_of(profile.view),
                        "composition": heads[("composition", doc)],
                        **{entity: heads[(entity, doc)] for entity in _ANNOTATED},
                        "boilerplate": list(boilerplate.get(doc, [])),
                        "review": list(review.get(doc, [])),
                    },
                )

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        doc, name = str(unit.inputs["doc_sha256"]), str(unit.inputs["profile"])
        boilerplate = unit.inputs["boilerplate"]
        if not isinstance(boilerplate, list):
            raise TypeError(f"expected list for boilerplate input, got {type(boilerplate).__name__}")
        blocks = document_blocks(
            ctx.sql(), doc, self.profiles[name], frozenset(str(norm) for norm in boilerplate), Tally()
        )
        packed = windows(
            blocks,
            max_chars=self.config.context_chars,
            min_chars=self.config.min_context_chars,
            max_images=self.config.context_images,
        )
        lineage_step = step(ctx, self, tool="chaos-to-model")
        rows = [
            _context(unit, key, number, window, lineage_step=lineage_step)
            for number, window in enumerate(packed)
        ]
        return Output(
            rows={"contexts": rows}, heads=[HeadUpdate(entity="contexts", key=unit.key, producer=key)]
        )


def _context(
    unit: Unit, producer: Digest, number: int, window: Sequence[KeptBlock], *, lineage_step: Step
) -> ContextRow:
    text = SEPARATOR.join(block.text for block in window)
    lineage = Lineage.merge(block.lineage for block in window)
    summary = language_summary(language_parts(window))
    inputs = unit.inputs
    segments = tuple(segment for block in window for segment in (block.segments or ()))
    asset_ids = tuple(dict.fromkeys(aid for block in window for aid in (block.asset_ids or ())))
    return make_object(
        ContextRow,
        producer=producer,
        lineage=lineage.extend(lineage_step),
        doc_sha256=inputs["doc_sha256"],
        profile=inputs["profile"],
        policy=inputs["policy"],
        composition=inputs["composition"],
        annotations=Annotations(**{entity: str(inputs[entity]) for entity in _ANNOTATED}),
        context_no=number,
        text=text,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        chars=len(text),
        language=summary.language,
        block_ids=tuple(block.block_id for block in window),
        block_starts=tuple(block_starts(window)),
        pages=tuple(sorted({source.page for source in lineage.sources if source.page is not None})),
        redactions=sum(block.redactions for block in window),
        segments=segments or None,
        asset_ids=asset_ids or None,
    )


@dataclass(frozen=True, slots=True)
class Partner:
    context: ContextRow
    split: str
    work_id: str
    section: int
    key: MatchKey = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", match_key(self.context.text))


class Partners:
    def __init__(self, passages: Sequence[Partner]) -> None:
        self.passages = tuple(sorted(passages, key=lambda passage: passage.context.id))
        self._by_id = {passage.context.id: passage for passage in self.passages}

    def find(self, context: ContextRow, entity: str, *, cross_work: bool) -> list[Partner]:
        own = self._by_id.get(context.id)
        wanted = match_key(entity).key
        if own is None or not wanted:
            return []
        return [
            passage
            for passage in self.passages
            if passage.split == own.split
            and passage.context.language == own.context.language
            and (
                (passage.context.doc_sha256 == own.context.doc_sha256 and passage.section != own.section)
                or (cross_work and passage.work_id != own.work_id)
            )
            and wanted in passage.key.key
            and any(whole_word(passage.context.text, *span) for span in occurrences(passage.key, entity))
        ]


_PARTNER_CONTEXTS = "select * from current_contexts where profile = $profile and policy = $policy order by id"
_FIRST_SECTIONS = """
select c.id, b.section_no from current_contexts c
join current_blocks b on b.doc_sha256 = c.doc_sha256 and b.id = c.block_ids[1]
where c.profile = $profile and c.policy = $policy
"""
_SECTION_PARENTS = "select doc_sha256, section_no, parent_no from current_sections"


def partner_passages(connection: duckdb.DuckDBPyConnection, name: str, profile: ExportProfile) -> Partners:
    chosen = {document.doc_sha256: document for document in select_documents(connection, profile).chosen}
    parameters = {"profile": name, "policy": digest_of(profile.view)}
    contexts = table_to_rows(connection.execute(_PARTNER_CONTEXTS, parameters).to_arrow_table(), ContextRow)
    first = dict(connection.execute(_FIRST_SECTIONS, parameters).fetchall())
    parents: dict[tuple[str, int], int | None] = {
        (doc, number): parent for doc, number, parent in connection.execute(_SECTION_PARENTS).fetchall()
    }

    def top(doc: str, number: int) -> int:
        seen: set[int] = set()
        while (parent := parents.get((doc, number))) is not None and parent not in seen:
            seen.add(number)
            number = parent
        return number

    return Partners(
        [
            Partner(
                context=context,
                split=chosen[context.doc_sha256].split,
                work_id=chosen[context.doc_sha256].work_id,
                section=top(context.doc_sha256, int(first.get(context.id, -1))),
            )
            for context in contexts
            if context.doc_sha256 in chosen
        ]
    )


_SPACED = frozenset({"Latin", "Greek", "Cyrillic"})


def whole_word(text: str, start: int, end: int) -> bool:
    def joined(edge: str, beside: str) -> bool:
        return all(char.isalnum() and script_of(char) in _SPACED for char in (edge, beside))

    before = text[start - 1] if start else " "
    after = text[end] if end < len(text) else " "
    return not joined(text[start], before) and not joined(text[end - 1], after)
