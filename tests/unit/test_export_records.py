from dataclasses import replace
from datetime import UTC, date, datetime
from itertools import pairwise

import pytest
from hypothesis import given
from hypothesis import strategies as st

from chaos_to_model.core.curation import QUALITY_SIGNAL_SET, SEPARATOR, PiiKind, SectionKind
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.lineage import BBox, Lineage, SourceRef
from chaos_to_model.core.metadata import CreatorKind, CreatorRole, FieldSource
from chaos_to_model.export.records import (
    ChosenDocument,
    ExportRecord,
    ExportSource,
    Frame,
    KeptBlock,
    RowFlags,
    Synthesis,
    captured_at_of,
    check_issued,
    clean_metadata,
    created_at_of,
    export_lineage,
    group_units,
    language_summary,
    majority_language,
    make_record,
    make_synthetic_record,
    page_ends,
    record_id,
    redact,
    section_ancestors,
    section_spans,
    source_of,
    weighted_quality,
    weighted_score,
)
from chaos_to_model.store.arrow import arrow_schema
from chaos_to_model.store.rows import CreatorName, QualitySignals, SyntheticTextRow
from tests import factories
from tests.factories import CAPTURED, DOC, SOURCE
from tests.factories import kept_block as kept
from tests.factories import section_info as section


def record(
    blocks: list[KeptBlock], document: ChosenDocument | None = None, classifier: tuple[str, str] | None = None
) -> ExportRecord:
    chosen = factories.chosen_document() if document is None else document
    return make_record(
        blocks, chosen, factories.step("export"), tokenizer=factories.WordCounter(), classifier=classifier
    )


def test_record_id_is_unchanged_for_real_rows() -> None:
    assert record_id(DOC, "text", None) == digest_of({"doc_sha256": DOC, "text": "text"})


def test_synthetic_id_hashes_generator_and_prompt() -> None:
    rephrased = Synthesis(
        kind="rephrase",
        generator_model="org/model",
        revision="abc123",
        prompt_id="p" * 64,
        seed=7,
        source_ids=("s" * 64,),
        finish_reason="stop",
    )
    other_model = rephrased.model_copy(update={"generator_model": "org/other"})
    other_prompt = rephrased.model_copy(update={"prompt_id": "q" * 64})
    outcome = rephrased.model_copy(update={"finish_reason": "length", "source_ids": (), "seed": 8})
    ids = {
        record_id(DOC, "same text", synthesis) for synthesis in (rephrased, other_model, other_prompt, None)
    }
    assert len(ids) == 4
    assert record_id(DOC, "same text", outcome) == record_id(DOC, "same text", rephrased)


def test_redact_right_to_left_keeps_offsets() -> None:
    text = "mail a@b.co or c@d.co now"
    findings = [(5, 11, PiiKind.EMAIL), (15, 21, PiiKind.EMAIL)]
    redacted = redact(text, findings, frozenset({PiiKind.EMAIL}))
    assert (redacted.text, redacted.replaced) == ("mail [EMAIL] or [EMAIL] now", 2)


def test_redact_only_listed_kinds() -> None:
    text = "call 010-1234-5678, mail a@b.co"
    findings = [(5, 18, PiiKind.PHONE), (25, 31, PiiKind.EMAIL)]
    redacted = redact(text, findings, frozenset({PiiKind.PHONE}))
    assert (redacted.text, redacted.replaced) == ("call [PHONE], mail a@b.co", 1)


def test_identity_kinds_share_a_placeholder() -> None:
    text = "RRN 900101-1234568 SSN 078-05-1120"
    findings = [(4, 18, PiiKind.KR_RRN), (23, 34, PiiKind.US_SSN)]
    assert redact(text, findings, frozenset(PiiKind)).text == "RRN [NATIONAL_ID] SSN [NATIONAL_ID]"


def test_redact_shifts_later_offsets() -> None:
    text = "see a@b.co then page two"
    page_two = text.index("page")
    redacted = redact(
        text, [(4, 10, PiiKind.EMAIL)], frozenset({PiiKind.EMAIL}), offsets=(0, 2, 4, 7, page_two)
    )
    shift = len("[EMAIL]") - len("a@b.co")
    assert redacted.offsets == (0, 2, 4, 4 + len("[EMAIL]"), page_two + shift)
    assert redacted.text[redacted.offsets[-1] :] == "page two"


def test_a_page_break_inside_a_redaction_moves_past_its_placeholder() -> None:
    redacted = redact(
        "ada@example.org opens it.", [(0, 15, PiiKind.EMAIL)], frozenset(PiiKind), offsets=(0, 6)
    )
    assert (redacted.text, redacted.offsets) == ("[EMAIL] opens it.", (0, len("[EMAIL]")))


def test_section_ancestors_follow_parents_to_the_root() -> None:
    rows = [
        factories.section_row().model_copy(update={"section_no": number, "parent_no": parent})
        for number, parent in ((0, None), (1, None), (2, 1), (3, 2), (4, None))
    ]
    assert section_ancestors(rows) == {0: (), 1: (), 2: (1,), 3: (1, 2), 4: ()}


def test_spans_cover_each_sections_own_text_and_count_kept_ancestors() -> None:
    chapter = section(1, title="Chapter One")
    part = section(2, ancestors=(1,), title="Part A")
    orphan = section(5, ancestors=(4,), title="Under a dropped heading")
    blocks = [
        kept("Chapter One", chapter),
        kept("Intro.", chapter),
        kept("Part A", part),
        kept("Body.", orphan),
    ]
    spans = section_spans(blocks)
    text = SEPARATOR.join(block.text for block in blocks)
    assert [(span.title, span.depth) for span in spans] == [
        ("Chapter One", 0),
        ("Part A", 1),
        ("Under a dropped heading", 0),
    ]
    assert [text[span.start : span.end] for span in spans] == [
        "Chapter One\n\nIntro.\n\n",
        "Part A\n\n",
        "Body.",
    ]


def test_page_break_inside_a_joined_block() -> None:
    first = kept("x" * 98, page_starts=((4, 0),))
    joined = kept("tail of four, head of five", page_starts=((4, 0), (5, 13)))
    ends = page_ends([first, joined])
    assert [(end.page, end.end) for end in ends] == [(4, 100 + 13), (5, 100 + len(joined.text))]


def test_a_page_that_begins_where_the_next_does_has_no_end() -> None:
    blocks = [kept("x" * 10, page_starts=((5, 0),)), kept("y" * 10, page_starts=((6, 0), (7, 0)))]
    assert [(end.page, end.end) for end in page_ends(blocks)] == [(5, 12), (7, 22)]


def test_a_document_without_pages_has_no_page_ends() -> None:
    assert page_ends([kept("native text")]) == ()


_BLOCK = st.tuples(
    st.text(alphabet="abc é한", min_size=1, max_size=12).filter(str.strip),
    st.integers(min_value=0, max_value=3),
    st.lists(st.integers(min_value=1, max_value=8), max_size=2),
)


@given(st.lists(_BLOCK, min_size=1, max_size=8))
def test_spans_and_page_ends_partition_text(drafts: list[tuple[str, int, list[int]]]) -> None:
    blocks: list[KeptBlock] = []
    page = 1
    for raw, number, inside in sorted(drafts, key=lambda draft: draft[1]):
        text = raw.strip()
        starts = [(page, 0)]
        for offset in sorted({offset for offset in inside if 0 < offset < len(text)}):
            page += 1
            starts.append((page, offset))
        blocks.append(kept(text, number, page_starts=tuple(starts)))
        page += 1
    built = record(blocks)
    spans, ends = built.section_spans, built.page_ends
    assert spans[0].start == 0
    assert spans[-1].end == built.chars == len(built.text)
    assert all(a.end == b.start for a, b in pairwise(spans))
    assert [end.page for end in ends] == sorted({end.page for end in ends})
    assert [end.end for end in ends] == sorted({end.end for end in ends})
    assert ends[-1].end == built.chars


def test_document_unit_is_one_row() -> None:
    blocks = [kept("a" * 300, 0), kept("b" * 300, 1)]
    assert [len(unit) for unit in group_units(blocks, unit="document", min_chars=200)] == [2]
    assert group_units([], unit="document", min_chars=200) == []


def test_section_units_merge_short_sections_forward_and_last_backward() -> None:
    blocks = [kept("a" * 50, 0), kept("b" * 300, 1), kept("c" * 250, 2), kept("d" * 20, 3)]
    units = group_units(blocks, unit="section", min_chars=200)
    assert [[block.text[0] for block in unit] for unit in units] == [["a", "b"], ["c", "d"]]


def test_a_short_document_is_one_unit() -> None:
    blocks = [kept("a" * 10, 0), kept("b" * 10, 1)]
    assert [len(unit) for unit in group_units(blocks, unit="section", min_chars=200)] == [2]


def test_section_rows_equal_slices_of_the_document_row() -> None:
    one, two = section(1, title="Chapter One"), section(2, title="Chapter Two")
    nested = section(3, ancestors=(2,), title="A Section")
    blocks = [
        kept("Chapter One", one, page_starts=((1, 0),)),
        kept("a" * 250, one, page_starts=((1, 0), (2, 100))),
        kept("Chapter Two", two, page_starts=((2, 0),)),
        kept("A Section", nested, page_starts=((3, 0),)),
        kept("b" * 250, nested, page_starts=((3, 0),)),
    ]
    whole = record(blocks)
    rows = [record(unit) for unit in group_units(blocks, unit="section", min_chars=200)]
    starts = [span.start for span in whole.section_spans if span.depth == 0]
    bounds = zip(starts, [*starts[1:], whole.chars], strict=True)
    assert [row.text for row in rows] == [whole.text[a:b].removesuffix(SEPARATOR) for a, b in bounds]
    assert [[span.title for span in row.section_spans] for row in rows] == [
        ["Chapter One"],
        ["Chapter Two", "A Section"],
    ]
    assert [[(end.page, end.end) for end in row.page_ends] for row in rows] == [
        [(1, len("Chapter One") + 2 + 100), (2, len(rows[0].text))],
        [(2, len("Chapter Two") + 2), (3, len(rows[1].text))],
    ]


def test_language_summary() -> None:
    parts = [(700, "ko", 0.99, "Hangul"), (300, "en", 0.90, "Latin")]
    summary = language_summary(parts)
    assert (summary.language, summary.script, summary.score, summary.share) == ("ko", "Hang", 0.99, 0.7)
    assert language_summary([(10, "und", 0.3, None)]) == ("und", None, 0.3, 1.0)


def test_majority_language() -> None:
    assert majority_language([(100, "en"), (300, "ko"), (50, "und")]) == "ko"
    assert majority_language([(100, "und")]) == "und"
    assert majority_language([(100, "fr"), (100, "de")]) == "de"


def test_weighted_quality() -> None:
    clean = factories.quality_signals()
    noisy = clean.model_copy(update={"letter_ratio": 0.2, "replacement_ratio": 0.4, "mean_word_chars": None})
    mixed = weighted_quality([(300, clean), (100, noisy)])
    assert mixed.chars == 400
    assert mixed.letter_ratio == round((0.8 * 300 + 0.2 * 100) / 400, 6)
    assert mixed.replacement_ratio == 0.1
    assert mixed.mean_word_chars == clean.mean_word_chars
    assert weighted_quality([]) == QualitySignals(
        chars=0,
        letter_ratio=0.0,
        digit_ratio=0.0,
        punct_ratio=0.0,
        symbol_ratio=0.0,
        replacement_ratio=0.0,
        repetition=0.0,
        mean_word_chars=None,
    )


def test_quality_record_names_its_signal_set_and_reserves_slots() -> None:
    clean = factories.quality_signals()
    noisy = clean.model_copy(update={"replacement_ratio": 0.5})
    built = record([kept("a" * 300, 0, quality=clean), kept("b" * 100, 1, quality=noisy)])
    assert built.quality.signal_set == QUALITY_SIGNAL_SET
    assert (built.quality.classifiers, built.quality.topic) == ((), None)
    assert built.quality.mean.chars == 400
    assert [span.quality for span in built.section_spans] == [
        weighted_quality([(300, clean)]),
        weighted_quality([(100, noisy)]),
    ]


def test_a_row_counts_tokens_and_carries_its_documents_facts() -> None:
    built = record([kept("one two three", 0)])
    assert (built.token_count, built.tokenizer) == (3, "words")
    assert (built.work_size, built.near_duplicate_count, built.synthesis) == (2, 1, None)
    assert (built.language, built.language_script) == ("en", "Latn")
    assert (built.language_score, built.language_share) == (0.99, 1.0)


def test_export_lineage_carries_frames() -> None:
    boxed = SourceRef(
        doc_sha256=DOC, page=2, bbox=BBox(l=72, t=50, r=300, b=70), bbox_precision="element", char_span=(0, 5)
    )
    unpaged = SourceRef(doc_sha256=DOC, element_ref="#/texts/3")
    frame = Frame(
        coord_origin="TOPLEFT", page_width=595.0, page_height=842.0, page_rotation=90, render_dpi=216.0
    )
    lineage = export_lineage(Lineage(sources=(boxed, unpaged), steps=()), {DOC: {2: frame}})
    paged, native = lineage.sources
    assert (paged.frame, paged.quad, paged.bbox, paged.char_span) == (frame, None, boxed.bbox, (0, 5))
    assert (native.frame, native.quad) == (None, None)


def test_a_quad_has_eight_coordinates() -> None:
    page = {"doc_sha256": DOC, "page": 1, "bbox_precision": "page"}
    assert ExportSource.model_validate(page | {"quad": tuple(map(float, range(8)))}).quad is not None
    with pytest.raises(ValueError, match="eight"):
        ExportSource.model_validate(page | {"quad": (1.0, 2.0)})


def test_export_schema_has_no_pre_r1_columns() -> None:
    assert arrow_schema(RowFlags).names == ["sensitivity", "redactions"]
    assert arrow_schema(ExportRecord).names == [
        "id", "text", "doc_sha256", "work_id", "split", "identifiers", "metadata", "work_size",
        "near_duplicate_count", "captured_at", "created_at", "source", "quality_score",
        "chars", "token_count", "tokenizer", "language", "language_script", "language_score",
        "language_share", "section_spans", "page_ends", "quality", "rights", "synthesis", "flags", "lineage",
        "blocks", "images",
    ]  # fmt: skip


def synthetic_record(
    document: ChosenDocument | None = None, generator_license: str | None = None
) -> tuple[SyntheticTextRow, ExportRecord]:
    row = factories.synthetic_text_row("c" * 64)
    record = make_synthetic_record(
        row,
        factories.chosen_document() if document is None else document,
        factories.step("export"),
        tokenizer=factories.WordCounter(),
        generator_license=generator_license,
    )
    return row, record


def test_a_synthetic_record_names_its_generator_prompt_seed_and_passage() -> None:
    row, record = synthetic_record()
    assert record.synthesis == Synthesis(
        kind="rephrase",
        generator_model="qwen3.8-27b",
        revision="unpinned",
        prompt_id="q" * 64,
        seed=7,
        source_ids=("c" * 64,),
        finish_reason="stop",
    )
    assert record.id == record_id(record.doc_sha256, row.text, record.synthesis)
    assert (record.text, record.chars, record.token_count) == (row.text, len(row.text), len(row.text.split()))
    assert record.flags.redactions == 0
    assert [step.op for step in record.lineage.steps][-1] == "export"


def test_a_synthetic_record_is_one_body_span_without_pages() -> None:
    row, record = synthetic_record()
    [span] = record.section_spans
    assert (span.start, span.end, span.kind, span.title, span.depth) == (
        0,
        len(row.text),
        SectionKind.BODY,
        None,
        0,
    )
    assert (span.language, span.quality) == ("en", row.quality)
    assert record.page_ends == ()
    assert record.quality.mean == row.quality
    assert (record.language, record.language_script, record.language_share) == ("en", "Latn", 1.0)


REGIONS = ("KR", "US")
KIM = CreatorName(name="Kim Minsu", kind=CreatorKind.PERSON, role=CreatorRole.AUTHOR)


def test_metadata_with_personal_data_is_dropped_with_its_source() -> None:
    metadata = factories.row_metadata(
        title="홍길동 이력서 010-1234-5678",
        creators=(CreatorName(name="ada@example.org", kind=None, role=CreatorRole.AUTHOR), KIM),
        publisher="Call 650-253-0000",
    )
    cleaned, dropped = clean_metadata(metadata, REGIONS)
    assert dropped == 3
    assert (cleaned.title, cleaned.sources.title) == (None, None)
    assert (cleaned.publisher, cleaned.sources.publisher) == (None, None)
    assert (cleaned.creators, cleaned.sources.creators) == ((KIM,), FieldSource.MODEL)
    assert (cleaned.issued, cleaned.sources.issued) == ("1890", FieldSource.EMBEDDED)
    assert cleaned.described_by == metadata.described_by, "the model's creator is still there"


def test_an_embedded_date_is_bounded_by_the_given_day() -> None:
    future = factories.row_metadata(issued="2031")
    dropped = check_issued(future, date(2026, 10, 1))
    assert (dropped.issued, dropped.sources.issued) == (None, None)
    assert dropped.title == future.title
    assert check_issued(future, date(2030, 1, 1)) == future
    decided = future.model_copy(
        update={"sources": future.sources.model_copy(update={"issued": FieldSource.HUMAN})}
    )
    assert check_issued(decided, date(2026, 10, 1)) == decided, "only embedded dates are re-checked"


def test_captured_at_is_the_files_mtime_in_utc_to_the_microsecond() -> None:
    assert captured_at_of(int(factories.file_row().mtime_ns)) == CAPTURED
    assert captured_at_of(1_791_382_890_123_456_789) == datetime(2026, 10, 7, 14, 21, 30, 123456, tzinfo=UTC)
    assert captured_at_of(0) == datetime(1970, 1, 1, tzinfo=UTC)


def test_source_hashes_the_folder_so_its_files_share_one() -> None:
    assert source_of("/x/a.pdf") == source_of("/x/b.epub") == SOURCE
    assert source_of("/y/a.pdf") != SOURCE
    assert len(source_of("/home/me/books/a.pdf")) == 16


def test_created_at_is_the_issued_date_else_the_files_own_and_never_a_guess() -> None:
    issued, bare = factories.row_metadata(issued="1890"), factories.row_metadata(issued=None)
    today = date(2026, 10, 1)
    assert created_at_of(issued, "2001-02-03", today) == "1890"
    assert created_at_of(bare, "2001-02-03", today) == "2001-02-03"
    assert created_at_of(bare, None, today) is None
    assert created_at_of(bare, "2031", today) is None, "a creation date after the export's day is refused"
    assert created_at_of(bare, "2031", None) == "2031", "unchecked until the day is known"
    assert created_at_of(None, "2001", today) is None, "a synthetic row has no metadata, so no creation date"


def test_a_row_carries_its_documents_capture_creation_and_source() -> None:
    document = factories.chosen_document(captured_at=CAPTURED, source=SOURCE, created="2001-02-03")
    built = record([kept("one two", 0)], document)
    assert (built.captured_at, built.created_at, built.source) == (CAPTURED, "1890", SOURCE)
    undated = replace(document, metadata=factories.row_metadata(issued=None))
    assert record([kept("one two", 0)], undated).created_at == "2001-02-03"


def test_a_rows_quality_score_is_its_scored_blocks_weighted_by_characters() -> None:
    assert weighted_score([(30, 4.0), (10, 0.0), (5, None)]) == 3.0
    assert weighted_score([(5, None)]) is None, "no scored block, no score"
    assert weighted_score([(0, 5.0), (4, 2.5)]) == 2.5, "an empty block weighs nothing"


def test_a_row_names_the_classifier_its_score_is_from() -> None:
    blocks = [replace(kept("a" * 30, 0), quality_score=4.0), replace(kept("b" * 10, 0), quality_score=0.0)]
    classifier = ("edu-1", "0123456789abcdef")
    built = record(blocks, classifier=classifier)
    assert built.quality_score == 3.0
    [entry] = built.quality.classifiers
    assert (entry.classifier_id, entry.version, entry.score, entry.bucket) == (*classifier, 3.0, 3)
    unscored = record([kept("one two", 0)])
    assert (unscored.quality_score, unscored.quality.classifiers) == (None, ())


def test_a_synthetic_row_keeps_capture_and_source_but_not_creation() -> None:
    document = factories.chosen_document(captured_at=CAPTURED, source=SOURCE, created="2001-02-03")
    _, built = synthetic_record(document)
    assert (built.captured_at, built.created_at, built.source) == (CAPTURED, None, SOURCE)
    assert built.quality_score is None, "a synthetic row's text is not the document's"


def test_a_synthetic_row_names_its_generators_license_and_derivative_clause() -> None:
    gemma = "LicenseRef-Gemma-3"
    _, named = synthetic_record(generator_license=gemma)
    assert named.synthesis is not None
    assert (named.synthesis.generator_license, named.synthesis.derivative_clause) == (gemma, True)
    _, unnamed = synthetic_record()
    assert unnamed.synthesis is not None
    assert (unnamed.synthesis.generator_license, unnamed.synthesis.derivative_clause) == (None, None)
    assert unnamed.id == named.id, "the license is not part of a row's identity"
