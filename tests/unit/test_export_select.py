import re
from collections import Counter
from datetime import UTC, datetime
from itertools import groupby, pairwise

from hypothesis import assume, given
from hypothesis import strategies as st

from chaos_to_model.config import ExportProfile
from chaos_to_model.core.curation import SEPARATOR, PiiKind
from chaos_to_model.export.records import (
    ChosenDocument,
    ExportRecord,
    KeptBlock,
    Synthesis,
    group_units,
    section_ancestors,
)
from chaos_to_model.export.select import (
    Admission,
    DocumentFacts,
    Tally,
    admit_synthetic,
    best_editions,
    keep_blocks,
    passes_quality,
)
from chaos_to_model.store.rows import BlockRow, PageStart, SectionRow
from tests import factories
from tests.unit.test_export_records import record


def test_zero_thresholds_are_thresholds_not_unset() -> None:
    noisy = factories.quality_signals().model_copy(update={"replacement_ratio": 0.01, "repetition": 0.2})
    assert passes_quality(noisy, ExportProfile())
    assert not passes_quality(noisy, ExportProfile(max_replacement_ratio=0.0))
    assert not passes_quality(noisy, ExportProfile(max_repetition=0.0))
    assert passes_quality(noisy, ExportProfile(max_repetition=0.2, max_replacement_ratio=0.01))


def test_minimum_letter_ratio() -> None:
    sparse = factories.quality_signals().model_copy(update={"letter_ratio": 0.4})
    assert not passes_quality(sparse, ExportProfile(min_letter_ratio=0.5))
    assert passes_quality(sparse, ExportProfile(min_letter_ratio=0.4))


EMAIL = "ada@example.org"
TEXTS = ["Plain prose here.", f"Mail {EMAIL} today.", f"{EMAIL} opens it.", f"Write {EMAIL}"]
type Findings = dict[int, list[tuple[int, int, PiiKind]]]


@st.composite
def documents(draw: st.DrawFn) -> DocumentFacts:
    blocks: list[BlockRow] = []
    sections: dict[int, SectionRow] = {}
    review: set[int] = set()
    open_sections: list[tuple[int, int]] = []
    page = 1
    for number in range(draw(st.integers(min_value=1, max_value=6))):
        level = draw(st.integers(min_value=1, max_value=3))
        while open_sections and open_sections[-1][0] >= level:
            open_sections.pop()
        parent = open_sections[-1][1] if open_sections else None
        title = f"{draw(st.sampled_from(['Chapter', f'Write to {EMAIL}', 'Notes']))} {number}"
        if draw(st.integers(min_value=0, max_value=3)) == 0:
            review.add(page)
        first = len(blocks)
        blocks.append(_block(first, number, "section_header", title, ((page, 0),)))
        page += 1
        for _ in range(draw(st.integers(min_value=0, max_value=2))):
            text = draw(st.sampled_from(TEXTS))
            cut = draw(st.integers(min_value=0, max_value=len(text) - 1))
            starts = ((page, 0),) if cut == 0 else ((page, 0), (page + 1, cut))
            page += len(starts)
            blocks.append(_block(len(blocks), number, "text", text, starts))
        sections[number] = factories.section_row().model_copy(
            update={
                "section_no": number,
                "parent_no": parent,
                "level": level,
                "title": title,
                "path": (title,),
                "first_block": first,
                "last_block": len(blocks) - 1,
            }
        )
        open_sections.append((level, number))
    findings = {
        block.block_no: [
            (match.start(), match.end(), PiiKind.EMAIL) for match in re.finditer(re.escape(EMAIL), block.text)
        ]
        for block in blocks
    }
    return DocumentFacts(
        blocks=tuple(blocks), sections=sections, annotations={}, findings=findings, review=frozenset(review)
    )


def _block(
    number: int, section_no: int, label: str, text: str, starts: tuple[tuple[int, int], ...]
) -> BlockRow:
    return factories.block_row(number, text).model_copy(
        update={
            "section_no": section_no,
            "label": label,
            "pages": tuple(sorted({page for page, _ in starts})),
            "page_starts": tuple(PageStart(page=page, start=start) for page, start in starts),
        }
    )


def kept_of(facts: DocumentFacts) -> list[KeptBlock]:
    return keep_blocks(facts, ExportProfile(boilerplate_works=0), frozenset(), Tally())


def one_section(*blocks: BlockRow, findings: Findings | None = None) -> DocumentFacts:
    section = factories.section_row().model_copy(
        update={"section_no": 0, "parent_no": None, "title": None, "first_block": 0, "last_block": 1}
    )
    return DocumentFacts(
        blocks=blocks, sections={0: section}, annotations={}, findings=findings or {}, review=frozenset()
    )


def test_a_page_whose_text_a_redaction_took_has_no_end() -> None:
    text = f"Write to {EMAIL}"
    split = _block(0, 0, "text", text, ((1, 0), (2, text.index("example"))))
    later = _block(1, 0, "text", "Plain prose on the third page.", ((3, 0),))
    findings = {0: [(text.index(EMAIL), len(text), PiiKind.EMAIL)]}
    for blocks in ((split,), (split, later)):
        row = record(kept_of(one_section(*blocks, findings=findings)))
        assert [end.page for end in row.page_ends] == [1, 3][: len(blocks)]


@given(documents())
def test_kept_rows_redact_titles_and_keep_every_offset_exact(facts: DocumentFacts) -> None:
    kept = kept_of(facts)
    assume(kept)
    row = record(kept)
    text, spans, ends = row.text, row.section_spans, row.page_ends
    assert EMAIL not in text
    assert all(EMAIL not in (span.title or "") for span in spans)
    assert (spans[0].start, spans[-1].end) == (0, row.chars)
    assert all(a.end == b.start for a, b in pairwise(spans))
    for span in spans:
        assert span.title is None or text[span.start :].startswith(span.title)
    present = {block.section.number for block in kept}
    ancestors = section_ancestors(facts.sections.values())
    runs = [number for number, _ in groupby(block.section.number for block in kept)]
    assert [span.depth for span in spans] == [sum(a in present for a in ancestors[number]) for number in runs]
    assert [end.page for end in ends] == sorted({end.page for end in ends})
    assert [end.end for end in ends] == sorted({end.end for end in ends})
    assert ends[-1].end == row.chars
    assert all(text[a:b].strip() for a, b in pairwise([0, *(end.end for end in ends)]))
    starts = [span.start for span in spans if span.depth == 0]
    sections = [record(unit).text for unit in group_units(kept, unit="section", min_chars=0)]
    assert sections == [
        text[a:b].removesuffix(SEPARATOR) for a, b in zip(starts, [*starts[1:], row.chars], strict=True)
    ]


def test_kept_blocks_carry_their_block_ids() -> None:
    first = _block(0, 0, "text", "First paragraph of prose.", ((1, 0),)).model_copy(update={"id": "1" * 64})
    second = _block(1, 0, "text", "Second paragraph of prose.", ((1, 0),)).model_copy(update={"id": "2" * 64})
    assert [block.block_id for block in kept_of(one_section(first, second))] == ["1" * 64, "2" * 64]


def synthetic(row_id: str, text: str, split: str = "train") -> ExportRecord:
    made = Synthesis(
        kind="rephrase",
        generator_model="m",
        revision="r",
        prompt_id="p" * 64,
        seed=1,
        source_ids=("c" * 64,),
        finish_reason="stop",
    )
    return factories.export_record(split, text).model_copy(update={"id": row_id * 64, "synthesis": made})


def test_synthetic_rows_stay_in_train() -> None:
    tally = Tally()
    kept = admit_synthetic(
        [synthetic("1", "a" * 10), synthetic("2", "b" * 10, "test")], train_chars=100, share=0.5, tally=tally
    )
    assert [row.id for row in kept] == ["1" * 64]
    assert tally.synthetic == {"held_out": 1}


def test_synthetic_duplicates_keep_the_smaller_id() -> None:
    tally = Tally()
    rows = [synthetic("2", "Same text."), synthetic("1", "same  TEXT")]
    assert [row.id for row in admit_synthetic(rows, train_chars=100, share=0.5, tally=tally)] == ["1" * 64]
    assert tally.synthetic == {"duplicate": 1}


def test_the_cap_takes_rows_in_id_order_and_stops_at_the_first_overflow() -> None:
    rows = [synthetic("3", "c" * 10), synthetic("1", "a" * 10), synthetic("2", "b" * 15), synthetic("4", "d")]
    tally = Tally()
    kept = admit_synthetic(rows, train_chars=30, share=0.4, tally=tally)
    assert [row.id for row in kept] == ["1" * 64]
    assert tally.synthetic == {"over_share": 3}
    assert len(admit_synthetic(rows, train_chars=30, share=1.0, tally=Tally())) == 4
    assert admit_synthetic(rows, train_chars=30, share=0.0, tally=Tally()) == []


def edition(name: str, media_type: str, *, captured: int | None, chars: int = 1000) -> ChosenDocument:
    return factories.chosen_document(
        doc_sha256=name * 64,
        work_id="w" * 64,
        media_type=media_type,
        chars=chars,
        captured_at=None if captured is None else datetime(2026, 11, captured, tzinfo=UTC),
    )


def kept_edition(*editions: ChosenDocument) -> str:
    selection = best_editions(
        Admission(documents={document.doc_sha256: document for document in editions}, excluded=Counter())
    )
    [chosen] = selection.chosen
    assert selection.excluded == {"duplicate": len(editions) - 1}
    return chosen.doc_sha256[0]


def test_format_comes_before_recency() -> None:
    assert kept_edition(edition("a", "pdf", captured=5), edition("b", "epub", captured=1)) == "b"
    assert kept_edition(edition("a", "png", captured=5), edition("b", "pdf", captured=1)) == "b"


def test_within_a_format_the_latest_capture_wins_before_the_longest() -> None:
    old, new = edition("a", "pdf", captured=1, chars=9000), edition("b", "pdf", captured=5, chars=10)
    assert kept_edition(old, new) == "b"


def test_an_uncaptured_edition_comes_after_a_captured_one_and_length_breaks_the_rest() -> None:
    assert (
        kept_edition(edition("a", "pdf", captured=None, chars=9000), edition("b", "pdf", captured=1)) == "b"
    )
    assert (
        kept_edition(edition("a", "pdf", captured=None), edition("b", "pdf", captured=None, chars=2000))
        == "b"
    )
    assert kept_edition(edition("b", "pdf", captured=3), edition("a", "pdf", captured=3)) == "a", (
        "then digest"
    )


def test_best_editions_omits_duplicate_key_when_no_work_has_duplicates() -> None:
    first = factories.chosen_document(doc_sha256="a" * 64, work_id="w1")
    second = factories.chosen_document(doc_sha256="b" * 64, work_id="w2")
    selection = best_editions(
        Admission(documents={first.doc_sha256: first, second.doc_sha256: second}, excluded=Counter())
    )
    assert len(selection.chosen) == 2
    assert "duplicate" not in selection.excluded
    assert selection.excluded == {}
