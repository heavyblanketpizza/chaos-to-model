import itertools
from functools import partial
from pathlib import Path
from typing import Literal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.config import ComposeConfig, ExportProfile, WorkspaceConfig
from chaos_to_model.core.curation import FigureKind, SectionKind
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.lineage import BBox, Lineage, SourceRef
from chaos_to_model.core.multimodal import AssetRole
from chaos_to_model.export.select import select_documents
from chaos_to_model.linebreaks import line_ends
from chaos_to_model.stages.compose import (
    BlockDraft,
    ComposeStage,
    ParseFrame,
    build_blocks,
    build_chunks,
    build_sections,
    page_frames,
    reads_as_prose,
    render_dpi_for,
    section_kind,
)
from chaos_to_model.store.rows import AssetRow, ElementRow, FigureRow, HeadRow, PageFrame, make_object, utcnow
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from tests import factories
from tests.curation import Seed, curate, paginated, seed_workspace
from tests.factories import DOC, PRODUCER, step
from tests.pipeline.helpers import inline, run

PARSE = "a" * 64
_refs = itertools.count()


def element(  # noqa: PLR0913
    text: str,
    *,
    page: int | None = None,
    label: str = "text",
    layer: str = "body",
    level: int | None = None,
    self_ref: str | None = None,
    char_span: tuple[int, int] | None = None,
    parse_id: str = PARSE,
    picture_ref: str | None = None,
) -> ElementRow:
    source = (
        SourceRef(doc_sha256=DOC, page=page, bbox_precision="page")
        if page is not None
        else SourceRef(doc_sha256=DOC)
    )
    return make_object(
        ElementRow,
        producer=PRODUCER,
        lineage=Lineage(sources=(source,), steps=(step("flatten"),)),
        parse_id=parse_id,
        doc_sha256=DOC,
        page_no=page,
        seq=next(_refs),
        self_ref=self_ref or f"#/texts/{next(_refs)}",
        parent_ref="#/body",
        label=label,
        content_layer=layer,
        text=text,
        level=level,
        html=None,
        latex=None,
        bbox=None,
        bbox_precision="page" if page is not None else "none",
        char_span=char_span,
        picture_ref=picture_ref,
    )


build = partial(build_blocks, max_chars=4000)
CHART_DATA = "| Month | Apples |\n|---|---|\n| Jan | 12 |"
PICTURE = "#/pictures/0"


def texts(blocks: list[BlockDraft]) -> list[str]:
    return [block.text for block in blocks]


def labelled(blocks: list[BlockDraft]) -> list[tuple[str, str]]:
    return [(block.label, block.text) for block in blocks]


def picture(ref: str = PICTURE, page: int | None = 1) -> ElementRow:
    return element("", label="picture", self_ref=ref, page=page)


@pytest.mark.parametrize(
    ("first", "second", "joined", "turn"),
    [
        (("Split ", (0, 6)), ("across pages.", (6, 19)), "Split across pages.", 6),
        (("does not end", (0, 12)), ("but continues", (13, 26)), "does not end but continues", 13),
        (("word ", (0, 5)), (" next", (5, 10)), "word next", 5),
    ],
)
def test_split_item_parts_join_into_one_block_with_the_readers_separator(
    first: tuple[str, tuple[int, int]], second: tuple[str, tuple[int, int]], joined: str, turn: int
) -> None:
    parts = [
        element(text, page=page, self_ref="#/texts/9", char_span=span)
        for page, (text, span) in enumerate((first, second), start=1)
    ]
    [block] = build(parts)
    assert (block.text, block.pages, block.page_starts) == (joined, (1, 2), ((1, 0), (2, turn)))
    assert block.element_ids == tuple(part.id for part in parts)
    assert {source.page for source in block.lineage.sources} == {1, 2}


def test_same_self_ref_in_another_parse_is_another_item() -> None:
    first = element("Base reading.", page=1, self_ref="#/texts/1")
    second = element("VLM reading.", page=2, self_ref="#/texts/1", parse_id="b" * 64)
    assert texts(build([first, second])) == ["Base reading.", "VLM reading."]


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("the infor-", "mation age", [("the information age", ((1, 0), (2, 9)))]),
        ("end of a", "sentence", [("end of a sentence", ((1, 0), (2, 9)))]),
        ("데이터", "합성", [("데이터 합성", ((1, 0), (2, 4)))]),
        ("数据", "合成", [("数据合成", ((1, 0), (2, 2)))]),
        ("データ", "ごうせい", [("データごうせい", ((1, 0), (2, 3)))]),
        ("A full stop.", "next", [("A full stop.", ((1, 0),)), ("next", ((2, 0),))]),
        ("Ends", "Capital", [("Ends", ((1, 0),)), ("Capital", ((2, 0),))]),
        ("well-", "Known", [("well-", ((1, 0),)), ("Known", ((2, 0),))]),
    ],
)
def test_page_break_continuation_and_where_the_next_page_starts(
    before: str, after: str, expected: list[tuple[str, tuple[tuple[int, int], ...]]]
) -> None:
    blocks = build([element(before, page=1), element(after, page=2)])
    assert [(block.text, block.page_starts) for block in blocks] == expected


def test_a_block_on_one_page_starts_there_and_a_native_block_has_no_pages() -> None:
    on_page, native = build([element("On a page.", page=3), element("Native.")])
    assert (on_page.page_starts, native.page_starts) == (((3, 0),), ())


def test_split_item_text_survives_when_no_seam_mark_is_free() -> None:
    marks = "".join(map(chr, range(0xFDD0, 0xFDF0)))
    head = f"{marks} opens on one page"
    first = element(head, page=1, self_ref="#/texts/6", char_span=(0, len(head)))
    second = element(
        "and ends on the next.", page=2, self_ref="#/texts/6", char_span=(len(head) + 1, len(head) + 22)
    )
    [block] = build([first, second])
    assert block.text.endswith("opens on one page and ends on the next.")
    assert block.page_starts == ((1, 0),)


_PART = st.text(alphabet=st.sampled_from("ab xy\n.-데이터数据"), min_size=1, max_size=30).filter(str.strip)


@given(st.lists(_PART, min_size=2, max_size=4))
def test_split_items_keep_their_text_and_locate_every_page(parts: list[str]) -> None:
    elements = [
        element(part, page=number, self_ref="#/texts/99", char_span=(0, len(part)))
        for number, part in enumerate(parts, start=1)
    ]
    [block] = build_blocks(elements, max_chars=100_000)
    assert block.text == " ".join("".join(parts).split())
    assert not any(0xFDD0 <= ord(char) <= 0xFDEF for char in block.text)
    pages = [page for page, _ in block.page_starts]
    starts = [start for _, start in block.page_starts]
    assert pages == list(range(1, len(parts) + 1))
    assert starts[0] == 0
    assert starts == sorted(set(starts))
    ends = [*starts[1:], len(block.text)]
    for part, start, end in zip(parts, starts, ends, strict=True):
        assert not block.text[start].isspace()
        assert block.text[start:end].split() == part.split()


def test_oversized_block_pieces_rebase_page_starts() -> None:
    sentence = "This sentence is about forty characters. "
    first = element(sentence * 60, page=1, self_ref="#/texts/8", char_span=(0, 2460))
    second = element(sentence * 60, page=2, self_ref="#/texts/8", char_span=(2460, 4920))
    head, tail = build([first, second])
    assert (head.pages, head.page_starts) == ((1, 2), ((1, 0), (2, 2460)))
    assert (tail.pages, tail.page_starts) == ((2,), ((2, 0),))
    assert head.text[2460:].startswith("This sentence")


def test_repeated_item_is_attributed_to_its_first_page() -> None:
    table = [element("| a | b |", page=page, label="table", self_ref="#/tables/0") for page in (3, 4)]
    [block] = build(table)
    assert (block.pages, block.page_starts) == ((3, 4), ((3, 0),))


@pytest.mark.parametrize(
    ("route", "media", "dpi"),
    [
        ("standard", MediaType.PDF, None),
        ("standard_force_ocr", MediaType.PDF, 216.0),
        ("vlm:paddleocr-vl", MediaType.PDF, 144.0),
        ("standard", MediaType.PNG, 216.0),
        ("vlm:glm-ocr", MediaType.TIFF, 144.0),
        ("native", MediaType.EPUB, None),
    ],
)
def test_render_dpi_by_route(route: str, media: MediaType, dpi: float | None) -> None:
    assert render_dpi_for(route, media) == dpi


def test_page_frames_come_from_the_parse_each_page_was_read_by_if_it_sized_the_page() -> None:
    base, vlm = "a" * 64, "b" * 64
    elements = [
        element("Page one.", page=1, parse_id=base),
        element("Page two, escalated.", page=2, parse_id=vlm),
        element("Native, no page."),
        element("Page three, unsized.", page=3, parse_id=base),
    ]
    parses = {
        base: ParseFrame(route="standard", sizes={1: (595.0, 842.0), 2: (595.0, 842.0)}),
        vlm: ParseFrame(route="vlm:paddleocr-vl", sizes={2: (612.0, 792.0)}),
    }
    frames = page_frames(elements, parses, rotations={2: 90}, media=MediaType.PDF)
    assert frames == (
        PageFrame(page=1, width=595.0, height=842.0, rotation=0, render_dpi=None),
        PageFrame(page=2, width=612.0, height=792.0, rotation=90, render_dpi=144.0),
    )


def test_continuation_needs_consecutive_pages_and_text_blocks() -> None:
    gap = [element("end of a", page=1), element("sentence", page=3)]
    header = [element("Chapter", page=1, label="section_header", level=1), element("one", page=2)]
    native = [element("end of a"), element("sentence")]
    for elements in (gap, header, native):
        assert len(build(elements)) == 2


def test_furniture_pictures_and_empty_text_are_not_admitted() -> None:
    elements = [
        element("Running Head", page=1, label="page_header", layer="furniture"),
        element("Figure caption text", page=1, label="picture"),
        element("   ", page=1),
        element("Body.", page=1),
    ]
    assert texts(build(elements)) == ["Body."]


def placed(text: str, *, page: int, left: float, top: float = 400.0) -> ElementRow:
    return element(text, page=page).model_copy(
        update={"bbox": BBox(l=left, t=top, r=left + 8, b=top + 10), "bbox_precision": "element"}
    )


WIDTHS = {(PARSE, page): 500.0 for page in range(1, 6)}


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("Little Bear found a red balloon.", True),
        ("작은 곰", True),
        ("小熊", True),
        ("Jan", False),
        ("12", False),
        ("2019", False),
        ("—", False),
        ("x", False),
    ],
)
def test_reads_as_prose(text: str, kept: bool) -> None:
    assert reads_as_prose(text) is kept


def test_text_inside_a_picture_is_kept_when_it_reads_as_prose() -> None:
    elements = [
        picture(page=None),
        element("Figure 1. A bear.", label="caption", picture_ref=PICTURE),
        element("Little Bear found a red balloon.", label="section_header", picture_ref=PICTURE),
        element("Jan", picture_ref=PICTURE),
        element("12", picture_ref=PICTURE),
        element("Next morning he walked to the river."),
    ]
    blocks = build(elements)
    assert labelled(blocks) == [
        ("caption", "Figure 1. A bear."),
        ("section_header", "Little Bear found a red balloon."),
        ("text", "Next morning he walked to the river."),
    ]


def figure(  # noqa: PLR0913
    text: str,
    *,
    part: Literal["description", "data"] = "description",
    kind: FigureKind = FigureKind.PHOTOGRAPH,
    anchor: str = PICTURE,
    page: int | None = 1,
    parse_id: str = PARSE,
) -> FigureRow:
    return factories.figure_row(
        text=text,
        part=part,
        kind=kind,
        anchor=anchor,
        page_no=page,
        parse_id=parse_id,
        html=None if part == "description" else "<table></table>",
    )


def test_a_figure_stands_where_its_picture_stood() -> None:
    elements = [
        element("Before the chart.", page=1),
        picture(),
        element("Figure 1. Apples sold.", label="caption", picture_ref=PICTURE, page=1),
        element("After the chart.", page=1),
    ]
    described = figure("A bar chart of apples   sold each month.", kind=FigureKind.CHART)
    data = figure(CHART_DATA, part="data", kind=FigureKind.CHART)
    blocks = build(elements, figures=[data, described])
    assert labelled(blocks) == [
        ("text", "Before the chart."),
        ("figure", "A bar chart of apples sold each month."),
        ("chart", CHART_DATA),
        ("caption", "Figure 1. Apples sold."),
        ("text", "After the chart."),
    ]
    at = blocks[1]
    assert (at.pages, at.page_starts, at.element_ids) == ((1,), ((1, 0),), (elements[1].id,))
    assert at.lineage == described.lineage


def test_the_text_inside_a_chart_is_its_data_and_inside_an_illustration_the_pages_text() -> None:
    art = "#/pictures/1"
    elements = [
        picture(),
        element("Apples sold per month", picture_ref=PICTURE, page=1),
        element("12", picture_ref=PICTURE, page=1),
        picture(art, page=2),
        element("BOOM!", picture_ref=art, page=2),
    ]
    figures = [
        figure("A chart.", kind=FigureKind.CHART),
        figure(CHART_DATA, part="data", kind=FigureKind.CHART),
        figure("A dog barks at the moon.", kind=FigureKind.ILLUSTRATION, anchor=art, page=2),
    ]
    blocks = build(elements, figures=figures)
    assert labelled(blocks) == [
        ("figure", "A chart."),
        ("chart", CHART_DATA),
        ("figure", "A dog barks at the moon."),
        ("text", "BOOM!"),
    ]


def test_the_text_inside_a_chart_read_without_data_is_kept_as_prose() -> None:
    elements = [
        picture(),
        element("Apples sold per month", picture_ref=PICTURE, page=1),
        element("12", picture_ref=PICTURE, page=1),
    ]
    blocks = build(elements, figures=[figure("A bar chart.", kind=FigureKind.CHART)])
    assert texts(blocks) == ["A bar chart.", "Apples sold per month"]


def test_a_pictures_footnote_is_kept_whatever_the_figure() -> None:
    elements = [
        picture(),
        element("Source: the orchard's ledger.", label="footnote", picture_ref=PICTURE, page=1),
    ]
    figures = [
        figure("A bar chart.", kind=FigureKind.CHART),
        figure(CHART_DATA, part="data", kind=FigureKind.CHART),
    ]
    blocks = build(elements, figures=figures)
    assert texts(blocks)[-1] == "Source: the orchard's ledger."


def test_a_page_figure_follows_the_last_text_of_its_page() -> None:
    elements = [
        element("Page one.", page=1),
        element("Page two ends.", page=2),
        element("Page three.", page=3),
    ]
    blocks = build(elements, figures=[figure("A forest at night.", anchor="page:2", page=2)])
    assert texts(blocks) == ["Page one.", "Page two ends.", "A forest at night.", "Page three."]
    assert blocks[2].element_ids == ()


def test_a_page_figure_on_a_page_without_text_keeps_its_place() -> None:
    wordless = figure("A wordless spread of a forest.", anchor="page:2", page=2)
    blocks = build([element("Page one.", page=1), element("Page three.", page=3)], figures=[wordless])
    assert texts(blocks) == ["Page one.", "A wordless spread of a forest.", "Page three."]
    last = figure("The end, in pictures.", anchor="page:4", page=4)
    blocks = build([element("Page one.", page=1)], figures=[last])
    assert texts(blocks) == ["Page one.", "The end, in pictures."]


def test_a_figure_waits_for_the_sentence_it_interrupts() -> None:
    elements = [
        element("And then he", page=1),
        picture(page=2),
        element("saw a red balloon.", page=2),
        element("The end.", page=2),
    ]
    blocks = build(elements, figures=[figure("A bear holds a balloon.", page=2)])
    assert labelled(blocks) == [
        ("text", "And then he saw a red balloon."),
        ("figure", "A bear holds a balloon."),
        ("text", "The end."),
    ]


def test_a_caption_floats_with_its_figure() -> None:
    elements = [
        element("And then he walked down to the", page=1),
        picture(page=2),
        element("Figure 2. The river.", label="caption", picture_ref=PICTURE, page=2),
        element("river and sat down.", page=2),
    ]
    blocks = build(elements, figures=[figure("A bear by a river.", page=2)])
    assert labelled(blocks) == [
        ("text", "And then he walked down to the river and sat down."),
        ("figure", "A bear by a river."),
        ("caption", "Figure 2. The river."),
    ]


def test_a_figure_continues_no_text() -> None:
    elements = [element("A sentence that runs on", page=1), picture()]
    blocks = build(elements, figures=[figure("and a description after it.", page=1)])
    assert texts(blocks) == ["A sentence that runs on", "and a description after it."]


def test_a_figure_of_a_picture_no_longer_read_is_left_out() -> None:
    elements = [picture(), element("Text.", page=1)]
    stale = figure("A bear.", parse_id="b" * 64)
    assert texts(build(elements, figures=[stale])) == ["Text."]


def test_a_thumb_index_tab_is_left_out_and_not_joined_to_the_next_page() -> None:
    elements = [
        element("시비관리가 필요하다. 시설은 피복재와", page=1),
        *(placed("과", page=page, left=471 + page % 2, top=100.0 * page) for page in (1, 2, 3)),
        element("피복은 찢어짐이 없게 한다.", page=2),
    ]
    assert texts(build(elements, widths=WIDTHS)) == [
        "시비관리가 필요하다. 시설은 피복재와 피복은 찢어짐이 없게 한다."
    ]


def test_a_short_text_is_no_tab_off_the_edge_away_from_its_place_or_on_too_few_pages() -> None:
    header_cells = [placed("구분", page=page, left=100) for page in (1, 2, 3)]
    strays = [placed("가", page=1, left=471), placed("가", page=2, left=10), placed("가", page=3, left=30)]
    twice = [placed("나", page=page, left=471) for page in (1, 2)]
    for elements in (header_cells, strays, twice):
        kept = " ".join(texts(build(elements, widths=WIDTHS)))
        assert kept.count(elements[0].text) == len(elements)


def test_a_space_the_text_layer_shows_inside_a_word_is_closed_up() -> None:
    ends = {
        1: line_ends("작업은 가공원료로 이용할 경우\r\n에는 이 품종을 \r\n중심으로 판매되는 방법으\r\n12"),
        2: line_ends("로 판매한다."),
    }
    elements = [
        element("작업은 가공원료로 이용할 경우 에는 이 품종을 중심으로 판매되는 방법으", page=1),
        element("로 판매한다.", page=2),
    ]
    [block] = build(elements, ends=ends)
    assert block.text == "작업은 가공원료로 이용할 경우에는 이 품종을 중심으로 판매되는 방법으로 판매한다."
    assert block.text[block.page_starts[1][1] :] == "로 판매한다."


def test_a_heading_set_on_two_lines_keeps_its_space() -> None:
    layer = "제2장\r\n생리·생태\r\n작업은 가공원료로 이용할 경우\r\n에는 이 품종을 \r\n중심으로"
    ends = {1: line_ends(layer)}
    elements = [
        element("제2장 생리·생태", page=1, label="section_header", level=1),
        element("작업은 가공원료로 이용할 경우 에는 이 품종을 중심으로", page=1),
    ]
    assert texts(build(elements, ends=ends)) == [
        "제2장 생리·생태",
        "작업은 가공원료로 이용할 경우에는 이 품종을 중심으로",
    ]


def test_a_text_layer_that_marks_no_word_end_closes_nothing_up() -> None:
    text = "작업은 가공원료로 이용할 경우 에는 이 품종을 중심으로"
    ends = {1: line_ends("작업은 가공원료로 이용할 경우\r\n에는 이 품종을\r\n중심으로")}
    assert texts(build([element(text, page=1)], ends=ends)) == [text]


def test_text_is_repaired_and_whitespace_collapses_except_code_and_tables() -> None:
    elements = [
        element("cafÃ©  menu\n\twith   spaces"),
        element("def f():\n    return 1   \n", label="code"),
        element("| a | b |\n|---|---|  \n| 1 | 2 |", label="table"),
    ]
    assert texts(build(elements)) == [
        "café menu with spaces",
        "def f():\n    return 1",
        "| a | b |\n|---|---|\n| 1 | 2 |",
    ]


def test_a_contents_leader_the_text_layer_left_unmapped_is_ellipses() -> None:
    elements = [
        element("1. 과수 시설재배의 중요성\t����008"),
        element("| 2. 감귤 ��� 148 |\n| 3. 배 ��270 |", label="table"),
        element("상표 � 2023년, 끝�� 또는 ��12345"),
    ]
    assert texts(build(elements)) == [
        "1. 과수 시설재배의 중요성 …………008",
        "| 2. 감귤 ……… 148 |\n| 3. 배 ……270 |",
        "상표 � 2023년, 끝�� 또는 ��12345",
    ]


def test_oversized_block_splits_at_sentences() -> None:
    sentence = "This sentence is about forty characters. "
    pieces = build([element(sentence * 225)])
    assert len(pieces) == 3
    assert all(len(piece.text) <= 4000 and piece.text.endswith(".") for piece in pieces)
    assert " ".join(texts(pieces)) == (sentence * 225).strip()


def test_oversized_code_splits_between_lines() -> None:
    code = "\n".join(f"    line_{number:04} = {number}" for number in range(300))
    pieces = build([element(code, label="code")])
    assert len(pieces) == 2
    assert "\n".join(texts(pieces)) == code


def test_unbreakable_text_hard_splits() -> None:
    pieces = build([element("x" * 9000)])
    assert [len(piece.text) for piece in pieces] == [4000, 4000, 1000]


def test_cjk_sentences_split_without_spaces() -> None:
    pieces = build([element("데이터 합성입니다。" * 500)])
    assert all(len(piece.text) <= 4000 and piece.text.endswith("。") for piece in pieces)


def draft(text: str, *, header: int | None = None, label: str = "text") -> BlockDraft:
    return BlockDraft(
        element_ids=("e" * 64,),
        label="section_header" if header is not None else label,
        level=header,
        pages=(),
        text=text,
        lineage=Lineage(sources=(SourceRef(doc_sha256=DOC),), steps=()),
        page_starts=(),
    )


def test_sections_nest_by_level_and_inherit_kind() -> None:
    blocks = [
        draft("Preface text."),
        draft("Chapter 1", header=1),
        draft("Body."),
        draft("Section 1.1", header=2),
        draft("More."),
        draft("Index", header=1),
        draft("Names", header=2),
        draft("Ada, 3"),
    ]
    sections = build_sections(blocks)
    assert [(s.section_no, s.parent_no, s.level, s.title, s.kind) for s in sections] == [
        (0, None, 0, None, SectionKind.BODY),
        (1, None, 1, "Chapter 1", SectionKind.BODY),
        (2, 1, 2, "Section 1.1", SectionKind.BODY),
        (3, None, 1, "Index", SectionKind.INDEX),
        (4, 3, 2, "Names", SectionKind.INDEX),
    ]
    assert [(s.first_block, s.last_block) for s in sections] == [(0, 0), (1, 2), (3, 4), (5, 5), (6, 7)]
    assert sections[2].path == ("Chapter 1", "Section 1.1")


def test_a_document_starting_with_a_header_or_without_blocks_has_no_empty_section() -> None:
    sections = build_sections([draft("Chapter 1", header=1), draft("Body.")])
    assert [(s.section_no, s.title, s.first_block, s.last_block) for s in sections] == [
        (0, "Chapter 1", 0, 1)
    ]
    assert build_sections([]) == []


@pytest.mark.parametrize(
    ("title", "kind"),
    [
        ("Contents", SectionKind.TOC),
        ("TABLE OF CONTENTS", SectionKind.TOC),
        ("목 차", SectionKind.TOC),
        ("目次", SectionKind.TOC),
        ("Inhaltsverzeichnis", SectionKind.TOC),
        ("Index", SectionKind.INDEX),
        ("찾아보기", SectionKind.INDEX),
        ("Bibliography", SectionKind.REFERENCES),
        ("References.", SectionKind.REFERENCES),
        ("참고문헌", SectionKind.REFERENCES),
        ("Chapter 1", SectionKind.BODY),
        ("Indexing strategies", SectionKind.BODY),
        (None, SectionKind.BODY),
    ],
)
def test_section_kind_keywords(title: str | None, kind: SectionKind) -> None:
    assert section_kind(title) is kind


def test_front_is_a_short_first_section_before_a_header_with_a_copyright_marker() -> None:
    front = [draft("Copyright © 1999 Example Press. All rights reserved."), draft("Chapter 1", header=1)]
    plain = [draft("An abstract before the first header."), draft("Introduction", header=1)]
    headless = [draft("Copyright © 1999 Example Press.")]
    long = [draft("A chapter on copyright law. " * 200), draft("Notes", header=1)]
    later = [draft("Chapter 1", header=1), draft("Body."), draft("Notes", header=1), draft("© 1999 someone")]
    assert build_sections(front)[0].kind is SectionKind.FRONT
    assert build_sections(long)[0].kind is SectionKind.BODY
    assert build_sections(plain)[0].kind is SectionKind.BODY
    assert build_sections(headless)[0].kind is SectionKind.BODY
    assert [s.kind for s in build_sections(later)] == [SectionKind.BODY, SectionKind.BODY]


def _chunk_texts(blocks: list[BlockDraft], target: int) -> list[list[str]]:
    sections = build_sections(blocks)
    chunks = build_chunks(blocks, sections, target)
    return [[blocks[i].text for i in range(c.first_block, c.last_block + 1)] for c in chunks]


def test_chunks_pack_to_target_and_keep_headers_and_titles_with_their_text() -> None:
    blocks = [draft("H", header=1), draft("a" * 10), draft("b" * 10), draft("c" * 10), draft("H2", header=1)]
    assert _chunk_texts(blocks, target=22) == [["H", "a" * 10], ["b" * 10, "c" * 10], ["H2"]]
    titled = [draft("Title", label="title"), draft("a" * 30), draft("b" * 30)]
    assert _chunk_texts(titled, target=20) == [["Title", "a" * 30], ["b" * 30]]


@st.composite
def documents(draw: st.DrawFn) -> list[BlockDraft]:
    count = draw(st.integers(min_value=0, max_value=30))
    return [
        draft("x" * draw(st.integers(1, 60)), header=1)
        if draw(st.booleans()) and draw(st.booleans())
        else draft("y" * draw(st.integers(1, 60)))
        for _ in range(count)
    ]


@given(documents(), st.integers(min_value=1, max_value=120))
def test_chunks_partition_blocks_within_sections(blocks: list[BlockDraft], target: int) -> None:
    sections = build_sections(blocks)
    chunks = build_chunks(blocks, sections, target)
    covered = [i for chunk in chunks for i in range(chunk.first_block, chunk.last_block + 1)]
    assert covered == list(range(len(blocks)))
    for chunk in chunks:
        section = sections[chunk.section_no]
        assert section.first_block <= chunk.first_block <= chunk.last_block <= section.last_block
        members = blocks[chunk.first_block : chunk.last_block + 1]
        size = sum(len(block.text) for block in members) + 2 * (len(members) - 1)
        leading_headers = all(block.label == "section_header" for block in members[:-1])
        assert size <= target or leading_headers
        if members[-1].label == "section_header":
            assert section.first_block == section.last_block


def test_titles_are_the_top_level_when_a_document_has_several() -> None:
    blocks = [
        draft("On Presses", label="title"),
        draft("Copyright © 1900 Old Press."),
        draft("Contents", label="title"),
        draft("Chapter One, page 3."),
        draft("Chapter One", label="title"),
        draft("Body."),
        draft("A Part", header=1),
        draft("More."),
        draft("A Detail", header=2),
        draft("Most."),
    ]
    sections = build_sections(blocks, h1_titles=True)
    assert [(s.title, s.level, s.parent_no, s.kind) for s in sections] == [
        ("On Presses", 1, None, SectionKind.FRONT),
        ("Contents", 1, None, SectionKind.TOC),
        ("Chapter One", 1, None, SectionKind.BODY),
        ("A Part", 2, 2, SectionKind.BODY),
        ("A Detail", 3, 3, SectionKind.BODY),
    ]


def test_an_index_s_letter_headings_are_index_too() -> None:
    blocks = [
        draft("Chapter One", label="title"),
        draft("Body."),
        draft("Index", label="title"),
        draft("A", header=1),
        draft("apples, 3"),
        draft("B", header=1),
        draft("bells, 4"),
    ]
    assert [(s.title, s.parent_no, s.kind) for s in build_sections(blocks, h1_titles=True)] == [
        ("Chapter One", None, SectionKind.BODY),
        ("Index", None, SectionKind.INDEX),
        ("A", 1, SectionKind.INDEX),
        ("B", 1, SectionKind.INDEX),
    ]


def test_a_single_title_keeps_section_headers_at_their_level() -> None:
    blocks = [
        draft("On Presses", label="title"),
        draft("Intro."),
        draft("Chapter One", header=1),
        draft("Body."),
    ]
    assert [(s.title, s.level, s.parent_no) for s in build_sections(blocks, h1_titles=True)] == [
        ("On Presses", 1, None),
        ("Chapter One", 1, None),
    ]


def test_a_pdf_s_titles_never_take_in_its_chapters() -> None:
    blocks = [
        draft("A Book", label="title"),
        draft("Contents", label="title"),
        draft("Chapter One 1. Chapter Two 9."),
        draft("Chapter One", header=1),
        draft("Body."),
        draft("Chapter Two", header=1),
        draft("More."),
    ]
    assert [(s.title, s.parent_no, s.kind) for s in build_sections(blocks)] == [
        ("A Book", None, SectionKind.BODY),
        ("Contents", None, SectionKind.TOC),
        ("Chapter One", None, SectionKind.BODY),
        ("Chapter Two", None, SectionKind.BODY),
    ]


def _asset(
    *,
    doc_sha256: str = DOC,
    role: AssetRole = AssetRole.PAGE,
    anchor: str = "page:1",
    asset_sha256: str = "1" * 64,
    page_no: int = 1,
) -> AssetRow:
    return make_object(
        AssetRow,
        producer=PRODUCER,
        lineage=Lineage(sources=(SourceRef(doc_sha256=doc_sha256, page=page_no),), steps=(step("assets"),)),
        doc_sha256=doc_sha256,
        parse_id=PARSE,
        anchor=anchor,
        role=role,
        asset_sha256=asset_sha256,
        parent_page_sha256=asset_sha256 if role is AssetRole.PAGE else None,
        mime_type="image/png",
        width=512,
        height=512,
        byte_size=1024,
        page_no=page_no,
        raw_bbox=None,
        crop_bbox=None,
        page_width_pt=512.0,
        page_height_pt=512.0,
        render_dpi=200.0,
        caption_text="",
        citing_element_refs=(),
        structured_html=None,
        structured_latex=None,
        structured_table_md=None,
        svg_source=None,
        phash64="0123456789abcdef",
        entropy=4.0,
        blur_variance=100.0,
        aspect_ratio=1.0,
        c2pa_mining_policy="unspecified",
        effective_rights="allowed",
    )


def test_build_blocks_emits_page_asset_only_when_standalone_image_has_no_figure() -> None:
    page_asset = _asset(role=AssetRole.PAGE, anchor="page:1", asset_sha256="a" * 64)
    fig_asset = _asset(role=AssetRole.FIGURE, anchor="#/pictures/0", asset_sha256="b" * 64)
    els = [element("Scanned caption text.", page=1)]

    # PDFs (include_page_assets=False) never emit AssetRole.PAGE
    pdf_blocks = build(els, assets=[page_asset])
    assert all(not block.asset_ids for block in pdf_blocks)

    # Standalone image without FIGURE emits AssetRole.PAGE
    img_blocks = build_blocks(els, max_chars=4000, assets=[page_asset], include_page_assets=True)
    assert [aid for block in img_blocks for aid in block.asset_ids] == ["a" * 64]

    # Standalone image WITH FIGURE emits only FIGURE, not duplicate PAGE
    img_with_fig = build_blocks(els, max_chars=4000, assets=[page_asset, fig_asset], include_page_assets=True)
    assert [aid for block in img_with_fig for aid in block.asset_ids] == ["b" * 64]


def test_compose_stage_attaches_page_asset_for_standalone_raster_images_but_not_pdfs(
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    names = seed_workspace(
        root,
        {
            "scan.png": Seed(paginated(["Scanned raster diagram label."]), media_type="png"),
            "textless.png": Seed(paginated([""]), media_type="png"),
            "book.pdf": Seed(
                paginated(["Page one of born-digital PDF."], ["Page two of born-digital PDF."]),
                media_type="pdf",
            ),
        },
    )
    tables = TableStore(root)
    asset_rows: list[AssetRow] = []
    heads: list[HeadRow] = []
    for index, (name, doc) in enumerate(names.items(), start=1):
        sha = f"{index:064x}"
        row = _asset(doc_sha256=doc, role=AssetRole.PAGE, anchor="page:1", asset_sha256=sha)
        prod = digest_of({"asset": name, "doc": doc})
        asset_rows.append(row.model_copy(update={"producer": prod}))
        heads.append(HeadRow(entity="asset", key=doc, producer=prod, run_id="r", updated_at=utcnow()))
    tables.insert_if_absent("assets", asset_rows)
    tables.upsert_heads(heads)

    assert run(root, inline(ComposeStage(ComposeConfig()))).exit_code == 0
    conn = connect(tables)
    by_doc = dict(
        conn.execute(
            "select doc_sha256, list_distinct(flatten(list(asset_ids))) from current_chunks group by 1"
        ).fetchall()
    )
    assert len(by_doc[names["scan.png"]]) == 1
    assert len(by_doc[names["textless.png"]]) == 1
    assert by_doc[names["book.pdf"]] == []

    # Curation + selection keeps textless standalone PNG (asset_count > 0) instead of excluding as empty
    assert curate(root, WorkspaceConfig()).exit_code == 0
    selection = select_documents(
        connect(tables), ExportProfile(rights=WorkspaceConfig().exports["quick"].rights)
    )
    assert names["textless.png"] in {doc.doc_sha256 for doc in selection.chosen}
    assert "empty" not in selection.excluded
