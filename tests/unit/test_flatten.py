from chaos_to_model.adapters.docling import PageConfidence
from chaos_to_model.core.lineage import BBox
from chaos_to_model.stages.flatten import flatten, page_summaries, page_texts
from chaos_to_model.store.rows import ElementRow, ParseRow
from tests import docs, factories

STEP = factories.step("flatten")


def rows(doc_json: str, route: str = "standard") -> list[ElementRow]:
    parse: ParseRow = factories.parse_row(route=route).model_copy(update={"docling_json": doc_json})
    return flatten(doc_json, parse=parse, producer="f" * 64, step=STEP)


def test_flatten_one_row_per_prov_in_reading_order() -> None:
    elements = rows(docs.two_page_document())
    assert [(row.label, row.page_no) for row in elements] == [
        ("page_header", 1),
        ("section_header", 1),
        ("text", 1),
        ("table", 1),
        ("formula", 1),
        ("text", 1),
        ("text", 2),
    ]
    assert [row.seq for row in elements] == list(range(7))
    split = [row for row in elements if row.self_ref == elements[-1].self_ref]
    assert [row.text for row in split] == ["Split ", "across pages."]


def test_bbox_top_left() -> None:
    title = rows(docs.two_page_document())[1]
    assert title.bbox == BBox(l=72, t=50, r=500, b=70)
    assert title.bbox_precision == "element"
    [source] = title.lineage.sources
    assert (source.page, source.char_span) == (1, (0, 11))
    assert (source.bbox, source.element_ref) == (title.bbox, title.self_ref)


def test_furniture_labelled_not_dropped() -> None:
    header = rows(docs.two_page_document())[0]
    assert (header.content_layer, header.text) == ("furniture", "Running Head")


def test_a_spanning_cell_is_written_once_and_cells_are_not_padded() -> None:
    [table] = [row for row in rows(docs.spanning_table_document()) if row.label == "table"]
    assert (
        table.text == "| 구분 | 1월 |  |\n|---|---|---|\n| 생육과정 | 휴면기 |  |\n|  | 전지 · 전정 | a\\|b |"
    )
    assert table.html is not None
    assert 'colspan="2"' in table.html


def test_table_has_html_and_markdown_text() -> None:
    table = next(row for row in rows(docs.two_page_document()) if row.label == "table")
    assert table.html is not None
    assert "<td>Apple</td>" in table.html
    assert "Apple" in table.text


def test_formula_has_latex_and_heading_has_level() -> None:
    elements = rows(docs.two_page_document())
    assert next(row for row in elements if row.label == "formula").latex == "E = mc^2"
    assert next(row for row in elements if row.label == "section_header").level == 1


def test_native_rows_have_no_location() -> None:
    elements = rows(docs.native_document(), route="native")
    assert [(row.page_no, row.bbox, row.bbox_precision) for row in elements] == [(None, None, "none")] * 2
    assert [row.text for row in elements] == ["Chapter One", "An EPUB paragraph."]


def test_vlm_route_page_precision() -> None:
    [element] = rows(docs.vlm_document(), route="vlm:paddleocr-vl")
    assert (element.page_no, element.bbox, element.bbox_precision) == (2, None, "page")
    assert element.lineage.sources[0].bbox_precision == "page"


def test_vlm_route_preserves_element_boxes_when_layout_reader_provides_them() -> None:
    elements = rows(docs.two_page_document(), route="vlm:paddleocr-vl")
    title = elements[1]
    assert title.bbox == BBox(l=72, t=50, r=500, b=70)
    assert title.bbox_precision == "element"
    assert title.lineage.sources[0].bbox == title.bbox
    assert title.lineage.sources[0].bbox_precision == "element"


def test_lineage_extends_the_parse() -> None:
    element = rows(docs.two_page_document())[2]
    assert [step.op for step in element.lineage.steps] == ["parse", "flatten"]
    assert element.lineage.sources[0].doc_sha256 == factories.DOC


def test_flatten_keeps_the_text_inside_a_picture_and_names_its_picture() -> None:
    elements = rows(docs.picture_document())
    inside = [(row.label, row.text, row.picture_ref) for row in elements if row.picture_ref]
    assert inside == [
        ("caption", "Figure 1. Little Bear under the oak tree.", "#/pictures/0"),
        ("section_header", "Little Bear found a red balloon in the old oak tree.", "#/pictures/0"),
        ("text", "Jan", "#/pictures/0"),
        ("text", "12", "#/pictures/0"),
    ]
    picture, river = elements[0], elements[-1]
    assert (picture.label, picture.picture_ref) == ("picture", None)
    assert ("river" in river.text, river.picture_ref) == (True, None)


def test_a_pictures_caption_follows_it_wherever_docling_put_it() -> None:
    elements = rows(docs.captioned_ebook(), route="native")
    assert [(row.label, row.text, row.picture_ref) for row in elements] == [
        ("title", "The Orchard", None),
        ("text", "Every spring the stand opened.", None),
        ("picture", "Little Bear visits the orchard.", None),
        ("caption", "Little Bear visits the orchard.", "#/pictures/0"),
        ("text", "The bear came back every week.", None),
    ]


def test_page_texts_leave_out_the_text_inside_pictures() -> None:
    assert "balloon" not in page_texts(docs.picture_document())[1]


def test_page_texts_body_only_in_order() -> None:
    texts = page_texts(docs.two_page_document())
    assert texts[1].splitlines()[:2] == ["Chapter One", "First paragraph."]
    assert "Running Head" not in texts[1]
    assert texts[2] == "across pages."


def test_page_summaries() -> None:
    confidence = {
        1: PageConfidence(ocr_score=None, layout_score=0.9),
        2: PageConfidence(ocr_score=0.4, layout_score=None),
    }
    first, second = page_summaries(docs.two_page_document(), confidence)
    assert (first.page_no, first.has_table, first.has_formula, first.layout_score) == (1, True, True, 0.9)
    assert first.dominant_script == "Latin"
    assert (second.page_no, second.has_table, second.ocr_score, second.char_count) == (2, False, 0.4, 12)


def test_page_summaries_cover_pages_without_elements() -> None:
    summaries = page_summaries(docs.vlm_document(text="", page=3), {})
    assert [(summary.page_no, summary.char_count, summary.dominant_script) for summary in summaries] == [
        (3, 0, None)
    ]
