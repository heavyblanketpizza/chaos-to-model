import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from chaos_to_model.adapters.page_image import PageImage
from chaos_to_model.core.curation import FigureKind
from chaos_to_model.core.lineage import BBox, Lineage, SourceRef
from chaos_to_model.core.multimodal import AssetRole, NormBBox, asset_segment, text_segment
from chaos_to_model.inspection.deck import build_deck_snapshot
from chaos_to_model.inspection.markup import Nav, Shown, document_html, page_html
from chaos_to_model.inspection.views import DocumentView, PageView, Placement, placements
from chaos_to_model.inspection.write import AssetAudit, write_document, write_page
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import AssetRow, ChunkRow, PageFrame, make_object
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from chaos_to_model.workspace import ShowResult, Workspace
from tests.factories import (
    DOC,
    block_row,
    chunk_row,
    composition_row,
    element_row,
    figure_row,
    remake_event,
    resolution_row,
    review_row,
    section_row,
    step,
)

SHOWN = Shown(href="pages/0001@150dpi.png", page_width=595.0, page_height=842.0, how="rendered at 150 dpi")
FRAME = PageFrame(page=1, width=595.0, height=842.0, rotation=0, render_dpi=None)


def page(**changes: object) -> PageView:
    element = element_row()
    view = PageView(
        doc_sha256=DOC,
        media_type="pdf",
        title="A Book",
        page_no=1,
        page_count=3,
        reader="base",
        selected_by="base",
        needs_review=False,
        parse_id=element.parse_id,
        parse_route="standard",
        profile_route="standard",
        route_reason="text layer",
        flags=(),
        screen=None,
        ocr=False,
        base_summary=None,
        summary=None,
        reasons=(),
        resolution=None,
        review=None,
        frame=FRAME,
        elements=(element,),
        figures=(),
        placed={element.id: Placement(block_no=0, section_no=0, chunk_no=0)},
    )
    return replace(view, **changes)


def chunk(chunk_no: int, first: int, last: int) -> ChunkRow:
    return chunk_row().model_copy(update={"chunk_no": chunk_no, "first_block": first, "last_block": last})


def test_a_reviewed_page_names_who_picked_its_reading_and_why() -> None:
    review = remake_event(review_row(), reviewer="cli:someone", note="the <table> reads right here")
    html = page_html(page(resolution=resolution_row(), review=review, selected_by="review"), SHOWN)
    assert "cli:someone picked glm-ocr: the &lt;table&gt; reads right here" in html
    assert "Waiting for review" not in html


def test_a_page_no_readers_agreed_on_says_it_waits_for_review() -> None:
    pending = resolution_row().model_copy(update={"method": "review", "needs_review": True})
    html = page_html(page(resolution=pending, needs_review=True), SHOWN)
    assert "Waiting for review" in html
    assert "no two agreed, so paddleocr-vl is provisional" in html
    assert "settled on paddleocr-vl by agree" in page_html(page(resolution=resolution_row()), SHOWN)


def test_a_page_whose_render_differs_from_its_frame_warns_that_boxes_may_miss() -> None:
    turned = Shown(href="p.png", page_width=842.0, page_height=595.0, how="rendered at 72 dpi")
    html = page_html(page(), turned)
    assert "may not land on the ink" in html
    assert "may not land on the ink" not in page_html(page(), SHOWN)


def test_a_turned_page_says_its_turn() -> None:
    frame = PageFrame(page=1, width=842.0, height=595.0, rotation=90, render_dpi=None)
    shown = Shown(href="p.png", page_width=842.0, page_height=595.0, how="rendered at 72 dpi")
    html = page_html(page(frame=frame), shown)
    assert "turned by its /Rotate of 90°" in html
    assert 'viewBox="0 0 842 595"' in html


def test_a_page_that_could_not_be_rendered_says_why_and_still_lists_its_text() -> None:
    html = page_html(page(), None, problem="pdfium cannot read <it>")
    assert "could not be rendered: pdfium cannot read &lt;it&gt;" in html
    assert "Hello" in html


def test_a_page_without_elements_says_so() -> None:
    html = page_html(page(elements=(), placed={}), SHOWN)
    assert "no elements in its reading" in html
    assert "box labels" not in html


def test_each_element_says_where_it_went_or_that_it_went_nowhere() -> None:
    body = element_row(seq=0)
    furniture = element_row(seq=1).model_copy(
        update={"id": "x" * 64, "content_layer": "furniture", "text": " "}
    )
    loose = element_row(seq=2).model_copy(update={"id": "y" * 64})
    placed = {body.id: Placement(3, 1, 2), loose.id: Placement(4, 1, None)}
    html = page_html(page(elements=(body, furniture, loose), placed=placed), SHOWN)
    assert "block 3 · §1 · chunk 2" in html
    assert "block 4 · §1 · in no chunk" in html
    assert "not in the composed text" in html
    assert '<span class="layer">furniture</span>' in html
    assert "(no text)" in html
    assert 'class="box k-text furniture"' in html


def test_a_label_at_the_top_of_the_page_sits_inside_its_box() -> None:
    top = element_row().model_copy(update={"bbox": BBox(l=10, t=2, r=200, b=20)})
    html = page_html(page(elements=(top,), placed={}), SHOWN)
    assert '<g class="tag"><rect x="10.0" y="2.0"' in html


def test_a_described_figure_is_listed_with_its_model() -> None:
    html = page_html(page(figures=(figure_row(),)), SHOWN)
    assert "Figures described" in html
    assert FigureKind.CHART.value in html


def test_a_page_with_neighbours_links_them_and_its_document() -> None:
    html = page_html(page(), SHOWN, nav=Nav(previous=None, next="page-0002.html", index="index.html"))
    assert 'href="page-0002.html"' in html
    assert 'href="index.html"' in html
    assert '<span class="muted">&larr; previous</span>' in html


def document(**changes: object) -> DocumentView:
    first, second = block_row(0), block_row(1, "Second paragraph.")
    view = DocumentView(
        doc_sha256=DOC,
        media_type="pdf",
        composition=composition_row(),
        sections=(section_row(),),
        blocks=(first, second),
        chunks=(chunk(0, 0, 1),),
        elements={element.id: element for element in (element_row(),)},
        pages=(page(),),
    )
    return replace(view, **changes)


def test_a_block_outside_every_chunk_is_shown_as_loose() -> None:
    html = document_html(document(chunks=(chunk(0, 0, 0),)), {1: SHOWN}, {1: "page-0001.html"})
    assert html.count("in no chunk") == 1
    assert 'class="block k-text loose"' in html


def test_a_chunk_whose_last_block_is_missing_is_closed_all_the_same() -> None:
    html = document_html(document(chunks=(chunk(0, 0, 5),)), {1: SHOWN}, {1: "page-0001.html"})
    assert html.count("<article") == html.count("</article>") == 1
    assert "chunk 0 ends" in html


def test_a_figure_block_is_boxed_where_its_lineage_found_it() -> None:
    box = BBox(l=100, t=150, r=500, b=450)
    source = SourceRef(doc_sha256=DOC, page=1, bbox=box, bbox_precision="element")
    figure = block_row(1, "A chart of yields.").model_copy(
        update={"element_ids": (), "label": "figure", "lineage": Lineage(sources=(source,), steps=(step(),))}
    )
    view = document(blocks=(block_row(0), figure))
    html = document_html(view, {1: SHOWN}, {1: "page-0001.html"})
    assert f'data-el="{figure.id}"' in html
    assert 'class="box k-picture"' in html


def test_a_chunk_on_a_page_without_an_image_says_so() -> None:
    html = document_html(document(), {}, {1: "page-0001.html"})
    assert "no image" in html


def test_an_untitled_document_and_opening_section_are_named_for_what_they_are() -> None:
    untitled = section_row().model_copy(update={"title": None})
    composition = composition_row().model_copy(update={"title": None})
    html = document_html(document(sections=(untitled,), composition=composition), {1: SHOWN}, {})
    assert "(untitled opening)" in html
    assert f"<h1>{DOC[:12]}</h1>" in html


def test_placements_follow_each_element_to_its_block_and_chunk() -> None:
    first, second = block_row(0), block_row(1).model_copy(update={"element_ids": ("z" * 64,)})
    placed = placements([first, second], [chunk(7, 1, 1)])
    assert placed == {"e" * 64: Placement(0, 0, None), "z" * 64: Placement(1, 0, 7)}


def image(dpi: float = 150.0) -> PageImage:
    return PageImage(width=2, height=1, rgb=bytes(6), page_width=595.0, page_height=842.0, dpi=dpi)


def test_a_page_that_cannot_be_rendered_is_written_with_the_reason(tmp_path: Path) -> None:
    def broken(number: int) -> PageImage:
        raise ValueError(f"page {number} would not render")

    written = write_page(tmp_path, page(), broken, dpi=150.0)
    assert written.image is None
    assert written.problem == "page 1 would not render"
    assert "page 1 would not render" in written.html.read_text(encoding="utf-8")


def test_a_page_image_is_reused_only_while_its_note_is_sound(tmp_path: Path) -> None:
    calls: list[int] = []

    def render(number: int) -> PageImage:
        calls.append(number)
        return image()

    first = write_page(tmp_path, page(), render, dpi=150.0)
    assert first.image == tmp_path / "pages" / "0001@150dpi.png"
    write_page(tmp_path, page(), render, dpi=150.0)
    assert calls == [1]
    (tmp_path / "pages" / "0001@150dpi.json").write_text("{not json", encoding="utf-8")
    write_page(tmp_path, page(), render, dpi=150.0)
    assert calls == [1, 1]
    note = json.loads((tmp_path / "pages" / "0001@150dpi.json").read_text(encoding="utf-8"))
    assert note["how"] == "rendered by pdfium at 150 dpi"
    assert not list(tmp_path.rglob("*.partial"))


@pytest.mark.parametrize(
    ("media", "rendered", "how"),
    [
        ("pdf", 90.0, "rendered by pdfium at 90 dpi, lowered from 150 to fit 2 pixels"),
        ("png", 300.0, "the image's own pixels, at 300 dpi"),
    ],
)
def test_a_page_says_how_its_image_was_made(tmp_path: Path, media: str, rendered: float, how: str) -> None:
    write_page(tmp_path, page(media_type=media), lambda _: image(dpi=rendered), dpi=150.0)
    note = json.loads((tmp_path / "pages" / "0001@150dpi.json").read_text(encoding="utf-8"))
    assert note["how"] == how


def test_a_document_reports_progress_and_the_pages_it_could_not_render(tmp_path: Path) -> None:
    pages = (page(), page(page_no=2), page(page_no=3))
    seen: list[tuple[int, int]] = []

    def render(number: int) -> PageImage:
        if number == 2:
            raise ValueError("torn page")
        return image()

    written = write_document(
        tmp_path,
        document(pages=pages),
        render,
        dpi=100.0,
        on_progress=lambda done, total: seen.append((done, total)),
    )
    assert seen == [(0, 3), (1, 3), (2, 3), (3, 3)]
    assert written.problems == {2: "torn page"}
    assert [path.name for path in written.pages] == ["page-0001.html", "page-0002.html", "page-0003.html"]
    second = (tmp_path / "page-0002.html").read_text(encoding="utf-8")
    assert 'href="page-0001.html"' in second
    assert 'href="page-0003.html"' in second


def _asset(
    raw: bytes,
    *,
    role: AssetRole = AssetRole.FIGURE,
    anchor: str = "#/pictures/0",
    sha_override: str | None = None,
    caption: str = "Figure 1. Marine crab dorsal anatomy.",
) -> AssetRow:
    sha = sha_override or hashlib.sha256(raw).hexdigest()
    return make_object(
        AssetRow,
        producer="0" * 64,
        lineage=Lineage(sources=(SourceRef(doc_sha256=DOC, page=1),), steps=(step("assets"),)),
        doc_sha256=DOC,
        parse_id="p" * 64,
        anchor=anchor,
        role=role,
        asset_sha256=sha,
        parent_page_sha256=None,
        mime_type="image/png",
        width=120,
        height=90,
        byte_size=len(raw),
        page_no=1,
        raw_bbox=NormBBox(l=0.1, t=0.2, r=0.5, b=0.6),
        crop_bbox=NormBBox(l=0.09, t=0.19, r=0.51, b=0.61),
        page_width_pt=595.0,
        page_height_pt=842.0,
        render_dpi=200,
        caption_text=caption,
        citing_element_refs=(),
        structured_html=None,
        structured_latex=None,
        structured_table_md=None,
        svg_source=None,
        phash64="0123456789abcdef",
        entropy=5.4,
        blur_variance=120.0,
        aspect_ratio=1.33,
        c2pa_mining_policy="unspecified",
        effective_rights="allowed",
    )


def test_multimodal_inspect_stages_assets_verifies_hashes_and_reconstructs_interleaved_book(
    tmp_path: Path,
) -> None:
    good_raw = b"\x89PNG\r\n\x1a\ngood-figure-bytes"
    bad_raw = b"\x89PNG\r\n\x1a\ncorrupted-bytes"
    good = _asset(good_raw, role=AssetRole.FIGURE, anchor="#/pictures/0")
    corrupt = _asset(
        good_raw,
        role=AssetRole.CHART,
        anchor="#/pictures/1",
        sha_override="b" * 64,
        caption="Corrupt chart",
    )
    missing = _asset(
        good_raw,
        role=AssetRole.TABLE,
        anchor="#/tables/0",
        sha_override="c" * 64,
        caption="Missing table",
    )
    store: dict[str, bytes] = {good.asset_sha256: good_raw, corrupt.asset_sha256: bad_raw}

    interleaved_block = block_row(0, "Dorsal carapace overview.").model_copy(
        update={
            "asset_ids": (good.asset_sha256,),
            "segments": (
                text_segment("Dorsal carapace overview."),
                asset_segment(good.asset_sha256, AssetRole.FIGURE),
            ),
        }
    )
    page_one = page(assets=(good, corrupt, missing))
    doc_view = replace(
        document(pages=(page_one,)),
        blocks=(interleaved_block,),
        assets=(good, corrupt, missing),
    )

    written = write_document(tmp_path, doc_view, lambda _: image(), dpi=100.0, asset_bytes=store.get)
    staged_png = tmp_path / "assets" / f"{good.asset_sha256}.png"
    assert staged_png.is_file()
    assert staged_png.read_bytes() == good_raw

    page_markup = (tmp_path / "page-0001.html").read_text(encoding="utf-8")
    assert "Extracted visual assets (3)" in page_markup
    assert f'data-el="asset:{good.asset_sha256}"' in page_markup
    assert "sha256 verified" in page_markup
    assert "SHA256 MISMATCH" in page_markup
    assert "missing in CAS" in page_markup
    assert "0123456789abcdef" in page_markup

    index_markup = written.html.read_text(encoding="utf-8")
    assert "Parsed visual assets audit (3 items)" in index_markup
    assert f'src="assets/{good.asset_sha256}.png"' in index_markup
    assert "Dorsal carapace overview." in index_markup
    assert "Figure 1. Marine crab dorsal anatomy." in index_markup

    expected_audit = AssetAudit(
        total=3,
        by_role={"chart": 1, "figure": 1, "table": 1},
        verified=1,
        missing_in_cas=1,
        hash_mismatches=1,
    )
    assert written.assets == expected_audit

    # Duplicate asset_sha256 is deduplicated, and page-level write_page populates AssetAudit
    dup_page = page(assets=(good, good, corrupt, missing))
    written_page = write_page(
        tmp_path / "single", dup_page, lambda _: image(), dpi=150.0, asset_bytes=store.get
    )
    assert written_page.assets == expected_audit

    # Without asset_bytes, AssetAudit still counts total and by_role with 0 verification counters
    no_cas = write_document(tmp_path / "nocas", doc_view, lambda _: image(), dpi=100.0, asset_bytes=None)
    assert no_cas.assets == AssetAudit(
        total=3,
        by_role={"chart": 1, "figure": 1, "table": 1},
        verified=0,
        missing_in_cas=0,
        hash_mismatches=0,
    )


def test_deck_key_summary_never_labels_blank_or_rejected_qa_pair_as_verified_row(tmp_path: Path) -> None:
    ws_root = tmp_path / "deck_ws"
    Workspace.init(ws_root)
    con = connect(TableStore(ws_root))
    objects = ObjectStore(ws_root)

    def _snap(answer: str, *, accepted: bool, short_answer: str | None = None) -> str:
        shown = ShowResult(
            table="qa_pairs",
            row={
                "id": "a" * 64,
                "doc_sha256": "b" * 64,
                "context_id": "c" * 64,
                "recipe": "solve",
                "question": "What happened?",
                "answer": answer,
                "short_answer": short_answer,
                "accepted": accepted,
                "checks": [],
            },
            steps=(),
            paths=("notes.txt",),
            rights=None,
        )
        return build_deck_snapshot(con, objects, shown).key_summary

    assert _snap("", accepted=True) == "no answer"
    assert _snap("", accepted=False) == "rejected (no answer)"
    assert _snap("Answer text.", accepted=False).startswith("rejected · ")
    assert _snap("Answer text.", accepted=False, short_answer="42") == "rejected · 42"
    assert _snap("Answer text. More detail.", accepted=True) == "Answer text"
    assert "verified row" not in _snap("", accepted=True)
    assert "verified row" not in _snap("", accepted=False)
