from chaos_to_model.core.curation import FigureKind
from chaos_to_model.core.multimodal import AssetRole, NormBBox
from chaos_to_model.core.visual_dedup import (
    boilerplate_assets,
    embedding_duplicate_pairs,
    phash_hamming,
    visual_document_links,
)
from chaos_to_model.stages.cluster import cluster_documents
from chaos_to_model.stages.compose import build_blocks, build_chunks, build_sections, composition_rows
from tests import factories
from tests.unit.test_compose import PICTURE, element, figure, picture


def test_phash_hamming_and_boilerplate_asset_filter() -> None:
    assert phash_hamming("0000000000000000", "000000000000000f") == 4
    logo = "1" * 64
    unique = "2" * 64
    found = boilerplate_assets(
        {logo: frozenset({"d1", "d2", "d3"}), unique: frozenset({"d1"})},
        min_works=3,
    )
    assert found == frozenset({logo})
    assert boilerplate_assets({logo: frozenset({"d1", "d2", "d3"})}, min_works=0) == frozenset()


def test_visual_document_links_exact_near_and_boilerplate_suppression() -> None:
    logo = "0" * 64
    fig_a = "a" * 64
    fig_b = "b" * 64
    fig_c = "c" * 64
    docs = {
        "d1": [(logo, "0000000000000000"), (fig_a, "1111111111111111")],
        "d2": [(logo, "0000000000000000"), (fig_a, "1111111111111111")],
        "d3": [(logo, "0000000000000000"), (fig_b, "1111111111111113")],
        "d4": [(logo, "0000000000000000"), (fig_c, "ffffffffffffffff")],
    }
    links = visual_document_links(docs, boilerplate_works=3, phash_distance=4, min_shared_ratio=0.5)
    by_pair = {(a, b): reason for a, b, reason, _ in links}
    assert by_pair["d1", "d2"] == "visual_exact"
    assert by_pair["d1", "d3"] == "visual_near"
    assert ("d1", "d4") not in by_pair


def test_embedding_duplicate_pairs_filters_by_cosine_threshold() -> None:
    pairs = embedding_duplicate_pairs(
        {"a": (1.0, 0.0, 0.0), "b": (0.99, 0.1, 0.0), "c": (0.0, 1.0, 0.0)},
        threshold=0.95,
    )
    assert len(pairs) == 1
    assert pairs[0][:2] == ("a", "b")
    assert pairs[0][2] >= 0.99


def test_cluster_documents_unions_visual_editions_even_when_text_differs() -> None:
    sig1 = factories.signature("First edition English text about roses and gardens.")
    sig2 = factories.signature("Translated Korean edition text 한국어 장미 재배 지침서.")
    fig = "7" * 64
    groups, links = cluster_documents(
        {"d1": sig1, "d2": sig2},
        {"d1": "1" * 64, "d2": "2" * 64},
        {},
        threshold=0.8,
        shingles={"d1": 40, "d2": 40},
        visual_assets={"d1": [(fig, "1111111111111111")], "d2": [(fig, "1111111111111111")]},
        boilerplate_works=3,
    )
    assert groups.find("d1") == groups.find("d2")
    assert [link.reason for link in links] == ["visual_exact"]


def test_compose_interleaves_native_asset_segments_instead_of_caption_replacement() -> None:
    elements = [
        element("Before the chart.", page=1),
        picture(PICTURE, page=1),
        element("Figure 1. Apples sold.", label="caption", picture_ref=PICTURE, page=1),
        element("After the chart.", page=1),
    ]
    asset = factories.asset_row(
        parse_id="a" * 64,
        anchor=PICTURE,
        role=AssetRole.FIGURE,
        asset_sha256="9" * 64,
        page_no=1,
        caption_text="Figure 1. Apples sold.",
    )
    stale_caption = figure("Legacy prose caption that must NOT replace pixels.", kind=FigureKind.CHART)
    blocks = build_blocks(elements, max_chars=4000, figures=[stale_caption], assets=[asset])
    assert [block.label for block in blocks] == ["text", "figure", "caption", "text"]
    assert blocks[1].text == ""
    assert blocks[1].asset_ids == ("9" * 64,)
    assert blocks[1].segments[0].kind == "asset"
    assert blocks[1].segments[0].raw_bbox == NormBBox(l=0.1, t=0.2, r=0.8, b=0.7)
    assert all("Legacy prose caption" not in block.text for block in blocks)

    sections = build_sections(blocks)
    chunks = build_chunks(blocks, sections, target=25)
    fig_chunk = next(c for c in chunks if c.first_block <= 1 <= c.last_block)
    assert fig_chunk.first_block <= 2 <= fig_chunk.last_block, "caption must stay bound to its figure"

    rows = composition_rows(
        factories.DOC,
        blocks,
        sections,
        chunks,
        producer=factories.PRODUCER,
        compose_step=factories.step("compose"),
        document=factories.lineage(1),
        frames=(),
    )
    chunk_rows = rows["chunks"]
    assert any(getattr(row, "asset_ids", None) == ("9" * 64,) for row in chunk_rows)
