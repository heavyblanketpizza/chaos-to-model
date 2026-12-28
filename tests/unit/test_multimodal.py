import base64
import hashlib
import io
from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

import pytest
from docling_core.types.doc.base import Size
from docling_core.types.doc.common.reference import ImageRef
from docling_core.types.doc.document import DoclingDocument
from docling_core.types.doc.items.picture.picture import PictureItem
from PIL import Image, ImageDraw
from pydantic import AnyUrl, ValidationError

from chaos_to_model.adapters.credentials import mining_policy, read_bytes_credentials
from chaos_to_model.adapters.docling import extract_embedded_pictures
from chaos_to_model.adapters.figure_images import (
    crop_of,
    cut_asset,
    cut_pdf_region,
    hamming64,
    measure_quality,
    phash64,
)
from chaos_to_model.adapters.metadata import Signal
from chaos_to_model.adapters.pdfium import vector_regions
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.core.digest import Digest
from chaos_to_model.core.lineage import SourceRef
from chaos_to_model.core.model import Frozen
from chaos_to_model.core.multimodal import (
    AssetRole,
    NormBBox,
    Segment,
    VisualEvidence,
    asset_segment,
    citation_targets,
    estimated_image_tokens,
    strictest_policy,
    text_segment,
)
from chaos_to_model.pipeline.stage import ExecutorSpec, Output, StageContext, Unit, decode_output, shipped
from chaos_to_model.store.cas import ObjectStore
from tests import factories, figures

DIGEST = "a" * 64


def test_norm_bbox_projections_padding_and_iou() -> None:
    box = NormBBox.from_frame((50.0, 100.0, 250.0, 300.0), 500.0, 400.0)
    assert (box.l, box.t, box.r, box.b) == (0.1, 0.25, 0.5, 0.75)
    assert box.to_1000() == (100, 250, 500, 750)
    assert box.to_500() == (50, 125, 250, 375)
    assert box.to_pixels(1000, 800) == (100, 200, 500, 600)
    padded = box.padded(0.05, 0.05)
    assert (padded.l, padded.t, padded.r, padded.b) == (0.05, 0.2, 0.55, 0.8)
    assert box.iou(box) == pytest.approx(1.0)
    assert box.iou(NormBBox(l=0.6, t=0.8, r=0.9, b=0.95)) == 0.0
    assert box.iou(NormBBox(l=0.3, t=0.25, r=0.5, b=0.75)) == pytest.approx(0.5)
    with pytest.raises(ValidationError):
        NormBBox(l=-0.1, t=0.0, r=0.5, b=0.5)
    with pytest.raises(ValidationError):
        NormBBox(l=0.6, t=0.0, r=0.5, b=0.5)


def test_segment_rejects_illegal_combinations() -> None:
    prose = text_segment("See Figure 1.", element_ref="#/texts/0")
    fig = asset_segment(DIGEST, AssetRole.FIGURE, caption_text="Figure 1.")
    assert prose.kind == "text"
    assert fig.kind == "asset"
    with pytest.raises(ValidationError):
        Segment(kind="text", text=None)
    with pytest.raises(ValidationError):
        Segment(kind="text", text="bad", asset_sha256=DIGEST, role=AssetRole.FIGURE)
    with pytest.raises(ValidationError):
        Segment(kind="asset", asset_sha256="not-a-digest", role=AssetRole.FIGURE)
    with pytest.raises(ValidationError):
        Segment(kind="asset", asset_sha256=DIGEST, role=AssetRole.FIGURE, text="forbidden")


def test_visual_evidence_source_ref_and_policy_helpers() -> None:
    ev = VisualEvidence(asset_sha256=DIGEST, bbox=NormBBox(l=0.1, t=0.1, r=0.5, b=0.5), point_xy=(0.25, 0.3))
    assert ev.point_xy == (0.25, 0.3)
    with pytest.raises(ValidationError):
        VisualEvidence(asset_sha256=DIGEST, point_xy=(1.2, 0.3))
    ref = SourceRef(doc_sha256=DIGEST, asset_sha256="b" * 64, member_path="OEBPS/images/fig1.png")
    assert ref.member_path == "OEBPS/images/fig1.png"
    assert strictest_policy("allowed", "notAllowed") == "notAllowed"
    assert strictest_policy("unspecified", "constrained") == "constrained"
    assert strictest_policy("allowed", "unspecified") == "allowed"
    assert (
        mining_policy((Signal("ai_training", "allowed", "c2pa"), Signal("data_mining", "notAllowed", "c2pa")))
        == "notAllowed"
    )
    assert estimated_image_tokens(640, 480) == 20 * 15
    assert estimated_image_tokens(0, 480) == 0


def test_multilingual_citation_targets() -> None:
    text = "See Fig. 3 and Table 2a, 또한 그림 1과 표 2-1 및 Tableau 4를 참고하라."
    assert citation_targets(text) == (
        ("figure", "3"),
        ("table", "2a"),
        ("table", "4"),
        ("figure", "1"),
        ("table", "2-1"),
    )


def test_cas_put_bytes_read_delete_and_shipped_round_trip(tmp_path: Path) -> None:
    store = ObjectStore(tmp_path)
    payload = b"hello multimodal bytes"
    digest = hashlib.sha256(payload).hexdigest()
    assert store.put_bytes(payload, expected=digest) == digest
    assert store.put_bytes(payload, expected=digest) == digest
    assert store.read_bytes(digest) == payload
    with pytest.raises(ValueError, match="hash to"):
        store.put_bytes(payload, expected="0" * 64)
    assert store.delete(digest)
    assert not store.delete(digest)

    class _Cfg(Frozen):
        pass

    class _FakeStage:
        name: ClassVar[str] = "fake"
        version: ClassVar[int] = 1
        fingerprint_keys: ClassVar[tuple[str, ...]] = ()
        owns: ClassVar[tuple[str, ...]] = ()
        config: Frozen = _Cfg()
        executor: ExecutorSpec = ExecutorSpec()

        def pending(self, ctx: StageContext) -> Iterator[Unit]:
            del ctx
            return iter(())

        def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
            del unit, key, ctx
            return Output(rows={"assets": [factories.asset_row()]}, objects={digest: payload})

    ctx = StageContext(tmp_path, "run-1", {})
    parcel = shipped(_FakeStage(), Unit(key="u", inputs={}), Digest("0" * 64), ctx)
    decoded = decode_output(
        {
            "output": {
                "rows": {"assets": [factories.asset_row().model_dump(mode="json")]},
                "heads": [],
                "pages": None,
                "label": None,
                "objects": {},
            },
            "objects": dict(parcel.objects),
        }
    )
    assert decoded.objects == {digest: payload}


def test_phash_quality_webp_and_pdf_direct_crop(tmp_path: Path) -> None:
    img = figures.scene(320, 240)
    png_crop = crop_of(img, max_side=320, fmt="png")
    webp_crop = crop_of(img, max_side=320, fmt="webp")
    assert png_crop.mime_type == "image/png"
    assert webp_crop.mime_type == "image/webp"
    h1 = phash64(img)
    h2 = phash64(img.resize((200, 150), Image.Resampling.LANCZOS))
    blank = Image.new("RGB", (200, 200), "white")
    assert len(h1) == 16
    assert hamming64(h1, h2) <= 4
    assert measure_quality(img).is_low_info is False
    assert measure_quality(blank).is_low_info is True
    assert read_bytes_credentials(png_crop.png, "image/png") == ((), ())

    pdf = figures.illustrated_pdf(tmp_path / "chart.pdf")
    cut = cut_pdf_region(pdf, 1, figures.ILLUSTRATION, dpi=150, max_side=512)
    assert cut.width > 50
    assert cut.height > 50
    assert isinstance(vector_regions(pdf, 1), tuple)


def test_extract_embedded_pictures_decodes_base64_and_chart_table() -> None:
    img = Image.new("RGB", (64, 64), "navy")
    draw = ImageDraw.Draw(img)
    draw.line((0, 0, 63, 63), fill="yellow", width=4)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    doc = DoclingDocument(name="slides.pptx")
    pic = PictureItem(
        self_ref="#/pictures/0",
        image=ImageRef(mimetype="image/png", dpi=72, size=Size(width=64, height=64), uri=AnyUrl(data_uri)),
    )
    doc.pictures.append(pic)
    found = extract_embedded_pictures(doc.model_dump_json())
    assert len(found) == 1
    assert found[0].self_ref == "#/pictures/0"
    assert found[0].mime_type == "image/png"
    assert found[0].image_bytes == buf.getvalue()


def test_cut_asset_clamps_padding_against_neighbors_without_clipping_nested_labels(tmp_path: Path) -> None:
    pdf = figures.illustrated_pdf(tmp_path / "clamped.pdf")
    page_size = (figures.WIDTH, figures.HEIGHT)
    box = figures.ILLUSTRATION
    raw_expected = NormBBox.from_frame(box, *page_size)
    full_pad = raw_expected.padded(0.015, 0.015)

    _, raw_open, crop_open = cut_asset(pdf, MediaType.PDF, 1, box, page_size, dpi=72, max_side=512)
    assert raw_open == raw_expected
    assert crop_open == full_pad

    caption_below = (150.0, 456.0, 450.0, 468.0)
    heading_above = (120.0, 130.0, 400.0, 143.0)
    _, _, clamped_tb = cut_asset(
        pdf,
        MediaType.PDF,
        1,
        box,
        page_size,
        dpi=72,
        max_side=512,
        neighbors=(caption_below, heading_above),
    )
    assert clamped_tb.l == full_pad.l
    assert clamped_tb.r == full_pad.r
    assert clamped_tb.t == pytest.approx((143.0 + 1.0) / figures.HEIGHT, abs=1e-5)
    assert clamped_tb.b == pytest.approx((456.0 - 1.0) / figures.HEIGHT, abs=1e-5)

    sibling_left = (20.0, 150.0, 99.6, 450.0)
    touching_below = (150.0, 449.0, 450.0, 462.0)
    _, _, clamped_tight = cut_asset(
        pdf,
        MediaType.PDF,
        1,
        box,
        page_size,
        dpi=72,
        max_side=512,
        neighbors=(sibling_left, touching_below),
    )
    assert clamped_tight.l == raw_expected.l
    assert clamped_tight.b == raw_expected.b
    assert clamped_tight.t == full_pad.t
    assert clamped_tight.r == full_pad.r

    nested_inside = (180.0, 200.0, 260.0, 220.0)
    nested_edge_label = (120.0, 443.0, 160.0, 451.5)
    _, _, unclipped = cut_asset(
        pdf,
        MediaType.PDF,
        1,
        box,
        page_size,
        dpi=72,
        max_side=512,
        neighbors=(nested_inside, nested_edge_label),
    )
    assert unclipped == full_pad
