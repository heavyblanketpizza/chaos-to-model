import io
from pathlib import Path

from docling_core.types.doc.base import BoundingBox, CoordOrigin, Size
from docling_core.types.doc.common.reference import ProvenanceItem
from docling_core.types.doc.document import DoclingDocument
from docling_core.types.doc.items.table.table_data import TableCell, TableData
from docling_core.types.doc.labels import DocItemLabel
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from chaos_to_model.config import AssetsConfig
from chaos_to_model.core.multimodal import AssetRole
from chaos_to_model.stages.assets import ExtractAssetsStage
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import AssetOwnerRow, AssetRow
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from tests import figures
from tests.curation import Seed, seed_workspace
from tests.figures import ILLUSTRATION
from tests.pipeline.helpers import inline, run


def test_extract_assets_stage_persists_pdf_figure_and_page_blobs_into_cas(tmp_path: Path) -> None:
    pdf = figures.illustrated_pdf(tmp_path / "book.pdf").read_bytes()
    root = tmp_path / "ws"
    document = figures.parsed_pages(
        [
            ("picture", ILLUSTRATION, "Figure 1. Apples sold by month."),
            ("text", (100.0, 480.0, 500.0, 520.0), "As shown in Fig. 1, sales doubled in April."),
        ]
    )
    seed_workspace(root, {"book.pdf": Seed(document, "pdf", original=pdf, route="standard")})

    report = run(root, inline(ExtractAssetsStage(AssetsConfig(detect_vectors=False))))
    assert report.exit_code == 0

    tables = TableStore(root)
    con = connect(tables)
    assets = [
        AssetRow.model_validate(row)
        for row in con.execute("select * from current_assets order by role, anchor")
        .to_arrow_table()
        .to_pylist()
    ]
    owners = [
        AssetOwnerRow.model_validate(row)
        for row in con.execute("select * from current_asset_owners").to_arrow_table().to_pylist()
    ]
    roles = {asset.role for asset in assets}
    assert {AssetRole.FIGURE, AssetRole.PAGE} <= roles
    fig = next(asset for asset in assets if asset.role is AssetRole.FIGURE)
    page = next(asset for asset in assets if asset.role is AssetRole.PAGE)
    assert fig.parent_page_sha256 == page.asset_sha256
    assert fig.raw_bbox is not None
    assert fig.crop_bbox is not None
    assert fig.crop_bbox.area > fig.raw_bbox.area
    assert fig.citing_element_refs == ("#/texts/1",)
    assert len(fig.phash64) == 16

    cas = ObjectStore(root)
    for asset in assets:
        blob = cas.read_bytes(asset.asset_sha256)
        assert blob.startswith(b"\x89PNG")
        assert len(blob) == asset.byte_size
    assert {owner.asset_sha256 for owner in owners} == {asset.asset_sha256 for asset in assets}


def test_extract_assets_stage_handles_epub_images(tmp_path: Path) -> None:
    buf = io.BytesIO()
    figures.scene(240, 180).save(buf, format="PNG")
    xhtml = (
        '<figure><img src="../images/bear.png" alt="Bear"/>'
        "<figcaption>Figure 1. Bear under oak.</figcaption></figure>"
    )
    book = figures.epub(
        tmp_path / "story.epub",
        [xhtml],
        {"images/bear.png": buf.getvalue()},
    ).read_bytes()
    root = tmp_path / "ws"
    document = figures.parsed_native(("picture", "Figure 1. Bear under oak."))
    seed_workspace(root, {"story.epub": Seed(document, "epub", original=book, route="native")})

    report = run(root, inline(ExtractAssetsStage(AssetsConfig())))
    assert report.exit_code == 0

    con = connect(TableStore(root))
    assets = [
        AssetRow.model_validate(row)
        for row in con.execute("select * from current_assets").to_arrow_table().to_pylist()
    ]
    assert len(assets) == 1
    assert assets[0].role is AssetRole.FIGURE
    assert assets[0].caption_text == "Figure 1. Bear under oak."
    assert any(src.member_path == "OEBPS/images/bear.png" for src in assets[0].lineage.sources)
    assert ObjectStore(root).read_bytes(assets[0].asset_sha256).startswith(b"\x89PNG")


def _clamped_caption_fixture() -> tuple[bytes, str, float, float, float]:
    page_w, page_h = A4
    fig_box = (100.0, 150.0, 500.0, 350.0)
    fig_caption_box = (140.0, 357.0, 460.0, 369.0)
    nested_label_box = (180.0, 180.0, 260.0, 195.0)
    table_caption_box = (100.0, 480.0, 420.0, 493.0)
    table_box = (100.0, 500.0, 500.0, 660.0)

    pdf_buf = io.BytesIO()
    page = canvas.Canvas(pdf_buf, pagesize=A4)
    for box in (fig_box, table_box):
        x0, y0, x1, y1 = box
        step_x = (x1 - x0) / 8
        step_y = (y1 - y0) / 4
        for row in range(4):
            for col in range(8):
                page.setFillColorRGB((col + 1) / 9, (row + 1) / 5, ((col + row) % 4 + 1) / 5)
                page.rect(
                    x0 + col * step_x, page_h - (y0 + (row + 1) * step_y), step_x, step_y, stroke=0, fill=1
                )
    page.setFillColorRGB(0.0, 0.0, 0.0)
    for box in (fig_caption_box, table_caption_box):
        page.rect(box[0], page_h - box[3], box[2] - box[0], box[3] - box[1], stroke=0, fill=1)
    page.showPage()
    page.save()

    def prov(box: tuple[float, float, float, float], text: str) -> ProvenanceItem:
        bounds = BoundingBox(
            l=box[0], t=page_h - box[1], r=box[2], b=page_h - box[3], coord_origin=CoordOrigin.BOTTOMLEFT
        )
        return ProvenanceItem(page_no=1, bbox=bounds, charspan=(0, len(text)))

    document = DoclingDocument(name="clamped")
    document.add_page(page_no=1, size=Size(width=page_w, height=page_h))
    picture = document.add_picture(prov=prov(fig_box, ""))
    document.add_text(
        label=DocItemLabel.TEXT, text="Inside", parent=picture, prov=prov(nested_label_box, "Inside")
    )
    caption = document.add_text(
        label=DocItemLabel.CAPTION,
        text="Figure 1. Clamped below.",
        parent=picture,
        prov=prov(fig_caption_box, "Figure 1. Clamped below."),
    )
    picture.captions.append(caption.get_ref())
    document.add_text(
        label=DocItemLabel.CAPTION,
        text="Table 1. Clamped above.",
        prov=prov(table_caption_box, "Table 1. Clamped above."),
    )
    cells = [
        TableCell(
            text="A",
            start_row_offset_idx=0,
            end_row_offset_idx=1,
            start_col_offset_idx=0,
            end_col_offset_idx=1,
        )
    ]
    document.add_table(data=TableData(num_rows=1, num_cols=1, table_cells=cells), prov=prov(table_box, ""))
    return pdf_buf.getvalue(), document.model_dump_json(), page_h, fig_caption_box[1], table_caption_box[3]


def test_extract_assets_stage_clamps_padding_around_adjacent_captions(tmp_path: Path) -> None:
    pdf_bytes, parsed_json, page_h, fig_caption_top, table_caption_bottom = _clamped_caption_fixture()
    root = tmp_path / "ws"
    seed_workspace(root, {"book.pdf": Seed(parsed_json, "pdf", original=pdf_bytes, route="standard")})
    report = run(root, inline(ExtractAssetsStage(AssetsConfig(detect_vectors=False, include_pages=False))))
    assert report.exit_code == 0

    con = connect(TableStore(root))
    assets = {
        row.role: row
        for row in (
            AssetRow.model_validate(item)
            for item in con.execute("select * from current_assets").to_arrow_table().to_pylist()
        )
    }
    fig = assets[AssetRole.FIGURE]
    table = assets[AssetRole.TABLE]
    assert fig.raw_bbox is not None
    assert fig.crop_bbox is not None
    assert table.raw_bbox is not None
    assert table.crop_bbox is not None

    # Open sides expand outward; sides facing adjacent captions stop strictly clear of them.
    assert fig.crop_bbox.t < fig.raw_bbox.t
    assert fig.crop_bbox.l < fig.raw_bbox.l
    assert fig.crop_bbox.r > fig.raw_bbox.r
    assert fig.raw_bbox.b < fig.crop_bbox.b
    assert fig.crop_bbox.b * page_h <= fig_caption_top - 0.5

    assert table.crop_bbox.b > table.raw_bbox.b
    assert table.crop_bbox.l < table.raw_bbox.l
    assert table.crop_bbox.r > table.raw_bbox.r
    assert table.crop_bbox.t < table.raw_bbox.t
    assert table.crop_bbox.t * page_h >= table_caption_bottom + 0.5

    # Verify on the actual rendered PNG pixels that neither black caption bar bled into the edges.
    cas = ObjectStore(root)
    with Image.open(io.BytesIO(cas.read_bytes(fig.asset_sha256))) as fig_img:
        bottom_band = fig_img.convert("L").crop((0, fig_img.height - 3, fig_img.width, fig_img.height))
        assert min(bottom_band.tobytes()) >= 250
    with Image.open(io.BytesIO(cas.read_bytes(table.asset_sha256))) as table_img:
        top_band = table_img.convert("L").crop((0, 0, table_img.width, 3))
        assert min(top_band.tobytes()) >= 250


def test_extract_assets_stage_fingerprints_c2pa_python() -> None:
    assert "c2pa-python" in ExtractAssetsStage.fingerprint_keys
