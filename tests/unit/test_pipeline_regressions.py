# pyright: reportUnknownMemberType=false, reportPrivateImportUsage=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportUnknownLambdaType=false

import base64
import hashlib
import io
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import lance
import pyarrow as pa
import pypdfium2 as pdfium
import pytest
from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ImageRef,
    ProvenanceItem,
    Size,
)
from PIL import Image, ImageDraw
from pydantic import AnyUrl

from chaos_to_model.adapters.figure_images import crop_bytes, cut_asset
from chaos_to_model.adapters.pdfium import render_page, vector_regions
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.config import AssetsConfig, ComposeConfig, RunnerConfig
from chaos_to_model.core.curation import FigureKind
from chaos_to_model.core.errors import WorkspaceError
from chaos_to_model.core.lineage import BBox, Lineage, SourceRef
from chaos_to_model.core.model import Frozen
from chaos_to_model.core.multimodal import AssetRole, NormBBox
from chaos_to_model.core.visual_dedup import visual_document_links
from chaos_to_model.minhash import EMPTY
from chaos_to_model.pipeline.runner import Runner
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from chaos_to_model.stages.assets import ExtractAssetsStage
from chaos_to_model.stages.cluster import cluster_documents
from chaos_to_model.stages.compose import ComposeStage, build_blocks, build_chunks, build_sections
from chaos_to_model.stages.flatten import FlattenStage
from chaos_to_model.store.arrow import arrow_schema
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import (
    AssetRow,
    BlockRow,
    Candidate,
    DocumentRow,
    ElementRow,
    FigureRow,
    FileRow,
    HeadRow,
    PageFeatures,
    PageRow,
    ParseRow,
    ResolutionRow,
    Triage,
    make_object,
    utcnow,
)
from chaos_to_model.store.tables import TableStore
from chaos_to_model.workspace import Workspace
from tests import corpus, factories, figures
from tests.pipeline.helpers import inline


def _rich_image(width: int = 256, height: int = 256) -> Image.Image:
    im = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    for y in range(0, height, 8):
        for x in range(0, width, 8):
            draw.rectangle([x, y, x + 7, y + 7], fill=((x * 7) % 256, (y * 11) % 256, ((x + y) * 5) % 256))
    return im


def _strip_source_ref_tail(schema: pa.Schema) -> pa.Schema:
    fields: list[pa.Field[Any]] = []
    for field in schema:
        if field.name == "lineage" and pa.types.is_struct(field.type):
            lineage_children: list[pa.Field[Any]] = []
            for sub in field.type:
                if sub.name == "sources" and pa.types.is_list(sub.type):
                    item_struct = sub.type.value_type
                    assert pa.types.is_struct(item_struct)
                    trimmed = [
                        child for child in item_struct if child.name not in {"asset_sha256", "member_path"}
                    ]
                    lineage_children.append(
                        pa.field(
                            "sources",
                            pa.list_(pa.field("item", pa.struct(trimmed), nullable=False)),
                            nullable=sub.nullable,
                        )
                    )
                else:
                    lineage_children.append(sub)
            fields.append(pa.field("lineage", pa.struct(lineage_children), nullable=field.nullable))
        else:
            fields.append(field)
    return pa.schema(fields)


def _strip_source_keys(record: dict[str, Any]) -> dict[str, Any]:
    out = dict(record)
    lineage = dict(out["lineage"])
    lineage["sources"] = [
        {k: v for k, v in src.items() if k not in {"asset_sha256", "member_path"}}
        for src in lineage["sources"]
    ]
    out["lineage"] = lineage
    return out


# --- A1: Nested SourceRef schema drift migration ---


def test_a1_nested_source_ref_migration_preserves_rows_and_indexes(tmp_path: Path) -> None:
    ws = Workspace.init(tmp_path / "ws", sandbox=False)
    tables = TableStore(ws.root)

    # Rewrite files (nested-only drift) and blocks (nested + top-level trailing nullable columns)
    old_file_schema = _strip_source_ref_tail(arrow_schema(FileRow))
    old_file_row = _strip_source_keys(factories.SAMPLES["files"]().model_dump())
    lance.write_dataset(
        pa.Table.from_pylist([old_file_row], schema=old_file_schema),
        str(tables.path("files")),
        mode="overwrite",
    )

    old_block_schema = _strip_source_ref_tail(arrow_schema(BlockRow))
    old_block_schema = pa.schema([f for f in old_block_schema if f.name not in {"segments", "asset_ids"}])
    old_block_row = _strip_source_keys(factories.SAMPLES["blocks"]().model_dump())
    old_block_row.pop("segments", None)
    old_block_row.pop("asset_ids", None)
    lance.write_dataset(
        pa.Table.from_pylist([old_block_row], schema=old_block_schema),
        str(tables.path("blocks")),
        mode="overwrite",
    )

    reopened = Workspace.open(ws.root, sandbox=False)
    assert reopened.root == ws.root
    tables.verify_schemas()

    # Existing rows preserved with new nullable fields padded as None
    [migrated_file] = tables.rows("files", FileRow)
    assert migrated_file.lineage.sources[0].asset_sha256 is None
    assert migrated_file.lineage.sources[0].member_path is None
    [migrated_block] = tables.rows("blocks", BlockRow)
    assert migrated_block.segments is None
    assert migrated_block.asset_ids is None
    assert migrated_block.lineage.sources[0].asset_sha256 is None

    # Scalar BTREE index restored after overwrite
    block_indexes = [list(idx.field_names) for idx in tables.dataset("blocks").describe_indices()]
    assert block_indexes == [["doc_sha256"]]

    # New inserts with populated SourceRef fields succeed
    new_row = make_object(
        FileRow,
        producer="p2",
        lineage=Lineage(
            sources=(SourceRef(doc_sha256="b" * 64, asset_sha256="c" * 64, member_path="a.png"),), steps=()
        ),
        path=str(tmp_path / "new.txt"),
        size=12,
        mtime_ns="2000",
        doc_sha256="b" * 64,
        edition_sha256=None,
    )
    assert tables.insert_if_absent("files", [new_row]) == 1


def test_a1_incompatible_and_missing_required_nested_schema_still_rejected(tmp_path: Path) -> None:
    tables = TableStore(tmp_path / "ws")
    tables.create_all()

    # Incompatible nested type change (doc_sha256 changed from string to int64)
    expected = arrow_schema(FileRow)
    bad_fields = [pa.field("size", pa.string(), nullable=False) if f.name == "size" else f for f in expected]
    lance.write_dataset(
        pa.Table.from_pylist([], schema=pa.schema(bad_fields)),
        str(tables.path("files")),
        mode="overwrite",
    )
    tables.create_all()
    with pytest.raises(WorkspaceError, match="files"):
        tables.verify_schemas()

    # Missing non-nullable nested field (drop bbox_precision which is non-nullable in SourceRef)
    tables_req = TableStore(tmp_path / "ws_req")
    tables_req.create_all()
    page_schema = arrow_schema(PageRow)
    trimmed_fields: list[pa.Field[Any]] = []
    for f in page_schema:
        if f.name == "features" and pa.types.is_struct(f.type):
            # Drop trailing non-nullable field tiny_font_chars
            inner = [sub for sub in f.type if sub.name != "tiny_font_chars"]
            trimmed_fields.append(pa.field("features", pa.struct(inner), nullable=f.nullable))
        else:
            trimmed_fields.append(f)
    lance.write_dataset(
        pa.Table.from_pylist([], schema=pa.schema(trimmed_fields)),
        str(tables_req.path("pages")),
        mode="overwrite",
    )
    with pytest.raises(WorkspaceError, match=r"pages.*tiny_font_chars"):
        tables_req.create_all()


# --- A2: ExtractAssetsStage.pending() cache invalidation ---


def test_a2_assets_cache_invalidates_after_escalation_and_review(tmp_path: Path) -> None:
    pdf_src = figures.illustrated_pdf(tmp_path / "src.pdf")
    ws = tmp_path / "ws"
    tables = TableStore(ws)
    tables.create_all()
    doc_sha = ObjectStore(ws).put(pdf_src)

    def make_docling_json(*, with_picture: bool) -> str:
        doc = DoclingDocument(name="src.pdf")
        doc.add_page(page_no=1, size=Size(width=612.0, height=792.0))
        doc.add_text(
            label=DocItemLabel.TEXT,
            text="Intro paragraph.",
            prov=ProvenanceItem(
                page_no=1,
                bbox=BoundingBox(l=40, t=760, r=500, b=720, coord_origin=CoordOrigin.BOTTOMLEFT),
                charspan=(0, 16),
            ),
        )
        if with_picture:
            left, top, right, bottom = figures.ILLUSTRATION
            doc.add_picture(
                prov=ProvenanceItem(
                    page_no=1,
                    bbox=BoundingBox(
                        l=left,
                        t=792.0 - top,
                        r=right,
                        b=792.0 - bottom,
                        coord_origin=CoordOrigin.BOTTOMLEFT,
                    ),
                    charspan=(0, 0),
                ),
            )
        return doc.model_dump_json()

    lin = Lineage(sources=(SourceRef(doc_sha256=doc_sha),), steps=())
    tables.insert_if_absent(
        "documents",
        [
            make_object(
                DocumentRow,
                producer="p_doc",
                lineage=lin,
                doc_sha256=doc_sha,
                media_type="pdf",
                size=pdf_src.stat().st_size,
                triage=Triage(verdict="accepted", reason=None, detail=None),
                page_count=1,
                pdf_permissions=0,
            )
        ],
    )
    tables.insert_if_absent(
        "pages",
        [
            make_object(
                PageRow,
                producer="p_page",
                lineage=lin,
                doc_sha256=doc_sha,
                page_no=1,
                width_pt=612.0,
                height_pt=792.0,
                rotation=0,
                features=PageFeatures(
                    char_count=16,
                    text_area_ratio=0.1,
                    image_area_ratio=0.3,
                    image_count=1,
                    replacement_char_ratio=0.0,
                    script_hist=(),
                    invisible_chars=0,
                    offpage_chars=0,
                    tiny_font_chars=0,
                ),
                flags=(),
                route="standard",
                route_reason="ok",
            )
        ],
    )
    parse_base = make_object(
        ParseRow,
        producer="p_parse_1",
        lineage=lin,
        doc_sha256=doc_sha,
        route="standard",
        reader=None,
        page_range=None,
        status="success",
        errors=(),
        docling_json=make_docling_json(with_picture=False),
        page_summaries=(),
        duration_s=0.1,
    )
    tables.insert_if_absent("parses", [parse_base])
    tables.upsert_heads(
        [
            HeadRow(entity="document", key=doc_sha, producer="p_doc", run_id="r0", updated_at=utcnow()),
            HeadRow(entity="pages", key=doc_sha, producer="p_page", run_id="r0", updated_at=utcnow()),
            HeadRow(entity="parse", key=doc_sha, producer="p_parse_1", run_id="r0", updated_at=utcnow()),
        ]
    )

    fp = {
        "docling-core": "1.0",
        "pypdfium2": "1.0",
        "pillow": "1.0",
        "ftfy": "1.0",
        "c2pa-python": "0.38.1",
    }
    runner = Runner(
        ws,
        [
            inline(FlattenStage()),
            inline(ExtractAssetsStage(AssetsConfig(detect_vectors=False, include_pages=False))),
            inline(ComposeStage(ComposeConfig())),
        ],
        RunnerConfig(),
        fp,
    )
    rep1 = runner.run()
    assert [(s.name, s.executed, s.cached) for s in rep1.stages] == [
        ("flatten", 1, 0),
        ("assets", 1, 0),
        ("compose", 1, 0),
    ]

    # Idempotent repeat run must be cached
    rep_cached = runner.run()
    assert [(s.name, s.executed, s.cached) for s in rep_cached.stages] == [
        ("flatten", 0, 1),
        ("assets", 0, 1),
        ("compose", 0, 1),
    ]

    # Escalate page 1 to a VLM parse that detects #/pictures/0
    parse_vlm = make_object(
        ParseRow,
        producer="p_parse_vlm",
        lineage=lin,
        doc_sha256=doc_sha,
        route="vlm:paddleocr-vl",
        reader="paddleocr-vl",
        page_range=None,
        status="success",
        errors=(),
        docling_json=make_docling_json(with_picture=True),
        page_summaries=(),
        duration_s=0.2,
    )
    res_row = make_object(
        ResolutionRow,
        producer="p_res",
        lineage=lin,
        doc_sha256=doc_sha,
        page_no=1,
        candidates=(
            Candidate(reader="base", parse_id=parse_base.id),
            Candidate(reader="paddleocr-vl", parse_id=parse_vlm.id),
        ),
        scores=(),
        selected_reader="paddleocr-vl",
        selected_parse_id=parse_vlm.id,
        method="agree",
        needs_review=False,
    )
    tables.insert_if_absent("parses", [parse_vlm])
    tables.insert_if_absent("resolutions", [res_row])
    tables.upsert_heads(
        [HeadRow(entity="resolution", key=f"{doc_sha}:1", producer="p_res", run_id="r1", updated_at=utcnow())]
    )

    rep2 = runner.run()
    assert [(s.name, s.executed, s.cached) for s in rep2.stages] == [
        ("flatten", 1, 1),
        ("assets", 1, 0),
        ("compose", 1, 0),
    ]
    con = StageContext(ws, "chk", fp).sql()
    assert con.execute("select anchor, role from current_assets").fetchall() == [("#/pictures/0", "figure")]


# --- A3: vector_regions() rotations, CropBox, Form XObject CTM, background rect ---


def _write_raw_pdf(
    path: Path, media_box: str, extra_page: str, page_stream: bytes, extra_objs: tuple[bytes, ...] = ()
) -> Path:
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            f"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox {media_box} {extra_page} "
            "/Contents 4 0 R >> endobj\n"
        ).encode(),
        f"4 0 obj << /Length {len(page_stream)} >> stream\n".encode() + page_stream + b"\nendstream endobj\n",
        *extra_objs,
    ]
    out = bytearray(b"%PDF-1.4\n")
    offs: list[int] = []
    for obj in objs:
        offs.append(len(out))
        out.extend(obj)
    xref = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offs:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    path.write_bytes(out)
    return path


def _grid_cmds(x0: int, y0: int) -> bytes:
    cmds = ["1 0 0 RG 3 w"]
    for i in range(10):
        cmds.append(f"{x0} {y0 + i * 12} m {x0 + 120} {y0 + i * 12} l S")
        cmds.append(f"{x0 + i * 12} {y0} m {x0 + i * 12} {y0 + 120} l S")
    return "\n".join(cmds).encode()


def _red_pixel_count(img: Image.Image) -> int:
    rgb = img.convert("RGB")
    px = rgb.load()
    assert px is not None
    total = 0
    for y in range(rgb.height):
        for x in range(rgb.width):
            pixel = px[x, y]
            assert isinstance(pixel, tuple)
            if pixel[0] > 200 and pixel[1] < 100:
                total += 1
    return total


@pytest.mark.parametrize(
    ("name", "extra", "stream"),
    [
        ("rot0", "", _grid_cmds(40, 50)),
        ("rot90", "/Rotate 90", _grid_cmds(40, 50)),
        ("rot180", "/Rotate 180", _grid_cmds(40, 50)),
        ("rot270", "/Rotate 270", _grid_cmds(40, 50)),
        ("cropbox", "/CropBox [100 100 400 500]", _grid_cmds(140, 150)),
        ("cropbox_rot90", "/CropBox [100 100 400 500] /Rotate 90", _grid_cmds(140, 150)),
    ],
)
def test_a3_vector_regions_rotations_and_cropbox(
    tmp_path: Path, name: str, extra: str, stream: bytes
) -> None:
    pdf = _write_raw_pdf(tmp_path / f"{name}.pdf", "[0 0 400 600]", extra, stream)
    total_red = _red_pixel_count(render_page(pdf, 1, 72))
    assert total_red > 0
    regions = vector_regions(pdf, 1)
    assert len(regions) == 1
    doc = pdfium.PdfDocument(pdf)
    pg_size = (float(doc[0].get_size()[0]), float(doc[0].get_size()[1]))
    doc.close()
    crop, _, _ = cut_asset(pdf, MediaType.PDF, 1, regions[0], pg_size, dpi=72, max_side=1536)
    with Image.open(io.BytesIO(crop.png)) as cropped:
        assert _red_pixel_count(cropped) == total_red


def test_a3_vector_regions_form_xobject_ctm_and_slide_background_filter(tmp_path: Path) -> None:
    form_stream = _grid_cmds(10, 10)
    form_obj = (
        (
            f"5 0 obj << /Type /XObject /Subtype /Form /BBox [0 0 140 140] "
            f"/Length {len(form_stream)} >> stream\n"
        ).encode()
        + form_stream
        + b"\nendstream endobj\n"
    )
    pdf_form = _write_raw_pdf(
        tmp_path / "form.pdf",
        "[0 0 400 600]",
        "/Resources << /XObject << /Fm1 5 0 R >> >>",
        b"q 1 0 0 1 200 350 cm /Fm1 Do Q",
        (form_obj,),
    )
    total_red = _red_pixel_count(render_page(pdf_form, 1, 72))
    regions = vector_regions(pdf_form, 1)
    assert len(regions) == 1
    crop, _, _ = cut_asset(pdf_form, MediaType.PDF, 1, regions[0], (400.0, 600.0), dpi=72, max_side=1536)
    with Image.open(io.BytesIO(crop.png)) as cropped:
        assert _red_pixel_count(cropped) == total_red

    # Slide background fill + 7 bullet squares must NOT fuse into a full-page vector region
    slide_cmds = ["0.95 0.95 0.95 rg 0 0 720 540 re f", "0 0 0 rg"] + [
        f"60 {440 - i * 40} 6 6 re f" for i in range(7)
    ]
    pdf_slide = _write_raw_pdf(tmp_path / "slide.pdf", "[0 0 720 540]", "", "\n".join(slide_cmds).encode())
    assert vector_regions(pdf_slide, 1) == ()


# --- A4: C2PA opt-out preservation in EPUB and Office + EPUB WebP format ---


def test_a4_c2pa_preserved_for_epub_and_office_and_epub_honors_webp(tmp_path: Path) -> None:
    rich = _rich_image(256, 256)
    signed_jpg = tmp_path / "signed.jpg"
    with patch("PIL.Image.new", side_effect=lambda *_a, **_kw: rich.copy()):
        corpus.c2pa_signed_jpeg(signed_jpg, {"cawg.ai_training": "notAllowed"})
    jpg_bytes = signed_jpg.read_bytes()

    # Unsigned distinct image for multi-image DOCX verification
    plain_im = Image.new("RGB", (200, 160), (20, 40, 200))
    pdraw = ImageDraw.Draw(plain_im)
    for x in range(0, 200, 10):
        pdraw.line([(x, 0), (200 - x, 160)], fill=(250, (x * 3) % 256, 40), width=2)
    plain_buf = io.BytesIO()
    plain_im.save(plain_buf, format="PNG")
    plain_png = plain_buf.getvalue()

    # Build EPUB containing C2PA-signed JPEG
    epub = figures.epub(
        tmp_path / "book.epub",
        ['<figure><img src="../fig1.jpg" alt="Photo"/><figcaption>Figure 1</figcaption></figure>'],
        {"fig1.jpg": jpg_bytes},
    )

    # Build DOCX archive with both signed JPEG and unsigned PNG in word/media/
    docx = tmp_path / "doc.docx"
    with zipfile.ZipFile(docx, "w") as zf:
        zf.writestr("word/media/image1.jpeg", jpg_bytes)
        zf.writestr("word/media/image2.png", plain_png)

    # Simulate Docling re-encoding word/media/image1.jpeg to PNG inside docling_json
    reencoded_buf = io.BytesIO()
    with Image.open(io.BytesIO(jpg_bytes)) as opened:
        opened.save(reencoded_buf, format="PNG")
    reencoded_png = reencoded_buf.getvalue()

    docx_doc = DoclingDocument(name="doc.docx")
    docx_doc.add_picture(
        image=ImageRef(
            mimetype="image/png",
            dpi=72,
            size=Size(width=256.0, height=256.0),
            uri=AnyUrl(f"data:image/png;base64,{base64.b64encode(reencoded_png).decode()}"),
        )
    )
    docx_doc.add_picture(
        image=ImageRef(
            mimetype="image/png",
            dpi=72,
            size=Size(width=200.0, height=160.0),
            uri=AnyUrl(f"data:image/png;base64,{base64.b64encode(plain_png).decode()}"),
        )
    )

    ws = tmp_path / "ws"
    tables = TableStore(ws)
    tables.create_all()
    objects = ObjectStore(ws)

    epub_sha = objects.put(epub)
    docx_sha = objects.put(docx)
    for sha, fpath, media, doc_json in [
        (epub_sha, epub, MediaType.EPUB, figures.parsed_native(("picture", "Figure 1"))),
        (docx_sha, docx, MediaType.DOCX, docx_doc.model_dump_json()),
    ]:
        lin = Lineage(sources=(SourceRef(doc_sha256=sha),), steps=())
        tables.insert_if_absent(
            "documents",
            [
                make_object(
                    DocumentRow,
                    producer="pd",
                    lineage=lin,
                    doc_sha256=sha,
                    media_type=media.value,
                    size=fpath.stat().st_size,
                    triage=Triage(verdict="accepted", reason=None, detail=None),
                    page_count=None,
                    pdf_permissions=None,
                )
            ],
        )
        tables.insert_if_absent(
            "parses",
            [
                make_object(
                    ParseRow,
                    producer="pp",
                    lineage=lin,
                    doc_sha256=sha,
                    route="native",
                    reader=None,
                    page_range=None,
                    status="success",
                    errors=(),
                    docling_json=doc_json,
                    page_summaries=(),
                    duration_s=0.1,
                )
            ],
        )
        tables.upsert_heads(
            [
                HeadRow(entity="document", key=sha, producer="pd", run_id="r0", updated_at=utcnow()),
                HeadRow(entity="parse", key=sha, producer="pp", run_id="r0", updated_at=utcnow()),
            ]
        )

    fp = {"docling-core": "1.0", "pypdfium2": "1.0", "pillow": "1.0", "c2pa-python": "0.38.1"}
    rep = Runner(
        ws,
        [inline(FlattenStage()), inline(ExtractAssetsStage(AssetsConfig(format="webp")))],
        RunnerConfig(),
        fp,
    ).run()
    assert rep.exit_code == 0

    rows = (
        StageContext(ws, "chk", fp)
        .sql()
        .execute(
            "select d.media_type, a.anchor, a.mime_type, a.c2pa_mining_policy, a.effective_rights "
            "from current_assets a join current_documents d using (doc_sha256) "
            "order by d.media_type, a.anchor"
        )
        .fetchall()
    )
    assert rows == [
        ("docx", "#/pictures/0", "image/webp", "notAllowed", "notAllowed"),
        ("docx", "#/pictures/1", "image/webp", "unspecified", "unspecified"),
        ("epub", "#/pictures/0", "image/webp", "notAllowed", "notAllowed"),
    ]


# --- A5: Visual boilerplate filter respects work grouping and identical visual sets ---


def test_a5_boilerplate_filter_preserves_multi_copy_works_and_filters_logos() -> None:
    shared = [("a" * 64, "1234567890abcdef"), ("b" * 64, "fedcba0987654321"), ("c" * 64, "0f0f0f0f0f0f0f0f")]

    # 3 identical image-only copies stay in 1 work
    g3, l3 = cluster_documents(
        {"copy1": (EMPTY,) * 8, "copy2": (EMPTY,) * 8, "copy3": (EMPTY,) * 8},
        {"copy1": "1" * 64, "copy2": "2" * 64, "copy3": "3" * 64},
        {},
        0.8,
        {"copy1": 0, "copy2": 0, "copy3": 0},
        visual_assets={"copy1": shared, "copy2": shared, "copy3": shared},
        boilerplate_works=3,
    )
    assert g3.groups() == [["copy1", "copy2", "copy3"]]
    assert all(link.reason == "visual_exact" for link in l3)

    # 3 text duplicates + 1 translated copy collapse to 1 work (even with 1 shared figure)
    single = [("a" * 64, "1234567890abcdef")]
    g4, _ = cluster_documents(
        {
            "copy1": (1, 2, 3, 4, 5, 6, 7, 8),
            "copy2": (1, 2, 3, 4, 5, 6, 7, 8),
            "copy3": (1, 2, 3, 4, 5, 6, 7, 8),
            "copy4_tr": (EMPTY,) * 8,
        },
        {"copy1": "x" * 64, "copy2": "x" * 64, "copy3": "x" * 64, "copy4_tr": "y" * 64},
        {},
        0.8,
        {"copy1": 100, "copy2": 100, "copy3": 100, "copy4_tr": 0},
        visual_assets={"copy1": single, "copy2": single, "copy3": single, "copy4_tr": single},
        boilerplate_works=3,
    )
    assert g4.groups() == [["copy1", "copy2", "copy3", "copy4_tr"]]

    # 3 unrelated books sharing ONLY a publisher logo remain 3 separate works
    logo = ("9" * 64, "0000000000000000")
    g_logo, l_logo = cluster_documents(
        {"b1": (1, 1, 1, 1, 1, 1, 1, 1), "b2": (2, 2, 2, 2, 2, 2, 2, 2), "b3": (3, 3, 3, 3, 3, 3, 3, 3)},
        {"b1": "1" * 64, "b2": "2" * 64, "b3": "3" * 64},
        {},
        0.8,
        {"b1": 100, "b2": 100, "b3": 100},
        visual_assets={"b1": [logo], "b2": [logo], "b3": [logo]},
        boilerplate_works=3,
    )
    assert g_logo.groups() == [["b1"], ["b2"], ["b3"]]
    assert l_logo == []


# --- A6: Symmetric one-to-one visual_near matching ---


def test_a6_visual_near_is_symmetric_and_one_to_one() -> None:
    assets_x = [
        ("1" * 64, "0000000000000000"),
        ("2" * 64, "0000000000000001"),
        ("3" * 64, "0000000000000002"),
        ("4" * 64, "ffffffffffffffff"),
        ("5" * 64, "f0f0f0f0f0f0f0f0"),
    ]
    assets_y = [
        ("6" * 64, "0000000000000000"),
        ("7" * 64, "aaaaaaaaaaaaaaaa"),
        ("8" * 64, "5555555555555555"),
        ("9" * 64, "cccccccccccccccc"),
        ("a" * 64, "3333333333333333"),
    ]
    assert visual_document_links({"doc_1": assets_x, "doc_2": assets_y}, boilerplate_works=3) == []
    assert visual_document_links({"doc_1": assets_y, "doc_2": assets_x}, boilerplate_works=3) == []

    # Genuine one-to-one near match works identically in both directions
    pair_a = [("1" * 64, "0000000000000000"), ("2" * 64, "ffffffffffffffff")]
    pair_b = [("3" * 64, "0000000000000001"), ("4" * 64, "fffffffffffffffe")]
    fwd = visual_document_links({"doc_1": pair_a, "doc_2": pair_b}, boilerplate_works=3)
    rev = visual_document_links({"doc_1": pair_b, "doc_2": pair_a}, boilerplate_works=3)
    assert len(fwd) == 1
    assert len(rev) == 1
    assert fwd[0][2:] == rev[0][2:]


# --- A7: ComposeStage._in_reading_order() scoped by parse_id and page_no ---


def test_a7_compose_no_cross_parse_collision_and_preserves_multipage_assets() -> None:
    doc_sha = "a" * 64
    lin = Lineage(sources=(SourceRef(doc_sha256=doc_sha),), steps=())

    def mk_el(  # noqa: PLR0913, PLR0917
        parse_id: str,
        page: int,
        seq: int,
        ref: str,
        label: str,
        text: str,
        pic_ref: str | None = None,
    ) -> ElementRow:
        return make_object(
            ElementRow,
            producer="p",
            lineage=lin,
            parse_id=parse_id,
            doc_sha256=doc_sha,
            page_no=page,
            seq=seq,
            self_ref=ref,
            parent_ref=None,
            label=label,
            content_layer="body",
            text=text,
            level=None,
            html=None,
            latex=None,
            bbox=BBox(l=10, t=10, r=300, b=30),
            bbox_precision="element",
            char_span=None,
            picture_ref=pic_ref,
        )

    def mk_asset(parse_id: str | None, page: int | None, sha: str, caption: str = "") -> AssetRow:
        return make_object(
            AssetRow,
            producer="pa",
            lineage=lin,
            doc_sha256=doc_sha,
            parse_id=parse_id,
            anchor="#/pictures/0",
            role=AssetRole.FIGURE,
            asset_sha256=sha,
            parent_page_sha256=None,
            mime_type="image/png",
            width=400,
            height=300,
            byte_size=1000,
            page_no=page,
            raw_bbox=NormBBox(l=0.1, t=0.2, r=0.8, b=0.6),
            crop_bbox=NormBBox(l=0.1, t=0.2, r=0.8, b=0.6),
            page_width_pt=400.0,
            page_height_pt=600.0,
            render_dpi=300,
            caption_text=caption,
            citing_element_refs=(),
            structured_html=None,
            structured_latex=None,
            structured_table_md=None,
            svg_source=None,
            phash64="0" * 16,
            entropy=4.0,
            blur_variance=50.0,
            aspect_ratio=1.33,
            c2pa_mining_policy="unspecified",
            effective_rights="unspecified",
        )

    # Scenario A: two parses share #/pictures/0; parse_p1 has FigureRow only, parse_p2 has AssetRow
    els_a = [
        mk_el("parse_p1", 1, 0, "#/texts/0", "text", "Page 1 intro."),
        mk_el("parse_p1", 1, 1, "#/pictures/0", "picture", "Tiny logo"),
        mk_el("parse_p2", 2, 0, "#/texts/0", "text", "Page 2 intro."),
        mk_el("parse_p2", 2, 1, "#/pictures/0", "picture", "Figure 1: Revenue"),
        mk_el("parse_p2", 2, 2, "#/texts/1", "caption", "Figure 1: Revenue", pic_ref="#/pictures/0"),
    ]
    asset_p2 = mk_asset("parse_p2", 2, "b" * 64, "Figure 1: Revenue")
    fig_p1 = make_object(
        FigureRow,
        producer="pf",
        lineage=lin,
        doc_sha256=doc_sha,
        parse_id="parse_p1",
        anchor="#/pictures/0",
        page_no=1,
        bbox=BBox(l=10, t=40, r=30, b=60),
        kind=FigureKind.ILLUSTRATION,
        part="description",
        text="Company emblem on page 1.",
        html=None,
        language="en",
        model="m",
        image_sha256="c" * 64,
        width=100,
        height=100,
    )
    blocks_a = build_blocks(els_a, max_chars=4000, figures=[fig_p1], assets=[asset_p2])
    assert [(b.label, b.pages, b.text, b.asset_ids) for b in blocks_a] == [
        ("text", (1,), "Page 1 intro.", ()),
        ("figure", (1,), "Company emblem on page 1.", ()),
        ("text", (2,), "Page 2 intro.", ()),
        ("figure", (2,), "", ("b" * 64,)),
        ("caption", (2,), "Figure 1: Revenue", ()),
    ]
    assert blocks_a[1].element_ids == (els_a[1].id,)
    assert blocks_a[3].element_ids == (els_a[3].id,)

    # Scenario B: multi-provenance #/pictures/0 across pages 1 and 2
    els_b = [
        mk_el("p1", 1, 0, "#/texts/0", "text", "Page 1 text."),
        mk_el("p1", 1, 1, "#/pictures/0", "picture", ""),
        mk_el("p1", 2, 2, "#/texts/1", "text", "Page 2 text."),
        mk_el("p1", 2, 3, "#/pictures/0", "picture", ""),
    ]
    blocks_b = build_blocks(
        els_b, max_chars=4000, assets=[mk_asset("p1", 1, "1" * 64), mk_asset("p1", 2, "2" * 64)]
    )
    assert [(b.label, b.pages, b.asset_ids) for b in blocks_b] == [
        ("text", (1,), ()),
        ("figure", (1,), ("1" * 64,)),
        ("text", (2,), ()),
        ("figure", (2,), ("2" * 64,)),
    ]


# --- A8: ExtractAssetsStage._extract_markup() anchors images in reading order ---


def test_a8_markup_assets_anchor_to_parsed_pictures_in_reading_order(tmp_path: Path) -> None:
    buf = io.BytesIO()
    _rich_image(200, 150).save(buf, format="PNG")
    html = tmp_path / "report.html"
    html.write_text(
        "<!doctype html><html><body>"
        "<h1>Introduction</h1>"
        "<p>Figure 1 illustrates the revenue trend.</p>"
        f'<figure><img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}" '
        'alt="Revenue"/>'
        "<figcaption>Figure 1: Revenue</figcaption></figure>"
        "<h1>References</h1>"
        "<p>Smith (2024). Journal of Finance.</p>"
        "</body></html>",
        encoding="utf-8",
    )

    doc = DoclingDocument(name="report.html")
    doc.add_text(label=DocItemLabel.TITLE, text="Introduction")
    doc.add_text(label=DocItemLabel.TEXT, text="Figure 1 illustrates the revenue trend.")
    cap = doc.add_text(label=DocItemLabel.CAPTION, text="Figure 1: Revenue")
    doc.add_picture(caption=cap)
    doc.add_text(label=DocItemLabel.TITLE, text="References")
    doc.add_text(label=DocItemLabel.TEXT, text="Smith (2024). Journal of Finance.")

    ws = tmp_path / "ws"
    tables = TableStore(ws)
    tables.create_all()
    sha = ObjectStore(ws).put(html)
    lin = Lineage(sources=(SourceRef(doc_sha256=sha),), steps=())
    tables.insert_if_absent(
        "documents",
        [
            make_object(
                DocumentRow,
                producer="pd",
                lineage=lin,
                doc_sha256=sha,
                media_type="html",
                size=html.stat().st_size,
                triage=Triage(verdict="accepted", reason=None, detail=None),
                page_count=None,
                pdf_permissions=None,
            )
        ],
    )
    tables.insert_if_absent(
        "parses",
        [
            make_object(
                ParseRow,
                producer="pp",
                lineage=lin,
                doc_sha256=sha,
                route="native",
                reader=None,
                page_range=None,
                status="success",
                errors=(),
                docling_json=doc.model_dump_json(),
                page_summaries=(),
                duration_s=0.1,
            )
        ],
    )
    tables.upsert_heads(
        [
            HeadRow(entity="document", key=sha, producer="pd", run_id="r0", updated_at=utcnow()),
            HeadRow(entity="parse", key=sha, producer="pp", run_id="r0", updated_at=utcnow()),
        ]
    )

    fp = {
        "docling-core": "1.0",
        "pypdfium2": "1.0",
        "pillow": "1.0",
        "ftfy": "1.0",
        "c2pa-python": "0.38.1",
    }
    rep = Runner(
        ws,
        [
            inline(FlattenStage()),
            inline(ExtractAssetsStage(AssetsConfig())),
            inline(ComposeStage(ComposeConfig())),
        ],
        RunnerConfig(),
        fp,
    ).run()
    assert rep.exit_code == 0

    con = StageContext(ws, "chk", fp).sql()
    assert con.execute("select anchor, caption_text, citing_element_refs from current_assets").fetchall() == [
        ("#/pictures/0", "Figure 1: Revenue", ["#/texts/1"])
    ]
    blocks = con.execute(
        "select s.title, s.kind, b.label, b.text, len(b.asset_ids) "
        "from current_blocks b join current_sections s using (doc_sha256, section_no) order by b.block_no"
    ).fetchall()
    fig_block = next(row for row in blocks if row[2] == "figure")
    assert fig_block[0] == "Introduction"
    assert fig_block[1] == "body"
    assert fig_block[4] == 1


# --- A9: DecompressionBombError skipped cleanly in markup & office extraction ---


def _bomb_png_bytes() -> bytes:
    orig = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None
    try:
        bomb = Image.new("1", (14000, 14000), 0)
        buf = io.BytesIO()
        bomb.save(buf, format="PNG")
        return buf.getvalue()
    finally:
        Image.MAX_IMAGE_PIXELS = orig


def test_a9_decompression_bomb_skipped_without_failing_markup_or_office_unit(tmp_path: Path) -> None:
    bomb_png = _bomb_png_bytes()
    with pytest.raises(ValueError, match="decompression bomb"):
        crop_bytes(bomb_png, max_side=1536, fmt="png")

    good_buf = io.BytesIO()
    _rich_image(200, 150).save(good_buf, format="PNG")
    good_png = good_buf.getvalue()

    html = tmp_path / "bomb.html"
    html.write_text(
        "<!doctype html><html><body>"
        f'<img src="data:image/png;base64,{base64.b64encode(bomb_png).decode()}"/>'
        f'<img src="data:image/png;base64,{base64.b64encode(good_png).decode()}"/>'
        "</body></html>",
        encoding="utf-8",
    )

    docx = tmp_path / "bomb.docx"
    with zipfile.ZipFile(docx, "w") as zf:
        zf.writestr("word/media/bomb.png", bomb_png)
        zf.writestr("word/media/good.png", good_png)
    docx_doc = DoclingDocument(name="bomb.docx")
    docx_doc.add_picture(
        image=ImageRef(
            mimetype="image/png",
            dpi=72,
            size=Size(width=14000.0, height=14000.0),
            uri=AnyUrl(f"data:image/png;base64,{base64.b64encode(bomb_png).decode()}"),
        )
    )
    docx_doc.add_picture(
        image=ImageRef(
            mimetype="image/png",
            dpi=72,
            size=Size(width=200.0, height=150.0),
            uri=AnyUrl(f"data:image/png;base64,{base64.b64encode(good_png).decode()}"),
        )
    )

    ws = tmp_path / "ws"
    tables = TableStore(ws)
    tables.create_all()
    objects = ObjectStore(ws)
    for fpath, media, doc_json in [
        (html, MediaType.HTML, figures.parsed_native(("picture", ""), ("picture", ""))),
        (docx, MediaType.DOCX, docx_doc.model_dump_json()),
    ]:
        sha = objects.put(fpath)
        lin = Lineage(sources=(SourceRef(doc_sha256=sha),), steps=())
        tables.insert_if_absent(
            "documents",
            [
                make_object(
                    DocumentRow,
                    producer="pd",
                    lineage=lin,
                    doc_sha256=sha,
                    media_type=media.value,
                    size=fpath.stat().st_size,
                    triage=Triage(verdict="accepted", reason=None, detail=None),
                    page_count=None,
                    pdf_permissions=None,
                )
            ],
        )
        tables.insert_if_absent(
            "parses",
            [
                make_object(
                    ParseRow,
                    producer="pp",
                    lineage=lin,
                    doc_sha256=sha,
                    route="native",
                    reader=None,
                    page_range=None,
                    status="success",
                    errors=(),
                    docling_json=doc_json,
                    page_summaries=(),
                    duration_s=0.1,
                )
            ],
        )
        tables.upsert_heads(
            [
                HeadRow(entity="document", key=sha, producer="pd", run_id="r0", updated_at=utcnow()),
                HeadRow(entity="parse", key=sha, producer="pp", run_id="r0", updated_at=utcnow()),
            ]
        )

    fp = {"docling-core": "1.0", "pypdfium2": "1.0", "pillow": "1.0", "c2pa-python": "0.38.1"}
    rep = Runner(
        ws, [inline(FlattenStage()), inline(ExtractAssetsStage(AssetsConfig()))], RunnerConfig(), fp
    ).run()
    assert [(s.name, s.executed, s.failed) for s in rep.stages] == [("flatten", 2, 0), ("assets", 2, 0)]
    con = StageContext(ws, "chk", fp).sql()
    counts = dict(
        con.execute(
            "select d.media_type, count(*) from current_assets a "
            "join current_documents d using (doc_sha256) group by 1"
        ).fetchall()
    )
    assert counts == {"html": 1, "docx": 1}


# --- A10: crop_bytes() honors EXIF Orientation ---


def test_a10_crop_bytes_applies_exif_transpose() -> None:
    upright = Image.new("RGB", (200, 400), (0, 0, 255))
    ImageDraw.Draw(upright).rectangle([0, 0, 199, 199], fill=(255, 0, 0))
    stored = upright.rotate(90, expand=True)
    exif = stored.getexif()
    exif[274] = 6
    jbuf = io.BytesIO()
    stored.save(jbuf, format="JPEG", exif=exif.tobytes())

    crop = crop_bytes(jbuf.getvalue(), max_side=1536, fmt="png")
    with Image.open(io.BytesIO(crop.png)) as out:
        assert out.size == (200, 400)
        top_px = out.getpixel((out.width // 2, 20))
        bot_px = out.getpixel((out.width // 2, out.height - 20))
        assert isinstance(top_px, tuple)
        assert isinstance(bot_px, tuple)
        assert top_px[0] > 240
        assert top_px[2] < 20
        assert bot_px[2] > 240
        assert bot_px[0] < 20
        assert dict(out.getexif()) == {}


# --- A11: build_chunks() keeps captions bound to figures ---


def test_a11_build_chunks_keeps_caption_bound_with_intervening_ocr_or_above_figure() -> None:
    doc_sha = "a" * 64
    lin = Lineage(sources=(SourceRef(doc_sha256=doc_sha),), steps=())
    asset = make_object(
        AssetRow,
        producer="pa",
        lineage=lin,
        doc_sha256=doc_sha,
        parse_id="p1",
        anchor="#/pictures/0",
        role=AssetRole.FIGURE,
        asset_sha256="9" * 64,
        parent_page_sha256=None,
        mime_type="image/png",
        width=640,
        height=480,
        byte_size=1000,
        page_no=1,
        raw_bbox=NormBBox(l=0.1, t=0.2, r=0.8, b=0.7),
        crop_bbox=NormBBox(l=0.1, t=0.2, r=0.8, b=0.7),
        page_width_pt=400.0,
        page_height_pt=600.0,
        render_dpi=300,
        caption_text="Figure 1: Sales.",
        citing_element_refs=(),
        structured_html=None,
        structured_latex=None,
        structured_table_md=None,
        svg_source=None,
        phash64="0" * 16,
        entropy=4.0,
        blur_variance=50.0,
        aspect_ratio=1.33,
        c2pa_mining_policy="unspecified",
        effective_rights="unspecified",
    )

    def mk_el(seq: int, ref: str, label: str, text: str, pic_ref: str | None = None) -> ElementRow:
        return make_object(
            ElementRow,
            producer="p",
            lineage=lin,
            parse_id="p1",
            doc_sha256=doc_sha,
            page_no=1,
            seq=seq,
            self_ref=ref,
            parent_ref=None,
            label=label,
            content_layer="body",
            text=text,
            level=None,
            html=None,
            latex=None,
            bbox=BBox(l=10, t=10, r=300, b=30),
            bbox_precision="element",
            char_span=None,
            picture_ref=pic_ref,
        )

    # Case A: figure -> OCR chart text -> caption
    els_a = [
        mk_el(0, "#/texts/0", "text", "Intro prose paragraph before the chart."),
        mk_el(1, "#/pictures/0", "picture", "Figure 1: Sales."),
        mk_el(2, "#/texts/1", "text", "Quarterly Revenue USD", pic_ref="#/pictures/0"),
        mk_el(3, "#/texts/2", "caption", "Figure 1: Sales.", pic_ref="#/pictures/0"),
    ]
    blocks_a = build_blocks(els_a, max_chars=4000, assets=[asset])
    chunks_a = build_chunks(blocks_a, build_sections(blocks_a), target=650)
    fig_chunk_a = next(c for c in chunks_a if c.first_block <= 1 <= c.last_block)
    assert fig_chunk_a.first_block <= 2 <= fig_chunk_a.last_block
    assert fig_chunk_a.first_block <= 3 <= fig_chunk_a.last_block

    # Case B: caption above figure
    els_b = [
        mk_el(0, "#/texts/0", "text", "A" * 500),
        mk_el(1, "#/texts/1", "caption", "Figure 1: Sales above figure."),
        mk_el(2, "#/pictures/0", "picture", "Figure 1: Sales above figure."),
    ]
    blocks_b = build_blocks(els_b, max_chars=4000, assets=[asset])
    chunks_b = build_chunks(blocks_b, build_sections(blocks_b), target=650)
    fig_chunk_b = next(c for c in chunks_b if c.first_block <= 2 <= c.last_block)
    assert fig_chunk_b.first_block <= 1 <= fig_chunk_b.last_block


# --- A12: Runner._stored() validates all digests before writing to CAS ---


def test_a12_runner_stored_does_not_leak_cas_blobs_on_digest_failure(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    TableStore(ws).create_all()
    objects = ObjectStore(ws)

    preexisting_blob = b"already-in-cas-before-stage"
    preexisting_sha = objects.put_bytes(preexisting_blob)
    good_blob = b"good-asset-bytes-1234567890"
    good_sha = hashlib.sha256(good_blob).hexdigest()
    bad_blob = b"corrupted-bytes"

    class _Cfg(Frozen):
        pass

    class _BadStage:
        name = "assets"
        version = 1
        fingerprint_keys = ()
        owns = ("asset",)

        def __init__(self) -> None:
            self.config = _Cfg()
            self.executor = ExecutorSpec(kind="inline")

        def pending(self, ctx: StageContext) -> list[Unit]:
            del ctx
            return [Unit(key="a" * 64, inputs={"doc_sha256": "a" * 64})]

        def run(self, unit: Unit, key: str, ctx: StageContext) -> Output:
            del ctx
            return Output(
                rows={},
                heads=[HeadUpdate(entity="asset", key=unit.key, producer=key)],
                objects={preexisting_sha: preexisting_blob, good_sha: good_blob, "f" * 64: bad_blob},
            )

    rep = Runner(ws, [_BadStage()], RunnerConfig(), {}).run()  # pyright: ignore[reportArgumentType]
    assert [(s.name, s.executed, s.failed) for s in rep.stages] == [("assets", 1, 1)]
    assert not objects.exists(good_sha)
    assert objects.exists(preexisting_sha)
