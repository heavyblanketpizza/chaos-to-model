# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import os
from pathlib import Path

import mlcroissant as mlc
import pyarrow.parquet as pq
import pytest

from chaos_to_model.adapters.docling import DoclingAdapter, probe_reader, read_document
from chaos_to_model.adapters.page_reader import read_layout_page
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.config import AssetsConfig, ParseConfig, ReaderConfig, WorkspaceConfig
from chaos_to_model.core.rights import RightsStatus
from chaos_to_model.export.bundle import Exporter
from chaos_to_model.stages.assets import ExtractAssetsStage
from chaos_to_model.store.rows import AssetRow
from chaos_to_model.store.tables import TableStore
from tests import corpus, figures
from tests.curation import Seed, assert_rights, curate, seed_workspace
from tests.pipeline.helpers import inline, run

pytestmark = pytest.mark.server

_OVERRIDES = {"paddleocr-vl": "C2M_TEST_PADDLE_URL", "glm-ocr": "C2M_TEST_GLM_URL"}
_MODELS = {"paddleocr-vl": "C2M_TEST_PADDLE_MODEL", "glm-ocr": "C2M_TEST_GLM_MODEL"}


def reader(name: str) -> ReaderConfig:
    configured = WorkspaceConfig().readers[name]
    update = {
        key: value
        for key, value in (
            ("base_url", os.environ.get(_OVERRIDES[name])),
            ("model", os.environ.get(_MODELS[name])),
        )
        if value
    }
    return configured.model_copy(update=update)


@pytest.mark.parametrize("name", sorted(_OVERRIDES))
def test_real_reader_reads_a_scanned_page(tmp_path: Path, name: str) -> None:
    live = reader(name)
    ok, detail = probe_reader(live)
    assert ok, detail
    scan = corpus.scanned_pdf(tmp_path / "scan.pdf")
    conversion = (
        read_layout_page(scan, MediaType.PDF, 1, live)
        if live.kind == "layout"
        else DoclingAdapter(ParseConfig()).convert_vlm(scan, MediaType.PDF, 1, live)
    )
    text = " ".join(element.text for element in read_document(conversion.document_json).elements)
    assert "quick brown fox" in text
    if name == "paddleocr-vl":
        assert "데이터 합성" in text


@pytest.mark.parametrize("name", ["paddleocr-vl"])
def test_live_reader_preserves_boxes_and_exports_multimodal_parquet(tmp_path: Path, name: str) -> None:
    live = reader(name)
    ok, detail = probe_reader(live)
    assert ok, detail
    pdf = figures.picture_book_pdf(tmp_path / "book.pdf")
    conversion = read_layout_page(pdf, MediaType.PDF, 1, live)
    parsed = read_document(conversion.document_json)
    assert any(element.bbox is not None for element in parsed.elements), "vlm layout boxes must be preserved"
    assert "Little Bear" in " ".join(element.text for element in parsed.elements)

    root = tmp_path / "ws"
    names = seed_workspace(
        root,
        {
            "book.pdf": Seed(
                document=conversion.document_json,
                media_type="pdf",
                original=pdf.read_bytes(),
                route=f"vlm:{name}",
                page_count=2,
            )
        },
    )
    doc_sha = names["book.pdf"]
    assert_rights(root, doc_sha, RightsStatus.OPEN_LICENSE, "CC-BY-4.0")

    extracted = run(root, inline(ExtractAssetsStage(AssetsConfig())))
    assert extracted.exit_code == 0
    assets = TableStore(root).rows("assets", AssetRow)
    assert assets, "ExtractAssetsStage must extract at least one binary asset from the illustrated page"

    settings = WorkspaceConfig()
    assert curate(root, settings).exit_code == 0
    unsigned = settings.exports["public"].model_copy(update={"sign": False})
    export_cfg = settings.model_copy(update={"exports": {**settings.exports, "public": unsigned}})
    exported = Exporter(root, export_cfg).export("public")
    shards = sorted((exported.path / "data").glob("*.parquet"))
    assert shards
    rows = pq.read_table(shards[0]).to_pylist()
    assert len(rows) == 1
    assert rows[0]["images"]
    assert any(block["type"] == "image" for block in rows[0]["blocks"])

    dataset = mlc.Dataset(jsonld=str(exported.path / "croissant.json"))
    assert dataset.metadata.ctx.issues.errors == set()
    assert dataset.metadata.ctx.issues.warnings == set()
    croissant_rows = list(dataset.records("corpus"))
    assert len(croissant_rows) == 1
    decoded = croissant_rows[0]["corpus/images"]
    assert isinstance(decoded, list)
    assert len(decoded) >= 1
