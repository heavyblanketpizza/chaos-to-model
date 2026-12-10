# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import re
import subprocess
import sys
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import mlcroissant as mlc
import pyarrow.parquet as pq
import pytest

from chaos_to_model import AcquisitionMethod, ExportResult, Rights, RightsStatus, RunReport, Workspace
from chaos_to_model.adapters.signing import public_key_path
from chaos_to_model.adapters.tokens import load_tokenizer
from chaos_to_model.core.digest import sha256_file
from chaos_to_model.core.errors import IntegrityError
from chaos_to_model.export.bundle import Exporter
from chaos_to_model.stages.pii import detect
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.workspace import generate_signing_key
from tests.corpus import BOILERPLATE, build_curation_corpus
from tests.e2e.test_exit_gate import configure
from tests.pipeline.helpers import executed
from tests.stub_pages import PagesStub
from tests.stub_vlm import StubServer

pytestmark = pytest.mark.docling

CURATION = ("compose", "language", "pii", "quality", "sketch", "catalog", "cluster")
RIGHTS = {
    "book.epub": Rights(
        status=RightsStatus.PUBLIC_DOMAIN,
        jurisdiction="US",
        acquisition_method=AcquisitionMethod.PURCHASE,
        acquisition="bookshop",
        evidence="published 1900",
    ),
    "book.pdf": Rights(
        status=RightsStatus.PUBLIC_DOMAIN,
        jurisdiction="US",
        acquisition_method=AcquisitionMethod.OWN,
        acquisition="own scan",
        evidence="published 1900",
    ),
    "essay.html": Rights(status=RightsStatus.OPEN_LICENSE, license="CC-BY-4.0", evidence="footer license"),
    "notes.md": Rights(status=RightsStatus.OPEN_LICENSE, license="CC0-1.0", evidence="author's dedication"),
    "invoice.pdf": Rights(status=RightsStatus.PUBLIC_DOMAIN, evidence="a test of the sensitivity gate"),
    "reserved.html": Rights(status=RightsStatus.PUBLIC_DOMAIN, evidence="a test of the reservation gate"),
}


@dataclass(frozen=True)
class Gate:
    workspace: Workspace
    docs: dict[str, str]
    first_run: RunReport
    public: ExportResult
    research: ExportResult


def rows(result: ExportResult) -> list[dict[str, object]]:
    return [
        row
        for path in sorted((result.path / "data").glob("*.parquet"))
        for row in pq.read_table(path).to_pylist()
    ]


@pytest.fixture(scope="module")
def gate(tmp_path_factory: pytest.TempPathFactory, server: StubServer, pages: PagesStub) -> Gate:
    base = tmp_path_factory.mktemp("curation")
    inbox = build_curation_corpus(base / "Downloads")
    key = base / "keys" / "signing-key.pem"
    Workspace.init(base / "library")
    configure(base / "library", server, pages)
    toml = base / "library" / "c2m.toml"
    toml.write_text(
        toml.read_text().replace('key = "~/.config/chaos-to-model/signing-key.pem"', f'key = "{key}"')
    )
    workspace = Workspace.open(base / "library")
    generate_signing_key(workspace.config.signing)
    assert workspace.ingest([base / "Downloads"]).exit_code == 0
    docs = {name: str(sha256_file(path)) for name, path in inbox.items()}
    for name, rights in RIGHTS.items():
        workspace.set_rights(docs[name], rights)
    report = workspace.run()
    assert report.exit_code == 0, report
    return Gate(workspace, docs, report, workspace.export("public"), workspace.export("research"))


def test_gate_1_everything_curated_and_settled(gate: Gate) -> None:
    workspace = gate.workspace
    assert all(executed(gate.first_run)[name] > 0 for name in CURATION)
    composed = {doc for (doc,) in workspace.sql("select doc_sha256 from current_compositions").fetchall()}
    assert composed == set(gate.docs.values())
    for entity in ("language", "pii", "quality", "sketch", "catalog"):
        heads = workspace.sql("select count(*) from t_heads where entity = ?", [entity]).fetchone()
        assert heads == (len(composed),), entity
    assert workspace.sql("select count(*) from current_works").fetchone() == (len(composed),)
    assert all(count == 0 for count in workspace.status(outstanding=True).outstanding.values())


def test_gate_2_rerun_and_reexport_are_free(gate: Gate) -> None:
    workspace = gate.workspace
    assert set(executed(workspace.run()).values()) == {0}
    again = workspace.export("public")
    assert (again.export_id, again.unchanged) == (gate.public.export_id, True)


def test_gate_4_rows_trace_to_originals(gate: Gate) -> None:
    objects = ObjectStore(gate.workspace.root)
    exported = rows(gate.research)
    assert exported
    for row in exported:
        sources = row["lineage"]["sources"]  # type: ignore[index]
        assert {source["doc_sha256"] for source in sources} == {row["doc_sha256"]}
        assert objects.exists(str(row["doc_sha256"]))
    pdf_rows = [row for row in exported if row["doc_sha256"] == gate.docs["unknown.pdf"]]
    assert pdf_rows
    for row in pdf_rows:
        assert {source["bbox_precision"] for source in row["lineage"]["sources"]} == {"element"}  # type: ignore[index]
    for row in exported:
        for source in row["lineage"]["sources"]:  # type: ignore[index]
            if source["page"] is None:
                continue
            frame = source["frame"]
            assert frame["coord_origin"] == "TOPLEFT"
            if source["bbox"] is not None:
                box = source["bbox"]
                assert 0 <= box["l"] <= box["r"] <= frame["page_width"] + 0.5
                assert 0 <= box["t"] <= box["b"] <= frame["page_height"] + 0.5


def test_gate_5_policy_is_honored(gate: Gate) -> None:
    exported = rows(gate.public)
    included = {row["doc_sha256"] for row in exported}
    assert included == {gate.docs["book.epub"], gate.docs["essay.html"], gate.docs["notes.md"]}
    for row in exported:
        assert row["rights"]["status"] in {"public-domain", "open-license"}  # type: ignore[index]
        assert row["rights"]["opt_out"]["reserved"] is False  # type: ignore[index]
        assert row["rights"]["opt_out"]["aipref"]["train_ai"] != "n"  # type: ignore[index]
        assert row["flags"]["sensitivity"] == "public"  # type: ignore[index]
        assert BOILERPLATE not in str(row["text"])
        assert detect(str(row["text"]), gate.workspace.config.pii.phone_regions) == []
    [book] = [row for row in exported if row["doc_sha256"] == gate.docs["book.epub"]]
    acquisition = {"method": "purchase", "detail": "bookshop", "path": None}
    assert book["rights"]["acquisition"] == acquisition  # type: ignore[index]
    assert book["rights"]["jurisdiction"] == "US"  # type: ignore[index]
    for front_matter in ("Copyright", "ISBN", "Contents", "fairs, 3"):
        assert front_matter not in str(book["text"]), front_matter
    essay = " ".join(str(row["text"]) for row in exported if row["doc_sha256"] == gate.docs["essay.html"])
    assert "[EMAIL]" in essay
    assert "[PHONE]" in essay
    level = "select level from document_sensitivity where doc_sha256 = ?"
    assert gate.workspace.sql(level, [gate.docs["invoice.pdf"]]).fetchone() == ("private",)
    opted = "select opted_out from current_catalog where doc_sha256 = ?"
    assert gate.workspace.sql(opted, [gate.docs["reserved.html"]]).fetchone() == (True,)


def test_gate_6_editions_are_one_work(gate: Gate) -> None:
    works = dict(gate.workspace.sql("select doc_sha256, work_id from current_works").fetchall())
    assert works[gate.docs["book.epub"]] == works[gate.docs["book.pdf"]]
    included = {row["doc_sha256"] for row in rows(gate.public)}
    assert gate.docs["book.epub"] in included
    assert gate.docs["book.pdf"] not in included
    [book] = [row for row in rows(gate.public) if row["doc_sha256"] == gate.docs["book.epub"]]
    assert (book["work_size"], book["near_duplicate_count"]) == (2, 1)
    straddling = gate.workspace.sql(
        "select count(*) from (select work_id from current_works group by 1 having count(distinct split) > 1)"
    ).fetchone()
    assert straddling == (0,)


def test_gate_7_signature_and_card(gate: Gate, tmp_path: Path) -> None:
    export = gate.public.path
    assert gate.workspace.verify_export(export).signed_by is not None
    tool = str(Path(sys.executable).parent / "model_signing")
    public_key = str(public_key_path(gate.workspace.config.signing.path))
    stock = [tool, "verify", "key", "--signature", str(export / "model.sig"), "--public_key", public_key]
    assert subprocess.run([*stock, str(export)], capture_output=True, check=False).returncode == 0
    dataset = mlc.Dataset(jsonld=str(export / "croissant.json"))
    assert dataset.metadata.ctx.issues.errors == set()
    assert len(list(dataset.records("corpus"))) == sum(gate.public.rows.values())
    copy = tmp_path / "copy"
    subprocess.run(["cp", "-R", str(export), str(copy)], check=True)
    shard = next((copy / "data").glob("*.parquet"))
    shard.write_bytes(shard.read_bytes()[:-1] + bytes([shard.read_bytes()[-1] ^ 1]))
    with pytest.raises(IntegrityError):
        gate.workspace.verify_export(copy)
    tampered = [*stock[:4], str(copy / "model.sig"), *stock[5:], str(copy)]
    assert subprocess.run(tampered, check=False).returncode != 0


def test_gate_8_corpus_report(gate: Gate) -> None:
    report = gate.workspace.corpus()
    assert report.documents == len(gate.docs)
    assert report.duplicate_documents >= 1
    assert {"en", "ko"} <= set(report.languages)
    assert report.boilerplate_share > 0
    assert {"email", "phone", "payment_card", "kr_rrn"} <= set(report.pii)
    assert report.sensitivity.get("private", 0) >= 1
    assert set(report.quality) == {"letter_ratio", "replacement_ratio", "repetition"}
    assert report.chars_per_work[1] > 0
    assert report.opted_out == 1


def test_gate_3_a_review_recomposes_one_document(gate: Gate) -> None:
    workspace = gate.workspace
    [item] = [item for item in workspace.review_queue() if item.doc_sha256 == gate.docs["scanned.pdf"]]
    workspace.resolve_review(item.doc_sha256, item.page_no, "base", note="the base reading is right")
    counts = executed(workspace.run())
    assert {name: counts[name] for name in CURATION} == dict.fromkeys(CURATION, 1)
    assert (counts["parse"], counts["escalate"], counts["flatten"]) == (0, 0, 0)
    assert re.fullmatch(r"[0-9a-f]{64}", gate.public.export_id)


def test_gate_9_row_geometry(gate: Gate, tmp_path: Path) -> None:
    exported = rows(gate.public)
    [book] = [row for row in exported if row["doc_sha256"] == gate.docs["book.epub"]]
    spans = book["section_spans"]
    assert isinstance(spans, list)
    assert [span["title"] for span in spans if span["depth"] == 0] == ["Chapter One", "Chapter Two"]
    tokenizer = load_tokenizer(gate.workspace.config.exports["public"].tokenizer)
    for row in [*exported, *rows(gate.research)]:
        text, spans, ends = str(row["text"]), row["section_spans"], row["page_ends"]
        assert isinstance(spans, list)
        assert isinstance(ends, list)
        assert spans[0]["start"] == 0
        assert spans[-1]["end"] == len(text)
        assert all(a["end"] == b["start"] for a, b in pairwise(spans))
        for span in spans:
            if span["title"] is not None:
                assert text[span["start"] :].startswith(span["title"]), span["title"]
        if ends:
            assert [end["end"] for end in ends] == sorted({end["end"] for end in ends})
            assert ends[-1]["end"] == len(text)
        assert row["token_count"] == tokenizer.count(text)
        assert row["synthesis"] is None
    config = gate.workspace.config
    chapters = config.exports["public"].model_copy(update={"unit": "section"})
    sectioned = config.model_copy(update={"exports": {**config.exports, "chapters": chapters}})
    exported_chapters = Exporter(gate.workspace.root, sectioned).export("chapters", tmp_path)
    parts = [row for row in rows(exported_chapters) if row["doc_sha256"] == gate.docs["book.epub"]]
    text = str(book["text"])
    starts = [span["start"] for span in book["section_spans"] if span["depth"] == 0]  # type: ignore[union-attr]
    bounds = zip(starts, [*starts[1:], len(text)], strict=True)
    assert [row["text"] for row in parts] == [text[a:b].removesuffix("\n\n") for a, b in bounds]
