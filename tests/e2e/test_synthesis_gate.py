# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import json
import re
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlcroissant as mlc
import pyarrow.parquet as pq
import pytest

from chaos_to_model import ExportResult, Rights, RightsStatus, RunReport, Workspace
from chaos_to_model.config import default_config_toml
from chaos_to_model.core.curation import SensitivityLevel
from chaos_to_model.core.digest import sha256_file
from chaos_to_model.store.arrow import table_to_rows
from chaos_to_model.store.rows import ContextRow, QaPairRow
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from chaos_to_model.text import match_key
from chaos_to_model.workspace import generate_signing_key
from tests.corpus import build_curation_corpus
from tests.pipeline.helpers import executed
from tests.stub_chat import ChatStub, stub_chat
from tests.stub_pages import PagesStub
from tests.stub_vlm import StubServer
from tests.synthesis import grounded

pytestmark = pytest.mark.docling

PRIVATE_VALUES = ("ada@example.org", "650 253 0000", "4111 1111 1111 1111", "900101-1234568")
RIGHTS = {
    "book.epub": Rights(status=RightsStatus.PUBLIC_DOMAIN, evidence="published 1900"),
    "book.pdf": Rights(status=RightsStatus.PUBLIC_DOMAIN, evidence="published 1900"),
    "essay.html": Rights(status=RightsStatus.OPEN_LICENSE, license="CC-BY-4.0", evidence="footer license"),
    "notes.md": Rights(status=RightsStatus.OPEN_LICENSE, license="CC0-1.0", evidence="author's dedication"),
}


@dataclass(frozen=True)
class Gate:
    root: Path
    docs: dict[str, str]
    first: RunReport
    stub: ChatStub

    def workspace(self) -> Workspace:
        return Workspace.open(self.root)


def configured(text: str, generator: ChatStub, model: str = "stub/model") -> str:
    text, swapped = re.subn(
        r'(\[generator\][^\n]*\nbase_url = )"[^"]*"([^\n]*\nmodel = )"[^"]*"',
        rf'\g<1>"{generator.base_url}"\g<2>"{model}"',
        text,
    )
    assert swapped == 1, "the generator's base_url and model are no longer where the gate expects them"
    text, research = re.subn(
        r"^(\[exports\.research\][^\n]*\n)", r"\g<1>abstain_share = 1.0\n", text, flags=re.MULTILINE
    )
    assert research == 1, "the research profile is no longer where the gate expects it"
    return re.sub(r"^share = [0-9.]+", "share = 1.0", text, flags=re.MULTILINE)


@pytest.fixture(scope="module")
def generator() -> Generator[ChatStub]:
    with stub_chat(grounded, models=["stub/model", "stub/other"]) as running:
        yield running


@pytest.fixture(scope="module")
def gate(
    tmp_path_factory: pytest.TempPathFactory, server: StubServer, pages: PagesStub, generator: ChatStub
) -> Gate:
    base = tmp_path_factory.mktemp("synthesis")
    inbox = build_curation_corpus(base / "Downloads")
    key = base / "keys" / "signing-key.pem"
    Workspace.init(base / "library")
    text = (
        default_config_toml()
        .replace("http://127.0.0.1:8002/v1", pages.base_url)
        .replace("http://127.0.0.1:8001/v1", server.base_url)
        .replace("PaddlePaddle/PaddleOCR-VL-1.8", pages.model)
        .replace("mlx-community/GLM-OCR-bf16", "stub/glm")
        .replace('key = "~/.config/chaos-to-model/signing-key.pem"', f'key = "{key}"')
    )
    (base / "library" / "c2m.toml").write_text(configured(text, generator))
    workspace = Workspace.open(base / "library")
    cfg = workspace.config
    served = {reader.base_url for reader in cfg.readers.values()}
    assert served == {pages.base_url, server.base_url}, "a reader is no longer where the gate expects it"
    assert cfg.readers["paddleocr-vl"].model == pages.model
    generate_signing_key(workspace.config.signing)
    assert workspace.ingest([base / "Downloads"]).exit_code == 0
    docs = {name: str(sha256_file(path)) for name, path in inbox.items()}
    for name, rights in RIGHTS.items():
        workspace.set_rights(docs[name], rights)
    assert workspace.run().exit_code == 0
    first = workspace.synthesize()
    assert first.exit_code == 0, first
    return Gate(base / "library", docs, first, generator)


def current[R: QaPairRow | ContextRow](root: Path, view: str, model: type[R]) -> list[R]:
    rows = connect(TableStore(root)).execute(f"select * from {view} order by id")  # noqa: S608
    return table_to_rows(rows.to_arrow_table(), model)


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def corpus_rows(result: ExportResult) -> list[dict[str, Any]]:
    return [
        row
        for path in sorted((result.path / "data").glob("*.parquet"))
        for row in pq.read_table(path).to_pylist()
    ]


def test_gate_1_passages_come_only_from_admitted_documents_and_never_hold_a_redacted_value(
    gate: Gate,
) -> None:
    documents = {context.doc_sha256 for context in current(gate.root, "current_contexts", ContextRow)}
    assert gate.docs["invoice.pdf"] not in documents, "private: no profile admits it"
    assert gate.docs["reserved.html"] not in documents, "opted out"
    assert len({gate.docs["book.epub"], gate.docs["book.pdf"]} & documents) == 1, "one edition per work"
    sent = json.dumps(gate.stub.requests, ensure_ascii=False)
    for value in PRIVATE_VALUES:
        assert value not in sent
    assert "[EMAIL]" in sent


def test_gate_2_a_rerun_asks_nothing_and_a_check_change_asks_nothing(gate: Gate) -> None:
    workspace = gate.workspace()
    asked = len(gate.stub.requests)
    assert executed(workspace.synthesize()) == {"contexts": 0, "synthesize": 0}
    config = gate.root / "c2m.toml"
    original = config.read_text()
    try:
        config.write_text(original.replace("max_copy = 0.5", "max_copy = 0.4"))
        assert executed(Workspace.open(gate.root).synthesize())["synthesize"] > 0
        assert len(gate.stub.requests) == asked, "verification re-ran from the memo"
    finally:
        config.write_text(original)
    back = executed(Workspace.open(gate.root).synthesize())
    assert back["synthesize"] == 0, "the first keys again: every unit is a cache hit"


def test_gate_3_every_recipe_yields_accepted_candidates(gate: Gate) -> None:
    workspace = gate.workspace()
    report = workspace.synthesis_report()
    assert {recipe.recipe: recipe.accepted > 0 for recipe in report.recipes} == dict.fromkeys(
        workspace.config.recipes, True
    )
    assert all(recipe.done == recipe.selected for recipe in report.recipes)


def test_gate_4_a_pairs_lineage_names_the_pages_and_boxes_of_its_evidence(gate: Gate) -> None:
    pdf = gate.docs["unknown.pdf"]
    pairs = [
        pair
        for pair in current(gate.root, "current_qa_pairs", QaPairRow)
        if pair.doc_sha256 == pdf and pair.accepted
    ]
    assert pairs
    for pair in pairs:
        assert {source.bbox_precision for source in pair.lineage.sources} == {"element"}
        assert all(source.page is not None for source in pair.lineage.sources)


def test_gate_5_research_exports_capped_synthetic_rows_and_every_set(gate: Gate) -> None:
    result = gate.workspace().export("research")
    exported = corpus_rows(result)
    made = [row for row in exported if row["synthesis"] is not None]
    assert made
    assert all(row["split"] == "train" for row in made)
    real = sum(row["chars"] for row in exported if row["synthesis"] is None and row["split"] == "train")
    assert sum(row["chars"] for row in made) <= real
    assert set(result.sets) == {"sft", "preference", "rl"}
    assert all(
        list(row) == ["id", "prompt", "completion"] for row in lines(result.path / "sft" / "train.jsonl")
    )
    meta = pq.read_table(result.path / "sft" / "meta.parquet").to_pylist()
    contexts = {context.id: context for context in current(gate.root, "current_contexts", ContextRow)}
    pairs = {pair.id: pair for pair in current(gate.root, "current_qa_pairs", QaPairRow)}
    abstaining = [row for row in meta if row["variant"] == "abstain"]
    for row in abstaining:
        own, partner = (contexts[context] for context in row["context_ids"])
        pair = pairs[row["qa_ids"][0]]
        assert len(set(row["work_ids"])) == 2, "the partner is another work"
        assert partner.language == own.language
        key = match_key(partner.text).key
        assert not any(match_key(quote.quote).key in key for quote in pair.evidence)


def test_gate_6_a_document_the_profile_stops_admitting_takes_every_derived_row_with_it(gate: Gate) -> None:
    workspace = gate.workspace()
    essay = gate.docs["essay.html"]
    before = workspace.export("research")
    assert any(row["doc_sha256"] == essay and row["synthesis"] for row in corpus_rows(before))
    workspace.set_sensitivity(essay, SensitivityLevel.PRIVATE, note="the exit gate's admission test")
    try:
        after = workspace.export("research")
        assert not any(row["doc_sha256"] == essay for row in corpus_rows(after))
        for kind in after.sets:
            meta = pq.read_table(after.path / kind / "meta.parquet").to_pylist()
            assert not any(essay in row["doc_sha256s"] for row in meta)
    finally:
        workspace.set_sensitivity(
            essay, SensitivityLevel.PUBLIC, note="the exit gate's admission test, undone"
        )


def test_gate_7_a_reexport_is_identical_verifies_and_its_card_reads_back(gate: Gate) -> None:
    workspace = gate.workspace()
    first, second = workspace.export("research"), workspace.export("research")
    assert (second.export_id, second.unchanged) == (first.export_id, True)
    assert workspace.verify_export(second.path).export_id == second.export_id
    dataset = mlc.Dataset(jsonld=str(second.path / "croissant.json"))
    assert dataset.metadata.ctx.issues.errors == set()
    for kind, count in second.sets.items():
        assert len(list(dataset.records(kind))) == count
