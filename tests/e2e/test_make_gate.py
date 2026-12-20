from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import pytest

from chaos_to_model.config import default_config_toml, load_config
from chaos_to_model.make import MakeReport, make
from tests.corpus import build_curation_corpus
from tests.making import GENERATOR, JUDGE, configure, respond
from tests.served import free_port, gone
from tests.stub_chat import ChatStub, stub_chat
from tests.stub_pages import PagesStub
from tests.stub_vlm import StubServer

pytestmark = pytest.mark.docling


@dataclass(frozen=True)
class Gate:
    root: Path
    downloads: Path
    port: int
    report: MakeReport


@pytest.fixture(scope="module")
def stub() -> Generator[ChatStub]:
    with stub_chat(respond, models=(GENERATOR, JUDGE)) as running:
        yield running


@pytest.fixture(scope="module")
def gate(
    tmp_path_factory: pytest.TempPathFactory, server: StubServer, pages: PagesStub, stub: ChatStub
) -> Gate:
    base = tmp_path_factory.mktemp("make")
    downloads = base / "Downloads"
    build_curation_corpus(downloads)
    text = (
        default_config_toml()
        .replace("http://127.0.0.1:8002/v1", pages.base_url)
        .replace("http://127.0.0.1:8001/v1", server.base_url)
        .replace("PaddlePaddle/PaddleOCR-VL-1.8", pages.model)
        .replace("mlx-community/GLM-OCR-bf16", "stub/glm")
    )
    ports = {"generator": free_port(), "judge": free_port()}
    key = base / "keys" / "signing-key.pem"
    root = configure(base / "library", upstream=stub.base_url, ports=ports, key=key, text=text)
    cfg = load_config(root / "c2m.toml")
    assert cfg.readers["paddleocr-vl"].model == pages.model
    return Gate(root, downloads, ports["generator"], make(root, [downloads]))


def test_gate_1_one_command_takes_the_folder_to_a_verified_signed_export(gate: Gate) -> None:
    report = gate.report
    assert (report.stopped, report.exit_code) == (None, 0)
    assert report.export is not None
    assert report.verification is not None
    assert report.verification.export_id == report.export.export_id
    assert report.verification.signed_by is not None
    assert report.key is not None
    assert (report.status.documents, report.status.accepted) == (8, 8)
    assert {"duplicate", "opted_out", "sensitivity:private"} <= set(report.export.excluded)
    assert report.export.sets["sft"] > 0
    assert [step.name for step in report.steps if step.skipped] == ["questions", "judge"]


def test_gate_2_its_generator_ran_once_for_synthesize_and_vet_and_stopped_after(gate: Gate) -> None:
    log = gate.root / "logs" / "generator.log"
    assert log.read_text().count("relaying") == 1
    assert gone(gate.port)


def test_gate_3_a_rerun_does_no_work_and_leaves_the_export_unchanged(gate: Gate, stub: ChatStub) -> None:
    asked = len(stub.requests)
    again = make(gate.root, [gate.downloads])
    assert again.exit_code == 0
    assert all(stage.executed == 0 for step in again.steps if step.run for stage in step.run.stages)
    assert again.export is not None
    assert gate.report.export is not None
    assert (again.export.unchanged, again.export.export_id) == (True, gate.report.export.export_id)
    assert len(stub.requests) == asked
