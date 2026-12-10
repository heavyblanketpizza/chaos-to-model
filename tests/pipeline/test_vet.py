# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import json
import shutil
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from chaos_to_model.cli.app import app
from chaos_to_model.config import WorkspaceConfig
from chaos_to_model.core.digest import digest_of
from chaos_to_model.export.sets import CLOSED_SYSTEM, RL_INSTRUCTION
from chaos_to_model.workspace import Workspace
from tests.pipeline.helpers import executed
from tests.stub_chat import stub_chat
from tests.synthesis import RECIPES, configure, grounded, synthesis_library

type Responder = Callable[[Mapping[str, Any]], dict[str, Any]]


def chosen(question: str, salt: str) -> bool:
    return int(digest_of({"question": question, "salt": salt})[:2], 16) % 2 == 0


def scripted(answers: Mapping[str, str]) -> Responder:
    def respond(request: Mapping[str, Any]) -> dict[str, Any]:
        system, user = (str(message["content"]) for message in request["messages"])
        question = next((asked for asked in answers if asked in user), None)
        if question is None:
            return grounded(request)
        if system == CLOSED_SYSTEM:
            check = "answerable_without"
        elif user.endswith(RL_INSTRUCTION):
            check = "necessary"
        else:
            return grounded(request)
        return {"content": answers[question] if chosen(question, check) else "I do not know."}

    return respond


@pytest.fixture(scope="module")
def synthesized(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("vet") / "library"
    synthesis_library(root, WorkspaceConfig())
    with stub_chat(grounded) as stub:
        assert configure(root, stub).synthesize().exit_code == 0
    return root


@pytest.fixture
def library(synthesized: Path, tmp_path: Path) -> Path:
    return shutil.copytree(synthesized, tmp_path / "library")


def short_answers(workspace: Workspace) -> dict[str, str]:
    found = workspace.sql(
        "select question, short_answer from current_qa_pairs where accepted and short_answer is not null"
    )
    return dict(found.fetchall())


def test_vet_asks_each_check_once_and_an_export_keeps_failed_pairs_out_of_rl_training(library: Path) -> None:
    workspace = Workspace.open(library)
    answers = short_answers(workspace)
    titled = workspace.sql(
        "select count(*) from current_qa_pairs p join document_metadata m using (doc_sha256) "
        "where p.accepted and p.short_answer is not null and m.title is not null"
    ).fetchone()
    with stub_chat(scripted(answers)) as stub:
        workspace = configure(library, stub, recipes=RECIPES)
        before = workspace.export("research")
        ran = executed(workspace.vet())
        assert ran["vet"] == len(answers) + (titled or (0,))[0]
        assert executed(workspace.vet())["vet"] == 0, "every verdict is current"
        report = workspace.vet_report()
        after = workspace.export("research")
    assert report.checks["necessary"][0] == len(answers)
    expected = sum(chosen(question, "necessary") for question in answers)
    assert report.failed("necessary") == expected
    meta = pq.read_table(after.path / "sft" / "meta.parquet").to_pylist()
    assert {row["necessary"] for row in meta if row["variant"] == "answer"} >= {True, False}
    rl = pq.read_table(after.path / "rl" / "meta.parquet").to_pylist()
    withheld = [
        row for row in rl if row["split"] == "train" and (row["trivial"] or row["necessary"] is False)
    ]
    assert not withheld, "no training RL task from a trivial or unnecessary pair"
    assert after.sets["rl"] < before.sets["rl"]
    assert after.sets["sft"] == before.sets["sft"], "sft keeps every pair"
    card = " ".join((after.path / "README.md").read_text().split())
    assert "pairs were vetted by asking the generator their question again" in card
    tally = json.loads((after.path / "manifest.json").read_text())["summary"]["sets"]["vetting"]
    assert tally.get("rl_trivial", 0) + tally.get("rl_unnecessary", 0) > 0
    assert tally["vetted"] > 0
    assert "No pair was vetted" in " ".join((before.path / "README.md").read_text().split())


def test_vet_and_status_show_what_each_check_found(library: Path) -> None:
    runner = CliRunner()
    answers = short_answers(Workspace.open(library))
    with stub_chat(scripted(answers)) as stub:
        configure(library, stub, recipes=RECIPES)
        vetted = runner.invoke(app, ["-w", str(library), "vet"])
    assert vetted.exit_code == 0, vetted.output
    shown = runner.invoke(app, ["-w", str(library), "status", "--vet"])
    assert shown.exit_code == 0, shown.output
    output = " ".join(shown.output.split())
    assert "answerable_without" in output
    assert "evidence not needed" in output


def test_vet_without_a_generator_is_a_usage_error(library: Path) -> None:
    (library / "c2m.toml").write_text('[generator]\nbase_url = "http://127.0.0.1:9/v1"\n')
    shown = CliRunner().invoke(app, ["-w", str(library), "vet"])
    assert shown.exit_code == 2
    output = " ".join(shown.output.split())
    assert "the generator is not ready" in output
    assert "uncomment serve in c2m.toml" in output
    assert "fix [generator] in c2m.toml" in output
    assert ("mlx_lm.server" if sys.platform == "darwin" else "scripts.serve_model") in output
    assert Workspace.open(library).vet_report().checks == {}


def test_vet_whose_serve_command_is_missing_says_so(library: Path) -> None:
    config = '[generator]\nbase_url = "http://127.0.0.1:9/v1"\nserve = ["no-such-command-c2m"]\n'
    (library / "c2m.toml").write_text(config)
    shown = CliRunner().invoke(app, ["-w", str(library), "vet"])
    assert shown.exit_code == 2
    assert "its serve command 'no-such-command-c2m' is not found" in " ".join(shown.output.split())


def test_a_corrected_title_asks_answerable_without_again_and_nothing_else(library: Path) -> None:
    workspace = Workspace.open(library)
    answers = short_answers(workspace)
    with stub_chat(scripted(answers)) as stub:
        workspace = configure(library, stub, recipes=RECIPES)
        workspace.vet()
        doc, pairs = workspace.sql(
            "select p.doc_sha256, count(*) from current_qa_pairs p "
            "join document_metadata m using (doc_sha256) "
            "where p.accepted and p.short_answer is not null and m.title is not null "
            "group by 1 order by 1 limit 1"
        ).fetchone() or ("", 0)
        workspace.set_metadata(doc, title="A Corrected Title", note="checked by a test", write=False)
        asked = stub.calls["stub/model"]
        assert executed(workspace.vet())["vet"] == pairs
        assert stub.calls["stub/model"] == asked + pairs
    closed = [
        request for request in stub.requests[asked:] if request["messages"][0]["content"] == CLOSED_SYSTEM
    ]
    assert closed
    assert all("Work: A Corrected Title" in request["messages"][1]["content"] for request in closed)


def test_vet_asks_the_bulk_generator(library: Path) -> None:
    with stub_chat(lambda _: {"content": "I do not know."}, models=["stub/model", "stub/bulk"]) as stub:
        table = f'[generators.bulk]\nbase_url = "{stub.base_url}"\nmodel = "stub/bulk"\n'
        configure(library, stub, recipes=table + RECIPES)
        assert Workspace.open(library).vet().exit_code == 0
        assert set(stub.calls) == {"stub/bulk"}
