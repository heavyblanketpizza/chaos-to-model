# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mlcroissant as mlc
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from chaos_to_model.cli.app import app
from chaos_to_model.config import WorkspaceConfig
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.synthesis import quality
from chaos_to_model.workspace import Workspace
from tests.curation import curate
from tests.pipeline.helpers import executed
from tests.stub_chat import ChatStub, stub_chat
from tests.synthesis import RECIPES, configure, grounded, synthesis_library

SAMPLE = "[quality.label]\nmin_chars = 1\n"


def by_length(request: Mapping[str, Any]) -> dict[str, Any]:
    passage = str(request["messages"][1]["content"]).removeprefix("Passage:\n")
    return {"content": json.dumps({"reason": "by length", "score": min(5, len(passage) // 150)})}


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("quality") / "library"
    synthesis_library(root, WorkspaceConfig())
    return root


@pytest.fixture
def library(built: Path, tmp_path: Path) -> Path:
    return shutil.copytree(built, tmp_path / "library")


def with_classifier(root: Path, stub: ChatStub, name: str) -> Workspace:
    return configure(root, stub, recipes=f'[quality]\nclassifier = "{name}"\n\n{SAMPLE}')


def labelled(root: Path, stub: ChatStub) -> Workspace:
    workspace = configure(root, stub, recipes=SAMPLE)
    chunks = workspace.sql("select count(*) from current_chunks").fetchone()
    assert executed(workspace.label_quality())["quality_label"] == (chunks or (0,))[0]
    return workspace


def test_labelling_asks_each_chunk_once(library: Path) -> None:
    with stub_chat(by_length) as stub:
        workspace = labelled(library, stub)
        asked = stub.calls["stub/model"]
        assert executed(workspace.label_quality())["quality_label"] == 0, "every label is current"
        assert stub.calls["stub/model"] == asked
    [(model, current, labels, scored, spread)] = workspace.quality_labels().labellers
    assert (model, current, labels == scored) == ("stub/model@unpinned", True, True)
    assert len(spread) > 1, "the labels vary"


def test_training_needs_enough_labels_and_a_new_name(library: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with stub_chat(by_length) as stub:
        workspace = labelled(library, stub)
    with pytest.raises(ConfigError, match="20 or more"):
        workspace.train_quality("len-1")
    monkeypatch.setattr(quality, "MIN_LABELS", 3)
    record = workspace.train_quality("len-1")
    assert record.labels == record.trained_on + record.held_out
    assert record.held_out > 0, "whole documents are held out and measured on"
    assert record.metrics is not None
    assert record.metrics.labels == record.held_out
    assert (library / "objects" / "sha256" / record.weights_sha256[:2]).is_dir()
    with pytest.raises(ConfigError, match="exists"):
        workspace.train_quality("len-1")
    with pytest.raises(ConfigError, match="not a classifier name"):
        workspace.train_quality("Len 1")
    assert [found.name for found in workspace.quality_classifiers()] == ["len-1"]


def test_a_named_classifier_must_exist(library: Path) -> None:
    with stub_chat(by_length) as stub:
        workspace = with_classifier(library, stub, "missing-1")
    with pytest.raises(ConfigError, match="missing-1"):
        workspace.run()
    with pytest.raises(ConfigError, match="missing-1"):
        workspace.export("research")


def test_the_quality_stage_scores_every_chunk_and_the_export_carries_it(
    library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(quality, "MIN_LABELS", 3)
    with stub_chat(by_length) as stub:
        labelled(library, stub).train_quality("len-1")
        workspace = with_classifier(library, stub, "len-1")
    before = workspace.export("research")
    unscored = pq.read_table(before.path / "data").to_pylist()
    assert {row["quality_score"] for row in unscored} == {None}, "chunks scored by no classifier yet"
    scored = json.loads((before.path / "manifest.json").read_text())["summary"]["quality_classifier"]
    assert (scored["name"], scored["scored_rows"]) == ("len-1", 0)

    assert curate(library, workspace.config).exit_code == 0
    found = workspace.sql(
        "select classifier, count(*), min(score), max(score) from current_quality_scores group by 1"
    )
    [(classifier, chunks, low, high)] = found.fetchall()
    assert classifier == "len-1"
    assert chunks > 0
    assert 0.0 <= low <= high <= 5.0

    after = workspace.export("research")
    rows = pq.read_table(after.path / "data").to_pylist()
    assert all(row["quality_score"] is not None for row in rows if row["synthesis"] is None)
    [entry] = rows[0]["quality"]["classifiers"]
    record = workspace.quality_classifiers()[0]
    assert (entry["classifier_id"], entry["version"]) == ("len-1", record.weights_sha256[:16])
    summary = json.loads((after.path / "manifest.json").read_text())["summary"]
    assert summary["quality_classifier"]["scored_rows"] == len(rows)
    assert summary["conventions"]["export_version"] == 8
    card = " ".join((after.path / "README.md").read_text().split())
    assert "`quality_score` is the quality classifier `len-1`'s estimate" in card
    dataset = mlc.Dataset(jsonld=str(after.path / "croissant.json"))
    assert dataset.metadata.ctx.issues.errors == set()
    assert {"corpus/quality_score"} <= set(next(iter(dataset.records("corpus"))))


def labels_or_grounded(request: Mapping[str, Any]) -> dict[str, Any]:
    asked = request["messages"][0]
    if asked["role"] == "system" and asked["content"] == quality.SYSTEM:
        return by_length(request)
    return grounded(request)


QUALITY_HEADS = "select key, producer from t_heads where entity = 'quality' order by key"


def test_naming_a_classifier_keeps_every_passage_current(
    library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(quality, "MIN_LABELS", 3)
    with stub_chat(labels_or_grounded) as stub:
        assert configure(library, stub).synthesize().exit_code == 0
        labelled(library, stub).train_quality("len-1")
        workspace = configure(library, stub, recipes=f'{RECIPES}\n[quality]\nclassifier = "len-1"\n')
        heads = workspace.sql(QUALITY_HEADS).fetchall()
        [(passages,)] = workspace.sql("select count(*) from current_contexts").fetchall()
        assert passages > 0

        counts = executed(curate(library, workspace.config))
        assert (counts["quality"], counts["quality_score"] > 0) == (0, True), "the signals stay as they were"
        assert workspace.sql(QUALITY_HEADS).fetchall() == heads
        assert workspace.sql("select count(*) from current_contexts").fetchall() == [(passages,)]
        asked = len(stub.requests)
        assert executed(workspace.synthesize()) == {"contexts": 0, "synthesize": 0}
        assert len(stub.requests) == asked, "no passage was cut again, so nothing was asked again"
    [(scored,)] = workspace.sql(
        "select count(*) from current_quality_scores where classifier = 'len-1'"
    ).fetchall()
    [(chunks,)] = workspace.sql("select count(*) from current_chunks").fetchall()
    assert scored == chunks


def test_the_quality_commands(library: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(quality, "MIN_LABELS", 3)
    runner = CliRunner()
    with stub_chat(by_length) as stub:
        configure(library, stub, recipes=SAMPLE)
        listed = runner.invoke(app, ["-w", str(library), "quality", "classifiers"])
        labelled = runner.invoke(app, ["-w", str(library), "quality", "label", "--limit", "4"])
    assert "No quality classifier is stored" in listed.output
    assert labelled.exit_code == 0, labelled.output
    assert "stub/model@unpinned" in labelled.output
    with stub_chat(by_length) as stub:
        configure(library, stub, recipes=SAMPLE)
        assert runner.invoke(app, ["-w", str(library), "quality", "label"]).exit_code == 0
    trained = runner.invoke(app, ["-w", str(library), "quality", "train", "len-1"])
    assert trained.exit_code == 0, trained.output
    assert 'Set [quality] classifier = "len-1"' in trained.output
    again = runner.invoke(app, ["-w", str(library), "quality", "train", "len-1"])
    assert again.exit_code == 2, "a name is never reused"
    listed = runner.invoke(app, ["-w", str(library), "quality", "classifiers"])
    assert "len-1" in listed.output
    assert "held out" in listed.output
