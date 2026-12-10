# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import json
import shutil
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from chaos_to_model.config import WorkspaceConfig
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.workspace import Workspace
from tests.stub_chat import stub_chat
from tests.stub_embeddings import MODEL, stub_embeddings
from tests.synthesis import RECIPES, configure, grounded, synthesis_library


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> tuple[Workspace, Path]:
    root = tmp_path_factory.mktemp("decontaminate") / "library"
    synthesis_library(root, WorkspaceConfig())
    with stub_chat(grounded) as stub:
        workspace = configure(root, stub)
        assert workspace.synthesize().exit_code == 0
        return workspace, workspace.export("research").path


def test_an_export_writes_its_screen_and_lists_it_in_the_manifest(exported: tuple[Workspace, Path]) -> None:
    workspace, path = exported
    report = json.loads((path / "decontamination.json").read_text())
    assert report["method"] == "c2m.decontaminate/1"
    assert (report["flag"], report["long"]) == (8, 13)
    for name, found in report["sets"].items():
        meta = pq.read_table(path / name / "meta.parquet").to_pylist()
        assert found["screened"] == sum(row["split"] == "train" for row in meta), name
    sft = pq.read_table(path / "sft" / "meta.parquet").to_pylist()
    assert report["targets"] == len({row["qa_ids"][0] for row in sft if row["split"] != "train"})
    manifest = json.loads((path / "manifest.json").read_text())
    assert "decontamination.json" in {file["path"] for file in manifest["files"]}
    assert manifest["summary"]["sets"]["decontamination"]["hits"] == [], "the hits live in the file"
    assert workspace.verify_export(path).files == len(manifest["files"])


def test_the_card_says_what_was_screened_and_what_was_not(exported: tuple[Workspace, Path]) -> None:
    _, path = exported
    card = " ".join((path / "README.md").read_text().split())
    assert "was screened (`c2m.decontaminate/1`) against what the proxy asks of held-out works" in card
    assert "No semantic (embedding) screen ran" in card


@pytest.fixture
def library(exported: tuple[Workspace, Path], tmp_path: Path) -> Path:
    return shutil.copytree(exported[0].root, tmp_path / "library", ignore=shutil.ignore_patterns("exports"))


def training_rows(path: Path) -> list[dict[str, Any]]:
    meta = {row["id"]: row for row in pq.read_table(path / "sft" / "meta.parquet").to_pylist()}
    rows = [json.loads(line) for line in (path / "sft" / "train.jsonl").read_text().splitlines()]
    return [row | {"meta": meta[row["id"]]} for row in rows]


def test_benchmark_files_are_targets_and_named_in_the_report(library: Path) -> None:
    with stub_chat(grounded) as stub:
        first = configure(library, stub).export("research").path
        [_, user] = (message["content"] for message in training_rows(first)[0]["prompt"])
        (library / "quiz.jsonl").write_text(json.dumps({"prompt": user}) + "\n")
        (library / "items.txt").write_text("an item no row shares\n")
        benchmarks = '[decontamination]\nbenchmarks = ["quiz.jsonl", "items.txt"]\n'
        path = configure(library, stub, recipes=RECIPES + benchmarks).export("research").path
    report = json.loads((path / "decontamination.json").read_text())
    benchmarks = [(found["name"], found["items"]) for found in report["benchmarks"]]
    assert benchmarks == [("quiz.jsonl", 1), ("items.txt", 1)]
    assert any("quiz.jsonl:1" in hit["targets"] for hit in report["hits"])
    assert len(training_rows(path)) < len(training_rows(first))
    card = " ".join((path / "README.md").read_text().split())
    assert "Public benchmark items were targets too" in card
    assert "`quiz.jsonl` (1 item)" in card


def test_a_missing_benchmark_file_stops_the_export(library: Path) -> None:
    with stub_chat(grounded) as stub:
        workspace = configure(
            library, stub, recipes=RECIPES + '[decontamination]\nbenchmarks = ["gone.jsonl"]\n'
        )
        with pytest.raises(ConfigError, match=r"benchmarks: gone\.jsonl"):
            workspace.export("research")


def test_the_semantic_pass_removes_a_reworded_copy_from_the_sft_train_split(library: Path) -> None:
    with stub_chat(grounded) as stub:
        first = configure(library, stub).export("research").path
    target = training_rows(first)[0]["meta"]
    [pair_id] = target["qa_ids"]
    question, answer = Workspace.open(library).sql(
        "select question, answer from current_qa_pairs where id = ?", [pair_id]
    ).fetchone() or ("", "")
    reworded = " ".join(sorted(f"{question}\n{answer}".split()))
    (library / "quiz.txt").write_text(reworded + "\n")
    with stub_embeddings() as embeddings, stub_chat(grounded) as stub:
        semantic = (
            '[decontamination]\nbenchmarks = ["quiz.txt"]\n\n[decontamination.embedding]\nenabled = true\n'
            f'base_url = "{embeddings.base_url}"\nmodel = "{MODEL}"\nthreshold = 0.999\n'
        )
        path = configure(library, stub, recipes=RECIPES + semantic).export("research").path
    report = json.loads((path / "decontamination.json").read_text())
    embedding = report["embedding"]
    assert embedding["method"] == "c2m.decontaminate-embedding/1"
    assert embedding["model"] == f"{MODEL}@unpinned"
    assert {hit["qa_ids"][0] for hit in embedding["hits"]} == {pair_id}
    assert all(hit["targets"] == ["quiz.txt:1"] for hit in embedding["hits"])
    assert pair_id not in {row["meta"]["qa_ids"][0] for row in training_rows(path)}
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["summary"]["sets"]["decontamination"]["embedding"]["hits"] == []
    card = " ".join((path / "README.md").read_text().split())
    assert f"were then compared by meaning (`c2m.decontaminate-embedding/1`, `{MODEL}@unpinned`)" in card


def test_an_unserved_embedding_model_stops_the_export(library: Path) -> None:
    with stub_embeddings(models=("another/model",)) as embeddings, stub_chat(grounded) as stub:
        semantic = f'[decontamination.embedding]\nenabled = true\nbase_url = "{embeddings.base_url}"\n'
        workspace = configure(library, stub, recipes=RECIPES + semantic)
        with pytest.raises(ConfigError, match="embedding model is not ready"):
            workspace.export("research")
