import json
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from chaos_to_model.adapters.signing import generate_key
from chaos_to_model.config import WorkspaceConfig
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.export.bundle import ExportResult
from chaos_to_model.proxy import Proxy
from chaos_to_model.workspace import Workspace
from tests.pipeline.helpers import executed
from tests.pipeline.test_proxy import Stub
from tests.stub_chat import ChatStub, stub_chat
from tests.synthesis import HELD_OUT_CLUSTER, HELD_OUT_TOML, RECIPES, configure, grounded, synthesis_library
from tests.typed import parquet_rows, sql_relation

GENERATOR, WRITER = "stub/model", "stub/writer"
RESEARCH = """
[exports.research]
rights = ["public-domain", "open-license", "licensed", "unknown"]
sensitivity = ["public", "personal"]
recipes = ["qa"]
"""
QUESTIONS = """
[exports.research.questions]
writer = "judge"
samples = 3
"""


def answering(request: Mapping[str, Any]) -> dict[str, Any]:
    reply = grounded(request)
    content = str(reply.get("content", ""))
    if request.get("model") == WRITER and content.startswith("{") and '"question"' in content:
        parsed = json.loads(content)
        parsed["question"] = f"({parsed['question']})"
        return {"content": json.dumps(parsed, ensure_ascii=False)}
    return reply


def configured(root: Path, stub: ChatStub, profiles: str, key: Path) -> Workspace:
    judge = f'[judge]\nbase_url = "{stub.base_url}"\nmodel = "{WRITER}"\n'
    recipes = RECIPES.split("[recipes.rephrase]")[0]
    return configure(root, stub, recipes=recipes + HELD_OUT_TOML + judge + profiles, signing_key=key)


def alt_pairs(workspace: Workspace, recipe: str = "questions.research") -> list[dict[str, Any]]:
    query = (
        "select p.id, p.doc_sha256, p.generator_model, p.accepted, p.short_answer, w.split, w.work_id "
        "from current_qa_pairs p join current_works w using (doc_sha256) where p.recipe = ?"
    )
    return sql_relation(workspace, query, [recipe]).to_arrow_table().to_pylist()


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def meta(path: Path) -> list[dict[str, Any]]:
    return parquet_rows(path)


@dataclass(frozen=True)
class Written:
    root: Path
    key: Path
    before: ExportResult
    after: ExportResult
    calls: dict[str, int]


@pytest.fixture(scope="module")
def written(tmp_path_factory: pytest.TempPathFactory) -> Written:
    root = tmp_path_factory.mktemp("questions") / "library"
    synthesis_library(root, WorkspaceConfig(cluster=HELD_OUT_CLUSTER))
    key = root.parent / "keys" / "signing-key.pem"
    generate_key(key)
    with stub_chat(answering, (GENERATOR, WRITER)) as stub:
        workspace = configured(root, stub, RESEARCH, key)
        assert workspace.synthesize().exit_code == 0
        before = workspace.export("research")
        workspace = configured(root, stub, RESEARCH + QUESTIONS, key)
        asked = len(stub.requests)
        report = workspace.questions()
        assert report.exit_code == 0, report
        calls = {
            model: sum(request.get("model") == model for request in stub.requests[asked:])
            for model in (GENERATOR, WRITER)
        }
        after = workspace.export("research")
    return Written(root, key, before, after, calls)


def test_the_writer_asks_every_passage_of_the_held_out_works_and_nothing_else(written: Written) -> None:
    workspace = Workspace.open(written.root)
    found = alt_pairs(workspace)
    assert found
    assert {pair["split"] for pair in found} <= {"validation", "test"}
    assert {pair["generator_model"] for pair in found} == {WRITER}
    [(held,)] = sql_relation(
        workspace,
        "select count(*) from current_contexts c join current_works w using (doc_sha256) "
        "where c.profile = 'research' and w.split in ('validation', 'test')",
    ).fetchall()
    assert len(found) == 3 * held, "three questions a passage, every held-out passage"
    assert written.calls == {GENERATOR: 0, WRITER: len(found)}, "the generator is not asked"


def test_synthesize_and_the_writer_leave_each_others_pairs_current(written: Written) -> None:
    with stub_chat(answering, (GENERATOR, WRITER)) as stub:
        workspace = configured(written.root, stub, RESEARCH + QUESTIONS, written.key)
        before = alt_pairs(workspace)
        own = sql_relation(workspace, "select count(*) from current_qa_pairs where recipe = 'qa'").fetchone()
        assert executed(workspace.synthesize()) == {"contexts": 0, "synthesize": 0}
        assert executed(workspace.questions()) == {"contexts": 0, "questions": 0}
        assert (
            sql_relation(workspace, "select count(*) from current_qa_pairs where recipe = 'qa'").fetchone()
            == own
        )
        assert alt_pairs(workspace) == before
        assert not stub.requests


def test_c2m_questions_needs_only_the_writer_served(written: Written, tmp_path: Path) -> None:
    root = Path(shutil.copytree(written.root, tmp_path / "library"))
    more = RESEARCH + QUESTIONS.replace("samples = 3", "samples = 4") + "\n[vet]\nmax_tokens = 77\n"
    with stub_chat(answering, (WRITER,)) as stub:
        workspace = configured(root, stub, more, written.key)
        assert executed(workspace.questions())["questions"] > 0
        assert executed(workspace.synthesize())["synthesize"] == 0, "nothing to synthesize needs no generator"
        with pytest.raises(ConfigError, match="generator is not ready"):
            workspace.vet()


def test_vet_leaves_the_writers_pairs_alone(written: Written) -> None:
    with stub_chat(answering, (GENERATOR, WRITER)) as stub:
        workspace = configured(written.root, stub, RESEARCH + QUESTIONS, written.key)
        assert executed(workspace.vet())["vet"] > 0
        alt = {pair["id"] for pair in alt_pairs(workspace)}
        vetted = {
            pair
            for (pair,) in sql_relation(workspace, "select candidate_id from current_vettings").fetchall()
        }
        assert vetted
        assert not alt & vetted


def test_c2m_questions_without_a_writer_says_how_to_name_one(written: Written) -> None:
    with stub_chat(answering, (GENERATOR, WRITER)) as stub:
        workspace = configured(written.root, stub, RESEARCH, written.key)
        with pytest.raises(ConfigError, match=r"\[exports.<profile>.questions\]"):
            workspace.questions()


def test_the_writers_pairs_are_questions_beside_the_sets_never_rows_to_train_on(written: Written) -> None:
    path = written.after.path
    tasks, sidecar = lines(path / "questions" / "rl.jsonl"), meta(path / "questions" / "meta.parquet")
    assert tasks
    assert [row["id"] for row in tasks] == [row["id"] for row in sidecar]
    assert {row["source"] for row in sidecar} == {"alt"}
    assert {row["split"] for row in sidecar} <= {"validation", "test"}
    assert all("Question: (" in row["prompt"][1]["content"] for row in tasks), "the writer's own questions"
    alt = {pair["id"] for pair in alt_pairs(Workspace.open(written.root))}
    for name in written.after.sets:
        found = meta(path / name / "meta.parquet")
        assert {row["source"] for row in found} == {"own"}, name
        assert not alt & {pair for row in found for pair in row["qa_ids"]}, f"{name} holds a writer's pair"
    variants = meta(path / "variants" / "meta.parquet")
    varied = {row["of"] for row in lines(path / "variants" / "rl.jsonl")}
    assert varied & {row["id"] for row in tasks}, "the writer's tasks get variants too"
    assert {row["source"] for row in variants} == {"own", "alt"}
    summary = json.loads((path / "manifest.json").read_text())["summary"]["sets"]
    assert sum(summary["alt_questions"].get(split, 0) for split in ("validation", "test")) == len(tasks)
    assert {file["path"] for file in summary["alt"]} == {"questions/rl.jsonl", "questions/meta.parquet"}
    assert "`questions/rl.jsonl` holds RL tasks a second question writer" in (path / "README.md").read_text()


def test_the_generators_rows_stay_as_they_were_but_for_screening_against_more_answers(
    written: Written,
) -> None:
    before, after = written.before.path, written.after.path
    for name in written.before.sets:
        kept = {row["id"] for row in meta(before / name / "meta.parquet") if row["split"] != "train"}
        now = {row["id"] for row in meta(after / name / "meta.parquet") if row["split"] != "train"}
        assert kept == now, f"{name}: the held-out rows are the same"
        trained = {row["id"] for row in meta(after / name / "meta.parquet") if row["split"] == "train"}
        assert trained <= {row["id"] for row in meta(before / name / "meta.parquet")}, name
    targets = [json.loads((path / "decontamination.json").read_text())["targets"] for path in (before, after)]
    assert targets[1] > targets[0], "the writer's held-out pairs are targets too"


def test_the_proxy_asks_the_writers_held_out_questions_and_scores_each_source(written: Written) -> None:
    path = written.after.path
    tasks = [
        row
        for name in ("valid", "test", "train")
        if (path / "rl" / f"{name}.jsonl").exists()
        for row in lines(path / "rl" / f"{name}.jsonl")
    ]
    alt = lines(path / "questions" / "rl.jsonl")
    answers = {row["prompt"][1]["content"]: row["answer"] for row in (*tasks, *alt)}
    workspace = Workspace.open(written.root)
    run = Proxy(written.root, workspace.config, Stub("questions", answers)).run(path).run
    opened = [question for question in run.questions if question.variant == "open"]
    assert {q.row_id for q in opened if q.source == "alt"} == {row["id"] for row in alt}
    assert {q.source for q in run.questions if q.variant != "open"} == {"own", "alt"}
    assert set(run.sources) == {"own", "alt"}
    assert run.sources["alt"]["exact"].mean == 1.0
    assert {file.path for file in run.sets} >= {"questions/rl.jsonl", "questions/meta.parquet"}


@dataclass(frozen=True)
class Controlled:
    root: Path
    control: str
    doc: str
    research: ExportResult
    exported: ExportResult


@pytest.fixture(scope="module")
def controlled(tmp_path_factory: pytest.TempPathFactory) -> Controlled:
    root = tmp_path_factory.mktemp("control") / "library"
    names = synthesis_library(root, WorkspaceConfig(cluster=HELD_OUT_CLUSTER))
    key = root.parent / "keys" / "signing-key.pem"
    generate_key(key)
    doc = names["essay"]
    with stub_chat(answering, (GENERATOR, WRITER)) as stub:
        workspace = configured(root, stub, RESEARCH, key)
        [(work,)] = sql_relation(
            workspace, "select work_id from current_works where doc_sha256 = ?", [doc]
        ).fetchall()
        control = f"""
[exports.control]
control_work = "{work}"
rights = ["public-domain", "open-license", "licensed", "unknown"]
sensitivity = ["public", "personal"]

[exports.control.questions]
writer = "judge"
samples = 2
"""
        workspace = configured(root, stub, RESEARCH + QUESTIONS + control, key)
        assert workspace.synthesize().exit_code == 0
        assert workspace.questions().exit_code == 0
        research, exported = workspace.export("research"), workspace.export("control")
    return Controlled(root, work, doc, research, exported)


def test_nothing_is_synthesized_from_a_control_work(controlled: Controlled) -> None:
    workspace = Workspace.open(controlled.root)
    made = sql_relation(
        workspace,
        "select count(*) from current_qa_pairs where doc_sha256 = ? and recipe not like 'questions.%'",
        [controlled.doc],
    ).fetchone()
    texts = sql_relation(
        workspace,
        "select count(*) from current_synthetic_texts where doc_sha256 = ?",
        [controlled.doc],
    ).fetchone()
    assert (made, texts) == ((0,), (0,))
    assert sql_relation(
        workspace, "select count(*) from current_qa_pairs where recipe = 'qa'"
    ).fetchone() != (0,)


def test_only_the_control_profiles_writer_asks_of_its_work_whatever_its_split(controlled: Controlled) -> None:
    workspace = Workspace.open(controlled.root)
    control = alt_pairs(workspace, "questions.control")
    assert control
    assert {pair["work_id"] for pair in control} == {controlled.control}
    assert controlled.control not in {pair["work_id"] for pair in alt_pairs(workspace)}


def test_a_control_export_holds_its_works_questions_alone(controlled: Controlled) -> None:
    path, result = controlled.exported.path, controlled.exported
    assert not list((path / "data").glob("*.parquet")), "no corpus rows"
    assert result.sets == {}, "no fine-tuning set"
    sidecar = meta(path / "questions" / "meta.parquet")
    assert sidecar
    assert {tuple(row["work_ids"]) for row in sidecar} == {(controlled.control,)}
    assert {row["source"] for row in sidecar} == {"alt"}
    summary = json.loads((path / "manifest.json").read_text())["summary"]
    assert [document["doc_sha256"] for document in summary["documents"]] == [controlled.doc]
    assert summary["excluded"]["not_control"] >= 1
    assert f"control work `{controlled.control}`" in (path / "README.md").read_text()


def test_other_profiles_still_export_a_control_works_text_but_none_of_its_questions(
    controlled: Controlled,
) -> None:
    path = controlled.research.path
    rows = [row for shard in sorted((path / "data").glob("*.parquet")) for row in meta(shard)]
    essay = [row for row in rows if row["doc_sha256"] == controlled.doc]
    assert essay
    assert all(row["synthesis"] is None for row in essay)
    for found in (meta(path / name / "meta.parquet") for name in controlled.research.sets):
        assert controlled.doc not in {doc for row in found for doc in row["doc_sha256s"]}
    if (path / "questions").exists():
        alt = meta(path / "questions" / "meta.parquet")
        assert controlled.doc not in {doc for row in alt for doc in row["doc_sha256s"]}
