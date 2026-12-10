# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mlcroissant as mlc
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from chaos_to_model.adapters.signing import generate_key
from chaos_to_model.cli.app import app
from chaos_to_model.config import WorkspaceConfig
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.synthesis import SPANS
from chaos_to_model.export import bundle
from chaos_to_model.export.bundle import UNRECORDED, ExportResult
from chaos_to_model.export.sets import CLOSED_SYSTEM, RL_INSTRUCTION
from chaos_to_model.store.arrow import table_to_rows
from chaos_to_model.store.rows import QaPairRow
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from chaos_to_model.synthesis.judge import SYSTEM
from chaos_to_model.workspace import Workspace
from tests.pipeline.helpers import executed
from tests.stub_chat import ChatStub, stub_chat
from tests.synthesis import HELD_OUT_CLUSTER, HELD_OUT_TOML, RECIPES, configure, grounded, synthesis_library

GENERATOR, CHECKER, JUDGE = "stub/model", "stub/spans", "stub/judge"
MODELS = (GENERATOR, CHECKER, JUDGE)
_ANSWER = "Answer to verify:\n"


def half(text: str, salt: str, *, of: int = 2) -> bool:
    return int(digest_of({"text": text, "salt": salt})[:2], 16) % of == 0


class Scripted:
    def __init__(self) -> None:
        self.answers: dict[str, str] = {}

    def __call__(self, request: Mapping[str, Any]) -> dict[str, Any]:
        messages = request["messages"]
        if request["model"] == CHECKER:
            answer = str(messages[-1]["content"]).split(_ANSWER, 1)[1]
            flagged = {"text": answer.split()[0], "category": "unsupported_addition", "subcategory": "claim"}
            spans = [flagged] if half(answer, "spans", of=4) else []
            return {"content": json.dumps({"hallucinated_spans": spans})}
        system, user = (str(message["content"]) for message in messages)
        if system == SYSTEM:
            supported = half(user, "judge")
            verdict = {"reason": "As scripted.", "correct": supported, "supported": supported}
            return {"content": json.dumps(verdict)}
        question = next((asked for asked in self.answers if asked in user), None)
        if question is not None and system == CLOSED_SYSTEM:
            return {"content": self.answers[question] if half(question, "closed") else "I do not know."}
        if question is not None and user.endswith(RL_INSTRUCTION):
            return {"content": self.answers[question] if half(question, "necessary") else "I do not know."}
        return grounded(request)


def configured(root: Path, stub: ChatStub) -> Workspace:
    spans = f'[spans]\nenabled = true\nbase_url = "{stub.base_url}"\nmodel = "{CHECKER}"\n'
    judge = (
        f'[judge]\nbase_url = "{stub.base_url}"\nmodel = "{JUDGE}"\nmin_labels = 4\nper_language_labels = 4\n'
        "min_negatives = 2\n"
    )
    return configure(
        root,
        stub,
        recipes=RECIPES + HELD_OUT_TOML + spans + judge,
        signing_key=root.parent / "keys" / "signing-key.pem",
    )


@pytest.fixture(scope="module")
def checked(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, ExportResult, Scripted]:
    root = tmp_path_factory.mktemp("together") / "library"
    synthesis_library(root, WorkspaceConfig(cluster=HELD_OUT_CLUSTER))
    generate_key(root.parent / "keys" / "signing-key.pem")
    script = Scripted()
    with stub_chat(script, MODELS) as stub:
        workspace = configured(root, stub)
        assert workspace.synthesize().exit_code == 0
        made = (
            "select question, short_answer from current_qa_pairs where accepted and short_answer is not null"
        )
        script.answers.update(workspace.sql(made).fetchall())
        assert executed(workspace.vet())["vet"] > 0
        assert executed(workspace.judge())["judge"] > 0
        passed = dict(workspace.sql("select pair_id, verdict.passed from current_judgments").fetchall())
        english = [pair for pair in workspace.calibration_queue() if pair.language == "en"]
        chosen = [pair for pair in english if passed[pair.id]][:2] + [
            pair for pair in english if not passed[pair.id]
        ][:2]
        assert len(chosen) == 4, "the scripted judge passes and fails English pairs"
        for pair in chosen:
            workspace.label(pair.id, supported=passed[pair.id], correct=passed[pair.id])
        result = workspace.export("research")
    return root, result, script


def pairs(workspace: Workspace) -> dict[str, dict[str, Any]]:
    found = workspace.sql("select id, language, accepted, checks from current_qa_pairs").to_arrow_table()
    return {row["id"]: row for row in found.to_pylist()}


def spans_passed(pair: Mapping[str, Any]) -> bool | None:
    return next((check["passed"] for check in pair["checks"] if check["name"] == "spans"), None)


def meta(result: ExportResult, name: str) -> list[dict[str, Any]]:
    return pq.read_table(result.path / name / "meta.parquet").to_pylist()


def test_a_pair_the_checker_fails_is_never_vetted_judged_or_exported(
    checked: tuple[Path, ExportResult, Scripted],
) -> None:
    root, result, _ = checked
    workspace = Workspace.open(root)
    found = pairs(workspace)
    failed = {pair for pair, row in found.items() if spans_passed(row) is False}
    accepted = {pair for pair, row in found.items() if row["accepted"]}
    assert failed, "the scripted checker flags some answers"
    assert accepted, "and passes others"
    assert not failed & accepted
    judged = {pair for (pair,) in workspace.sql("select pair_id from current_judgments").fetchall()}
    vetted = {pair for (pair,) in workspace.sql("select candidate_id from current_vettings").fetchall()}
    assert judged == accepted
    assert vetted <= accepted
    exported = {pair for name in result.sets for row in meta(result, name) for pair in row["qa_ids"]}
    assert exported <= accepted
    assert {found[pair]["language"] for pair in exported} == {"en", "ko"}
    assert all(spans_passed(found[pair]) for pair in exported if found[pair]["language"] == "en")
    assert all(spans_passed(found[pair]) is None for pair in exported if found[pair]["language"] == "ko"), (
        "the checker is not asked about Korean"
    )


def test_the_judge_filters_english_only_and_vetting_filters_only_rl_training(
    checked: tuple[Path, ExportResult, Scripted],
) -> None:
    root, result, _ = checked
    workspace = Workspace.open(root)
    found = pairs(workspace)
    passed = dict(workspace.sql("select pair_id, verdict.passed from current_judgments").fetchall())
    assert result.judge is not None
    assert result.judge.trusted
    assert set(result.judge.ungated) == {"ko"}
    for name in result.sets:
        for row in meta(result, name):
            english = [pair for pair in row["qa_ids"] if found[pair]["language"] == "en"]
            assert all(passed[pair] for pair in english), f"{name}: an English pair the judge failed"
    sft = meta(result, "sft")
    assert {row["necessary"] for row in sft} >= {True, False}, "sft keeps pairs vetting found unnecessary"
    training = [row for row in meta(result, "rl") if row["split"] == "train"]
    assert training
    assert not [row for row in training if row["trivial"] or row["necessary"] is False]
    held = [row for row in meta(result, "rl") if row["split"] != "train"]
    assert held, "held-out RL tasks stay whatever vetting found"


def test_decontamination_screens_the_rows_the_other_checks_left(
    checked: tuple[Path, ExportResult, Scripted],
) -> None:
    _, result, _ = checked
    report = json.loads((result.path / "decontamination.json").read_text())
    for name, screened in report["sets"].items():
        assert screened["screened"] == sum(row["split"] == "train" for row in meta(result, name)), name
    removed = {(hit["set"], hit["id"]) for hit in report["hits"]}
    for name in result.sets:
        kept = {(name, row["id"]) for row in meta(result, name) if row["split"] == "train"}
        assert not removed & kept, f"{name}: a row decontamination removed is still in the train split"


def test_the_export_says_once_what_each_check_did_verifies_and_reexports_unchanged(
    checked: tuple[Path, ExportResult, Scripted],
) -> None:
    root, result, script = checked
    manifest = json.loads((result.path / "manifest.json").read_text())
    summary = manifest["summary"]["sets"]
    assert summary["vetting"]["vetted"] > 0
    assert "decontamination" in summary
    card = " ".join((result.path / "README.md").read_text().split())
    for said in (
        "pairs were vetted by asking the generator their question again",
        "was screened (`c2m.decontaminate/1`)",
        f"in the languages it is trusted in ({JUDGE}@unpinned in en)",
        "were kept unjudged (",
    ):
        assert card.count(said) == 1, said
    found = pairs(Workspace.open(root))
    exported = {pair for name in result.sets for row in meta(result, name) for pair in row["qa_ids"]}
    read = {pair for pair in exported if spans_passed(found[pair])}
    assert card.count(f"a span checker, {CHECKER}@unpinned (Apache-2.0), read each pair's answer") == 1
    assert f"{len(read)} pairs here passed it ({len(read)} in en)" in card
    assert f"{len(exported - read)} pairs were not read by one ({len(exported - read)} in ko)" in card
    disclosed = json.loads((result.path / "disclosure.json").read_text())["synthetic_data"]
    assert disclosed["span_checker"] == {
        "checkers": {f"{CHECKER}@unpinned": "Apache-2.0"},
        "second_opinions": {},
        "checked": {"en": len(read)},
        "unchecked": {"ko": len(exported - read)},
    }
    assert summary["spans"] == disclosed["span_checker"]
    assert disclosed["judge"]["applied"] is True
    dataset = mlc.Dataset(jsonld=str(result.path / "croissant.json"))
    assert dataset.metadata.ctx.issues.errors == set()
    for kind, count in result.sets.items():
        assert len(list(dataset.records(kind))) == count
    with stub_chat(script, MODELS) as stub:
        workspace = configured(root, stub)
        assert workspace.verify_export(result.path).files == len(manifest["files"])
        again = workspace.export("research")
        assert executed(workspace.vet())["vet"] == 0
        assert executed(workspace.judge())["judge"] == 0
    assert again.unchanged
    assert again.path == result.path


def test_status_reports_every_check_of_the_same_library(checked: tuple[Path, ExportResult, Scripted]) -> None:
    root, _, _ = checked
    runner = CliRunner()
    for flag in ("--synthesis", "--vet", "--judge"):
        shown = runner.invoke(app, ["-w", str(root), "status", flag])
        assert shown.exit_code == 0, (flag, shown.output)


def test_a_checker_is_named_from_the_run_that_checked_its_pairs_or_said_to_be_unrecorded(
    checked: tuple[Path, ExportResult, Scripted],
) -> None:
    root, _, _ = checked
    spans_of = bundle._spans  # pyright: ignore[reportPrivateUsage]
    connection = connect(TableStore(root))
    accepted = connection.execute("select * from current_qa_pairs where accepted order by id")
    found = table_to_rows(accepted.to_arrow_table(), QaPairRow)
    read = [pair for pair in found if any(check.name == SPANS for check in pair.checks)]
    summary = spans_of(connection, found)
    assert summary is not None
    assert summary.checkers == {f"{CHECKER}@unpinned": "Apache-2.0"}
    last = read[0].lineage.steps[-1]
    steps = (*read[0].lineage.steps[:-1], last.model_copy(update={"run_id": "gone"}))
    lost = read[0].model_copy(update={"lineage": read[0].lineage.model_copy(update={"steps": steps})})
    unrecorded = spans_of(connection, [lost, *read[1:]])
    assert unrecorded is not None
    assert unrecorded.checkers == {f"{CHECKER}@unpinned": "Apache-2.0", UNRECORDED: UNRECORDED}
    assert spans_of(connection, [pair for pair in found if pair not in read]) is None, "none read: no summary"
