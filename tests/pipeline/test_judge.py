import json
import re
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from chaos_to_model.adapters.signing import generate_key
from chaos_to_model.cli.app import app
from chaos_to_model.config import WorkspaceConfig
from chaos_to_model.core.digest import sha256_file
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.export.bundle import ExportResult
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from chaos_to_model.synthesis.judge import SYSTEM, unlabelled
from chaos_to_model.workspace import Workspace
from tests.pipeline.helpers import executed
from tests.stub_chat import ChatStub, stub_chat
from tests.synthesis import RECIPES, configure, grounded, passage_of, synthesis_library
from tests.typed import maybe_dict, parquet_rows, sql_relation

GENERATOR, JUDGE, OTHER = "stub/model", "stub/judge", "stub/other-judge"
UNJUDGED = """
[exports.research]
rights = ["public-domain", "open-license", "licensed", "unknown"]
sensitivity = ["public", "personal"]

[exports.unjudged]
rights = ["public-domain", "open-license", "licensed", "unknown"]
sensitivity = ["public", "personal"]
recipes = ["qa", "rephrase", "entigraph"]
judge = false
"""
MODELS = (GENERATOR, JUDGE, OTHER)


def respond(request: Mapping[str, Any]) -> dict[str, Any]:
    system, user = (str(message["content"]) for message in request["messages"])
    if system != SYSTEM:
        return grounded(request)
    supported = len(user) % 2 == 0
    verdict = {"reason": "As scripted.", "correct": supported or len(user) % 3 == 0, "supported": supported}
    return {"content": json.dumps(verdict)}


def wavering(request: Mapping[str, Any]) -> dict[str, Any]:
    reply = respond(request)
    if request["messages"][0]["content"] == SYSTEM and request["temperature"] > 0:
        verdict = json.loads(reply["content"])
        verdict = {"reason": "Sampled.", "correct": True, "supported": not verdict["supported"]}
        reply = {"content": json.dumps(verdict)}
    return reply


def configured(root: Path, stub: ChatStub, *, judge: str = JUDGE) -> Workspace:
    table = (
        f'[judge]\nbase_url = "{stub.base_url}"\nmodel = "{judge}"\nmin_labels = 4\nper_language_labels = 4\n'
        "min_negatives = 2\n"
    )
    return configure(
        root, stub, recipes=RECIPES + table, signing_key=root.parent / "keys" / "signing-key.pem"
    )


@pytest.fixture(scope="module")
def synthesized(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("judge") / "library"
    synthesis_library(root, WorkspaceConfig())
    generate_key(root.parent / "keys" / "signing-key.pem")
    with stub_chat(respond, MODELS) as stub:
        assert configured(root, stub).synthesize().exit_code == 0
    return root


@pytest.fixture
def library(synthesized: Path, tmp_path: Path) -> Path:
    return shutil.copytree(synthesized.parent, tmp_path / "copy") / "library"


def verdicts(workspace: Workspace) -> dict[str, bool]:
    return dict(sql_relation(workspace, "select pair_id, verdict.passed from current_judgments").fetchall())


def correct(workspace: Workspace) -> dict[str, bool]:
    return dict(sql_relation(workspace, "select pair_id, correct.passed from current_judgments").fetchall())


def set_files(result: ExportResult) -> dict[str, str]:
    return {
        path.relative_to(result.path).as_posix(): sha256_file(path)
        for name in result.sets
        for path in sorted((result.path / name).iterdir())
    }


def test_the_judge_grades_each_accepted_pair_once_and_a_new_judge_grades_them_again(library: Path) -> None:
    with stub_chat(respond, MODELS) as stub:
        workspace = configured(library, stub)
        accepted = {
            pair
            for (pair,) in sql_relation(
                workspace, "select id from current_qa_pairs where accepted"
            ).fetchall()
        }
        asked = 2 * len(accepted)
        assert executed(workspace.judge())["judge"] == len(accepted)
        assert stub.calls[JUDGE] == asked
        stored = sql_relation(
            workspace, "select count(*) from t_generations where model = 'stub/judge@unpinned'"
        )
        assert stored.fetchone() == (asked,), "a request asked twice in a unit is stored once"
        found = verdicts(workspace)
        assert set(found) == accepted
        assert set(found.values()) == {True, False}
        assert executed(workspace.judge())["judge"] == 0
        assert stub.calls[JUDGE] == asked
        other = configured(library, stub, judge=OTHER)
        assert executed(other.judge())["judge"] == len(accepted)
        assert stub.calls[OTHER] == asked
        report = other.judge_report()
        assert (report.judged, report.pairs, len(report.agreements)) == (len(accepted), len(accepted), 1)


def test_an_export_applies_a_judge_only_in_the_languages_it_agrees_with_your_labels(library: Path) -> None:
    with stub_chat(respond, MODELS) as stub:
        workspace = configured(library, stub)
        before = workspace.export("research")
        assert ((before.judge.judges, before.judge.trusted) if before.judge is not None else None) == ((), ())
        workspace.judge()
        found, right = verdicts(workspace), correct(workspace)
        english = [pair for pair in workspace.calibration_queue() if pair.language == "en"]
        chosen = [pair for pair in english if found[pair.id]][:2] + [
            pair for pair in english if not right[pair.id]
        ][:2]
        assert len(chosen) == 4, "the scripted judge passes and fails both"
        for pair in chosen:
            workspace.label(pair.id, supported=not found[pair.id], correct=not right[pair.id])
        untrusted = workspace.export("research")
        assert untrusted.judge is not None
        assert not untrusted.judge.trusted
        assert set_files(untrusted) == set_files(before)
        for pair in chosen:
            workspace.label(pair.id, supported=found[pair.id], correct=not right[pair.id])
        half = workspace.export("research")
        assert half.judge is not None
        assert not half.judge.trusted
        for pair in chosen:
            workspace.label(pair.id, supported=found[pair.id], correct=right[pair.id])
        trusted = workspace.export("research")
    assert trusted.judge is not None
    assert trusted.judge.trusted
    assert trusted.judge.trusted_languages == {trusted.judge.trusted[0]: ("en",)}
    assert trusted.unjudged == 0
    languages = dict(
        sql_relation(Workspace.open(library), "select id, language from current_qa_pairs").fetchall()
    )
    meta = parquet_rows(trusted.path / "sft" / "meta.parquet")
    judged = [row for row in meta if languages[row["qa_ids"][0]] == "en"]
    kept = [row for row in meta if languages[row["qa_ids"][0]] == "ko"]
    assert judged, "English pairs reach the sets"
    assert kept, "and Korean ones, unjudged"
    assert all("supported" in row["checks"] for row in judged)
    assert all(found[pair] for row in judged for pair in row["qa_ids"])
    assert not any("supported" in row["checks"] for row in kept)
    assert set(trusted.judge.ungated) == {"ko"}, "no judge is trusted in Korean: 0 labels of 4"
    assert trusted.sets["sft"] < untrusted.sets["sft"]
    card = " ".join((trusted.path / "README.md").read_text().split())
    assert (
        f"{JUDGE}@unpinned (Apache-2.0), at Cohen's kappa 1.00 against 4 human labels of support and 1.00 "
        "against 4 of correctness"
    ) in card
    assert f"in the languages it is trusted in ({JUDGE}@unpinned in en)" in card
    assert "were kept unjudged (" in card
    assert "| pairs_unsupported |" in card
    disclosed = json.loads((trusted.path / "disclosure.json").read_text())["synthetic_data"]["judge"]
    assert disclosed["applied"] is True
    assert disclosed["judges"][0]["trusted_languages"] == ["en"]
    assert disclosed["judges"][0]["languages"]["en"]["kappa"] == 1.0
    assert set(disclosed["unjudged_by_language"]) == {"ko"}
    config = library / "c2m.toml"
    config.write_text(config.read_text() + UNJUDGED)
    unjudged = Workspace.open(library).export("unjudged")
    assert unjudged.judge is None, "a profile that applies no judge reads no verdict, trusted or not"
    assert (unjudged.sets, applies_no_judge(unjudged.path)) == (before.sets, True)


def applies_no_judge(export: Path) -> bool:
    card = " ".join((export / "README.md").read_text().split())
    disclosed = json.loads((export / "disclosure.json").read_text())["synthetic_data"]
    return (
        "The 'unjudged' profile applies no judge: no model's verdict filtered its question-answer pairs"
        in card
        and "No model judged the rows" not in card
        and disclosed["verification"] == "deterministic checks only; the profile applies no judge"
    )


def test_a_verdict_its_votes_disagree_on_is_split_and_keeps_each_vote(library: Path) -> None:
    with stub_chat(wavering, MODELS) as stub:
        workspace = configured(library, stub)
        workspace.judge()
        report = workspace.judge_report()
    assert report.split == report.judged == report.pairs
    rows = sql_relation(workspace, "select verdict.passed, votes from current_judgments").fetchall()
    for passed, votes in rows:
        assert [vote["passed"] for vote in votes] == [passed, passed, not passed]
    shown = CliRunner().invoke(app, ["-w", str(library), "status", "--judge"])
    assert f"({report.passed:,} supported, {report.split:,} split)" in " ".join(shown.output.split())


def test_a_judge_that_is_the_generator_is_named_by_its_table(library: Path) -> None:
    runner = CliRunner()
    with stub_chat(respond, MODELS) as stub:
        configured(library, stub, judge=GENERATOR)
        shown = runner.invoke(app, ["-w", str(library), "status", "--judge"])
    assert shown.exit_code == 0, shown.output
    assert "([judge] model in c2m.toml)" in " ".join(shown.output.split())


def test_calibrate_saves_each_answer_and_never_asks_again_what_you_could_not_tell(library: Path) -> None:
    runner = CliRunner()
    with stub_chat(respond, MODELS) as stub:
        configured(library, stub)
        config = library / "c2m.toml"
        config.write_text(config.read_text().replace("per_language_labels = 4", "per_language_labels = 2"))
        judged = runner.invoke(app, ["-w", str(library), "judge"])
    assert judged.exit_code == 0, judged.output
    assert "pairs judged" in judged.output
    workspace = Workspace.open(library)
    queue = workspace.calibration_queue()
    first, second = queue[:2]
    assert [pair.language for pair in queue[:4]] == ["en", "ko", "en", "ko"], "languages take turns"
    third = queue[2]
    labelled = runner.invoke(app, ["-w", str(library), "calibrate"], input="y\ny\nn\ns\ns\nq\n")
    assert labelled.exit_code == 0, labelled.output
    assert first.question in labelled.output
    assert labelled.output.count("Supported?") == 2
    found = sql_relation(workspace, "select pair_id, supported, correct from current_labels").fetchall()
    labels = {pair: (supported, right) for pair, supported, right in found}
    assert labels == {first.id: (True, True), second.id: (False, False), third.id: (None, None)}
    assert {first.id, second.id, third.id}.isdisjoint(pair.id for pair in workspace.calibration_queue())
    shown = " ".join(runner.invoke(app, ["-w", str(library), "status", "--judge"]).output.split())
    assert "labels 2 (1 can't tell): en 1, ko 1" in shown
    assert "correctness labels 2" in shown


def test_a_judge_of_the_generators_family_is_flagged_and_measured_on_that_familys_pairs(
    library: Path,
) -> None:
    with stub_chat(respond, MODELS) as stub:
        configured(library, stub)
        workspace = Workspace.open(library)
        workspace.judge()
        found = verdicts(workspace)
        for pair in workspace.calibration_queue()[:4]:
            workspace.label(pair.id, supported=found[pair.id], correct=found[pair.id])
        config = library / "c2m.toml"
        config.write_text(config.read_text().replace("[judge]\n", '[judge]\nfamily = "stubs"\n'))
        config.write_text(config.read_text().replace("[generator]\n", '[generator]\nfamily = "stubs"\n'))
        report = Workspace.open(library).judge_report()
        shown = CliRunner().invoke(app, ["-w", str(library), "status", "--judge"])
    assert report.same_family == "stubs"
    assert not report.same_model
    assert set(report.families[report.judge_id]) == {GENERATOR}, "a family no name says is its model's own"
    assert report.families[report.judge_id][GENERATOR].labels == 4
    output = " ".join(shown.output.split())
    assert "The judge is of the generator's family (stubs)" in output
    assert "agreement by the generator's family" in output


_FIRST_NUMBER = re.compile(r"\d+")


def two_quotes(request: Mapping[str, Any]) -> dict[str, Any]:
    reply = respond(request)
    if request["messages"][0]["content"] == SYSTEM:
        return reply
    passage, _ = passage_of(request)
    try:
        found = json.loads(reply["content"])
    except json.JSONDecodeError:
        return reply
    parsed = maybe_dict(found)
    if parsed is None or "evidence" not in parsed:
        return reply
    sentences = re.split(r"(?<=[.!?])\s+", passage.replace("\n\n", " "))
    [quote] = parsed["evidence"]
    if quote in sentences and (after := sentences.index(quote) + 1) < len(sentences):
        parsed["evidence"] = [quote, sentences[after]]
    return {"content": json.dumps(parsed, ensure_ascii=False)}


def leaning(request: Mapping[str, Any]) -> dict[str, Any]:
    reply = two_quotes(request)
    system, user = (str(message["content"]) for message in request["messages"])
    if system != SYSTEM:
        return reply
    lines = user.split("Evidence:\n", 1)[1].split("\n\nAnswer:", 1)[0].splitlines()
    numbers = [int(match.group()) for line in lines if (match := _FIRST_NUMBER.search(line[3:]))]
    passed = bool(numbers) and min(numbers) % 2 == 0 and numbers == sorted(numbers)
    return {"content": json.dumps({"reason": "Leaning.", "correct": passed, "supported": passed})}


def test_a_judge_leaning_towards_the_evidences_own_order_is_not_trusted(tmp_path: Path) -> None:
    root = tmp_path / "library"
    synthesis_library(root, WorkspaceConfig())
    with stub_chat(leaning, MODELS) as stub:
        workspace = configured(root, stub)
        assert workspace.synthesize().exit_code == 0
        workspace.judge()
        found = verdicts(workspace)
        english = [pair for pair in workspace.calibration_queue() if pair.language == "en"]
        assert all(len(pair.evidence) == 2 for pair in english)
        chosen = [pair for pair in english if found[pair.id]][:2] + [
            pair for pair in english if not found[pair.id]
        ][:2]
        for pair in chosen:
            workspace.label(pair.id, supported=found[pair.id], correct=found[pair.id])
        report = workspace.judge_report()
        [english_agreement] = [each for each in report.by_language(report.judge_id) if each.language == "en"]
        assert english_agreement.kappa == english_agreement.correctness.kappa == 1.0
        assert english_agreement.ordered == english_agreement.verdicts
        assert english_agreement.second_only == 0
        assert english_agreement.first_only == sum(found[pair.id] for pair in english)
        assert english_agreement.position_bias is not None
        assert english_agreement.position_bias > 0.1
        assert report.trusted == ()
        shown = " ".join(CliRunner().invoke(app, ["-w", str(root), "status", "--judge"]).output.split())
        assert "P(first) within 0.1 of 0.5" in shown
        config = root / "c2m.toml"
        config.write_text(config.read_text().replace("[judge]\n", "[judge]\nmax_position_bias = 0.5\n"))
        assert Workspace.open(root).judge_report().trusted == ("en",)


def test_unlabelled_puts_languages_able_to_reach_the_gate_first(library: Path) -> None:
    workspace = Workspace.open(library)
    counts = dict(
        sql_relation(
            workspace, "select language, count(*) from current_qa_pairs where accepted group by 1"
        ).fetchall()
    )
    major = max(counts, key=lambda lang: (counts[lang], lang))
    other = next(lang for lang in counts if lang != major)
    first_other = next(pair for pair in workspace.calibration_queue() if pair.language == other)
    workspace.label(first_other.id, supported=None, correct=None)
    threshold = int(counts[major])
    queue = unlabelled(connect(TableStore(library)), min_per_language=threshold)
    assert [pair.language for pair in queue[:threshold]] == [major] * threshold
    assert {pair.language for pair in queue[threshold:]} == {other}
    first_major = queue[0]
    workspace.label(first_major.id, supported=True, correct=True)
    after = unlabelled(connect(TableStore(library)), min_per_language=threshold)
    remaining_major = threshold - 1
    assert [pair.language for pair in after[:remaining_major]] == [major] * remaining_major
    assert [pair.id for pair in after[:remaining_major]] == [pair.id for pair in queue[1:threshold]]
    assert {pair.language for pair in after[remaining_major:]} == {other}
    config = library / "c2m.toml"
    config.write_text(
        config.read_text().replace("per_language_labels = 4", f"per_language_labels = {threshold}")
    )
    via_workspace = Workspace.open(library).calibration_queue()
    assert [pair.language for pair in via_workspace[:remaining_major]] == [major] * remaining_major
    assert {pair.language for pair in via_workspace[remaining_major:]} == {other}


def test_same_family_judge_allows_unjudged_export_and_blocks_judge_and_judged_export(
    library: Path,
) -> None:
    config = library / "c2m.toml"
    text = config.read_text(encoding="utf-8")
    text = re.sub(
        r'(\[generator\][^\[]*?model = )"[^"]*"',
        r'\1"mlx-community/Qwen3-4B-Instruct-2507-4bit"',
        text,
        count=1,
    )
    text = re.sub(
        r'(\[judge\][^\[]*?model = )"[^"]*"',
        r'\1"mlx-community/Qwen4-35B-A3B-4bit"',
        text,
        count=1,
    )
    config.write_text(text + UNJUDGED + '\n[recipes.solve]\nkind = "solve"\n', encoding="utf-8")
    workspace = Workspace.open(library)
    exported = workspace.export("unjudged")
    assert exported.profile == "unjudged"
    with pytest.raises(ConfigError, match=r"judge .*qwen.*deep generator"):
        workspace.judge()
    with pytest.raises(ConfigError, match=r"judge .*qwen.*deep generator"):
        workspace.export("research")
