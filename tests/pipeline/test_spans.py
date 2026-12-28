import json
import re
import shutil
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest

from chaos_to_model.adapters import spans as adapter
from chaos_to_model.config import WorkspaceConfig, load_config
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.synthesis import build_synthesis_stages
from chaos_to_model.synthesis.judge import SYSTEM
from chaos_to_model.synthesis.synthesize import SynthesizePlan
from chaos_to_model.workspace import Workspace
from tests.pipeline.helpers import executed
from tests.stub_chat import ChatStub, stub_chat
from tests.synthesis import RECIPES, configure, grounded, synthesis_library
from tests.typed import sql_relation

GENERATOR, CHECKER, JUDGE = "stub/model", "stub/spans", "stub/judge"
MODELS = (GENERATOR, CHECKER, JUDGE)
_ANSWER = "Answer to verify:\n"


def answer_of(request: Mapping[str, Any]) -> str:
    return str(request["messages"][-1]["content"]).split(_ANSWER, 1)[1]


def flagged(answer: str) -> bool:
    return len(answer) % 2 == 1


def respond(request: Mapping[str, Any]) -> dict[str, Any]:
    if request["model"] == CHECKER:
        answer = answer_of(request)
        spans = (
            [{"text": answer.split()[0], "category": "unsupported_addition", "subcategory": "claim"}]
            if flagged(answer)
            else []
        )
        return {"content": json.dumps({"hallucinated_spans": spans})}
    if request["messages"][0]["content"] == SYSTEM:
        return {"content": json.dumps({"reason": "As scripted.", "correct": True, "supported": True})}
    return grounded(request)


def table(stub: ChatStub, *, enabled: bool = True, extra: str = "") -> str:
    judge = f'[judge]\nbase_url = "{stub.base_url}"\nmodel = "{JUDGE}"\n'
    spans = f'[spans]\nenabled = {str(enabled).lower()}\nbase_url = "{stub.base_url}"\nmodel = "{CHECKER}"\n'
    return RECIPES + judge + spans + extra


@pytest.fixture(scope="module")
def curated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("spans") / "library"
    synthesis_library(root, WorkspaceConfig())
    return root


@pytest.fixture
def library(curated: Path, tmp_path: Path) -> Path:
    return shutil.copytree(curated, tmp_path / "library")


def pairs(workspace: Workspace) -> list[dict[str, Any]]:
    found = sql_relation(
        workspace, "select id, language, answer, accepted, checks from current_qa_pairs order by id"
    )
    return found.to_arrow_table().to_pylist()


def spans_check(pair: Mapping[str, Any]) -> dict[str, Any] | None:
    return next((check for check in pair["checks"] if check["name"] == "spans"), None)


def deterministic(pair: Mapping[str, Any]) -> bool:
    return all(check["passed"] for check in pair["checks"] if check["name"] != "spans")


def test_off_by_default_the_stage_plan_and_its_keys_are_as_before(library: Path) -> None:
    _, stage = build_synthesis_stages(WorkspaceConfig())
    assert type(stage.config) is SynthesizePlan
    assert set(SynthesizePlan.model_fields) == {"generator", "language", "pii"}
    with stub_chat(respond, MODELS) as stub:
        workspace = configure(library, stub, recipes=table(stub, enabled=False))
        assert workspace.synthesize().exit_code == 0
        assert stub.calls[CHECKER] == 0
    assert all(spans_check(pair) is None for pair in pairs(workspace))


def test_a_flagged_pair_fails_spans_and_the_judge_never_sees_it(library: Path) -> None:
    with stub_chat(respond, MODELS) as stub:
        workspace = configure(library, stub, recipes=table(stub))
        assert workspace.synthesize().exit_code == 0
        found = pairs(workspace)
        checked = [pair for pair in found if spans_check(pair) is not None]
        assert {pair["language"] for pair in checked} == {"en"}
        assert all(deterministic(pair) for pair in checked), "only pairs that passed every other check"
        assert stub.calls[CHECKER] == len({pair["answer"] for pair in checked}), "one request an answer"
        korean = [pair for pair in found if pair["language"] == "ko" and deterministic(pair)]
        assert korean, "the library has Korean pairs the checker was not trained on"
        assert all(spans_check(pair) is None and pair["accepted"] for pair in korean)
        for pair in checked:
            check = spans_check(pair)
            assert check is not None
            assert check["passed"] is not flagged(pair["answer"])
            assert pair["accepted"] is check["passed"]
            if not check["passed"]:
                first = pair["answer"].split()[0]
                assert check["detail"] == f"unsupported_addition: {first}"
        rejected = {pair["id"] for pair in checked if not pair["accepted"]}
        assert rejected, "some pairs are flagged"
        stored = sql_relation(
            workspace, "select count(*) from t_generations where model = 'stub/spans@unpinned'"
        )
        assert stored.fetchone() == (stub.calls[CHECKER],)
        assert executed(workspace.judge())["judge"] == sum(pair["accepted"] for pair in found)
        judged = {
            pair for (pair,) in sql_relation(workspace, "select pair_id from current_judgments").fetchall()
        }
        assert not judged & rejected


def test_turning_the_checker_on_reruns_synthesis_from_stored_replies(library: Path) -> None:
    with stub_chat(respond, MODELS) as stub:
        assert configure(library, stub, recipes=table(stub, enabled=False)).synthesize().exit_code == 0
        generated = stub.calls[GENERATOR]
        workspace = configure(library, stub, recipes=table(stub))
        assert executed(workspace.synthesize())["synthesize"] > 0
        assert stub.calls[GENERATOR] == generated, "the generator's replies are memoized"
        asked = stub.calls[CHECKER]
        assert asked > 0
        assert executed(workspace.synthesize())["synthesize"] == 0
        assert stub.calls[CHECKER] == asked


def test_a_checker_reply_cut_off_or_without_an_answer_fails_the_pair(library: Path) -> None:
    def broken(request: Mapping[str, Any]) -> dict[str, Any]:
        if request["model"] != CHECKER:
            return respond(request)
        if flagged(answer_of(request)):
            return {"content": '{"hallucinated_spans": [', "finish_reason": "length"}
        return {"content": "Nothing is unsupported."}

    with stub_chat(broken, MODELS) as stub:
        workspace = configure(library, stub, recipes=table(stub))
        assert workspace.synthesize().exit_code == 0
    details = {(spans_check(pair) or {}).get("detail") for pair in pairs(workspace) if spans_check(pair)}
    assert details == {
        "no answer: the reply did not finish (length)",
        "no answer: the reply holds no JSON object",
    }


def supports(hypothesis: str) -> float:
    first = re.search(r"\d+", hypothesis)
    return 0.9 if first is not None and int(first.group()) % 2 == 0 else 0.1


class _Hhem:
    def __init__(self) -> None:
        self.asked: list[tuple[str, str]] = []

    def predict(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        [(premise, hypothesis)] = pairs
        self.asked.append((premise, hypothesis))
        return [supports(hypothesis)]


def test_a_second_opinion_confirms_a_flag_before_a_pair_fails(
    library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hhem = _Hhem()
    loaded: list[tuple[str, str]] = []

    def load(model: str, revision: str) -> _Hhem:
        loaded.append((model, revision))
        return hhem

    monkeypatch.setattr(adapter, "load_hhem", load)
    opinion = "[spans.second_opinion]\nthreshold = 0.5\n"
    with stub_chat(respond, MODELS) as stub:
        workspace = configure(library, stub, recipes=table(stub, extra=opinion))
        assert workspace.synthesize().exit_code == 0
    config = workspace.config.spans.second_opinion
    assert config is not None
    assert loaded == [(config.model, config.revision)], "loaded once, at the pinned snapshot"
    flags = [pair for pair in pairs(workspace) if not (spans_check(pair) or {"passed": True})["passed"]]
    overruled = [
        pair for pair in pairs(workspace) if "overrules" in str((spans_check(pair) or {}).get("detail"))
    ]
    assert flags
    assert overruled, "HHEM finds some flagged answers supported"
    assert all(pair["accepted"] for pair in overruled)
    assert all(str((spans_check(pair) or {})["detail"]).startswith("hhem 0.10; ") for pair in flags)
    assert len(hhem.asked) == len({(premise, answer) for premise, answer in hhem.asked}), "each asked once"
    stored = sql_relation(
        workspace, "select content from t_generations where model = ?", [config.label]
    ).fetchall()
    assert sorted(json.loads(content)["score"] for (content,) in stored) == sorted(
        supports(answer) for _, answer in hhem.asked
    )
    assert all(premise == answer for premise, answer in hhem.asked), "the evidence, which the stub answers"


def test_a_span_checker_needs_its_extra_and_its_server(
    library: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with stub_chat(respond, (GENERATOR,)) as stub:
        workspace = configure(library, stub, recipes=table(stub))
        with pytest.raises(ConfigError, match="the span checker is not ready"):
            workspace.synthesize()

    installed = metadata.version

    def missing(name: str) -> str:
        if name == "lettucedetect":
            raise metadata.PackageNotFoundError(name)
        return installed(name)

    monkeypatch.setattr(metadata, "version", missing)
    with pytest.raises(ConfigError, match="uv sync --extra spans"):
        build_synthesis_stages(load_config(library / "c2m.toml"))
