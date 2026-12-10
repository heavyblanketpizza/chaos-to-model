# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import json
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from chaos_to_model import proxy as proxy_module
from chaos_to_model.adapters.signing import generate_key
from chaos_to_model.adapters.student import ADAPTERS, Snapshot, Training
from chaos_to_model.cli import render
from chaos_to_model.cli.app import app
from chaos_to_model.config import ProxyConfig, WorkspaceConfig
from chaos_to_model.core.digest import digest_of, sha256_file
from chaos_to_model.proxy import Proxy, compare
from chaos_to_model.workspace import Workspace
from tests.stub_chat import stub_chat
from tests.synthesis import HELD_OUT_CLUSTER, HELD_OUT_TOML, RECIPES, configure, grounded, synthesis_library

PROFILES = """
[exports.research]
rights = ["public-domain", "open-license", "licensed", "unknown"]
sensitivity = ["public", "personal"]
recipes = ["qa"]

[exports.mlx]
rights = ["public-domain", "open-license", "licensed", "unknown"]
sensitivity = ["public", "personal"]
recipes = ["qa"]
trainer = "mlx"
"""

type Messages = Sequence[Mapping[str, str]]


@dataclass(frozen=True)
class Library:
    root: Path
    trl: Path
    mlx: Path

    def lines(self, path: Path) -> list[dict[str, Any]]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def answers(self) -> dict[str, str]:
        rows = [row for name in ("valid", "test") for row in self.lines(self.mlx / "rl" / f"{name}.jsonl")]
        return {row["prompt"]: row["answer"] for row in rows}

    def held_out_works(self) -> set[str]:
        meta = pq.read_table(self.mlx / "rl" / "meta.parquet", columns=["work_ids", "split"]).to_pylist()
        return {row["work_ids"][0] for row in meta if row["split"] != "train"}


@pytest.fixture(scope="module")
def library(tmp_path_factory: pytest.TempPathFactory) -> Library:
    root = tmp_path_factory.mktemp("proxy") / "library"
    synthesis_library(root, WorkspaceConfig(cluster=HELD_OUT_CLUSTER))
    key = root.parent / "keys" / "signing-key.pem"
    generate_key(key)
    with stub_chat(grounded) as stub:
        workspace = configure(
            root,
            stub,
            recipes=RECIPES.split("[recipes.rephrase]")[0] + HELD_OUT_TOML + PROFILES,
            signing_key=key,
        )
        assert workspace.synthesize().exit_code == 0
        library = Library(root, workspace.export("research").path, workspace.export("mlx").path)
    assert len(library.held_out_works()) >= 2, "too few works held out for an interval: change HELD_OUT"
    return library


@dataclass
class Stub:
    name: str
    answers: dict[str, str]
    skill: float = 1.0
    tuned: list[list[Messages | str]] = field(default_factory=list[list[Messages | str]])

    def version(self) -> str:
        return f"stub {self.name}"

    def snapshot(self, model: str, revision: str | None) -> Snapshot:
        return Snapshot(model=model, path=Path("/nowhere"), revision=revision or "0" * 40)

    @contextmanager
    def tune(  # noqa: PLR0913
        self,
        snapshot: Snapshot,
        rows: Sequence[Messages | str],
        *,
        adapters: Path,
        config: ProxyConfig,
        log: Path,
        on_step: Callable[[int], None] | None = None,
    ) -> Generator[tuple["Stub", Training]]:
        del snapshot
        self.tuned.append(list(rows))
        adapters.mkdir()
        (adapters / ADAPTERS).write_bytes(b"weights")
        log.write_text("trained\n")
        if on_step is not None:
            on_step(config.iters)
        yield self, Training(loss=0.5, tokens=1000)

    def reply(self, messages: Messages, max_tokens: int) -> str:
        del max_tokens
        if self.skill >= 1 and messages[-1]["content"] in self.answers:
            return self.answers[messages[-1]["content"]]
        return "The passage does not say."

    def loglik(self, messages: Messages, answer: str) -> float:
        del messages
        return -len(answer) / self.skill


def test_a_run_learns_the_sft_train_rows_asks_the_held_out_questions_and_keeps_both(library: Library) -> None:
    workspace = Workspace.open(library.root)
    stub = Stub("kept", library.answers())
    result = Proxy(library.root, workspace.config, stub).run(library.mlx)
    run = result.run
    assert not result.reused
    trained = [row["messages"] for row in library.lines(library.mlx / "sft" / "train.jsonl")]
    assert stub.tuned == [sorted(trained, key=digest_of)]
    held_out = [
        row for name in ("valid", "test") for row in library.lines(library.mlx / "rl" / f"{name}.jsonl")
    ]
    opened = [question for question in run.questions if question.variant == "open"]
    assert sorted(question.row_id for question in opened) == sorted(row["id"] for row in held_out)
    assert {question.split for question in run.questions} == {"validation", "test"}
    held_ids = {row["id"] for row in held_out}
    variants = [row for row in library.lines(library.mlx / "variants" / "rl.jsonl") if row["of"] in held_ids]
    assert sorted(q.row_id for q in run.questions if q.variant != "open") == sorted(r["id"] for r in variants)
    assert {q.variant for q in run.questions} >= {"open", "twin_number", "distractor", "twin_insert"}
    assert all(q.of in {o.key for o in opened} for q in run.questions if q.variant != "open")
    assert run.export_id == workspace.verify_export(library.mlx).export_id
    assert {file.path for file in run.sets} == {
        "sft/train.jsonl",
        "rl/valid.jsonl",
        "rl/test.jsonl",
        "rl/meta.parquet",
        "variants/rl.jsonl",
        "variants/meta.parquet",
    }
    assert all(file.sha256 == sha256_file(library.mlx / file.path) for file in run.sets)
    assert run.adapter is not None
    assert run.adapter.sha256 == sha256_file(result.path / run.adapter.path)
    assert (result.path / "train.log").read_text() == "trained\n"
    assert run.scores["open"]["exact"].mean == 1.0
    assert run.scores["open"]["contains"].mean == 1.0
    assert run.scores["open"]["exact"].clusters == len(library.held_out_works())
    assert next(iter(run.scores)) == "open"
    assert run.scores["distractor"]["exact"].mean == 1.0
    assert run.scores["twin_insert"]["exact"].mean == 0.0
    assert run.gaps["twin_insert"]["exact"].mean == 1.0
    assert run.abstention is not None
    assert run.abstention.recall == 1.0
    assert run.abstention.f1 == 1.0, "the stub refuses on distractors only"
    assert run.contamination.flagged == 0, "held-out works share no passage window with training works"
    assert run.memorization is not None
    assert run.memorization.mean == 0.0
    assert json.loads((result.path / "run.json").read_text())["run_id"] == run.run_id
    again = Proxy(library.root, workspace.config, stub).run(library.mlx)
    assert again.reused
    assert again.run == run
    assert len(stub.tuned) == 1


def test_a_trl_and_an_mlx_export_of_the_same_pairs_compare_question_by_question(library: Library) -> None:
    config = Workspace.open(library.root).config
    weak, strong = Stub("weak", library.answers(), skill=0.5), Stub("strong", library.answers())
    first = Proxy(library.root, config, weak).run(library.trl).run
    second = Proxy(library.root, config, strong).run(library.mlx).run
    assert weak.tuned == strong.tuned, "TRL's prompt and completion are the same conversations"
    compared = compare(first, second)
    assert compared.variants[0].variant == "open"
    assert sum(found.paired for found in compared.variants) == len(second.questions)
    assert all((found.only_first, found.only_second) == (0, 0) for found in compared.variants)
    opened = compared.variants[0]
    loglik, exact, _ = opened.metrics
    assert (exact.metric, exact.first, exact.second) == ("exact", 0.0, 1.0)
    assert exact.difference.excludes_zero
    assert exact.difference.clusters == len(library.held_out_works())
    assert loglik.metric == "loglik"
    assert loglik.difference.mean > 0


def test_c2m_proxy_compares_two_exports(library: Library, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_module, "_mlx", lambda: Stub("cli", library.answers(), skill=2.0))
    monkeypatch.setattr(render.out, "width", 200)
    result = CliRunner().invoke(app, ["-w", str(library.root), "proxy", str(library.trl), str(library.mlx)])
    assert result.exit_code == 0, result.output
    assert result.output.count("Proxy run trained") == 2
    assert "scores by variant" in result.output
    assert "paired differences" in result.output
    assert "no difference" in result.output


def test_c2m_proxy_arms_compares_three_arms_and_emits_family_warning(
    library: Library, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "arms-ws"
    root.mkdir()
    config = (library.root / "c2m.toml").read_text(encoding="utf-8")
    (root / "c2m.toml").write_text(
        config + '\n[proxy]\nmodel = "stub/model-small"\n',
        encoding="utf-8",
    )
    stub_scores = iter(
        [
            Stub("arm-figure", library.answers(), skill=1.5),
            Stub("arm-caption", library.answers(), skill=0.5),
            Stub("arm-page", library.answers(), skill=1.0),
        ]
    )
    monkeypatch.setattr(proxy_module, "_mlx", lambda: next(stub_scores))
    monkeypatch.setattr(render.out, "width", 200)
    result = CliRunner().invoke(
        app,
        [
            "-w",
            str(root),
            "proxy-arms",
            str(library.mlx),
            str(library.trl),
            str(library.mlx),
            "--metric",
            "exact",
            "--baseline",
            "caption",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "representation arms" in result.output
    assert "figure" in result.output
    assert "caption" in result.output
    assert "page" in result.output
    assert "candidate better" in result.output
    assert "shares model family" in result.output


def test_workspace_proxy_prefixes_progress_labels_for_multiple_exports(
    library: Library, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "progress-ws"
    root.mkdir()
    (root / "c2m.toml").write_text((library.root / "c2m.toml").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(proxy_module, "_mlx", lambda: Stub("prog", library.answers(), skill=1.0))
    events: list[str] = []
    report = Workspace.open(root).proxy(
        [library.trl, library.mlx], on_progress=lambda stage, _done, _total: events.append(stage)
    )
    assert report.comparison is not None
    assert "1/2 train" in events
    assert "2/2 train" in events
