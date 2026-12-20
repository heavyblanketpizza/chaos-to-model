import json
import os
import shutil
import signal
import sys
import threading
import time
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from chaos_to_model.adapters.signing import generate_key, public_key_path
from chaos_to_model.cli.app import app
from chaos_to_model.config import ExportProfile, QuestionsConfig, default_config_toml
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.export.bundle import ExportResult
from chaos_to_model.make import MakeReport, Step, make, plan, preflight_make
from chaos_to_model.pipeline.runner import StageReport
from chaos_to_model.stages import parse
from chaos_to_model.workspace import Workspace
from tests import describing, figures
from tests.corpus import write
from tests.making import GENERATOR, JUDGE, QUARANTINED, configure, folder, keyed, no_models, respond
from tests.served import free_port, gone, handled, left_behind, relay
from tests.stub_chat import ChatStub, stub_chat


class ReachedInitError(Exception): ...


def mkdir(path: Path) -> Path:
    path.mkdir(parents=True)
    return path


QUICK_SKIPS = {
    "questions": "profile quick names no second question writer",
    "judge": "profile quick applies no judge",
}


@dataclass
class Faults:
    left: int | None = None
    then: Callable[[], None] = lambda: None

    def respond(self, request: Mapping[str, Any]) -> dict[str, Any]:
        if self.left is not None:
            self.left -= 1
            if self.left == 0:
                self.then()
        return respond(request)


@dataclass(frozen=True)
class Made:
    root: Path
    downloads: Path
    ports: dict[str, int]
    key: Path
    stopped: MakeReport
    keyless: bool
    resumed: MakeReport


@pytest.fixture(scope="module", autouse=True)
def _text_needs_no_layout_models() -> Generator[None]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(parse, "ensure_models", no_models)
        yield


@pytest.fixture(scope="module")
def faults() -> Faults:
    return Faults()


@pytest.fixture(scope="module")
def stub(faults: Faults) -> Generator[ChatStub]:
    with stub_chat(faults.respond, models=(GENERATOR, JUDGE)) as running:
        yield running


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory, stub: ChatStub, faults: Faults) -> Made:
    base = tmp_path_factory.mktemp("make")
    ports = {"generator": free_port(), "judge": free_port()}
    key = base / "keys" / "signing-key.pem"
    root = configure(base / "library", upstream=stub.base_url, ports=ports, key=key)
    downloads = folder(base / "Downloads")
    faults.left, faults.then = 40, stub.down
    try:
        stopped = make(root, [downloads])
    finally:
        faults.left, stub.status = None, None
    return Made(root, downloads, ports, key, stopped, not key.exists(), make(root, [downloads]))


def copied(made: Made, to: Path) -> Path:
    root = Path(shutil.copytree(made.root, to / "library"))
    keys = Path(shutil.copytree(made.key.parent, to / "keys"))
    config = root / "c2m.toml"
    config.write_text(config.read_text().replace(str(made.key), str(keys / made.key.name)))
    return root


def ran(report: MakeReport) -> dict[str, Step]:
    return {step.name: step for step in report.steps if step.run is not None}


def stage(report: MakeReport, name: str) -> StageReport:
    run = ran(report)[name].run
    assert run is not None
    return next(found for found in run.stages if found.name == name)


def work(report: MakeReport) -> dict[str, int]:
    return {
        name: sum(found.executed for found in step.run.stages)
        for name, step in ran(report).items()
        if step.run is not None
    }


def exported(report: MakeReport) -> ExportResult:
    assert report.export is not None, report.stopped
    return report.export


def starts(root: Path, server: str) -> int:
    log = root / "logs" / f"{server}.log"
    return log.read_text().count("relaying") if log.exists() else 0


def test_a_run_whose_generator_goes_down_stops_there_and_says_why(made: Made) -> None:
    report = made.stopped
    assert report.stopped is not None
    assert report.stopped.startswith(
        "synthesize: 5 transient failures in a row (a model server down, or units timing out)"
    )
    assert "model_unavailable" in report.stopped
    assert [step.name for step in report.steps] == ["ingest", "run", "synthesize"]
    assert (report.exit_code, report.export, report.key) == (1, None, None)
    assert made.keyless, "a run that stops before its export makes no key"


def test_the_next_run_resumes_and_ends_in_a_verified_export(made: Made) -> None:
    report, cut_short = made.resumed, stage(made.stopped, "synthesize")
    assert (report.stopped, report.exit_code) == (None, 0)
    assert stage(report, "synthesize").cached == cut_short.executed - cut_short.failed > 0
    result = exported(report)
    assert report.verification is not None
    assert report.verification.export_id == result.export_id
    assert result.signed
    assert result.sets["sft"] > 0
    assert result.rows["train"] > 0
    assert report.key is not None
    assert report.key.private == made.key
    status = report.status
    assert (status.documents, status.accepted, status.quarantined) == (5, 3, QUARANTINED)
    assert {step.name: step.skipped for step in report.steps if step.skipped} == QUICK_SKIPS


def test_its_generator_is_started_once_a_run_for_synthesize_and_vet_and_stopped_after(made: Made) -> None:
    assert starts(made.root, "generator") == 2, "for synthesize, then for synthesize and vet on the rerun"
    assert starts(made.root, "judge") == 0
    assert gone(made.ports["generator"])


def test_a_rerun_does_no_work_and_starts_no_server(made: Made, stub: ChatStub, tmp_path: Path) -> None:
    root, asked = copied(made, tmp_path), len(stub.requests)
    report = make(root, [made.downloads])
    assert report.exit_code == 0
    assert work(report) == dict.fromkeys(["ingest", "run", "synthesize", "vet"], 0)
    result = exported(report)
    assert (result.unchanged, result.export_id) == (True, exported(made.resumed).export_id)
    assert (len(stub.requests), starts(root, "generator"), report.key) == (asked, 2, None)


def test_a_server_a_killed_make_left_running_is_stopped_by_the_next(
    made: Made, stub: ChatStub, tmp_path: Path
) -> None:
    root, port = copied(made, tmp_path), free_port()
    left_behind(root, "left", f"http://127.0.0.1:{port}/v1", GENERATOR, relay(port, stub.base_url))
    assert not gone(port, within_s=0.5)
    report = make(root, [made.downloads])
    assert (report.exit_code, work(report)["synthesize"]) == (0, 0)
    assert gone(port)


def test_ctrl_c_stops_a_run_and_the_next_one_resumes(made: Made, faults: Faults, tmp_path: Path) -> None:
    root = copied(made, tmp_path)
    config = root / "c2m.toml"
    pinned = '# revision = "…"                     # the served snapshot; recorded on every synthetic row'
    assert config.read_text().count(pinned) == 1
    config.write_text(config.read_text().replace(pinned, 'revision = "another"'))
    faults.left, faults.then = 3, lambda: os.kill(os.getpid(), signal.SIGINT)
    try:
        interrupted = make(root)
    finally:
        faults.left = None
    assert interrupted.stopped == "synthesize: interrupted"
    assert interrupted.exit_code == 130
    resumed = make(root)
    assert resumed.exit_code == 0
    cut_short, finished = stage(interrupted, "synthesize"), stage(resumed, "synthesize")
    assert cut_short.cached == 0, "another revision is new work for every unit"
    assert finished.cached == cut_short.executed
    assert finished.executed > 0, "the interrupt left work for the next run"


def test_sigterm_stops_the_generator_without_waiting_for_the_reply_it_holds(
    made: Made, faults: Faults, tmp_path: Path
) -> None:
    root = copied(made, tmp_path)
    config = root / "c2m.toml"
    pinned = '# revision = "…"                     # the served snapshot; recorded on every synthetic row'
    config.write_text(config.read_text().replace(pinned, 'revision = "ended"'))
    release, sent = threading.Event(), list[float]()

    def ended() -> None:
        sent.append(time.monotonic())
        os.kill(os.getpid(), signal.SIGTERM)
        release.wait(30)

    faults.left, faults.then = 3, ended
    try:
        with handled(signal.SIGTERM, signal.SIG_DFL), pytest.raises(SystemExit) as stopped:
            make(root)
        took = time.monotonic() - sent[0]
        left = waiting_units(within_s=10)
    finally:
        faults.left = None
        release.set()
    assert stopped.value.code == 128 + signal.SIGTERM
    assert took < 10, "the reply in flight was held for 30 s"
    assert gone(made.ports["generator"], within_s=1)
    assert not left, "a unit's thread still waits on a reply no server will send, and c2m would wait to exit"


def waiting_units(within_s: float) -> list[str]:
    deadline = time.monotonic() + within_s
    while True:
        left = [
            thread.name for thread in threading.enumerate() if thread.name.startswith("ThreadPoolExecutor")
        ]
        if not left or time.monotonic() >= deadline:
            return left
        time.sleep(0.1)


def test_research_runs_the_judge_through_its_own_server_once_the_generator_is_stopped(
    made: Made, stub: ChatStub, tmp_path: Path
) -> None:
    root = copied(made, tmp_path)
    config = root / "c2m.toml"
    ports = made.ports
    judged = json.dumps(relay(ports["judge"], stub.base_url))
    watching = json.dumps(relay(ports["judge"], stub.base_url, ports["generator"]))
    vetting = "max_tokens = 64                      # per reply: an answer, never an essay"
    text = config.read_text()
    assert text.count(vetting) == text.count(judged) == 1
    config.write_text(text.replace(vetting, "max_tokens = 65").replace(judged, watching))
    report = make(root, profile="research")
    assert report.exit_code == 0
    assert (work(report)["synthesize"], work(report)["vet"] > 0, work(report)["judge"] > 0) == (0, True, True)
    assert {step.name for step in report.steps if step.skipped} == {"ingest", "questions"}
    assert (starts(root, "judge"), starts(root, "generator")) == (1, 3)
    assert f"port {ports['generator']} closed at start" in (root / "logs" / "judge.log").read_text()
    assert gone(ports["judge"])
    assert report.verification is not None
    assert exported(report).profile == "research"


def test_an_incomplete_key_pair_stops_at_the_export(made: Made, tmp_path: Path) -> None:
    root = copied(made, tmp_path)
    public_key_path(tmp_path / "keys" / made.key.name).unlink()
    report = make(root)
    assert str(report.stopped).startswith("export: profile 'quick' signs its exports")
    assert (report.exit_code, report.key, report.export) == (1, None, None)


def test_a_key_pair_that_does_not_match_fails_verification(made: Made, tmp_path: Path) -> None:
    root = copied(made, tmp_path)
    other = generate_key(tmp_path / "other" / "signing-key.pem")
    shutil.copyfile(other, public_key_path(tmp_path / "keys" / made.key.name))
    report = make(root)
    assert str(report.stopped).startswith("verify: ")
    assert exported(report).signed
    assert (report.verification, report.exit_code) == (None, 1)


def test_the_cli_prints_the_report(made: Made, tmp_path: Path) -> None:
    root = copied(made, tmp_path)
    result = CliRunner().invoke(app, ["-w", str(root), "make", str(made.downloads)])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert f"workspace  {root}" in lines
    assert "documents  5 found, 3 accepted, 2 quarantined (corrupt 1, empty 1)" in lines
    assert (
        "rights     3 of 3 documents never checked: not for publishing (`c2m rights` asserts them)" in lines
    )
    assert "           judge: profile quick applies no judge" in lines
    assert any(line.startswith(f"export     {root / 'exports' / 'quick'}") for line in lines)
    assert any(line.endswith("(unchanged, signed)") for line in lines)


def test_a_new_workspace_is_made_and_public_says_what_it_lacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = tmp_path / "keys" / "signing-key.pem"
    template = keyed(default_config_toml(), key)
    monkeypatch.setattr("chaos_to_model.workspace.default_config_toml", lambda: template)
    write(mkdir(tmp_path / "library") / ".DS_Store", b"")
    report = make(tmp_path / "library", profile="public", here=True)
    assert report.created
    assert report.key is None
    assert not key.exists()
    assert {step.name: step.skipped for step in report.steps if step.skipped} == {
        "ingest": f"no folder named: run reads {tmp_path.resolve() / 'library' / 'raw'}",
        "synthesize": "profile public lists no recipes",
        "vet": "profile public exports no question-answer sets",
        "questions": "profile public names no second question writer",
        "judge": "profile public exports no question-answer pairs",
    }
    assert report.stopped == (
        "export: profile 'public' selects no rows: no documents; "
        "check the input folder and supported formats, or run `c2m status` to see quarantined files"
    )
    assert not make(tmp_path / "library", profile="public").created


def test_a_missing_folder_is_refused_before_anything_is_made(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="nothing to make a dataset of"):
        make(tmp_path / "library", [tmp_path / "absent"])
    assert not (tmp_path / "library").exists()


@pytest.mark.parametrize(
    ("at", "said"),
    [(".", "a workspace never ingests itself"), ("library", "would sit inside")],
    ids=["the folder it would read", "a folder it reads"],
)
def test_no_workspace_is_made_inside_a_folder_it_would_read(tmp_path: Path, at: str, said: str) -> None:
    downloads = folder(tmp_path / "Downloads")
    with pytest.raises(ConfigError, match=said):
        make(downloads / at, [downloads / "."])
    assert len(list(downloads.iterdir())) == 5, "nothing was made in it"


def test_an_unknown_profile_is_refused_with_the_ones_there_are(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"profile 'nope'; profiles are public, quick, research"):
        make(tmp_path / "library", profile="nope")
    assert not (tmp_path / "library").exists()


def test_an_unknown_profile_is_refused_with_the_ones_the_workspace_has(made: Made, tmp_path: Path) -> None:
    root = copied(made, tmp_path)
    config = root / "c2m.toml"
    config.write_text(config.read_text().replace("[exports.quick]", "[exports.quicker]"))
    with pytest.raises(ConfigError, match=r"profile 'quick'; profiles are public, quicker, research"):
        make(root)


def test_a_folder_in_the_workspace_but_not_its_inbox_is_refused_not_skipped(
    made: Made, tmp_path: Path
) -> None:
    root = copied(made, tmp_path)
    papers = folder(root / "papers")
    with pytest.raises(ConfigError, match="ingest would skip"):
        make(root, [papers])
    assert Workspace.open(root).status().documents == made.resumed.status.documents


def test_make_here_does_not_make_the_home_folder_a_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = mkdir(tmp_path / "home")
    monkeypatch.setenv("HOME", str(home))
    with pytest.raises(ConfigError, match="in your home folder"):
        make(home, here=True)
    assert list(home.iterdir()) == []


def test_make_here_takes_no_folder_holding_files_unless_it_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = mkdir(tmp_path / "project")
    write(project / "notes.txt", "mine")
    with pytest.raises(ConfigError, match="which holds other files"):
        make(project, here=True)
    assert [path.name for path in project.iterdir()] == ["notes.txt"]

    def reached(*_: object, **__: object) -> Workspace:
        raise ReachedInitError

    monkeypatch.setattr(Workspace, "init", reached)
    with pytest.raises(ReachedInitError):
        make(project)


def test_the_cli_names_the_reason_it_makes_no_workspace_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path / "notes.txt", "mine")
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["make"])
    assert result.exit_code == 2
    assert "which holds other files" in result.output
    assert [path.name for path in tmp_path.iterdir()] == ["notes.txt"]


def test_a_profile_with_only_questions_asks_them_and_judges_them(tmp_path: Path) -> None:
    workspace = Workspace.init(tmp_path / "library")
    steps = dict(plan(workspace, (), "asked", ExportProfile(questions=QuestionsConfig())))
    assert {name for name, action in steps.items() if isinstance(action, str)} == {
        "ingest",
        "synthesize",
        "vet",
    }


def test_make_emits_export_and_verify_progress(made: Made, tmp_path: Path) -> None:
    root = copied(made, tmp_path)
    seen: list[tuple[str, int, int]] = []
    report = make(
        root, [made.downloads], on_progress=lambda stage, done, total: seen.append((stage, done, total))
    )
    assert report.exit_code == 0
    assert ("export", 0, 1) in seen
    assert ("export", 1, 1) in seen
    assert ("verify", 0, 1) in seen
    assert ("verify", 1, 1) in seen
    assert seen.index(("export", 0, 1)) < seen.index(("export", 1, 1))
    assert seen.index(("export", 1, 1)) < seen.index(("verify", 0, 1)) < seen.index(("verify", 1, 1))


def test_make_on_illustrated_folder_runs_past_figures_and_gives_start_hint(tmp_path: Path) -> None:
    docs_dir = mkdir(tmp_path / "illustrated")
    art = figures.png(figures.illustration(160, 120))
    images = {f"images/fig{i}.png": art for i in range(6)}
    tags = "".join(f'<img src="../images/fig{i}.png" alt="Figure {i}"/>' for i in range(6))
    prose = " ".join(f"Paragraph {i} explains how ink and paper age in archives." for i in range(25))
    figures.epub(docs_dir / "book.epub", [f"<h1>Illustrated Book</h1><p>{prose}</p>{tags}"], images)
    root = tmp_path / "ws"
    Workspace.init(root)
    describing.close_services(root)

    report = make(root, [docs_dir])
    assert [step.name for step in report.steps] == ["ingest", "run"]
    run_report = ran(report)["run"].run
    assert run_report is not None
    stages = {item.name: item for item in run_report.stages}
    assert stages["figures"].tripped is False
    assert stages["figures"].failed == 0
    assert report.status.assets.get("figure", 0) > 0
    assert report.stopped is not None
    assert report.stopped.startswith("synthesize: ")
    expected_hint = (
        "mlx_lm.server --model"
        if sys.platform == "darwin"
        else "uv run python -m scripts.serve_model run --role generator"
    )
    assert expected_hint in report.stopped


def test_preflight_make_validates_without_mutating_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "fresh_ws"
    with pytest.raises(ConfigError, match="nothing to make a dataset of"):
        preflight_make(target, [tmp_path / "missing"], "quick", here=False, sandbox=True)
    assert not target.exists()

    with pytest.raises(ConfigError, match=r"no export profile 'bogus'"):
        preflight_make(target, (), "bogus", here=False, sandbox=True)
    assert not target.exists()

    nonempty = mkdir(tmp_path / "nonempty")
    write(nonempty / "readme.txt", "hello")
    with pytest.raises(ConfigError, match="which holds other files"):
        preflight_make(nonempty, (), "quick", here=True, sandbox=True)
    assert [p.name for p in nonempty.iterdir()] == ["readme.txt"]

    home = mkdir(tmp_path / "home")
    monkeypatch.setenv("HOME", str(home))
    with pytest.raises(ConfigError, match="in your home folder"):
        preflight_make(home, (), "quick", here=True, sandbox=True)
    assert list(home.iterdir()) == []

    existing = mkdir(tmp_path / "small_qwen_ws")
    (existing / "c2m.toml").write_text(
        '[generator]\nmodel = "mlx-community/Qwen3-4B-Instruct-2507-4bit"\n',
        encoding="utf-8",
    )
    preflight_make(existing, (), "quick", here=False, sandbox=False)
    with pytest.raises(ConfigError, match=r"judge .*qwen.*deep generator"):
        preflight_make(existing, (), "research", here=False, sandbox=True)
    assert not (existing / "tables").exists()


def test_make_empty_folder_creates_no_signing_key_in_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = mkdir(tmp_path / "fresh_home")
    monkeypatch.setenv("HOME", str(home))
    empty_docs = mkdir(tmp_path / "empty_docs")
    ws = tmp_path / "ws"
    report = make(ws, [empty_docs], profile="quick", here=False)
    assert report.exit_code == 1
    assert report.key is None
    assert report.stopped == (
        "export: profile 'quick' selects no rows: no documents; "
        "check the input folder and supported formats, or run `c2m status` to see quarantined files"
    )
    assert not (home / ".config" / "chaos-to-model").exists()


def test_questions_and_judge_reuse_one_kept_judge_server(made: Made, stub: ChatStub, tmp_path: Path) -> None:
    del stub
    root = copied(made, tmp_path)
    config = root / "c2m.toml"
    config.write_text(
        config.read_text(encoding="utf-8")
        + '\n[exports.research.questions]\nwriter = "judge"\n'
        + 'splits = ["train", "validation", "test"]\nsamples = 1\n',
        encoding="utf-8",
    )
    report = make(root, profile="research")
    assert report.exit_code == 0, report.stopped
    assert work(report)["questions"] > 0
    assert work(report)["judge"] > 0
    assert starts(root, "exports.research.questions") == 1
    assert starts(root, "judge") == 0, "judge reuses the server questions kept running"
    assert gone(made.ports["judge"])
