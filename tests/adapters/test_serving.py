import errno
import json
import os
import pickle
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Generator
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest

from chaos_to_model.adapters.generator import probe_model
from chaos_to_model.adapters.serving import kept, served, stop_leftovers
from chaos_to_model.config import (
    BASE_READER,
    EscalateConfig,
    ExportProfile,
    GeneratorConfig,
    JudgeConfig,
    ParseConfig,
    QualityLabelConfig,
    QuestionsConfig,
    ReaderConfig,
    VetConfig,
    WorkspaceConfig,
)
from chaos_to_model.pipeline.stage import Stage, StageContext
from chaos_to_model.stages.common import serving
from chaos_to_model.stages.escalate import EscalateStage
from chaos_to_model.synthesis import build_questions_stages, build_synthesis_stages
from chaos_to_model.synthesis.judge import JudgeStage
from chaos_to_model.synthesis.quality import QualityLabelStage
from chaos_to_model.synthesis.vet import VetStage
from tests.fake_reader import LoopbackHTTPServer
from tests.served import another_c2m, free_port, gone, handled, left_behind

FAKE = str(Path(__file__).parent.parent / "fake_reader.py")
MODEL = "stub/reader"


def test_fake_reader_starts_without_reverse_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(host: str) -> str:
        pytest.fail(f"loopback server tried to resolve {host}")

    monkeypatch.setattr(socket, "getfqdn", unavailable)
    with (
        LoopbackHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as server,
        socket.create_connection((server.server_name, server.server_port), timeout=1) as client,
    ):
        assert client.getpeername() == server.server_address


def reader(port: int, serve: tuple[str, ...] = (), timeout_s: float = 30.0) -> ReaderConfig:
    return ReaderConfig(
        base_url=f"http://127.0.0.1:{port}/v1",
        model=MODEL,
        prompt="OCR:",
        license="MIT",
        serve=serve,
        serve_timeout_s=timeout_s,
    )


def answering(config: ReaderConfig) -> bool:
    return probe_model(config.base_url, config.model)[0]


def diagnostics(config: ReaderConfig, root: Path) -> str:
    _, detail = probe_model(config.base_url, config.model)
    logs = [f"{path.name}:\n{path.read_text()}" for path in sorted((root / "logs").glob("*.log"))]
    return "\n".join([detail, *logs])


@pytest.fixture
def port() -> int:
    return free_port()


@pytest.fixture
def running(port: int, tmp_path: Path) -> Generator[subprocess.Popen[bytes]]:
    with (tmp_path / "preexisting-reader.log").open("wb") as log:
        process = subprocess.Popen(
            [sys.executable, FAKE, str(port), MODEL], stdout=log, stderr=subprocess.STDOUT
        )
        try:
            config = reader(port)
            deadline = time.monotonic() + 10
            while not answering(config) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert answering(config), diagnostics(config, tmp_path)
            yield process
        finally:
            process.kill()
            process.wait()


def test_a_reader_with_a_serve_command_is_started_and_stopped(tmp_path: Path, port: int) -> None:
    config = reader(port, (sys.executable, FAKE, str(port), MODEL, "0.5"))
    assert not answering(config)
    with served({"fake": config}, tmp_path):
        assert answering(config), diagnostics(config, tmp_path)
    assert gone(port)
    assert (tmp_path / "logs" / "fake.log").exists()


def test_stopping_reaches_the_server_behind_a_wrapper(tmp_path: Path, port: int) -> None:
    config = reader(port, ("/bin/sh", "-c", f"{sys.executable} {FAKE} {port} {MODEL}; exit 0"))
    with served({"fake": config}, tmp_path):
        assert answering(config), diagnostics(config, tmp_path)
    assert gone(port)


def test_a_reader_already_answering_is_left_alone(
    tmp_path: Path, port: int, running: subprocess.Popen[bytes]
) -> None:
    config = reader(port, ("/bin/sh", "-c", "exit 7"))
    with served({"fake": config}, tmp_path):
        assert answering(config), diagnostics(config, tmp_path)
    assert answering(config), diagnostics(config, tmp_path)
    assert running.poll() is None
    assert not (tmp_path / "logs" / "fake.log").exists()


def test_a_server_that_exits_is_reported_not_waited_for(
    tmp_path: Path, port: int, caplog: pytest.LogCaptureFixture
) -> None:
    config = reader(port, (sys.executable, "-c", "raise SystemExit(3)"), timeout_s=60)
    started = time.monotonic()
    with served({"fake": config}, tmp_path):
        assert not answering(config)
    assert time.monotonic() - started < 30
    assert "exited with status 3" in caplog.text


def test_a_server_that_never_answers_is_stopped_at_the_timeout(
    tmp_path: Path, port: int, caplog: pytest.LogCaptureFixture
) -> None:
    config = reader(port, (sys.executable, FAKE, str(port), MODEL, "30"), timeout_s=1)
    with served({"fake": config}, tmp_path):
        assert not answering(config)
    assert "did not answer within 1 s" in caplog.text
    assert f"{config.base_url} is unreachable" in caplog.text
    assert gone(port)


def test_a_missing_command_is_reported(tmp_path: Path, port: int, caplog: pytest.LogCaptureFixture) -> None:
    with served({"fake": reader(port, ("no-such-command-c2m",))}, tmp_path):
        pass
    assert "could not start" in caplog.text


def test_the_server_is_stopped_when_the_stage_raises(tmp_path: Path, port: int) -> None:
    config = reader(port, (sys.executable, FAKE, str(port), MODEL))

    def interrupted() -> None:
        with served({"fake": config}, tmp_path):
            assert answering(config), diagnostics(config, tmp_path)
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        interrupted()
    assert gone(port)


def test_a_reader_without_a_serve_command_is_not_started(tmp_path: Path, port: int) -> None:
    with served({"fake": reader(port)}, tmp_path):
        assert not answering(reader(port))
    assert not (tmp_path / "logs").exists()


def test_a_group_left_with_only_zombies_is_stopped(
    tmp_path: Path, port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = reader(port, (sys.executable, FAKE, str(port), MODEL))
    killpg = os.killpg

    def zombies_only(pgid: int, sig: int) -> None:
        if sig == signal.SIGKILL:
            raise PermissionError(errno.EPERM, os.strerror(errno.EPERM))
        killpg(pgid, sig)

    with served({"fake": config}, tmp_path):
        assert answering(config), diagnostics(config, tmp_path)
        monkeypatch.setattr(os, "killpg", zombies_only)
    assert gone(port)


def test_a_server_ignoring_sigterm_is_killed(tmp_path: Path, port: int) -> None:
    config = reader(port, (sys.executable, FAKE, str(port), MODEL, "0", "stubborn"))
    with served({"fake": config}, tmp_path, grace_s=0.5):
        assert answering(config), diagnostics(config, tmp_path)
    assert gone(port)


def test_escalation_serves_its_readers_while_it_has_pages(tmp_path: Path, port: int) -> None:
    config = reader(port, (sys.executable, FAKE, str(port), MODEL))
    readers = {"fake": config, "unused": reader(free_port())}
    stage = EscalateStage(EscalateConfig(preference=("fake", BASE_READER)), readers, ParseConfig())
    assert stage.executor.session is not None
    pickle.dumps(stage)
    with stage.executor.session(StageContext(tmp_path, "run", {})):
        assert answering(config), diagnostics(config, tmp_path)
    assert gone(port)


def test_servers_that_share_a_command_start_it_once(tmp_path: Path, port: int) -> None:
    command = (sys.executable, FAKE, str(port), MODEL)
    with served({"first": reader(port, command), "second": reader(port, command)}, tmp_path):
        assert answering(reader(port)), diagnostics(reader(port), tmp_path)
    assert gone(port)
    assert [path.name for path in (tmp_path / "logs").iterdir()] == ["first.log"]


def model_stage(name: str, port: int) -> Stage:
    served_by = {
        "base_url": f"http://127.0.0.1:{port}/v1",
        "model": MODEL,
        "serve": (sys.executable, FAKE, str(port), MODEL),
        "serve_timeout_s": 30.0,
    }
    generator, judge = GeneratorConfig.model_validate(served_by), JudgeConfig.model_validate(served_by)
    asked = {"research": ExportProfile(questions=QuestionsConfig())}
    config = WorkspaceConfig(generator=generator, judge=judge, exports=asked)
    match name:
        case "synthesize":
            return build_synthesis_stages(config)[1]
        case "questions":
            return build_questions_stages(config)[1]
        case "vet":
            return VetStage(generator, VetConfig())
        case "judge":
            return JudgeStage(judge)
        case _:
            return QualityLabelStage(generator, QualityLabelConfig())


@pytest.mark.parametrize("name", ["synthesize", "questions", "vet", "judge", "quality_label"])
def test_each_model_stage_serves_its_model_while_it_has_work(tmp_path: Path, port: int, name: str) -> None:
    session = model_stage(name, port).executor.session
    assert session is not None
    with session(StageContext(tmp_path, "run", {})):
        assert answering(reader(port)), diagnostics(reader(port), tmp_path)
    assert gone(port)


def records(root: Path) -> list[Path]:
    return sorted((root / "logs").glob("*.serving.json"))


@pytest.mark.parametrize("ending", [signal.SIGTERM, signal.SIGHUP])
def test_a_signal_that_ends_c2m_stops_its_server_first(tmp_path: Path, port: int, ending: int) -> None:
    config = reader(port, (sys.executable, FAKE, str(port), MODEL))

    def ended_while_serving() -> None:
        with served({"fake": config}, tmp_path):
            assert answering(config), diagnostics(config, tmp_path)
            assert signal.getsignal(ending) != signal.SIG_DFL
            signal.raise_signal(ending)

    with handled(ending, signal.SIG_DFL), pytest.raises(SystemExit) as ended:
        ended_while_serving()
    assert ended.value.code == 128 + ending
    assert gone(port)
    assert not records(tmp_path)


def test_a_hangup_ignored_as_under_nohup_stays_ignored(tmp_path: Path, port: int) -> None:
    config = reader(port, (sys.executable, FAKE, str(port), MODEL))
    with handled(signal.SIGHUP, signal.SIG_IGN), served({"fake": config}, tmp_path):
        assert answering(config), diagnostics(config, tmp_path)
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    assert gone(port)


def test_a_ctrl_c_while_stopping_waits_until_every_server_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ports = (free_port(), free_port())
    configs = {
        f"fake-{index}": reader(each, (sys.executable, FAKE, str(each), MODEL, "0", "stubborn"))
        for index, each in enumerate(ports)
    }
    killpg = os.killpg

    def interrupted(pgid: int, sig: int) -> None:
        if sig == signal.SIGTERM:
            os.kill(os.getpid(), signal.SIGINT)
        killpg(pgid, sig)

    def interrupted_while_stopping() -> None:
        with served(configs, tmp_path, grace_s=0.5):
            assert all(answering(config) for config in configs.values()), diagnostics(
                configs["fake-0"], tmp_path
            )
            monkeypatch.setattr(os, "killpg", interrupted)

    with pytest.raises(KeyboardInterrupt):
        interrupted_while_stopping()
    assert all(gone(each, within_s=1.0) for each in ports)
    assert not records(tmp_path)


def test_a_stop_during_warm_up_ends_the_wait_and_the_server(tmp_path: Path, port: int) -> None:
    config = reader(port, (sys.executable, FAKE, str(port), MODEL, "30"), timeout_s=120)
    stop = threading.Event()
    threading.Timer(1.0, stop.set).start()
    began = time.monotonic()
    with serving({"fake": config}, StageContext(tmp_path, "run", {}, stop=stop)):
        assert not answering(config)
    assert time.monotonic() - began < 15
    assert not records(tmp_path)
    assert (tmp_path / "logs" / "fake.log").exists()


def test_a_stop_before_the_launch_starts_nothing(tmp_path: Path, port: int) -> None:
    config = reader(port, (sys.executable, FAKE, str(port), MODEL))
    stop = threading.Event()
    stop.set()
    with serving({"fake": config}, StageContext(tmp_path, "run", {}, stop=stop)):
        assert not answering(config)
    assert not (tmp_path / "logs").exists()


def test_a_server_left_by_a_killed_c2m_is_stopped_by_the_next_session(
    tmp_path: Path, port: int, caplog: pytest.LogCaptureFixture
) -> None:
    config = reader(port, (sys.executable, FAKE, str(port), MODEL))
    left_behind(tmp_path, "fake", config.base_url, MODEL, config.serve)
    assert answering(config), "a killed c2m runs no cleanup, so its server lives on"
    assert len(records(tmp_path)) == 1
    with served({}, tmp_path):
        pass
    assert gone(port)
    assert "stopping fake's server" in caplog.text
    assert not records(tmp_path)


def test_a_server_whose_c2m_still_runs_is_left_to_it(tmp_path: Path, port: int) -> None:
    config = reader(port, (sys.executable, FAKE, str(port), MODEL))
    with another_c2m(tmp_path, "fake", config.base_url, MODEL, config.serve) as other:
        assert stop_leftovers(tmp_path) == ()
        assert answering(config), diagnostics(config, tmp_path)
        other.terminate()
        assert other.wait(timeout=30) == 128 + signal.SIGTERM
    assert gone(port)
    assert not records(tmp_path)


def test_a_record_whose_process_is_another_one_now_is_dropped_without_a_signal(
    tmp_path: Path, port: int
) -> None:
    config = reader(port, (sys.executable, FAKE, str(port), MODEL))
    left_behind(tmp_path, "fake", config.base_url, MODEL, config.serve)
    [record] = records(tmp_path)
    left = json.loads(record.read_text())
    record.write_text(json.dumps({**left, "since": "Thu Jan  1 00:00:00 1970"}))
    try:
        assert stop_leftovers(tmp_path) == ()
        assert answering(config), "a process c2m cannot tell is its own is never signalled"
        assert not records(tmp_path)
    finally:
        os.killpg(left["pid"], signal.SIGKILL)
    assert gone(port)


def test_an_unreadable_record_is_dropped(tmp_path: Path) -> None:
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "fake-1.serving.json").write_text("{")
    assert stop_leftovers(tmp_path) == ()
    assert not records(tmp_path)


def test_a_kept_server_serves_each_session_and_stops_when_the_keeping_ends(tmp_path: Path, port: int) -> None:
    config = reader(port, (sys.executable, FAKE, str(port), MODEL))
    with kept():
        with served({"fake": config}, tmp_path):
            assert answering(config), diagnostics(config, tmp_path)
        assert answering(config), "kept past its session"
        with served({"fake": config}, tmp_path):
            assert len(records(tmp_path)) == 1, "the next session finds it serving and starts none"
    assert gone(port)
    assert not records(tmp_path)


def test_a_kept_server_is_stopped_when_the_keeping_is_interrupted(tmp_path: Path, port: int) -> None:
    config = reader(port, (sys.executable, FAKE, str(port), MODEL))

    def interrupted() -> None:
        with kept(), served({"fake": config}, tmp_path):
            assert answering(config), diagnostics(config, tmp_path)
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        interrupted()
    assert gone(port)
