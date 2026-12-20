import contextlib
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
from chaos_to_model.core.errors import ConfigError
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


def test_a_server_that_exits_fails_fast_with_status_and_log_tail(tmp_path: Path, port: int) -> None:
    config = reader(
        port,
        (sys.executable, "-c", "import sys; sys.stderr.write('boom: bad model\\n'); raise SystemExit(3)"),
        timeout_s=60,
    )
    entered = False
    started = time.monotonic()
    with pytest.raises(ConfigError) as caught, served({"fake": config}, tmp_path):
        entered = True
    assert not entered
    assert time.monotonic() - started < 30
    message = str(caught.value)
    assert "fake" in message
    assert "exited with status 3" in message
    assert "boom: bad model" in message
    assert not records(tmp_path)


def test_a_server_that_never_answers_fails_fast_at_the_timeout(tmp_path: Path, port: int) -> None:
    config = reader(
        port,
        (
            sys.executable,
            "-c",
            "import sys, time; print('warming up slowly', flush=True); time.sleep(30)",
        ),
        timeout_s=1,
    )
    entered = False
    with pytest.raises(ConfigError) as caught, served({"fake": config}, tmp_path):
        entered = True
    assert not entered
    message = str(caught.value)
    assert "did not answer within 1 s" in message
    assert f"{config.base_url} is unreachable" in message
    assert "warming up slowly" in message
    assert gone(port)
    assert not records(tmp_path)


def test_a_missing_command_fails_fast(tmp_path: Path, port: int) -> None:
    entered = False
    with (
        pytest.raises(ConfigError, match="could not start"),
        served({"fake": reader(port, ("no-such-command-c2m",))}, tmp_path),
    ):
        entered = True
    assert not entered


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


def test_a_missing_sidecar_command_fails_fast_with_sidecar_dir_guidance(
    tmp_path: Path, port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_sidecar = tmp_path / "empty-sidecar"
    empty_sidecar.mkdir()
    monkeypatch.setenv("C2M_SIDECAR_DIR", str(empty_sidecar))
    entered = False
    with (
        pytest.raises(ConfigError, match="C2M_SIDECAR_DIR"),
        served({"paddleocr-vl": reader(port, ("sidecar/serve.sh", "paddleocr-vl"))}, tmp_path),
    ):
        entered = True
    assert not entered


def test_a_non_executable_command_stops_prior_servers_and_raises_config_error(
    tmp_path: Path, port: int
) -> None:
    other_port = free_port()
    good = reader(port, (sys.executable, FAKE, str(port), MODEL))
    broken = tmp_path / "not-executable.sh"
    broken.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    broken.chmod(0o644)
    bad = reader(other_port, (str(broken),))
    with pytest.raises(ConfigError, match="could not start"), served({"good": good, "bad": bad}, tmp_path):
        pass
    assert gone(port)
    assert not records(tmp_path)


def test_two_servers_sharing_a_port_in_one_session_fail_fast_before_launch(tmp_path: Path, port: int) -> None:
    bulk = ReaderConfig(
        base_url=f"http://127.0.0.1:{port}/v1",
        model="stub/bulk",
        prompt="OCR:",
        license="MIT",
        serve=(sys.executable, FAKE, str(port), "stub/bulk"),
    )
    deep = ReaderConfig(
        base_url=f"http://127.0.0.1:{port}/v1",
        model="stub/deep",
        prompt="OCR:",
        license="MIT",
        serve=(sys.executable, FAKE, str(port), "stub/deep"),
    )
    entered = False
    with (
        pytest.raises(ConfigError, match=r"bulk.*stub/bulk") as caught,
        served({"bulk": bulk, "deep": deep}, tmp_path),
    ):
        entered = True
    assert not entered
    assert "deep" in str(caught.value)
    assert not (tmp_path / "logs").exists(), "neither server should spawn on an endpoint collision"


def test_an_external_listener_serving_another_model_blocks_auto_serve(
    tmp_path: Path, port: int, running: subprocess.Popen[bytes]
) -> None:
    other = ReaderConfig(
        base_url=f"http://127.0.0.1:{port}/v1",
        model="stub/different-model",
        prompt="OCR:",
        license="MIT",
        serve=(sys.executable, FAKE, str(port), "stub/different-model"),
    )
    entered = False
    with pytest.raises(ConfigError) as caught, served({"judge": other}, tmp_path):
        entered = True
    assert not entered
    message = str(caught.value)
    assert "judge" in message
    assert f"currently serving: {MODEL}" in message
    assert running.poll() is None, "the external listener must be left untouched"
    assert not (tmp_path / "logs").exists()


def test_log_tail_only_reports_output_from_the_failing_launch(tmp_path: Path, port: int) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "fake.log").write_text("stale failure from yesterday\n", encoding="utf-8")
    config = reader(
        port,
        (sys.executable, "-c", "import sys; print('fresh crash line', flush=True); sys.exit(2)"),
    )
    with pytest.raises(ConfigError) as caught, served({"fake": config}, tmp_path):
        pass
    message = str(caught.value)
    assert "fresh crash line" in message
    assert "stale failure from yesterday" not in message


def test_stop_gives_child_processes_their_full_sigterm_grace_window(tmp_path: Path, port: int) -> None:
    graceful_marker = tmp_path / "child-graceful.txt"
    wrapper = tmp_path / "pair_wrapper.py"
    wrapper.write_text(
        f"""
import signal, subprocess, sys, time
from pathlib import Path

child_code = '''
import signal, sys, time
from pathlib import Path

def on_term(_sig, _frame):
    time.sleep(0.35)
    Path({str(graceful_marker)!r}).write_text("clean-exit", encoding="utf-8")
    sys.exit(0)

signal.signal(signal.SIGTERM, on_term)
while True:
    time.sleep(0.1)
'''
child = subprocess.Popen([sys.executable, "-c", child_code])
reader = subprocess.Popen([sys.executable, {FAKE!r}, str({port}), {MODEL!r}])

def on_term(_sig, _frame):
    reader.terminate()
    reader.wait()
    sys.exit(0)

signal.signal(signal.SIGTERM, on_term)
reader.wait()
""",
        encoding="utf-8",
    )
    config = reader(port, (sys.executable, str(wrapper)))
    with served({"fake": config}, tmp_path, grace_s=5.0):
        assert answering(config), diagnostics(config, tmp_path)
    assert gone(port)
    assert graceful_marker.read_text(encoding="utf-8") == "clean-exit"


def test_stop_leftovers_terminates_orphaned_children_after_leader_death(tmp_path: Path) -> None:
    child_pid_file = tmp_path / "child.pid"
    leader = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import subprocess, sys, time; from pathlib import Path; "
                f"c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                f"Path({str(child_pid_file)!r}).write_text(str(c.pid), encoding='utf-8'); "
                "time.sleep(0.2)"
            ),
        ],
        start_new_session=True,
    )
    pgid = leader.pid
    try:
        since_shown = subprocess.run(
            ("/bin/ps", "-o", "lstart=", "-p", str(pgid)),
            capture_output=True,
            text=True,
            check=False,
            env={"LC_ALL": "C"},
        )
        leader_since = since_shown.stdout.strip()
        if sys.platform == "linux":
            stat = Path(f"/proc/{pgid}/stat").read_text(encoding="utf-8", errors="replace")
            leader_since = stat.rpartition(")")[2].split()[19]
        leader.wait(timeout=10)
        deadline = time.monotonic() + 5.0
        while not child_pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        child_pid = int(child_pid_file.read_text(encoding="utf-8"))
        os.kill(child_pid, 0)
        logs = tmp_path / "logs"
        logs.mkdir()
        record_path = logs / f"paddleocr-vl-{pgid}.serving.json"
        record_path.write_text(
            json.dumps(
                {
                    "name": "paddleocr-vl",
                    "pid": pgid,
                    "since": leader_since,
                    "by": 99999999,
                    "by_since": "Thu Jan  1 00:00:00 1970",
                    "serve": ["sidecar/serve.sh", "paddleocr-vl"],
                }
            ),
            encoding="utf-8",
        )
        assert stop_leftovers(tmp_path, grace_s=2.0) == ("paddleocr-vl",)
        assert not records(tmp_path)
        with pytest.raises(ProcessLookupError):
            os.killpg(pgid, 0)
    finally:
        with contextlib.suppress(OSError):
            os.killpg(pgid, signal.SIGKILL)


def test_fake_paddle_pair_aborts_quickly_under_served_when_vlm_crashes(tmp_path: Path, port: int) -> None:
    vlm_port = free_port()
    page_reader_script = Path(__file__).resolve().parents[2] / "sidecar" / "paddle" / "page_reader.py"
    launcher = tmp_path / "fake_paddle_pair.sh"
    launcher.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
{sys.executable} -c "import sys; sys.stderr.write('vlm crash: OOM\\n'); sys.exit(1)" &
vlm_pid=$!
exec {sys.executable} {page_reader_script} \
  --host 127.0.0.1 --port {port} \
  --vlm-url http://127.0.0.1:{vlm_port}/ \
  --model {MODEL} --vlm-timeout 900 --vlm-pid "$vlm_pid"
""",
        encoding="utf-8",
    )
    launcher.chmod(0o755)
    config = reader(port, (str(launcher),), timeout_s=900.0)
    began = time.monotonic()
    with pytest.raises(ConfigError) as caught, served({"paddleocr-vl": config}, tmp_path):
        pass
    elapsed = time.monotonic() - began
    assert elapsed < 3.0, f"expected fast abort on VLM crash, waited {elapsed:.2f}s"
    message = str(caught.value)
    assert "paddleocr-vl" in message
    assert "vlm crash: OOM" in message or "exited before answering" in message
    assert not records(tmp_path)
