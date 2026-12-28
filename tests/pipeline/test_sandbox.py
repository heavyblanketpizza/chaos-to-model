import errno
import os
import signal
import socket
import sys
import time
from collections.abc import Generator
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from chaos_to_model.adapters.metadata import read_metadata
from chaos_to_model.adapters.sniff import MediaType
from chaos_to_model.config import IngestConfig, RunnerConfig, SandboxConfig
from chaos_to_model.core.errors import ParseError, WorkerCrashedError
from chaos_to_model.core.rights import Rights, RightsPolicy, RightsStatus
from chaos_to_model.pipeline.fingerprint import collect_fingerprint
from chaos_to_model.pipeline.protocol import Job, WorkerError
from chaos_to_model.pipeline.runner import Runner
from chaos_to_model.pipeline.sandbox import Sandbox
from chaos_to_model.pipeline.stage import ExecutorSpec, Stage
from chaos_to_model.stages.ingest import IngestStage
from chaos_to_model.store.rows import DocumentRow, HeadRow, LedgerRow, PageRow
from chaos_to_model.store.tables import TableStore
from tests import corpus
from tests.pdfs import make_pdf, xmp_packet
from tests.pipeline.fakes import (
    CountingStage,
    CrashingStage,
    ForgingStage,
    HangingStage,
    RaisingStage,
    SandboxedStage,
    executed,
)

pytestmark = pytest.mark.darwin

FINGERPRINT = {"python": "3.13"}
_STRINGS = TypeAdapter(dict[str, str])
_DENIED = errno.errorcode[errno.EPERM]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    TableStore(tmp_path).create_all()
    return tmp_path


def sandbox(root: Path, *readable: Path, enabled: bool = True, unit_timeout_s: float = 60.0) -> Sandbox:
    config = SandboxConfig(enabled=enabled, unit_timeout_s=unit_timeout_s)
    return Sandbox(config, (root / "objects", root / "tables", *readable), ())


def runner(root: Path, *stages: Stage, sandbox: Sandbox | None) -> Runner:
    fingerprint = {**collect_fingerprint({}), **FINGERPRINT}
    return Runner(root, stages, RunnerConfig(), fingerprint, argv=("test",), sandbox=sandbox)


def ledger(root: Path) -> dict[str, LedgerRow]:
    return {entry.unit_key: entry for entry in TableStore(root).rows("ledger", LedgerRow)}


def pages(root: Path) -> list[int]:
    return sorted(row.page_no for row in TableStore(root).rows("pages", PageRow))


def attempts(target: str) -> dict[str, str]:
    def attempt(action: object) -> str:
        try:
            action()  # pyright: ignore[reportCallIssue]
        except OSError as error:
            return errno.errorcode.get(error.errno or 0, type(error).__name__)
        return "ok"

    return {
        "connect": attempt(lambda: socket.create_connection(("192.0.2.1", 9), timeout=1.0).close()),
        "list_home": attempt(lambda: list(Path.home().iterdir())),
        "read_outside": attempt(lambda: Path(target).read_bytes()),
        "write_outside": attempt(lambda: Path(target).with_suffix(".tmp").write_text("x")),
        "write_scratch": attempt(lambda: Path("scratch.tmp").write_text("x")),
    }


@pytest.fixture(scope="module")
def confined(tmp_path_factory: pytest.TempPathFactory) -> Generator[Sandbox]:
    base = tmp_path_factory.mktemp("confined")
    TableStore(base).create_all()
    with sandbox(base) as live:
        yield live


def test_a_confined_worker_is_denied_the_network_and_everything_outside_its_allowance(
    confined: Sandbox, tmp_path: Path
) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("not for workers")
    seen = confined.call(attempts, str(secret), decode=_STRINGS.validate_python)
    assert seen == {
        "connect": _DENIED,
        "list_home": _DENIED,
        "read_outside": _DENIED,
        "write_outside": _DENIED,
        "write_scratch": "ok",
    }
    assert not secret.with_suffix(".tmp").exists()


def test_a_disabled_sandbox_runs_workers_unconfined(root: Path, tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("readable when unconfined")
    with sandbox(root, enabled=False) as unconfined:
        seen = unconfined.call(attempts, str(secret), decode=_STRINGS.validate_python)
    assert (seen["read_outside"], seen["list_home"]) == ("ok", "ok")
    secret.with_suffix(".tmp").unlink()


def raise_parse_error() -> None:
    raise ParseError("docling could not read it")


def divide_by_zero() -> float:
    return 1 / 0


def test_call_raises_what_the_worker_raised(confined: Sandbox) -> None:
    with pytest.raises(ParseError, match="could not read it"):
        confined.call(raise_parse_error, decode=lambda value: value)
    with pytest.raises(WorkerError, match="ZeroDivisionError") as caught:
        confined.call(divide_by_zero, decode=TypeAdapter(float).validate_python)
    assert "divide_by_zero" in caught.value.traceback


def authors_of(path: str) -> list[str]:
    return list(read_metadata(Path(path), MediaType.PDF).authors)


def test_pypdf_reads_the_catalogs_xmp_inside_the_sandbox(root: Path, tmp_path: Path) -> None:
    def creator(name: str) -> str:
        return (
            '<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:creator><rdf:Seq>'
            f"<rdf:li>{name}</rdf:li></rdf:Seq></dc:creator></rdf:Description>"
        )

    (tmp_path / "novel.pdf").write_bytes(
        make_pdf(["Page"], xmp=creator("김가람"), image_xmp=xmp_packet(creator("Photographer")))
    )
    with sandbox(root, tmp_path) as live:
        found = live.call(
            authors_of, str(tmp_path / "novel.pdf"), decode=TypeAdapter(list[str]).validate_python
        )
    assert found == ["김가람"], "the packet scan, which would find the photographer, is only the fallback"


def test_units_run_in_workers_and_land_as_they_would_inline(root: Path) -> None:
    with sandbox(root) as live:
        report = runner(root, SandboxedStage(6, workers=2), sandbox=live).run()
    [stage] = report.stages
    assert (stage.executed, stage.failed) == (6, 0)
    assert pages(root) == [1, 2, 3, 4, 5, 6]
    assert {entry.status for entry in ledger(root).values()} == {"ok"}


def test_a_crashing_unit_is_a_permanent_failure_and_the_run_continues(root: Path) -> None:
    with sandbox(root) as live:
        report = runner(root, CrashingStage(4, at=1, workers=2), sandbox=live).run()
    [stage] = report.stages
    assert (stage.executed, stage.failed, stage.transient_failed) == (4, 1, 0)
    crashed = ledger(root)["unit-1"]
    assert (crashed.status, crashed.error_code, crashed.retryable) == ("failed", "crashed", False)
    assert "SIGSEGV" in str(crashed.error_message)
    assert pages(root) == [1, 3, 4]
    assert report.exit_code == 1


def test_a_hanging_unit_is_killed_at_the_deadline(root: Path) -> None:
    clock = time.perf_counter()
    with sandbox(root, unit_timeout_s=1.0) as live:
        report = runner(root, HangingStage(3, at=0), sandbox=live).run()
    assert time.perf_counter() - clock < 30, "the deadline, not the hang, decided how long this took"
    [stage] = report.stages
    assert (stage.executed, stage.failed) == (3, 1)
    hung = ledger(root)["unit-0"]
    assert (hung.error_code, hung.retryable) == ("hung", False)
    assert "1 s" in str(hung.error_message)
    assert pages(root) == [2, 3]


def test_unit_errors_and_bugs_cross_the_pipe_with_their_meaning(
    root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with sandbox(root) as live:
        report = runner(root, RaisingStage(3, {0: "permanent", 1: "bug"}), sandbox=live).run()
    assert (report.stages[0].executed, report.stages[0].failed) == (3, 2)
    entries = ledger(root)
    permanent, bug = entries["unit-0"], entries["unit-1"]
    assert (permanent.error_code, permanent.error_message) == ("parse_error", "bad document")
    assert (bug.error_code, bug.error_message) == ("internal", "RuntimeError: unexpected bug")
    assert bug.traceback_sha256 is not None
    assert 'raise RuntimeError("unexpected bug")' in caplog.text, "the worker's traceback, logged here"


def test_a_worker_may_write_only_its_own_units_results(root: Path) -> None:
    with sandbox(root) as live:
        report = runner(root, ForgingStage(3), sandbox=live).run()
    assert report.stages[0].failed == 3
    found = ledger(root)
    assert {found[unit].error_code for unit in ("unit-0", "unit-1", "unit-2")} == {"internal"}
    assert "rights" in str(found["unit-0"].error_message)
    assert "own unit" in str(found["unit-1"].error_message)
    assert "own unit" in str(found["unit-2"].error_message)
    assert TableStore(root).rows("heads", HeadRow) == []


def test_without_a_sandbox_a_sandboxed_stage_runs_inline(root: Path) -> None:
    log = root / "log"
    stage = CountingStage(3, log, executor=ExecutorSpec(kind="sandbox"))
    report = runner(root, stage, sandbox=None).run()
    assert report.stages[0].executed == 3
    assert executed(log) == ["unit-0", "unit-1", "unit-2"], "written by this process: no worker ran"


def test_a_stop_awaits_only_the_running_units(root: Path) -> None:
    done = 0

    def stopping() -> bool:
        return done >= 1

    with sandbox(root) as live, live.pool(1) as pool:
        jobs = ((index, Job(len, ("abc",))) for index in range(5))
        for finished in pool.run(
            jobs, lambda _, value: TypeAdapter(int).validate_python(value), stopping=stopping
        ):
            assert finished.outcome == 3
            done += 1
    assert done == 1


def test_a_worker_that_cannot_start_leaves_its_unit_to_a_later_run(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("chaos_to_model.pipeline.sandbox._STARTUP_S", 0.0)
    with sandbox(root) as live:
        runner(root, SandboxedStage(1), sandbox=live).run()
    entry = ledger(root)["unit-0"]
    assert (entry.error_code, entry.retryable) == ("model_unavailable", True), "never the document's fault"


def test_a_worker_that_died_idle_is_replaced(confined: Sandbox) -> None:
    pid = confined.call(os.getpid, decode=TypeAdapter(int).validate_python)
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    assert confined.call(len, "abcd", decode=TypeAdapter(int).validate_python) == 4


def test_ingest_sniffs_and_triages_in_the_sandbox_but_stores_from_here(root: Path, tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    corpus.born_digital_pdf(inbox / "book.pdf")
    corpus.encrypted_pdf(inbox / "locked.pdf")
    with sandbox(root, inbox) as live:
        stage = IngestStage(
            IngestConfig(), [inbox], Rights(status=RightsStatus.UNKNOWN), RightsPolicy(), sandbox=live
        )
        report = runner(root, stage, sandbox=live).run()
    assert (report.stages[0].executed, report.stages[0].failed) == (2, 0)
    documents = TableStore(root).rows("documents", DocumentRow)
    verdicts = sorted((row.triage.verdict, row.triage.reason) for row in documents)
    assert verdicts == [("accepted", None), ("quarantined", "encrypted")]
    assert len(list((root / "objects").rglob("*"))) > 0, "the accepted original was stored by this process"


def _noisy_worker() -> str:
    os.write(1, b"NOISE_FD1\n")
    os.write(2, b"NOISE_FD2\n")
    sys.stdout.write("NOISE_STDOUT\n")
    sys.stdout.flush()
    for index in range(200):
        sys.stderr.write(f"NOISE_STDERR_{index:03d}_" + ("x" * 80) + "\n")
    sys.stderr.flush()
    return "quiet"


def _noisy_crash() -> None:
    sys.stderr.write("\x1b[31mfatal native error: corrupt xref table\x1b[0m\n")
    sys.stderr.flush()
    os._exit(7)


def _sleep_and_return(seconds: float) -> str:
    time.sleep(seconds)
    return "done"


def test_worker_stdout_and_stderr_do_not_leak_to_parent_fd2(
    root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    capfd.readouterr()
    with sandbox(root) as live:
        result = live.call(_noisy_worker, decode=TypeAdapter(str).validate_python)
    captured = capfd.readouterr()
    assert result == "quiet"
    assert captured.out == ""
    assert captured.err == ""


def test_crashing_worker_includes_sanitized_stderr_tail(root: Path) -> None:
    with sandbox(root) as live, pytest.raises(WorkerCrashedError) as caught:
        live.call(_noisy_crash, decode=lambda value: value)
    message = str(caught.value)
    assert "exit status 7" in message
    assert "fatal native error: corrupt xref table" in message
    assert "\x1b" not in message


def test_worker_pool_polls_stopping_during_long_unit(root: Path) -> None:
    polls: list[float] = []

    def stopping() -> bool:
        polls.append(time.monotonic())
        return False

    with sandbox(root, unit_timeout_s=60.0) as live, live.pool(1) as pool:
        results = list(
            pool.run(
                [(0, Job(_sleep_and_return, (0.7,)))],
                lambda _, value: TypeAdapter(str).validate_python(value),
                stopping=stopping,
            )
        )
    assert len(results) == 1
    assert results[0].outcome == "done", "early poll wakeups must not kill an active worker"
    assert len(polls) >= 3, f"expected 0.25s poll slices during 0.7s unit, saw {len(polls)} polls"


def _selected_env() -> dict[str, str]:
    keys = ("XDG_CACHE_HOME", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")
    return {key: os.environ[key] for key in keys if key in os.environ}


def test_unconfined_worker_receives_cache_and_gpu_environment(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = str(tmp_path / "cache")
    monkeypatch.setenv("XDG_CACHE_HOME", cache_dir)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/cuda/lib64")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "0")
    with sandbox(root, enabled=False) as unconfined:
        seen = unconfined.call(_selected_env, decode=_STRINGS.validate_python)
    assert seen == {
        "XDG_CACHE_HOME": cache_dir,
        "LD_LIBRARY_PATH": "/opt/cuda/lib64",
        "CUDA_VISIBLE_DEVICES": "0",
        "NVIDIA_VISIBLE_DEVICES": "0",
    }
