import json
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import ClassVar

import pytest

from chaos_to_model.adapters.generator import probe_model
from chaos_to_model.adapters.serving import kept, served
from chaos_to_model.config import ReaderConfig, RunnerConfig
from chaos_to_model.core.digest import Digest
from chaos_to_model.core.errors import ConfigError, WorkspaceLockedError
from chaos_to_model.pipeline.events import StageEvent, StageEventSink
from chaos_to_model.pipeline.keys import computation_key
from chaos_to_model.pipeline.lock import workspace_lock
from chaos_to_model.pipeline.runner import Runner
from chaos_to_model.pipeline.stage import ExecutorSpec, Output, Stage, StageContext, Unit
from chaos_to_model.store.rows import EventRow, HeadRow, LedgerRow, ObjectRow, PageRow, RunRow
from chaos_to_model.store.tables import TableName, TableStore
from tests.pipeline.fakes import (
    AbortedWhileBusyStage,
    CountingStage,
    DoubleInterruptStage,
    FakeConfig,
    FlakyStage,
    InterruptingStage,
    MixedFailureStage,
    SecondStage,
    SlowInterruptingStage,
    StoppingProbeStage,
    executed,
)
from tests.served import free_port, gone

FINGERPRINT = {"python": "3.13"}
_FAKE_READER = str(Path(__file__).parent.parent / "fake_reader.py")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    TableStore(tmp_path).create_all()
    return tmp_path


@pytest.fixture
def log(root: Path) -> Path:
    return root / "log"


def runner(root: Path, *stages: Stage, config: RunnerConfig | None = None) -> Runner:
    return Runner(root, stages, config or RunnerConfig(), FINGERPRINT, config_json="{}", argv=("test",))


def pages(root: Path) -> list[PageRow]:
    return TableStore(root).rows("pages", PageRow)


def heads(root: Path) -> dict[str, str]:
    return {head.key: head.producer for head in TableStore(root).rows("heads", HeadRow)}


def test_first_run_executes_every_unit(root: Path, log: Path) -> None:
    report = runner(root, CountingStage(3, log)).run()
    assert executed(log) == ["unit-0", "unit-1", "unit-2"]
    [stage] = report.stages
    assert (stage.executed, stage.cached, stage.failed) == (3, 0, 0)
    assert len(pages(root)) == 3
    assert report.exit_code == 0


def test_a_session_is_held_around_the_units_and_only_when_there_are_some(root: Path, log: Path) -> None:
    @contextmanager
    def session(ctx: StageContext) -> Generator[None]:
        assert ctx.root == root
        with log.open("a") as stream:
            stream.write("open\n")
        try:
            yield
        finally:
            with log.open("a") as stream:
                stream.write("close\n")

    stage = CountingStage(2, log, executor=ExecutorSpec(session=session))
    runner(root, stage).run()
    assert executed(log) == ["open", "unit-0", "unit-1", "close"]
    runner(root, stage).run()
    assert executed(log) == ["open", "unit-0", "unit-1", "close"], "a stage with nothing to do opens none"


def test_readiness_is_asked_before_a_stages_first_unit_and_only_when_it_has_some(
    root: Path, log: Path
) -> None:
    def ready(stage: Stage) -> None:
        with log.open("a") as stream:
            stream.write(f"ready {stage.name}\n")

    stage = CountingStage(2, log)
    runner(root, stage).run(ready=ready)
    assert executed(log) == ["ready counting", "unit-0", "unit-1"]
    runner(root, stage).run(ready=ready)
    assert executed(log) == ["ready counting", "unit-0", "unit-1"], (
        "a stage with nothing to do asks for nothing"
    )

    def refused(stage: Stage) -> None:
        raise ConfigError(f"{stage.name} is not ready")

    with pytest.raises(ConfigError, match="counting is not ready"):
        runner(root, CountingStage(3, log)).run(ready=refused)
    assert executed(log) == ["ready counting", "unit-0", "unit-1"], "no unit runs when it is refused"


def test_rerun_executes_zero(root: Path, log: Path) -> None:
    runner(root, CountingStage(3, log)).run()
    report = runner(root, CountingStage(3, log)).run()
    assert executed(log) == ["unit-0", "unit-1", "unit-2"]
    assert (report.stages[0].executed, report.stages[0].cached) == (0, 3)


def test_cache_key_is_the_computation_key(root: Path) -> None:
    runner(root, CountingStage(1, root / "log")).run()
    [entry] = TableStore(root).rows("ledger", LedgerRow)
    expected = computation_key("counting", 1, FakeConfig(), {"index": 0}, FINGERPRINT)
    assert entry.cache_key == expected
    assert heads(root) == {"unit-0": expected}


def test_config_change_reexecutes_then_rollback_is_cache_hit_and_moves_heads(root: Path, log: Path) -> None:
    runner(root, CountingStage(2, log)).run()
    original = heads(root)
    runner(root, CountingStage(2, log, FakeConfig(variant=1))).run()
    changed = heads(root)
    assert changed != original
    assert len(executed(log)) == 4

    report = runner(root, CountingStage(2, log)).run()
    assert len(executed(log)) == 4, "rolling back must not execute anything"
    assert report.stages[0].cached == 2
    assert heads(root) == original
    assert len(pages(root)) == 4, "both generations stay stored"


def test_commits_in_batches(root: Path) -> None:
    runner(root, CountingStage(5, root / "log"), config=RunnerConfig(commit_every_units=2)).run()
    assert TableStore(root).dataset("ledger").version >= 4
    assert len(TableStore(root).rows("ledger", LedgerRow)) == 5


def test_crash_between_data_and_ledger_recovers_without_duplicates(
    root: Path, log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = TableStore.insert_if_absent

    def crash_on_ledger(self: TableStore, name: TableName, rows: Sequence[ObjectRow | EventRow]) -> int:
        if name == "ledger" and rows:
            raise OSError("disk vanished")
        return real(self, name, rows)

    monkeypatch.setattr(TableStore, "insert_if_absent", crash_on_ledger)
    with pytest.raises(OSError, match="disk vanished"):
        runner(root, CountingStage(3, log)).run()
    assert len(pages(root)) == 3
    assert TableStore(root).rows("ledger", LedgerRow) == []

    monkeypatch.setattr(TableStore, "insert_if_absent", real)
    report = runner(root, CountingStage(3, log)).run()
    assert report.stages[0].executed == 3
    assert len(pages(root)) == 3, "re-executed rows are the same objects, not duplicates"
    assert len(TableStore(root).rows("ledger", LedgerRow)) == 3


def test_transient_failure_pending_next_run(root: Path, log: Path) -> None:
    first = runner(root, FlakyStage(3, log, {1}, "transient")).run()
    assert (first.stages[0].executed, first.stages[0].failed) == (3, 1)
    assert first.exit_code == 1
    second = runner(root, FlakyStage(3, log, set(), "transient")).run()
    assert (second.stages[0].executed, second.stages[0].cached) == (1, 2)
    assert second.exit_code == 0


def test_permanent_failure_needs_retry_flag(root: Path, log: Path) -> None:
    runner(root, FlakyStage(2, log, {0}, "permanent")).run()
    again = runner(root, FlakyStage(2, log, {0}, "permanent")).run()
    assert (again.stages[0].executed, again.stages[0].skipped) == (0, 1)
    retried = runner(root, FlakyStage(2, log, set(), "permanent")).run(retry_failed=True)
    assert retried.stages[0].executed == 1
    assert executed(log).count("unit-0") == 2


def test_failure_ledger_row_carries_code(root: Path) -> None:
    runner(root, FlakyStage(1, root / "log", {0}, "permanent")).run()
    [entry] = TableStore(root).rows("ledger", LedgerRow)
    assert (entry.status, entry.error_code) == ("failed", "parse_error")
    assert (entry.retryable, entry.error_message) == (False, "bad document")
    assert entry.heads == ()


def test_internal_error_recorded_with_traceback_digest(root: Path, caplog: pytest.LogCaptureFixture) -> None:
    runner(root, FlakyStage(1, root / "log", {0}, "bug")).run()
    [entry] = TableStore(root).rows("ledger", LedgerRow)
    assert entry.error_code == "internal"
    assert entry.traceback_sha256 is not None
    assert len(entry.traceback_sha256) == 64
    assert "unexpected bug" in caplog.text


def test_circuit_breaker_trips_after_five_and_halts_downstream_stages(root: Path, log: Path) -> None:
    ready_seen: list[str] = []
    report = runner(
        root, FlakyStage(20, log, set(range(20)), "transient"), SecondStage(1, root / "log2")
    ).run(ready=lambda stage: ready_seen.append(stage.name))
    assert [stage.name for stage in report.stages] == ["flaky"]
    [flaky] = report.stages
    assert (flaky.tripped, flaky.executed, len(executed(log))) == (True, 5, 5)
    assert ready_seen == ["flaky"]
    assert not (root / "log2").exists(), "downstream stages must execute 0 units after a breaker trip"
    assert report.exit_code == 1


def test_circuit_breaker_resets_on_success(root: Path) -> None:
    report = runner(root, FlakyStage(10, root / "log", {0, 1, 2, 3, 5, 6, 7, 8}, "transient")).run()
    assert not report.stages[0].tripped


def test_interrupted_units_do_not_trip_the_breaker(root: Path) -> None:
    report = runner(root, MixedFailureStage(6, root / "log", dict.fromkeys(range(6), "interrupted"))).run()
    stage = report.stages[0]
    assert not stage.tripped, "Ctrl-C with units in flight is no server outage"
    assert (stage.executed, stage.transient_failed) == (6, 6)


def test_second_writer_gets_locked_error(root: Path) -> None:
    with workspace_lock(root), pytest.raises(WorkspaceLockedError, match="locked"):
        runner(root, CountingStage(1, root / "log")).run()


def test_sigint_commits_buffer_and_reports_interrupted(root: Path, log: Path) -> None:
    report = runner(root, InterruptingStage(5, log, at=1)).run()
    assert report.interrupted
    assert report.exit_code == 130
    assert executed(log) == ["unit-0", "unit-1"]
    assert len(TableStore(root).rows("ledger", LedgerRow)) == 2
    resumed = runner(root, CountingStage(5, log)).run()
    assert resumed.stages[0].executed == 5, "a different stage name has its own ledger"


def test_until_and_only(root: Path) -> None:
    first, second = CountingStage(1, root / "a"), SecondStage(1, root / "b")
    assert [stage.name for stage in runner(root, first, second).run(until="counting").stages] == ["counting"]
    assert [stage.name for stage in runner(root, first, second).run(only="second").stages] == ["second"]
    with pytest.raises(ConfigError, match="no stage named 'nope'"):
        runner(root, first, second).run(only="nope")


def test_limit(root: Path) -> None:
    report = runner(root, CountingStage(5, root / "log")).run(limit=2)
    assert report.stages[0].executed == 2


def test_outstanding_zero_after_full_run(root: Path) -> None:
    stages = (FlakyStage(3, root / "log", {2}, "transient"),)
    assert runner(root, *stages).outstanding() == {"flaky": 3}
    runner(root, *stages).run()
    assert runner(root, *stages).outstanding() == {"flaky": 1}
    runner(root, FlakyStage(3, root / "log", set(), "transient")).run()
    assert runner(root, *stages).outstanding() == {"flaky": 0}


def test_permanent_failures_are_not_outstanding(root: Path) -> None:
    stage = FlakyStage(2, root / "log", {0}, "permanent")
    runner(root, stage).run()
    assert runner(root, stage).outstanding() == {"flaky": 0}


def test_threads_match_inline(root: Path, log: Path) -> None:
    report = runner(root, CountingStage(6, log, executor=ExecutorSpec(kind="threads", workers=3))).run()
    assert report.stages[0].executed == 6
    assert sorted(executed(log)) == [f"unit-{i}" for i in range(6)]
    assert len(pages(root)) == 6


def test_run_row_recorded(root: Path) -> None:
    report = runner(root, CountingStage(2, root / "log")).run()
    [run] = TableStore(root).rows("runs", RunRow)
    assert run.run_id == report.run_id
    assert run.argv == ("test",)
    assert run.ended_at is not None
    assert json.loads(run.counts_json)["counting"]["executed"] == 2


def test_progress_callback(root: Path) -> None:
    seen: list[tuple[str, int, int]] = []

    def record(stage: str, done: int, total: int) -> None:
        seen.append((stage, done, total))

    Runner(root, (CountingStage(3, root / "log"),), RunnerConfig(), FINGERPRINT, on_progress=record).run()
    assert seen[-1] == ("counting", 3, 3)


def test_heads_no_unit_produces_any_more_are_retracted(root: Path) -> None:
    runner(root, CountingStage(3, root / "log")).run()
    assert set(heads(root)) == {"unit-0", "unit-1", "unit-2"}
    runner(root, CountingStage(2, root / "log")).run()
    assert set(heads(root)) == {"unit-0", "unit-1"}
    assert len(pages(root)) == 3, "rows stay stored; only the ref goes"


def test_partial_and_interrupted_runs_retract_nothing(root: Path) -> None:
    runner(root, CountingStage(3, root / "log")).run()
    runner(root, CountingStage(2, root / "log", FakeConfig(variant=1))).run(limit=1)
    assert set(heads(root)) == {"unit-0", "unit-1", "unit-2"}
    runner(root, InterruptingStage(1, root / "log2", at=0)).run()
    assert set(heads(root)) == {"unit-0", "unit-1", "unit-2"}


def test_failed_units_lose_their_stale_heads(root: Path) -> None:
    runner(root, CountingStage(2, root / "log")).run()
    runner(root, FlakyStage(2, root / "log", {1}, "permanent")).run()
    assert set(heads(root)) == {"unit-0"}, "unit-1's head pointed at a result from older inputs"


def test_second_interrupt_aborts_at_once_and_leaves_the_workspace_consistent(root: Path, log: Path) -> None:
    with pytest.raises(KeyboardInterrupt):
        runner(root, DoubleInterruptStage(5, log, at=1)).run()
    with workspace_lock(root):
        pass
    assert runner(root, CountingStage(5, log)).run().exit_code == 0


def test_a_stopping_pool_cancels_the_units_it_has_not_started(root: Path, log: Path) -> None:
    stage = SlowInterruptingStage(6, log, ExecutorSpec(kind="threads", workers=2))
    report = runner(root, stage).run()
    assert report.interrupted
    assert sorted(executed(log)) == ["unit-0", "unit-1"], (
        "only the in-flight units finish; queued units never start"
    )


def test_a_second_interrupt_leaves_a_busy_pool_at_once_and_starts_nothing_queued(
    root: Path, log: Path
) -> None:
    release = threading.Event()
    stage = AbortedWhileBusyStage(6, log, release, held_s=5.0)
    began = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            runner(root, stage).run()
        aborted_in = time.monotonic() - began
    finally:
        release.set()
    assert aborted_in < 2.5, "it did not wait for unit-1, busy for 5 s"
    assert sorted(line for line in executed(log) if line.startswith("start")) == [
        "start unit-0",
        "start unit-1",
    ]


def test_context_stopping_set_on_interrupt(root: Path, log: Path) -> None:
    report = runner(root, StoppingProbeStage(1, log)).run()
    assert report.interrupted
    assert executed(log) == ["before=False", "after=True", "unit-0"]


def test_a_pickled_context_never_stops() -> None:
    stop = threading.Event()
    ctx = StageContext(Path(), "run", FINGERPRINT, stop=stop)
    stop.set()
    assert ctx.stopping()
    copy = pickle.loads(pickle.dumps(ctx))  # noqa: S301
    assert not copy.stopping()
    assert (copy.root, copy.run_id, copy.fingerprint) == (ctx.root, ctx.run_id, ctx.fingerprint)


_SECOND_SIGINT_SUBPROCESS = """
import sys
import threading
import time
from pathlib import Path
from typing import ClassVar

from chaos_to_model.config import RunnerConfig
from chaos_to_model.core.digest import Digest
from chaos_to_model.pipeline.runner import Runner
from chaos_to_model.pipeline.stage import ExecutorSpec, Output, StageContext, Unit
from tests.pipeline.fakes import FakeConfig


class BlockingStage:
    name: ClassVar[str] = "blocking"
    version: ClassVar[int] = 1
    fingerprint_keys: ClassVar[tuple[str, ...]] = ("python",)
    owns: ClassVar[tuple[str, ...]] = ()

    def __init__(self) -> None:
        self.config = FakeConfig()
        self.executor = ExecutorSpec(kind="threads", workers=2)
        self._lock = threading.Lock()
        self._started = 0

    def pending(self, ctx: StageContext):
        del ctx
        for index in range(4):
            yield Unit(key=f"unit-{index}", inputs={"index": index})

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        del unit, key, ctx
        with self._lock:
            self._started += 1
            if self._started == 2:
                print("ready", flush=True)
        time.sleep(30.0)
        return Output()


root = Path(sys.argv[1])
try:
    Runner(root, (BlockingStage(),), RunnerConfig(), {"python": "3.13"}).run()
except KeyboardInterrupt:
    sys.exit(130)
"""


def test_second_ctrl_c_on_threaded_stage_exits_process_immediately(root: Path) -> None:
    process = subprocess.Popen(
        [sys.executable, "-c", _SECOND_SIGINT_SUBPROCESS, str(root)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        assert process.stderr is not None
        assert process.stdout.readline() == "ready\n"
        process.send_signal(signal.SIGINT)
        notice = process.stderr.readline()
        assert "Stopping after in-flight units finish; press Ctrl-C again to abort." in notice
        began = time.monotonic()
        process.send_signal(signal.SIGINT)
        code = process.wait(timeout=5.0)
        elapsed = time.monotonic() - began
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if process.stdout is not None:
            process.stdout.close()
        if process.stderr is not None:
            process.stderr.close()
    assert code == 130
    assert elapsed < 1.5, f"process exit hung for {elapsed:.2f}s waiting on daemon worker threads"


def test_second_interrupt_flushes_completed_batch_and_records_partial_run(root: Path, log: Path) -> None:
    first = CountingStage(2, root / "log1")
    second = DoubleInterruptStage(5, log, at=2)
    with pytest.raises(KeyboardInterrupt):
        runner(root, first, second, config=RunnerConfig(commit_every_units=50)).run()
    entries = TableStore(root).rows("ledger", LedgerRow)
    second_done = sorted(entry.unit_key for entry in entries if entry.stage == second.name)
    assert second_done == ["unit-0", "unit-1"], "completed units before 2nd Ctrl-C must be flushed"
    assert {"unit-0", "unit-1"}.issubset(set(heads(root)))
    runs = TableStore(root).rows("runs", RunRow)
    assert len(runs) == 1
    assert json.loads(runs[0].counts_json)["counting"]["executed"] == 2


def test_initial_zero_progress_fires_before_ready_session_and_first_unit(root: Path, log: Path) -> None:
    events: list[tuple[str, ...]] = []

    @contextmanager
    def session(ctx: StageContext) -> Generator[None]:
        del ctx
        events.append(("session-open",))
        try:
            yield
        finally:
            events.append(("session-close",))

    class RecordingStage(CountingStage):
        def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
            events.append(("unit", unit.key))
            return super().run(unit, key, ctx)

    def on_progress(stage: str, done: int, total: int) -> None:
        events.append(("progress", stage, str(done), str(total)))

    def ready(stage: Stage) -> None:
        events.append(("ready", stage.name))

    stage = RecordingStage(2, log, executor=ExecutorSpec(session=session))
    Runner(root, (stage,), RunnerConfig(), FINGERPRINT, on_progress=on_progress).run(ready=ready)
    assert events[:5] == [
        ("progress", "counting", "0", "2"),
        ("ready", "counting"),
        ("session-open",),
        ("unit", "unit-0"),
        ("progress", "counting", "1", "2"),
    ]
    assert events[-2:] == [("progress", "counting", "2", "2"), ("session-close",)]
    events.clear()
    Runner(root, (stage,), RunnerConfig(), FINGERPRINT, on_progress=on_progress).run(ready=ready)
    assert events == [], "a cached stage emits no 0/0 progress and opens no session"


def test_threaded_pool_never_starts_unit_two_after_first_interrupt(
    root: Path, log: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    unit1_started = threading.Event()
    unit0_done = threading.Event()
    started_units: list[str] = []
    lock = threading.Lock()

    class CoordinatedInterruptStage(CountingStage):
        name: ClassVar[str] = "coordinated"

        def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
            with lock:
                started_units.append(unit.key)
            if unit.key == "unit-0":
                assert unit1_started.wait(5.0)
                os.kill(os.getpid(), signal.SIGINT)
                deadline = time.monotonic() + 5.0
                while not ctx.stopping() and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert ctx.stopping()
                output = super().run(unit, key, ctx)
                unit0_done.set()
                return output
            unit1_started.set()
            assert unit0_done.wait(5.0)
            return super().run(unit, key, ctx)

    stage = CoordinatedInterruptStage(6, log, executor=ExecutorSpec(kind="threads", workers=2))
    report = runner(root, stage).run()
    assert report.interrupted
    assert sorted(started_units) == ["unit-0", "unit-1"], "unit-2 must never start after stop"
    stderr = capsys.readouterr().err
    assert stderr.count("Stopping after in-flight units finish; press Ctrl-C again to abort.") == 1


def test_serving_kept_reuses_matching_server_and_stops_port_conflicts(tmp_path: Path) -> None:
    port = free_port()
    other_port = free_port()

    def make_server(bind_port: int, model: str) -> ReaderConfig:
        return ReaderConfig(
            base_url=f"http://127.0.0.1:{bind_port}/v1",
            model=model,
            prompt="OCR:",
            license="MIT",
            serve=(sys.executable, _FAKE_READER, str(bind_port), model),
            serve_timeout_s=30.0,
        )

    def serving_records() -> dict[str, int]:
        found: dict[str, int] = {}
        for path in sorted((tmp_path / "logs").glob("*.serving.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            found[data["name"]] = int(data["pid"])
        return found

    deep = make_server(port, "stub/deep")
    bulk = make_server(port, "stub/bulk")
    side = make_server(other_port, "stub/side")
    with kept():
        with served({"deep": deep, "side": side}, tmp_path):
            assert probe_model(deep.base_url, deep.model)[0]
            assert probe_model(side.base_url, side.model)[0]
        initial = serving_records()
        assert set(initial) == {"deep", "side"}
        with served({"deep": deep}, tmp_path):
            assert probe_model(deep.base_url, deep.model)[0]
            assert serving_records() == initial, "matching kept server must be reused without restart"
        with served({"bulk": bulk}, tmp_path):
            assert probe_model(bulk.base_url, bulk.model)[0]
            assert not probe_model(deep.base_url, deep.model)[0]
            assert probe_model(side.base_url, side.model)[0]
            current = serving_records()
            assert set(current) == {"bulk", "side"}
            assert current["side"] == initial["side"], "non-conflicting server stays running"
    assert gone(port)
    assert gone(other_port)
    assert serving_records() == {}


class _RecordingSink:
    def __init__(self, *, handle_interrupt: bool = False) -> None:
        self.progress: list[tuple[str, int, int]] = []
        self.events: list[StageEvent] = []
        self.interrupt_calls = 0
        self._handle_interrupt = handle_interrupt

    def __call__(self, stage: str, done: int, total: int) -> None:
        self.progress.append((stage, done, total))

    def on_stage_event(self, event: StageEvent) -> None:
        self.events.append(event)

    def claim_interrupt_notice(self) -> bool:
        self.interrupt_calls += 1
        return self._handle_interrupt


def test_stage_event_sink_receives_lifecycle_events_including_cached_and_failed(
    root: Path, log: Path
) -> None:
    sink = _RecordingSink()
    assert isinstance(sink, StageEventSink)
    stage = FlakyStage(3, log, {1}, "permanent")
    Runner(root, (stage,), RunnerConfig(), FINGERPRINT, on_progress=sink, event_sink=sink).run()

    assert [event.kind for event in sink.events] == [
        "stage_start",
        "unit_done",
        "unit_failed",
        "unit_done",
        "stage_done",
    ]
    start, first_ok, failed_unit, second_ok, finished = sink.events
    assert (start.stage, start.done, start.total, start.cached, start.skipped) == ("flaky", 0, 3, 0, 0)
    assert (first_ok.unit_key, first_ok.done, first_ok.total, first_ok.failed) == ("unit-0", 1, 3, 0)
    assert (first_ok.label, first_ok.pages) == ("fake", 1)
    assert first_ok.duration_s >= 0.0
    assert (failed_unit.unit_key, failed_unit.done, failed_unit.failed) == ("unit-1", 2, 1)
    assert "bad document" in failed_unit.detail
    assert (second_ok.unit_key, second_ok.done, second_ok.failed) == ("unit-2", 3, 1)
    assert (finished.stage, finished.done, finished.total, finished.failed) == ("flaky", 3, 3, 1)
    assert (finished.cached, finished.skipped) == (0, 0)
    assert finished.duration_s >= 0.0
    assert sink.progress == [("flaky", 0, 3), ("flaky", 1, 3), ("flaky", 2, 3), ("flaky", 3, 3)]

    sink.events.clear()
    sink.progress.clear()
    Runner(root, (stage,), RunnerConfig(), FINGERPRINT, on_progress=sink, event_sink=sink).run()
    assert sink.progress == []
    assert [event.kind for event in sink.events] == ["stage_done"]
    [cached_done] = sink.events
    assert (cached_done.stage, cached_done.done, cached_done.total) == ("flaky", 0, 0)
    assert (cached_done.cached, cached_done.skipped, cached_done.failed) == (2, 1, 0)


def test_stage_event_sink_interrupt_suppresses_or_delegates_stderr_notice(
    root: Path, log: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    handled = _RecordingSink(handle_interrupt=True)
    report = Runner(
        root,
        (InterruptingStage(4, log, at=0),),
        RunnerConfig(),
        FINGERPRINT,
        on_progress=handled,
        event_sink=handled,
    ).run()
    assert report.interrupted
    assert handled.interrupt_calls == 1
    assert capsys.readouterr().err == ""
    interrupt_events = [event for event in handled.events if event.kind == "interrupt_requested"]
    assert interrupt_events == [StageEvent("interrupt_requested", stage="")]

    unhandled = _RecordingSink(handle_interrupt=False)
    report2 = Runner(
        root,
        (InterruptingStage(4, root / "log2", at=1),),
        RunnerConfig(),
        FINGERPRINT,
        on_progress=unhandled,
        event_sink=unhandled,
    ).run()
    assert report2.interrupted
    assert unhandled.interrupt_calls == 1
    assert "Stopping after in-flight units finish; press Ctrl-C again to abort." in capsys.readouterr().err
    assert not any(event.kind == "interrupt_requested" for event in unhandled.events)
