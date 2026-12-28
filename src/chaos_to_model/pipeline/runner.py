import hashlib
import json
import logging
import queue
import signal
import sys
import threading
import time
import traceback
import uuid
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import nullcontext, suppress
from dataclasses import asdict, dataclass, field
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from types import FrameType
from typing import Any

from chaos_to_model.config import RunnerConfig
from chaos_to_model.core.digest import Digest, is_digest
from chaos_to_model.core.errors import ConfigError, ErrorCode, UnitError
from chaos_to_model.pipeline.events import StageEvent, StageEventSink
from chaos_to_model.pipeline.lock import workspace_lock
from chaos_to_model.pipeline.protocol import Job, WorkerError
from chaos_to_model.pipeline.sandbox import Sandbox
from chaos_to_model.pipeline.stage import Output, Stage, StageContext, Unit, decode_output, shipped
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import (
    EventRow,
    HeadRow,
    HeadSpec,
    LedgerRow,
    ObjectRow,
    RunRow,
    TableName,
    make_event,
    utcnow,
)
from chaos_to_model.store.tables import TableStore, quote

_log = logging.getLogger(__name__)
_MAX_MESSAGE = 2000
_POLL_S = 0.25
_STOP_NOTICE = "Stopping after in-flight units finish; press Ctrl-C again to abort.\n"

type ProgressCallback = Callable[[str, int, int], None]


@dataclass(frozen=True, slots=True)
class StageReport:
    name: str
    executed: int
    cached: int
    failed: int
    transient_failed: int
    skipped: int
    tripped: bool
    duration_s: float


@dataclass(frozen=True, slots=True)
class RunReport:
    run_id: str
    stages: tuple[StageReport, ...]
    interrupted: bool

    @property
    def exit_code(self) -> int:
        if self.interrupted:
            return 130
        return 1 if any(stage.failed or stage.tripped for stage in self.stages) else 0


class Runner:
    def __init__(  # noqa: PLR0913
        self,
        root: Path,
        stages: Sequence[Stage],
        config: RunnerConfig,
        fingerprint: Mapping[str, str],
        *,
        config_json: str = "{}",
        argv: Sequence[str] = (),
        on_progress: ProgressCallback | None = None,
        event_sink: StageEventSink | None = None,
        sandbox: Sandbox | None = None,
    ) -> None:
        self._root = root
        self._stages = tuple(stages)
        self._config = config
        self._fingerprint = dict(fingerprint)
        self._config_json = config_json
        self._argv = tuple(argv)
        self._on_progress = on_progress
        self._event_sink = event_sink
        self._sandbox = sandbox

    def run(
        self,
        *,
        until: str | None = None,
        only: str | None = None,
        retry_failed: bool = False,
        limit: int | None = None,
        ready: Callable[[Stage], None] | None = None,
    ) -> RunReport:
        selected = self._select(until, only)
        with workspace_lock(self._root), self._sandbox or nullcontext():
            run_id = f"{utcnow():%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
            started_at = utcnow()
            interrupted = threading.Event()
            ctx = StageContext(self._root, run_id, self._fingerprint, stop=interrupted)
            previous = _catch_interrupts(interrupted)
            notified = False

            def notify_interrupt() -> None:
                nonlocal notified
                if not notified and interrupted.is_set():
                    notified = True
                    self._notify_interrupt()

            options = _RunOptions(retry_failed=retry_failed, limit=limit, ready=ready)
            reports: list[StageReport] = []
            try:
                for stage in selected:
                    if interrupted.is_set():
                        notify_interrupt()
                        break
                    stage_report = self._run_stage(stage, ctx, notify_interrupt, options)
                    reports.append(stage_report)
                    if stage_report.tripped:
                        break
            except BaseException:
                if reports:
                    try:
                        self._record_run(run_id, started_at, reports)
                    except Exception:  # noqa: BLE001
                        _log.warning("failed to record partial run %s", run_id, exc_info=True)
                raise
            finally:
                if previous is not None:
                    signal.signal(signal.SIGINT, previous)
            self._record_run(run_id, started_at, reports)
            return RunReport(run_id, tuple(reports), interrupted.is_set())

    def outstanding(self) -> dict[str, int]:
        ctx = StageContext(self._root, "outstanding", self._fingerprint)
        tables = TableStore(self._root)
        counts: dict[str, int] = {}
        for stage in self._stages:
            known = _Known.load(tables, stage.name)
            counts[stage.name] = sum(
                1 for unit in stage.pending(ctx) if not known.settled(_cache_key(stage, unit, ctx))
            )
        return counts

    def _emit_event(self, event: StageEvent) -> None:
        if self._event_sink is not None:
            self._event_sink.on_stage_event(event)

    def _notify_interrupt(self) -> None:
        if self._event_sink is not None and self._event_sink.claim_interrupt_notice():
            self._event_sink.on_stage_event(StageEvent("interrupt_requested", stage=""))
            return
        with suppress(OSError):
            sys.stderr.write(_STOP_NOTICE)
            sys.stderr.flush()

    def _select(self, until: str | None, only: str | None) -> tuple[Stage, ...]:
        names = [stage.name for stage in self._stages]
        if until is not None and only is not None:
            raise ConfigError("--until and --only are mutually exclusive")
        wanted = until if until is not None else only
        if wanted is None:
            return self._stages
        if wanted not in names:
            raise ConfigError(f"no stage named {wanted!r}; stages are {names}")
        index = names.index(wanted)
        return self._stages[: index + 1] if until is not None else (self._stages[index],)

    def _run_stage(
        self,
        stage: Stage,
        ctx: StageContext,
        notify_interrupt: Callable[[], None],
        options: "_RunOptions",
    ) -> StageReport:
        clock = time.perf_counter()
        tables = ctx.tables
        batch = _Batch(tables, stage.name, ctx.run_id)
        plan = self._plan(stage, ctx, retry_failed=options.retry_failed, limit=options.limit)
        if plan.replays:
            batch.replay(plan.replays)
        batch.flush()
        breaker = _Breaker(self._config.circuit_breaker, stage.name)
        executed = failed = transient = 0

        def stopping() -> bool:
            notify_interrupt()
            return breaker.tripped or ctx.stopping()

        if plan.todo and not stopping():
            if self._on_progress is not None:
                self._on_progress(stage.name, 0, len(plan.todo))
            self._emit_event(
                StageEvent(
                    "stage_start",
                    stage=stage.name,
                    done=0,
                    total=len(plan.todo),
                    cached=plan.cached,
                    skipped=plan.skipped,
                )
            )
            if options.ready is not None:
                options.ready(stage)
            if not stopping():
                session = stage.executor.session
                with session(ctx) if session is not None else nullcontext():
                    executed, failed, transient = self._execute_plan(
                        stage, ctx, plan, batch=batch, breaker=breaker, stopping=stopping
                    )
        notify_interrupt()
        if options.limit is None and not ctx.stopping() and not breaker.tripped:
            self._retract_orphans(stage, tables, plan.produced)
        duration = time.perf_counter() - clock
        self._emit_event(
            StageEvent(
                "stage_done",
                stage=stage.name,
                done=executed,
                total=len(plan.todo),
                cached=plan.cached,
                failed=failed,
                skipped=plan.skipped,
                duration_s=duration,
            )
        )
        return StageReport(
            stage.name, executed, plan.cached, failed, transient, plan.skipped, breaker.tripped, duration
        )

    def _execute_plan(  # noqa: PLR0913
        self,
        stage: Stage,
        ctx: StageContext,
        plan: "_Plan",
        *,
        batch: "_Batch",
        breaker: "_Breaker",
        stopping: Callable[[], bool],
    ) -> tuple[int, int, int]:
        executed = failed = transient = 0
        aborted = False
        try:
            for unit, key, finished in _results(stage, ctx, plan.todo, stopping, self._sandbox):
                executed += 1
                result = _stored(ctx.objects, finished)
                batch.add(unit, key, result)
                breaker.record(result)
                if isinstance(result, _Failure):
                    failed += 1
                    transient += result.code.transient
                else:
                    plan.produced.update((head.entity, head.key) for head in result.output.heads)
                if batch.due(self._config):
                    batch.flush()
                if self._on_progress is not None:
                    self._on_progress(stage.name, executed, len(plan.todo))
                self._emit_event(
                    _unit_event(stage.name, unit.key, result, (executed, len(plan.todo), failed))
                )
        except BaseException:
            aborted = True
            raise
        finally:
            if aborted:
                try:
                    batch.flush()
                except Exception:  # noqa: BLE001
                    _log.warning("stage %s failed to flush partial batch on abort", stage.name, exc_info=True)
            else:
                batch.flush()
        return executed, failed, transient

    def _plan(
        self,
        stage: Stage,
        ctx: StageContext,
        *,
        retry_failed: bool,
        limit: int | None,
    ) -> "_Plan":
        tables = ctx.tables
        known = _Known.load(tables, stage.name)
        heads = {(head.entity, head.key): head.producer for head in tables.rows("heads", HeadRow)}
        plan = _Plan()
        for unit in stage.pending(ctx):
            key = _cache_key(stage, unit, ctx)
            if key in known.ok:
                plan.cached += 1
                plan.produced.update((spec.entity, spec.key) for spec in known.ok[key])
                plan.replays.extend(
                    spec for spec in known.ok[key] if heads.get((spec.entity, spec.key)) != spec.producer
                )
            elif key in known.permanent and not retry_failed:
                plan.skipped += 1
            else:
                plan.todo.append((unit, key))
                if limit is not None and len(plan.todo) >= limit:
                    break
        return plan

    @staticmethod
    def _retract_orphans(stage: Stage, tables: TableStore, produced: set[tuple[str, str]]) -> None:
        if not stage.owns:
            return
        orphans = [
            (head.entity, head.key)
            for head in tables.rows("heads", HeadRow)
            if head.entity in stage.owns and (head.entity, head.key) not in produced
        ]
        if orphans:
            tables.retract_heads(orphans)
            _log.info("stage %s retracted %d heads no current unit produces", stage.name, len(orphans))

    def _record_run(self, run_id: str, started_at: datetime, reports: Sequence[StageReport]) -> None:
        run = make_event(
            RunRow,
            run_id=run_id,
            started_at=started_at,
            ended_at=utcnow(),
            argv=self._argv,
            version=version("chaos-to-model"),
            config_json=self._config_json,
            fingerprint_json=json.dumps(self._fingerprint, sort_keys=True),
            counts_json=json.dumps({report.name: asdict(report) for report in reports}, sort_keys=True),
        )
        TableStore(self._root).insert_if_absent("runs", [run])


@dataclass(frozen=True, slots=True)
class _RunOptions:
    retry_failed: bool
    limit: int | None
    ready: Callable[[Stage], None] | None


@dataclass(slots=True)
class _Plan:
    todo: list[tuple[Unit, Digest]] = field(default_factory=list[tuple[Unit, Digest]])
    replays: list[HeadSpec] = field(default_factory=list[HeadSpec])
    cached: int = 0
    skipped: int = 0
    produced: set[tuple[str, str]] = field(default_factory=set[tuple[str, str]])


class _Breaker:
    def __init__(self, threshold: int, stage: str) -> None:
        self._threshold = threshold
        self._stage = stage
        self._streak = 0
        self.tripped = False

    def record(self, result: "_Result") -> None:
        if isinstance(result, _Failure) and result.code is ErrorCode.INTERRUPTED:
            return
        transient = isinstance(result, _Failure) and result.code.transient
        self._streak = self._streak + 1 if transient else 0
        if self._streak >= self._threshold and not self.tripped:
            self.tripped = True
            _log.warning(
                "stage %s stopped after %d consecutive transient failures", self._stage, self._streak
            )


@dataclass(frozen=True, slots=True)
class _Success:
    output: Output
    started_at: datetime
    duration_s: float


@dataclass(frozen=True, slots=True)
class _Failure:
    code: ErrorCode
    message: str
    traceback_sha256: str | None
    started_at: datetime
    duration_s: float


type _Result = _Success | _Failure
type _Todo = Sequence[tuple[Unit, Digest]]
type _Done = Iterator[tuple[Unit, Digest, _Result]]


def _unit_event(
    stage: str,
    unit_key: str,
    result: _Result,
    counts: tuple[int, int, int],
) -> StageEvent:
    executed, total, failed = counts
    if isinstance(result, _Failure):
        return StageEvent(
            "unit_failed",
            stage=stage,
            done=executed,
            total=total,
            failed=failed,
            duration_s=result.duration_s,
            unit_key=unit_key,
            detail=result.message,
        )
    return StageEvent(
        "unit_done",
        stage=stage,
        done=executed,
        total=total,
        failed=failed,
        duration_s=result.duration_s,
        unit_key=unit_key,
        label=result.output.label or "",
        pages=result.output.pages,
    )


def _cache_key(stage: Stage, unit: Unit, ctx: StageContext) -> Digest:
    return ctx.key(stage.name, stage.version, stage.config, unit.inputs, stage.fingerprint_keys)


def _execute(stage: Stage, unit: Unit, key: Digest, ctx: StageContext) -> _Result:
    started_at, clock = utcnow(), time.perf_counter()
    try:
        outcome: Output | Exception = stage.run(unit, key, ctx)
    except Exception as error:  # noqa: BLE001
        outcome = error
    return _outcome(stage, unit, outcome, started_at, time.perf_counter() - clock)


def _outcome(
    stage: Stage, unit: Unit, outcome: Output | Exception, started_at: datetime, duration_s: float
) -> _Result:
    match outcome:
        case Output():
            return _Success(outcome, started_at, duration_s)
        case UnitError():
            return _Failure(outcome.code, str(outcome)[:_MAX_MESSAGE], None, started_at, duration_s)
        case WorkerError():
            text, message = outcome.traceback, str(outcome)
        case _:
            text, message = (
                "".join(traceback.format_exception(outcome)),
                f"{type(outcome).__name__}: {outcome}",
            )
    _log.error("stage %s unit %s failed unexpectedly:\n%s", stage.name, unit.key, text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    return _Failure(ErrorCode.INTERNAL, message[:_MAX_MESSAGE], digest, started_at, duration_s)


def _validate_objects(items: Mapping[str, bytes]) -> None:
    for digest, data in items.items():
        if not is_digest(digest):
            raise ValueError(f"not a lowercase hex SHA-256: {digest!r}")
        actual = hashlib.sha256(data).hexdigest()
        if actual != digest:
            raise ValueError(f"the bytes hash to {actual}, not {digest!r}")


def _stored(objects: ObjectStore, result: _Result) -> _Result:
    if isinstance(result, _Failure):
        return result
    created: list[str] = []
    try:
        _validate_objects(result.output.objects)
        for digest, data in result.output.objects.items():
            existed = objects.exists(digest)
            objects.put_bytes(data, expected=digest)
            if not existed:
                created.append(digest)
    except ValueError as error:
        for digest in reversed(created):
            with suppress(OSError):
                objects.delete(digest)
        message = f"an object the unit made was not stored: {error}"[:_MAX_MESSAGE]
        return _Failure(ErrorCode.INVALID_OUTPUT, message, None, result.started_at, result.duration_s)
    except BaseException:
        for digest in reversed(created):
            with suppress(OSError):
                objects.delete(digest)
        raise
    return result


class _DaemonPool:
    def __init__(self, workers: int, stage: Stage, ctx: StageContext) -> None:
        self._stage = stage
        self._ctx = ctx
        self._work: queue.Queue[tuple[Unit, Digest] | None] = queue.Queue()
        self._done: queue.Queue[tuple[Unit, Digest, _Result | None]] = queue.Queue()
        self._threads = tuple(
            threading.Thread(target=self._run, name=f"c2m-{stage.name}-{index}", daemon=True)
            for index in range(max(1, workers))
        )
        for thread in self._threads:
            thread.start()

    def submit(self, item: tuple[Unit, Digest]) -> None:
        self._work.put(item)

    def next_done(self, timeout: float = _POLL_S) -> tuple[Unit, Digest, _Result | None] | None:
        try:
            return self._done.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self, *, wait: bool) -> None:
        for _ in self._threads:
            self._work.put(None)
        if wait:
            for thread in self._threads:
                thread.join()

    def _run(self) -> None:
        while (item := self._work.get()) is not None:
            unit, key = item
            result: _Result | None = None
            try:
                if not self._ctx.stopping():
                    result = _execute(self._stage, unit, key, self._ctx)
            finally:
                self._done.put((unit, key, result))


def _results(
    stage: Stage, ctx: StageContext, todo: _Todo, stopping: Callable[[], bool], sandbox: Sandbox | None
) -> _Done:
    if not todo or stopping():
        return
    spec = stage.executor
    if spec.kind == "sandbox" and sandbox is not None:
        yield from _sandboxed(stage, ctx, todo, stopping, sandbox)
        return
    if spec.kind != "threads":
        yield from _inline(stage, ctx, todo, stopping)
        return
    pending = iter(todo)
    workers = max(1, min(spec.workers, len(todo)))
    pool = _DaemonPool(workers, stage, ctx)
    inflight = 0
    drained = False
    try:
        while True:
            while not stopping() and inflight < workers and (item := next(pending, None)) is not None:
                pool.submit(item)
                inflight += 1
            if inflight == 0:
                drained = True
                return
            done = pool.next_done()
            if done is None:
                continue
            inflight -= 1
            unit, key, result = done
            if result is not None:
                yield unit, key, result
    finally:
        pool.close(wait=drained)


def _inline(stage: Stage, ctx: StageContext, todo: _Todo, stopping: Callable[[], bool]) -> _Done:
    for unit, key in todo:
        if stopping():
            return
        yield unit, key, _execute(stage, unit, key, ctx)


def _sandboxed(
    stage: Stage, ctx: StageContext, todo: _Todo, stopping: Callable[[], bool], sandbox: Sandbox
) -> _Done:
    if not todo or stopping():
        return
    if stage.executor.prepare is not None:
        stage.executor.prepare()
    if stopping():
        return
    jobs = ((item, Job(shipped, (stage, item[0], item[1], ctx))) for item in todo)

    def decode(item: tuple[Unit, Digest], value: object) -> Output:
        output = decode_output(value)
        if not _its_own(stage, *item, output):
            raise ValueError("a worker may write only its own unit's results")
        return output

    with sandbox.pool(stage.executor.workers) as pool:
        for finished in pool.run(jobs, decode, stopping=stopping):
            unit, key = finished.item
            yield unit, key, _outcome(stage, unit, finished.outcome, finished.started_at, finished.duration_s)


def _its_own(stage: Stage, unit: Unit, key: Digest, output: Output) -> bool:
    doc = unit.inputs.get("doc_sha256")
    return all(
        head.entity in stage.owns and head.key == unit.key and head.producer == key for head in output.heads
    ) and all(
        isinstance(row, ObjectRow)
        and (row.producer == key or table in stage.executor.memo)
        and (doc is None or getattr(row, "doc_sha256", doc) == doc)
        for table, rows in output.rows.items()
        for row in rows
    )


type _Handler = Callable[[int, FrameType | None], object] | int | None


def _catch_interrupts(flag: threading.Event) -> _Handler:
    if threading.current_thread() is not threading.main_thread():
        return None

    def handle(_signum: int, _frame: FrameType | None) -> None:
        if flag.is_set():
            raise KeyboardInterrupt
        flag.set()

    return signal.signal(signal.SIGINT, handle)


@dataclass(frozen=True, slots=True)
class _Known:
    ok: dict[str, tuple[HeadSpec, ...]]
    permanent: frozenset[str]

    @classmethod
    def load(cls, tables: TableStore, stage: str) -> "_Known":
        rows = tables.rows("ledger", LedgerRow, filter=f"stage = {quote(stage)}")
        ok: dict[str, tuple[HeadSpec, ...]] = {}
        latest_failure: dict[str, LedgerRow] = {}
        for row in sorted(rows, key=lambda row: row.started_at):
            if row.status == "ok":
                ok[row.cache_key] = row.heads
            else:
                latest_failure[row.cache_key] = row
        permanent = frozenset(
            key for key, row in latest_failure.items() if key not in ok and not row.retryable
        )
        return cls(ok, permanent)

    def settled(self, key: str) -> bool:
        return key in self.ok or key in self.permanent


class _Batch:
    def __init__(self, tables: TableStore, stage: str, run_id: str) -> None:
        self._tables = tables
        self._stage = stage
        self._run_id = run_id
        self._reset()

    def _reset(self) -> None:
        self._rows: defaultdict[TableName, list[ObjectRow | EventRow]] = defaultdict(list)
        self._ledger: list[LedgerRow] = []
        self._heads: list[HeadRow] = []
        self._units = 0
        self._since = time.monotonic()

    def replay(self, specs: Iterable[HeadSpec]) -> None:
        self._heads.extend(self._head(spec) for spec in specs)

    def add(self, unit: Unit, key: Digest, result: _Result) -> None:
        self._units += 1
        common: dict[str, Any] = {
            "stage": self._stage,
            "unit_key": unit.key,
            "cache_key": key,
            "run_id": self._run_id,
            "started_at": result.started_at,
            "duration_s": result.duration_s,
        }
        if isinstance(result, _Success):
            for table, rows in result.output.rows.items():
                self._rows[table].extend(rows)
            specs = tuple(
                HeadSpec(entity=h.entity, key=h.key, producer=h.producer) for h in result.output.heads
            )
            self.replay(specs)
            entry = make_event(
                LedgerRow,
                **common,
                status="ok",
                error_code=None,
                error_message=None,
                traceback_sha256=None,
                retryable=False,
                pages=result.output.pages,
                label=result.output.label,
                heads=specs,
            )
        else:
            entry = make_event(
                LedgerRow,
                **common,
                status="failed",
                error_code=result.code.value,
                error_message=result.message,
                traceback_sha256=result.traceback_sha256,
                retryable=result.code.transient,
                pages=None,
                label=None,
                heads=(),
            )
        self._ledger.append(entry)

    def due(self, config: RunnerConfig) -> bool:
        return (
            self._units >= config.commit_every_units
            or time.monotonic() - self._since >= config.commit_every_seconds
        )

    def flush(self) -> None:
        for table, rows in self._rows.items():
            self._tables.insert_if_absent(table, rows)
        self._tables.insert_if_absent("ledger", self._ledger)
        self._tables.upsert_heads(self._heads)
        self._reset()

    def _head(self, spec: HeadSpec) -> HeadRow:
        return HeadRow(
            entity=spec.entity, key=spec.key, producer=spec.producer, run_id=self._run_id, updated_at=utcnow()
        )
