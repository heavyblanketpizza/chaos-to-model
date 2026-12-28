import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from multiprocessing.connection import Connection, wait
from pathlib import Path
from signal import Signals
from types import TracebackType
from typing import IO, Self

from chaos_to_model.config import SandboxConfig
from chaos_to_model.core.errors import (
    ConfigError,
    ModelUnavailableError,
    UnitHungError,
    WorkerCrashedError,
    unit_error,
)
from chaos_to_model.pipeline.protocol import READY, Job, Reply, WorkerError
from chaos_to_model.pipeline.seatbelt import Confinement, Endpoint, profile
from chaos_to_model.store.rows import utcnow

SANDBOX_EXEC = Path("/usr/bin/sandbox-exec")
UNCONFINED_ONLY = (
    "the parser sandbox is macOS Seatbelt, which this system lacks; to parse documents unconfined here, "
    "run with `c2m --no-sandbox` or set `[sandbox] enabled = false` in c2m.toml"
)
_GRACE_S = 2.0
_STARTUP_S = 120.0
_POLL_S = 0.25
_STDERR_LINES = 64
_STDERR_BYTES = 8192
_STDERR_CHUNK = 1024
_STDERR_TAIL_CHARS = 400
_STDERR_JOIN_S = 0.5
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_PASSED_THROUGH = ("HF_HOME", "HF_HUB_CACHE", "DOCLING_ARTIFACTS_PATH", "XDG_CACHE_HOME")
_UNCONFINED_PASSED_THROUGH = ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")
_MPSGRAPH_TEMP = "com.apple.MetalPerformanceShadersGraph"
_CS_DARWIN_USER_TEMP_DIR, _CS_DARWIN_USER_CACHE_DIR = 65537, 65538

type Decode[R] = Callable[[object], R]


@dataclass(frozen=True, slots=True)
class Finished[I, R]:
    item: I
    outcome: R | Exception
    started_at: datetime
    duration_s: float


class Sandbox:
    def __init__(
        self, config: SandboxConfig, readable: Sequence[Path], endpoints: Sequence[Endpoint]
    ) -> None:
        if config.enabled and sys.platform != "darwin":
            raise ConfigError(UNCONFINED_ONLY)
        self.config = config
        self._readable = tuple(readable)
        self._endpoints = tuple(endpoints)
        self._shared: WorkerPool | None = None

    @property
    def endpoints(self) -> tuple[Endpoint, ...]:
        return self._endpoints

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        if self._shared is not None:
            self._shared.close()
            self._shared = None

    def pool(self, workers: int) -> "WorkerPool":
        return WorkerPool(self, workers)

    def call[R](self, fn: Callable[..., R], *args: object, decode: Decode[R]) -> R:
        if self._shared is None:
            self._shared = WorkerPool(self, 1)
        return self._shared.call(fn, *args, decode=decode)

    def launch(self) -> "Worker":
        scratch = Path(tempfile.mkdtemp(prefix="c2m-worker-")).resolve()
        worker_script = str(Path(__file__).with_name("worker.py").resolve())
        command = [sys.executable, "-I", worker_script, *_import_path()]
        if self.config.enabled:
            policy = scratch / "profile.sb"
            policy.write_text(profile(self._confinement(scratch)), encoding="utf-8")
            command = [str(SANDBOX_EXEC), "-f", str(policy), *command]
        process = subprocess.Popen(  # noqa: S603
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=scratch,
            env=worker_environment(scratch, confined=self.config.enabled),
            start_new_session=True,
        )
        return Worker(process, scratch)

    def _confinement(self, scratch: Path) -> Confinement:
        return Confinement(
            readable=self._readable,
            scratch=scratch,
            caches=(
                _darwin_dir(_CS_DARWIN_USER_CACHE_DIR),
                _darwin_dir(_CS_DARWIN_USER_TEMP_DIR) / _MPSGRAPH_TEMP,
            ),
            home=Path.home(),
            endpoints=self._endpoints,
        )


class Worker:
    def __init__(self, process: subprocess.Popen[bytes], scratch: Path) -> None:
        if process.stdin is None or process.stdout is None or process.stderr is None:
            raise ValueError("a worker process needs piped stdin, stdout, and stderr")
        self._process = process
        self._scratch = scratch
        self._requests = Connection(os.dup(process.stdin.fileno()), readable=False)
        self.replies = Connection(os.dup(process.stdout.fileno()), writable=False)
        process.stdin.close()
        process.stdout.close()
        self._stderr: IO[bytes] = process.stderr
        self._stderr_lock = threading.Lock()
        self._stderr_lines: deque[bytes] = deque()
        self._stderr_bytes = 0
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, name=f"c2m-worker-stderr-{process.pid}", daemon=True
        )
        self._stderr_thread.start()
        self.busy = False
        self.ready = False
        self.usable = True

    @property
    def alive(self) -> bool:
        return self.usable and self._process.poll() is None

    def submit(self, job: Job) -> None:
        self._requests.send(job)
        self.busy = True

    def awaken(self) -> None:
        try:
            frame = self.replies.recv_bytes()
        except EOFError:
            raise ModelUnavailableError(
                f"the parser worker could not start: it died with {self._death()}"
            ) from None
        if frame != READY:
            self.usable = False
            raise ModelUnavailableError("the parser worker could not start: it did not say it was ready")
        self.ready = True

    def collect[R](self, decode: Decode[R]) -> R:
        self.busy = False
        try:
            frame = self.replies.recv_bytes()
        except EOFError:
            raise WorkerCrashedError(
                f"the parser worker died with {self._death()} while running this unit"
            ) from None
        try:
            reply = Reply.model_validate_json(frame)
            if reply.status == "ok":
                return decode(reply.value)
        except ValueError as error:
            self.usable = False
            raise WorkerError(f"the worker answered with something invalid: {error}", "") from None
        if reply.status == "unit_error" and reply.code is not None:
            raise unit_error(reply.code, reply.message)
        raise WorkerError(reply.message, reply.traceback)

    def kill(self) -> None:
        self.usable = False
        self._process.kill()
        self._process.wait()

    def close(self) -> None:
        if self._process.poll() is None:
            if self.busy or not self.usable:
                self._process.kill()
            else:
                self._requests.close()
                try:
                    self._process.wait(timeout=_GRACE_S)
                except subprocess.TimeoutExpired:
                    self._process.kill()
            self._process.wait()
        self._requests.close()
        self.replies.close()
        self._stderr_thread.join(timeout=_STDERR_JOIN_S)
        if not self._stderr_thread.is_alive():
            with suppress(OSError, ValueError):
                self._stderr.close()
        shutil.rmtree(self._scratch, ignore_errors=True)

    def _death(self) -> str:
        self.usable = False
        status = self._process.wait()
        self._stderr_thread.join(timeout=_STDERR_JOIN_S)
        base = f"signal {Signals(-status).name}" if status < 0 else f"exit status {status}"
        tail = self._stderr_tail()
        return f"{base} (stderr: {tail})" if tail else base

    def _drain_stderr(self) -> None:
        try:
            while chunk := self._stderr.readline(_STDERR_CHUNK):
                with self._stderr_lock:
                    self._stderr_lines.append(chunk)
                    self._stderr_bytes += len(chunk)
                    while len(self._stderr_lines) > _STDERR_LINES or self._stderr_bytes > _STDERR_BYTES:
                        self._stderr_bytes -= len(self._stderr_lines.popleft())
        except (OSError, ValueError):
            pass
        finally:
            with suppress(OSError, ValueError):
                self._stderr.close()

    def _stderr_tail(self) -> str:
        with self._stderr_lock:
            raw = b"".join(self._stderr_lines)
        text = _ANSI.sub("", raw.decode("utf-8", errors="replace"))
        cleaned = " ".join("".join(char if char.isprintable() else " " for char in text).split())
        if len(cleaned) <= _STDERR_TAIL_CHARS:
            return cleaned
        return f"…{cleaned[-(_STDERR_TAIL_CHARS - 1) :]}"


class WorkerPool:
    def __init__(self, sandbox: Sandbox, size: int) -> None:
        self._sandbox = sandbox
        self._size = size
        self._workers: list[Worker] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self.close()

    def close(self) -> None:
        for worker in self._workers:
            worker.close()
        self._workers.clear()

    def call[R](self, fn: Callable[..., R], *args: object, decode: Decode[R]) -> R:
        [finished] = self.run([(None, Job(fn, args))], lambda _, value: decode(value), stopping=lambda: False)
        if isinstance(finished.outcome, Exception):
            raise finished.outcome
        return finished.outcome

    def run[I, R](
        self, jobs: Iterable[tuple[I, Job]], decode: Callable[[I, object], R], *, stopping: Callable[[], bool]
    ) -> Iterator[Finished[I, R]]:
        queue = iter(jobs)
        job = next(queue, None)
        inflight: dict[Worker, _Running[I]] = {}
        while True:
            while not stopping() and job is not None and (worker := self._idle(inflight)) is not None:
                worker.submit(job[1])
                inflight[worker] = _Running(job[0], utcnow(), time.monotonic())
                job = next(queue, None)
            if not inflight:
                return
            patience = min(self._budget(worker) - running.elapsed for worker, running in inflight.items())
            readable = wait([worker.replies for worker in inflight], timeout=min(max(0.0, patience), _POLL_S))
            for worker, running in list(inflight.items()):
                settled = self._settle(worker, running, decode, readable=worker.replies in readable)
                if isinstance(settled, _Running):
                    inflight[worker] = settled
                    continue
                del inflight[worker]
                yield Finished(running.item, settled, running.started_at, running.elapsed)

    def _settle[I, R](
        self, worker: Worker, running: "_Running[I]", decode: Callable[[I, object], R], *, readable: bool
    ) -> "_Running[I] | R | Exception":
        if readable and not worker.ready:
            try:
                worker.awaken()
            except ModelUnavailableError as error:
                return error
            return replace(running, clock=time.monotonic())
        if readable:
            return _collected(worker, partial(decode, running.item))
        budget = self._budget(worker)
        if running.elapsed < budget:
            return running
        worker.kill()
        if not worker.ready:
            return ModelUnavailableError(f"the parser worker could not start: not ready after {budget:g} s")
        return UnitHungError(f"still running after {budget:g} s; its parser worker was killed")

    def _budget(self, worker: Worker) -> float:
        return self._sandbox.config.unit_timeout_s if worker.ready else _STARTUP_S

    def _idle(self, busy: Collection[Worker]) -> Worker | None:
        self._workers = [
            worker for worker in self._workers if worker in busy or worker.alive or self._discard(worker)
        ]
        for worker in self._workers:
            if worker not in busy:
                return worker
        if len(self._workers) < self._size:
            self._workers.append(self._sandbox.launch())
            return self._workers[-1]
        return None

    @staticmethod
    def _discard(worker: Worker) -> bool:
        worker.close()
        return False


@dataclass(frozen=True, slots=True)
class _Running[I]:
    item: I
    started_at: datetime
    clock: float

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.clock


def _collected[R](worker: Worker, decode: Decode[R]) -> R | Exception:
    try:
        return worker.collect(decode)
    except Exception as error:  # noqa: BLE001
        return error


def _import_path() -> list[str]:
    return [entry for entry in sys.path if entry and Path(entry).is_absolute() and Path(entry).is_dir()]


def worker_environment(scratch: Path, *, confined: bool | None = None) -> dict[str, str]:
    passed = (
        (*_PASSED_THROUGH, *_UNCONFINED_PASSED_THROUGH)
        if sys.platform == "linux" or confined is False
        else _PASSED_THROUGH
    )
    return {
        "HOME": str(Path.home()),
        "TMPDIR": str(scratch),
        "PATH": "/usr/bin:/bin",
        "LANG": os.environ.get("LANG", "en_US.UTF-8"),
        "HF_HUB_OFFLINE": "1",
        "NO_PROXY": "*",
        **{name: os.environ[name] for name in passed if name in os.environ},
    }


def _darwin_dir(name: int) -> Path:
    value = os.confstr(name)
    if value is None:
        raise RuntimeError(f"confstr({name}) is undefined: not macOS?")
    return Path(value).resolve()
