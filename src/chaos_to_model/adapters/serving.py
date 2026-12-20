import contextlib
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import IO, Protocol
from urllib.parse import urlsplit

from pydantic import ValidationError

from chaos_to_model.adapters.generator import probe_model
from chaos_to_model.core.model import Frozen

_log = logging.getLogger(__name__)
_POLL_S = 0.5
_GRACE_S = 10.0
_GONE_S = 5.0
_RECORD = ".serving.json"
_ENDING = (signal.SIGTERM, signal.SIGHUP)
_HELD = (signal.SIGINT, *_ENDING)
_GONE = (ProcessLookupError, PermissionError)
_DEFAULT_PORTS = {"http": 80, "https": 443}
_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})
_SIDECAR_DIR_ENV = "C2M_SIDECAR_DIR"
LOGS = "logs"


def _sidecar_dir() -> Path:
    configured = os.environ.get(_SIDECAR_DIR_ENV, "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parents[3] / "sidecar"


def _sidecar_relative(program: str) -> Path | None:
    match Path(program).parts:
        case ("sidecar", first, *rest) | ("<checkout>", "sidecar", first, *rest):
            tail = (first, *rest)
        case _:
            return None
    return None if ".." in tail else Path(*tail)


def resolve_serve(command: Sequence[str], root: Path) -> tuple[str, ...] | None:
    if not command:
        return None
    program, *args = command
    if "/" not in program:
        found = shutil.which(program)
        return None if found is None else (found, *args)
    direct = (root / Path(program).expanduser()).resolve()
    if direct.is_file():
        return (str(direct), *args)
    relative = _sidecar_relative(program)
    if relative is not None:
        sidecar = _sidecar_dir() / relative
        if sidecar.is_file():
            return (str(sidecar), *args)
    return None


class Servable(Protocol):
    @property
    def base_url(self) -> str: ...
    @property
    def model(self) -> str: ...
    @property
    def serve(self) -> tuple[str, ...]: ...
    @property
    def serve_timeout_s(self) -> float: ...


class _Record(Frozen):
    name: str
    pid: int
    since: str | None
    by: int
    by_since: str | None
    serve: tuple[str, ...]


@dataclass(slots=True)
class _Started:
    name: str
    server: Servable
    process: subprocess.Popen[bytes]
    log: IO[bytes]
    record: Path


_KEEPER: ContextVar[list[_Started] | None] = ContextVar("keeper", default=None)


def _never() -> bool:
    return False


@contextlib.contextmanager
def served(
    servers: Mapping[str, Servable],
    root: Path,
    *,
    stopping: Callable[[], bool] = _never,
    grace_s: float = _GRACE_S,
) -> Generator[None]:
    with _ended_by_signals():
        started: list[_Started] = []
        try:
            keeper = _KEEPER.get()
            stop_leftovers(root, grace_s=grace_s)
            for name, server in servers.items():
                if stopping():
                    break
                if not server.serve or any(running.server.serve == server.serve for running in started):
                    continue
                if keeper is not None and any(
                    running.server.serve == server.serve and running.process.poll() is None
                    for running in keeper
                ):
                    continue
                if probe_model(server.base_url, server.model)[0]:
                    continue
                if keeper is not None:
                    _evict_conflicts(keeper, server, grace_s)
                _launch(name, server, root, started)
            for running in list(started):
                if not _ready(running, stopping):
                    _stop([running], grace_s)
                    started.remove(running)
            yield
            if keeper is not None:
                keeper.extend(started)
                started.clear()
        finally:
            _stop(started, grace_s)


def _endpoint(base_url: str) -> tuple[str, int] | None:
    parts = urlsplit(base_url)
    host = parts.hostname
    if host is None:
        return None
    try:
        port = parts.port
    except ValueError:
        return None
    if port is None:
        port = _DEFAULT_PORTS.get(parts.scheme)
    return None if port is None else (host.lower(), port)


def _same_endpoint(first: str, second: str) -> bool:
    left, right = _endpoint(first), _endpoint(second)
    if left is None or right is None or left[1] != right[1]:
        return False
    return left[0] == right[0] or (left[0] in _LOOPBACK and right[0] in _LOOPBACK)


def _evict_conflicts(keeper: list[_Started], server: Servable, grace_s: float) -> None:
    conflicts = [running for running in keeper if _same_endpoint(running.server.base_url, server.base_url)]
    if not conflicts:
        return
    for running in conflicts:
        keeper.remove(running)
    _stop(conflicts, grace_s)


@contextlib.contextmanager
def kept(*, grace_s: float = _GRACE_S) -> Generator[None]:
    keeper: list[_Started] = []
    token = _KEEPER.set(keeper)
    with _ended_by_signals():
        try:
            yield
        finally:
            _KEEPER.reset(token)
            _stop(keeper, grace_s)


def stop_leftovers(root: Path, *, grace_s: float = _GRACE_S) -> tuple[str, ...]:
    stopped: list[str] = []
    for path in sorted((root / LOGS).glob(f"*{_RECORD}")):
        record = _read(path)
        if record is not None and (record.by == os.getpid() or _alive(record.by, record.by_since)):
            continue
        if record is not None and _alive(record.pid, record.since):
            _log.warning(
                "stopping %s's server (pid %d): an earlier c2m started it and left it running",
                record.name,
                record.pid,
            )
            _end_group(record.pid, grace_s)
            stopped.append(record.name)
        path.unlink(missing_ok=True)
    return tuple(stopped)


def _launch(name: str, server: Servable, root: Path, started: list[_Started]) -> None:
    resolved = resolve_serve(server.serve, root)
    if resolved is None:
        _log.warning("%s: could not start %r: command not found from %s", name, server.serve[0], root)
        return
    logs = root / LOGS
    logs.mkdir(exist_ok=True)
    log = (logs / f"{name}.log").open("ab")
    _log.info("starting %s: %s", name, " ".join(resolved))
    with _held():
        try:
            process = subprocess.Popen(  # noqa: S603
                resolved,
                cwd=root,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as error:
            log.close()
            _log.warning("%s: could not start %r: %s", name, resolved[0], error)
            return
        record = logs / f"{name}-{process.pid}{_RECORD}"
        started.append(_Started(name, server, process, log, record))
        _remember(record, name, process.pid, resolved)


def _remember(path: Path, name: str, pid: int, serve: Sequence[str]) -> None:
    record = _Record(
        name=name,
        pid=pid,
        since=_since(pid),
        by=os.getpid(),
        by_since=_since(os.getpid()),
        serve=tuple(serve),
    )
    path.write_text(record.model_dump_json(), encoding="utf-8")


def _read(path: Path) -> _Record | None:
    try:
        return _Record.model_validate_json(path.read_bytes())
    except (OSError, ValidationError):
        return None


def _alive(pid: int, since: str | None) -> bool:
    return since is not None and _since(pid) == since


def _since(pid: int) -> str | None:
    if sys.platform == "linux":
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        return stat.rpartition(")")[2].split()[19]
    shown = subprocess.run(  # noqa: S603
        ("/bin/ps", "-o", "lstart=", "-p", str(pid)),
        capture_output=True,
        text=True,
        check=False,
        env={"LC_ALL": "C"},
    )
    return shown.stdout.strip() or None


def _ready(running: _Started, stopping: Callable[[], bool]) -> bool:
    server = running.server
    deadline = time.monotonic() + server.serve_timeout_s
    detail = "no readiness probe completed"
    while time.monotonic() < deadline:
        if stopping():
            _log.info("%s: stopped waiting for its server, since the run is stopping", running.name)
            return False
        ready, detail = probe_model(server.base_url, server.model)
        if ready:
            _log.info("%s is serving %s", running.name, server.model)
            return True
        status = running.process.poll()
        if status is not None:
            _log.warning(
                "%s: its server exited with status %d; see %s", running.name, status, running.log.name
            )
            return False
        time.sleep(_POLL_S)
    _log.warning(
        "%s: its server did not answer within %g s: %s; see %s",
        running.name,
        server.serve_timeout_s,
        detail,
        running.log.name,
    )
    return False


def _stop(started: Sequence[_Started], grace_s: float) -> None:
    if not started:
        return
    with _held():
        for running in started:
            _signal(running.process.pid, signal.SIGTERM)
        deadline = time.monotonic() + grace_s
        for running in started:
            with contextlib.suppress(subprocess.TimeoutExpired):
                running.process.wait(timeout=max(0.0, deadline - time.monotonic()))
        for running in started:
            _signal(running.process.pid, signal.SIGKILL)
            running.process.wait()
            running.log.close()
            running.record.unlink(missing_ok=True)
            _log.info("%s stopped", running.name)


def _end_group(pgid: int, grace_s: float) -> None:
    with _held():
        _signal(pgid, signal.SIGTERM)
        if not _gone(pgid, grace_s):
            _signal(pgid, signal.SIGKILL)
            _gone(pgid, _GONE_S)


def _signal(pgid: int, signum: int) -> None:
    with contextlib.suppress(*_GONE):
        os.killpg(pgid, signum)


def _gone(pgid: int, within_s: float) -> bool:
    deadline = time.monotonic() + within_s
    while True:
        try:
            os.killpg(pgid, 0)
        except _GONE:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)


@contextlib.contextmanager
def _ended_by_signals() -> Generator[None]:
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    replaced = [signum for signum in _ENDING if signal.getsignal(signum) == signal.SIG_DFL]
    for signum in replaced:
        signal.signal(signum, _end)
    try:
        yield
    finally:
        for signum in replaced:
            signal.signal(signum, signal.SIG_DFL)


def _end(signum: int, _frame: FrameType | None) -> None:
    raise SystemExit(128 + signum)


@contextlib.contextmanager
def _held() -> Generator[None]:
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    caught: list[int] = []

    def hold(signum: int, _frame: FrameType | None) -> None:
        caught.append(signum)

    previous = {signum: signal.getsignal(signum) for signum in _HELD}
    held = {signum: handler for signum, handler in previous.items() if handler not in (signal.SIG_IGN, None)}
    for signum in held:
        signal.signal(signum, hold)
    try:
        yield
    finally:
        for signum, handler in held.items():
            signal.signal(signum, handler)
        for signum in dict.fromkeys(caught):
            signal.raise_signal(signum)
