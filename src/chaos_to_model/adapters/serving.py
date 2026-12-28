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
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import IO, Protocol
from urllib.parse import urlsplit

from pydantic import ValidationError

from chaos_to_model.adapters.generator import probe_model
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.core.model import Frozen

_log = logging.getLogger(__name__)
_POLL_S = 0.5
_GRACE_S = 10.0
_GONE_S = 5.0
_GONE_POLL_S = 0.05
_LOG_TAIL_BYTES = 8192
_LOG_TAIL_LINES = 15
_LOG_TAIL_CHARS = 1500
_PS_TIME_FORMAT = "%a %b %d %H:%M:%S %Y"
_PROC_STAT_PGRP = 2
_PROC_STAT_START = 19
_RECORD = ".serving.json"
_ENDING = (signal.SIGTERM, signal.SIGHUP)
_HELD = (signal.SIGINT, *_ENDING)
_GONE = (ProcessLookupError, PermissionError)
_DEFAULT_PORTS = {"http": 80, "https": 443}
_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})
_SIDECAR_DIR_ENV = "C2M_SIDECAR_DIR"
_ROLE_MODEL_ENV: Mapping[str, str] = {
    "teacher": "C2M_TEACHER_MODEL",
    "judge": "C2M_JUDGE_MODEL",
    "describer": "C2M_DESCRIBER_MODEL",
    "glm-ocr": "C2M_GLM_MODEL",
    "paddleocr-vl": "C2M_PADDLE_MODEL",
    "paddleocr-vl-page": "C2M_PADDLE_MODEL",
}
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


def _serve_model_env(command: Sequence[str], model: str) -> dict[str, str]:
    if len(command) < 2 or not model or Path(command[0]).name != "serve.sh":  # noqa: PLR2004
        return {}
    env_var = _ROLE_MODEL_ENV.get(command[1])
    return {env_var: model} if env_var is not None else {}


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
    log_path: Path
    log_offset: int
    record: Path


_KEEPER: ContextVar[list[_Started] | None] = ContextVar("keeper", default=None)


def _never() -> bool:
    return False


def _already_started(started: Sequence[_Started], server: Servable) -> bool:
    env_overrides = _serve_model_env(server.serve, server.model)
    return any(
        running.server.serve == server.serve
        and _serve_model_env(running.server.serve, running.server.model) == env_overrides
        and (
            not _same_endpoint(running.server.base_url, server.base_url)
            or running.server.model == server.model
        )
        for running in started
    )


def _already_kept(keeper: Sequence[_Started] | None, server: Servable) -> bool:
    return keeper is not None and any(
        running.server.serve == server.serve
        and running.server.model == server.model
        and running.process.poll() is None
        for running in keeper
    )


def _check_batch_conflicts(servers: Mapping[str, Servable]) -> None:
    seen: list[tuple[str, Servable]] = []
    for name, server in servers.items():
        if not server.serve:
            continue
        for other_name, other in seen:
            if not _same_endpoint(other.base_url, server.base_url):
                continue
            if other.serve == server.serve and other.model == server.model:
                continue
            if probe_model(server.base_url, server.model)[0] and probe_model(other.base_url, other.model)[0]:
                continue
            raise ConfigError(
                f"{name}: cannot start {server.model} at {server.base_url}: "
                f"port is already claimed by {other_name} ({other.model}) in the same stage; "
                "give them different ports in c2m.toml"
            )
        seen.append((name, server))


def _endpoint_occupied(detail: str) -> bool:
    return "is unreachable" not in detail


def _start_servers(
    servers: Mapping[str, Servable],
    root: Path,
    started: list[_Started],
    *,
    stopping: Callable[[], bool],
    grace_s: float,
) -> None:
    keeper = _KEEPER.get()
    if not stopping():
        _check_batch_conflicts(servers)
    for name, server in servers.items():
        if stopping():
            break
        if not server.serve or _already_started(started, server) or _already_kept(keeper, server):
            continue
        ready, detail = probe_model(server.base_url, server.model)
        if ready:
            continue
        if keeper is not None and _evict_conflicts(keeper, server, grace_s):
            ready, detail = probe_model(server.base_url, server.model)
            if ready:
                continue
        if _endpoint_occupied(detail):
            raise ConfigError(
                f"{name}: cannot start {server.model} at {server.base_url}: "
                f"endpoint is already occupied ({detail}); stop the server on that port "
                "or configure a different port in c2m.toml"
            )
        _launch(name, server, root, started)


def _await_ready(started: list[_Started], *, stopping: Callable[[], bool], grace_s: float) -> None:
    for running in list(started):
        ready, failure = _ready(running, stopping)
        if ready:
            continue
        _stop([running], grace_s)
        started.remove(running)
        if failure is not None:
            tail = _log_tail(running.log_path, running.log_offset)
            message = f"{failure}\n{tail}" if tail else failure
            _log.warning("%s", message)
            raise ConfigError(message)
        _stop(started, grace_s)
        started.clear()
        return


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
            _start_servers(servers, root, started, stopping=stopping, grace_s=grace_s)
            _await_ready(started, stopping=stopping, grace_s=grace_s)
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


def _evict_conflicts(keeper: list[_Started], server: Servable, grace_s: float) -> bool:
    conflicts = [running for running in keeper if _same_endpoint(running.server.base_url, server.base_url)]
    if not conflicts:
        return False
    for running in conflicts:
        keeper.remove(running)
    _stop(conflicts, grace_s)
    return True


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
        if record is not None and _has_leftover_process(record):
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
        if _sidecar_relative(server.serve[0]) is not None:
            raise ConfigError(
                f"{name}: could not start {server.serve[0]!r}: sidecar script not found from {root} "
                f"or {_sidecar_dir()}; set {_SIDECAR_DIR_ENV} to your checkout's sidecar directory, "
                "or configure an absolute serve path"
            )
        raise ConfigError(f"{name}: could not start {server.serve[0]!r}: command not found from {root}")
    logs = root / LOGS
    logs.mkdir(exist_ok=True)
    log_path = logs / f"{name}.log"
    log = log_path.open("ab")
    log_offset = log.tell()
    overrides = _serve_model_env(resolved, server.model)
    env = {**os.environ, **overrides} if overrides else None
    _log.info("starting %s: %s", name, " ".join(resolved))
    with _held():
        try:
            process = subprocess.Popen(  # noqa: S603
                resolved,
                cwd=root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as error:
            log.close()
            raise ConfigError(f"{name}: could not start {resolved[0]!r}: {error}") from None
        record = logs / f"{name}-{process.pid}{_RECORD}"
        started.append(_Started(name, server, process, log, log_path, log_offset, record))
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


def _has_leftover_process(record: _Record) -> bool:
    if record.since is None:
        return False
    leader = _since(record.pid)
    if leader is not None:
        return leader == record.since
    return _orphaned_group(record.pid, record.since)


def _members_after(members: Sequence[str], since: str) -> bool:
    try:
        if sys.platform == "linux":
            origin = int(since)
            return all(int(member) >= origin for member in members)
        origin_dt = datetime.strptime(since, _PS_TIME_FORMAT).replace(tzinfo=UTC)
        return all(
            datetime.strptime(member, _PS_TIME_FORMAT).replace(tzinfo=UTC) >= origin_dt for member in members
        )
    except ValueError:
        return False


def _orphaned_group(pgid: int, since: str) -> bool:
    if pgid <= 1 or pgid == os.getpgid(0):
        return False
    try:
        os.killpg(pgid, 0)
    except _GONE:
        return False
    members = _group_starts(pgid)
    return bool(members) and _members_after(members, since)


def _group_starts(pgid: int) -> tuple[str, ...]:
    if sys.platform == "linux":
        starts: list[str] = []
        target = str(pgid)
        try:
            entries = list(Path("/proc").iterdir())
        except OSError:
            return ()
        for entry in entries:
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            fields = stat.rpartition(")")[2].split()
            if len(fields) > _PROC_STAT_START and fields[_PROC_STAT_PGRP] == target:
                starts.append(fields[_PROC_STAT_START])
        return tuple(starts)
    shown = subprocess.run(  # noqa: S603
        ("/bin/ps", "-o", "lstart=", "-g", str(pgid)),
        capture_output=True,
        text=True,
        check=False,
        env={"LC_ALL": "C"},
    )
    if shown.returncode != 0:
        return ()
    return tuple(line.strip() for line in shown.stdout.splitlines() if line.strip())


def _since(pid: int) -> str | None:
    if sys.platform == "linux":
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        return stat.rpartition(")")[2].split()[_PROC_STAT_START]
    shown = subprocess.run(  # noqa: S603
        ("/bin/ps", "-o", "lstart=", "-p", str(pid)),
        capture_output=True,
        text=True,
        check=False,
        env={"LC_ALL": "C"},
    )
    return shown.stdout.strip() or None


def _log_tail(path: Path, offset: int) -> str:
    try:
        size = path.stat().st_size
        start = offset if size >= offset else 0
        start = max(start, size - _LOG_TAIL_BYTES)
        with path.open("rb") as stream:
            stream.seek(start)
            raw = stream.read()
    except OSError:
        return ""
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    lines = text.splitlines()[-_LOG_TAIL_LINES:]
    tail = "\n".join(lines).strip()
    if len(tail) > _LOG_TAIL_CHARS:
        return f"…{tail[-(_LOG_TAIL_CHARS - 1) :]}"
    return tail


def _ready(running: _Started, stopping: Callable[[], bool]) -> tuple[bool, str | None]:
    server = running.server
    deadline = time.monotonic() + server.serve_timeout_s
    detail = "no readiness probe completed"
    while time.monotonic() < deadline:
        if stopping():
            _log.info("%s: stopped waiting for its server, since the run is stopping", running.name)
            return False, None
        ready, detail = probe_model(server.base_url, server.model)
        if ready:
            _log.info("%s is serving %s", running.name, server.model)
            return True, None
        status = running.process.poll()
        if status is not None:
            return (
                False,
                f"{running.name}: its server exited with status {status}; see {running.log_path}",
            )
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(_POLL_S, remaining))
    status = running.process.poll()
    if status is not None:
        return (
            False,
            f"{running.name}: its server exited with status {status}; see {running.log_path}",
        )
    timeout_message = (
        f"{running.name}: its server did not answer within {server.serve_timeout_s:g} s: "
        f"{detail}; see {running.log_path}"
    )
    return False, timeout_message


def _stop(started: Sequence[_Started], grace_s: float) -> None:
    if not started:
        return
    with _held():
        for running in started:
            _signal(running.process.pid, signal.SIGTERM)
        deadline = time.monotonic() + grace_s
        still_alive: list[_Started] = []
        for running in started:
            with contextlib.suppress(subprocess.TimeoutExpired):
                running.process.wait(timeout=max(0.0, deadline - time.monotonic()))
            if not _gone(running.process.pid, max(0.0, deadline - time.monotonic())):
                still_alive.append(running)
        for running in still_alive:
            _signal(running.process.pid, signal.SIGKILL)
        for running in started:
            running.process.wait()
            if running in still_alive:
                _gone(running.process.pid, _GONE_S)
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
        time.sleep(_GONE_POLL_S)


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
