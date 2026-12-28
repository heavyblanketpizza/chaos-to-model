import argparse
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

MAX_WINDOW_MINUTES = 30
DEFAULT_CAP_USD = 25.0
MAX_CAP_USD = 50.0
MARGIN_MINUTES = 3.0
DELETE_SLACK_MINUTES = 2.0
BALANCE_CUSHION_USD = 1.0
PROJECT_PREFIX = "c2m-"
REMOTE_DIR = "/root/c2m-pod"
POLL_SECONDS = 30.0
SSH_WAIT_MINUTES = 10.0
DEFAULT_IMAGE = "runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404"
MIN_CUDA = "13.0"
DISK_GB = 40
SSH_KEY = Path.home() / ".runpod" / "ssh" / "runpodctl-ssh-key"


class PlanError(ValueError): ...


class LaunchError(RuntimeError): ...


@dataclass(frozen=True, slots=True)
class Job:
    name: str
    minutes: float
    priority: int


@dataclass(frozen=True, slots=True)
class Gpu:
    gpu_id: str
    cloud: str
    price_per_hour: float


@dataclass(frozen=True, slots=True)
class Plan:
    pods: tuple[tuple[Job, ...], ...]
    deferred: tuple[Job, ...]
    too_long: tuple[Job, ...]
    gpu: Gpu
    window_minutes: float
    setup_minutes: float
    cap_usd: float
    cost_bound: float


@dataclass(frozen=True, slots=True)
class Pod:
    pod_id: str
    name: str
    running: bool


def plan(  # noqa: PLR0913
    jobs: Sequence[Job],
    gpu: Gpu,
    *,
    window_minutes: float = MAX_WINDOW_MINUTES,
    setup_minutes: float,
    cap_usd: float = DEFAULT_CAP_USD,
    max_pods: int = 20,
) -> Plan:
    if not 0 < window_minutes <= MAX_WINDOW_MINUTES:
        raise PlanError(f"a pod run lasts at most {MAX_WINDOW_MINUTES} minutes, not {window_minutes:g}")
    if not 0 < cap_usd <= MAX_CAP_USD:
        raise PlanError(f"a pod run costs at most ${MAX_CAP_USD:g}, not ${cap_usd:g}")
    capacity = window_minutes - setup_minutes - MARGIN_MINUTES
    if capacity <= 0:
        raise PlanError(
            f"{setup_minutes:g} minutes of setup and {MARGIN_MINUTES:g} kept at the end leave no time to work"
            f" in a {window_minutes:g}-minute window"
        )
    per_pod = gpu.price_per_hour * (window_minutes + DELETE_SLACK_MINUTES) / 60
    affordable = math.floor(cap_usd / per_pod + 1e-9)
    if affordable < 1:
        raise PlanError(f"${cap_usd:g} does not pay for one pod: one costs up to ${per_pod:.2f}")
    limit = min(max_pods, affordable)
    too_long = tuple(job for job in jobs if job.minutes > capacity)
    loads: list[float] = []
    pods: list[list[Job]] = []
    deferred: list[Job] = []
    for job in sorted(
        (job for job in jobs if job.minutes <= capacity), key=lambda j: (j.priority, -j.minutes, j.name)
    ):
        fitting = [index for index, load in enumerate(loads) if load + job.minutes <= capacity]
        if fitting:
            best = max(fitting, key=lambda index: loads[index])
            pods[best].append(job)
            loads[best] += job.minutes
        elif len(pods) < limit:
            pods.append([job])
            loads.append(job.minutes)
        else:
            deferred.append(job)
    return Plan(
        pods=tuple(tuple(pod) for pod in pods),
        deferred=tuple(deferred),
        too_long=too_long,
        gpu=gpu,
        window_minutes=window_minutes,
        setup_minutes=setup_minutes,
        cap_usd=cap_usd,
        cost_bound=len(pods) * per_pod,
    )


def price_of(listed: Sequence[Mapping[str, Any]], gpu_id: str, cloud: str) -> float:
    field_name = "communityPricePerHr" if cloud == "COMMUNITY" else "securePricePerHr"
    for gpu in listed:
        if (
            gpu.get("gpuId") == gpu_id
            and isinstance(gpu.get(field_name), int | float)
            and gpu[field_name] > 0
        ):
            return float(gpu[field_name])
    raise PlanError(f"{gpu_id} is not offered on the {cloud.lower()} cloud")


DEFAULT_GPUS = (
    ("NVIDIA GeForce RTX 4090", "COMMUNITY"),
    ("NVIDIA RTX 6000 Ada Generation", "COMMUNITY"),
    ("NVIDIA L40S", "COMMUNITY"),
    ("NVIDIA GeForce RTX 4090", "SECURE"),
    ("NVIDIA L40S", "SECURE"),
    ("NVIDIA A100 80GB PCIe", "COMMUNITY"),
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "COMMUNITY"),
    ("NVIDIA A100-SXM4-80GB", "SECURE"),
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "SECURE"),
    ("NVIDIA H100 NVL", "COMMUNITY"),
    ("NVIDIA H100 80GB HBM3", "COMMUNITY"),
    ("NVIDIA H100 80GB HBM3", "SECURE"),
)


def choose_gpu(listed: Sequence[Mapping[str, Any]], wanted: Sequence[tuple[str, str]]) -> Gpu:
    for gpu_id, cloud in wanted:
        try:
            return Gpu(gpu_id, cloud, price_of(listed, gpu_id, cloud))
        except PlanError:
            continue
    raise PlanError("none of " + ", ".join(f"{g} ({c.lower()})" for g, c in wanted) + " is in stock now")


ANNOUNCE = "c2m-ssh"
ANNOUNCE_COMMAND = f"bash -c 'echo {ANNOUNCE} $RUNPOD_PUBLIC_IP:$RUNPOD_TCP_PORT_22; exec /start.sh'"
_ANNOUNCED = re.compile(ANNOUNCE + r" (\d{1,3}(?:\.\d{1,3}){3}):(\d+)")


def endpoint_from_logs(lines: Sequence[str]) -> tuple[str, int] | None:
    for raw in lines:
        try:
            parsed: Any = json.loads(raw)
        except json.JSONDecodeError:
            parsed = raw
        text = (
            str(cast("dict[str, Any]", parsed).get("line", "")) if isinstance(parsed, dict) else str(parsed)
        )
        found = _ANNOUNCED.search(text)
        if found:
            return found.group(1), int(found.group(2))
    return None


_ADDRESS = re.compile(r"root@([\w.\-]+)")
_PORT = re.compile(r"-p\s+(\d+)")


def ssh_endpoint(info: Mapping[str, Any]) -> tuple[str, int] | None:
    for value in info.values():
        if not isinstance(value, str):
            continue
        address, port = _ADDRESS.search(value), _PORT.search(value)
        if address and port:
            return address.group(1), int(port.group(1))
    return None


class Runpod(Protocol):
    def balance(self) -> float: ...
    def pods(self) -> list[Pod]: ...
    def create(self, name: str, gpu: Gpu, image: str, disk_gb: int) -> str: ...
    def endpoint(self, pod_id: str) -> tuple[str, int] | None: ...
    def delete(self, pod_id: str) -> None: ...


class Remote(Protocol):
    def reachable(self, host: str, port: int) -> bool: ...
    def put(self, host: str, port: int, local: Path, remote: str) -> None: ...
    def start(self, host: str, port: int, command: str) -> None: ...
    def pull(self, host: str, port: int, remote: str, local: Path) -> None: ...
    def run(self, host: str, port: int, command: str) -> None: ...


class RunpodCtl:
    def _call(self, *args: str, timeout: float = 90) -> object:
        command = ["runpodctl", *args, "-o", "json"]
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)  # noqa: S603
        if done.returncode:
            raise LaunchError(f"runpodctl {' '.join(args)}: {done.stderr.strip() or done.stdout.strip()}")
        return json.loads(done.stdout) if done.stdout.strip() else None

    def balance(self) -> float:
        user = cast("Mapping[str, Any]", self._call("user"))
        return float(user["clientBalance"])

    def gpus(self) -> list[dict[str, Any]]:
        return list(cast("Sequence[dict[str, Any]]", self._call("gpu", "list")))

    def pods(self) -> list[Pod]:
        listed = cast("Sequence[dict[str, Any]]", self._call("pod", "list") or ())
        return [
            Pod(
                pod_id=str(pod["id"]),
                name=str(pod.get("name", "")),
                running=pod.get("desiredStatus") == "RUNNING",
            )
            for pod in listed
        ]

    def create(self, name: str, gpu: Gpu, image: str, disk_gb: int) -> str:
        made = cast(
            "Mapping[str, Any]",
            self._call(
                "pod", "create", "--name", name, "--gpu-id", gpu.gpu_id, "--cloud-type", gpu.cloud,
                "--image", image, "--container-disk-in-gb", str(disk_gb), "--ports", "22/tcp",
                "--min-cuda-version", MIN_CUDA, "--docker-args", ANNOUNCE_COMMAND, timeout=180,
            ),
        )  # fmt: skip
        return str(made["id"])

    def endpoint(self, pod_id: str) -> tuple[str, int] | None:
        try:
            info: object = self._call("ssh", "info", pod_id)
        except LaunchError:
            info = None
        found = ssh_endpoint(cast("dict[str, Any]", info)) if isinstance(info, dict) else None
        return found or endpoint_from_logs(self.logs(pod_id))

    def logs(self, pod_id: str) -> list[str]:
        try:
            command = ["runpodctl", "pod", "logs", pod_id]
            done = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)  # noqa: S603
        except subprocess.TimeoutExpired:
            return []
        return done.stdout.splitlines() if done.returncode == 0 else []

    def delete(self, pod_id: str) -> None:
        self._call("pod", "delete", pod_id)


class SshRemote:
    def __init__(self, known_hosts: Path) -> None:
        self._options = [
            "-i", str(SSH_KEY), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={known_hosts}",
            "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
        ]  # fmt: skip

    def _ssh(self, host: str, port: int, command: str) -> list[str]:
        return ["ssh", *self._options, "-p", str(port), f"root@{host}", command]

    def reachable(self, host: str, port: int) -> bool:
        try:
            done = subprocess.run(self._ssh(host, port, "true"), capture_output=True, timeout=30, check=False)  # noqa: S603
        except subprocess.TimeoutExpired:
            return False
        return done.returncode == 0

    def put(self, host: str, port: int, local: Path, remote: str) -> None:
        tar = shutil.which("tar")
        if tar is None:
            raise LaunchError("tar is not on PATH")
        packed = subprocess.run(  # noqa: S603
            [tar, "-C", str(local), "-czf", "-", "."],
            capture_output=True,
            check=True,
            env={**os.environ, "COPYFILE_DISABLE": "1"},
        )
        subprocess.run(  # noqa: S603
            self._ssh(host, port, f"mkdir -p {remote} && tar -C {remote} -xzf -"),
            input=packed.stdout, capture_output=True, timeout=300, check=True,
        )  # fmt: skip

    def start(self, host: str, port: int, command: str) -> None:
        subprocess.run(self._ssh(host, port, command), capture_output=True, timeout=60, check=True)  # noqa: S603

    def run(self, host: str, port: int, command: str) -> None:
        subprocess.run(self._ssh(host, port, command), capture_output=True, timeout=60, check=False)  # noqa: S603

    def pull(self, host: str, port: int, remote: str, local: Path) -> None:
        local.mkdir(parents=True, exist_ok=True)
        try:
            packed = subprocess.run(  # noqa: S603
                self._ssh(host, port, f"test -d {remote} && tar -C {remote} --exclude='._*' -czf - ."),
                capture_output=True, timeout=120, check=False,
            )  # fmt: skip
        except subprocess.TimeoutExpired:
            return
        if packed.returncode == 0 and packed.stdout:
            tar = shutil.which("tar")
            if tar is None:
                raise LaunchError("tar is not on PATH")
            subprocess.run([tar, "-C", str(local), "-xzf", "-"], input=packed.stdout, check=False)  # noqa: S603


@dataclass(slots=True)
class PodRun:
    name: str
    pod_id: str
    jobs: tuple[Job, ...]
    created_at: float
    endpoint: tuple[str, int] | None = None
    ready_at: float | None = None
    done_at: float | None = None
    deleted_at: float | None = None
    self_deleted: bool = False


@dataclass(slots=True)
class Launched:
    pods: list[PodRun] = field(default_factory=list[PodRun])
    done: list[str] = field(default_factory=list[str])
    missing: list[str] = field(default_factory=list[str])
    deferred: list[str] = field(default_factory=list[str])
    cost_usd: float = 0.0
    out: Path | None = None


def launch(  # noqa: PLR0913
    planned: Plan,
    *,
    jobs_dir: Path,
    payload: Path,
    out: Path,
    image: str,
    prefix: str,
    runpod: Runpod,
    remote: Remote,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    spawn_reaper: Callable[[str, float], None] | None = None,
    allow_concurrent: bool = False,
    self_delete_grace: float = 0.0,
    disk_gb: int = DISK_GB,
    log: Callable[[str], None] = print,
) -> Launched:
    _preflight(planned, runpod, allow_concurrent=allow_concurrent)
    start = clock()
    deadline = start + planned.window_minutes * 60
    out.mkdir(parents=True, exist_ok=True)
    (spawn_reaper or _spawn_reaper(out))(f"{prefix}-", deadline + 60)
    launched = Launched(deferred=[job.name for job in planned.deferred], out=out)
    runs: list[PodRun] = []
    try:
        for index, jobs in enumerate(planned.pods):
            name = f"{prefix}-{index}"
            try:
                pod_id = runpod.create(name, planned.gpu, image, disk_gb)
            except LaunchError as error:
                log(f"could not create {name}: {error}")
                launched.missing.extend(job.name for job in jobs)
                continue
            runs.append(PodRun(name, pod_id, jobs, clock()))
            log(f"created {name} ({pod_id}) for {len(jobs)} jobs")
        ready_by = start + min(planned.setup_minutes, SSH_WAIT_MINUTES) * 60
        _reach(runs, runpod, remote, until=ready_by, clock=clock, sleep=sleep, log=log)
        for run in runs:
            if run.endpoint is None:
                _delete(run, runpod, clock, log, why="never answered on SSH")
                continue
            staged = _stage(run, jobs_dir, payload, out / "staging" / run.name, deadline)
            try:
                remote.put(*run.endpoint, staged, REMOTE_DIR)
                remote.start(*run.endpoint, start_command(deadline))
            except (OSError, subprocess.SubprocessError) as error:
                _delete(run, runpod, clock, log, why=f"it could not be started ({type(error).__name__})")
                continue
            log(f"{run.name}: started")
        _watch(
            runs,
            out,
            runpod,
            remote,
            deadline=deadline,
            grace=self_delete_grace,
            clock=clock,
            sleep=sleep,
            log=log,
        )
    finally:
        for run in runs:
            if run.deleted_at is None:
                _delete(run, runpod, clock, log, why="the run ended")
        _sweep(runpod, f"{prefix}-", log)
        launched.pods = runs
        launched.cost_usd = sum(
            ((run.deleted_at or clock()) - run.created_at) / 3600 * planned.gpu.price_per_hour for run in runs
        )
        _collect(runs, out, launched)
        (out / "launch.json").write_text(
            json.dumps(_record(planned, launched), indent=1) + "\n", encoding="utf-8"
        )
    return launched


def window_job(name: str, setup_minutes: float) -> Job:
    return Job(name, MAX_WINDOW_MINUTES - setup_minutes - MARGIN_MINUTES, 0)


def plan_first(
    jobs: Sequence[Job],
    setup_minutes: float,
    wanted: Sequence[tuple[str, str]],
    listed: Sequence[Mapping[str, Any]],
    *,
    cap_usd: float,
) -> Plan:
    try:
        gpu = choose_gpu(listed, wanted)
    except PlanError:
        raise PlanError("Runpod lists none of the wanted GPUs now") from None
    return plan(jobs, gpu, setup_minutes=setup_minutes, cap_usd=cap_usd)


def run_batch(  # noqa: PLR0913
    jobs: Sequence[Job],
    setup_minutes: float,
    wanted: Sequence[tuple[str, str]],
    *,
    gpus: Callable[[], Sequence[Mapping[str, Any]]],
    go: Callable[[Plan], Launched],
    cap_usd: float = DEFAULT_CAP_USD,
    window_minutes: float = MAX_WINDOW_MINUTES,
    max_pods: int = 20,
    log: Callable[[str], None] = print,
) -> tuple[Plan, Launched]:
    tried: list[str] = []
    for gpu_id, cloud in wanted:
        try:
            gpu = Gpu(gpu_id, cloud, price_of(gpus(), gpu_id, cloud))
        except PlanError:
            continue
        try:
            planned = plan(
                jobs,
                gpu,
                window_minutes=window_minutes,
                setup_minutes=setup_minutes,
                cap_usd=cap_usd,
                max_pods=max_pods,
            )
        except PlanError as error:
            log(f"{gpu_id} ({cloud.lower()}): {error}; trying the next GPU")
            tried.append(f"{gpu_id} ({cloud.lower()}): {error}")
            continue
        log(describe(planned))
        if not planned.pods:
            return planned, Launched(deferred=[job.name for job in planned.deferred])
        launched = go(planned)
        if launched.pods:
            return planned, launched
        tried.append(f"{gpu_id} ({cloud.lower()})")
        log(f"no {gpu_id} ({cloud.lower()}) pod could be created; trying the next GPU")
    raise PlanError("no wanted GPU could be created now" + (f"; tried {', '.join(tried)}" if tried else ""))


def _preflight(planned: Plan, runpod: Runpod, *, allow_concurrent: bool) -> None:
    if not allow_concurrent:
        busy = [pod.name for pod in runpod.pods() if pod.running and pod.name.startswith(PROJECT_PREFIX)]
        if busy:
            raise LaunchError(f"another of the project's pods is running: {', '.join(sorted(busy))}")
    balance = runpod.balance()
    if balance < planned.cost_bound + BALANCE_CUSHION_USD:
        raise LaunchError(
            f"the Runpod balance, ${balance:.2f}, cannot cover this run's bound of ${planned.cost_bound:.2f}"
            f" and a ${BALANCE_CUSHION_USD:g} cushion"
        )


def _reach(  # noqa: PLR0913
    runs: Sequence[PodRun],
    runpod: Runpod,
    remote: Remote,
    *,
    until: float,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    log: Callable[[str], None],
) -> None:
    waiting = list(runs)
    while waiting and clock() < until:
        for run in list(waiting):
            found = runpod.endpoint(run.pod_id)
            if found is not None and remote.reachable(*found):
                run.endpoint = found
                run.ready_at = clock()
                waiting.remove(run)
                log(f"{run.name}: SSH at {found[0]}:{found[1]}")
        if waiting:
            sleep(10)


def _stage(run: PodRun, jobs_dir: Path, payload: Path, staged: Path, deadline: float) -> Path:
    if staged.exists():
        shutil.rmtree(staged)
    shutil.copytree(payload, staged)
    (staged / "jobs").mkdir(exist_ok=True)
    for job in run.jobs:
        shutil.copy2(jobs_dir / f"{job.name}.json", staged / "jobs" / f"{job.name}.json")
    (staged / "deadline").write_text(f"{int(deadline)}\n", encoding="utf-8")
    (staged / "pod.json").write_text(
        json.dumps({"name": run.name, "jobs": [job.name for job in run.jobs]}) + "\n", encoding="utf-8"
    )
    return staged


def start_command(deadline: float) -> str:
    detached = (
        f"DEADLINE={int(deadline)} setsid nohup bash bootstrap.sh > out/bootstrap.log 2>&1 < /dev/null &"
    )
    return f"mkdir -p {REMOTE_DIR}/out && cd {REMOTE_DIR} && {{ {detached} }} && echo started"


def _watch(  # noqa: PLR0913
    runs: Sequence[PodRun],
    out: Path,
    runpod: Runpod,
    remote: Remote,
    *,
    deadline: float,
    grace: float,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    log: Callable[[str], None],
) -> None:
    while True:
        active = [run for run in runs if run.deleted_at is None and run.endpoint is not None]
        if not active:
            return
        now = clock()
        last = now >= deadline - MARGIN_MINUTES * 60
        alive = {pod.pod_id for pod in runpod.pods()} if any(run.done_at for run in active) else set[str]()
        for run in active:
            _tend(
                run, out, runpod, remote, now=now, last=last, alive=alive, grace=grace, clock=clock, log=log
            )
        if not last:
            sleep(POLL_SECONDS)


def _tend(  # noqa: PLR0913
    run: PodRun,
    out: Path,
    runpod: Runpod,
    remote: Remote,
    *,
    now: float,
    last: bool,
    alive: set[str],
    grace: float,
    clock: Callable[[], float],
    log: Callable[[str], None],
) -> None:
    if run.endpoint is None:
        return
    if run.done_at is not None and run.pod_id not in alive:
        run.deleted_at, run.self_deleted = now, True
        log(f"{run.name} deleted itself {now - run.done_at:.0f} s after its jobs were done")
        return
    local = out / "pods" / run.name
    if run.done_at is None:
        remote.pull(*run.endpoint, f"{REMOTE_DIR}/out", local)
        if (local / "DONE").exists():
            run.done_at = now
            if grace <= 0:
                remote.run(*run.endpoint, f"touch {REMOTE_DIR}/out/ACK")
                _delete(run, runpod, clock, log, why="its jobs are done")
                return
            log(f"{run.name}: done; leaving it {grace:.0f} s to delete itself")
    if run.done_at is not None and now - run.done_at > grace:
        _delete(run, runpod, clock, log, why="it did not delete itself")
    elif last:
        _delete(run, runpod, clock, log, why="the deadline is near")


def _delete(
    run: PodRun, runpod: Runpod, clock: Callable[[], float], log: Callable[[str], None], *, why: str
) -> None:
    try:
        runpod.delete(run.pod_id)
    except LaunchError as error:
        log(f"{run.name}: deleting failed ({error}); the pod's watchdog and the reaper will retry")
        return
    run.deleted_at = clock()
    log(f"deleted {run.name} ({run.pod_id}): {why}")


def _sweep(runpod: Runpod, prefix: str, log: Callable[[str], None]) -> None:
    try:
        stray = [pod for pod in runpod.pods() if pod.name.startswith(prefix)]
    except LaunchError:
        return
    for pod in stray:
        try:
            runpod.delete(pod.pod_id)
            log(f"deleted stray {pod.name} ({pod.pod_id})")
        except LaunchError as error:
            log(f"could not delete stray {pod.name}: {error}")


def _collect(runs: Sequence[PodRun], out: Path, launched: Launched) -> None:
    results = out / "results"
    results.mkdir(parents=True, exist_ok=True)
    for run in runs:
        for job in run.jobs:
            found = out / "pods" / run.name / "results" / f"{job.name}.json"
            if found.is_file():
                shutil.copy2(found, results / found.name)
                launched.done.append(job.name)
            else:
                launched.missing.append(job.name)


def _record(planned: Plan, launched: Launched) -> dict[str, Any]:
    return {
        "gpu": {
            "id": planned.gpu.gpu_id,
            "cloud": planned.gpu.cloud,
            "price_per_hour": planned.gpu.price_per_hour,
        },
        "window_minutes": planned.window_minutes,
        "cap_usd": planned.cap_usd,
        "cost_bound_usd": planned.cost_bound,
        "cost_usd": launched.cost_usd,
        "pods": [
            {
                "name": run.name,
                "id": run.pod_id,
                "jobs": [job.name for job in run.jobs],
                "created_at": run.created_at,
                "ready_at": run.ready_at,
                "done_at": run.done_at,
                "deleted_at": run.deleted_at,
                "self_deleted": run.self_deleted,
            }
            for run in launched.pods
        ],
        "done": sorted(launched.done),
        "missing": sorted(launched.missing),
        "deferred": sorted(launched.deferred),
        "too_long": sorted(job.name for job in planned.too_long),
    }


def _spawn_reaper(out: Path) -> Callable[[str, float], None]:
    def spawn(prefix: str, at: float) -> None:
        with (out / "reaper.log").open("a", encoding="utf-8") as written:
            reaper = subprocess.Popen(  # noqa: S603
                [sys.executable, str(Path(__file__).resolve()), "reap", "--prefix", prefix, "--at", str(at)],
                stdout=written, stderr=written, stdin=subprocess.DEVNULL, start_new_session=True,
            )  # fmt: skip
        if platform.system() == "Darwin" and (caffeinate := shutil.which("caffeinate")):
            for pid in (reaper.pid, os.getpid()):
                subprocess.Popen(  # noqa: S603
                    [caffeinate, "-i", "-w", str(pid)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
                )  # fmt: skip

    return spawn


def reap(
    runpod: Runpod,
    *,
    prefix: str,
    at: float,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> list[str]:
    while clock() < at:
        sleep(min(60.0, at - clock()))
    deleted: list[str] = []
    for pod in runpod.pods():
        if pod.name.startswith(prefix):
            runpod.delete(pod.pod_id)
            deleted.append(pod.name)
    return deleted


def _jobs_from(index: Path) -> list[Job]:
    listed = json.loads(index.read_text(encoding="utf-8"))
    return [Job(str(job["name"]), float(job["minutes"]), int(job["priority"])) for job in listed]


def wanted_gpus(given: Sequence[str] | None) -> list[tuple[str, str]]:
    if not given:
        return list(DEFAULT_GPUS)
    wanted: list[tuple[str, str]] = []
    for option in given:
        named = option.endswith((":SECURE", ":COMMUNITY"))
        gpu_id, _, cloud = option.rpartition(":") if named else (option, "", "")
        wanted.append((gpu_id, cloud or "COMMUNITY"))
    return wanted


def describe(planned: Plan) -> str:
    gpu = planned.gpu
    header = (
        f"{len(planned.pods)} x {gpu.gpu_id} ({gpu.cloud.lower()}, ${gpu.price_per_hour:.2f}/h) for at most"
        f" {planned.window_minutes:g} minutes: at most ${planned.cost_bound:.2f} (cap ${planned.cap_usd:g})"
    )
    lines = [header]
    lines += [
        f"  pod {index}: {', '.join(job.name for job in jobs)} ({sum(job.minutes for job in jobs):.0f} min)"
        for index, jobs in enumerate(planned.pods)
    ]
    if planned.deferred:
        lines.append(f"  deferred to a later run: {', '.join(job.name for job in planned.deferred)}")
    if planned.too_long:
        lines.append(f"  cannot fit any window: {', '.join(job.name for job in planned.too_long)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a batch of jobs on Runpod pods inside a time box and a cap."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="plan a batch, and unless --dry-run, run it")
    run.add_argument("--jobs", type=Path, required=True, help="job files and their index.json")
    run.add_argument("--payload", type=Path, required=True, help="bootstrap.sh and what it runs")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument(
        "--gpu",
        action="append",
        metavar="ID:CLOUD",
        help="a GPU to accept, as runpodctl names it, with its cloud; repeat in order of preference",
    )
    run.add_argument("--window", type=float, default=MAX_WINDOW_MINUTES, help="minutes, at most 30")
    run.add_argument("--cap", type=float, default=DEFAULT_CAP_USD, help="dollars, at most 50")
    run.add_argument("--setup-minutes", type=float, default=8.0)
    run.add_argument("--max-pods", type=int, default=20)
    run.add_argument("--image", default=DEFAULT_IMAGE)
    run.add_argument("--dry-run", action="store_true")
    run.add_argument(
        "--allow-concurrent", action="store_true", help="start beside another of the project's pods"
    )
    reaper = sub.add_parser("reap", help="at a time, delete the pods whose names start with a prefix")
    reaper.add_argument("--prefix", required=True)
    reaper.add_argument("--at", type=float, required=True)
    args = parser.parse_args(argv)

    runpod = RunpodCtl()
    if args.command == "reap":
        if not str(args.prefix).startswith(PROJECT_PREFIX):
            parser.error(f"the prefix must start with {PROJECT_PREFIX!r}")
        print(f"deleted: {reap(runpod, prefix=args.prefix, at=args.at)}", flush=True)
        return 0
    gpu = choose_gpu(runpod.gpus(), wanted_gpus(args.gpu))
    planned = plan(
        _jobs_from(args.jobs / "index.json"),
        gpu,
        window_minutes=args.window,
        setup_minutes=args.setup_minutes,
        cap_usd=args.cap,
        max_pods=args.max_pods,
    )
    print(describe(planned), flush=True)
    if args.dry_run or not planned.pods:
        return 0
    prefix = f"{PROJECT_PREFIX}pod-{time.strftime('%m%d%H%M', time.gmtime())}"
    launched = launch(
        planned, jobs_dir=args.jobs, payload=args.payload, out=args.out, image=args.image, prefix=prefix,
        runpod=runpod, remote=SshRemote(args.out / "known_hosts"), allow_concurrent=args.allow_concurrent,
    )  # fmt: skip
    print(
        f"done {len(launched.done)}, missing {len(launched.missing)}, deferred {len(launched.deferred)};"
        f" about ${launched.cost_usd:.2f}",
        flush=True,
    )
    return 0 if not launched.missing else 1


if __name__ == "__main__":
    sys.exit(main())
