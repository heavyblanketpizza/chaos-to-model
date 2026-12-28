import argparse
import json
import shlex
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from chaos_to_model.config import load_config
from chaos_to_model.core.errors import ConfigError
from scripts import pod_launch as launcher

ROOT = Path(__file__).resolve().parents[1]
PAYLOAD = ROOT / "scripts" / "serve_pod"
OUT = ROOT / "outputs" / "serve"
JOB = "serve"
VLLM_PROJECT = ("sidecar/vllm/pyproject.toml", "sidecar/vllm/uv.lock")
REMOTE_PORT = 8000
SETUP_MINUTES = 3.0
DEFAULT_CAP_USD = 5.0
DISK_GB = 150
MAX_MODEL_LEN = 32768
MIN_SEQS = 16
SERVER_ARGS = ("--moe-backend", "triton")
QWEN4_SERVER_ARGS = (
    "--trust-remote-code",
    "--enable-prefix-caching",
    "--tensor-parallel-size",
    "1",
    "--disable-flashinfer-autotune",
    "--kv-cache-dtype",
    "fp8",
    "--attention-config.indexer_kv_dtype",
    "fp8",
    "--reasoning-parser",
    "qwen4",
)
MULTIMODAL_LIMIT = ("--limit-mm-per-prompt", '{"image": 8, "video": 0}')
GPUS = (
    ("NVIDIA A100-SXM4-80GB", "COMMUNITY"),
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "COMMUNITY"),
    ("NVIDIA A100-SXM4-80GB", "SECURE"),
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "SECURE"),
    ("NVIDIA H100 80GB HBM3", "COMMUNITY"),
    ("NVIDIA H100 80GB HBM3", "SECURE"),
)
QWEN4_GPUS = (
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "COMMUNITY"),
    ("NVIDIA H100 PCIe", "COMMUNITY"),
    ("NVIDIA H100 NVL", "COMMUNITY"),
    ("NVIDIA H100 80GB HBM3", "COMMUNITY"),
    ("NVIDIA H200", "COMMUNITY"),
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "SECURE"),
    ("NVIDIA H100 PCIe", "SECURE"),
    ("NVIDIA H100 NVL", "SECURE"),
    ("NVIDIA H100 80GB HBM3", "SECURE"),
    ("NVIDIA H200", "SECURE"),
)
JUDGE_GPUS = (
    ("NVIDIA A40", "SECURE"),
    ("NVIDIA L40S", "COMMUNITY"),
    ("NVIDIA L40S", "SECURE"),
    *GPUS,
)
ROLES = ("generator", "judge")


class ServeError(RuntimeError): ...


@dataclass(frozen=True, slots=True)
class Served:
    role: str
    model: str
    revision: str
    port: int
    concurrency: int
    text_only: bool = False


def served_for(config_path: Path, role: str, *, text_only: bool = False) -> Served:
    if role not in ROLES:
        raise ServeError(f"serve a {' or a '.join(ROLES)}, not {role!r}")
    config = load_config(config_path)
    if role == "judge":
        config.validate_judge_family()
    model_config = config.generator if role == "generator" else config.judge
    if model_config.revision is None:
        raise ServeError(
            f"[{role}] revision is not set: pin the snapshot the pod serves, so every row names what made it"
        )
    url = urlsplit(model_config.base_url)
    if url.hostname not in {"127.0.0.1", "localhost"} or url.port is None:
        raise ServeError(
            f"[{role}] base_url {model_config.base_url} is not a local port the tunnel can serve"
        )
    return Served(
        role, model_config.model, model_config.revision, url.port, model_config.concurrency, text_only
    )


def is_qwen4(model: str) -> bool:
    return "qwen4" in model.lower()


def default_gpus_for(served: Served) -> tuple[tuple[str, str], ...]:
    if is_qwen4(served.model):
        return QWEN4_GPUS
    if "gemma" in served.model.lower():
        return GPUS
    return JUDGE_GPUS if served.role == "judge" else GPUS


def server_args(served: Served) -> list[str]:
    mode = ["--language-model-only"] if served.text_only else list(MULTIMODAL_LIMIT)
    base = QWEN4_SERVER_ARGS if is_qwen4(served.model) else SERVER_ARGS
    return ["--max-num-seqs", str(max(MIN_SEQS, served.concurrency)), *base, *mode]


def port_free(port: int) -> bool:
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) != 0


def stage(directory: Path, served: Served, *, root: Path = ROOT) -> tuple[Path, Path]:
    payload = directory / "payload"
    if payload.exists():
        shutil.rmtree(payload)
    shutil.copytree(PAYLOAD, payload)
    git = shutil.which("git")
    tar = shutil.which("tar")
    if git is None or tar is None:
        raise RuntimeError("git and tar must be on PATH to stage the vLLM project")
    archive = subprocess.run(  # noqa: S603
        [git, "archive", "--format=tar", "HEAD", "--", *VLLM_PROJECT],
        cwd=root,
        capture_output=True,
        check=True,
    )
    unpacked = directory / "unpacked"
    unpacked.mkdir(parents=True, exist_ok=True)
    subprocess.run([tar, "-x", "-C", str(unpacked)], input=archive.stdout, check=True)  # noqa: S603
    shutil.copytree(unpacked / "sidecar" / "vllm", payload / "vllm")
    shutil.rmtree(unpacked)
    jobs = directory / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    job: dict[str, Any] = {
        "name": JOB,
        "model": served.model,
        "revision": served.revision,
        "max_model_len": MAX_MODEL_LEN,
        "args": server_args(served),
    }
    if is_qwen4(served.model):
        job["vllm_nightly"] = True
    (jobs / f"{JOB}.json").write_text(json.dumps(job) + "\n", encoding="utf-8")
    return payload, jobs


def ready_at(launch_dir: Path) -> tuple[str, int] | None:
    for found in sorted(launch_dir.glob("pods/*/READY")):
        parts = found.read_text(encoding="utf-8").split()
        if len(parts) == 2 and parts[1].isdigit():  # noqa: PLR2004
            return parts[0], int(parts[1])
    return None


def tunnel_command(host: str, port: int, local: int, known_hosts: Path) -> list[str]:
    return [
        "ssh", "-N", "-i", str(launcher.SSH_KEY), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={known_hosts}",
        "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
        "-L", f"127.0.0.1:{local}:127.0.0.1:{REMOTE_PORT}", "-p", str(port), f"root@{host}",
    ]  # fmt: skip


def run_commands(
    commands: Sequence[str], *, cwd: Path, until: float, clock: Callable[[], float] = time.time
) -> list[tuple[str, int | None]]:
    ran: list[tuple[str, int | None]] = []
    for command in commands:
        budget = until - clock()
        if budget <= 0:
            break
        try:
            done = subprocess.run(shlex.split(command), cwd=cwd, timeout=budget, check=False)  # noqa: S603
        except subprocess.TimeoutExpired:
            ran.append((command, None))
            break
        ran.append((command, done.returncode))
        if done.returncode != 0:
            break
    return ran


def main(argv: Sequence[str] | None = None) -> int:  # noqa: C901, PLR0915
    parser = argparse.ArgumentParser(description="Serve a workspace model on a Runpod pod for c2m commands.")
    parser.add_argument("command", choices=("plan", "run"))
    parser.add_argument(
        "--role", choices=ROLES, required=True, help="the c2m.toml table whose model to serve"
    )
    parser.add_argument("--then", action="append", default=[], metavar="COMMAND", help="run here, in order")
    parser.add_argument(
        "--gpu", action="append", metavar="ID:CLOUD", help="a GPU to accept, in order (repeat)"
    )
    parser.add_argument("--cap", type=float, default=DEFAULT_CAP_USD, help="dollars, at most 50")
    parser.add_argument("--workspace", type=Path, default=ROOT, help="the workspace whose c2m.toml to read")
    parser.add_argument(
        "--text-only", action="store_true", help="disable vision encoder (--language-model-only)"
    )
    args = parser.parse_args(argv)

    try:
        served = served_for(args.workspace / "c2m.toml", args.role, text_only=args.text_only)
    except (ServeError, ConfigError) as error:
        sys.exit(str(error))
    runpod = launcher.RunpodCtl()
    wanted = launcher.wanted_gpus(args.gpu) if args.gpu else list(default_gpus_for(served))
    jobs = [launcher.window_job(JOB, SETUP_MINUTES)]
    print(f"serving [{served.role}] {served.model}@{served.revision} at 127.0.0.1:{served.port}", flush=True)
    if args.command == "plan":
        planned = launcher.plan_first(jobs, SETUP_MINUTES, wanted, runpod.gpus(), cap_usd=args.cap)
        print(launcher.describe(planned))
        return 0
    if not args.then:
        sys.exit("say what to run against the model: --then 'uv run c2m synthesize' (repeat for more)")
    if not port_free(served.port):
        sys.exit(
            f"127.0.0.1:{served.port} is already in use: stop what is listening on it so the tunnel can bind"
        )
    directory = OUT / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    payload, jobs_dir = stage(directory, served)
    started = time.time()
    until = started + (launcher.MAX_WINDOW_MINUTES - launcher.MARGIN_MINUTES - 1) * 60
    record: dict[str, Any] = {"role": served.role, "model": served.model, "revision": served.revision}

    def go(planned: launcher.Plan) -> launcher.Launched:
        slug = f"{planned.gpu.gpu_id.split()[-1].lower()}-{planned.gpu.cloud.lower()}"
        launch_dir = directory / "launch" / slug
        remote = launcher.SshRemote(directory / "known_hosts")
        prefix = f"{launcher.PROJECT_PREFIX}sv-{time.strftime('%m%d%H%M', time.gmtime())}-{slug}"
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                launcher.launch,
                planned,
                jobs_dir=jobs_dir,
                payload=payload,
                out=launch_dir,
                image=launcher.DEFAULT_IMAGE,
                prefix=prefix,
                runpod=runpod,
                remote=remote,
                disk_gb=DISK_GB,
            )
            endpoint = None
            while not future.done() and time.time() < until and (endpoint := ready_at(launch_dir)) is None:
                time.sleep(10)
            if endpoint is not None:
                print(
                    f"the model is listed; tunnelling 127.0.0.1:{served.port} to {endpoint[0]}:{endpoint[1]}",
                    flush=True,
                )
                tunnel = subprocess.Popen(  # noqa: S603
                    tunnel_command(*endpoint, served.port, directory / "known_hosts"),
                    stdin=subprocess.DEVNULL,
                )
                try:
                    time.sleep(3)
                    record["commands"] = run_commands(args.then, cwd=args.workspace, until=until)
                finally:
                    tunnel.terminate()
                    try:
                        tunnel.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        tunnel.kill()
                        tunnel.wait()
                    remote.run(*endpoint, f"touch {launcher.REMOTE_DIR}/out/FINISHED")
        return future.result()

    planned, launched = launcher.run_batch(
        jobs, SETUP_MINUTES, wanted, gpus=runpod.gpus, go=go, cap_usd=args.cap
    )
    record |= {"gpu": planned.gpu.gpu_id, "cloud": planned.gpu.cloud, "cost_usd": round(launched.cost_usd, 2)}
    for pod in sorted(directory.glob("launch/*/pods/*/results/serve.json")):
        record["pod"] = json.loads(pod.read_text(encoding="utf-8"))
    (directory / "run.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    for command, status in record.get("commands", []):
        print(f"{'stopped at the deadline' if status is None else f'exit {status}'}: {command}", flush=True)
    print(f"about ${launched.cost_usd:.2f}; the run's record is {directory / 'run.json'}", flush=True)
    return 0 if record.get("commands") and all(status == 0 for _, status in record["commands"]) else 1


if __name__ == "__main__":
    sys.exit(main())
