import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from scripts import pod_launch, serve_model
from scripts.pod_launch import (
    MAX_WINDOW_MINUTES,
    Launched,
    LaunchError,
    Plan,
    PlanError,
    PodRun,
    plan_first,
    window_job,
)

from chaos_to_model.config import default_config_toml, load_config, platform_config_toml

ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP = ROOT / "scripts" / "serve_pod" / "bootstrap.sh"
SIDECAR_SERVE = ROOT / "sidecar" / "serve.sh"
GEMMA = "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized"
SERVED = serve_model.Served(role="generator", model=GEMMA, revision="f1e06dc5", port=8080, concurrency=4)
LISTED = [
    {
        "gpuId": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "communityPricePerHr": 1.69,
        "securePricePerHr": 2.49,
    },
]


def workspace(tmp_path: Path, generator: str) -> Path:
    text = default_config_toml()
    start = text.index("[generator]")
    end = text.index("\n[", start)
    header, *rest = text[start:end].splitlines()
    kept = [line for line in rest if not line.startswith(("model =", "base_url ="))]
    (tmp_path / "c2m.toml").write_text(text[:start] + "\n".join([header, generator, *kept]) + text[end:])
    return tmp_path / "c2m.toml"


def test_the_bootstrap_parses() -> None:
    assert subprocess.run(["bash", "-n", str(BOOTSTRAP)], check=False).returncode == 0
    assert subprocess.run(["bash", "-n", str(SIDECAR_SERVE)], check=False).returncode == 0


def test_a_role_is_served_as_the_workspace_names_it_at_its_pinned_revision(tmp_path: Path) -> None:
    pinned = f'model = "{GEMMA}"\nrevision = "f1e06dc5"\nbase_url = "http://127.0.0.1:8080/v1"'
    assert serve_model.served_for(workspace(tmp_path, pinned), "generator") == SERVED


@pytest.mark.parametrize(
    ("table", "said"),
    [
        (f'model = "{GEMMA}"\nbase_url = "http://127.0.0.1:8080/v1"', "revision is not set"),
        (f'model = "{GEMMA}"\nrevision = "f1"\nbase_url = "http://10.0.0.5:8080/v1"', "not a local port"),
    ],
    ids=["unpinned", "remote"],
)
def test_a_role_that_cannot_be_served_faithfully_is_refused_before_any_pod(
    tmp_path: Path, table: str, said: str
) -> None:
    with pytest.raises(serve_model.ServeError, match=said):
        serve_model.served_for(workspace(tmp_path, table), "generator")
    with pytest.raises(serve_model.ServeError, match="not 'describe'"):
        serve_model.served_for(workspace(tmp_path, table), "describe")


def test_the_payload_is_the_bootstrap_the_locked_vllm_project_and_the_job(tmp_path: Path) -> None:
    served = serve_model.Served(
        role="judge", model="Qwen/Qwen3.8-27B-FP8", revision="017b9c7a", port=8080, concurrency=4
    )
    payload, jobs = serve_model.stage(tmp_path, served)
    assert sorted(path.name for path in payload.iterdir()) == ["bootstrap.sh", "vllm"]
    assert sorted(path.name for path in (payload / "vllm").iterdir()) == ["pyproject.toml", "uv.lock"]
    assert (payload / "vllm" / "uv.lock").read_bytes() == (ROOT / "sidecar" / "vllm" / "uv.lock").read_bytes()
    job = json.loads((jobs / "serve.json").read_text(encoding="utf-8"))
    assert job == {
        "name": "serve",
        "model": "Qwen/Qwen3.8-27B-FP8",
        "revision": "017b9c7a",
        "max_model_len": serve_model.MAX_MODEL_LEN,
        "args": ["--max-num-seqs", "16", *serve_model.SERVER_ARGS, *serve_model.MULTIMODAL_LIMIT],
    }


def test_the_server_takes_as_many_requests_at_once_as_c2m_sends_and_never_fewer_than_16() -> None:
    assert serve_model.server_args(SERVED)[:2] == ["--max-num-seqs", "16"]
    many = serve_model.Served(role="generator", model=GEMMA, revision="f1e06dc5", port=8080, concurrency=64)
    assert serve_model.server_args(many)[:2] == ["--max-num-seqs", "64"]
    assert serve_model.server_args(many)[2:] == [*serve_model.SERVER_ARGS, *serve_model.MULTIMODAL_LIMIT]


def test_the_judge_may_take_a_48_gb_card_and_the_generator_only_80_gb_ones() -> None:
    judge_only = serve_model.JUDGE_GPUS[: -len(serve_model.GPUS)]
    assert judge_only == (("NVIDIA A40", "SECURE"), ("NVIDIA L40S", "COMMUNITY"), ("NVIDIA L40S", "SECURE"))
    assert serve_model.JUDGE_GPUS[-len(serve_model.GPUS) :] == serve_model.GPUS
    assert not {gpu for gpu, _ in serve_model.GPUS} & {"NVIDIA A40", "NVIDIA L40S"}, "Gemma needs 80 GB"


def test_a_mixture_of_experts_is_served_on_triton_kernels_and_multimodal_by_default() -> None:
    args = serve_model.server_args(SERVED)
    assert args[args.index("--moe-backend") + 1] == "triton", (
        "FlashInfer's CUTLASS MoE cannot build for SM 12.0"
    )
    assert "--language-model-only" not in args
    assert "--limit-mm-per-prompt" in args
    text_only = serve_model.Served(
        role="generator", model=GEMMA, revision="f1e06dc5", port=8080, concurrency=4, text_only=True
    )
    assert "--language-model-only" in serve_model.server_args(text_only)
    assert "--limit-mm-per-prompt" not in serve_model.server_args(text_only)


def test_the_plan_is_one_pod_for_one_window_on_the_first_gpu_listed() -> None:
    jobs, setup = [window_job(serve_model.JOB, serve_model.SETUP_MINUTES)], serve_model.SETUP_MINUTES
    planned = plan_first(jobs, setup, serve_model.GPUS, LISTED, cap_usd=5.0)
    assert (planned.gpu.gpu_id, planned.gpu.cloud) == (LISTED[0]["gpuId"], "COMMUNITY")
    assert [[job.name for job in pod] for pod in planned.pods] == [["serve"]]
    assert not planned.too_long
    assert planned.window_minutes == MAX_WINDOW_MINUTES
    with pytest.raises(PlanError):
        plan_first(jobs, setup, serve_model.GPUS, [], cap_usd=5.0)


def test_the_pod_is_ready_once_its_ready_file_names_an_address(tmp_path: Path) -> None:
    assert serve_model.ready_at(tmp_path) is None
    ready = tmp_path / "pods" / "c2m-sv-0" / "READY"
    ready.parent.mkdir(parents=True)
    ready.write_text(" \n", encoding="utf-8")
    assert serve_model.ready_at(tmp_path) is None
    ready.write_text("203.0.113.7 22011\n", encoding="utf-8")
    assert serve_model.ready_at(tmp_path) == ("203.0.113.7", 22011)


def test_the_tunnel_holds_the_local_port_open_to_the_pods_own_localhost(tmp_path: Path) -> None:
    command = serve_model.tunnel_command("203.0.113.7", 22011, 8080, tmp_path / "known_hosts")
    assert command[:2] == ["ssh", "-N"]
    assert "127.0.0.1:8080:127.0.0.1:8000" in command
    assert "ExitOnForwardFailure=yes" in command
    assert command[-3:] == ["-p", "22011", "root@203.0.113.7"]


def test_commands_run_in_order_and_the_first_failure_or_the_deadline_ends_them(tmp_path: Path) -> None:
    python = sys.executable
    ok, fail = f"{python} -c 'pass'", f"{python} -c 'raise SystemExit(3)'"
    far = 10**12
    assert serve_model.run_commands([ok, fail, ok], cwd=tmp_path, until=far) == [(ok, 0), (fail, 3)]
    slow = f"{python} -c 'import time; time.sleep(5)'"
    clock = iter([0.0, 0.0])
    ran = serve_model.run_commands([slow, ok], cwd=tmp_path, until=0.5, clock=lambda: next(clock))
    assert ran == [(slow, None)], "stopped at the deadline, and nothing after it"
    assert serve_model.run_commands([ok], cwd=tmp_path, until=0.0, clock=lambda: 1.0) == []


def test_a_port_something_listens_on_is_taken() -> None:
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        assert not serve_model.port_free(taken.getsockname()[1])
    with socket.socket() as spare:
        spare.bind(("127.0.0.1", 0))
        port = spare.getsockname()[1]
    assert serve_model.port_free(port)


def test_the_pod_records_its_facts_names_its_address_and_says_done(tmp_path: Path) -> None:
    pod = tmp_path / "pod"
    (pod / "out" / "facts").mkdir(parents=True)
    env = {**os.environ, "C2M_POD_DIR": str(pod), "C2M_ENDPOINT": "203.0.113.7 22011"}
    script = (
        f'source "{BOOTSTRAP}"; record model m; record ready_seconds 412; endpoint > "$OUT/READY"; finish'
    )
    done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    out = pod / "out"
    assert (out / "READY").read_text() == "203.0.113.7 22011\n"
    assert json.loads((out / "results" / "serve.json").read_text()) == {
        "name": "serve",
        "model": "m",
        "ready_seconds": "412",
    }
    assert (out / "DONE").is_file()


def test_qwen4_uses_nightly_vllm_flags_and_fp8_capable_gpus(tmp_path: Path) -> None:
    qwen4 = serve_model.Served(
        role="generator",
        model="Qwen/Qwen4-35B-A3B-FP8",
        revision="96ea0a8503cae69ab63ba4710bce595e50d2998e",
        port=8080,
        concurrency=16,
    )
    assert serve_model.is_qwen4(qwen4.model)
    assert not serve_model.is_qwen4(GEMMA)
    assert serve_model.default_gpus_for(qwen4) == serve_model.QWEN4_GPUS
    gemma_judge = serve_model.Served(
        role="judge", model="google/gemma-4-26B-A4B-it", revision="4d7ae498", port=8080, concurrency=16
    )
    assert serve_model.default_gpus_for(gemma_judge) == serve_model.GPUS
    args = serve_model.server_args(qwen4)
    assert "--moe-backend" not in args
    assert "--trust-remote-code" in args
    assert "--reasoning-parser" in args
    assert "--limit-mm-per-prompt" in args
    _, jobs = serve_model.stage(tmp_path, qwen4)
    job = json.loads((jobs / "serve.json").read_text(encoding="utf-8"))
    assert job["vllm_nightly"] is True
    assert job["model"] == "Qwen/Qwen4-35B-A3B-FP8"


def test_bootstrap_job_reads_required_list_and_optional_boolean_keys(tmp_path: Path) -> None:
    pod = tmp_path / "pod"
    (pod / "jobs").mkdir(parents=True)
    (pod / "jobs" / "serve.json").write_text(
        json.dumps({"model": "m", "args": ["--a", "1"], "vllm_nightly": True}),
        encoding="utf-8",
    )
    env = {**os.environ, "C2M_POD_DIR": str(pod)}
    script = (
        f'source "{BOOTSTRAP}"; '
        'printf "%s|%s|%s|%s\\n" "$(job model)" "$(job vllm_nightly false)" '
        '"$(job missing fallback)" "$(job args | tr "\\n" ",")"'
    )
    done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "m|true|fallback|--a,1,"


def test_sidecar_serve_conditions_qwen4_flags_on_model_name(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv_stub = bin_dir / "uv"
    uv_stub.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$*"\n', encoding="utf-8")
    uv_stub.chmod(0o755)

    def run_serve(role: str, model_env: str, model: str) -> str:
        env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "C2M_SIDECAR_BACKEND": "vllm",
            model_env: model,
        }
        done = subprocess.run(
            ["bash", str(SIDECAR_SERVE), role], env=env, capture_output=True, text=True, check=False
        )
        assert done.returncode == 0, done.stderr
        return done.stdout

    gemma_teacher = run_serve("teacher", "C2M_TEACHER_MODEL", GEMMA)
    assert "--tool-call-parser" not in gemma_teacher
    assert "--reasoning-parser" not in gemma_teacher
    assert "--kv-cache-dtype" not in gemma_teacher

    qwen_teacher = run_serve("teacher", "C2M_TEACHER_MODEL", "Qwen/Qwen4-35B-A3B-FP8")
    assert "--tool-call-parser qwen4" in qwen_teacher
    assert "--reasoning-parser qwen4" in qwen_teacher
    assert "--kv-cache-dtype fp8" in qwen_teacher
    assert "--attention-config.indexer_kv_dtype fp8" in qwen_teacher

    gemma_describer = run_serve("describer", "C2M_DESCRIBER_MODEL", GEMMA)
    assert "--tool-call-parser" not in gemma_describer
    assert "--kv-cache-dtype" not in gemma_describer

    qwen_describer = run_serve("describer", "C2M_DESCRIBER_MODEL", "org/qWeN4-custom")
    assert "--tool-call-parser qwen4" in qwen_describer
    assert "--reasoning-parser qwen4" in qwen_describer
    assert "--kv-cache-dtype fp8" in qwen_describer
    assert "--attention-config.indexer_kv_dtype fp8" in qwen_describer


def test_sidecar_serve_defaults_match_macos_and_linux_configs(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv_stub = bin_dir / "uv"
    uv_stub.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$*"\n', encoding="utf-8")
    uv_stub.chmod(0o755)

    clean_env = {key: value for key, value in os.environ.items() if not key.startswith("C2M_")}
    clean_env["PATH"] = f"{bin_dir}:{os.environ['PATH']}"

    def run_serve(backend: str, target: str, extra_env: dict[str, str] | None = None) -> str:
        env = {**clean_env, "C2M_SIDECAR_BACKEND": backend, **(extra_env or {})}
        done = subprocess.run(
            ["bash", str(SIDECAR_SERVE), target], env=env, capture_output=True, text=True, check=False
        )
        assert done.returncode == 0, done.stderr
        return done.stdout

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "c2m.toml").write_text(default_config_toml(), encoding="utf-8")
    (ws / "c2m.linux.toml").write_text(
        (ROOT / "sidecar" / "c2m.linux.toml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    mac = load_config(ws / "c2m.toml", platform="darwin")
    linux = load_config(ws / "c2m.toml", platform="linux")

    mlx_teacher = run_serve("mlx", "teacher")
    assert f"--port 8080 --model {mac.generator.model}" in mlx_teacher
    mlx_judge = run_serve("mlx", "judge")
    assert f"--port 8080 --model {mac.judge.model}" in mlx_judge
    mlx_judge_text = run_serve("mlx", "judge", {"C2M_JUDGE_TEXT_ONLY": "1"})
    assert f"mlx_lm.server --host 127.0.0.1 --port 8080 --model {mac.judge.model}" in mlx_judge_text
    assert "python -m mlx_lm.server" not in mlx_judge_text
    mlx_describer = run_serve("mlx", "describer")
    assert f"--port 8003 --model {mac.figures.describer.model}" in mlx_describer
    mlx_glm = run_serve("mlx", "glm-ocr")
    assert f"--port 8001 --model {mac.readers['glm-ocr'].model}" in mlx_glm

    vllm_teacher = run_serve("vllm", "teacher")
    assert f"vllm serve {linux.generator.model} --host 127.0.0.1 --port 8080" in vllm_teacher
    assert "--tool-call-parser qwen4" in vllm_teacher
    vllm_judge = run_serve("vllm", "judge")
    assert f"vllm serve {linux.judge.model} --host 127.0.0.1 --port 8080" in vllm_judge
    assert "--tool-call-parser" not in vllm_judge
    vllm_judge_qwen = run_serve("vllm", "judge", {"C2M_JUDGE_MODEL": linux.generator.model})
    assert "--tool-call-parser qwen4" in vllm_judge_qwen
    vllm_describer = run_serve("vllm", "describer")
    assert f"vllm serve {linux.figures.describer.model} --host 127.0.0.1 --port 8003" in vllm_describer
    vllm_glm = run_serve("vllm", "glm-ocr")
    assert f"vllm serve {linux.readers['glm-ocr'].model} --host 127.0.0.1 --port 8001" in vllm_glm

    bad = subprocess.run(
        ["bash", str(SIDECAR_SERVE), "bogus"],
        env={**clean_env, "C2M_SIDECAR_BACKEND": "mlx"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 2
    assert "judge" in bad.stderr


def test_linux_platform_config_matches_sidecar_overlay_models(tmp_path: Path) -> None:
    overlay_ws = tmp_path / "overlay"
    overlay_ws.mkdir()
    (overlay_ws / "c2m.toml").write_text(default_config_toml("darwin"), encoding="utf-8")
    (overlay_ws / "c2m.linux.toml").write_text(
        (ROOT / "sidecar" / "c2m.linux.toml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    overlay = load_config(overlay_ws / "c2m.toml", platform="linux")

    fresh_ws = tmp_path / "fresh"
    fresh_ws.mkdir()
    (fresh_ws / "c2m.toml").write_text(
        platform_config_toml(default_config_toml("darwin"), platform="linux"), encoding="utf-8"
    )
    fresh = load_config(fresh_ws / "c2m.toml", platform="linux")
    assert fresh.generator.model == overlay.generator.model
    assert fresh.judge.model == overlay.judge.model
    assert fresh.figures.describer.model == overlay.figures.describer.model
    assert fresh.readers["glm-ocr"].model == overlay.readers["glm-ocr"].model
    assert fresh.proxy.model == overlay.proxy.model


def test_sidecar_serve_validates_role_before_uv_sync(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    invocations = tmp_path / "uv.log"
    uv_stub = bin_dir / "uv"
    uv_stub.write_text(
        f'#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "{invocations}"\n',
        encoding="utf-8",
    )
    uv_stub.chmod(0o755)
    clean_env = {key: value for key, value in os.environ.items() if not key.startswith("C2M_")}
    clean_env["PATH"] = f"{bin_dir}:{os.environ['PATH']}"
    clean_env["C2M_SIDECAR_BACKEND"] = "mlx"

    bad = subprocess.run(
        ["bash", str(SIDECAR_SERVE), "bogus"],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 2
    assert not invocations.exists(), "uv sync must not run when the role argument is invalid"


def test_sidecar_serve_no_arg_syncs_once_skips_describer_and_preserves_caller_shell(
    tmp_path: Path,
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    invocations = tmp_path / "uv.log"
    uv_stub = bin_dir / "uv"
    uv_stub.write_text(
        f'#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "{invocations}"\n',
        encoding="utf-8",
    )
    uv_stub.chmod(0o755)
    clean_env = {key: value for key, value in os.environ.items() if not key.startswith("C2M_")}
    clean_env["PATH"] = f"{bin_dir}:{os.environ['PATH']}"
    clean_env["C2M_SIDECAR_BACKEND"] = "mlx"

    done = subprocess.run(
        ["bash", "-c", f'"{SIDECAR_SERVE}" && echo CALLER_SURVIVED'],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "CALLER_SURVIVED" in done.stdout
    lines = invocations.read_text(encoding="utf-8").splitlines()
    assert lines.count("sync --frozen --quiet") == 1, f"expected 1 root uv sync, saw: {lines}"
    assert any("--vlm-pid" in line and "paddle/page_reader.py" in line for line in lines)
    assert not any("--port 8003" in line for line in lines), "describer must be opt-in by default"

    invocations.unlink()
    with_describer = subprocess.run(
        ["bash", "-c", f'"{SIDECAR_SERVE}" && echo CALLER_SURVIVED'],
        env={**clean_env, "C2M_SERVE_DESCRIBER": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert with_describer.returncode == 0, with_describer.stderr
    assert "CALLER_SURVIVED" in with_describer.stdout
    lines_with_desc = invocations.read_text(encoding="utf-8").splitlines()
    assert lines_with_desc.count("sync --frozen --quiet") == 1
    assert any("--port 8003" in line for line in lines_with_desc)


def test_sidecar_serve_paddle_pair_supervises_both_processes(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    vlm_pid_file = tmp_path / "vlm.pid"
    reader_pid_file = tmp_path / "reader.pid"
    uv_stub = bin_dir / "uv"
    uv_stub.write_text(
        f"""#!/usr/bin/env bash
case "$*" in
  sync*) exit 0 ;;
  *mlx_vlm.server*)
    echo $$ > "{vlm_pid_file}"
    if [[ "${{FAKE_VLM_FAIL:-0}}" == "1" ]]; then
      echo "vlm boom" >&2
      exit 7
    fi
    exec sleep 60 ;;
  *paddle/page_reader.py*)
    echo $$ > "{reader_pid_file}"
    if [[ "${{FAKE_READER_FAIL:-0}}" == "1" ]]; then
      sleep 0.2
      echo "reader boom" >&2
      exit 9
    fi
    exec sleep 60 ;;
esac
""",
        encoding="utf-8",
    )
    uv_stub.chmod(0o755)
    clean_env = {key: value for key, value in os.environ.items() if not key.startswith("C2M_")}
    clean_env["PATH"] = f"{bin_dir}:{os.environ['PATH']}"
    clean_env["C2M_SIDECAR_BACKEND"] = "mlx"

    # Case 1: page_reader crashes -> serve_paddle must be terminated, not orphaned
    began = time.monotonic()
    res1 = subprocess.run(
        ["bash", str(SIDECAR_SERVE), "paddleocr-vl"],
        env={**clean_env, "FAKE_READER_FAIL": "1"},
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert res1.returncode == 9
    assert time.monotonic() - began < 5.0
    vlm_pid = int(vlm_pid_file.read_text(encoding="utf-8").strip())
    with pytest.raises(ProcessLookupError):
        os.kill(vlm_pid, 0)

    # Case 2: serve_paddle crashes -> page_reader must be terminated, not hang 900s
    vlm_pid_file.unlink()
    reader_pid_file.unlink(missing_ok=True)
    began = time.monotonic()
    res2 = subprocess.run(
        ["bash", str(SIDECAR_SERVE), "paddleocr-vl"],
        env={**clean_env, "FAKE_VLM_FAIL": "1"},
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert res2.returncode == 7
    assert time.monotonic() - began < 5.0
    if reader_pid_file.exists():
        reader_pid = int(reader_pid_file.read_text(encoding="utf-8").strip())
        with pytest.raises(ProcessLookupError):
            os.kill(reader_pid, 0)


def _patch_serve_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    launch_fn: Any,
    remote_cls: Any,
) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    workspace(ws, f'model = "{GEMMA}"\nrevision = "f1e06dc5"\nbase_url = "http://127.0.0.1:8080/v1"')

    class _FakeRunpodCtl:
        def gpus(self) -> list[dict[str, Any]]:
            return LISTED

    def _port_free(_port: int) -> bool:
        return True

    def _stage(directory: Path, _served: serve_model.Served, **_kw: Any) -> tuple[Path, Path]:
        directory.mkdir(parents=True, exist_ok=True)
        return directory / "payload", directory / "jobs"

    def _noop_sleep(_secs: float) -> None:
        pass

    monkeypatch.setattr(serve_model, "OUT", tmp_path / "out")
    monkeypatch.setattr(serve_model, "port_free", _port_free)
    monkeypatch.setattr(serve_model, "stage", _stage)
    monkeypatch.setattr(pod_launch, "RunpodCtl", _FakeRunpodCtl)
    monkeypatch.setattr(pod_launch, "SshRemote", remote_cls)
    monkeypatch.setattr(pod_launch, "launch", launch_fn)
    monkeypatch.setattr(time, "sleep", _noop_sleep)
    return ws


def test_serve_model_aborts_immediately_on_launch_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[tuple[str, str]] = []

    def failing_launch(planned: Plan, **_kw: Any) -> Launched:
        calls.append((planned.gpu.gpu_id, planned.gpu.cloud))
        raise LaunchError("insufficient balance")

    class _NoopRemote:
        def __init__(self, _known_hosts: Path) -> None:
            pass

        def run(self, _host: str, _port: int, _command: str) -> None:
            pass

    ws = _patch_serve_env(monkeypatch, tmp_path, failing_launch, _NoopRemote)
    with pytest.raises(LaunchError, match="insufficient balance"):
        serve_model.main(["run", "--role", "generator", "--workspace", str(ws), "--then", "true"])
    assert len(calls) == 1


def test_serve_model_uses_distinct_cloud_slugs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen_outs: list[Path] = []

    def two_cloud_launch(planned: Plan, **kw: Any) -> Launched:
        seen_outs.append(kw["out"])
        if planned.gpu.cloud == "COMMUNITY":
            return Launched()
        return Launched(
            pods=[PodRun(pod_id="p1", name="c2m-sv", jobs=planned.pods[0], created_at=0.0)],
            cost_usd=0.25,
        )

    class _NoopRemote:
        def __init__(self, _known_hosts: Path) -> None:
            pass

        def run(self, _host: str, _port: int, _command: str) -> None:
            pass

    ws = _patch_serve_env(monkeypatch, tmp_path, two_cloud_launch, _NoopRemote)
    serve_model.main(["run", "--role", "generator", "--workspace", str(ws), "--then", "true"])
    assert len(seen_outs) == 2
    assert seen_outs[0].name.endswith("-community")
    assert seen_outs[1].name.endswith("-secure")
    assert seen_outs[0] != seen_outs[1]


def test_serve_model_joins_cleanup_on_ssh_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cleanup_done = threading.Event()
    remote_called = threading.Event()
    tunnel_events: list[str] = []
    real_sleep = time.sleep

    def slow_cleanup_launch(planned: Plan, **kw: Any) -> Launched:
        ready = kw["out"] / "pods" / "c2m-sv-0" / "READY"
        ready.parent.mkdir(parents=True, exist_ok=True)
        ready.write_text("203.0.113.7 22011\n", encoding="utf-8")
        assert remote_called.wait(timeout=2.0)
        real_sleep(0.05)
        cleanup_done.set()
        return Launched(
            pods=[PodRun(pod_id="p1", name="c2m-sv-0", jobs=planned.pods[0], created_at=0.0)],
        )

    class _FailingRemote:
        def __init__(self, _known_hosts: Path) -> None:
            pass

        def run(self, _host: str, _port: int, _command: str) -> None:
            remote_called.set()
            raise LaunchError("ssh connection lost")

    class _FakeTunnel:
        def terminate(self) -> None:
            tunnel_events.append("terminate")

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            tunnel_events.append("wait")
            return 0

    def _open_tunnel(*_a: Any, **_kw: Any) -> _FakeTunnel:
        return _FakeTunnel()

    def _run_ok(*_a: Any, **_kw: Any) -> list[tuple[str, int | None]]:
        return [("true", 0)]

    def _short_sleep(secs: float) -> None:
        real_sleep(min(secs, 0.01))

    ws = _patch_serve_env(monkeypatch, tmp_path, slow_cleanup_launch, _FailingRemote)
    monkeypatch.setattr(subprocess, "Popen", _open_tunnel)
    monkeypatch.setattr(serve_model, "run_commands", _run_ok)
    monkeypatch.setattr(time, "sleep", _short_sleep)

    with pytest.raises(LaunchError, match="ssh connection lost"):
        serve_model.main(["run", "--role", "generator", "--workspace", str(ws), "--then", "true"])
    assert tunnel_events == ["terminate", "wait"]
    assert cleanup_done.is_set()
