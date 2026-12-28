import shlex
import sys
from pathlib import Path

import pytest

from chaos_to_model.adapters.generator import probe_model
from chaos_to_model.adapters.serving import resolve_serve, served
from chaos_to_model.config import ReaderConfig
from tests.served import free_port, gone

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKOUT_SERVE = str(REPO_ROOT / "sidecar" / "serve.sh")
FAKE = str(REPO_ROOT / "tests" / "fake_reader.py")


def test_resolve_serve_finds_checkout_sidecar_and_legacy_placeholder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("C2M_SIDECAR_DIR", raising=False)
    assert resolve_serve(("sidecar/serve.sh", "teacher"), tmp_path) == (CHECKOUT_SERVE, "teacher")
    assert resolve_serve(("./sidecar/serve.sh", "judge"), tmp_path) == (CHECKOUT_SERVE, "judge")
    assert resolve_serve(("<checkout>/sidecar/serve.sh", "describer"), tmp_path) == (
        CHECKOUT_SERVE,
        "describer",
    )
    assert resolve_serve(("sidecar/no-such-script.sh",), tmp_path) is None
    assert resolve_serve(("sidecar/../pyproject.toml",), tmp_path) is None
    assert resolve_serve((), tmp_path) is None
    assert resolve_serve(("no-such-command-c2m",), tmp_path) is None
    resolved_sh = resolve_serve(("sh", "-c", "true"), tmp_path)
    assert resolved_sh is not None
    assert resolved_sh[1:] == ("-c", "true")


def test_resolve_serve_prefers_workspace_file_and_respects_sidecar_dir_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    custom_sidecar = tmp_path / "custom-sidecar"
    custom_sidecar.mkdir()
    custom_serve = custom_sidecar / "serve.sh"
    custom_serve.write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setenv("C2M_SIDECAR_DIR", str(custom_sidecar))
    assert resolve_serve(("sidecar/serve.sh", "teacher"), workspace) == (str(custom_serve), "teacher")
    assert resolve_serve(("<checkout>/sidecar/serve.sh", "judge"), workspace) == (str(custom_serve), "judge")

    empty_sidecar = tmp_path / "empty-sidecar"
    empty_sidecar.mkdir()
    monkeypatch.setenv("C2M_SIDECAR_DIR", str(empty_sidecar))
    assert resolve_serve(("sidecar/serve.sh", "teacher"), workspace) is None

    local_serve = workspace / "sidecar" / "serve.sh"
    local_serve.parent.mkdir()
    local_serve.write_text("#!/bin/sh\n", encoding="utf-8")
    assert resolve_serve(("sidecar/serve.sh", "teacher"), workspace) == (
        str(local_serve.resolve()),
        "teacher",
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("C2M_SIDECAR_DIR", "custom-sidecar")
    other_ws = tmp_path / "other"
    other_ws.mkdir()
    resolved_rel = resolve_serve(("sidecar/serve.sh", "teacher"), other_ws)
    assert resolved_rel is not None
    assert resolved_rel == (str(custom_serve.resolve()), "teacher")
    assert Path(resolved_rel[0]).is_absolute()
    resolved_rel_root = resolve_serve(("sidecar/serve.sh", "teacher"), Path("workspace"))
    assert resolved_rel_root is not None
    assert resolved_rel_root == (str(local_serve.resolve()), "teacher")
    assert Path(resolved_rel_root[0]).is_absolute()


@pytest.mark.parametrize(
    "command",
    [("sidecar/serve.sh", "teacher"), ("<checkout>/sidecar/serve.sh", "judge")],
    ids=["relative-sidecar", "legacy-checkout-placeholder"],
)
def test_served_launches_sidecar_command_from_separate_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: tuple[str, ...]
) -> None:
    port = free_port()
    model = "stub/sidecar-model"
    sidecar_dir = tmp_path / "external-sidecar"
    sidecar_dir.mkdir()
    serve_script = sidecar_dir / "serve.sh"
    serve_script.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(FAKE)} {port} {shlex.quote(model)}\n",
        encoding="utf-8",
    )
    serve_script.chmod(0o755)

    workspace = tmp_path / "separate-workspace"
    workspace.mkdir()
    monkeypatch.setenv("C2M_SIDECAR_DIR", str(sidecar_dir))

    config = ReaderConfig(
        base_url=f"http://127.0.0.1:{port}/v1",
        model=model,
        prompt="OCR:",
        license="MIT",
        serve=command,
        serve_timeout_s=30.0,
    )
    with served({"model": config}, workspace):
        ok, detail = probe_model(config.base_url, model)
        assert ok, detail
    assert gone(port)


@pytest.mark.parametrize(
    ("role", "env_var"),
    [
        ("teacher", "C2M_TEACHER_MODEL"),
        ("judge", "C2M_JUDGE_MODEL"),
        ("describer", "C2M_DESCRIBER_MODEL"),
        ("glm-ocr", "C2M_GLM_MODEL"),
        ("paddleocr-vl", "C2M_PADDLE_MODEL"),
        ("paddleocr-vl-page", "C2M_PADDLE_MODEL"),
    ],
)
def test_served_propagates_server_model_env_var_to_sidecar_serve_sh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str, env_var: str
) -> None:
    port = free_port()
    custom_model = f"custom/{role}-4b"
    sidecar_dir = tmp_path / "sidecar"
    sidecar_dir.mkdir()
    serve_script = sidecar_dir / "serve.sh"
    serve_script.write_text(
        f"#!/bin/sh\n"
        f'exec {shlex.quote(sys.executable)} {shlex.quote(FAKE)} {port} "${{{env_var}:-MISSING}}"\n',
        encoding="utf-8",
    )
    serve_script.chmod(0o755)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    monkeypatch.setenv("C2M_SIDECAR_DIR", str(sidecar_dir))
    monkeypatch.setenv(env_var, "stale/from-parent-env")

    config = ReaderConfig(
        base_url=f"http://127.0.0.1:{port}/v1",
        model=custom_model,
        prompt="OCR:",
        license="MIT",
        serve=("sidecar/serve.sh", role),
        serve_timeout_s=30.0,
    )
    with served({role: config}, workspace):
        ok, detail = probe_model(config.base_url, custom_model)
        assert ok, detail
    assert gone(port)


def test_probe_model_mismatch_lists_currently_served_models() -> None:
    from chaos_to_model.adapters import chat_http  # noqa: PLC0415
    from tests.stub_chat import stub_chat  # noqa: PLC0415

    with stub_chat(lambda _: {"content": ""}, models=["stub/model-a", "stub/model-b"]) as stub:
        ok, detail, _ = chat_http.probe_model(stub.base_url, "stub/missing")
        assert not ok
        assert f"{stub.base_url} does not list stub/missing" in detail
        assert "(currently serving: stub/model-a, stub/model-b)" in detail
    with stub_chat(lambda _: {"content": ""}, models=[]) as empty_stub:
        ok, detail, _ = chat_http.probe_model(empty_stub.base_url, "stub/missing")
        assert not ok
        assert detail == f"{empty_stub.base_url} does not list stub/missing"
