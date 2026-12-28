import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from chaos_to_model.core.errors import ConfigError
from chaos_to_model.pipeline import worker as worker_module
from chaos_to_model.pipeline.sandbox import worker_environment
from chaos_to_model.pipeline.seatbelt import (
    SYSTEM_READABLE,
    Confinement,
    Endpoint,
    endpoint_of,
    executables,
    interpreter_paths,
    profile,
)


def confinement(tmp_path: Path, **overrides: object) -> Confinement:
    default = Confinement(
        readable=(tmp_path / "objects", tmp_path / "tables"),
        scratch=tmp_path / "scratch",
        caches=(tmp_path / "cache", tmp_path / "temp" / "mpsgraph"),
        home=Path("/Users/someone"),
    )
    return replace(default, **overrides)


def rule(text: str, action: str) -> str:
    return next(line for line in text.splitlines() if line.startswith(f"(allow {action} "))


def test_the_profile_denies_by_default_and_opens_the_system_read_only(tmp_path: Path) -> None:
    text = profile(confinement(tmp_path))
    assert text.startswith("(version 1)\n(deny default)\n")
    reads = rule(text, "file-read*")
    assert '(literal "/")' in reads
    assert all(f'(subpath "{system}")' in reads for system in SYSTEM_READABLE)
    assert "(allow network" not in text
    assert "(allow file-write* " in text


def test_the_workspace_paths_are_readable_and_only_scratch_and_caches_writable(tmp_path: Path) -> None:
    text = profile(confinement(tmp_path))
    resolved = tmp_path.resolve()
    reads, writes = rule(text, "file-read*"), rule(text, "file-write*")
    assert f'(subpath "{resolved / "objects"}")' in reads
    assert f'(subpath "{resolved / "tables"}")' in reads
    assert f'(subpath "{resolved / "scratch"}")' in reads, "the worker reads what it wrote"
    assert writes == (
        f'(allow file-write* (subpath "{resolved / "scratch"}") (subpath "{resolved / "cache"}") '
        f'(subpath "{resolved / "temp" / "mpsgraph"}") (literal "/dev/null") '
        '(regex #"^/private/tmp/__KMP_REGISTERED_LIB_"))'
    )
    assert f'(subpath "{resolved / "cache"}")' in reads, "the caches are read back"
    assert f'(subpath "{resolved / "objects"}")' not in writes
    assert '(subpath "/private/var")' not in reads, "other users' and apps' temporary files stay private"


def test_the_interpreter_is_readable_and_the_only_executable(tmp_path: Path) -> None:
    text = profile(confinement(tmp_path))
    reads, execs = rule(text, "file-read*"), rule(text, "process-exec")
    assert f'(subpath "{Path(sys.prefix).resolve()}")' in reads
    assert f'(subpath "{Path(sys.base_prefix).resolve()}")' in reads
    assert f'(literal "{Path(sys.executable).resolve()}")' in execs
    base = getattr(sys, "_base_executable", None)
    if base and Path(base).is_file():
        assert f'(literal "{Path(base).resolve()}")' in execs
    assert '"/bin/sh"' not in execs
    assert '(literal "/Users/someone/.CFUserTextEncoding")' in reads


def test_a_framework_pythons_real_binary_may_be_executed_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    framework = tmp_path / "Python.framework" / "Versions" / "3.13"
    stub = framework / "bin" / "python3.13"
    real = framework / "Resources" / "Python.app" / "Contents" / "MacOS" / "Python"
    for binary in (stub, real):
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b"")
    monkeypatch.setattr(sys, "executable", str(stub))
    monkeypatch.setattr(sys, "_base_executable", str(stub), raising=False)
    monkeypatch.setattr(sys, "base_prefix", str(framework))
    assert executables() == (stub.resolve(), real.resolve())
    assert f'(literal "{real.resolve()}")' in rule(profile(confinement(tmp_path)), "process-exec")


def test_interpreter_paths_cover_the_import_path() -> None:
    paths = interpreter_paths()
    assert all(path.is_absolute() for path in paths)
    assert len(set(paths)) == len(paths)
    assert all(Path(entry).resolve() in paths for entry in sys.path if entry and Path(entry).is_dir())


def test_each_endpoint_becomes_one_outbound_rule(tmp_path: Path) -> None:
    endpoints = (Endpoint("localhost", 8000), Endpoint("10.0.0.5", 8001))
    text = profile(confinement(tmp_path, endpoints=endpoints))
    assert '(allow network-outbound (remote ip "localhost:8000"))' in text
    assert '(allow network-outbound (remote ip "10.0.0.5:8001"))' in text
    assert text.count("network-outbound") == 2


def test_quotes_in_paths_are_escaped(tmp_path: Path) -> None:
    odd = tmp_path / 'my "library"'
    text = profile(confinement(tmp_path, readable=(odd,)))
    assert f'(subpath "{odd.resolve().parent}/my \\"library\\"")' in text


@pytest.mark.parametrize(
    ("url", "endpoint"),
    [
        ("http://127.0.0.1:8000/v1", Endpoint("localhost", 8000)),
        ("http://localhost:8001/v1/", Endpoint("localhost", 8001)),
        ("http://[::1]:9000/v1", Endpoint("localhost", 9000)),
        ("http://192.168.1.20/v1", Endpoint("192.168.1.20", 80)),
        ("https://10.1.2.3/v1", Endpoint("10.1.2.3", 443)),
    ],
)
def test_endpoint_of_reader_urls(url: str, endpoint: Endpoint) -> None:
    assert endpoint_of(url) == endpoint


def test_a_host_name_cannot_be_allowed() -> None:
    with pytest.raises(ConfigError, match="host name"):
        endpoint_of("http://reader.local:8000/v1")
    with pytest.raises(ConfigError, match="no host"):
        endpoint_of("not a url")


def test_sandbox_environment_passes_xdg_cache_and_linux_gpu_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "xdg-cache"
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_dir))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/local/cuda/lib64:/opt/cudnn/lib")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "all")

    monkeypatch.setattr(sys, "platform", "darwin")
    confined_env = worker_environment(tmp_path / "scratch", confined=True)
    assert confined_env["XDG_CACHE_HOME"] == str(cache_dir)
    assert "LD_LIBRARY_PATH" not in confined_env
    assert "CUDA_VISIBLE_DEVICES" not in confined_env
    assert "NVIDIA_VISIBLE_DEVICES" not in confined_env

    unconfined_env = worker_environment(tmp_path / "scratch", confined=False)
    assert unconfined_env["XDG_CACHE_HOME"] == str(cache_dir)
    assert unconfined_env["LD_LIBRARY_PATH"] == "/usr/local/cuda/lib64:/opt/cudnn/lib"
    assert unconfined_env["CUDA_VISIBLE_DEVICES"] == "1"
    assert unconfined_env["NVIDIA_VISIBLE_DEVICES"] == "all"

    monkeypatch.setattr(sys, "platform", "linux")
    linux_env = worker_environment(tmp_path / "scratch")
    assert linux_env["XDG_CACHE_HOME"] == str(cache_dir)
    assert linux_env["LD_LIBRARY_PATH"] == "/usr/local/cuda/lib64:/opt/cudnn/lib"
    assert linux_env["CUDA_VISIBLE_DEVICES"] == "1"
    assert linux_env["NVIDIA_VISIBLE_DEVICES"] == "all"

    parent_hf = subprocess.run(
        [sys.executable, "-c", "import huggingface_hub.constants as c; print(c.HF_HOME)"],
        env={**os.environ, "XDG_CACHE_HOME": str(cache_dir)},
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    worker_hf = subprocess.run(
        [sys.executable, "-c", "import huggingface_hub.constants as c; print(c.HF_HOME)"],
        env=linux_env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert worker_hf == parent_hf == str(cache_dir / "huggingface")


def test_worker_exit_when_orphaned_polls_until_parent_changes() -> None:
    ppids = iter((100, 100, 1))
    sleeps: list[float] = []
    exits: list[int] = []
    worker_module.exit_when_orphaned(
        100,
        getppid=lambda: next(ppids),
        sleep=sleeps.append,
        exit_fn=exits.append,
    )
    assert sleeps == [1.0, 1.0]
    assert exits == [1]


def test_worker_main_wires_sys_path_and_pipe_connections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    req_r, req_w = os.pipe()
    rep_r, rep_w = os.pipe()
    dup2_calls: list[tuple[int, int]] = []
    served_flags: list[tuple[bool, bool]] = []
    extra_dir = str(tmp_path / "extra-site")
    monkeypatch.setattr(sys, "path", list(sys.path))

    def fake_dup(fd: int) -> int:
        return req_r if fd == 0 else rep_w

    def fake_dup2(src: int, dst: int) -> int:
        dup2_calls.append((src, dst))
        return dst

    def fake_serve(requests: object, replies: object) -> None:
        served_flags.append(
            (bool(getattr(requests, "readable", False)), bool(getattr(replies, "writable", False)))
        )

    try:
        worker_module.main(
            [extra_dir],
            spawn_watchdog=False,
            serve_fn=fake_serve,
            dup=fake_dup,
            dup2=fake_dup2,
        )
        assert sys.path[0] == extra_dir
        assert dup2_calls == [(2, 1)]
        assert served_flags == [(True, True)]
    finally:
        for fd in (req_w, rep_r):
            os.close(fd)
