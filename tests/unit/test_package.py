import tomllib
from pathlib import Path

import chaos_to_model

_ROOT = Path(__file__).resolve().parents[2]


def test_version() -> None:
    assert chaos_to_model.__version__ == "0.1.0"


def test_packaging_metadata_and_linux_extras_are_clean() -> None:
    root = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = root["project"]
    assert project["readme"] == "README.md"
    assert "LICENSE" in project["license-files"]

    deps = project["dependencies"]
    assert all("onnxruntime-gpu" not in dep for dep in deps)
    assert any("mlx-lm==" in dep and "darwin" in dep and "linux" not in dep for dep in deps)

    extras = project["optional-dependencies"]
    assert any("onnxruntime-gpu" in dep for dep in extras["cuda"])
    assert any("mlx-lm==" in dep and "linux" in dep for dep in extras["cuda"])
    assert any(dep.startswith("onnxruntime==") for dep in extras["cpu"])
    assert any("mlx-lm==" in dep and "linux" in dep for dep in extras["cpu"])
    assert any(dep.startswith("mlx-vlm==") for dep in extras["vlm"])

    sidecar = tomllib.loads((_ROOT / "sidecar" / "pyproject.toml").read_text(encoding="utf-8"))
    assert "<3.14" in sidecar["project"]["requires-python"]
    assert any(dep.startswith("mlx-vlm==0.8.") for dep in sidecar["project"]["dependencies"])
