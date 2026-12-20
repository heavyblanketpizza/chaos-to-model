import builtins
import importlib
import sys
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import pytest
from PIL import Image

from chaos_to_model.adapters import accelerators, rapid
from chaos_to_model.adapters.ocr import OcrLine
from chaos_to_model.adapters.pdfium import render_page
from tests import corpus


class Backend(Protocol):
    def recognize(self, image: Image.Image, languages: Sequence[str] | None = None) -> list[OcrLine]: ...
    def supported_languages(self) -> tuple[str, ...]: ...


@pytest.fixture(params=[pytest.param("vision", marks=pytest.mark.darwin), "rapid"], scope="module")
def backend(request: pytest.FixtureRequest) -> Backend:
    module: Backend = importlib.import_module(f"chaos_to_model.adapters.{request.param}")  # pyright: ignore[reportAssignmentType]
    return module


def test_recognizes_rendered_text(backend: Backend) -> None:
    lines = backend.recognize(corpus.scan_image(["Hello Vision"], size=(800, 300)))
    assert [line.text for line in lines] == ["Hello Vision"]
    assert lines[0].confidence > 0.5
    assert all(0 <= edge <= 1 for edge in lines[0].box)


def test_boxes_are_normalized_from_the_bottom_left(backend: Backend) -> None:
    x, y, width, height = backend.recognize(corpus.scan_image())[0].box
    assert y > 0.8
    assert 0.05 < x < 0.15
    assert 0 < width < 1
    assert 0 < height < 0.1


def test_a_large_page_holding_one_short_line_is_read(backend: Backend, tmp_path: Path) -> None:
    path = corpus.born_digital_pdf(tmp_path / "one.pdf", pages=[["Second page words."]])
    lines = backend.recognize(render_page(path, 1, dpi=216))
    assert [line.text for line in lines] == ["Second page words."]
    x, y, _, _ = lines[0].box
    assert 0.1 < x < 0.15, "the box is the line's place on the whole page"
    assert y > 0.9


def test_korean_autodetect(backend: Backend) -> None:
    texts = [line.text for line in backend.recognize(corpus.scan_image())]
    assert "Scanned page: The quick brown fox." in texts
    assert any("데이터 합성" in text for text in texts)


def test_explicit_language_order_is_honoured(backend: Backend) -> None:
    texts = [line.text for line in backend.recognize(corpus.scan_image(), languages=["ko-KR", "en-US"])]
    assert any("데이터 합성" in text for text in texts)


def test_supported_languages_includes_korean(backend: Backend) -> None:
    assert {"en-US", "ko-KR", "ja-JP", "zh-Hans"} <= set(backend.supported_languages())


def test_rapidocr_refuses_a_language_it_has_no_model_for() -> None:
    with pytest.raises(ValueError, match="ru"):
        rapid.models_for(["ru-RU"])
    assert rapid.models_for(["en-US"]) == (rapid.MULTILINGUAL,)
    assert rapid.models_for(["ko-KR", "en-US"]) == (rapid.MULTILINGUAL, rapid.KOREAN)


@pytest.mark.parametrize(
    ("readings", "chosen"),
    [
        ({"multilingual": ("", 0.0), "korean": ("데이터 합성", 0.99)}, "데이터 합성"),
        ({"multilingual": ("The fox.", 0.99), "korean": ("The fox", 0.997)}, "The fox."),
        ({"multilingual": ("Model 3", 0.98), "korean": ("Model 삼", 0.62)}, "Model 3"),
        ({"korean": ("데이터", 0.9)}, "데이터"),
    ],
)
def test_a_line_takes_the_korean_reading_only_when_it_is_hangul(
    readings: dict[str, tuple[str, float]], chosen: str
) -> None:
    assert rapid.choose(readings)[0] == chosen


def _has_nvidiactl(path: Path) -> bool:
    return str(path) == "/dev/nvidiactl"


def test_rapid_cuda_preloads_onnxruntime_dlls_when_gpu_is_usable(monkeypatch: pytest.MonkeyPatch) -> None:
    preloaded: list[bool] = []
    fake_ort = types.SimpleNamespace(
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
        preload_dlls=lambda: preloaded.append(True),
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr(Path, "exists", _has_nvidiactl)
    monkeypatch.setattr(accelerators, "cuda_device", lambda: "NVIDIA A40")

    assert rapid.cuda_enabled() is True
    assert preloaded == [True]


def test_rapid_cuda_falls_back_cleanly_when_gpu_cannot_initialize(monkeypatch: pytest.MonkeyPatch) -> None:
    preloaded: list[bool] = []
    fake_ort = types.SimpleNamespace(
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
        preload_dlls=lambda: preloaded.append(True),
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr(Path, "exists", _has_nvidiactl)
    monkeypatch.setattr(accelerators, "cuda_device", lambda: None)

    assert rapid.cuda_enabled() is False
    assert preloaded == []


def test_mlx_backend_distinguishes_missing_package_from_backend_init_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def raise_backend_init(name: str, *args: object, **kwargs: object) -> object:
        if name == "mlx.core":
            raise ImportError("cudaMallocManaged(&data, size) failed: unknown error")
        return real_import(name, *args, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.delitem(sys.modules, "mlx.core", raising=False)
    monkeypatch.setattr(builtins, "__import__", raise_backend_init)
    ok, detail = accelerators.mlx_backend()
    assert ok is False
    assert "failed to initialize its backend" in detail
    assert "not installed" not in detail
