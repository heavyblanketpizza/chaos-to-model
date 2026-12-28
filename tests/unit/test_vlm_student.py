import io
import math
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from chaos_to_model.adapters.vlm_student import (
    ADAPTERS,
    MlxVlmStudent,
    VlmScorer,
    VlmSnapshot,
    VlmTraining,
)
from chaos_to_model.config import ProxyConfig
from chaos_to_model.core.errors import ConfigError


def _png_bytes(color: tuple[int, int, int] = (30, 90, 150)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeArray:
    """Minimal NumPy-backed stand-in for ``mlx.core.array`` (avoids Metal in unit tests)."""

    def __init__(self, data: Any) -> None:
        self.data = np.asarray(data)

    @property
    def ndim(self) -> int:
        return int(self.data.ndim)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(dim) for dim in self.data.shape)

    def astype(self, dtype: Any) -> "_FakeArray":
        return _FakeArray(self.data.astype(dtype))

    def tolist(self) -> Any:
        return self.data.tolist()

    def sum(self) -> "_FakeArray":
        return _FakeArray(self.data.sum())

    def item(self) -> float:
        return float(self.data.item())

    def __getitem__(self, key: Any) -> "_FakeArray":
        return _FakeArray(self.data[key])

    def __sub__(self, other: "_FakeArray") -> "_FakeArray":
        return _FakeArray(self.data - other.data)

    def __lt__(self, other: "_FakeArray") -> "_FakeArray":
        return _FakeArray(self.data < other.data)

    def __mul__(self, other: "_FakeArray") -> "_FakeArray":
        return _FakeArray(self.data * other.data)

    def __truediv__(self, other: "_FakeArray") -> "_FakeArray":
        return _FakeArray(self.data / other.data)

    def reshape(self, *shape: int) -> "_FakeArray":
        return _FakeArray(self.data.reshape(*shape))


class _FakeMx:
    float32 = np.float32

    def __init__(self) -> None:
        self.cleared = 0

    def array(self, data: Any) -> _FakeArray:
        return _FakeArray(data)

    def logsumexp(self, arr: _FakeArray, *, axis: int = -1, keepdims: bool = False) -> _FakeArray:
        shifted = arr.data - np.max(arr.data, axis=axis, keepdims=True)
        out = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=keepdims)) + np.max(
            arr.data, axis=axis, keepdims=keepdims
        )
        return _FakeArray(out)

    def take_along_axis(self, arr: _FakeArray, indices: _FakeArray, *, axis: int = -1) -> _FakeArray:
        return _FakeArray(np.take_along_axis(arr.data, indices.data, axis=axis))

    def clear_cache(self) -> None:
        self.cleared += 1


def test_importing_mlx_adapters_does_not_import_mlx_packages() -> None:
    repo_src = Path(__file__).resolve().parents[2] / "src"
    code = (
        "import sys; "
        "import chaos_to_model.adapters.student as st; "
        "import chaos_to_model.adapters.vlm_student as vlm; "
        "import chaos_to_model.adapters.mlx_embedding as emb; "
        "assert 'mlx' not in sys.modules; "
        "assert 'mlx_lm' not in sys.modules; "
        "assert 'mlx_vlm' not in sys.modules; "
        "assert hasattr(st, 'MlxStudent') and hasattr(vlm, 'VlmScorer') and hasattr(emb, 'hub_snapshot')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(repo_src)},
    )
    assert proc.returncode == 0, proc.stderr


def test_blocked_mlx_raises_clean_config_error_across_all_mlx_adapters(tmp_path: Path) -> None:
    repo_src = Path(__file__).resolve().parents[2] / "src"
    code = (
        "import importlib.abc, pathlib, sys\n"
        "class BlockMlx(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'mlx' or fullname.startswith('mlx.'):\n"
        "            raise ModuleNotFoundError(f\"No module named '{fullname}'\", name=fullname)\n"
        "        return None\n"
        "sys.meta_path.insert(0, BlockMlx())\n"
        "from chaos_to_model.adapters.student import MlxStudent, Snapshot\n"
        "from chaos_to_model.adapters.vlm_student import MlxVlmStudent, VlmSnapshot\n"
        "from chaos_to_model.adapters.mlx_embedding import LastTokenEmbedder, load_embedder\n"
        "from chaos_to_model.config import ProxyConfig\n"
        "from chaos_to_model.core.errors import ConfigError\n"
        f"root = pathlib.Path({str(tmp_path)!r})\n"
        "def check(fn, label):\n"
        "    try:\n"
        "        fn()\n"
        "    except ConfigError as err:\n"
        "        msg = str(err)\n"
        "        assert '--extra cuda' in msg and '--extra cpu' in msg, (label, msg)\n"
        "        assert 'mlx-vlm is not installed' not in msg, (label, msg)\n"
        "    else:\n"
        "        raise AssertionError(f'{label} did not raise ConfigError')\n"
        "check(lambda: MlxStudent().version(), 'student.version')\n"
        "check(\n"
        "    lambda: MlxStudent().tune(\n"
        "        Snapshot('m', root, 'r'), [], adapters=root, config=ProxyConfig(), log=root/'a.log'\n"
        "    ).__enter__(),\n"
        "    'student.tune',\n"
        ")\n"
        "check(lambda: MlxVlmStudent().version(), 'vlm.version')\n"
        "check(\n"
        "    lambda: MlxVlmStudent().tune(\n"
        "        VlmSnapshot('m', root, 'r'), [], adapters=root, config=ProxyConfig(), log=root/'b.log'\n"
        "    ).__enter__(),\n"
        "    'vlm.tune',\n"
        ")\n"
        "check(lambda: load_embedder('org/emb', None), 'load_embedder')\n"
        "check(lambda: LastTokenEmbedder(root), 'LastTokenEmbedder')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(repo_src)},
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_missing_or_broken_mlx_vlm_raises_descriptive_config_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "chaos_to_model.adapters.accelerators.mlx_backend",
        lambda: (True, "mlx 0.32.4 on Device(gpu, 0)"),
    )
    real_import = __import__("importlib").import_module

    def _missing_vlm(name: str) -> Any:
        if name == "mlx_vlm":
            raise ModuleNotFoundError("No module named 'mlx_vlm'", name="mlx_vlm")
        if name == "mlx.core":
            return _FakeMx()
        return real_import(name)

    monkeypatch.setattr("chaos_to_model.adapters.vlm_student.importlib.import_module", _missing_vlm)
    with pytest.raises(ConfigError, match=r"uv sync --frozen --extra vlm"):
        MlxVlmStudent().version()
    with (
        pytest.raises(ConfigError, match=r"uv sync --frozen --extra vlm"),
        MlxVlmStudent().tune(
            VlmSnapshot(model="test/vlm", path=tmp_path, revision="abc"),
            [],
            adapters=tmp_path / "adapters",
            config=ProxyConfig(iters=0),
            log=tmp_path / "train.log",
        ),
    ):
        pass

    def _broken_cuda(name: str) -> Any:
        if name == "mlx_vlm":
            raise ImportError("libcuda.so.1: cannot open shared object file")
        if name == "mlx.core":
            return _FakeMx()
        return real_import(name)

    monkeypatch.setattr("chaos_to_model.adapters.vlm_student.importlib.import_module", _broken_cuda)
    with (
        pytest.raises(ConfigError, match=r"libcuda\.so\.1"),
        MlxVlmStudent().tune(
            VlmSnapshot(model="test/vlm", path=tmp_path, revision="abc"),
            [],
            adapters=tmp_path / "adapters",
            config=ProxyConfig(iters=0),
            log=tmp_path / "train.log",
        ),
    ):
        pass


def test_snapshot_delegates_to_hub_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    snap_dir = tmp_path / "deadbeef"
    snap_dir.mkdir()
    seen: list[tuple[str, str | None, str]] = []

    def _fake_hub(model: str, revision: str | None, *, what: str) -> Path:
        seen.append((model, revision, what))
        return snap_dir

    fake_mlx_embedding = ModuleType("chaos_to_model.adapters.mlx_embedding")
    fake_mlx_embedding.hub_snapshot = _fake_hub  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "chaos_to_model.adapters.mlx_embedding", fake_mlx_embedding)
    snapshot = MlxVlmStudent().snapshot("org/vlm", "rev1")
    assert snapshot == VlmSnapshot(model="org/vlm", path=snap_dir, revision="deadbeef")
    assert seen == [("org/vlm", "rev1", "the multimodal student")]


def test_vlm_scorer_reply_writes_temp_pngs_and_cleans_up_always() -> None:
    png_a, png_b = _png_bytes((10, 20, 30)), _png_bytes((40, 50, 60))
    observed_paths: list[Path] = []
    observed_bytes: list[bytes] = []
    template_calls: list[dict[str, Any]] = []
    generate_calls: list[dict[str, Any]] = []

    def _apply_chat_template(
        processor: Any,
        config: Any,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        num_images: int = 0,
    ) -> str:
        del processor, config
        template_calls.append(
            {"messages": messages, "add_generation_prompt": add_generation_prompt, "num_images": num_images}
        )
        return f"PROMPT({num_images})"

    def _generate(  # noqa: PLR0913
        model: Any,
        processor: Any,
        prompt: str,
        *,
        image: list[str] | None = None,
        max_tokens: int = 64,
        temperature: float = 0.0,
        verbose: bool = False,
    ) -> Any:
        del model, processor
        generate_calls.append(
            {
                "prompt": prompt,
                "image": image,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "verbose": verbose,
            }
        )
        if image is not None:
            for item in image:
                path = Path(item)
                assert path.suffix == ".png"
                assert path.is_file()
                observed_paths.append(path)
                observed_bytes.append(path.read_bytes())
        return SimpleNamespace(text="42%")

    fake_vlm = SimpleNamespace(generate=_generate)
    fake_prompt_utils = SimpleNamespace(apply_chat_template=_apply_chat_template)
    fake_mx = _FakeMx()
    model = SimpleNamespace(config={"model_type": "qwen2_5_vl"})
    processor = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_ids=[2]))
    scorer = VlmScorer(model, processor, vlm=fake_vlm, mx=fake_mx, prompt_utils=fake_prompt_utils)

    messages: list[Mapping[str, Any]] = [
        {"role": "system", "content": "Answer."},
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": "Value?"}],
        },
    ]
    assert scorer.reply(messages, 32, images=(png_a, png_b)) == "42%"
    assert observed_bytes == [png_a, png_b]
    assert all(not path.exists() and not path.parent.exists() for path in observed_paths)
    assert template_calls[0]["num_images"] == 2
    assert generate_calls[0]["max_tokens"] == 32
    assert generate_calls[0]["temperature"] == 0.0
    assert generate_calls[0]["verbose"] is False

    # Text-only call strips orphan image markers and creates no temp images
    assert scorer.reply(messages, 16) == "42%"
    assert template_calls[1]["num_images"] == 0
    assert template_calls[1]["messages"][1]["content"] == "Value?"
    assert generate_calls[1]["image"] is None

    # Temp PNGs are still cleaned up when mlx_vlm.generate raises
    leaked_paths: list[Path] = []

    def _failing_generate(*args: Any, image: list[str] | None = None, **kwargs: Any) -> Any:
        del args, kwargs
        assert image is not None
        leaked_paths.extend(Path(item) for item in image)
        assert all(path.is_file() for path in leaked_paths)
        raise RuntimeError("boom")

    failing_scorer = VlmScorer(
        model,
        processor,
        vlm=SimpleNamespace(generate=_failing_generate),
        mx=fake_mx,
        prompt_utils=fake_prompt_utils,
    )
    with pytest.raises(RuntimeError, match="boom"):
        failing_scorer.reply(messages, 16, images=(png_a,))
    assert leaked_paths
    assert all(not path.exists() and not path.parent.exists() for path in leaked_paths)


def test_vlm_scorer_loglik_matches_exact_logprobs_stops_at_eos_and_cleans_up() -> None:
    png = _png_bytes((200, 100, 50))
    fake_mx = _FakeMx()
    seen_images: list[Path] = []

    def _apply_chat_template(
        processor: Any,
        config: Any,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        num_images: int = 0,
    ) -> str:
        del processor, config, num_images
        if add_generation_prompt:
            return "PROMPT"
        return f"PROMPT::{messages[-1]['content']}"

    ids_by_prompt = {
        "PROMPT": [[1, 2]],
        # target tokens: [3, 4 (eos), 5 (ignored after eos)]
        "PROMPT::ok": [[1, 2, 3, 4, 5]],
    }

    def _prepare_inputs(
        processor: Any,
        *,
        images: list[str] | None = None,
        prompts: list[str],
        image_token_index: int | None = None,
    ) -> dict[str, Any]:
        del processor, image_token_index
        for item in images or ():
            path = Path(item)
            assert path.is_file()
            seen_images.append(path)
        ids = ids_by_prompt.get(prompts[0], [[9, 9, 3]])
        return {
            "input_ids": fake_mx.array(ids),
            "attention_mask": fake_mx.array([[1] * len(ids[0])]),
            "pixel_values": "PIXELS" if images else None,
        }

    # Logits for seq len 3 (input_ids = [1, 2, 3] predicting [2, 3, 4]):
    # pos 1 (token 2) predicts token 3; pos 2 (token 3) predicts token 4 (eos)
    logit_table = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 2.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.5, 3.0, 0.0],
        ],
        dtype=np.float32,
    )

    class _FakeModel:
        def __init__(self) -> None:
            self.config = {"model_type": "qwen2_5_vl", "image_token_index": 99}

        def __call__(self, input_ids: _FakeArray, pixel_values: Any, attention_mask: Any) -> Any:
            assert input_ids.tolist() == [[1, 2, 3]]
            assert pixel_values == "PIXELS"
            assert attention_mask.tolist() == [[1, 1, 1]]
            return SimpleNamespace(logits=_FakeArray(logit_table[None]))

    fake_vlm = SimpleNamespace(prepare_inputs=_prepare_inputs)
    fake_prompt_utils = SimpleNamespace(apply_chat_template=_apply_chat_template)
    processor = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=4))
    scorer = VlmScorer(_FakeModel(), processor, vlm=fake_vlm, mx=fake_mx, prompt_utils=fake_prompt_utils)

    def _log_prob(row: np.ndarray, token: int) -> float:
        return float(row[token] - math.log(float(np.sum(np.exp(row)))))

    expected = _log_prob(logit_table[1], 3) + _log_prob(logit_table[2], 4)
    got = scorer.loglik([{"role": "user", "content": "Q?"}], "ok", images=(png,))
    assert got == pytest.approx(expected)
    assert seen_images
    assert all(not path.exists() and not path.parent.exists() for path in seen_images)

    with pytest.raises(ConfigError, match="chat template"):
        scorer.loglik([{"role": "user", "content": "Q?"}], "mismatch", images=(png,))


def test_vlm_scorer_loglik_drops_mask_and_slices_mm_token_type_ids_for_gemma4() -> None:
    png = _png_bytes((20, 40, 60))
    fake_mx = _FakeMx()

    def _apply_chat_template(
        processor: Any,
        config: Any,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        num_images: int = 0,
    ) -> str:
        del processor, config, num_images
        return "PROMPT" if add_generation_prompt else f"PROMPT::{messages[-1]['content']}"

    def _prepare_inputs(
        processor: Any,
        *,
        images: list[str] | None = None,
        prompts: list[str],
        image_token_index: int | None = None,
    ) -> dict[str, Any]:
        del processor, image_token_index
        ids = [[1, 2]] if prompts[0] == "PROMPT" else [[1, 2, 3, 4, 5]]
        return {
            "input_ids": fake_mx.array(ids),
            "attention_mask": fake_mx.array([[1] * len(ids[0])]),
            "mm_token_type_ids": fake_mx.array([[1, 0, *([0] * (len(ids[0]) - 2))]]),
            "pixel_values": "PIXELS" if images else None,
        }

    logit_table = np.zeros((3, 6), dtype=np.float32)

    class _FakeGemma4:
        def __init__(self) -> None:
            self.config = {"model_type": "gemma4", "image_token_index": 99}

        def __call__(
            self,
            input_ids: _FakeArray,
            pixel_values: Any,
            attention_mask: Any,
            **extra: Any,
        ) -> Any:
            assert input_ids.tolist() == [[1, 2, 3]]
            assert pixel_values == "PIXELS"
            assert attention_mask is None
            assert extra["mm_token_type_ids"].tolist() == [[1, 0, 0]]
            return SimpleNamespace(logits=_FakeArray(logit_table[None]))

    scorer = VlmScorer(
        _FakeGemma4(),
        SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=4)),
        vlm=SimpleNamespace(prepare_inputs=_prepare_inputs),
        mx=fake_mx,
        prompt_utils=SimpleNamespace(apply_chat_template=_apply_chat_template),
    )
    assert math.isfinite(scorer.loglik([{"role": "user", "content": "Q?"}], "ok", images=(png,)))


def _zero_loss(*_args: Any, **_kwargs: Any) -> float:
    return 0.0


@dataclass
class _FakeSFTTrainConfig:
    batch_size: int
    iters: int
    steps_per_report: int
    steps_per_eval: int | None
    steps_per_save: int
    max_seq_length: int
    adapter_file: str
    grad_checkpoint: bool
    train_on_completions: bool


def _install_fake_runtime(
    monkeypatch: pytest.MonkeyPatch,
    *,
    model_factory: Any,
    fake_mx: _FakeMx,
    reply_text: str,
    trainer_cls: Any | None = None,
) -> None:
    monkeypatch.setattr(
        "chaos_to_model.adapters.accelerators.mlx_backend",
        lambda: (True, "mlx 0.32.4 on Device(gpu, 0)"),
    )
    vlm_mod = ModuleType("mlx_vlm")
    vlm_mod.load = lambda _path: (  # type: ignore[attr-defined]
        model_factory(),
        SimpleNamespace(tokenizer=SimpleNamespace(eos_token_ids=[2])),
    )
    vlm_mod.generate = lambda *_args, **_kwargs: SimpleNamespace(text=reply_text)  # type: ignore[attr-defined]

    prompt_mod = ModuleType("mlx_vlm.prompt_utils")
    prompt_mod.apply_chat_template = lambda *_args, **_kwargs: "PROMPT"  # type: ignore[attr-defined]

    mx_mod = ModuleType("mlx.core")
    mx_mod.clear_cache = fake_mx.clear_cache  # type: ignore[attr-defined]
    mx_mod.float32 = fake_mx.float32  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "mlx_vlm", vlm_mod)
    monkeypatch.setitem(sys.modules, "mlx_vlm.prompt_utils", prompt_mod)
    monkeypatch.setitem(sys.modules, "mlx.core", mx_mod)
    if trainer_cls is None:
        monkeypatch.setitem(sys.modules, "mlx.optimizers", None)  # type: ignore[arg-type]
        monkeypatch.setitem(sys.modules, "mlx_vlm.trainer", None)  # type: ignore[arg-type]
        return
    trainer_mod = ModuleType("mlx_vlm.trainer")
    trainer_mod.Trainer = trainer_cls  # type: ignore[attr-defined]
    trainer_mod.SFTTrainConfig = _FakeSFTTrainConfig  # type: ignore[attr-defined]
    trainer_mod.find_all_linear_names = lambda _target: ["q_proj", "v_proj"]  # type: ignore[attr-defined]
    trainer_mod.get_peft_model = lambda model, _modules, **_kwargs: model  # type: ignore[attr-defined]
    optim_mod = ModuleType("mlx.optimizers")
    optim_mod.Adam = lambda learning_rate: SimpleNamespace(learning_rate=learning_rate)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_vlm.trainer", trainer_mod)
    monkeypatch.setitem(sys.modules, "mlx.optimizers", optim_mod)


def test_tune_runs_eval_only_when_iters_zero_or_rows_empty_and_raises_when_trainer_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_mx = _FakeMx()
    eval_calls = 0

    class _FakeModel:
        def __init__(self) -> None:
            self.config = {"model_type": "qwen2_5_vl"}

        def eval(self) -> None:
            nonlocal eval_calls
            eval_calls += 1

    _install_fake_runtime(monkeypatch, model_factory=_FakeModel, fake_mx=fake_mx, reply_text="answer")

    snap = VlmSnapshot(model="test/vlm", path=tmp_path, revision="rev")
    rows = [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]]

    adapters_a, log_a = tmp_path / "adapters_a", tmp_path / "a.log"
    with MlxVlmStudent().tune(snap, rows, adapters=adapters_a, config=ProxyConfig(iters=0), log=log_a) as (
        scorer,
        training,
    ):
        assert isinstance(scorer, VlmScorer)
        assert training == VlmTraining(loss=None, tokens=0)
        assert scorer.reply([{"role": "user", "content": "hi"}], 8) == "answer"
    assert not (adapters_a / ADAPTERS).exists()
    assert "eval-only" in log_a.read_text(encoding="utf-8")

    adapters_b, log_b = tmp_path / "adapters_b", tmp_path / "b.log"
    with MlxVlmStudent().tune(snap, [], adapters=adapters_b, config=ProxyConfig(iters=5), log=log_b) as (
        scorer,
        training,
    ):
        assert isinstance(scorer, VlmScorer)
        assert training == VlmTraining(loss=None, tokens=0)
    assert not (adapters_b / ADAPTERS).exists()

    adapters_c, log_c = tmp_path / "adapters_c", tmp_path / "c.log"
    with (
        pytest.raises(ConfigError, match=r"LoRA trainer is unavailable.*uv sync --frozen --extra vlm"),
        MlxVlmStudent().tune(snap, rows, adapters=adapters_c, config=ProxyConfig(iters=5), log=log_c),
    ):
        pass
    assert eval_calls == 2
    assert fake_mx.cleared == 2


def test_tune_runs_lora_writes_adapters_parses_metrics_and_cleans_temp_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    png = _png_bytes((25, 125, 225))
    fake_mx = _FakeMx()
    seen_train_images: list[Path] = []
    steps: list[int] = []

    class _FakeLayer:
        def __call__(self, x: Any) -> Any:
            return x

    original_call = _FakeLayer.__call__

    class _FakeModel:
        def __init__(self) -> None:
            self.config = {"model_type": "qwen2_5_vl"}
            self.language_model = SimpleNamespace(layers=[_FakeLayer()])
            self.eval_called = False

        def children(self) -> dict[str, Any]:
            return {"language_model": self.language_model}

        def eval(self) -> None:
            self.eval_called = True

    model_instance = _FakeModel()

    class _FakeTrainer:
        def __init__(  # noqa: PLR0913
            self,
            model: Any,
            args: _FakeSFTTrainConfig,
            *,
            task: str,
            algorithm: str,
            train_dataset: list[dict[str, Any]],
            processing_class: Any,
            optimizer: Any,
            training_callback: Any,
            seed: int,
        ) -> None:
            del processing_class, optimizer
            assert model is model_instance
            assert (task, algorithm, seed) == ("vlm", "sft", 0)
            assert args.train_on_completions is True
            assert args.batch_size == 1, "mixed 1-image + 1-text rows clamp batch_size to fit a media group"
            assert args.grad_checkpoint is True
            assert len(train_dataset) == 2
            self.args = args
            self.train_dataset = train_dataset
            self.callback = training_callback
            self.task = SimpleNamespace(loss=_zero_loss)

        def train(self) -> dict[str, Any]:
            _FakeLayer.__call__ = lambda _self, x: x  # type: ignore[method-assign]
            for item in self.train_dataset[0]["images"]:
                path = Path(item)
                assert path.is_file()
                assert path.read_bytes() == png
                seen_train_images.append(path)
            sys.stdout.write("Training (iteration 1):\ntrain_loss=0.85, trained_tokens=64\n")
            sys.stderr.write("Training: 100%|####| 2/2\n")
            self.callback.on_train_loss_report({"iteration": 1, "train_loss": 0.85, "trained_tokens": 64})
            self.callback.on_train_loss_report({"iteration": 2, "train_loss": 0.42, "trained_tokens": 128})
            Path(self.args.adapter_file).write_bytes(b"lora-weights")
            return {"iteration": 2, "train_loss": 0.42, "trained_tokens": 128}

    _install_fake_runtime(
        monkeypatch,
        model_factory=lambda: model_instance,
        fake_mx=fake_mx,
        reply_text="tuned",
        trainer_cls=_FakeTrainer,
    )

    snap = VlmSnapshot(model="test/vlm", path=tmp_path, revision="rev")
    rows: Sequence[Any] = [
        {
            "messages": [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Chart?"}]},
                {"role": "assistant", "content": "42%"},
            ],
            "images": (png,),
        },
        [{"role": "user", "content": "Plain"}, {"role": "assistant", "content": "ok"}],
    ]
    adapters, log = tmp_path / "adapters", tmp_path / "train.log"

    with MlxVlmStudent().tune(
        snap,
        rows,
        adapters=adapters,
        config=ProxyConfig(iters=2, batch_size=2),
        log=log,
        on_step=steps.append,
    ) as (scorer, training):
        assert isinstance(scorer, VlmScorer)
        assert training.loss == pytest.approx(0.42)
        assert training.tokens == 128
        assert steps == [1, 2]
        assert model_instance.eval_called
        assert _FakeLayer.__call__ is original_call
        assert seen_train_images
        assert all(not path.exists() and not path.parent.exists() for path in seen_train_images)
        assert (adapters / ADAPTERS).read_bytes() == b"lora-weights"
        assert scorer.reply([{"role": "user", "content": "Q?"}], 16) == "tuned"

    log_text = log.read_text(encoding="utf-8")
    assert "train_loss=0.85" in log_text
    assert "Training: 100%" in log_text
    assert fake_mx.cleared == 1


def _install_fake_pad_op() -> None:
    def _pad(arr: _FakeArray, pad_width: Any, constant_values: float = 0) -> _FakeArray:
        return _FakeArray(np.pad(arr.data, pad_width, constant_values=constant_values))

    mx_mod = sys.modules["mlx.core"]
    mx_mod.pad = _pad  # type: ignore[attr-defined]


def test_tune_wraps_gemma4_task_loss_to_normalize_pixels_and_align_mm_token_type_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_mx = _FakeMx()
    observed_batches: list[tuple[list[list[int]], tuple[int, ...]]] = []

    class _FakeGemma4:
        def __init__(self) -> None:
            self.config = {"model_type": "gemma4"}

        def eval(self) -> None:
            pass

    model_instance = _FakeGemma4()

    def _base_loss(model: Any, batch: Mapping[str, Any]) -> tuple[_FakeArray, dict[str, int]]:
        assert model is model_instance
        observed_batches.append((batch["mm_token_type_ids"].tolist(), batch["pixel_values"].shape))
        return _FakeArray(1.0), {"num_tokens": 3, "weight": 3}

    class _FakeTrainer:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.task = SimpleNamespace(loss=_base_loss)

        def train(self) -> dict[str, Any]:
            # 1) mm_token_type_ids shorter than seq_len (=5) -> padded to 5; 5D pixels -> 4D
            batch_short = {
                "input_ids": _FakeArray([[1, 2, 3, 4, 0, 0]]),
                "attention_mask": _FakeArray([[1, 1, 1, 1, 0, 0]]),
                "mm_token_type_ids": _FakeArray([[1, 0, 0, 0]]),
                "pixel_values": _FakeArray(np.zeros((1, 2, 3, 4, 4), dtype=np.float32)),
            }
            # 2) mm_token_type_ids longer than seq_len (=5) -> sliced to 5
            batch_long = {
                "input_ids": _FakeArray([[1, 2, 3, 4, 5, 6]]),
                "attention_mask": _FakeArray([[1, 1, 1, 1, 1, 1]]),
                "mm_token_type_ids": _FakeArray([[1, 1, 0, 0, 0, 0]]),
                "pixel_values": _FakeArray(np.zeros((2, 3, 4, 4), dtype=np.float32)),
            }
            loss_a, _ = self.task.loss(model_instance, batch_short)
            loss_b, _ = self.task.loss(model_instance, batch_long)
            assert loss_a.item() == pytest.approx(1.0)
            assert loss_b.item() == pytest.approx(1.0)
            return {"iteration": 1, "train_loss": 1.0, "trained_tokens": 6}

    _install_fake_runtime(
        monkeypatch,
        model_factory=lambda: model_instance,
        fake_mx=fake_mx,
        reply_text="ok",
        trainer_cls=_FakeTrainer,
    )
    _install_fake_pad_op()

    snap = VlmSnapshot(model="test/gemma4", path=tmp_path, revision="rev")
    rows = [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]]
    with MlxVlmStudent().tune(
        snap, rows, adapters=tmp_path / "adapters", config=ProxyConfig(iters=1), log=tmp_path / "train.log"
    ) as (_, training):
        assert training.loss == pytest.approx(1.0)
        assert training.tokens == 6

    assert observed_batches == [
        ([[1, 0, 0, 0, 0]], (2, 3, 4, 4)),
        ([[1, 1, 0, 0, 0]], (2, 3, 4, 4)),
    ]


def test_tune_flattens_multi_image_pixel_values_lists_and_restores_collator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_mx = _FakeMx()
    orig_calls: list[tuple[Any, str]] = []
    seen_inside: list[Any] = []

    def _orig_collate(values: Sequence[Any], name: str) -> str:
        orig_calls.append((values, name))
        return "stacked"

    class _FakeModel:
        def __init__(self) -> None:
            self.config = {"model_type": "qwen2_5_vl"}

        def eval(self) -> None:
            pass

    runtime_mod = ModuleType("mlx_vlm.trainer.vlm.cross_entropy.runtime")
    runtime_mod._collate_feature = _orig_collate  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_vlm.trainer.vlm.cross_entropy.runtime", runtime_mod)

    class _FakeTrainer:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.task = SimpleNamespace(loss=_zero_loss)

        def train(self) -> dict[str, Any]:
            collate = sys.modules["mlx_vlm.trainer.vlm.cross_entropy.runtime"]._collate_feature
            seen_inside.append(collate([["img_a", "img_b"]], "pixel_values"))
            seen_inside.append(collate(["single", ["img_a", "img_b"]], "pixel_values"))
            seen_inside.append(collate([None, ["img_a", "img_b"]], "pixel_values"))
            seen_inside.append(collate(["single"], "pixel_values"))
            return {"iteration": 1, "train_loss": 0.5, "trained_tokens": 10}

    _install_fake_runtime(
        monkeypatch,
        model_factory=_FakeModel,
        fake_mx=fake_mx,
        reply_text="ok",
        trainer_cls=_FakeTrainer,
    )

    snap = VlmSnapshot(model="test/vlm", path=tmp_path, revision="rev")
    rows = [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]]
    with MlxVlmStudent().tune(
        snap, rows, adapters=tmp_path / "adapters", config=ProxyConfig(iters=1), log=tmp_path / "train.log"
    ):
        pass

    assert seen_inside == [
        ["img_a", "img_b"],
        ["single", "img_a", "img_b"],
        ["img_a", "img_b"],
        "stacked",
    ]
    assert orig_calls == [(["single"], "pixel_values")]
    assert runtime_mod._collate_feature is _orig_collate


def test_tune_seeds_rng_and_resets_peak_memory_before_lora_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_mx = _FakeMx()
    events: list[str] = []

    class _FakeModel:
        def __init__(self) -> None:
            self.config = {"model_type": "qwen2_5_vl"}

        def eval(self) -> None:
            pass

    class _FakeTrainer:
        def __init__(self, *_args: Any, seed: int = 0, **_kwargs: Any) -> None:
            events.append(f"trainer_init:{seed}")
            self.task = SimpleNamespace(loss=_zero_loss)

        def train(self) -> dict[str, Any]:
            events.append("train")
            return {"iteration": 1, "train_loss": 0.42, "trained_tokens": 120}

    def _get_peft(model: Any, *_a: Any, **_kw: Any) -> Any:
        events.append("get_peft_model")
        return model

    def _seed(value: int) -> None:
        events.append(f"seed:{value}")

    _install_fake_runtime(
        monkeypatch,
        model_factory=_FakeModel,
        fake_mx=fake_mx,
        reply_text="ok",
        trainer_cls=_FakeTrainer,
    )
    mx_mod = sys.modules["mlx.core"]
    monkeypatch.setattr(mx_mod, "random", SimpleNamespace(seed=_seed), raising=False)
    monkeypatch.setattr(mx_mod, "reset_peak_memory", lambda: events.append("reset_peak"), raising=False)
    monkeypatch.setattr(sys.modules["mlx_vlm.trainer"], "get_peft_model", _get_peft)

    snap = VlmSnapshot(model="test/vlm", path=tmp_path, revision="rev")
    rows = [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]]
    with MlxVlmStudent().tune(
        snap,
        rows,
        adapters=tmp_path / "adapters",
        config=ProxyConfig(iters=20, seed=17),
        log=tmp_path / "train.log",
    ) as (_, training):
        assert training.loss == pytest.approx(0.42)
        assert training.tokens == 120

    assert events == ["seed:17", "reset_peak", "get_peft_model", "trainer_init:17", "train"]
