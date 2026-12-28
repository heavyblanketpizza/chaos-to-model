import gc
import importlib
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol, cast

import numpy as np

from chaos_to_model.adapters.accelerators import require_mlx
from chaos_to_model.adapters.mlx_embedding import hub_snapshot
from chaos_to_model.config import ProxyConfig
from chaos_to_model.core.errors import ConfigError

type Message = Mapping[str, Any]
type Row = Sequence[Message] | str
ADAPTERS = "adapters.safetensors"
PREFILL = 2048
REPORT_EVERY = 10
_INSTALL = "`uv sync --frozen --extra cuda` on a GPU, or `--extra cpu` without one"


@dataclass(frozen=True, slots=True)
class Snapshot:
    model: str
    path: Path
    revision: str


@dataclass(frozen=True, slots=True)
class Training:
    loss: float | None
    tokens: int


@dataclass(frozen=True, slots=True)
class _MlxLmRuntime:
    mx: Any
    generate: Callable[..., Any]
    load: Callable[..., Any]
    config_defaults: Mapping[str, Any]
    train_model: Callable[..., Any]
    make_prompt_cache: Callable[..., Any]


def _import_runtime() -> _MlxLmRuntime:
    require_mlx("the proxy student")
    try:
        mx = importlib.import_module("mlx.core")
        mlx_lm = importlib.import_module("mlx_lm")
        lora = importlib.import_module("mlx_lm.lora")
        cache = importlib.import_module("mlx_lm.models.cache")
    except (ImportError, OSError) as error:
        raise ConfigError(f"the proxy student needs MLX and mlx-lm ({error}); run {_INSTALL}") from error
    return _MlxLmRuntime(
        mx=mx,
        generate=mlx_lm.generate,
        load=mlx_lm.load,
        config_defaults=lora.CONFIG_DEFAULTS,
        train_model=lora.train_model,
        make_prompt_cache=cache.make_prompt_cache,
    )


type _StudentModel = Callable[..., Any]


class _StudentTokenizer(Protocol):
    @property
    def eos_token_ids(self) -> Iterable[int]: ...

    @property
    def eos_token_id(self) -> int | None: ...

    def apply_chat_template(
        self,
        conversation: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool = ...,
        enable_thinking: bool = ...,
    ) -> Sequence[int]: ...

    def encode(self, text: str) -> Sequence[int]: ...


class Scorer:
    def __init__(
        self,
        model: _StudentModel,
        tokenizer: _StudentTokenizer,
        *,
        runtime: _MlxLmRuntime | None = None,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._stops: set[int] = set(tokenizer.eos_token_ids)
        self._runtime = runtime

    def _rt(self) -> _MlxLmRuntime:
        if self._runtime is None:
            self._runtime = _import_runtime()
        return self._runtime

    def reply(self, messages: Sequence[Message], max_tokens: int) -> str:
        runtime = self._rt()
        prompt = render(self._tokenizer, messages, prompt=True)
        return str(runtime.generate(self._model, self._tokenizer, prompt, max_tokens=max_tokens))

    def loglik(self, messages: Sequence[Message], answer: str) -> float:
        runtime = self._rt()
        mx = runtime.mx
        prompt = render(self._tokenizer, messages, prompt=True)
        full = render(self._tokenizer, [*messages, {"role": "assistant", "content": answer}], prompt=False)
        if full[: len(prompt)] != prompt:
            raise ConfigError(
                "the student's chat template renders a question differently once it is answered"
            )
        target = full[len(prompt) :]
        end = next((index for index, token in enumerate(target) if token in self._stops), len(target) - 1)
        target = target[: end + 1]
        cache = runtime.make_prompt_cache(self._model)
        context = prompt[:-1]
        for start in range(0, len(context), PREFILL):
            self._model(mx.array(context[start : start + PREFILL])[None], cache=cache)
            mx.eval([layer.state for layer in cache])
        logits = self._model(mx.array([prompt[-1], *target[:-1]])[None], cache=cache)[0].astype(mx.float32)
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        picked = mx.take_along_axis(logprobs, mx.array(target)[:, None], axis=-1)
        return float(cast("float", picked.sum().item()))


class MlxStudent:
    def version(self) -> str:
        require_mlx("the proxy student")
        try:
            return f"mlx-lm {version('mlx-lm')}"
        except PackageNotFoundError as error:
            raise ConfigError(f"mlx-lm is not installed; run {_INSTALL} to run proxy evaluation") from error

    def snapshot(self, model: str, revision: str | None) -> Snapshot:
        path = hub_snapshot(model, revision, what="the student")
        return Snapshot(model=model, path=path, revision=path.name)

    @contextmanager
    def tune(  # noqa: PLR0913
        self,
        snapshot: Snapshot,
        rows: Sequence[Row],
        *,
        adapters: Path,
        config: ProxyConfig,
        log: Path,
        on_step: Callable[[int], None] | None = None,
    ) -> Generator[tuple[Scorer, Training]]:
        runtime = _import_runtime()
        loaded = runtime.load(str(snapshot.path))
        model: Any = loaded[0]
        tokenizer = loaded[1]
        rendered = sorted((_example(tokenizer, row) for row in rows), key=lambda example: len(example[0]))
        args = SimpleNamespace(
            **{
                **runtime.config_defaults,
                "model": str(snapshot.path),
                "data": f"{len(rows):,} rows rendered by chaos-to-model",
                "train": True,
                "fine_tune_type": "lora",
                "seed": config.seed,
                "num_layers": config.num_layers,
                "batch_size": config.batch_size,
                "iters": config.iters,
                "learning_rate": config.learning_rate,
                "max_seq_length": config.max_seq_length,
                "adapter_path": str(adapters),
                "save_every": config.iters + 1,
                "steps_per_report": REPORT_EVERY,
                "grad_checkpoint": True,
                "mask_prompt": True,
            }
        )
        progress = _Progress(on_step)
        layer = cast("type[Any]", type(model.layers[0]))
        call = layer.__call__
        np.random.seed(config.seed)  # noqa: NPY002
        try:
            with log.open("w", encoding="utf-8") as written, redirect_stdout(written):
                runtime.train_model(args, model, _Examples(rendered), _Examples([]), progress)
        finally:
            layer.__call__ = call
        model.eval()
        try:
            yield (
                Scorer(model, tokenizer, runtime=runtime),
                Training(loss=progress.loss, tokens=progress.tokens),
            )
        finally:
            del model
            gc.collect()
            runtime.mx.clear_cache()


def render(tokenizer: _StudentTokenizer, messages: Sequence[Message], *, prompt: bool) -> list[int]:
    return list(
        tokenizer.apply_chat_template(
            [dict(message) for message in messages], add_generation_prompt=prompt, enable_thinking=False
        )
    )


def _example(tokenizer: _StudentTokenizer, row: Row) -> tuple[list[int], int]:
    if isinstance(row, str):
        tokens = list(tokenizer.encode(row))
        if tokenizer.eos_token_id is not None and (not tokens or tokens[-1] != tokenizer.eos_token_id):
            tokens.append(tokenizer.eos_token_id)
        return tokens, 0
    return render(tokenizer, row, prompt=False), len(render(tokenizer, row[:-1], prompt=True))


class _Examples(list[tuple[list[int], int]]):
    def process(self, example: tuple[list[int], int]) -> tuple[list[int], int]:
        return example


class _Progress:
    def __init__(self, on_step: Callable[[int], None] | None) -> None:
        self._on_step = on_step
        self.loss: float | None = None
        self.tokens = 0

    def on_train_loss_report(self, train_info: dict[str, Any]) -> None:
        self.loss = float(train_info["train_loss"])
        self.tokens = int(train_info["trained_tokens"])
        if self._on_step is not None:
            self._on_step(int(train_info["iteration"]))

    def on_val_loss_report(self, val_info: dict[str, Any]) -> None:
        del val_info
