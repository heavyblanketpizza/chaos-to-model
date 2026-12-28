import gc
import importlib
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np

from chaos_to_model.adapters.accelerators import require_mlx
from chaos_to_model.config import ProxyConfig
from chaos_to_model.core.errors import ConfigError

type Message = Mapping[str, Any]
type Row = Sequence[Message] | Mapping[str, Any] | str

ADAPTERS = "adapters.safetensors"
REPORT_EVERY = 10
_LORA_RANK = 8
_LORA_ALPHA = 16.0
_INSTALL_VLM = "run `uv sync --frozen --extra vlm`"
_INSTALL_MLX = "`uv sync --frozen --extra cuda` on a GPU, or `--extra cpu` without one"
_COLLATE_ATTR = "_collate_feature"
_IMAGE_PART_TYPES = frozenset({"image", "image_url", "input_image"})
_GEMMA4_MODEL_TYPES = frozenset({"gemma4", "gemma4_unified"})
_SEQ_EXTRA_KEYS = frozenset({"mm_token_type_ids", "token_type_ids"})


@dataclass(frozen=True, slots=True)
class VlmSnapshot:
    model: str
    path: Path
    revision: str


@dataclass(frozen=True, slots=True)
class VlmTraining:
    loss: float | None
    tokens: int


@dataclass(frozen=True, slots=True)
class _LoraBundle:
    trainer: type[Any]
    train_config: type[Any]
    find_all_linear_names: Callable[[Any], list[str]]
    get_peft_model: Callable[..., Any]
    adam: Callable[..., Any]


class _VlmArray(Protocol):
    @property
    def ndim(self) -> int: ...

    @property
    def shape(self) -> tuple[int, ...]: ...

    def __getitem__(self, key: object) -> "_VlmArray": ...
    def reshape(self, *shape: int) -> "_VlmArray": ...


type _VlmModel = Callable[..., Any]


class _MxRuntime(Protocol):
    @property
    def float32(self) -> object: ...

    array: Callable[..., Any]
    logsumexp: Callable[..., Any]
    take_along_axis: Callable[..., Any]
    pad: Callable[..., Any]


class VlmScorer:
    def __init__(  # noqa: PLR0913
        self,
        model: _VlmModel,
        processor: object,
        *,
        vlm: object | None = None,
        mx: _MxRuntime | None = None,
        prompt_utils: object | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self._model: Any = model
        self._processor: Any = processor
        self._vlm: Any = vlm
        self._mx: Any = mx
        self._prompt_utils: Any = prompt_utils
        self._config = dict(config) if config is not None else _model_config(model)
        self._stops = _stop_token_ids(processor, model)

    def reply(self, messages: Sequence[Message], max_tokens: int, *, images: Sequence[bytes] = ()) -> str:
        vlm, _, prompt_utils = self._runtime()
        prepared = _prepare_messages(messages, num_images=len(images))
        with _temp_image_paths(images) as image_paths:
            prompt = prompt_utils.apply_chat_template(
                self._processor,
                self._config,
                prepared,
                add_generation_prompt=True,
                num_images=len(image_paths),
            )
            result = vlm.generate(
                self._model,
                self._processor,
                prompt,
                image=image_paths or None,
                max_tokens=max_tokens,
                temperature=0.0,
                verbose=False,
            )
            return _generated_text(result)

    def loglik(self, messages: Sequence[Message], answer: str, *, images: Sequence[bytes] = ()) -> float:
        vlm, mx, prompt_utils = self._runtime()
        prepared = _prepare_messages(messages, num_images=len(images))
        with _temp_image_paths(images) as image_paths:
            prompt_text = prompt_utils.apply_chat_template(
                self._processor,
                self._config,
                prepared,
                add_generation_prompt=True,
                num_images=len(image_paths),
            )
            full_text = prompt_utils.apply_chat_template(
                self._processor,
                self._config,
                [*prepared, {"role": "assistant", "content": answer}],
                add_generation_prompt=False,
                num_images=len(image_paths),
            )
            prompt_inputs = _prepare_model_inputs(
                vlm, self._processor, self._config, prompt_text, image_paths
            )
            full_inputs = _prepare_model_inputs(vlm, self._processor, self._config, full_text, image_paths)
            prompt_ids = _flat_ids(prompt_inputs["input_ids"])
            full_ids = _flat_ids(full_inputs["input_ids"])
            if full_ids[: len(prompt_ids)] != prompt_ids:
                raise ConfigError(
                    "the multimodal student's chat template renders a question differently once answered"
                )
            target = full_ids[len(prompt_ids) :]
            if not target or not prompt_ids:
                return 0.0
            end = next((idx for idx, token in enumerate(target) if token in self._stops), len(target) - 1)
            target = target[: end + 1]
            total_len = len(prompt_ids) + len(target)
            input_ids = _ensure_2d(full_inputs["input_ids"])[:, : total_len - 1]
            attention_mask = full_inputs.get("attention_mask")
            if attention_mask is not None:
                attention_mask = _ensure_2d(attention_mask)[:, : total_len - 1]
            if self._config.get("model_type") in _GEMMA4_MODEL_TYPES:
                attention_mask = None
            pixel_values = full_inputs.get("pixel_values")
            extra = {
                key: (
                    _ensure_2d(value)[:, : total_len - 1]
                    if key in _SEQ_EXTRA_KEYS and value is not None
                    else value
                )
                for key, value in full_inputs.items()
                if key not in {"input_ids", "pixel_values", "attention_mask"}
            }
            outputs = self._model(input_ids, pixel_values, attention_mask, **extra)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
            logits = logits.astype(mx.float32)
            logits_2d = logits[0] if getattr(logits, "ndim", 2) == 3 else logits  # noqa: PLR2004
            seq_len = int(input_ids.shape[1])
            if int(logits_2d.shape[0]) > seq_len:
                logits_2d = logits_2d[-seq_len:]
            start = len(prompt_ids) - 1
            target_logits = logits_2d[start : start + len(target)]
            logprobs = target_logits - mx.logsumexp(target_logits, axis=-1, keepdims=True)
            picked = mx.take_along_axis(logprobs, mx.array(target)[:, None], axis=-1)
            return float(cast("float", picked.sum().item()))

    def _runtime(self) -> tuple[Any, Any, Any]:
        if self._vlm is None or self._mx is None or self._prompt_utils is None:
            vlm, mx, prompt_utils = _import_runtime()
            self._vlm = self._vlm or vlm
            self._mx = self._mx or mx
            self._prompt_utils = self._prompt_utils or prompt_utils
        return self._vlm, self._mx, self._prompt_utils


class MlxVlmStudent:
    def version(self) -> str:
        require_mlx("the multimodal proxy student")
        try:
            return f"mlx-vlm {version('mlx-vlm')}"
        except PackageNotFoundError as error:
            raise ConfigError(
                f"mlx-vlm is not installed; {_INSTALL_VLM} to run multimodal proxy evaluation"
            ) from error

    def snapshot(self, model: str, revision: str | None) -> VlmSnapshot:
        from chaos_to_model.adapters.mlx_embedding import hub_snapshot  # noqa: PLC0415

        path = hub_snapshot(model, revision, what="the multimodal student")
        return VlmSnapshot(model=model, path=path, revision=path.name)

    @contextmanager
    def tune(  # noqa: PLR0913
        self,
        snapshot: VlmSnapshot,
        rows: Sequence[Row],
        *,
        adapters: Path,
        config: ProxyConfig,
        log: Path,
        on_step: Callable[[int], None] | None = None,
    ) -> Generator[tuple[VlmScorer, VlmTraining]]:
        vlm, mx, prompt_utils = _import_runtime()
        loaded = vlm.load(str(snapshot.path))
        model, processor = loaded[0], loaded[1]
        adapters.mkdir(parents=True, exist_ok=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        model, training = _maybe_train(
            model,
            processor,
            rows,
            mx=mx,
            adapters=adapters,
            config=config,
            log=log,
            on_step=on_step,
        )
        if hasattr(model, "eval"):
            model.eval()
        try:
            scorer = VlmScorer(model, processor, vlm=vlm, mx=mx, prompt_utils=prompt_utils)
            yield scorer, training
        finally:
            del model
            gc.collect()
            mx.clear_cache()


def _import_runtime() -> tuple[Any, Any, Any]:
    require_mlx("the multimodal proxy student")
    try:
        mx = importlib.import_module("mlx.core")
    except (ImportError, OSError) as error:
        raise ConfigError(
            f"the multimodal proxy student could not load MLX ({error}); run {_INSTALL_MLX}"
        ) from error
    try:
        vlm = importlib.import_module("mlx_vlm")
    except ModuleNotFoundError as error:
        if error.name == "mlx" or (error.name is not None and error.name.startswith("mlx.")):
            raise ConfigError(
                f"the multimodal proxy student needs a working MLX backend ({error}); run {_INSTALL_MLX}"
            ) from error
        raise ConfigError(
            f"mlx-vlm is not installed; {_INSTALL_VLM} to tune a multimodal proxy student"
        ) from error
    except (ImportError, OSError, RuntimeError) as error:
        raise ConfigError(
            f"mlx-vlm could not be loaded ({error}); check your MLX/VLM installation "
            f"({_INSTALL_VLM}, and {_INSTALL_MLX} on Linux)"
        ) from error
    try:
        prompt_utils = importlib.import_module("mlx_vlm.prompt_utils")
    except ModuleNotFoundError:
        prompt_utils = getattr(vlm, "prompt_utils", vlm)
    return vlm, mx, prompt_utils


def _load_lora_bundle() -> _LoraBundle | None:
    try:
        optim = importlib.import_module("mlx.optimizers")
        trainer_mod = importlib.import_module("mlx_vlm.trainer")
        return _LoraBundle(
            trainer=trainer_mod.Trainer,
            train_config=trainer_mod.SFTTrainConfig,
            find_all_linear_names=trainer_mod.find_all_linear_names,
            get_peft_model=trainer_mod.get_peft_model,
            adam=optim.Adam,
        )
    except (ImportError, AttributeError):
        return None


def _maybe_train(  # noqa: PLR0913
    model: object,
    processor: object,
    rows: Sequence[Row],
    *,
    mx: _MxRuntime,
    adapters: Path,
    config: ProxyConfig,
    log: Path,
    on_step: Callable[[int], None] | None,
) -> tuple[Any, VlmTraining]:
    if config.iters <= 0 or not rows:
        log.write_text("eval-only: no LoRA training steps requested\n", encoding="utf-8")
        return model, VlmTraining(loss=None, tokens=0)
    bundle = _load_lora_bundle()
    if bundle is None:
        raise ConfigError(
            f"mlx-vlm LoRA trainer is unavailable; {_INSTALL_VLM} with a compatible mlx-vlm, "
            "or set [proxy] iters = 0 for eval-only"
        )
    _prepare_rng_and_memory(mx, config.seed)
    with _materialize_rows(rows) as dataset_rows:
        target = getattr(model, "language_model", model)
        linear_names = bundle.find_all_linear_names(target)
        model = bundle.get_peft_model(
            model,
            linear_names,
            rank=_LORA_RANK,
            alpha=_LORA_ALPHA,
            dropout=0.0,
            verbose=False,
        )
        optimizer = bundle.adam(learning_rate=config.learning_rate)
        group_counts = Counter(bool(row.get("images")) for row in dataset_rows)
        batch_size = max(1, min(config.batch_size, max(group_counts.values())))
        train_on_completions = all(
            bool(row["messages"]) and row["messages"][-1].get("role") == "assistant" for row in dataset_rows
        )
        saved_calls = _snapshot_layer_calls(model)
        adapter_file = adapters / ADAPTERS
        training_args = bundle.train_config(
            batch_size=batch_size,
            iters=config.iters,
            steps_per_report=REPORT_EVERY,
            steps_per_eval=None,
            steps_per_save=config.iters + 1,
            max_seq_length=config.max_seq_length,
            adapter_file=str(adapter_file),
            grad_checkpoint=bool(saved_calls),
            train_on_completions=train_on_completions,
        )
        progress = _VlmProgress(on_step)
        trainer = bundle.trainer(
            model,
            training_args,
            task="vlm",
            algorithm="sft",
            train_dataset=dataset_rows,
            processing_class=processor,
            optimizer=optimizer,
            training_callback=progress,
            seed=config.seed,
        )
        task = getattr(trainer, "task", None)
        base_loss = getattr(task, "loss", None) if task is not None else None
        if (
            _model_config(model).get("model_type") in _GEMMA4_MODEL_TYPES
            and task is not None
            and callable(base_loss)
        ):
            task.loss = _wrap_gemma4_loss(base_loss, mx)
        try:
            with (
                _patch_list_collation(),
                log.open("w", encoding="utf-8") as written,
                redirect_stdout(written),
                redirect_stderr(written),
            ):
                outcome = trainer.train()
        finally:
            for layer_cls, original_call in saved_calls:
                layer_cls.__call__ = original_call
    loss, tokens = progress.loss, progress.tokens
    if isinstance(outcome, Mapping):
        metrics = cast("Mapping[str, Any]", outcome)
        if loss is None and metrics.get("train_loss") is not None:
            loss = float(metrics["train_loss"])
        if tokens == 0 and metrics.get("trained_tokens") is not None:
            tokens = int(metrics["trained_tokens"])
    return model, VlmTraining(loss=loss, tokens=tokens)


@contextmanager
def _temp_image_paths(images: Sequence[bytes]) -> Generator[list[str]]:
    if not images:
        yield []
        return
    tmpdir = Path(tempfile.mkdtemp(prefix="c2m-vlm-"))
    try:
        paths: list[str] = []
        for index, payload in enumerate(images):
            target = tmpdir / f"image_{index:03d}.png"
            target.write_bytes(payload)
            paths.append(str(target))
        yield paths
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@contextmanager
def _materialize_rows(rows: Sequence[Row]) -> Generator[list[dict[str, Any]]]:
    tmpdir: Path | None = None
    try:
        materialized: list[dict[str, Any]] = []
        image_counter = 0
        for row in rows:
            if isinstance(row, str):
                materialized.append({"messages": [{"role": "user", "content": row}]})
                continue
            if isinstance(row, Mapping):
                messages = [dict(message) for message in cast("Sequence[Message]", row.get("messages", ()))]
                raw_images = row.get("images") or ()
                image_paths: list[str] = []
                for item in raw_images:
                    if isinstance(item, bytes | bytearray | memoryview):
                        if tmpdir is None:
                            tmpdir = Path(tempfile.mkdtemp(prefix="c2m-vlm-train-"))
                        target = tmpdir / f"train_{image_counter:05d}.png"
                        target.write_bytes(bytes(cast("bytes | bytearray | memoryview[Any]", item)))
                        image_paths.append(str(target))
                        image_counter += 1
                    elif isinstance(item, str | Path):
                        image_paths.append(str(item))
                entry: dict[str, Any] = {"messages": messages}
                if image_paths:
                    entry["images"] = image_paths
                materialized.append(entry)
                continue
            materialized.append({"messages": [dict(message) for message in row]})
        yield materialized
    finally:
        if tmpdir is not None:
            shutil.rmtree(tmpdir, ignore_errors=True)


def _model_config(model: object) -> dict[str, Any]:
    config = getattr(model, "config", None)
    if isinstance(config, Mapping):
        return dict(cast("Mapping[str, Any]", config))
    if config is not None and hasattr(config, "__dict__"):
        return dict(config.__dict__)
    return {"model_type": "text"}


def _stop_token_ids(processor: object, model: object) -> set[int]:
    tokenizer = getattr(processor, "tokenizer", processor)
    for candidate in (
        getattr(tokenizer, "eos_token_ids", None),
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
    ):
        if isinstance(candidate, int):
            return {candidate}
        if isinstance(candidate, Iterable) and not isinstance(candidate, str | bytes):
            return {int(token) for token in cast("Iterable[Any]", candidate)}
    return set()


def _prepare_messages(messages: Sequence[Message], *, num_images: int) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for message in messages:
        item = dict(message)
        content = item.get("content")
        if num_images == 0 and isinstance(content, list):
            kept: list[Any] = [
                part
                for part in cast("list[Any]", content)
                if not (
                    isinstance(part, Mapping)
                    and cast("Mapping[str, Any]", part).get("type") in _IMAGE_PART_TYPES
                )
            ]
            if all(
                isinstance(part, Mapping) and cast("Mapping[str, Any]", part).get("type") == "text"
                for part in kept
            ):
                item["content"] = "\n".join(
                    str(cast("Mapping[str, Any]", part).get("text", "")) for part in kept
                )
            else:
                item["content"] = kept
        prepared.append(item)
    return prepared


def _prepare_model_inputs(
    vlm: object,
    processor: object,
    config: Mapping[str, Any],
    prompt: str,
    image_paths: Sequence[str],
) -> Mapping[str, Any]:
    prepare_inputs = getattr(vlm, "prepare_inputs", None)
    if prepare_inputs is None:
        prepare_inputs = importlib.import_module("mlx_vlm.utils").prepare_inputs
    image_token_index = config.get("image_token_index") or config.get("image_token_id")
    return cast(
        "Mapping[str, Any]",
        prepare_inputs(
            processor,
            images=list(image_paths) if image_paths else None,
            prompts=[prompt],
            image_token_index=image_token_index,
        ),
    )


def _generated_text(result: object) -> str:
    if isinstance(result, str):
        return result
    if (text := getattr(result, "text", None)) is not None:
        return str(text)
    if isinstance(result, tuple):
        items = cast("tuple[Any, ...]", result)
        return str(items[0]) if items else str(items)
    return str(result)


def _flat_ids(array: object) -> list[int]:
    tolist = getattr(array, "tolist", None)
    raw: Any = tolist() if callable(tolist) else list(cast("Iterable[Any]", array))
    if raw and isinstance(raw[0], list):
        return [int(token) for token in raw[0]]
    return [int(token) for token in raw]


def _ensure_2d(array: _VlmArray) -> _VlmArray:
    return array[None] if getattr(array, "ndim", 2) == 1 else array


def _normalize_gemma4_pixels(pixel_values: _VlmArray | list[_VlmArray]) -> _VlmArray | list[_VlmArray]:
    if isinstance(pixel_values, list):
        return [
            pv.reshape(-1, *pv.shape[-3:]) if getattr(pv, "ndim", 0) == 5 else pv  # noqa: PLR2004
            for pv in pixel_values
        ]
    if getattr(pixel_values, "ndim", 0) == 5:  # noqa: PLR2004
        return pixel_values.reshape(-1, *pixel_values.shape[-3:])
    return pixel_values


def _wrap_gemma4_loss(
    base_loss: Callable[..., Any],
    mx: _MxRuntime,
) -> Callable[..., Any]:

    def _loss(model: object, batch: Mapping[str, Any], *extra: object) -> object:
        prepared = dict(batch)
        if "pixel_values" in prepared:
            prepared["pixel_values"] = _normalize_gemma4_pixels(prepared["pixel_values"])
        seq_len = int(prepared["input_ids"].shape[1]) - 1
        for key in _SEQ_EXTRA_KEYS:
            value = prepared.get(key)
            if value is None:
                continue
            arr = _ensure_2d(value)
            cur_len = int(arr.shape[1])
            if cur_len < seq_len:
                arr = mx.pad(arr, ((0, 0), (0, seq_len - cur_len)))
            elif cur_len > seq_len:
                arr = arr[:, :seq_len]
            prepared[key] = arr
        return base_loss(model, prepared, *extra)

    return _loss


def _snapshot_layer_calls(model: object) -> list[tuple[type[Any], Any]]:
    saved: dict[type[Any], Any] = {}
    modules: list[Any] = []
    named_modules = getattr(model, "named_modules", None)
    if callable(named_modules):
        modules.extend(module for _, module in cast("Iterable[tuple[str, Any]]", named_modules()))
    else:
        children = getattr(model, "children", None)
        if callable(children):
            mapping = children()
            if isinstance(mapping, Mapping):
                modules.extend(cast("Mapping[str, Any]", mapping).values())
    for module in modules:
        for attr in ("layers", "blocks"):
            layers = getattr(module, attr, None)
            if isinstance(layers, list | tuple) and layers:
                for layer in cast("Sequence[Any]", layers):
                    layer_cls = cast("type[Any]", type(layer))
                    saved.setdefault(layer_cls, layer_cls.__call__)
    return list(saved.items())


def _prepare_rng_and_memory(mx: object, seed: int) -> None:
    np.random.seed(seed)  # noqa: NPY002
    random_mod = getattr(mx, "random", None)
    seed_fn = getattr(random_mod, "seed", None)
    if callable(seed_fn):
        seed_fn(seed)
    reset_peak = getattr(mx, "reset_peak_memory", None)
    if callable(reset_peak):
        reset_peak()


@contextmanager
def _patch_list_collation() -> Generator[None]:
    try:
        module = importlib.import_module("mlx_vlm.trainer.vlm.cross_entropy.runtime")
    except ImportError:
        yield
        return
    original = getattr(module, _COLLATE_ATTR, None)
    if not callable(original):
        yield
        return

    def _safe_collate(values: Sequence[object], name: str) -> object:
        if any(isinstance(item, list) for item in values):
            return [
                elem
                for item in values
                if item is not None
                for elem in (cast("list[Any]", item) if isinstance(item, list) else [item])
            ]
        return original(values, name)

    setattr(module, _COLLATE_ATTR, _safe_collate)
    try:
        yield
    finally:
        setattr(module, _COLLATE_ATTR, original)


class _VlmProgress:
    train_report_on_all_ranks = False

    def __init__(self, on_step: Callable[[int], None] | None) -> None:
        self._on_step = on_step
        self.loss: float | None = None
        self.tokens = 0

    def on_train_loss_report(self, train_info: Mapping[str, Any]) -> None:
        if train_info.get("train_loss") is not None:
            self.loss = float(train_info["train_loss"])
        if train_info.get("trained_tokens") is not None:
            self.tokens = int(train_info["trained_tokens"])
        if self._on_step is not None and train_info.get("iteration") is not None:
            self._on_step(int(train_info["iteration"]))

    def on_val_loss_report(self, val_info: Mapping[str, Any]) -> None:
        del val_info
