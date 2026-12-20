# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import gc
import importlib
import inspect
import re
import shutil
import tempfile
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, TextIO, cast

import numpy as np

from chaos_to_model.config import ProxyConfig
from chaos_to_model.core.errors import ConfigError

type Message = Mapping[str, Any]
type Row = Sequence[Message] | Mapping[str, Any] | str

ADAPTERS = "adapters.safetensors"
REPORT_EVERY = 10
_LORA_RANK = 8
_LORA_ALPHA = 16.0
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_REPORT = re.compile(r"Iter\s+(\d+):\s+Train loss\s+([0-9eE.+-]+).*?Trained Tokens\s+(\d+)")
_VLM_ITER = re.compile(r"Training\s+\(iteration\s+(\d+)\):")
_VLM_LOSS = re.compile(r"\btrain_loss=([0-9eE.+-]+)")
_VLM_TOKENS = re.compile(r"\btrained_tokens=([0-9,]+)")
_COLLATE_ATTR = "_collate_arrays"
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
    train: Callable[..., Any]
    training_args: type[Any]
    vision_dataset: type[Any]
    find_all_linear_names: Callable[[Any], list[str]]
    get_peft_model: Callable[..., Any]
    adam: Callable[..., Any]


class VlmScorer:
    def __init__(  # noqa: PLR0913
        self,
        model: Any,  # noqa: ANN401
        processor: Any,  # noqa: ANN401
        *,
        vlm: Any | None = None,  # noqa: ANN401
        mx: Any | None = None,  # noqa: ANN401
        prompt_utils: Any | None = None,  # noqa: ANN401
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self._model = model
        self._processor = processor
        self._vlm = vlm
        self._mx = mx
        self._prompt_utils = prompt_utils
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
        try:
            return f"mlx-vlm {version('mlx-vlm')}"
        except PackageNotFoundError as error:
            raise ConfigError(
                "mlx-vlm is not installed; install it (for example `uv pip install mlx-vlm`) to run "
                "multimodal proxy evaluation"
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
    try:
        vlm = importlib.import_module("mlx_vlm")
        mx = importlib.import_module("mlx.core")
    except ModuleNotFoundError as error:
        raise ConfigError(
            "mlx-vlm is not installed; install it (for example `uv pip install mlx-vlm`) to tune "
            "a multimodal proxy student"
        ) from error
    try:
        prompt_utils = importlib.import_module("mlx_vlm.prompt_utils")
    except ModuleNotFoundError:
        prompt_utils = getattr(vlm, "prompt_utils", vlm)
    return vlm, mx, prompt_utils


def _load_lora_bundle() -> _LoraBundle | None:
    try:
        optim = importlib.import_module("mlx.optimizers")
    except ImportError:
        return None
    try:
        lora = importlib.import_module("mlx_vlm.lora")
        return _LoraBundle(
            train=lora.train,
            training_args=lora.TrainingArgs,
            vision_dataset=lora.VisionDataset,
            find_all_linear_names=lora.find_all_linear_names,
            get_peft_model=lora.get_peft_model,
            adam=optim.Adam,
        )
    except (ImportError, AttributeError):
        pass
    try:
        sft = importlib.import_module("mlx_vlm.trainer.sft_trainer")
        datasets = importlib.import_module("mlx_vlm.trainer.datasets")
        utils = importlib.import_module("mlx_vlm.trainer.utils")
        return _LoraBundle(
            train=sft.train,
            training_args=sft.TrainingArgs,
            vision_dataset=datasets.VisionDataset,
            find_all_linear_names=utils.find_all_linear_names,
            get_peft_model=utils.get_peft_model,
            adam=optim.Adam,
        )
    except (ImportError, AttributeError):
        pass
    try:
        trainer = importlib.import_module("mlx_vlm.trainer")
        return _LoraBundle(
            train=trainer.train,
            training_args=trainer.TrainingArgs,
            vision_dataset=trainer.VisionDataset,
            find_all_linear_names=trainer.find_all_linear_names,
            get_peft_model=trainer.get_peft_model,
            adam=optim.Adam,
        )
    except (ImportError, AttributeError):
        return None


def _maybe_train(  # noqa: PLR0913
    model: Any,  # noqa: ANN401
    processor: Any,  # noqa: ANN401
    rows: Sequence[Row],
    *,
    mx: Any,  # noqa: ANN401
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
        log.write_text("eval-only: mlx_vlm LoRA trainer is unavailable\n", encoding="utf-8")
        return model, VlmTraining(loss=None, tokens=0)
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
        train_dataset = bundle.vision_dataset(
            dataset_rows,
            _model_config(model),
            processor,
            train_on_completions=True,
        )
        adapter_file = adapters / ADAPTERS
        args_kwargs: dict[str, Any] = {
            "batch_size": min(config.batch_size, len(dataset_rows)),
            "iters": config.iters,
            "steps_per_report": REPORT_EVERY,
            "steps_per_eval": config.iters + 1,
            "steps_per_save": config.iters + 1,
            "max_seq_length": config.max_seq_length,
            "adapter_file": str(adapter_file),
            "grad_checkpoint": True,
        }
        if _accepts_kwarg(bundle.training_args, "learning_rate"):
            args_kwargs["learning_rate"] = config.learning_rate
        training_args = bundle.training_args(**args_kwargs)
        train_kwargs: dict[str, Any] = {
            "model": model,
            "optimizer": optimizer,
            "train_dataset": train_dataset,
            "val_dataset": None,
            "args": training_args,
            "train_on_completions": True,
        }
        if _model_config(model).get("model_type") in _GEMMA4_MODEL_TYPES:
            train_kwargs["loss_fn"] = _make_gemma4_loss_fn(mx, importlib.import_module("mlx.nn"))
        saved_calls = _snapshot_layer_calls(model)
        try:
            with (
                _patch_list_collation(bundle.train),
                log.open("w", encoding="utf-8") as written,
            ):
                stream = _TrainingLog(written, on_step)
                with redirect_stdout(stream):
                    outcome = bundle.train(**train_kwargs)
                stream.flush()
        finally:
            for layer_cls, original_call in saved_calls:
                layer_cls.__call__ = original_call
    loss, tokens = stream.loss, stream.tokens
    if loss is None and isinstance(outcome, tuple) and len(outcome) == 2:  # noqa: PLR2004
        raw_loss, raw_tokens = outcome
        loss = None if raw_loss is None else float(raw_loss)
        tokens = int(raw_tokens)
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
                        target.write_bytes(bytes(item))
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
        return dict(config)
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
            return {int(token) for token in candidate}
    return set()


def _prepare_messages(messages: Sequence[Message], *, num_images: int) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for message in messages:
        item = dict(message)
        content = item.get("content")
        if num_images == 0 and isinstance(content, list):
            kept = [
                part
                for part in content
                if not (isinstance(part, Mapping) and part.get("type") in _IMAGE_PART_TYPES)
            ]
            if all(isinstance(part, Mapping) and part.get("type") == "text" for part in kept):
                item["content"] = "\n".join(str(part.get("text", "")) for part in kept)
            else:
                item["content"] = kept
        prepared.append(item)
    return prepared


def _prepare_model_inputs(
    vlm: Any,  # noqa: ANN401
    processor: Any,  # noqa: ANN401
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
    if isinstance(result, tuple) and result:
        return str(result[0])
    return str(result)


def _flat_ids(array: Any) -> list[int]:  # noqa: ANN401
    raw = array.tolist() if hasattr(array, "tolist") else list(array)
    if raw and isinstance(raw[0], list):
        return [int(token) for token in raw[0]]
    return [int(token) for token in raw]


def _ensure_2d(array: Any) -> Any:  # noqa: ANN401
    return array[None] if getattr(array, "ndim", 2) == 1 else array


def _normalize_gemma4_pixels(pixel_values: Any) -> Any:  # noqa: ANN401
    if isinstance(pixel_values, list):
        return [
            pv.reshape(-1, *pv.shape[-3:]) if getattr(pv, "ndim", 0) == 5 else pv  # noqa: PLR2004
            for pv in pixel_values
        ]
    if getattr(pixel_values, "ndim", 0) == 5:  # noqa: PLR2004
        return pixel_values.reshape(-1, *pixel_values.shape[-3:])
    return pixel_values


def _make_gemma4_loss_fn(mx: Any, nn: Any) -> Callable[..., Any]:  # noqa: ANN401
    """Gemma-4-safe SFT loss overriding mlx-vlm's 2D mask and unaligned mm_token_type_ids."""

    def _loss_fn(
        model: Any,  # noqa: ANN401
        batch: Mapping[str, Any],
        *,
        train_on_completions: bool = False,
        assistant_id: int = 77091,
    ) -> Any:  # noqa: ANN401
        del assistant_id
        input_ids = batch["input_ids"][:, :-1]
        attention_mask = batch["attention_mask"][:, :-1]
        labels = batch["input_ids"][:, 1:]
        pixel_values = _normalize_gemma4_pixels(batch["pixel_values"])
        seq_len = int(input_ids.shape[1])
        kwargs: dict[str, Any] = {}
        for key, value in batch.items():
            if key in {"input_ids", "pixel_values", "attention_mask", "completion_mask"}:
                continue
            if key in _SEQ_EXTRA_KEYS and value is not None:
                arr = _ensure_2d(value)
                cur_len = int(arr.shape[1])
                if cur_len < seq_len:
                    arr = mx.pad(arr, ((0, 0), (0, seq_len - cur_len)))
                elif cur_len > seq_len:
                    arr = arr[:, :seq_len]
                kwargs[key] = arr
            else:
                kwargs[key] = value
        outputs = model(input_ids, pixel_values, None, **kwargs)
        logits = (outputs.logits if hasattr(outputs, "logits") else outputs).astype(mx.float32)
        if int(logits.shape[1]) < seq_len:
            pad_len = seq_len - int(logits.shape[1])
            logits = mx.pad(logits, ((0, 0), (0, pad_len), (0, 0)), constant_values=-100)
        elif int(logits.shape[1]) > seq_len:
            logits = logits[:, -seq_len:, :]
        lengths = mx.minimum(mx.sum(attention_mask, axis=1), seq_len)
        loss_mask = mx.arange(seq_len)[None, :] < lengths[:, None]
        if train_on_completions and "completion_mask" in batch:
            loss_mask = loss_mask * batch["completion_mask"][:, 1:]
        ce = nn.losses.cross_entropy(logits, labels)
        return (ce * loss_mask).sum() / mx.maximum(loss_mask.sum(), 1)

    return _loss_fn


def _snapshot_layer_calls(model: object) -> list[tuple[type[Any], Any]]:
    saved: list[tuple[type[Any], Any]] = []
    children = getattr(model, "children", None)
    if callable(children):
        mapping = children()
        if isinstance(mapping, Mapping):
            for child in mapping.values():
                layers = getattr(child, "layers", None)
                if layers:
                    layer_cls = type(layers[0])
                    saved.append((layer_cls, layer_cls.__call__))
    return saved


def _accepts_kwarg(target: Callable[..., object], name: str) -> bool:
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return True
    return name in params or any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())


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
def _patch_list_collation(train_fn: Callable[..., Any]) -> Generator[None]:
    """Allow mlx-vlm's _collate_arrays to pass through multi-image pixel_values lists."""
    module = inspect.getmodule(train_fn)
    original = getattr(module, _COLLATE_ATTR, None) if module is not None else None
    if module is None or not callable(original):
        yield
        return

    def _safe_collate(values: Sequence[Any]) -> Any:  # noqa: ANN401
        if any(isinstance(item, list) for item in values):
            return [
                elem
                for item in values
                if item is not None
                for elem in (item if isinstance(item, list) else [item])
            ]
        return original(values)

    setattr(module, _COLLATE_ATTR, _safe_collate)
    try:
        yield
    finally:
        setattr(module, _COLLATE_ATTR, original)


class _TrainingLog:
    def __init__(self, target: TextIO, on_step: Callable[[int], None] | None) -> None:
        self._target = target
        self._on_step = on_step
        self._buffer = ""
        self._pending_step: int | None = None
        self.loss: float | None = None
        self.tokens = 0

    def write(self, text: str) -> int:
        written = self._target.write(text)
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._parse(line)
        return written

    def flush(self) -> None:
        if self._buffer:
            self._parse(self._buffer)
            self._buffer = ""
        self._emit_pending()
        self._target.flush()

    def _emit_pending(self) -> None:
        if self._pending_step is None:
            return
        step = self._pending_step
        self._pending_step = None
        if self._on_step is not None:
            self._on_step(step)

    def _parse(self, line: str) -> None:
        cleaned = _ANSI.sub("", line)
        if (match := _REPORT.search(cleaned)) is not None:
            self._emit_pending()
            step = int(match.group(1))
            self.loss = float(match.group(2))
            self.tokens = int(match.group(3))
            if self._on_step is not None:
                self._on_step(step)
            return
        if (header := _VLM_ITER.search(cleaned)) is not None:
            self._emit_pending()
            self._pending_step = int(header.group(1))
            return
        if self._pending_step is None:
            return
        if (loss_match := _VLM_LOSS.search(cleaned)) is not None:
            self.loss = float(loss_match.group(1))
        if (tokens_match := _VLM_TOKENS.search(cleaned)) is not None:
            self.tokens = int(tokens_match.group(1).replace(",", ""))
            self._emit_pending()
