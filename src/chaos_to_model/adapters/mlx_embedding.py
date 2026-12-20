# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import importlib
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

from chaos_to_model.adapters.accelerators import require_mlx
from chaos_to_model.adapters.embedding_server import Embedding
from chaos_to_model.core.errors import ConfigError

MAX_TOKENS = 8192
END = "<|endoftext|>"
_DEFAULT_ALLOW_PATTERNS = (
    "*.json",
    "model*.safetensors",
    "*.py",
    "tokenizer.model",
    "*.tiktoken",
    "tiktoken.model",
    "*.txt",
    "*.jsonl",
    "*.jinja",
)
_INSTALL = "`uv sync --frozen --extra cuda` on a GPU, or `--extra cpu` without one"


def _import_runtime() -> tuple[Any, Any]:
    require_mlx("the embedding model")
    try:
        mx = importlib.import_module("mlx.core")
        mlx_lm = importlib.import_module("mlx_lm")
    except (ImportError, OSError) as error:
        raise ConfigError(f"the embedding model needs MLX and mlx-lm ({error}); run {_INSTALL}") from error
    return mx, mlx_lm.load


class LastTokenEmbedder:
    def __init__(self, path: Path) -> None:
        mx, load = _import_runtime()
        self._mx: Any = mx
        loaded = load(str(path))
        self._model: Any = loaded[0]
        self._tokenizer: Any = loaded[1]
        end = self._tokenizer.convert_tokens_to_ids(END)
        if not isinstance(end, int) or end == self._tokenizer.unk_token_id:
            raise ConfigError(f"{path} is not a Qwen3-Embedding snapshot: its tokenizer has no {END}")
        self._end: int = end
        self.revision = path.name

    def tokens(self, text: str) -> list[int]:
        ids = [int(token) for token in self._tokenizer.encode(text)][: MAX_TOKENS - 1]
        if not ids or ids[-1] != self._end:
            ids.append(self._end)
        return ids

    def __call__(self, text: str) -> Embedding:
        mx = self._mx
        ids = self.tokens(text)
        last = self._model.model(mx.array([ids]))[0, -1].astype(mx.float32)
        vector = last / mx.linalg.norm(last)
        mx.eval(vector)
        return Embedding(vector=vector.tolist(), tokens=len(ids))


def load_embedder(model: str, revision: str | None) -> LastTokenEmbedder:
    require_mlx("the embedding model")
    return LastTokenEmbedder(hub_snapshot(model, revision, what="the embedding model"))


def hub_snapshot(model: str, revision: str | None, *, what: str) -> Path:
    try:
        try:
            path = snapshot_download(
                model, revision=revision, allow_patterns=list(_DEFAULT_ALLOW_PATTERNS), local_files_only=True
            )
        except LocalEntryNotFoundError:
            path = snapshot_download(model, revision=revision, allow_patterns=list(_DEFAULT_ALLOW_PATTERNS))
    except (HfHubHTTPError, OSError) as error:
        raise ConfigError(f"cannot get {what} {model!r} from the Hugging Face Hub: {error}") from None
    return Path(path)
