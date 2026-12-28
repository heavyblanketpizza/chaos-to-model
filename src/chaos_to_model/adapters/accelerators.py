import importlib.metadata

from chaos_to_model.core.errors import ConfigError

_INSTALL = "`uv sync --frozen --extra cuda` on a GPU, `--extra cpu` without one"


def cuda_device() -> str | None:
    import torch  # noqa: PLC0415

    return str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else None


def mlx_backend() -> tuple[bool, str]:
    try:
        import mlx.core as mx  # noqa: PLC0415
    except ModuleNotFoundError as error:
        return False, f"MLX is not installed ({error}); {_INSTALL}"
    except (ImportError, OSError) as error:
        return False, f"MLX failed to initialize its backend ({error}); {_INSTALL}"
    try:
        device = mx.default_device()
    except (RuntimeError, OSError) as error:
        return False, f"MLX has no backend ({error}); {_INSTALL}"
    try:
        ver = importlib.metadata.version("mlx")
    except importlib.metadata.PackageNotFoundError:
        ver = "unknown"
    return True, f"mlx {ver} on {device}"


def require_mlx(what: str = "MLX") -> None:
    ok, detail = mlx_backend()
    if not ok:
        raise ConfigError(f"{what} needs a working MLX backend: {detail}")
