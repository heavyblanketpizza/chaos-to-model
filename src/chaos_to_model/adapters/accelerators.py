import importlib.metadata

_INSTALL = "`uv sync --extra cuda` on a GPU, `--extra cpu` without one"


def cuda_device() -> str | None:
    import torch  # noqa: PLC0415

    return str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else None


def mlx_backend() -> tuple[bool, str]:
    try:
        import mlx.core as mx  # noqa: PLC0415
    except ModuleNotFoundError as error:
        return False, f"MLX is not installed ({error}); {_INSTALL}"
    except ImportError as error:
        return False, f"MLX failed to initialize its backend ({error}); {_INSTALL}"
    try:
        device = mx.default_device()
    except RuntimeError as error:
        return False, f"MLX has no backend ({error}); {_INSTALL}"
    return True, f"mlx {importlib.metadata.version('mlx')} on {device}"
