import sys
from collections.abc import Generator
from pathlib import Path

import pytest

from chaos_to_model.adapters.signing import public_key_path
from chaos_to_model.config import SigningConfig, WorkspaceConfig


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        for platform in ("darwin", "linux"):
            if item.get_closest_marker(platform) is not None and sys.platform != platform:
                item.add_marker(pytest.mark.skip(reason=f"needs {platform}"))


@pytest.fixture(autouse=True)
def _no_signing_key_made_at_home() -> Generator[None]:
    key = SigningConfig().path
    pair = (key, public_key_path(key))
    absent = not any(path.exists() for path in pair)
    yield
    assert not (absent and any(path.exists() for path in pair)), f"a test made a signing key at {key}"


@pytest.fixture(autouse=True, scope="session")
def _unconfined_off_macos() -> Generator[None]:
    if sys.platform == "darwin":
        yield
        return
    from chaos_to_model import workspace  # noqa: PLC0415

    configured = workspace.load_config

    def unconfined(path: Path, platform: str = sys.platform) -> WorkspaceConfig:
        config = configured(path, platform)
        return config.model_copy(update={"sandbox": config.sandbox.model_copy(update={"enabled": False})})

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(workspace, "load_config", unconfined)
        yield
