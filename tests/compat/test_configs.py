import json
import shutil
import tomllib
from pathlib import Path

import pytest

from chaos_to_model.config import default_config_toml, load_config

CONFIGS = Path(__file__).parent / "configs"
DEFAULTS = sorted(CONFIGS.glob("*.toml"))


def test_every_distinct_default_since_phase_one_is_kept_once() -> None:
    assert len(DEFAULTS) >= 12
    assert DEFAULTS[0].name == "01-2026-10-08-f37b4ba.toml", "phase 1's first default"
    parsed = {json.dumps(tomllib.loads(path.read_bytes().decode()), sort_keys=True) for path in DEFAULTS}
    assert len(parsed) == len(DEFAULTS), "two snapshots load the same settings"


@pytest.mark.parametrize("default", DEFAULTS, ids=lambda path: path.stem)
def test_an_older_default_loads_unedited(default: Path, tmp_path: Path) -> None:
    config = tmp_path / "c2m.toml"
    shutil.copyfile(default, config)
    load_config(config)


def test_the_current_default_is_kept_too(tmp_path: Path) -> None:
    snapshots = {path.read_text(encoding="utf-8") for path in DEFAULTS}
    darwin = default_config_toml("darwin")
    linux = default_config_toml("linux")
    assert darwin in snapshots
    assert linux.replace("[sandbox]\nenabled = false", "[sandbox]\nenabled = true ", 1) == darwin
    linux_path = tmp_path / "c2m.toml"
    linux_path.write_text(linux, encoding="utf-8")
    assert load_config(linux_path, platform="linux").sandbox.enabled is False
