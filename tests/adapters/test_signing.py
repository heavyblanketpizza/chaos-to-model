import stat
import subprocess
import sys
from pathlib import Path

import pytest

from chaos_to_model.adapters.signing import (
    generate_key,
    key_fingerprint,
    public_key_path,
    sign_directory,
    verify_directory,
)
from chaos_to_model.core.digest import is_digest
from chaos_to_model.core.errors import ConfigError, IntegrityError


@pytest.fixture
def key(tmp_path: Path) -> Path:
    private = tmp_path / "keys dir" / "signing-key.pem"
    generate_key(private)
    return private


@pytest.fixture
def export(tmp_path: Path) -> Path:
    directory = tmp_path / "export with spaces"
    (directory / "data").mkdir(parents=True)
    (directory / "data" / "train-00000-of-00001.parquet").write_bytes(b"parquet bytes")
    (directory / "croissant.json").write_text("{}")
    return directory


def test_keygen_writes_a_private_key_only_its_owner_can_read(key: Path) -> None:
    assert stat.S_IMODE(key.stat().st_mode) == 0o600
    assert public_key_path(key) == key.with_suffix(".pub")
    assert public_key_path(key).read_text().startswith("-----BEGIN PUBLIC KEY-----")
    assert is_digest(key_fingerprint(public_key_path(key)))


def test_keygen_refuses_to_overwrite(key: Path) -> None:
    before = key.read_bytes()
    with pytest.raises(ConfigError, match="--force"):
        generate_key(key)
    assert key.read_bytes() == before
    generate_key(key, force=True)
    assert key.read_bytes() != before
    assert stat.S_IMODE(key.stat().st_mode) == 0o600


def test_sign_then_verify(key: Path, export: Path) -> None:
    signature = export / "model.sig"
    sign_directory(export, key, signature)
    verify_directory(export, public_key_path(key), signature)


@pytest.mark.parametrize(
    ("changed", "named"), [("croissant.json", r"croissant\.json"), ("data/extra.parquet", "extra")]
)
def test_a_changed_or_added_file_fails(key: Path, export: Path, changed: str, named: str) -> None:
    sign_directory(export, key, export / "model.sig")
    (export / changed).write_bytes(b"tampered")
    with pytest.raises(IntegrityError, match=named):
        verify_directory(export, public_key_path(key), export / "model.sig")


def test_another_key_fails(key: Path, export: Path, tmp_path: Path) -> None:
    sign_directory(export, key, export / "model.sig")
    other = tmp_path / "other.pem"
    generate_key(other)
    with pytest.raises(IntegrityError):
        verify_directory(export, public_key_path(other), export / "model.sig")


def test_the_stock_verifier_accepts_it(key: Path, export: Path) -> None:
    sign_directory(export, key, export / "model.sig")
    tool = str(Path(sys.executable).parent / "model_signing")
    signature, public = str(export / "model.sig"), str(public_key_path(key))
    command = [tool, "verify", "key", "--signature", signature, "--public_key", public, str(export)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_paths_through_a_symlink_and_a_rename_still_verify(key: Path, export: Path, tmp_path: Path) -> None:
    link = tmp_path / "via-link"
    link.symlink_to(export, target_is_directory=True)
    sign_directory(link, key, link / "model.sig")
    verify_directory(link, public_key_path(key), link / "model.sig")
    renamed = export.rename(tmp_path / "renamed export")
    verify_directory(renamed, public_key_path(key), renamed / "model.sig")
