# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from chaos_to_model.core.errors import ConfigError, IntegrityError

if TYPE_CHECKING:
    import model_signing

_PRIVATE_MODE = 0o600
_DIRECTORY_MODE = 0o700


def public_key_path(private_key: Path) -> Path:
    return private_key.with_suffix(".pub")


def generate_key(private_key: Path, *, force: bool = False) -> Path:
    if private_key.exists() and not force:
        raise ConfigError(f"a signing key already exists at {private_key}; pass --force to replace it")
    private_key.parent.mkdir(mode=_DIRECTORY_MODE, parents=True, exist_ok=True)
    key = ec.generate_private_key(ec.SECP256R1())
    pem = key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    staging = private_key.with_name(f".{private_key.name}.tmp")
    with os.fdopen(os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, _PRIVATE_MODE), "wb") as stream:
        stream.write(pem)
    staging.replace(private_key)
    public = public_key_path(private_key)
    public.write_bytes(
        key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )
    return public


def key_fingerprint(public_key: Path) -> str:
    key = serialization.load_pem_public_key(public_key.read_bytes())
    der = key.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return hashlib.sha256(der).hexdigest()


def sign_directory(directory: Path, private_key: Path, signature: Path) -> None:
    import model_signing  # noqa: PLC0415

    directory, signature = directory.resolve(), signature.resolve()
    signing = model_signing.signing.Config().use_elliptic_key_signer(private_key=private_key)
    signing.set_hashing_config(_hashing(signature)).sign(directory, signature)


def verify_directory(directory: Path, public_key: Path, signature: Path) -> None:
    import model_signing  # noqa: PLC0415

    directory, signature = directory.resolve(), signature.resolve()
    verifying = model_signing.verifying.Config().use_elliptic_key_verifier(public_key=public_key)
    try:
        verifying.set_hashing_config(_hashing(signature)).verify(directory, signature)
    except ValueError as error:
        raise IntegrityError(str(error)) from error


def _hashing(signature: Path) -> "model_signing.hashing.Config":
    import model_signing  # noqa: PLC0415

    return model_signing.hashing.Config().set_ignored_paths(paths=[signature], ignore_git_paths=True)
