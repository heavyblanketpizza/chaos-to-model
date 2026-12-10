from collections.abc import Mapping

from chaos_to_model.core.digest import Digest, JSONValue, digest_of
from chaos_to_model.core.model import Frozen


def computation_key(
    op: str,
    op_version: int,
    config: Frozen | None,
    inputs: Mapping[str, JSONValue],
    fingerprint: Mapping[str, str],
) -> Digest:
    return digest_of(
        {
            "op": op,
            "op_version": op_version,
            "config": None if config is None else digest_of(config),
            "inputs": dict(inputs),
            "fingerprint": dict(fingerprint),
        }
    )
