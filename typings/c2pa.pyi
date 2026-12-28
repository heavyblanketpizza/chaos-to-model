from types import TracebackType
from typing import BinaryIO, Self

class C2paError(Exception):
    class ManifestNotFound(Exception): ...

class C2paSignerInfo:
    def __init__(
        self,
        *,
        alg: bytes,
        sign_cert: bytes,
        private_key: bytes,
        ta_url: bytes | None = None,
    ) -> None: ...

class Signer:
    @classmethod
    def from_info(cls, info: C2paSignerInfo) -> Signer: ...

class Builder:
    def __init__(self, manifest_json: str) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None: ...
    def sign(
        self,
        signer: Signer,
        format: str,
        source: BinaryIO,
        dest: BinaryIO,
    ) -> bytes: ...

class Reader:
    def __init__(self, format: str, stream: BinaryIO) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None: ...
    def json(self) -> str: ...
