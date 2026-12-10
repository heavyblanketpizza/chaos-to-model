import functools
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import tiktoken

from chaos_to_model.core.errors import ConfigError

FILE_SHA256: Mapping[str, str] = MappingProxyType(
    {
        "o200k_base": "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
        "cl100k_base": "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    }
)


@dataclass(frozen=True, slots=True)
class Tokenizer:
    name: str
    sha256: str
    encoding: tiktoken.Encoding = field(repr=False, compare=False)

    @property
    def end_of_text(self) -> int:
        return self.encoding.eot_token

    def count(self, text: str) -> int:
        return len(self.encode(text))

    def encode(self, text: str) -> list[int]:
        return self.encoding.encode_ordinary(text)


@functools.cache
def load_tokenizer(name: str) -> Tokenizer:
    if name not in FILE_SHA256:
        raise ConfigError(f"unknown tokenizer {name!r}; supported: {', '.join(FILE_SHA256)}")
    try:
        encoding = tiktoken.get_encoding(name)
    except (OSError, ValueError) as error:
        raise ConfigError(
            f"tokenizer {name!r} is not in tiktoken's cache and could not be fetched "
            f"({type(error).__name__}): connect to the network and export again, and tiktoken fetches it "
            "once and caches it; or set TIKTOKEN_CACHE_DIR to a directory that already holds it"
        ) from None
    return Tokenizer(name=name, sha256=FILE_SHA256[name], encoding=encoding)
