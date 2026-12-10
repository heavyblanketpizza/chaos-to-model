import inspect
import os
import subprocess
import sys
from pathlib import Path
from typing import get_args

import pytest
import tiktoken
from tiktoken_ext.openai_public import ENCODING_CONSTRUCTORS

from chaos_to_model.adapters.tokens import FILE_SHA256, load_tokenizer
from chaos_to_model.config import TokenizerName
from chaos_to_model.core.errors import ConfigError


def test_counts_are_ordinary_and_deterministic() -> None:
    tokenizer = load_tokenizer("o200k_base")
    assert tokenizer.count("hello world") == 2
    spelled = tokenizer.count("<|endoftext|>")
    assert spelled > 1
    assert tokenizer.count("<|endoftext|>") == spelled
    assert tokenizer.count("한국어 문장입니다.") == load_tokenizer("o200k_base").count("한국어 문장입니다.")


def test_a_tokenizer_is_named_by_the_file_hash_tiktoken_pins() -> None:
    tokenizer = load_tokenizer("o200k_base")
    assert (tokenizer.name, tokenizer.sha256) == ("o200k_base", FILE_SHA256["o200k_base"])
    for name, sha256 in FILE_SHA256.items():
        assert f'expected_hash="{sha256}"' in inspect.getsource(ENCODING_CONSTRUCTORS[name]), name


def test_configured_tokenizers_are_the_known_tiktoken_encodings() -> None:
    configured = set(get_args(TokenizerName.__value__))
    assert configured == set(FILE_SHA256)
    assert configured <= set(tiktoken.list_encoding_names())


def test_an_unknown_encoding_is_a_config_error() -> None:
    with pytest.raises(ConfigError, match="llama3"):
        load_tokenizer("llama3")


def test_a_tokenizer_neither_cached_nor_fetchable_is_a_config_error(tmp_path: Path) -> None:
    script = "from chaos_to_model.adapters.tokens import load_tokenizer; load_tokenizer('o200k_base')"
    offline = os.environ | {
        "TIKTOKEN_CACHE_DIR": str(tmp_path),
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "HTTP_PROXY": "http://127.0.0.1:9",
        "NO_PROXY": "",
    }
    result = subprocess.run(
        [sys.executable, "-c", script], env=offline, capture_output=True, text=True, check=False
    )
    assert result.returncode != 0
    assert "ConfigError" in result.stderr
    assert "connect to the network and export again" in result.stderr
    assert "TIKTOKEN_CACHE_DIR" in result.stderr
