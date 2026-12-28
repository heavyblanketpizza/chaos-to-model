import hashlib
import shutil
import time
import unicodedata
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from importlib.metadata import version
from pathlib import Path
from typing import Any

import duckdb
import lance
import pyarrow as pa
from lance.query import MatchQuery

from chaos_to_model.core.digest import Digest, digest_of
from chaos_to_model.store.tables import quote

INDEX_DIR = "index"
_FORMAT = 1
_SUFFIX = ".lance"
_SCRATCH = "tmp-"
ABANDONED_AFTER_S = 3600.0
_FIELDS = ("chunk_id", "doc_sha256", "chunk_no", "pages", "words")
_SCORE = "_score"
_CURRENT_IDS = "select id from current_chunks"
_CURRENT = "select id, doc_sha256, chunk_no, pages, text from current_chunks order by doc_sha256, chunk_no"


class Cut(StrEnum):
    NGRAMS = "ngrams"
    WORDS = "words"


TOKENIZERS: Mapping[Cut, Mapping[str, Any]] = {
    Cut.NGRAMS: {
        "base_tokenizer": "ngram",
        "min_ngram_length": 2,
        "max_ngram_length": 3,
        "lower_case": True,
        "stem": False,
        "remove_stop_words": False,
        "ascii_folding": True,
    },
    Cut.WORDS: {
        "base_tokenizer": "icu",
        "language": "English",
        "max_token_length": 40,
        "lower_case": True,
        "stem": True,
        "remove_stop_words": True,
        "ascii_folding": True,
    },
}


_SCHEMA = pa.schema(
    [
        pa.field("chunk_id", pa.string(), nullable=False),
        pa.field("doc_sha256", pa.string(), nullable=False),
        pa.field("chunk_no", pa.int32(), nullable=False),
        pa.field("pages", pa.list_(pa.int32()), nullable=False),
        pa.field(Cut.NGRAMS.value, pa.string(), nullable=False),
        pa.field(Cut.WORDS.value, pa.string(), nullable=False),
    ]
)


@dataclass(frozen=True, slots=True)
class Indexed:
    chunk_id: str
    doc_sha256: str
    chunk_no: int
    pages: tuple[int, ...]
    text: str


@dataclass(frozen=True, slots=True)
class Match:
    chunk: Indexed
    score: float


def index_key(chunk_ids: Iterable[str]) -> Digest:
    chunks = hashlib.sha256("\n".join(sorted(chunk_ids)).encode()).hexdigest()
    cuts = {cut.value: options for cut, options in TOKENIZERS.items()}
    return digest_of({"format": _FORMAT, "pylance": version("pylance"), "cuts": cuts, "chunks": chunks})


class ChunkIndex:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._dataset = lance.dataset(str(path))

    @property
    def chunks(self) -> int:
        return self._dataset.count_rows()

    def match(self, cut: Cut, query: str, k: int) -> list[Match]:
        asked = MatchQuery(_nfc(query), cut.value)
        found = self._dataset.to_table(columns=[*_FIELDS, _SCORE], full_text_query=asked, limit=k)
        matches = [Match(_indexed(row), float(row[_SCORE])) for row in found.to_pylist()]
        return sorted(matches, key=lambda match: (-match.score, match.chunk.doc_sha256, match.chunk.chunk_no))

    def get(self, chunk_id: str) -> Indexed | None:
        found = self._dataset.to_table(columns=list(_FIELDS), filter=f"chunk_id = {quote(chunk_id)}")
        return _indexed(found.to_pylist()[0]) if found.num_rows else None


def chunk_index(
    root: Path, connection: duckdb.DuckDBPyConnection, building: Callable[[int], None] | None = None
) -> ChunkIndex | None:
    folder = root / INDEX_DIR
    ids = [chunk_id for (chunk_id,) in connection.execute(_CURRENT_IDS).fetchall()]
    path = folder / f"{index_key(ids)}{_SUFFIX}" if ids else None
    if path is not None and not path.is_dir():
        if building is not None:
            building(len(ids))
        path = build_index(folder, connection.execute(_CURRENT).fetchall())
    _prune(folder, keep=path)
    return None if path is None else ChunkIndex(path)


def build_index(folder: Path, chunks: Sequence[tuple[Any, ...]]) -> Path:
    rows = [
        {
            "chunk_id": chunk_id,
            "doc_sha256": doc,
            "chunk_no": chunk_no,
            "pages": pages,
            Cut.NGRAMS.value: _nfc(text),
            Cut.WORDS.value: _nfc(text),
        }
        for chunk_id, doc, chunk_no, pages, text in chunks
    ]
    path = folder / f"{index_key(row['chunk_id'] for row in rows)}{_SUFFIX}"
    scratch = folder / f"{_SCRATCH}{uuid.uuid4().hex}"
    folder.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=_SCHEMA)
    dataset = lance.write_dataset(table, str(scratch))  # pyright: ignore[reportUnknownMemberType]
    for cut, options in TOKENIZERS.items():
        dataset.create_scalar_index(cut.value, "INVERTED", **options)
    dataset.create_scalar_index("chunk_id", "BTREE")
    try:
        scratch.rename(path)
    except OSError:
        if not path.is_dir():
            raise
        shutil.rmtree(scratch, ignore_errors=True)
    return path


def _prune(folder: Path, keep: Path | None) -> None:
    if not folder.is_dir():
        return
    for entry in folder.iterdir():
        stale = entry.name.endswith(_SUFFIX) and entry != keep
        abandoned = entry.name.startswith(_SCRATCH) and _age(entry) > ABANDONED_AFTER_S
        if entry.is_dir() and (stale or abandoned):
            shutil.rmtree(entry, ignore_errors=True)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _age(path: Path) -> float:
    try:
        return time.time() - path.stat().st_mtime
    except OSError:
        return 0.0


def _indexed(row: dict[str, Any]) -> Indexed:
    return Indexed(
        chunk_id=row["chunk_id"],
        doc_sha256=row["doc_sha256"],
        chunk_no=row["chunk_no"],
        pages=tuple(row["pages"]),
        text=row[Cut.WORDS.value],
    )
