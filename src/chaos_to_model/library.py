import re
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import duckdb

from chaos_to_model.core.errors import ConfigError
from chaos_to_model.core.lineage import SourceRef
from chaos_to_model.core.model import Frozen
from chaos_to_model.scripts import script_of
from chaos_to_model.store.fulltext import ChunkIndex, Cut, chunk_index
from chaos_to_model.store.rows import ChunkRow
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect

DEFAULT_K = 10
SNIPPET_CHARS = 160
INDEXING = "index"
_CUT_BY_NGRAMS = "Hangul"
_SHORTEST_RUN = 2
_LEAD_CHARS = 24
_PIECE = {Cut.NGRAMS: 2, Cut.WORDS: 3}
_WORD = re.compile(r"\w+")
_ELLIPSIS = "…"
_NAMES = (
    "select d.doc, m.title, c.path from (select unnest(?) as doc) d "
    "left join document_metadata m on m.doc_sha256 = d.doc "
    "left join document_capture c on c.doc_sha256 = d.doc"
)

type OnProgress = Callable[[str, int, int], None]


class Hit(Frozen):
    rank: int
    chunk_id: str
    score: float
    snippet: str
    doc_sha256: str
    document: str
    pages: tuple[int, ...]


class SearchResult(Frozen):
    query: str
    cut: Cut
    chunks: int
    hits: tuple[Hit, ...]
    nothing: str | None


class Passage(Frozen):
    chunk_id: str
    doc_sha256: str
    document: str
    chunk_no: int
    pages: tuple[int, ...]
    text: str
    sources: tuple[SourceRef, ...]


def cut_for(query: str) -> Cut:
    return Cut.NGRAMS if any(script_of(char) == _CUT_BY_NGRAMS for char in query) else Cut.WORDS


def snippet(text: str, query: str, cut: Cut, width: int = SNIPPET_CHARS) -> str:
    flat = " ".join(text.split())
    if len(flat) <= width:
        return flat
    densest = _densest(_folded(flat), _pieces(query, cut), width)
    start = _word_start(flat, max(densest - _LEAD_CHARS, 0), densest)
    end = min(densest + width, len(flat))
    if end < len(flat) and (space := flat.rfind(" ", start, end)) > start:
        end = space
    return (_ELLIPSIS if start else "") + flat[start:end] + (_ELLIPSIS if end < len(flat) else "")


def _folded(text: str) -> str:
    return "".join(lower if len(lower := char.lower()) == 1 else char for char in text)


def _pieces(query: str, cut: Cut) -> frozenset[str]:
    size = _PIECE[cut]
    words = _WORD.findall(_folded(query))
    return frozenset(word[at : at + size] for word in words for at in range(max(len(word) - size, 0) + 1))


def _densest(folded: str, pieces: frozenset[str], width: int) -> int:
    sizes = sorted({len(piece) for piece in pieces})
    found = [
        (at, folded[at : at + size])
        for at in range(len(folded))
        for size in sizes
        if folded[at : at + size] in pieces
    ]
    held: Counter[str] = Counter()
    most, start, left = 0, 0, 0
    for at, piece in found:
        held[piece] += 1
        while at - found[left][0] >= width:
            dropped = found[left][1]
            held[dropped] -= 1
            if not held[dropped]:
                del held[dropped]
            left += 1
        if len(held) > most:
            most, start = len(held), found[left][0]
    return start


def _word_start(flat: str, earliest: int, match: int) -> int:
    if earliest == 0:
        return 0
    space = flat.find(" ", earliest, match)
    return earliest if space < 0 else space + 1


class Library:
    def __init__(self, root: Path, on_progress: OnProgress | None = None) -> None:
        self._root = root
        self._tables = TableStore(root)
        self._on_progress = on_progress

    def search(self, query: str, k: int = DEFAULT_K) -> SearchResult:
        if k < 1:
            raise ConfigError(f"a search returns at least one chunk, got k = {k}")
        query = " ".join(query.split())
        cut = cut_for(query)
        connection = connect(self._tables)
        index = self._index(connection)
        matches = [] if index is None else index.match(cut, query, k)
        names = _names(connection, sorted({match.chunk.doc_sha256 for match in matches}))
        hits = tuple(
            Hit(
                rank=rank,
                chunk_id=match.chunk.chunk_id,
                score=match.score,
                snippet=snippet(match.chunk.text, query, cut),
                doc_sha256=match.chunk.doc_sha256,
                document=names[match.chunk.doc_sha256],
                pages=match.chunk.pages,
            )
            for rank, match in enumerate(matches, start=1)
        )
        chunks = 0 if index is None else index.chunks
        nothing = None if hits else _nothing(query, cut, chunks)
        return SearchResult(query=query, cut=cut, chunks=chunks, hits=hits, nothing=nothing)

    def open(self, chunk_id: str) -> Passage:
        connection = connect(self._tables)
        index = self._index(connection)
        found = None if index is None else index.get(chunk_id)
        if found is None:
            raise ConfigError(f"no chunk in the library has id {chunk_id}")
        row = self._tables.row("chunks", ChunkRow, found.doc_sha256, found.chunk_id)
        return Passage(
            chunk_id=row.id,
            doc_sha256=row.doc_sha256,
            document=_names(connection, [row.doc_sha256])[row.doc_sha256],
            chunk_no=row.chunk_no,
            pages=row.pages,
            text=row.text,
            sources=row.lineage.sources,
        )

    def refresh(self) -> int:
        index = self._index(connect(self._tables))
        return 0 if index is None else index.chunks

    def _index(self, connection: duckdb.DuckDBPyConnection) -> ChunkIndex | None:
        report = self._on_progress
        if report is None:
            return chunk_index(self._root, connection)
        building: list[int] = []

        def started(chunks: int) -> None:
            building.append(chunks)
            report(INDEXING, 0, chunks)

        index = chunk_index(self._root, connection, started)
        for chunks in building:
            report(INDEXING, chunks, chunks)
        return index


def _names(connection: duckdb.DuckDBPyConnection, docs: Sequence[str]) -> dict[str, str]:
    if not docs:
        return {}
    found = connection.execute(_NAMES, [list(docs)]).fetchall()
    return {doc: title or (Path(path).name if path else doc[:12]) for doc, title, path in found}


def _nothing(query: str, cut: Cut, chunks: int) -> str:
    if not chunks:
        return "The library holds no chunks yet, so nothing can match."
    if not query:
        return "The query is empty, so nothing can match."
    if cut is Cut.NGRAMS and len(query) < _SHORTEST_RUN:
        return f"A query with Hangul is matched by runs of two and three characters, and {query!r} is one."
    return f"Nothing in the library's {chunks:,} chunks matches {query!r}."
