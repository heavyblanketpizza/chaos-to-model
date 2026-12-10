import os
import time
import unicodedata
from collections.abc import Sequence
from pathlib import Path

import pytest

from chaos_to_model.store import fulltext
from chaos_to_model.store.fulltext import (
    ABANDONED_AFTER_S,
    INDEX_DIR,
    ChunkIndex,
    Cut,
    chunk_index,
    index_key,
)
from chaos_to_model.store.rows import ChunkRow, HeadRow, make_object
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from tests import factories
from tests.factories import DOC, NOW, PRODUCER

KOREAN = "탄저병은 6월 하순부터 발생한다. 농가에서는 비가 오기 전에 약제를 뿌린다."
ENGLISH = "The press printed four hundred pamphlets, and its owner kept a ledger."
FRENCH = "Les villageois apportaient leur blé dans les moulins de la vallée."
LATER = "q" * 64


def compose(root: Path, texts: Sequence[str], producer: str = PRODUCER) -> list[str]:
    tables = TableStore(root)
    tables.create_all()
    rows = [
        make_object(
            ChunkRow,
            producer=producer,
            lineage=factories.lineage(),
            doc_sha256=DOC,
            chunk_no=number,
            section_no=0,
            first_block=number,
            last_block=number,
            pages=(number + 1,),
            text=text,
            norm_sha256="n" * 64,
        )
        for number, text in enumerate(texts)
    ]
    tables.insert_if_absent("chunks", rows)
    tables.upsert_heads(
        [HeadRow(entity="composition", key=DOC, producer=producer, run_id="run-1", updated_at=NOW)]
    )
    return [row.id for row in rows]


def opened(root: Path) -> ChunkIndex:
    index = chunk_index(root, connect(TableStore(root)))
    assert index is not None
    return index


def found(index: ChunkIndex, cut: Cut, query: str) -> list[str]:
    return [match.chunk.text for match in index.match(cut, query, 10)]


@pytest.fixture
def three(tmp_path: Path) -> ChunkIndex:
    compose(tmp_path, [KOREAN, ENGLISH, FRENCH])
    return opened(tmp_path)


def test_runs_of_characters_find_a_korean_word_under_its_particle_where_words_do_not(
    three: ChunkIndex,
) -> None:
    assert found(three, Cut.NGRAMS, "탄저병") == [KOREAN]
    assert found(three, Cut.WORDS, "탄저병") == []
    assert found(three, Cut.WORDS, "탄저병은") == [KOREAN]
    assert found(three, Cut.NGRAMS, "농가") == [KOREAN], "a word of two syllables is within the runs' reach"


def test_english_words_are_found_by_their_stems(three: ChunkIndex) -> None:
    assert found(three, Cut.WORDS, "printing") == [ENGLISH]
    assert found(three, Cut.WORDS, "LEDGERS") == [ENGLISH]


def test_the_word_cut_drops_function_words_french_as_well_as_english(three: ChunkIndex) -> None:
    assert found(three, Cut.WORDS, "les dans leur") == []
    assert found(three, Cut.WORDS, "the and of") == []
    assert found(three, Cut.WORDS, "les moulins") == [FRENCH]
    assert FRENCH in found(three, Cut.NGRAMS, "les dans leur"), "runs of characters drop nothing"


def test_text_and_query_meet_composed_however_either_was_typed(tmp_path: Path) -> None:
    decomposed = unicodedata.normalize("NFD", KOREAN)
    compose(tmp_path, [decomposed, "Le château domine la vallée."])
    index = opened(tmp_path)
    assert decomposed != KOREAN
    assert found(index, Cut.NGRAMS, "탄저병") == [KOREAN]
    assert found(index, Cut.NGRAMS, unicodedata.normalize("NFD", "탄저병")) == [KOREAN]
    assert found(index, Cut.WORDS, unicodedata.normalize("NFD", "château")) == [
        "Le château domine la vallée."
    ]


def test_matches_come_best_first_and_equal_scores_in_reading_order(tmp_path: Path) -> None:
    twice = "The press printed pamphlets about the press."
    once = "A press stood in the square."
    compose(tmp_path, [once, twice, twice])
    matches = opened(tmp_path).match(Cut.WORDS, "press", 10)
    assert [match.chunk.chunk_no for match in matches] == [1, 2, 0]
    assert matches[0].score == matches[1].score > matches[2].score


def test_a_match_carries_its_chunk_and_a_chunk_is_fetched_by_id(tmp_path: Path) -> None:
    ids = compose(tmp_path, [KOREAN, ENGLISH])
    index = opened(tmp_path)
    assert index.chunks == 2
    [match] = index.match(Cut.WORDS, "pamphlets", 10)
    assert (match.chunk.chunk_id, match.chunk.doc_sha256, match.chunk.chunk_no) == (ids[1], DOC, 1)
    assert (match.chunk.pages, match.chunk.text) == ((2,), ENGLISH)
    assert index.get(ids[0]) == index.match(Cut.NGRAMS, "탄저병", 10)[0].chunk
    assert index.get("f" * 64) is None


def test_an_index_is_named_by_the_chunks_it_holds(tmp_path: Path) -> None:
    ids = compose(tmp_path, [KOREAN, ENGLISH])
    index = opened(tmp_path)
    assert index.path == tmp_path / INDEX_DIR / f"{index_key(ids)}.lance"
    assert index_key(ids) == index_key(reversed(ids)) != index_key(ids[:1])


def test_the_same_chunks_are_not_indexed_twice(tmp_path: Path) -> None:
    compose(tmp_path, [KOREAN])
    built: list[int] = []
    first = chunk_index(tmp_path, connect(TableStore(tmp_path)), built.append)
    again = chunk_index(tmp_path, connect(TableStore(tmp_path)), built.append)
    assert first is not None
    assert again is not None
    assert (built, first.path) == ([1], again.path)


def test_changed_chunks_get_a_new_index_and_the_old_one_is_removed(tmp_path: Path) -> None:
    compose(tmp_path, [KOREAN])
    before = opened(tmp_path)
    ids = compose(tmp_path, [ENGLISH, FRENCH], producer=LATER)
    after = opened(tmp_path)
    assert after.path == tmp_path / INDEX_DIR / f"{index_key(ids)}.lance"
    assert list((tmp_path / INDEX_DIR).iterdir()) == [after.path] != [before.path]
    assert found(after, Cut.NGRAMS, "탄저병") == []
    assert found(after, Cut.WORDS, "pamphlets") == [ENGLISH]


def test_a_removed_index_is_built_again(tmp_path: Path) -> None:
    compose(tmp_path, [KOREAN])
    first = opened(tmp_path)
    first.path.rename(tmp_path / "elsewhere")
    assert found(opened(tmp_path), Cut.NGRAMS, "탄저병") == [KOREAN]


def test_a_library_without_chunks_has_no_index_and_keeps_none(tmp_path: Path) -> None:
    compose(tmp_path, [KOREAN])
    stale = opened(tmp_path).path
    TableStore(tmp_path).retract_heads([("composition", DOC)])
    assert chunk_index(tmp_path, connect(TableStore(tmp_path))) is None
    assert not stale.exists()


def test_a_builder_that_loses_the_race_keeps_the_winners_index(tmp_path: Path) -> None:
    [chunk_id] = compose(tmp_path, [KOREAN])
    rows = [(chunk_id, DOC, 0, [1], KOREAN)]
    folder = tmp_path / INDEX_DIR
    build = fulltext._build  # pyright: ignore[reportPrivateUsage]
    won = build(folder, rows)
    assert build(folder, rows) == won
    assert list(folder.iterdir()) == [won]
    assert found(ChunkIndex(won), Cut.NGRAMS, "탄저병") == [KOREAN]


def test_a_build_that_cannot_be_put_in_place_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    compose(tmp_path, [KOREAN])

    def refused(_self: Path, _target: Path) -> Path:
        raise OSError("read-only file system")

    monkeypatch.setattr(Path, "rename", refused)
    with pytest.raises(OSError, match="read-only"):
        opened(tmp_path)


def test_only_abandoned_builds_and_stale_indexes_are_cleared(tmp_path: Path) -> None:
    compose(tmp_path, [KOREAN])
    folder = tmp_path / INDEX_DIR
    abandoned, building, stale = folder / "tmp-abandoned", folder / "tmp-building", folder / "stale.lance"
    for made in (abandoned, building, stale):
        made.mkdir(parents=True)
    (folder / "notes.txt").write_text("not ours")
    (folder / "tmp-vanished").symlink_to(folder / "nowhere")
    long_ago = time.time() - 2 * ABANDONED_AFTER_S
    os.utime(abandoned, (long_ago, long_ago))
    index = opened(tmp_path)
    assert sorted(entry.name for entry in folder.iterdir()) == sorted(
        [index.path.name, "notes.txt", "tmp-building", "tmp-vanished"]
    )


def another(_package: str) -> str:
    return "0.0.0"


def test_another_lance_or_other_cuts_make_another_index(monkeypatch: pytest.MonkeyPatch) -> None:
    ids = ["a" * 64, "b" * 64]
    key = index_key(ids)
    monkeypatch.setattr(fulltext, "version", another)
    upgraded = index_key(ids)
    monkeypatch.undo()
    monkeypatch.setattr(fulltext, "TOKENIZERS", {Cut.NGRAMS: {"base_tokenizer": "ngram"}})
    assert len({key, upgraded, index_key(ids)}) == 3
