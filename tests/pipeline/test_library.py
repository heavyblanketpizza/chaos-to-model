from pathlib import Path
from typing import NamedTuple

import pytest

from chaos_to_model.config import ComposeConfig
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.core.lineage import BBox
from chaos_to_model.library import INDEXING, Hit, Library
from chaos_to_model.stages.compose import ComposeStage
from chaos_to_model.store.fulltext import INDEX_DIR, Cut, index_key
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from chaos_to_model.workspace import Workspace
from tests.curation import Seed, native, paginated, reparse, seed_workspace
from tests.library import ANTHRACNOSE, APPLES, composed, scanned, shelved, trilingual
from tests.pipeline.helpers import inline, new_workspace, run


@pytest.fixture(scope="module")
def shelves(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, str]]:
    root = tmp_path_factory.mktemp("shelves")
    return root, trilingual(root)


def first(root: Path, query: str) -> Hit:
    return Library(root).search(query).hits[0]


def indexes(root: Path) -> list[str]:
    return sorted(entry.name for entry in (root / INDEX_DIR).iterdir())


_LANGUAGES = (
    "select c.chunk_no, l.language from current_chunks c "
    "join current_languages l on l.chunk_id = c.id where c.doc_sha256 = ? order by 1"
)


def current(root: Path) -> str:
    ids = connect(TableStore(root)).execute("select id from current_chunks").fetchall()
    return f"{index_key(chunk_id for (chunk_id,) in ids)}.lance"


class Wanted(NamedTuple):
    query: str
    name: str
    title: str
    page: int
    cut: Cut
    held: str


@pytest.mark.parametrize(
    "wanted",
    [
        Wanted(
            "탄저병이 발생하는 시기",
            "apples.pdf",
            "사과 재배 길잡이",
            2,
            Cut.NGRAMS,
            "탄저병은 6월 하순부터 발생",
        ),
        Wanted("농가", "apples.pdf", "사과 재배 길잡이", 2, Cut.NGRAMS, "농가에서는"),
        Wanted(
            "Who kept ledgers by the type case?", "presses.pdf", "On Presses", 2, Cut.WORDS, "kept a ledger"
        ),
        Wanted(
            "Où les villageois apportaient-ils le blé ?",
            "mills.pdf",
            "Les Moulins de la vallée",
            2,
            Cut.WORDS,
            "blé",
        ),
        Wanted("meunier", "mills.pdf", "Les Moulins de la vallée", 1, Cut.WORDS, "Le meunier ouvrait"),
    ],
    ids=["korean question", "korean word", "english question", "french question", "french word"],
)
def test_a_search_returns_the_chunk_with_its_document_and_page(
    shelves: tuple[Path, dict[str, str]], wanted: Wanted
) -> None:
    root, names = shelves
    result = Library(root).search(wanted.query)
    best = result.hits[0]
    assert (result.cut, result.chunks, result.nothing) == (wanted.cut, 7, None)
    assert (best.rank, best.doc_sha256, best.pages) == (1, names[wanted.name], (wanted.page,))
    assert (best.document, wanted.held in best.snippet) == (wanted.title, True)
    assert [hit.score for hit in result.hits] == sorted((hit.score for hit in result.hits), reverse=True)


def test_k_bounds_the_hits_and_must_be_positive(shelves: tuple[Path, dict[str, str]]) -> None:
    root, _ = shelves
    assert len(Library(root).search("사과 과실 농가", k=2).hits) == 2
    with pytest.raises(ConfigError, match="at least one"):
        Library(root).search("사과", k=0)


def test_a_search_says_plainly_when_nothing_matches(shelves: tuple[Path, dict[str, str]]) -> None:
    root, _ = shelves
    nothing = Library(root).search("zebras quagga")
    assert (nothing.hits, nothing.cut) == ((), Cut.WORDS)
    assert nothing.nothing == "Nothing in the library's 7 chunks matches 'zebras quagga'."
    only_function_words = Library(root).search("les dans leur")
    assert only_function_words.nothing == "Nothing in the library's 7 chunks matches 'les dans leur'."
    too_short = Library(root).search(" 물 ")
    assert (too_short.hits, too_short.cut) == ((), Cut.NGRAMS)
    assert too_short.nothing == (
        "A query with Hangul is matched by runs of two and three characters, and '물' is one."
    )
    assert Library(root).search(" \n ").nothing == "The query is empty, so nothing can match."


def test_an_empty_library_says_so(tmp_path: Path) -> None:
    root = new_workspace(tmp_path)
    result = Library(root).search("anything")
    assert (result.hits, result.chunks) == ((), 0)
    assert result.nothing == "The library holds no chunks yet, so nothing can match."
    assert not (root / INDEX_DIR).exists()
    with pytest.raises(ConfigError, match="no chunk in the library has id"):
        Library(root).open("f" * 64)


def test_open_returns_the_text_with_its_document_pages_and_boxes(
    shelves: tuple[Path, dict[str, str]],
) -> None:
    root, names = shelves
    hit = first(root, "탄저병")
    passage = Library(root).open(hit.chunk_id)
    assert (passage.chunk_id, passage.doc_sha256, passage.document) == (
        hit.chunk_id,
        names["apples.pdf"],
        "사과 재배 길잡이",
    )
    assert (passage.chunk_no, passage.pages) == (1, (2,))
    assert passage.text == f"병해충\n\n{ANTHRACNOSE} 농가에서는 비가 오기 전에 약제를 뿌려 예방한다."
    assert [(source.doc_sha256, source.page, source.bbox_precision) for source in passage.sources] == [
        (names["apples.pdf"], 2, "element"),
        (names["apples.pdf"], 2, "element"),
    ]
    assert passage.sources[0].bbox == BBox(l=72.0, t=72.0, r=523.0, b=86.0)


def test_open_of_a_document_without_pages_has_no_page_and_no_box(tmp_path: Path) -> None:
    names = seed_workspace(tmp_path, {"note.md": Seed(native(("h1", "Notes"), "Zebras graze at dawn."))})
    run(tmp_path, inline(ComposeStage(ComposeConfig())))
    hit = first(tmp_path, "zebra")
    passage = Library(tmp_path).open(hit.chunk_id)
    assert (hit.pages, hit.document, passage.pages) == ((), names["note.md"][:12], ())
    assert [(source.page, source.bbox) for source in passage.sources] == [(None, None), (None, None)]


def test_open_refuses_an_id_the_library_does_not_hold(shelves: tuple[Path, dict[str, str]]) -> None:
    root, _ = shelves
    with pytest.raises(ConfigError, match="no chunk in the library has id abc"):
        Library(root).open("abc")


def test_a_chunk_in_no_settled_language_is_found_by_either_cut(tmp_path: Path) -> None:
    seeds = {
        "table.pdf": scanned(paginated([("h1", "부록"), "표 3 참조"], [("h1", "Annex"), "Fig. 7, cf. Zeta"])),
        "apples.pdf": scanned(APPLES),
    }
    names = shelved(tmp_path, seeds)
    labels = dict(connect(TableStore(tmp_path)).execute(_LANGUAGES, [names["table.pdf"]]).fetchall())
    assert labels == {0: "und", 1: "und"}
    korean, latin = first(tmp_path, "부록 표"), first(tmp_path, "zeta")
    assert (korean.doc_sha256, korean.pages) == (names["table.pdf"], (1,))
    assert (latin.doc_sha256, latin.pages) == (names["table.pdf"], (2,))


def test_chunks_no_language_stage_has_read_are_found_all_the_same(tmp_path: Path) -> None:
    names = seed_workspace(tmp_path, {"apples.pdf": scanned(APPLES)})
    run(tmp_path, inline(ComposeStage(ComposeConfig())))
    labelled = connect(TableStore(tmp_path)).execute("select count(*) from current_languages").fetchone()
    assert labelled == (0,)
    assert first(tmp_path, "탄저병").doc_sha256 == names["apples.pdf"]


def test_the_index_follows_the_chunks_without_being_asked(tmp_path: Path) -> None:
    names = trilingual(tmp_path)
    progress: list[tuple[str, int, int]] = []
    library = Library(tmp_path, lambda stage, done, total: progress.append((stage, done, total)))
    assert library.search("탄저병").hits[0].pages == (2,)
    before = indexes(tmp_path)
    assert before == [current(tmp_path)]
    assert library.search("저장고").hits[0].pages == (3,)
    assert progress == [(INDEXING, 0, 7), (INDEXING, 7, 7)], "one build serves both searches"

    rewritten = paginated([("h1", "배 재배 길잡이"), "검은별무늬병은 봄비가 잦은 해에 잎과 열매에 번진다."])
    reparse(tmp_path, names["apples.pdf"], rewritten, route="standard_force_ocr")
    assert composed(tmp_path).exit_code == 0

    assert indexes(tmp_path) == before, "nothing rebuilds until someone searches or runs"
    found = library.search("검은별무늬병")
    assert (found.chunks, found.hits[0].document, found.hits[0].pages) == (5, "배 재배 길잡이", (1,))
    assert library.search("탄저병 저장고").hits == (), "the chunks that held them are no longer current"
    assert indexes(tmp_path) == [current(tmp_path)] != before
    assert progress[2:] == [(INDEXING, 0, 5), (INDEXING, 5, 5)]


def test_a_deleted_index_is_rebuilt_by_the_next_search(shelves: tuple[Path, dict[str, str]]) -> None:
    root, _ = shelves
    assert first(root, "탄저병").pages == (2,)
    for entry in (root / INDEX_DIR).iterdir():
        entry.rename(root / "moved-away")
    assert first(root, "탄저병").pages == (2,)
    assert indexes(root) == [current(root)]


def test_a_run_and_maintain_leave_the_index_current(tmp_path: Path) -> None:
    names = trilingual(tmp_path)
    assert not (tmp_path / INDEX_DIR).exists()
    workspace = Workspace.open(tmp_path)
    progress: list[tuple[str, int, int]] = []

    def noted(stage: str, done: int, total: int) -> None:
        progress.append((stage, done, total))

    report = workspace.run(until="ingest", on_progress=noted)
    assert report.exit_code == 0
    assert indexes(tmp_path) == [current(tmp_path)]
    assert (INDEXING, 7, 7) in progress

    reparse(tmp_path, names["mills.pdf"], paginated(["Un seul paragraphe."]), route="standard_force_ocr")
    assert composed(tmp_path).exit_code == 0
    stale = indexes(tmp_path)
    workspace.maintain()
    assert indexes(tmp_path) == [current(tmp_path)] != stale
    assert workspace.library().refresh() == 6
