from collections.abc import Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from typing import ClassVar

import pytest

from chaos_to_model.config import ComposeConfig, WorkspaceConfig
from chaos_to_model.core.digest import Digest
from chaos_to_model.pipeline.runner import RunReport
from chaos_to_model.pipeline.stage import Stage, StageContext
from chaos_to_model.stages.annotate import Composition, CompositionStage
from chaos_to_model.stages.catalog import CatalogStage
from chaos_to_model.stages.cluster import ClusterStage
from chaos_to_model.stages.compose import ComposeStage
from chaos_to_model.stages.language import LanguageStage
from chaos_to_model.stages.pii import PiiStage
from chaos_to_model.stages.quality import QualityStage
from chaos_to_model.stages.sketch import SketchStage
from chaos_to_model.store.rows import (
    HeadRow,
    ObjectRow,
    PageRow,
    SensitivityDecisionRow,
    TableName,
    make_event,
    make_object,
)
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from tests import corpus
from tests.curation import Seed, native, paginated, reparse, seed_workspace
from tests.factories import NOW
from tests.pdfs import make_pdf
from tests.pipeline.helpers import executed, inline, run

BOOK = native(
    ("title", "A Small Book"),
    ("h1", "Chapter One"),
    "Hong Gye-wol was born to a minister's house in the reign of a wise and peaceful king.",
    ("h2", "A Section"),
    "She studied the classics in secret and passed the state examination.",
    ("h1", "Index"),
    "examination, 1",
)
NOTE = native("한국어 문장입니다. 데이터 합성은 문서에서 시작합니다.")
PICTURES = native(("picture", ""), ("furniture", "Running Head"))


@pytest.fixture
def library(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    names = seed_workspace(tmp_path, {"book": Seed(BOOK), "note": Seed(NOTE), "pictures": Seed(PICTURES)})
    return tmp_path, names


def compose(root: Path) -> RunReport:
    return run(root, inline(ComposeStage(ComposeConfig())))


def test_compose_writes_rows_with_lineage_to_elements(library: tuple[Path, dict[str, str]]) -> None:
    root, names = library
    assert executed(compose(root)) == {"compose": 3}
    con = connect(TableStore(root))
    book = names["book"]
    sections = con.execute(
        "select title, kind from current_sections where doc_sha256 = ? order by section_no", [book]
    )
    assert sections.fetchall() == [
        ("A Small Book", "body"),
        ("Chapter One", "body"),
        ("A Section", "body"),
        ("Index", "index"),
    ]
    summary = "select title, blocks, sections, chunks from current_compositions where doc_sha256 = ?"
    assert con.execute(summary, [book]).fetchone() == ("A Small Book", 7, 4, 4)
    orphans = con.execute(
        "select count(*) from (select unnest(element_ids) as element_id from current_blocks) b "
        "where b.element_id not in (select id from current_elements)"
    ).fetchone()
    assert orphans == (0,)
    sources = con.execute("select distinct unnest(lineage.sources).doc_sha256 from current_blocks").fetchall()
    assert {doc for (doc,) in sources} == {names["book"], names["note"]}
    steps = con.execute(
        "select list_transform(lineage.steps, lambda s: s.op)[-1] from current_chunks limit 1"
    )
    assert steps.fetchone() == ("compose",)


SCAN = paginated(["A scanned page about presses."], ["A second page about ink."])


def test_compose_records_each_pages_frame_from_its_parse(tmp_path: Path) -> None:
    names = seed_workspace(
        tmp_path,
        {
            "scan.pdf": Seed(SCAN, media_type="pdf", route="standard_force_ocr", rotations={2: 90}),
            "typed.pdf": Seed(SCAN.replace("presses", "type"), media_type="pdf", route="standard"),
            "book": Seed(BOOK),
        },
    )
    compose(tmp_path)
    con = connect(TableStore(tmp_path))
    frames = dict(con.execute("select doc_sha256, page_frames from current_compositions").fetchall())
    frame = {"width": 595.0, "height": 842.0}
    assert frames[names["scan.pdf"]] == [
        {"page": 1, **frame, "rotation": 0, "render_dpi": 216.0},
        {"page": 2, **frame, "rotation": 90, "render_dpi": 216.0},
    ]
    assert [page["render_dpi"] for page in frames[names["typed.pdf"]]] == [None, None]
    assert frames[names["book"]] == []
    starts = con.execute(
        "select page_starts from current_blocks where doc_sha256 = ? order by block_no", [names["scan.pdf"]]
    ).fetchall()
    assert starts == [([{"page": 1, "start": 0}],), ([{"page": 2, "start": 0}],)]


def test_a_reprofiled_page_recomposes_its_document_with_the_new_frame(tmp_path: Path) -> None:
    names = seed_workspace(
        tmp_path,
        {
            "scan.pdf": Seed(SCAN, media_type="pdf", route="standard_force_ocr"),
            "typed.pdf": Seed(SCAN.replace("presses", "type"), media_type="pdf", route="standard"),
        },
    )
    compose(tmp_path)
    tables = TableStore(tmp_path)
    scan = names["scan.pdf"]
    pages = tables.rows("pages", PageRow, filter=f"doc_sha256 = '{scan}'")
    turned = [
        make_object(
            PageRow,
            producer="9" * 64,
            **page.model_dump(exclude={"id", "producer", "created_at"}) | {"rotation": 180},
        )
        for page in pages
    ]
    tables.insert_if_absent("pages", turned)
    tables.upsert_heads([HeadRow(entity="pages", key=scan, producer="9" * 64, run_id="r", updated_at=NOW)])
    assert executed(compose(tmp_path)) == {"compose": 1}
    found = connect(tables).execute(
        "select page_frames from current_compositions where doc_sha256 = ?", [scan]
    )
    [(frames,)] = found.fetchall()
    assert {frame["rotation"] for frame in frames} == {180}


def test_a_compose_version_bump_recomposes_every_document_once(
    library: tuple[Path, dict[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = library
    compose(root)
    monkeypatch.setattr(ComposeStage, "version", ComposeStage.version + 1)
    assert executed(compose(root)) == {"compose": 3}
    assert executed(compose(root)) == {"compose": 0}


def test_only_markup_nests_headers_under_several_titles(tmp_path: Path) -> None:
    chapters = native(
        ("title", "Chapter One"), "Prose.", ("h1", "A Part"), "More.", ("title", "Index"), "a, 1"
    )
    root = tmp_path / "library"
    pdf = Seed(chapters, media_type="pdf", original=b"%PDF " + chapters.encode())
    names = seed_workspace(root, {"html": Seed(chapters), "pdf": pdf})
    compose(root)
    found = connect(TableStore(root)).execute(
        "select doc_sha256, parent_no from current_sections where title = 'A Part'"
    )
    parents = dict(found.fetchall())
    assert (parents[names["html"]], parents[names["pdf"]]) == (0, None)


def test_picture_only_document_composes_to_zero_blocks(library: tuple[Path, dict[str, str]]) -> None:
    root, names = library
    compose(root)
    summary = connect(TableStore(root)).execute(
        "select chars, blocks, sections, chunks, title from current_compositions where doc_sha256 = ?",
        [names["pictures"]],
    )
    assert summary.fetchone() == (0, 0, 0, 0, None)


class CountBlocks(CompositionStage[ComposeConfig]):
    name: ClassVar[str] = "count_blocks"
    version: ClassVar[int] = 1
    fingerprint_keys: ClassVar[tuple[str, ...]] = ()
    seen: ClassVar[dict[str, int]] = {}

    def __init__(self) -> None:
        super().__init__(ComposeConfig())

    def annotate(
        self, composition: Composition, producer: Digest, ctx: StageContext
    ) -> Mapping[TableName, Sequence[ObjectRow]]:
        del producer, ctx
        CountBlocks.seen[composition.doc_sha256] = len(composition.blocks)
        assert [block.block_no for block in composition.blocks] == list(range(len(composition.blocks)))
        assert len(composition.chunks) == composition.summary.chunks
        assert composition.media_type == "html"
        return {}


def test_composition_stage_reads_each_current_composition_once(
    library: tuple[Path, dict[str, str]],
) -> None:
    root, names = library
    compose(root)
    CountBlocks.seen.clear()
    assert executed(run(root, inline(CountBlocks()))) == {"count_blocks": 3}
    assert CountBlocks.seen == {names["book"]: 7, names["note"]: 1, names["pictures"]: 0}
    heads = connect(TableStore(root)).execute("select count(*) from t_heads where entity = 'count_blocks'")
    assert heads.fetchone() == (3,)
    assert CountBlocks.owns == ("count_blocks",)
    assert executed(run(root, inline(CountBlocks()))) == {"count_blocks": 0}


CONTACT = native("Write to ada@example.org or bob@example.org about the invoice.")
SHORT = native("Hi.")


def annotators() -> list[Stage]:
    config = WorkspaceConfig()
    return [
        inline(LanguageStage(config.language)),
        inline(PiiStage(config.pii)),
        inline(QualityStage()),
        inline(SketchStage(config.sketch)),
    ]


def curate(root: Path) -> RunReport:
    return run(root, inline(ComposeStage(ComposeConfig())), *annotators())


@pytest.fixture
def annotated(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    seeds = {"book": Seed(BOOK), "note": Seed(NOTE), "contact": Seed(CONTACT), "short": Seed(SHORT)}
    names = seed_workspace(tmp_path, seeds)
    assert curate(tmp_path).exit_code == 0
    return tmp_path, names


def test_annotators_cover_every_chunk(annotated: tuple[Path, dict[str, str]]) -> None:
    root, names = annotated
    con = connect(TableStore(root))
    missing_queries = {
        "current_languages": (
            "select count(*) from current_chunks c where not exists "
            "(select 1 from current_languages a where a.chunk_id = c.id)"
        ),
        "current_quality": (
            "select count(*) from current_chunks c where not exists "
            "(select 1 from current_quality a where a.chunk_id = c.id)"
        ),
    }
    for view, query in missing_queries.items():
        assert con.execute(query).fetchone() == (0,), view
    note = con.execute("select language, script from current_languages where doc_sha256 = ?", [names["note"]])
    assert note.fetchall() == [("ko", "Hangul")]
    share = "select language, share from document_languages where doc_sha256 = ?"
    assert con.execute(share, [names["note"]]).fetchone() == ("ko", 1.0)
    sketches = con.execute("select count(*), min(len(signature)) from current_sketches").fetchone()
    assert sketches == (4, 128)


def test_short_chunk_is_und(annotated: tuple[Path, dict[str, str]]) -> None:
    root, names = annotated
    con = connect(TableStore(root))
    languages = "select language from current_languages where doc_sha256 = ?"
    assert con.execute(languages, [names["short"]]).fetchall() == [("und",)]
    shares = "select count(*) from document_languages where doc_sha256 = ?"
    assert con.execute(shares, [names["short"]]).fetchone() == (0,)


def test_pii_findings_and_verdicts(annotated: tuple[Path, dict[str, str]]) -> None:
    root, names = annotated
    con = connect(TableStore(root))
    findings = con.execute(
        'select p.kind, substr(b.text, p.start + 1, p."end" - p.start) from current_pii p '
        "join current_blocks b on b.id = p.block_id order by p.start"
    ).fetchall()
    assert findings == [("email", "ada@example.org"), ("email", "bob@example.org")]
    verdicts = dict(con.execute("select doc_sha256, level from document_sensitivity").fetchall())
    assert verdicts == {
        names["book"]: "public",
        names["note"]: "public",
        names["contact"]: "personal",
        names["short"]: "public",
    }


def test_pii_head_exists_without_findings(annotated: tuple[Path, dict[str, str]]) -> None:
    root, names = annotated
    con = connect(TableStore(root))
    heads = "select count(*) from t_heads where entity = 'pii' and key = ?"
    assert con.execute(heads, [names["book"]]).fetchone() == (1,)
    assert con.execute(
        "select count(*) from current_pii where doc_sha256 = ?", [names["book"]]
    ).fetchone() == (0,)


def test_recomposition_reruns_each_annotator_for_that_document_only(
    annotated: tuple[Path, dict[str, str]],
) -> None:
    root, names = annotated
    reparse(root, names["note"], native("한국어 문장입니다. 데이터 합성은 문서에서 시작합니다. 새 문장."))
    assert executed(curate(root)) == {"compose": 1, "language": 1, "pii": 1, "quality": 1, "sketch": 1}


def test_annotator_version_bump_reruns_that_stage_only(
    annotated: tuple[Path, dict[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = annotated
    monkeypatch.setattr(QualityStage, "version", QualityStage.version + 1)
    assert executed(curate(root)) == {"compose": 0, "language": 0, "pii": 0, "quality": 4, "sketch": 0}
    assert set(executed(curate(root)).values()) == {0}


def test_document_sensitivity_prefers_latest_decision(annotated: tuple[Path, dict[str, str]]) -> None:
    root, names = annotated
    doc = names["contact"]
    tables = TableStore(root)
    for level, when in (("private", NOW), ("public", NOW + timedelta(hours=1))):
        tables.insert_if_absent(
            "sensitivity_decisions",
            [
                make_event(
                    SensitivityDecisionRow,
                    doc_sha256=doc,
                    level=level,
                    decided_by="tester",
                    decided_at=when,
                    note=f"set to {level}",
                )
            ],
        )
    row = connect(tables).execute(
        "select level, decided_by, reason from document_sensitivity where doc_sha256 = ?", [doc]
    )
    assert row.fetchone() == ("public", "tester", "set to public")


PROSE = " ".join(
    f"The printing press number {i} changed how readers met ideas in town {i % 9}." for i in range(60)
)
PRINTED = native(
    ("title", "On Presses"),
    "Copyright © 1900 Old Press. All rights reserved. ISBN 978-3-16-148410-0",
    ("h1", "Chapter One"),
    PROSE,
)


def everything() -> list[Stage]:
    config = WorkspaceConfig()
    return [
        inline(ComposeStage(config.compose)),
        *annotators(),
        inline(CatalogStage(config.catalog)),
        ClusterStage(config.cluster),
    ]


def curated_library(folder: Path) -> tuple[Path, dict[str, str]]:
    epub = corpus.epub(
        folder / "book.epub",
        metadata=(
            '<dc:creator>Ada Lovelace</dc:creator><meta property="tdm:reservation">1</meta>'
            "<dc:identifier>urn:oclc:record:000012345</dc:identifier>"
        ),
    )
    seeds = {
        "book.epub": Seed(PRINTED, media_type="epub", original=epub.read_bytes()),
        "book.html": Seed(PRINTED, media_type="html"),
        "note": Seed(NOTE),
        "contact": Seed(CONTACT),
    }
    names = seed_workspace(folder / "library", seeds)
    assert run(folder / "library", *everything()).exit_code == 0
    return folder / "library", names


@pytest.fixture(scope="module")
def corpus_library(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, str]]:
    return curated_library(tmp_path_factory.mktemp("corpus"))


def test_catalog_reads_embedded_and_text_signals(corpus_library: tuple[Path, dict[str, str]]) -> None:
    root, names = corpus_library
    con = connect(TableStore(root))
    found = con.execute(
        "select title, authors, isbns, signals, opted_out from current_catalog where doc_sha256 = ?",
        [names["book.epub"]],
    ).fetchone()
    assert found is not None
    title, authors, isbns, signals, opted = found
    assert (title, authors, isbns, opted) == ("Fixture Book", ["Ada Lovelace"], ["9783161484100"], True)
    assert {(s["kind"], s["source"]) for s in signals} == {
        ("tdm_reservation", "epub-opf"),
        ("copyright", "text"),
    }
    html = "select title, opted_out from current_catalog where doc_sha256 = ?"
    assert con.execute(html, [names["book.html"]]).fetchone() == ("On Presses", False)
    typed = "select identifiers, aipref from current_catalog where doc_sha256 = ?"
    assert con.execute(typed, [names["book.epub"]]).fetchone() == (
        [{"scheme": "isbn", "value": "9783161484100"}, {"scheme": "oclc", "value": "12345"}],
        {"vocabulary": "draft-ietf-aipref-vocab-08", "train_ai": "n", "ai_use": None, "search": None},
    )


def test_catalog_title_source(tmp_path: Path) -> None:
    seeds = {
        "hancom.pdf": Seed(
            PRINTED, media_type="pdf", original=make_pdf(["Page"], info={"Title": "홍계월전"})
        ),
        "plain.pdf": Seed(PRINTED, media_type="pdf", original=make_pdf(["Page"])),
        "book.html": Seed(PRINTED, media_type="html"),
        "note": Seed(NOTE),
    }
    root = tmp_path / "library"
    names = seed_workspace(root, seeds)
    assert run(root, *everything()).exit_code == 0
    con = connect(TableStore(root))
    titles = "select title, title_source from current_catalog where doc_sha256 = ?"
    rows = {name: con.execute(titles, [doc]).fetchone() for name, doc in names.items()}
    assert rows == {
        "hancom.pdf": ("홍계월전", "embedded"),
        "plain.pdf": ("On Presses", "heading"),
        "book.html": ("On Presses", "heading"),
        "note": (None, None),
    }


def test_works_record_near_members(corpus_library: tuple[Path, dict[str, str]]) -> None:
    root, names = corpus_library
    con = connect(TableStore(root))
    members = dict(con.execute("select doc_sha256, (members, near_members) from current_works").fetchall())
    assert members[names["book.epub"]] == members[names["book.html"]] == (2, 2)
    assert members[names["note"]] == (1, 1)


def test_cluster_groups_works_and_assigns_one_split_each(corpus_library: tuple[Path, dict[str, str]]) -> None:
    root, names = corpus_library
    con = connect(TableStore(root))
    works = dict(con.execute("select doc_sha256, work_id from current_works").fetchall())
    assert (
        works[names["book.epub"]] == works[names["book.html"]] == min(names["book.epub"], names["book.html"])
    )
    assert len(set(works.values())) == 3, "the book, the note, the contact"
    straddling = con.execute(
        "select count(*) from (select work_id from current_works group by 1 having count(distinct split) > 1)"
    ).fetchone()
    assert straddling == (0,)
    links = con.execute("select reason from current_duplicates").fetchall()
    assert links == [("exact",)]


def test_cluster_is_one_unit_and_reclusters_on_change(tmp_path: Path) -> None:
    root, _ = curated_library(tmp_path)
    assert set(executed(run(root, *everything())).values()) == {0}
    seed_workspace(root, {"late": Seed(native("A document that arrived late, about letterpress."))})
    counts = executed(run(root, *everything()))
    assert counts["compose"] == 1
    assert counts["cluster"] == 1


def test_block_spread_counts_works_not_documents(corpus_library: tuple[Path, dict[str, str]]) -> None:
    root, _ = corpus_library
    spread = connect(TableStore(root)).execute(
        "select max(works) from block_spread s join current_blocks b using (norm_sha256) "
        "where b.text like 'Copyright%'"
    )
    assert spread.fetchone() == (1,), "the EPUB and HTML copies are one work"


def test_corpus_chunks_joins_everything(corpus_library: tuple[Path, dict[str, str]]) -> None:
    root, names = corpus_library
    con = connect(TableStore(root))
    chunks = con.execute("select count(*) from current_chunks").fetchone()
    joined = con.execute(
        "select count(*) from corpus_chunks where language is not null and quality is not null "
        "and work_id is not null and split is not null and rights_status = 'unknown' "
        "and sensitivity is not null"
    ).fetchone()
    assert joined == chunks
    contact = con.execute(
        "select pii_findings, sensitivity, opted_out from corpus_chunks where doc_sha256 = ?",
        [names["contact"]],
    ).fetchall()
    assert contact == [(2, "personal", False)]
    opted = "select bool_and(opted_out) from corpus_chunks where doc_sha256 = ?"
    assert con.execute(opted, [names["book.epub"]]).fetchone() == (True,)


def test_rights_hints_name_unknown_documents_with_license_signals(tmp_path: Path) -> None:
    licensed = native("Shared under https://creativecommons.org/licenses/by/4.0/ by its author.")
    names = seed_workspace(tmp_path, {"licensed": Seed(licensed), "plain": Seed(NOTE)})
    run(tmp_path, *everything())
    hints = connect(TableStore(tmp_path)).execute("select doc_sha256, status from rights_hints").fetchall()
    assert hints == [(names["licensed"], "unknown")]
