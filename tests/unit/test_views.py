from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

import duckdb
import pyarrow as pa
import pytest

from chaos_to_model.core.metadata import MetadataField, is_placeholder_name, is_placeholder_title
from chaos_to_model.core.rights import RightsStatus
from chaos_to_model.store.rows import (
    Annotations,
    CatalogRow,
    Check,
    ContextRow,
    DescriptionRow,
    Facet,
    HeadRow,
    JudgmentRow,
    MetadataDecisionRow,
    PageRange,
    QaPairRow,
    make_object,
)
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from tests import factories
from tests.factories import DOC, NOW

P1, P2 = "1" * 64, "2" * 64


@pytest.fixture
def store(tmp_path: Path) -> TableStore:
    tables = TableStore(tmp_path)
    tables.create_all()
    return tables


def head(entity: str, key: str, producer: str) -> HeadRow:
    return HeadRow(entity=entity, key=key, producer=producer, run_id="run-1", updated_at=NOW)


def scalar(con: duckdb.DuckDBPyConnection, sql: str) -> object:
    row = con.execute(sql).fetchone()
    assert row is not None
    return row[0]


def test_current_view_follows_heads(store: TableStore) -> None:
    store.insert_if_absent("pages", [factories.page_row(1, producer=P1), factories.page_row(1, producer=P2)])
    store.upsert_heads([head("pages", DOC, P1)])
    assert connect(store).execute("select producer from current_pages").fetchall() == [(P1,)]
    store.upsert_heads([head("pages", DOC, P2)])
    assert connect(store).execute("select producer from current_pages").fetchall() == [(P2,)]


def test_current_rights_latest_wins(store: TableStore) -> None:
    first = factories.rights_row()
    later = factories.remake_event(
        first,
        status=RightsStatus.PUBLIC_DOMAIN,
        evidence="published 1890",
        asserted_at=NOW.replace(year=2027),
    )
    store.insert_if_absent("rights", [later, first])
    assert connect(store).execute("select status from current_rights").fetchall() == [("public-domain",)]


def _paginated(store: TableStore) -> tuple[str, str]:
    main = factories.parse_row(route="standard", producer=P1)
    forced = factories.parse_row(
        route="standard_force_ocr", page_range=PageRange(first=2, last=2), producer=P1
    )
    store.insert_if_absent("parses", [main, forced])
    store.insert_if_absent("pages", [factories.page_row(n, producer=P1) for n in (1, 2, 3)])
    store.upsert_heads([head("parse", DOC, P1), head("pages", DOC, P1)])
    return main.id, forced.id


def selection(store: TableStore) -> list[tuple[int, str, str]]:
    return (
        connect(store)
        .execute("select page_no, parse_id, selected_by from page_selection order by page_no")
        .fetchall()
    )


def test_page_selection_prefers_force_ocr_parse_for_its_range(store: TableStore) -> None:
    main, forced = _paginated(store)
    assert selection(store) == [(1, main, "base"), (2, forced, "base"), (3, main, "base")]


def test_page_selection_precedence_resolution_then_review(store: TableStore) -> None:
    main, forced = _paginated(store)
    resolution = factories.resolution_row(selected_parse_id="v" * 64, page_no=3, producer=P2)
    store.insert_if_absent("resolutions", [resolution])
    store.upsert_heads([head("resolution", f"{DOC}:3", P2)])
    assert selection(store)[2] == (3, "v" * 64, "resolution")

    store.insert_if_absent("reviews", [factories.review_row(resolution_id=resolution.id)])
    assert selection(store) == [(1, main, "base"), (2, forced, "base"), (3, "g" * 64, "review")]


def test_latest_review_wins(store: TableStore) -> None:
    _paginated(store)
    resolution = factories.resolution_row(selected_parse_id="v" * 64, page_no=3, producer=P2)
    store.insert_if_absent("resolutions", [resolution])
    store.upsert_heads([head("resolution", f"{DOC}:3", P2)])
    early = factories.review_row(resolution_id=resolution.id)
    late = factories.remake_event(early, picked_parse_id="h" * 64, decided_at=NOW.replace(year=2027))
    store.insert_if_absent("reviews", [late, early])
    assert selection(store)[2] == (3, "h" * 64, "review")


def test_needs_review_flag_clears_after_review(store: TableStore) -> None:
    _paginated(store)
    resolution = factories.resolution_row(page_no=3, producer=P2).model_copy(
        update={"needs_review": True, "method": "review"}
    )
    store.insert_if_absent("resolutions", [resolution])
    store.upsert_heads([head("resolution", f"{DOC}:3", P2)])
    con = connect(store)
    assert scalar(con, "select needs_review from page_selection where page_no = 3") is True
    store.insert_if_absent("reviews", [factories.review_row(resolution_id=resolution.id)])
    assert scalar(connect(store), "select needs_review from page_selection where page_no = 3") is False


def test_resolved_elements_follow_selection(store: TableStore) -> None:
    main, forced = _paginated(store)
    elements = [
        factories.element_row(parse_id=main, page_no=1, producer=P1),
        factories.element_row(parse_id=main, page_no=2, producer=P1),
        factories.element_row(parse_id=forced, page_no=2, producer=P2),
    ]
    store.insert_if_absent("elements", elements)
    store.upsert_heads([head("elements", main, P1), head("elements", forced, P2)])
    rows = (
        connect(store).execute("select parse_id, page_no from resolved_elements order by page_no").fetchall()
    )
    assert rows == [(main, 1), (forced, 2)]


def test_resolved_elements_includes_native(store: TableStore) -> None:
    native = factories.parse_row(route="native", producer=P1)
    store.insert_if_absent("parses", [native])
    store.insert_if_absent("elements", [factories.element_row(parse_id=native.id, page_no=None, producer=P1)])
    store.upsert_heads([head("parse", DOC, P1), head("elements", native.id, P1)])
    assert connect(store).execute("select parse_id, page_no from resolved_elements").fetchall() == [
        (native.id, None)
    ]


def test_current_figures_follow_their_head_and_their_parse(store: TableStore) -> None:
    main, _ = _paginated(store)
    gone = "9" * 64
    store.insert_if_absent(
        "figures",
        [
            factories.figure_row(parse_id=main, producer=P1),
            factories.figure_row(parse_id=gone, anchor="page:2", producer=P1),
        ],
    )
    assert scalar(connect(store), "select count(*) from current_figures") == 0
    store.upsert_heads(
        [head("figure", f"{DOC}:{main}:#/pictures/0", P1), head("figure", f"{DOC}:{gone}:page:2", P1)]
    )
    assert connect(store).execute("select parse_id, anchor from current_figures").fetchall() == [
        (main, "#/pictures/0")
    ]


def test_current_parses_include_resolution_candidates(store: TableStore) -> None:
    _paginated(store)
    vlm = factories.parse_row(route="vlm:paddleocr-vl", page_range=PageRange(first=3, last=3), producer=P2)
    store.insert_if_absent("parses", [vlm])
    resolution = factories.resolution_row(selected_parse_id=vlm.id, page_no=3, producer=P2)
    store.insert_if_absent("resolutions", [resolution])
    assert scalar(connect(store), "select count(*) from current_parses") == 2
    store.upsert_heads([head("resolution", f"{DOC}:3", P2)])
    assert scalar(connect(store), "select count(*) from current_parses") == 3


def test_filters_on_top_level_and_nested_fields_work(store: TableStore) -> None:
    store.insert_if_absent("pages", [factories.page_row(1, producer=P1), factories.page_row(2, producer=P1)])
    store.insert_if_absent("documents", [factories.document_row()])
    store.upsert_heads([head("pages", DOC, P1)])
    con = connect(store)
    assert scalar(con, "select count(*) from t_pages where page_no = 2") == 1
    assert scalar(con, "select count(*) from t_pages where features.char_count = 120") == 2
    assert scalar(con, "select count(*) from current_pages where features.char_count > 1000") == 0
    assert scalar(con, "select count(*) from t_pages where lineage.sources[1].page = 2") == 1
    assert (
        scalar(con, "select count(*) from t_pages where route = 'standard' and features.char_count = 120")
        == 2
    )
    assert scalar(con, "select count(*) from t_documents where triage.verdict = 'accepted'") == 1
    assert scalar(con, "select count(*) from t_documents where triage.verdict = 'quarantined'") == 0


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ({"status": "purchased-copy", "acquisition": "receipt:7"}, ("unknown", "purchase", "receipt:7")),
        ({"status": "licensed", "acquisition": "a loan"}, ("licensed", "other", "a loan")),
        ({"status": "unknown", "acquisition_method": "download"}, ("unknown", "download", None)),
    ],
    ids=["purchased-copy", "free-text-acquisition", "stated-method"],
)
def test_current_rights_reads_rows_stored_before_r1(
    store: TableStore, stored: dict[str, object], expected: tuple[object, ...]
) -> None:
    row = factories.rights_row().model_dump() | {"jurisdiction": None, "acquisition_method": None} | stored
    store.dataset("rights").insert(pa.Table.from_pylist([row], schema=store.dataset("rights").schema))  # pyright: ignore[reportUnknownMemberType]
    found = connect(store).execute("select status, acquisition_method, acquisition from current_rights")
    assert found.fetchone() == expected


def cut(composition: str = P1, profile: str = "research") -> list[HeadRow]:
    annotations = (head(name, DOC, factories.PRODUCER) for name in ("language", "pii", "quality"))
    return [
        head("contexts", f"{profile}:{DOC}", factories.PRODUCER),
        head("composition", DOC, composition),
        *annotations,
    ]


@pytest.mark.parametrize("entity", ["composition", "language", "pii", "quality"])
def test_a_context_is_current_until_its_composition_or_an_annotation_it_was_cut_under_is_superseded(
    store: TableStore, entity: str
) -> None:
    store.insert_if_absent("contexts", [factories.context_row(composition=P1)])
    store.upsert_heads(cut())
    assert scalar(connect(store), "select count(*) from current_contexts") == 1
    store.upsert_heads([head(entity, DOC, P2)])
    assert scalar(connect(store), "select count(*) from current_contexts") == 0


def test_a_context_head_names_its_profile(store: TableStore) -> None:
    store.insert_if_absent("contexts", [factories.context_row(composition=P1)])
    store.upsert_heads(cut(profile="public"))
    assert scalar(connect(store), "select count(*) from current_contexts") == 0


def test_candidates_are_current_only_while_their_context_is(store: TableStore) -> None:
    context = factories.context_row(composition=P1)
    store.insert_if_absent("contexts", [context])
    store.insert_if_absent("synthetic_texts", [factories.synthetic_text_row(context.id, producer=P1)])
    store.insert_if_absent("qa_pairs", [factories.qa_pair_row(context.id, producer=P2)])
    store.upsert_heads(
        [*cut(), head("synthesis", f"rephrase:{context.id}", P1), head("synthesis", f"qa:{context.id}", P2)]
    )
    con = connect(store)
    assert scalar(con, "select count(*) from current_synthetic_texts") == 1
    assert scalar(con, "select count(*) from current_qa_pairs") == 1
    store.upsert_heads([head("composition", DOC, P2)])
    con = connect(store)
    assert scalar(con, "select count(*) from current_synthetic_texts") == 0
    assert scalar(con, "select count(*) from current_qa_pairs") == 0


def test_synthesis_heads_key_by_recipe_and_context(store: TableStore) -> None:
    context = factories.context_row(composition=P1)
    store.insert_if_absent("contexts", [context])
    store.insert_if_absent("qa_pairs", [factories.qa_pair_row(context.id, producer=P2)])
    store.upsert_heads([*cut(), head("synthesis", f"other:{context.id}", P2)])
    assert scalar(connect(store), "select count(*) from current_qa_pairs") == 0


def described(
    store: TableStore,
    *,
    catalog: CatalogRow | None = None,
    description: DescriptionRow | None = None,
    decisions: Sequence[MetadataDecisionRow] = (),
) -> None:
    store.insert_if_absent("documents", [factories.document_row()])
    store.insert_if_absent("compositions", [factories.composition_row()])
    heads = [head("document", DOC, factories.PRODUCER), head("composition", DOC, factories.PRODUCER)]
    if catalog is not None:
        store.insert_if_absent("catalog", [catalog])
        heads.append(head("catalog", DOC, catalog.producer))
    if description is not None:
        store.insert_if_absent("descriptions", [description])
        heads.append(head("describe", DOC, description.producer))
    store.insert_if_absent("metadata_decisions", decisions)
    store.upsert_heads(heads)


def metadata(store: TableStore) -> dict[str, object]:
    cursor = connect(store).execute("select * from document_metadata")
    [row] = cursor.fetchall()
    return dict(zip([column[0] for column in cursor.description], row, strict=True))


def test_document_metadata_precedence(store: TableStore) -> None:
    described(
        store,
        catalog=factories.catalog_row(title="Chapter One", title_source="heading", language="ko-KR"),
        description=factories.description_row(title="Model Title", publisher="Model Press"),
        decisions=[factories.metadata_decision_row(title="Human Title", cleared=(MetadataField.PUBLISHER,))],
    )
    row = metadata(store)
    assert (row["title"], row["title_source"]) == ("Human Title", "human")
    assert (row["creators"], row["creators_source"]) == (
        [{"name": "Kim Minsu", "kind": "person", "role": "author"}],
        "model",
    )
    assert (row["publisher"], row["publisher_source"]) == (None, "human")
    assert (row["issued"], row["issued_source"]) == ("1843", "embedded")
    assert (row["language"], row["language_source"]) == ("ko-KR", "embedded")
    assert row["described_by"] == "qwen3.8-27b@unpinned"


def test_document_metadata_without_a_description_ignores_placeholders(store: TableStore) -> None:
    catalog = factories.catalog_row(
        title="Chapter One",
        title_source="heading",
        authors=("Administrator",),
        publisher="Samsung",
        issued="May 2019",
        language="Korean",
    )
    described(store, catalog=catalog)
    row = metadata(store)
    assert (row["title"], row["title_source"]) == ("Chapter One", "heading")
    assert [row[field] for field in ("creators", "publisher", "issued", "language")] == [None] * 4
    assert row["described_by"] is None


def test_description_retired_when_text_changes(store: TableStore) -> None:
    described(store, description=factories.description_row())
    assert scalar(connect(store), "select count(*) from current_descriptions") == 1
    store.insert_if_absent("compositions", [factories.composition_row(producer=P1)])
    store.upsert_heads([head("composition", DOC, P1)])
    assert scalar(connect(store), "select count(*) from current_descriptions") == 1
    assert metadata(store)["title_source"] == "model"
    store.insert_if_absent("compositions", [factories.composition_row(producer=P2, text_sha256="u" * 64)])
    store.upsert_heads([head("composition", DOC, P2)])
    assert scalar(connect(store), "select count(*) from current_descriptions") == 0
    assert (metadata(store)["title"], metadata(store)["described_by"]) == (None, None)


PLACEHOLDERS = [
    *("Untitled", " 제목 없음 ", "report.hwp", "Microsoft Word - 계획.docx", "NEW.PDF", "Doc1"),
    *("Hope", "2024년도 지역문화 활성화 사업계획서", "Administrator", "사용자", "HP", "12345"),
    *(" 한컴 ", "김민수", "", "   ", "a\x00", "a\u202a", "\u200bAdministrator", "\ufeffUntitled"),
    *("Admini\u017ftrator", "Microsoft O\ufb03ce User", "\u212aorea.pdf"),
    "\u1112\u1161\u11ab\u110f\u1165\u11b7",
]


@pytest.fixture(scope="module")
def sql(tmp_path_factory: pytest.TempPathFactory) -> duckdb.DuckDBPyConnection:
    store = TableStore(tmp_path_factory.mktemp("macros"))
    store.create_all()
    return connect(store)


def verdicts(con: duckdb.DuckDBPyConnection, value: str | None) -> tuple[object, ...]:
    row = con.execute("select is_placeholder_title($1), is_placeholder_name($1)", [value]).fetchone()
    assert row is not None
    return row


def test_placeholder_macros_match_python(sql: duckdb.DuckDBPyConnection) -> None:
    for value in PLACEHOLDERS:
        assert verdicts(sql, value) == (is_placeholder_title(value), is_placeholder_name(value)), repr(value)
    assert verdicts(sql, None) == (None, None)


def test_a_documents_capture_is_its_earliest_sighting_not_an_editions(store: TableStore) -> None:
    store.insert_if_absent(
        "files",
        [
            factories.file_row("/b/late.pdf", mtime_ns="1000"),
            factories.file_row("/a/early.pdf", mtime_ns="999"),
            factories.file_row("/c/same.pdf", mtime_ns="999"),
            factories.file_row("/d/edition.pdf", mtime_ns="5", edition_sha256="e" * 64),
            factories.file_row("/e/other.pdf", mtime_ns="7", doc_sha256="o" * 64),
        ],
    )
    found = connect(store).execute("select * from document_capture order by doc_sha256").fetchall()
    assert found == [(DOC, "/a/early.pdf", 999), ("o" * 64, "/e/other.pdf", 7)]


def test_a_destroyed_copy_stays_destroyed_whatever_a_later_assertion_says(store: TableStore) -> None:
    first = factories.rights_row()
    destroyed = factories.remake_event(first, destroyed_at=NOW, asserted_at=NOW + timedelta(days=1))
    later = factories.remake_event(first, status=RightsStatus.LICENSED, asserted_at=NOW + timedelta(days=2))
    store.insert_if_absent("rights", [first, destroyed, later])
    found = connect(store).execute("select status, destroyed_at from current_rights").fetchall()
    assert found == [("licensed", NOW)]


def test_judge_agreement_counts_multi_image_pairs_in_order_bias(store: TableStore) -> None:
    lineage = factories.lineage(1)
    annotations = Annotations(language=P1, pii=P1, quality=P1)

    def _ctx(context_no: int, asset_ids: tuple[str, ...]) -> ContextRow:
        return make_object(
            ContextRow,
            producer=P1,
            lineage=lineage,
            doc_sha256=DOC,
            profile="research",
            policy="p" * 64,
            composition="c" * 64,
            annotations=annotations,
            context_no=context_no,
            text=f"Figure passage {context_no}.",
            text_sha256=f"{context_no}" * 64,
            chars=18,
            language="en",
            block_ids=("b" * 64,),
            block_starts=(0,),
            pages=(1,),
            redactions=0,
            asset_ids=asset_ids,
        )

    def _pair(sample: int, ctx_id: str, partner_ctx_id: str | None = None) -> QaPairRow:
        return make_object(
            QaPairRow,
            producer=P1,
            lineage=lineage,
            recipe="interleaved_qa",
            context_id=ctx_id,
            partner_context_id=partner_ctx_id,
            doc_sha256=DOC,
            sample=sample,
            facets=(Facet(name="question", value="fact"),),
            question=f"Which figure {sample}?",
            answer="Species A.",
            short_answer="Species A",
            evidence=(),
            language="en",
            generator_model="Qwen/Qwen4-35B-A3B-FP8",
            revision="unpinned",
            prompt_id="m" * 64,
            seed=7,
            generation_id="g" * 64,
            finish_reason="stop",
            checks=(Check(name="visual_evidence", passed=True, detail=None),),
            accepted=True,
        )

    def _judgment(pair_id: str, votes: tuple[bool, bool, bool]) -> JudgmentRow:
        return make_object(
            JudgmentRow,
            producer=P1,
            lineage=lineage,
            pair_id=pair_id,
            doc_sha256=DOC,
            judge="google/gemma-4-26B-A4B-it@unpinned",
            judge_id="j" * 64,
            verdict=Check(name="supported", passed=votes[0], detail=None),
            generation_id="g" * 64,
            votes=tuple(Check(name="supported", passed=v, detail=None) for v in votes),
            correct=Check(name="correct", passed=True, detail=None),
        )

    two_img = _ctx(0, ("1" * 64, "2" * 64))
    one_img = _ctx(1, ("3" * 64,))
    partner_img = _ctx(2, ("4" * 64,))
    pair_multi = _pair(0, two_img.id)
    pair_partner = _pair(1, one_img.id, partner_img.id)
    pair_single = _pair(2, one_img.id)

    store.insert_if_absent("contexts", [two_img, one_img, partner_img])
    store.insert_if_absent("qa_pairs", [pair_multi, pair_partner, pair_single])
    store.insert_if_absent(
        "judgments",
        [
            _judgment(pair_multi.id, (True, False, True)),
            _judgment(pair_partner.id, (False, True, True)),
            _judgment(pair_single.id, (True, False, True)),
        ],
    )
    store.upsert_heads([head("judgment", p.id, P1) for p in (pair_multi, pair_partner, pair_single)])

    row = connect(store).execute("select ordered, first_only, second_only from judge_agreement").fetchone()
    assert row == (2, 1, 1)
