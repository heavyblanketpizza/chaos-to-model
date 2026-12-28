# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import mlcroissant as mlc
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from chaos_to_model.adapters.signing import generate_key, key_fingerprint, public_key_path
from chaos_to_model.adapters.tokens import load_tokenizer
from chaos_to_model.config import ExportProfile, SigningConfig, WorkspaceConfig
from chaos_to_model.core.curation import AIPREF_VOCABULARY, QUALITY_SIGNAL_SET
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.errors import ConfigError, IntegrityError
from chaos_to_model.core.rights import AcquisitionPath, RightsStatus, UseProfile
from chaos_to_model.export.bundle import Exporter, ExportResult
from chaos_to_model.export.records import METADATA_ISSUED, source_of
from chaos_to_model.export.select import admitted_documents, select_documents
from chaos_to_model.stages.compose import ComposeStage
from chaos_to_model.stages.pii import detect
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import CatalogRow, HeadRow
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from tests import corpus, factories
from tests.curation import Seed, assert_rights, curate, native, paginated, reparse, seed_workspace
from tests.factories import NOW
from tests.pipeline.helpers import inline, run

BOILERPLATE = "This text is distributed by the Example Archive. Visit the archive for more works like it."
CHAPTER_ONE = " ".join(f"The press in town {i} printed {i * 3} pamphlets that week." for i in range(12))
CHAPTER_TWO = " ".join(f"Readers in district {i} argued about pamphlet {i * 7} for days." for i in range(12))
BOOK = native(
    ("title", "On Presses"),
    "Copyright © 1900 Old Press. ISBN 978-3-16-148410-0",
    ("h1", "Contents"),
    "Chapter One 1. Chapter Two 9.",
    ("h1", "Chapter One"),
    CHAPTER_ONE,
    BOILERPLATE,
    ("h1", "Chapter Two"),
    CHAPTER_TWO,
    ("h1", "Index"),
    "presses, 1; pamphlets, 9",
)
ESSAY = native(
    ("h1", "An Essay on Letters"),
    " ".join(f"Letter {i} travelled {i * 11} miles before anyone read it aloud." for i in range(80))
    + " Write to ada@example.org or call +1 650 253 0000 with corrections.",
    BOILERPLATE,
)
NOTES = native(
    " ".join(f"{i}번째 문장은 데이터 합성과 문서의 출처에 관한 이야기입니다." for i in range(10)), BOILERPLATE
)
INVOICE = native(
    "Invoice 42 for printing services. Pay with card 4111 1111 1111 1111 by Friday, please, and thank you.",
    BOILERPLATE,
)
RESERVED = native(
    " ".join(f"A reserved essay paragraph number {i} about the art of binding books." for i in range(8))
)
UNKNOWN = native(
    " ".join(f"An essay of unknown origin, paragraph {i}, about typefaces and ink." for i in range(8))
)


@pytest.fixture
def settings(tmp_path: Path) -> WorkspaceConfig:
    key = tmp_path / "keys" / "signing-key.pem"
    generate_key(key)
    return WorkspaceConfig(signing=SigningConfig(key=str(key)))


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, str]]:
    base = tmp_path_factory.mktemp("export")
    epub = corpus.epub(base / "book.epub")
    reserved = corpus.html_page(base / "reserved.html", '<meta name="tdm-reservation" content="1">')
    root = base / "library"
    names = seed_workspace(
        root,
        {
            "book.epub": Seed(BOOK, media_type="epub", original=epub.read_bytes()),
            "book.pdf": Seed(BOOK, media_type="pdf"),
            "essay": Seed(ESSAY),
            "notes": Seed(NOTES, media_type="markdown"),
            "invoice": Seed(INVOICE),
            "reserved": Seed(RESERVED, original=reserved.read_bytes()),
            "unknown": Seed(UNKNOWN),
        },
    )
    for name in ("book.epub", "book.pdf", "invoice", "reserved"):
        assert_rights(root, names[name], RightsStatus.PUBLIC_DOMAIN)
    assert_rights(root, names["essay"], RightsStatus.OPEN_LICENSE, "CC-BY-4.0")
    assert_rights(root, names["notes"], RightsStatus.OPEN_LICENSE, "CC0-1.0")
    assert curate(root, WorkspaceConfig()).exit_code == 0
    return root, names


@pytest.fixture
def root(template: tuple[Path, dict[str, str]], tmp_path: Path) -> Path:
    return shutil.copytree(template[0], tmp_path / "library")


@pytest.fixture
def names(template: tuple[Path, dict[str, str]]) -> dict[str, str]:
    return template[1]


def rows(result: ExportResult, doc: str | None = None) -> list[dict[str, object]]:
    return [
        row
        for path in sorted((result.path / "data").glob("*.parquet"))
        for row in pq.read_table(path).to_pylist()
        if doc is None or row["doc_sha256"] == doc
    ]


def manifest(result: ExportResult) -> dict[str, object]:
    return json.loads((result.path / "manifest.json").read_text())


def test_export_respects_rights_sensitivity_and_optouts(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    result = Exporter(root, settings).export("public")
    assert {row["doc_sha256"] for row in rows(result)} == {names["book.epub"], names["essay"], names["notes"]}
    assert (result.documents, result.works, result.signed, result.unchanged) == (3, 3, True, False)
    assert manifest(result)["summary"]["excluded"] == {  # type: ignore[index]
        "duplicate": 1,
        "opted_out": 1,
        "rights:unknown": 1,
        "sensitivity:private": 1,
    }


def test_front_toc_index_and_boilerplate_are_dropped_but_headers_kept(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    result = Exporter(root, settings).export("public")
    [book] = rows(result, names["book.epub"])
    spans = book["section_spans"]
    assert isinstance(spans, list)
    assert [span["title"] for span in spans if span["depth"] == 0] == ["Chapter One", "Chapter Two"]
    text = "\n\n".join(str(row["text"]) for row in rows(result))
    assert str(book["text"]).startswith(f"Chapter One\n\n{CHAPTER_ONE}")
    for gone in ("Copyright", "Contents", "presses, 1", BOILERPLATE):
        assert gone not in text
    dropped = manifest(result)["summary"]["dropped_blocks"]  # type: ignore[index]
    assert dropped == {"boilerplate": 3, "section:front": 2, "section:index": 2, "section:toc": 2}


def test_redacted_kinds_leave_no_detector_hits(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    result = Exporter(root, settings).export("public")
    [essay] = rows(result, names["essay"])
    assert "Write to [EMAIL] or call [PHONE] with corrections." in str(essay["text"])
    assert essay["flags"]["redactions"] == 2  # type: ignore[index]
    for row in rows(result):
        assert detect(str(row["text"]), settings.pii.phone_regions) == []
    assert manifest(result)["summary"]["redactions"] == {"email": 1, "phone": 1}  # type: ignore[index]


def test_reexport_is_unchanged_and_deterministic(root: Path, settings: WorkspaceConfig) -> None:
    first = Exporter(root, settings).export("public")
    again = Exporter(root, settings).export("public")
    assert (again.export_id, again.path, again.unchanged) == (first.export_id, first.path, True)
    assert sorted(path.name for path in first.path.parent.iterdir()) == [first.export_id[:16]]


def test_export_verifies_and_tampering_fails(root: Path, settings: WorkspaceConfig) -> None:
    result = Exporter(root, settings).export("public")
    verification = Exporter(root, settings).verify(result.path)
    assert verification.export_id == result.export_id
    assert verification.signed_by == key_fingerprint(public_key_path(settings.signing.path))
    shard = next((result.path / "data").glob("*.parquet"))
    original = shard.read_bytes()
    shard.write_bytes(original[:-1] + b"\x00")
    with pytest.raises(IntegrityError, match=shard.name):
        Exporter(root, settings).verify(result.path)
    shard.write_bytes(original)
    (result.path / "model.sig").unlink()
    with pytest.raises(IntegrityError, match=r"model\.sig"):
        Exporter(root, settings).verify(result.path)


def test_a_reexport_over_a_tampered_export_refuses(root: Path, settings: WorkspaceConfig) -> None:
    result = Exporter(root, settings).export("public")
    (result.path / "README.md").write_text("tampered")
    with pytest.raises(IntegrityError, match="README"):
        Exporter(root, settings).export("public")


def test_lineage_sources_exist_in_the_store(root: Path, settings: WorkspaceConfig) -> None:
    objects = ObjectStore(root)
    for row in rows(Exporter(root, settings).export("public")):
        lineage = row["lineage"]
        sources = {source["doc_sha256"] for source in lineage["sources"]}  # type: ignore[index]
        assert sources == {row["doc_sha256"]}
        assert all(objects.exists(str(doc)) for doc in sources)
        assert lineage["steps"][-1]["op"] == "export"  # type: ignore[index]


def test_the_croissant_card_of_a_real_export_validates(root: Path, settings: WorkspaceConfig) -> None:
    result = Exporter(root, settings).export("public")
    dataset = mlc.Dataset(jsonld=str(result.path / "croissant.json"))
    assert dataset.metadata.ctx.issues.errors == set()
    assert len(list(dataset.records("corpus"))) == sum(result.rows.values())


def test_works_never_straddle_splits(root: Path, settings: WorkspaceConfig) -> None:
    research = Exporter(root, settings).export("research")
    splits: dict[object, set[object]] = {}
    for row in rows(research):
        splits.setdefault(row["work_id"], set()).add(row["split"])
    assert all(len(found) == 1 for found in splits.values())


def test_a_rights_change_removes_a_document(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    before = Exporter(root, settings).export("public")
    assert_rights(root, names["essay"], RightsStatus.UNKNOWN)
    after = Exporter(root, settings).export("public")
    assert after.export_id != before.export_id
    assert names["essay"] not in {row["doc_sha256"] for row in rows(after)}


def test_an_empty_selection_reports_its_reasons_even_without_a_tokenizer(
    root: Path, settings: WorkspaceConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    strict = settings.model_copy(
        update={"exports": {"licensed": ExportProfile(rights=(RightsStatus.LICENSED,))}}
    )

    def offline(name: str) -> None:
        raise ConfigError(f"tokenizer {name!r} is not in tiktoken's cache and could not be fetched")

    monkeypatch.setattr("chaos_to_model.export.bundle.load_tokenizer", offline)
    with pytest.raises(ConfigError, match=r"selects no rows.*rights:public-domain"):
        Exporter(root, strict).export("licensed")
    assert not (root / "exports" / "licensed").exists() or not any((root / "exports" / "licensed").iterdir())


def test_an_unknown_profile_is_a_config_error(root: Path, settings: WorkspaceConfig) -> None:
    with pytest.raises(ConfigError, match="no export profile 'nope'"):
        Exporter(root, settings).export("nope")


def test_a_missing_key_names_keygen(root: Path, settings: WorkspaceConfig) -> None:
    keyless = settings.model_copy(update={"signing": SigningConfig(key=str(root / "absent.pem"))})
    with pytest.raises(ConfigError, match="c2m keygen"):
        Exporter(root, keyless).export("public")
    unsigned = keyless.model_copy(update={"exports": {"public": ExportProfile(sign=False)}})
    result = Exporter(root, unsigned).export("public")
    assert result.signed is False
    assert not (result.path / "model.sig").exists()
    assert Exporter(root, unsigned).verify(result.path).signed_by is None


def test_a_stale_staging_directory_is_removed_and_spaces_work(
    root: Path, settings: WorkspaceConfig, tmp_path: Path
) -> None:
    out = tmp_path / "my exports"
    stale = out / "public" / ".tmp-interrupted"
    (stale / "data").mkdir(parents=True)
    result = Exporter(root, settings).export("public", out=out)
    assert not stale.exists()
    assert result.path.parent == out / "public"
    Exporter(root, settings).verify(result.path)


def test_the_exports_event_lists_documents_and_signer(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    result = Exporter(root, settings).export("public")
    event = (
        connect(TableStore(root))
        .execute("select export_id, profile, path, documents, signed_by from t_exports")
        .fetchone()
    )
    assert event is not None
    assert event[:3] == (result.export_id, "public", str(result.path))
    assert set(event[3]) == {names["book.epub"], names["essay"], names["notes"]}
    assert event[4] == key_fingerprint(public_key_path(settings.signing.path))


def test_a_signing_key_without_its_public_half_is_a_config_error(
    root: Path, settings: WorkspaceConfig
) -> None:
    public_key_path(settings.signing.path).unlink()
    with pytest.raises(ConfigError, match="public key"):
        Exporter(root, settings).export("public")


def test_an_unreadable_manifest_fails_verification(root: Path, settings: WorkspaceConfig) -> None:
    result = Exporter(root, settings).export("public")
    (result.path / "manifest.json").write_text("{not json")
    with pytest.raises(IntegrityError, match=r"manifest\.json"):
        Exporter(root, settings).verify(result.path)


def test_documents_too_short_for_a_row_are_excluded_documents_not_dropped_blocks(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    long_rows = settings.model_copy(update={"exports": {"long": ExportProfile(min_chars=1_000)}})
    result = Exporter(root, long_rows).export("long")
    summary = manifest(result)["summary"]
    assert summary["excluded"]["too_short"] == 1  # type: ignore[index]
    assert "short_document" not in summary["dropped_blocks"]  # type: ignore[operator]
    assert names["notes"] not in {row["doc_sha256"] for row in rows(result)}


def test_rights_are_last_checked_when_last_asserted(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    connection = connect(TableStore(root))
    selection = select_documents(connection, settings.exports["public"])
    book = next(document for document in selection.chosen if document.doc_sha256 == names["book.epub"])
    query = "select asserted_at from current_rights where doc_sha256 = ?"
    asserted = connection.execute(query, [book.doc_sha256]).fetchone()
    assert asserted is not None
    assert book.rights.last_checked == asserted[0].astimezone(UTC).date()
    assert book.frames == {}


def uncurate(tables: TableStore, doc: str, **changes: object) -> None:
    [current] = tables.rows("catalog", CatalogRow, filter=f"doc_sha256 = '{doc}'")
    older = current.model_copy(update={"id": doc[::-1], "producer": doc[::-1], "aipref": None, **changes})
    tables.insert_if_absent("catalog", [older])
    tables.upsert_heads([HeadRow(entity="catalog", key=doc, producer=doc[::-1], run_id="r", updated_at=NOW)])


def test_a_document_curated_before_r1_waits_for_a_rerun(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    tables = TableStore(root)
    uncurate(tables, names["essay"], identifiers=None)
    selection = select_documents(connect(tables), settings.exports["public"])
    assert names["essay"] not in {document.doc_sha256 for document in selection.chosen}
    assert selection.excluded["uncurated"] == 1


def test_an_export_of_documents_not_yet_curated_says_to_run_the_pipeline(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    tables = TableStore(root)
    for name in names.values():
        uncurate(tables, name)
    with pytest.raises(ConfigError, match=r"selects no rows: \d+ uncurated.*`c2m run`"):
        Exporter(root, settings).export("public")


LETTERS = " ".join(f"Letter {i} travelled {i * 11} miles before anyone read it aloud." for i in range(40))
CONTACT = "For corrections write to ada.lovelace@example.org at any time."


@pytest.fixture
def letters(tmp_path: Path, settings: WorkspaceConfig) -> tuple[Path, str]:
    root = tmp_path / "letters"
    doc = seed_workspace(root, {"letters": Seed(native(LETTERS, CONTACT))})["letters"]
    assert_rights(root, doc, RightsStatus.OPEN_LICENSE, "CC-BY-4.0")
    assert curate(root, settings).exit_code == 0
    return root, doc


def test_a_recomposed_document_waits_for_its_annotators(
    letters: tuple[Path, str], settings: WorkspaceConfig
) -> None:
    root, doc = letters
    reparse(
        root, doc, native("A new opening paragraph a better parse found.", LETTERS, CONTACT), config=settings
    )
    assert run(root, inline(ComposeStage(settings.compose)), config=settings).exit_code == 0
    connection = connect(TableStore(root))
    for view in (
        "current_languages",
        "current_pii",
        "current_sensitivity",
        "current_quality",
        "current_sketches",
        "current_catalog",
        "current_works",
    ):
        assert connection.execute(f"select count(*) from {view}").fetchone() == (0,), view  # noqa: S608
    selection = select_documents(connection, settings.exports["public"])
    assert (selection.chosen, selection.excluded) == ((), {"uncurated": 1})
    assert curate(root, settings).exit_code == 0
    [row] = rows(Exporter(root, settings).export("public"))
    assert "[EMAIL]" in str(row["text"])
    assert detect(str(row["text"]), settings.pii.phone_regions) == []


@pytest.mark.parametrize("annotator", ["language", "pii", "quality", "catalog"])
def test_a_document_an_annotator_has_not_finished_is_uncurated(
    letters: tuple[Path, str], settings: WorkspaceConfig, annotator: str
) -> None:
    root, doc = letters
    tables = TableStore(root)
    decision = factories.remake_event(factories.sensitivity_decision_row(), doc_sha256=doc)
    tables.insert_if_absent("sensitivity_decisions", [decision])
    tables.retract_heads([(annotator, doc)])
    selection = select_documents(connect(tables), settings.exports["public"])
    assert (selection.chosen, selection.excluded) == ((), {"uncurated": 1})


def test_section_unit_rows_equal_slices_of_the_document_row(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    chapters = settings.exports["public"].model_copy(update={"unit": "section"})
    config = settings.model_copy(update={"exports": {**settings.exports, "chapters": chapters}})
    [whole] = rows(Exporter(root, config).export("public"), names["book.epub"])
    parts = rows(Exporter(root, config).export("chapters"), names["book.epub"])
    text, spans = str(whole["text"]), whole["section_spans"]
    assert isinstance(spans, list)
    starts = [span["start"] for span in spans if span["depth"] == 0]
    bounds = zip(starts, [*starts[1:], len(text)], strict=True)
    assert [row["text"] for row in parts] == [text[a:b].removesuffix("\n\n") for a, b in bounds]
    assert len(parts) == 2


def test_the_manifest_states_the_conventions(root: Path, settings: WorkspaceConfig) -> None:
    written = manifest(Exporter(root, settings).export("public"))
    assert written["format"] == "chaos-to-model/export/5"
    conventions = written["summary"]["conventions"]  # type: ignore[index]
    tokenizer = load_tokenizer("o200k_base")
    assert conventions == {
        "export_version": 8,
        "offsets": "codepoint",
        "char_span": conventions["char_span"],  # type: ignore[index]
        "bbox_unit": "pt",
        "coord_origin": "TOPLEFT",
        "rotation": "displayed",
        "tokenizer": tokenizer.name,
        "tokenizer_sha256": tokenizer.sha256,
        "quality_signal_set": QUALITY_SIGNAL_SET,
        "aipref_vocabulary": AIPREF_VOCABULARY,
        "metadata_issued": METADATA_ISSUED,
    }
    assert "code points" in str(conventions["char_span"])  # type: ignore[index]


def test_token_counts_match_a_fresh_count(root: Path, settings: WorkspaceConfig) -> None:
    tokenizer = load_tokenizer("o200k_base")
    for row in rows(Exporter(root, settings).export("public")):
        assert (row["tokenizer"], row["token_count"]) == ("o200k_base", tokenizer.count(str(row["text"])))


def test_token_shards_hold_their_parquet_shards_rows_in_order(root: Path, settings: WorkspaceConfig) -> None:
    tokens = settings.model_copy(update={"exports": {"public": ExportProfile(tokens=True, shard_rows=2)}})
    result = Exporter(root, tokens).export("public")
    tokenizer = load_tokenizer("o200k_base")
    shards = sorted((result.path / "data").glob("*.parquet"))
    assert len(shards) > 1
    assert [path.stem for path in sorted((result.path / "tokens").iterdir())] == [
        path.stem for path in shards
    ]
    for shard in shards:
        ids = np.fromfile(result.path / "tokens" / f"{shard.stem}.bin", dtype="<u4")
        start = 0
        for row in pq.read_table(shard).to_pylist():
            end = start + row["token_count"]
            assert ids[start:end].tolist() == tokenizer.encode(row["text"])
            assert ids[end] == tokenizer.end_of_text
            start = end + 1
        assert start == len(ids)
    assert sum(result.tokens.values()) == sum(row["token_count"] + 1 for row in rows(result))  # type: ignore[operator]
    assert Exporter(root, tokens).export("public").unchanged
    Exporter(root, tokens).verify(result.path)
    assert mlc.Dataset(jsonld=str(result.path / "croissant.json")).metadata.ctx.issues.errors == set()


def test_rights_and_opt_out_evidence_travel_with_every_row(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    by_doc = {row["doc_sha256"]: row for row in rows(Exporter(root, settings).export("public"))}
    book, essay = by_doc[names["book.epub"]], by_doc[names["essay"]]
    assert book["rights"]["acquisition"] == {"method": "purchase", "detail": "bought", "path": None}  # type: ignore[index]
    assert book["identifiers"] == [{"scheme": "isbn", "value": "9783161484100"}]
    assert (book["work_size"], book["near_duplicate_count"]) == (2, 1)
    assert essay["rights"]["status"] == "open-license"  # type: ignore[index]
    assert essay["rights"]["license"] == "CC-BY-4.0"  # type: ignore[index]
    for row in by_doc.values():
        opt_out = row["rights"]["opt_out"]  # type: ignore[index]
        assert opt_out["reserved"] is False  # type: ignore[index]
        assert opt_out["aipref"]["vocabulary"] == AIPREF_VOCABULARY  # type: ignore[index]
        assert opt_out["aipref"]["train_ai"] != "n"  # type: ignore[index]
        assert row["synthesis"] is None


def test_a_legacy_purchased_copy_exports_as_unknown_bought(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    tables = TableStore(root)
    legacy = factories.rights_row().model_dump() | {
        "id": "9" * 64,
        "doc_sha256": names["unknown"],
        "status": "purchased-copy",
        "acquisition": "receipt:7",
        "jurisdiction": None,
        "acquisition_method": None,
        "asserted_at": datetime.now(UTC),
    }
    tables.dataset("rights").insert(pa.Table.from_pylist([legacy], schema=tables.dataset("rights").schema))
    [row] = rows(Exporter(root, settings).export("research"), names["unknown"])
    assert row["rights"]["status"] == "unknown"  # type: ignore[index]
    assert row["rights"]["acquisition"] == {"method": "purchase", "detail": "receipt:7", "path": None}  # type: ignore[index]
    first, again = Exporter(root, settings).export("research"), Exporter(root, settings).export("research")
    assert (again.export_id, again.unchanged) == (first.export_id, True)


def test_verify_accepts_previous_manifest_formats(root: Path, settings: WorkspaceConfig) -> None:
    unsigned = settings.exports["public"].model_copy(update={"sign": False})
    config = settings.model_copy(update={"exports": {**settings.exports, "unsigned": unsigned}})
    result = Exporter(root, config).export("unsigned")
    path = result.path / "manifest.json"
    manifest = json.loads(path.read_text())
    for version in (1, 2, 3):
        path.write_text(json.dumps(manifest | {"format": f"chaos-to-model/export/{version}"}))
        Exporter(root, config).verify(result.path)


SCAN = paginated(["A scanned page about the presses of the town."], ["A second page about ink and paper."])


def test_every_paged_source_carries_its_frame(tmp_path: Path, settings: WorkspaceConfig) -> None:
    root = tmp_path / "scans"
    names = seed_workspace(
        root, {"scan.pdf": Seed(SCAN, media_type="pdf", route="standard_force_ocr", rotations={2: 90})}
    )
    assert_rights(root, names["scan.pdf"], RightsStatus.PUBLIC_DOMAIN)
    assert curate(root, settings).exit_code == 0
    lenient = settings.exports["public"].model_copy(update={"min_chars": 0})
    config = settings.model_copy(update={"exports": {"public": lenient}})
    [row] = rows(Exporter(root, config).export("public"))
    sources = row["lineage"]["sources"]  # type: ignore[index]
    paged = [source for source in sources if source["page"] is not None]  # type: ignore[union-attr]
    assert paged
    assert {(source["page"], source["frame"]["page_rotation"]) for source in paged} == {(1, 0), (2, 90)}  # type: ignore[index]
    assert {source["frame"]["coord_origin"] for source in paged} == {"TOPLEFT"}  # type: ignore[index]
    assert {source["frame"]["render_dpi"] for source in paged} == {216.0}  # type: ignore[index]
    text, page_ends = str(row["text"]), row["page_ends"]
    assert isinstance(page_ends, list)
    assert [(end["page"], end["end"]) for end in page_ends] == [(1, text.index("A second")), (2, len(text))]


def test_personal_data_in_headings_is_redacted_in_span_titles(
    tmp_path: Path, settings: WorkspaceConfig
) -> None:
    root = tmp_path / "letters"
    letters = native(
        ("h1", "Write to ada@example.org"),
        " ".join(f"Letter {i} travelled {i * 11} miles before anyone read it aloud." for i in range(40)),
        ("h2", "Or call +1 650 253 0000"),
        "The second section is short.",
    )
    names = seed_workspace(root, {"letters": Seed(letters)})
    assert_rights(root, names["letters"], RightsStatus.OPEN_LICENSE, "CC-BY-4.0")
    assert curate(root, settings).exit_code == 0
    [row] = rows(Exporter(root, settings).export("research"))
    titles = [span["title"] for span in row["section_spans"]]  # type: ignore[union-attr, index]
    assert titles == ["Write to [EMAIL]", "Or call [PHONE]"]
    for title in titles:
        assert detect(str(title), settings.pii.phone_regions) == []


def test_admitted_documents_keep_every_edition_and_select_keeps_the_best(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    connection = connect(TableStore(root))
    admission = admitted_documents(connection, settings.exports["public"])
    assert {names["book.epub"], names["book.pdf"]} <= set(admission.documents)
    assert admission.excluded["rights:unknown"] == 1
    chosen = {
        document.doc_sha256 for document in select_documents(connection, settings.exports["public"]).chosen
    }
    assert len({names["book.epub"], names["book.pdf"]} & chosen) == 1


def test_rows_carry_capture_creation_and_source_and_format_still_picks_the_edition(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    epub, pdf, essay = names["book.epub"], names["book.pdf"], names["essay"]
    november = datetime(2026, 11, 1, tzinfo=UTC)
    nanoseconds = int(november.timestamp()) * 10**9
    TableStore(root).insert_if_absent(
        "files",
        [
            factories.file_row("/shelf/book.epub", mtime_ns=str(nanoseconds + 10**9), doc_sha256=epub),
            factories.file_row("/copies/book.epub", mtime_ns=str(nanoseconds + 2 * 10**9), doc_sha256=epub),
            factories.file_row("/shelf/book.pdf", mtime_ns=str(nanoseconds + 9 * 10**9), doc_sha256=pdf),
            factories.file_row("/shelf/essay", mtime_ns=str(nanoseconds), doc_sha256=essay),
            factories.file_row("/x/edition", mtime_ns="0", doc_sha256=essay, edition_sha256="e" * 64),
        ],
    )
    describe(root, essay)
    found = {row["doc_sha256"]: row for row in rows(Exporter(root, settings).export("public"))}
    assert set(found) == {epub, essay, names["notes"]}, "a newer PDF does not displace the EPUB"
    assert found[epub]["captured_at"] == november + timedelta(seconds=1), "its first sighting"
    assert found[essay]["captured_at"] == november, "an edition c2m wrote is no capture"
    assert found[epub]["source"] == found[essay]["source"] == source_of("/shelf/book.epub")
    assert found[essay]["created_at"] == "1890", "the described date"
    assert (found[names["notes"]]["captured_at"], found[names["notes"]]["source"]) == (None, None)


def assert_more(
    root: Path,
    doc: str,
    *,
    path: AcquisitionPath | None = None,
    use: UseProfile | None = None,
    destroyed_at: datetime | None = None,
) -> None:
    assertion = factories.remake_event(
        factories.rights_row(),
        doc_sha256=doc,
        status=RightsStatus.PUBLIC_DOMAIN,
        evidence="checked by a test",
        asserted_at=datetime.now(UTC),
        acquisition_path=path,
        use_profile=use,
        destroyed_at=destroyed_at,
    )
    TableStore(root).insert_if_absent("rights", [assertion])


def test_a_destroyed_copy_is_never_exported_and_its_work_falls_to_another_edition(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    epub, pdf = names["book.epub"], names["book.pdf"]
    assert_more(root, epub, destroyed_at=datetime(2026, 11, 5, tzinfo=UTC))
    assert_more(root, epub)
    assert_more(root, pdf, path=AcquisitionPath.LAWFUL_SCAN)
    assert_more(root, names["essay"], use=UseProfile.RESEARCH)
    result = Exporter(root, settings).export("public")
    found = {row["doc_sha256"]: row for row in rows(result)}
    assert epub not in found
    assert found[pdf]["rights"]["acquisition"]["path"] == "lawful-scan"  # type: ignore[index]
    assert found[names["essay"]]["rights"]["use_profile"] == "research"  # type: ignore[index]
    assert manifest(result)["summary"]["excluded"]["destroyed"] == 1  # type: ignore[index]
    card = json.loads((result.path / "croissant.json").read_text())
    [permission] = card["odrl:hasPolicy"]["odrl:permission"]
    assert permission["odrl:constraint"]["odrl:rightOperand"] == "research"
    assert mlc.Dataset(jsonld=str(result.path / "croissant.json")).metadata.ctx.issues.errors == set()


def describe(root: Path, doc: str) -> None:
    found = connect(TableStore(root)).execute(
        "select text_sha256 from current_compositions where doc_sha256 = ?", [doc]
    )
    [(text_sha256,)] = found.fetchall()
    description = factories.description_row(producer="d" * 64, text_sha256=text_sha256, issued="1890")
    tables = TableStore(root)
    tables.insert_if_absent(
        "descriptions",
        [description.model_copy(update={"doc_sha256": doc, "id": digest_of({"described": doc})})],
    )
    tables.upsert_heads(
        [HeadRow(entity="describe", key=doc, producer="d" * 64, run_id="test", updated_at=NOW)]
    )


def test_rows_carry_metadata_with_sources(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    describe(root, names["essay"])
    decision = factories.metadata_decision_row(publisher="Notes Press")
    TableStore(root).insert_if_absent(
        "metadata_decisions", [decision.model_copy(update={"doc_sha256": names["notes"]})]
    )
    result = Exporter(root, settings).export("public")
    metadata = {row["doc_sha256"]: row["metadata"] for row in rows(result)}
    assert metadata[names["essay"]] == {
        "title": "The Pamphlets of Town 12",
        "creators": [{"name": "Kim Minsu", "kind": "person", "role": "author"}],
        "publisher": None,
        "issued": "1890",
        "sources": {"title": "model", "creators": "model", "publisher": None, "issued": "model"},
        "described_by": "qwen3.8-27b@unpinned",
    }
    assert metadata[names["book.epub"]] == {
        "title": "Fixture Book",
        "creators": [],
        "publisher": None,
        "issued": None,
        "sources": {"title": "embedded", "creators": None, "publisher": None, "issued": None},
        "described_by": None,
    }
    assert metadata[names["notes"]] == {
        "title": None,
        "creators": [],
        "publisher": "Notes Press",
        "issued": None,
        "sources": {"title": None, "creators": None, "publisher": "human", "issued": None},
        "described_by": None,
    }
    assert manifest(result)["summary"]["metadata"] == {  # type: ignore[index]
        "described_rows": 1,
        "described_documents": 1,
        "models": ["qwen3.8-27b@unpinned"],
        "web_lookup": True,
        "dropped": 0,
    }


RESUME = native(
    ("h1", "홍길동 이력서 010-1234-5678"),
    " ".join(f"{i}번째 경력은 작은 출판사에서 책의 편집과 교정을 맡았던 일입니다." for i in range(12)),
)


def test_metadata_with_phone_dropped(tmp_path: Path, settings: WorkspaceConfig) -> None:
    root = tmp_path / "resume"
    seed_workspace(root, {"resume": Seed(RESUME)})
    assert curate(root, settings).exit_code == 0
    result = Exporter(root, settings).export("research")
    [row] = rows(result)
    assert row["flags"]["sensitivity"] == "personal"  # type: ignore[index]
    metadata = row["metadata"]
    assert isinstance(metadata, dict)
    assert (metadata["title"], metadata["sources"]["title"]) == (None, None)
    assert manifest(result)["summary"]["metadata"]["dropped"] == 1  # type: ignore[index]
    names = [creator["name"] for creator in metadata["creators"]]
    for value in (metadata["title"], metadata["publisher"], *names):
        assert value is None or detect(value, settings.pii.phone_regions) == []


def test_reexport_byte_identical(
    root: Path, names: dict[str, str], settings: WorkspaceConfig, tmp_path: Path
) -> None:
    describe(root, names["essay"])
    unsigned = settings.exports["public"].model_copy(update={"sign": False})
    config = settings.model_copy(update={"exports": {"unsigned": unsigned}})
    first = Exporter(root, config).export("unsigned", out=tmp_path / "first")
    again = Exporter(root, config).export("unsigned", out=tmp_path / "again")

    def files(directory: Path) -> dict[str, bytes]:
        found = (path for path in directory.rglob("*") if path.is_file())
        return {path.relative_to(directory).as_posix(): path.read_bytes() for path in found}

    assert files(first.path) == files(again.path)
    assert again.export_id == first.export_id
    assert any(row["metadata"]["described_by"] for row in rows(first))  # type: ignore[index]


def test_nothing_selected_omits_zero_duplicate_and_prints_actionable_hints(
    tmp_path: Path, settings: WorkspaceConfig
) -> None:
    # 1. Empty workspace -> "no documents" hint
    empty_ws = tmp_path / "empty_ws"
    seed_workspace(empty_ws, {})
    with pytest.raises(ConfigError, match=r"no documents; check the input folder.*`c2m status`"):
        Exporter(empty_ws, settings).export("public")

    # 2. Only rights:unknown documents -> c2m rights set hint, no "0 duplicate"
    unknown_ws = tmp_path / "unknown_ws"
    seed_workspace(unknown_ws, {"doc": Seed(UNKNOWN)})
    assert curate(unknown_ws, settings).exit_code == 0
    with pytest.raises(ConfigError) as exc_rights:
        Exporter(unknown_ws, settings).export("public")
    assert "0 duplicate" not in str(exc_rights.value)
    assert "1 rights:unknown" in str(exc_rights.value)
    assert "c2m rights set DOC --status ... --evidence ..." in str(exc_rights.value)

    # 3. Only too_short documents -> min_chars hint, no "0 duplicate"
    short_ws = tmp_path / "short_ws"
    doc = seed_workspace(short_ws, {"tiny": Seed(native("Too short text."))})["tiny"]
    assert_rights(short_ws, doc, RightsStatus.PUBLIC_DOMAIN)
    assert curate(short_ws, settings).exit_code == 0
    with pytest.raises(ConfigError) as exc_short:
        Exporter(short_ws, settings).export("quick")
    assert "0 duplicate" not in str(exc_short.value)
    assert "1 too_short" in str(exc_short.value)
    assert "min_chars" in str(exc_short.value)
    assert "[exports.quick]" in str(exc_short.value)
    selection = select_documents(connect(TableStore(short_ws)), settings.exports["quick"])
    assert "duplicate" not in selection.excluded
