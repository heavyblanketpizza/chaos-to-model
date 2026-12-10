# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import mlcroissant as mlc

from chaos_to_model.config import ExportProfile
from chaos_to_model.core.curation import AIPREF_VOCABULARY, QUALITY_SIGNAL_SET, SensitivityLevel
from chaos_to_model.core.digest import sha256_file
from chaos_to_model.core.rights import AcquisitionMethod, AcquisitionPath, RightsStatus, UseProfile
from chaos_to_model.core.synthesis import SetKind
from chaos_to_model.export.cards import (
    Conventions,
    DocumentEntry,
    MetadataSummary,
    RecipeSummary,
    SetsSummary,
    SetSummary,
    SpansSummary,
    Summary,
    croissant,
    dataset_card,
    disclosure,
)
from chaos_to_model.export.records import METADATA_ISSUED, ExportRecord, RowRights
from chaos_to_model.export.shards import write_shards
from chaos_to_model.store.rows import ExportFile
from tests import factories
from tests.factories import DOC

PUBLIC_DOMAIN = factories.row_rights(method=AcquisitionMethod.PURCHASE, detail="own scan", evidence="x")
CC_BY = factories.row_rights(RightsStatus.OPEN_LICENSE, "CC-BY-4.0", jurisdiction=None, evidence="y")


def record(split: str, text: str, rights: RowRights) -> ExportRecord:
    return factories.export_record(split, text, rights, language="ko")


CONVENTIONS = Conventions(
    export_version=2,
    offsets="codepoint",
    char_span="code points of the reader's item text",
    bbox_unit="pt",
    coord_origin="TOPLEFT",
    rotation="displayed",
    tokenizer="o200k_base",
    tokenizer_sha256="446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
    quality_signal_set=QUALITY_SIGNAL_SET,
    aipref_vocabulary=AIPREF_VOCABULARY,
    metadata_issued=METADATA_ISSUED,
)


def summary(root: Path) -> Summary:
    rows = [
        record("test", "시험 문장입니다.", PUBLIC_DOMAIN),
        *[record("train", "훈련 문장입니다.", CC_BY)] * 2,
    ]
    shards = write_shards(root, rows, shard_rows=10, shard_bytes=1 << 30)
    documents = tuple(
        DocumentEntry(
            doc_sha256=doc,
            work_id=doc,
            split=split,
            media_type=media,
            language="ko",
            rows=count,
            chars=chars,
            rights=rights,
            sensitivity=SensitivityLevel.PUBLIC,
        )
        for doc, split, media, count, chars, rights in (
            (DOC, "test", "epub", 1, 9, PUBLIC_DOMAIN),
            ("e" * 64, "train", "html", 2, 18, CC_BY),
        )
    )
    return Summary(
        profile="public",
        policy=ExportProfile(),
        toolkit="chaos-to-model 0.1.0",
        shards=shards,
        documents=documents,
        languages={"ko": 27},
        excluded={"rights:unknown": 2, "opted_out": 1, "sensitivity:private": 1},
        dropped_blocks={"boilerplate": 3},
        redactions={"email": 2},
        first_ingested="2026-10-01",
        last_ingested="2026-10-08",
        synthetic_rows=0,
        conventions=CONVENTIONS,
    )


def flat_card(facts: Summary) -> str:
    return " ".join(dataset_card(facts).split())


def validated(root: Path, facts: Summary) -> mlc.Dataset:
    (root / "croissant.json").write_text(json.dumps(croissant(facts)))
    dataset = mlc.Dataset(jsonld=str(root / "croissant.json"))
    assert dataset.metadata.ctx.issues.errors == set()
    assert dataset.metadata.ctx.issues.warnings == set()
    return dataset


def with_set_facts(facts: Summary, **update: object) -> Summary:
    assert facts.sets is not None
    return facts.model_copy(update={"sets": facts.sets.model_copy(update=update)})


def test_summary_totals(tmp_path: Path) -> None:
    facts = summary(tmp_path)
    assert (facts.splits, facts.rows, facts.chars, facts.works) == ({"test": 1, "train": 2}, 3, 27, 2)


def test_croissant_validates_and_reads_back(tmp_path: Path) -> None:
    rows = list(validated(tmp_path, summary(tmp_path)).records("corpus"))
    assert sorted(row["corpus/split"] for row in rows) == [b"test", b"train", b"train"]
    assert {row["corpus/language"] for row in rows} == {b"ko"}


def test_croissant_names_licenses_and_sources(tmp_path: Path) -> None:
    card = croissant(summary(tmp_path))
    assert card["license"] == [
        "https://creativecommons.org/publicdomain/mark/1.0/",
        "https://spdx.org/licenses/CC-BY-4.0.html",
    ]
    assert card["prov:wasDerivedFrom"] == [{"@id": f"urn:sha256:{DOC}"}, {"@id": f"urn:sha256:{'e' * 64}"}]
    assert (card["version"], card["datePublished"]) == ("2026.10.8", "2026-10-08")


def test_dataset_card_yaml_header(tmp_path: Path) -> None:
    card = dataset_card(summary(tmp_path))
    header = card.split("---\n")[1]
    assert "license: other\nlicense_name: multiple\nlicense_link: disclosure.json\n" in header
    assert "language:\n- ko\n" in header
    assert (
        "  - split: test\n    path: data/test-*.parquet\n  - split: train\n    path: data/train-*.parquet\n"
        in header
    )
    assert "| boilerplate | 3 |" in card
    assert "model_signing verify key" in card


def test_dataset_card_names_a_single_known_license(tmp_path: Path) -> None:
    facts = summary(tmp_path)
    only = facts.model_copy(update={"documents": facts.documents[1:]})
    assert "license: cc-by-4.0\n" in dataset_card(only)


def test_disclosure(tmp_path: Path) -> None:
    facts = disclosure(summary(tmp_path))
    assert facts["format"] == "chaos-to-model/disclosure/6"
    assert facts["synthetic_data"]["rows"] == 0  # type: ignore[index]
    assert facts["synthetic_data"]["share"] == 0.0  # type: ignore[index]
    assert facts["rights_reservations"]["documents_excluded"] == 1  # type: ignore[index]
    personal = facts["personal_information"]
    assert personal["documents_excluded_by_sensitivity"] == 1  # type: ignore[index]
    assert personal["redacted_kinds"] == [kind.value for kind in ExportProfile().redact]  # type: ignore[index]
    assert "detected_kinds" not in personal  # type: ignore[operator]
    assert json.loads(json.dumps(facts)) == facts


def test_disclosure_counts_synthetic_rows_and_tallies_bases_jurisdictions_and_methods(tmp_path: Path) -> None:
    facts = summary(tmp_path)
    sources = disclosure(facts)["sources"]
    assert sources["rights_statuses"] == {"open-license": 1, "public-domain": 1}  # type: ignore[index]
    assert sources["jurisdictions"] == {"US": 1, "none": 1}  # type: ignore[index]
    assert sources["acquisition"] == {"none": 1, "purchase": 1}  # type: ignore[index]
    reservations = disclosure(facts)["rights_reservations"]
    assert "IETF AIPREF (draft-ietf-aipref-vocab-08), mapped from the above" in reservations["mechanisms"]  # type: ignore[index]
    synthetic = disclosure(facts.model_copy(update={"synthetic_rows": 4}))["synthetic_data"]
    assert synthetic["rows"] == 4  # type: ignore[index]
    assert synthetic["share"] == round(4 / facts.rows, 6)  # type: ignore[index]


def test_the_card_states_the_conventions_a_reader_needs(tmp_path: Path) -> None:
    card = flat_card(summary(tmp_path))
    for fact in (
        "export format 2",
        "Unicode code points",
        "JavaScript",
        "o200k_base",
        CONVENTIONS.tokenizer_sha256,
        QUALITY_SIGNAL_SET,
        AIPREF_VOCABULARY,
        "displayed frame",
        "a turn already made, not one to apply",
        "No row is synthetic.",
        "section_spans",
        "page_ends",
    ):
        assert fact in card, fact
    four = dataset_card(summary(tmp_path).model_copy(update={"synthetic_rows": 4}))
    assert "4 rows are synthetic" in four


def test_croissant_declares_r1_fields(tmp_path: Path) -> None:
    [corpus] = croissant(summary(tmp_path))["recordSet"]  # type: ignore[misc]
    fields = {field["name"]: field.get("dataType") for field in corpus["field"]}  # type: ignore[index]
    expected = {
        "work_size": "sc:Integer",
        "near_duplicate_count": "sc:Integer",
        "token_count": "sc:Integer",
        "tokenizer": "sc:Text",
        "language_script": "sc:Text",
        "language_score": "sc:Float",
        "language_share": "sc:Float",
    }
    assert {name: fields.get(name) for name in expected} == expected


DESCRIBED = MetadataSummary(
    described_rows=2, described_documents=1, models=("qwen3.8-27b@unpinned",), web_lookup=True, dropped=1
)


def test_croissant_reads_metadata_back(tmp_path: Path) -> None:
    described = record("train", "훈련 문장입니다.", CC_BY)
    bare = record("test", "시험 문장입니다.", PUBLIC_DOMAIN).model_copy(update={"metadata": None})
    root = tmp_path / "export"
    shards = write_shards(root, [bare, described], shard_rows=10, shard_bytes=1 << 30)
    facts = summary(tmp_path / "unused").model_copy(update={"shards": shards})
    rows = {row["corpus/split"]: row for row in validated(root, facts).records("corpus")}
    train = rows[b"train"]
    assert train["corpus/metadata"] == {
        "corpus/metadata/title": b"The Pamphlets of Town 12",
        "corpus/metadata/publisher": b"Example Press",
        "corpus/metadata/issued": b"1890",
        "corpus/metadata/described_by": b"qwen3.8-27b@unpinned",
    }
    assert train["corpus/metadata/creators"] == [
        {
            "corpus/metadata/creators/name": b"Kim Minsu",
            "corpus/metadata/creators/kind": b"person",
            "corpus/metadata/creators/role": b"author",
        }
    ]
    assert train["corpus/metadata/sources"] == {
        "corpus/metadata/sources/title": b"model",
        "corpus/metadata/sources/creators": b"model",
        "corpus/metadata/sources/publisher": b"human",
        "corpus/metadata/sources/issued": b"embedded",
    }
    assert rows[b"test"]["corpus/metadata"]["corpus/metadata/title"] is None


def test_card_mentions_model_metadata(tmp_path: Path) -> None:
    facts = summary(tmp_path)
    card = flat_card(facts.model_copy(update={"metadata": DESCRIBED}))
    for fact in (
        "## Metadata",
        METADATA_ISSUED,
        "Rows with a field a model described: 2",
        "searched the web",
    ):
        assert fact in card, fact
    offline = DESCRIBED.model_copy(update={"web_lookup": False})
    assert "searched the web" not in dataset_card(facts.model_copy(update={"metadata": offline}))
    assert "No row has a field a model described." in flat_card(facts)


SFT_ROW = {
    "id": "a" * 64,
    "prompt": [{"role": "system", "content": "Answer."}, {"role": "user", "content": "Passage: …"}],
    "completion": [{"role": "assistant", "content": "It was 1876."}],
}
RL_ROW = {"id": "b" * 64, "prompt": [{"role": "user", "content": "Passage: …"}], "answer": "1876"}


def written(root: Path, path: str, rows: Sequence[Mapping[str, object]]) -> ExportFile:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return ExportFile(path=path, sha256=sha256_file(target), bytes=target.stat().st_size, rows=len(rows))


def with_sets(root: Path) -> Summary:
    sft = SetSummary(
        name=SetKind.SFT,
        files=(written(root, "sft/train.jsonl", [SFT_ROW]), written(root, "sft/valid.jsonl", [SFT_ROW])),
        splits={"train": 1, "validation": 1},
    )
    rl = SetSummary(name=SetKind.RL, files=(written(root, "rl/train.jsonl", [RL_ROW]),), splits={"train": 1})
    recipes = tuple(
        RecipeSummary(
            name=name,
            kind=name,
            generators=("qwen3.8-27b@unpinned",),
            prompt_ids=(prompt * 64,),
            rows=count,
            checks=(check, "finished"),
        )
        for name, prompt, count, check in (("qa", "p", 1, "evidence"), ("rephrase", "q", 4, "copy"))
    )
    sets = SetsSummary(
        renderer="c2m.sets/1",
        renderer_sha256="r" * 64,
        trainer="trl",
        verifier="c2m.exact/1",
        abstention={"drawn": 1},
        sets=(sft, rl),
    )
    update = {
        "sets": sets,
        "synthesis": recipes,
        "synthetic_rows": 4,
        "synthetic_chars": 400,
        "synthetic_excluded": {"over_share": 2},
        "generator_licenses": {"qwen3.8-27b@unpinned": "Apache-2.0"},
    }
    return summary(root).model_copy(update=update)


def test_croissant_with_sets_validates_and_reads_every_record_set(tmp_path: Path) -> None:
    dataset = validated(tmp_path, with_sets(tmp_path))
    assert [row["sft/id"] for row in dataset.records("sft")] == [b"a" * 64, b"a" * 64]
    assert [row["rl/answer"] for row in dataset.records("rl")] == [b"1876"]
    assert len(list(dataset.records("corpus"))) == 3


def test_dataset_card_lists_a_config_per_set_and_a_synthetic_section(tmp_path: Path) -> None:
    card = dataset_card(with_sets(tmp_path))
    header = card.split("---\n")[1]
    assert (
        "- config_name: sft\n  data_files:\n  - split: train\n    path: sft/train.jsonl\n"
        "  - split: validation\n    path: sft/valid.jsonl\n" in header
    )
    assert "- config_name: rl\n" in header
    body = " ".join(card.split())
    for fact in (
        "## Synthetic data",
        "qwen3.8-27b@unpinned",
        "No model judged the rows",
        "answer alone",
        "rl/verifier.py",
    ):
        assert fact in body, fact


def test_the_card_says_how_many_pairs_repeated_a_question_of_their_work(tmp_path: Path) -> None:
    rendered = with_sets(tmp_path)
    assert "repeated a question" not in flat_card(rendered)
    repeated = with_set_facts(rendered, questions={"repeated": 3})
    assert "3 pairs repeated a question an earlier passage of their work asked" in flat_card(repeated)


def test_the_card_tells_an_mlx_reader_to_mask_the_prompt(tmp_path: Path) -> None:
    assert "--mask-prompt" in dataset_card(with_set_facts(with_sets(tmp_path), trainer="mlx"))


def test_disclosure_reports_synthesis_generators_and_how_it_was_checked(tmp_path: Path) -> None:
    synthetic = disclosure(with_sets(tmp_path))["synthetic_data"]
    assert synthetic["characters"] == 400  # type: ignore[index]
    assert synthetic["generators"] == ["qwen3.8-27b@unpinned"]  # type: ignore[index]
    recipes = {"qa": {"kind": "qa", "rows": 1}, "rephrase": {"kind": "rephrase", "rows": 4}}
    assert synthetic["recipes"] == recipes  # type: ignore[index]
    assert synthetic["fine_tuning_sets"] == {"rl": 1, "sft": 2}  # type: ignore[index]
    assert "no model judged" in synthetic["verification"]  # type: ignore[index]


def test_the_card_and_disclosure_count_what_synthesis_left_out_and_name_the_generators_license(
    tmp_path: Path,
) -> None:
    facts = with_sets(tmp_path)
    card = flat_card(facts)
    assert "| over_share | 2 |" in card
    assert "qwen3.8-27b@unpinned (Apache-2.0)" in card
    synthetic = disclosure(facts)["synthetic_data"]
    assert synthetic["excluded"] == {"over_share": 2}  # type: ignore[index]
    assert synthetic["generator_licenses"] == {"qwen3.8-27b@unpinned": "Apache-2.0"}  # type: ignore[index]


def with_rights(facts: Summary, *rights: RowRights) -> Summary:
    documents = tuple(
        document.model_copy(update={"rights": changed})
        for document, changed in zip(facts.documents, rights, strict=True)
    )
    return facts.model_copy(update={"documents": documents})


def test_a_card_whose_documents_rights_no_one_checked_says_it_is_not_for_publishing(tmp_path: Path) -> None:
    facts = summary(tmp_path)
    assert "Not for publishing" not in flat_card(facts)
    unknown = factories.row_rights(RightsStatus.UNKNOWN, jurisdiction=None, evidence=None)
    unchecked = with_rights(facts, unknown, CC_BY)
    assert unchecked.unchecked_rights == 1
    assert (
        "**Not for publishing.** No one has checked the rights of 1 of its 2 documents (status `unknown`)"
        in flat_card(unchecked)
    )


def test_a_profile_that_applies_no_judge_says_so_in_the_card_and_the_disclosure(tmp_path: Path) -> None:
    facts = with_sets(tmp_path).model_copy(update={"profile": "quick", "policy": ExportProfile(judge=False)})
    card = flat_card(facts)
    assert "The 'quick' profile applies no judge" in card
    assert "No model judged the rows" not in card
    synthetic = disclosure(facts)["synthetic_data"]
    assert synthetic["verification"] == "deterministic checks only; the profile applies no judge"  # type: ignore[index]


def test_the_croissant_card_states_rai_conformance_and_an_odrl_policy(tmp_path: Path) -> None:
    card = croissant(summary(tmp_path))
    assert card["conformsTo"] == [
        "http://mlcommons.org/croissant/1.1",
        "http://mlcommons.org/croissant/RAI/1.0",
    ]
    policy = card["odrl:hasPolicy"]
    assert policy["@type"] == "odrl:Set"  # type: ignore[index]
    [permission] = policy["odrl:permission"]  # type: ignore[index]
    assert permission["odrl:action"] == {"@id": "odrl:use"}
    assert "odrl:constraint" not in permission, "no document's rights narrow its uses"
    assert card["rai:dataCollectionTimeframe"] == ["2026-10-01", "2026-10-08"]
    assert "2 redactions" in str(card["rai:personalSensitiveInformation"])


def test_the_narrowest_use_any_documents_rights_cover_bounds_the_policy(tmp_path: Path) -> None:
    facts = summary(tmp_path)
    research = factories.row_rights(use_profile=UseProfile.RESEARCH)
    non_competing = factories.row_rights(use_profile=UseProfile.NON_COMPETING)

    def constraint(changed: Summary) -> object:
        [permission] = croissant(changed)["odrl:hasPolicy"]["odrl:permission"]  # type: ignore[index]
        return permission.get("odrl:constraint")

    assert constraint(with_rights(facts, non_competing, research))["odrl:rightOperand"] == "research"  # type: ignore[index]
    narrowed = constraint(with_rights(facts, non_competing, CC_BY))
    assert narrowed["odrl:operator"] == {"@id": "odrl:neq"}  # type: ignore[index]


def test_the_disclosure_lists_sources_under_the_article_53_templates_headings(tmp_path: Path) -> None:
    crawled = factories.row_rights(path=AcquisitionPath.WEB_CRAWL)
    licensed = factories.row_rights(
        RightsStatus.LICENSED, path=AcquisitionPath.RIGHTSHOLDER, evidence="contract"
    )
    update = {"excluded": {"destroyed": 1}, "synthetic_rows": 3, "generator_licenses": {"g@1": "Apache-2.0"}}
    facts = with_rights(summary(tmp_path), crawled, licensed).model_copy(update=update)
    summary_input = disclosure(facts)["eu_ai_act_article_53_1_d"]
    assert summary_input["1. General information"]["1.1 Provider identification"] is None  # type: ignore[index]
    sources = summary_input["2. List of data sources"]  # type: ignore[index]
    assert sources["2.3 Data crawled and scraped from online sources"]["documents"] == 1
    assert sources["2.2.1 Datasets commercially licensed by rightsholders or their representatives"] == {
        "documents": 1,
        "characters": 18,
        "rights_statuses": {"licensed": 1},
    }
    assert sources["2.5 Synthetic data"] == {"rows": 3, "characters": 0, "generators": {"g@1": "Apache-2.0"}}
    assert sources["2.6 Other sources of data"]["documents"] == 0
    processing = summary_input["3. Data processing aspects"]  # type: ignore[index]
    assert processing["3.3 Other information"]["destroyed_copies_excluded"] == 1
    assert disclosure(facts)["frameworks"]["eu_ai_act_public_summary"] == "eu_ai_act_article_53_1_d"  # type: ignore[index]


def test_a_documents_synthetic_characters_are_counted_once_under_synthetic_data(tmp_path: Path) -> None:
    facts = summary(tmp_path)
    first, second = facts.documents
    documents = (first, second.model_copy(update={"synthetic_chars": 9}))
    facts = facts.model_copy(update={"documents": documents, "synthetic_rows": 1, "synthetic_chars": 9})
    sources = disclosure(facts)["eu_ai_act_article_53_1_d"]["2. List of data sources"]  # type: ignore[index]
    assert sources["2.6 Other sources of data"]["characters"] == 18
    assert sum(heading["characters"] for heading in sources.values()) == facts.chars == 27


def test_a_copy_with_no_asserted_path_is_another_source(tmp_path: Path) -> None:
    facts = summary(tmp_path)
    sources = disclosure(facts)["eu_ai_act_article_53_1_d"]["2. List of data sources"]  # type: ignore[index]
    other = sources["2.6 Other sources of data"]
    assert (other["documents"], other["acquisition_paths"]) == (2, {"none": 2})
    bought = factories.row_rights(path=AcquisitionPath.LAWFUL_SCAN, method=AcquisitionMethod.PURCHASE)
    public = factories.row_rights(path=AcquisitionPath.PUBLIC_SOURCE)
    found = disclosure(with_rights(facts, bought, public))["eu_ai_act_article_53_1_d"]
    sources = found["2. List of data sources"]  # type: ignore[index]
    assert sources["2.2.2 Private datasets obtained from other third parties"]["documents"] == 1
    assert sources["2.1 Publicly available datasets"]["documents"] == 1


def test_the_card_and_disclosure_name_the_span_checker_its_second_opinion_and_what_it_did_not_read(
    tmp_path: Path,
) -> None:
    facts = with_sets(tmp_path)
    spans = SpansSummary(
        checkers={"lettucedect-v2-qwen-2b@main": "Apache-2.0"},
        second_opinions={"hhem-2.1-open@abc": "Apache-2.0"},
        checked={"en": 3},
        unchecked={"ko": 2},
    )
    spanned = with_set_facts(facts, spans=spans)
    card = flat_card(spanned)
    assert "a span checker, lettucedect-v2-qwen-2b@main (Apache-2.0), read each pair's answer" in card
    assert "3 pairs here passed it (3 in en)" in card
    assert "only when hhem-2.1-open@abc (Apache-2.0) also found its answer unsupported" in card
    assert "2 pairs were not read by one (2 in ko)" in card
    assert disclosure(spanned)["synthetic_data"]["span_checker"] == spans.model_dump(mode="json")  # type: ignore[index]
    assert "span checker" not in flat_card(facts)
    assert disclosure(facts)["synthetic_data"]["span_checker"] is None  # type: ignore[index]


def test_cards_handle_multimodal_vetting_visual_decontamination_set_assets_and_trainer_notes(
    tmp_path: Path,
) -> None:
    from chaos_to_model.export.decontamination import Decontamination, SetScreen, VisualScreen  # noqa: PLC0415

    base = with_sets(tmp_path)
    # TRL card must not include the mlx-lm valid.jsonl note
    assert "mlx-lm reads the validation split" not in flat_card(base)
    assert "mlx-lm reads the validation split" in flat_card(with_set_facts(base, trainer="mlx"))

    # Staged set assets (even with corpus image_count == 0) trigger image modalities and verifier note
    staged = ExportFile(path="assets/abc.png", sha256="a" * 64, bytes=128, rows=None)
    decontam = Decontamination(
        targets=2,
        sets={"sft": SetScreen(screened=5, removed=0, long=0)},
        hits=(),
        visual=VisualScreen(targets=2, screened=4, removed=1, hits=()),
    )
    vetting = {
        "vetted": 10,
        "trivial": 1,
        "unnecessary": 2,
        "visual_unnecessary": 3,
        "prose_unnecessary": 1,
        "difficulty_band": 2,
        "rl_trivial": 1,
        "rl_visual_unnecessary": 3,
        "preference_visual_unnecessary": 2,
    }
    mm = with_set_facts(
        base,
        trainer="mlx-vlm",
        assets=(staged,),
        vetting=vetting,
        decontamination=decontam,
    )
    card_raw = dataset_card(mm)
    assert "- image-text-to-text\n" in card_raw
    card = " ".join(card_raw.split())
    assert "mlx-lm reads the validation split" not in card
    assert "Multimodal sets stage images under `assets/` alongside JSONL/Parquet rows." in card
    for token in (
        "`exact`, `numeric`, `bbox_iou`, and `anls`",
        "3 it answered with a blank image (`visual_unnecessary`)",
        "1 it answered from the figure alone (`prose_unnecessary`)",
        "2 fell outside the rollout difficulty band (`difficulty_band`)",
        "4 withheld",
        "2 withheld",
        "A visual screen (`c2m.decontaminate-visual/1`",
        "removed 1.",
    ):
        assert token in card, token

    art53 = disclosure(mm)["eu_ai_act_article_53_1_d"]
    general = art53["1. General information"]  # type: ignore[index]
    info = general["1.3 Modalities, overall training data size and other characteristics"]
    assert info["modalities"] == ["text", "image"]
    assert info["images"] == 1
