# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import json
from collections import Counter
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlcroissant as mlc
import pyarrow.parquet as pq
import pytest

from chaos_to_model.adapters.signing import generate_key
from chaos_to_model.config import WorkspaceConfig
from chaos_to_model.core.curation import SensitivityLevel
from chaos_to_model.export import verifier
from chaos_to_model.export.bundle import ExportResult
from chaos_to_model.workspace import Workspace
from tests.stub_chat import stub_chat
from tests.synthesis import BRIDGE, SOLVE, T1_TEXTS, configure, grounded, synthesis_library


@dataclass(frozen=True)
class Library:
    root: Path
    names: dict[str, str]
    key: Path
    config: str

    def workspace(self) -> Workspace:
        return Workspace.open(self.root)


def synthesize(root: Path) -> Library:
    names = synthesis_library(root, WorkspaceConfig())
    key = root.parent / "keys" / "signing-key.pem"
    generate_key(key)
    with stub_chat(grounded) as stub:
        report = configure(root, stub, signing_key=key).synthesize()
    assert report.exit_code == 0, report
    return Library(root, names, key, (root / "c2m.toml").read_text())


@pytest.fixture(scope="module")
def shared(tmp_path_factory: pytest.TempPathFactory) -> Library:
    return synthesize(tmp_path_factory.mktemp("shared") / "library")


@pytest.fixture
def library(tmp_path: Path) -> Library:
    return synthesize(tmp_path / "library")


def rows(result: ExportResult) -> list[dict[str, Any]]:
    return [
        row
        for path in sorted((result.path / "data").glob("*.parquet"))
        for row in pq.read_table(path).to_pylist()
    ]


def synthetic(result: ExportResult) -> list[dict[str, Any]]:
    return [row for row in rows(result) if row["synthesis"] is not None]


def test_research_exports_synthetic_rows_and_public_lists_no_recipes(shared: Library) -> None:
    workspace = shared.workspace()
    research = workspace.export("research")
    made = synthetic(research)
    assert made
    assert {row["synthesis"]["kind"] for row in made} == {"rephrase", "entigraph"}
    assert all(row["split"] == "train" for row in made)
    assert all(row["synthesis"]["source_ids"] and row["synthesis"]["seed"] is not None for row in made)
    assert {
        (row["synthesis"]["generator_license"], row["synthesis"]["derivative_clause"]) for row in made
    } == {("Apache-2.0", False)}, "the generator's license, from [generator]"
    assert not synthetic(workspace.export("public"))


def test_synthetic_rows_have_null_metadata(shared: Library) -> None:
    result = shared.workspace().export("research")
    assert synthetic(result)
    assert all(row["metadata"] is None for row in synthetic(result))
    assert all(row["metadata"] is not None for row in rows(result) if row["synthesis"] is None)


def test_synthetic_rows_stay_within_their_share(shared: Library) -> None:
    exported = rows(shared.workspace().export("research"))
    made = sum(row["chars"] for row in exported if row["synthesis"] is not None and row["split"] == "train")
    real = sum(row["chars"] for row in exported if row["synthesis"] is None and row["split"] == "train")
    assert 0 < made <= real, "a share of 0.5 lets synthetic text match the real text, no more"


def test_a_synthetic_row_follows_its_documents_real_rows(shared: Library) -> None:
    exported = rows(shared.workspace().export("research"))
    for doc in {row["doc_sha256"] for row in exported}:
        kinds = [row["synthesis"] is not None for row in exported if row["doc_sha256"] == doc]
        assert kinds == sorted(kinds)


def test_a_reexport_is_unchanged(shared: Library) -> None:
    workspace = shared.workspace()
    first, second = workspace.export("research"), workspace.export("research")
    assert second.unchanged
    assert first.export_id == second.export_id


def test_a_document_no_longer_admitted_takes_its_synthetic_rows_with_it(library: Library) -> None:
    workspace = library.workspace()
    essay = library.names["essay"]
    assert any(row["doc_sha256"] == essay for row in synthetic(workspace.export("research")))
    workspace.set_sensitivity(essay, SensitivityLevel.PRIVATE, note="a test of admission at export time")
    assert not any(row["doc_sha256"] == essay for row in rows(workspace.export("research")))


RESEARCH = """
[exports.research]
rights = ["public-domain", "open-license", "licensed", "unknown"]
sensitivity = ["public", "personal"]
recipes = ["qa", "rephrase", "entigraph"]
abstain_share = 1.0
"""


@contextmanager
def configured(library: Library, config: str) -> Generator[Workspace]:
    (library.root / "c2m.toml").write_text(config)
    try:
        yield Workspace.open(library.root)
    finally:
        (library.root / "c2m.toml").write_text(library.config)


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_research_exports_every_set_with_its_sidecar_and_verifier(shared: Library) -> None:
    with configured(shared, shared.config + RESEARCH) as workspace:
        result = workspace.export("research")
        verified = workspace.verify_export(result.path)
    assert set(result.sets) == {"sft", "preference", "rl"}
    for kind, count in result.sets.items():
        folder = result.path / kind
        written = [row for path in sorted(folder.glob("*.jsonl")) for row in lines(path)]
        assert len(written) == count > 0
        meta = pq.read_table(folder / "meta.parquet").to_pylist()
        assert sorted(row["id"] for row in meta) == sorted(row["id"] for row in written)
        assert all(row["synthesis"]["kind"] == "qa" for row in meta)
    sft = lines(result.path / "sft" / "train.jsonl")
    assert all(list(row) == ["id", "prompt", "completion"] for row in sft)
    assert (result.path / "rl" / "verifier.py").read_bytes() == Path(verifier.__file__).read_bytes()
    assert verified.files > len(result.sets) * 2


def test_a_preference_set_is_balanced(shared: Library) -> None:
    with configured(shared, shared.config + RESEARCH) as workspace:
        result = workspace.export("research")
    meta = pq.read_table(result.path / "preference" / "meta.parquet").to_pylist()
    variants = Counter(row["variant"] for row in meta)
    assert variants["prefer_answer"] == variants["prefer_abstain"] > 0


def test_an_mlx_profile_writes_mlx_lm_loras_shapes(shared: Library) -> None:
    profile = (
        '\n[exports.mlx]\nrights = ["unknown", "public-domain", "open-license"]\n'
        'recipes = ["qa"]\ntrainer = "mlx"\nabstain_share = 1.0\n'
    )
    with configured(shared, shared.config + RESEARCH + profile) as workspace:
        result = workspace.export("mlx")
    assert all(list(row) == ["id", "messages"] for row in lines(result.path / "sft" / "train.jsonl"))
    preference = lines(result.path / "preference" / "train.jsonl")
    assert preference
    assert all(list(row) == ["id", "system", "prompt", "chosen", "rejected"] for row in preference)
    assert not synthetic(result), "a profile that lists only qa adds no corpus rows"


def test_a_profile_without_qa_recipes_writes_no_sets(shared: Library) -> None:
    profile = (
        '\n[exports.texts]\nrights = ["unknown", "public-domain", "open-license"]\nrecipes = ["rephrase"]\n'
    )
    with configured(shared, shared.config + RESEARCH + profile) as workspace:
        result = workspace.export("texts")
    assert result.sets == {}
    assert not (result.path / "sft").exists()


def test_listed_recipes_with_nothing_current_are_reported(tmp_path: Path) -> None:
    root = tmp_path / "library"
    synthesis_library(root, WorkspaceConfig())
    key = tmp_path / "keys" / "signing-key.pem"
    generate_key(key)
    (root / "c2m.toml").write_text(f'[signing]\nkey = "{key}"\n')
    result = Workspace.open(root).export("research")
    assert result.missing_recipes == ("bridge", "dialogue", "entigraph", "focal", "qa", "solve", "spa")
    assert result.sets == {}


def test_the_croissant_card_of_a_synthesized_export_validates_and_reads_back(shared: Library) -> None:
    with configured(shared, shared.config + RESEARCH) as workspace:
        result = workspace.export("research")
    assert set(result.sets) == {"sft", "preference", "rl"}
    dataset = mlc.Dataset(jsonld=str(result.path / "croissant.json"))
    assert dataset.metadata.ctx.issues.errors == set()
    assert dataset.metadata.ctx.issues.warnings == set()
    for kind, count in result.sets.items():
        assert len(list(dataset.records(kind))) == count
    corpus = list(dataset.records("corpus"))
    assert sum(1 for row in corpus if row["corpus/split"] == b"train") >= len(synthetic(result))


def test_a_profile_that_lists_no_recipes_names_those_with_output_it_could_include(shared: Library) -> None:
    none = "\n[exports.research]\nrecipes = []\n"
    with configured(shared, shared.config.split("[recipes.qa]")[0] + none) as workspace:
        result = workspace.export("research")
    assert result.unlisted_recipes == ("entigraph", "qa", "rephrase")
    assert not synthetic(result)


def test_output_cut_under_an_older_view_is_reported_missing_not_dropped_silently(shared: Library) -> None:
    stricter = RESEARCH.replace(
        'recipes = ["qa", "rephrase", "entigraph"]',
        'recipes = ["qa", "rephrase", "entigraph"]\ndrop_sections = ["front", "toc", "index", "references"]',
    )
    with configured(shared, shared.config + stricter) as workspace:
        result = workspace.export("research")
    assert result.missing_recipes == ("entigraph", "qa", "rephrase")
    assert not synthetic(result)


def test_rows_of_a_generator_role_name_that_models_license(library: Library) -> None:
    with stub_chat(grounded, models=["stub/model", "stub/deep"]) as stub:
        deep = f'[generators.deep]\nbase_url = "{stub.base_url}"\nmodel = "stub/deep"\nlicense = "MIT"\n'
        recipes = library.config.split("[recipes.qa]", 1)[1].replace(
            'kind = "rephrase"', 'kind = "rephrase"\ngenerator = "deep"'
        )
        configure(library.root, stub, signing_key=library.key, recipes=f"{deep}[recipes.qa]{recipes}")
        assert library.workspace().synthesize().exit_code == 0
    result = library.workspace().export("research")
    synthetic = json.loads((result.path / "disclosure.json").read_text())["synthetic_data"]
    assert synthetic["generator_licenses"] == {
        "stub/model@unpinned": "Apache-2.0",
        "stub/deep@unpinned": "MIT",
    }
    assert synthetic["generators"] == ["stub/deep@unpinned", "stub/model@unpinned"]
    licensed = {
        row["synthesis"]["generator_model"]: row["synthesis"]["generator_license"]
        for row in rows(result)
        if row["synthesis"]
    }
    assert licensed["stub/deep"] == "MIT"


def resynthesized(library: Library, recipes: str) -> ExportResult:
    with stub_chat(grounded) as stub:
        configure(library.root, stub, signing_key=library.key, recipes=recipes)
        assert library.workspace().synthesize().exit_code == 0
    return library.workspace().export("research")


def test_phase_5s_text_recipes_export_as_corpus_rows(library: Library) -> None:
    made = synthetic(resynthesized(library, T1_TEXTS))
    assert {row["synthesis"]["kind"] for row in made} == {"spa", "focal", "dialogue"}


def test_a_worked_problem_is_an_answer_and_an_exact_task(library: Library) -> None:
    result = resynthesized(library, SOLVE)
    made = {kind: lines(result.path / kind / "train.jsonl") for kind in ("sft", "rl")}
    assert made["sft"]
    assert made["rl"]
    assert any("\nThe answer is " in row["completion"][0]["content"] for row in made["sft"]), "worked"
    assert all(row["answer"].isdigit() for row in made["rl"]), "the final answer, which the passage states"


def test_a_bridge_is_asked_of_both_its_passages(library: Library) -> None:
    result = resynthesized(library, BRIDGE)
    rl = lines(result.path / "rl" / "train.jsonl")
    assert len(rl) == 1, "the stub asks both of the book's bridges one question: the second is a repeat"
    manifest = json.loads((result.path / "manifest.json").read_text())
    assert manifest["summary"]["sets"]["questions"] == {"repeated": 1}
    assert all(row["prompt"][1]["content"].startswith("Passage 1:\n\n") for row in rl)
    meta = pq.read_table(result.path / "rl" / "meta.parquet").to_pylist()
    assert all(len(row["context_ids"]) == 2 for row in meta)
    variants = result.path / "rl" / "variants.jsonl"
    assert not variants.exists() or not lines(variants)


def test_the_article_53_sources_count_every_character_once(shared: Library) -> None:
    result = shared.workspace().export("research")
    disclosed = json.loads((result.path / "disclosure.json").read_text())
    sources = disclosed["eu_ai_act_article_53_1_d"]["2. List of data sources"]
    assert sources["2.5 Synthetic data"]["characters"] > 0
    assert sum(heading["characters"] for heading in sources.values()) == disclosed["content"]["characters"]


def test_unjudged_research_export_populates_empty_judge_summary_while_quick_stays_none(
    shared: Library,
) -> None:
    quick_cfg = (
        '\n[exports.quick]\nrights = ["public-domain", "open-license", "licensed", "unknown"]\n'
        'sensitivity = ["public", "personal"]\nrecipes = ["qa"]\njudge = false\n'
    )
    with configured(shared, shared.config + RESEARCH + quick_cfg) as workspace:
        research = workspace.export("research")
        quick = workspace.export("quick")
    assert research.judge is not None
    assert research.judge.judges == ()
    assert research.judge.trusted == ()
    assert sum(research.judge.ungated.values()) > 0
    assert quick.judge is None
    card = " ".join((research.path / "README.md").read_text().split())
    assert "No model judged the rows" in card
    disclosed = json.loads((research.path / "disclosure.json").read_text())["synthetic_data"]
    assert disclosed["verification"] == "deterministic checks only; no model judged the rows"
