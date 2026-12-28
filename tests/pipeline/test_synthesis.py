import json
from collections.abc import Generator as Yields
from pathlib import Path
from typing import Any

import pytest

from chaos_to_model.adapters.generator import Generator
from chaos_to_model.config import CompletionConfig, ExportProfile, WorkspaceConfig
from chaos_to_model.core.curation import SEPARATOR
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.core.rights import RightsStatus
from chaos_to_model.pipeline.runner import RunReport
from chaos_to_model.store.arrow import table_to_rows
from chaos_to_model.store.rows import ContextRow, ObjectRow, QaPairRow, SyntheticTextRow
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from chaos_to_model.synthesis import memo
from chaos_to_model.synthesis.contexts import ContextStage
from chaos_to_model.workspace import Workspace
from tests.curation import assert_rights, curate, reparse
from tests.pipeline.helpers import executed, run
from tests.stub_chat import ChatStub, stub_chat
from tests.synthesis import (
    BRIDGE,
    EMAIL,
    ESSAY,
    HELD_OUT_CLUSTER,
    PHONE,
    RECIPES,
    RESEARCH_WITHOUT_ENTIGRAPH,
    SOLVE,
    T1_TEXTS,
    configure,
    grounded,
    misbehaving,
    synthesis_library,
)

PROFILES = {"public": ExportProfile(), "research": WorkspaceConfig().exports["research"]}


@pytest.fixture
def settings() -> WorkspaceConfig:
    return WorkspaceConfig()


@pytest.fixture
def names(tmp_path: Path, settings: WorkspaceConfig) -> dict[str, str]:
    return synthesis_library(tmp_path / "library", settings)


@pytest.fixture
def root(tmp_path: Path, names: dict[str, str]) -> Path:
    del names
    return tmp_path / "library"


def test_the_held_out_library_holds_out_the_works_it_names(tmp_path: Path) -> None:
    root = tmp_path / "library"
    names = synthesis_library(root, WorkspaceConfig(cluster=HELD_OUT_CLUSTER))
    drawn = dict(connect(TableStore(root)).execute("select doc_sha256, split from current_works").fetchall())
    assert {name: drawn[doc] for name, doc in names.items()} == {
        "book": "validation",
        "essay": "train",
        "notes": "validation",
        "report": "train",
        "unknown": "test",
    }


def cut(root: Path, settings: WorkspaceConfig) -> dict[str, int]:
    return synthesized(run(root, ContextStage(settings.synthesis, PROFILES), config=settings))


def contexts(root: Path, profile: str | None = None) -> list[ContextRow]:
    table = connect(TableStore(root)).execute(
        "select * from current_contexts where coalesce(?, profile) = profile order by doc_sha256, context_no",
        [profile],
    )
    return table_to_rows(table.to_arrow_table(), ContextRow)


def test_contexts_hold_the_profiles_redacted_kept_text(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    cut(root, settings)
    text = "\n".join(context.text for context in contexts(root, "research"))
    assert EMAIL not in text
    assert PHONE not in text
    assert "[EMAIL]" in text
    assert "[PHONE]" in text
    assert "Chapter One 1. Chapter Two 9." not in text, "a table of contents is dropped"
    assert "presses, 1; pamphlets, 9" not in text, "an index is dropped"
    essay = [context for context in contexts(root, "research") if context.doc_sha256 == names["essay"]]
    assert sum(context.redactions for context in essay) == 2
    assert all(
        len(context.text) <= settings.synthesis.context_chars or len(context.block_ids) == 1
        for context in essay
    ), "a passage packs blocks up to the size, and a longer block is a passage alone"


def test_contexts_come_only_from_documents_the_profile_exports(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    cut(root, settings)
    public = {context.doc_sha256 for context in contexts(root, "public")}
    research = {context.doc_sha256 for context in contexts(root, "research")}
    assert names["unknown"] not in public
    assert names["unknown"] in research
    assert {names["book"], names["notes"]} <= public


def test_a_context_knows_its_blocks_language_and_policy(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    cut(root, settings)
    for context in contexts(root):
        assert len(context.block_ids) == len(context.block_starts) >= 1
        assert context.block_starts[0] == 0
        assert all(
            context.text[start - len(SEPARATOR) : start] == SEPARATOR for start in context.block_starts[1:]
        )
        assert context.policy == digest_of(PROFILES[context.profile].view)
        assert context.chars == len(context.text) >= settings.synthesis.min_context_chars
    notes = [context for context in contexts(root) if context.doc_sha256 == names["notes"]]
    assert {context.language for context in notes} == {"ko"}


def test_a_second_pass_executes_nothing(root: Path, settings: WorkspaceConfig) -> None:
    assert cut(root, settings)["contexts"] > 0
    assert cut(root, settings)["contexts"] == 0


def test_a_rights_change_retires_a_documents_contexts(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    cut(root, settings)
    assert_rights(root, names["notes"], RightsStatus.UNKNOWN)
    cut(root, settings)
    assert names["notes"] not in {context.doc_sha256 for context in contexts(root, "public")}
    assert names["notes"] in {context.doc_sha256 for context in contexts(root, "research")}


def test_a_recomposed_document_has_no_contexts_until_it_is_cut_again(
    root: Path, names: dict[str, str], settings: WorkspaceConfig
) -> None:
    cut(root, settings)
    reparse(root, names["essay"], ESSAY.replace("travelled", "went"), config=settings)
    assert curate(root, settings).exit_code == 0
    assert names["essay"] not in {context.doc_sha256 for context in contexts(root)}
    cut(root, settings)
    essay = [context for context in contexts(root) if context.doc_sha256 == names["essay"]]
    assert essay
    assert all("went" in context.text for context in essay)


def current[R: ObjectRow](root: Path, table: str, model: type[R]) -> list[R]:
    rows = connect(TableStore(root)).table(f"current_{table}").order("id")
    return table_to_rows(rows.to_arrow_table(), model)


def rephrased(root: Path) -> list[SyntheticTextRow]:
    return [text for text in current(root, "synthetic_texts", SyntheticTextRow) if text.recipe == "rephrase"]


def synthesized(report: RunReport) -> dict[str, int]:
    assert report.exit_code == 0, report
    return executed(report)


@pytest.fixture
def stub() -> Yields[ChatStub]:
    with stub_chat(grounded, models=["stub/model", "stub/other"]) as running:
        yield running


def test_synthesize_makes_accepted_candidates_of_every_recipe(root: Path, stub: ChatStub) -> None:
    report = configure(root, stub).synthesize()
    assert synthesized(report)["synthesize"] > 0
    texts = current(root, "synthetic_texts", SyntheticTextRow)
    pairs = current(root, "qa_pairs", QaPairRow)
    assert {text.recipe for text in texts if text.accepted} == {"rephrase", "entigraph"}
    assert [pair for pair in pairs if pair.accepted]
    assert all(text.seed > 0 and text.generator_model == "stub/model" for text in texts)


def test_the_generator_never_sees_a_redacted_value(root: Path, stub: ChatStub) -> None:
    configure(root, stub).synthesize()
    sent = json.dumps(stub.requests, ensure_ascii=False)
    assert "[EMAIL]" in sent
    assert EMAIL not in sent
    assert PHONE not in sent


def test_a_second_synthesize_executes_nothing_and_asks_nothing(root: Path, stub: ChatStub) -> None:
    workspace = configure(root, stub)
    workspace.synthesize()
    asked = len(stub.requests)
    assert synthesized(workspace.synthesize()) == {"contexts": 0, "synthesize": 0}
    assert len(stub.requests) == asked


def test_a_verification_change_reruns_every_unit_without_a_model_call(root: Path, stub: ChatStub) -> None:
    configure(root, stub).synthesize()
    before = {text.producer for text in rephrased(root)}
    asked = len(stub.requests)
    stricter = RECIPES.replace('kind = "rephrase"', 'kind = "rephrase"\nmax_copy = 0.0')
    assert synthesized(configure(root, stub, recipes=stricter).synthesize())["synthesize"] > 0
    assert len(stub.requests) == asked, "every reply came from the memo"
    assert before.isdisjoint(text.producer for text in rephrased(root)), "every rephrasing was checked again"


def test_raising_a_share_only_adds_units(root: Path, stub: ChatStub) -> None:
    half = configure(root, stub, recipes=RECIPES.replace("share = 1.0", "share = 0.5")).synthesize()
    full = configure(root, stub).synthesize()
    [first] = [stage for stage in half.stages if stage.name == "synthesize"]
    [second] = [stage for stage in full.stages if stage.name == "synthesize"]
    assert second.cached == first.executed


def test_a_new_generator_model_regenerates(root: Path, stub: ChatStub) -> None:
    configure(root, stub).synthesize()
    configure(root, stub, model="stub/other").synthesize()
    assert stub.calls["stub/other"] == stub.calls["stub/model"] > 0
    models = {text.generator_model for text in current(root, "synthetic_texts", SyntheticTextRow)}
    assert models == {"stub/other"}


def test_a_reply_inventing_an_email_is_stored_and_rejected(root: Path) -> None:

    def leak(reply: dict[str, Any]) -> dict[str, Any]:
        return {**reply, "content": reply["content"] + " Write to leak@example.org."}

    with stub_chat(misbehaving(leak), models=["stub/model"]) as leaky:
        configure(root, leaky).synthesize()
    leaked = rephrased(root)
    assert leaked
    for text in leaked:
        assert not text.accepted
        assert [check.detail for check in text.checks if check.name == "personal_data"] == ["email"]


def test_qa_lineage_narrows_to_the_evidence_blocks(root: Path, names: dict[str, str], stub: ChatStub) -> None:
    configure(root, stub).synthesize()
    [context] = [context for context in contexts(root, "research") if context.doc_sha256 == names["report"]]
    assert context.pages == (1, 2)
    pairs = [
        pair
        for pair in current(root, "qa_pairs", QaPairRow)
        if pair.doc_sha256 == names["report"] and pair.accepted
    ]
    assert pairs
    for pair in pairs:
        pages = {source.page for source in pair.lineage.sources}
        assert pages == {1}, "the evidence is on the first page"
        assert all(source.bbox is not None for source in pair.lineage.sources)


def test_limit_samples_every_recipe_and_the_next_run_resumes(root: Path, stub: ChatStub) -> None:
    workspace = configure(root, stub)
    first = synthesized(workspace.synthesize(limit=3))
    assert first["synthesize"] == 3
    heads = connect(TableStore(root)).execute("select key from t_heads where entity = 'synthesis'").fetchall()
    assert sorted(key.split(":")[0] for (key,) in heads) == ["entigraph", "qa", "rephrase"]
    assert synthesized(workspace.synthesize())["synthesize"] > 0
    assert synthesized(workspace.synthesize()) == {"contexts": 0, "synthesize": 0}


def test_a_dead_server_trips_the_breaker_and_the_next_run_resumes(root: Path, stub: ChatStub) -> None:
    workspace = configure(root, stub)
    stub.down()
    report = workspace.synthesize()
    [stage] = [stage for stage in report.stages if stage.name == "synthesize"]
    assert stage.tripped
    assert report.exit_code == 1
    stub.status = None
    assert synthesized(workspace.synthesize())["synthesize"] > 0


def test_a_generator_that_does_not_serve_its_model_stops_before_any_unit(root: Path, stub: ChatStub) -> None:
    with pytest.raises(ConfigError, match=r"generator.*does not list stub/missing"):
        configure(root, stub, model="stub/missing").synthesize()
    assert not stub.requests


def test_removing_a_recipe_retires_its_candidates(root: Path, stub: ChatStub) -> None:
    configure(root, stub).synthesize()
    without = RECIPES.split("[recipes.entigraph]", maxsplit=1)[0] + RESEARCH_WITHOUT_ENTIGRAPH
    configure(root, stub, recipes=without).synthesize()
    assert {text.recipe for text in current(root, "synthetic_texts", SyntheticTextRow)} == {"rephrase"}


def test_nothing_selected_means_nothing_to_do(root: Path, stub: ChatStub) -> None:
    report = configure(root, stub, recipes=RECIPES.replace("share = 1.0", "share = 0.0")).synthesize()
    assert synthesized(report)["synthesize"] == 0
    assert not stub.requests


def test_a_workspace_from_before_phase_3_synthesizes_with_the_default_recipes(
    root: Path, stub: ChatStub
) -> None:
    (root / "c2m.toml").write_text("[ingest]\nfollow_symlinks = false\n")
    recipes = tuple(Workspace.open(root).config.recipes)
    assert recipes == ("qa", "spa", "focal", "dialogue", "bridge", "solve", "entigraph")
    (root / "c2m.toml").write_text(f'[generator]\nbase_url = "{stub.base_url}"\nmodel = "stub/model"\n')
    report = Workspace.open(root).synthesize()
    assert report.exit_code == 0


def test_the_report_counts_selection_outcomes_rejections_and_tokens(root: Path, stub: ChatStub) -> None:
    workspace = configure(root, stub)
    before = {recipe.recipe: recipe for recipe in workspace.synthesis_report().recipes}
    assert all(recipe.selected == recipe.done == recipe.candidates == 0 for recipe in before.values()), (
        "nothing is selected before passages are cut"
    )
    assert all(recipe.diversity is None for recipe in before.values())
    workspace.synthesize()
    report = workspace.synthesis_report()
    assert report.generator == f"stub/model@unpinned at {stub.base_url}"
    for recipe in report.recipes:
        assert recipe.done == recipe.selected, recipe
        assert recipe.candidates == recipe.accepted + sum(recipe.rejections.values()), recipe
        assert recipe.completion_tokens > 0
        assert recipe.diversity is not None
        assert 0.0 < recipe.diversity <= 1.0
    [qa] = [recipe for recipe in report.recipes if recipe.recipe == "qa"]
    assert set(qa.rejections) <= {"unique", "short_answer", "evidence", "numbers", "language"}


def test_synthesize_closes_its_generator(root: Path, stub: ChatStub, monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[Generator] = []

    class Tracked(Generator):
        def __init__(self, config: CompletionConfig) -> None:
            super().__init__(config)
            opened.append(self)

    monkeypatch.setattr(memo, "Generator", Tracked)
    configure(root, stub, recipes=RECIPES.replace("share = 1.0", "share = 0.5")).synthesize()
    assert opened
    assert all(client.closed for client in opened)


def test_the_report_says_why_nothing_is_selected(root: Path, stub: ChatStub) -> None:
    before = {recipe.recipe: recipe for recipe in configure(root, stub).synthesis_report().recipes}
    assert before["qa"].reason == "no passage is cut yet: run `c2m synthesize`"
    assert before["qa"].admitted > 0
    nothing = (
        RECIPES.replace("[recipes.qa]", '[recipes.qa]\nsource = "licensed"')
        + '[exports.licensed]\nrights = ["licensed"]\n'
        + RESEARCH_WITHOUT_ENTIGRAPH.replace(
            'recipes = ["qa", "rephrase"]', 'recipes = ["rephrase", "entigraph"]'
        )
    )
    workspace = configure(root, stub, recipes=nothing)
    workspace.synthesize()
    report = {recipe.recipe: recipe for recipe in workspace.synthesis_report().recipes}
    assert report["qa"].admitted == 0
    assert report["qa"].reason is not None
    assert report["qa"].reason.startswith("profile 'licensed' admits no document: rights:")
    assert report["rephrase"].reason is None
    none = configure(root, stub, recipes=RECIPES.replace("share = 1.0", "share = 0.0"))
    zero = {recipe.recipe: recipe for recipe in none.synthesis_report().recipes}
    assert zero["qa"].reason == f"share 0.0 selects none of {zero['qa'].passages} passages"


def roles(stub: ChatStub, *, deep: str | None, qa_role: str = "bulk") -> str:
    deep_table = (
        "" if deep is None else f'[generators.deep]\nbase_url = "{stub.base_url}"\nmodel = "{deep}"\n'
    )
    recipes = RECIPES.replace('kind = "qa"', f'kind = "qa"\ngenerator = "{qa_role}"')
    return f'[generator]\nbase_url = "{stub.base_url}"\nmodel = "stub/model"\n{deep_table}{recipes}'


def test_a_recipe_of_the_deep_role_is_written_by_the_deep_generator(root: Path, stub: ChatStub) -> None:
    (root / "c2m.toml").write_text(roles(stub, deep="stub/other", qa_role="deep"))
    assert synthesized(Workspace.open(root).synthesize())["synthesize"] > 0
    pairs = current(root, "qa_pairs", QaPairRow)
    texts = current(root, "synthetic_texts", SyntheticTextRow)
    assert pairs
    assert {pair.generator_model for pair in pairs} == {"stub/other"}
    assert {text.generator_model for text in texts} == {"stub/model"}, "the other recipes are bulk"
    assert stub.calls["stub/other"] == len({pair.generation_id for pair in pairs})


def test_a_role_no_recipe_asks_changes_no_unit(root: Path, stub: ChatStub) -> None:
    configure(root, stub).synthesize()
    (root / "c2m.toml").write_text(roles(stub, deep="stub/other"))
    assert synthesized(Workspace.open(root).synthesize()) == {"contexts": 0, "synthesize": 0}


def test_a_deep_generator_that_does_not_serve_its_model_stops_before_any_unit(
    root: Path, stub: ChatStub
) -> None:
    (root / "c2m.toml").write_text(roles(stub, deep="stub/absent", qa_role="deep"))
    with pytest.raises(ConfigError, match=r"the deep generator is not ready"):
        Workspace.open(root).synthesize()
    assert not stub.requests


def test_spa_focal_and_dialogue_make_accepted_corpus_text(root: Path, stub: ChatStub) -> None:
    assert synthesized(configure(root, stub, recipes=T1_TEXTS).synthesize())["synthesize"] > 0
    texts = current(root, "synthetic_texts", SyntheticTextRow)
    accepted = {text.recipe for text in texts if text.accepted}
    assert accepted == {"spa", "focal", "dialogue"}, [
        (text.recipe, [check for check in text.checks if not check.passed])
        for text in texts
        if not text.accepted
    ]
    assert {text.kind for text in texts} == {"spa", "focal", "dialogue"}
    focal = next(text for text in texts if text.recipe == "focal" and text.accepted)
    question, answer = focal.text.rsplit("\n", 2)[-2:]
    assert question.endswith("?")
    assert answer


def test_solve_works_problems_where_a_passage_states_a_procedure(root: Path, stub: ChatStub) -> None:
    (root / "c2m.toml").write_text(
        roles(stub, deep="stub/other") + SOLVE.replace("[recipes.solve]", '[recipes.solve]\nkind = "solve"')
    )
    assert synthesized(Workspace.open(root).synthesize())["synthesize"] > 0
    pairs = [pair for pair in current(root, "qa_pairs", QaPairRow) if pair.recipe == "solve"]
    accepted = [pair for pair in pairs if pair.accepted]
    assert accepted, [pair.checks for pair in pairs]
    assert {pair.generator_model for pair in accepted} == {"stub/other"}, "the deep generator solves"
    assert all(pair.short_answer is not None for pair in accepted), "the stub's answers are the passage's"
    assert stub.calls["stub/model"] > 0, "the bulk generator, here [generator], classified the passages"


def test_a_bridge_joins_two_passages_of_one_split_that_name_an_entity(
    root: Path, names: dict[str, str], stub: ChatStub
) -> None:
    workspace = configure(root, stub, recipes=BRIDGE)
    assert synthesized(workspace.synthesize())["synthesize"] > 0
    pairs = [pair for pair in current(root, "qa_pairs", QaPairRow) if pair.recipe == "bridge"]
    accepted = [pair for pair in pairs if pair.accepted]
    assert {pair.checks[-1].name for pair in pairs if not pair.accepted} == {"partner"}
    assert len(accepted) == 2, "each chapter, joined to the other"
    assert {pair.context_id for pair in accepted} == {pair.partner_context_id for pair in accepted}
    for bridge in accepted:
        assert (bridge.doc_sha256, bridge.partner_doc_sha256) == (names["book"], names["book"])
        assert bridge.facets[0].value == "Chapter", "each chapter's passage opens with its heading"
        assert bridge.partner_evidence
    assert workspace.vet().exit_code == 0
    checked = workspace.sql(
        'select distinct "check".name from current_vettings where candidate_id in (?, ?)',
        [pair.id for pair in accepted],
    )
    assert checked is not None
    assert {name for (name,) in checked.fetchall()} <= {"answerable_without"}, "no_shortcut asked necessary's"


def test_the_report_measures_collapse_volume_and_cost(root: Path, stub: ChatStub) -> None:
    workspace = configure(root, stub, recipes=T1_TEXTS)
    workspace.synthesize()
    report = workspace.synthesis_report()
    recipes = {recipe.recipe: recipe for recipe in report.recipes}
    for recipe in recipes.values():
        assert recipe.opening_repeat is not None
        assert 0.0 <= recipe.opening_repeat <= 1.0
        assert recipe.self_bleu is not None
        assert recipe.synthetic_tokens > 0
    assert recipes["spa"].templates is not None
    assert 0.0 < recipes["spa"].templates <= 1.0
    assert recipes["dialogue"].templates is not None
    assert recipes["focal"].templates is None, "a share of fixed frames, for spa and dialogue"
    assert report.source_tokens > 0
    [cost] = report.costs
    assert (cost.model, cost.usd) == ("stub/model@unpinned", None)
    assert cost.requests == len(stub.requests)
    assert cost.completion_tokens > 0
