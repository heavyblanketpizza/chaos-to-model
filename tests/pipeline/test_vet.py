# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import io
import json
import shutil
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest
from PIL import Image
from typer.testing import CliRunner

from chaos_to_model.cli.app import app
from chaos_to_model.config import GeneratorConfig, VetConfig, WorkspaceConfig
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.lineage import Lineage
from chaos_to_model.core.multimodal import AssetRole
from chaos_to_model.export.sets import CLOSED_SYSTEM, RL_INSTRUCTION
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import (
    AssetRow,
    ContextRow,
    Evidence,
    Facet,
    HeadRow,
    QaPairRow,
    make_object,
    utcnow,
)
from chaos_to_model.store.tables import TableStore
from chaos_to_model.synthesis.vet import VetStage
from chaos_to_model.workspace import Workspace
from tests.pipeline.helpers import executed, inline, run
from tests.stub_chat import stub_chat
from tests.synthesis import RECIPES, configure, grounded, synthesis_library

type Responder = Callable[[Mapping[str, Any]], dict[str, Any]]


def chosen(question: str, salt: str) -> bool:
    return int(digest_of({"question": question, "salt": salt})[:2], 16) % 2 == 0


def scripted(answers: Mapping[str, str]) -> Responder:
    def respond(request: Mapping[str, Any]) -> dict[str, Any]:
        system, user = (str(message["content"]) for message in request["messages"])
        question = next((asked for asked in answers if asked in user), None)
        if question is None:
            return grounded(request)
        if system == CLOSED_SYSTEM:
            check = "answerable_without"
        elif user.endswith(RL_INSTRUCTION):
            check = "necessary"
        else:
            return grounded(request)
        return {"content": answers[question] if chosen(question, check) else "I do not know."}

    return respond


@pytest.fixture(scope="module")
def synthesized(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("vet") / "library"
    synthesis_library(root, WorkspaceConfig())
    with stub_chat(grounded) as stub:
        assert configure(root, stub).synthesize().exit_code == 0
    return root


@pytest.fixture
def library(synthesized: Path, tmp_path: Path) -> Path:
    return shutil.copytree(synthesized, tmp_path / "library")


def short_answers(workspace: Workspace) -> dict[str, str]:
    found = workspace.sql(
        "select question, short_answer from current_qa_pairs where accepted and short_answer is not null"
    )
    return dict(found.fetchall())


def test_vet_asks_each_check_once_and_an_export_keeps_failed_pairs_out_of_rl_training(library: Path) -> None:
    workspace = Workspace.open(library)
    answers = short_answers(workspace)
    titled = workspace.sql(
        "select count(*) from current_qa_pairs p join document_metadata m using (doc_sha256) "
        "where p.accepted and p.short_answer is not null and m.title is not null"
    ).fetchone()
    with stub_chat(scripted(answers)) as stub:
        workspace = configure(library, stub, recipes=RECIPES)
        before = workspace.export("research")
        ran = executed(workspace.vet())
        assert ran["vet"] == len(answers) + (titled or (0,))[0]
        assert executed(workspace.vet())["vet"] == 0, "every verdict is current"
        report = workspace.vet_report()
        after = workspace.export("research")
    assert report.checks["necessary"][0] == len(answers)
    expected = sum(chosen(question, "necessary") for question in answers)
    assert report.failed("necessary") == expected
    meta = pq.read_table(after.path / "sft" / "meta.parquet").to_pylist()
    assert {row["necessary"] for row in meta if row["variant"] == "answer"} >= {True, False}
    rl = pq.read_table(after.path / "rl" / "meta.parquet").to_pylist()
    withheld = [
        row for row in rl if row["split"] == "train" and (row["trivial"] or row["necessary"] is False)
    ]
    assert not withheld, "no training RL task from a trivial or unnecessary pair"
    assert after.sets["rl"] < before.sets["rl"]
    assert after.sets["sft"] == before.sets["sft"], "sft keeps every pair"
    card = " ".join((after.path / "README.md").read_text().split())
    assert "pairs were vetted by asking the generator their question again" in card
    tally = json.loads((after.path / "manifest.json").read_text())["summary"]["sets"]["vetting"]
    assert tally.get("rl_trivial", 0) + tally.get("rl_unnecessary", 0) > 0
    assert tally["vetted"] > 0
    assert "No pair was vetted" in " ".join((before.path / "README.md").read_text().split())


def test_vet_and_status_show_what_each_check_found(library: Path) -> None:
    runner = CliRunner()
    answers = short_answers(Workspace.open(library))
    with stub_chat(scripted(answers)) as stub:
        configure(library, stub, recipes=RECIPES)
        vetted = runner.invoke(app, ["-w", str(library), "vet"])
    assert vetted.exit_code == 0, vetted.output
    shown = runner.invoke(app, ["-w", str(library), "status", "--vet"])
    assert shown.exit_code == 0, shown.output
    output = " ".join(shown.output.split())
    assert "answerable_without" in output
    assert "evidence not needed" in output


def test_vet_without_a_generator_is_a_usage_error(library: Path) -> None:
    (library / "c2m.toml").write_text('[generator]\nbase_url = "http://127.0.0.1:9/v1"\n')
    shown = CliRunner().invoke(app, ["-w", str(library), "vet"])
    assert shown.exit_code == 2
    output = " ".join(shown.output.split())
    assert "the generator is not ready" in output
    expected_cfg = "c2m.toml" if sys.platform == "darwin" else "c2m.linux.toml"
    assert f"uncomment serve in {expected_cfg}" in output
    assert "fix [generator] in c2m.toml" in output
    assert ("mlx_lm.server" if sys.platform == "darwin" else "scripts.serve_model") in output
    assert Workspace.open(library).vet_report().checks == {}


def test_vet_whose_serve_command_is_missing_says_so(library: Path) -> None:
    config = '[generator]\nbase_url = "http://127.0.0.1:9/v1"\nserve = ["no-such-command-c2m"]\n'
    (library / "c2m.toml").write_text(config)
    shown = CliRunner().invoke(app, ["-w", str(library), "vet"])
    assert shown.exit_code == 2
    assert "its serve command 'no-such-command-c2m' is not found" in " ".join(shown.output.split())


def test_a_corrected_title_asks_answerable_without_again_and_nothing_else(library: Path) -> None:
    workspace = Workspace.open(library)
    answers = short_answers(workspace)
    with stub_chat(scripted(answers)) as stub:
        workspace = configure(library, stub, recipes=RECIPES)
        workspace.vet()
        doc, pairs = workspace.sql(
            "select p.doc_sha256, count(*) from current_qa_pairs p "
            "join document_metadata m using (doc_sha256) "
            "where p.accepted and p.short_answer is not null and m.title is not null "
            "group by 1 order by 1 limit 1"
        ).fetchone() or ("", 0)
        workspace.set_metadata(doc, title="A Corrected Title", note="checked by a test", write=False)
        asked = stub.calls["stub/model"]
        assert executed(workspace.vet())["vet"] == pairs
        assert stub.calls["stub/model"] == asked + pairs
    closed = [
        request for request in stub.requests[asked:] if request["messages"][0]["content"] == CLOSED_SYSTEM
    ]
    assert closed
    assert all("Work: A Corrected Title" in request["messages"][1]["content"] for request in closed)


def test_vet_asks_the_bulk_generator(library: Path) -> None:
    with stub_chat(lambda _: {"content": "I do not know."}, models=["stub/model", "stub/bulk"]) as stub:
        table = f'[generators.bulk]\nbase_url = "{stub.base_url}"\nmodel = "stub/bulk"\n'
        configure(library, stub, recipes=table + RECIPES)
        assert Workspace.open(library).vet().exit_code == 0
        assert set(stub.calls) == {"stub/bulk"}


def test_vet_scopes_visual_and_prose_necessary_to_matching_recipes_in_duckdb(library: Path) -> None:
    workspace = Workspace.open(library)
    tables = TableStore(library)
    ctx_rows = tables.rows("contexts", ContextRow)
    assert len(ctx_rows) >= 2
    primary_ctx, partner_ctx = ctx_rows[0], ctx_rows[1]
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (40, 120, 200)).save(buf, format="PNG")
    png = buf.getvalue()
    asset_sha = ObjectStore(library).put_bytes(png)
    lineage = Lineage(sources=(), steps=())
    asset_prod = digest_of({"vet_asset": primary_ctx.doc_sha256})
    asset_row = make_object(
        AssetRow,
        producer=asset_prod,
        lineage=lineage,
        doc_sha256=primary_ctx.doc_sha256,
        parse_id=None,
        anchor="#/pictures/0",
        role=AssetRole.FIGURE,
        asset_sha256=asset_sha,
        parent_page_sha256=None,
        mime_type="image/png",
        width=16,
        height=16,
        byte_size=len(png),
        page_no=1,
        raw_bbox=None,
        crop_bbox=None,
        page_width_pt=None,
        page_height_pt=None,
        render_dpi=None,
        caption_text="Figure 1",
        citing_element_refs=(),
        structured_html=None,
        structured_latex=None,
        structured_table_md=None,
        svg_source=None,
        phash64="0123456789abcdef",
        entropy=4.0,
        blur_variance=100.0,
        aspect_ratio=1.0,
        c2pa_mining_policy="unspecified",
        effective_rights="allowed",
    )
    ctx_with_asset_prod = digest_of({"vet_ctx_asset": primary_ctx.id})
    ctx_with_asset = primary_ctx.model_copy(
        update={
            "id": digest_of({"vet_ctx_id": primary_ctx.id}),
            "producer": ctx_with_asset_prod,
            "asset_ids": (asset_sha,),
        }
    )
    quote = primary_ctx.text[: min(40, len(primary_ctx.text))]
    ev = (Evidence(quote=quote, start=0, end=len(quote)),)

    def _pair(
        recipe: str,
        *,
        facets: tuple[Facet, ...] = (),
        evidence: tuple[Evidence, ...] = ev,
        partner: ContextRow | None = None,
        short: str = "42",
    ) -> QaPairRow:
        prod = digest_of({"vet_syn": recipe, "ctx": ctx_with_asset.id})
        return make_object(
            QaPairRow,
            producer=prod,
            lineage=lineage,
            recipe=recipe,
            context_id=ctx_with_asset.id,
            doc_sha256=ctx_with_asset.doc_sha256,
            sample=0,
            facets=facets,
            question=f"Question for {recipe}?",
            answer=f"Answer for {recipe} is {short}.",
            short_answer=short,
            evidence=evidence,
            language="en",
            generator_model="stub/model",
            revision="unpinned",
            prompt_id="p" * 64,
            seed=1,
            generation_id=digest_of({"vet_gen": recipe}),
            finish_reason="stop",
            checks=(),
            accepted=True,
            partner_context_id=None if partner is None else partner.id,
            partner_doc_sha256=None if partner is None else partner.doc_sha256,
        )

    mixed_pairs = [
        _pair("qa", facets=(Facet(name="question", value="fact"),)),
        _pair("bridge", partner=partner_ctx),
        _pair("solve"),
        _pair("interleaved_qa", facets=(Facet(name="multimodal", value="interleaved_qa"),)),
        _pair(
            "visual_ground",
            facets=(
                Facet(name="multimodal", value="visual_ground"),
                Facet(name="verifier_type", value="bbox_iou"),
            ),
            evidence=(),
            short="[0.1000, 0.2000, 0.5000, 0.6000]",
        ),
        _pair(
            "cross_modal_bridge",
            facets=(Facet(name="multimodal", value="cross_modal_bridge"),),
        ),
        _pair(
            "visual_solve",
            facets=(
                Facet(name="multimodal", value="visual_solve"),
                Facet(name="verifier_type", value="numeric"),
            ),
            evidence=(),
        ),
        _pair(
            "contrastive_abstain",
            facets=(
                Facet(name="multimodal", value="contrastive_abstain"),
                Facet(name="contrastive", value="answerable"),
            ),
            evidence=(),
        ),
    ]
    tables.insert_if_absent("assets", [asset_row])
    tables.insert_if_absent("contexts", [ctx_with_asset])
    tables.insert_if_absent("qa_pairs", mixed_pairs)
    tables.upsert_heads(
        [
            HeadRow(
                entity="asset",
                key=primary_ctx.doc_sha256,
                producer=asset_prod,
                run_id="r",
                updated_at=utcnow(),
            ),
            HeadRow(
                entity="contexts",
                key=f"{ctx_with_asset.profile}:{ctx_with_asset.doc_sha256}",
                producer=ctx_with_asset_prod,
                run_id="r",
                updated_at=utcnow(),
            ),
            *(
                HeadRow(
                    entity="synthesis",
                    key=f"{pair.recipe}:{pair.context_id}",
                    producer=pair.producer,
                    run_id="r",
                    updated_at=utcnow(),
                )
                for pair in mixed_pairs
            ),
        ]
    )

    all_checks = VetConfig(
        checks=("answerable_without", "necessary", "visual_necessary", "prose_necessary", "difficulty_band")
    )
    with stub_chat(lambda _: {"content": "I do not know."}) as stub:
        stage = VetStage(GeneratorConfig(base_url=stub.base_url, model="stub/model"), all_checks)
        report = run(library, inline(stage))
    assert report.exit_code == 0

    rows = workspace.sql(
        'select p.recipe, v."check".name, count(*) '
        "from current_vettings v join current_qa_pairs p on p.id = v.candidate_id "
        "where p.context_id = ? group by 1, 2 order by 1, 2",
        [ctx_with_asset.id],
    ).fetchall()
    by_check: dict[str, set[str]] = {}
    for recipe, check_name, count in rows:
        assert count == 1
        by_check.setdefault(str(check_name), set()).add(str(recipe))

    assert by_check["visual_necessary"] == {
        "interleaved_qa",
        "visual_ground",
        "cross_modal_bridge",
        "visual_solve",
        "contrastive_abstain",
    }
    assert by_check["prose_necessary"] == {"cross_modal_bridge"}
    assert {"qa", "bridge", "solve"}.isdisjoint(by_check["visual_necessary"])
    assert {"qa", "bridge", "solve"}.isdisjoint(by_check["prose_necessary"])
