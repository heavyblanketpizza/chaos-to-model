# pyright: reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

import ast
import hashlib
import io
import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pyarrow.json as paj
import pyarrow.parquet as pq
import pytest
from PIL import Image

from chaos_to_model.adapters.generator import ChatReply, ChatRequest, ImageAttachment
from chaos_to_model.config import (
    ContrastiveAbstainRecipe,
    ExportProfile,
    GeneratorConfig,
    InterleavedQaRecipe,
    JudgeConfig,
    LanguageConfig,
    PiiConfig,
    QaRecipe,
    VetConfig,
    VisualGroundRecipe,
    VisualSolveRecipe,
    WorkspaceConfig,
)
from chaos_to_model.core.curation import PiiKind
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.lineage import Lineage
from chaos_to_model.core.multimodal import AssetRole, asset_segment, text_segment
from chaos_to_model.core.rights import RightsStatus
from chaos_to_model.core.synthesis import SetKind, Variant
from chaos_to_model.export import verifier
from chaos_to_model.export.bundle import Exporter
from chaos_to_model.export.decontamination import Targets
from chaos_to_model.export.records import HfImage, make_record
from chaos_to_model.export.select import DocumentFacts, Tally, keep_blocks
from chaos_to_model.export.sets import build_sets
from chaos_to_model.export.shards import write_shards
from chaos_to_model.pipeline.stage import StageContext, Unit
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import (
    Annotations,
    AssetRow,
    ContextRow,
    Facet,
    HeadRow,
    QaPairRow,
    make_object,
    utcnow,
)
from chaos_to_model.store.tables import TableStore
from chaos_to_model.synthesis.checks import Verifier
from chaos_to_model.synthesis.judge import (
    JudgeStage,
    _pair_images,
    multimodal_judge_requests,
)
from chaos_to_model.synthesis.memo import Memo, generation_key
from chaos_to_model.synthesis.recipes import QaCandidate, produce
from chaos_to_model.synthesis.synthesize import SynthesizeStage, context_images
from chaos_to_model.synthesis.vet import VetStage, _context_images, without_answer
from tests import factories
from tests.curation import Seed, assert_rights, curate, native, seed_workspace
from tests.unit.test_recipes import Scripted, passage
from tests.unit.test_sets import DRAW_ALL, NEVER, OTHER, PASSAGE, built, facts

VERIFIER = Verifier(language=LanguageConfig(), regions=("US", "KR"))


def _png_bytes(color: tuple[int, int, int] = (20, 120, 200), size: tuple[int, int] = (24, 24)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _attachment(color: tuple[int, int, int] = (20, 120, 200)) -> ImageAttachment:
    raw = _png_bytes(color)
    return ImageAttachment(sha256=hashlib.sha256(raw).hexdigest(), data=raw, mime_type="image/png")


class _StubReplies:
    def __init__(
        self,
        model: GeneratorConfig | JudgeConfig,
        respond: Callable[[ChatRequest], str],
    ) -> None:
        self.model = model
        self._respond = respond
        self.requests: list[ChatRequest] = []

    def memo(self, tables: TableStore, lineage: Lineage) -> Memo:
        return Memo(self, tables, lineage)

    def complete(self, key: str, request: ChatRequest) -> ChatReply:
        _ = key
        self.requests.append(request)
        return ChatReply(
            content=self._respond(request),
            reasoning=None,
            finish_reason="stop",
            prompt_tokens=10,
            completion_tokens=10,
        )

    def close(self) -> None:
        return None


def _seed_multimodal_workspace(
    root: Path,
    *,
    profile: ExportProfile,
    doc_texts: Mapping[str, str],
    profile_name: str = "research",
) -> tuple[dict[str, str], dict[str, ContextRow]]:
    seeds = {name: Seed(native(text)) for name, text in doc_texts.items()}
    names = seed_workspace(root, seeds)
    for doc in names.values():
        assert_rights(root, doc, RightsStatus.PUBLIC_DOMAIN)
    assert curate(root, WorkspaceConfig()).exit_code == 0
    tables = TableStore(root)
    heads = {(head.entity, head.key): head.producer for head in tables.rows("heads", HeadRow)}
    policy = digest_of(profile.view)
    contexts: dict[str, ContextRow] = {}
    for name, doc in names.items():
        blocks = tables.rows("blocks", factories.BlockRow, filter=f"doc_sha256 = '{doc}'")
        block_ids = tuple(block.id for block in blocks)
        text = "\n\n".join(block.text for block in blocks)
        ctx_row = factories.context_row(text).model_copy(
            update={
                "id": digest_of({"ctx": name, "doc": doc}),
                "doc_sha256": doc,
                "profile": profile_name,
                "policy": policy,
                "composition": heads[("composition", doc)],
                "annotations": Annotations(
                    language=heads[("language", doc)],
                    pii=heads[("pii", doc)],
                    quality=heads[("quality", doc)],
                ),
                "block_ids": block_ids,
                "block_starts": tuple(0 for _ in block_ids),
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "chars": len(text),
            }
        )
        contexts[name] = ctx_row
    return names, contexts


def _put_asset(
    root: Path,
    doc_sha256: str,
    raw: bytes,
    *,
    anchor: str = "#/pictures/0",
    effective_rights: str = "allowed",
) -> AssetRow:
    sha = ObjectStore(root).put_bytes(raw)
    prod = digest_of({"asset_prod": doc_sha256, "anchor": anchor, "sha": sha})
    row = make_object(
        AssetRow,
        producer=prod,
        lineage=factories.lineage(1),
        doc_sha256=doc_sha256,
        parse_id="p" * 64,
        anchor=anchor,
        role=AssetRole.FIGURE,
        asset_sha256=sha,
        parent_page_sha256=None,
        mime_type="image/png",
        width=24,
        height=24,
        byte_size=len(raw),
        page_no=1,
        raw_bbox=None,
        crop_bbox=None,
        page_width_pt=600.0,
        page_height_pt=800.0,
        render_dpi=200,
        caption_text="Figure 1.",
        citing_element_refs=(),
        structured_html=None,
        structured_latex=None,
        structured_table_md=None,
        svg_source=None,
        phash64="0123456789abcdef",
        entropy=4.5,
        blur_variance=120.0,
        aspect_ratio=1.0,
        c2pa_mining_policy=effective_rights,
        effective_rights=effective_rights,
    )
    tables = TableStore(root)
    tables.insert_if_absent("assets", [row])
    tables.upsert_heads(
        [HeadRow(entity="asset", key=doc_sha256, producer=prod, run_id="r1", updated_at=utcnow())]
    )
    return row


def _insert_contexts(root: Path, contexts: list[ContextRow]) -> None:
    tables = TableStore(root)
    tables.insert_if_absent("contexts", contexts)
    tables.upsert_heads(
        [
            HeadRow(
                entity="contexts",
                key=f"{ctx.profile}:{ctx.doc_sha256}",
                producer=ctx.producer,
                run_id="r1",
                updated_at=utcnow(),
            )
            for ctx in contexts
        ]
    )


def _insert_pairs(root: Path, pairs: list[QaPairRow]) -> None:
    tables = TableStore(root)
    tables.insert_if_absent("qa_pairs", pairs)
    tables.upsert_heads(
        [
            HeadRow(
                entity="synthesis",
                key=f"{pair.recipe}:{pair.context_id}",
                producer=pair.producer,
                run_id="r1",
                updated_at=utcnow(),
            )
            for pair in pairs
        ]
    )


# ---------------------------------------------------------------- B1: PII redaction in Parquet blocks


def test_b1_pii_redaction_redacts_multimodal_segments_and_parquet_blocks(tmp_path: Path) -> None:
    email = "alice@example.org"
    phone = "010-1234-5678"
    part1 = f"Reach out to {email} before noon."
    part2 = f"Otherwise call {phone} for details."
    full_text = f"{part1}\n{part2}"
    sha = "a" * 64
    block = factories.block_row(0, full_text).model_copy(
        update={
            "section_no": 0,
            "segments": (
                text_segment(part1),
                asset_segment(sha, AssetRole.FIGURE),
                text_segment(part2),
            ),
            "asset_ids": (sha,),
        }
    )
    section = factories.section_row().model_copy(
        update={"section_no": 0, "parent_no": None, "title": None, "first_block": 0, "last_block": 0}
    )
    findings = {
        0: [
            (full_text.index(email), full_text.index(email) + len(email), PiiKind.EMAIL),
            (full_text.index(phone), full_text.index(phone) + len(phone), PiiKind.PHONE),
        ]
    }
    doc_facts = DocumentFacts(
        blocks=(block,), sections={0: section}, annotations={}, findings=findings, review=frozenset()
    )
    tally = Tally()
    kept = keep_blocks(doc_facts, ExportProfile(boilerplate_works=0), frozenset(), tally)
    assert tally.redactions == {"email": 1, "phone": 1}
    assert kept[0].redactions == 2

    img = HfImage(bytes=_png_bytes(), path=f"assets/{sha}.png")
    record = make_record(
        kept,
        factories.chosen_document(),
        factories.step("export"),
        tokenizer=factories.WordCounter(),
        assets={sha: img},
    )
    shards = write_shards(tmp_path, [record], shard_rows=10, shard_bytes=1 << 20)
    [row] = pq.read_table(tmp_path / shards[0].path).to_pylist()
    assert email not in row["text"]
    assert phone not in row["text"]
    assert "[EMAIL]" in row["text"]
    assert "[PHONE]" in row["text"]
    assert row["flags"]["redactions"] == 2
    block_texts = [entry["text"] for entry in row["blocks"] if entry["type"] == "text"]
    assert block_texts == [
        "Reach out to [EMAIL] before noon.",
        "Otherwise call [PHONE] for details.",
    ]
    assert all(email not in text and phone not in text for text in block_texts)

    # Selective policy: redact only EMAIL, keep PHONE untouched in both text and blocks
    email_only = keep_blocks(
        doc_facts, ExportProfile(boilerplate_works=0, redact=(PiiKind.EMAIL,)), frozenset(), Tally()
    )
    selective = make_record(
        email_only,
        factories.chosen_document(),
        factories.step("export"),
        tokenizer=factories.WordCounter(),
        assets={sha: img},
    )
    assert selective.blocks is not None
    sel_texts = [entry.text for entry in selective.blocks if entry.type == "text"]
    assert sel_texts == [
        "Reach out to [EMAIL] before noon.",
        f"Otherwise call {phone} for details.",
    ]


# ---------------------------------------------------------------- B2: OpenAI trainer exports asset files


def test_b2_openai_trainer_export_writes_assets_and_passes_verify(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    profile = ExportProfile(
        trainer="openai",
        sign=False,
        judge=False,
        recipes=("interleaved_qa", "qa"),
        abstain_share=1.0,
        sft_abstain=True,
        min_chars=10,
    )
    names, contexts = _seed_multimodal_workspace(
        root,
        profile=profile,
        profile_name="openai_mm",
        doc_texts={
            "doc1": "Figure 1 shows quarterly revenue rising to 42 million dollars in the north region.",
            "doc2": "Harbor merchants unloaded timber and cotton along the western pier in autumn.",
        },
    )
    raw = _png_bytes((200, 30, 30))
    asset = _put_asset(root, names["doc1"], raw)
    ctx1 = contexts["doc1"].model_copy(update={"asset_ids": (asset.asset_sha256,)})
    ctx2 = contexts["doc2"]
    _insert_contexts(root, [ctx1, ctx2])
    pair1 = factories.qa_pair_row(ctx1.id, recipe="interleaved_qa").model_copy(
        update={
            "id": digest_of({"pair": 1}),
            "doc_sha256": names["doc1"],
            "question": "What quarterly revenue does Figure 1 report for the north region?",
            "answer": "Figure 1 reports 42 million dollars for the north region.",
            "short_answer": "42",
            "facets": (Facet(name="multimodal", value="interleaved_qa"),),
            "evidence": (),
        }
    )
    pair2 = factories.qa_pair_row(ctx2.id, recipe="qa").model_copy(
        update={
            "id": digest_of({"pair": 2}),
            "doc_sha256": names["doc2"],
            "question": "What goods did harbor merchants unload along the western pier?",
            "answer": "They unloaded timber and cotton.",
            "short_answer": "timber and cotton",
            "facets": (),
            "evidence": (),
        }
    )
    _insert_pairs(root, [pair1, pair2])

    config = WorkspaceConfig(
        exports={"openai_mm": profile},
        recipes={
            "interleaved_qa": InterleavedQaRecipe(source="openai_mm"),
            "qa": QaRecipe(source="openai_mm"),
        },
    )
    exporter = Exporter(root, config)
    result = exporter.export("openai_mm")
    exporter.verify(result.path)

    expected_rel = f"assets/{asset.asset_sha256}.png"
    assert (result.path / expected_rel).is_file()
    assert (result.path / expected_rel).read_bytes() == raw

    manifest = json.loads((result.path / "manifest.json").read_text())
    manifest_paths = {entry["path"] for entry in manifest["files"]}
    assert expected_rel in manifest_paths

    urls_by_set: dict[str, set[str]] = {}
    for set_name in ("sft", "rl", "preference"):
        found_urls: set[str] = set()
        for jsonl in (result.path / set_name).glob("*.jsonl"):
            for line in jsonl.read_text().splitlines():
                row = json.loads(line)
                msgs = row.get("messages") or row.get("input", {}).get("messages") or []
                for msg in msgs:
                    content = msg.get("content")
                    if isinstance(content, list):
                        for part in content:
                            if isinstance(part, dict) and part.get("type") == "image_url":
                                found_urls.add(part["image_url"]["url"])
        urls_by_set[set_name] = found_urls
    assert expected_rel in urls_by_set["sft"]
    assert expected_rel in urls_by_set["rl"]
    assert expected_rel in urls_by_set["preference"]


# ---------------------------------------------------------------- B3: Exporter preserves verifier_type


@pytest.mark.parametrize("trainer", ["trl", "verl", "openai", "mlx-vlm"])
def test_b3_exporter_preserves_verifier_type_for_visual_solve_and_ground(
    tmp_path: Path, trainer: str
) -> None:
    root = tmp_path / f"ws_{trainer}"
    profile = ExportProfile(
        trainer=trainer,  # type: ignore[arg-type]
        sign=False,
        judge=False,
        recipes=("visual_solve", "visual_ground"),
        abstain_share=0.0,
        min_chars=10,
    )
    names, contexts = _seed_multimodal_workspace(
        root,
        profile=profile,
        profile_name="mm",
        doc_texts={"doc1": "Chart 1 displays monthly yield growth and highlights the legend box."},
    )
    asset = _put_asset(root, names["doc1"], _png_bytes((30, 150, 80)))
    ctx = contexts["doc1"].model_copy(update={"asset_ids": (asset.asset_sha256,)})
    _insert_contexts(root, [ctx])
    solve_pair = factories.qa_pair_row(ctx.id, recipe="visual_solve").model_copy(
        update={
            "id": digest_of({"p": "solve"}),
            "doc_sha256": names["doc1"],
            "question": "Compute the percentage gain shown in Chart 1.",
            "answer": "Final answer: 15%",
            "short_answer": "15%",
            "facets": (
                Facet(name="multimodal", value="visual_solve"),
                Facet(name="verifier_type", value="numeric"),
            ),
            "evidence": (),
        }
    )
    ground_pair = factories.qa_pair_row(ctx.id, recipe="visual_ground").model_copy(
        update={
            "id": digest_of({"p": "ground"}),
            "doc_sha256": names["doc1"],
            "question": "Locate the legend box in Chart 1.",
            "answer": "Upper right quadrant.",
            "short_answer": "[0.6000, 0.0500, 0.9500, 0.3000]",
            "facets": (
                Facet(name="multimodal", value="visual_ground"),
                Facet(name="verifier_type", value="bbox_iou"),
            ),
            "evidence": (),
        }
    )
    _insert_pairs(root, [solve_pair, ground_pair])
    config = WorkspaceConfig(
        exports={"mm": profile},
        recipes={
            "visual_solve": VisualSolveRecipe(source="mm"),
            "visual_ground": VisualGroundRecipe(source="mm"),
        },
    )
    result = Exporter(root, config).export("mm")
    rl_rows = [json.loads(line) for line in (result.path / "rl" / "train.jsonl").read_text().splitlines()]
    by_answer = {row["answer"]: row for row in rl_rows}
    if trainer == "verl":
        assert by_answer["15%"]["extra_info"]["verifier_type"] == "numeric"
        assert by_answer["[0.6000, 0.0500, 0.9500, 0.3000]"]["extra_info"]["verifier_type"] == "bbox_iou"
    else:
        assert by_answer["15%"]["verifier_type"] == "numeric"
        assert by_answer["[0.6000, 0.0500, 0.9500, 0.3000]"]["verifier_type"] == "bbox_iou"


# ---------------------------------------------------------------- B4: Preference images & contrastive abstain


@pytest.mark.parametrize("trainer", ["trl", "verl", "openai", "mlx", "mlx-vlm"])
def test_b4_preference_rows_carry_images_and_skip_unanswerable_contrastive(trainer: str) -> None:
    mm_answerable = replace(
        facts(1, PASSAGE, work="w1"),
        images=("assets/fig1.png",),
    )
    mm_partner = replace(
        facts(2, OTHER, work="w2"),
        images=("assets/fig2.png",),
    )
    unanswerable_base = facts(3, PASSAGE, work="w3", short=None)
    unanswerable = replace(
        unanswerable_base,
        pair=unanswerable_base.pair.model_copy(
            update={
                "recipe": "contrastive_abstain",
                "facets": (
                    Facet(name="multimodal", value="contrastive_abstain"),
                    Facet(name="contrastive", value="unanswerable"),
                ),
                "question": "What revenue did Jeju report in 2025 according to Figure 1?",
                "answer": "The chart does not show any revenue data for Jeju.",
            }
        ),
        images=("assets/fig1.png",),
    )
    profile = ExportProfile(
        trainer=trainer,  # type: ignore[arg-type]
        abstain_share=1.0,
        sft_abstain=True,
    )
    sets = build_sets([mm_answerable, mm_partner, unanswerable], profile, factories.step("export"))

    pref_rows = sets.rows[SetKind.PREFERENCE]
    by_qa_variant = {(row.meta.qa_ids[0], row.meta.variant): row.row for row in pref_rows}

    # Unanswerable contrastive pair keeps SFT supervision but NEVER produces preference/abstain pairs
    assert unanswerable.pair.id not in {row.meta.qa_ids[0] for row in pref_rows}
    sft_unanswerable = [row for row in sets.rows[SetKind.SFT] if row.meta.qa_ids == (unanswerable.pair.id,)]
    assert [row.meta.variant for row in sft_unanswerable] == ["answer"]
    assert sets.abstention["already_unanswerable"] == 1

    # Multimodal prefer_answer ALWAYS carries facts.images
    prefer_answer = by_qa_variant[(mm_answerable.pair.id, "prefer_answer")]
    prefer_abstain = by_qa_variant[(mm_answerable.pair.id, "prefer_abstain")]
    if trainer == "openai":
        ans_parts = prefer_answer["input"]["messages"][1]["content"]
        assert ans_parts[0] == {"type": "image_url", "image_url": {"url": "assets/fig1.png"}}
        abs_parts = prefer_abstain["input"]["messages"][1]["content"]
        assert abs_parts[0] == {"type": "image_url", "image_url": {"url": "assets/fig2.png"}}
    elif trainer in ("trl", "verl"):
        assert prefer_answer["images"] == ["assets/fig1.png"]
        assert prefer_answer["prompt"][1]["content"][0] == {"type": "image"}
        assert prefer_abstain["images"] == ["assets/fig2.png"]
    else:
        assert prefer_answer["images"] == ["assets/fig1.png"]
        assert prefer_abstain["images"] == ["assets/fig2.png"]


# ---------------------------------------------------------------- B5: mlx-vlm / mlx RL schemas & variants


def test_b5_consistent_mlx_vlm_and_mlx_rl_schemas_and_multimodal_variants() -> None:
    text_only = facts(1, PASSAGE, work="w1")
    multimodal = replace(
        facts(2, PASSAGE, work="w2"),
        images=("assets/fig.png",),
        verifier_type="numeric",
    )
    partner = facts(3, OTHER, work="w3", short=None)

    # mlx-vlm ALWAYS emits messages for both text-only and multimodal RL rows,
    # with Arrow-uniform typed content blocks and images=[] on text-only rows when any row has images
    vlm_sets = build_sets(
        [text_only, multimodal, partner],
        ExportProfile(trainer="mlx-vlm", abstain_share=0.0),
        factories.step("export"),
    )
    for row in vlm_sets.rows[SetKind.RL]:
        assert "messages" in row.row
        assert "system" not in row.row
        assert "prompt" not in row.row
    by_qa_vlm = {row.meta.qa_ids[0]: row.row for row in vlm_sets.rows[SetKind.RL]}
    assert by_qa_vlm[text_only.pair.id]["images"] == []
    assert by_qa_vlm[multimodal.pair.id]["images"] == ["assets/fig.png"]
    assert by_qa_vlm[multimodal.pair.id]["verifier_type"] == "numeric"
    vlm_jsonl = "".join(json.dumps(r.row) + "\n" for r in vlm_sets.rows[SetKind.RL]).encode()
    assert paj.read_json(io.BytesIO(vlm_jsonl)).num_rows == 2

    # mlx preserves pure-text shape when no row has images AND keeps uniform images=[] in mixed sets
    mlx_pure = build_sets(
        [text_only, partner],
        ExportProfile(trainer="mlx", abstain_share=0.0),
        factories.step("export"),
    )
    assert list(mlx_pure.rows[SetKind.RL][0].row) == ["id", "system", "prompt", "answer"]

    mlx_sets = build_sets(
        [text_only, multimodal, partner],
        ExportProfile(trainer="mlx", abstain_share=0.0),
        factories.step("export"),
    )
    by_qa_mlx = {row.meta.qa_ids[0]: row.row for row in mlx_sets.rows[SetKind.RL]}
    assert by_qa_mlx[text_only.pair.id]["images"] == []
    assert by_qa_mlx[multimodal.pair.id]["images"] == ["assets/fig.png"]
    assert by_qa_mlx[multimodal.pair.id]["verifier_type"] == "numeric"
    mlx_jsonl = "".join(json.dumps(r.row) + "\n" for r in mlx_sets.rows[SetKind.RL]).encode()
    assert paj.read_json(io.BytesIO(mlx_jsonl)).num_rows == 2

    # twin_number and twin_insert variants preserve images and verifier_type; distractor gets images=[]
    trl_sets = build_sets(
        [multimodal, partner],
        ExportProfile(trainer="trl", abstain_share=0.0),
        factories.step("export"),
    )
    by_variant = {row.meta.variant: row.row for row in trl_sets.variants}
    for name in (Variant.TWIN_NUMBER.value, Variant.TWIN_INSERT.value):
        assert by_variant[name]["images"] == ["assets/fig.png"]
        assert by_variant[name]["verifier_type"] == "numeric"
        assert by_variant[name]["prompt"][1]["content"][0] == {"type": "image"}
    assert by_variant[Variant.DISTRACTOR.value]["images"] == []
    assert "verifier_type" not in by_variant[Variant.DISTRACTOR.value]
    variants_jsonl = "".join(json.dumps(r.row) + "\n" for r in trl_sets.variants).encode()
    assert paj.read_json(io.BytesIO(variants_jsonl)).num_rows == len(trl_sets.variants)


# ---------------------------------------------------------------- B6: Dual-blind vetting enforced at export


def test_b6_dual_blind_and_difficulty_band_vetting_withheld_at_export() -> None:
    fail_vis = replace(facts(1, PASSAGE, work="w1"), vetted={"visual_necessary": False})
    fail_prose = replace(facts(2, PASSAGE, work="w2"), vetted={"prose_necessary": False})
    fail_diff = replace(facts(3, PASSAGE, work="w3"), vetted={"difficulty_band": False})
    passing = replace(
        facts(4, PASSAGE, work="w4"),
        vetted={"visual_necessary": True, "prose_necessary": True, "difficulty_band": True},
    )
    held_out = replace(
        facts(5, OTHER, work="w5", split="test"),
        vetted={"visual_necessary": False, "prose_necessary": False, "difficulty_band": False},
    )

    assert fail_vis.withheld == "visual_unnecessary"
    assert fail_prose.withheld == "prose_unnecessary"
    assert fail_diff.withheld == "difficulty_band"
    assert passing.withheld is None

    sets = built([fail_vis, fail_prose, fail_diff, passing, held_out], NEVER)
    rl_qa_ids = {row.meta.qa_ids[0] for row in sets.rows[SetKind.RL]}
    assert rl_qa_ids == {passing.pair.id, held_out.pair.id}
    assert sets.vetting["vetted"] == 5
    assert sets.vetting["visual_unnecessary"] == 2
    assert sets.vetting["prose_unnecessary"] == 2
    assert sets.vetting["difficulty_band"] == 2
    assert sets.vetting["rl_visual_unnecessary"] == 1
    assert sets.vetting["rl_prose_unnecessary"] == 1
    assert sets.vetting["rl_difficulty_band"] == 1

    # Preference rows withhold failed visual/prose vetting while emitting passing pairs.
    pref_sets = built([fail_vis, fail_prose, passing, facts(6, OTHER, work="w6", short="Busan")], DRAW_ALL)
    pref_qa_ids = {row.meta.qa_ids[0] for row in pref_sets.rows[SetKind.PREFERENCE]}
    assert passing.pair.id in pref_qa_ids
    assert fail_vis.pair.id not in pref_qa_ids
    assert fail_prose.pair.id not in pref_qa_ids
    assert pref_sets.vetting["preference_visual_unnecessary"] == 2
    assert pref_sets.vetting["preference_prose_unnecessary"] == 2


# --- B7: VetStage missing-image, difficulty_band, shortcuts ---


def test_b7_vet_missing_image_fails_prose_necessary_runs_difficulty_band_and_catches_shortcuts(
    tmp_path: Path,
) -> None:
    # 1. without_answer catches numeric & bbox blind shortcuts (with and without explicit verifier_type)
    assert not without_answer(
        "visual_necessary", "[0.1, 0.2, 0.5, 0.6]", "[0.1000, 0.2000, 0.5000, 0.6000]"
    ).passed
    assert not without_answer(
        "visual_necessary",
        "[100, 200, 500, 600]",
        "[0.1000, 0.2000, 0.5000, 0.6000]",
        verifier_type="bbox_iou",
    ).passed
    assert not without_answer("visual_necessary", "0.5", "50%").passed
    assert not without_answer("visual_necessary", "1.5", "150%", verifier_type="numeric").passed
    assert without_answer("visual_necessary", "I cannot read the missing chart.", "50%").passed
    assert without_answer("visual_necessary", "12%", "50%").passed

    # 2. Missing CAS image fails prose_necessary instead of false-passing with text-evidence detail
    root = tmp_path / "vet_ws"
    profile = ExportProfile(sign=False, judge=False)
    names, contexts = _seed_multimodal_workspace(
        root,
        profile=profile,
        doc_texts={"doc1": "Figure 1 plots regional yield growth over four quarters."},
    )
    missing_sha = "f" * 64
    ctx_missing = contexts["doc1"].model_copy(update={"asset_ids": (missing_sha,)})
    _insert_contexts(root, [ctx_missing])
    pair = factories.qa_pair_row(ctx_missing.id, recipe="visual_solve").model_copy(
        update={
            "id": digest_of({"vet_pair": 1}),
            "doc_sha256": names["doc1"],
            "question": "What yield growth does Figure 1 report?",
            "answer": "Figure 1 reports 50%.",
            "short_answer": "50%",
            "facets": (
                Facet(name="multimodal", value="visual_solve"),
                Facet(name="verifier_type", value="numeric"),
            ),
            "evidence": (),
        }
    )
    bridge_pair = factories.qa_pair_row(ctx_missing.id, recipe="cross_modal_bridge").model_copy(
        update={
            "id": digest_of({"vet_pair": "bridge"}),
            "doc_sha256": names["doc1"],
            "question": "How does the prose connect to Figure 1?",
            "answer": "Both report 50% growth.",
            "short_answer": "50%",
            "facets": (Facet(name="multimodal", value="cross_modal_bridge"),),
            "evidence": (),
        }
    )
    _insert_pairs(root, [pair, bridge_pair])

    from chaos_to_model.synthesis.synthesize import served  # noqa: PLC0415

    gen_cfg = GeneratorConfig(model="stub/vlm", base_url="http://127.0.0.1:1/v1")
    stage = VetStage(gen_cfg, VetConfig(checks=("prose_necessary", "difficulty_band")))
    stub_replies = _StubReplies(gen_cfg, lambda req: "0.5" if req.seed in (0, 1) else "10%")
    stage._replies = {served(gen_cfg): stub_replies}  # type: ignore[assignment]
    sctx = StageContext(root, "run-vet", {})

    pending_keys = [unit.key for unit in stage.pending(sctx)]
    assert f"prose_necessary:{pair.id}" not in pending_keys
    assert f"prose_necessary:{bridge_pair.id}" in pending_keys
    assert f"difficulty_band:{pair.id}" in pending_keys

    prose_unit = next(u for u in stage.pending(sctx) if u.key == f"prose_necessary:{bridge_pair.id}")
    prose_out = stage.run(prose_unit, digest_of({"vet_k": 1}), sctx)
    [prose_vet] = prose_out.rows["vettings"]
    assert prose_vet.check.passed is False  # type: ignore[union-attr]
    assert prose_vet.check.detail == "context images unavailable in CAS"  # type: ignore[union-attr]

    # 3. Now add real CAS image and run difficulty_band (4 sampled rollouts, seeds 0..3, temp 0.7)
    real_asset = _put_asset(root, names["doc1"], _png_bytes((10, 90, 180)))
    ctx_real = ctx_missing.model_copy(
        update={"id": digest_of({"ctx": "real"}), "asset_ids": (real_asset.asset_sha256,)}
    )
    _insert_contexts(root, [ctx_real])
    pair_real = pair.model_copy(update={"id": digest_of({"vet_pair": 2}), "context_id": ctx_real.id})
    _insert_pairs(root, [pair_real])

    diff_unit = Unit(
        key=f"difficulty_band:{pair_real.id}",
        inputs={"check": "difficulty_band", "pair_id": pair_real.id, "doc_sha256": names["doc1"]},
    )
    diff_out = stage.run(diff_unit, digest_of({"vet_k": 2}), sctx)
    [diff_vet] = diff_out.rows["vettings"]
    assert len(stub_replies.requests) == 4
    assert [req.seed for req in stub_replies.requests] == [0, 1, 2, 3]
    assert all(req.temperature == 0.7 for req in stub_replies.requests)
    assert all(len(req.images) == 1 for req in stub_replies.requests)
    assert diff_vet.check.passed is True  # type: ignore[union-attr]
    assert diff_vet.check.detail == "2/4 (0.50)"  # type: ignore[union-attr]


# ---------------------------------------------------------------- B8: verifier.py Arrow None & score_numeric


def test_b8_verifier_handles_arrow_none_leading_decimals_and_numeric_symmetry() -> None:
    # Arrow-normalized multimodal content parts with text: None
    arrow_reply = [
        {
            "role": "assistant",
            "content": [{"type": "image", "text": None}, {"type": "text", "text": "42"}],
        }
    ]
    none_only = [{"role": "assistant", "content": [{"type": "text", "text": None}]}]
    image_text = [
        {
            "role": "assistant",
            "content": [{"type": "image", "text": "ignored"}, {"type": "text", "text": "42"}],
        }
    ]
    assert verifier._reply(arrow_reply) == "42"
    assert verifier._reply(none_only) == ""
    assert verifier._reply(image_text) == "42"
    assert verifier.reward([arrow_reply, none_only], ["42", "None"]) == [1.0, 0.0]

    # Leading decimals
    assert verifier.score_numeric(".5", "0.5") == 1.0
    assert verifier.score_numeric(".5", "50%") == 1.0
    assert verifier.score_numeric(".5", "5") == 0.0
    assert verifier.score_numeric("-.5", "-0.5") == 1.0
    assert verifier.score_numeric("-.5", "5") == 0.0
    assert verifier.score_bbox_iou("[.1, .2, .5, .6]", "[0.1, 0.2, 0.5, 0.6]") == 1.0

    # Percent vs ratio above 100% and zero symmetry
    assert verifier.score_numeric("150%", "1.5") == 1.0
    assert verifier.score_numeric("1.5", "150%") == 1.0
    assert verifier.score_numeric("5%", "0") == 0.0
    assert verifier.score_numeric("5%", "0%") == 0.0
    assert verifier.score_numeric("0", "5%") == 0.0
    assert verifier.score_numeric("0%", "0") == 1.0
    assert verifier.score_numeric("0", "0%") == 1.0

    # Still Python 3.9+ stdlib-only
    ast.parse(Path(verifier.__file__).read_text(), feature_version=(3, 9))


# --- B9: Decontamination question & CJK punctuation/digits ---


def test_b9_decontamination_catches_held_out_questions_and_punctuated_cjk() -> None:
    # 1. Held-out pair.question is screened as a target
    copied_q = "Which port reported the largest annual increase in salt shipments during 1894?"
    train_base = facts(1, PASSAGE, work="w1")
    held_base = facts(2, OTHER, work="w2", split="test")
    train = replace(train_base, pair=train_base.pair.model_copy(update={"question": copied_q}))
    held = replace(held_base, pair=held_base.pair.model_copy(update={"question": copied_q}))
    sets = built([train, held], NEVER)
    assert sets.decontamination is not None
    assert {hit.qa_ids[0] for hit in sets.decontamination.hits} == {train.pair.id}
    assert all(row.meta.qa_ids != (train.pair.id,) for rows in sets.rows.values() for row in rows)

    # 2. Punctuated & digit-mixed Chinese and Japanese sentences (45-60 chars)
    zh = "2025年第一季度，该公司营业收入达到12.5亿元，同比增长18.3%，净利润创历史新高。"  # noqa: RUF001
    ja = "2024年の調査では、日本の人口の約29.3%が65歳以上であり、少子高齢化が急速に進んでいます。"
    targets = Targets()
    targets.add("zh-held", (zh,), meaning=zh)
    targets.add("ja-held", (ja,), meaning=ja)

    zh_hit, zh_long = targets.hit((f"根据公告，{zh}详情见附表。",))  # noqa: RUF001
    assert zh_hit == ("zh-held",)
    assert zh_long is True

    ja_hit, ja_long = targets.hit((f"要約：{ja}今後も続く見込みです。",))  # noqa: RUF001
    assert ja_hit == ("ja-held",)
    assert ja_long is True

    # Different numbers on same template do not false-positive
    zh_diff = "2023年第一季度，该公司营业收入达到99.1亿元，同比增长42.0%，亏损持续扩大。"  # noqa: RUF001
    assert targets.hit((zh_diff,)) == ((), False)

    # Seven shared English words plus one CJK char must not falsely trigger CJK decontamination
    en_held = Targets()
    en_held.add("en-mix", ("In 1894 the harbor master of Mokpo recorded 表 1.",), meaning="m")
    assert en_held.hit(("In 1894 the harbor master of Mokpo wrote another sentence.",)) == ((), False)


# --- B10: JudgeStage 3-vote distinctness & partner images ---


def test_b10_multimodal_judge_has_three_distinct_votes_and_loads_partner_images(tmp_path: Path) -> None:
    img1 = _attachment((255, 0, 0))
    img2 = _attachment((0, 0, 255))
    pair = factories.qa_pair_row().model_copy(update={"evidence": ()})

    reqs_two = multimodal_judge_requests(pair, (img1, img2), max_tokens=256)
    assert len(reqs_two) == 3
    assert reqs_two[0].images == (img1, img2)
    assert reqs_two[1].images == (img2, img1)
    assert reqs_two[2].images == (img1, img2)
    assert [req.seed for req in reqs_two] == [0, 1, 2]
    assert [req.temperature for req in reqs_two] == [0.0, 0.0, 0.7]

    judge_cfg = JudgeConfig(model="stub/judge", base_url="http://127.0.0.1:1/v1")
    keys_two = [generation_key(judge_cfg.identity, req) for req in reqs_two]
    assert len(set(keys_two)) == 3

    # Even with 1 image and empty evidence, all 3 votes produce 3 distinct memo keys
    reqs_one = multimodal_judge_requests(pair, (img1,), max_tokens=256)
    keys_one = [generation_key(judge_cfg.identity, req) for req in reqs_one]
    assert len(set(keys_one)) == 3

    # End-to-end JudgeStage.run issues 3 real calls and includes partner context images
    root = tmp_path / "judge_ws"
    profile = ExportProfile(sign=False, judge=False)
    names, contexts = _seed_multimodal_workspace(
        root,
        profile=profile,
        doc_texts={
            "doc1": "Primary passage describing the first chart.",
            "doc2": "Partner passage describing the second chart.",
        },
    )
    a1 = _put_asset(root, names["doc1"], img1.data, anchor="#/pictures/0")
    a2 = _put_asset(root, names["doc2"], img2.data, anchor="#/pictures/0")
    ctx1 = contexts["doc1"].model_copy(update={"asset_ids": (a1.asset_sha256,)})
    ctx2 = contexts["doc2"].model_copy(update={"asset_ids": (a1.asset_sha256, a2.asset_sha256)})
    _insert_contexts(root, [ctx1, ctx2])
    bridge_pair = factories.qa_pair_row(ctx1.id, recipe="bridge").model_copy(
        update={
            "id": digest_of({"bridge": 1}),
            "doc_sha256": names["doc1"],
            "partner_context_id": ctx2.id,
            "partner_doc_sha256": names["doc2"],
            "evidence": (),
            "partner_evidence": (),
        }
    )
    _insert_pairs(root, [bridge_pair])

    sctx = StageContext(root, "run-judge", {})
    loaded = _pair_images(sctx, bridge_pair)
    assert [img.sha256 for img in loaded] == [a1.asset_sha256, a2.asset_sha256]

    verdict_json = json.dumps(
        {
            "atomic_claims": [{"claim": "Matches both charts.", "modality": "visual", "supported": True}],
            "reason": "Supported by both charts.",
            "correct": True,
            "supported": True,
        }
    )
    stage = JudgeStage(judge_cfg)
    stub_replies = _StubReplies(judge_cfg, lambda _: verdict_json)
    stage._replies = stub_replies  # type: ignore[assignment]
    out = stage.run(
        Unit(key=bridge_pair.id, inputs={"pair_id": bridge_pair.id, "doc_sha256": names["doc1"]}),
        digest_of({"judge_k": 1}),
        sctx,
    )
    assert len(stub_replies.requests) == 3
    assert len(out.rows["generations"]) == 3
    assert [img.sha256 for img in stub_replies.requests[0].images] == [a1.asset_sha256, a2.asset_sha256]
    assert [img.sha256 for img in stub_replies.requests[1].images] == [a2.asset_sha256, a1.asset_sha256]


# ---------------------------------------------------------------- B11: Opted-out assets & orphaned visual QA


def test_b11_opted_out_assets_excluded_from_synthesis_vet_judge_and_orphans_skipped_at_export(
    tmp_path: Path,
) -> None:
    root = tmp_path / "optout_ws"
    profile = ExportProfile(
        sign=False,
        judge=False,
        honor_optouts=True,
        recipes=("visual_solve", "qa"),
        abstain_share=0.0,
        min_chars=10,
    )
    names, contexts = _seed_multimodal_workspace(
        root,
        profile=profile,
        profile_name="optout",
        doc_texts={
            "doc_blocked": "Chart 1 contains opted-out visual material that must never be trained on.",
            "doc_allowed": "Chart 2 contains openly licensed visual material safe for training.",
        },
    )
    blocked_asset = _put_asset(
        root, names["doc_blocked"], _png_bytes((255, 0, 0)), effective_rights="notAllowed"
    )
    allowed_asset = _put_asset(
        root, names["doc_allowed"], _png_bytes((0, 200, 0)), effective_rights="allowed"
    )
    ctx_blocked = contexts["doc_blocked"].model_copy(update={"asset_ids": (blocked_asset.asset_sha256,)})
    ctx_allowed = contexts["doc_allowed"].model_copy(update={"asset_ids": (allowed_asset.asset_sha256,)})
    _insert_contexts(root, [ctx_blocked, ctx_allowed])

    sctx = StageContext(root, "run-optout", {})
    assert context_images(sctx, ctx_blocked) == ()
    assert _context_images(sctx, ctx_blocked) == ()
    assert [img.sha256 for img in context_images(sctx, ctx_allowed)] == [allowed_asset.asset_sha256]

    # SynthesizeStage sends ZERO VLM calls for opted-out context
    gen_cfg = GeneratorConfig(model="stub/vlm", base_url="http://127.0.0.1:1/v1")
    synth = SynthesizeStage(
        gen_cfg,
        {"visual_solve": VisualSolveRecipe(samples=1)},
        {"research": profile},
        language=LanguageConfig(),
        pii=PiiConfig(),
    )
    stub = _StubReplies(gen_cfg, lambda _: "{}")
    for key in list(synth._replies):
        synth._replies[key] = stub  # type: ignore[assignment]
    synth_out = synth.run(
        Unit(
            key=f"visual_solve:{ctx_blocked.id}",
            inputs={
                "recipe": "visual_solve",
                "doc_sha256": names["doc_blocked"],
                "context_id": ctx_blocked.id,
            },
        ),
        digest_of({"synth_k": 1}),
        sctx,
    )
    assert stub.requests == []
    assert "qa_pairs" not in synth_out.rows

    # Judge also excludes opted-out assets
    orphan_pair = factories.qa_pair_row(ctx_blocked.id, recipe="visual_solve").model_copy(
        update={
            "id": digest_of({"p": "orphan"}),
            "doc_sha256": names["doc_blocked"],
            "question": "Compute the blocked chart's gain.",
            "answer": "Final answer: 15%",
            "short_answer": "15%",
            "facets": (
                Facet(name="multimodal", value="visual_solve"),
                Facet(name="verifier_type", value="numeric"),
            ),
            "evidence": (),
        }
    )
    allowed_pair = factories.qa_pair_row(ctx_allowed.id, recipe="visual_solve").model_copy(
        update={
            "id": digest_of({"p": "allowed"}),
            "doc_sha256": names["doc_allowed"],
            "question": "Compute the openly licensed chart's gain.",
            "answer": "Final answer: 25%",
            "short_answer": "25%",
            "facets": (
                Facet(name="multimodal", value="visual_solve"),
                Facet(name="verifier_type", value="numeric"),
            ),
            "evidence": (),
        }
    )
    text_pair = factories.qa_pair_row(ctx_blocked.id, recipe="qa").model_copy(
        update={
            "id": digest_of({"p": "text"}),
            "doc_sha256": names["doc_blocked"],
            "question": "What does the text mention about Chart 1?",
            "answer": "It mentions visual material.",
            "short_answer": "visual material",
            "facets": (Facet(name="question", value="fact"),),
            "evidence": (),
        }
    )
    _insert_pairs(root, [orphan_pair, allowed_pair, text_pair])
    assert _pair_images(sctx, orphan_pair) == ()

    # Defense in depth at export: orphaned visual_solve pair is dropped, allowed visual_solve & text qa remain
    config = WorkspaceConfig(
        exports={"optout": profile},
        recipes={"visual_solve": VisualSolveRecipe(source="optout"), "qa": QaRecipe(source="optout")},
    )
    result = Exporter(root, config).export("optout")
    exported_qa = {row["qa_ids"][0] for row in pq.read_table(result.path / "rl" / "meta.parquet").to_pylist()}
    assert orphan_pair.id not in exported_qa
    assert allowed_pair.id in exported_qa
    assert text_pair.id in exported_qa
    manifest = json.loads((result.path / "manifest.json").read_text())
    assert manifest["summary"]["synthetic_excluded"]["pairs_missing_images"] == 1


# ---------------------------------------------------------------- B12: _contrastive_abstain sample collision


def test_b12_contrastive_abstain_parse_failure_does_not_collide_sample_indices() -> None:
    img = _attachment()
    ctx = passage().model_copy(update={"asset_ids": (img.sha256,)})
    valid_json = json.dumps(
        {
            "question": "What value is plotted for Busan in Figure 1?",
            "answer": "Figure 1 plots 55 for Busan.",
            "short_answer": "55",
            "unanswerable_question": "What revenue did Jeju report in 2025 according to Figure 1?",
            "abstention_reply": "The chart does not provide any information about Jeju revenue.",
            "visual_evidence": [{"image_index": 1, "bbox": None, "label": "chart"}],
        }
    )

    # sample=0 succeeds (0, 1), sample=1 fails JSON (must be 2, not 1!)
    calls = {"n": 0}

    def first_ok_second_bad(_ask: Any) -> tuple[str, str]:
        idx = calls["n"]
        calls["n"] += 1
        return (valid_json, "stop") if idx == 0 else ("not json", "stop")

    made = produce(
        "ca", ContrastiveAbstainRecipe(samples=2), ctx, Scripted(first_ok_second_bad), VERIFIER, images=(img,)
    )
    assert len(made) == 3
    assert all(isinstance(item, QaCandidate) for item in made)
    samples = [item.sample for item in made if isinstance(item, QaCandidate)]
    assert samples == [0, 1, 2]
    assert len(set(samples)) == len(samples)

    # Reverse: sample=0 fails JSON (0), sample=1 succeeds (2, 3)
    calls["n"] = 0

    def first_bad_second_ok(_ask: Any) -> tuple[str, str]:
        idx = calls["n"]
        calls["n"] += 1
        return ("not json", "stop") if idx == 0 else (valid_json, "stop")

    made_rev = produce(
        "ca", ContrastiveAbstainRecipe(samples=2), ctx, Scripted(first_bad_second_ok), VERIFIER, images=(img,)
    )
    samples_rev = [item.sample for item in made_rev if isinstance(item, QaCandidate)]
    assert samples_rev == [0, 2, 3]
    assert len(set(samples_rev)) == len(samples_rev)
