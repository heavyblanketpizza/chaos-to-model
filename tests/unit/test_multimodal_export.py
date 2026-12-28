# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportPrivateUsage=false

import io
import json
from dataclasses import replace
from pathlib import Path

import mlcroissant as mlc
import pyarrow as pa
import pyarrow.json as paj
import pyarrow.parquet as pq
import pytest
from PIL import Image

from chaos_to_model.adapters.figure_images import neutral_grey_image
from chaos_to_model.adapters.vlm_student import MlxVlmStudent, VlmSnapshot
from chaos_to_model.config import (
    BridgeRecipe,
    ExportProfile,
    InterleavedQaRecipe,
    ProxyConfig,
    QaRecipe,
    Recipe,
    SolveRecipe,
    VisualGroundRecipe,
    VisualSolveRecipe,
    WorkspaceConfig,
)
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.lineage import Lineage
from chaos_to_model.core.multimodal import AssetRole, asset_segment, text_segment
from chaos_to_model.core.proxy import compare_arms, family_warning, model_family, multimodal_delta
from chaos_to_model.core.synthesis import SetKind, refuses
from chaos_to_model.export import scoring, verifier
from chaos_to_model.export.bundle import Exporter, _recipe, _write_decontamination
from chaos_to_model.export.cards import croissant, dataset_card, disclosure
from chaos_to_model.export.decontamination import (
    Decontamination,
    SetScreen,
    Targets,
    VisualAsset,
    VisualHit,
    VisualScreen,
    screen_corpus,
    visual_screen,
)
from chaos_to_model.export.records import ExportBlock, HfImage, make_record, record_id
from chaos_to_model.export.sets import (
    BBOX_SYSTEM,
    MULTIMODAL_SYSTEM,
    RL_BBOX_INSTRUCTION,
    RL_INSTRUCTION,
    RL_MULTIMODAL_INSTRUCTION,
    SYSTEM,
    Sets,
    build_sets,
    rl_instruction,
    rl_system,
)
from chaos_to_model.export.shards import shard_plan, write_shards
from chaos_to_model.proxy import _conversation, _question, _said, score_multimodal_reply
from chaos_to_model.proxy import parts as proxy_parts
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import (
    Annotations,
    AssetRow,
    BlockRow,
    ContextRow,
    Evidence,
    Facet,
    HeadRow,
    QaPairRow,
    make_object,
    utcnow,
)
from chaos_to_model.store.tables import TableStore
from chaos_to_model.store.views import connect
from tests import factories
from tests.curation import Seed, curate, native, seed_workspace
from tests.unit.test_cards import CC_BY, PUBLIC_DOMAIN, summary
from tests.unit.test_sets import OTHER, PASSAGE, built, facts


def _png_bytes(color: tuple[int, int, int] = (20, 120, 200), size: tuple[int, int] = (16, 16)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_export_block_rejects_illegal_combinations() -> None:
    assert ExportBlock(type="text", text="hello").text == "hello"
    assert ExportBlock(type="image", image_index=0).image_index == 0
    with pytest.raises(ValueError, match="text export block"):
        ExportBlock(type="text", text=None)
    with pytest.raises(ValueError, match="text export block"):
        ExportBlock(type="text", text="hello", image_index=0)
    with pytest.raises(ValueError, match="image export block"):
        ExportBlock(type="image", image_index=-1)
    with pytest.raises(ValueError, match="image export block"):
        ExportBlock(type="image", image_index=0, text="bad")


def test_make_record_interleaves_segments_and_asset_ids_and_hashes_images() -> None:
    sha_a = "a" * 64
    sha_b = "b" * 64
    img_a = HfImage(bytes=_png_bytes((255, 0, 0)), path="assets/a.png")
    img_b = HfImage(bytes=_png_bytes((0, 255, 0)), path="assets/b.png")
    seg_block = replace(
        factories.kept_block("Before figure.", 0),
        segments=(
            text_segment("Before figure."),
            asset_segment(sha_a, AssetRole.FIGURE),
        ),
        asset_ids=(sha_a,),
    )
    fallback_block = replace(
        factories.kept_block("After figure.", 0),
        segments=None,
        asset_ids=(sha_b,),
    )
    built = make_record(
        [seg_block, fallback_block],
        factories.chosen_document(),
        factories.step("export"),
        tokenizer=factories.WordCounter(),
        assets={sha_a: img_a, sha_b: img_b},
    )
    assert built.images == (img_a, img_b)
    assert built.blocks == (
        ExportBlock(type="text", text="Before figure."),
        ExportBlock(type="image", image_index=0),
        ExportBlock(type="text", text="After figure."),
        ExportBlock(type="image", image_index=1),
    )
    assert built.id == record_id(
        built.doc_sha256, built.text, None, image_paths=("assets/a.png", "assets/b.png")
    )
    assert built.id != record_id(built.doc_sha256, built.text, None)


def test_write_shards_plans_by_image_bytes_and_attaches_hf_metadata(tmp_path: Path) -> None:
    png = _png_bytes((10, 20, 30), size=(64, 64))
    img = HfImage(bytes=png, path="assets/fig.png")
    r1 = factories.export_record("train", "a", CC_BY).model_copy(
        update={"blocks": (ExportBlock(type="image", image_index=0),), "images": (img,)}
    )
    r2 = factories.export_record("train", "b", CC_BY).model_copy(
        update={"blocks": (ExportBlock(type="image", image_index=0),), "images": (img,)}
    )
    planned = shard_plan([r1, r2], shard_rows=10, shard_bytes=len(png) + 10)
    assert len(planned) == 2
    shards = write_shards(tmp_path, [r1, r2], shard_rows=10, shard_bytes=1 << 20)
    assert len(shards) == 1
    schema = pq.read_schema(tmp_path / shards[0].path)
    assert b"huggingface" in (schema.metadata or {})
    hf_meta = json.loads(schema.metadata[b"huggingface"].decode("utf-8"))
    assert hf_meta["info"]["features"]["images"]["feature"]["_type"] == "Image"
    expected_images = pa.field(
        "images",
        pa.list_(pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])),
        nullable=True,
    )
    assert schema.field("images") == expected_images


def test_croissant_card_and_disclosure_handle_multimodal_images(tmp_path: Path) -> None:
    png = _png_bytes((80, 160, 240))
    img = HfImage(bytes=png, path="assets/chart.png")
    with_img = factories.export_record("train", "훈련 문장입니다.", CC_BY).model_copy(
        update={
            "blocks": (
                ExportBlock(type="text", text="훈련 문장입니다."),
                ExportBlock(type="image", image_index=0),
            ),
            "images": (img,),
        }
    )
    plain = factories.export_record("test", "시험 문장입니다.", PUBLIC_DOMAIN)
    shards = write_shards(tmp_path, [with_img, plain], shard_rows=10, shard_bytes=1 << 20)
    facts_summary = summary(tmp_path / "unused").model_copy(update={"shards": shards, "image_count": 1})

    (tmp_path / "croissant.json").write_text(json.dumps(croissant(facts_summary)))
    ds = mlc.Dataset(jsonld=str(tmp_path / "croissant.json"))
    assert ds.metadata.ctx.issues.errors == set()
    assert ds.metadata.ctx.issues.warnings == set()
    rows = {row["corpus/split"]: row for row in ds.records("corpus")}
    decoded = rows[b"train"]["corpus/images"]
    assert isinstance(decoded, list)
    assert len(decoded) == 1
    assert decoded[0].size == (16, 16)
    assert rows[b"test"]["corpus/images"] is None

    card = dataset_card(facts_summary)
    assert "- image-text-to-text\n" in card
    art53: dict[str, object] = disclosure(facts_summary)["eu_ai_act_article_53_1_d"]  # type: ignore[assignment]
    general: dict[str, object] = art53["1. General information"]  # type: ignore[assignment]
    info: dict[str, object] = general["1.3 Modalities, overall training data size and other characteristics"]  # type: ignore[assignment]
    assert info["modalities"] == ["text", "image"]
    assert info["images"] == 1


@pytest.mark.parametrize("trainer", ["trl", "mlx-vlm", "verl", "openai"])
def test_multimodal_set_renderers_and_visual_decontamination(trainer: str) -> None:
    shared_sha = "a" * 64
    other_sha = "b" * 64
    train_clean = replace(
        facts(1, PASSAGE, work="w1", split="train"),
        images=("assets/b.png",),
        visual_assets=(VisualAsset(asset_sha256=other_sha, phash="0000000000000000"),),
        verifier_type="numeric",
    )
    train_leaking = replace(
        facts(2, OTHER, work="w2", split="train"),
        images=("assets/a.png",),
        visual_assets=(VisualAsset(asset_sha256=shared_sha, phash="ffffffffffffffff"),),
    )
    held_out = replace(
        facts(
            3, "Completely distinct held-out passage about astronomy and telescopes.", work="w3", split="test"
        ),
        images=("assets/a.png",),
        visual_assets=(VisualAsset(asset_sha256=shared_sha, phash="ffffffffffffffff"),),
    )
    profile = ExportProfile(trainer=trainer, abstain_share=0.0)  # type: ignore[arg-type]
    sets = build_sets([train_clean, train_leaking, held_out], profile, factories.step("export"))
    assert sets.decontamination is not None
    assert sets.decontamination.visual is not None
    assert sets.decontamination.visual.removed >= 1
    kept_train_rl = [row for row in sets.rows[SetKind.RL] if row.split == "train"]
    assert len(kept_train_rl) == 1
    row = kept_train_rl[0].row
    if trainer == "verl":
        assert row["reward_model"]["ground_truth"] == "36 pamphlets"
        assert row["extra_info"]["verifier_type"] == "numeric"
        assert row["images"] == ["assets/b.png"]
    elif trainer == "openai":
        assert row["messages"][1]["content"][0]["type"] == "image_url"
        assert row["verifier_type"] == "numeric"
    else:
        assert row["images"] == ["assets/b.png"]
        assert row["verifier_type"] == "numeric"


def test_multimodal_verifiers_and_scoring() -> None:
    assert verifier.score_numeric("42.0%", "40%") == 1.0
    assert verifier.score_numeric("0.40", "40%") == 1.0
    assert verifier.score_numeric("40%", "0.40") == 1.0
    assert verifier.score_numeric("50%", "40%") == 0.0
    assert verifier.score_numeric("0.0", "0") == 1.0
    assert verifier.score_numeric("0.01", "0") == 0.0
    assert verifier.score_numeric("0.2", "0") == 0.0
    assert verifier.score_numeric("text", "text") == 1.0

    assert verifier.score_bbox_iou("[0.1, 0.1, 0.5, 0.5]", "[0.1, 0.1, 0.5, 0.5]") == 1.0
    assert verifier.score_bbox_iou("[100, 100, 500, 500]", "[0.1, 0.1, 0.5, 0.5]") == 1.0
    assert verifier.score_bbox_iou("[0.0, 0.0, 0.5, 0.5]", "[0.0, 0.0, 0.5, 0.5]") == 1.0
    assert verifier.score_bbox_iou("[0, 0, 500, 500]", "[0.0, 0.0, 0.5, 0.5]") == 1.0
    assert verifier.score_bbox_iou("[50, 50, 250, 250]", "[0.1, 0.1, 0.5, 0.5]", scale=500.0) == 1.0
    assert verifier.score_bbox_iou("[0.0, 0.0, 0.1, 0.1]", "[0.8, 0.8, 0.9, 0.9]") == 0.0
    assert verifier.score_bbox_iou("not a box", "[0.1, 0.1, 0.5, 0.5]") == 0.0
    assert verifier.score_bbox_iou("[0.5, 0.5, 0.1, 0.1]", "[0.1, 0.1, 0.5, 0.5]") == 0.0
    for bad_box in (
        "[-0.1, 0.0, 0.5, 0.5]",
        "[-10, 0, 500, 500]",
        "[0.0, 0.0, 1.5, 1.5]",
        "[0.0, 0.0, 1500.0, 1500.0]",
    ):
        assert verifier._parse_box(bad_box) is None, bad_box
        assert verifier.score_bbox_iou(bad_box, "[0.0, 0.0, 0.5, 0.5]") == 0.0, bad_box

    assert verifier.score_anls("Pamphlets", "Pamphlet") > 0.8
    assert verifier.score_anls("completely different", "1876") == 0.0
    assert verifier.score_anls("", "1876") == 0.0
    assert verifier.score_anls("1876", "") == 0.0

    assert scoring.anls("Pamphlets", "Pamphlet") > 0.8
    assert scoring.relaxed_numeric("102", "100") == 1.0
    assert score_multimodal_reply("102", "100", verifier_type="numeric") == 1.0
    assert score_multimodal_reply("Pamphlets", "Pamphlet", verifier_type="anls") > 0.8
    assert (
        score_multimodal_reply("[0.1, 0.1, 0.5, 0.5]", "[0.1, 0.1, 0.5, 0.5]", verifier_type="bbox_iou")
        == 1.0
    )

    multimodal_completion = [{"role": "assistant", "content": [{"type": "text", "text": "41%"}]}]
    assert verifier.reward([multimodal_completion], ["40%"], verifier_type="numeric") == [1.0]
    assert verifier.reward(
        ["41%", "[0.1, 0.1, 0.5, 0.5]"],
        ["40%", "[0.1, 0.1, 0.5, 0.5]"],
        verifier_type=["numeric", "bbox_iou"],
    ) == [1.0, 1.0]


def test_visual_and_corpus_decontamination_layers() -> None:
    exact_target = VisualAsset(asset_sha256="1" * 64, phash="0000000000000000")
    phash_target = VisualAsset(asset_sha256="2" * 64, phash="0000000000000000")
    embed_target = VisualAsset(asset_sha256="3" * 64, phash=None, embedding=(1.0, 0.0, 0.0))

    removed, screen_res = visual_screen(
        [
            ("r-exact", (VisualAsset(asset_sha256="1" * 64),)),
            ("r-phash", (VisualAsset(asset_sha256="9" * 64, phash="0000000000000003"),)),
            ("r-embed", (VisualAsset(asset_sha256="8" * 64, embedding=(0.99, 0.05, 0.0)),)),
            (
                "r-clean",
                (VisualAsset(asset_sha256="7" * 64, phash="ffffffffffffffff", embedding=(0.0, 1.0, 0.0)),),
            ),
        ],
        {"t1": (exact_target,), "t2": (phash_target,), "t3": (embed_target,)},
    )
    assert removed == {"r-exact", "r-phash", "r-embed"}
    assert {hit.kind for hit in screen_res.hits} == {"exact", "phash", "embedding"}

    targets = Targets()
    targets.add("p1", ("alpha beta gamma delta epsilon zeta eta theta iota",), meaning="m")
    c_removed, c_screen, c_hits = screen_corpus(
        [
            ("c1", "train", "prefix alpha beta gamma delta epsilon zeta eta theta suffix"),
            ("c2", "test", "alpha beta gamma delta epsilon zeta eta theta iota"),
            ("c3", "train", "completely unrelated clean corpus sentence here today"),
        ],
        targets,
    )
    assert c_removed == {"c1"}
    assert (c_screen.screened, c_screen.removed) == (2, 1)
    assert len(c_hits) == 1


def test_multimodal_proxy_stats_student_helpers_and_refusals(tmp_path: Path) -> None:
    delta = multimodal_delta([1.0, 1.0, 0.5, 0.5], [0.0, 0.2, 0.1, 0.0], ["w1", "w2", "w1", "w2"])
    assert delta.acc_image.mean == pytest.approx(0.75)
    assert delta.modality_gain.mean > 0.6
    assert delta.text_leakage.mean == delta.acc_blind.mean

    arms = compare_arms(
        {"caption": [0.4, 0.5], "figure": [0.8, 0.9], "page": [0.7, 0.8]},
        ["w1", "w2"],
        baseline="caption",
    )
    assert [arm.candidate for arm in arms] == ["figure", "page"]
    assert arms[0].difference.mean == pytest.approx(0.4)

    assert model_family("Qwen/Qwen4-35B-A3B") == "qwen"
    assert model_family("org/custom-v1") == "custom"
    assert family_warning("Qwen/Qwen3-VL-4B-Instruct", ["Qwen/Qwen4-35B-A3B"]) is not None
    assert family_warning("Qwen/Qwen3-VL-4B-Instruct", ["google/gemma-4-26B-A4B"]) is None

    grey = neutral_grey_image(32, 32)
    with Image.open(io.BytesIO(grey)) as img:
        assert img.size == (32, 32)
        assert img.getpixel((0, 0)) == (128, 128, 128)

    with pytest.raises(Exception, match="mlx-vlm"):
        MlxVlmStudent().version()
    with (
        pytest.raises(Exception, match="mlx-vlm"),
        MlxVlmStudent().tune(
            VlmSnapshot(model="test/vlm", path=tmp_path, revision="rev"),
            [],
            adapters=tmp_path,
            config=ProxyConfig(),
            log=tmp_path / "t.log",
        ),
    ):
        pass

    assert refuses("The chart does not show that value.")
    assert refuses("그림에는 그 내용이 표시되지 않습니다.")

    mm_row = {
        "id": "r" * 64,
        "messages": [
            {"role": "system", "content": "Answer."},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Passage:\n\nHello.\n\nQuestion: What?"},
                ],
            },
            {"role": "assistant", "content": "Hello"},
        ],
        "answer": "Hello",
    }
    conv = _conversation(mm_row, trl=False)
    assert _said(conv[1]) == ["Hello.", "What?"]
    rl_row = {
        "id": "r" * 64,
        "messages": conv[:2],
        "answer": "Hello",
    }
    q = _question(rl_row, {"qa_ids": ["q1"], "work_ids": ["w1"], "split": "test"}, trl=False)
    assert q.question == "What?"


def _assert_arrow_jsonl(rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    payload = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
    table = paj.read_json(io.BytesIO(payload.encode("utf-8")))
    assert table.num_rows == len(rows)


def _text_block(text: str) -> list[dict[str, str]]:
    return [{"type": "text", "text": text}]


def _has_image_part(content: object) -> bool:
    return isinstance(content, list) and any(
        isinstance(part, dict) and part.get("type") in ("image", "image_url") for part in content
    )


def test_bbox_iou_uses_bounding_box_prompt_and_skips_corrupting_variants() -> None:
    base = facts(1, PASSAGE, work="w1", short="[0.1000, 0.2500, 0.4500, 0.8000]")
    bbox_facts = replace(
        base,
        pair=base.pair.model_copy(
            update={"question": "Locate the scale bar in image 1.", "answer": "Bottom left corner."}
        ),
        images=("assets/fig1.png",),
        verifier_type="bbox_iou",
    )
    donor_facts = facts(2, OTHER, work="w2")

    for trainer in ("mlx-vlm", "trl", "verl", "openai", "mlx"):
        sets = built(
            [bbox_facts, donor_facts],
            ExportProfile(trainer=trainer, sets=(SetKind.SFT, SetKind.RL), abstain_share=0.0),
        )
        for kind_rows in (*sets.rows.values(), sets.variants):
            _assert_arrow_jsonl([row.row for row in kind_rows])
        rl_row = next(row.row for row in sets.rows[SetKind.RL] if row.meta.qa_ids == (bbox_facts.pair.id,))
        if trainer == "mlx":
            assert rl_row["system"] == BBOX_SYSTEM
            assert rl_row["prompt"].endswith(RL_BBOX_INSTRUCTION)
            assert RL_INSTRUCTION not in rl_row["prompt"]
            assert proxy_parts(rl_row["prompt"]) == (PASSAGE, "Locate the scale bar in image 1.")
        else:
            msgs = rl_row["prompt"] if trainer in ("trl", "verl") else rl_row["messages"]
            assert msgs[0]["content"] == _text_block(BBOX_SYSTEM)
            bbox_text = msgs[1]["content"][-1]["text"]
            assert bbox_text.endswith(RL_BBOX_INSTRUCTION)
            assert RL_INSTRUCTION not in bbox_text
            assert proxy_parts(bbox_text) == (PASSAGE, "Locate the scale bar in image 1.")

        sft_bbox = [
            row
            for row in sets.rows[SetKind.SFT]
            if row.meta.qa_ids == (bbox_facts.pair.id,) and row.meta.variant == "short"
        ]
        assert len(sft_bbox) == 1
        sft_msgs = sft_bbox[0].row["prompt"] if trainer == "trl" else sft_bbox[0].row["messages"]
        assert sft_msgs[0]["content"] == _text_block(BBOX_SYSTEM)
        assert sft_msgs[1]["content"][-1]["text"].endswith(RL_BBOX_INSTRUCTION)

        bbox_variants = [row for row in sets.variants if row.meta.qa_ids == (bbox_facts.pair.id,)]
        variant_names = {row.row["variant"] for row in bbox_variants}
        assert "closed" not in variant_names
        assert "twin_number" not in variant_names
        assert "twin_insert" in variant_names
        for row in bbox_variants:
            if row.row["variant"] == "twin_insert":
                assert row.row["answer"] == "[0.1000, 0.2500, 0.4500, 0.8000]"
                if trainer == "mlx":
                    assert row.row["system"] == BBOX_SYSTEM
                    assert row.row["prompt"].endswith(RL_BBOX_INSTRUCTION)
                else:
                    key_name = "prompt" if trainer in ("trl", "verl") else "messages"
                    assert row.row[key_name][0]["content"] == _text_block(BBOX_SYSTEM)
                    assert row.row[key_name][1]["content"][-1]["text"].endswith(RL_BBOX_INSTRUCTION)


def test_bbox_iou_distractor_and_preference_prompts_match_image_presence() -> None:
    assert rl_system("bbox_iou", multimodal=False) == SYSTEM
    assert rl_instruction("bbox_iou", multimodal=False) == RL_INSTRUCTION
    assert rl_system("bbox_iou", multimodal=True) == BBOX_SYSTEM
    assert rl_instruction("bbox_iou", multimodal=True) == RL_BBOX_INSTRUCTION

    base = facts(1, PASSAGE, work="w1", short="[0.1000, 0.2500, 0.4500, 0.8000]")
    bbox_facts = replace(
        base,
        pair=base.pair.model_copy(
            update={"question": "Locate the scale bar in image 1.", "answer": "Bottom left corner."}
        ),
        images=("assets/fig1.png",),
        verifier_type="bbox_iou",
    )
    donor_facts = facts(2, OTHER, work="w2")

    for trainer in ("mlx-vlm", "trl", "verl", "openai", "mlx"):
        sets = built(
            [bbox_facts, donor_facts],
            ExportProfile(
                trainer=trainer,
                sets=(SetKind.SFT, SetKind.RL, SetKind.PREFERENCE),
                abstain_share=1.0,
            ),
        )
        for kind_rows in (*sets.rows.values(), sets.variants):
            _assert_arrow_jsonl([row.row for row in kind_rows])
        bbox_prefs = {
            row.meta.variant: row.row
            for row in sets.rows[SetKind.PREFERENCE]
            if row.meta.qa_ids == (bbox_facts.pair.id,)
        }
        assert set(bbox_prefs) == {"prefer_answer", "prefer_abstain"}
        for pref_variant, expected_sys in (("prefer_answer", BBOX_SYSTEM), ("prefer_abstain", SYSTEM)):
            pref_row = bbox_prefs[pref_variant]
            if trainer in ("trl", "verl"):
                assert pref_row["prompt"][0]["content"] == _text_block(expected_sys)
            elif trainer == "openai":
                assert pref_row["input"]["messages"][0]["content"] == _text_block(expected_sys)
            else:
                assert pref_row["system"] == expected_sys

        distractors = [
            row.row
            for row in sets.variants
            if row.meta.qa_ids == (bbox_facts.pair.id,) and row.row["variant"] == "distractor"
        ]
        assert len(distractors) == 1
        row = distractors[0]
        if trainer == "openai":
            assert "images" not in row
        else:
            assert row["images"] == []
        if trainer == "mlx":
            assert row["system"] == SYSTEM
            assert row["prompt"].endswith(RL_INSTRUCTION)
        else:
            key_name = "prompt" if trainer in ("trl", "verl") else "messages"
            assert row[key_name][0]["content"] == _text_block(SYSTEM)
            assert row[key_name][1]["content"][0]["type"] == "text"
            assert row[key_name][1]["content"][0]["text"].endswith(RL_INSTRUCTION)


def test_bbox_iou_multimodal_abstention_keeps_bbox_system_without_shortcut() -> None:
    base = facts(1, PASSAGE, work="w1", short="[0.1000, 0.2500, 0.4500, 0.8000]")
    bbox_facts = replace(
        base,
        pair=base.pair.model_copy(
            update={"question": "Locate the scale bar in image 1.", "answer": "Bottom left corner."}
        ),
        images=("assets/fig1.png",),
        verifier_type="bbox_iou",
    )
    mm_donor = replace(facts(2, OTHER, work="w2"), images=("assets/fig2.png",))

    for trainer in ("mlx-vlm", "trl", "verl", "openai", "mlx"):
        sets = built(
            [bbox_facts, mm_donor],
            ExportProfile(
                trainer=trainer,
                sets=(SetKind.SFT, SetKind.PREFERENCE),
                abstain_share=1.0,
                sft_abstain=True,
            ),
        )
        for kind_rows in sets.rows.values():
            _assert_arrow_jsonl([row.row for row in kind_rows])
        abstain_sft = [
            row.row
            for row in sets.rows[SetKind.SFT]
            if row.meta.qa_ids == (bbox_facts.pair.id,) and row.meta.variant == "abstain"
        ]
        assert len(abstain_sft) == 1
        sft_msgs = abstain_sft[0]["prompt"] if trainer == "trl" else abstain_sft[0]["messages"]
        assert sft_msgs[0]["content"] == _text_block(BBOX_SYSTEM)

        bbox_prefs = {
            row.meta.variant: row.row
            for row in sets.rows[SetKind.PREFERENCE]
            if row.meta.qa_ids == (bbox_facts.pair.id,)
        }
        assert set(bbox_prefs) == {"prefer_answer", "prefer_abstain"}
        for pref_variant in ("prefer_answer", "prefer_abstain"):
            pref_row = bbox_prefs[pref_variant]
            if trainer in ("trl", "verl"):
                assert pref_row["prompt"][0]["content"] == _text_block(BBOX_SYSTEM)
            elif trainer == "openai":
                assert pref_row["input"]["messages"][0]["content"] == _text_block(BBOX_SYSTEM)
            else:
                assert pref_row["system"] == BBOX_SYSTEM, (trainer, pref_variant)


def test_multimodal_export_uses_multimodal_system_prompts() -> None:
    mm_facts = replace(facts(1, PASSAGE, work="w1"), images=("assets/fig1.png",))
    text_base = facts(2, OTHER, work="w2", short="Busan")
    text_facts = replace(
        text_base,
        pair=text_base.pair.model_copy(
            update={
                "question": "Which port did merchants from Osaka settle in?",
                "answer": "Merchants from Osaka settled in Busan.",
                "evidence": (Evidence(quote=OTHER, start=0, end=len(OTHER)),),
            }
        ),
    )

    for trainer in ("mlx-vlm", "trl", "verl", "openai", "mlx"):
        sets = built(
            [mm_facts, text_facts],
            ExportProfile(
                trainer=trainer,
                sets=(SetKind.SFT, SetKind.RL, SetKind.PREFERENCE),
                abstain_share=1.0,
                sft_abstain=True,
            ),
        )
        for kind_rows in (*sets.rows.values(), sets.variants):
            _assert_arrow_jsonl([row.row for row in kind_rows])
        rl_by_ans = {row.row["answer"]: row.row for row in sets.rows[SetKind.RL]}
        mm_rl, text_rl = rl_by_ans["36 pamphlets"], rl_by_ans["Busan"]
        if trainer == "mlx":
            assert mm_rl["system"] == MULTIMODAL_SYSTEM
            assert mm_rl["prompt"].endswith(RL_MULTIMODAL_INSTRUCTION)
            assert proxy_parts(mm_rl["prompt"]) == (PASSAGE, mm_facts.pair.question)
            assert text_rl["system"] == SYSTEM
            assert text_rl["prompt"].endswith(RL_INSTRUCTION)
            assert text_rl["images"] == []
        else:
            key = "prompt" if trainer in ("trl", "verl") else "messages"
            assert mm_rl[key][0]["content"] == _text_block(MULTIMODAL_SYSTEM)
            mm_text = mm_rl[key][1]["content"][-1]["text"]
            assert mm_text.endswith(RL_MULTIMODAL_INSTRUCTION)
            assert proxy_parts(mm_text) == (PASSAGE, mm_facts.pair.question)
            assert text_rl[key][0]["content"] == _text_block(SYSTEM)
            assert text_rl[key][1]["content"][0]["type"] == "text"
            assert text_rl[key][1]["content"][0]["text"].endswith(RL_INSTRUCTION)
            if trainer != "openai":
                assert text_rl["images"] == []

        for row in sets.rows[SetKind.SFT]:
            msgs = row.row["prompt"] if trainer == "trl" else row.row["messages"]
            has_img = bool(row.row.get("images")) or _has_image_part(msgs[1]["content"])
            assert msgs[0]["content"] == _text_block(MULTIMODAL_SYSTEM if has_img else SYSTEM)
            if trainer == "trl":
                assert row.row["completion"][0]["content"][0]["type"] == "text"
            else:
                assert msgs[-1]["content"][0]["type"] == "text"

        pref_rows = sets.rows[SetKind.PREFERENCE]
        assert len(pref_rows) >= 2
        for row in pref_rows:
            if trainer in ("trl", "verl"):
                has_img = bool(row.row.get("images"))
                assert row.row["prompt"][0]["content"] == _text_block(
                    MULTIMODAL_SYSTEM if has_img else SYSTEM
                )
                assert row.row["chosen"][0]["content"][0]["type"] == "text"
                assert row.row["rejected"][0]["content"][0]["type"] == "text"
            elif trainer == "openai":
                msgs = row.row["input"]["messages"]
                has_img = _has_image_part(msgs[1]["content"])
                assert msgs[0]["content"] == _text_block(MULTIMODAL_SYSTEM if has_img else SYSTEM)
                assert row.row["preferred_output"][0]["content"][0]["type"] == "text"
                assert row.row["non_preferred_output"][0]["content"][0]["type"] == "text"
            else:
                has_img = bool(row.row.get("images"))
                assert row.row["system"] == (MULTIMODAL_SYSTEM if has_img else SYSTEM)
                assert isinstance(row.row["images"], list)


def test_recipe_summary_preserves_multimodal_kinds_and_decontamination_counts_visual_hits(
    tmp_path: Path,
) -> None:
    vs_pair = factories.qa_pair_row().model_copy(update={"recipe": "visual_solve"})
    alt_pair = factories.qa_pair_row().model_copy(update={"recipe": "questions.research"})
    assert _recipe("visual_solve", [vs_pair], {"visual_solve": "visual_solve"}).kind == "visual_solve"
    assert _recipe("questions.research", [alt_pair], {"visual_solve": "visual_solve"}).kind == "qa"

    sets_obj = Sets(
        decontamination=Decontamination(
            targets=1,
            sets={"sft": SetScreen(screened=1, removed=0, long=0)},
            hits=(),
            visual=VisualScreen(
                targets=1,
                screened=1,
                removed=1,
                hits=(VisualHit(id="r1", targets=("t1",), kind="exact", distance=0.0),),
            ),
        )
    )
    decontam_file = _write_decontamination(tmp_path, sets_obj)
    assert decontam_file is not None
    assert decontam_file.rows == 1


def _seed_multimodal_export_workspace(tmp_path: Path) -> tuple[Path, WorkspaceConfig]:
    root = tmp_path / "ws"
    profile = ExportProfile(
        rights=WorkspaceConfig().exports["research"].rights,
        sensitivity=WorkspaceConfig().exports["research"].sensitivity,
        recipes=("visual_solve", "visual_ground", "interleaved_qa"),
        trainer="mlx-vlm",
        sign=False,
        judge=False,
        abstain_share=0.0,
    )
    config = WorkspaceConfig(
        recipes={
            "visual_solve": VisualSolveRecipe(),
            "visual_ground": VisualGroundRecipe(),
            "interleaved_qa": InterleavedQaRecipe(),
        },
        exports={"research": profile},
    )
    body = "A long enough paragraph describing Figure 1 and its experimental measurements cleanly. " * 4
    names = seed_workspace(root, {"doc.html": Seed(native(("title", "Charts"), body))}, config=config)
    assert curate(root, config).exit_code == 0
    doc = names["doc.html"]
    tables = TableStore(root)
    heads = dict(
        connect(tables).execute("select entity, producer from t_heads where key = ?", [doc]).fetchall()
    )
    png_bytes = _png_bytes((50, 100, 150))
    asset_sha = ObjectStore(root).put_bytes(png_bytes)
    block_ids = tuple(block.id for block in tables.rows("blocks", BlockRow))
    policy = digest_of(profile.view)
    lineage = Lineage(sources=(), steps=(factories.step("contexts"),))
    ann = Annotations(language=heads["language"], pii=heads["pii"], quality=heads["quality"])
    ctx_prod = digest_of({"ctx": doc})
    ctx_ok = make_object(
        ContextRow,
        producer=ctx_prod,
        lineage=lineage,
        doc_sha256=doc,
        profile="research",
        policy=policy,
        composition=heads["composition"],
        annotations=ann,
        context_no=0,
        text="Figure 1 shows the experimental measurements.",
        text_sha256=digest_of("ctx-ok"),
        chars=45,
        language="en",
        block_ids=block_ids,
        block_starts=tuple(range(len(block_ids))),
        pages=(),
        redactions=0,
        asset_ids=(asset_sha,),
    )
    ctx_missing = ctx_ok.model_copy(
        update={
            "id": digest_of("ctx-missing-row"),
            "context_no": 1,
            "text": "Figure 2 is missing from CAS.",
            "text_sha256": digest_of("ctx-missing"),
            "chars": 29,
            "asset_ids": ("f" * 64,),
        }
    )
    asset_row = make_object(
        AssetRow,
        producer=digest_of({"asset": doc}),
        lineage=lineage,
        doc_sha256=doc,
        parse_id=None,
        anchor="#/pictures/0",
        role=AssetRole.FIGURE,
        asset_sha256=asset_sha,
        parent_page_sha256=None,
        mime_type="image/png",
        width=16,
        height=16,
        byte_size=len(png_bytes),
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

    def _mm_pair(recipe: str, context: ContextRow, q: str, short: str, vtype: str | None) -> QaPairRow:
        facets = [Facet(name="multimodal", value=recipe)]
        if vtype is not None:
            facets.append(Facet(name="verifier_type", value=vtype))
        return make_object(
            QaPairRow,
            producer=digest_of({"syn": recipe, "ctx": context.id}),
            lineage=lineage,
            recipe=recipe,
            context_id=context.id,
            doc_sha256=doc,
            sample=0,
            facets=tuple(facets),
            question=q,
            answer=f"Answer: {short}",
            short_answer=short,
            evidence=(),
            language="en",
            generator_model="stub/vlm",
            revision="unpinned",
            prompt_id="p" * 64,
            seed=1,
            generation_id=digest_of({"gen": recipe, "ctx": context.id}),
            finish_reason="stop",
            checks=(),
            accepted=True,
        )

    pairs = [
        _mm_pair("visual_solve", ctx_ok, "Compute the gain in Figure 1.", "15%", "numeric"),
        _mm_pair("visual_ground", ctx_ok, "Locate the legend.", "[0.1, 0.2, 0.5, 0.6]", "bbox_iou"),
        _mm_pair("interleaved_qa", ctx_missing, "What is shown in Figure 2?", "10", None),
    ]
    tables.insert_if_absent("contexts", [ctx_ok, ctx_missing])
    tables.insert_if_absent("assets", [asset_row])
    tables.insert_if_absent("qa_pairs", pairs)
    tables.upsert_heads(
        [
            HeadRow(
                entity="contexts", key=f"research:{doc}", producer=ctx_prod, run_id="r", updated_at=utcnow()
            ),
            HeadRow(entity="asset", key=doc, producer=asset_row.producer, run_id="r", updated_at=utcnow()),
            *(
                HeadRow(
                    entity="synthesis",
                    key=f"{pair.recipe}:{pair.context_id}",
                    producer=pair.producer,
                    run_id="r",
                    updated_at=utcnow(),
                )
                for pair in pairs
            ),
        ]
    )
    return root, config


def test_export_result_populates_multimodal_fields_and_preserves_recipe_kinds(tmp_path: Path) -> None:
    root, raw_config = _seed_multimodal_export_workspace(tmp_path)
    result = Exporter(root, raw_config).export("research")
    assert result.trainer == "mlx-vlm"
    assert result.set_assets == 1
    assert result.verifiers == {"bbox_iou": 1, "numeric": 1}
    assert result.missing_images_pairs == 1
    assert result.visual_decontaminated == 0
    assert result.image_count == 0

    disclosed = json.loads((result.path / "disclosure.json").read_text(encoding="utf-8"))
    assert disclosed["synthetic_data"]["recipes"] == {
        "visual_ground": {"kind": "visual_ground", "rows": 1},
        "visual_solve": {"kind": "visual_solve", "rows": 1},
    }


def _seed_mixed_corpus_with_figures(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "ws"
    base_profile = ExportProfile(
        rights=WorkspaceConfig().exports["research"].rights,
        sensitivity=WorkspaceConfig().exports["research"].sensitivity,
        recipes=("qa", "bridge", "solve", "interleaved_qa"),
        sign=False,
        judge=False,
        abstain_share=1.0,
        sft_abstain=True,
        min_chars=10,
    )
    config = WorkspaceConfig(
        recipes={
            "qa": QaRecipe(),
            "bridge": BridgeRecipe(),
            "solve": SolveRecipe(),
            "interleaved_qa": InterleavedQaRecipe(),
        },
        exports={"research": base_profile},
    )
    doc_a = "The northern observatory recorded 36 solar flares in October alongside Figure 1."
    doc_b = "Harbor merchants unloaded 18 crates of cedar timber along the western pier."
    names = seed_workspace(
        root,
        {
            "paper.pdf": Seed(native(("title", "Solar Study"), doc_a), media_type="pdf"),
            "notes.md": Seed(native(("title", "Harbor Notes"), doc_b), media_type="markdown"),
        },
        config=config,
    )
    assert curate(root, config).exit_code == 0
    tables = TableStore(root)
    conn = connect(tables)
    png_bytes = _png_bytes((40, 120, 210))
    asset_sha = ObjectStore(root).put_bytes(png_bytes)
    policy = digest_of(base_profile.view)
    lineage = Lineage(sources=(), steps=(factories.step("contexts"),))

    contexts: dict[str, ContextRow] = {}
    ctx_heads: list[HeadRow] = []
    for key_name, text, asset_ids in (
        ("paper.pdf", doc_a, (asset_sha,)),
        ("notes.md", doc_b, ()),
    ):
        doc = names[key_name]
        heads = dict(conn.execute("select entity, producer from t_heads where key = ?", [doc]).fetchall())
        blocks = tables.rows("blocks", BlockRow, filter=f"doc_sha256 = '{doc}'")
        block_ids = tuple(b.id for b in blocks)
        ctx_prod = digest_of({"ctx": key_name, "doc": doc})
        contexts[key_name] = make_object(
            ContextRow,
            producer=ctx_prod,
            lineage=lineage,
            doc_sha256=doc,
            profile="research",
            policy=policy,
            composition=heads["composition"],
            annotations=Annotations(language=heads["language"], pii=heads["pii"], quality=heads["quality"]),
            context_no=0,
            text=text,
            text_sha256=digest_of({"text": text}),
            chars=len(text),
            language="en",
            block_ids=block_ids,
            block_starts=tuple(range(len(block_ids))),
            pages=(),
            redactions=0,
            asset_ids=asset_ids,
        )
        ctx_heads.append(
            HeadRow(
                entity="contexts", key=f"research:{doc}", producer=ctx_prod, run_id="r", updated_at=utcnow()
            )
        )

    asset_row = make_object(
        AssetRow,
        producer=digest_of({"asset": names["paper.pdf"]}),
        lineage=lineage,
        doc_sha256=names["paper.pdf"],
        parse_id=None,
        anchor="#/pictures/0",
        role=AssetRole.FIGURE,
        asset_sha256=asset_sha,
        parent_page_sha256=None,
        mime_type="image/png",
        width=16,
        height=16,
        byte_size=len(png_bytes),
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

    def _pair(  # noqa: PLR0913
        recipe: str,
        ctx_name: str,
        q: str,
        a: str,
        short: str,
        *,
        facets: tuple[Facet, ...] = (),
        partner_name: str | None = None,
    ) -> QaPairRow:
        ctx = contexts[ctx_name]
        partner = contexts[partner_name] if partner_name is not None else None
        return make_object(
            QaPairRow,
            producer=digest_of({"syn": recipe, "ctx": ctx.id}),
            lineage=lineage,
            recipe=recipe,
            context_id=ctx.id,
            doc_sha256=ctx.doc_sha256,
            sample=0,
            facets=facets,
            question=q,
            answer=a,
            short_answer=short,
            evidence=(),
            language="en",
            generator_model="stub/model",
            revision="unpinned",
            prompt_id="p" * 64,
            seed=1,
            generation_id=digest_of({"gen": recipe, "ctx": ctx.id}),
            finish_reason="stop",
            checks=(),
            accepted=True,
            partner_context_id=None if partner is None else partner.id,
            partner_doc_sha256=None if partner is None else partner.doc_sha256,
        )

    pairs = [
        _pair("qa", "paper.pdf", "How many solar flares were recorded?", "36 solar flares.", "36"),
        _pair("qa", "notes.md", "How many crates of cedar timber were unloaded?", "18 crates.", "18"),
        _pair(
            "bridge",
            "notes.md",
            "How many total events happened across observatory and harbor?",
            "54 total events.",
            "54",
            partner_name="paper.pdf",
        ),
        _pair("solve", "paper.pdf", "Double the 36 solar flares.", "The answer is 72.", "72"),
        _pair(
            "interleaved_qa",
            "paper.pdf",
            "What peak does Figure 1 display for October?",
            "Figure 1 shows a peak of 36 flares.",
            "36",
            facets=(Facet(name="multimodal", value="interleaved_qa"),),
        ),
    ]
    tables.insert_if_absent("contexts", list(contexts.values()))
    tables.insert_if_absent("assets", [asset_row])
    tables.insert_if_absent("qa_pairs", pairs)
    tables.upsert_heads(
        [
            *ctx_heads,
            HeadRow(
                entity="asset",
                key=names["paper.pdf"],
                producer=asset_row.producer,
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
                for pair in pairs
            ),
        ]
    )
    return root, asset_sha


@pytest.mark.parametrize("trainer", ["trl", "verl", "mlx", "mlx-vlm", "openai"])
def test_all_five_trainers_export_arrow_safe_jsonl_and_gate_text_only_assets(
    tmp_path: Path, trainer: str
) -> None:
    root, asset_sha = _seed_mixed_corpus_with_figures(tmp_path)
    rights = WorkspaceConfig().exports["research"].rights
    sensitivity = WorkspaceConfig().exports["research"].sensitivity
    recipes_cfg: dict[str, Recipe] = {
        "qa": QaRecipe(),
        "bridge": BridgeRecipe(),
        "solve": SolveRecipe(),
        "interleaved_qa": InterleavedQaRecipe(),
    }

    # 1. Pure text-only export (zero vision recipes) on a corpus containing embedded PDF figures
    text_profile = ExportProfile(
        rights=rights,
        sensitivity=sensitivity,
        recipes=("qa", "bridge", "solve"),
        trainer=trainer,  # type: ignore[arg-type]
        sign=False,
        judge=False,
        abstain_share=1.0,
        sft_abstain=True,
        min_chars=10,
    )
    text_res = Exporter(
        root, WorkspaceConfig(recipes=recipes_cfg, exports={"research": text_profile})
    ).export("research")
    assert text_res.set_assets == 0
    assert not (text_res.path / "assets").exists()
    text_jsonls = sorted(text_res.path.glob("*/*.jsonl"))
    assert text_jsonls
    for jsonl in text_jsonls:
        table = paj.read_json(jsonl)
        assert table.num_rows > 0
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            assert "images" not in row
            assert MULTIMODAL_SYSTEM not in line

    # 2. Mixed text + multimodal export (interleaved_qa enabled) across all 5 trainers
    mixed_profile = ExportProfile(
        rights=rights,
        sensitivity=sensitivity,
        recipes=("qa", "bridge", "solve", "interleaved_qa"),
        trainer=trainer,  # type: ignore[arg-type]
        sign=False,
        judge=False,
        abstain_share=1.0,
        sft_abstain=True,
        min_chars=10,
    )
    mixed_res = Exporter(
        root, WorkspaceConfig(recipes=recipes_cfg, exports={"research": text_profile, "mixed": mixed_profile})
    ).export("mixed")
    assert mixed_res.set_assets == 1
    assert (mixed_res.path / "assets" / f"{asset_sha}.png").is_file()
    mixed_jsonls = sorted(mixed_res.path.glob("*/*.jsonl"))
    assert {p.parent.name for p in mixed_jsonls} >= {"sft", "preference", "rl", "variants"}
    for jsonl in mixed_jsonls:
        table = paj.read_json(jsonl)
        assert table.num_rows > 0
