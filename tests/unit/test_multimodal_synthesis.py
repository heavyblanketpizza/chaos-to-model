# pyright: reportPrivateUsage=false

import base64
import hashlib
import io
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from chaos_to_model.adapters import chat_http
from chaos_to_model.adapters.figure_images import fit_image_bytes
from chaos_to_model.adapters.generator import ChatRequest, Generator, ImageAttachment
from chaos_to_model.config import (
    BridgeRecipe,
    ContrastiveAbstainRecipe,
    CrossModalBridgeRecipe,
    ExportProfile,
    FigureToCodeRecipe,
    GeneratorConfig,
    InterleavedQaRecipe,
    JudgeConfig,
    LanguageConfig,
    PiiConfig,
    QaRecipe,
    SolveRecipe,
    VetConfig,
    VisualGroundRecipe,
    VisualSolveRecipe,
    WorkspaceConfig,
)
from chaos_to_model.core.curation import SectionKind
from chaos_to_model.core.digest import digest_of
from chaos_to_model.core.lineage import Lineage
from chaos_to_model.core.multimodal import AssetRole, asset_segment, text_segment
from chaos_to_model.core.synthesis import RecipeKind, refuses
from chaos_to_model.export.records import KeptBlock, SectionInfo
from chaos_to_model.pipeline.stage import StageContext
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
from chaos_to_model.store.views import connect
from chaos_to_model.synthesis import checks
from chaos_to_model.synthesis.checks import Verifier
from chaos_to_model.synthesis.contexts import windows
from chaos_to_model.synthesis.judge import (
    MULTIMODAL_SCHEMA,
    JudgePlan,
    JudgeStage,
    _pair_images,
    multimodal_judge_request,
    multimodal_judge_requests,
    multimodal_verdict,
)
from chaos_to_model.synthesis.memo import generation_key
from chaos_to_model.synthesis.prompts import (
    figure_to_code_task,
    interleaved_qa_task,
    visual_ground_task,
)
from chaos_to_model.synthesis.questions import QuestionsStage, Writer
from chaos_to_model.synthesis.recipes import QaCandidate, TextCandidate, produce
from chaos_to_model.synthesis.report import synthesis_report
from chaos_to_model.synthesis.synthesize import SynthesizeStage
from chaos_to_model.synthesis.vet import (
    VetStage,
    difficulty_band_check,
    prose_necessary_request,
    visual_necessary_request,
)
from tests import factories
from tests.curation import Seed, curate, native, seed_workspace
from tests.stub_chat import stub_chat
from tests.unit.test_recipes import ENGLISH, Scripted, passage, replying

pytestmark = pytest.mark.darwin

VERIFIER = Verifier(language=LanguageConfig(), regions=("US", "KR"))


def _attachment(color: tuple[int, int, int] = (40, 120, 200)) -> ImageAttachment:
    buf = io.BytesIO()
    Image.new("RGB", (24, 24), color).save(buf, format="PNG")
    raw = buf.getvalue()
    return ImageAttachment(sha256=hashlib.sha256(raw).hexdigest(), data=raw, mime_type="image/png")


def test_generator_body_and_memo_key_handle_multimodal_images() -> None:
    cfg = GeneratorConfig(model="Qwen/Qwen4-35B-A3B", base_url="http://127.0.0.1:8000/v1")
    gen = Generator(cfg)
    try:
        plain = ChatRequest(
            messages=(("system", "sys"), ("user", "hello")),
            schema=None,
            temperature=0.0,
            max_tokens=64,
            seed=0,
        )
        img_a = _attachment((10, 20, 30))
        img_b = _attachment((200, 100, 50))
        mm_a = replace(plain, images=(img_a,))
        mm_b = replace(plain, images=(img_b,))

        plain_body = gen._body(plain)
        assert plain_body["messages"][1]["content"] == "hello"

        mm_body = gen._body(mm_a)
        user_content = mm_body["messages"][1]["content"]
        assert isinstance(user_content, list)
        assert user_content[0]["type"] == "image_url"
        expected_b64 = base64.b64encode(img_a.data).decode("ascii")
        assert user_content[0]["image_url"]["url"] == f"data:image/png;base64,{expected_b64}"
        assert user_content[1] == {"type": "text", "text": "hello"}

        k_plain = generation_key(cfg.identity, plain)
        k_a = generation_key(cfg.identity, mm_a)
        k_b = generation_key(cfg.identity, mm_b)
        assert len({k_plain, k_a, k_b}) == 3
    finally:
        gen.close()


def test_windows_preserves_image_bearing_blocks_below_min_chars() -> None:
    sha = "a" * 64
    img_block = replace(
        factories.kept_block("Fig. 1", 0),
        segments=(text_segment("Fig. 1"), asset_segment(sha, AssetRole.FIGURE)),
        asset_ids=(sha,),
    )
    short_text = factories.kept_block("Too short", 1)
    packed = windows([img_block, short_text], max_chars=500, min_chars=100)
    assert len(packed) == 1
    assert packed[0][0].asset_ids == (sha,)


def test_multimodal_checks_validate_visual_evidence_bbox_and_code() -> None:
    sha = "a" * 64
    ok, items = checks.visual_evidence([(sha, [0.1, 0.2, 0.8, 0.9], "peak")], {sha})
    assert ok.passed
    assert len(items) == 1
    assert items[0].bbox is not None

    assert not checks.visual_evidence([], {sha})[0].passed
    assert not checks.visual_evidence([("b" * 64, None, None)], {sha})[0].passed
    assert not checks.visual_evidence([(sha, [0.5, 0.5, 0.5, 0.8], None)], {sha})[0].passed
    assert not checks.visual_evidence([(sha, [0.1, 0.2, 1.5, 0.9], None)], {sha})[0].passed
    assert not checks.visual_bbox([0.1, 0.2, 0.3])[0].passed

    assert checks.code_syntax("import matplotlib.pyplot as plt\nplt.plot([1, 2])", "matplotlib").passed
    assert not checks.code_syntax("def broken(:", "matplotlib").passed
    assert not checks.code_syntax("", "svg").passed
    assert checks.code_syntax("<svg><rect/></svg>", "svg").passed
    assert not checks.code_syntax("plain text", "svg").passed


def test_interleaved_qa_and_cross_modal_bridge_recipes() -> None:
    img = _attachment()
    ctx = passage().model_copy(update={"asset_ids": (img.sha256,)})

    # Empty images yields no candidates
    assert produce("iq", InterleavedQaRecipe(samples=1), ctx, replying("{}"), VERIFIER, images=()) == []

    # Numbers read from chart (e.g. 94.2%) are allowed even when absent from prose
    qa_json = json.dumps(
        {
            "question": "What accuracy does Figure 1 report for the proposed model?",
            "answer": "Figure 1 reports an accuracy of 94.2% for the proposed model.",
            "short_answer": "94.2%",
            "evidence": [],
            "visual_evidence": [{"image_index": 1, "bbox": [0.1, 0.1, 0.5, 0.5], "label": "bar"}],
        }
    )
    gen = replying(qa_json)
    made = produce("iq", InterleavedQaRecipe(samples=1), ctx, gen, VERIFIER, images=(img,))
    assert len(made) == 1
    assert isinstance(made[0], QaCandidate)
    assert made[0].accepted, made[0].checks
    assert gen.asks[0].request.images == (img,)
    schema = gen.asks[0].request.schema
    assert schema is not None
    vis_props = schema["properties"]["visual_evidence"]["items"]["properties"]
    assert vis_props["image_index"] == {"type": "integer"}

    bad_index = json.dumps(
        {
            "question": "What accuracy does Figure 1 report for the proposed model?",
            "answer": "Figure 1 reports an accuracy of 94.2% for the proposed model.",
            "short_answer": "94.2%",
            "evidence": [],
            "visual_evidence": [{"image_index": 2, "bbox": [0.1, 0.1, 0.5, 0.5], "label": "bar"}],
        }
    )
    assert not produce(
        "iq", InterleavedQaRecipe(samples=1), ctx, replying(bad_index), VERIFIER, images=(img,)
    )[0].accepted

    # Cross-modal bridge requires BOTH prose evidence AND visual evidence
    bridge_missing_prose = produce(
        "cmb", CrossModalBridgeRecipe(samples=1), ctx, replying(qa_json), VERIFIER, images=(img,)
    )
    assert not bridge_missing_prose[0].accepted

    bridge_json = json.dumps(
        {
            "question": "How does the 1876 treaty relate to the 94.2% port share shown in Figure 1?",
            "answer": "After the 1876 Treaty of Ganghwa opened Busan, Figure 1 shows a 94.2% trade share.",
            "short_answer": "94.2%",
            "evidence": ["The Treaty of Ganghwa was signed in 1876 between Japan and Joseon."],
            "visual_evidence": [{"image_index": 1, "bbox": [0.1, 0.2, 0.7, 0.8], "label": "chart"}],
        }
    )
    bridge_ok = produce(
        "cmb", CrossModalBridgeRecipe(samples=1), ctx, replying(bridge_json), VERIFIER, images=(img,)
    )
    assert bridge_ok[0].accepted, bridge_ok[0].checks


def test_visual_solve_figure_to_code_visual_ground_and_contrastive_abstain() -> None:
    img = _attachment()
    ctx = passage().model_copy(update={"asset_ids": (img.sha256,)})

    solve_json = json.dumps(
        {
            "problem": "Compute the gain from 40% to 55% shown in Figure 1.",
            "solution": "Subtract baseline 40% from final 55%.\nFinal answer: 15%",
            "final_answer": "15%",
            "visual_evidence": [{"image_index": 1, "bbox": [0.2, 0.2, 0.8, 0.8], "label": "axis"}],
        }
    )
    solved = produce("vs", VisualSolveRecipe(samples=1), ctx, replying(solve_json), VERIFIER, images=(img,))
    assert isinstance(solved[0], QaCandidate)
    assert solved[0].accepted, solved[0].checks
    assert solved[0].short_answer == "15%"

    code_json = json.dumps(
        {
            "format": "matplotlib",
            "code": "import matplotlib.pyplot as plt\nplt.bar(['A', 'B'], [40, 55])",
            "summary": "Bar chart comparing A (40) and B (55).",
        }
    )
    coded = produce("ftc", FigureToCodeRecipe(samples=1), ctx, replying(code_json), VERIFIER, images=(img,))
    assert isinstance(coded[0], TextCandidate)
    assert coded[0].kind is RecipeKind.FIGURE_TO_CODE
    assert coded[0].accepted, coded[0].checks

    ground_json = json.dumps(
        {
            "question": "Locate the legend box in Figure 1.",
            "answer": "The legend box sits in the upper right quadrant.",
            "image_index": 1,
            "bbox": [0.6, 0.05, 0.95, 0.3],
            "label": "legend",
        }
    )
    grounded = produce(
        "vg", VisualGroundRecipe(samples=1), ctx, replying(ground_json), VERIFIER, images=(img,)
    )
    assert isinstance(grounded[0], QaCandidate)
    assert grounded[0].accepted, grounded[0].checks
    assert grounded[0].short_answer == "[0.6000, 0.0500, 0.9500, 0.3000]"

    single_task = visual_ground_task(("a" * 64,))
    assert "bounding-box localization question" in single_task
    assert "do not ask 'what' or 'which'" in single_task
    multi_task = visual_ground_task(("a" * 64, "b" * 64), language="ko")
    assert "naming that image number in the question" in multi_task
    assert "strictly in Korean (ko), NOT English" in multi_task
    assert "strictly in French (fr), NOT English" in interleaved_qa_task(("a" * 64,), language="fr")

    contrast_json = json.dumps(
        {
            "question": "What value is plotted for Busan in Figure 1?",
            "answer": "Figure 1 plots 55 for Busan.",
            "short_answer": "55",
            "unanswerable_question": "What revenue did Jeju report in 2025 according to Figure 1?",
            "abstention_reply": (
                "The chart only displays the number of apples sold per month and does not provide any "
                "information about pricing or total revenue."
            ),
            "visual_evidence": [{"image_index": 1, "bbox": None, "label": "chart"}],
        }
    )
    assert refuses(
        "The chart only displays the number of apples sold per month and does not provide any information."
    )
    contrasted = produce(
        "ca", ContrastiveAbstainRecipe(samples=1), ctx, replying(contrast_json), VERIFIER, images=(img,)
    )
    assert len(contrasted) == 2
    assert all(isinstance(c, QaCandidate) and c.accepted for c in contrasted)

    # Bad JSON paths return rejected candidates cleanly
    bad = Scripted(lambda _: ("not json", "stop"))
    for recipe in (
        InterleavedQaRecipe(samples=1),
        VisualSolveRecipe(samples=1),
        FigureToCodeRecipe(samples=1),
        VisualGroundRecipe(samples=1),
        ContrastiveAbstainRecipe(samples=1),
    ):
        res = produce("bad", recipe, ctx, bad, VERIFIER, images=(img,))
        assert len(res) == 1
        assert not res[0].accepted


def test_dual_blind_vetting_and_difficulty_band() -> None:
    pair = factories.qa_pair_row()
    img = _attachment()

    blind_req = visual_necessary_request(pair, ENGLISH, max_tokens=64)
    assert len(blind_req.images) == 1
    assert blind_req.images[0].mime_type == "image/png"

    prose_req = prose_necessary_request(pair, (img,), max_tokens=64)
    assert prose_req is not None
    assert prose_req.images == (img,)
    assert "(figure only)" in prose_req.messages[1][1]
    assert prose_necessary_request(pair, (), max_tokens=64) is None

    assert difficulty_band_check(["36 pamphlets", "12", "14", "15"], "36 pamphlets").passed
    assert not difficulty_band_check(["36 pamphlets", "36 pamphlets"], "36 pamphlets").passed
    assert not difficulty_band_check(["wrong", "wrong"], "36 pamphlets").passed
    assert not difficulty_band_check([], "36 pamphlets").passed


def test_multimodal_decompose_and_verify_judge() -> None:
    pair = factories.qa_pair_row()
    img = _attachment()
    req = multimodal_judge_request(pair, (img,), max_tokens=512)
    assert req.images == (img,)
    assert req.schema == MULTIMODAL_SCHEMA
    assert len(multimodal_judge_requests(pair, (img,), max_tokens=512)) == 3

    supported_json = json.dumps(
        {
            "atomic_claims": [
                {"claim": "Treaty signed in 1876.", "modality": "text", "supported": True},
                {"claim": "Bar height is 55.", "modality": "visual", "supported": True},
            ],
            "reason": "Both text and visual claims match.",
            "correct": True,
            "supported": True,
        }
    )
    sup, cor = multimodal_verdict(supported_json, "stop")
    assert sup.passed
    assert cor.passed

    # Even if model sets supported=True, an unsupported atomic claim forces supported=False
    hallucinated_json = json.dumps(
        {
            "atomic_claims": [
                {"claim": "Treaty signed in 1876.", "modality": "text", "supported": True},
                {"claim": "Bar height is 99.", "modality": "visual", "supported": False},
            ],
            "reason": "Visual bar height is 55, not 99.",
            "correct": False,
            "supported": True,
        }
    )
    sup_bad, cor_bad = multimodal_verdict(hallucinated_json, "stop")
    assert not sup_bad.passed
    assert not cor_bad.passed

    # Truncated or malformed reply fails
    sup_trunc, _ = multimodal_verdict("{}", "length")
    assert not sup_trunc.passed
    sup_bad_json, _ = multimodal_verdict("not json", "stop")
    assert not sup_bad_json.passed


def test_generator_caps_image_count_and_downscales_oversized_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (2000, 1000), (10, 80, 160)).save(buf, format="PNG")
    big_png = buf.getvalue()
    fitted, mime = fit_image_bytes(big_png, max_pixels=500_000, mime_type="image/png")
    assert mime == "image/png"
    with Image.open(io.BytesIO(fitted)) as out:
        assert out.width * out.height <= 500_000
        assert abs((out.width / out.height) - 2.0) < 0.05

    # Small and non-image payloads pass through unchanged
    small = _attachment()
    assert fit_image_bytes(small.data, max_pixels=500_000) == (small.data, "image/png")
    assert fit_image_bytes(b"not-an-image", max_pixels=500_000) == (b"not-an-image", "image/png")

    captured: list[dict[str, Any]] = []

    def _fake_post(_client: object, body: dict[str, Any], *, model: str) -> chat_http.Completion:
        del model
        captured.append(body)
        return chat_http.Completion(
            choices=[chat_http.Choice(message=chat_http.ReplyMessage(content="ok"), finish_reason="stop")]
        )

    monkeypatch.setattr(chat_http, "post_completion", _fake_post)
    cfg = GeneratorConfig(max_images=3, max_image_pixels=500_000)
    with Generator(cfg) as gen:
        big_att = ImageAttachment(sha256="b" * 64, data=big_png, mime_type="image/png")
        req = ChatRequest(
            messages=(("user", "Inspect these images."),),
            schema=None,
            temperature=0.0,
            max_tokens=64,
            seed=0,
            images=(big_att, small, small, small, small),
        )
        assert gen.complete(req).content == "ok"
    assert len(captured) == 1
    user_parts: list[dict[str, Any]] = captured[0]["messages"][0]["content"]
    image_parts = [p for p in user_parts if p["type"] == "image_url"]
    assert len(image_parts) == 3
    first_url = str(image_parts[0]["image_url"]["url"])
    first_b64 = first_url.split(",", 1)[1]
    with Image.open(io.BytesIO(base64.b64decode(first_b64))) as sent_img:
        assert sent_img.width * sent_img.height <= 500_000

    # windows() splits dense photo galleries when max_images is exceeded
    sec = SectionInfo(number=1, title="Gallery", level=1, kind=SectionKind.BODY, ancestors=())
    blocks = [
        KeptBlock(
            text=f"Figure {i} caption.",
            section=sec,
            language="en",
            language_score=0.99,
            script="Latn",
            quality=None,
            redactions=0,
            page_starts=((0, 1),),
            lineage=Lineage(sources=(), steps=()),
            block_id=f"b{i}",
            asset_ids=(f"{i:064x}",),
        )
        for i in range(10)
    ]
    packed = windows(blocks, max_chars=3000, min_chars=10, max_images=4)
    assert [len(w) for w in packed] == [4, 4, 2]


def test_synthesize_stage_used_includes_bulk_for_bridge_and_solve() -> None:
    default_gen = GeneratorConfig(model="stub/default", base_url="http://127.0.0.1:8080/v1")
    bulk = GeneratorConfig(model="stub/bulk", base_url="http://127.0.0.1:8081/v1")
    deep = GeneratorConfig(model="stub/deep", base_url="http://127.0.0.1:8082/v1")
    sources = {"research": ExportProfile()}

    for name, recipe in (("bridge", BridgeRecipe()), ("solve", SolveRecipe())):
        stage = SynthesizeStage(
            default_gen,
            {name: recipe},
            sources,
            language=LanguageConfig(),
            pii=PiiConfig(),
            roles={"bulk": bulk, "deep": deep},
        )
        assert stage.used() == {"generators.bulk": bulk, "generators.deep": deep}
        stage.close()

        fallback = SynthesizeStage(
            default_gen,
            {name: recipe},
            sources,
            language=LanguageConfig(),
            pii=PiiConfig(),
            roles={"deep": deep},
        )
        assert fallback.used() == {"generator": default_gen, "generators.deep": deep}
        fallback.close()


def _seed_mixed_contexts_workspace(tmp_path: Path) -> tuple[Path, str, dict[str, str]]:
    root = tmp_path / "ws"
    body = "A long enough paragraph about optics and lenses so curation accepts it cleanly. " * 4
    names = seed_workspace(
        root, {"doc.html": Seed(native(("title", "Test Book"), body))}, config=WorkspaceConfig()
    )
    assert curate(root, WorkspaceConfig()).exit_code == 0
    doc = names["doc.html"]
    tables = TableStore(root)
    heads = dict(
        connect(tables).execute("select entity, producer from t_heads where key = ?", [doc]).fetchall()
    )
    profile = WorkspaceConfig().exports["research"]
    policy = digest_of(profile.view)
    img = _attachment((120, 80, 40))
    ObjectStore(root).put_bytes(img.data)

    ann = Annotations(language=heads["language"], pii=heads["pii"], quality=heads["quality"])
    comp = heads["composition"]
    lineage = Lineage(sources=(), steps=(factories.step("contexts"),))
    producer = digest_of({"ctx": doc})
    ctx_text_only = make_object(
        ContextRow,
        producer=producer,
        lineage=lineage,
        doc_sha256=doc,
        profile="research",
        policy=policy,
        composition=comp,
        annotations=ann,
        context_no=0,
        text="Pure prose passage with no extracted figures.",
        text_sha256=digest_of("text-only"),
        chars=45,
        language="en",
        block_ids=("b0",),
        block_starts=(0,),
        pages=(),
        redactions=0,
        asset_ids=None,
    )
    ctx_image_only = ctx_text_only.model_copy(
        update={
            "id": digest_of("ctx-image-only"),
            "context_no": 1,
            "text": "",
            "text_sha256": digest_of("image-only"),
            "chars": 0,
            "block_ids": ("b1",),
            "asset_ids": (img.sha256,),
        }
    )
    ctx_both = ctx_text_only.model_copy(
        update={
            "id": digest_of("ctx-both"),
            "context_no": 2,
            "text": "Figure 1 caption and prose discussion.",
            "text_sha256": digest_of("both"),
            "chars": 38,
            "block_ids": ("b2",),
            "asset_ids": (img.sha256,),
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
        asset_sha256=img.sha256,
        parent_page_sha256=None,
        mime_type="image/png",
        width=24,
        height=24,
        byte_size=len(img.data),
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
        phash64="0000000000000000",
        entropy=4.0,
        blur_variance=100.0,
        aspect_ratio=1.0,
        c2pa_mining_policy="unspecified",
        effective_rights="allowed",
    )
    tables.insert_if_absent("contexts", [ctx_text_only, ctx_image_only, ctx_both])
    tables.insert_if_absent("assets", [asset_row])
    tables.upsert_heads(
        [
            HeadRow(
                entity="contexts", key=f"research:{doc}", producer=producer, run_id="r", updated_at=utcnow()
            ),
            HeadRow(entity="asset", key=doc, producer=asset_row.producer, run_id="r", updated_at=utcnow()),
        ]
    )
    return root, doc, {"text": ctx_text_only.id, "image": ctx_image_only.id, "both": ctx_both.id}


def test_pending_filters_image_free_and_text_free_contexts(tmp_path: Path) -> None:
    root, _, ids = _seed_mixed_contexts_workspace(tmp_path)
    profile = WorkspaceConfig().exports["research"]
    ctx = StageContext(root, "run-1", {})
    gen_cfg = GeneratorConfig(model="stub/gen", base_url="http://127.0.0.1:9/v1")
    recipes = {
        "qa": QaRecipe(),
        "interleaved_qa": InterleavedQaRecipe(),
        "cross_modal_bridge": CrossModalBridgeRecipe(),
        "visual_solve": VisualSolveRecipe(),
        "figure_to_code": FigureToCodeRecipe(),
        "visual_ground": VisualGroundRecipe(),
        "contrastive_abstain": ContrastiveAbstainRecipe(),
    }
    stage = SynthesizeStage(
        gen_cfg, recipes, {"research": profile}, language=LanguageConfig(), pii=PiiConfig()
    )
    by_recipe: dict[str, set[str]] = {}
    for unit in stage.pending(ctx):
        by_recipe.setdefault(str(unit.inputs["recipe"]), set()).add(str(unit.inputs["context_id"]))

    assert by_recipe["qa"] == {ids["text"], ids["both"]}
    assert by_recipe["cross_modal_bridge"] == {ids["both"]}
    for mm_name in (
        "interleaved_qa",
        "visual_solve",
        "figure_to_code",
        "visual_ground",
        "contrastive_abstain",
    ):
        assert by_recipe[mm_name] == {ids["image"], ids["both"]}, mm_name

    report = synthesis_report(ctx, stage)
    selected_by_name = {r.recipe: r.selected for r in report.recipes}
    assert selected_by_name["qa"] == 2
    assert selected_by_name["cross_modal_bridge"] == 1
    assert selected_by_name["interleaved_qa"] == 2
    stage.close()

    q_stage = QuestionsStage(
        [Writer(profile="research", recipe=QaRecipe(), model=gen_cfg, splits=frozenset({"train"}))],
        {"research": profile},
        language=LanguageConfig(),
        pii=PiiConfig(),
    )
    q_contexts = {str(unit.inputs["context_id"]) for unit in q_stage.pending(ctx)}
    assert q_contexts == {ids["text"], ids["both"]}
    q_stage.close()


def test_judge_pair_images_handles_missing_context_and_vet_routes_vision_checks_to_deep(
    tmp_path: Path,
) -> None:
    root, doc, ids = _seed_mixed_contexts_workspace(tmp_path)
    ctx = StageContext(root, "run-1", {})

    orphan = factories.qa_pair_row().model_copy(update={"doc_sha256": doc, "context_id": "missing-ctx"})
    assert _pair_images(ctx, orphan) == ()

    j1 = JudgeStage(JudgeConfig())
    altered = JudgePlan(
        judge=j1.config.judge,
        max_tokens=j1.config.max_tokens,
        prompt_id=j1.config.prompt_id,
        multimodal_prompt_id="other-mm-prompt",
    )
    assert digest_of({"version": j1.version, "plan": altered}) != j1.judge_id
    j1.close()

    mm_pair = make_object(
        QaPairRow,
        producer=digest_of({"syn": doc}),
        lineage=Lineage(sources=(), steps=(factories.step("contexts"),)),
        recipe="interleaved_qa",
        context_id=ids["both"],
        doc_sha256=doc,
        sample=0,
        facets=(Facet(name="multimodal", value="interleaved_qa"),),
        question="What bar height does Figure 1 show?",
        answer="Figure 1 shows 55.",
        short_answer="55",
        evidence=(),
        language="en",
        generator_model="stub/deep",
        revision="unpinned",
        prompt_id="p" * 64,
        seed=1,
        generation_id="g" * 64,
        finish_reason="stop",
        checks=(),
        accepted=True,
    )
    bridge_pair = mm_pair.model_copy(
        update={
            "id": digest_of({"bridge_pair": doc}),
            "recipe": "cross_modal_bridge",
            "facets": (Facet(name="multimodal", value="cross_modal_bridge"),),
            "question": "How does Figure 1 relate to the prose trend?",
        }
    )
    tables = TableStore(root)
    tables.insert_if_absent("qa_pairs", [mm_pair, bridge_pair])
    tables.upsert_heads(
        [
            HeadRow(
                entity="synthesis",
                key=f"interleaved_qa:{ids['both']}",
                producer=mm_pair.producer,
                run_id="r",
                updated_at=utcnow(),
            ),
            HeadRow(
                entity="synthesis",
                key=f"cross_modal_bridge:{ids['both']}",
                producer=bridge_pair.producer,
                run_id="r",
                updated_at=utcnow(),
            ),
        ]
    )

    with stub_chat(lambda _: {"content": "unknown"}, models=["stub/bulk", "stub/deep"]) as stub:
        bulk_cfg = GeneratorConfig(model="stub/bulk", base_url=stub.base_url)
        deep_cfg = GeneratorConfig(model="stub/deep", base_url=stub.base_url)
        vet = VetStage(
            bulk_cfg,
            VetConfig(checks=("answerable_without", "necessary", "visual_necessary", "prose_necessary")),
            roles={"bulk": bulk_cfg, "deep": deep_cfg},
        )
        units = list(vet.pending(ctx))
        by_pair: dict[str, set[str]] = {}
        for unit in units:
            by_pair.setdefault(str(unit.inputs["pair_id"]), set()).add(str(unit.inputs["check"]))
        assert by_pair[mm_pair.id] == {"answerable_without", "visual_necessary"}
        assert by_pair[bridge_pair.id] == {"answerable_without", "visual_necessary", "prose_necessary"}
        for unit in units:
            out = vet.run(unit, digest_of(unit.inputs), ctx)
            row = out.rows["vettings"][0]
            expected = (
                deep_cfg.label
                if unit.inputs["check"] in {"visual_necessary", "prose_necessary"}
                else bulk_cfg.label
            )
            assert getattr(row, "model", None) == expected
        vet.close()
        assert stub.calls["stub/bulk"] == 2
        assert stub.calls["stub/deep"] == 3


def test_visual_bbox_normalizes_permille_boxes_and_rejects_invalid_edges() -> None:
    ok, box = checks.visual_bbox([532, 126, 831, 545])
    assert ok.passed
    assert box is not None
    assert (box.l, box.t, box.r, box.b) == (0.532, 0.126, 0.831, 0.545)

    full_ok, full_box = checks.visual_bbox([0, 0, 1000, 1000])
    assert full_ok.passed
    assert full_box is not None
    assert (full_box.l, full_box.t, full_box.r, full_box.b) == (0.0, 0.0, 1.0, 1.0)

    float_ok, float_box = checks.visual_bbox([120.5, 240.5, 810.5, 920.5])
    assert float_ok.passed
    assert float_box is not None
    assert (float_box.l, float_box.t, float_box.r, float_box.b) == (0.1205, 0.2405, 0.8105, 0.9205)

    edge_ok, edge_box = checks.visual_bbox([0.5, 100.0, 500.0, 800.0])
    assert edge_ok.passed
    assert edge_box is not None
    assert (edge_box.l, edge_box.t, edge_box.r, edge_box.b) == (0.0005, 0.1, 0.5, 0.8)

    for bad in (
        [0, 0, 2, 2],
        [0.0, 0.0, 2.0, 2.0],
        [1.0, 1.0, 2.0, 2.0],
        [0.5, 0.5, 5.0, 5.0],
        [0.1, 0.2, 1.5, 0.9],
        [0.0, 0.0, 1.5, 1.0],
        [-10, 20, 500, 600],
        [10, 20, 1001, 600],
        [600, 100, 200, 500],
        [100, 100, 100, 500],
    ):
        assert not checks.visual_bbox(bad)[0].passed, bad

    img = _attachment()
    ctx = passage().model_copy(update={"asset_ids": (img.sha256,)})
    ground_permille = json.dumps(
        {
            "question": "Locate the specimen outline in Figure 1.",
            "answer": "The specimen outline fills the center-right region.",
            "image_index": 1,
            "bbox": [532, 126, 831, 545],
            "label": "specimen",
        }
    )
    grounded = produce(
        "vg", VisualGroundRecipe(samples=1), ctx, replying(ground_permille), VERIFIER, images=(img,)
    )
    assert isinstance(grounded[0], QaCandidate)
    assert grounded[0].accepted, grounded[0].checks
    assert grounded[0].short_answer == "[0.5320, 0.1260, 0.8310, 0.5450]"


def test_french_refusals_and_figure_to_code_language_check() -> None:
    for refusal_text in (
        (
            "L'illustration et le texte fourni ne contiennent aucune information "
            "concernant la date de publication."
        ),
        "Le nom du personnage n'est pas mentionné dans le texte fourni ; il est seulement appelé « je ».",
        "Il est impossible de déterminer l'année à partir du graphique.",
        "Le graphique n'indique pas la date de publication.",
        "La figure n\u2019indique aucune valeur pour 2025.",
        "Les figures ne contiennent pas cette information.",
        "Les tableaux ne fournissent aucune donnée pour 2024.",
        "Cette information n'est pas mentionnée dans les figures.",
        "Cette valeur n'est pas indiquée sur ce graphique.",
        "Le passage que vous citez ne contient pas la réponse.",
        "L'image qu'on voit ne montre pas cette valeur.",
        "Le passage n'indique pas cette date.",
        "Ces tableaux ne fournissent pas les chiffres.",
    ):
        assert refuses(refusal_text), refusal_text

    for non_refusal in (
        "Le texte indique que le corbeau se perche sur le buste de Pallas.",
        "Le tableau montre que l'échantillon A ne contient pas de plomb.",
        "Le graphique montre qu'il n'indique pas de tendance linéaire.",
        "Le passage décrit une entreprise qui ne fournit pas d'assurance.",
        "L'image représente un animal qui ne montre pas de rayures.",
        "Le tableau compare les produits qui ne contiennent pas de sucre.",
        "Le document évoque un pays où l'État ne donne pas de subventions.",
        "Le passage mentionne que l'auteur ne donne pas de date.",
    ):
        assert not refuses(non_refusal), non_refusal
    assert not checks.refusal("Le texte ne le dit pas.").passed

    assert "strictly in Korean (ko), NOT English" in figure_to_code_task(("a" * 64,), language="ko")
    assert "in English" in figure_to_code_task(("a" * 64,), language="en")
    assert "exact language of the passage" in figure_to_code_task(("a" * 64,), language="und")

    img = _attachment()
    ko_ctx = passage().model_copy(
        update={
            "language": "ko",
            "text": "그림 1은 자낭균류와 담자균류의 생식 구조를 비교한 도표이다.",
            "asset_ids": (img.sha256,),
        }
    )
    svg = "<svg viewBox='0 0 100 100'><rect width='50' height='50'/></svg>"
    english_summary = json.dumps(
        {
            "format": "svg",
            "code": svg,
            "summary": (
                "This diagram illustrates the reproductive structures of Ascomycota and Basidiomycota."
            ),
        }
    )
    rejected = produce(
        "ftc", FigureToCodeRecipe(samples=1), ko_ctx, replying(english_summary), VERIFIER, images=(img,)
    )
    assert isinstance(rejected[0], TextCandidate)
    assert not rejected[0].accepted
    assert any(c.name == "language" and not c.passed for c in rejected[0].checks)

    short_english = json.dumps({"format": "svg", "code": svg, "summary": "Bar chart of A and B."})
    for lang in ("ko", "ja", "zh-Hans", "zh", "ru"):
        lang_ctx = ko_ctx.model_copy(update={"language": lang})
        for english_text in (
            short_english,
            json.dumps({"format": "svg", "code": svg, "summary": "A bar chart"}),
        ):
            short_rej = produce(
                "ftc",
                FigureToCodeRecipe(samples=1),
                lang_ctx,
                replying(english_text),
                VERIFIER,
                images=(img,),
            )
            assert isinstance(short_rej[0], TextCandidate)
            assert not short_rej[0].accepted, (lang, english_text)
            assert any(c.name == "language" and not c.passed for c in short_rej[0].checks)

    for lang, mixed_summary in (
        ("ko", "EBITDA / ROI / CAGR 비교 그래프"),
        ("ko", "API v2 HTTP/2 구조도"),
        ("ja", "HTML/CSS/SVG の構成図"),
        ("zh", "GDP 增长图"),
        ("ru", "График CPU/GPU/RAM"),
    ):
        lang_ctx = ko_ctx.model_copy(update={"language": lang})
        mixed_json = json.dumps({"format": "svg", "code": svg, "summary": mixed_summary})
        mixed_ok = produce(
            "ftc", FigureToCodeRecipe(samples=1), lang_ctx, replying(mixed_json), VERIFIER, images=(img,)
        )
        assert isinstance(mixed_ok[0], TextCandidate)
        assert mixed_ok[0].accepted, (lang, mixed_summary, mixed_ok[0].checks)
        assert mixed_ok[0].language == lang

    short_korean = json.dumps(
        {"format": "svg", "code": svg, "summary": "그림 1은 월별 매출 추이를 보여줍니다."}
    )
    short_ok = produce(
        "ftc", FigureToCodeRecipe(samples=1), ko_ctx, replying(short_korean), VERIFIER, images=(img,)
    )
    assert isinstance(short_ok[0], TextCandidate)
    assert short_ok[0].accepted, short_ok[0].checks
    assert short_ok[0].language == "ko"

    korean_summary = json.dumps(
        {
            "format": "svg",
            "code": svg,
            "summary": "이 도표는 자낭균류와 담자균류의 자실체와 포자 형성 구조를 비교하여 보여줍니다.",
        }
    )
    accepted = produce(
        "ftc", FigureToCodeRecipe(samples=1), ko_ctx, replying(korean_summary), VERIFIER, images=(img,)
    )
    assert isinstance(accepted[0], TextCandidate)
    assert accepted[0].accepted, accepted[0].checks
    assert accepted[0].language == "ko"
