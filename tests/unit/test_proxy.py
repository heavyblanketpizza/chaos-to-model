# pyright: reportUnknownMemberType=false

import io
import json
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from chaos_to_model import proxy as proxy_module
from chaos_to_model.adapters.figure_images import neutral_grey_image
from chaos_to_model.adapters.vlm_student import ADAPTERS, VlmSnapshot, VlmTraining
from chaos_to_model.config import ExportProfile, ProxyConfig, WorkspaceConfig, load_config
from chaos_to_model.core.curation import AIPREF_VOCABULARY, QUALITY_SIGNAL_SET
from chaos_to_model.core.digest import canonical_json, sha256_file
from chaos_to_model.core.errors import ConfigError
from chaos_to_model.core.proxy import Z95, clustered_mean
from chaos_to_model.core.synthesis import SetKind, Trainer
from chaos_to_model.export.bundle import MANIFEST, SET_META
from chaos_to_model.export.cards import (
    Conventions,
    Manifest,
    SetsSummary,
    SetSummary,
    Summary,
)
from chaos_to_model.export.records import CHAR_SPAN, EXPORT_VERSION, METADATA_ISSUED, ROTATION, Synthesis
from chaos_to_model.export.sets import RENDERER, SetRecord, renderer_digest
from chaos_to_model.export.shards import export_file, write_parquet
from chaos_to_model.proxy import Proxy, ProxyRun, compare_representation_arms
from chaos_to_model.store.rows import ExportFile
from tests import factories

_HF_IMAGE_LIST = pa.list_(pa.struct([("bytes", pa.binary()), ("path", pa.string())]))


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (12, 12), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_set_record(
    row_id: str, *, qa_id: str, work_id: str, split: str, variant: str = "exact"
) -> SetRecord:
    return SetRecord(
        id=row_id,
        split=split,
        variant=variant,
        qa_ids=(qa_id,),
        context_ids=(f"ctx-{qa_id}",),
        doc_sha256s=(f"doc-{work_id}",),
        work_ids=(work_id,),
        recipe="qa",
        language="en",
        synthesis=Synthesis(
            kind="qa",
            generator_model="test/gen",
            revision="r1",
            prompt_id="p1",
            seed=0,
            source_ids=(f"ctx-{qa_id}",),
            finish_reason="stop",
        ),
        rights=(),
        checks=(),
        lineage=factories.export_record(split, "text").lineage,
    )


def _write_rows_file(
    directory: Path, rel: str, rows: Sequence[dict[str, Any]], *, fmt: Literal["parquet", "jsonl"]
) -> ExportFile:
    target = directory / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "parquet":
        keys = list(dict.fromkeys(key for row in rows for key in row))
        columns = {
            key: pa.array([row.get(key) for row in rows], type=_HF_IMAGE_LIST)
            if key == "images"
            else pa.array([row.get(key) for row in rows])
            for key in keys
        }
        pq.write_table(pa.table(columns), target)
    else:
        lines = [json.dumps(row, ensure_ascii=False) + "\n" for row in rows]
        target.write_bytes("".join(lines).encode("utf-8"))
    return export_file(directory, target, len(rows))


def _write_rl_sidecar(
    directory: Path,
    folder: str,
    rows: Sequence[dict[str, Any]],
    meta: Sequence[SetRecord],
    *,
    fmt: Literal["parquet", "jsonl"],
) -> list[ExportFile]:
    if not rows:
        return []
    ext = "parquet" if fmt == "parquet" else "jsonl"
    data_file = _write_rows_file(directory, f"{folder}/rl.{ext}", rows, fmt=fmt)
    meta_path = directory / folder / SET_META
    write_parquet(meta_path, meta, SetRecord)
    return [data_file, export_file(directory, meta_path, len(meta))]


def _write_export(  # noqa: PLR0913
    directory: Path,
    *,
    profile_name: str = "research",
    trainer: Trainer = "trl",
    fmt: Literal["parquet", "jsonl"] = "parquet",
    sft_rows: Sequence[dict[str, Any]],
    rl_val_rows: Sequence[dict[str, Any]],
    rl_test_rows: Sequence[dict[str, Any]],
    rl_meta: Sequence[SetRecord],
    variant_rows: Sequence[dict[str, Any]] = (),
    variant_meta: Sequence[SetRecord] = (),
    alt_rows: Sequence[dict[str, Any]] = (),
    alt_meta: Sequence[SetRecord] = (),
    staged_assets: Mapping[str, bytes] | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    ext = "parquet" if fmt == "parquet" else "jsonl"
    val_name = "validation" if fmt == "parquet" else "valid"
    sft_files = [_write_rows_file(directory, f"sft/train.{ext}", sft_rows, fmt=fmt)] if sft_rows else []
    rl_files = [
        *([_write_rows_file(directory, f"rl/{val_name}.{ext}", rl_val_rows, fmt=fmt)] if rl_val_rows else []),
        *([_write_rows_file(directory, f"rl/test.{ext}", rl_test_rows, fmt=fmt)] if rl_test_rows else []),
    ]
    if rl_meta:
        meta_path = directory / "rl" / SET_META
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        write_parquet(meta_path, rl_meta, SetRecord)
        rl_files.append(export_file(directory, meta_path, len(rl_meta)))
    variant_files = _write_rl_sidecar(directory, "variants", variant_rows, variant_meta, fmt=fmt)
    alt_files = _write_rl_sidecar(directory, "questions", alt_rows, alt_meta, fmt=fmt)
    asset_files: list[ExportFile] = []
    for rel, payload in sorted((staged_assets or {}).items()):
        target = directory / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        asset_files.append(export_file(directory, target, None))
    files = [*sft_files, *rl_files, *variant_files, *alt_files, *asset_files]
    set_summaries = [
        *(
            [SetSummary(name=SetKind.SFT, files=tuple(sft_files), splits={"train": len(sft_rows)})]
            if sft_files
            else []
        ),
        *(
            [
                SetSummary(
                    name=SetKind.RL,
                    files=tuple(rl_files),
                    splits={"validation": len(rl_val_rows), "test": len(rl_test_rows)},
                )
            ]
            if rl_files
            else []
        ),
    ]
    summary = Summary(
        profile=profile_name,
        policy=ExportProfile(sign=False, trainer=trainer),
        toolkit="chaos-to-model 0.1.0",
        shards=(),
        documents=(),
        languages={},
        excluded={},
        dropped_blocks={},
        redactions={},
        first_ingested=None,
        last_ingested=None,
        synthetic_rows=0,
        synthetic_chars=0,
        synthesis=(),
        synthetic_excluded={},
        generator_licenses={},
        sets=SetsSummary(
            renderer=RENDERER,
            renderer_sha256=renderer_digest(),
            trainer=trainer,
            verifier="c2m.exact/1",
            abstention={},
            variants=tuple(variant_files),
            sets=tuple(set_summaries),
            alt=tuple(alt_files),
            assets=tuple(asset_files),
        ),
        conventions=Conventions(
            export_version=EXPORT_VERSION,
            offsets="codepoint",
            char_span=CHAR_SPAN,
            bbox_unit="pt",
            coord_origin="TOPLEFT",
            rotation=ROTATION,
            tokenizer="o200k_base",
            tokenizer_sha256="0" * 64,
            quality_signal_set=QUALITY_SIGNAL_SET,
            aipref_vocabulary=AIPREF_VOCABULARY,
            metadata_issued=METADATA_ISSUED,
        ),
    )
    manifest = Manifest(
        summary=summary, files=tuple(sorted(files, key=lambda item: item.path)), signed_by=None
    )
    (directory / MANIFEST).write_bytes(canonical_json(manifest))
    return directory


@dataclass
class _MultimodalStub:
    name: str
    replies_by_image: Mapping[bytes, str] = field(default_factory=dict[bytes, str])
    replies_by_prompt: Mapping[str, str] = field(default_factory=dict[str, str])
    write_adapter: bool = True
    tuned: list[list[Any]] = field(default_factory=list[list[Any]])
    calls: list[tuple[Sequence[Mapping[str, Any]], tuple[bytes, ...]]] = field(
        default_factory=list[tuple[Sequence[Mapping[str, Any]], tuple[bytes, ...]]]
    )

    def version(self) -> str:
        return f"vlm-stub {self.name}"

    def snapshot(self, model: str, revision: str | None) -> VlmSnapshot:
        return VlmSnapshot(model=model, path=Path("/nowhere"), revision=revision or "1" * 40)

    @contextmanager
    def tune(  # noqa: PLR0913
        self,
        snapshot: VlmSnapshot,
        rows: Sequence[Any],
        *,
        adapters: Path,
        config: ProxyConfig,
        log: Path,
        on_step: Callable[[int], None] | None = None,
    ) -> Generator[tuple["_MultimodalStub", VlmTraining]]:
        del snapshot
        self.tuned.append(list(rows))
        adapters.mkdir(parents=True, exist_ok=True)
        if self.write_adapter:
            (adapters / ADAPTERS).write_bytes(b"vlm-adapter-weights")
        log.write_text("vlm-stub\n", encoding="utf-8")
        if on_step is not None and config.iters > 0:
            on_step(config.iters)
        yield (
            self,
            VlmTraining(loss=0.25 if self.write_adapter else None, tokens=256 if self.write_adapter else 0),
        )

    def reply(
        self, messages: Sequence[Mapping[str, Any]], max_tokens: int, *, images: Sequence[bytes] = ()
    ) -> str:
        del max_tokens
        img_tuple = tuple(images)
        self.calls.append((messages, img_tuple))
        if img_tuple and img_tuple[0] in self.replies_by_image:
            return self.replies_by_image[img_tuple[0]]
        user_content = messages[-1]["content"]
        text = (
            user_content
            if isinstance(user_content, str)
            else "\n".join(part["text"] for part in user_content if part.get("type") == "text")
        )
        for key, value in self.replies_by_prompt.items():
            if key in text:
                return value
        return "wrong"

    def loglik(
        self, messages: Sequence[Mapping[str, Any]], answer: str, *, images: Sequence[bytes] = ()
    ) -> float:
        del messages, images
        return -0.5 * max(len(answer), 1)


@dataclass
class _LegacyTextStub:
    """Text-only Answers/Student stub with 2-arg reply/loglik (no ``images`` parameter)."""

    reply_text: str = "42"
    write_adapter: bool = False

    def version(self) -> str:
        return "legacy-stub 1"

    def snapshot(self, model: str, revision: str | None) -> VlmSnapshot:
        return VlmSnapshot(model=model, path=Path("/nowhere"), revision=revision or "2" * 40)

    @contextmanager
    def tune(  # noqa: PLR0913
        self,
        snapshot: VlmSnapshot,
        rows: Sequence[Any],
        *,
        adapters: Path,
        config: ProxyConfig,
        log: Path,
        on_step: Callable[[int], None] | None = None,
    ) -> Generator[tuple["_LegacyTextStub", VlmTraining]]:
        del snapshot, rows, config, on_step
        adapters.mkdir(parents=True, exist_ok=True)
        if self.write_adapter:
            (adapters / ADAPTERS).write_bytes(b"weights")
        log.write_text("legacy\n", encoding="utf-8")
        yield self, VlmTraining(loss=None, tokens=0)

    def reply(self, messages: Sequence[Mapping[str, Any]], max_tokens: int) -> str:
        del messages, max_tokens
        return self.reply_text

    def loglik(self, messages: Sequence[Mapping[str, Any]], answer: str) -> float:
        del messages
        return -float(len(answer))


def test_the_interval_sums_each_works_residuals_before_squaring_them() -> None:
    found = clustered_mean([1.0, 0.0, 1.0, 1.0], ["a", "a", "b", "c"])
    half = Z95 * (1.5 * 0.375 / 16) ** 0.5
    assert (found.mean, found.n, found.clusters) == (0.75, 4, 3)
    assert found.low == pytest.approx(0.75 - half)
    assert found.high == pytest.approx(0.75 + half)
    assert found.excludes_zero


def test_one_work_gives_no_interval() -> None:
    found = clustered_mean([0.2, 0.4], ["a", "a"])
    assert found.mean == pytest.approx(0.3)
    assert (found.low, found.high, found.clusters) == (None, None, 1)
    assert not found.excludes_zero


def test_a_student_outside_the_license_policy_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "c2m.toml"
    path.write_text('[proxy]\nmodel = "someone/model"\nlicense = "Llama-3.2"\n')
    with pytest.raises(ConfigError, match=r"the student has license 'Llama-3\.2'"):
        load_config(path)


def test_proxy_loads_parquet_multimodal_export_scores_task_matched_and_computes_multimodal_delta(
    tmp_path: Path,
) -> None:
    img_num = _png_bytes((220, 40, 40))
    img_anls = _png_bytes((40, 220, 40))
    img_box = _png_bytes((40, 40, 220))
    img_alt = _png_bytes((220, 220, 40))
    img_train = _png_bytes((100, 100, 100))

    sft_rows = [
        {
            "id": f"sft-{idx}",
            "prompt": [
                {"role": "system", "content": [{"type": "text", "text": "Answer."}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "text": None},
                        {"type": "text", "text": f"Passage:\n\nTraining passage {idx}.\n\nQuestion: Q{idx}?"},
                    ],
                },
            ],
            "completion": [{"role": "assistant", "content": [{"type": "text", "text": f"A{idx}"}]}],
            "images": [{"bytes": img_train, "path": f"assets/train_{idx}.png"}],
        }
        for idx in range(2)
    ]
    rl_val_rows = [
        {
            "id": "rl-num",
            "prompt": [
                {"role": "system", "content": [{"type": "text", "text": "Answer."}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "text": None},
                        {"type": "text", "text": "Passage:\n\nChart A.\n\nQuestion: What percentage?"},
                    ],
                },
            ],
            "answer": "40%",
            "verifier_type": "numeric",
            "images": [{"bytes": img_num, "path": "assets/num.png"}],
        },
        {
            "id": "rl-anls",
            "prompt": [
                {"role": "system", "content": [{"type": "text", "text": "Answer."}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "text": None},
                        {"type": "text", "text": "Passage:\n\nDoc B.\n\nQuestion: What item?"},
                    ],
                },
            ],
            "answer": "Pamphlet",
            "verifier_type": "anls",
            "images": [{"bytes": img_anls, "path": "assets/anls.png"}],
        },
    ]
    rl_test_rows = [
        {
            "id": "rl-box",
            "prompt": [
                {"role": "system", "content": [{"type": "text", "text": "Answer."}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "text": None},
                        {"type": "text", "text": "Passage:\n\nLayout C.\n\nQuestion: Where is the title?"},
                    ],
                },
            ],
            "answer": "[0.1, 0.1, 0.5, 0.5]",
            "verifier_type": "bbox_iou",
            "images": [{"bytes": img_box, "path": "assets/box.png"}],
        }
    ]
    variant_rows = [
        {
            "id": "var-closed",
            "of": "rl-num",
            "variant": "closed",
            "abstain": False,
            "prompt": [
                {"role": "system", "content": [{"type": "text", "text": "Closed."}]},
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Work: W1\n\nQuestion: What percentage?"}],
                },
            ],
            "answer": "40%",
            "verifier_type": "numeric",
            "images": [],
        }
    ]
    alt_rows = [
        {
            "id": "alt-exact",
            "prompt": [
                {"role": "system", "content": [{"type": "text", "text": "Answer."}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "text": None},
                        {"type": "text", "text": "Passage:\n\nAlt D.\n\nQuestion: Which city?"},
                    ],
                },
            ],
            "answer": "Busan",
            "verifier_type": "exact",
            "images": [{"bytes": img_alt, "path": "assets/alt.png"}],
        }
    ]
    rl_meta = [
        _make_set_record("rl-num", qa_id="qa-1", work_id="w1", split="validation"),
        _make_set_record("rl-anls", qa_id="qa-2", work_id="w2", split="validation"),
        _make_set_record("rl-box", qa_id="qa-3", work_id="w3", split="test"),
    ]
    variant_meta = [
        _make_set_record("var-closed", qa_id="qa-1", work_id="w1", split="validation", variant="closed")
    ]
    alt_meta = [_make_set_record("alt-exact", qa_id="qa-4", work_id="w4", split="test")]

    export_dir = _write_export(
        tmp_path / "export",
        trainer="trl",
        fmt="parquet",
        sft_rows=sft_rows,
        rl_val_rows=rl_val_rows,
        rl_test_rows=rl_test_rows,
        rl_meta=rl_meta,
        variant_rows=variant_rows,
        variant_meta=variant_meta,
        alt_rows=alt_rows,
        alt_meta=alt_meta,
    )
    grey = neutral_grey_image()
    stub = _MultimodalStub(
        name="mm",
        replies_by_image={
            img_num: "41%",  # within 5% relaxed tolerance of 40%
            img_anls: "Pamphlets",  # high ANLS (> 0.8) against "Pamphlet"
            img_box: "[100, 100, 500, 500]",  # IoU 1.0 against [0.1, 0.1, 0.5, 0.5]
            img_alt: "Busan",  # exact match
            grey: "cannot see",  # blind image fails all 4
        },
    )
    config = WorkspaceConfig(proxy=ProxyConfig(batch_size=2, iters=2))
    result = Proxy(tmp_path / "ws", config, stub).run(export_dir)
    run = result.run

    assert not result.reused
    assert {file.path for file in run.sets} == {
        "sft/train.parquet",
        "rl/validation.parquet",
        "rl/test.parquet",
        "rl/meta.parquet",
        "variants/rl.parquet",
        "variants/meta.parquet",
        "questions/rl.parquet",
        "questions/meta.parquet",
    }
    # Training rows preserve embedded image bytes for VLM tuning
    assert len(stub.tuned[0]) == 2
    assert all(row["images"] == (img_train,) for row in stub.tuned[0])
    # Adapter file recorded cleanly
    assert run.adapter is not None
    assert run.adapter.sha256 == sha256_file(result.path / run.adapter.path)
    # Task-matched verifiers scored every open question
    by_id = {q.row_id: q for q in run.questions}
    assert by_id["rl-num"].exact == 1.0
    assert by_id["rl-anls"].exact > 0.8
    assert by_id["rl-box"].exact == 1.0
    assert by_id["alt-exact"].exact == 1.0
    # Blind pass ran with neutral-grey PNG and populated MultimodalDelta
    assert run.multimodal_delta is not None
    assert run.multimodal_delta.acc_image.n == 4
    assert run.multimodal_delta.acc_image.clusters == 4
    assert run.multimodal_delta.acc_image.mean > 0.95
    assert run.multimodal_delta.acc_blind.mean == 0.0
    assert run.multimodal_delta.text_leakage.mean == 0.0
    assert run.multimodal_delta.modality_gain.mean == pytest.approx(run.multimodal_delta.acc_image.mean)
    assert any(images == (grey,) for _, images in stub.calls)

    # Cached run round-trips JSON cleanly, and legacy JSON without multimodal_delta still validates
    again = Proxy(tmp_path / "ws", config, stub).run(export_dir)
    assert again.reused
    assert again.run == run
    legacy_payload = json.loads((result.path / "run.json").read_text(encoding="utf-8"))
    legacy_payload.pop("multimodal_delta")
    parsed_legacy = ProxyRun.model_validate_json(json.dumps(legacy_payload))
    assert parsed_legacy.multimodal_delta is None


def test_proxy_handles_eval_only_absent_adapter_legacy_text_answers_and_jsonl_staged_images(
    tmp_path: Path,
) -> None:
    fig_png = _png_bytes((75, 150, 225))
    rl_test_rows = [
        {
            "id": "verl-1",
            "prompt": [
                {"role": "system", "content": "Answer."},
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": "Question: Value?"}],
                },
            ],
            "reward_model": {"style": "rule", "ground_truth": "40"},
            "extra_info": {"verifier_type": "numeric"},
            "images": ["assets/fig.png"],
        }
    ]
    export_dir = _write_export(
        tmp_path / "verl_export",
        trainer="verl",
        fmt="jsonl",
        sft_rows=[],
        rl_val_rows=[],
        rl_test_rows=rl_test_rows,
        rl_meta=[_make_set_record("verl-1", qa_id="qa-v1", work_id="w1", split="test")],
        staged_assets={"assets/fig.png": fig_png},
    )
    # iters=0 permits empty SFT train rows, legacy 2-arg Answers works, absent adapters file does not crash
    config = WorkspaceConfig(proxy=ProxyConfig(iters=0, batch_size=2))
    result = Proxy(tmp_path / "ws", config, _LegacyTextStub(reply_text="41", write_adapter=False)).run(
        export_dir
    )
    assert result.run.adapter is None
    assert (
        result.run.questions[0].exact == 1.0
    )  # 41 is within 5% of 40 via extra_info.verifier_type="numeric"
    assert result.run.multimodal_delta is not None
    assert result.run.multimodal_delta.acc_image.mean == 1.0
    assert result.run.multimodal_delta.acc_blind.mean == 1.0


def test_proxy_auto_selects_vlm_student_for_images_or_mlx_vlm_trainer_and_mlx_for_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chosen: list[str] = []
    img = _png_bytes((15, 30, 45))

    def _fake_mlx() -> _MultimodalStub:
        chosen.append("mlx")
        return _MultimodalStub("mlx", replies_by_prompt={"What?": "yes"})

    def _fake_mlx_vlm() -> _MultimodalStub:
        chosen.append("mlx-vlm")
        return _MultimodalStub("mlx-vlm", replies_by_image={img: "yes"}, replies_by_prompt={"What?": "yes"})

    monkeypatch.setattr(proxy_module, "_mlx", _fake_mlx)
    monkeypatch.setattr(proxy_module, "_mlx_vlm", _fake_mlx_vlm)

    sft_text = [
        {"id": "s1", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    ]
    rl_text = [
        {
            "id": "r1",
            "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "Question: What?"}],
            "answer": "yes",
        }
    ]
    meta = [_make_set_record("r1", qa_id="qa-1", work_id="w1", split="test")]

    # 1) Text-only TRL export -> selects _mlx, multimodal_delta is None
    text_dir = _write_export(
        tmp_path / "text_exp",
        trainer="mlx",
        fmt="jsonl",
        sft_rows=sft_text,
        rl_val_rows=[],
        rl_test_rows=rl_text,
        rl_meta=meta,
    )
    cfg = WorkspaceConfig(proxy=ProxyConfig(batch_size=1, iters=1))
    text_run = Proxy(tmp_path / "ws1", cfg).run(text_dir).run
    assert chosen == ["mlx"]
    assert text_run.multimodal_delta is None

    # 2) trainer="mlx-vlm" export (even without images) -> selects _mlx_vlm
    vlm_trainer_dir = _write_export(
        tmp_path / "vlm_trainer_exp",
        trainer="mlx-vlm",
        fmt="jsonl",
        sft_rows=sft_text,
        rl_val_rows=[],
        rl_test_rows=rl_text,
        rl_meta=meta,
    )
    Proxy(tmp_path / "ws2", cfg).run(vlm_trainer_dir)
    assert chosen == ["mlx", "mlx-vlm"]

    # 3) Image-bearing Parquet export with trainer="trl" -> selects _mlx_vlm automatically
    mm_dir = _write_export(
        tmp_path / "mm_exp",
        trainer="trl",
        fmt="parquet",
        sft_rows=sft_text,
        rl_val_rows=[],
        rl_test_rows=[{**rl_text[0], "images": [{"bytes": img, "path": "assets/f.png"}]}],
        rl_meta=meta,
    )
    mm_run = Proxy(tmp_path / "ws3", cfg).run(mm_dir).run
    assert chosen == ["mlx", "mlx-vlm", "mlx-vlm"]
    assert mm_run.multimodal_delta is not None


def test_proxy_compare_arms_compares_figure_caption_and_page_arms(tmp_path: Path) -> None:
    fig_a, fig_b = _png_bytes((200, 10, 10)), _png_bytes((10, 200, 10))
    page_a, page_b = _png_bytes((10, 10, 200)), _png_bytes((200, 200, 10))

    def _arm_export(
        name: str, images_a: list[dict[str, Any]], images_b: list[dict[str, Any]], prefix: str
    ) -> Path:
        return _write_export(
            tmp_path / f"arm_{name}",
            profile_name=name,
            trainer="trl",
            fmt="parquet",
            sft_rows=[
                {
                    "id": f"sft-{name}",
                    "prompt": [{"role": "user", "content": f"{prefix} train"}],
                    "completion": [{"role": "assistant", "content": "ok"}],
                }
            ],
            rl_val_rows=[
                {
                    "id": f"rl-a-{name}",
                    "prompt": [
                        {"role": "system", "content": "Answer."},
                        {"role": "user", "content": f"Passage:\n\n{prefix} A.\n\nQuestion: First?"},
                    ],
                    "answer": "10",
                    "images": images_a,
                }
            ],
            rl_test_rows=[
                {
                    "id": f"rl-b-{name}",
                    "prompt": [
                        {"role": "system", "content": "Answer."},
                        {"role": "user", "content": f"Passage:\n\n{prefix} B.\n\nQuestion: Second?"},
                    ],
                    "answer": "20",
                    "images": images_b,
                }
            ],
            rl_meta=[
                _make_set_record(f"rl-a-{name}", qa_id="qa-shared-1", work_id="w1", split="validation"),
                _make_set_record(f"rl-b-{name}", qa_id="qa-shared-2", work_id="w2", split="test"),
            ],
        )

    figure_dir = _arm_export(
        "figure",
        [{"bytes": fig_a, "path": "assets/fa.png"}],
        [{"bytes": fig_b, "path": "assets/fb.png"}],
        "Figure crop",
    )
    caption_dir = _arm_export("caption", [], [], "Caption text")
    page_dir = _arm_export(
        "page",
        [{"bytes": page_a, "path": "assets/pa.png"}],
        [{"bytes": page_b, "path": "assets/pb.png"}],
        "Full page",
    )

    # Figure gets 2/2 (1.0), page gets 1/2 (0.5), caption gets 0/2 (0.0)
    stub = _MultimodalStub(
        name="arms",
        replies_by_image={fig_a: "10", fig_b: "20", page_a: "10", page_b: "wrong"},
        replies_by_prompt={"Caption text": "wrong"},
    )
    proxy = Proxy(tmp_path / "ws", WorkspaceConfig(proxy=ProxyConfig(batch_size=1, iters=1)), stub)
    compared = proxy.compare_arms(figure_dir, caption_dir, page_dir)

    assert [arm.candidate for arm in compared] == ["figure", "page"]
    assert all(arm.baseline == "caption" for arm in compared)
    assert compared[0].candidate_mean.mean == pytest.approx(1.0)
    assert compared[0].baseline_mean.mean == pytest.approx(0.0)
    assert compared[0].difference.mean == pytest.approx(1.0)
    assert compared[0].difference.clusters == 2
    assert compared[1].candidate_mean.mean == pytest.approx(0.5)
    assert compared[1].difference.mean == pytest.approx(0.5)

    # Disjoint workspaces raise ConfigError
    disjoint_dir = _write_export(
        tmp_path / "arm_disjoint",
        profile_name="other",
        trainer="trl",
        fmt="parquet",
        sft_rows=[
            {
                "id": "sft-x",
                "prompt": [{"role": "user", "content": "x"}],
                "completion": [{"role": "assistant", "content": "y"}],
            }
        ],
        rl_val_rows=[],
        rl_test_rows=[
            {"id": "rl-x", "prompt": [{"role": "user", "content": "Question: Other?"}], "answer": "99"}
        ],
        rl_meta=[_make_set_record("rl-x", qa_id="qa-disjoint", work_id="w9", split="test")],
    )
    disjoint_run = proxy.run(disjoint_dir).run
    fig_run = proxy.run(figure_dir).run
    cap_run = proxy.run(caption_dir).run
    with pytest.raises(ConfigError, match="share no held-out open question"):
        compare_representation_arms(fig_run, cap_run, disjoint_run)


def test_proxy_extracts_openai_image_urls_routes_to_vlm_and_reports_all_progress_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_a = _png_bytes((210, 30, 30))
    img_b = _png_bytes((30, 210, 30))
    export_dir = tmp_path / "openai_exp"

    # Unit check on _extract_images: messages, prompt, input.messages, JSON-encoded strings, URI skip, dedup
    (export_dir / "assets").mkdir(parents=True, exist_ok=True)
    (export_dir / "assets" / "a.png").write_bytes(img_a)
    (export_dir / "assets" / "b.png").write_bytes(img_b)
    row_multi = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "assets/a.png"}},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    {"type": "image_url", "image_url": {"url": "https://example.com/skip.png"}},
                    {"type": "image_url", "image_url": {"url": "http://example.com/skip.png"}},
                    {"type": "image_url", "image_url": {"url": "assets/a.png"}},
                ],
            }
        ],
        "prompt": json.dumps(
            [
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "assets/b.png"}}],
                }
            ]
        ),
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "assets/b.png"}}],
                }
            ]
        },
    }
    assert proxy_module._extract_images(row_multi, export_dir) == (img_a, img_b)  # pyright: ignore[reportPrivateUsage]

    # End-to-end OpenAI multimodal export routes automatically to _mlx_vlm and emits all progress phases
    sft_rows = [
        {
            "id": "oa-sft-1",
            "messages": [
                {"role": "system", "content": "Answer."},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "assets/a.png"}},
                        {"type": "text", "text": "Passage:\n\nChart A.\n\nQuestion: What value is plotted?"},
                    ],
                },
                {"role": "assistant", "content": "42"},
            ],
        }
    ]
    rl_rows = [
        {
            "id": "oa-rl-1",
            "messages": [
                {"role": "system", "content": "Answer."},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "assets/b.png"}},
                        {
                            "type": "text",
                            "text": (
                                "Passage:\n\nChart B.\n\nQuestion: Which exact percentage appears on the "
                                "second bar of Figure 2?"
                            ),
                        },
                    ],
                },
            ],
            "answer": "55%",
        }
    ]
    _write_export(
        export_dir,
        trainer="openai",
        fmt="jsonl",
        sft_rows=sft_rows,
        rl_val_rows=[],
        rl_test_rows=rl_rows,
        rl_meta=[_make_set_record("oa-rl-1", qa_id="qa-oa", work_id="w1", split="test")],
        staged_assets={"assets/a.png": img_a, "assets/b.png": img_b},
    )

    chosen: list[str] = []
    stub = _MultimodalStub(name="oa-vlm", replies_by_image={img_b: "55%"})

    def _fake_vlm() -> _MultimodalStub:
        chosen.append("mlx-vlm")
        return stub

    monkeypatch.setattr(proxy_module, "_mlx_vlm", _fake_vlm)
    events: list[tuple[str, int, int]] = []
    cfg = WorkspaceConfig(proxy=ProxyConfig(batch_size=1, iters=3))
    result = Proxy(tmp_path / "ws", cfg).run(export_dir, on_progress=lambda s, d, t: events.append((s, d, t)))

    assert chosen == ["mlx-vlm"]
    assert result.run.multimodal_delta is not None
    assert result.run.multimodal_delta.acc_image.mean == 1.0
    assert stub.tuned[0][0]["images"] == (img_a,)
    assert ("train", 0, 3) in events
    assert ("train", 3, 3) in events
    assert ("score", 0, 1) in events
    assert ("score", 1, 1) in events
    assert ("blind", 0, 1) in events
    assert ("blind", 1, 1) in events
    assert ("memo", 0, 1) in events
    assert ("memo", 1, 1) in events
    assert events.index(("train", 0, 3)) < events.index(("train", 3, 3))

    # ProxyReport defaults preserve backward compatibility and accept multimodal fields
    plain_report = proxy_module.ProxyReport(runs=(result,), comparison=None)
    assert plain_report.arm_comparisons == ()
    assert plain_report.family_warnings == ()
    warned = proxy_module.ProxyReport(runs=(result,), comparison=None, family_warnings=("same family",))
    assert warned.family_warnings == ("same family",)


def test_proxy_reports_clean_config_error_when_mlx_backend_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sft_rows = [
        {"id": "s1", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    ]
    rl_rows = [
        {
            "id": "r1",
            "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "Question: What?"}],
            "answer": "yes",
        }
    ]
    meta = [_make_set_record("r1", qa_id="qa-1", work_id="w1", split="test")]
    text_dir = _write_export(
        tmp_path / "text_exp",
        trainer="mlx",
        fmt="jsonl",
        sft_rows=sft_rows,
        rl_val_rows=[],
        rl_test_rows=rl_rows,
        rl_meta=meta,
    )
    vlm_dir = _write_export(
        tmp_path / "vlm_exp",
        trainer="mlx-vlm",
        fmt="jsonl",
        sft_rows=sft_rows,
        rl_val_rows=[],
        rl_test_rows=rl_rows,
        rl_meta=meta,
    )
    missing_detail = (
        "MLX is not installed (No module named 'mlx'); "
        "`uv sync --frozen --extra cuda` on a GPU, `--extra cpu` without one"
    )
    monkeypatch.setattr(
        "chaos_to_model.adapters.accelerators.mlx_backend",
        lambda: (False, missing_detail),
    )
    cfg = WorkspaceConfig(proxy=ProxyConfig(batch_size=1, iters=1))
    with pytest.raises(ConfigError, match=r"--extra cuda.*--extra cpu"):
        Proxy(tmp_path / "ws_text", cfg).run(text_dir)
    with pytest.raises(ConfigError, match=r"--extra cuda.*--extra cpu"):
        Proxy(tmp_path / "ws_vlm", cfg).run(vlm_dir)
