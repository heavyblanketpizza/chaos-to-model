"""Behavioral tests for Act 6 Verify & Audit: audit, scene, transition, CLI, and interactive keys."""

from __future__ import annotations

import io
import os
import re
import shutil
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest
from click import unstyle
from rich.console import Console
from typer.testing import CliRunner

from chaos_to_model.adapters.signing import generate_key, key_fingerprint, public_key_path
from chaos_to_model.cli import _tty as tty_io
from chaos_to_model.cli.app import app
from chaos_to_model.cli.deck import (
    PROVENANCE_SEAL_DURATION,
    VERIFY_FULL_H,
    VERIFY_FULL_W,
    VERIFY_MIN_H,
    VERIFY_MIN_W,
    RenderOptions,
    VerifyFileItem,
    VerifyRequest,
    VerifyStageRow,
    VerifyState,
    browse_verify,
    build_verify_state,
    play_verify,
    provenance_seal_cascade_plan,
    render_show,
    render_verify,
    run_transition,
    verify_still,
)
from chaos_to_model.cli.deck import canvas as cv
from chaos_to_model.cli.deck import palette as pal
from chaos_to_model.cli.deck import terminal as deck_terminal
from chaos_to_model.config import ExportProfile, load_config
from chaos_to_model.core.digest import canonical_json, sha256_file
from chaos_to_model.core.errors import IntegrityError
from chaos_to_model.core.rights import RightsStatus
from chaos_to_model.export.bundle import MANIFEST, ExportAudit, Exporter
from chaos_to_model.inspection.deck import (
    DeckCheck,
    DeckElement,
    DeckHop,
    DeckJudge,
    DeckSnapshot,
    DeckTextProof,
    DeckVisualProof,
)
from chaos_to_model.workspace import Workspace, generate_signing_key
from tests.curation import Seed, assert_rights, curate, native, seed_workspace
from tests.making import keyed

_ANSI_ALL = re.compile(r"\x1b\[[?0-9;]*[A-Za-z]")
_CLI = CliRunner()

_ESSAY = native(
    ("h1", "On Provenance"),
    " ".join(
        f"Archive sheet {i} kept its watermark and {i * 3 + 1} folio marks across every rebinding."
        for i in range(40)
    ),
)
_NOTES = native(
    " ".join(f"{i}번째 기록은 데이터 내보내기 서명과 무결성 검증에 관한 설명입니다." for i in range(12))
)


def _assert_cjk_pairs_intact(canvas: cv.DeckCanvas) -> None:
    width, height = canvas.width, canvas.height
    for row in range(height):
        base = row * width
        for col in range(width):
            idx = base + col
            if canvas.wide_lead[idx]:
                assert col + 1 < width
                assert canvas.wide_trail[idx + 1]
            if canvas.wide_trail[idx]:
                assert col > 0
                assert canvas.wide_lead[idx - 1]


def _sample_show_snapshot() -> DeckSnapshot:
    return DeckSnapshot(
        table="qa_pairs",
        row_id="d4205a8b66662830",
        row_full="d4205a8b66662830" + "0" * 48,
        doc_sha256="a" * 64,
        filename="raw/한국어_현장보고서_2026.pdf",
        short_file="한국어_현장보고서_2026.pdf",
        media_type="pdf",
        recipe="cross_modal_bridge",
        language="ko",
        language_confidence=0.98,
        signed=True,
        signer="c2m-test",
        question="그림 1에서 개구리의 서식지는 어디입니까?",
        answer="해발 1200m 이상 산악 계곡입니다.",
        key_summary="1200m 산악 계곡",
        generator_model="stub/gen",
        proof_mode="dual",
        visual_proof=DeckVisualProof(
            ref="#/pictures/1",
            asset_sha256="b" * 64,
            size_str="320x240",
            box_str="[60,80,240,220]",
            norm_str="0.12,0.11..0.48,0.31",
            caption="그림 1. 한국산개구리 성체",
            y_frac=0.25,
            y0_frac=0.15,
            y1_frac=0.35,
        ),
        text_proof=DeckTextProof(
            ref="#/texts/2",
            quote="해발 1200m 이상 산악 계곡입니다.",
            span_str="0..20",
            box_str="[60,260,420,310]",
            precision="element",
            y_frac=0.50,
            y0_frac=0.45,
            y1_frac=0.55,
        ),
        checks=(DeckCheck("finished", passed=True), DeckCheck("evidence", passed=True)),
        judge=DeckJudge(
            model="stub/judge",
            verdict="SUPPORTED",
            passed_votes=3,
            total_votes=3,
            detail="Grounded in figure and quote.",
            judged=True,
        ),
        hops=(
            DeckHop("pair", "d4205a8b66…", "cross_modal_bridge · ko", "stub/gen"),
            DeckHop("context", "e384530678…", "p.3 · 4 blk + 1 fig", "contexts"),
            DeckHop("elements", "#/pictures/1 + #/texts/2", "dual proof", "docling", highlight=True),
            DeckHop("page", "p.003 / 12", "538x737 pt", "docling · pdf", highlight=True),
            DeckHop("file", "aaaaaaaaaa…", "한국어_현장보고서_2026.pdf", "c2m · signed"),
        ),
        breadcrumb="doc > p.3 > qa",
        page_no=3,
        total_pages=12,
        printed_page="3",
        subject_heading="현장 조사 기록",
        width_pt=538.0,
        height_pt=737.0,
        route_short="docling · native",
        page_engine="docling",
        elements=(
            DeckElement("#/pictures/1", "picture", "개구리 사진", 60.0, 80.0, 240.0, 220.0, active=True),
            DeckElement("#/texts/2", "text", "산악 계곡", 60.0, 260.0, 420.0, 310.0, active=True),
        ),
        stage_index=16,
        can_render_page=False,
    )


@pytest.fixture(scope="module")
def curated_template(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("verify_deck")
    root = base / "workspace"
    key_path = base / "keys" / "signing-key.pem"
    generate_key(key_path)

    Workspace.init(root, sandbox=False)
    toml_path = root / "c2m.toml"
    toml_text = keyed(toml_path.read_text(encoding="utf-8"), key_path)
    toml_text += '\n[exports.unsigned]\nrights = ["public-domain", "open-license"]\nsign = false\n'
    toml_path.write_text(toml_text, encoding="utf-8")

    names = seed_workspace(
        root,
        {
            "essay.html": Seed(_ESSAY),
            "notes.md": Seed(_NOTES, media_type="markdown"),
        },
    )
    assert_rights(root, names["essay.html"], RightsStatus.PUBLIC_DOMAIN)
    assert_rights(root, names["notes.md"], RightsStatus.OPEN_LICENSE, "CC-BY-4.0")
    assert curate(root, load_config(toml_path)).exit_code == 0
    return root, key_path


@pytest.fixture
def curated_ws(curated_template: tuple[Path, Path], tmp_path: Path) -> tuple[Workspace, Path]:
    template_root, key_path = curated_template
    root = tmp_path / "demo_ws"
    shutil.copytree(template_root, root)
    return Workspace.open(root, sandbox=False), key_path


def _write_manifest_export(
    directory: Path, manifest_data: dict[str, object], files: dict[str, bytes]
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    file_entries: list[dict[str, object]] = []
    for rel, payload in sorted(files.items()):
        target = directory / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        file_entries.append({"path": rel, "sha256": sha256_file(target), "bytes": len(payload), "rows": None})
    payload_dict = {**manifest_data, "files": file_entries}
    (directory / MANIFEST).write_bytes(canonical_json(payload_dict))


def test_exporter_audit_and_workspace_audit_export_signed_unsigned_and_tampered(
    curated_ws: tuple[Workspace, Path],
) -> None:
    ws, key_path = curated_ws
    expected_fp = key_fingerprint(public_key_path(key_path))

    # Signed export
    signed_res = ws.export("public")
    assert signed_res.signed is True
    audit = Exporter(ws.root, ws.config).audit(signed_res.path)
    ws_audit = ws.audit_export(signed_res.path)
    assert audit == ws_audit
    assert audit.directory == signed_res.path
    assert audit.verification.export_id == signed_res.export_id
    assert audit.verification.signed_by == expected_fp
    assert audit.verification.files == len(audit.entries)
    assert audit.signature_present is True
    assert audit.signature_bytes > 0
    assert audit.entries
    assert [e.path for e in audit.entries] == sorted(e.path for e in audit.entries)
    assert audit.total_bytes > sum(e.size_bytes for e in audit.entries)
    assert audit.profile == "public"
    assert audit.toolkit.startswith("chaos-to-model")
    assert audit.documents == signed_res.documents == 2
    assert audit.works == signed_res.works == 2
    assert audit.chars == signed_res.chars > 0
    assert dict(audit.rows_by_split) == dict(signed_res.rows)
    assert sum(audit.rows_by_split.values()) >= 2
    assert set(audit.languages) >= {"en", "ko"}
    assert isinstance(audit.models, tuple)

    # Unsigned export (sign = false)
    unsigned_cfg = ws.config.model_copy(
        update={"exports": {**ws.config.exports, "unsigned_tmp": ExportProfile(sign=False)}}
    )
    unsigned_res = Exporter(ws.root, unsigned_cfg).export("unsigned_tmp")
    assert unsigned_res.signed is False
    unsigned_audit = Exporter(ws.root, unsigned_cfg).audit(unsigned_res.path)
    assert unsigned_audit.verification.signed_by is None
    assert unsigned_audit.signature_present is False
    assert unsigned_audit.signature_bytes == 0
    manifest_len = len((unsigned_res.path / MANIFEST).read_bytes())
    assert unsigned_audit.total_bytes == sum(e.size_bytes for e in unsigned_audit.entries) + manifest_len

    # Tampered export raises IntegrityError in both Exporter.audit and Workspace.audit_export
    readme = signed_res.path / "README.md"
    readme.write_text("tampered content", encoding="utf-8")
    with pytest.raises(IntegrityError):
        Exporter(ws.root, ws.config).audit(signed_res.path)
    with pytest.raises(IntegrityError):
        ws.audit_export(signed_res.path)


def test_exporter_audit_minimal_manifest_and_rich_summary_branches(tmp_path: Path) -> None:
    ws = Workspace.init(tmp_path / "audit_branches", sandbox=False)
    exporter = Exporter(ws.root, ws.config)

    # Minimal manifest: only format, files, signed_by (no summary) -> zero defaults
    minimal_dir = tmp_path / "minimal_export"
    _write_manifest_export(
        minimal_dir,
        {"format": "chaos-to-model/export/1", "signed_by": None},
        {"README.md": b"minimal export\n"},
    )
    minimal_audit = exporter.audit(minimal_dir)
    assert minimal_audit.verification.signed_by is None
    assert minimal_audit.signature_present is False
    assert minimal_audit.signature_bytes == 0
    assert minimal_audit.profile == ""
    assert minimal_audit.toolkit == ""
    assert minimal_audit.documents == 0
    assert minimal_audit.works == 0
    assert minimal_audit.chars == 0
    assert minimal_audit.rows_by_split == {}
    assert minimal_audit.sets_by_kind == {}
    assert minimal_audit.image_count == 0
    assert minimal_audit.set_assets == 0
    assert minimal_audit.languages == {}
    assert minimal_audit.models == ()
    assert len(minimal_audit.entries) == 1

    # Rich summary manifest exercising sets, synthesis, metadata models, judge agreements, and null shard rows
    rich_dir = tmp_path / "rich_export"
    _write_manifest_export(
        rich_dir,
        {
            "format": "chaos-to-model/export/1",
            "signed_by": None,
            "summary": {
                "profile": "multimodal",
                "toolkit": "chaos-to-model 0.1.0",
                "shards": [
                    {"path": "data/train-00000.parquet", "rows": 5},
                    {"path": "data/val-00000.parquet", "rows": None},
                ],
                "documents": [
                    {"work_id": "w1", "chars": 400},
                    {"work_id": "w1", "chars": 200},
                    {"work_id": "w2", "chars": 300},
                ],
                "languages": {"ko": 300, "en": 600},
                "image_count": 4,
                "sets": {
                    "sets": [{"name": "sft", "splits": {"train": 5, "val": 2}}],
                    "assets": [{"path": "assets/fig1.png", "sha256": "0" * 64, "bytes": 8, "rows": None}],
                },
                "synthesis": [{"generators": ["gen-a", "meta-m"]}],
                "metadata": {"models": ["meta-m"]},
                "judge": {"judges": [{"judge": "judge-z"}]},
            },
        },
        {"data/train-00000.parquet": b"parquet-stub", "assets/fig1.png": b"png-stub"},
    )
    rich_audit = exporter.audit(rich_dir)
    assert rich_audit.profile == "multimodal"
    assert rich_audit.documents == 3
    assert rich_audit.works == 2
    assert rich_audit.chars == 900
    assert rich_audit.rows_by_split == {"train": 5, "val": 0}
    assert rich_audit.sets_by_kind == {"sft": 7}
    assert rich_audit.image_count == 4
    assert rich_audit.set_assets == 1
    assert rich_audit.languages == {"en": 600, "ko": 300}
    assert rich_audit.models == ("gen-a", "judge-z", "meta-m")


def test_workspace_latest_export_path_empty_staging_recorded_and_scan_fallback(
    curated_ws: tuple[Workspace, Path],
    tmp_path: Path,
) -> None:
    # 1. Empty workspace returns None, and ignores .tmp-* staging directories
    empty_ws = Workspace.init(tmp_path / "empty_ws", sandbox=False)
    assert empty_ws.latest_export_path() is None

    staging_dir = empty_ws.root / "exports" / "public" / ".tmp-aborted"
    staging_dir.mkdir(parents=True)
    (staging_dir / MANIFEST).write_text("{}", encoding="utf-8")
    assert empty_ws.latest_export_path() is None

    # 2. Fallback scan of exports/ when t_exports has no rows
    older = empty_ws.root / "exports" / "public" / "exp-older"
    newer = empty_ws.root / "exports" / "public" / "exp-newer"
    older.mkdir(parents=True)
    newer.mkdir(parents=True)
    (older / MANIFEST).write_text("{}", encoding="utf-8")
    (newer / MANIFEST).write_text("{}", encoding="utf-8")
    os.utime(older / MANIFEST, (1_700_000_000, 1_700_000_000))
    os.utime(newer / MANIFEST, (1_700_000_500, 1_700_000_500))
    os.utime(staging_dir / MANIFEST, (1_700_001_000, 1_700_001_000))
    assert empty_ws.latest_export_path() == newer

    # 3. Recorded t_exports row takes precedence on a real export
    ws, _ = curated_ws
    result = ws.export("public")
    assert ws.latest_export_path() == result.path

    # 4. If recorded t_exports target directory is removed, falls back to scanning exports/
    fallback = ws.root / "exports" / "manual" / "surviving"
    fallback.mkdir(parents=True)
    (fallback / MANIFEST).write_text("{}", encoding="utf-8")
    shutil.rmtree(result.path)
    assert ws.latest_export_path() == fallback


def test_verify_scene_full_compact_narrow_signed_unsigned_overflow_and_reveal(
    curated_ws: tuple[Workspace, Path],
) -> None:
    ws, _ = curated_ws
    signed_res = ws.export("public")
    unsigned_res = ws.export("unsigned")

    signed_audit: ExportAudit = ws.audit_export(signed_res.path)
    unsigned_audit: ExportAudit = ws.audit_export(unsigned_res.path)
    status = ws.status()

    signed_state = build_verify_state(signed_audit, status=status, workspace_label="demo-ws")
    unsigned_state = build_verify_state(unsigned_audit, status=None, workspace_label="demo-ws")

    assert signed_state.signed_by is not None
    assert unsigned_state.signed_by is None
    assert signed_state.stages
    assert unsigned_state.stages == ()

    # Full, compact, and narrow layouts render cleanly for both signed and unsigned states
    for width, height, signed_badge, unsigned_badge in (
        (VERIFY_FULL_W, VERIFY_FULL_H, "ECDSA VERIFIED", "SHA-256 VERIFIED"),
        (100, 28, "ECDSA VERIFIED", "SHA-256 VERIFIED"),
        (VERIFY_MIN_W, VERIFY_MIN_H, "ECDSA VERIFIED", "SHA-256 VERIFIED"),
        (60, 20, "ECDSA OK", "SHA-256 OK"),
    ):
        signed_canvas = render_verify(signed_state, width=width, height=height)
        unsigned_canvas = render_verify(unsigned_state, width=width, height=height)
        for canvas in (signed_canvas, unsigned_canvas):
            assert (canvas.width, canvas.height) == (width, height)
            _assert_cjk_pairs_intact(canvas)
            for line in canvas.text().splitlines():
                assert cv.cell_w(line) <= width

        signed_txt = signed_canvas.text()
        unsigned_txt = unsigned_canvas.text()
        assert signed_badge in signed_txt
        assert "SHA-256 · ECDSA" in signed_txt
        assert unsigned_badge in unsigned_txt
        assert "SHA-256 INTEGRITY" in unsigned_txt

    # 40-file overflow renders "+... more files" cleanly in both full and compact viewports
    many_files = tuple(
        VerifyFileItem(path=f"data/shard-{idx:03d}.parquet", size_bytes=1024 * (idx + 1), kind="file")
        for idx in range(42)
    )
    overflow_state = replace(
        signed_state,
        verified_files=42,
        files=many_files,
        stages=tuple(
            VerifyStageRow(code=f"S{i:02d}", name=f"stage_{i}", count_label="2", duration="0.2s")
            for i in range(6)
        ),
    )
    for width, height in ((VERIFY_FULL_W, VERIFY_FULL_H), (100, 28)):
        overflow_txt = render_verify(overflow_state, width=width, height=height).text()
        assert re.search(r"\+\d+ more files", overflow_txt) is not None

    # Progressive reveal_u gates proof, corpus, crest, and models monotonically
    r0 = render_verify(replace(signed_state, reveal_u=0.0), width=VERIFY_FULL_W, height=VERIFY_FULL_H).text()
    r5 = render_verify(replace(signed_state, reveal_u=0.5), width=VERIFY_FULL_W, height=VERIFY_FULL_H).text()
    r1 = render_verify(replace(signed_state, reveal_u=1.0), width=VERIFY_FULL_W, height=VERIFY_FULL_H).text()

    assert "manifest.json validated" not in r0
    assert "READY FOR TRAINING" not in r0
    assert "manifest.json validated" in r5
    assert "CORPUS BREAKDOWN" in r5
    assert "READY FOR TRAINING" not in r5
    assert "READY FOR TRAINING" in r1
    assert "MODELS" in r1


@pytest.mark.parametrize(
    ("width", "height"),
    [(VERIFY_FULL_W, VERIFY_FULL_H), (100, 28), (VERIFY_MIN_W, VERIFY_MIN_H)],
    ids=["full-160x45", "compact-100x28", "min-80x24"],
)
def test_provenance_seal_cascade_plan_endpoints_and_midflight(width: int, height: int) -> None:
    assert pytest.approx(1.25) == PROVENANCE_SEAL_DURATION

    raw_show = render_show(
        _sample_show_snapshot(),
        at=None,
        options=RenderOptions(width=width, height=height),
    )
    if (raw_show.width, raw_show.height) == (width, height):
        show_canvas = raw_show
    else:
        show_canvas = cv.DeckCanvas(width, height, fill_bg=pal.BG)
        for row in range(min(height, raw_show.height)):
            src_base = row * raw_show.width
            dst_base = row * width
            span = min(width, raw_show.width)
            show_canvas.ch[dst_base : dst_base + span] = raw_show.ch[src_base : src_base + span]
            show_canvas.fg[dst_base : dst_base + span] = raw_show.fg[src_base : src_base + span]
            show_canvas.bg[dst_base : dst_base + span] = raw_show.bg[src_base : src_base + span]
            show_canvas.bold[dst_base : dst_base + span] = raw_show.bold[src_base : src_base + span]
            show_canvas.wide_lead[dst_base : dst_base + span] = raw_show.wide_lead[src_base : src_base + span]
            show_canvas.wide_trail[dst_base : dst_base + span] = raw_show.wide_trail[
                src_base : src_base + span
            ]
    verify_state = VerifyState(
        workspace_label="demo-ws",
        profile="public",
        export_dir="exports/public/abcdef0123456789",
        export_id="abcdef0123456789" * 4,
        signed_by="162c4f08af9868b9" * 4,
        verified_files=5,
        total_bytes=16_384,
        signature_bytes=256,
        documents=2,
        works=2,
        chars=6400,
        rows_total=6,
        rows_by_split={"train": 6},
        languages={"en": 4000, "ko": 2400},
        files=(
            VerifyFileItem("manifest.json", 512, "file"),
            VerifyFileItem("model.sig", 256, "sig"),
            VerifyFileItem("data/", 8192, "dir"),
            VerifyFileItem("data/train-00000.parquet", 8192, "file"),
        ),
    )
    verify_canvas = render_verify(verify_state, width=width, height=height)
    plan = provenance_seal_cascade_plan(width, height)
    assert plan.duration == pytest.approx(PROVENANCE_SEAL_DURATION)

    at_start = run_transition(show_canvas, verify_canvas, 0.0, plan)
    assert at_start.ch == show_canvas.ch
    assert at_start.fg == show_canvas.fg
    assert at_start.bg == show_canvas.bg
    assert at_start.bold == show_canvas.bold

    at_end = run_transition(show_canvas, verify_canvas, 1.0, plan)
    assert at_end.ch == verify_canvas.ch
    assert at_end.fg == verify_canvas.fg
    assert at_end.bg == verify_canvas.bg
    assert at_end.bold == verify_canvas.bold

    # Mid-flight frames draw bulkhead seam + diamond nodes and seal crest without corrupting CJK
    mid_frames = {p: run_transition(show_canvas, verify_canvas, p, plan) for p in (0.35, 0.55, 0.72)}
    for p, frame in mid_frames.items():
        assert (frame.width, frame.height) == (width, height)
        _assert_cjk_pairs_intact(frame)
        assert frame.ch != show_canvas.ch, f"expected motion away from show_canvas at p={p}"
        assert frame.ch != verify_canvas.ch, f"expected mid-flight composition at p={p}"

    assert "◈" in mid_frames[0.35].ch
    assert any(ch in ("┃", "│") for ch in mid_frames[0.35].ch)
    assert "◈" in mid_frames[0.55].ch
    assert "SHA-256" in mid_frames[0.55].text()


def test_cli_verify_plain_deck_still_signed_unsigned_and_tampered(
    curated_ws: tuple[Workspace, Path],
) -> None:
    ws, _ = curated_ws
    signed_res = ws.export("public")
    unsigned_res = ws.export("unsigned")

    # Non-TTY default uses classic plain text
    default_res = _CLI.invoke(app, ["-w", str(ws.root), "verify", str(signed_res.path)])
    assert default_res.exit_code == 0, default_res.output
    plain_default = unstyle(default_res.output)
    assert "verified" in plain_default
    assert "VERIFY & AUDIT" not in plain_default

    # Explicit --plain flag
    plain_res = _CLI.invoke(app, ["-w", str(ws.root), "verify", str(signed_res.path), "--plain"])
    assert plain_res.exit_code == 0, plain_res.output
    assert "verified" in unstyle(plain_res.output)

    # --deck --still on signed export
    signed_deck = _CLI.invoke(app, ["-w", str(ws.root), "verify", str(signed_res.path), "--deck", "--still"])
    assert signed_deck.exit_code == 0, signed_deck.output
    signed_out = unstyle(signed_deck.output)
    assert "VERIFY & AUDIT" in signed_out
    assert "ECDSA VERIFIED" in signed_out

    # --deck --still on unsigned export
    unsigned_deck = _CLI.invoke(
        app, ["-w", str(ws.root), "verify", str(unsigned_res.path), "--deck", "--still"]
    )
    assert unsigned_deck.exit_code == 0, unsigned_deck.output
    unsigned_out = unstyle(unsigned_deck.output)
    assert "VERIFY & AUDIT" in unsigned_out
    assert "SHA-256 VERIFIED" in unsigned_out

    # Tampered export exits 1 under --deck --still
    (signed_res.path / "README.md").write_text("tampered!", encoding="utf-8")
    tampered = _CLI.invoke(app, ["-w", str(ws.root), "verify", str(signed_res.path), "--deck", "--still"])
    assert tampered.exit_code == 1


def test_verify_still_and_play_verify_still_emit_clean_ansi() -> None:
    base_state = VerifyState(
        workspace_label="ansi-demo",
        profile="public",
        export_dir="exports/public/0123456789abcdef",
        export_id="0123456789abcdef" * 4,
        signed_by="fedcba9876543210" * 4,
        verified_files=3,
        total_bytes=4096,
        signature_bytes=128,
        documents=1,
        works=1,
        chars=2048,
        rows_total=2,
        rows_by_split={"train": 2},
        languages={"en": 2048},
    )

    for signed_by, expected_badge in ((base_state.signed_by, "ECDSA VERIFIED"), (None, "SHA-256 VERIFIED")):
        state = replace(base_state, signed_by=signed_by, signature_bytes=128 if signed_by else 0)

        buf_still = io.StringIO()
        console_still = Console(
            file=buf_still, force_terminal=True, color_system="truecolor", width=160, height=45
        )
        verify_still(state, console_still)
        raw_still = buf_still.getvalue()
        assert "\x1b[" in raw_still
        plain_still = _ANSI_ALL.sub("", raw_still)
        assert "VERIFY & AUDIT" in plain_still
        assert expected_badge in plain_still

        buf_play = io.StringIO()
        console_play = Console(
            file=buf_play, force_terminal=True, color_system="truecolor", width=160, height=45
        )
        play_verify(VerifyRequest(state=state, console=console_play, still=True))
        raw_play = buf_play.getvalue()
        assert "\x1b[" in raw_play
        plain_play = _ANSI_ALL.sub("", raw_play)
        assert "VERIFY & AUDIT" in plain_play
        assert expected_badge in plain_play


def test_browse_verify_key_handling_quit_back_and_show(monkeypatch: pytest.MonkeyPatch) -> None:
    state = VerifyState(
        workspace_label="keys-demo",
        profile="public",
        export_dir="exports/public/abcdef0123456789",
        export_id="abcdef0123456789" * 4,
        signed_by="162c4f08af9868b9" * 4,
        verified_files=4,
        total_bytes=8192,
        signature_bytes=256,
        documents=2,
        works=2,
        chars=4096,
        rows_total=4,
        rows_by_split={"train": 4},
        languages={"en": 4096},
    )

    @contextmanager
    def _fake_signals() -> Generator[list[int]]:
        yield []

    @contextmanager
    def _fake_cbreak(_fd: int) -> Generator[None]:
        yield

    def _always_tty(*_args: object, **_kwargs: object) -> bool:
        return True

    def _never_tty(*_args: object, **_kwargs: object) -> bool:
        return False

    def _fixed_viewport(*_args: object, **_kwargs: object) -> tuple[int, int]:
        return (160, 45)

    monkeypatch.setattr(deck_terminal, "_keys_fd", lambda: 0)
    monkeypatch.setattr(deck_terminal, "PROVENANCE_SEAL_DURATION", 0.0)
    monkeypatch.setattr(tty_io, "is_foreground_tty", _always_tty)
    monkeypatch.setattr(tty_io, "held_signals", _fake_signals)
    monkeypatch.setattr(tty_io, "cbreak_keys", _fake_cbreak)
    monkeypatch.setattr(deck_terminal, "viewport_size", _fixed_viewport)

    def _drive(
        keys: list[str | None],
        *,
        allow_back: bool = False,
        allow_show: bool = False,
    ) -> tuple[Literal["quit", "back", "show"], str]:
        queued = iter(keys)

        def _fake_read_key(_fd: int, **_kwargs: object) -> str | None:
            return next(queued, "q")

        monkeypatch.setattr(deck_terminal, "_read_key", _fake_read_key)
        buf = io.StringIO()
        console = Console(file=buf, force_terminal=True, color_system="truecolor", width=160, height=45)
        outcome = browse_verify(
            state,
            console,
            env={"TERM": "xterm-256color"},
            alt_screen=True,
            allow_back=allow_back,
            allow_show=allow_show,
        )
        return outcome, _ANSI_ALL.sub("", buf.getvalue())

    out_quit, plain_quit = _drive([None, "q"], allow_back=True, allow_show=True)
    assert out_quit == "quit"
    assert "VERIFY & AUDIT" in plain_quit
    assert "ECDSA VERIFIED" in plain_quit

    out_back, plain_back = _drive(["b"], allow_back=True, allow_show=False)
    assert out_back == "back"
    assert "deck" in plain_back

    out_show, plain_show = _drive(["i"], allow_back=False, allow_show=True)
    assert out_show == "show"
    assert "show" in plain_show

    # Disabled navigation keys are ignored until a valid exit key arrives
    out_ignored, _ = _drive(["b", "i", "q"], allow_back=False, allow_show=False)
    assert out_ignored == "quit"

    # Non-TTY fallback with alt_screen=False renders settled console and exits cleanly
    monkeypatch.setattr(tty_io, "is_foreground_tty", _never_tty)
    buf_fallback = io.StringIO()
    fallback_console = Console(
        file=buf_fallback, force_terminal=True, color_system="truecolor", width=160, height=45
    )
    assert browse_verify(state, fallback_console, alt_screen=False) == "quit"
    assert "VERIFY & AUDIT" in _ANSI_ALL.sub("", buf_fallback.getvalue())


def test_provenance_seal_cassette_source_retracts_cassette_bays() -> None:
    from chaos_to_model.cli.deck.cassette_model import build_cassette_layout  # noqa: PLC0415

    cas_layout = build_cassette_layout(160, 45)
    plan_cas = provenance_seal_cascade_plan(160, 45, source="cassette")
    plan_show = provenance_seal_cascade_plan(160, 45, source="show")

    assert plan_cas.verify_source == "cassette"
    assert plan_show.verify_source == "show"
    retract_rects = {r.rect for r in plan_cas.retracts}
    assert cas_layout.manifest in retract_rects
    assert cas_layout.deck in retract_rects
    assert cas_layout.live_page in retract_rects
    assert retract_rects != {r.rect for r in plan_show.retracts}

    # Narrower than CASSETTE_MIN_W falls back cleanly to Show retracts
    narrow_plan = provenance_seal_cascade_plan(100, 28, source="cassette")
    assert narrow_plan.verify_source == "show"

    old_canvas = cv.DeckCanvas(160, 45, fill_bg=pal.BG)
    old_canvas.put(10, 10, "DECK", pal.CYAN, pal.BG, bold=True)
    verify_state = VerifyState(
        workspace_label="demo-ws",
        profile="public",
        export_dir="exports/public/abcdef0123456789",
        export_id="abcdef0123456789" * 4,
        signed_by="162c4f08af9868b9" * 4,
        verified_files=3,
        total_bytes=4096,
        signature_bytes=256,
        documents=1,
        works=1,
        chars=2048,
        rows_total=2,
        rows_by_split={"train": 2},
        languages={"en": 2048},
    )
    new_canvas = render_verify(verify_state, width=160, height=45)
    assert run_transition(old_canvas, new_canvas, 0.0, plan_cas).ch == old_canvas.ch
    assert run_transition(old_canvas, new_canvas, 1.0, plan_cas).ch == new_canvas.ch
    mid = run_transition(old_canvas, new_canvas, 0.55, plan_cas)
    assert "◈" in mid.ch
    assert "SHA-256" in mid.text()


def test_cli_verify_deck_works_standalone_outside_workspace(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ws_root = tmp_path / "ws"
    Workspace.init(ws_root)
    key = tmp_path / "keys" / "signing-key.pem"
    cfg = ws_root / "c2m.toml"
    cfg.write_text(
        cfg.read_text(encoding="utf-8").replace(
            'key = "~/.config/chaos-to-model/signing-key.pem"',
            f'key = "{key}"',
        ),
        encoding="utf-8",
    )
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "article.txt").write_text(
        "Standalone verify corpus body with enough clear prose to pass length checks. " * 20,
        encoding="utf-8",
    )
    ws = Workspace.open(ws_root, sandbox=False)
    generate_signing_key(ws.config.signing)
    assert ws.ingest([docs]).exit_code == 0
    assert ws.run().exit_code == 0
    exported = ws.export("quick")

    outside = tmp_path / "outside"
    outside.mkdir()
    monkeypatch.chdir(outside)
    cli_runner = CliRunner()
    res = cli_runner.invoke(
        app,
        ["verify", str(exported.path), "--public-key", str(public_key_path(key)), "--deck", "--still"],
    )
    assert res.exit_code == 0, res.output
    plain = _ANSI_ALL.sub("", res.output)
    assert "VERIFY & AUDIT" in plain
    assert exported.path.name in plain
