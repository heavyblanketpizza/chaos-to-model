"""Behavioral tests for the Four-Act Signal Deck Cassette TUI, transitions, tracker, and CLI wiring."""

from __future__ import annotations

import dataclasses
import fcntl
import io
import logging
import os
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import pytest
from rich.cells import cell_len
from rich.console import Console
from typer.testing import CliRunner

from chaos_to_model.adapters.page_image import PageImage, png_of
from chaos_to_model.cli import _tty as tty_io
from chaos_to_model.cli import render
from chaos_to_model.cli.app import app
from chaos_to_model.cli.deck import (
    CASSETTE_FULL_H,
    CASSETTE_FULL_W,
    CASSETTE_MIN_H,
    CASSETTE_MIN_W,
    STAGE_SPECS,
    BootRuntimeInfo,
    BootScreenState,
    CassetteDoc,
    CassetteLevels,
    CassetteLivePage,
    CassetteStage,
    CassetteState,
    CassetteTickerEntry,
    CassetteTracker,
    ReelStyle,
    RenderOptions,
    TransportMode,
    VerifyState,
    build_cassette_layout,
    can_cassette_deck,
    can_live_deck,
    cassette_progress,
    cassette_to_show_plan,
    deck_mode,
    default_boot_checks,
    opening_to_cassette_plan,
    reel_style,
    render_cassette,
    render_opening_boot,
    render_show,
    run_transition,
)
from chaos_to_model.cli.deck import canvas as cv
from chaos_to_model.cli.deck import palette as pal
from chaos_to_model.cli.deck import session as deck_session
from chaos_to_model.cli.deck import telemetry as deck_telemetry
from chaos_to_model.cli.deck import terminal as deck_terminal
from chaos_to_model.cli.deck.live_scene import LiveDeckState, LiveStageState, render_live
from chaos_to_model.cli.deck.session import BrowseRequest as SessionBrowseRequest
from chaos_to_model.cli.deck.session import CassetteSession, SessionConfig
from chaos_to_model.cli.deck.telemetry import FLIP_DURATION, MAX_TICKER_ENTRIES
from chaos_to_model.cli.opening import scene as opening_scene
from chaos_to_model.core.lineage import Lineage
from chaos_to_model.inspection.deck import (
    DeckCheck,
    DeckElement,
    DeckHop,
    DeckJudge,
    DeckSnapshot,
    DeckTextProof,
    DeckVisualProof,
)
from chaos_to_model.make import MakeReport
from chaos_to_model.pipeline.events import StageEvent, StageEventSink
from chaos_to_model.pipeline.runner import RunReport, StageReport
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import (
    Annotations,
    AssetRole,
    AssetRow,
    BBox,
    Check,
    ContextRow,
    DocumentRow,
    ElementRow,
    Evidence,
    FileRow,
    HeadRow,
    JudgmentRow,
    NormBBox,
    PageFeatures,
    PageRow,
    ParseRow,
    QaPairRow,
    Triage,
    make_object,
    utcnow,
)
from chaos_to_model.store.tables import TableStore
from chaos_to_model.workspace import Status, Workspace

_ANSI_ALL = re.compile(r"\x1b\[[?0-9;]*[A-Za-z]|\x1b_G[^\x1b]*\x1b\\|\x1b\]1337;[^\x07]*\x07")
_FORBIDDEN_EMOJI_ICONS = ("⏸", "⏺", "⚡")
_DOC_SHA = "a" * 64
_PRODUCER = "f" * 64
_CLI = CliRunner()


def _same_pgrp(_fd: int) -> int:
    return os.getpgrp()


def _assert_cjk_pairs_intact(canvas: cv.DeckCanvas) -> None:
    width, height = canvas.width, canvas.height
    for row in range(height):
        base = row * width
        for col in range(width):
            idx = base + col
            if canvas.wide_lead[idx]:
                assert col + 1 < width, f"wide_lead at right edge row={row} col={col}"
                assert canvas.wide_trail[idx + 1], f"orphaned wide_lead at row={row} col={col}"
            if canvas.wide_trail[idx]:
                assert col > 0, f"wide_trail at left edge row={row} col={col}"
                assert canvas.wide_lead[idx - 1], f"orphaned wide_trail at row={row} col={col}"


def _sample_snapshot(
    *,
    row_id: str = "d4205a8b66662830",
    filename: str = "raw/한국어_현장보고서_2026.pdf",
    page_no: int = 3,
    can_render_page: bool = True,
) -> DeckSnapshot:
    return DeckSnapshot(
        table="qa_pairs",
        row_id=row_id,
        row_full=row_id + "0" * 48,
        doc_sha256=_DOC_SHA,
        filename=filename,
        short_file=Path(filename).name,
        media_type="pdf",
        recipe="cross_modal_bridge",
        language="ko",
        language_confidence=0.98,
        signed=True,
        signer="c2m-test",
        question="그림 1에서 산악 개구리는 어디에서 발견됩니까?",
        answer="해발 1200m 이상 산악 계곡에서 발견됩니다.",
        key_summary="1200m 산악 계곡",
        generator_model="stub/gen",
        proof_mode="dual",
        visual_proof=DeckVisualProof(
            ref="#/pictures/1",
            asset_sha256="b" * 64,
            size_str="320x240",
            box_str="[60,80,240,220]",
            norm_str="0.12,0.11..0.48,0.31",
            caption="그림 1. 산악 개구리",
            y_frac=0.2,
        ),
        text_proof=DeckTextProof(
            ref="#/texts/2",
            quote="해발 1200m 이상 산악 계곡에서 발견됩니다.",
            span_str="0..24",
            box_str="[60,260,420,310]",
            precision="element",
            y_frac=0.5,
        ),
        checks=(
            DeckCheck("finished", passed=True),
            DeckCheck("evidence", passed=True),
        ),
        judge=DeckJudge(
            model="stub/judge",
            verdict="PASS",
            passed_votes=3,
            total_votes=3,
            detail="Grounded in figure and quote.",
            judged=True,
        ),
        hops=(
            DeckHop("INGEST", "doc", filename, "c2m", highlight=False),
            DeckHop("PARSE", "page", f"p.{page_no}", "docling", highlight=False),
            DeckHop("EXTRACT", "el", "#/pictures/1", "docling", highlight=True),
            DeckHop("SYNTH", "qa", row_id, "stub/gen", highlight=False),
            DeckHop("JUDGE", "ok", "3/3", "stub/judge", highlight=False),
        ),
        breadcrumb=f"doc > p.{page_no} > qa",
        page_no=page_no,
        total_pages=24,
        printed_page=str(page_no),
        subject_heading="현장 조사 결과",
        width_pt=500.0,
        height_pt=700.0,
        route_short="STD",
        page_engine="docling",
        elements=(
            DeckElement("#/pictures/1", "picture", "그림 1", 60.0, 80.0, 240.0, 220.0, active=True, tag="P1"),
            DeckElement("#/texts/2", "text", "산악 계곡", 60.0, 260.0, 420.0, 310.0),
        ),
        stage_index=16,
        can_render_page=can_render_page,
    )


def _sample_cassette_state(
    *,
    mode: TransportMode = "play",
    reel: ReelStyle = "braille",
    inline_images: bool = False,
    elapsed_s: float = 125.0,
    can_render_png: bool = True,
) -> CassetteState:
    side: Literal["A", "B"] = "B" if mode == "rec" else "A"
    flip_progress = 0.45 if mode == "flip" else 0.0
    stages = tuple(
        CassetteStage(
            index=idx,
            code=code,
            name=name,
            side=st_side,
            done=12 if idx < 5 else (4 if idx == 5 else 0),
            total=12,
            cached=2 if idx < 5 else 0,
            failed=1 if (mode == "error" and idx == 5) else 0,
            duration_s=1.4 if idx < 5 else 0.0,
            status=(
                "done"
                if idx < 5
                else ("failed" if (mode == "error" and idx == 5) else ("active" if idx == 5 else "pending"))
            ),
        )
        for idx, (code, name, st_side) in enumerate(STAGE_SPECS)
    )
    snap = _sample_snapshot(can_render_page=can_render_png)
    live_page = CassetteLivePage(
        doc_name="한국어_현장보고서_2026.pdf",
        page_no=3,
        total_pages=24,
        width_pt=500.0,
        height_pt=700.0,
        lang="ko",
        sha_short=_DOC_SHA[:8],
        elements=snap.elements,
        active_ids=("#/pictures/1",),
        element_summary=(("picture", 1), ("text", 4), ("table", 1)),
        lock_label="2 PROOFS",
        can_render_png=can_render_png,
        snapshot=snap,
    )
    return CassetteState(
        command="c2m make --profile research",
        profile="research",
        workspace_label="field_corpus",
        read_model="docling",
        gen_model="qwen3-8b",
        judge_model="qwen3-14b",
        mode=mode,
        side=side,
        flip_progress=flip_progress,
        active_stage_idx=14 if side == "B" else 5,
        active_stage_name="synthesize" if side == "B" else "extract",
        active_done=4,
        active_total=12,
        active_doc="한국어_현장보고서_2026.pdf",
        started_at=1000.0,
        now=1000.0 + elapsed_s,
        recent_rate=3.6,
        total_updates=42,
        wind_frac=0.45,
        docs=(
            CassetteDoc("한국어_현장보고서_2026.pdf", 24, "pdf", "ko", "active"),
            CassetteDoc("日本語マニュアル.pdf", 18, "pdf", "ja", "done"),
            CassetteDoc("field_atlas.pdf", 40, "pdf", "en", "pending"),
        ),
        stages=stages,
        levels=CassetteLevels(
            pages=42,
            screens=40,
            blocks=210,
            elements=640,
            pairs=88,
            accepted=79,
        ),
        live_page=live_page,
        ticker=(
            CassetteTickerEntry("12:00:01", "ING", "한국어_현장보고서_2026.pdf indexed", "ok"),
            CassetteTickerEntry("12:01:12", "EXT", "p.003 extracted 6 elements", "info"),
        ),
        status_detail="extract · 4/12 · 한국어_현장보고서_2026.pdf",
        inline_images=inline_images,
        reel_style=reel,
        can_show_rows=mode == "done",
        export_id="exp-2026-01" if mode == "done" else "",
    )


def _seed_workspace(root: Path) -> tuple[Workspace, QaPairRow]:
    ws = Workspace.init(root)
    tables = TableStore(root)
    objects = ObjectStore(root)

    png_bytes = png_of(
        PageImage(
            width=16, height=12, rgb=bytes([40, 120, 200] * 192), page_width=16.0, page_height=12.0, dpi=72.0
        )
    )
    asset_sha = objects.put_bytes(png_bytes)
    lineage = Lineage(sources=(), steps=())

    parse_row = make_object(
        ParseRow,
        producer=_PRODUCER,
        lineage=lineage,
        doc_sha256=_DOC_SHA,
        route="standard",
        reader="base",
        page_range=None,
        status="success",
        errors=(),
        docling_json="{}",
        page_summaries=(),
        duration_s=0.1,
    )
    doc_row = make_object(
        DocumentRow,
        producer=_PRODUCER,
        lineage=lineage,
        doc_sha256=_DOC_SHA,
        media_type="pdf",
        size=2048,
        triage=Triage(verdict="accepted", reason=None, detail=None),
        page_count=10,
        pdf_permissions=None,
    )
    file_row = make_object(
        FileRow,
        producer=_PRODUCER,
        lineage=lineage,
        path="raw/한국어_가이드.pdf",
        size=2048,
        mtime_ns="1",
        doc_sha256=_DOC_SHA,
        edition_sha256=None,
    )
    page_row = make_object(
        PageRow,
        producer=_PRODUCER,
        lineage=lineage,
        doc_sha256=_DOC_SHA,
        page_no=3,
        width_pt=500.0,
        height_pt=700.0,
        rotation=0,
        features=PageFeatures(
            char_count=120,
            text_area_ratio=0.4,
            image_area_ratio=0.3,
            image_count=1,
            replacement_char_ratio=0.0,
            script_hist=(),
            invisible_chars=0,
            offpage_chars=0,
            tiny_font_chars=0,
        ),
        flags=(),
        route="standard",
        route_reason="born-digital",
    )
    el_pic = make_object(
        ElementRow,
        producer=_PRODUCER,
        lineage=lineage,
        parse_id=parse_row.id,
        doc_sha256=_DOC_SHA,
        page_no=3,
        seq=1,
        self_ref="#/pictures/1",
        parent_ref=None,
        label="picture",
        content_layer="body",
        text="Figure 1. Alpine frog",
        level=None,
        html=None,
        latex=None,
        bbox=BBox(l=60.0, t=80.0, r=240.0, b=220.0),
        bbox_precision="element",
        char_span=None,
        picture_ref=None,
    )
    el_txt = make_object(
        ElementRow,
        producer=_PRODUCER,
        lineage=lineage,
        parse_id=parse_row.id,
        doc_sha256=_DOC_SHA,
        page_no=3,
        seq=2,
        self_ref="#/texts/2",
        parent_ref=None,
        label="text",
        content_layer="body",
        text="Found above 1200 meters in mountain streams.",
        level=None,
        html=None,
        latex=None,
        bbox=BBox(l=60.0, t=260.0, r=420.0, b=310.0),
        bbox_precision="element",
        char_span=(0, 44),
        picture_ref=None,
    )
    asset_row = make_object(
        AssetRow,
        producer=_PRODUCER,
        lineage=lineage,
        doc_sha256=_DOC_SHA,
        parse_id=parse_row.id,
        anchor="#/pictures/1",
        role=AssetRole.FIGURE,
        asset_sha256=asset_sha,
        parent_page_sha256=None,
        mime_type="image/png",
        width=16,
        height=12,
        byte_size=len(png_bytes),
        page_no=3,
        raw_bbox=NormBBox(l=0.12, t=0.11, r=0.48, b=0.31),
        crop_bbox=NormBBox(l=0.12, t=0.11, r=0.48, b=0.31),
        page_width_pt=500.0,
        page_height_pt=700.0,
        render_dpi=72,
        caption_text="Figure 1. Alpine frog",
        citing_element_refs=("#/texts/2",),
        structured_html=None,
        structured_latex=None,
        structured_table_md=None,
        svg_source=None,
        phash64="0" * 16,
        entropy=4.0,
        blur_variance=100.0,
        aspect_ratio=1.33,
        c2pa_mining_policy="allowed",
        effective_rights="allowed",
    )
    ctx_row = make_object(
        ContextRow,
        producer=_PRODUCER,
        lineage=lineage,
        doc_sha256=_DOC_SHA,
        profile="research",
        policy="default",
        composition=_PRODUCER,
        annotations=Annotations(language=_PRODUCER, pii=_PRODUCER, quality=_PRODUCER),
        context_no=1,
        text="Found above 1200 meters in mountain streams.",
        text_sha256="c" * 64,
        chars=44,
        language="en",
        block_ids=(),
        block_starts=(),
        pages=(3,),
        redactions=0,
        asset_ids=(asset_sha,),
    )
    pair_row = make_object(
        QaPairRow,
        producer=_PRODUCER,
        lineage=lineage,
        recipe="cross_modal_bridge",
        context_id=ctx_row.id,
        doc_sha256=_DOC_SHA,
        sample=0,
        facets=(),
        question="Where is the pictured frog found?",
        answer="It is found above 1200 meters in mountain streams.",
        short_answer="above 1200 meters",
        evidence=(Evidence(quote="above 1200 meters in mountain streams", start=6, end=43),),
        language="en",
        generator_model="stub/gen",
        revision="r1",
        prompt_id="p1",
        seed=7,
        generation_id="g1",
        finish_reason="stop",
        checks=(Check(name="finished", passed=True, detail=None),),
        accepted=True,
    )
    jdg_row = make_object(
        JudgmentRow,
        producer=_PRODUCER,
        lineage=lineage,
        pair_id=pair_row.id,
        doc_sha256=_DOC_SHA,
        judge="stub/judge@rev",
        judge_id="jid1",
        verdict=Check(name="supported", passed=True, detail="Matches quote."),
        generation_id="jg1",
        votes=(Check(name="supported", passed=True, detail="ok"),),
    )

    tables.insert_if_absent("documents", [doc_row])
    tables.insert_if_absent("files", [file_row])
    tables.insert_if_absent("pages", [page_row])
    tables.insert_if_absent("parses", [parse_row])
    tables.insert_if_absent("elements", [el_pic, el_txt])
    tables.insert_if_absent("assets", [asset_row])
    tables.insert_if_absent("contexts", [ctx_row])
    tables.insert_if_absent("qa_pairs", [pair_row])
    tables.insert_if_absent("judgments", [jdg_row])
    now = utcnow()
    tables.upsert_heads(
        [
            HeadRow(entity="document", key=_DOC_SHA, producer=_PRODUCER, run_id="r1", updated_at=now),
            HeadRow(entity="pages", key=_DOC_SHA, producer=_PRODUCER, run_id="r1", updated_at=now),
            HeadRow(entity="parse", key=_DOC_SHA, producer=_PRODUCER, run_id="r1", updated_at=now),
            HeadRow(entity="elements", key=parse_row.id, producer=_PRODUCER, run_id="r1", updated_at=now),
            HeadRow(entity="asset", key=_DOC_SHA, producer=_PRODUCER, run_id="r1", updated_at=now),
            HeadRow(entity="composition", key=_DOC_SHA, producer=_PRODUCER, run_id="r1", updated_at=now),
            HeadRow(entity="language", key=_DOC_SHA, producer=_PRODUCER, run_id="r1", updated_at=now),
            HeadRow(entity="pii", key=_DOC_SHA, producer=_PRODUCER, run_id="r1", updated_at=now),
            HeadRow(entity="quality", key=_DOC_SHA, producer=_PRODUCER, run_id="r1", updated_at=now),
            HeadRow(
                entity="contexts",
                key=f"{ctx_row.profile}:{_DOC_SHA}",
                producer=_PRODUCER,
                run_id="r1",
                updated_at=now,
            ),
            HeadRow(
                entity="synthesis",
                key=f"{pair_row.recipe}:{ctx_row.id}",
                producer=_PRODUCER,
                run_id="r1",
                updated_at=now,
            ),
            HeadRow(entity="judgment", key=pair_row.id, producer=_PRODUCER, run_id="r1", updated_at=now),
        ]
    )
    return ws, pair_row


def _watch_pty(master: int, received: bytearray, done: threading.Event) -> None:
    while True:
        was_done = done.is_set()
        if select.select([master], [], [], 0.02)[0]:
            try:
                chunk = os.read(master, 65536)
            except OSError:
                return
            if not chunk:
                return
            received.extend(chunk)
        elif was_done:
            return


def _feed_pty(master: int, feed: bytes, delay: float) -> None:
    time.sleep(delay)
    for byte in feed:
        os.write(master, bytes([byte]))
        time.sleep(0.04)


def _run_in_pty(
    width: int,
    height: int,
    action: Callable[[Console, int, int], None],
    *,
    feed: bytes = b"",
    feed_delay: float = 0.08,
) -> str:
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", height, width, 0, 0))
    received = bytearray()
    done = threading.Event()
    watcher = threading.Thread(target=_watch_pty, args=(master, received, done))
    watcher.start()
    writer = threading.Thread(target=_feed_pty, args=(master, feed, feed_delay)) if feed else None
    if writer is not None:
        writer.start()

    try:
        with os.fdopen(os.dup(slave), "w", encoding="utf-8") as stream:
            console = Console(
                file=stream, width=width, height=height, force_terminal=True, soft_wrap=True, emoji=False
            )
            action(console, master, slave)
            stream.flush()
    finally:
        if writer is not None:
            writer.join(timeout=5)
        os.close(slave)
        done.set()
        watcher.join(timeout=5)
        os.close(master)
    return received.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# 1. render_cassette coverage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode",
    ["standby", "play", "rec", "flip", "rew", "stopping", "done", "error"],
)
@pytest.mark.parametrize(
    ("width", "height"),
    [(CASSETTE_MIN_W, CASSETTE_MIN_H), (CASSETTE_FULL_W, CASSETTE_FULL_H)],
    ids=["min-140x40", "full-160x45"],
)
def test_render_cassette_all_modes_viewports_and_cjk_safety(
    mode: TransportMode,
    width: int,
    height: int,
) -> None:
    state = _sample_cassette_state(mode=mode)

    canvas = render_cassette(state, width=width, height=height)
    assert canvas.width == width
    assert canvas.height == height
    _assert_cjk_pairs_intact(canvas)

    text = canvas.text()
    lines = text.splitlines()
    assert len(lines) == height
    for line in lines:
        assert cv.cell_w(line) <= width

    for forbidden in _FORBIDDEN_EMOJI_ICONS:
        assert forbidden not in text

    assert "PLAY" in text
    assert "HOLD" in text
    assert "REC" in text
    assert "REW" in text
    assert "EJECT" in text
    assert "한국어" in text


def test_render_cassette_reel_styles_and_inline_vs_wireframe_slots() -> None:
    braille_state = _sample_cassette_state(reel="braille", inline_images=True, can_render_png=True)
    braille_cv = render_cassette(braille_state, width=CASSETTE_FULL_W, height=CASSETTE_FULL_H)
    braille_text = braille_cv.text()
    assert any(0x2800 <= ord(ch) <= 0x28FF for ch in braille_text)
    assert any(slot.kind == "page" for slot in braille_cv.slots)

    blocks_state = _sample_cassette_state(reel="blocks", inline_images=False, can_render_png=True)
    blocks_cv = render_cassette(blocks_state, width=CASSETTE_FULL_W, height=CASSETTE_FULL_H)
    blocks_text = blocks_cv.text()
    assert not any(0x2800 <= ord(ch) <= 0x28FF for ch in blocks_text)
    assert blocks_cv.slots == []
    assert any(ch in blocks_text for ch in ("▀", "▄", "▘", "▝", "▖", "▗", "█"))


@pytest.mark.parametrize(
    ("elapsed_s", "expected_header", "expected_lcd_tag"),
    [
        (9 * 3600 + 23 * 60 + 45, "T+ 09:23:45", "overnight"),
        (125 * 3600 + 17 * 60 + 8, "T+ 125:17", "100h+"),
    ],
    ids=["overnight-9h", "multi-day-125h"],
)
@pytest.mark.parametrize(
    ("width", "height"),
    [(CASSETTE_MIN_W, CASSETTE_MIN_H), (CASSETTE_FULL_W, CASSETTE_FULL_H)],
)
def test_render_cassette_overnight_and_100h_clocks_never_overflow(
    elapsed_s: float,
    expected_header: str,
    expected_lcd_tag: str,
    width: int,
    height: int,
) -> None:
    state = _sample_cassette_state(elapsed_s=elapsed_s)
    canvas = render_cassette(state, width=width, height=height)
    assert canvas.width == width
    assert canvas.height == height
    _assert_cjk_pairs_intact(canvas)
    text = canvas.text()
    lines = text.splitlines()
    for line in lines:
        assert cv.cell_w(line) <= width
    assert expected_header in lines[0]
    assert expected_lcd_tag in text


def _canvas_region_text(canvas: cv.DeckCanvas, rect: tuple[int, int, int, int]) -> str:
    rx, ry, rw, rh = rect
    return "\n".join(
        "".join(canvas.ch[row * canvas.width + col] for col in range(rx, rx + rw))
        for row in range(ry, ry + rh)
    )


def _measure_deck_shell_width(canvas: cv.DeckCanvas, layout: Any) -> int:
    dx, _, dw, _ = layout.deck
    _, sy, _, sh = layout.shell
    min_c, max_c = canvas.width, -1
    for row in range(sy + 1, sy + sh - 1):
        base = row * canvas.width
        for col in range(dx + 1, dx + dw - 1):
            idx = base + col
            if canvas.bg[idx] != pal.PANEL or canvas.ch[idx] != " ":
                min_c = min(min_c, col)
                max_c = max(max_c, col)
    return 0 if max_c < min_c else (max_c - min_c + 1)


@pytest.mark.parametrize("reel", ["braille", "blocks"])
def test_render_cassette_3d_flip_monotonic_width_and_dark_molded_spine(reel: ReelStyle) -> None:
    layout = build_cassette_layout(CASSETTE_FULL_W, CASSETTE_FULL_H)
    base = dataclasses.replace(_sample_cassette_state(mode="flip", reel=reel), side="A", wind_frac=0.94)

    first_half_w: list[int] = []
    for step in range(21):
        canvas = render_cassette(
            dataclasses.replace(base, flip_progress=step / 40.0),
            width=CASSETTE_FULL_W,
            height=CASSETTE_FULL_H,
        )
        _assert_cjk_pairs_intact(canvas)
        if reel == "blocks":
            assert not any(0x2800 <= ord(ch) <= 0x28FF for ch in canvas.text())
        first_half_w.append(_measure_deck_shell_width(canvas, layout))

    second_half_w: list[int] = []
    for step in range(20, 41):
        canvas = render_cassette(
            dataclasses.replace(base, flip_progress=step / 40.0),
            width=CASSETTE_FULL_W,
            height=CASSETTE_FULL_H,
        )
        _assert_cjk_pairs_intact(canvas)
        second_half_w.append(_measure_deck_shell_width(canvas, layout))

    assert (first_half_w[0], first_half_w[-1]) == (74, 3)
    assert first_half_w == sorted(first_half_w, reverse=True)
    assert (second_half_w[0], second_half_w[-1]) == (3, 74)
    assert second_half_w == sorted(second_half_w)

    # Edge-on midpoint (p=0.50): 3-col dark Tokyo Night molded spine, ZERO solid-gold bullion block
    edge_cv = render_cassette(
        dataclasses.replace(base, flip_progress=0.50), width=CASSETTE_FULL_W, height=CASSETTE_FULL_H
    )
    dx, dy, dw, dh = layout.deck
    edge_deck = _canvas_region_text(edge_cv, layout.deck)
    assert "⊕" in edge_deck
    assert "CHAOS" not in edge_deck
    gold_spine_cells = sum(
        1
        for row in range(dy + 1, dy + dh - 1)
        for col in range(dx + 1, dx + dw - 1)
        if edge_cv.fg[row * edge_cv.width + col] == pal.GOLD
        or edge_cv.bg[row * edge_cv.width + col] == pal.GOLD
    )
    assert gold_spine_cells == 0


@pytest.mark.parametrize("reel", ["braille", "blocks"])
def test_render_cassette_3d_flip_oblique_labels_soft_hold_and_tuner_glide(reel: ReelStyle) -> None:
    layout = build_cassette_layout(CASSETTE_FULL_W, CASSETTE_FULL_H)
    base = dataclasses.replace(_sample_cassette_state(mode="flip", reel=reel), side="A", wind_frac=0.94)

    # Near-flat Side A (p=0.05): intact headers, RPM 0000, retracted magnetic head
    flat_cv = render_cassette(
        dataclasses.replace(base, flip_progress=0.05), width=CASSETTE_FULL_W, height=CASSETTE_FULL_H
    )
    flat_deck = _canvas_region_text(flat_cv, layout.deck)
    assert "CHAOS ▸ TO ▸ MODEL" in flat_deck
    assert "22-BAND LIVE FFT" in flat_deck
    assert "SIDE A" in flat_deck
    assert "RPM 000" in flat_deck
    sx, sy, sw, _ = layout.shell
    head_row = sy + 5 + layout.reel_l[3] + 3
    assert "━" not in [flat_cv.ch[head_row * flat_cv.width + c] for c in range(sx + 28, sx + sw - 28)]

    # Oblique turn (p=0.34 Side A -> p=0.66 Side B): clean centered pills, zero mangled text
    oblique_a = render_cassette(
        dataclasses.replace(base, flip_progress=0.34), width=CASSETTE_FULL_W, height=CASSETTE_FULL_H
    )
    oblique_b = render_cassette(
        dataclasses.replace(base, flip_progress=0.66), width=CASSETTE_FULL_W, height=CASSETTE_FULL_H
    )
    oblique_a_deck = _canvas_region_text(oblique_a, layout.deck)
    oblique_b_deck = _canvas_region_text(oblique_b, layout.deck)
    assert "SIDE A" in oblique_a_deck
    assert "SIDE B" in oblique_b_deck
    for mangled in ("HOS▸", "OEL·", "2-AD", "LIEFT", "CHAOS", "22-BAND LIVE FFT"):
        assert mangled not in oblique_a_deck
        assert mangled not in oblique_b_deck
    top_bar = "".join(oblique_a.ch[(sy + 1) * oblique_a.width + c] for c in range(sx, sx + sw))
    assert not any(ch.isalnum() for ch in top_bar)

    # Transport keys during flip: dark unfilled HOLD key with lit amber border/text/bar, NOT solid fill
    edge_cv = render_cassette(
        dataclasses.replace(base, flip_progress=0.50), width=CASSETTE_FULL_W, height=CASSETTE_FULL_H
    )
    hx, hy, _, _ = layout.transport[1]
    ex, ey, _, _ = layout.transport[4]
    assert "FLIPPING" in _canvas_region_text(edge_cv, layout.transport[1])
    assert edge_cv.bg[(hy + 1) * edge_cv.width + (hx + 1)] == pal.PANEL
    assert edge_cv.fg[hy * edge_cv.width + hx] != pal.LINE
    assert edge_cv.bg[(ey + 1) * edge_cv.width + (ex + 1)] == pal.PANEL
    assert edge_cv.fg[ey * edge_cv.width + ex] == pal.LINE

    # Smooth TUNER MHz glide between CLU (103.0 FM) and CTX (104.2 FM)
    for p, expected_mhz in ((0.0, "103.0 FM"), (0.50, "103.6 FM"), (1.0, "104.2 FM")):
        cv_p = render_cassette(
            dataclasses.replace(base, flip_progress=p), width=CASSETTE_FULL_W, height=CASSETTE_FULL_H
        )
        assert expected_mhz in _canvas_region_text(cv_p, layout.tuner)


def _classify_braille_reel_cell(ch: str, fg: int) -> str | None:
    if not (0x2800 <= ord(ch) <= 0x28FF):
        return None
    exact = {
        pal.mix(pal.BORDER, pal.DIM, 0.35): "rim",
        pal.WHITE: "tooth",
        pal.ICE: "flange",
        pal.SLATE: "collar",
        pal.mix(pal.CYAN, pal.ICE, 0.35): "pack_edge",
    }
    if fg in exact:
        return exact[fg]
    r, g, b = (fg >> 16) & 0xFF, (fg >> 8) & 0xFF, fg & 0xFF
    if b > r + 15 and g >= r:
        return "pack"
    return None


def test_render_cassette_braille_reels_pure_void_high_contrast_and_motion() -> None:
    layout = build_cassette_layout(CASSETTE_FULL_W, CASSETTE_FULL_H)
    base = dataclasses.replace(_sample_cassette_state(reel="braille", elapsed_s=18.4), wind_frac=0.28)
    cv_a = render_cassette(base, width=CASSETTE_FULL_W, height=CASSETTE_FULL_H)
    cv_b = render_cassette(
        dataclasses.replace(base, now=base.now + 0.8), width=CASSETTE_FULL_W, height=CASSETTE_FULL_H
    )

    sx, sy, sw, _ = layout.shell
    win_x, win_y, win_w, reel_h = sx + 2, sy + 5, sw - 4, layout.reel_l[3]
    fft_x, _, fft_w, _ = layout.fft_win

    counts = {"rim": 0, "pack": 0, "pack_edge": 0, "flange": 0, "tooth": 0, "collar": 0}
    hub_a: list[str] = []
    hub_b: list[str] = []
    roller_pins = 0

    for row in range(win_y, win_y + reel_h):
        for col in range(win_x, win_x + win_w):
            if fft_x <= col < fft_x + fft_w and row < win_y + reel_h - 2:
                continue
            idx = row * cv_a.width + col
            ch = cv_a.ch[idx]
            if ch == "◦":
                roller_pins += 1
            if 0x2800 <= ord(ch) <= 0x28FF:
                # Single-pass pure CAS_VOID background: zero murky cell_bg halos
                assert cv_a.bg[idx] == pal.CAS_VOID
            kind = _classify_braille_reel_cell(ch, cv_a.fg[idx])
            if kind is None:
                continue
            counts[kind] += 1
            if kind in ("flange", "tooth", "collar"):
                hub_a.append(ch)
                hub_b.append(cv_b.ch[idx])

    assert counts["pack"] + counts["pack_edge"] >= 50
    assert counts["pack_edge"] >= 16
    assert counts["flange"] >= 12
    assert counts["tooth"] >= 6
    assert counts["collar"] >= 2
    assert counts["rim"] >= 30
    assert roller_pins == 2
    assert hub_a != hub_b

    # Both center spindle holes remain clean dark CAS_VOID spaces
    for reel_cx_px in (22.0, 118.0):
        sc = win_x + round(reel_cx_px / 2.0 - 0.5)
        sr = win_y + round(18.0 / 4.0 - 0.5)
        spindle_idx = sr * cv_a.width + sc
        assert cv_a.ch[spindle_idx] == " "
        assert cv_a.bg[spindle_idx] == pal.CAS_VOID


@pytest.mark.parametrize(
    ("width", "height"),
    [(CASSETTE_MIN_W, CASSETTE_MIN_H), (CASSETTE_FULL_W, CASSETTE_FULL_H)],
    ids=["min-140x40", "full-160x45"],
)
def test_render_cassette_blocks_mode_zero_pole_rim_gap_and_crisp_tuner_ruler(
    width: int,
    height: int,
) -> None:
    layout = build_cassette_layout(width, height)
    blocks_state = dataclasses.replace(_sample_cassette_state(mode="rec", reel="blocks"), wind_frac=0.99)
    braille_state = dataclasses.replace(blocks_state, reel_style="braille")
    blocks_cv = render_cassette(blocks_state, width=width, height=height)
    braille_cv = render_cassette(braille_state, width=width, height=height)

    assert not any(0x2800 <= ord(ch) <= 0x28FF for ch in blocks_cv.text())

    # Full right reel (wind=0.99) has zero 12/6 o'clock dropout (top=BORDER, bottom=BORDER/TAPE_HI exit)
    sx, sy, sw, _ = layout.shell
    win_x, win_y, win_w, reel_h = sx + 2, sy + 5, sw - 4, layout.reel_l[3]
    right_center_col = win_x + win_w - 11
    top_pole_row = win_y
    bot_pole_row = win_y + reel_h - 2
    top_rim_hits = [
        col
        for col in range(right_center_col - 2, right_center_col + 3)
        if blocks_cv.fg[top_pole_row * width + col] == pal.BORDER
        and blocks_cv.ch[top_pole_row * width + col] != " "
    ]
    assert len(top_rim_hits) == 5, f"12 o'clock rim gap ({width}x{height})"

    bot_solid_hits = [
        col
        for col in range(right_center_col - 2, right_center_col + 4)
        if blocks_cv.fg[bot_pole_row * width + col] in (pal.BORDER, pal.TAPE_HI)
        and blocks_cv.ch[bot_pole_row * width + col] != " "
    ]
    assert len(bot_solid_hits) == 6, f"6 o'clock rim gap ({width}x{height})"
    assert blocks_cv.fg[bot_pole_row * width + right_center_col + 2] == pal.BORDER

    # TUNER ruler row: non-Braille blocks mode stays crisp (│/╷), Braille mode uses fine Braille dots
    tx, ty, _, _ = layout.tuner
    ruler_row = ty + 2
    blocks_ruler = "".join(blocks_cv.ch[ruler_row * width + c] for c in range(tx + 3, tx + 3 + 74))
    braille_ruler = "".join(braille_cv.ch[ruler_row * width + c] for c in range(tx + 3, tx + 3 + 74))
    assert "│" in blocks_ruler
    assert "╷" in blocks_ruler
    assert any(0x2800 <= ord(ch) <= 0x28FF for ch in braille_ruler)


@pytest.mark.parametrize("reel", ["braille", "blocks"])
@pytest.mark.parametrize("mode", ["play", "rec", "rew"])
def test_render_cassette_unbroken_horizontal_ribbon_under_chevrons(
    reel: ReelStyle,
    mode: TransportMode,
) -> None:
    layout = build_cassette_layout(CASSETTE_FULL_W, CASSETTE_FULL_H)
    sx, sy, sw, _ = layout.shell
    win_x, win_y, win_w, reel_h = sx + 2, sy + 5, sw - 4, layout.reel_l[3]
    chevron_row = win_y + reel_h - 2
    ribbon_row = win_y + reel_h - 1
    expected_chev = "◂◂" if mode == "rew" else "▸▸"

    base = _sample_cassette_state(mode=mode, reel=reel)
    for step in range(5):
        cv_now = render_cassette(
            dataclasses.replace(base, now=base.now + step * 0.17),
            width=CASSETTE_FULL_W,
            height=CASSETTE_FULL_H,
        )
        chev_line = "".join(cv_now.ch[chevron_row * cv_now.width + c] for c in range(win_x, win_x + win_w))
        assert expected_chev in chev_line

        ribbon_line = [cv_now.ch[ribbon_row * cv_now.width + c] for c in range(win_x + 23, win_x + 47)]
        assert " " not in ribbon_line
        assert "▸" not in ribbon_line
        assert "◂" not in ribbon_line


def test_cassette_reel_physics_monotonic_ccw_forward_cw_rewind_under_rate_jitter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [100.0]
    monkeypatch.setattr("chaos_to_model.cli.deck.telemetry.time.monotonic", lambda: clock[0])
    tracker = CassetteTracker(command="c2m make")
    tracker.on_stage_event(StageEvent(kind="stage_start", stage="parse", done=0, total=40))

    # Fluctuate recent_rate sharply during forward play: angles must decrease strictly monotonically (CCW)
    play_l: list[float] = []
    play_r: list[float] = []
    for step, burst in enumerate((8, 0, 0, 12, 0, 1)):
        for k in range(burst):
            tracker.on_stage_event(
                StageEvent(
                    kind="unit_done", stage="parse", done=step * 4 + k + 1, total=40, unit_key=f"u{step}-{k}"
                )
            )
        clock[0] += 0.25 if burst else 1.2
        snap = tracker.snapshot()
        assert snap.mode == "play"
        assert snap.angle_l is not None
        assert snap.angle_r is not None
        play_l.append(snap.angle_l)
        play_r.append(snap.angle_r)

    assert all(play_l[i + 1] < play_l[i] for i in range(len(play_l) - 1))
    assert all(play_r[i + 1] < play_r[i] for i in range(len(play_r) - 1))

    # Side B recording: angles also decrease strictly monotonically (CCW) under rate bursts
    tracker.on_stage_event(StageEvent(kind="stage_start", stage="synthesize", done=0, total=20))
    clock[0] += FLIP_DURATION + 0.1
    rec_l: list[float] = []
    rec_r: list[float] = []
    for step, burst in enumerate((6, 0, 9, 0)):
        for k in range(burst):
            tracker.on_stage_event(
                StageEvent(
                    kind="unit_done",
                    stage="synthesize",
                    done=step * 4 + k + 1,
                    total=20,
                    unit_key=f"s{step}-{k}",
                )
            )
        clock[0] += 0.25 if burst else 1.2
        snap = tracker.snapshot()
        assert snap.mode == "rec"
        assert snap.angle_l is not None
        assert snap.angle_r is not None
        rec_l.append(snap.angle_l)
        rec_r.append(snap.angle_r)

    assert all(rec_l[i + 1] < rec_l[i] for i in range(len(rec_l) - 1))
    assert all(rec_r[i + 1] < rec_r[i] for i in range(len(rec_r) - 1))

    # Rewind stage: angles must increase strictly monotonically (CW)
    tracker("export", 0, 10)
    rew_l: list[float] = []
    rew_r: list[float] = []
    for step in range(4):
        clock[0] += 0.3
        tracker("export", step + 1, 10)
        snap = tracker.snapshot()
        assert snap.mode == "rew"
        assert snap.angle_l is not None
        assert snap.angle_r is not None
        rew_l.append(snap.angle_l)
        rew_r.append(snap.angle_r)

    assert all(rew_l[i + 1] > rew_l[i] for i in range(len(rew_l) - 1))
    assert all(rew_r[i + 1] > rew_r[i] for i in range(len(rew_r) - 1))

    # Stateless renderer (angle_l/r=None) never jitters when recent_rate fluctuates at fixed timestamp
    base = _sample_cassette_state(mode="play", elapsed_s=15.0)
    layout = build_cassette_layout(CASSETTE_FULL_W, CASSETTE_FULL_H)
    cv_slow = render_cassette(
        dataclasses.replace(base, recent_rate=0.5), width=CASSETTE_FULL_W, height=CASSETTE_FULL_H
    )
    cv_fast = render_cassette(
        dataclasses.replace(base, recent_rate=9.5), width=CASSETTE_FULL_W, height=CASSETTE_FULL_H
    )
    assert _canvas_region_text(cv_slow, layout.reel_l) == _canvas_region_text(cv_fast, layout.reel_l)
    assert _canvas_region_text(cv_slow, layout.reel_r) == _canvas_region_text(cv_fast, layout.reel_r)


def test_cassette_tracker_per_side_wind_swap_and_angle_freeze_across_flip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [200.0]
    monkeypatch.setattr("chaos_to_model.cli.deck.telemetry.time.monotonic", lambda: clock[0])
    assert pytest.approx(0.65) == FLIP_DURATION

    tracker = CassetteTracker(command="c2m make")
    assert tracker.snapshot().wind_frac == pytest.approx(0.06)

    # Side A winds 0.06 -> 0.94 across stages 0..12
    tracker.on_stage_event(StageEvent(kind="stage_start", stage="ingest", done=0, total=4))
    clock[0] += 0.2
    assert tracker.snapshot().wind_frac == pytest.approx(0.06)

    tracker.on_stage_event(StageEvent(kind="stage_done", stage="cluster", done=4, total=4))
    clock[0] += 0.2
    end_a = tracker.snapshot()
    assert (end_a.side, end_a.wind_frac) == ("A", pytest.approx(0.94))
    assert end_a.angle_l is not None
    assert end_a.angle_r is not None
    pre_l, pre_r = end_a.angle_l, end_a.angle_r

    # Side B flip: frozen pre-mid (0.94), swapped post-mid (0.06 + mirrored angles)
    tracker.on_stage_event(StageEvent(kind="stage_start", stage="contexts", done=0, total=10))
    clock[0] += FLIP_DURATION * 0.20
    flip_pre1 = tracker.snapshot()
    clock[0] += FLIP_DURATION * 0.20
    flip_pre2 = tracker.snapshot()
    assert (flip_pre1.mode, flip_pre1.side) == ("flip", "A")
    assert flip_pre1.wind_frac == pytest.approx(0.94)
    assert (flip_pre2.angle_l, flip_pre2.angle_r) == (pytest.approx(pre_l), pytest.approx(pre_r))

    clock[0] += FLIP_DURATION * 0.25
    flip_post1 = tracker.snapshot()
    clock[0] += FLIP_DURATION * 0.20
    flip_post2 = tracker.snapshot()
    assert (flip_post1.mode, flip_post1.side) == ("flip", "B")
    assert flip_post1.wind_frac == pytest.approx(0.06)
    assert (flip_post1.angle_l, flip_post1.angle_r) == (pytest.approx(-pre_r), pytest.approx(-pre_l))
    assert (flip_post2.angle_l, flip_post2.angle_r) == (
        pytest.approx(flip_post1.angle_l),
        pytest.approx(flip_post1.angle_r),
    )

    # After flip completes, Side B winds 0.06 -> 0.94, then rewind unwinds 0.94 -> 0.06
    clock[0] += FLIP_DURATION * 0.30
    rec_start = tracker.snapshot()
    assert (rec_start.mode, rec_start.side, rec_start.wind_frac) == ("rec", "B", pytest.approx(0.06))
    tracker.on_stage_event(StageEvent(kind="stage_done", stage="judge", done=10, total=10))
    clock[0] += 0.2
    assert tracker.snapshot().wind_frac == pytest.approx(0.94)

    for done, expected_wind in ((0, 0.94), (2, 0.50), (4, 0.06)):
        tracker("export", done, 4)
        assert tracker.snapshot().wind_frac == pytest.approx(expected_wind)


@pytest.mark.parametrize(
    ("width", "height"),
    [(CASSETTE_MIN_W, CASSETTE_MIN_H), (CASSETTE_FULL_W, CASSETTE_FULL_H)],
    ids=["min-140x40", "full-160x45"],
)
@pytest.mark.parametrize("stage_idx", [3, 13, 16])
def test_render_cassette_tuner_preserves_fm_scale_and_animates_carrier_wave(
    width: int,
    height: int,
    stage_idx: int,
) -> None:
    layout = build_cassette_layout(width, height)
    tx, ty, tw, th = layout.tuner
    base = dataclasses.replace(
        _sample_cassette_state(mode="play", elapsed_s=18.4),
        active_stage_idx=stage_idx,
        side="B" if stage_idx >= 13 else "A",
    )
    cv_a = render_cassette(base, width=width, height=height)
    cv_b = render_cassette(dataclasses.replace(base, now=base.now + 0.7), width=width, height=height)

    # Row ty + 1 keeps the full 88..108 FM frequency scale 100% intact with no needle overwrite
    scale_row = "".join(cv_a.ch[(ty + 1) * width + c] for c in range(tx + 1, tx + tw - 1))
    assert "┬" not in scale_row
    for mhz in ("88", "90", "92", "94", "96", "98", "100", "102", "104", "106", "108"):
        assert mhz in scale_row

    # Red needle lives on the tick-ruler row (ty + 2)
    ruler_needles = [
        col
        for col in range(tx + 3, tx + 3 + 74)
        if cv_a.fg[(ty + 2) * width + col] == pal.CORAL and cv_a.ch[(ty + 2) * width + col] in ("▏", "┃", "▕")
    ]
    assert len(ruler_needles) == 1
    needle_col = ruler_needles[0]
    if th >= 7:
        marker_row_idx = (ty + 3) * width
        assert any(
            cv_a.ch[marker_row_idx + col] == "▲" and cv_a.fg[marker_row_idx + col] == pal.CYAN
            for col in range(tx + 3, tx + 3 + 74)
        )
        if stage_idx == 3:
            assert cv_a.ch[ty * width + needle_col] == "┬"
            assert cv_a.fg[ty * width + needle_col] == pal.CORAL

    # Bottom carrier wave row shows lively multi-height waveform peaking near the active station
    wave_y = ty + 5 if th >= 7 else ty + 4
    wave_blocks = "▁▂▃▄▅▆▇"
    wave_cols = range(tx + 3, tx + 3 + 74)
    wave_a = [cv_a.ch[wave_y * width + col] for col in wave_cols]
    wave_b = [cv_b.ch[wave_y * width + col] for col in wave_cols]
    assert all(ch in wave_blocks for ch in wave_a)
    assert len(set(wave_a)) >= 4
    assert wave_a != wave_b

    heights = [wave_blocks.index(ch) for ch in wave_a]
    needle_off = needle_col - (tx + 3)
    near_peak = max(heights[max(0, needle_off - 3) : min(len(heights), needle_off + 4)])
    far_vals = [h for i, h in enumerate(heights) if abs(i - needle_off) >= 18]
    assert near_peak > sum(far_vals) / len(far_vals) + 2.0
    peak_fg = cv_a.fg[wave_y * width + needle_col]
    # Pure luminous cyan-to-ice carrier peak (no hot-pink/coral blob)
    assert ((peak_fg >> 8) & 0xFF) >= 0xC0
    assert (peak_fg & 0xFF) >= 0xE0
    assert ((peak_fg >> 16) & 0xFF) <= 0xD0


@pytest.mark.parametrize(
    ("width", "height"),
    [(CASSETTE_MIN_W, CASSETTE_MIN_H), (CASSETTE_FULL_W, CASSETTE_FULL_H)],
    ids=["min-140x40", "full-160x45"],
)
def test_cassette_to_show_plan_docks_reels_on_crown_row_without_row3_collision(
    width: int,
    height: int,
) -> None:
    old_c = render_cassette(_sample_cassette_state(mode="done"), width=width, height=height)
    new_c = render_show(_sample_snapshot(), at=None, options=RenderOptions(width=width, height=height))
    plan = cassette_to_show_plan(width, height)

    # Find exact `(◎)` coordinates rendered by show_scene.py in the crown
    show_reel_cells = [
        (col, row) for row in range(6) for col in range(width) if new_c.ch[row * width + col] == "◎"
    ]
    assert len(show_reel_cells) == 2
    assert {row for _, row in show_reel_cells} == {2}
    left_x, right_x = show_reel_cells[0][0] - 1, show_reel_cells[1][0] - 1

    organ_by_name = {organ.name: organ for organ in plan.organs}
    assert organ_by_name["reel_l_to_crown"].dst_rect == (left_x, 2, 3, 1)
    assert organ_by_name["reel_r_to_crown"].dst_rect == (right_x, 2, 3, 1)

    for progress in (0.35, 0.55, 0.72, 1.0):
        mid = run_transition(old_c, new_c, progress, plan)
        row3_crown = "".join(
            mid.ch[3 * width + c] for c in range(max(0, left_x - 4), min(width, right_x + 4))
        )
        assert "◎" not in row3_crown

    mid35 = run_transition(old_c, new_c, 0.35, plan)
    row2_crown = "".join(mid35.ch[2 * width + c] for c in range(left_x, right_x + 3))
    assert row2_crown.count("(◎)") == 2


# ---------------------------------------------------------------------------
# 2. Transitions: opening_to_cassette_plan & cassette_to_show_plan
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("width", "height"),
    [(CASSETTE_MIN_W, CASSETTE_MIN_H), (CASSETTE_FULL_W, CASSETTE_FULL_H)],
    ids=["min-140x40", "full-160x45"],
)
def test_opening_to_cassette_plan_endpoints_bounds_and_immutability(width: int, height: int) -> None:
    opening_sc = opening_scene.scene(opening_scene.Layout.FULL, seed=42, caption="c2m make")
    bx = (width - opening_sc.width) // 2
    by = (height - opening_sc.height) // 2
    old_c = cv.DeckCanvas(width, height, fill_bg=pal.BG)
    cv.paint_opening_frame(old_c, opening_scene.frame(opening_sc, None), x=bx, y=by)
    new_c = render_cassette(_sample_cassette_state(), width=width, height=height)

    old_snap = (list(old_c.ch), list(old_c.fg), list(old_c.bg), list(old_c.bold))
    new_snap = (list(new_c.ch), list(new_c.fg), list(new_c.bg), list(new_c.bold))

    plan = opening_to_cassette_plan(width, height, banner_rect=(bx, by, opening_sc.width, opening_sc.height))

    at_start = run_transition(old_c, new_c, 0.0, plan)
    assert at_start.ch == old_c.ch
    assert at_start.fg == old_c.fg
    assert at_start.bg == old_c.bg
    assert run_transition(old_c, new_c, -0.5, plan).ch == old_c.ch
    assert run_transition(old_c, new_c, float("nan"), plan).ch == old_c.ch

    at_end = run_transition(old_c, new_c, 1.0, plan)
    assert at_end.ch == new_c.ch
    assert at_end.fg == new_c.fg
    assert at_end.bg == new_c.bg
    assert run_transition(old_c, new_c, 1.5, plan).ch == new_c.ch

    for progress in (0.12, 0.35, 0.58, 0.82):
        mid = run_transition(old_c, new_c, progress, plan)
        assert mid.width == width
        assert mid.height == height
        _assert_cjk_pairs_intact(mid)
        for line in mid.text().splitlines():
            assert cv.cell_w(line) <= width

    assert (list(old_c.ch), list(old_c.fg), list(old_c.bg), list(old_c.bold)) == old_snap
    assert (list(new_c.ch), list(new_c.fg), list(new_c.bg), list(new_c.bold)) == new_snap


@pytest.mark.parametrize(
    ("width", "height"),
    [(CASSETTE_MIN_W, CASSETTE_MIN_H), (CASSETTE_FULL_W, CASSETTE_FULL_H)],
    ids=["min-140x40", "full-160x45"],
)
def test_cassette_to_show_plan_endpoints_bounds_and_immutability(width: int, height: int) -> None:
    old_c = render_cassette(_sample_cassette_state(mode="done"), width=width, height=height)
    new_c = render_show(_sample_snapshot(), at=None, options=RenderOptions(width=width, height=height))
    assert new_c.width == width
    assert new_c.height == height

    old_snap = (list(old_c.ch), list(old_c.fg), list(old_c.bg), list(old_c.bold))
    new_snap = (list(new_c.ch), list(new_c.fg), list(new_c.bg), list(new_c.bold))

    plan = cassette_to_show_plan(width, height)

    at_start = run_transition(old_c, new_c, 0.0, plan)
    assert at_start.ch == old_c.ch
    assert at_start.fg == old_c.fg
    assert at_start.bg == old_c.bg

    at_end = run_transition(old_c, new_c, 1.0, plan)
    assert at_end.ch == new_c.ch
    assert at_end.fg == new_c.fg
    assert at_end.bg == new_c.bg

    for progress in (0.15, 0.42, 0.68, 0.90):
        mid = run_transition(old_c, new_c, progress, plan)
        assert mid.width == width
        assert mid.height == height
        _assert_cjk_pairs_intact(mid)
        for line in mid.text().splitlines():
            assert cv.cell_w(line) <= width

    assert (list(old_c.ch), list(old_c.fg), list(old_c.bg), list(old_c.bold)) == old_snap
    assert (list(new_c.ch), list(new_c.fg), list(new_c.bg), list(new_c.bold)) == new_snap


# ---------------------------------------------------------------------------
# 3. CassetteTracker behavior
# ---------------------------------------------------------------------------


def test_cassette_tracker_events_side_flip_ticker_bound_and_interrupt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    clock = [100.0]
    monkeypatch.setattr("chaos_to_model.cli.deck.telemetry.time.monotonic", lambda: clock[0])

    pdf_a = tmp_path / "한국어_문서.pdf"
    pdf_a.write_bytes(b"%PDF-1.4")
    img_b = tmp_path / "plate.png"
    img_b.write_bytes(b"\x89PNG\r\n\x1a\n")
    missing_ws = tmp_path / "not-created-yet"

    tracker = CassetteTracker(
        command="c2m make --profile research",
        profile="research",
        workspace_root=missing_ws,
        input_paths=(pdf_a, img_b),
    )
    assert isinstance(tracker, StageEventSink)
    assert tracker.poll_once() is False

    standby = tracker.snapshot()
    assert standby.mode == "standby"
    assert [doc.name for doc in standby.docs] == ["한국어_문서.pdf", "plate.png"]

    # Side A progress + structured events
    tracker("parse", 0, 4)
    tracker.on_stage_event(StageEvent(kind="stage_start", stage="parse", done=0, total=4))
    tracker.on_stage_event(
        StageEvent(kind="unit_done", stage="parse", done=1, total=4, unit_key=_DOC_SHA, label="pdf")
    )
    tracker.on_stage_event(
        StageEvent(
            kind="unit_failed",
            stage="parse",
            done=2,
            total=4,
            failed=1,
            unit_key="deadbeef",
            detail="timeout",
        )
    )
    state_a = tracker.snapshot()
    assert state_a.mode == "play"
    assert state_a.side == "A"
    assert state_a.active_stage_name == "parse"
    assert state_a.active_done == 2
    assert state_a.active_total == 4

    tracker.on_stage_event(StageEvent(kind="stage_done", stage="parse", done=4, total=4, duration_s=1.2))

    # Transition to Side B triggers flip animation
    clock[0] += 0.1
    tracker.on_stage_event(StageEvent(kind="stage_start", stage="synthesize", done=0, total=10))
    clock[0] += FLIP_DURATION * 0.25
    flipping = tracker.snapshot()
    assert flipping.mode == "flip"
    assert 0.0 < flipping.flip_progress < 1.0
    assert any(entry.badge == "FLIP" for entry in flipping.ticker)

    clock[0] += FLIP_DURATION
    recording = tracker.snapshot()
    assert recording.mode == "rec"
    assert recording.side == "B"

    # Ticker remains strictly bounded to MAX_TICKER_ENTRIES
    for i in range(MAX_TICKER_ENTRIES + 35):
        tracker.on_stage_event(
            StageEvent(kind="unit_done", stage="synthesize", done=i + 1, total=120, unit_key=f"u{i}")
        )
    bounded = tracker.snapshot()
    assert len(bounded.ticker) == MAX_TICKER_ENTRIES
    assert f"u{MAX_TICKER_ENTRIES + 34}" in bounded.ticker[-1].message

    # on_interrupt claims notice rendering and enters stopping mode
    assert tracker.on_interrupt() is True
    stopping = tracker.snapshot()
    assert stopping.mode == "stopping"
    assert any(entry.badge == "INT" for entry in stopping.ticker)


def test_cassette_tracker_polls_seeded_workspace(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    _seed_workspace(root)

    tracker = CassetteTracker(command="c2m run", profile="research", workspace_root=root)
    assert tracker.poll_once() is True

    snap = tracker.snapshot()
    assert snap.levels.pages == 1
    assert snap.levels.elements == 2
    assert snap.levels.pairs == 1
    assert snap.levels.accepted == 1
    assert snap.can_show_rows is True
    assert any("한국어_가이드.pdf" in doc.name for doc in snap.docs)
    assert snap.live_page is not None
    assert snap.live_page.page_no == 3


# ---------------------------------------------------------------------------
# 4. Env matrix: deck_mode, reel_style, can_cassette_deck, can_live_deck
# ---------------------------------------------------------------------------


def test_deck_mode_reel_style_and_can_cassette_deck_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("COLUMNS", raising=False)
    monkeypatch.delenv("LINES", raising=False)

    assert deck_mode({}) == "auto"
    assert deck_mode({"C2M_DECK": "cassette"}) == "cassette"
    assert deck_mode({"C2M_DECK": "compact"}) == "compact"
    assert deck_mode({"C2M_DECK": "live"}) == "live"
    assert deck_mode({"C2M_DECK": "static"}) == "static"
    assert deck_mode({"C2M_DECK": "plain"}) == "plain"
    assert deck_mode({"C2M_DECK": "off"}) == "off"
    assert deck_mode({"C2M_DECK": "unknown-value"}) == "auto"

    assert reel_style({}) == "braille"
    assert reel_style({"C2M_DECK_REELS": "braille"}) == "braille"
    assert reel_style({"C2M_DECK_REELS": "blocks"}) == "blocks"
    assert reel_style({"C2M_DECK_REELS": "quadrants"}) == "blocks"
    assert reel_style({"C2M_DECK_REELS": "other"}) == "braille"

    def make_console(
        width: int, height: int, *, tty: bool = True, dumb: bool = False, encoding: str = "utf-8"
    ) -> Console:
        buf = io.TextIOWrapper(io.BytesIO(), encoding=encoding)
        console = Console(
            file=buf,
            width=width,
            height=height,
            force_terminal=tty,
            color_system=None if dumb else "truecolor",
        )
        if dumb:
            monkeypatch.setattr(console, "_environ", {"TERM": "dumb"})
        return console

    full_tty = make_console(160, 45)
    min_tty = make_console(140, 40)
    narrow_tty = make_console(139, 45)
    short_tty = make_console(160, 39)
    pipe_console = make_console(160, 45, tty=False)
    dumb_console = make_console(160, 45, dumb=True)
    ascii_console = make_console(160, 45, encoding="ascii")

    assert can_cassette_deck(full_tty, env={}) is True
    assert can_cassette_deck(min_tty, env={}) is True
    assert can_cassette_deck(full_tty, env={"C2M_DECK": "cassette"}) is True
    assert can_cassette_deck(full_tty, env={"C2M_DECK": "live"}) is True

    for disabled in ("off", "plain", "static", "compact"):
        assert can_cassette_deck(full_tty, env={"C2M_DECK": disabled}) is False

    assert can_cassette_deck(full_tty, env={"CI": "1"}) is False
    assert can_cassette_deck(full_tty, env={"CI": "1", "C2M_DECK": "cassette"}) is True
    assert can_cassette_deck(full_tty, env={"CI": "1", "C2M_DECK": "live"}) is True
    assert can_cassette_deck(narrow_tty, env={}) is False
    assert can_cassette_deck(short_tty, env={}) is False
    assert can_cassette_deck(pipe_console, env={"C2M_DECK": "cassette"}) is False
    assert can_cassette_deck(dumb_console, env={"C2M_DECK": "cassette"}) is False
    assert can_cassette_deck(ascii_console, env={"C2M_DECK": "cassette"}) is False

    # Compact fallback still permits live_progress
    assert can_live_deck(full_tty, env={"C2M_DECK": "compact"}) is True
    assert can_live_deck(full_tty, env={"CI": "1", "C2M_DECK": "compact"}) is True


# ---------------------------------------------------------------------------
# 5. Real PTY end-to-end cassette_progress tests
# ---------------------------------------------------------------------------


def _speed_up_session(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(deck_session, "ACT1_DURATION", 0.05)
    monkeypatch.setattr(deck_session, "ACT2_DURATION", 0.05)
    monkeypatch.setattr(deck_session, "SETTLE_HOLD_DURATION", 0.02)
    monkeypatch.setattr(deck_terminal, "CASSETTE_TO_SHOW_DURATION", 0.05)


def test_cassette_progress_pty_lifecycle_preserves_stdin_termios_and_restores_tty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    _speed_up_session(monkeypatch)
    termios_snapshots: list[list[object]] = []

    def action(console: Console, _master: int, slave: int) -> None:
        before = termios.tcgetattr(slave)
        termios_snapshots.append(before)
        with cassette_progress(console, command="c2m make --profile research", env={}) as tracker:
            during = termios.tcgetattr(slave)
            termios_snapshots.append(during)
            tracker.on_stage_event(StageEvent(kind="stage_start", stage="parse", done=0, total=4))
            tracker("parse", 2, 4)
            time.sleep(0.12)
            tracker.on_stage_event(StageEvent(kind="stage_done", stage="parse", done=4, total=4))

    raw = _run_in_pty(160, 45, action)
    assert len(termios_snapshots) == 2
    assert termios_snapshots[0] == termios_snapshots[1]

    assert raw.startswith(tty_io.ALT_ENTER + tty_io.HIDE_CURSOR)
    assert raw.endswith(tty_io.ALT_EXIT + tty_io.RESTORE_TTY)
    assert raw.count(tty_io.ALT_ENTER) == 1
    assert raw.count(tty_io.ALT_EXIT) == 1

    plain = _ANSI_ALL.sub("", raw)
    assert "CHAOS" in plain or "SIGNAL DECK" in plain
    assert "J-CARD" in plain
    assert "LOCKED" in plain


def test_cassette_progress_pty_exception_and_interrupt_skip_post_show_and_restore_tty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    _speed_up_session(monkeypatch)
    post_show_calls = 0

    def post_show() -> SessionBrowseRequest | None:
        nonlocal post_show_calls
        post_show_calls += 1
        return None

    def run_interrupt(console: Console) -> None:
        with cassette_progress(console, command="c2m run", post_show=post_show, skip_opening=True, env={}):
            time.sleep(0.08)
            raise KeyboardInterrupt

    def action_interrupt(console: Console, _master: int, _slave: int) -> None:
        with pytest.raises(KeyboardInterrupt):
            run_interrupt(console)

    raw_int = _run_in_pty(160, 45, action_interrupt)
    assert post_show_calls == 0
    assert tty_io.ALT_ENTER in raw_int
    assert raw_int.endswith(tty_io.ALT_EXIT + tty_io.RESTORE_TTY)

    def action_soft_interrupt(console: Console, _master: int, _slave: int) -> None:
        with cassette_progress(
            console, command="c2m run", post_show=post_show, skip_opening=True, env={}
        ) as tracker:
            assert tracker.on_interrupt() is True
            time.sleep(0.08)

    raw_soft = _run_in_pty(160, 45, action_soft_interrupt)
    assert post_show_calls == 0
    assert raw_soft.endswith(tty_io.ALT_EXIT + tty_io.RESTORE_TTY)


def test_cassette_progress_pty_resize_shrink_falls_back_to_compact_and_resumes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    _speed_up_session(monkeypatch)

    def action(console: Console, _master: int, slave: int) -> None:
        with cassette_progress(console, command="c2m run", skip_opening=True, env={}) as tracker:
            tracker("parse", 1, 8)
            time.sleep(0.10)
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 118, 0, 0))
            tracker("parse", 3, 8)
            time.sleep(0.14)
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 45, 160, 0, 0))
            tracker("parse", 6, 8)
            time.sleep(0.14)

    raw = _run_in_pty(160, 45, action)
    assert tty_io.ALT_ENTER in raw
    assert tty_io.CLEAR_SCREEN in raw
    assert raw.endswith(tty_io.ALT_EXIT + tty_io.RESTORE_TTY)
    plain = _ANSI_ALL.sub("", raw)
    assert "ACTIVE STAGE" in plain
    assert "J-CARD" in plain


def _run_marked_pty(
    width: int,
    height: int,
    action: Callable[[Console, int, int], None],
    steps: list[tuple[str, float, bytes]],
) -> tuple[str, dict[str, str]]:
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", height, width, 0, 0))
    received = bytearray()
    recv_lock = threading.Lock()
    offsets: list[tuple[str, int]] = []
    done = threading.Event()

    def watch() -> None:
        while True:
            was_done = done.is_set()
            if select.select([master], [], [], 0.01)[0]:
                try:
                    chunk = os.read(master, 65536)
                except OSError:
                    return
                if not chunk:
                    return
                with recv_lock:
                    received.extend(chunk)
            elif was_done:
                return

    def feeder() -> None:
        for label, wait_s, payload in steps:
            time.sleep(wait_s)
            with recv_lock:
                offsets.append((label, len(received)))
            os.write(master, payload)

    watcher = threading.Thread(target=watch)
    watcher.start()
    writer = threading.Thread(target=feeder)
    writer.start()
    try:
        with os.fdopen(os.dup(slave), "w", encoding="utf-8") as stream:
            console = Console(
                file=stream, width=width, height=height, force_terminal=True, soft_wrap=True, emoji=False
            )
            action(console, master, slave)
            stream.flush()
    finally:
        writer.join(timeout=5)
        os.close(slave)
        done.set()
        watcher.join(timeout=5)
        os.close(master)

    segments: dict[str, str] = {}
    prev_pos = 0
    prev_label = "initial"
    for label, pos in offsets:
        segments[prev_label] = received[prev_pos:pos].decode("utf-8", errors="replace")
        prev_label = label
        prev_pos = pos
    segments[prev_label] = received[prev_pos:].decode("utf-8", errors="replace")
    return received.decode("utf-8", errors="replace"), segments


def test_cassette_progress_pty_act4_post_show_handoff_in_same_alt_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    _speed_up_session(monkeypatch)
    monkeypatch.setattr(deck_terminal, "CASSETTE_TO_SHOW_DURATION", 0.16)
    snap1 = _sample_snapshot(row_id="1111222233334444", page_no=3)
    snap2 = _sample_snapshot(row_id="5555666677778888", page_no=9)
    by_id = {snap1.row_full: snap1, snap2.row_full: snap2}
    post_show_called = 0

    def build_post_show() -> SessionBrowseRequest:
        nonlocal post_show_called
        post_show_called += 1
        return SessionBrowseRequest(
            load_ids=lambda _table: (snap1.row_full, snap2.row_full),
            load_snapshot=by_id.__getitem__,
            render_page=None,
            render_crop=None,
            initial_id=snap1.row_full,
            inline_images=False,
        )

    def action(console: Console, _master: int, _slave: int) -> None:
        monkeypatch.setattr("chaos_to_model.cli.deck.terminal._keys_fd", console.file.fileno)
        monkeypatch.setattr(os, "tcgetpgrp", _same_pgrp)
        with cassette_progress(
            console,
            command="c2m make --profile research",
            post_show=build_post_show,
            skip_opening=True,
            env={},
        ) as tracker:
            tracker("parse", 4, 4)
            time.sleep(0.08)

    settled_canvas = render_cassette(_sample_cassette_state(mode="done"), width=160, height=45)
    assert "i inspect · q quit" in settled_canvas.text()

    raw_quit = _run_in_pty(160, 45, action, feed=b"q", feed_delay=0.18)
    assert post_show_called == 1
    assert raw_quit.count(tty_io.ALT_ENTER) == 1
    assert raw_quit.count(tty_io.ALT_EXIT) == 1
    assert raw_quit.endswith(tty_io.ALT_EXIT + tty_io.RESTORE_TTY)
    assert "1111222233334444" not in _ANSI_ALL.sub("", raw_quit)
    assert "LINEAGE" not in _ANSI_ALL.sub("", raw_quit)

    raw, segs = _run_marked_pty(
        160,
        45,
        action,
        [
            ("inspect_1", 0.20, b"i"),
            ("next_page", 0.32, b"j"),
            ("back", 0.16, b"b"),
            ("inspect_2", 0.16, b"i"),
            ("quit", 0.20, b"q"),
        ],
    )
    assert post_show_called == 2
    assert raw.count(tty_io.ALT_ENTER) == 1
    assert raw.count(tty_io.ALT_EXIT) == 1
    assert raw.endswith(tty_io.ALT_EXIT + tty_io.RESTORE_TTY)

    assert "1111222233334444" not in _ANSI_ALL.sub("", segs["initial"])
    assert segs["inspect_1"].count("\x1b[?2026h") >= 3
    assert "◈" in segs["inspect_1"]
    assert "1111222233334444" in _ANSI_ALL.sub("", segs["inspect_1"])
    assert "LINEAGE" in _ANSI_ALL.sub("", segs["inspect_1"])

    assert segs["next_page"].count("\x1b[?2026h") == 1
    assert "◈" not in segs["next_page"]
    assert "5555666677778888" in _ANSI_ALL.sub("", segs["next_page"])

    assert "J-CARD" in _ANSI_ALL.sub("", segs["back"])

    assert segs["inspect_2"].count("\x1b[?2026h") == 1
    assert "◈" not in segs["inspect_2"]
    assert "1111222233334444" in _ANSI_ALL.sub("", segs["inspect_2"])
    assert "LINEAGE" in _ANSI_ALL.sub("", segs["inspect_2"])


def test_render_progress_routes_between_cassette_and_compact_in_pty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("CI", raising=False)
    _speed_up_session(monkeypatch)

    monkeypatch.setenv("C2M_DECK", "auto")
    monkeypatch.setenv("C2M_OPENING", "off")
    yielded_types: list[type[object]] = []

    def run_cassette(console: Console, _master: int, _slave: int) -> None:
        monkeypatch.setattr(render, "err", console)
        with render.progress(command="c2m run") as on_progress:
            yielded_types.append(type(on_progress))
            on_progress("parse", 1, 4)
            time.sleep(0.08)

    raw_cas = _run_in_pty(160, 45, run_cassette)
    assert yielded_types == [CassetteTracker]
    assert tty_io.ALT_ENTER in raw_cas
    assert tty_io.ALT_EXIT in raw_cas

    monkeypatch.setenv("C2M_DECK", "compact")

    def run_compact(console: Console, _master: int, _slave: int) -> None:
        monkeypatch.setattr(render, "err", console)
        with render.progress(command="c2m run") as on_progress:
            on_progress("parse", 1, 4)
            time.sleep(0.10)

    raw_compact = _run_in_pty(160, 45, run_compact)
    assert tty_io.ALT_ENTER not in raw_compact
    assert "SIGNAL DECK" in _ANSI_ALL.sub("", raw_compact)


def test_cassette_progress_pty_blits_kitty_live_page_once_and_clears_on_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    _speed_up_session(monkeypatch)
    png_bytes = png_of(
        PageImage(
            width=8, height=8, rgb=bytes([60, 140, 220] * 64), page_width=8.0, page_height=8.0, dpi=72.0
        )
    )
    sample_state = _sample_cassette_state(inline_images=True, can_render_png=True)

    def fake_snapshot(*, inline_images: bool = False, reel_style: ReelStyle = "braille") -> CassetteState:
        _ = (inline_images, reel_style)
        return sample_state

    def fake_live_page_png(_width_px: int | None = None, _height_px: int | None = None) -> bytes:
        return png_bytes

    def action(console: Console, _master: int, _slave: int) -> None:
        with cassette_progress(
            console,
            command="c2m run",
            skip_opening=True,
            env={"KITTY_WINDOW_ID": "1"},
        ) as tracker:
            monkeypatch.setattr(tracker, "snapshot", fake_snapshot)
            monkeypatch.setattr(tracker, "live_page_png", fake_live_page_png)
            time.sleep(0.20)

    raw = _run_in_pty(160, 45, action)
    assert raw.count("\x1b_Ga=T,f=100,i=1,") == 1
    assert "\x1b_Ga=d,d=A,q=2\x1b\\" in raw
    assert raw.endswith(tty_io.ALT_EXIT + tty_io.RESTORE_TTY)


# ---------------------------------------------------------------------------
# 6. CLI `c2m make --show / --no-show` wiring
# ---------------------------------------------------------------------------


def test_cli_make_help_and_show_flags(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    help_res = _CLI.invoke(app, ["make", "--help"])
    assert help_res.exit_code == 0
    plain_help = _ANSI_ALL.sub("", help_res.output)
    assert "--show" in plain_help
    assert "--no-show" in plain_help

    root = tmp_path / "ws"
    Workspace.init(root)

    seen_post: list[tuple[object, object]] = []
    real_progress = render.progress

    def spy_progress(**kwargs: Any) -> Any:
        seen_post.append((kwargs.get("post_show"), kwargs.get("post_verify")))
        return real_progress(**kwargs)

    stub_report = MakeReport(
        root=root,
        profile="quick",
        created=False,
        steps=(),
        status=Status(
            documents=0,
            accepted=0,
            quarantined={},
            assets={},
            opted_out_assets=0,
            needs_review=0,
            stages=(),
            outstanding={},
            failures={},
            throughput=(),
        ),
    )

    def fake_make(*_args: object, **_kwargs: object) -> MakeReport:
        return stub_report

    monkeypatch.setattr(render, "progress", spy_progress)
    monkeypatch.setattr("chaos_to_model.make.make", fake_make)

    # Non-TTY piped stdout skips Act 4 settled wait unless --show is explicitly passed
    pipe_out = Console(file=io.StringIO(), width=140, height=40, force_terminal=False)
    monkeypatch.setattr(render, "out", pipe_out)
    res_pipe = _CLI.invoke(app, ["-w", str(root), "make"])
    assert res_pipe.exit_code == 0, res_pipe.output
    assert seen_post[-1] == (None, None)

    res_pipe_show = _CLI.invoke(app, ["-w", str(root), "make", "--show"])
    assert res_pipe_show.exit_code == 0, res_pipe_show.output
    assert callable(seen_post[-1][0])
    assert callable(seen_post[-1][1])

    # Interactive TTY stdout: --no-show skips post_show while keeping post_verify
    tty_out = Console(file=io.StringIO(), width=140, height=40, force_terminal=True)
    monkeypatch.setattr(render, "out", tty_out)
    res_no_show = _CLI.invoke(app, ["-w", str(root), "make", "--no-show"])
    assert res_no_show.exit_code == 0, res_no_show.output
    assert seen_post[-1][0] is None
    assert callable(seen_post[-1][1])

    res_default = _CLI.invoke(app, ["-w", str(root), "make"])
    assert res_default.exit_code == 0, res_default.output
    assert callable(seen_post[-1][0])
    assert callable(seen_post[-1][1])

    res_show = _CLI.invoke(app, ["-w", str(root), "make", "--show"])
    assert res_show.exit_code == 0, res_show.output
    assert callable(seen_post[-1][0])
    assert callable(seen_post[-1][1])


# ---------------------------------------------------------------------------
# 7. Adversarial hardening regression suite (A1-A10, B1-B7)
# ---------------------------------------------------------------------------

_ABS_CURSOR_RE = re.compile(r"\x1b\[(\d+);(\d+)H")


def _assert_all_rows_exact_cell_width(canvas: cv.DeckCanvas) -> None:
    _assert_cjk_pairs_intact(canvas)
    for row in range(canvas.height):
        base = row * canvas.width
        emitted = "".join(
            canvas.ch[base + col] for col in range(canvas.width) if not canvas.wide_trail[base + col]
        )
        assert cell_len(emitted) == canvas.width, (
            f"row={row} width={canvas.width} got cell_len={cell_len(emitted)}: {emitted!r}"
        )


def _assert_panel_borders_intact(canvas: cv.DeckCanvas, rect: tuple[int, int, int, int]) -> None:
    rx, ry, rw, rh = rect
    w = canvas.width
    assert canvas.ch[ry * w + rx] == "╭"
    assert canvas.ch[ry * w + rx + rw - 1] == "╮"
    assert canvas.ch[(ry + rh - 1) * w + rx] == "╰"
    assert canvas.ch[(ry + rh - 1) * w + rx + rw - 1] == "╯"
    for row in range(ry + 1, ry + rh - 1):
        assert canvas.ch[row * w + rx] == "│"
        assert canvas.ch[row * w + rx + rw - 1] == "│"


def _assert_abs_cursor_within_bounds(segment: str, cols: int, rows: int) -> None:
    matches = list(_ABS_CURSOR_RE.finditer(segment))
    assert matches, f"expected cursor writes for {cols}x{rows}, got empty segment"
    for idx, match in enumerate(matches):
        row = int(match.group(1))
        col = int(match.group(2))
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(segment)
        visible = _ANSI_ALL.sub("", segment[match.end() : end])
        assert 1 <= row <= rows, f"row {row} > {rows} in {cols}x{rows}"
        assert 1 <= col <= cols, f"col {col} > {cols} in {cols}x{rows}"
        assert col - 1 + cell_len(visible) <= cols, (
            f"write past right edge col={col} len={cell_len(visible)} > {cols} text={visible!r}"
        )


def _empty_make_report(root: Path, *, exit_code: int = 0) -> MakeReport:
    return MakeReport(
        root=root,
        profile="quick",
        created=False,
        steps=(),
        status=Status(
            documents=0,
            accepted=0,
            quarantined={},
            assets={},
            opted_out_assets=0,
            needs_review=0,
            stages=(),
            outstanding={},
            failures={},
            throughput=(),
        ),
        stopped="step failed" if exit_code != 0 else None,
    )


def _seed_elements_only_workspace(root: Path) -> tuple[Workspace, str, str]:
    ws = Workspace.init(root)
    tables = TableStore(root)
    objects = ObjectStore(root)
    png_bytes = png_of(
        PageImage(
            width=16, height=12, rgb=bytes([40, 120, 200] * 192), page_width=16.0, page_height=12.0, dpi=72.0
        )
    )
    asset_sha = objects.put_bytes(png_bytes)
    lineage = Lineage(sources=(), steps=())
    parse_row = make_object(
        ParseRow,
        producer=_PRODUCER,
        lineage=lineage,
        doc_sha256=_DOC_SHA,
        route="standard",
        reader="base",
        page_range=None,
        status="success",
        errors=(),
        docling_json="{}",
        page_summaries=(),
        duration_s=0.1,
    )
    doc_row = make_object(
        DocumentRow,
        producer=_PRODUCER,
        lineage=lineage,
        doc_sha256=_DOC_SHA,
        media_type="pdf",
        size=2048,
        triage=Triage(verdict="accepted", reason=None, detail=None),
        page_count=10,
        pdf_permissions=None,
    )
    file_row = make_object(
        FileRow,
        producer=_PRODUCER,
        lineage=lineage,
        path="raw/upgrade_doc.pdf",
        size=2048,
        mtime_ns="1",
        doc_sha256=_DOC_SHA,
        edition_sha256=None,
    )
    page_row = make_object(
        PageRow,
        producer=_PRODUCER,
        lineage=lineage,
        doc_sha256=_DOC_SHA,
        page_no=3,
        width_pt=500.0,
        height_pt=700.0,
        rotation=0,
        features=PageFeatures(
            char_count=120,
            text_area_ratio=0.4,
            image_area_ratio=0.3,
            image_count=1,
            replacement_char_ratio=0.0,
            script_hist=(),
            invisible_chars=0,
            offpage_chars=0,
            tiny_font_chars=0,
        ),
        flags=(),
        route="standard",
        route_reason="born-digital",
    )
    el_pic = make_object(
        ElementRow,
        producer=_PRODUCER,
        lineage=lineage,
        parse_id=parse_row.id,
        doc_sha256=_DOC_SHA,
        page_no=3,
        seq=1,
        self_ref="#/pictures/1",
        parent_ref=None,
        label="picture",
        content_layer="body",
        text="Figure 1. Alpine frog",
        level=None,
        html=None,
        latex=None,
        bbox=BBox(l=60.0, t=80.0, r=240.0, b=220.0),
        bbox_precision="element",
        char_span=None,
        picture_ref=None,
    )
    el_txt = make_object(
        ElementRow,
        producer=_PRODUCER,
        lineage=lineage,
        parse_id=parse_row.id,
        doc_sha256=_DOC_SHA,
        page_no=3,
        seq=2,
        self_ref="#/texts/2",
        parent_ref=None,
        label="text",
        content_layer="body",
        text="Found above 1200 meters in mountain streams.",
        level=None,
        html=None,
        latex=None,
        bbox=BBox(l=60.0, t=260.0, r=420.0, b=310.0),
        bbox_precision="element",
        char_span=(0, 44),
        picture_ref=None,
    )
    asset_row = make_object(
        AssetRow,
        producer=_PRODUCER,
        lineage=lineage,
        doc_sha256=_DOC_SHA,
        parse_id=parse_row.id,
        anchor="#/pictures/1",
        role=AssetRole.FIGURE,
        asset_sha256=asset_sha,
        parent_page_sha256=None,
        mime_type="image/png",
        width=16,
        height=12,
        byte_size=len(png_bytes),
        page_no=3,
        raw_bbox=NormBBox(l=0.12, t=0.11, r=0.48, b=0.31),
        crop_bbox=NormBBox(l=0.12, t=0.11, r=0.48, b=0.31),
        page_width_pt=500.0,
        page_height_pt=700.0,
        render_dpi=72,
        caption_text="Figure 1. Alpine frog",
        citing_element_refs=("#/texts/2",),
        structured_html=None,
        structured_latex=None,
        structured_table_md=None,
        svg_source=None,
        phash64="0" * 16,
        entropy=4.0,
        blur_variance=100.0,
        aspect_ratio=1.33,
        c2pa_mining_policy="allowed",
        effective_rights="allowed",
    )
    tables.insert_if_absent("documents", [doc_row])
    tables.insert_if_absent("files", [file_row])
    tables.insert_if_absent("pages", [page_row])
    tables.insert_if_absent("parses", [parse_row])
    tables.insert_if_absent("elements", [el_pic, el_txt])
    tables.insert_if_absent("assets", [asset_row])
    now = utcnow()
    tables.upsert_heads(
        [
            HeadRow(entity="document", key=_DOC_SHA, producer=_PRODUCER, run_id="r1", updated_at=now),
            HeadRow(entity="pages", key=_DOC_SHA, producer=_PRODUCER, run_id="r1", updated_at=now),
            HeadRow(entity="parse", key=_DOC_SHA, producer=_PRODUCER, run_id="r1", updated_at=now),
            HeadRow(entity="elements", key=parse_row.id, producer=_PRODUCER, run_id="r1", updated_at=now),
            HeadRow(entity="asset", key=_DOC_SHA, producer=_PRODUCER, run_id="r1", updated_at=now),
        ]
    )
    return ws, asset_sha, el_txt.id


def _append_qa_pair_for_page3(root: Path, asset_sha: str) -> QaPairRow:
    tables = TableStore(root)
    lineage = Lineage(sources=(), steps=())
    ctx_row = make_object(
        ContextRow,
        producer=_PRODUCER,
        lineage=lineage,
        doc_sha256=_DOC_SHA,
        profile="research",
        policy="default",
        composition=_PRODUCER,
        annotations=Annotations(language=_PRODUCER, pii=_PRODUCER, quality=_PRODUCER),
        context_no=1,
        text="Found above 1200 meters in mountain streams.",
        text_sha256="c" * 64,
        chars=44,
        language="en",
        block_ids=(),
        block_starts=(),
        pages=(3,),
        redactions=0,
        asset_ids=(asset_sha,),
    )
    pair_row = make_object(
        QaPairRow,
        producer=_PRODUCER,
        lineage=lineage,
        recipe="cross_modal_bridge",
        context_id=ctx_row.id,
        doc_sha256=_DOC_SHA,
        sample=0,
        facets=(),
        question="Where is the pictured frog found?",
        answer="It is found above 1200 meters in mountain streams.",
        short_answer="above 1200 meters",
        evidence=(Evidence(quote="above 1200 meters in mountain streams", start=6, end=43),),
        language="en",
        generator_model="stub/gen",
        revision="r1",
        prompt_id="p1",
        seed=7,
        generation_id="g1",
        finish_reason="stop",
        checks=(Check(name="finished", passed=True, detail=None),),
        accepted=True,
    )
    tables.insert_if_absent("contexts", [ctx_row])
    tables.insert_if_absent("qa_pairs", [pair_row])
    now = utcnow()
    tables.upsert_heads(
        [
            HeadRow(entity="composition", key=_DOC_SHA, producer=_PRODUCER, run_id="r2", updated_at=now),
            HeadRow(entity="language", key=_DOC_SHA, producer=_PRODUCER, run_id="r2", updated_at=now),
            HeadRow(entity="pii", key=_DOC_SHA, producer=_PRODUCER, run_id="r2", updated_at=now),
            HeadRow(entity="quality", key=_DOC_SHA, producer=_PRODUCER, run_id="r2", updated_at=now),
            HeadRow(
                entity="contexts",
                key=f"{ctx_row.profile}:{_DOC_SHA}",
                producer=_PRODUCER,
                run_id="r2",
                updated_at=now,
            ),
            HeadRow(
                entity="synthesis",
                key=f"{pair_row.recipe}:{ctx_row.id}",
                producer=_PRODUCER,
                run_id="r2",
                updated_at=now,
            ),
        ]
    )
    return pair_row


def test_a1_sigint_during_close_thread_join_still_emits_alt_exit_and_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    _speed_up_session(monkeypatch)
    real_join = threading.Thread.join

    def sigint_on_render_join(self: threading.Thread, timeout: float | None = None) -> None:
        if self.name == "c2m-cassette-render":
            raise KeyboardInterrupt
        real_join(self, timeout=timeout)

    def raise_sigint(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    def action_render_join(console: Console, _master: int, _slave: int) -> None:
        session = CassetteSession(console, SessionConfig(command="c2m run", skip_opening=True, env={}))
        session.__enter__()
        monkeypatch.setattr(threading.Thread, "join", sigint_on_render_join)
        try:
            with pytest.raises(KeyboardInterrupt):
                session.close()
        finally:
            monkeypatch.setattr(threading.Thread, "join", real_join)

    raw_render = _run_in_pty(160, 45, action_render_join)
    assert raw_render.startswith(tty_io.ALT_ENTER + tty_io.HIDE_CURSOR)
    assert raw_render.count(tty_io.ALT_EXIT) == 1
    assert raw_render.endswith(tty_io.ALT_EXIT + tty_io.RESTORE_TTY)

    def action_poll_join(console: Console, _master: int, _slave: int) -> None:
        session = CassetteSession(console, SessionConfig(command="c2m run", skip_opening=True, env={}))
        session.__enter__()
        monkeypatch.setattr(session.tracker, "stop_polling", raise_sigint)
        with pytest.raises(KeyboardInterrupt):
            session.close()

    raw_poll = _run_in_pty(160, 45, action_poll_join)
    assert raw_poll.startswith(tty_io.ALT_ENTER + tty_io.HIDE_CURSOR)
    assert raw_poll.count(tty_io.ALT_EXIT) == 1
    assert raw_poll.endswith(tty_io.ALT_EXIT + tty_io.RESTORE_TTY)


def test_a2_ctrl_c_in_act4_exits_cleanly_without_130(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setenv("C2M_DECK", "cassette")
    monkeypatch.setenv("C2M_OPENING", "off")
    _speed_up_session(monkeypatch)
    monkeypatch.setattr(deck_terminal, "_BROWSE_KEY_TIMEOUT_S", 0.02)

    root = tmp_path / "ws"
    _seed_workspace(root)
    stub_report = _empty_make_report(root)
    exit_codes: list[int] = []
    sent_in_browse = [False]
    real_key_ready = tty_io.key_ready

    def sigint_on_first_key_wait(keys: int, wait: float) -> bool:
        if not sent_in_browse[0] and wait > 0.0:
            sent_in_browse[0] = True
            os.kill(os.getpid(), signal.SIGINT)
            return False
        return real_key_ready(keys, wait)

    def fake_make(*_args: object, **_kwargs: object) -> MakeReport:
        return stub_report

    monkeypatch.setattr("chaos_to_model.make.make", fake_make)
    monkeypatch.setattr(tty_io, "key_ready", sigint_on_first_key_wait)

    def action(console: Console, _master: int, _slave: int) -> None:
        monkeypatch.setattr(render, "err", console)
        monkeypatch.setattr(
            render, "out", Console(file=io.StringIO(), width=160, height=45, force_terminal=True)
        )
        monkeypatch.setattr(deck_terminal, "_keys_fd", console.file.fileno)
        monkeypatch.setattr(os, "tcgetpgrp", _same_pgrp)
        res = _CLI.invoke(app, ["-w", str(root), "make"])
        exit_codes.append(res.exit_code)

    raw = _run_in_pty(160, 45, action)
    assert sent_in_browse == [True]
    assert exit_codes == [0]
    assert raw.count(tty_io.ALT_ENTER) == 1
    assert raw.count(tty_io.ALT_EXIT) == 1
    assert raw.endswith(tty_io.ALT_EXIT + tty_io.RESTORE_TTY)


def test_a3_idle_act4_skips_redraw_clear_kitty_media_and_exits_on_eof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    _speed_up_session(monkeypatch)
    monkeypatch.setattr(deck_terminal, "_BROWSE_KEY_TIMEOUT_S", 0.02)

    snap = _sample_snapshot()
    tiny_png = png_of(
        PageImage(
            width=8, height=8, rgb=bytes([20, 140, 220] * 64), page_width=8.0, page_height=8.0, dpi=72.0
        )
    )
    render_calls = 0
    media_calls = 0
    real_render_show = deck_terminal.render_show

    def spy_render_show(*args: Any, **kwargs: Any) -> cv.DeckCanvas:
        nonlocal render_calls
        render_calls += 1
        return real_render_show(*args, **kwargs)

    def spy_media(_snap: DeckSnapshot, _kind: Literal["page", "crop"], _w: int, _h: int) -> bytes:
        nonlocal media_calls
        media_calls += 1
        return tiny_png

    monkeypatch.setattr(deck_terminal, "render_show", spy_render_show)
    keys_master, keys_slave = pty.openpty()

    def close_stdin_after_idle() -> None:
        time.sleep(0.14)
        os.close(keys_master)

    closer = threading.Thread(target=close_stdin_after_idle, daemon=True)

    def action(console: Console, _master: int, _slave: int) -> None:
        monkeypatch.setattr(deck_terminal, "_keys_fd", lambda: keys_slave)
        monkeypatch.setattr(os, "tcgetpgrp", _same_pgrp)
        closer.start()
        deck_terminal.browse_show(
            deck_terminal.BrowseRequest(
                snapshot=snap,
                console=console,
                row_ids=(snap.row_full,),
                load_snapshot=lambda _rid: snap,
                still=False,
                images=True,
                media=spy_media,
            ),
            env={"KITTY_WINDOW_ID": "1"},
            alt_screen=True,
        )

    try:
        raw = _run_in_pty(160, 45, action)
    finally:
        closer.join(timeout=2)
        os.close(keys_slave)

    assert render_calls >= 2
    assert media_calls == 1
    assert raw.count("\x1b_Ga=d,d=A,q=2\x1b\\") == 2


def test_a4_live_resize_small_viewports_never_overflow_and_clear_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    _speed_up_session(monkeypatch)
    monkeypatch.setattr(deck_terminal, "_BROWSE_KEY_TIMEOUT_S", 0.02)
    sizes = ((80, 24), (90, 24), (80, 12))

    # Act 3: live 20fps cassette_progress resized through 80x24 -> 90x24 -> 80x12
    def act3_action(console: Console, _master: int, slave: int) -> None:
        with cassette_progress(console, command="c2m run", skip_opening=True, env={}) as tracker:
            tracker("parse", 2, 8)
            time.sleep(0.08)
            for cols, rows in sizes:
                fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
                time.sleep(0.09)

    raw_act3 = _run_in_pty(160, 45, act3_action)
    after_enter = raw_act3.split(tty_io.ALT_ENTER, 1)[1]
    act3_parts = after_enter.split(tty_io.CLEAR_SCREEN)
    assert len(act3_parts) == len(sizes) + 2
    for idx, (cols, rows) in enumerate(sizes):
        seg = act3_parts[idx + 2]
        if idx == len(sizes) - 1:
            seg = seg.split(tty_io.ALT_EXIT)[0]
        _assert_abs_cursor_within_bounds(seg, cols, rows)

    # Act 4: live browse_show(alt_screen=True) resized through 80x24 -> 90x24 -> 80x12
    snap = _sample_snapshot()

    def resize_and_quit(master: int, slave: int) -> None:
        time.sleep(0.08)
        for cols, rows in sizes:
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
            time.sleep(0.08)
        os.write(master, b"q")

    def act4_action(console: Console, master: int, slave: int) -> None:
        monkeypatch.setattr(deck_terminal, "_keys_fd", console.file.fileno)
        monkeypatch.setattr(os, "tcgetpgrp", _same_pgrp)
        driver = threading.Thread(target=resize_and_quit, args=(master, slave), daemon=True)
        driver.start()
        try:
            deck_terminal.browse_show(
                deck_terminal.BrowseRequest(
                    snapshot=snap,
                    console=console,
                    row_ids=(snap.row_full,),
                    load_snapshot=lambda _rid: snap,
                ),
                env={},
                alt_screen=True,
            )
        finally:
            driver.join(timeout=3)

    raw_act4 = _run_in_pty(160, 45, act4_action)
    act4_parts = raw_act4.split(tty_io.CLEAR_SCREEN)
    assert len(act4_parts) >= len(sizes) + 2
    for idx, (cols, rows) in enumerate(sizes):
        seg = act4_parts[idx + 2]
        _assert_abs_cursor_within_bounds(seg, cols, rows)


def test_a5_logging_and_stderr_buffered_in_act3_and_replayed_after_alt_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    _speed_up_session(monkeypatch)
    log_marker = "act3-buffered-warning-marker"
    raw_marker = "act3-buffered-stderr-marker"
    restored_checks: list[bool] = []

    def action(console: Console, _master: int, _slave: int) -> None:
        monkeypatch.setattr(sys, "stderr", console.file)
        logger = logging.getLogger("chaos_to_model.test.a5_stderr_capture")
        logger.propagate = False
        handler = logging.StreamHandler(console.file)
        logger.addHandler(handler)
        try:
            with cassette_progress(console, command="c2m run", skip_opening=True, env={}) as tracker:
                tracker("parse", 1, 4)
                logger.warning("%s", log_marker)
                sys.stderr.write(f"{raw_marker}\n")
                time.sleep(0.08)
            restored_checks.append(sys.stderr is console.file)
            restored_checks.append(handler.stream is console.file)
        finally:
            logger.removeHandler(handler)

    raw = _run_in_pty(160, 45, action)
    assert restored_checks == [True, True]
    enter_end = raw.index(tty_io.ALT_ENTER) + len(tty_io.ALT_ENTER)
    exit_start = raw.index(tty_io.ALT_EXIT)
    inside_alt = raw[enter_end:exit_start]
    after_alt = raw[exit_start + len(tty_io.ALT_EXIT + tty_io.RESTORE_TTY) :]

    assert "\n" not in inside_alt
    assert log_marker not in inside_alt
    assert raw_marker not in inside_alt
    assert log_marker in after_alt
    assert raw_marker in after_alt


def test_a6_partial_workspace_poll_once_returns_false_without_creating_lance_tables(
    tmp_path: Path,
) -> None:
    root = tmp_path / "partial_ws"
    tables_dir = root / "tables"
    tables_dir.mkdir(parents=True)
    (root / "c2m.toml").write_text("", encoding="utf-8")

    tracker = CassetteTracker(command="c2m make", workspace_root=root)
    assert tracker.poll_once() is False
    assert list(tables_dir.iterdir()) == []

    # Even with one table directory present, a partial workspace must not create missing .lance tables
    (tables_dir / "documents.lance").mkdir()
    assert tracker.poll_once() is False
    assert [entry.name for entry in tables_dir.iterdir()] == ["documents.lance"]


def test_a7_sigterm_during_act3_restores_tty_before_terminating() -> None:
    child_code = (
        "import sys, time\n"
        "from rich.console import Console\n"
        "from chaos_to_model.cli.deck.session import cassette_progress\n"
        "console = Console(file=sys.stdout, force_terminal=True, soft_wrap=True)\n"
        "with cassette_progress(console, command='c2m run', skip_opening=True, env={}) as tracker:\n"
        "    tracker('parse', 1, 4)\n"
        "    time.sleep(10.0)\n"
    )
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 45, 160, 0, 0))
    received = bytearray()
    env = {**os.environ, "TERM": "xterm-256color"}
    env.pop("CI", None)
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env=env,
        close_fds=True,
    )
    os.close(slave)
    try:
        deadline = time.monotonic() + 5.0
        sent = False
        while time.monotonic() < deadline:
            exited = sent and proc.poll() is not None
            if select.select([master], [], [], 0.05)[0]:
                try:
                    chunk = os.read(master, 65536)
                except OSError:
                    break
                if not chunk:
                    break
                received.extend(chunk)
                decoded = received.decode("utf-8", errors="replace")
                if not sent and tty_io.ALT_ENTER in decoded and "J-CARD" in _ANSI_ALL.sub("", decoded):
                    os.kill(proc.pid, signal.SIGTERM)
                    sent = True
            elif exited:
                break
        rc = proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2)
        os.close(master)

    raw = received.decode("utf-8", errors="replace")
    assert rc == -signal.SIGTERM
    assert tty_io.ALT_ENTER in raw
    assert raw.endswith(tty_io.ALT_EXIT + tty_io.RESTORE_TTY)


def test_a8_failed_or_tripped_runner_notifies_mark_failed_and_aux_stages_preserve_failed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    Workspace.init(root)

    trackers: list[CassetteTracker] = []

    def spy_progress(**kwargs: Any) -> Any:
        tracker = CassetteTracker(command=str(kwargs.get("command", "c2m")))
        trackers.append(tracker)

        class _Ctx:
            def __enter__(self) -> CassetteTracker:
                return tracker

            def __exit__(self, *_exc: object) -> Literal[False]:
                return False

        return _Ctx()

    monkeypatch.setattr(render, "progress", spy_progress)

    def failed_run(_self: Workspace, **_kwargs: Any) -> RunReport:
        return RunReport(
            run_id="r-fail",
            stages=(StageReport("parse", 2, 0, 2, 0, 0, tripped=False, duration_s=0.1),),
            interrupted=False,
        )

    def tripped_ingest(_self: Workspace, *_args: Any, **_kwargs: Any) -> RunReport:
        return RunReport(
            run_id="r-trip",
            stages=(StageReport("ingest", 1, 0, 1, 1, 0, tripped=True, duration_s=0.1),),
            interrupted=False,
        )

    def failed_synth(_self: Workspace, **_kwargs: Any) -> RunReport:
        return RunReport(
            run_id="r-synth",
            stages=(StageReport("synthesize", 3, 0, 1, 0, 0, tripped=False, duration_s=0.1),),
            interrupted=False,
        )

    monkeypatch.setattr(Workspace, "run", failed_run)
    monkeypatch.setattr(Workspace, "ingest", tripped_ingest)
    monkeypatch.setattr(Workspace, "synthesize", failed_synth)

    res_run = _CLI.invoke(app, ["-w", str(root), "run"])
    assert res_run.exit_code == 1
    assert trackers[-1].snapshot().mode == "error"
    assert "parse (2 failed)" in trackers[-1].snapshot().status_detail

    res_ingest = _CLI.invoke(app, ["-w", str(root), "ingest"])
    assert res_ingest.exit_code == 1
    assert trackers[-1].snapshot().mode == "error"
    assert "ingest tripped" in trackers[-1].snapshot().status_detail

    res_synth = _CLI.invoke(app, ["-w", str(root), "synthesize"])
    assert res_synth.exit_code == 1
    assert trackers[-1].snapshot().mode == "error"
    assert "synthesize (1 failed)" in trackers[-1].snapshot().status_detail

    # Auxiliary stages sharing a rail index must not overwrite "failed" back to "done"
    tracker = CassetteTracker(command="c2m run")
    tracker.on_stage_event(StageEvent("stage_start", stage="flatten", done=0, total=2))
    tracker.on_stage_event(StageEvent("stage_done", stage="flatten", done=2, total=2, failed=2))
    assert tracker.snapshot().stages[5].status == "failed"

    for aux in ("assets", "figures"):
        tracker(aux, 0, 2)
        tracker.on_stage_event(StageEvent("stage_start", stage=aux, done=0, total=2))
        tracker(aux, 2, 2)
        tracker.on_stage_event(StageEvent("stage_done", stage=aux, done=2, total=2, failed=0))

    assert tracker.snapshot().stages[5].status == "failed"
    assert tracker.snapshot().stages[5].failed == 2

    tracker.on_stage_event(StageEvent("stage_start", stage="synthesize", done=0, total=1))
    tracker.on_stage_event(StageEvent("stage_done", stage="synthesize", done=1, total=1, failed=1))
    tracker("questions", 1, 1)
    tracker.on_stage_event(StageEvent("stage_done", stage="questions", done=1, total=1, failed=0))
    assert tracker.snapshot().stages[14].status == "failed"


def test_a9_page_upgrade_from_elements_to_qa_pairs_invalidates_png_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "ws"
    _ws, asset_sha, _el_id = _seed_elements_only_workspace(root)
    png_el = png_of(
        PageImage(width=8, height=8, rgb=bytes([20, 80, 160] * 64), page_width=8.0, page_height=8.0, dpi=72.0)
    )
    png_qa = png_of(
        PageImage(width=8, height=8, rgb=bytes([220, 80, 40] * 64), page_width=8.0, page_height=8.0, dpi=72.0)
    )
    raster_calls: list[tuple[str, str, tuple[str, ...]]] = []

    def fake_render_live_png(_ctx: Any, snapshot: DeckSnapshot, _px: tuple[int, int]) -> bytes:
        active_refs = tuple(el.ref for el in snapshot.elements if el.active)
        raster_calls.append((snapshot.table, snapshot.row_id, active_refs))
        return png_qa if snapshot.table == "qa_pairs" else png_el

    monkeypatch.setattr(deck_telemetry, "_render_live_png", fake_render_live_png)
    tracker = CassetteTracker(command="c2m run", workspace_root=root)
    tracker.set_inline_images(enabled=True)
    assert tracker.poll_once() is True
    first_lp = tracker.snapshot().live_page
    assert first_lp is not None
    assert first_lp.snapshot is not None
    assert first_lp.snapshot.table == "elements"
    assert first_lp.page_no == 3
    assert tracker.live_page_png() == png_el
    assert len(raster_calls) == 1
    assert raster_calls[0][0] == "elements"
    assert raster_calls[0][2] == ("#/texts/2",)

    _append_qa_pair_for_page3(root, asset_sha)
    assert tracker.poll_once() is True
    second_lp = tracker.snapshot().live_page
    assert second_lp is not None
    assert second_lp.snapshot is not None
    assert second_lp.snapshot.table == "qa_pairs"
    assert second_lp.page_no == 3
    assert tracker.live_page_png() == png_qa
    assert len(raster_calls) == 2
    assert raster_calls[1][0] == "qa_pairs"
    assert raster_calls[1][1] != raster_calls[0][1]
    assert "#/pictures/1" in raster_calls[1][2]


def test_a9_page_upgrade_from_elements_to_qa_pairs_reblits_kitty_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    _speed_up_session(monkeypatch)
    png_el = png_of(
        PageImage(width=8, height=8, rgb=bytes([20, 80, 160] * 64), page_width=8.0, page_height=8.0, dpi=72.0)
    )
    png_qa = png_of(
        PageImage(width=8, height=8, rgb=bytes([220, 80, 40] * 64), page_width=8.0, page_height=8.0, dpi=72.0)
    )
    base_state = _sample_cassette_state(inline_images=True, can_render_png=True)
    assert base_state.live_page is not None
    assert base_state.live_page.snapshot is not None
    inactive_elements = tuple(
        dataclasses.replace(el, active=False) for el in base_state.live_page.snapshot.elements
    )
    el_snap = dataclasses.replace(
        base_state.live_page.snapshot,
        table="elements",
        row_id="elem000011112222",
        elements=inactive_elements,
    )
    el_state = dataclasses.replace(
        base_state,
        live_page=dataclasses.replace(base_state.live_page, active_ids=(), snapshot=el_snap),
    )
    current_state: list[CassetteState] = [el_state]
    current_png: list[bytes] = [png_el]

    def fake_snapshot(*, inline_images: bool = False, reel_style: ReelStyle = "braille") -> CassetteState:
        _ = (inline_images, reel_style)
        return current_state[0]

    def fake_png(_w: int | None = None, _h: int | None = None) -> bytes:
        return current_png[0]

    def action(console: Console, _master: int, _slave: int) -> None:
        with cassette_progress(
            console,
            command="c2m run",
            skip_opening=True,
            env={"KITTY_WINDOW_ID": "1"},
        ) as tracker:
            monkeypatch.setattr(tracker, "snapshot", fake_snapshot)
            monkeypatch.setattr(tracker, "live_page_png", fake_png)
            time.sleep(0.10)
            current_state[0] = base_state
            current_png[0] = png_qa
            time.sleep(0.12)

    raw = _run_in_pty(160, 45, action)
    assert raw.count("\x1b_Ga=T,f=100,i=1,") == 2
    assert raw.count("\x1b_Ga=d,d=A,q=2\x1b\\") == 2


def test_a10_make_missing_path_fails_before_alt_screen_and_piped_stdin_skips_post_show(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    progress_calls = 0

    def spy_progress(**_kwargs: Any) -> Any:
        nonlocal progress_calls
        progress_calls += 1
        raise AssertionError("progress must not be entered for missing input paths")

    monkeypatch.setattr(render, "progress", spy_progress)
    missing = tmp_path / "does_not_exist.pdf"
    res = _CLI.invoke(app, ["make", str(missing)])
    assert res.exit_code == 2
    assert progress_calls == 0

    # Piped stdin with real PTY output skips invoking post_show()
    monkeypatch.setenv("TERM", "xterm-256color")
    _speed_up_session(monkeypatch)
    post_show_calls = 0

    def post_show() -> SessionBrowseRequest | None:
        nonlocal post_show_calls
        post_show_calls += 1
        return None

    r_fd, w_fd = os.pipe()
    try:

        def action(console: Console, _master: int, _slave: int) -> None:
            monkeypatch.setattr(deck_terminal, "_keys_fd", lambda: r_fd)
            with cassette_progress(
                console,
                command="c2m make",
                post_show=post_show,
                skip_opening=True,
                env={},
            ) as tracker:
                tracker("parse", 2, 2)
                time.sleep(0.06)

        raw = _run_in_pty(160, 45, action)
    finally:
        os.close(r_fd)
        os.close(w_fd)

    assert post_show_calls == 0
    assert raw.count(tty_io.ALT_ENTER) == 1
    assert raw.endswith(tty_io.ALT_EXIT + tty_io.RESTORE_TTY)


def test_b1_zero_viewport_mismatches_between_cassette_and_show_alt_screen() -> None:
    cassette_size: Callable[[int, int], tuple[int, int]] = vars(deck_session)["_cassette_canvas_size"]
    target_size_for: Callable[..., tuple[int, int]] = vars(deck_terminal)["_target_size_for"]
    viewports = [(c, r) for c in range(140, 161) for r in range(40, 46)]
    assert len(viewports) == 126
    viewports.extend(((180, 42), (150, 50)))

    for cols, rows in viewports:
        cas_size = cassette_size(cols, rows)
        show_size = target_size_for(cols, rows, reserve_rows=0)
        assert cas_size == show_size, f"mismatch at {cols}x{rows}: {cas_size} != {show_size}"

    state = _sample_cassette_state(mode="done")
    snap = _sample_snapshot()
    for cols, rows in ((140, 40), (150, 42), (160, 42), (150, 45), (160, 45), (180, 42), (150, 50)):
        w, h = cassette_size(cols, rows)
        cas_cv = render_cassette(state, width=w, height=h)
        show_cv = render_show(snap, at=None, options=RenderOptions(width=w, height=h))
        assert (cas_cv.width, cas_cv.height) == (show_cv.width, show_cv.height) == (w, h)


def test_b2_paint_opening_frame_preserves_cjk_caption_and_right_border() -> None:
    caption = "c2m make 日本語テスト.pdf"
    sc = opening_scene.scene(opening_scene.Layout.FULL, seed=42, caption=caption)
    frame = opening_scene.frame(sc, None)
    canvas = cv.DeckCanvas(140, 40, fill_bg=pal.BG)
    ox, oy = 20, 10
    cv.paint_opening_frame(canvas, frame, x=ox, y=oy)

    _assert_all_rows_exact_cell_width(canvas)
    assert caption in canvas.text()

    bottom_row = oy + sc.height - 1
    right_corners = [
        col for col in range(ox, ox + sc.width) if canvas.ch[bottom_row * canvas.width + col] == "┛"
    ]
    assert len(right_corners) == 1
    right_border_col = right_corners[0]

    caption_rows = [
        row
        for row in range(oy, oy + sc.height)
        if caption
        in "".join(
            canvas.ch[row * canvas.width + col]
            for col in range(canvas.width)
            if not canvas.wide_trail[row * canvas.width + col]
        )
    ]
    assert len(caption_rows) == 1
    assert canvas.ch[caption_rows[0] * canvas.width + right_border_col] == "┃"


def test_b3_canvas_fill_oob_right_and_zero_width_on_wide_glyphs_safe() -> None:
    canvas = cv.DeckCanvas(10, 3, fill_bg=pal.BG)
    canvas.put(2, 1, "日本語AB")
    before = (
        list(canvas.ch),
        list(canvas.wide_lead),
        list(canvas.wide_trail),
    )

    # OOB right and zero/negative-width fills on lead and trail cells must be safe no-ops
    canvas.fill(10, 1, 5, 1, "X")
    canvas.fill(15, 0, 4, 3, "X")
    canvas.fill(2, 1, 0, 1, "X")
    canvas.fill(3, 1, 0, 1, "X")
    canvas.fill(4, 1, -2, 1, "X")
    canvas.fill(3, 1, 2, 0, "X")

    assert (canvas.ch, canvas.wide_lead, canvas.wide_trail) == before
    _assert_all_rows_exact_cell_width(canvas)

    # Partial fills intersecting wide glyph boundaries clean up both halves
    canvas.fill(3, 1, 2, 1, "Z")
    _assert_all_rows_exact_cell_width(canvas)
    canvas.fill(5, 1, 2, 1, "Y")
    _assert_all_rows_exact_cell_width(canvas)


def test_b4_nonfinite_floats_never_crash_and_negative_rate_keeps_forward_spin() -> None:
    base = _sample_cassette_state(mode="play")
    assert base.live_page is not None
    nan = float("nan")
    pos_inf = float("inf")
    neg_inf = float("-inf")

    for bad_now, bad_start, bad_rate, bad_wind, bad_flip, mode in (
        (nan, nan, nan, nan, nan, "play"),
        (pos_inf, neg_inf, pos_inf, pos_inf, pos_inf, "flip"),
        (neg_inf, pos_inf, neg_inf, neg_inf, neg_inf, "flip"),
    ):
        bad_elements = tuple(
            dataclasses.replace(el, left=bad_now, top=bad_start, right=bad_rate, bottom=bad_wind)
            for el in base.live_page.elements
        )
        bad_lp = dataclasses.replace(
            base.live_page,
            width_pt=bad_now,
            height_pt=bad_start,
            elements=bad_elements,
        )
        bad_stages = tuple(dataclasses.replace(st, duration_s=bad_rate) for st in base.stages)
        bad_state = dataclasses.replace(
            base,
            mode=mode,
            started_at=bad_start,
            now=bad_now,
            recent_rate=bad_rate,
            wind_frac=bad_wind,
            flip_progress=bad_flip,
            stages=bad_stages,
            live_page=bad_lp,
        )
        canvas = render_cassette(bad_state, width=CASSETTE_MIN_W, height=CASSETTE_MIN_H)
        _assert_all_rows_exact_cell_width(canvas)

    # Negative recent_rate clamps to 0.0 and never reverses reel spin
    zero_state = dataclasses.replace(base, mode="play", recent_rate=0.0, now=1020.0)
    neg_state = dataclasses.replace(base, mode="play", recent_rate=-50.0, now=1020.0)
    later_zero = dataclasses.replace(zero_state, now=1020.4)
    later_neg = dataclasses.replace(neg_state, now=1020.4)
    later_rew = dataclasses.replace(zero_state, mode="rew", now=1020.4)

    cv_zero = render_cassette(zero_state, width=CASSETTE_FULL_W, height=CASSETTE_FULL_H)
    cv_neg = render_cassette(neg_state, width=CASSETTE_FULL_W, height=CASSETTE_FULL_H)
    cv_later_zero = render_cassette(later_zero, width=CASSETTE_FULL_W, height=CASSETTE_FULL_H)
    cv_later_neg = render_cassette(later_neg, width=CASSETTE_FULL_W, height=CASSETTE_FULL_H)
    cv_later_rew = render_cassette(later_rew, width=CASSETTE_FULL_W, height=CASSETTE_FULL_H)

    assert cv_neg.ch == cv_zero.ch
    assert cv_later_neg.ch == cv_later_zero.ch
    layout = build_cassette_layout(CASSETTE_FULL_W, CASSETTE_FULL_H)
    assert _canvas_region_text(cv_later_neg, layout.reel_l) != _canvas_region_text(cv_neg, layout.reel_l)
    assert _canvas_region_text(cv_later_neg, layout.reel_l) != _canvas_region_text(
        cv_later_rew, layout.reel_l
    )


@pytest.mark.parametrize(
    ("width", "height"),
    [(CASSETTE_MIN_W, CASSETTE_MIN_H), (CASSETTE_FULL_W, CASSETTE_FULL_H)],
    ids=["min-140x40", "full-160x45"],
)
def test_b5_nfd_combining_zwj_emoji_and_ansi_keep_exact_row_cell_widths(
    width: int,
    height: int,
) -> None:
    base = _sample_cassette_state()
    assert base.live_page is not None
    nfd_name = "cafe\u0301_か\u3099.pdf"
    zwj_name = "team_👨‍👩‍👧‍👦_👩\u200d💻.pdf"
    ansi_name = "\x1b[31mred\x1b[0m\x07\r\n\t\x1b]0;title\x07clean.pdf"

    tricky = dataclasses.replace(
        base,
        command=f"c2m make {nfd_name} {zwj_name} {ansi_name}",
        active_doc=nfd_name,
        status_detail=f"{ansi_name} · {zwj_name} · {nfd_name}",
        docs=(
            CassetteDoc(nfd_name, 12, "pdf", "ja", "active"),
            CassetteDoc(zwj_name, 8, "pdf", "en", "done"),
            CassetteDoc(ansi_name, 4, "pdf", "en", "pending"),
        ),
        live_page=dataclasses.replace(base.live_page, doc_name=nfd_name),
        ticker=(CassetteTickerEntry("12:00:01", "PAR", f"{nfd_name} {zwj_name} {ansi_name}", "info"),),
    )

    canvas = render_cassette(tricky, width=width, height=height)
    _assert_all_rows_exact_cell_width(canvas)
    for forbidden in ("\x1b", "\x07", "\r", "\n"):
        assert forbidden not in canvas.ch
    assert "café_が" in canvas.text()


@pytest.mark.parametrize(
    ("width", "height"),
    [(CASSETTE_MIN_W, CASSETTE_MIN_H), (CASSETTE_FULL_W, CASSETTE_FULL_H)],
    ids=["min-140x40", "full-160x45"],
)
def test_b6_huge_page_counts_and_stage_counters_preserve_digits_and_borders(
    width: int,
    height: int,
) -> None:
    base = _sample_cassette_state()
    assert base.live_page is not None
    huge_stages = tuple(
        CassetteStage(
            index=idx,
            code=code,
            name=name,
            side=side,
            done=999_999_999,
            total=999_999_999,
            cached=999_999_999,
            failed=999_999_999 if idx == 6 else 0,
            duration_s=123_456.7,
            status="active" if idx == 5 else ("failed" if idx == 6 else "done"),
        )
        for idx, (code, name, side) in enumerate(STAGE_SPECS)
    )
    huge_state = dataclasses.replace(
        base,
        active_done=999_999_999,
        active_total=999_999_999,
        docs=(
            CassetteDoc("huge_corpus.pdf", 123_456_789, "pdf", "en", "active"),
            CassetteDoc("archive.pdf", 999_999_999_999, "pdf", "ja", "done"),
        ),
        stages=huge_stages,
        levels=CassetteLevels(
            pages=123_456_789,
            screens=999_999_999,
            blocks=999_999_999,
            elements=999_999_999,
            pairs=999_999_999,
            accepted=999_999_999,
        ),
        live_page=dataclasses.replace(base.live_page, page_no=123_456_789, total_pages=123_456_789),
    )

    layout = build_cassette_layout(width, height)
    canvas = render_cassette(huge_state, width=width, height=height)
    _assert_all_rows_exact_cell_width(canvas)
    for rect in (
        layout.manifest,
        layout.jcard,
        layout.tuner,
        layout.deck,
        layout.lcd,
        layout.levels,
        layout.live_page,
        layout.ticker,
    ):
        _assert_panel_borders_intact(canvas, rect)

    text = canvas.text()
    assert "123M" in text
    assert "999M/999M" in text


@pytest.mark.parametrize(
    ("width", "height"),
    [(CASSETTE_MIN_W, CASSETTE_MIN_H), (CASSETTE_FULL_W, CASSETTE_FULL_H)],
    ids=["min-140x40", "full-160x45"],
)
def test_b7_elapsed_clocks_above_999h59m_saturate_monotonically(
    width: int,
    height: int,
) -> None:
    layout = build_cassette_layout(width, height)
    cap_s = 999 * 3600 + 59 * 60
    cap_cv = render_cassette(_sample_cassette_state(elapsed_s=float(cap_s)), width=width, height=height)
    cap_lcd = _canvas_region_text(cap_cv, layout.lcd)

    for elapsed_s in (9_999_999.0, 10_000_860.0):
        canvas = render_cassette(_sample_cassette_state(elapsed_s=elapsed_s), width=width, height=height)
        _assert_all_rows_exact_cell_width(canvas)
        _assert_panel_borders_intact(canvas, layout.lcd)
        _assert_panel_borders_intact(canvas, layout.jcard)
        lines = canvas.text().splitlines()
        assert "T+ 999:59" in lines[0]
        assert "999:59" in _canvas_region_text(canvas, layout.jcard)
        lcd_region = _canvas_region_text(canvas, layout.lcd)
        assert "100h+" in lcd_region
        assert "HR" in lcd_region
        assert "59m" in lcd_region
        assert lcd_region == cap_lcd


def test_cassette_tracker_rewind_single_unit_export_verify_and_settle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = [1000.0]
    monkeypatch.setattr("chaos_to_model.cli.deck.telemetry.time.monotonic", lambda: clock[0])
    tracker = CassetteTracker(command="c2m make", profile="full")

    # Complete all 17 Side A + Side B stages through judge
    for idx, (_code, name, _side) in enumerate(STAGE_SPECS):
        tracker.on_stage_event(StageEvent(kind="stage_start", stage=name, done=0, total=2))
        clock[0] += 0.2
        tracker.on_stage_event(StageEvent(kind="stage_done", stage=name, done=2, total=2, duration_s=0.2))
        if idx == 13:
            clock[0] += FLIP_DURATION + 0.05
        tracker.snapshot()

    assert tracker.snapshot().wind_frac == pytest.approx(0.94)

    # Real `c2m make` emits single-unit export (0/1 -> 1/1) then verify (0/1 -> 1/1), then mark_settled()
    tracker("export", 0, 1)
    export_winds: list[float] = []
    for _ in range(5):
        clock[0] += 0.05
        snap = tracker.snapshot()
        assert snap.mode == "rew"
        export_winds.append(snap.wind_frac)
    assert export_winds[0] < 0.94
    assert all(export_winds[i + 1] < export_winds[i] for i in range(len(export_winds) - 1))

    tracker("export", 1, 1)
    tracker("verify", 0, 1)
    verify_winds: list[float] = []
    for _ in range(5):
        clock[0] += 0.05
        snap = tracker.snapshot()
        assert snap.mode == "rew"
        verify_winds.append(snap.wind_frac)
    assert verify_winds[0] < export_winds[-1]
    assert all(verify_winds[i + 1] < verify_winds[i] for i in range(len(verify_winds) - 1))

    tracker("verify", 1, 1)
    tracker.mark_settled(export_id="exp-1", can_show_rows=True)
    clock[0] += 0.05
    done = tracker.snapshot()
    assert done.mode == "done"
    assert done.wind_frac == pytest.approx(0.06)

    # Single-unit rewind observed immediately after completion (1/1) before mark_settled also settles to 0.06
    single = CassetteTracker(command="c2m export")
    single("export", 0, 1)
    assert single.snapshot().wind_frac == pytest.approx(0.94)
    clock[0] += 0.1
    assert single.snapshot().wind_frac < 0.94
    single("export", 1, 1)
    clock[0] += 0.05
    assert single.snapshot().wind_frac == pytest.approx(0.06)

    # Non-rewind pipeline run still settles at 0.94
    no_rew = CassetteTracker(command="c2m run")
    no_rew.on_stage_event(StageEvent(kind="stage_done", stage="judge", done=2, total=2))
    no_rew.mark_settled(can_show_rows=True)
    assert no_rew.snapshot().wind_frac == pytest.approx(0.94)


def _mirror_braille_cell(ch: str) -> str:
    code = ord(ch)
    if not (0x2800 <= code <= 0x28FF):
        return ch
    bits = code - 0x2800
    mirrored = (
        ((bits & 0x01) << 3)
        | ((bits & 0x08) >> 3)
        | ((bits & 0x02) << 3)
        | ((bits & 0x10) >> 3)
        | ((bits & 0x04) << 3)
        | ((bits & 0x20) >> 3)
        | ((bits & 0x40) << 1)
        | ((bits & 0x80) >> 1)
    )
    return chr(0x2800 + mirrored)


def test_render_cassette_cavity_symmetry_done_progress_and_stopping_rpm() -> None:
    # Recessed bottom trough cutout is 100% horizontally symmetric in both braille and blocks styles
    for width, height in ((CASSETTE_MIN_W, CASSETTE_MIN_H), (CASSETTE_FULL_W, CASSETTE_FULL_H)):
        layout = build_cassette_layout(width, height)
        win_x = layout.shell[0] + 2
        win_y = layout.shell[1] + 5
        win_w = layout.shell[2] - 4
        bot_row = win_y + layout.reel_l[3] - 1
        for style in ("braille", "blocks"):
            state = dataclasses.replace(
                _sample_cassette_state(mode="standby", reel=style),
                wind_frac=0.5,
                angle_l=0.0,
                angle_r=0.0,
            )
            scr = render_cassette(state, width=width, height=height)
            left_span = "".join(scr.ch[bot_row * width + win_x + col] for col in range(12))
            right_span = "".join(scr.ch[bot_row * width + win_x + win_w - 12 + col] for col in range(12))
            mirrored_right = "".join(_mirror_braille_cell(ch) for ch in reversed(right_span))
            assert left_span == mirrored_right, (
                f"asymmetric trough ({style} {width}x{height}): L={left_span!r} R={right_span!r}"
            )

    # Settled LOCKED deck renders 100.0 % full progress bar even when physical tape rewound to 0.06 or 0.74
    layout_full = build_cassette_layout(CASSETTE_FULL_W, CASSETTE_FULL_H)
    for rewound_wind, expected_shell_wind in ((0.06, "06%"), (0.74, "74%")):
        done_state = dataclasses.replace(_sample_cassette_state(mode="done"), wind_frac=rewound_wind)
        scr = render_cassette(done_state, width=CASSETTE_FULL_W, height=CASSETTE_FULL_H)
        prog_lines = _canvas_region_text(scr, layout_full.progress).splitlines()
        assert "100.0 %" in prog_lines[0]
        assert "░" not in prog_lines[1]
        assert expected_shell_wind in _canvas_region_text(scr, layout_full.deck)

    # Stopping mode displays decelerating RPM proportional to recent_rate and 0000 below 0.05 u/s
    stopping_base = _sample_cassette_state(mode="stopping")
    observed_rpms: list[int] = []
    for rate in (5.0, 2.8, 1.0, 0.5, 0.05, 0.04, 0.0):
        scr = render_cassette(
            dataclasses.replace(stopping_base, recent_rate=rate),
            width=CASSETTE_FULL_W,
            height=CASSETTE_FULL_H,
        )
        deck_txt = _canvas_region_text(scr, layout_full.deck)
        match = re.search(r"RPM (\d{3,4})", deck_txt)
        assert match is not None
        observed_rpms.append(int(match.group(1)))

    # Strictly decreasing across active braking rates, bounded below play RPM, and zero below 0.05
    active_rpms = observed_rpms[:5]
    assert active_rpms[0] < 112
    assert active_rpms[-1] > 0
    assert all(active_rpms[i] > active_rpms[i + 1] for i in range(len(active_rpms) - 1))
    assert observed_rpms[5:] == [0, 0]


@pytest.mark.parametrize(
    ("width", "height"),
    [(CASSETTE_MIN_W, CASSETTE_MIN_H), (CASSETTE_FULL_W, CASSETTE_FULL_H)],
    ids=["min-140x40", "full-160x45"],
)
def test_render_opening_boot_post_and_act2_retract(width: int, height: int) -> None:
    opening_sc = opening_scene.scene(opening_scene.Layout.FULL, seed=7, caption="c2m make raw/")
    state = BootScreenState(
        command="c2m make raw/ --profile e2e_mlx",
        checks=default_boot_checks(
            BootRuntimeInfo(
                sandbox=True,
                read_model="docling/mps",
                gen_model="Qwen3.8-27B",
                judge_model="gemma-4-26B-A4B-it",
                workspace_label="gutenberg-raw",
                profile="e2e_mlx",
                signer_fp="162c4f08af9868b9",
            )
        ),
        tape_note="tape in · 14 inputs · Side A (13 read/curate) -> Side B (4 write/check)",
    )

    # Phase 1 (progress=0.20): Boss Cabinet centered before lower bay extends
    solo, solo_rect = render_opening_boot(
        opening_scene.frame(opening_sc, opening_sc.end * 0.5),
        state,
        width=width,
        height=height,
        progress=0.20,
    )
    # Phase 2 (progress=0.47): unified lower cabinet rectangle is open and unfilled before POST fills
    unfilled, unfilled_rect = render_opening_boot(
        opening_scene.frame(opening_sc, None),
        state,
        width=width,
        height=height,
        progress=0.47,
    )
    # Phase 3 (progress=1.0): full POST + LOADING TAPE settled inside the unified cabinet
    settled, banner_rect = render_opening_boot(
        opening_scene.frame(opening_sc, None),
        state,
        width=width,
        height=height,
        progress=1.0,
    )
    assert solo_rect[1] > banner_rect[1]
    assert unfilled_rect == banner_rect
    assert banner_rect[1] <= 4
    full_rect = (0, 0, width, height)
    solo_txt = _canvas_region_text(solo, full_rect)
    unfilled_txt = _canvas_region_text(unfilled, full_rect)
    settled_txt = _canvas_region_text(settled, full_rect)
    assert "POST" not in solo_txt
    assert "POST" in unfilled_txt
    assert "TAPE LOADER" in unfilled_txt
    assert "AUTO RESUME" in unfilled_txt
    assert "TABLES" not in unfilled_txt
    assert "LOADING TAPE" not in unfilled_txt

    for token in (
        "SIGNAL DECK ONLINE",
        "POST",
        "workspace config",
        "8/8 LOADED",
        "SANDBOX",
        "TABLES",
        "on demand",
        "TAPE LOADER",
        "LOADING TAPE",
        "100.0%",
        "17 tracks",
        "AUTO RESUME",
    ):
        assert token in settled_txt
    assert "c2m doctor" not in settled_txt
    assert "8/8 OK" not in settled_txt
    assert "✓ ok" not in settled_txt

    # Act 2 opening_to_cassette rolls up POST while keeping Boss Cabinet intact, then unfolds DECK in-place
    target = render_cassette(_sample_cassette_state(mode="play"), width=width, height=height)
    plan = opening_to_cassette_plan(width, height, banner_rect=banner_rect)
    early = run_transition(settled, target, 0.14, plan, ltr=True)
    morph = run_transition(settled, target, 0.42, plan, ltr=True)
    mid = run_transition(settled, target, 0.50, plan, ltr=True)
    end = run_transition(settled, target, 1.00, plan, ltr=True)
    early_txt = _canvas_region_text(early, full_rect)
    morph_txt = _canvas_region_text(morph, full_rect)
    mid_txt = _canvas_region_text(mid, full_rect)
    assert "CHAOS" in early_txt or "SIGNAL DECK" in early_txt
    assert "BULKHEAD" in early_txt or "◎" in morph_txt
    assert "◎" in morph_txt
    assert "LOADING TAPE" not in mid_txt
    assert "workspace config" not in mid_txt
    assert "AUTO RESUME" not in mid_txt
    assert end.ch == target.ch
    assert end.fg == target.fg
    assert end.bg == target.bg


def test_cassette_magnetic_head_engaged_on_play_and_rec_only() -> None:
    layout = build_cassette_layout(CASSETTE_FULL_W, CASSETTE_FULL_H)
    sx, sy, sw, _sh = layout.shell
    center_x = sx + sw // 2
    trap_y = sy + 5 + layout.reel_l[3] + 2
    head_rows = (trap_y + 2, trap_y + 3)

    def _bay_bgs(mode: TransportMode, side: Literal["A", "B"] = "A") -> set[int]:
        st = dataclasses.replace(_sample_cassette_state(mode=mode), side=side)
        scr = render_cassette(st, width=CASSETTE_FULL_W, height=CASSETTE_FULL_H)
        return {scr.bg[r * scr.width + c] for r in head_rows for c in range(center_x - 4, center_x + 4)}

    play_bgs = _bay_bgs("play", "A")
    rec_bgs = _bay_bgs("rec", "B")
    standby_bgs = _bay_bgs("standby", "A")
    rew_bgs = _bay_bgs("rew", "B")

    assert pal.BODY in play_bgs
    assert pal.CYAN2 in play_bgs
    assert pal.CAS_VOID not in play_bgs
    assert pal.CAS_VOID not in rec_bgs
    assert rec_bgs != play_bgs
    assert standby_bgs == {pal.CAS_VOID}
    assert rew_bgs == {pal.CAS_VOID}

    rec_state = dataclasses.replace(_sample_cassette_state(mode="rec"), side="B")
    rec_scr = render_cassette(rec_state, width=CASSETTE_FULL_W, height=CASSETTE_FULL_H)
    rec_deck = _canvas_region_text(rec_scr, layout.deck)
    assert "● REC B" in rec_deck
    assert "METAL IV" in rec_deck
    assert "REC BIAS" in rec_deck

    # Active transport keys never fill their square with solid color; only border, text, and bar light up
    key_cases: tuple[tuple[TransportMode, int, int], ...] = (
        ("play", 0, pal.CYAN),
        ("rec", 2, pal.CORAL),
        ("rew", 3, pal.LILAC),
    )
    for mode, key_idx, expected_accent in key_cases:
        scr = render_cassette(
            _sample_cassette_state(mode=mode), width=CASSETTE_FULL_W, height=CASSETTE_FULL_H
        )
        kx, ky, kw, kh = layout.transport[key_idx]
        interior_bgs = {
            scr.bg[r * scr.width + c] for r in range(ky + 1, ky + kh - 1) for c in range(kx + 1, kx + kw - 1)
        }
        assert interior_bgs == {pal.PANEL}
        assert scr.fg[ky * scr.width + kx] == expected_accent
        led_row = ky + 3
        led_fgs = {
            scr.fg[led_row * scr.width + c]
            for c in range(kx + 1, kx + kw - 1)
            if scr.ch[led_row * scr.width + c] == "▬"
        }
        assert led_fgs == {expected_accent}


def test_cassette_session_act1_renders_post_and_loading_tape_in_pty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("chaos_to_model.cli.deck.session.ACT1_DURATION", 0.08)
    monkeypatch.setattr("chaos_to_model.cli.deck.session.ACT2_DURATION", 0.05)
    monkeypatch.setattr("chaos_to_model.cli.deck.session.SETTLE_HOLD_DURATION", 0.0)

    def _run_session(console: Console, _cols: int, _rows: int) -> None:
        cfg = SessionConfig(
            command="c2m make raw/",
            profile="e2e_mlx",
            sandbox=True,
            skip_opening=False,
            env={"TERM": "xterm-256color"},
        )
        with CassetteSession(console, cfg) as tracker:
            tracker.on_stage_event(StageEvent(kind="stage_start", stage="ingest", done=0, total=1))
            time.sleep(0.03)
            tracker.on_stage_event(
                StageEvent(kind="stage_done", stage="ingest", done=1, total=1, duration_s=0.03)
            )
            tracker.mark_settled(can_show_rows=False)

    raw = _run_in_pty(160, 45, _run_session)
    plain = _ANSI_ALL.sub("", raw)
    assert "POST" in plain
    assert "workspace config" in plain
    assert "c2m doctor" not in plain
    assert "✓ ok" not in plain
    assert "LOADING TAPE" in plain
    assert "17 tracks" in plain


def test_cassette_fft_hybrid_oled_gradient_banner_vu_ticks_and_verify_footer() -> None:
    layout = build_cassette_layout(CASSETTE_FULL_W, CASSETTE_FULL_H)
    fx, fy, fw, fh = layout.fft_win

    for mode in ("play", "rec", "rew", "done"):
        scr = render_cassette(
            _sample_cassette_state(mode=mode), width=CASSETTE_FULL_W, height=CASSETTE_FULL_H
        )
        full_txt = _canvas_region_text(scr, (0, 0, CASSETTE_FULL_W, CASSETTE_FULL_H))
        assert "FFT-22" in full_txt
        assert "FFT-24" not in full_txt

    # Active play/rec FFT window paints hybrid "▀" half-block OLED gradient cells (fg != bg)
    for mode in ("play", "rec"):
        scr = render_cassette(
            _sample_cassette_state(mode=mode), width=CASSETTE_FULL_W, height=CASSETTE_FULL_H
        )
        half_blocks = [
            (scr.fg[r * scr.width + c], scr.bg[r * scr.width + c])
            for r in range(fy + 1, fy + fh - 1)
            for c in range(fx + 1, fx + fw - 1)
            if scr.ch[r * scr.width + c] == "▀"
        ]
        assert half_blocks, f"expected hybrid '▀' OLED cells in FFT window for {mode}"
        assert any(fg != bg for fg, bg in half_blocks), f"expected vertical fg!=bg OLED gradient for {mode}"

    # LEVELS panel renders logarithmic VU scale ticks (-20 .. +3) across full and min viewports
    for width, height in ((CASSETTE_MIN_W, CASSETTE_MIN_H), (CASSETTE_FULL_W, CASSETTE_FULL_H)):
        vp_layout = build_cassette_layout(width, height)
        scr = render_cassette(_sample_cassette_state(mode="play"), width=width, height=height)
        levels_txt = _canvas_region_text(scr, vp_layout.levels)
        assert "-20" in levels_txt
        assert "+3" in levels_txt
        assert "dB" in levels_txt

    # Settled footer displays `v verify` when can_verify_export=True and omits it when False
    done_verify = dataclasses.replace(
        _sample_cassette_state(mode="done"),
        can_show_rows=True,
        can_verify_export=True,
    )
    status_both = _canvas_region_text(
        render_cassette(done_verify, width=CASSETTE_FULL_W, height=CASSETTE_FULL_H),
        layout.status,
    )
    assert "v verify" in status_both
    assert "i inspect" in status_both
    assert "q quit" in status_both

    done_verify_only = dataclasses.replace(done_verify, can_show_rows=False, can_verify_export=True)
    status_verify_only = _canvas_region_text(
        render_cassette(done_verify_only, width=CASSETTE_FULL_W, height=CASSETTE_FULL_H),
        layout.status,
    )
    assert "v verify" in status_verify_only
    assert "inspect" not in status_verify_only

    done_plain = dataclasses.replace(done_verify, can_show_rows=False, can_verify_export=False)
    status_plain = _canvas_region_text(
        render_cassette(done_plain, width=CASSETTE_FULL_W, height=CASSETTE_FULL_H),
        layout.status,
    )
    assert "verify" not in status_plain


def test_boot_scene_partial_progress_emits_subcell_eighth_blocks() -> None:
    opening_sc = opening_scene.scene(opening_scene.Layout.FULL, seed=11, caption="c2m make raw/")
    state = BootScreenState(
        command="c2m make raw/",
        checks=default_boot_checks(BootRuntimeInfo(workspace_label="demo")),
        tape_note="spooling manifest · arming deck",
    )
    eighth_blocks = set("▏▎▍▌▋▊▉")
    seen_subcells: set[str] = set()
    for step in range(1, 20):
        progress = 0.72 + step * 0.011
        canvas, _ = render_opening_boot(
            opening_scene.frame(opening_sc, None),
            state,
            width=CASSETTE_FULL_W,
            height=CASSETTE_FULL_H,
            progress=progress,
        )
        seen_subcells.update(ch for ch in canvas.ch if ch in eighth_blocks)
    assert seen_subcells, "expected subcell eighth-block glyphs during partial tape loader progress"


def test_boot_checks_reports_unconfined_workers_on_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("chaos_to_model.cli.deck.boot_scene.platform.system", lambda: "Linux")
    checks = {check.tag: check for check in default_boot_checks(BootRuntimeInfo(sandbox=True))}
    assert "unconfined" in checks["SANDBOX"].detail
    assert "denied" not in checks["SANDBOX"].detail


def test_cassette_session_settled_v_key_invokes_post_verify_and_browse_verify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    _speed_up_session(monkeypatch)
    monkeypatch.setattr(deck_session, "_SETTLE_KEY_TIMEOUT_S", 0.02)
    monkeypatch.setattr(deck_terminal, "PROVENANCE_SEAL_DURATION", 0.0)
    monkeypatch.setattr(deck_terminal, "_VERIFY_KEY_TIMEOUT_S", 0.02)

    verify_state = VerifyState(
        workspace_label="demo-ws",
        profile="public",
        export_dir="exports/public/abcdef0123456789",
        export_id="abcdef0123456789" * 4,
        signed_by="162c4f08af9868b9" * 4,
        verified_files=4,
        total_bytes=8192,
        signature_bytes=256,
        documents=3,
        works=3,
        chars=12_000,
        rows_total=9,
        rows_by_split={"train": 9},
        languages={"en": 12_000},
    )
    post_verify_calls = 0
    browse_calls: list[tuple[bool, bool]] = []
    real_browse_verify = deck_session.browse_verify

    def load_verify() -> VerifyState:
        nonlocal post_verify_calls
        post_verify_calls += 1
        return verify_state

    def spy_browse_verify(*args: Any, **kwargs: Any) -> Literal["quit", "back", "show"]:
        browse_calls.append((bool(kwargs.get("allow_back")), bool(kwargs.get("alt_screen"))))
        return real_browse_verify(*args, **kwargs)

    monkeypatch.setattr(deck_session, "browse_verify", spy_browse_verify)

    def action(console: Console, master: int, _slave: int) -> None:
        monkeypatch.setattr(deck_session, "keys_fd", console.file.fileno)
        monkeypatch.setattr(deck_terminal, "_keys_fd", console.file.fileno)
        monkeypatch.setattr(os, "tcgetpgrp", _same_pgrp)

        def send_keys() -> None:
            time.sleep(0.10)
            os.write(master, b"v")
            time.sleep(0.10)
            os.write(master, b"q")

        driver = threading.Thread(target=send_keys, daemon=True)
        driver.start()
        try:
            cfg = SessionConfig(
                command="c2m make raw/",
                profile="public",
                post_verify=load_verify,
                skip_opening=True,
                env={"TERM": "xterm-256color"},
            )
            with CassetteSession(console, cfg) as tracker:
                tracker.on_stage_event(StageEvent(kind="stage_start", stage="ingest", done=0, total=1))
                tracker.on_stage_event(
                    StageEvent(kind="stage_done", stage="ingest", done=1, total=1, duration_s=0.02)
                )
        finally:
            driver.join(timeout=3)

    raw = _run_in_pty(160, 45, action)
    plain = _ANSI_ALL.sub("", raw)
    assert post_verify_calls >= 1
    assert browse_calls == [(True, True)]
    assert "VERIFY & AUDIT" in plain
    assert "ECDSA VERIFIED" in plain
    assert raw.endswith(tty_io.ALT_EXIT + tty_io.RESTORE_TTY)


def test_make_preflight_rejects_nonempty_dir_and_bad_profile_before_progress(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    progress_calls = 0

    def spy_progress(**_kwargs: Any) -> Any:
        nonlocal progress_calls
        progress_calls += 1
        raise AssertionError("render.progress must not be entered on invalid make preflight")

    monkeypatch.setattr(render, "progress", spy_progress)

    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "notes.txt").write_text("existing user file", encoding="utf-8")
    monkeypatch.chdir(nonempty)
    res_nonempty = _CLI.invoke(app, ["make"])
    assert res_nonempty.exit_code == 2
    assert progress_calls == 0

    ws = tmp_path / "ws"
    Workspace.init(ws)
    res_bad_profile = _CLI.invoke(app, ["-w", str(ws), "make", "--profile", "bogus"])
    assert res_bad_profile.exit_code == 2
    assert progress_calls == 0


def test_live_scene_footer_labels_plain_output_and_telemetry_skips_rejected_qa_pairs(
    tmp_path: Path,
) -> None:
    live_txt = render_live(
        LiveDeckState(
            command="c2m make",
            active_stage="parse",
            stages=(LiveStageState("parse", 1, 2, 0.0, 1.0),),
            started_at=0.0,
            now=1.0,
            total_updates=1,
            recent_rate=1.0,
        ),
        width=120,
    ).text()
    assert "plain output" in live_txt
    assert "compact bar" not in live_txt

    ws_root = tmp_path / "telemetry_ws"
    _ws, accepted_pair = _seed_workspace(ws_root)
    tables = TableStore(ws_root)
    rejected_pair = accepted_pair.model_copy(
        update={
            "id": "f" * 64,
            "accepted": False,
            "answer": "",
            "short_answer": None,
            "created_at": accepted_pair.created_at + timedelta(seconds=60),
        }
    )
    tables.insert_if_absent("qa_pairs", [rejected_pair])

    tracker = CassetteTracker(command="c2m make", workspace_root=ws_root)
    assert tracker.poll_once()
    snap = tracker.snapshot()
    assert snap.live_page is not None
    assert snap.live_page.snapshot is not None
    assert snap.live_page.snapshot.row_full == accepted_pair.id
