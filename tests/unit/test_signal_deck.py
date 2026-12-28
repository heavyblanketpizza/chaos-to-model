from __future__ import annotations

import fcntl
import io
import os
import pty
import re
import select
import signal
import struct
import termios
import threading
import time
import zlib
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pytest
from PIL import Image
from rich.color import ColorSystem
from rich.console import Console
from typer.testing import CliRunner

from chaos_to_model.adapters.deck_media import (
    DeckBox,
    annotate_page_png,
    clear_kitty,
    encode_iterm2,
    encode_kitty,
    frame_asset_png,
)
from chaos_to_model.adapters.page_image import PageImage, load_raster_page_image, png_of
from chaos_to_model.cli import _tty as tty_io
from chaos_to_model.cli import render
from chaos_to_model.cli.app import app
from chaos_to_model.cli.deck import canvas as cv
from chaos_to_model.cli.deck import palette as pal
from chaos_to_model.cli.deck import perform_show
from chaos_to_model.cli.deck import terminal as deck_terminal
from chaos_to_model.cli.deck.fft_engine import RtaFftState
from chaos_to_model.cli.deck.live_scene import (
    LIVE_HEIGHT,
    LiveDeckState,
    LiveStageState,
    rail_index_for,
    render_live,
)
from chaos_to_model.cli.deck.session import SETTLE_HOLD_DURATION
from chaos_to_model.cli.deck.show_scene import (
    COMPACT_MIN_H,
    COMPACT_MIN_W,
    DURATION,
    FULL_MIN_H,
    FULL_MIN_W,
    NARROW_MIN_H,
    NARROW_MIN_W,
    RenderOptions,
    render_show,
)
from chaos_to_model.cli.deck.terminal import (
    BrowseRequest,
    ShowRequest,
    browse_show,
    can_live_deck,
    can_show_deck,
    deck_mode,
    inline_protocol,
    play_show,
)
from chaos_to_model.cli.deck.transition import (
    BROWSE_CASCADE_DURATION,
    CASCADE_DURATION,
    CASSETTE_TO_SHOW_DURATION,
    OPEN_CASCADE_DURATION,
    TRANSITION_NAME,
    cassette_to_show_plan,
    ledger_tile_cascade,
    run_transition,
)
from chaos_to_model.core.lineage import BBox, Lineage
from chaos_to_model.core.multimodal import AssetRole, NormBBox
from chaos_to_model.inspection.deck import (
    DeckCheck,
    DeckElement,
    DeckHop,
    DeckJudge,
    DeckSnapshot,
    DeckTextProof,
    DeckVisualProof,
    ProofMode,
)
from chaos_to_model.store.cas import ObjectStore
from chaos_to_model.store.rows import (
    Annotations,
    AssetRow,
    Check,
    ContextRow,
    DocumentRow,
    ElementRow,
    Evidence,
    FileRow,
    HeadRow,
    JudgmentRow,
    PageFeatures,
    PageRow,
    ParseRow,
    QaPairRow,
    Triage,
    make_object,
    utcnow,
)
from chaos_to_model.store.tables import TableStore
from chaos_to_model.workspace import Workspace

if TYPE_CHECKING:
    from collections.abc import Callable

_ANSI_CSI = re.compile(r"\x1b\[([?0-9;]*)([A-Za-z])")
_TOKEN = re.compile(r"\x1b\[([?0-9;]*)([A-Za-z])|\r|\n|.")
_DOC_SHA = "a" * 64
_ASSET_SHA = "b" * 64
_PRODUCER = "0" * 64
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_CLI = CliRunner()


def _sample_snapshot(
    *,
    mode: ProofMode = "dual",
    checks_count: int = 9,
    votes: tuple[int, int] | None = (3, 3),
    table: str = "qa_pairs",
    asset_path: Path | None = None,
) -> DeckSnapshot:
    visual = (
        DeckVisualProof(
            ref="#/pictures/43",
            asset_sha256=_ASSET_SHA,
            size_str="800\u00d7609 px",
            box_str="116,126→292,259 pt",
            norm_str="0.21,0.17→0.54,0.35",
            caption="그림 23. 한국산개구리(Rana coreana) 성체(좌)",
            y_frac=0.26,
            asset_path=asset_path,
        )
        if mode in ("dual", "visual_only")
        else None
    )
    text_proof = (
        DeckTextProof(
            ref="#/texts/465",
            quote="분포 : 전국(제주도 제외)",
            span_str="166..180",
            box_str="78,322→201,334 pt",
            precision="element",
            y_frac=0.44,
        )
        if mode in ("dual", "text_only")
        else None
    )
    checks = tuple(DeckCheck(name=f"check_{i}", passed=True) for i in range(checks_count))
    judged = votes is not None
    passed_votes, total_votes = votes if votes is not None else (0, 0)
    judge = DeckJudge(
        model="gemma-4-26B-A4B-it",
        verdict="SUPPORTED" if judged else "UNJUDGED",
        passed_votes=passed_votes,
        total_votes=total_votes,
        detail="The answer accurately matches the visual and textual provenance.",
        judged=judged,
    )
    hops = (
        DeckHop("pair", "d4205a8b66…", "cross_modal_bridge · sample 1 · ko", "Qwen3.8-27B-FP8"),
        DeckHop("context", "e384530678…", "p.40 · 7 blk + 1 fig", "contexts · v2"),
        DeckHop(
            "elements",
            "#/pictures/43 + #/texts/465",
            "text quote + figure proof",
            "docling · standard",
            highlight=True,
        ),
        DeckHop("page", "p.040 / 182", "538\u00d7737 pt · 2 boxed elements", "docling · pdf", highlight=True),
        DeckHop("file", "4d6c4642be…", "양서파충류.pdf", "c2m 0.1.0 · signed"),
    )
    elements = (
        DeckElement(
            ref="#/pictures/43",
            label="picture",
            text="한국산개구리 사진",
            left=115.0,
            top=126.0,
            right=292.0,
            bottom=259.0,
            active=visual is not None,
            tag="PROOF 1 · #/pictures/43" if visual is not None else "",
        ),
        DeckElement(
            ref="#/texts/465",
            label="text",
            text="분포 : 전국(제주도 제외)",
            left=78.0,
            top=322.0,
            right=400.0,
            bottom=340.0,
            active=text_proof is not None,
            tag="PROOF 2 · #/texts/465" if text_proof is not None else "",
        ),
    )
    return DeckSnapshot(
        table=table,
        row_id="d4205a8b66662830",
        row_full="d4205a8b66662830" + "0" * 48,
        doc_sha256=_DOC_SHA,
        filename="2023_생물분류_현장종사자_역량강화_교재_양서파충류.pdf",
        short_file="2023_생물분류_양서파충류.pdf",
        media_type="pdf",
        recipe="cross_modal_bridge" if mode == "dual" else "contrastive_abstain",
        language="ko",
        language_confidence=0.99,
        signed=True,
        signer="162c4f08af9868b9",
        question="한국산개구리의 분포 지역과 등면 무늬 색상은 무엇인가?",
        answer="한국산개구리는 전국(제주도 제외)에 분포하며 등면에 어두운 갈색 무늬가 있다.",
        key_summary="전국(제주도 제외), 갈색 바탕 어두운 갈색 무늬",
        generator_model="Qwen3.8-27B-FP8",
        proof_mode=mode,
        visual_proof=visual,
        text_proof=text_proof,
        checks=checks,
        judge=judge,
        hops=hops,
        breadcrumb="pair → context → elements+asset → page → file",
        page_no=40,
        total_pages=182,
        printed_page="p.040",
        subject_heading="⑳ 한국산개구리 Rana coreana",
        width_pt=538.0,
        height_pt=737.0,
        route_short="docling · standard",
        page_engine="docling · pdf",
        elements=elements,
        stage_index=16,
        can_render_page=True,
    )


def _apply_csi(params: str, cmd: str, row: int, col: int, bounds: tuple[int, int]) -> tuple[int, int]:
    if params.startswith("?"):
        return row, col
    width, height = bounds
    n = int(params) if params.isdigit() else 1
    if cmd == "A":
        return max(0, row - n), col
    if cmd == "B":
        return min(height, row + n), col
    if cmd == "G":
        return row, max(0, min(width - 1, n - 1))
    return row, col


def _replay_ansi(stream: str, width: int, height: int) -> list[str]:
    grid: list[list[str]] = [[" "] * width for _ in range(height + 1)]
    trail: list[list[bool]] = [[False] * width for _ in range(height + 1)]
    row, col = height, 0
    for match in _TOKEN.finditer(stream):
        tok = match.group(0)
        if tok.startswith("\x1b["):
            row, col = _apply_csi(match.group(1), match.group(2), row, col, (width, height))
        elif tok == "\r":
            col = 0
        elif tok == "\n":
            row = min(height, row + 1)
        else:
            w = 2 if cv.is_wide(tok) else 1
            if 0 <= row < height and col + w <= width:
                grid[row][col] = tok
                trail[row][col] = False
                if w == 2:
                    grid[row][col + 1] = " "
                    trail[row][col + 1] = True
                col += w
    return ["".join(grid[r][c] for c in range(width) if not trail[r][c]).rstrip() for r in range(height)]


def _same_pgrp(_fd: int) -> int:
    return os.getpgrp()


def _run_in_pty(
    width: int,
    height: int,
    action: Callable[[Console], None],
    *,
    feed: bytes = b"",
    feed_delay: float = 0.05,
) -> str:
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", height, width, 0, 0))
    received = bytearray()
    done = threading.Event()

    def watch() -> None:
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

    def feeder() -> None:
        if feed:
            time.sleep(feed_delay)
            for byte in feed:
                os.write(master, bytes([byte]))
                time.sleep(0.04)

    watcher = threading.Thread(target=watch)
    watcher.start()
    writer = threading.Thread(target=feeder)
    writer.start()
    try:
        with os.fdopen(os.dup(slave), "w", encoding="utf-8") as stream:
            console = Console(
                file=stream, width=width, height=height, force_terminal=True, soft_wrap=True, emoji=False
            )
            action(console)
            stream.flush()
    finally:
        writer.join(timeout=5)
        os.close(slave)
        done.set()
        watcher.join(timeout=5)
        os.close(master)
    return received.decode("utf-8", errors="replace")


@pytest.mark.parametrize(
    ("width", "height"),
    [
        (FULL_MIN_W, FULL_MIN_H),
        (COMPACT_MIN_W, COMPACT_MIN_H),
        (NARROW_MIN_W, NARROW_MIN_H),
    ],
    ids=["full-160x45", "compact-120x36", "narrow-80x23"],
)
@pytest.mark.parametrize("mode", ["dual", "visual_only", "text_only", "metadata"])
def test_render_show_fits_all_viewports_and_proof_modes_with_cjk_safety(
    width: int, height: int, mode: ProofMode
) -> None:
    snap = _sample_snapshot(
        mode=mode,
        checks_count=6 if mode == "visual_only" else 9,
        votes=(2, 3) if mode == "visual_only" else (3, 3),
    )
    canvas = render_show(snap, at=None, options=RenderOptions(width=width, height=height))
    assert canvas.width == width
    assert canvas.height == height
    assert canvas.slots == []
    lines = canvas.text().splitlines()
    assert len(lines) == height
    for line in lines:
        assert cv.cell_w(line) <= width, f"line overflow ({cv.cell_w(line)} > {width}): {line!r}"
    full_text = "\n".join(lines)
    assert snap.row_id in full_text
    assert "한국산개구리" in full_text
    if mode == "visual_only" and width >= FULL_MIN_W:
        assert "VISUAL PROOF ONLY" in full_text
        assert "2/3" in full_text
        assert "6/6" in full_text
    if mode == "dual" and width >= FULL_MIN_W:
        assert "PROOF 2" in full_text
        assert "9/9" in full_text
        assert "3/3" in full_text


def test_render_show_is_deterministic_and_converges_cleanly_at_rest() -> None:
    snap = _sample_snapshot(mode="dual")
    opts = RenderOptions(width=FULL_MIN_W, height=FULL_MIN_H)
    at_end = render_show(snap, at=DURATION, options=opts)
    at_rest = render_show(snap, at=None, options=opts)
    at_late = render_show(snap, at=99.0, options=opts)
    assert at_end.text() == at_rest.text() == at_late.text()
    early = render_show(snap, at=0.25, options=opts)
    assert early.text() != at_rest.text()
    assert "SEEKING" in early.text()
    assert "LOCKED" in at_rest.text()


def test_render_show_registers_inline_image_slots_only_when_enabled(tmp_path: Path) -> None:
    fake_asset = tmp_path / "fig.png"
    fake_asset.write_bytes(_PNG_SIG)
    snap = _sample_snapshot(mode="dual", asset_path=fake_asset)
    with_images = render_show(
        snap, at=None, options=RenderOptions(width=FULL_MIN_W, height=FULL_MIN_H, inline_images=True)
    )
    without_images = render_show(
        snap, at=None, options=RenderOptions(width=FULL_MIN_W, height=FULL_MIN_H, inline_images=False)
    )
    assert {slot.kind for slot in with_images.slots} == {"page", "crop"}
    assert without_images.slots == []
    assert "★ #/pictures/43" in without_images.text()


def test_differential_strokes_and_pen_downgrades_preserve_cjk_grid() -> None:
    snap = _sample_snapshot(mode="dual")
    opts = RenderOptions(width=FULL_MIN_W, height=FULL_MIN_H)
    frames = [render_show(snap, at=t, options=opts) for t in (0.15, 0.9, 1.8, 2.5, DURATION)]
    pen = cv.DeckPen(ColorSystem.TRUECOLOR)
    chunks: list[str] = []
    prev: cv.DeckCanvas | None = None
    for current in frames:
        chunks.append(cv.strokes(prev, current, pen))
        prev = current
    replayed = _replay_ansi("".join(chunks), FULL_MIN_W, FULL_MIN_H)
    expected = frames[-1].text().splitlines()
    assert replayed == expected

    for system, marker in (
        (ColorSystem.TRUECOLOR, "38;2;"),
        (ColorSystem.EIGHT_BIT, "38;5;"),
        (ColorSystem.STANDARD, "\x1b["),
        (None, ""),
    ):
        downgraded = cv.strokes(None, frames[-1], cv.DeckPen(system))
        if system is None:
            assert "\x1b[0;" not in downgraded
        else:
            assert marker in downgraded


def test_rail_index_maps_all_real_pipeline_stages() -> None:
    expected = {
        "ingest": 0,
        "profile": 1,
        "screen": 2,
        "parse": 3,
        "escalate": 4,
        "flatten": 5,
        "assets": 5,
        "figures": 5,
        "compose": 6,
        "language": 7,
        "pii": 8,
        "quality": 9,
        "sketch": 10,
        "catalog": 11,
        "cluster": 12,
        "contexts": 13,
        "synthesize": 14,
        "vet": 15,
        "judge": 16,
    }
    for stage, idx in expected.items():
        assert rail_index_for(stage) == idx
    assert rail_index_for("1/2 judge") == 16


def test_render_live_displays_crown_stage_counters_and_ledger() -> None:
    state = LiveDeckState(
        command="c2m make --profile research",
        active_stage="parse",
        stages=(
            LiveStageState("ingest", 12, 12, 0.0, 0.8, finished=True),
            LiveStageState("parse", 5, 12, 0.8, 2.0, finished=False),
        ),
        started_at=0.0,
        now=2.0,
        total_updates=18,
        recent_rate=6.0,
    )
    canvas = render_live(state, width=156)
    assert canvas.height == LIVE_HEIGHT
    text = canvas.text()
    assert "SIGNAL DECK" in text
    assert "c2m make --profile research" in text
    assert "ACTIVE STAGE · PARSE" in text
    assert "5/12" in text
    assert "ING" in text
    assert "JDG" in text


def test_live_progress_is_thread_safe_and_cleans_up_in_real_pty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("C2M_DECK", "auto")
    monkeypatch.delenv("CI", raising=False)
    barrier = threading.Barrier(16)

    def run_live(console: Console) -> None:
        monkeypatch.setattr(render, "err", console)
        assert can_live_deck(console)
        with render.progress(command="c2m make") as on_progress:

            def worker(idx: int) -> None:
                barrier.wait(timeout=5)
                on_progress("parse", idx, 16)

            with ThreadPoolExecutor(max_workers=16) as pool:
                futures = [pool.submit(worker, i) for i in range(1, 17)]
                for future in futures:
                    future.result(timeout=5)
            on_progress("judge", 4, 10)
            time.sleep(0.12)

    raw = _run_in_pty(132, 32, run_live)
    plain = _ANSI_CSI.sub("", raw)
    assert "SIGNAL DECK" in plain
    assert "4/10" in plain
    assert raw.endswith("\x1b[0m\x1b[?25h\x1b[?2026l") or "\x1b[?25h" in raw


def test_protocol_and_mode_detection_honors_env_and_tmux() -> None:
    assert inline_protocol({"KITTY_WINDOW_ID": "1"}) == "kitty"
    assert inline_protocol({"TERM_PROGRAM": "ghostty"}) == "kitty"
    assert inline_protocol({"TERM_PROGRAM": "iTerm.app"}) == "iterm"
    assert inline_protocol({"TERM_PROGRAM": "WezTerm"}) == "iterm"
    assert inline_protocol({"KITTY_WINDOW_ID": "1", "TMUX": "tmux-session-1"}) == "none"
    assert inline_protocol({"KITTY_WINDOW_ID": "1", "TMUX": "tmux-session-1"}, force=True) == "kitty"
    assert inline_protocol({"KITTY_WINDOW_ID": "1", "C2M_INLINE_IMAGES": "off"}) == "none"
    assert inline_protocol({"C2M_INLINE_IMAGES": "iterm"}) == "iterm"
    assert inline_protocol({}) == "none"

    assert deck_mode({"C2M_DECK": "off"}) == "off"
    assert deck_mode({"C2M_DECK": "plain"}) == "plain"
    assert deck_mode({"C2M_DECK": "static"}) == "static"
    assert deck_mode({"C2M_DECK": "live"}) == "live"
    assert deck_mode({}) == "auto"

    plain_console = Console(file=io.StringIO(), width=160, height=45, force_terminal=False)
    assert not can_show_deck(plain_console)
    assert can_show_deck(plain_console, force=True)
    assert not can_show_deck(plain_console, force=False)


def test_interactive_browse_show_navigates_rows_toggles_images_and_inspects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    snap1 = _sample_snapshot(mode="dual")
    snap2 = replace(
        snap1,
        row_id="0d0d388c6afff87e",
        row_full="0d0d388c6afff87e" + "1" * 48,
        page_no=59,
        proof_mode="visual_only",
        text_proof=None,
    )
    rows = {snap1.row_full: snap1, snap2.row_full: snap2}
    inspected: list[str] = []

    def run_browser(console: Console) -> None:
        monkeypatch.setattr("chaos_to_model.cli.deck.terminal._keys_fd", console.file.fileno)
        monkeypatch.setattr(os, "tcgetpgrp", _same_pgrp)
        browse_show(
            BrowseRequest(
                snapshot=snap1,
                console=console,
                row_ids=(snap1.row_full, snap2.row_full),
                load_snapshot=rows.__getitem__,
                on_inspect=lambda s: inspected.append(s.row_id) or None,
                images=False,
            ),
            env={},
        )

    raw = _run_in_pty(160, 46, run_browser, feed=b"jeiq", feed_delay=0.06)
    screen = "\n".join(_replay_ansi(raw, 160, 45))
    assert "0d0d388c6afff87e" in screen
    assert "VISUAL PROOF ONLY" in screen
    assert "p.059/182" in screen
    assert inspected == ["0d0d388c6afff87e"]
    assert "\x1b[?25h" in raw

    raw_back = _run_in_pty(160, 46, run_browser, feed=b"jkq", feed_delay=0.06)
    screen_back = "\n".join(_replay_ansi(raw_back, 160, 45))
    assert "d4205a8b66662830" in screen_back
    assert "PROOF 2" in screen_back


def test_play_show_renders_clean_still_on_non_tty() -> None:
    buf = io.StringIO()
    console = Console(file=buf, width=160, height=46, force_terminal=False, soft_wrap=True, emoji=False)
    play_show(ShowRequest(snapshot=_sample_snapshot(mode="dual"), console=console, still=True))
    out = buf.getvalue()
    assert "SIGNAL DECK" in out
    assert "d4205a8b66662830" in out

    buf2 = io.StringIO()
    console2 = Console(file=buf2, width=160, height=46, force_terminal=False, soft_wrap=True, emoji=False)
    perform_show(ShowRequest(snapshot=_sample_snapshot(mode="dual"), console=console2, still=True))
    assert "d4205a8b66662830" in buf2.getvalue()


def test_deck_media_annotates_frames_and_encodes_kitty_and_iterm2() -> None:
    rgb = bytes([240, 238, 232] * (80 * 100))
    page = PageImage(width=80, height=100, rgb=rgb, page_width=400.0, page_height=500.0, dpi=72.0)
    boxes = (
        DeckBox("#/pictures/1", "picture", 40.0, 50.0, 220.0, 200.0, active=True, tag="PROOF 1"),
        DeckBox("#/texts/2", "text", 40.0, 220.0, 360.0, 300.0, active=False),
    )
    annotated = annotate_page_png(page, boxes, max_width=240, max_height=300)
    assert annotated.startswith(_PNG_SIG)

    raw_png = png_of(page)
    framed = frame_asset_png(raw_png, max_width=160, max_height=120, label="PROOF 1")
    assert framed is not None
    assert framed.startswith(_PNG_SIG)
    assert frame_asset_png(b"not an image", max_width=100, max_height=100) is None

    kitty = encode_kitty(annotated, cols=40, rows=20, image_id=7)
    assert kitty.startswith("\x1b_Ga=T,f=100,i=7,c=40,r=20,q=2,m=")
    assert kitty.endswith("\x1b\\")
    assert clear_kitty() == "\x1b_Ga=d,d=A,q=2\x1b\\"

    iterm = encode_iterm2(annotated, cols=40, rows=20)
    assert iterm.startswith("\x1b]1337;File=inline=1;")
    assert "width=40;height=20;preserveAspectRatio=1:" in iterm
    assert iterm.endswith("\x07")


def _seed_deck_workspace(root: Path) -> tuple[Workspace, QaPairRow]:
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
        size=1024,
        triage=Triage(verdict="accepted", reason=None, detail=None),
        page_count=10,
        pdf_permissions=None,
    )
    file_row = make_object(
        FileRow,
        producer=_PRODUCER,
        lineage=lineage,
        path="raw/field_guide.pdf",
        size=1024,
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
        checks=(
            Check(name="finished", passed=True, detail=None),
            Check(name="evidence", passed=True, detail=None),
        ),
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
        verdict=Check(name="supported", passed=True, detail="Matches caption and quote."),
        generation_id="jg1",
        votes=(
            Check(name="supported", passed=True, detail="ok"),
            Check(name="supported", passed=True, detail="ok"),
            Check(name="supported", passed=False, detail="nit"),
        ),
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


def test_workspace_deck_snapshot_and_cli_show_flags(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    ws, pair_row = _seed_deck_workspace(root)

    snap = ws.deck_snapshot(pair_row.id[:12])
    assert snap.table == "qa_pairs"
    assert snap.proof_mode == "dual"
    assert snap.page_no == 3
    assert snap.total_pages == 10
    assert snap.visual_proof is not None
    assert snap.visual_proof.ref == "#/pictures/1"
    assert snap.text_proof is not None
    assert snap.text_proof.ref == "#/texts/2"
    assert snap.judge.passed_votes == 2
    assert snap.judge.total_votes == 3
    assert len(snap.hops) == 5

    crop = ws.deck_crop_png(snap)
    assert crop is not None
    assert crop.startswith(_PNG_SIG)
    assert ws.deck_row_ids("qa_pairs") == (pair_row.id,)

    doc_snap = ws.deck_snapshot(_DOC_SHA[:10])
    assert doc_snap.table == "documents"
    assert doc_snap.short_file == "field_guide.pdf"

    deck_res = _CLI.invoke(
        app, ["-w", str(root), "show", pair_row.id[:12], "--deck", "--still", "--no-images"]
    )
    assert deck_res.exit_code == 0, deck_res.output
    assert "Where is the pictured frog found?" in deck_res.output
    assert "LINEAGE" in deck_res.output

    plain_res = _CLI.invoke(app, ["-w", str(root), "show", pair_row.id[:12], "--plain"])
    assert plain_res.exit_code == 0, plain_res.output
    assert plain_res.output.lstrip().startswith("qa_pairs")


def test_workspace_deck_page_png_annotates_scanned_image_pages(tmp_path: Path) -> None:
    root = tmp_path / "ws_img"
    ws = Workspace.init(root)
    tables = TableStore(root)
    objects = ObjectStore(root)

    page_w, page_h = 200, 300
    raw_page_png = png_of(
        PageImage(
            width=page_w,
            height=page_h,
            rgb=bytes([245, 240, 226] * (page_w * page_h)),
            page_width=float(page_w),
            page_height=float(page_h),
            dpi=72.0,
        )
    )
    doc_sha = objects.put_bytes(raw_page_png)
    lineage = Lineage(sources=(), steps=())

    parse_row = make_object(
        ParseRow,
        producer=_PRODUCER,
        lineage=lineage,
        doc_sha256=doc_sha,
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
        doc_sha256=doc_sha,
        media_type="png",
        size=len(raw_page_png),
        triage=Triage(verdict="accepted", reason=None, detail=None),
        page_count=1,
        pdf_permissions=None,
    )
    file_row = make_object(
        FileRow,
        producer=_PRODUCER,
        lineage=lineage,
        path="raw/almanach_1789.png",
        size=len(raw_page_png),
        mtime_ns="1",
        doc_sha256=doc_sha,
        edition_sha256=None,
    )
    page_row = make_object(
        PageRow,
        producer=_PRODUCER,
        lineage=lineage,
        doc_sha256=doc_sha,
        page_no=1,
        width_pt=float(page_w),
        height_pt=float(page_h),
        rotation=0,
        features=PageFeatures(
            char_count=96,
            text_area_ratio=0.35,
            image_area_ratio=0.4,
            image_count=1,
            replacement_char_ratio=0.0,
            script_hist=(),
            invisible_chars=0,
            offpage_chars=0,
            tiny_font_chars=0,
        ),
        flags=(),
        route="standard",
        route_reason="scanned-image",
    )
    el_pic = make_object(
        ElementRow,
        producer=_PRODUCER,
        lineage=lineage,
        parse_id=parse_row.id,
        doc_sha256=doc_sha,
        page_no=1,
        seq=1,
        self_ref="#/pictures/0",
        parent_ref=None,
        label="picture",
        content_layer="body",
        text="",
        level=None,
        html=None,
        latex=None,
        bbox=BBox(l=20.0, t=20.0, r=180.0, b=140.0),
        bbox_precision="element",
        char_span=None,
        picture_ref=None,
    )
    el_txt = make_object(
        ElementRow,
        producer=_PRODUCER,
        lineage=lineage,
        parse_id=parse_row.id,
        doc_sha256=doc_sha,
        page_no=1,
        seq=2,
        self_ref="#/texts/0",
        parent_ref=None,
        label="text",
        content_layer="body",
        text="UN ALMANACH DES MUSES DE 1789",
        level=None,
        html=None,
        latex=None,
        bbox=BBox(l=40.0, t=160.0, r=180.0, b=240.0),
        bbox_precision="element",
        char_span=(0, 29),
        picture_ref=None,
    )
    tables.insert_if_absent("documents", [doc_row])
    tables.insert_if_absent("files", [file_row])
    tables.insert_if_absent("pages", [page_row])
    tables.insert_if_absent("parses", [parse_row])
    tables.insert_if_absent("elements", [el_pic, el_txt])
    now = utcnow()
    tables.upsert_heads(
        [
            HeadRow(entity="document", key=doc_sha, producer=_PRODUCER, run_id="r1", updated_at=now),
            HeadRow(entity="pages", key=doc_sha, producer=_PRODUCER, run_id="r1", updated_at=now),
            HeadRow(entity="parse", key=doc_sha, producer=_PRODUCER, run_id="r1", updated_at=now),
            HeadRow(entity="elements", key=parse_row.id, producer=_PRODUCER, run_id="r1", updated_at=now),
        ]
    )

    snap = ws.deck_snapshot(doc_sha[:12])
    assert snap.media_type == "png"
    assert snap.can_render_page is True
    assert len(snap.elements) == 2

    annotated = ws.deck_page_png(snap, max_width=200, max_height=300)
    assert annotated is not None
    assert annotated.startswith(_PNG_SIG)
    with Image.open(io.BytesIO(annotated)) as img:
        rgb = img.convert("RGB")
        assert rgb.size == (200, 300)
        raw = rgb.tobytes()
        colors = {raw[i : i + 3] for i in range(0, len(raw), 3)}
        assert bytes((245, 240, 226)) in colors
        assert len(colors) > 3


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


def test_ledger_tile_cascade_endpoints_and_determinism(tmp_path: Path) -> None:
    assert TRANSITION_NAME == "Ledger Tile Cascade"
    assert pytest.approx(1.85) == CASCADE_DURATION
    assert OPEN_CASCADE_DURATION > 0.0
    assert BROWSE_CASCADE_DURATION == 0.0
    fake_asset = tmp_path / "fig.png"
    fake_asset.write_bytes(_PNG_SIG)
    opts = RenderOptions(width=FULL_MIN_W, height=FULL_MIN_H, inline_images=True)
    old_c = render_show(_sample_snapshot(mode="dual", asset_path=fake_asset), at=None, options=opts)
    new_c = render_show(_sample_snapshot(mode="visual_only", asset_path=fake_asset), at=None, options=opts)

    at_start = ledger_tile_cascade(old_c, new_c, 0.0)
    assert at_start.ch == old_c.ch
    assert at_start.fg == old_c.fg
    assert at_start.bg == old_c.bg
    assert at_start.slots == old_c.slots

    from_blank = ledger_tile_cascade(None, new_c, 0.0)
    assert all(ch == " " for ch in from_blank.ch)
    assert all(bg == pal.BG for bg in from_blank.bg)

    at_end = ledger_tile_cascade(old_c, new_c, 1.0)
    assert at_end is new_c
    assert at_end.slots == new_c.slots

    mid_a = ledger_tile_cascade(old_c, new_c, 0.454, ltr=True)
    mid_b = ledger_tile_cascade(old_c, new_c, 0.454, ltr=True)
    assert mid_a.ch == mid_b.ch
    assert mid_a.fg == mid_b.fg
    assert mid_a.bg == mid_b.bg
    assert mid_a.bold == mid_b.bold


@pytest.mark.parametrize(
    ("width", "height"),
    [
        (FULL_MIN_W, FULL_MIN_H),
        (COMPACT_MIN_W, COMPACT_MIN_H),
        (NARROW_MIN_W, NARROW_MIN_H),
    ],
    ids=["full-160x45", "compact-120x36", "narrow-80x23"],
)
@pytest.mark.parametrize("ltr", [True, False], ids=["ltr", "rtl"])
def test_ledger_tile_cascade_cjk_safety_and_ansi_replay(width: int, height: int, ltr: bool) -> None:
    opts = RenderOptions(width=width, height=height)
    old_c = render_show(_sample_snapshot(mode="dual"), at=None, options=opts)
    new_c = render_show(_sample_snapshot(mode="visual_only"), at=None, options=opts)
    pen = cv.DeckPen(ColorSystem.TRUECOLOR)

    chunks: list[str] = []
    prev: cv.DeckCanvas | None = None
    for progress in (0.0, 0.14, 0.28, 0.454, 0.62, 0.78, 0.92, 1.0):
        frame = ledger_tile_cascade(old_c, new_c, progress, ltr=ltr)
        assert frame.width == width
        assert frame.height == height
        _assert_cjk_pairs_intact(frame)
        for line in frame.text().splitlines():
            assert cv.cell_w(line) <= width
        chunks.append(cv.strokes(prev, frame, pen))
        prev = frame

    replayed = _replay_ansi("".join(chunks), width, height)
    assert replayed == new_c.text().splitlines()


def test_ledger_tile_cascade_draws_tiles_diamonds_bridge_and_perimeters() -> None:
    opts = RenderOptions(width=FULL_MIN_W, height=FULL_MIN_H)
    old_c = render_show(_sample_snapshot(mode="dual"), at=None, options=opts)
    new_c = render_show(_sample_snapshot(mode="visual_only"), at=None, options=opts)

    hero = ledger_tile_cascade(old_c, new_c, 0.84 / CASCADE_DURATION, ltr=True)
    assert hero.ch.count("◈") >= 6
    tile_cells = [
        idx
        for idx, ch in enumerate(hero.ch)
        if ch in ("█", "▓") and hero.fg[idx] != pal.BG and idx >= FULL_MIN_W * 5
    ]
    assert len(tile_cells) >= 24
    row4_base = 4 * FULL_MIN_W
    bridge_glyphs = [hero.ch[row4_base + col] for col in range(28, 96)]
    assert any(ch in ("━", "─") for ch in bridge_glyphs)
    assert "◈" in [hero.ch[row4_base + col] for col in range(26, 98)]
    late = ledger_tile_cascade(old_c, new_c, 1.18 / CASCADE_DURATION, ltr=True)
    assert any(ch in ("╭", "╮", "╰", "╯") for ch in late.ch)
    assert late.text() != hero.text()
    assert late.text() != new_c.text()


def test_ledger_tile_cascade_void_ticks_never_corrupt_wide_cjk_trail_cells() -> None:
    old_c = cv.DeckCanvas(FULL_MIN_W, FULL_MIN_H, fill_bg=pal.BG)
    new_c = cv.DeckCanvas(FULL_MIN_W, FULL_MIN_H, fill_bg=pal.BG)
    for canvas in (old_c, new_c):
        for col in range(3, 94, 2):
            canvas.put(col, 6, "한", pal.ICE, pal.PANEL)

    frame = ledger_tile_cascade(old_c, new_c, 0.25 / CASCADE_DURATION, ltr=True)
    _assert_cjk_pairs_intact(frame)
    row6 = 6 * FULL_MIN_W
    assert frame.ch[row6 + 44] == "·"
    for tick_col in (4, 14, 24):
        assert frame.ch[row6 + tick_col - 1] == "한"
        assert frame.wide_lead[row6 + tick_col - 1]
        assert frame.wide_trail[row6 + tick_col]
        assert frame.ch[row6 + tick_col] == " "


@pytest.mark.parametrize(
    ("width", "height"),
    [(COMPACT_MIN_W, COMPACT_MIN_H), (NARROW_MIN_W, NARROW_MIN_H)],
    ids=["compact-120x36", "narrow-80x23"],
)
@pytest.mark.parametrize("table", ["assets", "documents"])
def test_non_qa_rows_render_cleanly_in_compact_and_narrow_layouts(
    tmp_path: Path, width: int, height: int, table: str
) -> None:
    ws, _ = _seed_deck_workspace(tmp_path / f"ws-{table}-{width}")
    row_id = ws.deck_row_ids(table)[0] if table == "assets" else _DOC_SHA[:10]
    snap = ws.deck_snapshot(row_id)
    assert snap.table == table
    assert not snap.judge.judged
    assert f"table {table}" not in snap.judge.detail

    rendered = render_show(snap, at=None, options=RenderOptions(width=width, height=height)).text()
    assert f"{table.upper()} ·" in rendered
    assert "QA PAIR" not in rendered
    assert f"JUDGE {snap.judge.passed_votes}/{snap.judge.total_votes}" not in rendered
    assert f"table · {table} · table {table}" not in rendered
    if table == "documents" and width == COMPACT_MIN_W:
        assert "1 proof" in rendered
        assert "1 proofs" not in rendered


def test_interactive_browse_show_switches_pages_without_transition_effect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    snap1 = _sample_snapshot(mode="dual")
    snap2 = replace(
        snap1,
        row_id="0d0d388c6afff87e",
        row_full="0d0d388c6afff87e" + "1" * 48,
        page_no=59,
        proof_mode="visual_only",
        text_proof=None,
    )
    rows = {snap1.row_full: snap1, snap2.row_full: snap2}

    def run_browser(console: Console) -> None:
        monkeypatch.setattr("chaos_to_model.cli.deck.terminal._keys_fd", console.file.fileno)
        monkeypatch.setattr(os, "tcgetpgrp", _same_pgrp)
        browse_show(
            BrowseRequest(
                snapshot=snap1,
                console=console,
                row_ids=(snap1.row_full, snap2.row_full),
                load_snapshot=rows.__getitem__,
                images=False,
            ),
            env={},
        )

    raw = _run_in_pty(160, 46, run_browser, feed=b"jkq", feed_delay=0.08)
    frames = raw.split("\x1b[?2026h")
    assert len(frames) == 4
    assert "◈" not in raw
    screen_after_j = "\n".join(_replay_ansi("\x1b[?2026h".join(frames[:3]), 160, 45))
    assert "0d0d388c6afff87e" in screen_after_j
    assert "VISUAL PROOF ONLY" in screen_after_j
    screen_after_k = "\n".join(_replay_ansi(raw, 160, 45))
    assert "d4205a8b66662830" in screen_after_k
    assert "\x1b[?25h" in raw


def test_browse_show_falls_back_to_static_when_stdin_is_pipe_or_cbreak_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    snap = _sample_snapshot(mode="dual")
    read_fd, write_fd = os.pipe()
    try:
        buf = io.StringIO()
        console = Console(file=buf, width=160, height=46, force_terminal=True, soft_wrap=True, emoji=False)
        monkeypatch.setattr("chaos_to_model.cli.deck.terminal._keys_fd", lambda: read_fd)
        browse_show(
            BrowseRequest(
                snapshot=snap,
                console=console,
                row_ids=(snap.row_full,),
                load_snapshot=lambda _rid: snap,
                images=False,
            ),
            env={},
        )
        out = buf.getvalue()
        assert len(out) > 0
        assert "SIGNAL DECK" in out
        assert snap.row_id in out
        assert "\x1b[?25l" not in out
    finally:
        os.close(read_fd)
        os.close(write_fd)

    def fail_cbreak(_fd: int, _when: int = termios.TCSAFLUSH) -> list[object]:
        raise termios.error("cbreak unavailable")

    def run_with_cbreak_error(console: Console) -> None:
        monkeypatch.setattr("chaos_to_model.cli.deck.terminal._keys_fd", console.file.fileno)
        monkeypatch.setattr(os, "tcgetpgrp", _same_pgrp)
        monkeypatch.setattr("chaos_to_model.cli._tty.tty.setcbreak", fail_cbreak)
        browse_show(
            BrowseRequest(
                snapshot=snap,
                console=console,
                row_ids=(snap.row_full,),
                load_snapshot=lambda _rid: snap,
                images=False,
            ),
            env={},
        )

    raw = _run_in_pty(160, 46, run_with_cbreak_error)
    plain = _ANSI_CSI.sub("", raw)
    assert len(plain.strip()) > 0
    assert "SIGNAL DECK" in plain
    assert snap.row_id in plain


def test_browse_show_and_held_signals_work_from_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    snap = _sample_snapshot(mode="dual")

    def run_in_worker(console: Console) -> list[int]:
        monkeypatch.setattr("chaos_to_model.cli.deck.terminal._keys_fd", console.file.fileno)
        monkeypatch.setattr(os, "tcgetpgrp", _same_pgrp)
        with tty_io.held_signals() as caught:
            browse_show(
                BrowseRequest(
                    snapshot=snap,
                    console=console,
                    row_ids=(snap.row_full,),
                    load_snapshot=lambda _rid: snap,
                    images=False,
                ),
                env={},
            )
            return list(caught)

    def invoke_in_pool(console: Console) -> None:
        with ThreadPoolExecutor(max_workers=1) as pool:
            caught = pool.submit(run_in_worker, console).result(timeout=5)
        assert caught == []

    raw = _run_in_pty(160, 46, invoke_in_pool)
    plain = _ANSI_CSI.sub("", raw)
    assert "SIGNAL DECK" in plain
    assert snap.row_id in plain


def test_play_show_narrow_tall_terminal_reserves_exact_canvas_height(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    snap = _sample_snapshot(mode="dual")

    def run_narrow_tall(console: Console) -> None:
        monkeypatch.setattr("chaos_to_model.cli.deck.terminal._keys_fd", console.file.fileno)
        monkeypatch.setattr(os, "tcgetpgrp", _same_pgrp)
        play_show(ShowRequest(snapshot=snap, console=console, images=False), env={})

    raw = _run_in_pty(119, 45, run_narrow_tall, feed=b"q", feed_delay=0.02)
    assert "\x1b[?25l" in raw
    assert "\x1b[?2026h" in raw
    preamble = raw.split("\x1b[?25l", 1)[1].split("\x1b[?2026h", 1)[0]
    first_frame = raw.split("\x1b[?2026h", 1)[1]
    cursor_up = re.search(r"\x1b\[(\d+)A", first_frame)
    assert cursor_up is not None
    assert preamble.count("\n") == 36
    assert int(cursor_up.group(1)) == 36
    assert "\x1b[?25h" in raw


def test_play_show_sigwinch_mid_cascade_redraws_static_frame_at_new_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    snap = _sample_snapshot(mode="dual")

    def run_resized_show(console: Console) -> None:
        fd = console.file.fileno()
        monkeypatch.setattr("chaos_to_model.cli.deck.terminal._keys_fd", lambda: fd)
        monkeypatch.setattr(os, "tcgetpgrp", _same_pgrp)

        def trigger_resize() -> None:
            fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 38, 124, 0, 0))
            os.kill(os.getpid(), signal.SIGWINCH)

        timer = threading.Timer(0.12, trigger_resize)
        timer.start()
        try:
            play_show(ShowRequest(snapshot=snap, console=console, images=False), env={})
        finally:
            timer.cancel()
            timer.join(timeout=1.0)

    raw = _run_in_pty(160, 46, run_resized_show)
    assert "\x1b[0J" in raw
    after_clear = raw.split("\x1b[0J", 1)[1]
    plain_after = _ANSI_CSI.sub("", after_clear)
    assert "SIGNAL DECK" in plain_after
    assert snap.row_id in plain_after
    assert "compact 124x37" in plain_after
    assert "\x1b[?25h" in raw


def test_fast_transition_durations_and_cassette_to_show_bay_completion() -> None:
    assert pytest.approx(1.85) == CASCADE_DURATION
    assert pytest.approx(0.55) == CASSETTE_TO_SHOW_DURATION
    assert pytest.approx(0.38) == OPEN_CASCADE_DURATION
    assert BROWSE_CASCADE_DURATION <= 0.25
    assert SETTLE_HOLD_DURATION <= 0.25

    plan = cassette_to_show_plan(FULL_MIN_W, FULL_MIN_H)
    assert pytest.approx(CASCADE_DURATION) == plan.duration
    assert plan is cassette_to_show_plan(FULL_MIN_W, FULL_MIN_H)

    old_c = cv.DeckCanvas(FULL_MIN_W, FULL_MIN_H, fill_bg=pal.BG)
    old_c.box(2, 2, FULL_MIN_W - 4, FULL_MIN_H - 4, border=pal.GOLD, bg=pal.DEEP)
    new_c = render_show(
        _sample_snapshot(mode="dual"),
        at=None,
        options=RenderOptions(width=FULL_MIN_W, height=FULL_MIN_H),
    )

    mid = run_transition(old_c, new_c, 0.5, plan)
    _assert_cjk_pairs_intact(mid)
    assert mid.width == FULL_MIN_W
    assert mid.height == FULL_MIN_H
    assert mid.text() != old_c.text()
    assert mid.text() != new_c.text()
    assert "◈" in mid.ch
    assert any(ch in ("╭", "╮", "╰", "╯") for ch in mid.ch)

    near_end = run_transition(old_c, new_c, 0.98, plan)
    _assert_cjk_pairs_intact(near_end)
    near_end_text = near_end.text()
    assert "LINEAGE" in near_end_text
    assert "CHECKS" in near_end_text
    assert "PROOF" in near_end_text
    assert "한국산개구리" in near_end_text

    done = run_transition(old_c, new_c, 1.0, plan)
    _assert_cjk_pairs_intact(done)
    assert done.ch == new_c.ch
    assert done.fg == new_c.fg
    assert done.bg == new_c.bg


def test_interactive_browse_show_caches_snapshots_and_media_across_revisits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    snap1 = _sample_snapshot(mode="dual")
    snap2 = replace(
        snap1,
        row_id="0d0d388c6afff87e",
        row_full="0d0d388c6afff87e" + "1" * 48,
        page_no=59,
        proof_mode="visual_only",
        text_proof=None,
    )
    rows = {snap1.row_full: snap1, snap2.row_full: snap2}
    tiny_png = png_of(
        PageImage(
            width=8, height=8, rgb=bytes([40, 120, 200] * 64), page_width=8.0, page_height=8.0, dpi=72.0
        )
    )
    lock = threading.Lock()
    load_counts: dict[str, int] = {}
    media_counts: dict[tuple[str, str], int] = {}

    def counting_load(rid: str) -> DeckSnapshot:
        with lock:
            load_counts[rid] = load_counts.get(rid, 0) + 1
        return rows[rid]

    def counting_media(snap: DeckSnapshot, kind: str, _w: int, _h: int) -> bytes:
        with lock:
            key = (snap.row_full, kind)
            media_counts[key] = media_counts.get(key, 0) + 1
        return tiny_png

    def run_browser(console: Console) -> None:
        monkeypatch.setattr("chaos_to_model.cli.deck.terminal._keys_fd", console.file.fileno)
        monkeypatch.setattr(os, "tcgetpgrp", _same_pgrp)
        browse_show(
            BrowseRequest(
                snapshot=snap1,
                console=console,
                row_ids=(snap1.row_full, snap2.row_full),
                load_snapshot=counting_load,
                images=True,
                media=counting_media,
            ),
            env={"KITTY_WINDOW_ID": "1"},
        )

    raw = _run_in_pty(160, 46, run_browser, feed=b"jkjkq", feed_delay=0.06)
    assert "\x1b[?25h" in raw
    assert load_counts.get(snap1.row_full, 0) == 0
    assert load_counts.get(snap2.row_full, 0) == 1
    assert media_counts.get((snap1.row_full, "page"), 0) == 1
    assert media_counts.get((snap2.row_full, "page"), 0) == 1


def test_workspace_deck_raster_fast_path_skips_sandbox_and_invalidates_on_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "ws_fast_raster"
    ws = Workspace.init(root)
    tables = TableStore(root)
    objects = ObjectStore(root)

    raw_png = png_of(
        PageImage(
            width=120,
            height=160,
            rgb=bytes([242, 236, 224] * (120 * 160)),
            page_width=120.0,
            page_height=160.0,
            dpi=72.0,
        )
    )
    doc_sha = objects.put_bytes(raw_png)
    lineage = Lineage(sources=(), steps=())
    doc_row = make_object(
        DocumentRow,
        producer=_PRODUCER,
        lineage=lineage,
        doc_sha256=doc_sha,
        media_type="png",
        size=len(raw_png),
        triage=Triage(verdict="accepted", reason=None, detail=None),
        page_count=1,
        pdf_permissions=None,
    )
    file_row = make_object(
        FileRow,
        producer=_PRODUCER,
        lineage=lineage,
        path="raw/fast_plate.png",
        size=len(raw_png),
        mtime_ns="1",
        doc_sha256=doc_sha,
        edition_sha256=None,
    )
    tables.insert_if_absent("documents", [doc_row])
    tables.insert_if_absent("files", [file_row])
    tables.upsert_heads(
        [HeadRow(entity="document", key=doc_sha, producer=_PRODUCER, run_id="r1", updated_at=utcnow())]
    )

    snap = ws.deck_snapshot(doc_sha, table_hint="documents")
    assert snap.table == "documents"
    assert snap.media_type == "png"

    def fail_sandbox(*_args: object, **_kwargs: object) -> PageImage:
        raise AssertionError("raster deck_page_png must load in-process without spawning sandbox")

    monkeypatch.setattr(ws, "page_image", fail_sandbox)
    rendered = ws.deck_page_png(snap, max_width=120, max_height=160)
    assert rendered is not None
    assert rendered.startswith(_PNG_SIG)

    # Writing a second document must invalidate the cached deck DuckDB connection cleanly
    raw_png2 = png_of(
        PageImage(
            width=64,
            height=64,
            rgb=bytes([180, 200, 220] * (64 * 64)),
            page_width=64.0,
            page_height=64.0,
            dpi=72.0,
        )
    )
    doc_sha2 = objects.put_bytes(raw_png2)
    doc_row2 = make_object(
        DocumentRow,
        producer=_PRODUCER,
        lineage=lineage,
        doc_sha256=doc_sha2,
        media_type="png",
        size=len(raw_png2),
        triage=Triage(verdict="accepted", reason=None, detail=None),
        page_count=1,
        pdf_permissions=None,
    )
    tables.insert_if_absent("documents", [doc_row2])
    tables.upsert_heads(
        [HeadRow(entity="document", key=doc_sha2, producer=_PRODUCER, run_id="r2", updated_at=utcnow())]
    )
    snap2 = ws.deck_snapshot(doc_sha2, table_hint="documents")
    assert snap2.doc_sha256 == doc_sha2


def test_workspace_deck_page_png_handles_prefix_sha_and_corrupt_or_bomb_rasters(tmp_path: Path) -> None:
    ws_root = tmp_path / "ws_bomb"
    ws = Workspace.init(ws_root, sandbox=True)
    objects = ObjectStore(ws_root)
    ok_path = tmp_path / "ok.png"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(ok_path, format="PNG")
    ws.ingest([ok_path])
    snap = ws.deck_snapshot(ws.deck_row_ids("documents")[0])

    # Prefix doc_sha256 falls back to Workspace.page_image prefix expansion instead of raising ValueError
    prefix_png = ws.deck_page_png(replace(snap, doc_sha256=snap.doc_sha256[:12]))
    assert prefix_png is not None
    assert prefix_png.startswith(_PNG_SIG)

    # Synthetic 20000x20000 PNG decompression bomb raises ValueError at adapter boundary -> None
    ihdr = struct.pack(">IIBBBBB", 20000, 20000, 8, 2, 0, 0, 0)
    bomb_bytes = (
        _PNG_SIG
        + struct.pack(">I", len(ihdr))
        + b"IHDR"
        + ihdr
        + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr) & 0xFFFFFFFF)
        + struct.pack(">I", 0)
        + b"IEND"
        + struct.pack(">I", zlib.crc32(b"IEND") & 0xFFFFFFFF)
    )
    bomb_sha = str(objects.put_bytes(bomb_bytes))
    with pytest.raises(ValueError, match="decompression limit"):
        load_raster_page_image(objects.path_of(bomb_sha))
    assert ws.deck_page_png(replace(snap, doc_sha256=bomb_sha, page_asset_path=None)) is None

    # Corrupt CAS raster bytes also fall back cleanly to None (both sandboxed and non-sandboxed)
    corrupt_sha = str(objects.put_bytes(b"not a valid png"))
    assert ws.deck_page_png(replace(snap, doc_sha256=corrupt_sha, page_asset_path=None)) is None
    ws_nosandbox = Workspace.open(ws_root, sandbox=False)
    assert ws_nosandbox.deck_page_png(replace(snap, doc_sha256=bomb_sha, page_asset_path=None)) is None
    assert ws_nosandbox.deck_page_png(replace(snap, doc_sha256=corrupt_sha, page_asset_path=None)) is None


def test_browse_cache_skips_redundant_prefetch_for_unrenderable_neighbors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r0 = replace(_sample_snapshot(mode="dual"), row_id="r0", row_full="r0" + "0" * 62, can_render_page=True)
    r1 = replace(
        _sample_snapshot(mode="text_only"),
        row_id="r1",
        row_full="r1" + "1" * 62,
        can_render_page=False,
        visual_proof=None,
    )
    r2 = replace(
        _sample_snapshot(mode="text_only"),
        row_id="r2",
        row_full="r2" + "2" * 62,
        can_render_page=False,
        visual_proof=None,
    )
    snaps = {r0.row_full: r0, r1.row_full: r1, r2.row_full: r2}
    load_calls: list[str] = []
    media_calls: list[tuple[str, str]] = []

    def load_snap(rid: str) -> DeckSnapshot:
        load_calls.append(rid)
        return snaps[rid]

    def load_media(snap: DeckSnapshot, kind: str, _w: int, _h: int) -> bytes:
        media_calls.append((snap.row_id, kind))
        return _PNG_SIG

    browse_cache_cls: Any = vars(deck_terminal)["_BrowseCache"]
    cache: Any = browse_cache_cls(r0.row_full, r0, load_snap, load_media)
    prefetch_runs = 0
    orig_prefetch: Any = cache._prefetch_one

    def counted_prefetch(rid: str, specs: tuple[tuple[Literal["page", "crop"], int, int], ...]) -> None:
        nonlocal prefetch_runs
        prefetch_runs += 1
        orig_prefetch(rid, specs)

    monkeypatch.setattr(cache, "_prefetch_one", counted_prefetch)
    slots: tuple[tuple[Literal["page", "crop"], int, int], ...] = (("page", 200, 300), ("crop", 100, 100))
    ids = (r0.row_full, r1.row_full, r2.row_full)
    try:
        for _ in range(5):
            cache.prefetch_neighbors(ids, 0, slots)
            time.sleep(0.03)
    finally:
        cache.close()

    assert sorted(load_calls) == sorted([r1.row_full, r2.row_full])
    assert media_calls == []
    assert prefetch_runs == 2


def test_render_show_displays_full_three_digit_page_numbers_without_overflow() -> None:
    opts = RenderOptions(width=FULL_MIN_W, height=FULL_MIN_H)
    for page_no, expected_tag in ((5, "05 "), (40, "40 "), (105, "105"), (249, "249"), (1234, "999")):
        snap = replace(_sample_snapshot(mode="dual"), page_no=page_no, total_pages=256)
        canvas = render_show(snap, at=None, options=opts)
        _assert_cjk_pairs_intact(canvas)
        for line in canvas.text().splitlines():
            assert cv.cell_w(line) <= FULL_MIN_W
        for row in (1, 2, 3):
            assert canvas.ch[row * FULL_MIN_W + 130] == "│"
        actual_tag = "".join(canvas.ch[2 * FULL_MIN_W + col] for col in range(127, 130))
        assert actual_tag == expected_tag


def test_show_crown_fft_paints_on_deep_bg_and_updates_across_live_ticks() -> None:
    snap = _sample_snapshot(mode="dual")

    def _crown_cells(canvas: cv.DeckCanvas, x0: int, width: int) -> list[tuple[str, int, int]]:
        return [
            (
                canvas.ch[r * canvas.width + c],
                canvas.fg[r * canvas.width + c],
                canvas.bg[r * canvas.width + c],
            )
            for r in (1, 2, 3)
            for c in range(x0, x0 + width)
        ]

    # Settled and live full/compact renders paint Crown FFT over pal.DEEP (never pal.VOID)
    for w, h, fft_x0, fft_w in ((FULL_MIN_W, FULL_MIN_H, 3, 22), (COMPACT_MIN_W, COMPACT_MIN_H, 2, 14)):
        settled = render_show(snap, at=None, options=RenderOptions(width=w, height=h))
        settled_cells = _crown_cells(settled, fft_x0, fft_w)
        assert all(bg != pal.VOID for _, _, bg in settled_cells)
        assert any(bg == pal.DEEP for _, _, bg in settled_cells)

    # Live clock ticks animate the Crown FFT and mini-reels
    live_a = render_show(
        snap, at=None, options=RenderOptions(width=FULL_MIN_W, height=FULL_MIN_H, live_clock=1.0)
    )
    live_b = render_show(
        snap, at=None, options=RenderOptions(width=FULL_MIN_W, height=FULL_MIN_H, live_clock=2.4)
    )
    cells_a = _crown_cells(live_a, 3, 22)
    cells_b = _crown_cells(live_b, 3, 22)
    assert all(bg != pal.VOID for _, _, bg in cells_a + cells_b)
    assert cells_a != cells_b

    # Explicit RtaFftState snapshots drive distinct live Crown FFT frames
    rta = RtaFftState(initial_mode="play")
    fft_1 = rta.step(1.2, mode="play", activity=0.72)
    fft_2 = rta.step(2.9, mode="play", activity=0.85)
    snap_a = render_show(
        snap,
        at=None,
        options=RenderOptions(width=FULL_MIN_W, height=FULL_MIN_H, fft_snapshot=fft_1, live_clock=1.2),
    )
    snap_b = render_show(
        snap,
        at=None,
        options=RenderOptions(width=FULL_MIN_W, height=FULL_MIN_H, fft_snapshot=fft_2, live_clock=2.9),
    )
    assert _crown_cells(snap_a, 3, 22) != _crown_cells(snap_b, 3, 22)
    assert all(bg != pal.VOID for _, _, bg in _crown_cells(snap_a, 3, 22))
    assert all(bg != pal.VOID for _, _, bg in _crown_cells(snap_b, 3, 22))


def test_show_vernier_gutter_renders_neon_double_bar_on_exact_proof_overlap() -> None:
    base = _sample_snapshot(mode="dual")
    assert base.visual_proof is not None
    assert base.text_proof is not None

    # Overlapping visual [0.20..0.55] and text [0.40..0.75] bands -> bright neon "║" in Vernier gutter col 102
    overlapping = replace(
        base,
        visual_proof=replace(base.visual_proof, y0_frac=0.20, y1_frac=0.55),
        text_proof=replace(base.text_proof, y0_frac=0.40, y1_frac=0.75),
    )
    canvas = render_show(overlapping, at=None, options=RenderOptions(width=FULL_MIN_W, height=FULL_MIN_H))
    gutter = [
        (
            ry,
            canvas.ch[ry * FULL_MIN_W + 102],
            canvas.fg[ry * FULL_MIN_W + 102],
            canvas.bold[ry * FULL_MIN_W + 102],
        )
        for ry in range(8, 40)
    ]
    overlap_rows = [row for row in gutter if row[1] == "║"]
    vis_only_rows = [row for row in gutter if row[1] == "┃" and row[2] == pal.NEON]
    txt_only_rows = [row for row in gutter if row[1] == "┃" and row[2] == pal.CYAN]
    assert overlap_rows
    assert all(fg == pal.NEON and is_bold for _, _, fg, is_bold in overlap_rows)
    assert vis_only_rows
    assert txt_only_rows

    # Disjoint visual [0.10..0.28] and text [0.65..0.82] bands -> zero "║" overlap markers
    disjoint = replace(
        base,
        visual_proof=replace(base.visual_proof, y0_frac=0.10, y1_frac=0.28),
        text_proof=replace(base.text_proof, y0_frac=0.65, y1_frac=0.82),
    )
    disjoint_canvas = render_show(
        disjoint, at=None, options=RenderOptions(width=FULL_MIN_W, height=FULL_MIN_H)
    )
    assert all(disjoint_canvas.ch[ry * FULL_MIN_W + 102] != "║" for ry in range(8, 40))


def test_show_toast_text_on_penultimate_row_and_verify_footer_key() -> None:
    snap = _sample_snapshot(mode="dual")

    def _row_text(canvas: cv.DeckCanvas, row: int) -> str:
        base = row * canvas.width
        return "".join(canvas.ch[base + c] for c in range(canvas.width) if not canvas.wide_trail[base + c])

    with_toast = render_show(
        snap,
        at=None,
        options=RenderOptions(
            width=FULL_MIN_W,
            height=FULL_MIN_H,
            interactive=True,
            can_verify_export=True,
            toast_text="i inline mode on",
        ),
    )
    penultimate = _row_text(with_toast, FULL_MIN_H - 2)
    footer = _row_text(with_toast, FULL_MIN_H - 1)
    assert "i" in penultimate
    assert "inline mode on" in penultimate
    assert "v" in footer
    assert "verify" in footer

    # Single-phrase toast without a short key prefix also renders cleanly on row height - 2
    plain_toast = render_show(
        snap,
        at=None,
        options=RenderOptions(
            width=FULL_MIN_W,
            height=FULL_MIN_H,
            interactive=True,
            can_verify_export=False,
            toast_text="PROVENANCE READY",
        ),
    )
    assert "PROVENANCE READY" in _row_text(plain_toast, FULL_MIN_H - 2)
    assert "verify" not in _row_text(plain_toast, FULL_MIN_H - 1)


def test_annotate_page_png_dual_proof_active_tags_do_not_overlap() -> None:
    w, h = 420, 520
    page = PageImage(
        width=w,
        height=h,
        rgb=bytes([246, 244, 238] * (w * h)),
        page_width=float(w),
        page_height=float(h),
        dpi=72.0,
    )

    def _rgb_bytes(png_bytes: bytes) -> bytes:
        with Image.open(io.BytesIO(png_bytes)) as img:
            return img.convert("RGB").tobytes()

    def _changed_coords(before: bytes, after: bytes) -> set[tuple[int, int]]:
        return {
            (idx % w, idx // w)
            for idx in range(w * h)
            if before[idx * 3 : idx * 3 + 3] != after[idx * 3 : idx * 3 + 3]
        }

    def _bbox(coords: set[tuple[int, int]]) -> tuple[int, int, int, int]:
        xs = [x for x, _ in coords]
        ys = [y for _, y in coords]
        return min(xs), min(ys), max(xs) + 1, max(ys) + 1

    # Two overlapping/adjacent active boxes whose naive top-left tags would collide directly
    box1_plain = DeckBox("#/pictures/1", "picture", 60.0, 120.0, 260.0, 240.0, active=True, tag="")
    box2_plain = DeckBox("#/texts/2", "text", 60.0, 124.0, 260.0, 260.0, active=True, tag="")
    box1_tagged = replace(box1_plain, tag="PROOF 1 · #/pictures/1")
    box2_tagged = replace(box2_plain, tag="PROOF 2 · #/texts/2")

    px_none = _rgb_bytes(annotate_page_png(page, [box1_plain, box2_plain], max_width=w, max_height=h))
    px_one = _rgb_bytes(annotate_page_png(page, [box1_tagged, box2_plain], max_width=w, max_height=h))
    px_both = _rgb_bytes(annotate_page_png(page, [box1_tagged, box2_tagged], max_width=w, max_height=h))

    tag1_coords = _changed_coords(px_none, px_one)
    tag2_coords = _changed_coords(px_one, px_both)
    assert tag1_coords
    assert tag2_coords
    assert tag1_coords.isdisjoint(tag2_coords)

    x0a, y0a, x1a, y1a = _bbox(tag1_coords)
    x0b, y0b, x1b, y1b = _bbox(tag2_coords)
    overlap_x = min(x1a, x1b) - max(x0a, x0b)
    overlap_y = min(y1a, y1b) - max(y0a, y0b)
    assert overlap_x <= 0 or overlap_y <= 0, (
        f"dual-proof tags overlap: tag1={(x0a, y0a, x1a, y1a)} tag2={(x0b, y0b, x1b, y1b)}"
    )


def test_browse_show_i_key_without_media_stays_wireframe_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snap = _sample_snapshot()
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=True, color_system="truecolor", width=160, height=45)

    @contextmanager
    def _fake_signals() -> Generator[list[int]]:
        yield []

    @contextmanager
    def _fake_cbreak(_fd: int) -> Generator[None]:
        yield

    queued = iter(["i", "q"])

    def _always_tty(*_args: object, **_kwargs: object) -> bool:
        return True

    def _fixed_viewport(*_args: object, **_kwargs: object) -> tuple[int, int]:
        return (160, 45)

    def _fake_read_key(*_args: object, **_kwargs: object) -> str:
        return next(queued, "q")

    monkeypatch.setattr(deck_terminal, "_keys_fd", lambda: 0)
    monkeypatch.setattr(tty_io, "is_foreground_tty", _always_tty)
    monkeypatch.setattr(tty_io, "held_signals", _fake_signals)
    monkeypatch.setattr(tty_io, "cbreak_keys", _fake_cbreak)
    monkeypatch.setattr(deck_terminal, "viewport_size", _fixed_viewport)
    monkeypatch.setattr(deck_terminal, "_read_key", _fake_read_key)

    request = deck_terminal.BrowseRequest(
        snapshot=snap,
        console=console,
        row_ids=(snap.row_id,),
        load_snapshot=lambda _rid: snap,
        media=None,
    )
    outcome = deck_terminal.browse_show(
        request,
        env={"TERM": "xterm-kitty", "KITTY_WINDOW_ID": "1"},
        alt_screen=True,
    )
    assert outcome == "quit"
    plain = _ANSI_CSI.sub("", buf.getvalue())
    assert "wireframe only" in plain
    assert "inline PNG" not in plain


def test_can_show_deck_checks_both_width_and_height(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("COLUMNS", raising=False)
    monkeypatch.delenv("LINES", raising=False)
    ok_80x24 = Console(file=io.StringIO(), width=80, height=24, force_terminal=True, color_system="truecolor")
    short_80x23 = Console(
        file=io.StringIO(), width=80, height=23, force_terminal=True, color_system="truecolor"
    )
    narrow_60x24 = Console(
        file=io.StringIO(), width=60, height=24, force_terminal=True, color_system="truecolor"
    )
    assert can_show_deck(ok_80x24, env={})
    assert not can_show_deck(short_80x23, env={})
    assert not can_show_deck(narrow_60x24, env={})
    assert can_show_deck(narrow_60x24, force=True, env={})


def test_standalone_browse_show_alt_screen_fits_80x24_60x18_and_play_show_bounds_60x18(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("C2M_DECK", raising=False)
    snap1 = _sample_snapshot(mode="dual")
    snap2 = replace(snap1, row_id="0d0d388c6afff87e", row_full="0d0d388c6afff87e" + "1" * 48, page_no=12)
    rows = {snap1.row_full: snap1, snap2.row_full: snap2}
    cuu_re = re.compile(r"\x1b\[(\d*)A")

    for cols, term_rows in ((80, 24), (60, 18)):

        def run_standalone(console: Console) -> None:
            monkeypatch.setattr("chaos_to_model.cli.deck.terminal._keys_fd", console.file.fileno)
            monkeypatch.setattr(os, "tcgetpgrp", _same_pgrp)
            perform_show(
                BrowseRequest(
                    snapshot=snap1,
                    console=console,
                    row_ids=(snap1.row_full, snap2.row_full),
                    load_snapshot=rows.__getitem__,
                    images=False,
                )
            )

        raw = _run_in_pty(cols, term_rows, run_standalone, feed=b"jq", feed_delay=0.06)
        assert tty_io.ALT_ENTER in raw
        assert tty_io.ALT_EXIT in raw
        assert tty_io.SHOW_CURSOR in raw
        assert not cuu_re.findall(raw), f"unexpected relative CUU in alt-screen at {cols}x{term_rows}"

    def run_small_play(console: Console) -> None:
        monkeypatch.setattr("chaos_to_model.cli.deck.terminal._keys_fd", console.file.fileno)
        monkeypatch.setattr(os, "tcgetpgrp", _same_pgrp)
        play_show(ShowRequest(snapshot=snap1, console=console, images=False), env={})

    raw_small = _run_in_pty(60, 18, run_small_play)
    plain_small = _ANSI_CSI.sub("", raw_small).replace("\r\n", "\n")
    non_empty = [line for line in plain_small.splitlines() if line.strip()]
    assert "Resize terminal" in plain_small
    assert len(plain_small.splitlines()) <= 18
    assert all(cv.cell_w(line) <= 60 for line in non_empty)
