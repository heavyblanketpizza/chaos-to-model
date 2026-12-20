"""Grand Signal Deck Live scene renderer (`c2m show`) across FULL, COMPACT, and NARROW terminals."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from chaos_to_model.cli.deck import canvas as cv
from chaos_to_model.cli.deck import palette as pal
from chaos_to_model.cli.deck._layout import (
    COMPACT_MIN_H,
    COMPACT_MIN_W,
    FULL_MIN_H,
    FULL_MIN_W,
    NARROW_MIN_H,
    NARROW_MIN_W,
    DeckLayout,
    build_layout,
)
from chaos_to_model.cli.deck.fft_engine import FftSnapshot

if TYPE_CHECKING:
    from chaos_to_model.inspection.deck import DeckSnapshot

__all__ = [
    "COMPACT_MIN_H",
    "COMPACT_MIN_W",
    "DURATION",
    "FULL_MIN_H",
    "FULL_MIN_W",
    "NARROW_MIN_H",
    "NARROW_MIN_W",
    "RenderOptions",
    "render_show",
]

DURATION = 3.1

_CHECK_GRID_THRESHOLD = 6
_WIDE_TAPE_BEAD = 0.88
_MULTI_ROW_MIN = 2
_T_CHECKS_DONE = 2.15
_T_JUDGE_DONE = 2.40
_T_REELS_LOCKED = 2.35
_T_KEY_READY = 0.95
_T_PROOF_LOCKED = 1.45
_T_QUOTE_START = 1.05
_T_TEXT_QUOTE_START = 0.85
_T_PAGE_BOXES_SHOW = 0.65
_T_PAGE_ACTIVE_SHOW = 1.15
_CROP_SHOW_MIN = 0.02
_CROP_META_MIN = 0.30
_JUDGE_READY_U = 0.65
_HOP_LIT_MIN = 0.1
_VERNIER_LOCK_MIN = 0.15
_THREE_DIGIT_PAGE = 100
_MAX_LCD_PAGE = 999
_CELL_ASPECT = 2.1
_PG_ROW = 8
_PG_W = 54
_PG_H = 32
_BM_X = 104.0
_BM_Y = 9.0
_BM_W = 52.0
_BM_H = 30.0
_VIS_SPAN_HALF_FALLBACK = 2.3 / (_PG_H - 1)
_TXT_SPAN_HALF_FALLBACK = 0.8 / (_PG_H - 1)
_TOAST_MIN_H = 3
_TOAST_KEY_MAX_W = 4
_TOAST_PARTS = 2
_VERNIER_Y_MAX_STEP = 5


@dataclass(frozen=True, slots=True)
class RenderOptions:
    """Presentation flags controlling inline graphics, interactive hints, and viewport size."""

    width: int = FULL_MIN_W
    height: int = FULL_MIN_H
    inline_images: bool = False
    interactive: bool = False
    can_return_to_cassette: bool = False
    can_verify_export: bool = False
    fft_snapshot: FftSnapshot | None = None
    live_clock: float | None = None
    toast_text: str = ""


def render_show(
    snapshot: DeckSnapshot,
    *,
    at: float | None = None,
    options: RenderOptions | None = None,
) -> cv.DeckCanvas:
    """Render **Grand Signal Deck Live** for `snapshot` at time `at` (`None` = settled rest frame)."""
    opts = options or RenderOptions()
    settled = at is None or at >= DURATION
    t_eff = DURATION if at is None or at >= DURATION else max(0.0, at)
    layout = build_layout(opts.width, opts.height)

    if layout.mode == "full":
        return _render_full(snapshot, layout, t_eff, settled=settled, opts=opts)
    if layout.mode == "compact":
        return _render_compact(snapshot, layout, t_eff, settled=settled, opts=opts)
    return _render_narrow(snapshot, layout, t_eff, settled=settled, opts=opts)


def _proof_count(snapshot: DeckSnapshot) -> int:
    return int(snapshot.visual_proof is not None) + int(snapshot.text_proof is not None)


def _proof_label(count: int) -> str:
    return f"{count} proof" if count == 1 else f"{count} proofs"


def _row_card_title(snapshot: DeckSnapshot) -> str:
    if snapshot.table == "qa_pairs":
        return f"QA PAIR · {snapshot.row_id}"
    return f"{snapshot.table.upper()} · {snapshot.row_id}"


def _row_pills(snapshot: DeckSnapshot) -> tuple[str, str]:
    return ("Q", "A") if snapshot.table == "qa_pairs" else ("T", "B")


def _checks_counts(snapshot: DeckSnapshot) -> tuple[int, int]:
    total = len(snapshot.checks)
    passed = sum(1 for item in snapshot.checks if item.passed)
    return passed, total


def _keys_for(opts: RenderOptions) -> tuple[tuple[str, str], ...]:
    if opts.interactive:
        keys: list[tuple[str, str]] = [("j/k", "row"), ("i", "inline/ssh"), ("e", "inspect")]
        if opts.can_verify_export:
            keys.append(("v", "verify"))
        if opts.can_return_to_cassette:
            keys.append(("b", "deck"))
        keys.append(("q", "quit"))
        return tuple(keys)
    return (("c2m show -i", "browse"), ("--still", "static"), ("--plain", "text"))


def _draw_toast(scr: cv.DeckCanvas, toast_text: str) -> None:
    clean = toast_text.strip()
    if not clean or scr.height < _TOAST_MIN_H:
        return
    row = scr.height - 2
    max_w = max(8, min(42, scr.width - 6))
    parts = clean.split(None, 1)
    if len(parts) == _TOAST_PARTS and cv.cell_w(parts[0]) <= _TOAST_KEY_MAX_W:
        key_str = f" {parts[0]} "
        lbl_str = f" {cv.fit(parts[1], max(4, max_w - cv.cell_w(key_str) - 4))} "
        total_w = cv.cell_w(key_str) + cv.cell_w(lbl_str) + 2
        tx = max(2, scr.width - 3 - total_w)
        scr.put(tx, row, "▕", pal.NEON, pal.BG)
        nx = scr.put(tx + 1, row, key_str, pal.DEEP, pal.NEON, bold=True)
        ex = scr.put(nx, row, lbl_str, pal.ICE, pal.STORM, bold=True)
        scr.put(ex, row, "▏", pal.STORM, pal.BG)
        return
    badge = f" {cv.fit(clean, max(4, max_w - 2))} "
    total_w = cv.cell_w(badge) + 2
    tx = max(2, scr.width - 3 - total_w)
    scr.put(tx, row, "▕", pal.NEON, pal.BG)
    ex = scr.put(tx + 1, row, badge, pal.ICE, pal.STORM, bold=True)
    scr.put(ex, row, "▏", pal.STORM, pal.BG)


def _draw_crown_fft(
    scr: cv.DeckCanvas,
    rect: tuple[int, int, int, int],
    t: float,
    *,
    settled: bool,
    opts: RenderOptions,
) -> None:
    fx, fy, fw, fh = rect
    fft_live = opts.live_clock is not None or opts.fft_snapshot is not None
    fft_now = opts.live_clock if opts.live_clock is not None else t
    fft_settle = 0.0 if fft_live else (1.0 if settled else cv.smooth(cv.span(t, 1.95, 0.85)))
    cv.draw_blended_fft(
        scr,
        fx,
        fy,
        fw,
        fh,
        fft_now,
        fft_settle,
        bg=pal.DEEP,
        mode="play",
        snapshot=opts.fft_snapshot,
    )


def _draw_wrapped_quote(
    scr: cv.DeckCanvas,
    rect: tuple[int, int, int, int],
    text: str,
    *,
    bar_col: int = pal.NEON,
) -> int:
    col, row, width, max_lines = rect
    lines = cv.wrap_cjk(text, max(4, width - 4), max_lines)
    for idx, line in enumerate(lines):
        ry = row + idx
        scr.put(col, ry, "▌", bar_col, pal.PANEL, bold=True)
        scr.put(col + 2, ry, f" {line} ", pal.ICE, pal.SEL, bold=True)
    return len(lines)


@dataclass(frozen=True, slots=True)
class _FullFrame:
    snap: DeckSnapshot
    layout: DeckLayout
    t: float
    settled: bool
    opts: RenderOptions


def _render_full(
    snap: DeckSnapshot,
    layout: DeckLayout,
    t: float,
    *,
    settled: bool,
    opts: RenderOptions,
) -> cv.DeckCanvas:
    scr = cv.DeckCanvas(layout.width, layout.height, fill_bg=pal.BG)
    frame = _FullFrame(snap=snap, layout=layout, t=t, settled=settled, opts=opts)
    _draw_full_crown(scr, frame)
    _draw_full_left(scr, frame)
    _draw_full_vernier_bay(scr, frame)

    conduit_progress = (
        1.0 if settled else cv.ease_out(cv.span(t, 2.05, 0.50), 2.0),
        1.0 if settled else cv.ease_out(cv.span(t, 2.25, 0.50), 2.0),
        1.0 if settled else cv.ease_out(cv.span(t, 2.38, 0.50), 2.0),
    )
    for (x0, x1, row, color), prog in zip(layout.conduits, conduit_progress, strict=True):
        cv.draw_conduit(scr, x0, x1, row, color=color, progress=prog)

    _draw_toast(scr, opts.toast_text)

    pos_tag = f" · row {snap.row_index + 1}/{snap.row_total}" if snap.row_total >= _MULTI_ROW_MIN else ""
    sig_tag = "ECDSA P-256" if snap.signed else "local"
    mode_tag = "KITTY/ITERM" if opts.inline_images else "SSH UNICODE"
    cv.draw_status_bar(
        scr,
        pill_label="LIVE DECK",
        pill_bg=pal.CYAN,
        msg=f"{snap.route_short} · {sig_tag} · {mode_tag}{pos_tag}",
        keys=_keys_for(opts),
    )
    return scr


def _draw_full_crown(scr: cv.DeckCanvas, frame: _FullFrame) -> None:
    _draw_full_crown_header(scr, frame.snap, frame.t, settled=frame.settled)
    _draw_full_crown_bays(scr, frame)


def _draw_full_crown_header(scr: cv.DeckCanvas, snap: DeckSnapshot, t: float, *, settled: bool) -> None:
    p_chk, n_chk = _checks_counts(snap)
    j_pass, j_tot = snap.judge.passed_votes, max(1, snap.judge.total_votes)
    chk_done = settled or t >= _T_CHECKS_DONE
    jdg_done = settled or t >= _T_JUDGE_DONE

    scr.fill(0, 0, FULL_MIN_W, 1, " ", pal.ICE, pal.DEEP)
    x = scr.pill(1, 0, "C2M", pal.CYAN, pal.DEEP, bold=True)
    scr.put(x, 0, "▌", pal.BLUE, pal.DEEP)
    x = scr.pill(x + 1, 0, "SIGNAL DECK", pal.LILAC, pal.DEEP, bold=True)
    x = scr.put(x + 1, 0, "\u276f ", pal.LILAC, pal.DEEP, bold=True)
    cmd_line = f"c2m show {snap.row_id} · {snap.short_file}"
    scr.put(x, 0, cv.fit(cmd_line, 74), pal.ICE, pal.DEEP)

    scr.pill(137, 0, "SIGNED" if snap.signed else "LOCAL ", pal.TEAL if snap.signed else pal.SLATE, pal.DEEP)
    chk_txt = f"{p_chk}/{n_chk}" if chk_done else f"…/{n_chk}"
    chk_bg = (pal.GREEN if p_chk == n_chk else pal.GOLD) if chk_done else pal.GUTTER
    scr.pill(146, 0, cv.fit(chk_txt, 4), chk_bg, pal.DEEP, bold=True)

    jdg_txt = (
        f"{j_pass}/{j_tot}" if (jdg_done and snap.judge.judged) else ("---" if jdg_done else f"…/{j_tot}")
    )
    jdg_bg = (
        (pal.CYAN if snap.judge.verdict == "SUPPORTED" else pal.CORAL)
        if (jdg_done and snap.judge.judged)
        else pal.GUTTER
    )
    scr.pill(152, 0, cv.fit(jdg_txt, 4), jdg_bg, pal.DEEP, bold=True)
    scr.rput(135, 0, cv.fit(f"{snap.recipe} · {snap.language}", 34), pal.DIM, pal.DEEP)


def _draw_full_crown_bays(scr: cv.DeckCanvas, frame: _FullFrame) -> None:
    snap, layout, t, settled, opts = frame.snap, frame.layout, frame.t, frame.settled, frame.opts
    proofs = _proof_count(snap)
    proof_word = "proof" if proofs == 1 else "proofs"

    scr.fill(1, 1, layout.width - 2, 3, " ", pal.ICE, pal.DEEP)
    for ry in (1, 2, 3):
        scr.put(1, ry, "│", pal.GUTTER, pal.DEEP)
        scr.put(26, ry, "│", pal.LINE, pal.DEEP)
        scr.put(96, ry, "│", pal.LINE, pal.DEEP)
        scr.put(130, ry, "│", pal.LINE, pal.DEEP)
        scr.put(158, ry, "│", pal.GUTTER, pal.DEEP)

    if layout.crown_fft is not None:
        _draw_crown_fft(scr, layout.crown_fft, t, settled=settled, opts=opts)

    stage_u = cv.ease_out(cv.span(t, 0.0, 1.48), 1.35)
    target_stage = max(0, min(16, snap.stage_index))
    active_stage = target_stage if settled else min(target_stage, int(stage_u * (target_stage + 0.99)))
    cv.draw_stage_rail(scr, layout.crown_rail[0] + 1, 1, active_stage, bg=pal.DEEP)

    pg_u = cv.ease_out(cv.span(t, 0.0, 0.78), 2.4)
    cur_pg = snap.page_no if settled else max(1, round(pg_u * snap.page_no))
    lcd_text = f"{min(_MAX_LCD_PAGE, cur_pg):03d}/{min(_MAX_LCD_PAGE, snap.total_pages):03d}"
    cv.draw_lcd(scr, 99, 1, lcd_text, pal.GOLD, pal.DEEP)
    scr.put(127, 1, "P.", pal.DIM, pal.DEEP, bold=True)
    clamped_pg = max(0, min(_MAX_LCD_PAGE, snap.page_no))
    page_tag = f"{clamped_pg:03d}" if clamped_pg >= _THREE_DIGIT_PAGE else f"{clamped_pg:02d}"
    scr.put(127, 2, page_tag, pal.GOLD, pal.DEEP, bold=True)
    scr.put(127, 3, cv.fit(snap.language, 3), pal.SLATE, pal.DEEP)

    reels_locked = settled or t >= _T_REELS_LOCKED
    reels_settled = reels_locked and opts.live_clock is None
    reel_now = opts.live_clock if opts.live_clock is not None else t
    bead_u = _WIDE_TAPE_BEAD if reels_locked else (0.15 + 0.73 * cv.ease_io(cv.span(t, 0.0, 2.30)))
    if layout.crown_reels is not None:
        rx, _, rw, _ = layout.crown_reels
        scr.put(rx, 1, "C-17 · CrO2", pal.ORANGE, pal.DEEP, bold=True)
        scr.rput(
            rx + rw - 1,
            1,
            "LOCKED" if reels_locked else "SEEKING",
            pal.GREEN if reels_locked else pal.NEON,
            pal.DEEP,
            bold=True,
        )
        cv.draw_reels(scr, rx, 2, rw, reel_now, settled=reels_settled, bead_u=bead_u, bg=pal.DEEP)

        cx = scr.put(rx, 3, f"{len(snap.elements)}", pal.BLUE, pal.DEEP, bold=True)
        cx = scr.put(cx + 1, 3, "el ·", pal.DIM, pal.DEEP)
        cx = scr.put(cx + 1, 3, f"{len(snap.hops)}", pal.LILAC, pal.DEEP, bold=True)
        cx = scr.put(cx + 1, 3, "hop ·", pal.DIM, pal.DEEP)
        cx = scr.put(cx + 1, 3, f"{proofs}", pal.NEON, pal.DEEP, bold=True)
        scr.put(cx + 1, 3, proof_word, pal.ICE, pal.DEEP)

    scr.put(1, 4, "╰" + "─" * 24 + "┴" + "─" * 69 + "┴" + "─" * 33 + "┴" + "─" * 27 + "╯", pal.GUTTER, pal.BG)
    scr.put(4, 4, " 22-BAND FFT · LIVE ", pal.DIM, pal.BG)
    scr.put(31, 4, " 17-STAGE FM RAIL · ING..JDG ", pal.DIM, pal.BG)
    scr.rput(95, 4, f" {cv.fit(snap.route_short, 24)} ", pal.DIM, pal.BG)
    scr.put(104, 4, cv.fit(f" FOLIO LCD · {snap.printed_page} ", 24), pal.DIM, pal.BG)
    deck_leg = " TAPE DECK · ECDSA " if snap.signed else " TAPE DECK · LOCAL "
    scr.put(135, 4, deck_leg, pal.DIM, pal.BG)


def _draw_full_left(scr: cv.DeckCanvas, frame: _FullFrame) -> None:
    snap, layout, t, settled = frame.snap, frame.layout, frame.t, frame.settled
    qx, qy, qw, qh = layout.qa_panel
    sig_word = "signed" if snap.signed else "local"
    scr.panel(
        qx,
        qy,
        qw,
        qh,
        _row_card_title(snap),
        pal.CYAN,
        right=f"{snap.recipe} · {snap.language} · {sig_word}",
        right_fg=pal.DIM,
        border=pal.GUTTER,
        bg=pal.PANEL,
    )
    q_txt = snap.question if settled else cv.typed(snap.question, t, 0.08, cps=185.0)
    a_txt = snap.answer if settled else cv.typed(snap.answer, t, 0.42, cps=240.0)
    key_ready = settled or t >= _T_KEY_READY
    p1, p2 = _row_pills(snap)

    scr.pill(3, 6, p1, pal.CYAN, pal.DEEP, bold=True)
    if q_txt:
        scr.wrap_text(7, 6, 85, 2, q_txt, pal.ICE, bold=True)

    scr.pill(3, 9, p2, pal.GREEN, pal.DEEP, bold=True)
    if a_txt:
        scr.wrap_text(7, 9, 85, 3, a_txt, pal.BODY)

    scr.pill(3, 12, "KEY", pal.GOLD, pal.DEEP, bold=True)
    if key_ready:
        scr.pill(9, 12, cv.fit(snap.key_summary, 58), pal.STORM, pal.GOLD, bold=True)
    else:
        scr.put(9, 12, "resolving inline key summary…", pal.SLATE, pal.PANEL)
    scr.rput(93, 12, cv.fit(snap.generator_model, 24), pal.SLATE, pal.PANEL)

    _draw_full_proof_bay(scr, frame)
    _draw_full_checks_and_judge(scr, snap, layout, t, settled=settled)
    _draw_full_lineage(scr, snap, layout, t, settled=settled)


def _draw_full_proof_bay(scr: cv.DeckCanvas, frame: _FullFrame) -> None:
    snap, layout, t, settled, inline_images = (
        frame.snap,
        frame.layout,
        frame.t,
        frame.settled,
        frame.opts.inline_images,
    )
    proof_locked = settled or t >= _T_PROOF_LOCKED
    vis = snap.visual_proof
    txt = snap.text_proof
    titles = {
        "dual": "ADAPTIVE DUAL PROOF BAY · VISUAL + TEXT",
        "visual_only": "ADAPTIVE PROOF BAY · VISUAL ONLY",
        "text_only": "ADAPTIVE PROOF BAY · TEXT QUOTE",
        "metadata": "PROVENANCE BAY · ROW METADATA",
    }
    right_refs = (
        f"{vis.ref} + {txt.ref}"
        if vis and txt
        else (vis.ref if vis else (txt.ref if txt else f"{snap.table} · p.{snap.page_no}"))
    )
    px, py, pw, ph = layout.proof_panel
    scr.panel(
        px,
        py,
        pw,
        ph,
        titles[snap.proof_mode],
        pal.NEON,
        right=right_refs,
        right_fg=pal.CYAN,
        border=pal.NEON if proof_locked else pal.GUTTER,
        bg=pal.PANEL,
    )
    if vis is not None:
        _draw_full_visual_proof(scr, snap, t, settled=settled, inline_images=inline_images)
    elif txt is not None:
        _draw_full_text_proof(scr, snap, t, settled=settled)
    else:
        scr.put(3, 16, cv.fit(f"Source file: {snap.filename}", 90), pal.ICE, pal.PANEL, bold=True)
        scr.put(3, 18, cv.fit(f"Document sha256: {snap.doc_sha256}", 90), pal.DIM, pal.PANEL)
        scr.put(
            3, 20, cv.fit(f"Route: {snap.route_short} · Engine: {snap.page_engine}", 90), pal.BODY, pal.PANEL
        )
        scr.put(
            3,
            22,
            cv.fit(f"Table: {snap.table} · {len(snap.elements)} elements on p.{snap.page_no}", 90),
            pal.TEAL,
            pal.PANEL,
        )


def _draw_full_visual_proof(
    scr: cv.DeckCanvas,
    snap: DeckSnapshot,
    t: float,
    *,
    settled: bool,
    inline_images: bool,
) -> None:
    vis = snap.visual_proof
    if vis is None:
        return
    txt = snap.text_proof
    crop_rev = 1.0 if settled else cv.ease_out(cv.span(t, 0.72, 0.62), 2.3)
    if crop_rev > _CROP_SHOW_MIN:
        if inline_images and vis.asset_path is not None:
            scr.box(3, 16, 28, 7, pal.GUTTER, pal.VOID, style="round")
            scr.pill(4, 16, cv.fit(f"PROOF 1 · {vis.ref}", 24), pal.NEON, pal.DEEP, bold=True)
            scr.add_slot("crop", 4, 17, 26, 5)
        else:
            cv.paint_crop_wireframe(
                scr,
                (3, 16, 28, 7),
                label=f"PROOF 1 · {vis.ref}",
                sha_short=f"{vis.asset_sha256[:10]}…",
                norm_str=vis.norm_str,
                size_str=vis.size_str,
            )
            scr.pill(4, 16, cv.fit(f"PROOF 1 · {vis.ref}", 24), pal.NEON, pal.DEEP, bold=True)
    scr.put(3, 23, cv.fit(f"sha {vis.asset_sha256[:8]}… · {vis.size_str}", 28), pal.DIM, pal.PANEL)
    scr.vline(32, 16, 8, "│", pal.LINE, pal.PANEL)
    if txt is not None:
        px = scr.pill(34, 16, "PROOF 2", pal.NEON, pal.DEEP, bold=True)
        scr.put(px + 1, 16, cv.fit(txt.ref, 22), pal.CYAN, pal.PANEL, bold=True)
        scr.rput(93, 16, cv.fit(txt.box_str, 24), pal.DIM, pal.PANEL)
        if settled or t >= _T_QUOTE_START:
            q_quote = txt.quote if settled else cv.typed(txt.quote, t, _T_QUOTE_START, cps=130.0)
            n_q = _draw_wrapped_quote(scr, (34, 17, 58, 2), q_quote, bar_col=pal.NEON)
            span_row = 17 + max(1, n_q)
            scr.put(
                34,
                span_row,
                cv.fit(f"span {txt.span_str} · precision: {txt.precision} · verbatim match", 59),
                pal.SLATE,
                pal.PANEL,
            )
    else:
        vx = scr.pill(34, 16, "VISUAL PROOF ONLY", pal.GOLD, pal.DEEP, bold=True)
        scr.pill(vx + 1, 16, "1 LOCKED", pal.TEAL, pal.DEEP, bold=True)
        scr.rput(93, 16, cv.fit(vis.box_str, 22), pal.DIM, pal.PANEL)
        if settled or t >= _T_QUOTE_START:
            note = f"Visual-only grounding ({snap.recipe}) · no text span"
            q_note = note if settled else cv.typed(note, t, _T_QUOTE_START, cps=95.0)
            _draw_wrapped_quote(scr, (34, 17, 60, 1), q_note, bar_col=pal.GOLD)
            scr.put(34, 18, cv.fit(f"anchor {vis.ref} · source {snap.short_file}", 59), pal.SLATE, pal.PANEL)
    if crop_rev > _CROP_META_MIN:
        meta = f"{vis.ref} · {vis.box_str}" if txt is not None else f"{vis.ref} · {vis.size_str}"
        lock_msg = (
            f"★ dual lock: figure crop + verbatim quote grounded on p.{snap.page_no}"
            if txt is not None
            else f"★ visual-only lock: figure crop grounded on p.{snap.page_no}"
        )
        scr.put(34, 20, "VISUAL CROP", pal.GOLD, pal.PANEL, bold=True)
        scr.put(46, 20, cv.fit(meta, 47), pal.DIM, pal.PANEL)
        scr.wrap_text(34, 21, 59, 2, vis.caption, pal.BODY, pal.PANEL)
        scr.put(34, 23, cv.fit(lock_msg, 59), pal.TEAL, pal.PANEL)


def _draw_full_text_proof(scr: cv.DeckCanvas, snap: DeckSnapshot, t: float, *, settled: bool) -> None:
    txt = snap.text_proof
    if txt is None:
        return
    px = scr.pill(3, 16, "PROOF 1 · TEXT", pal.NEON, pal.DEEP, bold=True)
    scr.put(px + 1, 16, cv.fit(txt.ref, 36), pal.CYAN, pal.PANEL, bold=True)
    scr.rput(93, 16, cv.fit(txt.box_str, 28), pal.DIM, pal.PANEL)
    n_q = 1
    if settled or t >= _T_TEXT_QUOTE_START:
        q_quote = txt.quote if settled else cv.typed(txt.quote, t, _T_TEXT_QUOTE_START, cps=165.0)
        n_q = max(1, _draw_wrapped_quote(scr, (3, 17, 88, 2), q_quote, bar_col=pal.NEON))
    scr.put(
        3,
        17 + n_q,
        cv.fit(f"span {txt.span_str} · precision: {txt.precision} · verbatim match", 90),
        pal.SLATE,
        pal.PANEL,
    )
    mx = scr.put(3, 20, "TEXT-ONLY MODE", pal.CYAN, pal.PANEL, bold=True)
    scr.put(mx, 20, cv.fit(f" · no figure crop required ({snap.recipe})", 94 - mx), pal.DIM, pal.PANEL)
    scr.put(3, 21, cv.fit(f"source {snap.short_file} · {snap.route_short}", 90), pal.SLATE, pal.PANEL)
    scr.put(
        3,
        23,
        cv.fit(f"★ text lock: verbatim evidence grounded on p.{snap.page_no} ({snap.route_short})", 90),
        pal.TEAL,
        pal.PANEL,
    )


def _draw_full_checks_and_judge(
    scr: cv.DeckCanvas,
    snap: DeckSnapshot,
    layout: DeckLayout,
    t: float,
    *,
    settled: bool,
) -> None:
    checks = snap.checks
    p_chk, n_chk = _checks_counts(snap)
    total_slots = max(1, n_chk)
    lit_chks = n_chk if settled else min(n_chk, int(cv.clamp(cv.span(t, 1.35, 0.78)) * n_chk + 0.001))
    passed_so_far = sum(1 for item in checks[:lit_chks] if item.passed)
    chk_ratio = passed_so_far / total_slots if n_chk else 1.0

    ckx, cky, ckw, ckh = layout.checks_panel
    scr.panel(
        ckx,
        cky,
        ckw,
        ckh,
        "CHECKS",
        pal.GREEN,
        right=f"{passed_so_far}/{n_chk} PASS" if n_chk else "0 CHECKS",
        right_fg=pal.GREEN if passed_so_far == n_chk else pal.GOLD,
        border=pal.GUTTER,
        bg=pal.PANEL,
    )
    per_col = 5 if n_chk > _CHECK_GRID_THRESHOLD else 3
    for i, chk in enumerate(checks[:10]):
        cx = 3 if i < per_col else 25
        cy = 26 + (i % per_col)
        if i < lit_chks:
            scr.put(cx, cy, "●", pal.GREEN if chk.passed else pal.CORAL, pal.PANEL)
            scr.put(
                cx + 2,
                cy,
                "✓" if chk.passed else "✗",
                pal.TEAL if chk.passed else pal.CORAL,
                pal.PANEL,
                bold=True,
            )
            scr.put(cx + 4, cy, cv.fit(chk.name, 16), pal.ICE, pal.PANEL)
        else:
            scr.put(cx, cy, "○", pal.GUTTER, pal.PANEL)
            scr.put(cx + 4, cy, cv.fit(chk.name, 16), pal.SLATE, pal.PANEL)
    if n_chk <= _CHECK_GRID_THRESHOLD:
        scr.put(
            3,
            30,
            cv.fit(f"· {p_chk}/{n_chk} gates · {snap.recipe}", 42),
            pal.TEAL if lit_chks == n_chk else pal.SLATE,
            pal.PANEL,
        )
    scr.hline(2, 31, 44, "─", pal.LINE, pal.PANEL)
    cv.draw_vu(scr, 3, 32, 42, chk_ratio, label=f"{passed_so_far}/{n_chk}", label_bg=pal.GREEN, bg=pal.PANEL)

    jdg = snap.judge
    j_pass, j_tot = jdg.passed_votes, max(1, jdg.total_votes)
    judge_u = 1.0 if settled else cv.ease_out(cv.span(t, 1.55, 0.80), 2.0)
    votes_lit = j_pass if settled else min(j_pass, int(judge_u * (j_pass + 0.05)))
    conf_lvl = (j_pass / j_tot) * judge_u
    jdg_ready = settled or (votes_lit >= j_pass and judge_u >= _JUDGE_READY_U)
    ok_verdict = jdg.verdict in ("SUPPORTED", "VERIFIED")
    verdict_col = pal.GREEN if ok_verdict else (pal.GOLD if not jdg.judged else pal.CORAL)
    judge_right = (
        f"{votes_lit}/{j_tot} {jdg.verdict}"
        if (jdg_ready and jdg.judged)
        else (jdg.verdict if jdg_ready else f"{votes_lit}/{j_tot} VOTING")
    )

    jx, jy, jw, jh = layout.judge_panel or (48, 25, 47, 9)
    scr.panel(
        jx,
        jy,
        jw,
        jh,
        "JUDGE" if snap.table == "qa_pairs" else "VERDICT",
        pal.LILAC,
        right=judge_right,
        right_fg=verdict_col if jdg_ready else pal.GOLD,
        border=pal.GUTTER,
        bg=pal.PANEL,
    )
    dot_count = min(5, j_tot)
    for vi in range(dot_count):
        lit_dot = vi < votes_lit
        scr.put(50 + vi * 2, 26, "●" if lit_dot else "○", verdict_col if lit_dot else pal.GUTTER, pal.PANEL)
    pill_x = 50 + dot_count * 2 + 1
    if jdg_ready:
        scr.pill(pill_x, 26, jdg.verdict, verdict_col, pal.DEEP, bold=True)
    else:
        scr.put(pill_x, 26, "EVALUATING…", pal.GOLD, pal.PANEL, bold=True)
    scr.rput(93, 26, f"{j_pass} of {j_tot} votes" if jdg.judged else "local check", pal.DIM, pal.PANEL)

    scr.put(50, 27, cv.fit(jdg.model, 43), pal.CYAN, pal.PANEL)
    cv.draw_vu(scr, 50, 28, 43, conf_lvl, label="CONF", label_bg=pal.LILAC, bg=pal.PANEL)
    if votes_lit >= 1 or not jdg.judged:
        det = jdg.detail if settled else cv.typed(jdg.detail, t, 1.65, cps=230.0)
        scr.wrap_text(50, 29, 43, 4, det, pal.BODY, pal.PANEL)


def _draw_full_lineage(
    scr: cv.DeckCanvas,
    snap: DeckSnapshot,
    layout: DeckLayout,
    t: float,
    *,
    settled: bool,
) -> None:
    n_hops = len(snap.hops)
    lx, ly, lw, lh = layout.lineage_panel
    scr.panel(
        lx,
        ly,
        lw,
        lh,
        f"LINEAGE · {n_hops} HOPS",
        pal.BLUE,
        right=snap.breadcrumb,
        right_fg=pal.DIM,
        border=pal.GUTTER,
        bg=pal.PANEL,
    )
    scr.put(3, 35, "HOP", pal.SLATE, pal.PANEL, bold=True)
    scr.put(14, 35, "TARGET / HASH", pal.SLATE, pal.PANEL, bold=True)
    scr.put(41, 35, "PROVENANCE PAYLOAD", pal.SLATE, pal.PANEL, bold=True)
    scr.put(75, 35, "TOOL / STAGE", pal.SLATE, pal.PANEL, bold=True)

    for i, hop in enumerate(snap.hops[:5]):
        ry = layout.lineage_rows[i]
        hop_u = 1.0 if settled else cv.span(t, 1.65 + i * 0.14, 0.25)
        lit = settled or hop_u > _HOP_LIT_MIN
        rc = pal.HOP_COLORS[i % len(pal.HOP_COLORS)]
        is_bridge = hop.highlight
        row_bg = pal.SEL if (is_bridge and lit) else pal.PANEL
        if row_bg != pal.PANEL:
            scr.fill(2, ry, 92, 1, " ", pal.ICE, row_bg)

        node_ch = "◉" if (is_bridge and lit) else ("◆" if lit else "○")
        scr.put(3, ry, node_ch, rc if lit else pal.GUTTER, row_bg, bold=lit)
        scr.put(5, ry, f"{cv.fit(hop.name, 8):<8}", rc if lit else pal.SLATE, row_bg, bold=lit)
        scr.put(
            14,
            ry,
            cv.fit(hop.target, 26),
            (pal.WHITE if is_bridge else pal.ICE) if lit else pal.SLATE,
            row_bg,
            bold=is_bridge and lit,
        )
        scr.put(41, ry, cv.fit(hop.payload, 33), pal.BODY if lit else pal.SLATE, row_bg)
        scr.put(
            75, ry, cv.fit(hop.tool, 19), (pal.CYAN if is_bridge else pal.DIM) if lit else pal.SLATE, row_bg
        )

    scr.hline(2, 41, 92, "─", pal.LINE, pal.PANEL)
    signer_lbl = f"ECDSA P-256 signer {snap.signer}" if snap.signed else "local workspace (unsigned)"
    sha_lbl = f"{snap.doc_sha256[:12]}…" if snap.doc_sha256 else snap.row_id
    scr.put(3, 42, cv.fit(f"{signer_lbl} · sha256 {sha_lbl}", 56), pal.DIM, pal.PANEL)
    hops_ready = settled or t >= _T_REELS_LOCKED
    scr.rput(
        93,
        42,
        f"{n_hops}/{n_hops} hops verified · deterministic" if hops_ready else "verifying provenance chain…",
        pal.TEAL if hops_ready else pal.SLATE,
        pal.PANEL,
        bold=hops_ready,
    )


def _vernier_fit_bounds(
    width_pt: float,
    height_pt: float,
    *,
    inline_fit: bool,
) -> tuple[float, float, float, float]:
    if inline_fit and width_pt > 0.0 and height_pt > 0.0:
        fit_scale = min(_BM_W / width_pt, (_BM_H * _CELL_ASPECT) / height_pt)
        fit_w = width_pt * fit_scale
        fit_h = (height_pt * fit_scale) / _CELL_ASPECT
        img_c0 = _BM_X + (_BM_W - fit_w) * 0.5
        img_r0 = _BM_Y + (_BM_H - fit_h) * 0.5
        return img_c0, img_c0 + fit_w, img_r0, img_r0 + fit_h
    return 103.0, 157.0, float(_PG_ROW), float(_PG_ROW + _PG_H - 1)


def _proof_y_bounds(
    y_frac: float,
    y0_frac: float | None,
    y1_frac: float | None,
    half_fallback: float,
) -> tuple[float, float]:
    if y0_frac is not None and y1_frac is not None:
        lo = cv.clamp(min(y0_frac, y1_frac))
        hi = cv.clamp(max(y0_frac, y1_frac), lo, 1.0)
        return lo, hi
    mid = cv.clamp(y_frac)
    return cv.clamp(mid - half_fallback), cv.clamp(mid + half_fallback)


def _map_vernier_rows(
    y0_frac: float,
    y1_frac: float,
    *,
    img_r0: float,
    img_r1: float,
    inline_fit: bool,
) -> tuple[int, int]:
    if not inline_fit:
        iy = _PG_ROW + 1
        ih = _PG_H - 2
        r0 = max(iy, min(iy + ih - 1, iy + round(y0_frac * ih)))
        r1 = max(r0, min(iy + ih - 1, iy + round(y1_frac * ih) - 1))
        return r0, r1
    span_r = max(1e-6, img_r1 - img_r0)
    py0 = img_r0 + y0_frac * span_r
    py1 = img_r0 + y1_frac * span_r
    r0 = math.ceil(py0 - 0.5)
    r1 = math.floor(py1 - 0.5)
    if r1 < r0:
        mid = round((py0 + py1) * 0.5 - 0.5)
        r0 = mid
        r1 = mid
    r0 = max(_PG_ROW, min(_PG_ROW + _PG_H - 1, r0))
    r1 = max(r0, min(_PG_ROW + _PG_H - 1, r1))
    return r0, r1


def _draw_vernier_x_ruler(
    scr: cv.DeckCanvas,
    w_pt: int,
    *,
    img_c0: float,
    img_c1: float,
    inline_fit: bool,
) -> None:
    scr.put(99, 7, "pt", pal.SLATE, pal.PANEL)
    w_str = f"{w_pt}"
    if inline_fit:
        x0_col = round(img_c0)
        x1_col = round(img_c1)
        max_right_start = x1_col - len(w_str)
        scr.put(x0_col, 7, "0", pal.SLATE, pal.PANEL)
        prev_end = x0_col + 1
        for step in range(1, 5):
            lbl = f"{round(w_pt * step * 0.2)}"
            cx = round(img_c0 + step * 0.2 * (img_c1 - img_c0) - len(lbl) * 0.5)
            if cx > prev_end and cx + len(lbl) < max_right_start:
                scr.put(cx, 7, lbl, pal.SLATE, pal.PANEL)
                prev_end = cx + len(lbl)
        scr.rput(x1_col, 7, w_str, pal.DIM, pal.PANEL)
        return
    scr.put(103, 7, "0", pal.SLATE, pal.PANEL)
    for step in range(1, 5):
        lbl = f"{round(w_pt * step * 0.2)}"
        cx = 103 + round(step * 0.2 * (_PG_W - 1)) - len(lbl) // 2
        scr.put(cx, 7, lbl, pal.SLATE, pal.PANEL)
    scr.rput(157, 7, w_str, pal.DIM, pal.PANEL)


def _vernier_y_labels(h_pt: int, *, img_r0: float, img_r1: float, inline_fit: bool) -> dict[int, str]:
    if inline_fit:
        img_h = max(1e-6, img_r1 - img_r0)
        labels: dict[int, str] = {}
        for step in range(6):
            frac = step * 0.2
            ry = max(_PG_ROW, min(_PG_ROW + _PG_H - 1, round(img_r0 + frac * img_h - 0.5)))
            if step == 0:
                val = 0
            elif step == _VERNIER_Y_MAX_STEP:
                val = h_pt
            else:
                val = round(cv.clamp((ry + 0.5 - img_r0) / img_h) * h_pt)
            labels[ry] = f"{val:3d}"
        return labels
    y_rows = (8, 14, 21, 27, 34, 39)
    return {
        r: f"{round(h_pt * (r - _PG_ROW) / (_PG_H - 1)):3d}" if r != y_rows[-1] else f"{h_pt:3d}"
        for r in y_rows
    }


def _draw_full_vernier_bay(scr: cv.DeckCanvas, frame: _FullFrame) -> None:
    snap, layout, t, settled, inline_images = (
        frame.snap,
        frame.layout,
        frame.t,
        frame.settled,
        frame.opts.inline_images,
    )
    proofs = _proof_count(snap)
    lock_lbl = f"{len(snap.elements)} boxes · {_proof_label(proofs)} locked"
    px, py, pw, ph = layout.page_panel or (98, 5, 61, 39)

    scr.panel(
        px,
        py,
        pw,
        ph,
        cv.fit(f"PAGE {snap.page_no:02d} · {snap.short_file}", 23),
        pal.GOLD,
        right=lock_lbl,
        right_fg=pal.CYAN,
        border=pal.GUTTER,
        bg=pal.PANEL,
    )
    scr.put(100, 6, cv.fit(snap.subject_heading, 57), pal.ICE, pal.PANEL, bold=True)

    w_pt = round(snap.width_pt)
    h_pt = round(snap.height_pt)
    inline_fit = inline_images and snap.can_render_page
    img_c0, img_c1, img_r0, img_r1 = _vernier_fit_bounds(snap.width_pt, snap.height_pt, inline_fit=inline_fit)
    _draw_vernier_x_ruler(scr, w_pt, img_c0=img_c0, img_c1=img_c1, inline_fit=inline_fit)

    y_labels = _vernier_y_labels(h_pt, img_r0=img_r0, img_r1=img_r1, inline_fit=inline_fit)
    lock_u = 1.0 if settled else cv.span(t, 1.20, 0.50)

    fig_r0 = fig_r1 = -1
    if snap.visual_proof is not None:
        vy0, vy1 = _proof_y_bounds(
            snap.visual_proof.y_frac,
            snap.visual_proof.y0_frac,
            snap.visual_proof.y1_frac,
            _VIS_SPAN_HALF_FALLBACK,
        )
        fig_r0, fig_r1 = _map_vernier_rows(vy0, vy1, img_r0=img_r0, img_r1=img_r1, inline_fit=inline_fit)
    txt_r0 = txt_r1 = -1
    if snap.text_proof is not None:
        ty0, ty1 = _proof_y_bounds(
            snap.text_proof.y_frac,
            snap.text_proof.y0_frac,
            snap.text_proof.y1_frac,
            _TXT_SPAN_HALF_FALLBACK,
        )
        txt_r0, txt_r1 = _map_vernier_rows(ty0, ty1, img_r0=img_r0, img_r1=img_r1, inline_fit=inline_fit)

    for ry in range(_PG_ROW, _PG_ROW + _PG_H):
        if ry in y_labels:
            scr.put(99, ry, y_labels[ry], pal.DIM, pal.PANEL)
        in_vis = fig_r0 <= ry <= fig_r1 and lock_u > _VERNIER_LOCK_MIN
        in_txt = txt_r0 <= ry <= txt_r1 and lock_u > _VERNIER_LOCK_MIN
        if in_vis and in_txt:
            scr.put(102, ry, "║", pal.NEON, pal.PANEL, bold=True)
        elif in_vis:
            scr.put(102, ry, "┃", pal.NEON, pal.PANEL, bold=True)
        elif in_txt:
            scr.put(102, ry, "┃", pal.CYAN, pal.PANEL, bold=True)
        elif ry in y_labels:
            scr.put(102, ry, "├", pal.DIM, pal.PANEL)
        else:
            scr.put(102, ry, "·", pal.LINE, pal.PANEL)

    if inline_fit:
        scr.box(103, _PG_ROW, _PG_W, _PG_H, pal.GUTTER, pal.VOID, style="single")
        scr.add_slot("page", 104, _PG_ROW + 1, _PG_W - 2, _PG_H - 2)
    else:
        cv.paint_page_wireframe(
            scr,
            (103, _PG_ROW, _PG_W, _PG_H),
            snap.elements,
            (snap.width_pt, snap.height_pt),
            figure_size_str=snap.visual_proof.size_str if snap.visual_proof else "",
            show_boxes=settled or t >= _T_PAGE_BOXES_SHOW,
            show_active=settled or t >= _T_PAGE_ACTIVE_SHOW,
        )

    scr.hline(99, 40, 59, "─", pal.LINE, pal.PANEL)
    _draw_vernier_footer(scr, snap, lock_lbl=lock_lbl)


def _draw_vernier_footer(scr: cv.DeckCanvas, snap: DeckSnapshot, *, lock_lbl: str) -> None:
    w_pt = round(snap.width_pt)
    h_pt = round(snap.height_pt)
    proofs = _proof_count(snap)
    x = scr.put(100, 41, "■", pal.BLUE, pal.PANEL)
    x = scr.put(x + 1, 41, "pic  ", pal.DIM, pal.PANEL)
    x = scr.put(x, 41, "■", pal.TEAL, pal.PANEL)
    x = scr.put(x + 1, 41, "text  ", pal.DIM, pal.PANEL)
    x = scr.put(x, 41, "■", pal.LILAC, pal.PANEL)
    x = scr.put(x + 1, 41, "hdr  ", pal.DIM, pal.PANEL)
    x = scr.put(x, 41, "■", pal.GOLD, pal.PANEL)
    x = scr.put(x + 1, 41, "cap  ", pal.DIM, pal.PANEL)
    x = scr.put(x, 41, "★", pal.NEON, pal.PANEL, bold=True)
    scr.put(x + 1, 41, f"proof ({proofs})", pal.ICE, pal.PANEL, bold=True)
    scr.rput(157, 41, f"{w_pt}\u00d7{h_pt} pt", pal.DIM, pal.PANEL)

    scr.put(100, 42, lock_lbl, pal.ICE, pal.PANEL, bold=True)
    conf_str = f" {snap.language_confidence:.2f}" if snap.language_confidence is not None else ""
    scr.rput(
        157,
        42,
        f"p.{snap.page_no:03d}/{snap.total_pages:03d} · {snap.language}{conf_str}",
        pal.SLATE,
        pal.PANEL,
    )


def _render_compact(
    snap: DeckSnapshot,
    layout: DeckLayout,
    t: float,
    *,
    settled: bool,
    opts: RenderOptions,
) -> cv.DeckCanvas:
    scr = cv.DeckCanvas(layout.width, layout.height, fill_bg=pal.BG)
    _draw_compact_crown(scr, snap, layout, t, settled=settled, opts=opts)
    _draw_compact_left(scr, snap, layout, inline_images=opts.inline_images)
    _draw_compact_page(scr, snap, layout, inline_images=opts.inline_images)
    _draw_toast(scr, opts.toast_text)
    cv.draw_status_bar(
        scr,
        pill_label="LIVE DECK",
        pill_bg=pal.CYAN,
        msg=f"{snap.route_short} · compact {layout.width}x{layout.height}",
        keys=_keys_for(opts),
    )
    return scr


def _draw_compact_crown(  # noqa: PLR0913
    scr: cv.DeckCanvas,
    snap: DeckSnapshot,
    layout: DeckLayout,
    t: float,
    *,
    settled: bool,
    opts: RenderOptions,
) -> None:
    w = layout.width
    p_chk, n_chk = _checks_counts(snap)
    j_pass, j_tot = snap.judge.passed_votes, max(1, snap.judge.total_votes)
    proofs = _proof_count(snap)

    scr.fill(0, 0, w, 1, " ", pal.ICE, pal.DEEP)
    x = scr.pill(1, 0, "C2M", pal.CYAN, pal.DEEP, bold=True)
    scr.put(x, 0, "▌", pal.BLUE, pal.DEEP)
    x = scr.pill(x + 1, 0, "SIGNAL DECK", pal.LILAC, pal.DEEP, bold=True)
    x = scr.put(x + 1, 0, "\u276f ", pal.LILAC, pal.DEEP, bold=True)
    scr.put(
        x, 0, cv.fit(f"c2m show {snap.row_id} · {snap.short_file}", max(16, w - x - 26)), pal.ICE, pal.DEEP
    )
    scr.pill(w - 19, 0, f"{p_chk}/{n_chk}", pal.GREEN if p_chk == n_chk else pal.GOLD, pal.DEEP)
    scr.pill(
        w - 12,
        0,
        f"{j_pass}/{j_tot}" if snap.judge.judged else "---",
        pal.CYAN if snap.judge.judged else pal.GUTTER,
        pal.DEEP,
    )
    scr.pill(w - 6, 0, f"P{snap.page_no:02d}", pal.GOLD, pal.DEEP)

    scr.fill(1, 1, w - 2, 3, " ", pal.ICE, pal.DEEP)
    if layout.crown_fft is not None:
        fx, _fy, fw, _fh = layout.crown_fft
        _draw_crown_fft(scr, layout.crown_fft, t, settled=settled, opts=opts)
        scr.vline(fx + fw + 1, 1, 3, "│", pal.LINE, pal.DEEP)

    target_stage = max(0, min(16, snap.stage_index))
    stage_idx = (
        target_stage if settled else min(target_stage, int(cv.span(t, 0.0, 1.5) * (target_stage + 0.99)))
    )
    cv.draw_stage_rail(scr, layout.crown_rail[0] + 1, 1, stage_idx, bg=pal.DEEP, compact=True)

    if layout.crown_reels is not None:
        rx, _, reels_w, _ = layout.crown_reels
        reels_settled = (settled or t >= _T_REELS_LOCKED) and opts.live_clock is None
        reel_now = opts.live_clock if opts.live_clock is not None else t
        scr.vline(rx - 2, 1, 3, "│", pal.LINE, pal.DEEP)
        scr.put(rx, 1, "C-17 · CrO2", pal.ORANGE, pal.DEEP, bold=True)
        cv.draw_reels(scr, rx, 2, reels_w, reel_now, settled=reels_settled, bg=pal.DEEP)
        scr.put(
            rx,
            3,
            cv.fit(f"{len(snap.elements)} el · {len(snap.hops)} hop · {proofs} prf", reels_w),
            pal.DIM,
            pal.DEEP,
        )
    scr.hline(1, 4, w - 2, "─", pal.GUTTER, pal.BG)


def _draw_compact_proof_bay(
    scr: cv.DeckCanvas,
    snap: DeckSnapshot,
    layout: DeckLayout,
    *,
    inline_images: bool,
) -> None:
    px, py, pw, prf_h = layout.proof_panel
    scr.panel(px, py, pw, prf_h, f"PROOF · {snap.proof_mode.upper()}", pal.NEON, border=pal.NEON)
    if snap.visual_proof is not None:
        crop_w = 22
        if inline_images and snap.visual_proof.asset_path is not None:
            scr.box(3, py + 1, crop_w, prf_h - 2, pal.NEON, pal.VOID, style="round")
            scr.add_slot("crop", 4, py + 2, crop_w - 2, prf_h - 4)
        else:
            cv.paint_crop_wireframe(
                scr,
                (3, py + 1, crop_w, prf_h - 2),
                label=snap.visual_proof.ref,
                sha_short=snap.visual_proof.asset_sha256[:8],
                norm_str=snap.visual_proof.norm_str,
                size_str=snap.visual_proof.size_str,
            )
        tx = 3 + crop_w + 2
        tw = pw - crop_w - 6
        if snap.text_proof is not None:
            _draw_wrapped_quote(scr, (tx, py + 1, tw, 2), snap.text_proof.quote, bar_col=pal.NEON)
            scr.wrap_text(tx, py + 4, tw, 2, snap.visual_proof.caption, pal.BODY, pal.PANEL)
        else:
            scr.put(tx, py + 1, "VISUAL PROOF ONLY", pal.GOLD, pal.PANEL, bold=True)
            scr.wrap_text(tx, py + 3, tw, 3, snap.visual_proof.caption, pal.BODY, pal.PANEL)
    elif snap.text_proof is not None:
        n_q = max(
            1, _draw_wrapped_quote(scr, (3, py + 1, pw - 4, 3), snap.text_proof.quote, bar_col=pal.NEON)
        )
        cue_y = py + 1 + n_q
        if cue_y < py + prf_h - 1:
            scr.put(
                3,
                cue_y,
                cv.fit("TEXT-ONLY MODE · no figure crop required", pw - 4),
                pal.CYAN,
                pal.PANEL,
            )


def _draw_compact_left(
    scr: cv.DeckCanvas,
    snap: DeckSnapshot,
    layout: DeckLayout,
    *,
    inline_images: bool,
) -> None:
    p_chk, n_chk = _checks_counts(snap)
    j_pass, j_tot = snap.judge.passed_votes, max(1, snap.judge.total_votes)
    qx, qy, left_w, qa_h = layout.qa_panel
    p1, p2 = _row_pills(snap)

    scr.panel(
        qx,
        qy,
        left_w,
        qa_h,
        _row_card_title(snap),
        pal.CYAN,
        right=f"{snap.recipe} · {snap.language}",
        border=pal.GUTTER,
    )
    scr.pill(3, qy + 1, p1, pal.CYAN, pal.DEEP)
    scr.wrap_text(7, qy + 1, left_w - 9, 2, snap.question, pal.ICE, bold=True)
    scr.pill(3, qy + 3, p2, pal.GREEN, pal.DEEP)
    scr.wrap_text(7, qy + 3, left_w - 9, 2, snap.answer, pal.BODY)
    scr.pill(3, qy + 5, "KEY", pal.GOLD, pal.DEEP)
    scr.pill(9, qy + 5, cv.fit(snap.key_summary, left_w - 14), pal.STORM, pal.GOLD)

    _draw_compact_proof_bay(scr, snap, layout, inline_images=inline_images)

    ckx, cky, half, cj_h = layout.checks_panel
    scr.panel(ckx, cky, half, cj_h, "CHECKS", pal.GREEN, right=f"{p_chk}/{n_chk}", border=pal.GUTTER)
    for i, chk in enumerate(snap.checks[: min(8, (cj_h - 3) * 2)]):
        cx = 3 if i % 2 == 0 else (half // 2 + 1)
        cy = cky + 1 + i // 2
        scr.put(
            cx, cy, "✓" if chk.passed else "✗", pal.TEAL if chk.passed else pal.CORAL, pal.PANEL, bold=True
        )
        scr.put(cx + 2, cy, cv.fit(chk.name, max(6, half // 2 - 4)), pal.ICE, pal.PANEL)
    cv.draw_vu(scr, 3, cky + cj_h - 2, half - 4, p_chk / max(1, n_chk), label="OK", label_bg=pal.GREEN)

    jx, jy, jw, jh = layout.judge_panel or (1 + half + 1, cky, left_w - half - 1, cj_h)
    judge_title = "JUDGE" if snap.table == "qa_pairs" else "VERDICT"
    judge_right = f"{j_pass}/{j_tot} {snap.judge.verdict}" if snap.judge.judged else snap.judge.verdict
    scr.panel(jx, jy, jw, jh, judge_title, pal.LILAC, right=judge_right, border=pal.GUTTER)
    scr.put(jx + 1, jy + 1, cv.fit(snap.judge.model, jw - 4), pal.CYAN, pal.PANEL)
    cv.draw_vu(scr, jx + 1, jy + 2, jw - 4, j_pass / j_tot, label="CF", label_bg=pal.LILAC)
    scr.wrap_text(jx + 1, jy + 3, jw - 4, max(1, jh - 4), snap.judge.detail, pal.BODY, pal.PANEL)

    lx, ly, lw, lin_h = layout.lineage_panel
    scr.panel(lx, ly, lw, lin_h, f"LINEAGE · {len(snap.hops)} HOPS", pal.BLUE, border=pal.GUTTER)
    for i, hop in enumerate(snap.hops[: max(1, lin_h - 2)]):
        rc = pal.HOP_COLORS[i % len(pal.HOP_COLORS)]
        scr.put(3, ly + 1 + i, "◉" if hop.highlight else "◆", rc, pal.PANEL, bold=True)
        scr.put(5, ly + 1 + i, f"{cv.fit(hop.name, 8):<8}", rc, pal.PANEL, bold=True)
        scr.put(14, ly + 1 + i, cv.fit(f"{hop.target} · {hop.payload}", lw - 17), pal.ICE, pal.PANEL)


def _draw_compact_page(
    scr: cv.DeckCanvas,
    snap: DeckSnapshot,
    layout: DeckLayout,
    *,
    inline_images: bool,
) -> None:
    proofs = _proof_count(snap)
    for x0, x1, row, color in layout.conduits:
        cv.draw_conduit(scr, x0, x1, row, color=color)

    if layout.page_panel is None:
        return
    right_x, py, right_w, body_h = layout.page_panel
    scr.panel(
        right_x,
        py,
        right_w,
        body_h,
        cv.fit(f"PAGE {snap.page_no:02d} · {snap.short_file}", max(12, right_w - 14)),
        pal.GOLD,
        border=pal.GUTTER,
    )
    scr.put(right_x + 2, py + 1, cv.fit(snap.subject_heading, right_w - 4), pal.ICE, pal.PANEL, bold=True)
    if inline_images and snap.can_render_page:
        scr.box(right_x + 2, py + 2, right_w - 4, body_h - 4, pal.GUTTER, pal.VOID, style="single")
        scr.add_slot("page", right_x + 3, py + 3, right_w - 6, body_h - 6)
    else:
        cv.paint_page_wireframe(
            scr,
            (right_x + 2, py + 2, right_w - 4, body_h - 4),
            snap.elements,
            (snap.width_pt, snap.height_pt),
            figure_size_str=snap.visual_proof.size_str if snap.visual_proof else "",
        )
    scr.put(
        right_x + 2,
        py + body_h - 2,
        cv.fit(
            f"{len(snap.elements)} boxes · {_proof_label(proofs)} · p.{snap.page_no}/{snap.total_pages}",
            right_w - 4,
        ),
        pal.DIM,
        pal.PANEL,
    )


def _render_narrow(
    snap: DeckSnapshot,
    layout: DeckLayout,
    t: float,
    *,
    settled: bool,
    opts: RenderOptions,
) -> cv.DeckCanvas:
    w, h = layout.width, layout.height
    scr = cv.DeckCanvas(w, h, fill_bg=pal.BG)
    p_chk, n_chk = _checks_counts(snap)
    j_pass, j_tot = snap.judge.passed_votes, max(1, snap.judge.total_votes)
    p1, p2 = _row_pills(snap)

    scr.fill(0, 0, w, 1, " ", pal.ICE, pal.DEEP)
    x = scr.pill(1, 0, "C2M", pal.CYAN, pal.DEEP)
    x = scr.pill(x + 1, 0, "DECK", pal.LILAC, pal.DEEP)
    scr.put(x + 1, 0, cv.fit(f"{snap.row_id} · {snap.short_file}", max(10, w - x - 18)), pal.ICE, pal.DEEP)
    scr.rput(w - 2, 0, f"p.{snap.page_no:03d}/{snap.total_pages:03d}", pal.GOLD, pal.DEEP, bold=True)

    scr.fill(0, 1, w, 1, " ", pal.BODY, pal.VOID)
    cv.draw_vu(
        scr,
        1,
        1,
        w - 2,
        (snap.stage_index + 1) / 17.0 if settled else cv.span(t, 0.0, 1.5),
        label=cv.STAGES_17[max(0, min(16, snap.stage_index))],
        label_bg=pal.BLUE,
        bg=pal.VOID,
    )

    qx, qy, qw, qh = layout.qa_panel
    scr.panel(qx, qy, qw, qh, _row_card_title(snap), pal.CYAN, right=snap.recipe, border=pal.GUTTER)
    scr.pill(3, qy + 1, p1, pal.CYAN, pal.DEEP)
    scr.wrap_text(7, qy + 1, w - 11, 2, snap.question, pal.ICE, bold=True)
    scr.pill(3, qy + 3, p2, pal.GREEN, pal.DEEP)
    scr.wrap_text(7, qy + 3, w - 11, 2, snap.answer, pal.BODY)
    scr.pill(3, qy + 5, "KEY", pal.GOLD, pal.DEEP)
    scr.put(9, qy + 5, cv.fit(snap.key_summary, w - 13), pal.GOLD, pal.PANEL, bold=True)

    px, py, pw, ph = layout.proof_panel
    scr.panel(px, py, pw, ph, f"PROOF · {snap.proof_mode.upper()}", pal.NEON, border=pal.NEON)
    if snap.text_proof is not None:
        _draw_wrapped_quote(scr, (3, py + 1, w - 6, 1), snap.text_proof.quote, bar_col=pal.NEON)
    if snap.visual_proof is not None:
        vis = snap.visual_proof
        row_v = py + 2 if snap.text_proof is not None else py + 1
        scr.put(
            3, row_v, cv.fit(f"VISUAL {vis.ref} · {vis.size_str} · {vis.caption}", w - 6), pal.GOLD, pal.PANEL
        )
    scr.put(
        3,
        py + 3,
        cv.fit(
            f"page {snap.page_no}/{snap.total_pages} · {len(snap.elements)} elements · {snap.route_short}",
            w - 6,
        ),
        pal.TEAL,
        pal.PANEL,
    )

    ckx, cky, ckw, ckh = layout.checks_panel
    if snap.judge.judged:
        cj_title = f"CHECKS {p_chk}/{n_chk} · JUDGE {j_pass}/{j_tot}"
    elif snap.table == "qa_pairs":
        cj_title = f"CHECKS {p_chk}/{n_chk} · JUDGE"
    else:
        cj_title = f"CHECKS {p_chk}/{n_chk} · VERDICT"
    scr.panel(ckx, cky, ckw, ckh, cj_title, pal.GREEN, right=snap.judge.verdict, border=pal.GUTTER)
    scr.put(3, cky + 1, cv.fit(f"{snap.judge.model} · {snap.judge.detail}", w - 6), pal.BODY, pal.PANEL)
    cv.draw_vu(scr, 3, cky + 2, w - 6, p_chk / max(1, n_chk), label="PASS", label_bg=pal.GREEN)

    lx, ly, lw, rem_h = layout.lineage_panel
    scr.panel(lx, ly, lw, rem_h, f"LINEAGE · {len(snap.hops)} HOPS", pal.BLUE, border=pal.GUTTER)
    for i, hop in enumerate(snap.hops[: max(1, rem_h - 2)]):
        rc = pal.HOP_COLORS[i % len(pal.HOP_COLORS)]
        line = f"◆ {cv.fit(hop.name, 8):<8} {cv.fit(hop.target + ' · ' + hop.payload, w - 18)}"
        scr.put(3, ly + 1 + i, line, rc, pal.PANEL)

    _draw_toast(scr, opts.toast_text)
    cv.draw_status_bar(
        scr,
        pill_label="DECK",
        pill_bg=pal.CYAN,
        msg=f"{snap.short_file} · p.{snap.page_no}/{snap.total_pages}",
        keys=_keys_for(opts),
    )
    return scr
