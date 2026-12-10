from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from chaos_to_model.cli.deck import palette as pal

FULL_MIN_W = 160
FULL_MIN_H = 45
COMPACT_MIN_W = 120
COMPACT_MIN_H = 36
NARROW_MIN_W = 80
NARROW_MIN_H = 26

HOP_COUNT = 5
STAGE_COUNT = 17

type Rect = tuple[int, int, int, int]
type LayoutMode = Literal["full", "compact", "narrow"]

_COMPACT_LEFT_MIN_W = 68
_COMPACT_LEFT_RATIO = 0.60
_COMPACT_REELS_MIN_ROOM = 18
_COMPACT_REELS_MAX_W = 24
_COMPACT_QA_H = 7
_COMPACT_PROOF_H = 8
_COMPACT_CJ_H = 7
_COMPACT_RAIL_X = 19
_COMPACT_RAIL_STEP = 3

_NARROW_QA_Y = 2
_NARROW_QA_H = 7
_NARROW_PROOF_H = 5
_NARROW_CJ_H = 4


@dataclass(frozen=True, slots=True)
class DeckLayout:
    mode: LayoutMode
    width: int
    height: int
    has_crown: bool
    crown: Rect | None
    crown_fft: Rect | None
    crown_rail: Rect
    crown_lcd: Rect | None
    crown_reels: Rect | None
    bridge_row: int
    tile_row: int
    qa_panel: Rect
    proof_panel: Rect
    checks_panel: Rect
    judge_panel: Rect | None
    lineage_panel: Rect
    page_panel: Rect | None
    lineage_x: int
    lineage_rows: tuple[int, ...]
    conduits: tuple[tuple[int, int, int, int], ...]


def build_layout(width: int, height: int) -> DeckLayout:
    if width >= FULL_MIN_W and height >= FULL_MIN_H:
        return _build_full_layout()
    if width >= COMPACT_MIN_W and height >= COMPACT_MIN_H:
        return _build_compact_layout(width, height)
    return _build_narrow_layout(width, height)


def _build_full_layout() -> DeckLayout:
    w, h = FULL_MIN_W, FULL_MIN_H
    return DeckLayout(
        mode="full",
        width=w,
        height=h,
        has_crown=True,
        crown=(0, 1, w, 4),
        crown_fft=(3, 1, 22, 3),
        crown_rail=(27, 1, 69, 4),
        crown_lcd=(97, 1, 33, 3),
        crown_reels=(132, 1, 26, 3),
        bridge_row=4,
        tile_row=2,
        qa_panel=(1, 5, 94, 9),
        proof_panel=(1, 14, 94, 11),
        checks_panel=(1, 25, 46, 9),
        judge_panel=(48, 25, 47, 9),
        lineage_panel=(1, 34, 94, 10),
        page_panel=(98, 5, 61, 39),
        lineage_x=3,
        lineage_rows=(36, 37, 38, 39, 40),
        conduits=(
            (94, 98, 19, pal.NEON),
            (94, 98, 38, pal.NEON),
            (94, 98, 39, pal.CYAN),
        ),
    )


def _build_compact_layout(width: int, height: int) -> DeckLayout:
    w = min(max(COMPACT_MIN_W, width), FULL_MIN_W - 1)
    h = min(max(COMPACT_MIN_H, height), FULL_MIN_H - 1)
    left_w = max(_COMPACT_LEFT_MIN_W, round(w * _COMPACT_LEFT_RATIO))
    right_x = left_w + 4
    right_w = max(8, w - right_x - 1)
    body_h = max(12, h - 6)
    half = left_w // 2
    y_proof = 5 + _COMPACT_QA_H
    y_cj = y_proof + _COMPACT_PROOF_H
    y_lin = y_cj + _COMPACT_CJ_H
    lin_h = max(7, body_h - _COMPACT_QA_H - _COMPACT_PROOF_H - _COMPACT_CJ_H)

    rail_end = _COMPACT_RAIL_X + STAGE_COUNT * _COMPACT_RAIL_STEP
    has_reels = rail_end + _COMPACT_REELS_MIN_ROOM < w - 2
    reels_w = min(_COMPACT_REELS_MAX_W, w - rail_end - 5)
    crown_reels = (rail_end + 3, 1, reels_w, 3) if has_reels else None

    return DeckLayout(
        mode="compact",
        width=w,
        height=h,
        has_crown=True,
        crown=(0, 1, w, 4),
        crown_fft=(2, 1, 14, 3),
        crown_rail=(_COMPACT_RAIL_X - 1, 1, STAGE_COUNT * _COMPACT_RAIL_STEP + 1, 4),
        crown_lcd=None,
        crown_reels=crown_reels,
        bridge_row=4,
        tile_row=2,
        qa_panel=(1, 5, left_w, _COMPACT_QA_H),
        proof_panel=(1, y_proof, left_w, _COMPACT_PROOF_H),
        checks_panel=(1, y_cj, half, _COMPACT_CJ_H),
        judge_panel=(1 + half + 1, y_cj, left_w - half - 1, _COMPACT_CJ_H),
        lineage_panel=(1, y_lin, left_w, lin_h),
        page_panel=(right_x, 5, right_w, body_h),
        lineage_x=3,
        lineage_rows=tuple(min(h - 2, y_lin + 1 + idx) for idx in range(HOP_COUNT)),
        conduits=((left_w + 1, right_x, y_proof + _COMPACT_PROOF_H // 2, pal.NEON),),
    )


def _build_narrow_layout(width: int, height: int) -> DeckLayout:
    w = max(NARROW_MIN_W, min(width, COMPACT_MIN_W - 1))
    h = max(NARROW_MIN_H, min(height, COMPACT_MIN_H))
    inner_w = max(4, w - 2)
    y_proof = _NARROW_QA_Y + _NARROW_QA_H
    y_cj = y_proof + _NARROW_PROOF_H
    y_lin = y_cj + _NARROW_CJ_H
    lin_h = max(4, h - y_lin - 1)
    return DeckLayout(
        mode="narrow",
        width=w,
        height=h,
        has_crown=False,
        crown=None,
        crown_fft=None,
        crown_rail=(1, 1, inner_w, 1),
        crown_lcd=None,
        crown_reels=None,
        bridge_row=1,
        tile_row=1,
        qa_panel=(1, _NARROW_QA_Y, inner_w, _NARROW_QA_H),
        proof_panel=(1, y_proof, inner_w, _NARROW_PROOF_H),
        checks_panel=(1, y_cj, inner_w, _NARROW_CJ_H),
        judge_panel=None,
        lineage_panel=(1, y_lin, inner_w, lin_h),
        page_panel=None,
        lineage_x=3,
        lineage_rows=tuple(min(h - 2, y_lin + 1 + idx) for idx in range(HOP_COUNT)),
        conduits=(),
    )
