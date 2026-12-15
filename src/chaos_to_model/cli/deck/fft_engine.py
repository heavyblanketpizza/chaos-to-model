"""Natural Harmonic-Field 22-band RTA FFT engine, OLED palettes, and smooth VU physics.

Ports the accepted `v4_r3` Signal Deck harmonic-field RTA synthesizer:
- 2-octave C2 quintic 1D value noise + 3 Gaussian register fBm swells + 3 standing cosine modes
- 0.62 spectral tilt damping + single-pass mean-preserving filter-bank coupling
- One-time startup 2-pass post-IIR per-band EQ calibration
- Smooth `tanh` attack slew limiter + causal asymmetric RTA IIR ballistics
- Zero-v0 kinematic peak-hold gravity + exact 30 Hz lattice with symmetric interpolation
- Smooth causal mode/palette crossfades and zero stage-index discontinuities
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Literal

from chaos_to_model.cli.deck import palette as pal

FFT_BANDS: int = 22
type FftMode = Literal["standby", "play", "flip", "rec", "rew", "stopping", "done", "error"]

_HZ = 30.0
_DT = 1.0 / _HZ
_EVAL_PREROLL_TICKS = 36
_RESEED_PREROLL_TICKS = 24
_MAX_LIVE_JUMP_S = 2.0
_FRAC_EPS = 1e-6
_LATTICE_EPS = 1e-9
_SLEW_EPS = 1e-6
_MIX_LO_EPS = 1e-4
_MIX_HI_EPS = 0.9999

_FADE_DEFAULT_S = 0.26
_FADE_REC_TO_REW_S = 0.28
_FADE_TO_DONE_S = 0.34

_ACT_NOMINAL = 0.72
_ACT_LOW_FLOOR = 0.55
_ACT_LOW_SPAN = 0.45
_ACT_HIGH_SPAN = 0.18
_QUIET_ACT_DEPTH = 0.35

_U32_MASK = 0xFFFFFFFF
_U32_INV = 1.0 / 4294967296.0
_HASH_P1 = 374761393
_HASH_P2 = 668265263
_HASH_P3 = 1274126177
_HASH_SHIFT_1 = 13
_HASH_SHIFT_2 = 16

_TILT_DAMP = 0.62
_CALIB_ITERS = 2
_CALIB_STEPS = 450
_CALIB_WARMUP = 90
_CALIB_SAMPLES = _CALIB_STEPS - _CALIB_WARMUP
_CALIB_MIN_AVG = 0.05
_CALIB_MIN_TRIM = 0.82
_CALIB_MAX_TRIM = 1.22

_MIN_BAR_LEVEL = 0.0
_MAX_BAR_LEVEL = 0.975
_MAX_PEAK_LEVEL = 0.985
_CAVITY_TOP = 0x131622
_WARM_IVORY = 0xFFF6E5
_HOT_LED_THRESHOLD = 0.76
_HOT_LED_SPAN = 0.24
_HOT_LED_LIFT = 0.22

_VU_PEAK_TAPS = 6
_VU_PEAK_STEP_S = 0.08
_VU_PEAK_DECAY = 0.025
_STEREO_GAIN = 1.18
_PEAK_DB_FLOOR = -48.0
_PEAK_DB_SPAN = 48.0


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    if not math.isfinite(value):
        return lo if math.isnan(value) or value < 0.0 else hi
    if value < lo:
        return lo
    return min(value, hi)


def _smooth(value: float) -> float:
    x = _clamp(value)
    return x * x * (3.0 - 2.0 * x)


def _hash01(ix: int, seed: int) -> float:
    h = ((ix * _HASH_P1) + (seed * _HASH_P2)) & _U32_MASK
    h = ((h ^ (h >> _HASH_SHIFT_1)) * _HASH_P3) & _U32_MASK
    return ((h ^ (h >> _HASH_SHIFT_2)) & _U32_MASK) * _U32_INV


def _vnoise(x: float, seed: int) -> float:
    i = math.floor(x)
    f = x - i
    u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0)
    sp2 = (seed * _HASH_P2) & _U32_MASK
    h0 = (i * _HASH_P1 + sp2) & _U32_MASK
    h0 = ((h0 ^ (h0 >> _HASH_SHIFT_1)) * _HASH_P3) & _U32_MASK
    a = ((h0 ^ (h0 >> _HASH_SHIFT_2)) & _U32_MASK) * _U32_INV
    h1 = ((i + 1) * _HASH_P1 + sp2) & _U32_MASK
    h1 = ((h1 ^ (h1 >> _HASH_SHIFT_1)) * _HASH_P3) & _U32_MASK
    b = ((h1 ^ (h1 >> _HASH_SHIFT_2)) & _U32_MASK) * _U32_INV
    return a + (b - a) * u


def _noise_series(k_start: int, n_ticks: int, step: float, phase: float, sp2: int) -> list[float]:
    x = k_start * step + phase
    i = math.floor(x)
    f = x - i
    h = (i * _HASH_P1 + sp2) & _U32_MASK
    h = ((h ^ (h >> _HASH_SHIFT_1)) * _HASH_P3) & _U32_MASK
    a = ((h ^ (h >> _HASH_SHIFT_2)) & _U32_MASK) * _U32_INV
    i1 = i + 1
    h = (i1 * _HASH_P1 + sp2) & _U32_MASK
    h = ((h ^ (h >> _HASH_SHIFT_1)) * _HASH_P3) & _U32_MASK
    b = ((h ^ (h >> _HASH_SHIFT_2)) & _U32_MASK) * _U32_INV
    delta = b - a
    out = [0.0] * n_ticks
    for idx in range(n_ticks):
        while f >= 1.0:
            f -= 1.0
            i1 += 1
            a = b
            h = (i1 * _HASH_P1 + sp2) & _U32_MASK
            h = ((h ^ (h >> _HASH_SHIFT_1)) * _HASH_P3) & _U32_MASK
            b = ((h ^ (h >> _HASH_SHIFT_2)) & _U32_MASK) * _U32_INV
            delta = b - a
        out[idx] = a + delta * (f * f * f * (f * (f * 6.0 - 15.0) + 10.0))
        f += step
    return out


@dataclass(frozen=True, slots=True)
class FftSnapshot:
    """Immutable 22-band RTA FFT snapshot for one frame."""

    levels: tuple[float, ...]
    peaks: tuple[float, ...]
    energy: float
    mode: FftMode
    palette_from: FftMode
    palette_to: FftMode
    palette_mix: float
    peak_alpha: float


@dataclass(frozen=True, slots=True)
class _BandBasis:
    u0: float
    r_low: float
    r_mid: float
    r_high: float
    m1: float
    m2: float
    m3: float
    f1: float
    f2: float
    p1: float
    p2: float
    s1: int
    s2: int
    sp1: int
    sp2: int


@dataclass(frozen=True, slots=True)
class _ModeProfile:
    mean: tuple[float, ...]
    std: tuple[float, ...]
    trim: tuple[float, ...]
    tau_atk: float
    tau_rel: float
    max_atk: float
    cpl_w: float
    rate: float
    crest_pow: float
    hang: float
    pk_g: float
    band_w: float
    reg_w: float
    mode_amt: float
    slope: float
    k_floor: float
    k_span: float
    min_v: float
    max_v: float
    quiet: bool = False


@dataclass(frozen=True, slots=True)
class _Ballistics:
    tau_atk: float
    tau_rel: float
    max_atk: float
    hang: float
    pk_g: float


@dataclass(slots=True)
class _RtaBuffers:
    env: list[float]
    pk: list[float]
    hold: list[float]
    fall: list[float]


@dataclass(frozen=True, slots=True)
class _TransitionSpec:
    mode_from: FftMode
    mode_to: FftMode
    t_change: float
    fade_dur: float


@dataclass(frozen=True, slots=True)
class _SnapshotMeta:
    mode: FftMode
    palette_from: FftMode
    palette_mix: float
    peak_alpha: float


@dataclass(frozen=True, slots=True)
class _PaletteSpec:
    stops: tuple[int, ...]
    horiz_a: int
    horiz_b: int
    horiz_weight: float


def _build_band_basis() -> tuple[tuple[_BandBasis, ...], float]:
    basis: list[_BandBasis] = []
    u0_norm = 0.0
    for b in range(FFT_BANDS):
        u = b / (FFT_BANDS - 1)
        uc = u - 0.5
        u0_norm += uc * uc

        w_l = math.exp(-(((u - 0.14) / 0.26) ** 2))
        w_m = math.exp(-(((u - 0.50) / 0.28) ** 2))
        w_h = math.exp(-(((u - 0.86) / 0.26) ** 2))
        w_sum = w_l + w_m + w_h

        f_base = 4.35 + 0.80 * u + 0.34 * (_hash01(b, 131) - 0.5)
        s1 = 1009 + b * 97
        s2 = 4001 + b * 131
        basis.append(
            _BandBasis(
                u0=uc,
                r_low=w_l / w_sum,
                r_mid=w_m / w_sum,
                r_high=w_h / w_sum,
                m1=math.cos(math.pi * u),
                m2=math.cos(2.0 * math.pi * u),
                m3=math.cos(3.0 * math.pi * u),
                f1=f_base,
                f2=f_base * (1.64 + 0.10 * _hash01(b, 257)),
                p1=_hash01(b, 389) * 37.0,
                p2=_hash01(b, 521) * 53.0,
                s1=s1,
                s2=s2,
                sp1=(s1 * _HASH_P2) & _U32_MASK,
                sp2=(s2 * _HASH_P2) & _U32_MASK,
            )
        )
    return tuple(basis), u0_norm


_BAND_BASIS, _U0_NORM = _build_band_basis()
_INV_U0_NORM = _TILT_DAMP / _U0_NORM

_REG_CHANNELS: tuple[tuple[float, float, int], ...] = (
    (2.55, 0.43, (691 * _HASH_P2) & _U32_MASK),
    (4.45, 2.17, (697 * _HASH_P2) & _U32_MASK),
    (2.35, 1.13, (701 * _HASH_P2) & _U32_MASK),
    (4.11, 4.27, (709 * _HASH_P2) & _U32_MASK),
    (2.85, 2.71, (719 * _HASH_P2) & _U32_MASK),
    (4.93, 0.89, (727 * _HASH_P2) & _U32_MASK),
    (3.15, 5.19, (733 * _HASH_P2) & _U32_MASK),
    (5.47, 3.41, (739 * _HASH_P2) & _U32_MASK),
    (1.40, 0.61, (809 * _HASH_P2) & _U32_MASK),
    (2.30, 2.39, (811 * _HASH_P2) & _U32_MASK),
    (2.95, 4.17, (821 * _HASH_P2) & _U32_MASK),
    (0.52, 1.90, (907 * _HASH_P2) & _U32_MASK),
)

_UNIT_TRIM: tuple[float, ...] = (1.0,) * FFT_BANDS

_MEAN_A: tuple[float, ...] = (
    0.44,
    0.53,
    0.59,
    0.64,
    0.64,
    0.64,
    0.62,
    0.60,
    0.60,
    0.59,
    0.56,
    0.55,
    0.54,
    0.52,
    0.51,
    0.52,
    0.51,
    0.50,
    0.47,
    0.43,
    0.38,
    0.33,
)
_STD_A: tuple[float, ...] = (
    0.12,
    0.14,
    0.17,
    0.18,
    0.19,
    0.20,
    0.19,
    0.19,
    0.17,
    0.14,
    0.14,
    0.16,
    0.15,
    0.17,
    0.16,
    0.15,
    0.14,
    0.14,
    0.12,
    0.11,
    0.09,
    0.08,
)

_MEAN_B: tuple[float, ...] = (
    0.46,
    0.54,
    0.62,
    0.67,
    0.70,
    0.70,
    0.68,
    0.67,
    0.67,
    0.67,
    0.66,
    0.66,
    0.66,
    0.66,
    0.68,
    0.70,
    0.72,
    0.73,
    0.71,
    0.66,
    0.56,
    0.48,
)
_STD_B: tuple[float, ...] = (
    0.12,
    0.14,
    0.17,
    0.20,
    0.19,
    0.19,
    0.21,
    0.19,
    0.19,
    0.20,
    0.17,
    0.18,
    0.20,
    0.18,
    0.20,
    0.20,
    0.19,
    0.19,
    0.16,
    0.17,
    0.16,
    0.12,
)

_MEAN_REW: tuple[float, ...] = (
    0.22,
    0.24,
    0.26,
    0.28,
    0.30,
    0.31,
    0.31,
    0.30,
    0.30,
    0.31,
    0.33,
    0.35,
    0.37,
    0.39,
    0.40,
    0.39,
    0.37,
    0.35,
    0.32,
    0.29,
    0.26,
    0.23,
)
_STD_REW: tuple[float, ...] = (
    0.04,
    0.045,
    0.055,
    0.06,
    0.065,
    0.065,
    0.065,
    0.065,
    0.065,
    0.075,
    0.085,
    0.095,
    0.095,
    0.095,
    0.095,
    0.085,
    0.075,
    0.065,
    0.055,
    0.05,
    0.045,
    0.04,
)

_MEAN_FLIP: tuple[float, ...] = (
    0.16,
    0.18,
    0.20,
    0.22,
    0.24,
    0.25,
    0.26,
    0.26,
    0.26,
    0.25,
    0.25,
    0.25,
    0.25,
    0.24,
    0.24,
    0.23,
    0.22,
    0.21,
    0.20,
    0.19,
    0.17,
    0.16,
)
_STD_FLIP: tuple[float, ...] = (
    0.03,
    0.035,
    0.04,
    0.045,
    0.05,
    0.05,
    0.055,
    0.055,
    0.055,
    0.05,
    0.05,
    0.05,
    0.05,
    0.05,
    0.045,
    0.045,
    0.04,
    0.04,
    0.035,
    0.035,
    0.03,
    0.03,
)

_MEAN_DONE: tuple[float, ...] = (
    0.155,
    0.165,
    0.178,
    0.195,
    0.215,
    0.236,
    0.258,
    0.278,
    0.296,
    0.309,
    0.316,
    0.316,
    0.309,
    0.296,
    0.278,
    0.258,
    0.236,
    0.215,
    0.195,
    0.178,
    0.165,
    0.155,
)
_STD_DONE: tuple[float, ...] = (0.016,) * FFT_BANDS

_MEAN_STANDBY: tuple[float, ...] = (
    0.090,
    0.094,
    0.099,
    0.104,
    0.109,
    0.114,
    0.118,
    0.121,
    0.124,
    0.126,
    0.127,
    0.127,
    0.126,
    0.124,
    0.121,
    0.118,
    0.114,
    0.109,
    0.104,
    0.099,
    0.094,
    0.090,
)
_STD_STANDBY: tuple[float, ...] = (0.011,) * FFT_BANDS

_MEAN_STOPPING: tuple[float, ...] = (
    0.16,
    0.18,
    0.21,
    0.23,
    0.25,
    0.26,
    0.26,
    0.25,
    0.24,
    0.23,
    0.22,
    0.21,
    0.20,
    0.19,
    0.18,
    0.17,
    0.16,
    0.15,
    0.14,
    0.13,
    0.12,
    0.11,
)
_STD_STOPPING: tuple[float, ...] = (0.032,) * FFT_BANDS

_MEAN_ERROR: tuple[float, ...] = (
    0.26,
    0.29,
    0.31,
    0.30,
    0.28,
    0.26,
    0.25,
    0.24,
    0.24,
    0.25,
    0.26,
    0.25,
    0.23,
    0.21,
    0.19,
    0.18,
    0.17,
    0.16,
    0.15,
    0.14,
    0.13,
    0.12,
)
_STD_ERROR: tuple[float, ...] = (0.055,) * FFT_BANDS

_PALETTES: dict[FftMode, _PaletteSpec] = {
    "play": _PaletteSpec(
        stops=(0x48D0C4, 0x6EDC98, 0xB6DE6E, 0xF2BE64, 0xF78D76, 0xF270A6),
        horiz_a=pal.CYAN,
        horiz_b=pal.LILAC,
        horiz_weight=0.11,
    ),
    "rec": _PaletteSpec(
        stops=(0x7678DE, 0xD68E66, 0xF2AC60, 0xF97C68, 0xFC5C98, 0xF27EFF),
        horiz_a=pal.ORANGE,
        horiz_b=pal.NEON,
        horiz_weight=0.15,
    ),
    "rew": _PaletteSpec(
        stops=(0x5CC6DC, 0x7AA2F7, 0x9B8EF6, 0xBB9AF7, 0xDF8CE8, 0xF484B4),
        horiz_a=pal.CYAN,
        horiz_b=pal.LILAC,
        horiz_weight=0.18,
    ),
    "done": _PaletteSpec(
        stops=(0x54B8A6, 0x73DACA, 0x8BE2B4, 0x9ECE6A, 0x7DCFFF),
        horiz_a=pal.TEAL,
        horiz_b=pal.CYAN,
        horiz_weight=0.12,
    ),
    "flip": _PaletteSpec(
        stops=(0x48D0C4, 0x6EDC98, 0xB6DE6E, 0xF2BE64, 0xF78D76, 0xF270A6),
        horiz_a=pal.CYAN,
        horiz_b=pal.LILAC,
        horiz_weight=0.11,
    ),
    "standby": _PaletteSpec(
        stops=(0x3D4C7A, 0x4E7E8F, 0x5FA8A8, 0x73C2D6),
        horiz_a=pal.BLUE0,
        horiz_b=pal.CYAN,
        horiz_weight=0.10,
    ),
    "stopping": _PaletteSpec(
        stops=(0x565F89, 0x8F7E7A, 0xD2A06E, 0xE28492),
        horiz_a=pal.SLATE,
        horiz_b=pal.CORAL,
        horiz_weight=0.10,
    ),
    "error": _PaletteSpec(
        stops=(0x8C2344, 0xC83E5E, 0xF7768E, 0xFF9EB5),
        horiz_a=pal.CORAL,
        horiz_b=pal.NEON_HOT,
        horiz_weight=0.12,
    ),
}

_STEREO_W_L: tuple[float, ...] = tuple(
    0.85 * math.exp(-((((b / (FFT_BANDS - 1)) - 0.28) / 0.34) ** 2)) + 0.15 for b in range(FFT_BANDS)
)
_STEREO_W_R: tuple[float, ...] = tuple(
    0.85 * math.exp(-((((b / (FFT_BANDS - 1)) - 0.68) / 0.34) ** 2)) + 0.15 for b in range(FFT_BANDS)
)
_STEREO_SUM_L = sum(_STEREO_W_L)
_STEREO_SUM_R = sum(_STEREO_W_R)


def _activity_scale(activity: float, *, quiet: bool) -> float:
    a = _clamp(activity)
    if a <= _ACT_NOMINAL:
        raw = _ACT_LOW_FLOOR + _ACT_LOW_SPAN * (a / _ACT_NOMINAL)
    else:
        raw = 1.0 + _ACT_HIGH_SPAN * ((a - _ACT_NOMINAL) / (1.0 - _ACT_NOMINAL))
    return 1.0 + (raw - 1.0) * _QUIET_ACT_DEPTH if quiet else raw


def _crossfade_duration(prev_mode: FftMode, next_mode: FftMode) -> float:
    if next_mode == "done":
        return _FADE_TO_DONE_S
    if prev_mode == "rec" and next_mode == "rew":
        return _FADE_REC_TO_REW_S
    return _FADE_DEFAULT_S


def _couple_from_z(
    z_buf: Sequence[float],
    tilt_dot: float,
    cfg: _ModeProfile,
    gain: float,
) -> tuple[float, ...]:
    tilt_damp = tilt_dot * _INV_U0_NORM
    mean = cfg.mean
    std = cfg.std
    trim = cfg.trim
    c_pow = cfg.crest_pow
    k_floor = cfg.k_floor
    k_span = cfg.k_span
    min_v = cfg.min_v
    max_v = cfg.max_v
    tanh = math.tanh

    raw_buf = [0.0] * FFT_BANDS
    for b, bb in enumerate(_BAND_BASIS):
        u01 = 0.5 + 0.5 * tanh(z_buf[b] - tilt_damp * bb.u0)
        val = (mean[b] - k_floor * std[b] + k_span * std[b] * (u01**c_pow)) * trim[b] * gain
        raw_buf[b] = min_v if val < min_v else min(val, max_v)

    edge_w = cfg.cpl_w
    mid_w = 1.0 - 2.0 * edge_w
    last = FFT_BANDS - 1
    right_anchor = mean[last] * trim[last] * gain
    out = [0.0] * FFT_BANDS
    out[0] = edge_w * (mean[0] * trim[0] * gain) + mid_w * raw_buf[0] + edge_w * raw_buf[1]
    for b in range(1, last):
        out[b] = edge_w * raw_buf[b - 1] + mid_w * raw_buf[b] + edge_w * raw_buf[b + 1]
    out[last] = edge_w * raw_buf[last - 1] + mid_w * raw_buf[last] + edge_w * right_anchor
    return tuple(out)


def _sample_coupled_vector(tau: float, cfg: _ModeProfile, e_scale: float) -> tuple[float, ...]:
    tau_r = tau * cfg.rate
    vnoise = _vnoise

    reg_bus = 0.74 * vnoise(tau_r * 2.55 + 0.43, 691) + 0.26 * vnoise(tau_r * 4.45 + 2.17, 697)
    reg_l = (
        0.26 * (0.72 * vnoise(tau_r * 2.35 + 1.13, 701) + 0.28 * vnoise(tau_r * 4.11 + 4.27, 709))
        + 0.74 * reg_bus
    )
    reg_m = (
        0.76 * (0.72 * vnoise(tau_r * 2.85 + 2.71, 719) + 0.28 * vnoise(tau_r * 4.93 + 0.89, 727))
        + 0.24 * reg_bus
    )
    reg_h = (
        0.26 * (0.72 * vnoise(tau_r * 3.15 + 5.19, 733) + 0.28 * vnoise(tau_r * 5.47 + 3.41, 739))
        + 0.74 * reg_bus
    )

    m_scale = cfg.mode_amt * 2.2
    a1 = (vnoise(tau_r * 1.40 + 0.61, 809) - 0.5) * 2.0 * m_scale
    a2 = (vnoise(tau_r * 2.30 + 2.39, 811) - 0.5) * 2.0 * m_scale
    a3 = (vnoise(tau_r * 2.95 + 4.17, 821) - 0.5) * 2.0 * m_scale

    gain = e_scale * (0.98 + 0.04 * (vnoise(tau_r * 0.52 + 1.9, 907) - 0.5))
    band_w = cfg.band_w
    reg_w = cfg.reg_w
    slope = cfg.slope

    z_buf = [0.0] * FFT_BANDS
    tilt_dot = 0.0
    for b, bb in enumerate(_BAND_BASIS):
        nb = 0.78 * vnoise(tau_r * bb.f1 + bb.p1, bb.s1) + 0.22 * vnoise(tau_r * bb.f2 + bb.p2, bb.s2)
        rb = bb.r_low * reg_l + bb.r_mid * reg_m + bb.r_high * reg_h
        mb = 0.008 * a1 * bb.m1 + 0.105 * a2 * bb.m2 + 0.020 * a3 * bb.m3
        z = (band_w * nb + reg_w * rb - 0.5) * slope + mb
        z_buf[b] = z
        tilt_dot += z * bb.u0

    return _couple_from_z(z_buf, tilt_dot, cfg, gain)


def _sample_coupled_batch(
    k_start: int,
    n_ticks: int,
    cfg: _ModeProfile,
    e_scale: float,
) -> list[tuple[float, ...]]:
    dt_r = _DT * cfg.rate
    regs = [_noise_series(k_start, n_ticks, dt_r * f, p, sp2) for f, p, sp2 in _REG_CHANNELS]
    n1s = [_noise_series(k_start, n_ticks, dt_r * bb.f1, bb.p1, bb.sp1) for bb in _BAND_BASIS]
    n2s = [_noise_series(k_start, n_ticks, dt_r * bb.f2, bb.p2, bb.sp2) for bb in _BAND_BASIS]

    r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11 = regs
    band_w = cfg.band_w
    reg_w = cfg.reg_w
    slope = cfg.slope
    m_scale = cfg.mode_amt * 2.2
    z_buf = [0.0] * FFT_BANDS
    results: list[tuple[float, ...]] = []

    for idx in range(n_ticks):
        reg_bus = 0.74 * r0[idx] + 0.26 * r1[idx]
        reg_l = 0.26 * (0.72 * r2[idx] + 0.28 * r3[idx]) + 0.74 * reg_bus
        reg_m = 0.76 * (0.72 * r4[idx] + 0.28 * r5[idx]) + 0.24 * reg_bus
        reg_h = 0.26 * (0.72 * r6[idx] + 0.28 * r7[idx]) + 0.74 * reg_bus
        a1 = (r8[idx] - 0.5) * 2.0 * m_scale
        a2 = (r9[idx] - 0.5) * 2.0 * m_scale
        a3 = (r10[idx] - 0.5) * 2.0 * m_scale
        gain = e_scale * (0.98 + 0.04 * (r11[idx] - 0.5))

        tilt_dot = 0.0
        for b, bb in enumerate(_BAND_BASIS):
            nb = 0.78 * n1s[b][idx] + 0.22 * n2s[b][idx]
            rb = bb.r_low * reg_l + bb.r_mid * reg_m + bb.r_high * reg_h
            mb = 0.008 * a1 * bb.m1 + 0.105 * a2 * bb.m2 + 0.020 * a3 * bb.m3
            z = (band_w * nb + reg_w * rb - 0.5) * slope + mb
            z_buf[b] = z
            tilt_dot += z * bb.u0

        results.append(_couple_from_z(z_buf, tilt_dot, cfg, gain))

    return results


def _advance_step(
    dt: float,
    target: Sequence[float],
    ballistics: _Ballistics,
    bufs: _RtaBuffers,
    *,
    track_peaks: bool,
) -> None:
    a_atk = 1.0 - math.exp(-dt / ballistics.tau_atk)
    a_rel = 1.0 - math.exp(-dt / ballistics.tau_rel)
    max_step = ballistics.max_atk * dt
    hang = ballistics.hang
    half_g = 0.5 * ballistics.pk_g
    tanh = math.tanh
    use_slew = max_step > _SLEW_EPS
    env = bufs.env
    pk = bufs.pk
    hold = bufs.hold
    fall = bufs.fall

    for b in range(FFT_BANDS):
        cur = env[b]
        tgt = target[b]
        if tgt > cur:
            raw_step = a_atk * (tgt - cur)
            nxt = cur + (max_step * tanh(raw_step / max_step) if use_slew else raw_step)
        else:
            nxt = cur + a_rel * (tgt - cur)
        env[b] = nxt

        if not track_peaks:
            continue
        p = pk[b]
        if nxt >= p:
            pk[b] = nxt
            hold[b] = hang
            fall[b] = 0.0
            continue
        h = hold[b]
        if h > dt:
            hold[b] = h - dt
            continue
        dt_fall = dt - h
        hold[b] = 0.0
        a0 = fall[b]
        a1 = a0 + dt_fall
        fall[b] = a1
        p -= half_g * (a1 * a1 - a0 * a0)
        pk[b] = max(nxt, p)


def _calibrate_profile(base: _ModeProfile, t0: float) -> _ModeProfile:
    trim = list(base.trim)
    k0 = round(t0 * _HZ)
    ballistics = _Ballistics(base.tau_atk, base.tau_rel, base.max_atk, base.hang, base.pk_g)
    bufs = _RtaBuffers(
        env=[0.0] * FFT_BANDS,
        pk=[0.0] * FFT_BANDS,
        hold=[0.0] * FFT_BANDS,
        fall=[0.0] * FFT_BANDS,
    )

    for _ in range(_CALIB_ITERS):
        cfg = replace(base, trim=tuple(trim))
        bufs.env[:] = base.mean
        acc = [0.0] * FFT_BANDS
        batch = _sample_coupled_batch(k0, _CALIB_STEPS, cfg, 1.0)
        for s, target in enumerate(batch):
            _advance_step(_DT, target, ballistics, bufs, track_peaks=False)
            if s >= _CALIB_WARMUP:
                for b in range(FFT_BANDS):
                    acc[b] += bufs.env[b]
        for b in range(FFT_BANDS):
            avg = acc[b] / _CALIB_SAMPLES
            ratio = base.mean[b] / max(_CALIB_MIN_AVG, avg)
            trim[b] = _clamp(trim[b] * ratio, _CALIB_MIN_TRIM, _CALIB_MAX_TRIM)

    return replace(base, trim=tuple(trim))


def _build_mode_profiles() -> dict[FftMode, _ModeProfile]:
    raw_play = _ModeProfile(
        mean=_MEAN_A,
        std=_STD_A,
        trim=_UNIT_TRIM,
        tau_atk=0.034,
        tau_rel=0.195,
        max_atk=4.65,
        cpl_w=0.185,
        rate=1.48,
        crest_pow=1.45,
        hang=0.165,
        pk_g=2.8,
        band_w=0.80,
        reg_w=0.20,
        mode_amt=0.54,
        slope=4.25,
        k_floor=3.30,
        k_span=8.10,
        min_v=0.10,
        max_v=0.965,
    )
    raw_rec = _ModeProfile(
        mean=_MEAN_B,
        std=_STD_B,
        trim=_UNIT_TRIM,
        tau_atk=0.028,
        tau_rel=0.175,
        max_atk=4.85,
        cpl_w=0.175,
        rate=1.62,
        crest_pow=1.45,
        hang=0.160,
        pk_g=3.8,
        band_w=0.78,
        reg_w=0.22,
        mode_amt=0.58,
        slope=4.35,
        k_floor=3.40,
        k_span=8.35,
        min_v=0.12,
        max_v=0.975,
    )
    return {
        "standby": _ModeProfile(
            mean=_MEAN_STANDBY,
            std=_STD_STANDBY,
            trim=_UNIT_TRIM,
            tau_atk=0.140,
            tau_rel=0.320,
            max_atk=1.60,
            cpl_w=0.20,
            rate=0.18,
            crest_pow=1.20,
            hang=0.00,
            pk_g=6.0,
            band_w=0.72,
            reg_w=0.28,
            mode_amt=0.30,
            slope=3.1,
            k_floor=1.35,
            k_span=3.25,
            min_v=0.075,
            max_v=0.16,
            quiet=True,
        ),
        "play": _calibrate_profile(raw_play, 12.0),
        "flip": _ModeProfile(
            mean=_MEAN_FLIP,
            std=_STD_FLIP,
            trim=_UNIT_TRIM,
            tau_atk=0.088,
            tau_rel=0.220,
            max_atk=2.60,
            cpl_w=0.19,
            rate=0.36,
            crest_pow=1.25,
            hang=0.10,
            pk_g=3.4,
            band_w=0.76,
            reg_w=0.24,
            mode_amt=0.42,
            slope=3.2,
            k_floor=1.80,
            k_span=4.35,
            min_v=0.09,
            max_v=0.44,
            quiet=True,
        ),
        "rec": _calibrate_profile(raw_rec, 27.0),
        "rew": _ModeProfile(
            mean=_MEAN_REW,
            std=_STD_REW,
            trim=_UNIT_TRIM,
            tau_atk=0.062,
            tau_rel=0.165,
            max_atk=3.00,
            cpl_w=0.18,
            rate=0.62,
            crest_pow=1.35,
            hang=0.160,
            pk_g=2.2,
            band_w=0.74,
            reg_w=0.26,
            mode_amt=0.50,
            slope=3.35,
            k_floor=2.05,
            k_span=4.85,
            min_v=0.14,
            max_v=0.49,
        ),
        "stopping": _ModeProfile(
            mean=_MEAN_STOPPING,
            std=_STD_STOPPING,
            trim=_UNIT_TRIM,
            tau_atk=0.105,
            tau_rel=0.260,
            max_atk=2.10,
            cpl_w=0.195,
            rate=0.30,
            crest_pow=1.20,
            hang=0.06,
            pk_g=4.5,
            band_w=0.74,
            reg_w=0.26,
            mode_amt=0.34,
            slope=3.0,
            k_floor=1.55,
            k_span=3.60,
            min_v=0.08,
            max_v=0.42,
        ),
        "done": _ModeProfile(
            mean=_MEAN_DONE,
            std=_STD_DONE,
            trim=_UNIT_TRIM,
            tau_atk=0.145,
            tau_rel=0.290,
            max_atk=1.80,
            cpl_w=0.20,
            rate=0.20,
            crest_pow=1.15,
            hang=0.00,
            pk_g=6.0,
            band_w=0.72,
            reg_w=0.28,
            mode_amt=0.24,
            slope=2.8,
            k_floor=1.35,
            k_span=3.15,
            min_v=0.13,
            max_v=0.35,
            quiet=True,
        ),
        "error": _ModeProfile(
            mean=_MEAN_ERROR,
            std=_STD_ERROR,
            trim=_UNIT_TRIM,
            tau_atk=0.060,
            tau_rel=0.210,
            max_atk=2.80,
            cpl_w=0.185,
            rate=0.48,
            crest_pow=1.30,
            hang=0.10,
            pk_g=3.6,
            band_w=0.76,
            reg_w=0.24,
            mode_amt=0.44,
            slope=3.3,
            k_floor=1.75,
            k_span=4.15,
            min_v=0.08,
            max_v=0.48,
        ),
    }


_MODES: dict[FftMode, _ModeProfile] = _build_mode_profiles()


def _profile_ballistics(cfg: _ModeProfile) -> _Ballistics:
    return _Ballistics(cfg.tau_atk, cfg.tau_rel, cfg.max_atk, cfg.hang, cfg.pk_g)


@lru_cache(maxsize=1024)
def _coupled_tick(k: int, mode: FftMode, e_scale: float) -> tuple[float, ...]:
    return _sample_coupled_vector(k * _DT, _MODES[mode], e_scale)


@lru_cache(maxsize=256)
def _single_mode_pair(
    k_end: int,
    mode: FftMode,
    e_scale: float,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    cfg = _MODES[mode]
    ballistics = _profile_ballistics(cfg)
    k_start = k_end - _EVAL_PREROLL_TICKS
    c0 = _coupled_tick(k_start, mode, e_scale)
    bufs = _RtaBuffers(
        env=list(c0),
        pk=list(c0),
        hold=[0.0] * FFT_BANDS,
        fall=[0.0] * FFT_BANDS,
    )
    for k in range(k_start + 1, k_end + 1):
        _advance_step(_DT, _coupled_tick(k, mode, e_scale), ballistics, bufs, track_peaks=True)
    env_0 = tuple(bufs.env)
    pk_0 = tuple(bufs.pk)
    _advance_step(_DT, _coupled_tick(k_end + 1, mode, e_scale), ballistics, bufs, track_peaks=True)
    return env_0, pk_0, tuple(bufs.env), tuple(bufs.pk)


def _eval_blended_tick(
    k: int,
    trans: _TransitionSpec,
    activity: float,
) -> tuple[tuple[float, ...], _Ballistics]:
    cfg_to = _MODES[trans.mode_to]
    if trans.mode_from == trans.mode_to:
        scale_to = _activity_scale(activity, quiet=cfg_to.quiet)
        return _coupled_tick(k, trans.mode_to, scale_to), _profile_ballistics(cfg_to)

    tau = k * _DT
    mix_u = _smooth((tau - trans.t_change) / trans.fade_dur) if trans.fade_dur > 0.0 else 1.0
    cfg_from = _MODES[trans.mode_from]
    if mix_u <= _MIX_LO_EPS:
        scale_from = _activity_scale(activity, quiet=cfg_from.quiet)
        return _coupled_tick(k, trans.mode_from, scale_from), _profile_ballistics(cfg_from)
    if mix_u >= _MIX_HI_EPS:
        scale_to = _activity_scale(activity, quiet=cfg_to.quiet)
        return _coupled_tick(k, trans.mode_to, scale_to), _profile_ballistics(cfg_to)

    scale_from = _activity_scale(activity, quiet=cfg_from.quiet)
    scale_to = _activity_scale(activity, quiet=cfg_to.quiet)
    vec_a = _coupled_tick(k, trans.mode_from, scale_from)
    vec_b = _coupled_tick(k, trans.mode_to, scale_to)
    inv_u = 1.0 - mix_u
    blended = tuple(vec_a[b] * inv_u + vec_b[b] * mix_u for b in range(FFT_BANDS))
    ballistics = _Ballistics(
        tau_atk=cfg_from.tau_atk * inv_u + cfg_to.tau_atk * mix_u,
        tau_rel=cfg_from.tau_rel * inv_u + cfg_to.tau_rel * mix_u,
        max_atk=cfg_from.max_atk * inv_u + cfg_to.max_atk * mix_u,
        hang=cfg_from.hang * inv_u + cfg_to.hang * mix_u,
        pk_g=cfg_from.pk_g * inv_u + cfg_to.pk_g * mix_u,
    )
    return blended, ballistics


def _peak_alpha_for(
    mode: FftMode,
    palette_from: FftMode,
    palette_mix: float,
    mode_age: float,
) -> float:
    if mode == "done":
        if palette_from in ("done", "standby"):
            return 0.0
        return 1.0 - _smooth(mode_age / _FADE_TO_DONE_S)
    if mode == "standby":
        if palette_from in ("standby", "done"):
            return 0.0
        return 1.0 - palette_mix
    if palette_from in ("standby", "done"):
        return palette_mix
    return 1.0


def _build_snapshot(
    env: Sequence[float],
    pk: Sequence[float],
    meta: _SnapshotMeta,
) -> FftSnapshot:
    levels_list: list[float] = []
    peaks_list: list[float] = []
    total = 0.0
    for b in range(FFT_BANDS):
        lvl = _clamp(env[b], _MIN_BAR_LEVEL, _MAX_BAR_LEVEL)
        p = _clamp(pk[b], lvl, _MAX_PEAK_LEVEL)
        levels_list.append(lvl)
        peaks_list.append(p)
        total += lvl
    return FftSnapshot(
        levels=tuple(levels_list),
        peaks=tuple(peaks_list),
        energy=_clamp(total / FFT_BANDS),
        mode=meta.mode,
        palette_from=meta.palette_from,
        palette_to=meta.mode,
        palette_mix=_clamp(meta.palette_mix),
        peak_alpha=_clamp(meta.peak_alpha),
    )


class RtaFftState:
    """Stateful causal real-time 22-band RTA FFT engine for live deck sessions."""

    def __init__(self, *, initial_mode: FftMode = "standby") -> None:
        self._mode: FftMode = initial_mode
        self._palette_from: FftMode = initial_mode
        self._mode_changed_at: float = -10.0
        self._fade_dur: float = _FADE_DEFAULT_S
        self._initialized: bool = False
        self._last_t: float = 0.0
        self._lattice_k: int = 0
        self._bufs: _RtaBuffers = _RtaBuffers(
            env=[0.0] * FFT_BANDS,
            pk=[0.0] * FFT_BANDS,
            hold=[0.0] * FFT_BANDS,
            fall=[0.0] * FFT_BANDS,
        )
        self._cache_key: tuple[int, FftMode, FftMode, float, float] | None = None
        self._cache_env: list[float] = [0.0] * FFT_BANDS
        self._cache_pk: list[float] = [0.0] * FFT_BANDS

    def reset(self, *, initial_mode: FftMode = "standby") -> None:
        """Reset all RTA IIR envelopes, peaks, and crossfade state."""
        self._mode = initial_mode
        self._palette_from = initial_mode
        self._mode_changed_at = -10.0
        self._fade_dur = _FADE_DEFAULT_S
        self._initialized = False
        self._last_t = 0.0
        self._lattice_k = 0
        self._bufs.env[:] = [0.0] * FFT_BANDS
        self._bufs.pk[:] = [0.0] * FFT_BANDS
        self._bufs.hold[:] = [0.0] * FFT_BANDS
        self._bufs.fall[:] = [0.0] * FFT_BANDS
        self._cache_key = None

    def _trans(self) -> _TransitionSpec:
        return _TransitionSpec(self._palette_from, self._mode, self._mode_changed_at, self._fade_dur)

    def _reseed(self, k_end: int, activity: float) -> None:
        trans = self._trans()
        k_start = k_end - _RESEED_PREROLL_TICKS
        first_vec, _ = _eval_blended_tick(k_start, trans, activity)
        self._bufs.env[:] = first_vec
        self._bufs.pk[:] = first_vec
        self._bufs.hold[:] = [0.0] * FFT_BANDS
        self._bufs.fall[:] = [0.0] * FFT_BANDS

        for k in range(k_start + 1, k_end + 1):
            target, ballistics = _eval_blended_tick(k, trans, activity)
            _advance_step(_DT, target, ballistics, self._bufs, track_peaks=True)
        self._lattice_k = k_end
        self._cache_key = None

    def _advance_to(self, k_target: int, activity: float) -> None:
        if k_target <= self._lattice_k:
            return
        trans = self._trans()
        for k in range(self._lattice_k + 1, k_target + 1):
            target, ballistics = _eval_blended_tick(k, trans, activity)
            _advance_step(_DT, target, ballistics, self._bufs, track_peaks=True)
        self._lattice_k = k_target
        self._cache_key = None

    def _next_tick_preview(self, k_next: int, activity: float) -> tuple[list[float], list[float]]:
        key = (k_next, self._palette_from, self._mode, self._mode_changed_at, activity)
        if self._cache_key == key:
            return self._cache_env, self._cache_pk

        tmp = _RtaBuffers(
            env=self._bufs.env.copy(),
            pk=self._bufs.pk.copy(),
            hold=self._bufs.hold.copy(),
            fall=self._bufs.fall.copy(),
        )
        target, ballistics = _eval_blended_tick(k_next, self._trans(), activity)
        _advance_step(_DT, target, ballistics, tmp, track_peaks=True)
        self._cache_env[:] = tmp.env
        self._cache_pk[:] = tmp.pk
        self._cache_key = key
        return self._cache_env, self._cache_pk

    def step(self, t: float, *, mode: FftMode, activity: float = _ACT_NOMINAL) -> FftSnapshot:
        """Advance causal RTA state to timestamp `t` and return an interpolated `FftSnapshot`."""
        t_safe = max(0.0, t) if math.isfinite(t) else (self._last_t if self._initialized else 0.0)
        act = _clamp(activity)

        mode_changed = mode != self._mode
        if mode_changed:
            self._palette_from = self._mode
            self._mode = mode
            self._mode_changed_at = t_safe
            self._fade_dur = _crossfade_duration(self._palette_from, self._mode)
            self._cache_key = None

        k_target = math.floor(t_safe * _HZ + _LATTICE_EPS)
        frac = _clamp(t_safe * _HZ - k_target)

        if not self._initialized:
            if not mode_changed:
                self._mode_changed_at = t_safe - self._fade_dur - 1.0
            self._reseed(k_target, act)
            self._initialized = True
        else:
            dt = t_safe - self._last_t
            if dt < -_LATTICE_EPS or dt > _MAX_LIVE_JUMP_S:
                if not mode_changed and t_safe < self._mode_changed_at:
                    self._mode_changed_at = t_safe - self._fade_dur - 1.0
                self._reseed(k_target, act)
            else:
                self._advance_to(k_target, act)

        self._last_t = t_safe

        if frac > _FRAC_EPS:
            env_next, pk_next = self._next_tick_preview(k_target + 1, act)
            inv_f = 1.0 - frac
            env_out = [self._bufs.env[b] * inv_f + env_next[b] * frac for b in range(FFT_BANDS)]
            pk_out = [max(env_out[b], self._bufs.pk[b] * inv_f + pk_next[b] * frac) for b in range(FFT_BANDS)]
        else:
            env_out = self._bufs.env
            pk_out = self._bufs.pk

        mode_age = max(0.0, t_safe - self._mode_changed_at)
        palette_mix = 1.0 if self._palette_from == self._mode else _smooth(mode_age / self._fade_dur)
        peak_alpha = _peak_alpha_for(self._mode, self._palette_from, palette_mix, mode_age)
        return _build_snapshot(
            env_out,
            pk_out,
            _SnapshotMeta(self._mode, self._palette_from, palette_mix, peak_alpha),
        )


def eval_fft_at(
    t: float,
    *,
    mode: FftMode = "play",
    activity: float = _ACT_NOMINAL,
    mode_age: float = 1.0,
    prev_mode: FftMode | None = None,
) -> FftSnapshot:
    """Pure deterministic stateless evaluator of the 22-band RTA FFT at timestamp `t`."""
    t_safe = max(0.0, t) if math.isfinite(t) else 0.0
    act = _clamp(activity)
    age = 1.0 if not math.isfinite(mode_age) else max(0.0, mode_age)

    palette_from: FftMode = mode if prev_mode is None else prev_mode
    fade_dur = _crossfade_duration(palette_from, mode)
    k_end = math.floor(t_safe * _HZ + _LATTICE_EPS)
    frac = _clamp(t_safe * _HZ - k_end)

    if palette_from == mode:
        scale = _activity_scale(act, quiet=_MODES[mode].quiet)
        env_0, pk_0, env_1, pk_1 = _single_mode_pair(k_end, mode, scale)
        if frac > _FRAC_EPS:
            inv_f = 1.0 - frac
            env_out: Sequence[float] = [env_0[b] * inv_f + env_1[b] * frac for b in range(FFT_BANDS)]
            pk_out: Sequence[float] = [
                max(env_out[b], pk_0[b] * inv_f + pk_1[b] * frac) for b in range(FFT_BANDS)
            ]
        else:
            env_out = env_0
            pk_out = pk_0
        effective_peak_from: FftMode = "rew" if (mode == "done" and prev_mode is None) else palette_from
        peak_alpha = _peak_alpha_for(mode, effective_peak_from, 1.0, age)
        return _build_snapshot(env_out, pk_out, _SnapshotMeta(mode, palette_from, 1.0, peak_alpha))

    trans = _TransitionSpec(palette_from, mode, t_safe - age, fade_dur)
    k_start = k_end - _EVAL_PREROLL_TICKS
    first_vec, _ = _eval_blended_tick(k_start, trans, act)
    bufs = _RtaBuffers(
        env=list(first_vec),
        pk=list(first_vec),
        hold=[0.0] * FFT_BANDS,
        fall=[0.0] * FFT_BANDS,
    )
    for k in range(k_start + 1, k_end + 1):
        target, ballistics = _eval_blended_tick(k, trans, act)
        _advance_step(_DT, target, ballistics, bufs, track_peaks=True)

    if frac > _FRAC_EPS:
        env_prev = bufs.env.copy()
        pk_prev = bufs.pk.copy()
        target, ballistics = _eval_blended_tick(k_end + 1, trans, act)
        _advance_step(_DT, target, ballistics, bufs, track_peaks=True)
        inv_f = 1.0 - frac
        for b in range(FFT_BANDS):
            bufs.env[b] = env_prev[b] * inv_f + bufs.env[b] * frac
            bufs.pk[b] = max(bufs.env[b], pk_prev[b] * inv_f + bufs.pk[b] * frac)

    palette_mix = _smooth(age / fade_dur)
    peak_alpha = _peak_alpha_for(mode, palette_from, palette_mix, age)
    return _build_snapshot(bufs.env, bufs.pk, _SnapshotMeta(mode, palette_from, palette_mix, peak_alpha))


def resample_fft_area(levels: Sequence[float], target_n: int) -> tuple[float, ...]:
    """Area-average resample `levels` to `target_n` bands."""
    n = len(levels)
    if target_n <= 0 or n == 0:
        return ()
    if target_n == n:
        return tuple(float(v) for v in levels)
    out: list[float] = []
    for i in range(target_n):
        a = (i * n) / target_n
        b = ((i + 1) * n) / target_n
        k0 = max(0, math.floor(a))
        k1 = min(n - 1, math.ceil(b) - 1)
        total = 0.0
        w_sum = 0.0
        for k in range(k0, k1 + 1):
            w = min(k + 1.0, b) - max(float(k), a)
            if w > 0.0:
                total += float(levels[k]) * w
                w_sum += w
        out.append(total / w_sum if w_sum > 0.0 else float(levels[min(n - 1, k0)]))
    return tuple(out)


def resample_fft_max(peaks: Sequence[float], target_n: int) -> tuple[float, ...]:
    """Max-preserving resample `peaks` to `target_n` bands for oblique foreshortening."""
    n = len(peaks)
    if target_n <= 0 or n == 0:
        return ()
    if target_n == n:
        return tuple(float(v) for v in peaks)
    out: list[float] = []
    for i in range(target_n):
        a = (i * n) / target_n
        b = ((i + 1) * n) / target_n
        k0 = max(0, math.floor(a))
        k1 = min(n - 1, math.ceil(b) - 1)
        best = float(peaks[k0])
        for k in range(k0 + 1, k1 + 1):
            best = max(best, float(peaks[k]))
        out.append(best)
    return tuple(out)


def _eval_single_palette(spec: _PaletteSpec, u_h: float, u_v: float) -> int:
    base = pal.ramp(spec.stops, u_v)
    h_target = pal.mix(spec.horiz_a, spec.horiz_b, u_h)
    return pal.mix(base, h_target, spec.horiz_weight * (0.40 + 0.60 * u_v))


def _eval_mode_color(mode: FftMode, col_u: float, y_u: float, flip_u: float) -> int:
    u_h = _clamp(col_u)
    u_v = _clamp(y_u)
    if mode == "flip":
        c_play = _eval_single_palette(_PALETTES["play"], u_h, u_v)
        c_rec = _eval_single_palette(_PALETTES["rec"], u_h, u_v)
        return pal.mix(c_play, c_rec, _clamp(flip_u))
    return _eval_single_palette(_PALETTES[mode], u_h, u_v)


def fft_bar_color(  # noqa: PLR0913
    col_u: float,
    y_u: float,
    *,
    mode: FftMode = "play",
    palette_from: FftMode | None = None,
    palette_mix: float = 1.0,
    flip_u: float = 0.0,
) -> int:
    """Return the 24-bit OLED vertical + horizontal gradient color for one FFT bar cell."""
    col_to = _eval_mode_color(mode, col_u, y_u, flip_u)
    if palette_from is None or palette_from == mode:
        return col_to
    mix_u = _clamp(palette_mix)
    if mix_u >= 1.0:
        return col_to
    col_from = _eval_mode_color(palette_from, col_u, y_u, flip_u)
    if mix_u <= 0.0:
        return col_from
    return pal.mix(col_from, col_to, mix_u)


def fft_cavity_bg(row_idx: int, total_rows: int) -> int:
    """Return the recessed OLED vertical cavity background color from `0x131622` to `pal.CAS_VOID`."""
    if total_rows <= 1:
        return _CAVITY_TOP
    t = _clamp(row_idx / (total_rows - 1))
    return pal.mix(_CAVITY_TOP, pal.CAS_VOID, t)


def fft_bezel_led(
    level: float,
    col_u: float,
    *,
    mode: FftMode = "play",
    palette_from: FftMode | None = None,
    palette_mix: float = 1.0,
) -> int:
    """Return the reactive bottom bezel LED color blending `pal.RIM` toward the column bar glow."""
    lvl = _clamp(level)
    glow = fft_bar_color(
        col_u,
        lvl,
        mode=mode,
        palette_from=palette_from,
        palette_mix=palette_mix,
    )
    if lvl > _HOT_LED_THRESHOLD:
        lift = _HOT_LED_LIFT * _clamp((lvl - _HOT_LED_THRESHOLD) / _HOT_LED_SPAN)
        glow = pal.mix(glow, _WARM_IVORY, lift)
    return pal.mix(pal.RIM, glow, lvl)


def vu_raw(t: float, *, mode: FftMode, activity: float = _ACT_NOMINAL, channel: int = 0) -> float:
    """Smooth 2-octave quintic analog VU reading in `[0.0, 1.0]` with zero phase jumps."""
    ts = (t if math.isfinite(t) else 0.0) - 0.10
    side = 0 if channel == 0 else 1
    osc = 0.5 + 0.5 * math.sin(ts * 2.9 + side * 1.1) * math.sin(ts * 1.37 + side * 2.3)
    micro = (
        0.72 * _vnoise(ts * 4.4 + side * 3.7, 977 + side * 53)
        + 0.28 * _vnoise(ts * 7.8 + side * 2.1, 1013 + side * 67)
        - 0.5
    )
    scale = _activity_scale(activity, quiet=mode in ("standby", "flip", "done"))
    if mode == "play":
        if side == 0:
            swell = 0.70 + 0.06 * math.sin(ts * 0.55 + 0.4)
            level = _clamp((swell + 0.15 * (osc - 0.5) + 0.08 * micro) * scale, 0.10, 0.95)
        else:
            level = _clamp((0.14 + 0.07 * osc + 0.03 * micro) * scale, 0.06, 0.28)
    elif mode == "flip":
        level = _clamp((0.11 + 0.04 * osc) * scale, 0.06, 0.20)
    elif mode == "rec":
        if side == 1:
            swell = 0.78 + 0.06 * math.sin(ts * 0.62 - 0.3)
            level = _clamp((swell + 0.14 * (osc - 0.5) + 0.08 * micro) * scale, 0.14, 0.97)
        else:
            level = _clamp((0.24 + 0.08 * osc + 0.03 * micro) * scale, 0.10, 0.38)
    elif mode == "rew":
        scrub = 0.5 + 0.5 * math.sin(ts * 6.4 + side) * math.sin(ts * 2.9 + side * 1.9)
        level = _clamp((0.24 + 0.18 * scrub + 0.04 * micro) * scale, 0.14, 0.48)
    elif mode == "stopping":
        level = _clamp((0.14 + 0.06 * osc + 0.03 * micro) * scale, 0.05, 0.28)
    elif mode == "error":
        level = _clamp((0.20 + 0.10 * osc + 0.05 * micro) * scale, 0.08, 0.40)
    elif mode == "done":
        level = _clamp((0.08 + 0.025 * osc) * scale, 0.05, 0.13)
    else:
        level = 0.03
    return level


def vu_peak(t: float, *, mode: FftMode, activity: float = _ACT_NOMINAL, channel: int = 0) -> float:
    """Continuous 6-tap decayed VU peak hold (`>= vu_raw`) with zero sawtooth teleports."""
    t_safe = t if math.isfinite(t) else 0.0
    cur = vu_raw(t_safe, mode=mode, activity=activity, channel=channel)
    if mode in ("standby", "done"):
        return cur
    best = cur
    for k in range(1, _VU_PEAK_TAPS + 1):
        prior = vu_raw(t_safe - k * _VU_PEAK_STEP_S, mode=mode, activity=activity, channel=channel)
        best = max(best, prior - k * _VU_PEAK_DECAY)
    return _clamp(best, cur, 1.0)


def fft_stereo_vu(snapshot: FftSnapshot) -> tuple[float, float, float]:
    """Derive `(left_vu, right_vu, peak_db)` live from an `FftSnapshot`."""
    levels = snapshot.levels
    peaks = snapshot.peaks
    n = len(levels)
    if n == 0:
        return (0.0, 0.0, _PEAK_DB_FLOOR)
    if n == FFT_BANDS:
        lo = sum(levels[b] * _STEREO_W_L[b] for b in range(FFT_BANDS)) / _STEREO_SUM_L
        hi = sum(levels[b] * _STEREO_W_R[b] for b in range(FFT_BANDS)) / _STEREO_SUM_R
    else:
        lo_sum = 0.0
        hi_sum = 0.0
        w_l_sum = 0.0
        w_r_sum = 0.0
        denom = max(1, n - 1)
        for b, lvl in enumerate(levels):
            u = b / denom
            wl = 0.85 * math.exp(-(((u - 0.28) / 0.34) ** 2)) + 0.15
            wr = 0.85 * math.exp(-(((u - 0.68) / 0.34) ** 2)) + 0.15
            lo_sum += lvl * wl
            hi_sum += lvl * wr
            w_l_sum += wl
            w_r_sum += wr
        lo = lo_sum / w_l_sum
        hi = hi_sum / w_r_sum

    left_vu = _clamp(lo * _STEREO_GAIN)
    right_vu = _clamp(hi * _STEREO_GAIN)
    max_pk = _clamp(max(peaks)) if peaks else 0.0
    peak_db = _clamp(_PEAK_DB_FLOOR + _PEAK_DB_SPAN * max_pk, _PEAK_DB_FLOOR, 0.0)
    return (left_vu, right_vu, peak_db)


__all__ = [
    "FFT_BANDS",
    "FftMode",
    "FftSnapshot",
    "RtaFftState",
    "eval_fft_at",
    "fft_bar_color",
    "fft_bezel_led",
    "fft_cavity_bg",
    "fft_stereo_vu",
    "resample_fft_area",
    "resample_fft_max",
    "vu_peak",
    "vu_raw",
]
