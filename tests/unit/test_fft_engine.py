"""Behavioral tests for the 22-band harmonic-field RTA FFT engine, palettes, and VU physics."""

from __future__ import annotations

import math

import pytest

from chaos_to_model.cli.deck import palette as pal
from chaos_to_model.cli.deck.fft_engine import (
    FFT_BANDS,
    FftMode,
    FftSnapshot,
    RtaFftState,
    eval_fft_at,
    fft_bar_color,
    fft_bezel_led,
    fft_cavity_bg,
    fft_stereo_vu,
    resample_fft_area,
    resample_fft_max,
    vu_peak,
    vu_raw,
)

ALL_MODES: tuple[FftMode, ...] = (
    "standby",
    "play",
    "flip",
    "rec",
    "rew",
    "stopping",
    "done",
    "error",
)


def _assert_valid_snapshot(snap: FftSnapshot, expected_mode: FftMode) -> None:
    assert len(snap.levels) == FFT_BANDS == 22
    assert len(snap.peaks) == FFT_BANDS == 22
    assert snap.mode == expected_mode
    assert snap.palette_to == expected_mode
    assert math.isfinite(snap.energy)
    assert math.isfinite(snap.palette_mix)
    assert math.isfinite(snap.peak_alpha)
    assert 0.0 <= snap.palette_mix <= 1.0
    assert 0.0 <= snap.peak_alpha <= 1.0
    for lv, pk in zip(snap.levels, snap.peaks, strict=True):
        assert math.isfinite(lv)
        assert math.isfinite(pk)
        assert 0.0 <= lv <= pk <= 1.0
    assert snap.energy == pytest.approx(sum(snap.levels) / FFT_BANDS, abs=1e-9)


@pytest.mark.parametrize("mode", ALL_MODES)
def test_all_modes_satisfy_snapshot_invariants_and_determinism(mode: FftMode) -> None:
    state = RtaFftState(initial_mode=mode)
    for t in (0.0, 0.017, 0.43, 1.5, 5.17, 12.8):
        stateless = eval_fft_at(t, mode=mode)
        _assert_valid_snapshot(stateless, mode)
        assert eval_fft_at(t, mode=mode) == stateless

        stateful = state.step(t, mode=mode)
        _assert_valid_snapshot(stateful, mode)


def test_calibrated_musical_range_and_mode_calmness() -> None:
    timestamps = [4.0 + idx * 0.05 for idx in range(60)]

    def _mean_energy(mode: FftMode, *, activity: float = 0.72) -> float:
        energies = [eval_fft_at(t, mode=mode, activity=activity).energy for t in timestamps]
        return sum(energies) / len(energies)

    play_mean = _mean_energy("play")
    rec_mean = _mean_energy("rec")
    standby_mean = _mean_energy("standby")
    done_mean = _mean_energy("done")

    assert 0.35 <= play_mean <= 0.80
    assert 0.35 <= rec_mean <= 0.80
    assert standby_mean < play_mean
    assert standby_mean < rec_mean
    assert done_mean < play_mean
    assert done_mean < rec_mean
    assert standby_mean < done_mean

    # Higher activity lifts sustained active spectrum energy cleanly
    assert _mean_energy("play", activity=1.0) > _mean_energy("play", activity=0.0)
    assert _mean_energy("rec", activity=1.0) > _mean_energy("rec", activity=0.0)

    # Active play/rec spectra evolve over time rather than freezing on a constant frame
    assert eval_fft_at(1.0, mode="play").levels != eval_fft_at(2.5, mode="play").levels
    assert eval_fft_at(1.0, mode="rec").levels != eval_fft_at(2.5, mode="rec").levels


def test_smooth_mode_crossfades_and_done_peak_landing() -> None:
    state = RtaFftState(initial_mode="play")
    dt = 1.0 / 30.0
    schedule: tuple[tuple[FftMode, int], ...] = (
        ("play", 18),
        ("rec", 18),
        ("rew", 18),
        ("done", 24),
    )

    t = 2.0
    prev_snap: FftSnapshot | None = None
    max_step_delta = 0.0
    segments: dict[FftMode, list[tuple[float, FftSnapshot]]] = {m: [] for m, _ in schedule}

    for mode, steps in schedule:
        t_start = t
        for _ in range(steps):
            snap = state.step(t, mode=mode, activity=0.72)
            _assert_valid_snapshot(snap, mode)
            if prev_snap is not None:
                step_delta = max(abs(a - b) for a, b in zip(snap.levels, prev_snap.levels, strict=True))
                max_step_delta = max(max_step_delta, step_delta)
            segments[mode].append((t - t_start, snap))
            prev_snap = snap
            t += dt

    # Step-to-step changes across all live ticks and mode switches remain smooth (no teleport spikes)
    assert max_step_delta < 0.25

    # Every mode transition ramps palette_mix monotonically from 0.0 to 1.0 with matching palette_from
    expected_from: tuple[tuple[FftMode, FftMode], ...] = (
        ("rec", "play"),
        ("rew", "rec"),
        ("done", "rew"),
    )
    for dst_mode, src_mode in expected_from:
        snaps = [snap for _, snap in segments[dst_mode]]
        assert all(snap.palette_from == src_mode for snap in snaps)
        mixes = [snap.palette_mix for snap in snaps]
        assert mixes[0] == pytest.approx(0.0, abs=1e-6)
        assert mixes[-1] == pytest.approx(1.0, abs=1e-6)
        assert any(0.05 < m < 0.95 for m in mixes)
        assert all(mixes[i] <= mixes[i + 1] + 1e-9 for i in range(len(mixes) - 1))

    # Entering `done` keeps peak_alpha > 0 during early landing (< 0.34s) before settling cleanly to 0.0
    early_done = [snap.peak_alpha for age, snap in segments["done"] if 0.02 <= age < 0.32]
    settled_done = [snap.peak_alpha for age, snap in segments["done"] if age >= 0.36]
    assert early_done
    assert all(alpha > 0.0 for alpha in early_done)
    assert settled_done
    assert all(alpha == 0.0 for alpha in settled_done)

    # Stateless evaluator reproduces crossfade ramp and reset clears stateful history cleanly
    mid_stateless = eval_fft_at(5.0, mode="done", prev_mode="rew", mode_age=0.15)
    _assert_valid_snapshot(mid_stateless, "done")
    assert 0.0 < mid_stateless.palette_mix < 1.0
    assert 0.0 < mid_stateless.peak_alpha < 1.0

    state.reset(initial_mode="standby")
    after_reset = state.step(0.5, mode="standby")
    _assert_valid_snapshot(after_reset, "standby")
    assert after_reset.palette_from == "standby"
    assert after_reset.palette_mix == 1.0
    assert after_reset.peak_alpha == 0.0


def test_boundary_resilience_handles_non_finite_negative_and_jumped_timestamps() -> None:
    bad_floats = (-10.0, -0.001, float("nan"), float("inf"), float("-inf"))
    for bad_t in bad_floats:
        for bad_act in (-2.0, 2.5, float("nan"), float("inf"), float("-inf")):
            snap = eval_fft_at(bad_t, mode="play", activity=bad_act, mode_age=bad_t)
            _assert_valid_snapshot(snap, "play")

    # Uninitialized RtaFftState with non-finite / negative inputs
    for bad_t in bad_floats:
        fresh = RtaFftState(initial_mode="play")
        _assert_valid_snapshot(fresh.step(bad_t, mode="play", activity=float("nan")), "play")

    # Initialized RtaFftState with non-finite inputs, backward time jump, and dt > 2.0s jump
    state = RtaFftState(initial_mode="play")
    _assert_valid_snapshot(state.step(3.0, mode="play", activity=0.7), "play")
    _assert_valid_snapshot(state.step(float("nan"), mode="play", activity=float("inf")), "play")
    _assert_valid_snapshot(state.step(float("inf"), mode="rec", activity=float("-inf")), "rec")
    _assert_valid_snapshot(state.step(-4.0, mode="rec", activity=-1.0), "rec")
    _assert_valid_snapshot(state.step(5.0, mode="rec", activity=0.8), "rec")
    _assert_valid_snapshot(state.step(1.2, mode="rec", activity=0.8), "rec")  # backward jump
    _assert_valid_snapshot(state.step(8.75, mode="rew", activity=0.6), "rew")  # large forward jump dt > 2.0s


def test_resamplers_preserve_area_mean_and_global_peak_max() -> None:
    snap = eval_fft_at(3.7, mode="rec", activity=0.85)
    mean_orig = sum(snap.levels) / len(snap.levels)

    # Insert a sharp narrow peak at edge and middle indices to prove max preservation
    for peak_idx in (0, 7, 11, 21):
        spiked = [0.2 + 0.01 * i for i in range(FFT_BANDS)]
        spiked[peak_idx] = 0.985
        for target_n in (22, 12, 6, 3, 1, 30):
            area = resample_fft_area(snap.levels, target_n)
            assert len(area) == target_n
            assert sum(area) / len(area) == pytest.approx(mean_orig, abs=1e-9)

            maxed = resample_fft_max(spiked, target_n)
            assert len(maxed) == target_n
            assert max(maxed) == pytest.approx(0.985, abs=1e-12)

    # Resampled peaks stay >= resampled area levels when peaks >= levels
    for target_n in (12, 6):
        area_lv = resample_fft_area(snap.levels, target_n)
        max_pk = resample_fft_max(snap.peaks, target_n)
        assert all(pk >= lv - 1e-12 for lv, pk in zip(area_lv, max_pk, strict=True))

    # Degenerate zero/negative widths and empty sequences return empty tuples
    assert resample_fft_area(snap.levels, 0) == ()
    assert resample_fft_area(snap.levels, -4) == ()
    assert resample_fft_area((), 12) == ()
    assert resample_fft_max(snap.peaks, 0) == ()
    assert resample_fft_max(snap.peaks, -4) == ()
    assert resample_fft_max((), 12) == ()


def test_color_helpers_return_valid_distinct_24bit_palettes() -> None:
    for mode in ALL_MODES:
        for col_u in (-0.2, 0.0, 0.5, 1.0, 1.3):
            for y_u in (-0.1, 0.0, 0.5, 0.9, 1.2):
                rgb = fft_bar_color(col_u, y_u, mode=mode, flip_u=0.4)
                assert isinstance(rgb, int)
                assert 0 <= rgb <= 0xFFFFFF
                led = fft_bezel_led(y_u, col_u, mode=mode)
                assert isinstance(led, int)
                assert 0 <= led <= 0xFFFFFF

    # Core modes have distinct palettes
    core_colors = {mode: fft_bar_color(0.5, 0.55, mode=mode) for mode in ("play", "rec", "rew", "done")}
    assert len(set(core_colors.values())) == 4

    # Crossfade palette endpoints match exact source and target colors
    assert fft_bar_color(0.5, 0.55, mode="rec", palette_from="play", palette_mix=0.0) == core_colors["play"]
    assert fft_bar_color(0.5, 0.55, mode="rec", palette_from="play", palette_mix=1.0) == core_colors["rec"]
    mid_rgb = fft_bar_color(0.5, 0.55, mode="rec", palette_from="play", palette_mix=0.5)
    assert mid_rgb not in (core_colors["play"], core_colors["rec"])
    assert 0 <= mid_rgb <= 0xFFFFFF

    # Cavity background returns valid 24-bit colors and settles to CAS_VOID on the bottom row
    assert 0 <= fft_cavity_bg(0, 1) <= 0xFFFFFF
    cav_rows = [fft_cavity_bg(r, 6) for r in range(6)]
    assert all(0 <= c <= 0xFFFFFF for c in cav_rows)
    assert cav_rows[-1] == pal.CAS_VOID
    assert cav_rows[0] != cav_rows[-1]


def test_vu_physics_and_stereo_vu_contracts() -> None:
    dt = 1.0 / 30.0
    for mode in ALL_MODES:
        for channel in (0, 1):
            prev_raw: float | None = None
            prev_pk: float | None = None
            for step in range(30):
                t = 1.0 + step * dt
                raw = vu_raw(t, mode=mode, activity=0.72, channel=channel)
                pk = vu_peak(t, mode=mode, activity=0.72, channel=channel)
                assert 0.0 <= raw <= pk <= 1.0
                if prev_raw is not None and prev_pk is not None:
                    assert abs(raw - prev_raw) < 0.25
                    assert abs(pk - prev_pk) < 0.25
                prev_raw = raw
                prev_pk = pk

        # Non-finite timestamps remain clamped and valid
        r_nan = vu_raw(float("nan"), mode=mode, channel=0)
        p_nan = vu_peak(float("inf"), mode=mode, channel=0)
        assert 0.0 <= r_nan <= 1.0
        assert 0.0 <= p_nan <= 1.0

    # Channel dominance matches tape transport role (PLAY -> READ ch 0, REC -> WRITE ch 1)
    assert vu_raw(2.0, mode="play", channel=0) > vu_raw(2.0, mode="play", channel=1)
    assert vu_raw(2.0, mode="rec", channel=1) > vu_raw(2.0, mode="rec", channel=0)

    # fft_stereo_vu bounds across all modes, custom widths, and empty snapshots
    for mode in ALL_MODES:
        snap = eval_fft_at(2.5, mode=mode)
        left, right, peak_db = fft_stereo_vu(snap)
        assert 0.0 <= left <= 1.0
        assert 0.0 <= right <= 1.0
        assert -48.0 <= peak_db <= 0.0

    left_heavy = FftSnapshot(
        levels=(0.9,) * 8 + (0.05,) * 14,
        peaks=(0.95,) * 8 + (0.1,) * 14,
        energy=0.35,
        mode="play",
        palette_from="play",
        palette_to="play",
        palette_mix=1.0,
        peak_alpha=1.0,
    )
    right_heavy = FftSnapshot(
        levels=(0.05,) * 14 + (0.9,) * 8,
        peaks=(0.1,) * 14 + (0.4,) * 8,
        energy=0.35,
        mode="play",
        palette_from="play",
        palette_to="play",
        palette_mix=1.0,
        peak_alpha=1.0,
    )
    l_a, r_a, db_a = fft_stereo_vu(left_heavy)
    l_b, r_b, db_b = fft_stereo_vu(right_heavy)
    assert l_a > r_a
    assert r_b > l_b
    assert db_a > db_b

    custom_width = FftSnapshot(
        levels=(0.5,) * 10,
        peaks=(0.7,) * 10,
        energy=0.5,
        mode="play",
        palette_from="play",
        palette_to="play",
        palette_mix=1.0,
        peak_alpha=1.0,
    )
    cl, cr, cdb = fft_stereo_vu(custom_width)
    assert 0.0 <= cl <= 1.0
    assert 0.0 <= cr <= 1.0
    assert -48.0 <= cdb <= 0.0

    empty_snap = FftSnapshot(
        levels=(),
        peaks=(),
        energy=0.0,
        mode="standby",
        palette_from="standby",
        palette_to="standby",
        palette_mix=1.0,
        peak_alpha=0.0,
    )
    assert fft_stereo_vu(empty_snap) == (0.0, 0.0, -48.0)
