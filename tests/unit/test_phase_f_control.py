"""
test_phase_f_control.py
Independent black-box & analytical/numerical tests for AAS-Bar V5.0 Phase F Control modules:
  - `src/phase_f/control/kio_latency_controller.py`
  - `src/phase_f/control/paired_mc_controllers.py`

Uses lightweight synthetic plants (<20 s, <500 MB RAM) to avoid contending with EXP-01/EXP-03.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.dsp.streaming_plant_c1 import MeasuredFrame, PrivatePlantState
from src.dsp.virtual_sensing_spe_m5 import RemoteMicrophoneEstimator
from src.evaluation.reproducibility import REPO_ROOT
from src.phase_f.control import (
    ALLOWED_K_IO_SAMPLES,
    DESIRED_SOUND_CLASSES,
    DesiredSoundPreserver,
    EmulatedFixedPointController,
    F4_SEVEN_DIMENSIONS,
    FeedbackNeutralizer,
    HARDWARE_MCU_TIMING,
    HierarchicalCellController,
    HierarchicalControllerConfig,
    KioLatencyControllerWrapper,
    KioLatencySpec,
    M62_VARIANTS,
    PhaseFCausalStreamingPlant,
    PhaseFDualRateBlockRLSBase,
    PhaseFWatchdogMonitor,
    SensorDropoutSpec,
    build_documented_mcu_dsp_comparison,
    build_f4_occupied_room_scene,
    build_m62_controller_variant,
    compute_desired_sound_preservation_metrics,
    compute_directional_pv_waves,
    compute_exact_dsp_workload_and_memory,
    compute_kio_latency_budget,
    evaluate_f4_acceptance_verdict,
    evaluate_full_episode_si_bounds,
    load_or_synthesize_desired_audio,
    propagate_desired_sound_fields,
    run_hierarchical_closed_loop_episode,
    run_hierarchical_heapq_schedule,
    run_paired_controller_episode,
)
from src.dsp.actuator_constraints_e import ChannelActuatorSpec, build_channel_state_space
from src.phase_f.physics.physical_mc_disturbance import ALL_8_NOISE_CLASSES
from src.physics.modal_solver import AIR_DENSITY_DEFAULT, SPEED_OF_SOUND_DEFAULT
from src.phase_f.integrity import (
    PF_FINAL,
    PF_RESERVE,
    SplitIsolationError,
    StandardResultRow,
    YA_PERMANENTLY_SEALED_IDS,
)
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml


def _make_lightweight_scene_and_cal(
    *,
    fs_sim: int = 4000,
    L_rir: int = 64,
    R: int = 2,
    B: int = 2,
    E: int = 4,
    M_v: int = 4,
    M_e: int = 4,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    """Build a lightweight strictly causal synthetic acoustic plant + calibration bundle."""
    rng = np.random.default_rng(20261216)
    t = np.arange(L_rir, dtype=np.float64)

    def _decay_rir(shape: tuple[int, ...], min_delay: int, scale: float) -> np.ndarray:
        out = np.zeros((*shape, L_rir), dtype=np.float64)
        for idx in np.ndindex(shape):
            d = min_delay + (sum(idx) % 4)
            n = L_rir - d
            env = np.exp(-np.arange(n) / 10.0)
            out[idx + (slice(d, None),)] = scale * env * (0.6 + 0.4 * rng.standard_normal(n))
        return out

    scene_rirs: dict[str, Any] = {
        "fs_sim": fs_sim,
        "L_rir": L_rir,
        "prim_to_ref": _decay_rir((R,), min_delay=2, scale=0.35),
        "prim_to_ctrl": _decay_rir((M_v,), min_delay=8, scale=0.25),
        "prim_to_eval": _decay_rir((M_e,), min_delay=8, scale=0.25),
        "bar_to_ref": _decay_rir((R, B), min_delay=2, scale=0.20),
        "bar_to_ctrl": _decay_rir((M_v, B), min_delay=3, scale=0.40),
        "bar_to_eval": _decay_rir((M_e, B), min_delay=3, scale=0.40),
    }
    mon_rirs: dict[str, np.ndarray] = {
        "prim_to_mon": _decay_rir((E,), min_delay=6, scale=0.25),
        "bar_to_mon": _decay_rir((E, B), min_delay=3, scale=0.38),
    }

    O_filter = np.zeros((M_v, E, 16), dtype=np.float64)
    for m in range(min(M_v, E)):
        O_filter[m, m, 0] = 0.85
        O_filter[m, (m + 1) % E, 1] = 0.15

    cal: dict[str, Any] = {
        "S_hat_mon": mon_rirs["bar_to_mon"].copy(),
        "S_hat_virt": scene_rirs["bar_to_ctrl"].copy(),
        "F_hat_ref_unit": scene_rirs["bar_to_ref"].copy(),
        "rmt_estimator": RemoteMicrophoneEstimator(O_filter),
    }
    return scene_rirs, mon_rirs, cal


def _make_source_audio(n_samples: int = 800, fs_hz: int = 4000) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float64) / float(fs_hz)
    rng = np.random.default_rng(12345)
    return 0.7 * np.sin(2.0 * np.pi * 120.0 * t) + 0.3 * np.sin(2.0 * np.pi * 195.0 * t) + 0.15 * rng.standard_normal(n_samples)


# ---------------------------------------------------------------------------
# 1. KioLatencySpec & compute_kio_latency_budget
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_io", [1, 2, 4, 8, 16])
def test_kio_latency_spec_and_budget_decomposition(k_io: int) -> None:
    assert ALLOWED_K_IO_SAMPLES == (1, 2, 4, 8, 16)
    spec = KioLatencySpec(
        block_size_samples=k_io,
        io_delay_samples=4,
        electrical_delay_us=300.0,
        fs_hz=4000,
        fir_len_taps=64,
        strict_kio_set=True,
    )
    budget = compute_kio_latency_budget(spec, speaker_group_delay_100hz_ms=1.2, update_stride_samples=128, measured_fg_p99_us=42.5)
    expected_frame_us = 1e6 * k_io / 4000.0
    expected_io_us = 1e6 * 4 / 4000.0
    expected_total_elec_us = 300.0 + expected_io_us

    assert budget["block_size_samples"] == k_io
    assert budget["io_delay_samples"] == 4
    assert budget["decoupled_block_vs_io_delay"] is (k_io != 4)
    assert budget["decoupled_block_vs_fir"] is True
    assert abs(budget["frame_buffer_delay_us"] - expected_frame_us) < 1e-3
    assert abs(budget["io_delay_us"] - expected_io_us) < 1e-3
    assert abs(budget["total_electronic_delay_us"] - expected_total_elec_us) < 1e-3
    assert abs(budget["total_electromech_delay_ms"] - (expected_total_elec_us / 1000.0 + 1.2)) < 1e-4
    assert budget["bg_adds_fg_latency"] is False


@pytest.mark.parametrize("bad_kwargs", [
    {"block_size_samples": 3, "strict_kio_set": True},
    {"block_size_samples": 32, "strict_kio_set": True},
    {"block_size_samples": 0},
    {"io_delay_samples": -1},
    {"electrical_delay_us": -5.0},
    {"fs_hz": 50},
])
def test_kio_latency_spec_rejects_invalid_params(bad_kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        KioLatencySpec(**bad_kwargs)


# ---------------------------------------------------------------------------
# 2. Sample (K=1, io_delay=4) vs Block (K=4, io_delay=4) Equivalence (< 1e-11)
# ---------------------------------------------------------------------------


def test_sample_k1_vs_block_k4_io_delay4_mathematical_equivalence() -> None:
    rng = np.random.default_rng(777)
    R, B, E, M_v = 2, 2, 4, 4
    N = 512

    # A) FeedbackNeutralizer sample (K=1) vs block (K=4, K=8, K=16) equivalence
    F_hat = rng.standard_normal((R, B, 24)) * 0.05
    F_hat[:, :, 0] = 999.0  # k < k_min_fb=1 MUST be zeroed for strict causality
    x_seq = rng.standard_normal((R, N))
    u_seq = rng.standard_normal((B, N))

    fn_k1 = FeedbackNeutralizer(F_hat, k_min_fb=1)
    out_k1 = np.hstack([fn_k1.neutralize(x_seq[:, n : n + 1], u_seq[:, n : n + 1]) for n in range(N)])

    for blk in (4, 8, 16):
        fn_blk = FeedbackNeutralizer(F_hat, k_min_fb=1)
        out_blk = np.hstack([fn_blk.neutralize(x_seq[:, n : n + blk], u_seq[:, n : n + blk]) for n in range(0, N, blk)])
        assert float(np.max(np.abs(out_k1 - out_blk))) < 1e-12

    # B) Dual-rate controller stream equivalence: K=1, io_delay=4 vs K=4, io_delay=4
    scene_rirs, mon_rirs, cal = _make_lightweight_scene_and_cal(R=R, B=B, E=E, M_v=M_v)
    spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10))

    ctrl_k1 = build_m62_controller_variant(
        "A0_frozen_d1", cal, spk, n_refs=R, eff_fb_gain=0.005,
        block_size_samples=1, io_delay_samples=4, fir_len_taps=32, update_stride_samples=64, seed=99,
    )
    ctrl_k4 = build_m62_controller_variant(
        "A0_frozen_d1", cal, spk, n_refs=R, eff_fb_gain=0.005,
        block_size_samples=4, io_delay_samples=4, fir_len_taps=32, update_stride_samples=64, seed=99,
    )

    p_seq = rng.standard_normal((E, N)) * 0.2
    u_prev_seq = rng.standard_normal((B, N)) * 0.5

    y_k1 = []
    for n in range(N):
        fr = MeasuredFrame(n, 1, n / 4000.0, 4000, x_seq[:, n : n + 1], p_seq[:, n : n + 1], u_prev_seq[:, n : n + 1])
        y_k1.append(ctrl_k1.step(fr))
    u_out_k1 = np.hstack(y_k1)

    y_k4 = []
    for n in range(0, N, 4):
        fr = MeasuredFrame(n, 4, n / 4000.0, 4000, x_seq[:, n : n + 4], p_seq[:, n : n + 4], u_prev_seq[:, n : n + 4])
        y_k4.append(ctrl_k4.step(fr))
    u_out_k4 = np.hstack(y_k4)

    max_diff = float(np.max(np.abs(u_out_k1 - u_out_k4)))
    assert max_diff < 1e-11
    assert float(np.max(np.abs(ctrl_k1.W - ctrl_k4.W))) < 1e-11


# ---------------------------------------------------------------------------
# 3. evaluate_full_episode_si_bounds ([0, N), t=10 startup spike, 0.25s window)
# ---------------------------------------------------------------------------


def _mk_priv_state(u: np.ndarray, i: np.ndarray, x: np.ndarray, fs_hz: int = 4000) -> PrivatePlantState:
    B, N = u.shape
    return PrivatePlantState(
        fs_hz=fs_hz,
        n_samples_run=N,
        d_eval_true=np.zeros((2, N)),
        p_res_eval_true=np.zeros((2, N)),
        d_virt_true=np.zeros((2, N)),
        p_res_virt_true=np.zeros((2, N)),
        u_volts_applied=u,
        i_coil_a=i,
        x_cone_m=x,
        clipped=np.zeros((B, N), dtype=bool),
        p_1m_pa=np.zeros((B, N)),
        actuator_telemetry={},
    )


def test_full_episode_si_bounds_catches_t10_startup_spike_and_025s_power_window() -> None:
    spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10))
    fs_hz = 4000
    N = 4000  # 1.0 s

    # Clean in-bounds episode
    u_ok = np.full((1, N), 2.0)
    i_ok = np.full((1, N), 0.5)  # 1.0 W << Pmax
    x_ok = np.full((1, N), 0.5e-3)
    res_ok = evaluate_full_episode_si_bounds(_mk_priv_state(u_ok, i_ok, x_ok, fs_hz), spk)
    assert res_ok["si_eval_start_sample"] == 0
    assert res_ok["n_samples_checked"] == N
    assert res_ok["within_full_episode_si_bounds"] is True
    assert res_ok["si_feasibility_status"] == "VERIFIED"

    # Startup spike at t=10 (samples [100, N) clean) MUST be caught!
    u_spike = u_ok.copy()
    u_spike[0, 10] = float(spk.d.Vmax_v) + 0.5
    res_v = evaluate_full_episode_si_bounds(_mk_priv_state(u_spike, i_ok, x_ok, fs_hz), spk)
    assert res_v["si_eval_start_sample"] == 0
    assert res_v["within_full_episode_si_bounds"] is False
    assert res_v["si_feasibility_status"] == "SI_VIOLATION"

    # Excursion startup spike at t=10 MUST be caught!
    x_spike = x_ok.copy()
    x_spike[0, 10] = float(spk.d.Xmax_m) + 0.4e-3
    res_x = evaluate_full_episode_si_bounds(_mk_priv_state(u_ok, i_ok, x_spike, fs_hz), spk)
    assert res_x["within_full_episode_si_bounds"] is False
    assert res_x["si_feasibility_status"] == "SI_VIOLATION"

    # 0.25s rolling power window violation even when full-episode mean power < Pmax
    u_p = np.full((1, N), 5.0)
    i_p = np.full((1, N), 0.2)  # 1.0 W background
    # 0.25 s burst (1000 samples) at 5 V * (Pmax/5 + 1.0 A) -> > Pmax inside 0.25s window, < Pmax overall mean
    i_burst = (float(spk.d.Pmax_w) + 4.0) / 5.0
    i_p[0, 1500:2500] = i_burst
    res_p = evaluate_full_episode_si_bounds(_mk_priv_state(u_p, i_p, x_ok, fs_hz), spk, power_window_s=0.25)
    assert res_p["max_p_active_w"] < float(spk.d.Pmax_w)
    assert res_p["max_p_window_025s_peak_w"] > float(spk.d.Pmax_w)
    assert res_p["within_full_episode_si_bounds"] is False
    assert res_p["si_feasibility_status"] == "SI_VIOLATION"

    # Non-finite check
    u_nan = u_ok.copy()
    u_nan[0, 5] = float("nan")
    res_nan = evaluate_full_episode_si_bounds(_mk_priv_state(u_nan, i_ok, x_ok, fs_hz), spk)
    assert res_nan["si_feasibility_status"] == "INVALID_NONFINITE"
    assert res_nan["within_full_episode_si_bounds"] is False


# ---------------------------------------------------------------------------
# 4. FeedbackNeutralizer, Watchdog, SensorDropoutSpec, PhaseFCausalStreamingPlant
# ---------------------------------------------------------------------------


def test_feedback_neutralizer_watchdog_dropout_and_split_isolation() -> None:
    # FeedbackNeutralizer enforces k_min_fb causality & update_f_hat
    F_raw = np.ones((1, 1, 6), dtype=np.float64) * 0.5
    fn = FeedbackNeutralizer(F_raw, k_min_fb=2)
    assert np.all(fn.F_hat[:, :, :2] == 0.0)
    x_in = np.ones((1, 4)) * 2.0
    u_in = np.ones((1, 4))
    y_out = fn.neutralize(x_in, u_in)
    # At j=0,1 no lags >=2 have nonzero u yet; at j=2 lag 2 sees u[0]=1 -> subtract 0.5; j=3 subtracts 1.0
    assert np.allclose(y_out[0], [2.0, 2.0, 1.5, 1.0], atol=1e-12)
    fn.update_f_hat(np.zeros((1, 1, 6)))
    assert np.allclose(fn.neutralize(x_in, u_in), 2.0, atol=1e-12)

    # WatchdogMonitor: divergence trip, recovery, and pre-limiter saturation trip
    wd = PhaseFWatchdogMonitor(fs_hz=1000, div_threshold_db=3.0, div_hold_s=0.10, cooldown_s=0.10, vmax_v=10.0)
    d_blk = np.ones((2, 50)) * 0.1
    e_ok = np.ones((2, 50)) * 0.05
    u_zero = np.zeros((2, 50))
    x_ok = np.ones((2, 50)) * 0.1

    # Warmup > 1.0s (1050 samples)
    for idx in range(22):
        assert wd.observe(idx * 0.05, idx, 50, d_blk, e_ok, u_zero, x_ok) is False
    # Sustained divergence (e >> d for >= 0.10s)
    e_div = np.ones((2, 50)) * 0.5
    tripped = False
    for idx in range(22, 30):
        if wd.observe(idx * 0.05, idx, 50, d_blk, e_div, u_zero, x_ok):
            tripped = True
            break
    assert tripped and wd.events[-1]["reason"] == "sustained_divergence"
    # Cooldown recovery
    for idx in range(30, 35):
        wd.observe(idx * 0.05, idx, 50, d_blk, e_ok, u_zero, x_ok)
    assert wd.in_bypass is False and wd.events[-1]["recovered"] is True

    # Pre-limiter command saturation triggers sustained_saturation even if u_blk is small
    wd2 = PhaseFWatchdogMonitor(fs_hz=1000, div_hold_s=0.10, cooldown_s=0.10, vmax_v=10.0)
    for idx in range(22):
        wd2.observe(idx * 0.05, idx, 50, d_blk, e_ok, u_zero, x_ok)
    u_cmd_sat = np.full((2, 50), 9.8)
    sat_tripped = any(
        wd2.observe(idx * 0.05, idx, 50, d_blk, e_ok, u_zero, x_ok, u_cmd_blk=u_cmd_sat)
        for idx in range(22, 30)
    )
    assert sat_tripped and wd2.events[-1]["reason"] == "sustained_saturation"

    # SensorDropoutSpec validation
    with pytest.raises(ValueError):
        SensorDropoutSpec(mode="bad_mode")
    with pytest.raises(ValueError):
        SensorDropoutSpec(mode="ref_burst", duration_s=-0.1)

    # PhaseFCausalStreamingPlant blocks YA01-YA06 and PF_FINAL/PF_RESERVE in dev mode
    scene_rirs, mon_rirs, _ = _make_lightweight_scene_and_cal()
    spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10))
    src = _make_source_audio(320)

    for bad_rid in (*sorted(YA_PERMANENTLY_SEALED_IDS), PF_FINAL[0], PF_RESERVE[0]):
        with pytest.raises(SplitIsolationError):
            PhaseFCausalStreamingPlant(scene_rirs, mon_rirs, spk, src, 320, 100, room_id=bad_rid)

    # Allowed PF_DEV_01 + SensorDropoutSpec injects zero on MeasuredFrame only
    plant = PhaseFCausalStreamingPlant(
        scene_rirs, mon_rirs, spk, src, 320, 100,
        room_id="PF_DEV_01",
        dropout_spec=SensorDropoutSpec(mode="both_burst", start_s=0.02, duration_s=0.01),
    )
    frames = [plant.step(np.zeros((2, 40))) for _ in range(8)]
    # Dropout spans [80, 120) -> frame index 2 (samples 80..120)
    assert np.all(frames[2].x_ref_meas == 0.0)
    assert np.all(frames[2].p_mon_meas == 0.0)
    assert np.any(frames[1].x_ref_meas != 0.0)
    assert np.any(plant.export_source_components()["p_off_B_eval"] != 0.0)


# ---------------------------------------------------------------------------
# 5. M62_VARIANTS, EmulatedFixedPointController, Workload/MCU, Episode Runner
# ---------------------------------------------------------------------------


def test_m62_variants_fixed_point_workload_and_mcu_comparison() -> None:
    assert M62_VARIANTS == (
        "A0_frozen_d1",
        "A1_freq_dep_reg",
        "A2_safe_spatial_tail",
        "A3_conf_virtual_sensing",
        "A4_online_sp_and_fb",
        "A5_m62_full_robust",
        "A6_m62_extended_fir_robust",
    )
    scene_rirs, mon_rirs, cal = _make_lightweight_scene_and_cal()
    spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10))

    c_a0 = build_m62_controller_variant("A0_frozen_d1", cal, spk, n_refs=2, eff_fb_gain=0.006, block_size_samples=1, io_delay_samples=1)
    c_a6 = build_m62_controller_variant("A6_m62_extended_fir_robust", cal, spk, n_refs=2, eff_fb_gain=0.006, block_size_samples=4, io_delay_samples=4)
    c_q15 = build_m62_controller_variant("fixed_q15_q31_emulated", cal, spk, n_refs=2, eff_fb_gain=0.006, block_size_samples=4, io_delay_samples=4)
    assert c_a6.L_w == 128
    assert isinstance(c_q15, EmulatedFixedPointController)
    assert c_q15.dtype == np.float32

    with pytest.raises(ValueError):
        build_m62_controller_variant("UNKNOWN_VARIANT", cal, spk, n_refs=2, eff_fb_gain=0.006)

    # Quantization accuracy hierarchy: FP64 / FP32 / Q31 / Q15
    x = np.linspace(-0.95, 0.95, 64, dtype=np.float64)
    q31 = EmulatedFixedPointController._quantize_symmetric(x, 32, 1.0)
    q15 = EmulatedFixedPointController._quantize_symmetric(x, 16, 1.0)
    err_fp32 = float(np.max(np.abs(x - x.astype(np.float32).astype(np.float64))))
    err_q31 = float(np.max(np.abs(x - q31)))
    err_q15 = float(np.max(np.abs(x - q15)))
    assert err_q31 <= 1e-9
    assert err_fp32 <= 1e-7
    assert err_q15 <= 1.0 / 32767.0 + 1e-12
    assert err_q31 < err_fp32 < err_q15

    # Exact DSP workload & memory + MCU comparison governance flags
    wl_fp32 = compute_exact_dsp_workload_and_memory(k_io=4, bytes_per_elem=4, partitioned_conv=True)
    wl_q15 = compute_exact_dsp_workload_and_memory(k_io=4, bytes_per_elem=2, partitioned_conv=True)
    wl_dir = compute_exact_dsp_workload_and_memory(k_io=4, bytes_per_elem=4, partitioned_conv=False)
    assert wl_fp32["chipset_locked"] is False
    assert wl_fp32["hardware_timing_status"] == HARDWARE_MCU_TIMING == "NOT_VERIFIED"
    assert wl_q15["total_sram_kb"] < wl_fp32["total_sram_kb"]
    assert wl_fp32["bg_mmacs_per_s"] < wl_dir["bg_mmacs_per_s"]

    mcu_rows = build_documented_mcu_dsp_comparison(wl_fp32)
    assert len(mcu_rows) >= 4
    assert all(row["chipset_locked"] is False for row in mcu_rows)
    assert all(row["hardware_timing_status"] == "NOT_VERIFIED" for row in mcu_rows)


@pytest.mark.parametrize("variant_name,k_io,io_delay", [
    ("A0_frozen_d1", 1, 1),
    ("A6_m62_extended_fir_robust", 4, 4),
    ("fixed_q15_q31_emulated", 4, 4),
])
def test_run_paired_controller_episode_returns_valid_standard_result_rows(
    variant_name: str, k_io: int, io_delay: int
) -> None:
    scene_rirs, mon_rirs, cal = _make_lightweight_scene_and_cal()
    spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10))
    src = _make_source_audio(768)
    plant = PhaseFCausalStreamingPlant(
        scene_rirs, mon_rirs, spk, src, n_samples=768, eval_start_sample=256,
        room_id="PF_DEV_01", electrical_delay_us=300.0, eff_fb_gain=0.005,
    )
    coords = np.array([[1.0, 1.0, 1.2], [2.0, 1.0, 1.2], [1.0, 2.0, 1.2], [2.0, 2.0, 1.2]])

    out = run_paired_controller_episode(
        plant,
        variant_name,
        K_io=k_io,
        io_delay_samples=io_delay,
        cal=cal,
        speaker_nom=spk,
        eval_coords=coords,
        room_dims=(4.0, 3.2, 2.7),
        room_id="PF_DEV_01",
        dataset_split="PF_DEV",
        controller_overrides={"fir_len_taps": 32, "update_stride_samples": 64},
    )
    assert out["K_io"] == k_io
    assert out["io_delay_samples"] == io_delay
    assert out["all_outputs_finite"] is True
    assert out["si_bounds"]["si_eval_start_sample"] == 0
    assert out["kio_latency_budget"]["block_size_samples"] == k_io
    assert out["kio_latency_budget"]["io_delay_samples"] == io_delay

    for band_key, row_dict in out["standard_result_rows_by_band"].items():
        row_obj = StandardResultRow(**row_dict)
        assert row_obj.validate() == [], f"Row validation failed for {band_key}"
        assert row_obj.benchmark_tier == "TIER_CL_CLOSED_LOOP"
        assert row_obj.room_id == "PF_DEV_01"


# ---------------------------------------------------------------------------
# 6. Zero Hardcoded Windows Path Literals in src/phase_f/control/*.py
# ---------------------------------------------------------------------------


def test_zero_hardcoded_windows_paths_in_phase_f_control() -> None:
    import ast
    ctrl_files = sorted((REPO_ROOT / "src" / "phase_f" / "control").glob("*.py"))
    assert len(ctrl_files) >= 5
    forbidden = ("E:\\", "E:/", "C:\\Users\\", "C:/Users/")
    for fp in ctrl_files:
        txt = fp.read_text(encoding="utf-8")
        for pat in forbidden:
            assert pat not in txt, f"Hardcoded path literal {pat!r} found in {fp}"
        tree = ast.parse(txt)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert "split_guard" not in a.name and "track_a_m6_gates" not in a.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "split_guard" not in node.module and "track_a_m6_gates" not in node.module


# ---------------------------------------------------------------------------
# 7. F4 Desired-Sound Preservation, Hierarchical Controller & Verdict Tests
# ---------------------------------------------------------------------------


def test_desired_sound_preservation_synthesis_directional_pv_and_metrics() -> None:
    fs_hz = 4800
    N = 2400
    for d_cls in DESIRED_SOUND_CLASSES:
        sig = load_or_synthesize_desired_audio(d_cls, fs_hz=fs_hz, n_samples=N, rms_pa=0.06)
        assert sig.shape == (N,)
        assert np.all(np.isfinite(sig))
        assert abs(float(np.sqrt(np.mean(sig ** 2))) - 0.06) < 1e-4

    # Directional p-v_n isolation: +x wave gives |w_out| > |w_in|; -x wave gives |w_out| << |w_in|
    dx = 0.03
    dt_samp = (dx / SPEED_OF_SOUND_DEFAULT) * fs_hz
    t = np.arange(N, dtype=np.float64) / float(fs_hz)
    s_tone = np.sin(2.0 * np.pi * 220.0 * t)
    s_del = np.sin(2.0 * np.pi * 220.0 * (t - dt_samp / fs_hz))
    # +x wave hits ifm before ifp
    pv_plus = compute_directional_pv_waves(s_tone[None, :], s_del[None, :], dx, fs_hz)
    # -x wave (interior desired speech) hits ifp before ifm
    pv_minus = compute_directional_pv_waves(s_del[None, :], s_tone[None, :], dx, fs_hz)
    rms_out_plus = float(np.sqrt(np.mean(pv_plus["w_out"][0, 400:] ** 2)))
    rms_in_plus = float(np.sqrt(np.mean(pv_plus["w_in"][0, 400:] ** 2)))
    rms_out_minus = float(np.sqrt(np.mean(pv_minus["w_out"][0, 400:] ** 2)))
    rms_in_minus = float(np.sqrt(np.mean(pv_minus["w_in"][0, 400:] ** 2)))
    assert rms_out_plus > 3.0 * rms_in_plus
    assert rms_in_minus > 3.0 * rms_out_minus

    # L3 low-pass filter passes 100 Hz modal tone & rejects 600 Hz speech tone
    pres = DesiredSoundPreserver(fs_hz=fs_hz, l3_cutoff_hz=220.0)
    tone_100 = np.sin(2.0 * np.pi * 100.0 * t)[None, :]
    tone_600 = np.sin(2.0 * np.pi * 600.0 * t)[None, :]
    y_100 = pres.filter_l3_interior_error(tone_100)
    pres.reset()
    y_600 = pres.filter_l3_interior_error(tone_600)
    assert float(np.sqrt(np.mean(y_100[0, 400:] ** 2))) > 0.90 * float(np.sqrt(np.mean(tone_100[0, 400:] ** 2)))
    assert float(np.sqrt(np.mean(y_600[0, 400:] ** 2))) < 0.05 * float(np.sqrt(np.mean(tone_600[0, 400:] ** 2)))

    # Adaptation gate freezes when w_in >> w_out
    g_ext = pres.compute_adaptation_gate(np.ones((2, 100)) * 0.5, np.ones((2, 100)) * 0.05)
    pres.reset()
    g_int = pres.compute_adaptation_gate(np.ones((2, 100)) * 0.02, np.ones((2, 100)) * 0.5)
    assert g_ext == 1.0
    assert g_int < 0.3

    # Moving-occupant RIR cross-fade propagation
    r0 = np.zeros((2, 32))
    r0[:, 4] = 1.0
    r1 = np.zeros((2, 32))
    r1[:, 8] = 0.8
    prop = propagate_desired_sound_fields(
        s_tone,
        H_des_to_eval_rir=r0,
        H_des_to_ctrl_rir=r0,
        H_des_to_ifm_rir=r0,
        H_des_to_ifp_rir=r0,
        H_des_to_eval_end_rir=r1,
    )
    assert prop["d_des_eval"].shape == (2, N)

    # Preservation metrics exact pass and fail branches
    p_b = (0.1 * np.sin(2.0 * np.pi * 500.0 * t) + 0.08 * np.sin(2.0 * np.pi * 1100.0 * t))[None, :]
    m_ok = compute_desired_sound_preservation_metrics(p_b, p_b * 1.01, fs_hz=fs_hz)
    assert m_ok["gate_passed"] is True
    assert abs(m_ok["desired_sound_attenuation_db"]) < 0.2
    assert m_ok["desired_sound_distortion_nmse_db"] < -35.0
    assert m_ok["speech_band_preservation_pct"] > 99.0

    m_bad = compute_desired_sound_preservation_metrics(p_b, p_b * 0.5, fs_hz=fs_hz)
    assert m_bad["gate_passed"] is False
    assert m_bad["desired_sound_attenuation_db"] > 5.0


def test_hierarchical_cell_controller_heapq_and_closed_loop_preservation() -> None:
    fs_hz = 4800
    N = 1920
    ev0 = 480
    R, B, M_if, M_mon, M_e, L_rir, L_w = 2, 4, 2, 2, 4, 48, 32
    rng = np.random.default_rng(20261216)

    t = np.arange(N, dtype=np.float64) / float(fs_hz)
    # Exterior disturbance: 120 Hz + 180 Hz
    s_ext = np.vstack([
        0.4 * np.sin(2.0 * np.pi * 120.0 * t) + 0.25 * np.sin(2.0 * np.pi * 185.0 * t),
        0.3 * np.sin(2.0 * np.pi * 140.0 * t + 0.5) + 0.2 * np.sin(2.0 * np.pi * 210.0 * t),
    ])
    # Primary path reaches eval/if after delay=8, x_ref at delay=0
    x_ref_prim = s_ext.copy()
    d_ifm_nuis = np.zeros((M_if, N))
    d_ifp_nuis = np.zeros((M_if, N))
    d_ifm_nuis[:, 8:] = 0.5 * s_ext[:, :-8]
    d_ifp_nuis[:, 9:] = 0.5 * s_ext[:, :-9]
    d_mon_nuis = d_ifm_nuis.copy()
    p_off_B_eval = np.zeros((M_e, N))
    p_off_B_eval[:2, 8:] = 0.5 * s_ext[:, :-8]
    p_off_B_eval[2:, 8:] = 0.5 * s_ext[:, :-8]

    # Secondary paths: aperture channels 0,1 radiate to all eval mics; LF trim 2,3 also couple to eval
    G_ifm = np.zeros((M_if, B, L_rir))
    G_ifp = np.zeros((M_if, B, L_rir))
    G_eval = np.zeros((M_e, B, L_rir))
    F_ref = np.zeros((R, B, 16))
    for m in range(M_if):
        G_ifm[m, m, 3] = 0.45
        G_ifp[m, m, 4] = 0.45
        F_ref[m, m, 3] = 0.03
    for m in range(M_e):
        G_eval[m, m % 2, 3] = 0.45
        G_eval[m, 2 + (m % 2), 3] = 0.15

    # Desired indoor speech (zero x_ref leakage) radiating in -x (ifp before ifm)
    s_des = load_or_synthesize_desired_audio("speech", fs_hz=fs_hz, n_samples=N, rms_pa=0.05)
    d_des_eval = np.vstack([s_des * (0.8 + 0.05 * m) for m in range(M_e)])
    d_des_ifp = np.vstack([s_des * 0.7 for _ in range(M_if)])
    d_des_ifm = np.zeros_like(d_des_ifp)
    d_des_ifm[:, 1:] = d_des_ifp[:, :-1] * 0.98
    d_des_mon = d_des_ifp.copy()

    spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10))
    ss = build_channel_state_space(spk, fs_hz=fs_hz, horizon_H=8)
    lim_f = spk.compute_physical_limits(np.linspace(20.0, 2000.0, 64))["v_lim_peak_v"]
    specs = tuple(
        ChannelActuatorSpec(
            channel_idx=i,
            driver_id="dayton_nd91_4",
            device_class="loudspeaker",
            role_layer="aperture" if i < 2 else "lf_trim",
            vmax_v=spk.d.Vmax_v,
            xmax_m=spk.d.Xmax_m,
            pmax_w=spk.d.Pmax_w,
            headroom_scale=0.9,
            si_feasibility_status="SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED",
            xmax_verified=True,
            assumed_xmax_mm=None,
            discrete_ss=ss,
            v_lim_pk_f=lim_f,
        )
        for i in range(B)
    )

    # Feedforward initial FIR cancelling primary: delay 4 (W) + 1 (k_io=2) + 3 (G_eval) = 8
    W_l2 = np.zeros((B, R, L_w))
    for m in range(M_if):
        W_l2[m, m, 4] = -0.5 / 0.45

    K_l1 = np.zeros((B, M_if))
    K_l1[0, 0] = 0.02
    K_l1[1, 1] = 0.02
    K_l3 = np.zeros((B, M_mon))
    K_l3[2, 0] = 0.03
    K_l3[3, 1] = 0.03
    l3_mask = np.array([0.0, 0.0, 1.0, 1.0])

    # A) Closed-loop hierarchical episode with K_io=2 + simultaneous desired speech
    ep = run_hierarchical_closed_loop_episode(
        x_ref_prim=x_ref_prim,
        d_ifm_nuis=d_ifm_nuis,
        d_ifp_nuis=d_ifp_nuis,
        d_mon_nuis=d_mon_nuis,
        p_orig_A_eval=p_off_B_eval,
        p_off_B_nuis_eval=p_off_B_eval,
        G_eval_true=G_eval,
        G_ifm_true=G_ifm,
        G_ifp_true=G_ifp,
        G_wout_true=G_ifp,
        G_mon_true=G_ifm,
        F_ref_true=F_ref,
        W_l2_init=W_l2,
        channel_specs=specs,
        eval_coords=np.array([[1.0, 1.0, 1.2], [2.0, 1.0, 1.2], [1.0, 2.0, 1.2], [2.0, 2.0, 1.2]]),
        room_dims=(4.0, 3.2, 2.7),
        eval_start_sample=ev0,
        config=HierarchicalControllerConfig(
            fs_hz=fs_hz,
            k_io_samples=2,
            l2_mu_fxlms=0.004,
            dx_pv_m=SPEED_OF_SOUND_DEFAULT / float(fs_hz),
            in_out_gate_ratio=2.5,
        ),
        d_des_ifm=d_des_ifm,
        d_des_ifp=d_des_ifp,
        d_des_mon=d_des_mon,
        d_des_eval=d_des_eval,
        K_l1=K_l1,
        K_l3_init=K_l3,
        l3_active_mask=l3_mask,
    )
    assert ep["si_bounds"]["within_full_episode_si_bounds"] is True
    assert ep["nuisance_metrics"]["bands"]["80-250"]["delta_active_global_db"] > 3.0
    assert ep["desired_sound_metrics"]["gate_passed"] is True
    assert abs(ep["desired_sound_metrics"]["desired_sound_attenuation_db"]) <= 1.0
    assert ep["desired_sound_metrics"]["desired_sound_distortion_nmse_db"] <= -20.0
    assert ep["desired_sound_metrics"]["speech_band_preservation_pct"] >= 95.0

    # B) Discrete-event heapq FG/BG schedule test
    ctrl = HierarchicalCellController(
        W_l2_init=W_l2,
        F_hat=F_ref,
        G_wout_hat=G_ifp,
        channel_specs=specs,
        config=HierarchicalControllerConfig(fs_hz=fs_hz, k_io_samples=1, bg_chunk_samples=64),
        K_l1=K_l1,
        K_l3_init=K_l3,
        l3_active_mask=l3_mask,
    )
    hq = run_hierarchical_heapq_schedule(
        x_ref_prim=x_ref_prim[:, :960],
        d_mon_prim=d_mon_nuis[:, :960],
        d_eval_prim=p_off_B_eval[:, :960],
        F_true=F_ref,
        G_mon_true=G_ifm,
        G_eval_true=G_eval,
        controller=ctrl,
        bg_deadline_ms=25.0,
        fg_budget_us=1500.0,
    )
    assert hq["si_bounds"]["within_full_episode_si_bounds"] is True
    assert hq["scheduler_diag"]["bg_jobs_launched"] == 960 // 64
    assert hq["scheduler_diag"]["bg_commits"] >= 1
    assert hq["scheduler_diag"]["streaming_ram_bytes"] > 0


def test_f4_split_guard_noise_classes_and_seven_dimension_verdict() -> None:
    from src.phase_f.control.f4_streaming_anc import _load_or_synthesize_noise_class
    from src.phase_f.integrity.splits_f import SplitIsolationError

    # 8 noise classes synthesis check
    for cls in ALL_8_NOISE_CLASSES:
        arr = _load_or_synthesize_noise_class(cls, fs_hz=4800, n_samples=1200, n_channels=2, seed=42)
        assert arr.shape == (2, 1200)
        assert np.all(np.isfinite(arr))

    # Split isolation check in build_f4_occupied_room_scene
    dummy_entry = {
        "id": "YA01",
        "name": "Sealed",
        "dimensions_m": [4.0, 3.2, 2.7],
        "rt60_s": 0.4,
        "primary_aperture_m": [0.05, 1.6, 1.3],
        "aperture_size_m": [1.1, 1.5],
        "indep_flanking_ratio_db": -24.0,
        "interior_disturb_ratio_db": -28.0,
        "gap_area_ratio": 0.003,
        "exterior_source_angles_deg": [-20.0, 10.0, 35.0],
        "flanking_seed": 1,
        "interior_seed": 2,
    }
    for bad_id in ("YA01", "YA06", "PF_FINAL_01", "PF_RESERVE_01"):
        ent = {**dummy_entry, "id": bad_id}
        with pytest.raises(SplitIsolationError):
            build_f4_occupied_room_scene(ent, {}, duration_s=0.5)

    # Verdict logic across GO / CONDITIONAL_FEASIBILITY / NUMERICALLY_INVALID / ACTUATOR_AUTHORITY_LIMITED
    def _mk_rows(dl_map: dict[str, float], cov_val: float, si_ok: bool = True, res: float = 1e-7, des_nmse: float = -30.0) -> list[dict[str, Any]]:
        out = []
        for b, dl in dl_map.items():
            out.append({
                "band_hz": b,
                "execution_status": "PASS",
                "delta_active_global_db": dl,
                "delta_passive_A_to_B_db": 0.2,
                "delta_total_A_to_C_db": dl + 0.2,
                "atten_ext_airborne_db": max(dl, 21.0) if b == "80-250" else dl,
                "cov_10db_pct": cov_val,
                "cov_6db_pct": cov_val,
                "cov_3db_pct": cov_val,
                "worst_p05_amp_db": 0.4,
                "within_full_episode_si_bounds": si_ok,
                "si_feasibility_status": "SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED",
                "desired_sound_attenuation_db": 0.1,
                "desired_sound_distortion_nmse_db": des_nmse,
                "speech_band_preservation_pct": 99.5,
                "solver_normal_rel_residual": res,
            })
        return out

    pass_map = {"30-80": 12.0, "80-250": 14.0, "250-500": 7.5, "500-1000": 4.2}
    fail_map = {"30-80": 4.0, "80-250": 5.0, "250-500": 2.0, "500-1000": 0.5}
    r_pass = _mk_rows(pass_map, 88.0)
    r_fail = _mk_rows(fail_map, 30.0)

    v_go = evaluate_f4_acceptance_verdict(
        streaming_rows=r_pass, bounded_regime_rows=r_pass, unconstrained_regime_rows=r_pass,
        max_solver_rel_residual=1e-7, peak_rss_gb=2.0,
    )
    assert v_go["section_15_conclusion"] == "GO"
    assert set(v_go["seven_dimensions"].keys()) == set(F4_SEVEN_DIMENSIONS)
    assert v_go["seven_dimensions"]["Experimental validation"] == "NOT_VERIFIED"
    assert v_go["seven_dimensions"]["Product readiness"] == "NOT_VERIFIED"
    assert v_go["pro3_benchmark_status"] == "NOT_VERIFIED"
    assert v_go["hardware_readiness"] == "NO-GO"

    v_cond = evaluate_f4_acceptance_verdict(
        streaming_rows=r_pass + r_fail, bounded_regime_rows=r_pass, unconstrained_regime_rows=r_fail,
        max_solver_rel_residual=1e-7, peak_rss_gb=2.0,
    )
    assert v_cond["section_15_conclusion"] == "CONDITIONAL_FEASIBILITY"
    assert v_cond["seven_dimensions"]["Scientific feasibility"] == "PASS"
    assert v_cond["seven_dimensions"]["Robustness"] == "FAIL"

    v_inv = evaluate_f4_acceptance_verdict(
        streaming_rows=r_pass, bounded_regime_rows=r_pass, unconstrained_regime_rows=r_pass,
        max_solver_rel_residual=5e-5, peak_rss_gb=2.0,
    )
    assert v_inv["section_15_conclusion"] == "NUMERICALLY_INVALID"
    assert v_inv["seven_dimensions"]["Numerical verification"] == "INVALID"

    v_si = evaluate_f4_acceptance_verdict(
        streaming_rows=_mk_rows(pass_map, 88.0, si_ok=False),
        max_solver_rel_residual=1e-7, peak_rss_gb=2.0,
    )
    assert v_si["section_15_conclusion"] == "ACTUATOR_AUTHORITY_LIMITED"
