"""
track_a_m6_diagnostics.py
Restored M6.0 Track A diagnostic, causality, determinism, watchdog, feedback-stress,
and discrete-event `heapq` scheduling suites targeting `DualRateAntiWindupBlockRLSD`
and `AcousticStreamingPlant`.
"""

from __future__ import annotations

import heapq
import os
from pathlib import Path
import time
import tracemalloc
from typing import Any

import numpy as np
import psutil
import scipy.signal as signal

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.dsp.adaptive_controllers_c1 import (
    FrozenFIRController,
    run_closed_loop_streaming_episode,
)
from src.dsp.streaming_plant_c1 import (
    AcousticStreamingPlant,
    EvaluatorC1,
    MeasuredFrame,
)
from src.dsp.track_a_closure_d import DualRateAntiWindupBlockRLSD
from src.dsp.virtual_sensing_spe_m5 import RemoteMicrophoneEstimator
from src.evaluation.matched_benchmark import run_two_process_sha256_replay
from src.evaluation.reproducibility import REPO_ROOT
from src.physics.modal_solver import RoomSpec
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2


def build_frozen_d1_controller(
    cal: dict[str, Any],
    speaker: SpeakerDigitalTwinV2,
    n_refs: int,
    eff_fb_gain: float,
    *,
    block_size_samples: int = 1,
    io_delay_samples: int | None = None,
    fir_len_taps: int = 64,
    update_stride_samples: int = 128,
    gamma_max: float = 0.50,
    delta_mult: float = 0.25,
    delta_add: float = 0.005,
    fs_hz: int = 4000,
    band_hz: tuple[float, float] = (80.0, 250.0),
    seed: int = 20261212,
    record_trace: bool = False,
) -> DualRateAntiWindupBlockRLSD:
    """Instantiate `DualRateAntiWindupBlockRLSD` with frozen D.1 Track A hyperparameters."""
    s_virt = cal.get("S_hat_virt_seq", cal.get("S_hat_virt"))
    rmt = cal.get("rmt_estimator_seq", cal.get("rmt_estimator"))
    return DualRateAntiWindupBlockRLSD(
        S_hat_mon=cal["S_hat_mon"],
        S_hat_virt=s_virt,
        F_hat_eff=eff_fb_gain * cal["F_hat_ref_unit"],
        rmt_estimator=rmt,
        speaker_est=speaker,
        n_refs=n_refs,
        fir_len_taps=fir_len_taps,
        block_size_samples=block_size_samples,
        io_delay_samples=io_delay_samples,
        update_stride_samples=update_stride_samples,
        forgetting_beta=0.985,
        reg_lambda_rel=0.0035,
        effort_penalty_rel=1.0e-3,
        cg_iters=6,
        cvar_tail_alpha=0.15,
        cvar_tail_weight=0.0,
        actuator_mode="state_space_excursion_qp",
        robust_x_ratio=0.90,
        robust_v_ratio=0.95,
        slew_penalty_lambda=0.05,
        fs_hz=fs_hz,
        band_hz=band_hz,
        gamma_max=gamma_max,
        delta_mult=delta_mult,
        delta_add=delta_add,
        anti_windup_enabled=True,
        anti_windup_gain=18.0,
        record_trace=record_trace,
        seed=seed,
    )


def run_m60_causality_and_isolation_suite(speaker: SpeakerDigitalTwinV2) -> dict[str, Any]:
    """
    Restores C1_G0 / C1_G1 directly on `DualRateAntiWindupBlockRLSD` + `AcousticStreamingPlant`:
      1. Sample-vs-block equivalence: K=1 + 16-sample DMA FIFO (`io_delay_samples=16`) vs K=16
         across `short_fb_6_lt_16`, `long_fb_48_gt_16`, and `zero_fb` (< 1e-11).
      2. Prefix invariance (`n_cut=512`, `N=1024`) on both `DualRateAntiWindupBlockRLSD` and
         `FrozenFIRController` (< 1e-12).
      3. Ground-truth isolation: mutating private eval RIRs / identical `MeasuredFrame` stream -> 0.0 diff.
    """
    rng = np.random.default_rng(stable_seed_sha256("m60_causality"))
    L_rir = 64
    decay = np.exp(-np.arange(L_rir) / 18.0)

    def _scene(l_fb: int, fb_scale: float) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        r_loc = np.random.default_rng(505)
        bar_to_ref = np.zeros((2, 3, L_rir))
        if fb_scale > 0.0:
            bar_to_ref[:, :, 2 : max(l_fb, 3)] = r_loc.standard_normal((2, 3, max(l_fb, 3) - 2)) * fb_scale
        sc = {
            "fs_sim": 4000,
            "L_rir": L_rir,
            "prim_to_ref": r_loc.standard_normal((2, L_rir)) * 0.2 * decay,
            "prim_to_ctrl": r_loc.standard_normal((6, L_rir)) * 0.2 * decay,
            "prim_to_eval": r_loc.standard_normal((8, L_rir)) * 0.2 * decay,
            "bar_to_ref": bar_to_ref,
            "bar_to_ctrl": r_loc.standard_normal((6, 3, L_rir)) * 0.15 * decay,
            "bar_to_eval": r_loc.standard_normal((8, 3, L_rir)) * 0.15 * decay,
        }
        mn = {
            "prim_to_mon": r_loc.standard_normal((4, L_rir)) * 0.2 * decay,
            "bar_to_mon": r_loc.standard_normal((4, 3, L_rir)) * 0.15 * decay,
        }
        return sc, mn

    # 1. Sample (K=1 + 16-sample DMA FIFO) vs Block (K=16) equivalence on DualRateAntiWindupBlockRLSD
    N_eq = 768
    K_blk = 16
    audio_eq = rng.standard_normal(N_eq)
    rmt_toy = RemoteMicrophoneEstimator(O_filter=rng.standard_normal((6, 4, 16)) * 0.05)

    eq_res: dict[str, Any] = {}
    for label, l_fb, fb_s in [("short_fb_6_lt_16", 6, 0.08), ("long_fb_48_gt_16", 48, 0.08), ("zero_fb", 0, 0.0)]:
        sc, mn = _scene(l_fb, fb_s)
        p_b = AcousticStreamingPlant(sc, mn, speaker, audio_eq, n_samples=N_eq, eval_start_sample=0, eff_fb_gain=1.0, noise_seed=77)
        p_s = AcousticStreamingPlant(sc, mn, speaker, audio_eq, n_samples=N_eq, eval_start_sample=0, eff_fb_gain=1.0, noise_seed=77)
        cal_toy = {
            "S_hat_mon": p_b._S_mon_si_pa_per_v.copy(),
            "S_hat_virt_seq": p_b._S_virt_si_pa_per_v.copy(),
            "F_hat_ref_unit": p_b._F_si_pa_per_v.copy(),
            "rmt_estimator_seq": rmt_toy,
        }
        c_b = build_frozen_d1_controller(
            cal_toy, speaker, n_refs=2, eff_fb_gain=1.0,
            block_size_samples=K_blk, io_delay_samples=K_blk,
            fir_len_taps=32, update_stride_samples=64, seed=101,
        )
        run_closed_loop_streaming_episode(p_b, c_b, block_size_samples=K_blk)

        p_s.reset()
        c_s = build_frozen_d1_controller(
            cal_toy, speaker, n_refs=2, eff_fb_gain=1.0,
            block_size_samples=1, io_delay_samples=K_blk,
            fir_len_taps=32, update_stride_samples=64, seed=101,
        )
        u_q = np.zeros((3, K_blk))
        u_n = np.zeros((3, K_blk))
        for n in range(N_eq):
            slot = n % K_blk
            fr = p_s.step(u_q[:, slot : slot + 1])
            u_n[:, slot : slot + 1] = c_s.step(fr)
            if slot == K_blk - 1:
                u_q = u_n.copy()

        max_u_err = float(np.max(np.abs(p_b._u_log - p_s._u_log)))
        max_x_err = float(np.max(np.abs(p_b._x_log - p_s._x_log)))
        eq_res[label] = {
            "max_abs_diff_v": max_u_err,
            "max_abs_diff_x_m": max_x_err,
            "bg_updates_committed": int(c_b._update_idx),
            "pass": bool(max_u_err < 1e-11 and max_x_err < 1e-12 and c_b._update_idx >= 1),
        }

    # 2. Prefix invariance on DualRateAntiWindupBlockRLSD & FrozenFIRController (n_cut=512, N=1024)
    sc_p, mn_p = _scene(24, 0.05)
    N_pref = 1024
    n_cut = 512
    audio_a = rng.standard_normal(N_pref)
    audio_b = audio_a.copy()
    audio_b[n_cut:] = rng.standard_normal(N_pref - n_cut) * 4.5

    p1 = AcousticStreamingPlant(sc_p, mn_p, speaker, audio_a, n_samples=N_pref, eval_start_sample=0, noise_seed=88)
    p2 = AcousticStreamingPlant(sc_p, mn_p, speaker, audio_b, n_samples=N_pref, eval_start_sample=0, noise_seed=88)
    p2._x_ref_prim_noisy[:, :n_cut] = p1._x_ref_prim_noisy[:, :n_cut]
    p2._d_mon_prim_noisy[:, :n_cut] = p1._d_mon_prim_noisy[:, :n_cut]
    p2._d_virt_prim[:, :n_cut] = p1._d_virt_prim[:, :n_cut]
    p2._d_eval_prim[:, :n_cut] = p1._d_eval_prim[:, :n_cut]

    cal_p = {
        "S_hat_mon": p1._S_mon_si_pa_per_v.copy(),
        "S_hat_virt_seq": p1._S_virt_si_pa_per_v.copy(),
        "F_hat_ref_unit": p1._F_si_pa_per_v.copy(),
        "rmt_estimator_seq": rmt_toy,
    }
    c_pa = build_frozen_d1_controller(
        cal_p, speaker, n_refs=2, eff_fb_gain=1.0,
        block_size_samples=1, io_delay_samples=1, fir_len_taps=32, update_stride_samples=64, seed=202,
    )
    c_pb = build_frozen_d1_controller(
        cal_p, speaker, n_refs=2, eff_fb_gain=1.0,
        block_size_samples=1, io_delay_samples=1, fir_len_taps=32, update_stride_samples=64, seed=202,
    )
    run_closed_loop_streaming_episode(p1, c_pa, block_size_samples=1)
    run_closed_loop_streaming_episode(p2, c_pb, block_size_samples=1)
    s1 = p1.export_private_state()
    s2 = p2.export_private_state()
    pref_u_err = float(np.max(np.abs(s1.u_volts_applied[:, :n_cut] - s2.u_volts_applied[:, :n_cut])))
    pref_p_err = float(np.max(np.abs(s1.p_res_eval_true[:, :n_cut] - s2.p_res_eval_true[:, :n_cut])))

    # Also test FrozenFIRController prefix invariance
    W_fix = rng.standard_normal((3, 2, 12)) * 0.04
    pf1 = AcousticStreamingPlant(sc_p, mn_p, speaker, audio_a, n_samples=N_pref, eval_start_sample=0, noise_seed=88)
    pf2 = AcousticStreamingPlant(sc_p, mn_p, speaker, audio_b, n_samples=N_pref, eval_start_sample=0, noise_seed=88)
    pf2._x_ref_prim_noisy[:, :n_cut] = pf1._x_ref_prim_noisy[:, :n_cut]
    pf2._d_mon_prim_noisy[:, :n_cut] = pf1._d_mon_prim_noisy[:, :n_cut]
    run_closed_loop_streaming_episode(pf1, FrozenFIRController(W_fix), block_size_samples=16)
    run_closed_loop_streaming_episode(pf2, FrozenFIRController(W_fix), block_size_samples=16)
    pref_fir_err = float(np.max(np.abs(pf1._u_log[:, :n_cut] - pf2._u_log[:, :n_cut])))

    # 3. Ground-truth isolation: mutating private eval ground truth leaves MeasuredFrame & controller output bit-exact
    sc_iso_a, mn_iso = _scene(16, 0.05)
    sc_iso_b = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in sc_iso_a.items()}
    sc_iso_b["prim_to_eval"] = rng.standard_normal(sc_iso_a["prim_to_eval"].shape) * 10.0
    sc_iso_b["bar_to_eval"] = rng.standard_normal(sc_iso_a["bar_to_eval"].shape) * 10.0

    p_ia = AcousticStreamingPlant(sc_iso_a, mn_iso, speaker, audio_a, n_samples=512, eval_start_sample=0, noise_seed=99)
    p_ib = AcousticStreamingPlant(sc_iso_b, mn_iso, speaker, audio_a, n_samples=512, eval_start_sample=0, noise_seed=99)
    # Force identical MeasuredFrame primary normalization (simulating identical physical sensor stream)
    p_ib._x_ref_prim_noisy[:] = p_ia._x_ref_prim_noisy
    p_ib._d_mon_prim_noisy[:] = p_ia._d_mon_prim_noisy

    cal_iso = {
        "S_hat_mon": p_ia._S_mon_si_pa_per_v.copy(),
        "S_hat_virt_seq": p_ia._S_virt_si_pa_per_v.copy(),
        "F_hat_ref_unit": p_ia._F_si_pa_per_v.copy(),
        "rmt_estimator_seq": rmt_toy,
    }
    c_ia = build_frozen_d1_controller(cal_iso, speaker, n_refs=2, eff_fb_gain=1.0, block_size_samples=1, fir_len_taps=32, update_stride_samples=64, seed=303)
    c_ib = build_frozen_d1_controller(cal_iso, speaker, n_refs=2, eff_fb_gain=1.0, block_size_samples=1, fir_len_taps=32, update_stride_samples=64, seed=303)
    run_closed_loop_streaming_episode(p_ia, c_ia, block_size_samples=1)
    run_closed_loop_streaming_episode(p_ib, c_ib, block_size_samples=1)
    iso_diff = float(np.max(np.abs(p_ia._u_log - p_ib._u_log)))

    # Also verify reset() produces identical second-episode replay
    p_ia.reset()
    c_ia.reset()
    run_closed_loop_streaming_episode(p_ia, c_ia, block_size_samples=1)
    reset_diff = float(np.max(np.abs(p_ia._u_log - p_ib._u_log)))

    all_pass = (
        all(v["pass"] for v in eq_res.values())
        and pref_u_err <= 1e-12
        and pref_p_err <= 1e-12
        and pref_fir_err <= 1e-12
        and iso_diff == 0.0
        and reset_diff == 0.0
    )
    return {
        "sample_vs_block_equivalence": eq_res,
        "prefix_invariance": {
            "controller_u_max_diff_v": pref_u_err,
            "eval_pressure_max_diff_pa": pref_p_err,
            "frozen_fir_max_diff_v": pref_fir_err,
            "pass": bool(pref_u_err <= 1e-12 and pref_p_err <= 1e-12 and pref_fir_err <= 1e-12),
        },
        "ground_truth_isolation": {
            "max_abs_diff_v": iso_diff,
            "reset_repeat_max_diff_v": reset_diff,
            "pass": bool(iso_diff == 0.0 and reset_diff == 0.0),
        },
        "all_causality_isolation_pass": bool(all_pass),
    }


def run_m60_two_process_replay(repo_root: Path | None = None) -> dict[str, Any]:
    """
    Two-process OS replay (`PYTHONHASHSEED=101` vs `909`) covering:
      1. `M3_multisine_bayesian_rir` commissioning (`run_sequential_commissioning_d1`)
      2. Closed-loop `DualRateAntiWindupBlockRLSD` + `AcousticStreamingPlant`
    Compares full canonical SHA-256 digests of commissioning models and output waveforms.
    """
    _ = repo_root or REPO_ROOT
    snippet = (
        "import json, numpy as np\n"
        "from src.utils.env_setup import configure_e_drive_env\n"
        "configure_e_drive_env(force=True, create_dirs=True)\n"
        "from src.evaluation.split_guard import SplitIsolationGuard\n"
        "with SplitIsolationGuard(mode='m6_development'):\n"
        "    from src.dsp.actuator_constraints_c2 import stable_seed_sha256\n"
        "    from src.dsp.adaptive_controllers_c1 import run_closed_loop_streaming_episode\n"
        "    from src.dsp.causal_wiener_m4 import compute_ism_scene_rirs\n"
        "    from src.dsp.commissioning_d1 import run_sequential_commissioning_d1\n"
        "    from src.dsp.streaming_plant_c1 import AcousticStreamingPlant, compute_mon_scene_rirs\n"
        "    from src.dsp.track_a_m6_diagnostics import build_frozen_d1_controller\n"
        "    from src.dsp.virtual_sensing_spe_m5 import generate_physical_monitor_mics\n"
        "    from src.evaluation.matched_benchmark import canonical_dict_sha256\n"
        "    from src.optimization.spatial_grids import build_spatial_point_sets\n"
        "    from src.optimization.topology_optimizer_m3 import generate_m3_topology_positions, generate_reference_mic_positions\n"
        "    from src.physics.modal_solver import RoomSpec\n"
        "    from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml\n"
        "    room = RoomSpec('R03', 'V4.0 Baseline', (4.2, 3.5, 2.8), 0.52, (0.08, 1.75, 1.40))\n"
        "    spk = SpeakerDigitalTwinV2(load_driver_from_yaml('dayton_nd91_4', vb_liters=1.10))\n"
        "    grids = build_spatial_point_sets(room, {'wall_margin_m': 0.35, 'control_grid_xy': [4, 3], 'control_heights_m': [1.05, 1.45], 'validation_grid_xy': [10, 10], 'validation_heights_m': [0.90, 1.20, 1.55]})\n"
        "    bars = generate_m3_topology_positions(room, 'boundary_frame_asym', 6)\n"
        "    refs = generate_reference_mic_positions(room, n_refs=2)\n"
        "    phys = generate_physical_monitor_mics(room, n_mics=8)\n"
        "    sc = compute_ism_scene_rirs(room, bars, refs, grids.control_coords, grids.validation_coords, fs_sim=4000, max_order=4, rir_len_s=0.16, distributed_aperture=True)\n"
        "    mon = compute_mon_scene_rirs(room, bars, phys, fs_sim=4000, max_order=4, rir_len_s=0.16)\n"
        "    rng = np.random.default_rng(stable_seed_sha256('m60_replay_audio'))\n"
        "    cal_aud = rng.standard_normal(4000 * 24)\n"
        "    ep_aud = rng.standard_normal(4000 * 2)\n"
        "    cal = run_sequential_commissioning_d1(room, bars, grids.control_coords, sc, mon, spk, cal_aud, spe_method='M3_multisine_bayesian_rir', n_cal_points=6, spe_probe_s_per_pt=1.5, fs_hz=4000, ism_order=4, replicate_tag='m60_rep')\n"
        "    eff_fb = 0.05 * (10.0 ** (-18.0 / 20.0))\n"
        "    pl = AcousticStreamingPlant(sc, mon, spk, ep_aud, n_samples=1600, eval_start_sample=400, electrical_delay_us=300.0, eff_fb_gain=eff_fb, noise_seed=stable_seed_sha256('m60_rep_noise'))\n"
        "    ct = build_frozen_d1_controller(cal, spk, n_refs=pl.R, eff_fb_gain=eff_fb, block_size_samples=1, seed=stable_seed_sha256('m60_rep_ctrl'))\n"
        "    run_closed_loop_streaming_episode(pl, ct, block_size_samples=1)\n"
        "    pr = pl.export_private_state()\n"
        "    dig = canonical_dict_sha256({'S_hat_mon': cal['S_hat_mon'], 'F_hat_ref_unit': cal['F_hat_ref_unit'], 'S_hat_virt_seq': cal['S_hat_virt_seq'], 'O_rmt': cal['rmt_estimator_seq'].O, 'u_app': pr.u_volts_applied, 'x_cone_m': pr.x_cone_m, 'i_coil_a': pr.i_coil_a, 'p_res_eval': pr.p_res_eval_true, 'W': ct.W})\n"
        "    print(json.dumps(dig))\n"
    )
    return run_two_process_sha256_replay(snippet)


def run_m60_watchdog_suite(
    room: RoomSpec,
    speaker: SpeakerDigitalTwinV2,
    sc: dict[str, Any],
    mon: dict[str, np.ndarray],
    cal: dict[str, Any],
    audio: np.ndarray,
    eff_fb_gain: float = 0.05 * (10.0 ** (-18.0 / 20.0)),
    electrical_delay_us: float = 300.0,
    fs_hz: int = 4000,
) -> dict[str, Any]:
    """
    Adversarial Watchdog 3-Mode Suite on `DualRateAntiWindupBlockRLSD` + `AcousticStreamingPlant`:
      1. `reference_dropout`: 0.6 s ref dropout at t = 7.0..7.6 s
      2. `sustained_divergence`: > +3 dB divergence injected at t = 5.0 s
      3. `sustained_saturation`: sustained rail saturation surge at t = 5.0..6.2 s
    """
    N = int(14.0 * fs_hz)
    ev0 = int(6.0 * fs_hz)
    results: dict[str, Any] = {}

    # 1. Reference Dropout
    pl_drop = AcousticStreamingPlant(
        sc, mon, speaker, audio, n_samples=N, eval_start_sample=ev0,
        electrical_delay_us=electrical_delay_us, eff_fb_gain=eff_fb_gain,
        noise_seed=stable_seed_sha256("wd_drop", room.room_id),
    )
    pl_drop._x_ref_prim_noisy[:, 7 * fs_hz : int(7.6 * fs_hz)] = 0.0
    ct_drop = build_frozen_d1_controller(
        cal, speaker, n_refs=pl_drop.R, eff_fb_gain=eff_fb_gain,
        seed=stable_seed_sha256("wd_drop_c", room.room_id),
    )
    run_closed_loop_streaming_episode(pl_drop, ct_drop, block_size_samples=1)
    pr_drop = pl_drop.export_private_state()
    drop_evs = [e for e in ct_drop.watchdog.events if e["reason"] == "reference_dropout"]
    zero_bypass_ok = False
    if drop_evs:
        t_trip = int(round(drop_evs[0]["timestamp_s"] * fs_hz))
        s_a = min(N - 1, t_trip + 10)
        s_b = min(N, t_trip + int(0.5 * fs_hz))
        zero_bypass_ok = bool(s_b > s_a and np.max(np.abs(pr_drop.u_volts_applied[:, s_a:s_b])) == 0.0)
    results["reference_dropout"] = {
        "events_detected": len(drop_evs),
        "events": ct_drop.watchdog.events,
        "recovered": bool(any(e.get("recovered") for e in drop_evs)),
        "u_zero_during_bypass": zero_bypass_ok,
        "all_outputs_finite": bool(np.all(np.isfinite(pr_drop.u_volts_applied)) and np.all(np.isfinite(pr_drop.p_res_eval_true))),
        "within_full_episode_si_bounds": bool(pr_drop.actuator_telemetry["summary"]["within_si_bounds"]),
    }

    # 2. Sustained Divergence (> +3 dB): invert & amplify W at t = 5.0 s while holding CG adaptation
    # paused until watchdog detects divergence and resets W cleanly, then allow clean post-recovery adaptation.
    pl_div = AcousticStreamingPlant(
        sc, mon, speaker, audio, n_samples=N, eval_start_sample=ev0,
        electrical_delay_us=electrical_delay_us, eff_fb_gain=eff_fb_gain,
        noise_seed=stable_seed_sha256("wd_div", room.room_id),
    )
    ct_div = build_frozen_d1_controller(
        cal, speaker, n_refs=pl_div.R, eff_fb_gain=eff_fb_gain,
        seed=stable_seed_sha256("wd_div_c", room.room_id),
    )
    pl_div.reset()
    ct_div.reset()
    u_next = np.zeros((pl_div.B, 1), dtype=np.float64)
    div_fault_injected = False
    div_fault_cleared = False
    w_zero_during_bypass = False
    saved_cg_iters = ct_div.cg_iters
    for n in range(N):
        fr = pl_div.step(u_next)
        if n == 5 * fs_hz and not div_fault_injected:
            ct_div.W[:] = -4.5 * np.where(np.abs(ct_div.W) > 1e-12, ct_div.W, 0.02)
            ct_div.cg_iters = 0  # Freeze corrupted weights until watchdog trips
            div_fault_injected = True
        u_next = ct_div.step(fr)
        if div_fault_injected and (not div_fault_cleared) and ct_div._in_bypass:
            # Verify anti-windup bypass fix: W must be exact 0.0 during bypass!
            w_zero_during_bypass = bool(np.all(ct_div.W == 0.0))
            ct_div.cg_iters = saved_cg_iters
            div_fault_cleared = True
    pr_div = pl_div.export_private_state()
    div_evs = [e for e in ct_div.watchdog.events if e["reason"] == "sustained_divergence"]
    zero_div_ok = False
    if div_evs:
        t_trip = int(round(div_evs[0]["timestamp_s"] * fs_hz))
        s_a = min(N - 1, t_trip + 10)
        s_b = min(N, t_trip + int(0.5 * fs_hz))
        zero_div_ok = bool(s_b > s_a and np.max(np.abs(pr_div.u_volts_applied[:, s_a:s_b])) == 0.0)
    results["sustained_divergence"] = {
        "events_detected": len(div_evs),
        "events": ct_div.watchdog.events,
        "recovered": bool(any(e.get("recovered") for e in div_evs)),
        "w_zero_during_bypass": bool(w_zero_during_bypass),
        "u_zero_during_bypass": zero_div_ok,
        "all_outputs_finite": bool(np.all(np.isfinite(pr_div.u_volts_applied)) and np.all(np.isfinite(pr_div.p_res_eval_true))),
        "within_full_episode_si_bounds": bool(pr_div.actuator_telemetry["summary"]["within_si_bounds"]),
    }

    # 3. Sustained Saturation (>= effective QP rail / 0.96*Vmax for >= 0.50 s):
    # Inject a stuck-gain rail-saturation fault at t = 5.0 s while holding adaptation paused
    # until watchdog trips `sustained_saturation` and zeroes W, then restore clean adaptation.
    pl_sat = AcousticStreamingPlant(
        sc, mon, speaker, audio, n_samples=N, eval_start_sample=ev0,
        electrical_delay_us=electrical_delay_us, eff_fb_gain=eff_fb_gain,
        noise_seed=stable_seed_sha256("wd_sat", room.room_id),
    )
    pl_sat._x_ref_prim_noisy[:, 5 * fs_hz : int(6.5 * fs_hz)] *= 18.0
    pl_sat._d_mon_prim_noisy[:, 5 * fs_hz : int(6.5 * fs_hz)] *= 18.0
    ct_sat = build_frozen_d1_controller(
        cal, speaker, n_refs=pl_sat.R, eff_fb_gain=eff_fb_gain,
        seed=stable_seed_sha256("wd_sat_c", room.room_id),
    )
    pl_sat.reset()
    ct_sat.reset()
    u_next_sat = np.zeros((pl_sat.B, 1), dtype=np.float64)
    sat_fault_injected = False
    sat_fault_cleared = False
    saved_sat_cg = ct_sat.cg_iters
    saved_sat_aw = ct_sat.anti_windup_enabled
    for n in range(N):
        fr = pl_sat.step(u_next_sat)
        if n == 5 * fs_hz and not sat_fault_injected:
            ct_sat.W[:] = 8.0 * np.where(np.abs(ct_sat.W) > 1e-12, ct_sat.W, 0.03)
            ct_sat.cg_iters = 0
            ct_sat.anti_windup_enabled = False
            sat_fault_injected = True
        u_next_sat = ct_sat.step(fr)
        if sat_fault_injected and (not sat_fault_cleared) and ct_sat._in_bypass:
            ct_sat.cg_iters = saved_sat_cg
            ct_sat.anti_windup_enabled = saved_sat_aw
            sat_fault_cleared = True
    pr_sat = pl_sat.export_private_state()
    sat_evs = [e for e in ct_sat.watchdog.events if e["reason"] == "sustained_saturation"]
    zero_sat_ok = False
    if sat_evs:
        t_trip = int(round(sat_evs[0]["timestamp_s"] * fs_hz))
        s_a = min(N - 1, t_trip + 10)
        s_b = min(N, t_trip + int(0.5 * fs_hz))
        zero_sat_ok = bool(s_b > s_a and np.max(np.abs(pr_sat.u_volts_applied[:, s_a:s_b])) == 0.0)
    results["sustained_saturation"] = {
        "events_detected": len(sat_evs),
        "events": ct_sat.watchdog.events,
        "recovered": bool(any(e.get("recovered") for e in sat_evs)),
        "u_zero_during_bypass": zero_sat_ok,
        "all_outputs_finite": bool(np.all(np.isfinite(pr_sat.u_volts_applied)) and np.all(np.isfinite(pr_sat.p_res_eval_true))),
        "within_full_episode_si_bounds": bool(pr_sat.actuator_telemetry["summary"]["within_si_bounds"]),
    }

    all_pass = all(
        r["events_detected"] >= 1
        and r["recovered"]
        and r["u_zero_during_bypass"]
        and r["all_outputs_finite"]
        and r["within_full_episode_si_bounds"]
        for r in results.values()
    ) and bool(results["sustained_divergence"]["w_zero_during_bypass"])
    return {"scenarios": results, "all_watchdog_scenarios_pass": bool(all_pass)}


def run_m60_feedback_drift_stress(
    room: RoomSpec,
    speaker: SpeakerDigitalTwinV2,
    sc: dict[str, Any],
    mon: dict[str, np.ndarray],
    cal: dict[str, Any],
    audio: np.ndarray,
    eff_fb_gain: float = 0.05 * (10.0 ** (-18.0 / 20.0)),
    electrical_delay_us: float = 300.0,
    fs_hz: int = 4000,
) -> dict[str, Any]:
    """
    Restores C2 `+3 dB` feedback drift + dropout stress AND strengthens with `+6 dB` feedback drift
    + causal HF additive feedback perturbation on `DualRateAntiWindupBlockRLSD` + `AcousticStreamingPlant`.
    """
    N = int(14.0 * fs_hz)
    ev0 = int(6.0 * fs_hz)
    evaluator = EvaluatorC1(band_hz=(80.0, 250.0))

    # Build causal HF additive perturbation (> 300 Hz, k >= 1) on bar_to_ref
    rng = np.random.default_rng(stable_seed_sha256("hf_fb_pert", room.room_id))
    sc_hf = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in sc.items()}
    L_fb = sc_hf["bar_to_ref"].shape[2]
    sos_hp = signal.butter(4, 300.0 / (fs_hz / 2.0), btype="highpass", output="sos")
    hf_raw = signal.sosfilt(sos_hp, rng.standard_normal(sc_hf["bar_to_ref"].shape), axis=2)
    hf_raw[:, :, 0] = 0.0  # strictly causal lag >= 1
    hf_scale = 0.025 * max(float(np.max(np.abs(sc_hf["bar_to_ref"]))), 1e-6)
    hf_raw *= hf_scale / max(float(np.max(np.abs(hf_raw))), 1e-12)
    sc_hf["bar_to_ref"] = sc_hf["bar_to_ref"] + hf_raw

    cases = [
        ("plus3db_fb_and_0.5s_dropout", sc, eff_fb_gain * 1.4125),
        ("plus6db_fb_hf_add_and_0.5s_dropout", sc_hf, eff_fb_gain * 2.0),
    ]
    out: dict[str, Any] = {}
    for label, sc_use, fb_use in cases:
        pl = AcousticStreamingPlant(
            sc_use, mon, speaker, audio,
            n_samples=N, eval_start_sample=ev0,
            electrical_delay_us=electrical_delay_us, eff_fb_gain=fb_use,
            band_hz=(80.0, 250.0),
            noise_seed=stable_seed_sha256("fb_stress", room.room_id, label),
        )
        pl._x_ref_prim_noisy[:, 7 * fs_hz : int(7.5 * fs_hz)] = 0.0
        ct = build_frozen_d1_controller(
            cal, speaker, n_refs=pl.R, eff_fb_gain=eff_fb_gain,
            gamma_max=0.50, delta_mult=0.25, delta_add=0.005,
            seed=stable_seed_sha256("fb_stress_c", room.room_id, label),
        )
        run_closed_loop_streaming_episode(pl, ct, block_size_samples=1)
        pr = pl.export_private_state()
        m = evaluator.observe(pr, eval_start_sample=ev0)
        min_gm = min((t["min_gm_db"] for t in ct.projector.trace), default=60.0)
        n_proj = sum(1 for t in ct.projector.trace if t["projected"])
        out[label] = {
            "min_fullband_mimo_gm_db": round(float(min_gm), 3),
            "n_fullband_projections": int(n_proj),
            "watchdog_events": ct.watchdog.events,
            "watchdog_recovered": bool(any(e.get("recovered") for e in ct.watchdog.events)),
            "all_outputs_finite": bool(np.all(np.isfinite(pr.u_volts_applied)) and np.all(np.isfinite(pr.p_res_eval_true))),
            "within_full_episode_si_bounds": bool(m["actuator_summary"]["within_si_bounds"]),
            "max_v_peak_v": m["actuator_summary"]["max_v_peak_v"],
            "max_x_peak_mm": m["actuator_summary"]["max_x_peak_mm"],
            "max_p_active_w": m["actuator_summary"]["max_p_active_w"],
            "max_p_window_025s_peak_w": m["actuator_summary"]["max_p_window_025s_peak_w"],
            "global_dl_db": round(float(m["global_energy_atten_db"]), 3),
        }

    all_pass = all(
        r["min_fullband_mimo_gm_db"] >= 6.0
        and r["all_outputs_finite"]
        and r["within_full_episode_si_bounds"]
        for r in out.values()
    )
    return {"cases": out, "all_feedback_stress_pass": bool(all_pass)}


def run_m60_track_a_heapq_scheduler(
    speaker: SpeakerDigitalTwinV2,
    sc: dict[str, Any],
    mon: dict[str, np.ndarray],
    cal: dict[str, Any],
    audio: np.ndarray,
    *,
    eff_fb_gain: float = 0.05 * (10.0 ** (-18.0 / 20.0)),
    electrical_delay_us: float = 300.0,
    duration_s: float = 6.0,
    eval_start_s: float = 2.0,
    bg_deadline_ms: float = 16.0,
    fg_budget_us: float | None = None,
    simulate_cpu_load_factor: float = 1.0,
    dtype_str: str = "float64",
    compact_ram: bool = False,
    seed: int = 20261212,
) -> dict[str, Any]:
    """
    Authentic `heapq` discrete-event FG/BG scheduler driving `AcousticStreamingPlant` +
    `DualRateAntiWindupBlockRLSD` (`fg_step` @ 4 kHz, `BG_LAUNCH` every `bg_chunk=64`,
    `BG_COMPLETE` atomic weight swap vs stale-weight retention on deadline miss).
    Never hardcodes `foreground_blocked=False` and enforces full `[0, N)` SI bounds at `1.0x`.
    """
    fs_hz = int(sc["fs_sim"])
    N = int(round(duration_s * fs_hz))
    ev0 = int(round(eval_start_s * fs_hz))
    plant = AcousticStreamingPlant(
        sc, mon, speaker, audio, n_samples=N, eval_start_sample=ev0,
        electrical_delay_us=electrical_delay_us, eff_fb_gain=eff_fb_gain,
        band_hz=(80.0, 250.0), noise_seed=seed,
    )
    ctrl = DualRateAntiWindupBlockRLSD(
        S_hat_mon=cal["S_hat_mon"],
        S_hat_virt=cal.get("S_hat_virt_seq", cal.get("S_hat_virt")),
        F_hat_eff=eff_fb_gain * cal["F_hat_ref_unit"],
        rmt_estimator=cal.get("rmt_estimator_seq", cal.get("rmt_estimator")),
        speaker_est=speaker,
        n_refs=plant.R,
        fir_len_taps=64,
        block_size_samples=1,
        update_stride_samples=128,
        forgetting_beta=0.985,
        reg_lambda_rel=0.0035,
        effort_penalty_rel=1.0e-3,
        cg_iters=6,
        cvar_tail_alpha=0.15,
        cvar_tail_weight=0.0,
        actuator_mode="state_space_excursion_qp",
        robust_x_ratio=0.90,
        robust_v_ratio=0.95,
        slew_penalty_lambda=0.05,
        fs_hz=fs_hz,
        band_hz=(80.0, 250.0),
        gamma_max=0.50,
        delta_mult=0.25,
        delta_add=0.005,
        dtype_str=dtype_str,
        compact_ram=compact_ram,
        anti_windup_enabled=True,
        anti_windup_gain=18.0,
        seed=seed + 17,
    )
    plant.reset()
    ctrl.reset()

    dt_us = 1e6 / float(fs_hz)
    fg_budget = dt_us if fg_budget_us is None else float(fg_budget_us)
    bg_deadline_us = float(bg_deadline_ms) * 1e3
    bg_chunk = ctrl.bg_chunk

    x_ring = np.zeros((plant.R, bg_chunk), dtype=np.float64)
    p_ring = np.zeros((plant.E, bg_chunk), dtype=np.float64)
    u_ring = np.zeros((plant.B, bg_chunk), dtype=np.float64)
    uc_ring = np.zeros((plant.B, bg_chunk), dtype=np.float64)
    ring_pos = 0

    fg_times_us: list[float] = []
    bg_times_ms: list[float] = []
    fg_overruns = 0
    bg_jobs_launched = 0
    bg_commits = 0
    bg_deadline_misses = 0
    stale_weight_steps = 0
    bg_stale_active = False

    u_hold = np.zeros((plant.B, 1), dtype=np.float64)
    u_cmd_hold = np.zeros((plant.B, 1), dtype=np.float64)
    u_next = np.zeros((plant.B, 1), dtype=np.float64)
    u_cmd_prev = np.zeros((plant.B, 1), dtype=np.float64)
    u_cmd_next = np.zeros((plant.B, 1), dtype=np.float64)

    ev_seq = 0
    pq: list[tuple[float, int, int, str, Any]] = []
    heapq.heappush(pq, (0.0, 0, ev_seq, "FG_TICK", 0))
    ev_seq += 1

    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024.0 ** 2)
    tracemalloc.start()
    try:
        while pq:
            t_now, _prio, _eid, etype, payload = heapq.heappop(pq)
            if etype == "FG_TICK":
                sample_idx = int(payload)
                if sample_idx >= N:
                    continue

                u_apply = u_next
                u_cmd_applied = u_cmd_next
                frame = plant.step(u_apply)

                t0 = time.perf_counter_ns()
                u_cand = ctrl.fg_step(frame)
                t1 = time.perf_counter_ns()
                fg_us = ((t1 - t0) / 1e3) * float(simulate_cpu_load_factor)
                fg_times_us.append(fg_us)

                if fg_us > fg_budget:
                    fg_overruns += 1
                    u_next = u_hold.copy()
                    u_cmd_next = u_cmd_hold.copy()
                else:
                    u_next = u_cand
                    u_hold = u_cand.copy()
                    u_cmd_next = ctrl._last_u_cmd[:, :1].copy()
                    u_cmd_hold = u_cmd_next.copy()

                if bg_stale_active:
                    stale_weight_steps += 1

                x_ring[:, ring_pos] = frame.x_ref_meas[:, 0]
                p_ring[:, ring_pos] = frame.p_mon_meas[:, 0]
                u_ring[:, ring_pos] = frame.u_applied_prev[:, 0]
                uc_ring[:, ring_pos] = u_cmd_applied[:, 0]
                ring_pos += 1

                if ring_pos >= bg_chunk:
                    ring_pos = 0
                    chunk_x_util = float(ctrl._chunk_max_x_util)
                    ctrl._chunk_max_x_util = 0.0
                    heapq.heappush(
                        pq,
                        (
                            t_now + 1.0,
                            1,
                            ev_seq,
                            "BG_LAUNCH",
                            (
                                x_ring.copy(),
                                p_ring.copy(),
                                u_ring.copy(),
                                uc_ring.copy(),
                                chunk_x_util,
                                (sample_idx + 1) / float(fs_hz),
                                t_now + bg_deadline_us,
                            ),
                        ),
                    )
                    ev_seq += 1

                if sample_idx + 1 < N:
                    heapq.heappush(pq, ((sample_idx + 1) * dt_us, 0, ev_seq, "FG_TICK", sample_idx + 1))
                    ev_seq += 1

            elif etype == "BG_LAUNCH":
                bx, bp, bu, buc, cxu, ts_s, t_deadline = payload
                bg_jobs_launched += 1
                tb0 = time.perf_counter_ns()
                W_cand, in_bypass, diag = ctrl.run_bg_job(
                    bx, bp, bu, cxu, ts_s, ctrl.W.copy(), bg_u_cmd=buc,
                )
                tb1 = time.perf_counter_ns()
                bg_us = ((tb1 - tb0) / 1e3) * float(simulate_cpu_load_factor)
                bg_times_ms.append(bg_us / 1e3)
                heapq.heappush(
                    pq,
                    (t_now + bg_us, 2, ev_seq, "BG_COMPLETE", (W_cand, in_bypass, diag, t_deadline)),
                )
                ev_seq += 1

            elif etype == "BG_COMPLETE":
                W_cand, in_bypass, diag, t_deadline = payload
                if t_now <= t_deadline:
                    ctrl.commit_bg_job(
                        W_cand, in_bypass, commit_weights=True,
                        updated_weights=bool(diag.get("updated_weights", False)),
                    )
                    if diag.get("updated_weights") or in_bypass:
                        bg_commits += 1
                    bg_stale_active = False
                else:
                    ctrl.commit_bg_job(W_cand, in_bypass, commit_weights=False, updated_weights=False)
                    bg_deadline_misses += 1
                    bg_stale_active = True

        _, peak_heap_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    rss_after_mb = proc.memory_info().rss / (1024.0 ** 2)
    priv = plant.export_private_state()
    ev = EvaluatorC1(band_hz=(80.0, 250.0))
    met = ev.observe(priv, eval_start_sample=ev0)
    act_s = met["actuator_summary"]
    fg_arr = np.asarray(fg_times_us, dtype=np.float64)
    bg_arr = np.asarray(bg_times_ms, dtype=np.float64) if bg_times_ms else np.zeros(1, dtype=np.float64)

    return {
        "scheduler_type": "track_a_true_discrete_event_heapq",
        "hardware_scope_note": "Host Python timing, tracemalloc, and process RSS ONLY; HARDWARE_MCU_TIMING = NOT VERIFIED.",
        "dtype": dtype_str,
        "compact_ram": compact_ram,
        "fs_hz": fs_hz,
        "n_samples_run": N,
        "fg_budget_us": round(fg_budget, 2),
        "fg_mean_us": round(float(np.mean(fg_arr)), 3),
        "fg_p95_us": round(float(np.percentile(fg_arr, 95.0)), 3),
        "fg_p99_us": round(float(np.percentile(fg_arr, 99.0)), 3),
        "fg_max_us": round(float(np.max(fg_arr)), 3),
        "fg_overruns": int(fg_overruns),
        "foreground_blocked_measured": bool(fg_overruns > 0),
        "bg_deadline_ms": float(bg_deadline_ms),
        "bg_jobs_launched": int(bg_jobs_launched),
        "bg_commits": int(bg_commits),
        "bg_deadline_misses": int(bg_deadline_misses),
        "stale_weight_steps": int(stale_weight_steps),
        "bg_mean_ms": round(float(np.mean(bg_arr)), 3),
        "bg_p99_ms": round(float(np.percentile(bg_arr, 99.0)), 3),
        "bg_max_ms": round(float(np.max(bg_arr)), 3),
        "streaming_ram_kb": round(ctrl.estimate_streaming_ram_bytes() / 1024.0, 2),
        "tracemalloc_peak_kb": round(peak_heap_bytes / 1024.0, 2),
        "process_rss_before_mb": round(rss_before_mb, 2),
        "process_rss_after_mb": round(rss_after_mb, 2),
        "global_dl_db": round(float(met["global_energy_atten_db"]), 3),
        "worst_p05_amp_db": round(float(met["worst_tail_5pct_amp_db"]), 3),
        "all_outputs_finite": bool(np.all(np.isfinite(priv.u_volts_applied)) and np.all(np.isfinite(priv.p_res_eval_true))),
        "within_full_episode_si_bounds": bool(act_s["within_si_bounds"]),
        "max_v_peak_v": act_s["max_v_peak_v"],
        "max_x_peak_mm": act_s["max_x_peak_mm"],
        "max_p_active_w": act_s["max_p_active_w"],
        "max_p_window_025s_peak_w": act_s["max_p_window_025s_peak_w"],
    }
