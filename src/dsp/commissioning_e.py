"""
commissioning_e.py
Phase E0 (BUG-053 Fix) — Architecture-Aware Measurement-Based Commissioning & Broadband
30-1000 Hz RMT Virtual Sensing (Zero `0.98`/`0.96` Truth Scaling or Raw `d_ctrl` Leaks).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.dsp.commissioning_c2 import select_spatial_subset_indices
from src.dsp.commissioning_d1 import run_physical_spe_d1
from src.dsp.fractional_delay import CausalFractionalDelay
from src.dsp.streaming_plant_c1 import _misalignment_db
from src.dsp.virtual_sensing_spe_m5 import (
    RemoteMicrophoneEstimator,
    calibrate_rmt_observation_filter,
    evaluate_rmt_heldout_nmse,
)
from src.evaluation.contract_d1 import ControllerPublicModel
from src.physics.interface_models_d1.arch_bundle_e import ArchPlantBundle


PRIORITY_BANDS_HZ: tuple[tuple[str, float, float], ...] = (
    ("30-80", 30.0, 80.0),
    ("80-250", 80.0, 250.0),
    ("250-500", 250.0, 500.0),
    ("500-1000", 500.0, 1000.0),
)


def run_arch_commissioning_e(
    bundle: ArchPlantBundle,
    cal_scene: dict[str, Any],
    spe_method: str = "M3_multisine_bayesian_rir",
    n_cal_points: int = 24,
    fs_hz: int = 4000,
    band_hz: tuple[float, float] = (30.0, 1000.0),
    f_band_focus: tuple[float, float] = (30.0, 1000.0),
    out_of_band_rel_amp: float = 0.35,
    rmt_filter_len: int = 32,
    spe_probe_s_per_pt: float = 3.1,
    pos_jitter_m: float = 0.015,
    orientation_gain_err_db: float = 0.6,
    clock_offset_samples_max: float = 0.25,
    spe_mic_snr_db: float = 15.0,
    roving_mic_snr_db: float = 18.0,
    seed_tag: str = "e0_comm",
) -> dict[str, Any]:
    """
    Execute measurement-based commissioning for any `ArchPlantBundle`:
      1. Derives per-channel safe probe voltages `probe_v_rms_b` bounded by each
         channel's own `v_lim_pk_bf` (e.g., ND65-4 0.85 headroom vs ND91-4 vs DAEX32).
      2. Runs broadband (`30-1000 Hz`) physical-SNR SPE on wall monitors & reference feedback.
      3. Visits roving control points with `1.5 cm` jitter, `0.6 dB` orientation error, and
         `+-0.25 sample` clock offset using `bundle.evaluate_secondary_rir_at_points(...)`
         (including mutual coupling, cavity coupling, plate modes, and interface operator).
      4. Calibrates broadband (`30-1000 Hz`) causal RMT observation filter `O_filter` on a
         disjoint calibration scene `cal_scene` (`d_mon`, perturbed `d_ctrl`).
    """
    seed = stable_seed_sha256(
        "commissioning_e0", bundle.room.room_id, bundle.arch_id, n_cal_points, bundle.n_channels, seed_tag,
    )
    rng = np.random.default_rng(seed)

    M_c = bundle.ctrl_coords.shape[0]
    m_req = min(int(n_cal_points), M_c)
    sel_idx = select_spatial_subset_indices(bundle.ctrl_coords, m_req)
    ctrl_sub = bundle.ctrl_coords[sel_idx]
    M_sel = ctrl_sub.shape[0]
    B = bundle.n_channels
    E = bundle.mon_coords.shape[0]
    L_rir = bundle.L_rir

    # Per-channel safe probe voltage RMS (never exceeds channel voltage ceiling)
    f_mask = (bundle.freqs_rir >= band_hz[0]) & (bundle.freqs_rir <= band_hz[1])
    if np.any(f_mask):
        v_ceil_b = np.min(bundle.v_lim_pk_bf[:, f_mask], axis=1)
    else:
        v_ceil_b = np.min(bundle.v_lim_pk_bf, axis=1)
    probe_v_rms_b = np.minimum(1.5, 0.45 * v_ceil_b)

    # 1. Permanent wall monitor SPE + reference feedback SPE
    spe_mon = run_physical_spe_d1(
        bundle.g_mon_rir,
        method=spe_method,
        fs_hz=fs_hz,
        duration_s=spe_probe_s_per_pt,
        mic_output_snr_db=spe_mic_snr_db,
        band_hz=band_hz,
        probe_v_rms=probe_v_rms_b,
        rt60_prior_s=bundle.room.rt60_s,
        seed=seed + 1,
        f_band_focus=f_band_focus,
        out_of_band_rel_amp=out_of_band_rel_amp,
    )
    spe_fb = run_physical_spe_d1(
        bundle.f_ref_rir,
        method=spe_method,
        fs_hz=fs_hz,
        duration_s=spe_probe_s_per_pt,
        mic_output_snr_db=spe_mic_snr_db,
        band_hz=band_hz,
        probe_v_rms=probe_v_rms_b,
        rt60_prior_s=bundle.room.rt60_s,
        seed=seed + 2,
        f_band_focus=f_band_focus,
        out_of_band_rel_amp=out_of_band_rel_amp,
    )
    F_hat_ref = spe_fb["S_hat"].copy()
    F_hat_ref[:, :, 0] = 0.0

    # 2. Sequential roving calibration mic over selected control points using architecture physics
    dims = np.asarray(bundle.room.dimensions_m, dtype=np.float64)
    jitter = rng.normal(0.0, pos_jitter_m / np.sqrt(3.0), size=ctrl_sub.shape)
    ctrl_visited = np.clip(ctrl_sub + jitter, 0.12, dims[None, :] - 0.12)
    orient_gains = 10.0 ** (rng.normal(0.0, orientation_gain_err_db / 2.0, size=M_sel) / 20.0)
    clock_offsets_s = rng.uniform(-clock_offset_samples_max, clock_offset_samples_max, size=M_sel)

    S_virt_pert = bundle.evaluate_secondary_rir_at_points(
        ctrl_visited,
        fs_hz=fs_hz,
        max_order=bundle.max_order,
        orient_gains=orient_gains,
        clock_offsets_s=clock_offsets_s,
        elec_delay_us=bundle.electronics_delay_us,
    )

    S_virt_seq_hat = np.zeros((M_sel, B, L_rir), dtype=np.float64)
    probe_dur_actual = spe_probe_s_per_pt
    for v in range(M_sel):
        spe_v = run_physical_spe_d1(
            S_virt_pert[v : v + 1],
            method=spe_method,
            fs_hz=fs_hz,
            duration_s=spe_probe_s_per_pt,
            mic_output_snr_db=roving_mic_snr_db,
            band_hz=band_hz,
            probe_v_rms=probe_v_rms_b,
            rt60_prior_s=bundle.room.rt60_s,
            seed=seed + 100 + v,
            f_band_focus=f_band_focus,
            out_of_band_rel_amp=out_of_band_rel_amp,
        )
        S_virt_seq_hat[v] = spe_v["S_hat"][0]
        probe_dur_actual = float(spe_v["duration_s"])

    spe_seq_err = _misalignment_db(bundle.g_ctrl_rir[sel_idx], S_virt_seq_hat, fs_hz=fs_hz, band_hz=band_hz)

    # 3. Broadband (30-1000 Hz) RMT observation filter calibration on disjoint `cal_scene`
    d_mon_cal = np.asarray(cal_scene["d_mon"], dtype=np.float64)
    d_ctrl_cal_true = np.asarray(cal_scene["d_ctrl"][sel_idx], dtype=np.float64)
    N_cal = d_mon_cal.shape[1]
    N_fit = int(0.65 * N_cal)

    d_ctrl_cal_meas = np.zeros((M_sel, N_cal), dtype=np.float64)
    for v in range(M_sel):
        sig_v = d_ctrl_cal_true[v] * orient_gains[v]
        if abs(clock_offsets_s[v]) > 1e-4:
            fd_clk = CausalFractionalDelay(max(0.0, float(clock_offsets_s[v]) * (1e6 / float(fs_hz))), fs_hz)
            sig_v = fd_clk.apply(sig_v)
        noise_v = rng.standard_normal(N_cal) * (max(float(np.std(sig_v)), 1e-12) * (10.0 ** (-45.0 / 20.0)))
        d_ctrl_cal_meas[v] = sig_v + noise_v

    mon_std = max(float(np.std(d_mon_cal)), 1e-12) * (10.0 ** (-45.0 / 20.0))
    d_mon_cal_meas = d_mon_cal + rng.standard_normal(d_mon_cal.shape) * mon_std

    cal_rmt = calibrate_rmt_observation_filter(
        d_mon_cal_meas[:, :N_fit],
        d_ctrl_cal_meas[:, :N_fit],
        filter_len=rmt_filter_len,
        fs_sim=fs_hz,
        band_hz=band_hz,
    )
    rmt_est: RemoteMicrophoneEstimator = cal_rmt["estimator"]
    rmt_ev_broad = evaluate_rmt_heldout_nmse(
        rmt_est, d_mon_cal_meas[:, N_fit:], d_ctrl_cal_true[:, N_fit:], fs_sim=fs_hz, band_hz=band_hz,
    )
    per_band_nmse: dict[str, float] = {}
    for b_name, f_lo, f_hi in PRIORITY_BANDS_HZ:
        ev_b = evaluate_rmt_heldout_nmse(
            rmt_est, d_mon_cal_meas[:, N_fit:], d_ctrl_cal_true[:, N_fit:], fs_sim=fs_hz, band_hz=(f_lo, f_hi),
        )
        per_band_nmse[b_name] = float(ev_b["heldout_global_nmse_db"])

    public_model = ControllerPublicModel(
        calibration_mode=f"commissioned_e0_{spe_method}",
        G_hat_mon=np.ascontiguousarray(spe_mon["S_hat"], dtype=np.float64),
        G_hat_ctrl=np.ascontiguousarray(S_virt_seq_hat, dtype=np.float64),
        F_hat_ref=np.ascontiguousarray(F_hat_ref, dtype=np.float64),
        rmt_O_filter=np.ascontiguousarray(cal_rmt["O_filter"], dtype=np.float64),
        model_uncertainty_rel=0.15,
        geometry_assumptions={
            "room_id": bundle.room.room_id,
            "arch_id": bundle.arch_id,
            "n_cal_points": M_sel,
            "band_hz": list(band_hz),
            "f_band_focus": list(f_band_focus),
        },
    )

    return {
        "public_model": public_model,
        "rmt_estimator": rmt_est,
        "selected_indices": sel_idx,
        "probe_v_rms_b": probe_v_rms_b,
        "audit": {
            "arch_id": bundle.arch_id,
            "room_id": bundle.room.room_id,
            "spe_method": spe_method,
            "n_cal_points": M_sel,
            "probe_s_per_pt": round(probe_dur_actual, 3),
            "probe_v_rms_min": round(float(np.min(probe_v_rms_b)), 4),
            "probe_v_rms_max": round(float(np.max(probe_v_rms_b)), 4),
            "wall_monitor_spe_modal_db": spe_mon["modal_misalign_db"],
            "feedback_spe_modal_db": spe_fb["modal_misalign_db"],
            "roving_spe_rir_db": spe_seq_err["rir_misalign_db"],
            "roving_spe_modal_db": spe_seq_err["modal_misalign_db"],
            "rmt_heldout_nmse_30_1000_db": rmt_ev_broad["heldout_global_nmse_db"],
            "rmt_heldout_worst_mic_db": rmt_ev_broad["heldout_worst_mic_nmse_db"],
            "rmt_per_band_nmse_db": per_band_nmse,
        },
    }


def reconstruct_train_d_ctrl_hat(
    rmt_estimator: RemoteMicrophoneEstimator,
    d_mon_meas_train: np.ndarray,
) -> np.ndarray:
    """
    Reconstruct virtual control-grid primary disturbance strictly from measured wall monitor
    audio `[0, N_tr)` via RMT `O_filter` (NEVER touches `sc["d_ctrl"]`!).
    """
    return np.ascontiguousarray(rmt_estimator.estimate_virtual_primary(d_mon_meas_train), dtype=np.float64)


def assert_no_truth_rir_leak(
    public_model: ControllerPublicModel,
    bundle: ArchPlantBundle,
    selected_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Programmatic `BUG-053` guard verifying `ControllerPublicModel` was genuinely commissioned:
      - `calibration_mode` starts with `"commissioned_"`
      - `rmt_O_filter` is present and finite
      - `G_hat_ctrl`, `G_hat_mon`, `F_hat_ref` are neither exact copies nor constant `0.98`/`0.96`
        scaled versions of ground-truth RIRs.
    """
    if not str(public_model.calibration_mode).startswith("commissioned_"):
        raise AssertionError(f"Non-commissioned calibration_mode={public_model.calibration_mode!r}")
    if public_model.rmt_O_filter is None or not np.all(np.isfinite(public_model.rmt_O_filter)):
        raise AssertionError("rmt_O_filter missing or non-finite in ControllerPublicModel")

    g_ctrl_true = bundle.g_ctrl_rir if selected_indices is None else bundle.g_ctrl_rir[selected_indices]
    checks = [
        ("G_hat_ctrl", public_model.G_hat_ctrl, g_ctrl_true, (1.0, 0.98)),
        ("G_hat_mon", public_model.G_hat_mon, bundle.g_mon_rir, (1.0, 0.98)),
        ("F_hat_ref", public_model.F_hat_ref, bundle.f_ref_rir, (1.0, 0.96)),
    ]
    ratios: dict[str, float] = {}
    for name, est, truth, forbidden_scales in checks:
        if est.shape != truth.shape:
            raise AssertionError(f"{name} shape mismatch: {est.shape} vs {truth.shape}")
        t_norm = max(float(np.linalg.norm(truth)), 1e-30)
        min_rel = min(float(np.linalg.norm(est - s * truth)) / t_norm for s in forbidden_scales)
        ratios[name] = round(min_rel, 6)
        if min_rel <= 1e-4:
            raise AssertionError(f"Truth RIR leak detected on {name}: min_rel_diff_vs_scaled={min_rel:.3e}")

    return {"passed": True, "min_rel_diff_vs_truth_or_scaled": ratios}
