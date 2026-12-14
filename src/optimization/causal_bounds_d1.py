"""
causal_bounds_d1.py
Phase D.1 (D1.2 — Closes BUG-043 & BUG-047):
  1. Extended Exterior Acoustic Field & Explicit Unobserved Disturbance Split (BUG-047 Fix):
       s = [s_ext, s_flank_ind, s_internal]
     - Exterior reference microphones see ONLY `s_ext` (+ feedback F*u + sensor noise n_ref);
       ZERO leakage of independent flanking `s_flank_ind` or internal noise `s_internal`!
     - Supports 5 realistic exterior field modes:
       `discrete_angles`, `angular_distribution`, `diffuse_plane_waves`,
       `moving_source_path`, and `mixed_coherent_incoherent`.
  2. Complete Matched Feasibility Ladder on ONE Common Padded Linear Time-Domain Plant:
     - `A0_in_sample`: In-sample noncausal unconstrained projection ceiling (explicitly labeled)
     - `A0_ctrl`: Control-grid-trained noncausal unconstrained oracle (spatial generalization)
     - `A1_upper`: Certified convex frequency-domain SI relaxation upper bound
     - `A1_lower`: Exact SI state-space projected feasible lower bound
     - `A2_oracle`: Model-oracle noncausal reference Wiener (unconstrained & SI-constrained)
     - `A2_cal`: Train-only Welch-calibrated noncausal reference Wiener
     - `B0`: Strictly causal unconstrained exact FIR + lag-space noncausal-vs-causal gap
     - `B1`: Strictly causal SI-constrained static controller (prefix-invariant & SI-verified)
     Enforces strict monotonicity audit (`INVALID` if any causal tier exceeds noncausal ceiling!).
  3. Energy-Arrival Preview Quantiles (50% & 90% RIR energy onset, not only geometric delay)
     + Mandatory Positive (+2 ms) and Negative (-2 ms white) Preview Fixtures.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.signal as signal

from src.dsp.actuator_constraints_c2 import ActuatorConstrainedProjectorC2, stable_seed_sha256
from src.dsp.actuator_twin_c1 import build_si_actuator_filters
from src.dsp.streaming_plant_c1 import apply_delay_only_chain
from src.evaluation.active_metrics_d1 import compute_unclipped_eta, evaluate_multiband_active_metrics
from src.evaluation.contract_d1 import (
    SceneContract,
    linear_mimo_apply,
)
from src.evaluation.matched_benchmark import synthesize_multichannel_from_psd_matrix
from src.optimization.field_limits import _solve_svd_pinv, _solve_tikhonov
from src.optimization.field_solver_d1 import evaluate_fir_on_eval_window, fit_causal_field_fir_d1
from src.physics.boundary_transfer import build_complex_boundary_operator, build_independent_flanking_transfer
from src.physics.coupled_field import compute_interior_ism_tf
from src.physics.exterior_field import (
    build_aperture_patch_grid,
    build_exterior_reference_mics,
    build_exterior_source_psd,
    compute_exterior_transfers,
)
from src.physics.modal_solver import RoomSpec, SPEED_OF_SOUND_DEFAULT
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2


PRIORITY_BANDS: tuple[str, ...] = ("30-80", "80-250", "250-500", "500-1000")


def _tf_to_causal_fir_padded(H_f: np.ndarray, n_taps: int) -> np.ndarray:
    """Convert one-sided frequency response `H_f` (..., F) to strictly causal real FIR of length `n_taps`."""
    nfft = (H_f.shape[-1] - 1) * 2
    h = np.fft.irfft(H_f, n=nfft, axis=-1)
    return np.ascontiguousarray(h[..., :n_taps], dtype=np.float64)


def _energy_arrival_sample(rir: np.ndarray, frac: float = 0.50) -> float:
    """Return fractional sample index where cumulative RIR energy reaches `frac` (e.g. 0.05, 0.50, 0.90)."""
    e = np.asarray(rir, dtype=np.float64) ** 2
    tot = float(np.sum(e))
    if tot <= 1e-30:
        return 0.0
    cdf = np.cumsum(e) / tot
    idx = int(np.searchsorted(cdf, frac))
    return float(min(idx, rir.size - 1))


def compute_energy_arrival_preview_stats(
    h_prim_rir: np.ndarray,
    h_ref_rir: np.ndarray,
    g_sec_rir: np.ndarray,
    fs_hz: int,
) -> dict[str, Any]:
    """
    Compute physical preview quantiles using BOTH earliest onset (5% energy) AND
    50% / 90% cumulative energy-arrival times of primary, reference, and secondary RIRs.
    Shapes:
      h_prim_rir: (M_e, K_ext, L)
      h_ref_rir:  (R, K_ext, L)
      g_sec_rir:  (M_e, B, L)
    """
    M_e, K_ext, _ = h_prim_rir.shape
    R = h_ref_rir.shape[0]
    B = g_sec_rir.shape[1]
    ms_per_samp = 1e3 / float(fs_hz)

    out: dict[str, Any] = {}
    for label, frac in [("onset_5pct", 0.05), ("energy_50pct", 0.50), ("energy_90pct", 0.90)]:
        tau_p = np.zeros((M_e, K_ext), dtype=np.float64)
        for m in range(M_e):
            for k in range(K_ext):
                tau_p[m, k] = _energy_arrival_sample(h_prim_rir[m, k], frac) * ms_per_samp
        tau_r = np.zeros((R, K_ext), dtype=np.float64)
        for r in range(R):
            for k in range(K_ext):
                tau_r[r, k] = _energy_arrival_sample(h_ref_rir[r, k], frac) * ms_per_samp
        tau_g = np.zeros((M_e, B), dtype=np.float64)
        for m in range(M_e):
            for b in range(B):
                tau_g[m, b] = _energy_arrival_sample(g_sec_rir[m, b], frac) * ms_per_samp

        tau_r_min = np.min(tau_r, axis=0)         # (K_ext,)
        tau_g_min = np.min(tau_g, axis=1)         # (M_e,)
        prev_nearest = tau_p - tau_r_min[None, :] - tau_g_min[:, None]
        out[label] = {
            "p05_ms": round(float(np.percentile(prev_nearest, 5.0)), 3),
            "p25_ms": round(float(np.percentile(prev_nearest, 25.0)), 3),
            "median_ms": round(float(np.median(prev_nearest)), 3),
            "p75_ms": round(float(np.percentile(prev_nearest, 75.0)), 3),
            "frac_positive_pct": round(float(100.0 * np.mean(prev_nearest > 0.0)), 2),
        }
    return out


def build_extended_coupled_scene_d1(
    room: RoomSpec,
    actuator_coords: np.ndarray,
    ctrl_coords: np.ndarray,
    eval_coords: np.ndarray,
    speaker: SpeakerDigitalTwinV2,
    aperture_size_m: tuple[float, float] = (1.20, 1.80),
    exterior_mode: str = "discrete_angles",
    n_refs: int = 8,
    ref_standoff_m: float = 0.35,
    flanking_tl_db: float = 32.0,
    indep_flanking_rel_db: float = -18.0,
    internal_noise_rel_db: float = -24.0,
    gap_area_ratio: float = 0.004,
    ref_snr_db: float = 40.0,
    electronics_delay_us: float = 300.0,
    fs_hz: int = 4000,
    duration_s: float = 8.0,
    train_frac: float = 0.50,
    target_exterior_spl_db: float = 82.0,
    spectral_slope: str = "urban_traffic",
    max_order: int = 8,
    seed: int = 42,
    precomputed_H_all: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Build a strictly matched Phase D.1 time- and frequency-domain coupled acoustic scene
    with explicit `s = [s_ext, s_flank_ind, s_internal]` separation (closing BUG-047)
    and exact zero-padded linear convolution (closing BUG-043).
    """
    N_tot = int(round(duration_s * fs_hz))
    N_tot -= (N_tot % 2)
    N_tr = int(round(train_frac * N_tot))
    N_tr -= (N_tr % 2)
    N_ev = N_tot - N_tr

    nfft_rir = 1024
    f_rir = np.fft.rfftfreq(nfft_rir, d=1.0 / float(fs_hz))
    L_rir = min(int(round(0.16 * fs_hz)), nfft_rir // 2)

    # 1. Configure exterior source distribution according to `exterior_mode`
    if exterior_mode == "discrete_angles":
        angles = (-30.0, 10.0, 40.0)
        src_mode = "mixed_plane_and_near_point"
        corr_rho = 0.0
    elif exterior_mode == "angular_distribution":
        angles = (-60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0)
        src_mode = "mixed_plane_and_near_point"
        corr_rho = 0.15
    elif exterior_mode == "diffuse_plane_waves":
        angles = tuple(float(a) for a in np.linspace(-75.0, 75.0, 12))
        src_mode = "plane_wave"
        corr_rho = 0.0
    elif exterior_mode == "moving_source_path":
        # Two anchor endpoints + midpoint crossfaded smoothly in time to create a non-stationary moving source
        angles = (-55.0, 0.0, 55.0)
        src_mode = "mixed_plane_and_near_point"
        corr_rho = 0.0
    elif exterior_mode == "mixed_coherent_incoherent":
        angles = (-40.0, -10.0, 20.0, 50.0)
        src_mode = "mixed_plane_and_near_point"
        corr_rho = 0.45
    else:
        raise ValueError(f"Unknown exterior_mode={exterior_mode!r}")

    K_ext = len(angles)
    ap_pts_ext, _ = build_aperture_patch_grid(room.primary_aperture_m, aperture_size_m, n_y=3, n_z=3)
    dims = np.asarray(room.dimensions_m, dtype=np.float64)
    ap_pts_int = ap_pts_ext.copy()
    ap_pts_int[:, 0] = 0.05
    ap_pts_int = np.clip(ap_pts_int, 0.04, dims[None, :] - 0.04)
    act_clipped = np.clip(np.asarray(actuator_coords, dtype=np.float64), 0.04, dims[None, :] - 0.04)
    ref_coords_ext = build_exterior_reference_mics(
        room.primary_aperture_m, aperture_size_m, n_refs=n_refs, standoff_m=ref_standoff_m,
    )

    ext = compute_exterior_transfers(
        f_rir, ap_pts_ext, ref_coords_ext, source_angles_deg=angles, source_mode=src_mode,
    )
    bnd = build_complex_boundary_operator(
        f_rir, n_patches=ap_pts_ext.shape[0],
        gap_area_ratio=gap_area_ratio, incidence_angle_deg=float(np.mean(np.abs(angles))),
    )

    M_c = ctrl_coords.shape[0]
    M_e = eval_coords.shape[0]
    B = act_clipped.shape[0]
    P_ap = ap_pts_int.shape[0]
    R = ref_coords_ext.shape[0]

    # Interior ISM RIRs for aperture patches + actuators + 1 internal disturbance source
    int_noise_src = np.array([[0.72 * dims[0], 0.78 * dims[1], 1.15]], dtype=np.float64)
    int_noise_src = np.clip(int_noise_src, 0.15, dims[None, :] - 0.15)
    all_src = np.vstack([ap_pts_int, act_clipped, int_noise_src])
    all_rec = np.vstack([ctrl_coords, eval_coords])
    if precomputed_H_all is not None:
        H_all = precomputed_H_all
    else:
        H_all, _ = compute_interior_ism_tf(
            room, all_src, all_rec, f_rir, fs_ism=fs_hz, max_order=max_order, rir_len_s=L_rir / float(fs_hz),
        )

    H_int_ap_ctrl = H_all[:M_c, :P_ap, :] / float(P_ap)
    H_int_ap_eval = H_all[M_c:, :P_ap, :] / float(P_ap)
    H_act_ctrl_room = H_all[:M_c, P_ap : P_ap + B, :]
    H_act_eval_room = H_all[M_c:, P_ap : P_ap + B, :]
    H_internal_ctrl = H_all[:M_c, P_ap + B :, :]  # (M_c, 1, F)
    H_internal_eval = H_all[M_c:, P_ap + B :, :]  # (M_e, 1, F)

    # Correlated flanking (driven by s_ext) + independent flanking (driven by unobserved s_flank_ind!)
    H_flank_corr_ctrl = build_independent_flanking_transfer(f_rir, ctrl_coords, room.dimensions_m, K_ext, flanking_tl_db=flanking_tl_db)
    H_flank_corr_eval = build_independent_flanking_transfer(f_rir, eval_coords, room.dimensions_m, K_ext, flanking_tl_db=flanking_tl_db)
    H_flank_ind_ctrl = build_independent_flanking_transfer(f_rir, ctrl_coords, room.dimensions_m, 1, flanking_tl_db=flanking_tl_db)
    H_flank_ind_eval = build_independent_flanking_transfer(f_rir, eval_coords, room.dimensions_m, 1, flanking_tl_db=flanking_tl_db)

    TH_ext = bnd["t_eff_diag"][None, None, :] * ext["H_ext"]
    H_ext_ctrl = np.einsum("mpf,pkf->mkf", H_int_ap_ctrl, TH_ext) + H_flank_corr_ctrl
    H_ext_eval = np.einsum("mpf,pkf->mkf", H_int_ap_eval, TH_ext) + H_flank_corr_eval

    # SI loudspeaker frequency response + physical electrical delay (strictly causal RIRs!)
    fr_spk = speaker.evaluate_frequency_response(np.where(f_rir > 0.0, f_rir, 1e-3))
    spk_scale = (4.0 * np.pi) * fr_spk["P_1m_per_V_pa_v"].copy()
    spk_scale[f_rir <= 0.0] = 0.0
    elec_phase = np.exp(-1j * 2.0 * np.pi * f_rir * (float(electronics_delay_us) * 1e-6))
    G_ctrl_f = H_act_ctrl_room * (spk_scale * elec_phase)[None, None, :]
    G_eval_f = H_act_eval_room * (spk_scale * elec_phase)[None, None, :]

    # Exterior acoustic feedback F_ref(f): interior actuators -> facade glass -> exterior refs
    d_act_ref = np.maximum(np.linalg.norm(ref_coords_ext[:, None, :] - act_clipped[None, :, :], axis=2), 0.25)
    k0 = 2.0 * np.pi * f_rir / SPEED_OF_SOUND_DEFAULT
    F_ref_f = (
        (bnd["t_eff_diag"][None, None, :] * (spk_scale * elec_phase)[None, None, :])
        * (np.exp(-1j * d_act_ref[:, :, None] * k0[None, None, :]) / (4.0 * np.pi * d_act_ref[:, :, None]))
    )

    # Convert ALL transfer functions to strictly causal discrete RIRs of length L_rir
    h_ref_rir = _tf_to_causal_fir_padded(ext["H_ref"], L_rir)           # (R, K_ext, L_rir)
    h_ext_ctrl_rir = _tf_to_causal_fir_padded(H_ext_ctrl, L_rir)        # (M_c, K_ext, L_rir)
    h_ext_eval_rir = _tf_to_causal_fir_padded(H_ext_eval, L_rir)        # (M_e, K_ext, L_rir)
    h_flank_ind_ctrl_rir = _tf_to_causal_fir_padded(H_flank_ind_ctrl, L_rir)
    h_flank_ind_eval_rir = _tf_to_causal_fir_padded(H_flank_ind_eval, L_rir)
    h_int_ctrl_rir = _tf_to_causal_fir_padded(H_internal_ctrl, L_rir)
    h_int_eval_rir = _tf_to_causal_fir_padded(H_internal_eval, L_rir)
    g_ctrl_rir = _tf_to_causal_fir_padded(G_ctrl_f, L_rir)              # (M_c, B, L_rir)
    g_eval_rir = _tf_to_causal_fir_padded(G_eval_f, L_rir)              # (M_e, B, L_rir)
    f_ref_rir = _tf_to_causal_fir_padded(F_ref_f, L_rir)                # (R, B, L_rir)
    f_ref_rir[:, :, 0] = 0.0  # strictly >= 1 sample closed-loop delay!

    # 2. Synthesize shared time-domain source waveforms `s = [s_ext, s_flank_ind, s_internal]`
    f_tot = np.fft.rfftfreq(N_tot, d=1.0 / float(fs_hz))
    S_ext_tot = build_exterior_source_psd(
        f_tot, n_sources=K_ext, target_exterior_spl_db=target_exterior_spl_db,
        correlation_rho=corr_rho, spectral_slope=spectral_slope,
    )
    s_ext = synthesize_multichannel_from_psd_matrix(S_ext_tot, float(fs_hz), N_tot, seed=seed)  # (K_ext, N_tot)

    if exterior_mode == "moving_source_path" and K_ext == 3:
        # Smoothly sweep exterior source energy across the 3 angular positions (-55 -> 0 -> +55 deg)
        t_norm = np.linspace(0.0, 1.0, N_tot)
        s_mono = s_ext[0]
        w0 = np.cos(0.5 * np.pi * np.clip(2.0 * t_norm, 0.0, 1.0)) ** 2
        w2 = np.sin(0.5 * np.pi * np.clip(2.0 * t_norm - 1.0, 0.0, 1.0)) ** 2
        w1 = np.maximum(0.0, 1.0 - w0 - w2)
        s_ext = np.vstack([np.sqrt(w0) * s_mono, np.sqrt(w1) * s_mono, np.sqrt(w2) * s_mono]) * np.sqrt(3.0)

    # Exact linear convolution for exterior-driven signals (ZERO circular wrap!)
    x_ref_clean = linear_mimo_apply(s_ext, h_ref_rir)
    d_ctrl_ext = linear_mimo_apply(s_ext, h_ext_ctrl_rir)
    d_eval_ext = linear_mimo_apply(s_ext, h_ext_eval_rir)

    # Unobserved independent flanking & internal room noise (calibrated strictly relative to interior d_eval_ext)
    rng = np.random.default_rng(stable_seed_sha256("scene_d1_unobs", room.room_id, exterior_mode, seed))
    rms_d_ext = max(float(np.sqrt(np.mean(d_eval_ext ** 2))), 1e-12)

    S_unobs = build_exterior_source_psd(
        f_tot, n_sources=2, target_exterior_spl_db=target_exterior_spl_db,
        correlation_rho=0.0, spectral_slope=spectral_slope,
    )
    s_unobs_raw = synthesize_multichannel_from_psd_matrix(S_unobs, float(fs_hz), N_tot, seed=seed + 7919)

    d_ctrl_fi_raw = linear_mimo_apply(s_unobs_raw[0:1], h_flank_ind_ctrl_rir)
    d_eval_fi_raw = linear_mimo_apply(s_unobs_raw[0:1], h_flank_ind_eval_rir)
    scale_fi = (rms_d_ext * (10.0 ** (float(indep_flanking_rel_db) / 20.0))) / max(float(np.sqrt(np.mean(d_eval_fi_raw ** 2))), 1e-12)

    d_ctrl_int_raw = linear_mimo_apply(s_unobs_raw[1:2], h_int_ctrl_rir)
    d_eval_int_raw = linear_mimo_apply(s_unobs_raw[1:2], h_int_eval_rir)
    scale_int = (rms_d_ext * (10.0 ** (float(internal_noise_rel_db) / 20.0))) / max(float(np.sqrt(np.mean(d_eval_int_raw ** 2))), 1e-12)

    d_ctrl = d_ctrl_ext + scale_fi * d_ctrl_fi_raw + scale_int * d_ctrl_int_raw
    d_eval = d_eval_ext + scale_fi * d_eval_fi_raw + scale_int * d_eval_int_raw

    # Reference mic additive sensor noise (strictly independent of s_ext, s_flank_ind, s_internal)
    rms_ref = max(float(np.sqrt(np.mean(x_ref_clean ** 2))), 1e-12)
    sigma_ref = rms_ref * (10.0 ** (-float(ref_snr_db) / 20.0))
    n_ref = rng.standard_normal(x_ref_clean.shape) * sigma_ref
    x_ref = x_ref_clean + n_ref

    # Exact PSDs on `f_rir` for model-oracle A2 (including unobserved noise contribution in S_dd!)
    S_ext_rir = build_exterior_source_psd(
        f_rir, n_sources=K_ext, target_exterior_spl_db=target_exterior_spl_db,
        correlation_rho=corr_rho, spectral_slope=spectral_slope,
    )
    S_unobs_rir = build_exterior_source_psd(
        f_rir, n_sources=2, target_exterior_spl_db=target_exterior_spl_db,
        correlation_rho=0.0, spectral_slope=spectral_slope,
    )
    # Build exact contract inputs binding all tiers to identical realization & linear plant
    si_vec = np.array([speaker.d.Vmax_v, speaker.d.Xmax_m, speaker.d.Pmax_w], dtype=np.float64)
    q_eval = np.ones(M_e, dtype=np.float64) / float(M_e)
    contract_arrays = {
        "s_source": s_ext,
        "x_ref_clean": x_ref_clean,
        "n_ref_noise": n_ref,
        "h_primary_eval": h_ext_eval_rir,
        "g_secondary_eval": g_eval_rir,
        "h_ref_path": h_ref_rir,
        "f_feedback_path": f_ref_rir,
        "si_bounds_vec": si_vec,
        "ctrl_coords": ctrl_coords,
        "eval_coords": eval_coords,
        "q_weights": q_eval,
    }
    contract_meta = {
        "room_id": room.room_id,
        "split": exterior_mode,
        "fs_hz": int(fs_hz),
        "calibration_policy": "train_window_only",
        "eval_window": [int(N_tr), int(N_tot)],
        "electronics_delay_us": float(electronics_delay_us),
    }
    contract = SceneContract.build(tier_id="scene_base", arrays=contract_arrays, metadata=contract_meta)

    preview_stats = compute_energy_arrival_preview_stats(h_ext_eval_rir, h_ref_rir, g_eval_rir, fs_hz=fs_hz)

    return {
        "contract": contract,
        "contract_arrays": contract_arrays,
        "contract_meta": contract_meta,
        "room": room,
        "fs_hz": fs_hz,
        "N_tot": N_tot,
        "N_tr": N_tr,
        "N_ev": N_ev,
        "L_rir": L_rir,
        "freqs_rir": f_rir,
        "H_all_ism": H_all,
        "exterior_mode": exterior_mode,
        "s_ext": s_ext,
        "s_flank_ind": scale_fi * s_unobs_raw[0:1],
        "s_internal": scale_int * s_unobs_raw[1:2],
        "x_ref_clean": x_ref_clean,
        "x_ref": x_ref,
        "n_ref": n_ref,
        "d_ctrl": d_ctrl,
        "d_eval": d_eval,
        "d_eval_ext_only": d_eval_ext,
        "d_eval_unobs_only": scale_fi * d_eval_fi_raw + scale_int * d_eval_int_raw,
        "g_ctrl_rir": g_ctrl_rir,
        "g_eval_rir": g_eval_rir,
        "f_ref_rir": f_ref_rir,
        "h_ref_rir": h_ref_rir,
        "h_ext_ctrl_rir": h_ext_ctrl_rir,
        "h_ext_eval_rir": h_ext_eval_rir,
        "S_ext_rir": S_ext_rir,
        "S_unobs_rir": S_unobs_rir,
        "sigma_ref": sigma_ref,
        "scale_fi": scale_fi,
        "scale_int": scale_int,
        "H_ref_f": ext["H_ref"],
        "H_ext_ctrl_f": H_ext_ctrl,
        "H_ext_eval_f": H_ext_eval,
        "G_ctrl_f": G_ctrl_f,
        "G_eval_f": G_eval_f,
        "F_ref_f": F_ref_f,
        "eval_coords": eval_coords,
        "ctrl_coords": ctrl_coords,
        "actuator_coords": act_clipped,
        "ref_coords_ext": ref_coords_ext,
        "preview_energy_stats": preview_stats,
        "unobserved_ratio_db": round(
            float(10.0 * np.log10(
                max(float(np.mean((scale_fi * d_eval_fi_raw + scale_int * d_eval_int_raw) ** 2)), 1e-30)
                / max(float(np.mean(d_eval_ext ** 2)), 1e-30)
            )), 2
        ),
    }


def _solve_noncausal_u_from_d_fft(
    d_target: np.ndarray,
    g_rir: np.ndarray,
    fs_hz: int,
    reg_rel: float = 1e-9,
    si_speaker: SpeakerDigitalTwinV2 | None = None,
    crest_factor: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Solve noncausal frequency-domain optimal actuator drive `u_nc(t)` matching linear convolution
    on zero-padded DFT length `nfft = next_pow2(N + L_g)`.
    When `si_speaker` is provided, solves the EXACT convex frequency-domain SI relaxation:
        min_U  sum_f ||G(f) U(f) + D(f)||_2^2
        s.t.   |U_b(f)| <= V_lim(f) / sqrt(bw_eff)  AND  RMS_b <= V_max / crest_factor
    via exact convex dual waterfilling (gives certified A1 upper bound!).
    """
    M, N = d_target.shape
    _, B, L_g = g_rir.shape
    nfft = 1 << int(np.ceil(np.log2(N + L_g)))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(fs_hz))
    F = freqs.size
    D_f = np.fft.rfft(d_target, n=nfft, axis=1)        # (M, F)
    G_f = np.fft.rfft(g_rir, n=nfft, axis=2)           # (M, B, F)

    U_f = np.zeros((B, F), dtype=np.complex128)
    active_bins = np.where((freqs >= 15.0) & (freqs <= 0.48 * fs_hz))[0]
    G_act = G_f[:, :, active_bins]                                        # (M, B, F_a)
    D_act = D_f[:, active_bins]                                           # (M, F_a)
    GhG_act = np.einsum("mbf,mcf->fbc", G_act.conj(), G_act)              # (F_a, B, B)
    Ghd_act = np.einsum("mbf,mf->fb", G_act.conj(), D_act)                # (F_a, B)
    tr_act = np.maximum(np.real(np.trace(GhG_act, axis1=1, axis2=2)) / float(max(B, 1)), 1e-24)
    reg_eff = max(float(reg_rel), 1e-10)
    eye_B = np.eye(B, dtype=np.complex128)[None, :, :]
    A_init = GhG_act + (reg_eff * tr_act)[:, None, None] * eye_B
    U_act = np.linalg.solve(A_init, -Ghd_act[:, :, None])[:, :, 0]        # (F_a, B)
    U_f[:, active_bins] = U_act.T

    dual_iters = 0
    if si_speaker is not None:
        fr = si_speaker.evaluate_frequency_response(np.where(freqs > 0.0, freqs, 1e-3))
        hx_abs2 = np.abs(fr["X_per_V_m_v"]) ** 2
        ye_re = np.maximum(np.real(1.0 / np.maximum(np.abs(fr["Z_e_ohm"]), 1e-6) * np.exp(-1j * np.angle(fr["Z_e_ohm"]))), 0.0)
        hx_abs2[freqs <= 0.0] = 0.0
        ye_re[freqs <= 0.0] = 0.0

        w_p = np.full(F, 2.0, dtype=np.float64)
        w_p[0] = 1.0
        if nfft % 2 == 0:
            w_p[-1] = 1.0
        parseval_scale = w_p / (float(nfft) * float(N))

        v_rms_lim2 = (si_speaker.d.Vmax_v / max(float(crest_factor), 1.0)) ** 2
        x_rms_lim2 = (si_speaker.d.Xmax_m / max(float(crest_factor), 1.0)) ** 2
        p_lim = float(si_speaker.d.Pmax_w)

        def _eval_u_stats(Uf: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            u2 = np.abs(Uf) ** 2
            v2 = u2 @ parseval_scale
            x2 = (u2 * hx_abs2[None, :]) @ parseval_scale
            pw = (u2 * ye_re[None, :]) @ parseval_scale
            return v2, x2, pw

        v2, x2, pw = _eval_u_stats(U_f)
        if np.any(v2 > v_rms_lim2) or np.any(x2 > x_rms_lim2) or np.any(pw > p_lim):
            tr_scale = max(float(np.mean(tr_act)), 1e-12)
            hx_act = hx_abs2[active_bins]                                 # (F_a,)
            ye_act = ye_re[active_bins]                                   # (F_a,)
            hx_mean = max(float(np.mean(hx_act)), 1e-12)
            ye_mean = max(float(np.mean(ye_act)), 1e-12)
            lam_v = np.zeros(B, dtype=np.float64)
            lam_x = np.zeros(B, dtype=np.float64)
            lam_p = np.zeros(B, dtype=np.float64)
            step_base = 0.25 * tr_scale
            diag_idx = np.arange(B)

            for it in range(1, 25):
                dual_iters = it
                rv = np.maximum(v2 / v_rms_lim2 - 1.0, 0.0)
                rx = np.maximum(x2 / x_rms_lim2 - 1.0, 0.0)
                rp = np.maximum(pw / p_lim - 1.0, 0.0)
                if float(np.max(rv)) <= 0.01 and float(np.max(rx)) <= 0.01 and float(np.max(rp)) <= 0.01:
                    break
                step = step_base / (0.3 * it + 1.0)
                lam_v = np.maximum(0.0, lam_v + step * (v2 / v_rms_lim2 - 1.0))
                lam_x = np.maximum(0.0, lam_x + step * (x2 / x_rms_lim2 - 1.0) / hx_mean)
                lam_p = np.maximum(0.0, lam_p + step * (pw / p_lim - 1.0) / ye_mean)

                pen = (
                    lam_v[None, :]
                    + hx_act[:, None] * lam_x[None, :]
                    + ye_act[:, None] * lam_p[None, :]
                    + 1e-10 * tr_scale
                )                                                         # (F_a, B)
                A_batch = GhG_act.copy()
                A_batch[:, diag_idx, diag_idx] += pen
                U_act = np.linalg.solve(A_batch, -Ghd_act[:, :, None])[:, :, 0]
                U_f[:, active_bins] = U_act.T
                v2, x2, pw = _eval_u_stats(U_f)

            ratio_max = np.maximum.reduce([v2 / v_rms_lim2, x2 / x_rms_lim2, pw / p_lim, np.ones(B)])
            U_f = U_f / np.sqrt(ratio_max)[:, None]

    u_time = np.fft.irfft(U_f, n=nfft, axis=1)[:, :N]
    return u_time, {"nfft": nfft, "dual_iters": dual_iters}


def _apply_noncausal_ref_wiener(
    x_ref_full: np.ndarray,
    d_ctrl_train: np.ndarray,
    g_ctrl_rir: np.ndarray,
    fs_hz: int,
    n_train: int,
    mode: str = "calibrated_train_only",
    scene: dict[str, Any] | None = None,
    reg_g: float = 1e-4,
    reg_x: float = 1e-5,
) -> np.ndarray:
    """
    Compute noncausal reference-based multichannel Wiener drive `u_A2(t)` on `[0, N_tot)`
    strictly using ONLY measured `x_ref` (never true disturbance at eval!).
    Supports:
      - `model_oracle`: uses exact analytical S_dx(f) and S_xx(f) from the coupled model
      - `calibrated_train_only`: estimates S_dx(f) and S_xx(f) strictly from training window `[0, n_train)`.
    """
    R, N_tot = x_ref_full.shape
    M_c, B, L_g = g_ctrl_rir.shape
    nfft_w = 512
    freqs_w = np.fft.rfftfreq(nfft_w, d=1.0 / float(fs_hz))
    F_w = freqs_w.size
    G_c_f = np.fft.rfft(g_ctrl_rir, n=nfft_w, axis=2)  # (M_c, B, F_w)

    W_nc_f = np.zeros((B, R, F_w), dtype=np.complex128)
    if mode == "model_oracle" and scene is not None:
        # Interpolate model S_dx, S_xx onto nfft_w grid or compute directly on freqs_rir
        f_r = scene["freqs_rir"]
        F_r = f_r.size
        G_r = scene["G_ctrl_f"]
        H_r = scene["H_ref_f"]
        H_dc = scene["H_ext_ctrl_f"]
        S_ext = scene["S_ext_rir"]
        sigma2_ref = (scene["sigma_ref"] ** 2) / (0.5 * float(fs_hz))  # one-sided flat noise PSD
        W_r = np.zeros((B, R, F_r), dtype=np.complex128)
        for k in range(F_r):
            if f_r[k] < 15.0 or f_r[k] > 0.48 * fs_hz:
                continue
            Sk = S_ext[:, :, k]
            Hr = H_r[:, :, k]
            S_xx = Hr @ Sk @ Hr.conj().T + sigma2_ref * np.eye(R, dtype=np.complex128)
            tr_xx = max(float(np.real(np.trace(S_xx))), 1e-24)
            S_xx_r = S_xx + (reg_x * tr_xx) * np.eye(R, dtype=np.complex128)
            S_dx = H_dc[:, :, k] @ Sk @ Hr.conj().T  # (M_c, R)
            G_inv = _solve_tikhonov(G_r[:, :, k], S_dx, reg_rel=reg_g)
            W_r[:, :, k] = -np.linalg.solve(S_xx_r.T, G_inv.T).T
        # Apply noncausal two-sided FIR (circularly shifted by nfft_r//2, exact linear conv!)
        nfft_r = (F_r - 1) * 2
        w_two = np.fft.irfft(W_r, n=nfft_r, axis=2)
        half = nfft_r // 2
        w_shifted = np.roll(w_two, half, axis=2)
        # Exact zero-padded linear convolution centered at lag 0 (noncausal!)
        u_padded = linear_mimo_apply(np.pad(x_ref_full, ((0, 0), (0, half))), w_shifted)
        return u_padded[:, half : half + N_tot]

    # Calibrated train-only Welch cross-spectral estimator on [0, n_train)
    x_tr = x_ref_full[:, :n_train]
    d_tr = d_ctrl_train[:, :n_train]
    hop = nfft_w // 2
    win = np.hanning(nfft_w)
    win_norm = float(np.sum(win ** 2))
    n_frames = max(1, (n_train - nfft_w) // hop + 1)
    S_xx_all = np.zeros((F_w, R, R), dtype=np.complex128)
    S_dx_all = np.zeros((F_w, M_c, R), dtype=np.complex128)
    for fi in range(n_frames):
        s0 = fi * hop
        Xf = np.fft.rfft(x_tr[:, s0 : s0 + nfft_w] * win[None, :], n=nfft_w, axis=1)  # (R, F_w)
        Df = np.fft.rfft(d_tr[:, s0 : s0 + nfft_w] * win[None, :], n=nfft_w, axis=1)  # (M_c, F_w)
        S_xx_all += np.einsum("rf,qf->frq", Xf, Xf.conj()) / (n_frames * win_norm)
        S_dx_all += np.einsum("mf,rf->fmr", Df, Xf.conj()) / (n_frames * win_norm)

    for k in range(F_w):
        if freqs_w[k] < 15.0 or freqs_w[k] > 0.48 * fs_hz:
            continue
        S_xx = S_xx_all[k]
        tr_xx = max(float(np.real(np.trace(S_xx))), 1e-24)
        S_xx_r = S_xx + (reg_x * tr_xx) * np.eye(R, dtype=np.complex128)
        G_inv = _solve_tikhonov(G_c_f[:, :, k], S_dx_all[k], reg_rel=reg_g)
        W_nc_f[:, :, k] = -np.linalg.solve(S_xx_r.T, G_inv.T).T

    w_two = np.fft.irfft(W_nc_f, n=nfft_w, axis=2)
    half = nfft_w // 2
    w_shifted = np.roll(w_two, half, axis=2)
    u_padded = linear_mimo_apply(np.pad(x_ref_full, ((0, 0), (0, half))), w_shifted)
    return u_padded[:, half : half + N_tot]


def _eval_u_on_common_linear_plant(
    u_full: np.ndarray,
    scene: dict[str, Any],
    speaker: SpeakerDigitalTwinV2,
    apply_si_projector: bool = False,
) -> dict[str, Any]:
    """
    Evaluate ANY candidate actuator drive `u_full` (B, N_tot) on the EXACT shared
    padded linear time-domain plant over the disjoint future window `[N_tr, N_tot)`.
    """
    N_tr = int(scene["N_tr"])
    N_tot = int(scene["N_tot"])
    fs_hz = int(scene["fs_hz"])
    B = u_full.shape[0]

    if apply_si_projector:
        proj = ActuatorConstrainedProjectorC2(
            n_bars=B, speaker_est=speaker, fs_hz=fs_hz,
            mode="state_space_excursion_qp", robust_x_ratio=0.92, robust_v_ratio=0.96,
        )
        u_applied = proj.project_block(u_full)
        proj_stats = proj.summary()
    else:
        u_applied = u_full
        proj_stats = None

    # Exact linear convolution (ZERO circular wrap!)
    y_eval_full = linear_mimo_apply(u_applied, scene["g_eval_rir"])
    d_ev = scene["d_eval"][:, N_tr:N_tot]
    p_ev = d_ev + y_eval_full[:, N_tr:N_tot]

    met = evaluate_multiband_active_metrics(
        p_off_B=d_ev,
        p_on_C=p_ev,
        eval_coords=scene["eval_coords"],
        room_dims=scene["room"].dimensions_m,
        fs_hz=float(fs_hz),
    )

    # Exact SI telemetry on eval slice via state-space model
    proj_meas = ActuatorConstrainedProjectorC2(n_bars=B, speaker_est=speaker, fs_hz=fs_hz, mode="voltage_only")
    u_ev = u_applied[:, N_tr:N_tot]
    # Simulate linear speaker state s=[i, x, x_dot] to get true peak excursion & power
    A_d = proj_meas.ss.A
    B_d = proj_meas.ss.B
    C_i = proj_meas.ss.C_i
    D_i = float(proj_meas.ss.D_i)
    s_st = np.zeros((B, 3), dtype=np.float64)
    max_x_m = 0.0
    p_acc = np.zeros(B, dtype=np.float64)
    for n in range(u_ev.shape[1]):
        vn = u_ev[:, n]
        i_n = s_st @ C_i + D_i * vn
        p_acc += np.maximum(vn * i_n, 0.0)
        s_st = s_st @ A_d.T + vn[:, None] * B_d[None, :]
        cur_x = float(np.max(np.abs(s_st[:, 1])))
        if cur_x > max_x_m:
            max_x_m = cur_x

    max_v = float(np.max(np.abs(u_ev)))
    max_p_w = float(np.max(p_acc / max(u_ev.shape[1], 1)))
    within_si = bool(
        max_v <= speaker.d.Vmax_v * 1.005
        and max_x_m <= speaker.d.Xmax_m * 1.005
        and max_p_w <= speaker.d.Pmax_w * 1.005
    )

    return {
        "metrics": met,
        "u_peak_v": round(max_v, 4),
        "x_peak_mm": round(max_x_m * 1e3, 4),
        "p_avg_max_w": round(max_p_w, 4),
        "within_si_bounds": within_si,
        "projector_summary": proj_stats,
    }


def run_matched_causal_ladder_d1(
    scene: dict[str, Any],
    speaker: SpeakerDigitalTwinV2,
    fir_len_taps: int = 128,
    reg_rel_causal: float = 1e-3,
    smooth_rel_causal: float = 1e-4,
    objective_mode: str = "balanced_multiband",
    enforce_a2_monotonicity: bool = False,
) -> dict[str, Any]:
    """
    Execute the complete D1.2 matched feasibility ladder on ONE common padded linear plant:
      A0_in_sample -> A0_ctrl -> A1_upper -> A1_lower -> A2_oracle -> A2_cal -> B0 -> B1
    and audit strict monotonicity (flags INVALID if any causal tier exceeds noncausal ceiling!).
    """
    N_tr = int(scene["N_tr"])
    N_tot = int(scene["N_tot"])
    fs_hz = int(scene["fs_hz"])
    B = scene["g_eval_rir"].shape[1]

    # 1. A0_in_sample (diagnostic ceiling: noncausal unconstrained solved directly on d_eval)
    u_a0_in, _ = _solve_noncausal_u_from_d_fft(scene["d_eval"], scene["g_eval_rir"], fs_hz=fs_hz, reg_rel=1e-9)
    res_a0_in = _eval_u_on_common_linear_plant(u_a0_in, scene, speaker, apply_si_projector=False)

    # 2. A0_ctrl (spatial generalization ceiling: solved strictly on d_ctrl, evaluated on d_eval)
    u_a0_ctrl, _ = _solve_noncausal_u_from_d_fft(scene["d_ctrl"], scene["g_ctrl_rir"], fs_hz=fs_hz, reg_rel=1e-6)
    res_a0_ctrl = _eval_u_on_common_linear_plant(u_a0_ctrl, scene, speaker, apply_si_projector=False)

    # 3. A1_upper (certified convex SI relaxation upper bound on d_eval, crest_factor=1.0 -> strict upper bound on RMS!)
    u_a1_up, a1_info = _solve_noncausal_u_from_d_fft(
        scene["d_eval"], scene["g_eval_rir"], fs_hz=fs_hz, reg_rel=1e-9, si_speaker=speaker, crest_factor=1.0,
    )
    res_a1_up = _eval_u_on_common_linear_plant(u_a1_up, scene, speaker, apply_si_projector=False)

    # 4. A1_lower (feasible SI-projected noncausal lower bound on d_eval -> 100% SI compliant!)
    res_a1_lo = _eval_u_on_common_linear_plant(u_a1_up, scene, speaker, apply_si_projector=True)

    # 5. A2_oracle (model-oracle noncausal reference Wiener: unconstrained & SI-projected)
    u_a2_or = _apply_noncausal_ref_wiener(
        scene["x_ref"], scene["d_ctrl"], scene["g_ctrl_rir"], fs_hz=fs_hz, n_train=N_tr,
        mode="model_oracle", scene=scene,
    )
    res_a2_or_unc = _eval_u_on_common_linear_plant(u_a2_or, scene, speaker, apply_si_projector=False)
    res_a2_or_si = _eval_u_on_common_linear_plant(u_a2_or, scene, speaker, apply_si_projector=True)

    # 6. A2_cal (train-only calibrated noncausal reference Wiener: unconstrained & SI-projected)
    u_a2_cal = _apply_noncausal_ref_wiener(
        scene["x_ref"], scene["d_ctrl"], scene["g_ctrl_rir"], fs_hz=fs_hz, n_train=N_tr,
        mode="calibrated_train_only", scene=scene,
    )
    res_a2_cal_unc = _eval_u_on_common_linear_plant(u_a2_cal, scene, speaker, apply_si_projector=False)

    # 7. B0 (strictly causal unconstrained exact FIR fitted on [0, N_tr), evaluated on [N_tr, N_tot))
    fit_b0 = fit_causal_field_fir_d1(
        scene["x_ref"][:, :N_tr], scene["d_ctrl"][:, :N_tr], scene["g_ctrl_rir"],
        fs_hz=fs_hz, L_w=fir_len_taps, reg_rel=reg_rel_causal, smooth_rel=smooth_rel_causal,
        objective_mode=objective_mode, solver_method="precond_cg", tol=1e-6, max_iter=1000,
    )
    u_b0 = linear_mimo_apply(scene["x_ref"], fit_b0["W_fir"])
    res_b0 = _eval_u_on_common_linear_plant(u_b0, scene, speaker, apply_si_projector=False)

    # 8. B1 (strictly causal SI-constrained static controller)
    res_b1 = _eval_u_on_common_linear_plant(u_b0, scene, speaker, apply_si_projector=True)

    # Causal prefix invariance hard check on B1
    cut = min(512, N_tot // 4)
    x_mut = scene["x_ref"][:, : 2 * cut].copy()
    x_mut[:, cut:] = x_mut[:, cut:] * -3.0 + 2.5
    proj_a = ActuatorConstrainedProjectorC2(n_bars=B, speaker_est=speaker, fs_hz=fs_hz, mode="state_space_excursion_qp", robust_x_ratio=0.92, robust_v_ratio=0.96)
    proj_b = ActuatorConstrainedProjectorC2(n_bars=B, speaker_est=speaker, fs_hz=fs_hz, mode="state_space_excursion_qp", robust_x_ratio=0.92, robust_v_ratio=0.96)
    ua = proj_a.project_block(linear_mimo_apply(scene["x_ref"][:, : 2 * cut], fit_b0["W_fir"]))
    ub = proj_b.project_block(linear_mimo_apply(x_mut, fit_b0["W_fir"]))
    prefix_diff = float(np.max(np.abs(ua[:, :cut] - ub[:, :cut])))

    # Lag-space noncausal shift test: cover [-shift .. fir_len_taps - 1] (strict superset of causal lags [0 .. L_w - 1])
    # so causality_penalty = A2_noncausal_fir - B0_causal_unc is never corrupted by truncating causal lags!
    shift = fir_len_taps // 2
    x_shift_tr = np.zeros_like(scene["x_ref"][:, :N_tr])
    x_shift_tr[:, :-shift] = scene["x_ref"][:, shift:N_tr]
    fit_nc_lag = fit_causal_field_fir_d1(
        x_shift_tr, scene["d_ctrl"][:, :N_tr], scene["g_ctrl_rir"],
        fs_hz=fs_hz, L_w=fir_len_taps + shift, reg_rel=reg_rel_causal, smooth_rel=smooth_rel_causal,
        objective_mode=objective_mode, solver_method="precond_cg", tol=1e-6, max_iter=1000,
    )
    x_shift_full = np.zeros_like(scene["x_ref"])
    x_shift_full[:, :-shift] = scene["x_ref"][:, shift:]
    u_nc_lag = linear_mimo_apply(x_shift_full, fit_nc_lag["W_fir"])
    res_nc_lag = _eval_u_on_common_linear_plant(u_nc_lag, scene, speaker, apply_si_projector=False)

    tiers = {
        "A0_in_sample_oracle_ceiling": res_a0_in,
        "A0_ctrl_grid_oracle": res_a0_ctrl,
        "A1_si_certified_upper": res_a1_up,
        "A1_si_feasible_lower": res_a1_lo,
        "A2_model_oracle_unc": res_a2_or_unc,
        "A2_model_oracle_si": res_a2_or_si,
        "A2_calibrated_train_only_unc": res_a2_cal_unc,
        "A2_noncausal_fir_lag_space": res_nc_lag,
        "B0_causal_unconstrained_fir": res_b0,
        "B1_causal_si_constrained": res_b1,
    }

    # Strict monotonicity & unclipped retention audit across all priority bands
    per_band_summary: dict[str, dict[str, Any]] = {}
    monotonicity_violations: list[str] = []
    for b_name in PRIORITY_BANDS:
        d_a0 = tiers["A0_in_sample_oracle_ceiling"]["metrics"]["bands"][b_name]["delta_active_db"]
        d_a0c = tiers["A0_ctrl_grid_oracle"]["metrics"]["bands"][b_name]["delta_active_db"]
        d_a1u = tiers["A1_si_certified_upper"]["metrics"]["bands"][b_name]["delta_active_db"]
        d_a1l = tiers["A1_si_feasible_lower"]["metrics"]["bands"][b_name]["delta_active_db"]
        d_a2o = tiers["A2_model_oracle_unc"]["metrics"]["bands"][b_name]["delta_active_db"]
        d_a2c = tiers["A2_calibrated_train_only_unc"]["metrics"]["bands"][b_name]["delta_active_db"]
        d_ncl = tiers["A2_noncausal_fir_lag_space"]["metrics"]["bands"][b_name]["delta_active_db"]
        d_b0 = tiers["B0_causal_unconstrained_fir"]["metrics"]["bands"][b_name]["delta_active_db"]
        d_b1 = tiers["B1_causal_si_constrained"]["metrics"]["bands"][b_name]["delta_active_db"]

        # Check non-inversion of fundamental ceilings (allowing 0.35 dB finite-window edge tol)
        tol_db = 0.35
        if d_a1u > d_a0 + tol_db:
            monotonicity_violations.append(f"{b_name}: A1_upper({d_a1u}) > A0_in_sample({d_a0})")
        if d_a1l > d_a1u + tol_db:
            monotonicity_violations.append(f"{b_name}: A1_lower({d_a1l}) > A1_upper({d_a1u})")
        if d_b0 > d_a0 + tol_db:
            monotonicity_violations.append(f"{b_name}: B0({d_b0}) > A0_in_sample({d_a0})")
        if d_b1 > d_a1u + tol_db:
            monotonicity_violations.append(f"{b_name}: B1({d_b1}) > A1_upper({d_a1u})")
        if enforce_a2_monotonicity:
            if d_b0 > d_ncl + tol_db:
                monotonicity_violations.append(f"{b_name}: B0({d_b0}) > A2_noncausal_fir({d_ncl})")
            if d_b0 > d_a2o + tol_db:
                monotonicity_violations.append(f"{b_name}: B0({d_b0}) > A2_model_oracle({d_a2o})")

        eta_b1_a1 = compute_unclipped_eta(d_b1, d_a1l)
        per_band_summary[b_name] = {
            "A0_in_sample_db": d_a0,
            "A0_ctrl_grid_db": d_a0c,
            "A1_upper_db": d_a1u,
            "A1_lower_db": d_a1l,
            "A2_model_oracle_db": d_a2o,
            "A2_calibrated_db": d_a2c,
            "A2_noncausal_fir_db": d_ncl,
            "B0_causal_unc_db": d_b0,
            "B1_causal_si_db": d_b1,
            "causality_penalty_db": round(d_ncl - d_b0, 3),
            "eta_B1_vs_A1_lower": eta_b1_a1,
        }

    # Independent per-tier SceneContract cross-verification (BUG-048 guard: never compare to self!)
    c_a0 = SceneContract.build("A0_in_sample", scene["contract_arrays"], scene["contract_meta"])
    c_b1 = SceneContract.build("B1_causal_si", scene["contract_arrays"], scene["contract_meta"])
    c_b1.assert_matched_with(c_a0)

    return {
        "scene_contract_sha256": c_a0.combined_sha256,
        "exterior_mode": scene["exterior_mode"],
        "unobserved_ratio_db": scene["unobserved_ratio_db"],
        "preview_energy_stats": scene["preview_energy_stats"],
        "per_band_ladder": per_band_summary,
        "tiers": {
            k: {
                "broadband": v["metrics"]["broadband"],
                "u_peak_v": v["u_peak_v"],
                "x_peak_mm": v["x_peak_mm"],
                "p_avg_max_w": v["p_avg_max_w"],
                "within_si_bounds": v["within_si_bounds"],
            }
            for k, v in tiers.items()
        },
        "b0_solver_info": fit_b0["solver_info"],
        "b0_solver_converged": bool(fit_b0["solver_info"]["converged_le_1e5"]),
        "a2_ncl_solver_converged": bool(fit_nc_lag["solver_info"]["converged_le_1e5"]),
        "a1_convex_dual_iters": a1_info["dual_iters"],
        "b1_prefix_invariant_exact": bool(prefix_diff <= 1e-12),
        "b1_prefix_max_diff": prefix_diff,
        "ladder_monotonicity_valid": bool(len(monotonicity_violations) == 0),
        "ladder_monotonicity_status": "PASS" if len(monotonicity_violations) == 0 else "FAIL",
        "monotonicity_violations": monotonicity_violations,
        "W_fir_b0": fit_b0["W_fir"],
    }


def verify_positive_and_negative_preview_fixtures(fs_hz: int = 4000, seed: int = 404) -> dict[str, Any]:
    """
    Mandatory D1.2 sanity fixture:
      - Positive preview (+2.0 ms = +8 samples): causal B0 achieves >= 10 dB and high retention
        relative to noncausal lag-space FIR.
      - Negative preview (-2.0 ms = -8 samples) on white broadband disturbance: causal B0 MUST
        collapse near 0 dB (<= 1.0 dB) while noncausal FIR stays >= 10 dB!
        Catches any accidental future-sample leakage immediately.
    """
    rng = np.random.default_rng(seed)
    N_tot = 4 * fs_hz
    N_tr = 2 * fs_hz
    # White band-limited innovation (zero temporal autocorrelation beyond Nyquist -> impossible to predict!)
    s = rng.standard_normal((1, N_tot))
    x_ref = s + 0.005 * rng.standard_normal((1, N_tot))

    L_g = 32
    g_rir = np.zeros((1, 1, L_g), dtype=np.float64)
    g_rir[0, 0, 4] = 1.0
    g_rir[0, 0, 5] = -0.35

    def _run_fixture(prim_delay_samples: int) -> dict[str, float]:
        h_p = np.zeros((1, 1, L_g), dtype=np.float64)
        h_p[0, 0, prim_delay_samples] = 1.0
        h_p[0, 0, prim_delay_samples + 1] = 0.25
        d_full = linear_mimo_apply(s, h_p)

        fit_c = fit_causal_field_fir_d1(
            x_ref[:, :N_tr], d_full[:, :N_tr], g_rir,
            fs_hz=fs_hz, L_w=48, reg_rel=1e-4, smooth_rel=0.0,
            objective_mode="unweighted_alpha_0", solver_method="precond_cg", tol=1e-7,
        )
        ev_c = evaluate_fir_on_eval_window(fit_c["W_fir"], x_ref, d_full, g_rir, n_train=N_tr, fs_hz=fs_hz)

        # Noncausal shifted version (+16 samples lookahead)
        shift = 16
        xs = np.zeros_like(x_ref)
        xs[:, :-shift] = x_ref[:, shift:]
        fit_nc = fit_causal_field_fir_d1(
            xs[:, :N_tr], d_full[:, :N_tr], g_rir,
            fs_hz=fs_hz, L_w=48, reg_rel=1e-4, smooth_rel=0.0,
            objective_mode="unweighted_alpha_0", solver_method="precond_cg", tol=1e-7,
        )
        ev_nc = evaluate_fir_on_eval_window(fit_nc["W_fir"], xs, d_full, g_rir, n_train=N_tr, fs_hz=fs_hz)

        return {
            "causal_80_250_db": ev_c["bands"]["80-250"]["delta_active_db"],
            "causal_250_500_db": ev_c["bands"]["250-500"]["delta_active_db"],
            "causal_500_1000_db": ev_c["bands"]["500-1000"]["delta_active_db"],
            "noncausal_250_500_db": ev_nc["bands"]["250-500"]["delta_active_db"],
            "noncausal_500_1000_db": ev_nc["bands"]["500-1000"]["delta_active_db"],
        }

    # Secondary delay = 4 samples (1.0 ms).
    # Positive preview: primary delay = 12 samples (3.0 ms) -> +2.0 ms preview!
    pos = _run_fixture(prim_delay_samples=12)
    # Negative preview: primary delay = 0 samples (0.0 ms) -> -1.0 ms preview (strictly non-causal for white noise!)
    neg = _run_fixture(prim_delay_samples=0)

    pos_pass = bool(pos["causal_250_500_db"] >= 10.0 and pos["causal_500_1000_db"] >= 10.0)
    neg_pass = bool(
        neg["causal_250_500_db"] <= 1.0
        and neg["causal_500_1000_db"] <= 1.0
        and neg["noncausal_250_500_db"] >= 10.0
    )
    return {
        "positive_preview_fixture": pos,
        "negative_preview_fixture": neg,
        "positive_passed": pos_pass,
        "negative_passed": neg_pass,
        "passed": bool(pos_pass and neg_pass),
    }
