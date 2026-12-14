"""
causal_bounds_e.py
Phase E0 (BUG-049 / BUG-051 / BUG-052 / BUG-055 Fix) — Architecture-Specific Coupled Scene
Assembly, Heterogeneous Noncausal Waterfilling, and Strict Causal Ladder Verification.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.dsp.actuator_constraints_e import (
    ChannelActuatorSpec,
    HeterogeneousActuatorProjectorE,
    check_channel_si_bounds,
    simulate_channel_states_e,
)
from src.evaluation.active_metrics_d1 import compute_unclipped_eta, evaluate_multiband_active_metrics
from src.evaluation.contract_d1 import SceneContract, linear_mimo_apply
from src.evaluation.matched_benchmark import synthesize_multichannel_from_psd_matrix
from src.optimization.causal_bounds_d1 import (
    PRIORITY_BANDS,
    _apply_noncausal_ref_wiener,
    compute_energy_arrival_preview_stats,
)
from src.optimization.field_solver_d1 import fit_causal_field_fir_d1
from src.physics.exterior_field import build_exterior_source_psd
from src.physics.interface_models_d1.arch_bundle_e import ArchPlantBundle


def build_coupled_scene_e(
    bundle: ArchPlantBundle,
    exterior_mode: str = "discrete_angles",
    duration_s: float = 8.0,
    train_frac: float = 0.50,
    target_exterior_spl_db: float = 82.0,
    spectral_slope: str = "urban_traffic",
    indep_flanking_rel_db: float = -18.0,
    internal_noise_rel_db: float = -24.0,
    ref_snr_db: float = 40.0,
    mon_snr_db: float = 40.0,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Build a strictly matched Phase E time- & frequency-domain coupled acoustic scene from an
    architecture-specific `ArchPlantBundle`, preserving `s = [s_ext, s_flank_ind, s_internal]`,
    physical wall monitor audio `d_mon`, and passive-vs-active separation (`d_eval_orig_A` vs `d_eval`).
    """
    fs_hz = bundle.fs_hz
    N_tot = int(round(duration_s * fs_hz))
    N_tot -= (N_tot % 2)
    N_tr = int(round(train_frac * N_tot))
    N_tr -= (N_tr % 2)
    N_ev = N_tot - N_tr

    K_ext = bundle.H_ref_f.shape[1]
    corr_rho = 0.15 if exterior_mode == "angular_distribution" else (0.45 if exterior_mode == "mixed_coherent_incoherent" else 0.0)

    f_tot = np.fft.rfftfreq(N_tot, d=1.0 / float(fs_hz))
    S_ext_tot = build_exterior_source_psd(
        f_tot, n_sources=K_ext, target_exterior_spl_db=target_exterior_spl_db,
        correlation_rho=corr_rho, spectral_slope=spectral_slope,
    )
    s_ext = synthesize_multichannel_from_psd_matrix(S_ext_tot, float(fs_hz), N_tot, seed=seed)
    if exterior_mode == "moving_source_path" and K_ext == 3:
        t_norm = np.linspace(0.0, 1.0, N_tot)
        s_mono = s_ext[0]
        w0 = np.cos(0.5 * np.pi * np.clip(2.0 * t_norm, 0.0, 1.0)) ** 2
        w2 = np.sin(0.5 * np.pi * np.clip(2.0 * t_norm - 1.0, 0.0, 1.0)) ** 2
        w1 = np.maximum(0.0, 1.0 - w0 - w2)
        s_ext = np.vstack([np.sqrt(w0) * s_mono, np.sqrt(w1) * s_mono, np.sqrt(w2) * s_mono]) * np.sqrt(3.0)

    x_ref_clean = linear_mimo_apply(s_ext, bundle.h_ref_rir)
    d_ctrl_ext_A = linear_mimo_apply(s_ext, bundle.h_ext_ctrl_orig_A_rir)
    d_ctrl_ext_B = linear_mimo_apply(s_ext, bundle.h_ext_ctrl_off_B_rir)
    d_eval_ext_A = linear_mimo_apply(s_ext, bundle.h_ext_eval_orig_A_rir)
    d_eval_ext_B = linear_mimo_apply(s_ext, bundle.h_ext_eval_off_B_rir)
    d_mon_ext_A = linear_mimo_apply(s_ext, bundle.h_ext_mon_orig_A_rir)
    d_mon_ext_B = linear_mimo_apply(s_ext, bundle.h_ext_mon_off_B_rir)

    rng = np.random.default_rng(stable_seed_sha256("scene_e0_unobs", bundle.room.room_id, bundle.arch_id, exterior_mode, seed))
    rms_d_ext = max(float(np.sqrt(np.mean(d_eval_ext_B ** 2))), 1e-12)

    S_unobs = build_exterior_source_psd(
        f_tot, n_sources=2, target_exterior_spl_db=target_exterior_spl_db,
        correlation_rho=0.0, spectral_slope=spectral_slope,
    )
    s_unobs_raw = synthesize_multichannel_from_psd_matrix(S_unobs, float(fs_hz), N_tot, seed=seed + 7919)

    d_ctrl_fi = linear_mimo_apply(s_unobs_raw[0:1], bundle.h_flank_ind_ctrl_rir)
    d_eval_fi = linear_mimo_apply(s_unobs_raw[0:1], bundle.h_flank_ind_eval_rir)
    d_mon_fi = linear_mimo_apply(s_unobs_raw[0:1], bundle.h_flank_ind_mon_rir)
    scale_fi = (rms_d_ext * (10.0 ** (float(indep_flanking_rel_db) / 20.0))) / max(float(np.sqrt(np.mean(d_eval_fi ** 2))), 1e-12)

    d_ctrl_int = linear_mimo_apply(s_unobs_raw[1:2], bundle.h_int_ctrl_rir)
    d_eval_int = linear_mimo_apply(s_unobs_raw[1:2], bundle.h_int_eval_rir)
    d_mon_int = linear_mimo_apply(s_unobs_raw[1:2], bundle.h_int_mon_rir)
    scale_int = (rms_d_ext * (10.0 ** (float(internal_noise_rel_db) / 20.0))) / max(float(np.sqrt(np.mean(d_eval_int ** 2))), 1e-12)

    unobs_ctrl = scale_fi * d_ctrl_fi + scale_int * d_ctrl_int
    unobs_eval = scale_fi * d_eval_fi + scale_int * d_eval_int
    unobs_mon = scale_fi * d_mon_fi + scale_int * d_mon_int

    d_ctrl_orig_A = d_ctrl_ext_A + unobs_ctrl
    d_ctrl = d_ctrl_ext_B + unobs_ctrl
    d_eval_orig_A = d_eval_ext_A + unobs_eval
    d_eval = d_eval_ext_B + unobs_eval
    d_mon_orig_A = d_mon_ext_A + unobs_mon
    d_mon_clean = d_mon_ext_B + unobs_mon

    rms_ref = max(float(np.sqrt(np.mean(x_ref_clean ** 2))), 1e-12)
    sigma_ref = rms_ref * (10.0 ** (-float(ref_snr_db) / 20.0))
    n_ref = rng.standard_normal(x_ref_clean.shape) * sigma_ref
    x_ref = x_ref_clean + n_ref

    rms_mon = max(float(np.sqrt(np.mean(d_mon_clean ** 2))), 1e-12)
    sigma_mon = rms_mon * (10.0 ** (-float(mon_snr_db) / 20.0))
    d_mon = d_mon_clean + rng.standard_normal(d_mon_clean.shape) * sigma_mon

    S_ext_rir = build_exterior_source_psd(
        bundle.freqs_rir, n_sources=K_ext, target_exterior_spl_db=target_exterior_spl_db,
        correlation_rho=corr_rho, spectral_slope=spectral_slope,
    )

    M_e = bundle.eval_coords.shape[0]
    q_eval = np.ones(M_e, dtype=np.float64) / float(M_e)
    si_vec = np.array(
        [[s.effective_vmax_v, s.effective_xmax_m, s.effective_pmax_w] for s in bundle.channel_specs],
        dtype=np.float64,
    )
    contract_arrays = {
        "s_source": s_ext,
        "x_ref_clean": x_ref_clean,
        "n_ref_noise": n_ref,
        "h_primary_eval": bundle.h_ext_eval_off_B_rir,
        "g_secondary_eval": bundle.g_eval_rir,
        "h_ref_path": bundle.h_ref_rir,
        "f_feedback_path": bundle.f_ref_rir,
        "si_bounds_vec": si_vec,
        "ctrl_coords": bundle.ctrl_coords,
        "eval_coords": bundle.eval_coords,
        "q_weights": q_eval,
    }
    contract_meta = {
        "room_id": bundle.room.room_id,
        "arch_id": bundle.arch_id,
        "split": exterior_mode,
        "fs_hz": int(fs_hz),
        "calibration_policy": "commissioned_e0_train_window",
        "eval_window": [int(N_tr), int(N_tot)],
        "electronics_delay_us": float(bundle.electronics_delay_us),
    }
    contract = SceneContract.build(tier_id="scene_e0", arrays=contract_arrays, metadata=contract_meta)
    preview_stats = compute_energy_arrival_preview_stats(
        bundle.h_ext_eval_off_B_rir, bundle.h_ref_rir, bundle.g_eval_rir, fs_hz=fs_hz,
    )

    return {
        "contract": contract,
        "contract_arrays": contract_arrays,
        "contract_meta": contract_meta,
        "bundle": bundle,
        "arch_id": bundle.arch_id,
        "room": bundle.room,
        "channel_specs": bundle.channel_specs,
        "fs_hz": fs_hz,
        "N_tot": N_tot,
        "N_tr": N_tr,
        "N_ev": N_ev,
        "L_rir": bundle.L_rir,
        "freqs_rir": bundle.freqs_rir,
        "exterior_mode": exterior_mode,
        "s_ext": s_ext,
        "x_ref_clean": x_ref_clean,
        "x_ref": x_ref,
        "n_ref": n_ref,
        "d_ctrl_orig_A": d_ctrl_orig_A,
        "d_ctrl": d_ctrl,
        "d_eval_orig_A": d_eval_orig_A,
        "d_eval": d_eval,
        "d_mon_orig_A": d_mon_orig_A,
        "d_mon": d_mon,
        "g_ctrl_rir": bundle.g_ctrl_rir,
        "g_eval_rir": bundle.g_eval_rir,
        "g_mon_rir": bundle.g_mon_rir,
        "f_ref_rir": bundle.f_ref_rir,
        "h_ref_rir": bundle.h_ref_rir,
        "S_ext_rir": S_ext_rir,
        "sigma_ref": sigma_ref,
        "H_ref_f": bundle.H_ref_f,
        "H_ext_ctrl_f": bundle.H_off_B_ctrl_f,
        "H_ext_eval_f": bundle.H_off_B_eval_f,
        "G_ctrl_f": bundle.G_ctrl_f,
        "G_eval_f": bundle.G_eval_f,
        "F_ref_f": bundle.F_ref_f,
        "eval_coords": bundle.eval_coords,
        "ctrl_coords": bundle.ctrl_coords,
        "mon_coords": bundle.mon_coords,
        "actuator_coords": bundle.actuator_coords,
        "ref_coords_ext": bundle.ref_coords_ext,
        "preview_energy_stats": preview_stats,
        "unobserved_ratio_db": round(
            float(10.0 * np.log10(max(float(np.mean(unobs_eval ** 2)), 1e-30) / max(float(np.mean(d_eval_ext_B ** 2)), 1e-30))),
            2,
        ),
    }


def _channel_transfer_magnitudes(
    spec: ChannelActuatorSpec,
    freqs_hz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute |X/V|^2 and Re(Y_e) on arbitrary `freqs_hz` from channel's discrete state-space."""
    ss = spec.discrete_ss
    w_norm = 2.0 * np.pi * freqs_hz / float(ss.fs_hz)
    z_inv = np.exp(-1j * w_norm)
    F = freqs_hz.size
    hx2 = np.zeros(F, dtype=np.float64)
    ye_re = np.zeros(F, dtype=np.float64)
    I3 = np.eye(3, dtype=np.complex128)
    for k in range(F):
        if freqs_hz[k] <= 0.0:
            continue
        # H(z) = C * (z*I - A)^{-1} * B + D
        z_val = np.exp(1j * w_norm[k])
        res = np.linalg.solve(z_val * I3 - ss.A, ss.B)
        x_tf = complex(ss.C_x @ res + ss.D_x)
        i_tf = complex(ss.C_i @ res + ss.D_i)
        hx2[k] = abs(x_tf) ** 2
        ye_re[k] = max(float(np.real(i_tf)), 0.0)
    return hx2, ye_re


def _solve_noncausal_u_from_d_fft_hetero(
    d_target: np.ndarray,
    g_rir: np.ndarray,
    fs_hz: int,
    reg_rel: float = 1e-9,
    channel_specs: Sequence[ChannelActuatorSpec] | None = None,
    crest_factor: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Solve noncausal frequency-domain optimal actuator drive `u_nc(t)` with heterogeneous
    per-channel SI constraints `(Vmax_eff[b], Xmax_eff[b], Pmax_eff[b])`.
    """
    M, N = d_target.shape
    _, B, L_g = g_rir.shape
    nfft = 1 << int(np.ceil(np.log2(N + L_g)))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(fs_hz))
    F = freqs.size
    D_f = np.fft.rfft(d_target, n=nfft, axis=1)
    G_f = np.fft.rfft(g_rir, n=nfft, axis=2)

    U_f = np.zeros((B, F), dtype=np.complex128)
    active_bins = np.where((freqs >= 15.0) & (freqs <= 0.48 * fs_hz))[0]
    G_act = G_f[:, :, active_bins]
    D_act = D_f[:, active_bins]
    GhG_act = np.einsum("mbf,mcf->fbc", G_act.conj(), G_act)
    Ghd_act = np.einsum("mbf,mf->fb", G_act.conj(), D_act)
    tr_act = np.maximum(np.real(np.trace(GhG_act, axis1=1, axis2=2)) / float(max(B, 1)), 1e-24)
    reg_eff = max(float(reg_rel), 1e-10)
    eye_B = np.eye(B, dtype=np.complex128)[None, :, :]
    A_init = GhG_act + (reg_eff * tr_act)[:, None, None] * eye_B
    U_act = np.linalg.solve(A_init, -Ghd_act[:, :, None])[:, :, 0]
    U_f[:, active_bins] = U_act.T

    dual_iters = 0
    if channel_specs is not None:
        hx_abs2_bf = np.zeros((B, F), dtype=np.float64)
        ye_re_bf = np.zeros((B, F), dtype=np.float64)
        v_rms_lim2 = np.zeros(B, dtype=np.float64)
        x_rms_lim2 = np.zeros(B, dtype=np.float64)
        p_lim = np.zeros(B, dtype=np.float64)
        cf = max(float(crest_factor), 1.0)
        for b, spec in enumerate(channel_specs):
            hx2, yer = _channel_transfer_magnitudes(spec, freqs)
            hx_abs2_bf[b] = hx2
            ye_re_bf[b] = yer
            v_rms_lim2[b] = (spec.effective_vmax_v / cf) ** 2
            x_rms_lim2[b] = (spec.effective_xmax_m / cf) ** 2
            p_lim[b] = spec.effective_pmax_w

        w_p = np.full(F, 2.0, dtype=np.float64)
        w_p[0] = 1.0
        if nfft % 2 == 0:
            w_p[-1] = 1.0
        parseval_scale = w_p / (float(nfft) * float(N))

        def _eval_u_stats(Uf: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            u2 = np.abs(Uf) ** 2
            v2 = u2 @ parseval_scale
            x2 = (u2 * hx_abs2_bf) @ parseval_scale
            pw = (u2 * ye_re_bf) @ parseval_scale
            return v2, x2, pw

        v2, x2, pw = _eval_u_stats(U_f)
        if np.any(v2 > v_rms_lim2) or np.any(x2 > x_rms_lim2) or np.any(pw > p_lim):
            tr_scale = max(float(np.mean(tr_act)), 1e-12)
            hx_act = hx_abs2_bf[:, active_bins].T          # (F_a, B)
            ye_act = ye_re_bf[:, active_bins].T            # (F_a, B)
            hx_mean = np.maximum(np.mean(hx_act, axis=0), 1e-12)
            ye_mean = np.maximum(np.mean(ye_act, axis=0), 1e-12)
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
                    + hx_act * lam_x[None, :]
                    + ye_act * lam_p[None, :]
                    + 1e-10 * tr_scale
                )
                A_batch = GhG_act.copy()
                A_batch[:, diag_idx, diag_idx] += pen
                U_act = np.linalg.solve(A_batch, -Ghd_act[:, :, None])[:, :, 0]
                U_f[:, active_bins] = U_act.T
                v2, x2, pw = _eval_u_stats(U_f)

            ratio_max = np.maximum.reduce([v2 / v_rms_lim2, x2 / x_rms_lim2, pw / p_lim, np.ones(B)])
            U_f = U_f / np.sqrt(ratio_max)[:, None]

    u_time = np.fft.irfft(U_f, n=nfft, axis=1)[:, :N]
    return u_time, {"nfft": nfft, "dual_iters": dual_iters}


def _eval_u_on_common_linear_plant_e(
    u_full: np.ndarray,
    scene: dict[str, Any],
    channel_specs: Sequence[ChannelActuatorSpec],
    apply_si_projector: bool = False,
) -> dict[str, Any]:
    """Evaluate `u_full` on the shared padded linear plant with heterogeneous channel telemetry."""
    N_tr = int(scene["N_tr"])
    N_tot = int(scene["N_tot"])
    fs_hz = int(scene["fs_hz"])

    if apply_si_projector:
        proj = HeterogeneousActuatorProjectorE(
            channel_specs=channel_specs, fs_hz=fs_hz,
            mode="state_space_excursion_qp", robust_x_ratio=0.92, robust_v_ratio=0.96,
        )
        u_applied = proj.project_block(u_full)
        proj_stats = proj.summary()
    else:
        u_applied = u_full
        proj_stats = None

    y_eval_full = linear_mimo_apply(u_applied, scene["g_eval_rir"])
    d_ev = scene["d_eval"][:, N_tr:N_tot]
    p_ev = d_ev + y_eval_full[:, N_tr:N_tot]
    p_orig_A = scene["d_eval_orig_A"][:, N_tr:N_tot] if "d_eval_orig_A" in scene else None

    met = evaluate_multiband_active_metrics(
        p_off_B=d_ev,
        p_on_C=p_ev,
        eval_coords=scene["eval_coords"],
        room_dims=scene["room"].dimensions_m,
        fs_hz=float(fs_hz),
        p_orig_A=p_orig_A,
    )

    u_ev = u_applied[:, N_tr:N_tot]
    _i_arr, x_arr, p_arr = simulate_channel_states_e(u_ev, channel_specs)
    si_audit = check_channel_si_bounds(u_ev, x_arr, p_arr, channel_specs, eval_start_sample=0, tol_ratio=1.005)
    return {
        "metrics": met,
        "u_peak_v": si_audit["u_peak_v"],
        "x_peak_mm": si_audit["x_peak_mm"],
        "p_avg_max_w": si_audit["p_avg_max_w"],
        "within_si_bounds": si_audit["within_si_bounds"],
        "si_feasibility_status": si_audit["si_feasibility_status"],
        "projector_summary": proj_stats,
    }


def run_matched_causal_ladder_e(
    scene: dict[str, Any],
    channel_specs: Sequence[ChannelActuatorSpec] | None = None,
    fir_len_taps: int = 128,
    reg_rel_causal: float = 1e-3,
    smooth_rel_causal: float = 1e-4,
    objective_mode: str = "balanced_multiband",
    enforce_convergence: bool = True,
    enforce_a2_monotonicity: bool = True,
) -> dict[str, Any]:
    """
    Execute the matched feasibility ladder (`A0..B1`) on `scene` with heterogeneous per-channel
    bounds, enforced solver convergence (`BUG-051`), and strict `B0 <= A2_noncausal_fir` &
    `B0 <= A2_model_oracle` checks (`BUG-052`).
    """
    specs = tuple(scene["channel_specs"] if channel_specs is None else channel_specs)
    N_tr = int(scene["N_tr"])
    N_tot = int(scene["N_tot"])
    fs_hz = int(scene["fs_hz"])

    u_a0_in, _ = _solve_noncausal_u_from_d_fft_hetero(scene["d_eval"], scene["g_eval_rir"], fs_hz=fs_hz, reg_rel=1e-9)
    res_a0_in = _eval_u_on_common_linear_plant_e(u_a0_in, scene, specs, apply_si_projector=False)

    u_a0_ctrl, _ = _solve_noncausal_u_from_d_fft_hetero(scene["d_ctrl"], scene["g_ctrl_rir"], fs_hz=fs_hz, reg_rel=1e-6)
    res_a0_ctrl = _eval_u_on_common_linear_plant_e(u_a0_ctrl, scene, specs, apply_si_projector=False)

    u_a1_up, a1_info = _solve_noncausal_u_from_d_fft_hetero(
        scene["d_eval"], scene["g_eval_rir"], fs_hz=fs_hz, reg_rel=1e-9, channel_specs=specs, crest_factor=1.0,
    )
    res_a1_up = _eval_u_on_common_linear_plant_e(u_a1_up, scene, specs, apply_si_projector=False)
    res_a1_lo = _eval_u_on_common_linear_plant_e(u_a1_up, scene, specs, apply_si_projector=True)

    u_a2_or = _apply_noncausal_ref_wiener(
        scene["x_ref"], scene["d_ctrl"], scene["g_ctrl_rir"], fs_hz=fs_hz, n_train=N_tr,
        mode="model_oracle", scene=scene,
    )
    res_a2_or_unc = _eval_u_on_common_linear_plant_e(u_a2_or, scene, specs, apply_si_projector=False)
    res_a2_or_si = _eval_u_on_common_linear_plant_e(u_a2_or, scene, specs, apply_si_projector=True)

    u_a2_cal = _apply_noncausal_ref_wiener(
        scene["x_ref"], scene["d_ctrl"], scene["g_ctrl_rir"], fs_hz=fs_hz, n_train=N_tr,
        mode="calibrated_train_only", scene=scene,
    )
    res_a2_cal_unc = _eval_u_on_common_linear_plant_e(u_a2_cal, scene, specs, apply_si_projector=False)

    fit_b0 = fit_causal_field_fir_d1(
        scene["x_ref"][:, :N_tr], scene["d_ctrl"][:, :N_tr], scene["g_ctrl_rir"],
        fs_hz=fs_hz, L_w=fir_len_taps, reg_rel=reg_rel_causal, smooth_rel=smooth_rel_causal,
        objective_mode=objective_mode, solver_method="precond_cg", tol=1e-6, max_iter=1000,
        enforce_convergence=enforce_convergence,
    )
    u_b0 = linear_mimo_apply(scene["x_ref"], fit_b0["W_fir"])
    res_b0 = _eval_u_on_common_linear_plant_e(u_b0, scene, specs, apply_si_projector=False)
    res_b1 = _eval_u_on_common_linear_plant_e(u_b0, scene, specs, apply_si_projector=True)

    cut = min(512, N_tot // 4)
    x_mut = scene["x_ref"][:, : 2 * cut].copy()
    x_mut[:, cut:] = x_mut[:, cut:] * -3.0 + 2.5
    proj_a = HeterogeneousActuatorProjectorE(specs, fs_hz=fs_hz, mode="state_space_excursion_qp", robust_x_ratio=0.92, robust_v_ratio=0.96)
    proj_b = HeterogeneousActuatorProjectorE(specs, fs_hz=fs_hz, mode="state_space_excursion_qp", robust_x_ratio=0.92, robust_v_ratio=0.96)
    ua = proj_a.project_block(linear_mimo_apply(scene["x_ref"][:, : 2 * cut], fit_b0["W_fir"]))
    ub = proj_b.project_block(linear_mimo_apply(x_mut, fit_b0["W_fir"]))
    prefix_diff = float(np.max(np.abs(ua[:, :cut] - ub[:, :cut])))

    shift = fir_len_taps // 2
    x_shift_tr = np.zeros_like(scene["x_ref"][:, :N_tr])
    x_shift_tr[:, :-shift] = scene["x_ref"][:, shift:N_tr]
    fit_nc_lag = fit_causal_field_fir_d1(
        x_shift_tr, scene["d_ctrl"][:, :N_tr], scene["g_ctrl_rir"],
        fs_hz=fs_hz, L_w=fir_len_taps + shift, reg_rel=reg_rel_causal, smooth_rel=smooth_rel_causal,
        objective_mode=objective_mode, solver_method="precond_cg", tol=1e-6, max_iter=1000,
        enforce_convergence=enforce_convergence,
    )
    x_shift_full = np.zeros_like(scene["x_ref"])
    x_shift_full[:, :-shift] = scene["x_ref"][:, shift:]
    u_nc_lag = linear_mimo_apply(x_shift_full, fit_nc_lag["W_fir"])
    res_nc_lag = _eval_u_on_common_linear_plant_e(u_nc_lag, scene, specs, apply_si_projector=False)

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

    per_band_summary: dict[str, dict[str, Any]] = {}
    monotonicity_violations: list[str] = []
    tol_db = 0.35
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

    c_a0 = SceneContract.build("A0_in_sample", scene["contract_arrays"], scene["contract_meta"])
    c_b1 = SceneContract.build("B1_causal_si", scene["contract_arrays"], scene["contract_meta"])
    c_b1.assert_matched_with(c_a0)

    return {
        "arch_id": scene["arch_id"],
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
                "si_feasibility_status": v["si_feasibility_status"],
            }
            for k, v in tiers.items()
        },
        "b0_solver_info": fit_b0["solver_info"],
        "a2_ncl_solver_info": fit_nc_lag["solver_info"],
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
