"""
field_limits.py
Phase D (D2 — Fundamental Limits Decomposition).

Cleanly decomposes active acoustic control limits into orthogonal physical bottlenecks:
  - D2.1 Spatial Controllability Bound (pure projection E_min = ||(I - A A+) B||_F^2,
         SVD singular spectrum, effective rank threshold sweep, condition number, vs
         regularized Oracle vs SI-constrained Oracle — never conflating reg with projection!).
  - D2.2 Observability / Reference Coherence Bound (S_{d|x} = S_dd - S_dx S_xx^+ S_xd,
         regularized inverse sensitivity sweep, multiple coherence gamma_m^2, and exact
         joint noncausal reference+actuator bound A2 — NEVER summing independent dBs!).
  - D2.3 Causal Preview Histogram (tau_preview = tau_primary - tau_ref - tau_secondary - tau_elec)
         explicitly labeled as delay diagnostic (necessary, not sufficient for causal cancellation).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.physics.modal_solver import SPEED_OF_SOUND_DEFAULT
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2

PHASE_D_BANDS: tuple[tuple[str, float, float], ...] = (
    ("20-30", 20.0, 30.0),
    ("30-80", 30.0, 80.0),
    ("80-250", 80.0, 250.0),
    ("250-500", 250.0, 500.0),
    ("500-1000", 500.0, 1000.0),
    ("1000-2000", 1000.0, 2000.0),
)


def ideal_coherence_for_target_db(target_db: float) -> float:
    """Exact theoretical minimum squared coherence gamma^2 = 1 - 10^(-target_db / 10)."""
    return float(1.0 - 10.0 ** (-float(target_db) / 10.0))


def _hermitian_sqrt(S: np.ndarray) -> np.ndarray:
    """Compute Hermitian positive semi-definite square root S^(1/2) via eigh."""
    Sh = 0.5 * (S + S.conj().T)
    w, V = np.linalg.eigh(Sh)
    return V * np.sqrt(np.maximum(w, 0.0))[None, :]


def _solve_svd_pinv(A: np.ndarray, rcond: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """Return (A_pinv, singular_values) via full SVD."""
    U, s, Vh = np.linalg.svd(A, full_matrices=False)
    if s.size == 0 or s[0] <= 0.0:
        return np.zeros((A.shape[1], A.shape[0]), dtype=np.complex128), s
    s_inv = np.where(s > rcond * s[0], 1.0 / np.maximum(s, 1e-30), 0.0)
    return (Vh.conj().T * s_inv[None, :]) @ U.conj().T, s


def _solve_tikhonov(A: np.ndarray, B: np.ndarray, reg_rel: float = 1e-4) -> np.ndarray:
    """Solve regularized min ||A X - B||_F^2 + reg * ||X||_F^2 via SVD (never explicit matrix inversion)."""
    U, s, Vh = np.linalg.svd(A, full_matrices=False)
    if s.size == 0 or s[0] <= 0.0:
        return np.zeros((A.shape[1], B.shape[1]), dtype=np.complex128)
    lam = float(reg_rel) * (float(s[0]) ** 2)
    filt = s / (s ** 2 + lam)
    return (Vh.conj().T * filt[None, :]) @ (U.conj().T @ B)


def decompose_fundamental_limits(
    scene: dict[str, Any],
    speaker: SpeakerDigitalTwinV2,
    eval_coords: np.ndarray,
    actuator_coords: np.ndarray,
    q_weights: np.ndarray | None = None,
    ref_snr_db: float = 40.0,
    reg_rel_oracle: float = 1e-4,
    electronics_delay_us: float = 300.0,
    crest_factor_design: float = 3.5,
    rank_thresholds: tuple[float, ...] = (1e-1, 1e-2, 1e-3, 1e-4),
    inv_reg_sweep: tuple[float, ...] = (0.0, 1e-8, 1e-6, 1e-4),
) -> dict[str, Any]:
    """
    Execute full D2.1 + D2.2 + D2.3 decomposition across all frequencies and Phase D bands.

    Returns:
      - `per_band_rows`: list of dicts (projection, reg_oracle, si_oracle, ref_only, joint_a2,
        flanking_ceiling, mean_coherence, effective_rank, cond_number, preview_median_ms, bottleneck)
      - `per_freq_summary`: arrays/lists of rank, condition number, coherence & dB bounds vs f
      - `inv_reg_sensitivity`: sensitivity of reference bound to inverse regularization
      - `preview_histogram`: exact D2.3 tau_preview quantiles & fraction positive
    """
    f = np.asarray(scene["freqs_hz"], dtype=np.float64)
    F = f.size
    df = float(f[1] - f[0]) if F >= 2 else 1.0
    H_s = np.asarray(scene["H_s_eval"], dtype=np.complex128)      # (M, K_s, F)
    H_flank = np.asarray(scene["H_flank_eval"], dtype=np.complex128)
    H_ref = np.asarray(scene["H_ref"], dtype=np.complex128)       # (R, K_s, F)
    G = np.asarray(scene["G_eval"], dtype=np.complex128)          # (M, B_ch, F)
    S_ss = np.asarray(scene["S_ss"], dtype=np.complex128)         # (K_s, K_s, F)

    M, K_s, _ = H_s.shape
    R = H_ref.shape[0]
    B_ch = G.shape[1]

    if q_weights is None:
        q = np.ones(M, dtype=np.float64) / float(M)
    else:
        q = np.asarray(q_weights, dtype=np.float64)
        q = q / np.sum(q)
    q_sqrt = np.sqrt(q)

    # SI per-frequency voltage ceiling per channel (converting peak limits to RMS spectral ceiling)
    lim = speaker.compute_physical_limits(f)
    v_lim_pk = np.asarray(lim["v_lim_peak_v"], dtype=np.float64)  # (F,) peak voltage ceiling [V]
    # Allocate RMS broadband budget across active spectrum with design crest factor
    active_bw = max(float(np.sum((f >= 20.0) & (f <= 2000.0)) * df), 1.0)
    v_psd_ceil = (v_lim_pk / max(crest_factor_design, 1.5)) ** 2 / active_bw  # [V^2 / Hz]

    # Reference sensor noise PSD floor calibrated to mean incident ref signal energy at `ref_snr_db`
    ref_sig_e_f = np.zeros(F, dtype=np.float64)
    for k in range(F):
        S_xx_clean = H_ref[:, :, k] @ S_ss[:, :, k] @ H_ref[:, :, k].conj().T
        ref_sig_e_f[k] = float(np.real(np.trace(S_xx_clean))) / float(max(R, 1))
    mean_ref_psd = max(float(np.mean(ref_sig_e_f[ref_sig_e_f > 0])) if np.any(ref_sig_e_f > 0) else 1e-12, 1e-30)
    sigma2_n_ref = mean_ref_psd * (10.0 ** (-float(ref_snr_db) / 10.0))

    # Per-frequency energy ledgers [Pa^2 / Hz]
    E_off_f = np.zeros(F, dtype=np.float64)
    E_flank_f = np.zeros(F, dtype=np.float64)
    E_proj_f = np.zeros(F, dtype=np.float64)
    E_reg_f = np.zeros(F, dtype=np.float64)
    E_si_f = np.zeros(F, dtype=np.float64)
    E_ref_f = np.zeros(F, dtype=np.float64)
    E_joint_a2_f = np.zeros(F, dtype=np.float64)
    coherence_q_f = np.zeros(F, dtype=np.float64)
    cond_f = np.zeros(F, dtype=np.float64)
    eff_rank_by_thr = {thr: np.zeros(F, dtype=np.int32) for thr in rank_thresholds}
    ref_reg_sweep_E = {eps: np.zeros(F, dtype=np.float64) for eps in inv_reg_sweep}

    for k in range(F):
        Sk = S_ss[:, :, k]
        S_half = _hermitian_sqrt(Sk)
        Dk = H_s[:, :, k] @ S_half            # (M, K_s)
        Fk_fl = H_flank[:, :, k] @ S_half     # (M, K_s)
        Gk = G[:, :, k]                       # (M, B_ch)

        A = q_sqrt[:, None] * Gk              # (M, B_ch)
        B_mat = q_sqrt[:, None] * Dk          # (M, K_s)
        e_off = float(np.sum(np.abs(B_mat) ** 2))
        e_fl = float(np.sum(np.abs(q_sqrt[:, None] * Fk_fl) ** 2))
        E_off_f[k] = e_off
        E_flank_f[k] = e_fl
        if e_off <= 1e-30:
            continue

        # --- D2.1 Spatial Controllability Bound (Pure Projection vs Reg vs SI) ---
        A_pinv, sv = _solve_svd_pinv(A, rcond=1e-10)
        if sv.size > 0 and sv[0] > 0.0:
            cond_f[k] = float(sv[0] / max(float(sv[-1]), 1e-30))
            for thr in rank_thresholds:
                eff_rank_by_thr[thr][k] = int(np.sum(sv >= thr * sv[0]))

        U_proj = -A_pinv @ B_mat
        R_proj = B_mat + A @ U_proj
        E_proj_f[k] = float(np.sum(np.abs(R_proj) ** 2))

        U_reg = -_solve_tikhonov(A, B_mat, reg_rel=reg_rel_oracle)
        R_reg = B_mat + A @ U_reg
        E_reg_f[k] = float(np.sum(np.abs(R_reg) ** 2))

        # SI-constrained per-channel RMS spectral ceiling check & exact proportional scaling
        u_psd_ch = np.sum(np.abs(U_reg) ** 2, axis=1)  # (B_ch,) [V^2 / Hz]
        max_u_psd = float(np.max(u_psd_ch)) if u_psd_ch.size > 0 else 0.0
        if max_u_psd > v_psd_ceil[k] and max_u_psd > 0.0:
            alpha_si = float(np.sqrt(v_psd_ceil[k] / max_u_psd))
            U_si = alpha_si * U_reg
        else:
            U_si = U_reg
        E_si_f[k] = float(np.sum(np.abs(B_mat + A @ U_si) ** 2))

        # --- D2.2 Observability / Reference Coherence Bound & Joint Noncausal Bound A2 ---
        Hr = H_ref[:, :, k]
        S_xx = Hr @ Sk @ Hr.conj().T + sigma2_n_ref * np.eye(R, dtype=np.complex128)
        S_dx = H_s[:, :, k] @ Sk @ Hr.conj().T  # (M, R)
        S_dd_diag = np.real(np.sum(np.abs(Dk) ** 2, axis=1))  # (M,)

        tr_xx = max(float(np.real(np.trace(S_xx))), 1e-30)
        for eps in inv_reg_sweep:
            S_xx_r = S_xx + (eps * tr_xx) * np.eye(R, dtype=np.complex128)
            S_xx_inv, _ = _solve_svd_pinv(S_xx_r, rcond=1e-12)
            # Conditional residual diag: S_{d|x,mm} = S_dd,mm - Re(S_dx[m] S_xx^+ S_dx[m]^H)
            expl_diag = np.real(np.sum((S_dx @ S_xx_inv) * S_dx.conj(), axis=1))
            res_diag = np.maximum(S_dd_diag - expl_diag, 0.0)
            ref_reg_sweep_E[eps][k] = float(np.sum(q * res_diag))
            if eps == 1e-8:
                E_ref_f[k] = float(np.sum(q * res_diag))
                gamma2_m = np.clip(1.0 - res_diag / np.maximum(S_dd_diag, 1e-30), 0.0, 1.0)
                coherence_q_f[k] = float(np.sum(q * gamma2_m))

                # Exact Joint Noncausal Bound A2 (measured references + actuator span, NO dB summing!)
                # Optimal noncausal reference filter W_x* = -A^+ Q^(1/2) S_dx S_xx^+
                W_x = -A_pinv @ (q_sqrt[:, None] * (S_dx @ S_xx_inv))  # (B_ch, R)
                # Residual energy: E_off + tr(Q G W_x S_xx W_x^H G^H) + 2 Re tr(Q G W_x S_xd)
                AW = A @ W_x  # (M, R)
                term_quad = float(np.real(np.sum((AW @ S_xx) * AW.conj())))
                term_cross = 2.0 * float(np.real(np.sum(AW * (q_sqrt[:, None] * S_dx).conj())))
                E_joint_a2_f[k] = max(e_off + term_quad + term_cross, E_proj_f[k], E_ref_f[k], 0.0)

    # --- D2.3 Causal Preview Delay Diagnostic ---
    # tau_preview(m, b, s) = tau_primary(m, s) - min_r tau_ref(r, s) - tau_secondary(m, b) - tau_elec
    ap_int = np.asarray(scene["aperture_coords_int"], dtype=np.float64)
    tau_ext = np.asarray(scene["tau_ext_s"], dtype=np.float64)   # (P_ap, K_s)
    tau_ref = np.asarray(scene["tau_ref_s"], dtype=np.float64)   # (R, K_s)
    d_ap_eval = np.linalg.norm(eval_coords[:, None, :] - ap_int[None, :, :], axis=2) / SPEED_OF_SOUND_DEFAULT  # (M, P_ap)
    tau_sec = np.linalg.norm(eval_coords[:, None, :] - actuator_coords[None, :, :], axis=2) / SPEED_OF_SOUND_DEFAULT  # (M, B_ch)
    tau_elec_s = float(electronics_delay_us) * 1e-6

    # Shortest acoustic path from each exterior source s -> aperture -> eval point m
    tau_prim_ms = np.min(d_ap_eval[:, :, None] + tau_ext[None, :, :], axis=1)  # (M, K_s)
    tau_ref_min = np.min(tau_ref, axis=0)                                      # (K_s,)
    # Nearest actuator travel delay per eval point (best-case actuator preview) & median across actuators
    tau_sec_nearest = np.min(tau_sec, axis=1)                                  # (M,)
    preview_all_ms = (tau_prim_ms[:, :, None] - tau_ref_min[None, :, None] - tau_sec[:, None, :] - tau_elec_s) * 1e3
    preview_nearest_ms = (tau_prim_ms - tau_ref_min[None, :] - tau_sec_nearest[:, None] - tau_elec_s) * 1e3

    preview_hist = {
        "diagnostic_note": "Delay diagnostic only (necessary, NOT sufficient for causal broadband cancellation).",
        "electronics_delay_us": electronics_delay_us,
        "nearest_actuator_preview_ms": {
            "p05": round(float(np.percentile(preview_nearest_ms, 5.0)), 3),
            "p25": round(float(np.percentile(preview_nearest_ms, 25.0)), 3),
            "median": round(float(np.median(preview_nearest_ms)), 3),
            "p75": round(float(np.percentile(preview_nearest_ms, 75.0)), 3),
            "frac_positive_pct": round(float(100.0 * np.mean(preview_nearest_ms > 0.0)), 2),
            "frac_ge_1ms_pct": round(float(100.0 * np.mean(preview_nearest_ms >= 1.0)), 2),
        },
        "all_actuator_pairs_preview_ms": {
            "p05": round(float(np.percentile(preview_all_ms, 5.0)), 3),
            "median": round(float(np.median(preview_all_ms)), 3),
            "frac_positive_pct": round(float(100.0 * np.mean(preview_all_ms > 0.0)), 2),
        },
    }

    # Aggregate strictly by linear energy across Phase D bands
    def _band_db(num_f: np.ndarray, den_f: np.ndarray, mask: np.ndarray) -> float:
        e_n = float(np.sum(num_f[mask]) * df)
        e_d = float(np.sum(den_f[mask]) * df)
        return round(float(10.0 * np.log10(max(e_n, 1e-30) / max(e_d, 1e-30))), 3)

    per_band_rows = []
    for b_name, f_lo, f_hi in PHASE_D_BANDS:
        mb = (f >= f_lo) & (f <= f_hi)
        if not np.any(mb):
            continue
        dl_proj = _band_db(E_off_f, E_proj_f, mb)
        dl_reg = _band_db(E_off_f, E_reg_f, mb)
        dl_si = _band_db(E_off_f, E_si_f, mb)
        dl_ref = _band_db(E_off_f, E_ref_f, mb)
        dl_a2 = _band_db(E_off_f, E_joint_a2_f, mb)
        dl_flank = _band_db(E_off_f, E_flank_f, mb)
        mean_coh = round(float(np.mean(coherence_q_f[mb])), 4)
        mean_r_1e2 = round(float(np.mean(eff_rank_by_thr[1e-2][mb])), 2)
        mean_r_1e3 = round(float(np.mean(eff_rank_by_thr[1e-3][mb])), 2)
        med_cond = round(float(np.median(cond_f[mb])), 2)

        # Bottleneck attribution
        if dl_proj < 10.0 and dl_proj <= dl_ref:
            bottleneck = "spatial_controllability_rank_limited"
        elif dl_ref < dl_proj - 1.5:
            bottleneck = "reference_observability_coherence_limited"
        elif dl_si < dl_reg - 1.5:
            bottleneck = "actuator_si_headroom_limited"
        elif preview_hist["nearest_actuator_preview_ms"]["frac_positive_pct"] < 50.0:
            bottleneck = "causal_preview_delay_limited"
        else:
            bottleneck = "joint_controllability_and_causality"

        per_band_rows.append({
            "band_hz": b_name,
            "is_exploratory": bool(b_name in ("20-30", "1000-2000")),
            "n_actuators": B_ch,
            "n_refs": R,
            "n_sources": K_s,
            "pure_projection_a0_db": dl_proj,
            "reg_oracle_db": dl_reg,
            "si_constrained_a1_db": dl_si,
            "reference_only_bound_db": dl_ref,
            "joint_noncausal_a2_db": dl_a2,
            "flanking_bypass_ceiling_db": dl_flank,
            "mean_squared_coherence": mean_coh,
            "eff_rank_1e2": mean_r_1e2,
            "eff_rank_1e3": mean_r_1e3,
            "median_cond_number": med_cond,
            "preview_nearest_median_ms": preview_hist["nearest_actuator_preview_ms"]["median"],
            "dominant_bottleneck": bottleneck,
        })

    # Inverse regularization sensitivity summary over modal band (80-250 Hz)
    m_mod = (f >= 80.0) & (f <= 250.0)
    inv_sens = {
        f"eps_{eps:.0e}": _band_db(E_off_f, ref_reg_sweep_E[eps], m_mod)
        for eps in inv_reg_sweep
    }

    return {
        "per_band_rows": per_band_rows,
        "inv_reg_sensitivity_80_250_db": inv_sens,
        "preview_histogram": preview_hist,
        "coherence_theory_table": {
            f"{t}dB": round(ideal_coherence_for_target_db(t) * 100.0, 3)
            for t in (10, 15, 20, 25, 30)
        },
        "model_dependence_note": "Bounds are fundamental strictly within the validated D1 exterior-boundary-interior model class.",
    }
