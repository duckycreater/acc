"""
oracle_solver.py
Tier-A Noncausal Global Pressure-Matching Oracle Solver & SVD Controllability Analyzer
for AAS-Bar Acoustic Research V4.1 (Roadmap Section 05).

Mathematical formulation:
    p_res(f) = d(f) + G(f) u(f)
    min_u  || Q^(1/2) (d(f) + G(f) u(f)) ||_2^2  +  lambda || u(f) ||_2^2

Solved strictly via compact SVD (NEVER direct matrix inversion):
    G_w = Q^(1/2) G = U Sigma V^H
    u*(f; lambda) = -V diag(sigma_i / (sigma_i^2 + lambda)) U^H Q^(1/2) d(f)

Two Tier-A Oracle Bounds:
  1. Tier A-Unconstrained (lambda = 0, numerical rcond): pure acoustic geometry upper bound.
  2. Tier A-Constrained (physical SpeakerDigitalTwinV2 limits: Xmax, Vmax, Pmax_bar, P_total):
     exact monotonic Tikhonov bisection + per-bar feasibility enforcement so every physical
     actuator constraint holds in SI units.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.evaluation.metrics import compute_spatial_metrics_from_complex_field
from src.physics.modal_solver import AnalyticalModalSolver
from src.physics.speaker_twin_v2 import P_REF_PA, SpeakerDigitalTwinV2

CREST_FACTOR_BROADBAND = 3.0  # ~9.5 dB peak-to-RMS crest factor for realistic urban noise


def solve_pressure_matching_svd(
    G: np.ndarray,
    d: np.ndarray,
    q_weights: np.ndarray | None = None,
    lam: float = 0.0,
    rcond: float = 1e-10,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Solve single-frequency regularized pressure matching via SVD.

    Parameters
    ----------
    G         : (M, B) complex transfer matrix
    d         : (M,) complex primary disturbance pressure vector
    q_weights : optional (M,) non-negative spatial weights (defaults to uniform 1/M)
    lam       : Tikhonov regularization parameter >= 0
    rcond     : singular value cutoff relative to sigma_max for rank-deficiency safety

    Returns
    -------
    u_opt : (B,) complex optimal actuator drive vector
    diag  : controllability diagnostics (singular values, effective rank, condition number,
            orthogonal residual energy ratio)
    """
    G_c = np.asarray(G, dtype=np.complex128)
    d_c = np.asarray(d, dtype=np.complex128).ravel()
    M, B = G_c.shape
    if d_c.shape != (M,):
        raise ValueError(f"Dimension mismatch: G is {G_c.shape}, d is {d_c.shape}")

    if q_weights is None:
        q_sqrt = np.full(M, 1.0 / np.sqrt(M), dtype=np.float64)
    else:
        q = np.asarray(q_weights, dtype=np.float64).ravel()
        q = q / np.sum(q)
        q_sqrt = np.sqrt(q)

    Gw = G_c * q_sqrt[:, None]
    dw = d_c * q_sqrt

    U, s, Vh = np.linalg.svd(Gw, full_matrices=False)
    s_max = float(s[0]) if s.size > 0 else 0.0

    if s_max <= 1e-30:
        u_opt = np.zeros(B, dtype=np.complex128)
        return u_opt, {
            "singular_values": s.tolist(),
            "effective_rank_1e2": 0,
            "entropy_effective_rank": 0.0,
            "condition_number": float("inf"),
            "orthogonal_residual_ratio": 1.0,
        }

    # Filter rank-deficient singular values safely
    valid = s > (rcond * s_max)
    filt = np.zeros_like(s)
    if lam <= 0.0:
        filt[valid] = 1.0 / s[valid]
    else:
        filt[valid] = s[valid] / (s[valid] ** 2 + lam)

    uh_d = U.conj().T @ dw
    u_opt = -(Vh.conj().T @ (filt * uh_d))

    # Controllability metrics
    eff_rank_1e2 = int(np.sum(s >= 0.01 * s_max))
    p_sv = s / np.sum(s)
    p_sv_nz = p_sv[p_sv > 1e-18]
    entropy_rank = float(np.exp(-np.sum(p_sv_nz * np.log(p_sv_nz))))

    s_min_valid = float(s[-1]) if s.size == B else 0.0
    cond_num = float(s_max / s_min_valid) if s_min_valid > 1e-15 * s_max else float("inf")

    # Orthogonal residual energy ratio: energy of dw outside col(Gw)
    dw_norm_sq = float(np.sum(np.abs(dw) ** 2))
    proj_sq = float(np.sum(np.abs(uh_d[valid]) ** 2))
    orth_ratio = float(np.clip(1.0 - proj_sq / max(dw_norm_sq, 1e-30), 0.0, 1.0))

    return u_opt, {
        "singular_values": s.tolist(),
        "effective_rank_1e2": eff_rank_1e2,
        "entropy_effective_rank": entropy_rank,
        "condition_number": cond_num,
        "orthogonal_residual_ratio": orth_ratio,
    }


def _evaluate_actuator_usage(
    U_volt: np.ndarray,
    spk_resp: dict[str, np.ndarray],
    crest_factor: float = CREST_FACTOR_BROADBAND,
) -> dict[str, Any]:
    """
    Compute exact SI physical effort across a frequency band for drive matrix U_volt (F, B)
    where |U_volt[f, b]| is the peak harmonic voltage amplitude in bin f.
    """
    # Active electrical power summed across frequency bins: P_b = sum_f 0.5 * |V(f)|^2 * Re(1/Ze(f))
    p_per_v2 = np.maximum(spk_resp["real_power_per_v2"], 0.0)[:, None]  # (F, 1)
    bar_power_w = np.sum((np.abs(U_volt) ** 2) * p_per_v2, axis=0)      # (B,)

    # Broadband RMS voltage and excursion -> peak via crest factor
    v_rms_bar = np.sqrt(0.5 * np.sum(np.abs(U_volt) ** 2, axis=0))
    v_peak_bar = crest_factor * v_rms_bar

    x_per_v = np.abs(spk_resp["X_per_V_m_v"])[:, None]
    x_rms_bar = np.sqrt(0.5 * np.sum((np.abs(U_volt) * x_per_v) ** 2, axis=0))
    x_peak_bar_m = crest_factor * x_rms_bar

    return {
        "bar_power_w": bar_power_w,
        "total_power_w": float(np.sum(bar_power_w)),
        "max_bar_power_w": float(np.max(bar_power_w)) if bar_power_w.size else 0.0,
        "max_bar_v_peak_v": float(np.max(v_peak_bar)) if v_peak_bar.size else 0.0,
        "max_bar_x_peak_mm": float(np.max(x_peak_bar_m) * 1e3) if x_peak_bar_m.size else 0.0,
        "bar_v_peak_v": v_peak_bar,
        "bar_x_peak_mm": x_peak_bar_m * 1e3,
    }


def solve_band_oracle(
    G_ctrl: np.ndarray,
    d_ctrl: np.ndarray,
    freqs_hz: np.ndarray,
    speaker: SpeakerDigitalTwinV2,
    constrained: bool = True,
    total_power_budget_w: float | None = None,
    crest_factor: float = CREST_FACTOR_BROADBAND,
    q_weights: np.ndarray | None = None,
    rcond: float = 1e-10,
) -> dict[str, Any]:
    """
    Solve frequency-domain global pressure matching across F frequency bins.

    Parameters
    ----------
    G_ctrl  : (F, M_ctrl, B) complex voltage-to-pressure transfer matrix [Pa/V]
    d_ctrl  : (F, M_ctrl) complex primary room pressure [Pa]
    freqs_hz: (F,) frequencies [Hz]
    speaker : SpeakerDigitalTwinV2 providing SI limits (Xmax, Vmax, Pmax)
    constrained : if False, solves pure Tier A-Unconstrained (lambda=0).
                  if True, enforces per-bar Xmax, Vmax, Pmax AND optional total_power_budget_w
                  via exact SVD Tikhonov bisection + safety scaling verification.
    """
    F, M, B = G_ctrl.shape
    spk_resp = speaker.evaluate_frequency_response(freqs_hz)

    if q_weights is None:
        q_sqrt = np.full(M, 1.0 / np.sqrt(M), dtype=np.float64)
    else:
        q = np.asarray(q_weights, dtype=np.float64).ravel()
        q = q / np.sum(q)
        q_sqrt = np.sqrt(q)

    # Precompute compact SVDs across all F frequencies once (fast!)
    svds = []
    ctrl_stats = {
        "singular_values_mean": np.zeros(min(M, B), dtype=np.float64),
        "effective_rank_1e2_list": [],
        "entropy_rank_list": [],
        "condition_number_list": [],
        "orthogonal_residual_ratio_list": [],
    }

    for fi in range(F):
        Gw = G_ctrl[fi] * q_sqrt[:, None]
        dw = d_ctrl[fi] * q_sqrt
        U, s, Vh = np.linalg.svd(Gw, full_matrices=False)
        s_max = float(s[0]) if s.size else 0.0
        valid = s > (rcond * s_max) if s_max > 1e-30 else np.zeros_like(s, dtype=bool)
        uh_d = U.conj().T @ dw
        svds.append((s, Vh, uh_d, valid))

        ctrl_stats["singular_values_mean"] += s / F
        ctrl_stats["effective_rank_1e2_list"].append(int(np.sum(s >= 0.01 * s_max)) if s_max > 0 else 0)
        p_sv = s / max(float(np.sum(s)), 1e-30)
        p_nz = p_sv[p_sv > 1e-18]
        ctrl_stats["entropy_rank_list"].append(float(np.exp(-np.sum(p_nz * np.log(p_nz)))))
        s_min = float(s[-1]) if s.size == B else 0.0
        cond = float(s_max / s_min) if (s_max > 0 and s_min > 1e-15 * s_max) else float("inf")
        ctrl_stats["condition_number_list"].append(cond)
        dw_sq = float(np.sum(np.abs(dw) ** 2))
        proj_sq = float(np.sum(np.abs(uh_d[valid]) ** 2))
        ctrl_stats["orthogonal_residual_ratio_list"].append(
            float(np.clip(1.0 - proj_sq / max(dw_sq, 1e-30), 0.0, 1.0))
        )

    def _eval_u_for_lambda(lam_val: float) -> np.ndarray:
        U_mat = np.zeros((F, B), dtype=np.complex128)
        for fi, (s, Vh, uh_d, valid) in enumerate(svds):
            filt = np.zeros_like(s)
            if lam_val <= 0.0:
                filt[valid] = 1.0 / s[valid]
            else:
                filt[valid] = s[valid] / (s[valid] ** 2 + lam_val)
            U_mat[fi] = -(Vh.conj().T @ (filt * uh_d))
        return U_mat

    p_bar_limit = speaker.d.Pmax_w
    p_tot_limit = float("inf") if total_power_budget_w is None else float(total_power_budget_w)
    v_limit = speaker.d.Vmax_v
    x_limit_mm = speaker.d.Xmax_m * 1e3

    def _is_feasible(usage: dict[str, Any]) -> bool:
        return (
            usage["max_bar_power_w"] <= p_bar_limit * (1.0 + 1e-6)
            and usage["total_power_w"] <= p_tot_limit * (1.0 + 1e-6)
            and usage["max_bar_v_peak_v"] <= v_limit * (1.0 + 1e-6)
            and usage["max_bar_x_peak_mm"] <= x_limit_mm * (1.0 + 1e-6)
        )

    U_uncon = _eval_u_for_lambda(0.0)
    usage_uncon = _evaluate_actuator_usage(U_uncon, spk_resp, crest_factor=crest_factor)

    if not constrained or _is_feasible(usage_uncon):
        U_opt = U_uncon
        lam_used = 0.0
        usage_opt = usage_uncon
        constraint_active = False
    else:
        # Monotonic log-space bisection on Tikhonov lambda to find exact feasible boundary
        s_scale = float(np.mean(ctrl_stats["singular_values_mean"][:1]) ** 2)
        lam_lo = max(1e-18, s_scale * 1e-12)
        lam_hi = max(1e-6, s_scale * 1e2)
        while not _is_feasible(_evaluate_actuator_usage(_eval_u_for_lambda(lam_hi), spk_resp, crest_factor)):
            lam_hi *= 10.0
            if lam_hi > 1e18:
                break

        log_lo = np.log10(lam_lo)
        log_hi = np.log10(lam_hi)
        for _ in range(36):
            log_mid = 0.5 * (log_lo + log_hi)
            cand_u = _eval_u_for_lambda(10.0 ** log_mid)
            if _is_feasible(_evaluate_actuator_usage(cand_u, spk_resp, crest_factor)):
                log_hi = log_mid
            else:
                log_lo = log_mid

        lam_used = float(10.0 ** log_hi)
        U_opt = _eval_u_for_lambda(lam_used)
        usage_opt = _evaluate_actuator_usage(U_opt, spk_resp, crest_factor=crest_factor)
        constraint_active = True

        # Exact hard feasibility guarantee (in case numerical edge hits 1+1e-5)
        scale_down = max(
            usage_opt["max_bar_v_peak_v"] / v_limit,
            usage_opt["max_bar_x_peak_mm"] / x_limit_mm,
            np.sqrt(usage_opt["max_bar_power_w"] / p_bar_limit),
            np.sqrt(usage_opt["total_power_w"] / p_tot_limit) if np.isfinite(p_tot_limit) else 0.0,
        )
        if scale_down > 1.0:
            U_opt = U_opt / scale_down
            usage_opt = _evaluate_actuator_usage(U_opt, spk_resp, crest_factor=crest_factor)

    # Identify active limiting mechanism
    active_limit = "none"
    if constraint_active:
        ratios = {
            "excursion_xmax": usage_opt["max_bar_x_peak_mm"] / x_limit_mm,
            "rail_vmax": usage_opt["max_bar_v_peak_v"] / v_limit,
            "bar_thermal_pmax": np.sqrt(usage_opt["max_bar_power_w"] / p_bar_limit),
            "total_power_budget": np.sqrt(usage_opt["total_power_w"] / p_tot_limit) if np.isfinite(p_tot_limit) else 0.0,
        }
        active_limit = max(ratios, key=ratios.get)  # type: ignore[arg-type]

    cond_finite = [c for c in ctrl_stats["condition_number_list"] if np.isfinite(c)]
    return {
        "U_opt_volt": U_opt,
        "lambda_used": lam_used,
        "constraint_active": constraint_active,
        "active_limit": active_limit,
        "effort": {
            "total_power_w": round(usage_opt["total_power_w"], 4),
            "max_bar_power_w": round(usage_opt["max_bar_power_w"], 4),
            "max_bar_v_peak_v": round(usage_opt["max_bar_v_peak_v"], 4),
            "max_bar_x_peak_mm": round(usage_opt["max_bar_x_peak_mm"], 4),
            "xmax_utilization_pct": round(usage_opt["max_bar_x_peak_mm"] / x_limit_mm * 100.0, 2),
            "vmax_utilization_pct": round(usage_opt["max_bar_v_peak_v"] / v_limit * 100.0, 2),
            "pmax_bar_utilization_pct": round(usage_opt["max_bar_power_w"] / p_bar_limit * 100.0, 2),
        },
        "controllability": {
            "singular_values_mean": [round(float(v), 6) for v in ctrl_stats["singular_values_mean"]],
            "effective_rank_1e2_mean": round(float(np.mean(ctrl_stats["effective_rank_1e2_list"])), 3),
            "effective_rank_1e2_min": int(np.min(ctrl_stats["effective_rank_1e2_list"])),
            "entropy_effective_rank_mean": round(float(np.mean(ctrl_stats["entropy_rank_list"])), 3),
            "condition_number_median": round(float(np.median(cond_finite)), 2) if cond_finite else None,
            "condition_number_p90": round(float(np.percentile(cond_finite, 90)), 2) if cond_finite else None,
            "n_rank_deficient_freqs": int(F - len(cond_finite)),
            "orthogonal_residual_ratio_mean": round(float(np.mean(ctrl_stats["orthogonal_residual_ratio_list"])), 4),
            "orthogonal_residual_upper_bound_db": round(
                float(-10.0 * np.log10(max(float(np.mean(ctrl_stats["orthogonal_residual_ratio_list"])), 1e-12))),
                2,
            ),
        },
    }


def build_distributed_aperture_sources(
    room_dims: tuple[float, float, float],
    center_pos: tuple[float, float, float],
    width_m: float = 1.10,
    height_m: float = 1.80,
    ny_pts: int = 3,
    nz_pts: int = 3,
) -> np.ndarray:
    """
    Build a realistic distributed door/window radiating aperture (ny_pts x nz_pts patches)
    on the primary entry wall x = center_pos[0], clamped safely inside room dimensions.
    Prevents unrealistic colocated single-point dipole cancellation artifacts.
    """
    lx, ly, lz = room_dims
    x0, y0, z0 = center_pos
    half_w = min(0.5 * width_m, 0.35 * ly)
    half_h = min(0.5 * height_m, 0.38 * lz)
    ys = np.linspace(max(0.15, y0 - half_w), min(ly - 0.15, y0 + half_w), ny_pts)
    zs = np.linspace(max(0.20, z0 - half_h), min(lz - 0.20, z0 + half_h), nz_pts)
    pts = [[float(np.clip(x0, 0.05, lx - 0.05)), float(y), float(z)] for y in ys for z in zs]
    return np.array(pts, dtype=np.float64)


def evaluate_oracle_configuration(
    modal_solver: AnalyticalModalSolver,
    speaker: SpeakerDigitalTwinV2,
    bar_coords: np.ndarray,
    control_coords: np.ndarray,
    validation_coords: np.ndarray,
    stress_coords: np.ndarray | None,
    freqs_hz: np.ndarray,
    band_hz: tuple[float, float] = (80.0, 250.0),
    nominal_indoor_spl_db: float = 75.0,
    total_power_budget_w: float | None = None,
    compute_plant_mismatch_sensitivity: bool = True,
    primary_source_coords: np.ndarray | None = None,
    incidence_azimuth_deg: float = 25.0,
) -> dict[str, Any]:
    """
    End-to-end Tier-A Oracle evaluation for a given (room, speaker, bar topology):
      - Supports both single-point and distributed multi-point door/window apertures
        (with realistic oblique outdoor wave incidence phase across the aperture plane)
      - Computes exact SI primary field d(f) calibrated so indoor living-zone modal RMS = nominal_indoor_spl_db
      - Computes exact SI voltage-to-pressure secondary matrices G_ctrl, G_val, G_stress
      - Solves BOTH Tier A-Unconstrained and Tier A-Constrained on control grid
      - Evaluates strictly on held-out multi-height Validation grid (>=300 pts) & optional Stress grid (>=1000 pts)
      - Optionally tests sensitivity to plant gain/phase perturbation (±2 dB, ±15 deg)
    """
    if primary_source_coords is None:
        src_prim = np.array([modal_solver.room.primary_aperture_m], dtype=np.float64)
    else:
        src_prim = np.atleast_2d(np.asarray(primary_source_coords, dtype=np.float64))

    spk_resp = speaker.evaluate_frequency_response(freqs_hz)
    A_per_V = spk_resp["A_per_V_m3_s2_v"]  # (F,)

    # Coherent oblique-incidence wave weights across the distributed aperture patches:
    # w_s(f) = (1 / N_s) * exp(-j * k * (y_s - y_mean) * sin(theta))
    k_vec = 2.0 * np.pi * freqs_hz / modal_solver.c  # (F,)
    y_rel = src_prim[:, 1] - float(np.mean(src_prim[:, 1]))
    sin_th = float(np.sin(np.radians(incidence_azimuth_deg)))
    ap_weights = np.exp(-1j * k_vec[:, None] * (y_rel[None, :] * sin_th)) / src_prim.shape[0]  # (F, S)

    # Primary transfer [Pa / (m^3/s^2)] summed coherently across aperture patches
    H_p_ctrl_all = modal_solver.transfer_matrix(control_coords, src_prim, freqs_hz)      # (F, M_c, S)
    H_p_val_all = modal_solver.transfer_matrix(validation_coords, src_prim, freqs_hz)    # (F, M_v, S)
    H_p_ctrl = np.einsum("fms,fs->fm", H_p_ctrl_all, ap_weights)
    H_p_val = np.einsum("fms,fs->fm", H_p_val_all, ap_weights)

    # Calibrate primary volume acceleration so in-band RMS pressure on validation zone equals target SPL
    band_mask = (freqs_hz >= band_hz[0]) & (freqs_hz <= band_hz[1])
    p_target_rms = P_REF_PA * (10.0 ** (nominal_indoor_spl_db / 20.0))
    # Mean-square pressure summed across in-band bins: sum_f (0.5 * |H_p|^2 * A_s^2)
    raw_band_ms = float(np.mean(np.sum(0.5 * (np.abs(H_p_val[band_mask]) ** 2), axis=0)))
    A_prim_scale = p_target_rms / np.sqrt(max(raw_band_ms, 1e-30))

    d_ctrl = H_p_ctrl * A_prim_scale
    d_val = H_p_val * A_prim_scale

    # Secondary voltage-to-pressure matrices G_V = H_room * A_per_V(f) [Pa/V]
    G_ctrl = modal_solver.transfer_matrix(control_coords, bar_coords, freqs_hz) * A_per_V[:, None, None]
    G_val = modal_solver.transfer_matrix(validation_coords, bar_coords, freqs_hz) * A_per_V[:, None, None]

    # Solve only over target band bins for accurate in-band power/excursion accounting
    f_band = freqs_hz[band_mask]
    G_ctrl_b = G_ctrl[band_mask]
    d_ctrl_b = d_ctrl[band_mask]
    G_val_b = G_val[band_mask]
    d_val_b = d_val[band_mask]

    sol_uncon = solve_band_oracle(
        G_ctrl_b, d_ctrl_b, f_band, speaker, constrained=False
    )
    sol_con = solve_band_oracle(
        G_ctrl_b, d_ctrl_b, f_band, speaker, constrained=True,
        total_power_budget_w=total_power_budget_w,
    )

    # Evaluate residuals strictly on held-out Validation grid
    p_on_val_uncon = d_val_b + np.einsum("fmb,fb->fm", G_val_b, sol_uncon["U_opt_volt"])
    p_on_val_con = d_val_b + np.einsum("fmb,fb->fm", G_val_b, sol_con["U_opt_volt"])

    val_metrics_uncon = compute_spatial_metrics_from_complex_field(d_val_b, p_on_val_uncon, f_band, band_hz=band_hz)
    val_metrics_con = compute_spatial_metrics_from_complex_field(d_val_b, p_on_val_con, f_band, band_hz=band_hz)

    # Also compute control-grid attenuation to expose control-vs-validation generalization gap
    p_on_ctrl_con = d_ctrl_b + np.einsum("fmb,fb->fm", G_ctrl_b, sol_con["U_opt_volt"])
    ctrl_metrics_con = compute_spatial_metrics_from_complex_field(d_ctrl_b, p_on_ctrl_con, f_band, band_hz=band_hz)

    # Optional dense Stress grid (>=1000 pts)
    stress_metrics_con = None
    if stress_coords is not None:
        H_p_str_all = modal_solver.transfer_matrix(stress_coords, src_prim, f_band)
        H_p_str = np.einsum("fms,fs->fm", H_p_str_all, ap_weights[band_mask])
        d_str_b = H_p_str * A_prim_scale
        G_str_b = modal_solver.transfer_matrix(stress_coords, bar_coords, f_band) * A_per_V[band_mask, None, None]
        p_on_str_con = d_str_b + np.einsum("fmb,fb->fm", G_str_b, sol_con["U_opt_volt"])
        stress_metrics_con = compute_spatial_metrics_from_complex_field(d_str_b, p_on_str_con, f_band, band_hz=band_hz)

    # Plant mismatch sensitivity (+2 dB gain, +15 deg phase across channels)
    mismatch_sensitivity = None
    if compute_plant_mismatch_sensitivity:
        rng = np.random.default_rng(12345)
        B = bar_coords.shape[0]
        gain_err_db = rng.uniform(-2.0, 2.0, size=B)
        phase_err_deg = rng.uniform(-15.0, 15.0, size=B)
        perturb = (10.0 ** (gain_err_db / 20.0)) * np.exp(1j * np.radians(phase_err_deg))
        G_val_pert = G_val_b * perturb[None, None, :]
        p_on_pert = d_val_b + np.einsum("fmb,fb->fm", G_val_pert, sol_con["U_opt_volt"])
        pert_m = compute_spatial_metrics_from_complex_field(d_val_b, p_on_pert, f_band, band_hz=band_hz)
        mismatch_sensitivity = {
            "perturbation_spec": "uniform_gain_pm2dB_phase_pm15deg",
            "perturbed_global_atten_db": round(float(pert_m["global_energy_atten_db"]), 3),
            "degradation_db": round(
                float(val_metrics_con["global_energy_atten_db"] - pert_m["global_energy_atten_db"]), 3
            ),
            "perturbed_worst_tail_5pct_amp_db": round(float(pert_m["worst_tail_5pct_amp_db"]), 3),
        }

    # Per-point validation map (for plotting spatial heatmaps)
    val_point_off_sq = np.mean(0.5 * (np.abs(d_val_b) ** 2), axis=0)
    val_point_on_sq = np.mean(0.5 * (np.abs(p_on_val_con) ** 2), axis=0)
    val_point_dl_db = 10.0 * np.log10(
        np.maximum(val_point_off_sq, 1e-24) / np.maximum(val_point_on_sq, 1e-24)
    )

    modal_coupling = modal_solver.analyze_modal_coupling(src_prim[0], bar_coords, band_hz=band_hz)

    return {
        "unconstrained": {
            "validation_metrics": val_metrics_uncon,
            "effort": sol_uncon["effort"],
        },
        "constrained": {
            "validation_metrics": val_metrics_con,
            "control_metrics": ctrl_metrics_con,
            "stress_metrics": stress_metrics_con,
            "lambda_used": sol_con["lambda_used"],
            "constraint_active": sol_con["constraint_active"],
            "active_limit": sol_con["active_limit"],
            "effort": sol_con["effort"],
            "mismatch_sensitivity": mismatch_sensitivity,
        },
        "controllability": sol_con["controllability"],
        "modal_coupling": modal_coupling,
        "val_point_dl_db": val_point_dl_db,
    }
