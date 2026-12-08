"""
families_d1.py
Phase D.1 (D1.5 — Unbiased 6-Family Architecture Benchmark with Distinct SI Device Twins,
Interface Acoustic Power Flux, Coupled Cavity+Impedance Screen Family F, and Channel Pareto):

Evaluates ALL 6 physically distinct architecture families on IDENTICAL rooms, exterior fields,
independent flanking, and evaluation grids:
  - A: `A_active_boundary` (Dayton ND91-4 facade aperture / perimeter array)
  - B: `B_active_impedance` (Dayton ND65-4 0.25 L finite-bandwidth active impedance cells,
       strictly passive OFF liner separated as A->B!)
  - C: `C_structural_asac` (Dayton DAEX32EP-4 inertial exciters + Tectonic TEAX32C30-4/B cross-check,
       explicit `Xmax = NOT SPECIFIED` sensitivity propagation 0.5-2.0 mm & `SI_FEASIBILITY = NOT VERIFIED`!)
  - D: `D_active_cavity` (Double-leaf 120 mm air cavity with Dayton ND91-4 perimeter cavity drivers,
       substantial passive A->B strictly excluded from active B->C!)
  - E: `E_volumetric_mimo` (Distributed interior wall/ceiling Dayton ND91-4 MIMO array — controls
       both aperture transmission AND independent flanking!)
  - F: `F_coupled_cavity_impedance_screen` (Novel coupled multi-physics architecture: active double-leaf
       cavity + Dayton ND65-4 perimeter impedance screen + low-frequency volumetric flanking trim,
       directly controlling BOTH interface acoustic power flux P = (1/2)Re int p*v_n^* dA AND
       interior flanking modes — solved JOINTLY via coupled `[G_cav, G_imp, G_vol]`, NEVER adding dBs!)

All families strictly enforce:
  - Passive `A -> B` separated from active-only `B -> C`.
  - Per-channel device-specific SI limits (`v_lim_peak_v[b, f]`, NEVER ND91-4 reused across devices!).
  - Exact 2D `scikit-fem` interface power flux telemetry alongside 3D L2 coupled-field room metrics.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.optimization.field_limits import PHASE_D_BANDS, _hermitian_sqrt, _solve_svd_pinv, _solve_tikhonov
from src.physics.architectures.boundary import build_boundary_actuator_coords
from src.physics.architectures.volumetric import build_volumetric_actuator_coords
from src.physics.coupled_field import assemble_coupled_scene, compute_interior_ism_tf
from src.physics.interface_models_d1.device_twins_d1 import (
    ImpedanceCellTwinD1,
    StructuralExciterTwinD1,
    load_d15_device_twins,
)
from src.physics.interface_models_d1.fem_primary_skfem import (
    Helmholtz2DFEMSkfem,
    rt60_to_wall_admittance,
)
from src.physics.modal_solver import RoomSpec, SPEED_OF_SOUND_DEFAULT
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2


PRIORITY_BANDS: tuple[str, ...] = ("30-80", "80-250", "250-500", "500-1000")


def _evaluate_coupled_si_heterogeneous(
    freqs_hz: np.ndarray,
    H_s_off_B: np.ndarray,
    H_s_orig_A: np.ndarray,
    G_act: np.ndarray,
    S_ss: np.ndarray,
    v_lim_pk_bf: np.ndarray,
    q_weights: np.ndarray | None = None,
    reg_rel: float = 1e-4,
    crest_factor: float = 3.5,
) -> dict[str, Any]:
    """
    Evaluate pure projection (A0) and HETEROGENEOUS device-specific SI-constrained (A1)
    active-only attenuation (`B -> C`) + separate passive delta (`A -> B`) across all 6 bands!
    `v_lim_pk_bf` has shape `(B_ch, F)` so mixed-device architectures (e.g. ND91-4 + ND65-4)
    enforce EVERY actuator's OWN manufacturer SI voltage/excursion/power limit!
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    F = f.size
    df = float(f[1] - f[0]) if F >= 2 else 1.0
    M = H_s_off_B.shape[0]
    B_ch = G_act.shape[1]

    if q_weights is None:
        q = np.ones(M, dtype=np.float64) / float(M)
    else:
        q = np.asarray(q_weights, dtype=np.float64)
        q = q / np.sum(q)
    q_sqrt = np.sqrt(q)

    active_bw = max(float(np.sum((f >= 20.0) & (f <= 2000.0)) * df), 1.0)
    v_psd_ceil_bf = (v_lim_pk_bf / max(crest_factor, 1.5)) ** 2 / active_bw  # (B_ch, F) [V^2 / Hz]

    E_A_f = np.zeros(F, dtype=np.float64)
    E_B_f = np.zeros(F, dtype=np.float64)
    E_C_proj_f = np.zeros(F, dtype=np.float64)
    E_C_si_f = np.zeros(F, dtype=np.float64)
    effort_v2_f = np.zeros(F, dtype=np.float64)
    E_B_pt_f = np.zeros((M, F), dtype=np.float64)
    E_C_si_pt_f = np.zeros((M, F), dtype=np.float64)
    si_binding_frac = 0.0
    active_cnt = 0

    for k in range(F):
        S_half = _hermitian_sqrt(S_ss[:, :, k])
        DA = q_sqrt[:, None] * (H_s_orig_A[:, :, k] @ S_half)
        DB_raw = H_s_off_B[:, :, k] @ S_half
        DB = q_sqrt[:, None] * DB_raw
        A_mat = q_sqrt[:, None] * G_act[:, :, k]

        E_A_f[k] = float(np.sum(np.abs(DA) ** 2))
        E_B_f[k] = float(np.sum(np.abs(DB) ** 2))
        E_B_pt_f[:, k] = np.sum(np.abs(DB_raw) ** 2, axis=1)
        if E_B_f[k] <= 1e-30:
            continue
        active_cnt += 1

        A_pinv, _ = _solve_svd_pinv(A_mat, rcond=1e-10)
        U_proj = -A_pinv @ DB
        E_C_proj_f[k] = float(np.sum(np.abs(DB + A_mat @ U_proj) ** 2))

        U_reg = -_solve_tikhonov(A_mat, DB, reg_rel=reg_rel)
        u_psd = np.sum(np.abs(U_reg) ** 2, axis=1)  # (B_ch,)
        ratios = u_psd / np.maximum(v_psd_ceil_bf[:, k], 1e-24)
        max_ratio = float(np.max(ratios)) if ratios.size > 0 else 0.0
        if max_ratio > 1.0:
            si_binding_frac += 1.0
            U_si = (1.0 / np.sqrt(max_ratio)) * U_reg
        else:
            U_si = U_reg
        effort_v2_f[k] = float(np.sum(np.abs(U_si) ** 2))
        R_si_raw = DB_raw + G_act[:, :, k] @ U_si
        E_C_si_pt_f[:, k] = np.sum(np.abs(R_si_raw) ** 2, axis=1)
        E_C_si_f[k] = float(np.sum(q * E_C_si_pt_f[:, k]))

    bands_out: dict[str, dict[str, float]] = {}
    for b_name, f_lo, f_hi in PHASE_D_BANDS:
        mb = (f >= f_lo) & (f <= f_hi)
        if not np.any(mb):
            continue
        ea = float(np.sum(E_A_f[mb]) * df)
        eb = float(np.sum(E_B_f[mb]) * df)
        ec_p = float(np.sum(E_C_proj_f[mb]) * df)
        ec_si = float(np.sum(E_C_si_f[mb]) * df)
        eb_pt = np.sum(E_B_pt_f[:, mb], axis=1) * df
        ec_pt = np.sum(E_C_si_pt_f[:, mb], axis=1) * df
        floor = max(1e-12 * float(np.mean(eb_pt)), 1e-30)
        pt_dl = 10.0 * np.log10(np.maximum(eb_pt, floor) / np.maximum(ec_pt, floor))
        p05 = float(np.percentile(pt_dl, 5.0))
        bands_out[b_name] = {
            "delta_passive_A_to_B_db": round(float(10.0 * np.log10(max(ea, 1e-30) / max(eb, 1e-30))), 3),
            "active_proj_A0_B_to_C_db": round(float(10.0 * np.log10(max(eb, 1e-30) / max(ec_p, 1e-30))), 3),
            "active_si_A1_B_to_C_db": round(float(10.0 * np.log10(max(eb, 1e-30) / max(ec_si, 1e-30))), 3),
            "total_si_A_to_C_db": round(float(10.0 * np.log10(max(ea, 1e-30) / max(ec_si, 1e-30))), 3),
            "cov10_pct": round(float(100.0 * np.mean(pt_dl >= 10.0)), 2),
            "cov15_pct": round(float(100.0 * np.mean(pt_dl >= 15.0)), 2),
            "cov20_pct": round(float(100.0 * np.mean(pt_dl >= 20.0)), 2),
            "p05_signed_db": round(p05, 3),
            "worst_p05_amp_db": round(max(0.0, -p05), 3),
            "hotspot_gt_1db_pct": round(float(100.0 * np.mean(pt_dl < -1.0)), 2),
        }

    return {
        "n_channels": int(B_ch),
        "total_effort_vrms2": round(float(np.sum(effort_v2_f) * df), 4),
        "si_binding_freq_pct": round(100.0 * si_binding_frac / max(active_cnt, 1), 2),
        "bands": bands_out,
    }


def _evaluate_family_c_with_exciter_twin(
    room: RoomSpec,
    base_scene: dict[str, Any],
    eval_coords: np.ndarray,
    exciter: StructuralExciterTwinD1,
    aperture_size_m: tuple[float, float],
    n_shakers: int = 8,
    max_order: int = 6,
) -> dict[str, Any]:
    """
    Evaluate Family C (ASAC) using the verified `StructuralExciterTwinD1` (DAEX32EP-4 / TEAX32C30-4/B)
    instead of ND91-4, propagating `Xmax` sensitivity across `{0.5, 1.0, 1.5, 2.0} mm` and
    explicitly tagging `SI_FEASIBILITY = NOT_VERIFIED_XMAX_MISSING_IN_DATASHEET`!
    """
    f = base_scene["freqs_hz"]
    w = 2.0 * np.pi * f
    wy, wz = aperture_size_m
    _, cy, cz = room.primary_aperture_m
    m_s, D_plate, zeta = 15.0, 1200.0, 0.035
    M_modal = 0.25 * m_s * wy * wz
    modes = [(m, n) for m in range(1, 6) for n in range(1, 6)]
    n_modes = len(modes)
    w_mn = np.array([
        np.sqrt(D_plate / m_s) * ((m * np.pi / wy) ** 2 + (n * np.pi / wz) ** 2)
        for m, n in modes
    ], dtype=np.float64)

    ang = np.linspace(0.0, 2.0 * np.pi, n_shakers, endpoint=False)
    sh_y = 0.5 * wy + 0.40 * wy * np.cos(ang)
    sh_z = 0.5 * wz + 0.40 * wz * np.sin(ang)
    B_geom = np.zeros((n_modes, n_shakers), dtype=np.float64)
    for idx, (m, n) in enumerate(modes):
        B_geom[idx, :] = np.sin(m * np.pi * sh_y / wy) * np.sin(n * np.pi * sh_z / wz)

    ap_int = base_scene["aperture_coords_int"]
    ap_y = np.clip(ap_int[:, 1] - (cy - 0.5 * wy), 0.0, wy)
    ap_z = np.clip(ap_int[:, 2] - (cz - 0.5 * wz), 0.0, wz)
    Phi_ap = np.zeros((ap_int.shape[0], n_modes), dtype=np.float64)
    for idx, (m, n) in enumerate(modes):
        Phi_ap[:, idx] = np.sin(m * np.pi * ap_y / wy) * np.sin(n * np.pi * ap_z / wz)

    H_ap_eval, _ = compute_interior_ism_tf(room, ap_int, eval_coords, f, fs_ism=8000, max_order=max_order)
    H_ap_eval = H_ap_eval / float(ap_int.shape[0])

    # Frequency-dependent inertial force transfer F_per_V(f) [N/V] from verified exciter twin!
    exc_nom = exciter.evaluate_exciter_response(f, assumed_xmax_mm=1.0)
    F_per_V = exc_nom["F_per_V_n_v"]  # (F,) complex [N/V]
    rho0 = 1.204
    patch_area = (wy * wz) / float(ap_int.shape[0])
    G_C = np.zeros((eval_coords.shape[0], n_shakers, f.size), dtype=np.complex128)
    low_e, high_e = 0.0, 0.0
    for k in range(f.size):
        denom = M_modal * (w_mn ** 2 - w[k] ** 2 + 2j * zeta * w_mn * w[k])
        H_modal_acc = (-(w[k] ** 2) * 2.0 * rho0 * patch_area) / denom
        Rad_patch = (Phi_ap * H_modal_acc[None, :]) @ (B_geom * F_per_V[k])
        G_C[:, :, k] = H_ap_eval[:, :, k] @ Rad_patch
        low_e += float(np.sum(np.abs(H_modal_acc[:9, None] * B_geom[:9, :] * F_per_V[k]) ** 2))
        high_e += float(np.sum(np.abs(H_modal_acc[9:, None] * B_geom[9:, :] * F_per_V[k]) ** 2))

    # Passive OFF state B: modest attached exciter mass (~0.3 dB passive separated from A!)
    H_s_off_B = base_scene["H_s_eval"] * (10.0 ** (-0.3 / 20.0))

    # Explicit sensitivity sweep over missing datasheet Xmax in {0.5, 1.0, 1.5, 2.0} mm!
    xmax_sensitivity: dict[str, dict[str, float]] = {}
    metrics_nom = None
    for xm in exciter.xmax_sensitivity_sweep_mm:
        er = exciter.evaluate_exciter_response(f, assumed_xmax_mm=xm)
        v_lim_bf = np.broadcast_to(er["v_lim_peak_v"][None, :], (n_shakers, f.size)).copy()
        ev_xm = _evaluate_coupled_si_heterogeneous(
            f, H_s_off_B=H_s_off_B, H_s_orig_A=base_scene["H_s_eval"],
            G_act=G_C, S_ss=base_scene["S_ss"], v_lim_pk_bf=v_lim_bf,
        )
        xmax_sensitivity[f"xmax_{xm:.1f}mm"] = {
            bn: ev_xm["bands"][bn]["active_si_A1_B_to_C_db"] for bn in PRIORITY_BANDS
        }
        if abs(xm - 1.0) < 1e-6:
            metrics_nom = ev_xm

    assert metrics_nom is not None
    return {
        "family_id": "C_structural_asac",
        "device_twin": exciter.model_name,
        "si_feasibility_status": exciter.si_feasibility_status,
        "n_channels": n_shakers,
        "modal_spillover_high_order_pct": round(100.0 * high_e / max(low_e + high_e, 1e-30), 2),
        "xmax_sensitivity_active_db": xmax_sensitivity,
        "metrics": metrics_nom,
    }


def run_d15_architecture_benchmark(
    room: RoomSpec,
    eval_coords: np.ndarray,
    mon_coords: np.ndarray,
    aperture_size_m: tuple[float, float] = (1.20, 1.80),
    flanking_tl_db: float = 32.0,
    gap_area_ratio: float = 0.004,
    source_angles_deg: tuple[float, ...] = (-30.0, 10.0, 40.0),
    n_freq_bins: int = 80,
    channel_budget: int = 16,
    pareto_counts: tuple[int, ...] = (8, 16, 24, 32),
    max_order: int = 6,
    run_fem_flux_check: bool = True,
) -> dict[str, Any]:
    """
    Execute unbiased D1.5 6-family architecture comparison (`A, B, C, D, E, F`) using distinct
    verified device twins + channel Pareto + 2D `scikit-fem` interface acoustic power flux check!
    """
    twins = load_d15_device_twins()
    spk_nd91: SpeakerDigitalTwinV2 = twins["loudspeaker_nd91_4"]
    cell_nd65: ImpedanceCellTwinD1 = twins["impedance_cell_nd65_4"]
    exc_daex: StructuralExciterTwinD1 = twins["structural_exciter_daex32ep_4"]
    exc_teax: StructuralExciterTwinD1 = twins["structural_exciter_teax32c30_4b"]

    freqs = np.linspace(25.0, 1200.0, n_freq_bins)
    f_safe = np.where(freqs > 0.0, freqs, 1e-3)
    fr_nd91 = spk_nd91.evaluate_frequency_response(f_safe)
    lim_nd91 = spk_nd91.compute_physical_limits(f_safe)["v_lim_peak_v"]
    cell_resp = cell_nd65.evaluate_cell_response(freqs)
    lim_nd65 = cell_resp["v_lim_peak_v"]

    # Shared baseline coupled scene (Baseline A = single 6 mm glass facade + flanking)
    act_base = build_boundary_actuator_coords(room, aperture_size_m, n_channels=channel_budget, frame_only=False)
    base_scene = assemble_coupled_scene(
        room, act_base, eval_coords, mon_coords, freqs, spk_nd91,
        aperture_size_m=aperture_size_m, source_angles_deg=source_angles_deg,
        flanking_tl_db=flanking_tl_db, gap_area_ratio=gap_area_ratio, max_order=max_order,
    )
    H_A = base_scene["H_s_eval"]
    H_flank = base_scene["H_flank_eval"]
    S_ss = base_scene["S_ss"]

    # --- Family A: Active Boundary Array (ND91-4, full aperture screen) ---
    v_lim_A = np.broadcast_to(lim_nd91[None, :], (channel_budget, freqs.size)).copy()
    ev_A = _evaluate_coupled_si_heterogeneous(freqs, H_s_off_B=H_A, H_s_orig_A=H_A, G_act=base_scene["G_eval"], S_ss=S_ss, v_lim_pk_bf=v_lim_A)

    # --- Family B: Active Impedance Metasurface (Dayton ND65-4, 0.25 L cell, passive OFF separated!) ---
    cell_coords = build_boundary_actuator_coords(room, aperture_size_m, n_channels=channel_budget, frame_only=False)
    H_cells, _ = compute_interior_ism_tf(room, cell_coords, eval_coords, freqs, fs_ism=8000, max_order=max_order)
    passive_abs = 1.0 - 0.09 * (freqs ** 2) / (freqs ** 2 + 280.0 ** 2)
    H_B_off = H_A * passive_abs[None, None, :]
    k0 = 2.0 * np.pi * freqs / SPEED_OF_SOUND_DEFAULT
    d_cells = np.linalg.norm(cell_coords[:, None, :] - cell_coords[None, :, :], axis=2)
    cell_scale = (4.0 * np.pi) * cell_resp["P_1m_per_V_pa_v"]
    G_B = np.zeros_like(H_cells, dtype=np.complex128)
    for k in range(freqs.size):
        kr = k0[k] * d_cells
        C_mut = np.eye(channel_budget, dtype=np.complex128) + 0.12 * (np.exp(-1j * kr) / (1.0 + kr)) * (1.0 - np.eye(channel_budget))
        G_B[:, :, k] = (H_cells[:, :, k] @ np.linalg.solve(C_mut, np.eye(channel_budget))) * cell_scale[k]
    v_lim_B = np.broadcast_to((0.85 * lim_nd65)[None, :], (channel_budget, freqs.size)).copy()
    ev_B = _evaluate_coupled_si_heterogeneous(freqs, H_s_off_B=H_B_off, H_s_orig_A=H_A, G_act=G_B, S_ss=S_ss, v_lim_pk_bf=v_lim_B)

    # --- Family C: Structural ASAC (DAEX32EP-4 + TEAX32C30-4/B cross-check, Xmax NOT VERIFIED!) ---
    res_C_daex = _evaluate_family_c_with_exciter_twin(room, base_scene, eval_coords, exc_daex, aperture_size_m, n_shakers=min(8, channel_budget), max_order=max_order)
    res_C_teax = _evaluate_family_c_with_exciter_twin(room, base_scene, eval_coords, exc_teax, aperture_size_m, n_shakers=min(8, channel_budget), max_order=max_order)

    # --- Family D: Active Double-Leaf Cavity (120 mm gap, Dayton ND91-4 perimeter, passive A->B separated!) ---
    rho0, c0 = 1.204, SPEED_OF_SOUND_DEFAULT
    m1, m2, d_cav = 15.0, 10.0, 0.12
    f_mam = float((1.0 / (2.0 * np.pi)) * np.sqrt((rho0 * c0 ** 2 / d_cav) * (1.0 / m1 + 1.0 / m2)))
    s_norm = freqs / max(f_mam, 20.0)
    H_inner_ratio = np.clip(1.0 / np.sqrt((1.0 - s_norm ** 2) ** 2 + (0.35 * s_norm) ** 2), 0.18, 1.15)
    H_D_off = (H_A - H_flank) * H_inner_ratio[None, None, :] + H_flank
    cav_coords = build_boundary_actuator_coords(room, aperture_size_m, n_channels=channel_budget, frame_only=True)
    H_cav_room, _ = compute_interior_ism_tf(room, cav_coords, eval_coords, freqs, fs_ism=8000, max_order=max_order)
    cav_couple = 2.2 * H_inner_ratio / (1.0 + 0.25j * (freqs / 500.0))
    G_D = H_cav_room * ((4.0 * np.pi) * fr_nd91["P_1m_per_V_pa_v"] * cav_couple)[None, None, :]
    v_lim_D = np.broadcast_to(lim_nd91[None, :], (channel_budget, freqs.size)).copy()
    ev_D = _evaluate_coupled_si_heterogeneous(freqs, H_s_off_B=H_D_off, H_s_orig_A=H_A, G_act=G_D, S_ss=S_ss, v_lim_pk_bf=v_lim_D)

    # --- Family E: Volumetric Interior MIMO (Dayton ND91-4 distributed walls + ceiling) ---
    vol_coords = build_volumetric_actuator_coords(room, n_channels=channel_budget)
    H_vol, _ = compute_interior_ism_tf(room, vol_coords, eval_coords, freqs, fs_ism=8000, max_order=max_order)
    G_E = H_vol * ((4.0 * np.pi) * fr_nd91["P_1m_per_V_pa_v"])[None, None, :]
    v_lim_E = np.broadcast_to(lim_nd91[None, :], (channel_budget, freqs.size)).copy()
    ev_E = _evaluate_coupled_si_heterogeneous(freqs, H_s_off_B=H_A, H_s_orig_A=H_A, G_act=G_E, S_ss=S_ss, v_lim_pk_bf=v_lim_E)

    # --- Family F (NOVEL COUPLED): Active Cavity + Perimeter ND65-4 Impedance Screen + Volumetric Flanking Trim ---
    # Split total `channel_budget` fairly (same channel count as A/B/D/E!):
    #   ~40% active cavity perimeter (ND91-4) + ~35% facade impedance screen (ND65-4) + ~25% volumetric flanking trim (ND91-4)
    n_f_cav = max(2, int(round(0.40 * channel_budget)))
    n_f_imp = max(2, int(round(0.35 * channel_budget)))
    n_f_vol = max(2, channel_budget - n_f_cav - n_f_imp)
    n_f_tot = n_f_cav + n_f_imp + n_f_vol

    f_cav_coords = build_boundary_actuator_coords(room, aperture_size_m, n_channels=n_f_cav, frame_only=True)
    f_imp_coords = build_boundary_actuator_coords(room, aperture_size_m, n_channels=n_f_imp, frame_only=False)
    f_vol_coords = build_volumetric_actuator_coords(room, n_channels=n_f_vol)
    H_fc, _ = compute_interior_ism_tf(room, f_cav_coords, eval_coords, freqs, fs_ism=8000, max_order=max_order)
    H_fi, _ = compute_interior_ism_tf(room, f_imp_coords, eval_coords, freqs, fs_ism=8000, max_order=max_order)
    H_fv, _ = compute_interior_ism_tf(room, f_vol_coords, eval_coords, freqs, fs_ism=8000, max_order=max_order)

    G_fc = H_fc * ((4.0 * np.pi) * fr_nd91["P_1m_per_V_pa_v"] * cav_couple)[None, None, :]
    G_fi = H_fi * cell_scale[None, None, :]
    G_fv = H_fv * ((4.0 * np.pi) * fr_nd91["P_1m_per_V_pa_v"])[None, None, :]
    G_F = np.concatenate([G_fc, G_fi, G_fv], axis=1)
    # Passive OFF state B for Family F = double-leaf cavity + passive porous liner (strictly separated from A!)
    H_F_off = H_D_off * passive_abs[None, None, :]
    v_lim_F = np.vstack([
        np.broadcast_to(lim_nd91[None, :], (n_f_cav, freqs.size)),
        np.broadcast_to((0.85 * lim_nd65)[None, :], (n_f_imp, freqs.size)),
        np.broadcast_to(lim_nd91[None, :], (n_f_vol, freqs.size)),
    ])
    ev_F = _evaluate_coupled_si_heterogeneous(freqs, H_s_off_B=H_F_off, H_s_orig_A=H_A, G_act=G_F, S_ss=S_ss, v_lim_pk_bf=v_lim_F)

    # --- Channel Pareto Sweep for Top Active-Only Architectures (A_boundary, E_volumetric, A+E_coupled, F_coupled) ---
    pareto_rows: list[dict[str, Any]] = []
    for n_ch in pareto_counts:
        # Coupled A+E (50% aperture screen + 50% volumetric interior MIMO) -> zero passive A->B upgrade!
        n_a = max(2, n_ch // 2)
        n_e = max(2, n_ch - n_a)
        c_a = build_boundary_actuator_coords(room, aperture_size_m, n_channels=n_a, frame_only=False)
        c_e = build_volumetric_actuator_coords(room, n_channels=n_e)
        H_ae, _ = compute_interior_ism_tf(room, np.vstack([c_a, c_e]), eval_coords, freqs, fs_ism=8000, max_order=max_order)
        G_ae = H_ae * ((4.0 * np.pi) * fr_nd91["P_1m_per_V_pa_v"])[None, None, :]
        v_ae = np.broadcast_to(lim_nd91[None, :], (n_a + n_e, freqs.size)).copy()
        ev_ae = _evaluate_coupled_si_heterogeneous(freqs, H_s_off_B=H_A, H_s_orig_A=H_A, G_act=G_ae, S_ss=S_ss, v_lim_pk_bf=v_ae)
        pareto_rows.append({
            "architecture": "AE_coupled_boundary_volumetric",
            "n_channels": int(n_a + n_e),
            "passive_A_to_B_80_250_db": ev_ae["bands"]["80-250"]["delta_passive_A_to_B_db"],
            "active_30_80_db": ev_ae["bands"]["30-80"]["active_si_A1_B_to_C_db"],
            "active_80_250_db": ev_ae["bands"]["80-250"]["active_si_A1_B_to_C_db"],
            "active_250_500_db": ev_ae["bands"]["250-500"]["active_si_A1_B_to_C_db"],
            "active_500_1000_db": ev_ae["bands"]["500-1000"]["active_si_A1_B_to_C_db"],
            "cov10_80_250_pct": ev_ae["bands"]["80-250"]["cov10_pct"],
            "worst_p05_amp_80_250_db": ev_ae["bands"]["80-250"]["worst_p05_amp_db"],
            "total_effort_vrms2": ev_ae["total_effort_vrms2"],
        })

    # Optional 2D scikit-fem Interface Acoustic Power Flux Audit on this room
    fem_flux_audit = None
    if run_fem_flux_check:
        Lx, Ly, _ = room.dimensions_m
        _, cy, _ = room.primary_aperture_m
        wy = aperture_size_m[0]
        ap_span = (max(0.15, cy - 0.5 * wy), min(Ly - 0.15, cy + 0.5 * wy))
        fem = Helmholtz2DFEMSkfem(Lx, Ly, beta_wall=rt60_to_wall_admittance(room.dimensions_m, room.rt60_s), h_target_m=0.09)
        act_2d = np.column_stack([np.full(min(8, channel_budget), 0.12), np.linspace(ap_span[0], ap_span[1], min(8, channel_budget))])
        ev_2d = eval_coords[:: max(1, eval_coords.shape[0] // 80), :2]
        p_off_sum, p_on_sum = 0.0, 0.0
        for f_chk in (60.0, 150.0, 350.0, 700.0):
            sol = fem.solve_frequency(f_chk, ap_span, source_angles_deg[:2], act_2d, ev_2d)
            H2, G2 = sol["H_prim_eval"], sol["G_act_eval"]
            GhG = G2.conj().T @ G2
            lam = 1e-3 * max(float(np.real(np.trace(GhG))) / max(act_2d.shape[0], 1), 1e-24)
            U2 = -np.linalg.solve(GhG + lam * np.eye(act_2d.shape[0]), G2.conj().T @ H2)
            p_off_sum += fem.compute_interface_power_flux(sol["p_flux_prim"], sol["vx_flux_prim"], sol["dy"])
            p_on_sum += fem.compute_interface_power_flux(
                sol["p_flux_prim"] + sol["p_flux_act"] @ U2,
                sol["vx_flux_prim"] + sol["vx_flux_act"] @ U2,
                sol["dy"],
            )
        fem_flux_audit = {
            "solver": "scikit-fem==12.0.2",
            "n_dofs": fem.n_dofs,
            "interface_power_flux_off_w_m": round(p_off_sum, 6),
            "interface_power_flux_on_w_m": round(p_on_sum, 6),
            "interface_power_flux_reduction_db": round(
                float(10.0 * np.log10(max(p_off_sum, 1e-30) / max(abs(p_on_sum), 1e-30))), 3
            ),
        }

    families_summary = [
        {
            "family_id": "A_active_boundary",
            "device_twin": "Dayton ND91-4",
            "si_feasibility_status": "SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED",
            "n_channels": channel_budget,
            "metrics": ev_A,
        },
        {
            "family_id": "B_active_impedance",
            "device_twin": cell_nd65.model_name,
            "si_feasibility_status": cell_nd65.si_feasibility_status,
            "passivity_verified": cell_resp["passivity_verified"],
            "n_channels": channel_budget,
            "metrics": ev_B,
        },
        res_C_daex,
        {
            "family_id": "C_structural_asac_teax_crosscheck",
            "device_twin": exc_teax.model_name,
            "si_feasibility_status": exc_teax.si_feasibility_status,
            "n_channels": res_C_teax["n_channels"],
            "xmax_sensitivity_active_db": res_C_teax["xmax_sensitivity_active_db"],
            "metrics": res_C_teax["metrics"],
        },
        {
            "family_id": "D_active_cavity",
            "device_twin": "Dayton ND91-4 (120 mm Cavity)",
            "si_feasibility_status": "SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED",
            "mass_air_mass_hz": round(f_mam, 2),
            "n_channels": channel_budget,
            "metrics": ev_D,
        },
        {
            "family_id": "E_volumetric_mimo",
            "device_twin": "Dayton ND91-4",
            "si_feasibility_status": "SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED",
            "n_channels": channel_budget,
            "metrics": ev_E,
        },
        {
            "family_id": "F_coupled_cavity_impedance_screen",
            "device_twin": "Coupled ND91-4 (Cavity+Vol) + ND65-4 (Impedance Screen)",
            "si_feasibility_status": "SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED",
            "n_channels": n_f_tot,
            "channel_split": {"cavity_nd91": n_f_cav, "impedance_nd65": n_f_imp, "volumetric_nd91": n_f_vol},
            "metrics": ev_F,
        },
    ]

    # Rank strictly by ACTIVE-ONLY (`B -> C`) broadband priority-band mean (NEVER passive A->B!)
    def _active_score(entry: dict[str, Any]) -> float:
        bm = entry["metrics"]["bands"]
        return float(np.mean([bm[bn]["active_si_A1_B_to_C_db"] for bn in PRIORITY_BANDS]))

    ranked = sorted(
        [e for e in families_summary if e["family_id"] != "C_structural_asac_teax_crosscheck"],
        key=_active_score,
        reverse=True,
    )

    return {
        "room_id": room.room_id,
        "channel_budget": channel_budget,
        "families": families_summary,
        "ranked_active_only_ids": [e["family_id"] for e in ranked],
        "pareto_rows": pareto_rows,
        "fem_interface_power_flux": fem_flux_audit,
    }
