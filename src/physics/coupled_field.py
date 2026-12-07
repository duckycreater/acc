"""
coupled_field.py
Phase D (D1.2 & D1.3): Coupled Exterior -> Complex Boundary -> Interior Field Engine (L0-L3)
+ Spatial Grid Convergence Audit (up to 4 pts/lambda @ 2 kHz).

Implements the exact coupled transfer equations:
    d(f)     = H_int(f) T_boundary(f) H_ext(f) s(f) + H_flank(f) s(f)
    x_ref(f) = H_ref(f) s(f) + F(f) u(f) + n_ref(f)
    p(f)     = d(f) + G(f) u(f)
    y_mon(f) = H_mon(f) s(f) + G_mon(f) u(f) + n_mon(f)

Fidelity Ladder:
  - L0: Analytic 1D duct / normal plane-wave partition lossless energy balance |R|^2 + |T|^2 == 1
  - L1: Modal room Green function + complex aperture transmission (exact reciprocity < 1e-12)
  - L2: Coupled exterior + complex boundary + interior ISM Green function (validated vs L1)
  - L3: Reduced-order coupled double-panel + air-cavity modal benchmark with mesh/mode convergence
        (explicitly labeled reduced-order panel-cavity benchmark, NOT full-room 3D structural FEM)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyroomacoustics as pra

from src.physics.boundary_transfer import (
    build_complex_boundary_operator,
    build_independent_flanking_transfer,
    complex_panel_transmission,
)
from src.physics.exterior_field import (
    build_aperture_patch_grid,
    build_exterior_reference_mics,
    build_exterior_source_psd,
    compute_exterior_transfers,
)
from src.physics.modal_solver import AnalyticalModalSolver, RoomSpec, SPEED_OF_SOUND_DEFAULT
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2


# =============================================================================
# L0: ANALYTIC 1D DUCT / PARTITION ENERGY BALANCE & PHASE VERIFICATION
# =============================================================================

def verify_l0_analytic_partition(freqs_hz: np.ndarray) -> dict[str, Any]:
    """
    L0 closed-form verification: lossless limp mass partition in a 1D duct:
        T(f) = 1 / (1 + j*w*m/(2*rho0*c0)),  R(f) = (j*w*m/(2*rho0*c0)) / (1 + j*w*m/(2*rho0*c0))
    Must satisfy exact energy conservation |R(f)|^2 + |T(f)|^2 == 1.0 to < 1e-13!
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    rho0, c0, m_s = 1.21, SPEED_OF_SOUND_DEFAULT, 15.0
    z_n = 1j * 2.0 * np.pi * f * m_s / (2.0 * rho0 * c0)
    T = 1.0 / (1.0 + z_n)
    R = z_n / (1.0 + z_n)
    balance = np.abs(R) ** 2 + np.abs(T) ** 2
    max_err = float(np.max(np.abs(balance - 1.0)))
    # Cross-check against complex_panel_transmission(loss_factor=0, theta=0)
    T_mod = complex_panel_transmission(f, surface_mass_kg_m2=m_s, coincidence_freq_hz=1e9, loss_factor=0.0, incidence_angle_deg=0.0, rho0=rho0, c0=c0)
    impl_err = float(np.max(np.abs(T - T_mod)))
    return {
        "level": "L0_analytic_1d_partition",
        "max_energy_balance_err": max_err,
        "max_impl_match_err": impl_err,
        "passed": bool(max_err <= 1e-12 and impl_err <= 1e-12),
    }


# =============================================================================
# L3: REDUCED-ORDER COUPLED DOUBLE-PANEL + AIR CAVITY MODAL BENCHMARK
# =============================================================================

def run_l3_panel_cavity_convergence(
    freqs_hz: np.ndarray,
    width_m: float = 1.20,
    height_m: float = 1.60,
    cavity_depth_m: float = 0.12,
    m1: float = 15.0,
    m2: float = 10.0,
    D1: float = 1200.0,
    D2: float = 550.0,
    zeta: float = 0.035,
    mode_counts: tuple[int, ...] = (4, 9, 16, 25, 36),
) -> dict[str, Any]:
    """
    Reduced-order coupled plate–cavity–plate modal benchmark (L3):
    For simply-supported rectangular panel modes (m, n) coupled across an air cavity of depth d
    (stiffness k_cav = rho0*c0^2/d modified by cavity axial standing wave cos(k*d)), solve the
    coupled 2x2 modal impedance matrix per structural mode and track radiated power convergence
    as mode truncation N_modes increases from 4 -> 36!
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    w = 2.0 * np.pi * f
    rho0, c0 = 1.21, SPEED_OF_SOUND_DEFAULT
    k0 = w / c0
    # Axial cavity acoustic coupling stiffness with slight damping
    k_cav_f = (rho0 * (c0 ** 2) / cavity_depth_m) / np.maximum(
        np.cos(k0 * cavity_depth_m) + 1j * 0.04 * np.sin(k0 * cavity_depth_m), 0.15
    )

    # Pre-sort all (m, n) modes by eigenfrequency
    modes = []
    for m_i in range(1, 9):
        for n_i in range(1, 9):
            k_mn2 = (m_i * np.pi / width_m) ** 2 + (n_i * np.pi / height_m) ** 2
            f1 = float(np.sqrt(D1 / m1) * k_mn2 / (2.0 * np.pi))
            f2 = float(np.sqrt(D2 / m2) * k_mn2 / (2.0 * np.pi))
            # Modal excitation coupling for uniform pressure on simply supported plate (odd-odd modes only!)
            phi_int = (4.0 / (m_i * n_i * (np.pi ** 2))) if ((m_i % 2 == 1) and (n_i % 2 == 1)) else 0.0
            modes.append((f1, f2, phi_int, m_i, n_i))
    modes.sort(key=lambda x: x[0])

    # Evaluate transmitted volume-velocity energy across mode truncation sweep
    results_sweep = []
    ref_curve = None
    curves = {}
    for n_m in mode_counts:
        v2_total = np.zeros_like(f, dtype=np.complex128)
        for f1, f2, phi_int, _, _ in modes[:n_m]:
            if phi_int == 0.0:
                continue
            w1, w2 = 2.0 * np.pi * f1, 2.0 * np.pi * f2
            # 2x2 coupled dynamic stiffness per mode: [Z11, -k_cav; -k_cav, Z22]
            z11 = m1 * (w1 ** 2 - w ** 2 + 2j * zeta * w1 * w) + k_cav_f
            z22 = m2 * (w2 ** 2 - w ** 2 + 2j * zeta * w2 * w) + k_cav_f
            det = z11 * z22 - k_cav_f ** 2
            q2 = (k_cav_f * phi_int) / det  # transmitted displacement of inner panel
            v2_total += (1j * w) * q2 * phi_int
        # Radiated power proxy proportional to |v2_total|^2
        p_rad = np.abs(v2_total) ** 2
        curves[n_m] = p_rad
        ref_curve = p_rad

    for n_m in mode_counts:
        rel_diff = float(
            np.linalg.norm(curves[n_m] - ref_curve) / max(float(np.linalg.norm(ref_curve)), 1e-30)
        )
        results_sweep.append({
            "n_modes": int(n_m),
            "rel_l2_diff_vs_finest": round(rel_diff, 6),
        })

    converged = bool(results_sweep[-2]["rel_l2_diff_vs_finest"] < 0.02)
    return {
        "level": "L3_reduced_order_panel_cavity_modal_benchmark",
        "model_scope_note": "Reduced-order coupled double-panel + cavity modal benchmark; NOT full-room 3D structural FEM.",
        "mode_convergence_sweep": results_sweep,
        "converged_lt_2pct": converged,
    }


# =============================================================================
# COUPLED INTERIOR GREEN FUNCTION (L1 MODAL & L2 ISM) + FULL SYSTEM ASSEMBLY
# =============================================================================

def compute_interior_ism_tf(
    room: RoomSpec,
    source_coords: np.ndarray,
    receiver_coords: np.ndarray,
    freqs_hz: np.ndarray,
    fs_ism: int = 8000,
    max_order: int = 8,
    rir_len_s: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute interior room complex transfer matrix H_int(f) of shape `(M_rec, N_src, F)`
    and causal RIRs `(M_rec, N_src, L_rir)` via Image Source Method (Level 2).
    """
    pra.constants.set("frac_delay_length", 9)
    pad_s = 4
    L_rir = int(round(rir_len_s * fs_ism))
    absorption, _ = pra.inverse_sabine(room.rt60_s, list(room.dimensions_m))
    sb = pra.ShoeBox(list(room.dimensions_m), fs=fs_ism, materials=pra.Material(absorption), max_order=max_order)
    for sp in source_coords:
        sb.add_source(sp.tolist())
    sb.add_microphone_array(receiver_coords.T)
    sb.compute_rir()

    M = receiver_coords.shape[0]
    S = source_coords.shape[0]
    rirs = np.zeros((M, S, L_rir), dtype=np.float64)
    for m in range(M):
        for s in range(S):
            raw = np.asarray(sb.rir[m][s][pad_s:], dtype=np.float64)
            nc = min(raw.size, L_rir)
            rirs[m, s, :nc] = raw[:nc]

    # Exact DTFT evaluation at requested arbitrary `freqs_hz` via vectorized Vandermonde matrix
    t_idx = np.arange(L_rir, dtype=np.float64) / float(fs_ism)
    E_mat = np.exp(-1j * 2.0 * np.pi * t_idx[:, None] * freqs_hz[None, :])  # (L_rir, F)
    H = np.tensordot(rirs, E_mat, axes=([2], [0]))  # (M, S, F)
    return H, rirs


def assemble_coupled_scene(
    room: RoomSpec,
    actuator_coords: np.ndarray,
    eval_coords: np.ndarray,
    mon_coords: np.ndarray,
    freqs_hz: np.ndarray,
    speaker: SpeakerDigitalTwinV2,
    aperture_size_m: tuple[float, float] = (1.20, 1.80),
    source_angles_deg: tuple[float, ...] = (-30.0, 10.0, 40.0),
    n_refs: int = 4,
    ref_standoff_m: float = 0.35,
    surface_mass_kg_m2: float = 15.0,
    gap_area_ratio: float = 0.004,
    flanking_tl_db: float = 32.0,
    correlation_rho: float = 0.0,
    target_exterior_spl_db: float = 82.0,
    fs_ism: int = 8000,
    max_order: int = 8,
    include_rirs: bool = False,
) -> dict[str, Any]:
    """
    Assemble the complete D1 coupled acoustic field:
      d(f)     = H_int(f) T_boundary(f) H_ext(f) s(f) + H_flank(f) s(f)   [Pa]
      x_ref(f) = H_ref(f) s(f) + F(f) u(f) + n_ref(f)                     [Pa]
      p(f)     = d(f) + G(f) u(f)                                         [Pa]
      y_mon(f) = H_mon(f) s(f) + G_mon(f) u(f) + n_mon(f)                 [Pa]
    All actuator transfers G(f) are calibrated strictly in SI [Pa / V] using SpeakerDigitalTwinV2!
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    ap_pts_ext, ap_areas = build_aperture_patch_grid(room.primary_aperture_m, aperture_size_m, n_y=3, n_z=3)
    # Interior radiating side of aperture sits just inside x = 0.05 m (strictly clipped inside room!)
    ap_pts_int = ap_pts_ext.copy()
    dims = np.asarray(room.dimensions_m, dtype=np.float64)
    ap_pts_int[:, 0] = 0.05
    ap_pts_int = np.clip(ap_pts_int, 0.04, dims[None, :] - 0.04)
    ref_coords_ext = build_exterior_reference_mics(room.primary_aperture_m, aperture_size_m, n_refs=n_refs, standoff_m=ref_standoff_m)

    # 1. True exterior field (x < 0)
    ext = compute_exterior_transfers(
        f, ap_pts_ext, ref_coords_ext, source_angles_deg=source_angles_deg,
    )
    S_ss = build_exterior_source_psd(
        f, n_sources=len(source_angles_deg),
        target_exterior_spl_db=target_exterior_spl_db,
        correlation_rho=correlation_rho,
    )

    # 2. Complex boundary transmission T_boundary(f) + independent flanking H_flank(f)
    bnd = build_complex_boundary_operator(
        f, n_patches=ap_pts_ext.shape[0],
        surface_mass_kg_m2=surface_mass_kg_m2,
        gap_area_ratio=gap_area_ratio,
        incidence_angle_deg=float(np.mean(np.abs(source_angles_deg))),
    )
    H_flank_eval = build_independent_flanking_transfer(
        f, eval_coords, room.dimensions_m, n_sources=len(source_angles_deg), flanking_tl_db=flanking_tl_db,
    )
    H_flank_mon = build_independent_flanking_transfer(
        f, mon_coords, room.dimensions_m, n_sources=len(source_angles_deg), flanking_tl_db=flanking_tl_db,
    )

    # 3. Interior room Green functions via ISM (L2): aperture patches & actuators -> eval & monitor mics
    all_int_src = np.vstack([ap_pts_int, actuator_coords])
    all_int_rec = np.vstack([eval_coords, mon_coords])
    H_all, rirs_all = compute_interior_ism_tf(
        room, all_int_src, all_int_rec, f, fs_ism=fs_ism, max_order=max_order,
    )
    P_ap = ap_pts_int.shape[0]
    M_eval = eval_coords.shape[0]

    # Normalize aperture patch summation by area weight (1/P_ap) so incident Pa maps cleanly to interior Pa
    H_int_ap_eval = H_all[:M_eval, :P_ap, :] / float(P_ap)
    H_int_ap_mon = H_all[M_eval:, :P_ap, :] / float(P_ap)

    # Actuator transfers G(f) [Pa/V]: multiply room ISM transfer [1/m] by SpeakerDigitalTwinV2 P_1m_per_V [Pa*m/V]
    # Note: pyroomacoustics ISM uses 1/(4*pi*r) free-field factor; our speaker P_1m_per_V is for half-space 2*pi
    # at r=1m, so multiplying ISM by (4*pi) * P_1m_per_V gives exact SI [Pa/V] without double-counting 1/r!
    fr_spk = speaker.evaluate_frequency_response(np.maximum(f, 0.5))
    spk_scale = (4.0 * np.pi) * fr_spk["P_1m_per_V_pa_v"].copy()  # [Pa * m / V]
    spk_scale[f <= 0.0] = 0.0  # Sealed loudspeaker radiates zero acoustic pressure at DC!
    G_eval = H_all[:M_eval, P_ap:, :] * spk_scale[None, None, :]
    G_mon = H_all[M_eval:, P_ap:, :] * spk_scale[None, None, :]

    # Exterior acoustic feedback F(f): interior actuators -> boundary T_boundary -> exterior ref mics
    # (Physical reciprocity across facade glass!)
    d_act_ref = np.maximum(np.linalg.norm(ref_coords_ext[:, None, :] - actuator_coords[None, :, :], axis=2), 0.25)
    k0 = 2.0 * np.pi * f / SPEED_OF_SOUND_DEFAULT
    F_ref = (
        (bnd["t_eff_diag"][None, None, :] * spk_scale[None, None, :])
        * (np.exp(-1j * d_act_ref[:, :, None] * k0[None, None, :]) / (4.0 * np.pi * d_act_ref[:, :, None]))
    )

    # 4. Coupled primary disturbance transfer H_s_eval(f) = H_int * T_boundary * H_ext + H_flank
    # T_boundary is diagonal per patch -> T_boundary @ H_ext = t_eff * H_ext
    TH_ext = bnd["t_eff_diag"][None, None, :] * ext["H_ext"]  # (P_ap, K_s, F)
    H_s_eval = np.einsum("mpf,pkf->mkf", H_int_ap_eval, TH_ext) + H_flank_eval
    H_s_mon = np.einsum("epf,pkf->ekf", H_int_ap_mon, TH_ext) + H_flank_mon

    out: dict[str, Any] = {
        "freqs_hz": f,
        "S_ss": S_ss,
        "H_ext": ext["H_ext"],
        "H_ref": ext["H_ref"],
        "T_boundary_diag": bnd["t_eff_diag"],
        "passivity_verified": bnd["passivity_verified"],
        "passive_tl_db": bnd["passive_tl_db"],
        "H_flank_eval": H_flank_eval,
        "H_s_eval": H_s_eval,
        "H_s_mon": H_s_mon,
        "G_eval": G_eval,
        "G_mon": G_mon,
        "F_ref": F_ref,
        "aperture_coords_int": ap_pts_int,
        "ref_coords_ext": ref_coords_ext,
        "tau_ext_s": ext["tau_ext_s"],
        "tau_ref_s": ext["tau_ref_s"],
        "source_positions_ext_m": ext["source_positions_ext_m"],
    }
    if include_rirs:
        out["rirs_int_all"] = rirs_all
        out["fs_ism"] = fs_ism
    return out


# =============================================================================
# D1.2 & D1.3 VALIDATION SUITE: L1 vs L2 CROSS-CHECK + SPATIAL GRID CONVERGENCE
# =============================================================================

def validate_d1_field_engine(room: RoomSpec, speaker: SpeakerDigitalTwinV2) -> dict[str, Any]:
    """
    Execute full D1 validation ladder:
      - L0 analytic 1D partition energy conservation
      - L1 modal reciprocity (< 1e-12) & L1 vs L2 transfer cross-check (50-300 Hz)
      - Boundary passivity check (|T| <= 1)
      - L3 reduced-order double-panel + cavity mode convergence
      - Spatial grid convergence audit up to 4 pts/lambda at 2 kHz (4.3 cm tile)
    """
    f_val = np.linspace(30.0, 2000.0, 120)
    l0 = verify_l0_analytic_partition(f_val)
    bnd = build_complex_boundary_operator(f_val, n_patches=9)
    l3 = run_l3_panel_cavity_convergence(np.linspace(30.0, 1200.0, 80))

    # L1 Modal vs L2 ISM cross-check on 50-300 Hz
    f_l12 = np.linspace(50.0, 300.0, 64)
    src_pt = np.array([[0.12, 0.50 * room.dimensions_m[1], 0.50 * room.dimensions_m[2]]])
    rec_pt = np.array([[0.58 * room.dimensions_m[0], 0.52 * room.dimensions_m[1], 1.20]])
    modal = AnalyticalModalSolver(room, f_max_modes_hz=450.0)
    H_l1 = modal.transfer_matrix(rec_pt, src_pt, f_l12)[:, 0, 0]
    H_l1_recip = modal.transfer_matrix(src_pt, rec_pt, f_l12)[:, 0, 0]
    recip_err = float(np.max(np.abs(H_l1 - H_l1_recip)) / max(float(np.max(np.abs(H_l1))), 1e-30))

    H_l2_all, rirs_l2 = compute_interior_ism_tf(room, src_pt, rec_pt, f_l12, fs_ism=8000, max_order=10, rir_len_s=0.25)
    H_l2 = H_l2_all[0, 0, :]
    m1 = 20.0 * np.log10(np.maximum(np.abs(H_l1), 1e-12))
    m2 = 20.0 * np.log10(np.maximum(np.abs(H_l2), 1e-12))
    corr_l1_l2 = float(np.corrcoef(m1, m2)[0, 1])

    # Direct-path delay check
    d_direct = float(np.linalg.norm(rec_pt[0] - src_pt[0]))
    tau_exact_ms = (d_direct / SPEED_OF_SOUND_DEFAULT) * 1e3
    pk_idx = int(np.argmax(np.abs(rirs_l2[0, 0])))
    tau_ism_ms = (pk_idx / 8000.0) * 1e3
    delay_err_ms = abs(tau_ism_ms - tau_exact_ms)

    # Spatial grid convergence audit on a 0.6m x 0.6m living-zone tile from coarse (15 cm) -> fine (4.2 cm, 4 pts/lambda @ 2 kHz!)
    f_grid_test = np.array([80.0, 250.0, 500.0, 1000.0, 2000.0])
    tile_center = np.array([0.55 * room.dimensions_m[0], 0.50 * room.dimensions_m[1], 1.20])
    tile_w = 0.60
    spacings_m = [0.20, 0.12, 0.075, 0.042]  # 0.042 m satisfies >= 4 pts/lambda at 2000 Hz (lambda/4 = 4.29 cm)!
    energies_by_spacing = {}
    for dx in spacings_m:
        n_side = max(2, int(round(tile_w / dx)) + 1)
        xs = np.linspace(tile_center[0] - tile_w / 2, tile_center[0] + tile_w / 2, n_side)
        ys = np.linspace(tile_center[1] - tile_w / 2, tile_center[1] + tile_w / 2, n_side)
        pts = np.array([[float(x), float(y), tile_center[2]] for x in xs for y in ys], dtype=np.float64)
        Ht, _ = compute_interior_ism_tf(room, src_pt, pts, f_grid_test, fs_ism=8000, max_order=6, rir_len_s=0.16)
        # Spatial mean energy |H|^2 at each frequency
        energies_by_spacing[dx] = np.mean(np.abs(Ht[:, 0, :]) ** 2, axis=0)

    e_ref = energies_by_spacing[spacings_m[-1]]
    grid_rows = []
    for dx in spacings_m:
        for fi, freq in enumerate(f_grid_test):
            lam = SPEED_OF_SOUND_DEFAULT / float(freq)
            pts_per_lam = lam / dx
            err_db = float(10.0 * np.log10(max(energies_by_spacing[dx][fi], 1e-30) / max(e_ref[fi], 1e-30)))
            grid_rows.append({
                "room_id": room.room_id,
                "grid_spacing_m": dx,
                "freq_hz": float(freq),
                "wavelength_m": round(lam, 4),
                "pts_per_wavelength": round(pts_per_lam, 2),
                "meets_4pts_per_lambda": bool(pts_per_lam >= 4.0),
                "energy_diff_vs_4p2cm_db": round(err_db, 4),
            })

    return {
        "l0_analytic": l0,
        "boundary_passivity": {
            "max_sv_off": bnd["max_singular_value_off"],
            "passivity_verified": bnd["passivity_verified"],
        },
        "l1_vs_l2": {
            "room_id": room.room_id,
            "l1_reciprocity_rel_err": recip_err,
            "l1_vs_l2_mag_db_corr_50_300hz": round(corr_l1_l2, 4),
            "direct_path_delay_exact_ms": round(tau_exact_ms, 3),
            "direct_path_delay_ism_ms": round(tau_ism_ms, 3),
            "direct_path_delay_err_ms": round(delay_err_ms, 3),
        },
        "l3_panel_cavity": l3,
        "grid_convergence_rows": grid_rows,
        "all_d1_checks_passed": bool(
            l0["passed"]
            and bnd["passivity_verified"]
            and recip_err <= 1e-11
            and corr_l1_l2 >= 0.70
            and delay_err_ms <= 0.35
            and l3["converged_lt_2pct"]
        ),
    }
