"""
topology_optimizer_m3.py
M3 — Multi-Scenario Topology Optimization, Controllability & Observability Analyzer
for AAS-Bar Acoustic Research V4.1 Phase B (Spec Sections 03 & 04).

Closes RT-02 (5 diverse acoustic scenarios including oblique, diffuse incoherent,
dual-entry door+window, and uncorrelated structure-borne flanking) and executes M3.1-M3.3:
  - Standardized physical transfer matrices G(f) in SI units [Pa/V]
  - Expanded topology search space (4 baseline + 2 realistic door-frame asymmetric topologies)
  - Strictly separated DEV (R01-R06) Pareto ranking vs VAL (R07-R10) & FINAL_TEST (T01-T04)
  - Physical reference-mic observability: multiple coherence gamma^2(f), acoustic lead time,
    and bar->ref acoustic feedback coupling
  - Outputs: topology_pareto.csv, controllability_analysis.json, observability_analysis.json,
    shortlisted_topologies.json
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.metrics import compute_spatial_metrics_from_energies
from src.evaluation.reproducibility import load_yaml_config, save_json
from src.optimization.oracle_solver import (
    build_distributed_aperture_sources,
    solve_band_oracle,
)
from src.optimization.spatial_grids import (
    SpatialPointSets,
    build_spatial_point_sets,
    generate_topology_positions,
)
from src.physics.modal_solver import AnalyticalModalSolver, RoomSpec, SPEED_OF_SOUND_DEFAULT
from src.physics.speaker_twin_v2 import P_REF_PA, SpeakerDigitalTwinV2, load_driver_from_yaml


def generate_m3_topology_positions(
    room: RoomSpec,
    topology_name: str,
    n_bars: int,
    wall_standoff_m: float = 0.20,
    corner_standoff_m: float = 0.25,
) -> np.ndarray:
    """
    Extended M3 topology generator adding realistic door-frame perimeter & asymmetric
    modal topologies on top of the 4 Phase A layouts.
    """
    if topology_name in ("distributed_wall", "boundary_array", "hybrid", "corner_oriented"):
        return generate_topology_positions(
            room, topology_name, n_bars,
            wall_standoff_m=wall_standoff_m, corner_standoff_m=corner_standoff_m,
        )

    lx, ly, lz = room.dimensions_m
    ws = min(wall_standoff_m, 0.15 * min(lx, ly))
    cs = min(corner_standoff_m, 0.15 * min(lx, ly))
    _, y0, z0 = room.primary_aperture_m
    # Realistic 1.1m x 1.8m door/window frame perimeter coordinates (bars never block glass center!)
    y_left = max(ws, y0 - 0.62)
    y_right = min(ly - ws, y0 + 0.62)
    z_sill = max(0.35, z0 - 0.85)
    z_hdr = min(lz - 0.25, z0 + 0.90)
    z_mid = z0

    if topology_name == "boundary_frame_asym":
        # Strictly mounted on door/window frame jambs + header + asymmetric side-entry reinforcement
        full_8 = [
            [ws, y_left, 0.42 * lz],
            [ws, y_right, 0.62 * lz],
            [ws, y0 - 0.18, z_hdr],
            [ws, y0 + 0.22, z_sill],
            [ws, y_left, z_hdr],
            [ws, y_right, z_sill],
            [ws, max(ws, y_left - 0.45), z_mid],
            [ws, min(ly - ws, y_right + 0.45), 0.35 * lz],
        ]
        coords = np.array(full_8[:n_bars], dtype=np.float64)

    elif topology_name == "hybrid_asym_frame":
        # Frame-mounted boundary bars + asymmetric far-room modal dampers (breaks room symmetry nodes!)
        full_8 = [
            [ws, y_left, 0.45 * lz],
            [ws, y_right, 0.62 * lz],
            [lx - cs, 0.28 * ly, 0.78 * lz],
            [0.64 * lx, ly - ws, 0.24 * lz],
            [ws, y0, z_hdr],
            [lx - cs, 0.78 * ly, 0.26 * lz],
            [0.38 * lx, ws, 0.74 * lz],
            [ws, y0, z_sill],
        ]
        coords = np.array(full_8[:n_bars], dtype=np.float64)
    else:
        raise ValueError(f"Unknown M3 topology '{topology_name}'")

    eps = 0.05
    coords[:, 0] = np.clip(coords[:, 0], eps, lx - eps)
    coords[:, 1] = np.clip(coords[:, 1], eps, ly - eps)
    coords[:, 2] = np.clip(coords[:, 2], eps, lz - eps)
    return coords


def generate_reference_mic_positions(
    room: RoomSpec,
    n_refs: int = 2,
    include_side_window: bool = False,
) -> np.ndarray:
    """
    Generate realistic physical reference microphone positions along the exterior/inlet plane
    (x = 0.05 m near aperture frame, ahead of indoor bars at x = 0.20 m).
    """
    lx, ly, lz = room.dimensions_m
    _, y0, z0 = room.primary_aperture_m
    x_ref = 0.05
    if n_refs == 1:
        pts = [[x_ref, y0, z0]]
    elif n_refs == 2:
        pts = [
            [x_ref, max(0.15, y0 - 0.45), z0],
            [x_ref, min(ly - 0.15, y0 + 0.45), z0],
        ]
    elif n_refs == 4:
        pts = [
            [x_ref, max(0.15, y0 - 0.50), max(0.40, z0 - 0.45)],
            [x_ref, min(ly - 0.15, y0 + 0.50), min(lz - 0.40, z0 + 0.45)],
            [x_ref, max(0.15, y0 - 0.50), min(lz - 0.40, z0 + 0.45)],
            [x_ref, min(ly - 0.15, y0 + 0.50), max(0.40, z0 - 0.45)],
        ]
    else:
        raise ValueError(f"Unsupported n_refs={n_refs}")

    if include_side_window and n_refs >= 2:
        pts[-1] = [0.55 * lx, 0.05, 0.55 * lz]

    return np.array(pts, dtype=np.float64)


def synthesize_scenario_primary_components(
    modal_solver: AnalyticalModalSolver,
    eval_coords: np.ndarray,
    ctrl_coords: np.ndarray,
    ref_coords: np.ndarray,
    freqs_hz: np.ndarray,
    scenario_name: str,
    nominal_indoor_spl_db: float = 75.0,
) -> dict[str, Any]:
    """
    Build primary acoustic disturbance components `d_ctrl_comp`, `d_eval_comp`, `d_ref_comp`
    of shape (K_incoh, F, M) representing K_incoh mutually UNCORRELATED physical noise processes!
    For purely coherent single-process scenarios K_incoh = 1; for diffuse/multi-entry/flanking
    scenarios K_incoh > 1 so cross-spectral matrices and energy ratios are physically exact.
    """
    room = modal_solver.room
    lx, ly, lz = room.dimensions_m
    k_vec = 2.0 * np.pi * freqs_hz / modal_solver.c
    dist_ap = build_distributed_aperture_sources(room.dimensions_m, room.primary_aperture_m)

    def _coherent_aperture_field(az_deg: float, ap_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_rel = ap_pts[:, 1] - float(np.mean(ap_pts[:, 1]))
        w = np.exp(-1j * k_vec[:, None] * (y_rel[None, :] * np.sin(np.radians(az_deg)))) / ap_pts.shape[0]
        hc = np.einsum("fms,fs->fm", modal_solver.transfer_matrix(ctrl_coords, ap_pts, freqs_hz), w)
        he = np.einsum("fms,fs->fm", modal_solver.transfer_matrix(eval_coords, ap_pts, freqs_hz), w)
        hr = np.einsum("fms,fs->fm", modal_solver.transfer_matrix(ref_coords, ap_pts, freqs_hz), w)
        return hc, he, hr

    if scenario_name == "aperture_az25_coh":
        hc, he, hr = _coherent_aperture_field(25.0, dist_ap)
        d_ctrl_k = hc[None, :, :]
        d_eval_k = he[None, :, :]
        d_ref_k = hr[None, :, :]
        flanking_energy_frac = 0.0

    elif scenario_name == "aperture_az60_coh":
        hc, he, hr = _coherent_aperture_field(60.0, dist_ap)
        d_ctrl_k = hc[None, :, :]
        d_eval_k = he[None, :, :]
        d_ref_k = hr[None, :, :]
        flanking_energy_frac = 0.0

    elif scenario_name == "aperture_diffuse_incoh":
        # 4 independent random-phase surface excitation modes across the 9-pt aperture
        rng = np.random.default_rng(202612)
        H_c_all = modal_solver.transfer_matrix(ctrl_coords, dist_ap, freqs_hz)
        H_e_all = modal_solver.transfer_matrix(eval_coords, dist_ap, freqs_hz)
        H_r_all = modal_solver.transfer_matrix(ref_coords, dist_ap, freqs_hz)
        K_modes = 4
        c_list, e_list, r_list = [], [], []
        for _ in range(K_modes):
            ph = np.exp(1j * rng.uniform(-np.pi, np.pi, size=dist_ap.shape[0])) / np.sqrt(dist_ap.shape[0] * K_modes)
            c_list.append(np.einsum("fms,s->fm", H_c_all, ph))
            e_list.append(np.einsum("fms,s->fm", H_e_all, ph))
            r_list.append(np.einsum("fms,s->fm", H_r_all, ph))
        d_ctrl_k = np.stack(c_list, axis=0)
        d_eval_k = np.stack(e_list, axis=0)
        d_ref_k = np.stack(r_list, axis=0)
        flanking_energy_frac = 0.0

    elif scenario_name == "dual_entry_door_window":
        # Entry 1: Main North door (70% energy) + Entry 2: Independent West side window (30% energy)
        hc1, he1, hr1 = _coherent_aperture_field(25.0, dist_ap)
        win_pts = np.array([
            [0.55 * lx - 0.35, 0.08, 0.45 * lz],
            [0.55 * lx + 0.35, 0.08, 0.45 * lz],
            [0.55 * lx - 0.35, 0.08, 0.72 * lz],
            [0.55 * lx + 0.35, 0.08, 0.72 * lz],
        ], dtype=np.float64)
        win_pts[:, 0] = np.clip(win_pts[:, 0], 0.15, lx - 0.15)
        w2 = np.ones((freqs_hz.size, win_pts.shape[0]), dtype=np.complex128) / win_pts.shape[0]
        hc2 = np.einsum("fms,fs->fm", modal_solver.transfer_matrix(ctrl_coords, win_pts, freqs_hz), w2)
        he2 = np.einsum("fms,fs->fm", modal_solver.transfer_matrix(eval_coords, win_pts, freqs_hz), w2)
        hr2 = np.einsum("fms,fs->fm", modal_solver.transfer_matrix(ref_coords, win_pts, freqs_hz), w2)
        # Scale entry 2 to 30% of entry 1+2 total validation energy
        e1 = float(np.mean(np.sum(0.5 * np.abs(he1) ** 2, axis=0)))
        e2 = float(np.mean(np.sum(0.5 * np.abs(he2) ** 2, axis=0)))
        scale2 = np.sqrt((0.30 / 0.70) * (e1 / max(e2, 1e-30)))
        d_ctrl_k = np.stack([hc1, hc2 * scale2], axis=0)
        d_eval_k = np.stack([he1, he2 * scale2], axis=0)
        d_ref_k = np.stack([hr1, hr2 * scale2], axis=0)
        flanking_energy_frac = 0.0

    elif scenario_name == "flanking_uncorrelated_15pct":
        # 85% coherent airborne door aperture + 15% unobservable structure-borne flanking floor
        hc, he, hr = _coherent_aperture_field(25.0, dist_ap)
        d_ctrl_k = hc[None, :, :]
        d_eval_k = he[None, :, :]
        d_ref_k = hr[None, :, :]
        flanking_energy_frac = 0.15

    else:
        raise ValueError(f"Unknown scenario '{scenario_name}'")

    # Normalize total validation mean-square pressure across all K_incoh components to nominal_indoor_spl_db
    p_target_rms = P_REF_PA * (10.0 ** (nominal_indoor_spl_db / 20.0))
    airborne_target_ms = (p_target_rms ** 2) * (1.0 - flanking_energy_frac)
    raw_ms = float(np.mean(np.sum(0.5 * np.abs(d_eval_k) ** 2, axis=(0, 1))))
    gain = np.sqrt(airborne_target_ms / max(raw_ms, 1e-30))

    d_ctrl_k = d_ctrl_k * gain
    d_eval_k = d_eval_k * gain
    d_ref_k = d_ref_k * gain
    # Uncorrelated structure-borne flanking mean-square pressure per point & freq bin
    flanking_ms_per_pt_freq = (p_target_rms ** 2) * flanking_energy_frac / max(freqs_hz.size, 1)

    return {
        "scenario_name": scenario_name,
        "d_ctrl_k": d_ctrl_k,
        "d_eval_k": d_eval_k,
        "d_ref_k": d_ref_k,
        "flanking_energy_frac": flanking_energy_frac,
        "flanking_ms_per_pt_freq": flanking_ms_per_pt_freq,
    }


def evaluate_multiscenario_oracle(
    modal_solver: AnalyticalModalSolver,
    speaker: SpeakerDigitalTwinV2,
    bar_coords: np.ndarray,
    grids: SpatialPointSets,
    freqs_hz: np.ndarray,
    scenario_data: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate Tier-A Constrained Oracle across K_incoh mutually uncorrelated source processes.
    For each independent process k, the optimal control vector u_k(f) cancels component k
    while total residual energy sums incoherently across k + unobservable flanking floor.
    """
    spk_resp = speaker.evaluate_frequency_response(freqs_hz)
    A_per_V = spk_resp["A_per_V_m3_s2_v"]
    G_ctrl = modal_solver.transfer_matrix(grids.control_coords, bar_coords, freqs_hz) * A_per_V[:, None, None]
    G_val = modal_solver.transfer_matrix(grids.validation_coords, bar_coords, freqs_hz) * A_per_V[:, None, None]

    d_ctrl_k = scenario_data["d_ctrl_k"]  # (K, F, M_c)
    d_eval_k = scenario_data["d_eval_k"]  # (K, F, M_v)
    flank_ms = float(scenario_data["flanking_ms_per_pt_freq"])
    K, F, M_v = d_eval_k.shape

    pf_off = np.full((F, M_v), flank_ms, dtype=np.float64)
    pf_on = np.full((F, M_v), flank_ms, dtype=np.float64)
    total_power_w = 0.0
    max_bar_x_sq = np.zeros(bar_coords.shape[0], dtype=np.float64)
    ctrl_info = None

    for k in range(K):
        sol_k = solve_band_oracle(G_ctrl, d_ctrl_k[k], freqs_hz, speaker, constrained=True)
        if ctrl_info is None:
            ctrl_info = sol_k["controllability"]
        p_res_k = d_eval_k[k] + np.einsum("fmb,fb->fm", G_val, sol_k["U_opt_volt"])
        pf_off += 0.5 * (np.abs(d_eval_k[k]) ** 2)
        pf_on += 0.5 * (np.abs(p_res_k) ** 2)
        total_power_w += sol_k["effort"]["total_power_w"]
        max_bar_x_sq += (sol_k["effort"]["max_bar_x_peak_mm"] ** 2)

    p_off_band = np.sum(pf_off, axis=0)
    p_on_band = np.sum(pf_on, axis=0)
    metrics = compute_spatial_metrics_from_energies(
        p_off_band, p_on_band,
        per_freq_off_sq=pf_off, per_freq_on_sq=pf_on, freqs_hz=freqs_hz,
    )
    # Also compute exact worst-5% tail mean (Phase B RT-03 requirement)
    point_dl = 10.0 * np.log10(np.maximum(p_off_band, 1e-24) / np.maximum(p_on_band, 1e-24))
    n_tail = max(1, int(np.ceil(0.05 * len(point_dl))))
    worst_5pct_mean_db = float(np.mean(np.sort(point_dl)[:n_tail]))
    metrics["worst_5pct_tail_mean_db"] = round(worst_5pct_mean_db, 4)

    return {
        "metrics": metrics,
        "controllability": ctrl_info,
        "total_power_w": round(total_power_w, 4),
        "est_peak_x_mm": round(float(np.sqrt(np.max(max_bar_x_sq))), 4),
    }


def analyze_reference_observability(
    modal_solver: AnalyticalModalSolver,
    speaker: SpeakerDigitalTwinV2,
    bar_coords: np.ndarray,
    eval_coords: np.ndarray,
    ref_coords: np.ndarray,
    freqs_hz: np.ndarray,
    scenario_data: dict[str, Any],
    ref_snr_db: float = 40.0,
) -> dict[str, Any]:
    """
    Quantify physical reference observability (Roadmap M3.3):
      1. Multiple Coherence gamma^2(f) between R reference mics (with sensor noise) and room field d(f)
         -> exact coherence-limited attenuation ceiling: -10 * log10(1 - gamma^2)
      2. Acoustic preview lead time (ms): min propagation margin from reference to bars & living zone
      3. Acoustic feedback coupling: speaker->ref_mic gain relative to speaker->living-zone gain
    """
    d_eval_k = scenario_data["d_eval_k"]  # (K, F, M)
    d_ref_k = scenario_data["d_ref_k"]    # (K, F, R)
    flank_ms = float(scenario_data["flanking_ms_per_pt_freq"])
    K, F, M = d_eval_k.shape
    R = d_ref_k.shape[2]

    # Sensor noise variance per ref mic corresponding to ref_snr_db
    ref_signal_power = float(np.mean(np.sum(0.5 * np.abs(d_ref_k) ** 2, axis=0)))
    sigma_n_sq = ref_signal_power * (10.0 ** (-ref_snr_db / 10.0))

    gamma2_f = np.zeros(F, dtype=np.float64)
    for fi in range(F):
        X = d_ref_k[:, fi, :]   # (K, R)
        D = d_eval_k[:, fi, :]  # (K, M)
        # Cross-spectral matrices (0.5 factor cancels in coherence except in sensor noise)
        S_xx = 0.5 * (X.conj().T @ X) + sigma_n_sq * np.eye(R, dtype=np.complex128)
        S_xd = 0.5 * (X.conj().T @ D)  # (R, M)
        S_dd_tr = float(np.sum(0.5 * np.abs(D) ** 2)) + M * flank_ms

        # Explained energy trace: tr(S_xd^H S_xx^{-1} S_xd) solved safely via lstsq/SVD
        S_xx_inv_S_xd, *_ = np.linalg.lstsq(S_xx, S_xd, rcond=1e-10)
        explained = float(np.real(np.sum(np.conj(S_xd) * S_xx_inv_S_xd)))
        gamma2_f[fi] = float(np.clip(explained / max(S_dd_tr, 1e-30), 0.0, 1.0))

    mean_g2 = float(np.mean(gamma2_f))
    coh_ceiling_db = float(-10.0 * np.log10(max(1.0 - mean_g2, 1e-6)))

    # Geometric acoustic preview lead time:
    # From aperture center -> ref_mic vs aperture center -> bars vs aperture -> nearest living zone point
    ap = np.array(modal_solver.room.primary_aperture_m, dtype=np.float64)
    dist_ap_ref = float(np.min(np.linalg.norm(ref_coords - ap[None, :], axis=1)))
    dist_ap_bars = np.linalg.norm(bar_coords - ap[None, :], axis=1)
    # Causal feedforward lead time = (d(ap->eval) - d(ap->ref) - d(bar->eval)) / c
    # Direct path margin from nearest ref to nearest bar
    dist_ref_bar = np.linalg.norm(bar_coords[:, None, :] - ref_coords[None, :, :], axis=2)
    min_ref_to_bar_ms = float(np.min(dist_ref_bar) / SPEED_OF_SOUND_DEFAULT * 1000.0)
    median_ref_to_bar_ms = float(np.median(np.min(dist_ref_bar, axis=1)) / SPEED_OF_SOUND_DEFAULT * 1000.0)

    # Acoustic feedback ratio: mean |H(ref, bar)| / mean |H(eval, bar)| in dB
    H_fb = modal_solver.transfer_matrix(ref_coords, bar_coords, freqs_hz)
    H_sec = modal_solver.transfer_matrix(eval_coords, bar_coords, freqs_hz)
    fb_ratio_db = float(10.0 * np.log10(
        max(float(np.mean(np.abs(H_fb) ** 2)), 1e-30)
        / max(float(np.mean(np.abs(H_sec) ** 2)), 1e-30)
    ))

    return {
        "scenario": scenario_data["scenario_name"],
        "n_refs": R,
        "ref_snr_db": ref_snr_db,
        "mean_multiple_coherence": round(mean_g2, 4),
        "min_multiple_coherence": round(float(np.min(gamma2_f)), 4),
        "coherence_upper_bound_db": round(coh_ceiling_db, 2),
        "min_ref_to_bar_lead_ms": round(min_ref_to_bar_ms, 3),
        "median_ref_to_bar_lead_ms": round(median_ref_to_bar_ms, 3),
        "acoustic_feedback_vs_room_db": round(fb_ratio_db, 2),
    }


def run_m3_topology_optimization(
    rooms: dict[str, RoomSpec],
    splits: dict[str, list[str]],
    output_dir: Path,
    quick: bool = False,
) -> dict[str, Any]:
    """
    Execute M3 multi-scenario topology search across DEV (tuning), VAL (Pareto validation),
    and FINAL_TEST (read-only unseen rooms), exporting all required M3.3 artifacts.
    """
    print("\n" + "=" * 85)
    print("M3: MULTI-SCENARIO TOPOLOGY OPTIMIZATION, CONTROLLABILITY & OBSERVABILITY")
    print("=" * 85)

    pb_cfg = load_yaml_config("configs/benchmarks/phase_b_gates.yaml")
    pa_cfg = load_yaml_config("configs/benchmarks/phase_a_gates.yaml")
    m3_g = pb_cfg["m3_oracle_grid"]
    freqs_hz = np.arange(
        float(m3_g["f_min_hz"]),
        float(m3_g["f_max_hz"]) + 0.5 * float(m3_g["df_hz"]),
        float(m3_g["df_hz"]) * (2.0 if quick else 1.0),
    )

    drv = load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10)
    spk = SpeakerDigitalTwinV2(drv)

    candidates: list[tuple[str, int]] = [
        ("distributed_wall", 4),
        ("distributed_wall", 6),
        ("distributed_wall", 8),
        ("boundary_array", 2),
        ("boundary_array", 4),
        ("boundary_array", 6),
        ("boundary_array", 8),
        ("hybrid", 4),
        ("hybrid", 6),
        ("hybrid", 8),
        ("corner_oriented", 4),
        ("corner_oriented", 8),
        ("boundary_frame_asym", 4),
        ("boundary_frame_asym", 6),
        ("boundary_frame_asym", 8),
        ("hybrid_asym_frame", 4),
        ("hybrid_asym_frame", 6),
        ("hybrid_asym_frame", 8),
    ]

    scenarios = [
        "aperture_az25_coh",
        "aperture_az60_coh",
        "aperture_diffuse_incoh",
        "dual_entry_door_window",
        "flanking_uncorrelated_15pct",
    ]

    room_split_map = {}
    for sp_name, rids in splits.items():
        for rid in rids:
            room_split_map[rid] = sp_name

    # Pre-build modal solvers and grids for all rooms
    pareto_rows: list[dict[str, Any]] = []
    controllability_r03: dict[str, Any] = {}
    observability_records: dict[str, Any] = {}

    for rid, room in rooms.items():
        sp_label = room_split_map.get(rid, "unknown")
        solver = AnalyticalModalSolver(room, f_max_modes_hz=float(m3_g["modal_solver_max_freq_hz"]))
        grids = build_spatial_point_sets(room, pa_cfg["spatial_grids"])
        ref2 = generate_reference_mic_positions(room, n_refs=2)

        # Precompute all 5 scenarios once per room
        scen_cache = {
            sc: synthesize_scenario_primary_components(
                solver, grids.validation_coords, grids.control_coords, ref2, freqs_hz, sc, 75.0
            )
            for sc in scenarios
        }

        for topo, nb in candidates:
            bars = generate_m3_topology_positions(room, topo, nb)
            for sc in scenarios:
                res = evaluate_multiscenario_oracle(solver, spk, bars, grids, freqs_hz, scen_cache[sc])
                m = res["metrics"]
                c = res["controllability"]
                pareto_rows.append({
                    "room_id": rid,
                    "split": sp_label,
                    "topology": topo,
                    "n_bars": nb,
                    "scenario": sc,
                    "driver_id": drv.driver_id,
                    "global_dl_db": round(float(m["global_energy_atten_db"]), 3),
                    "cov_3db_pct": round(float(m["coverage_ge_3db_pct"]), 2),
                    "cov_6db_pct": round(float(m["coverage_ge_6db_pct"]), 2),
                    "median_db": round(float(m["median_db"]), 3),
                    "p05_signed_db": round(float(m["p05_db"]), 3),
                    "worst_point_db": round(float(m["min_point_db"]), 3),
                    "worst_5pct_tail_mean_db": round(float(m["worst_5pct_tail_mean_db"]), 3),
                    "worst_5pct_amp_db": round(float(m["worst_tail_5pct_amp_db"]), 3),
                    "peak_mode_db": round(float(m["peak_mode_atten_db"] or 0.0), 3),
                    "peak_mode_freq_hz": m["peak_mode_freq_hz"],
                    "eff_rank_1e2": c["effective_rank_1e2_mean"],
                    "cond_num_median": c["condition_number_median"],
                    "orth_residual_ratio": c["orthogonal_residual_ratio_mean"],
                    "total_power_w": res["total_power_w"],
                    "est_peak_x_mm": res["est_peak_x_mm"],
                })

                if rid == "R03" and sc == "aperture_az25_coh":
                    controllability_r03[f"{topo}_{nb}bars"] = {
                        "topology": topo,
                        "n_bars": nb,
                        "controllability": c,
                        "global_dl_db": round(float(m["global_energy_atten_db"]), 3),
                        "total_power_w": res["total_power_w"],
                    }

        # Detailed reference observability audit on R03 across R in {1, 2, 4} & all 5 scenarios
        if rid == "R03":
            for n_ref in (1, 2, 4):
                r_pts = generate_reference_mic_positions(room, n_refs=n_ref)
                b_ref = generate_m3_topology_positions(room, "boundary_array", 6)
                observability_records[f"R{n_ref}_main_entry"] = {}
                for sc in scenarios:
                    sc_d = synthesize_scenario_primary_components(
                        solver, grids.validation_coords, grids.control_coords, r_pts, freqs_hz, sc, 75.0
                    )
                    observability_records[f"R{n_ref}_main_entry"][sc] = analyze_reference_observability(
                        solver, spk, b_ref, grids.validation_coords, r_pts, freqs_hz, sc_d, ref_snr_db=40.0
                    )
            # Also test R=2 with one ref mic on side window for dual_entry scenario
            r_dual = generate_reference_mic_positions(room, n_refs=2, include_side_window=True)
            sc_dual = synthesize_scenario_primary_components(
                solver, grids.validation_coords, grids.control_coords, r_dual, freqs_hz, "dual_entry_door_window", 75.0
            )
            observability_records["R2_door_plus_side_window"] = {
                "dual_entry_door_window": analyze_reference_observability(
                    solver, spk, generate_m3_topology_positions(room, "hybrid", 6),
                    grids.validation_coords, r_dual, freqs_hz, sc_dual, ref_snr_db=40.0
                )
            }

        print(f"  [M3] Room {rid} ({sp_label:<10}): evaluated {len(candidates)} topologies x {len(scenarios)} scenarios")

    # Aggregate strictly by split (DEV for ranking, VAL and FINAL_TEST segregated!)
    agg_rows: list[dict[str, Any]] = []
    for topo, nb in candidates:
        entry: dict[str, Any] = {"topology": topo, "n_bars": nb}
        for sp_name in ("dev", "val", "final_test"):
            grp_all = [r for r in pareto_rows if r["split"] == sp_name and r["topology"] == topo and r["n_bars"] == nb]
            grp_coh = [r for r in grp_all if r["scenario"] == "aperture_az25_coh"]
            entry[f"{sp_name}_mean_all5_dl_db"] = round(float(np.mean([g["global_dl_db"] for g in grp_all])), 3)
            entry[f"{sp_name}_min_all5_dl_db"] = round(float(np.min([g["global_dl_db"] for g in grp_all])), 3)
            entry[f"{sp_name}_az25_dl_db"] = round(float(np.mean([g["global_dl_db"] for g in grp_coh])), 3)
            entry[f"{sp_name}_mean_cov3_pct"] = round(float(np.mean([g["cov_3db_pct"] for g in grp_all])), 2)
            entry[f"{sp_name}_mean_p05_signed_db"] = round(float(np.mean([g["p05_signed_db"] for g in grp_all])), 3)
            entry[f"{sp_name}_mean_power_w"] = round(float(np.mean([g["total_power_w"] for g in grp_all])), 4)
        agg_rows.append(entry)

    # Identify Pareto frontier strictly on DEV multi-scenario metrics (never peeking at VAL or FINAL_TEST!)
    for i, a in enumerate(agg_rows):
        dominated = False
        for j, b in enumerate(agg_rows):
            if i == j:
                continue
            ge = (
                b["dev_mean_all5_dl_db"] >= a["dev_mean_all5_dl_db"]
                and b["dev_mean_cov3_pct"] >= a["dev_mean_cov3_pct"]
                and b["n_bars"] <= a["n_bars"]
                and b["dev_mean_p05_signed_db"] >= a["dev_mean_p05_signed_db"]
            )
            gt = (
                b["dev_mean_all5_dl_db"] > a["dev_mean_all5_dl_db"]
                or b["dev_mean_cov3_pct"] > a["dev_mean_cov3_pct"]
                or b["n_bars"] < a["n_bars"]
                or b["dev_mean_p05_signed_db"] > a["dev_mean_p05_signed_db"]
            )
            if ge and gt:
                dominated = True
                break
        a["dev_is_pareto_optimal"] = not dominated

    # Mandatory M3.3 shortlist: 4B Boundary, 4B Hybrid, 6B Boundary, 8B Boundary + top asymmetric DEV candidate
    mandatory_keys = [
        ("boundary_array", 4),
        ("hybrid", 4),
        ("boundary_array", 6),
        ("boundary_array", 8),
    ]
    asym_cands = [r for r in agg_rows if r["topology"] in ("boundary_frame_asym", "hybrid_asym_frame") and r["n_bars"] == 6]
    best_asym = max(asym_cands, key=lambda r: r["dev_mean_all5_dl_db"])
    shortlist_keys = [*mandatory_keys, (best_asym["topology"], best_asym["n_bars"])]

    shortlist = []
    for topo, nb in shortlist_keys:
        rec = next(r for r in agg_rows if r["topology"] == topo and r["n_bars"] == nb)
        shortlist.append({
            **rec,
            "shortlist_role": (
                "cost_entry_4b_boundary" if (topo, nb) == ("boundary_array", 4)
                else "cost_entry_4b_hybrid_surround_balance" if (topo, nb) == ("hybrid", 4)
                else "priority_6b_boundary_candidate" if (topo, nb) == ("boundary_array", 6)
                else "upper_reference_8b_boundary" if (topo, nb) == ("boundary_array", 8)
                else "best_dev_asymmetric_frame_6b"
            ),
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    pareto_csv = output_dir / "topology_pareto.csv"
    with pareto_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pareto_rows[0].keys()))
        w.writeheader()
        w.writerows(pareto_rows)

    save_json(
        {
            "schema_version": "4.1.1",
            "milestone": "M3_controllability_analysis",
            "room_id": "R03",
            "records": controllability_r03,
        },
        output_dir / "controllability_analysis.json",
    )
    save_json(
        {
            "schema_version": "4.1.1",
            "milestone": "M3_observability_analysis",
            "room_id": "R03",
            "records": observability_records,
        },
        output_dir / "observability_analysis.json",
    )
    shortlist_payload = {
        "schema_version": "4.1.1",
        "milestone": "M3_shortlisted_topologies",
        "selection_split": "dev (R01-R06 only; VAL and FINAL_TEST read-only)",
        "scenarios_evaluated": scenarios,
        "shortlist": shortlist,
        "all_candidates_summary": agg_rows,
    }
    save_json(shortlist_payload, output_dir / "shortlisted_topologies.json")
    return shortlist_payload
