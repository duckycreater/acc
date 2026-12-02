"""Unit tests for Tier-A SVD Oracle Solver, rank-deficiency handling, actuator constraints, and grid separation."""

from __future__ import annotations

import numpy as np

from src.evaluation.reproducibility import load_yaml_config
from src.optimization.oracle_solver import (
    build_distributed_aperture_sources,
    evaluate_oracle_configuration,
    solve_band_oracle,
    solve_pressure_matching_svd,
)
from src.optimization.spatial_grids import build_spatial_point_sets, generate_topology_positions
from src.physics.modal_solver import AnalyticalModalSolver, room_spec_from_config
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml


def _setup_r03():
    rcfg = load_yaml_config("configs/rooms/benchmark_10_rooms.yaml")
    gcfg = load_yaml_config("configs/benchmarks/phase_a_gates.yaml")
    r03 = room_spec_from_config("R03", rcfg["rooms"]["R03"])
    solver = AnalyticalModalSolver(r03, f_max_modes_hz=350.0)
    grids = build_spatial_point_sets(r03, gcfg["spatial_grids"])
    drv = load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10)
    spk = SpeakerDigitalTwinV2(drv)
    return r03, solver, grids, spk


def test_single_colocated_source_exact_cancellation():
    r03, solver, grids, _ = _setup_r03()
    freqs = np.array([100.0])
    src = np.array([r03.primary_aperture_m])
    G = solver.transfer_matrix(grids.validation_coords, src, freqs)[0]  # (M, 1)
    d = G[:, 0] * 1.5  # exact primary excitation

    u_opt, diag = solve_pressure_matching_svd(G, d, lam=0.0)
    res = d + G @ u_opt
    atten_db = 10.0 * np.log10(np.sum(np.abs(d) ** 2) / max(np.sum(np.abs(res) ** 2), 1e-30))
    assert atten_db > 120.0
    assert diag["orthogonal_residual_ratio"] < 1e-12


def test_rank_deficient_matrix_handled_safely():
    rng = np.random.default_rng(7)
    g1 = rng.standard_normal((50, 1)) + 1j * rng.standard_normal((50, 1))
    # Duplicate exact column -> rank 1 matrix with 3 columns (rank-deficient!)
    G = np.hstack([g1, g1, g1])
    d = rng.standard_normal(50) + 1j * rng.standard_normal(50)

    u_opt, diag = solve_pressure_matching_svd(G, d, lam=0.0)
    assert np.all(np.isfinite(u_opt))
    assert diag["effective_rank_1e2"] == 1
    assert np.isinf(diag["condition_number"])


def test_constrained_oracle_obeys_physical_actuator_limits():
    r03, solver, grids, spk = _setup_r03()
    freqs = np.arange(80.0, 251.0, 10.0)
    bars = generate_topology_positions(r03, "corner_oriented", 4)

    # Deliberately extreme indoor SPL (115 dB) & tight total budget (0.5 W) to force actuator limits active
    res = evaluate_oracle_configuration(
        modal_solver=solver,
        speaker=spk,
        bar_coords=bars,
        control_coords=grids.control_coords,
        validation_coords=grids.validation_coords,
        stress_coords=None,
        freqs_hz=freqs,
        band_hz=(80.0, 250.0),
        nominal_indoor_spl_db=115.0,
        total_power_budget_w=0.5,
        compute_plant_mismatch_sensitivity=False,
    )
    eff = res["constrained"]["effort"]
    assert res["constrained"]["constraint_active"] is True
    assert eff["total_power_w"] <= 0.5 * 1.001
    assert eff["max_bar_power_w"] <= spk.d.Pmax_w * 1.001
    assert eff["max_bar_v_peak_v"] <= spk.d.Vmax_v * 1.001
    assert eff["max_bar_x_peak_mm"] <= (spk.d.Xmax_m * 1e3) * 1.001


def test_unconstrained_oracle_monotonicity_when_adding_sources():
    r03, solver, grids, spk = _setup_r03()
    freqs = np.arange(80.0, 251.0, 10.0)
    bars_8 = generate_topology_positions(r03, "corner_oriented", 8)
    bars_4 = bars_8[:4]  # strict subset

    res4 = evaluate_oracle_configuration(
        solver, spk, bars_4, grids.control_coords, grids.validation_coords,
        None, freqs, band_hz=(80.0, 250.0), nominal_indoor_spl_db=75.0,
        compute_plant_mismatch_sensitivity=False,
    )
    res8 = evaluate_oracle_configuration(
        solver, spk, bars_8, grids.control_coords, grids.validation_coords,
        None, freqs, band_hz=(80.0, 250.0), nominal_indoor_spl_db=75.0,
        compute_plant_mismatch_sensitivity=False,
    )
    # Adding strictly new sources cannot worsen unconstrained global attenuation on control/validation
    assert (
        res8["unconstrained"]["validation_metrics"]["global_energy_atten_db"]
        >= res4["unconstrained"]["validation_metrics"]["global_energy_atten_db"] - 0.5
    )


def test_control_validation_stress_grid_separation():
    _, _, grids, _ = _setup_r03()
    assert grids.validation_coords.shape[0] >= 300
    assert grids.stress_coords.shape[0] >= 1000

    # Ensure zero exact coordinate overlap between control and validation grids
    diff = grids.control_coords[:, None, :] - grids.validation_coords[None, :, :]
    min_dist = float(np.min(np.linalg.norm(diff, axis=2)))
    assert min_dist > 0.02


def test_distributed_aperture_eliminates_colocated_dipole_artifact():
    r03, solver, grids, spk = _setup_r03()
    freqs = np.arange(80.0, 251.0, 10.0)
    bars = generate_topology_positions(r03, "distributed_wall", 4)
    dist_ap = build_distributed_aperture_sources(r03.dimensions_m, r03.primary_aperture_m)

    res_pt = evaluate_oracle_configuration(
        solver, spk, bars, grids.control_coords, grids.validation_coords,
        None, freqs, band_hz=(80.0, 250.0), primary_source_coords=None,
        compute_plant_mismatch_sensitivity=False,
    )
    res_da = evaluate_oracle_configuration(
        solver, spk, bars, grids.control_coords, grids.validation_coords,
        None, freqs, band_hz=(80.0, 250.0), primary_source_coords=dist_ap,
        compute_plant_mismatch_sensitivity=False,
    )
    dl_pt = res_pt["constrained"]["validation_metrics"]["global_energy_atten_db"]
    dl_da = res_da["constrained"]["validation_metrics"]["global_energy_atten_db"]
    assert dist_ap.shape == (9, 3)
    assert dl_da < dl_pt - 5.0  # Distributed aperture cannot be trivially cancelled by 1 colocated bar
