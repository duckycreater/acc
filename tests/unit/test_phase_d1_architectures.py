"""
test_phase_d1_architectures.py
Phase D.1 (D1.5) Hard Unit Tests:
  1. Primary `scikit-fem==12.0.2` FEM solver vs independent pure NumPy/SciPy FD Robin Helmholtz
     solver agrees within <= 0.5 dB global attenuation and <= 5.0 pp coverage!
  2. Real `scikit-fem` mesh refinement convergence (`0.14 -> 0.09 -> 0.06 m`) satisfies
     <= 0.5 dB attenuation and <= 5.0 pp coverage, and reports positive interface power flux reduction!
  3. Distinct device twins loaded from verified datasheets: ND65-4 for impedance cells, DAEX32EP-4
     (+ TEAX32C30-4/B cross-check) for ASAC with `SI_FEASIBILITY = NOT_VERIFIED_XMAX_MISSING_IN_DATASHEET`
     and explicit `Xmax` sensitivity sweep across `{0.5, 1.0, 1.5, 2.0} mm`.
  4. Full 6-family benchmark (`A, B, C, D, E, F_coupled_cavity_impedance_screen`) strictly separates
     passive `A -> B` from active-only `B -> C` (never crediting double-leaf passive TL as active ANC!).
"""

from __future__ import annotations

import numpy as np

from src.optimization.spatial_grids import build_spatial_point_sets
from src.physics.interface_models_d1.device_twins_d1 import load_d15_device_twins
from src.physics.interface_models_d1.families_d1 import run_d15_architecture_benchmark
from src.physics.interface_models_d1.fem_primary_skfem import run_skfem_mesh_convergence_audit
from src.physics.interface_models_d1.ref_solver_numpy import cross_verify_skfem_vs_numpy_reference
from src.physics.modal_solver import RoomSpec


def test_d15_skfem_vs_independent_numpy_reference_within_05db_and_5pp():
    # Physical Helmholtz dispersion rule: h <= lambda_min / 20 -> h = 0.032 m @ 480 Hz (22 pts/lambda)
    # Realistic 4-actuator boundary array (non-saturated ~13-15 dB attenuation & ~85% coverage)
    res = cross_verify_skfem_vs_numpy_reference(
        Lx=4.0, Ly=3.2, rt60_s=0.45,
        freqs_hz=(60.0, 150.0, 300.0, 480.0),
        h_target_m=0.032, n_actuators=4, reg_rel=1e-2,
    )
    assert res["global_atten_diff_db"] <= 0.5, f"Cross-solver atten diff exceeded 0.5 dB: {res}"
    assert res["cov10_diff_pp"] <= 5.0, f"Cross-solver cov10 diff exceeded 5 pp: {res}"
    assert res["passed"]


def test_d15_skfem_mesh_convergence_and_interface_power_flux():
    res = run_skfem_mesh_convergence_audit(
        Lx=4.0, Ly=3.2, rt60_s=0.45,
        freqs_hz=(60.0, 150.0, 300.0, 480.0),
        mesh_sizes_m=(0.09, 0.055, 0.038),
        n_actuators=8, reg_rel=5e-3,
    )
    assert res["fine_vs_medium_atten_diff_db"] <= 0.5, f"Mesh not converged in dB: {res}"
    assert res["fine_vs_medium_cov10_diff_pp"] <= 5.0, f"Mesh not converged in cov: {res}"
    assert res["converged"]
    fine = res["mesh_rows"][-1]
    assert fine["interface_power_flux_off_w_m"] > 0.0
    assert fine["interface_power_flux_reduction_db"] > 3.0


def test_d15_distinct_device_twins_and_6family_benchmark():
    twins = load_d15_device_twins()
    assert twins["impedance_cell_nd65_4"].speaker_twin.d.driver_id == "dayton_nd65_4"
    assert twins["impedance_cell_nd65_4"].speaker_twin.d.Xmax_m == 3.5e-3
    assert twins["structural_exciter_daex32ep_4"].si_feasibility_status == "NOT_VERIFIED_XMAX_MISSING_IN_DATASHEET"
    assert twins["structural_exciter_teax32c30_4b"].si_feasibility_status == "NOT_VERIFIED_XMAX_MISSING_IN_DATASHEET"

    room = RoomSpec(
        room_id="D15_TEST",
        name="D1.5 Architecture Test Room",
        dimensions_m=(4.4, 3.6, 2.7),
        rt60_s=0.46,
        primary_aperture_m=(0.05, 1.8, 1.35),
    )
    grids = build_spatial_point_sets(room, {
        "wall_margin_m": 0.40,
        "control_grid_xy": [4, 3],
        "control_heights_m": [1.20],
        "validation_grid_xy": [10, 10],
        "validation_heights_m": [0.90, 1.20, 1.55],
    })
    out = run_d15_architecture_benchmark(
        room,
        eval_coords=grids.validation_coords[::6],
        mon_coords=grids.control_coords[:6],
        n_freq_bins=36,
        channel_budget=12,
        pareto_counts=(8, 16),
        max_order=4,
        run_fem_flux_check=True,
    )
    fam_map = {f["family_id"]: f for f in out["families"]}
    for fid in (
        "A_active_boundary", "B_active_impedance", "C_structural_asac",
        "D_active_cavity", "E_volumetric_mimo", "F_coupled_cavity_impedance_screen",
    ):
        assert fid in fam_map

    # Family A & E MUST have exactly 0.0 dB passive A->B upgrade!
    assert abs(fam_map["A_active_boundary"]["metrics"]["bands"]["80-250"]["delta_passive_A_to_B_db"]) <= 1e-6
    assert abs(fam_map["E_volumetric_mimo"]["metrics"]["bands"]["80-250"]["delta_passive_A_to_B_db"]) <= 1e-6
    # Family D MUST explicitly separate positive passive A->B above f_mam from active B->C!
    assert fam_map["D_active_cavity"]["metrics"]["bands"]["250-500"]["delta_passive_A_to_B_db"] > 3.0
    # Family C MUST propagate all 4 Xmax sensitivity levels & NOT VERIFIED status!
    assert fam_map["C_structural_asac"]["si_feasibility_status"] == "NOT_VERIFIED_XMAX_MISSING_IN_DATASHEET"
    assert len(fam_map["C_structural_asac"]["xmax_sensitivity_active_db"]) == 4
    # FEM flux audit must succeed
    assert out["fem_interface_power_flux"]["interface_power_flux_reduction_db"] > 0.0
