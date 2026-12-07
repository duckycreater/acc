"""
test_phase_d_field_and_limits.py
Unit & physics verification tests for Phase D1 (Coupled Exterior-Boundary-Interior Field)
and Phase D2 (Fundamental Limits Decomposition: Controllability, Coherence, Joint A2, Preview).
"""

from __future__ import annotations

import numpy as np

from src.optimization.field_limits import decompose_fundamental_limits, ideal_coherence_for_target_db
from src.optimization.spatial_grids import build_spatial_point_sets
from src.optimization.topology_optimizer_m3 import generate_m3_topology_positions
from src.physics.coupled_field import assemble_coupled_scene, validate_d1_field_engine
from src.physics.modal_solver import RoomSpec
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml


def _sample_r03() -> RoomSpec:
    return RoomSpec(
        room_id="R03",
        name="R03 DEV",
        dimensions_m=(4.8, 3.8, 2.8),
        rt60_s=0.52,
        primary_aperture_m=(0.05, 1.9, 1.3),
    )


def test_d1_l0_to_l3_validation_and_passivity() -> None:
    room = _sample_r03()
    spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10))
    res = validate_d1_field_engine(room, spk)
    assert res["all_d1_checks_passed"] is True
    assert res["l0_analytic"]["max_energy_balance_err"] <= 1e-12
    assert res["boundary_passivity"]["passivity_verified"] is True
    assert res["l1_vs_l2"]["l1_reciprocity_rel_err"] <= 1e-11
    assert res["l1_vs_l2"]["l1_vs_l2_mag_db_corr_50_300hz"] >= 0.70
    assert res["l3_panel_cavity"]["converged_lt_2pct"] is True
    # Finest 4.2 cm grid MUST satisfy >= 4 pts/lambda at 2000 Hz
    fine_2k = [r for r in res["grid_convergence_rows"] if r["grid_spacing_m"] == 0.042 and r["freq_hz"] == 2000.0]
    assert len(fine_2k) == 1 and fine_2k[0]["meets_4pts_per_lambda"] is True


def test_d2_coherence_table_exact_values() -> None:
    assert abs(ideal_coherence_for_target_db(10.0) - 0.90) < 1e-9
    assert abs(ideal_coherence_for_target_db(15.0) - 0.9683772233983162) < 1e-9
    assert abs(ideal_coherence_for_target_db(20.0) - 0.99) < 1e-9
    assert abs(ideal_coherence_for_target_db(25.0) - 0.9968377223398316) < 1e-9
    assert abs(ideal_coherence_for_target_db(30.0) - 0.999) < 1e-9


def test_d2_fundamental_limits_hierarchy_never_sums_db() -> None:
    """
    Verify exact physical inequalities:
      - Pure projection A0 >= Regularized Oracle >= SI-Constrained A1
      - Joint Noncausal A2 <= min(Pure Projection A0, Reference-Only Bound) (never summed!)
      - Exterior ref mics (x = -0.35 m) provide positive median acoustic preview!
    """
    room = _sample_r03()
    spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10))
    grids = build_spatial_point_sets(room, {
        "wall_margin_m": 0.35, "control_grid_xy": [4, 3], "control_heights_m": [1.05, 1.45],
        "validation_grid_xy": [10, 10], "validation_heights_m": [0.90, 1.20, 1.55],
    })
    bars = generate_m3_topology_positions(room, "boundary_frame_asym", 6)
    mon = np.array([[0.15, 0.5, 1.2], [0.15, 3.3, 1.2], [4.65, 1.9, 1.2], [2.4, 0.15, 1.2]])
    freqs = np.linspace(30.0, 1000.0, 48)
    scene = assemble_coupled_scene(
        room, bars, grids.validation_coords, mon, freqs, spk,
        n_refs=4, ref_standoff_m=0.35, max_order=6,
    )
    assert scene["passivity_verified"] is True
    lim = decompose_fundamental_limits(scene, spk, grids.validation_coords, bars)

    mod_row = next(r for r in lim["per_band_rows"] if r["band_hz"] == "80-250")
    assert mod_row["pure_projection_a0_db"] >= mod_row["reg_oracle_db"] - 1e-2
    assert mod_row["reg_oracle_db"] >= mod_row["si_constrained_a1_db"] - 1e-2
    # Joint A2 MUST NEVER exceed min(A0 projection, reference-only bound)!
    assert mod_row["joint_noncausal_a2_db"] <= mod_row["pure_projection_a0_db"] + 1e-2
    assert mod_row["joint_noncausal_a2_db"] <= mod_row["reference_only_bound_db"] + 1e-2
    # Exterior ref mics ahead of aperture MUST give positive median preview
    assert lim["preview_histogram"]["nearest_actuator_preview_ms"]["median"] > 0.0
