"""Unit & scientific invariant tests for Phase E1 through E7."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from src.evaluation.phase_e7_benchmark import (
    NORTH_STAR_TARGETS_DB,
    SCREENING_GATES_DB,
    create_e7_freeze_manifest,
    verify_e7_freeze_integrity,
)
from src.optimization.phase_e1_limits import compute_independent_disturbance_floor_db
from src.optimization.phase_e4_pareto import _estimate_cost_and_complexity, _extract_pareto_front
from src.optimization.phase_e6_amplification import compute_frequency_activation_confidence_fir
from src.physics.modal_solver import RoomSpec
from src.physics.phase_e2_architectures import (
    ARCHITECTURE_MODEL_CARDS_E2,
    PRIMARY_8_FAMILIES_E2,
    build_arch_plant_bundle_e2,
)
from src.physics.phase_e3_multiphysics import verify_1d_analytical_impedance_reference
from src.dsp.virtual_sensing_spe_m5 import generate_physical_monitor_mics
from src.optimization.spatial_grids import build_spatial_point_sets


def test_e1_independent_disturbance_floor_exact() -> None:
    rng = np.random.default_rng(11)
    d_ext = rng.standard_normal((12, 4096))
    d_unobs = rng.standard_normal((12, 4096)) * 0.1  # -20 dB relative
    fl = compute_independent_disturbance_floor_db(d_ext, d_ext + d_unobs, fs_hz=4000)
    for b, val in fl.items():
        assert 17.0 <= val <= 23.0, f"Unexpected floor {val} dB in band {b}"


def test_e2_families_g_and_h_real_plants_and_model_cards() -> None:
    assert len(PRIMARY_8_FAMILIES_E2) >= 8
    assert set(ARCHITECTURE_MODEL_CARDS_E2.keys()) == set(PRIMARY_8_FAMILIES_E2)

    room = RoomSpec(room_id="R01", name="Test", dimensions_m=(3.2, 3.0, 2.6), rt60_s=0.4, primary_aperture_m=(0.05, 1.5, 1.3))
    grids = build_spatial_point_sets(room, {
        "wall_margin_m": 0.35, "control_grid_xy": [4, 3], "control_heights_m": [1.05, 1.45],
        "validation_grid_xy": [10, 10], "validation_heights_m": [0.90, 1.20, 1.55],
    })
    mons = generate_physical_monitor_mics(room, n_mics=8)

    for aid in ("G_hierarchical_local_global", "H_hybrid_impedance_interior_trim", "I_coplanar_huygens_metasurface"):
        b = build_arch_plant_bundle_e2(room, aid, grids.control_coords, grids.validation_coords[::5], mons, n_channels=16, max_order=2)
        drivers = {s.driver_id for s in b.channel_specs}
        assert drivers == {"dayton_nd65_4", "dayton_nd91_4"}
        assert len(b._c_mut_inv_blocks) >= 1
        assert not np.allclose(b.H_off_B_eval_f, b.H_orig_A_eval_f)

    with pytest.raises(ValueError):
        build_arch_plant_bundle_e2(room, "UNKNOWN_ARCH_E2", grids.control_coords, grids.validation_coords[::5], mons, n_channels=16, max_order=2)


def test_e3_1d_analytical_energy_conservation_and_second_order_fd() -> None:
    res = verify_1d_analytical_impedance_reference(np.linspace(30.0, 1000.0, 150))
    assert res["energy_conserved_le_1e12"] is True
    assert res["passive_verified"] is True
    assert res["1d_fd_second_order_verified"] is True
    assert res["1d_fd_empirical_order"] >= 1.85


def test_e4_pareto_and_realizability_tier_separation() -> None:
    _, _, t_real = _estimate_cost_and_complexity("G_hierarchical_local_global", 32, 8, 0.10)
    _, _, t_res = _estimate_cost_and_complexity("H_hybrid_impedance_interior_trim", 160, 16, 0.16)
    assert t_real == "MECHANICALLY_REALIZABLE"
    assert t_res == "RESEARCH_ONLY_UPPER_BOUND"
    front = _extract_pareto_front(
        [{"id": "a", "g": 5.0, "c": 100.0}, {"id": "b", "g": 4.0, "c": 120.0}, {"id": "c", "g": 8.0, "c": 200.0}],
        "g", "c",
    )
    assert [r["id"] for r in front] == ["a", "c"]


def test_e6_frequency_confidence_fir_is_causal_and_bounded() -> None:
    room = RoomSpec(room_id="R01", name="Test", dimensions_m=(4.0, 3.5, 2.7), rt60_s=0.45, primary_aperture_m=(0.05, 1.7, 1.3))
    grids = build_spatial_point_sets(room, {
        "wall_margin_m": 0.35, "control_grid_xy": [4, 3], "control_heights_m": [1.05, 1.45],
        "validation_grid_xy": [10, 10], "validation_heights_m": [0.90, 1.20, 1.55],
    })
    h, diag = compute_frequency_activation_confidence_fir(grids.control_coords, rmt_nmse_db=-16.0, roving_spe_db=-18.0)
    assert h.size == 65
    assert np.all(np.isfinite(h))
    assert 140.0 <= diag["f_cut_selected_hz"] <= 380.0


def test_e7_freeze_tamper_detection_and_gates_unchanged(tmp_path: Path) -> None:
    assert SCREENING_GATES_DB == {"30-80": 10.0, "80-250": 10.0, "250-500": 6.0, "500-1000": 3.0}
    assert NORTH_STAR_TARGETS_DB == {"30-80": 30.0, "80-250": 30.0, "250-500": 25.0, "500-1000": 20.0}
    repo_root = Path(__file__).resolve().parents[2]
    out = tmp_path / "e7_freeze_chk"
    create_e7_freeze_manifest(repo_root, out)
    chk_ok = verify_e7_freeze_integrity(repo_root, out / "phase_e_freeze_manifest.json")
    assert chk_ok["freeze_verified"] is True
    # Tamper shortlist -> MUST fail verification!
    (out / "e7_frozen_shortlist.json").write_text('{"tampered": true}', encoding="utf-8")
    chk_bad = verify_e7_freeze_integrity(repo_root, out / "phase_e_freeze_manifest.json")
    assert chk_bad["freeze_verified"] is False
