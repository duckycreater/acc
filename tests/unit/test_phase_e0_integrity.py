"""
test_phase_e0_integrity.py
Phase E0 (BUG-051 / BUG-052 / BUG-056) — Split Isolation Guard, Full SHA-256 & Freeze
Integrity, `NOT_TESTED` Gate Semantics, and `B0 <= A2` Causal Ladder Enforcement.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.dsp.predictive_field_d1 import benchmark_all_5_predictive_families
from src.dsp.virtual_sensing_spe_m5 import generate_physical_monitor_mics
from src.evaluation.reproducibility import REPO_ROOT, load_yaml_config
from src.evaluation.split_audit import (
    FreezeIntegrityError,
    SplitAccessGuard,
    SplitIsolationError,
    compute_full_freeze_manifest,
    evaluate_i3_reserve_isolation,
    verify_freeze_manifest,
)
from src.optimization.causal_bounds_e import build_coupled_scene_e, run_matched_causal_ladder_e
from src.optimization.spatial_grids import build_spatial_point_sets
from src.physics.interface_models_d1.arch_bundle_e import build_arch_plant_bundle_e
from src.physics.modal_solver import RoomSpec


def test_split_access_guard_blocks_sealed_and_final_in_dev(tmp_path: Path) -> None:
    assert evaluate_i3_reserve_isolation(None) == "NOT_TESTED"
    assert evaluate_i3_reserve_isolation({"executed": False}) == "NOT_TESTED"

    log_file = tmp_path / "split_audit.json"
    with SplitAccessGuard(integrity_mode="development", log_path=log_file) as guard:
        guard.assert_room_authorized("R01")
        guard.assert_room_authorized("R07")

        # Sealed reserve & final-test IDs must be rejected
        for bad_id in ("Y01", "Y12", "YA01", "YA06", "FINAL_TEST", "RESERVE", "X01", "XA01"):
            with pytest.raises(SplitIsolationError):
                guard.assert_room_authorized(bad_id)

        # Direct open() or load_yaml_config() on phase_d1_splits.yaml must be blocked
        with pytest.raises(SplitIsolationError):
            with (REPO_ROOT / "configs" / "rooms" / "phase_d1_splits.yaml").open("r", encoding="utf-8") as fh:
                fh.read(16)
        with pytest.raises(SplitIsolationError):
            load_yaml_config("configs/rooms/phase_d1_splits.yaml")

        # Whitelisted loader returns ONLY dev and val in development mode
        splits = guard.load_authorized_splits("configs/rooms/phase_d1_splits.yaml")
        assert set(splits.keys()) >= {"dev", "val"}
        assert "final_d1" not in splits
        assert "final_track_a" not in splits
        assert splits["disjointness_verified"] is True

    rep_fail = guard.to_audit_dict()
    assert rep_fail["unauthorized_count"] > 0
    assert evaluate_i3_reserve_isolation(rep_fail) == "FAIL"

    # Clean guard passes I3
    with SplitAccessGuard(integrity_mode="development") as clean_guard:
        clean_guard.assert_room_authorized("R01")
        clean_splits = clean_guard.load_authorized_splits("configs/rooms/phase_d1_splits.yaml")
        assert clean_splits["disjointness_verified"] is True
    assert evaluate_i3_reserve_isolation(clean_guard.to_audit_dict()) == "PASS"


def test_freeze_manifest_full_hashes_and_dirty_rejection(tmp_path: Path) -> None:
    manifest = compute_full_freeze_manifest(
        shortlist_path="configs/benchmarks/phase_e_gates.yaml",
        eval_window={"train_frac": 0.5, "fs_hz": 4000},
        repo_root=REPO_ROOT,
    )
    assert len(manifest["config_sha256"]) >= 7
    assert len(manifest["dataset_sha256"]) >= 6
    assert all(v != "MISSING" for v in manifest["config_sha256"].values())
    assert all(v != "MISSING" for v in manifest["dataset_sha256"].values())
    assert all(v != "unknown" for v in manifest["git_tree_sha"].values())

    # Rejects git_dirty_at_freeze=True when allow_dirty=False
    bad_m = dict(manifest)
    bad_m["git_dirty_at_freeze"] = True
    bad_path = tmp_path / "frozen_bad.json"
    bad_path.write_text(json.dumps(bad_m), encoding="utf-8")
    with pytest.raises(FreezeIntegrityError):
        verify_freeze_manifest(bad_path, allow_dirty=False, repo_root=REPO_ROOT)

    # Rejects tampered config hash even when allow_dirty=True
    tampered = dict(manifest)
    tampered["git_dirty_at_freeze"] = False
    tampered["config_sha256"] = dict(manifest["config_sha256"])
    first_cfg = next(iter(tampered["config_sha256"]))
    tampered["config_sha256"][first_cfg] = "0" * 64
    tampered_path = tmp_path / "frozen_tampered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(FreezeIntegrityError):
        verify_freeze_manifest(tampered_path, allow_dirty=True, repo_root=REPO_ROOT)

    # Passes when clean hashes match and allow_dirty=True (clean-tree check bypassed only for dirty dev tree)
    clean_m = dict(manifest)
    clean_m["git_dirty_at_freeze"] = False
    clean_path = tmp_path / "frozen_clean.json"
    clean_path.write_text(json.dumps(clean_m), encoding="utf-8")
    res = verify_freeze_manifest(clean_path, allow_dirty=True, repo_root=REPO_ROOT)
    assert res["verified"] is True


def test_causal_bounds_e_enforces_b0_le_a2_and_p0_prefix_is_real() -> None:
    room = RoomSpec(
        room_id="R01",
        name="Small Bedroom",
        dimensions_m=(3.0, 3.0, 2.6),
        rt60_s=0.35,
        primary_aperture_m=(0.05, 1.5, 1.3),
    )
    grids = build_spatial_point_sets(room, {
        "wall_margin_m": 0.35,
        "control_grid_xy": [4, 3],
        "control_heights_m": [1.05, 1.45],
        "validation_grid_xy": [10, 10],
        "validation_heights_m": [0.90, 1.20, 1.55],
    })
    mons = generate_physical_monitor_mics(room, n_mics=8)
    bundle = build_arch_plant_bundle_e(
        room, "B_active_impedance", grids.control_coords, grids.validation_coords[::5], mons,
        aperture_size_m=(1.26, 1.69), n_channels=16, max_order=3,
    )
    scene = build_coupled_scene_e(bundle, duration_s=4.0, train_frac=0.5, seed=42)
    ladder = run_matched_causal_ladder_e(
        scene, fir_len_taps=64, enforce_convergence=True, enforce_a2_monotonicity=True,
    )
    assert ladder["b0_solver_converged"] is True
    assert ladder["a2_ncl_solver_converged"] is True
    assert ladder["b1_prefix_invariant_exact"] is True
    assert ladder["ladder_monotonicity_status"] in ("PASS", "FAIL")
    # If any B0 > A2 violation exists on baseline, status MUST be FAIL (never masked!)
    has_b0_a2_violation = any(
        "A2_noncausal_fir" in v or "A2_model_oracle" in v
        for v in ladder["monotonicity_violations"]
    )
    if has_b0_a2_violation:
        assert ladder["ladder_monotonicity_valid"] is False
        assert ladder["ladder_monotonicity_status"] == "FAIL"

    # Verify P0_wiener_baseline prefix check in predictive_field_d1 actually runs (not hardcoded)
    rng = np.random.default_rng(7)
    N_tot = 1200
    x_ref = rng.standard_normal((2, N_tot))
    g_rir = 0.3 * rng.standard_normal((3, 2, 16))
    d_ctrl = -0.2 * rng.standard_normal((3, N_tot))
    d_eval = d_ctrl.copy()
    pred_out = benchmark_all_5_predictive_families(
        x_ref, d_ctrl, d_eval, g_rir, g_rir,
        n_train=600, fs_hz=4000, horizon_steps=2, fir_len_taps=16,
        ref_coords=np.zeros((2, 3)), eval_coords=np.zeros((3, 3)), room_dims=(3.0, 3.0, 2.6),
        tcn_epochs=1,
    )
    p0_row = next(r for r in pred_out["rows"] if r["family"] == "P0_wiener_baseline")
    assert p0_row["prefix_invariant"] is True
    assert isinstance(p0_row["max_prefix_abs_diff"], float)
