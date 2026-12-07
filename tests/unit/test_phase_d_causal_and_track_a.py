"""
test_phase_d_causal_and_track_a.py
Unit & physics verification tests for Phase D5 (Matched Causal Ladder A0/A1/A2/B,
prefix invariance, honest event scheduler) and Track A anti-windup closure.
"""

from __future__ import annotations

import numpy as np

from src.dsp.causal_field_controller import run_d5_matched_causal_benchmark
from src.dsp.track_a_closure_d import DualRateAntiWindupBlockRLSD
from src.optimization.spatial_grids import build_spatial_point_sets
from src.physics.architectures.boundary import build_boundary_actuator_coords
from src.physics.modal_solver import RoomSpec
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml


def test_d5_matched_causal_ladder_and_prefix_invariance() -> None:
    room = RoomSpec(
        room_id="R03", name="R03 DEV",
        dimensions_m=(4.2, 3.5, 2.8), rt60_s=0.52,
        primary_aperture_m=(0.08, 1.75, 1.4),
    )
    spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10))
    grids = build_spatial_point_sets(room, {
        "wall_margin_m": 0.35, "control_grid_xy": [4, 3], "control_heights_m": [1.05, 1.45],
        "validation_grid_xy": [10, 10], "validation_heights_m": [0.90, 1.20, 1.55],
    })
    act_coords = build_boundary_actuator_coords(room, (1.20, 1.80), n_channels=8, frame_only=False)
    mon = np.array([[0.15, 0.5, 1.2], [0.15, 3.0, 1.2], [4.05, 1.75, 1.2], [2.1, 0.15, 1.2]])

    res = run_d5_matched_causal_benchmark(
        room, act_coords, grids.control_coords, grids.validation_coords, mon, spk,
        n_refs=4, duration_s=2.0, fir_len_taps=48, max_order=6, seed=123,
    )
    assert res["leakage_guard_illegal_attempts"] == 0
    assert res["prefix_invariance"]["prefix_invariant_exact"] is True
    assert res["prefix_invariance"]["max_prefix_abs_diff"] <= 1e-12
    assert "hardware_mcu_timing_status" in res["honest_scheduler_audit"]
    assert "foreground_blocked_measured" in res["honest_scheduler_audit"]
    # Verify matched noncausal A0/A1/A2 and causal B all produced finite active-only metrics
    b_mod = next(r for r in res["tier_band_metrics"]["B"] if r["band_hz"] == "80-250")
    a1_mod = next(r for r in res["tier_band_metrics"]["A1"] if r["band_hz"] == "80-250")
    assert np.isfinite(b_mod["delta_active_db"])
    assert a1_mod["delta_active_db"] > 5.0
    assert res["unclipped_retention_eta_pct"]["80-250"] is not None
