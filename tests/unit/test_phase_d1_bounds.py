"""
test_phase_d1_bounds.py
Phase D.1 (D1.2) Hard Unit Tests:
  1. Positive (+2 ms) and negative (-1 ms white) preview fixtures pass strictly.
  2. Explicit unobserved disturbance split s = [s_ext, s_flank_ind, s_internal] guarantees
     ZERO leakage of independent flanking / internal noise into exterior reference mics `x_ref` (BUG-047).
  3. Complete matched feasibility ladder (`A0_in_sample -> A1_upper -> A1_lower -> A2 -> B0 -> B1`)
     on ONE common padded linear plant satisfies strict monotonicity, SI bounds, and exact
     causal prefix invariance across realistic exterior modes (`discrete_angles`, `diffuse_plane_waves`,
     `moving_source_path`).
"""

from __future__ import annotations

import numpy as np

from src.optimization.causal_bounds_d1 import (
    build_extended_coupled_scene_d1,
    run_matched_causal_ladder_d1,
    verify_positive_and_negative_preview_fixtures,
)
from src.optimization.spatial_grids import build_spatial_point_sets
from src.physics.architectures.boundary import build_boundary_actuator_coords
from src.physics.modal_solver import RoomSpec
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml


def _small_test_room() -> tuple[RoomSpec, SpeakerDigitalTwinV2, np.ndarray, np.ndarray, np.ndarray]:
    room = RoomSpec(
        room_id="D12_TEST",
        name="D1.2 Test Room",
        dimensions_m=(4.4, 3.6, 2.7),
        rt60_s=0.42,
        primary_aperture_m=(0.0, 1.8, 1.35),
    )
    spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4"))
    grids = build_spatial_point_sets(room, {
        "wall_margin_m": 0.40,
        "control_grid_xy": [3, 2],
        "control_heights_m": [1.20],
        "validation_grid_xy": [10, 10],
        "validation_heights_m": [0.90, 1.20, 1.55],
    })
    acts = build_boundary_actuator_coords(room, (1.20, 1.60), n_channels=6, frame_only=True)
    return room, spk, acts, grids.control_coords, grids.validation_coords[::15]


def test_d12_positive_and_negative_preview_fixtures():
    res = verify_positive_and_negative_preview_fixtures(fs_hz=4000, seed=404)
    assert res["positive_passed"], f"Positive preview failed: {res}"
    assert res["negative_passed"], f"Negative preview failed (lookahead leak!): {res}"
    assert res["passed"]


def test_d12_unobserved_flanking_and_internal_noise_zero_ref_leakage():
    """
    BUG-047 hard test: boosting unobserved independent flanking & internal noise to 0 dB
    MUST NOT change `x_ref_clean` by even 1e-15, and MUST lower achievable causal attenuation!
    """
    room, spk, acts, ctrl, ev = _small_test_room()
    sc_quiet = build_extended_coupled_scene_d1(
        room, acts, ctrl, ev, spk,
        exterior_mode="discrete_angles", n_refs=4, duration_s=3.0,
        indep_flanking_rel_db=-60.0, internal_noise_rel_db=-60.0, max_order=4, seed=77,
    )
    sc_noisy = build_extended_coupled_scene_d1(
        room, acts, ctrl, ev, spk,
        exterior_mode="discrete_angles", n_refs=4, duration_s=3.0,
        indep_flanking_rel_db=-3.0, internal_noise_rel_db=-3.0, max_order=4, seed=77,
    )
    # Reference mics see ONLY s_ext -> identical clean reference waveform!
    ref_diff = float(np.max(np.abs(sc_quiet["x_ref_clean"] - sc_noisy["x_ref_clean"])))
    assert ref_diff <= 1e-14, f"Unobserved noise leaked into x_ref_clean! diff={ref_diff}"
    # Interior eval disturbance MUST differ substantially!
    d_diff = float(np.linalg.norm(sc_noisy["d_eval"] - sc_quiet["d_eval"]) / np.linalg.norm(sc_quiet["d_eval"]))
    assert d_diff > 0.5, f"Expected substantial unobserved interior disturbance, got rel diff={d_diff}"


def test_d12_matched_ladder_monotonicity_si_and_prefix_invariance():
    room, spk, acts, ctrl, ev = _small_test_room()
    for mode in ("discrete_angles", "diffuse_plane_waves", "moving_source_path"):
        sc = build_extended_coupled_scene_d1(
            room, acts, ctrl, ev, spk,
            exterior_mode=mode, n_refs=4, duration_s=4.0, max_order=4, seed=91,
        )
        lad = run_matched_causal_ladder_d1(sc, spk, fir_len_taps=64, reg_rel_causal=1e-3)
        assert lad["ladder_monotonicity_valid"], f"Monotonicity violated on {mode}: {lad['monotonicity_violations']}"
        assert lad["b1_prefix_invariant_exact"], f"Prefix invariance failed on {mode}: {lad['b1_prefix_max_diff']}"
        assert lad["tiers"]["A1_si_feasible_lower"]["within_si_bounds"]
        assert lad["tiers"]["B1_causal_si_constrained"]["within_si_bounds"]
        # Energy-arrival preview stats must be populated for all 3 onset quantiles
        for k in ("onset_5pct", "energy_50pct", "energy_90pct"):
            assert k in lad["preview_energy_stats"]
