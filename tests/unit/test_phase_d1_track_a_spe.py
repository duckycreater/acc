"""
test_phase_d1_track_a_spe.py
Phase D.1 (Track A SPE Closure) Hard Unit Verification:
  Verifies on a realistic 6-bar sequential roving-mic room (1.5 cm jitter, 0.6 dB orientation,
  ±0.25 sample clock offset, 18 dB SNR, <= 3.5 s/pt probe, <= 4.0 min/room) that our realizable
  orthogonal Schroeder multisine + Bayesian RT60-prior SPE (`M3_multisine_bayesian_rir`) beats
  Phase D's white-noise baseline (`M0`) decisively and clears the unchanged `<= -15.0 dB` gate!
"""

from __future__ import annotations

import numpy as np

from src.dsp.causal_wiener_m4 import compute_ism_scene_rirs
from src.dsp.commissioning_d1 import run_sequential_commissioning_d1
from src.dsp.streaming_plant_c1 import compute_mon_scene_rirs
from src.dsp.virtual_sensing_spe_m5 import generate_physical_monitor_mics
from src.optimization.spatial_grids import build_spatial_point_sets
from src.optimization.topology_optimizer_m3 import generate_m3_topology_positions, generate_reference_mic_positions
from src.physics.modal_solver import RoomSpec
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml


def test_d1_track_a_spe_closure_beats_white_noise_and_clears_neg15db():
    room = RoomSpec(
        room_id="DEV_SPE_TEST",
        name="Track-A SPE Closure Unit Room",
        dimensions_m=(5.2, 3.9, 2.85),
        rt60_s=0.58,
        primary_aperture_m=(0.05, 1.95, 1.35),
    )
    spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4"))
    grids = build_spatial_point_sets(room, {
        "wall_margin_m": 0.35, "control_grid_xy": [4, 3], "control_heights_m": [1.05, 1.45],
        "validation_grid_xy": [10, 10], "validation_heights_m": [0.90, 1.20, 1.55],
    })
    bars = generate_m3_topology_positions(room, "boundary_frame_asym", 6)
    refs = generate_reference_mic_positions(room, n_refs=2)
    mons = generate_physical_monitor_mics(room, n_mics=8)

    sc = compute_ism_scene_rirs(room, bars, refs, grids.control_coords, grids.validation_coords, fs_sim=4000, max_order=6, rir_len_s=0.16, distributed_aperture=True)
    mon = compute_mon_scene_rirs(room, bars, mons, fs_sim=4000, max_order=6, rir_len_s=0.16)
    rng = np.random.default_rng(707)
    cal_audio = rng.standard_normal(4000 * 30)

    c0 = run_sequential_commissioning_d1(
        room, bars, grids.control_coords, sc, mon, spk, cal_audio,
        spe_method="M0_white_noise_baseline", n_cal_points=12, spe_probe_s_per_pt=3.5, ism_order=6,
    )
    c2 = run_sequential_commissioning_d1(
        room, bars, grids.control_coords, sc, mon, spk, cal_audio,
        spe_method="M2_schroeder_multisine_orth", n_cal_points=12, spe_probe_s_per_pt=3.1,
        cached_rmt_bundle=c0["rmt_cache_bundle"], ism_order=6,
    )
    c3 = run_sequential_commissioning_d1(
        room, bars, grids.control_coords, sc, mon, spk, cal_audio,
        spe_method="M3_multisine_bayesian_rir", n_cal_points=12, spe_probe_s_per_pt=3.1,
        cached_rmt_bundle=c0["rmt_cache_bundle"], ism_order=6,
    )

    spe_m0 = c0["audit"]["sequential_roving_spe_modal_db"]
    spe_m2 = c2["audit"]["sequential_roving_spe_modal_db"]
    spe_m3 = c3["audit"]["sequential_roving_spe_modal_db"]

    assert spe_m3 <= -15.0, f"M3 failed <= -15.0 dB SPE gate: M3={spe_m3}, M2={spe_m2}, M0={spe_m0}"
    assert spe_m3 < spe_m0 - 1.5, f"M3 did not substantially beat M0 baseline: M3={spe_m3} vs M0={spe_m0}"
    assert c3["audit"]["probe_s_per_pt"] <= 3.5
    assert c3["audit"]["total_commissioning_time_min"] <= 4.0
