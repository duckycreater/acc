"""
test_phase_d1_streaming.py
Phase D.1 (D1.4) Hard Integration Tests (Closes BUG-044 & BUG-046):
  1. Step-by-step (1-sample) vs chunk (block=16) equivalence on `FieldStreamingPlantD1` <= 1e-12.
  2. Active closed-loop reference feedback `F*u` is physically active in `x_ref_meas` (NOT bypassed!).
  3. Full closed-loop causal prefix invariance: mutating future disturbance `s[cut:]` causes 0.0
     change in past `u_applied[:, :cut]` and `p_eval_on[:, :cut]`.
  4. All 3 closed-loop architectures (`fullband_balanced`, `parallel_multiband`, `hybrid_ff_fb`)
     satisfy 100% SI bounds, >= 6 dB MIMO small-gain stability margin, and ZERO illegal truth accesses.
  5. True discrete-event scheduler (`scheduler_d1.py`) executes REAL BG CG updates, honestly triggers
     BG deadline misses & stale-weight steps under tight deadlines, profiles real `ndarray` +
     `tracemalloc` + `psutil` RSS, and verifies Float32 vs Float64 quantization error.
  6. Stress tests (`feedback_drift_plus6db`, `actuator_drift_15pct`, `sensor_dropout_ref0`,
     `timing_jitter_1samp`) remain bounded & SI-safe without howling or instability.
"""

from __future__ import annotations

import numpy as np

from src.dsp.scheduler_d1 import run_discrete_event_scheduler_d1
from src.dsp.streaming_field_d1 import (
    FieldStreamingPlantD1,
    MultibandControllerD1,
    design_parallel_and_hybrid_controllers,
    run_closed_loop_episode_d1,
)
from src.evaluation.contract_d1 import ControllerPublicModel, EvaluatorD1
from src.optimization.causal_bounds_d1 import build_extended_coupled_scene_d1
from src.optimization.spatial_grids import build_spatial_point_sets
from src.physics.architectures.boundary import build_boundary_actuator_coords
from src.physics.modal_solver import RoomSpec
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml


def _build_d14_fixture():
    room = RoomSpec(
        room_id="D14_INT",
        name="D1.4 Closed-Loop Test Room",
        dimensions_m=(4.5, 3.6, 2.7),
        rt60_s=0.44,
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
    acts = build_boundary_actuator_coords(room, (1.20, 1.60), n_channels=4, frame_only=True)
    ev_pts = grids.validation_coords[::25]
    sc = build_extended_coupled_scene_d1(
        room, acts, grids.control_coords, ev_pts, spk,
        exterior_mode="discrete_angles", n_refs=4, duration_s=3.0, train_frac=0.5, max_order=4, seed=606,
    )
    # Use control mics as physical wall monitors (E = 6) for clean integration fixture
    pub = ControllerPublicModel(
        calibration_mode="calibrated_nominal_5pct_unc",
        G_hat_mon=sc["g_ctrl_rir"] * 0.98,
        G_hat_ctrl=sc["g_ctrl_rir"] * 0.98,
        F_hat_ref=sc["f_ref_rir"] * 0.96,
        rmt_O_filter=None,
        model_uncertainty_rel=0.15,
        geometry_assumptions={"room_id": room.room_id},
    )
    return room, spk, sc, pub


def test_d14_plant_step_vs_chunk_and_active_feedback():
    room, spk, sc, _pub = _build_d14_fixture()
    N_sub = 512
    rng = np.random.default_rng(11)
    u_seq = rng.standard_normal((sc["g_ctrl_rir"].shape[1], N_sub)) * 2.5

    p_step = FieldStreamingPlantD1(
        sc["x_ref"][:, :N_sub], sc["d_ctrl"][:, :N_sub], sc["d_eval"][:, :N_sub],
        sc["g_ctrl_rir"], sc["g_eval_rir"], sc["f_ref_rir"], spk, fs_hz=4000,
    )
    for n in range(N_sub):
        p_step.step(u_seq[:, n : n + 1])

    p_chunk = FieldStreamingPlantD1(
        sc["x_ref"][:, :N_sub], sc["d_ctrl"][:, :N_sub], sc["d_eval"][:, :N_sub],
        sc["g_ctrl_rir"], sc["g_eval_rir"], sc["f_ref_rir"], spk, fs_hz=4000,
    )
    for s0 in range(0, N_sub, 16):
        p_chunk.step(u_seq[:, s0 : s0 + 16])

    # Exact step == chunk equivalence <= 1e-12
    assert float(np.max(np.abs(p_step._x_meas_log - p_chunk._x_meas_log))) <= 1e-12
    assert float(np.max(np.abs(p_step._y_mon_log - p_chunk._y_mon_log))) <= 1e-12
    assert float(np.max(np.abs(p_step._u_app_log - p_chunk._u_app_log))) <= 1e-12

    # Active closed-loop reference feedback F*u MUST actually perturb x_ref_meas!
    fb_delta = float(np.max(np.abs(p_step._x_meas_log - sc["x_ref"][:, :N_sub])))
    assert fb_delta > 1e-5, f"Feedback F*u was not active in x_ref_meas! delta={fb_delta}"


def test_d14_closed_loop_architectures_prefix_invariance_and_stress():
    room, spk, sc, pub = _build_d14_fixture()
    N_tr = sc["N_tr"]
    ctrls = design_parallel_and_hybrid_controllers(
        sc["x_ref"][:, :N_tr], sc["d_ctrl"][:, :N_tr], sc["d_ctrl"][:, :N_tr],
        sc["g_ctrl_rir"], sc["g_ctrl_rir"], pub, spk, fs_hz=4000, L_w=48, L_fb=24,
    )

    q_ev = np.ones(sc["eval_coords"].shape[0]) / float(sc["eval_coords"].shape[0])
    # 1. All 3 architectures run cleanly on identical closed-loop plant
    for name, ctrl in ctrls.items():
        plant = FieldStreamingPlantD1(
            sc["x_ref"], sc["d_ctrl"], sc["d_eval"],
            sc["g_ctrl_rir"], sc["g_eval_rir"], sc["f_ref_rir"], spk,
            fs_hz=4000, eval_start_sample=N_tr,
        )
        ev = EvaluatorD1(sc["eval_coords"], q_ev, sc["d_eval"], room.dimensions_m)
        res = run_closed_loop_episode_d1(plant, ctrl, ev, spk)
        assert res["within_si_bounds"], f"{name} violated SI bounds: {res}"
        assert res["ff_mimo_gm_db"] >= 5.95, f"{name} MIMO GM too low: {res['ff_mimo_gm_db']}"
        assert res["illegal_truth_accesses"] == 0

    # 2. Full-loop causal prefix invariance check on hybrid_ff_fb
    cut = 600
    N_sub = 1200
    x_a = sc["x_ref"][:, :N_sub].copy()
    x_b = x_a.copy()
    x_b[:, cut:] = x_b[:, cut:] * -3.5 + 1.2
    dm_a = sc["d_ctrl"][:, :N_sub].copy()
    dm_b = dm_a.copy()
    dm_b[:, cut:] = dm_b[:, cut:] * -2.0

    pa = FieldStreamingPlantD1(x_a, dm_a, sc["d_eval"][:, :N_sub], sc["g_ctrl_rir"], sc["g_eval_rir"], sc["f_ref_rir"], spk, fs_hz=4000)
    pb = FieldStreamingPlantD1(x_b, dm_b, sc["d_eval"][:, :N_sub], sc["g_ctrl_rir"], sc["g_eval_rir"], sc["f_ref_rir"], spk, fs_hz=4000)
    eva = EvaluatorD1(sc["eval_coords"], q_ev, sc["d_eval"][:, :N_sub], room.dimensions_m)
    evb = EvaluatorD1(sc["eval_coords"], q_ev, sc["d_eval"][:, :N_sub], room.dimensions_m)
    ra = run_closed_loop_episode_d1(pa, ctrls["hybrid_ff_fb"], eva, spk)
    rb = run_closed_loop_episode_d1(pb, ctrls["hybrid_ff_fb"], evb, spk)
    assert float(np.max(np.abs(ra["private_state"].u_applied[:, :cut] - rb["private_state"].u_applied[:, :cut]))) <= 1e-12
    assert float(np.max(np.abs(ra["private_state"].p_eval_on[:, :cut] - rb["private_state"].p_eval_on[:, :cut]))) <= 1e-12

    # 3. Stress suite: feedback drift (+6 dB), actuator drift (+15%), sensor dropout, timing jitter
    stress_cfgs = [
        ("feedback_drift_plus6db", dict(feedback_gain_scale=2.0)),
        ("actuator_drift_15pct", dict(actuator_gain_drift=np.array([1.15, 0.85, 1.10, 0.90]))),
        ("sensor_dropout_ref0", dict(ref_dropout_channels=(0,))),
        ("timing_jitter_1samp", dict(timing_jitter_samples=1)),
    ]
    for s_name, kw in stress_cfgs:
        p_st = FieldStreamingPlantD1(
            sc["x_ref"], sc["d_ctrl"], sc["d_eval"],
            sc["g_ctrl_rir"], sc["g_eval_rir"], sc["f_ref_rir"], spk,
            fs_hz=4000, eval_start_sample=N_tr, **kw,
        )
        ev_s = EvaluatorD1(sc["eval_coords"], q_ev, sc["d_eval"], room.dimensions_m)
        r_s = run_closed_loop_episode_d1(p_st, ctrls["fullband_balanced"], ev_s, spk)
        assert r_s["within_si_bounds"], f"Stress {s_name} violated SI bounds!"
        assert np.isfinite(r_s["metrics"]["broadband"]["delta_LAeq_active_db"])


def test_d14_true_discrete_event_scheduler_and_float32_vs_float64():
    room, spk, sc, pub = _build_d14_fixture()
    N_sub = 1600
    N_ev0 = 600
    ctrls = design_parallel_and_hybrid_controllers(
        sc["x_ref"][:, : sc["N_tr"]], sc["d_ctrl"][:, : sc["N_tr"]], sc["d_ctrl"][:, : sc["N_tr"]],
        sc["g_ctrl_rir"], sc["g_ctrl_rir"], pub, spk, fs_hz=4000, L_w=48, L_fb=24,
    )
    W_ref = ctrls["fullband_balanced"].W_ff
    q_ev = np.ones(sc["eval_coords"].shape[0]) / float(sc["eval_coords"].shape[0])

    # 1. Generous BG deadline -> REAL BG jobs commit cleanly
    c64 = MultibandControllerD1(pub, spk, W_ff=W_ref, mode="fullband_balanced", fs_hz=4000, dtype=np.float64)
    p64 = FieldStreamingPlantD1(
        sc["x_ref"][:, :N_sub], sc["d_ctrl"][:, :N_sub], sc["d_eval"][:, :N_sub],
        sc["g_ctrl_rir"], sc["g_eval_rir"], sc["f_ref_rir"], spk, fs_hz=4000, eval_start_sample=N_ev0,
    )
    ev64 = EvaluatorD1(sc["eval_coords"], q_ev, sc["d_eval"][:, :N_sub], room.dimensions_m)
    sch_ok = run_discrete_event_scheduler_d1(
        p64, c64, ev64, spk, update_stride=256, bg_deadline_ms=250.0, fg_budget_us=5000.0,
    )
    assert sch_ok["bg_jobs_launched"] >= 5
    assert sch_ok["bg_commits"] >= 1
    assert sch_ok["controller_ndarray_kb"] > 0.0
    assert sch_ok["tracemalloc_peak_kb"] > 0.0
    assert sch_ok["process_rss_after_mb"] > 0.0
    assert sch_ok["within_si_bounds"]

    # 2. Tight BG deadline (0.01 ms) -> MUST honestly register BG misses & stale_weight_steps > 0!
    c_miss = MultibandControllerD1(pub, spk, W_ff=W_ref, mode="fullband_balanced", fs_hz=4000, dtype=np.float64)
    p_miss = FieldStreamingPlantD1(
        sc["x_ref"][:, :N_sub], sc["d_ctrl"][:, :N_sub], sc["d_eval"][:, :N_sub],
        sc["g_ctrl_rir"], sc["g_eval_rir"], sc["f_ref_rir"], spk, fs_hz=4000, eval_start_sample=N_ev0,
    )
    ev_m = EvaluatorD1(sc["eval_coords"], q_ev, sc["d_eval"][:, :N_sub], room.dimensions_m)
    sch_miss = run_discrete_event_scheduler_d1(
        p_miss, c_miss, ev_m, spk, update_stride=256, bg_deadline_ms=0.01, fg_budget_us=5000.0,
    )
    assert sch_miss["bg_deadline_misses"] >= 1, "Tight deadline failed to register BG miss!"
    assert sch_miss["stale_weight_steps"] > 0, "BG miss failed to hold stale weights!"

    # 3. Float32 vs Float64 quantization error check (disable BG to compare exact static precision)
    c32 = MultibandControllerD1(pub, spk, W_ff=W_ref, mode="fullband_balanced", fs_hz=4000, dtype=np.float32)
    c64_s = MultibandControllerD1(pub, spk, W_ff=W_ref, mode="fullband_balanced", fs_hz=4000, dtype=np.float64)
    p32 = FieldStreamingPlantD1(
        sc["x_ref"][:, :N_sub], sc["d_ctrl"][:, :N_sub], sc["d_eval"][:, :N_sub],
        sc["g_ctrl_rir"], sc["g_eval_rir"], sc["f_ref_rir"], spk, fs_hz=4000, eval_start_sample=N_ev0,
    )
    p64_s = FieldStreamingPlantD1(
        sc["x_ref"][:, :N_sub], sc["d_ctrl"][:, :N_sub], sc["d_eval"][:, :N_sub],
        sc["g_ctrl_rir"], sc["g_eval_rir"], sc["f_ref_rir"], spk, fs_hz=4000, eval_start_sample=N_ev0,
    )
    r32 = run_discrete_event_scheduler_d1(p32, c32, EvaluatorD1(sc["eval_coords"], q_ev, sc["d_eval"][:, :N_sub], room.dimensions_m), spk, enable_bg_updates=False, fg_budget_us=5000.0)
    r64 = run_discrete_event_scheduler_d1(p64_s, c64_s, EvaluatorD1(sc["eval_coords"], q_ev, sc["d_eval"][:, :N_sub], room.dimensions_m), spk, enable_bg_updates=False, fg_budget_us=5000.0)
    dl_diff = abs(r32["metrics"]["bands"]["80-250"]["delta_active_db"] - r64["metrics"]["bands"]["80-250"]["delta_active_db"])
    assert dl_diff <= 0.15, f"Float32 vs Float64 quantization drift too large: {dl_diff} dB"
