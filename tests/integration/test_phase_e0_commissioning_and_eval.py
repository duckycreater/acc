"""
test_phase_e0_commissioning_and_eval.py
Phase E0 (BUG-053 + End-to-End BUG-049..056 Integration) — Measurement-Based
Commissioning (`30-1000 Hz` SPE + RMT), Zero Truth RIR Scaling/d_ctrl Leaks, and
Preemptive Discrete-Event Adaptive Scheduler Execution.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.dsp.commissioning_e import (
    assert_no_truth_rir_leak,
    reconstruct_train_d_ctrl_hat,
    run_arch_commissioning_e,
)
from src.dsp.scheduler_e import run_discrete_event_scheduler_e
from src.dsp.streaming_field_e import FieldStreamingPlantE, design_controllers_e
from src.evaluation.contract_d1 import EvaluatorD1
from src.optimization.causal_bounds_e import build_coupled_scene_e
from src.dsp.virtual_sensing_spe_m5 import generate_physical_monitor_mics
from src.optimization.spatial_grids import build_spatial_point_sets
from src.physics.interface_models_d1.arch_bundle_e import build_arch_plant_bundle_e
from src.physics.modal_solver import RoomSpec


@pytest.mark.parametrize("arch_id", ["B_active_impedance", "F_coupled_cavity_impedance_screen"])
def test_e0_commissioning_rmt_no_truth_leak_and_scheduler_end_to_end(arch_id: str) -> None:
    room = RoomSpec(
        room_id="R01",
        name="Small Bedroom",
        dimensions_m=(3.0, 3.0, 2.6),
        rt60_s=0.35,
        primary_aperture_m=(0.05, 1.5, 1.3),
    )
    ap_size = (1.26, 1.69)
    grids = build_spatial_point_sets(room, {
        "wall_margin_m": 0.35,
        "control_grid_xy": [4, 3],
        "control_heights_m": [1.05, 1.45],
        "validation_grid_xy": [10, 10],
        "validation_heights_m": [0.90, 1.20, 1.55],
    })
    mons = generate_physical_monitor_mics(room, n_mics=8)

    bundle = build_arch_plant_bundle_e(
        room, arch_id, grids.control_coords, grids.validation_coords[::5], mons,
        aperture_size_m=ap_size, n_channels=16, max_order=3,
    )
    cal_scene = build_coupled_scene_e(bundle, duration_s=3.0, train_frac=0.5, seed=101)
    eval_scene = build_coupled_scene_e(bundle, duration_s=3.0, train_frac=0.5, seed=202)

    comm = run_arch_commissioning_e(
        bundle, cal_scene, n_cal_points=10, fs_hz=bundle.fs_hz, spe_probe_s_per_pt=1.2,
    )
    pub = comm["public_model"]

    # Must pass programmatic anti-truth-leak check
    leak = assert_no_truth_rir_leak(pub, bundle, selected_indices=comm["selected_indices"])
    assert leak["passed"] is True
    assert np.isfinite(comm["audit"]["rmt_heldout_nmse_30_1000_db"])

    # Per-channel safe probe voltages must stay bounded by channel ceiling
    f_mask = (bundle.freqs_rir >= 30.0) & (bundle.freqs_rir <= 1000.0)
    v_ceil_b = np.min(bundle.v_lim_pk_bf[:, f_mask], axis=1)
    assert np.all(comm["probe_v_rms_b"] <= 0.45 * v_ceil_b + 1e-12)

    # Reconstruct d_ctrl_hat strictly from measured wall monitor audio
    N_tr = int(eval_scene["N_tr"])
    d_ctrl_hat_tr = reconstruct_train_d_ctrl_hat(comm["rmt_estimator"], eval_scene["d_mon"][:, :N_tr])
    assert d_ctrl_hat_tr.shape == (comm["audit"]["n_cal_points"], N_tr)

    # Design controllers strictly from commissioned pub & RMT d_ctrl_hat_tr
    ctrls = design_controllers_e(
        eval_scene["x_ref"][:, :N_tr],
        d_ctrl_hat_tr,
        eval_scene["d_mon"][:, :N_tr],
        pub,
        bundle.channel_specs,
        fs_hz=bundle.fs_hz,
        L_w=48,
        L_fb=24,
        enforce_convergence=True,
        max_iter=1000,
    )
    assert all(s["converged_le_1e5"] for s in ctrls["solver_audits"].values())

    ev = EvaluatorD1(
        bundle.eval_coords,
        eval_scene["contract_arrays"]["q_weights"],
        eval_scene["d_eval"],
        room.dimensions_m,
    )
    plant = FieldStreamingPlantE(
        x_ref_prim=eval_scene["x_ref"],
        d_mon_prim=eval_scene["d_mon"],
        d_eval_off_B=eval_scene["d_eval"],
        g_mon_rir=bundle.g_mon_rir,
        g_eval_rir=bundle.g_eval_rir,
        f_ref_rir=bundle.f_ref_rir,
        channel_specs=bundle.channel_specs,
        d_eval_orig_A=eval_scene["d_eval_orig_A"],
        fs_hz=bundle.fs_hz,
        eval_start_sample=N_tr,
    )
    res = run_discrete_event_scheduler_e(
        plant=plant,
        controller=ctrls["fullband_balanced"],
        evaluator=ev,
        channel_specs=bundle.channel_specs,
        update_stride=256,
        bg_deadline_ms=60.0,
        use_rmt_virtual_target=True,
    )
    assert res["bg_jobs_launched"] >= 1
    assert res["bg_commits"] >= 1
    assert res["bg_rmt_steps"] >= 1
    assert res["within_si_bounds"] is True
    assert res["illegal_truth_accesses"] == 0
    assert res["metrics"]["passive_vs_active_separation_enforced"] is True
    assert abs(res["metrics"]["broadband"]["delta_LAeq_passive_db"]) > 0.0
