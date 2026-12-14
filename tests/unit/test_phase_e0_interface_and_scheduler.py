"""
test_phase_e0_interface_and_scheduler.py
Phase E0 (BUG-055 / BUG-054) — Validated FEM/FD Interface-to-Room Contract,
E3 Protocol Hooks, and Preemptive Discrete-Event Scheduler Contention/RMT Tests.
"""

from __future__ import annotations

import numpy as np

from src.dsp.scheduler_e import run_discrete_event_scheduler_e
from src.dsp.streaming_field_e import FieldStreamingPlantE, MultibandControllerE
from src.evaluation.contract_d1 import ControllerPublicModel, EvaluatorD1
from src.dsp.virtual_sensing_spe_m5 import generate_physical_monitor_mics
from src.optimization.spatial_grids import build_spatial_point_sets
from src.physics.interface_contract_e import (
    Helmholtz2DFDInterfaceAdapter,
    Helmholtz2DFEMInterfaceAdapter,
    InterfaceOperatorContract,
    InterfaceSolverProtocol,
    cross_verify_interface_contracts_e,
)
from src.physics.interface_models_d1.arch_bundle_e import build_arch_plant_bundle_e
from src.physics.modal_solver import RoomSpec


def test_interface_contract_fem_vs_fd_agreement_reciprocity_passivity_and_sensitivity() -> None:
    room = RoomSpec(
        room_id="R03",
        name="V4.0 Baseline Room",
        dimensions_m=(4.2, 3.5, 2.8),
        rt60_s=0.52,
        primary_aperture_m=(0.08, 1.75, 1.40),
    )
    res = cross_verify_interface_contracts_e(room, aperture_size_m=(1.20, 1.80), h_target_m=0.06)
    assert res["flux_reduction_diff_db"] <= 0.5, res
    assert res["t_if_mean_diff_db"] <= 0.5, res
    assert res["fem_passivity_verified"] is True
    assert res["fd_passivity_verified"] is True
    assert res["fem_reciprocity_rel_err"] <= 1e-10
    assert res["fd_reciprocity_rel_err"] <= 1e-10
    assert res["sensitivity_vs_base_rel_diff"] > 1e-3
    assert res["sensitivity_vs_2x_beta_rel_diff"] > 1e-3
    assert res["passed"] is True


def test_interface_contract_coupled_bundle_e3_protocol_and_causality() -> None:
    room = RoomSpec(
        room_id="R03",
        name="V4.0 Baseline Room",
        dimensions_m=(4.2, 3.5, 2.8),
        rt60_s=0.52,
        primary_aperture_m=(0.08, 1.75, 1.40),
    )
    fem = Helmholtz2DFEMInterfaceAdapter(4.2, 3.5, beta_wall=0.02, h_target_m=0.08)
    fd = Helmholtz2DFDInterfaceAdapter(4.2, 3.5, beta_wall=0.02, h_target_m=0.08)
    assert isinstance(fem, InterfaceSolverProtocol)
    assert isinstance(fd, InterfaceSolverProtocol)

    grids = build_spatial_point_sets(room, {
        "wall_margin_m": 0.35,
        "control_grid_xy": [4, 3],
        "control_heights_m": [1.05, 1.45],
        "validation_grid_xy": [10, 10],
        "validation_heights_m": [0.90, 1.20, 1.55],
    })
    mons = generate_physical_monitor_mics(room, n_mics=8)
    eval_c = grids.validation_coords[::5]

    iface = InterfaceOperatorContract(room, aperture_size_m=(1.20, 1.80), solver_backend=fem, n_anchors=8)
    b_uncoupled = build_arch_plant_bundle_e(
        room, "B_active_impedance", grids.control_coords, eval_c, mons,
        aperture_size_m=(1.20, 1.80), n_channels=16, max_order=3, interface_operator=None,
    )
    b_coupled = build_arch_plant_bundle_e(
        room, "B_active_impedance", grids.control_coords, eval_c, mons,
        aperture_size_m=(1.20, 1.80), n_channels=16, max_order=3, interface_operator=iface,
    )
    assert b_coupled.interface_audit is not None
    assert b_coupled.interface_audit["passivity_verified"] is True
    rel_diff = float(
        np.linalg.norm(b_coupled.h_ext_eval_off_B_rir - b_uncoupled.h_ext_eval_off_B_rir)
        / max(np.linalg.norm(b_uncoupled.h_ext_eval_off_B_rir), 1e-30)
    )
    assert rel_diff > 1e-3

    # Pre-arrival RIR causality check
    dist = np.linalg.norm(eval_c[:, None, :] - b_coupled.ap_pts_int[None, :, :], axis=2)
    t_direct = max(0, int(np.floor((float(np.min(dist)) / 343.0) * b_coupled.fs_hz)) - 3)
    if t_direct > 0:
        pre_e = float(np.sum(b_coupled.h_ext_eval_off_B_rir[:, :, :t_direct] ** 2))
        tot_e = max(float(np.sum(b_coupled.h_ext_eval_off_B_rir ** 2)), 1e-30)
        assert (pre_e / tot_e) <= 1e-6


def test_scheduler_e_preemption_bg_blocks_fg_and_overlap_guard() -> None:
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
        room, "B_active_impedance", grids.control_coords, grids.validation_coords[::10], mons,
        aperture_size_m=(1.26, 1.69), n_channels=16, max_order=2,
    )

    rng = np.random.default_rng(19)
    N = 1024
    R = bundle.ref_coords_ext.shape[0]
    E = bundle.mon_coords.shape[0]
    M_c = bundle.ctrl_coords.shape[0]
    M_e = bundle.eval_coords.shape[0]
    x_prim = 0.25 * rng.standard_normal((R, N))
    d_mon = 0.25 * rng.standard_normal((E, N))
    d_eval_b = 0.25 * rng.standard_normal((M_e, N))
    d_eval_a = 1.05 * d_eval_b

    rmt_O = 0.1 * rng.standard_normal((M_c, E, 16))
    pub = ControllerPublicModel(
        calibration_mode="commissioned_e0_test",
        G_hat_mon=bundle.g_mon_rir,
        G_hat_ctrl=bundle.g_ctrl_rir,
        F_hat_ref=bundle.f_ref_rir,
        rmt_O_filter=rmt_O,
        model_uncertainty_rel=0.15,
        geometry_assumptions={"room_id": room.room_id, "arch_id": "B_active_impedance"},
    )
    W_init = 0.02 * rng.standard_normal((16, R, 24))
    q_w = np.ones(M_e) / float(M_e)

    def _make_pl_ev_ctrl():
        ev = EvaluatorD1(bundle.eval_coords, q_w, d_eval_b, room.dimensions_m)
        pl = FieldStreamingPlantE(
            x_prim, d_mon, d_eval_b, bundle.g_mon_rir, bundle.g_eval_rir, bundle.f_ref_rir,
            bundle.channel_specs, d_eval_orig_A=d_eval_a, fs_hz=bundle.fs_hz, eval_start_sample=256,
        )
        ct = MultibandControllerE(pub, bundle.channel_specs, W_ff=W_init.copy(), fs_hz=bundle.fs_hz)
        return pl, ct, ev

    # 1. Nominal run with RMT BG updates
    pl1, ct1, ev1 = _make_pl_ev_ctrl()
    r_nom = run_discrete_event_scheduler_e(
        pl1, ct1, ev1, update_stride=256, bg_deadline_ms=80.0, use_rmt_virtual_target=True,
    )
    assert r_nom["bg_jobs_launched"] >= 3
    assert r_nom["bg_commits"] >= 1
    assert r_nom["bg_rmt_steps"] == r_nom["bg_jobs_launched"]
    assert r_nom["within_si_bounds"] is True
    assert r_nom["illegal_truth_accesses"] == 0

    # 2. Tight BG deadline miss -> stale_weight_steps > 0
    pl2, ct2, ev2 = _make_pl_ev_ctrl()
    r_miss = run_discrete_event_scheduler_e(
        pl2, ct2, ev2, update_stride=128, bg_deadline_ms=0.05, simulate_cpu_load_factor=1.5,
    )
    assert r_miss["bg_deadline_misses"] > 0
    assert r_miss["stale_weight_steps"] > 0

    # 3. BG critical section blocks FG -> fg_overruns > 0 & foreground_blocked_measured == True
    pl3, ct3, ev3 = _make_pl_ev_ctrl()
    r_blk = run_discrete_event_scheduler_e(
        pl3, ct3, ev3, update_stride=128, bg_deadline_ms=80.0, bg_critical_section_us=450.0,
    )
    assert r_blk["fg_overruns"] > 0
    assert r_blk["fg_blocked_by_bg_events"] > 0
    assert r_blk["foreground_blocked_measured"] is True

    # 4. Single-CPU BG overlap guard + FG preempts BG dilation
    pl4, ct4, ev4 = _make_pl_ev_ctrl()
    r_ovl = run_discrete_event_scheduler_e(
        pl4, ct4, ev4, update_stride=64, bg_deadline_ms=500.0,
        simulate_cpu_load_factor=25.0, allow_overlapping_bg=False, model_fg_preempts_bg=True,
    )
    assert r_ovl["bg_overlaps_skipped"] > 0
    assert r_ovl["bg_wall_max_ms"] >= r_ovl["bg_cpu_max_ms"]
