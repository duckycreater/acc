"""
test_phase_e0_arch_plants.py
Phase E0 (BUG-049 / BUG-050) — Architecture-Specific Physical Plants, Device Twins,
Heterogeneous Per-Channel Actuator Constraints, and Zero Silent Fallback Verification.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.dsp.actuator_constraints_e import (
    HeterogeneousActuatorProjectorE,
    check_channel_si_bounds,
    simulate_channel_states_e,
)
from src.dsp.streaming_field_e import FieldStreamingPlantE, MultibandControllerE
from src.evaluation.contract_d1 import ControllerPublicModel, linear_mimo_apply
from src.dsp.virtual_sensing_spe_m5 import generate_physical_monitor_mics
from src.optimization.spatial_grids import build_spatial_point_sets
from src.physics.interface_models_d1.arch_bundle_e import (
    SUPPORTED_ARCH_IDS,
    build_arch_plant_bundle_e,
)
from src.physics.modal_solver import RoomSpec
from src.run_pipeline_phase_d1 import _build_arch_actuators


def _make_dev_room_and_grids():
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
    return room, ap_size, grids.control_coords, grids.validation_coords[::5], mons


def test_all_seven_architectures_distinct_bundles_and_passive_off_separation() -> None:
    room, ap_size, ctrl_c, eval_c, mon_c = _make_dev_room_and_grids()
    bundles = {
        aid: build_arch_plant_bundle_e(
            room, aid, ctrl_c, eval_c, mon_c, aperture_size_m=ap_size, n_channels=16, max_order=3,
        )
        for aid in SUPPORTED_ARCH_IDS
    }

    # Passive OFF vs original A separation: A/E/AE == 0 dB, B/C/D/F != 0 dB
    for aid in ("A_active_boundary", "E_volumetric_mimo", "AE_coupled_boundary_volumetric"):
        b = bundles[aid]
        assert np.allclose(b.H_off_B_eval_f, b.H_orig_A_eval_f, atol=1e-12)

    for aid in ("B_active_impedance", "C_structural_asac", "D_active_cavity", "F_coupled_cavity_impedance_screen"):
        b = bundles[aid]
        rel_diff = float(
            np.linalg.norm(b.H_off_B_eval_f - b.H_orig_A_eval_f)
            / max(np.linalg.norm(b.H_orig_A_eval_f), 1e-30)
        )
        f_mid = (b.freqs_rir >= 250.0) & (b.freqs_rir <= 1000.0)
        e_orig_mid = float(np.mean(np.abs(b.H_orig_A_eval_f[:, :, f_mid]) ** 2))
        e_off_mid = float(np.mean(np.abs(b.H_off_B_eval_f[:, :, f_mid]) ** 2))
        diff_mid_db = 10.0 * np.log10(e_off_mid / e_orig_mid)
        assert rel_diff > 1e-3 and diff_mid_db < -0.25, (
            f"Expected non-trivial passive OFF separation for {aid}, got rel_diff={rel_diff:.4f}, mid={diff_mid_db:.4f} dB"
        )

    # Family C structural exciter must propagate unverified Xmax status
    assert bundles["C_structural_asac"].si_feasibility_status == "NOT_VERIFIED_XMAX_MISSING_IN_DATASHEET"
    assert all(not s.xmax_verified for s in bundles["C_structural_asac"].channel_specs)


def test_family_b_routes_to_nd65_no_nd91_fallback() -> None:
    room, ap_size, ctrl_c, eval_c, mon_c = _make_dev_room_and_grids()
    b_bundle = build_arch_plant_bundle_e(
        room, "B_active_impedance", ctrl_c, eval_c, mon_c, aperture_size_m=ap_size, n_channels=16, max_order=3,
    )
    assert b_bundle.frame_only_aperture is False
    assert len(b_bundle._c_mut_inv_blocks) == 1
    assert all(s.driver_id == "dayton_nd65_4" for s in b_bundle.channel_specs)
    assert all(s.device_class == "impedance_cell" for s in b_bundle.channel_specs)
    assert all(abs(s.headroom_scale - 0.85) < 1e-12 for s in b_bundle.channel_specs)
    assert float(np.max(b_bundle.v_lim_pk_bf)) <= 0.85 * 11.0 + 1e-6


def test_unknown_and_unimplemented_arch_raises_value_error() -> None:
    room, ap_size, ctrl_c, eval_c, mon_c = _make_dev_room_and_grids()
    for bad in ("UNKNOWN_ARCH", "G_hierarchical_local_global"):
        with pytest.raises(ValueError):
            build_arch_plant_bundle_e(
                room, bad, ctrl_c, eval_c, mon_c, aperture_size_m=ap_size, n_channels=16, max_order=2,
            )
        with pytest.raises(ValueError):
            _build_arch_actuators(room, ap_size, bad, n_channels=16)

    # B/C/D must have explicit non-fallback behavior in _build_arch_actuators
    coords_a = _build_arch_actuators(room, ap_size, "A_active_boundary", n_channels=16)
    coords_b = _build_arch_actuators(room, ap_size, "B_active_impedance", n_channels=16)
    coords_c = _build_arch_actuators(room, ap_size, "C_structural_asac", n_channels=16)
    coords_d = _build_arch_actuators(room, ap_size, "D_active_cavity", n_channels=16)
    assert np.allclose(coords_b, coords_a)
    assert coords_c.shape == (16, 3) and coords_d.shape == (16, 3)


def test_heterogeneous_projector_and_streaming_step_chunk_and_prefix_invariance() -> None:
    room, ap_size, ctrl_c, eval_c, mon_c = _make_dev_room_and_grids()
    f_bundle = build_arch_plant_bundle_e(
        room, "F_coupled_cavity_impedance_screen", ctrl_c, eval_c, mon_c,
        aperture_size_m=ap_size, n_channels=16, max_order=3,
    )
    specs = f_bundle.channel_specs
    drivers = {s.driver_id for s in specs}
    assert drivers == {"dayton_nd91_4", "dayton_nd65_4"}

    # Verify heterogeneous limits: ND65-4 channels clipped to <= 0.85*11.0*0.96, while ND91-4 > 11 V allowed
    proj = HeterogeneousActuatorProjectorE(specs, fs_hz=f_bundle.fs_hz, mode="state_space_excursion_qp")
    N = 128
    t = np.arange(N) / float(f_bundle.fs_hz)
    v_drive = np.broadcast_to((14.0 * np.sin(2.0 * np.pi * 120.0 * t))[None, :], (16, N)).copy()
    v_out = proj.project_block(v_drive)
    _i, x_arr, p_arr = simulate_channel_states_e(v_out, specs)
    si = check_channel_si_bounds(v_out, x_arr, p_arr, specs)
    assert si["within_si_bounds"] is True
    for ch in si["per_channel"]:
        if ch["driver_id"] == "dayton_nd65_4":
            assert ch["v_peak_v"] <= 0.85 * 11.0 * 1.025
        else:
            assert ch["v_peak_v"] > 10.0

    # Step-by-step vs chunk equivalence & causal prefix invariance on FieldStreamingPlantE + MultibandControllerE
    rng = np.random.default_rng(11)
    R = f_bundle.ref_coords_ext.shape[0]
    E = f_bundle.mon_coords.shape[0]
    M_e = f_bundle.eval_coords.shape[0]
    x_prim = 0.2 * rng.standard_normal((R, N))
    d_mon = 0.2 * rng.standard_normal((E, N))
    d_eval_b = 0.2 * rng.standard_normal((M_e, N))
    d_eval_a = 1.05 * d_eval_b

    pub = ControllerPublicModel(
        calibration_mode="commissioned_e0_test",
        G_hat_mon=f_bundle.g_mon_rir * 0.99 + 1e-5,
        G_hat_ctrl=f_bundle.g_ctrl_rir * 0.99 + 1e-5,
        F_hat_ref=f_bundle.f_ref_rir * 0.99 + 1e-5,
        rmt_O_filter=np.zeros((ctrl_c.shape[0], E, 16)),
        model_uncertainty_rel=0.15,
        geometry_assumptions={"room_id": room.room_id, "arch_id": "F_coupled_cavity_impedance_screen"},
    )
    W_ff = 0.05 * rng.standard_normal((16, R, 16))

    # Sample-by-sample vs block plant step equivalence
    pl_step = FieldStreamingPlantE(
        x_prim, d_mon, d_eval_b, f_bundle.g_mon_rir, f_bundle.g_eval_rir, f_bundle.f_ref_rir,
        specs, d_eval_orig_A=d_eval_a, fs_hz=f_bundle.fs_hz,
    )
    pl_blk = FieldStreamingPlantE(
        x_prim, d_mon, d_eval_b, f_bundle.g_mon_rir, f_bundle.g_eval_rir, f_bundle.f_ref_rir,
        specs, d_eval_orig_A=d_eval_a, fs_hz=f_bundle.fs_hz,
    )
    u_cmds = 2.0 * rng.standard_normal((16, N))
    for k in range(N):
        pl_step.step(u_cmds[:, k : k + 1])
    pl_blk.step(u_cmds)
    ps_s = pl_step.export_private_state()
    ps_b = pl_blk.export_private_state()
    assert float(np.max(np.abs(ps_s.p_eval_on - ps_b.p_eval_on))) <= 1e-12
    assert float(np.max(np.abs(ps_s.x_cone_m - ps_b.x_cone_m))) <= 1e-12

    # Causal prefix invariance of closed-loop controller + plant
    cut = 64
    x_mut = x_prim.copy()
    x_mut[:, cut:] = x_mut[:, cut:] * -5.0 + 3.0
    pl_1 = FieldStreamingPlantE(
        x_prim, d_mon, d_eval_b, f_bundle.g_mon_rir, f_bundle.g_eval_rir, f_bundle.f_ref_rir,
        specs, d_eval_orig_A=d_eval_a, fs_hz=f_bundle.fs_hz,
    )
    pl_2 = FieldStreamingPlantE(
        x_mut, d_mon, d_eval_b, f_bundle.g_mon_rir, f_bundle.g_eval_rir, f_bundle.f_ref_rir,
        specs, d_eval_orig_A=d_eval_a, fs_hz=f_bundle.fs_hz,
    )
    c1 = MultibandControllerE(pub, specs, W_ff=W_ff, fs_hz=f_bundle.fs_hz)
    c2 = MultibandControllerE(pub, specs, W_ff=W_ff, fs_hz=f_bundle.fs_hz)
    for _ in range(N):
        fr1 = pl_1.step(c1.compute_sample_command(pl_1.peek_current_ref(1))[:, None])
        c1.observe_applied_frame(fr1)
        fr2 = pl_2.step(c2.compute_sample_command(pl_2.peek_current_ref(1))[:, None])
        c2.observe_applied_frame(fr2)
    assert float(np.max(np.abs(pl_1._u_app_log[:, :cut] - pl_2._u_app_log[:, :cut]))) <= 1e-12
