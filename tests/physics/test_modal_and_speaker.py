"""Physics validation tests for Level 1 Modal Solver, Level 2 ISM, and Speaker Digital Twin V2."""

from __future__ import annotations

import math

import numpy as np

from src.evaluation.reproducibility import load_yaml_config
from src.physics.ism_engine import EnhancedISMEngine, compute_multipath_envelope_tl
from src.physics.modal_solver import AnalyticalModalSolver, room_spec_from_config
from src.physics.speaker_twin_v2 import (
    SpeakerDigitalTwinV2,
    load_driver_from_yaml,
    run_enclosure_volume_sweep,
)


def _get_r03():
    cfg = load_yaml_config("configs/rooms/benchmark_10_rooms.yaml")
    return room_spec_from_config("R03", cfg["rooms"]["R03"])


def test_analytical_room_modes_exact_r03():
    r03 = _get_r03()
    solver = AnalyticalModalSolver(r03, f_max_modes_hz=300.0)
    modes = solver.list_modes_in_band(30.0, 100.0)
    by_idx = {tuple(m["indices"]): m["freq_hz"] for m in modes}

    c = 343.0
    assert math.isclose(by_idx[(1, 0, 0)], c / (2.0 * 4.2), abs_tol=1e-2)
    assert math.isclose(by_idx[(0, 1, 0)], c / (2.0 * 3.5), abs_tol=1e-2)
    assert math.isclose(by_idx[(0, 0, 1)], c / (2.0 * 2.8), abs_tol=1e-2)


def test_modal_solver_reciprocity_and_superposition():
    r03 = _get_r03()
    solver = AnalyticalModalSolver(r03, f_max_modes_hz=350.0)
    freqs = np.array([60.0, 95.0, 140.0, 210.0])

    r_a = np.array([[0.35, 1.10, 0.90]])
    r_b = np.array([[3.40, 2.70, 1.55]])
    H_ab = solver.transfer_matrix(r_a, r_b, freqs)[:, 0, 0]
    H_ba = solver.transfer_matrix(r_b, r_a, freqs)[:, 0, 0]
    assert np.allclose(H_ab, H_ba, rtol=1e-12, atol=1e-12)

    # Linear superposition across 2 sources
    srcs = np.array([[0.25, 0.30, 0.70], [3.90, 3.20, 2.10]])
    recs = np.array([[2.10, 1.75, 1.20], [1.20, 2.50, 1.00]])
    H = solver.transfer_matrix(recs, srcs, freqs)  # (F, 2, 2)
    u1 = np.array([1.2 + 0.3j, 0.0])
    u2 = np.array([0.0, -0.7 + 0.5j])
    a, b = 2.3, -1.7
    p_comb = np.einsum("fmb,b->fm", H, a * u1 + b * u2)
    p_lin = a * np.einsum("fmb,b->fm", H, u1) + b * np.einsum("fmb,b->fm", H, u2)
    assert np.allclose(p_comb, p_lin, rtol=1e-12, atol=1e-12)


def test_ism_direct_path_delay_and_modal_cross_validation():
    r03 = _get_r03()
    ism = EnhancedISMEngine(r03, fs=48000, max_order=12, frac_delay_length=17)
    s_pos = np.array([0.20, 1.75, 1.40])
    r_pos = np.array([2.10, 1.75, 1.20])

    dcheck = ism.verify_direct_path_delay(s_pos, r_pos)
    assert abs(dcheck["delay_error_samples"]) <= 1.0

    xval = ism.cross_validate_with_modal(s_pos, r_pos, band_hz=(50.0, 250.0), ism_order=12)
    assert xval["log_mag_pearson_r"] >= 0.70

    trunc = ism.audit_rir_truncation(s_pos, r_pos, tap_lengths=[640, 4096, 16384])
    assert trunc["truncations"]["640"]["energy_lost_pct"] > trunc["truncations"]["16384"]["energy_lost_pct"]


def test_multipath_envelope_tl_gap_monotonicity():
    freqs = np.array([100.0, 250.0, 1000.0])
    tl_tight = compute_multipath_envelope_tl(freqs, gap_mm=0.5)["tl_composite_db"]
    tl_leaky = compute_multipath_envelope_tl(freqs, gap_mm=5.0)["tl_composite_db"]
    assert np.all(tl_tight > tl_leaky)


def test_speaker_digital_twin_v2_physics_and_volume_sweep():
    drv_small = load_driver_from_yaml("dayton_nd91_4", vb_liters=0.5)
    drv_large = load_driver_from_yaml("dayton_nd91_4", vb_liters=2.0)
    twin_small = SpeakerDigitalTwinV2(drv_small)
    twin_large = SpeakerDigitalTwinV2(drv_large)

    # Larger sealed enclosure MUST lower system resonance Fc and Qtc
    assert twin_small.Fc_hz > twin_large.Fc_hz
    assert twin_small.Qtc_nominal > twin_large.Qtc_nominal

    # Check exact analytical Fc formula
    alpha = drv_small.Vas_m3 / drv_small.Vb_m3
    assert math.isclose(twin_small.Fc_hz, drv_small.Fs_hz * math.sqrt(1.0 + alpha), rel_tol=1e-9)

    # Verify physical limits enforce Xmax, Vmax, Pmax strictly at every frequency
    freqs = np.linspace(40.0, 500.0, 50)
    lim = twin_large.compute_physical_limits(freqs)
    v_lim = lim["v_lim_peak_v"]
    x_at_lim = np.abs(lim["X_per_V_m_v"]) * v_lim
    p_at_lim = lim["real_power_per_v2"] * (v_lim ** 2)
    assert np.all(v_lim <= drv_large.Vmax_v * (1.0 + 1e-9))
    assert np.all(x_at_lim <= drv_large.Xmax_m * (1.0 + 1e-9))
    assert np.all(p_at_lim <= drv_large.Pmax_w * (1.0 + 1e-9))

    sweep = run_enclosure_volume_sweep("configs/speakers/drivers.yaml")
    assert set(sweep["drivers"].keys()) == {"v40_reference", "dayton_nd91_4", "tang_band_w3_1876s"}
    assert "1.1L" in sweep["drivers"]["dayton_nd91_4"]["volumes"]
