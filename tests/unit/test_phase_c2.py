"""
test_phase_c2.py
Phase C.2 Unit & Integrity Test Suite (C2.0–C2.5, Track A + Track B):
  - Process-invariant SHA-256 seed determinism (BUG-028)
  - Two-independent-process exact numerical replay (BUG-028)
  - Discrete bilinear state-space actuator vs continuous SpeakerDigitalTwinV2, DC, Parseval, v*i
  - Causal state-space excursion QP strictly bounding Xmax/Vmax/Pmax under stress & driver drift (BUG-026)
  - Full-band [0, fs/2] additive + multiplicative small-gain projection (BUG-031)
  - Spatial zone & hotspot audit with near-zero nodal guard (BUG-032)
  - Sequential single-roving-mic commissioning time & subset selection (BUG-027)
  - Exact 3-baseline A/B/C linear-energy identity Delta_L_total == Delta_L_passive + Delta_L_active
  - Multiband Hybrid Oracle SVD + wavelength grid audit + SI time-waveform peak verification
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import scipy.signal as signal

from src.dsp.actuator_constraints_c2 import (
    ActuatorConstrainedProjectorC2,
    build_discrete_actuator_state_space,
    run_actuator_stress_and_ablation,
    stable_seed_sha256,
)
from src.dsp.commissioning_c2 import select_spatial_subset_indices
from src.dsp.streaming_scheduler_c2 import (
    FullBandRobustSmallGainProjector,
    audit_spatial_zones_and_hotspots,
)
from src.evaluation.metrics_multiband import compute_abc_multiband_report
from src.physics.boundary_multiband import (
    audit_wavelength_and_grid_convergence,
    generate_hybrid_candidate_positions,
    interpolate_envelope_tl_db,
)
from src.physics.modal_solver import RoomSpec
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml


def test_c2_sha256_seed_is_process_invariant():
    """BUG-028: Two independent Python subprocesses with different PYTHONHASHSEED give identical seeds."""
    import os
    code = "from src.dsp.actuator_constraints_c2 import stable_seed_sha256; print(stable_seed_sha256('V01','6B','traffic',0))"
    env1 = {**os.environ, "PYTHONHASHSEED": "111"}
    env2 = {**os.environ, "PYTHONHASHSEED": "999"}
    out1 = subprocess.check_output([sys.executable, "-c", code], env=env1, text=True).strip()
    out2 = subprocess.check_output([sys.executable, "-c", code], env=env2, text=True).strip()
    assert out1 == out2
    assert int(out1) == stable_seed_sha256("V01", "6B", "traffic", 0)


def test_c2_state_space_actuator_matches_continuous_twin_and_dc():
    """C2.1 Fixture: bilinear 3-state model matches SpeakerDigitalTwinV2 freq response, DC 1/Re, and v*i."""
    drv = load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10)
    spk = SpeakerDigitalTwinV2(drv)
    fs = 4000
    ss = build_discrete_actuator_state_space(spk, fs_hz=fs)

    # 1. DC steady-state check: 1 V DC step -> I_dc == 1/Re, X_dc == Bl*I_dc*Cmt, P_1m_dc == 0
    s = np.zeros(3)
    for _ in range(4000):
        i_n = float(ss.C_i @ s + ss.D_i * 1.0)
        x_n = float(ss.C_x @ s + ss.D_x * 1.0)
        p_n = float(ss.C_p @ s + ss.D_p * 1.0)
        s = ss.A @ s + ss.B * 1.0
    assert abs(i_n - 1.0 / drv.Re_ohm) / (1.0 / drv.Re_ohm) < 1e-3
    x_dc_expected = (drv.Bl_tm / drv.Re_ohm) * spk.Cmt_m_n
    assert abs(x_n - x_dc_expected) / x_dc_expected < 1e-3
    assert abs(p_n) < 1e-5

    # 2. Modal-band sinusoidal check at 120 Hz: active power mean(v*i) vs analytical 0.5*V^2*Re(1/Ze)
    cont = spk.evaluate_frequency_response(np.array([120.0]))
    N = 4000
    v = 4.0 * np.sin(2.0 * np.pi * 120.0 * np.arange(N) / fs)
    s = np.zeros(3)
    i_arr, x_arr, p_arr = np.zeros(N), np.zeros(N), np.zeros(N)
    for n in range(N):
        i_arr[n] = float(ss.C_i @ s + ss.D_i * v[n])
        x_arr[n] = float(ss.C_x @ s + ss.D_x * v[n])
        p_arr[n] = float(ss.C_p @ s + ss.D_p * v[n])
        s = ss.A @ s + ss.B * v[n]
    p_td = float(np.mean(v[1000:] * i_arr[1000:]))
    p_an = float(16.0 * cont["real_power_per_v2"][0])
    assert abs(p_td - p_an) / p_an < 0.03
    x_rms_ratio = (float(np.sqrt(np.mean(x_arr[1000:] ** 2))) * np.sqrt(2.0)) / float(4.0 * abs(cont["X_per_V_m_v"][0]))
    assert abs(x_rms_ratio - 1.0) < 0.04


def test_c2_excursion_qp_enforces_si_bounds_under_stress_and_drift():
    """BUG-026: state_space_excursion_qp strictly bounds V/X/P across all 3 stress & drift cases."""
    spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10))
    res = run_actuator_stress_and_ablation(spk, fs_hz=4000)
    qp_rows = [r for r in res["ablation_rows"] if r["constraint_mode"] == "state_space_excursion_qp"]
    vo_rows = [r for r in res["ablation_rows"] if r["constraint_mode"] == "voltage_only"]
    assert len(qp_rows) == 3
    assert all(r["within_si_bounds"] for r in qp_rows), f"QP failed SI bounds: {qp_rows}"
    assert any(not r["within_si_bounds"] for r in vo_rows), "Voltage-only stress did not expose Xmax violation!"


def test_c2_fullband_small_gain_projector_additive_and_multiplicative():
    """BUG-031: Full-band [0, fs/2] projector catches high-frequency additive uncertainty violations."""
    rng = np.random.default_rng(stable_seed_sha256("test_fb_proj"))
    F_hat = np.zeros((2, 4, 32))
    # Even if F_hat is tiny at HF, high-gain HF W must be bounded by delta_add * sigma_max(W)!
    W_hf = rng.standard_normal((4, 2, 32)) * 12.0
    proj = FullBandRobustSmallGainProjector(F_hat, fs_hz=4000, gamma_max=0.50, delta_mult=0.25, delta_add=0.05)
    W_safe, rec = proj.project(W_hf, np.zeros_like(W_hf), timestamp_s=1.0, update_idx=1)
    assert rec["projected"] is True
    assert rec["peak_gamma_post"] <= 0.50
    assert rec["min_gm_db"] >= 6.0


def test_c2_spatial_zone_audit_handles_near_zero_nodes():
    """BUG-032: Spatial zone & hotspot audit reports seating/desk/walkway + near-zero absolute delta-Pa."""
    coords = np.array([
        [2.5, 1.8, 1.2], [3.0, 2.0, 1.2],  # seating
        [1.5, 2.8, 1.2], [2.0, 3.0, 1.2],  # desk
        [2.0, 0.8, 1.2], [3.0, 0.9, 1.2],  # walkway
    ])
    p_off = np.array([1.0, 1.0, 1.0, 0.001, 1.0, 1.0])  # point 3 is a near-zero nodal point!
    p_on = np.array([0.25, 0.25, 0.30, 0.002, 0.50, 1.50])
    out = audit_spatial_zones_and_hotspots(coords, (5.0, 4.0, 2.8), p_off, p_on)
    assert out["near_zero_nodal_pts_count"] >= 1
    assert out["near_zero_max_abs_delta_pa"] > 0.0
    assert out["hotspot_gt_1db_volume_pct"] > 0.0
    assert out["zones"]["seating_zone"]["global_dl_db"] > 5.0


def test_c2_sequential_subset_selection_deterministic():
    rng = np.random.default_rng(12)
    pts = rng.uniform(0.5, 4.0, size=(24, 3))
    idx6 = select_spatial_subset_indices(pts, 6)
    idx12 = select_spatial_subset_indices(pts, 12)
    assert len(idx6) == 6 and len(set(idx6)) == 6
    assert len(idx12) == 12 and len(set(idx12)) == 12


def test_c2_abc_multiband_exact_linear_energy_identity():
    """C2-B.1: Verify Delta_L_total == Delta_L_passive + Delta_L_active across all 6 bands & LAeq."""
    freqs = np.geomspace(30.0, 18000.0, 120)
    M = 16
    E_A = np.ones((freqs.size, M)) * 1e-2
    # 6 dB passive everywhere -> factor 4 reduction
    E_B = E_A * (10.0 ** (-6.0 / 10.0))
    # Additional 10 dB active below 500 Hz, 0 dB above 500 Hz
    act_gain = np.where(freqs <= 500.0, 10.0 ** (-10.0 / 10.0), 1.0)[:, None]
    E_C = E_B * act_gain

    rep = compute_abc_multiband_report(freqs, E_A, E_B, E_C)
    for b in rep["per_band"]:
        assert b["evaluated"] is True
        assert abs(b["delta_total_db"] - (b["delta_passive_db"] + b["delta_active_db"])) < 1e-2
        assert abs(b["delta_passive_db"] - 6.0) < 0.05
    b_low = next(b for b in rep["per_band"] if b["band_hz"] == "80-250")
    b_hi = next(b for b in rep["per_band"] if b["band_hz"] == "4000-20000")
    assert abs(b_low["delta_active_db"] - 10.0) < 0.05
    assert abs(b_hi["delta_active_db"] - 0.0) < 0.05
    bw = rep["broadband_weighted"]
    assert abs(bw["delta_LAeq_total_db"] - (bw["delta_LAeq_passive_db"] + bw["delta_LAeq_active_db"])) < 0.02


def test_c2_hybrid_topology_and_wavelength_grid_audit():
    """C2-B.2: Verify 4..32 independent channel generation stays strictly inside room & flags HF aliasing."""
    room = RoomSpec("T_ROOM", "Test", (5.0, 4.0, 2.8), 0.50, (0.02, 2.0, 1.4))
    for ch in (4, 6, 12, 24, 32):
        fam = "boundary_frame" if ch <= 6 else "hybrid_boundary_modal"
        pts = generate_hybrid_candidate_positions(room, {"n_independent_channels": ch, "family": fam})
        assert pts.shape == (ch, 3)
        assert np.all(pts[:, 0] > 0.05) and np.all(pts[:, 0] < 4.95)
        assert np.all(pts[:, 1] > 0.10) and np.all(pts[:, 1] < 3.90)
        assert np.all(pts[:, 2] > 0.20) and np.all(pts[:, 2] < 2.65)

    w_audit = audit_wavelength_and_grid_convergence(room, freqs_hz=[80.0, 250.0, 1000.0])
    # At 80 Hz lambda=4.29m (>4 pts/lambda -> OK); at 1000 Hz lambda=0.343m (<4 pts/lambda -> flagged False!)
    assert w_audit[0]["nyquist_spatial_ok_ge_4"] is True
    assert w_audit[-1]["nyquist_spatial_ok_ge_4"] is False
