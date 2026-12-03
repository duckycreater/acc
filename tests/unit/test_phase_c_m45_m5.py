"""Unit tests for M4.5 MIMO Nyquist feedback stabilizer and M5 virtual sensing, SPE, FxLMS gradient & fail-safe."""

from __future__ import annotations

import numpy as np
import scipy.signal as signal

from src.dsp.adaptive_global_m5 import (
    _numba_global_fxlms_core,
    compute_fxlms_step_gradient,
    profile_controller_mac_per_sec,
)
from src.dsp.feedback_stabilizer_m45 import (
    compute_mimo_nyquist_stability_margin,
    fit_feedback_stabilized_wiener_fir,
)
from src.dsp.virtual_sensing_spe_m5 import (
    calibrate_rmt_observation_filter,
    evaluate_rmt_heldout_nmse,
    run_physical_snr_online_spe,
)


def test_m45_mimo_small_gain_margin_enforced_strictly():
    rng = np.random.default_rng(123)
    fs = 4000
    N = 4000
    B, R, M_c, L_rir, L_w = 4, 2, 6, 32, 16
    x_ref = rng.standard_normal((R, N))
    G_ctrl = rng.standard_normal((M_c, B, L_rir)) * 0.1
    # Very strong feedback path designed to violate naive open-loop stability
    F_fb = rng.standard_normal((R, B, 24)) * 2.5
    d_ctrl = rng.standard_normal((M_c, N)) * 0.5

    fit = fit_feedback_stabilized_wiener_fir(
        x_ref, d_ctrl, G_ctrl, F_fb, fir_len=L_w,
        reg_lambda_grid=[1e-4, 1e-2, 1e-1, 1.0], fs_sim=fs, max_mimo_loop_gain=0.50,
    )
    stab = compute_mimo_nyquist_stability_margin(fit["W"], F_fb, fs)
    assert stab["small_gain_stable"] is True
    assert stab["peak_mimo_singular_value"] <= 0.501
    assert stab["mimo_gain_margin_db"] >= 5.99


def test_m5_fxlms_gradient_matches_finite_difference():
    rng = np.random.default_rng(99)
    W = rng.standard_normal((3, 2, 6)) * 0.3
    xf = rng.standard_normal((4, 3, 2, 6))
    d_n = rng.standard_normal(4)

    _, grad_ana = compute_fxlms_step_gradient(W, None, None, d_n, xf)
    eps = 1e-6
    grad_num = np.zeros_like(W)
    for idx in np.ndindex(W.shape):
        Wp = W.copy(); Wp[idx] += eps
        Wm = W.copy(); Wm[idx] -= eps
        lp, _ = compute_fxlms_step_gradient(Wp, None, None, d_n, xf)
        lm, _ = compute_fxlms_step_gradient(Wm, None, None, d_n, xf)
        grad_num[idx] = (lp - lm) / (2.0 * eps)

    assert np.allclose(grad_ana, grad_num, atol=1e-6, rtol=1e-5)


def test_m5_rmt_virtual_sensing_causal_reconstruction():
    rng = np.random.default_rng(2026)
    fs = 4000
    N_cal, N_ev = 4000, 2000
    src = rng.standard_normal(N_cal + N_ev)
    # 4 physical wall mics & 3 virtual living-zone mics driven by causal delayed filters
    h_phys = np.zeros((4, 16))
    for e in range(4):
        h_phys[e, e + 1] = 1.0
        h_phys[e, e + 4] = 0.4
    h_virt = np.zeros((3, 24))
    for v in range(3):
        h_virt[v, v + 5] = 0.8
        h_virt[v, v + 9] = -0.3

    d_phys = np.array([signal.lfilter(h_phys[e], [1.0], src) for e in range(4)])
    d_virt = np.array([signal.lfilter(h_virt[v], [1.0], src) for v in range(3)])

    cal = calibrate_rmt_observation_filter(
        d_phys[:, :N_cal], d_virt[:, :N_cal], filter_len=24, fs_sim=fs
    )
    ev = evaluate_rmt_heldout_nmse(
        cal["estimator"], d_phys[:, N_cal:], d_virt[:, N_cal:], fs_sim=fs
    )
    assert ev["heldout_global_nmse_db"] < -15.0


def test_m5_physical_snr_online_spe_and_drift_recovery():
    rng = np.random.default_rng(7)
    G_true = rng.standard_normal((4, 2, 64)) * np.exp(-np.arange(64) / 20.0)[None, None, :]
    res = run_physical_snr_online_spe(
        G_true, fs_sim=4000, duration_s=1.0, mic_output_snr_db=20.0, simulate_midrun_drift=True
    )
    assert res["final_rir_misalignment_db"] < -15.0
    assert res["drift_tracking_test"]["recovered"] is True


def test_m5_failsafe_watchdog_catches_divergence_without_nan():
    rng = np.random.default_rng(55)
    fs = 4000
    N = 6000
    R, M_v, B, L_g, L_w = 1, 2, 2, 16, 8
    x_ref = rng.standard_normal((R, N))
    d_virt = rng.standard_normal((M_v, N)) * 0.1
    G_true = np.zeros((M_v, B, L_g))
    G_true[:, :, 2] = 1.0
    # Deliberately INVERT sign of Filtered-X to provoke rapid unstable divergence!
    xf_wrong_sign = np.zeros((M_v, B, R, N))
    for v in range(M_v):
        for b in range(B):
            xf_wrong_sign[v, b, 0, 2:] = -x_ref[0, :-2]
    F_zero = np.zeros((R, B, 2))

    _, u_out, _, _, trig, trig_samp, code = _numba_global_fxlms_core(
        x_ref, d_virt, xf_wrong_sign, G_true, F_zero,
        L_w, 0.5, 0.0, 20.0, float(10.0 ** (3.0 / 10.0)), 3, 200,
    )
    assert trig == 1
    assert code in (1, 2, 3)
    assert trig_samp > 0
    assert np.all(np.isfinite(u_out))
    # After fail-safe triggers, output must be safely attenuated/muted
    assert np.max(np.abs(u_out[:, trig_samp + 10 :])) <= 5.0


def test_pbfdaf_mac_speedup_over_time_domain():
    prof64 = profile_controller_mac_per_sec(B=6, R=2, M_v=24, L_w=64, L_g=640, fs_sim=4000, blk_size=64)
    assert prof64["pbfdaf_speedup_factor"] > 5.0
    prof32 = profile_controller_mac_per_sec(B=6, R=2, M_v=24, L_w=64, L_g=640, fs_sim=4000, blk_size=32)
    assert prof32["pbfdaf_speedup_factor"] > 3.5
