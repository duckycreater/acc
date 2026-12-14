"""
test_phase_d1_solver.py
Phase D.1 (D1.1) Hard Unit Verification for `ExactFilteredXOperator` and Balanced Multi-Band Solver:
  1. Adjoint identity <A w, z> == <w, A^T z> to <= 1e-12 & finite-difference gradient <= 1e-6.
  2. Matrix-free `precond_cg` and `exact_lsqr` match explicit `dense_qr` solution to <= 1e-6
     on a small exact finite-window MIMO fixture (closing BUG-042).
  3. Balanced multi-band offline objective recovers 30-80 Hz bass attenuation dramatically over
     legacy `alpha=0.94` pre-emphasis WITHOUT adding any real-time inference group delay (closing BUG-041).
  4. Strict causal prefix invariance of fitted FIR `W_fir` (mutating future x_ref changes past u by 0.0).
"""

from __future__ import annotations

import numpy as np
import scipy.signal as signal

from src.evaluation.contract_d1 import linear_mimo_apply
from src.optimization.field_solver_d1 import (
    ExactFilteredXOperator,
    SolverConvergenceError,
    build_offline_band_filters,
    evaluate_fir_on_eval_window,
    fit_causal_field_fir_d1,
)


def _make_small_mimo_fixture(seed: int = 2026) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    R, B, M_c = 2, 2, 3
    L_g, N_tr = 24, 320
    x_ref = rng.standard_normal((R, N_tr))
    g_rir = rng.standard_normal((M_c, B, L_g)) * np.exp(-np.arange(L_g) / 8.0)[None, None, :]
    W_true = rng.standard_normal((B, R, 12)) * 0.25
    u_true = linear_mimo_apply(x_ref, W_true)
    # Primary disturbance d = -G * u_true + small noise
    d_ctrl = -linear_mimo_apply(u_true, g_rir) + 0.02 * rng.standard_normal((M_c, N_tr))
    return x_ref, d_ctrl, g_rir


def test_d11_adjoint_and_finite_diff_gradient_exact():
    x_ref, d_ctrl, g_rir = _make_small_mimo_fixture(seed=101)
    names, filts, w = build_offline_band_filters(4000, objective_mode="balanced_multiband", fir_taps=33)
    op = ExactFilteredXOperator(
        x_ref, d_ctrl, g_rir, L_w=12,
        band_names=names, band_filters=filts, band_weights=w,
        burn=40, normalize_bands=True,
    )
    chk = op.verify_adjoint_and_gradient(lam=1e-2, mu=2e-3, seed=77)
    assert chk["adjoint_rel_err"] <= 1e-12, chk
    assert chk["fd_grad_rel_err"] <= 1e-6, chk
    assert chk["passed"]


def test_d11_matrix_free_matches_dense_qr_within_1e6():
    x_ref, d_ctrl, g_rir = _make_small_mimo_fixture(seed=202)
    res_qr = fit_causal_field_fir_d1(
        x_ref, d_ctrl, g_rir, fs_hz=4000, L_w=12,
        reg_rel=1e-3, smooth_rel=1e-4,
        objective_mode="balanced_multiband", solver_method="dense_qr", burn=40,
    )
    res_cg = fit_causal_field_fir_d1(
        x_ref, d_ctrl, g_rir, fs_hz=4000, L_w=12,
        reg_rel=1e-3, smooth_rel=1e-4,
        objective_mode="balanced_multiband", solver_method="precond_cg",
        tol=1e-9, max_iter=500, burn=40,
    )
    res_lsqr = fit_causal_field_fir_d1(
        x_ref, d_ctrl, g_rir, fs_hz=4000, L_w=12,
        reg_rel=1e-3, smooth_rel=1e-4,
        objective_mode="balanced_multiband", solver_method="exact_lsqr",
        tol=1e-9, max_iter=500, burn=40,
    )

    w_qr = res_qr["W_fir"]
    rel_err_cg = float(np.linalg.norm(res_cg["W_fir"] - w_qr) / max(np.linalg.norm(w_qr), 1e-30))
    rel_err_lsqr = float(np.linalg.norm(res_lsqr["W_fir"] - w_qr) / max(np.linalg.norm(w_qr), 1e-30))

    assert res_cg["solver_info"]["converged_le_1e5"]
    assert res_lsqr["solver_info"]["converged_le_1e5"]
    assert rel_err_cg <= 1e-6, f"precond_cg vs dense_qr err={rel_err_cg}"
    assert rel_err_lsqr <= 1e-6, f"exact_lsqr vs dense_qr err={rel_err_lsqr}"


def test_d11_balanced_objective_fixes_bug041_bass_suppression_with_zero_inference_delay():
    """
    Construct a broadband + strong-bass synthetic scene (like Phase D glass+traffic) with
    1.5 ms physical acoustic preview. Verify:
      - `legacy_preemph_094` starves 30-80 Hz cancellation
      - `balanced_multiband` lifts 30-80 Hz substantially while preserving 80-1000 Hz
      - Real-time inference `u = W * x_ref` is 100% strictly causal (zero prefix diff on future mutation).
    """
    fs = 4000
    rng = np.random.default_rng(303)
    N_tot = 6 * fs
    n_train = 4 * fs

    # White excitation colored with broadband + heavy low-frequency traffic tilt + high-freq floor
    s_raw = rng.standard_normal(N_tot)
    sos_low = signal.butter(2, [30.0 / 2000.0, 90.0 / 2000.0], btype="bandpass", output="sos")
    sos_mid = signal.butter(2, [90.0 / 2000.0, 950.0 / 2000.0], btype="bandpass", output="sos")
    # Notice: in Phase D, high-freq had energy after pre-emphasis while bass was crushed -35 dB
    s = 2.0 * signal.sosfilt(sos_low, s_raw) + 0.6 * signal.sosfilt(sos_mid, s_raw)
    x_ref = s[None, :] + 0.005 * rng.standard_normal((1, N_tot))

    # Secondary path g (delay 3 samples, decaying impulse) & primary path h (delay 10 samples -> +7 sample preview!)
    L_g = 48
    t_g = np.arange(L_g, dtype=np.float64)
    g_rir = np.zeros((2, 1, L_g), dtype=np.float64)
    g_rir[0, 0, 3:] = 0.8 * np.exp(-0.08 * t_g[:-3]) * np.cos(0.18 * t_g[:-3])
    g_rir[1, 0, 4:] = 0.7 * np.exp(-0.09 * t_g[:-4]) * np.cos(0.15 * t_g[:-4])

    h_prim = np.zeros((2, 1, L_g), dtype=np.float64)
    h_prim[0, 0, 10:] = 1.0 * np.exp(-0.07 * t_g[:-10]) * np.cos(0.12 * t_g[:-10])
    h_prim[1, 0, 11:] = 0.9 * np.exp(-0.075 * t_g[:-11]) * np.cos(0.11 * t_g[:-11])
    d_full = linear_mimo_apply(s[None, :], h_prim)

    fit_leg = fit_causal_field_fir_d1(
        x_ref[:, :n_train], d_full[:, :n_train], g_rir,
        fs_hz=fs, L_w=96, reg_rel=1e-2, smooth_rel=0.0,
        objective_mode="legacy_preemph_094", solver_method="legacy_toeplitz_cg_55",
    )
    fit_bal = fit_causal_field_fir_d1(
        x_ref[:, :n_train], d_full[:, :n_train], g_rir,
        fs_hz=fs, L_w=96, reg_rel=1e-3, smooth_rel=1e-4,
        objective_mode="balanced_multiband", solver_method="precond_cg",
    )

    ev_leg = evaluate_fir_on_eval_window(fit_leg["W_fir"], x_ref, d_full, g_rir, n_train=n_train, fs_hz=fs)
    ev_bal = evaluate_fir_on_eval_window(fit_bal["W_fir"], x_ref, d_full, g_rir, n_train=n_train, fs_hz=fs)

    dl_bass_leg = ev_leg["bands"]["30-80"]["delta_active_db"]
    dl_bass_bal = ev_bal["bands"]["30-80"]["delta_active_db"]
    assert dl_bass_bal > dl_bass_leg + 2.0, (
        f"Expected balanced_multiband to substantially lift 30-80 Hz over legacy pre-emphasis: "
        f"bal={dl_bass_bal:.2f} dB vs leg={dl_bass_leg:.2f} dB"
    )
    assert ev_bal["bands"]["80-250"]["delta_active_db"] > 6.0

    # Strict causal prefix invariance check on fitted W_fir
    cut = 1000
    u_a = linear_mimo_apply(x_ref[:, :2000], fit_bal["W_fir"])
    x_mut = x_ref[:, :2000].copy()
    x_mut[:, cut:] = x_mut[:, cut:] * -4.0 + 3.0
    u_b = linear_mimo_apply(x_mut, fit_bal["W_fir"])
    assert float(np.max(np.abs(u_a[:, :cut] - u_b[:, :cut]))) <= 1e-14


def test_d11_bug051_objective_j_decreases_ref_check_and_unconverged_raises():
    import pytest

    x_ref, d_ctrl, g_rir = _make_small_mimo_fixture(seed=404)
    res = fit_causal_field_fir_d1(
        x_ref, d_ctrl, g_rir, fs_hz=4000, L_w=12,
        reg_rel=1e-3, smooth_rel=1e-4,
        objective_mode="balanced_multiband", solver_method="precond_cg",
        tol=1e-7, max_iter=500, burn=40,
        enforce_convergence=True, verify_reference="auto",
    )
    info = res["solver_info"]
    assert info["converged_le_1e5"] is True
    assert info["convergence_status"] == "CONVERGED"
    assert info["objective_j_final"] <= info["objective_j_init"]
    assert info["objective_decreased"] is True
    assert info["reference_check"] is not None
    assert info["reference_check"]["passed"] is True
    # Confirm q_comb shortcut is gone: per-band training attenuations reported for all 4 bands
    assert set(res["train_band_atten_db"].keys()) == {"30-80", "80-250", "250-500", "500-1000"}

    # Forced non-convergence must raise SolverConvergenceError when enforce_convergence=True
    with pytest.raises(SolverConvergenceError):
        fit_causal_field_fir_d1(
            x_ref, d_ctrl, g_rir, fs_hz=4000, L_w=12,
            reg_rel=1e-5, smooth_rel=0.0,
            objective_mode="balanced_multiband", solver_method="precond_cg",
            tol=1e-9, max_iter=1, burn=40,
            enforce_convergence=True,
        )
