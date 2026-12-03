"""Unit, causality, Parseval, fractional-delay, and observability tests for Phase B (M3 & M4)."""

from __future__ import annotations

import math

import numpy as np

from src.dsp.causal_wiener_m4 import (
    CausalMultichannelFIR,
    _accumulate_exact_gram_fft,
    compute_oracle_retention_eta,
    fit_causal_wiener_fir,
)
from src.dsp.fractional_delay import CausalFractionalDelay
from src.evaluation.unit_power_audit import verify_parseval_and_si_power_chain


def test_rt01_parseval_and_si_power_chain_exact():
    audit = verify_parseval_and_si_power_chain("dayton_nd91_4", vb_liters=1.10)
    assert audit["status"] == "PASS"
    assert audit["max_relative_error"] < 1e-10


def test_thiran_causal_fractional_delay_magnitude_phase_and_streaming():
    freqs = np.linspace(50.0, 250.0, 40)
    for delay_us in (12.0, 100.0, 500.0, 1000.0, 5000.0):
        fd = CausalFractionalDelay(delay_us, fs=4000)
        resp = fd.verify_frequency_response(freqs)
        # All-pass magnitude MUST be flat unity to < 1e-4 dB
        assert resp["max_mag_err_db"] < 1e-4
        # Phase accuracy across 50-250 Hz @ 4 kHz must be tightly matched (< 0.5 deg)
        assert resp["max_phase_err_deg"] < 0.5

        # Streaming block equivalence vs full-buffer `apply`
        rng = np.random.default_rng(101)
        x = rng.standard_normal(512)
        y_full = fd.apply(x)
        fd.reset()
        y_blk = np.concatenate([fd.apply_block(x[i : i + 64]) for i in range(0, 512, 64)])
        assert np.allclose(y_full, y_blk, atol=1e-12, rtol=1e-12)


def test_causal_fir_prefix_invariance_impulse_onset_and_streaming():
    rng = np.random.default_rng(2026)
    B, R, L = 4, 2, 32
    W = rng.standard_normal((B, R, L)) * 0.2
    fir = CausalMultichannelFIR(W)

    # 1. Prefix invariance: future changes after n0 MUST NOT affect outputs at n <= n0
    N, n0 = 300, 150
    x1 = rng.standard_normal((R, N))
    x2 = x1.copy()
    x2[:, n0 + 1 :] += 1000.0 * rng.standard_normal((R, N - n0 - 1))
    u1 = fir.process(x1)
    u2 = fir.process(x2)
    assert np.allclose(u1[:, : n0 + 1], u2[:, : n0 + 1], atol=1e-13, rtol=1e-13)

    # 2. Impulse onset: impulse at n=50 -> strictly zero for n < 50
    imp = np.zeros((R, 120))
    imp[0, 50] = 1.0
    u_imp = fir.process(imp)
    assert np.all(u_imp[:, :50] == 0.0)
    assert np.allclose(u_imp[:, 50 : 50 + L], W[:, 0, :], atol=1e-14)

    # 3. Block-streaming equivalence
    fir.reset()
    u_stream = np.concatenate([fir.process_block(x1[:, i : i + 25]) for i in range(0, N, 25)], axis=1)
    assert np.allclose(u1, u_stream, atol=1e-12, rtol=1e-12)


def test_causal_wiener_fir_recovers_known_causal_plant():
    # Known synthetic causal system: d[n] = - (g * (w_true * x))[n] -> solver must achieve >25 dB!
    rng = np.random.default_rng(7)
    fs = 4000
    N = 6000
    x = rng.standard_normal((1, N))
    # Simple delayed secondary path g = delta[n - 3]
    G_eff = np.zeros((1, 1, 16))
    G_eff[0, 0, 3] = 1.0
    # True causal disturbance delayed by 8 samples (> 3 samples -> 100% causally cancellable!)
    d = np.zeros((1, N))
    d[0, 8:] = 0.8 * x[0, :-8]

    fit = fit_causal_wiener_fir(
        x, d, G_eff, fir_len=16, reg_lambda_grid=[1e-6, 1e-4, 1e-2], fs_sim=fs, band_hz=(80.0, 250.0)
    )
    W = fit["W"]
    fir = CausalMultichannelFIR(W)
    u = fir.process(x)
    sec = np.zeros(N)
    sec[3:] = u[0, :-3]
    res = d[0] + sec
    # Band-limited residual attenuation must be high (> 20 dB)
    import scipy.signal as signal
    sos = signal.butter(4, [80.0 / (fs / 2.0), 250.0 / (fs / 2.0)], btype="bandpass", output="sos")
    d_bp = signal.sosfilt(sos, d[0])[1000:]
    r_bp = signal.sosfilt(sos, res)[1000:]
    atten = 10.0 * math.log10(np.mean(d_bp ** 2) / max(np.mean(r_bp ** 2), 1e-24))
    assert atten > 20.0


def test_oracle_retention_eta_exact_and_unclipped_negative():
    # If Tier B == Tier A -> eta == 1.0
    assert math.isclose(compute_oracle_retention_eta(6.0, 6.0), 1.0, rel_tol=1e-9)
    # If Tier B == 0 dB -> eta == 0.0
    assert math.isclose(compute_oracle_retention_eta(0.0, 6.0), 0.0, abs_tol=1e-12)
    # If Tier B amplifies (-3 dB), eta MUST remain negative (never clipped to 0!)
    assert compute_oracle_retention_eta(-3.0, 6.0) < 0.0
    # If Tier A <= 0 dB, eta is undefined (None)
    assert compute_oracle_retention_eta(1.0, 0.0) is None


def test_fft_exact_gram_matches_naive_xtx_to_machine_precision():
    from numpy.lib.stride_tricks import sliding_window_view

    rng = np.random.default_rng(314)
    S, N, L = 6, 400, 16
    t0, t1 = 40, 360
    y = rng.standard_normal((S, N))
    d = rng.standard_normal(N)

    # Naive X^T X and X^T d
    cols = [sliding_window_view(y[s, t0 - (L - 1) : t1], L)[:, ::-1] for s in range(S)]
    X = np.hstack(cols)
    A_naive = 0.25 * (X.T @ X)
    b_naive = 0.25 * (X.T @ d[t0:t1])

    # Fast exact FFT + boundary recurrence
    A_fast = np.zeros((S * L, S * L), dtype=np.float64)
    b_fast = np.zeros(S * L, dtype=np.float64)
    _accumulate_exact_gram_fft(A_fast, b_fast, y, d, t0, t1, L, 0.25)

    assert np.allclose(A_fast, A_naive, atol=1e-10, rtol=1e-10)
    assert np.allclose(b_fast, b_naive, atol=1e-10, rtol=1e-10)
