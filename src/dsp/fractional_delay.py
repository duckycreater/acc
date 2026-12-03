"""
fractional_delay.py
Strictly Causal Thiran All-Pass Fractional-Delay Filter for AAS-Bar V4.1 (Roadmap Section 08 / M4.3).

Properties guaranteed mathematically:
  - Strictly causal (zero lookahead: h[n] = 0 for n < 0)
  - Exact all-pass magnitude |H(e^{jw})| == 1.0 across all frequencies
  - Exact low-frequency phase lag Delta_phi = 360 * f * tau (verified in unit tests)
  - Supports arbitrary non-negative microsecond delays (12 us, 100 us, 500 us, 1..10 ms)
    at any sampling rate without rounding to integer samples (fixes V4.0 Audit ID 004!)
  - Identical behavior in full-buffer (`apply`) and stateful block streaming (`apply_block`)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.signal as signal


def design_thiran_allpass(delay_samples: float) -> tuple[int, np.ndarray, np.ndarray]:
    """
    Decompose a non-negative delay `D = delay_samples >= 0` into:
      - `n_int`: pure integer sample delay >= 0
      - `(b, a)`: strictly causal, stable Thiran all-pass IIR filter for the fractional part

    Uses 1st-order Thiran for D in (0, 1) and 2nd-order maximally-flat Thiran (shifted into
    [1.0, 2.0)) whenever D >= 1.0 for superior phase accuracy across the passband.
    """
    D = float(delay_samples)
    if D < 0.0:
        raise ValueError(f"Causal delay must be >= 0, got {D}")
    if D < 1e-9:
        return 0, np.array([1.0]), np.array([1.0])

    n_floor = int(math.floor(D))
    frac = D - n_floor

    if frac < 1e-7:
        return n_floor, np.array([1.0]), np.array([1.0])

    if n_floor == 0:
        # 1st-order Thiran all-pass: H(z) = (a1 + z^-1) / (1 + a1*z^-1), a1 = (1 - d) / (1 + d)
        a1 = (1.0 - frac) / (1.0 + frac)
        a = np.array([1.0, a1], dtype=np.float64)
        b = a[::-1].copy()
        return 0, b, a

    # 2nd-order Thiran all-pass centered at d_thiran = 1.0 + frac in (1.0, 2.0)
    # Closed-form Thiran coefficients for order N=2:
    #   a_k = (-1)^k * C(N, k) * prod_{n=0}^N ((d - N + n) / (d - N + k + n))
    n_int = n_floor - 1
    d2 = 1.0 + frac
    N_ord = 2
    a = np.ones(N_ord + 1, dtype=np.float64)
    for k in range(1, N_ord + 1):
        prod = 1.0
        for n in range(N_ord + 1):
            prod *= (d2 - N_ord + n) / (d2 - N_ord + k + n)
        a[k] = ((-1.0) ** k) * math.comb(N_ord, k) * prod
    b = a[::-1].copy()
    return n_int, b, a


class CausalFractionalDelay:
    """Strictly causal fractional-delay line supporting full-buffer and streaming block processing."""

    def __init__(self, delay_us: float, fs: int):
        if delay_us < 0.0:
            raise ValueError(f"delay_us must be >= 0, got {delay_us}")
        self.delay_us = float(delay_us)
        self.fs = int(fs)
        self.delay_samples = self.delay_us * 1e-6 * self.fs
        self.n_int, self.b, self.a = design_thiran_allpass(self.delay_samples)
        self.reset()

    def reset(self) -> None:
        self._int_buf = np.zeros(self.n_int, dtype=np.float64)
        self._zi = np.zeros(max(len(self.a) - 1, 0), dtype=np.float64)

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Apply strictly causal fractional delay to a 1D signal without mutating streaming state."""
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim != 1:
            raise ValueError("Expected 1D signal")
        if self.n_int > 0:
            x_int = np.zeros_like(x_arr)
            if self.n_int < x_arr.size:
                x_int[self.n_int:] = x_arr[:-self.n_int]
        else:
            x_int = x_arr
        if len(self.a) == 1:
            return x_int.copy()
        return signal.lfilter(self.b, self.a, x_int)

    def apply_block(self, x_blk: np.ndarray) -> np.ndarray:
        """Apply strictly causal fractional delay statefully to a streaming audio block."""
        blk = np.asarray(x_blk, dtype=np.float64)
        n = blk.size
        if self.n_int > 0:
            joined = np.concatenate([self._int_buf, blk])
            x_int = joined[:n]
            self._int_buf = joined[n : n + self.n_int].copy()
        else:
            x_int = blk
        if len(self.a) == 1:
            return x_int.copy()
        y, self._zi = signal.lfilter(self.b, self.a, x_int, zi=self._zi)
        return y

    def impulse_response(self, n_taps: int = 128) -> np.ndarray:
        """Return causal impulse response of length `n_taps` (at least n_int + 32)."""
        L = max(int(n_taps), self.n_int + 32)
        imp = np.zeros(L, dtype=np.float64)
        imp[0] = 1.0
        return self.apply(imp)

    def verify_frequency_response(self, freqs_hz: np.ndarray) -> dict[str, Any]:
        """Verify all-pass magnitude flatness and phase accuracy against ideal exp(-j 2 pi f tau)."""
        f = np.asarray(freqs_hz, dtype=np.float64)
        _, h_ap = signal.freqz(self.b, self.a, worN=f, fs=self.fs)
        h_total = h_ap * np.exp(-1j * 2.0 * np.pi * f * (self.n_int / self.fs))
        h_ideal = np.exp(-1j * 2.0 * np.pi * f * (self.delay_us * 1e-6))

        mag_err_db = 20.0 * np.log10(np.maximum(np.abs(h_total), 1e-12))
        phase_err_deg = np.degrees(np.angle(h_total * np.conj(h_ideal)))
        return {
            "delay_us": self.delay_us,
            "fs": self.fs,
            "delay_samples": round(self.delay_samples, 5),
            "n_int": self.n_int,
            "max_mag_err_db": round(float(np.max(np.abs(mag_err_db))), 6),
            "max_phase_err_deg": round(float(np.max(np.abs(phase_err_deg))), 4),
            "mean_abs_phase_err_deg": round(float(np.mean(np.abs(phase_err_deg))), 4),
        }
