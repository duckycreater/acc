"""
metrics.py
Canonical spatial acoustic metrics for AAS-Bar V4.1 (Roadmap Section 10).

Primary global attenuation metric (energy-weighted ratio, NOT arithmetic mean of dB):
    DeltaL = 10 * log10( sum_m(q_m * P_off_m) / sum_m(q_m * P_on_m) )

Positive dB = noise reduction (quieter).
Negative dB = noise amplification (louder).

Any NaN/Inf or empty input explicitly flags status = "INVALID".
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.signal as signal

EPS_ENERGY = 1e-24


def compute_spatial_metrics_from_energies(
    p_off_sq: np.ndarray,
    p_on_sq: np.ndarray,
    weights: np.ndarray | None = None,
    per_freq_off_sq: np.ndarray | None = None,
    per_freq_on_sq: np.ndarray | None = None,
    freqs_hz: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Compute canonical V4.1 spatial attenuation metrics from mean-square pressures
    P_off_m and P_on_m across M evaluation points.

    Parameters
    ----------
    p_off_sq : (M,) array of band-integrated mean-square pressure with control OFF.
    p_on_sq  : (M,) array of band-integrated mean-square pressure with control ON.
    weights  : optional (M,) non-negative spatial weights q_m (defaults to uniform).
    per_freq_off_sq : optional (F, M) mean-square pressure per frequency & point
                      to compute peak modal attenuation across frequency.
    per_freq_on_sq  : optional (F, M) mean-square pressure per frequency & point.
    freqs_hz : optional (F,) frequency vector corresponding to per_freq arrays.
    """
    p_off = np.asarray(p_off_sq, dtype=np.float64).ravel()
    p_on = np.asarray(p_on_sq, dtype=np.float64).ravel()

    if p_off.size == 0 or p_off.shape != p_on.shape:
        return {"status": "INVALID", "reason": "Empty or mismatched pressure energy arrays"}
    if not (np.all(np.isfinite(p_off)) and np.all(np.isfinite(p_on))):
        return {"status": "INVALID", "reason": "NaN or Inf encountered in pressure energies"}
    if np.any(p_off < 0.0) or np.any(p_on < 0.0):
        return {"status": "INVALID", "reason": "Negative mean-square pressure encountered"}

    M = p_off.size
    if weights is None:
        q = np.ones(M, dtype=np.float64) / M
    else:
        q = np.asarray(weights, dtype=np.float64).ravel()
        if q.shape != (M,) or not np.all(np.isfinite(q)) or np.any(q < 0.0) or np.sum(q) <= 0.0:
            return {"status": "INVALID", "reason": "Invalid spatial weights q_m"}
        q = q / np.sum(q)

    num = float(np.sum(q * p_off))
    den = float(np.sum(q * p_on))
    if num <= EPS_ENERGY:
        return {"status": "INVALID", "reason": "Zero primary reference energy"}

    global_atten_db = float(10.0 * np.log10(num / max(den, EPS_ENERGY)))

    # Per-point attenuation DeltaL_m = 10 log10(P_off_m / P_on_m)
    point_dl_db = 10.0 * np.log10(np.maximum(p_off, EPS_ENERGY) / np.maximum(p_on, EPS_ENERGY))
    if not np.all(np.isfinite(point_dl_db)):
        return {"status": "INVALID", "reason": "Non-finite per-point attenuation"}

    p05, p10, med, p90, p95 = np.percentile(point_dl_db, [5, 10, 50, 90, 95])
    # Worst 5% tail noise amplification (positive number means noise INCREASED at worst 5% tail)
    worst_5pct_amp_db = float(max(0.0, -p05))
    worst_point_amp_db = float(max(0.0, -np.min(point_dl_db)))

    cov_3db = float(np.sum(q[point_dl_db >= 3.0]) * 100.0)
    cov_6db = float(np.sum(q[point_dl_db >= 6.0]) * 100.0)

    # Peak modal attenuation: highest spatially-weighted attenuation at a single frequency in band
    peak_mode_db: float | None = None
    peak_mode_freq_hz: float | None = None
    if per_freq_off_sq is not None and per_freq_on_sq is not None:
        pf_off = np.asarray(per_freq_off_sq, dtype=np.float64)
        pf_on = np.asarray(per_freq_on_sq, dtype=np.float64)
        if pf_off.shape == pf_on.shape and pf_off.ndim == 2 and pf_off.shape[1] == M:
            if not (np.all(np.isfinite(pf_off)) and np.all(np.isfinite(pf_on))):
                return {"status": "INVALID", "reason": "NaN/Inf in per-frequency energy matrix"}
            e_off_f = pf_off @ q
            e_on_f = pf_on @ q
            valid_f = e_off_f > EPS_ENERGY
            if np.any(valid_f):
                dl_f = np.full(pf_off.shape[0], -np.inf, dtype=np.float64)
                dl_f[valid_f] = 10.0 * np.log10(e_off_f[valid_f] / np.maximum(e_on_f[valid_f], EPS_ENERGY))
                best_idx = int(np.argmax(dl_f))
                peak_mode_db = float(dl_f[best_idx])
                if freqs_hz is not None and len(freqs_hz) == pf_off.shape[0]:
                    peak_mode_freq_hz = float(freqs_hz[best_idx])

    return {
        "status": "VALID",
        "n_points": int(M),
        "global_energy_atten_db": global_atten_db,
        "legacy_mean_point_db": float(np.sum(q * point_dl_db)),
        "median_db": float(med),
        "p05_db": float(p05),
        "p10_db": float(p10),
        "p90_db": float(p90),
        "p95_db": float(p95),
        "min_point_db": float(np.min(point_dl_db)),
        "max_point_db": float(np.max(point_dl_db)),
        "worst_tail_5pct_amp_db": worst_5pct_amp_db,
        "worst_point_amp_db": worst_point_amp_db,
        "coverage_ge_3db_pct": cov_3db,
        "coverage_ge_6db_pct": cov_6db,
        "peak_mode_atten_db": peak_mode_db,
        "peak_mode_freq_hz": peak_mode_freq_hz,
    }


def compute_spatial_metrics_from_complex_field(
    p_off: np.ndarray,
    p_on: np.ndarray,
    freqs_hz: np.ndarray,
    band_hz: tuple[float, float] = (80.0, 250.0),
    weights: np.ndarray | None = None,
    psd_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Compute canonical V4.1 spatial metrics from complex frequency-domain pressure fields
    p_off, p_on of shape (F, M) within `band_hz`.
    """
    p_off_c = np.asarray(p_off, dtype=np.complex128)
    p_on_c = np.asarray(p_on, dtype=np.complex128)
    freqs = np.asarray(freqs_hz, dtype=np.float64)

    if p_off_c.shape != p_on_c.shape or p_off_c.ndim != 2 or p_off_c.shape[0] != freqs.size:
        return {"status": "INVALID", "reason": "Shape mismatch in complex field inputs"}
    if not (np.all(np.isfinite(p_off_c)) and np.all(np.isfinite(p_on_c))):
        return {"status": "INVALID", "reason": "NaN or Inf in complex pressure field"}

    mask = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    if not np.any(mask):
        return {"status": "INVALID", "reason": f"No frequency bins inside band {band_hz}"}

    f_band = freqs[mask]
    # Mean-square pressure for harmonic amplitude |p|^2 / 2
    pf_off = 0.5 * (np.abs(p_off_c[mask]) ** 2)
    pf_on = 0.5 * (np.abs(p_on_c[mask]) ** 2)

    if psd_weights is not None:
        w_f = np.asarray(psd_weights, dtype=np.float64)[mask]
        if w_f.shape != (f_band.size,) or np.any(w_f < 0) or np.sum(w_f) <= 0:
            return {"status": "INVALID", "reason": "Invalid frequency PSD weights"}
        w_f = w_f / np.sum(w_f)
        p_off_band = w_f @ pf_off
        p_on_band = w_f @ pf_on
    else:
        p_off_band = np.mean(pf_off, axis=0)
        p_on_band = np.mean(pf_on, axis=0)

    out = compute_spatial_metrics_from_energies(
        p_off_band,
        p_on_band,
        weights=weights,
        per_freq_off_sq=pf_off,
        per_freq_on_sq=pf_on,
        freqs_hz=f_band,
    )
    out["band_hz"] = [float(band_hz[0]), float(band_hz[1])]
    return out


def compute_spatial_metrics_from_waveforms(
    prim_waveforms: np.ndarray,
    act_waveforms: np.ndarray,
    fs: int = 48000,
    band_hz: tuple[float, float] = (80.0, 250.0),
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Compute canonical V4.1 spatial metrics from time-domain waveforms of shape (M, N)
    within a given frequency band using identical SOS bandpass filtering.
    """
    prim = np.asarray(prim_waveforms, dtype=np.float64)
    act = np.asarray(act_waveforms, dtype=np.float64)
    if prim.ndim != 2 or prim.shape != act.shape:
        return {"status": "INVALID", "reason": "Expected (M, N) waveform arrays of equal shape"}
    if not (np.all(np.isfinite(prim)) and np.all(np.isfinite(act))):
        return {"status": "INVALID", "reason": "NaN or Inf in time-domain waveforms"}

    nyq = fs / 2.0
    sos = signal.butter(4, [band_hz[0] / nyq, band_hz[1] / nyq], btype="bandpass", output="sos")
    p_filt = signal.sosfiltfilt(sos, prim, axis=1)
    a_filt = signal.sosfiltfilt(sos, act, axis=1)

    p_off_sq = np.mean(p_filt ** 2, axis=1)
    p_on_sq = np.mean(a_filt ** 2, axis=1)

    # Welch PSD per point for peak modal attenuation
    nperseg = min(8192, prim.shape[1])
    freqs, psd_off = signal.welch(prim, fs=fs, nperseg=nperseg, axis=1)
    _, psd_on = signal.welch(act, fs=fs, nperseg=nperseg, axis=1)
    f_mask = (freqs >= band_hz[0]) & (freqs <= band_hz[1])

    out = compute_spatial_metrics_from_energies(
        p_off_sq,
        p_on_sq,
        weights=weights,
        per_freq_off_sq=psd_off[:, f_mask].T,
        per_freq_on_sq=psd_on[:, f_mask].T,
        freqs_hz=freqs[f_mask],
    )
    out["band_hz"] = [float(band_hz[0]), float(band_hz[1])]
    return out
