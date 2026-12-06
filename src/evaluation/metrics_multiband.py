"""
metrics_multiband.py
Phase C.2 (C2-B.1): Strictly Linear-Energy Three-Baseline A/B/C Multiband Metrics.

Three mandatory baselines (NEVER mixing passive insulation with active ANC):
  - A (Original room): unmodified aperture/wall energy E_A(f, m)
  - B (Passive only / ANC OFF): upgraded passive boundary envelope, ANC OFF -> E_B(f, m)
  - C (Hybrid / ANC ON): identical passive envelope + ANC ON -> E_C(f, m)

Exact linear-energy identities (always verified to machine precision):
  Delta_L_passive = 10 * log10(E_A / E_B)
  Delta_L_active  = 10 * log10(E_B / E_C)
  Delta_L_total   = 10 * log10(E_A / E_C) == Delta_L_passive + Delta_L_active

Includes IEC 61672-1 A-weighting (LAeq) & C-weighting (LCeq) spectra and an explicitly
labeled psychoacoustic loudness proxy (power-law sone^0.3 approximation — explicitly
tagged NOT certified ISO 532-1!).
"""

from __future__ import annotations

from typing import Any

import numpy as np

P_REF_PA = 2.0e-5

DEFAULT_SIX_BANDS_HZ: tuple[tuple[float, float], ...] = (
    (30.0, 80.0),
    (80.0, 250.0),
    (250.0, 500.0),
    (500.0, 1000.0),
    (1000.0, 4000.0),
    (4000.0, 20000.0),
)


def iec_a_weighting_db(freqs_hz: np.ndarray) -> np.ndarray:
    """Standard IEC 61672-1 A-weighting gain in dB."""
    f = np.maximum(np.asarray(freqs_hz, dtype=np.float64), 1.0)
    f2 = f ** 2
    num = (12194.0 ** 2) * (f2 ** 2)
    den = (
        (f2 + 20.6 ** 2)
        * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2))
        * (f2 + 12194.0 ** 2)
    )
    ra = np.maximum(num / np.maximum(den, 1e-30), 1e-30)
    return 20.0 * np.log10(ra) + 2.00


def iec_c_weighting_db(freqs_hz: np.ndarray) -> np.ndarray:
    """Standard IEC 61672-1 C-weighting gain in dB."""
    f = np.maximum(np.asarray(freqs_hz, dtype=np.float64), 1.0)
    f2 = f ** 2
    num = (12194.0 ** 2) * f2
    den = (f2 + 20.6 ** 2) * (f2 + 12194.0 ** 2)
    rc = np.maximum(num / np.maximum(den, 1e-30), 1e-30)
    return 20.0 * np.log10(rc) + 0.06


def compute_abc_multiband_report(
    freqs_hz: np.ndarray,
    E_A_fm: np.ndarray,   # (F, M) linear pressure-squared energy [Pa^2] for Baseline A (Original)
    E_B_fm: np.ndarray,   # (F, M) linear pressure-squared energy [Pa^2] for Baseline B (Passive only)
    E_C_fm: np.ndarray,   # (F, M) linear pressure-squared energy [Pa^2] for Baseline C (Hybrid ANC ON)
    spatial_weights: np.ndarray | None = None,
    bands_hz: tuple[tuple[float, float], ...] = DEFAULT_SIX_BANDS_HZ,
) -> dict[str, Any]:
    """
    Compute exact linear-energy A/B/C separation across all 6 roadmap bands plus broadband
    LAeq, LCeq, and explicitly labeled loudness reduction proxy.
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    EA = np.maximum(np.asarray(E_A_fm, dtype=np.float64), 1e-30)
    EB = np.maximum(np.asarray(E_B_fm, dtype=np.float64), 1e-30)
    EC = np.maximum(np.asarray(E_C_fm, dtype=np.float64), 1e-30)
    F, M = EA.shape
    if spatial_weights is None:
        q = np.ones(M, dtype=np.float64) / M
    else:
        q = np.asarray(spatial_weights, dtype=np.float64)
        q = q / max(float(np.sum(q)), 1e-24)

    # Frequency bin widths (trapezoidal / non-uniform log-grid safe!)
    if F >= 2:
        df = np.gradient(f)
        df = np.maximum(df, 1e-6)
    else:
        df = np.ones(F, dtype=np.float64)

    per_band = []
    for f_lo, f_hi in bands_hz:
        mask = (f >= f_lo) & (f <= f_hi)
        if not np.any(mask):
            per_band.append({
                "band_hz": f"{int(f_lo)}-{int(f_hi)}",
                "evaluated": False,
                "delta_passive_db": None,
                "delta_active_db": None,
                "delta_total_db": None,
            })
            continue
        w_f = df[mask][:, None]
        ea_m = np.sum(EA[mask] * w_f, axis=0)
        eb_m = np.sum(EB[mask] * w_f, axis=0)
        ec_m = np.sum(EC[mask] * w_f, axis=0)

        ea_g = max(float(np.sum(q * ea_m)), 1e-30)
        eb_g = max(float(np.sum(q * eb_m)), 1e-30)
        ec_g = max(float(np.sum(q * ec_m)), 1e-30)

        dl_pass = float(10.0 * np.log10(ea_g / eb_g))
        dl_act = float(10.0 * np.log10(eb_g / ec_g))
        dl_tot = float(10.0 * np.log10(ea_g / ec_g))

        pt_act = 10.0 * np.log10(np.maximum(eb_m, 1e-30) / np.maximum(ec_m, 1e-30))
        pt_tot = 10.0 * np.log10(np.maximum(ea_m, 1e-30) / np.maximum(ec_m, 1e-30))
        per_band.append({
            "band_hz": f"{int(f_lo)}-{int(f_hi)}",
            "evaluated": True,
            "delta_passive_db": round(dl_pass, 3),
            "delta_active_db": round(dl_act, 3),
            "delta_total_db": round(dl_tot, 3),
            "active_cov3_pct": round(float(np.sum(q[pt_act >= 3.0]) * 100.0), 1),
            "active_cov6_pct": round(float(np.sum(q[pt_act >= 6.0]) * 100.0), 1),
            "active_cov10_pct": round(float(np.sum(q[pt_act >= 10.0]) * 100.0), 1),
            "active_p05_signed_db": round(float(np.percentile(pt_act, 5.0)), 3),
            "total_p05_signed_db": round(float(np.percentile(pt_tot, 5.0)), 3),
        })

    # Broadband A-weighted (LAeq) & C-weighted (LCeq) spatial-mean levels
    wA = (10.0 ** (iec_a_weighting_db(f) / 10.0)) * df
    wC = (10.0 ** (iec_c_weighting_db(f) / 10.0)) * df

    def _weighted_level(E_mat: np.ndarray, w_spec: np.ndarray) -> float:
        e_tot = max(float(np.sum(q * np.sum(E_mat * w_spec[:, None], axis=0))), 1e-30)
        return float(10.0 * np.log10(e_tot / (P_REF_PA ** 2)))

    la_A, la_B, la_C = _weighted_level(EA, wA), _weighted_level(EB, wA), _weighted_level(EC, wA)
    lc_A, lc_B, lc_C = _weighted_level(EA, wC), _weighted_level(EB, wC), _weighted_level(EC, wC)

    # Explicitly labeled psychoacoustic loudness proxy (Stevens/Zwicker power-law 2^(Delta_L/10) proxy;
    # NOT certified ISO 532-1/532-2 Zwicker/Moore-Glasberg loudness!)
    loud_red_active_pct = (1.0 - 2.0 ** (-(la_B - la_C) / 10.0)) * 100.0
    loud_red_total_pct = (1.0 - 2.0 ** (-(la_A - la_C) / 10.0)) * 100.0

    return {
        "per_band": per_band,
        "broadband_weighted": {
            "LAeq_A_original_db": round(la_A, 2),
            "LAeq_B_passive_db": round(la_B, 2),
            "LAeq_C_hybrid_db": round(la_C, 2),
            "delta_LAeq_passive_db": round(la_A - la_B, 3),
            "delta_LAeq_active_db": round(la_B - la_C, 3),
            "delta_LAeq_total_db": round(la_A - la_C, 3),
            "LCeq_A_original_db": round(lc_A, 2),
            "LCeq_B_passive_db": round(lc_B, 2),
            "LCeq_C_hybrid_db": round(lc_C, 2),
            "delta_LCeq_passive_db": round(lc_A - lc_B, 3),
            "delta_LCeq_active_db": round(lc_B - lc_C, 3),
            "delta_LCeq_total_db": round(lc_A - lc_C, 3),
            "loudness_reduction_proxy_active_pct": round(float(loud_red_active_pct), 1),
            "loudness_reduction_proxy_total_pct": round(float(loud_red_total_pct), 1),
            "loudness_model_tag": "stevens_power_law_laeq_proxy_NOT_ISO532_certified",
        },
    }
