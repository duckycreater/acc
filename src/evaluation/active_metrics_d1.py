"""
active_metrics_d1.py
Phase D.1 (D1.0 / D1.6): Canonical Linear-Energy Active-Only Metrics & Room-Level Bootstrap CI.

Strict physical definitions:
  - Active-only attenuation ALWAYS compares B = ANC OFF vs C = ANC ON on identical passive envelope,
    room, geometry and incident noise:
        DL_active = 10 * log10(E_B / E_C),   E = sum_m q_m * integral_band S_pp,m(f) df.
  - NEVER averages point-wise dB as global attenuation!
  - Explicitly separates A -> B (passive delta) from B -> C (active-only delta).
  - Unclipped retention ratio eta = (1 - 10^(-DL_B / 10)) / (1 - 10^(-DL_A1 / 10)) when DL_A1 > 0.1 dB;
    explicitly tags invalid denominators rather than clipping!
  - Room-level bootstrap confidence intervals (resampling rooms, NEVER treating thousands of
    correlated grid points as independent rooms!).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.evaluation.matched_benchmark import one_sided_psd_from_time
from src.evaluation.metrics_multiband import iec_a_weighting_db, iec_c_weighting_db
from src.physics.speaker_twin_v2 import P_REF_PA

D1_ALL_BANDS: tuple[tuple[str, float, float, bool], ...] = (
    ("20-30", 20.0, 30.0, True),
    ("30-80", 30.0, 80.0, False),
    ("80-250", 80.0, 250.0, False),
    ("250-500", 250.0, 500.0, False),
    ("500-1000", 500.0, 1000.0, False),
    ("1000-2000", 1000.0, 2000.0, True),
)


def compute_unclipped_eta(dl_causal_db: float, dl_oracle_a1_db: float, min_oracle_db: float = 0.1) -> dict[str, Any]:
    """Unclipped retention ratio eta = (1 - 10^(-DL_B/10)) / (1 - 10^(-DL_A1/10)); tags invalid denom."""
    if not (np.isfinite(dl_causal_db) and np.isfinite(dl_oracle_a1_db)) or dl_oracle_a1_db <= min_oracle_db:
        return {"eta_pct": None, "valid_denominator": False, "reason": "oracle_a1_le_0.1db_or_nonfinite"}
    num = 1.0 - 10.0 ** (-float(dl_causal_db) / 10.0)
    den = 1.0 - 10.0 ** (-float(dl_oracle_a1_db) / 10.0)
    return {"eta_pct": round(float((num / den) * 100.0), 2), "valid_denominator": True, "reason": "ok"}


def evaluate_multiband_active_metrics(
    p_off_B: np.ndarray,
    p_on_C: np.ndarray,
    eval_coords: np.ndarray,
    room_dims: tuple[float, float, float],
    fs_hz: float,
    q_weights: np.ndarray | None = None,
    p_orig_A: np.ndarray | None = None,
    near_zero_floor_ratio: float = 1e-10,
) -> dict[str, Any]:
    """
    Evaluate all Phase D.1 active-only metrics (B -> C) across all 6 bands (20–2000 Hz)
    plus broadband LAeq/LCeq, 1/3-octave spectrum, hotspot cluster volume, per-zone breakdown,
    and absolute RMS Pa change with explicit near-zero denominator policy!
    """
    pb = np.asarray(p_off_B, dtype=np.float64)
    pc = np.asarray(p_on_C, dtype=np.float64)
    if pb.shape != pc.shape or pb.ndim != 2:
        raise ValueError(f"Expected matching (M, N) arrays, got {pb.shape} vs {pc.shape}")
    M, N = pb.shape
    N_even = N - (N % 2)
    pb = pb[:, :N_even]
    pc = pc[:, :N_even]
    pa = np.asarray(p_orig_A[:, :N_even], dtype=np.float64) if p_orig_A is not None else pb

    if q_weights is None:
        q = np.ones(M, dtype=np.float64) / float(M)
    else:
        q = np.asarray(q_weights, dtype=np.float64)
        q = q / np.sum(q)

    freqs, Sb = one_sided_psd_from_time(pb, fs_hz)
    _, Sc = one_sided_psd_from_time(pc, fs_hz)
    _, Sa = one_sided_psd_from_time(pa, fs_hz) if p_orig_A is not None else (freqs, Sb)
    df = float(fs_hz) / float(N_even)

    # Pre-declare occupied zones: seating, desk, walkway
    Lx, Ly, _ = room_dims
    x, y, z = eval_coords[:, 0], eval_coords[:, 1], eval_coords[:, 2]
    zone_masks = {
        "seating": (z <= 1.25) & (x >= 0.25 * Lx) & (x <= 0.78 * Lx) & (y >= 0.20 * Ly) & (y <= 0.80 * Ly),
        "desk": (z >= 1.10) & (z <= 1.45) & (x >= 0.18 * Lx) & (x <= 0.60 * Lx),
        "walkway": (x < 0.25 * Lx) | (x > 0.75 * Lx) | (y < 0.22 * Ly) | (y > 0.78 * Ly),
    }

    bands_out: dict[str, dict[str, Any]] = {}
    for b_name, f_lo, f_hi, is_expl in D1_ALL_BANDS:
        if f_hi > 0.495 * fs_hz:
            continue
        mb = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(mb):
            continue
        Ea_m = np.sum(Sa[:, mb], axis=1) * df
        Eb_m = np.sum(Sb[:, mb], axis=1) * df
        Ec_m = np.sum(Sc[:, mb], axis=1) * df

        Ea_tot = float(np.sum(q * Ea_m))
        Eb_tot = float(np.sum(q * Eb_m))
        Ec_tot = float(np.sum(q * Ec_m))

        floor_e = max(near_zero_floor_ratio * float(np.mean(Eb_m)), 1e-30)
        n_near_zero = int(np.sum(Eb_m < floor_e))
        dl_active = float(10.0 * np.log10(max(Eb_tot, floor_e) / max(Ec_tot, floor_e)))
        dl_passive = float(10.0 * np.log10(max(Ea_tot, floor_e) / max(Eb_tot, floor_e)))
        dl_total = float(10.0 * np.log10(max(Ea_tot, floor_e) / max(Ec_tot, floor_e)))

        pt_dl = 10.0 * np.log10(np.maximum(Eb_m, floor_e) / np.maximum(Ec_m, floor_e))
        p05_signed = float(np.percentile(pt_dl, 5.0))
        worst_p05_amp = float(max(0.0, -p05_signed))
        k_tail = max(1, int(np.ceil(0.05 * M)))
        cvar_5 = float(np.mean(np.sort(pt_dl)[:k_tail]))
        worst_pt = float(np.min(pt_dl))
        hotspot_mask = pt_dl < -1.0
        hotspot_pct = float(100.0 * np.mean(hotspot_mask))

        # Largest connected hotspot cluster volume fraction (points within 0.65 m of each other)
        max_cluster_pct = 0.0
        if np.any(hotspot_mask):
            h_pts = eval_coords[hotspot_mask]
            nh = h_pts.shape[0]
            visited = np.zeros(nh, dtype=bool)
            dmat = np.linalg.norm(h_pts[:, None, :] - h_pts[None, :, :], axis=2)
            best_c = 0
            for i in range(nh):
                if visited[i]:
                    continue
                stack = [i]
                visited[i] = True
                cnt = 0
                while stack:
                    cur = stack.pop()
                    cnt += 1
                    for j in np.where((dmat[cur] <= 0.65) & (~visited))[0]:
                        visited[j] = True
                        stack.append(int(j))
                best_c = max(best_c, cnt)
            max_cluster_pct = round(100.0 * best_c / float(M), 2)

        covs = {f"cov{thr}_pct": round(float(100.0 * np.mean(pt_dl >= thr)), 2) for thr in (3, 6, 10, 15, 20, 25, 30)}
        zones_b = {}
        for zname, zm in zone_masks.items():
            if not np.any(zm):
                zm = np.ones(M, dtype=bool)
            eb_z = float(np.sum(q[zm] * Eb_m[zm]) / max(float(np.sum(q[zm])), 1e-30))
            ec_z = float(np.sum(q[zm] * Ec_m[zm]) / max(float(np.sum(q[zm])), 1e-30))
            zones_b[zname] = round(float(10.0 * np.log10(max(eb_z, floor_e) / max(ec_z, floor_e))), 3)

        bands_out[b_name] = {
            "band_hz": b_name,
            "is_exploratory": is_expl,
            "delta_active_db": round(dl_active, 4),
            "delta_passive_A_to_B_db": round(dl_passive, 4),
            "delta_total_A_to_C_db": round(dl_total, 4),
            "p_off_rms_pa": round(float(np.sqrt(max(Eb_tot, 0.0))), 6),
            "p_on_rms_pa": round(float(np.sqrt(max(Ec_tot, 0.0))), 6),
            "abs_pa_reduction": round(float(np.sqrt(max(Eb_tot, 0.0)) - np.sqrt(max(Ec_tot, 0.0))), 6),
            "near_zero_pts_guarded": n_near_zero,
            **covs,
            "p05_signed_db": round(p05_signed, 4),
            "worst_p05_amp_db": round(worst_p05_amp, 4),
            "cvar_5pct_db": round(cvar_5, 4),
            "worst_point_dl_db": round(worst_pt, 4),
            "hotspot_gt_1db_pct": round(hotspot_pct, 2),
            "max_hotspot_cluster_pct": max_cluster_pct,
            "zones_dl_db": zones_b,
        }

    # Broadband LAeq / LCeq (strictly B -> C active + separate A -> B passive)
    pos = freqs > 0.0
    wA = 10.0 ** (iec_a_weighting_db(freqs[pos]) / 10.0)
    wC = 10.0 ** (iec_c_weighting_db(freqs[pos]) / 10.0)
    Sa_q = np.sum(q[:, None] * Sa[:, pos], axis=0)
    Sb_q = np.sum(q[:, None] * Sb[:, pos], axis=0)
    Sc_q = np.sum(q[:, None] * Sc[:, pos], axis=0)
    LA_a = float(10.0 * np.log10(max(float(np.sum(Sa_q * wA) * df), 1e-30) / (P_REF_PA ** 2)))
    LA_b = float(10.0 * np.log10(max(float(np.sum(Sb_q * wA) * df), 1e-30) / (P_REF_PA ** 2)))
    LA_c = float(10.0 * np.log10(max(float(np.sum(Sc_q * wA) * df), 1e-30) / (P_REF_PA ** 2)))
    LC_b = float(10.0 * np.log10(max(float(np.sum(Sb_q * wC) * df), 1e-30) / (P_REF_PA ** 2)))
    LC_c = float(10.0 * np.log10(max(float(np.sum(Sc_q * wC) * df), 1e-30) / (P_REF_PA ** 2)))

    return {
        "bands": bands_out,
        "broadband": {
            "LAeq_A_orig_db": round(LA_a, 2),
            "LAeq_B_off_db": round(LA_b, 2),
            "LAeq_C_on_db": round(LA_c, 2),
            "delta_LAeq_passive_db": round(LA_a - LA_b, 3),
            "delta_LAeq_active_db": round(LA_b - LA_c, 3),
            "LCeq_B_off_db": round(LC_b, 2),
            "LCeq_C_on_db": round(LC_c, 2),
            "delta_LCeq_active_db": round(LC_b - LC_c, 3),
            "perceptual_note": "No percentage-loudness proxy marketed as AirPods Pro 3 equivalence; ISO 532-1 not installed.",
        },
    }


def room_level_bootstrap_ci(
    room_values: list[float],
    n_resamples: int = 1000,
    seed_tag: str = "bootstrap_d1",
) -> dict[str, float]:
    """
    Compute room-level mean, median, worst (min), and 95% bootstrap CI resampling strictly
    over independent rooms (NEVER treating thousands of correlated grid points as independent!).
    """
    arr = np.asarray(room_values, dtype=np.float64)
    if arr.size == 0:
        return {"n_rooms": 0, "mean": 0.0, "median": 0.0, "worst": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    rng = np.random.default_rng(stable_seed_sha256("boot", seed_tag, arr.size))
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = np.mean(arr[idx], axis=1)
    return {
        "n_rooms": int(arr.size),
        "mean": round(float(np.mean(arr)), 3),
        "median": round(float(np.median(arr)), 3),
        "worst": round(float(np.min(arr)), 3),
        "ci95_lo": round(float(np.percentile(means, 2.5)), 3),
        "ci95_hi": round(float(np.percentile(means, 97.5)), 3),
    }


def eval_active_summary_e(
    p_off_B: np.ndarray,
    p_on_C: np.ndarray,
    eval_coords: np.ndarray,
    room_dims: tuple[float, float, float],
    fs_hz: float,
    q_weights: np.ndarray | None = None,
    p_orig_A: np.ndarray | None = None,
) -> dict[str, Any]:
    """Convenience Phase E wrapper normalizing band + overall spatial keys from `evaluate_multiband_active_metrics`."""
    raw = evaluate_multiband_active_metrics(
        p_off_B, p_on_C, eval_coords, room_dims, fs_hz, q_weights=q_weights, p_orig_A=p_orig_A,
    )
    p4 = ("30-80", "80-250", "250-500", "500-1000")
    bands = {}
    for b, d in raw["bands"].items():
        bands[b] = {**d, "active_atten_db": d["delta_active_db"]}
    worst_p05_all = max((bands[b]["worst_p05_amp_db"] for b in p4 if b in bands), default=0.0)
    cov3_mean = float(np.mean([bands[b]["cov3_pct"] for b in p4 if b in bands]))
    cov6_mean = float(np.mean([bands[b]["cov6_pct"] for b in p4 if b in bands]))
    return {
        "bands": bands,
        "broadband": raw["broadband"],
        "spatial_overall": {
            "worst_p05_amp_db": round(float(worst_p05_all), 4),
            "coverage_ge_3db_pct": round(cov3_mean, 2),
            "coverage_ge_6db_pct": round(cov6_mean, 2),
        },
    }
