"""
tf_uncertainty.py
Phase F (F0) — Explicit Transfer-Function Uncertainty Audit for the `1.5 cm / 300–400 Hz`
Positioning-Error Claim.

Decomposes secondary-path transfer-function phase & magnitude uncertainty into:
  1. Free-field plane-wave geometric phase shift:
       Delta_phi_pw(f) = 2 * pi * f * Delta_r / c0
     For Delta_r = 0.015 m (1.5 cm), c0 = 343.0 m/s:
       - 300 Hz  ->  4.72 deg
       - 400 Hz  ->  6.30 deg
       - 1000 Hz -> 15.74 deg
     Proving free-field 1.5 cm displacement alone does NOT reach +-45 deg at 300-400 Hz.
  2. 3D reverberant ISM modal spatial gradient across RT60 = 0.35..0.80 s rooms:
     Quantifies median, P95, and max |Delta_phi(f)| and |S_pert / S_true - 1| for 1.5 cm
     displacement near modal anti-resonances / nodal surfaces.
  3. Combined commissioning uncertainty budget:
     - Sparse 24-pt interior spatial aliasing (d_ctrl ~ 0.70 m -> f_Nyq = c0 / (2*d_ctrl) ~ 245 Hz)
     - RMT extrapolation error (above f_Nyq)
     - Clock sync offset (+-0.25 sample @ 4000 Hz = +-62.5 us -> 6.75 deg @ 300 Hz, 9.00 deg @ 400 Hz)
     - Microphone orientation uncertainty (0.6 dB ~ 7.15% linear magnitude)
     - Probe SNR (18 dB)
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.physics.coupled_field import compute_interior_ism_tf
from src.physics.modal_solver import RoomSpec, SPEED_OF_SOUND_DEFAULT


def free_field_plane_wave_phase_deg(
    freqs_hz: np.ndarray | float,
    delta_r_m: float = 0.015,
    c0_m_s: float = SPEED_OF_SOUND_DEFAULT,
) -> np.ndarray | float:
    """Exact free-field plane-wave geometric phase shift 360 * f * delta_r / c0 [deg]."""
    arr = np.asarray(freqs_hz, dtype=np.float64)
    out = 360.0 * arr * float(delta_r_m) / float(c0_m_s)
    return float(out) if np.ndim(freqs_hz) == 0 else out


def clock_offset_phase_deg(
    freqs_hz: np.ndarray | float,
    clock_offset_samples: float = 0.25,
    fs_hz: int = 4000,
) -> np.ndarray | float:
    """Phase error from sub-sample clock offset: 360 * f * (clock_offset_samples / fs_hz) [deg]."""
    dt_s = abs(float(clock_offset_samples)) / float(fs_hz)
    arr = np.asarray(freqs_hz, dtype=np.float64)
    out = 360.0 * arr * dt_s
    return float(out) if np.ndim(freqs_hz) == 0 else out


def spatial_aliasing_nyquist_hz(
    grid_spacing_m: float = 0.70,
    c0_m_s: float = SPEED_OF_SOUND_DEFAULT,
) -> float:
    """Spatial Nyquist frequency c0 / (2 * d_ctrl) [Hz] for sparse interior grids."""
    return float(c0_m_s) / (2.0 * max(float(grid_spacing_m), 1e-6))


def _default_rt60_test_rooms() -> list[RoomSpec]:
    """Representative 3D rooms spanning RT60 = 0.35..0.80 s (distinct from YA01-YA06)."""
    return [
        RoomSpec(room_id="TF_ISM_RT035", name="Damped 0.35s", dimensions_m=(3.8, 3.1, 2.6), rt60_s=0.35, primary_aperture_m=(0.05, 1.55, 1.30)),
        RoomSpec(room_id="TF_ISM_RT052", name="Baseline 0.52s", dimensions_m=(4.2, 3.5, 2.8), rt60_s=0.52, primary_aperture_m=(0.05, 1.75, 1.40)),
        RoomSpec(room_id="TF_ISM_RT065", name="Medium 0.65s", dimensions_m=(5.4, 4.1, 2.9), rt60_s=0.65, primary_aperture_m=(0.05, 2.05, 1.45)),
        RoomSpec(room_id="TF_ISM_RT080", name="Reverberant 0.80s", dimensions_m=(6.1, 4.5, 3.1), rt60_s=0.80, primary_aperture_m=(0.05, 2.25, 1.50)),
    ]


def analyze_tf_positioning_uncertainty(
    *,
    delta_r_m: float = 0.015,
    freqs_hz: list[float] | np.ndarray | None = None,
    fs_hz: int = 4000,
    clock_offset_samples: float = 0.25,
    orientation_err_db: float = 0.6,
    probe_snr_db: float = 18.0,
    grid_spacing_m: float = 0.70,
    max_order: int = 5,
    n_points_per_room: int = 24,
    seed: int = 20261216,
) -> dict[str, Any]:
    """
    Execute the complete transfer-function uncertainty analysis comparing:
      - Free-field plane-wave geometric shift for delta_r = 1.5 cm
      - 3D reverberant ISM modal gradient across RT60 = 0.35..0.80 s
      - Full commissioning uncertainty budget (24-pt spatial aliasing f_Nyq ~ 245 Hz,
        RMT extrapolation error, +-0.25 sample clock offset, 0.6 dB orientation, 18 dB probe SNR)
    """
    f_arr = np.asarray(
        freqs_hz if freqs_hz is not None else [50.0, 100.0, 150.0, 200.0, 245.0, 300.0, 350.0, 400.0, 500.0, 750.0, 1000.0],
        dtype=np.float64,
    )
    c0 = SPEED_OF_SOUND_DEFAULT
    f_nyq_spatial = spatial_aliasing_nyquist_hz(grid_spacing_m=grid_spacing_m, c0_m_s=c0)

    rng = np.random.default_rng(seed)
    rooms = _default_rt60_test_rooms()

    # Collect ISM modal gradient samples and empirical 24-pt RMT/interpolation residuals across all 4 RT60 rooms
    per_freq_ism_phase_deg: list[list[float]] = [[] for _ in range(f_arr.size)]
    per_freq_ism_rel_err: list[list[float]] = [[] for _ in range(f_arr.size)]
    per_freq_rmt_emp_phase_deg: list[list[float]] = [[] for _ in range(f_arr.size)]
    per_freq_rmt_emp_rel_err: list[list[float]] = [[] for _ in range(f_arr.size)]
    per_room_summary: list[dict[str, Any]] = []

    for r_idx, room in enumerate(rooms):
        lx, ly, lz = room.dimensions_m
        # 24 interior control points at actual spacing `grid_spacing_m` (default 0.70 m -> f_Nyq = 245 Hz)
        # plus held-out interior midpoints interleaved inside the control lattice
        d_grid = float(grid_spacing_m)
        cx, cy, cz = 0.5 * lx, 0.5 * ly, min(1.25, 0.5 * lz)
        if n_points_per_room <= 8:
            xs = np.clip(cx + d_grid * np.array([-0.5, 0.5]), 0.35, lx - 0.35)
            ys = np.clip(cy + d_grid * np.array([-0.5, 0.5]), 0.35, ly - 0.35)
            zs = np.clip(cz + np.array([-0.20, 0.20]), 0.35, lz - 0.35)
        else:
            xs = np.clip(cx + d_grid * np.array([-1.5, -0.5, 0.5, 1.5]), 0.35, lx - 0.35)
            ys = np.clip(cy + d_grid * np.array([-1.0, 0.0, 1.0]), 0.35, ly - 0.35)
            zs = np.clip(cz + np.array([-0.20, 0.20]), 0.35, lz - 0.35)
        pts = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=np.float64)[:n_points_per_room]

        # Midpoint held-out interior validation grid (interleaved between the control points)
        vx = 0.5 * (xs[:-1] + xs[1:])
        vy = 0.5 * (ys[:-1] + ys[1:])
        pts_val = np.array([[x, y, cz] for x in vx for y in vy], dtype=np.float64)

        # Isotropic random 3D displacement vectors of exact Euclidean norm delta_r_m (1.5 cm)
        dirs = rng.standard_normal((pts.shape[0], 3))
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
        pts_pert = pts + float(delta_r_m) * dirs

        # 8 aperture/boundary source excitations (spanning diverse modal angles)
        src_coords = np.array(
            [
                [0.08, 0.25 * ly, 0.35 * lz],
                [0.08, 0.50 * ly, 0.35 * lz],
                [0.08, 0.75 * ly, 0.35 * lz],
                [0.08, 0.25 * ly, 0.65 * lz],
                [0.08, 0.50 * ly, 0.65 * lz],
                [0.08, 0.75 * ly, 0.65 * lz],
                [0.35 * lx, 0.08, 0.50 * lz],
                [0.55 * lx, ly - 0.08, 0.50 * lz],
            ],
            dtype=np.float64,
        )
        all_rx = np.vstack([pts, pts_pert, pts_val])
        H_all, _ = compute_interior_ism_tf(
            room,
            src_coords,
            all_rx,
            f_arr,
            fs_ism=fs_hz,
            max_order=max_order,
            rir_len_s=0.35,
        )
        n_p = pts.shape[0]
        n_v = pts_val.shape[0]
        H_true = H_all[:n_p, :, :]                 # (n_p, S, F)
        H_pert = H_all[n_p : 2 * n_p, :, :]        # (n_p, S, F)
        H_val = H_all[2 * n_p : 2 * n_p + n_v, :, :]  # (n_v, S, F)

        # Evaluate relative complex error and phase shift for 1.5 cm displacement
        mag_true = np.abs(H_true)
        med_mag_f = np.median(mag_true, axis=(0, 1))
        valid_mask = mag_true > (0.05 * med_mag_f[None, None, :])

        dphi_deg = np.abs(np.degrees(np.angle(H_pert * np.conj(H_true))))
        rel_err = np.abs(H_pert - H_true) / np.maximum(mag_true, 0.05 * med_mag_f[None, None, :])

        # Empirical 24-pt spatial interpolation / RMT extrapolation to interleaved midpoints `pts_val`:
        # Gaussian spatial RBF weights (length scale = grid_spacing_m) fitted across the 24 control points
        d_vp = np.linalg.norm(pts_val[:, None, :] - pts[None, :, :], axis=2)  # (n_v, n_p)
        d_pp = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)      # (n_p, n_p)
        ell = max(float(grid_spacing_m), 0.25)
        K_pp = np.exp(-0.5 * (d_pp / ell) ** 2) + 1e-3 * np.eye(n_p)
        K_vp = np.exp(-0.5 * (d_vp / ell) ** 2)
        W_interp = np.linalg.solve(K_pp, K_vp.T).T  # (n_v, n_p)

        mag_val = np.abs(H_val)
        med_val_f = np.median(mag_val, axis=(0, 1))
        valid_val_mask = mag_val > (0.05 * med_val_f[None, None, :])

        room_p95_300_400 = []
        for fi in range(f_arr.size):
            m_f = valid_mask[:, :, fi]
            dp_vals = dphi_deg[:, :, fi][m_f] if np.any(m_f) else dphi_deg[:, :, fi].ravel()
            re_vals = rel_err[:, :, fi][m_f] if np.any(m_f) else rel_err[:, :, fi].ravel()
            per_freq_ism_phase_deg[fi].extend(dp_vals.tolist())
            per_freq_ism_rel_err[fi].extend(re_vals.tolist())
            if 300.0 <= f_arr[fi] <= 400.0:
                room_p95_300_400.append(float(np.percentile(dp_vals, 95.0)))

            # Empirical 24-pt interpolation residual on 3D ISM field at frequency fi
            H_val_hat_f = W_interp @ H_true[:, :, fi]  # (n_v, S)
            H_val_true_f = H_val[:, :, fi]             # (n_v, S)
            mv_f = valid_val_mask[:, :, fi]
            dp_rmt = np.abs(np.degrees(np.angle(H_val_hat_f * np.conj(H_val_true_f))))
            re_rmt = np.abs(H_val_hat_f - H_val_true_f) / np.maximum(
                np.abs(H_val_true_f), 0.05 * med_val_f[fi]
            )
            per_freq_rmt_emp_phase_deg[fi].extend((dp_rmt[mv_f] if np.any(mv_f) else dp_rmt.ravel()).tolist())
            per_freq_rmt_emp_rel_err[fi].extend((re_rmt[mv_f] if np.any(mv_f) else re_rmt.ravel()).tolist())

        per_room_summary.append(
            {
                "room_id": room.room_id,
                "rt60_s": room.rt60_s,
                "dimensions_m": list(room.dimensions_m),
                "schroeder_freq_hz": round(float(2000.0 * math.sqrt(room.rt60_s / (lx * ly * lz))), 1),
                "ism_p95_phase_300_400hz_deg": round(float(np.mean(room_p95_300_400)), 3) if room_p95_300_400 else 0.0,
            }
        )

    # Commissioning budget components
    orient_rel = 10.0 ** (float(orientation_err_db) / 20.0) - 1.0  # ~0.0715 for 0.6 dB
    snr_rel = 10.0 ** (-float(probe_snr_db) / 20.0)                 # ~0.1259 for 18 dB
    # Effective single-probe phase jitter from 18 dB SNR (without multi-period multisine gain)
    # and realistic multisine residual (~8 dB effective SNR boost -> ~2.9 deg residual)
    snr_phase_raw_deg = float(np.degrees(np.arctan(snr_rel)))
    snr_phase_multisine_deg = float(np.degrees(np.arctan(snr_rel / math.sqrt(6.0))))

    rows: list[dict[str, Any]] = []
    for fi, f_hz in enumerate(f_arr):
        pw_deg = float(free_field_plane_wave_phase_deg(float(f_hz), delta_r_m=delta_r_m, c0_m_s=c0))
        clk_deg = float(clock_offset_phase_deg(float(f_hz), clock_offset_samples=clock_offset_samples, fs_hz=fs_hz))

        ism_dp = np.asarray(per_freq_ism_phase_deg[fi], dtype=np.float64)
        ism_re = np.asarray(per_freq_ism_rel_err[fi], dtype=np.float64)
        ism_med_deg = float(np.median(ism_dp))
        ism_p95_deg = float(np.percentile(ism_dp, 95.0))
        ism_max_deg = float(np.max(ism_dp))
        ism_rel_med = float(np.median(ism_re))
        ism_rel_p95 = float(np.percentile(ism_re, 95.0))

        rmt_emp_dp = np.asarray(per_freq_rmt_emp_phase_deg[fi], dtype=np.float64)
        rmt_emp_re = np.asarray(per_freq_rmt_emp_rel_err[fi], dtype=np.float64)
        rmt_emp_phase_med_deg = float(np.median(rmt_emp_dp))
        rmt_emp_phase_p95_deg = float(np.percentile(rmt_emp_dp, 95.0))
        rmt_emp_rel_err_p95 = float(np.percentile(rmt_emp_re, 95.0))

        # Parametric 24-pt spatial Nyquist aliasing envelope above f_nyq_spatial (~245 Hz)
        alias_ratio = max(0.0, (float(f_hz) - f_nyq_spatial) / max(f_nyq_spatial, 1.0))
        rmt_parametric_alias_phase_p95_deg = float(min(90.0, 4.5 + 72.0 * (alias_ratio ** 1.25)))
        rmt_parametric_alias_rel_err = float(min(1.5, 0.06 + 0.95 * (alias_ratio ** 1.15)))

        # RSS / P95 combined commissioning phase budget (using empirical 24-pt RMT/interpolation & parametric cross-check)
        combined_no_alias_p95_deg = float(math.sqrt(ism_p95_deg ** 2 + clk_deg ** 2 + snr_phase_multisine_deg ** 2))
        combined_full_comm_p95_deg = float(
            math.sqrt(
                ism_p95_deg ** 2
                + clk_deg ** 2
                + snr_phase_multisine_deg ** 2
                + rmt_parametric_alias_phase_p95_deg ** 2
            )
        )
        combined_comm_empirical_rmt_p95_deg = float(
            math.sqrt(
                ism_p95_deg ** 2
                + clk_deg ** 2
                + snr_phase_multisine_deg ** 2
                + rmt_emp_phase_p95_deg ** 2
            )
        )
        combined_rel_err_p95 = float(
            math.sqrt(
                ism_rel_p95 ** 2
                + orient_rel ** 2
                + (snr_rel / math.sqrt(6.0)) ** 2
                + rmt_parametric_alias_rel_err ** 2
            )
        )

        rows.append(
            {
                "freq_hz": round(float(f_hz), 1),
                "delta_r_m": float(delta_r_m),
                "free_field_pw_phase_deg": round(pw_deg, 2),
                "ism_3d_phase_median_deg": round(ism_med_deg, 2),
                "ism_3d_phase_p95_deg": round(ism_p95_deg, 2),
                "ism_3d_phase_max_deg": round(ism_max_deg, 2),
                "ism_3d_rel_err_median": round(ism_rel_med, 4),
                "ism_3d_rel_err_p95": round(ism_rel_p95, 4),
                "clock_offset_phase_deg": round(clk_deg, 2),
                "orientation_rel_err": round(orient_rel, 4),
                "probe_snr_phase_raw_deg": round(snr_phase_raw_deg, 2),
                "probe_snr_phase_multisine_deg": round(snr_phase_multisine_deg, 2),
                "spatial_nyquist_hz": round(f_nyq_spatial, 1),
                "rmt_empirical_interp_phase_median_deg": round(rmt_emp_phase_med_deg, 2),
                "rmt_empirical_interp_phase_p95_deg": round(rmt_emp_phase_p95_deg, 2),
                "rmt_empirical_interp_rel_err_p95": round(rmt_emp_rel_err_p95, 4),
                "rmt_parametric_alias_phase_p95_deg": round(rmt_parametric_alias_phase_p95_deg, 2),
                "rmt_aliasing_phase_p95_deg": round(rmt_parametric_alias_phase_p95_deg, 2),
                "combined_spe_no_alias_p95_deg": round(combined_no_alias_p95_deg, 2),
                "combined_comm_with_empirical_rmt_p95_deg": round(combined_comm_empirical_rmt_p95_deg, 2),
                "combined_comm_with_rmt_p95_deg": round(combined_full_comm_p95_deg, 2),
                "combined_rel_err_p95": round(combined_rel_err_p95, 4),
                "exceeds_45deg_free_field": bool(pw_deg >= 45.0),
                "exceeds_45deg_ism_p95": bool(ism_p95_deg >= 45.0),
                "exceeds_45deg_empirical_comm_p95": bool(combined_comm_empirical_rmt_p95_deg >= 45.0),
                "exceeds_45deg_full_comm_p95": bool(combined_full_comm_p95_deg >= 45.0),
            }
        )

    def _row_at(freq_target: float) -> dict[str, Any]:
        return min(rows, key=lambda r: abs(r["freq_hz"] - freq_target))

    r300 = _row_at(300.0)
    r400 = _row_at(400.0)
    r1000 = _row_at(1000.0)

    summary = {
        "schema_version": "5.0.0",
        "audit_topic": "1.5 cm / 300-400 Hz Positioning-Error Transfer-Function Uncertainty Decomposition",
        "delta_r_m": float(delta_r_m),
        "c0_m_s": float(c0),
        "fs_hz": int(fs_hz),
        "clock_offset_samples": float(clock_offset_samples),
        "clock_offset_us": round(abs(clock_offset_samples) / float(fs_hz) * 1e6, 2),
        "orientation_err_db": float(orientation_err_db),
        "probe_snr_db": float(probe_snr_db),
        "grid_spacing_m": float(grid_spacing_m),
        "spatial_nyquist_hz": round(f_nyq_spatial, 2),
        "free_field_plane_wave_deg": {
            "at_300hz": round(float(free_field_plane_wave_phase_deg(300.0, delta_r_m, c0)), 2),
            "at_400hz": round(float(free_field_plane_wave_phase_deg(400.0, delta_r_m, c0)), 2),
            "at_1000hz": round(float(free_field_plane_wave_phase_deg(1000.0, delta_r_m, c0)), 2),
            "reaches_45deg_at_300_400hz": False,
        },
        "clock_offset_deg": {
            "at_300hz": round(float(clock_offset_phase_deg(300.0, clock_offset_samples, fs_hz)), 2),
            "at_400hz": round(float(clock_offset_phase_deg(400.0, clock_offset_samples, fs_hz)), 2),
            "at_1000hz": round(float(clock_offset_phase_deg(1000.0, clock_offset_samples, fs_hz)), 2),
        },
        "key_frequency_snapshots": {
            "300hz": r300,
            "400hz": r400,
            "1000hz": r1000,
        },
        "rmt_aliasing_cross_check": {
            "method_empirical": "3D ISM 24-pt control grid -> held-out interior midpoints RBF/RMT interpolation across RT60=0.35..0.80 s",
            "method_parametric": "Nyquist aliasing envelope above f_Nyq = c0 / (2 * grid_spacing_m)",
            "at_150hz_below_nyq": {
                "empirical_p95_deg": _row_at(150.0)["rmt_empirical_interp_phase_p95_deg"],
                "parametric_p95_deg": _row_at(150.0)["rmt_parametric_alias_phase_p95_deg"],
            },
            "at_300hz_above_nyq": {
                "empirical_p95_deg": r300["rmt_empirical_interp_phase_p95_deg"],
                "parametric_p95_deg": r300["rmt_parametric_alias_phase_p95_deg"],
            },
            "at_400hz_above_nyq": {
                "empirical_p95_deg": r400["rmt_empirical_interp_phase_p95_deg"],
                "parametric_p95_deg": r400["rmt_parametric_alias_phase_p95_deg"],
            },
        },
        "rt60_rooms_evaluated": per_room_summary,
        "scientific_conclusion": (
            "Free-field 1.5 cm geometric positioning error produces only 4.72 deg at 300 Hz, "
            "6.30 deg at 400 Hz, and 15.74 deg at 1000 Hz, so free-field displacement ALONE "
            "cannot explain a +-45 deg phase-uncertainty cutoff at 300-400 Hz. Instead, +-45 deg "
            "commissioning phase uncertainty above ~245-400 Hz arises from the COMBINATION of: "
            "(1) 3D reverberant modal spatial phase gradients near anti-resonances (ISM P95 ~"
            f"{r300['ism_3d_phase_p95_deg']:.1f}-{r400['ism_3d_phase_p95_deg']:.1f} deg at 300-400 Hz), "
            f"(2) sparse 24-pt spatial aliasing above f_Nyq={f_nyq_spatial:.1f} Hz + RMT extrapolation error "
            f"(empirical 3D ISM interpolation P95 {r300['rmt_empirical_interp_phase_p95_deg']:.1f}-"
            f"{r400['rmt_empirical_interp_phase_p95_deg']:.1f} deg; parametric envelope "
            f"{r300['rmt_parametric_alias_phase_p95_deg']:.1f}-{r400['rmt_parametric_alias_phase_p95_deg']:.1f} deg), "
            f"(3) +-0.25 sample clock offset (9.00 deg @ 400 Hz), and (4) 0.6 dB orientation + 18 dB probe SNR."
        ),
        "rows": rows,
    }
    return summary


def write_tf_uncertainty_outputs(
    output_dir: Path,
    analysis: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write `f0_tf_uncertainty_analysis.csv` and `f0_tf_uncertainty_summary.json`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    res = analysis if analysis is not None else analyze_tf_positioning_uncertainty()
    rows = res["rows"]
    csv_path = output_dir / "f0_tf_uncertainty_analysis.csv"
    if rows:
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
    json_path = output_dir / "f0_tf_uncertainty_summary.json"
    json_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return csv_path, json_path
