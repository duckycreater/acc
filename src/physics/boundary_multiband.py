"""
boundary_multiband.py
Phase C.2 (C2-B.2): Frequency-Dependent Passive Boundary Envelope, Multi-Channel Hybrid
Topology Generator (4 to 32 Independent Channels), Wavelength/Grid Convergence Audit, and
L1 Modal vs L2 ISM Complex Transfer Cross-Validation.

Explicitly separates physical bar count from independent actuator channel count, and
annotates physical model limitations (lumped aperture + flanking TL approximation; no 3D
structural FEM vibro-acoustics).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyroomacoustics as pra

from src.physics.modal_solver import AnalyticalModalSolver, RoomSpec, SPEED_OF_SOUND_DEFAULT


def interpolate_envelope_tl_db(
    freqs_hz: np.ndarray,
    tl_table: dict[str, list[float]],
    flanking_limit_db: float = 32.0,
    sensitivity_offset_db: float = 0.0,
) -> np.ndarray:
    """Log-frequency interpolation of passive boundary Transmission Loss [dB], capped by flanking limit."""
    f = np.maximum(np.asarray(freqs_hz, dtype=np.float64), 10.0)
    f_ref = np.asarray(tl_table["freqs_hz"], dtype=np.float64)
    tl_ref = np.asarray(tl_table["tl_db"], dtype=np.float64)
    tl_interp = np.interp(np.log10(f), np.log10(f_ref), tl_ref) + float(sensitivity_offset_db)
    return np.clip(tl_interp, 0.0, float(flanking_limit_db))


def generate_hybrid_candidate_positions(
    room: RoomSpec,
    candidate_spec: dict[str, Any],
) -> np.ndarray:
    """
    Generate physically feasible 3D independent actuator channel coordinates (C x 3) inside `room`
    for Track B topology search (`4, 6, 8, 12, 16, 24, 32` independent channels).
    Respects wall offset (>= 0.10 m) and realistic mounting around primary window/door aperture
    plus optional distributed room/corner modal channels.
    """
    Lx, Ly, Lz = room.dimensions_m
    ap_x, ap_y, ap_z = room.primary_aperture_m
    C = int(candidate_spec["n_independent_channels"])
    fam = str(candidate_spec["family"])

    # Aperture frame span around primary opening on x = 0.12 m wall
    y_span = min(0.70 * Ly, 2.2)
    z_span = min(0.65 * Lz, 1.8)
    y0 = max(0.25, ap_y - 0.5 * y_span)
    y1 = min(Ly - 0.25, ap_y + 0.5 * y_span)
    z0 = max(0.30, ap_z - 0.5 * z_span)
    z1 = min(Lz - 0.25, ap_z + 0.5 * z_span)

    def _perimeter_ring(n_pts: int, asym: bool = False) -> np.ndarray:
        if n_pts <= 0:
            return np.zeros((0, 3), dtype=np.float64)
        # Distribute around perimeter of aperture frame (left, top, right, bottom)
        angles = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
        if asym:
            angles = angles + 0.27  # golden-ratio-like asymmetric offset breaking mirror nodal symmetry
        pts = []
        for th in angles:
            cy, cz = np.cos(th), np.sin(th)
            # Project unit circle onto rectangle perimeter
            s = 1.0 / max(abs(cy), abs(cz), 1e-6)
            py = 0.5 * (y0 + y1) + 0.5 * (y1 - y0) * np.clip(cy * s, -1.0, 1.0)
            pz = 0.5 * (z0 + z1) + 0.5 * (z1 - z0) * np.clip(cz * s, -1.0, 1.0)
            pts.append([0.12, float(py), float(pz)])
        return np.array(pts, dtype=np.float64)

    if fam == "boundary_frame":
        return _perimeter_ring(C, asym=False)
    if fam == "boundary_frame_asym":
        return _perimeter_ring(C, asym=True)

    # `hybrid_boundary_modal`: combine dense boundary aperture array + room-corner/wall modal drivers
    if C <= 8:
        n_modal = 2
    elif C <= 16:
        n_modal = 4
    else:
        n_modal = 8
    n_bound = C - n_modal

    # Dense boundary array: perimeter + inner frame grid for >= 12 boundary channels
    if n_bound <= 12:
        pts_bound = _perimeter_ring(n_bound, asym=True)
    else:
        n_perim = min(16, n_bound)
        pts_p = _perimeter_ring(n_perim, asym=True)
        n_in = n_bound - n_perim
        ys_in = np.linspace(y0 + 0.25 * (y1 - y0), y1 - 0.25 * (y1 - y0), max(2, int(np.ceil(np.sqrt(n_in)))))
        zs_in = np.linspace(z0 + 0.25 * (z1 - z0), z1 - 0.25 * (z1 - z0), max(2, int(np.ceil(n_in / max(len(ys_in), 1)))))
        inner = [[0.14, float(yy), float(zz)] for yy in ys_in for zz in zs_in][:n_in]
        pts_bound = np.vstack([pts_p, np.array(inner, dtype=np.float64)]) if inner else pts_p

    # Corner & opposite-wall modal control actuators
    modal_pool = np.array([
        [Lx - 0.20, 0.25, 0.45],
        [Lx - 0.20, Ly - 0.25, 0.45],
        [Lx - 0.20, 0.25, Lz - 0.40],
        [Lx - 0.20, Ly - 0.25, Lz - 0.40],
        [0.50 * Lx, 0.15, 0.45],
        [0.50 * Lx, Ly - 0.15, 0.45],
        [0.50 * Lx, 0.15, Lz - 0.40],
        [0.50 * Lx, Ly - 0.15, Lz - 0.40],
    ], dtype=np.float64)
    return np.vstack([pts_bound, modal_pool[:n_modal]])


def audit_wavelength_and_grid_convergence(
    room: RoomSpec,
    freqs_hz: list[float] = [80.0, 250.0, 500.0, 1000.0],
    c_m_s: float = SPEED_OF_SOUND_DEFAULT,
) -> list[dict[str, Any]]:
    """
    C2-B.2 Wavelength & Spatial Grid Density Audit (lambda = c / f):
      Checks whether the 10x10x3 validation grid meets Nyquist spatial sampling (dx <= lambda/4)
      at each frequency band, flagging high-frequency undersampling honestly!
    """
    Lx, Ly, Lz = room.dimensions_m
    dx = (Lx - 0.70) / 9.0
    dy = (Ly - 0.70) / 9.0
    dz = (1.55 - 0.90) / 2.0
    d_max = max(dx, dy, dz)

    rows = []
    for f in freqs_hz:
        lam = c_m_s / f
        pts_per_lam = lam / d_max
        rows.append({
            "freq_hz": f,
            "wavelength_m": round(lam, 4),
            "half_wavelength_m": round(0.5 * lam, 4),
            "grid_max_spacing_m": round(d_max, 4),
            "pts_per_wavelength": round(pts_per_lam, 2),
            "nyquist_spatial_ok_ge_4": bool(pts_per_lam >= 4.0),
            "required_grid_spacing_m": round(lam / 4.0, 4),
        })
    return rows


def validate_l1_modal_vs_l2_ism_transfer(
    room: RoomSpec,
    src_pos: np.ndarray,
    mic_pos: np.ndarray,
    freqs_hz: np.ndarray | None = None,
    fs_ism: int = 8000,
    rir_len_s: float = 0.25,
) -> dict[str, Any]:
    """
    C2-B.2 Physics Cross-Validation: compares L1 Analytical Modal Solver vs L2 Enhanced ISM
    complex transfer magnitude correlation across 50–300 Hz and checks RIR energy retention
    across 160 ms vs 250 ms truncation!
    """
    if freqs_hz is None:
        freqs_hz = np.linspace(50.0, 300.0, 51)
    solver = AnalyticalModalSolver(room, f_max_modes_hz=450.0)
    H_l1 = solver.transfer_matrix(
        np.atleast_2d(mic_pos), np.atleast_2d(src_pos), freqs_hz
    )[:, 0, 0]  # (F,)

    absorption, _ = pra.inverse_sabine(room.rt60_s, list(room.dimensions_m))
    sb = pra.ShoeBox(list(room.dimensions_m), fs=fs_ism, materials=pra.Material(absorption), max_order=10)
    sb.add_source(src_pos.tolist())
    sb.add_microphone_array(np.atleast_2d(mic_pos).T)
    sb.compute_rir()
    rir_full = np.asarray(sb.rir[0][0], dtype=np.float64)
    n_160 = min(int(0.16 * fs_ism), rir_full.size)
    n_250 = min(int(rir_len_s * fs_ism), rir_full.size)
    e_tot = max(float(np.sum(rir_full ** 2)), 1e-24)
    ret_160_pct = float(np.sum(rir_full[:n_160] ** 2) / e_tot * 100.0)
    ret_250_pct = float(np.sum(rir_full[:n_250] ** 2) / e_tot * 100.0)

    # Evaluate ISM transfer at exact `freqs_hz` via direct DFT
    t_idx = np.arange(n_250) / fs_ism
    H_l2 = np.array([np.sum(rir_full[:n_250] * np.exp(-1j * 2.0 * np.pi * f * t_idx)) for f in freqs_hz])
    mag1 = 20.0 * np.log10(np.maximum(np.abs(H_l1), 1e-12))
    mag2 = 20.0 * np.log10(np.maximum(np.abs(H_l2), 1e-12))
    corr = float(np.corrcoef(mag1, mag2)[0, 1])

    return {
        "room_id": room.room_id,
        "rt60_s": room.rt60_s,
        "fs_ism_hz": fs_ism,
        "l1_vs_l2_mag_db_corr_50_300hz": round(corr, 4),
        "rir_energy_retained_160ms_pct": round(ret_160_pct, 2),
        "rir_energy_retained_250ms_pct": round(ret_250_pct, 2),
        "model_limitation_note": "ISM assumes specular ShoeBox boundaries; structural flanking & diffraction are modeled via lumped TL envelope.",
    }
