"""
boundary_transfer.py
Phase D (D1.1): Complex Boundary Transmission Operator T_boundary(f) & Flanking Path H_flank(f).

Models complex pressure transmission (preserving phase, coincidence, group delay, and passivity)
across a building facade aperture plus independent flanking bypass paths:
  - Complex bending/mass-law panel transmission t_panel(f, theta) with coincidence frequency f_c
  - Slit / gap acoustic leakage path t_gap(f) scaled by gap area ratio
  - Independent flanking transmission path H_flank(f) (distinct delay & phase, never collinear
    with the primary window aperture)
Explicitly verifies strict passivity |T(f)| <= 1 in ANC-OFF state (zero energy creation).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.physics.modal_solver import SPEED_OF_SOUND_DEFAULT


def complex_panel_transmission(
    freqs_hz: np.ndarray,
    surface_mass_kg_m2: float = 15.0,
    coincidence_freq_hz: float = 2100.0,
    loss_factor: float = 0.04,
    incidence_angle_deg: float = 25.0,
    rho0: float = 1.21,
    c0: float = SPEED_OF_SOUND_DEFAULT,
) -> np.ndarray:
    """
    Exact analytical complex limp/bending plate pressure transmission coefficient t(f, theta):
        t(f, theta) = 1 / [1 + (j * w * m_s * cos(theta) / (2 * rho0 * c0)) * (1 - (f/f_c)^2 * sin^4(theta) * (1 + j*eta))]
    Strictly passive: |t(f, theta)| <= 1 for all f >= 0 and loss_factor >= 0!
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    w = 2.0 * np.pi * f
    th = np.radians(float(incidence_angle_deg))
    cos_t = max(float(np.cos(th)), 0.15)
    sin4_t = float(np.sin(th) ** 4)

    # Bending stiffness ratio (f / f_c)^2 * sin^4(theta) with internal damping (1 + j*eta)
    bend = ((f / max(coincidence_freq_hz, 100.0)) ** 2) * sin4_t * (1.0 + 1j * loss_factor)
    z_norm = (1j * w * surface_mass_kg_m2 * cos_t) / (2.0 * rho0 * c0) * (1.0 - bend)
    # Real part of z_norm is >= 0 when loss_factor >= 0 -> guarantees |1 + z_norm| >= 1 -> |t| <= 1!
    return 1.0 / (1.0 + z_norm)


def build_complex_boundary_operator(
    freqs_hz: np.ndarray,
    n_patches: int,
    surface_mass_kg_m2: float = 15.0,
    coincidence_freq_hz: float = 2100.0,
    loss_factor: float = 0.04,
    gap_area_ratio: float = 0.004,
    incidence_angle_deg: float = 25.0,
    panel_thickness_m: float = 0.006,
    c0: float = SPEED_OF_SOUND_DEFAULT,
) -> dict[str, Any]:
    """
    Construct complex aperture transmission matrix T_boundary(f) of shape `(P, P, F)` combining:
      - Coherent panel transmission (with slight thickness phase delay)
      - Slit/gap bypass transmission (low-pass viscous-thermal roll-off, strictly passive)
    All paths verified strictly passive (sigma_max(T(f)) <= 1.0 + 1e-12) in OFF state.
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    F = f.size
    t_pan = complex_panel_transmission(
        f,
        surface_mass_kg_m2=surface_mass_kg_m2,
        coincidence_freq_hz=coincidence_freq_hz,
        loss_factor=loss_factor,
        incidence_angle_deg=incidence_angle_deg,
        c0=c0,
    )
    # Gap transmission (area-weighted viscous slit): strictly passive |t_gap| <= gap_area_ratio
    t_gap = float(gap_area_ratio) / (1.0 + 1j * (f / 1800.0))
    # Combine strictly passively via convex area weighting (1 - gap) * t_pan + t_gap
    t_eff = (1.0 - float(gap_area_ratio)) * t_pan + t_gap
    # Slight physical thickness group delay
    t_eff = t_eff * np.exp(-1j * 2.0 * np.pi * f * (panel_thickness_m / c0))

    T_mat = np.zeros((n_patches, n_patches, F), dtype=np.complex128)
    for p in range(n_patches):
        T_mat[p, p, :] = t_eff

    # Check strict passivity across all frequencies
    max_sv = float(np.max(np.abs(t_eff)))
    passive_tl_db = -20.0 * np.log10(np.maximum(np.abs(t_eff), 1e-12))

    return {
        "T_boundary": T_mat,
        "t_eff_diag": t_eff,
        "passive_tl_db": passive_tl_db,
        "max_singular_value_off": max_sv,
        "passivity_verified": bool(max_sv <= 1.0 + 1e-12),
    }


def build_independent_flanking_transfer(
    freqs_hz: np.ndarray,
    eval_coords: np.ndarray,
    room_dims: tuple[float, float, float],
    n_sources: int,
    flanking_tl_db: float = 32.0,
    c0: float = SPEED_OF_SOUND_DEFAULT,
) -> np.ndarray:
    """
    Build independent flanking transmission operator H_flank(f) of shape `(M, K_s, F)`
    representing structural wall/floor/ceiling bypass paths NOT passing through the primary
    window aperture (D1.1 requirement: 1–3 independent transmission paths).
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    k0 = 2.0 * np.pi * f / c0
    M = eval_coords.shape[0]
    Lx, Ly, Lz = room_dims

    # Two independent structural flanking radiation centers (ceiling junction + side masonry wall)
    flank_pts = np.array([
        [0.45 * Lx, 0.05, 0.92 * Lz],
        [0.35 * Lx, Ly - 0.05, 0.50 * Lz],
    ], dtype=np.float64)

    amp_flank = 10.0 ** (-float(flanking_tl_db) / 20.0)
    H_flank = np.zeros((M, n_sources, f.size), dtype=np.complex128)
    for s_idx in range(n_sources):
        fp = flank_pts[s_idx % flank_pts.shape[0]]
        dist = np.maximum(np.linalg.norm(eval_coords - fp[None, :], axis=1), 0.25)
        # Structural travel delay (slower bending wave ~ 120 m/s over ~1.5 m -> ~12.5 ms) + air path
        tau_struct = 0.004 + 0.002 * s_idx
        H_flank[:, s_idx, :] = (
            amp_flank
            * (1.0 / np.sqrt(dist[:, None]))
            * np.exp(-1j * (k0[None, :] * dist[:, None] + 2.0 * np.pi * f[None, :] * tau_struct))
        )
    return H_flank
