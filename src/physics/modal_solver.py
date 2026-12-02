"""
modal_solver.py
Level 1 — Analytical Rectangular-Room Modal Solver (Green's Function) for AAS-Bar V4.1.

Physical SI formulation for rigid-walled rectangular enclosure (Lx, Ly, Lz) with weak
uniform modal damping consistent with RT60:
    omega_n = pi * c * sqrt((nx/Lx)^2 + (ny/Ly)^2 + (nz/Lz)^2)
    delta_n = 3 * ln(10) / RT60   [1/s]
    phi_n(r) = sqrt(eps_nx * eps_ny * eps_nz) * cos(kx*x) * cos(ky*y) * cos(kz*z)

Pressure transfer function from monopole volume acceleration A_s = j*omega*U_s [m^3/s^2]
at source r_s to receiver r_m [Pa / (m^3/s^2)]:
    H(r_m, r_s; omega) = (rho0 * c^2 / V) * sum_n [ phi_n(r_m) * phi_n(r_s) / (omega_n^2 - omega^2 + 2j * delta_n * omega) ]

Properties guaranteed analytically:
  - Exact SI units: [Pa] when multiplied by volume acceleration A_s [m^3/s^2]
  - Exact acoustic reciprocity: H(r_m, r_s; omega) == H(r_s, r_m; omega)
  - Exact linear superposition across multiple sources
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

SPEED_OF_SOUND_DEFAULT = 343.0
AIR_DENSITY_DEFAULT = 1.204


@dataclass(frozen=True)
class RoomSpec:
    room_id: str
    name: str
    dimensions_m: tuple[float, float, float]
    rt60_s: float
    primary_aperture_m: tuple[float, float, float]
    held_out: bool = False
    is_v40_baseline: bool = False

    @property
    def volume_m3(self) -> float:
        lx, ly, lz = self.dimensions_m
        return float(lx * ly * lz)

    @property
    def schroeder_hz(self) -> float:
        return float(2000.0 * np.sqrt(self.rt60_s / self.volume_m3))


def room_spec_from_config(room_id: str, entry: dict[str, Any]) -> RoomSpec:
    dims = tuple(float(x) for x in entry["dimensions_m"])
    if "primary_aperture_m" in entry:
        ap = tuple(float(x) for x in entry["primary_aperture_m"])
    else:
        rel = entry["primary_aperture_rel"]
        ap = (
            float(np.clip(rel[0] * dims[0], 0.05, dims[0] - 0.05)),
            float(np.clip(rel[1] * dims[1], 0.05, dims[1] - 0.05)),
            float(np.clip(rel[2] * dims[2], 0.05, dims[2] - 0.05)),
        )
    return RoomSpec(
        room_id=room_id,
        name=str(entry.get("name", room_id)),
        dimensions_m=dims,  # type: ignore[arg-type]
        rt60_s=float(entry["rt60_s"]),
        primary_aperture_m=ap,  # type: ignore[arg-type]
        held_out=bool(entry.get("held_out", False)),
        is_v40_baseline=bool(entry.get("is_v40_baseline", False)),
    )


class AnalyticalModalSolver:
    """Vectorized Level 1 analytical eigenmode solver for rectangular rooms."""

    def __init__(
        self,
        room: RoomSpec,
        f_max_modes_hz: float = 500.0,
        c: float = SPEED_OF_SOUND_DEFAULT,
        rho0: float = AIR_DENSITY_DEFAULT,
        include_dc_mode: bool = True,
    ):
        self.room = room
        self.c = float(c)
        self.rho0 = float(rho0)
        self.f_max_modes_hz = float(f_max_modes_hz)
        self.lx, self.ly, self.lz = room.dimensions_m
        self.volume = room.volume_m3
        # Sabine/modal decay rate delta = 3 * ln(10) / RT60 (consistent with -60 dB in RT60)
        self.delta_n = float(3.0 * np.log(10.0) / room.rt60_s)

        self._build_modes(include_dc_mode=include_dc_mode)

    def _build_modes(self, include_dc_mode: bool) -> None:
        nx_max = int(np.ceil(2.0 * self.f_max_modes_hz * self.lx / self.c)) + 1
        ny_max = int(np.ceil(2.0 * self.f_max_modes_hz * self.ly / self.c)) + 1
        nz_max = int(np.ceil(2.0 * self.f_max_modes_hz * self.lz / self.c)) + 1

        modes_ijk: list[tuple[int, int, int]] = []
        freqs_list: list[float] = []
        norm_list: list[float] = []

        for nx in range(nx_max):
            for ny in range(ny_max):
                for nz in range(nz_max):
                    if not include_dc_mode and (nx == 0 and ny == 0 and nz == 0):
                        continue
                    f_n = 0.5 * self.c * np.sqrt(
                        (nx / self.lx) ** 2 + (ny / self.ly) ** 2 + (nz / self.lz) ** 2
                    )
                    if f_n <= self.f_max_modes_hz:
                        modes_ijk.append((nx, ny, nz))
                        freqs_list.append(float(f_n))
                        eps = (1.0 if nx == 0 else 2.0) * (1.0 if ny == 0 else 2.0) * (1.0 if nz == 0 else 2.0)
                        norm_list.append(float(np.sqrt(eps)))

        order = np.argsort(freqs_list)
        self.mode_indices = np.array([modes_ijk[i] for i in order], dtype=np.int32)
        self.mode_freqs_hz = np.array([freqs_list[i] for i in order], dtype=np.float64)
        self.omega_n = 2.0 * np.pi * self.mode_freqs_hz
        self.mode_norms = np.array([norm_list[i] for i in order], dtype=np.float64)

        self.kx = np.pi * self.mode_indices[:, 0] / self.lx
        self.ky = np.pi * self.mode_indices[:, 1] / self.ly
        self.kz = np.pi * self.mode_indices[:, 2] / self.lz
        self.n_modes = int(len(self.mode_freqs_hz))

    def eval_eigenfunctions(self, coords: np.ndarray) -> np.ndarray:
        """
        Evaluate orthonormalized room eigenfunctions phi_n(r) at P coordinates.

        Parameters
        ----------
        coords : (P, 3) array of [x, y, z] positions in meters.

        Returns
        -------
        phi : (P, N_modes) float64 array.
        """
        pts = np.atleast_2d(np.asarray(coords, dtype=np.float64))
        if pts.shape[1] != 3:
            raise ValueError(f"Expected coords shape (P, 3), got {pts.shape}")
        cx = np.cos(pts[:, 0:1] * self.kx[None, :])
        cy = np.cos(pts[:, 1:2] * self.ky[None, :])
        cz = np.cos(pts[:, 2:3] * self.kz[None, :])
        return (cx * cy * cz) * self.mode_norms[None, :]

    def transfer_matrix(
        self,
        receiver_coords: np.ndarray,
        source_coords: np.ndarray,
        freqs_hz: np.ndarray,
    ) -> np.ndarray:
        """
        Compute complex acoustic transfer matrix H(f) of shape (F, M, B) in SI units
        [Pa / (m^3/s^2)], mapping monopole volume acceleration A_s(f) at B sources
        to complex acoustic pressure p(f) at M receiver positions.
        """
        freqs = np.atleast_1d(np.asarray(freqs_hz, dtype=np.float64))
        omega = 2.0 * np.pi * freqs  # (F,)

        phi_r = self.eval_eigenfunctions(receiver_coords)  # (M, N)
        phi_s = self.eval_eigenfunctions(source_coords)    # (B, N)

        # Modal denominator: (F, N) = omega_n^2 - omega^2 + 2j * delta_n * omega
        denom = (
            self.omega_n[None, :] ** 2
            - omega[:, None] ** 2
            + 2j * self.delta_n * omega[:, None]
        )
        # Protect DC mode at f=0 if queried
        denom = np.where(np.abs(denom) < 1e-18, 1e-18 + 0j, denom)
        modal_gain = (self.rho0 * (self.c ** 2) / self.volume) / denom  # (F, N)

        # H[f, m, b] = sum_n modal_gain[f, n] * phi_r[m, n] * phi_s[b, n]
        H = np.einsum("fn,mn,bn->fmb", modal_gain, phi_r, phi_s, optimize=True)
        return H

    def list_modes_in_band(self, f_min_hz: float = 50.0, f_max_hz: float = 300.0) -> list[dict[str, Any]]:
        """Return sorted analytical modes within [f_min_hz, f_max_hz]."""
        mask = (self.mode_freqs_hz >= f_min_hz) & (self.mode_freqs_hz <= f_max_hz)
        out: list[dict[str, Any]] = []
        for idx in np.where(mask)[0]:
            nx, ny, nz = (int(v) for v in self.mode_indices[idx])
            n_nz = int(nx > 0) + int(ny > 0) + int(nz > 0)
            m_type = ["dc", "axial", "tangential", "oblique"][n_nz]
            out.append(
                {
                    "freq_hz": round(float(self.mode_freqs_hz[idx]), 3),
                    "indices": [nx, ny, nz],
                    "type": m_type,
                }
            )
        return out

    def analyze_modal_coupling(
        self,
        primary_source: np.ndarray,
        bar_coords: np.ndarray,
        band_hz: tuple[float, float] = (80.0, 250.0),
        nodal_threshold: float = 0.20,
    ) -> dict[str, Any]:
        """
        Evaluate which modes in `band_hz` are strongly excited by the primary source
        and which are weakly coupled (near pressure nodes) to the secondary bar array.
        """
        phi_p = np.abs(self.eval_eigenfunctions(np.atleast_2d(primary_source))[0])  # (N,)
        phi_b = np.abs(self.eval_eigenfunctions(bar_coords))                       # (B, N)
        # Normalize each mode's eigenfunction amplitude by its peak norm sqrt(eps)
        norm_p = phi_p / np.maximum(self.mode_norms, 1e-12)
        norm_b_max = np.max(phi_b, axis=0) / np.maximum(self.mode_norms, 1e-12)
        norm_b_rms = np.sqrt(np.mean(phi_b ** 2, axis=0)) / np.maximum(self.mode_norms, 1e-12)

        mask = (self.mode_freqs_hz >= band_hz[0]) & (self.mode_freqs_hz <= band_hz[1])
        idxs = np.where(mask)[0]
        excited = [i for i in idxs if norm_p[i] >= nodal_threshold]
        uncontrollable = [i for i in excited if norm_b_max[i] < nodal_threshold]

        return {
            "band_hz": [float(band_hz[0]), float(band_hz[1])],
            "total_modes_in_band": int(len(idxs)),
            "strongly_excited_modes": int(len(excited)),
            "uncontrollable_excited_modes": int(len(uncontrollable)),
            "mean_bar_max_coupling_on_excited": round(
                float(np.mean([norm_b_max[i] for i in excited])) if excited else 0.0, 4
            ),
            "mean_bar_rms_coupling_on_excited": round(
                float(np.mean([norm_b_rms[i] for i in excited])) if excited else 0.0, 4
            ),
            "uncontrollable_mode_list": [
                {
                    "freq_hz": round(float(self.mode_freqs_hz[i]), 2),
                    "indices": [int(v) for v in self.mode_indices[i]],
                    "primary_coupling": round(float(norm_p[i]), 3),
                    "max_bar_coupling": round(float(norm_b_max[i]), 3),
                }
                for i in uncontrollable[:15]
            ],
        }
