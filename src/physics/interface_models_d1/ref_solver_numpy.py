"""
ref_solver_numpy.py
Phase D.1 (D1.5 — 100% Independent Pure NumPy/SciPy Reference Helmholtz + Robin BC Solver):
  Shares ZERO discretization code with `scikit-fem`!
  Uses a 2nd-order 5-point structured Cartesian finite-difference stencil with exact 2nd-order
  central ghost-node elimination for the Robin impedance boundary condition:
      dp/dn + j * k * beta_w * p = g_bnd   on dOmega = d([0, Lx] x [0, Ly])
  Used strictly to cross-verify our primary `scikit-fem==12.0.2` FEM solver on compatible
  acoustic fixtures (mandatory tolerances: <= 0.5 dB global attenuation diff & <= 5 pp coverage diff).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from src.physics.interface_models_d1.fem_primary_skfem import (
    RHO0_DEFAULT,
    Helmholtz2DFEMSkfem,
    rt60_to_wall_admittance,
)
from src.physics.modal_solver import SPEED_OF_SOUND_DEFAULT


class Helmholtz2DFDReferenceNumpy:
    """
    Independent 2nd-order finite-difference + ghost-node Robin Helmholtz reference solver
    written strictly in pure NumPy/SciPy (ZERO scikit-fem dependency!).
    """

    def __init__(
        self,
        Lx: float,
        Ly: float,
        beta_wall: float,
        h_target_m: float = 0.06,
        c0: float = SPEED_OF_SOUND_DEFAULT,
        rho0: float = RHO0_DEFAULT,
    ):
        self.Lx = float(Lx)
        self.Ly = float(Ly)
        self.beta_wall = float(beta_wall)
        self.c0 = float(c0)
        self.rho0 = float(rho0)

        self.nx = max(12, int(np.ceil(self.Lx / h_target_m)) + 1)
        self.ny = max(12, int(np.ceil(self.Ly / h_target_m)) + 1)
        self.xs = np.linspace(0.0, self.Lx, self.nx)
        self.ys = np.linspace(0.0, self.Ly, self.ny)
        self.hx = float(self.xs[1] - self.xs[0])
        self.hy = float(self.ys[1] - self.ys[0])
        self.n_nodes = self.nx * self.ny

    def _idx(self, ix: int, iy: int) -> int:
        return ix * self.ny + iy

    def _build_operator(self, k: float) -> sp.csc_matrix:
        """
        Assemble the exact symmetric cell-volume weighted 2nd-order FD + ghost-node Robin matrix:
        Multiplying each row (ix, iy) by its cell area `wx * wy` (where boundary nodes carry half-width
        `wx = hx/2` or `wy = hy/2`) produces an exact finite-volume / FD weak system whose RHS
        integrals match physical line/point sources directly in SI!
        """
        inv_hx2 = 1.0 / (self.hx ** 2)
        inv_hy2 = 1.0 / (self.hy ** 2)
        jk_beta = 1j * k * self.beta_wall

        rows: list[int] = []
        cols: list[int] = []
        vals: list[complex] = []

        for ix in range(self.nx):
            wx = 0.5 * self.hx if (ix == 0 or ix == self.nx - 1) else self.hx
            for iy in range(self.ny):
                wy = 0.5 * self.hy if (iy == 0 or iy == self.ny - 1) else self.hy
                area = wx * wy
                r = self._idx(ix, iy)
                diag = area * (2.0 * inv_hx2 + 2.0 * inv_hy2 - k ** 2)

                # X-neighbors with exact ghost-node Robin elimination
                if ix == 0:
                    # Ghost node p[-1] = p[1] - 2*hx*(j*k*beta*p[0] - g_0)
                    # - (p[-1] - 2*p[0] + p[1]) / hx^2 = (2*p[0] - 2*p[1]) / hx^2 + (2/hx)*(j*k*beta*p[0] - g_0)
                    # Multiplied by area = (hx/2)*wy -> coeff of j*k*beta*p[0] is wy (EXACT boundary length!)
                    rows.append(r); cols.append(self._idx(1, iy)); vals.append(-2.0 * area * inv_hx2)
                    diag += jk_beta * wy
                elif ix == self.nx - 1:
                    rows.append(r); cols.append(self._idx(self.nx - 2, iy)); vals.append(-2.0 * area * inv_hx2)
                    diag += jk_beta * wy
                else:
                    rows.append(r); cols.append(self._idx(ix - 1, iy)); vals.append(-area * inv_hx2)
                    rows.append(r); cols.append(self._idx(ix + 1, iy)); vals.append(-area * inv_hx2)

                # Y-neighbors with exact ghost-node Robin elimination
                if iy == 0:
                    rows.append(r); cols.append(self._idx(ix, 1)); vals.append(-2.0 * area * inv_hy2)
                    diag += jk_beta * wx
                elif iy == self.ny - 1:
                    rows.append(r); cols.append(self._idx(ix, self.ny - 2)); vals.append(-2.0 * area * inv_hy2)
                    diag += jk_beta * wx
                else:
                    rows.append(r); cols.append(self._idx(ix, iy - 1)); vals.append(-area * inv_hy2)
                    rows.append(r); cols.append(self._idx(ix, iy + 1)); vals.append(-area * inv_hy2)

                rows.append(r); cols.append(r); vals.append(diag)

        return sp.csc_matrix((vals, (rows, cols)), shape=(self.n_nodes, self.n_nodes), dtype=np.complex128)

    def _interp_eval(self, p_grid: np.ndarray, eval_xy: np.ndarray) -> np.ndarray:
        """Exact bilinear interpolation on structured (nx, ny, K) field."""
        M = eval_xy.shape[0]
        K = p_grid.shape[2]
        out = np.zeros((M, K), dtype=np.complex128)
        for m in range(M):
            x = float(np.clip(eval_xy[m, 0], 0.0, self.Lx))
            y = float(np.clip(eval_xy[m, 1], 0.0, self.Ly))
            ix = min(int(x / self.hx), self.nx - 2)
            iy = min(int(y / self.hy), self.ny - 2)
            tx = (x - self.xs[ix]) / self.hx
            ty = (y - self.ys[iy]) / self.hy
            out[m] = (
                (1.0 - tx) * (1.0 - ty) * p_grid[ix, iy]
                + tx * (1.0 - ty) * p_grid[ix + 1, iy]
                + (1.0 - tx) * ty * p_grid[ix, iy + 1]
                + tx * ty * p_grid[ix + 1, iy + 1]
            )
        return out

    def solve_frequency(
        self,
        freq_hz: float,
        aperture_y_span: tuple[float, float],
        source_angles_deg: tuple[float, ...],
        actuator_xy: np.ndarray,
        eval_xy: np.ndarray,
    ) -> dict[str, Any]:
        k = 2.0 * np.pi * float(freq_hz) / self.c0
        w_ang = 2.0 * np.pi * float(freq_hz)
        A = self._build_operator(k)
        lu = spla.splu(A)

        y_c = 0.5 * (aperture_y_span[0] + aperture_y_span[1])
        y0, y1 = aperture_y_span
        K_s = len(source_angles_deg)
        p_prim_grid = np.zeros((self.nx, self.ny, K_s), dtype=np.complex128)
        for s_idx, ang_deg in enumerate(source_angles_deg):
            ky = k * np.sin(np.radians(float(ang_deg)))
            rhs = np.zeros(self.n_nodes, dtype=np.complex128)
            for iy in range(self.ny):
                y = float(self.ys[iy])
                seg_lo = max(y - 0.5 * self.hy, y0, 0.0)
                seg_hi = min(y + 0.5 * self.hy, y1, self.Ly)
                w_len = max(0.0, seg_hi - seg_lo)
                if w_len > 0.0:
                    rhs[self._idx(0, iy)] = (-1j * w_ang * self.rho0 * 1e-3) * w_len * np.exp(-1j * ky * (y - y_c))
            p_prim_grid[:, :, s_idx] = lu.solve(rhs).reshape(self.nx, self.ny)

        B = actuator_xy.shape[0]
        p_act_grid = np.zeros((self.nx, self.ny, B), dtype=np.complex128)
        for b in range(B):
            ax, ay = float(actuator_xy[b, 0]), float(actuator_xy[b, 1])
            rhs = np.zeros(self.n_nodes, dtype=np.complex128)
            amp = -1j * w_ang * self.rho0 * 1e-3
            if ax <= 0.15:
                a0, a1 = ay - 0.045, ay + 0.045
                for iy in range(self.ny):
                    y = float(self.ys[iy])
                    seg_lo = max(y - 0.5 * self.hy, a0, 0.0)
                    seg_hi = min(y + 0.5 * self.hy, a1, self.Ly)
                    w_len = max(0.0, seg_hi - seg_lo)
                    if w_len > 0.0:
                        rhs[self._idx(0, iy)] = amp * w_len
            else:
                x = float(np.clip(ax, 0.0, self.Lx))
                y = float(np.clip(ay, 0.0, self.Ly))
                ix = min(int(x / self.hx), self.nx - 2)
                iy = min(int(y / self.hy), self.ny - 2)
                tx = (x - self.xs[ix]) / self.hx
                ty = (y - self.ys[iy]) / self.hy
                rhs[self._idx(ix, iy)] += amp * (1.0 - tx) * (1.0 - ty)
                rhs[self._idx(ix + 1, iy)] += amp * tx * (1.0 - ty)
                rhs[self._idx(ix, iy + 1)] += amp * (1.0 - tx) * ty
                rhs[self._idx(ix + 1, iy + 1)] += amp * tx * ty
            p_act_grid[:, :, b] = lu.solve(rhs).reshape(self.nx, self.ny)

        return {
            "freq_hz": float(freq_hz),
            "H_prim_eval": self._interp_eval(p_prim_grid, eval_xy),
            "G_act_eval": self._interp_eval(p_act_grid, eval_xy),
            "n_nodes": self.n_nodes,
        }


def cross_verify_skfem_vs_numpy_reference(
    Lx: float = 4.4,
    Ly: float = 3.6,
    rt60_s: float = 0.45,
    aperture_y_span: tuple[float, float] = (1.1, 2.5),
    freqs_hz: tuple[float, ...] = (60.0, 150.0, 350.0, 700.0),
    h_target_m: float = 0.06,
    n_actuators: int = 8,
    reg_rel: float = 1e-3,
) -> dict[str, Any]:
    """
    Mandatory D1.5 cross-solver verification:
      Compares primary `scikit-fem==12.0.2` P1 FEM solver vs independent pure NumPy/SciPy
      ghost-node FD Helmholtz solver on the IDENTICAL room, wall admittance, aperture, and actuators.
      Passes strictly when `|Delta_L_fem - Delta_L_fd| <= 0.5 dB` and `|Cov10_fem - Cov10_fd| <= 5.0 pp`!
    """
    beta_w = rt60_to_wall_admittance((Lx, Ly, 2.7), rt60_s)
    ys_act = np.linspace(aperture_y_span[0], aperture_y_span[1], n_actuators)
    act_xy = np.column_stack([np.full(n_actuators, 0.12), ys_act])
    ex = np.linspace(0.45, Lx - 0.35, 14)
    ey = np.linspace(0.35, Ly - 0.35, 12)
    eval_xy = np.array([[x, y] for y in ey for x in ex], dtype=np.float64)
    angles = (-25.0, 15.0)

    fem = Helmholtz2DFEMSkfem(Lx, Ly, beta_wall=beta_w, h_target_m=h_target_m)
    fd = Helmholtz2DFDReferenceNumpy(Lx, Ly, beta_wall=beta_w, h_target_m=h_target_m)

    def _run_solver(slv: Any) -> dict[str, Any]:
        e_off_pt = np.zeros(eval_xy.shape[0], dtype=np.float64)
        e_on_pt = np.zeros(eval_xy.shape[0], dtype=np.float64)
        per_f: dict[str, float] = {}
        for f_hz in freqs_hz:
            sol = slv.solve_frequency(f_hz, aperture_y_span, angles, act_xy, eval_xy)
            H = sol["H_prim_eval"]
            G = sol["G_act_eval"]
            GhG = G.conj().T @ G
            lam = float(reg_rel) * max(float(np.real(np.trace(GhG))) / max(n_actuators, 1), 1e-24)
            U = -np.linalg.solve(GhG + lam * np.eye(n_actuators), G.conj().T @ H)
            R = H + G @ U
            eo = np.sum(np.abs(H) ** 2, axis=1)
            er = np.sum(np.abs(R) ** 2, axis=1)
            e_off_pt += eo
            e_on_pt += er
            per_f[f"{int(f_hz)}Hz"] = round(float(10.0 * np.log10(max(float(np.mean(eo)), 1e-30) / max(float(np.mean(er)), 1e-30))), 4)
        dl_g = float(10.0 * np.log10(max(float(np.mean(e_off_pt)), 1e-30) / max(float(np.mean(e_on_pt)), 1e-30)))
        pt_dl = 10.0 * np.log10(np.maximum(e_off_pt, 1e-30) / np.maximum(e_on_pt, 1e-30))
        cov10 = float(100.0 * np.mean(pt_dl >= 10.0))
        return {
            "global_active_atten_db": round(dl_g, 4),
            "cov10_pct": round(cov10, 2),
            "per_freq_atten_db": per_f,
        }

    r_fem = _run_solver(fem)
    r_fd = _run_solver(fd)
    diff_db = abs(r_fem["global_active_atten_db"] - r_fd["global_active_atten_db"])
    diff_cov = abs(r_fem["cov10_pct"] - r_fd["cov10_pct"])
    return {
        "primary_fem_skfem": r_fem,
        "reference_fd_numpy": r_fd,
        "global_atten_diff_db": round(diff_db, 4),
        "cov10_diff_pp": round(diff_cov, 2),
        "tolerance_db": 0.5,
        "tolerance_cov_pp": 5.0,
        "passed": bool(diff_db <= 0.5 and diff_cov <= 5.0),
    }
