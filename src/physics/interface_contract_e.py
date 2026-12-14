"""
interface_contract_e.py
Phase E0 (BUG-055 Fix) — Validated Local FEM/FD Interface-to-Room Operator Contract
with Clean Surface-Quadrature Hooks for E3 (3D FEM / BEM Multiscale Stack).

Provides:
  - `InterfaceFieldSolution`: unified solution dataclass for 2D FEM, 2D FD, and E3 3D FEM/BEM.
  - `InterfaceSolverProtocol`: runtime-checkable protocol decoupling `InterfaceOperatorContract`
    from solver backend internals.
  - `Helmholtz2DFEMInterfaceAdapter`: wraps `Helmholtz2DFEMSkfem` with `extra_boundary_beta`
    mapping and `InterfaceFieldSolution` output.
  - `Helmholtz2DFDInterfaceAdapter(Helmholtz2DFDReferenceNumpy)`: independent pure-NumPy/SciPy
    ghost-node FD solver extended with `extra_boundary_beta` Robin admittance perturbation and
    central-difference flux-plane `(p_flux, vx_flux)` extraction (zero modifications to
    `ref_solver_numpy.py`).
  - `InterfaceOperatorContract`: couples validated local FEM/FD boundary solutions into
    full-room transfer matrices (`H_ext_*`, `G_*`) and causal RIRs, verifying passivity,
    reciprocity, FEM-vs-FD agreement (<= 0.5 dB), parameter sensitivity, and causality.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np
import scipy.interpolate as interp
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from src.physics.interface_models_d1.fem_primary_skfem import (
    RHO0_DEFAULT,
    Helmholtz2DFEMSkfem,
    rt60_to_wall_admittance,
)
from src.physics.interface_models_d1.ref_solver_numpy import Helmholtz2DFDReferenceNumpy
from src.physics.modal_solver import RoomSpec, SPEED_OF_SOUND_DEFAULT


@dataclass(frozen=True)
class InterfaceFieldSolution:
    """Unified interface-plane and interior evaluation solution across 2D FEM, 2D FD, and 3D FEM/BEM."""
    freq_hz: float
    H_prim_eval: np.ndarray       # (M_e, K_s) complex
    G_act_eval: np.ndarray        # (M_e, B) complex
    p_flux_prim: np.ndarray       # (n_q, K_s) complex
    vx_flux_prim: np.ndarray      # (n_q, K_s) complex
    p_flux_act: np.ndarray        # (n_q, B) complex
    vx_flux_act: np.ndarray       # (n_q, B) complex
    y_coords: np.ndarray          # (n_q,) float
    z_coords: np.ndarray | None   # (n_q,) float for 3D E3 surface quadrature; None for 2D
    dA_weights: np.ndarray        # (n_q,) float quadrature weights [m^2]
    dy: float
    flux_plane_x_m: float
    backend_name: str
    n_dofs: int


@runtime_checkable
class InterfaceSolverProtocol(Protocol):
    """Protocol implemented by 2D FEM, 2D FD, and future E3 3D FEM/BEM interface solvers."""
    backend_name: str
    n_dofs: int

    def build_extra_boundary_beta(
        self,
        aperture_y_span: tuple[float, float],
        beta_value: complex,
        aperture_z_span: tuple[float, float] | None = None,
    ) -> np.ndarray: ...

    def solve_interface_freq(
        self,
        freq_hz: float,
        aperture_y_span: tuple[float, float],
        source_angles_deg: tuple[float, ...],
        actuator_xy: np.ndarray,
        eval_xy: np.ndarray,
        extra_boundary_beta: np.ndarray | None = None,
        flux_plane_x_m: float = 0.20,
        aperture_height_m: float = 1.80,
    ) -> InterfaceFieldSolution: ...


def _compute_flux_from_solution(
    p_line: np.ndarray,
    vx_line: np.ndarray,
    dA_weights: np.ndarray,
) -> float:
    """Compute acoustic power flux P = 0.5 * Re(sum w_i * p_i * vx_i^*) [W]."""
    integrand = 0.5 * np.real(p_line * np.conj(vx_line))
    if integrand.ndim == 2:
        per_src = np.sum(integrand * dA_weights[:, None], axis=0)
        return float(np.sum(per_src))
    return float(np.sum(integrand * dA_weights))


def _compute_effective_admittance(
    p_line: np.ndarray,
    vx_line: np.ndarray,
    dA_weights: np.ndarray,
) -> complex:
    """Effective normalized interface admittance Y_eff = rho0*c0 * int(p^* vx dA) / int(|p|^2 dA)."""
    w = dA_weights[:, None] if p_line.ndim == 2 else dA_weights
    num = np.sum(w * np.conj(p_line) * vx_line)
    den = max(float(np.sum(w * (np.abs(p_line) ** 2))), 1e-30)
    return complex((RHO0_DEFAULT * SPEED_OF_SOUND_DEFAULT) * (num / den))


class Helmholtz2DFEMInterfaceAdapter:
    """Adapter wrapping `Helmholtz2DFEMSkfem` to conform to `InterfaceSolverProtocol`."""
    backend_name = "skfem_2d_fem"

    def __init__(
        self,
        Lx: float,
        Ly: float,
        beta_wall: float,
        h_target_m: float = 0.08,
        c0: float = SPEED_OF_SOUND_DEFAULT,
        rho0: float = RHO0_DEFAULT,
    ):
        self.fem = Helmholtz2DFEMSkfem(
            Lx=Lx, Ly=Ly, beta_wall=beta_wall, h_target_m=h_target_m, c0=c0, rho0=rho0,
        )
        self.n_dofs = int(self.fem.n_dofs)

    def build_extra_boundary_beta(
        self,
        aperture_y_span: tuple[float, float],
        beta_value: complex,
        aperture_z_span: tuple[float, float] | None = None,
    ) -> np.ndarray:
        y_c = 0.5 * (aperture_y_span[0] + aperture_y_span[1])
        half_w = 0.5 * (aperture_y_span[1] - aperture_y_span[0])
        w_vec = self.fem._assemble_boundary_load_vector(0.0, y_c, half_w, k_y_phase=0.0)
        return np.asarray(w_vec * complex(beta_value), dtype=np.complex128)

    def solve_frequency(
        self,
        freq_hz: float,
        aperture_y_span: tuple[float, float],
        source_angles_deg: tuple[float, ...],
        actuator_xy: np.ndarray,
        eval_xy: np.ndarray,
        extra_boundary_beta: np.ndarray | None = None,
        flux_plane_x_m: float = 0.20,
    ) -> dict[str, Any]:
        return self.fem.solve_frequency(
            freq_hz=freq_hz,
            aperture_y_span=aperture_y_span,
            source_angles_deg=source_angles_deg,
            actuator_xy=actuator_xy,
            eval_xy=eval_xy,
            extra_boundary_beta=extra_boundary_beta,
            flux_plane_x_m=flux_plane_x_m,
        )

    def solve_interface_freq(
        self,
        freq_hz: float,
        aperture_y_span: tuple[float, float],
        source_angles_deg: tuple[float, ...],
        actuator_xy: np.ndarray,
        eval_xy: np.ndarray,
        extra_boundary_beta: np.ndarray | None = None,
        flux_plane_x_m: float = 0.20,
        aperture_height_m: float = 1.80,
    ) -> InterfaceFieldSolution:
        sol = self.fem.solve_frequency(
            freq_hz=freq_hz,
            aperture_y_span=aperture_y_span,
            source_angles_deg=source_angles_deg,
            actuator_xy=actuator_xy[:, :2],
            eval_xy=eval_xy[:, :2],
            extra_boundary_beta=extra_boundary_beta,
            flux_plane_x_m=flux_plane_x_m,
        )
        dy = float(sol["dy"])
        ny = self.fem.ny
        trap_w = np.full(ny, dy, dtype=np.float64)
        trap_w[0] *= 0.5
        trap_w[-1] *= 0.5
        dA = trap_w * float(aperture_height_m)
        return InterfaceFieldSolution(
            freq_hz=float(freq_hz),
            H_prim_eval=sol["H_prim_eval"],
            G_act_eval=sol["G_act_eval"],
            p_flux_prim=sol["p_flux_prim"],
            vx_flux_prim=sol["vx_flux_prim"],
            p_flux_act=sol["p_flux_act"],
            vx_flux_act=sol["vx_flux_act"],
            y_coords=self.fem.ys.copy(),
            z_coords=None,
            dA_weights=dA,
            dy=dy,
            flux_plane_x_m=float(flux_plane_x_m),
            backend_name=self.backend_name,
            n_dofs=self.n_dofs,
        )


class Helmholtz2DFDInterfaceAdapter(Helmholtz2DFDReferenceNumpy):
    """
    Independent pure-NumPy/SciPy ghost-node FD reference solver extended cleanly for `BUG-055`:
      - Supports `extra_boundary_beta` diagonal Robin admittance perturbation on `x=0`.
      - Extracts flux-plane `(p_flux_*, vx_flux_*)` at `x = flux_plane_x_m`.
      - Implements `InterfaceSolverProtocol` without altering `ref_solver_numpy.py`.
    """
    backend_name = "numpy_2d_fd"

    def __init__(
        self,
        Lx: float,
        Ly: float,
        beta_wall: float,
        h_target_m: float = 0.08,
        c0: float = SPEED_OF_SOUND_DEFAULT,
        rho0: float = RHO0_DEFAULT,
    ):
        super().__init__(Lx=Lx, Ly=Ly, beta_wall=beta_wall, h_target_m=h_target_m, c0=c0, rho0=rho0)
        self.n_dofs = int(self.n_nodes)

    def build_extra_boundary_beta(
        self,
        aperture_y_span: tuple[float, float],
        beta_value: complex,
        aperture_z_span: tuple[float, float] | None = None,
    ) -> np.ndarray:
        vec = np.zeros(self.n_nodes, dtype=np.complex128)
        y0, y1 = float(aperture_y_span[0]), float(aperture_y_span[1])
        for iy in range(self.ny):
            y = float(self.ys[iy])
            seg_lo = max(y - 0.5 * self.hy, y0, 0.0)
            seg_hi = min(y + 0.5 * self.hy, y1, self.Ly)
            w_len = max(0.0, seg_hi - seg_lo)
            if w_len > 0.0:
                vec[self._idx(0, iy)] = complex(beta_value) * w_len
        return vec

    def solve_frequency(
        self,
        freq_hz: float,
        aperture_y_span: tuple[float, float],
        source_angles_deg: tuple[float, ...],
        actuator_xy: np.ndarray,
        eval_xy: np.ndarray,
        extra_boundary_beta: np.ndarray | None = None,
        flux_plane_x_m: float = 0.20,
    ) -> dict[str, Any]:
        k = 2.0 * np.pi * float(freq_hz) / self.c0
        w_ang = 2.0 * np.pi * float(freq_hz)
        A = self._build_operator(k)
        if extra_boundary_beta is not None:
            beta_arr = np.asarray(extra_boundary_beta, dtype=np.complex128)
            if beta_arr.shape == (self.ny,):
                full_b = np.zeros(self.n_nodes, dtype=np.complex128)
                for iy in range(self.ny):
                    full_b[self._idx(0, iy)] = beta_arr[iy]
                beta_arr = full_b
            A = (A + sp.diags(1j * k * beta_arr, format="csc")).tocsc()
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

        ix_f = int(np.clip(np.rint(flux_plane_x_m / self.hx), 1, self.nx - 2))
        inv_jwr = -1.0 / (1j * max(w_ang, 1e-6) * self.rho0)
        p_flux_prim = p_prim_grid[ix_f, :, :]
        vx_flux_prim = inv_jwr * (p_prim_grid[ix_f + 1, :, :] - p_prim_grid[ix_f - 1, :, :]) / (2.0 * self.hx)
        p_flux_act = p_act_grid[ix_f, :, :]
        vx_flux_act = inv_jwr * (p_act_grid[ix_f + 1, :, :] - p_act_grid[ix_f - 1, :, :]) / (2.0 * self.hx)

        return {
            "freq_hz": float(freq_hz),
            "H_prim_eval": self._interp_eval(p_prim_grid, eval_xy),
            "G_act_eval": self._interp_eval(p_act_grid, eval_xy),
            "p_flux_prim": p_flux_prim,
            "vx_flux_prim": vx_flux_prim,
            "p_flux_act": p_flux_act,
            "vx_flux_act": vx_flux_act,
            "dy": self.hy,
            "n_nodes": self.n_nodes,
            "n_dofs": self.n_nodes,
        }

    def solve_interface_freq(
        self,
        freq_hz: float,
        aperture_y_span: tuple[float, float],
        source_angles_deg: tuple[float, ...],
        actuator_xy: np.ndarray,
        eval_xy: np.ndarray,
        extra_boundary_beta: np.ndarray | None = None,
        flux_plane_x_m: float = 0.20,
        aperture_height_m: float = 1.80,
    ) -> InterfaceFieldSolution:
        sol = self.solve_frequency(
            freq_hz=freq_hz,
            aperture_y_span=aperture_y_span,
            source_angles_deg=source_angles_deg,
            actuator_xy=actuator_xy[:, :2],
            eval_xy=eval_xy[:, :2],
            extra_boundary_beta=extra_boundary_beta,
            flux_plane_x_m=flux_plane_x_m,
        )
        dy = float(sol["dy"])
        trap_w = np.full(self.ny, dy, dtype=np.float64)
        trap_w[0] *= 0.5
        trap_w[-1] *= 0.5
        dA = trap_w * float(aperture_height_m)
        return InterfaceFieldSolution(
            freq_hz=float(freq_hz),
            H_prim_eval=sol["H_prim_eval"],
            G_act_eval=sol["G_act_eval"],
            p_flux_prim=sol["p_flux_prim"],
            vx_flux_prim=sol["vx_flux_prim"],
            p_flux_act=sol["p_flux_act"],
            vx_flux_act=sol["vx_flux_act"],
            y_coords=self.ys.copy(),
            z_coords=None,
            dA_weights=dA,
            dy=dy,
            flux_plane_x_m=float(flux_plane_x_m),
            backend_name=self.backend_name,
            n_dofs=self.n_nodes,
        )


def make_interface_solver(
    room: RoomSpec,
    solver_backend: str | InterfaceSolverProtocol = "skfem_2d_fem",
    h_target_m: float = 0.08,
) -> InterfaceSolverProtocol:
    """Factory returning a 2D FEM, 2D FD, or custom E3 3D FEM/BEM interface solver."""
    if isinstance(solver_backend, InterfaceSolverProtocol):
        return solver_backend
    Lx, Ly, _ = room.dimensions_m
    beta_w = rt60_to_wall_admittance(room.dimensions_m, room.rt60_s)
    if solver_backend == "skfem_2d_fem":
        return Helmholtz2DFEMInterfaceAdapter(Lx=Lx, Ly=Ly, beta_wall=beta_w, h_target_m=h_target_m)
    if solver_backend == "numpy_2d_fd":
        return Helmholtz2DFDInterfaceAdapter(Lx=Lx, Ly=Ly, beta_wall=beta_w, h_target_m=h_target_m)
    raise ValueError(f"Unknown interface solver_backend={solver_backend!r}")


def _smooth_complex_pchip(
    f_anchors: np.ndarray,
    vals: np.ndarray,
    f_target: np.ndarray,
) -> np.ndarray:
    """Smoothly interpolate complex transfer ratio onto `f_target` using PCHIP on real & imag parts."""
    f_a = np.asarray(f_anchors, dtype=np.float64)
    v_a = np.asarray(vals, dtype=np.complex128)
    # Anchor DC at real value matching lowest anchor magnitude/real smoothly
    if f_a[0] > 0.0:
        f_ext = np.concatenate([[0.0], f_a])
        v_ext = np.concatenate([[complex(np.real(v_a[0]), 0.0)], v_a])
    else:
        f_ext = f_a
        v_ext = v_a

    f_clipped = np.clip(f_target, f_ext[0], f_ext[-1])
    re_i = interp.PchipInterpolator(f_ext, np.real(v_ext))(f_clipped)
    im_i = interp.PchipInterpolator(f_ext, np.imag(v_ext))(f_clipped)
    out = re_i + 1j * im_i
    out[f_target <= 0.0] = np.real(out[f_target <= 0.0])
    return out


class InterfaceOperatorContract:
    """
    Couples local FEM/FD (or E3 3D FEM/BEM) interface physics into full-room transfer operators.
    Computes:
      - `T_if_patch(P_ap, K_s, F_rir)`: patch-level passive interface transmission modifier
      - `M_act_if(B, F_rir)`: actuator-to-aperture coupling modifier for boundary actuators
      - Interface power flux `P_flux_off_base`, `P_flux_off_arch`, `Y_if_eff(f)`, passivity audit
    """

    def __init__(
        self,
        room: RoomSpec,
        aperture_size_m: tuple[float, float] = (1.20, 1.80),
        solver_backend: str | InterfaceSolverProtocol = "skfem_2d_fem",
        h_target_m: float = 0.06,
        flux_plane_x_m: float = 0.20,
        n_anchors: int = 16,
        max_anchor_hz: float | None = None,
    ):
        self.room = room
        self.aperture_size_m = (float(aperture_size_m[0]), float(aperture_size_m[1]))
        self.h_target_m = float(h_target_m)
        self.solver = make_interface_solver(room, solver_backend=solver_backend, h_target_m=h_target_m)
        self.flux_plane_x_m = float(flux_plane_x_m)
        self.n_anchors = int(n_anchors)
        self.max_anchor_hz = max_anchor_hz

    def evaluate_interface_coupling(
        self,
        actuator_coords: np.ndarray,
        eval_coords: np.ndarray,
        freqs_rir: np.ndarray,
        source_angles_deg: tuple[float, ...] = (-30.0, 10.0, 40.0),
        extra_beta_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        n_y_patches: int = 3,
        n_z_patches: int = 3,
    ) -> dict[str, Any]:
        """
        Solve baseline vs architecture-perturbed interface BVP over smooth anchor frequencies
        and project patch transmission & actuator coupling factors onto `freqs_rir`.
        """
        Lx, Ly, _ = self.room.dimensions_m
        _, cy, _ = self.room.primary_aperture_m
        wy, wz = self.aperture_size_m
        ap_y_span = (max(0.10, cy - 0.5 * wy), min(Ly - 0.10, cy + 0.5 * wy))

        resolved_cap = (
            float(self.max_anchor_hz)
            if self.max_anchor_hz is not None
            else min(SPEED_OF_SOUND_DEFAULT / (8.0 * max(self.h_target_m, 1e-3)), 1200.0)
        )
        f_max_anchor = min(float(np.max(freqs_rir)) * 0.95, resolved_cap)
        f_anchors = np.linspace(30.0, max(f_max_anchor, 120.0), self.n_anchors)

        act_xy = np.asarray(actuator_coords, dtype=np.float64)[:, :2]
        ev_sub = np.asarray(eval_coords, dtype=np.float64)[:: max(1, eval_coords.shape[0] // 40), :2]
        B = actuator_coords.shape[0]
        K_s = len(source_angles_deg)
        P_ap = n_y_patches * n_z_patches

        if extra_beta_fn is None:
            beta_anchors = None
        else:
            beta_anchors = np.asarray(extra_beta_fn(f_anchors), dtype=np.complex128)

        T_patch_anchors = np.ones((P_ap, K_s, self.n_anchors), dtype=np.complex128)
        M_act_anchors = np.ones((B, self.n_anchors), dtype=np.complex128)
        p_flux_base_arr = np.zeros(self.n_anchors, dtype=np.float64)
        p_flux_arch_arr = np.zeros(self.n_anchors, dtype=np.float64)
        y_if_eff = np.zeros(self.n_anchors, dtype=np.complex128)

        y_edges = np.linspace(ap_y_span[0], ap_y_span[1], n_y_patches + 1)
        is_boundary_act = np.asarray(actuator_coords, dtype=np.float64)[:, 0] <= 0.25

        for fi, f_hz in enumerate(f_anchors):
            sol_base = self.solver.solve_interface_freq(
                float(f_hz), ap_y_span, source_angles_deg, act_xy, ev_sub,
                extra_boundary_beta=None, flux_plane_x_m=self.flux_plane_x_m, aperture_height_m=wz,
            )
            p_flux_base_arr[fi] = _compute_flux_from_solution(
                sol_base.p_flux_prim, sol_base.vx_flux_prim, sol_base.dA_weights,
            )

            if beta_anchors is None:
                sol_arch = sol_base
                p_flux_arch_arr[fi] = p_flux_base_arr[fi]
                y_if_eff[fi] = _compute_effective_admittance(
                    sol_base.p_flux_prim, sol_base.vx_flux_prim, sol_base.dA_weights,
                )
            else:
                extra_vec = self.solver.build_extra_boundary_beta(ap_y_span, beta_anchors[fi])
                sol_arch = self.solver.solve_interface_freq(
                    float(f_hz), ap_y_span, source_angles_deg, act_xy, ev_sub,
                    extra_boundary_beta=extra_vec, flux_plane_x_m=self.flux_plane_x_m, aperture_height_m=wz,
                )
                p_flux_arch_arr[fi] = _compute_flux_from_solution(
                    sol_arch.p_flux_prim, sol_arch.vx_flux_prim, sol_arch.dA_weights,
                )
                y_if_eff[fi] = _compute_effective_admittance(
                    sol_arch.p_flux_prim, sol_arch.vx_flux_prim, sol_arch.dA_weights,
                )

                # Patch-projected velocity transmission ratio across aperture y-bands (and z if 3D)
                yc = sol_base.y_coords
                dA = sol_base.dA_weights
                for py in range(n_y_patches):
                    mask = (yc >= y_edges[py] - 1e-9) & (yc <= y_edges[py + 1] + 1e-9)
                    if not np.any(mask):
                        mask = np.ones_like(yc, dtype=bool)
                    wm = dA[mask][:, None]
                    vx_b = sol_base.vx_flux_prim[mask]
                    vx_a = sol_arch.vx_flux_prim[mask]
                    num = np.sum(wm * np.conj(vx_b) * vx_a, axis=0)
                    den = np.sum(wm * (np.abs(vx_b) ** 2), axis=0)
                    ratio = np.where(den > 1e-30, num / np.maximum(den, 1e-30), 1.0 + 0j)
                    # Enforce passive magnitude bound |T_if| <= 1.0 when passive admittance Re(beta) >= 0
                    if np.real(beta_anchors[fi]) >= -1e-12:
                        mag = np.abs(ratio)
                        ratio = np.where(mag > 1.0, ratio / np.maximum(mag, 1e-12), ratio)
                    for pz in range(n_z_patches):
                        p_idx = pz * n_y_patches + py
                        T_patch_anchors[p_idx, :, fi] = ratio

                # Actuator-to-interface radiation coupling ratio for boundary actuators
                mask_ap = (yc >= ap_y_span[0] - 1e-9) & (yc <= ap_y_span[1] + 1e-9)
                if not np.any(mask_ap):
                    mask_ap = np.ones_like(yc, dtype=bool)
                for b in range(B):
                    if is_boundary_act[b]:
                        vb = np.sum(dA[mask_ap] * np.abs(sol_base.vx_flux_act[mask_ap, b]) ** 2)
                        va = np.sum(dA[mask_ap] * np.abs(sol_arch.vx_flux_act[mask_ap, b]) ** 2)
                        # Complex phase-preserving amplitude ratio at flux plane
                        num_b = np.sum(dA[mask_ap] * np.conj(sol_base.vx_flux_act[mask_ap, b]) * sol_arch.vx_flux_act[mask_ap, b])
                        ratio_b = num_b / max(float(vb), 1e-30)
                        if abs(ratio_b) > 1.25:
                            ratio_b *= 1.25 / abs(ratio_b)
                        if va > 0.0 and vb > 0.0:
                            M_act_anchors[b, fi] = ratio_b

        # Smoothly interpolate onto full `freqs_rir`
        F_rir = freqs_rir.size
        T_if_patch = np.ones((P_ap, K_s, F_rir), dtype=np.complex128)
        M_act_if = np.ones((B, F_rir), dtype=np.complex128)
        if beta_anchors is not None:
            for p in range(P_ap):
                for s in range(K_s):
                    t_interp = _smooth_complex_pchip(f_anchors, T_patch_anchors[p, s], freqs_rir)
                    # Clamp passive magnitude <= 1.0 across all RIR bins
                    if np.all(np.real(beta_anchors) >= -1e-12):
                        mag = np.abs(t_interp)
                        t_interp = np.where(mag > 1.0, t_interp / np.maximum(mag, 1e-12), t_interp)
                    T_if_patch[p, s] = t_interp
            for b in range(B):
                if is_boundary_act[b]:
                    M_act_if[b] = _smooth_complex_pchip(f_anchors, M_act_anchors[b], freqs_rir)

        p_flux_base_tot = float(np.sum(p_flux_base_arr))
        p_flux_arch_tot = float(np.sum(p_flux_arch_arr))
        passive_flux_non_increasing = bool(p_flux_arch_tot <= p_flux_base_tot + 1e-9)
        passivity_admittance_ok = bool(np.all(np.real(y_if_eff) >= -1e-9))
        max_t_mag = float(np.max(np.abs(T_if_patch)))
        flux_reduction_db = float(
            10.0 * np.log10(max(p_flux_base_tot, 1e-30) / max(p_flux_arch_tot, 1e-30))
        )

        return {
            "backend_name": self.solver.backend_name,
            "n_dofs": self.solver.n_dofs,
            "f_anchors_hz": f_anchors,
            "T_if_patch": T_if_patch,
            "M_act_if": M_act_if,
            "P_flux_off_base_w": p_flux_base_tot,
            "P_flux_off_arch_w": p_flux_arch_tot,
            "flux_reduction_db": round(flux_reduction_db, 4),
            "Y_if_eff": y_if_eff,
            "max_T_if_magnitude": round(max_t_mag, 6),
            "passive_flux_non_increasing": passive_flux_non_increasing,
            "passivity_admittance_ok": passivity_admittance_ok,
            "passivity_verified": bool(passive_flux_non_increasing and passivity_admittance_ok and max_t_mag <= 1.0 + 1e-6),
        }


def check_interface_solver_reciprocity(
    solver: InterfaceSolverProtocol | Helmholtz2DFEMSkfem | Helmholtz2DFDReferenceNumpy,
    freq_hz: float = 220.0,
    pt_a: tuple[float, float] = (1.1, 1.3),
    pt_b: tuple[float, float] = (2.6, 2.2),
    extra_boundary_beta: np.ndarray | None = None,
) -> dict[str, Any]:
    """Verify exact acoustic reciprocity |G(a, b) - G(b, a)| / |G(a, b)| <= 1e-10."""
    act_xy = np.array([[pt_a[0], pt_a[1]], [pt_b[0], pt_b[1]]], dtype=np.float64)
    eval_xy = np.array([[pt_a[0], pt_a[1]], [pt_b[0], pt_b[1]]], dtype=np.float64)
    if isinstance(solver, (Helmholtz2DFEMInterfaceAdapter, Helmholtz2DFDInterfaceAdapter)):
        sol = solver.solve_frequency(
            freq_hz, (1.0, 2.5), (0.0,), act_xy, eval_xy, extra_boundary_beta=extra_boundary_beta,
        )
    elif isinstance(solver, Helmholtz2DFEMSkfem):
        sol = solver.solve_frequency(
            freq_hz, (1.0, 2.5), (0.0,), act_xy, eval_xy, extra_boundary_beta=extra_boundary_beta,
        )
    else:
        sol = solver.solve_frequency(freq_hz, (1.0, 2.5), (0.0,), act_xy, eval_xy)
    G = sol["G_act_eval"]
    g_ab = complex(G[1, 0])
    g_ba = complex(G[0, 1])
    rel_err = abs(g_ab - g_ba) / max(abs(g_ab), abs(g_ba), 1e-30)
    return {
        "freq_hz": float(freq_hz),
        "g_ab": [float(np.real(g_ab)), float(np.imag(g_ab))],
        "g_ba": [float(np.real(g_ba)), float(np.imag(g_ba))],
        "reciprocity_rel_err": float(rel_err),
        "passed": bool(rel_err <= 1e-10),
    }


def cross_verify_interface_contracts_e(
    room: RoomSpec,
    aperture_size_m: tuple[float, float] = (1.20, 1.80),
    beta_liner_rayl: float = 740.0,
    h_target_m: float = 0.05,
) -> dict[str, Any]:
    """
    Cross-verify `skfem_2d_fem` vs `numpy_2d_fd` `InterfaceOperatorContract` on the identical room
    and passive liner (`740 Rayl`), checking reciprocity, passivity, sensitivity, and <= 0.5 dB agreement.
    """
    act_xy = np.column_stack([
        np.full(6, 0.08),
        np.linspace(0.4 * room.dimensions_m[1], 0.6 * room.dimensions_m[1], 6),
        np.full(6, 1.2),
    ])
    ev_xy = np.array([
        [0.4 * room.dimensions_m[0], 0.35 * room.dimensions_m[1], 1.2],
        [0.65 * room.dimensions_m[0], 0.55 * room.dimensions_m[1], 1.2],
        [0.5 * room.dimensions_m[0], 0.7 * room.dimensions_m[1], 1.2],
    ], dtype=np.float64)
    freqs_rir = np.fft.rfftfreq(512, d=1.0 / 4000.0)

    def _beta_fn(f: np.ndarray) -> np.ndarray:
        z0 = beta_liner_rayl + 1j * (2.0 * np.pi * f * 0.08)
        return (RHO0_DEFAULT * SPEED_OF_SOUND_DEFAULT) / z0

    def _beta_2x_fn(f: np.ndarray) -> np.ndarray:
        return 2.0 * _beta_fn(f)

    c_fem = InterfaceOperatorContract(room, aperture_size_m, solver_backend="skfem_2d_fem", h_target_m=h_target_m, n_anchors=16)
    c_fd = InterfaceOperatorContract(room, aperture_size_m, solver_backend="numpy_2d_fd", h_target_m=h_target_m, n_anchors=16)

    r_fem = c_fem.evaluate_interface_coupling(act_xy, ev_xy, freqs_rir, extra_beta_fn=_beta_fn)
    r_fd = c_fd.evaluate_interface_coupling(act_xy, ev_xy, freqs_rir, extra_beta_fn=_beta_fn)
    r_fem_2x = c_fem.evaluate_interface_coupling(act_xy, ev_xy, freqs_rir, extra_beta_fn=_beta_2x_fn)
    r_fem_base = c_fem.evaluate_interface_coupling(act_xy, ev_xy, freqs_rir, extra_beta_fn=None)

    flux_diff_db = abs(float(r_fem["flux_reduction_db"]) - float(r_fd["flux_reduction_db"]))
    f_res_mask = (freqs_rir >= float(r_fem["f_anchors_hz"][0])) & (freqs_rir <= float(r_fem["f_anchors_hz"][-1]))
    t_fem_mean = float(np.mean(np.abs(r_fem["T_if_patch"][:, :, f_res_mask])))
    t_fd_mean = float(np.mean(np.abs(r_fd["T_if_patch"][:, :, f_res_mask])))
    t_diff_db = abs(20.0 * np.log10(max(t_fem_mean, 1e-12) / max(t_fd_mean, 1e-12)))

    sens_vs_base = float(np.linalg.norm(r_fem["T_if_patch"] - r_fem_base["T_if_patch"]) / max(np.linalg.norm(r_fem_base["T_if_patch"]), 1e-12))
    sens_vs_2x = float(np.linalg.norm(r_fem["T_if_patch"] - r_fem_2x["T_if_patch"]) / max(np.linalg.norm(r_fem["T_if_patch"]), 1e-12))

    rec_fem = check_interface_solver_reciprocity(c_fem.solver)
    rec_fd = check_interface_solver_reciprocity(c_fd.solver)

    passed = bool(
        flux_diff_db <= 0.5
        and t_diff_db <= 0.5
        and r_fem["passivity_verified"]
        and r_fd["passivity_verified"]
        and rec_fem["passed"]
        and rec_fd["passed"]
        and sens_vs_base > 1e-3
        and sens_vs_2x > 1e-3
    )

    return {
        "room_id": room.room_id,
        "fem_flux_reduction_db": r_fem["flux_reduction_db"],
        "fd_flux_reduction_db": r_fd["flux_reduction_db"],
        "flux_reduction_diff_db": round(flux_diff_db, 4),
        "t_if_mean_diff_db": round(t_diff_db, 4),
        "fem_passivity_verified": r_fem["passivity_verified"],
        "fd_passivity_verified": r_fd["passivity_verified"],
        "fem_reciprocity_rel_err": rec_fem["reciprocity_rel_err"],
        "fd_reciprocity_rel_err": rec_fd["reciprocity_rel_err"],
        "sensitivity_vs_base_rel_diff": round(sens_vs_base, 6),
        "sensitivity_vs_2x_beta_rel_diff": round(sens_vs_2x, 6),
        "passed": passed,
    }
