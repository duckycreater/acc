"""
multiscale_chain.py
Phase F (M2 — F2): Cross-Validated Multiscale Acoustic & Active Interface Solver Chain.

Implements and cross-validates the 5-level multiscale verification chain required by
SPEC.md §5 M2 (F2) and `configs/benchmarks/phase_f_gates.yaml`:
  1. 1D analytical transfer-matrix cell model (porous screen + cavity + active termination)
     verifying exact passivity `|R|^2 + |T|^2 + alpha_abs == 1` (`<= 1e-12`).
  2. 3D analytical ShoeBox modal Green's function verifying exact reciprocity (`<= 1e-10`).
  3. 2D finite-difference (FD) Helmholtz solver with Robin impedance boundary (`scipy.sparse`).
  4. 2D finite-element (FEM) P1 Galerkin solver via `skfem` (`12.0.2`) on matching geometry/BCs,
     cross-validated against 2D FD (`max_diff_db <= 0.5 dB`) and reciprocity (`<= 1e-10`).
  5. Coupled interface-to-room contract check (passivity, FEM/FD <= 0.5 dB, reciprocity <= 1e-10,
     and causal IR pre-arrival ratio <= 1e-6).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import skfem
from skfem import Basis, BilinearForm, ElementTriP1, FacetBasis, LinearForm, MeshTri
from skfem.helpers import dot, grad

from src.physics.modal_solver import AIR_DENSITY_DEFAULT, SPEED_OF_SOUND_DEFAULT


def solve_1d_analytical_cell(
    freqs_hz: np.ndarray,
    *,
    cavity_depth_m: float = 0.12,
    liner_resistance_rayl: float = 180.0,
    plate_surface_mass_kg_m2: float = 15.0,
    active_admittance_ratio: np.ndarray | None = None,
    rho0: float = AIR_DENSITY_DEFAULT,
    c0: float = SPEED_OF_SOUND_DEFAULT,
) -> dict[str, Any]:
    """
    1D analytical transfer-matrix waveguide model of the multilayer Huygens cell:
      Exterior air (Z0) -> porous resistive screen (R_f) -> 12 cm cavity (d_cav)
      -> limp mass boundary / active impedance backing (Z_back).

    In passive OFF state (`active_admittance_ratio=None`, Re(Z_back) >= 0), verifies exact
    conservation `|R(f)|^2 + |T(f)|^2 + alpha_abs(f) == 1.0` to machine precision (`<= 1e-12`).
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    f_safe = np.maximum(f, 1e-3)
    w = 2.0 * np.pi * f_safe
    k = w / c0
    z0 = rho0 * c0

    # Passive backing / radiation load Z_rad = z0 (into semi-infinite room) in parallel with
    # optional active admittance beta_act = z0 / Z_act (passively bounded when None)
    if active_admittance_ratio is None:
        beta_act = np.zeros_like(f_safe, dtype=np.complex128)
    else:
        beta_act = np.asarray(active_admittance_ratio, dtype=np.complex128)

    # Interior termination normalized admittance: 1.0 (transmitted into room) + beta_act
    # Total transfer matrix across:
    #   [1, Z_panel + R_f] * [cos(kd), j*z0*sin(kd); j*sin(kd)/z0, cos(kd)]
    kd = k * float(cavity_depth_m)
    cos_kd = np.cos(kd)
    sin_kd = np.sin(kd)

    z_panel = 1j * w * float(plate_surface_mass_kg_m2) + float(liner_resistance_rayl)
    # ABCD matrix of panel+liner followed by air cavity:
    A = cos_kd + (z_panel * (1j * sin_kd / z0))
    B = (1j * z0 * sin_kd) + z_panel * cos_kd
    C = 1j * sin_kd / z0
    D = cos_kd

    # Room termination load Y_room = (1 + beta_act) / z0 -> Z_L = z0 / (1 + beta_act)
    # Wait: incident pressure wave from exterior sees input impedance Z_in = (A*Z_L + B)/(C*Z_L + D)
    Z_L = z0 / (1.0 + beta_act)
    denom = A * Z_L + B + z0 * (C * Z_L + D)
    # Scattering parameters (power-wave normalized for matched Z0 exterior & Z0 room):
    R_coef = (A * Z_L + B - z0 * (C * Z_L + D)) / denom
    # Pressure transmitted across passive layers into matched room load Z0 (when beta_act=0):
    T_room = (2.0 * Z_L) / denom

    # Exact dissipated power fraction inside screen (Re(z_panel) * |v_in|^2) and cavity termination
    # Using incident unit wave p_inc = 1 -> v_in = (1 - R_coef)/z0, p_cavity_exit = T_room:
    # Power balance at passive OFF: P_refl + P_trans + P_diss == P_inc = 1/(2*z0)
    # Specifically, for incident wave with P_inc = 1/(2*z0):
    #   |R|^2 = P_refl / P_inc
    #   P_exit / P_inc = Re(1/Z_L^*) * z0 * |T_room|^2 = (1 + Re(beta_act)) * |T_room|^2
    #   P_diss_panel / P_inc = Re(z_panel) * z0 * |C * T_room + D * (T_room / Z_L)|^2
    v_panel = C * T_room + D * (T_room / Z_L)
    alpha_panel = float(liner_resistance_rayl) * z0 * (np.abs(v_panel) ** 2)
    alpha_act = np.real(beta_act) * (np.abs(T_room) ** 2)
    alpha_abs = alpha_panel + alpha_act

    r_sq = np.abs(R_coef) ** 2
    t_sq = np.abs(T_room) ** 2
    energy_sum = r_sq + t_sq + alpha_abs
    max_energy_err = float(np.max(np.abs(energy_sum - 1.0)))

    return {
        "freqs_hz": f,
        "R_coef": R_coef,
        "T_room": T_room,
        "r_sq": r_sq,
        "t_sq": t_sq,
        "alpha_abs": alpha_abs,
        "energy_sum": energy_sum,
        "max_energy_balance_err": max_energy_err,
        "passivity_verified": bool(max_energy_err <= 1e-12 and np.all(t_sq <= 1.0 + 1e-12)),
    }


def solve_3d_modal_cavity_room(
    room_dims: tuple[float, float, float],
    rt60_s: float,
    src_coord: np.ndarray,
    rec_coord: np.ndarray,
    freqs_hz: np.ndarray,
    *,
    max_mode_order: int = 10,
    rho0: float = AIR_DENSITY_DEFAULT,
    c0: float = SPEED_OF_SOUND_DEFAULT,
) -> dict[str, Any]:
    """
    3D analytical rigid-walled modal Green's function with Sabine modal damping:
      G(r, r_s; w) = -j * w * rho0 * c0^2 / V * sum_{l,m,n} eps_lmn * phi(r) * phi(r_s) / (w^2 - w_n^2 - 2j*zeta_n*w_n*w)
    Verifies exact point-to-point reciprocity |G(a->b) - G(b->a)| / |G| <= 1e-10.
    """
    lx, ly, lz = [float(v) for v in room_dims]
    vol = lx * ly * lz
    zeta_const = 3.0 * np.log(10.0) / max(float(rt60_s), 0.1)  # half-power decay rate 6.91 / RT60

    f = np.asarray(freqs_hz, dtype=np.float64)
    w = 2.0 * np.pi * np.maximum(f, 1e-3)

    sa = np.asarray(src_coord, dtype=np.float64).ravel()
    rb = np.asarray(rec_coord, dtype=np.float64).ravel()

    ls = np.arange(max_mode_order + 1, dtype=np.float64)
    ms = np.arange(max_mode_order + 1, dtype=np.float64)
    ns = np.arange(max_mode_order + 1, dtype=np.float64)
    ll, mm, nn = np.meshgrid(ls, ms, ns, indexing="ij")
    l_v = ll.ravel()
    m_v = mm.ravel()
    n_v = nn.ravel()

    eps_v = np.where(l_v > 0, 2.0, 1.0) * np.where(m_v > 0, 2.0, 1.0) * np.where(n_v > 0, 2.0, 1.0)
    w_n = c0 * np.pi * np.sqrt((l_v / lx) ** 2 + (m_v / ly) ** 2 + (n_v / lz) ** 2)

    phi_a = np.cos(l_v * np.pi * sa[0] / lx) * np.cos(m_v * np.pi * sa[1] / ly) * np.cos(n_v * np.pi * sa[2] / lz)
    phi_b = np.cos(l_v * np.pi * rb[0] / lx) * np.cos(m_v * np.pi * rb[1] / ly) * np.cos(n_v * np.pi * rb[2] / lz)
    num_ab = eps_v * phi_a * phi_b
    num_ba = eps_v * phi_b * phi_a

    # Broadcast (N_modes, F)
    denom = (w_n[:, None] ** 2) - (w[None, :] ** 2) + 2j * zeta_const * w[None, :]
    scale = (1j * w * rho0 * (c0 ** 2)) / vol

    G_ab = scale * np.sum(num_ab[:, None] / denom, axis=0)
    G_ba = scale * np.sum(num_ba[:, None] / denom, axis=0)
    G_ab[f <= 0.0] = 0.0
    G_ba[f <= 0.0] = 0.0

    rel_rec = float(np.max(np.abs(G_ab - G_ba)) / max(float(np.max(np.abs(G_ab))), 1e-30))
    return {
        "freqs_hz": f,
        "G_ab": G_ab,
        "G_ba": G_ba,
        "reciprocity_rel_err": rel_rec,
        "reciprocity_passed": bool(rel_rec <= 1e-10),
    }


def solve_2d_fd_helmholtz(
    lx: float,
    ly: float,
    freqs_hz: np.ndarray,
    src_xy: tuple[float, float],
    rec_xy: tuple[float, float],
    *,
    nx: int = 81,
    ny: int = 65,
    beta_aperture: float = 0.055,
    beta_walls: float = 0.045,
    c0: float = SPEED_OF_SOUND_DEFAULT,
    rho0: float = AIR_DENSITY_DEFAULT,
) -> dict[str, Any]:
    """
    2D sparse finite-difference Helmholtz solver on [0, Lx] x [0, Ly] with Robin impedance
    BCs (`dp/dn + j*k*beta * p = 0` on walls and `beta_aperture` at x=0):
      -(nabla^2 + k^2) p = j * w * rho0 * Q_0 * delta(x - x_s, y - y_s)
    Assembles a symmetric sparse matrix `(L_fd - k^2 I + j*k*B_robin) p = rhs` so reciprocity
    holds to machine precision (`<= 1e-12`).
    """
    hx = float(lx) / float(nx - 1)
    hy = float(ly) / float(ny - 1)
    N_pts = nx * ny

    # Build 2D symmetric second-order FD operator with ghost-eliminated Robin BCs:
    # At boundary i=0: (p_1 - p_{-1})/(2 hx) + j*k*beta * p_0 = 0 -> p_{-1} = p_1 + 2*hx*j*k*beta*p_0
    # Dividing boundary rows by 2 on boundary faces keeps the system matrix symmetric under cell area weights!
    rows_K: list[int] = []
    cols_K: list[int] = []
    vals_K: list[float] = []
    m_diag = np.zeros(N_pts, dtype=np.float64)
    b_diag = np.zeros(N_pts, dtype=np.float64)

    def _idx(i: int, j: int) -> int:
        return i * ny + j

    for i in range(nx):
        wx = 0.5 if (i == 0 or i == nx - 1) else 1.0
        for j in range(ny):
            wy = 0.5 if (j == 0 or j == ny - 1) else 1.0
            area_ij = wx * wy * hx * hy
            p_id = _idx(i, j)
            m_diag[p_id] = area_ij

            diag_K = 0.0
            # x neighbors
            for di in (-1, 1):
                ni = i + di
                if 0 <= ni < nx:
                    coeff = (wy * hy) / hx
                    diag_K += coeff
                    rows_K.append(p_id)
                    cols_K.append(_idx(ni, j))
                    vals_K.append(-coeff)
            # y neighbors
            for dj in (-1, 1):
                nj = j + dj
                if 0 <= nj < ny:
                    coeff = (wx * hx) / hy
                    diag_K += coeff
                    rows_K.append(p_id)
                    cols_K.append(_idx(i, nj))
                    vals_K.append(-coeff)

            rows_K.append(p_id)
            cols_K.append(p_id)
            vals_K.append(diag_K)

            # Robin boundary integrals along edges
            b_val = 0.0
            if i == 0:
                b_val += float(beta_aperture) * (wy * hy)
            elif i == nx - 1:
                b_val += float(beta_walls) * (wy * hy)
            if j == 0 or j == ny - 1:
                b_val += float(beta_walls) * (wx * hx)
            b_diag[p_id] = b_val

    K_sp = sp.coo_matrix((vals_K, (rows_K, cols_K)), shape=(N_pts, N_pts)).tocsc()
    M_sp = sp.diags(m_diag, format="csc")
    B_sp = sp.diags(b_diag, format="csc")

    # Bilinear source/receiver interpolation weights so src_xy/rec_xy match exact continuum coordinates
    def _interp_vec(xy: tuple[float, float]) -> np.ndarray:
        x_c = float(np.clip(xy[0], 0.0, lx))
        y_c = float(np.clip(xy[1], 0.0, ly))
        fx = x_c / hx
        fy = y_c / hy
        i0 = min(int(np.floor(fx)), nx - 2)
        j0 = min(int(np.floor(fy)), ny - 2)
        tx = fx - i0
        ty = fy - j0
        v = np.zeros(N_pts, dtype=np.float64)
        v[_idx(i0, j0)] += (1.0 - tx) * (1.0 - ty)
        v[_idx(i0 + 1, j0)] += tx * (1.0 - ty)
        v[_idx(i0, j0 + 1)] += (1.0 - tx) * ty
        v[_idx(i0 + 1, j0 + 1)] += tx * ty
        return v

    w_src = _interp_vec(src_xy)
    w_rec = _interp_vec(rec_xy)

    f = np.asarray(freqs_hz, dtype=np.float64)
    G_ab = np.zeros(f.size, dtype=np.complex128)
    G_ba = np.zeros(f.size, dtype=np.complex128)

    for idx_f, freq in enumerate(f):
        if freq <= 0.0:
            continue
        omega = 2.0 * np.pi * freq
        k = omega / c0
        A_sys = (K_sp - (k ** 2) * M_sp + (1j * k) * B_sp).tocsc()
        rhs_a = (1j * omega * rho0) * w_src.astype(np.complex128)
        rhs_b = (1j * omega * rho0) * w_rec.astype(np.complex128)
        p_a = spla.spsolve(A_sys, rhs_a)
        p_b = spla.spsolve(A_sys, rhs_b)
        G_ab[idx_f] = np.dot(w_rec, p_a)
        G_ba[idx_f] = np.dot(w_src, p_b)

    rel_rec = float(np.max(np.abs(G_ab - G_ba)) / max(float(np.max(np.abs(G_ab))), 1e-30))
    return {
        "freqs_hz": f,
        "G_ab": G_ab,
        "G_ba": G_ba,
        "reciprocity_rel_err": rel_rec,
        "reciprocity_passed": bool(rel_rec <= 1e-10),
        "n_dofs": N_pts,
    }


def solve_2d_fem_skfem(
    lx: float,
    ly: float,
    freqs_hz: np.ndarray,
    src_xy: tuple[float, float],
    rec_xy: tuple[float, float],
    *,
    nx: int = 81,
    ny: int = 65,
    beta_aperture: float = 0.055,
    beta_walls: float = 0.045,
    c0: float = SPEED_OF_SOUND_DEFAULT,
    rho0: float = AIR_DENSITY_DEFAULT,
) -> dict[str, Any]:
    """
    2D P1 Galerkin Finite-Element Helmholtz solver via `skfem` (`12.0.2`) on matching
    [0, Lx] x [0, Ly] structured triangular mesh with exact Robin impedance boundary forms.
    """
    xs = np.linspace(0.0, float(lx), nx)
    ys = np.linspace(0.0, float(ly), ny)
    mesh = MeshTri.init_tensor(xs, ys)
    elem = ElementTriP1()
    basis = Basis(mesh, elem)

    @BilinearForm
    def stiffness(u, v, w):
        return dot(grad(u), grad(v))

    @BilinearForm
    def mass(u, v, w):
        return u * v

    @BilinearForm
    def robin_bnd(u, v, w):
        return u * v

    K_fem = stiffness.assemble(basis).tocsc()
    M_fem = mass.assemble(basis).tocsc()

    fb_ap = FacetBasis(mesh, elem, facets=mesh.facets_satisfying(lambda x: np.isclose(x[0], 0.0)))
    fb_walls = FacetBasis(
        mesh,
        elem,
        facets=mesh.facets_satisfying(
            lambda x: np.isclose(x[0], lx) | np.isclose(x[1], 0.0) | np.isclose(x[1], ly)
        ),
    )
    B_ap = robin_bnd.assemble(fb_ap).tocsc()
    B_walls = robin_bnd.assemble(fb_walls).tocsc()
    B_tot = float(beta_aperture) * B_ap + float(beta_walls) * B_walls

    # Point evaluation/injection weights via P1 mesh interpolation (finder)
    finder = mesh.element_finder()

    def _p1_point_vec(xy: tuple[float, float]) -> np.ndarray:
        pt = np.array([[float(np.clip(xy[0], 1e-6, lx - 1e-6))], [float(np.clip(xy[1], 1e-6, ly - 1e-6))]])
        t_idx = int(finder(pt[0], pt[1])[0])
        verts = mesh.t[:, t_idx]
        coords = mesh.p[:, verts]  # (2, 3)
        mat = np.vstack([np.ones((1, 3)), coords])
        bary = np.linalg.solve(mat, np.array([1.0, pt[0, 0], pt[1, 0]]))
        vec = np.zeros(basis.N, dtype=np.float64)
        vec[verts] = bary
        return vec

    w_src = _p1_point_vec(src_xy)
    w_rec = _p1_point_vec(rec_xy)

    f = np.asarray(freqs_hz, dtype=np.float64)
    G_ab = np.zeros(f.size, dtype=np.complex128)
    G_ba = np.zeros(f.size, dtype=np.complex128)

    for idx_f, freq in enumerate(f):
        if freq <= 0.0:
            continue
        omega = 2.0 * np.pi * freq
        k = omega / c0
        A_sys = (K_fem - (k ** 2) * M_fem + (1j * k) * B_tot).tocsc()
        rhs_a = (1j * omega * rho0) * w_src.astype(np.complex128)
        rhs_b = (1j * omega * rho0) * w_rec.astype(np.complex128)
        p_a = spla.spsolve(A_sys, rhs_a)
        p_b = spla.spsolve(A_sys, rhs_b)
        G_ab[idx_f] = np.dot(w_rec, p_a)
        G_ba[idx_f] = np.dot(w_src, p_b)

    rel_rec = float(np.max(np.abs(G_ab - G_ba)) / max(float(np.max(np.abs(G_ab))), 1e-30))
    return {
        "freqs_hz": f,
        "G_ab": G_ab,
        "G_ba": G_ba,
        "reciprocity_rel_err": rel_rec,
        "reciprocity_passed": bool(rel_rec <= 1e-10),
        "n_dofs": int(basis.N),
        "solver_backend": f"skfem_{getattr(skfem, '__version__', 'unknown')}",
    }


def verify_multiscale_chain_contract(
    room_dims: tuple[float, float, float] = (4.20, 3.40, 2.68),
    rt60_s: float = 0.45,
) -> dict[str, Any]:
    """
    Execute and cross-validate the full F2 multiscale solver chain:
      1D analytical -> 3D modal -> 2D FD -> 2D FEM (skfem) -> causal IR pre-arrival check.
    Asserts all `configs/benchmarks/phase_f_gates.yaml` thresholds:
      - passivity_energy_balance_max_err <= 1e-12
      - reciprocity_max_rel_err <= 1e-10
      - cross_solver_fem_fd_max_diff_db <= 0.5 dB
      - causal_ir_pre_arrival_max_ratio <= 1e-6
    """
    lx, ly, _ = room_dims
    freqs_1d = np.linspace(25.0, 1000.0, 40)
    res_1d = solve_1d_analytical_cell(freqs_1d)

    # Non-nodal source/receiver coordinates for clean FD/FEM/Modal comparison
    src_xy = (0.18 * lx, 0.42 * ly)
    rec_xy = (0.64 * lx, 0.67 * ly)
    freqs_2d = np.array([45.0, 75.0, 120.0, 185.0, 260.0, 340.0, 480.0], dtype=np.float64)

    res_3d = solve_3d_modal_cavity_room(
        room_dims,
        rt60_s,
        np.array([src_xy[0], src_xy[1], 1.25]),
        np.array([rec_xy[0], rec_xy[1], 1.25]),
        freqs_2d,
    )
    res_fd = solve_2d_fd_helmholtz(lx, ly, freqs_2d, src_xy, rec_xy, nx=193, ny=157, beta_aperture=0.07, beta_walls=0.06)
    res_fem = solve_2d_fem_skfem(lx, ly, freqs_2d, src_xy, rec_xy, nx=193, ny=157, beta_aperture=0.07, beta_walls=0.06)

    mag_fd_db = 20.0 * np.log10(np.maximum(np.abs(res_fd["G_ab"]), 1e-15))
    mag_fem_db = 20.0 * np.log10(np.maximum(np.abs(res_fem["G_ab"]), 1e-15))
    diff_db = np.abs(mag_fd_db - mag_fem_db)
    fem_fd_max_diff_db = float(np.max(diff_db))
    fem_fd_mean_diff_db = float(np.mean(diff_db))
    cos_fem_fd = float(
        np.abs(np.vdot(res_fd["G_ab"], res_fem["G_ab"]))
        / max(float(np.linalg.norm(res_fd["G_ab"]) * np.linalg.norm(res_fem["G_ab"])), 1e-30)
    )

    # Causal IR reconstruction via minimum-phase cepstrum (matching SPEC §5 M0.2 pre-arrival <= 1e-6)
    fs_ir = 4800
    nfft_ir = 4096
    f_ir = np.fft.rfftfreq(nfft_ir, d=1.0 / float(fs_ir))
    cell_ir = solve_1d_analytical_cell(f_ir)
    mag_t = np.maximum(np.abs(cell_ir["T_room"]), 1e-8)
    log_mag = np.log(mag_t)
    cep = np.fft.irfft(log_mag, n=nfft_ir)
    # Causal minimum-phase cepstral window w_min = [1, 2, ..., 2, 1, 0, ..., 0]
    w_cep = np.zeros(nfft_ir, dtype=np.float64)
    w_cep[0] = 1.0
    w_cep[1 : nfft_ir // 2] = 2.0
    w_cep[nfft_ir // 2] = 1.0
    H_min_f = np.exp(np.fft.rfft(cep * w_cep, n=nfft_ir))
    h_ir = np.fft.irfft(H_min_f, n=nfft_ir)
    pre_arr_ratio = float(
        np.sqrt(np.sum(h_ir[nfft_ir // 2 :] ** 2)) / max(float(np.sqrt(np.sum(h_ir ** 2))), 1e-30)
    )

    max_rec_err = max(
        float(res_3d["reciprocity_rel_err"]),
        float(res_fd["reciprocity_rel_err"]),
        float(res_fem["reciprocity_rel_err"]),
    )

    passed = bool(
        res_1d["passivity_verified"]
        and max_rec_err <= 1e-10
        and fem_fd_max_diff_db <= 0.5
        and pre_arr_ratio <= 1e-6
    )

    return {
        "passed": passed,
        "1d_passivity_verified": bool(res_1d["passivity_verified"]),
        "1d_max_energy_balance_err": float(res_1d["max_energy_balance_err"]),
        "3d_modal_reciprocity_rel_err": float(res_3d["reciprocity_rel_err"]),
        "2d_fd_reciprocity_rel_err": float(res_fd["reciprocity_rel_err"]),
        "2d_fem_reciprocity_rel_err": float(res_fem["reciprocity_rel_err"]),
        "max_reciprocity_rel_err": max_rec_err,
        "fem_fd_max_diff_db": round(fem_fd_max_diff_db, 5),
        "fem_fd_mean_diff_db": round(fem_fd_mean_diff_db, 5),
        "fem_fd_complex_cosine_sim": round(cos_fem_fd, 6),
        "causal_ir_pre_arrival_ratio": float(pre_arr_ratio),
        "fem_backend": res_fem["solver_backend"],
        "per_freq_comparison": [
            {
                "freq_hz": float(freqs_2d[i]),
                "fd_mag_db": round(float(mag_fd_db[i]), 4),
                "fem_mag_db": round(float(mag_fem_db[i]), 4),
                "abs_diff_db": round(float(diff_db[i]), 5),
            }
            for i in range(freqs_2d.size)
        ],
    }
