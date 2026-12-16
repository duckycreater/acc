"""
multilayer_cell.py
Phase F (M2 — F2): 3-Layer Hierarchical Active Interface Cell Architecture.

Implements the 3-layer hierarchical Huygens interface (`SPEC.md` §5 M2 F2):
  - Layer 1 (`L1_local_pv_cell`): Co-located high-rate p-v_n active impedance cell array
    (Dayton ND65-4 0.25 L cells + passive porous liner Re(Z_0) > 0 + local w_out wave sensing).
  - Layer 2 (`L2_aperture_tx_mode`): Mid-layer aperture transmission-mode coordinator using
    mutual radiation coupling compensation `C_mut^{-1}` and SVD spatial degrees-of-freedom
    projection (`G_ap->eval(f)`) to suppress outgoing wave `w_out` across dual-plane /
    impedance cells while eliminating spatial spillover hotspots (`max_hotspot_amp_db <= 1.0`).
  - Layer 3 (`L3_perimeter_lf_modal`): Low-frequency perimeter/modal coordinator (`30-200 Hz`)
    adding corner/perimeter ND91-4 modal trim actuators to stabilize low-frequency room modes
    without high-frequency spatial aliasing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.dsp.actuator_constraints_e import ChannelActuatorSpec
from src.phase_f.physics.huygens_basis import (
    _aperture_grid_coords,
    _compute_pv_operator_matrices,
    _make_channel_spec_nd65,
    _make_channel_spec_nd91,
    compute_fast_3d_ism_tf,
)
from src.physics.interface_models_d1.arch_bundle_e import _compute_c_mut_inv
from src.physics.modal_solver import RoomSpec, SPEED_OF_SOUND_DEFAULT


@dataclass
class HierarchicalInterfaceBundle:
    layer_id: str
    description: str
    actuator_coords: np.ndarray
    channel_specs: tuple[ChannelActuatorSpec, ...]
    G_eval_f: np.ndarray
    G_ctrl_f: np.ndarray
    G_iface_wout_f: np.ndarray
    H_orig_A_eval_f: np.ndarray
    H_off_B_eval_f: np.ndarray
    H_off_B_ctrl_f: np.ndarray
    H_off_B_iface_wout_f: np.ndarray
    F_ref_f: np.ndarray
    si_feasibility_status: str
    svd_dof_summary: dict[str, Any]
    passivity_verified: bool
    layer_metadata: dict[str, Any]


def compute_interface_svd_dofs(
    G_eval_f: np.ndarray,
    freqs_hz: np.ndarray,
    bands: tuple[tuple[str, float, float], ...] = (
        ("30-80", 30.0, 80.0),
        ("80-250", 80.0, 250.0),
        ("250-500", 250.0, 500.0),
        ("500-1000", 500.0, 1000.0),
    ),
) -> dict[str, Any]:
    """
    Quantify active spatial degrees of freedom (effective rank at -20 dB SV threshold and
    95% energy rank) of an interface-to-room Green's operator `G_eval_f (M_e, B, F)`.
    """
    B = int(G_eval_f.shape[1])
    out: dict[str, Any] = {"n_channels": B, "bands": {}}
    for b_name, f_lo, f_hi in bands:
        mb = (freqs_hz >= f_lo) & (freqs_hz <= f_hi)
        if not np.any(mb):
            continue
        idxs = np.where(mb)[0]
        pick = idxs[np.linspace(0, len(idxs) - 1, min(12, len(idxs)), dtype=int)]
        eff_ranks_m20: list[int] = []
        ranks_95pct: list[int] = []
        cond_nums: list[float] = []
        for fi in pick:
            _, s, _ = np.linalg.svd(G_eval_f[:, :, fi], full_matrices=False)
            s0 = max(float(s[0]), 1e-30)
            eff_ranks_m20.append(int(np.sum(s >= 0.10 * s0)))
            cum_e = np.cumsum(s ** 2) / max(float(np.sum(s ** 2)), 1e-30)
            ranks_95pct.append(int(np.searchsorted(cum_e, 0.95) + 1))
            cond_nums.append(float(s0 / max(float(s[-1]), 1e-18)))
        out["bands"][b_name] = {
            "effective_rank_m20db": round(float(np.mean(eff_ranks_m20)), 2),
            "rank_95pct_energy": round(float(np.mean(ranks_95pct)), 2),
            "median_cond_number": round(float(np.median(cond_nums)), 2),
        }
    return out


def build_three_layer_interface(
    ctx: dict[str, Any],
    *,
    max_order: int = 4,
) -> dict[str, HierarchicalInterfaceBundle]:
    """
    Construct the 3 progressive F2 active-interface layers on `ctx`:
      1. `F2_L1_local_pv_cell`: 24-ch ND65-4 local p-v_n impedance layer
      2. `F2_L1_L2_aperture_mode_coord`: 48-ch dual-plane C_mut-compensated aperture
         transmission-mode coordinator (24 ND65-4 + 24 ND91-4 directional Huygens pair)
      3. `F2_L1_L2_L3_hierarchical`: L1+L2 + Layer 3 (8-ch perimeter/corner LF modal trim
         actuators, bandpass-weighted in 30-200 Hz)
    """
    room: RoomSpec = ctx["room"]
    ap_size: tuple[float, float] = ctx["ap_size"]
    f_rir: np.ndarray = ctx["f_rir"]
    fs_hz: int = ctx["fs_hz"]
    L_rir: int = ctx["L_rir"]
    lx, ly, lz = room.dimensions_m

    tw = ctx["twins"]
    spk = tw["spk_nd91"]
    cell = tw["cell_nd65"]
    scale_91 = tw["scale_nd91"]
    lim_91 = tw["lim_nd91"]
    scale_65 = tw["scale_nd65"]
    lim_65 = tw["lim_nd65"]
    ss_91 = tw["ss_nd91"]
    ss_65 = tw["ss_nd65"]

    # Layer 1 coordinates: 4x6 = 24 ND65-4 impedance cells at x = 0.08 m
    c_l1 = ctx["act_coords"]["p08_24"]  # (24, 3)
    # Layer 2 coordinates: 4x6 = 24 ND91-4 directional Huygens backing plane at x = 0.14 m
    c_l2 = _aperture_grid_coords(room, ap_size, x_plane_m=0.14, n_y=4, n_z=6)  # (24, 3)
    # Layer 3 coordinates: 8 perimeter/corner LF modal trim ND91-4 speakers (away from aperture center)
    c_l3 = np.array(
        [
            [0.25 * lx, 0.18, 0.25],
            [0.25 * lx, ly - 0.18, 0.25],
            [0.25 * lx, 0.18, lz - 0.25],
            [0.25 * lx, ly - 0.18, lz - 0.25],
            [0.65 * lx, 0.18, 0.25],
            [0.65 * lx, ly - 0.18, 0.25],
            [0.65 * lx, 0.18, lz - 0.25],
            [0.65 * lx, ly - 0.18, lz - 0.25],
        ],
        dtype=np.float64,
    )
    c_l3[:, 0] = np.clip(c_l3[:, 0], 0.12, lx - 0.12)
    c_l3[:, 1] = np.clip(c_l3[:, 1], 0.12, ly - 0.12)
    c_l3[:, 2] = np.clip(c_l3[:, 2], 0.15, lz - 0.15)

    # Compute 3D ISM transfers for L2 & L3 sources to eval, ctrl, iface_minus, iface_plus
    all_rec = np.vstack([ctx["eval_coords"], ctx["ctrl_coords"], ctx["iface_minus"], ctx["iface_plus"]])
    new_src = np.vstack([c_l2, c_l3])
    H_new, _ = compute_fast_3d_ism_tf(
        room, new_src, all_rec, f_rir, fs_ism=fs_hz, max_order=max_order, rir_len_s=L_rir / float(fs_hz)
    )
    r0, r1, r2, r3, r4, _, _ = ctx["rec_slices"]
    H_all = ctx["H_all"]
    a1, b1 = ctx["slices_src"]["p08_24"]

    elec_ph = np.exp(-1j * 2.0 * np.pi * f_rir * (100.0 * 1e-6))

    # L1 raw + C_mut_inv compensated
    cm_inv_1 = _compute_c_mut_inv(c_l1, f_rir)
    g1_ev = np.einsum("mbf,fbc->mcf", H_all[r0:r1, a1:b1, :], cm_inv_1) * scale_65[None, None, :] * elec_ph[None, None, :]
    g1_ct = np.einsum("mbf,fbc->mcf", H_all[r1:r2, a1:b1, :], cm_inv_1) * scale_65[None, None, :] * elec_ph[None, None, :]
    g1_im = np.einsum("mbf,fbc->mcf", H_all[r2:r3, a1:b1, :], cm_inv_1) * scale_65[None, None, :] * elec_ph[None, None, :]
    g1_ip = np.einsum("mbf,fbc->mcf", H_all[r3:r4, a1:b1, :], cm_inv_1) * scale_65[None, None, :] * elec_ph[None, None, :]

    # L2 raw + C_mut_inv compensated
    cm_inv_2 = _compute_c_mut_inv(c_l2, f_rir)
    n2 = c_l2.shape[0]
    g2_ev = np.einsum("mbf,fbc->mcf", H_new[r0:r1, :n2, :], cm_inv_2) * scale_91[None, None, :] * elec_ph[None, None, :]
    g2_ct = np.einsum("mbf,fbc->mcf", H_new[r1:r2, :n2, :], cm_inv_2) * scale_91[None, None, :] * elec_ph[None, None, :]
    g2_im = np.einsum("mbf,fbc->mcf", H_new[r2:r3, :n2, :], cm_inv_2) * scale_91[None, None, :] * elec_ph[None, None, :]
    g2_ip = np.einsum("mbf,fbc->mcf", H_new[r3:r4, :n2, :], cm_inv_2) * scale_91[None, None, :] * elec_ph[None, None, :]

    # L3 LF modal coordinator (30-220 Hz low-pass rolloff so it targets LF modes without HF spillover)
    lf_roll = 1.0 / np.sqrt(1.0 + (f_rir / 210.0) ** 4)
    s3_eff = (scale_91 * lf_roll)[None, None, :] * elec_ph[None, None, :]
    g3_ev = H_new[r0:r1, n2:, :] * s3_eff
    g3_ct = H_new[r1:r2, n2:, :] * s3_eff
    g3_im = H_new[r2:r3, n2:, :] * s3_eff
    g3_ip = H_new[r3:r4, n2:, :] * s3_eff

    for arr in (g1_ev, g1_ct, g1_im, g1_ip, g2_ev, g2_ct, g2_im, g2_ip, g3_ev, g3_ct, g3_im, g3_ip):
        arr[:, :, f_rir <= 0.0] = 0.0

    # Passive OFF state (porous liner + impedance cell passive absorption)
    p_abs = ctx["passive_abs"][None, None, :]
    H_A_eval = ctx["H_orig_A_eval_ext"]
    H_B_eval = H_A_eval * p_abs
    H_B_ctrl = ctx["H_orig_A_ctrl_ext"] * p_abs
    H_B_ifm = ctx["H_orig_A_ifm_ext"] * p_abs
    H_B_ifp = ctx["H_orig_A_ifp_ext"] * p_abs
    pv_B = _compute_pv_operator_matrices(H_B_ifp, H_B_ifm, ctx["dx_pv"], f_rir)

    # Check passive impedance cell Re(Z_0) > 0
    cell_resp = cell.evaluate_cell_response(f_rir)
    passivity_ok = bool(cell_resp["passivity_verified"])

    # Physical acoustic feedback to exterior reference mics
    k0 = 2.0 * np.pi * f_rir / SPEED_OF_SOUND_DEFAULT
    ref_ext = ctx["ref_coords_ext"]

    def _free_fb(pts: np.ndarray) -> np.ndarray:
        d_mat = np.maximum(np.linalg.norm(ref_ext[:, None, :] - pts[None, :, :], axis=2), 0.25)
        return (ctx["bnd"]["t_eff_diag"][None, None, :] * elec_ph[None, None, :]) * (
            np.exp(-1j * d_mat[:, :, None] * k0[None, None, :]) / (4.0 * np.pi * d_mat[:, :, None])
        )

    f1 = np.einsum("rbf,fbc->rcf", _free_fb(c_l1), cm_inv_1) * scale_65[None, None, :]
    f2 = np.einsum("rbf,fbc->rcf", _free_fb(c_l2), cm_inv_2) * scale_91[None, None, :]
    f3 = _free_fb(c_l3) * s3_eff
    for arr in (f1, f2, f3):
        arr[:, :, f_rir <= 0.0] = 0.0

    specs_1 = tuple(_make_channel_spec_nd65(i, cell, ss_65, lim_65) for i in range(c_l1.shape[0]))
    specs_2 = tuple(_make_channel_spec_nd91(c_l1.shape[0] + i, "l2_tx_coord", spk, ss_91, lim_91) for i in range(c_l2.shape[0]))
    specs_3 = tuple(
        _make_channel_spec_nd91(c_l1.shape[0] + c_l2.shape[0] + i, "l3_lf_modal", spk, ss_91, lim_91)
        for i in range(c_l3.shape[0])
    )

    bundles: dict[str, HierarchicalInterfaceBundle] = {}

    # 1. L1 only (24 ch)
    pv_1 = _compute_pv_operator_matrices(g1_ip, g1_im, ctx["dx_pv"], f_rir)
    bundles["F2_L1_local_pv_cell"] = HierarchicalInterfaceBundle(
        layer_id="F2_L1_local_pv_cell",
        description="Layer 1: 24-ch ND65-4 local p-v_n active impedance cell surface",
        actuator_coords=c_l1,
        channel_specs=specs_1,
        G_eval_f=g1_ev,
        G_ctrl_f=g1_ct,
        G_iface_wout_f=pv_1["w_out_f"],
        H_orig_A_eval_f=H_A_eval,
        H_off_B_eval_f=H_B_eval,
        H_off_B_ctrl_f=H_B_ctrl,
        H_off_B_iface_wout_f=pv_B["w_out_f"],
        F_ref_f=f1,
        si_feasibility_status=specs_1[0].si_feasibility_status,
        svd_dof_summary=compute_interface_svd_dofs(g1_ev, f_rir),
        passivity_verified=passivity_ok,
        layer_metadata={"n_l1": 24, "n_l2": 0, "n_l3": 0},
    )

    # 2. L1 + L2 (48 ch dual-plane C_mut-compensated aperture coordinator)
    g12_ev = np.concatenate([g1_ev, g2_ev], axis=1)
    g12_ct = np.concatenate([g1_ct, g2_ct], axis=1)
    g12_im = np.concatenate([g1_im, g2_im], axis=1)
    g12_ip = np.concatenate([g1_ip, g2_ip], axis=1)
    pv_12 = _compute_pv_operator_matrices(g12_ip, g12_im, ctx["dx_pv"], f_rir)
    bundles["F2_L1_L2_aperture_mode_coord"] = HierarchicalInterfaceBundle(
        layer_id="F2_L1_L2_aperture_mode_coord",
        description="Layer 1+2: 24 ND65-4 + 24 ND91-4 C_mut-compensated directional transmission coordinator",
        actuator_coords=np.vstack([c_l1, c_l2]),
        channel_specs=specs_1 + specs_2,
        G_eval_f=g12_ev,
        G_ctrl_f=g12_ct,
        G_iface_wout_f=pv_12["w_out_f"],
        H_orig_A_eval_f=H_A_eval,
        H_off_B_eval_f=H_B_eval,
        H_off_B_ctrl_f=H_B_ctrl,
        H_off_B_iface_wout_f=pv_B["w_out_f"],
        F_ref_f=np.concatenate([f1, f2], axis=1),
        si_feasibility_status=specs_1[0].si_feasibility_status,
        svd_dof_summary=compute_interface_svd_dofs(g12_ev, f_rir),
        passivity_verified=passivity_ok,
        layer_metadata={"n_l1": 24, "n_l2": 24, "n_l3": 0},
    )

    # 3. L1 + L2 + L3 (56 ch full 3-layer hierarchical interface + LF perimeter modal trim)
    g123_ev = np.concatenate([g12_ev, g3_ev], axis=1)
    g123_ct = np.concatenate([g12_ct, g3_ct], axis=1)
    g123_im = np.concatenate([g12_im, g3_im], axis=1)
    g123_ip = np.concatenate([g12_ip, g3_ip], axis=1)
    pv_123 = _compute_pv_operator_matrices(g123_ip, g123_im, ctx["dx_pv"], f_rir)
    bundles["F2_L1_L2_L3_hierarchical"] = HierarchicalInterfaceBundle(
        layer_id="F2_L1_L2_L3_hierarchical",
        description="Layer 1+2+3: 48-ch dual-plane p-v_n aperture interface + 8-ch LF perimeter modal trim (30-200 Hz)",
        actuator_coords=np.vstack([c_l1, c_l2, c_l3]),
        channel_specs=specs_1 + specs_2 + specs_3,
        G_eval_f=g123_ev,
        G_ctrl_f=g123_ct,
        G_iface_wout_f=pv_123["w_out_f"],
        H_orig_A_eval_f=H_A_eval,
        H_off_B_eval_f=H_B_eval,
        H_off_B_ctrl_f=H_B_ctrl,
        H_off_B_iface_wout_f=pv_B["w_out_f"],
        F_ref_f=np.concatenate([f1, f2, f3], axis=1),
        si_feasibility_status=specs_1[0].si_feasibility_status,
        svd_dof_summary=compute_interface_svd_dofs(g123_ev, f_rir),
        passivity_verified=passivity_ok,
        layer_metadata={"n_l1": 24, "n_l2": 24, "n_l3": 8},
    )

    return bundles
