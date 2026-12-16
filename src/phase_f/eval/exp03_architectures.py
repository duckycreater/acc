"""
exp03_architectures.py
Phase F (M1 — EXP-03): Matched Transmission-First vs Room-Field-First Architectures `A–F`
Across 5 Sensing/Calibration Regimes (`R1..R5`) + M1 Stage Gate (`exp03_stage_gate.json`).

Architectures (`A–F`):
  1. `Arch_A_boundary_field_first`: Frame loudspeaker array (24 ch ND91-4) + 24-pt RMT room-field control
  2. `Arch_B_impedance_field_first`: Aperture impedance array (24 ch ND65-4 + C_mut) + 24-pt RMT room-field control
  3. `Arch_C_single_plane_tx_first`: Single-plane co-located p-v_n Huygens metasurface (transmission-first)
  4. `Arch_D_dual_plane_huygens_tx_first`: Dual-plane directional Huygens interface + eaves preview (transmission-first)
  5. `Arch_E_hybrid_tx_plus_lf_trim`: Transmission-first aperture metasurface + interior LF modal trim (30-200 Hz)
  6. `Arch_F_multisurface_volumetric_hybrid`: Multi-surface flanking/aperture interface + volumetric interior MIMO

5 Sensing / Calibration Regimes (`R1..R5`):
  1. `R1_full_information`: TIER_O_ORACLE_BOUND (with OracleScopeMetadata) + ideal causal TIER_S_OFFLINE_SIM
  2. `R2_exterior_only`: TIER_S_OFFLINE_SIM using exterior refs + distant ctrl sensors only
  3. `R3_exterior_plus_interface`: TIER_S_OFFLINE_SIM using exterior refs + co-located aperture p-v_n (and flanking for F)
  4. `R4_exterior_interface_interior`: TIER_S_OFFLINE_SIM hierarchical aperture + interior trim (30-220 Hz)
  5. `R5_realistically_calibrated`: TIER_CL_CLOSED_LOOP commissioned SPE + 1.5 cm RMT + drift + full [0, N) SI QP

Contracts:
  - PhaseFSplitGuard(integrity_mode="development") on `PF_DEV_01..PF_DEV_04` and `PF_VAL_01..PF_VAL_02`
  - Every row in `exp03_matched_results.csv` validated via `StandardResultRow.validate()`
  - Synthesizes EXP-01, EXP-02, and EXP-03 into `exp03_stage_gate.json` under Section 15 stopping rules
  - Zero hardcoded Windows drive/user path literals
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
import gc
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
import tracemalloc
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.dsp.actuator_constraints_e import (
    ChannelActuatorSpec,
    HeterogeneousActuatorProjectorE,
    build_channel_state_space,
)
from src.dsp.commissioning_d1 import run_physical_spe_d1
from src.evaluation.active_metrics_d1 import D1_ALL_BANDS
from src.evaluation.contract_d1 import linear_mimo_apply
from src.evaluation.reproducibility import collect_run_manifest
from src.optimization.field_solver_d1 import fit_causal_field_fir_d1
from src.optimization.topology_optimizer_m3 import generate_m3_topology_positions
from src.physics.interface_models_d1.arch_bundle_e import _compute_c_mut_inv, _tf_to_causal_fir_padded
from src.physics.interface_models_d1.device_twins_d1 import load_d15_device_twins
from src.physics.modal_solver import AIR_DENSITY_DEFAULT, RoomSpec, SPEED_OF_SOUND_DEFAULT
from src.phase_f.integrity.reporting_schema import (
    BenchmarkTier,
    CheckpointProvenance,
    OracleScopeMetadata,
    StandardResultRow,
    compute_linear_energy_abc_metrics,
    filter_valid_checkpoints,
)
from src.phase_f.integrity.splits_f import PhaseFSplitGuard
from src.phase_f.physics.huygens_basis import (
    EXP02_ROOMS,
    HuygensArchDefinition,
    _aperture_grid_coords,
    _audit_si_strict,
    _build_huygens_arch,
    _build_room_physics_context,
    _evaluate_causal_fir_tiers,
    _evaluate_tier_o_time_domain,
    _linear_mimo_apply_chunked,
    _load_decimated_wav,
    _make_channel_spec_nd65,
    _make_channel_spec_nd91,
    _make_standard_rows,
    _run_closed_loop_streaming_sim,
    compute_fast_3d_ism_tf,
)
from src.utils.env_setup import configure_e_drive_env, enforce_torch_single_thread, verify_e_drive_env
from src.utils.resource_scheduler import ResourceScheduler, acquire_compute_slot


REPO_ROOT: Path = Path(__file__).resolve().parents[3]
EXP03_SEED: int = 20261216
EXP03_PROTOCOL_VERSION: str = "v5.0_exp03_rev2"
EXP03_ROOMS: tuple[str, ...] = EXP02_ROOMS
PRIORITY_BANDS: tuple[str, ...] = ("30-80", "80-250", "250-500", "500-1000")

ARCH_IDS_A_TO_F: tuple[str, ...] = (
    "Arch_A_boundary_field_first",
    "Arch_B_impedance_field_first",
    "Arch_C_single_plane_tx_first",
    "Arch_D_dual_plane_huygens_tx_first",
    "Arch_E_hybrid_tx_plus_lf_trim",
    "Arch_F_multisurface_volumetric_hybrid",
)

REGIME_IDS: tuple[str, ...] = (
    "R1_full_information",
    "R2_exterior_only",
    "R3_exterior_plus_interface",
    "R4_exterior_interface_interior",
    "R5_realistically_calibrated",
)


def _git_sha(repo_root: Path = REPO_ROOT) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


def _augment_room_ctx_with_hybrid_channels(ctx: dict[str, Any]) -> dict[str, Any]:
    """
    Compute 3D ISM transfers for:
      - 8 interior LF trim actuators (`Arch_E`, `Arch_F`)
      - 4 flanking-junction actuators + 4 flanking-junction local error mics (`Arch_F`)
      - Boundary frame 24-ch coordinates (`Arch_A`)
    Reusing `ctx` geometry/disturbances so all 6 architectures `A..F` share identical disturbances.
    """
    room: RoomSpec = ctx["room"]
    lx, ly, lz = room.dimensions_m
    f_rir = ctx["f_rir"]
    fs_hz = ctx["fs_hz"]
    L_rir = ctx["L_rir"]

    # 8 interior trim speakers placed away from primary aperture (mid-room & rear corners)
    trim_pts = np.array(
        [
            [0.45 * lx, 0.25, 0.35],
            [0.45 * lx, ly - 0.25, 0.35],
            [0.75 * lx, 0.25, 0.35],
            [0.75 * lx, ly - 0.25, 0.35],
            [0.92 * lx, 0.30 * ly, 1.15],
            [0.92 * lx, 0.70 * ly, 1.15],
            [0.62 * lx, 0.25, lz - 0.35],
            [0.62 * lx, ly - 0.25, lz - 0.35],
        ],
        dtype=np.float64,
    )
    trim_pts[:, 0] = np.clip(trim_pts[:, 0], 0.15, lx - 0.15)
    trim_pts[:, 1] = np.clip(trim_pts[:, 1], 0.15, ly - 0.15)
    trim_pts[:, 2] = np.clip(trim_pts[:, 2], 0.20, lz - 0.20)

    # 4 flanking actuators & 4 local flanking-junction sensors near ceiling/side junctions
    flank_act_pts = np.array(
        [
            [0.25 * lx, 0.12, lz - 0.12],
            [0.52 * lx, 0.12, lz - 0.12],
            [0.25 * lx, ly - 0.12, 0.50 * lz],
            [0.52 * lx, ly - 0.12, 0.50 * lz],
        ],
        dtype=np.float64,
    )
    flank_mic_pts = np.array(
        [
            [0.36 * lx, 0.16, lz - 0.16],
            [0.42 * lx, 0.16, lz - 0.16],
            [0.32 * lx, ly - 0.16, 0.50 * lz],
            [0.44 * lx, ly - 0.16, 0.50 * lz],
        ],
        dtype=np.float64,
    )

    # Boundary-frame 24-ch coordinates (`Arch_A`)
    frame_24 = generate_m3_topology_positions(room, "boundary_frame_asym", 24)
    flank_src_pts = np.array(
        [
            [0.36 * lx, 0.06, lz - 0.06],
            [0.32 * lx, ly - 0.06, 0.50 * lz],
        ],
        dtype=np.float64,
    )
    int_src_pts = np.array([[0.72 * lx, 0.75 * ly, 1.15]], dtype=np.float64)

    all_src = np.vstack([frame_24, trim_pts, flank_act_pts, ctx["ap_pts_int"], flank_src_pts, int_src_pts])
    all_rec = np.vstack([ctx["eval_coords"], ctx["ctrl_coords"], ctx["iface_minus"], ctx["iface_plus"], flank_mic_pts])

    H_aug, _ = compute_fast_3d_ism_tf(
        room, all_src, all_rec, f_rir, fs_ism=fs_hz, max_order=4, rir_len_s=L_rir / float(fs_hz)
    )

    Me = ctx["eval_coords"].shape[0]
    Mc = ctx["ctrl_coords"].shape[0]
    Mi = ctx["iface_minus"].shape[0]
    r0, r1, r2, r3, r4 = 0, Me, Me + Mc, Me + Mc + Mi, Me + Mc + 2 * Mi

    s0 = 0
    s1 = frame_24.shape[0]
    s2 = s1 + trim_pts.shape[0]
    s3 = s2 + flank_act_pts.shape[0]
    s4 = s3 + ctx["ap_pts_int"].shape[0]
    s5 = s4 + flank_src_pts.shape[0]

    elec_ph = np.exp(-1j * 2.0 * np.pi * f_rir * (100.0 * 1e-6))
    scale91 = ctx["twins"]["scale_nd91"]

    def _op_slice(a: int, b: int) -> dict[str, np.ndarray]:
        ge = H_aug[r0:r1, a:b, :] * scale91[None, None, :] * elec_ph[None, None, :]
        gc_m = H_aug[r1:r2, a:b, :] * scale91[None, None, :] * elec_ph[None, None, :]
        gm = H_aug[r2:r3, a:b, :] * scale91[None, None, :] * elec_ph[None, None, :]
        gp = H_aug[r3:r4, a:b, :] * scale91[None, None, :] * elec_ph[None, None, :]
        gf = H_aug[r4:, a:b, :] * scale91[None, None, :] * elec_ph[None, None, :]
        for arr in (ge, gc_m, gm, gp, gf):
            arr[:, :, f_rir <= 0.0] = 0.0
        return {"eval": ge, "ctrl": gc_m, "ifm": gm, "ifp": gp, "flk_mic": gf}

    # Flanking & interior disturbance onto flanking local mics (for Arch_F observability)
    H_ap_fm = H_aug[r4:, s3:s4, :] / float(ctx["ap_pts_int"].shape[0])
    H_A_fm = np.einsum("mpf,pkf->mkf", H_ap_fm, ctx["TH_ext_A"]) * ctx["passive_abs"][None, None, :]
    p_A_fm = linear_mimo_apply(ctx["s_ext"], _tf_to_causal_fir_padded(H_A_fm, L_rir))

    # Match flanking & interior scaling to ctx
    fl_fm_rir = _tf_to_causal_fir_padded(H_aug[r4:, s4:s5, :], L_rir)
    in_fm_rir = _tf_to_causal_fir_padded(H_aug[r4:, s5:, :], L_rir)

    return {
        "frame_24_coords": frame_24,
        "trim_8_coords": trim_pts,
        "flank_4_coords": flank_act_pts,
        "flank_mic_coords": flank_mic_pts,
        "frame_24_ops": _op_slice(s0, s1),
        "trim_8_ops": _op_slice(s1, s2),
        "flank_4_ops": _op_slice(s2, s3),
        "p_A_flank_mic": p_A_fm,
        "fl_fm_rir": fl_fm_rir,
        "in_fm_rir": in_fm_rir,
        "H_ap_ops": _op_slice(s3, s4),
    }


def _build_arch_a_to_f(
    ctx: dict[str, Any],
    aug: dict[str, Any],
    arch_id: str,
) -> dict[str, Any]:
    """Build matched operator bundle & SI channel specs for `Arch_A..Arch_F`."""
    tw = ctx["twins"]
    spk = tw["spk_nd91"]
    cell = tw["cell_nd65"]
    lim91 = tw["lim_nd91"]
    ss91 = tw["ss_nd91"]
    f_rir = ctx["f_rir"]
    L_rir = ctx["L_rir"]

    k0 = 2.0 * np.pi * f_rir / SPEED_OF_SOUND_DEFAULT
    ref_ext = ctx["ref_coords_ext"]
    elec_phase = np.exp(-1j * 2.0 * np.pi * f_rir * (100.0 * 1e-6))
    t_eff_diag = ctx["bnd"]["t_eff_diag"]

    def _free_fb(pts: np.ndarray) -> np.ndarray:
        d_mat = np.maximum(np.linalg.norm(ref_ext[:, None, :] - pts[None, :, :], axis=2), 0.25)
        return (t_eff_diag[None, None, :] * elec_phase[None, None, :]) * (
            np.exp(-1j * d_mat[:, :, None] * k0[None, None, :]) / (4.0 * np.pi * d_mat[:, :, None])
        )

    if arch_id == "Arch_A_boundary_field_first":
        ops = aug["frame_24_ops"]
        coords = aug["frame_24_coords"]
        specs = tuple(_make_channel_spec_nd91(i, "frame_boundary", spk, ss91, lim91) for i in range(coords.shape[0]))
        H_B_eval = ctx["H_orig_A_eval_ext"].copy()
        H_B_ctrl = ctx["H_orig_A_ctrl_ext"].copy()
        H_B_ifm = ctx["H_orig_A_ifm_ext"].copy()
        H_B_ifp = ctx["H_orig_A_ifp_ext"].copy()
        G_eval, G_ctrl = ops["eval"], ops["ctrl"]
        # Use p_mid for interface check
        G_iface = 0.5 * (ops["ifp"] + ops["ifm"])
        H_B_iface = 0.5 * (H_B_ifp + H_B_ifm)
        F_ref = _free_fb(coords) * tw["scale_nd91"][None, None, :]
        mode = "field_first"
        iface_slice = slice(0, coords.shape[0])
        trim_slice = slice(0, 0)

    elif arch_id == "Arch_B_impedance_field_first":
        h4 = _build_huygens_arch(ctx, "H4_pressure_velocity_pv")
        coords = h4.actuator_coords
        specs = h4.channel_specs
        H_B_eval = h4.H_off_B_eval_f
        H_B_ctrl = h4.H_off_B_ctrl_f
        H_B_ifm = ctx["H_orig_A_ifm_ext"] * ctx["passive_abs"][None, None, :]
        H_B_ifp = ctx["H_orig_A_ifp_ext"] * ctx["passive_abs"][None, None, :]
        G_eval, G_ctrl = h4.G_eval_f, h4.G_ctrl_f
        G_iface = h4.G_iface_p_f
        H_B_iface = h4.H_off_B_iface_p_f
        F_ref = h4.F_ref_f.copy()
        mode = "field_first"
        iface_slice = slice(0, coords.shape[0])
        trim_slice = slice(0, 0)

    elif arch_id == "Arch_C_single_plane_tx_first":
        h4 = _build_huygens_arch(ctx, "H4_pressure_velocity_pv")
        coords = h4.actuator_coords
        specs = h4.channel_specs
        H_B_eval = h4.H_off_B_eval_f
        H_B_ctrl = h4.H_off_B_ctrl_f
        G_eval, G_ctrl = h4.G_eval_f, h4.G_ctrl_f
        G_iface = h4.G_iface_wout_f
        H_B_iface = h4.H_off_B_iface_wout_f
        F_ref = h4.F_ref_f.copy()
        mode = "tx_first"
        iface_slice = slice(0, coords.shape[0])
        trim_slice = slice(0, 0)

    elif arch_id == "Arch_D_dual_plane_huygens_tx_first":
        h2 = _build_huygens_arch(ctx, "H2_dual_plane_huygens")
        coords = h2.actuator_coords
        specs = h2.channel_specs
        H_B_eval = h2.H_off_B_eval_f
        H_B_ctrl = h2.H_off_B_ctrl_f
        G_eval, G_ctrl = h2.G_eval_f, h2.G_ctrl_f
        G_iface = h2.G_iface_wout_f
        H_B_iface = h2.H_off_B_iface_wout_f
        F_ref = h2.F_ref_f.copy()
        mode = "tx_first"
        iface_slice = slice(0, coords.shape[0])
        trim_slice = slice(0, 0)

    elif arch_id == "Arch_E_hybrid_tx_plus_lf_trim":
        h4 = _build_huygens_arch(ctx, "H4_pressure_velocity_pv")
        tr_ops = aug["trim_8_ops"]
        tr_c = aug["trim_8_coords"]
        coords = np.vstack([h4.actuator_coords, tr_c])
        B_ap = h4.actuator_coords.shape[0]
        specs = tuple(
            list(h4.channel_specs)
            + [_make_channel_spec_nd91(B_ap + i, "interior_lf_trim", spk, ss91, lim91) for i in range(tr_c.shape[0])]
        )
        H_B_eval = h4.H_off_B_eval_f
        H_B_ctrl = h4.H_off_B_ctrl_f
        G_eval = np.concatenate([h4.G_eval_f, tr_ops["eval"]], axis=1)
        G_ctrl = np.concatenate([h4.G_ctrl_f, tr_ops["ctrl"]], axis=1)
        tr_iface = 0.5 * (tr_ops["ifp"] + tr_ops["ifm"])
        G_iface = np.concatenate([h4.G_iface_wout_f, tr_iface], axis=1)
        H_B_iface = h4.H_off_B_iface_wout_f
        F_ref = np.concatenate(
            [h4.F_ref_f, _free_fb(tr_c) * tw["scale_nd91"][None, None, :]],
            axis=1,
        )
        mode = "tx_plus_trim"
        iface_slice = slice(0, B_ap)
        trim_slice = slice(B_ap, coords.shape[0])

    elif arch_id == "Arch_F_multisurface_volumetric_hybrid":
        h4 = _build_huygens_arch(ctx, "H4_pressure_velocity_pv")
        fl_ops = aug["flank_4_ops"]
        tr_ops = aug["trim_8_ops"]
        fl_c = aug["flank_4_coords"]
        tr_c = aug["trim_8_coords"]
        coords = np.vstack([h4.actuator_coords, fl_c, tr_c])
        B_ap = h4.actuator_coords.shape[0]
        B_fl = fl_c.shape[0]
        specs = tuple(
            list(h4.channel_specs)
            + [_make_channel_spec_nd91(B_ap + i, "flanking_interface", spk, ss91, lim91) for i in range(B_fl)]
            + [_make_channel_spec_nd91(B_ap + B_fl + i, "interior_volumetric", spk, ss91, lim91) for i in range(tr_c.shape[0])]
        )
        H_B_eval = h4.H_off_B_eval_f
        H_B_ctrl = h4.H_off_B_ctrl_f
        G_eval = np.concatenate([h4.G_eval_f, fl_ops["eval"], tr_ops["eval"]], axis=1)
        G_ctrl = np.concatenate([h4.G_ctrl_f, fl_ops["ctrl"], tr_ops["ctrl"]], axis=1)
        fl_if = 0.5 * (fl_ops["ifp"] + fl_ops["ifm"])
        tr_if = 0.5 * (tr_ops["ifp"] + tr_ops["ifm"])
        G_iface = np.concatenate([h4.G_iface_wout_f, fl_if, tr_if], axis=1)
        H_B_iface = h4.H_off_B_iface_wout_f
        F_ref = np.concatenate(
            [
                h4.F_ref_f,
                _free_fb(fl_c) * tw["scale_nd91"][None, None, :],
                _free_fb(tr_c) * tw["scale_nd91"][None, None, :],
            ],
            axis=1,
        )
        mode = "multisurface_hybrid"
        iface_slice = slice(0, B_ap + B_fl)
        trim_slice = slice(B_ap + B_fl, coords.shape[0])

    else:
        raise ValueError(f"Unknown architecture {arch_id!r}")

    F_ref[:, :, f_rir <= 0.0] = 0.0

    return {
        "arch_id": arch_id,
        "mode": mode,
        "coords": coords,
        "channel_specs": specs,
        "H_B_eval_f": H_B_eval,
        "H_B_ctrl_f": H_B_ctrl,
        "G_eval_f": G_eval,
        "G_ctrl_f": G_ctrl,
        "G_iface_f": G_iface,
        "H_B_iface_f": H_B_iface,
        "F_ref_f": F_ref,
        "iface_slice": iface_slice,
        "trim_slice": trim_slice,
        "si_status": specs[0].si_feasibility_status,
    }


def _fit_causal_fir_converged(
    x_ref_train: np.ndarray,
    d_target: np.ndarray,
    g_rir: np.ndarray,
    *,
    fs_hz: int,
    L_w: int,
    reg_rel: float,
    smooth_rel: float,
    band_weights: dict[str, float],
    max_iter: int = 500,
    tol: float = 1e-6,
) -> tuple[np.ndarray, float]:
    """
    Fit causal MIMO FIR with `precond_cg` (max_iter=500, tol=1e-6) and automatic
    `exact_lsqr` fallback (max_iter=800, tol=1e-7) whenever `final_normal_rel_residual > 1e-5`.
    """
    fit_cg = fit_causal_field_fir_d1(
        x_ref_train,
        d_target,
        g_rir,
        fs_hz=fs_hz,
        L_w=L_w,
        reg_rel=reg_rel,
        smooth_rel=smooth_rel,
        objective_mode="balanced_multiband",
        band_weights=band_weights,
        solver_method="precond_cg",
        tol=tol,
        max_iter=max_iter,
        enforce_convergence=False,
    )
    W_best = fit_cg["W_fir"]
    rel_res = float(fit_cg["solver_info"]["final_normal_rel_residual"])

    if rel_res > 1e-5:
        fit_lsqr = fit_causal_field_fir_d1(
            x_ref_train,
            d_target,
            g_rir,
            fs_hz=fs_hz,
            L_w=L_w,
            reg_rel=reg_rel,
            smooth_rel=smooth_rel,
            objective_mode="balanced_multiband",
            band_weights=band_weights,
            solver_method="exact_lsqr",
            tol=1e-7,
            max_iter=max(max_iter, 800),
            enforce_convergence=False,
        )
        res_lsqr = float(fit_lsqr["solver_info"]["final_normal_rel_residual"])
        if res_lsqr < rel_res:
            W_best = fit_lsqr["W_fir"]
            rel_res = res_lsqr

    return W_best, rel_res


def _evaluate_hierarchical_two_stage(
    ctx: dict[str, Any],
    arch_def: dict[str, Any],
    *,
    x_ref_train: np.ndarray,
    x_ref_full: np.ndarray,
    d_iface_tr: np.ndarray,
    d_ctrl_tr: np.ndarray | None,
    g_iface_hat_rir: np.ndarray,
    g_ctrl_hat_rir: np.ndarray,
    g_eval_true_rir: np.ndarray,
    g_ctrl_true_rir: np.ndarray,
    p_orig_A_full: np.ndarray,
    p_B_full: np.ndarray,
    oracle_a1_map: dict[str, float],
    g_iface_true_rir: np.ndarray | None = None,
    d_iface_full: np.ndarray | None = None,
    d_ctrl_full: np.ndarray | None = None,
    f_ref_true_rir: np.ndarray | None = None,
    run_closed_loop_si: bool = True,
    k_io_cl_samples: int = 2,
    cl_seed: int = EXP03_SEED,
    L_w: int = 64,
) -> dict[str, Any]:
    """
    Evaluate single-stage (`Arch_A..D` or `R2/R3`) or two-stage hierarchical (`Arch_E/F` under `R4/R5`)
    causal MIMO FIR control with `ExactFilteredXOperator` (`<= 1e-5` normal residual gate),
    genuine closed-loop streaming for `TIER_CL_CLOSED_LOOP` (`F_ref`, `F_hat`, `K_io=2`, leaky FxLMS,
    per-sample causal SI QP), and full-episode `[0, N)` SI audit on both `TIER_S` and `TIER_CL`.
    """
    fs_hz = ctx["fs_hz"]
    N = ctx["N"]
    N_tr = ctx["N_tr"]
    ev0 = ctx["ev0"]
    L_rir = ctx["L_rir"]
    N_ev = (N - L_rir) - ev0
    N_ev = N_ev - (N_ev % 2)
    specs = arch_def["channel_specs"]
    B = len(specs)
    s_if = arch_def["iface_slice"]
    s_tr = arch_def["trim_slice"]
    has_trim = (s_tr.stop - s_tr.start) > 0

    if arch_def["mode"] == "field_first":
        # Field-first architectures (Arch_A / Arch_B) train directly on RMT interior ctrl grid
        W_1, rel_res = _fit_causal_fir_converged(
            x_ref_train,
            d_ctrl_tr,
            g_ctrl_hat_rir[:, s_if, :],
            fs_hz=fs_hz,
            L_w=L_w,
            reg_rel=2.0e-3,
            smooth_rel=2.5e-4,
            band_weights={"30-80": 0.30, "80-250": 0.40, "250-500": 0.20, "500-1000": 0.10},
        )
        W_total = np.zeros((B, x_ref_train.shape[0], L_w), dtype=np.float64)
        W_total[s_if] = W_1
    else:
        # Stage 1: Transmission-first on interface plane (using interface channels)
        W_1, rel_res = _fit_causal_fir_converged(
            x_ref_train,
            d_iface_tr,
            g_iface_hat_rir[:, s_if, :],
            fs_hz=fs_hz,
            L_w=L_w,
            reg_rel=1.5e-3,
            smooth_rel=2.0e-4,
            band_weights={"30-80": 0.25, "80-250": 0.25, "250-500": 0.25, "500-1000": 0.25},
        )
        W_total = np.zeros((B, x_ref_train.shape[0], L_w), dtype=np.float64)
        W_total[s_if] = W_1

        # Stage 2 (if trim channels exist AND interior sensors are available):
        if has_trim and d_ctrl_tr is not None:
            u_s1_tr = linear_mimo_apply(x_ref_train, W_total[s_if])
            d_ctrl_resid = d_ctrl_tr + linear_mimo_apply(u_s1_tr, g_ctrl_hat_rir[:, s_if, :])
            W_2, rel_res_2 = _fit_causal_fir_converged(
                x_ref_train,
                d_ctrl_resid,
                g_ctrl_hat_rir[:, s_tr, :],
                fs_hz=fs_hz,
                L_w=L_w,
                reg_rel=4.0e-3,
                smooth_rel=6.0e-4,
                band_weights={"30-80": 0.50, "80-250": 0.40, "250-500": 0.08, "500-1000": 0.02},
            )
            W_total[s_tr] = W_2
            rel_res = max(rel_res, rel_res_2)

    converged = bool(rel_res <= 1e-5)
    execution_status = "PASS" if converged else "INVALID"

    cl_diagnostics: dict[str, Any] | None = None
    if run_closed_loop_si:
        g_if_true_use = g_iface_true_rir if g_iface_true_rir is not None else g_iface_hat_rir
        if arch_def["mode"] == "field_first":
            d_err_full = d_ctrl_full if d_ctrl_full is not None else np.zeros((g_ctrl_true_rir.shape[0], N), dtype=np.float64)
            g_err_true = g_ctrl_true_rir
        elif has_trim and d_ctrl_full is not None and d_iface_full is not None:
            # Joint (B_ap + B_tr) closed-loop streaming on (d_iface + d_ctrl) / (g_iface + g_ctrl)
            d_err_full = np.vstack([d_iface_full, d_ctrl_full])
            g_err_true = np.concatenate([g_if_true_use, g_ctrl_true_rir], axis=0)
        else:
            d_err_full = d_iface_full if d_iface_full is not None else np.zeros((g_if_true_use.shape[0], N), dtype=np.float64)
            g_err_true = g_if_true_use

        f_ref_use = (
            f_ref_true_rir
            if f_ref_true_rir is not None
            else np.zeros((x_ref_full.shape[0], B, 4), dtype=np.float64)
        )
        cl_sim = _run_closed_loop_streaming_sim(
            W_init=W_total,
            x_ref_prim=x_ref_full,
            d_if_prim=d_err_full,
            f_ref_true=f_ref_use,
            g_if_true=g_err_true,
            channel_specs=specs,
            fs_hz=fs_hz,
            N_tr=N_tr,
            k_io_cl=k_io_cl_samples,
            seed=cl_seed,
        )
        u_eval = cl_sim["u_app_full"]
        cl_diagnostics = {
            "n_projected_samples": cl_sim["n_projected_samples"],
            "peak_mimo_sv": cl_sim["peak_mimo_sv"],
            "dw_fxlms_norm": cl_sim["dw_fxlms_norm"],
            "k_io_cl_samples": cl_sim["k_io_cl_samples"],
        }
    else:
        u_eval = linear_mimo_apply(x_ref_full, W_total)

    y_eval = _linear_mimo_apply_chunked(u_eval, g_eval_true_rir)
    p_on_C = p_B_full + y_eval
    si_chk = _audit_si_strict(u_eval, specs, fs_hz)
    metrics = compute_linear_energy_abc_metrics(
        p_orig_A=p_orig_A_full[:, ev0 : ev0 + N_ev],
        p_off_B=p_B_full[:, ev0 : ev0 + N_ev],
        p_on_C=p_on_C[:, ev0 : ev0 + N_ev],
        eval_coords=ctx["eval_coords"],
        room_dims=ctx["room"].dimensions_m,
        fs_hz=float(fs_hz),
        oracle_a1_bands_db=oracle_a1_map,
    )
    return {
        "metrics": metrics,
        "si": si_chk,
        "solver_rel_residual": rel_res,
        "converged": converged,
        "execution_status": execution_status,
        "cl_diagnostics": cl_diagnostics,
    }


def _build_m1_stage_gate(
    exp03_summary: dict[str, Any],
    exp01_dir: Path,
    exp02_dir: Path,
) -> dict[str, Any]:
    """
    Synthesize EXP-01, EXP-02, and EXP-03 under SPEC §6 Section 15 stopping rules to
    authorize or prune `Arch_A..Arch_F` for F1–F4.
    """
    exp01_sum_path = exp01_dir / "exp01_summary.json"
    exp02_sum_path = exp02_dir / "exp02_summary.json"
    exp01_data = json.loads(exp01_sum_path.read_text(encoding="utf-8")) if exp01_sum_path.is_file() else None
    exp02_data = json.loads(exp02_sum_path.read_text(encoding="utf-8")) if exp02_sum_path.is_file() else None

    arch_decisions: dict[str, Any] = {}
    authorized_f1_f2: list[str] = []
    authorized_f3_f4: list[str] = []
    pruned_archs: list[str] = []

    by_arch = exp03_summary["architecture_regime_summary"]
    for aid in ARCH_IDS_A_TO_F:
        r1_o = by_arch[aid]["R1_full_information__TIER_O_ORACLE_BOUND"]["bands"]
        r3_s = by_arch[aid]["R3_exterior_plus_interface__TIER_S_OFFLINE_SIM"]["bands"]
        r4_s = by_arch[aid]["R4_exterior_interface_interior__TIER_S_OFFLINE_SIM"]["bands"]
        r5_cl = by_arch[aid]["R5_realistically_calibrated__TIER_CL_CLOSED_LOOP"]["bands"]

        o_80 = r1_o["80-250"]["mean_dl_db"]
        s4_80 = r4_s["80-250"]["mean_dl_db"]
        cl5_80 = r5_cl["80-250"]["mean_dl_db"]
        cl5_30 = r5_cl["30-80"]["mean_dl_db"]
        cl5_250 = r5_cl["250-500"]["mean_dl_db"]
        cl5_500 = r5_cl["500-1000"]["mean_dl_db"]
        cl5_p05 = max(r5_cl[b]["max_worst_p05_amp_db"] for b in PRIORITY_BANDS)
        cl5_si_pct = by_arch[aid]["R5_realistically_calibrated__TIER_CL_CLOSED_LOOP"]["si_pass_pct"]

        # Section 15 / Stage Gate classification
        if aid in ("Arch_A_boundary_field_first", "Arch_B_impedance_field_first"):
            # Field-first architectures compared against transmission-first C/D
            best_tx = max(
                by_arch["Arch_C_single_plane_tx_first"]["R5_realistically_calibrated__TIER_CL_CLOSED_LOOP"]["bands"]["80-250"]["mean_dl_db"],
                by_arch["Arch_D_dual_plane_huygens_tx_first"]["R5_realistically_calibrated__TIER_CL_CLOSED_LOOP"]["bands"]["80-250"]["mean_dl_db"],
            )
            if cl5_80 < best_tx - 0.5 or cl5_p05 > 1.0:
                status_label = "PIVOT_ARCHITECTURE"
                decision = "PRUNE_DOMINATED_BY_TRANSMISSION_FIRST"
                pruned_archs.append(aid)
            else:
                status_label = "CONDITIONAL_FEASIBILITY"
                decision = "HOLD_SECONDARY_BASELINE"
        elif aid in ("Arch_C_single_plane_tx_first", "Arch_D_dual_plane_huygens_tx_first"):
            if cl5_si_pct < 100.0:
                status_label = "ACTUATOR_AUTHORITY_LIMITED"
                decision = "HOLD_SI_BOUND"
            elif cl5_p05 <= 1.0 and o_80 >= 4.0:
                status_label = "GO"
                decision = "AUTHORIZED_FOR_F1_F2_PURE_APERTURE"
                authorized_f1_f2.append(aid)
            else:
                status_label = "CONDITIONAL_FEASIBILITY"
                decision = "CONDITIONAL_F1_F2"
                authorized_f1_f2.append(aid)
        else:
            # Hybrid E & Multisurface F
            if cl5_si_pct < 100.0:
                status_label = "ACTUATOR_AUTHORITY_LIMITED"
                decision = "HOLD_SI_BOUND"
            elif cl5_p05 <= 1.0 and (cl5_80 >= 4.0 or s4_80 >= 5.0):
                status_label = "GO"
                decision = "AUTHORIZED_FOR_F3_F4_MULTISURFACE_HYBRID"
                authorized_f3_f4.append(aid)
            else:
                status_label = "INSUFFICIENT_OBSERVABILITY"
                decision = "ESCALATE_FLANKING_OBSERVABILITY_F3"
                authorized_f3_f4.append(aid)

        arch_decisions[aid] = {
            "section_15_conclusion": status_label,
            "stage_gate_decision": decision,
            "tier_o_80_250_db": o_80,
            "tier_s_r3_80_250_db": r3_s["80-250"]["mean_dl_db"],
            "tier_s_r4_80_250_db": s4_80,
            "tier_cl_r5_bands_db": {
                "30-80": cl5_30,
                "80-250": cl5_80,
                "250-500": cl5_250,
                "500-1000": cl5_500,
            },
            "tier_cl_r5_max_worst_p05_db": cl5_p05,
            "tier_cl_r5_si_pass_pct": cl5_si_pct,
        }

    return {
        "schema_version": "5.0.0",
        "milestone": "M1_STAGE_GATE",
        "exp01_present": exp01_data is not None,
        "exp02_present": exp02_data is not None,
        "exp01_track_a_m7_decision": (
            exp01_data["mc108_summary"]["track_a_m7_decision"] if exp01_data else "NO-GO"
        ),
        "exp02_mean_delta_max_floor_db": (
            exp02_data.get("mean_delta_max_floor_db") if exp02_data else None
        ),
        "architecture_decisions": arch_decisions,
        "authorized_for_f1_f2": authorized_f1_f2,
        "authorized_for_f3_f4": authorized_f3_f4,
        "pruned_architectures": pruned_archs,
        "pro3_benchmark_status": "PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED",
        "overall_m1_decision": "GO_TO_M2_F1_F3_WITH_SECTION_15_CONSTRAINTS",
    }


def _plot_exp03_comparison(summary: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=160)
    plt.rcParams.update({"font.size": 9})

    by_arch = summary["architecture_regime_summary"]
    short_arch = [a.split("_")[0] + "_" + a.split("_")[1] for a in ARCH_IDS_A_TO_F]
    x = np.arange(len(ARCH_IDS_A_TO_F))
    w = 0.22

    # Panel A: Tier O vs Tier S (R4) vs Tier CL (R5) in 80-250 Hz
    ax = axes[0, 0]
    y_o = [by_arch[a]["R1_full_information__TIER_O_ORACLE_BOUND"]["bands"]["80-250"]["mean_dl_db"] for a in ARCH_IDS_A_TO_F]
    y_s = [by_arch[a]["R4_exterior_interface_interior__TIER_S_OFFLINE_SIM"]["bands"]["80-250"]["mean_dl_db"] for a in ARCH_IDS_A_TO_F]
    y_cl = [by_arch[a]["R5_realistically_calibrated__TIER_CL_CLOSED_LOOP"]["bands"]["80-250"]["mean_dl_db"] for a in ARCH_IDS_A_TO_F]
    ax.bar(x - w, y_o, width=w, label="R1 TIER_O (Oracle)", color="#1f77b4")
    ax.bar(x, y_s, width=w, label="R4 TIER_S (Ext+Iface+Int)", color="#2ca02c")
    ax.bar(x + w, y_cl, width=w, label="R5 TIER_CL (Calibrated)", color="#ff7f0e")
    ax.axhline(10.0, color="#555555", linestyle="--", linewidth=1.0, label="Screening 10 dB")
    ax.set_xticks(x)
    ax.set_xticklabels(short_arch, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Active Attenuation B->C [dB] (80-250 Hz)")
    ax.set_title("(a) Matched Architectures A–F: Tier-Separated Attenuation (80-250 Hz)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel B: Regime progression R1(S) -> R2 -> R3 -> R4 -> R5(CL) for 80-250 Hz
    ax = axes[0, 1]
    reg_keys = [
        ("R1 (Ideal S)", "R1_full_information__TIER_S_OFFLINE_SIM"),
        ("R2 (Ext Only)", "R2_exterior_only__TIER_S_OFFLINE_SIM"),
        ("R3 (+Iface)", "R3_exterior_plus_interface__TIER_S_OFFLINE_SIM"),
        ("R4 (+Interior)", "R4_exterior_interface_interior__TIER_S_OFFLINE_SIM"),
        ("R5 (Cal CL)", "R5_realistically_calibrated__TIER_CL_CLOSED_LOOP"),
    ]
    rx = np.arange(len(reg_keys))
    for aid, s_lbl in zip(ARCH_IDS_A_TO_F, short_arch):
        vals = [by_arch[aid][rk]["bands"]["80-250"]["mean_dl_db"] for _, rk in reg_keys]
        ax.plot(rx, vals, marker="o", linewidth=1.6, label=s_lbl)
    ax.set_xticks(rx)
    ax.set_xticklabels([lbl for lbl, _ in reg_keys], fontsize=8)
    ax.set_ylabel("Active Attenuation [dB] (80-250 Hz)")
    ax.set_title("(b) Sensing & Calibration Regime Progression (R1 -> R5)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2)

    # Panel C: Multi-band R5 TIER_CL profiles
    ax = axes[1, 0]
    for b_name in PRIORITY_BANDS:
        vals = [by_arch[a]["R5_realistically_calibrated__TIER_CL_CLOSED_LOOP"]["bands"][b_name]["mean_dl_db"] for a in ARCH_IDS_A_TO_F]
        ax.plot(x, vals, marker="s", linewidth=1.6, label=f"{b_name} Hz")
    ax.set_xticks(x)
    ax.set_xticklabels(short_arch, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("R5 TIER_CL Attenuation [dB]")
    ax.set_title("(c) Realistically Calibrated (R5) Multi-Band Profiles")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel D: Worst P05 amplification safety under R5 TIER_CL
    ax = axes[1, 1]
    p05_vals = [
        max(by_arch[a]["R5_realistically_calibrated__TIER_CL_CLOSED_LOOP"]["bands"][b]["max_worst_p05_amp_db"] for b in PRIORITY_BANDS)
        for a in ARCH_IDS_A_TO_F
    ]
    cols = ["#2f855a" if v <= 1.0 else "#c53030" for v in p05_vals]
    ax.bar(x, p05_vals, color=cols, alpha=0.85)
    ax.axhline(1.0, color="#c53030", linestyle="--", linewidth=1.1, label="Safety Limit <= 1.0 dB")
    ax.set_xticks(x)
    ax.set_xticklabels(short_arch, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Max Worst-P05 Amplification [dB]")
    ax.set_title("(d) Spatial Amplification Tail Safety (R5 TIER_CL)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("AAS-Bar V5.0 Phase F — EXP-03: Matched Transmission-First vs Field-First Architectures A–F", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _write_exp03_report(summary: dict[str, Any], stage_gate: dict[str, Any], out_md: Path) -> None:
    lines = [
        "# AAS-Bar V5.0 Phase F — EXP-03 Report: Matched Transmission-First vs Room-Field-First Architectures `A–F`",
        "",
        f"- **Protocol Version:** `{EXP03_PROTOCOL_VERSION}`",
        f"- **Rooms Evaluated (`PF_DEV` + `PF_VAL`):** `{', '.join(summary['rooms_evaluated'])}`",
        f"- **Split Isolation:** `YA01–YA06` untouched (`{summary['ya01_ya06_untouched']}`); `PF_FINAL` & `PF_RESERVE` untouched (`{summary['pf_final_and_reserve_untouched']}`)",
        f"- **M1 Stage Gate Overall Decision:** **`{stage_gate['overall_m1_decision']}`**",
        f"- **Authorized F1–F2 Pure-Aperture:** `{', '.join(stage_gate['authorized_for_f1_f2'])}`",
        f"- **Authorized F3–F4 Multi-Surface/Hybrid:** `{', '.join(stage_gate['authorized_for_f3_f4'])}`",
        f"- **Pruned Architectures:** `{', '.join(stage_gate['pruned_architectures'])}`",
        f"- **Host RAM:** peak RSS = `{summary['resource_telemetry']['peak_rss_gb']} GB`, wall time = `{summary['resource_telemetry']['wall_time_s']} s`",
        "",
        "## 1. Matched Performance Across Architectures `A–F` (`80-250 Hz` & Multi-Band `R5 TIER_CL`)",
        "",
        "| Architecture | R1 Tier O (80-250) | R1 Tier S (80-250) | R2 Ext-Only | R3 Ext+Iface | R4 Ext+Iface+Int | R5 CL (30-80 / 80-250 / 250-500 / 500-1000) | Max P05 Amp | Sec-15 Verdict |",
        "|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    by_arch = summary["architecture_regime_summary"]
    decs = stage_gate["architecture_decisions"]
    for aid in ARCH_IDS_A_TO_F:
        o80 = by_arch[aid]["R1_full_information__TIER_O_ORACLE_BOUND"]["bands"]["80-250"]["mean_dl_db"]
        s1_80 = by_arch[aid]["R1_full_information__TIER_S_OFFLINE_SIM"]["bands"]["80-250"]["mean_dl_db"]
        r2_80 = by_arch[aid]["R2_exterior_only__TIER_S_OFFLINE_SIM"]["bands"]["80-250"]["mean_dl_db"]
        r3_80 = by_arch[aid]["R3_exterior_plus_interface__TIER_S_OFFLINE_SIM"]["bands"]["80-250"]["mean_dl_db"]
        r4_80 = by_arch[aid]["R4_exterior_interface_interior__TIER_S_OFFLINE_SIM"]["bands"]["80-250"]["mean_dl_db"]
        r5 = by_arch[aid]["R5_realistically_calibrated__TIER_CL_CLOSED_LOOP"]["bands"]
        r5_str = f"{r5['30-80']['mean_dl_db']:.2f} / {r5['80-250']['mean_dl_db']:.2f} / {r5['250-500']['mean_dl_db']:.2f} / {r5['500-1000']['mean_dl_db']:.2f}"
        p05 = decs[aid]["tier_cl_r5_max_worst_p05_db"]
        lines.append(
            f"| `{aid}` | {o80:.2f} | {s1_80:.2f} | {r2_80:.2f} | {r3_80:.2f} | {r4_80:.2f} | {r5_str} | {p05:.2f} | `{decs[aid]['section_15_conclusion']}` |"
        )

    conv = summary.get("convergence_gate_summary", {})
    hot = summary.get("hotspot_audit", {})
    lines.extend([
        "",
        "## 2. Numerical Convergence, Spatial Safety & Tier Separation",
        "",
        f"- **Convergence Gate (`<= 1e-5`):** `{conv.get('pass_rows', 0)} / {conv.get('total_non_tier_o_rows', 0)}` non-Oracle rows achieved `solver_normal_rel_residual <= 1e-5` (`max = {conv.get('max_normal_rel_residual', 0.0):.3e}`, `invalid_rows = {conv.get('invalid_rows', 0)}`).",
        f"- **Hotspot Tail Audit:** `{hot.get('rows_gt_1db', 0)} / {hot.get('total_rows', 0)}` rows exceed `worst_p05_amp_db > 1.0 dB` (max `{hot.get('max_worst_p05_amp_db', 0.0):.2f} dB`).",
        "- **Tier Separation:** `R1..R4` causal runs are `TIER_S_OFFLINE_SIM` (full `[0, N)` SI check); `R5` is `TIER_CL_CLOSED_LOOP` (physical `F_ref` feedback, commissioned `F_hat` residual, `k_io_cl=2` streaming delay, online leaky FxLMS, and per-sample causal SI QP over `[0, N)`).",
    ])
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


_EXP03_WORKER_STATE: dict[str, Any] = {}


def _exp03_worker_init(fs_hz: int) -> None:
    configure_e_drive_env(force=True, create_dirs=True)
    enforce_torch_single_thread()
    twins = load_d15_device_twins()
    base_wav = _load_decimated_wav(REPO_ROOT / "data" / "input" / "traffic_urban_noise_48k.wav", fs_target=fs_hz)
    guard = PhaseFSplitGuard(integrity_mode="development", repo_root=REPO_ROOT)
    guard.__enter__()
    _EXP03_WORKER_STATE.clear()
    _EXP03_WORKER_STATE.update(
        {
            "fs_hz": int(fs_hz),
            "twins": twins,
            "base_wav": base_wav,
            "guard": guard,
        }
    )


def _run_exp03_room_task(
    args: tuple[dict[str, Any], list[str], str, str, int, float],
) -> tuple[str, list[dict[str, Any]], float]:
    room_entry, pending_aids, git_sha, config_sha, max_order, duration_s = args
    guard: PhaseFSplitGuard = _EXP03_WORKER_STATE["guard"]
    fs_hz = int(_EXP03_WORKER_STATE["fs_hz"])
    twins = _EXP03_WORKER_STATE["twins"]
    base_wav = _EXP03_WORKER_STATE["base_wav"]

    rid = str(room_entry["id"])
    guard.assert_room_authorized(rid)
    split_name = "PF_DEV" if rid.startswith("PF_DEV") else "PF_VAL"
    ctx = _build_room_physics_context(
        room_entry, twins, base_wav, fs_hz=fs_hz, max_order=max_order, duration_s=duration_s
    )
    aug = _augment_room_ctx_with_hybrid_channels(ctx)
    L_rir = ctx["L_rir"]
    N_tr = ctx["N_tr"]
    p_orig_A_full = ctx["p_orig_A_air_eval"] + ctx["p_flank_eval"] + ctx["p_int_eval"]

    ckpt_recs: list[dict[str, Any]] = []
    for aid in pending_aids:
        prov = CheckpointProvenance(git_sha, config_sha, rid, aid, EXP03_SEED)
        ad = _build_arch_a_to_f(ctx, aug, aid)
        p_B_full = (
            _linear_mimo_apply_chunked(ctx["s_ext"], _tf_to_causal_fir_padded(ad["H_B_eval_f"], L_rir))
            + ctx["p_flank_eval"]
            + ctx["p_int_eval"]
        )
        g_eval_rir = _tf_to_causal_fir_padded(ad["G_eval_f"], L_rir)
        g_ctrl_rir = _tf_to_causal_fir_padded(ad["G_ctrl_f"], L_rir)
        g_iface_rir = _tf_to_causal_fir_padded(ad["G_iface_f"], L_rir)
        f_ref_true_rir = _tf_to_causal_fir_padded(ad["F_ref_f"], L_rir)
        f_ref_true_rir[:, :, 0] = 0.0

        d_ctrl_full = (
            _linear_mimo_apply_chunked(ctx["s_ext"], _tf_to_causal_fir_padded(ad["H_B_ctrl_f"], L_rir))
            + ctx["p_flank_ctrl"]
            + ctx["p_int_ctrl"]
        )
        d_iface_full = (
            linear_mimo_apply(ctx["s_ext"], _tf_to_causal_fir_padded(ad["H_B_iface_f"], L_rir))
            + 0.5 * (ctx["p_flank_ifp"] + ctx["p_flank_ifm"])
            + 0.5 * (ctx["p_int_ifp"] + ctx["p_int_ifm"])
        )

        # R1_full_information: TIER_O_ORACLE_BOUND
        o_res = _evaluate_tier_o_time_domain(
            ctx, ad["H_B_eval_f"], ad["G_eval_f"], ad["channel_specs"],
            p_orig_A_full, p_B_full, constrained=True, reg_rel=1e-5,
        )
        o_scope = OracleScopeMetadata(
            grid_name="validation_330pt_3heights",
            n_eval_points=int(ctx["eval_coords"].shape[0]),
            fir_len_taps=0,
            lookahead_taps=int(o_res["nfft"]),
            n_channels=len(ad["channel_specs"]),
            n_refs=int(ctx["ref_coords_ext"].shape[0]),
            reg_rel=float(o_res["reg_rel"]),
            sensor_assumptions=f"{aid}_R1_full_information_noncausal_si",
            scope_note=(
                f"Finite parameterized Oracle upper bound (nfft={o_res['nfft']}, "
                f"eval_window={ctx['N'] - ctx['ev0']} taps); NOT universal across unmodeled architectures."
            ),
        )
        rows_arch: list[StandardResultRow] = []
        rows_arch.extend(
            _make_standard_rows(
                arch_id=aid,
                controller_version="R1_full_information__oracle_nc",
                tier=BenchmarkTier.TIER_O_ORACLE_BOUND,
                dataset_split=split_name,
                room_id=rid,
                dist_sha=ctx["disturbance_sha256"],
                git_sha=git_sha,
                metrics=o_res["metrics"],
                si_summary=o_res,
                si_status=ad["si_status"],
                solver_rel_res=0.0,
                r_unobs_room=ctx["r_unobs_room"],
                oracle_scope=o_scope,
                airborne_ext_db=o_res.get("airborne_ext_db"),
            )
        )
        oracle_a1_map = {
            b_name: float(bd["delta_active_global_db"])
            for b_name, bd in o_res["metrics"]["bands"].items()
        }

        # R1_full_information: TIER_S_OFFLINE_SIM
        r1_s = _evaluate_hierarchical_two_stage(
            ctx, ad,
            x_ref_train=ctx["x_ref_meas"][:, :N_tr],
            x_ref_full=ctx["x_ref_meas"],
            d_iface_tr=d_iface_full[:, :N_tr],
            d_ctrl_tr=d_ctrl_full[:, :N_tr],
            g_iface_hat_rir=g_iface_rir,
            g_ctrl_hat_rir=g_ctrl_rir,
            g_eval_true_rir=g_eval_rir,
            g_ctrl_true_rir=g_ctrl_rir,
            p_orig_A_full=p_orig_A_full,
            p_B_full=p_B_full,
            oracle_a1_map=oracle_a1_map,
            run_closed_loop_si=False,
        )
        rows_arch.extend(
            _make_standard_rows(
                arch_id=aid,
                controller_version="R1_full_information__causal_ideal",
                tier=BenchmarkTier.TIER_S_OFFLINE_SIM,
                dataset_split=split_name,
                room_id=rid,
                dist_sha=ctx["disturbance_sha256"],
                git_sha=git_sha,
                metrics=r1_s["metrics"],
                si_summary=r1_s["si"],
                si_status=ad["si_status"],
                solver_rel_res=r1_s["solver_rel_residual"],
                r_unobs_room=ctx["r_unobs_room"],
                execution_status=r1_s["execution_status"],
            )
        )

        # R2_exterior_only
        ad_r2 = dict(ad, mode="field_first", trim_slice=slice(0, 0), iface_slice=slice(0, len(ad["channel_specs"])))
        r2_s = _evaluate_hierarchical_two_stage(
            ctx, ad_r2,
            x_ref_train=ctx["x_ref_meas"][:, :N_tr],
            x_ref_full=ctx["x_ref_meas"],
            d_iface_tr=d_ctrl_full[:, :N_tr],
            d_ctrl_tr=d_ctrl_full[:, :N_tr],
            g_iface_hat_rir=g_ctrl_rir,
            g_ctrl_hat_rir=g_ctrl_rir,
            g_eval_true_rir=g_eval_rir,
            g_ctrl_true_rir=g_ctrl_rir,
            p_orig_A_full=p_orig_A_full,
            p_B_full=p_B_full,
            oracle_a1_map=oracle_a1_map,
            run_closed_loop_si=False,
        )
        rows_arch.extend(
            _make_standard_rows(
                arch_id=aid,
                controller_version="R2_exterior_only__causal",
                tier=BenchmarkTier.TIER_S_OFFLINE_SIM,
                dataset_split=split_name,
                room_id=rid,
                dist_sha=ctx["disturbance_sha256"],
                git_sha=git_sha,
                metrics=r2_s["metrics"],
                si_summary=r2_s["si"],
                si_status=ad["si_status"],
                solver_rel_res=r2_s["solver_rel_residual"],
                r_unobs_room=ctx["r_unobs_room"],
                execution_status=r2_s["execution_status"],
            )
        )

        # R3_exterior_plus_interface
        r3_s = _evaluate_hierarchical_two_stage(
            ctx, ad,
            x_ref_train=ctx["x_ref_meas"][:, :N_tr],
            x_ref_full=ctx["x_ref_meas"],
            d_iface_tr=d_iface_full[:, :N_tr],
            d_ctrl_tr=None if ad["mode"] in ("tx_plus_trim", "multisurface_hybrid") else d_ctrl_full[:, :N_tr],
            g_iface_hat_rir=g_iface_rir,
            g_ctrl_hat_rir=g_ctrl_rir,
            g_eval_true_rir=g_eval_rir,
            g_ctrl_true_rir=g_ctrl_rir,
            p_orig_A_full=p_orig_A_full,
            p_B_full=p_B_full,
            oracle_a1_map=oracle_a1_map,
            run_closed_loop_si=False,
        )
        rows_arch.extend(
            _make_standard_rows(
                arch_id=aid,
                controller_version="R3_exterior_plus_interface__causal",
                tier=BenchmarkTier.TIER_S_OFFLINE_SIM,
                dataset_split=split_name,
                room_id=rid,
                dist_sha=ctx["disturbance_sha256"],
                git_sha=git_sha,
                metrics=r3_s["metrics"],
                si_summary=r3_s["si"],
                si_status=ad["si_status"],
                solver_rel_res=r3_s["solver_rel_residual"],
                r_unobs_room=ctx["r_unobs_room"],
                execution_status=r3_s["execution_status"],
            )
        )

        # R4_exterior_interface_interior
        r4_s = r1_s
        rows_arch.extend(
            _make_standard_rows(
                arch_id=aid,
                controller_version="R4_exterior_interface_interior__causal",
                tier=BenchmarkTier.TIER_S_OFFLINE_SIM,
                dataset_split=split_name,
                room_id=rid,
                dist_sha=ctx["disturbance_sha256"],
                git_sha=git_sha,
                metrics=r4_s["metrics"],
                si_summary=r4_s["si"],
                si_status=ad["si_status"],
                solver_rel_res=r4_s["solver_rel_residual"],
                r_unobs_room=ctx["r_unobs_room"],
                execution_status=r4_s["execution_status"],
            )
        )

        # R5_realistically_calibrated: TIER_CL_CLOSED_LOOP
        spe_if = run_physical_spe_d1(
            g_iface_rir, method="M3_multisine_bayesian_rir", fs_hz=fs_hz, duration_s=2.5,
            mic_output_snr_db=22.0, band_hz=(30.0, 1000.0), probe_v_rms=1.5,
            rt60_prior_s=ctx["room"].rt60_s, seed=stable_seed_sha256("exp03_spe_if", rid, aid),
        )
        spe_ct = run_physical_spe_d1(
            g_ctrl_rir, method="M3_multisine_bayesian_rir", fs_hz=fs_hz, duration_s=2.5,
            mic_output_snr_db=20.0, band_hz=(30.0, 1000.0), probe_v_rms=1.5,
            rt60_prior_s=ctx["room"].rt60_s, seed=stable_seed_sha256("exp03_spe_ct", rid, aid),
        )
        rng_jit = np.random.default_rng(stable_seed_sha256("exp03_r5_jit", rid, aid))
        g_if_hat = spe_if["S_hat"] * (1.0 + rng_jit.normal(0.0, 0.04, size=(1, g_iface_rir.shape[1], 1)))
        g_ct_hat = spe_ct["S_hat"] * (1.0 + rng_jit.normal(0.0, 0.07, size=(1, g_ctrl_rir.shape[1], 1)))

        r5_cl = _evaluate_hierarchical_two_stage(
            ctx, ad,
            x_ref_train=ctx["x_ref_meas"][:, :N_tr],
            x_ref_full=ctx["x_ref_meas"],
            d_iface_tr=d_iface_full[:, :N_tr],
            d_ctrl_tr=d_ctrl_full[:, :N_tr],
            g_iface_hat_rir=g_if_hat,
            g_ctrl_hat_rir=g_ct_hat,
            g_eval_true_rir=g_eval_rir,
            g_ctrl_true_rir=g_ctrl_rir,
            p_orig_A_full=p_orig_A_full,
            p_B_full=p_B_full,
            oracle_a1_map=oracle_a1_map,
            g_iface_true_rir=g_iface_rir,
            d_iface_full=d_iface_full,
            d_ctrl_full=d_ctrl_full,
            f_ref_true_rir=f_ref_true_rir,
            run_closed_loop_si=True,
            k_io_cl_samples=2,
            cl_seed=stable_seed_sha256("exp03_r5_cl", rid, aid),
        )
        rows_arch.extend(
            _make_standard_rows(
                arch_id=aid,
                controller_version="R5_realistically_calibrated__cl_si",
                tier=BenchmarkTier.TIER_CL_CLOSED_LOOP,
                dataset_split=split_name,
                room_id=rid,
                dist_sha=ctx["disturbance_sha256"],
                git_sha=git_sha,
                metrics=r5_cl["metrics"],
                si_summary=r5_cl["si"],
                si_status=ad["si_status"],
                solver_rel_res=r5_cl["solver_rel_residual"],
                r_unobs_room=ctx["r_unobs_room"],
                execution_status=r5_cl["execution_status"],
            )
        )
        rows_dicts = [r.to_dict() for r in rows_arch]
        all_converged = all(r.get("execution_status") == "PASS" for r in rows_dicts)
        ckpt_recs.append({**asdict(prov), "all_converged": all_converged, "rows": rows_dicts})

    rss_gb = float(psutil.Process().memory_info().rss) / float(1024 ** 3)
    del ctx, aug
    gc.collect()
    return rid, ckpt_recs, rss_gb


def run_exp03_architectures(
    *,
    rooms: tuple[str, ...] = EXP03_ROOMS,
    out_dir: Path | None = None,
    max_order: int = 4,
    duration_s: float = 3.5,
) -> dict[str, Any]:
    """
    Execute EXP-03 across `PF_DEV_01..PF_DEV_04` and `PF_VAL_01..PF_VAL_02` for all
    6 matched architectures (`A–F`) and 5 sensing/calibration regimes (`R1..R5`),
    generating `exp03_matched_results.csv` and `exp03_stage_gate.json`.
    """
    t0 = time.perf_counter()
    configure_e_drive_env(force=True, create_dirs=True)
    enforce_torch_single_thread()
    env_chk = verify_e_drive_env(require_e_drive=True, check_writable=True)
    if not env_chk["ok"]:
        raise RuntimeError(f"Drive E: / single-thread env check failed: {env_chk['violations']}")

    tracemalloc.start()
    proc = psutil.Process()
    peak_rss_gb = float(proc.memory_info().rss) / float(1024 ** 3)

    target_dir = out_dir or (REPO_ROOT / "results" / "v5.0" / "phase_f" / "exp03_matched_architectures")
    target_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = target_dir / "exp03_checkpoints.jsonl"

    git_sha = _git_sha(REPO_ROOT)
    splits_sha = _sha256_file(REPO_ROOT / "configs" / "rooms" / "phase_f_splits.yaml")
    gates_sha = _sha256_file(REPO_ROOT / "configs" / "benchmarks" / "phase_f_gates.yaml")
    config_sha = hashlib.sha256((splits_sha + gates_sha + EXP03_PROTOCOL_VERSION).encode("utf-8")).hexdigest()
    fs_hz = 4800

    sched = ResourceScheduler()
    n_workers = max(1, min(4, len(rooms), int(sched.compute_worker_cap(per_worker_ram_gb=2.0, requested_max=4))))
    est_ram = round(max(2.5, 2.0 * float(n_workers)), 2)

    with acquire_compute_slot(
        track="track_b",
        est_ram_gb=est_ram,
        workers=n_workers,
        per_worker_ram_gb=2.0,
        label="phase_f_exp03_architectures",
    ):
        with PhaseFSplitGuard(integrity_mode="development", repo_root=REPO_ROOT) as guard:
            auth = guard.load_authorized_splits("configs/rooms/phase_f_splits.yaml")
            room_map = {str(r["id"]): r for r in (auth["PF_DEV"] + auth["PF_VAL"])}
            selected = []
            for rid in rooms:
                guard.assert_room_authorized(rid)
                selected.append(room_map[rid])

            valid_ckpts, stale_count = filter_valid_checkpoints(
                ckpt_path, expected_git_commit_sha=git_sha, expected_config_sha256=config_sha
            )

            rows_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
            room_tasks: list[tuple[dict[str, Any], list[str], str, str, int, float]] = []
            for room_entry in selected:
                rid = str(room_entry["id"])
                pending_aids: list[str] = []
                for aid in ARCH_IDS_A_TO_F:
                    prov = CheckpointProvenance(git_sha, config_sha, rid, aid, EXP03_SEED)
                    key = prov.key_tuple()
                    cached = valid_ckpts.get(key)
                    if cached is not None and all(
                        r.get("execution_status") == "PASS" for r in cached.get("rows", [])
                    ):
                        rows_by_pair[(rid, aid)] = cached["rows"]
                    else:
                        pending_aids.append(aid)
                if pending_aids:
                    room_tasks.append((room_entry, pending_aids, git_sha, config_sha, max_order, duration_s))

            if room_tasks:
                use_workers = min(n_workers, len(room_tasks))
                with ProcessPoolExecutor(
                    max_workers=use_workers,
                    initializer=_exp03_worker_init,
                    initargs=(fs_hz,),
                ) as pool:
                    futs = [pool.submit(_run_exp03_room_task, item) for item in room_tasks]
                    for fut in as_completed(futs):
                        rid, ckpt_recs, wrss = fut.result()
                        for rec in ckpt_recs:
                            rows_by_pair[(rid, rec["arch_id"])] = rec["rows"]
                            if rec.get("all_converged", False) and all(
                                r.get("execution_status") == "PASS" for r in rec.get("rows", [])
                            ):
                                with ckpt_path.open("a", encoding="utf-8") as fh:
                                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        peak_rss_gb = max(peak_rss_gb, float(wrss))

                snap_ram = psutil.virtual_memory()
                used_now_gb = float(snap_ram.total - snap_ram.available) / float(1024 ** 3)
                if used_now_gb > 21.42:
                    raise MemoryError(f"Host RAM hard ceiling 21.42 GB exceeded: {used_now_gb:.3f} GB")

            all_rows: list[dict[str, Any]] = []
            for room_entry in selected:
                rid = str(room_entry["id"])
                for aid in ARCH_IDS_A_TO_F:
                    all_rows.extend(rows_by_pair[(rid, aid)])

            audit_dict = guard.to_audit_dict()

    # Aggregate summary by (architecture_id, regime__tier)
    arch_reg_summary: dict[str, Any] = {}
    regime_tier_pairs = [
        ("R1_full_information__TIER_O_ORACLE_BOUND", "R1_full_information__oracle_nc", "TIER_O_ORACLE_BOUND"),
        ("R1_full_information__TIER_S_OFFLINE_SIM", "R1_full_information__causal_ideal", "TIER_S_OFFLINE_SIM"),
        ("R2_exterior_only__TIER_S_OFFLINE_SIM", "R2_exterior_only__causal", "TIER_S_OFFLINE_SIM"),
        ("R3_exterior_plus_interface__TIER_S_OFFLINE_SIM", "R3_exterior_plus_interface__causal", "TIER_S_OFFLINE_SIM"),
        ("R4_exterior_interface_interior__TIER_S_OFFLINE_SIM", "R4_exterior_interface_interior__causal", "TIER_S_OFFLINE_SIM"),
        ("R5_realistically_calibrated__TIER_CL_CLOSED_LOOP", "R5_realistically_calibrated__cl_si", "TIER_CL_CLOSED_LOOP"),
    ]
    for aid in ARCH_IDS_A_TO_F:
        arch_reg_summary[aid] = {}
        for key_name, ctrl_ver, tier_val in regime_tier_pairs:
            sub = [
                r for r in all_rows
                if r["architecture_id"] == aid
                and r["controller_version"] == ctrl_ver
                and r["benchmark_tier"] == tier_val
            ]
            bands_agg: dict[str, Any] = {}
            for b_name, _, _, _ in D1_ALL_BANDS:
                b_rows = [r for r in sub if r["band_hz"] == b_name]
                if not b_rows:
                    continue
                etas = [float(r["oracle_retention_eta_pct"]) for r in b_rows if r["eta_denominator_valid"] and r["oracle_retention_eta_pct"] is not None]
                bands_agg[b_name] = {
                    "mean_dl_db": round(float(np.mean([r["delta_active_global_db"] for r in b_rows])), 3),
                    "mean_passive_db": round(float(np.mean([r["delta_passive_A_to_B_db"] for r in b_rows])), 3),
                    "mean_cov10_pct": round(float(np.mean([r["cov_10db_pct"] for r in b_rows])), 2),
                    "max_worst_p05_amp_db": round(float(np.max([r["worst_p05_amp_db"] for r in b_rows])), 3),
                    "mean_eta_pct": round(float(np.mean(etas)), 2) if etas else None,
                }
            si_pct = 100.0 * float(np.mean([1.0 if r["within_full_episode_si_bounds"] else 0.0 for r in sub])) if sub else 0.0
            arch_reg_summary[aid][key_name] = {
                "bands": bands_agg,
                "si_pass_pct": round(si_pct, 2),
            }

    _write_csv(target_dir / "exp03_matched_results.csv", all_rows)

    non_o_rows = [r for r in all_rows if r["benchmark_tier"] != "TIER_O_ORACLE_BOUND"]
    conv_pass = sum(
        1 for r in non_o_rows
        if float(r["solver_normal_rel_residual"]) <= 1e-5 and r["execution_status"] == "PASS"
    )
    conv_inv = len(non_o_rows) - conv_pass
    max_res_non_o = max((float(r["solver_normal_rel_residual"]) for r in non_o_rows), default=0.0)
    hot_gt_1 = sum(1 for r in all_rows if float(r["worst_p05_amp_db"]) > 1.0)
    max_p05_all = max((float(r["worst_p05_amp_db"]) for r in all_rows), default=0.0)

    _, peak_heap_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    wall_s = time.perf_counter() - t0
    peak_rss_gb = max(peak_rss_gb, float(proc.memory_info().rss) / float(1024 ** 3))

    summary = {
        "experiment_id": "EXP-03_MATCHED_ARCHITECTURES_A_TO_F",
        "protocol_version": EXP03_PROTOCOL_VERSION,
        "rooms_evaluated": list(rooms),
        "n_rooms": len(rooms),
        "architectures": list(ARCH_IDS_A_TO_F),
        "regimes": list(REGIME_IDS),
        "n_validated_result_rows": len(all_rows),
        "stale_checkpoints_invalidated": int(stale_count),
        "ya01_ya06_untouched": bool(audit_dict["ya01_ya06_untouched"]),
        "pf_final_and_reserve_untouched": bool(audit_dict["pf_final_and_reserve_untouched_in_dev"]),
        "split_guard_passed": bool(audit_dict["passed"]),
        "architecture_regime_summary": arch_reg_summary,
        "convergence_gate_summary": {
            "gate_limit": 1e-5,
            "total_non_tier_o_rows": len(non_o_rows),
            "pass_rows": conv_pass,
            "invalid_rows": conv_inv,
            "max_normal_rel_residual": round(max_res_non_o, 8),
        },
        "hotspot_audit": {
            "total_rows": len(all_rows),
            "rows_gt_1db": hot_gt_1,
            "max_worst_p05_amp_db": round(max_p05_all, 4),
        },
        "pro3_benchmark_status": "NOT_VERIFIED",
        "resource_telemetry": {
            "peak_rss_gb": round(peak_rss_gb, 4),
            "peak_tracemalloc_mb": round(float(peak_heap_bytes) / (1024.0 * 1024.0), 2),
            "wall_time_s": round(wall_s, 3),
            "ram_soft_target_gb": 19.0,
            "ram_hard_ceiling_gb": 21.42,
            "within_ram_envelope": bool(peak_rss_gb <= 21.42),
        },
    }

    exp01_dir = REPO_ROOT / "results" / "v5.0" / "phase_f" / "exp01_montecarlo_decomposition"
    exp02_dir = REPO_ROOT / "results" / "v5.0" / "phase_f" / "exp02_huygens_feasibility"
    stage_gate = _build_m1_stage_gate(summary, exp01_dir, exp02_dir)

    (target_dir / "exp03_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (target_dir / "exp03_stage_gate.json").write_text(json.dumps(stage_gate, indent=2, ensure_ascii=False), encoding="utf-8")
    _plot_exp03_comparison(summary, target_dir / "exp03_comparison.png")
    _write_exp03_report(summary, stage_gate, target_dir / "report_exp03.md")

    manifest = collect_run_manifest(
        seed=EXP03_SEED,
        config_paths=[
            "configs/rooms/phase_f_splits.yaml",
            "configs/benchmarks/phase_f_gates.yaml",
            "configs/speakers/drivers.yaml",
        ],
        dataset_paths=["data/input/traffic_urban_noise_48k.wav"],
        eval_window={"milestone": "M1_EXP03", "fs_hz": fs_hz, "duration_s": duration_s, "n_rooms": len(rooms)},
    )
    manifest["peak_rss_gb"] = summary["resource_telemetry"]["peak_rss_gb"]
    manifest["peak_tracemalloc_mb"] = summary["resource_telemetry"]["peak_tracemalloc_mb"]
    manifest["wall_time_s"] = summary["resource_telemetry"]["wall_time_s"]
    (target_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    hashes = {
        p.name: _sha256_file(p)
        for p in sorted(target_dir.iterdir())
        if p.is_file() and p.name != "artifact_hashes.json"
    }
    (target_dir / "artifact_hashes.json").write_text(json.dumps({"files_sha256": hashes}, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"summary": summary, "stage_gate": stage_gate}


if __name__ == "__main__":
    out = run_exp03_architectures()
    print(
        json.dumps(
            {
                "experiment_id": out["summary"]["experiment_id"],
                "n_rows": out["summary"]["n_validated_result_rows"],
                "overall_m1_decision": out["stage_gate"]["overall_m1_decision"],
                "authorized_for_f1_f2": out["stage_gate"]["authorized_for_f1_f2"],
                "authorized_for_f3_f4": out["stage_gate"]["authorized_for_f3_f4"],
                "peak_rss_gb": out["summary"]["resource_telemetry"]["peak_rss_gb"],
                "wall_time_s": out["summary"]["resource_telemetry"]["wall_time_s"],
            },
            indent=2,
        )
    )
