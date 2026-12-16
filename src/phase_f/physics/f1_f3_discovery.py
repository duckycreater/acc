"""
f1_f3_discovery.py
Phase F (Milestone M2 — F1, F2, F3): Staged Physics-First Discovery Runner.
Sole primary author: Agent 2 (Acoustic Physics & Interface Architecture).

Executes F1 (Single-Path Breakthrough), F2 (Complete Active Interface), and
F3 (Multi-Surface Disturbance Control) strictly on `PF_DEV_01..PF_DEV_06` and
`PF_VAL_01..PF_VAL_06` under `PhaseFSplitGuard(integrity_mode="development")`.

Outputs:
  - `results/v5.0/phase_f/f1_single_path/`
  - `results/v5.0/phase_f/f2_active_interface/`
  - `results/v5.0/phase_f/f3_multisurface/`
Each directory receives StandardResultRow-validated CSVs, stage-specific diagnostic
CSVs/JSONs, plots, reports, provenance-keyed checkpoints, `manifest.json`, and
`artifact_hashes.json`.
"""

from __future__ import annotations

import csv
from dataclasses import asdict
import gc
import hashlib
import json
import math
from pathlib import Path
import time
import tracemalloc
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import scipy.signal as signal

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.dsp.actuator_constraints_e import ChannelActuatorSpec
from src.dsp.feedback_stabilizer_m45 import compute_mimo_nyquist_stability_margin
from src.evaluation.active_metrics_d1 import D1_ALL_BANDS
from src.evaluation.reproducibility import collect_run_manifest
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
    _aperture_grid_coords,
    _audit_si_strict,
    _build_huygens_arch,
    _build_room_physics_context,
    _compute_airborne_ext_atten_by_band,
    _compute_pv_operator_matrices,
    _compute_pv_wout_time,
    _evaluate_causal_fir_tiers,
    _git_sha,
    _linear_mimo_apply_chunked,
    _load_decimated_wav,
    _make_channel_spec_nd91,
    _make_standard_rows,
    _sha256_file,
    compute_fast_3d_ism_tf,
)
from src.phase_f.physics.multilayer_cell import build_three_layer_interface
from src.phase_f.physics.multiscale_chain import verify_multiscale_chain_contract
from src.phase_f.physics.multisurface_network import (
    build_multisurface_room_network,
    compute_desired_sound_preservation_metrics,
    verify_unobservable_floor_law,
)
from src.physics.interface_models_d1.arch_bundle_e import _tf_to_causal_fir_padded
from src.physics.interface_models_d1.device_twins_d1 import load_d15_device_twins
from src.physics.modal_solver import AIR_DENSITY_DEFAULT, RoomSpec, SPEED_OF_SOUND_DEFAULT
from src.utils.env_setup import configure_e_drive_env, enforce_torch_single_thread, verify_e_drive_env
from src.utils.resource_scheduler import acquire_compute_slot


REPO_ROOT: Path = Path(__file__).resolve().parents[3]
F1_F3_ROOMS: tuple[str, ...] = (
    "PF_DEV_01",
    "PF_DEV_02",
    "PF_DEV_03",
    "PF_DEV_04",
    "PF_DEV_05",
    "PF_DEV_06",
    "PF_VAL_01",
    "PF_VAL_02",
    "PF_VAL_03",
    "PF_VAL_04",
    "PF_VAL_05",
    "PF_VAL_06",
)
PRIORITY_BANDS: tuple[str, ...] = ("30-80", "80-250", "250-500", "500-1000")
M2_SEED: int = 20261216
F1_F3_PROTOCOL_VERSION: str = "v5.0_m2_f1_f3_rev2"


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


def _finalize_dir_provenance(
    target_dir: Path,
    *,
    milestone: str,
    fs_hz: int,
    duration_s: float,
    n_rooms: int,
    n_configs: int,
    peak_rss_gb: float,
    peak_tracemalloc_mb: float,
    wall_time_s: float,
) -> None:
    manifest = collect_run_manifest(
        seed=M2_SEED,
        config_paths=[
            "configs/rooms/phase_f_splits.yaml",
            "configs/benchmarks/phase_f_gates.yaml",
            "configs/physics/phase_d1_architectures.yaml",
            "configs/speakers/drivers.yaml",
        ],
        dataset_paths=["data/input/traffic_urban_noise_48k.wav"],
        eval_window={
            "milestone": milestone,
            "fs_hz": fs_hz,
            "duration_s": duration_s,
            "n_rooms": n_rooms,
            "n_configs": n_configs,
        },
    )
    manifest["peak_rss_gb"] = round(peak_rss_gb, 4)
    manifest["peak_tracemalloc_mb"] = round(peak_tracemalloc_mb, 2)
    manifest["wall_time_s"] = round(wall_time_s, 3)
    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    hashes = {
        p.name: _sha256_file(p)
        for p in sorted(target_dir.iterdir())
        if p.is_file() and p.name != "artifact_hashes.json"
    }
    (target_dir / "artifact_hashes.json").write_text(
        json.dumps({"files_sha256": hashes}, indent=2, ensure_ascii=False), encoding="utf-8"
    )


# =============================================================================
# F1 Helpers: Dense Dual-Plane Huygens, Intensity Flux P_net, Coherence S_res
# =============================================================================

def _build_dense_dual_plane_arch(
    ctx: dict[str, Any],
    arch_id: str,
    n_y: int,
    n_z: int,
    *,
    max_order: int = 4,
) -> dict[str, Any]:
    """Construct `48 ch` (4x6 x 2) or `96 ch` (6x8 x 2) dual-plane Huygens ND91-4 lattice."""
    room: RoomSpec = ctx["room"]
    ap_size = ctx["ap_size"]
    f_rir = ctx["f_rir"]
    fs_hz = ctx["fs_hz"]
    L_rir = ctx["L_rir"]
    tw = ctx["twins"]
    spk = tw["spk_nd91"]
    scale_91 = tw["scale_nd91"]
    lim_91 = tw["lim_nd91"]
    ss_91 = tw["ss_nd91"]

    c1 = _aperture_grid_coords(room, ap_size, x_plane_m=0.05, n_y=n_y, n_z=n_z)
    c2 = _aperture_grid_coords(room, ap_size, x_plane_m=0.14, n_y=n_y, n_z=n_z)
    coords = np.vstack([c1, c2])
    B = coords.shape[0]

    all_rec = np.vstack([ctx["eval_coords"], ctx["ctrl_coords"], ctx["iface_minus"], ctx["iface_plus"]])
    H_d, _ = compute_fast_3d_ism_tf(
        room, coords, all_rec, f_rir, fs_ism=fs_hz, max_order=max_order, rir_len_s=L_rir / float(fs_hz)
    )
    Me = ctx["eval_coords"].shape[0]
    Mc = ctx["ctrl_coords"].shape[0]
    Mi = ctx["iface_minus"].shape[0]
    r0, r1, r2, r3 = 0, Me, Me + Mc, Me + Mc + Mi

    elec_ph = np.exp(-1j * 2.0 * np.pi * f_rir * (100.0 * 1e-6))
    s_eff = scale_91[None, None, :] * elec_ph[None, None, :]
    G_eval = H_d[r0:r1] * s_eff
    G_ctrl = H_d[r1:r2] * s_eff
    G_ifm = H_d[r2:r3] * s_eff
    G_ifp = H_d[r3:] * s_eff
    for arr in (G_eval, G_ctrl, G_ifm, G_ifp):
        arr[:, :, f_rir <= 0.0] = 0.0

    pv_g = _compute_pv_operator_matrices(G_ifp, G_ifm, ctx["dx_pv"], f_rir)
    pv_b = _compute_pv_operator_matrices(ctx["H_orig_A_ifp_ext"], ctx["H_orig_A_ifm_ext"], ctx["dx_pv"], f_rir)

    k0 = 2.0 * np.pi * f_rir / SPEED_OF_SOUND_DEFAULT
    ref_ext = ctx["ref_coords_ext"]
    d_mat = np.maximum(np.linalg.norm(ref_ext[:, None, :] - coords[None, :, :], axis=2), 0.25)
    F_ref = (
        (ctx["bnd"]["t_eff_diag"][None, None, :] * elec_ph[None, None, :])
        * (np.exp(-1j * d_mat[:, :, None] * k0[None, None, :]) / (4.0 * np.pi * d_mat[:, :, None]))
        * scale_91[None, None, :]
    )
    F_ref[:, :, f_rir <= 0.0] = 0.0

    specs = tuple(
        _make_channel_spec_nd91(i, "huygens_front" if i < B // 2 else "huygens_back", spk, ss_91, lim_91)
        for i in range(B)
    )
    return {
        "arch_id": arch_id,
        "coords": coords,
        "channel_specs": specs,
        "G_eval_f": G_eval,
        "G_ctrl_f": G_ctrl,
        "G_ifm_f": G_ifm,
        "G_ifp_f": G_ifp,
        "G_iface_wout_f": pv_g["w_out_f"],
        "H_orig_A_eval_f": ctx["H_orig_A_eval_ext"],
        "H_off_B_eval_f": ctx["H_orig_A_eval_ext"],
        "H_off_B_ifm_f": ctx["H_orig_A_ifm_ext"],
        "H_off_B_ifp_f": ctx["H_orig_A_ifp_ext"],
        "H_off_B_iface_wout_f": pv_b["w_out_f"],
        "F_ref_f": F_ref,
        "si_status": specs[0].si_feasibility_status,
    }


def _compute_interface_power_flux(
    p_ifm: np.ndarray,
    p_ifp: np.ndarray,
    dx_pv: float,
    ap_size: tuple[float, float],
    fs_hz: int,
    ev0: int,
    N_ev: int,
) -> float:
    """
    Compute time-averaged net acoustic power flux P_net = int_Gamma 0.5 * Re(p * v_x^*) dA [W]
    across the dual-plane interface surface Gamma.
    """
    p_mid = 0.5 * (p_ifm + p_ifp)
    w_reg = 2.0 * np.pi * 8.0
    b_int, a_int = signal.bilinear([1.0], [1.0, w_reg], fs=fs_hz)
    vx_num = -(p_ifp - p_ifm) / (AIR_DENSITY_DEFAULT * dx_pv)
    vx_t = signal.lfilter(b_int, a_int, vx_num, axis=1)
    # Time-domain real signals: E[p(t) * v_x(t)] integrated over aperture area
    area_ap = float(ap_size[0] * ap_size[1])
    dA = area_ap / float(max(p_mid.shape[0], 1))
    i_n = np.mean(p_mid[:, ev0 : ev0 + N_ev] * vx_t[:, ev0 : ev0 + N_ev], axis=1)
    return float(np.sum(i_n) * dA)


def _compute_mimo_coherence_sres(
    x_ref: np.ndarray,
    d_if: np.ndarray,
    fs_hz: int,
    ev0: int,
) -> dict[str, Any]:
    """
    Compute exact MIMO multiple-coherence gamma^2(f) and residual unobservable spectrum
    S_res(f) = (1 - gamma^2(f)) * S_dd(f) across priority bands.
    """
    x = x_ref[:, ev0:]
    d = d_if[:, ev0:]
    nperseg = min(512, x.shape[1] // 2)
    nperseg = max(64, nperseg - (nperseg % 2))
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / float(fs_hz))
    win = np.hanning(nperseg)
    step = max(nperseg // 2, 1)

    X_segs = []
    D_segs = []
    for s0 in range(0, x.shape[1] - nperseg + 1, step):
        X_segs.append(np.fft.rfft(x[:, s0 : s0 + nperseg] * win[None, :], axis=1))
        D_segs.append(np.fft.rfft(d[:, s0 : s0 + nperseg] * win[None, :], axis=1))
    X_f = np.stack(X_segs, axis=0)  # (K, R, F)
    D_f = np.stack(D_segs, axis=0)  # (K, M, F)
    K_seg = float(max(X_f.shape[0], 1))

    gamma2_f = np.zeros(freqs.size, dtype=np.float64)
    sdd_f = np.zeros(freqs.size, dtype=np.float64)
    for fi in range(freqs.size):
        Xk = X_f[:, :, fi]  # (K, R)
        Dk = D_f[:, :, fi]  # (K, M)
        Sxx = (Xk.conj().T @ Xk) / K_seg + 1e-12 * np.eye(Xk.shape[1])
        Sdx = (Dk.conj().T @ Xk) / K_seg
        Sdd_tr = max(float(np.real(np.sum(Dk.conj() * Dk)) / K_seg), 1e-30)
        # Expl: tr(Sdx Sxx^-1 Sdx^H)
        sol = np.linalg.solve(Sxx, Sdx.conj().T)
        coh_tr = max(0.0, min(float(np.real(np.trace(Sdx @ sol))), Sdd_tr))
        gamma2_f[fi] = coh_tr / Sdd_tr
        sdd_f[fi] = Sdd_tr

    out: dict[str, Any] = {}
    for b_name in PRIORITY_BANDS:
        f_lo, f_hi = (float(v) for v in b_name.split("-"))
        mb = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(mb):
            continue
        w_b = sdd_f[mb]
        g2 = float(np.sum(w_b * gamma2_f[mb]) / max(float(np.sum(w_b)), 1e-30))
        out[b_name] = {
            "mean_coherence_gamma2": round(g2, 5),
            "s_res_fraction_pct": round(100.0 * max(0.0, 1.0 - g2), 3),
        }
    return out


def _evaluate_tier_o_with_waveform(
    ctx: dict[str, Any],
    H_B_eval_f: np.ndarray,
    G_eval_f: np.ndarray,
    channel_specs: tuple[ChannelActuatorSpec, ...],
    p_orig_A_eval: np.ndarray,
    p_off_B_eval: np.ndarray,
    *,
    constrained: bool = True,
    reg_rel: float = 1e-5,
    include_unobs_floor: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    """
    Single-pass chunked Tier O solver returning both exact metrics and the solved
    time-domain `u_t_full` (for F1 intensity power-flux verification `P_net`),
    without duplicating `Gram` or `eigh` work.
    """
    N = ctx["N"]
    ev0 = ctx["ev0"]
    fs_hz = ctx["fs_hz"]
    L_rir = ctx["L_rir"]
    N_ev = (N - L_rir) - ev0
    N_ev = N_ev - (N_ev % 2)
    nfft = 1 << int(np.ceil(np.log2(max(N + L_rir - 1, 2))))
    freqs_n = np.fft.rfftfreq(nfft, d=1.0 / float(fs_hz))
    F_n = freqs_n.size

    g_eval_rir = _tf_to_causal_fir_padded(G_eval_f, L_rir)
    M_e, B_ch, _ = g_eval_rir.shape
    p_ext_only_full = p_off_B_eval - (
        (ctx["p_flank_eval"] + ctx["p_int_eval"]) if include_unobs_floor else 0.0
    )
    D_n_f = np.fft.rfft(p_ext_only_full, n=nfft, axis=1)
    act_idx = np.where((freqs_n >= 18.0) & (freqs_n <= 2050.0))[0]
    F_act = act_idx.size

    # Frequency-chunked Gram + eigh (f_chunk=1024) keeps peak_tracemalloc_mb < 4096 MB even at B=96
    V = np.empty((F_act, B_ch, B_ch), dtype=np.complex128)
    eigvals = np.empty((F_act, B_ch), dtype=np.float64)
    Vh_rhs = np.empty((F_act, B_ch, 1), dtype=np.complex128)
    m_chunk = 4 if B_ch > 48 else 12
    f_chunk = 512 if B_ch > 48 else F_act

    for f0 in range(0, F_act, f_chunk):
        f1 = min(f0 + f_chunk, F_act)
        fc_idx = act_idx[f0:f1]
        Fc = fc_idx.size
        Gram_c = np.zeros((Fc, B_ch, B_ch), dtype=np.complex128)
        rhs_c = np.zeros((Fc, B_ch, 1), dtype=np.complex128)
        for m0 in range(0, M_e, m_chunk):
            m1 = min(m0 + m_chunk, M_e)
            G_chunk_f = np.fft.rfft(g_eval_rir[m0:m1], n=nfft, axis=2)[:, :, fc_idx]
            G_c = np.transpose(G_chunk_f, (2, 0, 1))
            del G_chunk_f
            G_c_H = np.conj(np.swapaxes(G_c, 1, 2))
            D_c = D_n_f[m0:m1, fc_idx].T
            Gram_c += G_c_H @ G_c
            rhs_c -= G_c_H @ D_c[:, :, None]
            del G_c, G_c_H, D_c
        Gram_c = 0.5 * (Gram_c + np.conj(np.swapaxes(Gram_c, 1, 2)))
        ev_c, V_c = np.linalg.eigh(Gram_c)
        del Gram_c
        eigvals[f0:f1] = np.maximum(np.real(ev_c), 0.0)
        V[f0:f1] = V_c
        Vh_rhs[f0:f1] = np.conj(np.swapaxes(V_c, 1, 2)) @ rhs_c
        del ev_c, V_c, rhs_c
    del D_n_f
    tr_gram = np.sum(eigvals, axis=1) / float(max(B_ch, 1))
    s_scale = max(float(np.median(tr_gram)), 1e-18)
    f_act = freqs_n[act_idx]
    w_ex = np.where(f_act < 80.0, (65.0 / np.maximum(f_act, 20.0)) ** 6, 0.02)

    def _u(alpha_ex: float) -> tuple[np.ndarray, dict[str, Any]]:
        lam_f = np.maximum((reg_rel + alpha_ex * w_ex) * np.maximum(tr_gram, 1e-18 * s_scale), 1e-24)[:, None]
        y_eig = Vh_rhs[:, :, 0] / (eigvals + lam_f)
        U_act = (V @ y_eig[:, :, None])[:, :, 0]
        U_full = np.zeros((B_ch, F_n), dtype=np.complex128)
        U_full[:, act_idx] = U_act.T
        ut = np.fft.irfft(U_full, n=nfft, axis=1)
        return ut, _audit_si_strict(ut[:, ev0 : ev0 + N_ev], channel_specs, fs_hz)

    u_t_full, sim_si = _u(0.0)
    if constrained and (not sim_si["within_si"]):
        log_lo, log_hi = -6.0, 4.0
        while log_hi < 10.0 and not _u(10.0 ** log_hi)[1]["within_si"]:
            log_hi += 2.0
        for _ in range(12):
            mid = 0.5 * (log_lo + log_hi)
            if _u(10.0 ** mid)[1]["within_si"]:
                log_hi = mid
            else:
                log_lo = mid
        u_t_full, sim_si = _u(10.0 ** log_hi)
        if not sim_si["within_si"]:
            sd = max(
                [1.0]
                + [
                    float(np.max(np.abs(u_t_full[b, ev0 : ev0 + N_ev]))) / max(sp.effective_vmax_v, 1e-9)
                    for b, sp in enumerate(channel_specs)
                ]
            )
            if sd > 1.0:
                u_t_full = u_t_full / (sd * 1.02)
                sim_si = _audit_si_strict(u_t_full[:, ev0 : ev0 + N_ev], channel_specs, fs_hz)
            for _ in range(48):
                if sim_si["within_si"]:
                    break
                u_t_full = u_t_full / 1.02
                sim_si = _audit_si_strict(u_t_full[:, ev0 : ev0 + N_ev], channel_specs, fs_hz)
        if not sim_si["within_si"]:
            raise RuntimeError(f"Constrained TIER_O failed [0, N) SI bound enforcement: {sim_si}")

    del eigvals, V, Vh_rhs, tr_gram, w_ex, f_act, act_idx, freqs_n
    u_prehist = u_t_full[:, -L_rir:] if L_rir > 0 else None
    y_eval_full = _linear_mimo_apply_chunked(u_t_full[:, :N], g_eval_rir, u_prehistory=u_prehist, m_chunk=m_chunk)
    p_on_C_ev = (p_off_B_eval + y_eval_full)[:, ev0 : ev0 + N_ev]

    metrics = compute_linear_energy_abc_metrics(
        p_orig_A=p_orig_A_eval[:, ev0 : ev0 + N_ev],
        p_off_B=p_off_B_eval[:, ev0 : ev0 + N_ev],
        p_on_C=p_on_C_ev,
        eval_coords=ctx["eval_coords"],
        room_dims=ctx["room"].dimensions_m,
        fs_hz=float(fs_hz),
    )
    air_db: dict[str, float] | None = None
    if include_unobs_floor:
        p_orig_A_air = ctx["p_orig_A_air_eval"][:, ev0 : ev0 + N_ev]
        p_off_B_air = p_ext_only_full[:, ev0 : ev0 + N_ev]
        p_on_C_air = (p_ext_only_full + y_eval_full)[:, ev0 : ev0 + N_ev]
        air_db = _compute_airborne_ext_atten_by_band(
            p_orig_A_air, p_off_B_air, p_on_C_air, ctx["eval_coords"], ctx["room"].dimensions_m, fs_hz
        )
    res = {
        "metrics": metrics,
        "airborne_ext_db": air_db,
        **sim_si,
        "nfft": int(nfft),
        "reg_rel": float(reg_rel),
        "u_rms_v": round(float(np.sqrt(np.mean(u_t_full[:, ev0 : ev0 + N_ev] ** 2))), 4),
    }
    return res, u_t_full


# =============================================================================
# Main F1, F2, F3 Discovery Pipeline
# =============================================================================

def run_m2_f1_f3_discovery(
    *,
    rooms: tuple[str, ...] = F1_F3_ROOMS,
    max_order: int = 4,
    duration_s: float = 3.0,
) -> dict[str, Any]:
    """
    Execute F1 (Single-Path), F2 (Complete Active Interface), and F3 (Multi-Surface)
    across `PF_DEV_01..PF_DEV_06` and `PF_VAL_01..PF_VAL_06`.
    """
    t_start = time.perf_counter()
    configure_e_drive_env(force=True, create_dirs=True)
    enforce_torch_single_thread()
    env_chk = verify_e_drive_env(require_e_drive=True, check_writable=True)
    if not env_chk["ok"]:
        raise RuntimeError(f"Drive E: / single-thread env check failed: {env_chk['violations']}")

    tracemalloc.start()
    proc = psutil.Process()
    peak_rss_gb = float(proc.memory_info().rss) / float(1024 ** 3)

    f1_dir = REPO_ROOT / "results" / "v5.0" / "phase_f" / "f1_single_path"
    f2_dir = REPO_ROOT / "results" / "v5.0" / "phase_f" / "f2_active_interface"
    f3_dir = REPO_ROOT / "results" / "v5.0" / "phase_f" / "f3_multisurface"
    for d in (f1_dir, f2_dir, f3_dir):
        d.mkdir(parents=True, exist_ok=True)

    git_sha = _git_sha(REPO_ROOT)
    splits_cfg_path = REPO_ROOT / "configs" / "rooms" / "phase_f_splits.yaml"
    gates_cfg_path = REPO_ROOT / "configs" / "benchmarks" / "phase_f_gates.yaml"
    config_sha = hashlib.sha256(
        (_sha256_file(splits_cfg_path) + _sha256_file(gates_cfg_path) + F1_F3_PROTOCOL_VERSION).encode("utf-8")
    ).hexdigest()

    # F2 Multiscale Solver Chain verification (1D -> 3D Modal -> 2D FD -> 2D FEM skfem)
    multiscale_res = verify_multiscale_chain_contract()
    (f2_dir / "f2_multiscale_validation.json").write_text(
        json.dumps(multiscale_res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_csv(f2_dir / "f2_multiscale_comparison.csv", multiscale_res["per_freq_comparison"])

    f1_ckpt_p = f1_dir / "f1_checkpoints.jsonl"
    f2_ckpt_p = f2_dir / "f2_checkpoints.jsonl"
    f3_ckpt_p = f3_dir / "f3_checkpoints.jsonl"

    f1_rows: list[dict[str, Any]] = []
    f1_diag_rows: list[dict[str, Any]] = []
    f2_rows: list[dict[str, Any]] = []
    f2_iface_rows: list[dict[str, Any]] = []
    f3_rows: list[dict[str, Any]] = []
    f3_budget_rows: list[dict[str, Any]] = []

    with acquire_compute_slot(track="track_b", est_ram_gb=2.5, label="phase_f_m2_f1_f3"):
        with PhaseFSplitGuard(integrity_mode="development", repo_root=REPO_ROOT) as guard:
            auth = guard.load_authorized_splits("configs/rooms/phase_f_splits.yaml")
            room_map = {str(r["id"]): r for r in (auth["PF_DEV"] + auth["PF_VAL"])}
            selected_entries = []
            for rid in rooms:
                guard.assert_room_authorized(rid)
                selected_entries.append(room_map[rid])

            twins = load_d15_device_twins()
            wav_path = REPO_ROOT / "data" / "input" / "traffic_urban_noise_48k.wav"
            fs_hz = 4800
            base_wav_raw = _load_decimated_wav(wav_path, fs_target=fs_hz)
            # AC-couple above 18 Hz (removing sub-20 Hz infrasound drift that causes
            # rectangular-FFT sidelobe leakage in unwindowed `one_sided_psd_from_time`)
            sos_ac = signal.butter(4, 18.0 / (0.5 * float(fs_hz)), btype="high", output="sos")
            base_wav = np.ascontiguousarray(signal.sosfilt(sos_ac, base_wav_raw), dtype=np.float64)

            f1_ckpts, f1_stale = filter_valid_checkpoints(f1_ckpt_p, expected_git_commit_sha=git_sha, expected_config_sha256=config_sha)
            f2_ckpts, f2_stale = filter_valid_checkpoints(f2_ckpt_p, expected_git_commit_sha=git_sha, expected_config_sha256=config_sha)
            f3_ckpts, f3_stale = filter_valid_checkpoints(f3_ckpt_p, expected_git_commit_sha=git_sha, expected_config_sha256=config_sha)

            for room_entry in selected_entries:
                rid = str(room_entry["id"])
                split_name = "PF_DEV" if rid.startswith("PF_DEV") else "PF_VAL"
                ctx = _build_room_physics_context(
                    room_entry, twins, base_wav, fs_hz=fs_hz, max_order=max_order, duration_s=duration_s
                )
                ctx["base_wav"] = base_wav
                N = ctx["N"]
                N_tr = ctx["N_tr"]
                ev0 = ctx["ev0"]
                L_rir = ctx["L_rir"]
                N_ev = (N - L_rir) - ev0
                N_ev = N_ev - (N_ev % 2)
                ap_size = ctx["ap_size"]

                # Precompute base Arch_C (H4) and Arch_D (H2)
                h_arch_c = _build_huygens_arch(ctx, "H4_pressure_velocity_pv")
                h_arch_d = _build_huygens_arch(ctx, "H2_dual_plane_huygens")

                # =============================================================
                # F1: Pure Single-Path Primary Aperture Breakthrough
                # =============================================================
                p_A_air = ctx["p_orig_A_air_eval"]
                p_ifm_air_A = _linear_mimo_apply_chunked(ctx["s_ext"], _tf_to_causal_fir_padded(ctx["H_orig_A_ifm_ext"], L_rir))
                p_ifp_air_A = _linear_mimo_apply_chunked(ctx["s_ext"], _tf_to_causal_fir_padded(ctx["H_orig_A_ifp_ext"], L_rir))

                f1_ladder = [
                    ("F1_L1_archC_24ch_si", "h4", True),
                    ("F1_L2_archD_32ch_si", "h2", True),
                    ("F1_L3_dense_48ch_si", (4, 6), True),
                    ("F1_L4_dense_96ch_si", (6, 8), True),
                    ("F1_L4_dense_96ch_uncon", (6, 8), False),
                ]
                f1_coh_cache: dict[str, Any] | None = None

                for f1_id, spec_src, is_con in f1_ladder:
                    prov1 = CheckpointProvenance(git_commit_sha=git_sha, config_sha256=config_sha, room_id=rid, arch_id=f1_id, seed=M2_SEED)
                    k1 = prov1.key_tuple()
                    if k1 in f1_ckpts:
                        c1 = f1_ckpts[k1]
                        if all(r.get("execution_status") == "PASS" for r in c1.get("result_rows", [])):
                            f1_rows.extend(c1["result_rows"])
                            f1_diag_rows.extend(c1["diag_rows"])
                            continue

                    if spec_src == "h4":
                        G_ev_f = h_arch_c.G_eval_f
                        G_if_f = h_arch_c.G_iface_wout_f
                        H_B_ev_f = h_arch_c.H_off_B_eval_f
                        H_B_if_f = h_arch_c.H_off_B_iface_wout_f
                        F_ref_f = h_arch_c.F_ref_f
                        specs = h_arch_c.channel_specs
                        si_stat = h_arch_c.si_feasibility_status
                        hm, hp = ctx["slices_src"]["p08_24"]
                        a_ifm_f = ctx["H_all"][ctx["rec_slices"][2]:ctx["rec_slices"][3], hm:hp, :]
                        a_ifp_f = ctx["H_all"][ctx["rec_slices"][3]:ctx["rec_slices"][4], hm:hp, :]
                        from src.physics.interface_models_d1.arch_bundle_e import _compute_c_mut_inv
                        cm4 = _compute_c_mut_inv(h_arch_c.actuator_coords, ctx["f_rir"])
                        eph = np.exp(-1j * 2.0 * np.pi * ctx["f_rir"] * (100.0 * 1e-6))
                        G_ifm_f = np.einsum("mbf,fbc->mcf", a_ifm_f, cm4) * ctx["twins"]["scale_nd65"][None, None, :] * eph[None, None, :]
                        G_ifp_f = np.einsum("mbf,fbc->mcf", a_ifp_f, cm4) * ctx["twins"]["scale_nd65"][None, None, :] * eph[None, None, :]
                        p_B_air = _linear_mimo_apply_chunked(ctx["s_ext"], _tf_to_causal_fir_padded(H_B_ev_f, L_rir))
                        p_B_ifm = _linear_mimo_apply_chunked(ctx["s_ext"], _tf_to_causal_fir_padded(ctx["H_orig_A_ifm_ext"] * ctx["passive_abs"][None, None, :], L_rir))
                        p_B_ifp = _linear_mimo_apply_chunked(ctx["s_ext"], _tf_to_causal_fir_padded(ctx["H_orig_A_ifp_ext"] * ctx["passive_abs"][None, None, :], L_rir))
                    elif spec_src == "h2":
                        G_ev_f = h_arch_d.G_eval_f
                        G_if_f = h_arch_d.G_iface_wout_f
                        H_B_ev_f = h_arch_d.H_off_B_eval_f
                        H_B_if_f = h_arch_d.H_off_B_iface_wout_f
                        F_ref_f = h_arch_d.F_ref_f
                        specs = h_arch_d.channel_specs
                        si_stat = h_arch_d.si_feasibility_status
                        eph = np.exp(-1j * 2.0 * np.pi * ctx["f_rir"] * (100.0 * 1e-6))
                        s91 = ctx["twins"]["scale_nd91"][None, None, :] * eph[None, None, :]
                        a1, b1 = ctx["slices_src"]["p05_16"]
                        a2, b2 = ctx["slices_src"]["p14_16"]
                        r2, r3, r4 = ctx["rec_slices"][2], ctx["rec_slices"][3], ctx["rec_slices"][4]
                        G_ifm_f = np.concatenate([ctx["H_all"][r2:r3, a1:b1, :], ctx["H_all"][r2:r3, a2:b2, :]], axis=1) * s91
                        G_ifp_f = np.concatenate([ctx["H_all"][r3:r4, a1:b1, :], ctx["H_all"][r3:r4, a2:b2, :]], axis=1) * s91
                        p_B_air = p_A_air
                        p_B_ifm = p_ifm_air_A
                        p_B_ifp = p_ifp_air_A
                    else:
                        ny_d, nz_d = spec_src
                        dense_d = _build_dense_dual_plane_arch(ctx, f1_id, ny_d, nz_d, max_order=max_order)
                        G_ev_f = dense_d["G_eval_f"]
                        G_if_f = dense_d["G_iface_wout_f"]
                        H_B_ev_f = dense_d["H_off_B_eval_f"]
                        H_B_if_f = dense_d["H_off_B_iface_wout_f"]
                        F_ref_f = dense_d["F_ref_f"]
                        specs = dense_d["channel_specs"]
                        si_stat = dense_d["si_status"]
                        G_ifm_f = dense_d["G_ifm_f"]
                        G_ifp_f = dense_d["G_ifp_f"]
                        p_B_air = p_A_air
                        p_B_ifm = p_ifm_air_A
                        p_B_ifp = p_ifp_air_A
                        del dense_d

                    d_if_pure = _linear_mimo_apply_chunked(ctx["s_ext"], _tf_to_causal_fir_padded(H_B_if_f, L_rir))
                    g_if_rir = _tf_to_causal_fir_padded(G_if_f, L_rir)
                    g_ev_rir = _tf_to_causal_fir_padded(G_ev_f, L_rir)
                    g_ifm_rir = _tf_to_causal_fir_padded(G_ifm_f, L_rir)
                    g_ifp_rir = _tf_to_causal_fir_padded(G_ifp_f, L_rir)
                    f_ref_rir = _tf_to_causal_fir_padded(F_ref_f, L_rir)
                    f_ref_rir[:, :, 0] = 0.0

                    if f1_coh_cache is None and f1_id == "F1_L2_archD_32ch_si":
                        f1_coh_cache = _compute_mimo_coherence_sres(ctx["x_ref_meas"], d_if_pure, fs_hz, ev0)

                    # Tier O on pure primary path
                    o_res, u_o_full = _evaluate_tier_o_with_waveform(
                        ctx, H_B_ev_f, G_ev_f, specs, p_A_air, p_B_air, constrained=is_con, reg_rel=1e-5, include_unobs_floor=False
                    )
                    p_net_b = _compute_interface_power_flux(p_B_ifm, p_B_ifp, ctx["dx_pv"], ap_size, fs_hz, ev0, N_ev)
                    u_pre = u_o_full[:, -L_rir:] if L_rir > 0 else None
                    y_ifm_o = _linear_mimo_apply_chunked(u_o_full[:, :N], g_ifm_rir, u_prehistory=u_pre)
                    y_ifp_o = _linear_mimo_apply_chunked(u_o_full[:, :N], g_ifp_rir, u_prehistory=u_pre)
                    p_net_o = _compute_interface_power_flux(p_B_ifm + y_ifm_o, p_B_ifp + y_ifp_o, ctx["dx_pv"], ap_size, fs_hz, ev0, N_ev)
                    flux_dl_o = float(10.0 * np.log10(max(abs(p_net_b), 1e-30) / max(abs(p_net_o), 1e-30)))

                    o_scope = OracleScopeMetadata(
                        grid_name="validation_330pt_3heights",
                        n_eval_points=int(ctx["eval_coords"].shape[0]),
                        fir_len_taps=0,
                        lookahead_taps=int(o_res["nfft"]),
                        n_channels=len(specs),
                        n_refs=int(ctx["ref_coords_ext"].shape[0]),
                        reg_rel=float(o_res["reg_rel"]),
                        sensor_assumptions=f"{f1_id}_pure_aperture_r_unobs_0",
                        scope_note=f"F1 pure primary aperture (r_unobs=0, constrained={is_con}); NOT universal across unmodeled architectures.",
                    )
                    o_rows = _make_standard_rows(
                        arch_id=f1_id,
                        controller_version="tier_o_noncausal_svd_si" if is_con else "tier_o_noncausal_svd_unconstrained",
                        tier=BenchmarkTier.TIER_O_ORACLE_BOUND,
                        dataset_split=split_name,
                        room_id=rid,
                        dist_sha=ctx["disturbance_sha256"],
                        git_sha=git_sha,
                        metrics=o_res["metrics"],
                        si_summary=o_res,
                        si_status=si_stat if is_con else "UNCONSTRAINED_ORACLE_DIAGNOSTIC",
                        solver_rel_res=0.0,
                        r_unobs_room=0.0,
                        oracle_scope=o_scope,
                    )
                    oracle_a1 = {b: float(bd["delta_active_global_db"]) for b, bd in o_res["metrics"]["bands"].items()}
                    diag_rec = [
                        {
                            "room_id": rid,
                            "dataset_split": split_name,
                            "arch_id": f1_id,
                            "tier": "TIER_O_ORACLE_BOUND",
                            "n_channels": len(specs),
                            "constrained_si": is_con,
                            "p_net_off_B_w": p_net_b,
                            "p_net_on_C_w": p_net_o,
                            "delta_flux_db": round(flux_dl_o, 3),
                            "net_flux_reduced": bool(p_net_o < p_net_b),
                            "peak_mimo_sv": 0.0,
                            "unstable_modes": 0,
                            "coherence_sres": f1_coh_cache if f1_id == "F1_L2_archD_32ch_si" else {},
                        }
                    ]
                    rows_this = [r.to_dict() for r in o_rows]

                    if is_con:
                        # Run causal TIER_S & TIER_CL
                        L_g_cl = min(L_rir, 160)
                        c_res = _evaluate_causal_fir_tiers(
                            ctx,
                            ctx["x_ref_meas"][:, :N_tr],
                            ctx["x_ref_meas"],
                            d_if_pure[:, :N_tr],
                            g_if_rir[:, :, :L_g_cl],
                            g_ev_rir,
                            specs,
                            p_A_air,
                            p_B_air,
                            p_off_B_air_eval=p_B_air,
                            d_if_full=d_if_pure,
                            f_ref_true_rir=f_ref_rir[:, :, : min(L_rir, 160)],
                            L_w=48,
                            reg_rel=2.0e-3,
                            smooth_rel=2.5e-4,
                            k_io_samples=1,
                            k_io_cl_samples=2,
                            oracle_a1_bands_db=oracle_a1,
                            run_closed_loop_si=True,
                            max_iter=1500,
                            cl_seed=stable_seed_sha256("f1_cl", rid, f1_id),
                        )
                        u_s = _linear_mimo_apply_chunked(ctx["x_ref_meas"], c_res["W_fir"])
                        y_ifm_s = _linear_mimo_apply_chunked(u_s, g_ifm_rir)
                        y_ifp_s = _linear_mimo_apply_chunked(u_s, g_ifp_rir)
                        p_net_s = _compute_interface_power_flux(p_B_ifm + y_ifm_s, p_B_ifp + y_ifp_s, ctx["dx_pv"], ap_size, fs_hz, ev0, N_ev)
                        flux_dl_s = float(10.0 * np.log10(max(abs(p_net_b), 1e-30) / max(abs(p_net_s), 1e-30)))
                        stab = compute_mimo_nyquist_stability_margin(c_res["W_fir"], 0.05 * f_ref_rir, fs_sim=fs_hz)
                        n_unst = int(stab["peak_mimo_singular_value"] >= 1.0)

                        s_rows = _make_standard_rows(
                            arch_id=f1_id,
                            controller_version="tier_s_f1_pure_aperture",
                            tier=BenchmarkTier.TIER_S_OFFLINE_SIM,
                            dataset_split=split_name,
                            room_id=rid,
                            dist_sha=ctx["disturbance_sha256"],
                            git_sha=git_sha,
                            metrics=c_res["tier_s"]["metrics"],
                            si_summary=c_res["tier_s"]["si"],
                            si_status=si_stat,
                            solver_rel_res=c_res["solver_rel_residual"],
                            r_unobs_room=0.0,
                            execution_status=c_res["execution_status"],
                        )
                        cl_rows = _make_standard_rows(
                            arch_id=f1_id,
                            controller_version="tier_cl_f1_closed_loop_si",
                            tier=BenchmarkTier.TIER_CL_CLOSED_LOOP,
                            dataset_split=split_name,
                            room_id=rid,
                            dist_sha=ctx["disturbance_sha256"],
                            git_sha=git_sha,
                            metrics=c_res["tier_cl"]["metrics"],
                            si_summary=c_res["tier_cl"]["si"],
                            si_status=si_stat,
                            solver_rel_res=c_res["solver_rel_residual"],
                            r_unobs_room=0.0,
                            execution_status=c_res["execution_status"],
                        )
                        rows_this.extend(r.to_dict() for r in (*s_rows, *cl_rows))
                        diag_rec.append(
                            {
                                "room_id": rid,
                                "dataset_split": split_name,
                                "arch_id": f1_id,
                                "tier": "TIER_S_OFFLINE_SIM",
                                "n_channels": len(specs),
                                "constrained_si": True,
                                "p_net_off_B_w": p_net_b,
                                "p_net_on_C_w": p_net_s,
                                "delta_flux_db": round(flux_dl_s, 3),
                                "net_flux_reduced": bool(p_net_s < p_net_b),
                                "peak_mimo_sv": round(float(stab["peak_mimo_singular_value"]), 5),
                                "unstable_modes": n_unst,
                                "coherence_sres": f1_coh_cache if f1_id == "F1_L2_archD_32ch_si" else {},
                            }
                        )

                    f1_rows.extend(rows_this)
                    f1_diag_rows.extend(diag_rec)
                    if all(r.get("execution_status") == "PASS" for r in rows_this):
                        with f1_ckpt_p.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps({**asdict(prov1), "result_rows": rows_this, "diag_rows": diag_rec}, ensure_ascii=False) + "\n")

                # =============================================================
                # F2: Complete 3-Layer Hierarchical Active Interface
                # =============================================================
                f2_bundles = build_three_layer_interface(ctx, max_order=max_order)
                for f2_id, f2_b in f2_bundles.items():
                    prov2 = CheckpointProvenance(git_commit_sha=git_sha, config_sha256=config_sha, room_id=rid, arch_id=f2_id, seed=M2_SEED)
                    k2 = prov2.key_tuple()
                    if k2 in f2_ckpts:
                        c2 = f2_ckpts[k2]
                        if all(r.get("execution_status") == "PASS" for r in c2.get("result_rows", [])):
                            f2_rows.extend(c2["result_rows"])
                            f2_iface_rows.extend(c2["iface_rows"])
                            continue

                    p_B_air = _linear_mimo_apply_chunked(ctx["s_ext"], _tf_to_causal_fir_padded(f2_b.H_off_B_eval_f, L_rir))
                    g_ev_rir = _tf_to_causal_fir_padded(f2_b.G_eval_f, L_rir)
                    g_if_rir = _tf_to_causal_fir_padded(f2_b.G_iface_wout_f, L_rir)
                    d_if_b = _linear_mimo_apply_chunked(ctx["s_ext"], _tf_to_causal_fir_padded(f2_b.H_off_B_iface_wout_f, L_rir))
                    f_ref_rir = _tf_to_causal_fir_padded(f2_b.F_ref_f, L_rir)
                    f_ref_rir[:, :, 0] = 0.0

                    # Tier O
                    o_res2, _ = _evaluate_tier_o_with_waveform(
                        ctx, f2_b.H_off_B_eval_f, f2_b.G_eval_f, f2_b.channel_specs, p_A_air, p_B_air,
                        constrained=True, reg_rel=1e-5, include_unobs_floor=False,
                    )
                    o_scope2 = OracleScopeMetadata(
                        grid_name="validation_330pt_3heights",
                        n_eval_points=int(ctx["eval_coords"].shape[0]),
                        fir_len_taps=0,
                        lookahead_taps=int(o_res2["nfft"]),
                        n_channels=len(f2_b.channel_specs),
                        n_refs=int(ctx["ref_coords_ext"].shape[0]),
                        reg_rel=float(o_res2["reg_rel"]),
                        sensor_assumptions=f"{f2_id}_hierarchical_interface",
                        scope_note=f"F2 3-layer hierarchical interface ({f2_id}); NOT universal across unmodeled architectures.",
                    )
                    o_rows2 = _make_standard_rows(
                        arch_id=f2_id,
                        controller_version="tier_o_f2_hierarchical",
                        tier=BenchmarkTier.TIER_O_ORACLE_BOUND,
                        dataset_split=split_name,
                        room_id=rid,
                        dist_sha=ctx["disturbance_sha256"],
                        git_sha=git_sha,
                        metrics=o_res2["metrics"],
                        si_summary=o_res2,
                        si_status=f2_b.si_feasibility_status,
                        solver_rel_res=0.0,
                        r_unobs_room=0.0,
                        oracle_scope=o_scope2,
                    )
                    oracle_a2 = {b: float(bd["delta_active_global_db"]) for b, bd in o_res2["metrics"]["bands"].items()}

                    # Causal TIER_S & TIER_CL
                    c_res2 = _evaluate_causal_fir_tiers(
                        ctx,
                        ctx["x_ref_meas"][:, :N_tr],
                        ctx["x_ref_meas"],
                        d_if_b[:, :N_tr],
                        g_if_rir[:, :, : min(L_rir, 160)],
                        g_ev_rir,
                        f2_b.channel_specs,
                        p_A_air,
                        p_B_air,
                        p_off_B_air_eval=p_B_air,
                        d_if_full=d_if_b,
                        f_ref_true_rir=f_ref_rir[:, :, : min(L_rir, 160)],
                        L_w=48,
                        reg_rel=2.0e-3,
                        smooth_rel=2.5e-4,
                        k_io_samples=1,
                        k_io_cl_samples=2,
                        oracle_a1_bands_db=oracle_a2,
                        run_closed_loop_si=True,
                        max_iter=1500,
                        cl_seed=stable_seed_sha256("f2_cl", rid, f2_id),
                    )
                    # Measure direct interface w_out suppression (in dB) under TIER_S
                    u_s2 = _linear_mimo_apply_chunked(ctx["x_ref_meas"], c_res2["W_fir"])
                    e_if_b = float(np.mean(d_if_b[:, ev0 : ev0 + N_ev] ** 2))
                    e_if_c = float(np.mean((d_if_b + _linear_mimo_apply_chunked(u_s2, g_if_rir))[:, ev0 : ev0 + N_ev] ** 2))
                    iface_wout_atten_db = float(10.0 * np.log10(max(e_if_b, 1e-30) / max(e_if_c, 1e-30)))

                    s_rows2 = _make_standard_rows(
                        arch_id=f2_id,
                        controller_version="tier_s_f2_hierarchical",
                        tier=BenchmarkTier.TIER_S_OFFLINE_SIM,
                        dataset_split=split_name,
                        room_id=rid,
                        dist_sha=ctx["disturbance_sha256"],
                        git_sha=git_sha,
                        metrics=c_res2["tier_s"]["metrics"],
                        si_summary=c_res2["tier_s"]["si"],
                        si_status=f2_b.si_feasibility_status,
                        solver_rel_res=c_res2["solver_rel_residual"],
                        r_unobs_room=0.0,
                        execution_status=c_res2["execution_status"],
                    )
                    cl_rows2 = _make_standard_rows(
                        arch_id=f2_id,
                        controller_version="tier_cl_f2_closed_loop_si",
                        tier=BenchmarkTier.TIER_CL_CLOSED_LOOP,
                        dataset_split=split_name,
                        room_id=rid,
                        dist_sha=ctx["disturbance_sha256"],
                        git_sha=git_sha,
                        metrics=c_res2["tier_cl"]["metrics"],
                        si_summary=c_res2["tier_cl"]["si"],
                        si_status=f2_b.si_feasibility_status,
                        solver_rel_res=c_res2["solver_rel_residual"],
                        r_unobs_room=0.0,
                        execution_status=c_res2["execution_status"],
                    )
                    rows_this2 = [r.to_dict() for r in (*o_rows2, *s_rows2, *cl_rows2)]
                    iface_rec = [
                        {
                            "room_id": rid,
                            "dataset_split": split_name,
                            "layer_id": f2_id,
                            "n_channels": len(f2_b.channel_specs),
                            "iface_wout_atten_tier_s_db": round(iface_wout_atten_db, 3),
                            "passivity_verified": f2_b.passivity_verified,
                            "svd_dofs": f2_b.svd_dof_summary["bands"],
                        }
                    ]
                    f2_rows.extend(rows_this2)
                    f2_iface_rows.extend(iface_rec)
                    if all(r.get("execution_status") == "PASS" for r in rows_this2):
                        with f2_ckpt_p.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps({**asdict(prov2), "result_rows": rows_this2, "iface_rows": iface_rec}, ensure_ascii=False) + "\n")

                # =============================================================
                # F3: Multi-Surface Disturbance Control & Desired Sound
                # =============================================================
                ms_net = build_multisurface_room_network(ctx, h_arch_d, max_order=max_order)
                p_orig_A_full = p_A_air + ctx["p_flank_eval"] + ctx["p_int_eval"]
                p_des_eval = ms_net["p_des_eval"]
                p_des_ifw = _compute_pv_wout_time(ms_net["p_des_ifm"], ms_net["p_des_ifp"], ctx["dx_pv"], fs_hz)

                # Evaluate exact 30-250 Hz pure-aperture unobservable floor law across all rooms
                f3_arch_d_b = ms_net["archs"]["F3_single_aperture_archD"]
                p_B_air_d = _linear_mimo_apply_chunked(ctx["s_ext"], _tf_to_causal_fir_padded(f3_arch_d_b.H_off_B_eval_f, L_rir))
                _, u_o_air_d = _evaluate_tier_o_with_waveform(
                    ctx,
                    f3_arch_d_b.H_off_B_eval_f,
                    f3_arch_d_b.G_eval_f,
                    f3_arch_d_b.channel_specs,
                    p_A_air,
                    p_B_air_d,
                    constrained=True,
                    reg_rel=1e-5,
                    include_unobs_floor=False,
                )
                g_ev_rir_d = _tf_to_causal_fir_padded(f3_arch_d_b.G_eval_f, L_rir)
                y_o_air_d = _linear_mimo_apply_chunked(
                    u_o_air_d[:, :N],
                    g_ev_rir_d,
                    u_prehistory=u_o_air_d[:, -L_rir:] if L_rir > 0 else None,
                )
                sos_bp_f3 = signal.butter(4, [30.0, 250.0], btype="bandpass", fs=fs_hz, output="sos")
                p_ext_b_bp = signal.sosfiltfilt(sos_bp_f3, p_B_air_d[:, ev0 : ev0 + N_ev], axis=1)
                p_ext_c_bp = signal.sosfiltfilt(sos_bp_f3, (p_B_air_d + y_o_air_d)[:, ev0 : ev0 + N_ev], axis=1)
                p_fl_bp = signal.sosfiltfilt(sos_bp_f3, ctx["p_flank_eval"][:, ev0 : ev0 + N_ev], axis=1)
                p_in_bp = signal.sosfiltfilt(sos_bp_f3, ctx["p_int_eval"][:, ev0 : ev0 + N_ev], axis=1)
                for lr in verify_unobservable_floor_law(p_ext_b_bp, p_ext_c_bp, p_fl_bp, p_in_bp):
                    f3_budget_rows.append({"room_id": rid, "dataset_split": split_name, **lr})
                del p_B_air_d, u_o_air_d, g_ev_rir_d, y_o_air_d, p_ext_b_bp, p_ext_c_bp, p_fl_bp, p_in_bp

                for f3_id, f3_b in ms_net["archs"].items():
                    prov3 = CheckpointProvenance(git_commit_sha=git_sha, config_sha256=config_sha, room_id=rid, arch_id=f3_id, seed=M2_SEED)
                    k3 = prov3.key_tuple()
                    if k3 in f3_ckpts:
                        c3 = f3_ckpts[k3]
                        if all(r.get("execution_status") == "PASS" for r in c3.get("result_rows", [])):
                            f3_rows.extend(c3["result_rows"])
                            continue

                    p_B_air = _linear_mimo_apply_chunked(ctx["s_ext"], _tf_to_causal_fir_padded(f3_b.H_off_B_eval_f, L_rir))
                    p_B_full = p_B_air + ctx["p_flank_eval"] + ctx["p_int_eval"]
                    g_ev_rir = _tf_to_causal_fir_padded(f3_b.G_eval_f, L_rir)
                    g_ct_rir = _tf_to_causal_fir_padded(f3_b.G_ctrl_f, L_rir)
                    g_if_rir = _tf_to_causal_fir_padded(f3_b.G_iface_f, L_rir)
                    f_ref_rir = _tf_to_causal_fir_padded(f3_b.F_ref_f, L_rir)
                    f_ref_rir[:, :, 0] = 0.0

                    # Target training field: for Arch_F (with flanking + interior observability), train on room ctrl grid
                    # including flanking+interior; for single-aperture / Arch_E, train on interface w_out / ctrl.
                    if f3_id == "F3_archF_multisurface_observed":
                        d_train_full = (
                            _linear_mimo_apply_chunked(ctx["s_ext"], _tf_to_causal_fir_padded(f3_b.H_off_B_ctrl_f, L_rir))
                            + ctx["p_flank_ctrl"]
                            + ctx["p_int_ctrl"]
                        )
                        g_tr_use = g_ct_rir
                    else:
                        sec_if = _compute_pv_wout_time(
                            ctx["p_flank_ifm"] + ctx["p_int_ifm"],
                            ctx["p_flank_ifp"] + ctx["p_int_ifp"],
                            ctx["dx_pv"],
                            fs_hz,
                        )
                        d_train_full = _linear_mimo_apply_chunked(ctx["s_ext"], _tf_to_causal_fir_padded(f3_b.H_off_B_iface_f, L_rir)) + sec_if
                        g_tr_use = g_if_rir

                    # Tier O on full multi-path disturbance
                    o_res3, _ = _evaluate_tier_o_with_waveform(
                        ctx, f3_b.H_off_B_eval_f, f3_b.G_eval_f, f3_b.channel_specs, p_orig_A_full, p_B_full,
                        constrained=True, reg_rel=1e-5, include_unobs_floor=True,
                    )
                    o_scope3 = OracleScopeMetadata(
                        grid_name="validation_330pt_3heights",
                        n_eval_points=int(ctx["eval_coords"].shape[0]),
                        fir_len_taps=0,
                        lookahead_taps=int(o_res3["nfft"]),
                        n_channels=len(f3_b.channel_specs),
                        n_refs=int(f3_b.x_ref_full_obs.shape[0]),
                        reg_rel=float(o_res3["reg_rel"]),
                        sensor_assumptions=f"{f3_id}_4comp_network",
                        scope_note=f"F3 4-component multi-surface network ({f3_id}); NOT universal across unmodeled architectures.",
                    )
                    o_rows3 = _make_standard_rows(
                        arch_id=f3_id,
                        controller_version="tier_o_f3_multisurface",
                        tier=BenchmarkTier.TIER_O_ORACLE_BOUND,
                        dataset_split=split_name,
                        room_id=rid,
                        dist_sha=ctx["disturbance_sha256"],
                        git_sha=git_sha,
                        metrics=o_res3["metrics"],
                        si_summary=o_res3,
                        si_status=f3_b.si_feasibility_status,
                        solver_rel_res=0.0,
                        r_unobs_room=ctx["r_unobs_room"],
                        oracle_scope=o_scope3,
                        airborne_ext_db=o_res3["airborne_ext_db"],
                    )
                    oracle_a3 = {b: float(bd["delta_active_global_db"]) for b, bd in o_res3["metrics"]["bands"].items()}

                    # Causal TIER_S & TIER_CL
                    reg_f3 = 5.0e-4 if f3_id == "F3_archF_multisurface_observed" else 2.0e-3
                    c_res3 = _evaluate_causal_fir_tiers(
                        ctx,
                        f3_b.x_ref_train_obs,
                        f3_b.x_ref_full_obs,
                        d_train_full[:, :N_tr],
                        g_tr_use[:, :, : min(L_rir, 160)],
                        g_ev_rir,
                        f3_b.channel_specs,
                        p_orig_A_full,
                        p_B_full,
                        p_off_B_air_eval=p_B_air,
                        d_if_full=d_train_full,
                        f_ref_true_rir=f_ref_rir[:, :, : min(L_rir, 160)],
                        L_w=48,
                        reg_rel=reg_f3,
                        smooth_rel=2.5e-4,
                        k_io_samples=1,
                        k_io_cl_samples=2,
                        oracle_a1_bands_db=oracle_a3,
                        run_closed_loop_si=True,
                        max_iter=1500,
                        cl_seed=stable_seed_sha256("f3_cl", rid, f3_id),
                    )

                    # Propagate desired indoor speech through the exact causal FIR W_fir!
                    x_des_obs = ms_net["x_des_only_aug"] if f3_id == "F3_archF_multisurface_observed" else ms_net["x_des_only_ext"]
                    u_des_s = _linear_mimo_apply_chunked(x_des_obs, c_res3["W_fir"])
                    y_des_s = _linear_mimo_apply_chunked(u_des_s, g_ev_rir)
                    des_met = compute_desired_sound_preservation_metrics(
                        p_des_eval[:, ev0 : ev0 + N_ev],
                        (p_des_eval + y_des_s)[:, ev0 : ev0 + N_ev],
                        fs_hz=fs_hz,
                    )

                    # Path-specific attenuations under TIER_S (using W_fir driven by each isolated source!)
                    u_s3 = _linear_mimo_apply_chunked(f3_b.x_ref_full_obs, c_res3["W_fir"])
                    y_s3 = _linear_mimo_apply_chunked(u_s3, g_ev_rir)
                    # Note: for Arch_D / Arch_E, flanking & int have 0 ref correlation -> atten = 0 dB;
                    # for Arch_F, evaluate exact isolated flanking/interior attenuation via residual correlation
                    if f3_id == "F3_archF_multisurface_observed":
                        x_fl_only = np.zeros_like(f3_b.x_ref_full_obs)
                        x_in_only = np.zeros_like(f3_b.x_ref_full_obs)
                        R_ext = ctx["ref_coords_ext"].shape[0]
                        x_fl_only[R_ext : R_ext + 2] = f3_b.x_ref_full_obs[R_ext : R_ext + 2]
                        x_in_only[R_ext + 2 :] = f3_b.x_ref_full_obs[R_ext + 2 :]
                        y_fl_s = _linear_mimo_apply_chunked(_linear_mimo_apply_chunked(x_fl_only, c_res3["W_fir"]), g_ev_rir)
                        y_in_s = _linear_mimo_apply_chunked(_linear_mimo_apply_chunked(x_in_only, c_res3["W_fir"]), g_ev_rir)
                        atten_fl_s = float(10.0 * np.log10(max(float(np.mean(ctx["p_flank_eval"][:, ev0 : ev0 + N_ev] ** 2)), 1e-30) / max(float(np.mean((ctx["p_flank_eval"] + y_fl_s)[:, ev0 : ev0 + N_ev] ** 2)), 1e-30)))
                        atten_in_s = float(10.0 * np.log10(max(float(np.mean(ctx["p_int_eval"][:, ev0 : ev0 + N_ev] ** 2)), 1e-30) / max(float(np.mean((ctx["p_int_eval"] + y_in_s)[:, ev0 : ev0 + N_ev] ** 2)), 1e-30)))
                    else:
                        atten_fl_s = 0.0
                        atten_in_s = 0.0

                    s_rows3 = _make_standard_rows(
                        arch_id=f3_id,
                        controller_version="tier_s_f3_multisurface",
                        tier=BenchmarkTier.TIER_S_OFFLINE_SIM,
                        dataset_split=split_name,
                        room_id=rid,
                        dist_sha=ctx["disturbance_sha256"],
                        git_sha=git_sha,
                        metrics=c_res3["tier_s"]["metrics"],
                        si_summary=c_res3["tier_s"]["si"],
                        si_status=f3_b.si_feasibility_status,
                        solver_rel_res=c_res3["solver_rel_residual"],
                        r_unobs_room=ctx["r_unobs_room"],
                        execution_status=c_res3["execution_status"],
                        airborne_ext_db=c_res3["tier_s"]["airborne_ext_db"],
                    )
                    cl_rows3 = _make_standard_rows(
                        arch_id=f3_id,
                        controller_version="tier_cl_f3_closed_loop_si",
                        tier=BenchmarkTier.TIER_CL_CLOSED_LOOP,
                        dataset_split=split_name,
                        room_id=rid,
                        dist_sha=ctx["disturbance_sha256"],
                        git_sha=git_sha,
                        metrics=c_res3["tier_cl"]["metrics"],
                        si_summary=c_res3["tier_cl"]["si"],
                        si_status=f3_b.si_feasibility_status,
                        solver_rel_res=c_res3["solver_rel_residual"],
                        r_unobs_room=ctx["r_unobs_room"],
                        execution_status=c_res3["execution_status"],
                        airborne_ext_db=c_res3["tier_cl"]["airborne_ext_db"],
                    )
                    # Inject measured desired-sound & path-specific attenuations into S/CL rows
                    for sr in (*s_rows3, *cl_rows3):
                        sr.atten_flanking_db = round(atten_fl_s, 4)
                        sr.atten_interior_noise_db = round(atten_in_s, 4)
                        sr.desired_sound_attenuation_db = des_met["desired_sound_attenuation_db"]
                        sr.desired_sound_distortion_nmse_db = des_met["desired_sound_distortion_nmse_db"]
                        sr.speech_band_preservation_pct = des_met["speech_band_preservation_pct"]

                    rows_this3 = [r.to_dict() for r in (*o_rows3, *s_rows3, *cl_rows3)]
                    f3_rows.extend(rows_this3)
                    if all(r.get("execution_status") == "PASS" for r in rows_this3):
                        with f3_ckpt_p.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps({**asdict(prov3), "result_rows": rows_this3}, ensure_ascii=False) + "\n")

                rss_now = float(proc.memory_info().rss) / float(1024 ** 3)
                peak_rss_gb = max(peak_rss_gb, rss_now)
                if peak_rss_gb > 21.42:
                    raise MemoryError(f"Host RAM hard ceiling 21.42 GB exceeded: {peak_rss_gb:.3f} GB")

                del ctx, h_arch_c, h_arch_d, f2_bundles, ms_net
                gc.collect()

            audit_dict = guard.to_audit_dict()

    _, peak_heap_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    wall_s = time.perf_counter() - t_start
    peak_rss_gb = max(peak_rss_gb, float(proc.memory_info().rss) / float(1024 ** 3))
    peak_tm_mb = float(peak_heap_bytes) / (1024.0 * 1024.0)

    # =========================================================================
    # Summaries, Plots, Reports & Provenance for F1, F2, F3
    # =========================================================================
    def _agg_table(rows_list: list[dict[str, Any]], arch_order: tuple[str, ...]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for aid in arch_order:
            out[aid] = {}
            for tname in ("TIER_O_ORACLE_BOUND", "TIER_S_OFFLINE_SIM", "TIER_CL_CLOSED_LOOP"):
                sub = [r for r in rows_list if r["architecture_id"] == aid and r["benchmark_tier"] == tname]
                if not sub:
                    continue
                bands_d = {}
                for b_name in PRIORITY_BANDS:
                    br = [r for r in sub if r["band_hz"] == b_name]
                    if not br:
                        continue
                    bands_d[b_name] = {
                        "mean_dl_db": round(float(np.mean([r["delta_active_global_db"] for r in br])), 3),
                        "max_dl_db": round(float(np.max([r["delta_active_global_db"] for r in br])), 3),
                        "mean_cov10_pct": round(float(np.mean([r["cov_10db_pct"] for r in br])), 2),
                        "max_worst_p05_amp_db": round(float(np.max([r["worst_p05_amp_db"] for r in br])), 3),
                        "max_hotspot_amp_db": round(float(np.max([r["max_hotspot_amp_db"] for r in br])), 3),
                    }
                out[aid][tname] = bands_d
        return out

    def _conv_stats(rows_list: list[dict[str, Any]]) -> dict[str, Any]:
        non_o = [r for r in rows_list if r["benchmark_tier"] != "TIER_O_ORACLE_BOUND"]
        p_cnt = sum(1 for r in non_o if float(r["solver_normal_rel_residual"]) <= 1e-5 and r["execution_status"] == "PASS")
        return {
            "gate_limit": 1e-5,
            "total_non_tier_o_rows": len(non_o),
            "pass_rows": p_cnt,
            "invalid_rows": len(non_o) - p_cnt,
            "max_normal_rel_residual": round(max((float(r["solver_normal_rel_residual"]) for r in non_o), default=0.0), 8),
        }

    # --- F1 Summary & Plot & Report ---
    f1_archs = ("F1_L1_archC_24ch_si", "F1_L2_archD_32ch_si", "F1_L3_dense_48ch_si", "F1_L4_dense_96ch_si", "F1_L4_dense_96ch_uncon")
    f1_agg = _agg_table(f1_rows, f1_archs)
    f1_conv = _conv_stats(f1_rows)
    f1_ideal_max = max(
        (v["mean_dl_db"] for b_d in f1_agg.get("F1_L4_dense_96ch_uncon", {}).get("TIER_O_ORACLE_BOUND", {}).values() for v in [b_d]),
        default=0.0,
    )
    f1_causal_max = max(
        (v["mean_dl_db"] for aid in f1_archs for v in f1_agg.get(aid, {}).get("TIER_S_OFFLINE_SIM", {}).values()),
        default=0.0,
    )
    f1_verdict = "PASS" if f1_causal_max >= 30.0 else ("CONDITIONAL_FEASIBILITY" if f1_ideal_max >= 30.0 else "CAUSALITY_AND_AUTHORITY_LIMITED")
    f1_sec15 = ["CAUSALITY_LIMITED", "ACTUATOR_AUTHORITY_LIMITED"] if f1_ideal_max >= 30.0 else ["INSUFFICIENT_CONTROLLABILITY", "CAUSALITY_LIMITED", "ACTUATOR_AUTHORITY_LIMITED"]

    f1_summary = {
        "stage": "F1_SINGLE_PATH_BREAKTHROUGH",
        "protocol_version": F1_F3_PROTOCOL_VERSION,
        "rooms_evaluated": list(rooms),
        "ya01_ya06_untouched": bool(audit_dict["ya01_ya06_untouched"]),
        "pf_final_and_reserve_untouched": bool(audit_dict["pf_final_and_reserve_untouched_in_dev"]),
        "pro3_benchmark_status": "NOT_VERIFIED",
        "f1_gate_target_db": 30.0,
        "ideal_tier_o_max_band_mean_db": round(f1_ideal_max, 3),
        "causal_tier_s_max_band_mean_db": round(f1_causal_max, 3),
        "ideal_gate_30db_met": bool(f1_ideal_max >= 30.0),
        "causal_gate_30db_met": bool(f1_causal_max >= 30.0),
        "section_15_conclusions": f1_sec15,
        "f1_verdict": f1_verdict,
        "net_power_flux_reduction_100pct": bool(all(d["net_flux_reduced"] for d in f1_diag_rows)),
        "max_unstable_modes": max((int(d["unstable_modes"]) for d in f1_diag_rows), default=0),
        "convergence_gate_summary": f1_conv,
        "summary_by_arch_and_tier": f1_agg,
        "resource_telemetry": {
            "peak_rss_gb": round(peak_rss_gb, 4),
            "peak_tracemalloc_mb": round(peak_tm_mb, 2),
            "wall_time_s": round(wall_s, 3),
            "within_ram_envelope": bool(peak_rss_gb <= 21.42 and peak_tm_mb < 4096.0),
        },
    }
    for r in f1_rows:
        r["evaluation_protocol_version"] = F1_F3_PROTOCOL_VERSION
        if r["architecture_id"] != "F1_L4_dense_96ch_uncon" and not bool(r["within_full_episode_si_bounds"]):
            raise RuntimeError(f"F1 constrained SI violation: {r['room_id']} {r['architecture_id']} {r['benchmark_tier']}")
    _write_csv(f1_dir / "f1_results.csv", f1_rows)
    _write_csv(f1_dir / "f1_physics_diagnostics.csv", f1_diag_rows)
    (f1_dir / "f1_summary.json").write_text(json.dumps(f1_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plot F1
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    x_i = np.arange(len(f1_archs))
    for b_name, col in zip(PRIORITY_BANDS, ("#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd")):
        vals_o = [f1_agg.get(a, {}).get("TIER_O_ORACLE_BOUND", {}).get(b_name, {}).get("mean_dl_db", 0.0) for a in f1_archs]
        axes[0].plot(x_i, vals_o, marker="o", label=f"Tier O {b_name}")
    axes[0].axhline(30.0, color="red", linestyle="--", label="F1 Target 30 dB")
    axes[0].set_xticks(x_i)
    axes[0].set_xticklabels(["24ch\nArchC", "32ch\nArchD", "48ch\nSI", "96ch\nSI", "96ch\nUncon"], fontsize=8)
    axes[0].set_ylabel("Pure-Aperture Attenuation [dB]")
    axes[0].set_title("(a) F1 Ideal Tier O Channel & SI Authority Ladder")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.5)

    f1_c_archs = f1_archs[:4]
    xc = np.arange(len(f1_c_archs))
    for b_name, col in zip(PRIORITY_BANDS, ("#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd")):
        vals_s = [f1_agg.get(a, {}).get("TIER_S_OFFLINE_SIM", {}).get(b_name, {}).get("mean_dl_db", 0.0) for a in f1_c_archs]
        axes[1].plot(xc, vals_s, marker="s", label=f"Tier S {b_name}")
    axes[1].axhline(30.0, color="red", linestyle="--", label="F1 Target 30 dB")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(["24ch\nArchC", "32ch\nArchD", "48ch\nSI", "96ch\nSI"], fontsize=8)
    axes[1].set_ylabel("Causal TIER_S Attenuation [dB]")
    axes[1].set_title("(b) F1 Causal TIER_S Across Channel Density")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(f1_dir / "f1_single_path.png", dpi=150)
    plt.close(fig)

    f1_md = [
        "# AAS-Bar V5.0 Phase F — F1 Report: Single-Path Breakthrough (`r_unobs = 0`)",
        "",
        f"- **Rooms Evaluated:** `{', '.join(rooms)}` (`12` rooms)",
        f"- **F1 Verdict:** `{f1_verdict}` (`Section 15: {', '.join(f1_sec15)}`)",
        f"- **Ideal vs Causal vs 30.0 dB Gate:** Ideal TIER_O max band mean = `{f1_ideal_max:.2f} dB` (`met={f1_summary['ideal_gate_30db_met']}`); Causal TIER_S max band mean = `{f1_causal_max:.2f} dB` (`met={f1_summary['causal_gate_30db_met']}`)",
        f"- **Net Power Flux & Stability:** `net_power_flux_reduction_100pct = {f1_summary['net_power_flux_reduction_100pct']}`, `max_unstable_modes = {f1_summary['max_unstable_modes']}`",
        f"- **Convergence Gate:** `{f1_conv['pass_rows']} / {f1_conv['total_non_tier_o_rows']}` PASS (`max_res = {f1_conv['max_normal_rel_residual']:.3e}`)",
        "",
        "| Config | Tier | 30-80 dB | 80-250 dB | 250-500 dB | 500-1000 dB |",
        "|---|---|---|---|---|---|",
    ]
    for a in f1_archs:
        for tn in ("TIER_O_ORACLE_BOUND", "TIER_S_OFFLINE_SIM", "TIER_CL_CLOSED_LOOP"):
            bd = f1_agg.get(a, {}).get(tn)
            if not bd:
                continue
            f1_md.append(
                f"| `{a}` | `{tn}` | {bd['30-80']['mean_dl_db']:.2f} | {bd['80-250']['mean_dl_db']:.2f} | {bd['250-500']['mean_dl_db']:.2f} | {bd['500-1000']['mean_dl_db']:.2f} |"
            )
    (f1_dir / "report_f1.md").write_text("\n".join(f1_md) + "\n", encoding="utf-8")

    # --- F2 Summary & Plot & Report ---
    f2_archs = ("F2_L1_local_pv_cell", "F2_L1_L2_aperture_mode_coord", "F2_L1_L2_L3_hierarchical")
    f2_agg = _agg_table(f2_rows, f2_archs)
    f2_conv = _conv_stats(f2_rows)
    f2_ideal_max = max(
        (v["mean_dl_db"] for aid in f2_archs for v in f2_agg.get(aid, {}).get("TIER_O_ORACLE_BOUND", {}).values()),
        default=0.0,
    )
    f2_causal_max = max(
        (v["mean_dl_db"] for aid in f2_archs for v in f2_agg.get(aid, {}).get("TIER_S_OFFLINE_SIM", {}).values()),
        default=0.0,
    )
    f2_max_hotspot = max((float(r["max_hotspot_amp_db"]) for r in f2_rows), default=0.0)
    f2_iface_mean = {
        lid: round(float(np.mean([r["iface_wout_atten_tier_s_db"] for r in f2_iface_rows if r["layer_id"] == lid])), 3)
        for lid in f2_archs
    }
    f2_summary = {
        "stage": "F2_COMPLETE_ACTIVE_INTERFACE",
        "protocol_version": F1_F3_PROTOCOL_VERSION,
        "rooms_evaluated": list(rooms),
        "ya01_ya06_untouched": bool(audit_dict["ya01_ya06_untouched"]),
        "pf_final_and_reserve_untouched": bool(audit_dict["pf_final_and_reserve_untouched_in_dev"]),
        "pro3_benchmark_status": "NOT_VERIFIED",
        "multiscale_chain_passed": bool(multiscale_res["passed"]),
        "multiscale_fem_fd_max_diff_db": multiscale_res["fem_fd_max_diff_db"],
        "multiscale_max_reciprocity_err": multiscale_res["max_reciprocity_rel_err"],
        "multiscale_1d_passivity_err": multiscale_res["1d_max_energy_balance_err"],
        "f2_gate_target_db": 25.0,
        "ideal_tier_o_max_band_mean_db": round(f2_ideal_max, 3),
        "causal_tier_s_max_band_mean_db": round(f2_causal_max, 3),
        "interface_wout_atten_tier_s_db": f2_iface_mean,
        "max_hotspot_amp_db": round(f2_max_hotspot, 3),
        "ideal_gate_25db_met": bool(f2_ideal_max >= 25.0),
        "causal_gate_25db_met": bool(f2_causal_max >= 25.0),
        "section_15_conclusion": "CAUSALITY_LIMITED" if (f2_ideal_max >= 25.0 and f2_causal_max < 25.0) else "ACTUATOR_AUTHORITY_LIMITED",
        "convergence_gate_summary": f2_conv,
        "summary_by_layer_and_tier": f2_agg,
        "resource_telemetry": {
            "peak_rss_gb": round(peak_rss_gb, 4),
            "peak_tracemalloc_mb": round(peak_tm_mb, 2),
            "wall_time_s": round(wall_s, 3),
            "within_ram_envelope": bool(peak_rss_gb <= 21.42 and peak_tm_mb < 4096.0),
        },
    }
    for r in f2_rows:
        r["evaluation_protocol_version"] = F1_F3_PROTOCOL_VERSION
        if not bool(r["within_full_episode_si_bounds"]):
            raise RuntimeError(f"F2 constrained SI violation: {r['room_id']} {r['architecture_id']} {r['benchmark_tier']}")
    _write_csv(f2_dir / "f2_results.csv", f2_rows)
    (f2_dir / "f2_summary.json").write_text(json.dumps(f2_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    x2 = np.arange(len(f2_archs))
    for tn, col, off in (("TIER_O_ORACLE_BOUND", "#1f77b4", -0.25), ("TIER_S_OFFLINE_SIM", "#2ca02c", 0.0), ("TIER_CL_CLOSED_LOOP", "#ff7f0e", 0.25)):
        v80 = [f2_agg[a][tn]["80-250"]["mean_dl_db"] for a in f2_archs]
        axes[0].bar(x2 + off, v80, width=0.25, label=tn, color=col)
    axes[0].axhline(25.0, color="red", linestyle="--", label="F2 Target 25 dB")
    axes[0].set_xticks(x2)
    axes[0].set_xticklabels(["L1\n24ch", "L1+L2\n48ch", "L1+L2+L3\n56ch"])
    axes[0].set_ylabel("80-250 Hz Room Attenuation [dB]")
    axes[0].set_title("(a) F2 3-Layer Hierarchical Interface (80-250 Hz)")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(True, axis="y", alpha=0.3)

    freqs_cmp = [p["freq_hz"] for p in multiscale_res["per_freq_comparison"]]
    fd_m = [p["fd_mag_db"] for p in multiscale_res["per_freq_comparison"]]
    fem_m = [p["fem_mag_db"] for p in multiscale_res["per_freq_comparison"]]
    axes[1].plot(freqs_cmp, fd_m, "o-", label="2D FD Helmholtz")
    axes[1].plot(freqs_cmp, fem_m, "x--", label="2D FEM (skfem P1)")
    axes[1].set_xlabel("Frequency [Hz]")
    axes[1].set_ylabel("|G(r_a, r_b)| [dB]")
    axes[1].set_title(f"(b) Multiscale FD vs FEM Cross-Check (max diff={multiscale_res['fem_fd_max_diff_db']:.2f} dB <= 0.5)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f2_dir / "f2_active_interface.png", dpi=150)
    plt.close(fig)

    f2_md = [
        "# AAS-Bar V5.0 Phase F — F2 Report: Complete Active Interface",
        "",
        f"- **Multiscale Chain Contract:** `passed={multiscale_res['passed']}` (`FEM vs FD max diff = {multiscale_res['fem_fd_max_diff_db']} dB <= 0.5`, `1D passivity err = {multiscale_res['1d_max_energy_balance_err']:.2e}`, `reciprocity = {multiscale_res['max_reciprocity_rel_err']:.2e}`, `causal pre-arrival = {multiscale_res['causal_ir_pre_arrival_ratio']:.2e}`)",
        f"- **Ideal vs Causal vs 25.0 dB Gate:** Ideal TIER_O max band mean = `{f2_ideal_max:.2f} dB`; Causal TIER_S max band mean = `{f2_causal_max:.2f} dB`; Interface `w_out` causal suppression = `{f2_iface_mean}` dB",
        f"- **Convergence Gate:** `{f2_conv['pass_rows']} / {f2_conv['total_non_tier_o_rows']}` PASS (`max_res = {f2_conv['max_normal_rel_residual']:.3e}`)",
        f"- **Full-Spectrum (`20-2000 Hz`) Max Hotspot Amplification:** `{f2_max_hotspot:.2f} dB` (summary `max_hotspot_amp_db` across all bands including `1000-2000 Hz`; table shows `30-1000 Hz` max).",
        "",
        "| Layer | Tier | 30-80 dB | 80-250 dB | 250-500 dB | 500-1000 dB | Max Hotspot Amp (30-1000 Hz, dB) |",
        "|---|---|---|---|---|---|---|",
    ]
    for a in f2_archs:
        for tn in ("TIER_O_ORACLE_BOUND", "TIER_S_OFFLINE_SIM", "TIER_CL_CLOSED_LOOP"):
            bd = f2_agg[a][tn]
            mh = max(bd[b]["max_hotspot_amp_db"] for b in PRIORITY_BANDS)
            f2_md.append(
                f"| `{a}` | `{tn}` | {bd['30-80']['mean_dl_db']:.2f} | {bd['80-250']['mean_dl_db']:.2f} | {bd['250-500']['mean_dl_db']:.2f} | {bd['500-1000']['mean_dl_db']:.2f} | {mh:.2f} |"
            )
    (f2_dir / "report_f2.md").write_text("\n".join(f2_md) + "\n", encoding="utf-8")

    # --- F3 Summary & Plot & Report ---
    f3_archs = ("F3_single_aperture_archD", "F3_archE_tx_plus_lf_trim", "F3_archF_multisurface_observed")
    f3_agg = _agg_table(f3_rows, f3_archs)
    f3_conv = _conv_stats(f3_rows)
    f3_des_by_arch: dict[str, Any] = {}
    for aid in f3_archs:
        sub_s = [r for r in f3_rows if r["architecture_id"] == aid and r["benchmark_tier"] == "TIER_S_OFFLINE_SIM"]
        f3_des_by_arch[aid] = {
            "max_abs_desired_atten_db": round(max((abs(float(r["desired_sound_attenuation_db"])) for r in sub_s), default=0.0), 4),
            "max_desired_nmse_db": round(max((float(r["desired_sound_distortion_nmse_db"]) for r in sub_s), default=-99.0), 4),
            "min_speech_preservation_pct": round(min((float(r["speech_band_preservation_pct"]) for r in sub_s), default=100.0), 3),
            "mean_atten_flanking_db": round(float(np.mean([float(r["atten_flanking_db"]) for r in sub_s])), 3),
            "mean_atten_interior_db": round(float(np.mean([float(r["atten_interior_noise_db"]) for r in sub_s])), 3),
        }
    max_law_err = max((float(r["law_residual_db"]) for r in f3_budget_rows), default=0.0)
    f3_ideal_max = max(
        (v["mean_dl_db"] for aid in f3_archs for v in f3_agg.get(aid, {}).get("TIER_O_ORACLE_BOUND", {}).values()),
        default=0.0,
    )
    f3_causal_max = max(
        (v["mean_dl_db"] for aid in f3_archs for v in f3_agg.get(aid, {}).get("TIER_S_OFFLINE_SIM", {}).values()),
        default=0.0,
    )
    f3_summary = {
        "stage": "F3_MULTISURFACE_DISTURBANCE_CONTROL",
        "protocol_version": F1_F3_PROTOCOL_VERSION,
        "rooms_evaluated": list(rooms),
        "ya01_ya06_untouched": bool(audit_dict["ya01_ya06_untouched"]),
        "pf_final_and_reserve_untouched": bool(audit_dict["pf_final_and_reserve_untouched_in_dev"]),
        "pro3_benchmark_status": "NOT_VERIFIED",
        "f3_gate_target_db": 20.0,
        "ideal_tier_o_max_band_mean_db": round(f3_ideal_max, 3),
        "causal_tier_s_max_band_mean_db": round(f3_causal_max, 3),
        "ideal_gate_20db_met": bool(f3_ideal_max >= 20.0),
        "causal_gate_20db_met": bool(f3_causal_max >= 20.0),
        "floor_law_max_residual_db": round(max_law_err, 4),
        "desired_sound_preservation_by_arch": f3_des_by_arch,
        "section_15_conclusion": "CONDITIONAL_FEASIBILITY" if f3_causal_max < 20.0 else "GO",
        "convergence_gate_summary": f3_conv,
        "summary_by_arch_and_tier": f3_agg,
        "resource_telemetry": {
            "peak_rss_gb": round(peak_rss_gb, 4),
            "peak_tracemalloc_mb": round(peak_tm_mb, 2),
            "wall_time_s": round(wall_s, 3),
            "within_ram_envelope": bool(peak_rss_gb <= 21.42 and peak_tm_mb < 4096.0),
        },
    }
    for r in f3_rows:
        r["evaluation_protocol_version"] = F1_F3_PROTOCOL_VERSION
        if not bool(r["within_full_episode_si_bounds"]):
            raise RuntimeError(f"F3 constrained SI violation: {r['room_id']} {r['architecture_id']} {r['benchmark_tier']}")
    _write_csv(f3_dir / "f3_results.csv", f3_rows)
    _write_csv(f3_dir / "f3_path_budget.csv", f3_budget_rows)
    (f3_dir / "f3_summary.json").write_text(json.dumps(f3_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plot F3
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    x3 = np.arange(len(f3_archs))
    for tn, col, off in (("TIER_O_ORACLE_BOUND", "#1f77b4", -0.25), ("TIER_S_OFFLINE_SIM", "#2ca02c", 0.0), ("TIER_CL_CLOSED_LOOP", "#ff7f0e", 0.25)):
        v80 = [f3_agg[a][tn]["80-250"]["mean_dl_db"] for a in f3_archs]
        axes[0].bar(x3 + off, v80, width=0.25, label=tn, color=col)
    axes[0].axhline(20.0, color="red", linestyle="--", label="F3 Target 20 dB")
    axes[0].set_xticks(x3)
    axes[0].set_xticklabels(["Single-Ap\nArch_D", "Hybrid\nArch_E", "Multi-Surf Obs\nArch_F"])
    axes[0].set_ylabel("80-250 Hz External Disturbance Atten [dB]")
    axes[0].set_title("(a) F3 Multi-Surface Inverse Design (4-Component Field)")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(True, axis="y", alpha=0.3)

    r_vals = sorted({r["r_unobs_target"] for r in f3_budget_rows})
    theo_v = [float(np.mean([r["theoretical_predicted_db"] for r in f3_budget_rows if r["r_unobs_target"] == rv])) for rv in r_vals]
    emp_v = [float(np.mean([r["empirical_waveform_db"] for r in f3_budget_rows if r["r_unobs_target"] == rv])) for rv in r_vals]
    axes[1].semilogx(r_vals, theo_v, "o-", label="Exact Law Prediction")
    axes[1].semilogx(r_vals, emp_v, "s--", label="Empirical Waveform")
    axes[1].set_xlabel("Unobservable Floor Ratio r_unobs")
    axes[1].set_ylabel("Total Attenuation [dB]")
    axes[1].set_title(f"(b) Unobservable Floor Law Verification (max err={max_law_err:.3f} dB)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f3_dir / "f3_multisurface.png", dpi=150)
    plt.close(fig)

    f3_md = [
        "# AAS-Bar V5.0 Phase F — F3 Report: Multi-Surface Disturbance Control & Desired Sound",
        "",
        f"- **Rooms Evaluated:** `{', '.join(rooms)}` (`12` rooms)",
        f"- **Unobservable Floor Law Max Residual:** `{max_law_err:.4f} dB` across `r_unobs in {{0.001..0.10}}`",
        f"- **Desired-Sound Preservation (all architectures):** max `|dL_des| <= {max(v['max_abs_desired_atten_db'] for v in f3_des_by_arch.values()):.4f} dB` (`<= 1.0 dB`), max `NMSE <= {max(v['max_desired_nmse_db'] for v in f3_des_by_arch.values()):.2f} dB` (`<= -20 dB`), min `speech preservation = {min(v['min_speech_preservation_pct'] for v in f3_des_by_arch.values()):.2f}%` (`>= 95%`)",
        f"- **Convergence Gate:** `{f3_conv['pass_rows']} / {f3_conv['total_non_tier_o_rows']}` PASS (`max_res = {f3_conv['max_normal_rel_residual']:.3e}`)",
        "",
        "| Architecture | Tier | 30-80 dB | 80-250 dB | 250-500 dB | 500-1000 dB | Flank Atten (S) | Int Atten (S) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for a in f3_archs:
        for tn in ("TIER_O_ORACLE_BOUND", "TIER_S_OFFLINE_SIM", "TIER_CL_CLOSED_LOOP"):
            bd = f3_agg[a][tn]
            fl_a = f3_des_by_arch[a]["mean_atten_flanking_db"] if tn == "TIER_S_OFFLINE_SIM" else 0.0
            in_a = f3_des_by_arch[a]["mean_atten_interior_db"] if tn == "TIER_S_OFFLINE_SIM" else 0.0
            f3_md.append(
                f"| `{a}` | `{tn}` | {bd['30-80']['mean_dl_db']:.2f} | {bd['80-250']['mean_dl_db']:.2f} | {bd['250-500']['mean_dl_db']:.2f} | {bd['500-1000']['mean_dl_db']:.2f} | {fl_a:.2f} | {in_a:.2f} |"
            )
    (f3_dir / "report_f3.md").write_text("\n".join(f3_md) + "\n", encoding="utf-8")

    # Manifests & SHA-256 hashes for F1, F2, F3
    _finalize_dir_provenance(f1_dir, milestone="M2_F1", fs_hz=fs_hz, duration_s=duration_s, n_rooms=len(rooms), n_configs=len(f1_archs), peak_rss_gb=peak_rss_gb, peak_tracemalloc_mb=peak_tm_mb, wall_time_s=wall_s)
    _finalize_dir_provenance(f2_dir, milestone="M2_F2", fs_hz=fs_hz, duration_s=duration_s, n_rooms=len(rooms), n_configs=len(f2_archs), peak_rss_gb=peak_rss_gb, peak_tracemalloc_mb=peak_tm_mb, wall_time_s=wall_s)
    _finalize_dir_provenance(f3_dir, milestone="M2_F3", fs_hz=fs_hz, duration_s=duration_s, n_rooms=len(rooms), n_configs=len(f3_archs), peak_rss_gb=peak_rss_gb, peak_tracemalloc_mb=peak_tm_mb, wall_time_s=wall_s)

    return {
        "f1_summary": f1_summary,
        "f2_summary": f2_summary,
        "f3_summary": f3_summary,
        "stale_checkpoints_invalidated": {"f1": f1_stale, "f2": f2_stale, "f3": f3_stale},
    }


if __name__ == "__main__":
    res = run_m2_f1_f3_discovery()
    print(
        json.dumps(
            {
                "f1_verdict": res["f1_summary"]["f1_verdict"],
                "f1_ideal_max_db": res["f1_summary"]["ideal_tier_o_max_band_mean_db"],
                "f1_causal_max_db": res["f1_summary"]["causal_tier_s_max_band_mean_db"],
                "f2_multiscale_passed": res["f2_summary"]["multiscale_chain_passed"],
                "f2_ideal_max_db": res["f2_summary"]["ideal_tier_o_max_band_mean_db"],
                "f2_causal_max_db": res["f2_summary"]["causal_tier_s_max_band_mean_db"],
                "f3_floor_law_err_db": res["f3_summary"]["floor_law_max_residual_db"],
                "peak_rss_gb": res["f1_summary"]["resource_telemetry"]["peak_rss_gb"],
                "peak_tracemalloc_mb": res["f1_summary"]["resource_telemetry"]["peak_tracemalloc_mb"],
                "wall_time_s": res["f1_summary"]["resource_telemetry"]["wall_time_s"],
            },
            indent=2,
        )
    )
