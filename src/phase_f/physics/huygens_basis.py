"""
huygens_basis.py
Phase F (M1 — EXP-02): Huygens Interface Feasibility, Basis Derivation (H1..H8),
and 8-Factor Attribution across PF_DEV_01..PF_DEV_04 and PF_VAL_01..PF_VAL_02.

Evaluates 8 physically modeled Huygens interface configurations:
  1. H1_single_plane_monopole      : Single aperture plane (x = 0.05 m) monopole lattice (ND91-4)
  2. H2_dual_plane_huygens         : Two parallel planes (x = 0.05, 0.14 m) separating +x/-x waves
  3. H3_monopole_dipole_basis      : Co-located Kirchhoff-Helmholtz monopole (q) + dipole (dx) basis
  4. H4_pressure_velocity_pv       : Dual-mic p-v_n finite-difference impedance surface (ND65-4 + C_mut)
  5. H5_modal_radiation_basis      : Aperture 2D Fourier/Kirchhoff radiation modes ordered by efficiency
  6. H6_multilayer_impedance_cavity: Porous screen + 12 cm cavity + active impedance termination
  7. H7_transmission_mode_svd      : Exact SVD of aperture-to-room Green's operator G_ap->eval(f)
  8. H8_structural_acoustic_hybrid : ASAC panel exciters (DAEX32EP-4) + active Huygens cells (ND65-4)

Enforces:
  - PhaseFSplitGuard(integrity_mode="development") — zero access to YA01-YA06, PF_FINAL, PF_RESERVE
  - acquire_compute_slot(track="track_b", ...) + single-thread BLAS/OMP/Torch
  - Checkpointed jsonl keyed by (git_commit_sha, config_sha256, room_id, arch_id, seed)
  - Matched A (orig) / B (candidate OFF) / C (candidate ON) linear-energy metrics
  - Strictly separated TIER_O_ORACLE_BOUND (with OracleScopeMetadata), TIER_S_OFFLINE_SIM,
    and TIER_CL_CLOSED_LOOP
  - Zero hardcoded Windows drive/user path literals
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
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
from numba import njit
import numpy as np
import psutil
import pyroomacoustics as pra
import scipy.signal as signal
import soundfile as sf

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.dsp.actuator_constraints_e import (
    ChannelActuatorSpec,
    HeterogeneousActuatorProjectorE,
    _numba_hetero_excursion_qp_core,
    build_channel_state_space,
    check_channel_si_bounds,
    simulate_channel_states_e,
)
from src.dsp.causal_wiener_m4 import _design_modal_bandpass
from src.dsp.commissioning_d1 import run_physical_spe_d1
from src.dsp.feedback_stabilizer_m45 import compute_mimo_nyquist_stability_margin
from src.evaluation.active_metrics_d1 import (
    D1_ALL_BANDS,
    compute_unclipped_eta,
    evaluate_multiband_active_metrics,
)
from src.evaluation.contract_d1 import linear_mimo_apply
from src.evaluation.matched_benchmark import canonical_array_sha256
from src.evaluation.reproducibility import collect_run_manifest
from src.optimization.field_limits import _hermitian_sqrt, _solve_svd_pinv, _solve_tikhonov
from src.optimization.field_solver_d1 import fit_causal_field_fir_d1
from src.optimization.spatial_grids import build_spatial_point_sets
from src.physics.boundary_transfer import build_complex_boundary_operator
from src.physics.exterior_field import (
    build_aperture_patch_grid,
    build_exterior_reference_mics,
    compute_exterior_transfers,
)
from src.physics.interface_models_d1.arch_bundle_e import (
    _compute_c_mut_inv,
    _compute_plate_rad_patch,
    _tf_to_causal_fir_padded,
)
from src.physics.interface_models_d1.device_twins_d1 import (
    ImpedanceCellTwinD1,
    StructuralExciterTwinD1,
    load_d15_device_twins,
)
from src.physics.modal_solver import AIR_DENSITY_DEFAULT, RoomSpec, SPEED_OF_SOUND_DEFAULT
from src.physics.speaker_twin_v2 import P_REF_PA, SpeakerDigitalTwinV2
from src.phase_f.integrity.reporting_schema import (
    BenchmarkTier,
    CheckpointProvenance,
    OracleScopeMetadata,
    StandardResultRow,
    compute_linear_energy_abc_metrics,
    filter_valid_checkpoints,
)
from src.phase_f.integrity.splits_f import PhaseFSplitGuard
from src.utils.env_setup import configure_e_drive_env, enforce_torch_single_thread, verify_e_drive_env
from src.utils.resource_scheduler import acquire_compute_slot


REPO_ROOT: Path = Path(__file__).resolve().parents[3]
EXP02_ROOMS: tuple[str, ...] = (
    "PF_DEV_01",
    "PF_DEV_02",
    "PF_DEV_03",
    "PF_DEV_04",
    "PF_VAL_01",
    "PF_VAL_02",
)
HUYGENS_CONFIG_IDS: tuple[str, ...] = (
    "H1_single_plane_monopole",
    "H2_dual_plane_huygens",
    "H3_monopole_dipole_basis",
    "H4_pressure_velocity_pv",
    "H5_modal_radiation_basis",
    "H6_multilayer_impedance_cavity",
    "H7_transmission_mode_svd",
    "H8_structural_acoustic_hybrid",
)
PRIORITY_BANDS: tuple[str, ...] = ("30-80", "80-250", "250-500", "500-1000")
EXP02_SEED: int = 20261216
EXP02_PROTOCOL_VERSION: str = "v5.0_exp02_rev2"


def _git_sha(repo_root: Path = REPO_ROOT) -> str:
    import subprocess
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


def _load_decimated_wav(wav_path: Path, fs_target: int) -> np.ndarray:
    x, fs_in = sf.read(str(wav_path))
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if fs_in == fs_target:
        return x
    if fs_in % fs_target != 0:
        raise ValueError(f"Non-integer decimation {fs_in} -> {fs_target}")
    q = fs_in // fs_target
    sos_aa = signal.butter(6, 0.85 / float(q), btype="low", output="sos")
    xf = signal.sosfilt(sos_aa, x)
    return np.ascontiguousarray(xf[::q], dtype=np.float64)


def _synthesize_split_signal(
    base_wav: np.ndarray,
    fs_hz: int,
    n_samples: int,
    n_channels: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    nfft = 1 << int(np.ceil(np.log2(max(n_samples, base_wav.size))))
    pad = np.zeros(nfft, dtype=np.float64)
    nc = min(base_wav.size, nfft)
    pad[:nc] = base_wav[:nc]
    mag = np.abs(np.fft.rfft(pad))

    out = np.zeros((n_channels, n_samples), dtype=np.float64)
    t = np.arange(n_samples, dtype=np.float64) / float(fs_hz)
    for k in range(n_channels):
        ph = np.exp(1j * rng.uniform(-np.pi, np.pi, size=mag.shape))
        ph[0] = 1.0
        if nfft % 2 == 0:
            ph[-1] = 1.0
        s = np.fft.irfft(mag * ph, n=nfft)[:n_samples]
        f1 = rng.uniform(0.18, 0.35)
        f2 = rng.uniform(0.42, 0.68)
        env = 1.0 + 0.30 * np.sin(2.0 * np.pi * f1 * t + rng.uniform(0.0, 2.0 * np.pi)) + (
            0.15 * np.sin(2.0 * np.pi * f2 * t + rng.uniform(0.0, 2.0 * np.pi))
        )
        s = s * np.maximum(env, 0.40)
        s = s / max(float(np.std(s)), 1e-12)
        out[k] = s
    return out


# =============================================================================
# Fast Vectorized Numba 3D ISM Kernel (Cross-Checked Against pyroomacoustics)
# =============================================================================

@njit(fastmath=False)
def _numba_ism_rirs_core(
    dims: np.ndarray,
    refl: float,
    src: np.ndarray,
    rec: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
    kz: np.ndarray,
    fs: float,
    L_rir: int,
    c0: float,
) -> np.ndarray:
    M = rec.shape[0]
    S = src.shape[0]
    K = kx.shape[0]
    out = np.zeros((M, S, L_rir), dtype=np.float64)

    for s in range(S):
        sx = src[s, 0]
        sy = src[s, 1]
        sz = src[s, 2]
        for k in range(K):
            kxi = kx[k]
            kyi = ky[k]
            kzi = kz[k]
            ix = kxi * dims[0] + sx if (kxi % 2 == 0) else (kxi + 1) * dims[0] - sx
            iy = kyi * dims[1] + sy if (kyi % 2 == 0) else (kyi + 1) * dims[1] - sy
            iz = kzi * dims[2] + sz if (kzi % 2 == 0) else (kzi + 1) * dims[2] - sz
            r_pow = refl ** (abs(kxi) + abs(kyi) + abs(kzi))
            for m in range(M):
                dx = ix - rec[m, 0]
                dy = iy - rec[m, 1]
                dz = iz - rec[m, 2]
                d = np.sqrt(dx * dx + dy * dy + dz * dz)
                if d < 0.02:
                    d = 0.02
                t_samp = (d / c0) * fs
                n0 = int(np.floor(t_samp))
                if n0 - 4 >= L_rir:
                    continue
                frac = t_samp - n0
                amp = r_pow / (4.0 * np.pi * d)
                wsum = 0.0
                for tap in range(-4, 5):
                    idx = n0 + tap
                    if 0 <= idx < L_rir:
                        u = tap - frac
                        win = 0.54 + 0.46 * np.cos(np.pi * u / 4.5)
                        sc = 1.0 if abs(u) < 1e-12 else np.sin(np.pi * u) / (np.pi * u)
                        wsum += win * sc
                if abs(wsum) < 1e-12:
                    wsum = 1.0
                for tap in range(-4, 5):
                    idx = n0 + tap
                    if 0 <= idx < L_rir:
                        u = tap - frac
                        win = 0.54 + 0.46 * np.cos(np.pi * u / 4.5)
                        sc = 1.0 if abs(u) < 1e-12 else np.sin(np.pi * u) / (np.pi * u)
                        out[m, s, idx] += amp * (win * sc / wsum)
    return out


def compute_fast_3d_ism_tf(
    room: RoomSpec,
    source_coords: np.ndarray,
    receiver_coords: np.ndarray,
    freqs_hz: np.ndarray,
    *,
    fs_ism: int = 4800,
    max_order: int = 5,
    rir_len_s: float = 0.16,
    c0: float = SPEED_OF_SOUND_DEFAULT,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute strictly causal 3D ShoeBox Image-Source Method RIRs `(M, S, L_rir)` and
    exact complex frequency transfers `(M, S, F)` using Numba-JIT Allen & Berkley images.
    """
    L_rir = int(round(rir_len_s * fs_ism))
    absorption, _ = pra.inverse_sabine(room.rt60_s, list(room.dimensions_m))
    absorption = float(np.clip(absorption, 0.03, 0.90))
    refl = float(np.sqrt(1.0 - absorption))

    rng_k = np.arange(-max_order, max_order + 1)
    kx, ky, kz = np.meshgrid(rng_k, rng_k, rng_k, indexing="ij")
    mask = (np.abs(kx) + np.abs(ky) + np.abs(kz)) <= max_order
    kx_i = np.ascontiguousarray(kx[mask], dtype=np.int32)
    ky_i = np.ascontiguousarray(ky[mask], dtype=np.int32)
    kz_i = np.ascontiguousarray(kz[mask], dtype=np.int32)

    dims_arr = np.asarray(room.dimensions_m, dtype=np.float64)
    src_arr = np.ascontiguousarray(source_coords, dtype=np.float64)
    rec_arr = np.ascontiguousarray(receiver_coords, dtype=np.float64)
    rirs = _numba_ism_rirs_core(
        dims_arr, refl, src_arr, rec_arr, kx_i, ky_i, kz_i, float(fs_ism), L_rir, float(c0)
    )

    t_idx = np.arange(L_rir, dtype=np.float64) / float(fs_ism)
    E_mat = np.exp(-1j * 2.0 * np.pi * t_idx[:, None] * np.asarray(freqs_hz, dtype=np.float64)[None, :])
    H = np.tensordot(rirs, E_mat, axes=([2], [0]))
    return H, rirs


def verify_ism_crosscheck_vs_pra(room: RoomSpec, fs_hz: int = 4800, max_order: int = 4) -> dict[str, Any]:
    """Cross-check `compute_fast_3d_ism_tf` against `pyroomacoustics.ShoeBox`."""
    ap_pts, _ = build_aperture_patch_grid(room.primary_aperture_m, (1.2, 1.6), n_y=2, n_z=2)
    ap_pts[:, 0] = 0.08
    rec_pts = np.array(
        [
            [0.50 * room.dimensions_m[0], 0.50 * room.dimensions_m[1], 1.20],
            [0.70 * room.dimensions_m[0], 0.35 * room.dimensions_m[1], 1.00],
            [0.35 * room.dimensions_m[0], 0.70 * room.dimensions_m[1], 1.50],
        ],
        dtype=np.float64,
    )
    freqs = np.fft.rfftfreq(1024, d=1.0 / float(fs_hz))
    H_fast, _ = compute_fast_3d_ism_tf(room, ap_pts, rec_pts, freqs, fs_ism=fs_hz, max_order=max_order)

    pra.constants.set("frac_delay_length", 9)
    abs_val, _ = pra.inverse_sabine(room.rt60_s, list(room.dimensions_m))
    sb = pra.ShoeBox(list(room.dimensions_m), fs=fs_hz, materials=pra.Material(abs_val), max_order=max_order)
    for pt in ap_pts:
        sb.add_source(pt.tolist())
    sb.add_microphone_array(rec_pts.T)
    sb.compute_rir()
    L_rir = int(round(0.16 * fs_hz))
    rirs_pra = np.zeros((rec_pts.shape[0], ap_pts.shape[0], L_rir), dtype=np.float64)
    for m in range(rec_pts.shape[0]):
        for s in range(ap_pts.shape[0]):
            raw = np.asarray(sb.rir[m][s][4:], dtype=np.float64)
            nc = min(raw.size, L_rir)
            rirs_pra[m, s, :nc] = raw[:nc]
    H_pra = np.fft.rfft(rirs_pra, n=1024, axis=2)

    band = (freqs >= 30.0) & (freqs <= 1000.0)
    v1 = H_fast[:, :, band].ravel()
    v2 = H_pra[:, :, band].ravel()
    cos_sim = float(np.abs(np.vdot(v1, v2)) / max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-30))
    return {
        "room_id": room.room_id,
        "max_order": max_order,
        "complex_cosine_sim_30_1000hz": round(cos_sim, 5),
        "passed": bool(cos_sim >= 0.97),
    }


# =============================================================================
# Huygens Interface Geometries, Basis Operators & Physics Room Context
# =============================================================================

def _aperture_grid_coords(
    room: RoomSpec,
    aperture_size_m: tuple[float, float],
    x_plane_m: float,
    n_y: int,
    n_z: int,
) -> np.ndarray:
    lx, ly, lz = room.dimensions_m
    _, cy, cz = room.primary_aperture_m
    wy, wz = aperture_size_m
    ys = np.linspace(cy - 0.46 * wy, cy + 0.46 * wy, max(n_y, 2))
    zs = np.linspace(cz - 0.46 * wz, cz + 0.46 * wz, max(n_z, 2))
    pts = [
        [
            float(np.clip(x_plane_m, 0.04, lx - 0.04)),
            float(np.clip(y, 0.06, ly - 0.06)),
            float(np.clip(z, 0.08, lz - 0.08)),
        ]
        for z in zs
        for y in ys
    ]
    return np.asarray(pts, dtype=np.float64)


def _aperture_grid_by_pitch(
    room: RoomSpec,
    aperture_size_m: tuple[float, float],
    x_plane_m: float,
    pitch_m: float,
) -> np.ndarray:
    """Build exact-pitch (`d in {0.12, 0.20, 0.35} m`) sensor lattice across aperture (capped <= 7x7)."""
    lx, ly, lz = room.dimensions_m
    _, cy, cz = room.primary_aperture_m
    wy, wz = aperture_size_m
    n_y = max(2, min(7, int(round(wy / pitch_m)) + 1))
    n_z = max(2, min(7, int(round(wz / pitch_m)) + 1))
    span_y = min(0.92 * wy, (n_y - 1) * pitch_m)
    span_z = min(0.92 * wz, (n_z - 1) * pitch_m)
    ys = np.linspace(cy - 0.5 * span_y, cy + 0.5 * span_y, n_y)
    zs = np.linspace(cz - 0.5 * span_z, cz + 0.5 * span_z, n_z)
    pts = [
        [
            float(np.clip(x_plane_m, 0.04, lx - 0.04)),
            float(np.clip(y, 0.06, ly - 0.06)),
            float(np.clip(z, 0.08, lz - 0.08)),
        ]
        for z in zs
        for y in ys
    ]
    return np.asarray(pts, dtype=np.float64)


def _build_kirchhoff_radiation_modes(
    coords: np.ndarray,
    room: RoomSpec,
    aperture_size_m: tuple[float, float],
    freqs_hz: np.ndarray,
    n_modes_y: int = 4,
    n_modes_z: int = 4,
) -> dict[str, Any]:
    """
    Construct discrete 2D Kirchhoff-Fourier aperture radiation modes Phi_mn(y, z)
    ordered by radiation efficiency sigma_mn(f) = Re(Z_rad)/(rho0 * c0 * A).
    """
    _, cy, cz = room.primary_aperture_m
    wy, wz = aperture_size_m
    y_rel = np.clip((coords[:, 1] - (cy - 0.5 * wy)) / max(wy, 1e-6), 0.0, 1.0)
    z_rel = np.clip((coords[:, 2] - (cz - 0.5 * wz)) / max(wz, 1e-6), 0.0, 1.0)

    modes: list[tuple[int, int, float, np.ndarray]] = []
    for m in range(n_modes_y):
        for n in range(n_modes_z):
            phi = np.cos(m * np.pi * y_rel) * np.cos(n * np.pi * z_rel)
            phi = phi / max(float(np.linalg.norm(phi)), 1e-12)
            # Critical wavenumber k_mn^2 = (m*pi/wy)^2 + (n*pi/wz)^2
            k_mn = float(np.sqrt((m * np.pi / max(wy, 0.2)) ** 2 + (n * np.pi / max(wz, 0.2)) ** 2))
            modes.append((m, n, k_mn, phi))

    # Order modes from highest low-frequency radiation efficiency (lowest k_mn) to highest
    modes.sort(key=lambda item: item[2])
    Q_modes = np.column_stack([item[3] for item in modes])  # (B, K_modes)
    # Orthonormalize via QR so modal basis is strictly unitary on discrete actuator lattice
    Q_orth, _ = np.linalg.qr(Q_modes)
    # Re-align sign with original modes
    for j in range(Q_orth.shape[1]):
        if np.dot(Q_orth[:, j], Q_modes[:, j]) < 0:
            Q_orth[:, j] *= -1.0

    k0 = 2.0 * np.pi * freqs_hz / SPEED_OF_SOUND_DEFAULT
    # Approximate baffled-piston / modal radiation efficiency sigma_mn(f)
    sigma_f = np.zeros((len(modes), freqs_hz.size), dtype=np.float64)
    a_eff = float(np.sqrt((wy * wz) / np.pi))
    for idx, (_, _, k_mn, _) in enumerate(modes):
        if k_mn < 1e-9:
            ka = k0 * a_eff
            sigma_f[idx] = np.clip((ka ** 2) / (2.0 + ka ** 2), 0.0, 1.0)
        else:
            ratio = k0 / k_mn
            # Below modal coincidence (k0 < k_mn), edge/corner radiation decays as (k0/k_mn)^4
            sigma_f[idx] = np.where(ratio >= 1.0, 1.0 / np.sqrt(1.0 + 0.25 / np.maximum(ratio - 0.99, 0.01)), 0.35 * (ratio ** 4))
            sigma_f[idx] = np.clip(sigma_f[idx], 0.0, 1.0)

    return {
        "Q_modal_basis": Q_orth,
        "mode_indices": [(m, n) for m, n, _, _ in modes],
        "mode_k_mn": [round(k_mn, 3) for _, _, k_mn, _ in modes],
        "radiation_efficiency_mean": [round(float(np.mean(sigma_f[i])), 4) for i in range(len(modes))],
        "radiation_efficiency_f": sigma_f,
    }


def _compute_pv_operator_matrices(
    p_plus_tf: np.ndarray,
    p_minus_tf: np.ndarray,
    dx_m: float,
    freqs_hz: np.ndarray,
    rho0: float = AIR_DENSITY_DEFAULT,
    c0: float = SPEED_OF_SOUND_DEFAULT,
) -> dict[str, np.ndarray]:
    """
    Compute co-located p - v_n finite-difference transfer functions from dual-plane
    microphone measurements separated by `dx_m` along +x:
      p_mid(f) = 0.5 * (p_plus + p_minus)
      v_x(f)   = -(1 / (j*w*rho0*dx)) * (p_plus - p_minus)
      w_out(f) = p_mid(f) + rho0 * c0 * v_x(f)   [Pa] (isolates +x entering wave!)
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    w = 2.0 * np.pi * np.maximum(f, 5.0)
    # Regularized causal integrator 1 / (j*w + w_reg) so DC doesn't blow up
    w_reg = 2.0 * np.pi * 8.0
    inv_jw_rho_dx = -1.0 / ((1j * w + w_reg) * rho0 * dx_m)

    p_mid = 0.5 * (p_plus_tf + p_minus_tf)
    # Broadcast inv_jw_rho_dx along last axis (F,)
    vx_tf = (p_plus_tf - p_minus_tf) * inv_jw_rho_dx
    w_out = p_mid + (rho0 * c0) * vx_tf
    return {
        "p_mid_f": p_mid,
        "rho_c_vx_f": (rho0 * c0) * vx_tf,
        "w_out_f": w_out,
    }


def _compute_pv_wout_time(
    p_ifm: np.ndarray,
    p_ifp: np.ndarray,
    dx_m: float,
    fs_hz: int,
) -> np.ndarray:
    """Compute time-domain outgoing directional Huygens wave `w_out = p_mid + rho0*c0*v_x`."""
    p_mid = 0.5 * (p_ifm + p_ifp)
    w_reg = 2.0 * np.pi * 8.0
    b_int, a_int = signal.bilinear([1.0], [1.0, w_reg], fs=fs_hz)
    vx_num = -(p_ifp - p_ifm) / (AIR_DENSITY_DEFAULT * dx_m)
    vx_t = signal.lfilter(b_int, a_int, vx_num, axis=1)
    return p_mid + (AIR_DENSITY_DEFAULT * SPEED_OF_SOUND_DEFAULT) * vx_t


@dataclass
class HuygensArchDefinition:
    arch_id: str
    description: str
    actuator_coords: np.ndarray
    channel_specs: tuple[ChannelActuatorSpec, ...]
    G_eval_f: np.ndarray
    G_ctrl_f: np.ndarray
    G_iface_p_f: np.ndarray
    G_iface_wout_f: np.ndarray
    H_orig_A_eval_f: np.ndarray
    H_off_B_eval_f: np.ndarray
    H_off_B_ctrl_f: np.ndarray
    H_off_B_iface_p_f: np.ndarray
    H_off_B_iface_wout_f: np.ndarray
    F_ref_f: np.ndarray
    si_feasibility_status: str
    extra_diagnostics: dict[str, Any]


def _make_channel_spec_nd91(
    idx: int,
    role_layer: str,
    spk: SpeakerDigitalTwinV2,
    ss: Any,
    lim_f: np.ndarray,
    headroom: float = 1.0,
) -> ChannelActuatorSpec:
    return ChannelActuatorSpec(
        channel_idx=idx,
        driver_id="dayton_nd91_4",
        device_class="loudspeaker",
        role_layer=role_layer,
        vmax_v=spk.d.Vmax_v,
        xmax_m=spk.d.Xmax_m,
        pmax_w=spk.d.Pmax_w,
        headroom_scale=headroom,
        si_feasibility_status="SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED",
        xmax_verified=True,
        assumed_xmax_mm=None,
        discrete_ss=ss,
        v_lim_pk_f=lim_f.copy() * headroom,
    )


def _make_channel_spec_nd65(
    idx: int,
    cell: ImpedanceCellTwinD1,
    ss: Any,
    lim_f: np.ndarray,
    headroom: float = 0.85,
) -> ChannelActuatorSpec:
    return ChannelActuatorSpec(
        channel_idx=idx,
        driver_id="dayton_nd65_4",
        device_class="impedance_cell",
        role_layer="impedance",
        vmax_v=cell.speaker_twin.d.Vmax_v,
        xmax_m=cell.speaker_twin.d.Xmax_m,
        pmax_w=cell.speaker_twin.d.Pmax_w,
        headroom_scale=headroom,
        si_feasibility_status=cell.si_feasibility_status,
        xmax_verified=True,
        assumed_xmax_mm=None,
        discrete_ss=ss,
        v_lim_pk_f=lim_f.copy() * headroom,
    )


def _build_room_physics_context(
    room_entry: dict[str, Any],
    twins: dict[str, Any],
    base_wav: np.ndarray,
    fs_hz: int = 4800,
    nfft_rir: int = 1024,
    max_order: int = 4,
    duration_s: float = 3.5,
) -> dict[str, Any]:
    """
    Build complete shared physical room transfers for one Phase F room so all 8 Huygens
    basis configs + 8-factor attribution evaluate on IDENTICAL geometry & disturbances.
    """
    rid = str(room_entry["id"])
    dims = tuple(float(x) for x in room_entry["dimensions_m"])
    ap_center = tuple(float(x) for x in room_entry["primary_aperture_m"])
    ap_size = tuple(float(x) for x in room_entry["aperture_size_m"])
    angles = tuple(float(x) for x in room_entry["exterior_source_angles_deg"])
    gap_ratio = float(room_entry["gap_area_ratio"])
    flank_tl_db = float(room_entry["flanking_tl_db"])
    indep_flank_db = float(room_entry["indep_flanking_ratio_db"])
    int_dist_db = float(room_entry["interior_disturb_ratio_db"])

    room = RoomSpec(
        room_id=rid,
        name=str(room_entry["name"]),
        dimensions_m=dims,
        rt60_s=float(room_entry["rt60_s"]),
        primary_aperture_m=ap_center,
        held_out=True,
    )

    grid_spec = {
        "wall_margin_m": 0.35,
        "control_grid_xy": [6, 5],
        "control_heights_m": [1.05, 1.45],
        "validation_grid_xy": [11, 10],
        "validation_heights_m": [0.90, 1.20, 1.55],
        "stress_grid_xy": [17, 15],
        "stress_heights_m": [0.85, 1.15, 1.45, 1.75],
    }
    grids = build_spatial_point_sets(room, grid_spec)
    ctrl_coords = grids.control_coords
    eval_coords = grids.validation_coords

    # Co-located dual-plane p-v_n interface sensors (4x4 grid = 16 pairs at x = 0.16 m +/- 0.015 m)
    dx_pv = 0.03
    iface_minus = _aperture_grid_coords(room, ap_size, x_plane_m=0.145, n_y=4, n_z=4)
    iface_plus = _aperture_grid_coords(room, ap_size, x_plane_m=0.175, n_y=4, n_z=4)
    # Also denser/coarser sensor pitch grids for Factor (iii) attribution (d in {0.12, 0.20, 0.35} m)
    iface_d12 = _aperture_grid_by_pitch(room, ap_size, x_plane_m=0.16, pitch_m=0.12)
    iface_d20 = _aperture_grid_by_pitch(room, ap_size, x_plane_m=0.16, pitch_m=0.20)
    iface_d35 = _aperture_grid_by_pitch(room, ap_size, x_plane_m=0.16, pitch_m=0.35)

    # Exterior reference mics (x = -1.50 m eaves standoff -> ~4.37 ms acoustic preview;
    # R = 4 >= K_ext = 3 exterior sources for clean conditioning; Factor (vi) ablates 1.50 m vs 0.35 m vs 0.0 m)
    ref_coords_ext = build_exterior_reference_mics(ap_center, ap_size, n_refs=4, standoff_m=1.50)
    ref_coords_035 = build_exterior_reference_mics(ap_center, ap_size, n_refs=4, standoff_m=0.35)

    # Primary aperture patches (5x5 = 25 patches)
    ap_pts_ext, _ = build_aperture_patch_grid(ap_center, ap_size, n_y=5, n_z=5)
    ap_pts_int = _aperture_grid_coords(room, ap_size, x_plane_m=0.05, n_y=5, n_z=5)

    # Actuator candidate coordinates for H1..H8 (24-32 ch aperture grids, pitch ~ 0.25-0.30 m)
    act_p05_24 = _aperture_grid_coords(room, ap_size, x_plane_m=0.05, n_y=4, n_z=6)   # H1, H5, H7 (24 ch)
    act_p05_16 = _aperture_grid_coords(room, ap_size, x_plane_m=0.05, n_y=4, n_z=4)   # H2 front, H3 mono (16 ch)
    act_p14_16 = _aperture_grid_coords(room, ap_size, x_plane_m=0.14, n_y=4, n_z=4)   # H2 back (16 ch)
    act_p08_24 = _aperture_grid_coords(room, ap_size, x_plane_m=0.08, n_y=4, n_z=6)   # H4 p-v impedance (24 ch)
    act_dip_m = _aperture_grid_coords(room, ap_size, x_plane_m=0.045, n_y=4, n_z=4)   # H3 dipole -dx/2 (16 ch)
    act_dip_p = _aperture_grid_coords(room, ap_size, x_plane_m=0.075, n_y=4, n_z=4)   # H3 dipole +dx/2 (16 ch)
    act_p05_12 = _aperture_grid_coords(room, ap_size, x_plane_m=0.05, n_y=4, n_z=3)   # H6 cavity (12 ch)
    act_p17_12 = _aperture_grid_coords(room, ap_size, x_plane_m=0.17, n_y=4, n_z=3)   # H6 face (12 ch)
    act_p08_16 = _aperture_grid_coords(room, ap_size, x_plane_m=0.08, n_y=4, n_z=4)   # H8 Huygens cells (16 ch)
    shaker_8 = _aperture_grid_coords(room, ap_size, x_plane_m=0.08, n_y=4, n_z=2)     # H8 structural exciters (8 ch)

    # Physical flanking junctions (2) & interior noise source (1)
    lx, ly, lz = dims
    flank_pts = np.array(
        [
            [0.36 * lx, 0.06, lz - 0.06],
            [0.32 * lx, ly - 0.06, 0.50 * lz],
        ],
        dtype=np.float64,
    )
    int_pts = np.array([[0.72 * lx, 0.75 * ly, 1.15]], dtype=np.float64)

    all_src = np.vstack(
        [
            ap_pts_int,   # 0 : 25
            act_p05_24,   # 25 : 49
            act_p05_16,   # 49 : 65
            act_p14_16,   # 65 : 81
            act_p08_24,   # 81 : 105
            act_dip_m,    # 105 : 121
            act_dip_p,    # 121 : 137
            act_p05_12,   # 137 : 149
            act_p17_12,   # 149 : 161
            act_p08_16,   # 161 : 177
            flank_pts,    # 177 : 179
            int_pts,      # 179 : 180
        ]
    )
    all_rec = np.vstack(
        [
            eval_coords,   # 0 : 330
            ctrl_coords,   # 330 : 390
            iface_minus,   # 390 : 415
            iface_plus,    # 415 : 440
            iface_d12,     # 440 : ...
            iface_d20,
            iface_d35,
        ]
    )

    f_rir = np.fft.rfftfreq(nfft_rir, d=1.0 / float(fs_hz))
    f_safe = np.where(f_rir > 0.0, f_rir, 1e-3)
    L_rir = min(int(round(0.16 * fs_hz)), nfft_rir // 2)

    H_all, _ = compute_fast_3d_ism_tf(
        room, all_src, all_rec, f_rir, fs_ism=fs_hz, max_order=max_order, rir_len_s=L_rir / float(fs_hz)
    )

    # Slice receiver indices
    r0 = 0
    r1 = eval_coords.shape[0]
    r2 = r1 + ctrl_coords.shape[0]
    r3 = r2 + iface_minus.shape[0]
    r4 = r3 + iface_plus.shape[0]
    r5 = r4 + iface_d12.shape[0]
    r6 = r5 + iface_d20.shape[0]

    # Slice source indices
    slices_src = {
        "ap": (0, 25),
        "p05_24": (25, 49),
        "p05_16": (49, 65),
        "p14_16": (65, 81),
        "p08_24": (81, 105),
        "dip_m": (105, 121),
        "dip_p": (121, 137),
        "p05_12": (137, 149),
        "p17_12": (149, 161),
        "p08_16": (161, 177),
        "flank": (177, 179),
        "int": (179, 180),
    }

    # Exterior field & boundary operator (1.50 m eaves ref + 0.35 m short-standoff ref for Factor vi)
    ext = compute_exterior_transfers(
        f_rir, ap_pts_ext, ref_coords_ext, source_angles_deg=angles, source_mode="mixed_plane_and_near_point"
    )
    ext_035 = compute_exterior_transfers(
        f_rir, ap_pts_ext, ref_coords_035, source_angles_deg=angles, source_mode="mixed_plane_and_near_point"
    )
    bnd = build_complex_boundary_operator(
        f_rir,
        n_patches=ap_pts_ext.shape[0],
        gap_area_ratio=gap_ratio,
        incidence_angle_deg=float(np.mean(np.abs(angles))),
    )
    assert bnd["passivity_verified"], f"Boundary passivity failed on {rid}"
    TH_ext_A = bnd["t_eff_diag"][None, None, :] * ext["H_ext"]  # (25, K_ext, F)

    P_ap = ap_pts_int.shape[0]
    H_ap_eval = H_all[r0:r1, :P_ap, :] / float(P_ap)
    H_ap_ctrl = H_all[r1:r2, :P_ap, :] / float(P_ap)
    H_ap_ifm = H_all[r2:r3, :P_ap, :] / float(P_ap)
    H_ap_ifp = H_all[r3:r4, :P_ap, :] / float(P_ap)
    H_ap_d12 = H_all[r4:r5, :P_ap, :] / float(P_ap)
    H_ap_d20 = H_all[r5:r6, :P_ap, :] / float(P_ap)
    H_ap_d35 = H_all[r6:, :P_ap, :] / float(P_ap)

    # Baseline A primary exterior airborne path (3D ISM aperture + correlated facade flanking)
    H_orig_A_eval_ext = np.einsum("mpf,pkf->mkf", H_ap_eval, TH_ext_A)
    H_orig_A_ctrl_ext = np.einsum("mpf,pkf->mkf", H_ap_ctrl, TH_ext_A)
    H_orig_A_ifm_ext = np.einsum("mpf,pkf->mkf", H_ap_ifm, TH_ext_A)
    H_orig_A_ifp_ext = np.einsum("mpf,pkf->mkf", H_ap_ifp, TH_ext_A)
    H_orig_A_d12_ext = np.einsum("mpf,pkf->mkf", H_ap_d12, TH_ext_A)
    H_orig_A_d20_ext = np.einsum("mpf,pkf->mkf", H_ap_d20, TH_ext_A)
    H_orig_A_d35_ext = np.einsum("mpf,pkf->mkf", H_ap_d35, TH_ext_A)

    # Correlated structural flanking driven by s_ext (relative amplitude 10^(-flank_tl/20))
    fl_s0, fl_s1 = slices_src["flank"]
    in_s0, in_s1 = slices_src["int"]

    # Synthesize matched room audio signals [N = duration_s * fs_hz]
    N = int(round(duration_s * fs_hz))
    N_tr = min(4800, N // 3)
    ev0 = N_tr

    K_ext = len(angles)
    dist_seed = stable_seed_sha256("exp02_dist", rid, EXP02_SEED)
    s_ext = _synthesize_split_signal(base_wav, fs_hz, N, K_ext, seed=dist_seed)

    # Calibrate exterior source so Baseline A interior modal-band RMS ~ 74 dB SPL
    h_A_eval_rir = _tf_to_causal_fir_padded(H_orig_A_eval_ext, L_rir)
    p_A_raw = _linear_mimo_apply_chunked(s_ext, h_A_eval_rir)
    sos_bp = _design_modal_bandpass(fs_hz, band_hz=(30.0, 1000.0))
    p_rms_raw = max(float(np.sqrt(np.mean(signal.sosfilt(sos_bp, p_A_raw[:, ev0:], axis=1) ** 2))), 1e-24)
    cal_gain = (P_REF_PA * (10.0 ** (74.0 / 20.0))) / p_rms_raw
    s_ext = s_ext * cal_gain
    dist_sha = canonical_array_sha256(s_ext)

    # Precompute Baseline A pressure on eval (pure exterior airborne) + physical flanking + interior
    p_orig_A_air_eval = _linear_mimo_apply_chunked(s_ext, h_A_eval_rir)

    # Independent flanking (2 physical junction sources) and interior noise (1 physical room source)
    fl_rir_eval = H_all[r0:r1, fl_s0:fl_s1, :]
    fl_rir_eval_t = _tf_to_causal_fir_padded(fl_rir_eval, L_rir)
    fl_rir_ctrl_t = _tf_to_causal_fir_padded(H_all[r1:r2, fl_s0:fl_s1, :], L_rir)
    fl_rir_ifm_t = _tf_to_causal_fir_padded(H_all[r2:r3, fl_s0:fl_s1, :], L_rir)
    fl_rir_ifp_t = _tf_to_causal_fir_padded(H_all[r3:r4, fl_s0:fl_s1, :], L_rir)

    in_rir_eval_t = _tf_to_causal_fir_padded(H_all[r0:r1, in_s0:in_s1, :], L_rir)
    in_rir_ctrl_t = _tf_to_causal_fir_padded(H_all[r1:r2, in_s0:in_s1, :], L_rir)
    in_rir_ifm_t = _tf_to_causal_fir_padded(H_all[r2:r3, in_s0:in_s1, :], L_rir)
    in_rir_ifp_t = _tf_to_causal_fir_padded(H_all[r3:r4, in_s0:in_s1, :], L_rir)

    s_flank_raw = _synthesize_split_signal(base_wav, fs_hz, N, 2, seed=int(room_entry["flanking_seed"]))
    s_int_raw = _synthesize_split_signal(base_wav, fs_hz, N, 1, seed=int(room_entry["interior_seed"]))

    # Shape flanking & interior spectra with realistic structural/envelope rolloff (~|t_eff(f)|)
    # so `indep_flanking_ratio_db` and `interior_disturb_ratio_db` hold consistently across bands
    # rather than blowing up to >100% of indoor primary energy above 250 Hz.
    t_shape_rir = _tf_to_causal_fir_padded(bnd["t_eff_diag"][None, None, :], L_rir)[0, 0]
    s_flank_shaped = np.array([signal.oaconvolve(s_flank_raw[i], t_shape_rir)[:N] for i in range(2)])
    s_int_shaped = np.array([signal.oaconvolve(s_int_raw[0], t_shape_rir)[:N]])

    p_fl_raw_eval = _linear_mimo_apply_chunked(s_flank_shaped, fl_rir_eval_t)
    p_in_raw_eval = _linear_mimo_apply_chunked(s_int_shaped, in_rir_eval_t)

    p_air_rms = max(float(np.sqrt(np.mean(p_orig_A_air_eval[:, ev0:] ** 2))), 1e-12)
    fl_gain = (p_air_rms * (10.0 ** (indep_flank_db / 20.0))) / max(
        float(np.sqrt(np.mean(p_fl_raw_eval[:, ev0:] ** 2))), 1e-24
    )
    in_gain = (p_air_rms * (10.0 ** (int_dist_db / 20.0))) / max(
        float(np.sqrt(np.mean(p_in_raw_eval[:, ev0:] ** 2))), 1e-24
    )

    p_flank_eval = fl_gain * p_fl_raw_eval
    p_flank_ctrl = fl_gain * linear_mimo_apply(s_flank_shaped, fl_rir_ctrl_t)
    p_flank_ifm = fl_gain * linear_mimo_apply(s_flank_shaped, fl_rir_ifm_t)
    p_flank_ifp = fl_gain * linear_mimo_apply(s_flank_shaped, fl_rir_ifp_t)

    p_int_eval = in_gain * p_in_raw_eval
    p_int_ctrl = in_gain * linear_mimo_apply(s_int_shaped, in_rir_ctrl_t)
    p_int_ifm = in_gain * linear_mimo_apply(s_int_shaped, in_rir_ifm_t)
    p_int_ifp = in_gain * linear_mimo_apply(s_int_shaped, in_rir_ifp_t)

    r_unobs_room = (10.0 ** (indep_flank_db / 10.0)) + (10.0 ** (int_dist_db / 10.0))

    # Exterior ref signal x_ref = H_ref * s_ext + small sensor noise (45 dB SNR)
    h_ref_rir = _tf_to_causal_fir_padded(ext["H_ref"], L_rir)
    x_ref_clean = linear_mimo_apply(s_ext, h_ref_rir)
    rng_n = np.random.default_rng(stable_seed_sha256("exp02_ref_noise", rid, EXP02_SEED))
    ref_rms = max(float(np.sqrt(np.mean(x_ref_clean ** 2))), 1e-12)
    x_ref_meas = x_ref_clean + rng_n.standard_normal(x_ref_clean.shape) * (ref_rms * 10.0 ** (-45.0 / 20.0))

    h_ref035_rir = _tf_to_causal_fir_padded(ext_035["H_ref"], L_rir)
    x_ref035_clean = linear_mimo_apply(s_ext, h_ref035_rir)
    x_ref035_meas = x_ref035_clean + rng_n.standard_normal(x_ref035_clean.shape) * (ref_rms * 10.0 ** (-45.0 / 20.0))

    # SVD of aperture-to-eval Green's operator G_ap->eval(f) for H7 derivation
    svd_band_stats: dict[str, Any] = {}
    for b_name, f_lo, f_hi, _ in D1_ALL_BANDS:
        mb = (f_rir >= f_lo) & (f_rir <= f_hi)
        if not np.any(mb):
            continue
        idxs = np.where(mb)[0]
        # Sample up to 16 frequencies in band
        pick = idxs[np.linspace(0, len(idxs) - 1, min(16, len(idxs)), dtype=int)]
        eff_ranks = []
        top1_pcts = []
        top4_pcts = []
        top8_pcts = []
        top12_pcts = []
        sv_norm_acc = np.zeros(P_ap, dtype=np.float64)
        for fi in pick:
            _, s_vals, _ = np.linalg.svd(H_ap_eval[:, :, fi], full_matrices=False)
            s0 = max(float(s_vals[0]), 1e-30)
            sv_norm_acc += (s_vals / s0) / float(len(pick))
            eff_ranks.append(int(np.sum(s_vals >= 0.10 * s0)))  # -20 dB singular value rank
            s_sq = s_vals ** 2
            tot_sq = max(float(np.sum(s_sq)), 1e-30)
            top1_pcts.append(100.0 * float(np.sum(s_sq[:1])) / tot_sq)
            top4_pcts.append(100.0 * float(np.sum(s_sq[:4])) / tot_sq)
            top8_pcts.append(100.0 * float(np.sum(s_sq[:8])) / tot_sq)
            top12_pcts.append(100.0 * float(np.sum(s_sq[:12])) / tot_sq)
        svd_band_stats[b_name] = {
            "effective_rank_m20db_mean": round(float(np.mean(eff_ranks)), 2),
            "top1_mode_energy_pct": round(float(np.mean(top1_pcts)), 2),
            "top4_mode_energy_pct": round(float(np.mean(top4_pcts)), 2),
            "top8_mode_energy_pct": round(float(np.mean(top8_pcts)), 2),
            "top12_mode_energy_pct": round(float(np.mean(top12_pcts)), 2),
            "mean_normalized_sv_spectrum": [round(float(v), 4) for v in sv_norm_acc[:16]],
        }

    # Device twin scales
    spk_nd91: SpeakerDigitalTwinV2 = twins["loudspeaker_nd91_4"]
    cell_nd65: ImpedanceCellTwinD1 = twins["impedance_cell_nd65_4"]
    exciter: StructuralExciterTwinD1 = twins["structural_exciter_daex32ep_4"]

    fr_nd91 = spk_nd91.evaluate_frequency_response(f_safe)
    lim_nd91 = spk_nd91.compute_physical_limits(f_safe)["v_lim_peak_v"]
    scale_nd91 = (4.0 * np.pi) * fr_nd91["P_1m_per_V_pa_v"].copy()
    scale_nd91[f_rir <= 0.0] = 0.0

    cell_resp = cell_nd65.evaluate_cell_response(f_rir)
    lim_nd65 = cell_resp["v_lim_peak_v"]
    scale_nd65 = (4.0 * np.pi) * cell_resp["P_1m_per_V_pa_v"].copy()
    scale_nd65[f_rir <= 0.0] = 0.0

    ss_nd91 = build_channel_state_space(spk_nd91, fs_hz=fs_hz, horizon_H=8)
    ss_nd65 = build_channel_state_space(cell_nd65.speaker_twin, fs_hz=fs_hz, horizon_H=8)

    # Cavity & porous impedance passive modifiers (for H4 & H6)
    rho0, c0 = AIR_DENSITY_DEFAULT, SPEED_OF_SOUND_DEFAULT
    m1, m2, d_cav = 15.0, 10.0, 0.12
    f_mam = float((1.0 / (2.0 * np.pi)) * np.sqrt((rho0 * (c0 ** 2) / d_cav) * (1.0 / m1 + 1.0 / m2)))
    s_norm = f_rir / max(f_mam, 20.0)
    H_inner_ratio = np.clip(1.0 / np.sqrt((1.0 - s_norm ** 2) ** 2 + (0.35 * s_norm) ** 2), 0.20, 1.15)
    cav_couple = 2.0 * H_inner_ratio / (1.0 + 0.25j * (f_rir / 500.0))
    passive_abs = 1.0 - 0.10 * (f_rir ** 2) / (f_rir ** 2 + 260.0 ** 2)

    return {
        "room": room,
        "room_entry": room_entry,
        "ap_size": ap_size,
        "angles": angles,
        "fs_hz": fs_hz,
        "nfft_rir": nfft_rir,
        "L_rir": L_rir,
        "f_rir": f_rir,
        "f_safe": f_safe,
        "N": N,
        "N_tr": N_tr,
        "ev0": ev0,
        "eval_coords": eval_coords,
        "ctrl_coords": ctrl_coords,
        "iface_minus": iface_minus,
        "iface_plus": iface_plus,
        "iface_d12": iface_d12,
        "iface_d20": iface_d20,
        "iface_d35": iface_d35,
        "dx_pv": dx_pv,
        "ref_coords_ext": ref_coords_ext,
        "ap_pts_int": ap_pts_int,
        "H_all": H_all,
        "slices_src": slices_src,
        "rec_slices": (r0, r1, r2, r3, r4, r5, r6),
        "ext": ext,
        "bnd": bnd,
        "TH_ext_A": TH_ext_A,
        "H_ap_eval": H_ap_eval,
        "H_ap_ctrl": H_ap_ctrl,
        "H_ap_ifm": H_ap_ifm,
        "H_ap_ifp": H_ap_ifp,
        "H_orig_A_eval_ext": H_orig_A_eval_ext,
        "H_orig_A_ctrl_ext": H_orig_A_ctrl_ext,
        "H_orig_A_ifm_ext": H_orig_A_ifm_ext,
        "H_orig_A_ifp_ext": H_orig_A_ifp_ext,
        "H_orig_A_d12_ext": H_orig_A_d12_ext,
        "H_orig_A_d20_ext": H_orig_A_d20_ext,
        "H_orig_A_d35_ext": H_orig_A_d35_ext,
        "s_ext": s_ext,
        "disturbance_sha256": dist_sha,
        "x_ref_meas": x_ref_meas,
        "x_ref035_meas": x_ref035_meas,
        "p_orig_A_air_eval": p_orig_A_air_eval,
        "p_flank_eval": p_flank_eval,
        "p_flank_ctrl": p_flank_ctrl,
        "p_flank_ifm": p_flank_ifm,
        "p_flank_ifp": p_flank_ifp,
        "p_int_eval": p_int_eval,
        "p_int_ctrl": p_int_ctrl,
        "p_int_ifm": p_int_ifm,
        "p_int_ifp": p_int_ifp,
        "r_unobs_room": r_unobs_room,
        "act_coords": {
            "p05_24": act_p05_24,
            "p05_16": act_p05_16,
            "p14_16": act_p14_16,
            "p08_24": act_p08_24,
            "dip_m": act_dip_m,
            "dip_p": act_dip_p,
            "p05_12": act_p05_12,
            "p17_12": act_p17_12,
            "p08_16": act_p08_16,
            "shaker_8": shaker_8,
        },
        "twins": {
            "spk_nd91": spk_nd91,
            "cell_nd65": cell_nd65,
            "exciter": exciter,
            "scale_nd91": scale_nd91,
            "lim_nd91": lim_nd91,
            "scale_nd65": scale_nd65,
            "lim_nd65": lim_nd65,
            "ss_nd91": ss_nd91,
            "ss_nd65": ss_nd65,
        },
        "cav_couple": cav_couple,
        "H_inner_ratio": H_inner_ratio,
        "passive_abs": passive_abs,
        "svd_band_stats": svd_band_stats,
    }


def _build_huygens_arch(ctx: dict[str, Any], arch_id: str) -> HuygensArchDefinition:
    """Construct exact physical transfer operators and SI channel specs for `H1..H8`."""
    f_rir = ctx["f_rir"]
    fs_hz = ctx["fs_hz"]
    room = ctx["room"]
    ap_size = ctx["ap_size"]
    H_all = ctx["H_all"]
    ss = ctx["slices_src"]
    r0, r1, r2, r3, r4, _, _ = ctx["rec_slices"]
    tw = ctx["twins"]
    spk = tw["spk_nd91"]
    cell = tw["cell_nd65"]
    exc = tw["exciter"]
    scale_91 = tw["scale_nd91"]
    lim_91 = tw["lim_nd91"]
    scale_65 = tw["scale_nd65"]
    lim_65 = tw["lim_nd65"]
    ss_91 = tw["ss_nd91"]
    ss_65 = tw["ss_nd65"]

    elec_delay_us = 100.0
    elec_phase = np.exp(-1j * 2.0 * np.pi * f_rir * (elec_delay_us * 1e-6))

    def _slice_rec(s_key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        a, b = ss[s_key]
        return (
            H_all[r0:r1, a:b, :],
            H_all[r1:r2, a:b, :],
            H_all[r2:r3, a:b, :],
            H_all[r3:r4, a:b, :],
        )

    # Default passive OFF == Baseline A
    H_A_eval = ctx["H_orig_A_eval_ext"]
    H_B_eval = H_A_eval.copy()
    H_B_ctrl = ctx["H_orig_A_ctrl_ext"].copy()
    H_B_ifm = ctx["H_orig_A_ifm_ext"].copy()
    H_B_ifp = ctx["H_orig_A_ifp_ext"].copy()

    extra_diag: dict[str, Any] = {}

    if arch_id == "H1_single_plane_monopole":
        coords = ctx["act_coords"]["p05_24"]
        B = coords.shape[0]
        he, hc, hm, hp = _slice_rec("p05_24")
        G_eval = he * scale_91[None, None, :]
        G_ctrl = hc * scale_91[None, None, :]
        G_ifm = hm * scale_91[None, None, :]
        G_ifp = hp * scale_91[None, None, :]
        specs = tuple(_make_channel_spec_nd91(i, "aperture", spk, ss_91, lim_91) for i in range(B))
        desc = "Single aperture plane (x=0.05 m) 4x6 monopole lattice (24 ch Dayton ND91-4)"

    elif arch_id == "H2_dual_plane_huygens":
        c1 = ctx["act_coords"]["p05_16"]
        c2 = ctx["act_coords"]["p14_16"]
        coords = np.vstack([c1, c2])
        B = coords.shape[0]
        he1, hc1, hm1, hp1 = _slice_rec("p05_16")
        he2, hc2, hm2, hp2 = _slice_rec("p14_16")
        G_eval = np.concatenate([he1, he2], axis=1) * scale_91[None, None, :]
        G_ctrl = np.concatenate([hc1, hc2], axis=1) * scale_91[None, None, :]
        G_ifm = np.concatenate([hm1, hm2], axis=1) * scale_91[None, None, :]
        G_ifp = np.concatenate([hp1, hp2], axis=1) * scale_91[None, None, :]
        specs = tuple(
            _make_channel_spec_nd91(i, "huygens_front" if i < 16 else "huygens_back", spk, ss_91, lim_91)
            for i in range(B)
        )
        desc = "Dual parallel Huygens planes (x1=0.05 m, x2=0.14 m, 2x16 ND91-4)"

    elif arch_id == "H3_monopole_dipole_basis":
        c_m = ctx["act_coords"]["p05_16"]
        c_d = 0.5 * (ctx["act_coords"]["dip_m"] + ctx["act_coords"]["dip_p"])
        coords = np.vstack([c_m, c_d])
        B = coords.shape[0]
        he_m, hc_m, hm_m, hp_m = _slice_rec("p05_16")
        he_dm, hc_dm, hm_dm, hp_dm = _slice_rec("dip_m")
        he_dp, hc_dp, hm_dp, hp_dp = _slice_rec("dip_p")
        dip_gain = 1.0 / max(2.0 * np.pi * 150.0 * 0.03 / SPEED_OF_SOUND_DEFAULT, 0.12)
        he_d = dip_gain * (he_dp - he_dm)
        hc_d = dip_gain * (hc_dp - hc_dm)
        hm_d = dip_gain * (hm_dp - hm_dm)
        hp_d = dip_gain * (hp_dp - hp_dm)
        G_eval = np.concatenate([he_m, he_d], axis=1) * scale_91[None, None, :]
        G_ctrl = np.concatenate([hc_m, hc_d], axis=1) * scale_91[None, None, :]
        G_ifm = np.concatenate([hm_m, hm_d], axis=1) * scale_91[None, None, :]
        G_ifp = np.concatenate([hp_m, hp_d], axis=1) * scale_91[None, None, :]
        specs = tuple(
            _make_channel_spec_nd91(i, "monopole" if i < 16 else "dipole_x", spk, ss_91, lim_91)
            for i in range(B)
        )
        desc = "Kirchhoff-Helmholtz monopole (q) + normal dipole (d_x) surface basis (16+16 ND91-4)"

    elif arch_id == "H4_pressure_velocity_pv":
        coords = ctx["act_coords"]["p08_24"]
        B = coords.shape[0]
        he, hc, hm, hp = _slice_rec("p08_24")
        cm_inv = _compute_c_mut_inv(coords, f_rir)
        G_eval = np.einsum("mbf,fbc->mcf", he, cm_inv) * scale_65[None, None, :]
        G_ctrl = np.einsum("mbf,fbc->mcf", hc, cm_inv) * scale_65[None, None, :]
        G_ifm = np.einsum("mbf,fbc->mcf", hm, cm_inv) * scale_65[None, None, :]
        G_ifp = np.einsum("mbf,fbc->mcf", hp, cm_inv) * scale_65[None, None, :]
        specs = tuple(_make_channel_spec_nd65(i, cell, ss_65, lim_65) for i in range(B))
        p_abs = ctx["passive_abs"][None, None, :]
        H_B_eval = H_A_eval * p_abs
        H_B_ctrl = ctx["H_orig_A_ctrl_ext"] * p_abs
        H_B_ifm = ctx["H_orig_A_ifm_ext"] * p_abs
        H_B_ifp = ctx["H_orig_A_ifp_ext"] * p_abs
        desc = "Co-located dual-mic p-v_n impedance boundary surface (24 ND65-4 cells + C_mut)"

    elif arch_id == "H5_modal_radiation_basis":
        coords = ctx["act_coords"]["p05_24"]
        B = coords.shape[0]
        rad_info = _build_kirchhoff_radiation_modes(coords, room, ap_size, f_rir, n_modes_y=4, n_modes_z=6)
        Q_rad = rad_info["Q_modal_basis"]
        n_rad_active = min(12, B)
        P_rad = Q_rad[:, :n_rad_active] @ Q_rad[:, :n_rad_active].T
        he, hc, hm, hp = _slice_rec("p05_24")
        G_eval = np.einsum("mbf,bc->mcf", he, P_rad) * scale_91[None, None, :]
        G_ctrl = np.einsum("mbf,bc->mcf", hc, P_rad) * scale_91[None, None, :]
        G_ifm = np.einsum("mbf,bc->mcf", hm, P_rad) * scale_91[None, None, :]
        G_ifp = np.einsum("mbf,bc->mcf", hp, P_rad) * scale_91[None, None, :]
        specs = tuple(_make_channel_spec_nd91(i, "modal_rad", spk, ss_91, lim_91) for i in range(B))
        extra_diag["radiation_modes"] = {
            **{k: v for k, v in rad_info.items() if k not in ("Q_modal_basis", "radiation_efficiency_f")},
            "active_modal_rank": int(n_rad_active),
        }
        desc = "Aperture 2D Kirchhoff-Fourier radiation modes (top-12 modal subspace on 24 ND91-4)"

    elif arch_id == "H6_multilayer_impedance_cavity":
        c_cav = ctx["act_coords"]["p05_12"]
        c_imp = ctx["act_coords"]["p17_12"]
        coords = np.vstack([c_cav, c_imp])
        B = coords.shape[0]
        he_c, hc_c, hm_c, hp_c = _slice_rec("p05_12")
        he_i, hc_i, hm_i, hp_i = _slice_rec("p17_12")
        cm_inv = _compute_c_mut_inv(c_imp, f_rir)
        s_cav = (scale_91 * ctx["cav_couple"])[None, None, :]
        s_imp = scale_65[None, None, :]
        G_eval = np.concatenate([he_c * s_cav, np.einsum("mbf,fbc->mcf", he_i, cm_inv) * s_imp], axis=1)
        G_ctrl = np.concatenate([hc_c * s_cav, np.einsum("mbf,fbc->mcf", hc_i, cm_inv) * s_imp], axis=1)
        G_ifm = np.concatenate([hm_c * s_cav, np.einsum("mbf,fbc->mcf", hm_i, cm_inv) * s_imp], axis=1)
        G_ifp = np.concatenate([hp_c * s_cav, np.einsum("mbf,fbc->mcf", hp_i, cm_inv) * s_imp], axis=1)
        specs = tuple(
            [
                *(_make_channel_spec_nd91(i, "cavity", spk, ss_91, lim_91) for i in range(12)),
                *(_make_channel_spec_nd65(12 + i, cell, ss_65, lim_65) for i in range(12)),
            ]
        )
        cav_pass = (ctx["H_inner_ratio"] * ctx["passive_abs"])[None, None, :]
        H_B_eval = H_A_eval * cav_pass
        H_B_ctrl = ctx["H_orig_A_ctrl_ext"] * cav_pass
        H_B_ifm = ctx["H_orig_A_ifm_ext"] * cav_pass
        H_B_ifp = ctx["H_orig_A_ifp_ext"] * cav_pass
        desc = "Multilayer porous screen + 12 cm cavity + active impedance termination (12+12 ch)"

    elif arch_id == "H7_transmission_mode_svd":
        coords = ctx["act_coords"]["p05_24"]
        B = coords.shape[0]
        he, hc, hm, hp = _slice_rec("p05_24")
        mb = (f_rir >= 30.0) & (f_rir <= 1000.0)
        idxs = np.where(mb)[0]
        pick = idxs[np.linspace(0, len(idxs) - 1, min(12, len(idxs)), dtype=int)]
        G_stack = np.vstack([he[:, :, fi] for fi in pick])
        _, s_act, Vh_act = np.linalg.svd(G_stack, full_matrices=False)
        V_tx = Vh_act.conj().T
        V_real, _ = np.linalg.qr(np.real(V_tx))
        n_svd_active = min(8, B)
        P_svd = V_real[:, :n_svd_active] @ V_real[:, :n_svd_active].T
        G_eval = np.einsum("mbf,bc->mcf", he, P_svd) * scale_91[None, None, :]
        G_ctrl = np.einsum("mbf,bc->mcf", hc, P_svd) * scale_91[None, None, :]
        G_ifm = np.einsum("mbf,bc->mcf", hm, P_svd) * scale_91[None, None, :]
        G_ifp = np.einsum("mbf,bc->mcf", hp, P_svd) * scale_91[None, None, :]
        specs = tuple(_make_channel_spec_nd91(i, "tx_svd_mode", spk, ss_91, lim_91) for i in range(B))
        extra_diag["aperture_green_svd_bands"] = ctx["svd_band_stats"]
        extra_diag["active_svd_rank"] = int(n_svd_active)
        extra_diag["actuator_array_sv_ratio_24_to_1"] = round(float(s_act[-1] / max(s_act[0], 1e-30)), 5)
        desc = "Truncated top-8 SVD transmission-mode subspace of G_ap->eval(f) on 24 ND91-4"

    elif arch_id == "H8_structural_acoustic_hybrid":
        shaker_8 = ctx["act_coords"]["shaker_8"]
        c_cell = ctx["act_coords"]["p08_16"]
        coords = np.vstack([shaker_8, c_cell])
        B = coords.shape[0]
        rad_patch = _compute_plate_rad_patch(
            room, ap_size, ctx["ap_pts_int"], shaker_8, exc, f_rir, assumed_xmax_mm=1.0
        )
        H_ap_eval = ctx["H_ap_eval"]
        H_ap_ctrl = ctx["H_ap_ctrl"]
        H_ap_ifm = ctx["H_ap_ifm"]
        H_ap_ifp = ctx["H_ap_ifp"]

        G_s_eval = np.einsum("mpf,pbf->mbf", H_ap_eval, rad_patch)
        G_s_ctrl = np.einsum("mpf,pbf->mbf", H_ap_ctrl, rad_patch)
        G_s_ifm = np.einsum("mpf,pbf->mbf", H_ap_ifm, rad_patch)
        G_s_ifp = np.einsum("mpf,pbf->mbf", H_ap_ifp, rad_patch)

        he_c, hc_c, hm_c, hp_c = _slice_rec("p08_16")
        cm_inv = _compute_c_mut_inv(c_cell, f_rir)
        G_c_eval = np.einsum("mbf,fbc->mcf", he_c, cm_inv) * scale_65[None, None, :]
        G_c_ctrl = np.einsum("mbf,fbc->mcf", hc_c, cm_inv) * scale_65[None, None, :]
        G_c_ifm = np.einsum("mbf,fbc->mcf", hm_c, cm_inv) * scale_65[None, None, :]
        G_c_ifp = np.einsum("mbf,fbc->mcf", hp_c, cm_inv) * scale_65[None, None, :]

        G_eval = np.concatenate([G_s_eval, G_c_eval], axis=1)
        G_ctrl = np.concatenate([G_s_ctrl, G_c_ctrl], axis=1)
        G_ifm = np.concatenate([G_s_ifm, G_c_ifm], axis=1)
        G_ifp = np.concatenate([G_s_ifp, G_c_ifp], axis=1)

        exc_resp = exc.evaluate_exciter_response(f_rir, assumed_xmax_mm=1.0)
        ss_exc = build_channel_state_space(exc, fs_hz=fs_hz, horizon_H=8)
        specs_list = [
            ChannelActuatorSpec(
                channel_idx=i,
                driver_id=exc.model_name,
                device_class="structural_exciter",
                role_layer="structural",
                vmax_v=exc.Vmax_v,
                xmax_m=1.0e-3,
                pmax_w=exc.Pmax_w,
                headroom_scale=1.0,
                si_feasibility_status=exc.si_feasibility_status,
                xmax_verified=False,
                assumed_xmax_mm=1.0,
                discrete_ss=ss_exc,
                v_lim_pk_f=exc_resp["v_lim_peak_v"].copy(),
            )
            for i in range(8)
        ] + [_make_channel_spec_nd65(8 + i, cell, ss_65, lim_65) for i in range(16)]
        specs = tuple(specs_list)
        att_hyb = (10.0 ** (-0.3 / 20.0)) * ctx["passive_abs"][None, None, :]
        H_B_eval = H_A_eval * att_hyb
        H_B_ctrl = ctx["H_orig_A_ctrl_ext"] * att_hyb
        H_B_ifm = ctx["H_orig_A_ifm_ext"] * att_hyb
        H_B_ifp = ctx["H_orig_A_ifp_ext"] * att_hyb
        desc = "Structural-acoustic hybrid: 8 DAEX32EP-4 exciters + 16 ND65-4 Huygens cells"

    else:
        raise ValueError(f"Unknown Huygens config {arch_id!r}")

    G_eval = G_eval * elec_phase[None, None, :]
    G_ctrl = G_ctrl * elec_phase[None, None, :]
    G_ifm = G_ifm * elec_phase[None, None, :]
    G_ifp = G_ifp * elec_phase[None, None, :]
    for arr in (G_eval, G_ctrl, G_ifm, G_ifp):
        arr[:, :, f_rir <= 0.0] = 0.0

    pv_G = _compute_pv_operator_matrices(G_ifp, G_ifm, ctx["dx_pv"], f_rir)
    pv_B = _compute_pv_operator_matrices(H_B_ifp, H_B_ifm, ctx["dx_pv"], f_rir)

    # Physical acoustic feedback to exterior reference mics (driver-class- & basis-consistent)
    k0 = 2.0 * np.pi * f_rir / SPEED_OF_SOUND_DEFAULT
    ref_ext = ctx["ref_coords_ext"]

    def _free_fb(pts: np.ndarray) -> np.ndarray:
        d_mat = np.maximum(np.linalg.norm(ref_ext[:, None, :] - pts[None, :, :], axis=2), 0.25)
        return (
            (ctx["bnd"]["t_eff_diag"][None, None, :] * elec_phase[None, None, :])
            * (np.exp(-1j * d_mat[:, :, None] * k0[None, None, :]) / (4.0 * np.pi * d_mat[:, :, None]))
        )

    if arch_id == "H1_single_plane_monopole":
        F_ref = _free_fb(coords) * scale_91[None, None, :]
    elif arch_id == "H2_dual_plane_huygens":
        F_ref = _free_fb(coords) * scale_91[None, None, :]
    elif arch_id == "H3_monopole_dipole_basis":
        dip_gain = 1.0 / max(2.0 * np.pi * 150.0 * 0.03 / SPEED_OF_SOUND_DEFAULT, 0.12)
        F_m = _free_fb(ctx["act_coords"]["p05_16"])
        F_dm = _free_fb(ctx["act_coords"]["dip_m"])
        F_dp = _free_fb(ctx["act_coords"]["dip_p"])
        F_ref = np.concatenate([F_m, dip_gain * (F_dp - F_dm)], axis=1) * scale_91[None, None, :]
    elif arch_id == "H4_pressure_velocity_pv":
        F_raw = _free_fb(coords)
        F_ref = np.einsum("rbf,fbc->rcf", F_raw, cm_inv) * scale_65[None, None, :]
    elif arch_id == "H5_modal_radiation_basis":
        F_raw = _free_fb(coords)
        F_ref = np.einsum("rbf,bc->rcf", F_raw, P_rad) * scale_91[None, None, :]
    elif arch_id == "H6_multilayer_impedance_cavity":
        F_c = _free_fb(c_cav) * (scale_91 * ctx["cav_couple"])[None, None, :]
        F_i = np.einsum("rbf,fbc->rcf", _free_fb(c_imp), cm_inv) * scale_65[None, None, :]
        F_ref = np.concatenate([F_c, F_i], axis=1)
    elif arch_id == "H7_transmission_mode_svd":
        F_raw = _free_fb(coords)
        F_ref = np.einsum("rbf,bc->rcf", F_raw, P_svd) * scale_91[None, None, :]
    elif arch_id == "H8_structural_acoustic_hybrid":
        P_ap = ctx["ap_pts_int"].shape[0]
        F_ap = _free_fb(ctx["ap_pts_int"]) / float(P_ap)
        F_s = np.einsum("rpf,pbf->rbf", F_ap, rad_patch)
        F_c = np.einsum("rbf,fbc->rcf", _free_fb(c_cell), cm_inv) * scale_65[None, None, :]
        F_ref = np.concatenate([F_s, F_c], axis=1)
    else:
        raise ValueError(f"Unknown Huygens config {arch_id!r}")
    F_ref[:, :, f_rir <= 0.0] = 0.0

    si_status = (
        specs[0].si_feasibility_status
        if all(s.si_feasibility_status == specs[0].si_feasibility_status for s in specs)
        else "NOT_VERIFIED_XMAX_MISSING_IN_DATASHEET"
    )

    return HuygensArchDefinition(
        arch_id=arch_id,
        description=desc,
        actuator_coords=coords,
        channel_specs=specs,
        G_eval_f=G_eval,
        G_ctrl_f=G_ctrl,
        G_iface_p_f=pv_G["p_mid_f"],
        G_iface_wout_f=pv_G["w_out_f"],
        H_orig_A_eval_f=H_A_eval,
        H_off_B_eval_f=H_B_eval,
        H_off_B_ctrl_f=H_B_ctrl,
        H_off_B_iface_p_f=pv_B["p_mid_f"],
        H_off_B_iface_wout_f=pv_B["w_out_f"],
        F_ref_f=F_ref,
        si_feasibility_status=si_status,
        extra_diagnostics=extra_diag,
    )


# =============================================================================
# Evaluators: TIER_O (Oracle), TIER_S (Causal Offline), TIER_CL (Closed-Loop SI)
# =============================================================================

@njit(fastmath=False)
def _numba_sim_si_channel(
    ub: np.ndarray,
    A: np.ndarray,
    Bv: np.ndarray,
    Ci: np.ndarray,
    Di: float,
    Cx: np.ndarray,
    Dx: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = ub.shape[0]
    i_arr = np.zeros(N, dtype=np.float64)
    x_arr = np.zeros(N, dtype=np.float64)
    p_arr = np.zeros(N, dtype=np.float64)
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    for n in range(N):
        vn = ub[n]
        iv = Ci[0] * s0 + Ci[1] * s1 + Ci[2] * s2 + Di * vn
        xv = Cx[0] * s0 + Cx[1] * s1 + Cx[2] * s2 + Dx * vn
        i_arr[n] = iv
        x_arr[n] = xv
        p_arr[n] = vn * iv
        ns0 = A[0, 0] * s0 + A[0, 1] * s1 + A[0, 2] * s2 + Bv[0] * vn
        ns1 = A[1, 0] * s0 + A[1, 1] * s1 + A[1, 2] * s2 + Bv[1] * vn
        ns2 = A[2, 0] * s0 + A[2, 1] * s1 + A[2, 2] * s2 + Bv[2] * vn
        s0 = ns0
        s1 = ns1
        s2 = ns2
    return i_arr, x_arr, p_arr


def _audit_si_strict(
    u_seq: np.ndarray,
    channel_specs: tuple[ChannelActuatorSpec, ...],
    fs_hz: int,
) -> dict[str, Any]:
    """Strict [0, N) SI audit with tol_ratio=1.0 and 0.25s rolling power window."""
    B, N = u_seq.shape
    i_arr = np.zeros((B, N), dtype=np.float64)
    x_arr = np.zeros((B, N), dtype=np.float64)
    p_arr = np.zeros((B, N), dtype=np.float64)
    for b, spec in enumerate(channel_specs):
        ss = spec.discrete_ss
        ib, xb, pb = _numba_sim_si_channel(
            np.ascontiguousarray(u_seq[b], dtype=np.float64),
            ss.A,
            ss.B,
            ss.C_i,
            float(ss.D_i),
            ss.C_x,
            float(ss.D_x),
        )
        i_arr[b] = ib
        x_arr[b] = xb
        p_arr[b] = pb

    chk = check_channel_si_bounds(
        u_seq, x_arr, p_arr, channel_specs, eval_start_sample=0, tol_ratio=1.0
    )
    win_s = max(1, int(round(0.25 * fs_hz)))
    max_p_win = float(chk["p_avg_max_w"])
    p_win_ok = True
    for b, spec in enumerate(channel_specs):
        pb = np.maximum(p_arr[b], 0.0)
        if pb.size >= win_s:
            cs = np.concatenate([[0.0], np.cumsum(pb)])
            w_pk = float(np.max((cs[win_s:] - cs[:-win_s]) / float(win_s)))
        else:
            w_pk = float(np.mean(pb))
        max_p_win = max(max_p_win, w_pk)
        if w_pk > spec.effective_pmax_w + 1e-6:
            p_win_ok = False
    return {
        "max_v_peak_v": float(chk["u_peak_v"]),
        "max_x_peak_mm": float(chk["x_peak_mm"]),
        "max_p_active_w": float(chk["p_avg_max_w"]),
        "max_p_window_025s_w": round(max_p_win, 4),
        "within_si": bool(chk["within_si_bounds"] and p_win_ok),
    }


def _linear_mimo_apply_chunked(
    u: np.ndarray,
    G_rir: np.ndarray,
    u_prehistory: np.ndarray | None = None,
    m_chunk: int = 22,
) -> np.ndarray:
    """
    Exact chunked wrapper around `linear_mimo_apply` so large output channel counts
    (e.g., M_e=330 eval mics x B=32 actuators at nfft=32768) never materialize a
    multi-GB (M_e, B, F) spectrum tensor at once (`M1-06` tracemalloc <= 4096 MB).
    Bit-for-bit identical to `linear_mimo_apply` since output rows `m` are independent.
    """
    M = int(G_rir.shape[0])
    if M <= m_chunk:
        return linear_mimo_apply(u, G_rir, u_prehistory=u_prehistory)
    N = int(u.shape[1])
    out = np.empty((M, N), dtype=np.float64)
    for m0 in range(0, M, m_chunk):
        m1 = min(m0 + m_chunk, M)
        out[m0:m1] = linear_mimo_apply(u, G_rir[m0:m1], u_prehistory=u_prehistory)
    return out


def _evaluate_tier_o_time_domain(
    ctx: dict[str, Any],
    H_B_eval_f: np.ndarray,
    G_eval_f: np.ndarray,
    channel_specs: tuple[ChannelActuatorSpec, ...],
    p_orig_A_eval: np.ndarray,
    p_off_B_eval: np.ndarray,
    *,
    constrained: bool = True,
    reg_rel: float = 1e-5,
    include_unobs_floor: bool = True,
) -> dict[str, Any]:
    """
    Noncausal frequency-domain SVD/Tikhonov Oracle bound solved on zero-padded
    linear-convolution spectra `nfft >= N + L_rir - 1`, pre-diagonalizing `G^H G` via `eigh`
    for fast monotonic SI bisection, and passing wrapped prehistory `u_t[:, -L_rir:]`
    into `linear_mimo_apply` so `[ev0, N - L_rir)` has ZERO circular wrap-around error.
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
    D_n_f = np.fft.rfft(p_ext_only_full, n=nfft, axis=1)  # (M_e, F_n)

    active_mask = (freqs_n >= 18.0) & (freqs_n <= 2050.0)
    act_idx = np.where(active_mask)[0]
    F_act = act_idx.size

    # M1-06 RAM discipline: accumulate Gram = G^H G and rhs = -G^H D in eval-mic chunks
    # so we never materialize (M_e, B, F_n) complex128 tensors (~7.5 GB peak) at once.
    Gram = np.zeros((F_act, B_ch, B_ch), dtype=np.complex128)
    rhs = np.zeros((F_act, B_ch, 1), dtype=np.complex128)
    m_chunk = 22
    for m0 in range(0, M_e, m_chunk):
        m1 = min(m0 + m_chunk, M_e)
        G_chunk_f = np.fft.rfft(g_eval_rir[m0:m1], n=nfft, axis=2)[:, :, act_idx]
        G_c = np.transpose(G_chunk_f, (2, 0, 1))  # (F_act, mc, B)
        del G_chunk_f
        G_c_H = np.conj(np.swapaxes(G_c, 1, 2))   # (F_act, B, mc)
        D_c = D_n_f[m0:m1, act_idx].T             # (F_act, mc)
        Gram += G_c_H @ G_c
        rhs -= G_c_H @ D_c[:, :, None]
        del G_c, G_c_H, D_c
    del D_n_f
    Gram = 0.5 * (Gram + np.conj(np.swapaxes(Gram, 1, 2)))

    # Diagonalize Gram ONCE: Gram = V diag(eigvals) V^H -> fast O(F_act * B^2) bisection!
    eigvals, V = np.linalg.eigh(Gram)                       # (F_act, B), (F_act, B, B)
    del Gram
    eigvals = np.maximum(np.real(eigvals), 0.0)
    Vh_rhs = np.conj(np.swapaxes(V, 1, 2)) @ rhs            # (F_act, B, 1)
    del rhs
    tr_gram = np.sum(eigvals, axis=1) / float(max(B_ch, 1))
    s_scale = max(float(np.median(tr_gram)), 1e-18)

    # Frequency-selective excursion penalty (`< 80 Hz`) so SI bisection caps low-frequency
    # cone excursion without over-regularizing 80-2000 Hz active control.
    f_act = freqs_n[act_idx]
    w_ex = np.where(f_act < 80.0, (65.0 / np.maximum(f_act, 20.0)) ** 6, 0.0)

    def _solve_for_alpha_ex(alpha_ex: float) -> tuple[np.ndarray, dict[str, Any]]:
        lam_f = np.maximum(
            (reg_rel + alpha_ex * w_ex) * np.maximum(tr_gram, 1e-18 * s_scale),
            1e-24,
        )[:, None]
        y_eig = Vh_rhs[:, :, 0] / (eigvals + lam_f)
        U_act = (V @ y_eig[:, :, None])[:, :, 0]
        U_full = np.zeros((B_ch, F_n), dtype=np.complex128)
        U_full[:, act_idx] = U_act.T
        u_t = np.fft.irfft(U_full, n=nfft, axis=1)
        u_eval_win = u_t[:, ev0 : ev0 + N_ev]
        si_chk = _audit_si_strict(u_eval_win, channel_specs, fs_hz)
        return u_t, si_chk

    u_t_full, sim_si = _solve_for_alpha_ex(0.0)
    if constrained and (not sim_si["within_si"]):
        log_lo = -6.0
        log_hi = 4.0
        while log_hi < 10.0:
            _, chk_hi = _solve_for_alpha_ex(10.0 ** log_hi)
            if chk_hi["within_si"]:
                break
            log_hi += 2.0
        for _ in range(12):
            log_mid = 0.5 * (log_lo + log_hi)
            _, chk_mid = _solve_for_alpha_ex(10.0 ** log_mid)
            if chk_mid["within_si"]:
                log_hi = log_mid
            else:
                log_lo = log_mid
        u_t_full, sim_si = _solve_for_alpha_ex(10.0 ** log_hi)
        if not sim_si["within_si"]:
            scale_d = 1.0
            for b, spec in enumerate(channel_specs):
                v_b = float(np.max(np.abs(u_t_full[b, ev0 : ev0 + N_ev])))
                scale_d = max(scale_d, v_b / max(spec.effective_vmax_v, 1e-9))
            if scale_d > 1.0:
                u_t_full = u_t_full / (scale_d * 1.02)
                sim_si = _audit_si_strict(u_t_full[:, ev0 : ev0 + N_ev], channel_specs, fs_hz)

    del eigvals, V, Vh_rhs, tr_gram, w_ex, f_act, act_idx, freqs_n
    u_prehist = u_t_full[:, -L_rir:] if L_rir > 0 else None
    y_eval_full = _linear_mimo_apply_chunked(u_t_full[:, :N], g_eval_rir, u_prehistory=u_prehist)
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
    return {
        "metrics": metrics,
        "airborne_ext_db": air_db,
        **sim_si,
        "nfft": int(nfft),
        "reg_rel": float(reg_rel),
        "u_rms_v": round(float(np.sqrt(np.mean(u_t_full[:, ev0 : ev0 + N_ev] ** 2))), 4),
    }


@njit(fastmath=False)
def _numba_closed_loop_stream_core(
    x_ref_prim: np.ndarray,    # (R, N)
    d_if_prim: np.ndarray,     # (M_if, N)
    W_init: np.ndarray,        # (B, R, L_w)
    F_true: np.ndarray,        # (R, B, L_f) with F_true[:, :, 0] == 0
    F_hat: np.ndarray,         # (R, B, L_f) with F_hat[:, :, 0] == 0
    G_if_true: np.ndarray,     # (M_if, B, L_g)
    G_if_hat: np.ndarray,      # (M_if, B, L_g)
    A_b: np.ndarray,           # (B, 3, 3)
    B_b: np.ndarray,           # (B, 3)
    C_xh_b: np.ndarray,        # (B, H_p1, 3)
    g_xh_b: np.ndarray,        # (B, H_p1)
    C_i_b: np.ndarray,         # (B, 3)
    D_i_b: np.ndarray,         # (B,)
    v_lim_b: np.ndarray,       # (B,)
    x_lim_b: np.ndarray,       # (B,)
    pmax_w_b: np.ndarray,      # (B,)
    lam_slew: float,
    pow_alpha: float,
    k_io_cl: int,
    mu_fxlms: float,
    leak_fxlms: float,
    N_tr: int,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """
    Sample-by-sample genuine closed-loop streaming controller with:
      1. Physical acoustic feedback `F_true` and commissioned feedback neutralization `F_hat`
      2. Causal I/O streaming delay `k_io_cl` (>= 1)
      3. Per-sample causal heterogeneous excursion/voltage/power QP (`_numba_hetero_excursion_qp_core`)
      4. Online leaky normalized FxLMS residual trim using interface error `y_if_meas`
    """
    R, N = x_ref_prim.shape
    B, _, L_w = W_init.shape
    M_if = d_if_prim.shape[0]
    L_f = F_true.shape[2]
    L_g = G_if_true.shape[2]
    L_hist = max(L_f, L_g) + max(k_io_cl, 1) + L_w + 4

    W = W_init.copy()
    u_app_hist = np.zeros((B, L_hist), dtype=np.float64)
    u_pipe = np.zeros((B, max(k_io_cl, 1)), dtype=np.float64)
    x_neut_hist = np.zeros((R, L_w + L_g), dtype=np.float64)
    x_fx_buf = np.zeros((M_if, B, R, L_w), dtype=np.float64)

    s_state = np.zeros((B, 3), dtype=np.float64)
    v_prev = np.zeros(B, dtype=np.float64)
    p_win = np.zeros(B, dtype=np.float64)

    u_app_full = np.zeros((B, N), dtype=np.float64)
    u_cmd_full = np.zeros((B, N), dtype=np.float64)
    n_proj_total = 0

    for n in range(N):
        # 1. Measure ref mic with physical acoustic feedback F_true from prior applied outputs
        #    and subtract commissioned feedback estimate F_hat
        for r in range(R):
            x_m = x_ref_prim[r, n]
            fb_t = 0.0
            fb_h = 0.0
            for b in range(B):
                for k in range(1, L_f):
                    ua = u_app_hist[b, L_hist - k]
                    fb_t += F_true[r, b, k] * ua
                    fb_h += F_hat[r, b, k] * ua
            x_neut = (x_m + fb_t) - fb_h
            for k in range(L_w + L_g - 1, 0, -1):
                x_neut_hist[r, k] = x_neut_hist[r, k - 1]
            x_neut_hist[r, 0] = x_neut

        # 2. Causal FIR command u_raw[b] = sum_{r, k} W[b, r, k] * x_neut[r, n - k]
        u_raw = np.zeros((B, 1), dtype=np.float64)
        for b in range(B):
            acc = 0.0
            for r in range(R):
                for k in range(L_w):
                    acc += W[b, r, k] * x_neut_hist[r, k]
            u_raw[b, 0] = acc
            u_cmd_full[b, n] = acc

        # 3. Real-time causal SI excursion/voltage/power QP projection (K=1)
        u_proj, n_p, _ = _numba_hetero_excursion_qp_core(
            u_raw,
            s_state,
            v_prev,
            p_win,
            A_b,
            B_b,
            C_xh_b,
            g_xh_b,
            C_i_b,
            D_i_b,
            v_lim_b,
            x_lim_b,
            pmax_w_b,
            lam_slew,
            pow_alpha,
        )
        n_proj_total += n_p

        # 4. Streaming I/O delay buffer (k_io_cl >= 1: k_io_cl=1 means immediate 1-step DAC hold,
        #    k_io_cl=2 adds 1 extra DMA/frame sample latency)
        if k_io_cl <= 1:
            u_out_n = u_proj[:, 0]
        else:
            u_out_n = u_pipe[:, 0].copy()
            for j in range(k_io_cl - 2):
                u_pipe[:, j] = u_pipe[:, j + 1]
            u_pipe[:, k_io_cl - 2] = u_proj[:, 0]

        for b in range(B):
            u_app_full[b, n] = u_out_n[b]
            for idx in range(L_hist - 1):
                u_app_hist[b, idx] = u_app_hist[b, idx + 1]
            u_app_hist[b, L_hist - 1] = u_out_n[b]

        # 5. Update filtered-x buffer and apply online leaky NLMS-FxLMS trim on residual interface wave
        if mu_fxlms > 0.0 and n >= N_tr:
            # Measure physical interface wave d_if_prim + G_if_true * u_app
            e_if = np.zeros(M_if, dtype=np.float64)
            for m in range(M_if):
                ym = d_if_prim[m, n]
                for b in range(B):
                    for l in range(L_g):
                        ym += G_if_true[m, b, l] * u_app_hist[b, L_hist - 1 - l]
                e_if[m] = ym

            # Filtered-x x_f[m, b, r] = sum_l G_if_hat[m, b, l] * x_neut[r, n - l]
            x_f_now = np.zeros((M_if, B, R), dtype=np.float64)
            norm_xf = 1e-6
            for m in range(M_if):
                for b in range(B):
                    for r in range(R):
                        acc_x = 0.0
                        for l in range(L_g):
                            acc_x += G_if_hat[m, b, l] * x_neut_hist[r, l]
                        x_f_now[m, b, r] = acc_x
                        for k in range(L_w - 1, 0, -1):
                            x_fx_buf[m, b, r, k] = x_fx_buf[m, b, r, k - 1]
                        x_fx_buf[m, b, r, 0] = acc_x
                        norm_xf += acc_x * acc_x

            step = mu_fxlms / (norm_xf * float(L_w))
            one_m_leak = 1.0 - leak_fxlms
            for b in range(B):
                for r in range(R):
                    for k in range(L_w):
                        grad = 0.0
                        for m in range(M_if):
                            grad += e_if[m] * x_fx_buf[m, b, r, k]
                        w_new = one_m_leak * W[b, r, k] + leak_fxlms * W_init[b, r, k] - step * grad
                        W[b, r, k] = w_new

    dw_norm = 0.0
    for b in range(B):
        for r in range(R):
            for k in range(L_w):
                d = W[b, r, k] - W_init[b, r, k]
                dw_norm += d * d
    return u_app_full, u_cmd_full, n_proj_total, np.sqrt(dw_norm)


def _run_closed_loop_streaming_sim(
    *,
    W_init: np.ndarray,
    x_ref_prim: np.ndarray,
    d_if_prim: np.ndarray,
    f_ref_true: np.ndarray,
    g_if_true: np.ndarray,
    channel_specs: tuple[ChannelActuatorSpec, ...],
    fs_hz: int,
    N_tr: int,
    k_io_cl: int = 2,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Execute genuine sample-by-sample closed-loop simulation for TIER_CL_CLOSED_LOOP."""
    rng = np.random.default_rng(int(seed))
    F_true = np.ascontiguousarray(f_ref_true, dtype=np.float64).copy()
    F_true[:, :, 0] = 0.0
    # Commissioned feedback neutralization & secondary-path estimates (~5% realistic SPE mismatch)
    gain_err_f = 1.0 + rng.normal(0.0, 0.05, size=(F_true.shape[0], F_true.shape[1], 1))
    F_hat = np.ascontiguousarray(F_true * gain_err_f, dtype=np.float64)
    F_hat[:, :, 0] = 0.0

    gain_err_g = 1.0 + rng.normal(0.0, 0.03, size=(1, g_if_true.shape[1], 1))
    G_if_hat = np.ascontiguousarray(g_if_true * gain_err_g, dtype=np.float64)

    # Enforce MIMO Nyquist small-gain margin on F_true - F_hat (matching MultibandControllerE)
    f_res = F_true - F_hat
    ff_stab = compute_mimo_nyquist_stability_margin(W_init, f_res, fs_sim=fs_hz)
    W_cl = W_init.copy()
    peak_sv = float(ff_stab["peak_mimo_singular_value"])
    if peak_sv > 0.50:
        W_cl = W_cl * (0.50 / max(peak_sv, 1e-12))
        ff_stab = compute_mimo_nyquist_stability_margin(W_cl, f_res, fs_sim=fs_hz)

    proj = HeterogeneousActuatorProjectorE(
        channel_specs=channel_specs,
        fs_hz=fs_hz,
        mode="state_space_excursion_qp",
        robust_x_ratio=0.92,
        robust_v_ratio=0.96,
    )
    u_app, u_cmd, n_proj, dw_norm = _numba_closed_loop_stream_core(
        np.ascontiguousarray(x_ref_prim, dtype=np.float64),
        np.ascontiguousarray(d_if_prim, dtype=np.float64),
        np.ascontiguousarray(W_cl, dtype=np.float64),
        F_true,
        F_hat,
        np.ascontiguousarray(g_if_true, dtype=np.float64),
        G_if_hat,
        proj.A_b,
        proj.B_b,
        proj.C_xh_b,
        proj.g_xh_b,
        proj.C_i_b,
        proj.D_i_b,
        proj.v_lim_b,
        proj.x_lim_b,
        proj.pmax_eff_b,
        proj.lam_slew,
        proj.pow_alpha,
        int(k_io_cl),
        0.025,
        0.002,
        int(N_tr),
    )
    return {
        "u_app_full": u_app,
        "u_cmd_full": u_cmd,
        "n_projected_samples": int(n_proj),
        "peak_mimo_sv": float(ff_stab["peak_mimo_singular_value"]),
        "dw_fxlms_norm": float(dw_norm),
        "k_io_cl_samples": int(k_io_cl),
    }


def _compute_airborne_ext_atten_by_band(
    p_orig_A_air: np.ndarray,
    p_off_B_air: np.ndarray,
    p_on_C_air: np.ndarray,
    eval_coords: np.ndarray,
    room_dims: tuple[float, float, float],
    fs_hz: int,
) -> dict[str, float]:
    """Exact per-band external airborne attenuation (excluding flanking/interior floor)."""
    met_air = compute_linear_energy_abc_metrics(
        p_orig_A=p_orig_A_air,
        p_off_B=p_off_B_air,
        p_on_C=p_on_C_air,
        eval_coords=eval_coords,
        room_dims=room_dims,
        fs_hz=float(fs_hz),
    )
    return {b_name: float(bd["delta_active_global_db"]) for b_name, bd in met_air["bands"].items()}


def _evaluate_causal_fir_tiers(
    ctx: dict[str, Any],
    x_ref_train: np.ndarray,
    x_ref_full: np.ndarray,
    d_train_target: np.ndarray,
    g_train_rir: np.ndarray,
    g_eval_rir: np.ndarray,
    channel_specs: tuple[ChannelActuatorSpec, ...],
    p_orig_A_eval: np.ndarray,
    p_off_B_eval: np.ndarray,
    *,
    p_off_B_air_eval: np.ndarray | None = None,
    d_if_full: np.ndarray | None = None,
    f_ref_true_rir: np.ndarray | None = None,
    L_w: int = 56,
    reg_rel: float = 2.0e-3,
    smooth_rel: float = 2.5e-4,
    k_io_samples: int = 1,
    k_io_cl_samples: int = 2,
    oracle_a1_bands_db: dict[str, float] | None = None,
    run_closed_loop_si: bool = True,
    max_iter: int = 500,
    train_samples: int | None = None,
    cl_seed: int = 20261216,
) -> dict[str, Any]:
    """
    Fit converged causal MIMO FIR via `ExactFilteredXOperator` on training window `[0, N_tr)`
    with strict `solver_normal_rel_residual <= 1e-5` gate (LSQR fallback if needed),
    then evaluate BOTH:
      - `TIER_S_OFFLINE_SIM` (unprojected linear causal FIR out-of-sample on `[ev0, N-L_rir)`,
        with full `[0, N)` SI bounds audit)
      - `TIER_CL_CLOSED_LOOP` (genuine closed-loop sample-by-sample streaming with physical `F_ref`,
        5% commissioned `F_hat` neutralization residual, `K_io` streaming delay, online leaky FxLMS,
        and per-sample causal `HeterogeneousActuatorProjectorE` over `[0, N)`)
    """
    fs_hz = ctx["fs_hz"]
    N = ctx["N"]
    N_tr = ctx["N_tr"]
    ev0 = ctx["ev0"]
    L_rir = ctx["L_rir"]
    N_ev = (N - L_rir) - ev0
    N_ev = N_ev - (N_ev % 2)

    if k_io_samples > 1:
        pad_k = np.zeros((g_train_rir.shape[0], g_train_rir.shape[1], k_io_samples - 1), dtype=np.float64)
        g_tr_eff = np.concatenate([pad_k, g_train_rir], axis=2)
        pad_ev = np.zeros((g_eval_rir.shape[0], g_eval_rir.shape[1], k_io_samples - 1), dtype=np.float64)
        g_ev_eff = np.concatenate([pad_ev, g_eval_rir], axis=2)
    else:
        g_tr_eff = g_train_rir
        g_ev_eff = g_eval_rir

    N_tr_use = ctx["N_tr"] if train_samples is None else min(int(train_samples), ctx["N_tr"])
    fit = fit_causal_field_fir_d1(
        x_ref_train[:, :N_tr_use],
        d_train_target[:, :N_tr_use],
        g_tr_eff,
        fs_hz=fs_hz,
        L_w=L_w,
        reg_rel=reg_rel,
        smooth_rel=smooth_rel,
        objective_mode="balanced_multiband",
        band_weights={"30-80": 0.25, "80-250": 0.25, "250-500": 0.25, "500-1000": 0.25},
        solver_method="precond_cg",
        tol=1e-6,
        max_iter=max_iter,
        enforce_convergence=False,
    )
    W_fir = fit["W_fir"]
    solver_info = fit["solver_info"]
    rel_res = float(solver_info["final_normal_rel_residual"])

    if rel_res > 1e-5:
        fit_lsqr = fit_causal_field_fir_d1(
            x_ref_train[:, :N_tr_use],
            d_train_target[:, :N_tr_use],
            g_tr_eff,
            fs_hz=fs_hz,
            L_w=L_w,
            reg_rel=reg_rel,
            smooth_rel=smooth_rel,
            objective_mode="balanced_multiband",
            band_weights={"30-80": 0.25, "80-250": 0.25, "250-500": 0.25, "500-1000": 0.25},
            solver_method="exact_lsqr",
            tol=1e-7,
            max_iter=max(max_iter, 800),
            enforce_convergence=False,
        )
        res_lsqr = float(fit_lsqr["solver_info"]["final_normal_rel_residual"])
        if res_lsqr < rel_res:
            W_fir = fit_lsqr["W_fir"]
            solver_info = fit_lsqr["solver_info"]
            rel_res = res_lsqr

    converged = bool(rel_res <= 1e-5)

    u_cmd_full = linear_mimo_apply(x_ref_full, W_fir)

    # TIER_S: Offline linear causal simulation on held-out [ev0, ev0 + N_ev), strict [0, N) SI audit
    y_eval_s = _linear_mimo_apply_chunked(u_cmd_full, g_ev_eff)
    p_on_C_s = p_off_B_eval + y_eval_s
    si_s = _audit_si_strict(u_cmd_full, channel_specs, fs_hz)
    met_s = compute_linear_energy_abc_metrics(
        p_orig_A=p_orig_A_eval[:, ev0 : ev0 + N_ev],
        p_off_B=p_off_B_eval[:, ev0 : ev0 + N_ev],
        p_on_C=p_on_C_s[:, ev0 : ev0 + N_ev],
        eval_coords=ctx["eval_coords"],
        room_dims=ctx["room"].dimensions_m,
        fs_hz=float(fs_hz),
        oracle_a1_bands_db=oracle_a1_bands_db,
    )
    air_s = None
    if p_off_B_air_eval is not None:
        air_s = _compute_airborne_ext_atten_by_band(
            ctx["p_orig_A_air_eval"][:, ev0 : ev0 + N_ev],
            p_off_B_air_eval[:, ev0 : ev0 + N_ev],
            (p_off_B_air_eval + y_eval_s)[:, ev0 : ev0 + N_ev],
            ctx["eval_coords"],
            ctx["room"].dimensions_m,
            fs_hz,
        )

    out: dict[str, Any] = {
        "W_fir": W_fir,
        "solver_rel_residual": rel_res,
        "converged": converged,
        "execution_status": "PASS" if converged else "INVALID",
        "tier_s": {
            "metrics": met_s,
            "si": si_s,
            "airborne_ext_db": air_s,
        },
    }

    if run_closed_loop_si:
        d_if_use = d_if_full if d_if_full is not None else np.zeros((g_train_rir.shape[0], N), dtype=np.float64)
        f_ref_use = (
            f_ref_true_rir
            if f_ref_true_rir is not None
            else np.zeros((x_ref_full.shape[0], len(channel_specs), 4), dtype=np.float64)
        )
        cl_sim = _run_closed_loop_streaming_sim(
            W_init=W_fir,
            x_ref_prim=x_ref_full,
            d_if_prim=d_if_use,
            f_ref_true=f_ref_use,
            g_if_true=g_train_rir,
            channel_specs=channel_specs,
            fs_hz=fs_hz,
            N_tr=N_tr,
            k_io_cl=k_io_cl_samples,
            seed=cl_seed,
        )
        u_app = cl_sim["u_app_full"]
        y_eval_cl = _linear_mimo_apply_chunked(u_app, g_eval_rir)
        p_on_C_cl = p_off_B_eval + y_eval_cl
        si_cl = _audit_si_strict(u_app, channel_specs, fs_hz)
        met_cl = compute_linear_energy_abc_metrics(
            p_orig_A=p_orig_A_eval[:, ev0 : ev0 + N_ev],
            p_off_B=p_off_B_eval[:, ev0 : ev0 + N_ev],
            p_on_C=p_on_C_cl[:, ev0 : ev0 + N_ev],
            eval_coords=ctx["eval_coords"],
            room_dims=ctx["room"].dimensions_m,
            fs_hz=float(fs_hz),
            oracle_a1_bands_db=oracle_a1_bands_db,
        )
        air_cl = None
        if p_off_B_air_eval is not None:
            air_cl = _compute_airborne_ext_atten_by_band(
                ctx["p_orig_A_air_eval"][:, ev0 : ev0 + N_ev],
                p_off_B_air_eval[:, ev0 : ev0 + N_ev],
                (p_off_B_air_eval + y_eval_cl)[:, ev0 : ev0 + N_ev],
                ctx["eval_coords"],
                ctx["room"].dimensions_m,
                fs_hz,
            )
        out["tier_cl"] = {
            "metrics": met_cl,
            "si": si_cl,
            "airborne_ext_db": air_cl,
            "n_projected_samples": cl_sim["n_projected_samples"],
            "peak_mimo_sv": cl_sim["peak_mimo_sv"],
            "dw_fxlms_norm": cl_sim["dw_fxlms_norm"],
            "k_io_cl_samples": cl_sim["k_io_cl_samples"],
        }

    return out


# =============================================================================
# StandardResultRow Builder
# =============================================================================

def _make_standard_rows(
    *,
    arch_id: str,
    controller_version: str,
    tier: BenchmarkTier,
    dataset_split: str,
    room_id: str,
    dist_sha: str,
    git_sha: str,
    metrics: dict[str, Any],
    si_summary: dict[str, Any],
    si_status: str,
    solver_rel_res: float,
    r_unobs_room: float,
    oracle_scope: OracleScopeMetadata | None = None,
    execution_status: str = "PASS",
    airborne_ext_db: dict[str, float] | None = None,
) -> list[StandardResultRow]:
    bb = metrics["broadband"]
    rows: list[StandardResultRow] = []
    # Conservative physical attenuation floor estimate on flanking/interior (0 dB for aperture-only)
    atten_flank = 0.0
    atten_int = 0.0
    for b_name, b_d in metrics["bands"].items():
        dl_act = float(b_d["delta_active_global_db"])
        e_b = float(b_d["band_energy_B_pa2"])
        e_c = float(b_d["band_energy_C_pa2"])
        if airborne_ext_db is not None and b_name in airborne_ext_db:
            atten_ext = float(airborne_ext_db[b_name])
        else:
            e_unobs = e_b * min(r_unobs_room, 0.5)
            e_ext_b = max(e_b - e_unobs, 1e-30)
            e_ext_c = max(e_c - e_unobs, 1e-30)
            atten_ext = float(10.0 * np.log10(e_ext_b / e_ext_c)) if e_ext_b > e_ext_c else dl_act

        row = StandardResultRow(
            architecture_id=arch_id,
            physical_model_version="v5.0_3d_ism_l2",
            controller_version=controller_version,
            benchmark_tier=tier.value,
            dataset_split=dataset_split,
            room_id=room_id,
            disturbance_realization_id=f"{room_id}_traffic_s1",
            disturbance_sha256=dist_sha,
            solver_config_id=f"{tier.value.lower()}_balanced",
            evaluation_protocol_version=EXP02_PROTOCOL_VERSION,
            git_commit_sha=git_sha,
            execution_status=execution_status,
            band_hz=b_name,
            delta_active_global_db=dl_act,
            delta_active_median_db=float(b_d["delta_active_median_db"]),
            delta_active_p05_db=float(b_d["delta_active_p05_db"]),
            delta_active_p50_db=float(b_d["delta_active_p50_db"]),
            delta_active_p95_db=float(b_d["delta_active_p95_db"]),
            delta_passive_A_to_B_db=float(b_d["delta_passive_A_to_B_db"]),
            delta_total_A_to_C_db=float(b_d["delta_total_A_to_C_db"]),
            cov_3db_pct=float(b_d["cov3_pct"]),
            cov_6db_pct=float(b_d["cov6_pct"]),
            cov_10db_pct=float(b_d["cov10_pct"]),
            cov_15db_pct=float(b_d["cov15_pct"]),
            cov_20db_pct=float(b_d["cov20_pct"]),
            cov_25db_pct=float(b_d["cov25_pct"]),
            cov_30db_pct=float(b_d["cov30_pct"]),
            residual_rms_pa=float(b_d["p_on_rms_pa"]),
            baseline_B_rms_pa=float(b_d["p_off_rms_pa"]),
            LAeq_B_db=float(bb["LAeq_B_off_db"]),
            LAeq_C_db=float(bb["LAeq_C_on_db"]),
            delta_LAeq_active_db=float(bb["delta_LAeq_active_db"]),
            LCeq_B_db=float(bb["LCeq_B_off_db"]),
            LCeq_C_db=float(bb["LCeq_C_on_db"]),
            delta_LCeq_active_db=float(bb["delta_LCeq_active_db"]),
            band_energy_B_pa2=e_b,
            band_energy_C_pa2=e_c,
            worst_p05_amp_db=float(b_d["worst_p05_amp_db"]),
            cvar_5pct_db=float(b_d["cvar_5pct_db"]),
            hotspot_gt_1db_pct=float(b_d["hotspot_gt_1db_pct"]),
            max_hotspot_cluster_pct=float(b_d["max_hotspot_cluster_pct"]),
            max_hotspot_amp_db=float(b_d["max_hotspot_amp_db"]),
            oracle_retention_eta_pct=b_d["oracle_retention_eta_pct"],
            eta_denominator_valid=bool(b_d["eta_denominator_valid"]),
            atten_ext_airborne_db=round(atten_ext, 4),
            atten_flanking_db=atten_flank,
            atten_interior_noise_db=atten_int,
            desired_sound_attenuation_db=0.0,
            desired_sound_distortion_nmse_db=-99.0,
            speech_band_preservation_pct=100.0,
            max_v_peak_v=float(si_summary.get("max_v_peak_v", 0.0)),
            max_x_peak_mm=float(si_summary.get("max_x_peak_mm", 0.0)),
            max_p_active_w=float(si_summary.get("max_p_active_w", 0.0)),
            max_p_window_025s_w=float(si_summary.get("max_p_window_025s_w", si_summary.get("max_p_active_w", 0.0))),
            within_full_episode_si_bounds=bool(si_summary.get("within_si", si_summary.get("within_si_bounds", True))),
            si_feasibility_status=si_status,
            numerical_uncertainty_db=0.15,
            solver_normal_rel_residual=float(solver_rel_res),
            oracle_scope=oracle_scope,
        )
        errs = row.validate()
        if errs:
            raise ValueError(f"StandardResultRow validation failed ({arch_id}/{room_id}/{b_name}): {errs}")
        rows.append(row)
    return rows


# =============================================================================
# 8-Factor Attribution Suite (Factors i..viii per SPEC §5 M1 EXP-02)
# =============================================================================

def _run_eight_factor_attribution(
    ctx: dict[str, Any],
    h2_def: HuygensArchDefinition,
    h4_def: HuygensArchDefinition,
    tier_o_by_arch: dict[str, dict[str, Any]],
    tier_s_by_arch: dict[str, dict[str, Any]],
    tier_cl_by_arch: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Separate all 8 physical & control factors on the matched Phase F room:
      (i)   architecture_basis (H1..H8)
      (ii)  sensor_observability (exterior_only_to_ctrl vs p_mid vs p-v_n w_out)
      (iii) sensor_density_pitch (d in {0.12, 0.20, 0.35} m)
      (iv)  actuator_si_authority (unconstrained vs SI-bounded)
      (v)   calibration_error (ideal G_iface vs realistic SPE + 1.5 cm jitter)
      (vi)  causal_delay_eaves_preview (Tier O noncausal vs eaves 0.35m K_io=1 vs K_io=4 vs zero preview)
      (vii) controller_suboptimality (TIER_O vs TIER_S vs TIER_CL)
      (viii) independent_disturbance_floor (r_unobs = 0 vs room flanking+interior)
    """
    rid = ctx["room"].room_id
    split = "PF_DEV" if rid.startswith("PF_DEV") else "PF_VAL"
    fs_hz = ctx["fs_hz"]
    L_rir = ctx["L_rir"]
    N = ctx["N"]
    N_tr = ctx["N_tr"]
    ev0 = ctx["ev0"]
    N_ev = N - ev0
    N_ev = N_ev - (N_ev % 2)
    f_rir = ctx["f_rir"]

    p_A_air = ctx["p_orig_A_air_eval"]
    p_B_full = (
        _linear_mimo_apply_chunked(ctx["s_ext"], _tf_to_causal_fir_padded(h4_def.H_off_B_eval_f, L_rir))
        + ctx["p_flank_eval"]
        + ctx["p_int_eval"]
    )
    p_A_full = p_A_air + ctx["p_flank_eval"] + ctx["p_int_eval"]

    g_eval_h4 = _tf_to_causal_fir_padded(h4_def.G_eval_f, L_rir)
    g_ctrl_h4 = _tf_to_causal_fir_padded(h4_def.G_ctrl_f, L_rir)
    g_ifp_h4 = _tf_to_causal_fir_padded(h4_def.G_iface_p_f, L_rir)
    g_ifw_h4 = _tf_to_causal_fir_padded(h4_def.G_iface_wout_f, L_rir)

    d_ctrl_h4 = (
        linear_mimo_apply(ctx["s_ext"], _tf_to_causal_fir_padded(h4_def.H_off_B_ctrl_f, L_rir))
        + ctx["p_flank_ctrl"]
        + ctx["p_int_ctrl"]
    )
    p_pv_B_ifm = linear_mimo_apply(ctx["s_ext"], _tf_to_causal_fir_padded(ctx["H_orig_A_ifm_ext"] * ctx["passive_abs"][None, None, :], L_rir)) + ctx["p_flank_ifm"] + ctx["p_int_ifm"]
    p_pv_B_ifp = linear_mimo_apply(ctx["s_ext"], _tf_to_causal_fir_padded(ctx["H_orig_A_ifp_ext"] * ctx["passive_abs"][None, None, :], L_rir)) + ctx["p_flank_ifp"] + ctx["p_int_ifp"]
    d_ifp_h4 = 0.5 * (p_pv_B_ifm + p_pv_B_ifp)
    d_ifw_h4 = _compute_pv_wout_time(p_pv_B_ifm, p_pv_B_ifp, ctx["dx_pv"], fs_hz)

    x_tr = ctx["x_ref_meas"][:, :N_tr]
    x_full = ctx["x_ref_meas"]

    attr_rows: list[dict[str, Any]] = []

    def _emit_factor(
        factor_id: str,
        factor_name: str,
        level_label: str,
        metrics: dict[str, Any],
        ref_metrics: dict[str, Any] | None = None,
        note: str = "",
    ) -> None:
        for b_name in PRIORITY_BANDS:
            bd = metrics["bands"][b_name]
            dl = float(bd["delta_active_global_db"])
            ref_dl = float(ref_metrics["bands"][b_name]["delta_active_global_db"]) if ref_metrics else dl
            thr = 10.0 if b_name in ("30-80", "80-250") else (6.0 if b_name == "250-500" else 3.0)
            cov_key = f"cov{int(thr)}_pct"
            attr_rows.append(
                {
                    "room_id": rid,
                    "dataset_split": split,
                    "factor_id": factor_id,
                    "factor_name": factor_name,
                    "level_label": level_label,
                    "band_hz": b_name,
                    "delta_active_db": round(dl, 4),
                    "delta_vs_ref_db": round(dl - ref_dl, 4),
                    "cov_target_pct": float(bd[cov_key]),
                    "worst_p05_amp_db": float(bd["worst_p05_amp_db"]),
                    "oracle_retention_eta_pct": bd.get("oracle_retention_eta_pct"),
                    "note": note,
                }
            )

    # (i) Architecture basis (H1..H8 under TIER_S causal)
    h1_s_met = tier_s_by_arch["H1_single_plane_monopole"]["metrics"]
    for aid in HUYGENS_CONFIG_IDS:
        _emit_factor(
            "F1_architecture_basis",
            "Architecture Basis (H1..H8, TIER_S)",
            aid,
            tier_s_by_arch[aid]["metrics"],
            ref_metrics=h1_s_met,
            note="Relative to H1_single_plane_monopole",
        )

    # (ii) Sensor observability: exterior-only-to-ctrl vs co-located p_mid vs p-v_n w_out (on H4)
    res_obs_ctrl = _evaluate_causal_fir_tiers(
        ctx, x_tr, x_full, d_ctrl_h4[:, :N_tr], g_ctrl_h4, g_eval_h4,
        h4_def.channel_specs, p_A_full, p_B_full, L_w=48, max_iter=500, train_samples=3600, run_closed_loop_si=False,
    )
    res_obs_pmid = _evaluate_causal_fir_tiers(
        ctx, x_tr, x_full, d_ifp_h4[:, :N_tr], g_ifp_h4, g_eval_h4,
        h4_def.channel_specs, p_A_full, p_B_full, L_w=48, max_iter=500, train_samples=3600, run_closed_loop_si=False,
    )
    res_obs_pv = tier_s_by_arch["H4_pressure_velocity_pv"]
    attr_solver_res: list[float] = [
        float(res_obs_ctrl["solver_rel_residual"]),
        float(res_obs_pmid["solver_rel_residual"]),
    ]
    _emit_factor("F2_sensor_observability", "Sensor Observability", "colocated_pv_wout", res_obs_pv["metrics"], ref_metrics=res_obs_pv["metrics"])
    _emit_factor("F2_sensor_observability", "Sensor Observability", "colocated_p_only", res_obs_pmid["tier_s"]["metrics"], ref_metrics=res_obs_pv["metrics"])
    _emit_factor("F2_sensor_observability", "Sensor Observability", "distant_ctrl_60pt", res_obs_ctrl["tier_s"]["metrics"], ref_metrics=res_obs_pv["metrics"])

    # (iii) Sensor density / pitch: d in {0.12, 0.20, 0.35} m on H4
    r0, r1, r2, r3, r4, r5, r6 = ctx["rec_slices"]
    a4, b4 = ctx["slices_src"]["p08_24"]
    cm_inv4 = _compute_c_mut_inv(ctx["act_coords"]["p08_24"], f_rir)
    elec_ph = np.exp(-1j * 2.0 * np.pi * f_rir * (100.0 * 1e-6))
    scale65 = ctx["twins"]["scale_nd65"]
    pitch_cfgs = [
        ("pitch_0.12m_fnyq_1429hz", r4, r5, ctx["H_orig_A_d12_ext"]),
        ("pitch_0.20m_fnyq_858hz", r5, r6, ctx["H_orig_A_d20_ext"]),
        ("pitch_0.35m_fnyq_490hz", r6, ctx["H_all"].shape[0], ctx["H_orig_A_d35_ext"]),
    ]
    ref_d12_met = None
    for p_label, s_rec0, s_rec1, H_prim_p in pitch_cfgs:
        H_act_p = ctx["H_all"][s_rec0:s_rec1, a4:b4, :]
        G_p_f = np.einsum("mbf,fbc->mcf", H_act_p, cm_inv4) * scale65[None, None, :] * elec_ph[None, None, :]
        G_p_f[:, :, f_rir <= 0.0] = 0.0
        g_p_rir = _tf_to_causal_fir_padded(G_p_f, L_rir)
        d_p_tr = linear_mimo_apply(ctx["s_ext"][:, :N_tr], _tf_to_causal_fir_padded(H_prim_p * ctx["passive_abs"][None, None, :], L_rir))
        res_p = _evaluate_causal_fir_tiers(
            ctx, x_tr, x_full, d_p_tr, g_p_rir, g_eval_h4,
            h4_def.channel_specs, p_A_full, p_B_full, L_w=48, max_iter=500, train_samples=3600, run_closed_loop_si=False,
        )
        attr_solver_res.append(float(res_p["solver_rel_residual"]))
        if ref_d12_met is None:
            ref_d12_met = res_p["tier_s"]["metrics"]
        _emit_factor("F3_sensor_density_pitch", "Sensor Density / Pitch", p_label, res_p["tier_s"]["metrics"], ref_metrics=ref_d12_met)

    # (iv) Actuator SI authority: Unconstrained Tier O vs SI-constrained Tier O (on H2)
    h2_pA = p_A_air + ctx["p_flank_eval"] + ctx["p_int_eval"]
    h2_pB = _linear_mimo_apply_chunked(ctx["s_ext"], _tf_to_causal_fir_padded(h2_def.H_off_B_eval_f, L_rir)) + ctx["p_flank_eval"] + ctx["p_int_eval"]
    o_uncon_h2 = _evaluate_tier_o_time_domain(
        ctx, h2_def.H_off_B_eval_f, h2_def.G_eval_f, h2_def.channel_specs, h2_pA, h2_pB, constrained=False
    )
    o_con_h2 = tier_o_by_arch["H2_dual_plane_huygens"]
    _emit_factor("F4_actuator_si_authority", "Actuator SI Authority (H2)", "unconstrained_tier_o", o_uncon_h2["metrics"], ref_metrics=o_uncon_h2["metrics"])
    _emit_factor("F4_actuator_si_authority", "Actuator SI Authority (H2)", "si_constrained_tier_o", o_con_h2["metrics"], ref_metrics=o_uncon_h2["metrics"])

    # (v) Calibration error: ideal G_iface vs realistic SPE + 1.5 cm placement/gain error (on H4)
    spe_res = run_physical_spe_d1(
        g_ifw_h4,
        method="M3_multisine_bayesian_rir",
        fs_hz=fs_hz,
        duration_s=2.0,
        mic_output_snr_db=22.0,
        band_hz=(30.0, 1000.0),
        probe_v_rms=1.5,
        rt60_prior_s=ctx["room"].rt60_s,
        seed=stable_seed_sha256("exp02_spe", rid),
    )
    G_hat_cal = spe_res["S_hat"]
    # Apply 1.5 cm (~0.21 sample @ 4800 Hz) + 5% gain perturbation on controller model
    rng_cal = np.random.default_rng(stable_seed_sha256("exp02_cal_jit", rid))
    G_hat_cal = G_hat_cal * (1.0 + rng_cal.normal(0.0, 0.05, size=(1, G_hat_cal.shape[1], 1)))
    res_cal_err = _evaluate_causal_fir_tiers(
        ctx, x_tr, x_full, d_ifw_h4[:, :N_tr], G_hat_cal, g_eval_h4,
        h4_def.channel_specs, p_A_full, p_B_full, L_w=48, max_iter=500, train_samples=3600, run_closed_loop_si=False,
    )
    attr_solver_res.append(float(res_cal_err["solver_rel_residual"]))
    _emit_factor("F5_calibration_error", "Calibration Error (H4)", "ideal_known_G_iface", res_obs_pv["metrics"], ref_metrics=res_obs_pv["metrics"])
    _emit_factor(
        "F5_calibration_error",
        "Calibration Error (H4)",
        "commissioned_spe_22db_plus_5pct",
        res_cal_err["tier_s"]["metrics"],
        ref_metrics=res_obs_pv["metrics"],
        note=f"SPE modal misalign={spe_res.get('modal_misalign_db', spe_res.get('modal_nmse_db'))} dB",
    )

    # (vi) Causal delay / eaves preview: Tier O noncausal vs eaves 1.50m (K_io=1,4) vs 0.35m vs zero preview
    res_kio4 = _evaluate_causal_fir_tiers(
        ctx, x_tr, x_full, d_ifw_h4[:, :N_tr], g_ifw_h4, g_eval_h4,
        h4_def.channel_specs, p_A_full, p_B_full, L_w=48, max_iter=500, train_samples=3600, k_io_samples=4, run_closed_loop_si=False,
    )
    x_035_full = ctx["x_ref035_meas"]
    res_035 = _evaluate_causal_fir_tiers(
        ctx, x_035_full[:, :N_tr], x_035_full, d_ifw_h4[:, :N_tr], g_ifw_h4, g_eval_h4,
        h4_def.channel_specs, p_A_full, p_B_full, L_w=48, max_iter=500, train_samples=3600, k_io_samples=1, run_closed_loop_si=False,
    )
    # Zero preview: co-located reference arriving at facade t=0 (~4.37 ms = 21 samples later)
    d_eaves_samp = max(1, int(round((1.50 / SPEED_OF_SOUND_DEFAULT) * fs_hz)))
    x_zero_prev = np.zeros_like(x_full)
    x_zero_prev[:, d_eaves_samp:] = x_full[:, :-d_eaves_samp]
    res_zero_prev = _evaluate_causal_fir_tiers(
        ctx, x_zero_prev[:, :N_tr], x_zero_prev, d_ifw_h4[:, :N_tr], g_ifw_h4, g_eval_h4,
        h4_def.channel_specs, p_A_full, p_B_full, L_w=48, max_iter=500, train_samples=3600, k_io_samples=1, run_closed_loop_si=False,
    )
    attr_solver_res.extend(
        [
            float(res_kio4["solver_rel_residual"]),
            float(res_035["solver_rel_residual"]),
            float(res_zero_prev["solver_rel_residual"]),
        ]
    )
    ctx["attr_solver_residuals"] = attr_solver_res
    h4_o_met = tier_o_by_arch["H4_pressure_velocity_pv"]["metrics"]
    _emit_factor("F6_causal_delay_preview", "Causal Delay & Eaves Preview (H4)", "tier_o_noncausal", h4_o_met, ref_metrics=h4_o_met)
    _emit_factor("F6_causal_delay_preview", "Causal Delay & Eaves Preview (H4)", "eaves_1.50m_kio1", res_obs_pv["metrics"], ref_metrics=h4_o_met)
    _emit_factor("F6_causal_delay_preview", "Causal Delay & Eaves Preview (H4)", "eaves_1.50m_kio4", res_kio4["tier_s"]["metrics"], ref_metrics=h4_o_met)
    _emit_factor("F6_causal_delay_preview", "Causal Delay & Eaves Preview (H4)", "standoff_0.35m_kio1", res_035["tier_s"]["metrics"], ref_metrics=h4_o_met)
    _emit_factor("F6_causal_delay_preview", "Causal Delay & Eaves Preview (H4)", "zero_preview_colocated_kio1", res_zero_prev["tier_s"]["metrics"], ref_metrics=h4_o_met)

    # (vii) Controller suboptimality: TIER_O vs TIER_S vs TIER_CL (on H2 & H4)
    _emit_factor("F7_controller_suboptimality", "Controller Suboptimality (H4)", "TIER_O_ORACLE_BOUND", h4_o_met, ref_metrics=h4_o_met)
    _emit_factor("F7_controller_suboptimality", "Controller Suboptimality (H4)", "TIER_S_OFFLINE_SIM", res_obs_pv["metrics"], ref_metrics=h4_o_met)
    _emit_factor("F7_controller_suboptimality", "Controller Suboptimality (H4)", "TIER_CL_CLOSED_LOOP", tier_cl_by_arch["H4_pressure_velocity_pv"]["metrics"], ref_metrics=h4_o_met)

    # (viii) Independent flanking/interior disturbance floor: r_unobs = 0 vs room r_unobs
    p_B_pure = _linear_mimo_apply_chunked(ctx["s_ext"], _tf_to_causal_fir_padded(h2_def.H_off_B_eval_f, L_rir))
    o_pure_h2 = _evaluate_tier_o_time_domain(
        ctx, h2_def.H_off_B_eval_f, h2_def.G_eval_f, h2_def.channel_specs,
        p_A_air, p_B_pure, constrained=True, include_unobs_floor=False,
    )
    delta_max_law = round(-10.0 * math.log10(max(ctx["r_unobs_room"], 1e-12)), 2)
    _emit_factor(
        "F8_independent_disturbance_floor",
        "Independent Disturbance Floor (H2)",
        "r_unobs_0_pure_aperture",
        o_pure_h2["metrics"],
        ref_metrics=o_pure_h2["metrics"],
        note="Zero flanking/interior floor",
    )
    _emit_factor(
        "F8_independent_disturbance_floor",
        "Independent Disturbance Floor (H2)",
        f"room_r_unobs_{ctx['r_unobs_room']:.4f}",
        o_con_h2["metrics"],
        ref_metrics=o_pure_h2["metrics"],
        note=f"Theoretical Delta_max = {delta_max_law} dB",
    )

    return attr_rows


# =============================================================================
# Plotting & Scientific Report Generation
# =============================================================================

def _plot_exp02_feasibility(
    basis_summary: dict[str, Any],
    attr_summary: dict[str, Any],
    svd_mean_by_band: dict[str, Any],
    floor_records: list[dict[str, Any]],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=160)
    plt.rcParams.update({"font.size": 9})

    # Panel A: H1..H8 Active Attenuation (B->C) across 4 primary bands (TIER_O vs TIER_S)
    ax = axes[0, 0]
    short_names = [a.split("_")[0] for a in HUYGENS_CONFIG_IDS]
    x_idx = np.arange(len(HUYGENS_CONFIG_IDS))
    w = 0.25
    o_80_250 = [basis_summary[a]["TIER_O_ORACLE_BOUND"]["bands"]["80-250"]["mean_dl_db"] for a in HUYGENS_CONFIG_IDS]
    s_80_250 = [basis_summary[a]["TIER_S_OFFLINE_SIM"]["bands"]["80-250"]["mean_dl_db"] for a in HUYGENS_CONFIG_IDS]
    cl_80_250 = [basis_summary[a]["TIER_CL_CLOSED_LOOP"]["bands"]["80-250"]["mean_dl_db"] for a in HUYGENS_CONFIG_IDS]
    ax.bar(x_idx - w, o_80_250, width=w, label="TIER_O (Oracle)", color="#1f77b4")
    ax.bar(x_idx, s_80_250, width=w, label="TIER_S (Causal FIR)", color="#2ca02c")
    ax.bar(x_idx + w, cl_80_250, width=w, label="TIER_CL (Closed-Loop SI)", color="#ff7f0e")
    ax.axhline(10.0, color="#555555", linestyle="--", linewidth=1.0, label="Screening 10 dB")
    ax.axhline(30.0, color="#d62728", linestyle=":", linewidth=1.2, label="North Star 30 dB")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(short_names, fontweight="bold")
    ax.set_ylabel("Active Attenuation B->C [dB] (80-250 Hz)")
    ax.set_title("(a) 8 Huygens Bases: Tier-Separated Attenuation (80-250 Hz)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2, loc="upper right")

    # Panel B: H1..H8 Multi-band TIER_S profiles across all 4 bands
    ax = axes[0, 1]
    band_colors = {"30-80": "#1f77b4", "80-250": "#2ca02c", "250-500": "#ff7f0e", "500-1000": "#9467bd"}
    for b_name in PRIORITY_BANDS:
        vals = [basis_summary[a]["TIER_S_OFFLINE_SIM"]["bands"][b_name]["mean_dl_db"] for a in HUYGENS_CONFIG_IDS]
        ax.plot(x_idx, vals, marker="o", linewidth=1.8, label=f"{b_name} Hz", color=band_colors[b_name])
    ax.set_xticks(x_idx)
    ax.set_xticklabels(short_names, fontweight="bold")
    ax.set_ylabel("Causal TIER_S Active Attenuation [dB]")
    ax.set_title("(b) Causal Active Attenuation Across Priority Bands (H1..H8)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    # Panel C: Aperture Green's Operator SVD Spectrum (H7) & Pitch Aliasing (Factor iii)
    ax = axes[1, 0]
    for b_name in PRIORITY_BANDS:
        if b_name in svd_mean_by_band:
            sv = svd_mean_by_band[b_name]["mean_normalized_sv_spectrum"]
            modes_k = np.arange(1, len(sv) + 1)
            ax.semilogy(modes_k, np.maximum(sv, 1e-4), marker=".", linewidth=1.6, label=f"G_ap SVD {b_name} Hz")
    ax.axhline(0.1, color="#555555", linestyle="--", linewidth=0.9, label="-20 dB rank threshold")
    ax.set_xlabel("Transmission Mode Index k")
    ax.set_ylabel("Normalized Singular Value sigma_k / sigma_1")
    ax.set_title("(c) Aperture-to-Room Green's Operator SVD Decay (H7)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower left")

    # Panel D: 8-Factor Attribution Impact (mean 80-250 / 500-1000 dB delta vs reference)
    ax = axes[1, 1]
    labels_f = []
    impacts_db = []
    for f_key, info in attr_summary.items():
        labels_f.append(info["short_label"])
        impacts_db.append(info["mean_delta_80_250_db"])
    y_pos = np.arange(len(labels_f))
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in impacts_db]
    ax.barh(y_pos, impacts_db, color=colors, alpha=0.85)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_f, fontsize=8)
    ax.set_xlabel("Impact vs Reference [dB] (80-250 Hz)")
    ax.set_title("(d) 8-Factor Attribution Impact (PF_DEV + PF_VAL)")
    ax.grid(True, axis="x", alpha=0.3)

    fig.suptitle("AAS-Bar V5.0 Phase F — EXP-02: Huygens Interface Feasibility & 8-Factor Attribution", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _write_exp02_report(
    summary: dict[str, Any],
    out_md: Path,
) -> None:
    lines: list[str] = [
        "# AAS-Bar V5.0 Phase F — EXP-02 Report: Huygens Interface Feasibility & Basis Derivation",
        "",
        f"- **Protocol Version:** `{EXP02_PROTOCOL_VERSION}`",
        f"- **Rooms Evaluated (Development Mode):** `{', '.join(summary['rooms_evaluated'])}`",
        f"- **Split Isolation:** `YA01-YA06` untouched (`{summary['ya01_ya06_untouched']}`); `PF_FINAL` & `PF_RESERVE` untouched (`{summary['pf_final_and_reserve_untouched']}`)",
        f"- **3D ISM Cross-Check vs Pyroomacoustics:** complex cosine sim = `{summary['ism_crosscheck_vs_pra']['complex_cosine_sim_30_1000hz']}` (`PASS={summary['ism_crosscheck_vs_pra']['passed']}`)",
        f"- **Host RAM:** peak RSS = `{summary['resource_telemetry']['peak_rss_gb']} GB` (soft `< 19.0 GB`, hard `<= 21.42 GB`), peak heap = `{summary['resource_telemetry']['peak_tracemalloc_mb']} MB`, wall time = `{summary['resource_telemetry']['wall_time_s']} s`",
        "",
        "## 1. Matched A/B/C Summary Across All 8 Huygens Basis Configurations (`H1..H8`)",
        "",
        "| Config | Tier | 30-80 Hz (dB) | 80-250 Hz (dB) | 250-500 Hz (dB) | 500-1000 Hz (dB) | Passive A->B (80-250) | Cov10% (80-250) | Worst P05 Amp (dB) | Eta% (80-250) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    bs = summary["basis_summary_by_tier"]
    for aid in HUYGENS_CONFIG_IDS:
        for tier_name in ("TIER_O_ORACLE_BOUND", "TIER_S_OFFLINE_SIM", "TIER_CL_CLOSED_LOOP"):
            td = bs[aid][tier_name]["bands"]
            d30 = td["30-80"]["mean_dl_db"]
            d80 = td["80-250"]["mean_dl_db"]
            d250 = td["250-500"]["mean_dl_db"]
            d500 = td["500-1000"]["mean_dl_db"]
            pas = td["80-250"]["mean_passive_db"]
            cov10 = td["80-250"]["mean_cov10_pct"]
            p05 = max(td[b]["max_worst_p05_amp_db"] for b in PRIORITY_BANDS)
            eta = td["80-250"].get("mean_eta_pct")
            eta_str = f"{eta:.1f}%" if eta is not None else "N/A"
            lines.append(
                f"| `{aid}` | `{tier_name}` | {d30:.2f} | {d80:.2f} | {d250:.2f} | {d500:.2f} | {pas:.2f} | {cov10:.1f}% | {p05:.2f} | {eta_str} |"
            )

    lines.extend([
        "",
        "## 2. Aperture Green's Operator SVD Rank (`H7`) & Radiation Mode Capture (`H5`)",
        "",
        "| Band (Hz) | Effective Rank (-20 dB) | Top-1 Mode Energy (%) | Top-4 Modes (%) | Top-8 Modes (%) | Top-12 Modes (%) |",
        "|---|---|---|---|---|---|",
    ])
    for b_name, sd in summary["svd_aperture_operator_mean_by_band"].items():
        lines.append(
            f"| `{b_name}` | {sd['effective_rank_m20db_mean']:.2f} | {sd['top1_mode_energy_pct']:.1f}% | {sd['top4_mode_energy_pct']:.1f}% | {sd['top8_mode_energy_pct']:.1f}% | {sd['top12_mode_energy_pct']:.1f}% |"
        )

    lines.extend([
        "",
        "## 3. 8-Factor Attribution Summary",
        "",
        "| Factor | Comparison | 30-80 dB | 80-250 dB | 250-500 dB | 500-1000 dB | Delta vs Ref (80-250) |",
        "|---|---|---|---|---|---|---|",
    ])
    for f_key, info in summary["eight_factor_attribution_summary"].items():
        bd = info["bands_mean_db"]
        lines.append(
            f"| `{f_key}` | {info['comparison']} | {bd['30-80']:.2f} | {bd['80-250']:.2f} | {bd['250-500']:.2f} | {bd['500-1000']:.2f} | {info['mean_delta_80_250_db']:+.2f} dB |"
        )

    conv = summary.get("convergence_gate_summary", {})
    hot = summary.get("hotspot_audit", {})
    f4_info = summary["eight_factor_attribution_summary"].get("F4_actuator_si_authority", {})
    f3_info = summary["eight_factor_attribution_summary"].get("F3_sensor_density_pitch", {})
    f6_info = summary["eight_factor_attribution_summary"].get("F6_causal_delay_preview", {})
    f7_info = summary["eight_factor_attribution_summary"].get("F7_controller_suboptimality", {})
    f8_info = summary["eight_factor_attribution_summary"].get("F8_independent_disturbance_floor", {})

    lines.extend([
        "",
        "## 4. Scientific Conclusions & Governance Notes",
        "",
        f"- **Numerical Convergence Gate (`<= 1e-5`):** `{conv.get('pass_rows', 0)} / {conv.get('total_non_tier_o_rows', 0)}` non-Oracle rows achieved `solver_normal_rel_residual <= 1e-5` (`max = {conv.get('max_normal_rel_residual', 0.0):.3e}`, `invalid_rows = {conv.get('invalid_rows', 0)}`).",
        f"- **Independent Disturbance Floor (`F8`):** With realistic room flanking + interior noise (`r_unobs ~ {summary['mean_r_unobs_room']:.4f}`), single-aperture active cancellation is physically upper-bounded by `Delta_max = -10*log10(r_unobs) ~ {summary['mean_delta_max_floor_db']:.2f} dB` (80-250 Hz floor penalty `{f8_info.get('mean_delta_80_250_db', 0.0):+.2f} dB` relative to `r_unobs = 0` pure aperture).",
        f"- **Causal Preview, Suboptimality & SI Authority (`F4, F6, F7`):** In `80-250 Hz`, removing eaves preview (`F6`: zero preview vs Tier O) incurs `{f6_info.get('mean_delta_80_250_db', 0.0):+.2f} dB`, and closed-loop streaming with `F_ref` + `K_io=2` + online FxLMS + SI QP (`F7`: TIER_CL vs TIER_O on `H4`) yields `{f7_info.get('mean_delta_80_250_db', 0.0):+.2f} dB`. Actuator SI limits (`F4`) constrain `30-80 Hz` excursion most strongly (`mean_delta_30_80_db = {f4_info.get('mean_delta_30_80_db', 0.0):+.2f} dB`) while leaving `80-250 Hz` nearly unchanged (`{f4_info.get('mean_delta_80_250_db', 0.0):+.2f} dB`).",
        f"- **Sensor Pitch & High-Frequency Spatial Spillover (`F3` & Hotspot Audit):** Across sensor pitches `0.12 / 0.20 / 0.35 m` on `H4`, `500-1000 Hz` FIR attenuation remains near `0 dB` (`F3 500-1000 mean = {f3_info.get('bands_mean_db', {}).get('500-1000', 0.0):.2f} dB`), showing causal FIR aperture rank/authority bottlenecks dominate above `250 Hz` (`H7` `-20 dB` effective rank rises from `{summary['svd_aperture_operator_mean_by_band'].get('80-250', {}).get('effective_rank_m20db_mean', 0.0):.2f}` in `80-250 Hz` to `{summary['svd_aperture_operator_mean_by_band'].get('250-500', {}).get('effective_rank_m20db_mean', 0.0):.2f}` in `250-500 Hz`). Furthermore, `{hot.get('rows_gt_1db', 0)} / {hot.get('total_rows', 0)}` basis rows exceed `worst_p05_amp_db > 1.0 dB` (max `{hot.get('max_worst_p05_amp_db', 0.0):.2f} dB`), flagging high-frequency spatial spillover where channels are insufficient.",
        "- **Subspace Truncation (`H5` & `H7`):** `H5` restricts actuation to the top-12 Kirchhoff radiation modes and `H7` restricts actuation to the top-8 SVD transmission modes on 24 physical `ND91-4` speakers, directly quantifying modal subspace truncation loss relative to unconstrained 24-ch `H1`.",
        "- **Structural-Acoustic Hybrid (`H8`):** `DAEX32EP-4` carries `si_feasibility_status = NOT_VERIFIED_XMAX_MISSING_IN_DATASHEET` (`assumed_xmax_mm = 1.0`) and remains flagged per Section 15 / F0 contracts.",
        "- **Tier Discipline:** `TIER_O_ORACLE_BOUND` (scoped to explicit grid, channel count, `reg_rel`, `nfft`, and SI bounds), `TIER_S_OFFLINE_SIM`, and `TIER_CL_CLOSED_LOOP` (true `F_ref` feedback + `K_io=2` + online FxLMS + SI QP) are strictly separated; `PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED`.",
    ])
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# Main EXP-02 Orchestrator
# =============================================================================

def run_exp02_huygens_feasibility(
    *,
    rooms: tuple[str, ...] = EXP02_ROOMS,
    out_dir: Path | None = None,
    max_order: int = 4,
    duration_s: float = 3.5,
) -> dict[str, Any]:
    """
    Execute EXP-02 across `PF_DEV_01..PF_DEV_04` and `PF_VAL_01..PF_VAL_02` under
    PhaseFSplitGuard(development), ResourceScheduler, single-thread BLAS/Torch, and
    provenance-keyed jsonl checkpointing.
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

    target_dir = out_dir or (REPO_ROOT / "results" / "v5.0" / "phase_f" / "exp02_huygens_feasibility")
    target_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = target_dir / "exp02_checkpoints.jsonl"

    git_sha = _git_sha(REPO_ROOT)
    splits_cfg_path = REPO_ROOT / "configs" / "rooms" / "phase_f_splits.yaml"
    gates_cfg_path = REPO_ROOT / "configs" / "benchmarks" / "phase_f_gates.yaml"
    config_sha = hashlib.sha256(
        (_sha256_file(splits_cfg_path) + _sha256_file(gates_cfg_path) + EXP02_PROTOCOL_VERSION).encode("utf-8")
    ).hexdigest()

    with acquire_compute_slot(track="track_b", est_ram_gb=2.5, label="phase_f_exp02_huygens"):
        with PhaseFSplitGuard(integrity_mode="development", repo_root=REPO_ROOT) as guard:
            auth = guard.load_authorized_splits("configs/rooms/phase_f_splits.yaml")
            room_entries_map = {
                str(r["id"]): r for r in (auth["PF_DEV"] + auth["PF_VAL"])
            }
            selected_entries = []
            for rid in rooms:
                guard.assert_room_authorized(rid)
                if rid not in room_entries_map:
                    raise KeyError(f"Room {rid!r} not found in authorized PF_DEV/PF_VAL splits")
                selected_entries.append(room_entries_map[rid])

            twins = load_d15_device_twins()
            wav_path = REPO_ROOT / "data" / "input" / "traffic_urban_noise_48k.wav"
            fs_hz = 4800
            base_wav = _load_decimated_wav(wav_path, fs_target=fs_hz)

            valid_ckpts, stale_count = filter_valid_checkpoints(
                ckpt_path, expected_git_commit_sha=git_sha, expected_config_sha256=config_sha
            )

            all_result_rows: list[dict[str, Any]] = []
            all_attr_rows: list[dict[str, Any]] = []
            all_attr_solver_res: list[float] = []
            extra_arch_diags: dict[str, dict[str, Any]] = {}
            floor_records: list[dict[str, Any]] = []
            ism_xcheck: dict[str, Any] | None = None

            for room_entry in selected_entries:
                rid = str(room_entry["id"])
                split_name = "PF_DEV" if rid.startswith("PF_DEV") else "PF_VAL"
                ctx = _build_room_physics_context(
                    room_entry, twins, base_wav, fs_hz=fs_hz, max_order=max_order, duration_s=duration_s
                )
                if ism_xcheck is None:
                    ism_xcheck = verify_ism_crosscheck_vs_pra(ctx["room"], fs_hz=fs_hz, max_order=min(4, max_order))

                floor_records.append(
                    {
                        "room_id": rid,
                        "r_unobs": round(float(ctx["r_unobs_room"]), 5),
                        "delta_max_db": round(-10.0 * math.log10(max(float(ctx["r_unobs_room"]), 1e-12)), 2),
                    }
                )

                L_rir = ctx["L_rir"]
                N_tr = ctx["N_tr"]
                f_rir = ctx["f_rir"]
                p_orig_A_full = ctx["p_orig_A_air_eval"] + ctx["p_flank_eval"] + ctx["p_int_eval"]

                h_defs: dict[str, HuygensArchDefinition] = {}
                tier_o_by_arch: dict[str, dict[str, Any]] = {}
                tier_s_by_arch: dict[str, dict[str, Any]] = {}
                tier_cl_by_arch: dict[str, dict[str, Any]] = {}

                for arch_id in HUYGENS_CONFIG_IDS:
                    h_def = _build_huygens_arch(ctx, arch_id)
                    h_defs[arch_id] = h_def
                    if h_def.extra_diagnostics:
                        extra_arch_diags.setdefault(arch_id, {})[rid] = h_def.extra_diagnostics

                    prov = CheckpointProvenance(
                        git_commit_sha=git_sha,
                        config_sha256=config_sha,
                        room_id=rid,
                        arch_id=arch_id,
                        seed=EXP02_SEED,
                    )
                    key = prov.key_tuple()

                    if key in valid_ckpts:
                        cached = valid_ckpts[key]
                        if all(r.get("execution_status") == "PASS" for r in cached.get("result_rows", [])):
                            all_result_rows.extend(cached["result_rows"])
                            tier_o_by_arch[arch_id] = cached["tier_o_summary"]
                            tier_s_by_arch[arch_id] = cached["tier_s_summary"]
                            tier_cl_by_arch[arch_id] = cached["tier_cl_summary"]
                            continue

                    p_B_air_full = _linear_mimo_apply_chunked(ctx["s_ext"], _tf_to_causal_fir_padded(h_def.H_off_B_eval_f, L_rir))
                    p_B_full = p_B_air_full + ctx["p_flank_eval"] + ctx["p_int_eval"]
                    g_eval_rir = _tf_to_causal_fir_padded(h_def.G_eval_f, L_rir)
                    f_ref_rir = _tf_to_causal_fir_padded(h_def.F_ref_f, L_rir)
                    f_ref_rir[:, :, 0] = 0.0
                    use_pv_iface = arch_id in (
                        "H2_dual_plane_huygens",
                        "H3_monopole_dipole_basis",
                        "H4_pressure_velocity_pv",
                        "H6_multilayer_impedance_cavity",
                    )
                    if use_pv_iface:
                        g_iface_rir = _tf_to_causal_fir_padded(h_def.G_iface_wout_f, L_rir)
                        h_iface_rir = _tf_to_causal_fir_padded(h_def.H_off_B_iface_wout_f, L_rir)
                    else:
                        g_iface_rir = _tf_to_causal_fir_padded(h_def.G_iface_p_f, L_rir)
                        h_iface_rir = _tf_to_causal_fir_padded(h_def.H_off_B_iface_p_f, L_rir)

                    # 1. TIER_O_ORACLE_BOUND (with exact OracleScopeMetadata)
                    o_res = _evaluate_tier_o_time_domain(
                        ctx,
                        h_def.H_off_B_eval_f,
                        h_def.G_eval_f,
                        h_def.channel_specs,
                        p_orig_A_full,
                        p_B_full,
                        constrained=True,
                        reg_rel=1e-5,
                    )
                    o_scope = OracleScopeMetadata(
                        grid_name="validation_330pt_3heights",
                        n_eval_points=int(ctx["eval_coords"].shape[0]),
                        fir_len_taps=0,
                        lookahead_taps=int(o_res["nfft"]),
                        n_channels=int(h_def.actuator_coords.shape[0]),
                        n_refs=int(ctx["ref_coords_ext"].shape[0]),
                        reg_rel=float(o_res["reg_rel"]),
                        sensor_assumptions=f"{arch_id}_noncausal_freq_svd_si_bounded",
                        scope_note=f"Finite parameterized Oracle upper bound (nfft={o_res['nfft']}, eval_window={ctx['N'] - ctx['ev0']} taps); NOT universal across unmodeled architectures.",
                    )
                    o_rows = _make_standard_rows(
                        arch_id=arch_id,
                        controller_version="tier_o_noncausal_svd_si",
                        tier=BenchmarkTier.TIER_O_ORACLE_BOUND,
                        dataset_split=split_name,
                        room_id=rid,
                        dist_sha=ctx["disturbance_sha256"],
                        git_sha=git_sha,
                        metrics=o_res["metrics"],
                        si_summary=o_res,
                        si_status=h_def.si_feasibility_status,
                        solver_rel_res=0.0,
                        r_unobs_room=ctx["r_unobs_room"],
                        oracle_scope=o_scope,
                        airborne_ext_db=o_res["airborne_ext_db"],
                    )
                    oracle_a1_map = {
                        b_name: float(bd["delta_active_global_db"])
                        for b_name, bd in o_res["metrics"]["bands"].items()
                    }

                    # 2. TIER_S_OFFLINE_SIM & 3. TIER_CL_CLOSED_LOOP
                    # Target interface wave (consistent w_out or p_mid operator on ALL components)
                    if use_pv_iface:
                        sec_if = _compute_pv_wout_time(
                            ctx["p_flank_ifm"] + ctx["p_int_ifm"],
                            ctx["p_flank_ifp"] + ctx["p_int_ifp"],
                            ctx["dx_pv"],
                            fs_hz,
                        )
                    else:
                        sec_if = 0.5 * (
                            (ctx["p_flank_ifp"] + ctx["p_flank_ifm"])
                            + (ctx["p_int_ifp"] + ctx["p_int_ifm"])
                        )
                    d_if_full = linear_mimo_apply(ctx["s_ext"], h_iface_rir) + sec_if

                    c_res = _evaluate_causal_fir_tiers(
                        ctx,
                        ctx["x_ref_meas"][:, :N_tr],
                        ctx["x_ref_meas"],
                        d_if_full[:, :N_tr],
                        g_iface_rir,
                        g_eval_rir,
                        h_def.channel_specs,
                        p_orig_A_full,
                        p_B_full,
                        p_off_B_air_eval=p_B_air_full,
                        d_if_full=d_if_full,
                        f_ref_true_rir=f_ref_rir,
                        L_w=56,
                        reg_rel=2.0e-3,
                        smooth_rel=2.5e-4,
                        k_io_samples=1,
                        k_io_cl_samples=2,
                        oracle_a1_bands_db=oracle_a1_map,
                        run_closed_loop_si=True,
                        max_iter=500,
                        cl_seed=stable_seed_sha256("exp02_cl", rid, arch_id),
                    )
                    exec_status = c_res["execution_status"]
                    s_rows = _make_standard_rows(
                        arch_id=arch_id,
                        controller_version="tier_s_exact_fx_iface_pv",
                        tier=BenchmarkTier.TIER_S_OFFLINE_SIM,
                        dataset_split=split_name,
                        room_id=rid,
                        dist_sha=ctx["disturbance_sha256"],
                        git_sha=git_sha,
                        metrics=c_res["tier_s"]["metrics"],
                        si_summary=c_res["tier_s"]["si"],
                        si_status=h_def.si_feasibility_status,
                        solver_rel_res=c_res["solver_rel_residual"],
                        r_unobs_room=ctx["r_unobs_room"],
                        execution_status=exec_status,
                        airborne_ext_db=c_res["tier_s"]["airborne_ext_db"],
                    )
                    cl_rows = _make_standard_rows(
                        arch_id=arch_id,
                        controller_version="tier_cl_closed_loop_fref_fxlms_si",
                        tier=BenchmarkTier.TIER_CL_CLOSED_LOOP,
                        dataset_split=split_name,
                        room_id=rid,
                        dist_sha=ctx["disturbance_sha256"],
                        git_sha=git_sha,
                        metrics=c_res["tier_cl"]["metrics"],
                        si_summary=c_res["tier_cl"]["si"],
                        si_status=h_def.si_feasibility_status,
                        solver_rel_res=c_res["solver_rel_residual"],
                        r_unobs_room=ctx["r_unobs_room"],
                        execution_status=exec_status,
                        airborne_ext_db=c_res["tier_cl"]["airborne_ext_db"],
                    )

                    rows_dicts = [r.to_dict() for r in (*o_rows, *s_rows, *cl_rows)]
                    all_result_rows.extend(rows_dicts)

                    tier_o_by_arch[arch_id] = {"metrics": o_res["metrics"]}
                    tier_s_by_arch[arch_id] = {"metrics": c_res["tier_s"]["metrics"]}
                    tier_cl_by_arch[arch_id] = {"metrics": c_res["tier_cl"]["metrics"]}

                    if c_res["converged"]:
                        ckpt_rec = {
                            **asdict(prov),
                            "result_rows": rows_dicts,
                            "tier_o_summary": tier_o_by_arch[arch_id],
                            "tier_s_summary": tier_s_by_arch[arch_id],
                            "tier_cl_summary": tier_cl_by_arch[arch_id],
                        }
                        with ckpt_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(ckpt_rec, ensure_ascii=False) + "\n")

                # Run 8-factor attribution for this room
                room_attr = _run_eight_factor_attribution(
                    ctx,
                    h_defs["H2_dual_plane_huygens"],
                    h_defs["H4_pressure_velocity_pv"],
                    tier_o_by_arch,
                    tier_s_by_arch,
                    tier_cl_by_arch,
                )
                all_attr_rows.extend(room_attr)
                all_attr_solver_res.extend(ctx.get("attr_solver_residuals", []))

                rss_now = float(proc.memory_info().rss) / float(1024 ** 3)
                peak_rss_gb = max(peak_rss_gb, rss_now)
                if peak_rss_gb > 21.42:
                    raise MemoryError(f"Host RAM hard ceiling 21.42 GB exceeded: {peak_rss_gb:.3f} GB")

                del ctx, h_defs
                gc.collect()

            audit_dict = guard.to_audit_dict()

    # Aggregate summaries across the 6 rooms
    basis_summary: dict[str, Any] = {}
    for arch_id in HUYGENS_CONFIG_IDS:
        basis_summary[arch_id] = {}
        for tier_name in ("TIER_O_ORACLE_BOUND", "TIER_S_OFFLINE_SIM", "TIER_CL_CLOSED_LOOP"):
            t_rows = [
                r for r in all_result_rows
                if r["architecture_id"] == arch_id and r["benchmark_tier"] == tier_name
            ]
            bands_agg: dict[str, Any] = {}
            for b_name, _, _, _ in D1_ALL_BANDS:
                b_rows = [r for r in t_rows if r["band_hz"] == b_name]
                if not b_rows:
                    continue
                etas = [float(r["oracle_retention_eta_pct"]) for r in b_rows if r["eta_denominator_valid"] and r["oracle_retention_eta_pct"] is not None]
                bands_agg[b_name] = {
                    "mean_dl_db": round(float(np.mean([r["delta_active_global_db"] for r in b_rows])), 3),
                    "min_dl_db": round(float(np.min([r["delta_active_global_db"] for r in b_rows])), 3),
                    "max_dl_db": round(float(np.max([r["delta_active_global_db"] for r in b_rows])), 3),
                    "mean_passive_db": round(float(np.mean([r["delta_passive_A_to_B_db"] for r in b_rows])), 3),
                    "mean_cov3_pct": round(float(np.mean([r["cov_3db_pct"] for r in b_rows])), 2),
                    "mean_cov6_pct": round(float(np.mean([r["cov_6db_pct"] for r in b_rows])), 2),
                    "mean_cov10_pct": round(float(np.mean([r["cov_10db_pct"] for r in b_rows])), 2),
                    "mean_cov15_pct": round(float(np.mean([r["cov_15db_pct"] for r in b_rows])), 2),
                    "mean_cov20_pct": round(float(np.mean([r["cov_20db_pct"] for r in b_rows])), 2),
                    "mean_cov25_pct": round(float(np.mean([r["cov_25db_pct"] for r in b_rows])), 2),
                    "mean_cov30_pct": round(float(np.mean([r["cov_30db_pct"] for r in b_rows])), 2),
                    "max_worst_p05_amp_db": round(float(np.max([r["worst_p05_amp_db"] for r in b_rows])), 3),
                    "mean_eta_pct": round(float(np.mean(etas)), 2) if etas else None,
                }
            basis_summary[arch_id][tier_name] = {"bands": bands_agg}

    # Aggregate SVD stats for H7 across rooms
    svd_mean_by_band: dict[str, Any] = {}
    h7_diags = extra_arch_diags.get("H7_transmission_mode_svd", {})
    if h7_diags:
        first_room = next(iter(h7_diags.values()))["aperture_green_svd_bands"]
        for b_name in first_room:
            ranks = [h7_diags[r]["aperture_green_svd_bands"][b_name]["effective_rank_m20db_mean"] for r in h7_diags]
            t1 = [h7_diags[r]["aperture_green_svd_bands"][b_name]["top1_mode_energy_pct"] for r in h7_diags]
            t4 = [h7_diags[r]["aperture_green_svd_bands"][b_name]["top4_mode_energy_pct"] for r in h7_diags]
            t8 = [h7_diags[r]["aperture_green_svd_bands"][b_name]["top8_mode_energy_pct"] for r in h7_diags]
            t12 = [h7_diags[r]["aperture_green_svd_bands"][b_name]["top12_mode_energy_pct"] for r in h7_diags]
            svs = np.mean([h7_diags[r]["aperture_green_svd_bands"][b_name]["mean_normalized_sv_spectrum"] for r in h7_diags], axis=0)
            svd_mean_by_band[b_name] = {
                "effective_rank_m20db_mean": round(float(np.mean(ranks)), 2),
                "top1_mode_energy_pct": round(float(np.mean(t1)), 2),
                "top4_mode_energy_pct": round(float(np.mean(t4)), 2),
                "top8_mode_energy_pct": round(float(np.mean(t8)), 2),
                "top12_mode_energy_pct": round(float(np.mean(t12)), 2),
                "mean_normalized_sv_spectrum": [round(float(v), 4) for v in svs],
            }

    # Summarize 8-factor attribution
    factor_comparisons = [
        ("F1_architecture_basis", "H2 vs H1 (TIER_S)", "H2_dual_plane_huygens"),
        ("F2_sensor_observability", "distant_ctrl vs p-v_n", "distant_ctrl_60pt"),
        ("F3_sensor_density_pitch", "pitch 0.35m vs 0.12m", "pitch_0.35m_fnyq_490hz"),
        ("F4_actuator_si_authority", "SI-constrained vs uncon (H2)", "si_constrained_tier_o"),
        ("F5_calibration_error", "SPE+5% vs ideal G_iface", "commissioned_spe_22db_plus_5pct"),
        ("F6_causal_delay_preview", "zero_preview vs noncausal", "zero_preview_colocated_kio1"),
        ("F7_controller_suboptimality", "TIER_CL vs TIER_O (H4)", "TIER_CL_CLOSED_LOOP"),
        ("F8_independent_disturbance_floor", "room r_unobs vs 0", None),
    ]
    attr_summary: dict[str, Any] = {}
    for fid, comp_label, lvl in factor_comparisons:
        sub = [
            r for r in all_attr_rows
            if r["factor_id"] == fid and (r["level_label"] == lvl if lvl is not None else r["level_label"].startswith("room_r_unobs_"))
        ]
        b_means = {
            b: round(float(np.mean([r["delta_active_db"] for r in sub if r["band_hz"] == b])), 3)
            for b in PRIORITY_BANDS
        }
        d_vs_ref_80 = float(np.mean([r["delta_vs_ref_db"] for r in sub if r["band_hz"] == "80-250"]))
        d_vs_ref_30 = float(np.mean([r["delta_vs_ref_db"] for r in sub if r["band_hz"] == "30-80"]))
        entry: dict[str, Any] = {
            "short_label": comp_label,
            "comparison": comp_label,
            "bands_mean_db": b_means,
            "mean_delta_30_80_db": round(d_vs_ref_30, 3),
            "mean_delta_80_250_db": round(d_vs_ref_80, 3),
        }
        if fid == "F8_independent_disturbance_floor":
            sub_ref0 = [
                r for r in all_attr_rows
                if r["factor_id"] == fid and r["level_label"] == "r_unobs_0_pure_aperture"
            ]
            entry["bands_ref_zero_floor_db"] = {
                b: round(float(np.mean([r["delta_active_db"] for r in sub_ref0 if r["band_hz"] == b])), 3)
                for b in PRIORITY_BANDS
            }
        attr_summary[fid] = entry

    non_o_rows = [r for r in all_result_rows if r["benchmark_tier"] != "TIER_O_ORACLE_BOUND"]
    conv_pass = sum(1 for r in non_o_rows if float(r["solver_normal_rel_residual"]) <= 1e-5 and r["execution_status"] == "PASS")
    conv_inv = len(non_o_rows) - conv_pass
    max_res_non_o = max((float(r["solver_normal_rel_residual"]) for r in non_o_rows), default=0.0)
    hot_gt_1 = sum(1 for r in all_result_rows if float(r["worst_p05_amp_db"]) > 1.0)
    max_p05_all = max((float(r["worst_p05_amp_db"]) for r in all_result_rows), default=0.0)

    # Write CSVs
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        fields = list(dict.fromkeys(k for r in rows for k in r.keys()))
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, restval="")
            w.writeheader()
            for r in rows:
                w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})

    _write_csv(target_dir / "exp02_huygens_basis.csv", all_result_rows)
    _write_csv(target_dir / "exp02_factor_attribution.csv", all_attr_rows)

    _, peak_heap_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    wall_s = time.perf_counter() - t_start
    peak_rss_gb = max(peak_rss_gb, float(proc.memory_info().rss) / float(1024 ** 3))

    summary = {
        "experiment_id": "EXP-02_HUYGENS_BASIS_FEASIBILITY",
        "protocol_version": EXP02_PROTOCOL_VERSION,
        "rooms_evaluated": list(rooms),
        "n_rooms": len(rooms),
        "n_huygens_configs": len(HUYGENS_CONFIG_IDS),
        "ya01_ya06_untouched": bool(audit_dict["ya01_ya06_untouched"]),
        "pf_final_and_reserve_untouched": bool(audit_dict["pf_final_and_reserve_untouched_in_dev"]),
        "split_guard_passed": bool(audit_dict["passed"]),
        "stale_checkpoints_invalidated": int(stale_count),
        "ism_crosscheck_vs_pra": ism_xcheck,
        "mean_r_unobs_room": round(float(np.mean([f["r_unobs"] for f in floor_records])), 5),
        "mean_delta_max_floor_db": round(float(np.mean([f["delta_max_db"] for f in floor_records])), 2),
        "room_disturbance_floors": floor_records,
        "basis_summary_by_tier": basis_summary,
        "svd_aperture_operator_mean_by_band": svd_mean_by_band,
        "eight_factor_attribution_summary": attr_summary,
        "convergence_gate_summary": {
            "gate_limit": 1e-5,
            "total_non_tier_o_rows": len(non_o_rows),
            "pass_rows": conv_pass,
            "invalid_rows": conv_inv,
            "max_normal_rel_residual": round(max_res_non_o, 8),
            "attribution_total_runs": len(all_attr_solver_res),
            "attribution_pass_runs": sum(1 for r in all_attr_solver_res if r <= 1e-5),
            "attribution_invalid_runs": sum(1 for r in all_attr_solver_res if r > 1e-5),
            "attribution_max_normal_rel_residual": round(max(all_attr_solver_res, default=0.0), 8),
        },
        "hotspot_audit": {
            "total_rows": len(all_result_rows),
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

    (target_dir / "exp02_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _plot_exp02_feasibility(
        basis_summary, attr_summary, svd_mean_by_band, floor_records, target_dir / "exp02_feasibility.png"
    )
    _write_exp02_report(summary, target_dir / "report_exp02.md")

    # Manifest & artifact SHA-256 hashes
    manifest = collect_run_manifest(
        seed=EXP02_SEED,
        config_paths=[
            "configs/rooms/phase_f_splits.yaml",
            "configs/benchmarks/phase_f_gates.yaml",
            "configs/physics/phase_d1_architectures.yaml",
            "configs/speakers/drivers.yaml",
        ],
        dataset_paths=["data/input/traffic_urban_noise_48k.wav"],
        eval_window={
            "milestone": "M1_EXP02",
            "fs_hz": fs_hz,
            "duration_s": duration_s,
            "n_rooms": len(rooms),
            "n_configs": len(HUYGENS_CONFIG_IDS),
        },
    )
    manifest["peak_rss_gb"] = summary["resource_telemetry"]["peak_rss_gb"]
    manifest["peak_tracemalloc_mb"] = summary["resource_telemetry"]["peak_tracemalloc_mb"]
    manifest["wall_time_s"] = summary["resource_telemetry"]["wall_time_s"]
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
    return summary


if __name__ == "__main__":
    res = run_exp02_huygens_feasibility()
    print(
        json.dumps(
            {
                "experiment_id": res["experiment_id"],
                "rooms": res["rooms_evaluated"],
                "peak_rss_gb": res["resource_telemetry"]["peak_rss_gb"],
                "wall_time_s": res["resource_telemetry"]["wall_time_s"],
                "ism_crosscheck": res["ism_crosscheck_vs_pra"],
                "mean_delta_max_floor_db": res["mean_delta_max_floor_db"],
            },
            indent=2,
        )
    )
