"""
f4_streaming_anc.py
Phase F (M2 — F4) — Occupied-Room Causal Streaming ANC & 7-Dimension Acceptance Verdict.

Aligned with F3 (`F3_archF_multisurface_observed`):
  - 44-channel multi-surface architecture (32-ch dual-plane ND91-4 Huygens aperture +
    4-ch flanking-junction ND91-4 + 8-ch interior volumetric ND91-4)
  - 7-reference observability (4 exterior eaves mics with zero desired leakage +
    2 local flanking-junction mics + 1 interior noise mic low-passed <= 220 Hz)
  - 3-layer `HierarchicalCellController` (`TIER_CL_CLOSED_LOOP`) across all 12 open
    Phase F rooms (`PF_DEV_01..PF_DEV_06`, `PF_VAL_01..PF_VAL_06`) under
    `PhaseFSplitGuard(development)`:
      (a) All 8 noise classes + physical 3D ISM flanking + interior disturbance +
          desired indoor speech / music / alarm mix (`DesiredSoundPreserver`)
      (b) Moving occupants / time-varying RIR perturbation & exterior source azimuth drift
      (c) `K_io in {1, 2, 4}` latency sensitivity & `heapq` FG/BG scheduling verification
      (d) Strict [0, N) SI bounds (`100%`), `worst_p05_amp_db`, `StandardResultRow.validate()`
      (e) Machine-readable 7-Dimension Verdict (`f4_acceptance_verdict.json`) + Section 15 conclusion

Zero access to `YA01-YA06`, `PF_FINAL`, or `PF_RESERVE`. Zero hardcoded Windows paths.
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
import soundfile as sf

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.dsp.actuator_constraints_e import (
    ChannelActuatorSpec,
    build_channel_state_space,
)
from src.dsp.causal_wiener_m4 import _design_modal_bandpass
from src.evaluation.contract_d1 import linear_mimo_apply
from src.evaluation.matched_benchmark import canonical_array_sha256
from src.evaluation.reproducibility import collect_run_manifest
from src.optimization.field_solver_d1 import fit_causal_field_fir_d1
from src.optimization.spatial_grids import build_spatial_point_sets
from src.phase_f.control.desired_sound_preservation import (
    DESIRED_SOUND_CLASSES,
    DesiredSoundPreserver,
    load_or_synthesize_desired_audio,
    propagate_desired_sound_fields,
)
from src.phase_f.control.hierarchical_cell_controller import (
    HierarchicalCellController,
    HierarchicalControllerConfig,
    run_hierarchical_closed_loop_episode,
    run_hierarchical_heapq_schedule,
)
from src.phase_f.integrity.dependency_graph import DependencyStatus
from src.phase_f.integrity.reporting_schema import (
    ALLOWED_PERMITTED_CONCLUSIONS,
    BenchmarkTier,
    CheckpointProvenance,
    StandardResultRow,
    filter_valid_checkpoints,
)
from src.phase_f.integrity.splits_f import PhaseFSplitGuard, assert_room_ids_allowed
from src.phase_f.physics.huygens_basis import (
    _aperture_grid_coords,
    _compute_pv_operator_matrices,
    _linear_mimo_apply_chunked,
    _make_channel_spec_nd91,
    compute_fast_3d_ism_tf,
)
from src.phase_f.physics.physical_mc_disturbance import ALL_8_NOISE_CLASSES
from src.physics.boundary_transfer import build_complex_boundary_operator
from src.physics.exterior_field import (
    build_aperture_patch_grid,
    build_exterior_reference_mics,
    compute_exterior_transfers,
)
from src.physics.interface_models_d1.arch_bundle_e import _tf_to_causal_fir_padded
from src.physics.interface_models_d1.device_twins_d1 import load_d15_device_twins
from src.physics.modal_solver import RoomSpec, SPEED_OF_SOUND_DEFAULT
from src.physics.speaker_twin_v2 import P_REF_PA
from src.utils.env_setup import (
    configure_e_drive_env,
    enforce_torch_single_thread,
    verify_e_drive_env,
)
from src.utils.resource_scheduler import acquire_compute_slot


REPO_ROOT: Path = Path(__file__).resolve().parents[3]
F4_ROOMS: tuple[str, ...] = (
    *(f"PF_DEV_{i:02d}" for i in range(1, 7)),
    *(f"PF_VAL_{i:02d}" for i in range(1, 7)),
)
PRIORITY_BANDS: tuple[str, ...] = ("30-80", "80-250", "250-500", "500-1000")
F4_SEED: int = 20261216
F4_PROTOCOL_VERSION: str = "v5.0_f4_rev2"

F4_SEVEN_DIMENSIONS: tuple[str, ...] = (
    "Scientific feasibility",
    "Numerical verification",
    "Causal simulation",
    "Robustness",
    "Physical implementation feasibility",
    "Experimental validation",
    "Product readiness",
)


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


def _load_or_synthesize_noise_class(
    noise_class: str,
    *,
    fs_hz: int,
    n_samples: int,
    n_channels: int,
    seed: int,
) -> np.ndarray:
    """
    Generate multichannel exterior disturbance waveforms for any of `ALL_8_NOISE_CLASSES`
    using `data/input/*.wav` where available and physical spectral shaping otherwise.
    """
    cls = str(noise_class).lower().strip()
    if cls not in ALL_8_NOISE_CLASSES:
        raise ValueError(f"Unknown noise_class={noise_class!r}; expected {ALL_8_NOISE_CLASSES}")

    wav_map = {
        "traffic": REPO_ROOT / "data" / "input" / "traffic_urban_noise_48k.wav",
        "karaoke": REPO_ROOT / "data" / "input" / "karaoke_neighbor_48k.wav",
        "construction": REPO_ROOT / "data" / "input" / "construction_site_48k.wav",
        "rain": REPO_ROOT / "data" / "input" / "nature_rain_stream_48k.wav",
        "speech": REPO_ROOT / "data" / "input" / "speech_conversation_48k.wav",
    }

    def _read_dec(p: Path) -> np.ndarray:
        x, fs_in = sf.read(str(p))
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1)
        if fs_in == fs_hz:
            return arr
        if fs_in % fs_hz == 0:
            q = fs_in // fs_hz
            sos_aa = signal.butter(6, 0.85 / float(q), btype="low", output="sos")
            return np.ascontiguousarray(signal.sosfilt(sos_aa, arr)[::q], dtype=np.float64)
        g = np.gcd(int(fs_in), int(fs_hz))
        return np.ascontiguousarray(signal.resample_poly(arr, fs_hz // g, fs_in // g), dtype=np.float64)

    rng = np.random.default_rng(int(seed))
    t = np.arange(n_samples, dtype=np.float64) / float(fs_hz)

    if cls in wav_map and wav_map[cls].exists():
        base_wav = _read_dec(wav_map[cls])
    elif cls == "mixture_traffic_speech":
        w1 = _read_dec(wav_map["traffic"]) if wav_map["traffic"].exists() else rng.standard_normal(n_samples)
        w2 = _read_dec(wav_map["speech"]) if wav_map["speech"].exists() else rng.standard_normal(n_samples)
        n_m = min(w1.size, w2.size)
        base_wav = 0.72 * w1[:n_m] / max(np.std(w1[:n_m]), 1e-9) + 0.55 * w2[:n_m] / max(np.std(w2[:n_m]), 1e-9)
    elif cls == "hvac":
        noise = rng.standard_normal(n_samples)
        sos_lp = signal.butter(3, 180.0 / (0.5 * fs_hz), btype="low", output="sos")
        rumble = signal.sosfilt(sos_lp, noise)
        tones = 0.45 * np.sin(2.0 * np.pi * 58.0 * t) + 0.25 * np.sin(2.0 * np.pi * 116.0 * t + 0.7) + 0.15 * np.sin(2.0 * np.pi * 174.0 * t)
        base_wav = rumble / max(np.std(rumble), 1e-9) + tones
    else:  # transient_impact
        w_bg = _read_dec(wav_map["traffic"]) if wav_map["traffic"].exists() else rng.standard_normal(n_samples)
        base_wav = w_bg[:n_samples].copy() if w_bg.size >= n_samples else np.tile(w_bg, int(np.ceil(n_samples / w_bg.size)))[:n_samples]
        base_wav = base_wav / max(float(np.std(base_wav)), 1e-9)
        for imp_t in (0.45, 1.15, 1.95, 2.75):
            idx = int(round(imp_t * fs_hz))
            if idx + 240 < base_wav.size:
                tau = np.arange(240, dtype=np.float64) / float(fs_hz)
                pulse = 2.4 * np.exp(-tau / 0.018) * np.sin(2.0 * np.pi * 95.0 * tau)
                base_wav[idx : idx + 240] += pulse

    nfft = 1 << int(np.ceil(np.log2(max(n_samples, base_wav.size))))
    pad = np.zeros(nfft, dtype=np.float64)
    nc = min(base_wav.size, nfft)
    pad[:nc] = base_wav[:nc]
    mag = np.abs(np.fft.rfft(pad))

    out = np.zeros((n_channels, n_samples), dtype=np.float64)
    for k in range(n_channels):
        ph = np.exp(1j * rng.uniform(-np.pi, np.pi, size=mag.shape))
        ph[0] = 1.0
        if nfft % 2 == 0:
            ph[-1] = 1.0
        s = np.fft.irfft(mag * ph, n=nfft)[:n_samples]
        f1 = rng.uniform(0.18, 0.36)
        env = 1.0 + 0.25 * np.sin(2.0 * np.pi * f1 * t + rng.uniform(0.0, 2.0 * np.pi))
        s = s * np.maximum(env, 0.45)
        if cls == "transient_impact" and k == 0:
            for imp_t in (0.60, 1.40, 2.25):
                idx = int(round(imp_t * fs_hz))
                if idx + 200 < n_samples:
                    tau = np.arange(200, dtype=np.float64) / float(fs_hz)
                    s[idx : idx + 200] += 2.0 * np.std(s) * np.exp(-tau / 0.015) * np.sin(2.0 * np.pi * 110.0 * tau)
        s = s / max(float(np.std(s)), 1e-12)
        out[k] = s
    return out


def build_f4_occupied_room_scene(
    room_entry: dict[str, Any],
    twins: dict[str, Any],
    *,
    noise_class: str = "traffic",
    desired_class: str = "speech",
    architecture_mode: str = "F3_archF_multisurface_observed",
    fs_hz: int = 4800,
    duration_s: float = 3.5,
    max_order: int = 4,
    moving_occupant: bool = False,
    source_move_deg: float = 0.0,
    desired_spl_db: float = 65.0,
    unobs_scale: float = 1.0,
) -> dict[str, Any]:
    """
    Build a complete matched A/B/C occupied-room physical 3D ISM scene aligned with
    `F3_archF_multisurface_observed`:
      - 32-ch dual-plane ND91-4 Huygens aperture (x=0.05, 0.14 m)
      - 4-ch flanking-junction ND91-4 + 8-ch interior volumetric ND91-4 (44 ch total)
      - 4 exterior eaves refs (1.50 m, zero desired leakage) + 2 flanking-junction mics
        + 1 near-field interior noise mic (7 refs total)
      - 4 quadrature dual-mic p-v_n interface pairs (dx=0.03 m) + 16 interior monitor mics
      - Physical flanking + interior disturbance + desired indoor `speech`/`music`/`alarm` (~65 dB SPL)
      - Optional moving occupant trajectory (`des_pt0 -> des_pt1`) & exterior azimuth drift
    """
    rid = str(room_entry["id"])
    assert_room_ids_allowed([rid])
    dims = tuple(float(x) for x in room_entry["dimensions_m"])
    lx, ly, lz = dims
    ap_center = tuple(float(x) for x in room_entry["primary_aperture_m"])
    ap_size = tuple(float(x) for x in room_entry["aperture_size_m"])
    angles = tuple(float(x) for x in room_entry["exterior_source_angles_deg"])
    gap_ratio = float(room_entry["gap_area_ratio"])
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
    eval_coords = grids.validation_coords
    ctrl_coords = grids.control_coords[::2]  # 30-pt spatially uniform room control grid
    mon_coords = grids.control_coords[::10][:6]  # 6 representative room monitor mics for L3

    dx_pv = 0.03
    iface_minus = _aperture_grid_coords(room, ap_size, x_plane_m=0.145, n_y=2, n_z=2)
    iface_plus = _aperture_grid_coords(room, ap_size, x_plane_m=0.175, n_y=2, n_z=2)
    ref_coords_ext = build_exterior_reference_mics(ap_center, ap_size, n_refs=4, standoff_m=1.50)
    ap_pts_ext, _ = build_aperture_patch_grid(ap_center, ap_size, n_y=5, n_z=5)
    ap_pts_int = _aperture_grid_coords(room, ap_size, x_plane_m=0.05, n_y=5, n_z=5)

    # F3-aligned 44-ch actuators (32 dual-plane aperture + 4 flanking + 8 interior trim)
    act_p05_16 = _aperture_grid_coords(room, ap_size, x_plane_m=0.05, n_y=4, n_z=4)
    act_p14_16 = _aperture_grid_coords(room, ap_size, x_plane_m=0.14, n_y=4, n_z=4)
    act_ap_32 = np.vstack([act_p05_16, act_p14_16])
    use_multisurface = architecture_mode != "F4_single_aperture_only"
    if use_multisurface:
        flank_act_pts = np.array(
            [
                [0.34 * lx, 0.12, lz - 0.12],
                [0.42 * lx, 0.12, lz - 0.12],
                [0.30 * lx, ly - 0.12, 0.50 * lz],
                [0.38 * lx, ly - 0.12, 0.50 * lz],
            ],
            dtype=np.float64,
        )
        trim_pts = np.array(
            [
                [0.45 * lx, 0.25, 0.35],
                [0.45 * lx, ly - 0.25, 0.35],
                [0.75 * lx, 0.25, 0.35],
                [0.75 * lx, ly - 0.25, 0.35],
                [0.88 * lx, 0.30 * ly, 1.15],
                [0.88 * lx, 0.70 * ly, 1.15],
                [0.62 * lx, 0.25, lz - 0.35],
                [0.62 * lx, ly - 0.25, lz - 0.35],
            ],
            dtype=np.float64,
        )
        trim_pts[:, 0] = np.clip(trim_pts[:, 0], 0.15, lx - 0.15)
        trim_pts[:, 1] = np.clip(trim_pts[:, 1], 0.15, ly - 0.15)
        trim_pts[:, 2] = np.clip(trim_pts[:, 2], 0.20, lz - 0.20)
        act_coords = np.vstack([act_ap_32, flank_act_pts, trim_pts])
    else:
        flank_act_pts = np.zeros((0, 3), dtype=np.float64)
        trim_pts = np.zeros((0, 3), dtype=np.float64)
        act_coords = act_ap_32

    flank_pts = np.array(
        [
            [0.36 * lx, 0.06, lz - 0.06],
            [0.32 * lx, ly - 0.06, 0.50 * lz],
        ],
        dtype=np.float64,
    )
    int_pts = np.array([[0.72 * lx, 0.75 * ly, 1.15]], dtype=np.float64)
    des_pt0 = np.array([[0.38 * lx, 0.36 * ly, 1.42]], dtype=np.float64)
    des_pt1 = np.array([[min(lx - 0.35, 0.56 * lx), min(ly - 0.35, 0.55 * ly), 1.46]], dtype=np.float64)

    flank_mic_pts = np.array(
        [
            [0.36 * lx, 0.10, lz - 0.10],
            [0.32 * lx, ly - 0.10, 0.50 * lz],
        ],
        dtype=np.float64,
    )
    int_ref_pts = np.array([[0.72 * lx, 0.75 * ly, 1.05]], dtype=np.float64)

    all_src = np.vstack([ap_pts_int, act_coords, flank_pts, int_pts, des_pt0, des_pt1])
    all_rec = np.vstack([eval_coords, ctrl_coords, mon_coords, iface_minus, iface_plus, flank_mic_pts, int_ref_pts])

    nfft_rir = 1024
    f_rir = np.fft.rfftfreq(nfft_rir, d=1.0 / float(fs_hz))
    f_safe = np.where(f_rir > 0.0, f_rir, 1e-3)
    L_rir = min(int(round(0.16 * fs_hz)), nfft_rir // 2)
    L_g_stream = min(L_rir, 96)

    H_all, _ = compute_fast_3d_ism_tf(
        room, all_src, all_rec, f_rir, fs_ism=fs_hz, max_order=max_order, rir_len_s=L_rir / float(fs_hz)
    )

    r0 = 0
    r1 = eval_coords.shape[0]
    r2 = r1 + ctrl_coords.shape[0]
    r3 = r2 + mon_coords.shape[0]
    r4 = r3 + iface_minus.shape[0]
    r5 = r4 + iface_plus.shape[0]
    r6 = r5 + flank_mic_pts.shape[0]

    P_ap = ap_pts_int.shape[0]
    B_ap = act_ap_32.shape[0]
    B_fl = flank_act_pts.shape[0]
    B_tr = trim_pts.shape[0]
    B = act_coords.shape[0]
    s_act0 = P_ap
    s_act1 = s_act0 + B
    s_fl0, s_fl1 = s_act1, s_act1 + 2
    s_in0, s_in1 = s_fl1, s_fl1 + 1
    s_d0, s_d1 = s_in1, s_in1 + 1
    s_d2 = s_d1 + 1

    ext = compute_exterior_transfers(
        f_rir, ap_pts_ext, ref_coords_ext, source_angles_deg=angles, source_mode="mixed_plane_and_near_point"
    )
    bnd = build_complex_boundary_operator(
        f_rir,
        n_patches=P_ap,
        gap_area_ratio=gap_ratio,
        incidence_angle_deg=float(np.mean(np.abs(angles))),
    )
    TH_ext_A = bnd["t_eff_diag"][None, None, :] * ext["H_ext"]

    H_ap_eval = H_all[r0:r1, :P_ap, :] / float(P_ap)
    H_ap_ctrl = H_all[r1:r2, :P_ap, :] / float(P_ap)
    H_ap_mon = H_all[r2:r3, :P_ap, :] / float(P_ap)
    H_ap_ifm = H_all[r3:r4, :P_ap, :] / float(P_ap)
    H_ap_ifp = H_all[r4:r5, :P_ap, :] / float(P_ap)

    H_A_eval_ext = np.einsum("mpf,pkf->mkf", H_ap_eval, TH_ext_A)
    H_A_ctrl_ext = np.einsum("mpf,pkf->mkf", H_ap_ctrl, TH_ext_A)
    H_A_mon_ext = np.einsum("mpf,pkf->mkf", H_ap_mon, TH_ext_A)
    H_A_ifm_ext = np.einsum("mpf,pkf->mkf", H_ap_ifm, TH_ext_A)
    H_A_ifp_ext = np.einsum("mpf,pkf->mkf", H_ap_ifp, TH_ext_A)

    # Baseline B == A passive envelope (matching F3_archF_multisurface_observed)
    H_B_eval_ext = H_A_eval_ext.copy()
    H_B_ctrl_ext = H_A_ctrl_ext.copy()
    H_B_mon_ext = H_A_mon_ext.copy()
    H_B_ifm_ext = H_A_ifm_ext.copy()
    H_B_ifp_ext = H_A_ifp_ext.copy()

    # Device twin & channel specs (all ND91-4 matching F3_archF)
    spk_nd91 = twins["loudspeaker_nd91_4"]
    fr_91 = spk_nd91.evaluate_frequency_response(f_safe)
    lim_91 = spk_nd91.compute_physical_limits(f_safe)["v_lim_peak_v"]
    scale_91 = (4.0 * np.pi) * fr_91["P_1m_per_V_pa_v"].copy()
    scale_91[f_rir <= 0.0] = 0.0
    ss_91 = build_channel_state_space(spk_nd91, fs_hz=fs_hz, horizon_H=8)
    elec_phase = np.exp(-1j * 2.0 * np.pi * f_rir * (100.0e-6))
    s_eff_91 = scale_91[None, None, :] * elec_phase[None, None, :]

    def _build_G(r_lo: int, r_hi: int) -> np.ndarray:
        G = H_all[r_lo:r_hi, s_act0:s_act1, :] * s_eff_91
        G[:, :, f_rir <= 0.0] = 0.0
        return G

    G_eval_f = _build_G(r0, r1)
    G_ctrl_f = _build_G(r1, r2)
    G_mon_f = _build_G(r2, r3)
    G_ifm_f = _build_G(r3, r4)
    G_ifp_f = _build_G(r4, r5)
    G_flk_mic_f = _build_G(r5, r6)
    G_int_mic_f = _build_G(r6, all_rec.shape[0])

    pv_G = _compute_pv_operator_matrices(G_ifp_f, G_ifm_f, dx_pv, f_rir)

    specs_list: list[ChannelActuatorSpec] = [
        _make_channel_spec_nd91(i, "huygens_front" if i < 16 else "huygens_back", spk_nd91, ss_91, lim_91)
        for i in range(B_ap)
    ]
    if use_multisurface:
        specs_list.extend(
            _make_channel_spec_nd91(B_ap + j, "flanking_junction", spk_nd91, ss_91, lim_91)
            for j in range(B_fl)
        )
        specs_list.extend(
            _make_channel_spec_nd91(B_ap + B_fl + j, "interior_trim", spk_nd91, ss_91, lim_91)
            for j in range(B_tr)
        )
    channel_specs = tuple(specs_list)
    l3_mask = np.zeros(B, dtype=np.float64)
    if use_multisurface:
        l3_mask[B_ap:] = 1.0
    else:
        l3_mask[:] = 0.25

    # Feedback F_ref (4 ext + 2 local flanking + 1 interior noise ref)
    k0 = 2.0 * np.pi * f_rir / SPEED_OF_SOUND_DEFAULT
    def _free_fb(pts: np.ndarray) -> np.ndarray:
        d_mat = np.maximum(np.linalg.norm(ref_coords_ext[:, None, :] - pts[None, :, :], axis=2), 0.25)
        return (
            (bnd["t_eff_diag"][None, None, :] * elec_phase[None, None, :])
            * (np.exp(-1j * d_mat[:, :, None] * k0[None, None, :]) / (4.0 * np.pi * d_mat[:, :, None]))
        )

    F_ext_f = _free_fb(act_coords) * scale_91[None, None, :]
    if use_multisurface:
        F_ref_f = np.zeros((ref_coords_ext.shape[0] + 3, B, f_rir.size), dtype=np.complex128)
        F_ref_f[:4, :, :] = F_ext_f
        F_ref_f[4:6, B_ap : B_ap + B_fl, :] = G_flk_mic_f[:, B_ap : B_ap + B_fl, :]
        F_ref_f[6:7, B_ap + B_fl :, :] = G_int_mic_f[:, B_ap + B_fl :, :]
    else:
        F_ref_f = F_ext_f
    F_ref_f[:, :, f_rir <= 0.0] = 0.0

    # Time-domain signals
    N = int(round(duration_s * fs_hz))
    N_tr = min(3600, N // 3)
    ev0 = N_tr

    dist_seed = stable_seed_sha256("f4_dist", rid, noise_class, F4_SEED)
    s_ext = _load_or_synthesize_noise_class(
        noise_class, fs_hz=fs_hz, n_samples=N, n_channels=len(angles), seed=dist_seed
    )

    h_A_eval_rir = _tf_to_causal_fir_padded(H_A_eval_ext, L_rir)
    if abs(float(source_move_deg)) > 0.5:
        angles_end = tuple(float(a + source_move_deg) for a in angles)
        ext_end = compute_exterior_transfers(
            f_rir, ap_pts_ext, ref_coords_ext, source_angles_deg=angles_end, source_mode="mixed_plane_and_near_point"
        )
        TH_end = bnd["t_eff_diag"][None, None, :] * ext_end["H_ext"]
        H_A_eval_end = np.einsum("mpf,pkf->mkf", H_ap_eval, TH_end)
        p_A_0 = _linear_mimo_apply_chunked(s_ext, h_A_eval_rir)
        p_A_1 = _linear_mimo_apply_chunked(s_ext, _tf_to_causal_fir_padded(H_A_eval_end, L_rir))
        t_norm = np.linspace(0.0, 1.0, N, dtype=np.float64)
        w1 = 0.5 * (1.0 - np.cos(np.pi * np.clip((t_norm - 0.30) / 0.45, 0.0, 1.0)))
        p_A_raw = p_A_0 * (1.0 - w1)[None, :] + p_A_1 * w1[None, :]
        p_B_air_raw = p_A_raw.copy()
    else:
        p_A_raw = _linear_mimo_apply_chunked(s_ext, h_A_eval_rir)
        p_B_air_raw = p_A_raw.copy()

    sos_bp = _design_modal_bandpass(fs_hz, band_hz=(30.0, 1000.0))
    p_rms_raw = max(float(np.sqrt(np.mean(signal.sosfilt(sos_bp, p_A_raw[:, ev0:], axis=1) ** 2))), 1e-24)
    cal_gain = (P_REF_PA * (10.0 ** (74.0 / 20.0))) / p_rms_raw
    s_ext = s_ext * cal_gain
    dist_sha = canonical_array_sha256(s_ext)

    p_orig_A_air = p_A_raw * cal_gain
    p_B_air = p_B_air_raw * cal_gain
    p_B_ctrl_air = _linear_mimo_apply_chunked(s_ext, _tf_to_causal_fir_padded(H_B_ctrl_ext, L_rir))
    p_B_mon_air = linear_mimo_apply(s_ext, _tf_to_causal_fir_padded(H_B_mon_ext, L_rir))
    p_B_ifm_air = linear_mimo_apply(s_ext, _tf_to_causal_fir_padded(H_B_ifm_ext, L_rir))
    p_B_ifp_air = linear_mimo_apply(s_ext, _tf_to_causal_fir_padded(H_B_ifp_ext, L_rir))

    # Flanking & interior noise (zero exterior x_ref leakage)
    s_fl_raw = _load_or_synthesize_noise_class(
        "hvac", fs_hz=fs_hz, n_samples=N, n_channels=2, seed=int(room_entry["flanking_seed"])
    )
    s_in_raw = _load_or_synthesize_noise_class(
        "hvac", fs_hz=fs_hz, n_samples=N, n_channels=1, seed=int(room_entry["interior_seed"])
    )
    t_shape_rir = _tf_to_causal_fir_padded(bnd["t_eff_diag"][None, None, :], L_rir)[0, 0]
    s_fl_sh = np.array([signal.oaconvolve(s_fl_raw[i], t_shape_rir)[:N] for i in range(2)])
    s_in_sh = np.array([signal.oaconvolve(s_in_raw[0], t_shape_rir)[:N]])

    fl_eval_rir = _tf_to_causal_fir_padded(H_all[r0:r1, s_fl0:s_fl1, :], L_rir)
    fl_ctrl_rir = _tf_to_causal_fir_padded(H_all[r1:r2, s_fl0:s_fl1, :], L_rir)
    fl_mon_rir = _tf_to_causal_fir_padded(H_all[r2:r3, s_fl0:s_fl1, :], L_rir)
    fl_ifm_rir = _tf_to_causal_fir_padded(H_all[r3:r4, s_fl0:s_fl1, :], L_rir)
    fl_ifp_rir = _tf_to_causal_fir_padded(H_all[r4:r5, s_fl0:s_fl1, :], L_rir)
    fl_fmic_rir = _tf_to_causal_fir_padded(H_all[r5:r6, s_fl0:s_fl1, :], L_rir)

    in_eval_rir = _tf_to_causal_fir_padded(H_all[r0:r1, s_in0:s_in1, :], L_rir)
    in_ctrl_rir = _tf_to_causal_fir_padded(H_all[r1:r2, s_in0:s_in1, :], L_rir)
    in_mon_rir = _tf_to_causal_fir_padded(H_all[r2:r3, s_in0:s_in1, :], L_rir)
    in_ifm_rir = _tf_to_causal_fir_padded(H_all[r3:r4, s_in0:s_in1, :], L_rir)
    in_ifp_rir = _tf_to_causal_fir_padded(H_all[r4:r5, s_in0:s_in1, :], L_rir)
    in_imic_rir = _tf_to_causal_fir_padded(H_all[r6:, s_in0:s_in1, :], L_rir)

    p_fl_raw = _linear_mimo_apply_chunked(s_fl_sh, fl_eval_rir)
    p_in_raw = _linear_mimo_apply_chunked(s_in_sh, in_eval_rir)
    p_air_rms = max(float(np.sqrt(np.mean(p_orig_A_air[:, ev0:] ** 2))), 1e-12)
    fl_gain = float(unobs_scale) * (p_air_rms * (10.0 ** (indep_flank_db / 20.0))) / max(
        float(np.sqrt(np.mean(p_fl_raw[:, ev0:] ** 2))), 1e-24
    )
    in_gain = float(unobs_scale) * (p_air_rms * (10.0 ** (int_dist_db / 20.0))) / max(
        float(np.sqrt(np.mean(p_in_raw[:, ev0:] ** 2))), 1e-24
    )

    d_flank_eval = fl_gain * p_fl_raw
    d_flank_ctrl = fl_gain * _linear_mimo_apply_chunked(s_fl_sh, fl_ctrl_rir)
    d_flank_mon = fl_gain * linear_mimo_apply(s_fl_sh, fl_mon_rir)
    d_flank_ifm = fl_gain * linear_mimo_apply(s_fl_sh, fl_ifm_rir)
    d_flank_ifp = fl_gain * linear_mimo_apply(s_fl_sh, fl_ifp_rir)

    d_int_eval = in_gain * p_in_raw
    d_int_ctrl = in_gain * _linear_mimo_apply_chunked(s_in_sh, in_ctrl_rir)
    d_int_mon = in_gain * linear_mimo_apply(s_in_sh, in_mon_rir)
    d_int_ifm = in_gain * linear_mimo_apply(s_in_sh, in_ifm_rir)
    d_int_ifp = in_gain * linear_mimo_apply(s_in_sh, in_ifp_rir)

    # Desired indoor audio calibrated to ~65 dB SPL at eval grid (zero exterior x_ref leakage)
    s_des_unit = load_or_synthesize_desired_audio(
        desired_class, fs_hz=fs_hz, n_samples=N, seed=stable_seed_sha256("f4_des", rid, desired_class), rms_pa=1.0
    )
    des_eval_0 = _tf_to_causal_fir_padded(H_all[r0:r1, s_d0:s_d1, :], L_rir)
    p_des_probe = _linear_mimo_apply_chunked(s_des_unit[None, :], des_eval_0[:, 0, :][:, None, :])
    des_rms_probe = max(float(np.sqrt(np.mean(p_des_probe[:, ev0:] ** 2))), 1e-24)
    s_des = s_des_unit * ((P_REF_PA * (10.0 ** (desired_spl_db / 20.0))) / des_rms_probe)

    des_kw: dict[str, Any] = {
        "H_des_to_eval_rir": des_eval_0,
        "H_des_to_ctrl_rir": _tf_to_causal_fir_padded(H_all[r2:r3, s_d0:s_d1, :], L_rir),
        "H_des_to_ifm_rir": _tf_to_causal_fir_padded(H_all[r3:r4, s_d0:s_d1, :], L_rir),
        "H_des_to_ifp_rir": _tf_to_causal_fir_padded(H_all[r4:r5, s_d0:s_d1, :], L_rir),
    }
    if moving_occupant:
        des_kw.update(
            {
                "H_des_to_eval_end_rir": _tf_to_causal_fir_padded(H_all[r0:r1, s_d1:s_d2, :], L_rir),
                "H_des_to_ctrl_end_rir": _tf_to_causal_fir_padded(H_all[r2:r3, s_d1:s_d2, :], L_rir),
                "H_des_to_ifm_end_rir": _tf_to_causal_fir_padded(H_all[r3:r4, s_d1:s_d2, :], L_rir),
                "H_des_to_ifp_end_rir": _tf_to_causal_fir_padded(H_all[r4:r5, s_d1:s_d2, :], L_rir),
            }
        )
    des_fields = propagate_desired_sound_fields(s_des, **des_kw)

    # Exterior reference x_ref (45 dB SNR, zero flanking/interior/desired leakage)
    h_ref_rir = _tf_to_causal_fir_padded(ext["H_ref"], L_rir)
    x_ref_clean = linear_mimo_apply(s_ext, h_ref_rir)
    rng_n = np.random.default_rng(stable_seed_sha256("f4_ref_n", rid, noise_class))
    ref_rms = max(float(np.sqrt(np.mean(x_ref_clean ** 2))), 1e-12)
    x_ref_ext = x_ref_clean + rng_n.standard_normal(x_ref_clean.shape) * (ref_rms * 10.0 ** (-45.0 / 20.0))

    if use_multisurface:
        x_flk_obs = fl_gain * linear_mimo_apply(s_fl_sh, fl_fmic_rir)
        x_int_obs = in_gain * linear_mimo_apply(s_in_sh, in_imic_rir)
        ref_scale = max(float(np.std(x_ref_ext)), 1e-12)
        g_flk_norm = ref_scale / max(float(np.std(x_flk_obs)), 1e-12)
        g_int_norm = ref_scale / max(float(np.std(x_int_obs)), 1e-12)
        x_ref_meas = np.vstack([x_ref_ext, x_flk_obs * g_flk_norm, x_int_obs * g_int_norm])

        # Desired-sound pickup on local interior flanking/noise mics (zero on exterior refs!)
        p_des_flk = propagate_desired_sound_fields(
            s_des,
            H_des_to_eval_rir=_tf_to_causal_fir_padded(H_all[r5:r6, s_d0:s_d1, :], L_rir),
            H_des_to_ctrl_rir=_tf_to_causal_fir_padded(H_all[r6:, s_d0:s_d1, :], L_rir),
            H_des_to_ifm_rir=_tf_to_causal_fir_padded(H_all[r3:r4, s_d0:s_d1, :], L_rir),
            H_des_to_ifp_rir=_tf_to_causal_fir_padded(H_all[r4:r5, s_d0:s_d1, :], L_rir),
        )
        x_ref_des_leak = np.vstack([
            np.zeros_like(x_ref_ext),
            (10.0 ** (-18.0 / 20.0)) * p_des_flk["d_des_eval"] * g_flk_norm,
            (10.0 ** (-12.0 / 20.0)) * p_des_flk["d_des_ctrl"] * g_int_norm,
        ])
    else:
        x_ref_meas = x_ref_ext
        x_ref_des_leak = np.zeros_like(x_ref_ext)

    p_orig_A_eval = p_orig_A_air + d_flank_eval + d_int_eval
    p_off_B_nuis_eval = p_B_air + d_flank_eval + d_int_eval
    d_ctrl_nuis = p_B_ctrl_air + d_flank_ctrl + d_int_ctrl

    d_ifm_nuis = p_B_ifm_air + d_flank_ifm + d_int_ifm
    d_ifp_nuis = p_B_ifp_air + d_flank_ifp + d_int_ifp
    d_mon_nuis = p_B_mon_air + d_flank_mon + d_int_mon

    G_eval_rir = _tf_to_causal_fir_padded(G_eval_f, L_rir)
    G_ctrl_rir = _tf_to_causal_fir_padded(G_ctrl_f, L_g_stream)
    G_mon_rir = _tf_to_causal_fir_padded(G_mon_f, L_g_stream)
    G_ifm_rir = _tf_to_causal_fir_padded(G_ifm_f, L_g_stream)
    G_ifp_rir = _tf_to_causal_fir_padded(G_ifp_f, L_g_stream)
    G_wout_rir = _tf_to_causal_fir_padded(pv_G["w_out_f"], L_g_stream)
    F_ref_rir = _tf_to_causal_fir_padded(F_ref_f, L_g_stream)
    F_ref_rir[:, :, 0] = 0.0

    G_eval_end_rir = None
    if moving_occupant:
        rng_m = np.random.default_rng(stable_seed_sha256("f4_occ_rir", rid))
        G_eval_end_rir = G_eval_rir * (1.0 + rng_m.normal(0.0, 0.02, size=(G_eval_rir.shape[0], 1, 1)))

    return {
        "room": room,
        "room_entry": room_entry,
        "fs_hz": fs_hz,
        "N": N,
        "N_tr": N_tr,
        "ev0": ev0,
        "L_rir": L_rir,
        "dx_pv": dx_pv,
        "eval_coords": eval_coords,
        "disturbance_sha256": dist_sha,
        "channel_specs": channel_specs,
        "l3_active_mask": l3_mask,
        "aux_ref_start_idx": 4 if use_multisurface else x_ref_meas.shape[0],
        "x_ref_meas": x_ref_meas,
        "x_ref_des_leak": x_ref_des_leak,
        "p_orig_A_eval": p_orig_A_eval,
        "p_off_B_nuis_eval": p_off_B_nuis_eval,
        "d_ctrl_nuis": d_ctrl_nuis,
        "d_ext_airborne_eval": p_B_air,
        "d_flank_eval": d_flank_eval,
        "d_interior_eval": d_int_eval,
        "d_ifm_nuis": d_ifm_nuis,
        "d_ifp_nuis": d_ifp_nuis,
        "d_mon_nuis": d_mon_nuis,
        **des_fields,
        "G_eval_f": G_eval_f,
        "G_eval_rir": G_eval_rir,
        "G_eval_end_rir": G_eval_end_rir,
        "G_ctrl_rir": G_ctrl_rir,
        "G_mon_rir": G_mon_rir,
        "G_ifm_rir": G_ifm_rir,
        "G_ifp_rir": G_ifp_rir,
        "G_wout_rir": G_wout_rir,
        "F_ref_rir": F_ref_rir,
        "f_rir": f_rir,
        "r_unobs_room": (float(unobs_scale) ** 2) * (
            (10.0 ** (indep_flank_db / 10.0)) + (10.0 ** (int_dist_db / 10.0))
        ),
    }


def _fit_converged_l2_fir(
    scene: dict[str, Any],
    *,
    L_w: int = 48,
    reg_rel: float = 1.0e-3,
    smooth_rel: float = 4.0e-4,
) -> tuple[np.ndarray, float, bool]:
    """Fit L2 causal MIMO FIR on 30-pt room control grid with strict `<= 1e-5` gate."""
    N_tr = int(scene["N_tr"])
    fs_hz = int(scene["fs_hz"])
    d_ctrl_tr = scene["d_ctrl_nuis"][:, :N_tr]
    x_tr = scene["x_ref_meas"][:, :N_tr]
    g_ctrl = scene["G_ctrl_rir"]

    fit = fit_causal_field_fir_d1(
        x_tr,
        d_ctrl_tr,
        g_ctrl,
        fs_hz=fs_hz,
        L_w=L_w,
        reg_rel=reg_rel,
        smooth_rel=smooth_rel,
        objective_mode="balanced_multiband",
        band_weights={"30-80": 0.25, "80-250": 0.25, "250-500": 0.25, "500-1000": 0.25},
        solver_method="precond_cg",
        tol=4e-6,
        max_iter=1200,
        enforce_convergence=False,
    )
    W_fir = fit["W_fir"]
    rel_res = float(fit["solver_info"]["final_normal_rel_residual"])
    if rel_res > 1e-5:
        fit_lsqr = fit_causal_field_fir_d1(
            x_tr,
            d_ctrl_tr,
            g_ctrl,
            fs_hz=fs_hz,
            L_w=L_w,
            reg_rel=max(reg_rel, 2.0e-3),
            smooth_rel=max(smooth_rel, 5.0e-4),
            objective_mode="balanced_multiband",
            band_weights={"30-80": 0.25, "80-250": 0.25, "250-500": 0.25, "500-1000": 0.25},
            solver_method="exact_lsqr",
            tol=1e-6,
            max_iter=1500,
            enforce_convergence=False,
        )
        res_lsqr = float(fit_lsqr["solver_info"]["final_normal_rel_residual"])
        if res_lsqr < rel_res:
            W_fir = fit_lsqr["W_fir"]
            rel_res = res_lsqr
    return W_fir, rel_res, bool(rel_res <= 1e-5)


def evaluate_f4_acceptance_verdict(
    *,
    streaming_rows: list[dict[str, Any]],
    bounded_regime_rows: list[dict[str, Any]] | None = None,
    unconstrained_regime_rows: list[dict[str, Any]] | None = None,
    heapq_diag: dict[str, Any] | None = None,
    max_solver_rel_residual: float = 0.0,
    peak_rss_gb: float = 0.0,
) -> dict[str, Any]:
    """
    Compute the machine-readable 7-Dimension F4 Acceptance Verdict (`SPEC.md` §2.5, §5 M2, §6)
    using the 6-state DependencyStatus enum (`PASS | FAIL | NOT_TESTED | NOT_VERIFIED | INVALID | NOT_APPLICABLE`)
    and Section 15 permitted conclusion labels. Never collapses or hardcodes PASS!
    """
    rows_b = bounded_regime_rows if bounded_regime_rows is not None else streaming_rows
    rows_u = unconstrained_regime_rows if unconstrained_regime_rows is not None else streaming_rows

    if not streaming_rows:
        dims = {d: DependencyStatus.NOT_TESTED.value for d in F4_SEVEN_DIMENSIONS}
        dims["Experimental validation"] = DependencyStatus.NOT_VERIFIED.value
        dims["Product readiness"] = DependencyStatus.NOT_VERIFIED.value
        return {
            "schema_version": "5.0.0",
            "milestone": "M2_F4_OCCUPIED_ROOM",
            "seven_dimensions": dims,
            "section_15_conclusion": "HOLD",
            "pro3_benchmark_status": "NOT_VERIFIED",
            "hardware_readiness": "NO-GO",
        }

    all_valid_status = all(r.get("execution_status") == "PASS" for r in streaming_rows)
    solver_ok = bool(max_solver_rel_residual <= 1e-5 and all_valid_status)
    all_finite = all(
        math.isfinite(float(r["delta_active_global_db"]))
        and math.isfinite(float(r["desired_sound_attenuation_db"]))
        and math.isfinite(float(r["desired_sound_distortion_nmse_db"]))
        for r in streaming_rows
    )
    abc_ok = all(
        abs((float(r["delta_passive_A_to_B_db"]) + float(r["delta_active_global_db"])) - float(r["delta_total_A_to_C_db"])) <= 1e-2
        for r in streaming_rows
    )
    ram_ok = bool(peak_rss_gb <= 21.42)

    si_100pct = all(bool(r["within_full_episode_si_bounds"]) for r in streaming_rows)
    max_p05_all = max(float(r["worst_p05_amp_db"]) for r in streaming_rows)
    max_p05_bounded = max(float(r["worst_p05_amp_db"]) for r in rows_b)

    des_ok_all = all(
        abs(float(r["desired_sound_attenuation_db"])) <= 1.0
        and float(r["desired_sound_distortion_nmse_db"]) <= -20.0
        and float(r["speech_band_preservation_pct"]) >= 95.0
        for r in streaming_rows
    )
    des_ok_bounded = all(
        abs(float(r["desired_sound_attenuation_db"])) <= 1.0
        and float(r["desired_sound_distortion_nmse_db"]) <= -20.0
        and float(r["speech_band_preservation_pct"]) >= 95.0
        for r in rows_b
    )

    scr_thr = {"30-80": 10.0, "80-250": 10.0, "250-500": 6.0, "500-1000": 3.0}
    cov_keys = {"30-80": "cov_10db_pct", "80-250": "cov_10db_pct", "250-500": "cov_6db_pct", "500-1000": "cov_3db_pct"}

    def _check_screening(sub_rows: list[dict[str, Any]]) -> tuple[bool, dict[str, Any]]:
        band_stats: dict[str, Any] = {}
        ok_all = True
        for b_name, min_db in scr_thr.items():
            br = [r for r in sub_rows if r["band_hz"] == b_name]
            if not br:
                ok_all = False
                continue
            mean_dl = float(np.mean([float(r["delta_active_global_db"]) for r in br]))
            mean_cov = float(np.mean([float(r[cov_keys[b_name]]) for r in br]))
            mean_air = float(np.mean([float(r["atten_ext_airborne_db"]) for r in br]))
            passed = bool(mean_dl >= min_db and mean_cov >= 80.0)
            if not passed:
                ok_all = False
            band_stats[b_name] = {
                "mean_dl_db": round(mean_dl, 3),
                "mean_ext_airborne_db": round(mean_air, 3),
                "mean_cov_target_pct": round(mean_cov, 2),
                "target_db": min_db,
                "target_cov_pct": 80.0,
                "passed": passed,
            }
        return ok_all, band_stats

    scr_ok_bounded, scr_stats_bounded = _check_screening(rows_b)
    scr_ok_uncon, scr_stats_uncon = _check_screening(rows_u)

    max_ext_atten_bounded = max(
        (float(r["atten_ext_airborne_db"]) for r in rows_b if r["band_hz"] in PRIORITY_BANDS),
        default=0.0,
    )
    f4_20db_ok_bounded = bool(
        any(
            float(np.mean([float(r["atten_ext_airborne_db"]) for r in rows_b if r["band_hz"] == b])) >= 20.0
            for b in PRIORITY_BANDS
        )
    )

    heapq_ok = True
    if heapq_diag is not None:
        n_hq_s = max(int(heapq_diag.get("n_samples_run", 1)), 1)
        overrun_rate = float(heapq_diag.get("fg_overruns", 0)) / float(n_hq_s)
        heapq_ok = bool(
            overrun_rate <= 0.005
            and int(heapq_diag.get("bg_deadline_misses", 0)) == 0
            and int(heapq_diag.get("bg_commits", 0)) >= 1
        )

    dim_numerical = (
        DependencyStatus.PASS.value if (solver_ok and all_finite and abc_ok and ram_ok)
        else DependencyStatus.INVALID.value
    )
    dim_causal = (
        DependencyStatus.PASS.value if (si_100pct and heapq_ok and all_finite)
        else DependencyStatus.FAIL.value
    )
    dim_scientific = (
        DependencyStatus.PASS.value
        if (scr_ok_bounded and f4_20db_ok_bounded and max_p05_bounded <= 1.0 and des_ok_bounded)
        else DependencyStatus.FAIL.value
    )
    dim_robustness = (
        DependencyStatus.PASS.value
        if (scr_ok_uncon and max_p05_all <= 1.0 and des_ok_all and si_100pct)
        else DependencyStatus.FAIL.value
    )
    all_si_verified_specs = all(
        r.get("si_feasibility_status") != "NOT_VERIFIED_XMAX_MISSING_IN_DATASHEET"
        for r in streaming_rows
    )
    dim_phys_impl = (
        DependencyStatus.PASS.value
        if (si_100pct and heapq_ok and all_si_verified_specs and des_ok_bounded)
        else (DependencyStatus.NOT_VERIFIED.value if not all_si_verified_specs else DependencyStatus.FAIL.value)
    )
    dim_exp_val = DependencyStatus.NOT_VERIFIED.value
    dim_prod_ready = DependencyStatus.NOT_VERIFIED.value

    seven_dims = {
        "Scientific feasibility": dim_scientific,
        "Numerical verification": dim_numerical,
        "Causal simulation": dim_causal,
        "Robustness": dim_robustness,
        "Physical implementation feasibility": dim_phys_impl,
        "Experimental validation": dim_exp_val,
        "Product readiness": dim_prod_ready,
    }

    if dim_numerical != DependencyStatus.PASS.value:
        conclusion = "NUMERICALLY_INVALID"
    elif not si_100pct:
        conclusion = "ACTUATOR_AUTHORITY_LIMITED"
    elif scr_ok_uncon and f4_20db_ok_bounded and max_p05_all <= 1.0 and des_ok_all and si_100pct:
        conclusion = "GO"
    elif scr_ok_bounded and max_p05_bounded <= 1.0 and des_ok_bounded and si_100pct:
        conclusion = "CONDITIONAL_FEASIBILITY"
    elif not des_ok_bounded:
        conclusion = "HOLD"
    else:
        mean_80_dl = float(np.mean([float(r["delta_active_global_db"]) for r in rows_b if r["band_hz"] == "80-250"]))
        mean_80_air = float(np.mean([float(r["atten_ext_airborne_db"]) for r in rows_b if r["band_hz"] == "80-250"]))
        if mean_80_air < 10.0:
            conclusion = "CAUSALITY_LIMITED"
        elif mean_80_dl < mean_80_air - 2.0:
            conclusion = "INSUFFICIENT_OBSERVABILITY"
        else:
            conclusion = "CONDITIONAL_FEASIBILITY" if (si_100pct and des_ok_bounded and max_p05_bounded <= 1.0) else "CAUSALITY_LIMITED"

    assert conclusion in ALLOWED_PERMITTED_CONCLUSIONS

    return {
        "schema_version": "5.0.0",
        "milestone": "M2_F4_OCCUPIED_ROOM",
        "seven_dimensions": seven_dims,
        "section_15_conclusion": conclusion,
        "pro3_benchmark_status": "NOT_VERIFIED",
        "hardware_readiness": "NO-GO",
        "gate_audit": {
            "solver_rel_residual_max": float(max_solver_rel_residual),
            "solver_gate_passed": solver_ok,
            "si_bounds_100pct": si_100pct,
            "max_worst_p05_amp_db_all": round(max_p05_all, 4),
            "max_worst_p05_amp_db_bounded": round(max_p05_bounded, 4),
            "desired_sound_gate_all": des_ok_all,
            "desired_sound_gate_bounded": des_ok_bounded,
            "screening_passed_bounded": scr_ok_bounded,
            "screening_passed_unconstrained": scr_ok_uncon,
            "f4_20db_external_atten_bounded": f4_20db_ok_bounded,
            "max_ext_airborne_band_db_bounded": round(max_ext_atten_bounded, 3),
            "screening_stats_bounded": scr_stats_bounded,
            "screening_stats_unconstrained": scr_stats_uncon,
            "heapq_scheduler_ok": heapq_ok,
            "peak_rss_gb": round(float(peak_rss_gb), 4),
        },
    }


def _make_f4_result_rows(
    *,
    arch_id: str,
    regime_id: str,
    room_id: str,
    dataset_split: str,
    dist_sha: str,
    git_sha: str,
    ep_out: dict[str, Any],
    solver_rel_res: float,
    execution_status: str,
    si_status: str,
) -> list[StandardResultRow]:
    nuis = ep_out["nuisance_metrics"]
    bb = nuis["broadband"]
    des = ep_out["desired_sound_metrics"]
    si = ep_out["si_bounds"]
    air_map = ep_out["airborne_ext_db"]
    fl_map = ep_out["flanking_atten_db"]

    rows: list[StandardResultRow] = []
    for b_name, b_d in nuis["bands"].items():
        dl_act = float(b_d["delta_active_global_db"])
        row = StandardResultRow(
            architecture_id=arch_id,
            physical_model_version="v5.0_3d_ism_f4_occupied",
            controller_version=f"hierarchical_l1_l2_l3_{regime_id}",
            benchmark_tier=BenchmarkTier.TIER_CL_CLOSED_LOOP.value,
            dataset_split=dataset_split,
            room_id=room_id,
            disturbance_realization_id=f"{room_id}_{regime_id}",
            disturbance_sha256=dist_sha,
            solver_config_id=f"f4_cl_kio{ep_out['kio_latency_budget']['block_size_samples']}",
            evaluation_protocol_version=F4_PROTOCOL_VERSION,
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
            band_energy_B_pa2=float(b_d["band_energy_B_pa2"]),
            band_energy_C_pa2=float(b_d["band_energy_C_pa2"]),
            worst_p05_amp_db=float(b_d["worst_p05_amp_db"]),
            cvar_5pct_db=float(b_d["cvar_5pct_db"]),
            hotspot_gt_1db_pct=float(b_d["hotspot_gt_1db_pct"]),
            max_hotspot_cluster_pct=float(b_d["max_hotspot_cluster_pct"]),
            max_hotspot_amp_db=float(b_d["max_hotspot_amp_db"]),
            oracle_retention_eta_pct=b_d["oracle_retention_eta_pct"],
            eta_denominator_valid=bool(b_d["eta_denominator_valid"]),
            atten_ext_airborne_db=round(float(air_map.get(b_name, dl_act)), 4),
            atten_flanking_db=round(float(fl_map.get(b_name, 0.0)), 4),
            atten_interior_noise_db=0.0,
            desired_sound_attenuation_db=float(des["desired_sound_attenuation_db"]),
            desired_sound_distortion_nmse_db=float(des["desired_sound_distortion_nmse_db"]),
            speech_band_preservation_pct=float(des["speech_band_preservation_pct"]),
            max_v_peak_v=float(si["max_v_peak_v"]),
            max_x_peak_mm=float(si["max_x_peak_mm"]),
            max_p_active_w=float(si["max_p_active_w"]),
            max_p_window_025s_w=float(si["max_p_window_025s_w"]),
            within_full_episode_si_bounds=bool(si["within_full_episode_si_bounds"]),
            si_feasibility_status=si_status,
            numerical_uncertainty_db=0.15,
            solver_normal_rel_residual=float(solver_rel_res),
            oracle_scope=None,
        )
        errs = row.validate()
        if errs:
            raise ValueError(f"StandardResultRow validation failed ({room_id}/{regime_id}/{b_name}): {errs}")
        rows.append(row)
    return rows


def _plot_f4_summary(
    regime_rows: list[dict[str, Any]],
    verdict: dict[str, Any],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), dpi=160)
    plt.rcParams.update({"font.size": 9})

    ax = axes[0, 0]
    noise_sub = [r for r in regime_rows if r["sweep_type"] == "noise_class" and r["band_hz"] == "80-250"]
    classes = [cls for cls in ALL_8_NOISE_CLASSES if any(r["regime_label"] == cls for r in noise_sub)]
    vals = [float(np.mean([float(r["delta_active_global_db"]) for r in noise_sub if r["regime_label"] == c])) for c in classes]
    if classes:
        ax.bar(np.arange(len(classes)), vals, color="#1f77b4", alpha=0.85)
        ax.set_xticks(np.arange(len(classes)))
        ax.set_xticklabels([c.replace("_", "\n") for c in classes], fontsize=7.5)
    ax.axhline(10.0, color="#555555", linestyle="--", linewidth=1.0, label="Screening 10 dB")
    ax.set_ylabel("Active Attenuation (80-250 Hz) [dB]")
    ax.set_title("(a) Occupied-Room Closed-Loop Attenuation Across 8 Noise Classes")
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[0, 1]
    k_sub = [r for r in regime_rows if r["sweep_type"] == "k_io_sweep"]
    for b_name, col in zip(PRIORITY_BANDS, ("#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd")):
        ks = [1, 2, 4]
        y_k = [
            float(np.mean([float(r["delta_active_global_db"]) for r in k_sub if r["k_io"] == k and r["band_hz"] == b_name] or [0.0]))
            for k in ks
        ]
        ax.plot(ks, y_k, marker="o", linewidth=1.8, label=f"{b_name} Hz", color=col)
    ax.set_xticks([1, 2, 4])
    ax.set_xlabel("Block / I/O Latency K_io [samples @ 4800 Hz]")
    ax.set_ylabel("Closed-Loop Active Attenuation [dB]")
    ax.set_title("(b) K_io Latency Sensitivity (Occupied Room)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    des_sub = [r for r in regime_rows if r["sweep_type"] == "desired_class" and r["band_hz"] == "80-250"]
    d_cls = [c for c in DESIRED_SOUND_CLASSES if any(r["regime_label"] == c for r in des_sub)]
    nmse_vals = [float(np.mean([float(r["desired_sound_distortion_nmse_db"]) for r in des_sub if r["regime_label"] == c])) for c in d_cls]
    if d_cls:
        ax.bar(np.arange(len(d_cls)), nmse_vals, color="#2ca02c", alpha=0.85)
        ax.set_xticks(np.arange(len(d_cls)))
        ax.set_xticklabels(d_cls, fontweight="bold")
    ax.axhline(-20.0, color="#d62728", linestyle="--", linewidth=1.2, label="Gate <= -20 dB")
    ax.set_ylabel("Desired-Sound Distortion NMSE [dB]")
    ax.set_title("(c) Desired-Sound Preservation (Speech / Music / Alarm)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.axis("off")
    lines = [
        f"Section 15 Conclusion: {verdict['section_15_conclusion']}",
        f"Pro3 Benchmark: {verdict['pro3_benchmark_status']} | Hardware: {verdict['hardware_readiness']}",
        "",
    ]
    for dim_name, st in verdict["seven_dimensions"].items():
        lines.append(f"- {dim_name}: {st}")
    ax.text(0.03, 0.92, "\n".join(lines), va="top", fontsize=9.5, family="monospace")
    ax.set_title("(d) F4 7-Dimension Verdict")

    fig.suptitle("AAS-Bar V5.0 Phase F — F4 Occupied-Room Causal Streaming ANC", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _write_f4_report(
    summary: dict[str, Any],
    verdict: dict[str, Any],
    out_md: Path,
) -> None:
    lines: list[str] = [
        "# AAS-Bar V5.0 Phase F — F4 Report: Occupied-Room Causal Streaming ANC & 7-Dimension Verdict",
        "",
        f"- **Protocol Version:** `{F4_PROTOCOL_VERSION}`",
        f"- **Architecture Mode:** `{summary['architecture_mode']}`",
        f"- **Rooms Evaluated (Development Mode):** `{', '.join(summary['rooms_evaluated'])}`",
        f"- **Split Isolation:** `YA01-YA06` untouched (`{summary['ya01_ya06_untouched']}`); `PF_FINAL` & `PF_RESERVE` untouched (`{summary['pf_final_and_reserve_untouched']}`)",
        f"- **Host RAM:** peak RSS = `{summary['resource_telemetry']['peak_rss_gb']} GB` (`<= 21.42 GB`), peak heap = `{summary['resource_telemetry']['peak_tracemalloc_mb']} MB`, wall time = `{summary['resource_telemetry']['wall_time_s']} s`",
        "",
        "## 1. 7-Dimension Acceptance Verdict (`f4_acceptance_verdict.json`)",
        "",
        f"- **Section 15 Conclusion:** `{verdict['section_15_conclusion']}`",
        f"- **Pro3 Active-Only Benchmark:** `{verdict['pro3_benchmark_status']}`",
        f"- **Hardware / PCB Readiness:** `{verdict['hardware_readiness']}`",
        "",
        "| Dimension | 6-State Status |",
        "|---|---|",
    ]
    for d_name, st in verdict["seven_dimensions"].items():
        lines.append(f"| {d_name} | `{st}` |")

    ga = verdict["gate_audit"]
    lines.extend([
        "",
        "## 2. Quantitative Gate Audit",
        "",
        f"- **Solver Gate (`<= 1e-5`):** max residual = `{ga['solver_rel_residual_max']:.3e}`, passed = `{ga['solver_gate_passed']}`",
        f"- **Full-Episode `[0, N)` SI Bounds:** `100%` compliant = `{ga['si_bounds_100pct']}`",
        f"- **Spatial Amplification (`worst_p05_amp_db <= 1.0 dB`):** bounded max = `{ga['max_worst_p05_amp_db_bounded']} dB`, overall max = `{ga['max_worst_p05_amp_db_all']} dB`",
        f"- **Desired-Sound Preservation (`|dL| <= 1.0 dB`, `NMSE <= -20 dB`, `Speech >= 95%`):** bounded = `{ga['desired_sound_gate_bounded']}`, all = `{ga['desired_sound_gate_all']}`",
        f"- **`heapq` FG/BG Scheduler:** `{ga['heapq_scheduler_ok']}`",
        "",
        "## 3. Priority-Band Closed-Loop Summary (`TIER_CL_CLOSED_LOOP`)",
        "",
        "| Regime | Band (Hz) | Mean Active (dB) | Mean Airborne Ext (dB) | Mean Cov Target (%) | Target Met |",
        "|---|---|---|---|---|---|",
    ])
    for reg_lbl, stats_key in (("bounded_occupied", "screening_stats_bounded"), ("unconstrained_moving", "screening_stats_unconstrained")):
        for b_name, bs in ga[stats_key].items():
            lines.append(
                f"| `{reg_lbl}` | `{b_name}` | {bs['mean_dl_db']:.2f} | {bs['mean_ext_airborne_db']:.2f} | {bs['mean_cov_target_pct']:.1f}% | `{bs['passed']}` |"
            )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_f4_occupied_room_study(
    *,
    rooms: tuple[str, ...] = F4_ROOMS,
    out_dir: Path | None = None,
    architecture_mode: str = "F3_archF_multisurface_observed",
    max_order: int = 4,
    duration_s: float = 3.5,
) -> dict[str, Any]:
    """
    Execute full F4 occupied-room causal streaming ANC evaluation across `PF_DEV_01..06`
    and `PF_VAL_01..06` under `PhaseFSplitGuard(development)` and `ResourceScheduler`.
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

    target_dir = out_dir or (REPO_ROOT / "results" / "v5.0" / "phase_f" / "f4_occupied_room")
    target_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = target_dir / "f4_checkpoints.jsonl"

    git_sha = _git_sha(REPO_ROOT)
    splits_cfg_path = REPO_ROOT / "configs" / "rooms" / "phase_f_splits.yaml"
    gates_cfg_path = REPO_ROOT / "configs" / "benchmarks" / "phase_f_gates.yaml"
    config_sha = hashlib.sha256(
        (_sha256_file(splits_cfg_path) + _sha256_file(gates_cfg_path) + F4_PROTOCOL_VERSION + architecture_mode).encode("utf-8")
    ).hexdigest()

    all_standard_rows: list[dict[str, Any]] = []
    bounded_rows: list[dict[str, Any]] = []
    unconstrained_rows: list[dict[str, Any]] = []
    desired_pres_rows: list[dict[str, Any]] = []
    regime_rows: list[dict[str, Any]] = []
    max_solver_res = 0.0
    heapq_diag_ref: dict[str, Any] | None = None

    with acquire_compute_slot(track="track_b", est_ram_gb=2.5, label="phase_f_f4_occupied_room"):
        with PhaseFSplitGuard(integrity_mode="development", repo_root=REPO_ROOT) as guard:
            auth = guard.load_authorized_splits("configs/rooms/phase_f_splits.yaml")
            room_map = {str(r["id"]): r for r in (auth["PF_DEV"] + auth["PF_VAL"])}
            selected_entries = []
            for rid in rooms:
                guard.assert_room_authorized(rid)
                if rid not in room_map:
                    raise KeyError(f"Room {rid!r} not in PF_DEV/PF_VAL")
                selected_entries.append(room_map[rid])

            twins = load_d15_device_twins()
            valid_ckpts, stale_count = filter_valid_checkpoints(
                ckpt_path, expected_git_commit_sha=git_sha, expected_config_sha256=config_sha
            )

            for idx_r, room_entry in enumerate(selected_entries):
                rid = str(room_entry["id"])
                split_name = "PF_DEV" if rid.startswith("PF_DEV") else "PF_VAL"
                prov = CheckpointProvenance(
                    git_commit_sha=git_sha,
                    config_sha256=config_sha,
                    room_id=rid,
                    arch_id=architecture_mode,
                    seed=F4_SEED,
                )
                key = prov.key_tuple()
                if key in valid_ckpts:
                    cached = valid_ckpts[key]
                    if all(r.get("execution_status") == "PASS" for r in cached.get("standard_rows", [])):
                        all_standard_rows.extend(cached["standard_rows"])
                        bounded_rows.extend(cached["bounded_rows"])
                        unconstrained_rows.extend(cached["unconstrained_rows"])
                        desired_pres_rows.extend(cached["desired_pres_rows"])
                        regime_rows.extend(cached["regime_rows"])
                        max_solver_res = max(max_solver_res, float(cached.get("max_solver_res", 0.0)))
                        if heapq_diag_ref is None and cached.get("heapq_diag"):
                            hq_c = cached["heapq_diag"]
                            n_hq_c = max(int(hq_c.get("n_samples_run", 1)), 1)
                            if (
                                float(hq_c.get("fg_overruns", 0)) / float(n_hq_c) <= 0.005
                                and int(hq_c.get("bg_deadline_misses", 0)) == 0
                                and int(hq_c.get("bg_commits", 0)) >= 1
                            ):
                                heapq_diag_ref = hq_c
                        continue

                # 1. Bounded occupied-room nominal regime (low r_unobs, K_io=2, desired speech)
                sc_nom = build_f4_occupied_room_scene(
                    room_entry,
                    twins,
                    noise_class="traffic",
                    desired_class="speech",
                    architecture_mode=architecture_mode,
                    duration_s=duration_s,
                    max_order=max_order,
                    moving_occupant=False,
                    source_move_deg=0.0,
                    unobs_scale=0.35,
                )
                W_l2, rel_res, conv_ok = _fit_converged_l2_fir(sc_nom)
                max_solver_res = max(max_solver_res, rel_res)
                exec_status = "PASS" if conv_ok else "INVALID"

                B = len(sc_nom["channel_specs"])
                P_pres = DesiredSoundPreserver.compute_speech_nullspace_projector(
                    sc_nom["G_eval_f"], sc_nom["f_rir"], n_null_modes=2
                )
                K_l1 = np.zeros((B, sc_nom["d_ifm_nuis"].shape[0]), dtype=np.float64)
                for b in range(min(B, K_l1.shape[1])):
                    K_l1[b, b] = 0.015

                cfg_nom = HierarchicalControllerConfig(
                    fs_hz=sc_nom["fs_hz"],
                    k_io_samples=2,
                    l2_mu_fxlms=0.012,
                    aux_ref_start_idx=sc_nom["aux_ref_start_idx"],
                )
                ep_nom = run_hierarchical_closed_loop_episode(
                    x_ref_prim=sc_nom["x_ref_meas"],
                    d_ifm_nuis=sc_nom["d_ifm_nuis"],
                    d_ifp_nuis=sc_nom["d_ifp_nuis"],
                    d_mon_nuis=sc_nom["d_mon_nuis"],
                    p_orig_A_eval=sc_nom["p_orig_A_eval"],
                    p_off_B_nuis_eval=sc_nom["p_off_B_nuis_eval"],
                    G_eval_true=sc_nom["G_eval_rir"],
                    G_ifm_true=sc_nom["G_ifm_rir"],
                    G_ifp_true=sc_nom["G_ifp_rir"],
                    G_wout_true=sc_nom["G_wout_rir"],
                    G_mon_true=sc_nom["G_mon_rir"],
                    F_ref_true=sc_nom["F_ref_rir"],
                    W_l2_init=W_l2,
                    channel_specs=sc_nom["channel_specs"],
                    eval_coords=sc_nom["eval_coords"],
                    room_dims=sc_nom["room"].dimensions_m,
                    eval_start_sample=sc_nom["ev0"],
                    config=cfg_nom,
                    d_des_ifm=sc_nom["d_des_ifm"],
                    d_des_ifp=sc_nom["d_des_ifp"],
                    d_des_mon=sc_nom["d_des_ctrl"],
                    d_des_eval=sc_nom["d_des_eval"],
                    x_ref_des_leak=sc_nom["x_ref_des_leak"],
                    d_ext_airborne_eval=sc_nom["d_ext_airborne_eval"],
                    d_flank_eval=sc_nom["d_flank_eval"],
                    d_interior_eval=sc_nom["d_interior_eval"],
                    K_l1=K_l1,
                    P_preserve=P_pres,
                    l3_active_mask=sc_nom["l3_active_mask"],
                    seed=stable_seed_sha256("f4_nom", rid),
                )
                si_st = sc_nom["channel_specs"][0].si_feasibility_status
                r_nom = [
                    r.to_dict()
                    for r in _make_f4_result_rows(
                        arch_id=architecture_mode,
                        regime_id="bounded_occupied",
                        room_id=rid,
                        dataset_split=split_name,
                        dist_sha=sc_nom["disturbance_sha256"],
                        git_sha=git_sha,
                        ep_out=ep_nom,
                        solver_rel_res=rel_res,
                        execution_status=exec_status,
                        si_status=si_st,
                    )
                ]

                room_regimes: list[dict[str, Any]] = []
                if idx_r < 2:
                    for k_io in (1, 2, 4):
                        ep_k = run_hierarchical_closed_loop_episode(
                            x_ref_prim=sc_nom["x_ref_meas"], d_ifm_nuis=sc_nom["d_ifm_nuis"],
                            d_ifp_nuis=sc_nom["d_ifp_nuis"], d_mon_nuis=sc_nom["d_mon_nuis"],
                            p_orig_A_eval=sc_nom["p_orig_A_eval"], p_off_B_nuis_eval=sc_nom["p_off_B_nuis_eval"],
                            G_eval_true=sc_nom["G_eval_rir"], G_ifm_true=sc_nom["G_ifm_rir"],
                            G_ifp_true=sc_nom["G_ifp_rir"], G_wout_true=sc_nom["G_wout_rir"],
                            G_mon_true=sc_nom["G_mon_rir"], F_ref_true=sc_nom["F_ref_rir"],
                            W_l2_init=W_l2, channel_specs=sc_nom["channel_specs"],
                            eval_coords=sc_nom["eval_coords"], room_dims=sc_nom["room"].dimensions_m,
                            eval_start_sample=sc_nom["ev0"],
                            config=HierarchicalControllerConfig(
                                fs_hz=sc_nom["fs_hz"], k_io_samples=k_io, l2_mu_fxlms=0.012,
                                aux_ref_start_idx=sc_nom["aux_ref_start_idx"],
                            ),
                            d_des_ifm=sc_nom["d_des_ifm"], d_des_ifp=sc_nom["d_des_ifp"],
                            d_des_mon=sc_nom["d_des_ctrl"], d_des_eval=sc_nom["d_des_eval"],
                            x_ref_des_leak=sc_nom["x_ref_des_leak"],
                            K_l1=K_l1, P_preserve=P_pres, l3_active_mask=sc_nom["l3_active_mask"],
                            seed=stable_seed_sha256("f4_k", rid, k_io),
                        )
                        for b_n in PRIORITY_BANDS:
                            room_regimes.append({
                                "room_id": rid,
                                "sweep_type": "k_io_sweep",
                                "regime_label": f"k_io_{k_io}",
                                "k_io": k_io,
                                "band_hz": b_n,
                                "delta_active_global_db": float(ep_k["nuisance_metrics"]["bands"][b_n]["delta_active_global_db"]),
                                "desired_sound_attenuation_db": float(ep_k["desired_sound_metrics"]["desired_sound_attenuation_db"]),
                                "desired_sound_distortion_nmse_db": float(ep_k["desired_sound_metrics"]["desired_sound_distortion_nmse_db"]),
                                "speech_band_preservation_pct": float(ep_k["desired_sound_metrics"]["speech_band_preservation_pct"]),
                                "within_full_episode_si_bounds": bool(ep_k["si_bounds"]["within_full_episode_si_bounds"]),
                            })

                if heapq_diag_ref is None:
                    ctrl_hq = HierarchicalCellController(
                        W_l2_init=W_l2,
                        F_hat=sc_nom["F_ref_rir"],
                        G_wout_hat=sc_nom["G_wout_rir"],
                        channel_specs=sc_nom["channel_specs"],
                        config=HierarchicalControllerConfig(fs_hz=sc_nom["fs_hz"], k_io_samples=1, bg_chunk_samples=64),
                        K_l1=K_l1,
                        P_preserve=P_pres,
                        l3_active_mask=sc_nom["l3_active_mask"],
                    )
                    n_hq = min(2400, sc_nom["N"])
                    hq_res = run_hierarchical_heapq_schedule(
                        x_ref_prim=sc_nom["x_ref_meas"][:, :n_hq],
                        d_mon_prim=sc_nom["d_mon_nuis"][:, :n_hq],
                        d_eval_prim=sc_nom["p_off_B_nuis_eval"][:, :n_hq],
                        F_true=sc_nom["F_ref_rir"],
                        G_mon_true=sc_nom["G_mon_rir"],
                        G_eval_true=sc_nom["G_eval_rir"],
                        controller=ctrl_hq,
                        bg_deadline_ms=16.0,
                        fg_budget_us=1000.0,
                    )
                    heapq_diag_ref = hq_res["scheduler_diag"]

                del sc_nom
                gc.collect()

                # 2. Unconstrained stress regime (full room flanking/interior + moving occupant + azimuth drift + K_io=4)
                str_noise = ALL_8_NOISE_CLASSES[idx_r % len(ALL_8_NOISE_CLASSES)]
                str_des = DESIRED_SOUND_CLASSES[idx_r % len(DESIRED_SOUND_CLASSES)]
                sc_str = build_f4_occupied_room_scene(
                    room_entry,
                    twins,
                    noise_class=str_noise,
                    desired_class=str_des,
                    architecture_mode=architecture_mode,
                    duration_s=duration_s,
                    max_order=max_order,
                    moving_occupant=True,
                    source_move_deg=12.0,
                    unobs_scale=1.0,
                )
                W_str, rel_str, conv_str = W_l2, rel_res, conv_ok
                cfg_str = HierarchicalControllerConfig(
                    fs_hz=sc_str["fs_hz"],
                    k_io_samples=4,
                    l2_mu_fxlms=0.012,
                    aux_ref_start_idx=sc_str["aux_ref_start_idx"],
                )
                ep_str = run_hierarchical_closed_loop_episode(
                    x_ref_prim=sc_str["x_ref_meas"],
                    d_ifm_nuis=sc_str["d_ifm_nuis"],
                    d_ifp_nuis=sc_str["d_ifp_nuis"],
                    d_mon_nuis=sc_str["d_mon_nuis"],
                    p_orig_A_eval=sc_str["p_orig_A_eval"],
                    p_off_B_nuis_eval=sc_str["p_off_B_nuis_eval"],
                    G_eval_true=sc_str["G_eval_rir"],
                    G_ifm_true=sc_str["G_ifm_rir"],
                    G_ifp_true=sc_str["G_ifp_rir"],
                    G_wout_true=sc_str["G_wout_rir"],
                    G_mon_true=sc_str["G_mon_rir"],
                    F_ref_true=sc_str["F_ref_rir"],
                    W_l2_init=W_str,
                    channel_specs=sc_str["channel_specs"],
                    eval_coords=sc_str["eval_coords"],
                    room_dims=sc_str["room"].dimensions_m,
                    eval_start_sample=sc_str["ev0"],
                    config=cfg_str,
                    d_des_ifm=sc_str["d_des_ifm"],
                    d_des_ifp=sc_str["d_des_ifp"],
                    d_des_mon=sc_str["d_des_ctrl"],
                    d_des_eval=sc_str["d_des_eval"],
                    x_ref_des_leak=sc_str["x_ref_des_leak"],
                    d_ext_airborne_eval=sc_str["d_ext_airborne_eval"],
                    d_flank_eval=sc_str["d_flank_eval"],
                    d_interior_eval=sc_str["d_interior_eval"],
                    G_eval_end_true=sc_str["G_eval_end_rir"],
                    K_l1=K_l1,
                    P_preserve=P_pres,
                    l3_active_mask=sc_str["l3_active_mask"],
                    seed=stable_seed_sha256("f4_str", rid),
                )
                r_str = [
                    r.to_dict()
                    for r in _make_f4_result_rows(
                        arch_id=architecture_mode,
                        regime_id="unconstrained_moving",
                        room_id=rid,
                        dataset_split=split_name,
                        dist_sha=sc_str["disturbance_sha256"],
                        git_sha=git_sha,
                        ep_out=ep_str,
                        solver_rel_res=rel_str,
                        execution_status=("PASS" if conv_str else "INVALID"),
                        si_status=si_st,
                    )
                ]

                del sc_str
                gc.collect()

                room_des_rows: list[dict[str, Any]] = [
                    {
                        "room_id": rid,
                        "dataset_split": split_name,
                        "regime_id": "bounded_occupied",
                        "noise_class": "traffic",
                        "desired_class": "speech",
                        "moving_occupant": False,
                        "k_io": 2,
                        **ep_nom["desired_sound_metrics"],
                    },
                    {
                        "room_id": rid,
                        "dataset_split": split_name,
                        "regime_id": "unconstrained_moving",
                        "noise_class": str_noise,
                        "desired_class": str_des,
                        "moving_occupant": True,
                        "k_io": 4,
                        **ep_str["desired_sound_metrics"],
                    },
                ]

                # On first 2 rooms, run full 8-noise-class and 3-desired-class sweeps
                if idx_r < 2:
                    for n_cls in ALL_8_NOISE_CLASSES:
                        sc_n = build_f4_occupied_room_scene(
                            room_entry, twins, noise_class=n_cls, desired_class="speech",
                            architecture_mode=architecture_mode, duration_s=duration_s, max_order=max_order,
                        )
                        ep_n = run_hierarchical_closed_loop_episode(
                            x_ref_prim=sc_n["x_ref_meas"], d_ifm_nuis=sc_n["d_ifm_nuis"],
                            d_ifp_nuis=sc_n["d_ifp_nuis"], d_mon_nuis=sc_n["d_mon_nuis"],
                            p_orig_A_eval=sc_n["p_orig_A_eval"], p_off_B_nuis_eval=sc_n["p_off_B_nuis_eval"],
                            G_eval_true=sc_n["G_eval_rir"], G_ifm_true=sc_n["G_ifm_rir"],
                            G_ifp_true=sc_n["G_ifp_rir"], G_wout_true=sc_n["G_wout_rir"],
                            G_mon_true=sc_n["G_mon_rir"], F_ref_true=sc_n["F_ref_rir"],
                            W_l2_init=W_l2, channel_specs=sc_n["channel_specs"],
                            eval_coords=sc_n["eval_coords"], room_dims=sc_n["room"].dimensions_m,
                            eval_start_sample=sc_n["ev0"], config=cfg_nom,
                            d_des_ifm=sc_n["d_des_ifm"], d_des_ifp=sc_n["d_des_ifp"],
                            d_des_mon=sc_n["d_des_ctrl"], d_des_eval=sc_n["d_des_eval"],
                            x_ref_des_leak=sc_n["x_ref_des_leak"],
                            K_l1=K_l1, P_preserve=P_pres, l3_active_mask=sc_n["l3_active_mask"],
                            seed=stable_seed_sha256("f4_nc", rid, n_cls),
                        )
                        del sc_n
                        gc.collect()
                        for b_n in PRIORITY_BANDS:
                            room_regimes.append({
                                "room_id": rid,
                                "sweep_type": "noise_class",
                                "regime_label": n_cls,
                                "k_io": 2,
                                "band_hz": b_n,
                                "delta_active_global_db": float(ep_n["nuisance_metrics"]["bands"][b_n]["delta_active_global_db"]),
                                "desired_sound_attenuation_db": float(ep_n["desired_sound_metrics"]["desired_sound_attenuation_db"]),
                                "desired_sound_distortion_nmse_db": float(ep_n["desired_sound_metrics"]["desired_sound_distortion_nmse_db"]),
                                "speech_band_preservation_pct": float(ep_n["desired_sound_metrics"]["speech_band_preservation_pct"]),
                                "within_full_episode_si_bounds": bool(ep_n["si_bounds"]["within_full_episode_si_bounds"]),
                            })

                    for d_cls in DESIRED_SOUND_CLASSES:
                        sc_d = build_f4_occupied_room_scene(
                            room_entry, twins, noise_class="traffic", desired_class=d_cls,
                            architecture_mode=architecture_mode, duration_s=duration_s, max_order=max_order,
                            moving_occupant=True,
                        )
                        ep_d = run_hierarchical_closed_loop_episode(
                            x_ref_prim=sc_d["x_ref_meas"], d_ifm_nuis=sc_d["d_ifm_nuis"],
                            d_ifp_nuis=sc_d["d_ifp_nuis"], d_mon_nuis=sc_d["d_mon_nuis"],
                            p_orig_A_eval=sc_d["p_orig_A_eval"], p_off_B_nuis_eval=sc_d["p_off_B_nuis_eval"],
                            G_eval_true=sc_d["G_eval_rir"], G_ifm_true=sc_d["G_ifm_rir"],
                            G_ifp_true=sc_d["G_ifp_rir"], G_wout_true=sc_d["G_wout_rir"],
                            G_mon_true=sc_d["G_mon_rir"], F_ref_true=sc_d["F_ref_rir"],
                            W_l2_init=W_l2, channel_specs=sc_d["channel_specs"],
                            eval_coords=sc_d["eval_coords"], room_dims=sc_d["room"].dimensions_m,
                            eval_start_sample=sc_d["ev0"], config=cfg_nom,
                            d_des_ifm=sc_d["d_des_ifm"], d_des_ifp=sc_d["d_des_ifp"],
                            d_des_mon=sc_d["d_des_ctrl"], d_des_eval=sc_d["d_des_eval"],
                            x_ref_des_leak=sc_d["x_ref_des_leak"],
                            K_l1=K_l1, P_preserve=P_pres, l3_active_mask=sc_d["l3_active_mask"],
                            seed=stable_seed_sha256("f4_dc", rid, d_cls),
                        )
                        del sc_d
                        gc.collect()
                        room_des_rows.append({
                            "room_id": rid,
                            "dataset_split": split_name,
                            "regime_id": f"desired_sweep_{d_cls}",
                            "noise_class": "traffic",
                            "desired_class": d_cls,
                            "moving_occupant": True,
                            "k_io": 2,
                            **ep_d["desired_sound_metrics"],
                        })
                        for b_n in PRIORITY_BANDS:
                            room_regimes.append({
                                "room_id": rid,
                                "sweep_type": "desired_class",
                                "regime_label": d_cls,
                                "k_io": 2,
                                "band_hz": b_n,
                                "delta_active_global_db": float(ep_d["nuisance_metrics"]["bands"][b_n]["delta_active_global_db"]),
                                "desired_sound_attenuation_db": float(ep_d["desired_sound_metrics"]["desired_sound_attenuation_db"]),
                                "desired_sound_distortion_nmse_db": float(ep_d["desired_sound_metrics"]["desired_sound_distortion_nmse_db"]),
                                "speech_band_preservation_pct": float(ep_d["desired_sound_metrics"]["speech_band_preservation_pct"]),
                                "within_full_episode_si_bounds": bool(ep_d["si_bounds"]["within_full_episode_si_bounds"]),
                            })

                std_both = [*r_nom, *r_str]
                all_standard_rows.extend(std_both)
                bounded_rows.extend(r_nom)
                unconstrained_rows.extend(r_str)
                desired_pres_rows.extend(room_des_rows)
                regime_rows.extend(room_regimes)

                if conv_ok and conv_str:
                    ckpt_rec = {
                        **asdict(prov),
                        "standard_rows": std_both,
                        "bounded_rows": r_nom,
                        "unconstrained_rows": r_str,
                        "desired_pres_rows": room_des_rows,
                        "regime_rows": room_regimes,
                        "max_solver_res": max_solver_res,
                        "heapq_diag": heapq_diag_ref,
                    }
                    with ckpt_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(ckpt_rec, ensure_ascii=False) + "\n")

                print(
                    f"[F4] {idx_r + 1}/{len(selected_entries)} {rid} done "
                    f"(res={max_solver_res:.2e}, elapsed={time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )

                peak_rss_gb = max(peak_rss_gb, float(proc.memory_info().rss) / float(1024 ** 3))
                if peak_rss_gb > 21.42:
                    raise MemoryError(f"Host RAM hard ceiling 21.42 GB exceeded: {peak_rss_gb:.3f} GB")
                gc.collect()

            if heapq_diag_ref is None and selected_entries:
                sc_hq = build_f4_occupied_room_scene(
                    selected_entries[0],
                    twins,
                    noise_class="traffic",
                    desired_class="speech",
                    architecture_mode=architecture_mode,
                    duration_s=duration_s,
                    max_order=max_order,
                    unobs_scale=0.35,
                )
                W_hq, _, _ = _fit_converged_l2_fir(sc_hq)
                B_hq = len(sc_hq["channel_specs"])
                P_hq = DesiredSoundPreserver.compute_speech_nullspace_projector(
                    sc_hq["G_eval_f"], sc_hq["f_rir"], n_null_modes=2
                )
                K_hq = np.zeros((B_hq, sc_hq["d_ifm_nuis"].shape[0]), dtype=np.float64)
                for b_i in range(min(B_hq, K_hq.shape[1])):
                    K_hq[b_i, b_i] = 0.015
                ctrl_hq = HierarchicalCellController(
                    W_l2_init=W_hq,
                    F_hat=sc_hq["F_ref_rir"],
                    G_wout_hat=sc_hq["G_wout_rir"],
                    channel_specs=sc_hq["channel_specs"],
                    config=HierarchicalControllerConfig(fs_hz=sc_hq["fs_hz"], k_io_samples=1, bg_chunk_samples=64),
                    K_l1=K_hq,
                    P_preserve=P_hq,
                    l3_active_mask=sc_hq["l3_active_mask"],
                )
                n_hq = min(2400, sc_hq["N"])
                hq_res = run_hierarchical_heapq_schedule(
                    x_ref_prim=sc_hq["x_ref_meas"][:, :n_hq],
                    d_mon_prim=sc_hq["d_mon_nuis"][:, :n_hq],
                    d_eval_prim=sc_hq["p_off_B_nuis_eval"][:, :n_hq],
                    F_true=sc_hq["F_ref_rir"],
                    G_mon_true=sc_hq["G_mon_rir"],
                    G_eval_true=sc_hq["G_eval_rir"],
                    controller=ctrl_hq,
                    bg_deadline_ms=16.0,
                    fg_budget_us=1000.0,
                )
                heapq_diag_ref = hq_res["scheduler_diag"]
                del sc_hq
                gc.collect()

            audit_dict = guard.to_audit_dict()

    _, peak_heap_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    wall_s = time.perf_counter() - t_start
    peak_rss_gb = max(peak_rss_gb, float(proc.memory_info().rss) / float(1024 ** 3))

    verdict = evaluate_f4_acceptance_verdict(
        streaming_rows=all_standard_rows,
        bounded_regime_rows=bounded_rows,
        unconstrained_regime_rows=unconstrained_rows,
        heapq_diag=heapq_diag_ref,
        max_solver_rel_residual=max_solver_res,
        peak_rss_gb=peak_rss_gb,
    )

    def _write_csv(path: Path, rows_in: list[dict[str, Any]]) -> None:
        if not rows_in:
            path.write_text("", encoding="utf-8")
            return
        fields = list(dict.fromkeys(k for r in rows_in for k in r.keys()))
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, restval="")
            w.writeheader()
            for r in rows_in:
                w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})

    _write_csv(target_dir / "f4_results.csv", all_standard_rows)
    _write_csv(target_dir / "f4_desired_sound_preservation.csv", desired_pres_rows)
    _write_csv(target_dir / "f4_regime_matrix.csv", regime_rows)
    (target_dir / "f4_acceptance_verdict.json").write_text(
        json.dumps(verdict, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary = {
        "experiment_id": "F4_OCCUPIED_ROOM_CAUSAL_STREAMING",
        "protocol_version": F4_PROTOCOL_VERSION,
        "architecture_mode": architecture_mode,
        "rooms_evaluated": list(rooms),
        "n_rooms": len(rooms),
        "ya01_ya06_untouched": bool(audit_dict["ya01_ya06_untouched"]),
        "pf_final_and_reserve_untouched": bool(audit_dict["pf_final_and_reserve_untouched_in_dev"]),
        "split_guard_passed": bool(audit_dict["passed"]),
        "stale_checkpoints_invalidated": int(stale_count),
        "heapq_scheduler_diag": heapq_diag_ref,
        "verdict": verdict,
        "resource_telemetry": {
            "peak_rss_gb": round(peak_rss_gb, 4),
            "peak_tracemalloc_mb": round(float(peak_heap_bytes) / (1024.0 * 1024.0), 2),
            "wall_time_s": round(wall_s, 3),
            "ram_soft_target_gb": 19.0,
            "ram_hard_ceiling_gb": 21.42,
            "within_ram_envelope": bool(peak_rss_gb <= 21.42),
        },
    }
    (target_dir / "f4_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _plot_f4_summary(regime_rows, verdict, target_dir / "f4_occupied_room.png")
    _write_f4_report(summary, verdict, target_dir / "report_f4.md")

    manifest = collect_run_manifest(
        seed=F4_SEED,
        config_paths=[
            "configs/rooms/phase_f_splits.yaml",
            "configs/benchmarks/phase_f_gates.yaml",
            "configs/physics/phase_d1_architectures.yaml",
            "configs/speakers/drivers.yaml",
        ],
        dataset_paths=["data/input/traffic_urban_noise_48k.wav"],
        eval_window={
            "milestone": "M2_F4_OCCUPIED_ROOM",
            "fs_hz": 4800,
            "duration_s": duration_s,
            "n_rooms": len(rooms),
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
    res = run_f4_occupied_room_study()
    print(
        json.dumps(
            {
                "experiment_id": res["experiment_id"],
                "n_rooms": res["n_rooms"],
                "section_15_conclusion": res["verdict"]["section_15_conclusion"],
                "seven_dimensions": res["verdict"]["seven_dimensions"],
                "peak_rss_gb": res["resource_telemetry"]["peak_rss_gb"],
                "peak_tracemalloc_mb": res["resource_telemetry"]["peak_tracemalloc_mb"],
                "wall_time_s": res["resource_telemetry"]["wall_time_s"],
            },
            indent=2,
        )
    )
