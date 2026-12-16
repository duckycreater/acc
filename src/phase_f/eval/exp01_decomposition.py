"""
exp01_decomposition.py
Phase F (M1 — EXP-01): 16-Factor Monte Carlo Collapse Decomposition
(`D.1 ~5.1–5.6 dB` -> `M6.1 1.38 dB`) & Matched `A6` vs `A0` Monte Carlo Validation.

Implements SPEC §5 M1 EXP-01:
  1. Observed Historical Anchor Baseline (`R03`, `U01–U04`, `V01–V04`, `W01–W06`, `XA01–XA06`)
     loaded via Phase F historical mode (without `SplitAccessGuard`, zero `YA01–YA06` reads).
  2. Paired Common-Random-Numbers (CRN) LHS Monte Carlo suite (`N_mc = 24` stratified rooms)
     decomposing ALL 16 factors (`F01..F16`) via:
       - Sequential cumulative waterfall (`D.1 anchor` -> `M6.1 physical` -> `BUG-058` -> `A6`)
       - Add-one-in (from nominal D.1) & Leave-one-out (from full M6.1 stress)
       - 5-group factorial interactions & Sobol first-order (S_i) / total-order (S_Ti)
       - Spearman rank correlations across the 24 MC rooms
       - Explicit `BUG-057` (`K_io in {1, 2, 4, 8, 16}` + `electrical_delay_us`) and `BUG-058`
         (`legacy_bug058_iid_mixing=True` vs 3D ISM) isolation
  3. Full `N_mc = 108` paired `A0_frozen_d1` vs `A6_m62_extended_fir_robust` vs physical-3D-ISM
     validation check (`BUG-059` & `BUG-058`), reporting `[0, N)` SI bounds, `worst_p05_amp_db`,
     `cov3/cov6/cov10`%, 95% bootstrap CIs, and Track A M7 readiness.

Contracts:
  - PhaseFSplitGuard(integrity_mode="development") — NEVER touches YA01–YA06, PF_FINAL, PF_RESERVE
  - acquire_compute_slot(track="track_b", ...) + single-thread BLAS/OMP/Torch
  - Checkpointed jsonl keyed by (git_commit_sha, config_sha256, room_id, arch_id, seed)
  - Zero hardcoded Windows drive/user path literals
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, replace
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
import scipy.signal as signal
import scipy.stats as stats
import soundfile as sf
import yaml

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.dsp.causal_wiener_m4 import _design_modal_bandpass
from src.dsp.commissioning_d1 import run_sequential_commissioning_d1
from src.evaluation.reproducibility import collect_run_manifest
from src.optimization.spatial_grids import SpatialPointSets, _make_3d_grid, build_spatial_point_sets
from src.optimization.topology_optimizer_m3 import (
    generate_m3_topology_positions,
    generate_reference_mic_positions,
)
from src.dsp.virtual_sensing_spe_m5 import generate_physical_monitor_mics
from src.phase_f.control.kio_latency_controller import ALLOWED_K_IO_SAMPLES
from src.phase_f.control.paired_mc_controllers import run_paired_controller_episode
from src.phase_f.integrity.reporting_schema import (
    CheckpointProvenance,
    filter_valid_checkpoints,
)
from src.phase_f.integrity.splits_f import PhaseFSplitGuard, assert_room_ids_allowed
from src.phase_f.physics.physical_mc_disturbance import (
    ALL_8_NOISE_CLASSES,
    MonteCarloRoomSpec,
    _apply_secondary_path_mismatch,
    _bootstrap_ci95,
    _classify_failure_cluster,
    build_perturbed_speaker_twin,
    build_physical_3d_ism_disturbance_plant,
    compute_mc_scene_and_mon_rirs,
    generate_monte_carlo_rooms,
)
from src.physics.modal_solver import RoomSpec
from src.physics.speaker_twin_v2 import DriverParamsSI, SpeakerDigitalTwinV2, load_driver_from_yaml
from src.utils.env_setup import configure_e_drive_env, enforce_torch_single_thread, verify_e_drive_env
from src.utils.resource_scheduler import ResourceScheduler, acquire_compute_slot


REPO_ROOT: Path = Path(__file__).resolve().parents[3]
EXP01_SEED: int = 20261216
EXP01_PROTOCOL_VERSION: str = "v5.0_exp01_rev2"

HISTORICAL_ANCHOR_IDS: tuple[str, ...] = (
    "R03",
    "U01", "U02", "U03", "U04",
    "V01", "V02", "V03", "V04",
    "W01", "W02", "W03", "W04", "W05", "W06",
    "XA01", "XA02", "XA03", "XA04", "XA05", "XA06",
)

FACTOR_DEFS: tuple[tuple[str, str, str], ...] = (
    ("F01_room_geometry", "Room Geometry (Lx, Ly, Lz)", "G1_room_facade"),
    ("F02_rt60_and_nonuniform_abs", "RT60 & Non-Uniform Absorption", "G1_room_facade"),
    ("F03_aperture_geometry", "Aperture Location (y, z)", "G1_room_facade"),
    ("F04_source_azimuth_and_motion", "Exterior Azimuth & Motion", "G4_drift_kio_latency"),
    ("F05_spatial_coherence_loss", "Exterior Spatial Coherence Loss", "G2_disturbance_floors"),
    ("F06_flanking_energy", "Structure-Borne Flanking (3D ISM)", "G2_disturbance_floors"),
    ("F07_interior_disturbance", "Interior Disturbance (3D ISM)", "G2_disturbance_floors"),
    ("F08_actuator_and_mic_mounting_jitter", "Actuator/Mic Mounting Jitter", "G3_jitter_comm"),
    ("F09_roving_comm_jitter_and_seed", "Roving Commissioning Jitter & Seed", "G3_jitter_comm"),
    ("F10_sec_path_drift", "Secondary-Path Drift (Phase & Gain)", "G4_drift_kio_latency"),
    ("F11_clock_sync_and_ppm_drift", "Clock Sync Offset & PPM Drift", "G4_drift_kio_latency"),
    ("F12_kio_and_electrical_delay", "K_io=4 Frame Delay & Elec Latency", "G4_drift_kio_latency"),
    ("F13_sensor_dropouts", "Sensor Dropout Bursts", "G5_dropouts_ts_window"),
    ("F14_driver_ts_spread", "Driver T/S Spread (Re/Bl/Cms/Rms)", "G5_dropouts_ts_window"),
    ("F15_eval_window_and_ism_order", "Eval Window & ISM Order (3 vs 6)", "G5_dropouts_ts_window"),
    ("F16_controller_variant", "Controller Variant (A6 vs A0)", "G6_controller"),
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


def _load_decimated_audio(wav_path: Path, fs_target: int) -> np.ndarray:
    x, fs_in = sf.read(str(wav_path))
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if fs_in == fs_target:
        return x
    q = fs_in // fs_target
    sos_aa = signal.butter(6, 0.85 / float(q), btype="low", output="sos")
    xf = signal.sosfilt(sos_aa, x)
    return np.ascontiguousarray(xf[::q], dtype=np.float64)


def _generate_split_independent_audio(
    base_wav: np.ndarray,
    fs_hz: int,
    *,
    split_seed: int,
    duration_s: float,
    use_raw_for_regression: bool = False,
) -> np.ndarray:
    n_out = int(round(duration_s * fs_hz))
    if use_raw_for_regression and base_wav.size >= n_out:
        s = base_wav[:n_out].copy()
        return s / max(float(np.std(s)), 1e-12)
    rng = np.random.default_rng(int(split_seed))
    nfft = 1 << int(np.ceil(np.log2(max(n_out, base_wav.size))))
    pad = np.zeros(nfft, dtype=np.float64)
    nc = min(base_wav.size, nfft)
    pad[:nc] = base_wav[:nc]
    mag = np.abs(np.fft.rfft(pad))
    ph = np.exp(1j * rng.uniform(-np.pi, np.pi, size=mag.shape))
    ph[0] = 1.0
    if nfft % 2 == 0:
        ph[-1] = 1.0
    s = np.fft.irfft(mag * ph, n=nfft)[:n_out]
    t = np.arange(n_out, dtype=np.float64) / float(fs_hz)
    env = 1.0 + 0.25 * np.sin(2.0 * np.pi * 0.23 * t + rng.uniform(0.0, 2.0 * np.pi))
    s = s * np.maximum(env, 0.45)
    return s / max(float(np.std(s)), 1e-12)


def _build_audio_suite(fs_hz: int, duration_s: float = 16.0) -> tuple[dict[str, np.ndarray], np.ndarray]:
    data_dir = REPO_ROOT / "data" / "input"
    base_wavs = {
        "traffic": _load_decimated_audio(data_dir / "traffic_urban_noise_48k.wav", fs_hz),
        "karaoke": _load_decimated_audio(data_dir / "karaoke_neighbor_48k.wav", fs_hz),
        "construction": _load_decimated_audio(data_dir / "construction_site_48k.wav", fs_hz),
        "rain": _load_decimated_audio(data_dir / "nature_rain_stream_48k.wav", fs_hz),
        "speech": _load_decimated_audio(data_dir / "speech_conversation_48k.wav", fs_hz),
    }
    n_req = int(round(duration_s * fs_hz))
    audio_map: dict[str, np.ndarray] = {}
    for nc in ALL_8_NOISE_CLASSES:
        seed = stable_seed_sha256("exp01_audio", nc, EXP01_SEED)
        if nc in ("traffic", "karaoke", "construction", "rain", "speech"):
            audio_map[nc] = _generate_split_independent_audio(
                base_wavs[nc], fs_hz, split_seed=seed, duration_s=duration_s, use_raw_for_regression=False
            )
        elif nc == "hvac":
            rng = np.random.default_rng(seed)
            t = np.arange(n_req, dtype=np.float64) / float(fs_hz)
            tonal = (
                0.75 * np.sin(2.0 * np.pi * 60.0 * t + rng.uniform(0, 2 * np.pi))
                + 1.00 * np.sin(2.0 * np.pi * 120.0 * t + rng.uniform(0, 2 * np.pi))
                + 0.65 * np.sin(2.0 * np.pi * 180.0 * t + rng.uniform(0, 2 * np.pi))
                + 0.35 * np.sin(2.0 * np.pi * 240.0 * t + rng.uniform(0, 2 * np.pi))
            )
            bb = _generate_split_independent_audio(
                base_wavs["traffic"], fs_hz, split_seed=seed + 1, duration_s=duration_s, use_raw_for_regression=False
            )
            s = tonal + 0.40 * (bb / max(float(np.std(bb)), 1e-12))
            audio_map[nc] = s / max(float(np.std(s)), 1e-12)
        elif nc == "mixture_traffic_speech":
            s_t = _generate_split_independent_audio(
                base_wavs["traffic"], fs_hz, split_seed=seed + 2, duration_s=duration_s, use_raw_for_regression=False
            )
            s_s = _generate_split_independent_audio(
                base_wavs["speech"], fs_hz, split_seed=seed + 3, duration_s=duration_s, use_raw_for_regression=False
            )
            s = 0.70 * s_t + 0.70 * s_s
            audio_map[nc] = s / max(float(np.std(s)), 1e-12)
        else:  # transient_impact
            rng = np.random.default_rng(seed)
            s_t = _generate_split_independent_audio(
                base_wavs["traffic"], fs_hz, split_seed=seed + 4, duration_s=duration_s, use_raw_for_regression=False
            )
            imp = np.zeros(n_req, dtype=np.float64)
            for t_imp in np.arange(1.2, duration_s - 0.5, 2.2):
                k0 = int(round(t_imp * fs_hz))
                dur_k = min(int(0.18 * fs_hz), n_req - k0)
                if dur_k > 4:
                    tau = np.arange(dur_k, dtype=np.float64) / float(fs_hz)
                    imp[k0 : k0 + dur_k] += 3.5 * np.exp(-tau / 0.035) * rng.standard_normal(dur_k)
            s = 0.65 * s_t + imp
            audio_map[nc] = s / max(float(np.std(s)), 1e-12)

    cal_audio = _generate_split_independent_audio(
        base_wavs["traffic"], fs_hz, split_seed=stable_seed_sha256("exp01_cal", EXP01_SEED), duration_s=24.0, use_raw_for_regression=False
    )
    return audio_map, cal_audio


def _load_historical_anchor_rooms() -> list[RoomSpec]:
    """
    Load observed historical anchor rooms (`R03`, `U01–U04`, `V01–V04`, `W01–W06`, `XA01–XA06`)
    WITHOUT `SplitAccessGuard` and BEFORE `PhaseFSplitGuard` context (SPEC §2.3).
    """
    b10 = yaml.safe_load((REPO_ROOT / "configs" / "rooms" / "benchmark_10_rooms.yaml").read_text(encoding="utf-8"))
    c1 = yaml.safe_load((REPO_ROOT / "configs" / "rooms" / "phase_c1_rooms.yaml").read_text(encoding="utf-8"))
    c2 = yaml.safe_load((REPO_ROOT / "configs" / "rooms" / "phase_c2_rooms.yaml").read_text(encoding="utf-8"))
    d_cfg = yaml.safe_load((REPO_ROOT / "configs" / "rooms" / "phase_d_rooms.yaml").read_text(encoding="utf-8"))
    d1_cfg = yaml.safe_load((REPO_ROOT / "configs" / "rooms" / "phase_d1_splits.yaml").read_text(encoding="utf-8"))

    specs: list[RoomSpec] = []

    def _from_dict(rid: str, entry: dict[str, Any]) -> RoomSpec:
        dims = tuple(float(x) for x in entry["dimensions_m"])
        if "primary_aperture_m" in entry:
            ap = tuple(float(x) for x in entry["primary_aperture_m"])
        else:
            rel = entry.get("primary_aperture_rel", [0.02, 0.50, 0.50])
            ap = (0.05, float(rel[1]) * dims[1], float(rel[2]) * dims[2])
        return RoomSpec(
            room_id=rid,
            name=str(entry.get("name", rid)),
            dimensions_m=dims,
            rt60_s=float(entry["rt60_s"]),
            primary_aperture_m=ap,
            held_out=False,
        )

    specs.append(_from_dict("R03", b10["rooms"]["R03"]))
    for rid, entry in c1["final_test_c1_rooms"].items():
        specs.append(_from_dict(rid, entry))
    for rid, entry in c2["final_test_c2_rooms"].items():
        specs.append(_from_dict(rid, entry))
    for entry in d_cfg["final_test_d_rooms"]:
        specs.append(_from_dict(str(entry["id"]), entry))
    for entry in d1_cfg["final_test_track_a_rooms"]:
        specs.append(_from_dict(str(entry["id"]), entry))

    assert_room_ids_allowed([s.room_id for s in specs])
    return specs


def _nominal_d1_spec(room: RoomSpec, comm_seed: int = 20261212, ep_seed: int = 20261212) -> MonteCarloRoomSpec:
    lx, ly, lz = room.dimensions_m
    _, ay, az = room.primary_aperture_m
    return MonteCarloRoomSpec(
        room_id=room.room_id,
        archetype="historical_nominal",
        lx_m=lx,
        ly_m=ly,
        lz_m=lz,
        rt60_s=room.rt60_s,
        aperture_y_frac=float(ay / max(ly, 1e-6)),
        aperture_z_frac=float(az / max(lz, 1e-6)),
        wall_abs_spread=0.0,
        source_azimuth_deg=15.0,
        source_move_deg=0.0,
        spatial_coherence=1.0,
        actuator_pos_jitter_m=0.0,
        mic_pos_jitter_m=0.0,
        roving_jitter_m=0.015,
        sec_path_drift_samples=0.0,
        sec_path_gain_mismatch_pct=0.0,
        clock_offset_samples=0.0,
        clock_drift_ppm=0.0,
        sensor_dropout_mode="none",
        sensor_dropout_dur_s=0.0,
        electrical_delay_us=300.0,
        driver_re_delta_pct=0.0,
        driver_bl_delta_pct=0.0,
        driver_cms_delta_pct=0.0,
        driver_rms_delta_pct=0.0,
        flanking_energy_ratio=0.0,
        interior_disturb_ratio=0.0,
        comm_seed=comm_seed,
        episode_seed=ep_seed,
    )


def _room_and_grids_from_spec(
    spec: MonteCarloRoomSpec,
    *,
    sensitivity_grid: bool = False,
) -> tuple[RoomSpec, Any, np.ndarray, np.ndarray, np.ndarray]:
    dims = (spec.lx_m, spec.ly_m, spec.lz_m)
    ap = (0.05, spec.aperture_y_frac * spec.ly_m, spec.aperture_z_frac * spec.lz_m)
    room = RoomSpec(
        room_id=spec.room_id,
        name=f"{spec.room_id}_{spec.archetype}",
        dimensions_m=dims,
        rt60_s=spec.rt60_s,
        primary_aperture_m=ap,
        held_out=True,
    )
    if sensitivity_grid:
        ctrl, _, _ = _make_3d_grid(dims, 4, 3, [1.05, 1.45], 0.35, 0.0, 0.0)
        val, vx, vy = _make_3d_grid(dims, 5, 4, [1.00, 1.45], 0.35, 0.25, 0.25)
        grids = SpatialPointSets(
            control_coords=ctrl,
            validation_coords=val,
            stress_coords=val,
            validation_heights_m=(1.00, 1.45),
            validation_xy_shape=(4, 5),
            validation_grid_x=vx,
            validation_grid_y=vy,
        )
    else:
        grid_spec = {
            "wall_margin_m": 0.35,
            "control_grid_xy": [4, 3],
            "control_heights_m": [1.05, 1.45],
            "validation_grid_xy": [10, 10],
            "validation_heights_m": [0.90, 1.20, 1.55],
        }
        grids = build_spatial_point_sets(room, grid_spec)
    refs = generate_reference_mic_positions(room, n_refs=2)
    mons = generate_physical_monitor_mics(room, n_mics=8)
    bars = generate_m3_topology_positions(room, "boundary_frame_asym", 6)
    return room, grids, refs, mons, bars


def _commission_spec(
    room: RoomSpec,
    spec: MonteCarloRoomSpec,
    grids: Any,
    bars: np.ndarray,
    sc_comm: dict[str, Any],
    mon_comm: dict[str, np.ndarray],
    true_spk: SpeakerDigitalTwinV2,
    cal_audio: np.ndarray,
    *,
    fs_hz: int = 4000,
    ism_order: int = 3,
    band_hz: tuple[float, float] = (80.0, 250.0),
    tag: str = "exp01",
) -> dict[str, Any]:
    return run_sequential_commissioning_d1(
        room,
        bars,
        grids.control_coords,
        sc_comm,
        mon_comm,
        true_spk,
        cal_audio,
        spe_method="M3_multisine_bayesian_rir",
        n_cal_points=24,
        electrical_delay_us=float(spec.electrical_delay_us),
        fs_hz=fs_hz,
        spe_probe_s_per_pt=3.1,
        pos_jitter_m=float(spec.roving_jitter_m),
        band_hz=band_hz,
        replicate_tag=f"{tag}_{spec.room_id}_{spec.comm_seed}",
        ism_order=ism_order,
    )


def _eval_paired_case(
    *,
    spec: MonteCarloRoomSpec,
    room: RoomSpec,
    grids: Any,
    sc_eval: dict[str, Any],
    mon_eval: dict[str, np.ndarray],
    cal: dict[str, Any],
    nominal_spk: SpeakerDigitalTwinV2,
    true_spk: SpeakerDigitalTwinV2,
    audio_sig: np.ndarray,
    noise_type: str,
    variant: str = "A0_frozen_d1",
    k_io: int = 1,
    fs_hz: int = 4000,
    duration_s: float = 10.0,
    eval_start_s: float = 4.5,
    legacy_bug058_iid_mixing: bool = False,
    ep_seed: int = 20261216,
    dataset_split: str = "MC_LHS_24",
) -> dict[str, Any]:
    band_modal = (80.0, 250.0)
    eff_fb = 0.05 * (10.0 ** (-18.0 / 20.0))
    n_ep = int(round(duration_s * fs_hz))
    ev0 = int(round(eval_start_s * fs_hz))

    plant = build_physical_3d_ism_disturbance_plant(
        scene_rirs=sc_eval,
        mon_rirs=mon_eval,
        speaker=true_spk,
        source_audio=audio_sig,
        spec=spec,
        n_samples=n_ep,
        eval_start_sample=ev0,
        eff_fb_gain=eff_fb,
        band_hz=band_modal,
        noise_seed=ep_seed,
        legacy_bug058_iid_mixing=legacy_bug058_iid_mixing,
        enable_coherence_loss=True,
        enable_flanking=True,
        enable_interior_disturbance=True,
    )
    res = run_paired_controller_episode(
        plant=plant,
        controller_variant=variant,
        K_io=k_io,
        cal=cal,
        speaker_nom=nominal_spk,
        speaker_true=true_spk,
        eff_fb_gain=eff_fb,
        io_delay_samples=k_io,
        band_hz=band_modal,
        eval_coords=grids.validation_coords,
        room_dims=room.dimensions_m,
        architecture_id="boundary_frame_asym_6B",
        dataset_split=dataset_split,
        room_id=spec.room_id,
        disturbance_realization_id=f"{spec.room_id}_{noise_type}_k{k_io}",
        seed=ep_seed + 17,
    )
    res["noise_type"] = noise_type
    res["roving_spe_modal_db"] = float(cal["audit"]["sequential_roving_spe_modal_db"])
    res["rmt_heldout_nmse_db"] = float(cal["audit"]["sequential_rmt_heldout_nmse_db"])
    res["failure_cluster"] = _classify_failure_cluster(res, spec)
    return res


def _apply_factor_toggle(
    base_spec: MonteCarloRoomSpec,
    full_spec: MonteCarloRoomSpec,
    active_factors: set[str],
    *,
    comm_seed_nominal: int = 20261212,
    short_window: bool = False,
) -> tuple[MonteCarloRoomSpec, int, int, float, float]:
    """
    Construct a CRN-paired `MonteCarloRoomSpec` + `(k_io, ism_order, duration_s, eval_start_s)`
    where ONLY factors in `active_factors` take `full_spec` values, and all others stay at
    unperturbed D.1 nominal values (`base_spec`).
    """
    kw: dict[str, Any] = {}
    if "F01_room_geometry" in active_factors:
        kw["lx_m"] = full_spec.lx_m
        kw["ly_m"] = full_spec.ly_m
        kw["lz_m"] = full_spec.lz_m
    if "F02_rt60_and_nonuniform_abs" in active_factors:
        kw["rt60_s"] = full_spec.rt60_s
        kw["wall_abs_spread"] = full_spec.wall_abs_spread
    if "F03_aperture_geometry" in active_factors:
        kw["aperture_y_frac"] = full_spec.aperture_y_frac
        kw["aperture_z_frac"] = full_spec.aperture_z_frac
    if "F04_source_azimuth_and_motion" in active_factors:
        kw["source_azimuth_deg"] = full_spec.source_azimuth_deg
        kw["source_move_deg"] = full_spec.source_move_deg
    if "F05_spatial_coherence_loss" in active_factors:
        kw["spatial_coherence"] = full_spec.spatial_coherence
    if "F06_flanking_energy" in active_factors:
        kw["flanking_energy_ratio"] = full_spec.flanking_energy_ratio
    if "F07_interior_disturbance" in active_factors:
        kw["interior_disturb_ratio"] = full_spec.interior_disturb_ratio
    if "F08_actuator_and_mic_mounting_jitter" in active_factors:
        kw["actuator_pos_jitter_m"] = full_spec.actuator_pos_jitter_m
        kw["mic_pos_jitter_m"] = full_spec.mic_pos_jitter_m
    if "F09_roving_comm_jitter_and_seed" in active_factors:
        kw["roving_jitter_m"] = full_spec.roving_jitter_m
        kw["comm_seed"] = full_spec.comm_seed
    else:
        kw["comm_seed"] = comm_seed_nominal
    if "F10_sec_path_drift" in active_factors:
        kw["sec_path_drift_samples"] = full_spec.sec_path_drift_samples
        kw["sec_path_gain_mismatch_pct"] = full_spec.sec_path_gain_mismatch_pct
    if "F11_clock_sync_and_ppm_drift" in active_factors:
        kw["clock_offset_samples"] = full_spec.clock_offset_samples
        kw["clock_drift_ppm"] = full_spec.clock_drift_ppm
    if "F12_kio_and_electrical_delay" in active_factors:
        kw["electrical_delay_us"] = full_spec.electrical_delay_us
        k_io = 4
    else:
        k_io = 1
    if "F13_sensor_dropouts" in active_factors:
        kw["sensor_dropout_mode"] = full_spec.sensor_dropout_mode
        kw["sensor_dropout_dur_s"] = full_spec.sensor_dropout_dur_s
    if "F14_driver_ts_spread" in active_factors:
        kw["driver_re_delta_pct"] = full_spec.driver_re_delta_pct
        kw["driver_bl_delta_pct"] = full_spec.driver_bl_delta_pct
        kw["driver_cms_delta_pct"] = full_spec.driver_cms_delta_pct
        kw["driver_rms_delta_pct"] = full_spec.driver_rms_delta_pct

    if "F15_eval_window_and_ism_order" in active_factors:
        ism_order = 3
        duration_s = 4.5 if short_window else 10.0
        eval_start_s = 1.8 if short_window else 4.5
    else:
        ism_order = 5 if short_window else 6
        duration_s = 6.0 if short_window else 14.0
        eval_start_s = 2.5 if short_window else 6.0

    spec_out = replace(base_spec, **kw)
    return spec_out, k_io, ism_order, duration_s, eval_start_s


def _plot_exp01_waterfall(
    waterfall_rows: list[dict[str, Any]],
    sensitivity_rows: list[dict[str, Any]],
    a6_vs_d1_summary: dict[str, Any],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=160)
    plt.rcParams.update({"font.size": 9})

    # Panel A: Sequential Waterfall (Anchor -> 16 factors -> BUG-058 -> A6)
    ax = axes[0, 0]
    wf = [r for r in waterfall_rows if r["stage_type"] in ("anchor", "factor_step", "bug058_artifact", "controller_a6")]
    labels = [r["short_label"] for r in wf]
    means = [float(r["mean_dl_db"]) for r in wf]
    deltas = [float(r["delta_step_db"]) for r in wf]
    x = np.arange(len(wf))
    cols = []
    for r, d in zip(wf, deltas):
        if r["stage_type"] == "anchor":
            cols.append("#2b6cb0")
        elif r["stage_type"] == "bug058_artifact":
            cols.append("#805ad5")
        elif r["stage_type"] == "controller_a6":
            cols.append("#2f855a")
        else:
            cols.append("#c53030" if d < 0 else "#38a169")
    ax.plot(x, means, marker="o", linewidth=1.8, color="#1a202c", zorder=3)
    ax.bar(x, means, width=0.58, color=cols, alpha=0.65, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("Mean Traffic Attenuation [dB] (80-250 Hz)")
    ax.set_title("(a) 16-Factor Sequential Performance-Loss Waterfall (N_mc=24)")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel B: Add-one-in vs Leave-one-out Factor Impact
    ax = axes[0, 1]
    f_rows = [r for r in sensitivity_rows if r["factor_id"].startswith("F")]
    f_labels = [r["factor_id"].split("_")[0] for r in f_rows]
    add_vals = [float(r["add_one_in_delta_db"]) for r in f_rows]
    loo_vals = [float(r["leave_one_out_delta_db"]) for r in f_rows]
    y_pos = np.arange(len(f_rows))
    ax.barh(y_pos - 0.18, add_vals, height=0.35, label="Add-one-in (from D.1)", color="#dd6b20")
    ax.barh(y_pos + 0.18, loo_vals, height=0.35, label="Leave-one-out (from M6.1)", color="#3182ce")
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(f_labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Delta Traffic Attenuation [dB]")
    ax.set_title("(b) Paired Add-One-In vs Leave-One-Out Factor Contributions")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel C: Paired K_io sweep (BUG-057) & Sobol Group Sensitivity
    ax = axes[1, 0]
    g_rows = [r for r in sensitivity_rows if r["factor_id"].startswith("G")]
    if g_rows:
        g_lbl = [r["factor_id"] for r in g_rows]
        s1 = [float(r["sobol_first_order"]) for r in g_rows]
        st = [float(r["sobol_total_order"]) for r in g_rows]
        gx = np.arange(len(g_rows))
        ax.bar(gx - 0.18, s1, width=0.35, label="Sobol S_i (1st order)", color="#2f855a")
        ax.bar(gx + 0.18, st, width=0.35, label="Sobol S_Ti (Total)", color="#2b6cb0")
        ax.set_xticks(gx)
        ax.set_xticklabels(g_lbl, rotation=22, ha="right", fontsize=8)
        ax.set_ylabel("Sobol Variance Index")
        ax.set_title("(c) Grouped Factorial Sobol Sensitivity (G1..G5)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    # Panel D: Matched 108-room A0 vs A6 vs K_io=1 vs BUG-058 (BUG-059)
    ax = axes[1, 1]
    arm_keys = ["A0_K4_phys3d", "A6_K4_phys3d", "A0_K1_phys3d", "A0_K4_bug058_iid"]
    arm_names = ["A0 (K_io=4\n3D ISM)", "A6 (K_io=4\n3D ISM)", "A0 (K_io=1\n3D ISM)", "A0 (K_io=4\nBUG-058 IID)"]
    arm_means = [a6_vs_d1_summary["arms"][k]["traffic_dl_ci95"]["mean"] for k in arm_keys]
    arm_lo = [arm_means[i] - a6_vs_d1_summary["arms"][arm_keys[i]]["traffic_dl_ci95"]["ci95_lo"] for i in range(4)]
    arm_hi = [a6_vs_d1_summary["arms"][arm_keys[i]]["traffic_dl_ci95"]["ci95_hi"] - arm_means[i] for i in range(4)]
    ax.bar(np.arange(4), arm_means, yerr=[arm_lo, arm_hi], capsize=5, color=["#c53030", "#2b6cb0", "#38a169", "#805ad5"], alpha=0.85)
    ax.axhline(3.0, color="#2f855a", linestyle="--", linewidth=1.0, label="M6.4 Traffic >= 3.0 dB")
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(arm_names, fontsize=8)
    ax.set_ylabel("Mean Traffic Attenuation [dB] (95% CI)")
    ax.set_title("(d) Matched N_mc=108 Validation: A0 vs A6 vs K_io=1 vs BUG-058")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("AAS-Bar V5.0 Phase F — EXP-01: 16-Factor Monte Carlo Collapse Decomposition", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def _write_exp01_report(summary: dict[str, Any], wf_rows: list[dict[str, Any]], sens_rows: list[dict[str, Any]], out_md: Path) -> None:
    lines = [
        "# AAS-Bar V5.0 Phase F — EXP-01 Report: 16-Factor Monte Carlo Collapse Decomposition",
        "",
        f"- **Protocol Version:** `{EXP01_PROTOCOL_VERSION}`",
        f"- **Anchor Baseline (21 Unperturbed Historical Rooms):** `A0_frozen_d1` mean traffic = `{summary['anchor_baseline']['mean_traffic_dl_db']:.3f} dB` (95% CI `{summary['anchor_baseline']['traffic_ci95']['ci95_lo']}..{summary['anchor_baseline']['traffic_ci95']['ci95_hi']}` dB)",
        f"- **Paired CRN LHS MC Suite (`N_mc = {summary['n_mc_paired']}`):** Nominal D.1 `{summary['paired_summary']['s0_nominal_mean_db']:.3f} dB` -> Full Physical M6.1 `{summary['paired_summary']['s1_physical_mean_db']:.3f} dB` (`BUG-058` i.i.d. `{summary['paired_summary']['s1_bug058_iid_mean_db']:.3f} dB`, `A6` `{summary['paired_summary']['s1_a6_physical_mean_db']:.3f} dB`)",
        f"- **Matched `N_mc = {summary['n_mc_full']}` Validation (`BUG-059`):** `A0 (K_io=4, 3D ISM) = {summary['mc108_summary']['arms']['A0_K4_phys3d']['traffic_dl_ci95']['mean']:.3f} dB`, `A6 (K_io=4, 3D ISM) = {summary['mc108_summary']['arms']['A6_K4_phys3d']['traffic_dl_ci95']['mean']:.3f} dB`, `A0 (K_io=1, 3D ISM) = {summary['mc108_summary']['arms']['A0_K1_phys3d']['traffic_dl_ci95']['mean']:.3f} dB` -> **Track A M7 Readiness = `{summary['mc108_summary']['track_a_m7_decision']}`**",
        f"- **Split Isolation:** `YA01–YA06` untouched (`{summary['ya01_ya06_untouched']}`), `PF_FINAL` & `PF_RESERVE` untouched (`{summary['pf_final_and_reserve_untouched']}`)",
        f"- **Host RAM:** peak RSS = `{summary['resource_telemetry']['peak_rss_gb']} GB` (soft `< 19.0 GB`, hard `<= 21.42 GB`), wall time = `{summary['resource_telemetry']['wall_time_s']} s`",
        "",
        "## 1. Sequential Performance-Loss Waterfall (`D.1 -> M6.1 -> BUG-058 -> A6`)",
        "",
        "| Step | Stage | Mean Traffic dL (dB) | Step Delta (dB) | Cov6% | Worst P05 Amp (dB) | SI Pass% |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in wf_rows:
        lines.append(
            f"| `{r['step_id']}` | {r['label']} | {r['mean_dl_db']:.3f} | {r['delta_step_db']:+.3f} | {r['mean_cov6_pct']:.1f}% | {r['max_worst_p05_amp_db']:.2f} | {r['si_pass_pct']:.1f}% |"
        )

    lines.extend([
        "",
        "## 2. 16-Factor Paired Sensitivity (`Add-One-In`, `Leave-One-Out`, Spearman, & Grouped Sobol)",
        "",
        "| ID | Factor / Group | Add-One-In (dB) | Leave-One-Out (dB) | Spearman rho | Sobol S_i | Sobol S_Ti |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for r in sens_rows:
        s1 = f"{r['sobol_first_order']:.3f}" if r.get("sobol_first_order") is not None else "—"
        st = f"{r['sobol_total_order']:.3f}" if r.get("sobol_total_order") is not None else "—"
        lines.append(
            f"| `{r['factor_id']}` | {r['description']} | {r['add_one_in_delta_db']:+.3f} | {r['leave_one_out_delta_db']:+.3f} | {r['spearman_rho']:+.3f} | {s1} | {st} |"
        )

    lines.extend([
        "",
        "## 3. Matched `N_mc = 108` Comparison (`BUG-057`, `BUG-058`, `BUG-059`)",
        "",
        "| Arm | Mean Traffic dL (dB) | 95% CI (dB) | Cov3% | Cov6% | Worst P05 <= 1dB (%) | Full [0,N) SI (%) | M7 Verdict |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ])
    for k, arm in summary["mc108_summary"]["arms"].items():
        ci = arm["traffic_dl_ci95"]
        lines.append(
            f"| `{k}` | {ci['mean']:.3f} | [{ci['ci95_lo']:.3f}, {ci['ci95_hi']:.3f}] | {arm['mean_cov3_pct']:.1f}% | {arm['mean_cov6_pct']:.1f}% | {arm['p05_le_1db_pct']:.1f}% | {arm['si_pass_pct']:.1f}% | `{arm['m7_gate_pass']}` |"
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


_WORKER_STATE: dict[str, Any] = {}


def _exp01_worker_init(fs_hz: int) -> None:
    configure_e_drive_env(force=True, create_dirs=True)
    enforce_torch_single_thread()
    base_params = load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10)
    nominal_spk = SpeakerDigitalTwinV2(base_params)
    audio_map, cal_audio = _build_audio_suite(fs_hz=fs_hz, duration_s=16.0)
    guard = PhaseFSplitGuard(integrity_mode="development", repo_root=REPO_ROOT)
    guard.__enter__()
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "fs_hz": int(fs_hz),
            "base_params": base_params,
            "nominal_spk": nominal_spk,
            "audio_map": audio_map,
            "cal_audio": cal_audio,
            "guard": guard,
            "r03_sens_cache": None,
        }
    )


def _ensure_worker_r03_sens_cache(r03_room: RoomSpec) -> dict[str, Any]:
    if _WORKER_STATE.get("r03_sens_cache") is not None:
        return _WORKER_STATE["r03_sens_cache"]
    fs_hz = int(_WORKER_STATE["fs_hz"])
    nominal_spk = _WORKER_STATE["nominal_spk"]
    cal_audio = _WORKER_STATE["cal_audio"]
    spec_nom = _nominal_d1_spec(r03_room, comm_seed=20261212, ep_seed=20261212)
    rm, grids, refs, mons, bars = _room_and_grids_from_spec(spec_nom, sensitivity_grid=True)
    sc_o5, mon_o5 = compute_mc_scene_and_mon_rirs(
        rm, spec_nom, bars, refs, grids.control_coords, grids.validation_coords, mons,
        fs_sim=fs_hz, max_order=5, rir_len_s=0.16,
    )
    cal_o5 = _commission_spec(
        rm, spec_nom, grids, bars, sc_o5, mon_o5, nominal_spk, cal_audio,
        fs_hz=fs_hz, ism_order=5, tag="exp01_r03_s5",
    )
    sc_o3, mon_o3 = compute_mc_scene_and_mon_rirs(
        rm, spec_nom, bars, refs, grids.control_coords, grids.validation_coords, mons,
        fs_sim=fs_hz, max_order=3, rir_len_s=0.16,
    )
    cal_o3 = _commission_spec(
        rm, spec_nom, grids, bars, sc_o3, mon_o3, nominal_spk, cal_audio,
        fs_hz=fs_hz, ism_order=3, tag="exp01_r03_s3",
    )
    cache = {
        "room": rm,
        "spec": spec_nom,
        "grids": grids,
        "refs": refs,
        "mons": mons,
        "bars": bars,
        "sc_o5": sc_o5,
        "mon_o5": mon_o5,
        "cal_o5": cal_o5,
        "sc_o3": sc_o3,
        "mon_o3": mon_o3,
        "cal_o3": cal_o3,
    }
    _WORKER_STATE["r03_sens_cache"] = cache
    return cache


def _run_anchor_room_task(args: tuple[RoomSpec, str, str]) -> dict[str, Any]:
    room, git_sha, config_sha = args
    guard: PhaseFSplitGuard = _WORKER_STATE["guard"]
    guard.assert_room_authorized(room.room_id)
    fs_hz = int(_WORKER_STATE["fs_hz"])
    nominal_spk: SpeakerDigitalTwinV2 = _WORKER_STATE["nominal_spk"]
    audio_map = _WORKER_STATE["audio_map"]
    cal_audio = _WORKER_STATE["cal_audio"]

    spec_nom = _nominal_d1_spec(room, comm_seed=20261212, ep_seed=20261212)
    _, grids, refs, mons, bars = _room_and_grids_from_spec(spec_nom, sensitivity_grid=False)
    sc_6, mon_6 = compute_mc_scene_and_mon_rirs(
        room, spec_nom, bars, refs, grids.control_coords, grids.validation_coords, mons,
        fs_sim=fs_hz, max_order=6, rir_len_s=0.16,
    )
    cal_nom = _commission_spec(
        room, spec_nom, grids, bars, sc_6, mon_6, nominal_spk, cal_audio,
        fs_hz=fs_hz, ism_order=6, tag="exp01_anchor",
    )
    ep_res = _eval_paired_case(
        spec=spec_nom,
        room=room,
        grids=grids,
        sc_eval=sc_6,
        mon_eval=mon_6,
        cal=cal_nom,
        nominal_spk=nominal_spk,
        true_spk=nominal_spk,
        audio_sig=audio_map["traffic"],
        noise_type="traffic",
        variant="A0_frozen_d1",
        k_io=1,
        fs_hz=fs_hz,
        duration_s=14.0,
        eval_start_s=6.0,
        legacy_bug058_iid_mixing=False,
        ep_seed=stable_seed_sha256("exp01_anchor", room.room_id),
        dataset_split="HISTORICAL_OBSERVED",
    )
    prov = CheckpointProvenance(git_sha, config_sha, room.room_id, "EXP01_ANCHOR", 20261212)
    rss_gb = float(psutil.Process().memory_info().rss) / float(1024 ** 3)
    del sc_6, mon_6, cal_nom
    gc.collect()
    return {
        **asdict(prov),
        "global_dl_db": ep_res["global_dl_db"],
        "cov3_pct": ep_res["cov3_pct"],
        "cov6_pct": ep_res["cov6_pct"],
        "worst_p05_amp_db": ep_res["worst_p05_amp_db"],
        "within_si": ep_res["within_full_episode_si_bounds"],
        "worker_rss_gb": round(rss_gb, 4),
    }


def _run_paired24_room_task(args: tuple[MonteCarloRoomSpec, RoomSpec, str, str]) -> dict[str, Any]:
    spec_full, r03_room, git_sha, config_sha = args
    guard: PhaseFSplitGuard = _WORKER_STATE["guard"]
    guard.assert_room_authorized(spec_full.room_id)
    fs_hz = int(_WORKER_STATE["fs_hz"])
    base_params: DriverParamsSI = _WORKER_STATE["base_params"]
    nominal_spk: SpeakerDigitalTwinV2 = _WORKER_STATE["nominal_spk"]
    audio_map = _WORKER_STATE["audio_map"]
    cal_audio = _WORKER_STATE["cal_audio"]
    r03_cache = _ensure_worker_r03_sens_cache(r03_room)

    prov = CheckpointProvenance(git_sha, config_sha, spec_full.room_id, "EXP01_PAIRED16", EXP01_SEED)
    ep_seed = int(spec_full.episode_seed)
    sig_tr = audio_map["traffic"]
    base_r03_id = replace(r03_cache["spec"], room_id=spec_full.room_id, episode_seed=ep_seed)

    rir_cache: dict[tuple[Any, ...], tuple[RoomSpec, Any, dict[str, Any], dict[str, np.ndarray]]] = {}
    cal_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    def _run_subset(
        active_set: set[str],
        *,
        variant: str = "A0_frozen_d1",
        legacy_bug058: bool = False,
    ) -> tuple[float, dict[str, Any]]:
        sp, k_io_u, ism_u, dur_u, ev_u = _apply_factor_toggle(
            base_r03_id, spec_full, active_set, short_window=True
        )
        geom_key = (
            round(sp.lx_m, 4), round(sp.ly_m, 4), round(sp.lz_m, 4),
            round(sp.rt60_s, 4), round(sp.wall_abs_spread, 4),
            round(sp.aperture_y_frac, 4), round(sp.aperture_z_frac, 4),
            round(sp.source_azimuth_deg, 3), round(sp.actuator_pos_jitter_m, 5),
            round(sp.mic_pos_jitter_m, 5), ism_u,
        )
        if geom_key not in rir_cache:
            if (
                "F01_room_geometry" not in active_set
                and "F02_rt60_and_nonuniform_abs" not in active_set
                and "F03_aperture_geometry" not in active_set
                and "F04_source_azimuth_and_motion" not in active_set
                and "F08_actuator_and_mic_mounting_jitter" not in active_set
            ):
                sc_u = r03_cache["sc_o3"] if ism_u == 3 else r03_cache["sc_o5"]
                mon_u = r03_cache["mon_o3"] if ism_u == 3 else r03_cache["mon_o5"]
                rm_u = r03_cache["room"]
                gr_u = r03_cache["grids"]
            else:
                rm_u, gr_u, rf_u, mn_u, br_u = _room_and_grids_from_spec(sp, sensitivity_grid=True)
                sc_u, mon_u = compute_mc_scene_and_mon_rirs(
                    rm_u, sp, br_u, rf_u, gr_u.control_coords, gr_u.validation_coords, mn_u,
                    fs_sim=fs_hz, max_order=ism_u, rir_len_s=0.16,
                )
            rir_cache[geom_key] = (rm_u, gr_u, sc_u, mon_u)
        rm_u, gr_u, sc_u, mon_u = rir_cache[geom_key]

        true_spk_u = (
            build_perturbed_speaker_twin(base_params, sp)
            if "F14_driver_ts_spread" in active_set
            else nominal_spk
        )
        cal_key = (
            geom_key,
            round(sp.roving_jitter_m, 5),
            sp.comm_seed,
            round(sp.electrical_delay_us, 1),
            "F14_driver_ts_spread" in active_set,
        )
        if cal_key not in cal_cache:
            if (
                geom_key == (
                    round(base_r03_id.lx_m, 4), round(base_r03_id.ly_m, 4), round(base_r03_id.lz_m, 4),
                    round(base_r03_id.rt60_s, 4), 0.0,
                    round(base_r03_id.aperture_y_frac, 4), round(base_r03_id.aperture_z_frac, 4),
                    15.0, 0.0, 0.0, ism_u,
                )
                and "F09_roving_comm_jitter_and_seed" not in active_set
                and "F12_kio_and_electrical_delay" not in active_set
                and "F14_driver_ts_spread" not in active_set
            ):
                cal_cache[cal_key] = r03_cache["cal_o3"] if ism_u == 3 else r03_cache["cal_o5"]
            else:
                _, _, _, _, br_u = _room_and_grids_from_spec(sp, sensitivity_grid=True)
                cal_cache[cal_key] = _commission_spec(
                    rm_u, sp, gr_u, br_u, sc_u, mon_u, true_spk_u, cal_audio,
                    fs_hz=fs_hz, ism_order=ism_u, tag="exp01_p24",
                )
        cal_u = cal_cache[cal_key]

        if "F10_sec_path_drift" in active_set or "F11_clock_sync_and_ppm_drift" in active_set:
            sc_ev, mon_ev = _apply_secondary_path_mismatch(sc_u, mon_u, sp, fs_hz=fs_hz)
        else:
            sc_ev, mon_ev = sc_u, mon_u

        out_ep = _eval_paired_case(
            spec=sp,
            room=rm_u,
            grids=gr_u,
            sc_eval=sc_ev,
            mon_eval=mon_ev,
            cal=cal_u,
            nominal_spk=nominal_spk,
            true_spk=true_spk_u,
            audio_sig=sig_tr,
            noise_type="traffic",
            variant=variant,
            k_io=k_io_u,
            fs_hz=fs_hz,
            duration_s=dur_u,
            eval_start_s=ev_u,
            legacy_bug058_iid_mixing=legacy_bug058,
            ep_seed=ep_seed,
            dataset_split="MC_LHS_24",
        )
        return float(out_ep["global_dl_db"]), out_ep

    f1_15 = {f[0] for f in FACTOR_DEFS if f[0] != "F16_controller_variant"}

    dl_s0, ep_s0 = _run_subset(set())
    dl_s1, ep_s1 = _run_subset(f1_15)
    dl_bug058, ep_bug058 = _run_subset(f1_15, legacy_bug058=True)
    dl_a6, ep_a6 = _run_subset(f1_15, variant="A6_m62_extended_fir_robust")

    seq_dls: dict[str, float] = {}
    seq_meta: dict[str, dict[str, Any]] = {}
    cur_set: set[str] = set()
    for fid, _, _ in FACTOR_DEFS[:-1]:
        cur_set.add(fid)
        if cur_set == f1_15:
            dl_step, ep_step = dl_s1, ep_s1
        else:
            dl_step, ep_step = _run_subset(cur_set)
        seq_dls[fid] = dl_step
        seq_meta[fid] = {
            "cov6_pct": ep_step["cov6_pct"],
            "worst_p05_amp_db": ep_step["worst_p05_amp_db"],
            "si_ok": ep_step["within_full_episode_si_bounds"],
        }

    add_one_in: dict[str, float] = {}
    leave_one_out: dict[str, float] = {}
    for fid, _, _ in FACTOR_DEFS[:-1]:
        dl_a, _ = _run_subset({fid})
        add_one_in[fid] = dl_a - dl_s0
        dl_l, _ = _run_subset(f1_15 - {fid})
        leave_one_out[fid] = dl_s1 - dl_l
    add_one_in["F16_controller_variant"] = _run_subset(set(), variant="A6_m62_extended_fir_robust")[0] - dl_s0
    leave_one_out["F16_controller_variant"] = dl_a6 - dl_s1

    groups: dict[str, set[str]] = {
        "G1_room_facade": {"F01_room_geometry", "F02_rt60_and_nonuniform_abs", "F03_aperture_geometry"},
        "G2_disturbance_floors": {"F05_spatial_coherence_loss", "F06_flanking_energy", "F07_interior_disturbance"},
        "G3_jitter_comm": {"F08_actuator_and_mic_mounting_jitter", "F09_roving_comm_jitter_and_seed"},
        "G4_drift_kio_latency": {"F04_source_azimuth_and_motion", "F10_sec_path_drift", "F11_clock_sync_and_ppm_drift", "F12_kio_and_electrical_delay"},
        "G5_dropouts_ts_window": {"F13_sensor_dropouts", "F14_driver_ts_spread", "F15_eval_window_and_ism_order"},
    }
    group_add: dict[str, float] = {}
    group_loo: dict[str, float] = {}
    for gk, g_set in groups.items():
        group_add[gk] = _run_subset(g_set)[0] - dl_s0
        group_loo[gk] = dl_s1 - _run_subset(f1_15 - g_set)[0]

    kio_sweep_dl: dict[str, float] = {}
    sp_kbase, _, ism_k, dur_k, ev_k = _apply_factor_toggle(base_r03_id, spec_full, f1_15, short_window=True)
    rm_k, gr_k, sc_k, mon_k = rir_cache[
        (
            round(sp_kbase.lx_m, 4), round(sp_kbase.ly_m, 4), round(sp_kbase.lz_m, 4),
            round(sp_kbase.rt60_s, 4), round(sp_kbase.wall_abs_spread, 4),
            round(sp_kbase.aperture_y_frac, 4), round(sp_kbase.aperture_z_frac, 4),
            round(sp_kbase.source_azimuth_deg, 3), round(sp_kbase.actuator_pos_jitter_m, 5),
            round(sp_kbase.mic_pos_jitter_m, 5), ism_k,
        )
    ]
    sc_kev, mon_kev = _apply_secondary_path_mismatch(sc_k, mon_k, sp_kbase, fs_hz=fs_hz)
    true_spk_k = build_perturbed_speaker_twin(base_params, sp_kbase)
    _, _, _, _, br_k = _room_and_grids_from_spec(sp_kbase, sensitivity_grid=True)
    cal_k = _commission_spec(
        rm_k, sp_kbase, gr_k, br_k, sc_k, mon_k, true_spk_k, cal_audio,
        fs_hz=fs_hz, ism_order=ism_k, tag="exp01_kio",
    )
    for k_val in ALLOWED_K_IO_SAMPLES:
        if k_val == 4:
            kio_sweep_dl[str(k_val)] = dl_s1
        else:
            ep_k = _eval_paired_case(
                spec=sp_kbase, room=rm_k, grids=gr_k, sc_eval=sc_kev, mon_eval=mon_kev,
                cal=cal_k, nominal_spk=nominal_spk, true_spk=true_spk_k,
                audio_sig=sig_tr, noise_type="traffic", variant="A0_frozen_d1",
                k_io=k_val, fs_hz=fs_hz, duration_s=dur_k, eval_start_s=ev_k,
                ep_seed=ep_seed, dataset_split="MC_LHS_24",
            )
            kio_sweep_dl[str(k_val)] = float(ep_k["global_dl_db"])

    rss_gb = float(psutil.Process().memory_info().rss) / float(1024 ** 3)
    del rir_cache, cal_cache, sc_kev, mon_kev, cal_k
    gc.collect()
    return {
        **asdict(prov),
        "room_spec": asdict(spec_full),
        "dl_s0": dl_s0,
        "s0_meta": {"cov6_pct": ep_s0["cov6_pct"], "worst_p05_amp_db": ep_s0["worst_p05_amp_db"], "si_ok": ep_s0["within_full_episode_si_bounds"]},
        "dl_s1": dl_s1,
        "s1_meta": {"cov6_pct": ep_s1["cov6_pct"], "worst_p05_amp_db": ep_s1["worst_p05_amp_db"], "si_ok": ep_s1["within_full_episode_si_bounds"]},
        "dl_bug058_iid": dl_bug058,
        "bug058_meta": {"cov6_pct": ep_bug058["cov6_pct"], "worst_p05_amp_db": ep_bug058["worst_p05_amp_db"], "si_ok": ep_bug058["within_full_episode_si_bounds"]},
        "dl_a6": dl_a6,
        "a6_meta": {"cov6_pct": ep_a6["cov6_pct"], "worst_p05_amp_db": ep_a6["worst_p05_amp_db"], "si_ok": ep_a6["within_full_episode_si_bounds"]},
        "seq_dls": seq_dls,
        "seq_meta": seq_meta,
        "add_one_in": add_one_in,
        "leave_one_out": leave_one_out,
        "group_add": group_add,
        "group_loo": group_loo,
        "kio_sweep_dl": kio_sweep_dl,
        "worker_rss_gb": round(rss_gb, 4),
    }


def _run_mc108_room_task(args: tuple[int, MonteCarloRoomSpec, str, str]) -> dict[str, Any]:
    idx, spec, git_sha, config_sha = args
    guard: PhaseFSplitGuard = _WORKER_STATE["guard"]
    guard.assert_room_authorized(spec.room_id)
    fs_hz = int(_WORKER_STATE["fs_hz"])
    base_params: DriverParamsSI = _WORKER_STATE["base_params"]
    nominal_spk: SpeakerDigitalTwinV2 = _WORKER_STATE["nominal_spk"]
    audio_map = _WORKER_STATE["audio_map"]
    cal_audio = _WORKER_STATE["cal_audio"]

    prov = CheckpointProvenance(git_sha, config_sha, spec.room_id, "EXP01_MC108", 20261214)
    room, grids, refs, mons, bars = _room_and_grids_from_spec(spec, sensitivity_grid=False)
    sc_comm, mon_comm = compute_mc_scene_and_mon_rirs(
        room, spec, bars, refs, grids.control_coords, grids.validation_coords, mons,
        fs_sim=fs_hz, max_order=3, rir_len_s=0.16,
    )
    true_spk = build_perturbed_speaker_twin(base_params, spec)
    cal = _commission_spec(
        room, spec, grids, bars, sc_comm, mon_comm, true_spk, cal_audio,
        fs_hz=fs_hz, ism_order=3, tag="exp01_mc108",
    )
    sc_eval, mon_eval = _apply_secondary_path_mismatch(sc_comm, mon_comm, spec, fs_hz=fs_hz)

    non_traffic = [c for c in ALL_8_NOISE_CLASSES if c != "traffic"]
    extra_nc = non_traffic[idx % len(non_traffic)]
    ep_seed_t = stable_seed_sha256("exp01_mc108", spec.room_id, "traffic", spec.episode_seed)
    ep_seed_x = stable_seed_sha256("exp01_mc108", spec.room_id, extra_nc, spec.episode_seed)

    arms_cfg = (
        ("A0_K4_phys3d", "A0_frozen_d1", 4, False),
        ("A6_K4_phys3d", "A6_m62_extended_fir_robust", 4, False),
        ("A0_K1_phys3d", "A0_frozen_d1", 1, False),
        ("A0_K4_bug058_iid", "A0_frozen_d1", 4, True),
    )
    arm_rows: list[dict[str, Any]] = []
    for arm_id, var_name, k_val, bug58 in arms_cfg:
        for nc, es in (("traffic", ep_seed_t), (extra_nc, ep_seed_x)):
            ep = _eval_paired_case(
                spec=spec, room=room, grids=grids, sc_eval=sc_eval, mon_eval=mon_eval,
                cal=cal, nominal_spk=nominal_spk, true_spk=true_spk,
                audio_sig=audio_map[nc], noise_type=nc, variant=var_name,
                k_io=k_val, fs_hz=fs_hz, duration_s=6.5, eval_start_s=2.8,
                legacy_bug058_iid_mixing=bug58, ep_seed=es, dataset_split="MC_LHS_108",
            )
            arm_rows.append(
                {
                    "room_id": spec.room_id,
                    "archetype": spec.archetype,
                    "arm_id": arm_id,
                    "variant": var_name,
                    "k_io": k_val,
                    "legacy_bug058_iid": bug58,
                    "noise_type": nc,
                    "global_dl_db": ep["global_dl_db"],
                    "cov3_pct": ep["cov3_pct"],
                    "cov6_pct": ep["cov6_pct"],
                    "cov10_pct": ep["cov10_pct"],
                    "worst_p05_amp_db": ep["worst_p05_amp_db"],
                    "max_v_peak_v": ep["max_v_peak_v"],
                    "max_x_peak_mm": ep["max_x_peak_mm"],
                    "max_p_window_025s_peak_w": ep["max_p_window_025s_peak_w"],
                    "within_full_episode_si_bounds": ep["within_full_episode_si_bounds"],
                    "roving_spe_modal_db": ep["roving_spe_modal_db"],
                    "failure_cluster": ep["failure_cluster"],
                }
            )
    rss_gb = float(psutil.Process().memory_info().rss) / float(1024 ** 3)
    del sc_comm, mon_comm, sc_eval, mon_eval, cal
    gc.collect()
    return {**asdict(prov), "rows": arm_rows, "worker_rss_gb": round(rss_gb, 4)}


def run_exp01_decomposition(
    *,
    n_mc_paired: int = 24,
    n_mc_full: int = 108,
    out_dir: Path | None = None,
    fs_hz: int = 4000,
) -> dict[str, Any]:
    """
    Execute EXP-01:
      1. Historical anchor baseline (`R03`, `U01–U04`, `V01–V04`, `W01–W06`, `XA01–XA06`)
      2. Paired CRN 16-factor LHS MC decomposition (`N_mc = 24`)
      3. Matched `N_mc = 108` `A0` vs `A6` vs `K_io=1` vs `BUG-058` validation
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

    target_dir = out_dir or (REPO_ROOT / "results" / "v5.0" / "phase_f" / "exp01_montecarlo_decomposition")
    target_dir.mkdir(parents=True, exist_ok=True)
    ckpt_anchor_path = target_dir / "exp01_anchor_checkpoints.jsonl"
    ckpt_24_path = target_dir / "exp01_paired24_checkpoints.jsonl"
    ckpt_108_path = target_dir / "exp01_mc108_checkpoints.jsonl"

    git_sha = _git_sha(REPO_ROOT)
    gates_sha = _sha256_file(REPO_ROOT / "configs" / "benchmarks" / "phase_f_gates.yaml")
    config_sha = hashlib.sha256((gates_sha + EXP01_PROTOCOL_VERSION + f"_{n_mc_paired}_{n_mc_full}").encode("utf-8")).hexdigest()

    # Load historical observed anchor rooms BEFORE entering PhaseFSplitGuard
    anchor_rooms = _load_historical_anchor_rooms()
    r03_room = next(r for r in anchor_rooms if r.room_id == "R03")

    sched = ResourceScheduler()
    n_workers = max(1, min(8, int(sched.compute_worker_cap(per_worker_ram_gb=0.70, requested_max=8))))
    est_ram = round(max(1.5, 0.70 * float(n_workers)), 2)

    with acquire_compute_slot(
        track="track_b",
        est_ram_gb=est_ram,
        workers=n_workers,
        per_worker_ram_gb=0.70,
        label="phase_f_exp01_decomposition",
    ):
        with PhaseFSplitGuard(integrity_mode="development", repo_root=REPO_ROOT) as guard:
            valid_anc, stale_anc = filter_valid_checkpoints(
                ckpt_anchor_path, expected_git_commit_sha=git_sha, expected_config_sha256=config_sha
            )
            specs_24 = generate_monte_carlo_rooms(n_rooms=n_mc_paired, master_seed=EXP01_SEED)
            valid_24, stale_24 = filter_valid_checkpoints(
                ckpt_24_path, expected_git_commit_sha=git_sha, expected_config_sha256=config_sha
            )
            specs_108 = generate_monte_carlo_rooms(n_rooms=n_mc_full, master_seed=20261214)
            valid_108, stale_108 = filter_valid_checkpoints(
                ckpt_108_path, expected_git_commit_sha=git_sha, expected_config_sha256=config_sha
            )

            for r in anchor_rooms:
                guard.assert_room_authorized(r.room_id)
            for s in specs_24:
                guard.assert_room_authorized(s.room_id)
            for s in specs_108:
                guard.assert_room_authorized(s.room_id)

            anc_by_id: dict[str, dict[str, Any]] = {}
            anc_todo: list[tuple[RoomSpec, str, str]] = []
            for room in anchor_rooms:
                prov = CheckpointProvenance(git_sha, config_sha, room.room_id, "EXP01_ANCHOR", 20261212)
                if prov.key_tuple() in valid_anc:
                    anc_by_id[room.room_id] = valid_anc[prov.key_tuple()]
                else:
                    anc_todo.append((room, git_sha, config_sha))

            p24_by_id: dict[str, dict[str, Any]] = {}
            p24_todo: list[tuple[MonteCarloRoomSpec, RoomSpec, str, str]] = []
            for spec_full in specs_24:
                prov = CheckpointProvenance(git_sha, config_sha, spec_full.room_id, "EXP01_PAIRED16", EXP01_SEED)
                if prov.key_tuple() in valid_24:
                    p24_by_id[spec_full.room_id] = valid_24[prov.key_tuple()]
                else:
                    p24_todo.append((spec_full, r03_room, git_sha, config_sha))

            m108_by_id: dict[str, dict[str, Any]] = {}
            m108_todo: list[tuple[int, MonteCarloRoomSpec, str, str]] = []
            for idx, spec in enumerate(specs_108):
                prov = CheckpointProvenance(git_sha, config_sha, spec.room_id, "EXP01_MC108", 20261214)
                if prov.key_tuple() in valid_108:
                    m108_by_id[spec.room_id] = valid_108[prov.key_tuple()]
                else:
                    m108_todo.append((idx, spec, git_sha, config_sha))

            if anc_todo or p24_todo or m108_todo:
                with ProcessPoolExecutor(
                    max_workers=n_workers,
                    initializer=_exp01_worker_init,
                    initargs=(fs_hz,),
                ) as pool:
                    # Stage 1: Historical Anchor Baseline
                    if anc_todo:
                        futs = [pool.submit(_run_anchor_room_task, item) for item in anc_todo]
                        for fut in as_completed(futs):
                            rec = fut.result()
                            anc_by_id[rec["room_id"]] = rec
                            with ckpt_anchor_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            peak_rss_gb = max(peak_rss_gb, float(rec.get("worker_rss_gb", 0.0)))

                    # Stage 2: Paired CRN 16-Factor LHS Decomposition (N_mc = 24)
                    if p24_todo:
                        futs = [pool.submit(_run_paired24_room_task, item) for item in p24_todo]
                        for fut in as_completed(futs):
                            rec = fut.result()
                            p24_by_id[rec["room_id"]] = rec
                            with ckpt_24_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            peak_rss_gb = max(peak_rss_gb, float(rec.get("worker_rss_gb", 0.0)))

                    # Stage 3: Full N_mc = 108 Paired A0 vs A6 vs K_io=1 vs BUG-058
                    if m108_todo:
                        futs = [pool.submit(_run_mc108_room_task, item) for item in m108_todo]
                        for fut in as_completed(futs):
                            rec = fut.result()
                            m108_by_id[rec["room_id"]] = rec
                            with ckpt_108_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            peak_rss_gb = max(peak_rss_gb, float(rec.get("worker_rss_gb", 0.0)))

                    snap_ram = psutil.virtual_memory()
                    used_now_gb = float(snap_ram.total - snap_ram.available) / float(1024 ** 3)
                    if used_now_gb > 21.42:
                        raise MemoryError(f"Host RAM hard ceiling 21.42 GB exceeded: {used_now_gb:.3f} GB")

            anchor_rows = [anc_by_id[r.room_id] for r in anchor_rooms]
            anchor_dls = np.array([r["global_dl_db"] for r in anchor_rows], dtype=np.float64)
            anchor_ci = _bootstrap_ci95(anchor_dls, seed=EXP01_SEED)
            all_24_records = [p24_by_id[s.room_id] for s in specs_24]
            mc108_records = [m108_by_id[s.room_id] for s in specs_108]
            stale_24 = int(stale_24 + stale_anc)
            audit_dict = guard.to_audit_dict()

    # ------------------------------------------------------------------
    # Stage 4: Build Waterfall, Paired 16-Factor Table, Sensitivity, & Summary
    # ------------------------------------------------------------------
    s0_mean = float(np.mean([r["dl_s0"] for r in all_24_records]))
    s1_mean = float(np.mean([r["dl_s1"] for r in all_24_records]))
    bug58_mean = float(np.mean([r["dl_bug058_iid"] for r in all_24_records]))
    a6_mean = float(np.mean([r["dl_a6"] for r in all_24_records]))

    waterfall_rows: list[dict[str, Any]] = [
        {
            "step_id": "S0_ANCHOR_HIST",
            "short_label": "Hist_21",
            "stage_type": "anchor",
            "label": "Historical Observed Baseline (21 rooms, A0, K_io=1)",
            "mean_dl_db": round(float(anchor_ci["mean"]), 4),
            "delta_step_db": 0.0,
            "mean_cov6_pct": round(float(np.mean([r["cov6_pct"] for r in anchor_rows])), 2),
            "max_worst_p05_amp_db": round(float(np.max([r["worst_p05_amp_db"] for r in anchor_rows])), 3),
            "si_pass_pct": round(100.0 * float(np.mean([1.0 if r["within_si"] else 0.0 for r in anchor_rows])), 2),
        },
        {
            "step_id": "S0_NOMINAL_R03",
            "short_label": "D1_Nom",
            "stage_type": "anchor",
            "label": "Paired CRN Nominal D.1 Baseline (R03 unperturbed)",
            "mean_dl_db": round(s0_mean, 4),
            "delta_step_db": 0.0,
            "mean_cov6_pct": round(float(np.mean([r["s0_meta"]["cov6_pct"] for r in all_24_records])), 2),
            "max_worst_p05_amp_db": round(float(np.max([r["s0_meta"]["worst_p05_amp_db"] for r in all_24_records])), 3),
            "si_pass_pct": round(100.0 * float(np.mean([1.0 if r["s0_meta"]["si_ok"] else 0.0 for r in all_24_records])), 2),
        },
    ]
    prev_mean = s0_mean
    for fid, desc, _ in FACTOR_DEFS[:-1]:
        cur_mean = float(np.mean([r["seq_dls"][fid] for r in all_24_records]))
        waterfall_rows.append(
            {
                "step_id": fid,
                "short_label": fid.split("_")[0],
                "stage_type": "factor_step",
                "label": desc,
                "mean_dl_db": round(cur_mean, 4),
                "delta_step_db": round(cur_mean - prev_mean, 4),
                "mean_cov6_pct": round(float(np.mean([r["seq_meta"][fid]["cov6_pct"] for r in all_24_records])), 2),
                "max_worst_p05_amp_db": round(float(np.max([r["seq_meta"][fid]["worst_p05_amp_db"] for r in all_24_records])), 3),
                "si_pass_pct": round(100.0 * float(np.mean([1.0 if r["seq_meta"][fid]["si_ok"] else 0.0 for r in all_24_records])), 2),
            }
        )
        prev_mean = cur_mean

    waterfall_rows.append(
        {
            "step_id": "BUG058_IID_ARTIFACT",
            "short_label": "BUG058",
            "stage_type": "bug058_artifact",
            "label": "Legacy BUG-058 i.i.d. Mixing vs 3D ISM (M6.1 artifact)",
            "mean_dl_db": round(bug58_mean, 4),
            "delta_step_db": round(bug58_mean - s1_mean, 4),
            "mean_cov6_pct": round(float(np.mean([r["bug058_meta"]["cov6_pct"] for r in all_24_records])), 2),
            "max_worst_p05_amp_db": round(float(np.max([r["bug058_meta"]["worst_p05_amp_db"] for r in all_24_records])), 3),
            "si_pass_pct": round(100.0 * float(np.mean([1.0 if r["bug058_meta"]["si_ok"] else 0.0 for r in all_24_records])), 2),
        }
    )
    waterfall_rows.append(
        {
            "step_id": "F16_CONTROLLER_A6",
            "short_label": "F16_A6",
            "stage_type": "controller_a6",
            "label": "Controller Upgrade A6_m62_extended_fir_robust (vs A0, 3D ISM)",
            "mean_dl_db": round(a6_mean, 4),
            "delta_step_db": round(a6_mean - s1_mean, 4),
            "mean_cov6_pct": round(float(np.mean([r["a6_meta"]["cov6_pct"] for r in all_24_records])), 2),
            "max_worst_p05_amp_db": round(float(np.max([r["a6_meta"]["worst_p05_amp_db"] for r in all_24_records])), 3),
            "si_pass_pct": round(100.0 * float(np.mean([1.0 if r["a6_meta"]["si_ok"] else 0.0 for r in all_24_records])), 2),
        }
    )

    paired_rows: list[dict[str, Any]] = []
    for r in all_24_records:
        row_p: dict[str, Any] = {
            "room_id": r["room_id"],
            "dl_s0_nominal": round(float(r["dl_s0"]), 4),
            "dl_s1_m61_phys3d": round(float(r["dl_s1"]), 4),
            "dl_bug058_iid": round(float(r["dl_bug058_iid"]), 4),
            "dl_a6_phys3d": round(float(r["dl_a6"]), 4),
        }
        for fid, _, _ in FACTOR_DEFS:
            row_p[f"add_{fid}"] = round(float(r["add_one_in"][fid]), 4)
            row_p[f"loo_{fid}"] = round(float(r["leave_one_out"][fid]), 4)
        for k_val in ALLOWED_K_IO_SAMPLES:
            row_p[f"kio_{k_val}_dl"] = round(float(r["kio_sweep_dl"][str(k_val)]), 4)
        paired_rows.append(row_p)

    # Sensitivity & Sobol table
    sensitivity_rows: list[dict[str, Any]] = []
    y_s1 = np.array([r["dl_s1"] for r in all_24_records], dtype=np.float64)
    for fid, desc, grp in FACTOR_DEFS:
        add_arr = np.array([r["add_one_in"][fid] for r in all_24_records], dtype=np.float64)
        loo_arr = np.array([r["leave_one_out"][fid] for r in all_24_records], dtype=np.float64)
        # Spearman correlation against the corresponding stress scalar where available
        stress_attr = {
            "F01_room_geometry": "lx_m",
            "F02_rt60_and_nonuniform_abs": "rt60_s",
            "F03_aperture_geometry": "aperture_y_frac",
            "F04_source_azimuth_and_motion": "source_azimuth_deg",
            "F05_spatial_coherence_loss": "spatial_coherence",
            "F06_flanking_energy": "flanking_energy_ratio",
            "F07_interior_disturbance": "interior_disturb_ratio",
            "F08_actuator_and_mic_mounting_jitter": "actuator_pos_jitter_m",
            "F09_roving_comm_jitter_and_seed": "roving_jitter_m",
            "F10_sec_path_drift": "sec_path_gain_mismatch_pct",
            "F11_clock_sync_and_ppm_drift": "clock_drift_ppm",
            "F12_kio_and_electrical_delay": "electrical_delay_us",
            "F13_sensor_dropouts": "sensor_dropout_dur_s",
            "F14_driver_ts_spread": "driver_bl_delta_pct",
        }.get(fid)
        if stress_attr is not None:
            x_attr = np.array([float(r["room_spec"][stress_attr]) for r in all_24_records], dtype=np.float64)
            rho_val = float(stats.spearmanr(x_attr, y_s1).statistic)
            if not math.isfinite(rho_val):
                rho_val = 0.0
        else:
            rho_val = float(stats.spearmanr(add_arr, y_s1).statistic) if np.std(add_arr) > 1e-12 else 0.0
            if not math.isfinite(rho_val):
                rho_val = 0.0
        sensitivity_rows.append(
            {
                "factor_id": fid,
                "description": desc,
                "group": grp,
                "add_one_in_delta_db": round(float(np.mean(add_arr)), 4),
                "add_one_in_std_db": round(float(np.std(add_arr, ddof=1)), 4),
                "leave_one_out_delta_db": round(float(np.mean(loo_arr)), 4),
                "leave_one_out_std_db": round(float(np.std(loo_arr, ddof=1)), 4),
                "spearman_rho": round(rho_val, 4),
                "sobol_first_order": None,
                "sobol_total_order": None,
            }
        )

    # Sobol first-order & total-order variance shares across G1..G5
    g_add_sq = {}
    g_loo_sq = {}
    for gk in ("G1_room_facade", "G2_disturbance_floors", "G3_jitter_comm", "G4_drift_kio_latency", "G5_dropouts_ts_window"):
        ga = np.array([r["group_add"][gk] for r in all_24_records], dtype=np.float64)
        gl = np.array([r["group_loo"][gk] for r in all_24_records], dtype=np.float64)
        g_add_sq[gk] = float(np.mean(ga ** 2))
        g_loo_sq[gk] = float(np.mean(gl ** 2))
    tot_add_sq = max(sum(g_add_sq.values()), 1e-12)
    tot_loo_sq = max(sum(g_loo_sq.values()), 1e-12)
    for gk in g_add_sq:
        ga = np.array([r["group_add"][gk] for r in all_24_records], dtype=np.float64)
        gl = np.array([r["group_loo"][gk] for r in all_24_records], dtype=np.float64)
        sensitivity_rows.append(
            {
                "factor_id": gk,
                "description": f"Grouped Factorial ({gk})",
                "group": gk,
                "add_one_in_delta_db": round(float(np.mean(ga)), 4),
                "add_one_in_std_db": round(float(np.std(ga, ddof=1)), 4),
                "leave_one_out_delta_db": round(float(np.mean(gl)), 4),
                "leave_one_out_std_db": round(float(np.std(gl, ddof=1)), 4),
                "spearman_rho": round(float(stats.spearmanr(gl, y_s1).statistic or 0.0), 4),
                "sobol_first_order": round(g_add_sq[gk] / tot_add_sq, 4),
                "sobol_total_order": round(g_loo_sq[gk] / tot_loo_sq, 4),
            }
        )

    # Aggregate 108-room comparison (`exp01_a6_vs_d1_mc.csv`)
    mc108_all_rows = [row for rec in mc108_records for row in rec["rows"]]
    arms_summary: dict[str, Any] = {}
    for arm_id in ("A0_K4_phys3d", "A6_K4_phys3d", "A0_K1_phys3d", "A0_K4_bug058_iid"):
        arm_all = [r for r in mc108_all_rows if r["arm_id"] == arm_id]
        arm_tr = [r for r in arm_all if r["noise_type"] == "traffic"]
        dl_tr = np.array([r["global_dl_db"] for r in arm_tr], dtype=np.float64)
        ci_tr = _bootstrap_ci95(dl_tr, seed=EXP01_SEED + 7)
        cov3 = float(np.mean([r["cov3_pct"] for r in arm_tr]))
        cov6 = float(np.mean([r["cov6_pct"] for r in arm_tr]))
        p05_ok_pct = 100.0 * float(np.mean([1.0 if r["worst_p05_amp_db"] <= 1.0 else 0.0 for r in arm_all]))
        si_ok_pct = 100.0 * float(np.mean([1.0 if r["within_full_episode_si_bounds"] else 0.0 for r in arm_all]))
        m7_pass = bool(
            ci_tr["mean"] >= 3.0 and cov3 >= 60.0 and cov6 >= 20.0 and p05_ok_pct >= 95.0 and si_ok_pct >= 100.0
        )
        arms_summary[arm_id] = {
            "n_rooms": len(arm_tr),
            "n_episodes": len(arm_all),
            "traffic_dl_ci95": ci_tr,
            "mean_cov3_pct": round(cov3, 2),
            "mean_cov6_pct": round(cov6, 2),
            "p05_le_1db_pct": round(p05_ok_pct, 2),
            "si_pass_pct": round(si_ok_pct, 2),
            "m7_gate_pass": m7_pass,
        }

    track_a_m7_decision = "GO" if arms_summary["A6_K4_phys3d"]["m7_gate_pass"] else "NO-GO"

    kio_mean_sweep = {
        str(k): round(float(np.mean([r["kio_sweep_dl"][str(k)] for r in all_24_records])), 4)
        for k in ALLOWED_K_IO_SAMPLES
    }

    _write_csv(target_dir / "exp01_waterfall.csv", waterfall_rows)
    _write_csv(target_dir / "exp01_paired_16factor.csv", paired_rows)
    _write_csv(target_dir / "exp01_sensitivity.csv", sensitivity_rows)
    _write_csv(target_dir / "exp01_a6_vs_d1_mc.csv", mc108_all_rows)

    _, peak_heap_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    wall_s = time.perf_counter() - t0
    peak_rss_gb = max(peak_rss_gb, float(proc.memory_info().rss) / float(1024 ** 3))

    summary = {
        "experiment_id": "EXP-01_MONTE_CARLO_COLLAPSE_DECOMPOSITION",
        "protocol_version": EXP01_PROTOCOL_VERSION,
        "n_mc_paired": n_mc_paired,
        "n_mc_full": n_mc_full,
        "stale_checkpoints_invalidated": int(stale_24 + stale_108),
        "ya01_ya06_untouched": bool(audit_dict["ya01_ya06_untouched"]),
        "pf_final_and_reserve_untouched": bool(audit_dict["pf_final_and_reserve_untouched_in_dev"]),
        "split_guard_passed": bool(audit_dict["passed"]),
        "anchor_baseline": {
            "rooms": [r["room_id"] for r in anchor_rows],
            "mean_traffic_dl_db": round(float(anchor_ci["mean"]), 4),
            "traffic_ci95": anchor_ci,
            "per_room": anchor_rows,
        },
        "paired_summary": {
            "s0_nominal_mean_db": round(s0_mean, 4),
            "s1_physical_mean_db": round(s1_mean, 4),
            "s1_bug058_iid_mean_db": round(bug58_mean, 4),
            "s1_a6_physical_mean_db": round(a6_mean, 4),
            "bug058_iid_vs_3d_ism_delta_db": round(bug58_mean - s1_mean, 4),
            "kio_sweep_mean_dl_db": kio_mean_sweep,
        },
        "mc108_summary": {
            "arms": arms_summary,
            "track_a_m7_decision": track_a_m7_decision,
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

    (target_dir / "exp01_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _plot_exp01_waterfall(waterfall_rows, sensitivity_rows, summary["mc108_summary"], target_dir / "exp01_waterfall.png")
    _write_exp01_report(summary, waterfall_rows, sensitivity_rows, target_dir / "report_exp01.md")

    manifest = collect_run_manifest(
        seed=EXP01_SEED,
        config_paths=[
            "configs/benchmarks/phase_f_gates.yaml",
            "configs/rooms/benchmark_10_rooms.yaml",
            "configs/speakers/drivers.yaml",
        ],
        dataset_paths=[
            "data/input/traffic_urban_noise_48k.wav",
            "data/input/karaoke_neighbor_48k.wav",
            "data/input/construction_site_48k.wav",
            "data/input/nature_rain_stream_48k.wav",
            "data/input/speech_conversation_48k.wav",
        ],
        eval_window={"milestone": "M1_EXP01", "n_mc_paired": n_mc_paired, "n_mc_full": n_mc_full, "fs_hz": fs_hz},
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
    return summary


if __name__ == "__main__":
    res = run_exp01_decomposition()
    print(
        json.dumps(
            {
                "experiment_id": res["experiment_id"],
                "anchor_mean_db": res["anchor_baseline"]["mean_traffic_dl_db"],
                "paired_s0_db": res["paired_summary"]["s0_nominal_mean_db"],
                "paired_s1_db": res["paired_summary"]["s1_physical_mean_db"],
                "track_a_m7_decision": res["mc108_summary"]["track_a_m7_decision"],
                "peak_rss_gb": res["resource_telemetry"]["peak_rss_gb"],
                "wall_time_s": res["resource_telemetry"]["wall_time_s"],
            },
            indent=2,
        )
    )
