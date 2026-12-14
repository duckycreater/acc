"""
track_a_m61_montecarlo.py
Track A — M6.1 Monte Carlo Robustness Validation (>= 100 Independently Parameterized Virtual Rooms).

Preserves the frozen D.1 Six-Bar Asymmetric Architecture (`boundary_frame_asym`, `n_bars=6`,
`dayton_nd91_4`) and M3 Multisine Bayesian RIR Commissioning (`M3_multisine_bayesian_rir`).

Models ALL 11 physical & engineering uncertainty dimensions simultaneously via stratified
Latin Hypercube Sampling (LHS) across >= 100 independent virtual rooms (`MC001..MC108`):
  1. Room geometry (Lx, Ly, Lz) and reverberation (RT60: 0.28–0.95 s).
  2. Window, door, and boundary configuration (aperture placement, size, flanking aperture).
  3. Furniture and absorption distribution (non-uniform 6-wall absorption + scattering jitter).
  4. Source location, movement, and spatial coherence (exterior azimuth, episode movement drift,
     spatial coherence 0.55–1.00).
  5. Actuator and microphone position uncertainty (mounting jitter on bars, ref, mon, roving mics).
  6. Secondary-path mismatch (post-commissioning acoustic/furniture RIR drift between S_hat and S_true).
  7. Clock drift and synchronization errors (sub-sample offset + ppm rate drift).
  8. Sensor dropout (transient reference/monitor dropout packets verifying watchdog recovery).
  9. Electronic latency (ADC/DSP/DAC delay jitter 200–600 us).
 10. Actuator parameter variation (real Thiele-Small Re, Bl, Cms, Rms manufacturing spread in
     SpeakerDigitalTwinV2 vs nominal controller twin).
 11. Independent flanking and interior disturbances (unobservable by exterior reference mics).

Evaluates multiple seeds and ALL 8 noise classes (`traffic`, `karaoke`, `construction`, `rain`,
`hvac`, `speech`, `mixture_traffic_speech`, `transient_impact`), plus 24-room multi-seed
commissioning/audio variance decomposition. Reports room-level distributions, 95% bootstrap CIs,
worst-case rooms, Spearman sensitivities, and failure clusters.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, replace
import gc
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyroomacoustics as pra
import scipy.signal as signal
from scipy.stats import spearmanr

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.dsp.adaptive_controllers_c1 import run_closed_loop_streaming_episode
from src.dsp.causal_wiener_m4 import _design_modal_bandpass
from src.dsp.commissioning_d1 import run_sequential_commissioning_d1
from src.dsp.fractional_delay import CausalFractionalDelay
from src.dsp.streaming_plant_c1 import (
    AcousticStreamingPlant,
    EvaluatorC1,
    MeasuredFrame,
)
from src.dsp.streaming_scheduler_c2 import audit_spatial_zones_and_hotspots
from src.dsp.track_a_m6_diagnostics import build_frozen_d1_controller
from src.dsp.virtual_sensing_spe_m5 import generate_physical_monitor_mics
from src.evaluation.reproducibility import DATA_DIR, collect_run_manifest, save_json
from src.evaluation.split_guard import (
    SplitIsolationGuard,
    assert_room_ids_allowed,
    export_split_audit,
)
from src.evaluation.track_a_m6_gates import evaluate_full_episode_si_bounds
from src.optimization.oracle_solver import build_distributed_aperture_sources
from src.optimization.spatial_grids import build_spatial_point_sets
from src.optimization.topology_optimizer_m3 import (
    generate_m3_topology_positions,
    generate_reference_mic_positions,
)
from src.physics.modal_solver import RoomSpec, SPEED_OF_SOUND_DEFAULT
from src.physics.speaker_twin_v2 import (
    DriverParamsSI,
    SpeakerDigitalTwinV2,
    load_driver_from_yaml,
)
from src.run_pipeline_phase_b import _load_decimated_audio
from src.run_pipeline_phase_c1 import _generate_split_independent_audio
from src.run_pipeline_phase_c2 import _build_extended_noise_suite


ALL_8_NOISE_CLASSES: tuple[str, ...] = (
    "traffic",
    "karaoke",
    "construction",
    "rain",
    "hvac",
    "speech",
    "mixture_traffic_speech",
    "transient_impact",
)


@dataclass(frozen=True)
class MonteCarloRoomSpec:
    """Complete independent physical & engineering parameterization for one MC virtual room."""
    room_id: str
    archetype: str
    lx_m: float
    ly_m: float
    lz_m: float
    rt60_s: float
    aperture_y_frac: float
    aperture_z_frac: float
    wall_abs_spread: float            # +/- fractional spread across 6 walls (furniture/absorption)
    source_azimuth_deg: float         # exterior incidence angle [-45, +45] deg
    source_move_deg: float            # azimuth drift across episode [0, 18] deg
    spatial_coherence: float          # exterior coherence [0.55, 1.0]
    actuator_pos_jitter_m: float      # mounting jitter sigma [0.005, 0.030] m
    mic_pos_jitter_m: float           # ref/mon mounting jitter sigma [0.005, 0.025] m
    roving_jitter_m: float            # commissioning roving jitter [0.010, 0.025] m
    sec_path_drift_samples: float     # post-commissioning fractional delay shift [-1.2, +1.2] samples
    sec_path_gain_mismatch_pct: float # post-commissioning modal gain/scattering mismatch [0, 15]%
    clock_offset_samples: float       # initial sync offset [-0.5, +0.5] samples
    clock_drift_ppm: float            # continuous clock drift [0, 60] ppm
    sensor_dropout_mode: str          # "none" | "ref_burst" | "mon_burst"
    sensor_dropout_dur_s: float       # 0.0 or [0.15, 0.35] s
    electrical_delay_us: float        # ADC/DSP/DAC latency [200, 600] us
    driver_re_delta_pct: float        # Re tolerance [-10, +10]%
    driver_bl_delta_pct: float        # Bl tolerance [-10, +10]%
    driver_cms_delta_pct: float       # Cms tolerance [-12, +12]%
    driver_rms_delta_pct: float       # Rms tolerance [-12, +12]%
    flanking_energy_ratio: float      # uncorrelated flanking path energy [0.0, 0.25]
    interior_disturb_ratio: float     # uncorrelated interior disturbance energy [0.0, 0.16]
    comm_seed: int
    episode_seed: int


def _lhs_unit(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Stratified Latin Hypercube samples in [0, 1)^d with deterministic shuffling."""
    u = np.zeros((n, d), dtype=np.float64)
    for j in range(d):
        perm = rng.permutation(n)
        u[:, j] = (perm + rng.uniform(0.0, 1.0, size=n)) / float(n)
    return u


def generate_monte_carlo_rooms(
    n_rooms: int = 108,
    master_seed: int = 20261214,
) -> list[MonteCarloRoomSpec]:
    """
    Generate `n_rooms` (>= 100 for production) independently parameterized virtual rooms
    using stratified Latin Hypercube Sampling over all 11 physical/engineering stress axes.
    Room IDs `MC001..MC{n_rooms:03d}` are guaranteed strictly disjoint from sealed splits.
    """
    if n_rooms < 1:
        raise ValueError("n_rooms must be >= 1")
    rng = np.random.default_rng(master_seed)
    u = _lhs_unit(n_rooms, 22, rng)
    archetypes = (
        "compact_bedroom",
        "home_office",
        "living_room",
        "studio_loft",
        "reverberant_hall",
        "furnished_den",
    )

    specs: list[MonteCarloRoomSpec] = []
    for i in range(n_rooms):
        rid = f"MC{i + 1:03d}"
        arch = archetypes[i % len(archetypes)]
        lx = float(3.2 + 4.4 * u[i, 0])          # [3.2, 7.6] m
        ly = float(2.8 + 3.4 * u[i, 1])          # [2.8, 6.2] m
        lz = float(2.45 + 1.15 * u[i, 2])        # [2.45, 3.60] m
        rt60 = float(0.28 + 0.67 * u[i, 3])      # [0.28, 0.95] s
        ap_y = float(0.24 + 0.52 * u[i, 4])      # [0.24, 0.76]
        ap_z = float(0.36 + 0.24 * u[i, 5])      # [0.36, 0.60]
        wall_spread = float(0.08 + 0.34 * u[i, 6])        # +/- 8%..42% wall absorption spread
        az_deg = float(-42.0 + 84.0 * u[i, 7])            # [-42, +42] deg
        move_deg = float(18.0 * u[i, 8])                  # [0, 18] deg movement drift
        coherence = float(0.55 + 0.45 * u[i, 9])          # [0.55, 1.00]
        act_jit = float(0.005 + 0.025 * u[i, 10])         # [5, 30] mm
        mic_jit = float(0.005 + 0.020 * u[i, 11])         # [5, 25] mm
        rov_jit = float(0.010 + 0.015 * u[i, 12])         # [10, 25] mm
        sp_shift = float(-1.2 + 2.4 * u[i, 13])           # [-1.2, +1.2] samples
        sp_gain = float(15.0 * u[i, 14])                  # [0, 15]% post-comm drift
        clk_off = float(-0.50 + 1.00 * u[i, 15])          # [-0.5, +0.5] samples
        clk_ppm = float(60.0 * u[i, 16])                  # [0, 60] ppm
        elec_us = float(200.0 + 400.0 * u[i, 17])         # [200, 600] us
        re_pct = float(-10.0 + 20.0 * u[i, 18])           # [-10, +10]%
        bl_pct = float(-10.0 + 20.0 * u[i, 19])           # [-10, +10]%
        cms_pct = float(-12.0 + 24.0 * u[i, 20])          # [-12, +12]%
        rms_pct = float(-12.0 + 24.0 * u[i, 21])          # [-12, +12]%

        # Stratified realistic stress regimes: ~65% nominal/moderate, ~35% elevated flanking/interior/dropout
        sub_rng = np.random.default_rng(stable_seed_sha256("m61_sub", rid, master_seed))
        flank_ratio = float(sub_rng.uniform(0.0, 0.06) if (i % 3 != 0) else sub_rng.uniform(0.06, 0.25))
        int_ratio = float(sub_rng.uniform(0.0, 0.04) if (i % 4 != 0) else sub_rng.uniform(0.04, 0.16))
        if i % 5 == 0:
            drop_mode = "ref_burst" if (i % 10 == 0) else "mon_burst"
            drop_dur = float(sub_rng.uniform(0.15, 0.35))
        else:
            drop_mode = "none"
            drop_dur = 0.0

        specs.append(MonteCarloRoomSpec(
            room_id=rid,
            archetype=arch,
            lx_m=round(lx, 3),
            ly_m=round(ly, 3),
            lz_m=round(lz, 3),
            rt60_s=round(rt60, 3),
            aperture_y_frac=round(ap_y, 3),
            aperture_z_frac=round(ap_z, 3),
            wall_abs_spread=round(wall_spread, 3),
            source_azimuth_deg=round(az_deg, 2),
            source_move_deg=round(move_deg, 2),
            spatial_coherence=round(coherence, 3),
            actuator_pos_jitter_m=round(act_jit, 4),
            mic_pos_jitter_m=round(mic_jit, 4),
            roving_jitter_m=round(rov_jit, 4),
            sec_path_drift_samples=round(sp_shift, 3),
            sec_path_gain_mismatch_pct=round(sp_gain, 2),
            clock_offset_samples=round(clk_off, 3),
            clock_drift_ppm=round(clk_ppm, 2),
            sensor_dropout_mode=drop_mode,
            sensor_dropout_dur_s=round(drop_dur, 3),
            electrical_delay_us=round(elec_us, 1),
            driver_re_delta_pct=round(re_pct, 2),
            driver_bl_delta_pct=round(bl_pct, 2),
            driver_cms_delta_pct=round(cms_pct, 2),
            driver_rms_delta_pct=round(rms_pct, 2),
            flanking_energy_ratio=round(flank_ratio, 4),
            interior_disturb_ratio=round(int_ratio, 4),
            comm_seed=stable_seed_sha256("m61_comm", rid, master_seed),
            episode_seed=stable_seed_sha256("m61_ep", rid, master_seed),
        ))

    assert_room_ids_allowed([s.room_id for s in specs])
    return specs


def build_perturbed_speaker_twin(
    base_params: DriverParamsSI,
    spec: MonteCarloRoomSpec,
) -> SpeakerDigitalTwinV2:
    """Build a physically perturbed SpeakerDigitalTwinV2 with Re, Bl, Cms, Rms tolerances."""
    re_new = base_params.Re_ohm * (1.0 + spec.driver_re_delta_pct / 100.0)
    bl_new = base_params.Bl_tm * (1.0 + spec.driver_bl_delta_pct / 100.0)
    cms_new = base_params.Cms_m_n * (1.0 + spec.driver_cms_delta_pct / 100.0)
    rms_new = base_params.Rms_kg_s * (1.0 + spec.driver_rms_delta_pct / 100.0)
    ws_new = 1.0 / np.sqrt(max(base_params.Mms_kg * cms_new, 1e-18))
    fs_new = ws_new / (2.0 * np.pi)
    qms_new = (ws_new * base_params.Mms_kg) / max(rms_new, 1e-12)
    qes_new = (ws_new * base_params.Mms_kg * re_new) / max(bl_new ** 2, 1e-12)
    qts_new = (qms_new * qes_new) / max(qms_new + qes_new, 1e-12)
    p_pert = replace(
        base_params,
        Fs_hz=float(fs_new),
        Qms=float(qms_new),
        Qes=float(qes_new),
        Qts=float(qts_new),
        Re_ohm=float(re_new),
        Bl_tm=float(bl_new),
        Cms_m_n=float(cms_new),
        Rms_kg_s=float(rms_new),
        Qes_from_bl_re_mms=float(qes_new),
    )
    return SpeakerDigitalTwinV2(p_pert)


def _compute_nonuniform_materials(room: RoomSpec, spread: float, rng: np.random.Generator) -> dict[str, pra.Material]:
    """Build 6-wall non-uniform absorption dictionary simulating furniture, curtains, carpet, glass."""
    base_abs, _ = pra.inverse_sabine(room.rt60_s, list(room.dimensions_m))
    base_abs = float(np.clip(base_abs, 0.05, 0.85))
    # Mean-preserving random wall multipliers across 6 surfaces
    raw = rng.uniform(-spread, spread, size=6)
    raw = raw - np.mean(raw)
    vals = np.clip(base_abs * (1.0 + raw), 0.04, 0.90)
    return pra.make_materials(
        east=float(vals[0]),
        west=float(vals[1]),
        north=float(vals[2]),
        south=float(vals[3]),
        ceiling=float(vals[4]),
        floor=float(vals[5]),
    )


def _clip_coords_to_room(coords: np.ndarray, dims: tuple[float, float, float], margin: float = 0.04) -> np.ndarray:
    out = np.asarray(coords, dtype=np.float64).copy()
    for ax in range(3):
        out[:, ax] = np.clip(out[:, ax], margin, dims[ax] - margin)
    return out


def compute_mc_scene_and_mon_rirs(
    room: RoomSpec,
    spec: MonteCarloRoomSpec,
    bar_coords: np.ndarray,
    ref_coords: np.ndarray,
    ctrl_coords: np.ndarray,
    eval_coords: np.ndarray,
    mon_coords: np.ndarray,
    fs_sim: int = 4000,
    max_order: int = 3,
    rir_len_s: float = 0.16,
    frac_delay_length: int = 9,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """
    Compute strictly causal ISM RIRs for a Monte Carlo virtual room with:
      - Non-uniform 6-wall absorption (furniture & boundary variation)
      - Mounting position jitter on bars, ref mics, monitor mics
      - Exterior azimuth incidence angle `spec.source_azimuth_deg`
    """
    rng = np.random.default_rng(stable_seed_sha256("m61_rir", spec.room_id, spec.comm_seed))
    mats = _compute_nonuniform_materials(room, spec.wall_abs_spread, rng)
    pra.constants.set("frac_delay_length", frac_delay_length)
    pad_s = frac_delay_length // 2
    L_rir = int(round(rir_len_s * fs_sim))

    bars_j = _clip_coords_to_room(
        bar_coords + rng.normal(0.0, spec.actuator_pos_jitter_m, size=bar_coords.shape),
        room.dimensions_m, margin=0.04,
    )
    refs_j = _clip_coords_to_room(
        ref_coords + rng.normal(0.0, spec.mic_pos_jitter_m, size=ref_coords.shape),
        room.dimensions_m, margin=0.03,
    )
    mons_j = _clip_coords_to_room(
        mon_coords + rng.normal(0.0, spec.mic_pos_jitter_m, size=mon_coords.shape),
        room.dimensions_m, margin=0.04,
    )

    def _fit(raw: np.ndarray) -> np.ndarray:
        stripped = np.asarray(raw[pad_s:], dtype=np.float64)
        out = np.zeros(L_rir, dtype=np.float64)
        nc = min(stripped.size, L_rir)
        out[:nc] = stripped[:nc]
        return out

    ap_pts = build_distributed_aperture_sources(room.dimensions_m, room.primary_aperture_m)
    y_rel = ap_pts[:, 1] - float(np.min(ap_pts[:, 1]))
    sin_az = float(np.sin(np.radians(spec.source_azimuth_deg)))
    inc_delays_us = ((y_rel * sin_az) - float(np.min(y_rel * sin_az))) / SPEED_OF_SOUND_DEFAULT * 1e6
    delay_lines = [CausalFractionalDelay(float(d_us), fs_sim) for d_us in inc_delays_us]

    R = refs_j.shape[0]
    Mc = ctrl_coords.shape[0]
    Me = eval_coords.shape[0]
    E = mons_j.shape[0]
    B = bars_j.shape[0]
    all_mics = np.vstack([refs_j, ctrl_coords, eval_coords, mons_j])

    # 1. Primary aperture -> all mics in ONE ShoeBox solve
    sb_p = pra.ShoeBox(list(room.dimensions_m), fs=fs_sim, materials=mats, max_order=max_order)
    for pt in ap_pts:
        sb_p.add_source(pt.tolist())
    sb_p.add_microphone_array(all_mics.T)
    sb_p.compute_rir()

    n_src = ap_pts.shape[0]
    n_mics = all_mics.shape[0]
    prim_all = np.zeros((n_mics, L_rir), dtype=np.float64)
    for m in range(n_mics):
        acc = np.zeros(L_rir, dtype=np.float64)
        for s_idx in range(n_src):
            acc += delay_lines[s_idx].apply(_fit(sb_p.rir[m][s_idx])) / float(n_src)
        prim_all[m] = acc

    i0 = 0
    i1 = R
    i2 = i1 + Mc
    i3 = i2 + Me
    prim_to_ref = prim_all[i0:i1]
    prim_to_ctrl = prim_all[i1:i2]
    prim_to_eval = prim_all[i2:i3]
    prim_to_mon = prim_all[i3:]

    # 2. Secondary bars -> all mics in ONE ShoeBox solve
    sb_b = pra.ShoeBox(list(room.dimensions_m), fs=fs_sim, materials=mats, max_order=max_order)
    for pt in bars_j:
        sb_b.add_source(pt.tolist())
    sb_b.add_microphone_array(all_mics.T)
    sb_b.compute_rir()

    bar_all = np.zeros((n_mics, B, L_rir), dtype=np.float64)
    for m in range(n_mics):
        for b in range(B):
            bar_all[m, b] = _fit(sb_b.rir[m][b])

    scene = {
        "fs_sim": fs_sim,
        "L_rir": L_rir,
        "prim_to_ref": prim_to_ref,
        "prim_to_ctrl": prim_to_ctrl,
        "prim_to_eval": prim_to_eval,
        "bar_to_ref": bar_all[i0:i1],
        "bar_to_ctrl": bar_all[i1:i2],
        "bar_to_eval": bar_all[i2:i3],
        "bar_coords_jittered": bars_j,
    }
    mon = {
        "prim_to_mon": prim_to_mon,
        "bar_to_mon": bar_all[i3:],
    }
    return scene, mon


def _apply_secondary_path_mismatch(
    scene: dict[str, Any],
    mon: dict[str, np.ndarray],
    spec: MonteCarloRoomSpec,
    fs_hz: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """
    Apply realistic post-commissioning secondary-path & clock-sync mismatch ONLY to the true
    evaluation plant (controller keeps its original commissioned `S_hat`!).
    """
    rng = np.random.default_rng(stable_seed_sha256("m61_sp_drift", spec.room_id, spec.episode_seed))
    # Fractional delay shift combining secondary-path drift + clock offset
    total_shift_samples = float(spec.sec_path_drift_samples + spec.clock_offset_samples)
    delay_us = max(0.0, total_shift_samples * 1e6 / float(fs_hz))
    # For negative shifts, apply a gentle phase-advance / tail trim; for positive shifts, causal fractional delay
    fd = CausalFractionalDelay(abs(total_shift_samples) * 1e6 / float(fs_hz), fs_hz)
    gain_sigma = float(spec.sec_path_gain_mismatch_pct) / 100.0

    def _perturb_bank(rirs: np.ndarray) -> np.ndarray:
        M, B, L = rirs.shape
        out = np.empty_like(rirs)
        for b in range(B):
            g_b = 1.0 + rng.normal(0.0, 0.5 * gain_sigma)
            for m in range(M):
                h = rirs[m, b].copy()
                if total_shift_samples > 0.02:
                    h = fd.apply(h)
                elif total_shift_samples < -0.02:
                    shift_int = int(round(abs(total_shift_samples)))
                    if shift_int > 0 and shift_int < L:
                        h = np.concatenate([h[shift_int:], np.zeros(shift_int, dtype=np.float64)])
                # Perturb late reflections (> 5 ms) to emulate moved furniture / temperature shift
                k_late = min(int(0.005 * fs_hz), L - 1)
                if gain_sigma > 0.0:
                    pert = rng.normal(0.0, 0.35 * gain_sigma, size=L - k_late)
                    h[k_late:] = h[k_late:] * (1.0 + pert)
                out[m, b] = g_b * h
        return out

    sc_out = dict(scene)
    sc_out["bar_to_ctrl"] = _perturb_bank(scene["bar_to_ctrl"])
    sc_out["bar_to_eval"] = _perturb_bank(scene["bar_to_eval"])
    sc_out["bar_to_ref"] = _perturb_bank(scene["bar_to_ref"])
    mon_out = dict(mon)
    mon_out["bar_to_mon"] = _perturb_bank(mon["bar_to_mon"])
    return sc_out, mon_out


class PerturbedMonteCarloPlant(AcousticStreamingPlant):
    """
    Wraps `AcousticStreamingPlant` to add realistic MC operational disturbances WITHOUT
    violating plant/controller separation:
      - Uncorrelated flanking & interior room disturbances (added ONLY to room pressures
        `d_eval_prim`, `d_virt_prim`, `d_mon_prim` — NOT observable by exterior reference mics!).
      - Source movement / spatial coherence loss (uncorrelated exterior diffuse component
        + slow time-varying primary gain/phase envelope across the episode).
      - Continuous clock-rate drift (`clock_drift_ppm`) on `x_ref_prim`.
      - Intermittent sensor dropout bursts (`ref_burst` or `mon_burst`) on public `MeasuredFrame`.
    """

    def __init__(
        self,
        scene_rirs: dict[str, Any],
        mon_rirs: dict[str, np.ndarray],
        speaker: SpeakerDigitalTwinV2,
        source_audio: np.ndarray,
        spec: MonteCarloRoomSpec,
        n_samples: int,
        eval_start_sample: int,
        eff_fb_gain: float,
        band_hz: tuple[float, float],
        noise_seed: int,
    ):
        super().__init__(
            scene_rirs=scene_rirs,
            mon_rirs=mon_rirs,
            speaker=speaker,
            source_audio=source_audio,
            n_samples=n_samples,
            eval_start_sample=eval_start_sample,
            electrical_delay_us=float(spec.electrical_delay_us),
            eff_fb_gain=eff_fb_gain,
            band_hz=band_hz,
            noise_seed=noise_seed,
        )
        rng = np.random.default_rng(noise_seed + 9137)
        N = self.N
        t = np.arange(N, dtype=np.float64) / float(self.fs_hz)

        # 1. Source movement modulation across episode (smooth slow phase/amplitude drift)
        if spec.source_move_deg > 0.5:
            mod_depth = min(0.18, 0.008 * spec.source_move_deg)
            env_move = 1.0 + mod_depth * np.sin(2.0 * np.pi * (0.08 * t + rng.uniform(0.0, 1.0)))
            self._d_eval_prim *= env_move[None, :]
            self._d_virt_prim *= env_move[None, :]
            self._d_mon_prim *= env_move[None, :]

        # 2. Spatial coherence reduction + independent flanking + interior disturbances
        # Total uncorrelated indoor disturbance energy fraction relative to primary field:
        uncorr_coh = max(0.0, 1.0 - float(spec.spatial_coherence) ** 2)
        total_uncorr_ratio = float(
            np.clip(
                0.35 * uncorr_coh + spec.flanking_energy_ratio + spec.interior_disturb_ratio,
                0.0,
                0.65,
            )
        )
        if total_uncorr_ratio > 1e-4:
            sos_bp = _design_modal_bandpass(self.fs_hz, band_hz=(50.0, 350.0))
            # Band-limited independent disturbance sources (flanking + interior)
            raw_ind = signal.sosfilt(sos_bp, rng.standard_normal((2, N)), axis=1)
            raw_ind /= np.maximum(np.sqrt(np.mean(raw_ind ** 2, axis=1, keepdims=True)), 1e-12)
            # Random spatially smooth mixing weights onto eval/virt/mon (NOT onto exterior ref!)
            p_eval_rms = max(float(np.sqrt(np.mean(self._d_eval_prim ** 2))), 1e-9)
            scale = np.sqrt(total_uncorr_ratio) * p_eval_rms
            w_eval = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(self.M_e, 2))
            w_virt = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(self.M_v, 2))
            w_mon = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(self.E, 2))
            self._d_eval_prim += scale * (w_eval @ raw_ind)
            self._d_virt_prim += scale * (w_virt @ raw_ind)
            self._d_mon_prim += scale * (w_mon @ raw_ind)

        # 3. Continuous clock-rate drift (ppm) resampled on exterior reference stream
        if spec.clock_drift_ppm > 1.0:
            idx_base = np.arange(N, dtype=np.float64)
            idx_drift = np.clip(idx_base * (1.0 + spec.clock_drift_ppm * 1e-6), 0.0, N - 1.0)
            for r in range(self.R):
                self._x_ref_prim[r] = np.interp(idx_drift, idx_base, self._x_ref_prim[r])

        # 4. Scheduled sensor dropout window (mid-episode, strictly inside active tracking)
        self._drop_mode = spec.sensor_dropout_mode
        if self._drop_mode != "none" and spec.sensor_dropout_dur_s > 0.0:
            self._drop_start = int(round(0.38 * N))
            self._drop_end = min(N, self._drop_start + int(round(spec.sensor_dropout_dur_s * self.fs_hz)))
        else:
            self._drop_start = -1
            self._drop_end = -1

    def step(self, u_volts_cmd: np.ndarray) -> MeasuredFrame:
        k0 = self._cursor
        frame = super().step(u_volts_cmd)
        if self._drop_mode != "none" and self._drop_start <= k0 < self._drop_end:
            x_ref = frame.x_ref_meas.copy()
            p_mon = frame.p_mon_meas.copy()
            if self._drop_mode == "ref_burst":
                x_ref[:] = 0.0
            elif self._drop_mode == "mon_burst":
                p_mon[:] = 0.0
            return MeasuredFrame(
                sample_start=frame.sample_start,
                sample_count=frame.sample_count,
                timestamp_s=frame.timestamp_s,
                fs_hz=frame.fs_hz,
                x_ref_meas=x_ref,
                p_mon_meas=p_mon,
                u_applied_prev=frame.u_applied_prev,
            )
        return frame


def _bootstrap_ci95(values: np.ndarray, seed: int = 20261214, n_boot: int = 2000) -> dict[str, float]:
    """Deterministic 95% percentile bootstrap CI + distribution quantiles."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0, "mean": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    return {
        "n": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 4),
        "ci95_lo": round(float(np.percentile(boot_means, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(boot_means, 97.5)), 4),
        "min": round(float(np.min(arr)), 4),
        "p05": round(float(np.percentile(arr, 5.0)), 4),
        "p10": round(float(np.percentile(arr, 10.0)), 4),
        "p25": round(float(np.percentile(arr, 25.0)), 4),
        "median": round(float(np.median(arr)), 4),
        "p75": round(float(np.percentile(arr, 75.0)), 4),
        "p90": round(float(np.percentile(arr, 90.0)), 4),
        "p95": round(float(np.percentile(arr, 95.0)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _classify_failure_cluster(row: dict[str, Any], spec: MonteCarloRoomSpec) -> str:
    """Assign each underperforming/failing episode to its dominant physical stressor cluster."""
    dl = float(row["global_dl_db"])
    cov6 = float(row["cov6_pct"])
    p05 = float(row["worst_p05_amp_db"])
    si_ok = bool(row["within_full_episode_si_bounds"])
    spe = float(row["roving_spe_modal_db"])

    if not si_ok:
        return "actuator_si_violation"
    if p05 > 1.0:
        if row["noise_type"] in ("hvac", "karaoke"):
            return "tonal_standing_wave_amplification"
        if abs(spec.sec_path_drift_samples) > 0.6 or spec.sec_path_gain_mismatch_pct > 8.0 or spec.clock_drift_ppm > 35.0:
            return "secondary_path_and_clock_mismatch_amp"
        return "spatial_tail_amplification_other"
    if spe > -15.0:
        return "commissioning_spe_degradation"
    if dl < 3.0 or cov6 < 20.0:
        uncorr = spec.flanking_energy_ratio + spec.interior_disturb_ratio + 0.35 * max(0.0, 1.0 - spec.spatial_coherence ** 2)
        if uncorr >= 0.22:
            return "high_uncorrelated_flanking_interior"
        if abs(spec.sec_path_drift_samples) > 0.65 or spec.sec_path_gain_mismatch_pct > 9.0 or spec.clock_drift_ppm > 35.0:
            return "secondary_path_and_clock_drift"
        if spec.sensor_dropout_mode != "none":
            return "sensor_dropout_recovery_loss"
        if spec.rt60_s >= 0.72:
            return "high_rt60_modal_reverberation"
        if abs(spec.driver_bl_delta_pct) > 6.5 or abs(spec.driver_re_delta_pct) > 6.5:
            return "actuator_parameter_spread"
        return "uniform_rls_low_cov6_baseline"
    return "passing_nominal"


def _evaluate_one_mc_room(
    spec: MonteCarloRoomSpec,
    base_params: DriverParamsSI,
    nominal_spk: SpeakerDigitalTwinV2,
    audio_map: dict[str, np.ndarray],
    cal_audio: np.ndarray,
    noise_classes_for_room: list[str],
    include_second_comm_seed: bool,
    fs_hz: int = 4000,
    ism_order: int = 3,
    duration_s: float = 10.0,
    eval_start_s: float = 4.5,
) -> dict[str, Any]:
    """Run full commissioning + perturbed closed-loop episodes for one MC virtual room."""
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
    grid_spec = {
        "wall_margin_m": 0.35,
        "control_grid_xy": [4, 3],
        "control_heights_m": [1.05, 1.45],
        "validation_grid_xy": [10, 10],
        "validation_heights_m": [0.90, 1.20, 1.55],
    }
    grids = build_spatial_point_sets(room, grid_spec)
    refs = generate_reference_mic_positions(room, n_refs=2)
    phys_mics = generate_physical_monitor_mics(room, n_mics=8)
    bars_6 = generate_m3_topology_positions(room, "boundary_frame_asym", 6)

    band_modal = (80.0, 250.0)
    eff_fb = 0.05 * (10.0 ** (-18.0 / 20.0))
    N_ep = int(round(duration_s * fs_hz))
    ev0 = int(round(eval_start_s * fs_hz))
    evaluator = EvaluatorC1(band_hz=band_modal)
    sos_bp = _design_modal_bandpass(fs_hz, band_hz=band_modal)

    # True room acoustics + perturbed driver digital twin (real T/S manufacturing spread)
    sc_comm, mon_comm = compute_mc_scene_and_mon_rirs(
        room, spec, bars_6, refs, grids.control_coords, grids.validation_coords, phys_mics,
        fs_sim=fs_hz, max_order=ism_order, rir_len_s=0.16,
    )
    true_spk = build_perturbed_speaker_twin(base_params, spec)

    # Commissioning uses TRUE room + TRUE speaker with realistic roving jitter & clock offset,
    # while controller's internal actuator projector uses NOMINAL speaker twin (zero truth leak!)
    cal_1 = run_sequential_commissioning_d1(
        room, bars_6, grids.control_coords, sc_comm, mon_comm, true_spk, cal_audio,
        spe_method="M3_multisine_bayesian_rir",
        n_cal_points=24,
        electrical_delay_us=float(spec.electrical_delay_us),
        fs_hz=fs_hz,
        spe_probe_s_per_pt=3.1,
        pos_jitter_m=float(spec.roving_jitter_m),
        band_hz=band_modal,
        replicate_tag=f"m61_{spec.room_id}_s1_{spec.comm_seed}",
        ism_order=ism_order,
    )

    # Post-commissioning secondary-path & clock-sync mismatch applied to evaluation plant
    sc_eval, mon_eval = _apply_secondary_path_mismatch(sc_comm, mon_comm, spec, fs_hz=fs_hz)

    ep_rows: list[dict[str, Any]] = []
    for nc in noise_classes_for_room:
        ep_seed = stable_seed_sha256("m61_ep_run", spec.room_id, nc, spec.episode_seed)
        pl = PerturbedMonteCarloPlant(
            sc_eval, mon_eval, true_spk, audio_map[nc], spec=spec,
            n_samples=N_ep, eval_start_sample=ev0,
            eff_fb_gain=eff_fb, band_hz=band_modal, noise_seed=ep_seed,
        )
        ct = build_frozen_d1_controller(
            cal_1, nominal_spk, n_refs=pl.R, eff_fb_gain=eff_fb,
            block_size_samples=4, fs_hz=fs_hz, band_hz=band_modal,
            seed=ep_seed + 17,
        )
        run_closed_loop_streaming_episode(pl, ct, block_size_samples=4)
        priv = pl.export_private_state()
        met = evaluator.observe(priv, eval_start_sample=ev0)
        si_full = evaluate_full_episode_si_bounds(priv, true_spk, power_window_s=0.25, si_tolerance=1.0)
        d_bp = signal.sosfilt(sos_bp, priv.d_eval_true, axis=1)[:, ev0:]
        r_bp = signal.sosfilt(sos_bp, priv.p_res_eval_true, axis=1)[:, ev0:]
        sp_aud = audit_spatial_zones_and_hotspots(
            grids.validation_coords, room.dimensions_m,
            np.mean(d_bp ** 2, axis=1), np.mean(r_bp ** 2, axis=1),
        )
        row = {
            "room_id": spec.room_id,
            "archetype": spec.archetype,
            "noise_type": nc,
            "seed_tag": "seed1",
            "comm_time_min": float(cal_1["audit"]["total_commissioning_time_min"]),
            "roving_spe_modal_db": float(cal_1["audit"]["sequential_roving_spe_modal_db"]),
            "wall_spe_modal_db": float(cal_1["audit"]["wall_monitor_spe_modal_db"]),
            "rmt_heldout_nmse_db": float(cal_1["audit"]["sequential_rmt_heldout_nmse_db"]),
            "global_dl_db": round(float(met["global_energy_atten_db"]), 3),
            "cov3_pct": round(float(met["coverage_ge_3db_pct"]), 2),
            "cov6_pct": round(float(met["coverage_ge_6db_pct"]), 2),
            "p05_signed_db": float(sp_aud["p05_signed_db"]),
            "worst_p05_amp_db": round(float(met["worst_tail_5pct_amp_db"]), 3),
            "cvar_5pct_db": float(sp_aud["cvar_5pct_worst_db"]),
            "hotspot_gt_1db_pct": float(sp_aud["hotspot_gt_1db_volume_pct"]),
            "max_v_peak_v": float(si_full["max_v_peak_v"]),
            "max_x_peak_mm": float(si_full["max_x_peak_mm"]),
            "max_p_window_025s_peak_w": float(si_full["max_p_window_025s_peak_w"]),
            "within_full_episode_si_bounds": bool(si_full["within_full_episode_si_bounds"]),
            "all_outputs_finite": bool(si_full["all_finite"] and np.all(np.isfinite(priv.p_res_eval_true))),
            "watchdog_events": int(len(ct.watchdog.events)),
            "min_mimo_gm_db": round(min((t["min_gm_db"] for t in ct.projector.trace), default=60.0), 2),
        }
        row["failure_cluster"] = _classify_failure_cluster(row, spec)
        ep_rows.append(row)

    # Multi-seed commissioning & episode replicate on stratified subset (quantifies FL-M60-02 seed variance)
    replicate_row: dict[str, Any] | None = None
    if include_second_comm_seed:
        cal_2 = run_sequential_commissioning_d1(
            room, bars_6, grids.control_coords, sc_comm, mon_comm, true_spk, cal_audio,
            spe_method="M3_multisine_bayesian_rir",
            n_cal_points=24,
            electrical_delay_us=float(spec.electrical_delay_us),
            fs_hz=fs_hz,
            spe_probe_s_per_pt=3.1,
            pos_jitter_m=float(spec.roving_jitter_m),
            band_hz=band_modal,
            replicate_tag=f"m61_{spec.room_id}_s2_{spec.comm_seed + 999}",
            ism_order=ism_order,
        )
        ep_seed2 = stable_seed_sha256("m61_ep_run_s2", spec.room_id, "traffic", spec.episode_seed + 999)
        pl2 = PerturbedMonteCarloPlant(
            sc_eval, mon_eval, true_spk, audio_map["traffic"], spec=spec,
            n_samples=N_ep, eval_start_sample=ev0,
            eff_fb_gain=eff_fb, band_hz=band_modal, noise_seed=ep_seed2,
        )
        ct2 = build_frozen_d1_controller(
            cal_2, nominal_spk, n_refs=pl2.R, eff_fb_gain=eff_fb,
            block_size_samples=4, fs_hz=fs_hz, band_hz=band_modal,
            seed=ep_seed2 + 17,
        )
        run_closed_loop_streaming_episode(pl2, ct2, block_size_samples=4)
        priv2 = pl2.export_private_state()
        met2 = evaluator.observe(priv2, eval_start_sample=ev0)
        si2 = evaluate_full_episode_si_bounds(priv2, true_spk, power_window_s=0.25, si_tolerance=1.0)
        replicate_row = {
            "room_id": spec.room_id,
            "noise_type": "traffic",
            "seed1_dl_db": ep_rows[0]["global_dl_db"],
            "seed2_dl_db": round(float(met2["global_energy_atten_db"]), 3),
            "abs_dl_diff_db": round(abs(float(met2["global_energy_atten_db"]) - ep_rows[0]["global_dl_db"]), 3),
            "seed1_p05_amp_db": ep_rows[0]["worst_p05_amp_db"],
            "seed2_p05_amp_db": round(float(met2["worst_tail_5pct_amp_db"]), 3),
            "seed1_spe_db": ep_rows[0]["roving_spe_modal_db"],
            "seed2_spe_db": float(cal_2["audit"]["sequential_roving_spe_modal_db"]),
            "seed2_si_ok": bool(si2["within_full_episode_si_bounds"]),
        }

    return {
        "room_spec": asdict(spec),
        "episodes": ep_rows,
        "replicate": replicate_row,
    }


def _plot_m61_distributions(
    traffic_rows: list[dict[str, Any]],
    all_rows: list[dict[str, Any]],
    out_png: Path,
) -> None:
    """Generate publication-quality 4-panel M6.1 Monte Carlo distribution & failure-cluster plot."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=150)

    # Panel 1: Room-level traffic attenuation distribution
    dls = np.array([r["global_dl_db"] for r in traffic_rows], dtype=np.float64)
    ax = axes[0, 0]
    ax.hist(dls, bins=22, color="#2b6cb0", alpha=0.82, edgecolor="white")
    ax.axvline(3.0, color="#c53030", linestyle="--", lw=1.6, label="Mandatory >= 3.0 dB")
    ax.axvline(6.0, color="#2f855a", linestyle=":", lw=1.6, label="Stretch >= 6.0 dB")
    ax.axvline(float(np.median(dls)), color="#1a202c", linestyle="-", lw=1.4, label=f"Median = {np.median(dls):.2f} dB")
    ax.set_title(f"Traffic Global Attenuation Across {len(traffic_rows)} MC Rooms")
    ax.set_xlabel("Active Attenuation (dB)")
    ax.set_ylabel("Room Count")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 2: Per-noise-class attenuation boxplot across all 8 noise classes
    ax = axes[0, 1]
    class_data = []
    class_labels = []
    for nc in ALL_8_NOISE_CLASSES:
        vals = [r["global_dl_db"] for r in all_rows if r["noise_type"] == nc]
        if vals:
            class_data.append(vals)
            class_labels.append(nc.replace("mixture_traffic_speech", "mix_tr_sp").replace("transient_impact", "transient"))
    ax.boxplot(class_data, tick_labels=class_labels, patch_artist=True,
               boxprops=dict(facecolor="#63b3ed", alpha=0.75))
    ax.axhline(3.0, color="#c53030", linestyle="--", lw=1.2)
    ax.axhline(0.0, color="#4a5568", linestyle="-", lw=0.8)
    ax.set_title("Active Attenuation by Noise Class (All 8 Classes)")
    ax.set_ylabel("Global Attenuation (dB)")
    ax.tick_params(axis="x", rotation=32, labelsize=8)
    ax.grid(alpha=0.25)

    # Panel 3: Worst P05 amplification vs Roving SPE scatter
    ax = axes[1, 0]
    spes = np.array([r["roving_spe_modal_db"] for r in all_rows], dtype=np.float64)
    p05s = np.array([r["worst_p05_amp_db"] for r in all_rows], dtype=np.float64)
    colors = ["#c53030" if p > 1.0 else "#3182ce" for p in p05s]
    ax.scatter(spes, p05s, c=colors, alpha=0.68, s=24, edgecolors="none")
    ax.axhline(1.0, color="#c53030", linestyle="--", lw=1.4, label="Mandatory P05 <= 1.0 dB")
    ax.axvline(-15.0, color="#dd6b20", linestyle="--", lw=1.4, label="Mandatory SPE <= -15 dB")
    ax.axvline(-20.0, color="#2f855a", linestyle=":", lw=1.4, label="Stretch SPE <= -20 dB")
    ax.set_title("Worst P05 Amplification vs Roving SPE Across All Episodes")
    ax.set_xlabel("Sequential Roving SPE Modal Misalignment (dB)")
    ax.set_ylabel("Worst P05 Amplification (dB)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 4: Failure cluster breakdown bar chart
    ax = axes[1, 1]
    counts: dict[str, int] = {}
    for r in all_rows:
        c = str(r["failure_cluster"])
        counts[c] = counts.get(c, 0) + 1
    items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    bar_cols = ["#2f855a" if k == "passing_nominal" else "#dd6b20" for k in labels]
    ax.barh(labels[::-1], vals[::-1], color=bar_cols[::-1], alpha=0.85)
    ax.set_title("Episode Outcome & Failure Cluster Breakdown")
    ax.set_xlabel("Episode Count")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle("Track A — M6.1 Monte Carlo Robustness Distributions (Frozen D.1 Baseline)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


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
    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


def run_m61_monte_carlo(
    output_dir: Path,
    n_rooms: int = 108,
    master_seed: int = 20261214,
    fs_hz: int = 4000,
    ism_order: int = 3,
    duration_s: float = 10.0,
    eval_start_s: float = 4.5,
    smoke_mode: bool = False,
) -> dict[str, Any]:
    """
    Execute Track A M6.1 Monte Carlo Robustness suite (>= 100 rooms in production mode).
    Checkpoints progress to `checkpoint_m61.jsonl` every room and supports clean resume.
    """
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    split_guard = SplitIsolationGuard(mode="m6_development")
    split_guard.install_hooks()
    try:
        return _run_m61_inner(
            output_dir=output_dir,
            split_guard=split_guard,
            n_rooms=n_rooms,
            master_seed=master_seed,
            fs_hz=fs_hz,
            ism_order=ism_order,
            duration_s=duration_s,
            eval_start_s=eval_start_s,
            smoke_mode=smoke_mode,
            t0=t0,
        )
    finally:
        split_guard.uninstall_hooks()


def _run_m61_inner(
    output_dir: Path,
    split_guard: SplitIsolationGuard,
    n_rooms: int,
    master_seed: int,
    fs_hz: int,
    ism_order: int,
    duration_s: float,
    eval_start_s: float,
    smoke_mode: bool,
    t0: float,
) -> dict[str, Any]:

    specs = generate_monte_carlo_rooms(n_rooms=n_rooms, master_seed=master_seed)
    base_params = load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10)
    nominal_spk = SpeakerDigitalTwinV2(base_params)

    # Build deterministic split-independent audio suite covering ALL 8 noise classes + cal audio
    base_wavs = {
        "traffic": _load_decimated_audio(DATA_DIR / "input" / "traffic_urban_noise_48k.wav", fs_hz),
        "karaoke": _load_decimated_audio(DATA_DIR / "input" / "karaoke_neighbor_48k.wav", fs_hz),
        "construction": _load_decimated_audio(DATA_DIR / "input" / "construction_site_48k.wav", fs_hz),
        "rain": _load_decimated_audio(DATA_DIR / "input" / "nature_rain_stream_48k.wav", fs_hz),
    }
    audio_map, _ = _build_extended_noise_suite(
        base_wavs, fs_hz, "m61_montecarlo", duration_s=max(16.0, duration_s + 2.0),
    )
    cal_audio = _generate_split_independent_audio(
        base_wavs["traffic"], fs_hz,
        split_seed=stable_seed_sha256("m61_cal_stream", master_seed),
        duration_s=24.0, use_raw_for_regression=False,
    )

    non_traffic_classes = [c for c in ALL_8_NOISE_CLASSES if c != "traffic"]
    n_replicates = min(24, max(2, n_rooms // 4)) if not smoke_mode else min(2, n_rooms)

    ckpt_path = output_dir / "checkpoint_m61.jsonl"
    completed_by_rid: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                completed_by_rid[rec["room_spec"]["room_id"]] = rec

    all_room_specs: list[dict[str, Any]] = []
    all_episodes: list[dict[str, Any]] = []
    all_replicates: list[dict[str, Any]] = []

    for idx, spec in enumerate(specs):
        if spec.room_id in completed_by_rid:
            res = completed_by_rid[spec.room_id]
        else:
            # Every room runs traffic + 1 stratified non-traffic class (ensuring >= 15 rooms/class across 108 rooms)
            extra_nc = non_traffic_classes[idx % len(non_traffic_classes)]
            nc_list = ["traffic", extra_nc]
            do_rep = idx < n_replicates
            res = _evaluate_one_mc_room(
                spec=spec,
                base_params=base_params,
                nominal_spk=nominal_spk,
                audio_map=audio_map,
                cal_audio=cal_audio,
                noise_classes_for_room=nc_list,
                include_second_comm_seed=do_rep,
                fs_hz=fs_hz,
                ism_order=ism_order,
                duration_s=duration_s,
                eval_start_s=eval_start_s,
            )
            with ckpt_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(res) + "\n")
            if (idx + 1) % 10 == 0 or (idx + 1) == n_rooms:
                el = time.perf_counter() - t0
                print(
                    f"[M6.1] Completed {idx + 1}/{n_rooms} rooms ({el:.1f}s) "
                    f"last={spec.room_id} traffic_dl={res['episodes'][0]['global_dl_db']:.2f} dB "
                    f"p05={res['episodes'][0]['worst_p05_amp_db']:.2f} dB",
                    flush=True,
                )
            gc.collect()

        all_room_specs.append(res["room_spec"])
        all_episodes.extend(res["episodes"])
        if res["replicate"] is not None:
            all_replicates.append(res["replicate"])

    # Compute distributions, 95% bootstrap CIs, per-noise summaries, correlations, failure clusters
    traffic_rows = [r for r in all_episodes if r["noise_type"] == "traffic"]
    spec_by_rid = {s["room_id"]: s for s in all_room_specs}

    traffic_dist = {
        "global_dl_db": _bootstrap_ci95(np.array([r["global_dl_db"] for r in traffic_rows]), seed=master_seed + 1),
        "cov3_pct": _bootstrap_ci95(np.array([r["cov3_pct"] for r in traffic_rows]), seed=master_seed + 2),
        "cov6_pct": _bootstrap_ci95(np.array([r["cov6_pct"] for r in traffic_rows]), seed=master_seed + 3),
        "worst_p05_amp_db": _bootstrap_ci95(np.array([r["worst_p05_amp_db"] for r in traffic_rows]), seed=master_seed + 4),
        "roving_spe_modal_db": _bootstrap_ci95(np.array([r["roving_spe_modal_db"] for r in traffic_rows]), seed=master_seed + 5),
        "rmt_heldout_nmse_db": _bootstrap_ci95(np.array([r["rmt_heldout_nmse_db"] for r in traffic_rows]), seed=master_seed + 6),
        "comm_time_min": _bootstrap_ci95(np.array([r["comm_time_min"] for r in traffic_rows]), seed=master_seed + 7),
    }

    per_noise_summary: dict[str, Any] = {}
    for nc in ALL_8_NOISE_CLASSES:
        rows_nc = [r for r in all_episodes if r["noise_type"] == nc]
        if not rows_nc:
            continue
        per_noise_summary[nc] = {
            "n_rooms": len(rows_nc),
            "global_dl_db": _bootstrap_ci95(np.array([r["global_dl_db"] for r in rows_nc]), seed=master_seed + 10),
            "worst_p05_amp_max_db": round(float(max(r["worst_p05_amp_db"] for r in rows_nc)), 3),
            "p05_gt_1db_count": int(sum(1 for r in rows_nc if r["worst_p05_amp_db"] > 1.0)),
            "si_pass_count": int(sum(1 for r in rows_nc if r["within_full_episode_si_bounds"])),
        }

    # Failure cluster counts
    cluster_counts: dict[str, int] = {}
    for r in all_episodes:
        c = str(r["failure_cluster"])
        cluster_counts[c] = cluster_counts.get(c, 0) + 1

    # Spearman rank correlations on traffic rooms across key physical stressors
    stress_keys = [
        "rt60_s", "wall_abs_spread", "source_move_deg", "spatial_coherence",
        "actuator_pos_jitter_m", "mic_pos_jitter_m", "roving_jitter_m",
        "sec_path_drift_samples", "sec_path_gain_mismatch_pct", "clock_drift_ppm",
        "electrical_delay_us", "driver_bl_delta_pct", "flanking_energy_ratio", "interior_disturb_ratio",
    ]
    spearman_sens: dict[str, dict[str, float]] = {}
    dl_vec = np.array([r["global_dl_db"] for r in traffic_rows], dtype=np.float64)
    p05_vec = np.array([r["worst_p05_amp_db"] for r in traffic_rows], dtype=np.float64)
    spe_vec = np.array([r["roving_spe_modal_db"] for r in traffic_rows], dtype=np.float64)
    for k in stress_keys:
        xv = np.array([abs(float(spec_by_rid[r["room_id"]][k])) if "drift_samples" in k or "delta_pct" in k else float(spec_by_rid[r["room_id"]][k]) for r in traffic_rows], dtype=np.float64)
        if np.std(xv) > 1e-12:
            r_dl = float(spearmanr(xv, dl_vec).statistic)
            r_p05 = float(spearmanr(xv, p05_vec).statistic) if np.std(p05_vec) > 1e-12 else 0.0
            r_spe = float(spearmanr(xv, spe_vec).statistic) if np.std(spe_vec) > 1e-12 else 0.0
        else:
            r_dl, r_p05, r_spe = 0.0, 0.0, 0.0
        spearman_sens[k] = {
            "rho_vs_traffic_dl": round(0.0 if np.isnan(r_dl) else r_dl, 4),
            "rho_vs_p05_amp": round(0.0 if np.isnan(r_p05) else r_p05, 4),
            "rho_vs_roving_spe": round(0.0 if np.isnan(r_spe) else r_spe, 4),
        }

    # Worst-10 traffic rooms & worst-10 P05 episodes
    worst_traffic = sorted(traffic_rows, key=lambda r: r["global_dl_db"])[:10]
    worst_p05_eps = sorted(all_episodes, key=lambda r: r["worst_p05_amp_db"], reverse=True)[:10]

    # Replicate variance summary
    rep_summary = {
        "n_replicate_rooms": len(all_replicates),
        "mean_abs_dl_diff_db": round(float(np.mean([r["abs_dl_diff_db"] for r in all_replicates])), 4) if all_replicates else 0.0,
        "max_abs_dl_diff_db": round(float(np.max([r["abs_dl_diff_db"] for r in all_replicates])), 4) if all_replicates else 0.0,
        "p95_abs_dl_diff_db": round(float(np.percentile([r["abs_dl_diff_db"] for r in all_replicates], 95.0)), 4) if all_replicates else 0.0,
    }

    n_ep_total = len(all_episodes)
    si_pass_all = int(sum(1 for r in all_episodes if r["within_full_episode_si_bounds"]))
    finite_all = int(sum(1 for r in all_episodes if r["all_outputs_finite"]))
    p05_pass_all = int(sum(1 for r in all_episodes if r["worst_p05_amp_db"] <= 1.0))
    spe_pass_rooms = int(sum(1 for r in traffic_rows if r["roving_spe_modal_db"] <= -15.0))
    spe_stretch_rooms = int(sum(1 for r in traffic_rows if r["roving_spe_modal_db"] <= -20.0))
    traffic_dl_ge3_rooms = int(sum(1 for r in traffic_rows if r["global_dl_db"] >= 3.0))
    traffic_cov3_ge60_rooms = int(sum(1 for r in traffic_rows if r["cov3_pct"] >= 60.0))
    traffic_cov6_ge20_rooms = int(sum(1 for r in traffic_rows if r["cov6_pct"] >= 20.0))

    summary = {
        "milestone": "M6.1",
        "smoke_mode": bool(smoke_mode),
        "n_rooms": len(specs),
        "n_episodes_total": n_ep_total,
        "n_noise_classes_covered": len(per_noise_summary),
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "pass_rates": {
            "full_episode_si_pass_pct": round(100.0 * si_pass_all / max(n_ep_total, 1), 2),
            "all_outputs_finite_pct": round(100.0 * finite_all / max(n_ep_total, 1), 2),
            "p05_le_1db_episode_pct": round(100.0 * p05_pass_all / max(n_ep_total, 1), 2),
            "spe_le_minus15db_room_pct": round(100.0 * spe_pass_rooms / max(len(traffic_rows), 1), 2),
            "spe_le_minus20db_stretch_room_pct": round(100.0 * spe_stretch_rooms / max(len(traffic_rows), 1), 2),
            "traffic_dl_ge_3db_room_pct": round(100.0 * traffic_dl_ge3_rooms / max(len(traffic_rows), 1), 2),
            "traffic_cov3_ge_60_room_pct": round(100.0 * traffic_cov3_ge60_rooms / max(len(traffic_rows), 1), 2),
            "traffic_cov6_ge_20_room_pct": round(100.0 * traffic_cov6_ge20_rooms / max(len(traffic_rows), 1), 2),
        },
        "traffic_distributions_ci95": traffic_dist,
        "per_noise_class": per_noise_summary,
        "multi_seed_replicate_variance": rep_summary,
        "failure_clusters": cluster_counts,
        "spearman_sensitivities": spearman_sens,
        "worst_10_traffic_rooms": worst_traffic,
        "worst_10_p05_episodes": worst_p05_eps,
        "pro3_benchmark_status": "PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED",
    }

    # Write CSVs, JSONs, plot, reports, split audit, manifest, hashes
    _write_csv(output_dir / "mc_room_parameters.csv", all_room_specs)
    _write_csv(output_dir / "mc_episode_results.csv", all_episodes)
    _write_csv(output_dir / "mc_multiseed_replicates.csv", all_replicates)
    save_json(summary, output_dir / "m61_summary.json")
    _plot_m61_distributions(traffic_rows, all_episodes, output_dir / "m61_montecarlo_distributions.png")

    # Report & Failure Ledger
    td_dl = traffic_dist["global_dl_db"]
    td_c3 = traffic_dist["cov3_pct"]
    td_c6 = traffic_dist["cov6_pct"]
    td_spe = traffic_dist["roving_spe_modal_db"]
    td_rmt = traffic_dist["rmt_heldout_nmse_db"]
    pr = summary["pass_rates"]

    rep_lines = [
        "# Track A — M6.1 Monte Carlo Robustness Report",
        "",
        f"- **Rooms Evaluated:** `{len(specs)}` independent virtual rooms (`MC001..MC{len(specs):03d}`) across all 11 perturbation axes",
        f"- **Total Closed-Loop Streaming Episodes:** `{n_ep_total}` covering `{len(per_noise_summary)}/8` noise classes + `{len(all_replicates)}` multi-seed commissioning replicates",
        f"- **Baseline Architecture:** Frozen D.1 (`boundary_frame_asym`, 6 bars, `dayton_nd91_4` + `DualRateAntiWindupBlockRLSD` + `M3_multisine_bayesian_rir`)",
        f"- **Wall Time:** `{summary['wall_time_s']:.1f} s`",
        "",
        "## 1. Room-Level Distributions & 95% Bootstrap Confidence Intervals (`traffic`)",
        "",
        "| Metric | Mean (95% CI) | Median (IQR) | P05 / P95 | Worst / Best | Pass Rate |",
        "|---|---|---|---|---|---|",
        f"| Traffic Global Attenuation (dB) | `{td_dl['mean']:.3f}` (`[{td_dl['ci95_lo']:.3f}, {td_dl['ci95_hi']:.3f}]`) | `{td_dl['median']:.3f}` (`{td_dl['p25']:.2f}–{td_dl['p75']:.2f}`) | `{td_dl['p05']:.2f}` / `{td_dl['p95']:.2f}` | `{td_dl['min']:.2f}` / `{td_dl['max']:.2f}` | `{pr['traffic_dl_ge_3db_room_pct']:.1f}%` (>=3 dB) |",
        f"| Traffic Coverage >= 3 dB (%) | `{td_c3['mean']:.2f}%` (`[{td_c3['ci95_lo']:.2f}, {td_c3['ci95_hi']:.2f}]`) | `{td_c3['median']:.2f}%` (`{td_c3['p25']:.1f}–{td_c3['p75']:.1f}`) | `{td_c3['p05']:.1f}` / `{td_c3['p95']:.1f}` | `{td_c3['min']:.1f}` / `{td_c3['max']:.1f}` | `{pr['traffic_cov3_ge_60_room_pct']:.1f}%` (>=60%) |",
        f"| Traffic Coverage >= 6 dB (%) | `{td_c6['mean']:.2f}%` (`[{td_c6['ci95_lo']:.2f}, {td_c6['ci95_hi']:.2f}]`) | `{td_c6['median']:.2f}%` (`{td_c6['p25']:.1f}–{td_c6['p75']:.1f}`) | `{td_c6['p05']:.1f}` / `{td_c6['p95']:.1f}` | `{td_c6['min']:.1f}` / `{td_c6['max']:.1f}` | `{pr['traffic_cov6_ge_20_room_pct']:.1f}%` (>=20%) |",
        f"| Roving SPE Modal NMSE (dB) | `{td_spe['mean']:.2f}` (`[{td_spe['ci95_lo']:.2f}, {td_spe['ci95_hi']:.2f}]`) | `{td_spe['median']:.2f}` (`{td_spe['p25']:.2f}–{td_spe['p75']:.2f}`) | `{td_spe['p05']:.2f}` / `{td_spe['p95']:.2f}` | `{td_spe['max']:.2f}` (worst) / `{td_spe['min']:.2f}` | `{pr['spe_le_minus15db_room_pct']:.1f}%` (<=-15 dB) |",
        f"| RMT Held-out NMSE (dB) | `{td_rmt['mean']:.2f}` (`[{td_rmt['ci95_lo']:.2f}, {td_rmt['ci95_hi']:.2f}]`) | `{td_rmt['median']:.2f}` (`{td_rmt['p25']:.2f}–{td_rmt['p75']:.2f}`) | `{td_rmt['p05']:.2f}` / `{td_rmt['p95']:.2f}` | `{td_rmt['max']:.2f}` (worst) / `{td_rmt['min']:.2f}` | — |",
        f"| Full-Episode `[0, N)` SI Bounds | — | — | — | — | **`{pr['full_episode_si_pass_pct']:.2f}%`** (`{si_pass_all}/{n_ep_total}`) |",
        f"| Worst P05 Amp <= 1.0 dB | — | — | — | max `{worst_p05_eps[0]['worst_p05_amp_db']:.3f} dB` | **`{pr['p05_le_1db_episode_pct']:.2f}%`** (`{p05_pass_all}/{n_ep_total}`) |",
        "",
        "## 2. Per-Noise-Class Summary (All 8 Classes)",
        "",
        "| Noise Class | Rooms | Mean Atten (95% CI) dB | Median dB | Min dB | Max P05 Amp dB | P05 > 1 dB | SI PASS |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for nc, st in per_noise_summary.items():
        d = st["global_dl_db"]
        rep_lines.append(
            f"| `{nc}` | {st['n_rooms']} | `{d['mean']:.2f}` (`[{d['ci95_lo']:.2f}, {d['ci95_hi']:.2f}]`) | `{d['median']:.2f}` | `{d['min']:.2f}` | `{st['worst_p05_amp_max_db']:.3f}` | {st['p05_gt_1db_count']} | {st['si_pass_count']}/{st['n_rooms']} |"
        )

    rep_lines += [
        "",
        "## 3. Failure Clusters & Spearman Stress Sensitivities",
        "",
        "| Failure Cluster | Episode Count | Share (%) |",
        "|---|---:|---:|",
    ]
    for cname, cnt in sorted(cluster_counts.items(), key=lambda kv: kv[1], reverse=True):
        rep_lines.append(f"| `{cname}` | {cnt} | `{100.0 * cnt / max(n_ep_total, 1):.2f}%` |")

    rep_lines += [
        "",
        "### Top Spearman Rank Correlations with Traffic Attenuation & P05 Amplification",
        "",
        "| Perturbation Axis | rho vs Traffic dL | rho vs P05 Amp | rho vs Roving SPE |",
        "|---|---:|---:|---:|",
    ]
    for k, sv in sorted(spearman_sens.items(), key=lambda kv: abs(kv[1]["rho_vs_traffic_dl"]), reverse=True):
        rep_lines.append(f"| `{k}` | `{sv['rho_vs_traffic_dl']:+.4f}` | `{sv['rho_vs_p05_amp']:+.4f}` | `{sv['rho_vs_roving_spe']:+.4f}` |")

    rep_lines += [
        "",
        "## 4. Multi-Seed Commissioning & Audio Replicate Variance",
        "",
        f"- Replicate rooms: `{rep_summary['n_replicate_rooms']}`",
        f"- Mean `|dL_seed2 - dL_seed1|`: `{rep_summary['mean_abs_dl_diff_db']:.3f} dB` (P95: `{rep_summary['p95_abs_dl_diff_db']:.3f} dB`, Max: `{rep_summary['max_abs_dl_diff_db']:.3f} dB`)",
    ]
    (output_dir / "report_m61.md").write_text("\n".join(rep_lines) + "\n", encoding="utf-8")

    # Failure ledger
    fl_lines = [
        "# Track A — M6.1 Monte Carlo Failure Ledger",
        "",
        f"- **Episodes with SI violations:** `{n_ep_total - si_pass_all}/{n_ep_total}`",
        f"- **Episodes with `worst_p05_amp_db > 1.0 dB`:** `{n_ep_total - p05_pass_all}/{n_ep_total}`",
        f"- **Traffic rooms with `global_dl_db < 3.0 dB`:** `{len(traffic_rows) - traffic_dl_ge3_rooms}/{len(traffic_rows)}`",
        f"- **Traffic rooms with `cov6_pct < 20.0%`:** `{len(traffic_rows) - traffic_cov6_ge20_rooms}/{len(traffic_rows)}`",
        "",
        "## Top 10 Worst Traffic Rooms (by Global Attenuation)",
        "",
        "| Room | Archetype | dL (dB) | Cov3 (%) | Cov6 (%) | P05 Amp (dB) | SPE (dB) | Cluster |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in worst_traffic:
        fl_lines.append(
            f"| `{r['room_id']}` | `{r['archetype']}` | `{r['global_dl_db']:.3f}` | `{r['cov3_pct']:.1f}` | `{r['cov6_pct']:.1f}` | `{r['worst_p05_amp_db']:.3f}` | `{r['roving_spe_modal_db']:.2f}` | `{r['failure_cluster']}` |"
        )
    fl_lines += [
        "",
        "## Top 10 Worst P05 Amplification Episodes",
        "",
        "| Room | Noise | dL (dB) | P05 Amp (dB) | Hotspot >1dB (%) | SPE (dB) | Cluster |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in worst_p05_eps:
        fl_lines.append(
            f"| `{r['room_id']}` | `{r['noise_type']}` | `{r['global_dl_db']:.3f}` | `{r['worst_p05_amp_db']:.3f}` | `{r['hotspot_gt_1db_pct']:.1f}` | `{r['roving_spe_modal_db']:.2f}` | `{r['failure_cluster']}` |"
        )
    (output_dir / "failure_ledger_m61.md").write_text("\n".join(fl_lines) + "\n", encoding="utf-8")

    export_split_audit(output_dir / "split_isolation_audit.json", split_guard)
    manifest = collect_run_manifest(
        seed=master_seed,
        config_paths=["configs/benchmarks/track_a_m6_gates.yaml", "configs/speakers/drivers.yaml"],
        eval_window={"duration_s": duration_s, "eval_start_s": eval_start_s, "n_rooms": n_rooms},
    )
    save_json(manifest, output_dir / "manifest.json")
    hashes = {
        p.name: _sha256_file(p)
        for p in sorted(output_dir.iterdir())
        if p.is_file() and p.name not in ("artifact_hashes.json", "checkpoint_m61.jsonl")
    }
    save_json({"files_sha256": hashes}, output_dir / "artifact_hashes.json")
    return summary
