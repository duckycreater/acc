"""
physical_mc_disturbance.py
Phase F (M1) — Physically Consistent 3D ISM / Helmholtz Monte Carlo Spatial Disturbance
Fields & Selectively Ported Track A M6.1 Stress Parameterization (Closes BUG-058).

Provenance:
  - Selectively ported from frozen Track A M6 reference (`acoustic_wt_track_a_m6`,
    commit `1d4dc78f0d2e2db5e17b491226f713f634421830`, `src/dsp/track_a_m61_montecarlo.py`
    and `evaluate_full_episode_si_bounds` from `src/evaluation/track_a_m6_gates.py`).
  - Rebound strictly to Phase F integrity contracts (`src.phase_f.integrity.splits_f` and
    `src.phase_f.integrity.reporting_schema`) — NEVER imports `split_guard` or
    `track_a_m6_gates`.
  - Replaces `BUG-058` unphysical i.i.d. random Gaussian mixing (`w_eval`, `w_virt`, `w_mon`)
    with physically consistent 3D ISM / Helmholtz spatial disturbance propagation:
      1. Unwanted external airborne (`s_ext`): primary aperture 3D ISM + exterior ref mics.
      2. Exterior spatial coherence loss: physical incoherent off-axis / multi-patch
         exterior diffraction propagating through 3D ISM aperture RIRs.
      3. Unwanted structure-borne / flanking (`s_flank_ind`): physical 3D ISM RIRs from
         flanking boundary junction centers to `(ctrl, eval, mon)` (zero leakage to `x_ref`).
      4. Unwanted interior disturbance (`s_internal`): physical 3D ISM RIRs from physical
         interior source coordinates to `(ctrl, eval, mon)` (zero leakage to `x_ref`).
      5. Optional desired indoor sound (`s_desired`): physical 3D ISM RIRs from interior
         occupant source to `(ctrl, eval, mon)` (tracked separately for F3/F4).
    Also provides a paired `legacy_bug058_iid_mixing: bool = False` toggle so `EXP-01` can
    isolate the exact `BUG-058` artifact on matched rooms and waveforms.
"""

from __future__ import annotations

from dataclasses import replace, dataclass
from typing import Any

import numpy as np
import pyroomacoustics as pra
import scipy.signal as signal

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.dsp.causal_wiener_m4 import _design_modal_bandpass
from src.dsp.fractional_delay import CausalFractionalDelay
from src.dsp.streaming_plant_c1 import (
    AcousticStreamingPlant,
    MeasuredFrame,
    PrivatePlantState,
)
from src.optimization.oracle_solver import build_distributed_aperture_sources
from src.phase_f.integrity.splits_f import assert_room_ids_allowed
from src.physics.modal_solver import RoomSpec, SPEED_OF_SOUND_DEFAULT
from src.physics.speaker_twin_v2 import DriverParamsSI, P_REF_PA, SpeakerDigitalTwinV2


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
    wall_abs_spread: float             # +/- fractional spread across 6 walls (furniture/absorption)
    source_azimuth_deg: float          # exterior incidence angle [-45, +45] deg
    source_move_deg: float             # azimuth drift across episode [0, 18] deg
    spatial_coherence: float           # exterior coherence [0.55, 1.0]
    actuator_pos_jitter_m: float       # mounting jitter sigma [0.005, 0.030] m
    mic_pos_jitter_m: float            # ref/mon mounting jitter sigma [0.005, 0.025] m
    roving_jitter_m: float             # commissioning roving jitter [0.010, 0.025] m
    sec_path_drift_samples: float      # post-commissioning fractional delay shift [-1.2, +1.2] samples
    sec_path_gain_mismatch_pct: float  # post-commissioning modal gain/scattering mismatch [0, 15]%
    clock_offset_samples: float        # initial sync offset [-0.5, +0.5] samples
    clock_drift_ppm: float             # continuous clock drift [0, 60] ppm
    sensor_dropout_mode: str           # "none" | "ref_burst" | "mon_burst"
    sensor_dropout_dur_s: float        # 0.0 or [0.15, 0.35] s
    electrical_delay_us: float         # ADC/DSP/DAC latency [200, 600] us
    driver_re_delta_pct: float         # Re tolerance [-10, +10]%
    driver_bl_delta_pct: float         # Bl tolerance [-10, +10]%
    driver_cms_delta_pct: float        # Cms tolerance [-12, +12]%
    driver_rms_delta_pct: float        # Rms tolerance [-12, +12]%
    flanking_energy_ratio: float       # uncorrelated flanking path energy [0.0, 0.25]
    interior_disturb_ratio: float      # uncorrelated interior disturbance energy [0.0, 0.16]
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
    Generate `n_rooms` independently parameterized virtual rooms using stratified Latin
    Hypercube Sampling over all 11 physical/engineering stress axes.
    Room IDs `MC001..MC{n_rooms:03d}` are validated via `PhaseFSplitGuard` (`splits_f.py`).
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
        wall_spread = float(0.08 + 0.34 * u[i, 6])
        az_deg = float(-42.0 + 84.0 * u[i, 7])
        move_deg = float(18.0 * u[i, 8])
        coherence = float(0.55 + 0.45 * u[i, 9])
        act_jit = float(0.005 + 0.025 * u[i, 10])
        mic_jit = float(0.005 + 0.020 * u[i, 11])
        rov_jit = float(0.010 + 0.015 * u[i, 12])
        sp_shift = float(-1.2 + 2.4 * u[i, 13])
        sp_gain = float(15.0 * u[i, 14])
        clk_off = float(-0.50 + 1.00 * u[i, 15])
        clk_ppm = float(60.0 * u[i, 16])
        elec_us = float(200.0 + 400.0 * u[i, 17])
        re_pct = float(-10.0 + 20.0 * u[i, 18])
        bl_pct = float(-10.0 + 20.0 * u[i, 19])
        cms_pct = float(-12.0 + 24.0 * u[i, 20])
        rms_pct = float(-12.0 + 24.0 * u[i, 21])

        sub_rng = np.random.default_rng(stable_seed_sha256("m61_sub", rid, master_seed))
        flank_ratio = float(sub_rng.uniform(0.0, 0.06) if (i % 3 != 0) else sub_rng.uniform(0.06, 0.25))
        int_ratio = float(sub_rng.uniform(0.0, 0.04) if (i % 4 != 0) else sub_rng.uniform(0.04, 0.16))
        if i % 5 == 0:
            drop_mode = "ref_burst" if (i % 10 == 0) else "mon_burst"
            drop_dur = float(sub_rng.uniform(0.15, 0.35))
        else:
            drop_mode = "none"
            drop_dur = 0.0

        specs.append(
            MonteCarloRoomSpec(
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
            )
        )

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


def _compute_nonuniform_materials(
    room: RoomSpec,
    spread: float,
    rng: np.random.Generator,
) -> dict[str, pra.Material]:
    """Build 6-wall non-uniform absorption dictionary simulating furniture, curtains, carpet, glass."""
    base_abs, _ = pra.inverse_sabine(room.rt60_s, list(room.dimensions_m))
    base_abs = float(np.clip(base_abs, 0.05, 0.85))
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


def _clip_coords_to_room(
    coords: np.ndarray,
    dims: tuple[float, float, float],
    margin: float = 0.04,
) -> np.ndarray:
    out = np.asarray(coords, dtype=np.float64).copy()
    for ax in range(3):
        out[:, ax] = np.clip(out[:, ax], margin, dims[ax] - margin)
    return out


def _default_physical_disturbance_coords(
    room: RoomSpec,
    spec: MonteCarloRoomSpec,
) -> dict[str, np.ndarray]:
    """
    Physical 3D coordinates for independent flanking boundary junctions, interior
    disturbance source, diffuse off-axis aperture patches, and desired indoor source.
    """
    lx, ly, lz = room.dimensions_m
    rng = np.random.default_rng(stable_seed_sha256("phys_dist_coords", spec.room_id, spec.comm_seed))

    # 2 flanking boundary junction sources (ceiling-facade junction & side masonry wall)
    flank_raw = np.array(
        [
            [0.38 * lx + rng.uniform(-0.12, 0.12), 0.06, lz - 0.06],
            [0.32 * lx + rng.uniform(-0.12, 0.12), ly - 0.06, 0.52 * lz],
        ],
        dtype=np.float64,
    )
    flank_coords = _clip_coords_to_room(flank_raw, room.dimensions_m, margin=0.05)

    # 1 physical interior disturbance source (e.g. indoor appliance / fan / hallway leak)
    int_raw = np.array(
        [[0.74 * lx + rng.uniform(-0.15, 0.15), 0.76 * ly + rng.uniform(-0.15, 0.15), 1.12]],
        dtype=np.float64,
    )
    int_coord = _clip_coords_to_room(int_raw, room.dimensions_m, margin=0.12)

    # 1 physical desired indoor source (occupant speech / alarm)
    des_raw = np.array(
        [[0.55 * lx, 0.45 * ly, 1.42]],
        dtype=np.float64,
    )
    des_coord = _clip_coords_to_room(des_raw, room.dimensions_m, margin=0.15)

    # Diffuse exterior diffraction aperture points (for incoherent spatial_coherence < 1 component)
    ap_pts = build_distributed_aperture_sources(room.dimensions_m, room.primary_aperture_m)
    # Pick 3 spatially separated aperture edge/center patches for incoherent diffraction
    if ap_pts.shape[0] >= 3:
        idx = np.linspace(0, ap_pts.shape[0] - 1, 3, dtype=int)
        diff_ap_pts = ap_pts[idx].copy()
    else:
        diff_ap_pts = ap_pts.copy()
    diff_ap_pts = _clip_coords_to_room(diff_ap_pts, room.dimensions_m, margin=0.04)

    return {
        "flank_coords": flank_coords,
        "int_source_coord": int_coord,
        "desired_source_coord": des_coord,
        "diff_ap_pts": diff_ap_pts,
    }


def compute_physical_disturbance_rirs(
    room: RoomSpec,
    spec: MonteCarloRoomSpec,
    ctrl_coords: np.ndarray,
    eval_coords: np.ndarray,
    mon_coords: np.ndarray,
    *,
    mats: dict[str, pra.Material] | None = None,
    fs_sim: int = 4000,
    max_order: int = 3,
    rir_len_s: float = 0.16,
    frac_delay_length: int = 9,
) -> dict[str, Any]:
    """
    Compute physically consistent 3D ISM RIRs for:
      - Flanking boundary junctions -> (ctrl, eval, mon) [shape (M, 2, L)]
      - Interior disturbance source -> (ctrl, eval, mon) [shape (M, 1, L)]
      - Diffuse incoherent aperture diffraction -> (ctrl, eval, mon) [shape (M, P_diff, L)]
      - Desired indoor source -> (ctrl, eval, mon) [shape (M, 1, L)]
    Zero leakage onto exterior `x_ref`!
    """
    if mats is None:
        rng_m = np.random.default_rng(stable_seed_sha256("m61_rir", spec.room_id, spec.comm_seed))
        mats = _compute_nonuniform_materials(room, spec.wall_abs_spread, rng_m)

    pra.constants.set("frac_delay_length", frac_delay_length)
    pad_s = frac_delay_length // 2
    L_rir = int(round(rir_len_s * fs_sim))

    def _fit(raw: np.ndarray) -> np.ndarray:
        stripped = np.asarray(raw[pad_s:], dtype=np.float64)
        out = np.zeros(L_rir, dtype=np.float64)
        nc = min(stripped.size, L_rir)
        out[:nc] = stripped[:nc]
        return out

    coords_map = _default_physical_disturbance_coords(room, spec)
    flank_pts = coords_map["flank_coords"]
    int_pts = coords_map["int_source_coord"]
    des_pts = coords_map["desired_source_coord"]
    diff_pts = coords_map["diff_ap_pts"]

    all_src = np.vstack([flank_pts, int_pts, des_pts, diff_pts])
    Mc = ctrl_coords.shape[0]
    Me = eval_coords.shape[0]
    E = mon_coords.shape[0]
    all_mics = np.vstack([ctrl_coords, eval_coords, mon_coords])

    sb = pra.ShoeBox(list(room.dimensions_m), fs=fs_sim, materials=mats, max_order=max_order)
    for pt in all_src:
        sb.add_source(pt.tolist())
    sb.add_microphone_array(all_mics.T)
    sb.compute_rir()

    n_mics = all_mics.shape[0]
    n_src = all_src.shape[0]
    rirs = np.zeros((n_mics, n_src, L_rir), dtype=np.float64)
    for m in range(n_mics):
        for s_idx in range(n_src):
            rirs[m, s_idx] = _fit(sb.rir[m][s_idx])

    nf = flank_pts.shape[0]
    ni = int_pts.shape[0]
    nd = des_pts.shape[0]
    s0 = 0
    s1 = nf
    s2 = s1 + ni
    s3 = s2 + nd

    i0 = 0
    i1 = Mc
    i2 = i1 + Me

    return {
        "flank_to_ctrl": rirs[i0:i1, s0:s1],
        "flank_to_eval": rirs[i1:i2, s0:s1],
        "flank_to_mon": rirs[i2:, s0:s1],
        "int_to_ctrl": rirs[i0:i1, s1:s2],
        "int_to_eval": rirs[i1:i2, s1:s2],
        "int_to_mon": rirs[i2:, s1:s2],
        "desired_to_ctrl": rirs[i0:i1, s2:s3],
        "desired_to_eval": rirs[i1:i2, s2:s3],
        "desired_to_mon": rirs[i2:, s2:s3],
        "diff_to_ctrl": rirs[i0:i1, s3:],
        "diff_to_eval": rirs[i1:i2, s3:],
        "diff_to_mon": rirs[i2:, s3:],
        "flank_coords": flank_pts,
        "int_source_coord": int_pts,
        "desired_source_coord": des_pts,
        "diff_ap_pts": diff_pts,
    }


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
    Compute strictly causal 3D ISM RIRs for a Monte Carlo virtual room with:
      - Non-uniform 6-wall absorption (furniture & boundary variation)
      - Mounting position jitter on bars, ref mics, monitor mics
      - Exterior azimuth incidence angle `spec.source_azimuth_deg`
      - Physically consistent 3D ISM flanking junction, interior noise, desired indoor,
        and incoherent diffraction RIRs (for `Physical3DISMDisturbancePlant`, closing BUG-058).
    """
    assert_room_ids_allowed([room.room_id, spec.room_id])
    rng = np.random.default_rng(stable_seed_sha256("m61_rir", spec.room_id, spec.comm_seed))
    mats = _compute_nonuniform_materials(room, spec.wall_abs_spread, rng)
    pra.constants.set("frac_delay_length", frac_delay_length)
    pad_s = frac_delay_length // 2
    L_rir = int(round(rir_len_s * fs_sim))

    bars_j = _clip_coords_to_room(
        bar_coords + rng.normal(0.0, spec.actuator_pos_jitter_m, size=bar_coords.shape),
        room.dimensions_m,
        margin=0.04,
    )
    refs_j = _clip_coords_to_room(
        ref_coords + rng.normal(0.0, spec.mic_pos_jitter_m, size=ref_coords.shape),
        room.dimensions_m,
        margin=0.03,
    )
    mons_j = _clip_coords_to_room(
        mon_coords + rng.normal(0.0, spec.mic_pos_jitter_m, size=mon_coords.shape),
        room.dimensions_m,
        margin=0.04,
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

    # 3. Physical 3D ISM flanking / interior / desired / diffuse disturbance RIRs
    phys_dist = compute_physical_disturbance_rirs(
        room,
        spec,
        ctrl_coords,
        eval_coords,
        mons_j,
        mats=mats,
        fs_sim=fs_sim,
        max_order=max_order,
        rir_len_s=rir_len_s,
        frac_delay_length=frac_delay_length,
    )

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
        # Physical 3D ISM disturbance RIRs (zero ref leakage)
        "flank_to_ctrl": phys_dist["flank_to_ctrl"],
        "flank_to_eval": phys_dist["flank_to_eval"],
        "int_to_ctrl": phys_dist["int_to_ctrl"],
        "int_to_eval": phys_dist["int_to_eval"],
        "desired_to_ctrl": phys_dist["desired_to_ctrl"],
        "desired_to_eval": phys_dist["desired_to_eval"],
        "diff_to_ctrl": phys_dist["diff_to_ctrl"],
        "diff_to_eval": phys_dist["diff_to_eval"],
        "flank_coords": phys_dist["flank_coords"],
        "int_source_coord": phys_dist["int_source_coord"],
        "desired_source_coord": phys_dist["desired_source_coord"],
        "diff_ap_pts": phys_dist["diff_ap_pts"],
    }
    mon = {
        "prim_to_mon": prim_to_mon,
        "bar_to_mon": bar_all[i3:],
        "flank_to_mon": phys_dist["flank_to_mon"],
        "int_to_mon": phys_dist["int_to_mon"],
        "desired_to_mon": phys_dist["desired_to_mon"],
        "diff_to_mon": phys_dist["diff_to_mon"],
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
    evaluation plant (controller keeps its original commissioned `S_hat`).
    """
    rng = np.random.default_rng(stable_seed_sha256("m61_sp_drift", spec.room_id, spec.episode_seed))
    total_shift_samples = float(spec.sec_path_drift_samples + spec.clock_offset_samples)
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
                    if 0 < shift_int < L:
                        h = np.concatenate([h[shift_int:], np.zeros(shift_int, dtype=np.float64)])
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


class Physical3DISMDisturbancePlant(AcousticStreamingPlant):
    """
    Physically consistent 3D ISM / Helmholtz Monte Carlo streaming plant replacing BUG-058.

    Separates:
      1. Unwanted external airborne (`s_ext`): primary aperture + exterior ref mics.
      2. Exterior coherence loss (`spatial_coherence < 1`): diffuse aperture 3D ISM RIRs.
      3. Unwanted flanking (`s_flank_ind`): physical boundary-junction 3D ISM RIRs (zero x_ref leak).
      4. Unwanted interior (`s_internal`): physical interior source 3D ISM RIRs (zero x_ref leak).
      5. Desired indoor sound (`s_desired`, optional): physical indoor source 3D ISM RIRs.

    Set `legacy_bug058_iid_mixing=True` ONLY for paired forensic reproduction of BUG-058 in EXP-01.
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
        band_hz: tuple[float, float] = (80.0, 250.0),
        noise_seed: int = 20261216,
        *,
        room: RoomSpec | None = None,
        legacy_bug058_iid_mixing: bool = False,
        enable_coherence_loss: bool = True,
        enable_flanking: bool = True,
        enable_interior_disturbance: bool = True,
        desired_audio: np.ndarray | None = None,
        desired_spl_db: float = 65.0,
        ref_snr_db: float = 40.0,
        mon_snr_db: float = 45.0,
        nominal_indoor_spl_db: float = 75.0,
        k_min_fb: int = 1,
        enable_limiter: bool = True,
        soft_knee_ratio: float = 0.85,
    ):
        self.spec = spec
        self.legacy_bug058_iid_mixing = bool(legacy_bug058_iid_mixing)
        super().__init__(
            scene_rirs=scene_rirs,
            mon_rirs=mon_rirs,
            speaker=speaker,
            source_audio=source_audio,
            n_samples=n_samples,
            eval_start_sample=eval_start_sample,
            electrical_delay_us=float(spec.electrical_delay_us),
            eff_fb_gain=eff_fb_gain,
            k_min_fb=k_min_fb,
            ref_snr_db=ref_snr_db,
            mon_snr_db=mon_snr_db,
            nominal_indoor_spl_db=nominal_indoor_spl_db,
            band_hz=band_hz,
            enable_limiter=enable_limiter,
            soft_knee_ratio=soft_knee_ratio,
            noise_seed=noise_seed,
        )

        rng = np.random.default_rng(noise_seed + 9137)
        N = self.N
        t = np.arange(N, dtype=np.float64) / float(self.fs_hz)

        # 1. Source movement modulation across episode (smooth slow amplitude drift)
        if spec.source_move_deg > 0.5:
            mod_depth = min(0.18, 0.008 * spec.source_move_deg)
            env_move = 1.0 + mod_depth * np.sin(2.0 * np.pi * (0.08 * t + rng.uniform(0.0, 1.0)))
            self._d_eval_prim *= env_move[None, :]
            self._d_virt_prim *= env_move[None, :]
            self._d_mon_prim *= env_move[None, :]

        # Store clean external airborne primary baseline before adding uncorrelated floors
        self._d_ext_airborne_eval = self._d_eval_prim.copy()
        self._d_ext_airborne_virt = self._d_virt_prim.copy()
        self._d_ext_airborne_mon = self._d_mon_prim.copy()

        self._d_coherence_loss_eval = np.zeros_like(self._d_eval_prim)
        self._d_flank_eval = np.zeros_like(self._d_eval_prim)
        self._d_interior_eval = np.zeros_like(self._d_eval_prim)
        self._d_desired_eval = np.zeros_like(self._d_eval_prim)
        self._d_desired_virt = np.zeros_like(self._d_virt_prim)
        self._d_desired_mon = np.zeros_like(self._d_mon_prim)

        uncorr_coh = max(0.0, 1.0 - float(spec.spatial_coherence) ** 2) if enable_coherence_loss else 0.0
        coh_ratio = 0.35 * uncorr_coh
        flank_ratio = float(spec.flanking_energy_ratio) if enable_flanking else 0.0
        int_ratio = float(spec.interior_disturb_ratio) if enable_interior_disturbance else 0.0
        total_uncorr_ratio = float(np.clip(coh_ratio + flank_ratio + int_ratio, 0.0, 0.65))

        sos_bp = _design_modal_bandpass(self.fs_hz, band_hz=(50.0, min(350.0, 0.45 * self.fs_hz)))
        ev0 = min(self.eval_start_sample, max(N - 1, 0))
        p_eval_rms = max(float(np.sqrt(np.mean(self._d_ext_airborne_eval[:, ev0:] ** 2))), 1e-9)

        if total_uncorr_ratio > 1e-6:
            if self.legacy_bug058_iid_mixing:
                # Exact reproduction of BUG-058 i.i.d. Gaussian spatial mixing (EXP-01 contrast ONLY)
                raw_ind = signal.sosfilt(sos_bp, rng.standard_normal((2, N)), axis=1)
                raw_ind /= np.maximum(np.sqrt(np.mean(raw_ind ** 2, axis=1, keepdims=True)), 1e-12)
                scale = np.sqrt(total_uncorr_ratio) * p_eval_rms
                w_eval = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(self.M_e, 2))
                w_virt = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(self.M_v, 2))
                w_mon = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(self.E, 2))
                d_iid_eval = scale * (w_eval @ raw_ind)
                d_iid_virt = scale * (w_virt @ raw_ind)
                d_iid_mon = scale * (w_mon @ raw_ind)
                self._d_eval_prim += d_iid_eval
                self._d_virt_prim += d_iid_virt
                self._d_mon_prim += d_iid_mon
                self._d_flank_eval = d_iid_eval.copy()
            else:
                # Physically consistent 3D ISM / Helmholtz propagation for every disturbance source!
                has_phys = all(
                    k in scene_rirs
                    for k in ("flank_to_eval", "flank_to_ctrl", "int_to_eval", "int_to_ctrl", "diff_to_eval", "diff_to_ctrl")
                ) and all(
                    k in mon_rirs for k in ("flank_to_mon", "int_to_mon", "diff_to_mon")
                )
                if not has_phys:
                    raise ValueError(
                        "Physical3DISMDisturbancePlant requires physical 3D ISM flanking/interior/diff RIRs "
                        "from compute_mc_scene_and_mon_rirs or compute_physical_disturbance_rirs."
                    )

                # Preserve exact total_uncorr_ratio cap [0, 0.65] proportionally across the 3 physical sources
                raw_sum = max(coh_ratio + flank_ratio + int_ratio, 1e-12)
                cap_scale = total_uncorr_ratio / raw_sum
                coh_eff = coh_ratio * cap_scale
                flank_eff = flank_ratio * cap_scale
                int_eff = int_ratio * cap_scale

                def _convolve_sources(src_mat: np.ndarray, rir_bank: np.ndarray) -> np.ndarray:
                    # src_mat: (S, N), rir_bank: (M, S, L) -> (M, N)
                    M_t, S_t, _ = rir_bank.shape
                    acc = np.zeros((M_t, N), dtype=np.float64)
                    for s_i in range(S_t):
                        acc += signal.oaconvolve(src_mat[s_i][None, :], rir_bank[:, s_i, :], axes=-1)[:, :N]
                    return acc

                # 2a. Exterior spatial coherence loss via physical 3D ISM diffuse aperture patches
                if coh_eff > 1e-7:
                    n_diff = scene_rirs["diff_to_eval"].shape[1]
                    s_diff = signal.sosfilt(sos_bp, rng.standard_normal((n_diff, N)), axis=1)
                    s_diff /= np.maximum(np.sqrt(np.mean(s_diff ** 2, axis=1, keepdims=True)), 1e-12)
                    d_c_eval = _convolve_sources(s_diff, scene_rirs["diff_to_eval"])
                    d_c_virt = _convolve_sources(s_diff, scene_rirs["diff_to_ctrl"])
                    d_c_mon = _convolve_sources(s_diff, mon_rirs["diff_to_mon"])
                    rms_c = max(float(np.sqrt(np.mean(d_c_eval[:, ev0:] ** 2))), 1e-12)
                    g_c = (np.sqrt(coh_eff) * p_eval_rms) / rms_c
                    self._d_coherence_loss_eval = g_c * d_c_eval
                    self._d_eval_prim += self._d_coherence_loss_eval
                    self._d_virt_prim += g_c * d_c_virt
                    self._d_mon_prim += g_c * d_c_mon

                # 2b. Structure-borne / flanking junction disturbance via physical 3D ISM RIRs
                if flank_eff > 1e-7:
                    n_fl = scene_rirs["flank_to_eval"].shape[1]
                    s_fl = signal.sosfilt(sos_bp, rng.standard_normal((n_fl, N)), axis=1)
                    s_fl /= np.maximum(np.sqrt(np.mean(s_fl ** 2, axis=1, keepdims=True)), 1e-12)
                    d_f_eval = _convolve_sources(s_fl, scene_rirs["flank_to_eval"])
                    d_f_virt = _convolve_sources(s_fl, scene_rirs["flank_to_ctrl"])
                    d_f_mon = _convolve_sources(s_fl, mon_rirs["flank_to_mon"])
                    rms_f = max(float(np.sqrt(np.mean(d_f_eval[:, ev0:] ** 2))), 1e-12)
                    g_f = (np.sqrt(flank_eff) * p_eval_rms) / rms_f
                    self._d_flank_eval = g_f * d_f_eval
                    self._d_eval_prim += self._d_flank_eval
                    self._d_virt_prim += g_f * d_f_virt
                    self._d_mon_prim += g_f * d_f_mon

                # 2c. Interior room disturbance source via physical 3D ISM RIRs
                if int_eff > 1e-7:
                    n_in = scene_rirs["int_to_eval"].shape[1]
                    s_in = signal.sosfilt(sos_bp, rng.standard_normal((n_in, N)), axis=1)
                    s_in /= np.maximum(np.sqrt(np.mean(s_in ** 2, axis=1, keepdims=True)), 1e-12)
                    d_i_eval = _convolve_sources(s_in, scene_rirs["int_to_eval"])
                    d_i_virt = _convolve_sources(s_in, scene_rirs["int_to_ctrl"])
                    d_i_mon = _convolve_sources(s_in, mon_rirs["int_to_mon"])
                    rms_i = max(float(np.sqrt(np.mean(d_i_eval[:, ev0:] ** 2))), 1e-12)
                    g_i = (np.sqrt(int_eff) * p_eval_rms) / rms_i
                    self._d_interior_eval = g_i * d_i_eval
                    self._d_eval_prim += self._d_interior_eval
                    self._d_virt_prim += g_i * d_i_virt
                    self._d_mon_prim += g_i * d_i_mon

        # 2d. Desired indoor sound (speech/music/alarm) via physical 3D ISM RIRs (zero x_ref leak!)
        if desired_audio is not None and "desired_to_eval" in scene_rirs:
            des_sig = np.asarray(desired_audio[:N], dtype=np.float64)
            if des_sig.size < N:
                des_sig = np.pad(des_sig, (0, N - des_sig.size))
            d_d_eval = signal.oaconvolve(des_sig[None, :], scene_rirs["desired_to_eval"][:, 0, :], axes=-1)[:, :N]
            d_d_virt = signal.oaconvolve(des_sig[None, :], scene_rirs["desired_to_ctrl"][:, 0, :], axes=-1)[:, :N]
            d_d_mon = signal.oaconvolve(des_sig[None, :], mon_rirs["desired_to_mon"][:, 0, :], axes=-1)[:, :N]
            rms_d = max(float(np.sqrt(np.mean(d_d_eval[:, ev0:] ** 2))), 1e-12)
            g_d = (P_REF_PA * (10.0 ** (desired_spl_db / 20.0))) / rms_d
            self._d_desired_eval = g_d * d_d_eval
            self._d_desired_virt = g_d * d_d_virt
            self._d_desired_mon = g_d * d_d_mon
            self._d_eval_prim += self._d_desired_eval
            self._d_virt_prim += self._d_desired_virt
            self._d_mon_prim += self._d_desired_mon

        # Refresh monitor sensor noise to reflect physical indoor monitor pressure (preserving SNR)
        if not self.legacy_bug058_iid_mixing:
            rng_m = np.random.default_rng(noise_seed + 4242)
            mon_rms = max(
                float(np.sqrt(np.mean(self._d_mon_prim ** 2))),
                P_REF_PA * (10.0 ** (nominal_indoor_spl_db / 20.0)),
            )
            self._d_mon_prim_noisy = np.ascontiguousarray(
                self._d_mon_prim + rng_m.standard_normal(self._d_mon_prim.shape) * (mon_rms * (10.0 ** (-mon_snr_db / 20.0))),
                dtype=np.float64,
            )

        # 3. Continuous clock-rate drift (ppm) resampled on exterior reference stream
        if spec.clock_drift_ppm > 1.0:
            idx_base = np.arange(N, dtype=np.float64)
            idx_drift = np.clip(idx_base * (1.0 + spec.clock_drift_ppm * 1e-6), 0.0, N - 1.0)
            for r in range(self.R):
                self._x_ref_prim[r] = np.interp(idx_drift, idx_base, self._x_ref_prim[r])
                self._x_ref_prim_noisy[r] = np.interp(idx_drift, idx_base, self._x_ref_prim_noisy[r])

        # 4. Scheduled sensor dropout window (mid-episode)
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

    def export_source_components(self) -> dict[str, np.ndarray]:
        """Private diagnostic export of the 4 separated disturbance components on eval grid."""
        return {
            "d_ext_airborne_eval": self._d_ext_airborne_eval.copy(),
            "d_coherence_loss_eval": self._d_coherence_loss_eval.copy(),
            "d_flank_eval": self._d_flank_eval.copy(),
            "d_interior_eval": self._d_interior_eval.copy(),
            "d_desired_eval": self._d_desired_eval.copy(),
            "d_total_eval": self._d_eval_prim.copy(),
        }


def build_physical_3d_ism_disturbance_plant(
    scene_rirs: dict[str, Any],
    mon_rirs: dict[str, np.ndarray],
    speaker: SpeakerDigitalTwinV2,
    source_audio: np.ndarray,
    spec: MonteCarloRoomSpec,
    n_samples: int,
    eval_start_sample: int,
    eff_fb_gain: float,
    band_hz: tuple[float, float] = (80.0, 250.0),
    noise_seed: int = 20261216,
    *,
    legacy_bug058_iid_mixing: bool = False,
    enable_coherence_loss: bool = True,
    enable_flanking: bool = True,
    enable_interior_disturbance: bool = True,
    desired_audio: np.ndarray | None = None,
    desired_spl_db: float = 65.0,
) -> Physical3DISMDisturbancePlant:
    """Factory constructing `Physical3DISMDisturbancePlant` with physical 3D ISM or BUG-058 toggle."""
    return Physical3DISMDisturbancePlant(
        scene_rirs=scene_rirs,
        mon_rirs=mon_rirs,
        speaker=speaker,
        source_audio=source_audio,
        spec=spec,
        n_samples=n_samples,
        eval_start_sample=eval_start_sample,
        eff_fb_gain=eff_fb_gain,
        band_hz=band_hz,
        noise_seed=noise_seed,
        legacy_bug058_iid_mixing=legacy_bug058_iid_mixing,
        enable_coherence_loss=enable_coherence_loss,
        enable_flanking=enable_flanking,
        enable_interior_disturbance=enable_interior_disturbance,
        desired_audio=desired_audio,
        desired_spl_db=desired_spl_db,
    )


def verify_3d_spatial_coherence(
    field_signals: np.ndarray,
    coords: np.ndarray,
    fs_hz: int,
    test_freq_hz: float = 150.0,
    max_pair_dist_m: float = 0.25,
    c0: float = SPEED_OF_SOUND_DEFAULT,
) -> dict[str, Any]:
    """
    Verify Helmholtz spatial coherence on adjacent sensor pairs (`r <= max_pair_dist_m`)
    against theoretical 3D diffuse `sinc(k*r) = sin(k*r) / (k*r)`.
    `BUG-058` i.i.d. random mixing yields mean correlation ~ 0.0, whereas physical 3D ISM
    propagation preserves high spatial coherence (>= 0.85..0.99).
    """
    sig = np.asarray(field_signals, dtype=np.float64)
    pts = np.asarray(coords, dtype=np.float64)
    M, N = sig.shape
    f_lo = max(20.0, 0.80 * test_freq_hz)
    f_hi = min(0.45 * fs_hz, 1.20 * test_freq_hz)
    sos = _design_modal_bandpass(fs_hz, band_hz=(f_lo, f_hi))
    sig_bp = signal.sosfilt(sos, sig, axis=1)

    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    k0 = 2.0 * np.pi * test_freq_hz / c0

    emp_corrs: list[float] = []
    theo_sincs: list[float] = []
    dists: list[float] = []
    for i in range(M):
        for j in range(i + 1, M):
            r = float(dmat[i, j])
            if 1e-4 < r <= max_pair_dist_m:
                si = sig_bp[i]
                sj = sig_bp[j]
                den = max(float(np.linalg.norm(si) * np.linalg.norm(sj)), 1e-24)
                emp = float(np.dot(si, sj) / den)
                kr = k0 * r
                sinc_kr = float(np.sin(kr) / kr)
                emp_corrs.append(emp)
                theo_sincs.append(sinc_kr)
                dists.append(r)

    if not emp_corrs:
        return {
            "n_pairs": 0,
            "mean_empirical_corr": 0.0,
            "mean_theoretical_sinc_kr": 0.0,
            "mean_abs_diff": 0.0,
            "physically_coherent": False,
        }

    mean_emp = float(np.mean(emp_corrs))
    mean_theo = float(np.mean(theo_sincs))
    return {
        "n_pairs": len(emp_corrs),
        "mean_pair_dist_m": round(float(np.mean(dists)), 4),
        "test_freq_hz": float(test_freq_hz),
        "mean_empirical_corr": round(mean_emp, 4),
        "mean_theoretical_sinc_kr": round(mean_theo, 4),
        "mean_abs_diff": round(float(abs(mean_emp - mean_theo)), 4),
        "physically_coherent": bool(mean_emp >= 0.75 * mean_theo and mean_emp >= 0.65),
    }


def evaluate_full_episode_si_bounds(
    priv_state: PrivatePlantState,
    speaker: SpeakerDigitalTwinV2,
    power_window_s: float = 0.25,
    si_tolerance: float = 1.0,
) -> dict[str, Any]:
    """
    Phase F port of full-episode `[0, N)` SI bounds checker (`eval_start_sample=0`,
    zero startup exclusion, zero 1.025x slack).
    """
    u = np.asarray(priv_state.u_volts_applied, dtype=np.float64)
    i = np.asarray(priv_state.i_coil_a, dtype=np.float64)
    x = np.asarray(priv_state.x_cone_m, dtype=np.float64)
    fs_hz = int(priv_state.fs_hz)
    n_run = max(int(priv_state.n_samples_run), 1)
    B = u.shape[0]
    tol = float(si_tolerance)

    vmax_lim = float(speaker.d.Vmax_v) * tol
    xmax_lim_mm = float(speaker.d.Xmax_m) * 1000.0 * tol
    pmax_lim = float(speaker.d.Pmax_w) * tol
    win_samples = max(1, int(round(float(power_window_s) * fs_hz)))

    max_v_pk = 0.0
    max_x_pk_mm = 0.0
    max_p_mean = float("-inf")
    max_p_win = float("-inf")

    for b in range(B):
        vb = u[b, :n_run]
        ib = i[b, :n_run]
        xb = x[b, :n_run]
        v_pk = float(np.max(np.abs(vb)))
        x_pk_mm = float(np.max(np.abs(xb))) * 1000.0
        p_inst = vb * ib
        p_mean = float(np.mean(p_inst))
        if p_inst.size >= win_samples:
            cs = np.concatenate([[0.0], np.cumsum(p_inst, dtype=np.float64)])
            p_win_pk = float(np.max((cs[win_samples:] - cs[:-win_samples]) / float(win_samples)))
        else:
            p_win_pk = p_mean

        max_v_pk = max(max_v_pk, v_pk)
        max_x_pk_mm = max(max_x_pk_mm, x_pk_mm)
        max_p_mean = max(max_p_mean, p_mean)
        max_p_win = max(max_p_win, p_win_pk)

    steady_win = priv_state.actuator_telemetry.get("steady_window")
    startup_win = priv_state.actuator_telemetry.get("startup_window")
    steady_p_ok = True
    if isinstance(steady_win, dict) and "max_p_active_w" in steady_win:
        steady_p_ok = bool(float(steady_win["max_p_active_w"]) <= pmax_lim + 1e-6)

    finite_ok = bool(np.all(np.isfinite(u)) and np.all(np.isfinite(i)) and np.all(np.isfinite(x)))
    within_si = bool(
        finite_ok
        and max_v_pk <= vmax_lim + 1e-6
        and max_x_pk_mm <= xmax_lim_mm + 1e-6
        and max_p_mean <= pmax_lim + 1e-6
        and max_p_win <= pmax_lim + 1e-6
        and steady_p_ok
    )

    return {
        "si_eval_start_sample": 0,
        "n_samples_checked": int(n_run),
        "si_tolerance": tol,
        "power_window_s": float(power_window_s),
        "all_finite": finite_ok,
        "max_v_peak_v": round(max_v_pk, 4),
        "max_rail_util_pct": round(100.0 * max_v_pk / float(speaker.d.Vmax_v), 2),
        "max_x_peak_mm": round(max_x_pk_mm, 4),
        "max_x_util_pct": round(100.0 * (max_x_pk_mm * 1e-3) / float(speaker.d.Xmax_m), 2),
        "max_p_active_w": round(max_p_mean, 4),
        "max_p_window_025s_peak_w": round(max_p_win, 4),
        "startup_window": startup_win,
        "steady_window": steady_win,
        "within_full_episode_si_bounds": within_si,
    }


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
        if row.get("noise_type") in ("hvac", "karaoke"):
            return "tonal_standing_wave_amplification"
        if (
            abs(spec.sec_path_drift_samples) > 0.6
            or spec.sec_path_gain_mismatch_pct > 8.0
            or spec.clock_drift_ppm > 35.0
        ):
            return "secondary_path_and_clock_mismatch_amp"
        return "spatial_tail_amplification_other"
    if spe > -15.0:
        return "commissioning_spe_degradation"
    if dl < 3.0 or cov6 < 20.0:
        uncorr = (
            spec.flanking_energy_ratio
            + spec.interior_disturb_ratio
            + 0.35 * max(0.0, 1.0 - spec.spatial_coherence ** 2)
        )
        if uncorr >= 0.22:
            return "high_uncorrelated_flanking_interior"
        if (
            abs(spec.sec_path_drift_samples) > 0.65
            or spec.sec_path_gain_mismatch_pct > 9.0
            or spec.clock_drift_ppm > 35.0
        ):
            return "secondary_path_and_clock_drift"
        if spec.sensor_dropout_mode != "none":
            return "sensor_dropout_recovery_loss"
        if spec.rt60_s >= 0.72:
            return "high_rt60_modal_reverberation"
        if abs(spec.driver_bl_delta_pct) > 6.5 or abs(spec.driver_re_delta_pct) > 6.5:
            return "actuator_parameter_spread"
        return "uniform_rls_low_cov6_baseline"
    return "passing_nominal"
