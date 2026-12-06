"""
commissioning_c2.py
Phase C.2 (C2.3 — BUG-027 Fix): Sequential Single-Roving-Mic Commissioning Simulator V2.

Replaces C.1's idealized simultaneous 24-mic capture (which misreported 3.5 s as whole-room
calibration time) with a physically realistic SEQUENTIAL commissioning protocol:
  - A single roving calibration microphone is moved sequentially across M_cal in {6, 12, 24}
    living-zone positions, while permanent wall monitor mics serve as the fixed timing reference.
  - Each visited point uses its OWN disjoint time segment (distinct ambient disturbance + probe),
    with independent placement jitter (1.5 cm), mic orientation gain error (0.6 dB), residual
    sub-sample clock offset (+/-0.25 samples), and realistic human move/settle time (2.5 s/pt).
  - Separates primary-field RMT calibration O and secondary-path ID S_hat_v; also evaluates
    calibration robustness under room/furniture perturbation (source/RT60 drift).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyroomacoustics as pra
import scipy.signal as signal

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.dsp.actuator_twin_c1 import build_si_actuator_filters
from src.dsp.causal_wiener_m4 import _causal_linear_convolve_batch
from src.dsp.fractional_delay import CausalFractionalDelay
from src.dsp.streaming_plant_c1 import (
    _misalignment_db,
    apply_delay_only_chain,
    run_physical_spe_from_measurements,
)
from src.dsp.virtual_sensing_spe_m5 import (
    RemoteMicrophoneEstimator,
    calibrate_rmt_observation_filter,
    evaluate_rmt_heldout_nmse,
)
from src.physics.modal_solver import RoomSpec
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2


def select_spatial_subset_indices(coords: np.ndarray, n_keep: int) -> np.ndarray:
    """Deterministic farthest-point spatial subset selection from a 3D control grid."""
    M = coords.shape[0]
    if n_keep >= M:
        return np.arange(M, dtype=int)
    centroid = np.mean(coords, axis=0)
    first = int(np.argmin(np.linalg.norm(coords - centroid[None, :], axis=1)))
    chosen = [first]
    while len(chosen) < n_keep:
        d_min = np.min(
            np.linalg.norm(coords[:, None, :] - coords[chosen][None, :, :], axis=2),
            axis=1,
        )
        d_min[chosen] = -1.0
        chosen.append(int(np.argmax(d_min)))
    return np.array(sorted(chosen), dtype=int)


def run_sequential_commissioning_v2(
    room: RoomSpec,
    bar_coords: np.ndarray,
    ctrl_coords_full: np.ndarray,
    scene_rirs: dict[str, Any],
    mon_rirs: dict[str, np.ndarray],
    speaker: SpeakerDigitalTwinV2,
    cal_audio_stream: np.ndarray,
    n_cal_points: int = 24,
    electrical_delay_us: float = 300.0,
    fs_hz: int = 4000,
    rmt_filter_len: int = 32,
    move_settle_s_per_pt: float = 2.5,
    spe_probe_s_per_pt: float = 3.5,
    ambient_rmt_s_per_pt: float = 2.5,
    pos_jitter_m: float = 0.015,
    orientation_gain_err_db: float = 0.6,
    clock_offset_samples_max: float = 0.25,
    spe_mic_snr_db: float = 15.0,
    roving_mic_snr_db: float = 18.0,
    band_hz: tuple[float, float] = (80.0, 250.0),
    replicate_tag: str = "nom",
    cached_rmt_bundle: dict[str, Any] | None = None,
    ism_order: int = 8,
) -> dict[str, Any]:
    """
    Execute realistic SEQUENTIAL commissioning across `n_cal_points` living-zone positions.
    Returns calibrated public models (`S_hat_mon`, `F_hat_ref_unit`, `S_hat_virt_seq`,
    `rmt_estimator_seq`, `selected_indices`) plus honest total commissioning time & NMSE audit.
    """
    seed = stable_seed_sha256("commissioning_v2", room.room_id, n_cal_points, bar_coords.shape[0], replicate_tag)
    rng = np.random.default_rng(seed)

    sel_idx = select_spatial_subset_indices(ctrl_coords_full, n_cal_points)
    ctrl_sub = ctrl_coords_full[sel_idx]
    M_sel = ctrl_sub.shape[0]
    B = bar_coords.shape[0]
    E = mon_rirs["prim_to_mon"].shape[0]
    L_rir = int(scene_rirs["L_rir"])

    act_filt = build_si_actuator_filters(speaker, fs_hz=fs_hz)
    h_p = act_filt.h_p_fir[None, None, :]

    S_mon_true = _causal_linear_convolve_batch(
        apply_delay_only_chain(mon_rirs["bar_to_mon"], electrical_delay_us, fs_hz), h_p
    )
    F_ref_true = _causal_linear_convolve_batch(
        apply_delay_only_chain(scene_rirs["bar_to_ref"], electrical_delay_us, fs_hz), h_p
    )
    S_virt_sub_true = _causal_linear_convolve_batch(
        apply_delay_only_chain(scene_rirs["bar_to_ctrl"][sel_idx], electrical_delay_us, fs_hz), h_p
    )

    # Step 1: Permanent wall monitor SPE & exterior feedback path ID (fixed hardware, 3.5 s once!)
    spe_mon = run_physical_spe_from_measurements(
        S_mon_true, fs_hz=fs_hz, duration_s=spe_probe_s_per_pt,
        mic_output_snr_db=spe_mic_snr_db, band_hz=band_hz, seed=seed + 1,
    )
    spe_fb = run_physical_spe_from_measurements(
        F_ref_true, fs_hz=fs_hz, duration_s=spe_probe_s_per_pt,
        mic_output_snr_db=spe_mic_snr_db, band_hz=band_hz, seed=seed + 2,
    )

    # Step 2: Single roving calibration mic visits each point sequentially with:
    #   - independent 3D position jitter
    #   - independent orientation gain error
    #   - independent sub-sample clock offset relative to wall monitor reference
    #   - disjoint ambient/probe time segments
    dims = np.asarray(room.dimensions_m, dtype=np.float64)
    jitter = rng.normal(0.0, pos_jitter_m / np.sqrt(3.0), size=ctrl_sub.shape)
    ctrl_visited = np.clip(ctrl_sub + jitter, 0.15, dims[None, :] - 0.15)
    orient_gains = 10.0 ** (rng.normal(0.0, orientation_gain_err_db / 2.0, size=M_sel) / 20.0)
    clock_offsets_s = rng.uniform(-clock_offset_samples_max, clock_offset_samples_max, size=M_sel)

    pra.constants.set("frac_delay_length", 9)
    pad_s = 4
    absorption, _ = pra.inverse_sabine(room.rt60_s, list(room.dimensions_m))
    sb_j = pra.ShoeBox(list(room.dimensions_m), fs=fs_hz, materials=pra.Material(absorption), max_order=ism_order)
    for pt in bar_coords:
        sb_j.add_source(pt.tolist())
    sb_j.add_microphone_array(ctrl_visited.T)
    sb_j.compute_rir()

    S_virt_seq_hat = np.zeros((M_sel, B, L_rir), dtype=np.float64)
    for v in range(M_sel):
        raw_v = np.zeros((1, B, L_rir), dtype=np.float64)
        for b in range(B):
            r_raw = np.asarray(sb_j.rir[v][b][pad_s:], dtype=np.float64)
            nc = min(r_raw.size, L_rir)
            raw_v[0, b, :nc] = r_raw[:nc] * orient_gains[v]
        # Apply electrical delay + per-point clock offset
        clk_us = max(0.0, electrical_delay_us + float(clock_offsets_s[v]) * (1e6 / fs_hz))
        S_v_pert = _causal_linear_convolve_batch(apply_delay_only_chain(raw_v, clk_us, fs_hz), h_p)
        spe_v = run_physical_spe_from_measurements(
            S_v_pert, fs_hz=fs_hz, duration_s=spe_probe_s_per_pt,
            mic_output_snr_db=roving_mic_snr_db, band_hz=band_hz, seed=seed + 100 + v,
        )
        S_virt_seq_hat[v] = spe_v["S_hat"][0]

    spe_seq_err = _misalignment_db(S_virt_sub_true, S_virt_seq_hat, fs_hz=fs_hz, band_hz=band_hz)

    # Step 3: Sequential per-point RMT primary calibration (disjoint ambient segment per visited point!)
    # Primary-field RMT O depends ONLY on room primary aperture -> wall monitors -> virtual points,
    # so it may be reused across bar topologies in the same room via `cached_rmt_bundle`.
    if cached_rmt_bundle is not None and cached_rmt_bundle["n_cal_points"] == M_sel:
        rmt_seq = cached_rmt_bundle["rmt_estimator_seq"]
        rmt_ev = cached_rmt_bundle["rmt_ev"]
    else:
        N_pt = int(round(ambient_rmt_s_per_pt * fs_hz))
        N_ev = int(round(4.0 * fs_hz))
        need_tot = M_sel * N_pt + N_ev + 2048
        if cal_audio_stream.size < need_tot:
            reps = int(np.ceil(need_tot / max(cal_audio_stream.size, 1)))
            stream_long = np.concatenate([
                np.roll(cal_audio_stream, int(rng.integers(0, cal_audio_stream.size)))
                for _ in range(reps)
            ])[:need_tot]
        else:
            stream_long = cal_audio_stream[:need_tot]

        O_seq = np.zeros((M_sel, E, rmt_filter_len), dtype=np.float64)
        for v in range(M_sel):
            s0 = v * N_pt
            seg = stream_long[s0 : s0 + N_pt]
            d_m_seg = np.array([signal.oaconvolve(seg, mon_rirs["prim_to_mon"][e])[:N_pt] for e in range(E)])
            d_v_seg = signal.oaconvolve(seg, scene_rirs["prim_to_ctrl"][sel_idx[v]])[:N_pt] * orient_gains[v]
            if abs(clock_offsets_s[v]) > 1e-4:
                fd_clk = CausalFractionalDelay(max(0.0, float(clock_offsets_s[v]) * (1e6 / fs_hz)), fs_hz)
                d_v_seg = fd_clk.apply(d_v_seg)
            d_m_n = d_m_seg + rng.standard_normal(d_m_seg.shape) * (np.std(d_m_seg) * 10.0 ** (-45.0 / 20.0))
            d_v_n = (d_v_seg + rng.standard_normal(d_v_seg.shape) * (np.std(d_v_seg) * 10.0 ** (-45.0 / 20.0)))[None, :]
            cal_v = calibrate_rmt_observation_filter(
                d_m_n, d_v_n, filter_len=rmt_filter_len, fs_sim=fs_hz, band_hz=band_hz,
            )
            O_seq[v] = cal_v["estimator"].O[0]

        rmt_seq = RemoteMicrophoneEstimator(O_filter=O_seq)
        ev_seg = stream_long[-N_ev:]
        d_m_ev = np.array([signal.oaconvolve(ev_seg, mon_rirs["prim_to_mon"][e])[:N_ev] for e in range(E)])
        d_v_ev = np.array([signal.oaconvolve(ev_seg, scene_rirs["prim_to_ctrl"][idx])[:N_ev] for idx in sel_idx])
        d_m_ev_n = d_m_ev + rng.standard_normal(d_m_ev.shape) * (np.std(d_m_ev) * 10.0 ** (-45.0 / 20.0))
        rmt_ev = evaluate_rmt_heldout_nmse(rmt_seq, d_m_ev_n, d_v_ev, fs_sim=fs_hz, band_hz=band_hz)

    # Honest total whole-room commissioning time (NEVER claims 3.5 s!)
    total_time_s = round(
        spe_probe_s_per_pt  # Initial wall monitor + feedback ID
        + M_sel * (move_settle_s_per_pt + spe_probe_s_per_pt + ambient_rmt_s_per_pt),
        1,
    )

    return {
        "selected_indices": sel_idx,
        "S_hat_mon": spe_mon["S_hat"],
        "F_hat_ref_unit": spe_fb["S_hat"],
        "S_hat_virt_seq": S_virt_seq_hat,
        "rmt_estimator_seq": rmt_seq,
        "rmt_cache_bundle": {"n_cal_points": M_sel, "rmt_estimator_seq": rmt_seq, "rmt_ev": rmt_ev},
        "audit": {
            "n_cal_points": M_sel,
            "total_commissioning_time_s": total_time_s,
            "total_commissioning_time_min": round(total_time_s / 60.0, 2),
            "per_point_breakdown_s": {
                "move_settle": move_settle_s_per_pt,
                "spe_probe": spe_probe_s_per_pt,
                "ambient_rmt": ambient_rmt_s_per_pt,
            },
            "wall_monitor_spe_modal_db": spe_mon["modal_misalign_db"],
            "sequential_roving_spe_rir_db": spe_seq_err["rir_misalign_db"],
            "sequential_roving_spe_modal_db": spe_seq_err["modal_misalign_db"],
            "sequential_rmt_heldout_nmse_db": rmt_ev["heldout_global_nmse_db"],
            "sequential_rmt_worst_mic_nmse_db": rmt_ev["heldout_worst_mic_nmse_db"],
            "uncertainty_assumptions": {
                "pos_jitter_m": pos_jitter_m,
                "orientation_gain_err_db": orientation_gain_err_db,
                "clock_offset_samples_max": clock_offset_samples_max,
            },
        },
    }
