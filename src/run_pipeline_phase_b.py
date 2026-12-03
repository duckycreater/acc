"""
run_pipeline_phase_b.py
Master Phase B (RT-01..RT-04 + M3 Topology Optimization + M4 Causal Optimal Control)
Orchestrator for AAS-Bar Acoustic Research V4.1.

Deliverables written strictly to `results/v4.1/phase_b/`:
  01. audit_phase_a.md + unit_power_audit.json
  02. topology_pareto.csv + controllability_analysis.json + observability_analysis.json
      + shortlisted_topologies.json
  03. causal_limits.json + latency_sweep.csv
  04. per_room_results.csv + spatial_maps/
  05. acceptance_verdict.json + phase_b_report.md

Enforces Phase B Acceptance Gates B0-B5 strictly from computed evidence:
  - B0 Integrity (unit/Parseval audit, prefix invariance, no NaN/Inf, zero leakage)
  - B1 Physics (multi-path complex L1/L2 response, RIR truncation, SPL actuator scaling)
  - B2 Causal Performance (global >=3 dB, cov3 >=60%, cov6 >=20%, P05 amp <=1 dB)
  - B3 Oracle Retention (eta = (1-10^(-dL_B/10))/(1-10^(-dL_A/10)), screening target >=60%)
  - B4 Robustness (realistic ref noise, acoustic feedback, plant mismatch, channel dropout)
  - B5 Product Scope (4B gated separately from 6B/8B; M5-M8 marked NOT VERIFIED)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dsp.causal_wiener_m4 import (
    CausalMultichannelFIR,
    compute_ism_scene_rirs,
    evaluate_causal_wiener_scenario,
)
from src.dsp.fractional_delay import CausalFractionalDelay
from src.evaluation.gates import (
    compute_overall_verdict,
    evaluate_boolean_gate,
    evaluate_max_threshold_gate,
    evaluate_min_threshold_gate,
)
from src.evaluation.reproducibility import (
    DATA_DIR,
    RESULTS_V41_DIR,
    collect_run_manifest,
    load_yaml_config,
    save_json,
)
from src.evaluation.unit_power_audit import run_rt01_full_audit
from src.optimization.spatial_grids import build_spatial_point_sets
from src.optimization.topology_optimizer_m3 import (
    generate_m3_topology_positions,
    generate_reference_mic_positions,
    run_m3_topology_optimization,
)
from src.physics.modal_solver import RoomSpec, room_spec_from_config
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml

PHASE_B_DIR = RESULTS_V41_DIR / "phase_b"


def _load_all_phase_b_rooms() -> tuple[dict[str, RoomSpec], dict[str, list[str]]]:
    r10_cfg = load_yaml_config("configs/rooms/benchmark_10_rooms.yaml")
    pb_r_cfg = load_yaml_config("configs/rooms/phase_b_rooms.yaml")
    rooms: dict[str, RoomSpec] = {}
    for rid, entry in r10_cfg["rooms"].items():
        rooms[rid] = room_spec_from_config(rid, entry)
    for rid, entry in pb_r_cfg["final_test_rooms"].items():
        rooms[rid] = room_spec_from_config(rid, entry)
    splits = {k: list(v) for k, v in pb_r_cfg["splits"].items()}
    return rooms, splits


def _load_decimated_audio(wav_path: Path, fs_target: int) -> np.ndarray:
    """Strictly causal anti-alias decimation of 48 kHz input WAV to control rate `fs_target`."""
    x, fs_in = sf.read(str(wav_path))
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if fs_in == fs_target:
        return x
    if fs_in % fs_target != 0:
        raise ValueError(f"Non-integer decimation ratio {fs_in} -> {fs_target}")
    q = fs_in // fs_target
    # Strictly causal IIR anti-alias lowpass + decimation (zero_phase=False!)
    sos_aa = signal.butter(6, 0.85 / q, btype="low", output="sos")
    x_filt = signal.sosfilt(sos_aa, x)
    return x_filt[::q].copy()


def _verify_runtime_prefix_invariance() -> bool:
    """Runtime B0 causal integrity self-check: prefix invariance on CausalMultichannelFIR + Thiran delay."""
    rng = np.random.default_rng(42)
    W = rng.standard_normal((4, 2, 32)) * 0.1
    fir = CausalMultichannelFIR(W)
    fd = CausalFractionalDelay(12.0, fs=4000)

    N, n0 = 400, 200
    x1 = rng.standard_normal((2, N))
    x2 = x1.copy()
    x2[:, n0 + 1 :] = rng.standard_normal((2, N - n0 - 1)) * 50.0  # wild future perturbation

    u1 = fir.process(x1)
    u2 = fir.process(x2)
    d1 = fd.apply(u1[0])
    d2 = fd.apply(u2[0])

    ok_fir = bool(np.allclose(u1[:, : n0 + 1], u2[:, : n0 + 1], atol=1e-12, rtol=1e-12))
    ok_fd = bool(np.allclose(d1[: n0 + 1], d2[: n0 + 1], atol=1e-12, rtol=1e-12))
    return ok_fir and ok_fd


def _plot_phase_b_visuals(
    latency_rows: list[dict[str, Any]],
    per_room_rows: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    """Plot M4 latency sweep (DeltaL_B & retention eta vs loop delay) and Tier-A vs Tier-B per topology."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Latency sweep plot (12 us .. 10 ms)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    topos_lat = sorted(set((r["topology"], r["n_bars"]) for r in latency_rows))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for idx, (tp, nb) in enumerate(topos_lat):
        sub = sorted(
            [r for r in latency_rows if r["topology"] == tp and r["n_bars"] == nb],
            key=lambda r: r["dsp_loop_delay_us"],
        )
        xs = [r["dsp_loop_delay_us"] for r in sub]
        ys_dl = [r["tier_b_global_dl_db"] for r in sub]
        ys_eta = [r["oracle_retention_pct"] if r["oracle_retention_pct"] is not None else np.nan for r in sub]
        col = colors[idx % len(colors)]
        ax1.semilogx(xs, ys_dl, "-o", color=col, linewidth=2, label=f"{tp} ({nb}B)")
        ax2.semilogx(xs, ys_eta, "-s", color=col, linewidth=2, label=f"{tp} ({nb}B)")

    ax1.axhline(3.0, color="gray", linestyle="--", linewidth=1, label="B2 Target (3.0 dB)")
    ax1.set_xlabel("Simulated DSP Loop Delay (µs) [+250 µs ADC/DAC/AA]")
    ax1.set_ylabel("Tier-B Causal Global ΔL (80–250 Hz, dB)")
    ax1.set_title("M4 Causal Attenuation vs Loop Latency (R03, Traffic)", fontweight="bold")
    ax1.grid(True, which="both", alpha=0.35)
    ax1.legend(fontsize=8)

    ax2.axhline(60.0, color="gray", linestyle="--", linewidth=1, label="B3 Screening Target (60%)")
    ax2.set_xlabel("Simulated DSP Loop Delay (µs)")
    ax2.set_ylabel("Oracle Retention η (%)")
    ax2.set_title("M4 Oracle Retention η vs Loop Latency", fontweight="bold")
    ax2.grid(True, which="both", alpha=0.35)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(str(out_dir / "v41_m4_latency_sweep.png"), dpi=210)
    plt.close(fig)

    # 2. Tier-A vs Tier-B bar chart across shortlisted topologies on VAL vs FINAL_TEST
    fig2, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 4.8))
    configs = sorted(set((r["topology"], r["n_bars"]) for r in per_room_rows if r["source"] == "traffic"))
    labels = [f"{tp.replace('_array', '').replace('_frame_asym', '_asym')}\n({nb}B)" for tp, nb in configs]
    x = np.arange(len(configs))
    w = 0.26

    for split_name, ax, title in [
        ("val", ax_a, "VAL Rooms (R07–R10): Tier A vs Tier B (Traffic)"),
        ("final_test", ax_b, "UNSEEN FINAL_TEST Rooms (T01–T04): Tier A vs Tier B"),
    ]:
        a_means, b_clean, b_real = [], [], []
        for tp, nb in configs:
            sub = [
                r for r in per_room_rows
                if r["split"] == split_name and r["topology"] == tp and r["n_bars"] == nb and r["source"] == "traffic"
            ]
            a_means.append(float(np.mean([r["tier_a_ism_dl_db"] for r in sub])) if sub else 0.0)
            b_clean.append(float(np.mean([r["tier_b_clean_dl_db"] for r in sub])) if sub else 0.0)
            b_real.append(float(np.mean([r["tier_b_realistic_dl_db"] for r in sub])) if sub else 0.0)
        ax.bar(x - w, a_means, width=w, color="#1f77b4", label="Tier-A ISM Noncausal Oracle")
        ax.bar(x, b_clean, width=w, color="#2ca02c", label="Tier-B Causal (Clean Ref)")
        ax.bar(x + w, b_real, width=w, color="#ff7f0e", label="Tier-B Causal (SNR40 + Feedback)")
        ax.axhline(3.0, color="red", linestyle="--", linewidth=1, label="B2 Target (3 dB)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel("Global Energy ΔL (80–250 Hz, dB)")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, alpha=0.35)
        ax.legend(fontsize=8)

    fig2.tight_layout()
    fig2.savefig(str(out_dir / "v41_m4_tier_a_vs_tier_b_splits.png"), dpi=210)
    plt.close(fig2)


def _run_m4_causal_benchmark(
    rooms: dict[str, RoomSpec],
    splits: dict[str, list[str]],
    shortlist_payload: dict[str, Any],
    pb_cfg: dict[str, Any],
    quick: bool = False,
) -> dict[str, Any]:
    """Run M4 Causal Optimal Multichannel Wiener FIR across shortlisted topologies, rooms, latencies & stress."""
    print("\n" + "=" * 85)
    print("M4: TIER-B CAUSAL MULTICHANNEL WIENER FIR, LATENCY SWEEP & STRESS BENCHMARK")
    print("=" * 85)

    m4 = pb_cfg["m4_causal_controller"]
    fs_sim = int(m4["fs_sim_hz"])
    ism_order = int(m4["ism_max_order"]) if not quick else 6
    rir_len_s = float(m4["rir_len_s"])
    n_train = int(float(m4["train_duration_s"]) * fs_sim)
    n_eval = int(float(m4["eval_duration_s"]) * fs_sim)
    default_fir = int(m4["default_fir_taps"])
    lam_grid = [float(x) for x in m4["reg_lambda_grid"]]
    default_lat = float(m4["default_latency_us"])
    adc_aa_us = float(m4["adc_dac_antialias_us"])
    ref_snr = float(m4["ref_sensor_snr_db"])
    fb_gain = float(m4["acoustic_feedback_residual_gain"])
    band_modal = tuple(float(x) for x in pb_cfg["frequency_bands_hz"]["modal"])

    grid_spec = {
        "wall_margin_m": 0.35,
        "control_grid_xy": m4["n_ctrl_grid_xy"],
        "control_heights_m": m4["ctrl_heights_m"],
        "validation_grid_xy": m4["n_eval_grid_xy"],
        "validation_heights_m": m4["eval_heights_m"],
        "stress_grid_xy": [17, 15],
        "stress_heights_m": [0.85, 1.15, 1.45, 1.75],
    }

    drv = load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10)
    spk = SpeakerDigitalTwinV2(drv)

    # Decimate input WAV datasets cleanly with strictly causal anti-alias filter
    audio_map = {
        "traffic": _load_decimated_audio(DATA_DIR / "input" / "traffic_urban_noise_48k.wav", fs_sim),
        "karaoke": _load_decimated_audio(DATA_DIR / "input" / "karaoke_neighbor_48k.wav", fs_sim),
        "construction": _load_decimated_audio(DATA_DIR / "input" / "construction_site_48k.wav", fs_sim),
        "rain": _load_decimated_audio(DATA_DIR / "input" / "nature_rain_stream_48k.wav", fs_sim),
    }

    shortlist_cfgs = [(item["topology"], int(item["n_bars"])) for item in shortlist_payload["shortlist"]]
    room_split_map = {rid: sp for sp, rids in splits.items() for rid in rids}

    # --- 4.1 Latency Sweep on R03 (12, 100, 500 us; 1, 2, 5, 10 ms) + FIR length sweep ---
    r03 = rooms["R03"]
    r03_grids = build_spatial_point_sets(r03, grid_spec)
    r03_refs = generate_reference_mic_positions(r03, n_refs=2)

    latency_rows: list[dict[str, Any]] = []
    fir_sweep_rows: list[dict[str, Any]] = []
    latencies_us = [float(x) for x in m4["latencies_us"]]
    lat_cfgs = [("boundary_array", 4), ("hybrid", 4), ("boundary_array", 6), ("boundary_array", 8)]

    r03_scene_cache: dict[tuple[str, int], dict[str, Any]] = {}
    r03_prim_cache: dict[str, np.ndarray] | None = None
    for tp, nb in shortlist_cfgs:
        bars = generate_m3_topology_positions(r03, tp, nb)
        sc_obj = compute_ism_scene_rirs(
            r03, bars, r03_refs, r03_grids.control_coords, r03_grids.validation_coords,
            fs_sim=fs_sim, max_order=ism_order, rir_len_s=rir_len_s, distributed_aperture=True,
            cached_primary=r03_prim_cache,
        )
        if r03_prim_cache is None:
            r03_prim_cache = {
                "prim_to_ref": sc_obj["prim_to_ref"],
                "prim_to_ctrl": sc_obj["prim_to_ctrl"],
                "prim_to_eval": sc_obj["prim_to_eval"],
            }
        r03_scene_cache[(tp, nb)] = sc_obj

    print("  [M4] Running latency sweep (12 us .. 10 ms) & FIR length sweep on R03...")
    for tp, nb in lat_cfgs:
        t_lt = time.time()
        scene = r03_scene_cache[(tp, nb)]
        for lat_us in latencies_us:
            ev = evaluate_causal_wiener_scenario(
                scene, spk, audio_map["traffic"], n_train, n_eval,
                fir_len=default_fir, dsp_loop_delay_us=lat_us, adc_dac_antialias_us=adc_aa_us,
                reg_lambda_grid=lam_grid, band_hz=band_modal,  # type: ignore[arg-type]
                ref_snr_db=ref_snr, acoustic_feedback_residual_gain=fb_gain,
            )
            mb = ev["tier_b_metrics"]
            ma = ev["tier_a_ism_metrics"]
            latency_rows.append({
                "room_id": "R03",
                "topology": tp,
                "n_bars": nb,
                "dsp_loop_delay_us": lat_us,
                "adc_dac_aa_us": adc_aa_us,
                "total_elec_delay_us": lat_us + adc_aa_us,
                "speaker_gd_100hz_ms": ev["latency_budget"]["speaker_group_delay_100hz_ms"],
                "tier_a_ism_dl_db": round(float(ma["global_energy_atten_db"]), 3),
                "tier_b_global_dl_db": round(float(mb["global_energy_atten_db"]), 3),
                "oracle_retention_pct": ev["oracle_retention_pct"],
                "cov_3db_pct": round(float(mb["coverage_ge_3db_pct"]), 2),
                "cov_6db_pct": round(float(mb["coverage_ge_6db_pct"]), 2),
                "p05_signed_db": round(float(mb["p05_db"]), 3),
                "worst_5pct_amp_db": round(float(mb["worst_tail_5pct_amp_db"]), 3),
                "total_power_w": ev["effort"]["total_power_w"],
                "max_x_mm": ev["effort"]["max_bar_x_peak_mm"],
            })
        print(f"    -> Latency sweep {tp} ({nb}B) done in {time.time()-t_lt:.1f}s")

    # FIR length sweep on R03 (6B Boundary)
    scene_6b = r03_scene_cache[("boundary_array", 6)]
    for fir_l in [int(x) for x in m4["fir_lengths_taps"]]:
        ev_f = evaluate_causal_wiener_scenario(
            scene_6b, spk, audio_map["traffic"], n_train, n_eval,
            fir_len=fir_l, dsp_loop_delay_us=default_lat, adc_dac_antialias_us=adc_aa_us,
            reg_lambda_grid=lam_grid, band_hz=band_modal,  # type: ignore[arg-type]
            ref_snr_db=ref_snr, acoustic_feedback_residual_gain=fb_gain,
        )
        fir_sweep_rows.append({
            "topology": "boundary_array",
            "n_bars": 6,
            "fir_taps_at_4khz": fir_l,
            "fir_duration_ms": round(fir_l / fs_sim * 1000.0, 2),
            "tier_b_global_dl_db": round(float(ev_f["tier_b_metrics"]["global_energy_atten_db"]), 3),
            "oracle_retention_pct": ev_f["oracle_retention_pct"],
            "best_lambda_rel": ev_f["fit_info"]["best_lambda_rel"],
        })

    # --- 4.2 Full Multi-Room & Multi-Source Causal Evaluation (DEV, VAL, and UNSEEN FINAL_TEST) ---
    per_room_rows: list[dict[str, Any]] = []
    # Run traffic on all 14 rooms (DEV+VAL+FINAL_TEST), and all 4 noise sources on R03, R07 (VAL), T01 (FINAL_TEST)
    multi_src_rooms = {"R03", "R07", "T01"}

    for rid, room in rooms.items():
        t_r = time.time()
        sp_label = room_split_map[rid]
        grids = build_spatial_point_sets(room, grid_spec)
        refs = generate_reference_mic_positions(room, n_refs=2)
        src_list = ["traffic", "karaoke", "construction", "rain"] if (rid in multi_src_rooms and not quick) else ["traffic"]

        room_prim_cache: dict[str, np.ndarray] | None = None
        for tp, nb in shortlist_cfgs:
            if rid == "R03":
                scene = r03_scene_cache[(tp, nb)]
            else:
                bars = generate_m3_topology_positions(room, tp, nb)
                scene = compute_ism_scene_rirs(
                    room, bars, refs, grids.control_coords, grids.validation_coords,
                    fs_sim=fs_sim, max_order=ism_order, rir_len_s=rir_len_s, distributed_aperture=True,
                    cached_primary=room_prim_cache,
                )
                if room_prim_cache is None:
                    room_prim_cache = {
                        "prim_to_ref": scene["prim_to_ref"],
                        "prim_to_ctrl": scene["prim_to_ctrl"],
                        "prim_to_eval": scene["prim_to_eval"],
                    }

            for src_name in src_list:
                # (a) Fit on realistic noisy ref, then compare clean-eval (no noise/fb) vs realistic-eval (SNR40+fb)
                ev_real = evaluate_causal_wiener_scenario(
                    scene, spk, audio_map[src_name], n_train, n_eval,
                    fir_len=default_fir, dsp_loop_delay_us=default_lat, adc_dac_antialias_us=adc_aa_us,
                    reg_lambda_grid=lam_grid, band_hz=band_modal,  # type: ignore[arg-type]
                    ref_snr_db=ref_snr, acoustic_feedback_residual_gain=fb_gain,
                )
                ev_clean = evaluate_causal_wiener_scenario(
                    scene, spk, audio_map[src_name], n_train, n_eval,
                    fir_len=default_fir, dsp_loop_delay_us=default_lat, adc_dac_antialias_us=adc_aa_us,
                    reg_lambda_grid=lam_grid, band_hz=band_modal,  # type: ignore[arg-type]
                    ref_snr_db=None, acoustic_feedback_residual_gain=0.0,
                    precomputed_W=ev_real["W"],
                )

                ma = ev_real["tier_a_ism_metrics"]
                mb_c = ev_clean["tier_b_metrics"]
                mb_r = ev_real["tier_b_metrics"]
                per_room_rows.append({
                    "room_id": rid,
                    "room_name": room.name,
                    "split": sp_label,
                    "topology": tp,
                    "n_bars": nb,
                    "source": src_name,
                    "driver_id": drv.driver_id,
                    "dsp_loop_delay_us": default_lat,
                    "tier_a_ism_dl_db": round(float(ma["global_energy_atten_db"]), 3),
                    "tier_b_clean_dl_db": round(float(mb_c["global_energy_atten_db"]), 3),
                    "tier_b_realistic_dl_db": round(float(mb_r["global_energy_atten_db"]), 3),
                    "eta_clean_pct": ev_clean["oracle_retention_pct"],
                    "eta_realistic_pct": ev_real["oracle_retention_pct"],
                    "cov_3db_pct": round(float(mb_r["coverage_ge_3db_pct"]), 2),
                    "cov_6db_pct": round(float(mb_r["coverage_ge_6db_pct"]), 2),
                    "median_db": round(float(mb_r["median_db"]), 3),
                    "p05_signed_db": round(float(mb_r["p05_db"]), 3),
                    "worst_point_db": round(float(mb_r["min_point_db"]), 3),
                    "worst_5pct_tail_mean_db": round(float(mb_r["worst_5pct_tail_mean_db"]), 3),
                    "worst_5pct_amp_db": round(float(mb_r["worst_tail_5pct_amp_db"]), 3),
                    "peak_mode_db": round(float(mb_r["peak_mode_atten_db"] or 0.0), 3),
                    "peak_mode_freq_hz": mb_r["peak_mode_freq_hz"],
                    "total_power_w": ev_real["effort"]["total_power_w"],
                    "max_bar_x_peak_mm": ev_real["effort"]["max_bar_x_peak_mm"],
                    "xmax_util_pct": ev_real["effort"]["xmax_util_pct"],
                    "best_lambda_rel": ev_real["fit_info"]["best_lambda_rel"],
                })
        print(f"  [M4] Room {rid} ({sp_label:<10}): evaluated {len(shortlist_cfgs)} shortlisted topos x {len(src_list)} sources in {time.time()-t_r:.1f}s")

    # --- 4.3 Mandatory Robustness Stress Tests (Gate B4) on R03 for 4B Hybrid, 4B Boundary, 6B Boundary, 8B Boundary ---
    print("  [M4] Running Gate B4 robustness stress tests (plant mismatch, channel dropout, strong feedback)...")
    stress_results: dict[str, Any] = {}
    for tp, nb in lat_cfgs:
        key = f"{tp}_{nb}bars"
        scene = r03_scene_cache[(tp, nb)]
        # Fit nominal realistic controller once, then evaluate under perturbed plant / dropout / higher feedback
        nom = evaluate_causal_wiener_scenario(
            scene, spk, audio_map["traffic"], n_train, n_eval,
            fir_len=default_fir, dsp_loop_delay_us=default_lat, adc_dac_antialias_us=adc_aa_us,
            reg_lambda_grid=lam_grid, band_hz=band_modal,  # type: ignore[arg-type]
            ref_snr_db=ref_snr, acoustic_feedback_residual_gain=fb_gain,
        )
        W_nom = nom["W"]

        st_mismatch = evaluate_causal_wiener_scenario(
            scene, spk, audio_map["traffic"], n_train, n_eval,
            fir_len=default_fir, dsp_loop_delay_us=default_lat, adc_dac_antialias_us=adc_aa_us,
            band_hz=band_modal, ref_snr_db=ref_snr, acoustic_feedback_residual_gain=fb_gain,  # type: ignore[arg-type]
            plant_mismatch_seed=999, precomputed_W=W_nom,
        )
        st_dropout = evaluate_causal_wiener_scenario(
            scene, spk, audio_map["traffic"], n_train, n_eval,
            fir_len=default_fir, dsp_loop_delay_us=default_lat, adc_dac_antialias_us=adc_aa_us,
            band_hz=band_modal, ref_snr_db=ref_snr, acoustic_feedback_residual_gain=fb_gain,  # type: ignore[arg-type]
            dropout_bar_idx=0, precomputed_W=W_nom,
        )
        st_high_fb = evaluate_causal_wiener_scenario(
            scene, spk, audio_map["traffic"], n_train, n_eval,
            fir_len=default_fir, dsp_loop_delay_us=default_lat, adc_dac_antialias_us=adc_aa_us,
            band_hz=band_modal, ref_snr_db=30.0, acoustic_feedback_residual_gain=0.15,  # type: ignore[arg-type]
            precomputed_W=W_nom,
        )
        stress_results[key] = {
            "nominal_dl_db": round(float(nom["tier_b_metrics"]["global_energy_atten_db"]), 3),
            "plant_mismatch_pm2db_pm500us": {
                "global_dl_db": round(float(st_mismatch["tier_b_metrics"]["global_energy_atten_db"]), 3),
                "worst_5pct_amp_db": round(float(st_mismatch["tier_b_metrics"]["worst_tail_5pct_amp_db"]), 3),
                "finite_stable": st_mismatch["tier_b_metrics"]["status"] == "VALID",
            },
            "bar0_channel_dropout": {
                "global_dl_db": round(float(st_dropout["tier_b_metrics"]["global_energy_atten_db"]), 3),
                "worst_5pct_amp_db": round(float(st_dropout["tier_b_metrics"]["worst_tail_5pct_amp_db"]), 3),
                "finite_stable": st_dropout["tier_b_metrics"]["status"] == "VALID",
            },
            "high_feedback_snr30db": {
                "global_dl_db": round(float(st_high_fb["tier_b_metrics"]["global_energy_atten_db"]), 3),
                "worst_5pct_amp_db": round(float(st_high_fb["tier_b_metrics"]["worst_tail_5pct_amp_db"]), 3),
                "finite_stable": st_high_fb["tier_b_metrics"]["status"] == "VALID",
            },
        }

    # Aggregate strictly by split (DEV, VAL, FINAL_TEST) per shortlisted topology (traffic primary)
    split_summary: dict[str, dict[str, Any]] = {}
    for tp, nb in shortlist_cfgs:
        key = f"{tp}_{nb}bars"
        split_summary[key] = {"topology": tp, "n_bars": nb}
        for sp_name in ("dev", "val", "final_test"):
            sub = [
                r for r in per_room_rows
                if r["split"] == sp_name and r["topology"] == tp and r["n_bars"] == nb and r["source"] == "traffic"
            ]
            etas = [r["eta_realistic_pct"] for r in sub if r["eta_realistic_pct"] is not None]
            split_summary[key][sp_name] = {
                "n_rooms": len(sub),
                "tier_a_ism_mean_db": round(float(np.mean([r["tier_a_ism_dl_db"] for r in sub])), 3),
                "tier_b_clean_mean_db": round(float(np.mean([r["tier_b_clean_dl_db"] for r in sub])), 3),
                "tier_b_realistic_mean_db": round(float(np.mean([r["tier_b_realistic_dl_db"] for r in sub])), 3),
                "tier_b_realistic_min_db": round(float(np.min([r["tier_b_realistic_dl_db"] for r in sub])), 3),
                "eta_realistic_mean_pct": round(float(np.mean(etas)), 2) if etas else None,
                "cov_3db_mean_pct": round(float(np.mean([r["cov_3db_pct"] for r in sub])), 2),
                "cov_6db_mean_pct": round(float(np.mean([r["cov_6db_pct"] for r in sub])), 2),
                "p05_signed_mean_db": round(float(np.mean([r["p05_signed_db"] for r in sub])), 3),
                "worst_5pct_amp_mean_db": round(float(np.mean([r["worst_5pct_amp_db"] for r in sub])), 3),
                "total_power_mean_w": round(float(np.mean([r["total_power_w"] for r in sub])), 4),
            }

    # Save CSVs & JSON
    PHASE_B_DIR.mkdir(parents=True, exist_ok=True)
    with (PHASE_B_DIR / "latency_sweep.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(latency_rows[0].keys()))
        w.writeheader()
        w.writerows(latency_rows)

    with (PHASE_B_DIR / "per_room_results.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_room_rows[0].keys()))
        w.writeheader()
        w.writerows(per_room_rows)

    _plot_phase_b_visuals(latency_rows, per_room_rows, PHASE_B_DIR / "spatial_maps")

    causal_payload = {
        "schema_version": "4.1.1",
        "milestone": "M4_causal_limits",
        "driver_id": drv.driver_id,
        "enclosure_volume_l": 1.10,
        "fs_sim_hz": fs_sim,
        "ism_max_order": ism_order,
        "rir_len_s": rir_len_s,
        "default_fir_taps": default_fir,
        "default_dsp_loop_delay_us": default_lat,
        "adc_dac_antialias_us": adc_aa_us,
        "ref_sensor_snr_db": ref_snr,
        "acoustic_feedback_residual_gain": fb_gain,
        "fir_length_sweep_r03_6b": fir_sweep_rows,
        "split_summary_traffic": split_summary,
        "stress_tests_r03": stress_results,
    }
    save_json(causal_payload, PHASE_B_DIR / "causal_limits.json")
    return causal_payload


def _evaluate_phase_b_gates(
    rt01_res: dict[str, Any],
    causal_res: dict[str, Any],
    pb_cfg: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate Phase B Acceptance Gates B0-B5 strictly from measured evidence (zero hardcoding!)."""
    g_cfg = pb_cfg["phase_b_gates"]
    b2_req = g_cfg["B2_causal_performance"]
    b3_req = g_cfg["B3_oracle_retention"]
    b4_min_dl = float(g_cfg["B4_robustness"]["max_allowed_divergence_db"])

    prefix_ok = _verify_runtime_prefix_invariance()
    parseval_ok = rt01_res["parseval_si_verification"]["status"] == "PASS"
    complex_r = rt01_res["multipath_complex_and_rir_audit"]["mean_log_mag_r"]

    # Priority candidate: 6B Boundary evaluated strictly on UNSEEN FINAL_TEST rooms (T01-T04)!
    s6_ft = causal_res["split_summary_traffic"]["boundary_array_6bars"]["final_test"]
    # Separate Product-Scope 4B Gate (Gate B5): best of 4B Boundary / 4B Hybrid selected on DEV, evaluated on FINAL_TEST!
    b4_dev_b = causal_res["split_summary_traffic"]["boundary_array_4bars"]["dev"]["tier_b_realistic_mean_db"]
    b4_dev_h = causal_res["split_summary_traffic"]["hybrid_4bars"]["dev"]["tier_b_realistic_mean_db"]
    best_4b_key = "boundary_array_4bars" if b4_dev_b >= b4_dev_h else "hybrid_4bars"
    s4_ft = causal_res["split_summary_traffic"][best_4b_key]["final_test"]

    # Robustness stress check on 6B Boundary
    st6 = causal_res["stress_tests_r03"]["boundary_array_6bars"]
    stress_vals = [
        st6["plant_mismatch_pm2db_pm500us"]["global_dl_db"],
        st6["bar0_channel_dropout"]["global_dl_db"],
        st6["high_feedback_snr30db"]["global_dl_db"],
    ]
    stress_finite = all([
        st6["plant_mismatch_pm2db_pm500us"]["finite_stable"],
        st6["bar0_channel_dropout"]["finite_stable"],
        st6["high_feedback_snr30db"]["finite_stable"],
    ])
    worst_stress_dl = min(stress_vals) if stress_finite else float("nan")

    gates = [
        # B0 — Integrity
        evaluate_boolean_gate(
            "B0_PARSEVAL_SI_UNIT_AUDIT",
            "B0: SI chain & time-vs-freq Parseval audit (<1e-10 relative error)",
            parseval_ok,
            "results/v4.1/phase_b/unit_power_audit.json::parseval_si_verification",
            mandatory=True,
        ),
        evaluate_boolean_gate(
            "B0_PREFIX_INVARIANCE_CAUSALITY",
            "B0: Causal FIR & Thiran Fractional Delay Prefix Invariance (zero future leakage)",
            prefix_ok,
            "runtime_prefix_invariance_check + tests/unit/test_phase_b_m3_m4.py",
            mandatory=True,
        ),
        # B1 — Physics
        evaluate_min_threshold_gate(
            "B1_MULTIPATH_L1_L2_ALIGNMENT",
            "B1: Multi-Path L1 Modal vs L2 ISM Mean Log-Mag Correlation (4 paths, R03)",
            complex_r,
            0.70,
            "Pearson r",
            "results/v4.1/phase_b/unit_power_audit.json::multipath_complex_and_rir_audit",
            mandatory=True,
        ),
        # B2 — Causal Performance on UNSEEN FINAL_TEST (T01-T04), Priority 6B Boundary, Realistic Ref
        evaluate_min_threshold_gate(
            "B2_CAUSAL_6B_FINALTEST_GLOBAL_DL",
            "B2 [6B Boundary | dayton_nd91_4 | FINAL_TEST T01-T04 | Traffic | SNR40+FB]: Global 80-250 Hz ΔL",
            s6_ft["tier_b_realistic_mean_db"],
            b2_req["global_modal_80_250_min_db"],
            "dB",
            "results/v4.1/phase_b/causal_limits.json::split_summary_traffic.boundary_array_6bars.final_test",
            mandatory=True,
        ),
        evaluate_min_threshold_gate(
            "B2_CAUSAL_6B_FINALTEST_COV3",
            "B2 [6B Boundary | FINAL_TEST T01-T04]: Spatial Coverage >= 3 dB",
            s6_ft["cov_3db_mean_pct"],
            b2_req["coverage_ge_3db_min_pct"],
            "%",
            "results/v4.1/phase_b/causal_limits.json::split_summary_traffic.boundary_array_6bars.final_test",
            mandatory=True,
        ),
        evaluate_min_threshold_gate(
            "B2_CAUSAL_6B_FINALTEST_COV6",
            "B2 [6B Boundary | FINAL_TEST T01-T04]: Spatial Coverage >= 6 dB",
            s6_ft["cov_6db_mean_pct"],
            b2_req["coverage_ge_6db_min_pct"],
            "%",
            "results/v4.1/phase_b/causal_limits.json::split_summary_traffic.boundary_array_6bars.final_test",
            mandatory=True,
        ),
        evaluate_max_threshold_gate(
            "B2_CAUSAL_6B_FINALTEST_P05_AMP",
            "B2 [6B Boundary | FINAL_TEST T01-T04]: Worst-5% Tail Amplification (P05)",
            s6_ft["worst_5pct_amp_mean_db"],
            b2_req["p05_amp_max_db"],
            "dB",
            "results/v4.1/phase_b/causal_limits.json::split_summary_traffic.boundary_array_6bars.final_test",
            mandatory=True,
        ),
        # B3 — Oracle Retention (screening target >= 60%, advisory / does not replace B2)
        evaluate_min_threshold_gate(
            "B3_ORACLE_RETENTION_6B_FINALTEST",
            "B3 [6B Boundary | FINAL_TEST T01-T04]: Oracle Retention Ratio eta (%)",
            s6_ft["eta_realistic_mean_pct"],
            b3_req["eta_screening_target_pct"],
            "%",
            "results/v4.1/phase_b/causal_limits.json::split_summary_traffic.boundary_array_6bars.final_test",
            mandatory=False,
            notes="Screening metric complementing B2; never replaces absolute attenuation gates.",
        ),
        # B4 — Robustness (no divergence under plant mismatch, dropout, high feedback)
        evaluate_min_threshold_gate(
            "B4_ROBUSTNESS_NO_DIVERGENCE_6B",
            "B4 [6B Boundary | R03 Stress]: Worst Global ΔL across Mismatch, Bar-0 Dropout & High Feedback",
            worst_stress_dl,
            b4_min_dl,
            "dB",
            "results/v4.1/phase_b/causal_limits.json::stress_tests_r03.boundary_array_6bars",
            mandatory=True,
            notes="Preliminary Phase B stability gate; full M6 Monte Carlo robustness still NOT VERIFIED.",
        ),
        # B5 — Product Scope: Separate 4-Bar Gate (NEVER allow 6B/8B PASS to claim 4B PASS!)
        evaluate_min_threshold_gate(
            "B5_SEPARATE_4BAR_FINALTEST_GLOBAL_DL",
            f"B5 [SEPARATE 4B GATE | {best_4b_key} selected on DEV | FINAL_TEST T01-T04]: Global 80-250 Hz ΔL",
            s4_ft["tier_b_realistic_mean_db"],
            b2_req["global_modal_80_250_min_db"],
            "dB",
            f"results/v4.1/phase_b/causal_limits.json::split_summary_traffic.{best_4b_key}.final_test",
            mandatory=False,
            notes="Reported independently of 6B/8B per B5 rule.",
        ),
        # Future Milestones explicitly marked NOT VERIFIED
        evaluate_boolean_gate(
            "FUTURE_M5_ADAPTIVE_GLOBAL_CONTROLLER",
            "M5 Adaptive Global MIMO / Partitioned-FFT FxLMS (Tier C)",
            None,
            "not_executed_in_phase_b",
            mandatory=False,
        ),
        evaluate_boolean_gate(
            "FUTURE_M6_FULL_ROBUSTNESS_MONTECARLO",
            "M6 Full Robustness & 100-Room Monte Carlo",
            None,
            "not_executed_in_phase_b",
            mandatory=False,
        ),
        evaluate_boolean_gate(
            "FUTURE_M7_FIVE_MODES_INTEGRATION",
            "M7 Privacy / Transparency / Adaptive / Immersive Modes",
            None,
            "not_executed_in_phase_b",
            mandatory=False,
        ),
        evaluate_boolean_gate(
            "FUTURE_M8_HARDWARE_WORKLOAD_BENCH",
            "M8 DSP MAC/s Workload Profiling & Supervised Bench Measurements",
            None,
            "not_executed_in_phase_b",
            mandatory=False,
        ),
    ]

    verdict = compute_overall_verdict(gates, pass_verdict="GO FOR M5 ADAPTIVE RESEARCH (NOT PCB)")
    verdict["schema_version"] = "4.1.1"
    verdict["phase"] = "Phase B (RT-01..04 + M3 + M4)"
    verdict["pcb_hardware_signoff"] = "NO-GO (Requires M5-M8 Adaptive, Robustness, Five Modes & Bench Validation)"
    verdict["separate_4bar_status"] = next(g["status"] for g in verdict["gates"] if g["gate_id"] == "B5_SEPARATE_4BAR_FINALTEST_GLOBAL_DL")
    verdict["provenance"] = manifest
    save_json(verdict, PHASE_B_DIR / "acceptance_verdict.json")
    return verdict


def _write_phase_b_report(
    rt01_res: dict[str, Any],
    m3_res: dict[str, Any],
    m4_res: dict[str, Any],
    verdict: dict[str, Any],
) -> Path:
    """Write `results/v4.1/phase_b/phase_b_report.md` strictly from measured Phase B JSONs."""
    rpath = PHASE_B_DIR / "phase_b_report.md"
    lines: list[str] = []

    lines.append("# AAS-Bar Acoustic Research V4.1 — Phase B Report (M3 Topology & M4 Causal Control)\n")
    lines.append(
        f"**Phase A Frozen Base:** `3d5c0c6` (`research/acoustic-v41`)  \n"
        f"**Generated (UTC):** `{verdict['provenance']['timestamp_utc']}`  \n"
        f"**Phase B Verdict (6B Priority Config on Unseen FINAL_TEST `T01–T04`):** **`{verdict['overall']}`**  \n"
        f"**Separate 4-Bar Gate (`B5`):** **`{verdict['separate_4bar_status']}`**  \n"
        f"**PCB / Hardware Sign-Off:** **`{verdict['pcb_hardware_signoff']}`**\n"
    )
    lines.append(
        "> **Scope & Honesty Note:** All latency values (`12 µs .. 10 ms`) are simulation parameters "
        "(plus explicit `250 µs` ADC/DAC/anti-alias ledger), NOT bench measurements of ADAU1777. "
        "Driver parameters remain `published_unverified_local_pdf`. No gate is hardcoded.\n"
    )

    lines.append("## 1. Phase B Acceptance Gates (`B0–B5`)\n")
    lines.append("| Gate ID | Scope | Measured | Threshold | Status |\n|---|---|---|---|---|")
    for g in verdict["gates"]:
        lines.append(
            f"| `{g['gate_id']}` | `{'Mandatory' if g['mandatory'] else 'Advisory'}` | "
            f"`{g['measured_value']}` | `{g['threshold']}` | **{g['status']}** |"
        )

    lines.append("\n---\n## 2. Red-Team RT-01: Parseval SI Audit & SPL Constraint Onset (`R03`)\n")
    pv = rt01_res["parseval_si_verification"]
    ca = rt01_res["multipath_complex_and_rir_audit"]
    lines.append(
        f"- **Parseval Time-vs-Frequency Relative Error:** `{pv['max_relative_error']:.2e}` (**{pv['status']}**)\n"
        f"- **Multi-Path L1 Modal vs L2 ISM (4 paths on R03):** Mean log-mag Pearson $r = {ca['mean_log_mag_r']}$, "
        f"mean complex cosine similarity = `{ca['mean_complex_cosine']}`, "
        f"mean 640-tap energy lost = `{ca['mean_640tap_lost_pct']}%` vs 4096-tap = `{ca['mean_4096tap_lost_pct']}%`.\n"
    )
    lines.append("### SPL Actuator Stress Sweep (`6B Boundary`, `Dayton ND91-4`, `1.10 L`, Crest Factor `3.0`)\n")
    lines.append("| Indoor Modal SPL | Uncon ΔL (dB) | Con ΔL (dB) | Linear Pred Power (W) | Actual Con Power (W) | Peak $X$ (mm) | $X_{\\max}$ Util | Active Limit |\n|---|---|---|---|---|---|---|---|")
    for row in rt01_res["spl_actuator_scaling_stress"]["sweeps"]["boundary_array_6bars"]:
        lines.append(
            f"| `{row['indoor_spl_db']:.0f} dB` | `{row['uncon_global_dl_db']:+.2f}` | `{row['con_global_dl_db']:+.2f}` | "
            f"`{row['expected_linear_power_w']}` | `{row['con_total_power_w']}` | `{row['con_max_bar_x_peak_mm']:.2f}` | "
            f"`{row['xmax_util_pct']:.1f}%` | `{row['active_limit']}` |"
        )

    lines.append("\n---\n## 3. M3 — Multi-Scenario Topology Shortlist (5 Acoustic Scenarios × 14 Rooms)\n")
    lines.append(
        "Scenarios: `aperture_az25_coh`, `aperture_az60_coh`, `aperture_diffuse_incoh`, "
        "`dual_entry_door_window`, `flanking_uncorrelated_15pct`. Selection performed strictly on `DEV (R01–R06)`.\n"
    )
    lines.append("| Shortlisted Config | Role | DEV 5-Scen Mean ΔL | VAL 5-Scen Mean ΔL | **FINAL_TEST 5-Scen Mean ΔL** | FINAL_TEST Cov ≥3 dB | FINAL_TEST P05 (signed) |\n|---|---|---|---|---|---|---|")
    for s in m3_res["shortlist"]:
        lines.append(
            f"| `{s['topology']} ({s['n_bars']}B)` | `{s['shortlist_role']}` | `{s['dev_mean_all5_dl_db']:+.2f} dB` | "
            f"`{s['val_mean_all5_dl_db']:+.2f} dB` | **`{s['final_test_mean_all5_dl_db']:+.2f} dB`** | "
            f"`{s['final_test_mean_cov3_pct']:.1f}%` | `{s['final_test_mean_p05_signed_db']:+.2f} dB` |"
        )

    lines.append("\n---\n## 4. M4 — Tier-B Causal Multichannel Wiener FIR vs Matched Tier-A ISM Oracle\n")
    lines.append(
        f"Configuration: `fs_sim = {m4_res['fs_sim_hz']} Hz`, `RIR = {int(m4_res['rir_len_s']*1000)} ms` (`>99%` energy retained), "
        f"`FIR = {m4_res['default_fir_taps']} taps`, `DSP delay = {m4_res['default_dsp_loop_delay_us']} µs` + "
        f"`ADC/DAC/AA = {m4_res['adc_dac_antialias_us']} µs`, Realistic Ref = `SNR {m4_res['ref_sensor_snr_db']} dB + {m4_res['acoustic_feedback_residual_gain']*100:.0f}% residual feedback`.\n"
    )
    lines.append("### 4.1 Unseen FINAL_TEST Rooms (`T01–T04`, Traffic `80–250 Hz`)\n")
    lines.append("| Config | Tier-A ISM Oracle (dB) | Tier-B Clean Ref (dB) | **Tier-B Realistic (dB)** | **Retention η (%)** | Cov ≥3 dB | Cov ≥6 dB | Signed P05 (dB) | Worst-5% Amp | Mean Power (W) |\n|---|---|---|---|---|---|---|---|---|---|")
    for key, rec in m4_res["split_summary_traffic"].items():
        ft = rec["final_test"]
        lines.append(
            f"| `{rec['topology']} ({rec['n_bars']}B)` | `{ft['tier_a_ism_mean_db']:+.2f}` | `{ft['tier_b_clean_mean_db']:+.2f}` | "
            f"**`{ft['tier_b_realistic_mean_db']:+.2f}`** | **`{ft['eta_realistic_mean_pct']}%`** | "
            f"`{ft['cov_3db_mean_pct']:.1f}%` | `{ft['cov_6db_mean_pct']:.1f}%` | "
            f"`{ft['p05_signed_mean_db']:+.2f}` | `{ft['worst_5pct_amp_mean_db']:.2f}` | `{ft['total_power_mean_w']:.3f}` |"
        )

    lines.append("\n### 4.2 Gate B4 Stress Tests (`R03`, Traffic, Pre-Trained Nominal Weights)\n")
    lines.append("| Config | Nominal (dB) | Plant Mismatch ±2 dB / ±500 µs | Bar-0 Dropout | High Feedback (15%) + SNR 30 dB |\n|---|---|---|---|---|")
    for key, st in m4_res["stress_tests_r03"].items():
        lines.append(
            f"| `{key}` | `{st['nominal_dl_db']:+.2f}` | `{st['plant_mismatch_pm2db_pm500us']['global_dl_db']:+.2f} dB` | "
            f"`{st['bar0_channel_dropout']['global_dl_db']:+.2f} dB` | `{st['high_feedback_snr30db']['global_dl_db']:+.2f} dB` |"
        )

    lines.append("\n### 4.3 Visual Evidence\n")
    lines.append("- [M4 Latency Sweep & Retention η](spatial_maps/v41_m4_latency_sweep.png)")
    lines.append("- [Tier-A vs Tier-B Across VAL & Unseen FINAL_TEST](spatial_maps/v41_m4_tier_a_vs_tier_b_splits.png)")

    rpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rpath


def run_phase_b(quick: bool = False, reuse_m3: bool = False) -> dict[str, Any]:
    t0 = time.time()
    print("=" * 85)
    print("AAS-BAR ACOUSTIC RESEARCH V4.1 — PHASE B PIPELINE (RT-01..04 + M3 + M4)")
    print("=" * 85)

    pb_cfg = load_yaml_config("configs/benchmarks/phase_b_gates.yaml")
    rooms, splits = _load_all_phase_b_rooms()

    # 1. Red-Team RT-01: SI/Parseval Unit Audit + SPL Constraint Onset + Multi-path Complex Audit
    rt01_path = PHASE_B_DIR / "unit_power_audit.json"
    if reuse_m3 and rt01_path.exists():
        rt01_res = json.loads(rt01_path.read_text(encoding="utf-8"))
        print(f"\n[RT-01] Reused verified unit_power_audit.json ({rt01_res['parseval_si_verification']['status']})")
    else:
        print("\n[RT-01] Running SI Parseval, SPL Actuator Stress & Multi-Path Complex Physics Audit...")
        rt01_res = run_rt01_full_audit(rt01_path)
        print(f"  [RT-01] Parseval max rel err = {rt01_res['parseval_si_verification']['max_relative_error']:.2e} ({rt01_res['parseval_si_verification']['status']})")

    # 2. M3: Multi-Scenario Topology Optimization, Controllability & Observability
    m3_path = PHASE_B_DIR / "shortlisted_topologies.json"
    if reuse_m3 and m3_path.exists():
        m3_res = json.loads(m3_path.read_text(encoding="utf-8"))
        print(f"  [M3] Reused verified shortlisted_topologies.json ({len(m3_res['shortlist'])} shortlisted configs)")
    else:
        m3_res = run_m3_topology_optimization(rooms, splits, PHASE_B_DIR, quick=quick)

    # 3. M4: Causal Multichannel Wiener FIR, Latency Sweep & Stress Benchmark
    m4_res = _run_m4_causal_benchmark(rooms, splits, m3_res, pb_cfg, quick=quick)

    # 4. Provenance + Phase B Acceptance Gates (B0-B5) + Automated Report
    manifest = collect_run_manifest(
        seed=int(pb_cfg["metadata"]["random_seed"]),
        config_paths=[
            "configs/rooms/benchmark_10_rooms.yaml",
            "configs/rooms/phase_b_rooms.yaml",
            "configs/speakers/drivers.yaml",
            "configs/benchmarks/phase_b_gates.yaml",
        ],
        dataset_paths=[
            "data/input/traffic_urban_noise_48k.wav",
            "data/input/karaoke_neighbor_48k.wav",
            "data/input/construction_site_48k.wav",
            "data/input/nature_rain_stream_48k.wav",
        ],
        eval_window={
            "phase": "Phase B (RT-01..04 + M3 + M4)",
            "quick_mode": quick,
            "splits": splits,
        },
    )
    verdict = _evaluate_phase_b_gates(rt01_res, m4_res, pb_cfg, manifest)
    report_path = _write_phase_b_report(rt01_res, m3_res, m4_res, verdict)

    print("\n" + "=" * 85)
    print(f"PHASE B COMPLETE in {time.time() - t0:.1f}s")
    print(f"PHASE B VERDICT : {verdict['overall']}")
    print(f"SEPARATE 4B GATE: {verdict['separate_4bar_status']}")
    print(f"REPORT WRITTEN  : {report_path}")
    print("=" * 85)
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser(description="AAS-Bar V4.1 Phase B Pipeline (M3 + M4)")
    parser.add_argument("--quick", action="store_true", help="Fast smoke run")
    parser.add_argument("--reuse-m3", action="store_true", help="Reuse verified RT-01 and M3 JSONs")
    args = parser.parse_args()
    run_phase_b(quick=args.quick, reuse_m3=args.reuse_m3)


if __name__ == "__main__":
    main()
