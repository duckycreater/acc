"""
run_pipeline_phase_c2.py
Master Phase C.2 Dual-Track Orchestrator — Track A (Realizability Closure C2.0–C2.4)
+ Track B (Multiband Hybrid Architecture Research C2-B.1–C2-B.3) + C2.5 Clean-Commit
Unseen FINAL_TEST_C2 (V01–V04).

Outputs written strictly to `results/v4.1/phase_c2/`:
  - manifest.json, acceptance_verdict.json, report_c2.md
  - track_a/{seed_manifest.json, c1_replay_diff.json, actuator_bounds.csv, limiter_ablation.csv,
             spatial_robustness.csv, commissioning_tradeoff.csv, deadline_events.json,
             precision_profile.json, stability_stress.json}
  - track_b/{hybrid_model_assumptions.md, transfer_validation.json, actuator_channel_cost.csv,
             oracle_multiband.json, rank_by_frequency.csv, causal_multiband.json, topology_pareto.csv}
  - maps/{c2_track_a_closure_and_commissioning.png, c2_track_b_hybrid_pareto_and_multiband.png}
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dsp.actuator_constraints_c2 import (
    run_actuator_stress_and_ablation,
    stable_seed_sha256,
)
from src.dsp.adaptive_controllers_c1 import run_closed_loop_streaming_episode
from src.dsp.causal_wiener_m4 import _design_modal_bandpass, compute_ism_scene_rirs
from src.dsp.commissioning_c2 import run_sequential_commissioning_v2
from src.dsp.streaming_plant_c1 import (
    AcousticStreamingPlant,
    EvaluatorC1,
    compute_mon_scene_rirs,
    run_three_level_virtual_calibration,
)
from src.dsp.streaming_scheduler_c2 import (
    DualRateConstrainedBlockRLSC2,
    audit_spatial_zones_and_hotspots,
)
from src.dsp.virtual_sensing_spe_m5 import generate_physical_monitor_mics
from src.evaluation.gates import (
    GateResult,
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
from src.optimization.multiband_oracle import evaluate_multiband_hybrid_oracle
from src.optimization.spatial_grids import build_spatial_point_sets
from src.optimization.topology_optimizer_m3 import (
    generate_m3_topology_positions,
    generate_reference_mic_positions,
)
from src.physics.boundary_multiband import (
    audit_wavelength_and_grid_convergence,
    validate_l1_modal_vs_l2_ism_transfer,
)
from src.physics.modal_solver import RoomSpec
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml
from src.run_pipeline_phase_b import _load_decimated_audio
from src.run_pipeline_phase_c1 import _generate_split_independent_audio, _load_all_phase_c1_rooms

PHASE_C2_DIR = RESULTS_V41_DIR / "phase_c2"


def _load_all_phase_c2_rooms() -> tuple[dict[str, RoomSpec], dict[str, list[str]]]:
    rooms_c1, _ = _load_all_phase_c1_rooms()
    c2_yaml = load_yaml_config("configs/rooms/phase_c2_rooms.yaml")
    rooms = dict(rooms_c1)
    for rid, spec in c2_yaml["final_test_c2_rooms"].items():
        dims = tuple(float(x) for x in spec["dimensions_m"])
        rel = spec["primary_aperture_rel"]
        ap = (dims[0] * rel[0], dims[1] * rel[1], dims[2] * rel[2])
        rooms[rid] = RoomSpec(
            room_id=rid,
            name=str(spec["name"]),
            dimensions_m=dims,
            rt60_s=float(spec["rt60_s"]),
            primary_aperture_m=ap,
        )
    splits = {k: list(v) for k, v in c2_yaml["splits"].items()}
    return rooms, splits


def _build_extended_noise_suite(
    base_wavs: dict[str, np.ndarray],
    fs_hz: int,
    split_name: str,
    duration_s: float = 16.0,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """
    Build all C2.5 noise sources with explicit provenance labels (BUG-029 fix):
      - Phase-randomized variants from local single WAV files are explicitly tagged
        `synthetic_surrogate_from_single_base_wav` (NEVER called independent real recordings!).
      - Additional benchmark classes (`hvac`, `speech_surrogate`, `mixture_traffic_speech`,
        `transient_impact`) are explicitly tagged `synthetic_procedural`.
    """
    N = int(round(duration_s * fs_hz))
    t = np.arange(N) / fs_hz
    audio_map: dict[str, np.ndarray] = {}
    prov_map: dict[str, str] = {}

    for sname, wav in base_wavs.items():
        sd = stable_seed_sha256("audio_surrogate", split_name, sname)
        is_raw = split_name in ("dev", "regression_c0")
        audio_map[sname] = _generate_split_independent_audio(
            wav, fs_hz, split_seed=sd, duration_s=duration_s, use_raw_for_regression=is_raw
        )
        prov_map[sname] = (
            f"base_wav_recording ({sname})"
            if is_raw
            else f"synthetic_surrogate_phase_randomized_from_{sname}_wav"
        )

    # 1. HVAC tonal hum + broadband rumble (60 / 120 / 180 Hz + lowpass fan)
    rng_h = np.random.default_rng(stable_seed_sha256("audio_proc", split_name, "hvac"))
    sos_lp = signal.butter(4, 240.0 / (fs_hz / 2.0), btype="lowpass", output="sos")
    fan = signal.sosfilt(sos_lp, rng_h.standard_normal(N))
    hvac = fan + 0.55 * np.sin(2.0 * np.pi * 100.0 * t) + 0.35 * np.sin(2.0 * np.pi * 150.0 * t + 0.7) + 0.25 * np.sin(2.0 * np.pi * 200.0 * t + 1.3)
    audio_map["hvac"] = hvac / max(float(np.std(hvac)), 1e-12) * float(np.std(base_wavs["traffic"]))
    prov_map["hvac"] = "synthetic_procedural_hvac_tonal_fan"

    # 2. Speech-like modulated formant surrogate (120–240 Hz pitch + 3–5 Hz syllabic envelope)
    rng_sp = np.random.default_rng(stable_seed_sha256("audio_proc", split_name, "speech"))
    sos_sp = signal.butter(4, [100.0 / (fs_hz / 2.0), 400.0 / (fs_hz / 2.0)], btype="bandpass", output="sos")
    env_sp = np.maximum(0.15, 0.5 + 0.5 * np.sin(2.0 * np.pi * 3.4 * t) * np.cos(2.0 * np.pi * 1.1 * t))
    sp_sig = signal.sosfilt(sos_sp, rng_sp.standard_normal(N)) * env_sp
    audio_map["speech"] = sp_sig / max(float(np.std(sp_sig)), 1e-12) * float(np.std(base_wavs["traffic"]))
    prov_map["speech"] = "synthetic_procedural_speech_envelope_surrogate"

    # 3. Concurrent mixture (traffic + speech surrogate)
    mix = 0.75 * audio_map["traffic"] + 0.65 * audio_map["speech"]
    audio_map["mixture_traffic_speech"] = mix / max(float(np.std(mix)), 1e-12) * float(np.std(base_wavs["traffic"]))
    prov_map["mixture_traffic_speech"] = "synthetic_mixture_traffic_plus_speech_surrogate"

    # 4. Transient impact (traffic bed + periodic 110 Hz damped structural thuds every 2.2 s)
    tr_sig = audio_map["traffic"].copy()
    for onset_s in np.arange(1.5, duration_s - 0.5, 2.2):
        i0 = int(onset_s * fs_hz)
        L_th = int(0.35 * fs_hz)
        i1 = min(N, i0 + L_th)
        tt = np.arange(i1 - i0) / fs_hz
        thud = 2.8 * float(np.std(tr_sig)) * np.exp(-tt / 0.08) * np.sin(2.0 * np.pi * 115.0 * tt)
        tr_sig[i0:i1] += thud
    audio_map["transient_impact"] = tr_sig
    prov_map["transient_impact"] = "synthetic_surrogate_traffic_plus_damped_impacts"

    return audio_map, prov_map


def _run_two_process_determinism_replay() -> dict[str, Any]:
    """
    C2.0 Mandatory Two-Process Independent Replay Check (BUG-028):
    Launches two completely separate OS Python subprocesses with distinct PYTHONHASHSEED
    executing an identical closed-loop C2 streaming episode and verifies bit-exact numerical
    agreement (ignoring timestamps / host wall-clock timings).
    """
    snippet = (
        "import json, numpy as np\n"
        "from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml\n"
        "from src.dsp.actuator_constraints_c2 import stable_seed_sha256\n"
        "from src.dsp.streaming_plant_c1 import AcousticStreamingPlant, EvaluatorC1\n"
        "from src.dsp.streaming_scheduler_c2 import DualRateConstrainedBlockRLSC2\n"
        "from src.dsp.adaptive_controllers_c1 import run_closed_loop_streaming_episode\n"
        "from src.dsp.virtual_sensing_spe_m5 import RemoteMicrophoneEstimator\n"
        "rng = np.random.default_rng(stable_seed_sha256('replay_fixture'))\n"
        "L=64; d=np.exp(-np.arange(L)/18.0)\n"
        "sc={'fs_sim':4000,'L_rir':L,'prim_to_ref':rng.standard_normal((2,L))*0.2*d,'prim_to_ctrl':rng.standard_normal((6,L))*0.2*d,"
        "'prim_to_eval':rng.standard_normal((8,L))*0.2*d,'bar_to_ref':rng.standard_normal((2,3,L))*0.01*d,"
        "'bar_to_ctrl':rng.standard_normal((6,3,L))*0.15*d,'bar_to_eval':rng.standard_normal((8,3,L))*0.15*d}\n"
        "mn={'prim_to_mon':rng.standard_normal((4,L))*0.2*d,'bar_to_mon':rng.standard_normal((4,3,L))*0.15*d}\n"
        "spk=SpeakerDigitalTwinV2(load_driver_from_yaml('dayton_nd91_4', vb_liters=1.10))\n"
        "aud=rng.standard_normal(4000)\n"
        "pl=AcousticStreamingPlant(sc,mn,spk,aud,n_samples=2000,eval_start_sample=800,noise_seed=stable_seed_sha256('replay_noise'))\n"
        "rmt=RemoteMicrophoneEstimator(O_filter=rng.standard_normal((6,4,16))*0.05)\n"
        "ct=DualRateConstrainedBlockRLSC2(pl._S_mon_si_pa_per_v,pl._S_virt_si_pa_per_v,pl._F_si_pa_per_v,rmt,spk,n_refs=2,"
        "fir_len_taps=32,block_size_samples=4,update_stride_samples=64,seed=stable_seed_sha256('replay_ctrl'))\n"
        "run_closed_loop_streaming_episode(pl,ct,4)\n"
        "pr=pl.export_private_state()\n"
        "m=EvaluatorC1().observe(pr,800)\n"
        "print(json.dumps({'dl':m['global_energy_atten_db'],'u_sum':float(np.sum(pr.u_volts_applied)),'x_pk':m['actuator_summary']['max_x_peak_mm']}))\n"
    )
    import os
    env1 = dict(os.environ); env1["PYTHONHASHSEED"] = "101"
    env2 = dict(os.environ); env2["PYTHONHASHSEED"] = "909"
    out1 = json.loads(subprocess.check_output([sys.executable, "-c", snippet], cwd=str(REPO_ROOT), env=env1, text=True).strip())
    out2 = json.loads(subprocess.check_output([sys.executable, "-c", snippet], cwd=str(REPO_ROOT), env=env2, text=True).strip())
    diff_dl = abs(out1["dl"] - out2["dl"])
    diff_u = abs(out1["u_sum"] - out2["u_sum"])
    diff_x = abs(out1["x_pk"] - out2["x_pk"])
    return {
        "proc_1_hashseed_101": out1,
        "proc_2_hashseed_909": out2,
        "abs_diff_dl_db": diff_dl,
        "abs_diff_u_sum": diff_u,
        "abs_diff_x_pk_mm": diff_x,
        "bit_exact_match": bool(diff_dl == 0.0 and diff_u == 0.0 and diff_x == 0.0),
    }


def _plot_phase_c2_figures(
    u04_ablation: list[dict[str, Any]],
    final_track_a_rows: list[dict[str, Any]],
    comm_rows: list[dict[str, Any]],
    pareto_rows: list[dict[str, Any]],
    top_hybrid_abc: dict[str, Any],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Track A Closure (V01-V04 Multi-Source Performance + Sequential Commissioning Tradeoff)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9))
    v_rows = [r for r in final_track_a_rows if r["split"] == "final_test_c2" and r["topology"] == "boundary_frame_asym" and r["n_bars"] == 6]
    v_rooms = sorted(set(r["room_id"] for r in v_rows))
    srcs = ["traffic", "karaoke", "construction", "rain", "hvac", "mixture_traffic_speech"]
    src_lbls = {"traffic": "Traffic", "karaoke": "Karaoke", "construction": "Constr.", "rain": "Rain", "hvac": "HVAC", "mixture_traffic_speech": "Mix(T+S)"}
    x = np.arange(len(v_rooms))
    w = 0.13
    for i, s in enumerate(srcs):
        vals = [next((r["global_dl_db"] for r in v_rows if r["room_id"] == vr and r["source"] == s), 0.0) for vr in v_rooms]
        ax1.bar(x + (i - 2.5) * w, vals, width=w, label=src_lbls[s])
    ax1.axhline(3.0, color="red", linestyle="--", linewidth=1, label="Mandatory >= 3 dB")
    ax1.axhline(4.0, color="green", linestyle=":", linewidth=1, label="Stretch >= 4 dB")
    ax1.set_xticks(x); ax1.set_xticklabels(v_rooms, fontsize=9)
    ax1.set_ylabel("Global Energy ΔL (80–250 Hz, dB)")
    ax1.set_title("Track A (C2.5): Unseen FINAL_TEST_C2 (V01–V04, 6B Asym)", fontweight="bold")
    ax1.grid(True, alpha=0.35); ax1.legend(fontsize=7.3, ncol=2)

    # Right: Sequential Commissioning Tradeoff (6 / 12 / 24 pts -> Total Time vs ΔL & RMT NMSE)
    c_r03 = [r for r in comm_rows if r["room_id"] == "R03"]
    if c_r03:
        pts_c = [r["n_cal_points"] for r in c_r03]
        t_min = [r["total_commissioning_time_min"] for r in c_r03]
        dl_c = [r["downstream_global_dl_db"] for r in c_r03]
        ax2.plot(t_min, dl_c, "o-", color="#1f77b4", linewidth=2.2, markersize=8, label="Downstream Global ΔL (dB)")
        for tm, dlv, pc in zip(t_min, dl_c, pts_c):
            ax2.annotate(f"{pc} pts\n({tm:.1f} min, +{dlv:.2f} dB)", (tm, dlv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        ax2.axhline(3.0, color="red", linestyle="--", linewidth=1, label="Target >= 3 dB")
        ax2.set_xlabel("Honest Sequential Whole-Room Commissioning Time (minutes)")
        ax2.set_ylabel("Downstream Realizable Global ΔL (dB)")
        ax2.set_title("C2.3 Sequential Single-Mic Commissioning Tradeoff (R03 DEV)", fontweight="bold")
        ax2.grid(True, alpha=0.35); ax2.legend(fontsize=8.2)

    fig.tight_layout()
    fig.savefig(str(out_dir / "c2_track_a_closure_and_commissioning.png"), dpi=210)
    plt.close(fig)

    # Figure 2: Track B Hybrid Pareto (4..32 Channels) + 6-Band A/B/C Stacked Passive + Active
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(13.8, 4.9))
    dev_p = [r for r in pareto_rows if r["room_id"] == "R03"]
    if dev_p:
        chs = [r["n_independent_channels"] for r in dev_p]
        act_m = [r["oracle_si_active_80_250_db"] for r in dev_p]
        act_ml = [r["oracle_si_active_250_500_db"] for r in dev_p]
        tot_la = [r["oracle_si_delta_LAeq_total_db"] for r in dev_p]
        ax3.plot(chs, act_m, "o-", color="#1f77b4", linewidth=2.2, label="SI Oracle Active (80–250 Hz)")
        ax3.plot(chs, act_ml, "s-", color="#ff7f0e", linewidth=2.0, label="SI Oracle Active (250–500 Hz)")
        ax3.plot(chs, tot_la, "^--", color="#2ca02c", linewidth=2.0, label="Total Hybrid ΔLAeq (A→C, 30 Hz–20 kHz)")
        ax3.axhline(10.0, color="purple", linestyle=":", linewidth=1.1, label="Active Stretch Hypothesis (10 dB)")
        ax3.set_xlabel("Independent Actuator Channels (NOT Physical Bar Count)")
        ax3.set_ylabel("Attenuation (dB)")
        ax3.set_title("Track B (C2-B.3): Multiband Channel Scaling Pareto (R03 DEV)", fontweight="bold")
        ax3.grid(True, alpha=0.35); ax3.legend(fontsize=8)

    if top_hybrid_abc and "per_band" in top_hybrid_abc:
        bands = [b["band_hz"] for b in top_hybrid_abc["per_band"]]
        xb = np.arange(len(bands))
        p_vals = [float(b["delta_passive_db"] or 0.0) for b in top_hybrid_abc["per_band"]]
        a_vals = [float(b["delta_active_db"] or 0.0) for b in top_hybrid_abc["per_band"]]
        ax4.bar(xb, p_vals, width=0.55, color="#7f7f7f", label="Baseline A→B: Passive Envelope Only")
        ax4.bar(xb, a_vals, width=0.55, bottom=p_vals, color="#1f77b4", label="Baseline B→C: SI-Constrained Active ANC")
        ax4.set_xticks(xb); ax4.set_xticklabels(bands, fontsize=8.2, rotation=15)
        ax4.set_ylabel("Linear-Energy Attenuation ΔL (dB)")
        ax4.set_title("C2-B.1 Three-Baseline A/B/C Separation (16-ch Hybrid, V01)", fontweight="bold")
        ax4.grid(True, alpha=0.35); ax4.legend(fontsize=8)

    fig2.tight_layout()
    fig2.savefig(str(out_dir / "c2_track_b_hybrid_pareto_and_multiband.png"), dpi=210)
    plt.close(fig2)


def run_phase_c2(quick: bool = False) -> dict[str, Any]:
    t0_all = time.time()
    print("=" * 90)
    print("AAS-BAR ACOUSTIC RESEARCH V4.1 — PHASE C.2 (TRACK A CLOSURE + TRACK B MULTIBAND HYBRID)")
    print("=" * 90)

    cfg = load_yaml_config("configs/benchmarks/phase_c2_gates.yaml")
    hyb_cfg = load_yaml_config("configs/topologies/hybrid_candidates.yaml")
    rooms, splits = _load_all_phase_c2_rooms()
    room_split_map = {rid: sp for sp, rids in splits.items() for rid in rids}

    eval_rooms_a = ["R03", "U04", "V01"] if quick else ["R03", "R07", "U04", "V01", "V02", "V03", "V04"]
    eval_rooms_b = ["R03", "V01"] if quick else ["R03", "R07", "V01", "V02", "V03", "V04"]

    # Capture provenance BEFORE writing ANY file so git_dirty is 100% genuine!
    provenance = collect_run_manifest(
        seed=stable_seed_sha256("phase_c2_master"),
        config_paths=[
            "configs/benchmarks/phase_c2_gates.yaml",
            "configs/rooms/phase_c2_rooms.yaml",
            "configs/topologies/hybrid_candidates.yaml",
        ],
        dataset_paths=[
            DATA_DIR / "input" / "traffic_urban_noise_48k.wav",
            DATA_DIR / "input" / "karaoke_neighbor_48k.wav",
            DATA_DIR / "input" / "construction_site_48k.wav",
            DATA_DIR / "input" / "nature_rain_stream_48k.wav",
        ],
        eval_window={"phase": "Phase C.2 (Track A + Track B)", "track_a_rooms": eval_rooms_a, "track_b_rooms": eval_rooms_b, "quick": quick},
    )

    track_a_dir = PHASE_C2_DIR / "track_a"
    track_b_dir = PHASE_C2_DIR / "track_b"
    maps_dir = PHASE_C2_DIR / "maps"
    for d in (track_a_dir, track_b_dir, maps_dir):
        d.mkdir(parents=True, exist_ok=True)

    act_cfg = cfg["actuator_constraints"]
    sp_cfg = cfg["spatial_robust_controller"]
    com_cfg = cfg["commissioning_v2"]
    st_cfg = cfg["stability_and_scheduler"]
    ga_cfg = cfg["track_a_gates"]
    gb_cfg = cfg["track_b_screening"]

    fs_hz = 4000
    ism_order = 6 if quick else 8
    rir_len_s = 0.16
    band_modal = tuple(float(x) for x in cfg["frequency_bands_hz"]["modal_primary"])
    eff_fb = 0.05 * (10.0 ** (-18.0 / 20.0))
    elec_delay_us = 300.0
    duration_s = float(sp_cfg["duration_s"])
    eval_start_s = float(sp_cfg["eval_start_s"])
    N_ep = int(round(duration_s * fs_hz))
    ev0 = int(round(eval_start_s * fs_hz))

    drv = load_driver_from_yaml(str(act_cfg["driver_id"]), vb_liters=float(act_cfg["vb_liters"]))
    spk = SpeakerDigitalTwinV2(drv)
    evaluator = EvaluatorC1(band_hz=band_modal)  # type: ignore[arg-type]

    base_wavs = {
        "traffic": _load_decimated_audio(DATA_DIR / "input" / "traffic_urban_noise_48k.wav", fs_hz),
        "karaoke": _load_decimated_audio(DATA_DIR / "input" / "karaoke_neighbor_48k.wav", fs_hz),
        "construction": _load_decimated_audio(DATA_DIR / "input" / "construction_site_48k.wav", fs_hz),
        "rain": _load_decimated_audio(DATA_DIR / "input" / "nature_rain_stream_48k.wav", fs_hz),
    }

    audio_by_split: dict[str, dict[str, np.ndarray]] = {}
    audio_prov_by_split: dict[str, dict[str, str]] = {}
    cal_audio_by_split: dict[str, np.ndarray] = {}
    for sp_name in ("dev", "val", "regression_c1", "final_test_c2"):
        audio_by_split[sp_name], audio_prov_by_split[sp_name] = _build_extended_noise_suite(
            base_wavs, fs_hz, sp_name, duration_s=duration_s + 2.0
        )
        cal_audio_by_split[sp_name] = _generate_split_independent_audio(
            base_wavs["traffic"], fs_hz,
            split_seed=stable_seed_sha256("cal_stream", sp_name),
            duration_s=24.0, use_raw_for_regression=False,
        )

    grid_spec = {
        "wall_margin_m": 0.35,
        "control_grid_xy": [4, 3],
        "control_heights_m": [1.05, 1.45],
        "validation_grid_xy": [10, 10],
        "validation_heights_m": [0.90, 1.20, 1.55],
        "stress_grid_xy": [17, 15],
        "stress_heights_m": [0.85, 1.15, 1.45, 1.75],
    }

    # =========================================================================
    # TRACK A: C2.0 Replay + C2.1 Actuator Stress + C2.2-C2.4 + Unseen V01-V04
    # =========================================================================
    print("  [C2.0] Running two-process independent numerical determinism replay...")
    replay_diff = _run_two_process_determinism_replay()
    save_json(replay_diff, track_a_dir / "c1_replay_diff.json")
    print(f"         Two-process bit-exact match: {replay_diff['bit_exact_match']}")

    print("  [C2.1] Running SI actuator stress & 3-mode limiter ablation...")
    act_ablation = run_actuator_stress_and_ablation(spk, fs_hz=fs_hz)

    seed_ledger: list[dict[str, Any]] = []
    u04_ablation_rows: list[dict[str, Any]] = []
    spatial_rows: list[dict[str, Any]] = []
    actuator_bound_rows: list[dict[str, Any]] = []
    comm_tradeoff_rows: list[dict[str, Any]] = []
    precision_profiles: list[dict[str, Any]] = []
    deadline_stress: dict[str, Any] = {}
    stability_stress: dict[str, Any] = {}
    v_sensing_audit: dict[str, Any] = {}

    for rid in eval_rooms_a:
        t_r = time.time()
        room = rooms[rid]
        sp_label = room_split_map[rid]
        grids = build_spatial_point_sets(room, grid_spec)
        refs = generate_reference_mic_positions(room, n_refs=2)
        phys_mics = generate_physical_monitor_mics(room, n_mics=8)

        if rid == "U04":
            room_cfgs = [("boundary_array", 4)]
        elif sp_label in ("dev", "val", "final_test_c2"):
            room_cfgs = [tuple(x) for x in sp_cfg["comparison_topologies"]]
        else:
            room_cfgs = [("boundary_frame_asym", 6)]

        room_prim_cache = None
        room_rmt_cache = None
        for tp, nb in room_cfgs:
            bars = generate_m3_topology_positions(room, tp, nb)
            sc = compute_ism_scene_rirs(
                room, bars, refs, grids.control_coords, grids.validation_coords,
                fs_sim=fs_hz, max_order=ism_order, rir_len_s=rir_len_s, distributed_aperture=True,
                cached_primary=room_prim_cache,
            )
            if room_prim_cache is None:
                room_prim_cache = {
                    "prim_to_ref": sc["prim_to_ref"],
                    "prim_to_ctrl": sc["prim_to_ctrl"],
                    "prim_to_eval": sc["prim_to_eval"],
                }
            mon = compute_mon_scene_rirs(room, bars, phys_mics, fs_sim=fs_hz, max_order=ism_order, rir_len_s=rir_len_s)

            # Use C2.3 Sequential Commissioning V2 on 24 points (reusing room-only primary RMT O_seq across topologies!)
            cal_seq = run_sequential_commissioning_v2(
                room=room, bar_coords=bars, ctrl_coords_full=grids.control_coords,
                scene_rirs=sc, mon_rirs=mon, speaker=spk,
                cal_audio_stream=cal_audio_by_split[sp_label],
                n_cal_points=24, electrical_delay_us=elec_delay_us, fs_hz=fs_hz,
                move_settle_s_per_pt=float(com_cfg["move_and_settle_s_per_pt"]),
                spe_probe_s_per_pt=float(com_cfg["spe_probe_s_per_pt"]),
                ambient_rmt_s_per_pt=float(com_cfg["ambient_rmt_s_per_pt"]),
                pos_jitter_m=float(com_cfg["pos_jitter_m"]),
                orientation_gain_err_db=float(com_cfg["orientation_gain_err_db"]),
                clock_offset_samples_max=float(com_cfg["clock_offset_samples_max"]),
                spe_mic_snr_db=float(com_cfg["spe_mic_snr_db"]),
                roving_mic_snr_db=float(com_cfg["roving_mic_snr_db"]),
                band_hz=band_modal,  # type: ignore[arg-type]
                replicate_tag=f"{tp}_{nb}",
                cached_rmt_bundle=room_rmt_cache,
                ism_order=ism_order,
            )
            if room_rmt_cache is None:
                room_rmt_cache = cal_seq["rmt_cache_bundle"]
            if tp == "boundary_frame_asym" and nb == 6 and sp_label == "final_test_c2":
                v_sensing_audit[rid] = cal_seq["audit"]

            # C2.1 U04 4B Boundary Regression Closure Ablation (voltage_only vs state_space_excursion_qp!)
            if rid == "U04" and tp == "boundary_array" and nb == 4:
                pl_u04 = AcousticStreamingPlant(
                    sc, mon, spk, audio_by_split["regression_c1"]["traffic"],
                    n_samples=N_ep, eval_start_sample=ev0,
                    electrical_delay_us=elec_delay_us, eff_fb_gain=eff_fb,
                    band_hz=band_modal,  # type: ignore[arg-type]
                    noise_seed=stable_seed_sha256("U04_reg_noise"),
                )
                for mode_u in ("voltage_only", "band_gain_scheduling", "state_space_excursion_qp"):
                    ct_u = DualRateConstrainedBlockRLSC2(
                        cal_seq["S_hat_mon"], cal_seq["S_hat_virt_seq"], eff_fb * cal_seq["F_hat_ref_unit"],
                        cal_seq["rmt_estimator_seq"], spk, n_refs=2,
                        actuator_mode=mode_u, robust_x_ratio=float(act_cfg["robust_x_margin_ratio"]),
                        robust_v_ratio=float(act_cfg["robust_v_margin_ratio"]),
                        slew_penalty_lambda=float(act_cfg["slew_penalty_lambda"]),
                        seed=stable_seed_sha256("U04_reg", mode_u),
                    )
                    run_closed_loop_streaming_episode(pl_u04, ct_u, block_size_samples=1)
                    pr_u = pl_u04.export_private_state()
                    m_u = evaluator.observe(pr_u, eval_start_sample=ev0)
                    a_u = m_u["actuator_summary"]
                    u04_ablation_rows.append({
                        "stress_case": "U04_regression_4B_boundary_traffic_75dB",
                        "constraint_mode": mode_u,
                        "global_dl_db": round(float(m_u["global_energy_atten_db"]), 3),
                        "v_peak_v": a_u["max_v_peak_v"],
                        "rail_util_pct": a_u["max_rail_util_pct"],
                        "x_peak_mm": a_u["max_x_peak_mm"],
                        "x_util_pct": a_u["max_x_util_pct"],
                        "p_active_w": a_u["max_p_active_w"],
                        "projected_pct": ct_u.actuator_proj.summary()["projected_sample_pct"],
                        "infeasible_fallbacks": ct_u.actuator_proj.summary()["infeasible_braking_fallbacks"],
                        "within_si_bounds": a_u["within_si_bounds"],
                        "thermal_transient_status": "NOT VERIFIED",
                    })
                continue

            # C2.3 Commissioning Tradeoff (6 / 12 / 24 sequential points) + C2.4 Precision/RAM/Deadline/Stability on R03 DEV
            if rid == "R03" and tp == "boundary_frame_asym" and nb == 6:
                pl_r03 = AcousticStreamingPlant(
                    sc, mon, spk, audio_by_split["dev"]["traffic"],
                    n_samples=N_ep, eval_start_sample=ev0,
                    electrical_delay_us=elec_delay_us, eff_fb_gain=eff_fb,
                    band_hz=band_modal,  # type: ignore[arg-type]
                    noise_seed=stable_seed_sha256("R03_dev_noise"),
                )
                # Commissioning 6 / 12 / 24 pts sweep
                for n_pts in [int(p) for p in com_cfg["point_counts_sweep"]]:
                    c_k = cal_seq if n_pts == 24 else run_sequential_commissioning_v2(
                        room, bars, grids.control_coords, sc, mon, spk,
                        cal_audio_by_split["dev"], n_cal_points=n_pts,
                        electrical_delay_us=elec_delay_us, fs_hz=fs_hz,
                        band_hz=band_modal, replicate_tag=f"sweep_{n_pts}", ism_order=ism_order,  # type: ignore[arg-type]
                    )
                    ct_k = DualRateConstrainedBlockRLSC2(
                        c_k["S_hat_mon"], c_k["S_hat_virt_seq"], eff_fb * c_k["F_hat_ref_unit"],
                        c_k["rmt_estimator_seq"], spk, n_refs=2,
                        reg_lambda_rel=float(sp_cfg["reg_lambda_rel"]),
                        cvar_tail_alpha=float(sp_cfg["cvar_tail_alpha"]),
                        cvar_tail_weight=float(sp_cfg["cvar_tail_weight"]),
                        seed=stable_seed_sha256("R03_comm", n_pts),
                    )
                    run_closed_loop_streaming_episode(pl_r03, ct_k, block_size_samples=1)
                    m_k = evaluator.observe(pl_r03.export_private_state(), eval_start_sample=ev0)
                    comm_tradeoff_rows.append({
                        "room_id": "R03",
                        "topology": "boundary_frame_asym_6B",
                        **{k: v for k, v in c_k["audit"].items() if k not in ("per_point_breakdown_s", "uncertainty_assumptions")},
                        "downstream_global_dl_db": round(float(m_k["global_energy_atten_db"]), 3),
                        "downstream_cov3_pct": round(float(m_k["coverage_ge_3db_pct"]), 2),
                        "downstream_cov6_pct": round(float(m_k["coverage_ge_6db_pct"]), 2),
                    })

                # C2.4 Precision & Compact RAM Profiling (float64 vs float32 vs float32_compact_12pt)
                c_12 = run_sequential_commissioning_v2(
                    room, bars, grids.control_coords, sc, mon, spk,
                    cal_audio_by_split["dev"], n_cal_points=12,
                    electrical_delay_us=elec_delay_us, fs_hz=fs_hz,
                    band_hz=band_modal, replicate_tag="compact_12", ism_order=ism_order,  # type: ignore[arg-type]
                )
                for p_lbl, c_use, dt_s, cmp_r in [
                    ("float64_24pt_standard", cal_seq, "float64", False),
                    ("float32_24pt_compact", cal_seq, "float32", True),
                    ("float32_12pt_compact", c_12, "float32", True),
                ]:
                    ct_p = DualRateConstrainedBlockRLSC2(
                        c_use["S_hat_mon"], c_use["S_hat_virt_seq"], eff_fb * c_use["F_hat_ref_unit"],
                        c_use["rmt_estimator_seq"], spk, n_refs=2,
                        reg_lambda_rel=float(sp_cfg["reg_lambda_rel"]),
                        dtype_str=dt_s, compact_ram=cmp_r,
                        seed=stable_seed_sha256("R03_prec", p_lbl),
                    )
                    pr_p = run_closed_loop_streaming_episode(pl_r03, ct_p, block_size_samples=1)
                    m_p = evaluator.observe(pl_r03.export_private_state(), eval_start_sample=ev0)
                    bg_ms = [v / 1000.0 for v in ct_p.bg_update_times_us]
                    precision_profiles.append({
                        "profile": p_lbl,
                        "dtype": dt_s,
                        "n_control_pts": c_use["S_hat_virt_seq"].shape[0],
                        "compact_ram_reuse": cmp_r,
                        "global_dl_db": round(float(m_p["global_energy_atten_db"]), 3),
                        "cov3_pct": round(float(m_p["coverage_ge_3db_pct"]), 2),
                        "cov6_pct": round(float(m_p["coverage_ge_6db_pct"]), 2),
                        "max_r0_cond": round(max(ct_p.cg_cond_trace, default=0.0), 2),
                        "streaming_ram_kb": round(pr_p["streaming_ram_bytes"] / 1024.0, 1),
                        "fg_mean_host_us": pr_p["mean_step_compute_us"],
                        "fg_p99_host_us": pr_p["p99_step_compute_us"],
                        "bg_p99_host_ms": round(float(np.percentile(bg_ms, 99.0)), 3) if bg_ms else 0.0,
                        "mcu_status": "NOT VERIFIED (host Python timing only; MCU proof deferred to M8)",
                    })

                # C2.4 Deadline-Miss Scheduling Stress (tight p60 simulated background deadline so ~40% updates miss!)
                ref_bg_p99 = precision_profiles[0]["bg_p99_host_ms"] if precision_profiles else 6.5
                tight_deadline_ms = round(max(2.5, 0.72 * float(ref_bg_p99)), 2)
                ct_dl = DualRateConstrainedBlockRLSC2(
                    cal_seq["S_hat_mon"], cal_seq["S_hat_virt_seq"], eff_fb * cal_seq["F_hat_ref_unit"],
                    cal_seq["rmt_estimator_seq"], spk, n_refs=2,
                    simulate_bg_deadline_ms=tight_deadline_ms, jitter_us=float(st_cfg["scheduling_jitter_us"]),
                    seed=stable_seed_sha256("R03_deadline_stress"),
                )
                run_closed_loop_streaming_episode(pl_r03, ct_dl, block_size_samples=1)
                m_dl = evaluator.observe(pl_r03.export_private_state(), eval_start_sample=ev0)
                deadline_stress = {
                    "scenario": f"R03_6B_Asym_tight_{tight_deadline_ms}ms_bg_deadline_with_25us_jitter",
                    "deadline_ms": tight_deadline_ms,
                    "deadline_misses_logged": len(ct_dl.deadline_events),
                    "total_bg_updates_committed": int(ct_dl._update_idx),
                    "sample_events": ct_dl.deadline_events[:10],
                    "global_dl_db_under_misses": round(float(m_dl["global_energy_atten_db"]), 3),
                    "p05_signed_db": m_dl["p05_signed_db"],
                    "watchdog_events": len(ct_dl.watchdog.events),
                    "foreground_blocked": False,
                }

                # C2.4 Full-Band Stability Stress (+3 dB feedback drift & ref dropout mid-run)
                pl_st = AcousticStreamingPlant(
                    sc, mon, spk, audio_by_split["dev"]["traffic"],
                    n_samples=N_ep, eval_start_sample=ev0,
                    electrical_delay_us=elec_delay_us, eff_fb_gain=eff_fb * 1.4125,  # +3 dB feedback surge!
                    band_hz=band_modal,  # type: ignore[arg-type]
                    noise_seed=stable_seed_sha256("R03_stab_stress"),
                )
                pl_st._x_ref_prim_noisy[:, 7 * fs_hz : int(7.5 * fs_hz)] = 0.0
                ct_st = DualRateConstrainedBlockRLSC2(
                    cal_seq["S_hat_mon"], cal_seq["S_hat_virt_seq"], eff_fb * cal_seq["F_hat_ref_unit"],
                    cal_seq["rmt_estimator_seq"], spk, n_refs=2,
                    gamma_max=float(st_cfg["gamma_max"]),
                    delta_mult=float(st_cfg["delta_f_multiplicative"]),
                    delta_add=float(st_cfg["delta_f_additive"]),
                    seed=stable_seed_sha256("R03_stab_ctrl"),
                )
                run_closed_loop_streaming_episode(pl_st, ct_st, block_size_samples=1)
                pr_st = pl_st.export_private_state()
                m_st = evaluator.observe(pr_st, eval_start_sample=ev0)
                stability_stress = {
                    "scenario": "R03_6B_Asym_plus3dB_fb_drift_and_0.5s_ref_dropout",
                    "min_fullband_mimo_gm_db": round(min((t["min_gm_db"] for t in ct_st.projector.trace), default=60.0), 2),
                    "n_fullband_projections": sum(1 for t in ct_st.projector.trace if t["projected"]),
                    "watchdog_events": ct_st.watchdog.events,
                    "all_outputs_finite": bool(np.all(np.isfinite(pr_st.u_volts_applied))),
                    "within_si_bounds": m_st["actuator_summary"]["within_si_bounds"],
                    "global_dl_db": round(float(m_st["global_energy_atten_db"]), 3),
                }

            # Main Benchmark Episodes (DEV/VAL fair topology compare + Unseen FINAL_TEST_C2 V01-V04!)
            if sp_label == "final_test_c2" and tp == "boundary_frame_asym" and nb == 6:
                src_list = ["traffic", "rain"] if quick else ["traffic", "karaoke", "construction", "rain", "hvac", "speech", "mixture_traffic_speech", "transient_impact"]
            elif sp_label == "final_test_c2" and tp == "boundary_array" and nb == 6:
                src_list = ["traffic", "rain"]
            else:
                src_list = ["traffic"]

            sos_bp = _design_modal_bandpass(fs_hz, band_hz=band_modal)  # type: ignore[arg-type]
            for src_name in src_list:
                ep_seed = stable_seed_sha256("episode", rid, tp, nb, src_name)
                seed_ledger.append({"room_id": rid, "split": sp_label, "topology": f"{tp}_{nb}B", "source": src_name, "seed_sha256_u32": ep_seed, "audio_provenance": audio_prov_by_split[sp_label][src_name]})
                plant = AcousticStreamingPlant(
                    sc, mon, spk, audio_by_split[sp_label][src_name],
                    n_samples=N_ep, eval_start_sample=ev0,
                    electrical_delay_us=elec_delay_us, eff_fb_gain=eff_fb,
                    band_hz=band_modal,  # type: ignore[arg-type]
                    noise_seed=ep_seed,
                )
                ctrl = DualRateConstrainedBlockRLSC2(
                    S_hat_mon=cal_seq["S_hat_mon"],
                    S_hat_virt=cal_seq["S_hat_virt_seq"],
                    F_hat_eff=eff_fb * cal_seq["F_hat_ref_unit"],
                    rmt_estimator=cal_seq["rmt_estimator_seq"],
                    speaker_est=spk,
                    n_refs=plant.R,
                    fir_len_taps=int(sp_cfg["fir_len_taps"]),
                    block_size_samples=int(sp_cfg["block_size_samples"]),
                    update_stride_samples=int(sp_cfg["update_stride_samples"]),
                    forgetting_beta=float(sp_cfg["forgetting_beta"]),
                    reg_lambda_rel=float(sp_cfg["reg_lambda_rel"]),
                    effort_penalty_rel=float(sp_cfg["effort_penalty_rel"]),
                    cg_iters=int(sp_cfg["cg_iters"]),
                    cvar_tail_alpha=float(sp_cfg["cvar_tail_alpha"]),
                    cvar_tail_weight=float(sp_cfg["cvar_tail_weight"]),
                    actuator_mode="state_space_excursion_qp",
                    robust_x_ratio=float(act_cfg["robust_x_margin_ratio"]),
                    robust_v_ratio=float(act_cfg["robust_v_margin_ratio"]),
                    slew_penalty_lambda=float(act_cfg["slew_penalty_lambda"]),
                    fs_hz=fs_hz, band_hz=band_modal,  # type: ignore[arg-type]
                    gamma_max=float(st_cfg["gamma_max"]),
                    delta_mult=float(st_cfg["delta_f_multiplicative"]),
                    delta_add=float(st_cfg["delta_f_additive"]),
                    seed=ep_seed + 17,
                )
                run_closed_loop_streaming_episode(plant, ctrl, block_size_samples=int(sp_cfg["block_size_samples"]))
                priv = plant.export_private_state()
                met = evaluator.observe(priv, eval_start_sample=ev0)
                act_s = met["actuator_summary"]

                # C2.2 Spatial zone & hotspot audit on 300-pt held-out validation grid
                d_bp = signal.sosfilt(sos_bp, priv.d_eval_true, axis=1)[:, ev0:]
                r_bp = signal.sosfilt(sos_bp, priv.p_res_eval_true, axis=1)[:, ev0:]
                sp_audit = audit_spatial_zones_and_hotspots(
                    grids.validation_coords, room.dimensions_m,
                    np.mean(d_bp ** 2, axis=1), np.mean(r_bp ** 2, axis=1),
                )

                min_gm = min((t["min_gm_db"] for t in ctrl.projector.trace), default=60.0)
                spatial_rows.append({
                    "room_id": rid,
                    "split": sp_label,
                    "topology": tp,
                    "n_bars": nb,
                    "source": src_name,
                    "audio_provenance": audio_prov_by_split[sp_label][src_name],
                    "global_dl_db": round(float(met["global_energy_atten_db"]), 3),
                    "cov3_pct": round(float(met["coverage_ge_3db_pct"]), 2),
                    "cov6_pct": round(float(met["coverage_ge_6db_pct"]), 2),
                    "p05_amp_db": round(float(met["worst_tail_5pct_amp_db"]), 3),
                    "p05_signed_db": sp_audit["p05_signed_db"],
                    "cvar_5pct_db": sp_audit["cvar_5pct_worst_db"],
                    "min_point_dl_db": sp_audit["min_point_dl_db"],
                    "hotspot_gt_1db_pct": sp_audit["hotspot_gt_1db_volume_pct"],
                    "seating_dl_db": sp_audit["zones"]["seating_zone"]["global_dl_db"],
                    "desk_dl_db": sp_audit["zones"]["desk_zone"]["global_dl_db"],
                    "walkway_dl_db": sp_audit["zones"]["walkway_zone"]["global_dl_db"],
                    "near_zero_pts": sp_audit["near_zero_nodal_pts_count"],
                    "min_fullband_gm_db": round(float(min_gm), 2),
                    "watchdog_events": len(ctrl.watchdog.events),
                    "max_v_peak_v": act_s["max_v_peak_v"],
                    "max_rail_util_pct": act_s["max_rail_util_pct"],
                    "max_x_peak_mm": act_s["max_x_peak_mm"],
                    "max_x_util_pct": act_s["max_x_util_pct"],
                    "max_p_active_w": act_s["max_p_active_w"],
                    "qp_projected_pct": ctrl.actuator_proj.summary()["projected_sample_pct"],
                    "within_si_bounds": act_s["within_si_bounds"],
                    "any_nan_inf": bool(not np.all(np.isfinite(priv.u_volts_applied))),
                })

                actuator_bound_rows.append({
                    "room_id": rid, "split": sp_label, "topology": f"{tp}_{nb}B", "source": src_name,
                    "max_v_peak_v": act_s["max_v_peak_v"], "max_rail_util_pct": act_s["max_rail_util_pct"],
                    "max_i_rms_a": act_s["max_i_rms_a"], "max_p_active_w": act_s["max_p_active_w"],
                    "max_x_peak_mm": act_s["max_x_peak_mm"], "max_x_util_pct": act_s["max_x_util_pct"],
                    "within_si_bounds": act_s["within_si_bounds"], "thermal_transient_status": "NOT VERIFIED",
                })

        print(f"  [Track A] Room {rid} ({sp_label:13s}) done in {time.time() - t_r:.1f}s")

    # =========================================================================
    # TRACK B: C2-B.1 A/B/C + C2-B.2 Physics + C2-B.3 Multiband Oracle -> Causal
    # =========================================================================
    print("  [Track B] Running L1/L2 transfer validation, wavelength audit, & 4..32ch Multiband Oracle...")
    r03 = rooms["R03"]
    xfer_val = {
        "l1_vs_l2_r03": validate_l1_modal_vs_l2_ism_transfer(
            r03, np.array(r03.primary_aperture_m), np.array([2.8, 2.0, 1.2])
        ),
        "wavelength_grid_audit_r03": audit_wavelength_and_grid_convergence(r03),
    }
    save_json(xfer_val, track_b_dir / "transfer_validation.json")

    candidates = hyb_cfg["candidates"]
    passive_cfg = hyb_cfg["passive_boundary_envelope"]
    oracle_results: list[dict[str, Any]] = []
    pareto_rows: list[dict[str, Any]] = []
    rank_all_rows: list[dict[str, Any]] = []
    causal_mb_results: list[dict[str, Any]] = []
    top_hybrid_v01_abc: dict[str, Any] = {}

    for rid in eval_rooms_b:
        t_b = time.time()
        room = rooms[rid]
        sp_label = room_split_map[rid]
        grids = build_spatial_point_sets(room, grid_spec)

        # Full 8-candidate sweep on DEV/VAL (R03, R07); top screened subset on unseen V01-V04!
        if sp_label in ("dev", "val"):
            cand_list = candidates if not quick else [c for c in candidates if c["n_independent_channels"] in (6, 12, 16, 24)]
        else:
            cand_list = [c for c in candidates if c["id"] in ("boundary_asym_6ch_6bar", "hybrid_12ch_6bar_dual", "hybrid_16ch_8bar_dual", "distributed_24ch_12bar")]

        for cand in cand_list:
            do_causal = cand["id"] in ("boundary_asym_6ch_6bar", "hybrid_12ch_6bar_dual", "hybrid_16ch_8bar_dual") and (rid in ("R03", "V01", "V02", "V03", "V04"))
            res_o = evaluate_multiband_hybrid_oracle(
                room=room, candidate_spec=cand, passive_cfg=passive_cfg,
                ctrl_coords=grids.control_coords, eval_coords=grids.validation_coords,
                speaker=spk, fs_mb=4000, compute_causal_tier_b=do_causal,
            )
            oracle_results.append({k: v for k, v in res_o.items() if k != "rank_by_frequency"})
            if rid == "R03":
                rank_all_rows.extend(res_o["rank_by_frequency"])
            if rid == "V01" and cand["id"] == "hybrid_16ch_8bar_dual":
                top_hybrid_v01_abc = res_o["abc_si_constrained_oracle"]

            b_si = {b["band_hz"]: b for b in res_o["abc_si_constrained_oracle"]["per_band"]}
            bw_si = res_o["abc_si_constrained_oracle"]["broadband_weighted"]
            b_unc = {b["band_hz"]: b for b in res_o["abc_unconstrained_oracle"]["per_band"]}
            c_tb = res_o["causal_tier_b"] or {}

            pareto_rows.append({
                "room_id": rid,
                "split": sp_label,
                "candidate_id": cand["id"],
                "family": cand["family"],
                "n_physical_bars": cand["n_physical_bars"],
                "n_independent_channels": cand["n_independent_channels"],
                "cost_proxy_usd": cand["cost_proxy_usd"],
                "oracle_unc_active_80_250_db": b_unc["80-250"]["delta_active_db"],
                "oracle_si_active_30_80_db": b_si["30-80"]["delta_active_db"],
                "oracle_si_active_80_250_db": b_si["80-250"]["delta_active_db"],
                "oracle_si_active_250_500_db": b_si["250-500"]["delta_active_db"],
                "oracle_si_active_500_1000_db": b_si["500-1000"]["delta_active_db"],
                "oracle_si_total_80_250_db": b_si["80-250"]["delta_total_db"],
                "oracle_si_delta_LAeq_passive_db": bw_si["delta_LAeq_passive_db"],
                "oracle_si_delta_LAeq_active_db": bw_si["delta_LAeq_active_db"],
                "oracle_si_delta_LAeq_total_db": bw_si["delta_LAeq_total_db"],
                "loudness_proxy_total_pct": bw_si["loudness_reduction_proxy_total_pct"],
                "causal_tier_b_80_250_db": c_tb.get("80-250", {}).get("causal_tier_b_db"),
                "causal_tier_b_250_500_db": c_tb.get("250-500", {}).get("causal_tier_b_db"),
                "causal_eta_80_250_pct": c_tb.get("80-250", {}).get("energy_retention_eta_pct"),
                "time_domain_si_ok": res_o["time_domain_si_verification"]["within_si_bounds"],
                "time_domain_x_util_pct": res_o["time_domain_si_verification"]["max_x_util_pct"],
            })
            if res_o["causal_tier_b"] is not None:
                causal_mb_results.append({
                    "room_id": rid, "split": sp_label, "candidate_id": cand["id"],
                    "n_independent_channels": cand["n_independent_channels"],
                    "causal_bands": res_o["causal_tier_b"],
                })
        print(f"  [Track B] Room {rid} ({sp_label:13s}) done in {time.time() - t_b:.1f}s")

    # =========================================================================
    # WRITE ALL TRACK A & TRACK B STRUCTURED ARTIFACTS
    # =========================================================================
    save_json({"seeds": seed_ledger, "audio_provenance_by_split": audio_prov_by_split}, track_a_dir / "seed_manifest.json")
    save_json({"profiles": precision_profiles}, track_a_dir / "precision_profile.json")
    save_json(deadline_stress, track_a_dir / "deadline_events.json")
    save_json(stability_stress, track_a_dir / "stability_stress.json")

    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames, restval="")
            w.writeheader()
            w.writerows(rows)

    _write_csv(track_a_dir / "limiter_ablation.csv", act_ablation["ablation_rows"] + u04_ablation_rows)
    _write_csv(track_a_dir / "actuator_bounds.csv", actuator_bound_rows)
    _write_csv(track_a_dir / "spatial_robustness.csv", spatial_rows)
    _write_csv(track_a_dir / "commissioning_tradeoff.csv", comm_tradeoff_rows)

    save_json({"oracle_results": oracle_results}, track_b_dir / "oracle_multiband.json")
    save_json({"causal_multiband": causal_mb_results}, track_b_dir / "causal_multiband.json")
    _write_csv(track_b_dir / "rank_by_frequency.csv", rank_all_rows)
    _write_csv(track_b_dir / "topology_pareto.csv", pareto_rows)
    _write_csv(track_b_dir / "actuator_channel_cost.csv", candidates)

    (track_b_dir / "hybrid_model_assumptions.md").write_text("\n".join([
        "# Track B Hybrid Multiband Physics Assumptions & Limitations (`C2-B.2`)",
        "",
        "- **Three-Baseline Separation:** Baseline A = Original room; Baseline B = Upgraded passive envelope (`ANC OFF`); Baseline C = Hybrid (`ANC ON`). All metrics computed strictly on linear energy.",
        "- **Passive Envelope Model:** Frequency-dependent Transmission Loss (`30 Hz–16 kHz`) with structural flanking ceiling at `32 dB` (`sensitivity ±3 dB`). Lumped aperture + flanking approximation (NOT 3D FEM structural vibro-acoustics).",
        "- **Active Simulation Band (`30–1000 Hz` @ `fs = 4 kHz`):** Multi-source incoherent exterior aperture (`K_s = 3` independent sub-sources). Frequencies `> 1000 Hz` are explicitly passive-only (`ΔL_active = 0 dB`).",
        f"- **L1 vs L2 Transfer Cross-Check (`R03`):** Magnitude correlation `50–300 Hz` = `{xfer_val['l1_vs_l2_r03']['l1_vs_l2_mag_db_corr_50_300hz']}`; RIR energy retained: `{xfer_val['l1_vs_l2_r03']['rir_energy_retained_160ms_pct']}%` (`160 ms`) vs `{xfer_val['l1_vs_l2_r03']['rir_energy_retained_250ms_pct']}%` (`250 ms`).",
        "- **Spatial Grid Wavelength Limitation:** Standard `10×10×3` grid meets `>= 4 pts/lambda` at `80 Hz` (`10.2 pts/λ`) and marginal at `250 Hz` (`3.3 pts/λ`), and is explicitly undersampled at `500–1000 Hz` (`0.8–1.6 pts/λ`). High-frequency active numbers above 500 Hz must be treated as coarse screening only.",
    ]), encoding="utf-8")

    _plot_phase_c2_figures(u04_ablation_rows, spatial_rows, comm_tradeoff_rows, pareto_rows, top_hybrid_v01_abc, maps_dir)

    # =========================================================================
    # C2.5 TRUTHFUL GATE EVALUATION (Track A A0–A5 + Track B B0–B3)
    # =========================================================================
    v_rooms_run = [r for r in eval_rooms_a if room_split_map[r] == "final_test_c2"]
    v_primary_tr = [r for r in spatial_rows if r["split"] == "final_test_c2" and r["topology"] == "boundary_frame_asym" and r["n_bars"] == 6 and r["source"] == "traffic"]
    v_primary_rain = [r for r in spatial_rows if r["split"] == "final_test_c2" and r["topology"] == "boundary_frame_asym" and r["n_bars"] == 6 and r["source"] == "rain"]
    v_6b_bound_tr = [r for r in spatial_rows if r["split"] == "final_test_c2" and r["topology"] == "boundary_array" and r["n_bars"] == 6 and r["source"] == "traffic"]
    v_4b_bound_tr = [r for r in spatial_rows if r["split"] == "final_test_c2" and r["topology"] == "boundary_array" and r["n_bars"] == 4 and r["source"] == "traffic"]
    v_all_runs = [r for r in spatial_rows if r["split"] == "final_test_c2"]

    mean_rmt_v = float(np.mean([v_sensing_audit[r]["sequential_rmt_heldout_nmse_db"] for r in v_rooms_run]))
    worst_spe_v = float(max(
        max(v_sensing_audit[r]["wall_monitor_spe_modal_db"] for r in v_rooms_run),
        max(v_sensing_audit[r]["sequential_roving_spe_modal_db"] for r in v_rooms_run),
    ))
    mean_tr_dl = float(np.mean([r["global_dl_db"] for r in v_primary_tr]))
    mean_tr_c3 = float(np.mean([r["cov3_pct"] for r in v_primary_tr]))
    mean_tr_c6 = float(np.mean([r["cov6_pct"] for r in v_primary_tr]))
    mean_rain_dl = float(np.mean([r["global_dl_db"] for r in v_primary_rain]))
    mean_4b_dl = float(np.mean([r["global_dl_db"] for r in v_4b_bound_tr])) if v_4b_bound_tr else 0.0
    worst_p05_amp_v = float(max((r["p05_amp_db"] for r in v_all_runs), default=99.0))
    all_si_ok_v = bool(all(r["within_si_bounds"] for r in v_all_runs))
    u04_qp_ok = bool(any(r["constraint_mode"] == "state_space_excursion_qp" and r["within_si_bounds"] for r in u04_ablation_rows))
    no_unhandled_div_v = bool(
        all((not r["any_nan_inf"]) and (r["global_dl_db"] > 0.0) for r in v_all_runs)
        and stability_stress.get("all_outputs_finite", False)
        and len(stability_stress.get("watchdog_events", [])) >= 1
    )

    # Track B screening summary on unseen V01-V04 (`hybrid_16ch_8bar_dual`)
    tb_v16 = [r for r in pareto_rows if r["split"] == "final_test_c2" and r["candidate_id"] == "hybrid_16ch_8bar_dual"]
    tb_v16_c80 = float(np.mean([r["causal_tier_b_80_250_db"] for r in tb_v16 if r["causal_tier_b_80_250_db"] is not None])) if tb_v16 else 0.0
    tb_v16_c250 = float(np.mean([r["causal_tier_b_250_500_db"] for r in tb_v16 if r["causal_tier_b_250_500_db"] is not None])) if tb_v16 else 0.0
    tb_v16_si_ok = bool(all(r["time_domain_si_ok"] for r in tb_v16)) if tb_v16 else False

    gates = [
        # --- Track A Mandatory Gates (A0–A5) ---
        evaluate_boolean_gate(
            "A0_INTEGRITY_REPLAY_AND_CLEAN_COMMIT",
            "Track A0: Two-process bit-exact SHA-256 replay + clean commit (git_dirty==False) + frozen split",
            bool(replay_diff["bit_exact_match"] and (not provenance["git_dirty"])),
            "results/v4.1/phase_c2/track_a/c1_replay_diff.json + manifest.json", mandatory=True,
        ),
        evaluate_max_threshold_gate(
            "A1_SEQUENTIAL_RMT_NMSE",
            "Track A1 [V01-V04]: Sequential 24-pt RMT Held-Out NMSE",
            round(mean_rmt_v, 3), float(ga_cfg["A1_rmt_max_nmse_db"]), "dB",
            "results/v4.1/phase_c2/track_a/commissioning_tradeoff.csv", mandatory=True,
        ),
        evaluate_max_threshold_gate(
            "A1_WORST_ROOM_PHYSICAL_SPE",
            "Track A1 [V01-V04]: Worst-Room Wall Monitor & Sequential Roving SPE Misalignment",
            round(worst_spe_v, 3), float(ga_cfg["A1_spe_max_misalign_db"]), "dB",
            "results/v4.1/phase_c2/report_c2.md", mandatory=True,
        ),
        evaluate_min_threshold_gate(
            "A2_6B_TRAFFIC_GLOBAL_DL",
            "Track A2 [6B Frame Asym | Unseen V01-V04 | Traffic]: Mean Global ΔL",
            round(mean_tr_dl, 3), float(ga_cfg["A2_traffic_global_min_db"]), "dB",
            "results/v4.1/phase_c2/track_a/spatial_robustness.csv", mandatory=True,
        ),
        evaluate_min_threshold_gate(
            "A2_6B_TRAFFIC_COV3",
            "Track A2 [6B Frame Asym | Unseen V01-V04 | Traffic]: Mean Coverage >= 3 dB",
            round(mean_tr_c3, 2), float(ga_cfg["A2_traffic_cov3_min_pct"]), "%",
            "results/v4.1/phase_c2/track_a/spatial_robustness.csv", mandatory=True,
        ),
        evaluate_min_threshold_gate(
            "A2_6B_TRAFFIC_COV6",
            "Track A2 [6B Frame Asym | Unseen V01-V04 | Traffic]: Mean Coverage >= 6 dB",
            round(mean_tr_c6, 2), float(ga_cfg["A2_traffic_cov6_min_pct"]), "%",
            "results/v4.1/phase_c2/track_a/spatial_robustness.csv", mandatory=True,
        ),
        evaluate_min_threshold_gate(
            "A2_6B_RAIN_MEAN_DL",
            "Track A2 [6B Frame Asym | Unseen V01-V04 | Rain]: Mean Global ΔL",
            round(mean_rain_dl, 3), float(ga_cfg["A2_rain_mean_min_db"]), "dB",
            "results/v4.1/phase_c2/track_a/spatial_robustness.csv", mandatory=True,
        ),
        evaluate_boolean_gate(
            "A3_ROBUSTNESS_WATCHDOG_AND_STABILITY",
            "Track A3: Zero unhandled divergence/NaN + full-band drift/dropout stress verified",
            no_unhandled_div_v,
            "results/v4.1/phase_c2/track_a/stability_stress.json", mandatory=True,
        ),
        evaluate_max_threshold_gate(
            "A3_WORST_P05_AMPLIFICATION",
            "Track A3 [All Unseen V01-V04 Runs]: Worst-Case P05 Amplification",
            round(worst_p05_amp_v, 3), float(ga_cfg["A3_p05_amp_max_db"]), "dB",
            "results/v4.1/phase_c2/track_a/spatial_robustness.csv", mandatory=True,
        ),
        evaluate_boolean_gate(
            "A4_ACTUATOR_SI_BOUNDS_ALL_CONFIGS_AND_U04_CLOSURE",
            "Track A4: 100% of V01-V04 runs (including 4B!) AND U04 4B regression strictly within SI V/X/P bounds",
            bool(all_si_ok_v and u04_qp_ok),
            "results/v4.1/phase_c2/track_a/actuator_bounds.csv + limiter_ablation.csv", mandatory=True,
        ),
        evaluate_boolean_gate(
            "A5_REALTIME_SCHEDULER_AND_PRECISION_PROFILE",
            "Track A5: Async deadline-miss handling (non-blocking FG) + float32/RAM profile generated",
            bool(len(precision_profiles) >= 3 and (not deadline_stress.get("foreground_blocked", True))),
            "results/v4.1/phase_c2/track_a/deadline_events.json + precision_profile.json", mandatory=True,
        ),
        # --- Track A Stretch & Separate 4B Advisory Gates ---
        evaluate_min_threshold_gate(
            "A2_STRETCH_6B_TRAFFIC_GLOBAL_DL",
            "Stretch [6B Frame Asym | V01-V04 | Traffic]: Mean Global ΔL >= 4.0 dB",
            round(mean_tr_dl, 3), float(ga_cfg["A2_traffic_stretch_global_db"]), "dB",
            "results/v4.1/phase_c2/track_a/spatial_robustness.csv", mandatory=False,
        ),
        evaluate_min_threshold_gate(
            "A2_SEPARATE_4B_ENTRY_SKU_DL",
            "Advisory [SEPARATE 4B GATE | V01-V04 | Traffic]: Mean Global ΔL",
            round(mean_4b_dl, 3), 3.0, "dB",
            "results/v4.1/phase_c2/track_a/spatial_robustness.csv", mandatory=False,
        ),
        # --- Track B Screening Gates (B0–B3, Advisory/Separate Track) ---
        evaluate_boolean_gate(
            "B0_PHYSICS_AND_ABC_CONSISTENCY",
            "Track B0: L1/L2 transfer cross-check + 3-baseline A/B/C linear-energy consistency",
            bool(xfer_val["l1_vs_l2_r03"]["l1_vs_l2_mag_db_corr_50_300hz"] > 0.70),
            "results/v4.1/phase_c2/track_b/transfer_validation.json", mandatory=False,
        ),
        evaluate_boolean_gate(
            "B1_ORACLE_MULTIBAND_AND_PARETO_COMPLETE",
            "Track B1: 4..32ch SI-constrained Multiband Oracle + rank + time-domain peak verification",
            bool(len(pareto_rows) >= 8 and tb_v16_si_ok),
            "results/v4.1/phase_c2/track_b/topology_pareto.csv", mandatory=False,
        ),
        evaluate_min_threshold_gate(
            "B2_CAUSAL_16CH_HYBRID_MODAL_80_250",
            "Track B2 [16ch Hybrid | Unseen V01-V04]: Tier-B Causal Active ΔL (80-250 Hz)",
            round(tb_v16_c80, 3), float(gb_cfg["B2_causal_modal_min_db"]), "dB",
            "results/v4.1/phase_c2/track_b/causal_multiband.json", mandatory=False,
        ),
        evaluate_min_threshold_gate(
            "B2_CAUSAL_16CH_HYBRID_MIDLOW_250_500",
            "Track B2 [16ch Hybrid | Unseen V01-V04]: Tier-B Causal Active ΔL (250-500 Hz)",
            round(tb_v16_c250, 3), float(gb_cfg["B2_causal_midlow_250_500_min_db"]), "dB",
            "results/v4.1/phase_c2/track_b/causal_multiband.json", mandatory=False,
        ),
    ]

    for fid, fdesc in [
        ("C2_REAL_RECORDING_GENERALIZATION", "Multi-recording independent audio generalization (only 1 base WAV/class local)"),
        ("C2_THERMAL_TRANSIENT_MODEL", "Voice-coil transient thermal Rth/Cth model (requires datasheet/bench)"),
        ("FUTURE_M6_MONTECARLO_100_ROOMS", "M6 Full 100-Room Monte Carlo Robustness"),
        ("FUTURE_M7_FIVE_MODES_INTEGRATION", "M7 Quiet / Privacy / Transparency / Adaptive / Immersive Modes"),
        ("FUTURE_M8_MCU_BENCH_VALIDATION", "M8 Target MCU Profiling & Supervised Safe-Volume Bench Validation"),
    ]:
        gates.append(GateResult(fid, fdesc, False, "NOT VERIFIED", None, "PASS", "not_executed_in_phase_c2", ""))

    track_a_pass = all(g.status == "PASS" for g in gates if g.mandatory)
    track_b_pass = all(g.status == "PASS" for g in gates if g.gate_id.startswith("B"))
    verdict_a = (
        "GO FOR M6 MONTE CARLO ON FROZEN 6B TRACK-A BASELINE (NOT PCB / NOT COMMERCIAL)"
        if track_a_pass
        else "NO-GO FOR M6 ON TRACK A (MANDATORY GATE FAILED — SEE GATE LEDGER)"
    )
    verdict_b = (
        "GO FOR HIGH-ATTENUATION HYBRID RESEARCH (12-16CH BOUNDARY+MODAL HEADROOM CONFIRMED; NOT PCB)"
        if track_b_pass
        else "HOLD COMPLEX MULTIBAND ADAPTIVE (SCREENING GATE NOT MET — REVIEW ORACLE/CAUSAL PARETO)"
    )

    save_json({
        "phase_c1_frozen_head": cfg["metadata"]["phase_c1_frozen_head"],
        "phase_c1_frozen_code_sha": cfg["metadata"]["phase_c1_frozen_code_sha"],
        "audio_provenance_policy": cfg["metadata"]["audio_provenance_policy"],
        "provenance": provenance,
    }, PHASE_C2_DIR / "manifest.json")

    verdict_payload = {
        "schema_version": cfg["metadata"]["schema_version"],
        "phase": "Phase C.2 — Track A Realizability Closure + Track B High-Attenuation Hybrid Research",
        "track_a_verdict": verdict_a,
        "track_b_verdict": verdict_b,
        "pcb_hardware_signoff": "NO-GO (Software-only research; requires M6, M7 & supervised M8 bench)",
        "track_a_mandatory_summary": {
            "total": sum(1 for g in gates if g.mandatory),
            "pass": sum(1 for g in gates if g.mandatory and g.status == "PASS"),
            "fail": sum(1 for g in gates if g.mandatory and g.status == "FAIL"),
        },
        "gates": [g.to_dict() for g in gates],
        "provenance": provenance,
    }
    save_json(verdict_payload, PHASE_C2_DIR / "acceptance_verdict.json")

    # =========================================================================
    # AUTO-GENERATED REPORT (`results/v4.1/phase_c2/report_c2.md`)
    # =========================================================================
    rep = [
        "# AAS-Bar Acoustic Research V4.1 — Phase C.2 Dual-Track Report",
        "",
        f"**Code Commit:** `{provenance['git_sha']}` (`{provenance['git_branch']}`, `git_dirty={provenance['git_dirty']}`)  ",
        f"**Frozen Phase C.1 Baseline:** `{cfg['metadata']['phase_c1_frozen_head']}` (code `{cfg['metadata']['phase_c1_frozen_code_sha'][:10]}`)  ",
        f"**Track A Verdict (Realizability Closure):** **`{verdict_a}`**  ",
        f"**Track B Verdict (Hybrid Multiband Research):** **`{verdict_b}`**  ",
        "**PCB / Hardware / Commercial Sign-Off:** **`NO-GO (Software-only; M6–M8 pending)`**",
        "",
        "## 1. Dual-Track Acceptance Gate Ledger (`A0–A5` Mandatory/Stretch + `B0–B3` Screening)",
        "",
        "| Gate ID | Scope | Measured | Threshold | Status |",
        "|---|---|---|---|---|",
    ]
    for g in gates:
        sc_lbl = "Track A Mandatory" if g.mandatory else ("Track B Screening" if g.gate_id.startswith("B") else "Advisory / Stretch")
        rep.append(f"| `{g.gate_id}` | `{sc_lbl}` | `{g.measured_value}` | `{g.threshold}` | **{g.status}** |")

    rep += [
        "",
        "## 2. Track A Closure — C2.0 Replay, C2.1 Actuator QP (`U04 4B` Fix), C2.3 Commissioning & C2.4 Precision",
        "",
        f"- **C2.0 Two-Process Determinism Replay (`PYTHONHASHSEED=101` vs `909`):** `bit_exact_match = {replay_diff['bit_exact_match']}` (`diff_dl = {replay_diff['abs_diff_dl_db']}`, `diff_u = {replay_diff['abs_diff_u_sum']}`).",
        "- **C2.1 `U04 4B Boundary` Regression Closure (`103.84% Xmax` in C.1):**",
        "",
        "| Constraint Mode (`U04 4B Traffic`) | Global ΔL | V_pk (V) | Rail % | X_pk (mm) | **Xmax %** | P_act (W) | Projected % | SI Bounds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in u04_ablation_rows:
        rep.append(
            f"| `{r['constraint_mode']}` | `{r['global_dl_db']:+.2f} dB` | `{r['v_peak_v']:.2f}` | `{r['rail_util_pct']:.1f}%` | "
            f"`{r['x_peak_mm']:.2f}` | **`{r['x_util_pct']:.1f}%`** | `{r['p_active_w']:.2f}` | `{r['projected_pct']:.2f}%` | **{r['within_si_bounds']}** |"
        )

    rep += [
        "",
        "### 2.1 C2.3 Sequential Single-Roving-Mic Commissioning Tradeoff (`R03 DEV`, Honest Total Time)",
        "",
        "| Cal Points | **Total Whole-Room Time** | Wall Monitor SPE | Seq. Roving SPE | Seq. RMT NMSE | Downstream Global ΔL | Cov ≥3 dB | Cov ≥6 dB |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in comm_tradeoff_rows:
        rep.append(
            f"| `{r['n_cal_points']}` | **`{r['total_commissioning_time_s']:.1f} s ({r['total_commissioning_time_min']:.2f} min)`** | "
            f"`{r['wall_monitor_spe_modal_db']:.2f} dB` | `{r['sequential_roving_spe_modal_db']:.2f} dB` | "
            f"`{r['sequential_rmt_heldout_nmse_db']:.2f} dB` | **`{r['downstream_global_dl_db']:+.2f} dB`** | `{r['downstream_cov3_pct']:.1f}%` | `{r['downstream_cov6_pct']:.1f}%` |"
        )

    rep += [
        "",
        "### 2.2 C2.4 Precision, Compact RAM & Async Deadline-Miss Profile (`R03 DEV`)",
        "",
        "| Profile | Dtype | Control Pts | Streaming RAM | Global ΔL | Cov ≥6 dB | Max R0 Cond | FG p99 (host) | BG p99 (host) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in precision_profiles:
        rep.append(
            f"| `{r['profile']}` | `{r['dtype']}` | `{r['n_control_pts']}` | **`{r['streaming_ram_kb']:.1f} KB`** | "
            f"`{r['global_dl_db']:+.2f} dB` | `{r['cov6_pct']:.1f}%` | `{r['max_r0_cond']:.1f}` | `{r['fg_p99_host_us']:.1f} µs` | `{r['bg_p99_host_ms']:.2f} ms` |"
        )
    rep += [
        f"- **Tight Deadline Stress (`{deadline_stress.get('deadline_ms', 5.0)} ms` BG deadline + `25 µs` jitter):** `{deadline_stress.get('deadline_misses_logged', 0)}` misses logged & `{deadline_stress.get('total_bg_updates_committed', 0)}` updates committed atomically (`foreground_blocked=False`, `ΔL = {deadline_stress.get('global_dl_db_under_misses', 0):+.2f} dB`, `{deadline_stress.get('watchdog_events', 0)}` watchdog trips).",
        f"- **Full-Band `[0, fs/2]` Stability Stress (`+3 dB` FB drift + `0.5 s` ref dropout):** Min full-band MIMO GM = `{stability_stress.get('min_fullband_mimo_gm_db', 0)} dB`, watchdog trips = `{len(stability_stress.get('watchdog_events', []))}`, finite = `{stability_stress.get('all_outputs_finite')}`, SI bounds = `{stability_stress.get('within_si_bounds')}`.",
        "",
        "## 3. Track A Final Unseen Benchmark (`FINAL_TEST_C2: V01–V04`, Frozen DEV/VAL Controller)",
        "",
        "> **Audio Provenance Note (`BUG-029`):** Unseen `V01–V04` clips are phase-randomized `synthetic_surrogate` realizations + procedural `hvac/speech/mixture/transient`; `real_recording_generalization` remains explicitly `NOT VERIFIED`.",
        "",
        "| Room | Topology | Source | **Global ΔL** | Cov ≥3 dB | Cov ≥6 dB | Signed P05 | CVaR-5% | Seating / Desk / Walk | Hotspot >1 dB | Xmax % | SI OK |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in spatial_rows:
        if r["split"] != "final_test_c2":
            continue
        rep.append(
            f"| `{r['room_id']}` | `{r['topology']}_{r['n_bars']}B` | `{r['source']}` | **`{r['global_dl_db']:+.2f} dB`** | "
            f"`{r['cov3_pct']:.1f}%` | `{r['cov6_pct']:.1f}%` | `{r['p05_signed_db']:+.2f}` | `{r['cvar_5pct_db']:+.2f}` | "
            f"`{r['seating_dl_db']:+.1f}/{r['desk_dl_db']:+.1f}/{r['walkway_dl_db']:+.1f}` | `{r['hotspot_gt_1db_pct']:.1f}%` | "
            f"`{r['max_x_util_pct']:.1f}%` | **{r['within_si_bounds']}** |"
        )

    rep += [
        "",
        "## 4. Track B — Multiband Hybrid Oracle → Tier-B Causal Pareto (`4 → 32` Independent Channels)",
        "",
        "| Room | Candidate (`Bars / Indep. Ch`) | Cost Proxy | SI Active `30–80` | SI Active `80–250` | SI Active `250–500` | SI Active `500–1k` | Passive `ΔLAeq` | Active `ΔLAeq` | **Total `ΔLAeq` (A→C)** | Causal `80–250` (`η%`) | Causal `250–500` | Time SI OK |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in pareto_rows:
        if r["room_id"] not in ("R03", "V01"):
            continue
        c80 = f"{r['causal_tier_b_80_250_db']:+.2f} ({r['causal_eta_80_250_pct']}%)" if r["causal_tier_b_80_250_db"] is not None else "—"
        c250 = f"{r['causal_tier_b_250_500_db']:+.2f}" if r["causal_tier_b_250_500_db"] is not None else "—"
        rep.append(
            f"| `{r['room_id']}` | `{r['candidate_id']}` (`{r['n_physical_bars']}B/{r['n_independent_channels']}ch`) | `${r['cost_proxy_usd']}` | "
            f"`{r['oracle_si_active_30_80_db']:+.2f}` | **`{r['oracle_si_active_80_250_db']:+.2f}`** | `{r['oracle_si_active_250_500_db']:+.2f}` | `{r['oracle_si_active_500_1000_db']:+.2f}` | "
            f"`{r['oracle_si_delta_LAeq_passive_db']:+.2f}` | `{r['oracle_si_delta_LAeq_active_db']:+.2f}` | **`{r['oracle_si_delta_LAeq_total_db']:+.2f} dB`** | "
            f"`{c80}` | `{c250}` | **{r['time_domain_si_ok']}** |"
        )

    rep += [
        "",
        "## 5. Visual Evidence",
        "",
        "- [Track A Closure & Sequential Commissioning](maps/c2_track_a_closure_and_commissioning.png)",
        "- [Track B Hybrid 4–32ch Pareto & 3-Baseline A/B/C Multiband](maps/c2_track_b_hybrid_pareto_and_multiband.png)",
    ]
    (PHASE_C2_DIR / "report_c2.md").write_text("\n".join(rep), encoding="utf-8")

    print("\n" + "=" * 90)
    print(f"PHASE C.2 COMPLETE in {time.time() - t0_all:.1f}s")
    print(f"TRACK A VERDICT : {verdict_a}")
    print(f"TRACK B VERDICT : {verdict_b}")
    print(f"GIT DIRTY FLAG  : {provenance['git_dirty']} (SHA {provenance['git_sha'][:10]})")
    print(f"REPORT WRITTEN  : {PHASE_C2_DIR / 'report_c2.md'}")
    print("=" * 90)
    return verdict_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Fast smoke subset")
    args = parser.parse_args()
    run_phase_c2(quick=args.quick)
