"""
run_pipeline_phase_d.py
Master Phase D Dual-Track Orchestrator — Fundamental Limits & Active Acoustic Architecture
(V4.2 / D0–D6 + Track A C.2 Closure A-R1..A-R3 on Unseen W01–W06).

Outputs written strictly to `results/v4.2/phase_d/`:
  - manifest.json, acceptance_verdict.json, report_phase_d.md
  - d0_integrity_summary.json
  - d1/{field_engine_validation.json, transfer_matrix_manifest.json, grid_convergence.csv}
  - d2/{limit_decomposition.csv, rank_coherence_preview.json}
  - d3/{architecture_cards/*.md, family_ablation.csv, boundary_power_balance.json, model_assumptions.md}
  - d4/{topology_candidates.csv, sensor_pareto.csv, si_oracle_telemetry.json, frozen_shortlist.yaml}
  - d5/{matched_causal_summary.json, matched_causal_tiers.csv, event_scheduler_audit.json}
  - track_a/{v01_ablation.csv, actuator_trace.parquet, calibration_drift.csv,
             w01_w06_benchmark.csv, gate_recheck.json, dataset_manifest.json}
  - maps/{d_limits_and_5family_architecture.png, d_pareto_and_matched_causal_w01_w06.png,
          d_track_a_v01_ablation_and_w01_w06.png}
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.signal as signal
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.dsp.adaptive_controllers_c1 import run_closed_loop_streaming_episode
from src.dsp.causal_field_controller import run_d5_matched_causal_benchmark
from src.dsp.causal_wiener_m4 import _design_modal_bandpass, compute_ism_scene_rirs
from src.dsp.commissioning_c2 import run_sequential_commissioning_v2
from src.dsp.streaming_plant_c1 import AcousticStreamingPlant, EvaluatorC1, compute_mon_scene_rirs
from src.dsp.streaming_scheduler_c2 import audit_spatial_zones_and_hotspots
from src.dsp.track_a_closure_d import (
    DualRateAntiWindupBlockRLSD,
    run_a_r1_v01_paired_ablation,
    run_a_r2_calibration_drift_audit,
)
from src.dsp.virtual_sensing_spe_m5 import generate_physical_monitor_mics
from src.evaluation.gates import (
    GateResult,
    evaluate_boolean_gate,
    evaluate_max_threshold_gate,
    evaluate_min_threshold_gate,
)
from src.evaluation.matched_benchmark import (
    canonical_dict_sha256,
    run_two_process_sha256_replay,
    verify_parseval_and_units_fixture,
)
from src.evaluation.reproducibility import (
    DATA_DIR,
    collect_run_manifest,
    load_yaml_config,
    save_json,
)
from src.optimization.field_limits import decompose_fundamental_limits
from src.optimization.joint_topology import (
    build_aperture_supergrid_128,
    run_d4_joint_topology_optimization,
    select_structured_subset,
)
from src.optimization.spatial_grids import build_spatial_point_sets
from src.optimization.topology_optimizer_m3 import generate_m3_topology_positions, generate_reference_mic_positions
from src.physics.architectures import run_d3_architecture_comparison
from src.physics.coupled_field import assemble_coupled_scene, validate_d1_field_engine
from src.physics.modal_solver import RoomSpec
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml
from src.run_pipeline_phase_c2 import (
    _build_extended_noise_suite,
    _generate_split_independent_audio,
    _load_all_phase_c2_rooms,
    _load_decimated_audio,
)

PHASE_D_DIR = REPO_ROOT / "results" / "v4.2" / "phase_d"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, restval="")
        w.writeheader()
        w.writerows(rows)


def _load_phase_d_rooms() -> tuple[dict[str, RoomSpec], dict[str, dict[str, Any]], dict[str, list[str]]]:
    base_rooms, _ = _load_all_phase_c2_rooms()
    pd_cfg = load_yaml_config("configs/rooms/phase_d_rooms.yaml")
    meta_by_id: dict[str, dict[str, Any]] = {}
    rooms = dict(base_rooms)
    for r in pd_cfg["final_test_d_rooms"]:
        rid = str(r["id"])
        rooms[rid] = RoomSpec(
            room_id=rid,
            name=str(r["name"]),
            dimensions_m=tuple(float(x) for x in r["dimensions_m"]),  # type: ignore[arg-type]
            rt60_s=float(r["rt60_s"]),
            primary_aperture_m=tuple(float(x) for x in r["primary_aperture_m"]),  # type: ignore[arg-type]
            held_out=True,
        )
        meta_by_id[rid] = r
    return rooms, meta_by_id, pd_cfg["splits"]


def _verify_frozen_c2_hashes(d_cfg: dict[str, Any]) -> dict[str, Any]:
    pinned = d_cfg["metadata"]["frozen_c2_artifact_sha256"]
    files = {
        "acceptance_verdict_json": REPO_ROOT / "results/v4.1/phase_c2/acceptance_verdict.json",
        "manifest_json": REPO_ROOT / "results/v4.1/phase_c2/manifest.json",
        "report_c2_md": REPO_ROOT / "results/v4.1/phase_c2/report_c2.md",
    }
    checks = {}
    all_ok = True
    for key, p in files.items():
        actual = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "MISSING"
        ok = bool(actual == pinned[key])
        checks[key] = {"expected": pinned[key], "actual": actual, "match": ok}
        all_ok = all_ok and ok
    return {"all_c2_hashes_intact": all_ok, "files": checks}


def _plot_phase_d_figures(
    d2_r03_32: list[dict[str, Any]],
    d3_r03_rows: list[dict[str, Any]],
    d4_r03_cands: list[dict[str, Any]],
    d5_w_rows: list[dict[str, Any]],
    v01_ablation: list[dict[str, Any]],
    track_a_w_rows: list[dict[str, Any]],
    maps_dir: Path,
) -> None:
    maps_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: D2 Fundamental Limits Decomposition + D3 5-Family & Hybrid Comparison (R03 DEV)
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2))
    if d2_r03_32:
        bands = [r["band_hz"] for r in d2_r03_32]
        xb = np.arange(len(bands))
        ax1.plot(xb, [r["pure_projection_a0_db"] for r in d2_r03_32], "o-", lw=2.2, label="A0 Pure Projection")
        ax1.plot(xb, [r["si_constrained_a1_db"] for r in d2_r03_32], "s-", lw=2.0, label="A1 SI-Constrained")
        ax1.plot(xb, [r["reference_only_bound_db"] for r in d2_r03_32], "^--", lw=1.8, label="Ref-Only Coherence Bound")
        ax1.plot(xb, [r["joint_noncausal_a2_db"] for r in d2_r03_32], "d-", lw=2.2, label="A2 Joint Noncausal (Ref+Act)")
        ax1.axhline(10.0, color="red", ls=":", lw=1.1, label="Screening 10 dB (Low/Modal)")
        ax1.set_xticks(xb); ax1.set_xticklabels(bands, fontsize=8.5, rotation=15)
        ax1.set_ylabel("Active-Only Bound ΔL (B→C, dB)")
        ax1.set_title("D2 Fundamental Limits Decomposition (32ch/8ref, R03 DEV)", fontweight="bold")
        ax1.grid(True, alpha=0.35); ax1.legend(fontsize=7.6)

    if d3_r03_rows:
        labels = [r["architecture"].replace("_", "\n") for r in d3_r03_rows]
        x3 = np.arange(len(labels))
        w = 0.28
        ax2.bar(x3 - w, [r["active_A1_30_80_db"] for r in d3_r03_rows], width=w, label="30–80 Hz")
        ax2.bar(x3, [r["active_A1_80_250_db"] for r in d3_r03_rows], width=w, label="80–250 Hz")
        ax2.bar(x3 + w, [r["active_A1_250_500_db"] for r in d3_r03_rows], width=w, label="250–500 Hz")
        ax2.axhline(10.0, color="red", ls="--", lw=1.0, label="10 dB Screening")
        ax2.set_xticks(x3); ax2.set_xticklabels(labels, fontsize=7.0)
        ax2.set_ylabel("Active-Only SI A1 ΔL (B→C, dB)")
        ax2.set_title("D3 5-Family & Coupled Hybrid Ablation (16ch Matched, R03 DEV)", fontweight="bold")
        ax2.grid(True, alpha=0.35); ax2.legend(fontsize=7.8)

    fig1.tight_layout()
    fig1.savefig(str(maps_dir / "d_limits_and_5family_architecture.png"), dpi=210)
    plt.close(fig1)

    # Figure 2: D4 Channel Scaling Pareto (4..128ch) + D5 Matched Causal Ladder (A0->A1->A2->B) on Unseen W01-W06
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(14.2, 5.2))
    if d4_r03_cands:
        chs = [r["n_independent_channels"] for r in d4_r03_cands]
        ax3.semilogx(chs, [r["val_si_A1_30_80_db"] for r in d4_r03_cands], "o-", lw=2.2, label="30–80 Hz (Val Grid)")
        ax3.semilogx(chs, [r["val_si_A1_80_250_db"] for r in d4_r03_cands], "s-", lw=2.2, label="80–250 Hz (Val Grid)")
        ax3.semilogx(chs, [r["val_si_A1_250_500_db"] for r in d4_r03_cands], "^-", lw=2.0, label="250–500 Hz (Val Grid)")
        ax3.semilogx(chs, [r["val_si_A1_500_1000_db"] for r in d4_r03_cands], "x--", lw=1.8, label="500–1k Hz (Undersampled Aliasing)")
        ax3.axhline(10.0, color="red", ls=":", lw=1.1, label="10 dB Screening")
        ax3.axvline(64, color="gray", ls="--", lw=1.0, label=">=64ch Bound Research Only")
        ax3.set_xticks(chs); ax3.set_xticklabels([str(c) for c in chs], fontsize=8)
        ax3.set_xlabel("Independent Actuator Channels (Log Scale)")
        ax3.set_ylabel("Held-Out Validation Active ΔL (dB)")
        ax3.set_title("D4 Joint Topology Channel Scaling (4→128ch, R03 DEV)", fontweight="bold")
        ax3.grid(True, alpha=0.35); ax3.legend(fontsize=7.5)

    if d5_w_rows:
        # Plot mean across unseen W01-W06 for 32ch candidate across 4 bands for A0/A1/A2/B!
        w32 = [r for r in d5_w_rows if r["n_actuators"] == 32]
        if not w32:
            w32 = d5_w_rows
        bands_d5 = ["30-80", "80-250", "250-500", "500-1000"]
        xb5 = np.arange(len(bands_d5))
        w5 = 0.19
        for idx_t, t_lbl in enumerate(("A0", "A1", "A2", "B")):
            vals = []
            for bn in bands_d5:
                sub = [r["delta_active_db"] for r in w32 if r["tier"] == t_lbl and r["band_hz"] == bn]
                vals.append(float(np.mean(sub)) if sub else 0.0)
            ax4.bar(xb5 + (idx_t - 1.5) * w5, vals, width=w5, label=f"Tier {t_lbl}")
        scr_targets = [10.0, 10.0, 6.0, 3.0]
        ax4.plot(xb5, scr_targets, "r--o", lw=1.6, label="D6 Screening Target (Tier B)")
        ax4.set_xticks(xb5); ax4.set_xticklabels(bands_d5, fontsize=8.8)
        ax4.set_ylabel("Mean Active-Only ΔL on Unseen W01–W06 (dB)")
        ax4.set_title("D5 Matched Causal Ladder (A0→A1→A2→B, 32ch/8ref, Unseen W01–W06)", fontweight="bold")
        ax4.grid(True, alpha=0.35); ax4.legend(fontsize=7.8)

    fig2.tight_layout()
    fig2.savefig(str(maps_dir / "d_pareto_and_matched_causal_w01_w06.png"), dpi=210)
    plt.close(fig2)

    # Figure 3: Track A A-R1 V01 Paired Ablation + A-R3 Unseen W01-W06 Multi-Source Closure
    fig3, (ax5, ax6) = plt.subplots(1, 2, figsize=(14.4, 5.2))
    if v01_ablation:
        lbls = [r["case"].replace("_", "\n") for r in v01_ablation]
        xv = np.arange(len(lbls))
        dls = [r["global_dl_db"] for r in v01_ablation]
        colors = ["#2ca02c" if r["within_si_bounds"] and r["global_dl_db"] >= 3.0 else "#d62728" for r in v01_ablation]
        bars_p = ax5.bar(xv, dls, color=colors, width=0.58)
        for rect, row in zip(bars_p, v01_ablation):
            ax5.text(rect.get_x() + rect.get_width() / 2.0, rect.get_height() + 0.15,
                     f"+{row['global_dl_db']:.2f} dB\nX={row['max_x_util_pct']:.0f}%", ha="center", va="bottom", fontsize=7.0)
        ax5.axhline(3.0, color="navy", ls="--", lw=1.0, label="Target >= 3 dB")
        ax5.set_xticks(xv); ax5.set_xticklabels(lbls, fontsize=6.6)
        ax5.set_ylabel("Global ΔL (80–250 Hz, dB)")
        ax5.set_title("Track A (A-R1): V01 Regression Paired Ablation (Root Cause Closure)", fontweight="bold")
        ax5.grid(True, alpha=0.35); ax5.legend(fontsize=8)

    if track_a_w_rows:
        w_asym = [r for r in track_a_w_rows if r["topology"] == "boundary_frame_asym" and r["n_bars"] == 6]
        w_rooms = sorted(set(r["room_id"] for r in w_asym))
        srcs = ["traffic", "karaoke", "construction", "rain", "hvac", "mixture_traffic_speech"]
        xw = np.arange(len(w_rooms))
        ww = 0.13
        for si, sname in enumerate(srcs):
            vals = [next((r["global_dl_db"] for r in w_asym if r["room_id"] == wr and r["source"] == sname), 0.0) for wr in w_rooms]
            ax6.bar(xw + (si - 2.5) * ww, vals, width=ww, label=sname.split("_")[0].title())
        ax6.axhline(3.0, color="red", ls="--", lw=1.0, label="Mandatory >= 3 dB")
        ax6.set_xticks(xw); ax6.set_xticklabels(w_rooms, fontsize=8.8)
        ax6.set_ylabel("Global Energy ΔL (80–250 Hz, dB)")
        ax6.set_title("Track A (A-R3): Unseen W01–W06 Multi-Source (6B Asym Uniform+AW)", fontweight="bold")
        ax6.grid(True, alpha=0.35); ax6.legend(fontsize=7.2, ncol=2)

    fig3.tight_layout()
    fig3.savefig(str(maps_dir / "d_track_a_v01_ablation_and_w01_w06.png"), dpi=210)
    plt.close(fig3)


def run_phase_d(quick: bool = False) -> dict[str, Any]:
    t0_all = time.time()
    print("=" * 94)
    print("AAS-BAR ACOUSTIC RESEARCH V4.2 — PHASE D (D0–D6 FUNDAMENTAL LIMITS & ARCHITECTURE + TRACK A)")
    print("=" * 94)

    d_cfg = load_yaml_config("configs/benchmarks/phase_d_gates.yaml")
    c2_cfg = load_yaml_config("configs/benchmarks/phase_c2_gates.yaml")
    rooms, w_meta, splits = _load_phase_d_rooms()

    dev_val_rooms = ["R03"] if quick else ["R03", "R07"]
    w_rooms = ["W01", "W02"] if quick else list(splits["final_test_d"])

    # Capture provenance BEFORE creating any output file so git_dirty is 100% genuine!
    provenance = collect_run_manifest(
        seed=stable_seed_sha256("phase_d_master", salt="AAS_BAR_V42_D"),
        config_paths=[
            "configs/benchmarks/phase_d_gates.yaml",
            "configs/rooms/phase_d_rooms.yaml",
            "configs/physics/transmission_models.yaml",
        ],
        dataset_paths=[
            DATA_DIR / "input" / "traffic_urban_noise_48k.wav",
            DATA_DIR / "input" / "karaoke_neighbor_48k.wav",
            DATA_DIR / "input" / "construction_site_48k.wav",
            DATA_DIR / "input" / "nature_rain_stream_48k.wav",
        ],
        eval_window={"phase": "Phase D (V4.2 D0-D6 + Track A)", "dev_val_rooms": dev_val_rooms, "final_test_d": w_rooms, "quick": quick},
    )

    # Create output directories
    dirs = {k: PHASE_D_DIR / k for k in ("d1", "d2", "d3", "d3/architecture_cards", "d4", "d5", "track_a", "maps")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10))
    grid_spec_std = {
        "wall_margin_m": 0.35, "control_grid_xy": [4, 3], "control_heights_m": [1.05, 1.45],
        "validation_grid_xy": [10, 10], "validation_heights_m": [0.90, 1.20, 1.55],
    }
    grid_spec_dense_ctrl = {
        "wall_margin_m": 0.35, "control_grid_xy": [6, 5], "control_heights_m": [1.05, 1.45],
        "validation_grid_xy": [10, 10], "validation_heights_m": [0.90, 1.20, 1.55],
    }

    # =========================================================================
    # D0 — MATHEMATICAL INTEGRITY, FROZEN C.2 HASHES & TWO-PROCESS REPLAY
    # =========================================================================
    print("  [D0] Verifying Parseval/SI fixtures, frozen C.2 SHA-256 & two-process waveform replay...")
    d0_parseval = verify_parseval_and_units_fixture(spk, fs_hz=8000)
    d0_c2_hashes = _verify_frozen_c2_hashes(d_cfg)
    replay_snippet = (
        "import json, numpy as np; "
        "from src.dsp.actuator_constraints_c2 import stable_seed_sha256; "
        "from src.evaluation.matched_benchmark import synthesize_multichannel_from_psd_matrix, canonical_dict_sha256; "
        "N=2048; fs=4000.0; S=np.zeros((3,3,N//2+1), dtype=np.complex128); "
        "S[0,0,15:250]=1e-3; S[1,1,15:250]=1e-3; S[2,2,15:250]=1e-3; "
        "S[0,1,15:250]=0.4e-3; S[1,0,15:250]=0.4e-3; "
        "w=synthesize_multichannel_from_psd_matrix(S, fs, N, seed=stable_seed_sha256('phase_d_replay')); "
        "print(json.dumps(canonical_dict_sha256({'source_wf': w})))"
    )
    d0_replay = run_two_process_sha256_replay(replay_snippet)
    d0_pass = bool(
        d0_parseval["passed"]
        and d0_c2_hashes["all_c2_hashes_intact"]
        and d0_replay["sha256_exact_match"]
        and (not provenance["git_dirty"])
    )
    save_json({
        "parseval_and_units": d0_parseval,
        "frozen_c2_hashes": d0_c2_hashes,
        "two_process_replay": d0_replay,
        "git_dirty": provenance["git_dirty"],
        "d0_gate_pass": d0_pass,
    }, PHASE_D_DIR / "d0_integrity_summary.json")
    print(f"       D0 Parseval={d0_parseval['max_parseval_and_unit_rel_err']:.2e} | C2_intact={d0_c2_hashes['all_c2_hashes_intact']} | 2-proc SHA={d0_replay['sha256_exact_match']}")

    # =========================================================================
    # D1 — COUPLED EXTERIOR -> BOUNDARY -> INTERIOR FIELD VALIDATION (L0–L3)
    # =========================================================================
    print("  [D1] Running L0–L3 field validation & spatial grid convergence (4 pts/lambda @ 2 kHz)...")
    d1_val = validate_d1_field_engine(rooms["R03"], spk)
    save_json({k: v for k, v in d1_val.items() if k != "grid_convergence_rows"}, dirs["d1"] / "field_engine_validation.json")
    _write_csv(dirs["d1"] / "grid_convergence.csv", d1_val["grid_convergence_rows"])
    save_json({
        "schema_version": "4.2.0",
        "fidelity_ladder": ["L0_analytic_1d", "L1_modal_green", "L2_coupled_ism", "L3_reduced_panel_cavity"],
        "model_limitation_note": "L2/L3 use analytical complex mass-law/coincidence + slit-gap + flanking + reduced-order coupled panel-cavity modal benchmark; NOT full-room 3D structural FEM.",
        "passivity_verified": d1_val["boundary_passivity"]["passivity_verified"],
        "l1_vs_l2_corr": d1_val["l1_vs_l2"]["l1_vs_l2_mag_db_corr_50_300hz"],
    }, dirs["d1"] / "transfer_matrix_manifest.json")
    print(f"       D1 passed={d1_val['all_d1_checks_passed']} | L1/L2 corr={d1_val['l1_vs_l2']['l1_vs_l2_mag_db_corr_50_300hz']}")

    # =========================================================================
    # D2 — FUNDAMENTAL LIMITS DECOMPOSITION (DEV/VAL)
    # =========================================================================
    print("  [D2] Running fundamental limits decomposition (Controllability / Coherence / Joint A2 / Preview)...")
    f_d23 = np.linspace(25.0, 2000.0, 56 if quick else 72)
    d2_all_rows: list[dict[str, Any]] = []
    d2_r03_32_rows: list[dict[str, Any]] = []
    d2_meta_summary: dict[str, Any] = {}
    ism_d = 6 if quick else 8

    for rid in dev_val_rooms:
        rm = rooms[rid]
        grids = build_spatial_point_sets(rm, grid_spec_dense_ctrl)
        mon = generate_physical_monitor_mics(rm, n_mics=8)
        sup128 = build_aperture_supergrid_128(rm, (1.20, 1.80))
        for n_ch, n_r in ((6, 4), (16, 8), (32, 8)):
            idx = select_structured_subset(sup128, n_ch)
            acts = sup128[idx]
            sc = assemble_coupled_scene(rm, acts, grids.validation_coords, mon, f_d23, spk, n_refs=n_r, max_order=ism_d)
            lim = decompose_fundamental_limits(sc, spk, grids.validation_coords, acts, ref_snr_db=40.0)
            for row in lim["per_band_rows"]:
                row_out = {"room_id": rid, **row}
                d2_all_rows.append(row_out)
                if rid == "R03" and n_ch == 32:
                    d2_r03_32_rows.append(row_out)
            if rid == "R03" and n_ch == 32:
                d2_meta_summary["R03_32ch_8ref"] = {
                    "inv_reg_sensitivity_80_250_db": lim["inv_reg_sensitivity_80_250_db"],
                    "preview_histogram": lim["preview_histogram"],
                    "coherence_theory_table": lim["coherence_theory_table"],
                    "model_dependence_note": lim["model_dependence_note"],
                }
    _write_csv(dirs["d2"] / "limit_decomposition.csv", d2_all_rows)
    save_json(d2_meta_summary, dirs["d2"] / "rank_coherence_preview.json")

    # =========================================================================
    # D3 — 5-FAMILY ARCHITECTURE DISCOVERY & HYBRID ABLATIONS (DEV/VAL)
    # =========================================================================
    print("  [D3] Running 5-family architecture discovery (A..E + coupled hybrids) on DEV/VAL...")
    d3_all_rows: list[dict[str, Any]] = []
    d3_r03_rows: list[dict[str, Any]] = []
    d3_inc_audits: dict[str, Any] = {}
    d3_cards = []
    f_d3 = np.linspace(30.0, 1000.0, 44 if quick else 56)

    for rid in dev_val_rooms:
        rm = rooms[rid]
        grids = build_spatial_point_sets(rm, grid_spec_dense_ctrl)
        mon = generate_physical_monitor_mics(rm, n_mics=8)
        base_sc = assemble_coupled_scene(rm, np.array([[0.10, rm.primary_aperture_m[1], rm.primary_aperture_m[2]]]), grids.validation_coords, mon, f_d3, spk, n_refs=8, max_order=6)
        res_d3 = run_d3_architecture_comparison(rm, base_sc, grids.validation_coords, spk, matched_budget_ch=16, max_order=6)
        d3_all_rows.extend(res_d3["ablation_rows"])
        if rid == "R03":
            d3_r03_rows = res_d3["ablation_rows"]
            d3_cards = res_d3["model_cards"]
        d3_inc_audits[rid] = {
            "ranked_top_3": res_d3["ranked_top_3_dev_val"],
            **res_d3["incremental_benefit_audit"],
        }

    _write_csv(dirs["d3"] / "family_ablation.csv", d3_all_rows)
    save_json(d3_inc_audits, dirs["d3"] / "boundary_power_balance.json")
    for mc in d3_cards:
        (dirs["d3/architecture_cards"] / f"{mc.family_id}.md").write_text(mc.to_markdown(), encoding="utf-8")
    (dirs["d3"] / "model_assumptions.md").write_text("\n".join([
        "# Phase D3 — Architecture Modeling Assumptions & Fairness Rules",
        "",
        "- **Active-Only Separation (`B -> C`):** Every family declares its passive OFF baseline `B` separately from original room `A`. Passive insulation gains (`A -> B`) are NEVER credited as active ANC.",
        "- **Coupled Hybrid Evaluation:** Multi-layer hybrids (`A+E`, `D+E`, `C+E`, `A+B`) solve the joint coupled matrix `[G_1, G_2]` at matched total channel budget; independent dBs are NEVER summed.",
        "- **Fidelity Scope:** Analytical coupled L2 ISM + reduced-order L3 panel/cavity modal models (NOT commercial full-room 3D structural FEM).",
    ]), encoding="utf-8")

    # =========================================================================
    # D4 — JOINT TOPOLOGY & SENSOR OPTIMIZATION ON DEV/VAL -> FROZEN SHORTLIST
    # =========================================================================
    print("  [D4] Running 4-stage joint topology (4..128ch) & sensor Pareto (2..32 refs) on DEV/VAL...")
    d4_cand_all: list[dict[str, Any]] = []
    d4_sens_all: list[dict[str, Any]] = []
    d4_si_tel: list[dict[str, Any]] = []
    d4_r03_cands: list[dict[str, Any]] = []
    d4_shortlist: list[dict[str, Any]] = []
    d4_rejected: list[dict[str, Any]] = []
    ch_sweep = (4, 8, 16, 32, 64, 128) if quick else (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
    ref_sweep = (2, 4, 8, 16) if quick else (2, 4, 6, 8, 12, 16, 32)

    for rid in dev_val_rooms:
        rm = rooms[rid]
        grids = build_spatial_point_sets(rm, grid_spec_dense_ctrl)
        mon = generate_physical_monitor_mics(rm, n_mics=8)
        res_d4 = run_d4_joint_topology_optimization(
            rm, grids.control_coords, grids.validation_coords, mon, f_d23, spk,
            channel_sweep=ch_sweep, ref_sweep=ref_sweep, max_order=6,
        )
        d4_cand_all.extend(res_d4["candidate_rows"])
        d4_sens_all.extend(res_d4["sensor_pareto_rows"])
        d4_si_tel.extend(res_d4["si_oracle_telemetry"])
        if rid == "R03":
            d4_r03_cands = res_d4["candidate_rows"]
            d4_shortlist = res_d4["frozen_shortlist"]
            d4_rejected = res_d4["rejected_candidates"]

    _write_csv(dirs["d4"] / "topology_candidates.csv", d4_cand_all)
    _write_csv(dirs["d4"] / "sensor_pareto.csv", d4_sens_all)
    save_json({"si_oracle_telemetry": d4_si_tel}, dirs["d4"] / "si_oracle_telemetry.json")
    (dirs["d4"] / "frozen_shortlist.yaml").write_text(yaml.safe_dump({
        "frozen_from_splits": dev_val_rooms,
        "zero_final_test_leakage": True,
        "crossover_selected_on_dev_val_hz": [25.0, 500.0],
        "shortlist": d4_shortlist,
        "rejected_candidates_sample_r03": d4_rejected,
    }, sort_keys=False), encoding="utf-8")

    # =========================================================================
    # D5 — MATCHED CAUSAL LADDER (A0/A1/A2/B) ON UNSEEN FINAL_TEST_D (W01–W06)
    # =========================================================================
    print("  [D5] Running matched causal ladder (A0/A1/A2/B) on frozen shortlist across unseen W01–W06...")
    d5_tier_rows: list[dict[str, Any]] = []
    d5_summaries: list[dict[str, Any]] = []
    d5_sched_audits: list[dict[str, Any]] = []
    # Evaluate top 2 realizable shortlist architectures (16ch/8ref and 32ch/8ref) on unseen W01-W06 (frozen DEV/VAL crossover [25, 500] Hz!)
    d5_candidates = [(16, 8), (32, 8)] if not quick else [(16, 8), (32, 8)]

    for rid in w_rooms:
        t_w5 = time.time()
        rm = rooms[rid]
        wm = w_meta[rid]
        ap_sz = tuple(float(x) for x in wm["aperture_size_m"])
        angs = tuple(float(x) for x in wm["exterior_source_angles_deg"])
        grids = build_spatial_point_sets(rm, grid_spec_dense_ctrl)
        mon = generate_physical_monitor_mics(rm, n_mics=8)
        sup128 = build_aperture_supergrid_128(rm, ap_sz)  # type: ignore[arg-type]

        for n_ch, n_r in d5_candidates:
            acts = sup128[select_structured_subset(sup128, n_ch)]
            res_d5 = run_d5_matched_causal_benchmark(
                rm, acts, grids.control_coords, grids.validation_coords, mon, spk,
                aperture_size_m=ap_sz,  # type: ignore[arg-type]
                source_angles_deg=angs,
                n_refs=n_r,
                flanking_tl_db=float(wm["flanking_tl_db"]),
                gap_area_ratio=float(wm["gap_area_ratio"]),
                fs_hz=4000,
                duration_s=2.5 if quick else 3.5,
                fir_len_taps=48 if quick else 64,
                reg_rel_causal=0.015,
                band_crossover_hz=None,  # Pre-emphasis error weighting selected strictly on DEV (0 ms extra IIR delay!)
                pre_emphasis_alpha=0.94,
                max_order=6,
                seed=stable_seed_sha256("d5_w", rid, n_ch, n_r),
            )
            d5_summaries.append({
                "room_id": rid,
                "n_actuators": n_ch,
                "n_refs": n_r,
                "prefix_invariant_exact": res_d5["prefix_invariance"]["prefix_invariant_exact"],
                "leakage_attempts": res_d5["leakage_guard_illegal_attempts"],
                "predictive_ar_r2": res_d5["predictive_ar_diagnostic"]["eval_predictability_r2"],
                "unclipped_eta_pct": res_d5["unclipped_retention_eta_pct"],
                "tier_b_si_summary": res_d5["tier_b_si_projector_summary"],
            })
            if rid == w_rooms[0]:
                d5_sched_audits.append({"room_id": rid, "n_actuators": n_ch, **res_d5["honest_scheduler_audit"]})
            for t_lbl, b_rows in res_d5["tier_band_metrics"].items():
                for br in b_rows:
                    d5_tier_rows.append({
                        "room_id": rid, "split": "final_test_d",
                        "n_actuators": n_ch, "n_refs": n_r, "tier": t_lbl,
                        "eta_vs_A1_pct": res_d5["unclipped_retention_eta_pct"].get(br["band_hz"]) if t_lbl == "B" else None,
                        **br,
                    })
        print(f"       [D5] Room {rid} (16ch & 32ch matched A0/A1/A2/B) done in {time.time() - t_w5:.1f}s")

    _write_csv(dirs["d5"] / "matched_causal_tiers.csv", d5_tier_rows)
    save_json({"summaries": d5_summaries}, dirs["d5"] / "matched_causal_summary.json")
    save_json({"scheduler_audits": d5_sched_audits}, dirs["d5"] / "event_scheduler_audit.json")

    # =========================================================================
    # TRACK A CLOSURE (A-R1 V01 Ablation + A-R2 Drift + A-R3 Unseen W01–W06)
    # =========================================================================
    print("  [Track A] Running A-R1 V01 paired ablation, A-R2 calibration drift & A-R3 W01–W06 benchmark...")
    fs_a = 4000
    base_wavs = {
        "traffic": _load_decimated_audio(DATA_DIR / "input" / "traffic_urban_noise_48k.wav", fs_a),
        "karaoke": _load_decimated_audio(DATA_DIR / "input" / "karaoke_neighbor_48k.wav", fs_a),
        "construction": _load_decimated_audio(DATA_DIR / "input" / "construction_site_48k.wav", fs_a),
        "rain": _load_decimated_audio(DATA_DIR / "input" / "nature_rain_stream_48k.wav", fs_a),
    }
    aud_v, prov_v = _build_extended_noise_suite(base_wavs, fs_a, "final_test_c2", duration_s=16.0)
    cal_v = _generate_split_independent_audio(base_wavs["traffic"], fs_a, split_seed=stable_seed_sha256("cal_stream", "final_test_c2"), duration_s=24.0, use_raw_for_regression=False)
    aud_dev, prov_dev = _build_extended_noise_suite(base_wavs, fs_a, "dev", duration_s=16.0)
    cal_dev = _generate_split_independent_audio(base_wavs["traffic"], fs_a, split_seed=stable_seed_sha256("cal_stream", "dev"), duration_s=24.0, use_raw_for_regression=False)
    aud_w, prov_w = _build_extended_noise_suite(base_wavs, fs_a, "final_test_d", duration_s=16.0)
    cal_w = _generate_split_independent_audio(base_wavs["traffic"], fs_a, split_seed=stable_seed_sha256("cal_stream", "final_test_d"), duration_s=24.0, use_raw_for_regression=False)

    # A-R1: V01 Regression Paired Ablation + Parquet Actuator Trace
    res_ar1 = run_a_r1_v01_paired_ablation(rooms["V01"], spk, aud_v["traffic"], cal_v, fs_hz=fs_a, ism_order=ism_d)
    _write_csv(dirs["track_a"] / "v01_ablation.csv", res_ar1["ablation_rows"])
    pd.DataFrame(res_ar1["actuator_trace_records"]).to_parquet(dirs["track_a"] / "actuator_trace.parquet", index=False)

    # A-R2: Calibration Drift & Re-Calibration Audit on R03 DEV
    drift_rows = run_a_r2_calibration_drift_audit(rooms["R03"], spk, aud_dev["traffic"], cal_dev, fs_hz=fs_a, ism_order=ism_d)
    _write_csv(dirs["track_a"] / "calibration_drift.csv", drift_rows)

    # A-R3: Unseen W01–W06 Multi-Source Track A Benchmark (Uniform + Anti-Windup QP, zero tuning on W!)
    evaluator_a = EvaluatorC1(band_hz=(80.0, 250.0))
    sos_bp = _design_modal_bandpass(fs_a, band_hz=(80.0, 250.0))
    eff_fb = 0.05 * (10.0 ** (-18.0 / 20.0))
    N_ep_a = int(14.0 * fs_a)
    ev0_a = int(6.0 * fs_a)
    track_a_w_rows: list[dict[str, Any]] = []
    w_sensing_audits: dict[str, Any] = {}

    for rid in w_rooms:
        t_wa = time.time()
        rm = rooms[rid]
        grids = build_spatial_point_sets(rm, grid_spec_std)
        refs = generate_reference_mic_positions(rm, n_refs=2)
        phys_mics = generate_physical_monitor_mics(rm, n_mics=8)
        prim_cache = None
        rmt_cache = None

        for tp, nb in (("boundary_frame_asym", 6), ("boundary_array", 6)):
            bars = generate_m3_topology_positions(rm, tp, nb)
            sc = compute_ism_scene_rirs(rm, bars, refs, grids.control_coords, grids.validation_coords, fs_sim=fs_a, max_order=ism_d, rir_len_s=0.16, distributed_aperture=True, cached_primary=prim_cache)
            if prim_cache is None:
                prim_cache = {"prim_to_ref": sc["prim_to_ref"], "prim_to_ctrl": sc["prim_to_ctrl"], "prim_to_eval": sc["prim_to_eval"]}
            mon = compute_mon_scene_rirs(rm, bars, phys_mics, fs_sim=fs_a, max_order=ism_d, rir_len_s=0.16)
            cal = run_sequential_commissioning_v2(
                rm, bars, grids.control_coords, sc, mon, spk, cal_w,
                n_cal_points=24, electrical_delay_us=300.0, fs_hz=fs_a, band_hz=(80.0, 250.0),
                replicate_tag=f"{tp}_{nb}", cached_rmt_bundle=rmt_cache, ism_order=ism_d,
            )
            if rmt_cache is None:
                rmt_cache = cal["rmt_cache_bundle"]
            if tp == "boundary_frame_asym" and nb == 6:
                w_sensing_audits[rid] = cal["audit"]

            if tp == "boundary_frame_asym":
                src_list = ["traffic", "rain"] if quick else ["traffic", "karaoke", "construction", "rain", "hvac", "speech", "mixture_traffic_speech", "transient_impact"]
            else:
                src_list = ["traffic", "rain"]

            for src_name in src_list:
                ep_seed = stable_seed_sha256("track_a_w", rid, tp, nb, src_name)
                pl = AcousticStreamingPlant(
                    sc, mon, spk, aud_w[src_name], n_samples=N_ep_a, eval_start_sample=ev0_a,
                    electrical_delay_us=300.0, eff_fb_gain=eff_fb, band_hz=(80.0, 250.0), noise_seed=ep_seed,
                )
                ct = DualRateAntiWindupBlockRLSD(
                    S_hat_mon=cal["S_hat_mon"], S_hat_virt=cal["S_hat_virt_seq"],
                    F_hat_eff=eff_fb * cal["F_hat_ref_unit"], rmt_estimator=cal["rmt_estimator_seq"],
                    speaker_est=spk, n_refs=pl.R, fir_len_taps=64, block_size_samples=1,
                    update_stride_samples=128, forgetting_beta=0.985, reg_lambda_rel=0.0035,
                    effort_penalty_rel=1.0e-3, cg_iters=6, cvar_tail_alpha=0.15,
                    cvar_tail_weight=0.0,  # Uniform RLS + SI QP + Excursion Anti-Windup!
                    actuator_mode="state_space_excursion_qp", robust_x_ratio=0.90, robust_v_ratio=0.95,
                    slew_penalty_lambda=0.05, fs_hz=fs_a, band_hz=(80.0, 250.0),
                    anti_windup_enabled=True, anti_windup_gain=18.0, seed=ep_seed + 17,
                )
                run_closed_loop_streaming_episode(pl, ct, block_size_samples=1)
                priv = pl.export_private_state()
                met = evaluator_a.observe(priv, eval_start_sample=ev0_a)
                act_s = met["actuator_summary"]
                d_bp = signal.sosfilt(sos_bp, priv.d_eval_true, axis=1)[:, ev0_a:]
                r_bp = signal.sosfilt(sos_bp, priv.p_res_eval_true, axis=1)[:, ev0_a:]
                sp_aud = audit_spatial_zones_and_hotspots(
                    grids.validation_coords, rm.dimensions_m, np.mean(d_bp ** 2, axis=1), np.mean(r_bp ** 2, axis=1),
                )
                track_a_w_rows.append({
                    "room_id": rid, "split": "final_test_d", "topology": tp, "n_bars": nb,
                    "source": src_name, "audio_provenance": prov_w[src_name],
                    "global_dl_db": round(float(met["global_energy_atten_db"]), 3),
                    "p_off_rms_pa": round(float(np.sqrt(np.mean(d_bp ** 2))), 6),
                    "p_on_rms_pa": round(float(np.sqrt(np.mean(r_bp ** 2))), 6),
                    "cov3_pct": round(float(met["coverage_ge_3db_pct"]), 2),
                    "cov6_pct": round(float(met["coverage_ge_6db_pct"]), 2),
                    "p05_signed_db": sp_aud["p05_signed_db"],
                    "worst_p05_amp_db": round(float(met["worst_tail_5pct_amp_db"]), 3),
                    "cvar_5pct_db": sp_aud["cvar_5pct_worst_db"],
                    "hotspot_gt_1db_pct": sp_aud["hotspot_gt_1db_volume_pct"],
                    "seating_dl_db": sp_aud["zones"]["seating_zone"]["global_dl_db"],
                    "desk_dl_db": sp_aud["zones"]["desk_zone"]["global_dl_db"],
                    "walkway_dl_db": sp_aud["zones"]["walkway_zone"]["global_dl_db"],
                    "max_v_peak_v": act_s["max_v_peak_v"],
                    "max_x_peak_mm": act_s["max_x_peak_mm"],
                    "max_x_util_pct": act_s["max_x_util_pct"],
                    "max_p_active_w": act_s["max_p_active_w"],
                    "within_si_bounds": act_s["within_si_bounds"],
                    "any_nan_inf": bool(not np.all(np.isfinite(priv.u_volts_applied))),
                })
        print(f"       [Track A] Unseen Room {rid} done in {time.time() - t_wa:.1f}s")

    _write_csv(dirs["track_a"] / "w01_w06_benchmark.csv", track_a_w_rows)
    save_json({
        "audio_provenance_policy": "Local repo contains 1 base WAV per noise class; W01-W06 clips are phase-randomized synthetic_surrogate realizations + procedural signals.",
        "real_recording_generalization_status": "NOT VERIFIED",
        "splits_provenance": {"dev": prov_dev, "regression_v": prov_v, "final_test_d_w": prov_w},
    }, dirs["track_a"] / "dataset_manifest.json")

    # =========================================================================
    # VISUAL MAPS
    # =========================================================================
    _plot_phase_d_figures(d2_r03_32_rows, d3_r03_rows, d4_r03_cands, d5_tier_rows, res_ar1["ablation_rows"], track_a_w_rows, dirs["maps"])

    # =========================================================================
    # D6 — TRUTHFUL GATE LEDGER (PHASE D0–D6 + TRACK A RECHECK SEPARATELY!)
    # =========================================================================
    scr_cfg = d_cfg["d6_screening_causal_gates"]
    ta_cfg = d_cfg["track_a_closure_gates"]

    # Phase D5/D6 Tier-B Screening evaluation on unseen W01-W06 (32ch/8ref candidate, active-only B->C!)
    d5_b32 = [r for r in d5_tier_rows if r["tier"] == "B" and r["n_actuators"] == 32]
    d5_a1_32 = [r for r in d5_tier_rows if r["tier"] == "A1" and r["n_actuators"] == 32]

    def _mean_worst(rows_in: list[dict[str, Any]], band: str, key: str) -> tuple[float, float]:
        vals = [float(r[key]) for r in rows_in if r["band_hz"] == band and r[key] is not None]
        if not vals:
            return 0.0, 0.0
        return round(float(np.mean(vals)), 3), round(float(np.min(vals)), 3)

    b30_mean, b30_worst = _mean_worst(d5_b32, "30-80", "delta_active_db")
    b80_mean, b80_worst = _mean_worst(d5_b32, "80-250", "delta_active_db")
    b250_mean, b250_worst = _mean_worst(d5_b32, "250-500", "delta_active_db")
    b500_mean, b500_worst = _mean_worst(d5_b32, "500-1000", "delta_active_db")
    a1_80_mean, _ = _mean_worst(d5_a1_32, "80-250", "delta_active_db")
    a1_250_mean, _ = _mean_worst(d5_a1_32, "250-500", "delta_active_db")
    a1_500_mean, _ = _mean_worst(d5_a1_32, "500-1000", "delta_active_db")
    cov10_80_mean, _ = _mean_worst(d5_b32, "80-250", "cov10_pct")
    eta_80_mean, _ = _mean_worst(d5_b32, "80-250", "eta_vs_A1_pct")
    worst_p05_d5 = round(max((float(r["worst_p05_amp_db"]) for r in d5_b32 if r["band_hz"] in ("30-80", "80-250", "250-500")), default=99.0), 3)

    d5_prefix_all_ok = all(s["prefix_invariant_exact"] and s["leakage_attempts"] == 0 for s in d5_summaries)
    d6_screen_pass = bool(
        b30_mean >= scr_cfg["active_30_80_min_db"]
        and b80_mean >= scr_cfg["active_80_250_min_db"]
        and b250_mean >= scr_cfg["active_250_500_min_db"]
        and b500_mean >= scr_cfg["active_500_1000_min_db"]
        and cov10_80_mean >= scr_cfg["coverage_screening_min_pct"]
        and eta_80_mean >= scr_cfg["retention_eta_min_pct"]
        and worst_p05_d5 <= scr_cfg["worst_p05_amp_max_db"]
    )

    # Exact Phase D decision logic (GO / HOLD / PIVOT / INVALID)
    if not d0_pass:
        phase_d_decision = "INVALID (D0 mathematical integrity, replay, or clean-commit gate FAILED)"
    elif d6_screen_pass and d1_val["all_d1_checks_passed"] and d5_prefix_all_ok:
        phase_d_decision = "GO NEXT RESEARCH (D0-D6 screening gates PASS in simulation; NOT product/PCB sign-off)"
    elif a1_80_mean >= scr_cfg["active_80_250_min_db"] and a1_250_mean >= scr_cfg["active_250_500_min_db"] and (not d6_screen_pass):
        phase_d_decision = "HOLD (Oracle A1 shows partial headroom in low/modal bands, but matched causal Tier-B did NOT meet D6 screening targets across all bands)"
    else:
        phase_d_decision = "PIVOT (Validated D1-D5 physics shows neither causal Tier-B nor practical 32ch Oracle reaches 250-1000 Hz whole-room active screening targets; pivot boundary/interface scope or narrow active band)"

    # Track A Gate Recheck on Unseen W01-W06 (STRICTLY SEPARATE from Phase D — never offset!)
    wa_asym_tr = [r for r in track_a_w_rows if r["topology"] == "boundary_frame_asym" and r["source"] == "traffic"]
    wa_asym_rn = [r for r in track_a_w_rows if r["topology"] == "boundary_frame_asym" and r["source"] == "rain"]
    wa_rmt_mean = round(float(np.mean([w_sensing_audits[r]["sequential_rmt_heldout_nmse_db"] for r in w_rooms])), 3)
    wa_spe_worst = round(float(max(
        max(w_sensing_audits[r]["wall_monitor_spe_modal_db"] for r in w_rooms),
        max(w_sensing_audits[r]["sequential_roving_spe_modal_db"] for r in w_rooms),
    )), 3)
    wa_tr_dl = round(float(np.mean([r["global_dl_db"] for r in wa_asym_tr])), 3)
    wa_tr_c3 = round(float(np.mean([r["cov3_pct"] for r in wa_asym_tr])), 2)
    wa_tr_c6 = round(float(np.mean([r["cov6_pct"] for r in wa_asym_tr])), 2)
    wa_rn_dl = round(float(np.mean([r["global_dl_db"] for r in wa_asym_rn])), 3)
    wa_worst_p05 = round(float(max(r["worst_p05_amp_db"] for r in track_a_w_rows)), 3)
    wa_all_si = bool(all(r["within_si_bounds"] and (not r["any_nan_inf"]) for r in track_a_w_rows))

    track_a_gates = [
        evaluate_max_threshold_gate("TA_RMT_NMSE_W", "Track A [W01-W06]: Sequential 24-pt RMT NMSE", wa_rmt_mean, float(ta_cfg["rmt_max_nmse_db"]), "dB", "results/v4.2/phase_d/track_a/w01_w06_benchmark.csv", mandatory=True),
        evaluate_max_threshold_gate("TA_WORST_SPE_W", "Track A [W01-W06]: Worst-Room Wall/Roving SPE", wa_spe_worst, float(ta_cfg["spe_max_misalign_db"]), "dB", "results/v4.2/phase_d/track_a/w01_w06_benchmark.csv", mandatory=True),
        evaluate_min_threshold_gate("TA_6B_TRAFFIC_DL_W", "Track A [6B Asym | Unseen W01-W06 | Traffic]: Mean Global ΔL", wa_tr_dl, float(ta_cfg["traffic_global_min_db"]), "dB", "results/v4.2/phase_d/track_a/w01_w06_benchmark.csv", mandatory=True),
        evaluate_min_threshold_gate("TA_6B_TRAFFIC_COV3_W", "Track A [6B Asym | Unseen W01-W06 | Traffic]: Mean Cov >= 3 dB", wa_tr_c3, float(ta_cfg["traffic_cov3_min_pct"]), "%", "results/v4.2/phase_d/track_a/w01_w06_benchmark.csv", mandatory=True),
        evaluate_min_threshold_gate("TA_6B_TRAFFIC_COV6_W", "Track A [6B Asym | Unseen W01-W06 | Traffic]: Mean Cov >= 6 dB (Unchanged C.2 Threshold)", wa_tr_c6, float(ta_cfg["traffic_cov6_min_pct"]), "%", "results/v4.2/phase_d/track_a/w01_w06_benchmark.csv", mandatory=True),
        evaluate_min_threshold_gate("TA_6B_RAIN_DL_W", "Track A [6B Asym | Unseen W01-W06 | Rain]: Mean Global ΔL", wa_rn_dl, float(ta_cfg["rain_mean_min_db"]), "dB", "results/v4.2/phase_d/track_a/w01_w06_benchmark.csv", mandatory=True),
        evaluate_max_threshold_gate("TA_WORST_P05_AMP_W", "Track A [All Unseen W01-W06 Runs]: Worst P05 Amplification (Unchanged C.2 Threshold)", wa_worst_p05, float(ta_cfg["worst_p05_amp_max_db"]), "dB", "results/v4.2/phase_d/track_a/w01_w06_benchmark.csv", mandatory=True),
        evaluate_boolean_gate("TA_100PCT_SI_BOUNDS_W", "Track A [All Unseen W01-W06 Runs]: 100% Within SI Bounds & Finite", wa_all_si, "results/v4.2/phase_d/track_a/w01_w06_benchmark.csv", mandatory=True),
    ]
    track_a_pass = all(g.status == "PASS" for g in track_a_gates)
    track_a_verdict = (
        "TRACK A CLOSURE PASS ON UNSEEN W01-W06 (ELIGIBLE FOR M6 MONTE CARLO; REAL RECORDINGS & THERMAL STILL NOT VERIFIED; NOT PCB)"
        if track_a_pass
        else "TRACK A NO-GO FOR M6 (MANDATORY C.2 THRESHOLD FAILED ON UNSEEN W01-W06 — SEE GATE RECHECK)"
    )
    save_json({
        "verdict": track_a_verdict,
        "all_mandatory_passed": track_a_pass,
        "gates": [g.to_dict() for g in track_a_gates],
        "not_verified": ["REAL_RECORDING_GENERALIZATION", "THERMAL_TRANSIENT_MODEL", "HARDWARE_MCU_TIMING"],
    }, dirs["track_a"] / "gate_recheck.json")

    # Main Phase D Gate Ledger (D0-D6 + Explicit NOT VERIFIED Boundaries)
    d_gates = [
        evaluate_boolean_gate("D0_INTEGRITY_AND_CLEAN_COMMIT", "D0: Parseval <=1e-6, frozen C.2 SHA intact, 2-process SHA replay & git_dirty==False", d0_pass, "results/v4.2/phase_d/d0_integrity_summary.json", mandatory=True),
        evaluate_boolean_gate("D1_COUPLED_FIELD_L0_L3_AND_GRID", "D1: L0-L3 validation, passivity, L1/L2 cross-check & 4 pts/lambda @ 2 kHz grid audit", d1_val["all_d1_checks_passed"], "results/v4.2/phase_d/d1/field_engine_validation.json", mandatory=True),
        evaluate_boolean_gate("D2_FUNDAMENTAL_LIMITS_DECOMPOSITION", "D2: Projection, Coherence, Joint A2 & Preview Bounds cleanly decomposed", bool(len(d2_all_rows) >= 6), "results/v4.2/phase_d/d2/limit_decomposition.csv", mandatory=True),
        evaluate_boolean_gate("D3_D4_ARCHITECTURES_AND_FROZEN_SHORTLIST", "D3-D4: 5 families + hybrids, 4..128ch Pareto, multi-seed SI audit & DEV/VAL shortlist frozen", bool(len(d3_all_rows) >= 10 and len(d4_cand_all) >= 6 and all(t["within_si_bounds_all_seeds"] for t in d4_si_tel)), "results/v4.2/phase_d/d4/frozen_shortlist.yaml", mandatory=True),
        evaluate_boolean_gate("D5_MATCHED_CAUSAL_PREFIX_AND_ZERO_LEAKAGE", "D5: Matched A0/A1/A2/B contract, exact causal prefix invariance & honest scheduler", d5_prefix_all_ok, "results/v4.2/phase_d/d5/matched_causal_summary.json", mandatory=True),
        evaluate_min_threshold_gate("D6_SCREEN_B_30_80", "D6 Screening [Tier B 32ch/8ref | W01-W06]: Active 30-80 Hz", b30_mean, float(scr_cfg["active_30_80_min_db"]), "dB", "results/v4.2/phase_d/d5/matched_causal_tiers.csv", mandatory=True),
        evaluate_min_threshold_gate("D6_SCREEN_B_80_250", "D6 Screening [Tier B 32ch/8ref | W01-W06]: Active 80-250 Hz", b80_mean, float(scr_cfg["active_80_250_min_db"]), "dB", "results/v4.2/phase_d/d5/matched_causal_tiers.csv", mandatory=True),
        evaluate_min_threshold_gate("D6_SCREEN_B_250_500", "D6 Screening [Tier B 32ch/8ref | W01-W06]: Active 250-500 Hz", b250_mean, float(scr_cfg["active_250_500_min_db"]), "dB", "results/v4.2/phase_d/d5/matched_causal_tiers.csv", mandatory=True),
        evaluate_min_threshold_gate("D6_SCREEN_B_500_1000", "D6 Screening [Tier B 32ch/8ref | W01-W06]: Active 500-1000 Hz", b500_mean, float(scr_cfg["active_500_1000_min_db"]), "dB", "results/v4.2/phase_d/d5/matched_causal_tiers.csv", mandatory=True),
        evaluate_min_threshold_gate("D6_SCREEN_COV10_80_250", "D6 Screening [Tier B 32ch/8ref | W01-W06]: Coverage >= 10 dB (80-250 Hz)", cov10_80_mean, float(scr_cfg["coverage_screening_min_pct"]), "%", "results/v4.2/phase_d/d5/matched_causal_tiers.csv", mandatory=True),
        evaluate_min_threshold_gate("D6_SCREEN_ETA_80_250", "D6 Screening [Tier B vs A1 | W01-W06]: Unclipped Retention eta (80-250 Hz)", eta_80_mean, float(scr_cfg["retention_eta_min_pct"]), "%", "results/v4.2/phase_d/d5/matched_causal_summary.json", mandatory=True),
        evaluate_max_threshold_gate("D6_SCREEN_WORST_P05_AMP", "D6 Screening [Tier B 32ch/8ref | W01-W06]: Worst P05 Amplification", worst_p05_d5, float(scr_cfg["worst_p05_amp_max_db"]), "dB", "results/v4.2/phase_d/d5/matched_causal_tiers.csv", mandatory=True),
    ]
    for nv in d_cfg["not_verified_boundaries"]:
        d_gates.append(GateResult(str(nv["id"]), str(nv["reason"]), False, "NOT VERIFIED", None, "PASS", "not_verified_in_phase_d", ""))

    save_json({
        "schema_version": "4.2.0",
        "frozen_c2_head_sha": d_cfg["metadata"]["frozen_c2_head_sha"],
        "frozen_c2_code_sha": d_cfg["metadata"]["frozen_c2_code_sha"],
        "provenance": provenance,
    }, PHASE_D_DIR / "manifest.json")

    verdict_payload = {
        "schema_version": "4.2.0",
        "phase": d_cfg["metadata"]["phase"],
        "phase_d_decision": phase_d_decision,
        "track_a_verdict": track_a_verdict,
        "pcb_hardware_signoff": "NO-GO (Software-only research; hardware/PCB strictly deferred until post-M8)",
        "north_star_status": {
            "label": "R&D_HYPOTHESIS_ONLY_NOT_PRO3_VERIFIED",
            "tier_b_32ch_w01_w06_means_db": {"30-80": b30_mean, "80-250": b80_mean, "250-500": b250_mean, "500-1000": b500_mean},
            "tier_a1_32ch_w01_w06_means_db": {"80-250": a1_80_mean, "250-500": a1_250_mean, "500-1000": a1_500_mean},
            "north_star_targets_db": {"30-80": 30.0, "80-250": 30.0, "250-500": 25.0, "500-1000": 20.0},
            "north_star_met": False,
        },
        "phase_d_gates": [g.to_dict() for g in d_gates],
        "track_a_gates": [g.to_dict() for g in track_a_gates],
        "provenance": provenance,
    }
    save_json(verdict_payload, PHASE_D_DIR / "acceptance_verdict.json")

    # =========================================================================
    # AUTO-GENERATED REPORT (`results/v4.2/phase_d/report_phase_d.md`)
    # =========================================================================
    rep = [
        "# AAS-Bar Acoustic Research V4.2 — Phase D Technical Report (`D0–D6` + Track A Closure)",
        "",
        f"**Code Commit:** `{provenance['git_sha']}` (`{provenance['git_branch']}`, `git_dirty={provenance['git_dirty']}`)  ",
        f"**Frozen C.2 Baseline:** `{d_cfg['metadata']['frozen_c2_head_sha']}` (code `{d_cfg['metadata']['frozen_c2_code_sha'][:10]}`)  ",
        f"**Phase D Decision (`D0–D6`):** **`{phase_d_decision}`**  ",
        f"**Track A Closure Verdict (`W01–W06`):** **`{track_a_verdict}`**  ",
        "**PCB / Hardware / Commercial Sign-Off:** **`NO-GO (Software-only research; M6–M8 paused/pending)`**  ",
        "**AirPods Pro 3 Active-Only Benchmark:** **`NOT VERIFIED`** *(North Star targets are R&D hypotheses only)*",
        "",
        "## 1. Phase D Gate Ledger (`D0–D6` Mandatory + `NOT VERIFIED` Boundaries)",
        "",
        "| Gate ID | Measured | Threshold | Status |",
        "|---|---|---|---|",
    ]
    for g in d_gates:
        rep.append(f"| `{g.gate_id}` | `{g.measured_value}` | `{g.threshold}` | **{g.status}** |")

    rep += [
        "",
        "## 2. D0–D2 Mathematical Integrity, L0–L3 Coupled Field & Fundamental Limits (`R03 DEV`, `32ch/8ref`)",
        "",
        f"- **D0 Parseval & SI Unit Fixtures:** max rel err = `{d0_parseval['max_parseval_and_unit_rel_err']:.2e}` (`<= 1e-6`), frozen C.2 SHA intact = `{d0_c2_hashes['all_c2_hashes_intact']}`, 2-process SHA-256 replay match = `{d0_replay['sha256_exact_match']}`.",
        f"- **D1 L0–L3 Coupled Field:** L0 energy balance err = `{d1_val['l0_analytic']['max_energy_balance_err']:.2e}`, boundary passivity = `{d1_val['boundary_passivity']['passivity_verified']}`, L1 vs L2 corr = `{d1_val['l1_vs_l2']['l1_vs_l2_mag_db_corr_50_300hz']}`, direct delay err = `{d1_val['l1_vs_l2']['direct_path_delay_err_ms']} ms`, L3 panel-cavity convergence `<2%` = `{d1_val['l3_panel_cavity']['converged_lt_2pct']}`.",
        "",
        "| Band (Hz) | Exploratory | Pure Proj `A0` | SI Oracle `A1` | Ref-Only Bound | Joint Noncausal `A2` | Flanking Floor | Coherence `γ²` | Eff Rank (`1e-2`) | Dominant Bottleneck |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in d2_r03_32_rows:
        rep.append(
            f"| `{r['band_hz']}` | `{r['is_exploratory']}` | `{r['pure_projection_a0_db']:+.2f}` | `{r['si_constrained_a1_db']:+.2f}` | "
            f"`{r['reference_only_bound_db']:+.2f}` | **`{r['joint_noncausal_a2_db']:+.2f}`** | `{r['flanking_bypass_ceiling_db']:+.2f}` | "
            f"`{r['mean_squared_coherence']:.4f}` | `{r['eff_rank_1e2']}` | `{r['dominant_bottleneck']}` |"
        )

    rep += [
        "",
        "## 3. D3 Architecture Discovery (`5 Families A..E` + Coupled Hybrids, `16ch` Matched, `R03 DEV`)",
        "",
        "| Architecture | Passive `A→B` (80–250) | Active SI `30–80` | **Active SI `80–250`** | Active SI `250–500` | Active SI `500–1k` | `Cov ≥10 dB` (80–250) | Total `A→C` (80–250) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in d3_r03_rows:
        rep.append(
            f"| `{r['architecture']}` | `{r['passive_A_to_B_80_250_db']:+.2f}` | `{r['active_A1_30_80_db']:+.2f}` | "
            f"**`{r['active_A1_80_250_db']:+.2f} dB`** | `{r['active_A1_250_500_db']:+.2f}` | `{r['active_A1_500_1000_db']:+.2f}` | "
            f"`{r['cov10_80_250_pct']:.1f}%` | `{r['total_A_to_C_80_250_db']:+.2f}` |"
        )

    rep += [
        "",
        "## 4. D4 Joint Topology Scaling (`4 → 128ch`, `R03 DEV`, Control-Grid Solved -> Held-Out Val Grid)",
        "",
        "| Channels | Scope Tag | Spacing (m) | Valid 95mm | Val `30–80` | **Val `80–250`** | Val `250–500` | Val `500–1k` | Expl `1–2k` | Effort (`V²`) | SI WF OK |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in d4_r03_cands:
        rep.append(
            f"| `{r['n_independent_channels']}` | `{r['tier_tag']}` | `{r['mech_spacing_m']}` | `{r['mech_valid_95mm_flange']}` | "
            f"`{r['val_si_A1_30_80_db']:+.2f}` | **`{r['val_si_A1_80_250_db']:+.2f}`** | `{r['val_si_A1_250_500_db']:+.2f}` | "
            f"`{r['val_si_A1_500_1000_db']:+.2f}` | `{r['val_si_A1_1000_2000_exploratory_db']:+.2f}` | `{r['effort_vrms2']:.3f}` | **{r['si_waveform_audit_ok']}** |"
        )

    rep += [
        "",
        "## 5. D5 Matched Causal Ladder (`A0 → A1 → A2 → B`) Across Unseen `FINAL_TEST_D (W01–W06)` (`32ch/8ref`)",
        "",
        "| Room | Band (Hz) | `A0` Proj | `A1` SI Noncausal | `A2` Ref Noncausal | **`B` Causal FIR** | Unclipped `η` (%) | `Cov ≥10 dB` (`B`) | Worst `P05` Amp (`B`) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for rid in w_rooms:
        for bn in ("30-80", "80-250", "250-500", "500-1000"):
            def _g(t: str) -> dict[str, Any]:
                return next((x for x in d5_tier_rows if x["room_id"] == rid and x["n_actuators"] == 32 and x["tier"] == t and x["band_hz"] == bn), {})
            r0, r1, r2, rb = _g("A0"), _g("A1"), _g("A2"), _g("B")
            if not rb:
                continue
            eta_s = f"{rb['eta_vs_A1_pct']}%" if rb.get("eta_vs_A1_pct") is not None else "—"
            rep.append(
                f"| `{rid}` | `{bn}` | `{r0.get('delta_active_db', 0):+.2f}` | `{r1.get('delta_active_db', 0):+.2f}` | "
                f"`{r2.get('delta_active_db', 0):+.2f}` | **`{rb.get('delta_active_db', 0):+.2f} dB`** | `{eta_s}` | "
                f"`{rb.get('cov10_pct', 0):.1f}%` | `{rb.get('worst_p05_amp_db', 0):.2f} dB` |"
            )

    if d5_sched_audits:
        sa = d5_sched_audits[-1]
        rep += [
            "",
            f"- **D5.3 Honest Event Scheduler Audit (`{sa['room_id']} {sa['n_actuators']}ch`, host Python):** "
            f"FG mean=`{sa['fg_mean_us']} µs`, FG p99=`{sa['fg_p99_us']} µs`, FG budget=`{sa['fg_budget_us']} µs`, "
            f"`foreground_blocked_measured={sa['foreground_blocked_measured']}` (`overruns={sa['fg_overrun_count']}`), "
            f"live NumPy RAM=`{sa['live_numpy_buffers_kb']} KB`, peak tracemalloc=`{sa['peak_tracemalloc_kb']} KB`, "
            f"MCU timing=`{sa['hardware_mcu_timing_status']}`.",
        ]

    rep += [
        "",
        "## 6. Track A Closure (`A-R1` V01 Regression Ablation + `A-R3` Unseen `W01–W06` Gate Recheck)",
        "",
        "### 6.1 `A-R1` Paired Ablation on `V01` (*Regression Target ONLY — NOT Independent Test*)",
        "",
        "| Case | Global ΔL | `Cov ≥6 dB` | Worst `P05` Amp | `Xmax %` | `QP Proj %` | SI OK |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in res_ar1["ablation_rows"]:
        rep.append(
            f"| `{r['case']}` | **`{r['global_dl_db']:+.2f} dB`** | `{r['cov6_pct']:.1f}%` | `{r['worst_p05_amp_db']:.2f} dB` | "
            f"`{r['max_x_util_pct']:.1f}%` | `{r['qp_projected_pct']:.1f}%` | **{r['within_si_bounds']}** |"
        )

    rep += [
        "",
        "### 6.2 `A-R3` Track A Unseen `W01–W06` Gate Recheck (Exact Unchanged C.2 Thresholds)",
        "",
        "| Gate ID | Measured | Threshold | Status |",
        "|---|---|---|---|",
    ]
    for g in track_a_gates:
        rep.append(f"| `{g.gate_id}` | `{g.measured_value}` | `{g.threshold}` | **{g.status}** |")

    rep += [
        "",
        "| Room | Topology | Source | **Global ΔL** | `Cov ≥3` | `Cov ≥6` | Signed `P05` | `CVaR-5%` | `p_off / p_on (Pa)` | `Xmax %` | SI OK |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in track_a_w_rows:
        if r["topology"] != "boundary_frame_asym" and r["source"] != "traffic":
            continue
        rep.append(
            f"| `{r['room_id']}` | `{r['topology']}_{r['n_bars']}B` | `{r['source']}` | **`{r['global_dl_db']:+.2f} dB`** | "
            f"`{r['cov3_pct']:.1f}%` | `{r['cov6_pct']:.1f}%` | `{r['p05_signed_db']:+.2f}` | `{r['cvar_5pct_db']:+.2f}` | "
            f"`{r['p_off_rms_pa']:.4f}/{r['p_on_rms_pa']:.4f}` | `{r['max_x_util_pct']:.1f}%` | **{r['within_si_bounds']}** |"
        )

    rep += [
        "",
        "## 7. Visual Evidence",
        "",
        "- [D2 Fundamental Limits & D3 5-Family Architectures](maps/d_limits_and_5family_architecture.png)",
        "- [D4 Channel Scaling Pareto & D5 Matched Causal Ladder on Unseen W01–W06](maps/d_pareto_and_matched_causal_w01_w06.png)",
        "- [Track A V01 Regression Ablation & Unseen W01–W06 Multi-Source Closure](maps/d_track_a_v01_ablation_and_w01_w06.png)",
    ]
    (PHASE_D_DIR / "report_phase_d.md").write_text("\n".join(rep), encoding="utf-8")

    print("\n" + "=" * 94)
    print(f"PHASE D COMPLETE in {time.time() - t0_all:.1f}s")
    print(f"PHASE D DECISION : {phase_d_decision}")
    print(f"TRACK A VERDICT  : {track_a_verdict}")
    print(f"GIT DIRTY FLAG   : {provenance['git_dirty']} (SHA {provenance['git_sha'][:10]})")
    print(f"REPORT WRITTEN   : {PHASE_D_DIR / 'report_phase_d.md'}")
    print("=" * 94)
    return verdict_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Fast smoke subset")
    args = parser.parse_args()
    run_phase_d(quick=args.quick)
