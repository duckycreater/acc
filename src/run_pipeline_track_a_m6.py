"""
run_pipeline_track_a_m6.py
Unified Track A M6 Engineering Validation Runner (`--stage m60`).

Enforces:
  - Drive E: environment redirection (`configure_e_drive_env(force=True)`) BEFORE heavy imports.
  - Programmatic SplitIsolationGuard (`configs/rooms/phase_d1_splits.yaml` & sealed splits blocked).
  - Shared RAM-aware scheduler (`acquire_compute_slot(track="track_a", priority=1)`).
  - Preserves D.1 Six-Bar Asymmetric Architecture (`boundary_frame_asym`, `n_bars=6`, `dayton_nd91_4`)
    + M3 Multisine Bayesian RIR Commissioning (`M3_multisine_bayesian_rir`).
  - Full-episode [0, N) strict SI bounds (`1.0x`), both `wall_monitor` and `roving` SPE,
    and all 8 noise classes across non-sealed rooms.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
import csv
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# 1. Redirect TEMP/TMP/NUMBA/MPL/TORCH/PIP & single-thread BLAS/OMP BEFORE heavy imports!
from src.utils.env_setup import configure_e_drive_env, verify_e_drive_env

configure_e_drive_env(force=True, create_dirs=True)

import matplotlib
matplotlib.use("Agg")
import numpy as np
import psutil
import scipy.signal as signal

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.dsp.adaptive_controllers_c1 import run_closed_loop_streaming_episode
from src.dsp.causal_wiener_m4 import _design_modal_bandpass, compute_ism_scene_rirs
from src.dsp.commissioning_d1 import run_sequential_commissioning_d1
from src.dsp.streaming_plant_c1 import (
    AcousticStreamingPlant,
    EvaluatorC1,
    compute_mon_scene_rirs,
)
from src.dsp.streaming_scheduler_c2 import audit_spatial_zones_and_hotspots
from src.dsp.track_a_closure_d import (
    DualRateAntiWindupBlockRLSD,
    run_a_r1_v01_paired_ablation,
    run_a_r2_calibration_drift_audit,
)
from src.dsp.track_a_m6_diagnostics import (
    build_frozen_d1_controller,
    run_m60_causality_and_isolation_suite,
    run_m60_feedback_drift_stress,
    run_m60_track_a_heapq_scheduler,
    run_m60_two_process_replay,
    run_m60_watchdog_suite,
)
from src.dsp.virtual_sensing_spe_m5 import generate_physical_monitor_mics
from src.evaluation.reproducibility import (
    DATA_DIR,
    collect_run_manifest,
    load_yaml_config,
    save_json,
)
from src.evaluation.split_guard import (
    SplitIsolationGuard,
    assert_room_ids_allowed,
    export_split_audit,
)
from src.evaluation.track_a_m6_gates import (
    evaluate_full_episode_si_bounds,
    evaluate_m60_gates,
    verify_historical_artifacts_intact,
)
from src.optimization.spatial_grids import build_spatial_point_sets
from src.optimization.topology_optimizer_m3 import (
    generate_m3_topology_positions,
    generate_reference_mic_positions,
)
from src.physics.modal_solver import RoomSpec
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml
from src.run_pipeline_phase_b import _load_decimated_audio
from src.run_pipeline_phase_c1 import _generate_split_independent_audio
from src.run_pipeline_phase_c2 import _build_extended_noise_suite
from src.utils.resource_scheduler import acquire_compute_slot


M60_OUT_DIR = REPO_ROOT / "results" / "v4.2" / "track_a_m6" / "m60_gates"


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
            clean = {
                k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                for k, v in r.items()
            }
            w.writerow(clean)


def _load_non_sealed_rooms() -> tuple[dict[str, RoomSpec], dict[str, str]]:
    """
    Load ONLY non-sealed rooms (R01-R10, T01-T04, U01-U04, V01-V04, W01-W06).
    NEVER opens `configs/rooms/phase_d1_splits.yaml`.
    """
    rooms: dict[str, RoomSpec] = {}
    suite_by_rid: dict[str, str] = {}

    b10 = load_yaml_config("configs/rooms/benchmark_10_rooms.yaml")["rooms"]
    for rid, spec in b10.items():
        dims = tuple(float(x) for x in spec["dimensions_m"])
        if "primary_aperture_m" in spec:
            ap = tuple(float(x) for x in spec["primary_aperture_m"])
        else:
            rel = spec["primary_aperture_rel"]
            ap = (dims[0] * float(rel[0]), dims[1] * float(rel[1]), dims[2] * float(rel[2]))
        rooms[rid] = RoomSpec(
            room_id=rid, name=str(spec["name"]), dimensions_m=dims,  # type: ignore[arg-type]
            rt60_s=float(spec["rt60_s"]), primary_aperture_m=ap,  # type: ignore[arg-type]
            held_out=bool(spec.get("held_out", False)),
        )
        suite_by_rid[rid] = "val" if bool(spec.get("held_out", False)) else "dev"

    pb = load_yaml_config("configs/rooms/phase_b_rooms.yaml")["final_test_rooms"]
    for rid, spec in pb.items():
        dims = tuple(float(x) for x in spec["dimensions_m"])
        rel = spec["primary_aperture_rel"]
        ap = (dims[0] * float(rel[0]), dims[1] * float(rel[1]), dims[2] * float(rel[2]))
        rooms[rid] = RoomSpec(
            room_id=rid, name=str(spec["name"]), dimensions_m=dims,  # type: ignore[arg-type]
            rt60_s=float(spec["rt60_s"]), primary_aperture_m=ap,  # type: ignore[arg-type]
            held_out=True,
        )
        suite_by_rid[rid] = "regression_c0"

    pc1 = load_yaml_config("configs/rooms/phase_c1_rooms.yaml")["final_test_c1_rooms"]
    for rid, spec in pc1.items():
        dims = tuple(float(x) for x in spec["dimensions_m"])
        rel = spec["primary_aperture_rel"]
        ap = (dims[0] * float(rel[0]), dims[1] * float(rel[1]), dims[2] * float(rel[2]))
        rooms[rid] = RoomSpec(
            room_id=rid, name=str(spec["name"]), dimensions_m=dims,  # type: ignore[arg-type]
            rt60_s=float(spec["rt60_s"]), primary_aperture_m=ap,  # type: ignore[arg-type]
            held_out=True,
        )
        suite_by_rid[rid] = "regression_c1"

    pc2 = load_yaml_config("configs/rooms/phase_c2_rooms.yaml")["final_test_c2_rooms"]
    for rid, spec in pc2.items():
        dims = tuple(float(x) for x in spec["dimensions_m"])
        rel = spec["primary_aperture_rel"]
        ap = (dims[0] * float(rel[0]), dims[1] * float(rel[1]), dims[2] * float(rel[2]))
        rooms[rid] = RoomSpec(
            room_id=rid, name=str(spec["name"]), dimensions_m=dims,  # type: ignore[arg-type]
            rt60_s=float(spec["rt60_s"]), primary_aperture_m=ap,  # type: ignore[arg-type]
            held_out=True,
        )
        suite_by_rid[rid] = "regression_c2"

    pd_cfg = load_yaml_config("configs/rooms/phase_d_rooms.yaml")
    for spec in pd_cfg["final_test_d_rooms"]:
        rid = str(spec["id"])
        dims = tuple(float(x) for x in spec["dimensions_m"])
        ap = tuple(float(x) for x in spec["primary_aperture_m"])
        rooms[rid] = RoomSpec(
            room_id=rid, name=str(spec["name"]), dimensions_m=dims,  # type: ignore[arg-type]
            rt60_s=float(spec["rt60_s"]), primary_aperture_m=ap,  # type: ignore[arg-type]
            held_out=True,
        )
        suite_by_rid[rid] = "regression_d"

    assert_room_ids_allowed(list(rooms.keys()))
    return rooms, suite_by_rid


def _worker_init() -> None:
    """Ensure every ProcessPoolExecutor worker enforces E: env and SplitIsolationGuard."""
    configure_e_drive_env(force=True, create_dirs=True)
    SplitIsolationGuard.install(mode="m6_development")


def _run_room_task(task: dict[str, Any]) -> dict[str, Any]:
    """Commission and evaluate one non-sealed room (called in-process or via ProcessPoolExecutor)."""
    assert_room_ids_allowed([task["room_id"]])
    room = RoomSpec(
        room_id=task["room_id"],
        name=task["name"],
        dimensions_m=tuple(task["dimensions_m"]),
        rt60_s=float(task["rt60_s"]),
        primary_aperture_m=tuple(task["primary_aperture_m"]),
        held_out=bool(task["held_out"]),
    )
    suite = task["suite"]
    fs_hz = int(task["fs_hz"])
    ism_order = int(task["ism_order"])
    duration_s = float(task["duration_s"])
    eval_start_s = float(task["eval_start_s"])
    src_list = list(task["src_list"])
    include_4b = bool(task["include_4b"])
    audio_map: dict[str, np.ndarray] = task["audio_map"]
    cal_audio: np.ndarray = task["cal_audio"]

    spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10))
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
    band_modal = (80.0, 250.0)
    eff_fb = 0.05 * (10.0 ** (-18.0 / 20.0))
    elec_delay_us = 300.0
    N_ep = int(round(duration_s * fs_hz))
    ev0 = int(round(eval_start_s * fs_hz))
    evaluator = EvaluatorC1(band_hz=band_modal)
    sos_bp = _design_modal_bandpass(fs_hz, band_hz=band_modal)

    bars_6 = generate_m3_topology_positions(room, "boundary_frame_asym", 6)
    sc_6 = compute_ism_scene_rirs(
        room, bars_6, refs, grids.control_coords, grids.validation_coords,
        fs_sim=fs_hz, max_order=ism_order, rir_len_s=0.16, distributed_aperture=True,
    )
    mon_6 = compute_mon_scene_rirs(room, bars_6, phys_mics, fs_sim=fs_hz, max_order=ism_order, rir_len_s=0.16)
    cal_6 = run_sequential_commissioning_d1(
        room, bars_6, grids.control_coords, sc_6, mon_6, spk, cal_audio,
        spe_method="M3_multisine_bayesian_rir",
        n_cal_points=24,
        electrical_delay_us=elec_delay_us,
        fs_hz=fs_hz,
        spe_probe_s_per_pt=3.1,
        band_hz=band_modal,
        replicate_tag=f"m60_{room.room_id}_6b",
        ism_order=ism_order,
    )
    comm_rows = [{
        "room_id": room.room_id,
        "suite": suite,
        "topology": "boundary_frame_asym",
        "n_bars": 6,
        **cal_6["audit"],
    }]

    ep_rows: list[dict[str, Any]] = []
    si_rows: list[dict[str, Any]] = []

    for src_name in src_list:
        ep_seed = stable_seed_sha256("m60_ep", room.room_id, "boundary_frame_asym", 6, src_name)
        pl = AcousticStreamingPlant(
            sc_6, mon_6, spk, audio_map[src_name],
            n_samples=N_ep, eval_start_sample=ev0,
            electrical_delay_us=elec_delay_us, eff_fb_gain=eff_fb,
            band_hz=band_modal, noise_seed=ep_seed,
        )
        ct = build_frozen_d1_controller(
            cal_6, spk, n_refs=pl.R, eff_fb_gain=eff_fb,
            block_size_samples=1, fs_hz=fs_hz, band_hz=band_modal,
            seed=ep_seed + 17,
        )
        run_closed_loop_streaming_episode(pl, ct, block_size_samples=1)
        priv = pl.export_private_state()
        met = evaluator.observe(priv, eval_start_sample=ev0)
        si_full = evaluate_full_episode_si_bounds(priv, spk, power_window_s=0.25, si_tolerance=1.0)
        d_bp = signal.sosfilt(sos_bp, priv.d_eval_true, axis=1)[:, ev0:]
        r_bp = signal.sosfilt(sos_bp, priv.p_res_eval_true, axis=1)[:, ev0:]
        sp_aud = audit_spatial_zones_and_hotspots(
            grids.validation_coords, room.dimensions_m,
            np.mean(d_bp ** 2, axis=1), np.mean(r_bp ** 2, axis=1),
        )
        all_fin = bool(
            np.all(np.isfinite(priv.u_volts_applied))
            and np.all(np.isfinite(priv.p_res_eval_true))
            and si_full["all_finite"]
        )
        ep_rows.append({
            "room_id": room.room_id,
            "suite": suite,
            "topology": "boundary_frame_asym",
            "n_bars": 6,
            "noise_type": src_name,
            "global_dl_db": round(float(met["global_energy_atten_db"]), 3),
            "cov3_pct": round(float(met["coverage_ge_3db_pct"]), 2),
            "cov6_pct": round(float(met["coverage_ge_6db_pct"]), 2),
            "p05_signed_db": sp_aud["p05_signed_db"],
            "worst_p05_amp_db": round(float(met["worst_tail_5pct_amp_db"]), 3),
            "cvar_5pct_db": sp_aud["cvar_5pct_worst_db"],
            "hotspot_gt_1db_pct": sp_aud["hotspot_gt_1db_volume_pct"],
            "max_v_peak_v": si_full["max_v_peak_v"],
            "max_x_peak_mm": si_full["max_x_peak_mm"],
            "max_x_util_pct": si_full["max_x_util_pct"],
            "max_p_active_w": si_full["max_p_active_w"],
            "max_p_window_025s_peak_w": si_full["max_p_window_025s_peak_w"],
            "within_si_bounds": si_full["within_full_episode_si_bounds"],
            "within_full_episode_si_bounds": si_full["within_full_episode_si_bounds"],
            "all_outputs_finite": all_fin,
            "min_mimo_gm_db": round(min((t["min_gm_db"] for t in ct.projector.trace), default=60.0), 2),
        })
        si_rows.append({
            "label": f"{room.room_id}_6B_asym_{src_name}",
            "room_id": room.room_id,
            "topology": "boundary_frame_asym",
            "n_bars": 6,
            "noise_type": src_name,
            **{k: v for k, v in si_full.items() if k not in ("startup_window", "steady_window")},
        })

    # Restore U04 4B QP excursion closure check
    if include_4b:
        prim_cache = {
            "prim_to_ref": sc_6["prim_to_ref"],
            "prim_to_ctrl": sc_6["prim_to_ctrl"],
            "prim_to_eval": sc_6["prim_to_eval"],
        }
        bars_4 = generate_m3_topology_positions(room, "boundary_array", 4)
        sc_4 = compute_ism_scene_rirs(
            room, bars_4, refs, grids.control_coords, grids.validation_coords,
            fs_sim=fs_hz, max_order=ism_order, rir_len_s=0.16, distributed_aperture=True,
            cached_primary=prim_cache,
        )
        mon_4 = compute_mon_scene_rirs(room, bars_4, phys_mics, fs_sim=fs_hz, max_order=ism_order, rir_len_s=0.16)
        cal_4 = run_sequential_commissioning_d1(
            room, bars_4, grids.control_coords, sc_4, mon_4, spk, cal_audio,
            spe_method="M3_multisine_bayesian_rir", n_cal_points=24,
            electrical_delay_us=elec_delay_us, fs_hz=fs_hz, spe_probe_s_per_pt=3.1,
            band_hz=band_modal, cached_rmt_bundle=cal_6["rmt_cache_bundle"],
            replicate_tag=f"m60_{room.room_id}_4b", ism_order=ism_order,
        )
        ep_seed_4 = stable_seed_sha256("m60_ep", room.room_id, "boundary_array", 4, "traffic")
        pl_4 = AcousticStreamingPlant(
            sc_4, mon_4, spk, audio_map["traffic"],
            n_samples=N_ep, eval_start_sample=ev0,
            electrical_delay_us=elec_delay_us, eff_fb_gain=eff_fb,
            band_hz=band_modal, noise_seed=ep_seed_4,
        )
        ct_4 = build_frozen_d1_controller(
            cal_4, spk, n_refs=pl_4.R, eff_fb_gain=eff_fb,
            block_size_samples=1, fs_hz=fs_hz, band_hz=band_modal, seed=ep_seed_4 + 17,
        )
        run_closed_loop_streaming_episode(pl_4, ct_4, block_size_samples=1)
        priv_4 = pl_4.export_private_state()
        met_4 = evaluator.observe(priv_4, eval_start_sample=ev0)
        si_4 = evaluate_full_episode_si_bounds(priv_4, spk, power_window_s=0.25, si_tolerance=1.0)
        ep_rows.append({
            "room_id": room.room_id,
            "suite": suite,
            "topology": "boundary_array",
            "n_bars": 4,
            "noise_type": "traffic",
            "global_dl_db": round(float(met_4["global_energy_atten_db"]), 3),
            "cov3_pct": round(float(met_4["coverage_ge_3db_pct"]), 2),
            "cov6_pct": round(float(met_4["coverage_ge_6db_pct"]), 2),
            "p05_signed_db": met_4["p05_signed_db"],
            "worst_p05_amp_db": round(float(met_4["worst_tail_5pct_amp_db"]), 3),
            "cvar_5pct_db": met_4["worst_5pct_tail_mean_db"],
            "hotspot_gt_1db_pct": 0.0,
            "max_v_peak_v": si_4["max_v_peak_v"],
            "max_x_peak_mm": si_4["max_x_peak_mm"],
            "max_x_util_pct": si_4["max_x_util_pct"],
            "max_p_active_w": si_4["max_p_active_w"],
            "max_p_window_025s_peak_w": si_4["max_p_window_025s_peak_w"],
            "within_si_bounds": si_4["within_full_episode_si_bounds"],
            "within_full_episode_si_bounds": si_4["within_full_episode_si_bounds"],
            "all_outputs_finite": bool(si_4["all_finite"]),
            "min_mimo_gm_db": round(min((t["min_gm_db"] for t in ct_4.projector.trace), default=60.0), 2),
        })
        si_rows.append({
            "label": f"{room.room_id}_4B_array_traffic",
            "room_id": room.room_id,
            "topology": "boundary_array",
            "n_bars": 4,
            "noise_type": "traffic",
            **{k: v for k, v in si_4.items() if k not in ("startup_window", "steady_window")},
        })

    return {
        "room_id": room.room_id,
        "comm_rows": comm_rows,
        "ep_rows": ep_rows,
        "si_rows": si_rows,
    }


def _render_m60_report(verdict: dict[str, Any], out_dir: Path) -> str:
    lines = [
        "# Track A — M6.0 Regression & Gate Restoration Report",
        "",
        f"- **Verdict:** `{verdict['verdict']}`",
        f"- **Mandatory Gates Passed:** `{verdict['mandatory_passed_count']} / {verdict['mandatory_total_count']}`",
        "",
        "## Mandatory Gates (`M60_G0..M60_G14`)",
        "",
        "| Gate ID | Status | Measured | Threshold | Notes |",
        "|---|---|---|---|---|",
    ]
    for g in verdict["mandatory_gates"]:
        meas = f"{g['measured_value']} {g.get('unit', '')}".strip()
        lines.append(
            f"| `{g['gate_id']}` | **{g['status']}** | `{meas}` | `{g['threshold']}` | {g.get('notes', '')} |"
        )
    lines.extend([
        "",
        "## Stretch Targets (Tracked Separately)",
        "",
        "| Stretch Target | Status | Measured | Threshold |",
        "|---|---|---|---|",
    ])
    for s in verdict["stretch_targets"]:
        meas = f"{s['measured_value']} {s.get('unit', '')}".strip()
        lines.append(
            f"| `{s['gate_id']}` | `{s['status']}` | `{meas}` | `{s['threshold']}` |"
        )
    lines.extend(["", "## NOT VERIFIED Boundaries", ""])
    for nv in verdict["not_verified"]:
        lines.append(f"- **`{nv['id']}`** (`{nv['status']}`): {nv['reason']}")
    text = "\n".join(lines) + "\n"
    (out_dir / "report_m60.md").write_text(text, encoding="utf-8")
    return text


def run_m60_pipeline(
    *,
    smoke: bool = False,
    allow_dirty: bool = False,
    workers: int | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    t_start = time.time()
    target_dir = out_dir or M60_OUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    env_audit = verify_e_drive_env()
    if not env_audit["ok"]:
        raise RuntimeError(f"Drive E: environment verification failed: {env_audit['violations']}")

    with SplitIsolationGuard(mode="m6_development") as split_guard:
        cfg = load_yaml_config("configs/benchmarks/track_a_m6_gates.yaml")
        rooms, suite_by_rid = _load_non_sealed_rooms()
        spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10))

        fs_hz = int(cfg["episode_windows"]["fs_hz"])
        duration_s = 7.0 if smoke else float(cfg["episode_windows"]["duration_s"])
        eval_start_s = 3.5 if smoke else float(cfg["episode_windows"]["acoustic_eval_start_s"])
        ism_order = 6 if smoke else 8
        all_8 = list(cfg["noise_classes_all_8"])

        base_wavs = {
            "traffic": _load_decimated_audio(DATA_DIR / "input" / "traffic_urban_noise_48k.wav", fs_hz),
            "karaoke": _load_decimated_audio(DATA_DIR / "input" / "karaoke_neighbor_48k.wav", fs_hz),
            "construction": _load_decimated_audio(DATA_DIR / "input" / "construction_site_48k.wav", fs_hz),
            "rain": _load_decimated_audio(DATA_DIR / "input" / "nature_rain_stream_48k.wav", fs_hz),
        }
        split_audio: dict[str, dict[str, np.ndarray]] = {}
        cal_audio: dict[str, np.ndarray] = {}
        for sp_key in ("dev", "val", "regression_c1", "regression_c2", "regression_d"):
            aud_s, _ = _build_extended_noise_suite(base_wavs, fs_hz, sp_key, duration_s=max(16.0, duration_s + 2.0))
            split_audio[sp_key] = aud_s
            cal_audio[sp_key] = _generate_split_independent_audio(
                base_wavs["traffic"],
                fs_hz,
                split_seed=stable_seed_sha256("m60_cal_stream", sp_key),
                duration_s=24.0,
                use_raw_for_regression=False,
            )

        requested_workers = 1 if (smoke or workers is None) else max(1, min(int(workers), 1))
        outer_slot_id = os.environ.get("ACOUSTIC_ACTIVE_SLOT_ID", "").strip()
        outer_slot_valid = False
        if outer_slot_id:
            sched_dir = Path(os.environ.get("ACOUSTIC_SCHEDULER_DIR", "E:/acoustic_cache/scheduler"))
            state_file = sched_dir / "state.json"
            if state_file.exists():
                try:
                    st_data = json.loads(state_file.read_text(encoding="utf-8"))
                    outer_slot_valid = any(
                        isinstance(s, dict) and s.get("slot_id") == outer_slot_id
                        for s in st_data.get("active_slots", [])
                    )
                except (OSError, json.JSONDecodeError, ValueError):
                    outer_slot_valid = False
        slot_ctx = (
            contextlib.nullcontext(SimpleNamespace(recommended_workers=1))
            if outer_slot_valid
            else acquire_compute_slot(
                track="track_a",
                est_ram_gb=2.5,
                priority=1,
                workers=max(1, int(requested_workers)),
                per_worker_ram_gb=0.6,
                label="m60_gates",
            )
        )
        with slot_ctx as slot:
            n_workers = 1 if smoke else min(int(requested_workers), max(1, int(slot.recommended_workers)))

            # 1. Causality & Isolation + 2-Process SHA-256 Replay
            causality_res = run_m60_causality_and_isolation_suite(spk)
            replay_res = run_m60_two_process_replay(REPO_ROOT)

            # 2. Room x Noise Evaluation Tasks (Non-sealed rooms ONLY)
            if smoke:
                room_plan = [
                    ("R03", ["traffic", "rain"], False),
                    ("U04", ["traffic", "rain"], True),
                    ("V01", ["traffic", "rain"], False),
                    ("W01", all_8, False),
                ]
            else:
                room_plan = [
                    ("R03", ["traffic", "rain"], False),
                    ("R07", ["traffic", "rain"], False),
                    *[("U0" + str(k), ["traffic", "rain"], k == 4) for k in range(1, 5)],
                    *[("V0" + str(k), all_8, False) for k in range(1, 5)],
                    *[("W0" + str(k), all_8, False) for k in range(1, 7)],
                ]

            tasks: list[dict[str, Any]] = []
            for rid, srcs, inc_4b in room_plan:
                rm = rooms[rid]
                sp_key = suite_by_rid[rid]
                tasks.append({
                    "room_id": rm.room_id,
                    "name": rm.name,
                    "dimensions_m": list(rm.dimensions_m),
                    "rt60_s": rm.rt60_s,
                    "primary_aperture_m": list(rm.primary_aperture_m),
                    "held_out": rm.held_out,
                    "suite": sp_key,
                    "fs_hz": fs_hz,
                    "ism_order": ism_order,
                    "duration_s": duration_s,
                    "eval_start_s": eval_start_s,
                    "src_list": srcs,
                    "include_4b": inc_4b,
                    "audio_map": split_audio[sp_key],
                    "cal_audio": cal_audio[sp_key],
                })

            comm_rows: list[dict[str, Any]] = []
            room_noise_rows: list[dict[str, Any]] = []
            si_rows: list[dict[str, Any]] = []

            if n_workers > 1 and len(tasks) > 1:
                with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init) as ex:
                    for out in ex.map(_run_room_task, tasks):
                        comm_rows.extend(out["comm_rows"])
                        room_noise_rows.extend(out["ep_rows"])
                        si_rows.extend(out["si_rows"])
            else:
                for t in tasks:
                    out = _run_room_task(t)
                    comm_rows.extend(out["comm_rows"])
                    room_noise_rows.extend(out["ep_rows"])
                    si_rows.extend(out["si_rows"])

            # 3. R03 DEV Adversarial Suites: Watchdog (3 modes), Feedback Drift (+3/+6 dB + HF), A-R2 Drift, heapq
            r03 = rooms["R03"]
            grids_r03 = build_spatial_point_sets(
                r03,
                {"wall_margin_m": 0.35, "control_grid_xy": [4, 3], "control_heights_m": [1.05, 1.45], "validation_grid_xy": [10, 10], "validation_heights_m": [0.90, 1.20, 1.55]},
            )
            bars_r03 = generate_m3_topology_positions(r03, "boundary_frame_asym", 6)
            refs_r03 = generate_reference_mic_positions(r03, n_refs=2)
            phys_r03 = generate_physical_monitor_mics(r03, n_mics=8)
            sc_r03 = compute_ism_scene_rirs(r03, bars_r03, refs_r03, grids_r03.control_coords, grids_r03.validation_coords, fs_sim=fs_hz, max_order=ism_order, rir_len_s=0.16, distributed_aperture=True)
            mon_r03 = compute_mon_scene_rirs(r03, bars_r03, phys_r03, fs_sim=fs_hz, max_order=ism_order, rir_len_s=0.16)
            cal_r03 = run_sequential_commissioning_d1(
                r03, bars_r03, grids_r03.control_coords, sc_r03, mon_r03, spk, cal_audio["dev"],
                spe_method="M3_multisine_bayesian_rir", n_cal_points=24, spe_probe_s_per_pt=3.1,
                fs_hz=fs_hz, band_hz=(80.0, 250.0), replicate_tag="m60_r03_stress", ism_order=ism_order,
            )

            watchdog_res = run_m60_watchdog_suite(r03, spk, sc_r03, mon_r03, cal_r03, split_audio["dev"]["traffic"])
            for sname, sres in watchdog_res["scenarios"].items():
                si_rows.append({
                    "label": f"watchdog_{sname}",
                    "room_id": "R03",
                    "topology": "boundary_frame_asym",
                    "n_bars": 6,
                    "noise_type": sname,
                    "within_full_episode_si_bounds": sres["within_full_episode_si_bounds"],
                    "all_finite": sres["all_outputs_finite"],
                })

            fb_stress_res = run_m60_feedback_drift_stress(r03, spk, sc_r03, mon_r03, cal_r03, split_audio["dev"]["traffic"])
            for cname, cres in fb_stress_res["cases"].items():
                si_rows.append({
                    "label": f"fb_stress_{cname}",
                    "room_id": "R03",
                    "topology": "boundary_frame_asym",
                    "n_bars": 6,
                    "noise_type": cname,
                    "within_full_episode_si_bounds": cres["within_full_episode_si_bounds"],
                    "all_finite": cres["all_outputs_finite"],
                    "max_v_peak_v": cres["max_v_peak_v"],
                    "max_x_peak_mm": cres["max_x_peak_mm"],
                    "max_p_active_w": cres["max_p_active_w"],
                    "max_p_window_025s_peak_w": cres["max_p_window_025s_peak_w"],
                })

            drift_rows = run_a_r2_calibration_drift_audit(
                r03, spk, split_audio["dev"]["traffic"], cal_audio["dev"], fs_hz=fs_hz, ism_order=ism_order,
            )
            for dr in drift_rows:
                si_rows.append({
                    "label": f"ar2_{dr['scenario']}",
                    "room_id": "R03",
                    "topology": "boundary_frame_asym",
                    "n_bars": 6,
                    "noise_type": dr["scenario"],
                    "within_full_episode_si_bounds": dr["within_si_bounds"],
                    "all_finite": True,
                    "max_v_peak_v": dr["max_v_peak_v"],
                    "max_x_peak_mm": dr["max_x_peak_mm"],
                    "max_p_active_w": dr["max_p_active_w"],
                    "max_p_window_025s_peak_w": dr["max_p_window_025s_peak_w"],
                })

            # 4. V01 A-R1 Paired Ablation Regression (exact Phase C.2/D `final_test_c2` regression target)
            aud_ar1, _ = _build_extended_noise_suite(base_wavs, fs_hz, "final_test_c2", duration_s=16.0)
            cal_ar1 = _generate_split_independent_audio(
                base_wavs["traffic"],
                fs_hz,
                split_seed=stable_seed_sha256("cal_stream", "final_test_c2"),
                duration_s=24.0,
                use_raw_for_regression=False,
            )
            ar1_res = run_a_r1_v01_paired_ablation(
                rooms["V01"], spk, aud_ar1["traffic"], cal_ar1,
                fs_hz=fs_hz, ism_order=8, duration_s=14.0, eval_start_s=6.0,
            )
            v01_rows = ar1_res["ablation_rows"]
            for vr in v01_rows:
                if "voltage_only" not in vr["case"]:
                    si_rows.append({
                        "label": f"v01_ar1_{vr['case']}",
                        "room_id": "V01",
                        "topology": "ablation",
                        "n_bars": 6,
                        "noise_type": "traffic",
                        "within_full_episode_si_bounds": vr["within_si_bounds"],
                        "all_finite": True,
                        "max_v_peak_v": vr["max_v_peak_v"],
                        "max_x_peak_mm": vr["max_x_peak_mm"],
                        "max_p_active_w": vr["max_p_active_w"],
                    })

            # 5. Track A heapq Discrete-Event FG/BG Scheduler (Generous vs Tight Deadline Stress)
            hq_gen = run_m60_track_a_heapq_scheduler(
                spk, sc_r03, mon_r03, cal_r03, split_audio["dev"]["traffic"],
                duration_s=4.0 if smoke else 6.0, eval_start_s=1.5 if smoke else 2.0,
                bg_deadline_ms=64.0, fg_budget_us=250.0, seed=stable_seed_sha256("hq_gen"),
            )
            tight_ms = max(0.01, round(0.5 * float(hq_gen["bg_mean_ms"]), 3))
            # Use 0.01 ms if bg_mean_ms is very small, or 0.5*bg_mean_ms capped at 0.5 ms to guarantee real deadline misses
            tight_ms = min(tight_ms, 0.25)
            hq_tight = run_m60_track_a_heapq_scheduler(
                spk, sc_r03, mon_r03, cal_r03, split_audio["dev"]["traffic"],
                duration_s=4.0 if smoke else 6.0, eval_start_s=1.5 if smoke else 2.0,
                bg_deadline_ms=tight_ms, fg_budget_us=250.0, seed=stable_seed_sha256("hq_tight"),
            )
            heapq_res = {"generous_deadline": hq_gen, "tight_deadline": hq_tight}
            for hlbl, hres in heapq_res.items():
                si_rows.append({
                    "label": f"heapq_{hlbl}",
                    "room_id": "R03",
                    "topology": "boundary_frame_asym",
                    "n_bars": 6,
                    "noise_type": hlbl,
                    "within_full_episode_si_bounds": hres["within_full_episode_si_bounds"],
                    "all_finite": hres["all_outputs_finite"],
                    "max_v_peak_v": hres["max_v_peak_v"],
                    "max_x_peak_mm": hres["max_x_peak_mm"],
                    "max_p_active_w": hres["max_p_active_w"],
                    "max_p_window_025s_peak_w": hres["max_p_window_025s_peak_w"],
                })

            # 6. Historical artifact integrity & provenance manifest
            hist_hashes = verify_historical_artifacts_intact(REPO_ROOT)
            manifest = collect_run_manifest(
                seed=20261212,
                config_paths=[
                    "configs/benchmarks/track_a_m6_gates.yaml",
                    "configs/rooms/benchmark_10_rooms.yaml",
                    "configs/rooms/phase_b_rooms.yaml",
                    "configs/rooms/phase_c1_rooms.yaml",
                    "configs/rooms/phase_c2_rooms.yaml",
                    "configs/rooms/phase_d_rooms.yaml",
                    "configs/speakers/drivers.yaml",
                ],
                eval_window={
                    "acoustic_eval_start_s": eval_start_s,
                    "duration_s": duration_s,
                    "si_eval_start_sample": 0,
                    "si_tolerance": 1.0,
                },
            )
            manifest["smoke_mode"] = bool(smoke)
            manifest["n_workers_used"] = int(n_workers)
            manifest["wall_time_s"] = round(time.time() - t_start, 2)
            manifest["system_ram_used_gb"] = round(psutil.virtual_memory().used / (1024.0 ** 3), 3)

            split_audit = export_split_audit(target_dir / "split_isolation_audit.json", split_guard)
            evidence = {
                "split_isolation_audit": split_audit,
                "historical_hashes": hist_hashes,
                "e_drive_env": env_audit,
                "git_dirty": bool(manifest["git_dirty"]),
                "causality_and_isolation": causality_res,
                "two_process_replay": replay_res,
                "commissioning_rows": comm_rows,
                "room_noise_rows": room_noise_rows,
                "full_episode_si_rows": si_rows,
                "watchdog_stress": watchdog_res,
                "stability_stress": fb_stress_res,
                "calibration_drift_rows": drift_rows,
                "v01_ablation_rows": v01_rows,
                "heapq_scheduler": heapq_res,
            }
            verdict = evaluate_m60_gates(cfg, evidence, allow_dirty=allow_dirty)

        # Persist all M6.0 artifacts under results/v4.2/track_a_m6/m60_gates/
        _write_csv(target_dir / "commissioning_audit.csv", comm_rows)
        _write_csv(target_dir / "per_room_noise_results.csv", room_noise_rows)
        _write_csv(target_dir / "full_episode_si_bounds.csv", si_rows)
        _write_csv(target_dir / "v01_ablation.csv", v01_rows)
        _write_csv(target_dir / "calibration_drift.csv", drift_rows)
        save_json({"causality_and_isolation": causality_res, "two_process_replay": replay_res}, target_dir / "causality_and_replay.json")
        save_json(watchdog_res, target_dir / "watchdog_stress.json")
        save_json(fb_stress_res, target_dir / "stability_stress.json")
        save_json(heapq_res, target_dir / "heapq_scheduler_audit.json")
        save_json(hist_hashes, target_dir / "artifact_hashes.json")
        save_json(manifest, target_dir / "manifest.json")
        save_json(verdict, target_dir / "gate_verdict.json")
        _render_m60_report(verdict, target_dir)

    return verdict


def main() -> int:
    parser = argparse.ArgumentParser(description="Track A M6 Engineering Validation Runner")
    parser.add_argument("--stage", choices=["m60", "m61", "m62", "m63", "m64"], default="m60")
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke validation across representative non-sealed rooms")
    parser.add_argument("--allow-dirty", action="store_true", help="Allow uncommitted git changes during pre-commit dev runs")
    parser.add_argument("--workers", type=int, default=None, help="Max ProcessPoolExecutor workers (capped by resource_scheduler)")
    parser.add_argument("--n-rooms", type=int, default=108, help="Number of MC rooms for M6.1 (>= 100 in full mode)")
    args = parser.parse_args()

    if args.stage == "m61":
        from src.dsp.track_a_m61_montecarlo import run_m61_monte_carlo

        out_dir = REPO_ROOT / "results" / "v4.2" / "track_a_m6" / ("m61_smoke" if args.smoke else "m61_montecarlo")
        n_rooms = min(8, int(args.n_rooms)) if args.smoke else max(100, int(args.n_rooms))
        dur_s = 6.0 if args.smoke else 10.0
        ev_s = 2.5 if args.smoke else 4.5
        with acquire_compute_slot(
            track="track_a", est_ram_gb=1.2, priority=1, workers=1, timeout_s=600.0,
            label=("m61_smoke" if args.smoke else "m61_montecarlo_full"),
        ):
            summary = run_m61_monte_carlo(
                output_dir=out_dir, n_rooms=n_rooms, duration_s=dur_s, eval_start_s=ev_s,
                smoke_mode=bool(args.smoke),
            )
        print(f"[M6.1] Completed {summary['n_rooms']} rooms / {summary['n_episodes_total']} episodes in {summary['wall_time_s']}s")
        print(f"[M6.1] Artifacts: {out_dir}")
        return 0

    if args.stage == "m62":
        from src.dsp.track_a_m62_controllers import run_m62_paired_ablations

        out_dir = REPO_ROOT / "results" / "v4.2" / "track_a_m6" / ("m62_smoke" if args.smoke else "m62_controllers")
        with acquire_compute_slot(
            track="track_a", est_ram_gb=1.2, priority=1, workers=1, timeout_s=600.0,
            label=("m62_smoke" if args.smoke else "m62_controllers_full"),
        ):
            summary = run_m62_paired_ablations(
                output_dir=out_dir, smoke_mode=bool(args.smoke),
                duration_s=(6.0 if args.smoke else 12.0),
                eval_start_s=(2.5 if args.smoke else 5.0),
            )
        print(f"[M6.2] Selected candidate: {summary['selected_candidate']} in {summary['wall_time_s']}s")
        print(f"[M6.2] Artifacts: {out_dir}")
        return 0

    if args.stage == "m63":
        from src.dsp.track_a_m63_embedded import run_m63_embedded_feasibility

        out_dir = REPO_ROOT / "results" / "v4.2" / "track_a_m6" / ("m63_smoke" if args.smoke else "m63_embedded")
        with acquire_compute_slot(
            track="track_a", est_ram_gb=1.0, priority=1, workers=1, timeout_s=600.0,
            label=("m63_smoke" if args.smoke else "m63_embedded_full"),
        ):
            summary = run_m63_embedded_feasibility(output_dir=out_dir, smoke_mode=bool(args.smoke))
        print(f"[M6.3] Completed embedded profile in {summary['wall_time_s']}s (chipset_locked={summary['chipset_locked']})")
        print(f"[M6.3] Artifacts: {out_dir}")
        return 0

    if args.stage == "m64":
        from src.evaluation.track_a_m64_acceptance import evaluate_m64_acceptance

        track_root = REPO_ROOT / "results" / "v4.2" / "track_a_m6"
        out_dir = track_root / "m64_acceptance"
        verdict = evaluate_m64_acceptance(track_a_root=track_root, output_dir=out_dir)
        print(f"[M6.4] M7 Decision: {verdict['m7_decision']} (Mandatory: {verdict['mandatory_passed']}/{verdict['mandatory_total']}, Stretch: {verdict['stretch_passed']}/{verdict['stretch_total']})")
        print(f"[M6.4] Artifacts: {out_dir}")
        return 0

    verdict = run_m60_pipeline(
        smoke=bool(args.smoke),
        allow_dirty=bool(args.allow_dirty),
        workers=args.workers,
    )
    print(f"[M6.0] Verdict: {verdict['verdict']}")
    print(f"[M6.0] Artifacts: {M60_OUT_DIR}")
    return 0 if verdict["all_mandatory_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
