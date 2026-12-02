"""
baseline_repro.py
M0 Historical V4.0 Baseline Preservation & Re-Evaluation under V4.1 Canonical Metrics.

Never modifies or overwrites `data/output/v4_quantitative_results.json` or any V4.0 source file.
Reads the committed V4.0 JSON verbatim, re-evaluates the exact V4.0 4-bar controller on the
20x15 floor grid using canonical energy-weighted metrics (metrics.py), and applies the truthful
V4.1 gate engine (gates.py).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as signal
import soundfile as sf

from src.evaluation.gates import (
    compute_overall_verdict,
    evaluate_boolean_gate,
    evaluate_max_threshold_gate,
    evaluate_min_threshold_gate,
)
from src.evaluation.metrics import compute_spatial_metrics_from_waveforms
from src.evaluation.reproducibility import (
    DATA_DIR,
    REPO_ROOT,
    collect_run_manifest,
    file_sha256,
    load_yaml_config,
    save_json,
)

# Allow importing legacy V4.0 modules without modifying them
LEGACY_SRC = REPO_ROOT / "src"
if str(LEGACY_SRC) not in sys.path:
    sys.path.insert(0, str(LEGACY_SRC))


def _load_committed_v40_json() -> tuple[dict[str, Any], str]:
    v40_path = DATA_DIR / "output" / "v4_quantitative_results.json"
    if not v40_path.exists():
        raise FileNotFoundError(f"Committed V4.0 JSON missing: {v40_path}")
    with v40_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data, file_sha256(v40_path)


def _evaluate_v40_spatial_grid_recomputed(
    sources: list[str] | None = None,
    duration_s: float = 14.0,
    eval_start_s: float = 5.0,
    max_order_room: int = 5,
    max_order_grid: int = 4,
) -> dict[str, Any]:
    """
    Re-run the untouched V4.0 4-bar MimoFxLMSAdaptiveV4 controller in memory and evaluate
    its exact 20x15 floor-plan field with the V4.1 canonical energy-weighted metric.
    """
    from fxlms_adaptive_v4 import MimoFxLMSAdaptiveV4
    from room_physics_v4 import FS, ROOM_DIM, RoomAcousticsModelV4
    from speaker_model_v4 import SpeakerModelV4

    if sources is None:
        sources = ["traffic", "karaoke", "construction", "rain"]

    source_files = {
        "traffic": DATA_DIR / "input" / "traffic_urban_noise_48k.wav",
        "karaoke": DATA_DIR / "input" / "karaoke_neighbor_48k.wav",
        "construction": DATA_DIR / "input" / "construction_site_48k.wav",
        "rain": DATA_DIR / "input" / "nature_rain_stream_48k.wav",
    }

    room4 = RoomAcousticsModelV4(fs=FS, max_order=max_order_room, n_bars=4, gap_mm=2.0, glass_mm=6.0)
    room4.compute_all_rirs(verbose=False)
    spk = SpeakerModelV4(fs=FS, v_sat=0.85, upper_lp_hz=700.0)

    grid_x = np.linspace(0.20, ROOM_DIM[0] - 0.20, 20)
    grid_y = np.linspace(0.20, ROOM_DIM[1] - 0.20, 15)
    z_ear = 1.20

    N_seg = int(duration_s * FS)
    eval_start = int(eval_start_s * FS)
    pad = 4096
    w0 = max(0, eval_start - pad)
    offset = eval_start - w0
    n_win = N_seg - w0

    recomputed: dict[str, Any] = {}
    for src in sources:
        wav, fs_read = sf.read(str(source_files[src]))
        if fs_read != FS:
            raise ValueError(f"Expected {FS} Hz WAV for {src}, got {fs_read}")
        seg = np.asarray(wav[:N_seg], dtype=np.float64)

        fxlms = MimoFxLMSAdaptiveV4(room4, spk, fs=FS, loop_delay_us=12.0)
        res = fxlms.run(seg, source_name=src, eval_positions=["center", "corner", "desk", "sofa", "doorway"])

        grid_rirs = room4.compute_grid_rirs(
            grid_x, grid_y, z_ear=z_ear, source_name=src, max_order=max_order_grid
        )
        prim_rirs = grid_rirs["primary"]
        bar_rirs = grid_rirs["bars"]
        n_pts = len(prim_rirs)

        noise_win = seg[w0:N_seg]
        u_wins = [res["u_speakers"][ib, w0:N_seg] for ib in range(room4.n_bars)]

        prim_mat = np.zeros((n_pts, N_seg - eval_start), dtype=np.float64)
        act_mat = np.zeros((n_pts, N_seg - eval_start), dtype=np.float64)
        for m in range(n_pts):
            p_sig = signal.fftconvolve(noise_win, prim_rirs[m])[:n_win]
            s_sig = np.zeros(n_win, dtype=np.float64)
            for ib, bid in enumerate(room4.bar_ids):
                s_sig += signal.fftconvolve(u_wins[ib], bar_rirs[bid][m])[:n_win]
            prim_mat[m] = p_sig[offset:]
            act_mat[m] = (p_sig - s_sig)[offset:]

        modal_m = compute_spatial_metrics_from_waveforms(prim_mat, act_mat, fs=FS, band_hz=(80.0, 250.0))
        broad_m = compute_spatial_metrics_from_waveforms(prim_mat, act_mat, fs=FS, band_hz=(50.0, 1500.0))
        err_atten_db = float(np.mean(res["mse_primary_db"][-30:] - res["mse_residual_db"][-30:]))

        recomputed[src] = {
            "eval_window_s": [eval_start_s, duration_s],
            "grid_spec": {"nx": 20, "ny": 15, "z_m": z_ear, "n_points": n_pts},
            "error_mic_steady_atten_db": round(err_atten_db, 4),
            "spe_final_misalignment_db": round(float(res["spe_misalign_db"][-1]), 4),
            "modal_80_250_hz": modal_m,
            "broadband_50_1500_hz": broad_m,
        }

    return recomputed


def run_m0_baseline_repro(
    sources: list[str] | None = None,
    output_path: str | Path = "results/v4.1/baseline_results.json",
) -> dict[str, Any]:
    """Execute M0 historical snapshot + canonical metric recomputation + truthful verdict."""
    v40_hist, v40_sha = _load_committed_v40_json()
    gate_cfg = load_yaml_config("configs/benchmarks/phase_a_gates.yaml")
    rd_req = gate_cfg["phase_a_gates"]["quiet_mode_oracle_baseline_rd"]

    recomputed = _evaluate_v40_spatial_grid_recomputed(sources=sources)

    # Evaluate V4.0 truthfully against V4.1 R&D Quiet Mode baseline gates (using traffic primary case)
    tr_m = recomputed["traffic"]["modal_80_250_hz"]
    v40_gates = [
        evaluate_min_threshold_gate(
            "V40_GLOBAL_MODAL_80_250",
            "V4.0 4-Bar Traffic Global Energy-Weighted Modal Attenuation (80-250 Hz)",
            tr_m.get("global_energy_atten_db"),
            rd_req["global_modal_80_250_min_db"],
            "dB",
            "baseline_results.json::v40_recomputed_v41_metrics.traffic.modal_80_250_hz",
        ),
        evaluate_min_threshold_gate(
            "V40_COVERAGE_3DB",
            "V4.0 4-Bar Traffic Spatial Coverage >= 3 dB",
            tr_m.get("coverage_ge_3db_pct"),
            rd_req["coverage_ge_3db_min_pct"],
            "%",
            "baseline_results.json::v40_recomputed_v41_metrics.traffic.modal_80_250_hz",
        ),
        evaluate_min_threshold_gate(
            "V40_COVERAGE_6DB",
            "V4.0 4-Bar Traffic Spatial Coverage >= 6 dB",
            tr_m.get("coverage_ge_6db_pct"),
            rd_req["coverage_ge_6db_min_pct"],
            "%",
            "baseline_results.json::v40_recomputed_v41_metrics.traffic.modal_80_250_hz",
        ),
        evaluate_max_threshold_gate(
            "V40_WORST_TAIL_5PCT",
            "V4.0 4-Bar Traffic Worst 5% Tail Amplification",
            tr_m.get("worst_tail_5pct_amp_db"),
            rd_req["worst_tail_5pct_amp_max_db"],
            "dB",
            "baseline_results.json::v40_recomputed_v41_metrics.traffic.modal_80_250_hz",
        ),
        evaluate_min_threshold_gate(
            "V40_ROOM_GENERALIZATION",
            "V4.0 Number of Benchmark Rooms Evaluated",
            1,
            rd_req["min_benchmark_rooms"],
            "rooms",
            "src/room_physics_v4.py::ROOM_DIM",
        ),
        evaluate_boolean_gate(
            "V40_P3_SCHEMA_VALIDATION",
            "V4.0 P3 App JSON Schema Formal Validation",
            None,  # Exported only, never validated in V4.0
            "src/run_pipeline_v4.py:88",
            mandatory=False,
            notes="V4.0 hardcoded P3 status='GO' without schema validation.",
        ),
    ]
    corrected_verdict = compute_overall_verdict(v40_gates, pass_verdict="GO FOR PHYSICAL VALIDATION")

    dataset_paths = [
        DATA_DIR / "input" / "traffic_urban_noise_48k.wav",
        DATA_DIR / "input" / "karaoke_neighbor_48k.wav",
        DATA_DIR / "input" / "construction_site_48k.wav",
        DATA_DIR / "input" / "nature_rain_stream_48k.wav",
    ]
    manifest = collect_run_manifest(
        seed=gate_cfg["metadata"]["random_seed"],
        config_paths=["configs/benchmarks/phase_a_gates.yaml"],
        dataset_paths=dataset_paths,
        eval_window={"duration_s": 14.0, "eval_start_s": 5.0, "fs": 48000},
    )

    payload = {
        "schema_version": "4.1.0",
        "milestone": "M0_baseline_reproduction",
        "provenance": manifest,
        "historical_v40_snapshot": {
            "source_file": "data/output/v4_quantitative_results.json",
            "sha256": v40_sha,
            "baseline_commit": "6ec8503778455c38c42ebe63f4817aac9f206493",
            "reported_overall_verdict": v40_hist["go_nogo_verdict"]["overall"],
            "reported_p0_anc_status": v40_hist["go_nogo_verdict"]["gates"]["P0_ANC_Out_To_In"]["status"],
            "reported_test_c_multisource": v40_hist["test_c_multisource"],
            "reported_test_e_bar_comparison": v40_hist["test_e_bar_comparison"],
        },
        "v40_recomputed_v41_metrics": recomputed,
        "v40_corrected_verdict": corrected_verdict,
    }
    save_json(payload, output_path)
    return payload
