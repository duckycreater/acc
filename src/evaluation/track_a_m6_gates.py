"""
track_a_m6_gates.py
Unified M6.0 Track A Gate Evaluator, Full-Episode [0, N) SI Bounds Checker,
and Frozen Baseline Artifact Integrity Verifier.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from src.dsp.streaming_plant_c1 import PrivatePlantState
from src.evaluation.contract_d1 import verify_frozen_baseline_hashes
from src.evaluation.gates import (
    GateResult,
    evaluate_boolean_gate,
    evaluate_max_threshold_gate,
    evaluate_min_threshold_gate,
)
from src.evaluation.reproducibility import REPO_ROOT
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2


def evaluate_full_episode_si_bounds(
    priv_state: PrivatePlantState,
    speaker: SpeakerDigitalTwinV2,
    power_window_s: float = 0.25,
    si_tolerance: float = 1.0,
) -> dict[str, Any]:
    """
    Evaluate strict physical SI bounds across the ENTIRE episode [0, N) (`eval_start_sample=0`),
    with ZERO [0, 6s) startup-transient exclusion and ZERO 1.025x slack (unless explicitly overridden).
    Checks:
      - |u_volts_applied| <= Vmax * si_tolerance
      - |x_cone_m| <= Xmax * si_tolerance
      - mean(v * i) over [0, N) <= Pmax * si_tolerance
      - max rolling `power_window_s` mean(v * i) over [0, N) <= Pmax * si_tolerance
      - steady_window mean(v * i) <= Pmax * si_tolerance (if steady_window present)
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


def verify_historical_artifacts_intact(repo_root: Path | None = None) -> dict[str, Any]:
    """
    Verify frozen Phase C.2 and Phase D artifact SHA-256 hashes (via `verify_frozen_baseline_hashes`)
    and capture read-only SHA-256 checksums of Phase C.1 and Phase D.1 deliverables.
    """
    root = repo_root or REPO_ROOT
    base = verify_frozen_baseline_hashes()

    extra_paths = {
        "phase_c1_acceptance_verdict": root / "results/v4.1/phase_c1/acceptance_verdict.json",
        "phase_d1_acceptance_verdict": root / "results/v4.2/phase_d1/acceptance_verdict.json",
        "phase_d1_manifest": root / "results/v4.2/phase_d1/manifest.json",
        "phase_d1_report": root / "results/v4.2/phase_d1/report_phase_d1.md",
        "phase_d1_track_a_verdict": root / "results/v4.2/phase_d1/track_a/gate_recheck_xa01_xa06.json",
    }
    extra_hashes: dict[str, str] = {}
    extra_present = True
    for k, p in extra_paths.items():
        if p.exists():
            extra_hashes[k] = hashlib.sha256(p.read_bytes()).hexdigest()
        else:
            extra_hashes[k] = "MISSING"
            extra_present = False

    return {
        "all_frozen_baselines_intact": bool(base["all_frozen_baselines_intact"] and extra_present),
        "pinned_c2_and_d": base["files"],
        "historical_c1_and_d1_sha256": extra_hashes,
    }


def evaluate_m60_gates(
    cfg: dict[str, Any],
    evidence: dict[str, Any],
    *,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """
    Evaluate all 15 mandatory M6.0 Track A restored gates (M60_G0..M60_G14) plus stretch targets.
    Never lowers thresholds or hides genuine failures.
    """
    mg = cfg["mandatory_gates"]
    st = cfg["stretch_targets"]
    gates: list[GateResult] = []

    # M60_G0: Split isolation, frozen baseline hashes, E: env, and git clean check
    split_audit = evidence["split_isolation_audit"]
    hist_hashes = evidence["historical_hashes"]
    env_audit = evidence["e_drive_env"]
    git_dirty = bool(evidence.get("git_dirty", True))
    g0_clean_ok = True if allow_dirty else (not git_dirty)
    g0_ok = bool(
        split_audit["guard_verified"]
        and not split_audit["phase_d1_splits_yaml_opened"]
        and hist_hashes["all_frozen_baselines_intact"]
        and env_audit["ok"]
        and g0_clean_ok
    )
    gates.append(
        evaluate_boolean_gate(
            "M60_G0_SPLIT_ISOLATION_AND_HASHES",
            "Programmatic SplitIsolationGuard (0 sealed opens), frozen baseline SHA-256s intact, E: env ok, git state",
            g0_ok,
            "split_isolation_audit.json + artifact_hashes.json",
            notes=f"git_dirty={git_dirty}, allow_dirty={allow_dirty}, violations={split_audit['violation_count']}",
        )
    )

    # M60_G1: Streaming causality & isolation on DualRateAntiWindupBlockRLSD
    caus = evidence["causality_and_isolation"]
    gates.append(
        evaluate_boolean_gate(
            "M60_G1_STREAMING_CAUSALITY_AND_ISOLATION",
            "DualRateAntiWindupBlockRLSD sample-vs-block (<1e-11), prefix invariance (<=1e-12), isolation (0.0)",
            bool(caus["all_causality_isolation_pass"]),
            "causality_and_replay.json",
        )
    )

    # M60_G2: Two-process PYTHONHASHSEED=101 vs 909 SHA-256 replay
    rep = evidence["two_process_replay"]
    gates.append(
        evaluate_boolean_gate(
            "M60_G2_TWO_PROCESS_SHA256_REPLAY",
            "Two-process (PYTHONHASHSEED=101 vs 909) SHA-256 bit-exact replay (M3 + DualRateAntiWindupBlockRLSD)",
            bool(rep["sha256_exact_match"]),
            "causality_and_replay.json",
            notes=f"sha256_a={rep.get('process_a_sha256', '')[:16]}",
        )
    )

    # Commissioning rows (M3_multisine_bayesian_rir)
    comm_rows = evidence["commissioning_rows"]
    worst_rmt_db = max(float(r["sequential_rmt_heldout_nmse_db"]) for r in comm_rows)
    mean_rmt_db = float(np.mean([float(r["sequential_rmt_heldout_nmse_db"]) for r in comm_rows]))
    worst_wall_spe_db = max(float(r["wall_monitor_spe_modal_db"]) for r in comm_rows)
    worst_rov_spe_db = max(float(r["sequential_roving_spe_modal_db"]) for r in comm_rows)
    worst_spe_both_db = max(worst_wall_spe_db, worst_rov_spe_db)
    max_comm_min = max(float(r["total_commissioning_time_min"]) for r in comm_rows)
    max_probe_s = max(float(r["probe_s_per_pt"]) for r in comm_rows)

    # M60_G3: RMT Virtual Sensing (worst room <= -6.0 dB)
    gates.append(
        evaluate_max_threshold_gate(
            "M60_G3_RMT_VIRTUAL_SENSING",
            "Worst-room sequential RMT held-out NMSE (<= -6.0 dB)",
            round(worst_rmt_db, 3),
            float(mg["M60_G3_RMT_VIRTUAL_SENSING"]["max_rmt_heldout_nmse_db"]),
            "dB",
            "commissioning_audit.csv",
            notes=f"mean_rmt_db={mean_rmt_db:.3f}",
        )
    )

    # M60_G4: Physical SPE BOTH paths (wall_monitor + sequential_roving <= -15.0 dB)
    gates.append(
        evaluate_max_threshold_gate(
            "M60_G4_PHYSICAL_SPE_BOTH_PATHS",
            "Worst-room max(wall_monitor_spe_modal_db, sequential_roving_spe_modal_db) under M3",
            round(worst_spe_both_db, 3),
            float(mg["M60_G4_PHYSICAL_SPE_BOTH_PATHS"]["max_spe_modal_db"]),
            "dB",
            "commissioning_audit.csv",
            notes=f"worst_wall_monitor={worst_wall_spe_db:.3f} dB, worst_roving={worst_rov_spe_db:.3f} dB",
        )
    )

    # M60_G5: Commissioning Time (<= 5.0 min hard) and Probe (<= 3.5 s/pt)
    g5_ok = (
        max_comm_min <= float(mg["M60_G5_COMMISSIONING_TIME_AND_PROBE"]["hard_max_min"])
        and max_probe_s <= float(mg["M60_G5_COMMISSIONING_TIME_AND_PROBE"]["max_probe_s_per_pt"])
    )
    gates.append(
        evaluate_max_threshold_gate(
            "M60_G5_COMMISSIONING_TIME_AND_PROBE",
            "Max commissioning duration <= 5.0 min hard (target <= 4.0 min) and probe <= 3.5 s/pt",
            round(max_comm_min, 3),
            float(mg["M60_G5_COMMISSIONING_TIME_AND_PROBE"]["hard_max_min"]),
            "min",
            "commissioning_audit.csv",
            notes=f"max_probe_s_per_pt={max_probe_s:.3f}, g5_both_ok={g5_ok}",
        )
    )
    if not g5_ok and gates[-1].status == "PASS":
        gates[-1].status = "FAIL"

    # Room x Noise episode rows (6B boundary_frame_asym)
    ep_rows = evidence["room_noise_rows"]
    asym_traffic = [r for r in ep_rows if r["topology"] == "boundary_frame_asym" and r["noise_type"] == "traffic"]
    asym_rain = [r for r in ep_rows if r["topology"] == "boundary_frame_asym" and r["noise_type"] == "rain"]

    # Suite breakdowns (check every evaluated suite: U, V, W)
    suite_traffic_stats: dict[str, dict[str, float]] = {}
    suite_rain_means: dict[str, float] = {}
    for suite_key in sorted(set(r["suite"] for r in asym_traffic)):
        sr = [r for r in asym_traffic if r["suite"] == suite_key]
        suite_traffic_stats[suite_key] = {
            "mean_dl_db": float(np.mean([float(r["global_dl_db"]) for r in sr])),
            "mean_cov3_pct": float(np.mean([float(r["cov3_pct"]) for r in sr])),
            "mean_cov6_pct": float(np.mean([float(r["cov6_pct"]) for r in sr])),
        }
    for suite_key in sorted(set(r["suite"] for r in asym_rain)):
        sr = [r for r in asym_rain if r["suite"] == suite_key]
        suite_rain_means[suite_key] = float(np.mean([float(r["global_dl_db"]) for r in sr]))

    overall_tr_dl = float(np.mean([float(r["global_dl_db"]) for r in asym_traffic]))
    overall_tr_cov3 = float(np.mean([float(r["cov3_pct"]) for r in asym_traffic]))
    overall_tr_cov6 = float(np.mean([float(r["cov6_pct"]) for r in asym_traffic]))

    # Enforce that overall AND every evaluated suite (regression_c1 U, regression_c2 V, regression_d W) passes
    eval_suites = [k for k in ("regression_c1", "regression_c2", "regression_d") if k in suite_traffic_stats]
    min_suite_tr_dl = min([suite_traffic_stats[k]["mean_dl_db"] for k in eval_suites] or [overall_tr_dl])
    min_suite_tr_cov3 = min([suite_traffic_stats[k]["mean_cov3_pct"] for k in eval_suites] or [overall_tr_cov3])
    min_suite_tr_cov6 = min([suite_traffic_stats[k]["mean_cov6_pct"] for k in eval_suites] or [overall_tr_cov6])

    tr_cfg = mg["M60_G6_TRAFFIC_GLOBAL_AND_COVERAGE"]
    g6_ok = (
        overall_tr_dl >= float(tr_cfg["min_global_dl_db"])
        and min_suite_tr_dl >= float(tr_cfg["min_global_dl_db"])
        and overall_tr_cov3 >= float(tr_cfg["min_cov3_pct"])
        and min_suite_tr_cov3 >= float(tr_cfg["min_cov3_pct"])
        and overall_tr_cov6 >= float(tr_cfg["min_cov6_pct"])
        and min_suite_tr_cov6 >= float(tr_cfg["min_cov6_pct"])
    )
    gates.append(
        evaluate_boolean_gate(
            "M60_G6_TRAFFIC_GLOBAL_AND_COVERAGE",
            "6B Asym Traffic across U/V/W: mean dL >= 3.0 dB, Cov>=3 >= 60%, Cov>=6 >= 20%",
            g6_ok,
            "per_room_noise_results.csv",
            notes=(
                f"overall=(dl={overall_tr_dl:.3f}, cov3={overall_tr_cov3:.1f}%, cov6={overall_tr_cov6:.1f}%), "
                f"min_suite=(dl={min_suite_tr_dl:.3f}, cov3={min_suite_tr_cov3:.1f}%, cov6={min_suite_tr_cov6:.1f}%)"
            ),
        )
    )

    # M60_G7: Rain mean >= 3.0 dB + ALL 8 noise classes finite & > 0 dB
    all_8_classes = list(cfg["noise_classes_all_8"])
    asym_all = [r for r in ep_rows if r["topology"] == "boundary_frame_asym"]
    seen_classes = sorted(set(r["noise_type"] for r in asym_all))
    class_means = {
        nc: float(np.mean([float(r["global_dl_db"]) for r in asym_all if r["noise_type"] == nc]))
        for nc in seen_classes
    }
    eval_rain_suites = [k for k in ("regression_c1", "regression_c2", "regression_d") if k in suite_rain_means]
    min_suite_rain_dl = min([suite_rain_means[k] for k in eval_rain_suites] or [float(np.mean([float(r["global_dl_db"]) for r in asym_rain]))])
    all_8_present = all(nc in seen_classes for nc in all_8_classes)
    all_8_gt0 = all_8_present and all(np.isfinite(class_means[nc]) and class_means[nc] > 0.0 for nc in all_8_classes)
    all_finite_ep = all(bool(r["all_outputs_finite"]) for r in ep_rows)
    g7_ok = (
        min_suite_rain_dl >= float(mg["M60_G7_RAIN_AND_ALL_8_NOISE_CLASSES"]["min_rain_mean_dl_db"])
        and all_8_gt0
        and all_finite_ep
    )
    gates.append(
        evaluate_boolean_gate(
            "M60_G7_RAIN_AND_ALL_8_NOISE_CLASSES",
            "6B Asym Rain mean >= 3.0 dB across U/V/W AND all 8 noise classes finite with mean dL > 0 dB",
            g7_ok,
            "per_room_noise_results.csv",
            notes=f"min_suite_rain_dl={min_suite_rain_dl:.3f}, seen_classes={len(seen_classes)}/8",
        )
    )

    # M60_G8: Worst P05 amplification <= 1.0 dB across ALL room x noise-class runs
    worst_p05_amp = max(float(r["worst_p05_amp_db"]) for r in ep_rows)
    gates.append(
        evaluate_max_threshold_gate(
            "M60_G8_WORST_P05_AMPLIFICATION",
            "Worst P05 amplification across all evaluated room x noise-class episodes (<= 1.0 dB)",
            round(worst_p05_amp, 3),
            float(mg["M60_G8_WORST_P05_AMPLIFICATION"]["max_worst_p05_amp_db"]),
            "dB",
            "per_room_noise_results.csv",
        )
    )

    # M60_G9: 100% Full-Episode [0, N) SI Actuator Bounds (1.0x) + U04 4B QP closure
    si_rows = evidence["full_episode_si_rows"]
    all_si_ok = all(bool(r["within_full_episode_si_bounds"]) for r in si_rows)
    u04_4b_rows = [r for r in ep_rows if r["room_id"] == "U04" and r["n_bars"] == 4]
    u04_4b_ok = bool(u04_4b_rows) and all(bool(r["within_full_episode_si_bounds"]) for r in u04_4b_rows)
    gates.append(
        evaluate_boolean_gate(
            "M60_G9_FULL_EPISODE_SI_ACTUATOR_BOUNDS",
            "100% full-episode [0, N) SI bounds (V<=15.5V, X<=5.10mm, P<=30W mean & 0.25s win, 1.0x) + U04 4B QP",
            bool(all_si_ok and u04_4b_ok),
            "full_episode_si_bounds.csv",
            notes=f"n_si_checked={len(si_rows)}, n_failed={sum(1 for r in si_rows if not r['within_full_episode_si_bounds'])}, u04_4b_ok={u04_4b_ok}",
        )
    )

    # M60_G10: Watchdog 3-mode recovery
    wd = evidence["watchdog_stress"]
    gates.append(
        evaluate_boolean_gate(
            "M60_G10_WATCHDOG_DROPOUT_DIVERGENCE_CLIP",
            "Watchdog recovery on dropout, divergence (>+3 dB), and sustained saturation on DualRateAntiWindupBlockRLSD",
            bool(wd["all_watchdog_scenarios_pass"]),
            "watchdog_stress.json",
        )
    )

    # M60_G11: Feedback Drift (+3 dB & +6 dB + HF additive)
    fb = evidence["stability_stress"]
    gates.append(
        evaluate_boolean_gate(
            "M60_G11_FEEDBACK_DRIFT_AND_HF_UNCERTAINTY",
            "+3 dB and +6 dB + HF additive feedback drift with >= 6 dB MIMO GM, finite outputs, [0, N) SI ok",
            bool(fb["all_feedback_stress_pass"]),
            "stability_stress.json",
        )
    )

    # M60_G12: Calibration Drift A-R2 (M3 + DualRateAntiWindupBlockRLSD)
    drift_rows = evidence["calibration_drift_rows"]
    recal_row = next((r for r in drift_rows if r["scenario"] == "furniture_rt60_drift_recal_12pt"), None)
    g12_ok = (
        bool(drift_rows)
        and all(bool(r["within_si_bounds"]) for r in drift_rows)
        and all(float(r["worst_p05_amp_db"]) <= float(mg["M60_G12_CALIBRATION_DRIFT_AR2"]["max_worst_p05_amp_db"]) for r in drift_rows)
        and recal_row is not None
        and float(recal_row["global_dl_db"]) >= float(mg["M60_G12_CALIBRATION_DRIFT_AR2"]["min_recal_global_dl_db"])
    )
    gates.append(
        evaluate_boolean_gate(
            "M60_G12_CALIBRATION_DRIFT_AR2",
            "A-R2 RT60 (+12%) & aperture (+4 cm) drift audit under M3 + DualRateAntiWindupBlockRLSD",
            g12_ok,
            "calibration_drift.csv",
            notes="" if recal_row is None else f"recal_12pt_dl={recal_row['global_dl_db']} dB",
        )
    )

    # M60_G13: V01 A-R1 paired ablation regression
    v01_rows = evidence["v01_ablation_rows"]
    c2_qp_row = next((r for r in v01_rows if r["case"] == "3_asym_6B_c2_qp_baseline"), None)
    aw_row = next((r for r in v01_rows if r["case"] == "7_asym_6B_uniform_anti_windup_qp"), None)
    g13_ok = (
        c2_qp_row is not None
        and aw_row is not None
        and float(c2_qp_row["global_dl_db"]) <= float(mg["M60_G13_V01_PAIRED_ABLATION_REGRESSION"]["c2_qp_baseline_max_dl_db"])
        and float(aw_row["global_dl_db"]) >= float(mg["M60_G13_V01_PAIRED_ABLATION_REGRESSION"]["anti_windup_min_dl_db"])
        and float(aw_row["worst_p05_amp_db"]) <= float(mg["M60_G13_V01_PAIRED_ABLATION_REGRESSION"]["max_worst_p05_amp_db"])
        and bool(aw_row["within_si_bounds"])
    )
    gates.append(
        evaluate_boolean_gate(
            "M60_G13_V01_PAIRED_ABLATION_REGRESSION",
            "V01 A-R1 paired ablation: C.2 QP collapse (<1 dB) vs Anti-Windup QP restoration (>=3 dB, SI ok)",
            g13_ok,
            "v01_ablation.csv",
            notes="" if (c2_qp_row is None or aw_row is None) else f"c2_qp={c2_qp_row['global_dl_db']} dB, aw_qp={aw_row['global_dl_db']} dB",
        )
    )

    # M60_G14: heapq discrete-event FG/BG deadline-miss behavior
    hq = evidence["heapq_scheduler"]
    hq_gen = hq["generous_deadline"]
    hq_tight = hq["tight_deadline"]
    g14_ok = (
        int(hq_gen["bg_commits"]) >= 1
        and int(hq_tight["bg_deadline_misses"]) >= int(mg["M60_G14_HEAPQ_DEADLINE_MISS_BEHAVIOR"]["min_bg_deadline_misses_under_stress"])
        and int(hq_tight["stale_weight_steps"]) >= int(mg["M60_G14_HEAPQ_DEADLINE_MISS_BEHAVIOR"]["min_stale_weight_steps_under_stress"])
        and bool(hq_gen["all_outputs_finite"]) and bool(hq_tight["all_outputs_finite"])
        and bool(hq_gen["within_full_episode_si_bounds"]) and bool(hq_tight["within_full_episode_si_bounds"])
    )
    gates.append(
        evaluate_boolean_gate(
            "M60_G14_HEAPQ_DEADLINE_MISS_BEHAVIOR",
            "Track A heapq FG/BG scheduler: generous commits + tight-deadline misses retain stale weights safely",
            g14_ok,
            "heapq_scheduler_audit.json",
            notes=f"tight_misses={hq_tight['bg_deadline_misses']}, stale_steps={hq_tight['stale_weight_steps']}, fg_overruns_tight={hq_tight['fg_overruns']}",
        )
    )

    # Stretch targets (strictly separate from mandatory gates!)
    per_room_rain_min = min(float(r["global_dl_db"]) for r in asym_rain)
    stretch_gates = [
        evaluate_max_threshold_gate("STRETCH_SPE_LE_MINUS20DB", "Worst-room SPE (both paths) <= -20.0 dB", round(worst_spe_both_db, 3), float(st["spe_worst_room_max_db"]), "dB", "commissioning_audit.csv", mandatory=False),
        evaluate_max_threshold_gate("STRETCH_COMM_LE_4MIN", "Max commissioning duration <= 4.0 min", round(max_comm_min, 3), float(st["commissioning_target_max_min"]), "min", "commissioning_audit.csv", mandatory=False),
        evaluate_min_threshold_gate("STRETCH_TRAFFIC_DL_GE_6DB", "Mean 6B Asym traffic dL >= 6.0 dB", round(overall_tr_dl, 3), float(st["traffic_mean_global_dl_min_db"]), "dB", "per_room_noise_results.csv", mandatory=False),
        evaluate_min_threshold_gate("STRETCH_TRAFFIC_COV3_GE_95PCT", "Mean 6B Asym traffic Cov>=3 >= 95%", round(overall_tr_cov3, 2), float(st["traffic_cov3_min_pct"]), "%", "per_room_noise_results.csv", mandatory=False),
        evaluate_min_threshold_gate("STRETCH_TRAFFIC_COV6_GE_50PCT", "Mean 6B Asym traffic Cov>=6 >= 50%", round(overall_tr_cov6, 2), float(st["traffic_cov6_min_pct"]), "%", "per_room_noise_results.csv", mandatory=False),
        evaluate_min_threshold_gate("STRETCH_RAIN_PER_ROOM_GE_3DB", "Per-room 6B Asym rain dL >= 3.0 dB", round(per_room_rain_min, 3), float(st["rain_per_room_min_db"]), "dB", "per_room_noise_results.csv", mandatory=False),
        evaluate_max_threshold_gate("STRETCH_WORST_P05_LE_0DB", "Worst P05 amplification <= 0.0 dB", round(worst_p05_amp, 3), float(st["worst_p05_amp_max_db"]), "dB", "per_room_noise_results.csv", mandatory=False),
    ]

    n_mand_pass = sum(1 for g in gates if g.status == "PASS")
    n_mand_total = len(gates)
    all_mand_pass = n_mand_pass == n_mand_total

    return {
        "milestone": "M6.0",
        "track": "Track A — Regression & Gate Restoration",
        "all_mandatory_passed": all_mand_pass,
        "mandatory_passed_count": n_mand_pass,
        "mandatory_total_count": n_mand_total,
        "verdict": (
            "M6.0 MANDATORY GATES PASS (PROCEED TO M6.1)"
            if all_mand_pass
            else f"M6.0 MANDATORY GATES FAIL ({n_mand_pass}/{n_mand_total} PASSED)"
        ),
        "mandatory_gates": [g.to_dict() for g in gates],
        "stretch_targets": [g.to_dict() for g in stretch_gates],
        "suite_summary": {
            "traffic_by_suite": suite_traffic_stats,
            "rain_mean_by_suite": suite_rain_means,
            "noise_class_means_asym": class_means,
            "worst_wall_monitor_spe_modal_db": round(worst_wall_spe_db, 3),
            "worst_roving_spe_modal_db": round(worst_rov_spe_db, 3),
            "worst_rmt_heldout_nmse_db": round(worst_rmt_db, 3),
            "max_commissioning_time_min": round(max_comm_min, 3),
        },
        "not_verified": list(cfg["not_verified_boundaries"]),
    }
