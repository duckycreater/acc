"""
test_track_a_m60_gates.py
Comprehensive unit & integration tests for M6.0 Track A Gate Restoration.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from src.dsp.actuator_constraints_c2 import ActuatorConstrainedProjectorC2, stable_seed_sha256
from src.dsp.actuator_twin_c1 import StreamingActuatorBank
from src.dsp.causal_wiener_m4 import compute_ism_scene_rirs
from src.dsp.commissioning_d1 import run_sequential_commissioning_d1
from src.dsp.streaming_plant_c1 import (
    AcousticStreamingPlant,
    PrivatePlantState,
    compute_mon_scene_rirs,
)
from src.dsp.track_a_closure_d import run_a_r2_calibration_drift_audit
from src.dsp.track_a_m6_diagnostics import (
    run_m60_causality_and_isolation_suite,
    run_m60_feedback_drift_stress,
    run_m60_track_a_heapq_scheduler,
    run_m60_two_process_replay,
    run_m60_watchdog_suite,
)
from src.dsp.virtual_sensing_spe_m5 import generate_physical_monitor_mics
from src.evaluation.reproducibility import DATA_DIR, REPO_ROOT, load_yaml_config
from src.evaluation.track_a_m6_gates import (
    evaluate_full_episode_si_bounds,
    evaluate_m60_gates,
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
from src.run_pipeline_track_a_m6 import run_m60_pipeline


def _r03_dev_fixture():
    spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10))
    b10 = load_yaml_config("configs/rooms/benchmark_10_rooms.yaml")["rooms"]["R03"]
    room = RoomSpec(
        room_id="R03",
        name=str(b10["name"]),
        dimensions_m=tuple(float(x) for x in b10["dimensions_m"]),  # type: ignore[arg-type]
        rt60_s=float(b10["rt60_s"]),
        primary_aperture_m=tuple(float(x) for x in b10["primary_aperture_m"]),  # type: ignore[arg-type]
    )
    grids = build_spatial_point_sets(
        room,
        {"wall_margin_m": 0.35, "control_grid_xy": [4, 3], "control_heights_m": [1.05, 1.45], "validation_grid_xy": [10, 10], "validation_heights_m": [0.90, 1.20, 1.55]},
    )
    bars = generate_m3_topology_positions(room, "boundary_frame_asym", 6)
    refs = generate_reference_mic_positions(room, n_refs=2)
    phys = generate_physical_monitor_mics(room, n_mics=8)
    sc = compute_ism_scene_rirs(room, bars, refs, grids.control_coords, grids.validation_coords, fs_sim=4000, max_order=6, rir_len_s=0.16, distributed_aperture=True)
    mon = compute_mon_scene_rirs(room, bars, phys, fs_sim=4000, max_order=6, rir_len_s=0.16)
    base_tr = _load_decimated_audio(DATA_DIR / "input" / "traffic_urban_noise_48k.wav", 4000)
    cal_aud = _generate_split_independent_audio(base_tr, 4000, split_seed=stable_seed_sha256("test_cal"), duration_s=24.0, use_raw_for_regression=False)
    ep_aud = _generate_split_independent_audio(base_tr, 4000, split_seed=stable_seed_sha256("test_ep"), duration_s=16.0, use_raw_for_regression=True)
    cal = run_sequential_commissioning_d1(
        room, bars, grids.control_coords, sc, mon, spk, cal_aud,
        spe_method="M3_multisine_bayesian_rir", n_cal_points=24, spe_probe_s_per_pt=3.1,
        fs_hz=4000, ism_order=6, replicate_tag="test_r03",
    )
    return room, spk, sc, mon, cal, ep_aud, cal_aud


def test_zero_legacy_builtin_hash_calls_in_src() -> None:
    """AST guard: zero functional `hash(...)` calls remain anywhere in `src/`."""
    src_dir = REPO_ROOT / "src"
    hits: list[str] = []
    for py_file in sorted(src_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "hash":
                hits.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno}")
    assert not hits, f"Legacy builtin hash() calls found in src/: {hits}"


def test_full_episode_si_bounds_350hz_square_and_startup_detection() -> None:
    """[0, N) power guard keeps 350Hz square <= 30.0 W AND [0, N) check catches [0, 6s) startup spikes."""
    spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10))
    fs = 4000
    for dur_s in (0.10, 0.25, 0.50, 1.00, 2.00):
        N = int(round(dur_s * fs))
        t = np.arange(N) / fs
        v_cmd = np.tile(25.0 * np.sign(np.sin(2.0 * np.pi * 350.0 * t)), (6, 1))
        proj = ActuatorConstrainedProjectorC2(6, spk, fs_hz=fs, mode="state_space_excursion_qp")
        bank = StreamingActuatorBank(6, spk, fs_hz=fs, enable_limiter=True)
        u_proj = proj.project_block(v_cmd)
        act = bank.step_block(u_proj)
        tel = bank.summarize_telemetry(act["v_applied_v"], act["i_coil_a"], act["x_cone_m"], act["clipped"], eval_start_sample=0)
        assert tel["summary"]["within_si_bounds"] is True, f"350Hz_sq failed at dur={dur_s}s: {tel['summary']}"
        assert tel["summary"]["max_p_active_w"] <= 30.0 + 1e-6
        assert tel["summary"]["max_p_window_025s_peak_w"] <= 30.0 + 1e-6

    # Verify evaluate_full_episode_si_bounds catches a [0, 6s) startup violation masked after 6s
    N_full = 14 * fs
    ev0 = 6 * fs
    u = np.zeros((2, N_full), dtype=np.float64)
    i = np.zeros((2, N_full), dtype=np.float64)
    x = np.zeros((2, N_full), dtype=np.float64)
    # Startup spike at t=1.0..1.5s exceeding Xmax=5.10 mm & Vmax=15.5 V, zero after 6s!
    u[0, fs : int(1.5 * fs)] = 16.2
    x[0, fs : int(1.5 * fs)] = 5.6e-3
    i[0, fs : int(1.5 * fs)] = 2.5
    priv = PrivatePlantState(
        fs_hz=fs,
        n_samples_run=N_full,
        d_eval_true=np.zeros((2, N_full)),
        p_res_eval_true=np.zeros((2, N_full)),
        d_virt_true=np.zeros((2, N_full)),
        p_res_virt_true=np.zeros((2, N_full)),
        u_volts_applied=u,
        i_coil_a=i,
        x_cone_m=x,
        clipped=np.zeros((2, N_full), dtype=bool),
        p_1m_pa=np.zeros((2, N_full)),
        actuator_telemetry={"steady_window": {"max_p_active_w": 0.0}},
    )
    si_res = evaluate_full_episode_si_bounds(priv, spk, power_window_s=0.25, si_tolerance=1.0)
    assert si_res["within_full_episode_si_bounds"] is False
    assert si_res["si_eval_start_sample"] == 0
    assert si_res["max_x_peak_mm"] > 5.10
    assert si_res["max_p_window_025s_peak_w"] > 30.0


def test_m60_gate_catches_wall_monitor_spe_failure_even_when_roving_passes() -> None:
    """TA_SPE MUST include wall_monitor_spe_modal_db; roving <= -21 dB cannot mask wall_monitor > -15 dB."""
    cfg = load_yaml_config("configs/benchmarks/track_a_m6_gates.yaml")
    evidence = {
        "split_isolation_audit": {"guard_verified": True, "phase_d1_splits_yaml_opened": False, "violation_count": 0},
        "historical_hashes": {"all_frozen_baselines_intact": True},
        "e_drive_env": {"ok": True},
        "git_dirty": False,
        "causality_and_isolation": {"all_causality_isolation_pass": True},
        "two_process_replay": {"sha256_exact_match": True, "process_a_sha256": "abc"},
        "commissioning_rows": [{
            "room_id": "R03",
            "wall_monitor_spe_modal_db": -14.2,
            "sequential_roving_spe_modal_db": -21.5,
            "sequential_rmt_heldout_nmse_db": -20.0,
            "total_commissioning_time_min": 3.29,
            "probe_s_per_pt": 3.1,
        }],
        "room_noise_rows": [
            {"room_id": "U01", "suite": "regression_c1", "topology": "boundary_frame_asym", "n_bars": 6, "noise_type": nc, "global_dl_db": 5.0, "cov3_pct": 85.0, "cov6_pct": 35.0, "worst_p05_amp_db": 0.0, "within_full_episode_si_bounds": True, "all_outputs_finite": True}
            for nc in cfg["noise_classes_all_8"]
        ] + [
            {"room_id": "U04", "suite": "regression_c1", "topology": "boundary_array", "n_bars": 4, "noise_type": "traffic", "global_dl_db": 4.0, "cov3_pct": 70.0, "cov6_pct": 25.0, "worst_p05_amp_db": 0.0, "within_full_episode_si_bounds": True, "all_outputs_finite": True}
        ],
        "full_episode_si_rows": [{"within_full_episode_si_bounds": True}],
        "watchdog_stress": {"all_watchdog_scenarios_pass": True},
        "stability_stress": {"all_feedback_stress_pass": True},
        "calibration_drift_rows": [{"scenario": "furniture_rt60_drift_recal_12pt", "global_dl_db": 5.0, "worst_p05_amp_db": 0.0, "within_si_bounds": True}],
        "v01_ablation_rows": [
            {"case": "3_asym_6B_c2_qp_baseline", "global_dl_db": 0.2, "worst_p05_amp_db": 1.8, "within_si_bounds": True},
            {"case": "7_asym_6B_uniform_anti_windup_qp", "global_dl_db": 5.5, "worst_p05_amp_db": 0.0, "within_si_bounds": True},
        ],
        "heapq_scheduler": {
            "generous_deadline": {"bg_commits": 5, "all_outputs_finite": True, "within_full_episode_si_bounds": True},
            "tight_deadline": {"bg_deadline_misses": 4, "stale_weight_steps": 1200, "fg_overruns": 0, "all_outputs_finite": True, "within_full_episode_si_bounds": True},
        },
    }
    verdict = evaluate_m60_gates(cfg, evidence, allow_dirty=True)
    g4 = next(g for g in verdict["mandatory_gates"] if g["gate_id"] == "M60_G4_PHYSICAL_SPE_BOTH_PATHS")
    assert g4["status"] == "FAIL"
    assert g4["measured_value"] == pytest.approx(-14.2, abs=1e-3)
    assert verdict["all_mandatory_passed"] is False


def _passing_m60_evidence(cfg: dict) -> dict:
    """Minimal synthetic evidence dict where all 15 M6.0 mandatory gates pass."""
    room_noise_rows: list[dict] = []
    for suite_key, rids in (
        ("regression_c1", ("U01", "U02", "U03", "U04")),
        ("regression_c2", ("V01", "V02", "V03", "V04")),
        ("regression_d", ("W01", "W02", "W03", "W04", "W05", "W06")),
    ):
        for rid in rids:
            room_noise_rows.append(
                {
                    "room_id": rid,
                    "suite": suite_key,
                    "topology": "boundary_frame_asym",
                    "n_bars": 6,
                    "noise_type": "traffic",
                    "global_dl_db": 5.2,
                    "cov3_pct": 92.0,
                    "cov6_pct": 30.0,
                    "worst_p05_amp_db": 0.0,
                    "within_full_episode_si_bounds": True,
                    "all_outputs_finite": True,
                }
            )
            room_noise_rows.append(
                {
                    "room_id": rid,
                    "suite": suite_key,
                    "topology": "boundary_frame_asym",
                    "n_bars": 6,
                    "noise_type": "rain",
                    "global_dl_db": 4.2,
                    "cov3_pct": 85.0,
                    "cov6_pct": 12.0,
                    "worst_p05_amp_db": 0.0,
                    "within_full_episode_si_bounds": True,
                    "all_outputs_finite": True,
                }
            )
    for nc in cfg["noise_classes_all_8"]:
        if nc in ("traffic", "rain"):
            continue
        room_noise_rows.append(
            {
                "room_id": "W05",
                "suite": "regression_d",
                "topology": "boundary_frame_asym",
                "n_bars": 6,
                "noise_type": nc,
                "global_dl_db": 6.0,
                "cov3_pct": 90.0,
                "cov6_pct": 40.0,
                "worst_p05_amp_db": 0.0,
                "within_full_episode_si_bounds": True,
                "all_outputs_finite": True,
            }
        )
    room_noise_rows.append(
        {
            "room_id": "U04",
            "suite": "regression_c1",
            "topology": "boundary_array",
            "n_bars": 4,
            "noise_type": "traffic",
            "global_dl_db": 4.0,
            "cov3_pct": 70.0,
            "cov6_pct": 25.0,
            "worst_p05_amp_db": 0.0,
            "within_full_episode_si_bounds": True,
            "all_outputs_finite": True,
        }
    )
    return {
        "split_isolation_audit": {"guard_verified": True, "phase_d1_splits_yaml_opened": False, "violation_count": 0},
        "historical_hashes": {"all_frozen_baselines_intact": True},
        "e_drive_env": {"ok": True},
        "git_dirty": False,
        "causality_and_isolation": {"all_causality_isolation_pass": True},
        "two_process_replay": {"sha256_exact_match": True, "process_a_sha256": "abc"},
        "commissioning_rows": [{
            "room_id": "R03",
            "wall_monitor_spe_modal_db": -25.0,
            "sequential_roving_spe_modal_db": -22.0,
            "sequential_rmt_heldout_nmse_db": -18.0,
            "total_commissioning_time_min": 3.29,
            "probe_s_per_pt": 3.1,
        }],
        "room_noise_rows": room_noise_rows,
        "full_episode_si_rows": [{"within_full_episode_si_bounds": True}],
        "watchdog_stress": {"all_watchdog_scenarios_pass": True},
        "stability_stress": {"all_feedback_stress_pass": True},
        "calibration_drift_rows": [{"scenario": "furniture_rt60_drift_recal_12pt", "global_dl_db": 5.0, "worst_p05_amp_db": 0.0, "within_si_bounds": True}],
        "v01_ablation_rows": [
            {"case": "3_asym_6B_c2_qp_baseline", "global_dl_db": 0.2, "worst_p05_amp_db": 1.8, "within_si_bounds": True},
            {"case": "7_asym_6B_uniform_anti_windup_qp", "global_dl_db": 5.5, "worst_p05_amp_db": 0.0, "within_si_bounds": True},
        ],
        "heapq_scheduler": {
            "generous_deadline": {"bg_commits": 5, "all_outputs_finite": True, "within_full_episode_si_bounds": True},
            "tight_deadline": {"bg_deadline_misses": 4, "stale_weight_steps": 1200, "fg_overruns": 0, "all_outputs_finite": True, "within_full_episode_si_bounds": True},
        },
    }


def test_m60_gate_catches_per_suite_g6_cov6_failure_even_when_overall_passes() -> None:
    """M60_G6 MUST FAIL when overall cov6 >= 20% but a regression suite (regression_c1) has cov6 < 20%."""
    cfg = load_yaml_config("configs/benchmarks/track_a_m6_gates.yaml")
    evidence = _passing_m60_evidence(cfg)
    for row in evidence["room_noise_rows"]:
        if row["topology"] == "boundary_frame_asym" and row["noise_type"] == "traffic":
            if row["suite"] == "regression_c1":
                row["cov6_pct"] = 17.0
            else:
                row["cov6_pct"] = 35.0

    verdict = evaluate_m60_gates(cfg, evidence, allow_dirty=True)
    g6 = next(g for g in verdict["mandatory_gates"] if g["gate_id"] == "M60_G6_TRAFFIC_GLOBAL_AND_COVERAGE")
    g8 = next(g for g in verdict["mandatory_gates"] if g["gate_id"] == "M60_G8_WORST_P05_AMPLIFICATION")

    assert g6["status"] == "FAIL"
    assert g8["status"] == "PASS"
    assert verdict["suite_summary"]["traffic_by_suite"]["regression_c1"]["mean_cov6_pct"] == pytest.approx(17.0)
    overall_cov6 = float(np.mean([
        r["cov6_pct"] for r in evidence["room_noise_rows"]
        if r["topology"] == "boundary_frame_asym" and r["noise_type"] == "traffic"
    ]))
    assert overall_cov6 >= 20.0
    assert verdict["all_mandatory_passed"] is False


def test_m60_gate_catches_single_episode_g8_worst_p05_amp_failure() -> None:
    """M60_G8 MUST FAIL when a single (room, noise_type) episode exceeds worst_p05_amp_db > 1.0 dB."""
    cfg = load_yaml_config("configs/benchmarks/track_a_m6_gates.yaml")
    evidence = _passing_m60_evidence(cfg)
    hvac_w05 = next(
        r for r in evidence["room_noise_rows"]
        if r["room_id"] == "W05" and r["noise_type"] == "hvac"
    )
    hvac_w05["worst_p05_amp_db"] = 2.346

    verdict = evaluate_m60_gates(cfg, evidence, allow_dirty=True)
    g6 = next(g for g in verdict["mandatory_gates"] if g["gate_id"] == "M60_G6_TRAFFIC_GLOBAL_AND_COVERAGE")
    g8 = next(g for g in verdict["mandatory_gates"] if g["gate_id"] == "M60_G8_WORST_P05_AMPLIFICATION")

    assert g6["status"] == "PASS"
    assert g8["status"] == "FAIL"
    assert g8["measured_value"] == pytest.approx(2.346, abs=1e-3)
    assert verdict["all_mandatory_passed"] is False


def test_m60_causality_isolation_and_two_process_replay() -> None:
    spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10))
    caus = run_m60_causality_and_isolation_suite(spk)
    assert caus["all_causality_isolation_pass"] is True, f"Causality/isolation failed: {caus}"

    rep = run_m60_two_process_replay(REPO_ROOT)
    assert rep["sha256_exact_match"] is True, f"2-process replay mismatch: {rep}"


def test_m60_watchdog_fb_drift_ar2_and_heapq_scheduler() -> None:
    room, spk, sc, mon, cal, ep_aud, cal_aud = _r03_dev_fixture()

    wd = run_m60_watchdog_suite(room, spk, sc, mon, cal, ep_aud)
    assert wd["all_watchdog_scenarios_pass"] is True, f"Watchdog suite failed: {wd}"

    fb = run_m60_feedback_drift_stress(room, spk, sc, mon, cal, ep_aud)
    assert fb["all_feedback_stress_pass"] is True, f"FB stress failed: {fb}"

    drift = run_a_r2_calibration_drift_audit(room, spk, ep_aud, cal_aud, fs_hz=4000, ism_order=6)
    assert all(r["spe_method"] == "M3_multisine_bayesian_rir" for r in drift)
    assert all(r["within_si_bounds"] for r in drift)
    assert all(r["wall_monitor_spe_modal_db"] <= -15.0 and r["sequential_roving_spe_modal_db"] <= -15.0 for r in drift)
    recal = next(r for r in drift if r["scenario"] == "furniture_rt60_drift_recal_12pt")
    assert recal["global_dl_db"] >= 3.0

    hq_gen = run_m60_track_a_heapq_scheduler(spk, sc, mon, cal, ep_aud, duration_s=4.0, eval_start_s=1.5, bg_deadline_ms=64.0, fg_budget_us=250.0, seed=101)
    assert hq_gen["bg_commits"] >= 1
    assert hq_gen["within_full_episode_si_bounds"] is True

    hq_tight = run_m60_track_a_heapq_scheduler(spk, sc, mon, cal, ep_aud, duration_s=4.0, eval_start_s=1.5, bg_deadline_ms=0.05, fg_budget_us=250.0, seed=102)
    assert hq_tight["bg_deadline_misses"] >= 1
    assert hq_tight["stale_weight_steps"] >= 1
    assert hq_tight["all_outputs_finite"] is True
    assert hq_tight["within_full_episode_si_bounds"] is True


def test_m60_smoke_pipeline_end_to_end(tmp_path: Path) -> None:
    verdict = run_m60_pipeline(smoke=True, allow_dirty=True, workers=1, out_dir=tmp_path)
    assert (tmp_path / "gate_verdict.json").exists()
    assert (tmp_path / "split_isolation_audit.json").exists()
    assert (tmp_path / "commissioning_audit.csv").exists()
    assert (tmp_path / "per_room_noise_results.csv").exists()
    assert (tmp_path / "full_episode_si_bounds.csv").exists()
    assert (tmp_path / "heapq_scheduler_audit.json").exists()
    assert (tmp_path / "report_m60.md").exists()
    assert len(verdict["mandatory_gates"]) == 15
    g0 = next(g for g in verdict["mandatory_gates"] if g["gate_id"] == "M60_G0_SPLIT_ISOLATION_AND_HASHES")
    assert g0["status"] == "PASS", f"G0 failed: {g0}"
