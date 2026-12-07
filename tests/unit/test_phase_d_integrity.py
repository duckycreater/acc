"""
test_phase_d_integrity.py
Phase D (D0 — P0 Mathematical Integrity, Frozen C.2 Baseline & Contract Verification).

MUST PASS 100% before opening D1–D6 architecture benchmarks.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.evaluation.matched_benchmark import (
    HonestRuntimeProfiler,
    LeakageGuard,
    MatchedBenchmarkContract,
    MatchedContractError,
    ValidationLeakageError,
    canonical_array_sha256,
    compute_active_only_metrics,
    one_sided_psd_from_time,
    parseval_check_onesided,
    run_two_process_sha256_replay,
    synthesize_multichannel_from_psd_matrix,
    synthesize_waveform_from_onesided_phasor,
    validate_mechanical_grouping,
    verify_parseval_and_units_fixture,
)
from src.evaluation.reproducibility import REPO_ROOT, load_yaml_config
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml


def test_d0_frozen_c2_baseline_hashes_intact() -> None:
    """Verify frozen Phase C.2 baseline artifacts were NOT modified."""
    cfg = load_yaml_config("configs/benchmarks/phase_d_gates.yaml")
    pinned = cfg["metadata"]["frozen_c2_artifact_sha256"]
    mapping = {
        "acceptance_verdict_json": REPO_ROOT / "results/v4.1/phase_c2/acceptance_verdict.json",
        "manifest_json": REPO_ROOT / "results/v4.1/phase_c2/manifest.json",
        "report_c2_md": REPO_ROOT / "results/v4.1/phase_c2/report_c2.md",
    }
    for key, path in mapping.items():
        assert path.exists(), f"Missing frozen C.2 baseline artifact: {path}"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == pinned[key], f"Frozen C.2 artifact `{key}` hash mismatch!"


def test_d0_fft_onesided_psd_parseval_and_si_units() -> None:
    """Defect 033: Analytic fixtures (single-tone, white, pink, correlated 3ch, SI chain) <= 1e-6."""
    drv = load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10)
    spk = SpeakerDigitalTwinV2(drv)
    res = verify_parseval_and_units_fixture(spk, fs_hz=8000)
    assert res["passed"], f"D0.1 Parseval/units fixture failed: {res}"
    assert res["max_parseval_and_unit_rel_err"] <= 1e-6
    assert res["tone_rms_rel_err"] <= 1e-12
    assert res["white_parseval_rel_err"] <= 1e-12
    assert res["pink_parseval_rel_err"] <= 1e-12
    assert res["si_power_mean_vi_rel_err"] <= 1e-12
    assert res["si_velocity_dx_dt_rel_err"] <= 1e-12


def test_d0_dc_and_nyquist_not_doubled() -> None:
    """Defect 033: DC and Nyquist bins must stay strictly real and un-doubled."""
    N = 1024
    fs = 4000.0
    df = fs / N
    U = np.zeros(N // 2 + 1, dtype=np.complex128)
    U[0] = 1.5 / np.sqrt(df)     # DC amplitude 1.5 V -> energy 2.25 V^2
    U[-1] = 0.8 / np.sqrt(df)    # Nyquist amplitude 0.8 V -> energy 0.64 V^2
    v = synthesize_waveform_from_onesided_phasor(U, fs, N)
    p = parseval_check_onesided(v, np.fft.rfft(v))
    assert p["rel_err"] <= 1e-13
    expected_ms = 1.5 ** 2 + 0.8 ** 2
    assert abs(p["mean_sq_time"] - expected_ms) / expected_ms <= 1e-12
    # Round-trip one-sided PSD recovers exact total energy
    _, S_vv = one_sided_psd_from_time(v, fs)
    assert abs(float(np.sum(S_vv) * df) - expected_ms) / expected_ms <= 1e-12


def test_d0_matched_benchmark_contract_rejects_mismatch() -> None:
    """Defect 034: Paired tiers MUST share identical inputs; any mutation raises MatchedContractError."""
    rng = np.random.default_rng(stable_seed_sha256("d0_contract"))
    base_arrays = {
        "source_realization": rng.standard_normal((3, 512)),
        "eval_coords": rng.uniform(0.5, 3.0, size=(20, 3)),
        "q_weights": np.ones(20) / 20.0,
        "d_eval_off": rng.standard_normal((20, 512)),
        "actuator_limits_vec": np.array([15.5, 5.1e-3, 15.0]),
    }
    meta = {"fs_hz": 4000, "window": [100, 512]}
    c_a1 = MatchedBenchmarkContract.from_inputs("A1", base_arrays, meta)
    c_b = MatchedBenchmarkContract.from_inputs("B", {k: v.copy() for k, v in base_arrays.items()}, dict(meta))
    c_a1.assert_matches(c_b)

    # Mutating even 1 sample in source_realization must fail hard!
    bad_arrays = {k: v.copy() for k, v in base_arrays.items()}
    bad_arrays["source_realization"][0, 10] += 1e-7
    c_bad = MatchedBenchmarkContract.from_inputs("B_bad", bad_arrays, dict(meta))
    with pytest.raises(MatchedContractError):
        c_a1.assert_matches(c_bad)


def test_d0_validation_leakage_guard_blocks_solver_access() -> None:
    """Defect 036: Accessing final evaluation ground truth inside solver scope MUST raise."""
    guard = LeakageGuard({"d_final": np.zeros((10, 128)), "eval_coords_final": np.zeros((10, 3))})
    # Evaluator outside solver scope can read cleanly
    assert guard.get_for_evaluator("d_final").shape == (10, 128)
    # Solver touching guarded truth raises ValidationLeakageError
    with pytest.raises(ValidationLeakageError):
        with guard.solver_scope():
            _ = guard.get_for_evaluator("d_final")
    assert guard.illegal_access_attempts == 1


def test_d0_honest_runtime_profiler_never_hardcodes_blocked() -> None:
    """Defects 037-038: Measured step overruns MUST set foreground_blocked_measured=True & track real RAM."""
    prof = HonestRuntimeProfiler(fg_budget_us=10.0)
    prof.start()
    buf = np.zeros((16, 1024), dtype=np.float64)
    prof.record_fg_ns(5_000)   # 5 us <= 10 us
    prof.record_fg_ns(25_000)  # 25 us > 10 us -> MUST flag foreground_blocked_measured = True!
    prof.record_bg_ns(2_000_000)
    summary = prof.stop_and_summarize([buf])
    assert summary["foreground_blocked_measured"] is True
    assert summary["fg_overrun_count"] == 1
    assert abs(summary["live_numpy_buffers_kb"] - (buf.nbytes / 1024.0)) < 0.05
    assert "NOT VERIFIED" in summary["hardware_mcu_timing_status"]


def test_d0_mechanical_grouping_validator() -> None:
    """Defect 039: Rejects overlapping drivers, wall collisions & oversized enclosure groupings."""
    dims = (5.0, 4.0, 2.8)
    good = np.array([[0.2, 1.0, 1.2], [0.2, 1.3, 1.2], [0.2, 1.6, 1.2], [0.2, 1.9, 1.2]])
    res_ok = validate_mechanical_grouping(good, dims, min_driver_spacing_m=0.095, group_ids=[0, 0, 1, 1], max_drivers_per_bar=2)
    assert res_ok["mechanically_valid"] is True

    overlap = np.array([[0.2, 1.0, 1.2], [0.2, 1.03, 1.2]])  # 3 cm < 9.5 cm!
    res_bad = validate_mechanical_grouping(overlap, dims, min_driver_spacing_m=0.095)
    assert res_bad["mechanically_valid"] is False
    assert res_bad["spacing_ok"] is False


def test_d0_active_only_metrics_never_average_db() -> None:
    """Global active attenuation MUST be energy-weighted 10*log10(E_B/E_C), never mean of point dB."""
    N = 1024
    fs = 4000.0
    t = np.arange(N) / fs
    sig = np.sin(2.0 * np.pi * 125.0 * t)
    # Point 0 has 100x energy of Point 1; Point 0 attenuated by 3 dB, Point 1 attenuated by 30 dB
    p_off = np.vstack([10.0 * sig, 1.0 * sig])
    p_on = np.vstack([10.0 * (10.0 ** (-3.0 / 20.0)) * sig, 1.0 * (10.0 ** (-30.0 / 20.0)) * sig])
    coords = np.array([[2.0, 2.0, 1.1], [2.5, 2.0, 1.4]])
    m = compute_active_only_metrics(p_off, p_on, coords, (5.0, 4.0, 2.8), fs, band_hz=(80.0, 250.0))
    # Energy-weighted global attenuation must be ~3.04 dB, NOT mean(3, 30) = 16.5 dB!
    assert 2.95 <= m["global_delta_active_db"] <= 3.15
    assert "cov10_pct" in m and "cov30_pct" in m and "third_octave_spectrum" in m


def test_d0_two_process_sha256_waveform_replay() -> None:
    """Defect 040: Independent OS processes with distinct PYTHONHASHSEED produce bit-exact SHA-256 waveforms."""
    snippet = (
        "import json, numpy as np; "
        "from src.dsp.actuator_constraints_c2 import stable_seed_sha256; "
        "from src.evaluation.matched_benchmark import synthesize_multichannel_from_psd_matrix, canonical_dict_sha256; "
        "N=1024; fs=4000.0; S=np.zeros((2,2,N//2+1), dtype=np.complex128); "
        "S[0,0,10:120]=1e-3; S[1,1,10:120]=1e-3; S[0,1,10:120]=0.5e-3; S[1,0,10:120]=0.5e-3; "
        "w=synthesize_multichannel_from_psd_matrix(S, fs, N, seed=stable_seed_sha256('d0_replay')); "
        "print(json.dumps(canonical_dict_sha256({'waveform': w})))"
    )
    rep = run_two_process_sha256_replay(snippet)
    assert rep["sha256_exact_match"] is True
    assert rep["process_a_sha256"] == rep["process_b_sha256"]
