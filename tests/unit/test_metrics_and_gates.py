"""Unit tests for canonical V4.1 metrics, deterministic acceptance gates, and path portability."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.gates import (
    compute_overall_verdict,
    evaluate_boolean_gate,
    evaluate_max_threshold_gate,
    evaluate_min_threshold_gate,
    evaluate_tri_state_gate,
)
from src.evaluation.metrics import (
    compute_spatial_metrics_from_complex_field,
    compute_spatial_metrics_from_energies,
)
from src.evaluation.reproducibility import REPO_ROOT


def test_energy_weighted_global_metric_exact():
    p_off = np.array([1.0, 1.0, 1.0, 1.0])
    p_on = np.array([0.5, 0.5, 0.5, 0.5])
    m = compute_spatial_metrics_from_energies(p_off, p_on)
    assert m["status"] == "VALID"
    assert math.isclose(m["global_energy_atten_db"], 10.0 * math.log10(2.0), rel_tol=1e-9)
    assert m["coverage_ge_3db_pct"] == 100.0
    assert m["worst_tail_5pct_amp_db"] == 0.0


def test_energy_weighted_metric_differs_from_db_average_on_hotspot():
    # One huge hotspot doubling energy while 9 points drop slightly:
    # Energy ratio must properly penalize high-energy amplification!
    p_off = np.ones(10)
    p_on = np.full(10, 0.5)
    p_on[0] = 10.0  # +10 dB amplification at 1 point
    m = compute_spatial_metrics_from_energies(p_off, p_on)
    assert m["status"] == "VALID"
    # Total off = 10, total on = 14.5 -> global energy attenuation MUST be negative (-1.61 dB)
    expected = 10.0 * math.log10(10.0 / 14.5)
    assert math.isclose(m["global_energy_atten_db"], expected, rel_tol=1e-9)
    assert m["global_energy_atten_db"] < 0.0
    assert m["legacy_mean_point_db"] > 0.0  # Proves why legacy point-dB mean was misleading
    assert m["worst_tail_5pct_amp_db"] > 0.0


def test_metrics_reject_nan_and_inf():
    m_nan = compute_spatial_metrics_from_energies(np.array([1.0, np.nan]), np.array([0.5, 0.5]))
    assert m_nan["status"] == "INVALID"

    m_inf = compute_spatial_metrics_from_energies(np.array([1.0, 1.0]), np.array([0.5, np.inf]))
    assert m_inf["status"] == "INVALID"

    p_c = np.ones((4, 3), dtype=np.complex128)
    p_c[0, 0] = np.nan
    m_c = compute_spatial_metrics_from_complex_field(p_c, np.ones((4, 3), dtype=np.complex128), np.array([80, 100, 150, 200]))
    assert m_c["status"] == "INVALID"


def test_gate_engine_all_states():
    g_pass = evaluate_min_threshold_gate("G1", "Pass gate", 5.0, 3.0, "dB", "ref")
    g_fail = evaluate_min_threshold_gate("G2", "Fail gate", 2.0, 3.0, "dB", "ref")
    g_missing = evaluate_min_threshold_gate("G3", "Unrun gate", None, 3.0, "dB", "ref")
    g_nan = evaluate_max_threshold_gate("G4", "NaN gate", float("nan"), 1.0, "dB", "ref")
    g_bool_none = evaluate_boolean_gate("G5", "Unrun bool", None, "ref")

    assert g_pass.status == "PASS"
    assert g_fail.status == "FAIL"
    assert g_missing.status == "NOT VERIFIED"
    assert g_nan.status == "INVALID"
    assert g_bool_none.status == "NOT VERIFIED"

    # Mandatory PASS only -> GO
    assert compute_overall_verdict([g_pass], pass_verdict="GO FOR M3")["overall"] == "GO FOR M3"
    # Any mandatory FAIL -> NO-GO
    assert compute_overall_verdict([g_pass, g_fail])["overall"] == "NO-GO"
    # Any mandatory NOT VERIFIED (no FAIL/INVALID) -> NOT VERIFIED
    assert compute_overall_verdict([g_pass, g_missing])["overall"] == "NOT VERIFIED"
    # Any mandatory INVALID -> INVALID
    assert compute_overall_verdict([g_pass, g_fail, g_nan])["overall"] == "INVALID"
    # Empty mandatory gates -> NOT VERIFIED (never default GO)
    assert compute_overall_verdict([])["overall"] == "NOT VERIFIED"


def test_no_hardcoded_windows_paths_in_v41_code():
    v41_files = list((REPO_ROOT / "src" / "evaluation").glob("*.py"))
    v41_files += list((REPO_ROOT / "src" / "physics").glob("*.py"))
    v41_files += list((REPO_ROOT / "src" / "optimization").glob("*.py"))
    v41_files.append(REPO_ROOT / "src" / "run_pipeline_v41.py")

    forbidden = ["C:\\Users\\", "C:/Users/", "E:\\"]
    for fp in v41_files:
        text = fp.read_text(encoding="utf-8")
        for pat in forbidden:
            assert pat not in text, f"Forbidden hardcoded path '{pat}' found in {fp}"


def test_tri_state_gate_not_tested_semantics():
    g_pass = evaluate_tri_state_gate("E1", "Pass gate", True, "ref")
    g_fail = evaluate_tri_state_gate("E2", "Fail gate", False, "ref")
    g_nt = evaluate_tri_state_gate("E3", "Untested gate", "NOT_TESTED", "ref")
    g_none = evaluate_tri_state_gate("E4", "None gate", None, "ref")
    g_nv = evaluate_tri_state_gate("E5", "Not verified", "NOT VERIFIED", "ref")
    g_bad = evaluate_tri_state_gate("E6", "Bad value", "SOMETHING_WEIRD", "ref")

    assert g_pass.status == "PASS"
    assert g_fail.status == "FAIL"
    assert g_nt.status == "NOT_TESTED"
    assert g_none.status == "NOT_TESTED"
    assert g_nv.status == "NOT VERIFIED"
    assert g_bad.status == "INVALID"

    # Mandatory NOT_TESTED can NEVER produce pass_verdict (GO)
    assert compute_overall_verdict([g_pass, g_nt], pass_verdict="GO")["overall"] == "NOT_TESTED"
    assert compute_overall_verdict([g_pass, g_none], pass_verdict="GO")["overall"] == "NOT_TESTED"
    assert compute_overall_verdict([g_pass, g_nv], pass_verdict="GO")["overall"] == "NOT VERIFIED"
    assert compute_overall_verdict([g_pass, g_nt, g_fail], pass_verdict="GO")["overall"] == "NO-GO"
    assert compute_overall_verdict([g_pass, g_nt, g_bad], pass_verdict="GO")["overall"] == "INVALID"
