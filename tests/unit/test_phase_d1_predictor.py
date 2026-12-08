"""
test_phase_d1_predictor.py
Phase D.1 (D1.3) Hard Unit Verification for ALL 5 Causal Predictive Families:
  1. Negative control (pure white innovation under negative preview): ALL 5 families give ~0 dB
     gain, pass causal prefix invariance, and P4's confidence gate shrinks toward 0.
  2. Positive control (multi-harmonic periodic disturbance under negative preview): P1, P2, P3
     (PyTorch causal 1D-TCN), and P4 (hybrid physics + ML residual) achieve strong predictability
     R^2 >= 0.80 AND >= +3 dB closed-loop ANC gain over P0 baseline while strictly passing causal
     prefix invariance.
  3. Exact FLOPs, parameter count, RAM KB, and wall-clock inference latency reported for all 5 families.
"""

from __future__ import annotations

from src.dsp.predictive_field_d1 import run_d13_negative_and_positive_controls


def test_d13_all_5_predictive_families_controls_and_prefix_invariance():
    res = run_d13_negative_and_positive_controls(fs_hz=4000, seed=505)
    assert res["negative_passed"], f"Negative white control failed: {res['negative_white_control']['rows']}"
    assert res["positive_passed"], f"Positive periodic control failed: {res['positive_periodic_control']['rows']}"
    assert res["passed"]

    # Verify all 5 families are present with non-negative complexity/latency telemetry
    fams = [r["family"] for r in res["positive_periodic_control"]["rows"]]
    assert fams == [
        "P0_wiener_baseline",
        "P1_var_kalman",
        "P2_physics_wavefield_lowrank",
        "P3_tiny_causal_tcn",
        "P4_hybrid_physics_ml_residual",
    ]
    for r in res["positive_periodic_control"]["rows"][1:]:
        assert r["n_params"] > 0
        assert r["flops_per_sample"] > 0
        assert r["ram_kb"] > 0.0
        assert r["inference_us_per_sample"] >= 0.0
