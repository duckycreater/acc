"""
test_phase_d1_integrity.py
Phase D.1 (D1.0 — Hard Integrity Gate I0).

MUST PASS 100% before opening D1.1–D1.6 research packages.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.active_metrics_d1 import (
    compute_unclipped_eta,
    evaluate_multiband_active_metrics,
    room_level_bootstrap_ci,
)
from src.evaluation.contract_d1 import (
    EvaluatorD1,
    linear_convolve_with_history,
    verify_d10_complete_fixtures,
    verify_frozen_baseline_hashes,
)
from src.evaluation.matched_benchmark import ValidationLeakageError
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml


def test_d10_frozen_phase_c2_and_phase_d_hashes_intact() -> None:
    res = verify_frozen_baseline_hashes()
    assert res["all_frozen_baselines_intact"] is True, f"Frozen baseline modified: {res}"


def test_d10_all_mandatory_fixture_gates_pass() -> None:
    spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10))
    res = verify_d10_complete_fixtures(spk, fs_hz=8000)
    assert res["all_d10_fixtures_passed"] is True, f"D1.0 fixtures failed: {res}"
    assert res["parseval_max_rel_err"] <= 1e-6
    assert res["covariance_rel_frob_err"] <= 0.02
    assert res["covariance_n_realizations"] >= 40
    assert res["linear_conv_rel_rms_err"] <= 1e-8
    assert res["impulse_onset_err_samples"] <= 1.0
    assert res["negative_contract_reject_pct"] == 100.0
    assert res["two_process_controller_plant_replay"]["sha256_exact_match"] is True


def test_d10_evaluator_blocks_solver_truth_access() -> None:
    ev = EvaluatorD1(
        eval_coords=np.zeros((10, 3)),
        q_weights=np.ones(10) / 10.0,
        d_eval_off=np.ones((10, 64)),
        room_dims=(4.5, 3.5, 2.8),
    )
    assert ev.d_eval_off.shape == (10, 64)
    with pytest.raises(ValidationLeakageError):
        with ev.solver_scope():
            _ = ev.d_eval_off
    assert ev.illegal_access_count == 1


def test_d10_linear_convolve_with_history_zero_circular_wrap() -> None:
    rng = np.random.default_rng(7)
    u_h = rng.standard_normal((2, 40))
    u_s = rng.standard_normal((2, 128))
    h = rng.standard_normal((2, 33))
    y = linear_convolve_with_history(u_s, h, u_prehistory=u_h)
    y_ref = np.array([np.convolve(np.concatenate([u_h[i], u_s[i]]), h[i])[: 40 + 128][40:] for i in range(2)])
    rel = float(np.sqrt(np.mean((y - y_ref) ** 2)) / np.sqrt(np.mean(y_ref ** 2)))
    assert rel <= 1e-12


def test_d10_active_metrics_unclipped_eta_and_room_bootstrap() -> None:
    # Unclipped negative eta and invalid denominator tagging
    e_neg = compute_unclipped_eta(-3.0, 10.0)
    assert e_neg["valid_denominator"] is True and e_neg["eta_pct"] < 0.0
    e_inv = compute_unclipped_eta(2.0, 0.05)
    assert e_inv["valid_denominator"] is False and e_inv["eta_pct"] is None

    # Active metrics never average dB & report all bands + bootstrap CI
    fs = 4000.0
    N = 1024
    t = np.arange(N) / fs
    sig = np.sin(2 * np.pi * 125.0 * t)
    pb = np.vstack([10.0 * sig, 1.0 * sig])
    pc = np.vstack([10.0 * (10 ** (-3.0 / 20.0)) * sig, 1.0 * (10 ** (-25.0 / 20.0)) * sig])
    coords = np.array([[2.0, 1.8, 1.1], [2.5, 1.8, 1.4]])
    m = evaluate_multiband_active_metrics(pb, pc, coords, (5.0, 4.0, 2.8), fs)
    assert 2.95 <= m["bands"]["80-250"]["delta_active_db"] <= 3.15
    boot = room_level_bootstrap_ci([4.1, 5.2, 4.8, 6.0, 5.5, 4.9])
    assert boot["n_rooms"] == 6 and boot["ci95_lo"] < boot["mean"] < boot["ci95_hi"]
