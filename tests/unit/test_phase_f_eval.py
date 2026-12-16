"""
test_phase_f_eval.py
Unit and regression tests for Agent 4 (`src/phase_f/eval/*`):
  - `pro3_protocol_audit.py` & `docs/pro3_active_only_benchmark_protocol.md`
  - `exp01_decomposition.py` 16-factor toggle & historical anchor room isolation
  - `exp03_architectures.py` M1 Stage Gate Section 15 logic
  - Path portability across `src/phase_f/eval/*.py`
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.phase_f.eval.exp01_decomposition import (
    FACTOR_DEFS,
    HISTORICAL_ANCHOR_IDS,
    _apply_factor_toggle,
    _load_historical_anchor_rooms,
    _nominal_d1_spec,
)
from src.phase_f.eval.exp03_architectures import (
    ARCH_IDS_A_TO_F,
    PRIORITY_BANDS,
    REGIME_IDS,
    _build_m1_stage_gate,
    _evaluate_hierarchical_two_stage,
    _fit_causal_fir_converged,
)
from src.phase_f.eval.independent_verifier import run_independent_verification
from src.phase_f.eval.pareto_frontier import PARETO_TIERS, run_pareto_frontier
from src.phase_f.eval.runner_phase_f import STAGES
from src.phase_f.integrity.reporting_schema import BenchmarkTier, OracleScopeMetadata, StandardResultRow
from src.phase_f.eval.pro3_protocol_audit import (
    PRO3_ACTIVE_ONLY_STATUS,
    PublishedSourceEvidence,
    audit_protocol_document,
    audit_published_pro3_claims,
    compute_ear_canal_vs_room_physics_comparison,
    run_pro3_protocol_audit,
    validate_three_state_fixture_submission,
)
from src.phase_f.integrity.splits_f import (
    PF_FINAL_IDS,
    PF_RESERVE_IDS,
    YA_PERMANENTLY_SEALED_IDS,
)
from src.phase_f.physics.physical_mc_disturbance import generate_monte_carlo_rooms

REPO_ROOT: Path = Path(__file__).resolve().parents[2]


def test_pro3_protocol_audit_retains_not_verified_and_checks_doc() -> None:
    rep = run_pro3_protocol_audit()
    assert rep["pro3_benchmark_status"] == PRO3_ACTIVE_ONLY_STATUS
    assert rep["dependency_status"] == "NOT_VERIFIED"
    assert rep["protocol_document_audit"]["passed"] is True
    assert rep["protocol_document_audit"]["missing_clauses"] == []

    pub = rep["published_claims_audit"]
    assert pub["n_sources_audited"] >= 3
    assert pub["n_protocol_compliant_sources"] == 0
    assert pub["north_star_target_status_label"] == "NORTH_STAR_TARGET_PRO3_NOT_VERIFIED"

    # Ear-canal vs room physical scaling invariants
    phys = compute_ear_canal_vs_room_physics_comparison()
    assert phys["ear_canal"]["modes_below_1000hz"] == 0
    assert phys["ear_canal"]["half_wave_hz"] > 7000.0
    assert phys["occupied_room_reference"]["schroeder_freq_hz"] < 250.0
    assert phys["occupied_room_reference"]["weyl_modes_below_1000hz"] > 5000.0
    assert phys["scaling_ratios"]["room_to_ear_canal_volume_ratio"] > 1e7

    # Only if a fully compliant verified source is supplied does it switch to PASS
    compliant_src = PublishedSourceEvidence(
        source_id="VERIFIED_LAB_TEST",
        publisher="Independent Lab",
        fixture_type="B&K 5128",
        reported_passive_summary="Measured",
        reported_total_anc_summary="Measured",
        has_raw_wav_sha256=True,
        has_three_state_open_off_on_separation=True,
        has_multi_refit_ci=True,
        has_snr_floor_mask=True,
        has_diffuse_vs_planewave_check=True,
        has_unweighted_4band_energy=True,
        has_digital_provenance_manifest=True,
    )
    res_ok = audit_published_pro3_claims([compliant_src])
    assert res_ok["dependency_status"] == "PASS"


def test_pro3_three_state_fixture_validator() -> None:
    fs = 8000.0
    N = 8000
    rng = np.random.default_rng(99)
    sig = rng.standard_normal(N)
    p_open = 1.0 * sig
    p_off = 0.5 * sig   # +6.02 dB passive
    p_on = 0.05 * sig   # +20.0 dB active
    p_noise = 0.001 * rng.standard_normal(N)

    good = validate_three_state_fixture_submission(
        p_open=p_open,
        p_off=p_off,
        p_on=p_on,
        p_noise_on=p_noise,
        fs_hz=fs,
        refit_passive_50_200_db_trials=[6.0, 6.1, 5.9, 6.2, 5.8],
        chamber_uniformity_max_dev_db=1.2,
        n_diffuse_loudspeakers=4,
        has_multi_azimuth_pw_check=True,
        artifact_sha256_manifest={"open.wav": "a" * 64, "off.wav": "b" * 64, "on.wav": "c" * 64, "noise.wav": "d" * 64},
    )
    assert good["status"] == "PASS"
    assert good["identity_max_err_db"] < 1e-10
    assert abs(good["bands"]["80-250"]["delta_passive_db"] - 10.0 * math.log10(4.0)) < 0.05
    assert abs(good["bands"]["80-250"]["delta_active_db"] - 20.0) < 0.05
    assert len(good["third_octave"]) == 20

    # Low SNR (< 15 dB) must FAIL
    low_snr = validate_three_state_fixture_submission(
        p_open=p_open,
        p_off=p_off,
        p_on=p_on,
        p_noise_on=0.05 * sig,
        fs_hz=fs,
        refit_passive_50_200_db_trials=[6.0, 6.1, 5.9, 6.2, 5.8],
        chamber_uniformity_max_dev_db=1.2,
        n_diffuse_loudspeakers=4,
        has_multi_azimuth_pw_check=True,
        artifact_sha256_manifest={"open.wav": "a" * 64, "off.wav": "b" * 64, "on.wav": "c" * 64, "noise.wav": "d" * 64},
    )
    assert low_snr["status"] == "FAIL"

    # Non-finite input must return INVALID
    bad_nan = p_on.copy()
    bad_nan[10] = np.nan
    inv = validate_three_state_fixture_submission(
        p_open=p_open,
        p_off=p_off,
        p_on=bad_nan,
        p_noise_on=p_noise,
        fs_hz=fs,
        refit_passive_50_200_db_trials=[6.0, 6.1, 5.9, 6.2, 5.8],
        chamber_uniformity_max_dev_db=1.2,
        n_diffuse_loudspeakers=4,
        has_multi_azimuth_pw_check=True,
        artifact_sha256_manifest={"open.wav": "a" * 64, "off.wav": "b" * 64, "on.wav": "c" * 64, "noise.wav": "d" * 64},
    )
    assert inv["status"] == "INVALID"


def test_exp01_16_factors_and_historical_anchor_isolation() -> None:
    assert len(FACTOR_DEFS) == 16
    assert len(HISTORICAL_ANCHOR_IDS) == 21
    anchors = _load_historical_anchor_rooms()
    ids = [r.room_id for r in anchors]
    assert ids == list(HISTORICAL_ANCHOR_IDS)
    assert not (set(ids) & YA_PERMANENTLY_SEALED_IDS)
    assert not (set(ids) & PF_FINAL_IDS)
    assert not (set(ids) & PF_RESERVE_IDS)

    base = _nominal_d1_spec(anchors[0])
    full = generate_monte_carlo_rooms(n_rooms=2, master_seed=20261216)[0]

    # Empty toggle keeps nominal D.1 parameters and K_io=1, ism_order=6
    sp0, k0, ism0, dur0, ev0 = _apply_factor_toggle(base, full, set())
    assert k0 == 1 and ism0 == 6 and dur0 == 14.0 and ev0 == 6.0
    assert sp0.flanking_energy_ratio == 0.0
    assert sp0.lx_m == base.lx_m

    # Toggle F12 sets K_io=4 + LHS electrical_delay_us without mutating F01 geometry
    sp12, k12, ism12, _, _ = _apply_factor_toggle(base, full, {"F12_kio_and_electrical_delay"})
    assert k12 == 4 and ism12 == 6
    assert sp12.electrical_delay_us == full.electrical_delay_us
    assert sp12.lx_m == base.lx_m

    # Toggle F15 sets (duration=10s, eval_start=4.5s, ism_order=3)
    _, _, ism15, dur15, ev15 = _apply_factor_toggle(base, full, {"F15_eval_window_and_ism_order"})
    assert ism15 == 3 and dur15 == 10.0 and ev15 == 4.5


def test_exp03_m1_stage_gate_section15_logic(tmp_path: Path) -> None:
    assert len(ARCH_IDS_A_TO_F) == 6
    assert len(REGIME_IDS) == 5

    def _mk_bands(dl_80: float, p05: float = 0.05) -> dict[str, Any]:
        return {
            "bands": {
                b: {
                    "mean_dl_db": dl_80 if b in ("30-80", "80-250") else 1.5,
                    "max_worst_p05_amp_db": p05,
                }
                for b in PRIORITY_BANDS
            },
            "si_pass_pct": 100.0,
        }

    by_arch: dict[str, Any] = {}
    for aid in ARCH_IDS_A_TO_F:
        dl_r5 = 1.8 if aid.startswith(("Arch_A", "Arch_B")) else 6.2
        by_arch[aid] = {
            "R1_full_information__TIER_O_ORACLE_BOUND": _mk_bands(12.0 if aid.startswith(("Arch_C", "Arch_D", "Arch_E", "Arch_F")) else 5.0),
            "R3_exterior_plus_interface__TIER_S_OFFLINE_SIM": _mk_bands(dl_r5 + 0.5),
            "R4_exterior_interface_interior__TIER_S_OFFLINE_SIM": _mk_bands(dl_r5 + 0.8),
            "R5_realistically_calibrated__TIER_CL_CLOSED_LOOP": _mk_bands(dl_r5, p05=0.05),
        }

    exp01_dir = tmp_path / "exp01"
    exp02_dir = tmp_path / "exp02"
    exp01_dir.mkdir()
    exp02_dir.mkdir()
    (exp01_dir / "exp01_summary.json").write_text(
        json.dumps({"mc108_summary": {"track_a_m7_decision": "NO-GO"}}), encoding="utf-8"
    )
    (exp02_dir / "exp02_summary.json").write_text(
        json.dumps({"mean_delta_max_floor_db": 22.54}), encoding="utf-8"
    )

    gate = _build_m1_stage_gate({"architecture_regime_summary": by_arch}, exp01_dir, exp02_dir)
    assert gate["exp01_track_a_m7_decision"] == "NO-GO"
    assert gate["pro3_benchmark_status"] == "PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED"
    assert "Arch_A_boundary_field_first" in gate["pruned_architectures"]
    assert "Arch_B_impedance_field_first" in gate["pruned_architectures"]
    assert "Arch_C_single_plane_tx_first" in gate["authorized_for_f1_f2"]
    assert "Arch_D_dual_plane_huygens_tx_first" in gate["authorized_for_f1_f2"]
    assert "Arch_E_hybrid_tx_plus_lf_trim" in gate["authorized_for_f3_f4"]
    assert "Arch_F_multisurface_volumetric_hybrid" in gate["authorized_for_f3_f4"]


def test_eval_modules_zero_hardcoded_windows_paths() -> None:
    forbidden = ("E:\\", "E:/", "C:\\Users\\", "C:/Users/")
    for fp in (REPO_ROOT / "src" / "phase_f" / "eval").glob("*.py"):
        txt = fp.read_text(encoding="utf-8")
        for pat in forbidden:
            assert pat not in txt, f"Hardcoded path literal {pat!r} found in {fp}"


def test_exp03_m1_01_convergence_gate_and_m1_02_closed_loop_full_episode_si(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verify M1-01 (LSQR fallback & PASS/INVALID convergence gate <= 1e-5) and
    M1-02 (genuine closed-loop streaming for TIER_CL + full [0, N) SI audit on TIER_S/TIER_CL).
    """
    from src.phase_f.physics.huygens_basis import _make_channel_spec_nd91
    from src.physics.interface_models_d1.device_twins_d1 import load_d15_device_twins
    from src.physics.modal_solver import RoomSpec

    fs_hz = 1000
    N = 400
    N_tr = 160
    ev0 = 160
    L_rir = 16
    R = 2
    B = 2
    M_if = 2
    M_e = 2

    rng = np.random.default_rng(12345)
    x_ref = rng.standard_normal((R, N)) * 0.2
    g_if = np.zeros((M_if, B, L_rir), dtype=np.float64)
    g_if[:, :, 2] = np.eye(M_if, B) * 0.5
    g_ev = g_if.copy()
    g_ct = g_if.copy()
    d_if = np.zeros((M_if, N), dtype=np.float64)
    d_if[:, 2:] = -0.3 * x_ref[:, :-2]
    p_B = d_if.copy()
    p_A = 1.5 * p_B

    twins = load_d15_device_twins()
    spk = twins["loudspeaker_nd91_4"]
    from src.dsp.actuator_constraints_e import build_channel_state_space
    ss = build_channel_state_space(spk, fs_hz=fs_hz, horizon_H=8)
    lim = np.full(16, spk.d.Vmax_v, dtype=np.float64)
    specs = tuple(_make_channel_spec_nd91(i, "aperture", spk, ss, lim) for i in range(B))

    ctx = {
        "fs_hz": fs_hz,
        "N": N,
        "N_tr": N_tr,
        "ev0": ev0,
        "L_rir": L_rir,
        "eval_coords": np.array([[1.0, 1.0, 1.1], [2.0, 1.5, 1.1]], dtype=np.float64),
        "room": RoomSpec(
            room_id="PF_DEV_TEST",
            name="test",
            dimensions_m=(4.0, 3.0, 2.5),
            rt60_s=0.4,
            primary_aperture_m=(0.0, 1.5, 1.2),
        ),
    }
    arch_def = {
        "arch_id": "Arch_C_single_plane_tx_first",
        "mode": "tx_first",
        "channel_specs": specs,
        "iface_slice": slice(0, B),
        "trim_slice": slice(0, 0),
    }
    oracle_map = {"30-80": 10.0, "80-250": 10.0, "250-500": 6.0, "500-1000": 3.0}
    f_ref = np.zeros((R, B, L_rir), dtype=np.float64)
    f_ref[:, :, 3] = 0.05

    # 1. Converged TIER_S vs TIER_CL (genuine closed-loop streaming with F_ref + k_io_cl=2 + FxLMS + SI QP)
    res_s = _evaluate_hierarchical_two_stage(
        ctx, arch_def,
        x_ref_train=x_ref[:, :N_tr],
        x_ref_full=x_ref,
        d_iface_tr=d_if[:, :N_tr],
        d_ctrl_tr=d_if[:, :N_tr],
        g_iface_hat_rir=g_if,
        g_ctrl_hat_rir=g_ct,
        g_eval_true_rir=g_ev,
        g_ctrl_true_rir=g_ct,
        p_orig_A_full=p_A,
        p_B_full=p_B,
        oracle_a1_map=oracle_map,
        run_closed_loop_si=False,
        L_w=16,
    )
    assert res_s["solver_rel_residual"] <= 1e-5
    assert res_s["converged"] is True
    assert res_s["execution_status"] == "PASS"
    assert res_s["cl_diagnostics"] is None
    assert res_s["si"]["within_si"] is True

    res_cl = _evaluate_hierarchical_two_stage(
        ctx, arch_def,
        x_ref_train=x_ref[:, :N_tr],
        x_ref_full=x_ref,
        d_iface_tr=d_if[:, :N_tr],
        d_ctrl_tr=d_if[:, :N_tr],
        g_iface_hat_rir=g_if,
        g_ctrl_hat_rir=g_ct,
        g_eval_true_rir=g_ev,
        g_ctrl_true_rir=g_ct,
        p_orig_A_full=p_A,
        p_B_full=p_B,
        oracle_a1_map=oracle_map,
        g_iface_true_rir=g_if,
        d_iface_full=d_if,
        d_ctrl_full=d_if,
        f_ref_true_rir=f_ref,
        run_closed_loop_si=True,
        k_io_cl_samples=2,
        cl_seed=99,
        L_w=16,
    )
    assert res_cl["execution_status"] == "PASS"
    assert res_cl["cl_diagnostics"] is not None
    assert res_cl["cl_diagnostics"]["k_io_cl_samples"] == 2
    assert res_cl["si"]["within_si"] is True
    assert res_cl["metrics"]["bands"]["80-250"]["delta_active_global_db"] != res_s["metrics"]["bands"]["80-250"]["delta_active_global_db"]

    # 2. Full [0, N) SI audit catches violation BEFORE ev0 (n=5 < ev0=160)
    x_spike = x_ref.copy()
    x_spike[:, 5] = 500.0
    res_s_spike = _evaluate_hierarchical_two_stage(
        ctx, arch_def,
        x_ref_train=x_ref[:, :N_tr],
        x_ref_full=x_spike,
        d_iface_tr=d_if[:, :N_tr],
        d_ctrl_tr=d_if[:, :N_tr],
        g_iface_hat_rir=g_if,
        g_ctrl_hat_rir=g_ct,
        g_eval_true_rir=g_ev,
        g_ctrl_true_rir=g_ct,
        p_orig_A_full=p_A,
        p_B_full=p_B,
        oracle_a1_map=oracle_map,
        run_closed_loop_si=False,
        L_w=16,
    )
    assert res_s_spike["si"]["within_si"] is False

    # 3. Non-converged solver (> 1e-5) triggers LSQR fallback and marks INVALID if still > 1e-5
    calls: list[str] = []

    def _fake_nonconv(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(str(kwargs.get("solver_method")))
        res_val = 5e-4 if kwargs.get("solver_method") == "precond_cg" else 2e-5
        return {
            "W_fir": np.zeros((B, R, 16), dtype=np.float64),
            "solver_info": {"final_normal_rel_residual": res_val},
        }

    monkeypatch.setattr("src.phase_f.eval.exp03_architectures.fit_causal_field_fir_d1", _fake_nonconv)
    _, rel_bad = _fit_causal_fir_converged(
        x_ref[:, :N_tr], d_if[:, :N_tr], g_if,
        fs_hz=fs_hz, L_w=16, reg_rel=1e-3, smooth_rel=1e-4,
        band_weights={"30-80": 0.25, "80-250": 0.25, "250-500": 0.25, "500-1000": 0.25},
    )
    assert calls == ["precond_cg", "exact_lsqr"]
    assert rel_bad == pytest.approx(2e-5)

    res_inv = _evaluate_hierarchical_two_stage(
        ctx, arch_def,
        x_ref_train=x_ref[:, :N_tr],
        x_ref_full=x_ref,
        d_iface_tr=d_if[:, :N_tr],
        d_ctrl_tr=d_if[:, :N_tr],
        g_iface_hat_rir=g_if,
        g_ctrl_hat_rir=g_ct,
        g_eval_true_rir=g_ev,
        g_ctrl_true_rir=g_ct,
        p_orig_A_full=p_A,
        p_B_full=p_B,
        oracle_a1_map=oracle_map,
        run_closed_loop_si=False,
        L_w=16,
    )
    assert res_inv["converged"] is False
    assert res_inv["execution_status"] == "INVALID"

    # 4. OracleScopeMetadata scope_note contract
    meta = OracleScopeMetadata(
        grid_name="validation_330pt_3heights",
        n_eval_points=330,
        fir_len_taps=0,
        lookahead_taps=32768,
        n_channels=24,
        n_refs=4,
        reg_rel=1e-5,
        sensor_assumptions="Arch_C_noncausal_si",
        scope_note="Finite parameterized Oracle upper bound (nfft=32768); NOT universal.",
    )
    assert meta.lookahead_taps == 32768
    assert meta.reg_rel == 1e-5
    assert "NOT universal" in meta.scope_note


def _mk_std_row_dict(
    arch_id: str,
    ctrl_ver: str,
    tier: BenchmarkTier,
    room_id: str = "PF_DEV_01",
    band_hz: str = "80-250",
    dl_active: float = 6.0,
    si_status: str = "SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED",
    within_si: bool = True,
    exec_status: str = "PASS",
    res: float = 1e-6,
) -> dict[str, Any]:
    scope = (
        OracleScopeMetadata(
            grid_name="val",
            n_eval_points=330,
            fir_len_taps=0,
            lookahead_taps=32768,
            n_channels=96,
            n_refs=4,
            reg_rel=1e-5,
            sensor_assumptions="oracle",
            scope_note="test",
        )
        if tier == BenchmarkTier.TIER_O_ORACLE_BOUND
        else None
    )
    row = StandardResultRow(
        architecture_id=arch_id,
        physical_model_version="v5.0_test",
        controller_version=ctrl_ver,
        benchmark_tier=tier.value,
        dataset_split="PF_DEV",
        room_id=room_id,
        disturbance_realization_id=f"{room_id}_s1",
        disturbance_sha256="a" * 64,
        solver_config_id="test_cfg",
        evaluation_protocol_version="v5.0_test",
        git_commit_sha="deadbeef",
        execution_status=exec_status,
        band_hz=band_hz,
        delta_active_global_db=dl_active,
        delta_active_median_db=dl_active,
        delta_active_p05_db=dl_active - 1.0,
        delta_active_p50_db=dl_active,
        delta_active_p95_db=dl_active + 1.0,
        delta_passive_A_to_B_db=0.0,
        delta_total_A_to_C_db=dl_active,
        cov_3db_pct=90.0,
        cov_6db_pct=50.0,
        cov_10db_pct=10.0,
        cov_15db_pct=0.0,
        cov_20db_pct=0.0,
        cov_25db_pct=0.0,
        cov_30db_pct=0.0,
        residual_rms_pa=0.05,
        baseline_B_rms_pa=0.10,
        LAeq_B_db=74.0,
        LAeq_C_db=68.0,
        delta_LAeq_active_db=dl_active,
        LCeq_B_db=74.0,
        LCeq_C_db=68.0,
        delta_LCeq_active_db=dl_active,
        band_energy_B_pa2=0.01,
        band_energy_C_pa2=0.0025,
        worst_p05_amp_db=0.0,
        cvar_5pct_db=0.0,
        hotspot_gt_1db_pct=0.0,
        max_hotspot_cluster_pct=0.0,
        max_hotspot_amp_db=0.0,
        oracle_retention_eta_pct=50.0,
        eta_denominator_valid=True,
        atten_ext_airborne_db=dl_active,
        atten_flanking_db=0.0,
        atten_interior_noise_db=0.0,
        desired_sound_attenuation_db=0.0,
        desired_sound_distortion_nmse_db=-40.0,
        speech_band_preservation_pct=100.0,
        max_v_peak_v=5.0,
        max_x_peak_mm=1.0,
        max_p_active_w=2.0,
        max_p_window_025s_w=2.0,
        within_full_episode_si_bounds=within_si,
        si_feasibility_status=si_status,
        numerical_uncertainty_db=0.15,
        solver_normal_rel_residual=res,
        oracle_scope=scope,
    )
    return row.to_dict()


def test_pareto_frontier_strict_3tier_separation_and_dsp_gates(tmp_path: Path) -> None:
    import csv

    exp02_dir = tmp_path / "exp02_huygens_feasibility"
    f1_dir = tmp_path / "f1_single_path"
    f3_dir = tmp_path / "f3_multisurface"
    for d in (exp02_dir, f1_dir, f3_dir):
        d.mkdir(parents=True, exist_ok=True)

    def _dump(path: Path, rows: list[dict[str, Any]]) -> None:
        fields = list(rows[0].keys())
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})

    # H8 (unverified Xmax) must be excluded from POTENTIAL_ENGINEERING_PROTOTYPE
    _dump(
        exp02_dir / "exp02_huygens_basis.csv",
        [
            _mk_std_row_dict(
                "H8_structural_acoustic_hybrid",
                "tier_s",
                BenchmarkTier.TIER_S_OFFLINE_SIM,
                dl_active=5.5,
                si_status="NOT_VERIFIED_XMAX_MISSING_IN_DATASHEET",
            )
        ],
    )
    # 96 ch Oracle (Tier 1 only) + 96 ch SI causal (Tier 2 only, >48ch)
    _dump(
        f1_dir / "f1_results.csv",
        [
            _mk_std_row_dict("F1_L4_dense_96ch_uncon", "tier_o", BenchmarkTier.TIER_O_ORACLE_BOUND, dl_active=17.2),
            _mk_std_row_dict("F1_L4_dense_96ch_si", "tier_s", BenchmarkTier.TIER_S_OFFLINE_SIM, dl_active=7.4),
        ],
    )
    # 32 ch SI causal (eligible for BOTH Tier 2 & Tier 3)
    _dump(
        f3_dir / "f3_results.csv",
        [
            _mk_std_row_dict("F3_single_aperture_archD", "tier_cl", BenchmarkTier.TIER_CL_CLOSED_LOOP, dl_active=4.2),
        ],
    )

    out_dir = tmp_path / "architecture_pareto"
    summary = run_pareto_frontier(results_root=tmp_path, out_dir=out_dir)

    assert summary["tiers_strictly_separated"] is True
    assert summary["hardware_mcu_timing"] == "NOT_VERIFIED"
    assert summary["chipset_locked"] is False
    assert summary["pro3_benchmark_status"] == PRO3_ACTIVE_ONLY_STATUS

    for fname in (
        "pareto_frontier_tiers.csv",
        "pareto_summary.json",
        "pareto_frontier.png",
        "pro3_protocol_audit_summary.json",
        "manifest.json",
        "artifact_hashes.json",
    ):
        assert (out_dir / fname).is_file()

    with (out_dir / "pareto_frontier_tiers.csv").open("r", encoding="utf-8") as fh:
        prows = list(csv.DictReader(fh))

    tier1 = {r["architecture_id"] for r in prows if r["pareto_tier"] == PARETO_TIERS[0]}
    tier2 = {r["architecture_id"] for r in prows if r["pareto_tier"] == PARETO_TIERS[1]}
    tier3 = {r["architecture_id"] for r in prows if r["pareto_tier"] == PARETO_TIERS[2]}
    assert tier1 == {"F1_L4_dense_96ch_uncon"}
    assert "F1_L4_dense_96ch_si" in tier2 and "F1_L4_dense_96ch_si" not in tier3
    assert "H8_structural_acoustic_hybrid" in tier2 and "H8_structural_acoustic_hybrid" not in tier3
    assert "F3_single_aperture_archD" in tier2 and "F3_single_aperture_archD" in tier3


def test_independent_verifier_live_f0_to_f3_and_negative_checks(tmp_path: Path) -> None:
    assert STAGES == ("f0", "exp01", "exp02", "exp03", "f1_f3", "f4", "m3", "verify", "all")

    # Live read-only verification on completed F0..F3 artifacts in workspace
    rep = run_independent_verification(repo_root=REPO_ROOT, require_f4=False, require_pareto=False)
    assert rep["overall_status"] == "PASS"
    assert rep["split_isolation_verified"] is True
    assert rep["boundaries_preserved"] is True
    assert rep["code_integrity"]["path_portability_passed"] is True
    assert rep["code_integrity"]["frozen_phase_e_intact"] is True
    assert rep["subdir_audits"]["f0_integrity"]["status"] == "PASS"
    assert rep["subdir_audits"]["exp01_montecarlo_decomposition"]["status"] == "PASS"
    assert rep["subdir_audits"]["exp02_huygens_feasibility"]["status"] == "PASS"
    assert rep["subdir_audits"]["exp03_matched_architectures"]["status"] == "PASS"
    assert rep["subdir_audits"]["f1_single_path"]["status"] == "PASS"
    assert rep["subdir_audits"]["f2_active_interface"]["status"] == "PASS"
    assert rep["subdir_audits"]["f3_multisurface"]["status"] == "PASS"

    # Negative check: unseal lock or missing required F4 must fail verification
    (tmp_path / "phase_f_unseal_lock.json").write_text("{}", encoding="utf-8")
    bad_rep = run_independent_verification(results_root=tmp_path, repo_root=REPO_ROOT, require_f4=True, require_pareto=True)
    assert bad_rep["overall_status"] == "FAIL"
    assert bad_rep["unseal_lock_exists"] is True
