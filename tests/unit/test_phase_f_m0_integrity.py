"""
test_phase_f_m0_integrity.py
Independent black-box acceptance & regression tests for AAS-Bar V5.0 Phase F Milestone M0 (F0).

Covers:
  1. PhaseFSplitGuard (`splits_f.py`): YA01-YA06 permanent block across all file-open paths
     and relative-path bypass attempts, PF_FINAL/PF_RESERVE development blocking, historical
     X/Y regression coexistence with SplitAccessGuard, freeze manifest tamper detection, and
     one-shot `unseal_once` lock enforcement.
  2. DependencyGraph (`dependency_graph.py`): all 6 states, legacy `"NOT VERIFIED"` ->
     `"NOT_VERIFIED"` normalization, `None` -> `NOT_TESTED` (never PASS), topological severity
     propagation, cycle/missing-node errors.
  3. Reporting Schema (`reporting_schema.py`): strict Tier O/S/CL/A separation, mandatory
     `OracleScopeMetadata` on Tier O, `StandardResultRow` validation, exact linear-energy
     A/B/C identities, and 5-tuple `CheckpointProvenance` invalidation.
  4. Forensic Bug Audits & TF Uncertainty (`bug_audits.py`, `tf_uncertainty.py`): independent
     analytical/numerical verification of BUG-057 (K_io={1,2,4,8,16}), BUG-058 (sinc(kr) vs i.i.d.),
     BUG-059 (disjoint rooms), 1.5 cm free-field phase (4.72 deg @ 300 Hz, 6.30 deg @ 400 Hz),
     and spatial Nyquist aliasing (c/(2*d) = 245 Hz).
  5. Mathematical invariants (`f0_audit.py` / `f0_integrity_matrix.json`) and zero hardcoded
     Windows drive/user path literals in `src/phase_f/**/*.py`.
"""

from __future__ import annotations

import builtins
import hashlib
import io
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from src.evaluation.reproducibility import REPO_ROOT, load_yaml_config
from src.evaluation.split_audit import SplitAccessGuard
from src.phase_f.integrity import (
    ALLOWED_PERMITTED_CONCLUSIONS,
    BenchmarkTier,
    CheckpointProvenance,
    DependencyGraph,
    DependencyStatus,
    FreezeIntegrityError,
    HISTORICAL_OBSERVED_IDS,
    OracleScopeMetadata,
    PF_DEV,
    PF_FINAL,
    PF_RESERVE,
    PF_VAL,
    PhaseFSplitGuard,
    SplitIsolationError,
    StandardResultRow,
    YA_PERMANENTLY_SEALED_IDS,
    assert_room_ids_allowed,
    compute_linear_energy_abc_metrics,
    compute_phase_f_freeze_manifest,
    normalize_status,
    verify_phase_f_freeze_manifest,
)
from src.phase_f.integrity.bug_audits import (
    audit_bug_057_kio_latency_confounding,
    audit_bug_058_unphysical_iid_mixing,
    audit_bug_059_matched_mc_mismatch,
    audit_legacy_phase_e_defects,
)
from src.phase_f.integrity.f0_audit import (
    _check_causal_fractional_delay,
    _check_fft_and_parseval,
    _check_linear_vs_circular_convolution,
)
from src.phase_f.integrity.reporting_schema import (
    filter_valid_checkpoints,
    validate_checkpoint_record,
)
import src.phase_f.integrity.splits_f as splits_f
from src.phase_f.integrity.tf_uncertainty import (
    analyze_tf_positioning_uncertainty,
    clock_offset_phase_deg,
    free_field_plane_wave_phase_deg,
    spatial_aliasing_nyquist_hz,
)


def _make_valid_row(**overrides: Any) -> StandardResultRow:
    base: dict[str, Any] = dict(
        architecture_id="Arch_C",
        physical_model_version="v5.0",
        controller_version="ctrl_test",
        benchmark_tier=BenchmarkTier.TIER_S_OFFLINE_SIM.value,
        dataset_split="PF_DEV",
        room_id="PF_DEV_01",
        disturbance_realization_id="dist_01",
        disturbance_sha256="a" * 64,
        solver_config_id="cfg_01",
        evaluation_protocol_version="v5.0",
        git_commit_sha="c3e5c39",
        execution_status="PASS",
        band_hz="80-250",
        delta_active_global_db=6.0,
        delta_active_median_db=5.8,
        delta_active_p05_db=2.5,
        delta_active_p50_db=5.8,
        delta_active_p95_db=9.2,
        delta_passive_A_to_B_db=2.5,
        delta_total_A_to_C_db=8.5,
        cov_3db_pct=92.0,
        cov_6db_pct=55.0,
        cov_10db_pct=12.0,
        cov_15db_pct=0.0,
        cov_20db_pct=0.0,
        cov_25db_pct=0.0,
        cov_30db_pct=0.0,
        residual_rms_pa=0.04,
        baseline_B_rms_pa=0.08,
        LAeq_B_db=62.0,
        LAeq_C_db=56.0,
        delta_LAeq_active_db=6.0,
        LCeq_B_db=67.0,
        LCeq_C_db=61.0,
        delta_LCeq_active_db=6.0,
        band_energy_B_pa2=1.0e-2,
        band_energy_C_pa2=2.51e-3,
        worst_p05_amp_db=0.0,
        cvar_5pct_db=1.8,
        hotspot_gt_1db_pct=0.0,
        max_hotspot_cluster_pct=0.0,
        max_hotspot_amp_db=0.0,
        oracle_retention_eta_pct=75.0,
        eta_denominator_valid=True,
        atten_ext_airborne_db=6.2,
        atten_flanking_db=1.0,
        atten_interior_noise_db=0.5,
        desired_sound_attenuation_db=0.1,
        desired_sound_distortion_nmse_db=-26.0,
        speech_band_preservation_pct=98.5,
        max_v_peak_v=6.0,
        max_x_peak_mm=1.5,
        max_p_active_w=0.8,
        max_p_window_025s_w=0.9,
        within_full_episode_si_bounds=True,
        si_feasibility_status="VERIFIED",
        numerical_uncertainty_db=0.05,
        solver_normal_rel_residual=1e-7,
        oracle_scope=None,
    )
    base.update(overrides)
    return StandardResultRow(**base)


def _canonical_room_sha(room_dict: dict[str, Any]) -> str:
    payload = {k: v for k, v in room_dict.items() if k != "spec_sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _init_clean_mini_repo(root: Path) -> tuple[Path, Path, Path]:
    """Create a self-contained clean git repo in `tmp_path` for real `unseal_once` testing."""
    for sub in ("src", "tests", "data/input", "configs/rooms", "configs/benchmarks"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    (root / "src" / "marker.py").write_text("X = 1\n", encoding="utf-8")
    (root / "tests" / "marker_test.py").write_text("assert True\n", encoding="utf-8")
    ds_path = root / "data" / "input" / "probe.wav"
    ds_path.write_bytes(b"RIFF0000WAVE")
    cfg_gate = root / "configs" / "benchmarks" / "gate.yaml"
    cfg_gate.write_text("version: 5.0\n", encoding="utf-8")
    shortlist = root / "configs" / "shortlist.json"
    shortlist.write_text('{"shortlist": ["Arch_C"]}\n', encoding="utf-8")

    def _mk_room(rid: str, l_x: float) -> dict[str, Any]:
        d = {
            "id": rid,
            "name": f"Room {rid}",
            "dimensions_m": [l_x, 3.4, 2.7],
            "rt60_s": 0.45,
        }
        d["spec_sha256"] = _canonical_room_sha(d)
        return d

    splits_payload = {
        "schema_version": "5.0.0",
        "PF_DEV": [_mk_room("PF_DEV_01", 3.9)],
        "PF_VAL": [_mk_room("PF_VAL_01", 4.3)],
        "PF_FINAL": [_mk_room("PF_FINAL_01", 4.7)],
        "PF_RESERVE": [_mk_room("PF_RESERVE_01", 5.1)],
    }
    splits_yaml = root / "configs" / "rooms" / "phase_f_splits.yaml"
    splits_yaml.write_text(yaml.safe_dump(splits_payload, sort_keys=False), encoding="utf-8")

    for cmd in (
        ["git", "init"],
        ["git", "config", "user.email", "tester@example.com"],
        ["git", "config", "user.name", "Tester"],
        ["git", "add", "."],
        ["git", "commit", "-m", "clean init"],
    ):
        subprocess.run(cmd, cwd=str(root), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return splits_yaml, shortlist, cfg_gate


# ---------------------------------------------------------------------------
# 1. PhaseFSplitGuard & Freeze / Unseal Governance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ya_id", ["YA01", "YA02", "YA03", "YA04", "YA05", "YA06"])
def test_ya01_ya06_blocked_across_all_open_paths_and_modes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ya_id: str
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    rel_data = Path(f"data/{ya_id.lower()}_probe.wav")
    abs_cfg = REPO_ROOT / "configs" / f"{ya_id.lower()}_room.yaml"
    abs_res = REPO_ROOT / "results" / f"{ya_id.lower()}_out.json"

    for mode in ("development", "frozen_final"):
        log_file = tmp_path / f"audit_{mode}_{ya_id}.json"
        with PhaseFSplitGuard(integrity_mode=mode, log_path=log_file) as guard:
            with pytest.raises(SplitIsolationError):
                builtins.open(str(rel_data), "rb")
            with pytest.raises(SplitIsolationError):
                io.open(str(rel_data), "rb")
            with pytest.raises(SplitIsolationError):
                abs_cfg.open("r", encoding="utf-8")
            with pytest.raises(SplitIsolationError):
                abs_res.read_text(encoding="utf-8")
            with pytest.raises(SplitIsolationError):
                rel_data.read_bytes()
            with pytest.raises(SplitIsolationError):
                guard.assert_room_authorized(ya_id)
            assert len(guard.unauthorized_attempts) == 6
            assert guard.to_audit_dict()["ya01_ya06_untouched"] is False

        # Standalone room guard outside context must also block YA01-YA06
        with pytest.raises(SplitIsolationError):
            assert_room_ids_allowed([ya_id], integrity_mode=mode)


def test_relative_path_bypasses_and_splits_yaml_direct_reads_blocked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    with PhaseFSplitGuard(integrity_mode="development", log_path=tmp_path / "rel_audit.json") as guard:
        # Relative path bypasses that defeated legacy SplitAccessGuard
        with pytest.raises(SplitIsolationError):
            open("data/ya01.wav", "rb")
        with pytest.raises(SplitIsolationError):
            io.open("results/ya03_summary.json", "r", encoding="utf-8")
        with pytest.raises(SplitIsolationError):
            Path("configs/phase_f_splits.yaml").read_text(encoding="utf-8")
        with pytest.raises(SplitIsolationError):
            Path("configs/rooms/phase_f_splits.yaml").read_text(encoding="utf-8")
        with pytest.raises(SplitIsolationError):
            Path("configs/rooms/phase_f_splits.yaml").read_bytes()
        with pytest.raises(SplitIsolationError):
            open("configs/pf_final_01.yaml", "r", encoding="utf-8")
        with pytest.raises(SplitIsolationError):
            Path("data/pf_reserve_02.wav").read_bytes()

        # Authorized reader exposes ONLY PF_DEV and PF_VAL
        splits = guard.load_authorized_splits("configs/rooms/phase_f_splits.yaml")
        assert [r["id"] for r in splits["PF_DEV"]] == list(PF_DEV)
        assert [r["id"] for r in splits["PF_VAL"]] == list(PF_VAL)
        assert "PF_FINAL" not in splits
        assert "PF_RESERVE" not in splits
        assert splits["disjointness_verified"] is True
        assert splits["ya01_ya06_sealed"] is True
        assert len(guard.unauthorized_attempts) == 7


def test_pf_final_reserve_dev_block_and_historical_xy_coexistence(tmp_path: Path) -> None:
    with PhaseFSplitGuard(integrity_mode="development", log_path=tmp_path / "dev_guard.json") as guard:
        # PF_DEV / PF_VAL allowed
        for rid in ("PF_DEV_01", "PF_VAL_06"):
            guard.assert_room_authorized(rid)
        # Historical observed X01-X12 / Y01-Y12 permitted in Phase F historical regression mode
        for hist_id in ("R01", "W06", "X01", "X12", "XA01", "Y01", "Y12"):
            assert hist_id in HISTORICAL_OBSERVED_IDS
            guard.assert_room_authorized(hist_id)

        # PF_FINAL & PF_RESERVE blocked in development mode
        for sealed_id in (*PF_FINAL, *PF_RESERVE, "PF_FINAL", "PF_RESERVE"):
            with pytest.raises(SplitIsolationError):
                guard.assert_room_authorized(sealed_id)

    # Coexistence with frozen SplitAccessGuard (no hook collision when SplitAccessGuard reads phase_d1_splits.yaml)
    with PhaseFSplitGuard(integrity_mode="development") as pf_guard:
        with SplitAccessGuard(integrity_mode="frozen_final") as legacy_guard:
            legacy_splits = legacy_guard.load_authorized_splits("configs/rooms/phase_d1_splits.yaml")
            assert legacy_splits["disjointness_verified"] is True
            legacy_guard.assert_room_authorized("X01")
            pf_guard.assert_room_authorized("X01")
            pf_guard.assert_room_authorized("Y12")
        assert pf_guard.to_audit_dict()["passed"] is True
        # YA01 still blocked by PhaseFSplitGuard even after historical X/Y access
        with pytest.raises(SplitIsolationError):
            pf_guard.assert_room_authorized("YA01")
        assert pf_guard.to_audit_dict()["passed"] is False


def test_freeze_manifest_catches_tampering_unlike_legacy_e7(tmp_path: Path) -> None:
    shortlist = tmp_path / "shortlist.json"
    shortlist.write_text('{"shortlist": ["Arch_C", "Arch_D"]}', encoding="utf-8")

    manifest = compute_phase_f_freeze_manifest(shortlist_path=shortlist, repo_root=REPO_ROOT)
    assert manifest["shortlist_sha256"] is not None
    assert len(manifest["config_sha256"]) >= 6
    assert len(manifest["dataset_sha256"]) >= 6

    clean = dict(manifest)
    clean["git_dirty_at_freeze"] = False
    clean_path = tmp_path / "freeze_clean.json"
    clean_path.write_text(json.dumps(clean), encoding="utf-8")

    # allow_dirty=True succeeds on matching SHA-256s
    ok_res = verify_phase_f_freeze_manifest(clean_path, allow_dirty=True, repo_root=REPO_ROOT)
    assert ok_res["verified"] is True

    # Each tampered hash section MUST fail verification
    for key in ("config_sha256", "dataset_sha256", "shortlist_sha256", "git_tree_sha"):
        bad = json.loads(clean_path.read_text(encoding="utf-8"))
        if key == "shortlist_sha256":
            bad["shortlist_sha256"] = "0" * 64
        else:
            first_k = next(iter(bad[key]))
            bad[key][first_k] = "0" * 64
        bad_path = tmp_path / f"freeze_bad_{key}.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(FreezeIntegrityError):
            verify_phase_f_freeze_manifest(bad_path, allow_dirty=True, repo_root=REPO_ROOT, raise_on_error=True)

    # git_dirty_at_freeze=True rejected when allow_dirty=False
    dirty_m = dict(manifest)
    dirty_m["git_dirty_at_freeze"] = True
    dirty_path = tmp_path / "freeze_dirty.json"
    dirty_path.write_text(json.dumps(dirty_m), encoding="utf-8")
    with pytest.raises(FreezeIntegrityError):
        verify_phase_f_freeze_manifest(dirty_path, allow_dirty=False, repo_root=REPO_ROOT, raise_on_error=True)


def test_unseal_once_lock_blocks_second_access_and_mismatched_sha256(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(splits_f, "_ALLOW_PHASE_F_UNSEALED_SPLIT", None)
    repo = tmp_path / "mini_repo"
    _, shortlist, cfg_gate = _init_clean_mini_repo(repo)
    lock_path = repo / "results" / "v5.0" / "phase_f" / "phase_f_unseal_lock.json"

    manifest = compute_phase_f_freeze_manifest(
        shortlist_path=shortlist,
        config_paths=["configs/benchmarks/gate.yaml", "configs/rooms/phase_f_splits.yaml"],
        dataset_paths=["data/input/probe.wav"],
        repo_root=repo,
    )
    assert manifest["git_dirty_at_freeze"] is False
    fm_path = tmp_path / "freeze_manifest.json"
    fm_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Cannot unseal in development mode
    with PhaseFSplitGuard(integrity_mode="development", repo_root=repo, unseal_lock_path=lock_path) as dev_g:
        with pytest.raises(SplitIsolationError):
            dev_g.unseal_once("PF_FINAL", fm_path)

    # First frozen_final unseal of PF_FINAL succeeds and records lock
    with PhaseFSplitGuard(integrity_mode="frozen_final", repo_root=repo, unseal_lock_path=lock_path) as fin_g:
        rows = fin_g.unseal_once("PF_FINAL", fm_path)
        assert [r["id"] for r in rows] == ["PF_FINAL_01"]
        fin_g.assert_room_authorized("PF_FINAL_01")
        # PF_RESERVE still blocked in this session
        with pytest.raises(SplitIsolationError):
            fin_g.assert_room_authorized("PF_RESERVE_01")

    assert lock_path.exists()

    # Second unseal_once("PF_FINAL", ...) MUST be blocked permanently
    monkeypatch.setattr(splits_f, "_ALLOW_PHASE_F_UNSEALED_SPLIT", None)
    with PhaseFSplitGuard(integrity_mode="frozen_final", repo_root=repo, unseal_lock_path=lock_path) as fin_g2:
        with pytest.raises(SplitIsolationError):
            fin_g2.unseal_once("PF_FINAL", fm_path)

    # Mismatched freeze manifest SHA-256 blocks PF_RESERVE unseal without consuming lock
    tampered = json.loads(fm_path.read_text(encoding="utf-8"))
    tampered["shortlist_sha256"] = "f" * 64
    bad_fm = tmp_path / "bad_freeze.json"
    bad_fm.write_text(json.dumps(tampered), encoding="utf-8")
    with PhaseFSplitGuard(integrity_mode="frozen_final", repo_root=repo, unseal_lock_path=lock_path) as res_g:
        with pytest.raises(SplitIsolationError):
            res_g.unseal_once("PF_RESERVE", bad_fm)
    lock_json = json.loads(lock_path.read_text(encoding="utf-8"))
    assert "PF_FINAL" in lock_json["unsealed_splits"]
    assert "PF_RESERVE" not in lock_json["unsealed_splits"]
    monkeypatch.setattr(splits_f, "_ALLOW_PHASE_F_UNSEALED_SPLIT", None)


# ---------------------------------------------------------------------------
# 2. DependencyGraph (6-State Enum & Propagation)
# ---------------------------------------------------------------------------


def test_dependency_graph_six_states_normalization_and_propagation(tmp_path: Path) -> None:
    expected_states = {"PASS", "FAIL", "NOT_TESTED", "NOT_VERIFIED", "INVALID", "NOT_APPLICABLE"}
    assert {s.value for s in DependencyStatus} == expected_states

    # Normalization rules: missing evidence NEVER defaults to PASS
    assert normalize_status("NOT VERIFIED") == DependencyStatus.NOT_VERIFIED
    assert normalize_status("not-verified") == DependencyStatus.NOT_VERIFIED
    assert normalize_status(None) == DependencyStatus.NOT_TESTED
    assert normalize_status(float("nan")) == DependencyStatus.INVALID
    assert normalize_status(float("inf")) == DependencyStatus.INVALID
    assert normalize_status("UNRECOGNIZED_TOKEN") == DependencyStatus.INVALID
    assert normalize_status("NA") == DependencyStatus.NOT_APPLICABLE
    assert normalize_status("N_A") == DependencyStatus.NOT_APPLICABLE
    assert normalize_status(False) == DependencyStatus.FAIL
    assert normalize_status(True) == DependencyStatus.PASS

    g = DependencyGraph("test_dag")
    g.add_node("n_pass", "Passing root", "PASS")
    g.add_node("n_untested", "Missing evidence", None)
    g.add_node("n_unverified", "Legacy space status", "NOT VERIFIED")
    g.add_node("n_fail", "Failed root", "FAIL")
    g.add_node("n_invalid", "Invalid root", float("nan"))
    g.add_node("n_na", "Not applicable root", "NOT_APPLICABLE")

    g.add_node("c_ok", "All pass/NA parents", "PASS", depends_on=["n_pass", "n_na"])
    g.add_node("c_untested", "Blocked by untested", "PASS", depends_on=["n_pass", "n_untested"])
    g.add_node("c_unverified", "NOT_VERIFIED > NOT_TESTED", "PASS", depends_on=["n_untested", "n_unverified"])
    g.add_node("c_fail", "FAIL > NOT_VERIFIED", "PASS", depends_on=["n_unverified", "n_fail"])
    g.add_node("c_invalid", "INVALID > FAIL", "PASS", depends_on=["n_fail", "n_invalid"])
    g.add_node("c_na_leaf", "NA stays NA despite FAIL parent", "NOT_APPLICABLE", depends_on=["n_fail"])

    eff = g.propagate()
    assert eff["c_ok"] == DependencyStatus.PASS
    assert eff["c_untested"] == DependencyStatus.NOT_TESTED
    assert eff["c_unverified"] == DependencyStatus.NOT_VERIFIED
    assert eff["c_fail"] == DependencyStatus.FAIL
    assert eff["c_invalid"] == DependencyStatus.INVALID
    assert eff["c_na_leaf"] == DependencyStatus.NOT_APPLICABLE

    out_path = g.save_json(tmp_path / "dag.json")
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["summary_counts"]["total_nodes"] == 12

    # Missing dependency & cycle detection
    g_missing = DependencyGraph("missing")
    g_missing.add_node("a", "A", "PASS", depends_on=["nonexistent"])
    with pytest.raises(KeyError):
        g_missing.propagate()

    g_cycle = DependencyGraph("cycle")
    g_cycle.add_node("a", "A", "PASS", depends_on=["b"])
    g_cycle.add_node("b", "B", "PASS", depends_on=["a"])
    with pytest.raises(ValueError):
        g_cycle.propagate()


# ---------------------------------------------------------------------------
# 3. Reporting Schema, Linear-Energy A/B/C Identity, & Checkpoint Provenance
# ---------------------------------------------------------------------------


def test_reporting_schema_tiers_oracle_scope_and_validation() -> None:
    assert {t.value for t in BenchmarkTier} == {
        "TIER_O_ORACLE_BOUND",
        "TIER_S_OFFLINE_SIM",
        "TIER_CL_CLOSED_LOOP",
        "TIER_A_ACOUSTIC_FIXTURE",
    }
    assert "GO" in ALLOWED_PERMITTED_CONCLUSIONS and "CONDITIONAL_FEASIBILITY" in ALLOWED_PERMITTED_CONCLUSIONS

    # Valid Tier S row passes
    assert _make_valid_row().validate() == []

    # Invalid/mixed tier rejected
    assert _make_valid_row(benchmark_tier="TIER_S_AS_A").validate()

    # Tier O without OracleScopeMetadata rejected (BUG-061); valid OracleScopeMetadata passes
    row_o = _make_valid_row(benchmark_tier=BenchmarkTier.TIER_O_ORACLE_BOUND.value, oracle_scope=None)
    assert any("BUG-061" in e for e in row_o.validate())

    row_o.oracle_scope = OracleScopeMetadata(
        grid_name="eval_24pt",
        n_eval_points=24,
        fir_len_taps=64,
        lookahead_taps=32,
        n_channels=16,
        n_refs=6,
        reg_rel=1e-3,
        sensor_assumptions="exterior_refs_only",
    )
    assert row_o.validate() == []

    # Broken A/B/C identity, NaN, and invalid status rejected
    assert _make_valid_row(delta_total_A_to_C_db=10.0).validate()
    assert _make_valid_row(delta_active_global_db=float("nan")).validate()
    assert _make_valid_row(execution_status="UNKNOWN").validate()


def test_linear_energy_abc_metrics_exact_analytical_fixture() -> None:
    # Independent analytical 2-point fixture:
    # - Passive A -> B drops amplitude by factor 0.5 at both points (+6.0206 dB passive)
    # - Active B -> C: point 0 (amplitude 10) drops by 3.0 dB; point 1 (amplitude 1) drops by 30.0 dB.
    #   True linear-energy active global delta = 10*log10((100 + 1) / (100*10^-0.3 + 1*10^-3)) = 3.043 dB
    #   (NOT unweighted mean(3, 30) = 16.5 dB, and passive 6.02 dB is NEVER credited to active!)
    fs_hz = 4000.0
    N = 1024
    t = np.arange(N, dtype=np.float64) / fs_hz
    sig = np.sin(2.0 * np.pi * 125.0 * t)
    p_orig_A = np.vstack([20.0 * sig, 2.0 * sig])
    p_off_B = np.vstack([10.0 * sig, 1.0 * sig])
    p_on_C = np.vstack([10.0 * (10.0 ** (-3.0 / 20.0)) * sig, 1.0 * (10.0 ** (-30.0 / 20.0)) * sig])
    coords = np.array([[2.0, 1.8, 1.1], [2.5, 1.8, 1.4]])

    res = compute_linear_energy_abc_metrics(
        p_orig_A,
        p_off_B,
        p_on_C,
        eval_coords=coords,
        room_dims=(5.0, 4.0, 2.8),
        fs_hz=fs_hz,
        oracle_a1_bands_db={"80-250": 6.0, "250-500": 0.05},
    )
    b_modal = res["bands"]["80-250"]
    expected_passive = 10.0 * math.log10(4.0)
    expected_active = 10.0 * math.log10(101.0 / (100.0 * 10.0 ** (-0.3) + 1.0 * 10.0 ** (-3.0)))
    assert abs(b_modal["delta_passive_A_to_B_db"] - expected_passive) < 1e-2
    assert abs(b_modal["delta_active_global_db"] - expected_active) < 1e-2
    assert abs(
        b_modal["delta_total_A_to_C_db"] - (b_modal["delta_passive_A_to_B_db"] + b_modal["delta_active_global_db"])
    ) < 1e-3
    assert b_modal["eta_denominator_valid"] is True
    expected_eta = ((1.0 - 10.0 ** (-expected_active / 10.0)) / (1.0 - 10.0 ** (-6.0 / 10.0))) * 100.0
    assert abs(b_modal["oracle_retention_eta_pct"] - expected_eta) < 0.25

    # Near-zero Oracle A1 denominator must mark eta invalid cleanly
    assert res["bands"]["250-500"]["eta_denominator_valid"] is False
    assert res["bands"]["250-500"]["oracle_retention_eta_pct"] is None


def test_checkpoint_provenance_validation_and_stale_invalidation(tmp_path: Path) -> None:
    prov = CheckpointProvenance("git123", "cfg456", "PF_DEV_01", "Arch_C", 42)
    assert prov.key_tuple() == ("git123", "cfg456", "PF_DEV_01", "Arch_C", 42)

    valid_rec = {
        "git_commit_sha": "git123",
        "config_sha256": "cfg456",
        "room_id": "PF_DEV_01",
        "arch_id": "Arch_C",
        "seed": 42,
        "dl_db": 7.5,
    }
    assert validate_checkpoint_record(valid_rec, expected_git_commit_sha="git123", expected_config_sha256="cfg456")[0]
    assert validate_checkpoint_record(valid_rec, expected_git_commit_sha="old_git") == (False, "stale_git_commit_sha")
    assert validate_checkpoint_record(valid_rec, expected_config_sha256="old_cfg") == (False, "stale_config_sha256")
    assert validate_checkpoint_record({**valid_rec, "seed": True}) == (False, "invalid_seed_type")
    assert validate_checkpoint_record({k: v for k, v in valid_rec.items() if k != "arch_id"})[0] is False

    jsonl = tmp_path / "ckpt.jsonl"
    jsonl.write_text(
        "\n".join(
            [
                json.dumps(valid_rec),
                json.dumps({**valid_rec, "git_commit_sha": "stale_sha"}),
                json.dumps({**valid_rec, "config_sha256": "stale_cfg"}),
                "{corrupt_json",
            ]
        ),
        encoding="utf-8",
    )
    loaded, stale_cnt = filter_valid_checkpoints(jsonl, expected_git_commit_sha="git123", expected_config_sha256="cfg456")
    assert len(loaded) == 1 and prov.key_tuple() in loaded
    assert stale_cnt == 3


# ---------------------------------------------------------------------------
# 4. BUG-057..059 Forensic Audits & TF Uncertainty Analytical Checks
# ---------------------------------------------------------------------------


def test_bug_057_058_059_and_legacy_defect_audits() -> None:
    b57 = audit_bug_057_kio_latency_confounding()
    assert b57["status"] == "PASS" and b57["reproduced"] is True
    kios = [r["k_io_samples"] for r in b57["sweep"]]
    assert kios == [1, 2, 4, 8, 16]
    assert b57["dl_k1_db"] > b57["dl_k4_db"] > b57["dl_k16_db"]

    b58 = audit_bug_058_unphysical_iid_mixing()
    assert b58["status"] == "PASS" and b58["reproduced"] is True
    # Independent analytical sinc(k*d) check at d=0.08m, f=150Hz, c0=343m/s
    kd = 2.0 * math.pi * 150.0 * 0.08 / 343.0
    exact_sinc = math.sin(kd) / kd
    assert abs(b58["expected_diffuse_sinc_kr"] - exact_sinc) < 1e-3
    assert abs(b58["bug058_iid_adjacent_corr"]) < 0.15
    assert b58["physical_3d_adjacent_corr"] > 0.95

    b59 = audit_bug_059_matched_mc_mismatch()
    assert b59["status"] == "PASS" and b59["reproduced"] is True
    assert b59["a0_m61_mc_n_rooms"] >= 100
    assert b59["a6_m62_n_rooms"] == 11
    assert b59["a6_evaluated_on_mc_108"] is False

    legacy = audit_legacy_phase_e_defects()
    assert legacy["status"] == "PASS"
    assert legacy["phase_f_freeze_verifier_caught_tampered"] is True
    assert legacy["phase_f_split_guard_blocked_relative_path"] is True


def test_tf_uncertainty_analytical_formulas_and_ism_budget() -> None:
    # Exact free-field 2*pi*f*dr/c0 [rad -> deg] for dr=0.015m, c0=343m/s
    c0 = 343.0
    dr = 0.015
    p300_exact = math.degrees(2.0 * math.pi * 300.0 * dr / c0)
    p400_exact = math.degrees(2.0 * math.pi * 400.0 * dr / c0)
    p1000_exact = math.degrees(2.0 * math.pi * 1000.0 * dr / c0)

    assert abs(free_field_plane_wave_phase_deg(300.0, dr, c0) - p300_exact) < 1e-12
    assert abs(free_field_plane_wave_phase_deg(400.0, dr, c0) - p400_exact) < 1e-12
    assert round(p300_exact, 2) == 4.72
    assert round(p400_exact, 2) == 6.30
    assert round(p1000_exact, 2) == 15.74

    # Spatial aliasing Nyquist f_Nyq = c0 / (2 * d)
    assert abs(spatial_aliasing_nyquist_hz(0.70, c0) - (c0 / 1.40)) < 1e-12
    assert round(spatial_aliasing_nyquist_hz(0.70, c0), 1) == 245.0

    # Clock offset 0.25 samples @ 4000 Hz -> 9.00 deg @ 400 Hz
    assert abs(clock_offset_phase_deg(400.0, 0.25, 4000) - 9.0) < 1e-12

    summary = analyze_tf_positioning_uncertainty(max_order=3, n_points_per_room=8)
    assert summary["free_field_plane_wave_deg"]["at_300hz"] == 4.72
    assert summary["free_field_plane_wave_deg"]["at_400hz"] == 6.30
    assert summary["free_field_plane_wave_deg"]["reaches_45deg_at_300_400hz"] is False
    assert summary["spatial_nyquist_hz"] == 245.0
    r400 = summary["key_frequency_snapshots"]["400hz"]
    assert r400["exceeds_45deg_free_field"] is False
    assert r400["combined_comm_with_rmt_p95_deg"] > r400["free_field_pw_phase_deg"]


# ---------------------------------------------------------------------------
# 5. Mathematical Invariants, M0 Matrix Artifacts, & Path Portability
# ---------------------------------------------------------------------------


def test_f0_mathematical_invariants_and_gate_thresholds() -> None:
    gates_cfg = load_yaml_config("configs/benchmarks/phase_f_gates.yaml")
    thresh = gates_cfg["f0_integrity_thresholds"]

    c_fft = _check_fft_and_parseval()
    assert c_fft["status"] == "PASS"
    assert c_fft["single_tone_max_rel_err"] <= thresh["parseval_single_tone_max_rel_err"]
    assert c_fft["broadband_max_rel_err"] <= thresh["parseval_broadband_max_rel_err"]

    c_conv = _check_linear_vs_circular_convolution()
    assert c_conv["status"] == "PASS"
    assert c_conv["linear_mimo_rel_rms_err"] <= thresh["linear_conv_max_rel_rms_err"]
    assert c_conv["linear_1d_rel_rms_err"] <= thresh["linear_conv_max_rel_rms_err"]
    assert c_conv["circular_wraparound_err"] > 0.05

    c_fd = _check_causal_fractional_delay()
    assert c_fd["status"] == "PASS"
    assert c_fd["onset_err_samples"] <= thresh["causal_delay_max_onset_err_samples"]
    assert c_fd["pre_echo_energy"] <= 1e-12


def test_f0_deliverables_and_zero_hardcoded_windows_paths() -> None:
    f0_dir = REPO_ROOT / "results" / "v5.0" / "phase_f" / "f0_integrity"
    matrix = json.loads((f0_dir / "f0_integrity_matrix.json").read_text(encoding="utf-8"))
    verdict = json.loads((f0_dir / "f0_integrity_verdict.json").read_text(encoding="utf-8"))
    dag = json.loads((f0_dir / "f0_dependency_graph.json").read_text(encoding="utf-8"))

    assert verdict["f0_verdict"] == "F0_INTEGRITY_GATE_PASS"
    assert verdict["permitted_conclusion"] == "GO"
    assert verdict["checks_passed"] == 12 and verdict["checks_total"] == 12
    assert verdict["ya01_ya06_untouched"] is True
    assert verdict["pf_final_and_reserve_sealed"] is True
    assert all(c["status"] == "PASS" for c in matrix["checks"].values())

    nodes_by_id = {n["node_id"]: n for n in dag["nodes"]}
    assert nodes_by_id["F0_HARD_INTEGRITY_GATE"]["effective_status"] == "PASS"
    assert nodes_by_id["M1_EXP01_DECOMPOSITION"]["effective_status"] == "NOT_TESTED"
    assert nodes_by_id["PRO3_ACTIVE_ONLY_BENCHMARK"]["effective_status"] == "NOT_VERIFIED"
    assert nodes_by_id["TRACK_A_M7_READINESS"]["effective_status"] == "FAIL"

    # Zero hardcoded Windows drive/user path literals in src/phase_f/**/*.py
    phase_f_files = list((REPO_ROOT / "src" / "phase_f").rglob("*.py"))
    assert len(phase_f_files) >= 6
    forbidden = ("E:\\", "E:/", "C:\\Users\\", "C:/Users/")
    for fp in phase_f_files:
        txt = fp.read_text(encoding="utf-8")
        for pat in forbidden:
            assert pat not in txt, f"Hardcoded path literal {pat!r} found in {fp}"
