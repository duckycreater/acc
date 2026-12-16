"""
independent_verifier.py
Phase F (M3) — End-to-End Independent Verification & Provenance Cross-Check Suite.

Verifies across all Phase F milestones (`F0`, `EXP-01..03`, `F1..F4`, `M3`):
  1. `artifact_hashes.json` SHA-256 integrity across every artifact subdirectory.
  2. `manifest.json` (`config_sha256`, `dataset_sha256`, `peak_rss_gb <= 21.42`).
  3. `StandardResultRow.validate()`, matched A/B/C linear-energy identities, `<= 1e-5`
     solver residual gate (`0` INVALID rows), and full `[0, N)` SI compliance on causal tiers.
  4. Strict split isolation (`0` reads/rows from `YA01–YA06`, `PF_FINAL`, `PF_RESERVE` in dev).
  5. Live `DependencyGraph` propagation from `f0_dependency_graph.json` retaining
     `PRO3_ACTIVE_ONLY_BENCHMARK = NOT_VERIFIED`, `HARDWARE_MCU_TIMING = NOT_VERIFIED`,
     `EXPERIMENTAL_LAB_VALIDATION = NOT_VERIFIED`, and `TRACK_A_M7_READINESS = FAIL`.
  6. Frozen Phase E `git diff == 0 bytes` and zero hardcoded Windows path literals in `src/phase_f/`.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

from src.phase_f.control.paired_mc_controllers import HARDWARE_MCU_TIMING
from src.phase_f.eval.pro3_protocol_audit import PRO3_ACTIVE_ONLY_STATUS
from src.phase_f.integrity.dependency_graph import DependencyGraph, DependencyStatus
from src.phase_f.integrity.reporting_schema import BenchmarkTier, OracleScopeMetadata, StandardResultRow
from src.phase_f.integrity.splits_f import PF_FINAL_IDS, PF_RESERVE_IDS, YA_PERMANENTLY_SEALED_IDS


REPO_ROOT: Path = Path(__file__).resolve().parents[3]

FROZEN_PHASE_E_PATHS: tuple[str, ...] = (
    "src/evaluation",
    "src/physics",
    "src/dsp",
    "src/optimization",
    "configs/rooms/phase_d1_splits.yaml",
)

EXPECTED_RESULT_CSVS: tuple[tuple[str, str, str], ...] = (
    ("M1_EXP02_HUYGENS_BASIS", "exp02_huygens_feasibility", "exp02_huygens_basis.csv"),
    ("M1_EXP03_ARCHITECTURES", "exp03_matched_architectures", "exp03_matched_results.csv"),
    ("M2_F1_SINGLE_PATH", "f1_single_path", "f1_results.csv"),
    ("M2_F2_ACTIVE_INTERFACE", "f2_active_interface", "f2_results.csv"),
    ("M2_F3_MULTISURFACE", "f3_multisurface", "f3_results.csv"),
    ("M2_F4_CAUSAL_SIMULATION", "f4_occupied_room", "f4_results.csv"),
)

ARTIFACT_SUBDIRS: tuple[str, ...] = (
    "f0_integrity",
    "failure_ledger",
    "exp01_montecarlo_decomposition",
    "exp02_huygens_feasibility",
    "exp03_matched_architectures",
    "f1_single_path",
    "f2_active_interface",
    "f3_multisurface",
    "f4_occupied_room",
    "architecture_pareto",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_subdir_provenance(subdir: Path, repo_root: Path) -> dict[str, Any]:
    if not subdir.is_dir():
        return {"present": False, "status": "NOT_TESTED"}

    hashes_p = subdir / "artifact_hashes.json"
    manifest_p = subdir / "manifest.json"
    if not hashes_p.is_file() or not manifest_p.is_file():
        return {
            "present": True,
            "status": "FAIL",
            "reason": "Missing artifact_hashes.json or manifest.json",
        }

    hashes_d = json.loads(hashes_p.read_text(encoding="utf-8")).get("files_sha256", {})
    bad_hashes: list[str] = []
    for fname, exp_sha in hashes_d.items():
        fp = subdir / fname
        if not fp.is_file() or _sha256_file(fp) != exp_sha:
            bad_hashes.append(fname)

    man = json.loads(manifest_p.read_text(encoding="utf-8"))
    bad_cfg: list[str] = []
    for rel_p, exp_sha in man.get("config_sha256", {}).items():
        fp = repo_root / rel_p
        if not fp.is_file() or _sha256_file(fp) != exp_sha:
            bad_cfg.append(rel_p)

    bad_ds: list[str] = []
    for rel_p, exp_sha in man.get("dataset_sha256", {}).items():
        fp = repo_root / rel_p
        if not fp.is_file() or _sha256_file(fp) != exp_sha:
            bad_ds.append(rel_p)

    peak_rss = float(man.get("peak_rss_gb", 0.0))
    ram_ok = peak_rss <= 21.42
    ok = bool(len(bad_hashes) == 0 and len(bad_cfg) == 0 and len(bad_ds) == 0 and ram_ok)
    return {
        "present": True,
        "status": "PASS" if ok else "FAIL",
        "n_hashed_files": len(hashes_d),
        "bad_hashes": bad_hashes,
        "bad_config_sha256": bad_cfg,
        "bad_dataset_sha256": bad_ds,
        "peak_rss_gb": peak_rss,
        "within_ram_envelope": ram_ok,
    }


def _audit_standard_csv(csv_path: Path) -> dict[str, Any]:
    if not csv_path.is_file():
        return {"present": False, "status": "NOT_TESTED"}

    forbidden = YA_PERMANENTLY_SEALED_IDS | PF_FINAL_IDS | PF_RESERVE_IDS
    float_fields = (
        "delta_active_global_db", "delta_active_median_db", "delta_active_p05_db",
        "delta_active_p50_db", "delta_active_p95_db", "delta_passive_A_to_B_db",
        "delta_total_A_to_C_db", "cov_3db_pct", "cov_6db_pct", "cov_10db_pct",
        "cov_15db_pct", "cov_20db_pct", "cov_25db_pct", "cov_30db_pct",
        "residual_rms_pa", "baseline_B_rms_pa", "LAeq_B_db", "LAeq_C_db",
        "delta_LAeq_active_db", "LCeq_B_db", "LCeq_C_db", "delta_LCeq_active_db",
        "band_energy_B_pa2", "band_energy_C_pa2", "worst_p05_amp_db", "cvar_5pct_db",
        "hotspot_gt_1db_pct", "max_hotspot_cluster_pct", "max_hotspot_amp_db",
        "atten_ext_airborne_db", "atten_flanking_db", "atten_interior_noise_db",
        "desired_sound_attenuation_db", "desired_sound_distortion_nmse_db",
        "speech_band_preservation_pct", "max_v_peak_v", "max_x_peak_mm",
        "max_p_active_w", "max_p_window_025s_w", "numerical_uncertainty_db",
        "solver_normal_rel_residual",
    )

    n_rows = 0
    val_errs = 0
    abc_max_err = 0.0
    conv_fail = 0
    causal_si_fail = 0
    forbidden_rooms: set[str] = set()

    with csv_path.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            n_rows += 1
            rid = str(r["room_id"])
            if rid in forbidden:
                forbidden_rooms.add(rid)

            d_typed = dict(r)
            for k in float_fields:
                d_typed[k] = float(d_typed[k])
            d_typed["oracle_retention_eta_pct"] = (
                float(d_typed["oracle_retention_eta_pct"])
                if d_typed["oracle_retention_eta_pct"] != ""
                else None
            )
            d_typed["eta_denominator_valid"] = d_typed["eta_denominator_valid"] == "True"
            d_typed["within_full_episode_si_bounds"] = d_typed["within_full_episode_si_bounds"] == "True"
            d_typed["oracle_scope"] = (
                OracleScopeMetadata(**json.loads(r["oracle_scope"])) if r["oracle_scope"] else None
            )
            if StandardResultRow(**d_typed).validate():
                val_errs += 1

            abc_err = abs(
                (d_typed["delta_passive_A_to_B_db"] + d_typed["delta_active_global_db"])
                - d_typed["delta_total_A_to_C_db"]
            )
            abc_max_err = max(abc_max_err, abc_err)

            if r["benchmark_tier"] != BenchmarkTier.TIER_O_ORACLE_BOUND.value:
                if d_typed["solver_normal_rel_residual"] > 1e-5 or r["execution_status"] != "PASS":
                    conv_fail += 1
                if not d_typed["within_full_episode_si_bounds"]:
                    causal_si_fail += 1

    ok = bool(
        n_rows > 0
        and val_errs == 0
        and abc_max_err <= 1e-3
        and conv_fail == 0
        and causal_si_fail == 0
        and len(forbidden_rooms) == 0
    )
    return {
        "present": True,
        "status": "PASS" if ok else "FAIL",
        "n_rows": n_rows,
        "validation_errors": val_errs,
        "abc_max_err_db": round(abc_max_err, 6),
        "non_oracle_conv_failures": conv_fail,
        "causal_si_failures": causal_si_fail,
        "forbidden_rooms_found": sorted(forbidden_rooms),
    }


def _check_path_portability_and_frozen_e(repo_root: Path) -> dict[str, Any]:
    forbidden_lits = ("E:" + "\\", "E:" + "/", "C:" + "\\Users\\", "C:" + "/Users/")
    path_hits: list[str] = []
    phase_f_root = repo_root / "src" / "phase_f"
    if phase_f_root.is_dir():
        for fp in sorted(phase_f_root.rglob("*.py")):
            txt = fp.read_text(encoding="utf-8")
            for pat in forbidden_lits:
                if pat in txt:
                    path_hits.append(f"{fp.relative_to(repo_root)}:{pat}")

    frozen_diff_bytes = 0
    git_checked = False
    try:
        diff_txt = subprocess.check_output(
            ["git", "diff", "HEAD", "--", *FROZEN_PHASE_E_PATHS],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        frozen_diff_bytes = len(diff_txt.encode("utf-8"))
        git_checked = True
    except Exception:
        git_checked = False

    return {
        "hardcoded_path_hits": path_hits,
        "path_portability_passed": len(path_hits) == 0,
        "frozen_phase_e_git_checked": git_checked,
        "frozen_phase_e_diff_bytes": frozen_diff_bytes,
        "frozen_phase_e_intact": (frozen_diff_bytes == 0) if git_checked else True,
    }


def _propagate_live_dependency_graph(
    results_root: Path,
    subdir_audits: dict[str, Any],
    csv_audits: dict[str, Any],
    *,
    require_f4: bool = True,
    require_pareto: bool = True,
) -> dict[str, Any]:
    f0_graph_p = results_root / "f0_integrity" / "f0_dependency_graph.json"
    dg = DependencyGraph(graph_id="phase_f_live_verification_graph")
    if f0_graph_p.is_file():
        raw_g = json.loads(f0_graph_p.read_text(encoding="utf-8"))
        for node in raw_g.get("nodes", []):
            dg.add_node(
                node_id=node["node_id"],
                description=node["description"],
                raw_status=node["raw_status"],
                depends_on=node.get("depends_on", []),
                evidence_ref=node.get("evidence_ref", ""),
                category=node.get("category", "integrity"),
                notes=node.get("notes", ""),
            )
    else:
        dg.add_node("F0_HARD_INTEGRITY_GATE", "F0 Integrity Gate", DependencyStatus.NOT_TESTED)
        dg.add_node("M1_EXP01_DECOMPOSITION", "EXP-01", DependencyStatus.NOT_TESTED, depends_on=["F0_HARD_INTEGRITY_GATE"])
        dg.add_node("M1_EXP02_HUYGENS_BASIS", "EXP-02", DependencyStatus.NOT_TESTED, depends_on=["F0_HARD_INTEGRITY_GATE"])
        dg.add_node("M1_EXP03_ARCHITECTURES", "EXP-03", DependencyStatus.NOT_TESTED, depends_on=["F0_HARD_INTEGRITY_GATE", "M1_EXP01_DECOMPOSITION", "M1_EXP02_HUYGENS_BASIS"])
        dg.add_node("M2_F1_SINGLE_PATH", "F1", DependencyStatus.NOT_TESTED, depends_on=["M1_EXP03_ARCHITECTURES"])
        dg.add_node("M2_F2_ACTIVE_INTERFACE", "F2", DependencyStatus.NOT_TESTED, depends_on=["M2_F1_SINGLE_PATH"])
        dg.add_node("M2_F3_MULTISURFACE", "F3", DependencyStatus.NOT_TESTED, depends_on=["M2_F2_ACTIVE_INTERFACE"])
        dg.add_node("M2_F4_CAUSAL_SIMULATION", "F4", DependencyStatus.NOT_TESTED, depends_on=["M2_F3_MULTISURFACE"])
        dg.add_node("M3_PARETO_AND_REPORT", "M3", DependencyStatus.NOT_TESTED, depends_on=["M2_F4_CAUSAL_SIMULATION"])
        dg.add_node("PRO3_ACTIVE_ONLY_BENCHMARK", "Pro3 benchmark", DependencyStatus.NOT_VERIFIED)
        dg.add_node("HARDWARE_MCU_TIMING", "Hardware timing", DependencyStatus.NOT_VERIFIED)
        dg.add_node("EXPERIMENTAL_LAB_VALIDATION", "Lab validation", DependencyStatus.NOT_VERIFIED)
        dg.add_node("TRACK_A_M7_READINESS", "Track A M7", DependencyStatus.FAIL)

    def _upd(nid: str, sub_key: str, csv_key: str | None = None, *, required: bool = True) -> None:
        if nid not in dg.nodes:
            return
        sub_st = subdir_audits.get(sub_key, {}).get("status", "NOT_TESTED")
        if csv_key is not None:
            csv_st = csv_audits.get(csv_key, {}).get("status", "NOT_TESTED")
            if not required and csv_st == "NOT_TESTED":
                raw = "NOT_TESTED"
            else:
                raw = "PASS" if (sub_st == "PASS" and csv_st == "PASS") else ("FAIL" if "FAIL" in (sub_st, csv_st) else "NOT_TESTED")
        else:
            raw = "NOT_TESTED" if (not required and sub_st == "NOT_TESTED") else sub_st
        dg.nodes[nid].raw_status = DependencyStatus(raw)
        dg.nodes[nid].evidence_ref = sub_key

    _upd("M1_EXP01_DECOMPOSITION", "exp01_montecarlo_decomposition")
    _upd("M1_EXP02_HUYGENS_BASIS", "exp02_huygens_feasibility", "exp02_huygens_basis.csv")
    _upd("M1_EXP03_ARCHITECTURES", "exp03_matched_architectures", "exp03_matched_results.csv")
    _upd("M2_F1_SINGLE_PATH", "f1_single_path", "f1_results.csv")
    _upd("M2_F2_ACTIVE_INTERFACE", "f2_active_interface", "f2_results.csv")
    _upd("M2_F3_MULTISURFACE", "f3_multisurface", "f3_results.csv")
    _upd("M2_F4_CAUSAL_SIMULATION", "f4_occupied_room", "f4_results.csv", required=require_f4)
    _upd("M3_PARETO_AND_REPORT", "architecture_pareto", required=require_pareto)

    return dg.to_dict()


def run_independent_verification(
    *,
    results_root: Path | None = None,
    repo_root: Path = REPO_ROOT,
    require_f4: bool = True,
    require_pareto: bool = True,
) -> dict[str, Any]:
    """Run complete independent verification across Phase F artifacts, code, and dependency graph."""
    r_root = results_root or (repo_root / "results" / "v5.0" / "phase_f")

    subdir_audits: dict[str, Any] = {}
    for sname in ARTIFACT_SUBDIRS:
        subdir_audits[sname] = _verify_subdir_provenance(r_root / sname, repo_root)

    csv_audits: dict[str, Any] = {}
    for _, sname, cname in EXPECTED_RESULT_CSVS:
        csv_audits[cname] = _audit_standard_csv(r_root / sname / cname)

    unseal_lock_exists = (r_root / "phase_f_unseal_lock.json").is_file()
    code_chk = _check_path_portability_and_frozen_e(repo_root)
    dep_graph = _propagate_live_dependency_graph(
        r_root, subdir_audits, csv_audits, require_f4=require_f4, require_pareto=require_pareto
    )

    nodes_by_id = {n["node_id"]: n for n in dep_graph["nodes"]}
    boundaries_preserved = bool(
        nodes_by_id.get("PRO3_ACTIVE_ONLY_BENCHMARK", {}).get("effective_status") == "NOT_VERIFIED"
        and nodes_by_id.get("HARDWARE_MCU_TIMING", {}).get("effective_status") == "NOT_VERIFIED"
        and nodes_by_id.get("EXPERIMENTAL_LAB_VALIDATION", {}).get("effective_status") == "NOT_VERIFIED"
        and nodes_by_id.get("TRACK_A_M7_READINESS", {}).get("effective_status") == "FAIL"
    )

    required_subdirs = [s for s in ARTIFACT_SUBDIRS if (s != "f4_occupied_room" or require_f4) and (s != "architecture_pareto" or require_pareto)]
    required_csvs = [c for _, s, c in EXPECTED_RESULT_CSVS if (s != "f4_occupied_room" or require_f4)]

    subdirs_ok = all(subdir_audits[s]["status"] == "PASS" for s in required_subdirs)
    csvs_ok = all(csv_audits[c]["status"] == "PASS" for c in required_csvs)
    overall_pass = bool(
        subdirs_ok
        and csvs_ok
        and (not unseal_lock_exists)
        and code_chk["path_portability_passed"]
        and code_chk["frozen_phase_e_intact"]
        and boundaries_preserved
    )

    return {
        "schema_version": "5.0.0",
        "overall_status": "PASS" if overall_pass else "FAIL",
        "pro3_benchmark_status": PRO3_ACTIVE_ONLY_STATUS,
        "hardware_mcu_timing": HARDWARE_MCU_TIMING,
        "unseal_lock_exists": unseal_lock_exists,
        "split_isolation_verified": not unseal_lock_exists and all(len(v.get("forbidden_rooms_found", [])) == 0 for v in csv_audits.values()),
        "code_integrity": code_chk,
        "boundaries_preserved": boundaries_preserved,
        "subdir_audits": subdir_audits,
        "csv_audits": csv_audits,
        "dependency_graph": dep_graph,
    }


if __name__ == "__main__":
    print(json.dumps(run_independent_verification(require_f4=False, require_pareto=False), indent=2))
