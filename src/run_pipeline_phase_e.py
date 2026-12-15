"""
run_pipeline_phase_e.py
Phase E Master Research Runner (`research/acoustic-v43-phase-e`).

Phase E0 (`--e0-smoke` / `--e0`): Hard Integrity Gate (`BUG-049` through `BUG-056`)
  - Calls `configure_e_drive_env(force=True, create_dirs=True)` at module top BEFORE
    any scientific imports (`matplotlib`, `numba`, `torch`, `skfem`).
  - Acquires a shared Track B compute slot via `acquire_compute_slot`.
  - Enforces `SplitAccessGuard` (`Y01-Y12`, `YA01-YA06`, `FINAL_TEST`, `RESERVE` strictly blocked).
  - Audits `BUG-049..056` on DEV/VAL rooms (`R01`, `R03`, `R07` from `benchmark_10_rooms.yaml`)
    and writes artifacts strictly to `results/v4.2/phase_e/e0/`.
  - Issues `"performance_verdict": "NOT_ISSUED_E0_INTEGRITY_ONLY"` (no performance claims in E0).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Enforce Drive E: caches, tempdirs, and single-thread BLAS/OMP BEFORE scientific imports
_REPO_ROOT_BOOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT_BOOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_BOOT))

from src.utils.env_setup import configure_e_drive_env, verify_e_drive_env  # noqa: E402

configure_e_drive_env(force=True, create_dirs=True)

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from src.dsp.commissioning_e import (  # noqa: E402
    assert_no_truth_rir_leak,
    reconstruct_train_d_ctrl_hat,
    run_arch_commissioning_e,
)
from src.dsp.scheduler_e import run_discrete_event_scheduler_e  # noqa: E402
from src.dsp.streaming_field_e import (  # noqa: E402
    FieldStreamingPlantE,
    design_controllers_e,
)
from src.evaluation.contract_d1 import (  # noqa: E402
    EvaluatorD1,
    verify_frozen_baseline_hashes,
)
from src.evaluation.gates import (  # noqa: E402
    compute_overall_verdict,
    evaluate_tri_state_gate,
)
from src.evaluation.reproducibility import load_yaml_config, save_json  # noqa: E402
from src.evaluation.split_audit import (  # noqa: E402
    SplitAccessGuard,
    SplitIsolationError,
    compute_full_freeze_manifest,
    evaluate_i3_reserve_isolation,
)
from src.optimization.causal_bounds_e import (  # noqa: E402
    build_coupled_scene_e,
    run_matched_causal_ladder_e,
)
from src.optimization.field_solver_d1 import (  # noqa: E402
    SolverConvergenceError,
    fit_causal_field_fir_d1,
)
from src.dsp.virtual_sensing_spe_m5 import generate_physical_monitor_mics  # noqa: E402
from src.optimization.spatial_grids import build_spatial_point_sets  # noqa: E402
from src.physics.interface_contract_e import (  # noqa: E402
    InterfaceOperatorContract,
    cross_verify_interface_contracts_e,
)
from src.physics.interface_models_d1.arch_bundle_e import (  # noqa: E402
    SUPPORTED_ARCH_IDS,
    build_arch_plant_bundle_e,
)
from src.physics.modal_solver import RoomSpec  # noqa: E402
from src.run_pipeline_phase_d1 import _build_arch_actuators  # noqa: E402
from src.utils.resource_scheduler import acquire_compute_slot  # noqa: E402


REPO_ROOT: Path = _REPO_ROOT_BOOT


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            clean = {
                k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                for k, v in row.items()
            }
            writer.writerow(clean)


def _load_dev_val_room_from_b10(
    b10_rooms: dict[str, Any],
    room_id: str,
    guard: SplitAccessGuard,
) -> dict[str, Any]:
    """Load an authorized DEV/VAL room (`R01..R10`) from `benchmark_10_rooms.yaml`."""
    guard.assert_room_authorized(room_id)
    entry = b10_rooms[room_id]
    dims = tuple(float(x) for x in entry["dimensions_m"])
    if "primary_aperture_m" in entry:
        ap = tuple(float(x) for x in entry["primary_aperture_m"])
    else:
        rel = entry["primary_aperture_rel"]
        ap = (0.05, float(rel[1]) * dims[1], float(rel[2]) * dims[2])
    room = RoomSpec(
        room_id=room_id,
        name=str(entry["name"]),
        dimensions_m=dims,
        rt60_s=float(entry["rt60_s"]),
        primary_aperture_m=ap,
    )
    return {
        "room": room,
        "aperture_size_m": (min(1.40, 0.42 * dims[1]), min(1.85, 0.65 * dims[2])),
        "flanking_tl_db": 32.0,
        "gap_area_ratio": 0.004,
    }


def _standard_grids_e(room: RoomSpec, dense_eval: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grids = build_spatial_point_sets(room, {
        "wall_margin_m": 0.35,
        "control_grid_xy": [4, 3],
        "control_heights_m": [1.05, 1.45],
        "validation_grid_xy": [10, 10],
        "validation_heights_m": [0.90, 1.20, 1.55],
    })
    mons = generate_physical_monitor_mics(room, n_mics=8)
    ev = grids.validation_coords if dense_eval else grids.validation_coords[::5]
    return grids.control_coords, ev, mons


def _run_negative_split_isolation_self_test() -> dict[str, Any]:
    """Verify programmatic SplitAccessGuard blocks sealed/unauthorized splits in `development` mode."""
    blocked_ids: dict[str, bool] = {}
    with SplitAccessGuard(integrity_mode="development") as test_guard:
        for bad_id in ("Y01", "YA01", "FINAL_TEST", "RESERVE", "X01", "XA01"):
            try:
                test_guard.assert_room_authorized(bad_id)
                blocked_ids[bad_id] = False
            except SplitIsolationError:
                blocked_ids[bad_id] = True

        direct_yaml_blocked = False
        try:
            load_yaml_config("configs/rooms/phase_d1_splits.yaml")
        except SplitIsolationError:
            direct_yaml_blocked = True

        splits_dev = test_guard.load_authorized_splits("configs/rooms/phase_d1_splits.yaml")
        only_dev_val = set(splits_dev.keys()) >= {"dev", "val"} and not (
            {"final_d1", "final_track_a", "reserve_unopened_d1", "reserve_unopened_track_a"} & set(splits_dev.keys())
        )
        disjoint_ok = bool(splits_dev.get("disjointness_verified", False))

    passed = bool(
        all(blocked_ids.values())
        and direct_yaml_blocked
        and only_dev_val
        and disjoint_ok
    )
    return {
        "blocked_ids": blocked_ids,
        "direct_splits_yaml_blocked": direct_yaml_blocked,
        "authorized_only_dev_val_returned": only_dev_val,
        "disjointness_verified": disjoint_ok,
        "passed": passed,
    }


def _audit_arch_plants(
    room_entry: dict[str, Any],
    max_order: int = 4,
) -> dict[str, Any]:
    """Audit BUG-049 & BUG-050 across all 7 families + unknown/G rejection."""
    room: RoomSpec = room_entry["room"]
    ap_size = room_entry["aperture_size_m"]
    ctrl_c, eval_c, mon_c = _standard_grids_e(room, dense_eval=False)

    family_rows: dict[str, Any] = {}
    for arch_id in SUPPORTED_ARCH_IDS:
        bundle = build_arch_plant_bundle_e(
            room=room,
            arch_id=arch_id,
            ctrl_coords=ctrl_c,
            eval_coords=eval_c,
            mon_coords=mon_c,
            aperture_size_m=ap_size,
            n_channels=16,
            max_order=max_order,
        )
        e_orig = float(np.mean(np.abs(bundle.H_orig_A_eval_f) ** 2))
        e_off = float(np.mean(np.abs(bundle.H_off_B_eval_f) ** 2))
        passive_diff_db = round(float(10.0 * np.log10(max(e_off, 1e-30) / max(e_orig, 1e-30))), 5)
        f_mid = (bundle.freqs_rir >= 250.0) & (bundle.freqs_rir <= 1000.0)
        e_orig_mid = float(np.mean(np.abs(bundle.H_orig_A_eval_f[:, :, f_mid]) ** 2))
        e_off_mid = float(np.mean(np.abs(bundle.H_off_B_eval_f[:, :, f_mid]) ** 2))
        passive_mid_diff_db = round(float(10.0 * np.log10(max(e_off_mid, 1e-30) / max(e_orig_mid, 1e-30))), 4)
        drivers = sorted({s.driver_id for s in bundle.channel_specs})
        headrooms = sorted({round(s.headroom_scale, 4) for s in bundle.channel_specs})
        family_rows[arch_id] = {
            "variant": bundle.variant,
            "n_channels": bundle.n_channels,
            "frame_only_aperture": bundle.frame_only_aperture,
            "drivers": drivers,
            "headroom_scales": headrooms,
            "v_lim_min_v": round(float(np.min(bundle.v_lim_pk_bf)), 4),
            "v_lim_max_v": round(float(np.max(bundle.v_lim_pk_bf)), 4),
            "c_mut_blocks": len(bundle._c_mut_inv_blocks),
            "passive_off_vs_orig_a_db": passive_diff_db,
            "passive_off_vs_orig_a_250_1000_db": passive_mid_diff_db,
            "si_feasibility_status": bundle.si_feasibility_status,
        }

    # Explicit BUG-050 checks for B_active_impedance
    b_row = family_rows["B_active_impedance"]
    b_ok = bool(
        b_row["drivers"] == ["dayton_nd65_4"]
        and b_row["frame_only_aperture"] is False
        and b_row["headroom_scales"] == [0.85]
        and b_row["v_lim_max_v"] <= 9.36
        and b_row["c_mut_blocks"] >= 1
        and b_row["passive_off_vs_orig_a_db"] < -0.001
        and b_row["passive_off_vs_orig_a_250_1000_db"] < -0.25
    )

    # Explicit heterogeneous F check & C unverified Xmax check
    f_row = family_rows["F_coupled_cavity_impedance_screen"]
    f_ok = bool(set(f_row["drivers"]) == {"dayton_nd65_4", "dayton_nd91_4"} and f_row["headroom_scales"] == [0.85, 1.0])
    c_row = family_rows["C_structural_asac"]
    c_ok = bool(c_row["si_feasibility_status"] == "NOT_VERIFIED_XMAX_MISSING_IN_DATASHEET")

    # Unknown & unimplemented G_hierarchical_local_global must raise ValueError (zero fallback)
    unknown_rejected = {}
    for bad_arch in ("UNKNOWN_ARCH", "G_hierarchical_local_global"):
        bundle_err = False
        d1_err = False
        try:
            build_arch_plant_bundle_e(room, bad_arch, ctrl_c, eval_c, mon_c, ap_size, max_order=2)
        except ValueError:
            bundle_err = True
        try:
            _build_arch_actuators(room, ap_size, bad_arch, n_channels=16)
        except ValueError:
            d1_err = True
        unknown_rejected[bad_arch] = {"bundle_raises": bundle_err, "d1_helper_raises": d1_err}

    d1_explicit_b = _build_arch_actuators(room, ap_size, "B_active_impedance", n_channels=16)
    d1_explicit_a = _build_arch_actuators(room, ap_size, "A_active_boundary", n_channels=16)
    d1_b_matches_a_geom = bool(d1_explicit_b.shape == (16, 3) and np.allclose(d1_explicit_b, d1_explicit_a))

    passed = bool(
        b_ok
        and f_ok
        and c_ok
        and d1_b_matches_a_geom
        and all(v["bundle_raises"] and v["d1_helper_raises"] for v in unknown_rejected.values())
    )
    return {
        "room_id": room.room_id,
        "families": family_rows,
        "b_active_impedance_verified": b_ok,
        "f_heterogeneous_twins_verified": f_ok,
        "c_xmax_not_verified_tagged": c_ok,
        "d1_build_arch_actuators_b_explicit": d1_b_matches_a_geom,
        "unknown_arch_rejection": unknown_rejected,
        "passed": passed,
    }


def _audit_interface_contracts(
    rooms: list[dict[str, Any]],
    max_order: int = 4,
    h_target_m: float = 0.05,
) -> dict[str, Any]:
    """Audit BUG-055 FEM vs FD cross-verification, passivity, reciprocity, sensitivity, and RIR causality."""
    cross_checks: list[dict[str, Any]] = []
    for r_entry in rooms:
        res = cross_verify_interface_contracts_e(
            r_entry["room"], aperture_size_m=r_entry["aperture_size_m"], h_target_m=h_target_m,
        )
        cross_checks.append(res)

    # Couple FEM interface contract into ArchPlantBundle on first room and verify RIR causality
    r0 = rooms[0]
    room0: RoomSpec = r0["room"]
    ap0 = r0["aperture_size_m"]
    ctrl_c, eval_c, mon_c = _standard_grids_e(room0, dense_eval=False)
    iface = InterfaceOperatorContract(room0, aperture_size_m=ap0, solver_backend="skfem_2d_fem", h_target_m=0.08, n_anchors=8)
    bundle_coupled = build_arch_plant_bundle_e(
        room0, "B_active_impedance", ctrl_c, eval_c, mon_c,
        aperture_size_m=ap0, n_channels=16, max_order=max_order, interface_operator=iface,
    )

    # Pre-arrival causality check on h_ext_eval_off_B_rir
    h_ext = bundle_coupled.h_ext_eval_off_B_rir
    dist_ap_eval = np.linalg.norm(eval_c[:, None, :] - bundle_coupled.ap_pts_int[None, :, :], axis=2)
    min_dist = float(np.min(dist_ap_eval))
    t_direct_samples = max(0, int(np.floor((min_dist / 343.0) * bundle_coupled.fs_hz)) - 3)
    pre_energy = float(np.sum(h_ext[:, :, :t_direct_samples] ** 2)) if t_direct_samples > 0 else 0.0
    tot_energy = max(float(np.sum(h_ext ** 2)), 1e-30)
    pre_arrival_ratio = pre_energy / tot_energy
    causality_ok = bool(pre_arrival_ratio <= 1e-6)

    passed = bool(
        all(c["passed"] for c in cross_checks)
        and bundle_coupled.interface_audit is not None
        and bool(bundle_coupled.interface_audit["passivity_verified"])
        and causality_ok
    )
    return {
        "cross_verifications": cross_checks,
        "coupled_bundle_interface_audit": bundle_coupled.interface_audit,
        "pre_arrival_samples_checked": t_direct_samples,
        "pre_arrival_energy_ratio": float(pre_arrival_ratio),
        "rir_causality_passed": causality_ok,
        "passed": passed,
    }


def _audit_solver_and_ladder(
    room_entry: dict[str, Any],
    duration_s: float = 4.0,
    max_order: int = 4,
) -> dict[str, Any]:
    """Audit BUG-051 solver convergence + BUG-052 NOT_TESTED semantics & B0 <= A2 checks."""
    room: RoomSpec = room_entry["room"]
    ap_size = room_entry["aperture_size_m"]
    ctrl_c, eval_c, mon_c = _standard_grids_e(room, dense_eval=False)

    bundle = build_arch_plant_bundle_e(
        room, "B_active_impedance", ctrl_c, eval_c, mon_c,
        aperture_size_m=ap_size, n_channels=16, max_order=max_order,
    )
    scene = build_coupled_scene_e(bundle, duration_s=duration_s, train_frac=0.5, seed=77)
    N_tr = int(scene["N_tr"])

    # 1. Exact solve with dense_qr reference cross-check (L_w=16, B=16, R=8 -> 2048 params <= 2048)
    fit_ref = fit_causal_field_fir_d1(
        scene["x_ref"][:, :N_tr], scene["d_ctrl"][:, :N_tr], scene["g_ctrl_rir"],
        fs_hz=bundle.fs_hz, L_w=16, reg_rel=1e-3, smooth_rel=1e-4,
        objective_mode="balanced_multiband", solver_method="precond_cg",
        tol=1e-6, max_iter=1000, enforce_convergence=True, verify_reference="auto",
    )
    ref_info = fit_ref["solver_info"]

    # 2. Production L_w=64 exact solve
    fit_64 = fit_causal_field_fir_d1(
        scene["x_ref"][:, :N_tr], scene["d_ctrl"][:, :N_tr], scene["g_ctrl_rir"],
        fs_hz=bundle.fs_hz, L_w=64, reg_rel=1e-3, smooth_rel=1e-4,
        objective_mode="balanced_multiband", solver_method="precond_cg",
        tol=1e-6, max_iter=1000, enforce_convergence=True, verify_reference="none",
    )
    s64_info = fit_64["solver_info"]

    # 3. Forced unconverged negative test MUST raise SolverConvergenceError
    forced_rejection = False
    try:
        fit_causal_field_fir_d1(
            scene["x_ref"][:, :N_tr], scene["d_ctrl"][:, :N_tr], scene["g_ctrl_rir"],
            fs_hz=bundle.fs_hz, L_w=64, reg_rel=1e-4, smooth_rel=1e-5,
            objective_mode="balanced_multiband", solver_method="precond_cg",
            tol=1e-8, max_iter=2, enforce_convergence=True,
        )
    except SolverConvergenceError:
        forced_rejection = True

    # 4. Matched causal ladder with strict B0 <= A2 checks (honest reporting, no tol relaxation)
    ladder = run_matched_causal_ladder_e(
        scene, fir_len_taps=64, enforce_convergence=True, enforce_a2_monotonicity=True,
    )

    # 5. BUG-052 NOT_TESTED tri-state gate verification
    g_nt = evaluate_tri_state_gate("TEST_NT", "Unexecuted check", "NOT_TESTED", "none", mandatory=True)
    v_nt = compute_overall_verdict([g_nt], pass_verdict="GO")
    not_tested_ok = bool(g_nt.status == "NOT_TESTED" and v_nt["overall"] == "NOT_TESTED")

    solver_ok = bool(
        ref_info["converged_le_1e5"]
        and ref_info["objective_decreased"]
        and ref_info["reference_check"] is not None
        and ref_info["reference_check"]["passed"]
        and s64_info["converged_le_1e5"]
        and s64_info["objective_decreased"]
        and forced_rejection
        and ladder["b0_solver_converged"]
        and ladder["a2_ncl_solver_converged"]
        and ladder["b1_prefix_invariant_exact"]
    )
    ladder_semantics_ok = bool(
        not_tested_ok
        and ladder["ladder_monotonicity_status"] in ("PASS", "FAIL")
        and ladder["b1_prefix_invariant_exact"]
    )
    return {
        "room_id": room.room_id,
        "arch_id": "B_active_impedance",
        "solver_ref_check_lw16": {
            "final_normal_rel_residual": ref_info["final_normal_rel_residual"],
            "converged_le_1e5": ref_info["converged_le_1e5"],
            "objective_j_init": ref_info["objective_j_init"],
            "objective_j_final": ref_info["objective_j_final"],
            "objective_decreased": ref_info["objective_decreased"],
            "reference_check": ref_info["reference_check"],
        },
        "solver_lw64": {
            "final_normal_rel_residual": s64_info["final_normal_rel_residual"],
            "converged_le_1e5": s64_info["converged_le_1e5"],
            "objective_j_init": s64_info["objective_j_init"],
            "objective_j_final": s64_info["objective_j_final"],
            "objective_decreased": s64_info["objective_decreased"],
            "train_band_atten_db": fit_64["train_band_atten_db"],
        },
        "forced_unconverged_raises_error": forced_rejection,
        "ladder_b0_converged": ladder["b0_solver_converged"],
        "ladder_a2_ncl_converged": ladder["a2_ncl_solver_converged"],
        "ladder_b1_prefix_invariant_exact": ladder["b1_prefix_invariant_exact"],
        "baseline_ladder_monotonicity_status": ladder["ladder_monotonicity_status"],
        "baseline_monotonicity_violations": ladder["monotonicity_violations"],
        "per_band_ladder": ladder["per_band_ladder"],
        "not_tested_gate_semantics_ok": not_tested_ok,
        "e0_3_solver_passed": solver_ok,
        "e0_4_semantics_passed": ladder_semantics_ok,
    }


def _audit_commissioning_and_scheduler(
    rooms: list[dict[str, Any]],
    smoke_mode: bool = True,
) -> dict[str, Any]:
    """Audit BUG-053 commissioning + BUG-054 end-to-end adaptive scheduler."""
    arch_ids = ("A_active_boundary", "B_active_impedance", "F_coupled_cavity_impedance_screen")
    max_order = 4 if smoke_mode else 6
    dur_s = 3.0 if smoke_mode else 6.0
    n_cal = 10 if smoke_mode else 24
    probe_s = 1.2 if smoke_mode else 3.1

    rows: list[dict[str, Any]] = []
    all_comm_ok = True
    all_sched_ok = True
    stress_results: dict[str, Any] = {}

    for r_idx, r_entry in enumerate(rooms):
        room: RoomSpec = r_entry["room"]
        ap_size = r_entry["aperture_size_m"]
        ctrl_c, eval_c, mon_c = _standard_grids_e(room, dense_eval=False)

        for a_idx, arch_id in enumerate(arch_ids):
            bundle = build_arch_plant_bundle_e(
                room, arch_id, ctrl_c, eval_c, mon_c,
                aperture_size_m=ap_size, n_channels=16, max_order=max_order,
            )
            cal_scene = build_coupled_scene_e(bundle, duration_s=dur_s, train_frac=0.5, seed=101 + r_idx * 10 + a_idx)
            eval_scene = build_coupled_scene_e(bundle, duration_s=dur_s, train_frac=0.5, seed=202 + r_idx * 10 + a_idx)

            comm = run_arch_commissioning_e(
                bundle, cal_scene,
                n_cal_points=n_cal, fs_hz=bundle.fs_hz,
                spe_probe_s_per_pt=probe_s,
                seed_tag=f"e0_{room.room_id}_{arch_id}",
            )
            pub = comm["public_model"]
            leak_chk = assert_no_truth_rir_leak(pub, bundle, selected_indices=comm["selected_indices"])

            N_tr = int(eval_scene["N_tr"])
            d_ctrl_hat_tr = reconstruct_train_d_ctrl_hat(comm["rmt_estimator"], eval_scene["d_mon"][:, :N_tr])

            ctrls = design_controllers_e(
                eval_scene["x_ref"][:, :N_tr],
                d_ctrl_hat_tr,
                eval_scene["d_mon"][:, :N_tr],
                pub,
                bundle.channel_specs,
                fs_hz=bundle.fs_hz,
                L_w=48 if smoke_mode else 64,
                L_fb=24 if smoke_mode else 32,
                enforce_convergence=True,
                max_iter=1000,
            )
            solver_conv_all = all(bool(s["converged_le_1e5"]) for s in ctrls["solver_audits"].values())

            q_w = eval_scene["contract_arrays"]["q_weights"]
            ev = EvaluatorD1(eval_c, q_w, eval_scene["d_eval"], room.dimensions_m)
            plant = FieldStreamingPlantE(
                x_ref_prim=eval_scene["x_ref"],
                d_mon_prim=eval_scene["d_mon"],
                d_eval_off_B=eval_scene["d_eval"],
                g_mon_rir=bundle.g_mon_rir,
                g_eval_rir=bundle.g_eval_rir,
                f_ref_rir=bundle.f_ref_rir,
                channel_specs=bundle.channel_specs,
                d_eval_orig_A=eval_scene["d_eval_orig_A"],
                fs_hz=bundle.fs_hz,
                eval_start_sample=N_tr,
            )

            sch_res = run_discrete_event_scheduler_e(
                plant=plant,
                controller=ctrls["fullband_balanced"],
                evaluator=ev,
                channel_specs=bundle.channel_specs,
                update_stride=256,
                bg_deadline_ms=60.0,
                enable_bg_updates=True,
                use_rmt_virtual_target=True,
            )

            comm_ok = bool(
                leak_chk["passed"]
                and np.isfinite(comm["audit"]["rmt_heldout_nmse_30_1000_db"])
                and solver_conv_all
            )
            sched_ok = bool(
                sch_res["bg_jobs_launched"] >= 1
                and sch_res["bg_commits"] >= 1
                and sch_res["bg_rmt_steps"] >= 1
                and sch_res["within_si_bounds"]
                and sch_res["illegal_truth_accesses"] == 0
            )
            all_comm_ok = all_comm_ok and comm_ok
            all_sched_ok = all_sched_ok and sched_ok

            rows.append({
                "room_id": room.room_id,
                "arch_id": arch_id,
                "calibration_mode": pub.calibration_mode,
                "n_cal_points": comm["audit"]["n_cal_points"],
                "probe_v_rms_min": comm["audit"]["probe_v_rms_min"],
                "probe_v_rms_max": comm["audit"]["probe_v_rms_max"],
                "rmt_heldout_nmse_30_1000_db": comm["audit"]["rmt_heldout_nmse_30_1000_db"],
                "roving_spe_modal_db": comm["audit"]["roving_spe_modal_db"],
                "no_truth_leak": leak_chk["passed"],
                "controller_solvers_converged": solver_conv_all,
                "bg_jobs_launched": sch_res["bg_jobs_launched"],
                "bg_commits": sch_res["bg_commits"],
                "bg_rmt_steps": sch_res["bg_rmt_steps"],
                "bg_deadline_misses": sch_res["bg_deadline_misses"],
                "fg_overruns": sch_res["fg_overruns"],
                "within_si_bounds": sch_res["within_si_bounds"],
                "illegal_truth_accesses": sch_res["illegal_truth_accesses"],
                "u_peak_v": sch_res["u_peak_v"],
                "x_peak_mm": sch_res["x_peak_mm"],
                "broadband_active_db": sch_res["metrics"]["broadband"]["delta_LAeq_active_db"],
                "broadband_passive_db": sch_res["metrics"]["broadband"]["delta_LAeq_passive_db"],
            })

            # Run scheduler contention/deadline stress tests once on first room B_active_impedance
            if r_idx == 0 and arch_id == "B_active_impedance":
                # Tight BG deadline miss -> stale_weight_steps > 0
                ev_miss = EvaluatorD1(eval_c, q_w, eval_scene["d_eval"][:, :2048], room.dimensions_m)
                pl_miss = FieldStreamingPlantE(
                    x_ref_prim=eval_scene["x_ref"][:, :2048],
                    d_mon_prim=eval_scene["d_mon"][:, :2048],
                    d_eval_off_B=eval_scene["d_eval"][:, :2048],
                    g_mon_rir=bundle.g_mon_rir,
                    g_eval_rir=bundle.g_eval_rir,
                    f_ref_rir=bundle.f_ref_rir,
                    channel_specs=bundle.channel_specs,
                    d_eval_orig_A=eval_scene["d_eval_orig_A"][:, :2048],
                    fs_hz=bundle.fs_hz,
                    eval_start_sample=1024,
                )
                r_miss = run_discrete_event_scheduler_e(
                    pl_miss, ctrls["fullband_balanced"], ev_miss,
                    channel_specs=bundle.channel_specs,
                    update_stride=128, bg_deadline_ms=0.05, simulate_cpu_load_factor=1.5,
                )

                # BG critical section blocks FG -> fg_overruns > 0, foreground_blocked_measured == True
                ev_blk = EvaluatorD1(eval_c, q_w, eval_scene["d_eval"][:, :2048], room.dimensions_m)
                pl_blk = FieldStreamingPlantE(
                    x_ref_prim=eval_scene["x_ref"][:, :2048],
                    d_mon_prim=eval_scene["d_mon"][:, :2048],
                    d_eval_off_B=eval_scene["d_eval"][:, :2048],
                    g_mon_rir=bundle.g_mon_rir,
                    g_eval_rir=bundle.g_eval_rir,
                    f_ref_rir=bundle.f_ref_rir,
                    channel_specs=bundle.channel_specs,
                    d_eval_orig_A=eval_scene["d_eval_orig_A"][:, :2048],
                    fs_hz=bundle.fs_hz,
                    eval_start_sample=1024,
                )
                r_blk = run_discrete_event_scheduler_e(
                    pl_blk, ctrls["fullband_balanced"], ev_blk,
                    channel_specs=bundle.channel_specs,
                    update_stride=128, bg_deadline_ms=80.0, bg_critical_section_us=450.0,
                )

                stress_results = {
                    "tight_bg_deadline_test": {
                        "bg_deadline_misses": r_miss["bg_deadline_misses"],
                        "stale_weight_steps": r_miss["stale_weight_steps"],
                        "passed": bool(r_miss["bg_deadline_misses"] > 0 and r_miss["stale_weight_steps"] > 0),
                    },
                    "bg_blocks_fg_test": {
                        "fg_overruns": r_blk["fg_overruns"],
                        "fg_blocked_by_bg_events": r_blk["fg_blocked_by_bg_events"],
                        "foreground_blocked_measured": r_blk["foreground_blocked_measured"],
                        "passed": bool(
                            r_blk["fg_overruns"] > 0
                            and r_blk["fg_blocked_by_bg_events"] > 0
                            and r_blk["foreground_blocked_measured"]
                        ),
                    },
                }

    stress_ok = bool(
        stress_results.get("tight_bg_deadline_test", {}).get("passed", False)
        and stress_results.get("bg_blocks_fg_test", {}).get("passed", False)
    )
    return {
        "rows": rows,
        "stress_tests": stress_results,
        "e0_2_commissioning_passed": all_comm_ok,
        "e0_5_scheduler_passed": bool(all_sched_ok and stress_ok),
    }


def run_e0_integrity_suite(
    output_dir: Path,
    smoke_mode: bool = True,
    requested_workers: int = 1,
) -> dict[str, Any]:
    """Execute Phase E0 Hard Integrity Gate (`BUG-049..056`) on DEV/VAL rooms only."""
    t_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    env_chk = verify_e_drive_env(require_e_drive=True, check_writable=True)

    with acquire_compute_slot(
        track="track_b",
        est_ram_gb=1.2,
        priority=2,
        workers=requested_workers,
        per_worker_ram_gb=0.5,
        timeout_s=120.0,
        label=("phase_e_e0_smoke" if smoke_mode else "phase_e_e0_full"),
    ) as slot:
        slot_info = {
            "slot_id": slot.slot_id,
            "track": slot.track,
            "recommended_workers": slot.recommended_workers,
            "throttled_mode": slot.throttled_mode,
        }

        neg_iso = _run_negative_split_isolation_self_test()
        hist_hashes = verify_frozen_baseline_hashes()

        with SplitAccessGuard(
            integrity_mode="development",
            log_path=output_dir / "split_access_audit.json",
        ) as guard:
            b10_rooms = load_yaml_config("configs/rooms/benchmark_10_rooms.yaml")["rooms"]
            selected_ids = ("R01", "R03", "R07")
            rooms = [_load_dev_val_room_from_b10(b10_rooms, rid, guard) for rid in selected_ids]

            arch_audit = _audit_arch_plants(rooms[0], max_order=(4 if smoke_mode else 8))
            iface_audit = _audit_interface_contracts(
                [rooms[1], rooms[2]],
                max_order=(4 if smoke_mode else 8),
                h_target_m=(0.05 if smoke_mode else 0.04),
            )
            solver_audit = _audit_solver_and_ladder(
                rooms[0], duration_s=(4.0 if smoke_mode else 8.0), max_order=(4 if smoke_mode else 8),
            )
            comm_sched_audit = _audit_commissioning_and_scheduler(
                [rooms[0], rooms[2]], smoke_mode=smoke_mode,
            )

            guard_audit = guard.to_audit_dict()
            guard.write_audit_report(output_dir / "split_access_audit.json")

    # Compute freeze/SHA-256 manifest outside SplitAccessGuard context
    freeze_manifest = compute_full_freeze_manifest(
        shortlist_path=None,
        eval_window={
            "mode": "e0_smoke" if smoke_mode else "e0_full",
            "rooms": ["R01", "R03", "R07"],
            "integrity_mode": "development",
        },
        repo_root=REPO_ROOT,
    )
    i3_status = evaluate_i3_reserve_isolation(guard_audit)

    split_and_freeze = {
        "env_e_drive_check": env_chk,
        "compute_slot": slot_info,
        "frozen_historical_baselines": hist_hashes,
        "split_access_audit": guard_audit,
        "i3_status": i3_status,
        "negative_isolation_self_test": neg_iso,
        "freeze_manifest": freeze_manifest,
        "passed": bool(
            env_chk["ok"]
            and hist_hashes["all_frozen_baselines_intact"]
            and i3_status == "PASS"
            and neg_iso["passed"]
        ),
    }

    save_json(split_and_freeze, output_dir / "split_and_freeze_audit.json")
    save_json(arch_audit, output_dir / "arch_plant_audit.json")
    save_json(iface_audit, output_dir / "interface_contract_audit.json")
    save_json(solver_audit, output_dir / "solver_and_ladder_audit.json")
    _write_csv(output_dir / "commissioning_scheduler_smoke.csv", comm_sched_audit["rows"])
    save_json(
        {
            "stress_tests": comm_sched_audit["stress_tests"],
            "e0_2_commissioning_passed": comm_sched_audit["e0_2_commissioning_passed"],
            "e0_5_scheduler_passed": comm_sched_audit["e0_5_scheduler_passed"],
        },
        output_dir / "scheduler_integrity_audit.json",
    )

    gates = [
        evaluate_tri_state_gate(
            "E0_1_ARCH_PLANTS_NO_FALLBACK",
            "BUG-049/050: Architecture-specific physical plants/twins & zero ND91-4 fallback",
            arch_audit["passed"],
            "arch_plant_audit.json",
            mandatory=True,
        ),
        evaluate_tri_state_gate(
            "E0_2_MEASUREMENT_COMMISSIONING",
            "BUG-053: 30-1000 Hz SPE+RMT commissioning with zero truth RIR scaling/d_ctrl leak",
            comm_sched_audit["e0_2_commissioning_passed"],
            "commissioning_scheduler_smoke.csv",
            mandatory=True,
        ),
        evaluate_tri_state_gate(
            "E0_3_SOLVER_CONVERGENCE_LE_1E5",
            "BUG-051: Exact Filtered-X normal residual <= 1e-5, J(W) check, reference check & enforcement",
            solver_audit["e0_3_solver_passed"],
            "solver_and_ladder_audit.json",
            mandatory=True,
        ),
        evaluate_tri_state_gate(
            "E0_4_NOT_TESTED_AND_B0_LE_A2_LADDER",
            "BUG-052: NOT_TESTED tri-state semantics & B0 <= A2 ladder checks enforced honestly",
            solver_audit["e0_4_semantics_passed"],
            "solver_and_ladder_audit.json",
            mandatory=True,
        ),
        evaluate_tri_state_gate(
            "E0_5_ADAPTIVE_SCHEDULER_INTEGRATED",
            "BUG-054: Preemptive heapq scheduler + RMT BG updates + contention + per-channel SI",
            comm_sched_audit["e0_5_scheduler_passed"],
            "scheduler_integrity_audit.json",
            mandatory=True,
        ),
        evaluate_tri_state_gate(
            "E0_6_INTERFACE_CONTRACT_VALIDATED",
            "BUG-055: FEM/FD interface contract cross-verified (<=0.5 dB, passive, reciprocal, causal)",
            iface_audit["passed"],
            "interface_contract_audit.json",
            mandatory=True,
        ),
        evaluate_tri_state_gate(
            "E0_7_SPLIT_ISOLATION_AND_HASHES",
            "BUG-056: Programmatic SplitAccessGuard, historical hashes & full SHA-256 manifest",
            split_and_freeze["passed"],
            "split_and_freeze_audit.json",
            mandatory=True,
        ),
    ]
    verdict = compute_overall_verdict(gates, pass_verdict="E0_INTEGRITY_GATE_PASS")
    verdict.update({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "e0_smoke" if smoke_mode else "e0_full",
        "performance_verdict": "NOT_ISSUED_E0_INTEGRITY_ONLY",
        "pro3_benchmark_status": "PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED",
        "baseline_ladder_monotonicity_status": solver_audit["baseline_ladder_monotonicity_status"],
        "e_drive_env_verified": env_chk["ok"],
        "compute_slot_summary": slot_info,
        "runtime_s": round(time.perf_counter() - t_start, 2),
    })
    save_json(verdict, output_dir / "e0_integrity_verdict.json")

    hashes = {
        p.name: _sha256_file(p)
        for p in sorted(output_dir.iterdir())
        if p.is_file() and p.name != "artifact_hashes.json"
    }
    save_json({"files_sha256": hashes}, output_dir / "artifact_hashes.json")
    return verdict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase E Research Pipeline Runner")
    parser.add_argument("--e0-smoke", action="store_true", help="Run fast Phase E0 Hard Integrity Gate smoke on DEV/VAL")
    parser.add_argument("--e0", action="store_true", help="Run full Phase E0 Hard Integrity Gate on DEV/VAL")
    parser.add_argument("--stage", choices=["e1", "e2", "e3", "e4", "e5", "e6", "e7-freeze", "e7-eval"], default=None, help="Run Phase E1-E7 stage")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke mode for E1-E7")
    parser.add_argument("--output-dir", type=str, default="results/v4.2/phase_e/e0", help="Output directory")
    parser.add_argument("--workers", type=int, default=1, help="Requested worker count (bounded by resource_scheduler)")
    args = parser.parse_args(argv)

    if args.stage is not None:
        base_pe = REPO_ROOT / "results" / "v4.2" / "phase_e"
        if args.stage == "e1":
            from src.optimization.phase_e1_limits import run_e1_limits_and_sweeps
            out = base_pe / ("e1_smoke" if args.smoke else "e1")
            with acquire_compute_slot(track="track_b", est_ram_gb=1.2, priority=2, workers=1, timeout_s=600.0, label="phase_e1"):
                res = run_e1_limits_and_sweeps(out, smoke_mode=bool(args.smoke))
            print(json.dumps({"milestone": "E1", "wall_time_s": res["wall_time_s"], "theorem_ok": res["exact_noncausal_dominates_causal_on_matched_objective"]}, indent=2))
            return 0
        if args.stage == "e2":
            from src.physics.phase_e2_architectures import run_e2_architecture_study
            out = base_pe / ("e2_smoke" if args.smoke else "e2")
            with acquire_compute_slot(track="track_b", est_ram_gb=1.2, priority=2, workers=1, timeout_s=600.0, label="phase_e2"):
                res = run_e2_architecture_study(out, smoke_mode=bool(args.smoke))
            print(json.dumps({"milestone": "E2", "wall_time_s": res["wall_time_s"], "n_families": len(res["families_evaluated"])}, indent=2))
            return 0
        if args.stage == "e3":
            from src.physics.phase_e3_multiphysics import run_e3_multiscale_validation
            out = base_pe / ("e3_smoke" if args.smoke else "e3")
            with acquire_compute_slot(track="track_b", est_ram_gb=1.2, priority=2, workers=1, timeout_s=600.0, label="phase_e3"):
                res = run_e3_multiscale_validation(out, smoke_mode=bool(args.smoke))
            print(json.dumps({"milestone": "E3", "wall_time_s": res["wall_time_s"], "all_passed": res["all_multiscale_checks_passed"]}, indent=2))
            return 0 if res["all_multiscale_checks_passed"] else 1
        if args.stage == "e4":
            from src.optimization.phase_e4_pareto import run_e4_pareto_optimization
            out = base_pe / ("e4_smoke" if args.smoke else "e4")
            with acquire_compute_slot(track="track_b", est_ram_gb=1.5, priority=2, workers=1, timeout_s=600.0, label="phase_e4"):
                res = run_e4_pareto_optimization(out, smoke_mode=bool(args.smoke))
            print(json.dumps({"milestone": "E4", "wall_time_s": res["wall_time_s"], "n_configs": res["n_configs_total"]}, indent=2))
            return 0
        if args.stage == "e5":
            from src.dsp.phase_e5_distributed_control import run_e5_distributed_control_benchmark
            out = base_pe / ("e5_smoke" if args.smoke else "e5")
            with acquire_compute_slot(track="track_b", est_ram_gb=1.2, priority=2, workers=1, timeout_s=600.0, label="phase_e5"):
                res = run_e5_distributed_control_benchmark(out, smoke_mode=bool(args.smoke))
            print(json.dumps({"milestone": "E5", "wall_time_s": res["wall_time_s"], "ml_retained": res["ml_retained"]}, indent=2))
            return 0
        if args.stage == "e6":
            from src.optimization.phase_e6_amplification import run_e6_amplification_elimination
            out = base_pe / ("e6_smoke" if args.smoke else "e6")
            with acquire_compute_slot(track="track_b", est_ram_gb=1.2, priority=2, workers=1, timeout_s=600.0, label="phase_e6"):
                res = run_e6_amplification_elimination(out, smoke_mode=bool(args.smoke))
            print(json.dumps({"milestone": "E6", "wall_time_s": res["wall_time_s"], "max_p05_db": res["e6_full_safe_max_worst_p05_db"], "passed": res["e6_p05_le_1db_gate_passed"]}, indent=2))
            return 0 if res["e6_p05_le_1db_gate_passed"] else 1
        if args.stage == "e7-freeze":
            from src.evaluation.phase_e7_benchmark import create_e7_freeze_manifest
            out = base_pe / "e7"
            fm = create_e7_freeze_manifest(REPO_ROOT, out)
            print(json.dumps({"milestone": "E7_FREEZE", "timestamp_utc": fm.get("timestamp_utc"), "shortlist_sha256": fm.get("shortlist_sha256")}, indent=2))
            return 0
        if args.stage == "e7-eval":
            from src.evaluation.phase_e7_benchmark import run_e7_frozen_benchmark
            out = base_pe / ("e7_smoke" if args.smoke else "e7")
            if args.smoke:
                from src.evaluation.phase_e7_benchmark import create_e7_freeze_manifest
                create_e7_freeze_manifest(REPO_ROOT, out)
            with acquire_compute_slot(track="track_b", est_ram_gb=1.5, priority=2, workers=1, timeout_s=600.0, label="phase_e7"):
                res = run_e7_frozen_benchmark(REPO_ROOT, base_pe, out, smoke_mode=bool(args.smoke))
            print(json.dumps({"milestone": "E7", "verdict": res["phase_e_verdict"], "best_arch": res["best_architecture"], "runtime_s": res["runtime_s"]}, indent=2))
            return 0

    if not (args.e0_smoke or args.e0):
        parser.error("Specify --e0-smoke, --e0, or --stage")

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    verdict = run_e0_integrity_suite(
        output_dir=out_dir,
        smoke_mode=bool(args.e0_smoke and not args.e0),
        requested_workers=int(args.workers),
    )
    print(json.dumps({
        "overall": verdict["overall"],
        "performance_verdict": verdict["performance_verdict"],
        "mandatory_summary": verdict["mandatory_summary"],
        "runtime_s": verdict["runtime_s"],
    }, indent=2))
    return 0 if verdict["overall"] == "E0_INTEGRITY_GATE_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
