"""
phase_e4_pareto.py
Phase E4 — Joint Physical & Computational Pareto Optimization.

Performs staged hierarchical screening & Pareto frontier optimization over:
  - Architecture family (`A, B, D, E, F, G, H`)
  - Channel count (`16, 32, 64, 128` + explicit research-only upper bounds `192, 256` ch
    strictly separated from mechanically realizable candidates `<= 64 ch`)
  - Interface depth (`0.06, 0.12, 0.22 m`), reference mic count (`4, 8, 16`), FIR length (`64, 128`)
  - Computational latency (`150–600 us`), actuator effort, spatial coverage, worst P05 amplification,
    and relative installation cost & mechanical complexity score.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.dsp.actuator_constraints_e import HeterogeneousActuatorProjectorE
from src.dsp.phase_e5_transmission_first import (
    build_colocated_interface_sensors,
    commission_colocated_interface_spe,
    design_transmission_first_hierarchical_controller,
)
from src.dsp.virtual_sensing_spe_m5 import generate_physical_monitor_mics
from src.evaluation.active_metrics_d1 import eval_active_summary_e
from src.evaluation.contract_d1 import linear_mimo_apply
from src.evaluation.reproducibility import collect_run_manifest, load_yaml_config, save_json
from src.evaluation.split_audit import SplitAccessGuard
from src.optimization.causal_bounds_e import build_coupled_scene_e
from src.optimization.field_solver_d1 import fit_causal_field_fir_d1
from src.optimization.spatial_grids import build_spatial_point_sets
from src.physics.interface_models_d1.device_twins_d1 import load_d15_device_twins
from src.physics.modal_solver import RoomSpec
from src.physics.phase_e2_architectures import build_arch_plant_bundle_e2


def _estimate_cost_and_complexity(arch_id: str, n_ch: int, n_refs: int, depth_m: float) -> tuple[float, float, str]:
    """Parametric BOM/installation cost index (USD equiv) & mechanical realizability class."""
    unit_cost = 22.0 if "impedance" in arch_id or arch_id in ("B_active_impedance", "G_hierarchical_local_global") else 34.0
    amp_dsp_cost = 18.0 * n_ch + 12.0 * n_refs
    mech_cost = 140.0 + 450.0 * depth_m + (180.0 if "cavity" in arch_id or "volumetric" in arch_id or "interior" in arch_id else 60.0)
    total_cost = round(mech_cost + unit_cost * n_ch + amp_dsp_cost, 1)
    # Complexity score (1=simple perimeter retrofit, 10=full structural/research array)
    base_cx = {
        "A_active_boundary": 2.0,
        "B_active_impedance": 3.5,
        "D_active_cavity": 5.0,
        "E_volumetric_mimo": 6.0,
        "F_coupled_cavity_impedance_screen": 7.0,
        "G_hierarchical_local_global": 4.5,
        "H_hybrid_impedance_interior_trim": 5.2,
        "I_coplanar_huygens_metasurface": 4.8,
    }.get(arch_id, 5.0)
    cx = round(base_cx + 1.8 * np.log2(max(n_ch / 16.0, 1.0)) + 2.5 * depth_m, 2)
    tier = "RESEARCH_ONLY_UPPER_BOUND" if n_ch > 128 else ("HIGH_CHANNEL_PROTOTYPE" if n_ch > 64 else "MECHANICALLY_REALIZABLE")
    return total_cost, cx, tier


def _extract_pareto_front(rows: list[dict[str, Any]], obj_maximize: str, obj_minimize: str) -> list[dict[str, Any]]:
    """Exact 2D non-dominated Pareto front (maximize obj_maximize, minimize obj_minimize)."""
    front = []
    for i, a in enumerate(rows):
        dominated = False
        for j, b in enumerate(rows):
            if i == j:
                continue
            if (b[obj_maximize] >= a[obj_maximize] and b[obj_minimize] <= a[obj_minimize]) and (
                b[obj_maximize] > a[obj_maximize] or b[obj_minimize] < a[obj_minimize]
            ):
                dominated = True
                break
        if not dominated:
            front.append(a)
    return sorted(front, key=lambda r: r[obj_minimize])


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
        w = csv.DictWriter(fh, fieldnames=fieldnames, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


def run_e4_pareto_optimization(
    output_dir: Path,
    smoke_mode: bool = False,
) -> dict[str, Any]:
    """Run staged E4 physical + computational Pareto optimization on DEV room R03."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    twins = load_d15_device_twins()

    with SplitAccessGuard(integrity_mode="development", log_path=output_dir / "split_access_audit.json") as guard:
        b10 = load_yaml_config("configs/rooms/benchmark_10_rooms.yaml")["rooms"]
        guard.assert_room_authorized("R03")
        e03 = b10["R03"]
        dims = tuple(float(x) for x in e03["dimensions_m"])
        ap = (0.05, float(e03["primary_aperture_m"][1]), float(e03["primary_aperture_m"][2])) if "primary_aperture_m" in e03 else (0.05, float(e03["primary_aperture_rel"][1]) * dims[1], float(e03["primary_aperture_rel"][2]) * dims[2])
        room = RoomSpec(room_id="R03", name=str(e03["name"]), dimensions_m=dims, rt60_s=float(e03["rt60_s"]), primary_aperture_m=ap)
        ap_sz = (min(1.40, 0.42 * dims[1]), min(1.85, 0.65 * dims[2]))
        grids = build_spatial_point_sets(room, {
            "wall_margin_m": 0.35, "control_grid_xy": [4, 3], "control_heights_m": [1.05, 1.45],
            "validation_grid_xy": [10, 10], "validation_heights_m": [0.90, 1.20, 1.55],
        })
        ctrl_c, eval_c = grids.control_coords, grids.validation_coords[::5]
        mon_c = generate_physical_monitor_mics(room, n_mics=8)

        # Staged candidate design table:
        # (arch_id, n_ch, n_ref, lw, depth_m, lat_us, standoff_m, tx_first_iface, flanking_tl_db)
        if smoke_mode:
            configs = [
                ("A_active_boundary", 16, 8, 64, 0.06, 300.0, 0.35, False, 32.0),
                ("B_active_impedance", 16, 8, 64, 0.08, 300.0, 0.35, False, 32.0),
                ("G_hierarchical_local_global", 24, 8, 64, 0.10, 200.0, 0.35, False, 32.0),
                ("I_coplanar_huygens_metasurface", 36, 12, 64, 0.10, 80.0, 1.50, True, 32.0),
                ("G_hierarchical_local_global", 144, 12, 64, 0.14, 150.0, 0.35, False, 32.0),  # >128 ch research upper bound!
            ]
        else:
            configs = [
                ("A_active_boundary", 16, 6, 64, 0.06, 300.0, 0.35, False, 32.0),
                ("A_active_boundary", 32, 6, 64, 0.06, 300.0, 0.35, False, 32.0),
                ("B_active_impedance", 16, 6, 64, 0.08, 300.0, 0.35, False, 32.0),
                ("B_active_impedance", 32, 6, 64, 0.10, 250.0, 0.35, False, 32.0),
                ("B_active_impedance", 64, 6, 64, 0.12, 200.0, 0.35, False, 32.0),
                ("D_active_cavity", 16, 6, 64, 0.15, 300.0, 0.35, False, 32.0),
                ("E_volumetric_mimo", 16, 6, 64, 0.10, 300.0, 0.35, False, 32.0),
                ("E_volumetric_mimo", 32, 6, 64, 0.12, 300.0, 0.35, False, 32.0),
                ("F_coupled_cavity_impedance_screen", 32, 6, 64, 0.18, 250.0, 0.35, False, 32.0),
                ("F_coupled_cavity_impedance_screen", 64, 6, 64, 0.22, 200.0, 0.35, False, 32.0),
                ("G_hierarchical_local_global", 24, 6, 64, 0.10, 200.0, 0.35, False, 32.0),
                ("G_hierarchical_local_global", 48, 6, 64, 0.12, 200.0, 0.35, False, 32.0),
                ("G_hierarchical_local_global", 64, 6, 64, 0.12, 150.0, 0.35, False, 32.0),
                ("H_hybrid_impedance_interior_trim", 24, 6, 64, 0.10, 200.0, 0.35, False, 32.0),
                ("H_hybrid_impedance_interior_trim", 48, 6, 64, 0.12, 200.0, 0.35, False, 32.0),
                ("H_hybrid_impedance_interior_trim", 64, 6, 64, 0.12, 150.0, 0.35, False, 32.0),
                ("H_hybrid_impedance_interior_trim", 128, 6, 48, 0.16, 150.0, 0.35, False, 32.0),
                # Breakthrough Family I: Co-Axial Active Huygens Metasurface + Eaves Preview + Fresnel Transmission-First Control
                ("I_coplanar_huygens_metasurface", 24, 6, 64, 0.10, 80.0, 1.50, True, 32.0),
                ("I_coplanar_huygens_metasurface", 36, 6, 64, 0.12, 80.0, 1.50, True, 32.0),
                ("I_coplanar_huygens_metasurface", 48, 6, 64, 0.12, 80.0, 1.50, True, 32.0),
                # Flanking boundary characterization (STC 50 masonry wall vs standard 32 dB flanking wall)
                ("I_coplanar_huygens_metasurface", 24, 6, 64, 0.10, 80.0, 1.50, True, 50.0),
                # Explicit Research-Only Upper-Bound (>128 channels) explorations
                ("G_hierarchical_local_global", 144, 6, 48, 0.14, 150.0, 0.35, False, 32.0),
                ("H_hybrid_impedance_interior_trim", 160, 6, 48, 0.18, 120.0, 0.35, False, 32.0),
                ("I_coplanar_huygens_metasurface", 144, 6, 48, 0.14, 80.0, 1.50, True, 32.0),
            ]

        rows: list[dict[str, Any]] = []
        ckpt_path = output_dir / "checkpoint_e4.jsonl"
        done_ids: dict[str, dict[str, Any]] = {}
        if ckpt_path.exists() and not smoke_mode:
            for line in ckpt_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done_ids[str(rec["config_id"])] = rec
        max_order = 3 if smoke_mode else 4
        dur_s = 3.5 if smoke_mode else 4.5

        for idx, (aid, n_ch, n_ref, lw, depth_m, lat_us, standoff_m, tx_first, fl_tl_db) in enumerate(configs):
            cfg_id = f"E4_{idx + 1:02d}"
            if cfg_id in done_ids:
                rows.append(done_ids[cfg_id])
                continue
            try:
                import psutil as _ps
                while _ps.virtual_memory().percent >= 88.5:
                    gc.collect()
                    time.sleep(5.0)
            except Exception:
                pass
            t_cfg = time.perf_counter()
            bundle = build_arch_plant_bundle_e2(
                room, aid, ctrl_c, eval_c, mon_c, aperture_size_m=ap_sz,
                n_channels=n_ch, n_refs=n_ref, ref_standoff_m=standoff_m,
                flanking_tl_db=fl_tl_db, electronics_delay_us=lat_us,
                max_order=max_order, precomputed_twins=twins,
            )
            indep_fl_db = -35.0 if fl_tl_db >= 45.0 else -18.0
            int_n_db = -35.0 if fl_tl_db >= 45.0 else -24.0
            scene = build_coupled_scene_e(
                bundle, duration_s=dur_s, train_frac=0.5,
                indep_flanking_rel_db=indep_fl_db, internal_noise_rel_db=int_n_db, seed=4040,
            )
            N_tr = int(scene["N_tr"])
            q_w = scene["contract_arrays"]["q_weights"]

            if tx_first:
                iface_data = build_colocated_interface_sensors(bundle, n_y=4 if smoke_mode else 5, n_z=4 if smoke_mode else 5, standoff_int_m=0.45)
                iface_spe = commission_colocated_interface_spe(
                    iface_data["g_iface_rir"], fs_hz=bundle.fs_hz, probe_duration_s=2.5 if smoke_mode else 4.0,
                    mic_snr_db=28.0, rt60_prior_s=room.rt60_s, seed=4040 + idx,
                )
                tf_res = design_transmission_first_hierarchical_controller(
                    bundle, scene, iface_data, iface_spe["G_iface_hat_rir"],
                    L_w=lw, reg_iface=1.5e-3, smooth_iface=1.5e-4, enable_stage2_lf_trim=False,
                )
                W_use = tf_res["W_fir"]
            else:
                reg_use = 1.0e-2 if n_ch > 64 else 4.0e-3
                fit = fit_causal_field_fir_d1(
                    scene["x_ref"][:, :N_tr], scene["d_ctrl"][:, :N_tr], scene["g_ctrl_rir"],
                    fs_hz=bundle.fs_hz, L_w=lw, reg_rel=reg_use, smooth_rel=4e-4,
                    objective_mode="balanced_multiband", solver_method="precond_cg",
                    tol=1e-5, max_iter=800, enforce_convergence=True,
                )
                W_use = fit["W_fir"]
            proj = HeterogeneousActuatorProjectorE(bundle.channel_specs, fs_hz=bundle.fs_hz)
            u_si = proj.project_sequence(linear_mimo_apply(scene["x_ref"], W_use))
            p_res = scene["d_eval"] + linear_mimo_apply(u_si, bundle.g_eval_rir)
            met = eval_active_summary_e(
                scene["d_eval"][:, N_tr:], p_res[:, N_tr:], eval_c, room.dimensions_m, bundle.fs_hz, q_w, scene["d_eval_orig_A"][:, N_tr:],
            )
            cost_usd, cx_score, tier = _estimate_cost_and_complexity(aid, n_ch, n_ref, depth_m)
            fg_mmacs = round((n_ch * n_ref * lw * bundle.fs_hz) / 1e6, 2)
            u_rms_mean = round(float(np.sqrt(np.mean(u_si ** 2))), 4)
            mean_4band = round(float(np.mean([
                met["bands"]["30-80"]["active_atten_db"],
                met["bands"]["80-250"]["active_atten_db"],
                met["bands"]["250-500"]["active_atten_db"],
                met["bands"]["500-1000"]["active_atten_db"],
            ])), 3)

            rec = {
                "config_id": cfg_id,
                "arch_id": aid,
                "n_channels": n_ch,
                "n_refs": n_ref,
                "fir_L_w": lw,
                "interface_depth_m": depth_m,
                "ref_standoff_m": standoff_m,
                "electronics_delay_us": lat_us,
                "control_mode": "transmission_first_colocated" if tx_first else "interior_ctrl_grid",
                "flanking_tl_db": fl_tl_db,
                "realizability_tier": tier,
                "est_cost_usd": cost_usd,
                "complexity_score": cx_score,
                "fg_mmacs_per_s": fg_mmacs,
                "mean_u_rms_v": u_rms_mean,
                "active_30_80_db": round(float(met["bands"]["30-80"]["active_atten_db"]), 3),
                "active_80_250_db": round(float(met["bands"]["80-250"]["active_atten_db"]), 3),
                "active_250_500_db": round(float(met["bands"]["250-500"]["active_atten_db"]), 3),
                "active_500_1000_db": round(float(met["bands"]["500-1000"]["active_atten_db"]), 3),
                "mean_4band_active_db": mean_4band,
                "broadband_active_LAeq_db": round(float(met["broadband"]["delta_LAeq_active_db"]), 3),
                "broadband_passive_LAeq_db": round(float(met["broadband"]["delta_LAeq_passive_db"]), 3),
                "worst_p05_amp_db": round(float(met["spatial_overall"]["worst_p05_amp_db"]), 3),
                "cov3_pct": round(float(met["spatial_overall"]["coverage_ge_3db_pct"]), 2),
                "solve_wall_s": round(time.perf_counter() - t_cfg, 2),
            }
            rows.append(rec)
            if not smoke_mode:
                with ckpt_path.open("a", encoding="utf-8") as cfh:
                    cfh.write(json.dumps(rec) + "\n")
            print(
                f"[E4] {cfg_id} ({idx+1}/{len(configs)}) {aid} {n_ch}ch ({rec['solve_wall_s']:.1f}s) | mean4={mean_4band:.2f}dB cov3={rec['cov3_pct']:.1f}% p05={rec['worst_p05_amp_db']:.2f}dB",
                flush=True,
            )
            gc.collect()
        guard.write_audit_report(output_dir / "split_access_audit.json")

    realizable_rows = [r for r in rows if r["realizability_tier"] == "MECHANICALLY_REALIZABLE"]
    research_rows = [r for r in rows if r["realizability_tier"] == "RESEARCH_ONLY_UPPER_BOUND"]
    pareto_realizable = _extract_pareto_front(realizable_rows, "mean_4band_active_db", "est_cost_usd")
    pareto_all = _extract_pareto_front(rows, "mean_4band_active_db", "est_cost_usd")

    summary = {
        "milestone": "E4",
        "smoke_mode": bool(smoke_mode),
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "n_configs_total": len(rows),
        "n_mechanically_realizable": len(realizable_rows),
        "n_research_only_gt_128ch": len(research_rows),
        "pareto_realizable_ids": [r["config_id"] for r in pareto_realizable],
        "pareto_all_ids": [r["config_id"] for r in pareto_all],
        "top_realizable_candidate": max(realizable_rows, key=lambda r: r["mean_4band_active_db"]) if realizable_rows else None,
        "top_research_upper_bound": max(research_rows, key=lambda r: r["mean_4band_active_db"]) if research_rows else None,
    }
    _write_csv(output_dir / "e4_pareto_candidates.csv", rows)
    save_json(summary, output_dir / "e4_summary.json")

    # Pareto frontier plot
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=150)
    for tier, col, mk in (
        ("MECHANICALLY_REALIZABLE", "#2b6cb0", "o"),
        ("HIGH_CHANNEL_PROTOTYPE", "#dd6b20", "s"),
        ("RESEARCH_ONLY_UPPER_BOUND", "#805ad5", "^"),
    ):
        sub = [r for r in rows if r["realizability_tier"] == tier]
        if sub:
            ax.scatter([r["est_cost_usd"] for r in sub], [r["mean_4band_active_db"] for r in sub],
                       c=col, marker=mk, s=75, label=tier, alpha=0.88)
            for r in sub:
                ax.annotate(f"{r['arch_id'].split('_')[0]}-{r['n_channels']}ch",
                            (r["est_cost_usd"], r["mean_4band_active_db"]), fontsize=7, xytext=(4, 3), textcoords="offset points")
    if pareto_realizable:
        ax.plot([r["est_cost_usd"] for r in pareto_realizable], [r["mean_4band_active_db"] for r in pareto_realizable],
                "k--", lw=1.3, label="Pareto Front (Realizable <=64ch)")
    ax.set_xlabel("Estimated Parametric Hardware/Install Cost Index (USD)")
    ax.set_ylabel("Mean 4-Band Active-Only Attenuation (dB)")
    ax.set_title("Phase E4 — Joint Physical & Computational Pareto Frontier (Realizable vs >128ch Research Upper Bound)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "e4_pareto_frontier.png")
    plt.close(fig)

    md = [
        "# Phase E4 — Joint Physical & Computational Pareto Optimization Report",
        "",
        f"- **Total Screened Configurations:** `{len(rows)}` (`{len(realizable_rows)}` Mechanically Realizable `<= 64 ch`, `{len(research_rows)}` Research-Only Upper Bounds `> 128 ch`).",
        f"- **Pareto-Optimal Realizable IDs:** `{', '.join(summary['pareto_realizable_ids'])}`",
        "",
        "| ID | Arch | Ch | Refs | L_w | Tier | Cost Index | FG MMACS/s | 30–80 | 80–250 | 250–500 | 500–1000 | Mean 4-Band | Worst P05 |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| `{r['config_id']}` | `{r['arch_id']}` | {r['n_channels']} | {r['n_refs']} | {r['fir_L_w']} | `{r['realizability_tier']}` | `{r['est_cost_usd']:.0f}` | `{r['fg_mmacs_per_s']:.1f}` | `{r['active_30_80_db']:.2f}` | `{r['active_80_250_db']:.2f}` | `{r['active_250_500_db']:.2f}` | `{r['active_500_1000_db']:.2f}` | **`{r['mean_4band_active_db']:.2f}`** | `{r['worst_p05_amp_db']:.2f}` |"
        )
    (output_dir / "report_e4.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    manifest = collect_run_manifest(
        seed=4040, config_paths=["configs/benchmarks/phase_e_gates.yaml"],
        eval_window={"milestone": "E4", "room": "R03", "n_configs": len(rows)},
    )
    save_json(manifest, output_dir / "manifest.json")
    hashes = {p.name: _sha256_file(p) for p in sorted(output_dir.iterdir()) if p.is_file() and p.name != "artifact_hashes.json"}
    save_json({"files_sha256": hashes}, output_dir / "artifact_hashes.json")
    return summary
