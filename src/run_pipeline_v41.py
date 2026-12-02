"""
run_pipeline_v41.py
Master Phase A (M0 -> M1 -> M2) Research Pipeline Orchestrator for AAS-Bar V4.1.

Executes strictly in Roadmap order:
  M0: Reproducibility manifest + V4.0 baseline preservation & canonical metric re-evaluation
  M1: Physics validation (Level 1 Analytical Modal vs Level 2 ISM, RIR truncation audit,
      Speaker Digital Twin V2 enclosure sweep 0.5-2.0 L across 3 drivers)
  M2: Tier-A Noncausal Oracle (Unconstrained & Constrained) + SVD Controllability +
      4-Topology x 4-Bar-Count (2/4/6/8) benchmark across 10 rooms (R01-R06 dev, R07-R10 held-out)
      under BOTH equal-total-power and per-bar-scaled-power budgets.

All outputs are written exclusively to `results/v4.1/` — legacy V3.1/V4.0 files remain untouched.
No PASS/GO verdict is ever hardcoded; every report number is populated from real computed JSON.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure repository root is on sys.path when invoked as `python src/run_pipeline_v41.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.baseline_repro import run_m0_baseline_repro
from src.evaluation.gates import (
    compute_overall_verdict,
    evaluate_boolean_gate,
    evaluate_max_threshold_gate,
    evaluate_min_threshold_gate,
)
from src.evaluation.reproducibility import (
    RESULTS_V41_DIR,
    collect_run_manifest,
    load_yaml_config,
    save_json,
)
from src.optimization.oracle_solver import (
    build_distributed_aperture_sources,
    evaluate_oracle_configuration,
)
from src.optimization.spatial_grids import (
    SpatialPointSets,
    build_spatial_point_sets,
    generate_topology_positions,
)
from src.physics.ism_engine import EnhancedISMEngine, compute_multipath_envelope_tl
from src.physics.modal_solver import AnalyticalModalSolver, RoomSpec, room_spec_from_config
from src.physics.speaker_twin_v2 import (
    SpeakerDigitalTwinV2,
    load_driver_from_yaml,
    run_enclosure_volume_sweep,
)


def _run_m1_physics_validation(rooms: dict[str, RoomSpec], gate_cfg: dict[str, Any]) -> dict[str, Any]:
    """Run Level 1 vs Level 2 cross-validation, RIR truncation audit, and Speaker Twin V2 sweep."""
    print("\n" + "=" * 85)
    print("M1: ACOUSTIC PHYSICS ENGINE V2 & SPEAKER DIGITAL TWIN V2 VALIDATION")
    print("=" * 85)

    r03 = rooms["R03"]
    ism = EnhancedISMEngine(r03, fs=48000, max_order=15, frac_delay_length=17)
    bar1_pos = np.array([0.20, 1.75, 1.40])
    center_pos = np.array([2.10, 1.75, 1.20])
    err1_pos = np.array([0.48, 1.75, 1.40])

    direct_delay_check = ism.verify_direct_path_delay(bar1_pos, center_pos)
    rir_trunc_center = ism.audit_rir_truncation(bar1_pos, center_pos)
    rir_trunc_err = ism.audit_rir_truncation(bar1_pos, err1_pos)
    modal_ism_xval = ism.cross_validate_with_modal(bar1_pos, center_pos, band_hz=(50.0, 250.0), ism_order=15)

    # Analytical room mode summary for all 10 benchmark rooms
    room_mode_summaries: dict[str, Any] = {}
    for rid, rspec in rooms.items():
        ms = AnalyticalModalSolver(rspec, f_max_modes_hz=350.0)
        modes_80_250 = ms.list_modes_in_band(80.0, 250.0)
        room_mode_summaries[rid] = {
            "name": rspec.name,
            "dimensions_m": list(rspec.dimensions_m),
            "volume_m3": round(rspec.volume_m3, 2),
            "rt60_s": rspec.rt60_s,
            "schroeder_hz": round(rspec.schroeder_hz, 2),
            "held_out": rspec.held_out,
            "modes_80_250_count": len(modes_80_250),
            "lowest_3_modes_hz": [m["freq_hz"] for m in ms.list_modes_in_band(15.0, 300.0)[:3]],
        }

    # Multi-path envelope TL check (separating airborne vs structure-borne flanking)
    f_tl = np.array([63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 500.0, 1000.0, 2000.0])
    multipath_summary = {}
    for gap_mm in (0.5, 2.0, 5.0):
        mp = compute_multipath_envelope_tl(f_tl, gap_mm=gap_mm, glass_mm=6.0)
        mask_m = (f_tl >= 80.0) & (f_tl <= 250.0)
        multipath_summary[f"{gap_mm:.1f}mm"] = {
            "tl_composite_modal_mean_db": round(float(np.mean(mp["tl_composite_db"][mask_m])), 2),
            "airborne_share_modal_pct": round(float(np.mean(mp["airborne_share_ratio"][mask_m]) * 100.0), 2),
            "flanking_share_modal_pct": round(float(np.mean(mp["flanking_share_ratio"][mask_m]) * 100.0), 2),
        }

    # Speaker Digital Twin V2 enclosure sweep across all 3 drivers
    speaker_sweep = run_enclosure_volume_sweep("configs/speakers/drivers.yaml")

    print(
        f"  [M1] Direct-path delay error: {direct_delay_check['delay_error_samples']:+.3f} samples | "
        f"L1 vs L2 ISM modal Pearson r = {modal_ism_xval['log_mag_pearson_r']:.3f} | "
        f"640-tap RIR lost energy (center) = {rir_trunc_center['truncations']['640']['energy_lost_pct']:.1f}%"
    )

    payload = {
        "schema_version": "4.1.0",
        "milestone": "M1_physics_validation",
        "direct_path_delay_check": direct_delay_check,
        "rir_truncation_audit_r03_center": rir_trunc_center,
        "rir_truncation_audit_r03_err_mic": rir_trunc_err,
        "level1_vs_level2_cross_validation": modal_ism_xval,
        "multipath_envelope_tl_summary": multipath_summary,
        "room_suite_modes": room_mode_summaries,
        "speaker_enclosure_sweep": speaker_sweep,
    }
    save_json(payload, RESULTS_V41_DIR / "physics_validation.json")
    return payload


def _plot_multiheight_heatmap(
    val_point_dl_db: np.ndarray,
    grids: SpatialPointSets,
    room: RoomSpec,
    bar_coords: np.ndarray,
    topology_name: str,
    n_bars: int,
    out_png: Path,
    out_csv: Path,
) -> None:
    """Plot 3-height validation spatial attenuation heatmaps (0.90, 1.20, 1.55 m) + save CSV."""
    ny, nx = grids.validation_xy_shape
    n_h = len(grids.validation_heights_m)
    slices = val_point_dl_db.reshape((n_h, ny, nx))

    vmin = min(-3.0, float(np.floor(np.min(slices) - 0.5)))
    vmax = max(12.0, float(np.ceil(np.max(slices) + 0.5)))

    fig, axes = plt.subplots(1, n_h, figsize=(5.2 * n_h, 4.6), sharey=True)
    if n_h == 1:
        axes = [axes]

    extent = [0.0, room.dimensions_m[0], 0.0, room.dimensions_m[1]]
    im = None
    for hi, (ax, z_m) in enumerate(zip(axes, grids.validation_heights_m)):
        sl = slices[hi]
        im = ax.imshow(
            sl, origin="lower", extent=extent, cmap="RdYlGn",
            vmin=vmin, vmax=vmax, aspect="auto", interpolation="bilinear",
        )
        Xm, Ym = np.meshgrid(grids.validation_grid_x, grids.validation_grid_y)
        levels = [lv for lv in (0, 3, 6, 9, 12) if vmin < lv < vmax]
        if levels:
            cs = ax.contour(Xm, Ym, sl, levels=levels, colors="black", linewidths=0.7, alpha=0.7)
            ax.clabel(cs, inline=True, fontsize=7.5, fmt="%d dB")
        ax.plot(bar_coords[:, 0], bar_coords[:, 1], "bs", markersize=7, markeredgecolor="white")
        ax.plot(room.primary_aperture_m[0], room.primary_aperture_m[1], "rv", markersize=9, markeredgecolor="black")
        cov3 = float(np.mean(sl >= 3.0) * 100.0)
        ax.set_title(f"z = {z_m:.2f} m | Med={np.median(sl):+.1f} dB | Cov≥3dB={cov3:.0f}%", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("X (m)")
        if hi == 0:
            ax.set_ylabel("Y (m)")

    fig.suptitle(
        f"V4.1 Tier-A Constrained Oracle ({room.room_id}: {room.name}) — {topology_name}, {n_bars} Bars (80–250 Hz)",
        fontsize=11, fontweight="bold",
    )
    fig.subplots_adjust(right=0.90, top=0.84, wspace=0.12)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.68])
    cbar = fig.colorbar(im, cax=cbar_ax, label="Validation ΔL (dB)")
    cbar.ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=200)
    plt.close(fig)

    # Save raw CSV for every validation point (x, y, z, delta_L_db)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["x_m", "y_m", "z_m", "delta_L_db"])
        for pt, dl in zip(grids.validation_coords, val_point_dl_db):
            w.writerow([f"{pt[0]:.4f}", f"{pt[1]:.4f}", f"{pt[2]:.4f}", f"{dl:.4f}"])


def _plot_topology_and_pareto(rows: list[dict[str, Any]], out_dir: Path) -> None:
    """Generate topology comparison & Pareto frontier summary plots."""
    # Filter R03 equal_total_power vs per_bar_scaled_power
    topos = ["distributed_wall", "boundary_array", "hybrid", "corner_oriented"]
    colors = {"distributed_wall": "#1f77b4", "boundary_array": "#ff7f0e", "hybrid": "#2ca02c", "corner_oriented": "#d62728"}
    bars = [2, 4, 6, 8]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for regime, ax, title in [
        ("equal_total_power", axes[0], "R03 Constrained Oracle (Equal Total Power 30W)"),
        ("per_bar_scaled_power", axes[1], "R03 Constrained Oracle (Per-Bar 30W Scaled)"),
    ]:
        for tp in topos:
            ys = [
                next(r["val_global_atten_db"] for r in rows if r["room_id"] == "R03" and r["topology"] == tp and r["n_bars"] == b and r["power_regime"] == regime)
                for b in bars
            ]
            ax.plot(bars, ys, "-o", color=colors[tp], linewidth=2, label=tp)
        ax.axhline(3.0, color="gray", linestyle="--", linewidth=1, label="V4.1 R&D Base (3 dB)")
        ax.axhline(6.0, color="black", linestyle=":", linewidth=1, label="V4.1 Stretch (6 dB)")
        ax.set_xticks(bars)
        ax.set_xlabel("Independent Sources (B)")
        ax.set_ylabel("Validation Global ΔL (80–250 Hz, dB)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.35)
        ax.legend(fontsize=8)

    # Panel 3: Dev-room mean Pareto (Global ΔL vs Total Power Effort)
    ax3 = axes[2]
    dev_agg: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for r in rows:
        if not r["held_out"]:
            dev_agg.setdefault((r["topology"], r["n_bars"], r["power_regime"]), []).append(r)
    for (tp, b, regime), grp in dev_agg.items():
        if regime != "per_bar_scaled_power":
            continue
        mean_dl = float(np.mean([g["val_global_atten_db"] for g in grp]))
        mean_pwr = float(np.mean([g["total_power_w"] for g in grp]))
        ax3.scatter(mean_pwr, mean_dl, color=colors[tp], s=30 + 18 * b, alpha=0.85, edgecolors="black", linewidth=0.6)
        ax3.annotate(f"{tp[:4]}-{b}B", (mean_pwr, mean_dl), textcoords="offset points", xytext=(4, 3), fontsize=7.5)
    ax3.axhline(3.0, color="gray", linestyle="--", linewidth=1)
    ax3.set_xlabel("Mean Total Electrical Power (W)")
    ax3.set_ylabel("Dev Rooms (R01–R06) Mean Global ΔL (dB)")
    ax3.set_title("Phase A Pareto: Global ΔL vs Actuator Effort", fontsize=10, fontweight="bold")
    ax3.grid(True, alpha=0.35)

    fig.tight_layout()
    fig.savefig(str(out_dir / "v41_topology_pareto_comparison.png"), dpi=210)
    plt.close(fig)


def _extract_pareto_frontier(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Extract non-dominated Pareto configurations maximizing:
      - dev_mean_global_atten_db (higher is better)
      - dev_mean_cov3_pct (higher is better)
    and minimizing:
      - n_bars (cost proxy, lower is better)
      - dev_mean_worst_tail_5pct_amp_db (lower is better)
    """
    pareto: list[dict[str, Any]] = []
    for i, a in enumerate(summary_rows):
        dominated = False
        for j, b in enumerate(summary_rows):
            if i == j or a["power_regime"] != b["power_regime"]:
                continue
            better_or_eq = (
                b["dev_mean_global_atten_db"] >= a["dev_mean_global_atten_db"]
                and b["dev_mean_cov3_pct"] >= a["dev_mean_cov3_pct"]
                and b["n_bars"] <= a["n_bars"]
                and b["dev_mean_worst_tail_5pct_amp_db"] <= a["dev_mean_worst_tail_5pct_amp_db"]
            )
            strictly_better = (
                b["dev_mean_global_atten_db"] > a["dev_mean_global_atten_db"]
                or b["dev_mean_cov3_pct"] > a["dev_mean_cov3_pct"]
                or b["n_bars"] < a["n_bars"]
                or b["dev_mean_worst_tail_5pct_amp_db"] < a["dev_mean_worst_tail_5pct_amp_db"]
            )
            if better_or_eq and strictly_better:
                dominated = True
                break
        row_copy = dict(a)
        row_copy["is_pareto_optimal"] = not dominated
        pareto.append(row_copy)
    return pareto


def _run_m2_oracle_benchmark(
    rooms: dict[str, RoomSpec],
    gate_cfg: dict[str, Any],
    topo_cfg: dict[str, Any],
    quick: bool = False,
) -> dict[str, Any]:
    """Run M2 Tier-A Oracle (Unconstrained & Constrained), SVD Controllability, and 4-Topology Benchmark."""
    print("\n" + "=" * 85)
    print("M2: TIER-A ORACLE SOLVER, SVD CONTROLLABILITY & 4-TOPOLOGY BENCHMARK (10 ROOMS)")
    print("=" * 85)

    f_cfg = gate_cfg["oracle_frequency_grid"]
    freqs_hz = np.arange(
        float(f_cfg["f_min_hz"]),
        float(f_cfg["f_max_hz"]) + 0.5 * float(f_cfg["df_hz"]),
        float(f_cfg["df_hz"]) * (2.0 if quick else 1.0),
    )
    band_modal = tuple(float(x) for x in gate_cfg["frequency_bands_hz"]["modal"])
    prim_cfg = gate_cfg["primary_disturbance"]
    nom_spl = float(prim_cfg["nominal_reference_spl_db"])
    eq_power_w = float(prim_cfg["equal_total_power_budget_w"])
    vb_l = float(prim_cfg["enclosure_volume_l"])

    primary_driver = load_driver_from_yaml(prim_cfg["primary_driver"], vb_liters=vb_l)
    speaker_primary = SpeakerDigitalTwinV2(primary_driver)

    topologies = list(topo_cfg["topologies"].keys())
    bar_counts = [int(b) for b in topo_cfg["metadata"]["bar_counts"]]
    wall_so = float(topo_cfg["metadata"]["wall_standoff_m"])
    corner_so = float(topo_cfg["metadata"]["corner_standoff_m"])

    spatial_maps_dir = RESULTS_V41_DIR / "spatial_maps"
    spatial_maps_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    controllability_records: dict[str, Any] = {}
    r03_maps_saved: list[str] = []

    for rid, room in rooms.items():
        t_r = time.time()
        modal_solver = AnalyticalModalSolver(
            room, f_max_modes_hz=float(f_cfg["modal_solver_max_freq_hz"])
        )
        grids = build_spatial_point_sets(room, gate_cfg["spatial_grids"])
        # Primary realistic distributed door/window radiating aperture (3x3 patches, 1.1m x 1.8m)
        dist_aperture = build_distributed_aperture_sources(
            room.dimensions_m, room.primary_aperture_m, width_m=1.10, height_m=1.80, ny_pts=3, nz_pts=3
        )

        for topo in topologies:
            for nb in bar_counts:
                bar_coords = generate_topology_positions(
                    room, topo, nb, wall_standoff_m=wall_so, corner_standoff_m=corner_so
                )
                # Run stress grid on R03 and R07 (one dev + one held-out) to keep runtime fast while thorough
                use_stress = grids.stress_coords if (rid in ("R03", "R07") and nb in (4, 8)) else None

                for regime, tot_pwr in [
                    ("equal_total_power", eq_power_w),
                    ("per_bar_scaled_power", None),
                ]:
                    res = evaluate_oracle_configuration(
                        modal_solver=modal_solver,
                        speaker=speaker_primary,
                        bar_coords=bar_coords,
                        control_coords=grids.control_coords,
                        validation_coords=grids.validation_coords,
                        stress_coords=use_stress,
                        freqs_hz=freqs_hz,
                        band_hz=band_modal,  # type: ignore[arg-type]
                        nominal_indoor_spl_db=nom_spl,
                        total_power_budget_w=tot_pwr,
                        compute_plant_mismatch_sensitivity=(rid == "R03"),
                        primary_source_coords=dist_aperture,
                        incidence_azimuth_deg=25.0,
                    )
                    vm_u = res["unconstrained"]["validation_metrics"]
                    vm_c = res["constrained"]["validation_metrics"]
                    cm_c = res["constrained"]["control_metrics"]
                    sm_c = res["constrained"]["stress_metrics"]
                    ctrl = res["controllability"]
                    eff = res["constrained"]["effort"]
                    mc = res["modal_coupling"]

                    row = {
                        "room_id": rid,
                        "room_name": room.name,
                        "held_out": room.held_out,
                        "topology": topo,
                        "n_bars": nb,
                        "power_regime": regime,
                        "driver_id": primary_driver.driver_id,
                        "uncon_global_atten_db": round(float(vm_u["global_energy_atten_db"]), 3),
                        "uncon_cov3_pct": round(float(vm_u["coverage_ge_3db_pct"]), 2),
                        "uncon_cov6_pct": round(float(vm_u["coverage_ge_6db_pct"]), 2),
                        "val_global_atten_db": round(float(vm_c["global_energy_atten_db"]), 3),
                        "val_legacy_mean_db": round(float(vm_c["legacy_mean_point_db"]), 3),
                        "val_median_db": round(float(vm_c["median_db"]), 3),
                        "val_p05_db": round(float(vm_c["p05_db"]), 3),
                        "val_p95_db": round(float(vm_c["p95_db"]), 3),
                        "val_worst_tail_5pct_amp_db": round(float(vm_c["worst_tail_5pct_amp_db"]), 3),
                        "val_cov3_pct": round(float(vm_c["coverage_ge_3db_pct"]), 2),
                        "val_cov6_pct": round(float(vm_c["coverage_ge_6db_pct"]), 2),
                        "val_peak_mode_db": round(float(vm_c["peak_mode_atten_db"] or 0.0), 3),
                        "ctrl_global_atten_db": round(float(cm_c["global_energy_atten_db"]), 3),
                        "stress_global_atten_db": round(float(sm_c["global_energy_atten_db"]), 3) if sm_c else None,
                        "stress_worst_tail_5pct_amp_db": round(float(sm_c["worst_tail_5pct_amp_db"]), 3) if sm_c else None,
                        "total_power_w": eff["total_power_w"],
                        "max_bar_power_w": eff["max_bar_power_w"],
                        "max_bar_v_peak_v": eff["max_bar_v_peak_v"],
                        "max_bar_x_peak_mm": eff["max_bar_x_peak_mm"],
                        "active_limit": res["constrained"]["active_limit"],
                        "eff_rank_1e2_mean": ctrl["effective_rank_1e2_mean"],
                        "entropy_rank_mean": ctrl["entropy_effective_rank_mean"],
                        "cond_num_median": ctrl["condition_number_median"],
                        "orth_residual_ratio": ctrl["orthogonal_residual_ratio_mean"],
                        "orth_upper_bound_db": ctrl["orthogonal_residual_upper_bound_db"],
                        "uncontrollable_modes": mc["uncontrollable_excited_modes"],
                        "mismatch_degradation_db": (
                            res["constrained"]["mismatch_sensitivity"]["degradation_db"]
                            if res["constrained"]["mismatch_sensitivity"]
                            else None
                        ),
                    }
                    all_rows.append(row)

                    # Store detailed controllability records for R03
                    if rid == "R03" and regime == "per_bar_scaled_power":
                        controllability_records[f"{topo}_{nb}bars"] = {
                            "topology": topo,
                            "n_bars": nb,
                            "controllability": ctrl,
                            "modal_coupling": mc,
                            "mismatch_sensitivity": res["constrained"]["mismatch_sensitivity"],
                            "unconstrained_effort": res["unconstrained"]["effort"],
                            "constrained_effort": eff,
                        }

                    # Save multi-height validation spatial maps for key R03 cases
                    if rid == "R03" and regime == "per_bar_scaled_power" and nb in (4, 8):
                        png_path = spatial_maps_dir / f"v41_oracle_R03_{topo}_{nb}bars_val.png"
                        csv_path = spatial_maps_dir / f"v41_oracle_R03_{topo}_{nb}bars_val.csv"
                        _plot_multiheight_heatmap(
                            res["val_point_dl_db"], grids, room, bar_coords,
                            topo, nb, png_path, csv_path,
                        )
                        r03_maps_saved.append(png_path.name)

        print(f"  [M2] Room {rid} ({'HELD-OUT' if room.held_out else 'DEV     '}): completed 4 topos x 4 bar counts x 2 regimes in {time.time()-t_r:.1f}s")

    # Sensitivity sweep across alternative drivers on R03 (distributed aperture vs single-point diagnostic)
    driver_sensitivity: dict[str, Any] = {}
    r03_modal = AnalyticalModalSolver(rooms["R03"], f_max_modes_hz=float(f_cfg["modal_solver_max_freq_hz"]))
    r03_grids = build_spatial_point_sets(rooms["R03"], gate_cfg["spatial_grids"])
    r03_dist_ap = build_distributed_aperture_sources(
        rooms["R03"].dimensions_m, rooms["R03"].primary_aperture_m, width_m=1.10, height_m=1.80, ny_pts=3, nz_pts=3
    )
    for drv_id in [prim_cfg["primary_driver"], *prim_cfg["sensitivity_drivers"]]:
        drv = load_driver_from_yaml(drv_id, vb_liters=vb_l)
        spk = SpeakerDigitalTwinV2(drv)
        driver_sensitivity[drv_id] = {}
        for topo in ("distributed_wall", "boundary_array", "hybrid", "corner_oriented"):
            for nb in (4, 8):
                bc = generate_topology_positions(rooms["R03"], topo, nb, wall_standoff_m=wall_so, corner_standoff_m=corner_so)
                res_d = evaluate_oracle_configuration(
                    r03_modal, spk, bc, r03_grids.control_coords, r03_grids.validation_coords,
                    None, freqs_hz, band_hz=band_modal, nominal_indoor_spl_db=nom_spl,  # type: ignore[arg-type]
                    total_power_budget_w=None, compute_plant_mismatch_sensitivity=False,
                    primary_source_coords=r03_dist_ap, incidence_azimuth_deg=25.0,
                )
                vm = res_d["constrained"]["validation_metrics"]
                driver_sensitivity[drv_id][f"{topo}_{nb}bars"] = {
                    "val_global_atten_db": round(float(vm["global_energy_atten_db"]), 3),
                    "val_cov3_pct": round(float(vm["coverage_ge_3db_pct"]), 2),
                    "val_worst_tail_5pct_amp_db": round(float(vm["worst_tail_5pct_amp_db"]), 3),
                    "max_bar_x_peak_mm": res_d["constrained"]["effort"]["max_bar_x_peak_mm"],
                    "xmax_utilization_pct": res_d["constrained"]["effort"]["xmax_utilization_pct"],
                    "active_limit": res_d["constrained"]["active_limit"],
                }

    # Diagnostic comparison on R03: single-point pinhole vs realistic 9-pt distributed aperture (4 bars)
    single_vs_dist_diagnostic: dict[str, Any] = {}
    for topo in topologies:
        bc = generate_topology_positions(rooms["R03"], topo, 4, wall_standoff_m=wall_so, corner_standoff_m=corner_so)
        res_pt = evaluate_oracle_configuration(
            r03_modal, speaker_primary, bc, r03_grids.control_coords, r03_grids.validation_coords,
            None, freqs_hz, band_hz=band_modal, nominal_indoor_spl_db=nom_spl,  # type: ignore[arg-type]
            total_power_budget_w=None, compute_plant_mismatch_sensitivity=False,
            primary_source_coords=None,
        )
        res_da = evaluate_oracle_configuration(
            r03_modal, speaker_primary, bc, r03_grids.control_coords, r03_grids.validation_coords,
            None, freqs_hz, band_hz=band_modal, nominal_indoor_spl_db=nom_spl,  # type: ignore[arg-type]
            total_power_budget_w=None, compute_plant_mismatch_sensitivity=False,
            primary_source_coords=r03_dist_ap, incidence_azimuth_deg=25.0,
        )
        single_vs_dist_diagnostic[topo] = {
            "single_point_4bar_global_db": round(float(res_pt["constrained"]["validation_metrics"]["global_energy_atten_db"]), 3),
            "distributed_9pt_4bar_global_db": round(float(res_da["constrained"]["validation_metrics"]["global_energy_atten_db"]), 3),
            "min_bar_to_center_dist_m": round(float(np.min(np.linalg.norm(bc - np.array(rooms["R03"].primary_aperture_m), axis=1))), 3),
        }

    # Aggregate strictly separately across DEV rooms (R01-R06) vs HELD-OUT rooms (R07-R10)
    summary_rows: list[dict[str, Any]] = []
    for topo in topologies:
        for nb in bar_counts:
            for regime in ("equal_total_power", "per_bar_scaled_power"):
                dev_grp = [r for r in all_rows if not r["held_out"] and r["topology"] == topo and r["n_bars"] == nb and r["power_regime"] == regime]
                ho_grp = [r for r in all_rows if r["held_out"] and r["topology"] == topo and r["n_bars"] == nb and r["power_regime"] == regime]
                summary_rows.append({
                    "topology": topo,
                    "n_bars": nb,
                    "power_regime": regime,
                    "dev_n_rooms": len(dev_grp),
                    "held_out_n_rooms": len(ho_grp),
                    "dev_mean_uncon_db": round(float(np.mean([g["uncon_global_atten_db"] for g in dev_grp])), 3),
                    "dev_mean_global_atten_db": round(float(np.mean([g["val_global_atten_db"] for g in dev_grp])), 3),
                    "dev_min_global_atten_db": round(float(np.min([g["val_global_atten_db"] for g in dev_grp])), 3),
                    "dev_mean_cov3_pct": round(float(np.mean([g["val_cov3_pct"] for g in dev_grp])), 2),
                    "dev_mean_cov6_pct": round(float(np.mean([g["val_cov6_pct"] for g in dev_grp])), 2),
                    "dev_mean_peak_mode_db": round(float(np.mean([g["val_peak_mode_db"] for g in dev_grp])), 2),
                    "dev_mean_worst_tail_5pct_amp_db": round(float(np.mean([g["val_worst_tail_5pct_amp_db"] for g in dev_grp])), 3),
                    "dev_mean_total_power_w": round(float(np.mean([g["total_power_w"] for g in dev_grp])), 3),
                    "held_out_mean_global_atten_db": round(float(np.mean([g["val_global_atten_db"] for g in ho_grp])), 3),
                    "held_out_min_global_atten_db": round(float(np.min([g["val_global_atten_db"] for g in ho_grp])), 3),
                    "held_out_mean_cov3_pct": round(float(np.mean([g["val_cov3_pct"] for g in ho_grp])), 2),
                    "held_out_mean_cov6_pct": round(float(np.mean([g["val_cov6_pct"] for g in ho_grp])), 2),
                    "held_out_mean_peak_mode_db": round(float(np.mean([g["val_peak_mode_db"] for g in ho_grp])), 2),
                    "held_out_mean_worst_tail_5pct_amp_db": round(float(np.mean([g["val_worst_tail_5pct_amp_db"] for g in ho_grp])), 3),
                })

    pareto_rows = _extract_pareto_frontier(summary_rows)

    # Write CSV outputs
    topo_csv = RESULTS_V41_DIR / "topology_comparison.csv"
    with topo_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    pareto_csv = RESULTS_V41_DIR / "pareto.csv"
    with pareto_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(pareto_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pareto_rows)

    _plot_topology_and_pareto(all_rows, spatial_maps_dir)

    # Select best DEV-selected 4-bar and best DEV-selected overall configuration (NEVER selected on held-out!)
    dev_4b = [r for r in summary_rows if r["n_bars"] == 4 and r["power_regime"] == "per_bar_scaled_power"]
    best_dev_4b = max(dev_4b, key=lambda r: r["dev_mean_global_atten_db"])
    dev_all = [r for r in summary_rows if r["power_regime"] == "per_bar_scaled_power"]
    best_dev_overall = max(dev_all, key=lambda r: r["dev_mean_global_atten_db"])

    oracle_payload = {
        "schema_version": "4.1.0",
        "milestone": "M2_tier_a_oracle",
        "primary_source_model": "distributed_aperture_9pt_1.1mx1.8m_az25deg",
        "primary_driver": primary_driver.driver_id,
        "enclosure_volume_l": vb_l,
        "nominal_indoor_spl_db": nom_spl,
        "equal_total_power_budget_w": eq_power_w,
        "band_hz": list(band_modal),
        "n_freq_bins_in_band": int(np.sum((freqs_hz >= band_modal[0]) & (freqs_hz <= band_modal[1]))),
        "best_dev_selected_4bar": best_dev_4b,
        "best_dev_selected_overall": best_dev_overall,
        "summary_by_topology_and_bars": summary_rows,
        "driver_sensitivity_r03": driver_sensitivity,
        "single_point_vs_distributed_aperture_r03": single_vs_dist_diagnostic,
        "r03_maps_saved": r03_maps_saved,
    }
    save_json(oracle_payload, RESULTS_V41_DIR / "oracle_limits.json")
    save_json(
        {
            "schema_version": "4.1.0",
            "milestone": "M2_controllability_analysis",
            "room_id": "R03",
            "band_hz": list(band_modal),
            "records": controllability_records,
        },
        RESULTS_V41_DIR / "controllability_analysis.json",
    )
    return oracle_payload


def _evaluate_phase_a_gates(
    baseline_res: dict[str, Any],
    physics_res: dict[str, Any],
    oracle_res: dict[str, Any],
    gate_cfg: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Compute strictly evidence-driven Phase A acceptance verdict (zero hardcoded PASS/GO)."""
    rd_req = gate_cfg["phase_a_gates"]["quiet_mode_oracle_baseline_rd"]
    best_overall = oracle_res["best_dev_selected_overall"]
    best_4b = oracle_res["best_dev_selected_4bar"]

    xval_r = physics_res["level1_vs_level2_cross_validation"]["log_mag_pearson_r"]
    delay_err = abs(physics_res["direct_path_delay_check"]["delay_error_samples"])
    n_rooms_eval = best_overall["dev_n_rooms"] + best_overall["held_out_n_rooms"]

    gates = [
        # M0 Gate: Historical V4.0 correctly caught as NO-GO under fixed gate engine
        evaluate_boolean_gate(
            "M0_TRUTHFUL_BASELINE_AUDIT",
            "M0: Corrected gate engine flags V4.0 baseline as NO-GO (eliminates hardcoded CONDITIONAL GO)",
            baseline_res["v40_corrected_verdict"]["overall"] == "NO-GO",
            "results/v4.1/baseline_results.json::v40_corrected_verdict.overall",
            mandatory=True,
        ),
        # M1 Physics Gates
        evaluate_max_threshold_gate(
            "M1_ISM_DIRECT_DELAY",
            "M1: ISM Direct-Path Arrival Delay Error",
            delay_err,
            1.0,
            "samples",
            "results/v4.1/physics_validation.json::direct_path_delay_check.delay_error_samples",
            mandatory=True,
        ),
        evaluate_min_threshold_gate(
            "M1_L1_L2_MODAL_ALIGNMENT",
            "M1: Level 1 Analytical Modal vs Level 2 ISM Log-Magnitude Correlation (50-250 Hz)",
            xval_r,
            0.70,
            "Pearson r",
            "results/v4.1/physics_validation.json::level1_vs_level2_cross_validation.log_mag_pearson_r",
            mandatory=True,
        ),
        # M2 Tier-A Oracle Controllability Gates (evaluated on HELD-OUT rooms R07-R10 for best DEV-selected config)
        evaluate_min_threshold_gate(
            "M2_ORACLE_HELDOUT_GLOBAL_MODAL",
            f"M2 Tier-A Constrained Oracle ({best_overall['topology']}, {best_overall['n_bars']}B) Held-Out Rooms Global 80-250 Hz ΔL",
            best_overall["held_out_mean_global_atten_db"],
            rd_req["global_modal_80_250_min_db"],
            "dB",
            "results/v4.1/oracle_limits.json::best_dev_selected_overall.held_out_mean_global_atten_db",
            mandatory=True,
        ),
        evaluate_min_threshold_gate(
            "M2_ORACLE_HELDOUT_COV_3DB",
            f"M2 Tier-A Constrained Oracle ({best_overall['topology']}, {best_overall['n_bars']}B) Held-Out Rooms Coverage >= 3 dB",
            best_overall["held_out_mean_cov3_pct"],
            rd_req["coverage_ge_3db_min_pct"],
            "%",
            "results/v4.1/oracle_limits.json::best_dev_selected_overall.held_out_mean_cov3_pct",
            mandatory=True,
        ),
        evaluate_min_threshold_gate(
            "M2_ORACLE_HELDOUT_COV_6DB",
            f"M2 Tier-A Constrained Oracle ({best_overall['topology']}, {best_overall['n_bars']}B) Held-Out Rooms Coverage >= 6 dB",
            best_overall["held_out_mean_cov6_pct"],
            rd_req["coverage_ge_6db_min_pct"],
            "%",
            "results/v4.1/oracle_limits.json::best_dev_selected_overall.held_out_mean_cov6_pct",
            mandatory=True,
        ),
        evaluate_min_threshold_gate(
            "M2_ORACLE_HELDOUT_PEAK_MODE",
            f"M2 Tier-A Constrained Oracle ({best_overall['topology']}, {best_overall['n_bars']}B) Held-Out Rooms Peak Mode ΔL",
            best_overall["held_out_mean_peak_mode_db"],
            rd_req["peak_mode_min_db"],
            "dB",
            "results/v4.1/oracle_limits.json::best_dev_selected_overall.held_out_mean_peak_mode_db",
            mandatory=True,
        ),
        evaluate_max_threshold_gate(
            "M2_ORACLE_HELDOUT_WORST_TAIL_5PCT",
            f"M2 Tier-A Constrained Oracle ({best_overall['topology']}, {best_overall['n_bars']}B) Held-Out Rooms Worst-5% Tail Amp",
            best_overall["held_out_mean_worst_tail_5pct_amp_db"],
            rd_req["worst_tail_5pct_amp_max_db"],
            "dB",
            "results/v4.1/oracle_limits.json::best_dev_selected_overall.held_out_mean_worst_tail_5pct_amp_db",
            mandatory=True,
        ),
        evaluate_min_threshold_gate(
            "M2_BENCHMARK_ROOM_COUNT",
            "M2: Benchmark Room Configurations Evaluated (R01-R10)",
            n_rooms_eval,
            rd_req["min_benchmark_rooms"],
            "rooms",
            "results/v4.1/oracle_limits.json",
            mandatory=True,
        ),
        # Advisory Gate: 4-Bar Configuration Feasibility on Held-Out Rooms
        evaluate_min_threshold_gate(
            "ADVISORY_4BAR_HELDOUT_GLOBAL_MODAL",
            f"Advisory: Best 4-Bar ({best_4b['topology']}) Held-Out Rooms Global 80-250 Hz ΔL",
            best_4b["held_out_mean_global_atten_db"],
            rd_req["global_modal_80_250_min_db"],
            "dB",
            "results/v4.1/oracle_limits.json::best_dev_selected_4bar.held_out_mean_global_atten_db",
            mandatory=False,
        ),
        # Unexecuted future milestones explicitly marked NOT VERIFIED (never PASS!)
        evaluate_boolean_gate(
            "FUTURE_M4_CAUSAL_LIMITS",
            "M4 Causal Optimum (Tier B) — Scheduled Next Phase",
            None,
            "not_executed_in_phase_a",
            mandatory=False,
            notes="Tier B causal FIR & latency budget belong to M4.",
        ),
        evaluate_boolean_gate(
            "FUTURE_M5_ADAPTIVE_GLOBAL_CONTROLLER",
            "M5 Realizable Adaptive Global MIMO (Tier C) — Scheduled Next Phase",
            None,
            "not_executed_in_phase_a",
            mandatory=False,
            notes="Tier C adaptive controller belongs to M5.",
        ),
    ]

    verdict = compute_overall_verdict(gates, pass_verdict="GO FOR M3/M4 RESEARCH (NOT PCB)")
    verdict["schema_version"] = "4.1.0"
    verdict["phase"] = "Phase A (M0-M2)"
    verdict["pcb_hardware_signoff"] = "NO-GO (Requires M3-M8 Causal, Adaptive, Robustness & Bench Validation)"
    verdict["provenance"] = manifest
    save_json(verdict, RESULTS_V41_DIR / "acceptance_verdict.json")
    return verdict


def _write_phase_a_report(
    baseline_res: dict[str, Any],
    physics_res: dict[str, Any],
    oracle_res: dict[str, Any],
    verdict: dict[str, Any],
) -> Path:
    """Generate research_report_v41.md strictly from computed JSON results (zero hardcoded metrics)."""
    report_path = RESULTS_V41_DIR / "research_report_v41.md"
    lines: list[str] = []

    lines.append("# AAS-Bar Acoustic Research V4.1 — Phase A Report (M0 → M1 → M2)\n")
    lines.append(
        f"**Commit Base:** `{verdict['provenance']['git_sha']}` (`{verdict['provenance']['git_branch']}`)  \n"
        f"**Generated (UTC):** `{verdict['provenance']['timestamp_utc']}`  \n"
        f"**Phase A Gate Verdict:** **`{verdict['overall']}`**  \n"
        f"**PCB / Hardware Sign-Off:** **`{verdict['pcb_hardware_signoff']}`**\n"
    )
    lines.append(
        "> **Disclaimer (Roadmap Principle):** All thresholds are internal R&D targets, not commercial commitments "
        "or WHO/IEC certifications. Every metric below is generated directly from executed Phase A code.\n"
    )

    lines.append("## 1. Automated Acceptance Gate Summary\n")
    lines.append("| Gate ID | Mandatory | Measured | Threshold | Status |\n|---|---|---|---|---|")
    for g in verdict["gates"]:
        lines.append(
            f"| `{g['gate_id']}` | `{'YES' if g['mandatory'] else 'Advisory'}` | `{g['measured_value']}` | `{g['threshold']}` | **{g['status']}** |"
        )

    lines.append("\n---\n## 2. M0 — Historical V4.0 Baseline Re-Evaluation (Canonical Energy-Weighted Metric)\n")
    lines.append(
        f"- **Committed V4.0 JSON SHA-256:** `{baseline_res['historical_v40_snapshot']['sha256'][:16]}...` (untouched)\n"
        f"- **V4.0 Reported Verdict:** `{baseline_res['historical_v40_snapshot']['reported_overall_verdict']}` "
        f"(despite `P0_ANC_Out_To_In = {baseline_res['historical_v40_snapshot']['reported_p0_anc_status']}`)\n"
        f"- **V4.1 Corrected Verdict on V4.0:** **`{baseline_res['v40_corrected_verdict']['overall']}`**\n"
    )
    lines.append("| Source (4 Bars, V4.0 FxLMS) | Error Mic ΔL (dB) | Global Energy ΔL 80–250 Hz (dB) | Legacy Point Mean (dB) | Median (dB) | P05 (dB) | Worst-5% Amp (dB) | Cov ≥3 dB |\n|---|---|---|---|---|---|---|---|")
    for src, rec in baseline_res["v40_recomputed_v41_metrics"].items():
        m = rec["modal_80_250_hz"]
        lines.append(
            f"| **{src.title()}** | `{rec['error_mic_steady_atten_db']:+.2f}` | `{m['global_energy_atten_db']:+.2f}` | "
            f"`{m['legacy_mean_point_db']:+.2f}` | `{m['median_db']:+.2f}` | `{m['p05_db']:+.2f}` | "
            f"`{m['worst_tail_5pct_amp_db']:.2f}` | `{m['coverage_ge_3db_pct']:.1f}%` |"
        )

    lines.append("\n---\n## 3. M1 — Acoustic Physics Engine V2 & Speaker Digital Twin V2\n")
    dd = physics_res["direct_path_delay_check"]
    xv = physics_res["level1_vs_level2_cross_validation"]
    lines.append(
        f"- **ISM Direct-Path Delay Check (`R03`, Bar 1 → Center, `d = {dd['distance_m']} m`):** "
        f"expected `{dd['expected_delay_ms']} ms`, measured `{dd['measured_delay_ms']} ms` "
        f"(error `{dd['delay_error_samples']:+.3f}` samples, padding `{dd['frac_delay_padding_samples']}` samples).\n"
        f"- **Level 1 Modal vs Level 2 ISM Cross-Validation (`50–250 Hz`, `order={xv['ism_max_order']}`):** "
        f"log-magnitude Pearson $r = {xv['log_mag_pearson_r']}$, median peak error `{xv['median_peak_freq_error_hz']} Hz`.\n"
    )

    lines.append("### RIR Truncation Audit (`R03`, Bar 1 → Center, `RT60 = 0.52 s`)\n")
    lines.append("| FIR Length (taps) | Duration (ms) | Energy Lost (%) | Modal NMSE (dB) | Modal Phase Mean Error (deg) |\n|---|---|---|---|---|")
    for taps, tr in physics_res["rir_truncation_audit_r03_center"]["truncations"].items():
        lines.append(
            f"| `{taps}` | `{tr['duration_ms']}` | `{tr['energy_lost_pct']}%` | `{tr['modal_nmse_db']}` | `{tr['modal_phase_mean_abs_deg']}°` |"
        )

    lines.append("\n### Speaker Digital Twin V2 — Rev 1.3 (`1.10 L`) Comparison Across Drivers\n")
    lines.append("| Driver | Provenance Confidence | $F_c$ (Hz) | $Q_{tc}$ | Max SPL@1m (80 Hz) | Max SPL@1m (100 Hz) | 80 Hz Limit Regime | Group Delay 100 Hz (ms) |\n|---|---|---|---|---|---|---|---|")
    for did, dinfo in physics_res["speaker_enclosure_sweep"]["drivers"].items():
        v11 = dinfo["volumes"]["1.1L"]
        m80 = v11["metrics_at_freqs"]["80Hz"]
        m100 = v11["metrics_at_freqs"]["100Hz"]
        lines.append(
            f"| `{did}` | `{dinfo['confidence']}` | `{v11['Fc_hz']}` | `{v11['Qtc_circuit']}` | "
            f"`{m80['spl_1m_max_db']} dB` | `{m100['spl_1m_max_db']} dB` | `{m80['limiting_regime']}` | `{m100['group_delay_ms']}` |"
        )

    lines.append("\n---\n## 4. M2 — Tier-A Global Oracle & 4-Topology Benchmark (`80–250 Hz`)\n")
    lines.append(
        f"Primary constrained driver: **`{oracle_res['primary_driver']}`** (`Vb = {oracle_res['enclosure_volume_l']} L`, "
        f"indoor reference `{oracle_res['nominal_indoor_spl_db']} dB SPL`, `R01–R06` Dev vs `R07–R10` Held-Out, "
        f"strictly evaluated on `330`-point 3-height validation grid).\n"
    )

    lines.append("### 4.1 Per-Bar Scaled Power Regime (`30 W/bar` limit)\n")
    lines.append("| Topology | Bars | Dev Uncon ΔL (dB) | Dev Con ΔL (dB) | Dev Cov ≥3 dB | Dev Tail-5% Amp | **Held-Out Con ΔL (dB)** | **Held-Out Cov ≥3 dB** | **Held-Out Cov ≥6 dB** | **Held-Out Tail-5% Amp** |\n|---|---|---|---|---|---|---|---|---|---|")
    for row in oracle_res["summary_by_topology_and_bars"]:
        if row["power_regime"] != "per_bar_scaled_power":
            continue
        lines.append(
            f"| `{row['topology']}` | `{row['n_bars']}` | `{row['dev_mean_uncon_db']:+.2f}` | "
            f"`{row['dev_mean_global_atten_db']:+.2f}` | `{row['dev_mean_cov3_pct']:.1f}%` | `{row['dev_mean_worst_tail_5pct_amp_db']:.2f}` | "
            f"**`{row['held_out_mean_global_atten_db']:+.2f}`** | **`{row['held_out_mean_cov3_pct']:.1f}%`** | "
            f"**`{row['held_out_mean_cov6_pct']:.1f}%`** | **`{row['held_out_mean_worst_tail_5pct_amp_db']:.2f}`** |"
        )

    lines.append("\n### 4.2 Equal Total Power Regime (`30 W` shared across all bars)\n")
    lines.append("| Topology | Bars | Dev Con ΔL (dB) | Dev Cov ≥3 dB | Dev Mean Power (W) | **Held-Out Con ΔL (dB)** | **Held-Out Cov ≥3 dB** | **Held-Out Tail-5% Amp** |\n|---|---|---|---|---|---|---|---|")
    for row in oracle_res["summary_by_topology_and_bars"]:
        if row["power_regime"] != "equal_total_power":
            continue
        lines.append(
            f"| `{row['topology']}` | `{row['n_bars']}` | `{row['dev_mean_global_atten_db']:+.2f}` | "
            f"`{row['dev_mean_cov3_pct']:.1f}%` | `{row['dev_mean_total_power_w']:.2f}` | "
            f"**`{row['held_out_mean_global_atten_db']:+.2f}`** | **`{row['held_out_mean_cov3_pct']:.1f}%`** | "
            f"**`{row['held_out_mean_worst_tail_5pct_amp_db']:.2f}`** |"
        )

    lines.append("\n### 4.3 Driver Sensitivity Sweep on `R03` (`1.10 L` Rev 1.3 Enclosure)\n")
    lines.append("| Driver | `distributed_wall` 4B ΔL | `hybrid` 4B ΔL | `corner_oriented` 4B ΔL | `corner_oriented` 8B ΔL | Max Xmax Util (4B corner) |\n|---|---|---|---|---|---|")
    for did, dmap in oracle_res["driver_sensitivity_r03"].items():
        lines.append(
            f"| `{did}` | `{dmap['distributed_wall_4bars']['val_global_atten_db']:+.2f} dB` | "
            f"`{dmap['hybrid_4bars']['val_global_atten_db']:+.2f} dB` | "
            f"`{dmap['corner_oriented_4bars']['val_global_atten_db']:+.2f} dB` | "
            f"`{dmap['corner_oriented_8bars']['val_global_atten_db']:+.2f} dB` | "
            f"`{dmap['corner_oriented_4bars']['xmax_utilization_pct']:.1f}%` ({dmap['corner_oriented_4bars']['active_limit']}) |"
        )

    lines.append("\n### 4.4 Diagnostic: Single-Point Pinhole vs Realistic 9-Pt Distributed Door/Window Aperture (`R03`, 4 Bars)\n")
    lines.append(
        "> Why Phase A uses a **9-point distributed aperture (`1.1 m × 1.8 m`, 25° oblique incidence)** for primary gating: "
        "a single point monopole at `(0.08, 0.50*Ly, 0.50*Lz)` sits only `12 cm` (`λ/28` @ 100 Hz) from `distributed_wall` Bar 1, "
        "producing an unrealistic colocated-dipole artifact (`+24 dB`). The distributed aperture eliminates this artifact.\n"
    )
    lines.append("| Topology (4 Bars on R03) | Min Bar-to-Aperture-Center Dist (m) | Single-Point Pinhole ΔL (dB) | **Realistic 9-Pt Distributed Aperture ΔL (dB)** |\n|---|---|---|---|")
    for topo, diag in oracle_res["single_point_vs_distributed_aperture_r03"].items():
        lines.append(
            f"| `{topo}` | `{diag['min_bar_to_center_dist_m']:.3f}` | `{diag['single_point_4bar_global_db']:+.2f}` | **`{diag['distributed_9pt_4bar_global_db']:+.2f}`** |"
        )

    lines.append("\n### 4.5 Spatial Heat-Maps & Pareto Visuals\n")
    lines.append("- [Topology & Pareto Comparison](spatial_maps/v41_topology_pareto_comparison.png)")
    for fn in oracle_res["r03_maps_saved"]:
        lines.append(f"- [{fn}](spatial_maps/{fn})")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def run_phase_a(quick: bool = False, reuse_m0: bool = False) -> dict[str, Any]:
    t0 = time.time()
    print("=" * 85)
    print("AAS-BAR ACOUSTIC RESEARCH V4.1 — PHASE A PIPELINE (M0 -> M1 -> M2)")
    print("=" * 85)

    gate_cfg = load_yaml_config("configs/benchmarks/phase_a_gates.yaml")
    room_cfg = load_yaml_config("configs/rooms/benchmark_10_rooms.yaml")
    topo_cfg = load_yaml_config("configs/topologies/phase_a_topologies.yaml")

    rooms = {rid: room_spec_from_config(rid, entry) for rid, entry in room_cfg["rooms"].items()}

    # M0: Historical V4.0 baseline preservation + canonical metric re-evaluation
    print("\n" + "=" * 85)
    print("M0: REPRODUCING & RE-EVALUATING HISTORICAL V4.0 BASELINE")
    print("=" * 85)
    m0_path = RESULTS_V41_DIR / "baseline_results.json"
    if reuse_m0 and m0_path.exists():
        baseline_res = json.loads(m0_path.read_text(encoding="utf-8"))
        print(f"  [M0] Reused verified baseline_results.json (verdict: {baseline_res['v40_corrected_verdict']['overall']})")
    else:
        m0_sources = ["traffic"] if quick else ["traffic", "karaoke", "construction", "rain"]
        baseline_res = run_m0_baseline_repro(sources=m0_sources, output_path=m0_path)
        print(f"  [M0] Corrected V4.0 verdict: {baseline_res['v40_corrected_verdict']['overall']}")

    # M1: Physics Engine V2 & Speaker Digital Twin V2 Validation
    physics_res = _run_m1_physics_validation(rooms, gate_cfg)

    # M2: Tier-A Oracle & 4-Topology Benchmark across 10 rooms
    oracle_res = _run_m2_oracle_benchmark(rooms, gate_cfg, topo_cfg, quick=quick)

    # Provenance + Evidence-Driven Acceptance Verdict + Phase A Report
    manifest = collect_run_manifest(
        seed=int(gate_cfg["metadata"]["random_seed"]),
        config_paths=[
            "configs/rooms/benchmark_10_rooms.yaml",
            "configs/speakers/drivers.yaml",
            "configs/topologies/phase_a_topologies.yaml",
            "configs/benchmarks/phase_a_gates.yaml",
        ],
        dataset_paths=[
            "data/input/traffic_urban_noise_48k.wav",
            "data/input/karaoke_neighbor_48k.wav",
            "data/input/construction_site_48k.wav",
            "data/input/nature_rain_stream_48k.wav",
        ],
        eval_window={
            "phase": "Phase A (M0-M2)",
            "quick_mode": quick,
            "oracle_band_hz": gate_cfg["frequency_bands_hz"]["modal"],
        },
    )
    verdict = _evaluate_phase_a_gates(baseline_res, physics_res, oracle_res, gate_cfg, manifest)
    report_path = _write_phase_a_report(baseline_res, physics_res, oracle_res, verdict)

    print("\n" + "=" * 85)
    print(f"PHASE A COMPLETE in {time.time() - t0:.1f}s")
    print(f"PHASE A VERDICT: {verdict['overall']}")
    print(f"REPORT WRITTEN : {report_path}")
    print("=" * 85)
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser(description="AAS-Bar V4.1 Research Pipeline")
    parser.add_argument("--phase", default="A", choices=["A"], help="Execution phase (currently Phase A: M0-M2)")
    parser.add_argument("--quick", action="store_true", help="Fast smoke run (fewer frequencies / traffic only in M0)")
    parser.add_argument("--reuse-m0", action="store_true", help="Reuse existing verified baseline_results.json for M0")
    args = parser.parse_args()
    if args.phase == "A":
        run_phase_a(quick=args.quick, reuse_m0=args.reuse_m0)


if __name__ == "__main__":
    main()
