"""
pareto_frontier.py
Phase F (M3) — 3-Tier Architecture Pareto Frontier Synthesis & Embedded DSP Feasibility.

Aggregates verified results across EXP-02, EXP-03, F1, F2, F3, and F4 into a strictly
tier-separated Pareto frontier (`SPEC.md` §5 M3.2):
  1. `MATHEMATICAL_UPPER_BOUND` (`TIER_O_ORACLE_BOUND` — noncausal mathematical ceiling;
     explicitly scoped via `OracleScopeMetadata`, NEVER mixed onto causal Pareto curves).
  2. `PHYSICALLY_PLAUSIBLE_RESEARCH` (causal `TIER_S_OFFLINE_SIM` / `TIER_CL_CLOSED_LOOP`,
     100% `[0, N)` SI-verified, `<= 128 ch`).
  3. `POTENTIAL_ENGINEERING_PROTOTYPE` (causal `TIER_S` / `TIER_CL`, 100% `[0, N)` SI-verified,
     mechanically realizable `<= 48 ch`, embedded DSP feasible via M6.3 analytical workload
     & documented MCU/DSP family comparison, with `HARDWARE_MCU_TIMING = NOT_VERIFIED` and
     `chipset_locked = False`).

Outputs (`results/v5.0/phase_f/architecture_pareto/`):
  - `pareto_frontier_tiers.csv`
  - `pareto_summary.json`
  - `pareto_frontier.png`
  - `manifest.json`
  - `artifact_hashes.json`
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil

from src.evaluation.reproducibility import collect_run_manifest
from src.phase_f.control.paired_mc_controllers import (
    HARDWARE_MCU_TIMING,
    build_documented_mcu_dsp_comparison,
    compute_exact_dsp_workload_and_memory,
)
from src.phase_f.eval.pro3_protocol_audit import (
    PRO3_ACTIVE_ONLY_STATUS,
    run_pro3_protocol_audit,
)
from src.phase_f.integrity.reporting_schema import BenchmarkTier
from src.utils.env_setup import configure_e_drive_env, enforce_torch_single_thread


REPO_ROOT: Path = Path(__file__).resolve().parents[3]
PARETO_SEED: int = 20261216
PARETO_PROTOCOL_VERSION: str = "v5.0_m3_pareto_rev1"
PRIORITY_BANDS: tuple[str, ...] = ("30-80", "80-250", "250-500", "500-1000")

PARETO_TIERS: tuple[str, ...] = (
    "MATHEMATICAL_UPPER_BOUND",
    "PHYSICALLY_PLAUSIBLE_RESEARCH",
    "POTENTIAL_ENGINEERING_PROTOTYPE",
)

# Exact actuator & reference channel counts by architecture/config ID across EXP-02..F4
ARCH_CHANNEL_CATALOG: dict[str, dict[str, Any]] = {
    # EXP-02
    "H1_single_plane_monopole": {"n_channels": 24, "n_refs": 4, "mechanically_realizable": True, "driver_note": "24x ND91-4"},
    "H2_dual_plane_huygens": {"n_channels": 32, "n_refs": 4, "mechanically_realizable": True, "driver_note": "32x ND91-4 dual-plane"},
    "H3_monopole_dipole_basis": {"n_channels": 32, "n_refs": 4, "mechanically_realizable": True, "driver_note": "16+16 monopole-dipole"},
    "H4_pressure_velocity_pv": {"n_channels": 24, "n_refs": 4, "mechanically_realizable": True, "driver_note": "24x ND65-4 p-v_n cells"},
    "H5_modal_radiation_basis": {"n_channels": 24, "n_refs": 4, "mechanically_realizable": True, "driver_note": "24x ND91-4 top-12 modal"},
    "H6_multilayer_impedance_cavity": {"n_channels": 24, "n_refs": 4, "mechanically_realizable": True, "driver_note": "12 cavity + 12 impedance"},
    "H7_transmission_mode_svd": {"n_channels": 24, "n_refs": 4, "mechanically_realizable": True, "driver_note": "24x ND91-4 top-8 SVD"},
    "H8_structural_acoustic_hybrid": {"n_channels": 24, "n_refs": 4, "mechanically_realizable": False, "driver_note": "8x DAEX32EP-4 (Xmax NOT_VERIFIED) + 16x ND65-4"},
    # EXP-03
    "Arch_A_boundary_field_first": {"n_channels": 24, "n_refs": 4, "mechanically_realizable": True, "driver_note": "24x ND91-4 frame"},
    "Arch_B_impedance_field_first": {"n_channels": 24, "n_refs": 4, "mechanically_realizable": True, "driver_note": "24x ND65-4 field-first"},
    "Arch_C_single_plane_tx_first": {"n_channels": 24, "n_refs": 4, "mechanically_realizable": True, "driver_note": "24x ND65-4 tx-first"},
    "Arch_D_dual_plane_huygens_tx_first": {"n_channels": 32, "n_refs": 4, "mechanically_realizable": True, "driver_note": "32x ND91-4 dual-plane"},
    "Arch_E_hybrid_tx_plus_lf_trim": {"n_channels": 32, "n_refs": 4, "mechanically_realizable": True, "driver_note": "24x ND65-4 + 8x ND91-4 trim"},
    "Arch_F_multisurface_volumetric_hybrid": {"n_channels": 36, "n_refs": 4, "mechanically_realizable": True, "driver_note": "24x ND65-4 + 4 flank + 8 trim"},
    # F1
    "F1_L1_archC_24ch_si": {"n_channels": 24, "n_refs": 4, "mechanically_realizable": True, "driver_note": "24x ND65-4 p-v_n"},
    "F1_L2_archD_32ch_si": {"n_channels": 32, "n_refs": 4, "mechanically_realizable": True, "driver_note": "32x ND91-4 dual-plane"},
    "F1_L3_dense_48ch_si": {"n_channels": 48, "n_refs": 4, "mechanically_realizable": True, "driver_note": "48x ND91-4 dense dual-plane"},
    "F1_L4_dense_96ch_si": {"n_channels": 96, "n_refs": 4, "mechanically_realizable": False, "driver_note": "96x ND91-4 dense research lattice"},
    "F1_L4_dense_96ch_uncon": {"n_channels": 96, "n_refs": 4, "mechanically_realizable": False, "driver_note": "96x unconstrained mathematical bound"},
    # F2
    "F2_L1_local_pv_cell": {"n_channels": 24, "n_refs": 4, "mechanically_realizable": True, "driver_note": "24x ND65-4 L1"},
    "F2_L1_L2_aperture_mode_coord": {"n_channels": 48, "n_refs": 4, "mechanically_realizable": True, "driver_note": "24x ND65-4 + 24x ND91-4 L1+L2"},
    "F2_L1_L2_L3_hierarchical": {"n_channels": 56, "n_refs": 4, "mechanically_realizable": False, "driver_note": "48 aperture + 8 LF perimeter (>48ch)"},
    # F3
    "F3_single_aperture_archD": {"n_channels": 32, "n_refs": 4, "mechanically_realizable": True, "driver_note": "32x ND91-4"},
    "F3_archE_tx_plus_lf_trim": {"n_channels": 40, "n_refs": 4, "mechanically_realizable": True, "driver_note": "32x aperture + 8x trim"},
    "F3_archF_multisurface_observed": {"n_channels": 44, "n_refs": 7, "mechanically_realizable": True, "driver_note": "32x aperture + 4 flank + 8 trim (7 refs)"},
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _infer_channel_info(arch_id: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    if arch_id in ARCH_CHANNEL_CATALOG:
        return dict(ARCH_CHANNEL_CATALOG[arch_id])
    # Fallback from OracleScopeMetadata or naming
    for r in rows:
        raw_sc = r.get("oracle_scope")
        if raw_sc:
            try:
                sc = json.loads(raw_sc) if isinstance(raw_sc, str) else raw_sc
                n_ch = int(sc.get("n_channels", 44))
                n_ref = int(sc.get("n_refs", 4))
                return {
                    "n_channels": n_ch,
                    "n_refs": n_ref,
                    "mechanically_realizable": n_ch <= 48,
                    "driver_note": f"{n_ch}ch inferred from oracle_scope",
                }
            except Exception:
                pass
    # F4 default multi-surface observed (Arch_F 44 ch or 56 ch)
    if "archF" in arch_id or "F4" in arch_id or "HIERARCHICAL" in arch_id.upper():
        return {"n_channels": 44, "n_refs": 7, "mechanically_realizable": True, "driver_note": "44ch F4 hierarchical multi-surface"}
    return {"n_channels": 32, "n_refs": 4, "mechanically_realizable": True, "driver_note": "32ch default"}


def _evaluate_embedded_dsp_profile(n_channels: int, n_refs: int) -> dict[str, Any]:
    """
    Compute exact M6.3 analytical DSP workload for BOTH:
      (a) Full centralized dense M6.3 RLS (`B=n_channels`, `M_v=60`), and
      (b) Distributed 8-ch hierarchical/banked cell DSP (`B_bank=min(n_channels, 8)`, `R_bank=min(n_refs, 4)`),
          computing documented MCU/DSP family utilization (`ADSP-21569`, `i.MX RT1170`, etc.).
    Strictly preserves `chipset_locked=False` and `HARDWARE_MCU_TIMING=NOT_VERIFIED`.
    """
    wl_central = compute_exact_dsp_workload_and_memory(
        B=int(n_channels),
        R=int(n_refs),
        E=16,
        M_v=60,
        L_w=48,
        L_rir=160,
        L_rmt=48,
        fs_hz=4800,
        k_io=2,
        bg_chunk=64,
        update_stride=128,
        bytes_per_elem=4,
        partitioned_conv=True,
    )
    n_banks = max(1, int(np.ceil(float(n_channels) / 8.0)))
    wl_bank = compute_exact_dsp_workload_and_memory(
        B=min(int(n_channels), 8),
        R=min(int(n_refs), 4),
        E=4,
        M_v=16,
        L_w=48,
        L_rir=128,
        L_rmt=48,
        fs_hz=4800,
        k_io=2,
        bg_chunk=64,
        update_stride=128,
        bytes_per_elem=4,
        partitioned_conv=True,
    )
    mcu_cmp = build_documented_mcu_dsp_comparison(wl_bank)
    feasible_families = [
        m["family"]
        for m in mcu_cmp
        if float(m["projected_sram_util_pct"]) <= 95.0 and float(m["projected_total_cpu_pct"]) <= 90.0
    ]
    return {
        "fg_mmacs_per_s": float(wl_central["fg_mmacs_per_s"]),
        "total_mmacs_per_s": float(wl_bank["total_mmacs_per_s"]),
        "total_sram_kb": float(wl_bank["total_sram_kb"]),
        "centralized_rls_mmacs_per_s": float(wl_central["total_mmacs_per_s"]),
        "centralized_rls_sram_kb": float(wl_central["total_sram_kb"]),
        "n_distributed_8ch_dsp_banks": n_banks,
        "embedded_dsp_feasible": bool(len(feasible_families) > 0 and int(n_channels) <= 48),
        "feasible_documented_families": feasible_families,
        "chipset_locked": False,
        "hardware_timing_status": HARDWARE_MCU_TIMING,
    }


def _mark_pareto_nondominated(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Compute non-dominated Pareto front WITHIN a single Pareto tier independently.
    Objective: minimize `n_channels`, maximize `mean_80_250_dl_db`, maximize `mean_priority_4band_dl_db`,
    and minimize `max_worst_p05_amp_db` (clamped at 0 if <= 0).
    """
    for idx, a in enumerate(entries):
        dominated = False
        for jdx, b in enumerate(entries):
            if idx == jdx:
                continue
            b_le_ch = int(b["n_channels"]) <= int(a["n_channels"])
            b_ge_80 = float(b["mean_80_250_dl_db"]) >= float(a["mean_80_250_dl_db"]) - 1e-9
            b_ge_4b = float(b["mean_priority_4band_dl_db"]) >= float(a["mean_priority_4band_dl_db"]) - 1e-9
            b_le_p05 = max(0.0, float(b["max_worst_p05_amp_db"])) <= max(0.0, float(a["max_worst_p05_amp_db"])) + 1e-9
            strict = (
                int(b["n_channels"]) < int(a["n_channels"])
                or float(b["mean_80_250_dl_db"]) > float(a["mean_80_250_dl_db"]) + 1e-6
                or float(b["mean_priority_4band_dl_db"]) > float(a["mean_priority_4band_dl_db"]) + 1e-6
                or max(0.0, float(b["max_worst_p05_amp_db"])) < max(0.0, float(a["max_worst_p05_amp_db"])) - 1e-6
            )
            if b_le_ch and b_ge_80 and b_ge_4b and b_le_p05 and strict:
                dominated = True
                break
        a["is_pareto_nondominated"] = not dominated
    return entries


def build_pareto_frontier_entries(results_root: Path | None = None) -> list[dict[str, Any]]:
    """
    Aggregate `(source_stage, architecture_id, controller_version, benchmark_tier)` entries
    across `exp02`, `exp03`, `f1`, `f2`, `f3`, and `f4` into strictly separated 3-tier Pareto rows.
    """
    root = results_root or (REPO_ROOT / "results" / "v5.0" / "phase_f")
    f4_csv = root / "f4_occupied_room" / "f4_results.csv"
    if not f4_csv.is_file():
        f4_csv = root / "f4_occupied_room" / "f4_streaming_results.csv"
    sources = [
        ("EXP-02", root / "exp02_huygens_feasibility" / "exp02_huygens_basis.csv"),
        ("EXP-03", root / "exp03_matched_architectures" / "exp03_matched_results.csv"),
        ("F1", root / "f1_single_path" / "f1_results.csv"),
        ("F2", root / "f2_active_interface" / "f2_results.csv"),
        ("F3", root / "f3_multisurface" / "f3_results.csv"),
        ("F4", f4_csv),
    ]

    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for stage_lbl, csv_p in sources:
        if not csv_p.is_file():
            continue
        with csv_p.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                key = (
                    stage_lbl,
                    str(row["architecture_id"]),
                    str(row["controller_version"]),
                    str(row["benchmark_tier"]),
                )
                grouped.setdefault(key, []).append(row)

    entries_by_tier: dict[str, list[dict[str, Any]]] = {t: [] for t in PARETO_TIERS}

    for (stage_lbl, arch_id, ctrl_ver, b_tier), rows in sorted(grouped.items()):
        ch_info = _infer_channel_info(arch_id, rows)
        n_ch = int(ch_info["n_channels"])
        n_refs = int(ch_info["n_refs"])

        band_means: dict[str, float] = {}
        for b_name in PRIORITY_BANDS:
            b_rows = [r for r in rows if r["band_hz"] == b_name]
            if b_rows:
                band_means[b_name] = float(np.mean([float(r["delta_active_global_db"]) for r in b_rows]))
        if not band_means:
            continue

        mean_4b = float(np.mean(list(band_means.values())))
        mean_80_250 = float(band_means.get("80-250", mean_4b))
        mean_30_80 = float(band_means.get("30-80", 0.0))
        mean_250_500 = float(band_means.get("250-500", 0.0))
        mean_500_1000 = float(band_means.get("500-1000", 0.0))
        mean_passive = float(np.mean([float(r["delta_passive_A_to_B_db"]) for r in rows]))
        p_rows = [r for r in rows if r["band_hz"] in PRIORITY_BANDS]
        max_p05 = float(np.max([float(r["worst_p05_amp_db"]) for r in p_rows])) if p_rows else 0.0
        si_pass_pct = 100.0 * float(np.mean([1.0 if str(r["within_full_episode_si_bounds"]) == "True" else 0.0 for r in rows]))
        conv_pass_pct = 100.0 * float(np.mean([1.0 if str(r["execution_status"]) == "PASS" else 0.0 for r in rows]))
        si_status_set = sorted({str(r["si_feasibility_status"]) for r in rows})
        xmax_verified = not any("XMAX_MISSING" in s or "UNCONSTRAINED" in s for s in si_status_set)

        max_dL_des = float(np.max(np.abs([float(r["desired_sound_attenuation_db"]) for r in rows])))
        min_speech_pct = float(np.min([float(r["speech_band_preservation_pct"]) for r in rows]))

        dsp = _evaluate_embedded_dsp_profile(n_ch, n_refs)
        common = {
            "source_stage": stage_lbl,
            "architecture_id": arch_id,
            "controller_version": ctrl_ver,
            "benchmark_tier": b_tier,
            "n_channels": n_ch,
            "n_refs": n_refs,
            "n_rooms": len({str(r["room_id"]) for r in rows}),
            "mean_30_80_dl_db": round(mean_30_80, 4),
            "mean_80_250_dl_db": round(mean_80_250, 4),
            "mean_250_500_dl_db": round(mean_250_500, 4),
            "mean_500_1000_dl_db": round(mean_500_1000, 4),
            "mean_priority_4band_dl_db": round(mean_4b, 4),
            "mean_passive_A_to_B_db": round(mean_passive, 4),
            "max_worst_p05_amp_db": round(max_p05, 4),
            "si_pass_pct": round(si_pass_pct, 2),
            "convergence_pass_pct": round(conv_pass_pct, 2),
            "xmax_verified": xmax_verified,
            "si_feasibility_status": ";".join(si_status_set),
            "max_abs_desired_atten_db": round(max_dL_des, 4),
            "min_speech_preservation_pct": round(min_speech_pct, 3),
            "fg_mmacs_per_s": round(dsp["fg_mmacs_per_s"], 3),
            "total_mmacs_per_s": round(dsp["total_mmacs_per_s"], 3),
            "total_sram_kb": round(dsp["total_sram_kb"], 2),
            "centralized_rls_mmacs_per_s": round(dsp["centralized_rls_mmacs_per_s"], 3),
            "centralized_rls_sram_kb": round(dsp["centralized_rls_sram_kb"], 2),
            "n_distributed_8ch_dsp_banks": dsp["n_distributed_8ch_dsp_banks"],
            "embedded_dsp_feasible": dsp["embedded_dsp_feasible"],
            "feasible_mcu_families": ";".join(dsp["feasible_documented_families"]),
            "hardware_mcu_timing": HARDWARE_MCU_TIMING,
            "chipset_locked": False,
            "pro3_benchmark_status": PRO3_ACTIVE_ONLY_STATUS,
            "driver_note": ch_info["driver_note"],
        }

        if b_tier == BenchmarkTier.TIER_O_ORACLE_BOUND.value:
            entries_by_tier["MATHEMATICAL_UPPER_BOUND"].append(
                {**common, "pareto_tier": "MATHEMATICAL_UPPER_BOUND"}
            )
        else:
            # Causal tiers (`TIER_S_OFFLINE_SIM` & `TIER_CL_CLOSED_LOOP`):
            # Eligible for PHYSICALLY_PLAUSIBLE_RESEARCH if SI-verified (100%), converged (100%), <= 128 ch
            if si_pass_pct >= 100.0 and conv_pass_pct >= 100.0 and n_ch <= 128:
                entries_by_tier["PHYSICALLY_PLAUSIBLE_RESEARCH"].append(
                    {**common, "pareto_tier": "PHYSICALLY_PLAUSIBLE_RESEARCH"}
                )
            # Eligible for POTENTIAL_ENGINEERING_PROTOTYPE if <= 48 ch, mechanically realizable, Xmax verified, DSP feasible
            if (
                si_pass_pct >= 100.0
                and conv_pass_pct >= 100.0
                and n_ch <= 48
                and bool(ch_info["mechanically_realizable"])
                and xmax_verified
                and bool(dsp["embedded_dsp_feasible"])
            ):
                entries_by_tier["POTENTIAL_ENGINEERING_PROTOTYPE"].append(
                    {**common, "pareto_tier": "POTENTIAL_ENGINEERING_PROTOTYPE"}
                )

    out_rows: list[dict[str, Any]] = []
    for p_tier in PARETO_TIERS:
        marked = _mark_pareto_nondominated(entries_by_tier[p_tier])
        marked.sort(key=lambda r: (int(r["n_channels"]), -float(r["mean_80_250_dl_db"]), r["source_stage"], r["architecture_id"]))
        out_rows.extend(marked)
    return out_rows


def _plot_pareto_frontier(rows: list[dict[str, Any]], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160, sharey=True)
    titles = [
        ("MATHEMATICAL_UPPER_BOUND", "(a) Tier 1: Mathematical Upper Bound\n(TIER_O Noncausal Oracle; Scoped)", "#1f77b4"),
        ("PHYSICALLY_PLAUSIBLE_RESEARCH", "(b) Tier 2: Physically Plausible Research\n(Causal SI-Verified <= 128 ch)", "#2ca02c"),
        ("POTENTIAL_ENGINEERING_PROTOTYPE", "(c) Tier 3: Potential Engineering Prototype\n(Causal <= 48 ch, DSP Feasible; MCU Timing NOT_VERIFIED)", "#d97706"),
    ]
    for ax, (ptier, title, col) in zip(axes, titles):
        sub = [r for r in rows if r["pareto_tier"] == ptier]
        if sub:
            x_all = [int(r["n_channels"]) for r in sub]
            y_all = [float(r["mean_80_250_dl_db"]) for r in sub]
            ax.scatter(x_all, y_all, color=col, alpha=0.45, s=42, label="Evaluated configs")
            front = sorted([r for r in sub if r["is_pareto_nondominated"]], key=lambda r: int(r["n_channels"]))
            if front:
                xf = [int(r["n_channels"]) for r in front]
                yf = [float(r["mean_80_250_dl_db"]) for r in front]
                ax.plot(xf, yf, "o-", color=col, linewidth=2.0, markersize=7, label="Pareto front")
                for rf in front[:5]:
                    lbl = f"{rf['source_stage']}:{rf['architecture_id'][:12]}"
                    ax.annotate(lbl, (int(rf["n_channels"]), float(rf["mean_80_250_dl_db"])),
                                xytext=(4, 4), textcoords="offset points", fontsize=6.5)
        ax.axhline(10.0, color="#666666", linestyle="--", linewidth=1.0, label="Screening 10 dB")
        ax.set_xlabel("Actuator Channel Count B")
        ax.set_title(title, fontsize=9.5)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, loc="lower right")
    axes[0].set_ylabel("Mean Active Attenuation 80–250 Hz [dB]")
    fig.suptitle("AAS-Bar V5.0 Phase F — Strictly Tier-Separated 3-Level Architecture Pareto Frontier", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def run_pareto_frontier(
    *,
    results_root: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate 3-tier Pareto frontier deliverables under `results/v5.0/phase_f/architecture_pareto/`."""
    t0 = time.perf_counter()
    configure_e_drive_env(force=True, create_dirs=True)
    enforce_torch_single_thread()
    tracemalloc.start()
    proc = psutil.Process()

    r_root = results_root or (REPO_ROOT / "results" / "v5.0" / "phase_f")
    target_dir = out_dir or (r_root / "architecture_pareto")
    target_dir.mkdir(parents=True, exist_ok=True)

    rows = build_pareto_frontier_entries(results_root=r_root)

    csv_path = target_dir / "pareto_frontier_tiers.csv"
    if rows:
        fields = list(dict.fromkeys(k for r in rows for k in r.keys()))
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(rows)
    else:
        csv_path.write_text("", encoding="utf-8")

    _plot_pareto_frontier(rows, target_dir / "pareto_frontier.png")

    tier_summaries: dict[str, Any] = {}
    for ptier in PARETO_TIERS:
        sub = [r for r in rows if r["pareto_tier"] == ptier]
        front = [r for r in sub if r["is_pareto_nondominated"]]
        tier_summaries[ptier] = {
            "n_entries": len(sub),
            "n_nondominated": len(front),
            "max_80_250_dl_db": round(max((float(r["mean_80_250_dl_db"]) for r in sub), default=0.0), 4),
            "max_priority_4band_dl_db": round(max((float(r["mean_priority_4band_dl_db"]) for r in sub), default=0.0), 4),
            "nondominated_front": [
                {
                    "source_stage": r["source_stage"],
                    "architecture_id": r["architecture_id"],
                    "controller_version": r["controller_version"],
                    "benchmark_tier": r["benchmark_tier"],
                    "n_channels": r["n_channels"],
                    "mean_80_250_dl_db": r["mean_80_250_dl_db"],
                    "mean_priority_4band_dl_db": r["mean_priority_4band_dl_db"],
                    "max_worst_p05_amp_db": r["max_worst_p05_amp_db"],
                    "total_mmacs_per_s": r["total_mmacs_per_s"],
                    "total_sram_kb": r["total_sram_kb"],
                }
                for r in front
            ],
        }

    _, peak_heap_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    wall_s = time.perf_counter() - t0
    peak_rss_gb = float(proc.memory_info().rss) / float(1024 ** 3)
    peak_tm_mb = float(peak_heap_bytes) / (1024.0 * 1024.0)

    summary = {
        "milestone": "M3_ARCHITECTURE_PARETO",
        "protocol_version": PARETO_PROTOCOL_VERSION,
        "tiers_strictly_separated": True,
        "hardware_mcu_timing": HARDWARE_MCU_TIMING,
        "chipset_locked": False,
        "pro3_benchmark_status": PRO3_ACTIVE_ONLY_STATUS,
        "total_pareto_rows": len(rows),
        "tiers": tier_summaries,
        "resource_telemetry": {
            "peak_rss_gb": round(peak_rss_gb, 4),
            "peak_tracemalloc_mb": round(peak_tm_mb, 2),
            "wall_time_s": round(wall_s, 3),
            "within_ram_envelope": bool(peak_rss_gb <= 21.42),
        },
    }
    (target_dir / "pareto_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    pro3_audit = run_pro3_protocol_audit()
    (target_dir / "pro3_protocol_audit_summary.json").write_text(
        json.dumps(pro3_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    manifest = collect_run_manifest(
        seed=PARETO_SEED,
        config_paths=[
            "configs/benchmarks/phase_f_gates.yaml",
            "configs/speakers/drivers.yaml",
        ],
        dataset_paths=[],
        eval_window={"milestone": "M3_PARETO", "n_rows": len(rows)},
    )
    manifest["peak_rss_gb"] = summary["resource_telemetry"]["peak_rss_gb"]
    manifest["peak_tracemalloc_mb"] = summary["resource_telemetry"]["peak_tracemalloc_mb"]
    manifest["wall_time_s"] = summary["resource_telemetry"]["wall_time_s"]
    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    hashes = {
        p.name: _sha256_file(p)
        for p in sorted(target_dir.iterdir())
        if p.is_file() and p.name != "artifact_hashes.json"
    }
    (target_dir / "artifact_hashes.json").write_text(
        json.dumps({"files_sha256": hashes}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(run_pareto_frontier(), indent=2))
