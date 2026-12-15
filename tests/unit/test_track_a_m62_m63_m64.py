"""Unit tests for Track A M6.2 robust controllers, M6.3 embedded DSP model, and M6.4 acceptance."""

from __future__ import annotations

from pathlib import Path

from src.dsp.track_a_m62_controllers import M62_VARIANTS, run_m62_paired_ablations
from src.dsp.track_a_m63_embedded import (
    build_documented_mcu_dsp_comparison,
    compute_exact_dsp_workload_and_memory,
    run_m63_embedded_feasibility,
)


def test_m63_partitioned_conv_reduces_workload_and_no_chipset_lock() -> None:
    w_dir = compute_exact_dsp_workload_and_memory(bytes_per_elem=4, partitioned_conv=False)
    w_part = compute_exact_dsp_workload_and_memory(bytes_per_elem=4, partitioned_conv=True)
    assert w_part["total_mmacs_per_s"] < w_dir["total_mmacs_per_s"]
    assert w_part["total_sram_kb"] > 0.0
    assert w_part["latency_ledger_ms"]["note_bg_does_not_add_fg_path_latency"] is True

    mcus = build_documented_mcu_dsp_comparison(w_part)
    assert len(mcus) >= 4
    assert all(m["chipset_locked"] is False for m in mcus)
    assert all("NOT VERIFIED" in m["hardware_timing_status"] for m in mcus)


def test_m62_and_m63_smoke_end_to_end(tmp_path: Path) -> None:
    assert len(M62_VARIANTS) >= 6
    out_m62 = tmp_path / "m62_smoke"
    s62 = run_m62_paired_ablations(output_dir=out_m62, smoke_mode=True, ism_order=2, duration_s=4.5, eval_start_s=2.0)
    assert s62["selected_candidate"] in s62["variant_summary"]
    assert s62["selected_candidate_stats"]["si_pass_all"] is True
    assert (out_m62 / "report_m62.md").exists()
    assert (out_m62 / "m62_paired_ablations.png").exists()

    out_m63 = tmp_path / "m63_smoke"
    s63 = run_m63_embedded_feasibility(output_dir=out_m63, smoke_mode=True)
    assert s63["chipset_locked"] is False
    assert s63["hardware_mcu_timing_status"] == "NOT VERIFIED"
    assert len(s63["precision_profiles"]) == 3
    assert all(r["within_full_episode_si_bounds"] for r in s63["precision_profiles"])
    assert (out_m63 / "report_m63.md").exists()
    assert (out_m63 / "m63_embedded_profile.png").exists()
