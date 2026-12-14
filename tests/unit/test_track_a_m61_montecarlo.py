"""Unit & smoke integration tests for Track A M6.1 Monte Carlo Robustness suite."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from src.dsp.track_a_m61_montecarlo import (
    ALL_8_NOISE_CLASSES,
    build_perturbed_speaker_twin,
    generate_monte_carlo_rooms,
    run_m61_monte_carlo,
)
from src.physics.speaker_twin_v2 import load_driver_from_yaml


def test_m61_generates_ge_100_independent_rooms_all_11_axes() -> None:
    specs = generate_monte_carlo_rooms(n_rooms=108, master_seed=20261214)
    assert len(specs) == 108
    ids = [s.room_id for s in specs]
    assert len(set(ids)) == 108
    # Verify non-trivial variation across all 11 axes
    assert np.std([s.lx_m for s in specs]) > 0.8
    assert np.std([s.rt60_s for s in specs]) > 0.12
    assert np.std([s.wall_abs_spread for s in specs]) > 0.05
    assert np.std([s.source_azimuth_deg for s in specs]) > 15.0
    assert np.std([s.source_move_deg for s in specs]) > 3.0
    assert np.std([s.spatial_coherence for s in specs]) > 0.08
    assert np.std([s.actuator_pos_jitter_m for s in specs]) > 0.004
    assert np.std([s.sec_path_drift_samples for s in specs]) > 0.4
    assert np.std([s.clock_drift_ppm for s in specs]) > 10.0
    assert np.std([s.electrical_delay_us for s in specs]) > 70.0
    assert np.std([s.driver_bl_delta_pct for s in specs]) > 3.0
    assert np.std([s.flanking_energy_ratio for s in specs]) > 0.03
    assert np.std([s.interior_disturb_ratio for s in specs]) > 0.02
    assert any(s.sensor_dropout_mode == "ref_burst" for s in specs)
    assert any(s.sensor_dropout_mode == "mon_burst" for s in specs)


def test_m61_perturbed_speaker_twin_preserves_ts_physics() -> None:
    base = load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10)
    spec = generate_monte_carlo_rooms(n_rooms=4, master_seed=77)[0]
    twin = build_perturbed_speaker_twin(base, spec)
    assert twin.d.Re_ohm > 0.0
    assert twin.d.Bl_tm > 0.0
    assert twin.d.Cms_m_n > 0.0
    assert twin.d.Fs_hz > 20.0
    assert abs(twin.d.Qes - twin.d.Qes_from_bl_re_mms) < 1e-9


def test_m61_smoke_end_to_end_outputs_and_si_integrity(tmp_path: Path) -> None:
    out_dir = tmp_path / "m61_smoke_test"
    summary = run_m61_monte_carlo(
        output_dir=out_dir,
        n_rooms=8,
        master_seed=20261214,
        ism_order=2,
        duration_s=5.0,
        eval_start_s=2.0,
        smoke_mode=True,
    )
    assert summary["n_rooms"] == 8
    assert summary["n_episodes_total"] == 16
    assert summary["n_noise_classes_covered"] == len(ALL_8_NOISE_CLASSES)
    assert summary["pass_rates"]["all_outputs_finite_pct"] == 100.0
    assert summary["pass_rates"]["full_episode_si_pass_pct"] == 100.0
    assert (out_dir / "mc_room_parameters.csv").exists()
    assert (out_dir / "mc_episode_results.csv").exists()
    assert (out_dir / "m61_summary.json").exists()
    assert (out_dir / "m61_montecarlo_distributions.png").exists()
    assert (out_dir / "report_m61.md").exists()
    assert (out_dir / "failure_ledger_m61.md").exists()
    assert (out_dir / "split_isolation_audit.json").exists()
    assert (out_dir / "artifact_hashes.json").exists()
