"""
test_phase_f_physics.py
Unit and physical-invariant tests for Phase F Agent 2 deliverables:
  1. `src/phase_f/physics/physical_mc_disturbance.py` (BUG-058 physical 3D ISM vs i.i.d. toggle,
     4-component source separation, zero x_ref leakage, [0, N) SI bounds, MC LHS room spec).
  2. `src/phase_f/physics/huygens_basis.py` (fast 3D ISM cross-check vs Pyroomacoustics,
     Kirchhoff radiation mode orthonormality, p-v_n directional wave splitting, and
     EXP-02 deliverables/schema/provenance checks when present).
  3. Zero hardcoded Windows drive/user path literals in `src/phase_f/physics/*.py`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.dsp.virtual_sensing_spe_m5 import generate_physical_monitor_mics
from src.evaluation.reproducibility import REPO_ROOT
from src.optimization.spatial_grids import build_spatial_point_sets
from src.optimization.topology_optimizer_m3 import (
    generate_m3_topology_positions,
    generate_reference_mic_positions,
)
from src.phase_f.integrity.reporting_schema import (
    BenchmarkTier,
    OracleScopeMetadata,
    StandardResultRow,
)
from src.phase_f.physics.huygens_basis import (
    EXP02_ROOMS,
    HUYGENS_CONFIG_IDS,
    _build_kirchhoff_radiation_modes,
    _compute_pv_operator_matrices,
    verify_ism_crosscheck_vs_pra,
)
from src.phase_f.physics.physical_mc_disturbance import (
    ALL_8_NOISE_CLASSES,
    MonteCarloRoomSpec,
    build_perturbed_speaker_twin,
    build_physical_3d_ism_disturbance_plant,
    compute_mc_scene_and_mon_rirs,
    evaluate_full_episode_si_bounds,
    generate_monte_carlo_rooms,
    verify_3d_spatial_coherence,
)
from src.physics.modal_solver import AIR_DENSITY_DEFAULT, RoomSpec, SPEED_OF_SOUND_DEFAULT
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml


def test_mc_room_generation_and_speaker_perturbation() -> None:
    specs = generate_monte_carlo_rooms(n_rooms=12, master_seed=20261214)
    assert len(specs) == 12
    assert specs[0].room_id == "MC001"
    assert len(ALL_8_NOISE_CLASSES) == 8

    base_params = load_driver_from_yaml("dayton_nd91_4")
    spk_pert = build_perturbed_speaker_twin(base_params, specs[0])
    assert spk_pert.d.Re_ohm == pytest.approx(
        base_params.Re_ohm * (1.0 + specs[0].driver_re_delta_pct / 100.0), rel=1e-9
    )
    assert spk_pert.d.Bl_tm == pytest.approx(
        base_params.Bl_tm * (1.0 + specs[0].driver_bl_delta_pct / 100.0), rel=1e-9
    )


def test_bug058_physical_3d_ism_vs_iid_mixing_coherence_and_zero_ref_leak() -> None:
    room = RoomSpec(
        room_id="PF_TEST_PHYS",
        name="Physics Test Room",
        dimensions_m=(4.4, 3.5, 2.7),
        rt60_s=0.45,
        primary_aperture_m=(0.05, 1.75, 1.35),
        held_out=True,
    )
    spec = MonteCarloRoomSpec(
        room_id="MC901",
        archetype="living_room",
        lx_m=4.4,
        ly_m=3.5,
        lz_m=2.7,
        rt60_s=0.45,
        aperture_y_frac=0.5,
        aperture_z_frac=0.5,
        wall_abs_spread=0.15,
        source_azimuth_deg=15.0,
        source_move_deg=0.0,
        spatial_coherence=0.95,
        actuator_pos_jitter_m=0.0,
        mic_pos_jitter_m=0.0,
        roving_jitter_m=0.015,
        sec_path_drift_samples=0.0,
        sec_path_gain_mismatch_pct=0.0,
        clock_offset_samples=0.0,
        clock_drift_ppm=0.0,
        sensor_dropout_mode="none",
        sensor_dropout_dur_s=0.0,
        electrical_delay_us=250.0,
        driver_re_delta_pct=0.0,
        driver_bl_delta_pct=0.0,
        driver_cms_delta_pct=0.0,
        driver_rms_delta_pct=0.0,
        flanking_energy_ratio=0.25,
        interior_disturb_ratio=0.16,
        comm_seed=101,
        episode_seed=202,
    )
    # Build dense adjacent pairs (dx = 0.08 m) inside eval_coords to test Helmholtz sinc(kr)
    xs = np.linspace(1.2, 2.8, 5)
    ys = np.linspace(1.0, 2.4, 4)
    pts = []
    for x in xs:
        for y in ys:
            pts.append([x, y, 1.2])
            pts.append([x + 0.08, y, 1.2])
    eval_coords = np.asarray(pts, dtype=np.float64)

    grids = build_spatial_point_sets(
        room,
        {
            "wall_margin_m": 0.35,
            "control_grid_xy": [4, 3],
            "control_heights_m": [1.05, 1.45],
            "validation_grid_xy": [11, 10],
            "validation_heights_m": [0.90, 1.20, 1.55],
            "stress_grid_xy": [17, 15],
            "stress_heights_m": [0.85, 1.15, 1.45, 1.75],
        },
    )
    refs = generate_reference_mic_positions(room, n_refs=2)
    mons = generate_physical_monitor_mics(room, n_mics=4)
    bars = generate_m3_topology_positions(room, "boundary_frame_asym", 6)

    fs_hz = 4000
    sc, mon = compute_mc_scene_and_mon_rirs(
        room, spec, bars, refs, grids.control_coords, eval_coords, mons, fs_sim=fs_hz, max_order=2
    )
    spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4"))
    N = 4000
    rng = np.random.default_rng(stable_seed_sha256("test_phys_mc"))
    src_audio = rng.standard_normal(N)
    des_audio = rng.standard_normal(N)

    plant_phys = build_physical_3d_ism_disturbance_plant(
        sc, mon, spk, src_audio, spec,
        n_samples=N, eval_start_sample=800, eff_fb_gain=0.005,
        noise_seed=777, legacy_bug058_iid_mixing=False, desired_audio=des_audio,
    )
    plant_iid = build_physical_3d_ism_disturbance_plant(
        sc, mon, spk, src_audio, spec,
        n_samples=N, eval_start_sample=800, eff_fb_gain=0.005,
        noise_seed=777, legacy_bug058_iid_mixing=True, desired_audio=None,
    )
    spec_no_flank = MonteCarloRoomSpec(**{**spec.__dict__, "flanking_energy_ratio": 0.0, "interior_disturb_ratio": 0.0})
    plant_clean = build_physical_3d_ism_disturbance_plant(
        sc, mon, spk, src_audio, spec_no_flank,
        n_samples=N, eval_start_sample=800, eff_fb_gain=0.005,
        noise_seed=777, legacy_bug058_iid_mixing=False, desired_audio=None,
    )

    # 1. Zero exterior reference leakage from flanking, interior, or desired indoor sounds
    assert np.allclose(plant_phys._x_ref_prim, plant_clean._x_ref_prim, atol=1e-12)

    # 2. 4-component exact additive decomposition
    comp = plant_phys.export_source_components()
    recomb = (
        comp["d_ext_airborne_eval"]
        + comp["d_coherence_loss_eval"]
        + comp["d_flank_eval"]
        + comp["d_interior_eval"]
        + comp["d_desired_eval"]
    )
    assert np.allclose(recomb, comp["d_total_eval"], atol=1e-12)

    # 3. Adjacent 8 cm spatial coherence at 150 Hz: physical 3D ISM >= 0.85, BUG-058 i.i.d. ~ 0
    coh_phys = verify_3d_spatial_coherence(
        comp["d_flank_eval"] + comp["d_interior_eval"], eval_coords, fs_hz=fs_hz, test_freq_hz=150.0, max_pair_dist_m=0.10
    )
    comp_iid = plant_iid.export_source_components()
    coh_iid = verify_3d_spatial_coherence(
        comp_iid["d_flank_eval"], eval_coords, fs_hz=fs_hz, test_freq_hz=150.0, max_pair_dist_m=0.10
    )
    assert coh_phys["physically_coherent"] is True
    assert coh_phys["mean_empirical_corr"] >= 0.85
    assert abs(coh_iid["mean_empirical_corr"]) < 0.25

    # 4. Full-episode [0, N) SI check
    for _ in range(N // 4):
        plant_phys.step(np.zeros((6, 4)))
    si = evaluate_full_episode_si_bounds(plant_phys.export_private_state(), spk)
    assert si["within_full_episode_si_bounds"] is True


def test_huygens_basis_operators_and_ism_crosscheck() -> None:
    room = RoomSpec(
        room_id="PF_TEST_HUYGENS",
        name="Huygens Operator Test",
        dimensions_m=(4.5, 3.6, 2.7),
        rt60_s=0.45,
        primary_aperture_m=(0.05, 1.8, 1.35),
        held_out=True,
    )
    xchk = verify_ism_crosscheck_vs_pra(room, fs_hz=4800, max_order=3)
    assert xchk["passed"] is True
    assert xchk["complex_cosine_sim_30_1000hz"] >= 0.97

    # Kirchhoff radiation modes orthonormality
    pts = np.array([[0.05, y, z] for z in np.linspace(0.6, 2.0, 4) for y in np.linspace(1.2, 2.4, 4)])
    freqs = np.linspace(30.0, 1000.0, 64)
    rad = _build_kirchhoff_radiation_modes(pts, room, (1.2, 1.4), freqs, n_modes_y=4, n_modes_z=4)
    Q = rad["Q_modal_basis"]
    assert np.allclose(Q.T @ Q, np.eye(16), atol=1e-12)

    # p-v_n directional wave splitting (+x wave -> |w_out| ~ 2|p|, -x wave -> |w_out| << |p|)
    dx = 0.03
    f_pv = np.array([150.0, 400.0, 800.0])
    k0 = 2.0 * np.pi * f_pv / SPEED_OF_SOUND_DEFAULT
    p_m_pos = np.exp(-1j * k0 * (-0.5 * dx))[None, None, :]
    p_p_pos = np.exp(-1j * k0 * (+0.5 * dx))[None, None, :]
    pv_pos = _compute_pv_operator_matrices(p_p_pos, p_m_pos, dx, f_pv)

    p_m_neg = np.exp(+1j * k0 * (-0.5 * dx))[None, None, :]
    p_p_neg = np.exp(+1j * k0 * (+0.5 * dx))[None, None, :]
    pv_neg = _compute_pv_operator_matrices(p_p_neg, p_m_neg, dx, f_pv)

    assert np.all(np.abs(pv_pos["w_out_f"]) > 1.7)
    assert np.all(np.abs(pv_neg["w_out_f"]) < 0.25)


def test_phase_f_physics_zero_hardcoded_windows_paths() -> None:
    phys_files = list((REPO_ROOT / "src" / "phase_f" / "physics").glob("*.py"))
    assert len(phys_files) >= 3
    forbidden = ("E:\\", "E:/", "C:\\Users\\", "C:/Users/")
    for fp in phys_files:
        txt = fp.read_text(encoding="utf-8")
        for pat in forbidden:
            assert pat not in txt, f"Hardcoded path literal {pat!r} found in {fp}"


def test_exp02_deliverables_when_completed() -> None:
    out_dir = REPO_ROOT / "results" / "v5.0" / "phase_f" / "exp02_huygens_feasibility"
    summary_p = out_dir / "exp02_summary.json"
    if not summary_p.exists():
        pytest.skip("EXP-02 summary not yet generated")

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert tuple(summary["rooms_evaluated"]) == EXP02_ROOMS
    assert summary["ya01_ya06_untouched"] is True
    assert summary["pf_final_and_reserve_untouched"] is True
    assert summary["pro3_benchmark_status"] == "NOT_VERIFIED"
    assert summary["resource_telemetry"]["peak_rss_gb"] <= 21.42

    for fname in (
        "exp02_huygens_basis.csv",
        "exp02_factor_attribution.csv",
        "exp02_summary.json",
        "exp02_feasibility.png",
        "report_exp02.md",
        "manifest.json",
        "artifact_hashes.json",
    ):
        assert (out_dir / fname).is_file(), f"Missing EXP-02 deliverable: {fname}"

    # Validate StandardResultRow schema on sample rows of exp02_huygens_basis.csv
    with (out_dir / "exp02_huygens_basis.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) > 0
    archs_seen = {r["architecture_id"] for r in rows}
    assert set(HUYGENS_CONFIG_IDS).issubset(archs_seen)
    tiers_seen = {r["benchmark_tier"] for r in rows}
    assert tiers_seen == {
        BenchmarkTier.TIER_O_ORACLE_BOUND.value,
        BenchmarkTier.TIER_S_OFFLINE_SIM.value,
        BenchmarkTier.TIER_CL_CLOSED_LOOP.value,
    }
    assert summary["resource_telemetry"]["peak_tracemalloc_mb"] < 4096.0
    # Verify M1-01 convergence gate & M1-03 OracleScopeMetadata consistency
    tier_s_map = {}
    tier_cl_map = {}
    for r in rows:
        if r["benchmark_tier"] == BenchmarkTier.TIER_O_ORACLE_BOUND.value:
            scope = json.loads(r["oracle_scope"])
            assert scope["reg_rel"] == pytest.approx(1e-5)
        else:
            res_val = float(r["solver_normal_rel_residual"])
            if r["execution_status"] == "PASS":
                assert res_val <= 1e-5
            key = (r["room_id"], r["architecture_id"], r["band_hz"])
            if r["benchmark_tier"] == BenchmarkTier.TIER_S_OFFLINE_SIM.value:
                tier_s_map[key] = float(r["delta_active_global_db"])
            else:
                tier_cl_map[key] = float(r["delta_active_global_db"])
                assert r["controller_version"] == "tier_cl_closed_loop_fref_fxlms_si"
    # Verify M1-02 genuine closed-loop TIER_CL differs meaningfully from TIER_S
    max_diff_s_cl = max(abs(tier_s_map[k] - tier_cl_map[k]) for k in tier_s_map)
    assert max_diff_s_cl > 0.05
