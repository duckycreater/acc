"""
run_pipeline_phase_c.py
Master Phase C Orchestrator — M4.5 Feedback-Stabilized Causal Control + M5 Tier-C Adaptive
Global MIMO (Virtual Sensing RMT + Physical-SNR SPE + Global FxNLMS & PBFDAF + Fail-Safe).

Outputs written strictly to `results/v4.1/phase_c/`:
  - feedback_stability_m45.json
  - virtual_sensing_spe_audit.json
  - global_anc_results.json
  - controller_benchmark.csv
  - acceptance_verdict.json
  - spatial_maps/v41_m45_feedback_stability.png
  - spatial_maps/v41_m5_tier_abc_convergence.png
  - phase_c_report.md
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyroomacoustics as pra
import scipy.signal as signal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dsp.adaptive_global_m5 import (
    compute_fxlms_step_gradient,
    run_tier_c_adaptive_benchmark,
)
from src.dsp.causal_wiener_m4 import (
    apply_effective_secondary_chain,
    compute_ism_scene_rirs,
)
from src.dsp.feedback_stabilizer_m45 import evaluate_feedback_stabilized_scenario
from src.dsp.virtual_sensing_spe_m5 import (
    calibrate_rmt_observation_filter,
    evaluate_rmt_heldout_nmse,
    generate_physical_monitor_mics,
    run_physical_snr_online_spe,
)
from src.evaluation.gates import (
    compute_overall_verdict,
    evaluate_boolean_gate,
    evaluate_max_threshold_gate,
    evaluate_min_threshold_gate,
)
from src.evaluation.reproducibility import (
    DATA_DIR,
    RESULTS_V41_DIR,
    collect_run_manifest,
    load_yaml_config,
    save_json,
)
from src.optimization.oracle_solver import build_distributed_aperture_sources
from src.optimization.spatial_grids import build_spatial_point_sets
from src.optimization.topology_optimizer_m3 import (
    generate_m3_topology_positions,
    generate_reference_mic_positions,
)
from src.physics.modal_solver import RoomSpec, SPEED_OF_SOUND_DEFAULT
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml
from src.run_pipeline_phase_b import _load_all_phase_b_rooms, _load_decimated_audio

PHASE_C_DIR = RESULTS_V41_DIR / "phase_c"


def _compute_phys_monitor_prim_rirs(
    room: RoomSpec,
    phys_coords: np.ndarray,
    fs_sim: int = 4000,
    max_order: int = 8,
    rir_len_s: float = 0.16,
    frac_delay_length: int = 9,
) -> dict[str, np.ndarray]:
    """Compute causal ISM primary RIRs from distributed aperture to E_phys real wall monitor mics."""
    from src.dsp.fractional_delay import CausalFractionalDelay

    pra.constants.set("frac_delay_length", frac_delay_length)
    pad_s = frac_delay_length // 2
    L_rir = int(round(rir_len_s * fs_sim))
    absorption, _ = pra.inverse_sabine(room.rt60_s, list(room.dimensions_m))
    ap_pts = build_distributed_aperture_sources(room.dimensions_m, room.primary_aperture_m)

    y_rel = ap_pts[:, 1] - float(np.min(ap_pts[:, 1]))
    inc_delays_us = (y_rel * np.sin(np.radians(25.0)) / SPEED_OF_SOUND_DEFAULT) * 1e6
    delay_lines = [CausalFractionalDelay(d_us, fs_sim) for d_us in inc_delays_us]

    sb = pra.ShoeBox(list(room.dimensions_m), fs=fs_sim, materials=pra.Material(absorption), max_order=max_order)
    for pt in ap_pts:
        sb.add_source(pt.tolist())
    sb.add_microphone_array(phys_coords.T)
    sb.compute_rir()

    E = phys_coords.shape[0]
    prim_phys = np.zeros((E, L_rir), dtype=np.float64)
    for e in range(E):
        acc = np.zeros(L_rir, dtype=np.float64)
        for s_idx in range(ap_pts.shape[0]):
            raw = np.asarray(sb.rir[e][s_idx][pad_s:], dtype=np.float64)
            h_s = np.zeros(L_rir, dtype=np.float64)
            nc = min(raw.size, L_rir)
            h_s[:nc] = raw[:nc]
            acc += delay_lines[s_idx].apply(h_s) / ap_pts.shape[0]
        prim_phys[e] = acc
    return {"prim_to_phys": prim_phys}


def _verify_fxlms_gradient_finite_diff() -> bool:
    """Runtime C0 check: analytical Filtered-X gradient matches numerical finite difference < 1e-6."""
    rng = np.random.default_rng(77)
    W = rng.standard_normal((3, 2, 8)) * 0.2
    xf = rng.standard_normal((5, 3, 2, 8))
    d_n = rng.standard_normal(5)
    _, grad_ana = compute_fxlms_step_gradient(W, None, None, d_n, xf)
    eps = 1e-6
    grad_num = np.zeros_like(W)
    for idx in np.ndindex(W.shape):
        Wp = W.copy(); Wp[idx] += eps
        Wm = W.copy(); Wm[idx] -= eps
        lp, _ = compute_fxlms_step_gradient(Wp, None, None, d_n, xf)
        lm, _ = compute_fxlms_step_gradient(Wm, None, None, d_n, xf)
        grad_num[idx] = (lp - lm) / (2.0 * eps)
    return bool(np.allclose(grad_ana, grad_num, atol=1e-6, rtol=1e-5))


def _plot_phase_c_visuals(
    m45_summary: dict[str, Any],
    bench_rows: list[dict[str, Any]],
    r03_conv_curves: dict[str, Any],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. M4.5 Feedback Stabilization: Unstabilized vs Nyquist-Stabilized Interior vs Exterior Glass-Isolated
    cfgs = list(m45_summary["final_test_by_config"].keys())
    lbls = [c.replace("_array", "").replace("_frame_asym", "_asym").replace("bars", "B") for c in cfgs]
    x = np.arange(len(cfgs))
    w = 0.26

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    int5_dl = [m45_summary["final_test_by_config"][c]["interior_5pct_stabilized_dl_db"] for c in cfgs]
    ext_dl = [m45_summary["final_test_by_config"][c]["exterior_18db_stabilized_dl_db"] for c in cfgs]
    str15_dl = [m45_summary["r03_high_fb_15pct_stress"][c]["global_dl_db"] for c in cfgs]
    ax1.bar(x - w, int5_dl, width=w, color="#1f77b4", label="Nyquist-Stab Interior (5% FB)")
    ax1.bar(x, ext_dl, width=w, color="#2ca02c", label="Nyquist-Stab Exterior (18 dB Glass + 5% FBN)")
    ax1.bar(x + w, str15_dl, width=w, color="#ff7f0e", label="R03 Stress: Interior 15% FB + SNR 30 dB")
    ax1.axhline(3.0, color="red", linestyle="--", linewidth=1, label="Target >= 3 dB")
    ax1.axhline(0.0, color="black", linewidth=0.8)
    ax1.set_xticks(x); ax1.set_xticklabels(lbls, fontsize=8.5)
    ax1.set_ylabel("Global Energy ΔL (80–250 Hz, dB)")
    ax1.set_title("M4.5 MIMO Nyquist Feedback Stabilization (Zero Howling)", fontweight="bold")
    ax1.grid(True, alpha=0.35); ax1.legend(fontsize=8)

    gm_int = [m45_summary["final_test_by_config"][c]["interior_5pct_min_mimo_gm_db"] for c in cfgs]
    gm_ext = [m45_summary["final_test_by_config"][c]["exterior_18db_min_mimo_gm_db"] for c in cfgs]
    ax2.bar(x - 0.18, gm_int, width=0.35, color="#1f77b4", label="Min MIMO Gain Margin (Interior 5% FB)")
    ax2.bar(x + 0.18, gm_ext, width=0.35, color="#2ca02c", label="Min MIMO Gain Margin (Exterior Glass)")
    ax2.axhline(6.0, color="red", linestyle="--", linewidth=1, label="Required MIMO GM >= 6.0 dB")
    ax2.set_xticks(x); ax2.set_xticklabels(lbls, fontsize=8.5)
    ax2.set_ylabel("MIMO Small-Gain Margin (dB)")
    ax2.set_title("M4.5 Guaranteed MIMO Nyquist Stability Margins", fontweight="bold")
    ax2.grid(True, alpha=0.35); ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(str(out_dir / "v41_m45_feedback_stability.png"), dpi=210)
    plt.close(fig)

    # 2. M5 Tier A vs Tier B vs Tier C (FxNLMS + PBFDAF) + Convergence Curve on R03
    fig2, (ax_t, ax_c) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    ft_tr = [r for r in bench_rows if r["split"] == "final_test" and r["source"] == "traffic"]
    m5_cfgs = sorted(set((r["topology"], r["n_bars"]) for r in ft_tr))
    x2 = np.arange(len(m5_cfgs))
    w2 = 0.20
    lbls2 = [f"{tp.replace('_array', '').replace('_frame_asym', '_asym')}\n({nb}B)" for tp, nb in m5_cfgs]

    ta = [float(np.mean([r["tier_a_ism_dl_db"] for r in ft_tr if r["topology"] == tp and r["n_bars"] == nb])) for tp, nb in m5_cfgs]
    tb = [float(np.mean([r["tier_b_stabilized_dl_db"] for r in ft_tr if r["topology"] == tp and r["n_bars"] == nb])) for tp, nb in m5_cfgs]
    tc_td = [float(np.mean([r["tier_c_fxlms_td_dl_db"] for r in ft_tr if r["topology"] == tp and r["n_bars"] == nb])) for tp, nb in m5_cfgs]
    tc_pf = [float(np.mean([r["tier_c_pbfdaf_dl_db"] for r in ft_tr if r["topology"] == tp and r["n_bars"] == nb])) for tp, nb in m5_cfgs]

    ax_t.bar(x2 - 1.5 * w2, ta, width=w2, color="#1f77b4", label="Tier-A ISM Oracle")
    ax_t.bar(x2 - 0.5 * w2, tb, width=w2, color="#2ca02c", label="Tier-B M4.5 Stabilized Wiener")
    ax_t.bar(x2 + 0.5 * w2, tc_td, width=w2, color="#ff7f0e", label="Tier-C Global FxNLMS (RMT)")
    ax_t.bar(x2 + 1.5 * w2, tc_pf, width=w2, color="#9467bd", label="Tier-C PBFDAF Freq-FxLMS (RMT)")
    ax_t.axhline(3.0, color="red", linestyle="--", linewidth=1, label="Target >= 3 dB")
    ax_t.set_xticks(x2); ax_t.set_xticklabels(lbls2, fontsize=8.5)
    ax_t.set_ylabel("Global Energy ΔL (80–250 Hz, dB)")
    ax_t.set_title("Tier A vs B vs C on UNSEEN FINAL_TEST Rooms (T01–T04)", fontweight="bold")
    ax_t.grid(True, alpha=0.35); ax_t.legend(fontsize=7.8)

    # Right panel: Adaptive convergence curve (Delta MSE over time on R03 6B Boundary)
    if "boundary_array_6bars" in r03_conv_curves:
        c6 = r03_conv_curves["boundary_array_6bars"]
        p_td = np.array(c6["td_prim"])
        r_td = np.array(c6["td_res"])
        t_td = np.arange(len(p_td)) * 0.1
        ax_c.plot(t_td, p_td - r_td, color="#ff7f0e", linewidth=2, label="Global FxNLMS (Time-Domain + RMT)")
        p_pf = np.array(c6["pf_prim"])
        r_pf = np.array(c6["pf_res"])
        t_pf = np.linspace(0.0, t_td[-1], len(p_pf))
        ax_c.plot(t_pf, p_pf - r_pf, color="#9467bd", linewidth=2, label="PBFDAF (Partitioned-FFT + RMT)")
        ax_c.axhline(0.0, color="black", linestyle=":", linewidth=1)
        ax_c.set_xlabel("Time (s)")
        ax_c.set_ylabel("RMT Virtual Zone Attenuation ΔMSE (dB)")
        ax_c.set_title("M5 Real-Time Adaptive Convergence (R03, 6B Boundary, Traffic)", fontweight="bold")
        ax_c.grid(True, alpha=0.35); ax_c.legend(fontsize=8.5)

    fig2.tight_layout()
    fig2.savefig(str(out_dir / "v41_m5_tier_abc_convergence.png"), dpi=210)
    plt.close(fig2)


def run_phase_c(quick: bool = False) -> dict[str, Any]:
    t0 = time.time()
    print("=" * 85)
    print("AAS-BAR ACOUSTIC RESEARCH V4.1 — PHASE C (M4.5 FEEDBACK STABILIZER + M5 ADAPTIVE MIMO)")
    print("=" * 85)

    pc_cfg = load_yaml_config("configs/benchmarks/phase_c_gates.yaml")
    rooms, splits = _load_all_phase_b_rooms()
    m45 = pc_cfg["m45_feedback_stabilizer"]
    m5 = pc_cfg["m5_adaptive_global"]

    fs_sim = int(m45["fs_sim_hz"])
    ism_order = 6 if quick else int(m45["ism_max_order"])
    rir_len_s = float(m45["rir_len_s"])
    fir_len = int(m45["fir_len_taps"])
    n_train = int(float(m45["train_duration_s"]) * fs_sim)
    n_eval = int(float(m45["eval_duration_s"]) * fs_sim)
    dsp_lat = float(m45["dsp_loop_delay_us"])
    adc_aa = float(m45["adc_dac_antialias_us"])
    ref_snr = float(m45["ref_sensor_snr_db"])
    gamma_max = float(m45["max_mimo_loop_gain_gamma"])
    lam_grid = [float(x) for x in m45["reg_lambda_grid"]]
    fb_int = float(m45["interior_fb_nominal_gain"])
    fb_stress = float(m45["interior_fb_stress_gain"])
    ext_iso_db = float(m45["exterior_glass_isolation_db"])
    band_modal = tuple(float(x) for x in pc_cfg["frequency_bands_hz"]["modal"])

    drv = load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10)
    spk = SpeakerDigitalTwinV2(drv)

    audio_map = {
        "traffic": _load_decimated_audio(DATA_DIR / "input" / "traffic_urban_noise_48k.wav", fs_sim),
        "karaoke": _load_decimated_audio(DATA_DIR / "input" / "karaoke_neighbor_48k.wav", fs_sim),
        "construction": _load_decimated_audio(DATA_DIR / "input" / "construction_site_48k.wav", fs_sim),
        "rain": _load_decimated_audio(DATA_DIR / "input" / "nature_rain_stream_48k.wav", fs_sim),
    }

    # Control virtual grid (24 points: 4x3 x 2 heights) strictly disjoint from 300-pt 3-height eval grid!
    grid_spec = {
        "wall_margin_m": 0.35,
        "control_grid_xy": [4, 3],
        "control_heights_m": [1.05, 1.45],
        "validation_grid_xy": [10, 10],
        "validation_heights_m": [0.90, 1.20, 1.55],
        "stress_grid_xy": [17, 15],
        "stress_heights_m": [0.85, 1.15, 1.45, 1.75],
    }

    # Rooms evaluated in Phase C: R03 (DEV), R07-R08 (VAL), and ALL 4 UNSEEN FINAL_TEST (T01-T04)!
    eval_room_ids = ["R03", "T01"] if quick else ["R03", "R07", "R08", "T01", "T02", "T03", "T04"]
    room_split_map = {rid: sp for sp, rids in splits.items() for rid in rids}

    m45_cfgs = [
        ("boundary_array", 4),
        ("hybrid", 4),
        ("boundary_array", 6),
        ("boundary_array", 8),
        ("boundary_frame_asym", 6),
    ]
    m5_cfgs = [
        ("boundary_array", 4),
        ("hybrid", 4),
        ("boundary_array", 6),
        ("boundary_frame_asym", 6),
    ]

    # --- Precompute ISM RIRs + RMT Virtual Sensing + SPE per room cleanly ---
    m45_records: list[dict[str, Any]] = []
    m45_r03_stress: dict[str, Any] = {}
    rmt_spe_audit: dict[str, Any] = {}
    bench_rows: list[dict[str, Any]] = []
    r03_conv_curves: dict[str, Any] = {}

    for rid in eval_room_ids:
        t_r = time.time()
        room = rooms[rid]
        sp_label = room_split_map[rid]
        grids = build_spatial_point_sets(room, grid_spec)
        refs = generate_reference_mic_positions(room, n_refs=2)
        phys_mics = generate_physical_monitor_mics(room, n_mics=int(m5["n_phys_monitor_mics"]))

        # Compute physical monitor primary RIRs once per room
        phys_rirs = _compute_phys_monitor_prim_rirs(room, phys_mics, fs_sim=fs_sim, max_order=ism_order, rir_len_s=rir_len_s)

        room_prim_cache = None
        scene_cache: dict[tuple[str, int], dict[str, Any]] = {}
        for tp, nb in m45_cfgs:
            bars = generate_m3_topology_positions(room, tp, nb)
            sc = compute_ism_scene_rirs(
                room, bars, refs, grids.control_coords, grids.validation_coords,
                fs_sim=fs_sim, max_order=ism_order, rir_len_s=rir_len_s, distributed_aperture=True,
                cached_primary=room_prim_cache,
            )
            if room_prim_cache is None:
                room_prim_cache = {
                    "prim_to_ref": sc["prim_to_ref"],
                    "prim_to_ctrl": sc["prim_to_ctrl"],
                    "prim_to_eval": sc["prim_to_eval"],
                }
            scene_cache[(tp, nb)] = sc

        # Calibrate RMT virtual sensing estimator strictly on training clip (traffic [0 : n_train]),
        # then verify NMSE strictly on future unseen clip [n_train : n_train + n_eval]!
        N_cal_tot = n_train + n_eval
        src_tr = audio_map["traffic"][:N_cal_tot]
        d_phys_all = np.array([signal.oaconvolve(src_tr, phys_rirs["prim_to_phys"][e])[:N_cal_tot] for e in range(phys_mics.shape[0])])
        d_virt_all = np.array([signal.oaconvolve(src_tr, room_prim_cache["prim_to_ctrl"][v])[:N_cal_tot] for v in range(grids.control_coords.shape[0])])  # type: ignore[index]

        rmt_cal = calibrate_rmt_observation_filter(
            d_phys_all[:, :n_train], d_virt_all[:, :n_train],
            filter_len=int(m5["rmt_filter_len"]), fs_sim=fs_sim, band_hz=band_modal,  # type: ignore[arg-type]
        )
        rmt_eval = evaluate_rmt_heldout_nmse(
            rmt_cal["estimator"], d_phys_all[:, n_train:], d_virt_all[:, n_train:],
            fs_sim=fs_sim, band_hz=band_modal,  # type: ignore[arg-type]
        )
        rmt_spe_audit[rid] = {"split": sp_label, "rmt_virtual_sensing": {**{k: v for k, v in rmt_cal.items() if k in ("best_lambda_rel", "cal_val_nmse_db")}, **rmt_eval}}

        # --- M4.5 Evaluation: Interior 5% Stabilized vs Exterior 18 dB Glass + 5% FBN ---
        m45_ext_cache: dict[tuple[str, int], dict[str, Any]] = {}
        for tp, nb in m45_cfgs:
            sc = scene_cache[(tp, nb)]
            ev_int = evaluate_feedback_stabilized_scenario(
                sc, spk, audio_map["traffic"], n_train, n_eval,
                fir_len=fir_len, dsp_loop_delay_us=dsp_lat, adc_dac_antialias_us=adc_aa,
                reg_lambda_grid=lam_grid, ref_snr_db=ref_snr,
                fb_residual_gain=fb_int, exterior_glass_isolation_db=0.0,
                max_mimo_loop_gain=gamma_max, band_hz=band_modal,  # type: ignore[arg-type]
            )
            ev_ext = evaluate_feedback_stabilized_scenario(
                sc, spk, audio_map["traffic"], n_train, n_eval,
                fir_len=fir_len, dsp_loop_delay_us=dsp_lat, adc_dac_antialias_us=adc_aa,
                reg_lambda_grid=lam_grid, ref_snr_db=ref_snr,
                fb_residual_gain=fb_int, exterior_glass_isolation_db=ext_iso_db,
                max_mimo_loop_gain=gamma_max, band_hz=band_modal,  # type: ignore[arg-type]
            )
            m45_ext_cache[(tp, nb)] = ev_ext
            m45_records.append({
                "room_id": rid,
                "split": sp_label,
                "topology": tp,
                "n_bars": nb,
                "tier_a_ism_dl_db": round(float(ev_ext["tier_a_ism_metrics"]["global_energy_atten_db"]), 3),
                "interior_5pct_dl_db": round(float(ev_int["tier_b_metrics"]["global_energy_atten_db"]), 3),
                "interior_5pct_eta_pct": ev_int["oracle_retention_pct"],
                "interior_5pct_mimo_gm_db": ev_int["m45_fit"]["mimo_gain_margin_db"],
                "interior_5pct_p05_amp_db": round(float(ev_int["tier_b_metrics"]["worst_tail_5pct_amp_db"]), 3),
                "exterior_18db_dl_db": round(float(ev_ext["tier_b_metrics"]["global_energy_atten_db"]), 3),
                "exterior_18db_eta_pct": ev_ext["oracle_retention_pct"],
                "exterior_18db_mimo_gm_db": ev_ext["m45_fit"]["mimo_gain_margin_db"],
                "exterior_18db_cov3_pct": round(float(ev_ext["tier_b_metrics"]["coverage_ge_3db_pct"]), 2),
                "exterior_18db_cov6_pct": round(float(ev_ext["tier_b_metrics"]["coverage_ge_6db_pct"]), 2),
                "exterior_18db_p05_amp_db": round(float(ev_ext["tier_b_metrics"]["worst_tail_5pct_amp_db"]), 3),
            })

            # On R03, run the brutal 15% interior feedback + SNR 30 dB stress test (which howled -53 dB in Phase B!)
            if rid == "R03":
                ev_str15 = evaluate_feedback_stabilized_scenario(
                    sc, spk, audio_map["traffic"], n_train, n_eval,
                    fir_len=fir_len, dsp_loop_delay_us=dsp_lat, adc_dac_antialias_us=adc_aa,
                    reg_lambda_grid=lam_grid, ref_snr_db=30.0,
                    fb_residual_gain=fb_stress, exterior_glass_isolation_db=0.0,
                    max_mimo_loop_gain=gamma_max, band_hz=band_modal,  # type: ignore[arg-type]
                )
                m45_r03_stress[f"{tp}_{nb}bars"] = {
                    "global_dl_db": round(float(ev_str15["tier_b_metrics"]["global_energy_atten_db"]), 3),
                    "mimo_gain_margin_db": ev_str15["m45_fit"]["mimo_gain_margin_db"],
                    "worst_5pct_amp_db": round(float(ev_str15["tier_b_metrics"]["worst_tail_5pct_amp_db"]), 3),
                    "small_gain_stable": ev_str15["m45_fit"]["small_gain_stable"],
                }

        # --- M5 Evaluation: Physical-SNR SPE + Tier-C Global FxNLMS & PBFDAF (strictly via RMT!) ---
        src_list = ["traffic", "karaoke", "construction", "rain"] if (rid in ("R03", "T01") and not quick) else ["traffic"]
        eff_ext_fb = fb_int * (10.0 ** (-ext_iso_db / 20.0))

        for tp, nb in m5_cfgs:
            sc = scene_cache[(tp, nb)]
            G_virt_true, _ = apply_effective_secondary_chain(sc["bar_to_ctrl"], spk, dsp_lat + adc_aa, fs_sim)
            # Run Physical-SNR Online SPE on this topology's virtual secondary path
            spe_res = run_physical_snr_online_spe(
                G_virt_true, fs_sim=fs_sim,
                duration_s=float(m5["spe_probe_duration_s"]),
                mic_output_snr_db=float(m5["spe_mic_output_snr_db"]),
                simulate_midrun_drift=(rid == "R03" and tp == "boundary_array" and nb == 6),
            )
            if rid == "R03" and tp == "boundary_array" and nb == 6:
                rmt_spe_audit["R03"]["online_spe_6b_boundary"] = {
                    k: v for k, v in spe_res.items() if k != "G_hat"
                }

            for src_name in src_list:
                if src_name == "traffic":
                    tb_dl = float(m45_ext_cache[(tp, nb)]["tier_b_metrics"]["global_energy_atten_db"])
                else:
                    ev_tb_s = evaluate_feedback_stabilized_scenario(
                        sc, spk, audio_map[src_name], n_train, n_eval,
                        fir_len=fir_len, dsp_loop_delay_us=dsp_lat, adc_dac_antialias_us=adc_aa,
                        reg_lambda_grid=lam_grid, ref_snr_db=ref_snr,
                        fb_residual_gain=fb_int, exterior_glass_isolation_db=ext_iso_db,
                        max_mimo_loop_gain=gamma_max, band_hz=band_modal,  # type: ignore[arg-type]
                    )
                    tb_dl = float(ev_tb_s["tier_b_metrics"]["global_energy_atten_db"])

                tc_res = run_tier_c_adaptive_benchmark(
                    scene_rirs=sc,
                    phys_monitor_rirs=phys_rirs,
                    rmt_estimator=rmt_cal["estimator"],
                    G_virt_hat=spe_res["G_hat"],
                    speaker=spk,
                    source_audio_sim=audio_map[src_name],
                    duration_s=float(m5["fxlms_duration_s"]),
                    eval_start_s=float(m5["fxlms_eval_start_s"]),
                    fir_len=int(m5["fxlms_fir_len"]),
                    dsp_loop_delay_us=dsp_lat,
                    adc_dac_antialias_us=adc_aa,
                    ref_snr_db=ref_snr,
                    eff_fb_gain=eff_ext_fb,
                    fxlms_mu=float(m5["fxlms_mu"]),
                    fxlms_leak=float(m5["fxlms_leak"]),
                    pbfdaf_blk=int(m5["pbfdaf_block_size"]),
                    pbfdaf_mu=float(m5["pbfdaf_mu"]),
                    band_hz=band_modal,  # type: ignore[arg-type]
                )

                ma = tc_res["tier_a_ism_metrics"]
                m_td = tc_res["fxlms_td"]["metrics"]
                m_pf = tc_res["pbfdaf_freq"]["metrics"]
                bench_rows.append({
                    "room_id": rid,
                    "split": sp_label,
                    "topology": tp,
                    "n_bars": nb,
                    "source": src_name,
                    "rmt_nmse_db": rmt_eval["heldout_global_nmse_db"],
                    "spe_modal_misalign_db": spe_res["final_modal_freq_misalignment_db"],
                    "tier_a_ism_dl_db": round(float(ma["global_energy_atten_db"]), 3),
                    "tier_b_stabilized_dl_db": round(tb_dl, 3),
                    "tier_c_fxlms_td_dl_db": round(float(m_td["global_energy_atten_db"]), 3),
                    "tier_c_fxlms_td_eta_pct": tc_res["fxlms_td"]["oracle_retention_pct"],
                    "tier_c_fxlms_td_cov3_pct": round(float(m_td["coverage_ge_3db_pct"]), 2),
                    "tier_c_fxlms_td_cov6_pct": round(float(m_td["coverage_ge_6db_pct"]), 2),
                    "tier_c_fxlms_td_p05_signed_db": round(float(m_td["p05_db"]), 3),
                    "tier_c_fxlms_td_p05_amp_db": round(float(m_td["worst_tail_5pct_amp_db"]), 3),
                    "tier_c_fxlms_td_failsafe": tc_res["fxlms_td"]["failsafe"]["reason_code"],
                    "tier_c_pbfdaf_dl_db": round(float(m_pf["global_energy_atten_db"]), 3),
                    "tier_c_pbfdaf_eta_pct": tc_res["pbfdaf_freq"]["oracle_retention_pct"],
                    "tier_c_pbfdaf_cov3_pct": round(float(m_pf["coverage_ge_3db_pct"]), 2),
                    "tier_c_pbfdaf_cov6_pct": round(float(m_pf["coverage_ge_6db_pct"]), 2),
                    "tier_c_pbfdaf_p05_amp_db": round(float(m_pf["worst_tail_5pct_amp_db"]), 3),
                    "td_m_mac_s": tc_res["mac_profile"]["time_domain_m_mac_s"],
                    "pbfdaf_m_mac_s": tc_res["mac_profile"]["pbfdaf_m_mac_s"],
                    "pbfdaf_speedup_x": tc_res["mac_profile"]["pbfdaf_speedup_factor"],
                })

                if rid == "R03" and src_name == "traffic":
                    r03_conv_curves[f"{tp}_{nb}bars"] = {
                        "td_prim": tc_res["fxlms_td"]["mse_prim_db"],
                        "td_res": tc_res["fxlms_td"]["mse_res_db"],
                        "pf_prim": tc_res["pbfdaf_freq"]["mse_prim_db"],
                        "pf_res": tc_res["pbfdaf_freq"]["mse_res_db"],
                    }

        print(f"  [Phase C] Room {rid} ({sp_label:<10}): M4.5 + RMT + SPE + Tier-C done in {time.time()-t_r:.1f}s")

    # --- Summarize M4.5 & M5 strictly on UNSEEN FINAL_TEST (T01-T04) ---
    m45_ft_summary: dict[str, Any] = {}
    for tp, nb in m45_cfgs:
        key = f"{tp}_{nb}bars"
        sub = [r for r in m45_records if r["split"] == "final_test" and r["topology"] == tp and r["n_bars"] == nb]
        m45_ft_summary[key] = {
            "n_rooms": len(sub),
            "tier_a_ism_mean_db": round(float(np.mean([r["tier_a_ism_dl_db"] for r in sub])), 3),
            "interior_5pct_stabilized_dl_db": round(float(np.mean([r["interior_5pct_dl_db"] for r in sub])), 3),
            "interior_5pct_min_mimo_gm_db": round(float(np.min([r["interior_5pct_mimo_gm_db"] for r in sub])), 2),
            "interior_5pct_max_p05_amp_db": round(float(np.max([r["interior_5pct_p05_amp_db"] for r in sub])), 3),
            "exterior_18db_stabilized_dl_db": round(float(np.mean([r["exterior_18db_dl_db"] for r in sub])), 3),
            "exterior_18db_eta_mean_pct": round(float(np.mean([r["exterior_18db_eta_pct"] for r in sub if r["exterior_18db_eta_pct"] is not None])), 2),
            "exterior_18db_min_mimo_gm_db": round(float(np.min([r["exterior_18db_mimo_gm_db"] for r in sub])), 2),
            "exterior_18db_cov3_pct": round(float(np.mean([r["exterior_18db_cov3_pct"] for r in sub])), 2),
            "exterior_18db_cov6_pct": round(float(np.mean([r["exterior_18db_cov6_pct"] for r in sub])), 2),
            "exterior_18db_p05_amp_db": round(float(np.mean([r["exterior_18db_p05_amp_db"] for r in sub])), 3),
        }

    m5_ft_summary: dict[str, Any] = {}
    for tp, nb in m5_cfgs:
        key = f"{tp}_{nb}bars"
        sub = [r for r in bench_rows if r["split"] == "final_test" and r["source"] == "traffic" and r["topology"] == tp and r["n_bars"] == nb]
        m5_ft_summary[key] = {
            "n_rooms": len(sub),
            "tier_a_mean_db": round(float(np.mean([r["tier_a_ism_dl_db"] for r in sub])), 3),
            "tier_b_mean_db": round(float(np.mean([r["tier_b_stabilized_dl_db"] for r in sub])), 3),
            "tier_c_fxlms_td_mean_db": round(float(np.mean([r["tier_c_fxlms_td_dl_db"] for r in sub])), 3),
            "tier_c_fxlms_td_cov3_pct": round(float(np.mean([r["tier_c_fxlms_td_cov3_pct"] for r in sub])), 2),
            "tier_c_fxlms_td_cov6_pct": round(float(np.mean([r["tier_c_fxlms_td_cov6_pct"] for r in sub])), 2),
            "tier_c_fxlms_td_p05_amp_db": round(float(np.mean([r["tier_c_fxlms_td_p05_amp_db"] for r in sub])), 3),
            "tier_c_fxlms_td_eta_pct": round(float(np.mean([r["tier_c_fxlms_td_eta_pct"] for r in sub if r["tier_c_fxlms_td_eta_pct"] is not None])), 2),
            "tier_c_pbfdaf_mean_db": round(float(np.mean([r["tier_c_pbfdaf_dl_db"] for r in sub])), 3),
            "tier_c_pbfdaf_cov3_pct": round(float(np.mean([r["tier_c_pbfdaf_cov3_pct"] for r in sub])), 2),
            "tier_c_pbfdaf_cov6_pct": round(float(np.mean([r["tier_c_pbfdaf_cov6_pct"] for r in sub])), 2),
            "tier_c_pbfdaf_p05_amp_db": round(float(np.mean([r["tier_c_pbfdaf_p05_amp_db"] for r in sub])), 3),
            "tier_c_pbfdaf_eta_pct": round(float(np.mean([r["tier_c_pbfdaf_eta_pct"] for r in sub if r["tier_c_pbfdaf_eta_pct"] is not None])), 2),
            "gap_a_to_b_db": round(float(np.mean([r["tier_a_ism_dl_db"] - r["tier_b_stabilized_dl_db"] for r in sub])), 3),
            "gap_b_to_c_td_db": round(float(np.mean([r["tier_b_stabilized_dl_db"] - r["tier_c_fxlms_td_dl_db"] for r in sub])), 3),
            "td_m_mac_s": sub[0]["td_m_mac_s"],
            "pbfdaf_m_mac_s": sub[0]["pbfdaf_m_mac_s"],
            "pbfdaf_speedup_x": sub[0]["pbfdaf_speedup_x"],
        }

    # --- Save Phase C JSONs, CSV & Plots ---
    PHASE_C_DIR.mkdir(parents=True, exist_ok=True)
    m45_payload = {
        "schema_version": "4.1.2",
        "milestone": "M4.5_feedback_stabilized_causal",
        "max_mimo_loop_gain_gamma": gamma_max,
        "exterior_glass_isolation_db": ext_iso_db,
        "final_test_by_config": m45_ft_summary,
        "r03_high_fb_15pct_stress": m45_r03_stress,
        "per_room_records": m45_records,
    }
    save_json(m45_payload, PHASE_C_DIR / "feedback_stability_m45.json")
    save_json(
        {"schema_version": "4.1.2", "milestone": "M5_virtual_sensing_and_spe", "rooms": rmt_spe_audit},
        PHASE_C_DIR / "virtual_sensing_spe_audit.json",
    )
    save_json(
        {
            "schema_version": "4.1.2",
            "milestone": "M5_tier_c_global_anc",
            "final_test_summary": m5_ft_summary,
            "r03_convergence_curves": r03_conv_curves,
        },
        PHASE_C_DIR / "global_anc_results.json",
    )

    with (PHASE_C_DIR / "controller_benchmark.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(bench_rows[0].keys()))
        w.writeheader()
        w.writerows(bench_rows)

    _plot_phase_c_visuals(m45_payload, bench_rows, r03_conv_curves, PHASE_C_DIR / "spatial_maps")

    # --- Evaluate Phase C Acceptance Gates (C0-C5) ---
    g_req = pc_cfg["phase_c_gates"]
    grad_ok = _verify_fxlms_gradient_finite_diff()
    m45_6b = m45_ft_summary["boundary_array_6bars"]
    m45_str6 = m45_r03_stress["boundary_array_6bars"]
    m5_6b = m5_ft_summary["boundary_array_6bars"]
    m5_4b = m5_ft_summary["boundary_array_4bars"]
    rmt_ft_mean = float(np.mean([rmt_spe_audit[r]["rmt_virtual_sensing"]["heldout_global_nmse_db"] for r in eval_room_ids if room_split_map[r] == "final_test"]))
    spe_r03 = rmt_spe_audit["R03"]["online_spe_6b_boundary"]["final_modal_freq_misalignment_db"]

    # Pick stronger Tier-C adaptive controller on 6B for gate reporting (both reported transparently!)
    best_c_6b_dl = max(m5_6b["tier_c_fxlms_td_mean_db"], m5_6b["tier_c_pbfdaf_mean_db"])
    use_pbf = m5_6b["tier_c_pbfdaf_mean_db"] >= m5_6b["tier_c_fxlms_td_mean_db"]
    best_c_lbl = "PBFDAF" if use_pbf else "GlobalFxNLMS"
    best_c_cov3 = m5_6b["tier_c_pbfdaf_cov3_pct"] if use_pbf else m5_6b["tier_c_fxlms_td_cov3_pct"]
    best_c_cov6 = m5_6b["tier_c_pbfdaf_cov6_pct"] if use_pbf else m5_6b["tier_c_fxlms_td_cov6_pct"]
    best_c_p05 = m5_6b["tier_c_pbfdaf_p05_amp_db"] if use_pbf else m5_6b["tier_c_fxlms_td_p05_amp_db"]

    gates = [
        evaluate_boolean_gate(
            "C0_FXLMS_GRADIENT_FINITE_DIFF",
            "C0: Analytical Filtered-X gradient matches numerical finite difference (<1e-6)",
            grad_ok,
            "runtime_gradient_check + tests/unit/test_phase_c_m45_m5.py",
            mandatory=True,
        ),
        evaluate_min_threshold_gate(
            "C1_M45_6B_MIMO_GAIN_MARGIN",
            "C1 [M4.5 6B Boundary | FINAL_TEST T01-T04 | Interior 5% FB]: Min MIMO Small-Gain Margin",
            m45_6b["interior_5pct_min_mimo_gm_db"],
            g_req["C1_m45_stabilized_min_margin_db"],
            "dB",
            "results/v4.1/phase_c/feedback_stability_m45.json::final_test_by_config.boundary_array_6bars",
            mandatory=True,
        ),
        evaluate_min_threshold_gate(
            "C1_M45_6B_EXTERIOR_GLOBAL_DL",
            "C1 [M4.5 6B Boundary | FINAL_TEST T01-T04 | Exterior 18dB Glass + 5% FBN]: Global ΔL",
            m45_6b["exterior_18db_stabilized_dl_db"],
            g_req["C1_m45_global_min_db"],
            "dB",
            "results/v4.1/phase_c/feedback_stability_m45.json::final_test_by_config.boundary_array_6bars",
            mandatory=True,
        ),
        evaluate_min_threshold_gate(
            "C1_M45_6B_HIGH_FB_15PCT_NO_HOWLING",
            "C1 [M4.5 6B Boundary | R03 Stress | Interior 15% FB + SNR 30 dB]: Global ΔL (No Howling)",
            m45_str6["global_dl_db"],
            0.0,
            "dB",
            "results/v4.1/phase_c/feedback_stability_m45.json::r03_high_fb_15pct_stress.boundary_array_6bars",
            mandatory=True,
        ),
        evaluate_max_threshold_gate(
            "C2_RMT_VIRTUAL_SENSING_NMSE",
            "C2 [M5 RMT Virtual Sensing | 8 Wall Mics -> 24 Virtual Pts | FINAL_TEST]: Held-Out NMSE",
            rmt_ft_mean,
            g_req["C2_rmt_max_nmse_db"],
            "dB",
            "results/v4.1/phase_c/virtual_sensing_spe_audit.json",
            mandatory=True,
        ),
        evaluate_max_threshold_gate(
            "C2_ONLINE_SPE_PHYSICAL_SNR_MISALIGN",
            "C2 [M5 Physical-SNR Online SPE | 15 dB at Mic Out | R03 6B]: Modal Freq Misalignment",
            spe_r03,
            g_req["C2_spe_max_misalign_db"],
            "dB",
            "results/v4.1/phase_c/virtual_sensing_spe_audit.json::rooms.R03.online_spe_6b_boundary",
            mandatory=True,
        ),
        evaluate_min_threshold_gate(
            "C3_M5_ADAPTIVE_6B_FINALTEST_GLOBAL_DL",
            f"C3 [M5 Tier-C {best_c_lbl} + RMT | 6B Boundary | FINAL_TEST T01-T04]: Global 80-250 Hz ΔL",
            best_c_6b_dl,
            g_req["C3_adaptive_global_min_db"],
            "dB",
            "results/v4.1/phase_c/global_anc_results.json::final_test_summary.boundary_array_6bars",
            mandatory=True,
        ),
        evaluate_min_threshold_gate(
            "C3_M5_ADAPTIVE_6B_FINALTEST_COV3",
            f"C3 [M5 Tier-C {best_c_lbl} + RMT | 6B Boundary | FINAL_TEST]: Coverage >= 3 dB",
            best_c_cov3,
            g_req["C3_adaptive_cov3_min_pct"],
            "%",
            "results/v4.1/phase_c/global_anc_results.json::final_test_summary.boundary_array_6bars",
            mandatory=True,
        ),
        evaluate_min_threshold_gate(
            "C3_M5_ADAPTIVE_6B_FINALTEST_COV6",
            f"C3 [M5 Tier-C {best_c_lbl} + RMT | 6B Boundary | FINAL_TEST]: Coverage >= 6 dB",
            best_c_cov6,
            g_req["C3_adaptive_cov6_min_pct"],
            "%",
            "results/v4.1/phase_c/global_anc_results.json::final_test_summary.boundary_array_6bars",
            mandatory=True,
        ),
        evaluate_max_threshold_gate(
            "C3_M5_ADAPTIVE_6B_FINALTEST_P05_AMP",
            f"C3 [M5 Tier-C {best_c_lbl} + RMT | 6B Boundary | FINAL_TEST]: Worst-5% Tail Amplification",
            best_c_p05,
            g_req["C3_adaptive_p05_amp_max_db"],
            "dB",
            "results/v4.1/phase_c/global_anc_results.json::final_test_summary.boundary_array_6bars",
            mandatory=True,
        ),
        evaluate_min_threshold_gate(
            "C5_SEPARATE_4BAR_ADAPTIVE_GLOBAL_DL",
            "C5 [SEPARATE 4B GATE | M5 Tier-C Best + RMT | 4B Boundary | FINAL_TEST]: Global ΔL",
            max(m5_4b["tier_c_fxlms_td_mean_db"], m5_4b["tier_c_pbfdaf_mean_db"]),
            g_req["C3_adaptive_global_min_db"],
            "dB",
            "results/v4.1/phase_c/global_anc_results.json::final_test_summary.boundary_array_4bars",
            mandatory=False,
        ),
        evaluate_boolean_gate("FUTURE_M6_FULL_ROBUSTNESS_MONTECARLO", "M6 Full Robustness & 100-Room Monte Carlo", None, "not_executed_in_phase_c", mandatory=False),
        evaluate_boolean_gate("FUTURE_M7_FIVE_MODES_INTEGRATION", "M7 Privacy / Transparency / Adaptive / Immersive Modes", None, "not_executed_in_phase_c", mandatory=False),
        evaluate_boolean_gate("FUTURE_M8_HARDWARE_WORKLOAD_BENCH", "M8 Full Hardware Profiling & Supervised Bench Measurements", None, "not_executed_in_phase_c", mandatory=False),
    ]

    manifest = collect_run_manifest(
        seed=int(pc_cfg["metadata"]["random_seed"]),
        config_paths=["configs/benchmarks/phase_c_gates.yaml", "configs/rooms/phase_b_rooms.yaml"],
        dataset_paths=[
            "data/input/traffic_urban_noise_48k.wav",
            "data/input/karaoke_neighbor_48k.wav",
            "data/input/construction_site_48k.wav",
            "data/input/nature_rain_stream_48k.wav",
        ],
        eval_window={"phase": "Phase C (M4.5 + M5)", "eval_rooms": eval_room_ids, "quick": quick},
    )
    verdict = compute_overall_verdict(gates, pass_verdict="GO FOR M6/M7 ROBUSTNESS & FIVE-MODES RESEARCH (NOT PCB)")
    verdict["schema_version"] = "4.1.2"
    verdict["phase"] = "Phase C (M4.5 Feedback Stabilizer + M5 Tier-C Adaptive Global MIMO)"
    verdict["pcb_hardware_signoff"] = "NO-GO (Requires M6 Monte Carlo, M7 Five Modes & M8 Bench Validation)"
    verdict["separate_4bar_status"] = next(g["status"] for g in verdict["gates"] if g["gate_id"] == "C5_SEPARATE_4BAR_ADAPTIVE_GLOBAL_DL")
    verdict["provenance"] = manifest
    save_json(verdict, PHASE_C_DIR / "acceptance_verdict.json")

    # --- Write Automated Phase C Report ---
    rpath = PHASE_C_DIR / "phase_c_report.md"
    lines: list[str] = []
    lines.append("# AAS-Bar Acoustic Research V4.1 — Phase C Report (M4.5 Nyquist Feedback Stabilizer & M5 Adaptive Global MIMO)\n")
    lines.append(
        f"**Phase B Base:** `2479f38` (`research/acoustic-v41`)  \n"
        f"**Generated (UTC):** `{manifest['timestamp_utc']}`  \n"
        f"**Phase C Verdict:** **`{verdict['overall']}`**  \n"
        f"**Separate 4-Bar Adaptive Gate (`C5`):** **`{verdict['separate_4bar_status']}`**  \n"
        f"**PCB / Hardware Sign-Off:** **`{verdict['pcb_hardware_signoff']}`**\n"
    )

    lines.append("## 1. Phase C Acceptance Gates (`C0–C5`)\n")
    lines.append("| Gate ID | Scope | Measured | Threshold | Status |\n|---|---|---|---|---|")
    for g in verdict["gates"]:
        lines.append(f"| `{g['gate_id']}` | `{'Mandatory' if g['mandatory'] else 'Advisory'}` | `{g['measured_value']}` | `{g['threshold']}` | **{g['status']}** |")

    lines.append("\n---\n## 2. M4.5 — MIMO Nyquist Feedback Stabilization (Unlocking 6B/8B/Hybrid)\n")
    lines.append("| Config (Unseen `FINAL_TEST T01–T04`) | Tier-A ISM | Interior 5% FB Stabilized ΔL (Min MIMO GM) | **Exterior 18 dB Glass + 5% FBN ΔL (Min MIMO GM)** | Exterior Cov ≥3 dB | Exterior P05 Amp | R03 Stress: Interior 15% FB + SNR 30 dB |\n|---|---|---|---|---|---|---|")
    for key, rec in m45_ft_summary.items():
        st15 = m45_r03_stress[key]
        lines.append(
            f"| `{key}` | `{rec['tier_a_ism_mean_db']:+.2f} dB` | `{rec['interior_5pct_stabilized_dl_db']:+.2f} dB` (`{rec['interior_5pct_min_mimo_gm_db']:.1f} dB`) | "
            f"**`{rec['exterior_18db_stabilized_dl_db']:+.2f} dB`** (`{rec['exterior_18db_min_mimo_gm_db']:.1f} dB`) | "
            f"`{rec['exterior_18db_cov3_pct']:.1f}%` | `{rec['exterior_18db_p05_amp_db']:.2f} dB` | "
            f"`{st15['global_dl_db']:+.2f} dB` (GM `{st15['mimo_gain_margin_db']:.1f} dB`) |"
        )

    lines.append("\n---\n## 3. M5 — Virtual Sensing (RMT) & Physical-SNR Online SPE\n")
    spe_r = rmt_spe_audit["R03"]["online_spe_6b_boundary"]
    dr = spe_r["drift_tracking_test"]
    lines.append(
        f"- **RMT Virtual Sensing (`8` real physical wall mics → `24` virtual living-zone sensors):** "
        f"Mean held-out NMSE on unseen `FINAL_TEST (T01–T04)` = **`{rmt_ft_mean:.2f} dB`**.\n"
        f"- **Physical-SNR Online SPE (`15 dB` SNR measured AT mic output, `160 ms` full RIR, `R03 6B`):** "
        f"RIR misalignment = **`{spe_r['final_rir_misalignment_db']:.2f} dB`**, modal frequency misalignment = **`{spe_r['final_modal_freq_misalignment_db']:.2f} dB`**.\n"
        f"- **Mid-Run Drift Recovery (`+2 dB` + `250 µs` shift on even bars):** Pre-reacq `{dr['pre_reacq_misalignment_db']:.2f} dB` → Post-reacq **`{dr['post_reacq_misalignment_db']:.2f} dB`** (`recovered={dr['recovered']}`).\n"
    )

    lines.append("\n---\n## 4. M5 — Tier-A vs Tier-B vs Tier-C Controller Benchmark (`FINAL_TEST T01–T04`, Traffic)\n")
    lines.append("| Config | Tier-A ISM | Tier-B M4.5 | **Tier-C Global FxNLMS (RMT)** | **Tier-C PBFDAF (RMT)** | Gap A→B | Gap B→C (TD) | TD MAC/s | PBFDAF MAC/s (Speedup) |\n|---|---|---|---|---|---|---|---|---|")
    for key, rec in m5_ft_summary.items():
        lines.append(
            f"| `{key}` | `{rec['tier_a_mean_db']:+.2f} dB` | `{rec['tier_b_mean_db']:+.2f} dB` | "
            f"**`{rec['tier_c_fxlms_td_mean_db']:+.2f} dB`** (Cov3 `{rec['tier_c_fxlms_td_cov3_pct']:.0f}%`) | "
            f"**`{rec['tier_c_pbfdaf_mean_db']:+.2f} dB`** (Cov3 `{rec['tier_c_pbfdaf_cov3_pct']:.0f}%`) | "
            f"`{rec['gap_a_to_b_db']:+.2f}` | `{rec['gap_b_to_c_td_db']:+.2f}` | "
            f"`{rec['td_m_mac_s']:.1f}M` | `{rec['pbfdaf_m_mac_s']:.1f}M` (`{rec['pbfdaf_speedup_x']:.1f}x`) |"
        )

    lines.append("\n### 4.1 Multi-Source Tier-C Benchmark (`T01` Unseen Final-Test Room, `6B Boundary`)\n")
    lines.append("| Source | Tier-A ISM | Tier-B M4.5 | Tier-C Global FxNLMS | Tier-C PBFDAF | Fail-Safe |\n|---|---|---|---|---|---|")
    for r in bench_rows:
        if r["room_id"] == "T01" and r["topology"] == "boundary_array" and r["n_bars"] == 6:
            lines.append(
                f"| **{r['source'].title()}** | `{r['tier_a_ism_dl_db']:+.2f} dB` | `{r['tier_b_stabilized_dl_db']:+.2f} dB` | "
                f"`{r['tier_c_fxlms_td_dl_db']:+.2f} dB` | `{r['tier_c_pbfdaf_dl_db']:+.2f} dB` | `{r['tier_c_fxlms_td_failsafe']}` |"
            )

    lines.append("\n### 4.2 Visual Evidence\n")
    lines.append("- [M4.5 MIMO Nyquist Feedback Stabilization](spatial_maps/v41_m45_feedback_stability.png)")
    lines.append("- [M5 Tier A vs B vs C & Adaptive Convergence](spatial_maps/v41_m5_tier_abc_convergence.png)")

    rpath.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "=" * 85)
    print(f"PHASE C COMPLETE in {time.time() - t0:.1f}s")
    print(f"PHASE C VERDICT : {verdict['overall']}")
    print(f"SEPARATE 4B GATE: {verdict['separate_4bar_status']}")
    print(f"REPORT WRITTEN  : {rpath}")
    print("=" * 85)
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser(description="AAS-Bar V4.1 Phase C Pipeline (M4.5 + M5)")
    parser.add_argument("--quick", action="store_true", help="Fast smoke run")
    args = parser.parse_args()
    run_phase_c(quick=args.quick)


if __name__ == "__main__":
    main()
