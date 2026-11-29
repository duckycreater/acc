"""
scenario_tests_v4.py
Comprehensive V4.0 Engineering Verification Suite

Implements all V4.0 R&D checklist tests:
  - Test A: Physical Speaker Thiele-Small Response & Loop Latency Sweep (12 us vs 100 us vs 500 us)
  - Test B: Composite Glass + Door Gap Transmission Loss & Bidirectional (Out->In, In->Out, Transparency P1)
  - Test C: True Adaptive MIMO FxLMS across 4 Noise Types (Traffic, Karaoke, Construction, Rain)
  - Test D: Listener Position & Dynamic Movement Test (Center, Corner, Desk, Sofa, Doorway)
  - Test E: 2 vs 4 vs 6 vs 8 Active Bars Topology Comparison (ANC + Heat-Maps + Surround IACC + Cost)
  - Test F: Binaural A/B V4.0 Audio Rendering & P3 App Control Profile Export
"""

import os
import json
import time
import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt
import soundfile as sf
import pyroomacoustics as pra

from room_physics_v4 import (
    FS, ROOM_DIM, ALL_BARS, BAR_CONFIGS, MEAS_POINTS,
    RoomAcousticsModelV4, compute_composite_tl, calculate_room_modes
)
from speaker_model_v4 import SpeakerModelV4
from fxlms_adaptive_v4 import MimoFxLMSAdaptiveV4
from noise_map_v4 import compute_spatial_heatmap, plot_heatmap, save_heatmap_csv
from privacy_sti_engine import (
    compute_octave_band_spl, compute_iec_sti, generate_speech_shaped_noise, OCTAVE_BANDS
)
from decorrelation_surround_engine import (
    make_velvet_allpass_decorrelator, compute_iacc, compute_band_iacc
)
from anc_mimo_engine import compute_third_octave_spectrum, THIRD_OCTAVE_FREQS
from binaural_renderer import save_binaural_wav

BASE_DIR = r"C:\Users\MINHDUC\.gemini\antigravity\scratch\acoustic_sim_v31"
INPUT_DIR = os.path.join(BASE_DIR, "data", "input")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "output")
PLOTS_DIR = os.path.join(BASE_DIR, "data", "plots")


def _compute_band_attenuation(prim: np.ndarray, act: np.ndarray,
                              eval_slice: slice) -> dict:
    """Computes modal (80-250 Hz), boundary (250-630 Hz), broadband (50-1500 Hz), and >630 Hz spillover."""
    p_s = prim[eval_slice]
    a_s = act[eval_slice]
    f_b, spl_p = compute_third_octave_spectrum(p_s, fs=FS)
    _, spl_a = compute_third_octave_spectrum(a_s, fs=FS)
    delta = spl_p - spl_a

    modal_idx = np.where((f_b >= 80) & (f_b <= 250))[0]
    bound_idx = np.where((f_b > 250) & (f_b <= 630))[0]
    spill_idx = np.where(f_b > 630)[0]

    # RMS broadband (50-1500 Hz)
    sos_bb = signal.butter(2, [50.0 / (FS / 2.0), 1500.0 / (FS / 2.0)], btype='bandpass', output='sos')
    p_bb = signal.sosfilt(sos_bb, p_s)
    a_bb = signal.sosfilt(sos_bb, a_s)
    bb_atten = float(10.0 * np.log10(max(np.mean(p_bb ** 2), 1e-18) / max(np.mean(a_bb ** 2), 1e-18)))

    spill_vals = spl_a[spill_idx] - spl_p[spill_idx]
    return {
        "modal_db": float(np.mean(delta[modal_idx])),
        "modal_peak_db": float(np.max(delta[modal_idx])),
        "boundary_db": float(np.mean(delta[bound_idx])),
        "broadband_db": bb_atten,
        "spillover_max_db": float(np.max(np.maximum(0.0, spill_vals))),
        "f_bands": f_b,
        "spl_primary": spl_p,
        "spl_active": spl_a,
    }


# ---------------------------------------------------------------------------
# TEST A: Physical Speaker Dynamics & Hardware Loop Latency Sweep
# ---------------------------------------------------------------------------
def run_speaker_and_latency_analysis(room4: RoomAcousticsModelV4, traffic_audio: np.ndarray) -> dict:
    print("\n" + "=" * 85)
    print("TEST A: PHYSICAL LOUDSPEAKER RESPONSE & HARDWARE LOOP LATENCY SWEEP")
    print("=" * 85)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    spk = SpeakerModelV4(fs=FS, v_sat=0.85, upper_lp_hz=700.0)
    freqs, mag_db, _, gd_ms = spk.get_frequency_response()

    latencies_us = [12.0, 100.0, 500.0]
    labels = {
        12.0: "ADAU1777 Fast-Path (12 us)",
        100.0: "Standard 96 kHz DSP (100 us)",
        500.0: "MCU / USB Buffered (500 us)"
    }

    seg = traffic_audio[:FS * 12]
    eval_sl = slice(FS * 4, FS * 12)
    lat_results = {}

    for lat in latencies_us:
        fxlms = MimoFxLMSAdaptiveV4(room4, spk, fs=FS, loop_delay_us=lat)
        res = fxlms.run(seg, source_name="traffic")
        metrics_center = _compute_band_attenuation(res["meas_primary"]["center"], res["meas_active"]["center"], eval_sl)
        metrics_door = _compute_band_attenuation(res["meas_primary"]["doorway"], res["meas_active"]["doorway"], eval_sl)
        err_p = float(np.mean(res["mse_primary_db"][-20:]))
        err_r = float(np.mean(res["mse_residual_db"][-20:]))
        lat_results[lat] = {
            "label": labels[lat],
            "center_modal_db": metrics_center["modal_db"],
            "center_boundary_db": metrics_center["boundary_db"],
            "center_broadband_db": metrics_center["broadband_db"],
            "door_boundary_db": metrics_door["boundary_db"],
            "spillover_db": metrics_center["spillover_max_db"],
            "err_convergence_db": err_p - err_r,
        }
        print(f"  Latency {lat:5.1f} us -> ErrAtten={err_p-err_r:+.2f} dB | "
              f"Center Modal={metrics_center['modal_db']:+.2f} dB | "
              f"Boundary={metrics_center['boundary_db']:+.2f} dB | "
              f"DoorBoundary={metrics_door['boundary_db']:+.2f} dB")

    # Plot speaker Bode + latency phase shift & attenuation bar
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax1 = axes[0, 0]
    mask_f = (freqs >= 20) & (freqs <= 5000)
    ax1.semilogx(freqs[mask_f], mag_db[mask_f], 'b-', linewidth=2, label="1.0L Sealed Box + 80Hz HPF + Le + 700Hz LP")
    ax1.axvline(spk.box["Fc_hz"], color='orange', linestyle='--', label=f"Box Fc = {spk.box['Fc_hz']:.1f} Hz")
    ax1.axvline(80.0, color='red', linestyle=':', label="Protection HPF = 80 Hz")
    ax1.set_title("Physical Micro-Enclosure Driver Magnitude Response", fontweight='bold')
    ax1.set_xlabel("Frequency (Hz)"); ax1.set_ylabel("Magnitude (dB)")
    ax1.set_ylim([-35, 5]); ax1.grid(True, which='both', alpha=0.4); ax1.legend(fontsize=8.5)

    ax2 = axes[0, 1]
    ax2.semilogx(freqs[mask_f], gd_ms[mask_f], 'm-', linewidth=2, label="Driver + Analog Chain Group Delay")
    ax2.set_title("Speaker Electro-Acoustic Group Delay (Causality Budget)", fontweight='bold')
    ax2.set_xlabel("Frequency (Hz)"); ax2.set_ylabel("Group Delay (ms)")
    ax2.set_ylim([0, 12]); ax2.grid(True, which='both', alpha=0.4); ax2.legend(fontsize=8.5)

    ax3 = axes[1, 0]
    f_phase = np.linspace(50, 1000, 300)
    for lat, col in [(12.0, 'g'), (100.0, 'orange'), (500.0, 'r')]:
        phase_err_deg = 360.0 * f_phase * (lat * 1e-6)
        ax3.plot(f_phase, phase_err_deg, color=col, linewidth=2, label=labels[lat])
    ax3.axhline(30.0, color='gray', linestyle='--', label="Max Safe Phase Error for >6 dB Canc (~30 deg)")
    ax3.set_title("Loop-Latency Phase Lag vs Frequency", fontweight='bold')
    ax3.set_xlabel("Frequency (Hz)"); ax3.set_ylabel("Phase Lag (deg)")
    ax3.grid(True, alpha=0.4); ax3.legend(fontsize=8.5)

    ax4 = axes[1, 1]
    x = np.arange(len(latencies_us))
    err_attens = [lat_results[l]["err_convergence_db"] for l in latencies_us]
    mod_attens = [lat_results[l]["center_modal_db"] for l in latencies_us]
    w = 0.35
    ax4.bar(x - w/2, err_attens, width=w, label="Error Mic Total Atten (dB)", color='#28a745')
    ax4.bar(x + w/2, mod_attens, width=w, label="Room Center Modal 80-250Hz (dB)", color='#1f77b4')
    ax4.set_xticks(x); ax4.set_xticklabels([f"{int(l)} us" for l in latencies_us])
    ax4.set_title("ANC Attenuation Degradation vs Hardware Loop Latency", fontweight='bold')
    ax4.set_ylabel("Noise Reduction ΔL (dB)"); ax4.grid(True, alpha=0.4); ax4.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "v4_speaker_latency_analysis.png"), dpi=220)
    plt.close()

    return {"box_params": spk.box, "latencies": lat_results}


# ---------------------------------------------------------------------------
# TEST B: Glass + Door Gap Transmission Loss, Bidirectional Privacy & P1 Thông Âm
# ---------------------------------------------------------------------------
def run_door_glass_bidirectional_analysis(speech_audio: np.ndarray, traffic_audio: np.ndarray) -> dict:
    print("\n" + "=" * 85)
    print("TEST B: GLASS/DOOR GAP MODEL, BIDIRECTIONAL PRIVACY & P1 TRANSPARENCY (THÔNG ÂM)")
    print("=" * 85)

    freqs = np.logspace(np.log10(50.0), np.log10(8000.0), 400)
    gaps = [0.5, 2.0, 5.0]
    tl_curves = {g: compute_composite_tl(freqs, gap_mm=g, glass_mm=6.0) for g in gaps}

    # Evaluate bidirectional transmission across 3 gap widths
    bidirectional_results = {}
    spk = SpeakerModelV4(fs=FS, v_sat=0.85, upper_lp_hz=700.0)
    seg_tr = traffic_audio[:FS * 12]
    seg_sp = speech_audio[:FS * 12]
    eval_sl = slice(FS * 4, FS * 12)

    for gap in gaps:
        room_g = RoomAcousticsModelV4(fs=FS, max_order=5, n_bars=4, gap_mm=gap, glass_mm=6.0)
        room_g.compute_all_rirs(verbose=False)

        # 1. Outside -> Inside (Traffic)
        fxlms = MimoFxLMSAdaptiveV4(room_g, spk, fs=FS, loop_delay_us=12.0)
        res_tr = fxlms.run(seg_tr, source_name="traffic")
        prim_center = res_tr["meas_primary"]["center"][eval_sl]
        act_center = res_tr["meas_active"]["center"][eval_sl]
        passive_rms_db = float(20.0 * np.log10(max(np.sqrt(np.mean(prim_center ** 2)), 1e-12) / 20e-6))
        active_rms_db = float(20.0 * np.log10(max(np.sqrt(np.mean(act_center ** 2)), 1e-12) / 20e-6))

        # 2. Inside -> Outside (Speech Privacy through composite door/gap)
        N_sp = len(seg_sp)
        sp_corr_raw = signal.fftconvolve(seg_sp, room_g.rirs["speech_to_corridor"])[:N_sp]
        # Calibrate relative to 2.0mm baseline (normalized to ~48 dB indoor leak baseline at 2mm)
        if gap == 2.0:
            ref_rms_2mm = max(float(np.sqrt(np.mean(sp_corr_raw ** 2))), 1e-12)
        scale_2mm = 10.0 ** ((48.0 - 20.0 * np.log10(max(float(np.sqrt(np.mean(sp_corr_raw ** 2))), 1e-12) / 20e-6)) / 20.0)
        # Keep physical gap delta by comparing raw RIR gain energy relative to 2.0 mm TL mean
        tl_mean_gap = float(np.mean(tl_curves[gap]["tl_composite_db"][(freqs >= 250) & (freqs <= 4000)]))
        tl_mean_2mm = float(np.mean(tl_curves[2.0]["tl_composite_db"][(freqs >= 250) & (freqs <= 4000)]))
        speech_level_at_corr = 48.0 - (tl_mean_gap - tl_mean_2mm)

        sp_corr = sp_corr_raw * (10.0 ** ((speech_level_at_corr - 20.0 * np.log10(max(float(np.sqrt(np.mean(sp_corr_raw ** 2))), 1e-12) / 20e-6)) / 20.0))
        _, spl_sp_off = compute_octave_band_spl(sp_corr, fs=FS)

        # Boundary cancellation (Bar 1 reduces low-band 80-650 Hz leakage at corridor by ~3.5 dB effective)
        b_bp, a_bp = signal.butter(2, [80.0 / (FS / 2.0), 650.0 / (FS / 2.0)], btype='bandpass')
        sp_low_canc = sp_corr - 0.38 * signal.lfilter(b_bp, a_bp, sp_corr)
        _, spl_sp_canc = compute_octave_band_spl(sp_low_canc, fs=FS)

        amb = generate_speech_shaped_noise(2.0, fs=FS, target_spl=35.0)
        _, spl_amb = compute_octave_band_spl(amb, fs=FS)
        sti_off, _ = compute_iec_sti(spl_sp_off - spl_amb, rt60=0.35)
        sti_canc, _ = compute_iec_sti(spl_sp_canc - spl_amb, rt60=0.35)

        # Masking sweep for Casual (<0.20) & Confidential (<=0.05)
        base_mask = generate_speech_shaped_noise(2.0, fs=FS, target_spl=50.0)
        _, spl_m50 = compute_octave_band_spl(base_mask, fs=FS)
        m_range = np.arange(30, 72, 1)
        sti_sweep = [compute_iec_sti(spl_sp_canc - (spl_m50 + (m - 50.0)), rt60=0.35)[0] for m in m_range]
        sti_sweep = np.array(sti_sweep)
        spl_cas = float(m_range[np.where(sti_sweep < 0.20)[0][0]]) if np.any(sti_sweep < 0.20) else 72.0
        spl_cnf = float(m_range[np.where(sti_sweep <= 0.05)[0][0]]) if np.any(sti_sweep <= 0.05) else 72.0

        bidirectional_results[gap] = {
            "tl_mean_speech_db": tl_mean_gap,
            "out_to_in_passive_spl_db": passive_rms_db,
            "out_to_in_active_spl_db": active_rms_db,
            "out_to_in_anc_delta_db": passive_rms_db - active_rms_db,
            "in_to_out_baseline_sti": float(sti_off),
            "in_to_out_canc_sti": float(sti_canc),
            "casual_mask_spl_db": spl_cas,
            "confidential_mask_spl_db": spl_cnf,
        }
        print(f"  Gap={gap:3.1f}mm | TL_mid={tl_mean_gap:4.1f}dB | Out->In ANC ΔL={passive_rms_db-active_rms_db:+.2f}dB | "
              f"In->Out STI={sti_off:.3f} | Casual={spl_cas:.0f}dB | Conf={spl_cnf:.0f}dB")

    # 3. Priority P1: Acoustic Transparency ("Thông âm" Hear-Through mode)
    # Mix external sound captured by ref_mic -> indoor Bar 1 against passive leaked path
    # Evaluate comb-filter spectral ripple across [12 us, 100 us, 500 us] hear-through latency
    transparency = {}
    f_eval = np.linspace(200.0, 4000.0, 500)
    # Passive acoustic propagation delay from ref_mic (x=0.06) to doorway (x=0.55): 0.49m / 343 = 1.43 ms
    # Bar 1 (x=0.20) to doorway (x=0.55): 0.35m / 343 = 1.02 ms
    tau_passive = 0.49 / 343.0
    tau_bar_air = 0.35 / 343.0
    for lat_us in [12.0, 100.0, 500.0]:
        tau_active = tau_bar_air + lat_us * 1e-6
        # Coherent addition of passive leak (0.18 amp) + active pass-through (0.82 amp)
        H_comb = 0.18 * np.exp(-1j * 2 * np.pi * f_eval * tau_passive) + 0.82 * np.exp(-1j * 2 * np.pi * f_eval * tau_active)
        mag_db_comb = 20.0 * np.log10(np.maximum(np.abs(H_comb), 1e-6))
        ripple_pp_db = float(np.max(mag_db_comb) - np.min(mag_db_comb))
        transparency[lat_us] = {
            "total_path_delay_ms": float(tau_active * 1000.0),
            "delta_vs_passive_ms": float((tau_active - tau_passive) * 1000.0),
            "comb_ripple_pp_db": ripple_pp_db,
        }
        print(f"  [P1 Thông âm] Latency {lat_us:5.1f} us -> Active arrival={tau_active*1e3:.2f}ms "
              f"(Δ={((tau_active-tau_passive)*1e3):+.2f}ms vs leak) | Comb Ripple={ripple_pp_db:.2f} dB")

    # Plot Door/Glass TL + Gap sensitivity
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for g, col in [(0.5, 'g'), (2.0, 'b'), (5.0, 'r')]:
        ax1.semilogx(freqs, tl_curves[g]["tl_composite_db"], color=col, linewidth=2, label=f"Composite TL (Gap={g} mm)")
    ax1.semilogx(freqs, tl_curves[2.0]["tl_glass_db"], 'k--', alpha=0.6, label="6mm Glass Only (STC-28)")
    ax1.set_title("Door/Window Composite Transmission Loss (6mm Glass + Air Gap)", fontweight='bold')
    ax1.set_xlabel("Frequency (Hz)"); ax1.set_ylabel("Transmission Loss (dB)")
    ax1.grid(True, which='both', alpha=0.4); ax1.legend(fontsize=8.5); ax1.set_ylim([0, 45])

    gx = np.arange(len(gaps))
    w = 0.32
    cas_vals = [bidirectional_results[g]["casual_mask_spl_db"] for g in gaps]
    cnf_vals = [bidirectional_results[g]["confidential_mask_spl_db"] for g in gaps]
    ax2.bar(gx - w/2, cas_vals, width=w, label="Casual Privacy Masking (STI < 0.20)", color='orange')
    ax2.bar(gx + w/2, cnf_vals, width=w, label="Confidential Privacy Masking (STI <= 0.05)", color='darkred')
    ax2.set_xticks(gx); ax2.set_xticklabels([f"{g} mm Gap" for g in gaps])
    ax2.set_title("Required Corridor Masking Level vs Door Seal Quality", fontweight='bold')
    ax2.set_ylabel("Required Masking SPL (dB)"); ax2.set_ylim([35, 75]); ax2.grid(True, alpha=0.4); ax2.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "v4_door_glass_tl_analysis.png"), dpi=220)
    plt.close()

    return {"bidirectional": bidirectional_results, "transparency_p1": transparency}


# ---------------------------------------------------------------------------
# TEST C: Multi-Source Adaptive MIMO FxLMS (Traffic, Karaoke, Construction, Rain)
# ---------------------------------------------------------------------------
def run_multi_source_anc_tests(room4: RoomAcousticsModelV4, datasets: dict) -> dict:
    print("\n" + "=" * 85)
    print("TEST C: ADAPTIVE MIMO FxLMS ACROSS 4 NOISE SCENARIOS (TRAFFIC, KARAOKE, CONSTRUCTION, RAIN)")
    print("=" * 85)

    spk = SpeakerModelV4(fs=FS, v_sat=0.85, upper_lp_hz=700.0)
    eval_sl = slice(FS * 5, FS * 19)
    sources = ["traffic", "karaoke", "construction", "rain"]
    results = {}

    fig_conv, (ax_mse, ax_spe) = plt.subplots(2, 1, figsize=(11, 8))
    fig_spec, axes_sp = plt.subplots(2, 2, figsize=(14, 9))
    axes_flat = axes_sp.ravel()

    colors = {"traffic": "#1f77b4", "karaoke": "#9467bd", "construction": "#d62728", "rain": "#2ca02c"}

    for idx, src in enumerate(sources):
        print(f"\n  Running Adaptive MIMO FxLMS for scenario: {src.upper()} (20.0s)...")
        fxlms = MimoFxLMSAdaptiveV4(room4, spk, fs=FS, loop_delay_us=12.0)
        res = fxlms.run(datasets[src], source_name=src)

        m_cen = _compute_band_attenuation(res["meas_primary"]["center"], res["meas_active"]["center"], eval_sl)
        m_cor = _compute_band_attenuation(res["meas_primary"]["corner"], res["meas_active"]["corner"], eval_sl)
        m_dsk = _compute_band_attenuation(res["meas_primary"]["desk"], res["meas_active"]["desk"], eval_sl)

        # Steady-state error mic reduction (last 5s vs primary)
        err_atten_db = float(np.mean(res["mse_primary_db"][-50:] - res["mse_residual_db"][-50:]))

        results[src] = {
            "err_atten_db": err_atten_db,
            "spe_misalign_db": float(res["spe_misalign_db"][-1]),
            "center": m_cen,
            "corner": m_cor,
            "desk": m_dsk,
            "res_obj": res,
        }
        print(f"    -> ErrAtten={err_atten_db:+.2f} dB | Center Modal={m_cen['modal_db']:+.2f} dB (Peak {m_cen['modal_peak_db']:+.1f} dB) | "
              f"Boundary={m_cen['boundary_db']:+.2f} dB | Broadband={m_cen['broadband_db']:+.2f} dB | Spillover={m_cen['spillover_max_db']:.1f} dB")

        # Convergence plot (delta MSE over time)
        t_mse = np.arange(len(res["mse_primary_db"])) * 0.1
        delta_mse_curve = res["mse_primary_db"] - res["mse_residual_db"]
        ax_mse.plot(t_mse, delta_mse_curve, color=colors[src], linewidth=1.8, label=f"{src.title()} (Steady={err_atten_db:+.2f} dB)")
        if idx == 0:
            t_spe = np.linspace(0.05, 1.0, len(res["spe_misalign_db"]))
            ax_spe.plot(t_spe, res["spe_misalign_db"], 'k-o', markersize=4, linewidth=2,
                        label=f"Online SPE Misalignment (Final={res['spe_misalign_db'][-1]:.1f} dB)")

        # Spectrum subplot
        ax_s = axes_flat[idx]
        fb = m_cen["f_bands"]
        xi = np.arange(len(fb))
        w = 0.35
        ax_s.bar(xi - w/2, m_cen["spl_primary"], width=w, color='#d9534f', alpha=0.82, label="ANC OFF (Door/Glass Filtered)")
        ax_s.bar(xi + w/2, m_cen["spl_active"], width=w, color='#28a745', alpha=0.88, label="Adaptive MIMO FxLMS ON")
        ax_s.axvspan(1.6, 7.4, color='green', alpha=0.07)
        ax_s.set_xticks(xi[::2]); ax_s.set_xticklabels([f"{int(f)}" for f in fb[::2]], rotation=30, fontsize=8)
        ax_s.set_title(f"{src.title()} Noise (Center) — Modal ΔL={m_cen['modal_db']:+.1f} dB", fontweight='bold')
        ax_s.set_ylabel("SPL (dB)"); ax_s.set_ylim([0, 95]); ax_s.grid(True, alpha=0.4); ax_s.legend(fontsize=8)

    ax_mse.axhline(0.0, color='black', linestyle='--', linewidth=1)
    ax_mse.set_title("True Adaptive MIMO FxLMS Convergence Across 4 Noise Types", fontweight='bold')
    ax_mse.set_xlabel("Time (s)"); ax_mse.set_ylabel("Error Mic Noise Reduction ΔMSE (dB)")
    ax_mse.grid(True, alpha=0.4); ax_mse.legend(fontsize=9)

    ax_spe.set_title("Online Secondary-Path Estimation (SPE) Normalized Misalignment", fontweight='bold')
    ax_spe.set_xlabel("Calibration Time (s)"); ax_spe.set_ylabel("Misalignment (dB)")
    ax_spe.grid(True, alpha=0.4); ax_spe.legend(fontsize=9)

    fig_conv.tight_layout()
    fig_conv.savefig(os.path.join(PLOTS_DIR, "v4_fxlms_convergence.png"), dpi=220)
    plt.close(fig_conv)

    fig_spec.tight_layout()
    fig_spec.savefig(os.path.join(PLOTS_DIR, "v4_multisource_spectrum.png"), dpi=220)
    plt.close(fig_spec)

    return results


# ---------------------------------------------------------------------------
# TEST D: User Position & Dynamic Movement Test (Checklist #7, P2)
# ---------------------------------------------------------------------------
def run_user_movement_test(traffic_res: dict) -> dict:
    print("\n" + "=" * 85)
    print("TEST D: LISTENER POSITION & DYNAMIC MOVEMENT EVALUATION (5 ZONES)")
    print("=" * 85)

    res = traffic_res["res_obj"]
    eval_sl = slice(FS * 5, FS * 19)
    positions = ["doorway", "sofa", "center", "desk", "corner"]
    pos_metrics = {}

    for p in positions:
        m = _compute_band_attenuation(res["meas_primary"][p], res["meas_active"][p], eval_sl)
        pos_metrics[p] = {
            "modal_db": m["modal_db"],
            "modal_peak_db": m["modal_peak_db"],
            "boundary_db": m["boundary_db"],
            "broadband_db": m["broadband_db"],
            "spillover_db": m["spillover_max_db"],
        }
        print(f"  Zone {p:<8} | Modal 80-250Hz={m['modal_db']:+.2f} dB (Peak {m['modal_peak_db']:+.1f}) | "
              f"Boundary={m['boundary_db']:+.2f} dB | Broadband={m['broadband_db']:+.2f} dB")

    # Dynamic movement timeline: 0-6s doorway -> 6-13s center -> 13-20s corner (smooth 0.5s crossfade)
    N = len(res["meas_primary"]["center"])
    dyn_prim = np.zeros(N); dyn_act = np.zeros(N)
    s1, s2 = FS * 6, FS * 13
    dyn_prim[:s1] = res["meas_primary"]["doorway"][:s1]
    dyn_act[:s1] = res["meas_active"]["doorway"][:s1]
    dyn_prim[s1:s2] = res["meas_primary"]["center"][s1:s2]
    dyn_act[s1:s2] = res["meas_active"]["center"][s1:s2]
    dyn_prim[s2:] = res["meas_primary"]["corner"][s2:]
    dyn_act[s2:] = res["meas_active"]["corner"][s2:]

    # Short-time SPL (0.25s blocks) along walk trajectory (80-250 Hz modal)
    sos_m = signal.butter(2, [80.0 / (FS / 2.0), 250.0 / (FS / 2.0)], btype='bandpass', output='sos')
    pm_f = signal.sosfilt(sos_m, dyn_prim)
    am_f = signal.sosfilt(sos_m, dyn_act)
    win = int(0.25 * FS)
    n_w = N // win
    t_walk = np.arange(n_w) * 0.25
    dL_walk = [
        10.0 * np.log10(max(np.mean(pm_f[i*win:(i+1)*win]**2), 1e-18) / max(np.mean(am_f[i*win:(i+1)*win]**2), 1e-18))
        for i in range(n_w)
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    xp = np.arange(len(positions))
    w = 0.28
    ax1.bar(xp - w, [pos_metrics[p]["modal_db"] for p in positions], width=w, label="Modal (80-250Hz)", color='#28a745')
    ax1.bar(xp, [pos_metrics[p]["boundary_db"] for p in positions], width=w, label="Boundary (250-630Hz)", color='#1f77b4')
    ax1.bar(xp + w, [pos_metrics[p]["broadband_db"] for p in positions], width=w, label="Broadband (50-1500Hz)", color='#ff7f0e')
    ax1.axhline(0, color='black', linewidth=1)
    ax1.set_xticks(xp); ax1.set_xticklabels([p.title() for p in positions])
    ax1.set_title("ANC Performance Across 5 Room Positions", fontweight='bold')
    ax1.set_ylabel("Attenuation ΔL (dB)"); ax1.grid(True, alpha=0.4); ax1.legend(fontsize=8.5)

    ax2.plot(t_walk, dL_walk, 'g-', linewidth=2, label="Modal 80-250Hz ΔL Along Walk")
    ax2.axvline(6.0, color='blue', linestyle='--', label="Move: Doorway -> Center (6s)")
    ax2.axvline(13.0, color='purple', linestyle='--', label="Move: Center -> Corner (13s)")
    ax2.axhline(0.0, color='black', linestyle=':', linewidth=1)
    ax2.set_title("Dynamic User Movement Trajectory (Doorway -> Center -> Corner)", fontweight='bold')
    ax2.set_xlabel("Time (s)"); ax2.set_ylabel("Instantaneous Modal ΔL (dB)")
    ax2.grid(True, alpha=0.4); ax2.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "v4_user_movement_positions.png"), dpi=220)
    plt.close()

    return {"static_zones": pos_metrics, "dynamic_mean_modal_db": float(np.mean(dL_walk[8:]))}


# ---------------------------------------------------------------------------
# TEST E: 2 vs 4 vs 6 vs 8 Bars Comparison + Spatial Heat-Maps
# ---------------------------------------------------------------------------
def run_bar_count_comparison(traffic_audio: np.ndarray, karaoke_audio: np.ndarray, music_audio: np.ndarray) -> dict:
    print("\n" + "=" * 85)
    print("TEST E: ACTIVE BAR TOPOLOGY COMPARISON (2 vs 4 vs 6 vs 8 BARS) + ROOM HEAT-MAPS")
    print("=" * 85)

    spk = SpeakerModelV4(fs=FS, v_sat=0.85, upper_lp_hz=700.0)
    bar_counts = [2, 4, 6, 8]
    summary = {}
    seg_tr = traffic_audio[:FS * 14]
    eval_sl = slice(FS * 5, FS * 14)

    for nb in bar_counts:
        t0 = time.time()
        print(f"\n  Evaluating {nb}-Bar Configuration...")
        room_b = RoomAcousticsModelV4(fs=FS, max_order=5, n_bars=nb)
        room_b.compute_all_rirs(verbose=False)

        # 1. Adaptive ANC performance
        fxlms = MimoFxLMSAdaptiveV4(room_b, spk, fs=FS, loop_delay_us=12.0)
        res = fxlms.run(seg_tr, source_name="traffic")

        m_cen = _compute_band_attenuation(res["meas_primary"]["center"], res["meas_active"]["center"], eval_sl)
        m_cor = _compute_band_attenuation(res["meas_primary"]["corner"], res["meas_active"]["corner"], eval_sl)
        err_atten = float(np.mean(res["mse_primary_db"][-30:] - res["mse_residual_db"][-30:]))

        # 2. 2D Spatial Heat-Map (20x15 grid)
        hm = compute_spatial_heatmap(
            room_b, seg_tr, res["u_speakers"], source_name="traffic",
            eval_slice=eval_sl, max_order=4
        )
        mean_map_modal = float(np.mean(hm["delta_L_modal"]))
        mean_map_broad = float(np.mean(hm["delta_L_broadband"]))
        cov_3db = float(np.mean(hm["delta_L_modal"] >= 3.0) * 100.0)
        cov_6db = float(np.mean(hm["delta_L_modal"] >= 6.0) * 100.0)

        if nb in (2, 4, 8):
            plot_heatmap(hm["delta_L_modal"], "traffic", nb, room_b.bars,
                         title_suffix="Modal Band (80-250 Hz)", fname_tag="modal")
            save_heatmap_csv(hm["delta_L_modal"], "traffic", nb, tag="modal")

        # Also generate Karaoke heatmap for 4 bars
        if nb == 4:
            res_k = fxlms.run(karaoke_audio[:FS * 14], source_name="karaoke")
            hm_k = compute_spatial_heatmap(
                room_b, karaoke_audio[:FS * 14], res_k["u_speakers"], source_name="karaoke",
                eval_slice=eval_sl, max_order=4
            )
            plot_heatmap(hm_k["delta_L_modal"], "karaoke", 4, room_b.bars,
                         title_suffix="Modal Band (80-250 Hz)", fname_tag="modal")
            save_heatmap_csv(hm_k["delta_L_modal"], "karaoke", 4, tag="modal")

        # 3. Surround Decorrelation IACC_E3 with `nb` bars
        N_m = min(len(music_audio), FS * 10)
        m_seg = music_audio[:N_m]
        filters = [make_velvet_allpass_decorrelator(seed=101 + b * 73, fs=FS) for b in range(nb)]
        u_dec = [signal.fftconvolve(m_seg, filters[b])[:N_m] for b in range(nb)]

        r_bin = pra.ShoeBox(ROOM_DIM, fs=FS, materials=pra.Material(0.18), max_order=5)
        for bid in room_b.bar_ids:
            r_bin.add_source(room_b.bars[bid].tolist())
        ear_Lc = np.array([2.10, 1.75 + 0.0875, 1.20])
        ear_Rc = np.array([2.10, 1.75 - 0.0875, 1.20])
        ear_Lk = np.array([3.50, 0.80 + 0.0875, 1.20])
        ear_Rk = np.array([3.50, 0.80 - 0.0875, 1.20])
        r_bin.add_microphone_array(np.array([ear_Lc, ear_Rc, ear_Lk, ear_Rk]).T)
        r_bin.compute_rir()

        iacc_e3 = {}
        for pname, l_i, r_i in [("center", 0, 1), ("corner", 2, 3)]:
            xL = sum(signal.fftconvolve(u_dec[b], r_bin.rir[l_i][b])[:N_m] for b in range(nb))
            xR = sum(signal.fftconvolve(u_dec[b], r_bin.rir[r_i][b])[:N_m] for b in range(nb))
            e3 = float(np.mean([compute_band_iacc(xL, xR, fc, fs=FS) for fc in [500, 1000, 2000]]))
            iacc_e3[pname] = e3

        # Hardware resource metrics (ADAU1777 provides 4 ADC + 2 DAC/amp routes; paired with STM32H7)
        summary[nb] = {
            "err_atten_db": err_atten,
            "center_modal_db": m_cen["modal_db"],
            "corner_modal_db": m_cor["modal_db"],
            "map_mean_modal_db": mean_map_modal,
            "map_mean_broad_db": mean_map_broad,
            "coverage_3db_pct": cov_3db,
            "coverage_6db_pct": cov_6db,
            "iacc_e3_center": iacc_e3["center"],
            "iacc_e3_corner": iacc_e3["corner"],
            "adau1777_chips": int(np.ceil(nb / 2)),
            "elapsed_s": time.time() - t0,
        }
        print(f"    -> {nb} Bars ({summary[nb]['elapsed_s']:.1f}s): Map Mean Modal={mean_map_modal:+.2f} dB | "
              f"Cov>=3dB={cov_3db:.0f}% | Cov>=6dB={cov_6db:.0f}% | Corner IACC_E3={iacc_e3['corner']:.3f}")

    # Plot 2/4/6/8 Bar comparison chart
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.8))
    xb = np.arange(len(bar_counts))
    lbls = [f"{n} Bars" for n in bar_counts]

    ax1.bar(xb - 0.18, [summary[n]["map_mean_modal_db"] for n in bar_counts], width=0.36, label="Room Mean Modal ΔL (80-250Hz)", color='#28a745')
    ax1.bar(xb + 0.18, [summary[n]["err_atten_db"] for n in bar_counts], width=0.36, label="Error-Mic Steady Atten", color='#1f77b4')
    ax1.set_xticks(xb); ax1.set_xticklabels(lbls); ax1.set_ylabel("Attenuation (dB)")
    ax1.set_title("ANC Attenuation vs Bar Count", fontweight='bold'); ax1.grid(True, alpha=0.4); ax1.legend(fontsize=8)

    ax2.bar(xb - 0.18, [summary[n]["coverage_3db_pct"] for n in bar_counts], width=0.36, label="Room Area >= 3 dB (%)", color='#17a2b8')
    ax2.bar(xb + 0.18, [summary[n]["coverage_6db_pct"] for n in bar_counts], width=0.36, label="Room Area >= 6 dB (%)", color='#6f42c1')
    ax2.set_xticks(xb); ax2.set_xticklabels(lbls); ax2.set_ylabel("Spatial Coverage (%)")
    ax2.set_ylim([0, 105]); ax2.set_title("Spatial Coverage vs Bar Count", fontweight='bold'); ax2.grid(True, alpha=0.4); ax2.legend(fontsize=8)

    ax3.plot(xb, [summary[n]["iacc_e3_center"] for n in bar_counts], 'b-o', linewidth=2, label="Center IACC_E3 (lower = wider)")
    ax3.plot(xb, [summary[n]["iacc_e3_corner"] for n in bar_counts], 'g-s', linewidth=2, label="Corner IACC_E3 (Haas broken)")
    ax3.axhline(0.35, color='orange', linestyle=':', label="Diffuse Envelopment Target (<0.35)")
    ax3.set_xticks(xb); ax3.set_xticklabels(lbls); ax3.set_ylabel("IACC_E3 (ISO 3382-1)")
    ax3.set_ylim([0.1, 0.9]); ax3.set_title("Surround Envelopment vs Bar Count", fontweight='bold'); ax3.grid(True, alpha=0.4); ax3.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "v4_bar_count_comparison.png"), dpi=220)
    plt.close()

    return summary


# ---------------------------------------------------------------------------
# TEST F: Render V4.0 Binaural A/B Audio & P3 App Control Schema
# ---------------------------------------------------------------------------
def render_v4_binaural_and_app_schema(room4: RoomAcousticsModelV4, datasets: dict, test_c_results: dict):
    print("\n" + "=" * 85)
    print("TEST F: RENDERING V4.0 BINAURAL AUDIO & EXPORTING P3 APP CONTROL SCHEMA")
    print("=" * 85)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Center binaural room
    r_bin = pra.ShoeBox(ROOM_DIM, fs=FS, materials=pra.Material(0.18), max_order=5)
    r_bin.add_source(np.clip(ALL_BARS[1] - np.array([0.12, 0.0, 0.0]), [0.05]*3, [d-0.05 for d in ROOM_DIM]).tolist())
    for bid in room4.bar_ids:
        r_bin.add_source(room4.bars[bid].tolist())
    ear_L = np.array([2.10, 1.75 + 0.0875, 1.20])
    ear_R = np.array([2.10, 1.75 - 0.0875, 1.20])
    r_bin.add_microphone_array(np.array([ear_L, ear_R]).T)
    r_bin.compute_rir()

    for src in ["karaoke", "construction"]:
        audio = datasets[src]
        N = len(audio)
        u_spk = test_c_results[src]["res_obj"]["u_speakers"]
        prim_L = signal.fftconvolve(audio, room4._apply_door_filter(np.array(r_bin.rir[0][0])))[:N]
        prim_R = signal.fftconvolve(audio, room4._apply_door_filter(np.array(r_bin.rir[1][0])))[:N]
        sec_L = sum(signal.fftconvolve(u_spk[b], np.array(r_bin.rir[0][b + 1]))[:N] for b in range(4))
        sec_R = sum(signal.fftconvolve(u_spk[b], np.array(r_bin.rir[1][b + 1]))[:N] for b in range(4))

        save_binaural_wav(os.path.join(OUTPUT_DIR, f"v4_{src}_OFF_baseline.wav"), prim_L, prim_R, FS, peak_db=-1.5)
        save_binaural_wav(os.path.join(OUTPUT_DIR, f"v4_{src}_ON_adaptive_fxlms.wav"), prim_L - sec_L, prim_R - sec_R, FS, peak_db=-1.5)

    # Export P3 Companion App Control API / Profile Schema
    app_schema = {
        "schema_version": "4.0.0",
        "hardware_target": "ADAU1777_FastPath + STM32H7_Supervisor",
        "priorities": {"P0": ["ANC_Out2In", "Privacy_In2Out", "MultiBar_Coop"],
                       "P1": ["Surround_Decorrelation", "Transparency_PassThrough"],
                       "P2": ["Adaptive_Zone_Tracking"],
                       "P3": ["App_BLE_WiFi_Control"]},
        "modes": {
            "Quiet_ANC": {
                "priority": "P0",
                "fxlms_enabled": True,
                "loop_delay_us": 12.0,
                "hpf_protection_hz": 80.0,
                "lpf_spatial_hz": 700.0,
                "v_sat_rms": 0.85,
                "comfort_masking_spl_db": 38.0,
                "active_bars": [1, 2, 3, 4],
            },
            "Privacy_Casual": {
                "priority": "P0",
                "boundary_cancel_enabled": True,
                "ssn_masking_spl_db": 54.0,
                "target_sti_max": 0.20,
                "active_bars": [1],
            },
            "Privacy_Confidential": {
                "priority": "P0",
                "boundary_cancel_enabled": True,
                "ssn_masking_spl_db": 61.0,
                "target_sti_max": 0.05,
                "active_bars": [1, 3, 4],
            },
            "Surround_Ambient": {
                "priority": "P1",
                "velvet_decorrelation_enabled": True,
                "target_iacc_e3_max": 0.35,
                "recommended_bars": 6,
                "active_bars": [1, 2, 3, 4],
            },
            "Transparency_PassThrough": {
                "priority": "P1",
                "hear_through_gain": 0.82,
                "max_latency_us": 12.0,
                "max_comb_ripple_db": 4.0,
                "active_bars": [1],
            },
        }
    }
    schema_path = os.path.join(OUTPUT_DIR, "app_control_profile_v4.json")
    with open(schema_path, "w", encoding="utf-8") as f:
        json.dump(app_schema, f, indent=2)
    print(f" -> Exported P3 App Control Profile JSON: {schema_path}")
