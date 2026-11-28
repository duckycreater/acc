"""
anc_mimo_engine.py
Multichannel MIMO Active Noise Control Engine (V3.1)
Cooperative 4-Bar Active Acoustic System:
- Boundary barrier control at window/door (Bar 1, 250-600 Hz)
- Modal standing-wave active damping (Bars 1-4, 80-250 Hz)
- Physical speaker constraints: 80 Hz cabinet high-pass & soft-saturation excursion limiter
- Hardware loop latency comparison: ADAU1777 fast-path (12 us) vs Standard 96 kHz (100 us)
- 1/3-octave band spectral analysis & waterbed spillover evaluation
"""

import os
import numpy as np
import scipy.signal as signal
import scipy.linalg as linalg
import matplotlib.pyplot as plt
import soundfile as sf

FS = 48000
BASE_DIR = r"C:\Users\MINHDUC\.gemini\antigravity\scratch\acoustic_sim_v31"
PLOTS_DIR = os.path.join(BASE_DIR, "data", "plots")

# Standard 1/3-octave center frequencies (50 Hz to 2000 Hz)
THIRD_OCTAVE_FREQS = np.array([
    50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000
], dtype=np.float64)


def compute_third_octave_spectrum(audio: np.ndarray, fs: int = FS, p_ref: float = 20e-6):
    """
    Computes Sound Pressure Level (SPL dB re 20 uPa) in standard 1/3-octave bands.
    """
    f_welch, psd = signal.welch(audio, fs=fs, nperseg=4096, noverlap=2048)
    spl_bands = []
    df = f_welch[1] - f_welch[0]
    
    for fc in THIRD_OCTAVE_FREQS:
        f_low = fc * (2.0 ** (-1.0 / 6.0))
        f_high = fc * (2.0 ** (1.0 / 6.0))
        idx = np.where((f_welch >= f_low) & (f_welch < f_high))[0]
        if len(idx) > 0:
            band_power = np.sum(psd[idx]) * df
            spl_db = 10.0 * np.log10(max(band_power, 1e-12) / (p_ref**2))
        else:
            spl_db = 0.0
        spl_bands.append(spl_db)
        
    return THIRD_OCTAVE_FREQS, np.array(spl_bands)


class MimoAncSystem:
    def __init__(self, room_model, fs=FS):
        self.room = room_model
        self.fs = fs
        self.filter_len = 1024  # 21.3 ms causal control filter length
        
        # Physical cabinet bandpass filter:
        # High-pass fc = 80 Hz (enclosure limit), Low-pass fc = 650 Hz (upper limit of spatial phase coherence)
        self.b_bp, self.a_bp = signal.butter(2, [80.0 / (self.fs / 2), 650.0 / (self.fs / 2)], btype='bandpass')
        
    def _design_bar_control_filter(self, ref_sig, desired_err, bar_id, err_id, loop_delay_us):
        """
        Solves optimal causal Wiener filter for a secondary bar using Toeplitz solver.
        Incorporates 80-650 Hz cabinet response and hardware loop latency.
        """
        N = len(ref_sig)
        delay_samples = int(round(loop_delay_us * 1e-6 * self.fs))
        
        raw_rir = self.room.rirs[f"bar_{bar_id}_to_err_mic_{err_id}"][:1024]
        sec_bp = signal.lfilter(self.b_bp, self.a_bp, raw_rir)
        
        # Inject hardware loop latency into secondary path model
        if delay_samples > 0:
            sec_effective = np.zeros(len(sec_bp))
            sec_effective[delay_samples:] = sec_bp[:-delay_samples]
        else:
            sec_effective = sec_bp
            
        # Filtered-X reference signal: fx = sec_effective * ref
        fx = signal.fftconvolve(ref_sig, sec_effective)[:N]
        
        # Autocorrelation and cross-correlation
        L = self.filter_len
        r_fx = signal.correlate(fx, fx, mode='full')
        mid = len(r_fx) // 2
        r_col = r_fx[mid : mid + L] / N
        
        r_dfx = signal.correlate(desired_err, fx, mode='full')
        p_vec = r_dfx[mid : mid + L] / N
        
        # Regularization (actuator effort penalty preventing low-frequency over-excursion)
        r_col[0] += 5e-4
        
        # Fast Toeplitz solution
        w_opt = linalg.solve_toeplitz((r_col, r_col), p_vec)
        return w_opt, delay_samples

    def run_simulation(self, noise_audio, loop_delay_us=12.0, v_sat=0.85):
        """
        Executes full 4-bar cooperative ANC simulation across 20s audio.
        """
        N = len(noise_audio)
        delay_samples = int(round(loop_delay_us * 1e-6 * self.fs))
        
        # 1. Primary sound fields
        ref_sig = signal.fftconvolve(noise_audio, self.room.rirs["noise_to_ref_mic"])[:N]
        
        err_desired = {}
        for e in range(1, 5):
            err_desired[e] = signal.fftconvolve(noise_audio, self.room.rirs[f"noise_to_err_mic_{e}"])[:N]
            
        meas_primary = {}
        for pos in ["center", "corner", "corridor"]:
            meas_primary[pos] = signal.fftconvolve(noise_audio, self.room.rirs[f"noise_to_meas_{pos}"])[:N]
            
        # 2. Design control filters for each of the 4 active acoustic bars
        w_filters = {}
        for b in range(1, 5):
            w_opt, _ = self._design_bar_control_filter(
                ref_sig, err_desired[b], bar_id=b, err_id=b, loop_delay_us=loop_delay_us
            )
            w_filters[b] = w_opt
            
        # 3. Compute speaker control outputs u_b(t) with physical constraints
        u_speakers = np.zeros((4, N))
        for b_idx in range(4):
            bar_id = b_idx + 1
            u_raw = signal.fftconvolve(ref_sig, w_filters[bar_id])[:N]
            # Enforce 80-650 Hz cabinet bandpass filter
            u_bp = signal.lfilter(self.b_bp, self.a_bp, u_raw)
            # Enforce physical excursion soft-saturation limiter (0.8-1.2L micro-enclosure)
            u_speakers[b_idx, :] = v_sat * np.tanh(u_bp / v_sat)
            
        # 4. Synthesize acoustic residual sound field at measurement points
        meas_active = {}
        for pos in ["center", "corner", "corridor"]:
            sec_tot = np.zeros(N)
            for b_idx in range(4):
                bar_id = b_idx + 1
                rir_bar = self.room.rirs[f"bar_{bar_id}_to_meas_{pos}"]
                sec_raw = signal.fftconvolve(u_speakers[b_idx, :], rir_bar)[:N]
                
                # Apply hardware loop latency
                if delay_samples > 0:
                    sec_delayed = np.zeros(N)
                    sec_delayed[delay_samples:] = sec_raw[:-delay_samples]
                    sec_tot += sec_delayed
                else:
                    sec_tot += sec_raw
                    
            meas_active[pos] = meas_primary[pos] - sec_tot
            
        # 5. Sound Masking component (Quiet Mode comfort masking)
        # Subtle ambient rain/nature bed added at ~38 dB SPL to smooth high frequencies
        rng = np.random.default_rng(42)
        mask_white = rng.standard_normal(N)
        b_m, a_m = signal.butter(2, [500.0 / (self.fs / 2), 4000.0 / (self.fs / 2)], btype='bandpass')
        masking_noise = signal.filtfilt(b_m, a_m, mask_white) * 0.005  # ~38 dB SPL
        
        meas_active_with_masking = {}
        for pos in ["center", "corner", "corridor"]:
            meas_active_with_masking[pos] = meas_active[pos] + masking_noise
            
        return {
            "meas_primary": meas_primary,
            "meas_active": meas_active,
            "meas_active_with_masking": meas_active_with_masking,
            "u_speakers": u_speakers,
            "loop_delay_us": loop_delay_us
        }


def run_test1_anc():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    from room_physics import RoomAcousticsModel
    
    print("\n" + "="*80)
    print("TEST 1: QUIET MODE — COOPERATIVE 4-BAR MIMO ANC (Modal 80-250Hz + Boundary 250-600Hz)")
    print("="*80)
    
    traffic_file = os.path.join(BASE_DIR, "data", "input", "traffic_urban_noise_48k.wav")
    noise_audio, fs = sf.read(traffic_file)
    print(f"Loaded noise input: {len(noise_audio)/fs:.1f}s at {fs}Hz")
    
    room = RoomAcousticsModel(fs=FS, max_order=6)
    room.compute_all_rirs()
    
    anc = MimoAncSystem(room, fs=FS)
    
    # Case A: Fast-path ADAU1777 (12 us)
    print("\n[Case A] Simulating Fast-Path ADAU1777 (loop_delay = 12 us)...")
    res_12us = anc.run_simulation(noise_audio, loop_delay_us=12.0, v_sat=0.85)
    
    # Case B: Conventional 96 kHz Architecture (100 us)
    print("[Case B] Simulating Conventional 96 kHz DSP (loop_delay = 100 us)...")
    res_100us = anc.run_simulation(noise_audio, loop_delay_us=100.0, v_sat=0.85)
    
    steady_slice = slice(int(2.0 * FS), int(19.0 * FS))
    results_table = {}
    positions = ["center", "corner", "corridor"]
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 13), sharex=True)
    
    for idx, pos in enumerate(positions):
        f_bands, spl_off = compute_third_octave_spectrum(res_12us["meas_primary"][pos][steady_slice])
        _, spl_on_12us = compute_third_octave_spectrum(res_12us["meas_active_with_masking"][pos][steady_slice])
        _, spl_on_100us = compute_third_octave_spectrum(res_100us["meas_active_with_masking"][pos][steady_slice])
        
        delta_12us = spl_off - spl_on_12us
        delta_100us = spl_off - spl_on_100us
        
        modal_idx = np.where((f_bands >= 80) & (f_bands <= 250))[0]
        bound_idx = np.where((f_bands > 250) & (f_bands <= 630))[0]
        spillover_idx = np.where(f_bands > 630)[0]
        
        # Calculate waterbed spillover on pure active residual (without added masking)
        _, spl_pure_12us = compute_third_octave_spectrum(res_12us["meas_active"][pos][steady_slice])
        _, spl_pure_100us = compute_third_octave_spectrum(res_100us["meas_active"][pos][steady_slice])
        
        spill_12us = float(np.max(np.maximum(0.0, spl_pure_12us[spillover_idx] - spl_off[spillover_idx])))
        spill_100us = float(np.max(np.maximum(0.0, spl_pure_100us[spillover_idx] - spl_off[spillover_idx])))
        
        results_table[pos] = {
            "12us": {
                "modal_attenuation_db": float(np.mean(delta_12us[modal_idx])),
                "boundary_attenuation_db": float(np.mean(delta_12us[bound_idx])),
                "max_attenuation_db": float(np.max(delta_12us[modal_idx])),
                "waterbed_spillover_db": spill_12us
            },
            "100us": {
                "modal_attenuation_db": float(np.mean(delta_100us[modal_idx])),
                "boundary_attenuation_db": float(np.mean(delta_100us[bound_idx])),
                "max_attenuation_db": float(np.max(delta_100us[modal_idx])),
                "waterbed_spillover_db": spill_100us
            }
        }
        
        ax = axes[idx]
        x_indices = np.arange(len(f_bands))
        width = 0.26
        
        ax.bar(x_indices - width, spl_off, width=width, label="ANC OFF (Baseline)", color="#d9534f", alpha=0.85)
        ax.bar(x_indices, spl_on_12us, width=width, label="ANC ON (ADAU1777 12μs Fast-Path)", color="#28a745", alpha=0.9)
        ax.bar(x_indices + width, spl_on_100us, width=width, label="ANC ON (Standard 96kHz 100μs)", color="#ffc107", alpha=0.85)
        
        pos_title = {
            "center": "Room Center (Listening Area — [2.1, 1.75, 1.2]m)",
            "corner": "Work Desk Corner ([3.5, 0.8, 1.2]m)",
            "corridor": "Outside Corridor (1.0m from door)"
        }[pos]
        
        ax.set_title(f"Position: {pos_title}", fontsize=11, fontweight="bold")
        ax.set_ylabel("SPL (dB, re 20μPa)", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper right", fontsize=9)
        ax.set_ylim([10, 95])
        
        ax.axvspan(1.6, 7.4, color='green', alpha=0.08, label="Room Modes Zone (80-250Hz)")
        ax.axvspan(7.4, 11.4, color='blue', alpha=0.08, label="Boundary Zone (250-630Hz)")

    axes[2].set_xticks(np.arange(len(f_bands)))
    axes[2].set_xticklabels([f"{int(f)}" for f in f_bands], rotation=45, fontsize=9)
    axes[2].set_xlabel("1/3-Octave Band Center Frequency (Hz)", fontsize=11)
    
    plt.tight_layout()
    plot_path = os.path.join(PLOTS_DIR, "test1_anc_spectrum_comparison.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"\nSaved 1/3-octave spectrum plot: {plot_path}")
    
    print("\n" + "="*85)
    print(f"{'Position':<12} | {'Arch':<10} | {'Modal Atten (80-250Hz)':<22} | {'Boundary (250-600Hz)':<20} | {'Waterbed Spillover':<18}")
    print("="*85)
    for pos, data in results_table.items():
        d12 = data["12us"]
        d100 = data["100us"]
        print(f"{pos:<12} | {'ADAU 12us':<10} | {d12['modal_attenuation_db']:>6.1f} dB               | {d12['boundary_attenuation_db']:>6.1f} dB             | {d12['waterbed_spillover_db']:>6.1f} dB")
        print(f"{'':<12} | {'96k 100us':<10} | {d100['modal_attenuation_db']:>6.1f} dB               | {d100['boundary_attenuation_db']:>6.1f} dB             | {d100['waterbed_spillover_db']:>6.1f} dB")
        print("-" * 85)
        
    return res_12us, res_100us, results_table


if __name__ == "__main__":
    run_test1_anc()
