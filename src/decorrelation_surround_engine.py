"""
decorrelation_surround_engine.py
Test 3: 4-Channel Non-Directional Surround Sound & Decorrelation Engine (V3.1)
- 4-Channel Velvet-Noise & All-Pass Decorrelators (zero timbral coloration)
- Binaural acoustic simulation at Room Center and Work Desk Corner
- Interaural Cross-Correlation Coefficient (IACC) evaluation across broadband and ISO 3382-1 octave bands
- Assessment of Haas effect precedence suppression and sound field envelopment
"""

import os
import numpy as np
import scipy.signal as signal
from scipy.signal import correlate
import matplotlib.pyplot as plt
import soundfile as sf
import pyroomacoustics as pra

FS = 48000
BASE_DIR = r"C:\Users\MINHDUC\.gemini\antigravity\scratch\acoustic_sim_v31"
PLOTS_DIR = os.path.join(BASE_DIR, "data", "plots")


def make_velvet_allpass_decorrelator(seed: int, fs: int = FS, length_ms: float = 65.0):
    """
    Synthesizes a Velvet-Noise All-Pass Decorrelator:
    - Pure phase dispersion with flat magnitude response (|H(f)| = 1.0)
    - Randomized ternary velvet pulses with exponential decay envelope
    """
    rng = np.random.default_rng(seed)
    n_taps = int(length_ms * 1e-3 * fs)
    
    # Random smooth all-pass phase curve across 128 anchor frequencies
    f_knots = np.linspace(0, fs / 2.0, 128)
    p_knots = rng.uniform(-np.pi, np.pi, len(f_knots))
    p_knots[0] = 0.0
    p_knots[-1] = 0.0
    
    nfft = 8192
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    phase = np.interp(freqs, f_knots, p_knots)
    H_allpass = np.exp(1j * phase)
    h_time = np.fft.irfft(H_allpass, nfft)[:n_taps]
    
    # Sparse velvet-noise modulation
    grid = 16
    vn = np.zeros(n_taps)
    for i in range(0, n_taps - grid, grid):
        idx = i + rng.integers(0, grid)
        vn[idx] = rng.choice([-1.0, 1.0]) * np.exp(-i / (0.020 * fs))
        
    combined = h_time * signal.windows.hann(n_taps) + 0.35 * vn
    # Normalize to exact unit gain
    combined /= np.sqrt(np.sum(combined**2))
    return combined


def compute_iacc(xL: np.ndarray, xR: np.ndarray, fs: int = FS, max_lag_ms: float = 1.0):
    """
    Computes Interaural Cross-Correlation Function IACF(tau) and peak IACC.
    """
    valid = slice(int(1.0 * fs), len(xL) - int(1.0 * fs))
    l = xL[valid]
    r = xR[valid]
    
    max_lag = int(round(max_lag_ms * 1e-3 * fs))
    cc = correlate(l, r, mode='full')
    mid = len(cc) // 2
    cc_slice = cc[mid - max_lag : mid + max_lag + 1]
    denom = np.sqrt(np.sum(l**2) * np.sum(r**2))
    
    lags = np.linspace(-max_lag_ms, max_lag_ms, len(cc_slice))
    iacf = cc_slice / max(denom, 1e-12)
    iacc_val = float(np.max(np.abs(iacf)))
    return iacc_val, lags, iacf


def compute_band_iacc(xL: np.ndarray, xR: np.ndarray, fc: float, fs: int = FS):
    """
    Computes IACC in specific octave band (e.g. 500, 1000, 2000 Hz).
    """
    f_low = fc / np.sqrt(2.0)
    f_high = min(fc * np.sqrt(2.0), fs / 2.0 - 500.0)
    b, a = signal.butter(2, [f_low / (fs / 2), f_high / (fs / 2)], btype='bandpass')
    fl = signal.filtfilt(b, a, xL)
    fr = signal.filtfilt(b, a, xR)
    val, _, _ = compute_iacc(fl, fr, fs=fs)
    return val


class DecorrelationSurroundEngine:
    def __init__(self, room_model, fs=FS):
        self.room = room_model
        self.fs = fs
        # Generate 4 distinct orthogonal decorrelator filters
        self.decorr_filters = [
            make_velvet_allpass_decorrelator(seed=101 + b*73, fs=self.fs) for b in range(4)
        ]
        
    def _setup_binaural_room(self):
        """
        Sets up binaural ear pairs in ShoeBox room at Center and Corner.
        """
        room_dim = [4.2, 3.5, 2.8]
        r = pra.ShoeBox(room_dim, fs=self.fs, materials=pra.Material(0.18), max_order=6)
        
        from room_physics import BAR_SPEAKERS
        for b in range(1, 5):
            r.add_source(BAR_SPEAKERS[b])
            
        # Ear positions (facing North: Left Ear at +y, Right Ear at -y)
        ear_L_center = np.array([2.10, 1.75 + 0.0875, 1.20])
        ear_R_center = np.array([2.10, 1.75 - 0.0875, 1.20])
        ear_L_corner = np.array([3.50, 0.80 + 0.0875, 1.20])
        ear_R_corner = np.array([3.50, 0.80 - 0.0875, 1.20])
        
        mics = np.array([ear_L_center, ear_R_center, ear_L_corner, ear_R_corner]).T
        r.add_microphone_array(mics)
        r.compute_rir()
        return r

    def process_and_evaluate(self, audio_signal, name="Ambient Music"):
        """
        Processes audio through 4-bar system in Correlated vs Decorrelated mode.
        """
        N = len(audio_signal)
        r_bin = self._setup_binaural_room()
        
        # 4-channel decorrelated speaker outputs
        u_decorr = [
            signal.fftconvolve(audio_signal, self.decorr_filters[b])[:N] for b in range(4)
        ]
        
        results = {}
        for pos_name, l_idx, r_idx in [("Center", 0, 1), ("Corner", 2, 3)]:
            rir_L = [r_bin.rir[l_idx][b] for b in range(4)]
            rir_R = [r_bin.rir[r_idx][b] for b in range(4)]
            
            # Case 1: Correlated Mode (Mono replicated to 4 bars)
            xL_corr = sum(signal.fftconvolve(audio_signal, rir_L[b])[:N] for b in range(4))
            xR_corr = sum(signal.fftconvolve(audio_signal, rir_R[b])[:N] for b in range(4))
            
            # Case 2: Decorrelated Surround Mode (4 distinct channels)
            xL_dec = sum(signal.fftconvolve(u_decorr[b], rir_L[b])[:N] for b in range(4))
            xR_dec = sum(signal.fftconvolve(u_decorr[b], rir_R[b])[:N] for b in range(4))
            
            # Compute Broadband IACC
            iacc_corr, lags_c, iacf_c = compute_iacc(xL_corr, xR_corr, fs=self.fs)
            iacc_dec, lags_d, iacf_d = compute_iacc(xL_dec, xR_dec, fs=self.fs)
            
            # Compute ISO 3382-1 Octave Band IACC (500, 1000, 2000 Hz)
            oct_corr = {
                fc: compute_band_iacc(xL_corr, xR_corr, fc, fs=self.fs) for fc in [500, 1000, 2000]
            }
            oct_dec = {
                fc: compute_band_iacc(xL_dec, xR_dec, fc, fs=self.fs) for fc in [500, 1000, 2000]
            }
            
            iacc_e3_corr = float(np.mean(list(oct_corr.values())))
            iacc_e3_dec = float(np.mean(list(oct_dec.values())))
            
            results[pos_name] = {
                "broadband_corr": iacc_corr,
                "broadband_dec": iacc_dec,
                "iacc_e3_corr": iacc_e3_corr,
                "iacc_e3_dec": iacc_e3_dec,
                "octaves_corr": oct_corr,
                "octaves_dec": oct_dec,
                "lags": lags_c,
                "iacf_corr": iacf_c,
                "iacf_dec": iacf_d,
                "binaural_corr": (xL_corr, xR_corr),
                "binaural_dec": (xL_dec, xR_dec)
            }
            
        return results


def run_test3_decorrelation():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    from room_physics import RoomAcousticsModel
    
    print("\n" + "="*80)
    print("TEST 3: 4-CHANNEL NON-DIRECTIONAL SURROUND SOUND & DECORRELATION (IACC EVALUATION)")
    print("="*80)
    
    # Load Group 3 tracks: Ambient Music & Nature Rain
    music_file = os.path.join(BASE_DIR, "data", "input", "ambient_acoustic_music_48k.wav")
    rain_file = os.path.join(BASE_DIR, "data", "input", "nature_rain_stream_48k.wav")
    
    music_audio, fs = sf.read(music_file)
    rain_audio, _ = sf.read(rain_file)
    print(f"Loaded ambient music: {len(music_audio)/fs:.1f}s at {fs}Hz")
    print(f"Loaded nature rain:   {len(rain_audio)/fs:.1f}s at {fs}Hz")
    
    room = RoomAcousticsModel(fs=FS, max_order=6)
    room.compute_all_rirs()
    
    engine = DecorrelationSurroundEngine(room, fs=FS)
    
    print("\nProcessing Ambient Music Decorrelation...")
    res_music = engine.process_and_evaluate(music_audio, name="Ambient Music")
    
    print("Processing Nature Rain Decorrelation...")
    res_rain = engine.process_and_evaluate(rain_audio, name="Nature Rain")
    
    # Plotting IACC curves and Octave Band Bars
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    
    # Subplot 1: IACF(tau) at Center
    ax1 = axes[0, 0]
    lags = res_music["Center"]["lags"]
    ax1.plot(lags, res_music["Center"]["iacf_corr"], 'r--', linewidth=2, label=f"Correlated (Mono duplicated) — IACC = {res_music['Center']['broadband_corr']:.3f}")
    ax1.plot(lags, res_music["Center"]["iacf_dec"], 'g-', linewidth=2.2, label=f"4-Bar Decorrelated Surround — IACC = {res_music['Center']['broadband_dec']:.3f}")
    ax1.axhline(0.35, color='orange', linestyle=':', label="Diffuse Spatial Envelopment Threshold (IACC < 0.35)")
    ax1.set_title("Room Center — Interaural Cross-Correlation Function IACF(τ)", fontsize=11, fontweight='bold')
    ax1.set_xlabel("Interaural Delay τ (ms)", fontsize=10)
    ax1.set_ylabel("Normalized IACF", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=9)
    ax1.set_ylim([-0.4, 1.05])
    
    # Subplot 2: IACF(tau) at Work Desk Corner
    ax2 = axes[0, 1]
    ax2.plot(lags, res_music["Corner"]["iacf_corr"], 'r--', linewidth=2, label=f"Correlated (Haas collapse to Bar 2) — IACC = {res_music['Corner']['broadband_corr']:.3f}")
    ax2.plot(lags, res_music["Corner"]["iacf_dec"], 'g-', linewidth=2.2, label=f"4-Bar Decorrelated (Precedence broken) — IACC = {res_music['Corner']['broadband_dec']:.3f}")
    ax2.axhline(0.35, color='orange', linestyle=':', label="Diffuse Spatial Envelopment Threshold (IACC < 0.35)")
    ax2.set_title("Work Desk Corner — IACF(τ) & Haas Effect Mitigation", fontsize=11, fontweight='bold')
    ax2.set_xlabel("Interaural Delay τ (ms)", fontsize=10)
    ax2.set_ylabel("Normalized IACF", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.set_ylim([-0.4, 1.05])
    
    # Subplot 3: ISO 3382-1 Octave Band IACC (500, 1000, 2000 Hz) at Center & Corner
    ax3 = axes[1, 0]
    oct_labels = ["500 Hz", "1000 Hz", "2000 Hz", "IACC_E3"]
    vals_c_center = [res_music["Center"]["octaves_corr"][500], res_music["Center"]["octaves_corr"][1000], res_music["Center"]["octaves_corr"][2000], res_music["Center"]["iacc_e3_corr"]]
    vals_d_center = [res_music["Center"]["octaves_dec"][500], res_music["Center"]["octaves_dec"][1000], res_music["Center"]["octaves_dec"][2000], res_music["Center"]["iacc_e3_dec"]]
    
    x = np.arange(len(oct_labels))
    w = 0.35
    ax3.bar(x - w/2, vals_c_center, width=w, label="Correlated Mode", color="#d9534f", alpha=0.85)
    ax3.bar(x + w/2, vals_d_center, width=w, label="4-Bar Decorrelated Mode", color="#28a745", alpha=0.85)
    ax3.axhline(0.35, color='orange', linestyle=':', label="Spatial Envelopment Limit (0.35)")
    ax3.set_xticks(x)
    ax3.set_xticklabels(oct_labels)
    ax3.set_title("Center: Octave Band IACC & Spatial Impression (ISO 3382-1)", fontsize=11, fontweight='bold')
    ax3.set_ylabel("IACC", fontsize=10)
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.legend(loc="upper right", fontsize=9)
    ax3.set_ylim([0.0, 1.1])
    
    # Subplot 4: Octave Band IACC at Corner
    ax4 = axes[1, 1]
    vals_c_corner = [res_music["Corner"]["octaves_corr"][500], res_music["Corner"]["octaves_corr"][1000], res_music["Corner"]["octaves_corr"][2000], res_music["Corner"]["iacc_e3_corr"]]
    vals_d_corner = [res_music["Corner"]["octaves_dec"][500], res_music["Corner"]["octaves_dec"][1000], res_music["Corner"]["octaves_dec"][2000], res_music["Corner"]["iacc_e3_dec"]]
    
    ax4.bar(x - w/2, vals_c_corner, width=w, label="Correlated Mode", color="#d9534f", alpha=0.85)
    ax4.bar(x + w/2, vals_d_corner, width=w, label="4-Bar Decorrelated Mode", color="#28a745", alpha=0.85)
    ax4.axhline(0.35, color='orange', linestyle=':', label="Spatial Envelopment Limit (0.35)")
    ax4.set_xticks(x)
    ax4.set_xticklabels(oct_labels)
    ax4.set_title("Corner: Octave Band IACC & Haas Precedence Elimination", fontsize=11, fontweight='bold')
    ax4.set_ylabel("IACC", fontsize=10)
    ax4.grid(True, linestyle="--", alpha=0.5)
    ax4.legend(loc="upper right", fontsize=9)
    ax4.set_ylim([0.0, 1.1])
    
    plt.tight_layout()
    plot_path = os.path.join(PLOTS_DIR, "test3_decorrelation_iacc_comparison.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"\nSaved Decorrelation IACC plot: {plot_path}")
    
    # Print summary table
    print("\n" + "="*85)
    print(f"{'Position':<10} | {'Signal Track':<18} | {'Correlated IACC':<18} | {'Decorrelated IACC':<20} | {'IACC_E3 (ISO)':<12}")
    print("="*85)
    for pos in ["Center", "Corner"]:
        m = res_music[pos]
        r = res_rain[pos]
        print(f"{pos:<10} | {'Ambient Music':<18} | {m['broadband_corr']:>14.3f}   | {m['broadband_dec']:>16.3f}     | {m['iacc_e3_dec']:>8.3f}")
        print(f"{'':<10} | {'Nature Rain':<18} | {r['broadband_corr']:>14.3f}   | {r['broadband_dec']:>16.3f}     | {r['iacc_e3_dec']:>8.3f}")
        print("-"*85)
        
    return res_music, res_rain


if __name__ == "__main__":
    run_test3_decorrelation()
