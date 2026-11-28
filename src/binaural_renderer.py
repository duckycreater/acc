"""
binaural_renderer.py
Test 4: High-Fidelity Binaural Audio Renderer (A/B Listening Render V3.1)
Renders 2-channel stereophonic binaural audio (.wav, 48 kHz, 16-bit PCM) for headphone evaluation:
- Mode 1: Quiet Mode (Baseline Noise vs ADAU1777 12us vs Standard 96k 100us)
- Mode 2: Speech Privacy (Unprotected corridor leakage vs Casual vs Confidential Privacy)
- Mode 3: Surround Decorrelation (Correlated mono collapse vs 4-Channel Decorrelated Surround)
"""

import os
import numpy as np
import scipy.signal as signal
import soundfile as sf
import pyroomacoustics as pra

FS = 48000
BASE_DIR = r"C:\Users\MINHDUC\.gemini\antigravity\scratch\acoustic_sim_v31"
INPUT_DIR = os.path.join(BASE_DIR, "data", "input")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "output")


def save_binaural_wav(filepath: str, left: np.ndarray, right: np.ndarray, fs: int = FS, peak_db: float = -1.0):
    """
    Normalizes and saves left/right audio as 2-channel stereo 16-bit PCM .wav.
    """
    stereo = np.column_stack((left, right))
    max_val = np.max(np.abs(stereo))
    if max_val > 1e-9:
        target_lin = 10.0 ** (peak_db / 20.0)
        stereo = stereo * (target_lin / max_val)
    stereo = np.clip(stereo, -1.0, 1.0)
    sf.write(filepath, stereo, fs, subtype='PCM_16')
    print(f" -> Rendered: {filepath} ({len(stereo)/fs:.1f}s)")


def render_all_ab_listening_files():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    from room_physics import RoomAcousticsModel, BAR_SPEAKERS, SRC_NOISE, SRC_SPEECH
    from anc_mimo_engine import MimoAncSystem
    from privacy_sti_engine import PrivacyEngine, generate_speech_shaped_noise
    from decorrelation_surround_engine import DecorrelationSurroundEngine
    
    print("\n" + "="*80)
    print("TEST 4: BINAURAL AUDIO RENDERING (A/B COMPARISON ENGINE)")
    print("="*80)
    
    # Initialize room physics
    room = RoomAcousticsModel(fs=FS, max_order=6)
    room.compute_all_rirs()
    
    # ----------------------------------------------------
    # BINAURAL SETUP: Ears at Room Center ([2.10, 1.75, 1.20]m)
    # ----------------------------------------------------
    r_center = pra.ShoeBox([4.2, 3.5, 2.8], fs=FS, materials=pra.Material(0.18), max_order=6)
    r_center.add_source(SRC_NOISE)  # Source 0: Noise
    for b in range(1, 5):
        r_center.add_source(BAR_SPEAKERS[b])  # Sources 1..4: Bars 1..4
        
    ear_L_cen = np.array([2.10, 1.75 + 0.0875, 1.20])
    ear_R_cen = np.array([2.10, 1.75 - 0.0875, 1.20])
    r_center.add_microphone_array(np.array([ear_L_cen, ear_R_cen]).T)
    r_center.compute_rir()
    
    # RIRs at center: r_center.rir[mic][source]
    # mic 0: Left, mic 1: Right
    rir_noise_L = r_center.rir[0][0]
    rir_noise_R = r_center.rir[1][0]
    rir_bars_L = [r_center.rir[0][b] for b in range(1, 5)]
    rir_bars_R = [r_center.rir[1][b] for b in range(1, 5)]
    
    # ----------------------------------------------------
    # 1. RENDER TEST 1: QUIET MODE (ANC)
    # ----------------------------------------------------
    print("\n[Mode 1] Rendering Quiet Mode (ANC) binaural audio at Room Center...")
    traffic_file = os.path.join(INPUT_DIR, "traffic_urban_noise_48k.wav")
    noise_audio, _ = sf.read(traffic_file)
    N_noise = len(noise_audio)
    
    anc = MimoAncSystem(room, fs=FS)
    res_12 = anc.run_simulation(noise_audio, loop_delay_us=12.0, v_sat=0.85)
    res_100 = anc.run_simulation(noise_audio, loop_delay_us=100.0, v_sat=0.85)
    
    # Baseline Noise binaural
    noise_L = signal.fftconvolve(noise_audio, rir_noise_L)[:N_noise]
    noise_R = signal.fftconvolve(noise_audio, rir_noise_R)[:N_noise]
    save_binaural_wav(
        os.path.join(OUTPUT_DIR, "test1_quiet_ANC_OFF_baseline.wav"),
        noise_L, noise_R, FS, peak_db=-1.5
    )
    
    # Active ADAU1777 (12 us) with comfort masking
    u_12 = res_12["u_speakers"]
    sec_12_L = sum(signal.fftconvolve(u_12[b, :], rir_bars_L[b])[:N_noise] for b in range(4))
    sec_12_R = sum(signal.fftconvolve(u_12[b, :], rir_bars_R[b])[:N_noise] for b in range(4))
    
    # Apply loop delay
    d_12_s = int(round(12e-6 * FS))
    if d_12_s > 0:
        sec_12_L = np.pad(sec_12_L, (d_12_s, 0))[:N_noise]
        sec_12_R = np.pad(sec_12_R, (d_12_s, 0))[:N_noise]
        
    rng = np.random.default_rng(12)
    b_m, a_m = signal.butter(2, [500.0 / 24000, 4000.0 / 24000], btype='bandpass')
    mask_bed_L = signal.filtfilt(b_m, a_m, rng.standard_normal(N_noise)) * 0.005
    mask_bed_R = signal.filtfilt(b_m, a_m, rng.standard_normal(N_noise)) * 0.005
    
    act_12_L = (noise_L - sec_12_L) + mask_bed_L
    act_12_R = (noise_R - sec_12_R) + mask_bed_R
    save_binaural_wav(
        os.path.join(OUTPUT_DIR, "test1_quiet_ANC_ON_12us_ADAU1777.wav"),
        act_12_L, act_12_R, FS, peak_db=-1.5
    )
    
    # Active Standard 96 kHz (100 us)
    u_100 = res_100["u_speakers"]
    sec_100_L = sum(signal.fftconvolve(u_100[b, :], rir_bars_L[b])[:N_noise] for b in range(4))
    sec_100_R = sum(signal.fftconvolve(u_100[b, :], rir_bars_R[b])[:N_noise] for b in range(4))
    d_100_s = int(round(100e-6 * FS))
    sec_100_L = np.pad(sec_100_L, (d_100_s, 0))[:N_noise]
    sec_100_R = np.pad(sec_100_R, (d_100_s, 0))[:N_noise]
    
    act_100_L = (noise_L - sec_100_L) + mask_bed_L
    act_100_R = (noise_R - sec_100_R) + mask_bed_R
    save_binaural_wav(
        os.path.join(OUTPUT_DIR, "test1_quiet_ANC_ON_100us_Standard96k.wav"),
        act_100_L, act_100_R, FS, peak_db=-1.5
    )
    
    # ----------------------------------------------------
    # 2. RENDER TEST 2: PRIVACY MODE (CORRIDOR RECEIVER)
    # ----------------------------------------------------
    print("\n[Mode 2] Rendering Speech Privacy binaural audio at Corridor Receiver...")
    speech_file = os.path.join(INPUT_DIR, "speech_conversation_48k.wav")
    speech_audio, _ = sf.read(speech_file)
    
    privacy = PrivacyEngine(room, fs=FS)
    p_res = privacy.simulate_speech_privacy(speech_audio)
    
    # Corridor ears setup (facing door)
    # Left ear and right ear separated by 18 cm
    itd_corr = int(round(0.00035 * FS))
    
    def make_corridor_binaural(mono_signal):
        # Slightly angled towards door
        L = np.zeros(len(mono_signal))
        L[itd_corr:] = mono_signal[:-itd_corr]
        # Diffuse hallway reflections
        b_dif, a_dif = signal.butter(1, 3500.0 / 24000, btype='low')
        R = signal.filtfilt(b_dif, a_dif, mono_signal)
        return L, R
        
    sp_off_L, sp_off_R = make_corridor_binaural(p_res["corridor_audio_off"])
    save_binaural_wav(
        os.path.join(OUTPUT_DIR, "test2_privacy_OFF_unprotected_corridor.wav"),
        sp_off_L, sp_off_R, FS, peak_db=-2.0
    )
    
    sp_cas_L, sp_cas_R = make_corridor_binaural(p_res["corridor_audio_casual"])
    save_binaural_wav(
        os.path.join(OUTPUT_DIR, "test2_privacy_ON_Casual_54dB_masking.wav"),
        sp_cas_L, sp_cas_R, FS, peak_db=-2.0
    )
    
    sp_conf_L, sp_conf_R = make_corridor_binaural(p_res["corridor_audio_confidential"])
    save_binaural_wav(
        os.path.join(OUTPUT_DIR, "test2_privacy_ON_Confidential_61dB_masking.wav"),
        sp_conf_L, sp_conf_R, FS, peak_db=-2.0
    )
    
    # ----------------------------------------------------
    # 3. RENDER TEST 3: SURROUND DECORRELATION
    # ----------------------------------------------------
    print("\n[Mode 3] Rendering 4-Channel Surround Decorrelation binaural audio...")
    music_file = os.path.join(INPUT_DIR, "ambient_acoustic_music_48k.wav")
    rain_file = os.path.join(INPUT_DIR, "nature_rain_stream_48k.wav")
    
    music_audio, _ = sf.read(music_file)
    rain_audio, _ = sf.read(rain_file)
    
    surround = DecorrelationSurroundEngine(room, fs=FS)
    s_music = surround.process_and_evaluate(music_audio, name="Music")
    s_rain = surround.process_and_evaluate(rain_audio, name="Rain")
    
    # Music: Correlated (Mono collapsed) vs Decorrelated (Surround) at Center
    m_corr_L, m_corr_R = s_music["Center"]["binaural_corr"]
    m_dec_L, m_dec_R = s_music["Center"]["binaural_dec"]
    save_binaural_wav(
        os.path.join(OUTPUT_DIR, "test3_surround_music_correlated_mono_collapse.wav"),
        m_corr_L, m_corr_R, FS, peak_db=-1.5
    )
    save_binaural_wav(
        os.path.join(OUTPUT_DIR, "test3_surround_music_decorrelated_diffuse_enveloping.wav"),
        m_dec_L, m_dec_R, FS, peak_db=-1.5
    )
    
    # Rain: Correlated vs Decorrelated at Corner
    r_corr_L, r_corr_R = s_rain["Corner"]["binaural_corr"]
    r_dec_L, r_dec_R = s_rain["Corner"]["binaural_dec"]
    save_binaural_wav(
        os.path.join(OUTPUT_DIR, "test3_surround_rain_correlated_corner.wav"),
        r_corr_L, r_corr_R, FS, peak_db=-1.5
    )
    save_binaural_wav(
        os.path.join(OUTPUT_DIR, "test3_surround_rain_decorrelated_corner.wav"),
        r_dec_L, r_dec_R, FS, peak_db=-1.5
    )
    
    print("\nAll 8 Binaural A/B audio files rendered successfully!")


if __name__ == "__main__":
    render_all_ab_listening_files()
