"""
dataset_generator.py
Generates and normalizes 3 input audio datasets at 48 kHz:
1. Urban / Traffic noise (50 - 500 Hz dominant)
2. Speech conversation (Confidential meeting voice)
3. Ambient acoustic music & Natural rain/stream sound
"""

import os
import numpy as np
import scipy.signal as signal
import soundfile as sf
import pyttsx3

FS = 48000
DURATION_SEC = 20.0
N_SAMPLES = int(FS * DURATION_SEC)
BASE_DIR = r"C:\Users\MINHDUC\.gemini\antigravity\scratch\acoustic_sim_v31"
INPUT_DIR = os.path.join(BASE_DIR, "data", "input")


def normalize_audio(audio: np.ndarray, target_peak_db: float = -1.0) -> np.ndarray:
    max_val = np.max(np.abs(audio))
    if max_val < 1e-9:
        return audio
    target_lin = 10.0 ** (target_peak_db / 20.0)
    return audio * (target_lin / max_val)


def generate_traffic_noise() -> np.ndarray:
    """
    Traffic & urban noise: 50-500 Hz high energy.
    Engine firing harmonics (50-65Hz, 100-130Hz, 150-195Hz),
    tire-road contact friction noise, vehicle pass-by envelope.
    """
    t = np.linspace(0, DURATION_SEC, N_SAMPLES, endpoint=False)
    
    # 1. Engine diesel / combustion harmonics with slight RPM jitter
    rpm_jitter = 1.0 + 0.05 * np.sin(2 * np.pi * 0.2 * t) + 0.03 * np.cos(2 * np.pi * 0.5 * t)
    f0 = 54.0 * rpm_jitter
    engine = (
        0.8 * np.sin(2 * np.pi * f0 * t) +
        0.6 * np.sin(2 * np.pi * 2 * f0 * t + 0.5) +
        0.45 * np.sin(2 * np.pi * 3 * f0 * t + 1.2) +
        0.35 * np.sin(2 * np.pi * 4 * f0 * t + 2.1) +
        0.25 * np.sin(2 * np.pi * 5 * f0 * t + 0.8) +
        0.20 * np.sin(2 * np.pi * 6 * f0 * t + 1.5)
    )
    
    # 2. Road rolling friction / aerodynamic noise (shaped pink/brown noise 50-500 Hz)
    rng = np.random.default_rng(42)
    white = rng.standard_normal(N_SAMPLES)
    b_bp, a_bp = signal.butter(4, [50.0 / (FS / 2), 500.0 / (FS / 2)], btype='bandpass')
    road_noise = signal.filtfilt(b_bp, a_bp, white)
    
    # Low frequency rumble (boost 60-150 Hz)
    b_rumble, a_rumble = signal.butter(2, [60.0 / (FS / 2), 160.0 / (FS / 2)], btype='bandpass')
    rumble = signal.filtfilt(b_rumble, a_rumble, white) * 1.5
    
    # 3. Vehicle passing modulation (Doppler + swell)
    passby_envelope = 1.0 + 0.6 * np.sin(2 * np.pi * 0.12 * t - 0.5) ** 4
    
    combined = (0.5 * engine + 0.8 * road_noise + 0.7 * rumble) * passby_envelope
    return normalize_audio(combined, target_peak_db=-1.5)


def generate_speech() -> np.ndarray:
    """
    Generate clear speech conversation about architectural design and meeting privacy.
    Uses TTS and resamples cleanly to 48 kHz, padded/looped to 20s.
    """
    text = (
        "Good morning team. We are holding a confidential project meeting inside the conference room. "
        "The active acoustic bar architecture V3.1 must maintain speech privacy outside in the corridor. "
        "Please ensure the speech transmission index remains strictly below 0.05 for confidential classification. "
        "Reviewing the DSP loop latency and primary path transfer function now."
    )
    temp_wav = os.path.join(INPUT_DIR, "_temp_tts.wav")
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    engine.save_to_file(text, temp_wav)
    engine.runAndWait()
    
    data, orig_fs = sf.read(temp_wav)
    if os.path.exists(temp_wav):
        os.remove(temp_wav)
        
    if len(data.shape) > 1:
        data = np.mean(data, axis=1)
        
    # Resample to 48 kHz
    if orig_fs != FS:
        num_resampled = int(len(data) * FS / orig_fs)
        data = signal.resample(data, num_resampled)
        
    # Repeat / trim to exactly DURATION_SEC
    if len(data) < N_SAMPLES:
        repeats = int(np.ceil(N_SAMPLES / len(data)))
        data = np.tile(data, repeats)[:N_SAMPLES]
    else:
        data = data[:N_SAMPLES]
        
    # Gentle 50ms fade in / fade out to avoid clicks
    fade_len = int(0.05 * FS)
    fade_in = np.linspace(0, 1, fade_len)
    fade_out = np.linspace(1, 0, fade_len)
    data[:fade_len] *= fade_in
    data[-fade_len:] *= fade_out
    
    return normalize_audio(data, target_peak_db=-1.0)


def generate_ambient_music() -> np.ndarray:
    """
    Generates rich acoustic ambient music:
    Acoustic chord progression (Karplus-Strong plucked acoustic guitar + warm ambient pad).
    """
    t = np.linspace(0, DURATION_SEC, N_SAMPLES, endpoint=False)
    music = np.zeros(N_SAMPLES, dtype=np.float64)
    
    # Chords: Cmaj9 -> Am9 -> Fmaj7#11 -> G13sus
    # Notes in Hz:
    chord_freqs = [
        [130.81, 196.00, 246.94, 293.66, 329.63, 493.88],  # C3, G3, B3, D4, E4, B4
        [110.00, 164.81, 220.00, 261.63, 329.63, 440.00],  # A2, E3, A3, C4, E4, A4
        [87.31, 130.81, 174.61, 220.00, 261.63, 370.00],   # F2, C3, F3, A3, C4, F#4
        [98.00, 146.83, 196.00, 246.94, 329.63, 440.00]    # G2, D3, G3, B3, E4, A4
    ]
    
    chord_duration = DURATION_SEC / len(chord_freqs)
    
    for c_idx, freqs in enumerate(chord_freqs):
        start_t = c_idx * chord_duration
        end_t = (c_idx + 1) * chord_duration
        start_samp = int(start_t * FS)
        end_samp = int(end_t * FS)
        seg_len = end_samp - start_samp
        t_seg = t[start_samp:end_samp] - start_t
        
        # Warm synthesizer pad
        pad_seg = np.zeros(seg_len)
        for f in freqs:
            # Add detuned oscillators
            detune = 1.002
            pad_seg += 0.15 * np.sin(2 * np.pi * f * t_seg)
            pad_seg += 0.12 * np.sin(2 * np.pi * (f * detune) * t_seg + 0.3)
            pad_seg += 0.08 * np.sin(2 * np.pi * (f * 2) * t_seg + 0.7)
            
        # Smooth attack-decay-sustain-release envelope
        env = np.ones(seg_len)
        att_len = int(0.8 * FS)
        rel_len = int(0.8 * FS)
        if seg_len > att_len + rel_len:
            env[:att_len] = np.sin(np.linspace(0, np.pi/2, att_len))**2
            env[-rel_len:] = np.cos(np.linspace(0, np.pi/2, rel_len))**2
            
        music[start_samp:end_samp] += pad_seg * env
        
    # Karplus-Strong plucked acoustic guitar notes across time
    rng = np.random.default_rng(101)
    note_times = np.arange(0.2, DURATION_SEC - 0.5, 0.45)
    for nt in note_times:
        c_i = int(nt // chord_duration) % len(chord_freqs)
        f_note = rng.choice(chord_freqs[c_i]) * (1 if rng.random() > 0.3 else 2)
        n_p = int(round(FS / f_note))
        if n_p > 10:
            pl_len = int(min(2.5 * FS, N_SAMPLES - int(nt * FS)))
            if pl_len > n_p:
                buf = rng.uniform(-1, 1, n_p)
                pluck = np.zeros(pl_len)
                pluck[:n_p] = buf
                decay = 0.992
                for i in range(n_p, pl_len):
                    pluck[i] = 0.5 * (pluck[i - n_p] + pluck[i - n_p - 1]) * decay
                st = int(nt * FS)
                music[st:st + pl_len] += 0.22 * pluck
                
    # Mild warm low-pass filter
    b, a = signal.butter(2, 4500.0 / (FS / 2), btype='low')
    music = signal.filtfilt(b, a, music)
    return normalize_audio(music, target_peak_db=-1.5)


def generate_nature_rain_stream() -> np.ndarray:
    """
    Generates natural rainfall and gentle water stream sound.
    - Stochastic Poisson droplet transient impacts (resonant 1.5 - 5 kHz)
    - Pink noise bed of diffuse rainfall
    - Turbulent low-frequency bubbling stream (300 - 1500 Hz)
    """
    rng = np.random.default_rng(202)
    t = np.linspace(0, DURATION_SEC, N_SAMPLES, endpoint=False)
    
    # 1. Diffuse rain noise bed (shaped pink noise)
    white = rng.standard_normal(N_SAMPLES)
    b_pink, a_pink = signal.butter(1, 1000.0 / (FS / 2), btype='low')
    rain_bed = signal.filtfilt(b_pink, a_pink, white) * 0.4
    
    # 2. Bubble & stream trickle (bandpass 250 - 1800 Hz with slow random amplitude modulation)
    b_stream, a_stream = signal.butter(3, [250.0 / (FS / 2), 1800.0 / (FS / 2)], btype='bandpass')
    stream_base = signal.filtfilt(b_stream, a_stream, rng.standard_normal(N_SAMPLES))
    stream_mod = 0.5 * (1.0 + np.sin(2 * np.pi * 1.5 * t) * np.cos(2 * np.pi * 0.7 * t))
    stream = stream_base * stream_mod * 0.5
    
    # 3. Discrete droplet impacts (Poisson distributed transients)
    droplets = np.zeros(N_SAMPLES)
    n_drops = int(DURATION_SEC * 120)  # 120 drops per sec
    drop_indices = rng.integers(0, N_SAMPLES - int(0.05 * FS), size=n_drops)
    drop_durs = rng.integers(int(0.005 * FS), int(0.02 * FS), size=n_drops)
    
    for idx, dur in zip(drop_indices, drop_durs):
        f_drop = rng.uniform(1800.0, 4800.0)
        t_d = np.linspace(0, dur / FS, dur, endpoint=False)
        d_env = np.exp(-t_d * 250.0)
        droplets[idx:idx + dur] += 0.08 * np.sin(2 * np.pi * f_drop * t_d) * d_env
        
    combined = rain_bed + stream + droplets
    return normalize_audio(combined, target_peak_db=-2.0)


def create_all_datasets():
    os.makedirs(INPUT_DIR, exist_ok=True)
    
    print("[1/4] Generating Group 1: Traffic & Urban Low-Frequency Noise (50-500 Hz)...")
    traffic = generate_traffic_noise()
    traffic_path = os.path.join(INPUT_DIR, "traffic_urban_noise_48k.wav")
    sf.write(traffic_path, traffic, FS)
    print(f" -> Saved: {traffic_path} ({len(traffic)/FS:.1f}s)")
    
    print("[2/4] Generating Group 2: Speech Conversation (Confidential Meeting)...")
    speech = generate_speech()
    speech_path = os.path.join(INPUT_DIR, "speech_conversation_48k.wav")
    sf.write(speech_path, speech, FS)
    print(f" -> Saved: {speech_path} ({len(speech)/FS:.1f}s)")
    
    print("[3/4] Generating Group 3a: Ambient Acoustic Music...")
    music = generate_ambient_music()
    music_path = os.path.join(INPUT_DIR, "ambient_acoustic_music_48k.wav")
    sf.write(music_path, music, FS)
    print(f" -> Saved: {music_path} ({len(music)/FS:.1f}s)")
    
    print("[4/4] Generating Group 3b: Nature Rain & Stream Sound...")
    rain = generate_nature_rain_stream()
    rain_path = os.path.join(INPUT_DIR, "nature_rain_stream_48k.wav")
    sf.write(rain_path, rain, FS)
    print(f" -> Saved: {rain_path} ({len(rain)/FS:.1f}s)")
    
    print("\nAll input datasets generated successfully at 48 kHz!")


if __name__ == "__main__":
    create_all_datasets()
