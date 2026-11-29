"""
dataset_generator_v4.py
Extended Input Audio Dataset Generator — V4.0
Keeps all 4 V3.1 input signals and generates additional V4.0 stress-test signals (48 kHz):
  5. Neighbor Karaoke noise (punchy 65-140 Hz kick/bass + vocal melody 250-2500 Hz)
  6. Construction Site noise (jackhammer 12 Hz impacts + concrete drill + heavy low thuds)
"""

import os
import numpy as np
import scipy.signal as signal
import soundfile as sf

from dataset_generator import create_all_datasets as create_v31_datasets, normalize_audio, FS, DURATION_SEC, N_SAMPLES, INPUT_DIR


def generate_karaoke_noise() -> np.ndarray:
    """
    Synthesizes neighbor karaoke bleeding through party/window wall:
      - Electronic drum kick thumps (65 Hz -> 42 Hz pitch drop at 124 BPM)
      - Thumping bassline (70 - 150 Hz)
      - Reverb-soaked vocal melody & mid-band accompaniment (300 - 2500 Hz)
    """
    t = np.linspace(0, DURATION_SEC, N_SAMPLES, endpoint=False)
    rng = np.random.default_rng(404)

    # 1. Kick drum at 124 BPM (~0.4839 s/beat)
    beat_period = 60.0 / 124.0
    kicks = np.zeros(N_SAMPLES, dtype=np.float64)
    beat_times = np.arange(0.1, DURATION_SEC - 0.3, beat_period)
    kick_len = int(0.28 * FS)
    tk = np.linspace(0, 0.28, kick_len, endpoint=False)
    # Chirp 110 -> 52 Hz
    f_kick = 52.0 + 58.0 * np.exp(-tk * 28.0)
    phase_kick = 2.0 * np.pi * np.cumsum(f_kick) / FS
    kick_wave = np.sin(phase_kick) * np.exp(-tk * 11.0)
    for bt in beat_times:
        idx = int(bt * FS)
        kicks[idx:idx + kick_len] += kick_wave * 0.9

    # 2. Sub/mid bassline (92 Hz, 110 Hz, 123 Hz, 82 Hz)
    bass_notes = [92.5, 110.0, 123.5, 82.4]
    bass = np.zeros(N_SAMPLES, dtype=np.float64)
    for i, bt in enumerate(beat_times):
        idx = int(bt * FS)
        dur = min(int(beat_period * 0.85 * FS), N_SAMPLES - idx)
        tb = np.linspace(0, dur / FS, dur, endpoint=False)
        fn = bass_notes[(i // 2) % len(bass_notes)]
        w = (0.7 * np.sin(2 * np.pi * fn * tb) +
             0.35 * np.sin(2 * np.pi * 2 * fn * tb)) * np.exp(-tb * 4.5)
        bass[idx:idx + dur] += w * 0.55

    # 3. Karaoke vocal formants + chord synth (melodic midband 300-2200 Hz)
    melody_freqs = [329.6, 392.0, 440.0, 392.0, 349.2, 329.6, 293.7, 329.6]
    vocals = np.zeros(N_SAMPLES, dtype=np.float64)
    phrase_dur = 0.65
    for i, st in enumerate(np.arange(0.2, DURATION_SEC - phrase_dur, phrase_dur)):
        idx = int(st * FS)
        dur = int(phrase_dur * FS)
        tv = np.linspace(0, phrase_dur, dur, endpoint=False)
        f0 = melody_freqs[i % len(melody_freqs)]
        vib = 1.0 + 0.012 * np.sin(2 * np.pi * 5.5 * tv)
        inst_f = f0 * vib
        ph = 2.0 * np.pi * np.cumsum(inst_f) / FS
        # Formant-rich saw-like harmonic sum
        v = (0.5 * np.sin(ph) + 0.35 * np.sin(2 * ph) + 0.22 * np.sin(3 * ph) + 0.15 * np.sin(4 * ph))
        env = np.sin(np.pi * tv / phrase_dur) ** 0.7
        vocals[idx:idx + dur] += v * env * 0.45

    # Small room echo on karaoke vocals
    delay_echo = int(0.11 * FS)
    vocals[delay_echo:] += 0.30 * vocals[:-delay_echo]

    # Mild crowd / room ambiance
    amb = signal.lfilter(*signal.butter(2, [200 / (FS / 2), 1800 / (FS / 2)], btype='bandpass'),
                         rng.standard_normal(N_SAMPLES)) * 0.08

    combined = kicks + bass + vocals + amb
    return normalize_audio(combined, target_peak_db=-1.0)


def generate_construction_noise() -> np.ndarray:
    """
    Synthesizes heavy urban construction site noise:
      - Jackhammer / concrete breaker (14 Hz sharp impact bursts, broadband 80-3500 Hz)
      - Heavy diesel generator / excavator idle drone (55-180 Hz)
      - Circular concrete saw whine bursts (650-1400 Hz)
    """
    t = np.linspace(0, DURATION_SEC, N_SAMPLES, endpoint=False)
    rng = np.random.default_rng(505)

    # 1. Heavy machinery diesel drone (62 Hz + harmonics)
    rpm_mod = 1.0 + 0.04 * np.sin(2 * np.pi * 0.35 * t)
    f0 = 62.0 * rpm_mod
    machinery = (
        0.75 * np.sin(2 * np.pi * f0 * t) +
        0.55 * np.sin(2 * np.pi * 2 * f0 * t + 0.4) +
        0.40 * np.sin(2 * np.pi * 3 * f0 * t + 1.1) +
        0.25 * np.sin(2 * np.pi * 4 * f0 * t)
    ) * 0.45

    # 2. Jackhammer intermittent bursts (on 2.5s, off 1.2s)
    jackhammer = np.zeros(N_SAMPLES, dtype=np.float64)
    strike_rate = 14.0  # hits/sec
    strike_len = int(0.055 * FS)
    ts = np.linspace(0, 0.055, strike_len, endpoint=False)
    hit_noise = rng.standard_normal(strike_len)
    b_jh, a_jh = signal.butter(2, [90.0 / (FS / 2), 3200.0 / (FS / 2)], btype='bandpass')
    hit_shape = signal.lfilter(b_jh, a_jh, hit_noise) * np.exp(-ts * 75.0)
    # Add low-frequency concrete thud
    thud = np.sin(2 * np.pi * 95.0 * ts) * np.exp(-ts * 45.0)
    hit_wave = 0.7 * hit_shape + 0.8 * thud

    burst_windows = [(0.5, 3.8), (5.0, 8.5), (10.0, 14.2), (15.5, 19.0)]
    for b_start, b_end in burst_windows:
        hit_times = np.arange(b_start, b_end, 1.0 / strike_rate)
        for ht in hit_times:
            jitter = rng.uniform(-0.004, 0.004)
            idx = max(0, min(N_SAMPLES - strike_len - 1, int((ht + jitter) * FS)))
            jackhammer[idx:idx + strike_len] += hit_wave * rng.uniform(0.75, 1.15)

    # 3. Angle grinder / concrete saw pass during middle window
    saw = np.zeros(N_SAMPLES, dtype=np.float64)
    s0, s1 = int(6.5 * FS), int(11.5 * FS)
    t_saw = t[s0:s1] - 6.5
    f_saw = 780.0 + 140.0 * np.sin(2 * np.pi * 0.4 * t_saw)
    saw_wave = (0.5 * np.sin(2 * np.pi * f_saw * t_saw) +
                0.3 * np.sin(2 * np.pi * 2 * f_saw * t_saw)) * np.sin(np.pi * t_saw / 5.0)
    saw[s0:s1] = saw_wave * 0.35

    combined = machinery + jackhammer + saw
    return normalize_audio(combined, target_peak_db=-1.0)


def create_all_datasets_v4():
    os.makedirs(INPUT_DIR, exist_ok=True)
    # Only generate V3.1 datasets if missing (avoids regenerating TTS unnecessarily)
    req_v31 = [
        "traffic_urban_noise_48k.wav",
        "speech_conversation_48k.wav",
        "ambient_acoustic_music_48k.wav",
        "nature_rain_stream_48k.wav",
    ]
    if not all(os.path.exists(os.path.join(INPUT_DIR, fn)) for fn in req_v31):
        create_v31_datasets()
    else:
        print("[V4 Dataset] Existing V3.1 input WAVs verified.")

    print("[5/6] Generating V4.0 Stress Test: Neighbor Karaoke (65Hz-2.5kHz)...")
    karaoke = generate_karaoke_noise()
    k_path = os.path.join(INPUT_DIR, "karaoke_neighbor_48k.wav")
    sf.write(k_path, karaoke, FS)
    print(f" -> Saved: {k_path} ({len(karaoke)/FS:.1f}s)")

    print("[6/6] Generating V4.0 Stress Test: Construction Site (Impulsive + Drone)...")
    constr = generate_construction_noise()
    c_path = os.path.join(INPUT_DIR, "construction_site_48k.wav")
    sf.write(c_path, constr, FS)
    print(f" -> Saved: {c_path} ({len(constr)/FS:.1f}s)")


if __name__ == "__main__":
    create_all_datasets_v4()
