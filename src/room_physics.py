"""
room_physics.py
Acoustic Room Physics & RIR Engine for 4-Bar Active Acoustic System V3.1
Room dimensions: 4.2m x 3.5m x 2.8m, RT60 = 0.52s.
Computes room modes, Schroeder frequency, and impulse responses using Pyroomacoustics ISM.
"""

import os
import json
import numpy as np
import scipy.signal as signal
import pyroomacoustics as pra

FS = 48000
SPEED_OF_SOUND = 343.0  # m/s
ROOM_DIM = [4.2, 3.5, 2.8]  # Lx, Ly, Lz in meters
RT60_TARGET = 0.52  # Target reverberation time in seconds

# Coordinates definition
# 1. Primary Noise Source (Window boundary at x = 0.1m)
SRC_NOISE = np.array([0.10, 1.75, 1.40])

# 2. Speech Source (Inside room meeting area)
SRC_SPEECH = np.array([2.50, 2.00, 1.30])

# 3. 4 Active Acoustic Bars (Wall/door mounted symmetrically)
# Bar 1: North/Front wall (near window & entrance door)
# Bar 2: South/Back wall
# Bar 3: West/Left wall
# Bar 4: East/Right wall
BAR_SPEAKERS = {
    1: np.array([0.20, 1.75, 1.40]),
    2: np.array([4.00, 1.75, 1.40]),
    3: np.array([2.10, 0.20, 1.40]),
    4: np.array([2.10, 3.30, 1.40])
}

# Reference Microphone (placed right at window/noise inlet facing external wavefront)
REF_MIC = np.array([0.08, 1.75, 1.40])

# Error Microphones on/near the 4 bars
ERROR_MICS = {
    1: np.array([0.30, 1.75, 1.40]),  # Local error mic for Bar 1
    2: np.array([3.85, 1.75, 1.40]),  # Bar 2
    3: np.array([2.10, 0.35, 1.40]),  # Bar 3
    4: np.array([2.10, 3.15, 1.40])   # Bar 4
}

# 4. Measurement Points (Virtual Microphones)
# Point 1: Room Center (Listening area)
# Point 2: Work desk corner
# Point 3: Outside hallway (1.0m outside door plane)
MEAS_POINTS = {
    "center": np.array([2.10, 1.75, 1.20]),
    "corner": np.array([3.50, 0.80, 1.20]),
    "corridor": np.array([0.05, 1.75, 1.20])  # Aperture/door exit leading to corridor
}

# Interaural spacing for binaural evaluation (18 cm head diameter)
EAR_SPACING = 0.18


def calculate_room_modes(f_min=80.0, f_max=250.0):
    """
    Computes theoretical room modes (axial, tangential, oblique) in the 80-250 Hz region.
    """
    lx, ly, lz = ROOM_DIM
    modes = []
    
    # Search indices
    nx_max = int(np.ceil(2 * f_max * lx / SPEED_OF_SOUND))
    ny_max = int(np.ceil(2 * f_max * ly / SPEED_OF_SOUND))
    nz_max = int(np.ceil(2 * f_max * lz / SPEED_OF_SOUND))
    
    for nx in range(nx_max + 1):
        for ny in range(ny_max + 1):
            for nz in range(nz_max + 1):
                if nx == 0 and ny == 0 and nz == 0:
                    continue
                f = (SPEED_OF_SOUND / 2.0) * np.sqrt((nx / lx)**2 + (ny / ly)**2 + (nz / lz)**2)
                if f_min <= f <= f_max:
                    mode_type = "axial" if (int(nx>0) + int(ny>0) + int(nz>0) == 1) else \
                                ("tangential" if (int(nx>0) + int(ny>0) + int(nz>0) == 2) else "oblique")
                    modes.append({
                        "freq": round(float(f), 2),
                        "indices": (nx, ny, nz),
                        "type": mode_type
                    })
                    
    modes.sort(key=lambda m: m["freq"])
    volume = lx * ly * lz
    schroeder_freq = 2000.0 * np.sqrt(RT60_TARGET / volume)
    
    return {
        "volume_m3": round(volume, 2),
        "schroeder_frequency_hz": round(schroeder_freq, 2),
        "total_modes_80_250hz": len(modes),
        "modes": modes
    }


class RoomAcousticsModel:
    """
    Manages Room Impulse Response (RIR) synthesis and filtering.
    """
    def __init__(self, fs=FS, max_order=10):
        self.fs = fs
        self.max_order = max_order
        self.absorption, self.max_order_rec = pra.inverse_sabine(RT60_TARGET, ROOM_DIM)
        self.rirs = {}
        
    def _create_room(self):
        return pra.ShoeBox(
            ROOM_DIM,
            fs=self.fs,
            materials=pra.Material(self.absorption),
            max_order=min(self.max_order, 10)
        )
        
    def compute_all_rirs(self):
        """
        Computes all required RIRs:
        - Primary path: Noise -> Ref Mic, Error Mics (1..4), Meas Points (center, corner, corridor)
        - Secondary paths: Bar Speakers (1..4) -> Error Mics (1..4), Meas Points
        - Speech path: Speech -> Corridor, Center, Corner
        """
        print(f"Computing Room Impulse Responses (RT60={RT60_TARGET}s, ISM max_order={self.max_order})...")
        
        # 1. Primary paths from Noise Source
        room = self._create_room()
        room.add_source(SRC_NOISE)
        
        mic_positions = [REF_MIC]
        mic_names = ["ref_mic"]
        
        for k, pos in ERROR_MICS.items():
            mic_positions.append(pos)
            mic_names.append(f"err_mic_{k}")
            
        for k, pos in MEAS_POINTS.items():
            mic_positions.append(pos)
            mic_names.append(f"meas_{k}")
            
        # Add to room (pra expects array of shape (3, N))
        mic_array = np.array(mic_positions).T
        room.add_microphone_array(mic_array)
        room.compute_rir()
        
        for i, name in enumerate(mic_names):
            self.rirs[f"noise_to_{name}"] = np.array(room.rir[i][0], dtype=np.float64)
            
        # 2. Secondary paths from each of the 4 Bar Loudspeakers
        for bar_idx, bar_pos in BAR_SPEAKERS.items():
            room_bar = self._create_room()
            room_bar.add_source(bar_pos)
            
            # Error mics + Meas points
            mic_pos_list = []
            mic_id_list = []
            
            for k, pos in ERROR_MICS.items():
                mic_pos_list.append(pos)
                mic_id_list.append(f"err_mic_{k}")
                
            for k, pos in MEAS_POINTS.items():
                mic_pos_list.append(pos)
                mic_id_list.append(f"meas_{k}")
                
            room_bar.add_microphone_array(np.array(mic_pos_list).T)
            room_bar.compute_rir()
            
            for i, name in enumerate(mic_id_list):
                self.rirs[f"bar_{bar_idx}_to_{name}"] = np.array(room_bar.rir[i][0], dtype=np.float64)
                
        # 3. Speech Source paths
        room_speech = self._create_room()
        room_speech.add_source(SRC_SPEECH)
        speech_mics = [MEAS_POINTS["center"], MEAS_POINTS["corner"], MEAS_POINTS["corridor"]]
        speech_names = ["meas_center", "meas_corner", "meas_corridor"]
        for k, pos in ERROR_MICS.items():
            speech_mics.append(pos)
            speech_names.append(f"err_mic_{k}")
            
        room_speech.add_microphone_array(np.array(speech_mics).T)
        room_speech.compute_rir()
        
        for i, name in enumerate(speech_names):
            self.rirs[f"speech_to_{name}"] = np.array(room_speech.rir[i][0], dtype=np.float64)
            
        # Model door transmission for corridor (1.0m outside door into corridor)
        # Propagation delay = 1.0m / 343m/s ~ 2.91ms, with 1/r spreading and door attenuation
        self._augment_corridor_paths()
        print(f"RIR generation complete. Total {len(self.rirs)} acoustic transfer paths cached.")
        
    def _augment_corridor_paths(self):
        """
        Extends acoustic propagation from door boundary to corridor receiver at distance 1.0m.
        Applies line-of-sight propagation delay (2.91 ms), 1/r distance attenuation,
        and hallway reverberation (corridor reflection tail).
        """
        door_dist = 1.0  # 1 meter into corridor
        dt_samples = int(round((door_dist / SPEED_OF_SOUND) * self.fs))
        hallway_attenuation = 1.0 / (1.0 + door_dist)  # inverse distance law
        
        # Build corridor reverberation filter (short RT60 ~ 0.30s)
        corridor_tail_len = int(0.15 * self.fs)
        t_tail = np.linspace(0, 0.15, corridor_tail_len)
        rng = np.random.default_rng(777)
        tail_noise = rng.standard_normal(corridor_tail_len) * np.exp(-t_tail * 15.0)
        
        # Convolve door aperture signal with corridor propagation
        for k in list(self.rirs.keys()):
            if k.endswith("to_meas_corridor"):
                base_rir = self.rirs[k]
                hallway_rir = np.zeros(len(base_rir) + dt_samples + corridor_tail_len)
                # Direct sound arrival
                hallway_rir[dt_samples:dt_samples + len(base_rir)] = base_rir * hallway_attenuation
                # Corridor boundary reflections
                conv_tail = signal.fftconvolve(base_rir, tail_noise)[:len(base_rir)] * 0.15
                hallway_rir[dt_samples:dt_samples + len(base_rir)] += conv_tail
                self.rirs[k] = hallway_rir


if __name__ == "__main__":
    modes_data = calculate_room_modes(80.0, 250.0)
    print("Room Dimensions:", ROOM_DIM)
    print(f"Room Volume: {modes_data['volume_m3']} m^3")
    print(f"Schroeder Frequency: {modes_data['schroeder_frequency_hz']} Hz")
    print(f"Number of modes in 80-250 Hz: {modes_data['total_modes_80_250hz']}")
    print("First 10 modes:")
    for m in modes_data["modes"][:10]:
        print(f"  {m['freq']:6.2f} Hz | indices: {m['indices']} | type: {m['type']}")
        
    model = RoomAcousticsModel(fs=48000, max_order=8)
    model.compute_all_rirs()
