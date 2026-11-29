"""
room_physics_v4.py
Acoustic Room Physics & Bidirectional Door/Window Transmission Engine — V4.0

Upgrades over V3.1:
  - Glass window/door transmission loss (STC-28 6 mm glass: mass law + 2.5 kHz coincidence dip)
  - Door perimeter gap slit diffraction model (configurable gap_mm: 0.5 mm sealed vs 2.0 mm standard vs 5.0 mm leaky)
  - Structural flanking transmission floor (-38 dB)
  - Bidirectional propagation: Outside->Inside (Traffic, Karaoke, Construction, Rain) AND Inside->Outside (Speech Privacy & Transparency)
  - Variable active acoustic bar topology: 2, 4, 6, 8 bars
  - Fast vectorized grid RIR synthesis for 20x15 room floor heat-maps
"""

import numpy as np
import scipy.signal as signal
import pyroomacoustics as pra

# Reduce Pyroomacoustics internal RIR sinc centering padding (default 81 -> 17)
# so cascaded paths (ref -> bar -> err) preserve true physical acoustic causality.
pra.constants.set("frac_delay_length", 17)

FS = 48000
SPEED_OF_SOUND = 343.0
ROOM_DIM = [4.2, 3.5, 2.8]   # Lx, Ly, Lz (m)
RT60_TARGET = 0.52           # Target reverberation time (s)

# ─── Source positions ─────────────────────────────────────────────────────────
SRC_OUTDOOR_WALL = np.array([0.08, 1.75, 1.40])  # Door/window aperture plane (x -> 0)
SRC_TRAFFIC      = np.array([0.08, 1.75, 1.40])
SRC_KARAOKE      = np.array([0.08, 1.40, 1.35])
SRC_CONSTRUCTION = np.array([0.08, 2.10, 1.50])
SRC_RAIN_OUT     = np.array([0.08, 1.75, 1.80])

SRC_SPEECH_IN    = np.array([2.50, 2.00, 1.30])  # Indoor speech source (meeting area)

# ─── Variable Active Acoustic Bar Layouts (up to 8 bars) ──────────────────────
ALL_BARS = {
    1: np.array([0.20, 1.75, 1.40]),   # North wall (door/window frame center)
    2: np.array([4.00, 1.75, 1.40]),   # South wall
    3: np.array([2.10, 0.20, 1.40]),   # West wall
    4: np.array([2.10, 3.30, 1.40]),   # East wall
    5: np.array([0.20, 0.75, 1.40]),   # NW corner (door/window edge)
    6: np.array([0.20, 2.75, 1.40]),   # NE corner (door/window edge)
    7: np.array([3.95, 0.75, 1.40]),   # SW corner (desk reinforcement)
    8: np.array([3.95, 2.75, 1.40]),   # SE corner (symmetrical modal corner)
}

BAR_CONFIGS = {
    2: [1, 2],
    4: [1, 2, 3, 4],
    6: [1, 2, 3, 4, 5, 6],
    8: [1, 2, 3, 4, 5, 6, 7, 8],
}

ALL_ERROR_MICS = {
    1: np.array([0.48, 1.75, 1.40]),
    2: np.array([3.85, 1.75, 1.40]),
    3: np.array([2.10, 0.35, 1.40]),
    4: np.array([2.10, 3.15, 1.40]),
    5: np.array([0.48, 0.75, 1.40]),
    6: np.array([0.48, 2.75, 1.40]),
    7: np.array([3.80, 0.75, 1.40]),
    8: np.array([3.80, 2.75, 1.40]),
}

# Reference microphone placed right at window/door outer inlet facing noise source
REF_MIC = np.array([0.06, 1.75, 1.40])

# Named Virtual Listener Measurement Positions (for user-movement & multi-zone tests)
MEAS_POINTS = {
    "center":   np.array([2.10, 1.75, 1.20]),
    "corner":   np.array([3.50, 0.80, 1.20]),
    "corridor": np.array([0.05, 1.75, 1.20]),   # Door exit plane -> augmented to 1m corridor
    "desk":     np.array([3.00, 2.80, 1.00]),   # Seated desk position
    "sofa":     np.array([1.10, 2.55, 0.90]),   # Near window/sofa zone
    "doorway":  np.array([0.55, 1.75, 1.20]),   # Standing near door/window
}

EAR_SPACING = 0.18  # m


# ─── Glass, Door Gap & Composite Transmission Loss Models ─────────────────────
def glass_transmission_loss_db(freqs: np.ndarray, thickness_mm: float = 6.0) -> np.ndarray:
    """
    Single-pane tempered glass transmission loss (mass law + coincidence dip).
    6 mm glass ~ 15 kg/m^2, coincidence freq ~ 2100 Hz.
    """
    m_glass = 2.5 * thickness_mm  # kg/m^2 (soda-lime glass density ~2500 kg/m^3)
    tl_mass = 20.0 * np.log10(np.maximum(freqs, 10.0) * m_glass) - 47.5
    tl_mass = np.clip(tl_mass, 6.0, 48.0)

    # Coincidence dip around fc ~ 12600 / thickness_mm
    f_coin = 12600.0 / thickness_mm
    dip = 6.5 * np.exp(-0.5 * (np.log2(np.maximum(freqs, 10.0) / f_coin) / 0.45) ** 2)
    return np.clip(tl_mass - dip, 5.0, 48.0)


def door_gap_tl_db(freqs: np.ndarray, gap_mm: float = 2.0) -> np.ndarray:
    """
    Slit/gap acoustic transmission loss for door perimeter clearance.
    Low frequencies diffract cleanly through air gaps (small ka -> near 0 dB barrier).
    """
    gap_m = max(gap_mm, 0.1) * 1e-3
    ka = 2.0 * np.pi * np.maximum(freqs, 10.0) * gap_m / SPEED_OF_SOUND
    # Effective slit transmission increases smoothly at resonance and leaks low-end
    eff_tau = np.clip(0.35 + 0.65 * np.minimum(1.0, ka * 2.5), 0.1, 1.0)
    # Tighter gaps (<1 mm) introduce viscous damping at high freq
    if gap_mm <= 0.8:
        viscous_atten = 1.0 / (1.0 + (freqs / 1500.0) ** 2)
        eff_tau *= (0.4 + 0.6 * viscous_atten)
    tl = -10.0 * np.log10(np.maximum(eff_tau, 1e-4))
    return np.clip(tl, 0.5, 25.0)


def compute_composite_tl(freqs: np.ndarray, gap_mm: float = 2.0, glass_mm: float = 6.0) -> dict:
    """
    Combines parallel transmission paths across a 2.0 m^2 door/window assembly:
      - Glass panel (1.6 m^2)
      - Perimeter air gap (perimeter ~6.0 m * gap_mm)
      - Structural flanking path (-38 dB floor)
    Returns dict with TL curves and composite linear magnitude response.
    """
    area_glass = 1.60
    area_gap = 6.0 * (gap_mm * 1e-3)
    area_total = area_glass + area_gap

    tl_glass = glass_transmission_loss_db(freqs, thickness_mm=glass_mm)
    tl_gap = door_gap_tl_db(freqs, gap_mm=gap_mm)
    tl_flank = np.full_like(freqs, 38.0, dtype=np.float64)

    tau_glass = (10.0 ** (-tl_glass / 10.0)) * (area_glass / area_total)
    tau_gap = (10.0 ** (-tl_gap / 10.0)) * (area_gap / area_total)
    tau_flank = 10.0 ** (-tl_flank / 10.0)

    tau_total = np.clip(tau_glass + tau_gap + tau_flank, 1e-5, 1.0)
    tl_composite = -10.0 * np.log10(tau_total)

    return {
        "freqs": freqs,
        "tl_glass_db": tl_glass,
        "tl_gap_db": tl_gap,
        "tl_composite_db": tl_composite,
        "gain_linear": np.sqrt(tau_total),
    }


def build_composite_door_filter(fs: int = FS, n_taps: int = 513, gap_mm: float = 2.0, glass_mm: float = 6.0) -> np.ndarray:
    """Builds causal minimum-phase FIR filter representing glass+gap insertion loss (no artificial 5ms delay)."""
    freqs = np.linspace(10.0, fs / 2.0 - 10.0, 1024)
    tl_data = compute_composite_tl(freqs, gap_mm=gap_mm, glass_mm=glass_mm)
    gain = tl_data["gain_linear"]
    f_grid = np.concatenate([[0.0], freqs / (fs / 2.0), [1.0]])
    g_grid = np.concatenate([[gain[0]], gain, [gain[-1]]])
    # firwin2 with odd taps, converted to causal minimum-phase (preserves |H(f)| without linear-phase group delay)
    b_lin = signal.firwin2(2 * n_taps - 1, f_grid, g_grid)
    # Square magnitude before minimum_phase since minimum_phase takes power spectrum root
    h_sq = signal.fftconvolve(b_lin, b_lin)
    b_min = signal.minimum_phase(h_sq, method='homomorphic')
    return b_min[:n_taps]


def calculate_room_modes(f_min: float = 50.0, f_max: float = 300.0) -> dict:
    lx, ly, lz = ROOM_DIM
    modes = []
    nx_max = int(np.ceil(2 * f_max * lx / SPEED_OF_SOUND)) + 1
    ny_max = int(np.ceil(2 * f_max * ly / SPEED_OF_SOUND)) + 1
    nz_max = int(np.ceil(2 * f_max * lz / SPEED_OF_SOUND)) + 1
    for nx in range(nx_max):
        for ny in range(ny_max):
            for nz in range(nz_max):
                if nx == ny == nz == 0:
                    continue
                f = (SPEED_OF_SOUND / 2.0) * np.sqrt((nx / lx) ** 2 + (ny / ly) ** 2 + (nz / lz) ** 2)
                if f_min <= f <= f_max:
                    n_nz = int(nx > 0) + int(ny > 0) + int(nz > 0)
                    m_type = ["", "axial", "tangential", "oblique"][n_nz]
                    modes.append({"freq": round(float(f), 2), "indices": (nx, ny, nz), "type": m_type})
    modes.sort(key=lambda m: m["freq"])
    volume = lx * ly * lz
    schroeder = 2000.0 * np.sqrt(RT60_TARGET / volume)
    return {
        "volume_m3": round(volume, 2),
        "schroeder_frequency_hz": round(schroeder, 2),
        "total_modes": len(modes),
        "modes": modes,
    }


class RoomAcousticsModelV4:
    """
    V4.0 Acoustic Model supporting 2/4/6/8 active bars, composite door/glass TL,
    bidirectional propagation (Outside<->Inside), and fast grid RIR computation.
    """

    def __init__(self, fs: int = FS, max_order: int = 6, n_bars: int = 4, gap_mm: float = 2.0, glass_mm: float = 6.0):
        assert n_bars in BAR_CONFIGS, f"n_bars must be in {list(BAR_CONFIGS.keys())}"
        self.fs = fs
        self.max_order = max_order
        self.n_bars = n_bars
        self.gap_mm = gap_mm
        self.glass_mm = glass_mm
        self.bar_ids = BAR_CONFIGS[n_bars]
        self.bars = {bid: ALL_BARS[bid] for bid in self.bar_ids}
        self.error_mics = {bid: ALL_ERROR_MICS[bid] for bid in self.bar_ids}
        self.absorption, _ = pra.inverse_sabine(RT60_TARGET, ROOM_DIM)
        self.rirs: dict[str, np.ndarray] = {}
        self.door_fir = build_composite_door_filter(fs=self.fs, gap_mm=gap_mm, glass_mm=glass_mm)

    def _create_room(self, max_order: int = None):
        mo = self.max_order if max_order is None else max_order
        return pra.ShoeBox(
            ROOM_DIM, fs=self.fs,
            materials=pra.Material(self.absorption),
            max_order=min(mo, 10)
        )

    def _apply_door_filter(self, rir: np.ndarray) -> np.ndarray:
        return signal.fftconvolve(rir, self.door_fir)[:len(rir) + len(self.door_fir) - 1]

    def compute_all_rirs(self, verbose: bool = True):
        if verbose:
            print(f"[RoomV4] n_bars={self.n_bars}, RT60={RT60_TARGET}s, gap={self.gap_mm}mm, glass={self.glass_mm}mm, ISM order={self.max_order}")

        all_meas_pos = list(MEAS_POINTS.values())
        all_meas_name = list(MEAS_POINTS.keys())
        err_pos = [self.error_mics[b] for b in self.bar_ids]
        err_name = [f"err_mic_{b}" for b in self.bar_ids]

        outdoor_sources = {
            "traffic":      SRC_TRAFFIC,
            "karaoke":      SRC_KARAOKE,
            "construction": SRC_CONSTRUCTION,
            "rain":         SRC_RAIN_OUT,
        }

        total_paths = 0
        # A. Outdoor -> Indoor (through glass + door gap)
        for src_name, src_pos in outdoor_sources.items():
            room = self._create_room()
            src_clipped = np.clip(src_pos, [0.05] * 3, [d - 0.05 for d in ROOM_DIM])
            room.add_source(src_clipped.tolist())
            mic_positions = [REF_MIC] + err_pos + all_meas_pos
            mic_names = ["ref_mic"] + err_name + all_meas_name
            room.add_microphone_array(np.array(mic_positions).T)
            room.compute_rir()
            for i, name in enumerate(mic_names):
                raw_rir = np.array(room.rir[i][0], dtype=np.float64)
                if name == "ref_mic":
                    # External/boundary reference sees door-face pressure (minimal enclosure TL)
                    self.rirs[f"{src_name}_to_{name}"] = raw_rir
                else:
                    self.rirs[f"{src_name}_to_{name}"] = self._apply_door_filter(raw_rir)
                total_paths += 1

        # B. Indoor Speech -> Room & Corridor (Inside -> Outside through door TL)
        room_sp = self._create_room()
        room_sp.add_source(SRC_SPEECH_IN.tolist())
        sp_mic_pos = [REF_MIC] + err_pos + all_meas_pos
        sp_mic_name = ["ref_mic"] + err_name + all_meas_name
        room_sp.add_microphone_array(np.array(sp_mic_pos).T)
        room_sp.compute_rir()
        for i, name in enumerate(sp_mic_name):
            raw_rir = np.array(room_sp.rir[i][0], dtype=np.float64)
            if name == "corridor":
                self.rirs[f"speech_to_{name}"] = self._apply_door_filter(raw_rir)
            else:
                self.rirs[f"speech_to_{name}"] = raw_rir
            total_paths += 1

        # C. Bar Loudspeakers -> Error Mics & Measurement Points
        for bar_id in self.bar_ids:
            room_bar = self._create_room()
            room_bar.add_source(self.bars[bar_id].tolist())
            bar_mic_pos = err_pos + all_meas_pos
            bar_mic_name = err_name + all_meas_name
            room_bar.add_microphone_array(np.array(bar_mic_pos).T)
            room_bar.compute_rir()
            for i, name in enumerate(bar_mic_name):
                raw_rir = np.array(room_bar.rir[i][0], dtype=np.float64)
                if name == "corridor":
                    # Interior bar audio escaping to corridor experiences door transmission loss
                    self.rirs[f"bar_{bar_id}_to_{name}"] = self._apply_door_filter(raw_rir)
                else:
                    self.rirs[f"bar_{bar_id}_to_{name}"] = raw_rir
                total_paths += 1

        self._augment_corridor_paths()
        if verbose:
            print(f"[RoomV4] RIR computation complete. Total acoustic paths cached: {total_paths}")

    def _augment_corridor_paths(self):
        door_dist = 1.0
        dt_samples = int(round((door_dist / SPEED_OF_SOUND) * self.fs))
        atten = 1.0 / (1.0 + door_dist)

        corridor_tail_len = int(0.12 * self.fs)
        t_tail = np.linspace(0, 0.12, corridor_tail_len)
        rng = np.random.default_rng(777)
        tail = rng.standard_normal(corridor_tail_len) * np.exp(-t_tail * 18.0)

        for key in list(self.rirs.keys()):
            if key.endswith("_to_corridor"):
                base = self.rirs[key]
                extended = np.zeros(len(base) + dt_samples + corridor_tail_len)
                extended[dt_samples:dt_samples + len(base)] = base * atten
                tail_part = signal.fftconvolve(base, tail)[:len(base)] * 0.12
                extended[dt_samples:dt_samples + len(base)] += tail_part
                self.rirs[key] = extended

    def compute_grid_rirs(self, grid_x: np.ndarray, grid_y: np.ndarray, z_ear: float = 1.20,
                          source_name: str = "traffic", max_order: int = 4) -> dict:
        """
        Batch-computes RIRs for all (NX * NY) floor-plan points in a single pyroomacoustics pass per source.
        ~300x faster than looping ShoeBox creations.
        Returns:
          'primary': list of RIRs (len = NX*NY)
          'bars': dict[bar_id -> list of RIRs (len = NX*NY)]
        """
        X_m, Y_m = np.meshgrid(grid_x, grid_y)  # shape (NY, NX)
        coords = np.vstack([X_m.ravel(), Y_m.ravel(), np.full(X_m.size, z_ear)])  # shape (3, M)

        src_map = {
            "traffic": SRC_TRAFFIC,
            "karaoke": SRC_KARAOKE,
            "construction": SRC_CONSTRUCTION,
            "rain": SRC_RAIN_OUT,
        }
        src_pos = np.clip(src_map.get(source_name, SRC_TRAFFIC), [0.05] * 3, [d - 0.05 for d in ROOM_DIM])

        # Primary source -> all M grid points
        r_prim = self._create_room(max_order=max_order)
        r_prim.add_source(src_pos.tolist())
        r_prim.add_microphone_array(coords)
        r_prim.compute_rir()
        prim_rirs = [self._apply_door_filter(np.array(r_prim.rir[m][0], dtype=np.float64)) for m in range(coords.shape[1])]

        # Each active bar -> all M grid points
        bar_rirs = {}
        for bid in self.bar_ids:
            r_bar = self._create_room(max_order=max_order)
            r_bar.add_source(self.bars[bid].tolist())
            r_bar.add_microphone_array(coords)
            r_bar.compute_rir()
            bar_rirs[bid] = [np.array(r_bar.rir[m][0], dtype=np.float64) for m in range(coords.shape[1])]

        return {"primary": prim_rirs, "bars": bar_rirs, "ny": len(grid_y), "nx": len(grid_x)}


if __name__ == "__main__":
    modes = calculate_room_modes(50.0, 300.0)
    print(f"Room {ROOM_DIM} | Vol={modes['volume_m3']} m^3 | Schroeder={modes['schroeder_frequency_hz']} Hz | Modes={modes['total_modes']}")
    model = RoomAcousticsModelV4(n_bars=4)
    model.compute_all_rirs()
