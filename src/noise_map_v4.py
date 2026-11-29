"""
noise_map_v4.py
Room Noise Reduction Heat-Map Generator — V4.0

Generates a 2D spatial heat-map of ΔL (dB) across the entire 4.2m x 3.5m room
at listener ear height (z = 1.20 m) on a 20 x 15 grid (300 spatial points).

Uses batch ShoeBox ISM evaluation via `RoomAcousticsModelV4.compute_grid_rirs()`
paired with converged adaptive MIMO FxLMS speaker outputs `u_speakers`.
Evaluates both broadband ΔL and 80-250 Hz modal ΔL maps.
"""

import os
import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt

from room_physics_v4 import (
    ROOM_DIM, ALL_BARS, BAR_CONFIGS, MEAS_POINTS,
    SRC_TRAFFIC, FS
)

BASE_DIR = r"C:\Users\MINHDUC\.gemini\antigravity\scratch\acoustic_sim_v31"
PLOTS_DIR = os.path.join(BASE_DIR, "data", "plots")
CSV_DIR = os.path.join(BASE_DIR, "data", "output")

NX, NY = 20, 15
Z_EAR = 1.20
GRID_X = np.linspace(0.20, ROOM_DIM[0] - 0.20, NX)
GRID_Y = np.linspace(0.20, ROOM_DIM[1] - 0.20, NY)


def _bandlimited_rms_db(sig: np.ndarray, f_low: float = None, f_high: float = None, fs: int = FS) -> float:
    if f_low is not None and f_high is not None:
        sos = signal.butter(2, [f_low / (fs / 2.0), f_high / (fs / 2.0)], btype='bandpass', output='sos')
        sig = signal.sosfilt(sos, sig)
    rms = np.sqrt(np.mean(sig ** 2))
    return 20.0 * np.log10(max(rms, 1e-12) / 20e-6)


def compute_spatial_heatmap(
    room_model,
    noise_audio: np.ndarray,
    u_speakers: np.ndarray,
    source_name: str = "traffic",
    eval_slice: slice = None,
    band_hz: tuple = (80.0, 250.0),
    max_order: int = 4,
) -> dict:
    """
    Computes 2D floor-plan ΔL(x, y) matrices (shape NY x NX) for:
      - Broadband ΔL (50 - 2000 Hz)
      - Modal band ΔL (80 - 250 Hz)
    """
    N = len(noise_audio)
    if eval_slice is None:
        eval_slice = slice(int(5.0 * FS), int(18.0 * FS))

    grid_rirs = room_model.compute_grid_rirs(
        GRID_X, GRID_Y, z_ear=Z_EAR, source_name=source_name, max_order=max_order
    )
    prim_rirs = grid_rirs["primary"]
    bar_rirs = grid_rirs["bars"]
    bar_ids = room_model.bar_ids
    n_pts = len(prim_rirs)

    sos_modal = signal.butter(2, [band_hz[0] / (FS / 2.0), band_hz[1] / (FS / 2.0)], btype='bandpass', output='sos')
    sos_broad = signal.butter(2, [50.0 / (FS / 2.0), 1500.0 / (FS / 2.0)], btype='bandpass', output='sos')

    # Slice steady-state window (+4096-sample RIR tail pre-roll) for 3x faster exact convolution
    pad = 4096
    w0 = max(0, eval_slice.start - pad)
    w1 = min(N, eval_slice.stop)
    offset = eval_slice.start - w0
    n_win = w1 - w0
    noise_win = noise_audio[w0:w1]
    u_wins = [u_speakers[ib, w0:w1] for ib in range(len(bar_ids))]

    dL_modal = np.zeros(n_pts, dtype=np.float64)
    dL_broad = np.zeros(n_pts, dtype=np.float64)

    for m in range(n_pts):
        p_sig = signal.fftconvolve(noise_win, prim_rirs[m])[:n_win]
        s_sig = np.zeros(n_win, dtype=np.float64)
        for ib, bid in enumerate(bar_ids):
            s_sig += signal.fftconvolve(u_wins[ib], bar_rirs[bid][m])[:n_win]
        a_sig = p_sig - s_sig

        p_ss = p_sig[offset:]
        a_ss = a_sig[offset:]

        # Modal band attenuation
        p_m = signal.sosfilt(sos_modal, p_ss)
        a_m = signal.sosfilt(sos_modal, a_ss)
        dL_modal[m] = 10.0 * np.log10(max(np.mean(p_m ** 2), 1e-18) / max(np.mean(a_m ** 2), 1e-18))

        # Broadband 50-1500 Hz attenuation
        p_b = signal.sosfilt(sos_broad, p_ss)
        a_b = signal.sosfilt(sos_broad, a_ss)
        dL_broad[m] = 10.0 * np.log10(max(np.mean(p_b ** 2), 1e-18) / max(np.mean(a_b ** 2), 1e-18))

    return {
        "grid_x": GRID_X,
        "grid_y": GRID_Y,
        "delta_L_modal": dL_modal.reshape((NY, NX)),
        "delta_L_broadband": dL_broad.reshape((NY, NX)),
    }


def plot_heatmap(
    delta_L: np.ndarray,
    source_name: str,
    n_bars: int,
    bar_positions: dict,
    title_suffix: str = "Modal Band (80-250 Hz)",
    fname_tag: str = "modal",
    output_dir: str = PLOTS_DIR,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6.8))

    vmax = max(12.0, float(np.ceil(np.max(delta_L) + 1)))
    vmin = min(-4.0, float(np.floor(np.min(delta_L) - 1)))

    extent = [0, ROOM_DIM[0], 0, ROOM_DIM[1]]
    im = ax.imshow(
        delta_L, origin='lower', extent=extent,
        cmap='RdYlGn', vmin=vmin, vmax=vmax,
        aspect='auto', interpolation='bicubic'
    )
    cbar = fig.colorbar(im, ax=ax, label='Noise Attenuation ΔL (dB) [Positive = Quieter]')
    cbar.ax.axhline(0.0, color='black', linewidth=1.2, linestyle='--')

    # Contour lines
    Xm, Ym = np.meshgrid(GRID_X, GRID_Y)
    levels = [lv for lv in [0, 3, 6, 10, 15] if vmin < lv < vmax]
    if levels:
        cs = ax.contour(Xm, Ym, delta_L, levels=levels, colors='black', linewidths=0.8, alpha=0.75)
        ax.clabel(cs, inline=True, fontsize=8, fmt='%d dB')

    # Bar markers
    for idx, (bid, bpos) in enumerate(bar_positions.items()):
        ax.plot(bpos[0], bpos[1], 'bs', markersize=10, markeredgecolor='white',
                label='Active Acoustic Bars' if idx == 0 else "")
        ax.annotate(f'B{bid}', (bpos[0], bpos[1]), textcoords='offset points',
                    xytext=(5, 5), fontsize=8, fontweight='bold', color='navy',
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', alpha=0.75, ec='none'))

    # Noise inlet
    ax.plot(0.08, 1.75, 'rv', markersize=12, markeredgecolor='black', label='Outdoor Noise Entry (Door/Window)')

    # Named listener zones
    for name in ["center", "corner", "desk", "sofa", "doorway"]:
        px, py = MEAS_POINTS[name][0], MEAS_POINTS[name][1]
        ax.plot(px, py, 'w^', markersize=8, markeredgecolor='black')
        ax.annotate(name.title(), (px, py), textcoords='offset points',
                    xytext=(5, -10), fontsize=8, color='black', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.12', fc='white', alpha=0.65, ec='none'))

    mean_dL = float(np.mean(delta_L))
    cov_3db = float(np.mean(delta_L >= 3.0) * 100.0)
    cov_6db = float(np.mean(delta_L >= 6.0) * 100.0)
    ax.set_title(
        f'V4.0 Spatial Noise Reduction Heat-Map — {source_name.title()} ({n_bars} Bars, {title_suffix})\n'
        f'Mean ΔL = {mean_dL:+.1f} dB | Coverage ≥3 dB: {cov_3db:.0f}% | Coverage ≥6 dB: {cov_6db:.0f}%',
        fontsize=11, fontweight='bold'
    )
    ax.set_xlabel('Room Length X (m) — Window/Door at X = 0 m', fontsize=10)
    ax.set_ylabel('Room Width Y (m)', fontsize=10)
    ax.legend(loc='upper right', fontsize=8.5)
    ax.set_xlim([0, ROOM_DIM[0]])
    ax.set_ylim([0, ROOM_DIM[1]])

    plt.tight_layout()
    fname = os.path.join(output_dir, f"v4_heatmap_{source_name}_{n_bars}bars_{fname_tag}.png")
    plt.savefig(fname, dpi=220)
    plt.close()
    return fname


def save_heatmap_csv(delta_L: np.ndarray, source_name: str, n_bars: int, tag: str = "modal") -> str:
    os.makedirs(CSV_DIR, exist_ok=True)
    fname = os.path.join(CSV_DIR, f"v4_heatmap_{source_name}_{n_bars}bars_{tag}.csv")
    header = "y_m," + ",".join([f"x={gx:.2f}" for gx in GRID_X])
    rows = [f"{gy:.3f}," + ",".join([f"{delta_L[iy, ix]:.2f}" for ix in range(NX)])
            for iy, gy in enumerate(GRID_Y)]
    with open(fname, 'w', encoding='utf-8') as f:
        f.write(header + "\n" + "\n".join(rows))
    return fname
