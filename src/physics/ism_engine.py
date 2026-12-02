"""
ism_engine.py
Level 2 — Enhanced Image Source Method (ISM) Room Acoustics & Multi-Path Transmission Engine.

Provides:
  - Room-config-driven ShoeBox ISM synthesis (any room from benchmark_10_rooms.yaml)
  - Explicit frac_delay_length control and direct-path delay verification
  - RIR truncation energy & phase-error audit (addressing V4.0 Audit ID 006: 640-tap truncation)
  - Level 1 Analytical Modal vs Level 2 ISM cross-validation in 50-250 Hz
  - Modular building transmission paths (gap slit, glass panel, masonry wall, flanking floor, multi-entry)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyroomacoustics as pra
import scipy.signal as signal

from src.physics.modal_solver import AnalyticalModalSolver, RoomSpec, SPEED_OF_SOUND_DEFAULT

FS_DEFAULT = 48000


class EnhancedISMEngine:
    """Parameterized Level 2 ISM wrapper with truncation & modal cross-validation diagnostics."""

    def __init__(
        self,
        room: RoomSpec,
        fs: int = FS_DEFAULT,
        max_order: int = 12,
        frac_delay_length: int = 17,
        c: float = SPEED_OF_SOUND_DEFAULT,
    ):
        self.room = room
        self.fs = int(fs)
        self.max_order = int(max_order)
        self.frac_delay_length = int(frac_delay_length)
        self.c = float(c)
        pra.constants.set("frac_delay_length", self.frac_delay_length)
        self.absorption, self.sabine_max_order = pra.inverse_sabine(
            room.rt60_s, list(room.dimensions_m)
        )

    def compute_rirs(
        self,
        source_coords: np.ndarray,
        receiver_coords: np.ndarray,
        max_order: int | None = None,
    ) -> list[list[np.ndarray]]:
        """
        Compute RIRs[mic_idx][src_idx] via pyroomacoustics ShoeBox.
        Coordinates must be strictly inside room boundaries.
        """
        pra.constants.set("frac_delay_length", self.frac_delay_length)
        mo = self.max_order if max_order is None else int(max_order)
        srcs = np.atleast_2d(np.asarray(source_coords, dtype=np.float64))
        recs = np.atleast_2d(np.asarray(receiver_coords, dtype=np.float64))

        shoebox = pra.ShoeBox(
            list(self.room.dimensions_m),
            fs=self.fs,
            materials=pra.Material(self.absorption),
            max_order=mo,
        )
        for s in srcs:
            shoebox.add_source(s.tolist())
        shoebox.add_microphone_array(recs.T)
        shoebox.compute_rir()
        return [
            [np.asarray(shoebox.rir[m][s], dtype=np.float64) for s in range(srcs.shape[0])]
            for m in range(recs.shape[0])
        ]

    def verify_direct_path_delay(
        self,
        source_pos: np.ndarray,
        receiver_pos: np.ndarray,
    ) -> dict[str, float]:
        """Verify direct-path arrival delay in ISM RIR matches d/c + frac_delay_length//2."""
        rirs = self.compute_rirs(source_pos, receiver_pos, max_order=0)
        h = rirs[0][0]
        dist_m = float(np.linalg.norm(np.asarray(receiver_pos) - np.asarray(source_pos)))
        expected_phys_samp = (dist_m / self.c) * self.fs
        padding_samp = self.frac_delay_length // 2
        peak_idx = int(np.argmax(np.abs(h)))
        measured_phys_samp = peak_idx - padding_samp
        return {
            "distance_m": round(dist_m, 4),
            "expected_delay_ms": round(expected_phys_samp / self.fs * 1000.0, 4),
            "measured_delay_ms": round(measured_phys_samp / self.fs * 1000.0, 4),
            "delay_error_samples": round(float(measured_phys_samp - expected_phys_samp), 4),
            "frac_delay_padding_samples": int(padding_samp),
        }

    def audit_rir_truncation(
        self,
        source_pos: np.ndarray,
        receiver_pos: np.ndarray,
        tap_lengths: list[int] | None = None,
        band_hz: tuple[float, float] = (80.0, 250.0),
    ) -> dict[str, Any]:
        """
        Quantify truncated tail energy (%) and modal-band magnitude/phase error
        for candidate secondary-path FIR lengths (including V4.0's 640 taps).
        """
        if tap_lengths is None:
            tap_lengths = [640, 1024, 2048, 4096, 8192, 16384]

        rirs = self.compute_rirs(source_pos, receiver_pos, max_order=min(self.max_order, 15))
        h_full = rirs[0][0]
        total_energy = float(np.sum(h_full ** 2))
        nfft = int(2 ** np.ceil(np.log2(max(len(h_full), max(tap_lengths), 16384))))
        freqs = np.fft.rfftfreq(nfft, d=1.0 / self.fs)
        mask = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
        H_full = np.fft.rfft(h_full, n=nfft)[mask]

        results: dict[str, Any] = {
            "full_rir_samples": int(len(h_full)),
            "full_rir_ms": round(len(h_full) / self.fs * 1000.0, 2),
            "ism_max_order": int(min(self.max_order, 15)),
            "truncations": {},
        }

        for L in tap_lengths:
            h_tr = h_full[: min(L, len(h_full))]
            kept_energy = float(np.sum(h_tr ** 2))
            lost_frac = max(0.0, 1.0 - kept_energy / max(total_energy, 1e-24))
            H_tr = np.fft.rfft(h_tr, n=nfft)[mask]
            mag_err_db = 20.0 * np.log10(
                np.maximum(np.abs(H_tr), 1e-12) / np.maximum(np.abs(H_full), 1e-12)
            )
            phase_diff_rad = np.angle(H_tr * np.conj(H_full))
            phase_err_deg = np.degrees(np.abs(phase_diff_rad))
            nmse_db = 10.0 * np.log10(
                max(float(np.sum(np.abs(H_full - H_tr) ** 2)), 1e-24)
                / max(float(np.sum(np.abs(H_full) ** 2)), 1e-24)
            )
            results["truncations"][str(L)] = {
                "duration_ms": round(L / self.fs * 1000.0, 2),
                "energy_lost_pct": round(lost_frac * 100.0, 3),
                "modal_nmse_db": round(float(nmse_db), 3),
                "modal_mag_rmse_db": round(float(np.sqrt(np.mean(mag_err_db ** 2))), 3),
                "modal_phase_mean_abs_deg": round(float(np.mean(phase_err_deg)), 2),
                "modal_phase_p95_deg": round(float(np.percentile(phase_err_deg, 95)), 2),
            }
        return results

    def cross_validate_with_modal(
        self,
        source_pos: np.ndarray,
        receiver_pos: np.ndarray,
        band_hz: tuple[float, float] = (50.0, 250.0),
        ism_order: int = 15,
    ) -> dict[str, Any]:
        """
        Compare Level 1 Analytical Modal Solver against Level 2 ISM on the same
        (source, receiver) pair inside [50, 250] Hz.
        """
        rirs = self.compute_rirs(source_pos, receiver_pos, max_order=ism_order)
        h_ism = rirs[0][0]
        nfft = 32768
        freqs_all = np.fft.rfftfreq(nfft, d=1.0 / self.fs)
        mask = (freqs_all >= band_hz[0]) & (freqs_all <= band_hz[1])
        freqs = freqs_all[mask]
        H_ism = np.fft.rfft(h_ism, n=nfft)[mask]

        modal = AnalyticalModalSolver(self.room, f_max_modes_hz=450.0, c=self.c)
        H_mod = modal.transfer_matrix(
            np.atleast_2d(receiver_pos), np.atleast_2d(source_pos), freqs
        )[:, 0, 0]

        # Normalize both log-magnitude curves to zero-mean to compare modal structure
        mag_ism_db = 20.0 * np.log10(np.maximum(np.abs(H_ism), 1e-12))
        mag_mod_db = 20.0 * np.log10(np.maximum(np.abs(H_mod), 1e-12))
        mag_ism_norm = mag_ism_db - np.mean(mag_ism_db)
        mag_mod_norm = mag_mod_db - np.mean(mag_mod_db)
        corr = float(np.corrcoef(mag_ism_norm, mag_mod_norm)[0, 1])

        # Peak frequency comparison for top prominent modal peaks
        peaks_mod, _ = signal.find_peaks(mag_mod_norm, prominence=3.0)
        peaks_ism, _ = signal.find_peaks(mag_ism_norm, prominence=2.5)
        f_peaks_mod = freqs[peaks_mod]
        f_peaks_ism = freqs[peaks_ism]

        peak_errors_hz: list[float] = []
        for fp in f_peaks_mod:
            if len(f_peaks_ism) > 0:
                nearest = float(f_peaks_ism[np.argmin(np.abs(f_peaks_ism - fp))])
                peak_errors_hz.append(abs(nearest - float(fp)))

        return {
            "room_id": self.room.room_id,
            "band_hz": [float(band_hz[0]), float(band_hz[1])],
            "ism_max_order": int(ism_order),
            "n_modal_peaks_detected": int(len(f_peaks_mod)),
            "n_ism_peaks_detected": int(len(f_peaks_ism)),
            "log_mag_pearson_r": round(corr, 4),
            "median_peak_freq_error_hz": round(float(np.median(peak_errors_hz)), 3) if peak_errors_hz else None,
            "max_peak_freq_error_hz": round(float(np.max(peak_errors_hz)), 3) if peak_errors_hz else None,
        }


# ---------------------------------------------------------------------------
# Modular Multi-Path Building Transmission Model (Roadmap Section 04)
# ---------------------------------------------------------------------------

def glass_panel_tl_db(freqs_hz: np.ndarray, thickness_mm: float = 6.0) -> np.ndarray:
    """Single-pane tempered glass mass-law TL + coincidence dip."""
    f = np.maximum(np.asarray(freqs_hz, dtype=np.float64), 10.0)
    surface_mass = 2.5 * thickness_mm  # kg/m^2
    tl_mass = np.clip(20.0 * np.log10(f * surface_mass) - 47.5, 6.0, 50.0)
    f_coin = 12600.0 / thickness_mm
    dip = 6.5 * np.exp(-0.5 * (np.log2(f / f_coin) / 0.45) ** 2)
    return np.clip(tl_mass - dip, 5.0, 50.0)


def door_gap_slit_tl_db(freqs_hz: np.ndarray, gap_mm: float = 2.0, c: float = SPEED_OF_SOUND_DEFAULT) -> np.ndarray:
    """Airborne slit transmission model for door perimeter gap."""
    f = np.maximum(np.asarray(freqs_hz, dtype=np.float64), 10.0)
    gap_m = max(gap_mm, 0.1) * 1e-3
    ka = 2.0 * np.pi * f * gap_m / c
    tau = np.clip(0.35 + 0.65 * np.minimum(1.0, ka * 2.5), 0.1, 1.0)
    if gap_mm <= 0.8:
        tau *= 0.4 + 0.6 / (1.0 + (f / 1500.0) ** 2)
    return np.clip(-10.0 * np.log10(np.maximum(tau, 1e-4)), 0.5, 25.0)


def wall_mass_law_tl_db(freqs_hz: np.ndarray, surface_mass_kg_m2: float = 180.0) -> np.ndarray:
    """Masonry/concrete exterior wall mass-law TL (default ~100 mm brick ~180 kg/m^2)."""
    f = np.maximum(np.asarray(freqs_hz, dtype=np.float64), 10.0)
    return np.clip(20.0 * np.log10(f * surface_mass_kg_m2) - 47.5, 18.0, 65.0)


def compute_multipath_envelope_tl(
    freqs_hz: np.ndarray,
    gap_mm: float = 2.0,
    glass_mm: float = 6.0,
    area_glass_m2: float = 1.6,
    perimeter_gap_m: float = 6.0,
    area_wall_m2: float = 8.0,
    wall_mass_kg_m2: float = 180.0,
    flanking_floor_db: float = 42.0,
) -> dict[str, Any]:
    """
    Separate airborne paths (gap, glass, wall) from structure-borne flanking floor.
    Explicitly tracks the non-airborne flanking power share so downstream stages never
    assume structure-borne noise is trivially cancellable by air loudspeakers.
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    area_gap = perimeter_gap_m * (gap_mm * 1e-3)
    area_tot = area_glass_m2 + area_gap + area_wall_m2

    tl_gap = door_gap_slit_tl_db(f, gap_mm=gap_mm)
    tl_glass = glass_panel_tl_db(f, thickness_mm=glass_mm)
    tl_wall = wall_mass_law_tl_db(f, surface_mass_kg_m2=wall_mass_kg_m2)
    tl_flank = np.full_like(f, flanking_floor_db, dtype=np.float64)

    tau_gap = (10.0 ** (-tl_gap / 10.0)) * (area_gap / area_tot)
    tau_glass = (10.0 ** (-tl_glass / 10.0)) * (area_glass_m2 / area_tot)
    tau_wall = (10.0 ** (-tl_wall / 10.0)) * (area_wall_m2 / area_tot)
    tau_flank = 10.0 ** (-tl_flank / 10.0)

    tau_airborne = tau_gap + tau_glass + tau_wall
    tau_total = np.clip(tau_airborne + tau_flank, 1e-8, 1.0)

    return {
        "freqs_hz": f,
        "tl_gap_db": tl_gap,
        "tl_glass_db": tl_glass,
        "tl_wall_db": tl_wall,
        "tl_flanking_db": tl_flank,
        "tl_composite_db": -10.0 * np.log10(tau_total),
        "airborne_share_ratio": tau_airborne / tau_total,
        "flanking_share_ratio": tau_flank / tau_total,
        "path_weights_rms": {
            "gap": np.sqrt(tau_gap / tau_total),
            "glass": np.sqrt(tau_glass / tau_total),
            "wall": np.sqrt(tau_wall / tau_total),
            "flanking_structure": np.sqrt(tau_flank / tau_total),
        },
    }
