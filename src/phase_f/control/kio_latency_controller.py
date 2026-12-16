"""
kio_latency_controller.py
AAS-Bar V5.0 Phase F (M1/M2) — Causal `K_io` Streaming Controller Harness,
Latency-Decoupled Plant Wrapper, Feedback Neutralization, and Full-Episode [0, N) SI Bounds.

Provenance & Selective Track A Rebinding:
  - Selectively ports `evaluate_full_episode_si_bounds` from Track A M6
    (commit 1d4dc78f0d2e2db5e17b491226f713f634421830),
    rebound strictly to `src.phase_f.integrity.splits_f` and
    `src.phase_f.integrity.reporting_schema` (with zero legacy split-guard or M6-gate imports).
  - Explicitly decouples `block_size_samples` (`K_io in {1, 2, 4, 8, 16}`),
    `io_delay_samples`, and `electrical_delay_us` (`200-600 us`) to close `BUG-057`.
  - Supports matched `A / B / C` active-only evaluation, causal feedback neutralization
    `F_ref`, sensor dropout handling, causal clock offset / PPM drift, and physically
    consistent extra disturbance components (zero `BUG-058` i.i.d. spatial mixing).
  - Zero hardcoded Windows drive/user path literals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import heapq
import os
import time
import tracemalloc
from typing import Any

import numpy as np
import psutil
import scipy.signal as signal

from src.dsp.actuator_constraints_c2 import ActuatorConstrainedProjectorC2
from src.dsp.adaptive_controllers_c1 import (
    _RealizableSensorFrontend,
)
from src.dsp.causal_wiener_m4 import _causal_linear_convolve_batch, _design_modal_bandpass
from src.dsp.fractional_delay import CausalFractionalDelay
from src.dsp.streaming_plant_c1 import (
    AcousticStreamingPlant,
    EvaluatorC1,
    MeasuredFrame,
    PrivatePlantState,
)
from src.dsp.streaming_scheduler_c2 import FullBandRobustSmallGainProjector
from src.dsp.track_a_closure_d import DualRateAntiWindupBlockRLSD
from src.dsp.virtual_sensing_spe_m5 import RemoteMicrophoneEstimator
from src.phase_f.integrity.reporting_schema import (
    BenchmarkTier,
    StandardResultRow,
    compute_linear_energy_abc_metrics,
)
from src.phase_f.integrity.splits_f import assert_room_ids_allowed
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2

ALLOWED_K_IO_SAMPLES: tuple[int, ...] = (1, 2, 4, 8, 16)
ELECTRICAL_DELAY_RANGE_US: tuple[float, float] = (200.0, 600.0)


@dataclass(frozen=True)
class KioLatencySpec:
    """Explicit separation of `K_io` frame blocking, DMA I/O delay, and electrical delay."""

    block_size_samples: int = 1
    io_delay_samples: int | None = None
    electrical_delay_us: float = 300.0
    fs_hz: int = 4000
    fir_len_taps: int = 64
    strict_kio_set: bool = False

    def __post_init__(self) -> None:
        if self.block_size_samples < 1:
            raise ValueError(f"block_size_samples must be >= 1, got {self.block_size_samples}")
        if self.strict_kio_set and self.block_size_samples not in ALLOWED_K_IO_SAMPLES:
            raise ValueError(
                f"block_size_samples={self.block_size_samples} not in {ALLOWED_K_IO_SAMPLES}"
            )
        if self.io_delay_samples is not None and self.io_delay_samples < 0:
            raise ValueError(f"io_delay_samples must be >= 0, got {self.io_delay_samples}")
        if self.electrical_delay_us < 0.0:
            raise ValueError(f"electrical_delay_us must be >= 0, got {self.electrical_delay_us}")
        if self.fs_hz < 100:
            raise ValueError(f"fs_hz must be >= 100, got {self.fs_hz}")

    @property
    def effective_io_delay_samples(self) -> int:
        return int(self.block_size_samples if self.io_delay_samples is None else self.io_delay_samples)

    @property
    def frame_buffer_delay_us(self) -> float:
        return 1e6 * float(self.block_size_samples) / float(self.fs_hz)

    @property
    def io_delay_us(self) -> float:
        return 1e6 * float(self.effective_io_delay_samples) / float(self.fs_hz)

    @property
    def total_electronic_delay_us(self) -> float:
        return float(self.electrical_delay_us) + self.io_delay_us

    @property
    def total_electronic_delay_ms(self) -> float:
        return self.total_electronic_delay_us / 1000.0


def compute_kio_latency_budget(
    spec: KioLatencySpec,
    speaker_group_delay_100hz_ms: float = 0.0,
    update_stride_samples: int = 128,
    measured_fg_p99_us: float = 0.0,
) -> dict[str, Any]:
    """
    Decompose physical, electronic, and block-I/O latency components without double-counting
    (closing BUG-057 confounding between `K_io`, `io_delay_samples`, and `electrical_delay_us`).
    """
    io_delay_s = spec.effective_io_delay_samples
    spk_gd_us = 1000.0 * float(speaker_group_delay_100hz_ms)
    total_elec_us = spec.total_electronic_delay_us
    total_electromech_us = total_elec_us + spk_gd_us
    return {
        "fs_hz": int(spec.fs_hz),
        "block_size_samples": int(spec.block_size_samples),
        "io_delay_samples": int(io_delay_s),
        "fir_len_taps": int(spec.fir_len_taps),
        "decoupled_block_vs_fir": bool(spec.block_size_samples != spec.fir_len_taps),
        "decoupled_block_vs_io_delay": bool(spec.block_size_samples != io_delay_s),
        "electrical_delay_us": round(float(spec.electrical_delay_us), 3),
        "frame_buffer_delay_us": round(spec.frame_buffer_delay_us, 3),
        "io_delay_us": round(spec.io_delay_us, 3),
        "total_electronic_delay_us": round(total_elec_us, 3),
        "total_electronic_delay_ms": round(total_elec_us / 1000.0, 4),
        "speaker_group_delay_100hz_us": round(spk_gd_us, 3),
        "total_electromech_delay_ms": round(total_electromech_us / 1000.0, 4),
        "fg_deadline_us": round(spec.frame_buffer_delay_us, 2),
        "measured_fg_p99_us": round(float(measured_fg_p99_us), 3),
        "bg_update_period_ms": round(1000.0 * float(update_stride_samples) / float(spec.fs_hz), 3),
        "bg_adds_fg_latency": False,
    }


def evaluate_full_episode_si_bounds(
    priv_state: PrivatePlantState,
    speaker: SpeakerDigitalTwinV2,
    power_window_s: float = 0.25,
    si_tolerance: float = 1.0,
) -> dict[str, Any]:
    """
    Evaluate strict physical SI bounds across the ENTIRE episode [0, N) (`eval_start_sample=0`),
    with ZERO [0, t_eval) startup-transient exclusion and ZERO 1.025x slack (unless explicitly
    overridden via `si_tolerance`).

    Selectively ported from Track A M6 gates (`evaluate_full_episode_si_bounds`).
    Checks:
      - |u_volts_applied| <= Vmax * si_tolerance
      - |x_cone_m| <= Xmax * si_tolerance
      - mean(v * i) over [0, N) <= Pmax * si_tolerance
      - max rolling `power_window_s` mean(v * i) over [0, N) <= Pmax * si_tolerance
      - steady_window mean(v * i) <= Pmax * si_tolerance (if steady_window present)
    """
    u = np.asarray(priv_state.u_volts_applied, dtype=np.float64)
    i = np.asarray(priv_state.i_coil_a, dtype=np.float64)
    x = np.asarray(priv_state.x_cone_m, dtype=np.float64)
    fs_hz = int(priv_state.fs_hz)
    n_run = max(int(priv_state.n_samples_run), 1)
    B = u.shape[0]
    tol = float(si_tolerance)

    vmax_lim = float(speaker.d.Vmax_v) * tol
    xmax_lim_mm = float(speaker.d.Xmax_m) * 1000.0 * tol
    pmax_lim = float(speaker.d.Pmax_w) * tol
    win_samples = max(1, int(round(float(power_window_s) * fs_hz)))

    max_v_pk = 0.0
    max_x_pk_mm = 0.0
    max_p_mean = float("-inf")
    max_p_win = float("-inf")

    for b in range(B):
        vb = u[b, :n_run]
        ib = i[b, :n_run]
        xb = x[b, :n_run]
        v_pk = float(np.max(np.abs(vb)))
        x_pk_mm = float(np.max(np.abs(xb))) * 1000.0
        p_inst = vb * ib
        p_mean = float(np.mean(p_inst))
        if p_inst.size >= win_samples:
            cs = np.concatenate([[0.0], np.cumsum(p_inst, dtype=np.float64)])
            p_win_pk = float(np.max((cs[win_samples:] - cs[:-win_samples]) / float(win_samples)))
        else:
            p_win_pk = p_mean

        max_v_pk = max(max_v_pk, v_pk)
        max_x_pk_mm = max(max_x_pk_mm, x_pk_mm)
        max_p_mean = max(max_p_mean, p_mean)
        max_p_win = max(max_p_win, p_win_pk)

    steady_win = priv_state.actuator_telemetry.get("steady_window")
    startup_win = priv_state.actuator_telemetry.get("startup_window")
    steady_p_ok = True
    if isinstance(steady_win, dict) and "max_p_active_w" in steady_win:
        steady_p_ok = bool(float(steady_win["max_p_active_w"]) <= pmax_lim + 1e-6)

    finite_ok = bool(np.all(np.isfinite(u)) and np.all(np.isfinite(i)) and np.all(np.isfinite(x)))
    within_si = bool(
        finite_ok
        and max_v_pk <= vmax_lim + 1e-6
        and max_x_pk_mm <= xmax_lim_mm + 1e-6
        and max_p_mean <= pmax_lim + 1e-6
        and max_p_win <= pmax_lim + 1e-6
        and steady_p_ok
    )

    if not finite_ok:
        si_status = "INVALID_NONFINITE"
    elif within_si:
        si_status = "VERIFIED"
    else:
        si_status = "SI_VIOLATION"

    return {
        "si_eval_start_sample": 0,
        "n_samples_checked": int(n_run),
        "si_tolerance": tol,
        "power_window_s": float(power_window_s),
        "all_finite": finite_ok,
        "max_v_peak_v": round(max_v_pk, 4),
        "max_rail_util_pct": round(100.0 * max_v_pk / max(float(speaker.d.Vmax_v), 1e-12), 2),
        "max_x_peak_mm": round(max_x_pk_mm, 4),
        "max_x_util_pct": round(100.0 * (max_x_pk_mm * 1e-3) / max(float(speaker.d.Xmax_m), 1e-12), 2),
        "max_p_active_w": round(max_p_mean, 4),
        "max_p_window_025s_peak_w": round(max_p_win, 4),
        "startup_window": startup_win,
        "steady_window": steady_win,
        "within_full_episode_si_bounds": within_si,
        "si_feasibility_status": si_status,
    }


class FeedbackNeutralizer:
    """
    Strictly causal multichannel FIR feedback neutralization `F_ref` (`k >= k_min_fb >= 1`):
        x_clean[r, n] = x_ref_meas[r, n] - sum_{b, k=k_min..L_fb-1} F_hat[r, b, k] * u_applied_prev[b, n - k]
    Works identically sample-by-sample (`K=1`) or block-by-block (`K in {1,2,4,8,16}`).
    """

    def __init__(
        self,
        F_hat_eff: np.ndarray,
        k_min_fb: int = 1,
        max_taps: int | None = None,
    ):
        F_arr = np.asarray(F_hat_eff, dtype=np.float64).copy()
        if F_arr.ndim != 3:
            raise ValueError(f"Expected F_hat_eff shape (R, B, L_fb), got {F_arr.shape}")
        if max_taps is not None and max_taps > 0:
            F_arr = F_arr[:, :, : int(max_taps)]
        self.k_min_fb = max(1, int(k_min_fb))
        F_arr[:, :, : self.k_min_fb] = 0.0
        self.F_init = F_arr
        self.R, self.B, self.L_fb = F_arr.shape
        self.reset()

    def reset(self) -> None:
        self.F_hat = self.F_init.copy()
        # History holds past u_applied_prev samples up to lag L_fb - 1
        self._u_hist = np.zeros((self.B, max(self.L_fb, 1)), dtype=np.float64)
        self._F_rev = np.ascontiguousarray(self.F_hat[:, :, ::-1].reshape(self.R, -1), dtype=np.float64)

    def update_f_hat(self, F_new: np.ndarray) -> None:
        F_arr = np.asarray(F_new, dtype=np.float64).copy()
        if F_arr.shape != self.F_init.shape:
            raise ValueError(f"Expected F_new shape {self.F_init.shape}, got {F_arr.shape}")
        F_arr[:, :, : self.k_min_fb] = 0.0
        self.F_hat = F_arr
        self._F_rev = np.ascontiguousarray(self.F_hat[:, :, ::-1].reshape(self.R, -1), dtype=np.float64)

    def neutralize(self, x_ref_meas: np.ndarray, u_applied_prev: np.ndarray) -> np.ndarray:
        """
        Subtract causal feedback contribution from `x_ref_meas` (R, K) using `u_applied_prev` (B, K).
        """
        x_arr = np.asarray(x_ref_meas, dtype=np.float64)
        u_arr = np.asarray(u_applied_prev, dtype=np.float64)
        if x_arr.shape[0] != self.R or u_arr.shape[0] != self.B:
            raise ValueError(
                f"Shape mismatch: x_ref {x_arr.shape}, u_prev {u_arr.shape}, expected R={self.R}, B={self.B}"
            )
        K = x_arr.shape[1]
        if self.L_fb <= self.k_min_fb:
            return x_arr.copy()

        L = self.L_fb
        if K == 1:
            self._u_hist[:, :-1] = self._u_hist[:, 1:]
            self._u_hist[:, -1] = u_arr[:, 0]
            x_fb = (self._F_rev @ self._u_hist.ravel())[:, None]
            return x_arr - x_fb

        u_ext = np.concatenate([self._u_hist, u_arr], axis=1)
        self._u_hist[:] = u_ext[:, -L:]
        x_fb = np.zeros((self.R, K), dtype=np.float64)
        for j in range(K):
            # Window ending at u_arr[:, j] has length L starting at index j + 1
            seg = u_ext[:, j + 1 : j + 1 + L]
            x_fb[:, j] = self._F_rev @ seg.ravel()
        return x_arr - x_fb


class PhaseFWatchdogMonitor:
    """
    Causal runtime safety monitor tracking residual energy amplification, sustained
    clipping (applied and pre-limiter command), NaN/Inf, and reference dropout.
    Continuous EMA updates during cooldown prevent stale pre-trip bias after recovery.
    """

    def __init__(
        self,
        fs_hz: int = 4000,
        div_threshold_db: float = 3.0,
        div_hold_s: float = 0.50,
        cooldown_s: float = 0.75,
        vmax_v: float = 15.5,
        max_clip_ratio: float = 0.10,
        sat_ratio: float = 0.96,
    ):
        self.fs_hz = int(fs_hz)
        self.div_thresh_lin = float(10.0 ** (div_threshold_db / 10.0))
        self.div_hold_samples = int(round(div_hold_s * fs_hz))
        self.cooldown_samples = int(round(cooldown_s * fs_hz))
        self.vmax_v = float(vmax_v)
        self.max_clip_ratio = float(max_clip_ratio)
        self.sat_ratio = float(sat_ratio)
        self.reset()

    def reset(self) -> None:
        self.in_bypass = False
        self._bypass_remaining = 0
        self._div_accum_samples = 0
        self._clip_accum_samples = 0
        self._ema_prim = 1e-12
        self._ema_res = 1e-12
        self._warmup_samples = 0
        self.events: list[dict[str, Any]] = []
        self._active_event: dict[str, Any] | None = None

    def observe(
        self,
        timestamp_s: float,
        block_idx: int,
        n_samples: int,
        d_virt_blk: np.ndarray,
        e_virt_blk: np.ndarray,
        u_blk: np.ndarray,
        x_ref_blk: np.ndarray,
        u_cmd_blk: np.ndarray | None = None,
    ) -> bool:
        self._warmup_samples += n_samples

        if (not np.all(np.isfinite(u_blk))) or (not np.all(np.isfinite(e_virt_blk))):
            self._trigger(timestamp_s, block_idx, "nan_or_inf", 99.0)
            return True

        p_d = float(np.mean(d_virt_blk ** 2))
        p_e = float(np.mean(e_virt_blk ** 2))
        p_x = float(np.mean(x_ref_blk ** 2))

        alpha = min(1.0, n_samples / (0.15 * self.fs_hz))
        if self._warmup_samples <= n_samples:
            self._ema_prim = max(p_d, 1e-18)
            self._ema_res = max(p_e, 1e-18)
        else:
            self._ema_prim = (1.0 - alpha) * self._ema_prim + alpha * p_d
            self._ema_res = (1.0 - alpha) * self._ema_res + alpha * p_e

        if self.in_bypass:
            self._bypass_remaining -= n_samples
            if self._bypass_remaining <= 0:
                self.in_bypass = False
                if self._active_event is not None:
                    self._active_event["recovery_time_s"] = round(
                        timestamp_s - self._active_event["timestamp_s"], 4
                    )
                    self._active_event["recovered"] = True
                    self._active_event = None
                self._div_accum_samples = 0
                self._clip_accum_samples = 0
                self._ema_prim = max(p_d, 1e-18)
                self._ema_res = max(p_e, 1e-18)
            return self.in_bypass

        if p_x < 1e-16 and p_d > 1e-10 and self._warmup_samples > int(0.5 * self.fs_hz):
            self._trigger(timestamp_s, block_idx, "reference_dropout", 0.0)
            return True

        if self._warmup_samples > int(1.0 * self.fs_hz):
            ratio = self._ema_res / max(self._ema_prim, 1e-18)
            if ratio > self.div_thresh_lin:
                self._div_accum_samples += n_samples
                if self._div_accum_samples >= self.div_hold_samples:
                    ratio_db = float(10.0 * np.log10(max(ratio, 1e-12)))
                    self._trigger(timestamp_s, block_idx, "sustained_divergence", ratio_db)
                    return True
            else:
                self._div_accum_samples = max(0, self._div_accum_samples - n_samples)

            sat_mask = np.abs(u_blk) >= (self.sat_ratio * self.vmax_v)
            if u_cmd_blk is not None:
                sat_mask = sat_mask | (np.abs(u_cmd_blk) >= (0.96 * self.vmax_v))
            clip_frac = float(np.mean(sat_mask))
            if clip_frac > self.max_clip_ratio:
                self._clip_accum_samples += n_samples
                if self._clip_accum_samples >= self.div_hold_samples:
                    ratio_db = float(10.0 * np.log10(max(ratio, 1e-12)))
                    self._trigger(timestamp_s, block_idx, "sustained_saturation", ratio_db)
                    return True
            else:
                self._clip_accum_samples = max(0, self._clip_accum_samples - n_samples)

        return False

    def _trigger(self, timestamp_s: float, block_idx: int, reason: str, residual_ratio_db: float) -> None:
        self.in_bypass = True
        self._bypass_remaining = self.cooldown_samples
        ev = {
            "timestamp_s": round(timestamp_s, 4),
            "block_idx": int(block_idx),
            "reason": reason,
            "action": "safe_bypass_zero_output_and_reset_weights",
            "residual_ratio_db": round(residual_ratio_db, 3),
            "recovery_time_s": None,
            "recovered": False,
        }
        self.events.append(ev)
        self._active_event = ev


@dataclass(frozen=True)
class SensorDropoutSpec:
    """Scheduled sensor dropout fault specification (injected strictly into MeasuredFrame)."""

    mode: str = "none"  # "none" | "ref_burst" | "mon_burst" | "both_burst"
    duration_s: float = 0.0
    start_s: float | None = None
    start_frac: float = 0.38

    def __post_init__(self) -> None:
        if self.mode not in ("none", "ref_burst", "mon_burst", "both_burst"):
            raise ValueError(f"Unsupported SensorDropoutSpec mode={self.mode!r}")
        if self.duration_s < 0.0:
            raise ValueError(f"duration_s must be >= 0, got {self.duration_s}")


class PhaseFCausalStreamingPlant(AcousticStreamingPlant):
    """
    Phase F causal streaming closed-loop plant wrapping `AcousticStreamingPlant` without
    mutating frozen Phase E code and WITHOUT `BUG-058` i.i.d. random spatial mixing.

    Supports:
      - Split isolation check (`assert_room_ids_allowed` via `splits_f.py`).
      - Configurable `electrical_delay_us` (200-600 us) & feedback gain `eff_fb_gain`.
      - Causal clock offset (`clock_offset_samples`) & continuous clock-rate drift (`clock_drift_ppm`).
      - Sensor dropout injection (`SensorDropoutSpec`) strictly on public `MeasuredFrame`.
      - Optional physically consistent flanking, interior, and desired disturbance fields
        (propagated via 3D ISM / Helmholtz RIRs, zero leakage into `x_ref`).
      - Optional Baseline A (`p_orig_A_eval`) for exact matched A/B/C separation.
    """

    def __init__(
        self,
        scene_rirs: dict[str, Any],
        mon_rirs: dict[str, np.ndarray],
        speaker: SpeakerDigitalTwinV2,
        source_audio: np.ndarray,
        n_samples: int,
        eval_start_sample: int,
        *,
        room_id: str | None = None,
        electrical_delay_us: float = 300.0,
        eff_fb_gain: float = 0.0063,
        k_min_fb: int = 1,
        ref_snr_db: float = 40.0,
        mon_snr_db: float = 45.0,
        nominal_indoor_spl_db: float = 75.0,
        band_hz: tuple[float, float] = (80.0, 250.0),
        enable_limiter: bool = True,
        soft_knee_ratio: float = 0.85,
        noise_seed: int = 20261214,
        primary_enabled: bool = True,
        clock_offset_samples: float = 0.0,
        clock_drift_ppm: float = 0.0,
        clock_drift_sign: int = -1,
        dropout_spec: SensorDropoutSpec | None = None,
        source_move_deg: float = 0.0,
        extra_disturbances: dict[str, np.ndarray] | None = None,
        p_orig_A_eval: np.ndarray | None = None,
    ):
        if room_id is not None:
            assert_room_ids_allowed([room_id])
        self.room_id = room_id or "UNSPECIFIED"
        self.electrical_delay_us = float(electrical_delay_us)
        self.eff_fb_gain = float(eff_fb_gain)
        self.clock_offset_samples = float(clock_offset_samples)
        self.clock_drift_ppm = float(clock_drift_ppm)
        self.clock_drift_sign = -1 if int(clock_drift_sign) <= 0 else 1
        self.dropout_spec = dropout_spec or SensorDropoutSpec()

        super().__init__(
            scene_rirs=scene_rirs,
            mon_rirs=mon_rirs,
            speaker=speaker,
            source_audio=source_audio,
            n_samples=n_samples,
            eval_start_sample=eval_start_sample,
            electrical_delay_us=float(electrical_delay_us),
            eff_fb_gain=float(eff_fb_gain),
            k_min_fb=int(k_min_fb),
            ref_snr_db=ref_snr_db,
            mon_snr_db=mon_snr_db,
            nominal_indoor_spl_db=nominal_indoor_spl_db,
            band_hz=band_hz,
            enable_limiter=enable_limiter,
            soft_knee_ratio=soft_knee_ratio,
            noise_seed=noise_seed,
            primary_enabled=primary_enabled,
        )

        # Save pure external airborne primary fields before adding extra physical components
        self._d_eval_ext_airborne = self._d_eval_prim.copy()
        self._d_virt_ext_airborne = self._d_virt_prim.copy()
        self._d_mon_ext_airborne = self._d_mon_prim.copy()

        rng = np.random.default_rng(int(noise_seed) + 9137)
        N = self.N
        t = np.arange(N, dtype=np.float64) / float(self.fs_hz)

        # Optional smooth source motion amplitude modulation on interior fields
        if abs(float(source_move_deg)) > 0.5:
            mod_depth = min(0.18, 0.008 * abs(float(source_move_deg)))
            env_move = 1.0 + mod_depth * np.sin(2.0 * np.pi * (0.08 * t + rng.uniform(0.0, 1.0)))
            self._d_eval_prim *= env_move[None, :]
            self._d_virt_prim *= env_move[None, :]
            self._d_mon_prim *= env_move[None, :]
            self._d_eval_ext_airborne *= env_move[None, :]

        # Store explicit source-separated disturbance arrays (zero BUG-058 i.i.d. mixing!)
        self._d_flank_eval = np.zeros_like(self._d_eval_prim)
        self._d_interior_eval = np.zeros_like(self._d_eval_prim)
        self._d_desired_eval = np.zeros_like(self._d_eval_prim)
        if extra_disturbances:
            for key_eval, target_eval in (
                ("d_flank_eval", self._d_flank_eval),
                ("d_interior_eval", self._d_interior_eval),
                ("d_desired_eval", self._d_desired_eval),
            ):
                if key_eval in extra_disturbances and extra_disturbances[key_eval] is not None:
                    arr = np.asarray(extra_disturbances[key_eval], dtype=np.float64)[:, :N]
                    target_eval[:] = arr
                    self._d_eval_prim += arr
            for key_virt in ("d_flank_virt", "d_interior_virt", "d_desired_virt"):
                if key_virt in extra_disturbances and extra_disturbances[key_virt] is not None:
                    self._d_virt_prim += np.asarray(extra_disturbances[key_virt], dtype=np.float64)[:, :N]
            for key_mon in ("d_flank_mon", "d_interior_mon", "d_desired_mon"):
                if key_mon in extra_disturbances and extra_disturbances[key_mon] is not None:
                    arr_m = np.asarray(extra_disturbances[key_mon], dtype=np.float64)[:, :N]
                    self._d_mon_prim += arr_m
                    self._d_mon_prim_noisy += arr_m

        # Causal clock offset & PPM drift applied strictly to sensor sampling timing
        need_recompute_ref_noise = False
        if abs(self.clock_offset_samples) > 1e-6:
            delay_us = abs(self.clock_offset_samples) * 1e6 / float(self.fs_hz)
            fd_clk = CausalFractionalDelay(delay_us, fs=self.fs_hz)
            if self.clock_offset_samples > 0.0:
                for r in range(self.R):
                    self._x_ref_prim[r] = fd_clk.apply(self._x_ref_prim[r])
                need_recompute_ref_noise = True
            else:
                # Negative ref offset == causal delay on secondary & monitor plant paths
                imp = np.zeros(64, dtype=np.float64)
                imp[0] = 1.0
                h_clk = fd_clk.apply(imp)[None, None, :]
                self._F_room = np.ascontiguousarray(
                    _causal_linear_convolve_batch(self._F_room, h_clk), dtype=np.float64
                )
                self._F_room[:, :, : self.k_min_fb] = 0.0
                self._S_mon_room = np.ascontiguousarray(
                    _causal_linear_convolve_batch(self._S_mon_room, h_clk), dtype=np.float64
                )
                self._S_virt_room = np.ascontiguousarray(
                    _causal_linear_convolve_batch(self._S_virt_room, h_clk), dtype=np.float64
                )
                self._S_eval_room = np.ascontiguousarray(
                    _causal_linear_convolve_batch(self._S_eval_room, h_clk), dtype=np.float64
                )

        if self.clock_drift_ppm > 1e-3:
            idx_base = np.arange(N, dtype=np.float64)
            rate = 1.0 + float(self.clock_drift_sign) * (self.clock_drift_ppm * 1e-6)
            idx_drift = np.clip(idx_base * rate, 0.0, float(N - 1))
            for r in range(self.R):
                self._x_ref_prim[r] = np.interp(idx_drift, idx_base, self._x_ref_prim[r])
            need_recompute_ref_noise = True

        if need_recompute_ref_noise:
            from src.physics.speaker_twin_v2 import P_REF_PA

            ref_rms = max(
                float(np.sqrt(np.mean(self._x_ref_prim ** 2))),
                P_REF_PA * 10.0 ** (nominal_indoor_spl_db / 20.0),
            )
            rng_n = np.random.default_rng(int(noise_seed) + 771)
            self._x_ref_prim_noisy = np.ascontiguousarray(
                self._x_ref_prim + rng_n.standard_normal(self._x_ref_prim.shape) * (ref_rms * 10.0 ** (-ref_snr_db / 20.0)),
                dtype=np.float64,
            )

        self._p_orig_A_eval: np.ndarray | None = (
            np.asarray(p_orig_A_eval, dtype=np.float64)[:, :N].copy()
            if p_orig_A_eval is not None
            else None
        )

        # Configure sensor dropout sample window
        if self.dropout_spec.mode != "none" and self.dropout_spec.duration_s > 0.0:
            s0_drop = (
                int(round(self.dropout_spec.start_s * self.fs_hz))
                if self.dropout_spec.start_s is not None
                else int(round(self.dropout_spec.start_frac * N))
            )
            self._drop_start = max(0, min(N, s0_drop))
            self._drop_end = min(N, self._drop_start + int(round(self.dropout_spec.duration_s * self.fs_hz)))
        else:
            self._drop_start = -1
            self._drop_end = -1

    def step(self, u_volts_cmd: np.ndarray) -> MeasuredFrame:
        s0 = self._cursor
        frame = super().step(u_volts_cmd)
        s1 = s0 + frame.sample_count
        if self.dropout_spec.mode != "none" and self._drop_start >= 0:
            lo = max(s0, self._drop_start)
            hi = min(s1, self._drop_end)
            if hi > lo:
                x_ref = frame.x_ref_meas.copy()
                p_mon = frame.p_mon_meas.copy()
                a0 = lo - s0
                a1 = hi - s0
                if self.dropout_spec.mode in ("ref_burst", "both_burst"):
                    x_ref[:, a0:a1] = 0.0
                if self.dropout_spec.mode in ("mon_burst", "both_burst"):
                    p_mon[:, a0:a1] = 0.0
                return MeasuredFrame(
                    sample_start=frame.sample_start,
                    sample_count=frame.sample_count,
                    timestamp_s=frame.timestamp_s,
                    fs_hz=frame.fs_hz,
                    x_ref_meas=x_ref,
                    p_mon_meas=p_mon,
                    u_applied_prev=frame.u_applied_prev,
                )
        return frame

    def export_source_components(self) -> dict[str, np.ndarray]:
        """Export separated evaluation-grid source waveforms for Matched A/B/C & F3/F4 auditing."""
        n_run = self._cursor
        return {
            "p_orig_A_eval": (
                self._p_orig_A_eval[:, :n_run].copy()
                if self._p_orig_A_eval is not None
                else self._d_eval_prim[:, :n_run].copy()
            ),
            "p_off_B_eval": self._d_eval_prim[:, :n_run].copy(),
            "d_ext_airborne_eval": self._d_eval_ext_airborne[:, :n_run].copy(),
            "d_flank_eval": self._d_flank_eval[:, :n_run].copy(),
            "d_interior_eval": self._d_interior_eval[:, :n_run].copy(),
            "d_desired_eval": self._d_desired_eval[:, :n_run].copy(),
        }


class PhaseFDualRateBlockRLSBase(DualRateAntiWindupBlockRLSD):
    """
    Phase F dual-rate adaptive streaming controller base class extending frozen
    `DualRateAntiWindupBlockRLSD` with:
      1. Decoupled `block_size_samples` (`K_io`) vs `io_delay_samples` vs `fir_len_taps` (`L_w`),
      2. Explicit `_fg_step_core`, `_after_fg_step`, `fg_step`, `run_bg_job`, `commit_bg_job`
         for both synchronous `step()` and discrete-event `heapq` FG/BG scheduling,
      3. `PhaseFWatchdogMonitor` supporting `u_cmd_blk` and `sat_ratio`,
      4. `io_delay_samples`-aligned `_bg_u_cmd` ring so `K=1 + io_delay=K` matches `K=K`.
    """

    def __init__(
        self,
        *args: Any,
        io_delay_samples: int | None = None,
        robust_v_ratio: float = 0.95,
        **kwargs: Any,
    ):
        self._explicit_io_delay = io_delay_samples
        self._robust_v_ratio_init = float(robust_v_ratio)
        kwargs["robust_v_ratio"] = robust_v_ratio
        super().__init__(*args, **kwargs)
        # Re-apply explicit io_delay decoupling onto frozen frontend
        self.io_delay = self.blk if self._explicit_io_delay is None else int(self._explicit_io_delay)
        self.frontend.io_delay = int(max(self.io_delay, 0))
        self.frontend.reset()
        # Upgrade watchdog to PhaseFWatchdogMonitor (supports u_cmd_blk & sat_ratio)
        vmax_v = float(self.actuator_proj.vmax_v)
        self.watchdog = PhaseFWatchdogMonitor(
            fs_hz=self.fs_hz,
            div_threshold_db=3.0,
            div_hold_s=0.50,
            cooldown_s=0.75,
            vmax_v=vmax_v,
            sat_ratio=min(0.96, 0.935 * (self._robust_v_ratio_init / 0.95)),
        )
        self.reset()

    def reset(self) -> None:
        super().reset()
        n_delay = max(int(getattr(self, "io_delay", self.blk)), 1)
        self._u_cmd_delay_ring = np.zeros((self.B, n_delay), dtype=np.float64)
        self._bg_u_cmd = np.zeros((self.B, self.bg_chunk), dtype=np.float64)
        self._last_u_cmd = np.zeros((self.B, max(self.blk, 1)), dtype=np.float64)
        self._last_block_max_abs_x_m = 0.0
        if hasattr(self, "watchdog"):
            self.watchdog.reset()

    def _fg_step_core(self, frame: MeasuredFrame) -> np.ndarray:
        t0 = time.perf_counter()
        K = frame.sample_count
        self._block_idx += 1
        self._samples_seen += K

        x_fg = np.zeros((self.R, K), dtype=np.float64)
        for r in range(self.R):
            x_fg[r], self._zi_fg_ref[r] = signal.sosfilt(
                self._sos_ref, frame.x_ref_meas[r], zi=self._zi_fg_ref[r]
            )

        if self.L_w > 1:
            x_ext = np.concatenate([np.asarray(self._x_fir_hist, dtype=np.float64), x_fg], axis=1)
            self._x_fir_hist = x_ext[:, -(self.L_w - 1) :].astype(self.dtype)
        else:
            x_ext = x_fg

        if self._in_bypass:
            u_cmd = np.zeros((self.B, K), dtype=np.float64)
        elif K == 1:
            x_rev = x_ext[:, ::-1]
            u_cmd = np.einsum("brk,rk->b", np.asarray(self.W, dtype=np.float64), x_rev)[:, None]
        else:
            u_cmd = np.zeros((self.B, K), dtype=np.float64)
            W_f64 = np.asarray(self.W, dtype=np.float64)
            for k in range(self.L_w):
                start = (self.L_w - 1) - k
                u_cmd += W_f64[:, :, k] @ x_ext[:, start : start + K]

        self._last_u_cmd = u_cmd
        u_next = self.actuator_proj.project_block(u_cmd)
        self._last_block_max_abs_x_m = float(np.max(np.abs(self.actuator_proj._s[:, 1])))
        self.step_times_us.append((time.perf_counter() - t0) * 1e6)
        return u_next

    def _after_fg_step(self, u_applied: np.ndarray) -> None:
        x_util_now = max(
            float(self._last_block_max_abs_x_m),
            float(np.max(np.abs(self.actuator_proj._s[:, 1]))),
        ) / max(float(self.actuator_proj.x_lim), 1e-9)
        if x_util_now > self._chunk_max_x_util:
            self._chunk_max_x_util = x_util_now
        if self.record_trace:
            self.trace_u_app.append(u_applied.copy())
            self.trace_x_util_ema.append(float(self._x_util_ema))

    def fg_step(self, frame: MeasuredFrame) -> np.ndarray:
        """Foreground ISR step ONLY (for discrete-event `heapq` scheduling)."""
        u_next = self._fg_step_core(frame)
        self._after_fg_step(u_next)
        return u_next

    def _compute_bg_candidate(
        self,
        bg_x: np.ndarray,
        bg_p: np.ndarray,
        bg_u_prev: np.ndarray,
        timestamp_s: float,
        W_snapshot: np.ndarray,
        bg_u_cmd: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool, dict[str, Any]]:
        """Core background correlation + CG solve + small-gain projection on a snapshot of W."""
        t_bg = time.perf_counter()
        bg_frame = MeasuredFrame(
            sample_start=max(0, self._samples_seen - self.bg_chunk),
            sample_count=self.bg_chunk,
            timestamp_s=timestamp_s,
            fs_hz=self.fs_hz,
            x_ref_meas=np.asarray(bg_x, dtype=np.float64),
            p_mon_meas=np.asarray(bg_p, dtype=np.float64),
            u_applied_prev=np.asarray(bg_u_prev, dtype=np.float64),
        )
        fe = self.frontend.process_frame(bg_frame)
        x_ref_ctrl = fe["x_ref_ctrl"]
        d_virt_bp = fe["d_virt_bp"]
        e_virt_bp = fe["e_virt_bp"]
        xf_blk = fe["xf_blk"].reshape(self.M_v, self.C, self.bg_chunk)

        in_bypass = self.watchdog.observe(
            timestamp_s=timestamp_s,
            block_idx=self._block_idx,
            n_samples=self.bg_chunk,
            d_virt_blk=d_virt_bp,
            e_virt_blk=e_virt_bp,
            u_blk=np.asarray(bg_u_prev, dtype=np.float64),
            x_ref_blk=x_ref_ctrl,
            u_cmd_blk=None if bg_u_cmd is None else np.asarray(bg_u_cmd, dtype=np.float64),
        )
        if in_bypass:
            self._R_ew.fill(0.0)
            self._r_ew.fill(0.0)
            self._corr_chunks = 0
            self._x_util_ema = 0.0
            self._chunk_max_x_util = 0.0
            self._q_virt[:] = 1.0 / max(self.M_v, 1)
            self.effort_pen = self._base_effort_pen
            self.lam_rel = self._base_lam_rel
            self.bg_update_times_us.append((time.perf_counter() - t_bg) * 1e6)
            return np.zeros_like(W_snapshot, dtype=self.dtype), True, {"updated_weights": True, "in_bypass": True}

        e_off_v = np.mean(d_virt_bp ** 2, axis=1)
        e_res_v = np.mean(e_virt_bp ** 2, axis=1)
        floor_v = max(float(np.median(e_off_v)) * 0.05, 1e-16)
        ratios_v = e_res_v / np.maximum(e_off_v, floor_v)
        n_tail = max(1, int(np.ceil(self.cvar_alpha * self.M_v)))
        tail_idx = np.argsort(ratios_v)[-n_tail:]
        q_inst = np.ones(self.M_v, dtype=np.float64)
        q_inst[tail_idx] += self.cvar_weight * float(self.M_v / n_tail)
        q_inst /= float(np.sum(q_inst))
        self._q_virt = 0.85 * self._q_virt + 0.15 * q_inst

        self._xf_ring[:, :, : self.L_w] = self._xf_ring[:, :, self.L_w :]
        self._xf_ring[:, :, self.L_w :] = xf_blk.astype(self.dtype)
        self._dv_accum[:] = d_virt_bp.astype(self.dtype)

        L = self.L_w
        nfft = self._nfft_rls
        C = self.C
        w_sqrt = np.sqrt(self._q_virt * self.M_v)[:, None, None]
        xf_w = np.asarray(self._xf_ring, dtype=np.float64) * w_sqrt
        dv_w = np.asarray(self._dv_accum, dtype=np.float64) * np.sqrt(self._q_virt * self.M_v)[:, None]

        xf_win_f = np.fft.rfft(xf_w, axis=2)
        xf_cur_pad = np.zeros((self.M_v, C, nfft), dtype=np.float64)
        xf_cur_pad[:, :, L:] = xf_w[:, :, L:]
        xf_cur_f = np.fft.rfft(xf_cur_pad, axis=2)
        d_pad = np.zeros((self.M_v, nfft), dtype=np.float64)
        d_pad[:, L:] = dv_w
        D_f = np.fft.rfft(d_pad, axis=1)

        R_inst = np.fft.irfft(np.einsum("vck,vdk->cdk", xf_win_f.conj(), xf_cur_f), n=nfft, axis=2)[:, :, :L]
        r_inst = np.fft.irfft(np.einsum("vck,vk->ck", xf_win_f.conj(), D_f), n=nfft, axis=1)[:, :L]

        self._corr_chunks += 1
        if self._corr_chunks == 1:
            self._R_ew[:] = R_inst.astype(self.dtype)
            self._r_ew[:] = r_inst.astype(self.dtype)
        else:
            self._R_ew[:] = (self.beta * np.asarray(self._R_ew, dtype=np.float64) + (1.0 - self.beta) * R_inst).astype(self.dtype)
            self._r_ew[:] = (self.beta * np.asarray(self._r_ew, dtype=np.float64) + (1.0 - self.beta) * r_inst).astype(self.dtype)

        chunks_per_upd = max(1, self.update_stride // L)
        updated_weights = False
        W_out = np.asarray(W_snapshot, dtype=self.dtype).copy()
        if self._corr_chunks >= 6 and (self._corr_chunks % chunks_per_upd == 0):
            R_work = np.asarray(self._R_ew, dtype=self.dtype)
            r_work = np.asarray(self._r_ew, dtype=self.dtype)
            R0 = 0.5 * (R_work[:, :, 0] + R_work[:, :, 0].T)
            tr_r0 = max(float(np.trace(R0)) / C, 1e-18)
            reg = (self.lam_rel + self.effort_pen) * tr_r0

            K_emb = np.zeros((C, C, nfft), dtype=np.float64)
            K_emb[:, :, 0] = R0
            K_emb[:, :, 1:L] = R_work[:, :, 1:L]
            K_emb[:, :, L + 1 :] = np.swapaxes(R_work[:, :, L - 1 : 0 : -1], 0, 1)
            K_f = np.fft.rfft(K_emb, axis=2)

            def _matvec(v: np.ndarray) -> np.ndarray:
                vp = np.zeros((C, nfft), dtype=np.float64)
                vp[:, :L] = v
                vf = np.fft.rfft(vp, axis=1)
                return np.fft.irfft(np.einsum("cdk,dk->ck", K_f, vf), n=nfft, axis=1)[:, :L] + reg * v

            W_t = np.asarray(W_snapshot, dtype=np.float64).reshape(C, L).copy()
            b_rhs = -np.asarray(r_work, dtype=np.float64)
            res = b_rhs - _matvec(W_t)
            p_cg = res.copy()
            rs_old = float(np.sum(res * res))
            b_norm_sq = max(float(np.sum(b_rhs * b_rhs)), 1e-24)
            for _ in range(self.cg_iters):
                if rs_old < 1e-24 * b_norm_sq:
                    break
                Ap = _matvec(p_cg)
                pAp = float(np.sum(p_cg * Ap))
                if (not np.isfinite(pAp)) or pAp <= 1e-24:
                    break
                alpha = rs_old / pAp
                W_t = W_t + alpha * p_cg
                res = res - alpha * Ap
                rs_new = float(np.sum(res * res))
                p_cg = res + (rs_new / max(rs_old, 1e-30)) * p_cg
                rs_old = rs_new

            eigs = np.linalg.eigvalsh(np.asarray(R0, dtype=np.float64) + reg * np.eye(C))
            self.cg_cond_trace.append(float(eigs[-1] / max(eigs[0], 1e-24)))

            bg_elapsed_ms = (time.perf_counter() - t_bg) * 1000.0 + float(abs(self._rng.normal(0.0, self.jitter_us / 1000.0)))
            if self.sim_bg_deadline_ms is not None and bg_elapsed_ms > self.sim_bg_deadline_ms:
                self.deadline_events.append({
                    "timestamp_s": round(timestamp_s, 4),
                    "update_idx": self._update_idx + 1,
                    "bg_elapsed_ms": round(bg_elapsed_ms, 3),
                    "deadline_ms": self.sim_bg_deadline_ms,
                    "action": "retain_stale_weights_atomic",
                })
            else:
                self._update_idx += 1
                W_safe, _ = self.projector.project(
                    W_t.reshape(self.B, self.R, L),
                    np.asarray(W_snapshot, dtype=np.float64),
                    timestamp_s,
                    self._update_idx,
                )
                W_out = W_safe.astype(self.dtype)
                updated_weights = True

        self.bg_update_times_us.append((time.perf_counter() - t_bg) * 1e6)
        return W_out, False, {"updated_weights": updated_weights, "in_bypass": False}

    def _run_background_chunk(self, timestamp_s: float) -> None:
        self._x_util_ema = 0.65 * self._x_util_ema + 0.35 * self._chunk_max_x_util
        self._chunk_max_x_util = 0.0

        W_before = self.W.copy()
        thresh = 0.72
        if self.anti_windup_enabled and self._x_util_ema > thresh:
            excess = (self._x_util_ema - thresh) / (1.0 - thresh)
            boost = 1.0 + self.anti_windup_gain * (excess ** 2)
            self.effort_pen = self._base_effort_pen * boost
            self.lam_rel = min(0.08, self._base_lam_rel * (1.0 + 6.0 * excess))
        else:
            self.effort_pen = self._base_effort_pen
            self.lam_rel = self._base_lam_rel

        W_cand, in_bypass, diag = self._compute_bg_candidate(
            self._bg_x_raw,
            self._bg_p_mon,
            self._bg_u_prev,
            timestamp_s,
            W_before,
            bg_u_cmd=self._bg_u_cmd,
        )
        self._in_bypass = bool(in_bypass)
        if self._in_bypass:
            self.W.fill(0.0)
            return

        if diag.get("updated_weights"):
            self.W = W_cand.astype(self.dtype)
        if self.anti_windup_enabled and self._x_util_ema > thresh:
            excess = min(1.5, (self._x_util_ema - thresh) / (1.0 - thresh))
            damp = 1.0 / (1.0 + 3.0 * excess)
            backoff = max(0.82, 1.0 - 0.14 * excess)
            self.W = (backoff * (W_before + damp * (self.W - W_before))).astype(self.dtype)

    def run_bg_job(
        self,
        bg_x: np.ndarray,
        bg_p: np.ndarray,
        bg_u_prev: np.ndarray,
        chunk_max_x_util: float,
        timestamp_s: float,
        W_snapshot: np.ndarray,
        bg_u_cmd: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool, dict[str, Any]]:
        """Execute one asynchronous background RLS/CG job against `W_snapshot`."""
        self._x_util_ema = 0.65 * self._x_util_ema + 0.35 * float(chunk_max_x_util)
        thresh = 0.72
        if self.anti_windup_enabled and self._x_util_ema > thresh:
            excess = (self._x_util_ema - thresh) / (1.0 - thresh)
            boost = 1.0 + self.anti_windup_gain * (excess ** 2)
            self.effort_pen = self._base_effort_pen * boost
            self.lam_rel = min(0.08, self._base_lam_rel * (1.0 + 6.0 * excess))
        else:
            self.effort_pen = self._base_effort_pen
            self.lam_rel = self._base_lam_rel

        W_cand, in_bypass, diag = self._compute_bg_candidate(
            bg_x, bg_p, bg_u_prev, timestamp_s, W_snapshot, bg_u_cmd=bg_u_cmd
        )
        if (not in_bypass) and self.anti_windup_enabled and self._x_util_ema > thresh:
            excess = min(1.5, (self._x_util_ema - thresh) / (1.0 - thresh))
            damp = 1.0 / (1.0 + 3.0 * excess)
            backoff = max(0.82, 1.0 - 0.14 * excess)
            W_cand = (backoff * (W_snapshot + damp * (W_cand - W_snapshot))).astype(self.dtype)
        return W_cand, in_bypass, diag

    def commit_bg_job(
        self,
        W_cand: np.ndarray,
        in_bypass: bool,
        *,
        commit_weights: bool = True,
        updated_weights: bool = True,
    ) -> None:
        self._in_bypass = bool(in_bypass)
        if in_bypass:
            self.W.fill(0.0)
        elif commit_weights and updated_weights:
            self.W = np.asarray(W_cand, dtype=self.dtype).copy()

    def step(self, frame: MeasuredFrame) -> np.ndarray:
        u_next = self._fg_step_core(frame)
        self._after_fg_step(u_next)
        K = frame.sample_count

        # Track delayed pre-limiter command aligned with io_delay_samples
        if self.io_delay > 0:
            u_cmd_cat = np.concatenate([self._u_cmd_delay_ring, self._last_u_cmd[:, :K]], axis=1)
            u_cmd_aligned = u_cmd_cat[:, :K]
            self._u_cmd_delay_ring = u_cmd_cat[:, -self.io_delay :].copy()
        else:
            u_cmd_aligned = self._last_u_cmd[:, :K]

        pos = 0
        while pos < K:
            need = self.bg_chunk - self._bg_fill
            take = min(need, K - pos)
            self._bg_x_raw[:, self._bg_fill : self._bg_fill + take] = frame.x_ref_meas[:, pos : pos + take].astype(self.dtype)
            self._bg_p_mon[:, self._bg_fill : self._bg_fill + take] = frame.p_mon_meas[:, pos : pos + take].astype(self.dtype)
            self._bg_u_prev[:, self._bg_fill : self._bg_fill + take] = frame.u_applied_prev[:, pos : pos + take].astype(self.dtype)
            self._bg_u_cmd[:, self._bg_fill : self._bg_fill + take] = u_cmd_aligned[:, pos : pos + take].astype(self.dtype)
            self._bg_fill += take
            pos += take
            if self._bg_fill == self.bg_chunk:
                self._run_background_chunk(frame.timestamp_s + pos / self.fs_hz)
                self._bg_fill = 0

        return u_next


class KioLatencyControllerWrapper:
    """
    Causal wrapper adapting any `MeasuredFrame -> u_next` controller with explicit:
      - `K_io` (`block_size_samples`) framing / telemetry
      - Optional external `FeedbackNeutralizer` (`F_ref`)
      - Optional reference-dropout safety mute (`hold_zero_on_ref_dropout=True`)
    """

    def __init__(
        self,
        inner_controller: Any,
        *,
        k_io: int = 1,
        feedback_neutralizer: FeedbackNeutralizer | None = None,
        hold_zero_on_ref_dropout: bool = False,
        ref_dropout_rms_thresh: float = 1e-8,
    ):
        self.inner = inner_controller
        self.k_io = int(max(k_io, 1))
        self.feedback_neutralizer = feedback_neutralizer
        self.hold_zero_on_ref_dropout = bool(hold_zero_on_ref_dropout)
        self.ref_dropout_rms_thresh = float(ref_dropout_rms_thresh)
        self.dropout_frames_seen = 0
        self.step_times_us: list[float] = []

    def reset(self) -> None:
        self.inner.reset()
        if self.feedback_neutralizer is not None:
            self.feedback_neutralizer.reset()
        self.dropout_frames_seen = 0
        self.step_times_us.clear()

    def estimate_streaming_ram_bytes(self) -> int:
        if hasattr(self.inner, "estimate_streaming_ram_bytes"):
            return int(self.inner.estimate_streaming_ram_bytes())
        return 0

    def step(self, frame: MeasuredFrame) -> np.ndarray:
        t0 = time.perf_counter()
        x_use = frame.x_ref_meas
        if self.feedback_neutralizer is not None:
            x_use = self.feedback_neutralizer.neutralize(x_use, frame.u_applied_prev)

        ref_rms = float(np.sqrt(np.mean(x_use ** 2)))
        if self.hold_zero_on_ref_dropout and ref_rms < self.ref_dropout_rms_thresh:
            self.dropout_frames_seen += 1
            fr_use = MeasuredFrame(
                sample_start=frame.sample_start,
                sample_count=frame.sample_count,
                timestamp_s=frame.timestamp_s,
                fs_hz=frame.fs_hz,
                x_ref_meas=np.zeros_like(x_use),
                p_mon_meas=frame.p_mon_meas,
                u_applied_prev=frame.u_applied_prev,
            )
            _ = self.inner.step(fr_use)
            u_out = np.zeros((frame.u_applied_prev.shape[0], frame.sample_count), dtype=np.float64)
        else:
            fr_use = (
                MeasuredFrame(
                    sample_start=frame.sample_start,
                    sample_count=frame.sample_count,
                    timestamp_s=frame.timestamp_s,
                    fs_hz=frame.fs_hz,
                    x_ref_meas=x_use,
                    p_mon_meas=frame.p_mon_meas,
                    u_applied_prev=frame.u_applied_prev,
                )
                if self.feedback_neutralizer is not None
                else frame
            )
            u_out = self.inner.step(fr_use)

        self.step_times_us.append((time.perf_counter() - t0) * 1e6)
        return u_out


@dataclass
class KioStreamingEpisodeHarness:
    """
    Canonical Phase F `K_io`-decoupled closed-loop streaming harness & matched A/B/C evaluator.
    Supports both synchronous block streaming (`K_io in {1, 2, 4, 8, 16}`) and optional
    discrete-event `heapq` FG/BG scheduling.
    """

    band_hz: tuple[float, float] = (80.0, 250.0)
    power_window_s: float = 0.25
    si_tolerance: float = 1.0
    near_zero_floor_ratio: float = 1e-10

    def run_episode(
        self,
        plant: AcousticStreamingPlant,
        controller: Any,
        speaker: SpeakerDigitalTwinV2,
        *,
        block_size_samples: int = 1,
        io_delay_samples: int | None = None,
        eval_coords: np.ndarray | None = None,
        room_dims: tuple[float, float, float] | None = None,
        p_orig_A_eval: np.ndarray | None = None,
        q_weights: np.ndarray | None = None,
        oracle_a1_bands_db: dict[str, float] | None = None,
        use_heapq_scheduler: bool = False,
        bg_deadline_ms: float = 16.0,
        fg_budget_us: float | None = None,
        simulate_cpu_load_factor: float = 1.0,
    ) -> dict[str, Any]:
        """Execute closed-loop episode strictly via `MeasuredFrame`, returning matched A/B/C & SI bounds."""
        K = int(max(block_size_samples, 1))
        if hasattr(plant, "room_id") and plant.room_id != "UNSPECIFIED":
            assert_room_ids_allowed([plant.room_id])

        if use_heapq_scheduler and K == 1 and hasattr(controller, "fg_step") and hasattr(controller, "run_bg_job"):
            sched_diag = self._run_heapq_loop(
                plant,
                controller,
                bg_deadline_ms=bg_deadline_ms,
                fg_budget_us=fg_budget_us,
                simulate_cpu_load_factor=simulate_cpu_load_factor,
            )
        else:
            sched_diag = self._run_block_loop(plant, controller, K)

        priv = plant.export_private_state()
        si_bounds = evaluate_full_episode_si_bounds(
            priv, speaker, power_window_s=self.power_window_s, si_tolerance=self.si_tolerance
        )

        ev0 = min(int(plant.eval_start_sample), max(priv.n_samples_run - 1, 0))
        eval_c1 = EvaluatorC1(band_hz=self.band_hz).observe(priv, eval_start_sample=ev0)

        # Matched A / B / C linear-energy multiband evaluation
        pb_full = priv.d_eval_true[:, ev0:]
        pc_full = priv.p_res_eval_true[:, ev0:]
        if p_orig_A_eval is not None:
            pa_full = np.asarray(p_orig_A_eval, dtype=np.float64)[:, ev0 : ev0 + pb_full.shape[1]]
        elif isinstance(plant, PhaseFCausalStreamingPlant) and plant._p_orig_A_eval is not None:
            pa_full = plant._p_orig_A_eval[:, ev0 : ev0 + pb_full.shape[1]]
        else:
            pa_full = pb_full

        M_e = pb_full.shape[0]
        dims = room_dims if room_dims is not None else (4.2, 3.5, 2.8)
        if eval_coords is None or eval_coords.shape[0] != M_e:
            coords = np.column_stack([
                np.linspace(0.5, dims[0] - 0.5, M_e),
                np.full(M_e, 0.5 * dims[1]),
                np.full(M_e, 1.2),
            ])
        else:
            coords = np.asarray(eval_coords, dtype=np.float64)

        abc_metrics = compute_linear_energy_abc_metrics(
            p_orig_A=pa_full,
            p_off_B=pb_full,
            p_on_C=pc_full,
            eval_coords=coords,
            room_dims=dims,
            fs_hz=float(priv.fs_hz),
            q_weights=q_weights,
            near_zero_floor_ratio=self.near_zero_floor_ratio,
            oracle_a1_bands_db=oracle_a1_bands_db,
        )

        elec_us = float(getattr(plant, "electrical_delay_us", 300.0))
        eff_io_delay = (
            int(io_delay_samples)
            if io_delay_samples is not None
            else int(getattr(controller, "io_delay", K))
        )
        lat_spec = KioLatencySpec(
            block_size_samples=K,
            io_delay_samples=eff_io_delay,
            electrical_delay_us=elec_us,
            fs_hz=int(priv.fs_hz),
            fir_len_taps=int(getattr(controller, "L_w", 64)),
        )
        fg_times = getattr(controller, "step_times_us", [])
        fg_p99 = float(np.percentile(fg_times, 99.0)) if fg_times else 0.0
        latency_budget = compute_kio_latency_budget(
            lat_spec,
            speaker_group_delay_100hz_ms=float(plant._actuator.filters.group_delay_100hz_ms),
            update_stride_samples=int(getattr(controller, "update_stride", 128)),
            measured_fg_p99_us=fg_p99,
        )

        return {
            "private_state": priv,
            "si_bounds": si_bounds,
            "eval_c1": eval_c1,
            "abc_metrics": abc_metrics,
            "kio_latency_budget": latency_budget,
            "scheduler_diag": sched_diag,
            "all_outputs_finite": bool(
                si_bounds["all_finite"]
                and np.all(np.isfinite(priv.p_res_eval_true))
                and np.all(np.isfinite(priv.d_eval_true))
            ),
        }

    @staticmethod
    def _run_block_loop(plant: AcousticStreamingPlant, controller: Any, K: int) -> dict[str, Any]:
        plant.reset()
        controller.reset()
        u_next = np.zeros((plant.B, K), dtype=np.float64)
        n_rem = plant.N
        while n_rem > 0:
            step_k = min(K, n_rem)
            frame = plant.step(u_next[:, :step_k])
            u_next = controller.step(frame)
            n_rem -= step_k
        step_times = getattr(controller, "step_times_us", [])
        return {
            "scheduler_type": "synchronous_kio_block",
            "n_samples_run": int(plant.N),
            "block_size_samples": int(K),
            "mean_step_compute_us": round(float(np.mean(step_times)), 3) if step_times else 0.0,
            "p99_step_compute_us": round(float(np.percentile(step_times, 99.0)), 3) if step_times else 0.0,
            "max_step_compute_us": round(float(np.max(step_times)), 3) if step_times else 0.0,
            "streaming_ram_bytes": (
                int(controller.estimate_streaming_ram_bytes())
                if hasattr(controller, "estimate_streaming_ram_bytes")
                else 0
            ),
        }

    @staticmethod
    def _run_heapq_loop(
        plant: AcousticStreamingPlant,
        ctrl: Any,
        *,
        bg_deadline_ms: float = 16.0,
        fg_budget_us: float | None = None,
        simulate_cpu_load_factor: float = 1.0,
    ) -> dict[str, Any]:
        plant.reset()
        ctrl.reset()
        fs_hz = int(plant.fs_hz)
        N = int(plant.N)
        dt_us = 1e6 / float(fs_hz)
        fg_budget = dt_us if fg_budget_us is None else float(fg_budget_us)
        bg_deadline_us = float(bg_deadline_ms) * 1e3
        bg_chunk = int(ctrl.bg_chunk)

        x_ring = np.zeros((plant.R, bg_chunk), dtype=np.float64)
        p_ring = np.zeros((plant.E, bg_chunk), dtype=np.float64)
        u_ring = np.zeros((plant.B, bg_chunk), dtype=np.float64)
        uc_ring = np.zeros((plant.B, bg_chunk), dtype=np.float64)
        ring_pos = 0

        fg_times_us: list[float] = []
        bg_times_ms: list[float] = []
        fg_overruns = 0
        bg_jobs_launched = 0
        bg_commits = 0
        bg_deadline_misses = 0
        stale_weight_steps = 0
        bg_stale_active = False

        u_hold = np.zeros((plant.B, 1), dtype=np.float64)
        u_cmd_hold = np.zeros((plant.B, 1), dtype=np.float64)
        u_next = np.zeros((plant.B, 1), dtype=np.float64)
        u_cmd_next = np.zeros((plant.B, 1), dtype=np.float64)

        ev_seq = 0
        pq: list[tuple[float, int, int, str, Any]] = []
        heapq.heappush(pq, (0.0, 0, ev_seq, "FG_TICK", 0))
        ev_seq += 1

        while pq:
            t_now, _prio, _eid, etype, payload = heapq.heappop(pq)
            if etype == "FG_TICK":
                sample_idx = int(payload)
                if sample_idx >= N:
                    continue
                u_apply = u_next
                u_cmd_applied = u_cmd_next
                frame = plant.step(u_apply)

                t0 = time.perf_counter_ns()
                u_cand = ctrl.fg_step(frame)
                t1 = time.perf_counter_ns()
                fg_us = ((t1 - t0) / 1e3) * float(simulate_cpu_load_factor)
                fg_times_us.append(fg_us)

                if fg_us > fg_budget:
                    fg_overruns += 1
                    u_next = u_hold.copy()
                    u_cmd_next = u_cmd_hold.copy()
                else:
                    u_next = u_cand
                    u_hold = u_cand.copy()
                    u_cmd_next = ctrl._last_u_cmd[:, :1].copy()
                    u_cmd_hold = u_cmd_next.copy()

                if bg_stale_active:
                    stale_weight_steps += 1

                x_ring[:, ring_pos] = frame.x_ref_meas[:, 0]
                p_ring[:, ring_pos] = frame.p_mon_meas[:, 0]
                u_ring[:, ring_pos] = frame.u_applied_prev[:, 0]
                uc_ring[:, ring_pos] = u_cmd_applied[:, 0]
                ring_pos += 1

                if ring_pos >= bg_chunk:
                    ring_pos = 0
                    chunk_x_util = float(ctrl._chunk_max_x_util)
                    ctrl._chunk_max_x_util = 0.0
                    heapq.heappush(
                        pq,
                        (
                            t_now + 1.0,
                            1,
                            ev_seq,
                            "BG_LAUNCH",
                            (
                                x_ring.copy(),
                                p_ring.copy(),
                                u_ring.copy(),
                                uc_ring.copy(),
                                chunk_x_util,
                                (sample_idx + 1) / float(fs_hz),
                                t_now + bg_deadline_us,
                            ),
                        ),
                    )
                    ev_seq += 1

                if sample_idx + 1 < N:
                    heapq.heappush(pq, ((sample_idx + 1) * dt_us, 0, ev_seq, "FG_TICK", sample_idx + 1))
                    ev_seq += 1

            elif etype == "BG_LAUNCH":
                bx, bp, bu, buc, cxu, ts_s, t_deadline = payload
                bg_jobs_launched += 1
                tb0 = time.perf_counter_ns()
                W_cand, in_bypass, diag = ctrl.run_bg_job(
                    bx, bp, bu, cxu, ts_s, ctrl.W.copy(), bg_u_cmd=buc
                )
                tb1 = time.perf_counter_ns()
                bg_us = ((tb1 - tb0) / 1e3) * float(simulate_cpu_load_factor)
                bg_times_ms.append(bg_us / 1e3)
                heapq.heappush(
                    pq,
                    (t_now + bg_us, 2, ev_seq, "BG_COMPLETE", (W_cand, in_bypass, diag, t_deadline)),
                )
                ev_seq += 1

            elif etype == "BG_COMPLETE":
                W_cand, in_bypass, diag, t_deadline = payload
                if t_now <= t_deadline:
                    ctrl.commit_bg_job(
                        W_cand,
                        in_bypass,
                        commit_weights=True,
                        updated_weights=bool(diag.get("updated_weights", False)),
                    )
                    if diag.get("updated_weights") or in_bypass:
                        bg_commits += 1
                    bg_stale_active = False
                else:
                    ctrl.commit_bg_job(W_cand, in_bypass, commit_weights=False, updated_weights=False)
                    bg_deadline_misses += 1
                    bg_stale_active = True

        fg_arr = np.asarray(fg_times_us, dtype=np.float64) if fg_times_us else np.zeros(1)
        bg_arr = np.asarray(bg_times_ms, dtype=np.float64) if bg_times_ms else np.zeros(1)
        return {
            "scheduler_type": "phase_f_discrete_event_heapq",
            "n_samples_run": N,
            "block_size_samples": 1,
            "fg_budget_us": round(fg_budget, 2),
            "mean_step_compute_us": round(float(np.mean(fg_arr)), 3),
            "p99_step_compute_us": round(float(np.percentile(fg_arr, 99.0)), 3),
            "max_step_compute_us": round(float(np.max(fg_arr)), 3),
            "fg_overruns": int(fg_overruns),
            "bg_deadline_ms": float(bg_deadline_ms),
            "bg_jobs_launched": int(bg_jobs_launched),
            "bg_commits": int(bg_commits),
            "bg_deadline_misses": int(bg_deadline_misses),
            "stale_weight_steps": int(stale_weight_steps),
            "bg_mean_ms": round(float(np.mean(bg_arr)), 3),
            "bg_p99_ms": round(float(np.percentile(bg_arr, 99.0)), 3),
            "streaming_ram_bytes": (
                int(ctrl.estimate_streaming_ram_bytes()) if hasattr(ctrl, "estimate_streaming_ram_bytes") else 0
            ),
        }


def run_matched_abc_kio_episode(
    plant: AcousticStreamingPlant,
    controller: Any,
    speaker: SpeakerDigitalTwinV2,
    *,
    block_size_samples: int = 1,
    io_delay_samples: int | None = None,
    band_hz: tuple[float, float] = (80.0, 250.0),
    eval_coords: np.ndarray | None = None,
    room_dims: tuple[float, float, float] | None = None,
    p_orig_A_eval: np.ndarray | None = None,
    q_weights: np.ndarray | None = None,
    oracle_a1_bands_db: dict[str, float] | None = None,
    use_heapq_scheduler: bool = False,
    bg_deadline_ms: float = 16.0,
) -> dict[str, Any]:
    """Convenience functional wrapper around `KioStreamingEpisodeHarness.run_episode`."""
    harness = KioStreamingEpisodeHarness(band_hz=band_hz)
    return harness.run_episode(
        plant=plant,
        controller=controller,
        speaker=speaker,
        block_size_samples=block_size_samples,
        io_delay_samples=io_delay_samples,
        eval_coords=eval_coords,
        room_dims=room_dims,
        p_orig_A_eval=p_orig_A_eval,
        q_weights=q_weights,
        oracle_a1_bands_db=oracle_a1_bands_db,
        use_heapq_scheduler=use_heapq_scheduler,
        bg_deadline_ms=bg_deadline_ms,
    )
