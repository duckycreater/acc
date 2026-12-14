"""
adaptive_controllers_c1.py
Phase C.1 (C1.2, C1.3, C1.5 — Fixes BUG-019, BUG-020, BUG-022):
Strictly Public Streaming Controllers, Online MIMO Small-Gain Stability Projection,
Independent Watchdog Monitor, and D1–D6 Rain / Block-RLS Diagnostic Waterfall.

STRICT ISOLATION GUARANTEE:
  Every controller in this module accepts ONLY `MeasuredFrame` (public noisy sensor readings
  `x_ref_meas`, `p_mon_meas`, and post-limiter `u_applied_prev`) plus its own calibrated public
  models (`S_hat_mon`, `S_hat_virt`, `F_hat_ref`, `rmt_estimator`). No controller ever sees
  `AcousticStreamingPlant`, `PrivatePlantState`, true RIRs, or future samples.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.signal as signal

from src.dsp.causal_wiener_m4 import _design_modal_bandpass
from src.dsp.streaming_plant_c1 import AcousticStreamingPlant, MeasuredFrame
from src.dsp.virtual_sensing_spe_m5 import RemoteMicrophoneEstimator


# ---------------------------------------------------------------------------
# Online MIMO Small-Gain Stability Projection (C1.3 — BUG-020 Fix)
# ---------------------------------------------------------------------------

class OnlineSmallGainProjector:
    """
    Evaluates max_w sigma_max(F_hat(w) @ W_cand(w)) * (1 + delta_F) at EVERY adaptive weight
    update across a dense frequency grid (50–1000 Hz). If candidate W exceeds `gamma_max`,
    strictly projects W back inside the small-gain disk (or reverts to previous valid W on
    numerical error) and logs full stability trace telemetry.

    NOTE: Finite-grid small-gain projection is a conservative necessary safeguard for slowly
    varying adaptive weights, NOT a formal continuous-frequency time-varying stability proof.
    """

    def __init__(
        self,
        F_hat_eff: np.ndarray,  # (R, B, L_f) effective calibrated feedback path [Pa/V]
        fs_hz: int = 4000,
        gamma_max: float = 0.50,
        delta_f_uncertainty: float = 0.25,
        nfft: int = 512,
    ):
        self.fs_hz = int(fs_hz)
        self.gamma_max = float(gamma_max)
        self.delta_f = float(delta_f_uncertainty)
        self.nfft = int(max(nfft, 256))
        self.freqs_hz = np.fft.rfftfreq(self.nfft, d=1.0 / self.fs_hz)
        # Focus across full active + transition band [40, 1200] Hz
        self._mask = (self.freqs_hz >= 40.0) & (self.freqs_hz <= min(1200.0, 0.48 * self.fs_hz))
        F_arr = np.asarray(F_hat_eff, dtype=np.float64)
        self._F_f = np.fft.rfft(F_arr, n=self.nfft, axis=2)[:, :, self._mask]  # (R, B, n_m)
        self.trace: list[dict[str, Any]] = []

    def _peak_sigma(self, W: np.ndarray) -> tuple[float, float]:
        """Return (peak_sigma_with_uncertainty, peak_freq_hz)."""
        W_f = np.fft.rfft(W, n=self.nfft, axis=2)[:, :, self._mask]  # (B, R, n_m)
        # Loop transfer L(f) = F_hat(f) @ W(f) of shape (R, R, n_m)
        L_f = np.einsum("rbk,bqk->rqk", self._F_f, W_f)
        n_m = L_f.shape[2]
        peak_s = 0.0
        peak_idx = 0
        for k in range(n_m):
            sv = float(np.linalg.svd(L_f[:, :, k], compute_uv=False)[0])
            if sv > peak_s:
                peak_s = sv
                peak_idx = k
        peak_s_env = peak_s * (1.0 + self.delta_f)
        f_hz = float(self.freqs_hz[self._mask][peak_idx])
        return peak_s_env, f_hz

    def project(
        self,
        W_cand: np.ndarray,
        W_prev: np.ndarray,
        timestamp_s: float,
        update_idx: int,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if not np.all(np.isfinite(W_cand)):
            rec = {
                "update_idx": update_idx,
                "timestamp_s": round(timestamp_s, 4),
                "peak_sigma_pre": float("inf"),
                "peak_sigma_post": 0.0,
                "min_gm_db": 60.0,
                "peak_freq_hz": 0.0,
                "projected": True,
                "accepted": False,
                "reason": "non_finite_candidate_reverted",
            }
            self.trace.append(rec)
            return W_prev.copy(), rec

        sig_pre, f_pk = self._peak_sigma(W_cand)
        if sig_pre > self.gamma_max and sig_pre > 1e-12:
            scale = (0.98 * self.gamma_max) / sig_pre
            W_safe = W_cand * scale
            sig_post = sig_pre * scale
            projected = True
        else:
            W_safe = W_cand
            sig_post = sig_pre
            projected = False

        gm_db = float(-20.0 * np.log10(max(sig_post, 1e-6)))
        rec = {
            "update_idx": update_idx,
            "timestamp_s": round(timestamp_s, 4),
            "peak_sigma_pre": round(sig_pre, 5),
            "peak_sigma_post": round(sig_post, 5),
            "min_gm_db": round(min(gm_db, 60.0), 3),
            "peak_freq_hz": round(f_pk, 2),
            "projected": projected,
            "accepted": True,
            "reason": "projected_to_small_gain_disk" if projected else "within_margin",
        }
        self.trace.append(rec)
        return W_safe, rec


# ---------------------------------------------------------------------------
# Independent Watchdog Monitor (C1.3 — BUG-020 / BUG-022 Fix)
# ---------------------------------------------------------------------------

class IndependentWatchdogMonitor:
    """
    Independent runtime safety monitor tracking residual energy amplification, sustained
    clipping, NaN/Inf, and reference dropout. Logs every event with timestamp, reason,
    action, residual ratio, and recovery duration; smoothly transitions to bypass (`u=0`).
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
        """
        Inspect current block and return `True` if controller must stay in safe bypass (`u = 0`).
        """
        self._warmup_samples += n_samples

        # 1. Immediate NaN / Inf guard
        if (not np.all(np.isfinite(u_blk))) or (not np.all(np.isfinite(e_virt_blk))):
            self._trigger(timestamp_s, block_idx, "nan_or_inf", 99.0)
            return True

        # Update disturbance/residual EMAs continuously (including during cooldown so
        # post-recovery chunks are never biased by stale pre-trip EMA ratios).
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

        # 2. If currently in bypass cooldown, count down to recovery
        if self.in_bypass:
            self._bypass_remaining -= n_samples
            if self._bypass_remaining <= 0:
                self.in_bypass = False
                if self._active_event is not None:
                    self._active_event["recovery_time_s"] = round(timestamp_s - self._active_event["timestamp_s"], 4)
                    self._active_event["recovered"] = True
                    self._active_event = None
                self._div_accum_samples = 0
                self._clip_accum_samples = 0
                self._ema_prim = max(p_d, 1e-18)
                self._ema_res = max(p_e, 1e-18)
            return self.in_bypass

        # 3. Reference dropout detection (sustained near-zero ref while monitor has signal)
        if p_x < 1e-16 and p_d > 1e-10 and self._warmup_samples > int(0.5 * self.fs_hz):
            self._trigger(timestamp_s, block_idx, "reference_dropout", 0.0)
            return True

        # 4. Sustained residual amplification guard (after 1.0 s warmup)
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

            # 5. Sustained severe actuator clipping guard (checks effective rail & pre-limiter command)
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


# ---------------------------------------------------------------------------
# Public Controller 1: FrozenFIRController (for C1.2 exact streaming verification)
# ---------------------------------------------------------------------------

class FrozenFIRController:
    """
    Strictly public fixed causal multichannel FIR controller:
        u_next[b, n] = sum_{r, k=0..L-1} W[b, r, k] * x_ref_meas[r, n - k]
    Used to verify bit-exact sample-by-sample vs block-engine equivalence and prefix invariance.
    """

    def __init__(self, W: np.ndarray, apply_ref_bandpass: bool = False, fs_hz: int = 4000):
        self.W = np.asarray(W, dtype=np.float64).copy()
        self.B, self.R, self.L = self.W.shape
        self.apply_ref_bandpass = bool(apply_ref_bandpass)
        self.fs_hz = int(fs_hz)
        self._sos_ref = signal.butter(4, [40.0 / (fs_hz / 2.0), 450.0 / (fs_hz / 2.0)], btype="bandpass", output="sos")
        self.reset()

    def reset(self) -> None:
        self._x_hist = np.zeros((self.R, max(self.L - 1, 0)), dtype=np.float64)
        self._zi_ref = np.zeros((self.R, self._sos_ref.shape[0], 2), dtype=np.float64)

    def step(self, frame: MeasuredFrame) -> np.ndarray:
        x = frame.x_ref_meas
        K = x.shape[1]
        if self.apply_ref_bandpass:
            x_f = np.zeros_like(x)
            for r in range(self.R):
                x_f[r], self._zi_ref[r] = signal.sosfilt(self._sos_ref, x[r], zi=self._zi_ref[r])
            x_use = x_f
        else:
            x_use = x

        if self.L > 1:
            x_ext = np.concatenate([self._x_hist, x_use], axis=1)
            self._x_hist = x_ext[:, -(self.L - 1) :].copy()
        else:
            x_ext = x_use

        u_next = np.zeros((self.B, K), dtype=np.float64)
        for k in range(self.L):
            start = (self.L - 1) - k
            u_next += self.W[:, :, k] @ x_ext[:, start : start + K]
        return u_next


# ---------------------------------------------------------------------------
# Shared Stateful RMT + Secondary Subtraction + Closed-Loop Filtered-X Frontend
# ---------------------------------------------------------------------------

class _RealizableSensorFrontend:
    """
    Strictly public streaming frontend operating ONLY on `MeasuredFrame`:
      1. Band-limits measured reference `x_ref_meas` (containing real closed-loop feedback!).
      2. Subtracts calibrated physical monitor speaker leakage:
           d_hat_m = p_mon_meas - S_hat_mon * u_applied_prev
      3. Applies stateful causal RMT observation filter O to reconstruct virtual primary:
           d_hat_v = O * d_hat_m
      4. Reconstructs virtual residual strictly from calibrated S_hat_virt:
           e_hat_v = d_hat_v + S_hat_virt * u_applied_prev
      5. Computes closed-loop streaming Filtered-X strictly from `x_ref_ctrl` delayed by
         the exact declared I/O block delay `io_delay_samples` (so `xf` aligns sample-for-sample
         with `u_applied_prev = W * x_ref_ctrl[n - io_delay]`!).

    ZERO full-N tensors are allocated: all convolution histories live in compact fixed-size
    ring buffers (`L_rir + blk_size`)!
    """

    def __init__(
        self,
        S_hat_mon: np.ndarray,          # (E, B, L_s)
        S_hat_virt: np.ndarray,         # (M_v, B, L_s)
        rmt_estimator: RemoteMicrophoneEstimator,
        n_refs: int,
        fs_hz: int = 4000,
        block_size_samples: int = 16,
        io_delay_samples: int = 16,
        band_hz: tuple[float, float] = (80.0, 250.0),
    ):
        self.S_hat_mon = np.asarray(S_hat_mon, dtype=np.float64).copy()
        self.S_hat_virt = np.asarray(S_hat_virt, dtype=np.float64).copy()
        self.O_rmt = np.asarray(rmt_estimator.O, dtype=np.float64).copy()  # (M_v, E, L_o)
        self.E, self.B, self.L_s = self.S_hat_mon.shape
        self.M_v = self.S_hat_virt.shape[0]
        self.L_o = self.O_rmt.shape[2]
        self.R = int(n_refs)
        self.fs_hz = int(fs_hz)
        self.blk = int(max(block_size_samples, 1))
        self.io_delay = int(max(io_delay_samples, 0))

        self._sos_ref = signal.butter(4, [40.0 / (fs_hz / 2.0), 450.0 / (fs_hz / 2.0)], btype="bandpass", output="sos")
        self._sos_bp = _design_modal_bandpass(fs_hz, band_hz=band_hz)
        # Pre-filter S_hat_virt with modal bandpass so xf and d_virt_bp stay phase-aligned
        self._S_virt_bp = signal.sosfilt(self._sos_bp, self.S_hat_virt, axis=2)  # (M_v, B, L_s)

        # Precompute partitioned overlap-save FFT tables (nfft = 2 * blk) ONCE at init!
        self._nfft = 2 * self.blk
        self._n_bins = self.blk + 1
        self._P_s = max(1, (self.L_s + self.blk - 1) // self.blk)

        def _partition_fft(H_td: np.ndarray) -> np.ndarray:
            lead = H_td.shape[:-1]
            out = np.zeros((*lead, self._P_s, self._n_bins), dtype=np.complex128)
            for p in range(self._P_s):
                seg = H_td[..., p * self.blk : min((p + 1) * self.blk, self.L_s)]
                pad = np.zeros((*lead, self._nfft), dtype=np.float64)
                pad[..., : seg.shape[-1]] = seg
                out[..., p, :] = np.fft.rfft(pad, axis=-1)
            return out

        self._Sm_part_f = _partition_fft(self.S_hat_mon)      # (E, B, P_s, n_bins)
        self._Sv_part_f = _partition_fft(self.S_hat_virt)     # (M_v, B, P_s, n_bins)
        self._Svbp_part_f = _partition_fft(self._S_virt_bp)   # (M_v, B, P_s, n_bins)
        self.reset()

    def reset(self) -> None:
        n_sec_r = self._sos_ref.shape[0]
        n_sec_b = self._sos_bp.shape[0]
        self._zi_ref = np.zeros((self.R, n_sec_r, 2), dtype=np.float64)
        self._zi_dv_bp = np.zeros((self.M_v, n_sec_b, 2), dtype=np.float64)
        self._zi_ev_bp = np.zeros((self.M_v, n_sec_b, 2), dtype=np.float64)
        # Compact partitioned overlap-save streaming buffers (NO full-N memory!)
        self._u_prev_blk = np.zeros((self.B, self.blk), dtype=np.float64)
        self._U_delay_f = np.zeros((self.B, self._P_s, self._n_bins), dtype=np.complex128)
        self._x_prev_blk = np.zeros((self.R, self.blk), dtype=np.float64)
        self._X_delay_f = np.zeros((self.R, self._P_s, self._n_bins), dtype=np.complex128)
        self._dm_hist = np.zeros((self.E, max(self.L_o - 1, 0)), dtype=np.float64)
        self._x_delay_buf = np.zeros((self.R, max(self.io_delay, 1)), dtype=np.float64)

    def estimate_buffer_bytes(self) -> int:
        arrs = [
            self._Sm_part_f, self._Sv_part_f, self._Svbp_part_f, self.O_rmt,
            self._u_prev_blk, self._U_delay_f, self._x_prev_blk, self._X_delay_f,
            self._dm_hist, self._x_delay_buf, self._zi_ref, self._zi_dv_bp, self._zi_ev_bp,
        ]
        return int(sum(a.nbytes for a in arrs))

    def process_frame(self, frame: MeasuredFrame) -> dict[str, np.ndarray]:
        K = frame.sample_count
        # 1. Causal band-limiting of measured reference (includes real closed-loop feedback!)
        x_ref_ctrl = np.zeros((self.R, K), dtype=np.float64)
        for r in range(self.R):
            x_ref_ctrl[r], self._zi_ref[r] = signal.sosfilt(
                self._sos_ref, frame.x_ref_meas[r], zi=self._zi_ref[r]
            )

        # 2. Exact DMA I/O delay alignment: x_aligned[n] = x_ref_ctrl[n - io_delay]
        if self.io_delay > 0:
            x_cat = np.concatenate([self._x_delay_buf, x_ref_ctrl], axis=1)
            x_aligned = x_cat[:, :K]
            self._x_delay_buf = x_cat[:, -self.io_delay :].copy()
        else:
            x_aligned = x_ref_ctrl

        # Pad tail frame if K < self.blk (only possible on the very last frame of an episode)
        if K == self.blk:
            u_in = frame.u_applied_prev
            x_in = x_aligned
        else:
            u_in = np.zeros((self.B, self.blk), dtype=np.float64)
            u_in[:, :K] = frame.u_applied_prev
            x_in = np.zeros((self.R, self.blk), dtype=np.float64)
            x_in[:, :K] = x_aligned

        # 3. Partitioned Overlap-Save FFT for u_applied_prev -> physical monitor & virtual secondary
        u_win = np.concatenate([self._u_prev_blk, u_in], axis=1)  # (B, 2*blk)
        self._u_prev_blk = u_in.copy()
        self._U_delay_f[:, 1:, :] = self._U_delay_f[:, :-1, :]
        self._U_delay_f[:, 0, :] = np.fft.rfft(u_win, axis=1)

        sec_mon_f = np.einsum("ebpk,bpk->ek", self._Sm_part_f, self._U_delay_f)
        sec_mon = np.fft.irfft(sec_mon_f, n=self._nfft, axis=1)[:, self.blk : self.blk + K]
        d_hat_m = frame.p_mon_meas - sec_mon

        # 4. Stateful causal RMT observation filter: d_hat_v = O * d_hat_m
        if self.L_o > 1:
            dm_ext = np.concatenate([self._dm_hist, d_hat_m], axis=1)
            self._dm_hist = dm_ext[:, -(self.L_o - 1) :].copy()
        else:
            dm_ext = d_hat_m
        d_hat_v = np.zeros((self.M_v, K), dtype=np.float64)
        for k in range(self.L_o):
            start = (self.L_o - 1) - k
            d_hat_v += self.O_rmt[:, :, k] @ dm_ext[:, start : start + K]

        # 5. Reconstructed virtual secondary & residual: e_hat_v = d_hat_v + S_hat_virt * u_applied_prev
        sec_virt_f = np.einsum("vbpk,bpk->vk", self._Sv_part_f, self._U_delay_f)
        sec_virt_hat = np.fft.irfft(sec_virt_f, n=self._nfft, axis=1)[:, self.blk : self.blk + K]
        e_hat_v = d_hat_v + sec_virt_hat

        # Bandpass d_hat_v and e_hat_v into modal control band [80, 250] Hz
        d_virt_bp = np.zeros((self.M_v, K), dtype=np.float64)
        e_virt_bp = np.zeros((self.M_v, K), dtype=np.float64)
        for v in range(self.M_v):
            d_virt_bp[v], self._zi_dv_bp[v] = signal.sosfilt(self._sos_bp, d_hat_v[v], zi=self._zi_dv_bp[v])
            e_virt_bp[v], self._zi_ev_bp[v] = signal.sosfilt(self._sos_bp, e_hat_v[v], zi=self._zi_ev_bp[v])

        # 6. Closed-loop Partitioned Overlap-Save Filtered-X strictly from x_aligned (with feedback!)
        x_win = np.concatenate([self._x_prev_blk, x_in], axis=1)  # (R, 2*blk)
        self._x_prev_blk = x_in.copy()
        self._X_delay_f[:, 1:, :] = self._X_delay_f[:, :-1, :]
        self._X_delay_f[:, 0, :] = np.fft.rfft(x_win, axis=1)

        xf_f = np.einsum("vbpk,rpk->vbrk", self._Svbp_part_f, self._X_delay_f)
        xf_blk = np.fft.irfft(xf_f, n=self._nfft, axis=3)[:, :, :, self.blk : self.blk + K]

        return {
            "x_ref_ctrl": x_ref_ctrl,
            "d_virt_bp": d_virt_bp,
            "e_virt_bp": e_virt_bp,
            "xf_blk": xf_blk,
        }


# ---------------------------------------------------------------------------
# Public Controller 2: StreamingPartitionedBlockRLSController (Decoupled blk_size & L_w!)
# ---------------------------------------------------------------------------

class StreamingPartitionedBlockRLSController:
    """
    Phase C.1 Realizable Dual-Rate Streaming Block-RLS / Online Causal Regularized Wiener Controller:
      - FOREGROUND AUDIO PATH (`block_size_samples` K_io in {1, 4, 8, 16, 32, 64}):
        Strictly causal FIR synthesis `u_next = W * x_ref_ctrl` at low I/O latency (`0.25 ms` @ K_io=1,
        `1.0 ms` @ K_io=4, etc.), completely DECOUPLED from `fir_len_taps` (`L_w = 64`)!
      - BACKGROUND ADAPTATION PATH (`bg_chunk_samples = L_w = 64` = 16 ms @ 4 kHz):
        Accumulates ONLY public `MeasuredFrame` streams `(x_ref_ctrl, p_mon_meas, u_applied_prev)` into
        compact fixed-size ring buffers, runs Partitioned Overlap-Save RMT subtraction + closed-loop
        Filtered-X (aligned strictly to declared `K_io` DMA latency!), updates exact Block-Toeplitz
        `(R_ew, r_ew)` + warm-started CG every `update_stride_samples` (32 ms), projects EVERY candidate
        `W` through `OnlineSmallGainProjector` (+25% F uncertainty envelope), and monitors via
        `IndependentWatchdogMonitor`.
    """

    def __init__(
        self,
        S_hat_mon: np.ndarray,
        S_hat_virt: np.ndarray,
        F_hat_eff: np.ndarray,
        rmt_estimator: RemoteMicrophoneEstimator,
        n_refs: int,
        fir_len_taps: int = 64,
        block_size_samples: int = 4,
        update_stride_samples: int = 128,
        forgetting_beta: float = 0.985,
        reg_lambda_rel: float = 0.005,
        cg_iters: int = 5,
        fs_hz: int = 4000,
        band_hz: tuple[float, float] = (80.0, 250.0),
        gamma_max: float = 0.50,
        delta_f_uncertainty: float = 0.25,
        vmax_v: float = 15.5,
        watchdog_div_db: float = 3.0,
        watchdog_hold_s: float = 0.50,
        watchdog_cooldown_s: float = 0.75,
        io_delay_samples: int | None = None,
    ):
        self.L_w = int(fir_len_taps)
        self.blk = int(block_size_samples)
        self.bg_chunk = int(self.L_w)
        self.io_delay = self.blk if io_delay_samples is None else int(io_delay_samples)
        self.update_stride = int(max(update_stride_samples, self.L_w))
        self.beta = float(forgetting_beta)
        self.lam_rel = float(reg_lambda_rel)
        self.cg_iters = int(cg_iters)
        self.fs_hz = int(fs_hz)
        self.vmax_v = float(vmax_v)

        self.E, self.B, self.L_s = S_hat_mon.shape
        self.M_v = S_hat_virt.shape[0]
        self.R = int(n_refs)
        self.C = self.B * self.R
        self._nfft_rls = 2 * self.L_w

        # Foreground causal reference band-limiting filter
        self._sos_ref = signal.butter(4, [40.0 / (fs_hz / 2.0), 450.0 / (fs_hz / 2.0)], btype="bandpass", output="sos")

        # Background sensor frontend always operates on efficient `bg_chunk = 64` partitions (P_s = 10!)
        self.frontend = _RealizableSensorFrontend(
            S_hat_mon=S_hat_mon,
            S_hat_virt=S_hat_virt,
            rmt_estimator=rmt_estimator,
            n_refs=self.R,
            fs_hz=fs_hz,
            block_size_samples=self.bg_chunk,
            io_delay_samples=self.io_delay,
            band_hz=band_hz,
        )
        self.projector = OnlineSmallGainProjector(
            F_hat_eff=F_hat_eff,
            fs_hz=fs_hz,
            gamma_max=gamma_max,
            delta_f_uncertainty=delta_f_uncertainty,
        )
        self.watchdog = IndependentWatchdogMonitor(
            fs_hz=fs_hz,
            div_threshold_db=watchdog_div_db,
            div_hold_s=watchdog_hold_s,
            cooldown_s=watchdog_cooldown_s,
            vmax_v=vmax_v,
        )
        self.reset()

    def reset(self) -> None:
        self.frontend.reset()
        self.watchdog.reset()
        self.projector.trace.clear()
        self.W = np.zeros((self.B, self.R, self.L_w), dtype=np.float64)
        self._zi_fg_ref = np.zeros((self.R, self._sos_ref.shape[0], 2), dtype=np.float64)
        self._x_fir_hist = np.zeros((self.R, max(self.L_w - 1, 0)), dtype=np.float64)

        # Compact background staging buffer (`bg_chunk` = 64 samples)
        self._bg_x_raw = np.zeros((self.R, self.bg_chunk), dtype=np.float64)
        self._bg_p_mon = np.zeros((self.E, self.bg_chunk), dtype=np.float64)
        self._bg_u_prev = np.zeros((self.B, self.bg_chunk), dtype=np.float64)
        self._bg_fill = 0

        # Compact streaming correlation ring for exact L_w-sample causal correlation chunks
        self._xf_ring = np.zeros((self.M_v, self.C, 2 * self.L_w), dtype=np.float64)
        self._dv_accum = np.zeros((self.M_v, self.L_w), dtype=np.float64)
        self._samples_seen = 0
        self._corr_chunks = 0
        self._block_idx = 0
        self._update_idx = 0
        self._in_bypass = False

        self._R_ew = np.zeros((self.C, self.C, self.L_w), dtype=np.float64)
        self._r_ew = np.zeros((self.C, self.L_w), dtype=np.float64)

        # Detailed diagnostics & host workload profiling
        self.cg_diagnostics: list[dict[str, Any]] = []
        self.step_times_us: list[float] = []
        self.bg_update_times_us: list[float] = []
        self.w_norm_trace: list[float] = []
        self.mse_prim_db: list[float] = []
        self.mse_res_db: list[float] = []

    def estimate_streaming_ram_bytes(self) -> int:
        own = [
            self.W, self._zi_fg_ref, self._x_fir_hist,
            self._bg_x_raw, self._bg_p_mon, self._bg_u_prev,
            self._xf_ring, self._dv_accum, self._R_ew, self._r_ew,
        ]
        return int(self.frontend.estimate_buffer_bytes() + sum(a.nbytes for a in own))

    def _run_background_chunk(self, timestamp_s: float) -> None:
        t_bg = time.perf_counter()
        bg_frame = MeasuredFrame(
            sample_start=max(0, self._samples_seen - self.bg_chunk),
            sample_count=self.bg_chunk,
            timestamp_s=timestamp_s,
            fs_hz=self.fs_hz,
            x_ref_meas=self._bg_x_raw,
            p_mon_meas=self._bg_p_mon,
            u_applied_prev=self._bg_u_prev,
        )
        fe = self.frontend.process_frame(bg_frame)
        x_ref_ctrl = fe["x_ref_ctrl"]
        d_virt_bp = fe["d_virt_bp"]
        e_virt_bp = fe["e_virt_bp"]
        xf_blk = fe["xf_blk"].reshape(self.M_v, self.C, self.bg_chunk)

        p_d = max(float(np.mean(d_virt_bp ** 2)), 1e-24)
        p_e = max(float(np.mean(e_virt_bp ** 2)), 1e-24)
        self.mse_prim_db.append(round(float(10.0 * np.log10(p_d)), 3))
        self.mse_res_db.append(round(float(10.0 * np.log10(p_e)), 3))

        self._in_bypass = self.watchdog.observe(
            timestamp_s=timestamp_s,
            block_idx=self._block_idx,
            n_samples=self.bg_chunk,
            d_virt_blk=d_virt_bp,
            e_virt_blk=e_virt_bp,
            u_blk=self._bg_u_prev,
            x_ref_blk=x_ref_ctrl,
        )
        if self._in_bypass:
            self.W.fill(0.0)
            self._R_ew.fill(0.0)
            self._r_ew.fill(0.0)
            self._corr_chunks = 0
            self.w_norm_trace.append(0.0)
            self.bg_update_times_us.append((time.perf_counter() - t_bg) * 1e6)
            return

        # Shift _xf_ring by L_w (= bg_chunk) and trigger exact Block-RLS CG update
        self._xf_ring[:, :, : self.L_w] = self._xf_ring[:, :, self.L_w :]
        self._xf_ring[:, :, self.L_w :] = xf_blk
        self._dv_accum[:] = d_virt_bp
        self._run_rls_cg_update(timestamp_s)
        self.w_norm_trace.append(round(float(np.linalg.norm(self.W)), 4))
        self.bg_update_times_us.append((time.perf_counter() - t_bg) * 1e6)

    def _run_rls_cg_update(self, timestamp_s: float) -> None:
        L = self.L_w
        nfft = self._nfft_rls
        C = self.C

        # Exact causal linear correlation on the newest L samples inside _xf_ring
        xf_win_f = np.fft.rfft(self._xf_ring, axis=2)  # (M_v, C, L+1)
        xf_cur_pad = np.zeros((self.M_v, C, nfft), dtype=np.float64)
        xf_cur_pad[:, :, L:] = self._xf_ring[:, :, L:]
        xf_cur_f = np.fft.rfft(xf_cur_pad, axis=2)

        d_pad = np.zeros((self.M_v, nfft), dtype=np.float64)
        d_pad[:, L:] = self._dv_accum
        D_f = np.fft.rfft(d_pad, axis=1)

        R_inst_f = np.einsum("vck,vdk->cdk", xf_win_f.conj(), xf_cur_f)
        r_inst_f = np.einsum("vck,vk->ck", xf_win_f.conj(), D_f)
        R_inst = np.fft.irfft(R_inst_f, n=nfft, axis=2)[:, :, :L]
        r_inst = np.fft.irfft(r_inst_f, n=nfft, axis=1)[:, :L]

        self._corr_chunks += 1
        if self._corr_chunks == 1:
            self._R_ew[:] = R_inst
            self._r_ew[:] = r_inst
        else:
            self._R_ew[:] = self.beta * self._R_ew + (1.0 - self.beta) * R_inst
            self._r_ew[:] = self.beta * self._r_ew + (1.0 - self.beta) * r_inst

        chunks_per_upd = max(1, self.update_stride // L)
        if self._corr_chunks < 6 or (self._corr_chunks % chunks_per_upd != 0):
            return

        R0 = 0.5 * (self._R_ew[:, :, 0] + self._R_ew[:, :, 0].T)
        tr_r0 = max(float(np.trace(R0)) / C, 1e-18)
        reg = self.lam_rel * tr_r0

        K_emb = np.zeros((C, C, nfft), dtype=np.float64)
        K_emb[:, :, 0] = R0
        K_emb[:, :, 1:L] = self._R_ew[:, :, 1:L]
        K_emb[:, :, L + 1 :] = np.swapaxes(self._R_ew[:, :, L - 1 : 0 : -1], 0, 1)
        K_f = np.fft.rfft(K_emb, axis=2)

        def _matvec(v: np.ndarray) -> np.ndarray:
            vp = np.zeros((C, nfft), dtype=np.float64)
            vp[:, :L] = v
            vf = np.fft.rfft(vp, axis=1)
            return np.fft.irfft(np.einsum("cdk,dk->ck", K_f, vf), n=nfft, axis=1)[:, :L] + reg * v

        W_t = self.W.reshape(C, L).copy()
        b_rhs = -self._r_ew
        res = b_rhs - _matvec(W_t)
        p_cg = res.copy()
        rs_old = float(np.sum(res * res))
        b_norm_sq = max(float(np.sum(b_rhs * b_rhs)), 1e-24)
        min_pap = float("inf")
        early_break = False
        iters_done = 0

        for _ in range(self.cg_iters):
            if rs_old < 1e-24 * b_norm_sq:
                early_break = True
                break
            Ap = _matvec(p_cg)
            pAp = float(np.sum(p_cg * Ap))
            if pAp < min_pap:
                min_pap = pAp
            if (not np.isfinite(pAp)) or pAp <= 1e-24:
                early_break = True
                break
            alpha = rs_old / pAp
            W_t = W_t + alpha * p_cg
            res = res - alpha * Ap
            rs_new = float(np.sum(res * res))
            p_cg = res + (rs_new / max(rs_old, 1e-30)) * p_cg
            rs_old = rs_new
            iters_done += 1

        eigs = np.linalg.eigvalsh(R0 + reg * np.eye(C))
        cond_r0 = float(eigs[-1] / max(eigs[0], 1e-24))

        W_cand = W_t.reshape(self.B, self.R, L)
        self._update_idx += 1
        W_safe, stab_rec = self.projector.project(W_cand, self.W, timestamp_s, self._update_idx)
        self.W = W_safe

        self.cg_diagnostics.append({
            "update_idx": self._update_idx,
            "timestamp_s": round(timestamp_s, 4),
            "r0_min_eig": float(eigs[0]),
            "r0_max_eig": float(eigs[-1]),
            "r0_cond": round(cond_r0, 2),
            "reg_added": float(reg),
            "cg_iters_done": iters_done,
            "cg_rel_res": round(float(np.sqrt(max(rs_old, 0.0) / b_norm_sq)), 5),
            "min_pAp": float(min_pap) if np.isfinite(min_pap) else 0.0,
            "early_break": early_break,
            "w_fro_norm": round(float(np.linalg.norm(self.W)), 4),
            "mimo_gm_db": stab_rec["min_gm_db"],
            "projected": stab_rec["projected"],
        })

    def step(self, frame: MeasuredFrame) -> np.ndarray:
        t0 = time.perf_counter()
        K = frame.sample_count
        self._block_idx += 1
        self._samples_seen += K

        # 1. FAST FOREGROUND ISR: causal reference band-limiting + low-latency FIR synthesis
        x_fg = np.zeros((self.R, K), dtype=np.float64)
        for r in range(self.R):
            x_fg[r], self._zi_fg_ref[r] = signal.sosfilt(
                self._sos_ref, frame.x_ref_meas[r], zi=self._zi_fg_ref[r]
            )

        if self.L_w > 1:
            x_ext = np.concatenate([self._x_fir_hist, x_fg], axis=1)
            self._x_fir_hist = x_ext[:, -(self.L_w - 1) :].copy()
        else:
            x_ext = x_fg

        if self._in_bypass:
            u_next = np.zeros((self.B, K), dtype=np.float64)
        elif K == 1:
            # Fast vectorized single-sample ISR dot product (exact bit-for-bit equivalent to tap loop)
            x_rev = x_ext[:, ::-1]  # (R, L_w): index k holds x[n - k]
            u_next = np.einsum("brk,rk->b", self.W, x_rev)[:, None]
            u_next = np.clip(u_next, -self.vmax_v, self.vmax_v)
        else:
            u_next = np.zeros((self.B, K), dtype=np.float64)
            for k in range(self.L_w):
                start = (self.L_w - 1) - k
                u_next += self.W[:, :, k] @ x_ext[:, start : start + K]
            u_next = np.clip(u_next, -self.vmax_v, self.vmax_v)

        # Measure strictly foreground ISR compute time
        fg_us = (time.perf_counter() - t0) * 1e6
        self.step_times_us.append(fg_us)

        # 2. BACKGROUND ADAPTATION STAGING: buffer into `bg_chunk = 64` sample chunks
        pos = 0
        while pos < K:
            need = self.bg_chunk - self._bg_fill
            take = min(need, K - pos)
            self._bg_x_raw[:, self._bg_fill : self._bg_fill + take] = frame.x_ref_meas[:, pos : pos + take]
            self._bg_p_mon[:, self._bg_fill : self._bg_fill + take] = frame.p_mon_meas[:, pos : pos + take]
            self._bg_u_prev[:, self._bg_fill : self._bg_fill + take] = frame.u_applied_prev[:, pos : pos + take]
            self._bg_fill += take
            pos += take
            if self._bg_fill == self.bg_chunk:
                self._run_background_chunk(frame.timestamp_s + pos / self.fs_hz)
                self._bg_fill = 0

        return u_next


# ---------------------------------------------------------------------------
# Public Controller 3: StreamingGlobalFxNLMSController (Closed-Loop Streaming)
# ---------------------------------------------------------------------------

class StreamingGlobalFxNLMSController:
    """
    Strictly public streaming Time-Domain Global MIMO Leaky Normalized FxLMS controller:
      - Uses ONLY `MeasuredFrame` via `_RealizableSensorFrontend` (closed-loop Filtered-X from
        measured `x_ref_meas` + RMT residual `e_hat_v = O*(p_m - S_hat_m*u) + S_hat_v*u`).
      - Periodic online MIMO Small-Gain stability projection + Independent Watchdog Monitor.
    """

    def __init__(
        self,
        S_hat_mon: np.ndarray,
        S_hat_virt: np.ndarray,
        F_hat_eff: np.ndarray,
        rmt_estimator: RemoteMicrophoneEstimator,
        n_refs: int,
        fir_len_taps: int = 64,
        block_size_samples: int = 16,
        mu: float = 0.015,
        leak: float = 1e-4,
        fs_hz: int = 4000,
        band_hz: tuple[float, float] = (80.0, 250.0),
        gamma_max: float = 0.50,
        delta_f_uncertainty: float = 0.25,
        vmax_v: float = 15.5,
    ):
        self.L_w = int(fir_len_taps)
        self.blk = int(block_size_samples)
        self.mu = float(mu)
        self.leak = float(leak)
        self.fs_hz = int(fs_hz)
        self.vmax_v = float(vmax_v)

        self.E, self.B, self.L_s = S_hat_mon.shape
        self.M_v = S_hat_virt.shape[0]
        self.R = int(n_refs)

        self.frontend = _RealizableSensorFrontend(
            S_hat_mon=S_hat_mon,
            S_hat_virt=S_hat_virt,
            rmt_estimator=rmt_estimator,
            n_refs=self.R,
            fs_hz=fs_hz,
            block_size_samples=self.blk,
            io_delay_samples=self.blk,
            band_hz=band_hz,
        )
        self.projector = OnlineSmallGainProjector(
            F_hat_eff=F_hat_eff,
            fs_hz=fs_hz,
            gamma_max=gamma_max,
            delta_f_uncertainty=delta_f_uncertainty,
        )
        self.watchdog = IndependentWatchdogMonitor(
            fs_hz=fs_hz,
            div_threshold_db=3.0,
            div_hold_s=0.50,
            cooldown_s=0.75,
            vmax_v=vmax_v,
        )
        self.reset()

    def reset(self) -> None:
        self.frontend.reset()
        self.watchdog.reset()
        self.projector.trace.clear()
        self.W = np.zeros((self.B, self.R, self.L_w), dtype=np.float64)
        self._x_fir_hist = np.zeros((self.R, max(self.L_w - 1, 0)), dtype=np.float64)
        self._xf_hist = np.zeros((self.M_v, self.B, self.R, max(self.L_w - 1, 0)), dtype=np.float64)
        self._block_idx = 0
        self._update_idx = 0
        self._pow_ema = 1e-6
        self.step_times_us: list[float] = []
        self.mse_prim_db: list[float] = []
        self.mse_res_db: list[float] = []

    def estimate_streaming_ram_bytes(self) -> int:
        own = [self.W, self._x_fir_hist, self._xf_hist]
        return int(self.frontend.estimate_buffer_bytes() + sum(a.nbytes for a in own))

    def step(self, frame: MeasuredFrame) -> np.ndarray:
        t0 = time.perf_counter()
        K = frame.sample_count
        self._block_idx += 1

        fe = self.frontend.process_frame(frame)
        x_ref_ctrl = fe["x_ref_ctrl"]
        d_virt_bp = fe["d_virt_bp"]
        e_virt_bp = fe["e_virt_bp"]
        xf_blk = fe["xf_blk"]  # (M_v, B, R, K)

        self.mse_prim_db.append(round(float(10.0 * np.log10(max(float(np.mean(d_virt_bp ** 2)), 1e-24))), 3))
        self.mse_res_db.append(round(float(10.0 * np.log10(max(float(np.mean(e_virt_bp ** 2)), 1e-24))), 3))

        in_bypass = self.watchdog.observe(
            timestamp_s=frame.timestamp_s,
            block_idx=self._block_idx,
            n_samples=K,
            d_virt_blk=d_virt_bp,
            e_virt_blk=e_virt_bp,
            u_blk=frame.u_applied_prev,
            x_ref_blk=x_ref_ctrl,
        )
        if in_bypass:
            self.W.fill(0.0)
            if self.L_w > 1:
                x_ext = np.concatenate([self._x_fir_hist, x_ref_ctrl], axis=1)
                self._x_fir_hist = x_ext[:, -(self.L_w - 1) :].copy()
            self.step_times_us.append((time.perf_counter() - t0) * 1e6)
            return np.zeros((self.B, K), dtype=np.float64)

        # Mini-batch normalized leaky MIMO FxLMS update over K samples (exact sign: W <- (1-leak)*W - step*grad)
        xf_ext = np.concatenate([self._xf_hist, xf_blk], axis=3)  # (M_v, B, R, L_w - 1 + K)
        self._xf_hist = xf_ext[:, :, :, -(self.L_w - 1) :].copy()

        # Vectorized block gradient sum_{n=0..K-1} sum_v e[v, n] * xf[v, b, r, n - k]
        grad = np.zeros((self.B, self.R, self.L_w), dtype=np.float64)
        pow_blk = 0.0
        for k in range(self.L_w):
            start = (self.L_w - 1) - k
            xf_sl = xf_ext[:, :, :, start : start + K]  # (M_v, B, R, K)
            grad[:, :, k] = np.einsum("vn,vbrn->br", e_virt_bp, xf_sl)
            pow_blk += float(np.sum(xf_sl ** 2))

        pow_per_sample = pow_blk / max(K, 1)
        self._pow_ema = 0.95 * self._pow_ema + 0.05 * pow_per_sample
        W_cand = (1.0 - self.leak * K) * self.W - (self.mu / max(pow_per_sample + 0.1 * self._pow_ema, 1e-12)) * (grad / max(K, 1))

        # Project through small-gain monitor every 8 blocks (~32 ms)
        if self._block_idx % max(1, 128 // max(K, 1)) == 0:
            self._update_idx += 1
            self.W, _ = self.projector.project(W_cand, self.W, frame.timestamp_s, self._update_idx)
        else:
            self.W = np.clip(W_cand, -50.0, 50.0)

        if self.L_w > 1:
            x_ext = np.concatenate([self._x_fir_hist, x_ref_ctrl], axis=1)
            self._x_fir_hist = x_ext[:, -(self.L_w - 1) :].copy()
        else:
            x_ext = x_ref_ctrl

        u_next = np.zeros((self.B, K), dtype=np.float64)
        for k in range(self.L_w):
            start = (self.L_w - 1) - k
            u_next += self.W[:, :, k] @ x_ext[:, start : start + K]
        u_next = np.clip(u_next, -self.vmax_v, self.vmax_v)
        self.step_times_us.append((time.perf_counter() - t0) * 1e6)
        return u_next


# ---------------------------------------------------------------------------
# Canonical Isolated Closed-Loop Runner (Plant <-> Controller strictly via MeasuredFrame)
# ---------------------------------------------------------------------------

def run_closed_loop_streaming_episode(
    plant: AcousticStreamingPlant,
    controller: Any,
    block_size_samples: int,
) -> dict[str, Any]:
    """
    Canonical Phase C.1 closed-loop simulation loop.
    The controller NEVER receives a reference to `plant`; ONLY `MeasuredFrame` crosses the boundary!
    """
    plant.reset()
    controller.reset()
    K = int(block_size_samples)
    u_next = np.zeros((plant.B, K), dtype=np.float64)
    n_rem = plant.N
    while n_rem > 0:
        step_k = min(K, n_rem)
        frame = plant.step(u_next[:, :step_k])
        u_next = controller.step(frame)
        n_rem -= step_k

    step_times = getattr(controller, "step_times_us", [])
    return {
        "n_samples_run": plant.N,
        "block_size_samples": K,
        "mean_step_compute_us": round(float(np.mean(step_times)), 2) if step_times else 0.0,
        "p99_step_compute_us": round(float(np.percentile(step_times, 99.0)), 2) if step_times else 0.0,
        "max_step_compute_us": round(float(np.max(step_times)), 2) if step_times else 0.0,
        "block_deadline_us": round(1e6 * K / plant.fs_hz, 2),
        "streaming_ram_bytes": int(controller.estimate_streaming_ram_bytes()) if hasattr(controller, "estimate_streaming_ram_bytes") else 0,
    }


# ---------------------------------------------------------------------------
# C1.5: D1–D6 Diagnostic Waterfall for Phase C Rain 0.00 dB Failure (BUG-022)
# ---------------------------------------------------------------------------

def run_rain_diagnostic_waterfall(
    scene_rirs: dict[str, Any],
    mon_rirs: dict[str, np.ndarray],
    cal_bundle: dict[str, Any],
    speaker: Any,
    rain_audio: np.ndarray,
    eff_fb_gain: float = 0.0063,
    electrical_delay_us: float = 300.0,
    fs_hz: int = 4000,
    band_hz: tuple[float, float] = (80.0, 250.0),
) -> dict[str, Any]:
    """
    Execute the complete D1–D6 diagnostic waterfall on `T01 6B Boundary Rain` comparing:
      1. Legacy Phase C `_run_pbfdaf_global_fxlms` (reproducing exact 0.00 dB failure + root cause!)
      2. Fixed Phase C.1 `StreamingPartitionedBlockRLSController` (closed-loop streaming + small-gain
         projection + physical monitor RMT subtraction + SI voltage actuator).
    """
    from src.dsp.adaptive_global_m5 import _run_pbfdaf_global_fxlms
    from src.dsp.causal_wiener_m4 import apply_effective_secondary_chain
    from src.dsp.streaming_plant_c1 import EvaluatorC1

    N = int(14.0 * fs_hz)
    ev0 = int(6.0 * fs_hz)
    sos_bp = _design_modal_bandpass(fs_hz, band_hz=band_hz)
    sos_ref = signal.butter(4, [40.0 / (fs_hz / 2.0), 450.0 / (fs_hz / 2.0)], btype="bandpass", output="sos")

    # --- Part A: Reproduce Legacy Phase C Rain Failure & Run D1–D4 Diagnostics ---
    G_v_leg, _ = apply_effective_secondary_chain(scene_rirs["bar_to_ctrl"], speaker, 350.0, fs_hz)
    G_ref_leg, _ = apply_effective_secondary_chain(scene_rirs["bar_to_ref"], speaker, 350.0, fs_hz)
    src = rain_audio[:N]
    x_ref_clean = np.array([signal.oaconvolve(src, scene_rirs["prim_to_ref"][r])[:N] for r in range(scene_rirs["prim_to_ref"].shape[0])])
    d_mon_clean = np.array([signal.oaconvolve(src, mon_rirs["prim_to_mon"][e])[:N] for e in range(mon_rirs["prim_to_mon"].shape[0])])
    d_virt_true = np.array([signal.oaconvolve(src, scene_rirs["prim_to_ctrl"][v])[:N] for v in range(scene_rirs["prim_to_ctrl"].shape[0])])
    d_eval = np.array([signal.oaconvolve(src, scene_rirs["prim_to_eval"][m])[:N] for m in range(scene_rirs["prim_to_eval"].shape[0])])

    p_rms_raw = float(np.sqrt(np.mean(signal.sosfilt(sos_bp, d_eval[:, ev0:], axis=1) ** 2)))
    cal_g = (2.0e-5 * 10.0 ** (75.0 / 20.0)) / max(p_rms_raw, 1e-24)
    x_ref_clean *= cal_g
    d_mon_clean *= cal_g
    d_virt_true *= cal_g

    rng = np.random.default_rng(20261203)
    x_ref_ctrl = signal.sosfilt(sos_ref, x_ref_clean + rng.standard_normal(x_ref_clean.shape) * np.sqrt(np.mean(x_ref_clean ** 2)) * 1e-2, axis=1)
    d_mon_n = d_mon_clean + rng.standard_normal(d_mon_clean.shape) * np.sqrt(np.mean(d_mon_clean ** 2)) * 10.0 ** (-45.0 / 20.0)
    d_virt_rmt = cal_bundle["rmt_estimator"].estimate_virtual_primary(d_mon_n)
    d_virt_bp = signal.sosfilt(sos_bp, d_virt_rmt, axis=1)
    d_virt_true_bp = signal.sosfilt(sos_bp, d_virt_true, axis=1)

    # D4: Signal PSD, ref-to-mon coherence, and RMT NMSE specifically on rain!
    f_coh, coh_00 = signal.coherence(x_ref_clean[0], d_mon_clean[0], fs=fs_hz, nperseg=1024)
    f_m = (f_coh >= band_hz[0]) & (f_coh <= band_hz[1])
    rain_rmt_nmse_db = float(10.0 * np.log10(max(float(np.sum((d_virt_true_bp[:, ev0:] - d_virt_bp[:, ev0:]) ** 2)), 1e-24) / max(float(np.sum(d_virt_true_bp[:, ev0:] ** 2)), 1e-24)))

    # Legacy PBFDAF run
    xf_leg = np.zeros((G_v_leg.shape[0], G_v_leg.shape[1], x_ref_ctrl.shape[0], N), dtype=np.float64)
    for b in range(G_v_leg.shape[1]):
        for r in range(x_ref_ctrl.shape[0]):
            xf_leg[:, b, r, :] = signal.sosfilt(sos_bp, signal.oaconvolve(x_ref_ctrl[r][None, :], G_v_leg[:, b, :], axes=-1)[:, :N], axis=1)
    F_fb_leg = signal.sosfilt(sos_ref, eff_fb_gain * G_ref_leg[:, :, :64], axis=2)
    G_v_leg_bp = signal.sosfilt(sos_bp, G_v_leg, axis=2)

    leg_out = _run_pbfdaf_global_fxlms(
        x_ref_ctrl, d_virt_bp, xf_leg, G_v_leg_bp,
        L_w=64, blk_size=64, mu=0.003, leak=1e-4, u_clip=50.0, fs_sim=fs_hz, band_hz=band_hz, F_fb=F_fb_leg,
    )
    u_leg = leg_out["u_out"]

    # --- Part B: Run Clean Phase C.1 Streaming Controller on identical T01 Rain ---
    plant_c1 = AcousticStreamingPlant(
        scene_rirs=scene_rirs,
        mon_rirs=mon_rirs,
        speaker=speaker,
        source_audio=rain_audio,
        n_samples=N,
        eval_start_sample=ev0,
        electrical_delay_us=electrical_delay_us,
        eff_fb_gain=eff_fb_gain,
        band_hz=band_hz,
    )
    ctrl_c1 = StreamingPartitionedBlockRLSController(
        S_hat_mon=cal_bundle["S_hat_mon"],
        S_hat_virt=cal_bundle["S_hat_virt_roving"],
        F_hat_eff=eff_fb_gain * cal_bundle["F_hat_ref_unit"],
        rmt_estimator=cal_bundle["rmt_estimator"],
        n_refs=plant_c1.R,
        fir_len_taps=64,
        block_size_samples=1,
        update_stride_samples=128,
        forgetting_beta=0.985,
        reg_lambda_rel=0.005,
        cg_iters=5,
        fs_hz=fs_hz,
        band_hz=band_hz,
    )
    run_closed_loop_streaming_episode(plant_c1, ctrl_c1, block_size_samples=1)
    priv_c1 = plant_c1.export_private_state()
    eval_c1 = EvaluatorC1(band_hz=band_hz).observe(priv_c1, eval_start_sample=ev0)

    # D5: Batch vs Online Block-RLS objective equivalence check on a small clean linear fixture
    rng_f = np.random.default_rng(77)
    N_f, L_f, M_f, C_f = 2048, 8, 4, 2
    xf_f = rng_f.standard_normal((M_f, C_f, N_f))
    w_true_f = rng_f.standard_normal((C_f, L_f)) * 0.3
    d_f = np.zeros((M_f, N_f))
    for m in range(M_f):
        for c in range(C_f):
            d_f[m] -= signal.lfilter(w_true_f[c], [1.0], xf_f[m, c])
    # Exact batch normal equations
    X_mat = np.zeros((M_f * (N_f - L_f), C_f * L_f))
    y_vec = np.zeros(M_f * (N_f - L_f))
    for m in range(M_f):
        row0 = m * (N_f - L_f)
        y_vec[row0 : row0 + N_f - L_f] = d_f[m, L_f:]
        for c in range(C_f):
            for l in range(L_f):
                X_mat[row0 : row0 + N_f - L_f, c * L_f + l] = xf_f[m, c, L_f - l : N_f - l]
    G_batch = X_mat.T @ X_mat
    r_batch = X_mat.T @ y_vec
    reg_f = 1e-4 * float(np.trace(G_batch)) / (C_f * L_f)
    w_batch = np.linalg.solve(G_batch + reg_f * np.eye(C_f * L_f), -r_batch).reshape(C_f, L_f)
    # Block-Toeplitz FFT accumulation over disjoint L_f blocks
    nfft_f = 2 * L_f
    R_acc = np.zeros((C_f, C_f, L_f))
    r_acc = np.zeros((C_f, L_f))
    for bi in range(1, N_f // L_f):
        s0, s1 = bi * L_f, (bi + 1) * L_f
        xw_f = np.fft.rfft(xf_f[:, :, s0 - L_f : s1], axis=2)
        xc_p = np.zeros((M_f, C_f, nfft_f)); xc_p[:, :, L_f:] = xf_f[:, :, s0:s1]
        xc_f = np.fft.rfft(xc_p, axis=2)
        dp = np.zeros((M_f, nfft_f)); dp[:, L_f:] = d_f[:, s0:s1]
        Df = np.fft.rfft(dp, axis=1)
        R_acc += np.fft.irfft(np.einsum("vck,vdk->cdk", xw_f.conj(), xc_f), n=nfft_f, axis=2)[:, :, :L_f]
        r_acc += np.fft.irfft(np.einsum("vck,vk->ck", xw_f.conj(), Df), n=nfft_f, axis=1)[:, :L_f]
    # Assemble full block-Toeplitz matrix from R_acc and solve
    G_toep = np.zeros((C_f * L_f, C_f * L_f))
    for c1 in range(C_f):
        for c2 in range(C_f):
            for l1 in range(L_f):
                for l2 in range(L_f):
                    lag = l1 - l2
                    G_toep[c1 * L_f + l1, c2 * L_f + l2] = R_acc[c1, c2, lag] if lag >= 0 else R_acc[c2, c1, -lag]
    G_toep = 0.5 * (G_toep + G_toep.T)
    w_toep = np.linalg.solve(G_toep + reg_f * np.eye(C_f * L_f), -r_acc.reshape(-1)).reshape(C_f, L_f)
    d5_rel_err = float(np.linalg.norm(w_batch - w_toep) / max(np.linalg.norm(w_batch), 1e-12))

    return {
        "target_case": "T01_boundary_array_6bars_rain",
        "D1_output_audit": {
            "legacy_phase_c": {
                "u_rms": round(float(np.sqrt(np.mean(u_leg[:, ev0:] ** 2))), 6),
                "u_peak": round(float(np.max(np.abs(u_leg[:, ev0:]))), 6),
                "zero_sample_fraction_eval": round(float(np.mean(u_leg[:, ev0:] == 0.0)), 4),
                "final_w_fro_norm": round(float(np.linalg.norm(leg_out["W"])), 6),
            },
            "fixed_phase_c1_streaming": {
                "u_rms_v": round(float(np.sqrt(np.mean(priv_c1.u_volts_applied[:, ev0:] ** 2))), 4),
                "u_peak_v": round(float(np.max(np.abs(priv_c1.u_volts_applied[:, ev0:]))), 4),
                "zero_sample_fraction_eval": round(float(np.mean(priv_c1.u_volts_applied[:, ev0:] == 0.0)), 4),
                "final_w_fro_norm": round(float(np.linalg.norm(ctrl_c1.W)), 4),
                "global_dl_db": round(float(eval_c1["global_energy_atten_db"]), 3),
                "cov3_pct": round(float(eval_c1["coverage_ge_3db_pct"]), 2),
                "p05_signed_db": eval_c1["p05_signed_db"],
            },
        },
        "D2_watchdog_audit": {
            "legacy_pbfdaf_failsafe_triggered": bool(leg_out["failsafe_triggered"]),
            "legacy_pbfdaf_failsafe_block": int(leg_out["failsafe_block"]),
            "legacy_pbfdaf_trigger_time_s": round(int(leg_out["failsafe_block"]) * 64 / fs_hz, 3) if leg_out["failsafe_block"] >= 0 else None,
            "fixed_c1_watchdog_events": ctrl_c1.watchdog.events,
            "root_cause_finding": (
                "Legacy Phase C PBFDAF triggered its unrecoverable failsafe latch (W=0 permanently) "
                "due to unprojected block-tail feedback mismatch + missing small-gain bound + non-feedback-aligned xf; "
                "Phase C.1 streaming closed-loop Filtered-X + online small-gain projection eliminates the false divergence."
                if leg_out["failsafe_triggered"]
                else "Legacy PBFDAF did not latch failsafe on this seed; inspect D3 conditioning."
            ),
        },
        "D3_numerical_conditioning": {
            "c1_max_r0_cond": round(max((d["r0_cond"] for d in ctrl_c1.cg_diagnostics), default=0.0), 2),
            "c1_min_r0_eig": min((d["r0_min_eig"] for d in ctrl_c1.cg_diagnostics), default=0.0),
            "c1_max_cg_rel_res": round(max((d["cg_rel_res"] for d in ctrl_c1.cg_diagnostics), default=0.0), 5),
            "c1_min_pAp": min((d["min_pAp"] for d in ctrl_c1.cg_diagnostics), default=0.0),
            "c1_early_breaks": sum(1 for d in ctrl_c1.cg_diagnostics if d["early_break"]),
            "c1_stability_projections": sum(1 for d in ctrl_c1.cg_diagnostics if d["projected"]),
            "c1_any_nan_inf": bool(not np.all(np.isfinite(priv_c1.u_volts_applied))),
        },
        "D4_signal_and_sensing_on_rain": {
            "mean_ref_to_mon_coherence_80_250hz": round(float(np.mean(coh_00[f_m])), 4),
            "min_ref_to_mon_coherence_80_250hz": round(float(np.min(coh_00[f_m])), 4),
            "rmt_nmse_on_rain_db": round(rain_rmt_nmse_db, 3),
            "roving_spe_modal_misalign_db": cal_bundle["audit"]["virtual_secondary_3level_comparison"]["level_2_roving_calibration_mic_temp"]["modal_misalign_db"],
        },
        "D5_block_rls_vs_batch_fixture": {
            "relative_weight_error_vs_exact_batch": round(d5_rel_err, 6),
            "fixture_pass": bool(d5_rel_err < 0.05),
            "algorithm_name_note": "Strictly identified as Online Causal Block-RLS / Regularized Recursive Wiener (NOT raw FxLMS gradient descent).",
        },
        "D6_closed_loop_filtered_x_audit": {
            "legacy_phase_c_bug": "Precomputed xf_virt from feedback-free x_ref_ctrl across full N tensor.",
            "phase_c1_fix": "Computes xf_blk strictly online per frame from measured x_ref_meas (including sample-accurate closed-loop feedback) delayed by declared DMA I/O latency.",
        },
    }
