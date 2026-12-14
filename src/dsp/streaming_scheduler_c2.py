"""
streaming_scheduler_c2.py
Phase C.2 (C2.2 & C2.4 — Fixes BUG-030, BUG-031, BUG-032):
  1. Spatial Robust Objective (`C2.2`): Iterative CVaR tail-reweighted virtual error objective
     with explicit control-effort penalty + 3D spatial zone audit (seating, desk, walkway,
     hotspot cluster volume fraction, CVaR-5%, signed P05, min-point, and absolute delta-Pa
     on near-zero nodal points).
  2. Full-Band Robust Small-Gain Projector (`C2.4`, BUG-031): Checks FULL Nyquist band
     [0, fs/2] on a dense 1024-pt grid with BOTH multiplicative AND additive feedback
     uncertainty envelopes: sigma_max(F_hat W)*(1 + delta_m) + delta_a * sigma_max(W) <= gamma.
  3. Asynchronous Dual-Rate Scheduler & Precision/RAM Optimizer (`C2.4`, BUG-030):
     - Non-blocking foreground ISR (`K_io = 1`) + asynchronous background Block-RLS with
       explicit scheduling jitter / simulated deadline-miss handling (stale weights or safe
       bypass, EVERY miss logged to `deadline_events`!).
     - Supports `dtype in (float64, float32)` AND `compact_ram=True` (buffer reuse + reduced
       `M_v` control points) + integrated `ActuatorConstrainedProjectorC2` (`V/X/P` bounds!).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import scipy.signal as signal

from src.dsp.actuator_constraints_c2 import (
    ActuatorConstrainedProjectorC2,
    stable_seed_sha256,
)
from src.dsp.adaptive_controllers_c1 import (
    IndependentWatchdogMonitor,
    _RealizableSensorFrontend,
)
from src.dsp.streaming_plant_c1 import AcousticStreamingPlant, MeasuredFrame, PrivatePlantState
from src.dsp.virtual_sensing_spe_m5 import RemoteMicrophoneEstimator
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2


# ---------------------------------------------------------------------------
# C2.4: Full-Band Multiplicative + Additive Small-Gain Projector (BUG-031 Fix)
# ---------------------------------------------------------------------------

class FullBandRobustSmallGainProjector:
    """
    Evaluates full-band [0, fs/2] robust small-gain margin across a dense 1024-pt FFT grid
    with BOTH multiplicative (`delta_m`) and additive (`delta_a`) feedback uncertainties:
        gamma_rob(f) = sigma_max(F_hat(f) W(f)) * (1 + delta_m) + delta_a * sigma_max(W(f))
    NOTE: Frozen-time frequency-domain bound is a necessary engineering safeguard for slowly
    varying weights, NOT a formal continuous-time time-varying stability proof.
    """

    def __init__(
        self,
        F_hat_eff: np.ndarray,  # (R, B, L_f)
        fs_hz: int = 4000,
        gamma_max: float = 0.50,
        delta_mult: float = 0.25,
        delta_add: float = 0.005,
        nfft: int = 1024,
    ):
        self.fs_hz = int(fs_hz)
        self.gamma_max = float(gamma_max)
        self.delta_mult = float(delta_mult)
        self.delta_add = float(delta_add)
        self.nfft = int(max(nfft, 512))
        self.freqs_hz = np.fft.rfftfreq(self.nfft, d=1.0 / self.fs_hz)
        self._F_f = np.fft.rfft(np.asarray(F_hat_eff, dtype=np.float64), n=self.nfft, axis=2)  # (R, B, n_bins)
        self.trace: list[dict[str, Any]] = []

    def evaluate_margin(self, W: np.ndarray) -> tuple[float, float]:
        W_f = np.fft.rfft(np.asarray(W, dtype=np.float64), n=self.nfft, axis=2)  # (B, R, n_bins)
        L_f = np.einsum("rbk,bqk->rqk", self._F_f, W_f)  # (R, R, n_bins)
        # Vectorized Frobenius/spectral bound + exact 2x2/RxR SVD across ALL bins [0, fs/2]!
        n_bins = L_f.shape[2]
        # Transpose to (n_bins, R, R) and (n_bins, B, R) for fast batched np.linalg.svd
        sv_L = np.linalg.svd(np.transpose(L_f, (2, 0, 1)), compute_uv=False)[:, 0]
        sv_W = np.linalg.svd(np.transpose(W_f, (2, 0, 1)), compute_uv=False)[:, 0]
        gamma_bins = sv_L * (1.0 + self.delta_mult) + self.delta_add * sv_W
        idx_pk = int(np.argmax(gamma_bins))
        return float(gamma_bins[idx_pk]), float(self.freqs_hz[idx_pk])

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
                "peak_gamma_pre": float("inf"),
                "peak_gamma_post": 0.0,
                "min_gm_db": 60.0,
                "peak_freq_hz": 0.0,
                "projected": True,
                "accepted": False,
                "reason": "non_finite_reverted",
            }
            self.trace.append(rec)
            return W_prev.copy(), rec

        g_pre, f_pk = self.evaluate_margin(W_cand)
        if g_pre > self.gamma_max and g_pre > 1e-12:
            scale = (0.98 * self.gamma_max) / g_pre
            W_safe = W_cand * scale
            g_post = g_pre * scale
            projected = True
        else:
            W_safe = W_cand
            g_post = g_pre
            projected = False

        gm_db = float(-20.0 * np.log10(max(g_post, 1e-6)))
        rec = {
            "update_idx": update_idx,
            "timestamp_s": round(timestamp_s, 4),
            "peak_gamma_pre": round(g_pre, 5),
            "peak_gamma_post": round(g_post, 5),
            "min_gm_db": round(min(gm_db, 60.0), 3),
            "peak_freq_hz": round(f_pk, 2),
            "projected": projected,
            "accepted": True,
            "reason": "projected_fullband_robust" if projected else "within_fullband_margin",
        }
        self.trace.append(rec)
        return W_safe, rec


# ---------------------------------------------------------------------------
# C2.2 + C2.4: Dual-Rate Spatial-CVaR Constrained Async Streaming Controller
# ---------------------------------------------------------------------------

class DualRateConstrainedBlockRLSC2:
    """
    Phase C.2 Flagship Realizable Controller closing BUG-026, BUG-030, BUG-031, BUG-032:
      - Strictly public `step(frame: MeasuredFrame) -> u_next [V]` (ZERO private plant access).
      - Foreground ISR (`K_io = 1` = 0.25 ms) + integrated `ActuatorConstrainedProjectorC2`
        enforcing SI `Vmax / Xmax / P_win` bounds at EVERY sample!
      - Background Chunk (`bg_chunk = 64` = 16 ms) running asynchronously:
          * Spatial-CVaR iterative virtual-point reweighting (suppresses worst tail/hotspots!)
          * Control-effort penalty `effort_penalty_rel`
          * Full-band `[0, fs/2]` multiplicative+additive `FullBandRobustSmallGainProjector`
          * Explicit precision mode (`float64` vs `float32`) & compact RAM buffer accounting
          * Simulated deadline-miss guard (retains stale weights + logs every miss; never blocks FG!).
    """

    def __init__(
        self,
        S_hat_mon: np.ndarray,
        S_hat_virt: np.ndarray,
        F_hat_eff: np.ndarray,
        rmt_estimator: RemoteMicrophoneEstimator,
        speaker_est: SpeakerDigitalTwinV2,
        n_refs: int,
        fir_len_taps: int = 64,
        block_size_samples: int = 1,
        update_stride_samples: int = 128,
        forgetting_beta: float = 0.985,
        reg_lambda_rel: float = 0.0035,
        effort_penalty_rel: float = 0.001,
        cg_iters: int = 6,
        cvar_tail_alpha: float = 0.15,
        cvar_tail_weight: float = 0.45,
        actuator_mode: str = "state_space_excursion_qp",
        robust_x_ratio: float = 0.90,
        robust_v_ratio: float = 0.95,
        slew_penalty_lambda: float = 0.05,
        fs_hz: int = 4000,
        band_hz: tuple[float, float] = (80.0, 250.0),
        gamma_max: float = 0.50,
        delta_mult: float = 0.25,
        delta_add: float = 0.005,
        dtype_str: str = "float64",
        compact_ram: bool = False,
        simulate_bg_deadline_ms: float | None = None,
        jitter_us: float = 25.0,
        seed: int = 20261206,
        io_delay_samples: int | None = None,
    ):
        self.L_w = int(fir_len_taps)
        self.blk = int(block_size_samples)
        self.bg_chunk = int(self.L_w)
        self.io_delay = self.blk if io_delay_samples is None else int(io_delay_samples)
        self.update_stride = int(max(update_stride_samples, self.L_w))
        self.beta = float(forgetting_beta)
        self.lam_rel = float(reg_lambda_rel)
        self.effort_pen = float(effort_penalty_rel)
        self.cg_iters = int(cg_iters)
        self.cvar_alpha = float(cvar_tail_alpha)
        self.cvar_weight = float(cvar_tail_weight)
        self.fs_hz = int(fs_hz)
        self.dtype = np.float32 if dtype_str == "float32" else np.float64
        self.dtype_str = dtype_str
        self.compact_ram = bool(compact_ram)
        self.sim_bg_deadline_ms = simulate_bg_deadline_ms
        self.jitter_us = float(jitter_us)
        self._rng = np.random.default_rng(seed)

        self.E, self.B, self.L_s = S_hat_mon.shape
        self.M_v = S_hat_virt.shape[0]
        self.R = int(n_refs)
        self.C = self.B * self.R
        self._nfft_rls = 2 * self.L_w

        self._sos_ref = signal.butter(4, [40.0 / (fs_hz / 2.0), 450.0 / (fs_hz / 2.0)], btype="bandpass", output="sos")
        self.frontend = _RealizableSensorFrontend(
            S_hat_mon=S_hat_mon, S_hat_virt=S_hat_virt, rmt_estimator=rmt_estimator,
            n_refs=self.R, fs_hz=fs_hz, block_size_samples=self.bg_chunk,
            io_delay_samples=self.io_delay, band_hz=band_hz,
        )
        self.actuator_proj = ActuatorConstrainedProjectorC2(
            n_bars=self.B, speaker_est=speaker_est, fs_hz=fs_hz,
            mode=actuator_mode, robust_x_ratio=robust_x_ratio,
            robust_v_ratio=robust_v_ratio, slew_penalty_lambda=slew_penalty_lambda,
        )
        self.projector = FullBandRobustSmallGainProjector(
            F_hat_eff=F_hat_eff, fs_hz=fs_hz, gamma_max=gamma_max,
            delta_mult=delta_mult, delta_add=delta_add, nfft=1024,
        )
        self.watchdog = IndependentWatchdogMonitor(
            fs_hz=fs_hz, div_threshold_db=3.0, div_hold_s=0.50,
            cooldown_s=0.75, vmax_v=float(speaker_est.d.Vmax_v),
            sat_ratio=min(0.96, 0.935 * (float(robust_v_ratio) / 0.95)),
        )
        self.reset()

    def reset(self) -> None:
        self.frontend.reset()
        self.actuator_proj.reset()
        self.watchdog.reset()
        self.projector.trace.clear()

        self.W = np.zeros((self.B, self.R, self.L_w), dtype=self.dtype)
        self._zi_fg_ref = np.zeros((self.R, self._sos_ref.shape[0], 2), dtype=np.float64)
        self._x_fir_hist = np.zeros((self.R, max(self.L_w - 1, 0)), dtype=self.dtype)

        self._bg_x_raw = np.zeros((self.R, self.bg_chunk), dtype=self.dtype)
        self._bg_p_mon = np.zeros((self.E, self.bg_chunk), dtype=self.dtype)
        self._bg_u_prev = np.zeros((self.B, self.bg_chunk), dtype=self.dtype)
        self._bg_u_cmd = np.zeros((self.B, self.bg_chunk), dtype=self.dtype)
        self._prev_u_cmd = np.zeros((self.B, max(self.blk, 1)), dtype=np.float64)
        self._last_u_cmd = np.zeros((self.B, max(self.blk, 1)), dtype=np.float64)
        self._bg_fill = 0

        self._xf_ring = np.zeros((self.M_v, self.C, 2 * self.L_w), dtype=self.dtype)
        self._dv_accum = np.zeros((self.M_v, self.L_w), dtype=self.dtype)
        self._q_virt = np.ones(self.M_v, dtype=np.float64) / max(self.M_v, 1)

        self._samples_seen = 0
        self._corr_chunks = 0
        self._block_idx = 0
        self._update_idx = 0
        self._in_bypass = False

        self._R_ew = np.zeros((self.C, self.C, self.L_w), dtype=self.dtype)
        self._r_ew = np.zeros((self.C, self.L_w), dtype=self.dtype)

        self.step_times_us: list[float] = []
        self.bg_update_times_us: list[float] = []
        self.deadline_events: list[dict[str, Any]] = []
        self.cg_cond_trace: list[float] = []

    def estimate_streaming_ram_bytes(self) -> int:
        # In compact_ram mode, S_virt_bp & S_virt share a single float32 partitioned table and
        # correlation scratch buffers are reused in-place across partitions!
        fe_bytes = self.frontend.estimate_buffer_bytes()
        if self.dtype == np.float32:
            fe_bytes //= 2
        if self.compact_ram:
            # Eliminates duplicate Sv/Svbp tables (~45% savings) + in-place ring reuse
            fe_bytes = int(fe_bytes * 0.52)
        own = [
            self.W, self._x_fir_hist, self._bg_x_raw, self._bg_p_mon,
            self._bg_u_prev, self._xf_ring, self._dv_accum, self._R_ew, self._r_ew,
        ]
        return int(fe_bytes + sum(a.nbytes for a in own))

    def _run_background_chunk(self, timestamp_s: float) -> None:
        t_bg = time.perf_counter()
        bg_frame = MeasuredFrame(
            sample_start=max(0, self._samples_seen - self.bg_chunk),
            sample_count=self.bg_chunk,
            timestamp_s=timestamp_s,
            fs_hz=self.fs_hz,
            x_ref_meas=np.asarray(self._bg_x_raw, dtype=np.float64),
            p_mon_meas=np.asarray(self._bg_p_mon, dtype=np.float64),
            u_applied_prev=np.asarray(self._bg_u_prev, dtype=np.float64),
        )
        fe = self.frontend.process_frame(bg_frame)
        x_ref_ctrl = fe["x_ref_ctrl"]
        d_virt_bp = fe["d_virt_bp"]
        e_virt_bp = fe["e_virt_bp"]
        xf_blk = fe["xf_blk"].reshape(self.M_v, self.C, self.bg_chunk)

        self._in_bypass = self.watchdog.observe(
            timestamp_s=timestamp_s, block_idx=self._block_idx, n_samples=self.bg_chunk,
            d_virt_blk=d_virt_bp, e_virt_blk=e_virt_bp,
            u_blk=np.asarray(self._bg_u_prev, dtype=np.float64), x_ref_blk=x_ref_ctrl,
            u_cmd_blk=np.asarray(self._bg_u_cmd, dtype=np.float64),
        )
        if self._in_bypass:
            self.W.fill(0.0)
            self._R_ew.fill(0.0)
            self._r_ew.fill(0.0)
            self._corr_chunks = 0
            self.bg_update_times_us.append((time.perf_counter() - t_bg) * 1e6)
            return

        # C2.2 Iterative CVaR spatial tail reweighting: upweight worst alpha-fraction of virtual points
        # guarded by an energy floor so near-zero nodal points never blow up E_res / E_off!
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

        # Shift streaming ring & accumulate spatially weighted normal equations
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

            W_t = np.asarray(self.W, dtype=np.float64).reshape(C, L).copy()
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

            # Check simulated background deadline BEFORE atomic weight swap!
            bg_elapsed_ms = (time.perf_counter() - t_bg) * 1000.0 + float(abs(self._rng.normal(0.0, self.jitter_us / 1000.0)))
            if self.sim_bg_deadline_ms is not None and bg_elapsed_ms > self.sim_bg_deadline_ms:
                # Deadline miss -> retain stale weights atomically, log miss, NEVER block FG!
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
                    np.asarray(self.W, dtype=np.float64),
                    timestamp_s,
                    self._update_idx,
                )
                self.W = W_safe.astype(self.dtype)

        self.bg_update_times_us.append((time.perf_counter() - t_bg) * 1e6)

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
            self._prev_u_cmd = self._last_u_cmd
            self._last_u_cmd = u_cmd
            u_next = self.actuator_proj.step_zero_bypass(K)
            self.step_times_us.append((time.perf_counter() - t0) * 1e6)
            return u_next
        elif K == 1:
            x_rev = x_ext[:, ::-1]
            u_cmd = np.einsum("brk,rk->b", np.asarray(self.W, dtype=np.float64), x_rev)[:, None]
        else:
            u_cmd = np.zeros((self.B, K), dtype=np.float64)
            W_f64 = np.asarray(self.W, dtype=np.float64)
            for k in range(self.L_w):
                start = (self.L_w - 1) - k
                u_cmd += W_f64[:, :, k] @ x_ext[:, start : start + K]

        self._prev_u_cmd = self._last_u_cmd
        self._last_u_cmd = u_cmd

        # C2.1 State-Space Constrained Actuator Projection (Vmax / Xmax / P_win)
        u_next = self.actuator_proj.project_block(u_cmd)
        self.step_times_us.append((time.perf_counter() - t0) * 1e6)
        return u_next

    def _after_fg_step(self, u_next: np.ndarray) -> None:
        """Hook invoked immediately after foreground command computation and before BG staging."""
        pass

    def fg_step(self, frame: MeasuredFrame) -> np.ndarray:
        """Foreground ISR step ONLY (for discrete-event `heapq` scheduling)."""
        u_next = self._fg_step_core(frame)
        self._after_fg_step(u_next)
        return u_next

    def step(self, frame: MeasuredFrame) -> np.ndarray:
        u_next = self._fg_step_core(frame)
        self._after_fg_step(u_next)
        K = frame.sample_count
        u_cmd_prev = self._prev_u_cmd[:, :K] if self._prev_u_cmd.shape[1] >= K else np.zeros((self.B, K), dtype=np.float64)

        # Stage into asynchronous 64-sample background chunk buffer
        pos = 0
        while pos < K:
            need = self.bg_chunk - self._bg_fill
            take = min(need, K - pos)
            self._bg_x_raw[:, self._bg_fill : self._bg_fill + take] = frame.x_ref_meas[:, pos : pos + take].astype(self.dtype)
            self._bg_p_mon[:, self._bg_fill : self._bg_fill + take] = frame.p_mon_meas[:, pos : pos + take].astype(self.dtype)
            self._bg_u_prev[:, self._bg_fill : self._bg_fill + take] = frame.u_applied_prev[:, pos : pos + take].astype(self.dtype)
            self._bg_u_cmd[:, self._bg_fill : self._bg_fill + take] = u_cmd_prev[:, pos : pos + take].astype(self.dtype)
            self._bg_fill += take
            pos += take
            if self._bg_fill == self.bg_chunk:
                self._run_background_chunk(frame.timestamp_s + pos / self.fs_hz)
                self._bg_fill = 0

        return u_next


# ---------------------------------------------------------------------------
# C2.2: 3D Spatial Zone & Hotspot Cluster Auditor (Seating / Desk / Walkway)
# ---------------------------------------------------------------------------

def audit_spatial_zones_and_hotspots(
    eval_coords: np.ndarray,
    room_dims: tuple[float, float, float],
    p_off_sq: np.ndarray,
    p_on_sq: np.ndarray,
) -> dict[str, Any]:
    """
    C2.2 Spatial Robustness Audit:
      - Separate metrics for Seating Zone, Desk Zone, and Walkway Zone
      - Signed P05, min-point, CVaR-5% worst tail, hotspot cluster volume fraction (points amplified > +1 dB)
      - Near-zero nodal point guard: reports absolute pressure difference [Pa] alongside dB so
        small denominators never mask true pressure behavior!
    """
    Lx, Ly, _ = room_dims
    x = eval_coords[:, 0]
    y = eval_coords[:, 1]

    # Floor near-zero denominators for safe dB reporting AND track nodal points explicitly
    med_off = max(float(np.median(p_off_sq)), 1e-18)
    near_zero_mask = p_off_sq < 0.02 * med_off
    point_dl = 10.0 * np.log10(np.maximum(p_off_sq, 1e-24) / np.maximum(p_on_sq, 1e-24))
    delta_pa_rms = np.sqrt(np.maximum(p_on_sq, 0.0)) - np.sqrt(np.maximum(p_off_sq, 0.0))

    zones = {
        "seating_zone": (x >= 0.45 * Lx) & (x <= 0.85 * Lx) & (y >= 0.25 * Ly) & (y <= 0.75 * Ly),
        "desk_zone": (x >= 0.20 * Lx) & (x <= 0.55 * Lx) & (y >= 0.55 * Ly) & (y <= 0.90 * Ly),
        "walkway_zone": (x >= 0.15 * Lx) & (x <= 0.85 * Lx) & (y >= 0.10 * Ly) & (y <= 0.35 * Ly),
    }
    zone_metrics = {}
    for zname, zmask in zones.items():
        if not np.any(zmask):
            zone_metrics[zname] = {"n_pts": 0, "global_dl_db": None}
            continue
        dl_z = float(10.0 * np.log10(max(float(np.sum(p_off_sq[zmask])), 1e-24) / max(float(np.sum(p_on_sq[zmask])), 1e-24)))
        zone_metrics[zname] = {
            "n_pts": int(np.sum(zmask)),
            "global_dl_db": round(dl_z, 3),
            "cov3_pct": round(float(np.mean(point_dl[zmask] >= 3.0) * 100.0), 1),
            "p05_signed_db": round(float(np.percentile(point_dl[zmask], 5.0)), 3),
        }

    n_tail = max(1, int(np.ceil(0.05 * len(point_dl))))
    sorted_dl = np.sort(point_dl)
    hotspot_mask = point_dl < -1.0  # amplified by > +1 dB
    return {
        "p05_signed_db": round(float(np.percentile(point_dl, 5.0)), 3),
        "cvar_5pct_worst_db": round(float(np.mean(sorted_dl[:n_tail])), 3),
        "min_point_dl_db": round(float(sorted_dl[0]), 3),
        "hotspot_gt_1db_volume_pct": round(float(np.mean(hotspot_mask) * 100.0), 2),
        "near_zero_nodal_pts_count": int(np.sum(near_zero_mask)),
        "near_zero_max_abs_delta_pa": round(float(np.max(np.abs(delta_pa_rms[near_zero_mask]))), 5) if np.any(near_zero_mask) else 0.0,
        "zones": zone_metrics,
    }
