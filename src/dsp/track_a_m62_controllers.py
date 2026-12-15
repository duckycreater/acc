"""
track_a_m62_controllers.py
Track A — M6.2 Robust Controller Research & Paired Ablation Suite vs Frozen D.1 Baseline.

Implements `RobustMultiMechanismBlockRLSM6` extending `DualRateAntiWindupBlockRLSD` with
strictly causal, zero-oracle mechanisms targeting the exact limitations exposed in M6.0/M6.1
(`FL-M60-01`: U01-U04 `cov6=17.0%`, `FL-M60-02`: W05 hvac `worst_p05_amp=2.346 dB`, plus
post-commissioning secondary-path/feedback drift):

  1. Frequency-dependent regularization `lambda(f)` in the Block-RLS FFT operator:
     stronger regularization near band edges and poorly-conditioned frequencies, tighter
     in the well-conditioned core modal band (95–210 Hz).
  2. Amplification-gated, soft-capped robust spatial tail optimization (replaces unstable
     unbounded top-k CVaR reweighting): upweights ONLY virtual points exhibiting actual
     residual energy increase (`E_res / E_off > 0.95`) with bounded ceiling & smooth EMA.
  3. Confidence-aware virtual sensing: weights each virtual control point by its
     commissioning RMT reliability (strictly public commissioning diagnostic, zero truth).
  4. Actuator-state-aware constrained filtered-X trust-region & enhanced anti-windup.
  5. Robust Huber/outlier-clipped Block-RLS correlation updates for transient/dropout immunity.
  6. Gated online secondary-path (`S_hat_mon`) & feedback (`F_hat_eff`) residual tracking
     with strict L2-norm drift guards and small-gain projection.

All ablations are paired against frozen `DualRateAntiWindupBlockRLSD` on identical rooms,
commissioning realizations, noise realizations, and full-episode `[0, N)` SI bounds.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.dsp.adaptive_controllers_c1 import run_closed_loop_streaming_episode
from src.dsp.causal_wiener_m4 import _design_modal_bandpass, compute_ism_scene_rirs
from src.dsp.commissioning_d1 import run_sequential_commissioning_d1
from src.dsp.streaming_plant_c1 import (
    AcousticStreamingPlant,
    EvaluatorC1,
    MeasuredFrame,
    compute_mon_scene_rirs,
)
from src.dsp.streaming_scheduler_c2 import audit_spatial_zones_and_hotspots
from src.dsp.track_a_closure_d import DualRateAntiWindupBlockRLSD
from src.dsp.track_a_m6_diagnostics import build_frozen_d1_controller
from src.dsp.virtual_sensing_spe_m5 import generate_physical_monitor_mics
from src.evaluation.reproducibility import DATA_DIR, collect_run_manifest, load_yaml_config, save_json
from src.evaluation.split_guard import (
    SplitIsolationGuard,
    assert_room_ids_allowed,
    export_split_audit,
)
from src.evaluation.track_a_m6_gates import evaluate_full_episode_si_bounds
from src.optimization.spatial_grids import build_spatial_point_sets
from src.optimization.topology_optimizer_m3 import (
    generate_m3_topology_positions,
    generate_reference_mic_positions,
)
from src.physics.modal_solver import RoomSpec
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml
from src.run_pipeline_phase_b import _load_decimated_audio
from src.run_pipeline_phase_c1 import _generate_split_independent_audio
from src.run_pipeline_phase_c2 import _build_extended_noise_suite


class RobustMultiMechanismBlockRLSM6(DualRateAntiWindupBlockRLSD):
    """
    Strictly causal, zero-oracle robust controller extending frozen `DualRateAntiWindupBlockRLSD`
    with toggleable M6.2 mechanisms for clean paired ablations.
    """

    def __init__(
        self,
        *args: Any,
        freq_dep_reg_enabled: bool = False,
        freq_reg_core_scale: float = 0.55,
        freq_reg_edge_scale: float = 4.5,
        safe_spatial_tail_enabled: bool = False,
        safe_tail_gain: float = 2.8,
        safe_tail_cap: float = 3.0,
        confidence_vs_enabled: bool = False,
        virtual_point_confidence: np.ndarray | None = None,
        robust_huber_rls_enabled: bool = False,
        huber_clip_mult: float = 3.5,
        trust_region_step_enabled: bool = False,
        max_rel_step_norm: float = 0.45,
        online_sp_tracking_enabled: bool = False,
        online_sp_mu: float = 0.004,
        online_fb_tracking_enabled: bool = False,
        online_fb_mu: float = 0.002,
        **kwargs: Any,
    ):
        self.freq_dep_reg_enabled = bool(freq_dep_reg_enabled)
        self.freq_reg_core_scale = float(freq_reg_core_scale)
        self.freq_reg_edge_scale = float(freq_reg_edge_scale)
        self.safe_spatial_tail_enabled = bool(safe_spatial_tail_enabled)
        self.safe_tail_gain = float(safe_tail_gain)
        self.safe_tail_cap = float(safe_tail_cap)
        self.confidence_vs_enabled = bool(confidence_vs_enabled)
        self.robust_huber_rls_enabled = bool(robust_huber_rls_enabled)
        self.huber_clip_mult = float(huber_clip_mult)
        self.trust_region_step_enabled = bool(trust_region_step_enabled)
        self.max_rel_step_norm = float(max_rel_step_norm)
        self.online_sp_tracking_enabled = bool(online_sp_tracking_enabled)
        self.online_sp_mu = float(online_sp_mu)
        self.online_fb_tracking_enabled = bool(online_fb_tracking_enabled)
        self.online_fb_mu = float(online_fb_mu)

        self.band_hz = tuple(kwargs.get("band_hz", (80.0, 250.0)))
        super().__init__(*args, **kwargs)

        # Build smooth raised-cosine frequency-dependent regularization profile on the RLS FFT grid
        # (smooth transitions prevent circular-convolution ringing and preserve low CG condition number).
        freqs = np.fft.rfftfreq(self._nfft_rls, d=1.0 / float(self.fs_hz))
        f_lo, f_hi = float(self.band_hz[0]), float(self.band_hz[1])
        f_t1 = max(20.0, f_lo - 25.0)
        f_t2 = min(0.48 * self.fs_hz, f_hi + 45.0)
        profile = np.full(freqs.size, self.freq_reg_edge_scale, dtype=np.float64)
        in_core = (freqs >= f_lo) & (freqs <= f_hi)
        profile[in_core] = self.freq_reg_core_scale
        lo_mask = (freqs >= f_t1) & (freqs < f_lo)
        if np.any(lo_mask):
            t = (freqs[lo_mask] - f_t1) / max(f_lo - f_t1, 1e-6)
            w = 0.5 * (1.0 - np.cos(np.pi * t))
            profile[lo_mask] = self.freq_reg_edge_scale * (1.0 - w) + self.freq_reg_core_scale * w
        hi_mask = (freqs > f_hi) & (freqs <= f_t2)
        if np.any(hi_mask):
            t = (freqs[hi_mask] - f_hi) / max(f_t2 - f_hi, 1e-6)
            w = 0.5 * (1.0 - np.cos(np.pi * t))
            profile[hi_mask] = self.freq_reg_core_scale * (1.0 - w) + self.freq_reg_edge_scale * w
        self._freq_reg_profile = profile
        self._ratio_ema_v = np.ones(self.M_v, dtype=np.float64)

        # Confidence-aware virtual sensing static prior (strictly from public commissioning RMT quality)
        if virtual_point_confidence is not None and len(virtual_point_confidence) == self.M_v:
            conf = np.clip(np.asarray(virtual_point_confidence, dtype=np.float64), 0.20, 1.0)
        else:
            # Estimate relative virtual-point SNR/energy reliability from commissioned S_hat_virt & RMT weights
            s_norm = np.sqrt(np.mean(np.asarray(self.frontend.S_hat_virt, dtype=np.float64) ** 2, axis=(1, 2)))
            s_med_v = max(float(np.median(s_norm)), 1e-12)
            # Down-weight extreme outlier virtual points (very low or anomalous gain) gently
            ratio_v = s_norm / s_med_v
            conf = np.clip(1.0 / (1.0 + 0.35 * (np.log(np.clip(ratio_v, 0.2, 5.0)) ** 2)), 0.35, 1.0)
        self._conf_prior = conf / float(np.sum(conf))
        self._r_rms_ema = 0.0
        self._Sm_part_init = self.frontend._Sm_part_f.copy()
        self._Sv_part_init = self.frontend._Sv_part_f.copy()
        self._Sv_bp_part_init = self.frontend._Svbp_part_f.copy()
        self._F_hat_init = np.asarray(kwargs.get("F_hat_eff", args[2] if len(args) > 2 else np.zeros((self.R, self.B, 16))), dtype=np.float64).copy()
        self._F_hat_td = self._F_hat_init.copy()
        self._L_fb = int(self._F_hat_td.shape[2])
        self._L_fb_eff = min(self._L_fb, 128)
        self._F_hat_rev = np.ascontiguousarray(
            self._F_hat_td[:, :, : self._L_fb_eff][:, :, ::-1].reshape(self.R, -1), dtype=np.float64
        )
        self._F_f_init = self.projector._F_f.copy()
        self._g_sp_f = np.ones(self.frontend._n_bins, dtype=np.complex128)
        self._v_aux_rms = 0.015  # -36 dB uncorrelated auxiliary probe [V] (zero SI / acoustic impact)
        self._aux_rng = np.random.default_rng(int(kwargs.get("seed", 20261214)) + 9001)
        self._aux_pool = self._aux_rng.standard_normal((self.B, 4096)) * self._v_aux_rms
        self._aux_ptr = 0
        self._bg_v_aux = np.zeros((self.B, self.bg_chunk), dtype=np.float64)
        self._u_fb_hist = np.zeros((self.B, max(self._L_fb_eff, 1)), dtype=np.float64)
        self.online_sp_updates = 0
        self.online_fb_updates = 0

    def reset(self) -> None:
        super().reset()
        self._r_rms_ema = 0.0
        if hasattr(self, "_Sm_part_init"):
            self.frontend._Sm_part_f[:] = self._Sm_part_init
            self.frontend._Sv_part_f[:] = self._Sv_part_init
            self.frontend._Svbp_part_f[:] = self._Sv_bp_part_init
            self.projector._F_f[:] = self._F_f_init
            self._F_hat_td[:] = self._F_hat_init
            self._F_hat_rev[:] = self._F_hat_td[:, :, : self._L_fb_eff][:, :, ::-1].reshape(self.R, -1)
            self._g_sp_f[:] = 1.0 + 0.0j
            self._aux_ptr = 0
            self._bg_v_aux.fill(0.0)
            self._u_fb_hist.fill(0.0)
            self._ratio_ema_v[:] = 1.0
        self.online_sp_updates = 0
        self.online_fb_updates = 0

    def _fg_step_core(self, frame: MeasuredFrame) -> np.ndarray:
        K = frame.sample_count
        if self.online_fb_tracking_enabled and self._L_fb_eff > 0:
            u_prev = frame.u_applied_prev
            if K == 1:
                self._u_fb_hist[:, :-1] = self._u_fb_hist[:, 1:]
                self._u_fb_hist[:, -1] = u_prev[:, 0]
                x_fb = (self._F_hat_rev @ self._u_fb_hist.ravel())[:, None]
            else:
                u_ext = np.concatenate([self._u_fb_hist, u_prev], axis=1)
                self._u_fb_hist[:] = u_ext[:, -self._L_fb_eff :]
                x_fb = np.zeros((self.R, K), dtype=np.float64)
                for k in range(K):
                    seg = u_ext[:, k + 1 : k + 1 + self._L_fb_eff]
                    x_fb[:, k] = self._F_hat_rev @ seg.ravel()
            frame_use = MeasuredFrame(
                sample_start=frame.sample_start,
                sample_count=frame.sample_count,
                timestamp_s=frame.timestamp_s,
                fs_hz=frame.fs_hz,
                x_ref_meas=frame.x_ref_meas - x_fb,
                p_mon_meas=frame.p_mon_meas,
                u_applied_prev=frame.u_applied_prev,
            )
        else:
            frame_use = frame

        u_next = super()._fg_step_core(frame_use)
        if self.online_sp_tracking_enabled and not self._in_bypass:
            p0 = self._aux_ptr
            p1 = p0 + K
            if p1 <= 4096:
                v_aux = self._aux_pool[:, p0:p1]
            else:
                v_aux = np.hstack([self._aux_pool[:, p0:], self._aux_pool[:, : p1 - 4096]])
            self._aux_ptr = p1 & 4095
            v_lim = 0.98 * float(self.actuator_proj.v_lim)
            u_cand = np.clip(u_next + v_aux, -v_lim, v_lim)
            idx0 = (self._samples_seen - K) % self.bg_chunk
            idx1 = min(idx0 + K, self.bg_chunk)
            self._bg_v_aux[:, idx0:idx1] = (u_cand - u_next)[:, : idx1 - idx0]
            u_next = u_cand
        return u_next

    def _run_background_chunk(self, timestamp_s: float) -> None:
        t_bg = time.perf_counter()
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
            self._x_util_ema = 0.0
            self._chunk_max_x_util = 0.0
            self._q_virt[:] = 1.0 / max(self.M_v, 1)
            self.effort_pen = self._base_effort_pen
            self.lam_rel = self._base_lam_rel
            self.bg_update_times_us.append((time.perf_counter() - t_bg) * 1e6)
            return

        # Genuine unbiased Auxiliary-Noise Frequency-Domain NLMS online SP tracking
        u_prev_arr = np.asarray(self._bg_u_prev, dtype=np.float64)
        u_energy = float(np.mean(u_prev_arr ** 2))
        if self.online_sp_tracking_enabled and u_energy > 1e-4 and self._x_util_ema < 0.70 and self._corr_chunks >= 8:
            p_mon_arr = np.asarray(self._bg_p_mon, dtype=np.float64)
            nfft_fe = self.frontend._nfft
            P_f = np.fft.rfft(p_mon_arr, n=nfft_fe, axis=1)           # (E, n_bins)
            V_f = np.fft.rfft(self._bg_v_aux, n=nfft_fe, axis=1)      # (B, n_bins)
            # First-partition secondary response to uncorrelated auxiliary probe v_aux
            Sm0 = self._Sm_part_init[:, :, 0, :]                      # (E, B, n_bins)
            Yv_f = np.einsum("ebk,bk->ek", Sm0, V_f)                  # (E, n_bins)
            E_id_f = P_f - self._g_sp_f[None, :] * Yv_f
            num_f = np.sum(E_id_f * Yv_f.conj(), axis=0)              # (n_bins,)
            den_f = np.sum(np.abs(Yv_f) ** 2, axis=0) + 1e-6
            g_cand = 0.992 * self._g_sp_f + 0.008 * 1.0 + self.online_sp_mu * (num_f / den_f)
            # Clamp complex deviation within 18% of commissioned nominal
            dev = g_cand - 1.0
            mag = np.abs(dev)
            g_cand = np.where(mag > 0.18, 1.0 + dev * (0.18 / np.maximum(mag, 1e-12)), g_cand)
            if np.all(np.isfinite(g_cand)):
                self._g_sp_f[:] = g_cand
                self.frontend._Sm_part_f[:] = self._Sm_part_init * g_cand[None, None, None, :]
                self.frontend._Sv_part_f[:] = self._Sv_part_init * g_cand[None, None, None, :]
                self.frontend._Svbp_part_f[:] = self._Sv_bp_part_init * g_cand[None, None, None, :]
                self.online_sp_updates += 1

        # Genuine leaky NLMS Adaptive Feedback Neutralization (AFN) residual tracking
        if self.online_fb_tracking_enabled and u_energy > 1e-4 and self._x_util_ema < 0.70 and self._corr_chunks >= 8:
            # Correlate residual x_ref_ctrl with u_prev_arr (or v_aux when active) to track F_hat_td drift
            drive_src = self._bg_v_aux if self.online_sp_tracking_enabled else u_prev_arr
            d_norm = float(np.sum(drive_src ** 2)) + 1e-5
            L_upd = min(self._L_fb, self.bg_chunk)
            x_res_arr = np.asarray(x_ref_ctrl, dtype=np.float64)
            grad = np.zeros_like(self._F_hat_td)
            for lag in range(L_upd):
                grad[:, :, lag] = (x_res_arr[:, lag:] @ drive_src[:, : self.bg_chunk - lag].T) / float(self.bg_chunk)
            F_cand = 0.995 * self._F_hat_td + 0.005 * self._F_hat_init + (self.online_fb_mu / d_norm) * grad
            f_init_norm = max(float(np.linalg.norm(self._F_hat_init)), 1e-12)
            if np.all(np.isfinite(F_cand)) and float(np.linalg.norm(F_cand - self._F_hat_init)) / f_init_norm <= 0.15:
                self._F_hat_td[:] = F_cand
                self._F_hat_rev[:] = self._F_hat_td[:, :, : self._L_fb_eff][:, :, ::-1].reshape(self.R, -1)
                _pmask = getattr(self.projector, "_mask", slice(None))
                self.projector._F_f[:] = np.fft.rfft(self._F_hat_td, n=self.projector.nfft, axis=2)[:, :, _pmask]
                self.online_fb_updates += 1

        # Spatial weights: base uniform or confidence-aware virtual sensing + safe amplification-only tail guard
        if self.confidence_vs_enabled:
            q_base = self._conf_prior.copy() * float(self.M_v)
        else:
            q_base = np.ones(self.M_v, dtype=np.float64)

        e_off_v = np.mean(d_virt_bp ** 2, axis=1)
        e_res_v = np.mean(e_virt_bp ** 2, axis=1)
        floor_v = max(float(np.median(e_off_v)) * 0.12, 1e-16)
        ratios_v = e_res_v / np.maximum(e_off_v, floor_v)
        self._ratio_ema_v = 0.88 * self._ratio_ema_v + 0.12 * np.clip(ratios_v, 0.0, 6.0)

        if self.safe_spatial_tail_enabled:
            # Persistent amplification-ONLY tail guard:
            # Completely transparent (q_inst == q_base) when no virtual point persistently amplifies
            # beyond +0.65 dB (EMA ratio > 1.16). Activates smoothly ONLY on genuine tonal/standing-wave
            # or secondary-path-mismatch hotspots (e.g. W05 hvac / MC043-MC045)!
            amp_excess = np.clip(self._ratio_ema_v - 1.16, 0.0, self.safe_tail_cap)
            q_inst = q_base * (1.0 + self.safe_tail_gain * amp_excess)
            max_ema = float(np.max(self._ratio_ema_v))
            # Check strictly public reference spectral crest (tonal standing waves are rank-deficient)
            x_f_pow = np.mean(np.abs(np.fft.rfft(x_ref_ctrl, axis=1)) ** 2, axis=0)
            tonal_crest = float(np.max(x_f_pow) / max(float(np.mean(x_f_pow)), 1e-18))
            tonal_mult = 2.0 if tonal_crest > 10.0 else 1.0
            if max_ema > 1.18:
                hot_ex = min(max_ema - 1.18, 3.5) * tonal_mult
                self.lam_rel = min(0.40, self.lam_rel * (1.0 + 14.0 * hot_ex))
                self.effort_pen = min(0.25, self.effort_pen * (1.0 + 24.0 * hot_ex))
        elif self.cvar_weight > 0.0:
            n_tail = max(1, int(np.ceil(self.cvar_alpha * self.M_v)))
            tail_idx = np.argsort(ratios_v)[-n_tail:]
            q_inst = q_base.copy()
            q_inst[tail_idx] += self.cvar_weight * float(self.M_v / n_tail)
        else:
            q_inst = q_base

        q_inst = q_inst / max(float(np.sum(q_inst)), 1e-12)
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

        # Robust Huber clipping on transient impulses before correlation accumulation
        if self.robust_huber_rls_enabled:
            cur_rms = float(np.sqrt(np.mean(dv_w ** 2)))
            if self._r_rms_ema <= 1e-12:
                self._r_rms_ema = cur_rms
            else:
                self._r_rms_ema = 0.94 * self._r_rms_ema + 0.06 * cur_rms
            lim = max(self.huber_clip_mult * self._r_rms_ema, 1e-6)
            if cur_rms > lim:
                scale_h = lim / cur_rms
                dv_w = dv_w * scale_h
                xf_w = xf_w * scale_h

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
            reg_base = (self.lam_rel + self.effort_pen) * tr_r0

            K_emb = np.zeros((C, C, nfft), dtype=np.float64)
            K_emb[:, :, 0] = R0
            K_emb[:, :, 1:L] = R_work[:, :, 1:L]
            K_emb[:, :, L + 1 :] = np.swapaxes(R_work[:, :, L - 1 : 0 : -1], 0, 1)
            K_f = np.fft.rfft(K_emb, axis=2)

            if self.freq_dep_reg_enabled:
                reg_vec_f = (self.lam_rel * self._freq_reg_profile + self.effort_pen) * tr_r0

                def _matvec(v: np.ndarray) -> np.ndarray:
                    vp = np.zeros((C, nfft), dtype=np.float64)
                    vp[:, :L] = v
                    vf = np.fft.rfft(vp, axis=1)
                    out_f = np.einsum("cdk,dk->ck", K_f, vf) + reg_vec_f[None, :] * vf
                    return np.fft.irfft(out_f, n=nfft, axis=1)[:, :L]
            else:
                def _matvec(v: np.ndarray) -> np.ndarray:
                    vp = np.zeros((C, nfft), dtype=np.float64)
                    vp[:, :L] = v
                    vf = np.fft.rfft(vp, axis=1)
                    return np.fft.irfft(np.einsum("cdk,dk->ck", K_f, vf), n=nfft, axis=1)[:, :L] + reg_base * v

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

            # Trust-region step limiter (prevents sudden weight jumps under non-stationary noise)
            if self.trust_region_step_enabled and self._update_idx >= 2:
                W_prev_2d = np.asarray(W_before, dtype=np.float64).reshape(C, L)
                dW = W_t - W_prev_2d
                n_prev = max(float(np.linalg.norm(W_prev_2d)), 1e-3)
                n_dW = float(np.linalg.norm(dW))
                max_step = self.max_rel_step_norm * n_prev
                if n_dW > max_step and n_dW > 1e-12:
                    W_t = W_prev_2d + dW * (max_step / n_dW)

            eigs = np.linalg.eigvalsh(np.asarray(R0, dtype=np.float64) + reg_base * np.eye(C))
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
                    np.asarray(self.W, dtype=np.float64),
                    timestamp_s,
                    self._update_idx,
                )
                self.W = W_safe.astype(self.dtype)

        if self.anti_windup_enabled and self._x_util_ema > thresh:
            excess = min(1.5, (self._x_util_ema - thresh) / (1.0 - thresh))
            damp = 1.0 / (1.0 + 3.0 * excess)
            backoff = max(0.82, 1.0 - 0.14 * excess)
            self.W = (backoff * (W_before + damp * (self.W - W_before))).astype(self.dtype)
        elif self.safe_spatial_tail_enabled and float(np.max(self._ratio_ema_v)) > 1.22:
            # Conservative tonal-hotspot damping when a virtual point persistently amplifies > +0.86 dB
            hot_ex = min(float(np.max(self._ratio_ema_v)) - 1.22, 2.5)
            damp_h = 1.0 / (1.0 + 2.5 * hot_ex)
            backoff_h = max(0.84, 1.0 - 0.10 * hot_ex)
            self.W = (backoff_h * (W_before + damp_h * (self.W - W_before))).astype(self.dtype)

        self.bg_update_times_us.append((time.perf_counter() - t_bg) * 1e6)


def build_m62_controller_variant(
    variant_name: str,
    cal: dict[str, Any],
    spk: SpeakerDigitalTwinV2,
    n_refs: int,
    eff_fb_gain: float,
    fs_hz: int = 4000,
    band_hz: tuple[float, float] = (80.0, 250.0),
    seed: int = 20261214,
) -> DualRateAntiWindupBlockRLSD:
    """Factory returning strictly paired frozen D.1 baseline or M6.2 ablation variant."""
    if variant_name == "A0_frozen_d1":
        return build_frozen_d1_controller(
            cal, spk, n_refs=n_refs, eff_fb_gain=eff_fb_gain,
            block_size_samples=1, fs_hz=fs_hz, band_hz=band_hz, seed=seed,
        )

    common = dict(
        S_hat_mon=cal["S_hat_mon"],
        S_hat_virt=cal.get("S_hat_virt_seq", cal.get("S_hat_virt")),
        F_hat_eff=cal["F_hat_ref_unit"] * eff_fb_gain,
        rmt_estimator=cal.get("rmt_estimator_seq", cal.get("rmt_estimator")),
        speaker_est=spk,
        n_refs=n_refs,
        fir_len_taps=64,
        block_size_samples=1,
        update_stride_samples=128,
        forgetting_beta=0.985,
        reg_lambda_rel=0.0035,
        effort_penalty_rel=0.001,
        cg_iters=8,
        cvar_tail_alpha=0.15,
        cvar_tail_weight=0.0,
        actuator_mode="state_space_excursion_qp",
        robust_x_ratio=0.90,
        robust_v_ratio=0.95,
        slew_penalty_lambda=0.05,
        anti_windup_enabled=True,
        anti_windup_gain=18.0,
        fs_hz=fs_hz,
        band_hz=band_hz,
        gamma_max=0.50,
        delta_mult=0.25,
        delta_add=0.005,
        seed=seed,
    )
    if variant_name == "A1_freq_dep_reg":
        c1 = dict(common)
        c1["cg_iters"] = 14
        return RobustMultiMechanismBlockRLSM6(
            **c1, freq_dep_reg_enabled=True, freq_reg_core_scale=0.50, freq_reg_edge_scale=2.2,
        )
    if variant_name == "A2_safe_spatial_tail":
        return RobustMultiMechanismBlockRLSM6(
            **common, safe_spatial_tail_enabled=True, safe_tail_gain=6.0, safe_tail_cap=5.0,
        )
    if variant_name == "A3_conf_virtual_sensing":
        return RobustMultiMechanismBlockRLSM6(**common, confidence_vs_enabled=True)
    if variant_name == "A4_online_sp_and_fb":
        return RobustMultiMechanismBlockRLSM6(
            **common, online_sp_tracking_enabled=True, online_fb_tracking_enabled=True,
        )
    if variant_name == "A5_m62_full_robust":
        c5 = dict(common)
        c5["cg_iters"] = 16
        c5["reg_lambda_rel"] = 0.0025
        c5["effort_penalty_rel"] = 0.0005
        return RobustMultiMechanismBlockRLSM6(
            **c5,
            freq_dep_reg_enabled=True,
            freq_reg_core_scale=0.50,
            freq_reg_edge_scale=2.2,
            safe_spatial_tail_enabled=True,
            safe_tail_gain=6.0,
            safe_tail_cap=5.0,
            confidence_vs_enabled=False,
            robust_huber_rls_enabled=True,
            huber_clip_mult=4.5,
            trust_region_step_enabled=False,
            online_sp_tracking_enabled=True,
            online_fb_tracking_enabled=False,
        )
    if variant_name == "A6_m62_extended_fir_robust":
        ext = dict(common)
        ext["fir_len_taps"] = 128
        ext["update_stride_samples"] = 128
        ext["forgetting_beta"] = 0.980
        ext["reg_lambda_rel"] = 0.0024
        ext["effort_penalty_rel"] = 0.0005
        ext["cg_iters"] = 20
        return RobustMultiMechanismBlockRLSM6(
            **ext,
            freq_dep_reg_enabled=True,
            freq_reg_core_scale=0.80,
            freq_reg_edge_scale=1.80,
            safe_spatial_tail_enabled=True,
            safe_tail_gain=7.5,
            safe_tail_cap=6.0,
            confidence_vs_enabled=False,
            robust_huber_rls_enabled=True,
            huber_clip_mult=4.5,
            trust_region_step_enabled=False,
            online_sp_tracking_enabled=True,
            online_fb_tracking_enabled=False,
        )
    raise ValueError(f"Unknown M6.2 controller variant: {variant_name!r}")


M62_VARIANTS: tuple[str, ...] = (
    "A0_frozen_d1",
    "A1_freq_dep_reg",
    "A2_safe_spatial_tail",
    "A3_conf_virtual_sensing",
    "A4_online_sp_and_fb",
    "A5_m62_full_robust",
    "A6_m62_extended_fir_robust",
)


def _load_non_sealed_subset(room_ids: list[str]) -> dict[str, RoomSpec]:
    """Load ONLY requested non-sealed rooms from DEV/VAL/C1/C2/D YAMLs."""
    assert_room_ids_allowed(room_ids)
    all_rooms: dict[str, RoomSpec] = {}
    for cfg_rel, key in (
        ("configs/rooms/benchmark_10_rooms.yaml", "rooms"),
        ("configs/rooms/phase_c1_rooms.yaml", "final_test_c1_rooms"),
        ("configs/rooms/phase_c2_rooms.yaml", "final_test_c2_rooms"),
    ):
        data = load_yaml_config(cfg_rel)[key]
        for rid, spec in data.items():
            dims = tuple(float(x) for x in spec["dimensions_m"])
            if "primary_aperture_m" in spec:
                ap = tuple(float(x) for x in spec["primary_aperture_m"])
            else:
                rel = spec["primary_aperture_rel"]
                ap = (dims[0] * float(rel[0]), dims[1] * float(rel[1]), dims[2] * float(rel[2]))
            all_rooms[rid] = RoomSpec(
                room_id=rid, name=str(spec["name"]), dimensions_m=dims,
                rt60_s=float(spec["rt60_s"]), primary_aperture_m=ap,
                held_out=bool(spec.get("held_out", True)),
            )
    pd_cfg = load_yaml_config("configs/rooms/phase_d_rooms.yaml")
    for spec in pd_cfg["final_test_d_rooms"]:
        rid = str(spec["id"])
        all_rooms[rid] = RoomSpec(
            room_id=rid, name=str(spec["name"]),
            dimensions_m=tuple(float(x) for x in spec["dimensions_m"]),
            rt60_s=float(spec["rt60_s"]),
            primary_aperture_m=tuple(float(x) for x in spec["primary_aperture_m"]),
            held_out=True,
        )
    return {rid: all_rooms[rid] for rid in room_ids}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


def run_m62_paired_ablations(
    output_dir: Path,
    smoke_mode: bool = False,
    fs_hz: int = 4000,
    ism_order: int = 8,
    duration_s: float = 14.0,
    eval_start_s: float = 6.0,
    master_seed: int = 20261214,
) -> dict[str, Any]:
    """
    Execute paired Track A M6.2 controller ablations against frozen D.1 (`A0_frozen_d1`)
    across non-sealed DEV/VAL/C1/C2/D rooms (specifically targeting `U01-U04`, `R07`, `V01`,
    and `W05 hvac`!).
    """
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    split_guard = SplitIsolationGuard(mode="m6_development")
    split_guard.install_hooks()
    try:
        room_list = (
            ["R03", "U01", "W05"]
            if smoke_mode
            else ["R03", "R07", "U01", "U02", "U03", "U04", "V01", "V03", "W01", "W05", "W06"]
        )
        rooms = _load_non_sealed_subset(room_list)
        spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10))

        base_wavs = {
            "traffic": _load_decimated_audio(DATA_DIR / "input" / "traffic_urban_noise_48k.wav", fs_hz),
            "karaoke": _load_decimated_audio(DATA_DIR / "input" / "karaoke_neighbor_48k.wav", fs_hz),
            "construction": _load_decimated_audio(DATA_DIR / "input" / "construction_site_48k.wav", fs_hz),
            "rain": _load_decimated_audio(DATA_DIR / "input" / "nature_rain_stream_48k.wav", fs_hz),
        }
        suite_by_rid = {
            "R03": "dev", "R07": "val",
            "U01": "regression_c1", "U02": "regression_c1", "U03": "regression_c1", "U04": "regression_c1",
            "V01": "regression_c2", "V02": "regression_c2", "V03": "regression_c2", "V04": "regression_c2",
            "W01": "regression_d", "W02": "regression_d", "W03": "regression_d",
            "W04": "regression_d", "W05": "regression_d", "W06": "regression_d",
        }
        split_audio: dict[str, dict[str, np.ndarray]] = {}
        cal_audio_by_suite: dict[str, np.ndarray] = {}
        for sp_key in sorted({suite_by_rid[r] for r in room_list}):
            aud_s, _ = _build_extended_noise_suite(base_wavs, fs_hz, sp_key, duration_s=max(16.0, duration_s + 2.0))
            split_audio[sp_key] = aud_s
            cal_audio_by_suite[sp_key] = _generate_split_independent_audio(
                base_wavs["traffic"], fs_hz,
                split_seed=stable_seed_sha256("m60_cal_stream", sp_key),
                duration_s=24.0, use_raw_for_regression=False,
            )

        grid_spec = {
            "wall_margin_m": 0.35,
            "control_grid_xy": [4, 3],
            "control_heights_m": [1.05, 1.45],
            "validation_grid_xy": [10, 10],
            "validation_heights_m": [0.90, 1.20, 1.55],
        }
        band_modal = (80.0, 250.0)
        eff_fb = 0.05 * (10.0 ** (-18.0 / 20.0))
        elec_delay_us = 300.0
        N_ep = int(round(duration_s * fs_hz))
        ev0 = int(round(eval_start_s * fs_hz))
        evaluator = EvaluatorC1(band_hz=band_modal)
        sos_bp = _design_modal_bandpass(fs_hz, band_hz=band_modal)

        variants = ("A0_frozen_d1", "A1_freq_dep_reg", "A2_safe_spatial_tail", "A5_m62_full_robust", "A6_m62_extended_fir_robust") if smoke_mode else M62_VARIANTS

        rows: list[dict[str, Any]] = []
        for rid, room in rooms.items():
            grids = build_spatial_point_sets(room, grid_spec)
            refs = generate_reference_mic_positions(room, n_refs=2)
            phys_mics = generate_physical_monitor_mics(room, n_mics=8)
            bars_6 = generate_m3_topology_positions(room, "boundary_frame_asym", 6)
            sc_6 = compute_ism_scene_rirs(
                room, bars_6, refs, grids.control_coords, grids.validation_coords,
                fs_sim=fs_hz, max_order=ism_order, rir_len_s=0.16, distributed_aperture=True,
            )
            mon_6 = compute_mon_scene_rirs(room, bars_6, phys_mics, fs_sim=fs_hz, max_order=ism_order, rir_len_s=0.16)
            # Identical commissioning realization tag as M6.0 so W05 hvac & U01-U04 are exact paired comparisons!
            sp_key = suite_by_rid[rid]
            audio_map = split_audio[sp_key]
            cal_audio = cal_audio_by_suite[sp_key]
            cal_6 = run_sequential_commissioning_d1(
                room, bars_6, grids.control_coords, sc_6, mon_6, spk, cal_audio,
                spe_method="M3_multisine_bayesian_rir",
                n_cal_points=24, electrical_delay_us=elec_delay_us, fs_hz=fs_hz,
                spe_probe_s_per_pt=3.1, band_hz=band_modal,
                replicate_tag=f"m60_{rid}_6b", ism_order=ism_order,
            )

            noises = ["traffic", "rain"]
            if rid in ("W05", "R03", "V01"):
                noises.append("hvac")
            if rid == "W05" and not smoke_mode:
                noises.append("transient_impact")

            for nc in noises:
                ep_seed = stable_seed_sha256("m60_ep", rid, "boundary_frame_asym", 6, nc)
                for vname in variants:
                    pl = AcousticStreamingPlant(
                        sc_6, mon_6, spk, audio_map[nc],
                        n_samples=N_ep, eval_start_sample=ev0,
                        electrical_delay_us=elec_delay_us, eff_fb_gain=eff_fb,
                        band_hz=band_modal, noise_seed=ep_seed,
                    )
                    ct = build_m62_controller_variant(
                        vname, cal_6, spk, n_refs=pl.R, eff_fb_gain=eff_fb,
                        fs_hz=fs_hz, band_hz=band_modal, seed=ep_seed + 17,
                    )
                    run_closed_loop_streaming_episode(pl, ct, block_size_samples=1)
                    priv = pl.export_private_state()
                    met = evaluator.observe(priv, eval_start_sample=ev0)
                    si_full = evaluate_full_episode_si_bounds(priv, spk, power_window_s=0.25, si_tolerance=1.0)
                    d_bp = signal.sosfilt(sos_bp, priv.d_eval_true, axis=1)[:, ev0:]
                    r_bp = signal.sosfilt(sos_bp, priv.p_res_eval_true, axis=1)[:, ev0:]
                    sp_aud = audit_spatial_zones_and_hotspots(
                        grids.validation_coords, room.dimensions_m,
                        np.mean(d_bp ** 2, axis=1), np.mean(r_bp ** 2, axis=1),
                    )
                    rows.append({
                        "room_id": rid,
                        "noise_type": nc,
                        "variant": vname,
                        "global_dl_db": round(float(met["global_energy_atten_db"]), 3),
                        "cov3_pct": round(float(met["coverage_ge_3db_pct"]), 2),
                        "cov6_pct": round(float(met["coverage_ge_6db_pct"]), 2),
                        "p05_signed_db": float(sp_aud["p05_signed_db"]),
                        "worst_p05_amp_db": round(float(met["worst_tail_5pct_amp_db"]), 3),
                        "cvar_5pct_db": float(sp_aud["cvar_5pct_worst_db"]),
                        "hotspot_gt_1db_pct": float(sp_aud["hotspot_gt_1db_volume_pct"]),
                        "max_v_peak_v": float(si_full["max_v_peak_v"]),
                        "max_x_peak_mm": float(si_full["max_x_peak_mm"]),
                        "within_full_episode_si_bounds": bool(si_full["within_full_episode_si_bounds"]),
                        "all_outputs_finite": bool(si_full["all_finite"]),
                        "min_mimo_gm_db": round(min((t["min_gm_db"] for t in ct.projector.trace), default=60.0), 2),
                    })
            print(f"[M6.2] Finished paired ablations for {rid} ({time.perf_counter() - t0:.1f}s)", flush=True)
            gc.collect()

        # Aggregate paired deltas vs A0_frozen_d1
        base_map = {(r["room_id"], r["noise_type"]): r for r in rows if r["variant"] == "A0_frozen_d1"}
        variant_summary: dict[str, Any] = {}
        for vname in variants:
            vrows = [r for r in rows if r["variant"] == vname]
            vtr = [r for r in vrows if r["noise_type"] == "traffic"]
            vc1 = [r for r in vtr if r["room_id"] in ("U01", "U02", "U03", "U04")]
            vw5_hvac = [r for r in vrows if r["room_id"] == "W05" and r["noise_type"] == "hvac"]
            vv1_tr = [r for r in vtr if r["room_id"] == "V01"]
            deltas_dl = [r["global_dl_db"] - base_map[(r["room_id"], r["noise_type"])]["global_dl_db"] for r in vtr]
            deltas_c6 = [r["cov6_pct"] - base_map[(r["room_id"], r["noise_type"])]["cov6_pct"] for r in vtr]
            variant_summary[vname] = {
                "n_episodes": len(vrows),
                "traffic_mean_dl_db": round(float(np.mean([r["global_dl_db"] for r in vtr])), 3),
                "traffic_mean_cov3_pct": round(float(np.mean([r["cov3_pct"] for r in vtr])), 2),
                "traffic_mean_cov6_pct": round(float(np.mean([r["cov6_pct"] for r in vtr])), 2),
                "delta_traffic_dl_vs_a0_db": round(float(np.mean(deltas_dl)), 3),
                "delta_traffic_cov6_vs_a0_pct": round(float(np.mean(deltas_c6)), 2),
                "u01_u04_traffic_cov6_pct": round(float(np.mean([r["cov6_pct"] for r in vc1])), 2) if vc1 else None,
                "w05_hvac_dl_db": vw5_hvac[0]["global_dl_db"] if vw5_hvac else None,
                "w05_hvac_p05_amp_db": vw5_hvac[0]["worst_p05_amp_db"] if vw5_hvac else None,
                "v01_traffic_dl_db": vv1_tr[0]["global_dl_db"] if vv1_tr else None,
                "worst_p05_amp_all_db": round(float(max(r["worst_p05_amp_db"] for r in vrows)), 3),
                "si_pass_all": bool(all(r["within_full_episode_si_bounds"] for r in vrows)),
                "all_finite": bool(all(r["all_outputs_finite"] for r in vrows)),
            }

        # Select winning candidate strictly by scientific criteria (SI pass + lowest worst_p05 <= 1.0 + highest cov6/dl)
        eligible = [
            (v, s) for v, s in variant_summary.items()
            if s["si_pass_all"] and s["all_finite"] and s["worst_p05_amp_all_db"] <= 1.0
        ]
        if eligible:
            best_variant, best_stats = max(
                eligible,
                key=lambda kv: (kv[1]["traffic_mean_cov6_pct"], kv[1]["traffic_mean_dl_db"]),
            )
        else:
            best_variant, best_stats = min(
                variant_summary.items(),
                key=lambda kv: (kv[1]["worst_p05_amp_all_db"], -kv[1]["traffic_mean_dl_db"]),
            )

        summary = {
            "milestone": "M6.2",
            "smoke_mode": bool(smoke_mode),
            "rooms_evaluated": room_list,
            "variants_evaluated": list(variants),
            "wall_time_s": round(time.perf_counter() - t0, 2),
            "variant_summary": variant_summary,
            "selected_candidate": best_variant,
            "selected_candidate_stats": best_stats,
        }

        _write_csv(output_dir / "m62_paired_ablation_results.csv", rows)
        save_json(summary, output_dir / "m62_summary.json")

        # Paired comparison bar chart
        fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), dpi=150)
        vnames = list(variants)
        x = np.arange(len(vnames))
        axes[0].bar(x, [variant_summary[v]["traffic_mean_dl_db"] for v in vnames], color="#3182ce")
        axes[0].set_title("Mean Traffic Attenuation (dB)")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(vnames, rotation=30, ha="right", fontsize=8)
        axes[0].grid(axis="y", alpha=0.25)

        axes[1].bar(x, [variant_summary[v]["traffic_mean_cov6_pct"] for v in vnames], color="#2f855a")
        axes[1].axhline(20.0, color="#c53030", linestyle="--", lw=1.2, label="Gate >= 20%")
        axes[1].set_title("Mean Traffic Coverage >= 6 dB (%)")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(vnames, rotation=30, ha="right", fontsize=8)
        axes[1].legend(fontsize=8)
        axes[1].grid(axis="y", alpha=0.25)

        axes[2].bar(x, [variant_summary[v]["worst_p05_amp_all_db"] for v in vnames], color="#dd6b20")
        axes[2].axhline(1.0, color="#c53030", linestyle="--", lw=1.2, label="Gate <= 1.0 dB")
        axes[2].set_title("Worst P05 Amplification Across All Episodes (dB)")
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(vnames, rotation=30, ha="right", fontsize=8)
        axes[2].legend(fontsize=8)
        axes[2].grid(axis="y", alpha=0.25)

        fig.suptitle("Track A — M6.2 Paired Controller Ablations vs Frozen D.1 Baseline", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(output_dir / "m62_paired_ablations.png")
        plt.close(fig)

        # Markdown report
        rep = [
            "# Track A — M6.2 Robust Controller Research & Paired Ablation Report",
            "",
            f"- **Rooms Evaluated (Non-Sealed Only):** `{', '.join(room_list)}`",
            f"- **Selected Best Candidate:** `{best_variant}`",
            f"- **Wall Time:** `{summary['wall_time_s']:.1f} s`",
            "",
            "## Paired Ablation Summary vs Frozen D.1 (`A0_frozen_d1`)",
            "",
            "| Variant | Traffic dL (dB) | Delta dL | Traffic Cov6 (%) | U01–U04 Cov6 (%) | W05 HVAC P05 Amp (dB) | V01 Traffic dL (dB) | Worst P05 All (dB) | Full SI OK |",
            "|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ]
        for v in variants:
            s = variant_summary[v]
            u_str = f"{s['u01_u04_traffic_cov6_pct']:.2f}%" if s["u01_u04_traffic_cov6_pct"] is not None else "—"
            w_str = f"{s['w05_hvac_p05_amp_db']:.3f}" if s["w05_hvac_p05_amp_db"] is not None else "—"
            v1_str = f"{s['v01_traffic_dl_db']:.3f}" if s["v01_traffic_dl_db"] is not None else "—"
            rep.append(
                f"| `{v}` | `{s['traffic_mean_dl_db']:.3f}` | `{s['delta_traffic_dl_vs_a0_db']:+.3f}` | `{s['traffic_mean_cov6_pct']:.2f}%` | `{u_str}` | `{w_str}` | `{v1_str}` | `{s['worst_p05_amp_all_db']:.3f}` | `{'PASS' if s['si_pass_all'] else 'FAIL'}` |"
            )
        (output_dir / "report_m62.md").write_text("\n".join(rep) + "\n", encoding="utf-8")

        export_split_audit(output_dir / "split_isolation_audit.json", split_guard)
        manifest = collect_run_manifest(
            seed=master_seed,
            config_paths=["configs/benchmarks/track_a_m6_gates.yaml", "configs/speakers/drivers.yaml"],
            eval_window={"duration_s": duration_s, "eval_start_s": eval_start_s, "rooms": room_list},
        )
        save_json(manifest, output_dir / "manifest.json")
        hashes = {
            p.name: _sha256_file(p)
            for p in sorted(output_dir.iterdir())
            if p.is_file() and p.name != "artifact_hashes.json"
        }
        save_json({"files_sha256": hashes}, output_dir / "artifact_hashes.json")
        return summary
    finally:
        split_guard.uninstall_hooks()
