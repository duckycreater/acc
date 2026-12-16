"""
paired_mc_controllers.py
AAS-Bar V5.0 Phase F (M1/M2) — Paired Monte Carlo Controllers (`A0..A6`),
Emulated Fixed-Point / Embedded Workload Profiling, and StandardResultRow Episode Runner.

Provenance & Selective Track A Rebinding:
  - Selectively ported from Track A M6 (`E:` read-only worktree, commit
    1d4dc78f0d2e2db5e17b491226f713f634421830):
      * `track_a_m62_controllers.py`: `RobustMultiMechanismBlockRLSM6`,
        `build_m62_controller_variant`, `M62_VARIANTS`
      * `track_a_m63_embedded.py`: `EmulatedFixedPointController`,
        `compute_exact_dsp_workload_and_memory`, `build_documented_mcu_dsp_comparison`
        (explicitly retaining `chipset_locked=False`, `HARDWARE_MCU_TIMING="NOT_VERIFIED"`)
      * `track_a_m6_diagnostics.py`: `build_frozen_d1_controller`
  - Rebound strictly to `src.phase_f.integrity.splits_f`,
    `src.phase_f.integrity.reporting_schema`, and
    `src.phase_f.control.kio_latency_controller` (with zero legacy split-guard
    or M6-gate imports).
  - Fixes `BUG-057` + `BUG-059` confounding by threading `K_io` (`block_size_samples`)
    and `io_delay_samples` uniformly across ALL variants `A0..A6`.
  - Zero hardcoded Windows drive/user path literals.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np

from src.dsp.causal_wiener_m4 import _design_modal_bandpass
from src.dsp.streaming_plant_c1 import AcousticStreamingPlant, MeasuredFrame
from src.dsp.streaming_scheduler_c2 import audit_spatial_zones_and_hotspots
from src.phase_f.control.kio_latency_controller import (
    KioStreamingEpisodeHarness,
    PhaseFCausalStreamingPlant,
    PhaseFDualRateBlockRLSBase,
)
from src.phase_f.integrity.reporting_schema import (
    BenchmarkTier,
    StandardResultRow,
)
from src.phase_f.integrity.splits_f import assert_room_ids_allowed
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
HARDWARE_MCU_TIMING: str = "NOT_VERIFIED"

M62_VARIANTS: tuple[str, ...] = (
    "A0_frozen_d1",
    "A1_freq_dep_reg",
    "A2_safe_spatial_tail",
    "A3_conf_virtual_sensing",
    "A4_online_sp_and_fb",
    "A5_m62_full_robust",
    "A6_m62_extended_fir_robust",
)


def _current_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


class RobustMultiMechanismBlockRLSM6(PhaseFDualRateBlockRLSBase):
    """
    Strictly causal, zero-oracle robust controller selectively ported from Track A M6.2
    extending `PhaseFDualRateBlockRLSBase` with toggleable M6.2 mechanisms and full
    `K_io in {1, 2, 4, 8, 16}` / `io_delay_samples` decoupling:
      1. Frequency-dependent raised-cosine regularization `lambda(f)`
      2. Amplification-gated, soft-capped robust spatial tail guard
      3. Confidence-aware virtual sensing prior
      4. Actuator-state-aware constrained filtered-X + anti-windup
      5. Robust Huber/outlier-clipped Block-RLS updates
      6. Gated online secondary-path (`S_hat_mon`) & feedback (`F_hat_eff`) tracking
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
        self._vp_conf_arg = virtual_point_confidence
        self.robust_huber_rls_enabled = bool(robust_huber_rls_enabled)
        self.huber_clip_mult = float(huber_clip_mult)
        self.trust_region_step_enabled = bool(trust_region_step_enabled)
        self.max_rel_step_norm = float(max_rel_step_norm)
        self.online_sp_tracking_enabled = bool(online_sp_tracking_enabled)
        self.online_sp_mu = float(online_sp_mu)
        self.online_fb_tracking_enabled = bool(online_fb_tracking_enabled)
        self.online_fb_mu = float(online_fb_mu)

        self.band_hz = tuple(kwargs.get("band_hz", (80.0, 250.0)))
        self._seed_m6 = int(kwargs.get("seed", 20261214))
        self._F_hat_arg = kwargs.get("F_hat_eff", args[2] if len(args) > 2 else None)

        super().__init__(*args, **kwargs)

        # Build smooth raised-cosine frequency-dependent regularization profile on RLS FFT grid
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

        if virtual_point_confidence is not None and len(virtual_point_confidence) == self.M_v:
            conf = np.clip(np.asarray(virtual_point_confidence, dtype=np.float64), 0.20, 1.0)
        else:
            s_norm = np.sqrt(np.mean(np.asarray(self.frontend.S_hat_virt, dtype=np.float64) ** 2, axis=(1, 2)))
            s_med_v = max(float(np.median(s_norm)), 1e-12)
            ratio_v = s_norm / s_med_v
            conf = np.clip(1.0 / (1.0 + 0.35 * (np.log(np.clip(ratio_v, 0.2, 5.0)) ** 2)), 0.35, 1.0)
        self._conf_prior = conf / float(np.sum(conf))

        self._Sm_part_init = self.frontend._Sm_part_f.copy()
        self._Sv_part_init = self.frontend._Sv_part_f.copy()
        self._Sv_bp_part_init = self.frontend._Svbp_part_f.copy()
        f_init = (
            self._F_hat_arg
            if self._F_hat_arg is not None
            else np.zeros((self.R, self.B, 16), dtype=np.float64)
        )
        self._F_hat_init = np.asarray(f_init, dtype=np.float64).copy()
        self._L_fb = int(self._F_hat_init.shape[2])
        self._L_fb_eff = min(self._L_fb, 128)
        self._F_f_init = self.projector._F_f.copy()
        self._v_aux_rms = 0.015
        self._aux_rng = np.random.default_rng(self._seed_m6 + 9001)
        self._aux_pool = self._aux_rng.standard_normal((self.B, 4096)) * self._v_aux_rms
        self.reset()

    def reset(self) -> None:
        super().reset()
        self._r_rms_ema = 0.0
        self._ratio_ema_v = np.ones(self.M_v, dtype=np.float64)
        self._aux_ptr = 0
        self._bg_v_aux = np.zeros((self.B, self.bg_chunk), dtype=np.float64)
        self.online_sp_updates = 0
        self.online_fb_updates = 0
        if hasattr(self, "_Sm_part_init"):
            self.frontend._Sm_part_f[:] = self._Sm_part_init
            self.frontend._Sv_part_f[:] = self._Sv_part_init
            self.frontend._Svbp_part_f[:] = self._Sv_bp_part_init
            self.projector._F_f[:] = self._F_f_init
            self._F_hat_td = self._F_hat_init.copy()
            self._F_hat_rev = np.ascontiguousarray(
                self._F_hat_td[:, :, : self._L_fb_eff][:, :, ::-1].reshape(self.R, -1),
                dtype=np.float64,
            )
            self._g_sp_f = np.ones(self.frontend._n_bins, dtype=np.complex128)
            self._u_fb_hist = np.zeros((self.B, max(self._L_fb_eff, 1)), dtype=np.float64)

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
            s_base = self._samples_seen - K
            for j in range(K):
                self._bg_v_aux[:, (s_base + j) % self.bg_chunk] = (u_cand - u_next)[:, j]
            u_next = u_cand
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
            self._ratio_ema_v[:] = 1.0
            self.effort_pen = self._base_effort_pen
            self.lam_rel = self._base_lam_rel
            self.bg_update_times_us.append((time.perf_counter() - t_bg) * 1e6)
            return np.zeros_like(W_snapshot, dtype=self.dtype), True, {"updated_weights": True, "in_bypass": True}

        u_prev_arr = np.asarray(bg_u_prev, dtype=np.float64)
        u_energy = float(np.mean(u_prev_arr ** 2))

        # Auxiliary-Noise Frequency-Domain NLMS online secondary-path tracking
        if self.online_sp_tracking_enabled and u_energy > 1e-4 and self._x_util_ema < 0.70 and self._corr_chunks >= 8:
            p_mon_arr = np.asarray(bg_p, dtype=np.float64)
            nfft_fe = self.frontend._nfft
            P_f = np.fft.rfft(p_mon_arr, n=nfft_fe, axis=1)
            V_f = np.fft.rfft(self._bg_v_aux, n=nfft_fe, axis=1)
            Sm0 = self._Sm_part_init[:, :, 0, :]
            Yv_f = np.einsum("ebk,bk->ek", Sm0, V_f)
            E_id_f = P_f - self._g_sp_f[None, :] * Yv_f
            num_f = np.sum(E_id_f * Yv_f.conj(), axis=0)
            den_f = np.sum(np.abs(Yv_f) ** 2, axis=0) + 1e-6
            g_cand = 0.992 * self._g_sp_f + 0.008 * 1.0 + self.online_sp_mu * (num_f / den_f)
            dev = g_cand - 1.0
            mag = np.abs(dev)
            g_cand = np.where(mag > 0.18, 1.0 + dev * (0.18 / np.maximum(mag, 1e-12)), g_cand)
            if np.all(np.isfinite(g_cand)):
                self._g_sp_f[:] = g_cand
                self.frontend._Sm_part_f[:] = self._Sm_part_init * g_cand[None, None, None, :]
                self.frontend._Sv_part_f[:] = self._Sv_part_init * g_cand[None, None, None, :]
                self.frontend._Svbp_part_f[:] = self._Sv_bp_part_init * g_cand[None, None, None, :]
                self.online_sp_updates += 1

        # Leaky NLMS Adaptive Feedback Neutralization residual tracking
        if self.online_fb_tracking_enabled and u_energy > 1e-4 and self._x_util_ema < 0.70 and self._corr_chunks >= 8:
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
            amp_excess = np.clip(self._ratio_ema_v - 1.16, 0.0, self.safe_tail_cap)
            q_inst = q_base * (1.0 + self.safe_tail_gain * amp_excess)
            max_ema = float(np.max(self._ratio_ema_v))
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

        self._xf_ring[:, :, : self.L_w] = self._xf_ring[:, :, self.L_w :]
        self._xf_ring[:, :, self.L_w :] = xf_blk.astype(self.dtype)
        self._dv_accum[:] = d_virt_bp.astype(self.dtype)

        L = self.L_w
        nfft = self._nfft_rls
        C = self.C
        w_sqrt = np.sqrt(self._q_virt * self.M_v)[:, None, None]
        xf_w = np.asarray(self._xf_ring, dtype=np.float64) * w_sqrt
        dv_w = np.asarray(self._dv_accum, dtype=np.float64) * np.sqrt(self._q_virt * self.M_v)[:, None]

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
        updated_weights = False
        W_out = np.asarray(W_snapshot, dtype=self.dtype).copy()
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

            if self.trust_region_step_enabled and self._update_idx >= 2:
                W_prev_2d = np.asarray(W_snapshot, dtype=np.float64).reshape(C, L)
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
                    np.asarray(W_snapshot, dtype=np.float64),
                    timestamp_s,
                    self._update_idx,
                )
                W_out = W_safe.astype(self.dtype)
                updated_weights = True

        self.bg_update_times_us.append((time.perf_counter() - t_bg) * 1e6)
        return W_out, False, {"updated_weights": updated_weights, "in_bypass": False}

    def _run_background_chunk(self, timestamp_s: float) -> None:
        W_before = self.W.copy()
        super()._run_background_chunk(timestamp_s)
        if (not self._in_bypass) and (not (self.anti_windup_enabled and self._x_util_ema > 0.72)):
            if self.safe_spatial_tail_enabled and float(np.max(self._ratio_ema_v)) > 1.22:
                hot_ex = min(float(np.max(self._ratio_ema_v)) - 1.22, 2.5)
                damp_h = 1.0 / (1.0 + 2.5 * hot_ex)
                backoff_h = max(0.84, 1.0 - 0.10 * hot_ex)
                self.W = (backoff_h * (W_before + damp_h * (self.W - W_before))).astype(self.dtype)


class EmulatedFixedPointController(PhaseFDualRateBlockRLSBase):
    """
    Emulates Q1.15 weight/I/O quantization with Q1.31 MAC accumulation and dynamic block
    scaling (selectively ported from Track A `track_a_m63_embedded.py`).
    """

    def __init__(self, *args: Any, weight_bits: int = 16, io_bits: int = 16, **kwargs: Any):
        self.weight_bits = int(weight_bits)
        self.io_bits = int(io_bits)
        super().__init__(*args, **kwargs)

    @staticmethod
    def _quantize_symmetric(x: np.ndarray, bits: int, full_scale: float) -> np.ndarray:
        levels = float((1 << (bits - 1)) - 1)
        fs = max(float(full_scale), 1e-9)
        q = np.round(np.clip(x / fs, -1.0, 1.0) * levels) / levels
        return q * fs

    def _run_background_chunk(self, timestamp_s: float) -> None:
        super()._run_background_chunk(timestamp_s)
        w_max = max(float(np.max(np.abs(self.W))), 1e-4)
        self.W = self._quantize_symmetric(self.W, self.weight_bits, w_max).astype(self.dtype)

    def _fg_step_core(self, frame: MeasuredFrame) -> np.ndarray:
        q_frame = MeasuredFrame(
            sample_start=frame.sample_start,
            sample_count=frame.sample_count,
            timestamp_s=frame.timestamp_s,
            fs_hz=frame.fs_hz,
            x_ref_meas=self._quantize_symmetric(frame.x_ref_meas, self.io_bits, 2.0),
            p_mon_meas=self._quantize_symmetric(frame.p_mon_meas, self.io_bits, 2.0),
            u_applied_prev=self._quantize_symmetric(frame.u_applied_prev, self.io_bits, 16.0),
        )
        u_cmd = super()._fg_step_core(q_frame)
        return self._quantize_symmetric(u_cmd, self.io_bits, 16.0)


def build_frozen_d1_controller(
    cal: dict[str, Any],
    speaker: SpeakerDigitalTwinV2,
    n_refs: int,
    eff_fb_gain: float,
    *,
    block_size_samples: int = 1,
    io_delay_samples: int | None = None,
    fir_len_taps: int = 64,
    update_stride_samples: int = 128,
    gamma_max: float = 0.50,
    delta_mult: float = 0.25,
    delta_add: float = 0.005,
    fs_hz: int = 4000,
    band_hz: tuple[float, float] = (80.0, 250.0),
    seed: int = 20261212,
    record_trace: bool = False,
    **extra_kwargs: Any,
) -> PhaseFDualRateBlockRLSBase:
    """Instantiate `PhaseFDualRateBlockRLSBase` with frozen D.1 Track A hyperparameters."""
    s_virt = cal.get("S_hat_virt_seq", cal.get("S_hat_virt"))
    rmt = cal.get("rmt_estimator_seq", cal.get("rmt_estimator"))
    return PhaseFDualRateBlockRLSBase(
        S_hat_mon=cal["S_hat_mon"],
        S_hat_virt=s_virt,
        F_hat_eff=eff_fb_gain * cal["F_hat_ref_unit"],
        rmt_estimator=rmt,
        speaker_est=speaker,
        n_refs=n_refs,
        fir_len_taps=fir_len_taps,
        block_size_samples=block_size_samples,
        io_delay_samples=io_delay_samples,
        update_stride_samples=update_stride_samples,
        forgetting_beta=0.985,
        reg_lambda_rel=0.0035,
        effort_penalty_rel=1.0e-3,
        cg_iters=6,
        cvar_tail_alpha=0.15,
        cvar_tail_weight=0.0,
        actuator_mode="state_space_excursion_qp",
        robust_x_ratio=0.90,
        robust_v_ratio=0.95,
        slew_penalty_lambda=0.05,
        fs_hz=fs_hz,
        band_hz=band_hz,
        gamma_max=gamma_max,
        delta_mult=delta_mult,
        delta_add=delta_add,
        anti_windup_enabled=True,
        anti_windup_gain=18.0,
        record_trace=record_trace,
        seed=seed,
        **extra_kwargs,
    )


def build_m62_controller_variant(
    variant_name: str,
    cal: dict[str, Any],
    spk: SpeakerDigitalTwinV2,
    n_refs: int,
    eff_fb_gain: float,
    fs_hz: int = 4000,
    band_hz: tuple[float, float] = (80.0, 250.0),
    seed: int = 20261214,
    *,
    block_size_samples: int = 1,
    io_delay_samples: int | None = None,
    **overrides: Any,
) -> PhaseFDualRateBlockRLSBase:
    """
    Factory returning strictly paired frozen D.1 (`A0_frozen_d1`), M6.2 variants (`A1..A6`),
    or `fixed_q15_q31_emulated`, with explicit `block_size_samples` (`K_io`) and
    `io_delay_samples` support.
    """
    if variant_name == "A0_frozen_d1":
        return build_frozen_d1_controller(
            cal,
            spk,
            n_refs=n_refs,
            eff_fb_gain=eff_fb_gain,
            block_size_samples=block_size_samples,
            io_delay_samples=io_delay_samples,
            fs_hz=fs_hz,
            band_hz=band_hz,
            seed=seed,
            **overrides,
        )

    common: dict[str, Any] = dict(
        S_hat_mon=cal["S_hat_mon"],
        S_hat_virt=cal.get("S_hat_virt_seq", cal.get("S_hat_virt")),
        F_hat_eff=cal["F_hat_ref_unit"] * eff_fb_gain,
        rmt_estimator=cal.get("rmt_estimator_seq", cal.get("rmt_estimator")),
        speaker_est=spk,
        n_refs=n_refs,
        fir_len_taps=64,
        block_size_samples=int(block_size_samples),
        io_delay_samples=io_delay_samples,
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

    if variant_name == "fixed_q15_q31_emulated":
        cfg = {**common, "cg_iters": 6, "dtype_str": "float32", "compact_ram": True, **overrides}
        return EmulatedFixedPointController(**cfg)

    if variant_name == "A1_freq_dep_reg":
        c1 = {**common, "cg_iters": 14, **overrides}
        return RobustMultiMechanismBlockRLSM6(
            **c1, freq_dep_reg_enabled=True, freq_reg_core_scale=0.50, freq_reg_edge_scale=2.2
        )
    if variant_name == "A2_safe_spatial_tail":
        c2 = {**common, **overrides}
        return RobustMultiMechanismBlockRLSM6(
            **c2, safe_spatial_tail_enabled=True, safe_tail_gain=6.0, safe_tail_cap=5.0
        )
    if variant_name == "A3_conf_virtual_sensing":
        c3 = {**common, **overrides}
        return RobustMultiMechanismBlockRLSM6(**c3, confidence_vs_enabled=True)
    if variant_name == "A4_online_sp_and_fb":
        c4 = {**common, **overrides}
        return RobustMultiMechanismBlockRLSM6(
            **c4, online_sp_tracking_enabled=True, online_fb_tracking_enabled=True
        )
    if variant_name == "A5_m62_full_robust":
        c5 = {
            **common,
            "cg_iters": 16,
            "reg_lambda_rel": 0.0025,
            "effort_penalty_rel": 0.0005,
            **overrides,
        }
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
        ext = {
            **common,
            "fir_len_taps": 128,
            "update_stride_samples": 128,
            "forgetting_beta": 0.980,
            "reg_lambda_rel": 0.0024,
            "effort_penalty_rel": 0.0005,
            "cg_iters": 20,
            **overrides,
        }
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


def compute_exact_dsp_workload_and_memory(
    B: int = 6,
    R: int = 2,
    E: int = 8,
    M_v: int = 24,
    L_w: int = 64,
    L_rir: int = 640,
    L_rmt: int = 64,
    fs_hz: int = 4000,
    k_io: int = 1,
    bg_chunk: int = 64,
    update_stride: int = 128,
    cg_iters: int = 6,
    nfft_rls: int = 128,
    nfft_proj: int = 1024,
    bytes_per_elem: int = 4,
    partitioned_conv: bool = True,
) -> dict[str, Any]:
    """
    Exact analytical arithmetic & memory accounting for the dual-rate DSP architecture.
    Selectively ported from Track A `track_a_m63_embedded.py` with `k_io` latency ledger.
    """
    C = B * R
    fg_biquad_macs = R * 2 * 5
    fg_fir_macs = B * R * L_w
    fg_fb_macs = R * B * 64
    fg_qp_ops = B * 28
    fg_macs_per_sample = fg_biquad_macs + fg_fir_macs + fg_fb_macs + fg_qp_ops
    fg_mmacs_per_s = (fg_macs_per_sample * fs_hz) / 1e6

    if partitioned_conv:
        n_part = int(np.ceil(L_rir / float(bg_chunk)))
        fft128_ops = int(2.5 * 128 * np.log2(128))
        bg_smon_ops = B * fft128_ops + E * B * n_part * 65 * 4 + E * fft128_ops
        bg_rmt_ops = E * fft128_ops + M_v * E * 1 * 65 * 4 + M_v * fft128_ops
        bg_fx_ops = R * fft128_ops + M_v * C * n_part * 65 * 4 + M_v * C * fft128_ops
    else:
        bg_smon_ops = bg_chunk * E * B * L_rir
        bg_rmt_ops = bg_chunk * M_v * E * L_rmt
        bg_fx_ops = bg_chunk * M_v * C * L_rir

    fft_rls_ops = int(2.5 * nfft_rls * np.log2(nfft_rls))
    n_bins_rls = nfft_rls // 2 + 1
    bg_corr_ops = (
        (2 * M_v * C + M_v) * fft_rls_ops
        + (M_v * C * C + M_v * C) * n_bins_rls * 4
        + (C * C + C) * fft_rls_ops
    )

    upd_rate_ratio = float(bg_chunk) / float(update_stride)
    cg_matvec_ops = C * fft_rls_ops + C * C * n_bins_rls * 4 + C * fft_rls_ops + 3 * C * L_w
    bg_cg_ops_per_update = C * C * fft_rls_ops + cg_iters * (cg_matvec_ops + 5 * C * L_w)
    fft_proj_ops = int(2.5 * nfft_proj * np.log2(nfft_proj))
    bg_proj_ops_per_update = (B * R) * fft_proj_ops + (nfft_proj // 2 + 1) * (R * B * R * 4 + 120)

    bg_ops_per_update = int(
        (bg_smon_ops + bg_rmt_ops + bg_fx_ops + bg_corr_ops) / upd_rate_ratio
        + bg_cg_ops_per_update
        + bg_proj_ops_per_update
    )
    bg_updates_per_s = float(fs_hz) / float(update_stride)
    bg_mmacs_per_s = (bg_ops_per_update * bg_updates_per_s) / 1e6
    total_mmacs_per_s = fg_mmacs_per_s + bg_mmacs_per_s

    bpe = int(bytes_per_elem)
    n_elems_persist = (
        2 * B * R * L_w
        + E * B * L_rir
        + M_v * B * L_rir
        + R * B * 64
        + M_v * E * L_rmt
        + C * C * L_w
        + C * L_w
        + M_v * C * (2 * L_w)
        + (R + E + B) * bg_chunk * 2
        + B * 16
    )
    n_bytes_scratch = max(
        M_v * C * n_bins_rls * (2 * bpe) * 2,
        C * C * n_bins_rls * (2 * bpe) + C * nfft_rls * bpe * 4,
        (B * R + R * R) * (nfft_proj // 2 + 1) * (2 * bpe),
    )
    persistent_kb = (n_elems_persist * bpe) / 1024.0
    scratch_kb = n_bytes_scratch / 1024.0

    dma_rx_ms = 1000.0 * float(max(k_io, 1)) / float(fs_hz)
    latency_ledger_ms = {
        "adc_analog_and_antialias_ms": 0.10,
        "tdm_dma_rx_frame_ms": round(dma_rx_ms, 4),
        "fg_isr_compute_budget_ms": 0.08,
        "dac_and_reconstruction_ms": 0.12,
        "total_electronic_io_ms": round(0.10 + dma_rx_ms + 0.08 + 0.12, 4),
        "note_bg_update_period_ms": round(1000.0 * update_stride / float(fs_hz), 2),
        "note_bg_does_not_add_fg_path_latency": True,
    }

    return {
        "k_io_samples": int(k_io),
        "precision_bytes_per_elem": bpe,
        "partitioned_convolution": bool(partitioned_conv),
        "fg_macs_per_sample": int(fg_macs_per_sample),
        "fg_mmacs_per_s": round(fg_mmacs_per_s, 3),
        "fg_deadline_us": round(1e6 * float(max(k_io, 1)) / float(fs_hz), 1),
        "bg_ops_per_update": int(bg_ops_per_update),
        "bg_mmacs_per_s": round(bg_mmacs_per_s, 3),
        "bg_deadline_ms": round(1000.0 * update_stride / float(fs_hz), 2),
        "total_mmacs_per_s": round(total_mmacs_per_s, 3),
        "persistent_sram_kb": round(persistent_kb, 2),
        "peak_scratch_sram_kb": round(scratch_kb, 2),
        "total_sram_kb": round(persistent_kb + scratch_kb, 2),
        "latency_ledger_ms": latency_ledger_ms,
        "chipset_locked": False,
        "hardware_timing_status": HARDWARE_MCU_TIMING,
    }


def build_documented_mcu_dsp_comparison(workload_fp32_part: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Compare candidate MCU/DSP families using documented manufacturer specifications WITHOUT
    locking a final chipset (`chipset_locked=False`, `HARDWARE_MCU_TIMING=NOT_VERIFIED`).
    """
    fg_mmacs = float(workload_fp32_part["fg_mmacs_per_s"])
    bg_mmacs = float(workload_fp32_part["bg_mmacs_per_s"])
    tot_mmacs = float(workload_fp32_part["total_mmacs_per_s"])
    tot_sram_kb = float(workload_fp32_part["total_sram_kb"])

    candidates = [
        {
            "family": "STMicroelectronics STM32H743 / H753 (Cortex-M7)",
            "isa_and_simd": "ARMv7E-M, DP-FPU (scalar FP32/FP64), DSP SIMD (16-bit)",
            "clock_mhz": 480,
            "onchip_sram_kb": 1024,
            "conservative_eff_fp32_mmacs": 180.0,
            "spec_reference": "ST DS12110 Rev 10 (480 MHz, 1 MB SRAM, 1027 DMIPS)",
        },
        {
            "family": "NXP i.MX RT1170 (Cortex-M7 + Cortex-M4 dual-core)",
            "isa_and_simd": "Dual-core: M7 @ 1 GHz (FG/BG) + M4 @ 400 MHz (I/O & watchdog), DP-FPU",
            "clock_mhz": 1000,
            "onchip_sram_kb": 2048,
            "conservative_eff_fp32_mmacs": 420.0,
            "spec_reference": "NXP IMXRT1170CEC Rev 3 (1 GHz M7 + 400 MHz M4, 2 MB OCRAM)",
        },
        {
            "family": "Analog Devices ADSP-21569 (SHARC+ DSP)",
            "isa_and_simd": "32/40-bit IEEE FP SIMD dual-MAC + hardware FIR/IIR/FFT accelerators",
            "clock_mhz": 1000,
            "onchip_sram_kb": 1664,
            "conservative_eff_fp32_mmacs": 1200.0,
            "spec_reference": "ADI ADSP-21569 Datasheet Rev B (1 GHz SHARC+, 1.6 MB L1/L2 SRAM)",
        },
        {
            "family": "TI TMS320C6748 / AM2732 (C66x / C674x Floating-Point DSP)",
            "isa_and_simd": "VLIW 8-way floating-point DSP, native FP32/FP64 SIMD MACs",
            "clock_mhz": 456,
            "onchip_sram_kb": 448,
            "conservative_eff_fp32_mmacs": 700.0,
            "spec_reference": "TI SPRS590G (456 MHz C6748, 3648 MIPS / 2746 MFLOPS peak, 448 KB L1/L2/shared)",
        },
        {
            "family": "XMOS xcore.ai (XU316) Multicore Audio DSP",
            "isa_and_simd": "16 hardware logical cores, deterministic zero-jitter ISR, VPU 32-bit/16-bit",
            "clock_mhz": 600,
            "onchip_sram_kb": 1024,
            "conservative_eff_fp32_mmacs": 350.0,
            "spec_reference": "XMOS XU316-1024 Datasheet (600 MHz, 1 MB SRAM, deterministic TDM/I2S)",
        },
    ]

    rows: list[dict[str, Any]] = []
    for c in candidates:
        sram_util = 100.0 * tot_sram_kb / float(c["onchip_sram_kb"])
        cpu_util = 100.0 * tot_mmacs / float(c["conservative_eff_fp32_mmacs"])
        fg_util = 100.0 * fg_mmacs / float(c["conservative_eff_fp32_mmacs"])
        bg_util = 100.0 * bg_mmacs / float(c["conservative_eff_fp32_mmacs"])
        feasible = bool(sram_util <= 75.0 and cpu_util <= 65.0)
        rows.append({
            **c,
            "projected_sram_util_pct": round(sram_util, 1),
            "projected_fg_cpu_pct": round(fg_util, 2),
            "projected_bg_cpu_pct": round(bg_util, 2),
            "projected_total_cpu_pct": round(cpu_util, 1),
            "headroom_status": (
                "COMFORTABLE"
                if feasible
                else ("TIGHT_SRAM_OR_CPU" if sram_util <= 95.0 and cpu_util <= 90.0 else "INSUFFICIENT")
            ),
            "chipset_locked": False,
            "hardware_timing_status": HARDWARE_MCU_TIMING,
            "hardware_timing_note": "NOT_VERIFIED (cycle-model projection from datasheet)",
        })
    return rows


def run_paired_controller_episode(
    plant: AcousticStreamingPlant,
    controller_variant: str | Any,
    K_io: int = 1,
    *,
    cal: dict[str, Any] | None = None,
    speaker_nom: SpeakerDigitalTwinV2 | None = None,
    speaker_true: SpeakerDigitalTwinV2 | None = None,
    eff_fb_gain: float = 0.0062946,
    io_delay_samples: int | None = None,
    band_hz: tuple[float, float] = (80.0, 250.0),
    eval_coords: np.ndarray | None = None,
    room_dims: tuple[float, float, float] | None = None,
    p_orig_A: np.ndarray | None = None,
    q_weights: np.ndarray | None = None,
    oracle_a1_bands_db: dict[str, float] | None = None,
    architecture_id: str = "boundary_frame_asym_6B",
    physical_model_version: str = "phase_f_v5.0",
    dataset_split: str = "PF_DEV",
    room_id: str | None = None,
    disturbance_realization_id: str = "dist_00",
    disturbance_sha256: str | None = None,
    solver_config_id: str = "dual_rate_block_rls",
    evaluation_protocol_version: str = "phase_f_v5.0",
    git_commit_sha: str | None = None,
    seed: int = 20261214,
    use_heapq_scheduler: bool = False,
    bg_deadline_ms: float = 16.0,
    controller_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Execute a paired closed-loop controller episode on `plant` at explicit `K_io` (`block_size_samples`)
    and `io_delay_samples`, returning full EXP-01 metrics + validated `StandardResultRow` objects.

    `controller_variant` may be a variant name string (`"A0_frozen_d1"`, `"A6_m62_extended_fir_robust"`,
    `"fixed_q15_q31_emulated"`, etc.) or an already-instantiated controller object.
    """
    rid = room_id or getattr(plant, "room_id", "UNSPECIFIED")
    if rid and rid != "UNSPECIFIED":
        assert_room_ids_allowed([rid])

    K = int(max(K_io, 1))
    eff_io_delay = K if io_delay_samples is None else int(io_delay_samples)

    if isinstance(controller_variant, str):
        if cal is None or speaker_nom is None:
            raise ValueError(
                "When `controller_variant` is a string name, `cal` and `speaker_nom` must be provided."
            )
        variant_name = controller_variant
        ctrl = build_m62_controller_variant(
            variant_name,
            cal=cal,
            spk=speaker_nom,
            n_refs=plant.R,
            eff_fb_gain=eff_fb_gain,
            fs_hz=plant.fs_hz,
            band_hz=band_hz,
            seed=seed,
            block_size_samples=K,
            io_delay_samples=eff_io_delay,
            **(controller_overrides or {}),
        )
    else:
        ctrl = controller_variant
        variant_name = getattr(ctrl, "__class__", type(ctrl)).__name__

    spk_si = speaker_true if speaker_true is not None else speaker_nom
    if spk_si is None:
        spk_si = plant._actuator.speaker

    harness = KioStreamingEpisodeHarness(band_hz=band_hz)
    ep = harness.run_episode(
        plant=plant,
        controller=ctrl,
        speaker=spk_si,
        block_size_samples=K,
        io_delay_samples=eff_io_delay,
        eval_coords=eval_coords,
        room_dims=room_dims,
        p_orig_A_eval=p_orig_A,
        q_weights=q_weights,
        oracle_a1_bands_db=oracle_a1_bands_db,
        use_heapq_scheduler=use_heapq_scheduler,
        bg_deadline_ms=bg_deadline_ms,
    )

    priv = ep["private_state"]
    si_full = ep["si_bounds"]
    met = ep["eval_c1"]
    abc = ep["abc_metrics"]
    ev0 = min(int(plant.eval_start_sample), max(priv.n_samples_run - 1, 0))
    fs_hz = int(priv.fs_hz)

    dims = room_dims if room_dims is not None else (4.2, 3.5, 2.8)
    M_e = priv.d_eval_true.shape[0]
    if eval_coords is None or eval_coords.shape[0] != M_e:
        coords = np.column_stack([
            np.linspace(0.5, dims[0] - 0.5, M_e),
            np.full(M_e, 0.5 * dims[1]),
            np.full(M_e, 1.2),
        ])
    else:
        coords = np.asarray(eval_coords, dtype=np.float64)

    sos_bp = _design_modal_bandpass(fs_hz, band_hz=band_hz)
    import scipy.signal as signal

    d_bp = signal.sosfilt(sos_bp, priv.d_eval_true, axis=1)[:, ev0:]
    r_bp = signal.sosfilt(sos_bp, priv.p_res_eval_true, axis=1)[:, ev0:]
    sp_aud = audit_spatial_zones_and_hotspots(
        coords, dims, np.mean(d_bp ** 2, axis=1), np.mean(r_bp ** 2, axis=1)
    )

    # Source-specific attenuation & desired-sound metrics when PhaseFCausalStreamingPlant is used
    atten_ext = float(met["global_energy_atten_db"])
    atten_flank = 0.0
    atten_interior = 0.0
    des_atten_db = 0.0
    des_nmse_db = -120.0
    speech_pres_pct = 100.0
    if isinstance(plant, PhaseFCausalStreamingPlant):
        comps = plant.export_source_components()
        d_des = comps["d_desired_eval"][:, ev0:]
        e_des = float(np.mean(d_des ** 2))
        if e_des > 1e-24:
            # Estimate residual on desired component using passive+active superposition
            # (valid when linear path dominates; nonlinear limiter distortion captured in total residual)
            p_anti = (priv.p_res_eval_true - priv.d_eval_true)[:, ev0:]
            p_des_out = d_des + p_anti
            e_des_out = max(float(np.mean(p_des_out ** 2)), 1e-30)
            des_atten_db = float(10.0 * np.log10(e_des / e_des_out))
            nmse_lin = float(np.mean((p_des_out - d_des) ** 2)) / max(e_des, 1e-30)
            des_nmse_db = float(10.0 * np.log10(max(nmse_lin, 1e-12)))
            speech_pres_pct = float(max(0.0, min(100.0, 100.0 * (1.0 - min(1.0, abs(1.0 - e_des_out / e_des))))))

    dist_sha = disturbance_sha256 or hashlib.sha256(priv.d_eval_true[:, ev0:].tobytes()).hexdigest()
    git_sha = git_commit_sha or _current_git_sha()
    exec_status = "PASS" if (si_full["within_full_episode_si_bounds"] and ep["all_outputs_finite"]) else "FAIL"

    cg_diag = getattr(ctrl, "cg_diagnostics", [])
    max_cg_res = float(max((d.get("cg_rel_res", 0.0) for d in cg_diag), default=0.0))
    proj_trace = getattr(getattr(ctrl, "projector", None), "trace", [])
    min_gm_db = float(min((t.get("min_gm_db", 60.0) for t in proj_trace), default=60.0))
    wd_events = getattr(getattr(ctrl, "watchdog", None), "events", [])

    bb = abc["broadband"]
    rows_by_band: dict[str, dict[str, Any]] = {}
    for b_key, b_vals in abc["bands"].items():
        row = StandardResultRow(
            architecture_id=architecture_id,
            physical_model_version=physical_model_version,
            controller_version=variant_name,
            benchmark_tier=BenchmarkTier.TIER_CL_CLOSED_LOOP.value,
            dataset_split=dataset_split,
            room_id=rid,
            disturbance_realization_id=disturbance_realization_id,
            disturbance_sha256=dist_sha,
            solver_config_id=f"{solver_config_id}_kio{K}_iod{eff_io_delay}",
            evaluation_protocol_version=evaluation_protocol_version,
            git_commit_sha=git_sha,
            execution_status=exec_status,
            band_hz=b_key,
            delta_active_global_db=float(b_vals["delta_active_global_db"]),
            delta_active_median_db=float(b_vals["delta_active_median_db"]),
            delta_active_p05_db=float(b_vals["delta_active_p05_db"]),
            delta_active_p50_db=float(b_vals["delta_active_p50_db"]),
            delta_active_p95_db=float(b_vals["delta_active_p95_db"]),
            delta_passive_A_to_B_db=float(b_vals["delta_passive_A_to_B_db"]),
            delta_total_A_to_C_db=float(b_vals["delta_total_A_to_C_db"]),
            cov_3db_pct=float(b_vals["cov3_pct"]),
            cov_6db_pct=float(b_vals["cov6_pct"]),
            cov_10db_pct=float(b_vals["cov10_pct"]),
            cov_15db_pct=float(b_vals["cov15_pct"]),
            cov_20db_pct=float(b_vals["cov20_pct"]),
            cov_25db_pct=float(b_vals["cov25_pct"]),
            cov_30db_pct=float(b_vals["cov30_pct"]),
            residual_rms_pa=float(b_vals["p_on_rms_pa"]),
            baseline_B_rms_pa=float(b_vals["p_off_rms_pa"]),
            LAeq_B_db=float(bb["LAeq_B_off_db"]),
            LAeq_C_db=float(bb["LAeq_C_on_db"]),
            delta_LAeq_active_db=float(bb["delta_LAeq_active_db"]),
            LCeq_B_db=float(bb["LCeq_B_off_db"]),
            LCeq_C_db=float(bb["LCeq_C_on_db"]),
            delta_LCeq_active_db=float(bb["delta_LCeq_active_db"]),
            band_energy_B_pa2=float(b_vals["band_energy_B_pa2"]),
            band_energy_C_pa2=float(b_vals["band_energy_C_pa2"]),
            worst_p05_amp_db=float(b_vals["worst_p05_amp_db"]),
            cvar_5pct_db=float(b_vals["cvar_5pct_db"]),
            hotspot_gt_1db_pct=float(b_vals["hotspot_gt_1db_pct"]),
            max_hotspot_cluster_pct=float(b_vals["max_hotspot_cluster_pct"]),
            max_hotspot_amp_db=float(b_vals["max_hotspot_amp_db"]),
            oracle_retention_eta_pct=b_vals["oracle_retention_eta_pct"],
            eta_denominator_valid=bool(b_vals["eta_denominator_valid"]),
            atten_ext_airborne_db=round(atten_ext, 4),
            atten_flanking_db=round(atten_flank, 4),
            atten_interior_noise_db=round(atten_interior, 4),
            desired_sound_attenuation_db=round(des_atten_db, 4),
            desired_sound_distortion_nmse_db=round(des_nmse_db, 4),
            speech_band_preservation_pct=round(speech_pres_pct, 3),
            max_v_peak_v=float(si_full["max_v_peak_v"]),
            max_x_peak_mm=float(si_full["max_x_peak_mm"]),
            max_p_active_w=float(si_full["max_p_active_w"]),
            max_p_window_025s_w=float(si_full["max_p_window_025s_peak_w"]),
            within_full_episode_si_bounds=bool(si_full["within_full_episode_si_bounds"]),
            si_feasibility_status=str(si_full["si_feasibility_status"]),
            numerical_uncertainty_db=0.0,
            solver_normal_rel_residual=round(max_cg_res, 8),
        )
        errs = row.validate()
        if errs:
            raise ValueError(f"StandardResultRow validation failed for band {b_key}: {errs}")
        rows_by_band[b_key] = row.to_dict()

    primary_band_key = f"{int(round(band_hz[0]))}-{int(round(band_hz[1]))}"
    if primary_band_key not in rows_by_band:
        primary_band_key = "80-250" if "80-250" in rows_by_band else next(iter(rows_by_band))
    primary_row = rows_by_band[primary_band_key]
    pb = abc["bands"].get(primary_band_key, {})

    return {
        "room_id": rid,
        "dataset_split": dataset_split,
        "variant": variant_name,
        "K_io": K,
        "io_delay_samples": eff_io_delay,
        "electrical_delay_us": float(getattr(plant, "electrical_delay_us", 300.0)),
        "band_hz": primary_band_key,
        "global_dl_db": round(float(met["global_energy_atten_db"]), 4),
        "cov3_pct": round(float(pb.get("cov3_pct", met["coverage_ge_3db_pct"])), 2),
        "cov6_pct": round(float(pb.get("cov6_pct", met["coverage_ge_6db_pct"])), 2),
        "cov10_pct": round(float(pb.get("cov10_pct", 0.0)), 2),
        "cov15_pct": round(float(pb.get("cov15_pct", 0.0)), 2),
        "cov20_pct": round(float(pb.get("cov20_pct", 0.0)), 2),
        "cov25_pct": round(float(pb.get("cov25_pct", 0.0)), 2),
        "cov30_pct": round(float(pb.get("cov30_pct", 0.0)), 2),
        "p05_signed_db": float(sp_aud["p05_signed_db"]),
        "worst_p05_amp_db": round(float(met["worst_tail_5pct_amp_db"]), 4),
        "cvar_5pct_db": float(sp_aud["cvar_5pct_worst_db"]),
        "hotspot_gt_1db_pct": float(sp_aud["hotspot_gt_1db_volume_pct"]),
        "max_hotspot_amp_db": float(pb.get("max_hotspot_amp_db", 0.0)),
        "max_v_peak_v": float(si_full["max_v_peak_v"]),
        "max_x_peak_mm": float(si_full["max_x_peak_mm"]),
        "max_p_active_w": float(si_full["max_p_active_w"]),
        "max_p_window_025s_peak_w": float(si_full["max_p_window_025s_peak_w"]),
        "within_full_episode_si_bounds": bool(si_full["within_full_episode_si_bounds"]),
        "si_feasibility_status": str(si_full["si_feasibility_status"]),
        "all_outputs_finite": bool(ep["all_outputs_finite"]),
        "min_mimo_gm_db": round(min_gm_db, 3),
        "watchdog_events_count": len(wd_events),
        "watchdog_events": list(wd_events),
        "online_sp_updates": int(getattr(ctrl, "online_sp_updates", 0)),
        "online_fb_updates": int(getattr(ctrl, "online_fb_updates", 0)),
        "si_bounds": si_full,
        "abc_metrics": abc,
        "kio_latency_budget": ep["kio_latency_budget"],
        "scheduler_diag": ep["scheduler_diag"],
        "standard_result_row": primary_row,
        "standard_result_rows_by_band": rows_by_band,
    }
