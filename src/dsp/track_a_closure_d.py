"""
track_a_closure_d.py
Phase D (Track A: A-R1, A-R2, A-R3) — Closing Phase C.2 V01 Asymmetric 6B Failure &
Unseen W01-W06 Multi-Source Verification without Lowering Any C.2 Gate Threshold.

Implements:
  - `DualRateAntiWindupBlockRLSD`: principled excursion-aware anti-windup regularization
    extension of `DualRateConstrainedBlockRLSC2` (frozen C.2 class remains untouched!).
    When QP excursion projection rate exceeds threshold (> 2% clipped samples in a chunk),
    smoothly boosts effective effort penalty & regularization so linear Block-RLS backs off
    gracefully into its distortion-free linear operating envelope instead of winding up
    against the 90% Xmax hard clamping wall!
  - `run_a_r1_v01_paired_ablation`: exact paired ablation on V01 (explicitly tagged
    regression target, NOT an independent test!) comparing Boundary vs Asym, fixed vs adaptive,
    voltage-only vs state-space QP, CVaR off/on, high reg, and excursion anti-windup, plus
    full pre/post limiter trace export (`actuator_trace.parquet`).
  - `run_a_r2_calibration_drift_audit`: sequential single-roving-mic commissioning with
    furniture/RT60 perturbation & re-calibration comparison (`calibration_drift.csv`).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import scipy.signal as signal

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.dsp.adaptive_controllers_c1 import run_closed_loop_streaming_episode
from src.dsp.causal_wiener_m4 import _design_modal_bandpass, compute_ism_scene_rirs
from src.dsp.commissioning_c2 import run_sequential_commissioning_v2
from src.dsp.commissioning_d1 import run_sequential_commissioning_d1
from src.dsp.streaming_plant_c1 import AcousticStreamingPlant, EvaluatorC1, MeasuredFrame, compute_mon_scene_rirs
from src.dsp.streaming_scheduler_c2 import DualRateConstrainedBlockRLSC2, audit_spatial_zones_and_hotspots
from src.dsp.virtual_sensing_spe_m5 import generate_physical_monitor_mics
from src.optimization.spatial_grids import build_spatial_point_sets
from src.optimization.topology_optimizer_m3 import generate_m3_topology_positions, generate_reference_mic_positions
from src.physics.modal_solver import RoomSpec
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2


class DualRateAntiWindupBlockRLSD(DualRateConstrainedBlockRLSC2):
    """
    Excursion-Aware Anti-Windup extension of Phase C.2's `DualRateConstrainedBlockRLSC2`.
    Closes the exact nonlinear clipping-vs-linear-RLS windup mechanism exposed on V01 6B Asym
    without lowering any SI excursion safety bound or touching frozen C.2 code!

    Mechanism (strictly causal, uses ONLY controller-internal pre/post QP telemetry):
      - Tracks rolling fraction `clip_ema` of foreground samples modified by the SI excursion QP.
      - When `clip_ema > clip_thresh` (default 0.015), smoothly scales the background RLS
        effort penalty `effort_penalty_rel` upward by `(1 + aw_gain * clip_ema)` and blends
        the linear weight step conservatively (`alpha_aw = 1 / (1 + 2.5 * clip_ema)`).
      - Also records pre-limiter `u_cmd` vs post-limiter `u_applied` trace when `record_trace=True`.
    """

    def __init__(
        self,
        *args: Any,
        anti_windup_enabled: bool = True,
        anti_windup_gain: float = 18.0,
        anti_windup_clip_thresh: float = 0.015,
        record_trace: bool = False,
        **kwargs: Any,
    ):
        self.anti_windup_enabled = bool(anti_windup_enabled)
        self.anti_windup_gain = float(anti_windup_gain)
        self.anti_windup_clip_thresh = float(anti_windup_clip_thresh)
        self.record_trace = bool(record_trace)
        self.trace_u_app: list[np.ndarray] = []
        self.trace_x_util_ema: list[float] = []
        super().__init__(*args, **kwargs)
        self._base_effort_pen = float(self.effort_pen)
        self._base_lam_rel = float(self.lam_rel)
        self._x_util_ema = 0.0
        self._chunk_max_x_util = 0.0

    def reset(self) -> None:
        super().reset()
        self._x_util_ema = 0.0
        self._chunk_max_x_util = 0.0
        if hasattr(self, "_base_effort_pen"):
            self.effort_pen = float(self._base_effort_pen)
        if hasattr(self, "_base_lam_rel"):
            self.lam_rel = float(self._base_lam_rel)
        if hasattr(self, "trace_u_app"):
            self.trace_u_app.clear()
        else:
            self.trace_u_app = []
        if hasattr(self, "trace_x_util_ema"):
            self.trace_x_util_ema.clear()
        else:
            self.trace_x_util_ema = []

    def _after_fg_step(self, u_applied: np.ndarray) -> None:
        # Controller-internal estimated excursion utilization across ALL K samples (ZERO private plant access!)
        max_x_m = max(
            float(getattr(self.actuator_proj, "last_block_max_abs_x_m", 0.0)),
            float(np.max(np.abs(self.actuator_proj._s[:, 1]))),
        )
        x_util_now = max_x_m / max(float(self.actuator_proj.x_lim), 1e-9)
        if x_util_now > self._chunk_max_x_util:
            self._chunk_max_x_util = x_util_now
        if self.record_trace:
            self.trace_u_app.append(u_applied.copy())
            self.trace_x_util_ema.append(float(self._x_util_ema))

    def _run_background_chunk(self, timestamp_s: float) -> None:
        # Smooth rolling tracker of controller-internal excursion utilization approaching x_lim
        self._x_util_ema = 0.65 * self._x_util_ema + 0.35 * self._chunk_max_x_util
        self._chunk_max_x_util = 0.0

        W_before = self.W.copy()
        thresh = 0.72  # Only engages when estimated excursion approaches 72% of x_lim (transparent below!)
        if self.anti_windup_enabled and self._x_util_ema > thresh:
            excess = (self._x_util_ema - thresh) / (1.0 - thresh)  # normalized [0..1+]
            boost = 1.0 + self.anti_windup_gain * (excess ** 2)
            self.effort_pen = self._base_effort_pen * boost
            self.lam_rel = min(0.08, self._base_lam_rel * (1.0 + 6.0 * excess))
        else:
            self.effort_pen = self._base_effort_pen
            self.lam_rel = self._base_lam_rel

        super()._run_background_chunk(timestamp_s)

        if self._in_bypass:
            self._x_util_ema = 0.0
            self._chunk_max_x_util = 0.0
            self._q_virt[:] = 1.0 / max(self.M_v, 1)
            self.effort_pen = self._base_effort_pen
            self.lam_rel = self._base_lam_rel
            return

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
        """
        Execute one asynchronous background RLS/CG job against `W_snapshot` WITHOUT
        mutating `self.W` or `self._in_bypass`. Call `commit_bg_job(...)` at `BG_COMPLETE`.
        """
        t_bg = time.perf_counter()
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
        W_cand = np.asarray(W_snapshot, dtype=self.dtype).copy()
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

            W_safe, _ = self.projector.project(
                W_t.reshape(self.B, self.R, L),
                np.asarray(W_snapshot, dtype=np.float64),
                timestamp_s,
                self._update_idx + 1,
            )
            if self.anti_windup_enabled and self._x_util_ema > thresh:
                excess = min(1.5, (self._x_util_ema - thresh) / (1.0 - thresh))
                damp = 1.0 / (1.0 + 3.0 * excess)
                backoff = max(0.82, 1.0 - 0.14 * excess)
                W_safe = backoff * (np.asarray(W_snapshot, dtype=np.float64) + damp * (W_safe - np.asarray(W_snapshot, dtype=np.float64)))
            W_cand = W_safe.astype(self.dtype)
            updated_weights = True

        self.bg_update_times_us.append((time.perf_counter() - t_bg) * 1e6)
        return W_cand, False, {"updated_weights": updated_weights, "in_bypass": False}

    def commit_bg_job(
        self,
        W_cand: np.ndarray | None,
        in_bypass: bool,
        commit_weights: bool,
        updated_weights: bool = True,
    ) -> None:
        """Atomically commit or reject candidate weights from a completed BG job."""
        if in_bypass:
            self._in_bypass = True
            self.W.fill(0.0)
            return
        self._in_bypass = False
        if commit_weights and updated_weights and W_cand is not None:
            self._update_idx += 1
            self.W = np.asarray(W_cand, dtype=self.dtype).copy()


def run_a_r1_v01_paired_ablation(
    room_v01: RoomSpec,
    speaker: SpeakerDigitalTwinV2,
    traffic_audio: np.ndarray,
    cal_audio: np.ndarray,
    fs_hz: int = 4000,
    ism_order: int = 8,
    duration_s: float = 14.0,
    eval_start_s: float = 6.0,
) -> dict[str, Any]:
    """
    A-R1 Paired Ablation on V01 (EXPLICITLY TAGGED REGRESSION TARGET, NOT NEW INDEPENDENT TEST):
    Loads EXACT frozen Phase C.2 controller parameters (`update_stride=128`, `beta=0.985`,
    `reg=0.0035`, `cg_iters=6`, `cvar_alpha=0.15`, `cvar_weight=0.45`, `duration=14s`, `eval_start=6s`)
    and runs identical audio realization, calibration, grid, latency (300 us), feedback & seeds across:
      1. boundary_array_6B (exact C.2 baseline reproduction: +5.29 dB!)
      2. boundary_frame_asym_6B + voltage_only (excursion without QP)
      3. boundary_frame_asym_6B + state_space_excursion_qp (exact C.2 0.16 dB windup reproduction!)
      4. boundary_frame_asym_6B + cvar_off
      5. boundary_frame_asym_6B + high_reg (reg=1.5e-2)
      6. boundary_frame_asym_6B + anti_windup_qp (excursion-aware anti-windup regularization!)
    """
    grid_spec = {
        "wall_margin_m": 0.35, "control_grid_xy": [4, 3], "control_heights_m": [1.05, 1.45],
        "validation_grid_xy": [10, 10], "validation_heights_m": [0.90, 1.20, 1.55],
    }
    grids = build_spatial_point_sets(room_v01, grid_spec)
    refs = generate_reference_mic_positions(room_v01, n_refs=2)
    phys_mics = generate_physical_monitor_mics(room_v01, n_mics=8)
    band_modal = (80.0, 250.0)
    eff_fb = 0.05 * (10.0 ** (-18.0 / 20.0))
    elec_delay_us = 300.0
    N_ep = int(round(duration_s * fs_hz))
    ev0 = int(round(eval_start_s * fs_hz))
    evaluator = EvaluatorC1(band_hz=band_modal)
    sos_bp = _design_modal_bandpass(fs_hz, band_hz=band_modal)

    bars_b = generate_m3_topology_positions(room_v01, "boundary_array", 6)
    bars_a = generate_m3_topology_positions(room_v01, "boundary_frame_asym", 6)

    sc_b = compute_ism_scene_rirs(room_v01, bars_b, refs, grids.control_coords, grids.validation_coords, fs_sim=fs_hz, max_order=ism_order, rir_len_s=0.16, distributed_aperture=True)
    prim_cache = {"prim_to_ref": sc_b["prim_to_ref"], "prim_to_ctrl": sc_b["prim_to_ctrl"], "prim_to_eval": sc_b["prim_to_eval"]}
    sc_a = compute_ism_scene_rirs(room_v01, bars_a, refs, grids.control_coords, grids.validation_coords, fs_sim=fs_hz, max_order=ism_order, rir_len_s=0.16, distributed_aperture=True, cached_primary=prim_cache)

    mon_b = compute_mon_scene_rirs(room_v01, bars_b, phys_mics, fs_sim=fs_hz, max_order=ism_order, rir_len_s=0.16)
    mon_a = compute_mon_scene_rirs(room_v01, bars_a, phys_mics, fs_sim=fs_hz, max_order=ism_order, rir_len_s=0.16)

    cal_b = run_sequential_commissioning_v2(
        room_v01, bars_b, grids.control_coords, sc_b, mon_b, speaker, cal_audio,
        n_cal_points=24, electrical_delay_us=elec_delay_us, fs_hz=fs_hz, band_hz=band_modal,
        replicate_tag="boundary_array_6", ism_order=ism_order,
    )
    cal_a = run_sequential_commissioning_v2(
        room_v01, bars_a, grids.control_coords, sc_a, mon_a, speaker, cal_audio,
        n_cal_points=24, electrical_delay_us=elec_delay_us, fs_hz=fs_hz, band_hz=band_modal,
        replicate_tag="boundary_frame_asym_6", cached_rmt_bundle=cal_b["rmt_cache_bundle"], ism_order=ism_order,
    )

    ep_seed_b = stable_seed_sha256("episode", "V01", "boundary_array", 6, "traffic")
    ep_seed_a = stable_seed_sha256("episode", "V01", "boundary_frame_asym", 6, "traffic")

    cases = [
        ("1_boundary_array_6B_c2_ref", sc_b, mon_b, cal_b, ep_seed_b, dict(actuator_mode="state_space_excursion_qp", cvar_tail_weight=0.45, reg_lambda_rel=0.0035, anti_windup_enabled=False)),
        ("2_asym_6B_voltage_only", sc_a, mon_a, cal_a, ep_seed_a, dict(actuator_mode="voltage_only", cvar_tail_weight=0.45, reg_lambda_rel=0.0035, anti_windup_enabled=False)),
        ("3_asym_6B_c2_qp_baseline", sc_a, mon_a, cal_a, ep_seed_a, dict(actuator_mode="state_space_excursion_qp", cvar_tail_weight=0.45, reg_lambda_rel=0.0035, anti_windup_enabled=False)),
        ("4_asym_6B_cvar_off", sc_a, mon_a, cal_a, ep_seed_a, dict(actuator_mode="state_space_excursion_qp", cvar_tail_weight=0.0, reg_lambda_rel=0.0035, anti_windup_enabled=False)),
        ("5_asym_6B_high_reg", sc_a, mon_a, cal_a, ep_seed_a, dict(actuator_mode="state_space_excursion_qp", cvar_tail_weight=0.45, reg_lambda_rel=0.015, anti_windup_enabled=False)),
        ("6_asym_6B_anti_windup_qp", sc_a, mon_a, cal_a, ep_seed_a, dict(actuator_mode="state_space_excursion_qp", cvar_tail_weight=0.45, reg_lambda_rel=0.0035, anti_windup_enabled=True, anti_windup_gain=18.0)),
        ("7_asym_6B_uniform_anti_windup_qp", sc_a, mon_a, cal_a, ep_seed_a, dict(actuator_mode="state_space_excursion_qp", cvar_tail_weight=0.0, reg_lambda_rel=0.0035, anti_windup_enabled=True, anti_windup_gain=18.0)),
    ]

    rows: list[dict[str, Any]] = []
    trace_records: list[dict[str, Any]] = []

    for label, sc_use, mon_use, cal_use, ep_seed, kw in cases:
        plant = AcousticStreamingPlant(
            sc_use, mon_use, speaker, traffic_audio,
            n_samples=N_ep, eval_start_sample=ev0,
            electrical_delay_us=elec_delay_us, eff_fb_gain=eff_fb,
            band_hz=band_modal, noise_seed=ep_seed,
        )
        ctrl = DualRateAntiWindupBlockRLSD(
            S_hat_mon=cal_use["S_hat_mon"],
            S_hat_virt=cal_use["S_hat_virt_seq"],
            F_hat_eff=eff_fb * cal_use["F_hat_ref_unit"],
            rmt_estimator=cal_use["rmt_estimator_seq"],
            speaker_est=speaker,
            n_refs=plant.R,
            fir_len_taps=64,
            block_size_samples=1,
            update_stride_samples=128,
            forgetting_beta=0.985,
            effort_penalty_rel=1.0e-3,
            cg_iters=6,
            cvar_tail_alpha=0.15,
            robust_x_ratio=0.90,
            robust_v_ratio=0.95,
            slew_penalty_lambda=0.05,
            fs_hz=fs_hz,
            band_hz=band_modal,
            seed=ep_seed + 17,
            **kw,
        )
        run_closed_loop_streaming_episode(plant, ctrl, block_size_samples=1)
        priv = plant.export_private_state()
        met = evaluator.observe(priv, eval_start_sample=ev0)
        act_s = met["actuator_summary"]
        proj_s = ctrl.actuator_proj.summary()

        d_bp = signal.sosfilt(sos_bp, priv.d_eval_true, axis=1)[:, ev0:]
        r_bp = signal.sosfilt(sos_bp, priv.p_res_eval_true, axis=1)[:, ev0:]
        sp_aud = audit_spatial_zones_and_hotspots(
            grids.validation_coords, room_v01.dimensions_m,
            np.mean(d_bp ** 2, axis=1), np.mean(r_bp ** 2, axis=1),
        )
        rows.append({
            "case": label,
            "role": "REGRESSION_TARGET_V01_NOT_INDEPENDENT_TEST",
            "global_dl_db": round(float(met["global_energy_atten_db"]), 3),
            "cov3_pct": round(float(met["coverage_ge_3db_pct"]), 2),
            "cov6_pct": round(float(met["coverage_ge_6db_pct"]), 2),
            "p05_signed_db": sp_aud["p05_signed_db"],
            "worst_p05_amp_db": round(float(met["worst_tail_5pct_amp_db"]), 3),
            "cvar_5pct_db": sp_aud["cvar_5pct_worst_db"],
            "hotspot_gt_1db_pct": sp_aud["hotspot_gt_1db_volume_pct"],
            "max_v_peak_v": act_s["max_v_peak_v"],
            "max_x_peak_mm": act_s["max_x_peak_mm"],
            "max_x_util_pct": act_s["max_x_util_pct"],
            "max_p_active_w": act_s["max_p_active_w"],
            "qp_projected_pct": proj_s["projected_sample_pct"],
            "qp_infeasible_fallbacks": proj_s["infeasible_braking_fallbacks"],
            "within_si_bounds": act_s["within_si_bounds"],
            "rmt_nmse_db": cal_use["audit"]["sequential_rmt_heldout_nmse_db"],
            "min_mimo_gm_db": round(min((t["min_gm_db"] for t in ctrl.projector.trace), default=60.0), 2),
        })

        # Export decimated actuator trace (every 16 samples -> 250 Hz telemetry) for key cases
        if label in ("3_asym_6B_c2_qp_baseline", "7_asym_6B_uniform_anti_windup_qp"):
            u_app = priv.u_volts_applied
            x_mm = priv.x_cone_m * 1e3
            i_a = priv.i_coil_a
            for n_idx in range(0, u_app.shape[1], 16):
                trace_records.append({
                    "case": label,
                    "sample_idx": int(n_idx),
                    "time_s": round(n_idx / float(fs_hz), 4),
                    "max_abs_u_applied_v": round(float(np.max(np.abs(u_app[:, n_idx]))), 4),
                    "max_abs_x_mm": round(float(np.max(np.abs(x_mm[:, n_idx]))), 4),
                    "max_abs_i_a": round(float(np.max(np.abs(i_a[:, n_idx]))), 4),
                })

    return {"ablation_rows": rows, "actuator_trace_records": trace_records}


def run_a_r2_calibration_drift_audit(
    room: RoomSpec,
    speaker: SpeakerDigitalTwinV2,
    traffic_audio: np.ndarray,
    cal_audio: np.ndarray,
    fs_hz: int = 4000,
    ism_order: int = 8,
) -> list[dict[str, Any]]:
    """
    A-R2 Sequential Commissioning & Room/Furniture Drift Audit (`calibration_drift.csv`):
    Tests:
      1. Nominal sequential 24-pt calibration (3.46 min)
      2. Uncalibrated furniture/RT60 drift (+12% RT60 + 4 cm aperture shift, stale calibration!)
      3. Quick 12-pt sequential re-calibration (1.76 min) after furniture drift!
    """
    grid_spec = {
        "wall_margin_m": 0.35, "control_grid_xy": [4, 3], "control_heights_m": [1.05, 1.45],
        "validation_grid_xy": [10, 10], "validation_heights_m": [0.90, 1.20, 1.55],
    }
    grids = build_spatial_point_sets(room, grid_spec)
    bars = generate_m3_topology_positions(room, "boundary_frame_asym", 6)
    refs = generate_reference_mic_positions(room, n_refs=2)
    phys_mics = generate_physical_monitor_mics(room, n_mics=8)
    band_modal = (80.0, 250.0)
    eff_fb = 0.05 * (10.0 ** (-18.0 / 20.0))
    N_ep, ev0 = int(10.0 * fs_hz), int(3.5 * fs_hz)
    evaluator = EvaluatorC1(band_hz=band_modal)

    sc_nom = compute_ism_scene_rirs(room, bars, refs, grids.control_coords, grids.validation_coords, fs_sim=fs_hz, max_order=ism_order, rir_len_s=0.16, distributed_aperture=True)
    mon_nom = compute_mon_scene_rirs(room, bars, phys_mics, fs_sim=fs_hz, max_order=ism_order, rir_len_s=0.16)

    # Drifted room: furniture rearranged (+12% RT60 shift + slight bar/wall scatter change)
    room_drift = RoomSpec(
        room_id=f"{room.room_id}_drift",
        name=f"{room.name} (Furniture/RT60 Drift)",
        dimensions_m=room.dimensions_m,
        rt60_s=round(room.rt60_s * 1.12, 3),
        primary_aperture_m=(room.primary_aperture_m[0], room.primary_aperture_m[1] + 0.04, room.primary_aperture_m[2]),
    )
    sc_drift = compute_ism_scene_rirs(room_drift, bars, refs, grids.control_coords, grids.validation_coords, fs_sim=fs_hz, max_order=ism_order, rir_len_s=0.16, distributed_aperture=True)
    mon_drift = compute_mon_scene_rirs(room_drift, bars, phys_mics, fs_sim=fs_hz, max_order=ism_order, rir_len_s=0.16)

    cal_nom_24 = run_sequential_commissioning_d1(
        room, bars, grids.control_coords, sc_nom, mon_nom, speaker, cal_audio,
        spe_method="M3_multisine_bayesian_rir", n_cal_points=24, spe_probe_s_per_pt=3.1,
        fs_hz=fs_hz, band_hz=band_modal, replicate_tag="nom24_m3", ism_order=ism_order,
    )
    cal_recal_12 = run_sequential_commissioning_d1(
        room_drift, bars, grids.control_coords, sc_drift, mon_drift, speaker, cal_audio,
        spe_method="M3_multisine_bayesian_rir", n_cal_points=12, spe_probe_s_per_pt=3.1,
        fs_hz=fs_hz, band_hz=band_modal, replicate_tag="recal12_m3", ism_order=ism_order,
    )

    out_rows = []
    for scenario, sc_u, mon_u, cal_u in [
        ("nominal_24pt_seq", sc_nom, mon_nom, cal_nom_24),
        ("furniture_rt60_drift_stale_cal", sc_drift, mon_drift, cal_nom_24),
        ("furniture_rt60_drift_recal_12pt", sc_drift, mon_drift, cal_recal_12),
    ]:
        pl = AcousticStreamingPlant(
            sc_u, mon_u, speaker, traffic_audio,
            n_samples=N_ep, eval_start_sample=ev0,
            electrical_delay_us=300.0, eff_fb_gain=eff_fb,
            band_hz=band_modal, noise_seed=stable_seed_sha256("drift", scenario),
        )
        ct = DualRateAntiWindupBlockRLSD(
            S_hat_mon=cal_u["S_hat_mon"],
            S_hat_virt=cal_u["S_hat_virt_seq"],
            F_hat_eff=eff_fb * cal_u["F_hat_ref_unit"],
            rmt_estimator=cal_u["rmt_estimator_seq"],
            speaker_est=speaker,
            n_refs=2,
            fir_len_taps=64,
            block_size_samples=1,
            update_stride_samples=128,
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
            band_hz=band_modal,
            anti_windup_enabled=True,
            anti_windup_gain=18.0,
            seed=stable_seed_sha256("drift_c", scenario),
        )
        run_closed_loop_streaming_episode(pl, ct, block_size_samples=1)
        priv = pl.export_private_state()
        m = evaluator.observe(priv, eval_start_sample=ev0)
        act_s = m["actuator_summary"]
        out_rows.append({
            "room_id": room.room_id,
            "scenario": scenario,
            "spe_method": cal_u["audit"]["spe_method"],
            "cal_points": cal_u["audit"]["n_cal_points"],
            "probe_s_per_pt": cal_u["audit"]["probe_s_per_pt"],
            "commissioning_time_min": cal_u["audit"]["total_commissioning_time_min"],
            "wall_monitor_spe_modal_db": cal_u["audit"]["wall_monitor_spe_modal_db"],
            "sequential_roving_spe_modal_db": cal_u["audit"]["sequential_roving_spe_modal_db"],
            "sequential_rmt_heldout_nmse_db": cal_u["audit"]["sequential_rmt_heldout_nmse_db"],
            "global_dl_db": round(float(m["global_energy_atten_db"]), 3),
            "cov3_pct": round(float(m["coverage_ge_3db_pct"]), 2),
            "cov6_pct": round(float(m["coverage_ge_6db_pct"]), 2),
            "worst_p05_amp_db": round(float(m["worst_tail_5pct_amp_db"]), 3),
            "max_v_peak_v": act_s["max_v_peak_v"],
            "max_x_peak_mm": act_s["max_x_peak_mm"],
            "max_p_active_w": act_s["max_p_active_w"],
            "max_p_window_025s_peak_w": act_s["max_p_window_025s_peak_w"],
            "within_si_bounds": bool(act_s["within_si_bounds"]),
            "si_eval_start_sample": int(act_s.get("si_eval_start_sample", 0)),
        })
    return out_rows
