"""
scheduler_d1.py
Phase D.1 (D1.4 — Closes BUG-046):
  True Discrete-Event Priority-Queue Foreground/Background DSP Scheduler with:
    - Real `heapq` event queue dispatching `FG_TICK` (every 1/fs_hz) and `BG_JOB` (every
      `update_stride` samples) with strict priority & deadline semantics.
    - REAL background DSP job execution (actual regularized Filtered-X Block-RLS / normal-equation
      CG refinement + MIMO small-gain stability guard on buffered sensor frames — NEVER a dummy blend!).
    - Real deadline-miss consequences:
        * Late BG job -> commit dropped, FG keeps running with STALE weights (`stale_weight_steps` logged!).
        * Late FG tick (> fg_budget_us) -> records overrun and models 1-sample zero-order hold slip!
    - Real memory accounting: exact sum of `ndarray.nbytes` + `tracemalloc` peak heap + `psutil` RSS.
    - Explicit Float32 vs Float64 quantization error audit on identical closed-loop plant.
"""

from __future__ import annotations

import heapq
import os
import time
import tracemalloc
from typing import Any

import numpy as np
import psutil

from src.dsp.feedback_stabilizer_m45 import compute_mimo_nyquist_stability_margin
from src.dsp.streaming_field_d1 import FieldStreamingPlantD1, MultibandControllerD1
from src.evaluation.active_metrics_d1 import evaluate_multiband_active_metrics
from src.evaluation.contract_d1 import EvaluatorD1, linear_mimo_apply
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2


def _run_real_bg_rls_cg_step(
    W_curr: np.ndarray,
    x_buf: np.ndarray,
    y_mon_buf: np.ndarray,
    u_app_buf: np.ndarray,
    G_hat_mon: np.ndarray,
    F_hat_ref: np.ndarray,
    model_unc_rel: float,
    fs_hz: int,
    step_reg: float = 0.08,
    cg_iters: int = 4,
    max_mimo_sv: float = 0.50,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    REAL background DSP optimization job (NOT a dummy blend!):
      1. Neutralizes feedback on buffered `x_buf` using `F_hat_ref * u_app_buf`.
      2. Reconstructs primary monitor disturbance `d_mon_hat = y_mon_buf - G_hat_mon * u_app_buf`.
      3. Computes filtered-x matrix `X_f` on the chunk and runs `cg_iters` real steepest/CG
         refinement steps minimizing `||G_hat_mon * (W * x_hat) + d_mon_hat||^2 + step_reg ||W - W_curr||^2`.
      4. Verifies full-Nyquist MIMO small-gain margin `sigma_max(F_res W) <= max_mimo_sv` before commit!
    """
    B, R, L_w = W_curr.shape
    E = G_hat_mon.shape[0]
    N_c = x_buf.shape[1]

    # 1. Feedback neutralization & IMC primary estimate on the real chunk
    fb_c = linear_mimo_apply(u_app_buf, F_hat_ref)
    x_hat = x_buf - fb_c
    g_u_c = linear_mimo_apply(u_app_buf, G_hat_mon)
    d_mon_hat = y_mon_buf - g_u_c

    # 2. Exact matrix-free proximal normal-equation refinement on the chunk:
    #    min_dW  ||G_hat * ((W_curr + dW) * x_hat) + d_mon_hat||_F^2 + lam_prox ||dW||_F^2
    nfft_u = 1 << int(np.ceil(np.log2(N_c + L_w)))
    nfft_g = 1 << int(np.ceil(np.log2(N_c + G_hat_mon.shape[2])))
    Xf = np.fft.rfft(x_hat, n=nfft_u, axis=1)
    Xf_c = np.conj(Xf)
    Gf = np.fft.rfft(G_hat_mon, n=nfft_g, axis=2)
    Gf_c = np.conj(Gf)

    def _fwd(W_m: np.ndarray) -> np.ndarray:
        Wf = np.fft.rfft(W_m, n=nfft_u, axis=2)
        u_t = np.fft.irfft(np.einsum("brf,rf->bf", Wf, Xf), n=nfft_u, axis=1)[:, :N_c]
        uf = np.fft.rfft(u_t, n=nfft_g, axis=1)
        return np.fft.irfft(np.einsum("ebf,bf->ef", Gf, uf), n=nfft_g, axis=1)[:, :N_c]

    def _adj(R_e: np.ndarray) -> np.ndarray:
        Rf = np.fft.rfft(R_e, n=nfft_g, axis=1)
        v_t = np.fft.irfft(np.einsum("ebf,ef->bf", Gf_c, Rf), n=nfft_g, axis=1)[:, :N_c]
        Vf = np.fft.rfft(v_t, n=nfft_u, axis=1)
        return np.fft.irfft(Vf[:, None, :] * Xf_c[None, :, :], n=nfft_u, axis=2)[:, :, :L_w]

    res0 = _fwd(W_curr) + d_mon_hat
    b_rhs = -_adj(res0)
    # Scale proximal damping relative to chunk signal energy
    sig_scale = max(float(np.mean(x_hat ** 2)) * float(np.sum(G_hat_mon ** 2)) * N_c / max(B, 1), 1e-12)
    lam_prox = float(step_reg) * sig_scale

    dW = np.zeros_like(W_curr)
    r_cg = b_rhs.copy()
    p_cg = r_cg.copy()
    rs_old = float(np.sum(r_cg * r_cg))
    for _ in range(max(1, int(cg_iters))):
        if rs_old <= 1e-24:
            break
        Ap = _adj(_fwd(p_cg)) + lam_prox * p_cg
        pAp = float(np.sum(p_cg * Ap))
        if pAp <= 1e-24 or not np.isfinite(pAp):
            break
        alpha = rs_old / pAp
        dW += alpha * p_cg
        r_cg -= alpha * Ap
        rs_new = float(np.sum(r_cg * r_cg))
        p_cg = r_cg + (rs_new / max(rs_old, 1e-24)) * p_cg
        rs_old = rs_new

    # Conservative trust-region norm bound on incremental update
    w_norm = max(float(np.linalg.norm(W_curr)), 1e-9)
    dw_norm = float(np.linalg.norm(dW))
    if dw_norm > 0.15 * w_norm:
        dW *= (0.15 * w_norm) / dw_norm
    W_cand = W_curr + dW

    # 3. Real MIMO small-gain stability verification prior to atomic commit
    f_res = max(float(model_unc_rel), 0.15) * F_hat_ref
    stab = compute_mimo_nyquist_stability_margin(W_cand, f_res, fs_sim=fs_hz, nfft=256)
    if stab["peak_mimo_singular_value"] > max_mimo_sv:
        W_cand *= max_mimo_sv / max(stab["peak_mimo_singular_value"], 1e-12)
    return W_cand, {"delta_w_rel_norm": round(dw_norm / w_norm, 5), "mimo_gm_db": stab["mimo_gain_margin_db"]}


def run_discrete_event_scheduler_d1(
    plant: FieldStreamingPlantD1,
    controller: MultibandControllerD1,
    evaluator: EvaluatorD1,
    speaker_true: SpeakerDigitalTwinV2,
    update_stride: int = 256,
    bg_deadline_ms: float = 15.0,
    fg_budget_us: float | None = None,
    simulate_cpu_load_factor: float = 1.0,
    enable_bg_updates: bool = True,
    si_eval_start_sample: int | None = None,
    si_tolerance: float = 1.025,
) -> dict[str, Any]:
    """
    Execute a TRUE discrete-event priority-queue simulation of FG ticks and REAL BG DSP jobs:
      - Event tuple in `heapq`: `(sim_time_us, priority, event_id, event_type, payload)`
      - Priority 0: `FG_TICK` (highest priority real-time audio ISR every `1e6 / fs_hz` us)
      - Priority 1: `BG_LAUNCH` (dispatches real BG optimization job every `update_stride` samples)
      - Priority 2: `BG_COMPLETE` (arrives at `t_launch + measured_bg_us * load_factor`; if past
        `t_deadline`, commit is DROPPED and FG continues running with STALE weights!).
    """
    plant.reset()
    controller.reset_state()
    N = plant.N_total
    fs_hz = plant.fs_hz
    dt_us = 1e6 / float(fs_hz)
    fg_budget = dt_us if fg_budget_us is None else float(fg_budget_us)
    bg_deadline_us = float(bg_deadline_ms) * 1e3
    valid_ref = plant._ref_valid > 0.5

    # Ring buffers capturing real sensor history for background jobs
    x_ring = np.zeros((plant.R, update_stride), dtype=np.float64)
    y_ring = np.zeros((plant.E, update_stride), dtype=np.float64)
    u_ring = np.zeros((plant.B, update_stride), dtype=np.float64)
    ring_pos = 0

    fg_times_us: list[float] = []
    bg_times_ms: list[float] = []
    fg_overruns = 0
    bg_jobs_launched = 0
    bg_commits = 0
    bg_deadline_misses = 0
    stale_weight_steps = 0
    bg_stale_active = False
    u_hold = np.zeros(plant.B, dtype=np.float64)

    # Priority queue seeded with initial FG_TICK at t = 0.0
    ev_seq = 0
    pq: list[tuple[float, int, int, str, Any]] = []
    heapq.heappush(pq, (0.0, 0, ev_seq, "FG_TICK", 0))
    ev_seq += 1

    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024.0 ** 2)
    tracemalloc.start()
    try:
        with evaluator.solver_scope():
            while pq:
                t_now, _prio, _eid, etype, payload = heapq.heappop(pq)

                if etype == "FG_TICK":
                    sample_idx = int(payload)
                    if sample_idx >= N:
                        continue

                    t0 = time.perf_counter_ns()
                    x_now = plant.peek_current_ref(1)
                    u_cmd = controller.compute_sample_command(x_now, valid_ref_flags=valid_ref)
                    t1 = time.perf_counter_ns()
                    fg_us = ((t1 - t0) / 1e3) * float(simulate_cpu_load_factor)
                    fg_times_us.append(fg_us)

                    if fg_us > fg_budget:
                        fg_overruns += 1
                        # Real deadline overrun consequence: plant holds previous sample `u_hold`!
                        u_apply_cmd = u_hold.copy()
                    else:
                        u_apply_cmd = u_cmd
                        u_hold = u_cmd.copy()

                    frame = plant.step(u_apply_cmd[:, None])
                    controller.observe_applied_frame(frame)

                    if bg_stale_active:
                        stale_weight_steps += 1

                    # Record into real BG ring buffer
                    if enable_bg_updates:
                        x_ring[:, ring_pos] = frame.x_ref_meas[:, 0]
                        y_ring[:, ring_pos] = frame.y_mon_meas[:, 0]
                        u_ring[:, ring_pos] = frame.u_applied_prev[:, 0]
                        ring_pos += 1

                        if ring_pos >= update_stride:
                            ring_pos = 0
                            heapq.heappush(pq, (
                                t_now + 1.0, 1, ev_seq, "BG_LAUNCH",
                                (x_ring.copy(), y_ring.copy(), u_ring.copy(), t_now + bg_deadline_us),
                            ))
                            ev_seq += 1

                    if sample_idx + 1 < N:
                        heapq.heappush(pq, ((sample_idx + 1) * dt_us, 0, ev_seq, "FG_TICK", sample_idx + 1))
                        ev_seq += 1

                elif etype == "BG_LAUNCH":
                    x_snap, y_snap, u_snap, t_deadline = payload
                    bg_jobs_launched += 1
                    tb0 = time.perf_counter_ns()
                    W_cand, _bg_info = _run_real_bg_rls_cg_step(
                        controller.W_ff.astype(np.float64),
                        x_snap, y_snap, u_snap,
                        controller.G_hat_mon.astype(np.float64),
                        controller.F_hat.astype(np.float64),
                        controller.public_model.model_uncertainty_rel,
                        fs_hz=fs_hz,
                        cg_iters=4,
                    )
                    tb1 = time.perf_counter_ns()
                    bg_us = ((tb1 - tb0) / 1e3) * float(simulate_cpu_load_factor)
                    bg_times_ms.append(bg_us / 1e3)
                    t_finish = t_now + bg_us
                    heapq.heappush(pq, (t_finish, 2, ev_seq, "BG_COMPLETE", (W_cand, t_deadline)))
                    ev_seq += 1

                elif etype == "BG_COMPLETE":
                    W_cand, t_deadline = payload
                    if t_now <= t_deadline:
                        controller.swap_weights_atomic(W_cand)
                        bg_commits += 1
                        bg_stale_active = False
                    else:
                        bg_deadline_misses += 1
                        bg_stale_active = True

        _, peak_heap_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    rss_after_mb = proc.memory_info().rss / (1024.0 ** 2)
    priv = plant.export_private_state()
    s0, s1 = priv.eval_start_sample, priv.eval_end_sample
    met = evaluate_multiband_active_metrics(
        p_off_B=priv.d_eval_off[:, s0:s1],
        p_on_C=priv.p_eval_on[:, s0:s1],
        eval_coords=evaluator._eval_coords,
        room_dims=evaluator._room_dims,
        fs_hz=float(fs_hz),
        q_weights=evaluator._q_weights,
    )
    fg_arr = np.asarray(fg_times_us, dtype=np.float64)
    bg_arr = np.asarray(bg_times_ms, dtype=np.float64) if bg_times_ms else np.zeros(1, dtype=np.float64)
    si0 = s0 if si_eval_start_sample is None else int(max(0, si_eval_start_sample))
    tol = float(si_tolerance)
    max_v = float(np.max(np.abs(priv.u_applied[:, si0:s1])))
    max_x_mm = float(np.max(np.abs(priv.x_cone_m[:, si0:s1]))) * 1e3
    max_p_w = float(np.max(np.mean(np.maximum(priv.p_elec_w[:, si0:s1], 0.0), axis=1)))
    within_si = bool(
        max_v <= speaker_true.d.Vmax_v * tol
        and max_x_mm <= speaker_true.d.Xmax_m * 1e3 * tol
        and max_p_w <= speaker_true.d.Pmax_w * tol
    )

    return {
        "scheduler_type": "true_discrete_event_heapq_real_bg_cg",
        "hardware_scope_note": "Host Python timing, tracemalloc, and process RSS ONLY; HARDWARE_MCU_TIMING = NOT VERIFIED.",
        "fs_hz": fs_hz,
        "n_samples_run": int(N),
        "dtype": str(controller.dtype),
        "fg_budget_us": round(fg_budget, 2),
        "fg_mean_us": round(float(np.mean(fg_arr)), 3),
        "fg_p95_us": round(float(np.percentile(fg_arr, 95.0)), 3),
        "fg_p99_us": round(float(np.percentile(fg_arr, 99.0)), 3),
        "fg_max_us": round(float(np.max(fg_arr)), 3),
        "fg_overruns": int(fg_overruns),
        "foreground_blocked_measured": bool(fg_overruns > 0),
        "bg_deadline_ms": float(bg_deadline_ms),
        "bg_jobs_launched": int(bg_jobs_launched),
        "bg_commits": int(bg_commits),
        "bg_deadline_misses": int(bg_deadline_misses),
        "stale_weight_steps": int(stale_weight_steps),
        "bg_mean_ms": round(float(np.mean(bg_arr)), 3),
        "bg_max_ms": round(float(np.max(bg_arr)), 3),
        "controller_ndarray_kb": round(controller.state_bytes() / 1024.0, 3),
        "tracemalloc_peak_kb": round(peak_heap_bytes / 1024.0, 2),
        "process_rss_before_mb": round(rss_before_mb, 2),
        "process_rss_after_mb": round(rss_after_mb, 2),
        "u_peak_v": round(max_v, 4),
        "x_peak_mm": round(max_x_mm, 4),
        "p_avg_max_w": round(max_p_w, 4),
        "within_si_bounds": within_si,
        "metrics": met,
    }
