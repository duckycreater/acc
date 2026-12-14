"""
scheduler_e.py
Phase E0 (BUG-054 Fix) — Integrated Discrete-Event Priority-Queue Foreground/Background
DSP Scheduler with:
  - True FG-preempts-BG CPU time dilation (exact lazy preemption accounting)
  - True BG-critical-section-blocks-FG contention modeling & 1-sample zero-order hold
  - Single-CPU BG overlap guard (`bg_overlaps_skipped`)
  - RMT virtual-sensing BG CG updates (`rmt_O_filter` + `G_hat_ctrl`)
  - Fast batched `np.linalg.svd` MIMO small-gain stability margin verification
  - Heterogeneous per-channel SI bounds compliance (`check_channel_si_bounds`)
"""

from __future__ import annotations

import heapq
import os
import time
import tracemalloc
from typing import Any, Sequence

import numpy as np
import psutil

from src.dsp.actuator_constraints_e import ChannelActuatorSpec, check_channel_si_bounds
from src.evaluation.active_metrics_d1 import evaluate_multiband_active_metrics
from src.evaluation.contract_d1 import EvaluatorD1, linear_mimo_apply


def compute_batched_mimo_sv_margin(
    W: np.ndarray,
    F_fb: np.ndarray,
    fs_sim: int,
    nfft: int = 256,
) -> dict[str, float]:
    """Fast batched `np.linalg.svd` MIMO small-gain margin across all FFT bins."""
    W_f = np.fft.rfft(W, n=nfft, axis=2)
    F_f = np.fft.rfft(F_fb, n=nfft, axis=2)
    L_mat = np.einsum("rbk,bqk->krq", F_f, W_f)  # (K_f, R, R)
    sv_all = np.linalg.svd(L_mat, compute_uv=False)  # (K_f, min(R, R))
    sv_max = sv_all[:, 0] if sv_all.shape[1] > 0 else np.zeros(L_mat.shape[0], dtype=np.float64)
    peak_idx = int(np.argmax(sv_max))
    peak_sv = float(sv_max[peak_idx])
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(fs_sim))
    mimo_gm_db = float(-20.0 * np.log10(max(peak_idx and peak_sv or peak_sv, 1e-12)))
    return {
        "peak_mimo_singular_value": round(peak_sv, 5),
        "peak_freq_hz": round(float(freqs[peak_idx]), 2),
        "mimo_gain_margin_db": round(mimo_gm_db, 2),
    }


def _run_bg_adaptive_step_e(
    W_curr: np.ndarray,
    x_buf: np.ndarray,
    y_mon_buf: np.ndarray,
    u_app_buf: np.ndarray,
    G_hat_mon: np.ndarray,
    G_hat_ctrl: np.ndarray | None,
    rmt_O_filter: np.ndarray | None,
    F_hat_ref: np.ndarray,
    model_unc_rel: float,
    fs_hz: int,
    step_reg: float = 0.08,
    cg_iters: int = 4,
    max_mimo_sv: float = 0.50,
    use_rmt_virtual_target: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Real background CG adaptive step:
      1. Neutralize feedback: x_hat = x_buf - F_hat * u_app_buf
      2. Reconstruct monitor disturbance: d_mon_hat = y_mon_buf - G_hat_mon * u_app_buf
      3. If RMT filter + G_hat_ctrl available and enabled, project d_ctrl_hat = O * d_mon_hat
         and optimize against (G_hat_ctrl, d_ctrl_hat); else fall back to (G_hat_mon, d_mon_hat).
      4. Enforce MIMO small-gain bound via fast batched SVD.
    """
    B, R, L_w = W_curr.shape
    N_c = x_buf.shape[1]

    fb_c = linear_mimo_apply(u_app_buf, F_hat_ref)
    x_hat = x_buf - fb_c
    g_u_c = linear_mimo_apply(u_app_buf, G_hat_mon)
    d_mon_hat = y_mon_buf - g_u_c

    if use_rmt_virtual_target and (rmt_O_filter is not None) and (G_hat_ctrl is not None):
        d_target = linear_mimo_apply(d_mon_hat, rmt_O_filter)
        G_target = G_hat_ctrl
        used_rmt = True
    else:
        d_target = d_mon_hat
        G_target = G_hat_mon
        used_rmt = False

    nfft_u = 1 << int(np.ceil(np.log2(N_c + L_w)))
    nfft_g = 1 << int(np.ceil(np.log2(N_c + G_target.shape[2])))
    Xf = np.fft.rfft(x_hat, n=nfft_u, axis=1)
    Xf_c = np.conj(Xf)
    Gf = np.fft.rfft(G_target, n=nfft_g, axis=2)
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

    res0 = _fwd(W_curr) + d_target
    b_rhs = -_adj(res0)
    sig_scale = max(float(np.mean(x_hat ** 2)) * float(np.sum(G_target ** 2)) * N_c / max(B, 1), 1e-12)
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

    w_norm = max(float(np.linalg.norm(W_curr)), 1e-9)
    dw_norm = float(np.linalg.norm(dW))
    if dw_norm > 0.15 * w_norm:
        dW *= (0.15 * w_norm) / dw_norm
    W_cand = W_curr + dW

    f_res = max(float(model_unc_rel), 0.15) * F_hat_ref
    stab = compute_batched_mimo_sv_margin(W_cand, f_res, fs_sim=fs_hz, nfft=256)
    if stab["peak_mimo_singular_value"] > max_mimo_sv:
        W_cand *= max_mimo_sv / max(stab["peak_mimo_singular_value"], 1e-12)
        stab = compute_batched_mimo_sv_margin(W_cand, f_res, fs_sim=fs_hz, nfft=256)
    return W_cand, {
        "used_rmt_virtual_target": used_rmt,
        "delta_w_rel_norm": round(dw_norm / w_norm, 5),
        "mimo_gm_db": stab["mimo_gain_margin_db"],
    }


def run_discrete_event_scheduler_e(
    plant: Any,
    controller: Any,
    evaluator: EvaluatorD1,
    channel_specs: Sequence[ChannelActuatorSpec] | None = None,
    update_stride: int = 256,
    bg_deadline_ms: float = 15.0,
    fg_budget_us: float | None = None,
    simulate_cpu_load_factor: float = 1.0,
    enable_bg_updates: bool = True,
    bg_critical_section_us: float = 25.0,
    bg_swap_lock_us: float | None = None,
    model_fg_preempts_bg: bool = True,
    allow_overlapping_bg: bool = False,
    use_rmt_virtual_target: bool = True,
) -> dict[str, Any]:
    """
    Execute Phase E discrete-event `heapq` FG/BG scheduler end-to-end (`BUG-054`):
      - FG_TICK (prio 0) preempts active BG CPU progress when `model_fg_preempts_bg=True`.
      - BG critical section (`bg_critical_section_us` at launch, `bg_swap_lock_us` at commit)
        blocks FG ticks, triggering measured `fg_overruns`, `foreground_blocked_measured`, and
        1-sample zero-order hold when `effective_fg_us > fg_budget_us`.
      - Single-CPU BG overlap guard prevents concurrent BG jobs (`bg_overlaps_skipped`).
      - RMT virtual-sensing BG updates optimize on `(G_hat_ctrl, O * d_mon_hat)`.
      - Evaluates heterogeneous per-channel SI bounds and passive-vs-active metrics.
    """
    specs = tuple(channel_specs if channel_specs is not None else plant.channel_specs)
    plant.reset()
    controller.reset_state()
    N = int(plant.N_total)
    fs_hz = int(plant.fs_hz)
    dt_us = 1e6 / float(fs_hz)
    fg_budget = dt_us if fg_budget_us is None else float(fg_budget_us)
    bg_deadline_us = float(bg_deadline_ms) * 1e3
    swap_lock_us = float(bg_critical_section_us) if bg_swap_lock_us is None else float(bg_swap_lock_us)
    valid_ref = plant._ref_valid > 0.5

    x_ring = np.zeros((plant.R, update_stride), dtype=np.float64)
    y_ring = np.zeros((plant.E, update_stride), dtype=np.float64)
    u_ring = np.zeros((plant.B, update_stride), dtype=np.float64)
    ring_pos = 0

    fg_times_us: list[float] = []
    fg_effective_times_us: list[float] = []
    bg_times_ms: list[float] = []
    bg_wall_times_ms: list[float] = []
    fg_overruns = 0
    fg_blocked_by_bg_events = 0
    bg_jobs_launched = 0
    bg_overlaps_skipped = 0
    bg_commits = 0
    bg_deadline_misses = 0
    bg_rmt_steps = 0
    stale_weight_steps = 0
    bg_stale_active = False
    u_hold = np.zeros(plant.B, dtype=np.float64)

    bg_in_flight: dict[str, Any] | None = None
    cpu_busy_until_us = 0.0
    next_job_id = 1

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

                    fg_block_wait_us = max(0.0, cpu_busy_until_us - t_now)
                    t0 = time.perf_counter_ns()
                    x_now = plant.peek_current_ref(1)
                    u_cmd = controller.compute_sample_command(x_now, valid_ref_flags=valid_ref)
                    t1 = time.perf_counter_ns()
                    fg_us = ((t1 - t0) / 1e3) * float(simulate_cpu_load_factor)
                    effective_fg_us = fg_us + fg_block_wait_us
                    fg_times_us.append(fg_us)
                    fg_effective_times_us.append(effective_fg_us)

                    if model_fg_preempts_bg and bg_in_flight is not None:
                        bg_in_flight["preempt_us"] += fg_us

                    if effective_fg_us > fg_budget:
                        fg_overruns += 1
                        if fg_block_wait_us > 0.0:
                            fg_blocked_by_bg_events += 1
                        u_apply_cmd = u_hold.copy()
                    else:
                        u_apply_cmd = u_cmd
                        u_hold = u_cmd.copy()

                    frame = plant.step(u_apply_cmd[:, None])
                    controller.observe_applied_frame(frame)

                    if bg_stale_active or (bg_in_flight is not None and t_now > float(bg_in_flight["t_deadline"])):
                        stale_weight_steps += 1

                    if enable_bg_updates:
                        x_ring[:, ring_pos] = frame.x_ref_meas[:, 0]
                        y_ring[:, ring_pos] = frame.y_mon_meas[:, 0]
                        u_ring[:, ring_pos] = frame.u_applied_prev[:, 0]
                        ring_pos += 1
                        if ring_pos >= update_stride:
                            ring_pos = 0
                            heapq.heappush(
                                pq,
                                (
                                    t_now + 1.0,
                                    1,
                                    ev_seq,
                                    "BG_LAUNCH",
                                    (x_ring.copy(), y_ring.copy(), u_ring.copy(), t_now + bg_deadline_us),
                                ),
                            )
                            ev_seq += 1

                    if sample_idx + 1 < N:
                        heapq.heappush(pq, ((sample_idx + 1) * dt_us, 0, ev_seq, "FG_TICK", sample_idx + 1))
                        ev_seq += 1

                elif etype == "BG_LAUNCH":
                    if (not allow_overlapping_bg) and (bg_in_flight is not None):
                        bg_overlaps_skipped += 1
                        continue

                    x_snap, y_snap, u_snap, t_deadline = payload
                    bg_jobs_launched += 1
                    cpu_busy_until_us = max(cpu_busy_until_us, t_now + float(bg_critical_section_us))

                    tb0 = time.perf_counter_ns()
                    W_cand, bg_info = _run_bg_adaptive_step_e(
                        controller.W_ff.astype(np.float64),
                        x_snap,
                        y_snap,
                        u_snap,
                        controller.G_hat_mon.astype(np.float64),
                        getattr(controller, "G_hat_ctrl", controller.public_model.G_hat_ctrl).astype(np.float64),
                        controller.public_model.rmt_O_filter,
                        controller.F_hat.astype(np.float64),
                        controller.public_model.model_uncertainty_rel,
                        fs_hz=fs_hz,
                        cg_iters=4,
                        use_rmt_virtual_target=use_rmt_virtual_target,
                    )
                    tb1 = time.perf_counter_ns()
                    bg_us = ((tb1 - tb0) / 1e3) * float(simulate_cpu_load_factor)
                    bg_times_ms.append(bg_us / 1e3)
                    if bg_info.get("used_rmt_virtual_target"):
                        bg_rmt_steps += 1

                    job_id = next_job_id
                    next_job_id += 1
                    bg_in_flight = {
                        "job_id": job_id,
                        "t_launch": t_now,
                        "t_deadline": t_deadline,
                        "bg_us": bg_us,
                        "preempt_us": 0.0,
                        "W_cand": W_cand,
                    }
                    heapq.heappush(pq, (t_now + bg_us, 2, ev_seq, "BG_COMPLETE", job_id))
                    ev_seq += 1

                elif etype == "BG_COMPLETE":
                    job_id = int(payload)
                    if bg_in_flight is None or job_id != bg_in_flight["job_id"]:
                        continue

                    pending_preempt = float(bg_in_flight["preempt_us"])
                    if model_fg_preempts_bg and pending_preempt > 1e-6:
                        bg_in_flight["preempt_us"] = 0.0
                        heapq.heappush(pq, (t_now + pending_preempt, 2, ev_seq, "BG_COMPLETE", job_id))
                        ev_seq += 1
                        continue

                    bg_wall_times_ms.append((t_now - float(bg_in_flight["t_launch"])) / 1e3)
                    t_deadline = float(bg_in_flight["t_deadline"])
                    W_cand = bg_in_flight["W_cand"]
                    bg_in_flight = None

                    if t_now <= t_deadline:
                        cpu_busy_until_us = max(cpu_busy_until_us, t_now + swap_lock_us)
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
    p_orig_A = None if priv.d_eval_orig_A is None else priv.d_eval_orig_A[:, s0:s1]
    met = evaluate_multiband_active_metrics(
        p_off_B=priv.d_eval_off[:, s0:s1],
        p_on_C=priv.p_eval_on[:, s0:s1],
        eval_coords=evaluator._eval_coords,
        room_dims=evaluator._room_dims,
        fs_hz=float(fs_hz),
        q_weights=evaluator._q_weights,
        p_orig_A=p_orig_A,
    )
    met["passive_vs_active_separation_enforced"] = bool(p_orig_A is not None)
    si_audit = check_channel_si_bounds(
        priv.u_applied, priv.x_cone_m, priv.p_elec_w, specs, eval_start_sample=s0,
    )
    fg_arr = np.asarray(fg_times_us, dtype=np.float64)
    fg_eff_arr = np.asarray(fg_effective_times_us, dtype=np.float64)
    bg_arr = np.asarray(bg_times_ms, dtype=np.float64) if bg_times_ms else np.zeros(1, dtype=np.float64)
    bg_wall_arr = np.asarray(bg_wall_times_ms, dtype=np.float64) if bg_wall_times_ms else bg_arr

    return {
        "scheduler_type": "true_discrete_event_heapq_e0_preemptive_rmt",
        "hardware_scope_note": "Host Python timing, tracemalloc, and process RSS ONLY; HARDWARE_MCU_TIMING = NOT VERIFIED.",
        "fs_hz": fs_hz,
        "n_samples_run": int(N),
        "dtype": str(controller.dtype),
        "fg_budget_us": round(fg_budget, 2),
        "fg_mean_us": round(float(np.mean(fg_arr)), 3),
        "fg_p95_us": round(float(np.percentile(fg_arr, 95.0)), 3),
        "fg_p99_us": round(float(np.percentile(fg_arr, 99.0)), 3),
        "fg_max_us": round(float(np.max(fg_arr)), 3),
        "fg_effective_max_us": round(float(np.max(fg_eff_arr)), 3),
        "fg_overruns": int(fg_overruns),
        "fg_blocked_by_bg_events": int(fg_blocked_by_bg_events),
        "foreground_blocked_measured": bool(fg_overruns > 0),
        "bg_deadline_ms": float(bg_deadline_ms),
        "bg_jobs_launched": int(bg_jobs_launched),
        "bg_overlaps_skipped": int(bg_overlaps_skipped),
        "bg_commits": int(bg_commits),
        "bg_deadline_misses": int(bg_deadline_misses),
        "bg_rmt_steps": int(bg_rmt_steps),
        "stale_weight_steps": int(stale_weight_steps),
        "bg_cpu_mean_ms": round(float(np.mean(bg_arr)), 3),
        "bg_cpu_max_ms": round(float(np.max(bg_arr)), 3),
        "bg_wall_mean_ms": round(float(np.mean(bg_wall_arr)), 3),
        "bg_wall_max_ms": round(float(np.max(bg_wall_arr)), 3),
        "controller_ndarray_kb": round(controller.state_bytes() / 1024.0, 3),
        "tracemalloc_peak_kb": round(peak_heap_bytes / 1024.0, 2),
        "process_rss_before_mb": round(rss_before_mb, 2),
        "process_rss_after_mb": round(rss_after_mb, 2),
        "u_peak_v": si_audit["u_peak_v"],
        "x_peak_mm": si_audit["x_peak_mm"],
        "p_avg_max_w": si_audit["p_avg_max_w"],
        "within_si_bounds": si_audit["within_si_bounds"],
        "si_feasibility_status": si_audit["si_feasibility_status"],
        "illegal_truth_accesses": evaluator.illegal_access_count,
        "metrics": met,
    }
