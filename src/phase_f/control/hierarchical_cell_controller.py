"""
hierarchical_cell_controller.py
Phase F (M2 — F4) — 3-Layer Causal Hierarchical Cell Streaming Controller:
  - Layer 1 (L1): Fast local dual-mic p-v_n directional impedance loop (w_out = p_mid + rho0*c0*v_x)
  - Layer 2 (L2): Mid-layer aperture MIMO FIR + online leaky NLMS-FxLMS coordinator with
                  F_ref/F_hat neutralization, MIMO Nyquist small-gain margin, and desired-sound gate
  - Layer 3 (L3): Strictly low-passed (<= 220 Hz) LF/flanking/interior trim coordinator
                  preserving 300-3400 Hz indoor speech/music/alarms
  - Streaming I/O delay `K_io in {1, 2, 4, 8, 16}`, optional `heapq` FG/BG rate scheduler,
    `PhaseFWatchdogMonitor`, and per-sample [0, N) heterogeneous SI QP (`HeterogeneousActuatorProjectorE`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import time
from typing import Any, Sequence

from numba import njit
import numpy as np
import scipy.signal as signal

from src.dsp.actuator_constraints_e import (
    ChannelActuatorSpec,
    HeterogeneousActuatorProjectorE,
    _numba_hetero_excursion_qp_core,
    check_channel_si_bounds,
)
from src.dsp.feedback_stabilizer_m45 import compute_mimo_nyquist_stability_margin
from src.dsp.streaming_plant_c1 import MeasuredFrame
from src.evaluation.contract_d1 import linear_mimo_apply
from src.phase_f.control.desired_sound_preservation import (
    DesiredSoundPreserver,
    compute_desired_sound_preservation_metrics,
)
from src.phase_f.control.kio_latency_controller import (
    ALLOWED_K_IO_SAMPLES,
    FeedbackNeutralizer,
    KioLatencySpec,
    PhaseFWatchdogMonitor,
    compute_kio_latency_budget,
)
from src.phase_f.integrity.reporting_schema import compute_linear_energy_abc_metrics
from src.physics.modal_solver import AIR_DENSITY_DEFAULT, SPEED_OF_SOUND_DEFAULT


@dataclass(frozen=True)
class HierarchicalControllerConfig:
    """Configuration for 3-layer causal hierarchical streaming ANC controller."""

    fs_hz: int = 4800
    k_io_samples: int = 2
    io_delay_samples: int | None = None
    electrical_delay_us: float = 100.0
    l1_impedance_gain: float = 0.08
    l2_mu_fxlms: float = 0.025
    l2_leak_fxlms: float = 0.002
    l3_trim_gain: float = 0.12
    l3_cutoff_hz: float = 220.0
    l3_mu_adapt: float = 0.004
    l3_leak: float = 0.01
    dx_pv_m: float = 0.03
    w_reg_hz: float = 8.0
    in_out_gate_ratio: float = 1.15
    min_adapt_gate: float = 0.05
    robust_x_ratio: float = 0.92
    robust_v_ratio: float = 0.96
    max_mimo_sv: float = 0.50
    bg_chunk_samples: int = 64
    bg_deadline_ms: float = 16.0
    warmup_samples: int = 120
    aux_ref_start_idx: int | None = None


@njit(fastmath=False)
def _numba_sim_si_channel_f4(
    ub: np.ndarray,
    A: np.ndarray,
    Bv: np.ndarray,
    Ci: np.ndarray,
    Di: float,
    Cx: np.ndarray,
    Dx: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = ub.shape[0]
    i_arr = np.zeros(N, dtype=np.float64)
    x_arr = np.zeros(N, dtype=np.float64)
    p_arr = np.zeros(N, dtype=np.float64)
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    for n in range(N):
        vn = ub[n]
        iv = Ci[0] * s0 + Ci[1] * s1 + Ci[2] * s2 + Di * vn
        xv = Cx[0] * s0 + Cx[1] * s1 + Cx[2] * s2 + Dx * vn
        i_arr[n] = iv
        x_arr[n] = xv
        p_arr[n] = vn * iv
        ns0 = A[0, 0] * s0 + A[0, 1] * s1 + A[0, 2] * s2 + Bv[0] * vn
        ns1 = A[1, 0] * s0 + A[1, 1] * s1 + A[1, 2] * s2 + Bv[1] * vn
        ns2 = A[2, 0] * s0 + A[2, 1] * s1 + A[2, 2] * s2 + Bv[2] * vn
        s0 = ns0
        s1 = ns1
        s2 = ns2
    return i_arr, x_arr, p_arr


def audit_si_strict_full_episode(
    u_seq: np.ndarray,
    channel_specs: Sequence[ChannelActuatorSpec],
    fs_hz: int,
) -> dict[str, Any]:
    """Strict [0, N) SI audit with tol_ratio=1.0 and 0.25s rolling power window."""
    B, N = u_seq.shape
    i_arr = np.zeros((B, N), dtype=np.float64)
    x_arr = np.zeros((B, N), dtype=np.float64)
    p_arr = np.zeros((B, N), dtype=np.float64)
    for b, spec in enumerate(channel_specs):
        ss = spec.discrete_ss
        ib, xb, pb = _numba_sim_si_channel_f4(
            np.ascontiguousarray(u_seq[b], dtype=np.float64),
            ss.A,
            ss.B,
            ss.C_i,
            float(ss.D_i),
            ss.C_x,
            float(ss.D_x),
        )
        i_arr[b] = ib
        x_arr[b] = xb
        p_arr[b] = pb

    chk = check_channel_si_bounds(
        u_seq, x_arr, p_arr, channel_specs, eval_start_sample=0, tol_ratio=1.0
    )
    win_s = max(1, int(round(0.25 * fs_hz)))
    max_p_win = float(chk["p_avg_max_w"])
    p_win_ok = True
    for b, spec in enumerate(channel_specs):
        pb = np.maximum(p_arr[b], 0.0)
        if pb.size >= win_s:
            cs = np.concatenate([[0.0], np.cumsum(pb)])
            w_pk = float(np.max((cs[win_s:] - cs[:-win_s]) / float(win_s)))
        else:
            w_pk = float(np.mean(pb))
        max_p_win = max(max_p_win, w_pk)
        if w_pk > spec.effective_pmax_w + 1e-6:
            p_win_ok = False
    return {
        "si_eval_start_sample": 0,
        "n_samples_checked": int(N),
        "max_v_peak_v": float(chk["u_peak_v"]),
        "max_x_peak_mm": float(chk["x_peak_mm"]),
        "max_p_active_w": float(chk["p_avg_max_w"]),
        "max_p_window_025s_w": round(max_p_win, 4),
        "within_full_episode_si_bounds": bool(chk["within_si_bounds"] and p_win_ok),
    }


@njit(fastmath=False)
def _numba_hierarchical_stream_core(
    x_ref_prim: np.ndarray,      # (R, N)
    d_ifm_prim: np.ndarray,      # (M_if, N)
    d_ifp_prim: np.ndarray,      # (M_if, N)
    d_mon_prim: np.ndarray,      # (M_mon, N)
    W_l2_init: np.ndarray,       # (B, R, L_w)
    K_l1: np.ndarray,            # (B, M_if)
    K_l3_init: np.ndarray,       # (B, M_mon)
    P_preserve: np.ndarray,      # (B, B)
    F_true: np.ndarray,          # (R, B, L_f)
    F_hat: np.ndarray,           # (R, B, L_f)
    G_ifm_true: np.ndarray,      # (M_if, B, L_g)
    G_ifp_true: np.ndarray,      # (M_if, B, L_g)
    G_wout_hat: np.ndarray,      # (M_if, B, L_g)
    G_mon_true: np.ndarray,      # (M_mon, B, L_gm)
    G_mon_hat: np.ndarray,       # (M_mon, B, L_gm)
    b_int: np.ndarray,           # (2,) bilinear integrator num
    a_int: np.ndarray,           # (2,) bilinear integrator den (a_int[0]==1)
    sos_l3: np.ndarray,          # (n_sec, 6) lowpass <= 220 Hz
    inv_rho_dx: float,
    rho_c: float,
    A_b: np.ndarray,
    B_b: np.ndarray,
    C_xh_b: np.ndarray,
    g_xh_b: np.ndarray,
    C_i_b: np.ndarray,
    D_i_b: np.ndarray,
    v_lim_b: np.ndarray,
    x_lim_b: np.ndarray,
    pmax_w_b: np.ndarray,
    lam_slew: float,
    pow_alpha: float,
    k_io: int,
    mu_fxlms: float,
    leak_fxlms: float,
    mu_l3: float,
    leak_l3: float,
    in_out_gate_ratio: float,
    min_adapt_gate: float,
    warmup_samples: int,
    use_dual_mic_pv: int,
    l3_active_mask: np.ndarray,  # (B,) 1.0 or 0.0
    aux_ref_start_idx: int,      # >= R disables; < R low-passes r >= aux_ref_start_idx <= l3_cutoff_hz
) -> tuple[np.ndarray, np.ndarray, int, float, float, float]:
    """
    Sample-accurate 3-layer causal closed-loop streaming core:
      L1: Local p-v_n directional impedance loop using causal w_out
      L2: MIMO FIR feedforward + F_ref/F_hat neutralization + desired-gated online FxLMS
      L3: Strictly low-passed (<= 220 Hz) interior/flanking trim + speech-band projector
      SI: Per-sample heterogeneous excursion/voltage/power QP + K_io streaming delay
    """
    R, N = x_ref_prim.shape
    B, _, L_w = W_l2_init.shape
    M_if = d_ifm_prim.shape[0]
    M_mon = d_mon_prim.shape[0]
    L_f = F_true.shape[2]
    L_g = G_ifm_true.shape[2]
    L_gm = G_mon_true.shape[2]
    L_hist = max(L_f, max(L_g, L_gm)) + max(k_io, 1) + L_w + 4
    n_sec = sos_l3.shape[0]

    W_l2 = W_l2_init.copy()
    K_l3 = K_l3_init.copy()
    u_app_hist = np.zeros((B, L_hist), dtype=np.float64)
    u_pipe = np.zeros((B, max(k_io, 1)), dtype=np.float64)
    x_neut_hist = np.zeros((R, L_w + L_g), dtype=np.float64)
    x_fx_buf = np.zeros((M_if, B, R, L_w), dtype=np.float64)

    # Bilinear integrator states for L1 directional velocity + L1 low-pass states (<= 250 Hz)
    vx_in_prev = np.zeros(M_if, dtype=np.float64)
    vx_out_prev = np.zeros(M_if, dtype=np.float64)
    l1_zi = np.zeros((M_if, n_sec, 2), dtype=np.float64)
    w_out_lp = np.zeros(M_if, dtype=np.float64)

    # L3 SOS low-pass states for interior monitor signals (M_mon, n_sec, 2)
    l3_zi = np.zeros((M_mon, n_sec, 2), dtype=np.float64)
    e_mon_lp = np.zeros(M_mon, dtype=np.float64)
    e_mon_lp_hist = np.zeros((M_mon, L_gm + 2), dtype=np.float64)
    # SOS low-pass states for interior auxiliary reference mics (r >= aux_ref_start_idx)
    ref_lp_zi = np.zeros((R, n_sec, 2), dtype=np.float64)

    # Per-channel SI projector states
    s_state = np.zeros((B, 3), dtype=np.float64)
    v_prev = np.zeros(B, dtype=np.float64)
    p_win = np.zeros(B, dtype=np.float64)

    u_app_full = np.zeros((B, N), dtype=np.float64)
    u_cmd_full = np.zeros((B, N), dtype=np.float64)
    n_proj_total = 0

    ema_wout = 1e-12
    ema_win = 1e-12
    gate_sum = 0.0
    gate_cnt = 0

    u_raw = np.zeros((B, 1), dtype=np.float64)
    u_mix = np.zeros(B, dtype=np.float64)
    u_fb = np.zeros(B, dtype=np.float64)
    w_out_n = np.zeros(M_if, dtype=np.float64)
    w_in_n = np.zeros(M_if, dtype=np.float64)

    for n in range(N):
        # 1. Measure exterior refs with physical acoustic feedback F_true and neutralize with F_hat
        for r in range(R):
            x_m = x_ref_prim[r, n]
            fb_t = 0.0
            fb_h = 0.0
            for b in range(B):
                for k in range(1, L_f):
                    ua = u_app_hist[b, L_hist - k]
                    fb_t += F_true[r, b, k] * ua
                    fb_h += F_hat[r, b, k] * ua
            x_neut = (x_m + fb_t) - fb_h
            if r >= aux_ref_start_idx:
                val_r = x_neut
                for s_idx in range(n_sec):
                    b0 = sos_l3[s_idx, 0]
                    b1 = sos_l3[s_idx, 1]
                    b2 = sos_l3[s_idx, 2]
                    a1 = sos_l3[s_idx, 4]
                    a2 = sos_l3[s_idx, 5]
                    y_r = b0 * val_r + ref_lp_zi[r, s_idx, 0]
                    ref_lp_zi[r, s_idx, 0] = b1 * val_r - a1 * y_r + ref_lp_zi[r, s_idx, 1]
                    ref_lp_zi[r, s_idx, 1] = b2 * val_r - a2 * y_r
                    val_r = y_r
                x_neut = val_r
            for k in range(L_w + L_g - 1, 0, -1):
                x_neut_hist[r, k] = x_neut_hist[r, k - 1]
            x_neut_hist[r, 0] = x_neut

        # 2. Measure dual-mic interface pressures & separate directional w_out / w_in
        e_out_sq = 0.0
        e_in_sq = 0.0
        for m in range(M_if):
            pm = d_ifm_prim[m, n]
            pp = d_ifp_prim[m, n]
            for b in range(B):
                for l in range(L_g):
                    ua = u_app_hist[b, L_hist - 1 - l]
                    pm += G_ifm_true[m, b, l] * ua
                    pp += G_ifp_true[m, b, l] * ua
            if use_dual_mic_pv == 1:
                p_mid = 0.5 * (pm + pp)
                x_in_int = -(pp - pm) * inv_rho_dx
                v_x = b_int[0] * x_in_int + b_int[1] * vx_in_prev[m] - a_int[1] * vx_out_prev[m]
                vx_in_prev[m] = x_in_int
                vx_out_prev[m] = v_x
                wo = p_mid + rho_c * v_x
                wi = p_mid - rho_c * v_x
            else:
                wo = pp
                wi = pm
            w_out_n[m] = wo
            w_in_n[m] = wi
            e_out_sq += wo * wo
            e_in_sq += wi * wi
            # Causal speech-preserving low-pass (<= l3_cutoff_hz) on L1 feedback path
            val_l1 = wo
            for s_idx in range(n_sec):
                b0 = sos_l3[s_idx, 0]
                b1 = sos_l3[s_idx, 1]
                b2 = sos_l3[s_idx, 2]
                a1 = sos_l3[s_idx, 4]
                a2 = sos_l3[s_idx, 5]
                y_l1 = b0 * val_l1 + l1_zi[m, s_idx, 0]
                l1_zi[m, s_idx, 0] = b1 * val_l1 - a1 * y_l1 + l1_zi[m, s_idx, 1]
                l1_zi[m, s_idx, 1] = b2 * val_l1 - a2 * y_l1
                val_l1 = y_l1
            w_out_lp[m] = val_l1

        e_out_sq /= float(max(M_if, 1))
        e_in_sq /= float(max(M_if, 1))
        ema_wout = 0.85 * ema_wout + 0.15 * e_out_sq
        ema_win = 0.85 * ema_win + 0.15 * e_in_sq
        ratio_io = ema_win / max(ema_wout, 1e-24)
        if ratio_io <= in_out_gate_ratio:
            gamma_des = 1.0
        else:
            gamma_des = in_out_gate_ratio / max(ratio_io, 1e-12)
            if gamma_des < min_adapt_gate:
                gamma_des = min_adapt_gate

        # 3. Measure interior monitor mics and apply L3 strict low-pass (<= 220 Hz)
        for m in range(M_mon):
            ym = d_mon_prim[m, n]
            for b in range(B):
                for l in range(L_gm):
                    ym += G_mon_true[m, b, l] * u_app_hist[b, L_hist - 1 - l]
            val = ym
            for s_idx in range(n_sec):
                b0 = sos_l3[s_idx, 0]
                b1 = sos_l3[s_idx, 1]
                b2 = sos_l3[s_idx, 2]
                a1 = sos_l3[s_idx, 4]
                a2 = sos_l3[s_idx, 5]
                y_sec = b0 * val + l3_zi[m, s_idx, 0]
                l3_zi[m, s_idx, 0] = b1 * val - a1 * y_sec + l3_zi[m, s_idx, 1]
                l3_zi[m, s_idx, 1] = b2 * val - a2 * y_sec
                val = y_sec
            e_mon_lp[m] = val
            for l_h in range(L_gm + 1, 0, -1):
                e_mon_lp_hist[m, l_h] = e_mon_lp_hist[m, l_h - 1]
            e_mon_lp_hist[m, 0] = val

        # 4. Combine L1 (speech-safe local p-v_n) + L2 (feedforward FIR) + L3 (LF trim <= 220 Hz)
        #    Apply P_preserve to feedback (u1 + u3) while keeping exterior feedforward u2 full-rank
        u_fb = np.zeros(B, dtype=np.float64)
        for b in range(B):
            u1 = 0.0
            for m in range(M_if):
                u1 -= K_l1[b, m] * w_out_lp[m]

            u2 = 0.0
            for r in range(R):
                for k in range(L_w):
                    u2 += W_l2[b, r, k] * x_neut_hist[r, k]

            u3 = 0.0
            if l3_active_mask[b] > 0.5:
                for m in range(M_mon):
                    u3 -= K_l3[b, m] * e_mon_lp[m]

            u_mix[b] = u2
            u_fb[b] = u1 + u3

        for b in range(B):
            acc_fb = 0.0
            for c in range(B):
                acc_fb += P_preserve[b, c] * u_fb[c]
            u_tot_b = u_mix[b] + acc_fb
            u_raw[b, 0] = u_tot_b
            u_cmd_full[b, n] = u_tot_b

        # 5. Per-sample causal heterogeneous SI excursion/voltage/power QP
        u_proj, n_p, _ = _numba_hetero_excursion_qp_core(
            u_raw,
            s_state,
            v_prev,
            p_win,
            A_b,
            B_b,
            C_xh_b,
            g_xh_b,
            C_i_b,
            D_i_b,
            v_lim_b,
            x_lim_b,
            pmax_w_b,
            lam_slew,
            pow_alpha,
        )
        n_proj_total += n_p

        # 6. Causal K_io streaming I/O buffer
        if k_io <= 1:
            u_out_n = u_proj[:, 0]
        else:
            u_out_n = u_pipe[:, 0].copy()
            for j in range(k_io - 2):
                u_pipe[:, j] = u_pipe[:, j + 1]
            u_pipe[:, k_io - 2] = u_proj[:, 0]

        for b in range(B):
            u_app_full[b, n] = u_out_n[b]
            for idx in range(L_hist - 1):
                u_app_hist[b, idx] = u_app_hist[b, idx + 1]
            u_app_hist[b, L_hist - 1] = u_out_n[b]

        # 7. Online desired-gated leaky NLMS-FxLMS update for L2 & slow LF trim update for L3
        if n >= warmup_samples:
            gate_sum += gamma_des
            gate_cnt += 1

            if mu_fxlms > 0.0:
                norm_xf = 1e-6
                for m in range(M_if):
                    for b in range(B):
                        for r in range(R):
                            acc_x = 0.0
                            for l in range(L_g):
                                acc_x += G_wout_hat[m, b, l] * x_neut_hist[r, l]
                            for k in range(L_w - 1, 0, -1):
                                x_fx_buf[m, b, r, k] = x_fx_buf[m, b, r, k - 1]
                            x_fx_buf[m, b, r, 0] = acc_x
                            norm_xf += acc_x * acc_x

                step = (mu_fxlms * gamma_des) / (norm_xf * float(L_w))
                one_m_leak = 1.0 - leak_fxlms
                for b in range(B):
                    for r in range(R):
                        for k in range(L_w):
                            grad = 0.0
                            for m in range(M_if):
                                grad += w_out_n[m] * x_fx_buf[m, b, r, k]
                            W_l2[b, r, k] = (
                                one_m_leak * W_l2[b, r, k]
                                + leak_fxlms * W_l2_init[b, r, k]
                                - step * grad
                            )

            if mu_l3 > 0.0 and (n & 15) == 0:
                e_mon_pow = 1e-6
                for m in range(M_mon):
                    e_mon_pow += e_mon_lp[m] * e_mon_lp[m]
                step_l3 = (mu_l3 * gamma_des) / (e_mon_pow * float(max(B * M_mon, 1)))
                one_m_l3 = 1.0 - leak_l3
                for b in range(B):
                    if l3_active_mask[b] > 0.5:
                        for m_in in range(M_mon):
                            grad_l3 = 0.0
                            for m_out in range(M_mon):
                                fe_val = 0.0
                                for l in range(L_gm):
                                    fe_val += G_mon_hat[m_out, b, l] * (-e_mon_lp_hist[m_in, l])
                                grad_l3 += e_mon_lp[m_out] * fe_val
                            k_new = one_m_l3 * K_l3[b, m_in] + leak_l3 * K_l3_init[b, m_in] - step_l3 * grad_l3
                            if k_new > 0.5:
                                k_new = 0.5
                            elif k_new < -0.5:
                                k_new = -0.5
                            K_l3[b, m_in] = k_new

    dw_norm = 0.0
    for b in range(B):
        for r in range(R):
            for k in range(L_w):
                d = W_l2[b, r, k] - W_l2_init[b, r, k]
                dw_norm += d * d
    mean_gate = gate_sum / float(max(gate_cnt, 1))
    return u_app_full, u_cmd_full, n_proj_total, float(np.sqrt(dw_norm)), mean_gate, float(ema_win / max(ema_wout, 1e-24))


class HierarchicalCellController:
    """
    Stateful block/sample 3-layer causal hierarchical controller compatible with
    `KioStreamingEpisodeHarness`, synchronous `K_io in {1, 2, 4, 8, 16}` blocks,
    and discrete-event `heapq` FG/BG scheduling (`fg_step`, `run_bg_job`, `commit_bg_job`).
    """

    def __init__(
        self,
        *,
        W_l2_init: np.ndarray,
        F_hat: np.ndarray,
        G_wout_hat: np.ndarray,
        channel_specs: Sequence[ChannelActuatorSpec],
        config: HierarchicalControllerConfig | None = None,
        K_l1: np.ndarray | None = None,
        K_l3_init: np.ndarray | None = None,
        P_preserve: np.ndarray | None = None,
        l3_active_mask: np.ndarray | None = None,
    ) -> None:
        self.cfg = config or HierarchicalControllerConfig()
        self.W_init = np.asarray(W_l2_init, dtype=np.float64).copy()
        self.B, self.R, self.L_w = self.W_init.shape
        self.channel_specs = tuple(channel_specs)
        if len(self.channel_specs) != self.B:
            raise ValueError(f"channel_specs len {len(self.channel_specs)} != B={self.B}")

        self.fs_hz = int(self.cfg.fs_hz)
        self.blk = int(max(self.cfg.k_io_samples, 1))
        self.io_delay = (
            self.blk if self.cfg.io_delay_samples is None else int(self.cfg.io_delay_samples)
        )
        self.bg_chunk = int(max(self.cfg.bg_chunk_samples, self.blk))
        self.update_stride = self.bg_chunk

        self.G_wout_hat = np.asarray(G_wout_hat, dtype=np.float64).copy()
        self.M_if = self.G_wout_hat.shape[0]
        self.L_g = self.G_wout_hat.shape[2]

        self.K_l1 = (
            np.asarray(K_l1, dtype=np.float64).copy()
            if K_l1 is not None
            else np.zeros((self.B, self.M_if), dtype=np.float64)
        )
        self.K_l3_init = (
            np.asarray(K_l3_init, dtype=np.float64).copy()
            if K_l3_init is not None
            else np.zeros((self.B, max(self.M_if, 1)), dtype=np.float64)
        )
        self.P_preserve = (
            np.asarray(P_preserve, dtype=np.float64).copy()
            if P_preserve is not None
            else np.eye(self.B, dtype=np.float64)
        )
        self.l3_active_mask = (
            np.asarray(l3_active_mask, dtype=np.float64).copy()
            if l3_active_mask is not None
            else np.ones(self.B, dtype=np.float64)
        )

        self.neutralizer = FeedbackNeutralizer(F_hat, k_min_fb=1)
        self.preserver = DesiredSoundPreserver(
            fs_hz=self.fs_hz,
            l3_cutoff_hz=self.cfg.l3_cutoff_hz,
            min_adapt_gate=self.cfg.min_adapt_gate,
            in_out_gate_ratio=self.cfg.in_out_gate_ratio,
            P_preserve_ch=self.P_preserve,
        )
        self.projector = HeterogeneousActuatorProjectorE(
            channel_specs=self.channel_specs,
            fs_hz=self.fs_hz,
            mode="state_space_excursion_qp",
            robust_x_ratio=self.cfg.robust_x_ratio,
            robust_v_ratio=self.cfg.robust_v_ratio,
        )
        vmax_min = float(min(s.effective_vmax_v for s in self.channel_specs))
        self.watchdog = PhaseFWatchdogMonitor(
            fs_hz=self.fs_hz,
            div_threshold_db=3.5,
            div_hold_s=0.50,
            cooldown_s=0.75,
            vmax_v=vmax_min,
        )
        self.reset()

    def reset(self) -> None:
        self.W = self.W_init.copy()
        self.K_l3 = self.K_l3_init.copy()
        self.neutralizer.reset()
        self.preserver.reset()
        self.projector.reset()
        self.watchdog.reset()

        self._x_hist = np.zeros((self.R, max(self.L_w - 1, 1)), dtype=np.float64)
        self._x_neut_bg = np.zeros((self.R, self.L_w + self.L_g), dtype=np.float64)
        self._u_pipe = np.zeros((self.B, max(self.io_delay, 1)), dtype=np.float64)
        self._last_u_cmd = np.zeros((self.B, max(self.blk, 1)), dtype=np.float64)
        self._chunk_max_x_util = 0.0
        self._in_bypass = False
        self._samples_seen = 0
        self._block_idx = 0
        self._bg_fill = 0
        self._bg_x = np.zeros((self.R, self.bg_chunk), dtype=np.float64)
        self._bg_p = np.zeros((self.K_l3.shape[1], self.bg_chunk), dtype=np.float64)
        self._bg_u = np.zeros((self.B, self.bg_chunk), dtype=np.float64)
        self._bg_uc = np.zeros((self.B, self.bg_chunk), dtype=np.float64)
        self.step_times_us: list[float] = []
        self.bg_update_times_us: list[float] = []
        self.adapt_gates: list[float] = []

    def estimate_streaming_ram_bytes(self) -> int:
        arrs = (
            self.W,
            self.W_init,
            self.K_l1,
            self.K_l3,
            self.P_preserve,
            self.G_wout_hat,
            self._x_hist,
            self._x_neut_bg,
            self._u_pipe,
            self._bg_x,
            self._bg_p,
            self._bg_u,
            self._bg_uc,
        )
        return int(sum(a.nbytes for a in arrs))

    def fg_step(self, frame: MeasuredFrame) -> np.ndarray:
        """Foreground ISR step (`MeasuredFrame -> u_applied_next`) safe for `heapq` scheduling."""
        t0 = time.perf_counter()
        K = frame.sample_count
        self._block_idx += 1
        self._samples_seen += K

        x_neut = self.neutralizer.neutralize(frame.x_ref_meas, frame.u_applied_prev)
        if self.L_w > 1:
            x_ext = np.concatenate([self._x_hist, x_neut], axis=1)
            self._x_hist[:] = x_ext[:, -(self.L_w - 1) :]
        else:
            x_ext = x_neut

        if self._in_bypass:
            u_cmd = np.zeros((self.B, K), dtype=np.float64)
        else:
            # Vectorized L2 feedforward FIR
            if K == 1:
                x_rev = x_ext[:, ::-1]
                u_l2 = (self.W.reshape(self.B, -1) @ x_rev.ravel())[:, None]
            else:
                u_l2 = np.zeros((self.B, K), dtype=np.float64)
                W_mat = self.W
                for k in range(self.L_w):
                    start = (self.L_w - 1) - k
                    u_l2 += W_mat[:, :, k] @ x_ext[:, start : start + K]

            # L1 + L3 using current monitor/interface measurement (low-passed for L3)
            p_m = np.asarray(frame.p_mon_meas, dtype=np.float64)
            m_l1 = min(self.K_l1.shape[1], p_m.shape[0])
            u_l1 = -(self.K_l1[:, :m_l1] @ p_m[:m_l1, :]) if np.any(self.K_l1) else 0.0

            if np.any(self.K_l3):
                e_lp = self.preserver.filter_l3_interior_error(p_m)
                m_l3 = min(self.K_l3.shape[1], e_lp.shape[0])
                u_l3 = -(self.K_l3[:, :m_l3] * self.l3_active_mask[:, None]) @ e_lp[:m_l3, :]
                u_fb = self.P_preserve @ (u_l1 + u_l3)
                u_cmd = u_l2 + u_fb
            elif np.any(self.K_l1):
                u_cmd = u_l2 + (self.P_preserve @ u_l1)
            else:
                u_cmd = u_l2

        self._last_u_cmd = u_cmd
        u_proj = self.projector.project_block(u_cmd)

        # Track peak excursion utilization for BG anti-windup / watchdog
        x_lim_min = float(np.min(self.projector.x_lim_b))
        x_util = float(np.max(np.abs(self.projector._s[:, 1]))) / max(x_lim_min, 1e-9)
        self._chunk_max_x_util = max(self._chunk_max_x_util, x_util)

        # Streaming I/O delay ring
        if self.io_delay > 1:
            cat = np.concatenate([self._u_pipe[:, : self.io_delay - 1], u_proj], axis=1)
            u_out = cat[:, :K].copy()
            self._u_pipe[:, : self.io_delay - 1] = cat[:, -(self.io_delay - 1) :]
        else:
            u_out = u_proj

        self.step_times_us.append((time.perf_counter() - t0) * 1e6)
        return u_out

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
        """Asynchronous BG correlation/FxLMS + watchdog job (never adds FG latency)."""
        t0 = time.perf_counter()
        in_bypass = self.watchdog.observe(
            timestamp_s=timestamp_s,
            block_idx=self._block_idx,
            n_samples=bg_x.shape[1],
            d_virt_blk=bg_p,
            e_virt_blk=bg_p,
            u_blk=bg_u_prev,
            x_ref_blk=bg_x,
            u_cmd_blk=bg_u_cmd,
        )
        if in_bypass:
            self.bg_update_times_us.append((time.perf_counter() - t0) * 1e6)
            return np.zeros_like(W_snapshot), True, {"updated_weights": True, "in_bypass": True}

        W_next = W_snapshot.copy()
        updated = False
        if self._samples_seen >= self.cfg.warmup_samples and self.cfg.l2_mu_fxlms > 0.0:
            # Filtered-x update on buffered chunk with desired-sound gate
            gate = self.preserver.compute_adaptation_gate(bg_p, bg_p * 0.5)
            self.adapt_gates.append(gate)
            C_len = bg_x.shape[1]
            m_use = min(self.M_if, bg_p.shape[0])
            # Vectorized filtered-x correlation over chunk via FFT
            x_bg_ext = np.concatenate([self._x_neut_bg[:, -self.L_g :], bg_x], axis=1)
            self._x_neut_bg[:, -self.L_g :] = x_bg_ext[:, -self.L_g :]
            norm_x = max(float(np.mean(bg_x ** 2)) * self.B * self.R * self.L_w, 1e-6)
            step = (self.cfg.l2_mu_fxlms * gate) / (norm_x * max(float(C_len), 1.0))
            L_use = min(self.L_g, 32)
            g_sum = np.sum(self.G_wout_hat[:m_use, :, :L_use], axis=2)  # (m_use, B)
            nfft_bg = 1 << int(np.ceil(np.log2(max(2 * C_len, self.L_w + C_len))))
            P_f = np.fft.rfft(bg_p[:m_use], n=nfft_bg, axis=1)
            X_f = np.fft.rfft(bg_x, n=nfft_bg, axis=1)
            # C_mrk[m, r, k] = sum_{t >= k} bg_p[m, t] * bg_x[r, t - k]
            C_mrk = np.fft.irfft(P_f[:, None, :] * np.conj(X_f[None, :, :]), n=nfft_bg, axis=2)[:, :, : self.L_w]
            grad = np.einsum("mb,mrk->brk", g_sum, C_mrk)
            W_next = (
                (1.0 - self.cfg.l2_leak_fxlms) * W_next
                + self.cfg.l2_leak_fxlms * self.W_init
                - np.clip(step * grad, -0.05, 0.05)
            )
            updated = True

        self.bg_update_times_us.append((time.perf_counter() - t0) * 1e6)
        return W_next, False, {"updated_weights": updated, "in_bypass": False}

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
            self.W = np.asarray(W_cand, dtype=np.float64).copy()

    def step(self, frame: MeasuredFrame) -> np.ndarray:
        """Synchronous block step (`K_io` samples) running FG + periodic BG chunk updates."""
        u_out = self.fg_step(frame)
        K = frame.sample_count
        pos = 0
        while pos < K:
            take = min(self.bg_chunk - self._bg_fill, K - pos)
            self._bg_x[:, self._bg_fill : self._bg_fill + take] = frame.x_ref_meas[:, pos : pos + take]
            m_p = min(self._bg_p.shape[0], frame.p_mon_meas.shape[0])
            self._bg_p[:m_p, self._bg_fill : self._bg_fill + take] = frame.p_mon_meas[:m_p, pos : pos + take]
            self._bg_u[:, self._bg_fill : self._bg_fill + take] = frame.u_applied_prev[:, pos : pos + take]
            self._bg_uc[:, self._bg_fill : self._bg_fill + take] = self._last_u_cmd[:, pos : pos + take]
            self._bg_fill += take
            pos += take
            if self._bg_fill == self.bg_chunk:
                W_cand, in_byp, diag = self.run_bg_job(
                    self._bg_x,
                    self._bg_p,
                    self._bg_u,
                    self._chunk_max_x_util,
                    frame.timestamp_s + pos / float(self.fs_hz),
                    self.W.copy(),
                    bg_u_cmd=self._bg_uc,
                )
                self._chunk_max_x_util = 0.0
                self.commit_bg_job(
                    W_cand,
                    in_byp,
                    commit_weights=True,
                    updated_weights=bool(diag.get("updated_weights", False)),
                )
                self._bg_fill = 0
        return u_out


def _linear_mimo_apply_chunked_f4(
    u: np.ndarray,
    G_rir: np.ndarray,
    m_chunk: int = 22,
) -> np.ndarray:
    """Chunked linear MIMO convolution avoiding multi-GB dense (M_e, B, F) FFT tensors."""
    M = int(G_rir.shape[0])
    if M <= m_chunk:
        return linear_mimo_apply(u, G_rir)
    N = int(u.shape[1])
    out = np.empty((M, N), dtype=np.float64)
    for m0 in range(0, M, m_chunk):
        m1 = min(m0 + m_chunk, M)
        out[m0:m1] = linear_mimo_apply(u, G_rir[m0:m1])
    return out


def run_hierarchical_heapq_schedule(
    *,
    x_ref_prim: np.ndarray,
    d_mon_prim: np.ndarray,
    d_eval_prim: np.ndarray,
    F_true: np.ndarray,
    G_mon_true: np.ndarray,
    G_eval_true: np.ndarray,
    controller: HierarchicalCellController,
    bg_deadline_ms: float = 16.0,
    fg_budget_us: float | None = None,
) -> dict[str, Any]:
    """
    Execute a discrete-event `heapq` FG/BG scheduled closed-loop run of
    `HierarchicalCellController` to verify deterministic FG/BG deadline isolation.
    """
    controller.reset()
    fs_hz = controller.fs_hz
    R, N = x_ref_prim.shape
    B = controller.B
    E = d_mon_prim.shape[0]
    # 1-sample cold-cache/JIT warmup before real-time timing loop
    _warm_frame = MeasuredFrame(
        sample_start=0,
        sample_count=1,
        timestamp_s=0.0,
        fs_hz=fs_hz,
        x_ref_meas=np.zeros((R, 1), dtype=np.float64),
        p_mon_meas=np.zeros((E, 1), dtype=np.float64),
        u_applied_prev=np.zeros((B, 1), dtype=np.float64),
    )
    _ = controller.fg_step(_warm_frame)
    controller.reset()
    L_f = F_true.shape[2]
    L_gm = G_mon_true.shape[2]
    dt_us = 1e6 / float(fs_hz)
    fg_budget = dt_us if fg_budget_us is None else float(fg_budget_us)
    bg_deadline_us = float(bg_deadline_ms) * 1e3
    bg_chunk = controller.bg_chunk

    u_app = np.zeros((B, N), dtype=np.float64)
    u_cmd_hist = np.zeros((B, N), dtype=np.float64)
    x_ring = np.zeros((R, bg_chunk), dtype=np.float64)
    p_ring = np.zeros((E, bg_chunk), dtype=np.float64)
    u_ring = np.zeros((B, bg_chunk), dtype=np.float64)
    uc_ring = np.zeros((B, bg_chunk), dtype=np.float64)
    ring_pos = 0

    fg_times_us: list[float] = []
    bg_times_ms: list[float] = []
    fg_overruns = 0
    bg_jobs = 0
    bg_commits = 0
    bg_misses = 0
    u_next = np.zeros((B, 1), dtype=np.float64)
    u_hold = np.zeros((B, 1), dtype=np.float64)

    ev_seq = 0
    pq: list[tuple[float, int, int, str, Any]] = []
    heapq.heappush(pq, (0.0, 0, ev_seq, "FG_TICK", 0))
    ev_seq += 1

    while pq:
        t_now, _prio, _eid, etype, payload = heapq.heappop(pq)
        if etype == "FG_TICK":
            n = int(payload)
            if n >= N:
                continue
            u_app[:, n] = u_next[:, 0]
            # Synthesize causal feedback and monitor measurement at sample n
            x_n = x_ref_prim[:, n : n + 1].copy()
            k_max = min(n, L_f - 1)
            if k_max >= 1:
                for k in range(1, k_max + 1):
                    x_n[:, 0] += F_true[:, :, k] @ u_app[:, n - k]

            p_n = d_mon_prim[:, n : n + 1].copy()
            lg_max = min(n + 1, L_gm)
            for l in range(lg_max):
                p_n[:, 0] += G_mon_true[:, :, l] @ u_app[:, n - l]

            u_prev = u_app[:, n : n + 1]
            frame = MeasuredFrame(
                sample_start=n,
                sample_count=1,
                timestamp_s=n / float(fs_hz),
                fs_hz=fs_hz,
                x_ref_meas=x_n,
                p_mon_meas=p_n,
                u_applied_prev=u_prev,
            )
            t0 = time.perf_counter_ns()
            u_cand = controller.fg_step(frame)
            fg_us = (time.perf_counter_ns() - t0) / 1e3
            fg_times_us.append(fg_us)

            if fg_us > fg_budget:
                fg_overruns += 1
                u_next = u_hold.copy()
            else:
                u_next = u_cand
                u_hold = u_cand.copy()
            u_cmd_hist[:, n] = controller._last_u_cmd[:, 0]

            x_ring[:, ring_pos] = x_n[:, 0]
            p_ring[:, ring_pos] = p_n[:, 0]
            u_ring[:, ring_pos] = u_prev[:, 0]
            uc_ring[:, ring_pos] = u_cmd_hist[:, n]
            ring_pos += 1
            if ring_pos >= bg_chunk:
                ring_pos = 0
                cxu = float(controller._chunk_max_x_util)
                controller._chunk_max_x_util = 0.0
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
                            cxu,
                            (n + 1) / float(fs_hz),
                            t_now + bg_deadline_us,
                        ),
                    ),
                )
                ev_seq += 1

            if n + 1 < N:
                heapq.heappush(pq, ((n + 1) * dt_us, 0, ev_seq, "FG_TICK", n + 1))
                ev_seq += 1

        elif etype == "BG_LAUNCH":
            bx, bp, bu, buc, cxu, ts_s, t_dl = payload
            bg_jobs += 1
            tb0 = time.perf_counter_ns()
            W_cand, in_byp, diag = controller.run_bg_job(
                bx, bp, bu, cxu, ts_s, controller.W.copy(), bg_u_cmd=buc
            )
            bg_us = (time.perf_counter_ns() - tb0) / 1e3
            bg_times_ms.append(bg_us / 1e3)
            heapq.heappush(
                pq,
                (t_now + bg_us, 2, ev_seq, "BG_COMPLETE", (W_cand, in_byp, diag, t_dl)),
            )
            ev_seq += 1

        elif etype == "BG_COMPLETE":
            W_cand, in_byp, diag, t_dl = payload
            if t_now <= t_dl:
                controller.commit_bg_job(
                    W_cand,
                    in_byp,
                    commit_weights=True,
                    updated_weights=bool(diag.get("updated_weights", False)),
                )
                if diag.get("updated_weights") or in_byp:
                    bg_commits += 1
            else:
                controller.commit_bg_job(W_cand, in_byp, commit_weights=False, updated_weights=False)
                bg_misses += 1

    y_eval = _linear_mimo_apply_chunked_f4(u_app, G_eval_true)
    p_on_eval = d_eval_prim + y_eval
    si_bounds = audit_si_strict_full_episode(u_app, controller.channel_specs, fs_hz)
    fg_arr = np.asarray(fg_times_us, dtype=np.float64) if fg_times_us else np.zeros(1)
    bg_arr = np.asarray(bg_times_ms, dtype=np.float64) if bg_times_ms else np.zeros(1)
    return {
        "u_app_full": u_app,
        "p_on_eval": p_on_eval,
        "si_bounds": si_bounds,
        "scheduler_diag": {
            "scheduler_type": "hierarchical_discrete_event_heapq",
            "n_samples_run": int(N),
            "mean_step_compute_us": round(float(np.mean(fg_arr)), 3),
            "p99_step_compute_us": round(float(np.percentile(fg_arr, 99.0)), 3),
            "fg_overruns": int(fg_overruns),
            "bg_jobs_launched": int(bg_jobs),
            "bg_commits": int(bg_commits),
            "bg_deadline_misses": int(bg_misses),
            "bg_mean_ms": round(float(np.mean(bg_arr)), 3),
            "streaming_ram_bytes": controller.estimate_streaming_ram_bytes(),
        },
    }


def run_hierarchical_closed_loop_episode(
    *,
    x_ref_prim: np.ndarray,
    d_ifm_nuis: np.ndarray,
    d_ifp_nuis: np.ndarray,
    d_mon_nuis: np.ndarray,
    p_orig_A_eval: np.ndarray,
    p_off_B_nuis_eval: np.ndarray,
    G_eval_true: np.ndarray,
    G_ifm_true: np.ndarray,
    G_ifp_true: np.ndarray,
    G_wout_true: np.ndarray,
    G_mon_true: np.ndarray,
    F_ref_true: np.ndarray,
    W_l2_init: np.ndarray,
    channel_specs: Sequence[ChannelActuatorSpec],
    eval_coords: np.ndarray,
    room_dims: tuple[float, float, float],
    eval_start_sample: int,
    config: HierarchicalControllerConfig | None = None,
    d_des_ifm: np.ndarray | None = None,
    d_des_ifp: np.ndarray | None = None,
    d_des_mon: np.ndarray | None = None,
    d_des_eval: np.ndarray | None = None,
    x_ref_des_leak: np.ndarray | None = None,
    d_ext_airborne_eval: np.ndarray | None = None,
    d_flank_eval: np.ndarray | None = None,
    d_interior_eval: np.ndarray | None = None,
    G_eval_end_true: np.ndarray | None = None,
    K_l1: np.ndarray | None = None,
    K_l3_init: np.ndarray | None = None,
    P_preserve: np.ndarray | None = None,
    l3_active_mask: np.ndarray | None = None,
    oracle_a1_bands_db: dict[str, float] | None = None,
    seed: int = 20261216,
    use_dual_mic_pv: bool = True,
) -> dict[str, Any]:
    """
    Execute a full-fidelity sample-accurate closed-loop hierarchical streaming episode
    with BOTH matched nuisance-only and desired-sound-present trajectories so desired-sound
    preservation metrics reflect exact nonlinear SI-projected closed-loop physics.
    """
    cfg = config or HierarchicalControllerConfig()
    fs_hz = int(cfg.fs_hz)
    R, N = x_ref_prim.shape
    B = len(channel_specs)
    M_if = d_ifm_nuis.shape[0]
    M_mon = d_mon_nuis.shape[0]

    rng = np.random.default_rng(int(seed))
    F_true = np.ascontiguousarray(F_ref_true, dtype=np.float64).copy()
    F_true[:, :, 0] = 0.0
    gain_err_f = 1.0 + rng.normal(0.0, 0.05, size=(R, B, 1))
    F_hat = np.ascontiguousarray(F_true * gain_err_f, dtype=np.float64)
    F_hat[:, :, 0] = 0.0

    gain_err_g = 1.0 + rng.normal(0.0, 0.03, size=(1, B, 1))
    G_wout_hat = np.ascontiguousarray(G_wout_true * gain_err_g, dtype=np.float64)
    G_mon_hat = np.ascontiguousarray(G_mon_true * gain_err_g, dtype=np.float64)

    # Enforce MIMO Nyquist small-gain margin against F_true - F_hat
    f_res = F_true - F_hat
    ff_stab = compute_mimo_nyquist_stability_margin(W_l2_init, f_res, fs_sim=fs_hz)
    W_l2_safe = np.ascontiguousarray(W_l2_init, dtype=np.float64).copy()
    peak_sv = float(ff_stab["peak_mimo_singular_value"])
    if peak_sv > cfg.max_mimo_sv:
        W_l2_safe = W_l2_safe * (cfg.max_mimo_sv / max(peak_sv, 1e-12))
        ff_stab = compute_mimo_nyquist_stability_margin(W_l2_safe, f_res, fs_sim=fs_hz)

    proj = HeterogeneousActuatorProjectorE(
        channel_specs=channel_specs,
        fs_hz=fs_hz,
        mode="state_space_excursion_qp",
        robust_x_ratio=cfg.robust_x_ratio,
        robust_v_ratio=cfg.robust_v_ratio,
    )

    K_l1_use = (
        np.ascontiguousarray(K_l1, dtype=np.float64)
        if K_l1 is not None
        else np.zeros((B, M_if), dtype=np.float64)
    )
    K_l3_use = (
        np.ascontiguousarray(K_l3_init, dtype=np.float64)
        if K_l3_init is not None
        else np.zeros((B, M_mon), dtype=np.float64)
    )
    P_pres = (
        np.ascontiguousarray(P_preserve, dtype=np.float64)
        if P_preserve is not None
        else np.eye(B, dtype=np.float64)
    )
    l3_mask = (
        np.ascontiguousarray(l3_active_mask, dtype=np.float64)
        if l3_active_mask is not None
        else np.ones(B, dtype=np.float64)
    )

    w_reg = 2.0 * np.pi * float(cfg.w_reg_hz)
    b_int, a_int = signal.bilinear([1.0], [1.0, w_reg], fs=fs_hz)
    b_int = np.ascontiguousarray(b_int, dtype=np.float64)
    a_int = np.ascontiguousarray(a_int / max(a_int[0], 1e-12), dtype=np.float64)
    preserver = DesiredSoundPreserver(
        fs_hz=fs_hz,
        l3_cutoff_hz=cfg.l3_cutoff_hz,
        min_adapt_gate=cfg.min_adapt_gate,
        in_out_gate_ratio=cfg.in_out_gate_ratio,
    )
    sos_l3 = np.ascontiguousarray(preserver.build_l3_sos(), dtype=np.float64)
    inv_rho_dx = 1.0 / (AIR_DENSITY_DEFAULT * float(cfg.dx_pv_m))
    rho_c = AIR_DENSITY_DEFAULT * SPEED_OF_SOUND_DEFAULT

    has_des = (
        d_des_eval is not None
        and d_des_ifm is not None
        and d_des_ifp is not None
        and d_des_mon is not None
    )

    # Combine nuisance + desired for the occupied-room closed-loop trajectory
    x_ref_tot = x_ref_prim + (x_ref_des_leak if (has_des and x_ref_des_leak is not None) else 0.0)
    d_ifm_tot = d_ifm_nuis + (d_des_ifm if has_des else 0.0)
    d_ifp_tot = d_ifp_nuis + (d_des_ifp if has_des else 0.0)
    d_mon_tot = d_mon_nuis + (d_des_mon if has_des else 0.0)
    aux_idx = R if cfg.aux_ref_start_idx is None else int(cfg.aux_ref_start_idx)

    def _run_stream(
        x_ref_in: np.ndarray,
        d_ifm_in: np.ndarray,
        d_ifp_in: np.ndarray,
        d_mon_in: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, int, float, float, float]:
        return _numba_hierarchical_stream_core(
            np.ascontiguousarray(x_ref_in, dtype=np.float64),
            np.ascontiguousarray(d_ifm_in, dtype=np.float64),
            np.ascontiguousarray(d_ifp_in, dtype=np.float64),
            np.ascontiguousarray(d_mon_in, dtype=np.float64),
            W_l2_safe,
            K_l1_use,
            K_l3_use,
            P_pres,
            F_true,
            F_hat,
            np.ascontiguousarray(G_ifm_true, dtype=np.float64),
            np.ascontiguousarray(G_ifp_true, dtype=np.float64),
            G_wout_hat,
            np.ascontiguousarray(G_mon_true, dtype=np.float64),
            G_mon_hat,
            b_int,
            a_int,
            sos_l3,
            inv_rho_dx,
            rho_c,
            proj.A_b,
            proj.B_b,
            proj.C_xh_b,
            proj.g_xh_b,
            proj.C_i_b,
            proj.D_i_b,
            proj.v_lim_b,
            proj.x_lim_b,
            proj.pmax_eff_b,
            proj.lam_slew,
            proj.pow_alpha,
            int(cfg.k_io_samples),
            float(cfg.l2_mu_fxlms),
            float(cfg.l2_leak_fxlms),
            float(cfg.l3_mu_adapt),
            float(cfg.l3_leak),
            float(cfg.in_out_gate_ratio),
            float(cfg.min_adapt_gate),
            int(cfg.warmup_samples),
            1 if use_dual_mic_pv else 0,
            l3_mask,
            aux_idx,
        )

    u_app_tot, u_cmd_tot, n_proj, dw_norm, mean_gate, mean_io_ratio = _run_stream(
        x_ref_tot, d_ifm_tot, d_ifp_tot, d_mon_tot
    )

    def _eval_radiation(u_seq: np.ndarray) -> np.ndarray:
        y0 = _linear_mimo_apply_chunked_f4(u_seq, G_eval_true)
        if G_eval_end_true is None:
            return y0
        y1 = _linear_mimo_apply_chunked_f4(u_seq, G_eval_end_true)
        t_norm = np.linspace(0.0, 1.0, N, dtype=np.float64)
        alpha = np.clip((t_norm - 0.35) / 0.40, 0.0, 1.0)
        w1 = 0.5 * (1.0 - np.cos(np.pi * alpha))
        return y0 * (1.0 - w1)[None, :] + y1 * w1[None, :]

    y_eval_tot = _eval_radiation(u_app_tot)
    L_rir = G_eval_true.shape[2]
    ev0 = int(eval_start_sample)
    N_ev = max(2, (N - L_rir) - ev0)
    N_ev = N_ev - (N_ev % 2)

    if has_des:
        # Matched nuisance-only closed-loop trajectory extracts exact delivered desired sound!
        u_app_nuis, _, _, _, _, _ = _run_stream(x_ref_prim, d_ifm_nuis, d_ifp_nuis, d_mon_nuis)
        y_eval_nuis = _eval_radiation(u_app_nuis)
        p_on_C_tot = p_off_B_nuis_eval + d_des_eval + y_eval_tot
        p_on_C_nuis = p_off_B_nuis_eval + y_eval_nuis
        p_des_delivered = p_on_C_tot - p_on_C_nuis
        des_metrics = compute_desired_sound_preservation_metrics(
            d_des_eval[:, ev0 : ev0 + N_ev],
            p_des_delivered[:, ev0 : ev0 + N_ev],
            fs_hz=float(fs_hz),
        )
    else:
        y_eval_nuis = y_eval_tot
        p_on_C_nuis = p_off_B_nuis_eval + y_eval_nuis
        des_metrics = {
            "desired_sound_present": False,
            "desired_sound_attenuation_db": 0.0,
            "desired_sound_distortion_nmse_db": -99.0,
            "speech_band_preservation_pct": 100.0,
            "speech_band_energy_ratio_pct": 100.0,
            "gate_passed": True,
        }

    # Nuisance disturbance A/B/C active-only metrics
    nuis_metrics = compute_linear_energy_abc_metrics(
        p_orig_A=p_orig_A_eval[:, ev0 : ev0 + N_ev],
        p_off_B=p_off_B_nuis_eval[:, ev0 : ev0 + N_ev],
        p_on_C=p_on_C_nuis[:, ev0 : ev0 + N_ev],
        eval_coords=eval_coords,
        room_dims=room_dims,
        fs_hz=float(fs_hz),
        oracle_a1_bands_db=oracle_a1_bands_db,
    )

    # Source-specific attenuation (airborne / flanking / interior)
    air_atten_by_band: dict[str, float] = {}
    if d_ext_airborne_eval is not None:
        p_air_B = d_ext_airborne_eval[:, ev0 : ev0 + N_ev]
        p_air_C = (d_ext_airborne_eval + y_eval_nuis)[:, ev0 : ev0 + N_ev]
        met_air = compute_linear_energy_abc_metrics(
            p_orig_A=p_air_B,
            p_off_B=p_air_B,
            p_on_C=p_air_C,
            eval_coords=eval_coords,
            room_dims=room_dims,
            fs_hz=float(fs_hz),
        )
        air_atten_by_band = {
            b_name: float(bd["delta_active_global_db"]) for b_name, bd in met_air["bands"].items()
        }

    flank_atten_by_band: dict[str, float] = {}
    if d_flank_eval is not None and float(np.mean(d_flank_eval ** 2)) > 1e-24:
        p_fl_B = d_flank_eval[:, ev0 : ev0 + N_ev]
        p_fl_C = (d_flank_eval + y_eval_nuis)[:, ev0 : ev0 + N_ev]
        # Only credit flanking attenuation if active cancels flanking residual; aperture-only stays near 0
        met_fl = compute_linear_energy_abc_metrics(
            p_orig_A=p_fl_B,
            p_off_B=p_fl_B,
            p_on_C=p_fl_C,
            eval_coords=eval_coords,
            room_dims=room_dims,
            fs_hz=float(fs_hz),
        )
        flank_atten_by_band = {
            b_name: max(0.0, float(bd["delta_active_global_db"])) for b_name, bd in met_fl["bands"].items()
        }

    si_bounds = audit_si_strict_full_episode(u_app_tot, channel_specs, fs_hz)
    lat_spec = KioLatencySpec(
        block_size_samples=int(cfg.k_io_samples),
        io_delay_samples=(
            int(cfg.k_io_samples) if cfg.io_delay_samples is None else int(cfg.io_delay_samples)
        ),
        electrical_delay_us=float(cfg.electrical_delay_us),
        fs_hz=fs_hz,
        fir_len_taps=int(W_l2_safe.shape[2]),
        strict_kio_set=(int(cfg.k_io_samples) in ALLOWED_K_IO_SAMPLES),
    )
    latency_budget = compute_kio_latency_budget(lat_spec, update_stride_samples=int(cfg.bg_chunk_samples))

    return {
        "u_app_full": u_app_tot,
        "u_cmd_full": u_cmd_tot,
        "nuisance_metrics": nuis_metrics,
        "desired_sound_metrics": des_metrics,
        "airborne_ext_db": air_atten_by_band,
        "flanking_atten_db": flank_atten_by_band,
        "si_bounds": si_bounds,
        "kio_latency_budget": latency_budget,
        "n_projected_samples": int(n_proj),
        "dw_fxlms_norm": round(float(dw_norm), 5),
        "peak_mimo_sv": round(float(ff_stab["peak_mimo_singular_value"]), 5),
        "mean_adapt_gate": round(float(mean_gate), 4),
        "mean_in_out_ratio": round(float(mean_io_ratio), 4),
    }
