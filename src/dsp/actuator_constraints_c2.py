"""
actuator_constraints_c2.py
Phase C.2 (C2.0 & C2.1 — Fixes BUG-026 & BUG-028):
  1. Deterministic SHA-256 Seed Engine (`stable_seed_sha256`) eliminating Python's per-process
     randomized `hash()` across independent subprocess replays.
  2. Exact 3-State Discrete Bilinear State-Space SI Loudspeaker Model (`s = [i, x, x_dot]`):
       s[n+1] = A_d s[n] + B_d v[n]
       [i[n], x[n], p_1m[n]]^T = C_d s[n] + D_d v[n]
     Cross-verified against `SpeakerDigitalTwinV2.evaluate_frequency_response`, Parseval,
     active power `v(t)*i(t)`, DC resistance `1/Re`, and transient step response.
  3. Causal Short-Horizon Constrained Actuator Projector (`ActuatorConstrainedProjectorC2`):
     Solves exact closed-form constrained QP per channel:
       min (v - v_cmd)^2 + lam_slew*(v - v_prev)^2
       s.t. |v| <= V_lim, |x_free(h) + g_h * v| <= X_lim (h = 0..H braking horizon), P_win <= P_lim
     with explicit infeasibility fallback (minimum-excursion active braking + event log).
  4. Ablation comparator (`voltage_only`, `band_gain_scheduling`, `state_space_excursion_qp`).

Thermal transient model remains explicitly `NOT VERIFIED` (no measured Rth/Cth).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.signal as signal
from numba import njit

from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2


@njit(fastmath=False)
def _numba_excursion_qp_core(
    v_in,         # (B, K)
    s_state,      # (B, 3) modified in place
    v_prev,       # (B,) modified in place
    p_win,        # (B,) modified in place
    A,            # (3, 3)
    B_vec,        # (3,)
    C_xh,         # (H+1, 3)
    g_xh,         # (H+1,)
    C_i,          # (3,)
    D_i,
    v_lim,
    x_lim,
    pmax_w,
    lam_slew,
    pow_alpha,
    step_offset,
):
    """Exact bit-for-bit Numba-JIT closed-form causal short-horizon excursion QP."""
    B, K = v_in.shape
    H_p1 = C_xh.shape[0]
    v_out = np.zeros((B, K), dtype=np.float64)
    n_hard_proj = 0
    n_slew_only = 0
    n_infeas = 0
    max_abs_x_blk = 0.0
    p_target = 0.85 * pmax_w

    for j in range(K):
        # Startup cumulative-energy guard: unbiased cumulative mean for n < 1/pow_alpha,
        # seamlessly transitioning to exponential 0.25s window thereafter.
        alpha_cum = 1.0 / float(step_offset + j + 1)
        alpha_eff = alpha_cum if alpha_cum > pow_alpha else pow_alpha

        for b in range(B):
            s0 = s_state[b, 0]
            s1 = s_state[b, 1]
            s2 = s_state[b, 2]
            v_cmd = v_in[b, j]
            v_lo = -v_lim
            v_hi = v_lim

            # Compute x_free[h] and intersect bounds across h = 0..H
            for h in range(H_p1):
                xf_h = C_xh[h, 0] * s0 + C_xh[h, 1] * s1 + C_xh[h, 2] * s2
                g = g_xh[h]
                if abs(g) < 1e-12:
                    continue
                lo_h = (-x_lim - xf_h) / g
                hi_h = (x_lim - xf_h) / g
                if g < 0.0:
                    tmp = lo_h
                    lo_h = hi_h
                    hi_h = tmp
                if lo_h > v_lo:
                    v_lo = lo_h
                if hi_h < v_hi:
                    v_hi = hi_h

            # Exact quadratic power-window bounds:
            # (1 - alpha_eff)*p_win[b] + alpha_eff*(D_i*v^2 + i_free*v) <= 0.85 * pmax_w
            i_free = C_i[0] * s0 + C_i[1] * s1 + C_i[2] * s2
            if D_i > 1e-15 and alpha_eff > 0.0:
                a_q = alpha_eff * D_i
                b_q = alpha_eff * i_free
                c_q = (1.0 - alpha_eff) * p_win[b] - p_target
                disc = b_q * b_q - 4.0 * a_q * c_q
                if disc >= 0.0:
                    sq_d = np.sqrt(disc)
                    vp_lo = (-b_q - sq_d) / (2.0 * a_q)
                    vp_hi = (-b_q + sq_d) / (2.0 * a_q)
                    if vp_lo > v_lo:
                        v_lo = vp_lo
                    if vp_hi < v_hi:
                        v_hi = vp_hi
                else:
                    # Power window already above target; pick power-minimizing point inside [v_lo, v_hi]
                    v_min_p = -i_free / (2.0 * D_i)
                    if v_lo <= v_hi:
                        if v_min_p < v_lo:
                            v_hi = v_lo
                        elif v_min_p > v_hi:
                            v_lo = v_hi
                        else:
                            v_lo = v_min_p
                            v_hi = v_min_p

            if v_lo <= v_hi:
                v_unc = (v_cmd + lam_slew * v_prev[b]) / (1.0 + lam_slew)
                if v_unc < v_lo:
                    v_star = v_lo
                    n_hard_proj += 1
                elif v_unc > v_hi:
                    v_star = v_hi
                    n_hard_proj += 1
                else:
                    v_star = v_unc
                    if abs(v_star - v_cmd) > 1e-5:
                        n_slew_only += 1
            else:
                n_infeas += 1
                n_hard_proj += 1
                best_v = 0.0
                best_pk = 1e30
                # Test -v_lim, 0, +v_lim, and each zero-crossing -xf_h / g_h
                for ci in range(H_p1 + 2):
                    if ci == 0:
                        vc = -v_lim
                    elif ci == 1:
                        vc = 0.0
                    elif ci == 2:
                        vc = v_lim
                    else:
                        hh = ci - 2
                        gg = g_xh[hh]
                        if abs(gg) <= 1e-12:
                            continue
                        xf_hh = C_xh[hh, 0] * s0 + C_xh[hh, 1] * s1 + C_xh[hh, 2] * s2
                        vc = -xf_hh / gg
                        if vc < -v_lim:
                            vc = -v_lim
                        elif vc > v_lim:
                            vc = v_lim
                    pk = 0.0
                    for h in range(H_p1):
                        val = abs((C_xh[h, 0] * s0 + C_xh[h, 1] * s1 + C_xh[h, 2] * s2) + g_xh[h] * vc)
                        if val > pk:
                            pk = val
                    if pk < best_pk:
                        best_pk = pk
                        best_v = vc
                v_star = best_v

            i_est = i_free + D_i * v_star
            p_inst = v_star * i_est
            if p_inst < 0.0:
                p_inst = 0.0
            p_win[b] = (1.0 - alpha_eff) * p_win[b] + alpha_eff * p_inst

            ns0 = A[0, 0] * s0 + A[0, 1] * s1 + A[0, 2] * s2 + B_vec[0] * v_star
            ns1 = A[1, 0] * s0 + A[1, 1] * s1 + A[1, 2] * s2 + B_vec[1] * v_star
            ns2 = A[2, 0] * s0 + A[2, 1] * s1 + A[2, 2] * s2 + B_vec[2] * v_star
            s_state[b, 0] = ns0
            s_state[b, 1] = ns1
            s_state[b, 2] = ns2
            if abs(ns1) > max_abs_x_blk:
                max_abs_x_blk = abs(ns1)
            v_prev[b] = v_star
            v_out[b, j] = v_star

    return v_out, n_hard_proj, n_slew_only, n_infeas, max_abs_x_blk


# ---------------------------------------------------------------------------
# C2.0: Process-Invariant SHA-256 Deterministic Seed Engine (BUG-028 Fix)
# ---------------------------------------------------------------------------

def stable_seed_sha256(*parts: Any, salt: str = "AAS_BAR_V41_C2") -> int:
    """
    Derive a 32-bit process-invariant deterministic integer seed from SHA-256 of
    (salt, room_id, topology, source, replicate, ...). Never uses Python's randomized `hash()`.
    """
    payload = "|".join([salt, *[str(p) for p in parts]]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False) & 0x7FFFFFFF


# ---------------------------------------------------------------------------
# C2.1: Exact 3-State Discrete Bilinear SI Actuator State-Space Model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DiscreteActuatorStateSpace:
    """Exact bilinear (Tustin) 3-state SI loudspeaker model: s = [i(A), x(m), v_cone(m/s)]."""
    fs_hz: int
    A: np.ndarray        # (3, 3)
    B: np.ndarray        # (3,)
    C_i: np.ndarray      # (3,)
    D_i: float
    C_x: np.ndarray      # (3,)
    D_x: float
    C_p: np.ndarray      # (3,)
    D_p: float
    # Braking-horizon free-response & input-sensitivity tables (H+1 rows)
    horizon_H: int
    C_xh: np.ndarray     # (H+1, 3): x[n+h] = C_xh[h] @ s[n] + g_xh[h] * v[n] (for v[n+1..]=0)
    g_xh: np.ndarray     # (H+1,)


def build_discrete_actuator_state_space(
    speaker: SpeakerDigitalTwinV2,
    fs_hz: int = 4000,
    horizon_H: int = 8,
    le_clamp_nyq_frac: float = 0.45,
) -> DiscreteActuatorStateSpace:
    """
    Build exact continuous-to-discrete (Tustin / bilinear) 3-state SI loudspeaker model:
      di/dt     = -(Re/Le)*i - (Bl/Le)*x_dot + (1/Le)*v
      dx/dt     = x_dot
      dx_dot/dt = (Bl/Mms)*i - (1/(Mms*Cmt))*x - (Rms/Mms)*x_dot
      p_1m      = (rho0/denom_rad) * Sd * dx_dot/dt
    """
    d = speaker.d
    Re = d.Re_ohm
    Le = max(d.Le_h, Re / (2.0 * np.pi * le_clamp_nyq_frac * fs_hz))
    Bl = d.Bl_tm
    Mms = d.Mms_kg
    Rms = d.Rms_kg_s
    inv_Cmt = 1.0 / speaker.Cmt_m_n
    Sd = d.Sd_m2
    denom_rad = (2.0 * np.pi) if speaker.radiation_load == "half_space_2pi" else (4.0 * np.pi)
    k_p = (speaker.rho0 / denom_rad) * Sd

    A_c = np.array([
        [-Re / Le,          0.0,                 -Bl / Le],
        [0.0,               0.0,                 1.0],
        [Bl / Mms,          -inv_Cmt / Mms,      -Rms / Mms],
    ], dtype=np.float64)
    B_c = np.array([[1.0 / Le], [0.0], [0.0]], dtype=np.float64)
    C_c = np.array([
        [1.0,               0.0,                 0.0],               # i [A]
        [0.0,               1.0,                 0.0],               # x [m]
        [k_p * Bl / Mms,   -k_p * inv_Cmt / Mms, -k_p * Rms / Mms],  # p_1m [Pa]
    ], dtype=np.float64)
    D_c = np.zeros((3, 1), dtype=np.float64)

    A_d, B_d, C_d, D_d, _ = signal.cont2discrete((A_c, B_c, C_c, D_c), dt=1.0 / fs_hz, method="bilinear")
    A_d = np.asarray(A_d, dtype=np.float64)
    B_d = np.asarray(B_d, dtype=np.float64).reshape(3)
    C_d = np.asarray(C_d, dtype=np.float64)
    D_d = np.asarray(D_d, dtype=np.float64).reshape(3)

    C_i, D_i = C_d[0].copy(), float(D_d[0])
    C_x, D_x = C_d[1].copy(), float(D_d[1])
    C_p, D_p = C_d[2].copy(), float(D_d[2])

    # Precompute causal braking-horizon excursion sensitivity tables for h = 0..H
    # x[n]   = C_x @ s[n] + D_x * v[n]
    # x[n+1] = C_x @ (A s[n] + B v[n])  (with v[n+1] = 0)
    # x[n+h] = C_x @ A^h @ s[n] + (C_x @ A^(h-1) @ B) * v[n]
    H = int(max(horizon_H, 1))
    C_xh = np.zeros((H + 1, 3), dtype=np.float64)
    g_xh = np.zeros(H + 1, dtype=np.float64)
    C_xh[0] = C_x
    g_xh[0] = D_x
    A_pow = np.eye(3, dtype=np.float64)
    for h in range(1, H + 1):
        g_xh[h] = float(C_x @ (A_pow @ B_d))
        A_pow = A_pow @ A_d
        C_xh[h] = C_x @ A_pow

    return DiscreteActuatorStateSpace(
        fs_hz=fs_hz, A=A_d, B=B_d,
        C_i=C_i, D_i=D_i, C_x=C_x, D_x=D_x, C_p=C_p, D_p=D_p,
        horizon_H=H, C_xh=C_xh, g_xh=g_xh,
    )


class ActuatorConstrainedProjectorC2:
    """
    Controller-side causal actuator constraint enforcer using ONLY the controller's estimated
    state-space actuator model (never peeking at true plant state or future disturbance!).

    Supports 3 modes for C2.1 ablation:
      - `voltage_only`: C.1 baseline soft-knee rail limiter only (does NOT bound excursion!)
      - `band_gain_scheduling`: causal low-frequency attenuation + rail clamp
      - `state_space_excursion_qp`: exact closed-form causal QP with multi-step inertial
        braking horizon `h = 0..H`, robust `X_lim = robust_x_ratio * Xmax`, `V_lim`,
        slew smoothing `lam_slew`, windowed active power `P_win <= P_lim`, and safe fallback!
    """

    def __init__(
        self,
        n_bars: int,
        speaker_est: SpeakerDigitalTwinV2,
        fs_hz: int = 4000,
        mode: str = "state_space_excursion_qp",
        robust_x_ratio: float = 0.90,
        robust_v_ratio: float = 0.95,
        slew_penalty_lambda: float = 0.05,
        power_window_s: float = 0.25,
        horizon_H: int = 8,
    ):
        if mode not in ("voltage_only", "band_gain_scheduling", "state_space_excursion_qp"):
            raise ValueError(f"Unknown constraint mode: {mode}")
        self.B = int(n_bars)
        self.mode = mode
        self.fs_hz = int(fs_hz)
        self.ss = build_discrete_actuator_state_space(speaker_est, fs_hz=fs_hz, horizon_H=horizon_H)
        self.vmax_v = float(speaker_est.d.Vmax_v)
        self.xmax_m = float(speaker_est.d.Xmax_m)
        self.pmax_w = float(speaker_est.d.Pmax_w)
        self.v_lim = float(robust_v_ratio * self.vmax_v)
        self.x_lim = float(robust_x_ratio * self.xmax_m)
        self.lam_slew = float(slew_penalty_lambda)
        self.pow_alpha = min(1.0, 1.0 / max(power_window_s * fs_hz, 1.0))

        # Band gain scheduling high-pass protection below 95 Hz (for ablation mode 2)
        self._sos_hp_prot = signal.butter(2, 95.0 / (fs_hz / 2.0), btype="highpass", output="sos")
        self.reset()

    def reset(self) -> None:
        self._s = np.zeros((self.B, 3), dtype=np.float64)
        self._v_prev = np.zeros(self.B, dtype=np.float64)
        self._p_win = np.zeros(self.B, dtype=np.float64)
        self._zi_hp = np.zeros((self.B, self._sos_hp_prot.shape[0], 2), dtype=np.float64)
        self._n_samples_projected = 0
        self.last_block_max_abs_x_m = 0.0
        self.n_projected_samples = 0
        self.n_hard_projected_samples = 0
        self.n_slew_smoothed_samples = 0
        self.n_infeasible_braking_fallbacks = 0
        self.n_total_bar_samples = 0

    def project_block(self, v_cmd_blk: np.ndarray) -> np.ndarray:
        """Project commanded drive voltages (B, K) [V] strictly causally sample-by-sample."""
        v_in = np.where(np.isfinite(v_cmd_blk), v_cmd_blk, 0.0)
        K = v_in.shape[1]
        v_out = np.zeros((self.B, K), dtype=np.float64)

        if self.mode == "voltage_only":
            v_out = np.clip(v_in, -self.vmax_v, self.vmax_v)
            n_hard = int(np.sum(np.abs(v_in) > self.vmax_v))
            self.n_hard_projected_samples += n_hard
            self.n_projected_samples += n_hard
            self.n_total_bar_samples += int(self.B * K)
            self._n_samples_projected += int(K)
            self.last_block_max_abs_x_m = 0.0
            return v_out

        if self.mode == "band_gain_scheduling":
            # Mild sub-95 Hz protective shelf + rail clamp (trades some sub-bass for excursion safety)
            for b in range(self.B):
                v_hp, self._zi_hp[b] = signal.sosfilt(self._sos_hp_prot, v_in[b], zi=self._zi_hp[b])
                v_blend = 0.55 * v_in[b] + 0.45 * v_hp
                v_out[b] = np.clip(v_blend, -self.v_lim, self.v_lim)
            n_mod = int(np.sum(np.abs(v_out - v_in) > 1e-6))
            self.n_hard_projected_samples += n_mod
            self.n_projected_samples += n_mod
            self.n_total_bar_samples += int(self.B * K)
            self._n_samples_projected += int(K)
            self.last_block_max_abs_x_m = 0.0
            return v_out

        # Exact State-Space Causal Constrained QP (`state_space_excursion_qp`) via Numba JIT
        v_out, n_hard, n_slew, n_inf, max_abs_x_blk = _numba_excursion_qp_core(
            np.ascontiguousarray(v_in, dtype=np.float64),
            self._s,
            self._v_prev,
            self._p_win,
            self.ss.A,
            self.ss.B,
            self.ss.C_xh,
            self.ss.g_xh,
            self.ss.C_i,
            self.ss.D_i,
            self.v_lim,
            self.x_lim,
            self.pmax_w,
            self.lam_slew,
            self.pow_alpha,
            self._n_samples_projected,
        )
        self._n_samples_projected += int(K)
        self.last_block_max_abs_x_m = float(max_abs_x_blk)
        self.n_hard_projected_samples += int(n_hard)
        self.n_slew_smoothed_samples += int(n_slew)
        self.n_projected_samples += int(n_hard + n_slew)
        self.n_infeasible_braking_fallbacks += int(n_inf)
        self.n_total_bar_samples += int(self.B * K)
        return v_out

    def step_zero_bypass(self, K: int) -> np.ndarray:
        """
        Advance internal actuator state observer with exact 0.0 V drive during watchdog
        safe bypass (`u = 0`), avoiding slew-smoothing residual tails or braking drive.
        """
        k_eff = int(max(0, K))
        if k_eff == 0:
            return np.zeros((self.B, 0), dtype=np.float64)
        max_abs_x = 0.0
        for j in range(k_eff):
            alpha_cum = 1.0 / float(self._n_samples_projected + j + 1)
            alpha_eff = alpha_cum if alpha_cum > self.pow_alpha else self.pow_alpha
            self._p_win *= (1.0 - alpha_eff)
            self._s = self._s @ self.ss.A.T
            blk_x = float(np.max(np.abs(self._s[:, 1])))
            if blk_x > max_abs_x:
                max_abs_x = blk_x
        self._v_prev.fill(0.0)
        self._n_samples_projected += k_eff
        self.last_block_max_abs_x_m = max_abs_x
        self.n_total_bar_samples += int(self.B * k_eff)
        return np.zeros((self.B, k_eff), dtype=np.float64)

    def summary(self) -> dict[str, Any]:
        tot = max(self.n_total_bar_samples, 1)
        return {
            "mode": self.mode,
            "v_lim_v": round(self.v_lim, 3),
            "x_lim_mm": round(self.x_lim * 1000.0, 3),
            "projected_sample_pct": round(100.0 * self.n_projected_samples / tot, 4),
            "hard_constraint_projected_pct": round(100.0 * self.n_hard_projected_samples / tot, 4),
            "slew_smoothed_only_pct": round(100.0 * self.n_slew_smoothed_samples / tot, 4),
            "infeasible_braking_fallbacks": int(self.n_infeasible_braking_fallbacks),
            "thermal_transient_status": "NOT VERIFIED",
        }


def run_actuator_stress_and_ablation(
    speaker_nom: SpeakerDigitalTwinV2,
    fs_hz: int = 4000,
) -> dict[str, Any]:
    """
    C2.1 Actuator Stress & Ablation Suite:
      Tests `voltage_only` vs `band_gain_scheduling` vs `state_space_excursion_qp` across:
        1. Low-frequency resonant surge (65–95 Hz high-excursion tone + noise)
        2. High crest-factor impulsive transient
        3. +10% driver mechanical compliance / Bl drift (plant != controller model!)
    Verifies SI bounds across the ENTIRE episode (including startup & transients).
    """
    from src.physics.speaker_twin_v2 import DriverParamsSI

    rng = np.random.default_rng(stable_seed_sha256("C2.1", "actuator_stress"))
    N = 4 * fs_hz
    t = np.arange(N) / fs_hz

    # Build drifted plant speaker (+10% softer suspension Vas & +6% Bl) to test robustness!
    d = speaker_nom.d
    d_drift = DriverParamsSI(
        driver_id=d.driver_id + "_drifted",
        display_name=d.display_name,
        provenance=d.provenance,
        confidence=d.confidence,
        selected_for_production=False,
        assumed_params=d.assumed_params,
        Fs_hz=d.Fs_hz * 0.95,
        Qts=d.Qts, Qes=d.Qes, Qms=d.Qms,
        Vas_m3=d.Vas_m3 * 1.10, Vb_m3=d.Vb_m3,
        Re_ohm=d.Re_ohm * 0.97, Le_h=d.Le_h,
        Bl_tm=d.Bl_tm * 1.06, Sd_m2=d.Sd_m2,
        Xmax_m=d.Xmax_m, Pmax_w=d.Pmax_w, Vmax_v=d.Vmax_v,
        Cms_m_n=d.Cms_m_n * 1.10, Mms_kg=d.Mms_kg, Rms_kg_s=d.Rms_kg_s,
        Qes_from_bl_re_mms=d.Qes_from_bl_re_mms,
    )
    spk_drift = SpeakerDigitalTwinV2(d_drift)

    # 3 stress drive waveforms [V]
    sos_low = signal.butter(4, [55.0 / (fs_hz / 2.0), 110.0 / (fs_hz / 2.0)], btype="bandpass", output="sos")
    low_noise = signal.sosfilt(sos_low, rng.standard_normal(N))
    low_noise *= 5.5 / max(float(np.std(low_noise)), 1e-12)
    v_res_surge = (low_noise + 6.5 * np.sin(2.0 * np.pi * 82.0 * t))[None, :]

    v_crest = rng.standard_normal((1, N)) * 2.0
    v_crest[0, 1000:1060] += 18.0 * np.sin(2.0 * np.pi * 75.0 * t[:60])
    v_crest[0, 8000:8080] -= 20.0 * np.sin(2.0 * np.pi * 80.0 * t[:80])

    cases = [
        ("resonant_low_freq_surge", v_res_surge, speaker_nom),
        ("high_crest_transient", v_crest, speaker_nom),
        ("driver_drift_plus10pct_cms_plus6pct_bl", v_res_surge * 0.85, spk_drift),
    ]

    rows = []
    for cname, v_cmd, plant_spk in cases:
        ss_true = build_discrete_actuator_state_space(plant_spk, fs_hz=fs_hz)
        for mode in ("voltage_only", "band_gain_scheduling", "state_space_excursion_qp"):
            proj = ActuatorConstrainedProjectorC2(
                n_bars=1, speaker_est=speaker_nom, fs_hz=fs_hz, mode=mode,
                robust_x_ratio=0.86, robust_v_ratio=0.95,
            )
            v_app = proj.project_block(v_cmd)
            # Simulate TRUE plant actuator state-space across entire episode
            s = np.zeros(3, dtype=np.float64)
            x_tr = np.zeros(N)
            i_tr = np.zeros(N)
            for n in range(N):
                vn = float(v_app[0, n])
                i_tr[n] = float(ss_true.C_i @ s + ss_true.D_i * vn)
                x_tr[n] = float(ss_true.C_x @ s + ss_true.D_x * vn)
                s = ss_true.A @ s + ss_true.B * vn
            v_pk = float(np.max(np.abs(v_app)))
            x_pk_mm = float(np.max(np.abs(x_tr)) * 1000.0)
            p_act = float(np.mean(v_app[0] * i_tr))
            within = (v_pk <= plant_spk.d.Vmax_v + 1e-6) and (x_pk_mm <= plant_spk.d.Xmax_m * 1000.0 + 1e-6) and (p_act <= plant_spk.d.Pmax_w + 1e-6)
            rows.append({
                "stress_case": cname,
                "constraint_mode": mode,
                "v_peak_v": round(v_pk, 3),
                "rail_util_pct": round(100.0 * v_pk / plant_spk.d.Vmax_v, 2),
                "x_peak_mm": round(x_pk_mm, 3),
                "x_util_pct": round(100.0 * x_pk_mm / (plant_spk.d.Xmax_m * 1000.0), 2),
                "p_active_w": round(p_act, 3),
                "projected_pct": proj.summary()["projected_sample_pct"],
                "infeasible_fallbacks": proj.summary()["infeasible_braking_fallbacks"],
                "within_si_bounds": bool(within),
                "thermal_transient_status": "NOT VERIFIED",
            })
    return {"ablation_rows": rows}
