"""
actuator_twin_c1.py
Phase C.1 (C1.4 — BUG-023 Fix): SI-Unit Voltage-Driven Loudspeaker Actuator Digital Twin,
Dynamic Limiter, and Telemetry Auditor.

Every control command `u_volts[b, n]` is strictly in Volts [V] applied across the loudspeaker
terminals of `SpeakerDigitalTwinV2`. Using exact bilinear continuous-to-discrete realization of
the coupled electro-mechano-acoustic network:
  1. Pressure at 1 m per Volt [Pa / V]  (half-space 2*pi baffle by default)
  2. Voice-coil current per Volt [A / V]:  I(s)/V(s) = 1 / Z_e(s)
  3. Cone displacement per Volt [m / V]:   X(s)/V(s) = Bl / (s * Z_m(s) * Z_e(s))
  4. Active electrical power [W]:          P_active = mean(v(t) * i(t)) over eval window

Thermal transient impedance model is explicitly marked `NOT VERIFIED` unless backed by measured
thermal Rth/Cth provenance (steady-state datasheet Pmax_w rating is tracked with provenance).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.signal as signal

from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2


@dataclass
class ActuatorSOSFilters:
    """Causal discrete-time IIR filters mapping Drive Voltage v[n] [V] -> SI outputs."""
    fs_hz: int
    b_p: np.ndarray        # v [V] -> p_1m [Pa]
    a_p: np.ndarray
    b_i: np.ndarray        # v [V] -> i_coil [A]
    a_i: np.ndarray
    b_x: np.ndarray        # v [V] -> x_cone [m]
    a_x: np.ndarray
    h_p_fir: np.ndarray    # Truncated causal FIR of p_1m / V [Pa/V] (for RIR chain convolution)
    group_delay_100hz_ms: float


def build_si_actuator_filters(
    speaker: SpeakerDigitalTwinV2,
    fs_hz: int = 4000,
    fir_taps: int = 128,
) -> ActuatorSOSFilters:
    """
    Build exact causal discrete-time transfer functions from SpeakerDigitalTwinV2 in SI units:
      Z_m(s) = R_ms + s*M_ms + 1/(s*C_mt) = (M_ms*s^2 + R_ms*s + 1/C_mt) / s
      Z_e(s) = R_e + s*L_e + Bl^2 / Z_m(s)
             = [ (R_e + s*L_e)*(M_ms*s^2 + R_ms*s + 1/C_mt) + Bl^2 * s ] / (M_ms*s^2 + R_ms*s + 1/C_mt)

    Let:
      N_m(s) = M_ms*s^2 + R_ms*s + 1/C_mt
      D_e(s) = (L_e*M_ms)*s^3 + (R_e*M_ms + L_e*R_ms)*s^2 + (R_e*R_ms + L_e/C_mt + Bl^2)*s + R_e/C_mt

    Then EVERY electro-mechano-acoustic transfer function is exact and strictly proper/causal:
      - I(s) / V(s)    = N_m(s) / D_e(s)                                   [A / V]
      - X(s) / V(s)    = Bl / D_e(s)                                       [m / V]
      - P_1m(s) / V(s) = (rho0 / denom_rad) * Sd * Bl * s^2 / D_e(s)       [Pa / V]
    """
    d = speaker.d
    M_ms = d.Mms_kg
    R_ms = d.Rms_kg_s
    inv_Cmt = 1.0 / speaker.Cmt_m_n
    R_e = d.Re_ohm
    # Clamp L_e only if f_Le exceeds 0.45*fs so bilinear stays clean and faithful in modal band
    L_e_eff = max(d.Le_h, R_e / (2.0 * np.pi * 0.45 * fs_hz))
    Bl = d.Bl_tm
    Sd = d.Sd_m2
    denom_rad = (2.0 * np.pi) if speaker.radiation_load == "half_space_2pi" else (4.0 * np.pi)

    # Common 3rd-order denominator D_e(s) = d3*s^3 + d2*s^2 + d1*s + d0
    d3 = L_e_eff * M_ms
    d2 = R_e * M_ms + L_e_eff * R_ms
    d1 = R_e * R_ms + L_e_eff * inv_Cmt + (Bl ** 2)
    d0 = R_e * inv_Cmt
    den_s = np.array([d3, d2, d1, d0], dtype=np.float64)

    # 1. Current per Volt: I(s)/V(s) = (M_ms*s^2 + R_ms*s + 1/C_mt) / D_e(s)  [A/V]
    num_i_s = np.array([M_ms, R_ms, inv_Cmt], dtype=np.float64)
    b_i, a_i = signal.bilinear(num_i_s, den_s, fs=fs_hz)

    # 2. Displacement per Volt: X(s)/V(s) = Bl / D_e(s)  [m/V]
    num_x_s = np.array([Bl], dtype=np.float64)
    b_x, a_x = signal.bilinear(num_x_s, den_s, fs=fs_hz)

    # 3. Pressure at 1m per Volt: P_1m(s)/V(s) = (rho0/denom_rad) * Sd * Bl * s^2 / D_e(s) [Pa/V]
    k_p = (speaker.rho0 / denom_rad) * Sd * Bl
    num_p_s = np.array([k_p, 0.0, 0.0], dtype=np.float64)
    b_p, a_p = signal.bilinear(num_p_s, den_s, fs=fs_hz)

    imp = np.zeros(fir_taps, dtype=np.float64)
    imp[0] = 1.0
    h_p_fir = signal.lfilter(b_p, a_p, imp)

    # Electro-acoustic group delay at 100 Hz
    f_g = np.array([95.0, 100.0, 105.0])
    _, H_g = signal.freqz(b_p, a_p, worN=f_g, fs=fs_hz)
    ph = np.unwrap(np.angle(H_g))
    gd_100_ms = float(max(0.0, -np.gradient(ph, 2.0 * np.pi * f_g)[1] * 1000.0))

    return ActuatorSOSFilters(
        fs_hz=fs_hz,
        b_p=b_p, a_p=a_p,
        b_i=b_i, a_i=a_i,
        b_x=b_x, a_x=a_x,
        h_p_fir=h_p_fir,
        group_delay_100hz_ms=gd_100_ms,
    )


class StreamingActuatorBank:
    """
    Stateful B-channel SI loudspeaker actuator bank operating strictly in Volts [V]:
      - Applies realistic dynamic soft-to-hard rail limiter (knee at 85% Vmax, hard clamp at Vmax)
      - Computes exact stateful causal voice-coil current i[b, n] [A], cone excursion x[b, n] [m],
        and radiated 1m pressure p_1m[b, n] [Pa] sample-by-sample / block-by-block
      - Tracks complete SI telemetry including clipping streaks and active power v(t)*i(t).
    """

    def __init__(
        self,
        n_bars: int,
        speaker: SpeakerDigitalTwinV2,
        fs_hz: int = 4000,
        soft_knee_ratio: float = 0.85,
        enable_limiter: bool = True,
    ):
        self.B = int(n_bars)
        self.speaker = speaker
        self.fs_hz = int(fs_hz)
        self.vmax_v = float(speaker.d.Vmax_v)
        self.xmax_m = float(speaker.d.Xmax_m)
        self.pmax_w = float(speaker.d.Pmax_w)
        self.soft_knee_v = float(soft_knee_ratio * self.vmax_v)
        self.enable_limiter = bool(enable_limiter)
        self.filters = build_si_actuator_filters(speaker, fs_hz=fs_hz)
        self.reset()

    def reset(self) -> None:
        order_i = max(len(self.filters.a_i), len(self.filters.b_i)) - 1
        order_x = max(len(self.filters.a_x), len(self.filters.b_x)) - 1
        order_p = max(len(self.filters.a_p), len(self.filters.b_p)) - 1
        self._zi_i = np.zeros((self.B, order_i), dtype=np.float64)
        self._zi_x = np.zeros((self.B, order_x), dtype=np.float64)
        self._zi_p = np.zeros((self.B, order_p), dtype=np.float64)

    def apply_voltage_limiter(self, v_cmd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Smooth C1-continuous soft-knee limiter above `soft_knee_v` clamping strictly at `vmax_v`.
        Returns (v_applied [V], clipped_mask [bool where |v_cmd| > soft_knee_v]).
        """
        v_clean = np.where(np.isfinite(v_cmd), v_cmd, 0.0)
        if not self.enable_limiter:
            return v_clean.copy(), np.zeros_like(v_clean, dtype=bool)
        mag = np.abs(v_clean)
        clipped = mag > self.soft_knee_v
        headroom = max(self.vmax_v - self.soft_knee_v, 1e-6)
        v_out = np.where(
            clipped,
            np.sign(v_clean) * (self.soft_knee_v + headroom * np.tanh((mag - self.soft_knee_v) / headroom)),
            v_clean,
        )
        v_out = np.clip(v_out, -self.vmax_v, self.vmax_v)
        return v_out, clipped

    def step_block(self, v_cmd_blk: np.ndarray) -> dict[str, np.ndarray]:
        """
        Advance actuator bank by K samples.
        Input `v_cmd_blk`: (B, K) commanded drive voltage [V].
        Returns dict with:
          - v_applied_v : (B, K) [V]
          - i_coil_a    : (B, K) [A]
          - x_cone_m    : (B, K) [m]
          - p_1m_pa     : (B, K) [Pa]
          - clipped     : (B, K) [bool]
        """
        v_app, clipped = self.apply_voltage_limiter(np.asarray(v_cmd_blk, dtype=np.float64))
        K = v_app.shape[1]
        i_blk = np.zeros((self.B, K), dtype=np.float64)
        x_blk = np.zeros((self.B, K), dtype=np.float64)
        p_blk = np.zeros((self.B, K), dtype=np.float64)
        for b in range(self.B):
            i_blk[b], self._zi_i[b] = signal.lfilter(
                self.filters.b_i, self.filters.a_i, v_app[b], zi=self._zi_i[b]
            )
            x_blk[b], self._zi_x[b] = signal.lfilter(
                self.filters.b_x, self.filters.a_x, v_app[b], zi=self._zi_x[b]
            )
            p_blk[b], self._zi_p[b] = signal.lfilter(
                self.filters.b_p, self.filters.a_p, v_app[b], zi=self._zi_p[b]
            )
        return {
            "v_applied_v": v_app,
            "i_coil_a": i_blk,
            "x_cone_m": x_blk,
            "p_1m_pa": p_blk,
            "clipped": clipped,
        }

    def summarize_telemetry(
        self,
        v_applied_v: np.ndarray,
        i_coil_a: np.ndarray,
        x_cone_m: np.ndarray,
        clipped: np.ndarray,
        eval_start_sample: int = 0,
    ) -> dict[str, Any]:
        """Compute complete per-bar and worst-bar SI actuator telemetry on the evaluation window."""
        v = v_applied_v[:, eval_start_sample:]
        i = i_coil_a[:, eval_start_sample:]
        x = x_cone_m[:, eval_start_sample:]
        cl = clipped[:, eval_start_sample:]
        n_ev = max(v.shape[1], 1)

        per_bar = []
        win_samples = max(1, int(round(0.25 * self.fs_hz)))
        for b in range(self.B):
            v_pk = float(np.max(np.abs(v[b])))
            v_rms = float(np.sqrt(np.mean(v[b] ** 2)))
            i_pk = float(np.max(np.abs(i[b])))
            i_rms = float(np.sqrt(np.mean(i[b] ** 2)))
            p_inst = v[b] * i[b]
            p_act = float(np.mean(p_inst))
            if p_inst.size >= win_samples:
                cs = np.concatenate([[0.0], np.cumsum(p_inst, dtype=np.float64)])
                p_win_pk = float(np.max((cs[win_samples:] - cs[:-win_samples]) / float(win_samples)))
            else:
                p_win_pk = p_act
            x_pk_mm = float(np.max(np.abs(x[b])) * 1000.0)
            clip_pct = float(np.mean(cl[b]) * 100.0)
            # Longest consecutive clipping streak
            max_streak = 0
            cur = 0
            for flag in cl[b]:
                if flag:
                    cur += 1
                    if cur > max_streak:
                        max_streak = cur
                else:
                    cur = 0
            per_bar.append({
                "bar_idx": b,
                "v_peak_v": round(v_pk, 4),
                "v_rms_v": round(v_rms, 4),
                "rail_util_pct": round(100.0 * v_pk / self.vmax_v, 2),
                "i_rms_a": round(i_rms, 4),
                "i_peak_a": round(i_pk, 4),
                "p_active_w": round(p_act, 4),
                "p_window_025s_peak_w": round(p_win_pk, 4),
                "p_steady_util_pct": round(100.0 * max(p_act, 0.0) / self.pmax_w, 2),
                "x_peak_mm": round(x_pk_mm, 4),
                "x_util_pct": round(100.0 * (x_pk_mm * 1e-3) / self.xmax_m, 2),
                "clip_sample_pct": round(clip_pct, 4),
                "max_clip_streak_ms": round(1000.0 * max_streak / self.fs_hz, 3),
            })

        max_rail = max(r["rail_util_pct"] for r in per_bar)
        max_x = max(r["x_util_pct"] for r in per_bar)
        max_p = max(r["p_active_w"] for r in per_bar)
        max_p_win = max(r["p_window_025s_peak_w"] for r in per_bar)
        max_clip = max(r["clip_sample_pct"] for r in per_bar)
        within_bounds = (
            max_rail <= 100.0 + 1e-6
            and max_x <= 100.0 + 1e-6
            and max_p <= self.pmax_w + 1e-6
            and max_p_win <= self.pmax_w + 1e-6
        )

        return {
            "driver_id": self.speaker.d.driver_id,
            "driver_provenance": self.speaker.d.provenance,
            "driver_confidence": self.speaker.d.confidence,
            "assumed_params": list(self.speaker.d.assumed_params),
            "eval_window_samples": n_ev,
            "eval_window_s": round(n_ev / self.fs_hz, 3),
            "limits_si": {
                "vmax_v": self.vmax_v,
                "xmax_mm": round(self.xmax_m * 1000.0, 3),
                "pmax_w_steady_datasheet": self.pmax_w,
                "thermal_transient_model_status": "NOT VERIFIED (no measured voice-coil Rth/Cth)",
            },
            "summary": {
                "max_v_peak_v": round(max(r["v_peak_v"] for r in per_bar), 4),
                "max_rail_util_pct": round(max_rail, 2),
                "max_i_rms_a": round(max(r["i_rms_a"] for r in per_bar), 4),
                "max_p_active_w": round(max_p, 4),
                "max_p_window_025s_peak_w": round(max_p_win, 4),
                "total_p_active_w": round(sum(r["p_active_w"] for r in per_bar), 4),
                "max_x_peak_mm": round(max(r["x_peak_mm"] for r in per_bar), 4),
                "max_x_util_pct": round(max_x, 2),
                "max_clip_sample_pct": round(max_clip, 4),
                "max_clip_streak_ms": round(max(r["max_clip_streak_ms"] for r in per_bar), 3),
                "within_si_bounds": bool(within_bounds),
            },
            "per_bar": per_bar,
        }
