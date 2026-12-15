"""
actuator_constraints_e.py
Phase E0 (BUG-049 / BUG-050 Fix) — Heterogeneous Per-Channel Actuator State-Space,
Constrained Short-Horizon Excursion QP Projector, and SI Compliance Checker.

Supports mixed-architecture channel arrays in a single plant/controller (e.g., Family F
combining Dayton ND91-4 cavity/volumetric drivers with 0.85-derated Dayton ND65-4
impedance cells, or Family C structural inertial exciters DAEX32EP-4 / TEAX32C30-4/B).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import scipy.signal as signal
from numba import njit

from src.dsp.actuator_constraints_c2 import (
    DiscreteActuatorStateSpace,
    build_discrete_actuator_state_space,
)
from src.physics.interface_models_d1.device_twins_d1 import StructuralExciterTwinD1
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2


@dataclass(frozen=True)
class ChannelActuatorSpec:
    """Per-channel physical actuator specification & discretized bilinear state-space."""
    channel_idx: int
    driver_id: str
    device_class: str              # "loudspeaker" | "impedance_cell" | "structural_exciter"
    role_layer: str                # "aperture" | "impedance" | "structural" | "cavity" | "volumetric"
    vmax_v: float
    xmax_m: float
    pmax_w: float
    headroom_scale: float
    si_feasibility_status: str
    xmax_verified: bool
    assumed_xmax_mm: float | None
    discrete_ss: DiscreteActuatorStateSpace
    v_lim_pk_f: np.ndarray         # (F_rir,) frequency-dependent voltage ceiling [V]

    @property
    def effective_vmax_v(self) -> float:
        return float(self.headroom_scale * self.vmax_v)

    @property
    def effective_xmax_m(self) -> float:
        return float(self.headroom_scale * self.xmax_m)

    @property
    def effective_pmax_w(self) -> float:
        return float((self.headroom_scale ** 2) * self.pmax_w)


def build_channel_state_space(
    twin: SpeakerDigitalTwinV2 | StructuralExciterTwinD1,
    fs_hz: int = 4000,
    horizon_H: int = 8,
    le_clamp_nyq_frac: float = 0.45,
) -> DiscreteActuatorStateSpace:
    """
    Build exact bilinear (Tustin) 3-state discrete state-space `s = [i, x, v]` for either:
      - `SpeakerDigitalTwinV2` (uses enclosed compliance `Cmt_m_n`)
      - `StructuralExciterTwinD1` (uses inertial suspension compliance `Cms_m_n`)
    """
    if isinstance(twin, SpeakerDigitalTwinV2):
        return build_discrete_actuator_state_space(
            twin, fs_hz=fs_hz, horizon_H=horizon_H, le_clamp_nyq_frac=le_clamp_nyq_frac,
        )

    if isinstance(twin, StructuralExciterTwinD1):
        Re = float(twin.Re_ohm)
        Le = max(float(twin.Le_h), Re / (2.0 * np.pi * le_clamp_nyq_frac * fs_hz))
        Bl = float(twin.Bl_tm)
        Mms = float(twin.Mms_kg)
        inv_Cms = 1.0 / float(twin.Cms_m_n)
        ws = 2.0 * np.pi * float(twin.Fs_hz)
        qes = (ws * Mms * Re) / max(Bl ** 2, 1e-9)
        inv_qms = max((1.0 / max(float(twin.Qts), 0.1)) - (1.0 / max(qes, 0.1)), 0.05)
        Rms = ws * Mms * inv_qms

        A_c = np.array([
            [-Re / Le, 0.0, -Bl / Le],
            [0.0, 0.0, 1.0],
            [Bl / Mms, -inv_Cms / Mms, -Rms / Mms],
        ], dtype=np.float64)
        B_c = np.array([[1.0 / Le], [0.0], [0.0]], dtype=np.float64)
        C_c = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [Bl, 0.0, 0.0],
        ], dtype=np.float64)
        D_c = np.zeros((3, 1), dtype=np.float64)

        A_d, B_d, C_d, D_d, _ = signal.cont2discrete(
            (A_c, B_c, C_c, D_c), dt=1.0 / float(fs_hz), method="bilinear",
        )
        A_d = np.asarray(A_d, dtype=np.float64)
        B_d = np.asarray(B_d, dtype=np.float64).reshape(3)
        C_d = np.asarray(C_d, dtype=np.float64)
        D_d = np.asarray(D_d, dtype=np.float64).reshape(3)

        C_i, D_i = C_d[0].copy(), float(D_d[0])
        C_x, D_x = C_d[1].copy(), float(D_d[1])
        C_p, D_p = C_d[2].copy(), float(D_d[2])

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
            fs_hz=int(fs_hz),
            A=A_d,
            B=B_d,
            C_i=C_i,
            D_i=D_i,
            C_x=C_x,
            D_x=D_x,
            C_p=C_p,
            D_p=D_p,
            horizon_H=H,
            C_xh=C_xh,
            g_xh=g_xh,
        )

    raise TypeError(f"Unsupported actuator twin type: {type(twin).__name__}")


@njit(fastmath=False)
def _numba_hetero_excursion_qp_core(
    v_in,         # (B, K)
    s_state,      # (B, 3) modified in place
    v_prev,       # (B,) modified in place
    p_win,        # (B,) modified in place
    A_b,          # (B, 3, 3)
    B_b,          # (B, 3)
    C_xh_b,       # (B, H+1, 3)
    g_xh_b,       # (B, H+1)
    C_i_b,        # (B, 3)
    D_i_b,        # (B,)
    v_lim_b,      # (B,)
    x_lim_b,      # (B,)
    pmax_w_b,     # (B,)
    lam_slew,
    pow_alpha,
):
    """Exact Numba-JIT per-channel heterogeneous causal short-horizon excursion QP."""
    B, K = v_in.shape
    H_p1 = C_xh_b.shape[1]
    v_out = np.zeros((B, K), dtype=np.float64)
    n_proj = 0
    n_infeas = 0

    for j in range(K):
        for b in range(B):
            s0 = s_state[b, 0]
            s1 = s_state[b, 1]
            s2 = s_state[b, 2]
            v_cmd = v_in[b, j]
            v_lim = v_lim_b[b]
            x_lim = x_lim_b[b]
            pmax_w = pmax_w_b[b]
            v_lo = -v_lim
            v_hi = v_lim

            if p_win[b] > 0.85 * pmax_w:
                ratio_p = (0.85 * pmax_w) / p_win[b]
                if ratio_p < 0.1:
                    ratio_p = 0.1
                scale_p = np.sqrt(ratio_p)
                v_lo *= scale_p
                v_hi *= scale_p

            for h in range(H_p1):
                xf_h = C_xh_b[b, h, 0] * s0 + C_xh_b[b, h, 1] * s1 + C_xh_b[b, h, 2] * s2
                g = g_xh_b[b, h]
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

            if v_lo <= v_hi:
                v_unc = (v_cmd + lam_slew * v_prev[b]) / (1.0 + lam_slew)
                if v_unc < v_lo:
                    v_star = v_lo
                elif v_unc > v_hi:
                    v_star = v_hi
                else:
                    v_star = v_unc
                if abs(v_star - v_cmd) > 1e-5:
                    n_proj += 1
            else:
                n_infeas += 1
                n_proj += 1
                best_v = 0.0
                best_pk = 1e30
                for ci in range(H_p1 + 2):
                    if ci == 0:
                        vc = -v_lim
                    elif ci == 1:
                        vc = 0.0
                    elif ci == 2:
                        vc = v_lim
                    else:
                        hh = ci - 2
                        gg = g_xh_b[b, hh]
                        if abs(gg) <= 1e-12:
                            continue
                        xf_hh = C_xh_b[b, hh, 0] * s0 + C_xh_b[b, hh, 1] * s1 + C_xh_b[b, hh, 2] * s2
                        vc = -xf_hh / gg
                        if vc < -v_lim:
                            vc = -v_lim
                        elif vc > v_lim:
                            vc = v_lim
                    pk = 0.0
                    for h in range(H_p1):
                        val = abs(
                            (C_xh_b[b, h, 0] * s0 + C_xh_b[b, h, 1] * s1 + C_xh_b[b, h, 2] * s2)
                            + g_xh_b[b, h] * vc
                        )
                        if val > pk:
                            pk = val
                    if pk < best_pk:
                        best_pk = pk
                        best_v = vc
                v_star = best_v

            i_est = C_i_b[b, 0] * s0 + C_i_b[b, 1] * s1 + C_i_b[b, 2] * s2 + D_i_b[b] * v_star
            p_inst = v_star * i_est
            if p_inst < 0.0:
                p_inst = 0.0
            p_win[b] = (1.0 - pow_alpha) * p_win[b] + pow_alpha * p_inst

            ns0 = A_b[b, 0, 0] * s0 + A_b[b, 0, 1] * s1 + A_b[b, 0, 2] * s2 + B_b[b, 0] * v_star
            ns1 = A_b[b, 1, 0] * s0 + A_b[b, 1, 1] * s1 + A_b[b, 1, 2] * s2 + B_b[b, 1] * v_star
            ns2 = A_b[b, 2, 0] * s0 + A_b[b, 2, 1] * s1 + A_b[b, 2, 2] * s2 + B_b[b, 2] * v_star
            s_state[b, 0] = ns0
            s_state[b, 1] = ns1
            s_state[b, 2] = ns2
            v_prev[b] = v_star
            v_out[b, j] = v_star

    return v_out, n_proj, n_infeas


class HeterogeneousActuatorProjectorE:
    """
    Per-channel heterogeneous causal actuator constraint enforcer (`BUG-049`).
    Each channel `b` uses its own state-space `(A_b, B_b, C_i_b, D_i_b, C_xh_b, g_xh_b)`
    and its own headroom-scaled `(V_lim[b], X_lim[b], P_max[b])`.
    """

    def __init__(
        self,
        channel_specs: Sequence[ChannelActuatorSpec],
        fs_hz: int = 4000,
        mode: str = "state_space_excursion_qp",
        robust_x_ratio: float = 0.92,
        robust_v_ratio: float = 0.96,
        slew_penalty_lambda: float = 0.05,
        power_window_s: float = 0.25,
    ):
        if mode not in ("voltage_only", "state_space_excursion_qp"):
            raise ValueError(f"Unsupported projector mode={mode!r}")
        if not channel_specs:
            raise ValueError("channel_specs must be non-empty")

        self.channel_specs = tuple(channel_specs)
        self.B = len(self.channel_specs)
        self.fs_hz = int(fs_hz)
        self.mode = str(mode)
        self.lam_slew = float(slew_penalty_lambda)
        self.pow_alpha = min(1.0, 1.0 / max(power_window_s * fs_hz, 1.0))

        H_p1 = self.channel_specs[0].discrete_ss.C_xh.shape[0]
        self.A_b = np.zeros((self.B, 3, 3), dtype=np.float64)
        self.B_b = np.zeros((self.B, 3), dtype=np.float64)
        self.C_xh_b = np.zeros((self.B, H_p1, 3), dtype=np.float64)
        self.g_xh_b = np.zeros((self.B, H_p1), dtype=np.float64)
        self.C_i_b = np.zeros((self.B, 3), dtype=np.float64)
        self.D_i_b = np.zeros(self.B, dtype=np.float64)
        self.C_x_b = np.zeros((self.B, 3), dtype=np.float64)
        self.D_x_b = np.zeros(self.B, dtype=np.float64)

        self.vmax_eff_b = np.zeros(self.B, dtype=np.float64)
        self.xmax_eff_b = np.zeros(self.B, dtype=np.float64)
        self.pmax_eff_b = np.zeros(self.B, dtype=np.float64)

        for b, spec in enumerate(self.channel_specs):
            ss = spec.discrete_ss
            if ss.fs_hz != self.fs_hz:
                raise ValueError(f"Channel {b} fs_hz={ss.fs_hz} != projector fs_hz={self.fs_hz}")
            self.A_b[b] = ss.A
            self.B_b[b] = ss.B
            self.C_xh_b[b] = ss.C_xh
            self.g_xh_b[b] = ss.g_xh
            self.C_i_b[b] = ss.C_i
            self.D_i_b[b] = float(ss.D_i)
            self.C_x_b[b] = ss.C_x
            self.D_x_b[b] = float(ss.D_x)
            self.vmax_eff_b[b] = spec.effective_vmax_v
            self.xmax_eff_b[b] = spec.effective_xmax_m
            self.pmax_eff_b[b] = spec.effective_pmax_w

        self.v_lim_b = np.ascontiguousarray(float(robust_v_ratio) * self.vmax_eff_b, dtype=np.float64)
        self.x_lim_b = np.ascontiguousarray(float(robust_x_ratio) * self.xmax_eff_b, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self._s = np.zeros((self.B, 3), dtype=np.float64)
        self._v_prev = np.zeros(self.B, dtype=np.float64)
        self._p_win = np.zeros(self.B, dtype=np.float64)
        self.n_projected_samples = 0
        self.n_infeasible_braking_fallbacks = 0
        self.n_total_bar_samples = 0

    def project_sequence(self, v_cmd_seq: np.ndarray) -> np.ndarray:
        """Reset state and causally project a full `(B, N)` command sequence through per-channel SI bounds."""
        self.reset()
        return self.project_block(v_cmd_seq)

    def project_block(self, v_cmd_blk: np.ndarray) -> np.ndarray:
        v_in = np.where(np.isfinite(v_cmd_blk), v_cmd_blk, 0.0)
        K = v_in.shape[1]
        if self.mode == "voltage_only":
            v_out = np.clip(v_in, -self.vmax_eff_b[:, None], self.vmax_eff_b[:, None])
            self.n_projected_samples += int(np.sum(np.abs(v_in) > self.vmax_eff_b[:, None]))
            self.n_total_bar_samples += int(self.B * K)
            return v_out

        v_out, n_p, n_inf = _numba_hetero_excursion_qp_core(
            np.ascontiguousarray(v_in, dtype=np.float64),
            self._s,
            self._v_prev,
            self._p_win,
            self.A_b,
            self.B_b,
            self.C_xh_b,
            self.g_xh_b,
            self.C_i_b,
            self.D_i_b,
            self.v_lim_b,
            self.x_lim_b,
            self.pmax_eff_b,
            self.lam_slew,
            self.pow_alpha,
        )
        self.n_projected_samples += int(n_p)
        self.n_infeasible_braking_fallbacks += int(n_inf)
        self.n_total_bar_samples += int(self.B * K)
        return v_out

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "n_channels": int(self.B),
            "v_lim_min_v": round(float(np.min(self.v_lim_b)), 3),
            "v_lim_max_v": round(float(np.max(self.v_lim_b)), 3),
            "x_lim_min_mm": round(float(np.min(self.x_lim_b) * 1e3), 3),
            "x_lim_max_mm": round(float(np.max(self.x_lim_b) * 1e3), 3),
            "projected_sample_pct": round(100.0 * self.n_projected_samples / max(self.n_total_bar_samples, 1), 4),
            "infeasible_braking_fallbacks": int(self.n_infeasible_braking_fallbacks),
            "thermal_transient_status": "NOT VERIFIED",
        }


def simulate_channel_states_e(
    u_applied: np.ndarray,
    channel_specs: Sequence[ChannelActuatorSpec],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate true per-channel bilinear state-space `[i, x, p_elec]` for SI telemetry."""
    B, N = u_applied.shape
    if B != len(channel_specs):
        raise ValueError(f"u_applied channels {B} != len(channel_specs) {len(channel_specs)}")
    i_arr = np.zeros((B, N), dtype=np.float64)
    x_arr = np.zeros((B, N), dtype=np.float64)
    p_arr = np.zeros((B, N), dtype=np.float64)
    for b, spec in enumerate(channel_specs):
        ss = spec.discrete_ss
        s = np.zeros(3, dtype=np.float64)
        A, Bv, Ci, Di, Cx, Dx = ss.A, ss.B, ss.C_i, float(ss.D_i), ss.C_x, float(ss.D_x)
        ub = u_applied[b]
        for n in range(N):
            vn = float(ub[n])
            iv = float(Ci @ s + Di * vn)
            xv = float(Cx @ s + Dx * vn)
            i_arr[b, n] = iv
            x_arr[b, n] = xv
            p_arr[b, n] = vn * iv
            s = A @ s + Bv * vn
    return i_arr, x_arr, p_arr


def check_channel_si_bounds(
    u_applied: np.ndarray,
    x_cone_m: np.ndarray,
    p_elec_w: np.ndarray,
    channel_specs: Sequence[ChannelActuatorSpec],
    eval_start_sample: int = 0,
    tol_ratio: float = 1.025,
) -> dict[str, Any]:
    """
    Audit per-channel voltage, excursion, and active power against each channel's own
    `(headroom_scale * Vmax, headroom_scale * Xmax, headroom_scale^2 * Pmax)`.
    """
    B = len(channel_specs)
    s0 = int(eval_start_sample)
    u_ev = u_applied[:, s0:]
    x_ev = x_cone_m[:, s0:]
    p_ev = p_elec_w[:, s0:]

    per_channel: list[dict[str, Any]] = []
    all_ok = True
    all_xmax_verified = True
    for b, spec in enumerate(channel_specs):
        v_pk = float(np.max(np.abs(u_ev[b]))) if u_ev.shape[1] > 0 else 0.0
        x_pk_m = float(np.max(np.abs(x_ev[b]))) if x_ev.shape[1] > 0 else 0.0
        p_avg = float(np.mean(np.maximum(p_ev[b], 0.0))) if p_ev.shape[1] > 0 else 0.0

        v_ok = bool(v_pk <= spec.effective_vmax_v * tol_ratio)
        x_ok = bool(x_pk_m <= spec.effective_xmax_m * tol_ratio)
        p_ok = bool(p_avg <= spec.effective_pmax_w * tol_ratio)
        ch_ok = bool(v_ok and x_ok and p_ok)
        all_ok = all_ok and ch_ok
        all_xmax_verified = all_xmax_verified and bool(spec.xmax_verified)
        per_channel.append({
            "channel_idx": b,
            "driver_id": spec.driver_id,
            "role_layer": spec.role_layer,
            "headroom_scale": spec.headroom_scale,
            "xmax_verified": spec.xmax_verified,
            "v_peak_v": round(v_pk, 4),
            "v_lim_eff_v": round(spec.effective_vmax_v, 4),
            "x_peak_mm": round(x_pk_m * 1e3, 4),
            "x_lim_eff_mm": round(spec.effective_xmax_m * 1e3, 4),
            "p_avg_w": round(p_avg, 4),
            "p_lim_eff_w": round(spec.effective_pmax_w, 4),
            "within_channel_si": ch_ok,
        })

    return {
        "within_si_bounds": all_ok,
        "all_xmax_verified": all_xmax_verified,
        "si_feasibility_status": (
            "SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED"
            if all_xmax_verified
            else "NOT_VERIFIED_XMAX_MISSING_IN_DATASHEET"
        ),
        "u_peak_v": round(max((c["v_peak_v"] for c in per_channel), default=0.0), 4),
        "x_peak_mm": round(max((c["x_peak_mm"] for c in per_channel), default=0.0), 4),
        "p_avg_max_w": round(max((c["p_avg_w"] for c in per_channel), default=0.0), 4),
        "per_channel": per_channel,
    }


def audit_sequence_si_bounds_e(
    u_applied: np.ndarray,
    channel_specs: Sequence[ChannelActuatorSpec],
    eval_start_sample: int = 0,
    tol_ratio: float = 1.025,
) -> dict[str, Any]:
    """Simulate exact per-channel electrical/mechanical states and audit SI bounds."""
    _, x_arr, p_arr = simulate_channel_states_e(u_applied, channel_specs)
    return check_channel_si_bounds(
        u_applied, x_arr, p_arr, channel_specs, eval_start_sample=eval_start_sample, tol_ratio=tol_ratio,
    )
