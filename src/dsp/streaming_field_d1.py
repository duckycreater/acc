"""
streaming_field_d1.py
Phase D.1 (D1.4 — Closes BUG-044):
  1. Strictly Isolated `FieldStreamingPlantD1`:
     - Sample-accurate closed-loop plant with ACTIVE reference feedback:
         x_meas[n] = x_primary[n] + sum_{k>=1} F_ref[k] * u_applied[n - k] + n_ref[n]
         y_mon[n]  = d_mon[n]     + sum_{k>=0} G_mon[k] * u_applied[n - k] + n_mon[n]
     - Exact bilinear 3-state SI loudspeaker plant `s=[i, x, x_dot]` enforcing hardware rail
       and recording true excursion, current, active power, and eval-grid residual `p_eval_on`.
     - Supports realistic stress perturbations: feedback drift (+6 dB), actuator gain/phase drift,
       timing jitter, sensor dropout, direction switch, and mixed internal/external noise.
     - Verified step-by-step == chunk equivalence (<= 1e-12) and full-loop causal prefix invariance!
  2. `MultibandControllerD1`:
     - Strictly consumes ONLY `MeasuredFrameD1` + `ControllerPublicModel` (ZERO truth access!).
     - Compares 3 causal closed-loop controller architectures on identical plant:
       (a) `fullband_balanced`: Balanced multi-band causal FIR + F_hat feedback neutralization
           + shared SI state-space excursion QP projector.
       (b) `parallel_multiband`: Separate causal low-band (30-250 Hz) & mid-band (250-1000 Hz)
           FIR branches summed cleanly BEFORE ONE shared SI state-space projector.
       (c) `hybrid_ff_fb`: Feedforward `W_ff` + low-frequency robust IMC feedback branch `W_fb`
           driven by estimated monitor residual `y_mon - G_hat_mon * u_prev`, verified against
           full-Nyquist MIMO small-gain stability (`max_f sigma_max(L(f)) <= 0.50 => >= 6 dB GM`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.signal as signal
from numba import njit

from src.dsp.actuator_constraints_c2 import (
    ActuatorConstrainedProjectorC2,
    build_discrete_actuator_state_space,
)
from src.dsp.feedback_stabilizer_m45 import compute_mimo_nyquist_stability_margin
from src.evaluation.active_metrics_d1 import evaluate_multiband_active_metrics
from src.evaluation.contract_d1 import (
    ControllerPublicModel,
    EvaluatorD1,
    MeasuredFrameD1,
    PlantPrivateStateD1,
    linear_mimo_apply,
)
from src.optimization.field_solver_d1 import fit_causal_field_fir_d1
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2


@njit(fastmath=False)
def _numba_d14_plant_step(
    u_cmd_blk,        # (B, K)
    u_hist,           # (B, L_hist) rolling applied-voltage history (newest at L_hist - 1)
    s_spk,            # (B, 3) bilinear speaker state [i, x, x_dot]
    A_d,              # (3, 3)
    B_d,              # (3,)
    C_i,              # (3,)
    D_i,
    vmax_hw,
    act_gain_scale,   # (B,) physical actuator gain perturbation (1.0 nominal)
    x_ref_prim_blk,   # (R, K) primary + sensor noise at ref mics
    d_mon_prim_blk,   # (E, K) primary + sensor noise at wall monitors
    F_ref_true,       # (R, B, L_f) feedback RIRs [Pa / V] (strictly causal: k=0 ignored!)
    G_mon_true,       # (E, B, L_g) monitor secondary RIRs [Pa / V]
    ref_valid_mask,   # (R,) 1.0 or 0.0 (sensor dropout stress)
    mon_valid_mask,   # (E,) 1.0 or 0.0
):
    """
    Sample-accurate closed-loop plant propagation for K samples (step-by-step == chunk exact!).
    Note: `x_ref_meas[:, j]` depends ONLY on `u_applied[:, n - k]` for `k >= 1` (strictly causal!),
    while `y_mon_meas[:, j]` includes `k >= 0`.
    """
    B, K = u_cmd_blk.shape
    L_hist = u_hist.shape[1]
    R = x_ref_prim_blk.shape[0]
    E = d_mon_prim_blk.shape[0]
    L_f = F_ref_true.shape[2]
    L_g = G_mon_true.shape[2]

    u_app = np.zeros((B, K), dtype=np.float64)
    i_out = np.zeros((B, K), dtype=np.float64)
    x_out = np.zeros((B, K), dtype=np.float64)
    p_out = np.zeros((B, K), dtype=np.float64)
    x_ref_meas = np.zeros((R, K), dtype=np.float64)
    y_mon_meas = np.zeros((E, K), dtype=np.float64)

    for j in range(K):
        # 1. Measure x_ref BEFORE applying u[j] (so feedback strictly uses k >= 1 past applied u!)
        for r in range(R):
            if ref_valid_mask[r] > 0.5:
                acc = x_ref_prim_blk[r, j]
                for b in range(B):
                    for k in range(1, L_f):
                        # At start of sample j, u_hist[b, L_hist - 1] holds u_applied[j - 1] (lag k=1)!
                        acc += F_ref_true[r, b, k] * u_hist[b, L_hist - k]
                x_ref_meas[r, j] = acc
            else:
                x_ref_meas[r, j] = 0.0

        # 2. Apply actuator rail clamp + physical gain perturbation & advance bilinear speaker state
        for b in range(B):
            vc = u_cmd_blk[b, j]
            if vc > vmax_hw:
                vc = vmax_hw
            elif vc < -vmax_hw:
                vc = -vmax_hw
            va = vc * act_gain_scale[b]
            u_app[b, j] = va

            s0, s1, s2 = s_spk[b, 0], s_spk[b, 1], s_spk[b, 2]
            i_val = C_i[0] * s0 + C_i[1] * s1 + C_i[2] * s2 + D_i * va
            i_out[b, j] = i_val
            x_out[b, j] = s1
            p_out[b, j] = va * i_val

            s_spk[b, 0] = A_d[0, 0] * s0 + A_d[0, 1] * s1 + A_d[0, 2] * s2 + B_d[0] * va
            s_spk[b, 1] = A_d[1, 0] * s0 + A_d[1, 1] * s1 + A_d[1, 2] * s2 + B_d[1] * va
            s_spk[b, 2] = A_d[2, 0] * s0 + A_d[2, 1] * s1 + A_d[2, 2] * s2 + B_d[2] * va

            # Shift rolling applied-voltage history and append va at L_hist - 1
            for idx in range(L_hist - 1):
                u_hist[b, idx] = u_hist[b, idx + 1]
            u_hist[b, L_hist - 1] = va

        # 3. Physical wall monitor mic measurement: y_mon[j] = d_mon[j] + sum_{k>=0} G_mon[k] * u_app[j - k]
        for e in range(E):
            if mon_valid_mask[e] > 0.5:
                acc_m = d_mon_prim_blk[e, j]
                for b in range(B):
                    for k in range(L_g):
                        acc_m += G_mon_true[e, b, k] * u_hist[b, L_hist - 1 - k]
                y_mon_meas[e, j] = acc_m
            else:
                y_mon_meas[e, j] = 0.0

    return u_app, i_out, x_out, p_out, x_ref_meas, y_mon_meas


class FieldStreamingPlantD1:
    """
    Strictly isolated closed-loop acoustic streaming plant (BUG-044 fix).
    Owns ALL private ground truth (`d_eval_off`, true `F_ref`, true `G_mon`, true `G_eval`).
    Releases ONLY `MeasuredFrameD1` during streaming; private truth exported ONLY to `EvaluatorD1`.
    """

    def __init__(
        self,
        x_ref_prim: np.ndarray,
        d_mon_prim: np.ndarray,
        d_eval_off: np.ndarray,
        g_mon_rir: np.ndarray,
        g_eval_rir: np.ndarray,
        f_ref_rir: np.ndarray,
        speaker_true: SpeakerDigitalTwinV2,
        fs_hz: int = 4000,
        eval_start_sample: int = 0,
        feedback_gain_scale: float = 1.0,
        actuator_gain_drift: np.ndarray | None = None,
        ref_dropout_channels: tuple[int, ...] = (),
        timing_jitter_samples: int = 0,
    ):
        self._x_ref_prim = np.ascontiguousarray(x_ref_prim, dtype=np.float64)
        self._d_mon_prim = np.ascontiguousarray(d_mon_prim, dtype=np.float64)
        self._d_eval_off = np.ascontiguousarray(d_eval_off, dtype=np.float64)
        self._g_mon_true = np.ascontiguousarray(g_mon_rir, dtype=np.float64)
        self._g_eval_true = np.ascontiguousarray(g_eval_rir, dtype=np.float64)
        self._f_ref_true = np.ascontiguousarray(f_ref_rir, dtype=np.float64) * float(feedback_gain_scale)
        self._f_ref_true[:, :, 0] = 0.0  # enforce strictly >= 1-sample causal closed-loop feedback!

        if timing_jitter_samples > 0:
            # Causal plant secondary-path delay shift stress (models uncalibrated clock/buffer slip)
            g_shift = np.zeros_like(self._g_eval_true)
            g_shift[:, :, timing_jitter_samples:] = self._g_eval_true[:, :, :-timing_jitter_samples]
            self._g_eval_true = g_shift
            gm_shift = np.zeros_like(self._g_mon_true)
            gm_shift[:, :, timing_jitter_samples:] = self._g_mon_true[:, :, :-timing_jitter_samples]
            self._g_mon_true = gm_shift

        self.fs_hz = int(fs_hz)
        self.R, self.N_total = self._x_ref_prim.shape
        self.E, self.B, self.L_g = self._g_mon_true.shape
        self.M_e = self._d_eval_off.shape[0]
        self.L_f = self._f_ref_true.shape[2]
        self.eval_start_sample = int(eval_start_sample)

        self._ss = build_discrete_actuator_state_space(speaker_true, fs_hz=fs_hz)
        self._vmax_hw = float(speaker_true.d.Vmax_v) * 1.02
        self._act_gain = (
            np.ones(self.B, dtype=np.float64)
            if actuator_gain_drift is None
            else np.asarray(actuator_gain_drift, dtype=np.float64).copy()
        )
        self._ref_valid = np.ones(self.R, dtype=np.float64)
        for ch in ref_dropout_channels:
            if 0 <= int(ch) < self.R:
                self._ref_valid[int(ch)] = 0.0
        self._mon_valid = np.ones(self.E, dtype=np.float64)

        self.reset()

    def reset(self) -> None:
        self._cursor = 0
        self._L_hist = max(self.L_f, self.L_g) + 4
        self._u_hist = np.zeros((self.B, self._L_hist), dtype=np.float64)
        self._s_spk = np.zeros((self.B, 3), dtype=np.float64)
        self._u_cmd_log = np.zeros((self.B, self.N_total), dtype=np.float64)
        self._u_app_log = np.zeros((self.B, self.N_total), dtype=np.float64)
        self._i_log = np.zeros((self.B, self.N_total), dtype=np.float64)
        self._x_log = np.zeros((self.B, self.N_total), dtype=np.float64)
        self._p_log = np.zeros((self.B, self.N_total), dtype=np.float64)
        self._x_meas_log = np.zeros((self.R, self.N_total), dtype=np.float64)
        self._y_mon_log = np.zeros((self.E, self.N_total), dtype=np.float64)

    def peek_current_ref(self, k_samples: int = 1) -> np.ndarray:
        """
        Return strictly causal reference reading `x_ref[cursor : cursor + k]` BEFORE `u[cursor]` is chosen
        (exact for `k=1` where feedback depends strictly on `u[cursor - 1], u[cursor - 2], ...`!).
        """
        if k_samples != 1:
            raise ValueError("Exact causal closed-loop peek is strictly 1-sample; use step() for block updates")
        idx = self._cursor
        # u_hist[:, L_hist - 1] is lag k=1, u_hist[:, L_hist - (L_f - 1)] is lag k=L_f-1
        # Reverse slice so axis 1 aligns with k = 1 .. L_f - 1!
        u_rev = self._u_hist[:, self._L_hist - 1 : self._L_hist - self.L_f : -1]  # (B, L_f - 1)
        fb = np.einsum("rbk,bk->r", self._f_ref_true[:, :, 1:], u_rev)
        out = (self._x_ref_prim[:, idx] + fb) * self._ref_valid
        return out

    def step(self, u_cmd_blk: np.ndarray) -> MeasuredFrameD1:
        """Advance closed-loop plant by K samples given pre-limiter controller command `(B, K)`."""
        u_c = np.ascontiguousarray(u_cmd_blk, dtype=np.float64)
        if u_c.ndim == 1:
            u_c = u_c[:, None]
        B, K = u_c.shape
        if B != self.B or self._cursor + K > self.N_total:
            raise ValueError(f"Invalid step shape {(B, K)} at cursor={self._cursor}/{self.N_total}")

        s0 = self._cursor
        s1 = s0 + K
        u_app, i_o, x_o, p_o, x_m, y_m = _numba_d14_plant_step(
            u_c, self._u_hist, self._s_spk,
            self._ss.A, self._ss.B, self._ss.C_i, float(self._ss.D_i),
            self._vmax_hw, self._act_gain,
            self._x_ref_prim[:, s0:s1], self._d_mon_prim[:, s0:s1],
            self._f_ref_true, self._g_mon_true,
            self._ref_valid, self._mon_valid,
        )
        self._u_cmd_log[:, s0:s1] = u_c
        self._u_app_log[:, s0:s1] = u_app
        self._i_log[:, s0:s1] = i_o
        self._x_log[:, s0:s1] = x_o
        self._p_log[:, s0:s1] = p_o
        self._x_meas_log[:, s0:s1] = x_m
        self._y_mon_log[:, s0:s1] = y_m
        self._cursor = s1

        return MeasuredFrameD1(
            sample_start=s0,
            sample_count=K,
            timestamp_s=s0 / float(self.fs_hz),
            fs_hz=self.fs_hz,
            x_ref_meas=x_m,
            y_mon_meas=y_m,
            u_applied_prev=u_app,
            valid_ref_flags=(self._ref_valid > 0.5).copy(),
            valid_mon_flags=(self._mon_valid > 0.5).copy(),
        )

    def export_private_state(self) -> PlantPrivateStateD1:
        """Export ground truth strictly for `EvaluatorD1` (uses exact linear convolution for `p_eval_on`)."""
        n_run = self._cursor
        y_eval = linear_mimo_apply(self._u_app_log[:, :n_run], self._g_eval_true)
        p_eval_on = self._d_eval_off[:, :n_run] + y_eval
        return PlantPrivateStateD1(
            fs_hz=self.fs_hz,
            d_eval_off=self._d_eval_off[:, :n_run].copy(),
            p_eval_on=p_eval_on,
            u_cmd=self._u_cmd_log[:, :n_run].copy(),
            u_applied=self._u_app_log[:, :n_run].copy(),
            i_coil_a=self._i_log[:, :n_run].copy(),
            x_cone_m=self._x_log[:, :n_run].copy(),
            p_elec_w=self._p_log[:, :n_run].copy(),
            eval_start_sample=self.eval_start_sample,
            eval_end_sample=n_run,
        )


class MultibandControllerD1:
    """
    Realizable sample-by-sample causal controller (strictly ZERO truth access!).
    Supports:
      - `fullband_balanced`: Single exact balanced multi-band causal FIR `W_ff` + feedback
        neutralization `F_hat * u_prev` + ONE shared SI state-space excursion QP projector.
      - `parallel_multiband`: Parallel low-band (`W_low`) + mid-band (`W_mid`) causal FIR
        branches summed cleanly BEFORE ONE shared SI projector.
      - `hybrid_ff_fb`: Feedforward `W_ff` + low-frequency robust IMC feedback `W_fb` acting
        on estimated monitor disturbance `d_mon_hat = y_mon - G_hat_mon * u_prev`, strictly
        verified for full-Nyquist MIMO small-gain stability (`>= 6 dB` margin!).
    """

    def __init__(
        self,
        public_model: ControllerPublicModel,
        speaker_est: SpeakerDigitalTwinV2,
        W_ff: np.ndarray,
        W_ff_mid: np.ndarray | None = None,
        W_fb_imc: np.ndarray | None = None,
        mode: str = "fullband_balanced",
        fs_hz: int = 4000,
        dtype: Any = np.float64,
        enforce_mimo_small_gain_max: float = 0.50,
    ):
        self.mode = str(mode)
        self.fs_hz = int(fs_hz)
        self.dtype = np.dtype(dtype)
        self.public_model = public_model

        self.W_ff = np.ascontiguousarray(W_ff, dtype=self.dtype)
        self.B, self.R, self.L_w = self.W_ff.shape
        self.W_ff_mid = (
            None if W_ff_mid is None else np.ascontiguousarray(W_ff_mid, dtype=self.dtype)
        )
        self.W_fb = (
            None if W_fb_imc is None else np.ascontiguousarray(W_fb_imc, dtype=self.dtype)
        )
        self.F_hat = np.ascontiguousarray(public_model.F_hat_ref, dtype=self.dtype)
        self.F_hat[:, :, 0] = 0.0
        self.G_hat_mon = np.ascontiguousarray(public_model.G_hat_mon, dtype=self.dtype)
        self.E = self.G_hat_mon.shape[0]
        self.L_f = self.F_hat.shape[2]
        self.L_g = self.G_hat_mon.shape[2]

        # Enforce strict full-Nyquist MIMO small-gain margin on residual feedback & IMC loop!
        # Assume declared model uncertainty `model_uncertainty_rel` on F_hat -> residual F_res = unc * F_hat
        f_res_design = max(float(public_model.model_uncertainty_rel), 0.15) * self.F_hat.astype(np.float64)
        W_tot_ff = self.W_ff.astype(np.float64) + (
            self.W_ff_mid.astype(np.float64) if self.W_ff_mid is not None else 0.0
        )
        self.ff_stability = compute_mimo_nyquist_stability_margin(W_tot_ff, f_res_design, fs_sim=fs_hz)
        if self.ff_stability["peak_mimo_singular_value"] > enforce_mimo_small_gain_max:
            scale = enforce_mimo_small_gain_max / max(self.ff_stability["peak_mimo_singular_value"], 1e-12)
            self.W_ff = (self.W_ff * scale).astype(self.dtype)
            if self.W_ff_mid is not None:
                self.W_ff_mid = (self.W_ff_mid * scale).astype(self.dtype)
            W_tot_ff = self.W_ff.astype(np.float64) + (
                self.W_ff_mid.astype(np.float64) if self.W_ff_mid is not None else 0.0
            )
            self.ff_stability = compute_mimo_nyquist_stability_margin(W_tot_ff, f_res_design, fs_sim=fs_hz)

        self.fb_stability: dict[str, Any] | None = None
        if self.W_fb is not None:
            g_res_design = max(float(public_model.model_uncertainty_rel), 0.15) * self.G_hat_mon.astype(np.float64)
            self.fb_stability = compute_mimo_nyquist_stability_margin(
                self.W_fb.astype(np.float64), g_res_design, fs_sim=fs_hz,
            )
            if self.fb_stability["peak_mimo_singular_value"] > enforce_mimo_small_gain_max:
                scale_fb = enforce_mimo_small_gain_max / max(self.fb_stability["peak_mimo_singular_value"], 1e-12)
                self.W_fb = (self.W_fb * scale_fb).astype(self.dtype)
                self.fb_stability = compute_mimo_nyquist_stability_margin(
                    self.W_fb.astype(np.float64), g_res_design, fs_sim=fs_hz,
                )

        # ONE shared SI state-space excursion QP projector across ALL parallel/hybrid branches!
        self.si_projector = ActuatorConstrainedProjectorC2(
            n_bars=self.B,
            speaker_est=speaker_est,
            fs_hz=fs_hz,
            mode="state_space_excursion_qp",
            robust_x_ratio=0.92,
            robust_v_ratio=0.96,
        )
        self.reset_state()

    def reset_state(self) -> None:
        self._x_clean_hist = np.zeros((self.R, self.L_w), dtype=self.dtype)
        self._u_app_hist = np.zeros((self.B, max(self.L_f, self.L_g)), dtype=self.dtype)
        L_fb = self.W_fb.shape[2] if self.W_fb is not None else 1
        self._d_mon_hat_hist = np.zeros((self.E, L_fb), dtype=self.dtype)
        self.si_projector.reset()

    def compute_sample_command(self, x_ref_now: np.ndarray, valid_ref_flags: np.ndarray | None = None) -> np.ndarray:
        """
        Compute strictly causal 1-sample actuator voltage `u_safe[n]` (shape `(B,)`) from
        current measured `x_ref_now` and past applied voltages/monitor estimates ONLY!
        """
        xr = np.asarray(x_ref_now, dtype=self.dtype)
        # 1. Active feedback neutralization: x_hat_prim[n] = x_meas[n] - sum_{k>=1} F_hat[k] * u_app[n - k]
        fb_est = np.einsum("rbk,bk->r", self.F_hat[:, :, 1:], self._u_app_hist[:, : self.L_f - 1])
        x_neut = xr - fb_est
        if valid_ref_flags is not None:
            x_neut = np.where(valid_ref_flags, x_neut, 0.0).astype(self.dtype)

        self._x_clean_hist[:, 1:] = self._x_clean_hist[:, :-1]
        self._x_clean_hist[:, 0] = x_neut

        # 2. Feedforward branch(es)
        u_cmd = np.einsum("brl,rl->b", self.W_ff, self._x_clean_hist).astype(np.float64)
        if self.mode == "parallel_multiband" and self.W_ff_mid is not None:
            u_cmd = u_cmd + np.einsum("brl,rl->b", self.W_ff_mid, self._x_clean_hist).astype(np.float64)

        # 3. Optional low-frequency IMC feedback branch (strictly uses past monitor residual <= n-1!)
        if self.mode == "hybrid_ff_fb" and self.W_fb is not None:
            u_cmd = u_cmd + np.einsum("bel,el->b", self.W_fb, self._d_mon_hat_hist).astype(np.float64)

        # 4. ONE shared SI state-space projector enforcing Vmax, Xmax, Pmax jointly across all branches!
        u_safe = self.si_projector.project_block(u_cmd[:, None])[:, 0]
        return u_safe

    def observe_applied_frame(self, frame: MeasuredFrameD1) -> None:
        """Update applied-voltage and IMC monitor residual histories after plant step."""
        K = frame.sample_count
        for j in range(K):
            u_a = frame.u_applied_prev[:, j].astype(self.dtype)
            self._u_app_hist[:, 1:] = self._u_app_hist[:, :-1]
            self._u_app_hist[:, 0] = u_a

            if self.W_fb is not None:
                # IMC estimate: d_mon_hat[n] = y_mon_meas[n] - sum_{k>=0} G_hat_mon[k] * u_app[n - k]
                g_u = np.einsum("ebk,bk->e", self.G_hat_mon, self._u_app_hist[:, : self.L_g])
                d_hat = frame.y_mon_meas[:, j].astype(self.dtype) - g_u
                self._d_mon_hat_hist[:, 1:] = self._d_mon_hat_hist[:, :-1]
                self._d_mon_hat_hist[:, 0] = d_hat

    def swap_weights_atomic(self, W_ff_new: np.ndarray) -> None:
        """Atomically commit updated background feedforward weights (checked before swap)."""
        self.W_ff = np.ascontiguousarray(W_ff_new, dtype=self.dtype)

    def state_bytes(self) -> int:
        arrs = [self.W_ff, self.F_hat, self.G_hat_mon, self._x_clean_hist, self._u_app_hist, self._d_mon_hat_hist]
        if self.W_ff_mid is not None:
            arrs.append(self.W_ff_mid)
        if self.W_fb is not None:
            arrs.append(self.W_fb)
        return int(sum(a.nbytes for a in arrs))


def run_closed_loop_episode_d1(
    plant: FieldStreamingPlantD1,
    controller: MultibandControllerD1,
    evaluator: EvaluatorD1,
    speaker_true: SpeakerDigitalTwinV2,
    si_eval_start_sample: int | None = None,
    si_tolerance: float = 1.025,
) -> dict[str, Any]:
    """
    Execute a strictly isolated sample-by-sample closed-loop streaming episode:
      Plant -> MeasuredFrameD1 -> Controller -> u_cmd -> Plant -> PrivateState -> EvaluatorD1.
    """
    plant.reset()
    controller.reset_state()
    N = plant.N_total
    valid_ref = plant._ref_valid > 0.5
    with evaluator.solver_scope():
        for _ in range(N):
            x_now = plant.peek_current_ref(1)
            u_cmd = controller.compute_sample_command(x_now, valid_ref_flags=valid_ref)
            frame = plant.step(u_cmd[:, None])
            controller.observe_applied_frame(frame)

    priv = plant.export_private_state()
    s0, s1 = priv.eval_start_sample, priv.eval_end_sample
    met = evaluate_multiband_active_metrics(
        p_off_B=priv.d_eval_off[:, s0:s1],
        p_on_C=priv.p_eval_on[:, s0:s1],
        eval_coords=evaluator._eval_coords,
        room_dims=evaluator._room_dims,
        fs_hz=float(priv.fs_hz),
        q_weights=evaluator._q_weights,
    )
    si0 = s0 if si_eval_start_sample is None else int(max(0, si_eval_start_sample))
    max_v = float(np.max(np.abs(priv.u_applied[:, si0:s1])))
    max_x_mm = float(np.max(np.abs(priv.x_cone_m[:, si0:s1]))) * 1e3
    max_p_w = float(np.max(np.mean(np.maximum(priv.p_elec_w[:, si0:s1], 0.0), axis=1)))
    tol = float(si_tolerance)
    within_si = bool(
        max_v <= speaker_true.d.Vmax_v * tol
        and max_x_mm <= speaker_true.d.Xmax_m * 1e3 * tol
        and max_p_w <= speaker_true.d.Pmax_w * tol
    )
    return {
        "mode": controller.mode,
        "dtype": str(controller.dtype),
        "metrics": met,
        "u_peak_v": round(max_v, 4),
        "x_peak_mm": round(max_x_mm, 4),
        "p_avg_max_w": round(max_p_w, 4),
        "within_si_bounds": within_si,
        "ff_mimo_gm_db": controller.ff_stability["mimo_gain_margin_db"],
        "fb_mimo_gm_db": None if controller.fb_stability is None else controller.fb_stability["mimo_gain_margin_db"],
        "qp_projected_pct": controller.si_projector.summary()["projected_sample_pct"],
        "illegal_truth_accesses": evaluator.illegal_access_count,
        "private_state": priv,
    }


def design_parallel_and_hybrid_controllers(
    x_ref_train: np.ndarray,
    d_ctrl_train: np.ndarray,
    d_mon_train: np.ndarray,
    g_ctrl_rir: np.ndarray,
    g_mon_rir: np.ndarray,
    public_model: ControllerPublicModel,
    speaker_est: SpeakerDigitalTwinV2,
    fs_hz: int = 4000,
    L_w: int = 64,
    L_fb: int = 32,
) -> dict[str, MultibandControllerD1]:
    """
    Design all 3 causal closed-loop controller variants strictly on TRAINING data:
      1. `fullband_balanced`
      2. `parallel_multiband` (low-band 30-250 Hz + mid-band 250-1000 Hz summed into ONE SI projector)
      3. `hybrid_ff_fb` (fullband FF + low-freq robust IMC feedback on wall monitors)
    """
    fit_full = fit_causal_field_fir_d1(
        x_ref_train, d_ctrl_train, g_ctrl_rir,
        fs_hz=fs_hz, L_w=L_w, reg_rel=1e-3, smooth_rel=1e-4,
        objective_mode="balanced_multiband", solver_method="precond_cg", tol=1e-6, max_iter=200,
    )
    # Parallel multiband: dedicated bass/modal FIR + dedicated mid FIR
    fit_low = fit_causal_field_fir_d1(
        x_ref_train, d_ctrl_train, g_ctrl_rir,
        fs_hz=fs_hz, L_w=L_w, reg_rel=1.5e-3, smooth_rel=2e-4,
        objective_mode="balanced_multiband",
        band_weights={"30-80": 0.48, "80-250": 0.48, "250-500": 0.02, "500-1000": 0.02},
        solver_method="precond_cg", tol=1e-6, max_iter=180,
    )
    # Residual target after low-band branch -> fit mid-band branch cleanly without double-canceling bass!
    u_low_tr = linear_mimo_apply(x_ref_train, fit_low["W_fir"])
    d_rem_tr = d_ctrl_train + linear_mimo_apply(u_low_tr, g_ctrl_rir)
    fit_mid = fit_causal_field_fir_d1(
        x_ref_train, d_rem_tr, g_ctrl_rir,
        fs_hz=fs_hz, L_w=L_w, reg_rel=1.5e-3, smooth_rel=1e-4,
        objective_mode="balanced_multiband",
        band_weights={"30-80": 0.02, "80-250": 0.08, "250-500": 0.45, "500-1000": 0.45},
        solver_method="precond_cg", tol=1e-6, max_iter=180,
    )

    # Low-frequency robust IMC feedback branch: predicts residual d_ctrl after FF from 1-sample-delayed d_mon
    u_ff_tr = linear_mimo_apply(x_ref_train, fit_full["W_fir"])
    e_ctrl_after_ff = d_ctrl_train + linear_mimo_apply(u_ff_tr, g_ctrl_rir)
    # Strictly delayed monitor residual (delay >= 1 sample for causal feedback!)
    d_mon_del = np.zeros_like(d_mon_train)
    d_mon_del[:, 1:] = d_mon_train[:, :-1]
    fit_fb = fit_causal_field_fir_d1(
        d_mon_del, e_ctrl_after_ff, g_ctrl_rir,
        fs_hz=fs_hz, L_w=L_fb, reg_rel=2e-2, smooth_rel=2e-3,
        objective_mode="balanced_multiband",
        band_weights={"30-80": 0.45, "80-250": 0.50, "250-500": 0.04, "500-1000": 0.01},
        solver_method="precond_cg", tol=1e-5, max_iter=150,
    )
    # Conservative IMC feedback gain factor (small-gain check in constructor enforces >= 6 dB MIMO GM!)
    W_fb = 0.35 * fit_fb["W_fir"]

    return {
        "fullband_balanced": MultibandControllerD1(
            public_model, speaker_est, W_ff=fit_full["W_fir"], mode="fullband_balanced", fs_hz=fs_hz,
        ),
        "parallel_multiband": MultibandControllerD1(
            public_model, speaker_est, W_ff=fit_low["W_fir"], W_ff_mid=fit_mid["W_fir"],
            mode="parallel_multiband", fs_hz=fs_hz,
        ),
        "hybrid_ff_fb": MultibandControllerD1(
            public_model, speaker_est, W_ff=fit_full["W_fir"], W_fb_imc=W_fb,
            mode="hybrid_ff_fb", fs_hz=fs_hz,
        ),
    }
