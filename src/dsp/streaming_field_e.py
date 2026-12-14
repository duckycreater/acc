"""
streaming_field_e.py
Phase E0 (BUG-049 / BUG-051 / BUG-053 Fix) — Heterogeneous Closed-Loop Streaming Plant,
Multi-Architecture Controller (`MultibandControllerE`), and Commissioned Controller Design.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from numba import njit

from src.dsp.actuator_constraints_e import (
    ChannelActuatorSpec,
    HeterogeneousActuatorProjectorE,
    check_channel_si_bounds,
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


@njit(fastmath=False)
def _numba_e0_plant_step(
    u_cmd_blk,        # (B, K)
    u_hist,           # (B, L_hist)
    s_spk,            # (B, 3)
    A_d_b,            # (B, 3, 3)
    B_d_b,            # (B, 3)
    C_i_b,            # (B, 3)
    D_i_b,            # (B,)
    vmax_hw_b,        # (B,)
    act_gain_scale,   # (B,)
    x_ref_prim_blk,   # (R, K)
    d_mon_prim_blk,   # (E, K)
    F_ref_true,       # (R, B, L_f)
    G_mon_true,       # (E, B, L_g)
    ref_valid_mask,   # (R,)
    mon_valid_mask,   # (E,)
):
    """Exact sample-accurate closed-loop plant propagation with heterogeneous per-channel dynamics."""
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
        for r in range(R):
            if ref_valid_mask[r] > 0.5:
                acc = x_ref_prim_blk[r, j]
                for b in range(B):
                    for k in range(1, L_f):
                        acc += F_ref_true[r, b, k] * u_hist[b, L_hist - k]
                x_ref_meas[r, j] = acc
            else:
                x_ref_meas[r, j] = 0.0

        for b in range(B):
            vc = u_cmd_blk[b, j]
            vhw = vmax_hw_b[b]
            if vc > vhw:
                vc = vhw
            elif vc < -vhw:
                vc = -vhw
            va = vc * act_gain_scale[b]
            u_app[b, j] = va

            s0, s1, s2 = s_spk[b, 0], s_spk[b, 1], s_spk[b, 2]
            i_val = C_i_b[b, 0] * s0 + C_i_b[b, 1] * s1 + C_i_b[b, 2] * s2 + D_i_b[b] * va
            i_out[b, j] = i_val
            x_out[b, j] = s1
            p_out[b, j] = va * i_val

            s_spk[b, 0] = A_d_b[b, 0, 0] * s0 + A_d_b[b, 0, 1] * s1 + A_d_b[b, 0, 2] * s2 + B_d_b[b, 0] * va
            s_spk[b, 1] = A_d_b[b, 1, 0] * s0 + A_d_b[b, 1, 1] * s1 + A_d_b[b, 1, 2] * s2 + B_d_b[b, 1] * va
            s_spk[b, 2] = A_d_b[b, 2, 0] * s0 + A_d_b[b, 2, 1] * s1 + A_d_b[b, 2, 2] * s2 + B_d_b[b, 2] * va

            for idx in range(L_hist - 1):
                u_hist[b, idx] = u_hist[b, idx + 1]
            u_hist[b, L_hist - 1] = va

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


class FieldStreamingPlantE:
    """
    Heterogeneous closed-loop streaming plant (`BUG-049`, `BUG-050`, `BUG-054`).
    Supports per-channel `ChannelActuatorSpec` dynamics and preserves `d_eval_orig_A`
    for passive-vs-active separation. Implements the exact duck-typed streaming protocol
    consumed by `scheduler_e.py` / `scheduler_d1.py`.
    """

    def __init__(
        self,
        x_ref_prim: np.ndarray,
        d_mon_prim: np.ndarray,
        d_eval_off_B: np.ndarray,
        g_mon_rir: np.ndarray,
        g_eval_rir: np.ndarray,
        f_ref_rir: np.ndarray,
        channel_specs: Sequence[ChannelActuatorSpec],
        d_eval_orig_A: np.ndarray | None = None,
        fs_hz: int = 4000,
        eval_start_sample: int = 0,
        feedback_gain_scale: float = 1.0,
        actuator_gain_drift: np.ndarray | None = None,
        ref_dropout_channels: tuple[int, ...] = (),
        timing_jitter_samples: int = 0,
    ):
        self._x_ref_prim = np.ascontiguousarray(x_ref_prim, dtype=np.float64)
        self._d_mon_prim = np.ascontiguousarray(d_mon_prim, dtype=np.float64)
        self._d_eval_off = np.ascontiguousarray(d_eval_off_B, dtype=np.float64)
        self._d_eval_orig_A = (
            None if d_eval_orig_A is None else np.ascontiguousarray(d_eval_orig_A, dtype=np.float64)
        )
        self._g_mon_true = np.ascontiguousarray(g_mon_rir, dtype=np.float64)
        self._g_eval_true = np.ascontiguousarray(g_eval_rir, dtype=np.float64)
        self._f_ref_true = np.ascontiguousarray(f_ref_rir, dtype=np.float64) * float(feedback_gain_scale)
        self._f_ref_true[:, :, 0] = 0.0

        if timing_jitter_samples > 0:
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
        self.channel_specs = tuple(channel_specs)
        if len(self.channel_specs) != self.B:
            raise ValueError(f"Expected {self.B} channel_specs, got {len(self.channel_specs)}")

        self._A_d_b = np.stack([s.discrete_ss.A for s in self.channel_specs], axis=0)
        self._B_d_b = np.stack([s.discrete_ss.B for s in self.channel_specs], axis=0)
        self._C_i_b = np.stack([s.discrete_ss.C_i for s in self.channel_specs], axis=0)
        self._D_i_b = np.array([float(s.discrete_ss.D_i) for s in self.channel_specs], dtype=np.float64)
        self._vmax_hw_b = np.array([s.effective_vmax_v * 1.02 for s in self.channel_specs], dtype=np.float64)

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
        if k_samples != 1:
            raise ValueError("Exact causal closed-loop peek is strictly 1-sample")
        idx = self._cursor
        u_rev = self._u_hist[:, self._L_hist - 1 : self._L_hist - self.L_f : -1]
        fb = np.einsum("rbk,bk->r", self._f_ref_true[:, :, 1:], u_rev)
        return (self._x_ref_prim[:, idx] + fb) * self._ref_valid

    def step(self, u_cmd_blk: np.ndarray) -> MeasuredFrameD1:
        u_c = np.ascontiguousarray(u_cmd_blk, dtype=np.float64)
        if u_c.ndim == 1:
            u_c = u_c[:, None]
        B, K = u_c.shape
        if B != self.B or self._cursor + K > self.N_total:
            raise ValueError(f"Invalid step shape {(B, K)} at cursor={self._cursor}/{self.N_total}")
        s0 = self._cursor
        s1 = s0 + K
        u_app, i_o, x_o, p_o, x_m, y_m = _numba_e0_plant_step(
            u_c, self._u_hist, self._s_spk,
            self._A_d_b, self._B_d_b, self._C_i_b, self._D_i_b,
            self._vmax_hw_b, self._act_gain,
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
            d_eval_orig_A=(None if self._d_eval_orig_A is None else self._d_eval_orig_A[:, :n_run].copy()),
        )


class MultibandControllerE:
    """
    Realizable causal controller supporting heterogeneous `ChannelActuatorSpec` arrays,
    commissioned `ControllerPublicModel` (incl. `G_hat_ctrl` and `rmt_O_filter`), and
    per-channel `HeterogeneousActuatorProjectorE`.
    """

    def __init__(
        self,
        public_model: ControllerPublicModel,
        channel_specs: Sequence[ChannelActuatorSpec],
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
        self.channel_specs = tuple(channel_specs)

        self.W_ff = np.ascontiguousarray(W_ff, dtype=self.dtype)
        self.B, self.R, self.L_w = self.W_ff.shape
        if len(self.channel_specs) != self.B:
            raise ValueError(f"W_ff channels {self.B} != len(channel_specs) {len(self.channel_specs)}")
        self.W_ff_mid = None if W_ff_mid is None else np.ascontiguousarray(W_ff_mid, dtype=self.dtype)
        self.W_fb = None if W_fb_imc is None else np.ascontiguousarray(W_fb_imc, dtype=self.dtype)

        self.F_hat = np.ascontiguousarray(public_model.F_hat_ref, dtype=self.dtype)
        self.F_hat[:, :, 0] = 0.0
        self.G_hat_mon = np.ascontiguousarray(public_model.G_hat_mon, dtype=self.dtype)
        self.G_hat_ctrl = np.ascontiguousarray(public_model.G_hat_ctrl, dtype=self.dtype)
        self.E = self.G_hat_mon.shape[0]
        self.L_f = self.F_hat.shape[2]
        self.L_g = self.G_hat_mon.shape[2]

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

        self.si_projector = HeterogeneousActuatorProjectorE(
            channel_specs=self.channel_specs,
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
        xr = np.asarray(x_ref_now, dtype=self.dtype)
        fb_est = np.einsum("rbk,bk->r", self.F_hat[:, :, 1:], self._u_app_hist[:, : self.L_f - 1])
        x_neut = xr - fb_est
        if valid_ref_flags is not None:
            x_neut = np.where(valid_ref_flags, x_neut, 0.0).astype(self.dtype)

        self._x_clean_hist[:, 1:] = self._x_clean_hist[:, :-1]
        self._x_clean_hist[:, 0] = x_neut

        u_cmd = self.W_ff.reshape(self.B, self.R * self.L_w) @ self._x_clean_hist.ravel()
        u_cmd = u_cmd.astype(np.float64)
        if self.mode == "parallel_multiband" and self.W_ff_mid is not None:
            u_mid = self.W_ff_mid.reshape(self.B, self.R * self.L_w) @ self._x_clean_hist.ravel()
            u_cmd = u_cmd + u_mid.astype(np.float64)

        if self.mode == "hybrid_ff_fb" and self.W_fb is not None:
            u_fb = self.W_fb.reshape(self.B, -1) @ self._d_mon_hat_hist.ravel()
            u_cmd = u_cmd + u_fb.astype(np.float64)

        return self.si_projector.project_block(u_cmd[:, None])[:, 0]

    def observe_applied_frame(self, frame: MeasuredFrameD1) -> None:
        K = frame.sample_count
        for j in range(K):
            u_a = frame.u_applied_prev[:, j].astype(self.dtype)
            self._u_app_hist[:, 1:] = self._u_app_hist[:, :-1]
            self._u_app_hist[:, 0] = u_a

            if self.W_fb is not None:
                g_u = np.einsum("ebk,bk->e", self.G_hat_mon, self._u_app_hist[:, : self.L_g])
                d_hat = frame.y_mon_meas[:, j].astype(self.dtype) - g_u
                self._d_mon_hat_hist[:, 1:] = self._d_mon_hat_hist[:, :-1]
                self._d_mon_hat_hist[:, 0] = d_hat

    def swap_weights_atomic(self, W_ff_new: np.ndarray) -> None:
        self.W_ff = np.ascontiguousarray(W_ff_new, dtype=self.dtype)

    def state_bytes(self) -> int:
        arrs = [
            self.W_ff, self.F_hat, self.G_hat_mon, self.G_hat_ctrl,
            self._x_clean_hist, self._u_app_hist, self._d_mon_hat_hist,
        ]
        if self.W_ff_mid is not None:
            arrs.append(self.W_ff_mid)
        if self.W_fb is not None:
            arrs.append(self.W_fb)
        return int(sum(a.nbytes for a in arrs))


def run_closed_loop_episode_e(
    plant: FieldStreamingPlantE,
    controller: MultibandControllerE,
    evaluator: EvaluatorD1,
) -> dict[str, Any]:
    """Execute closed-loop episode with heterogeneous SI bounds and A->B vs B->C separation."""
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
    p_orig_A = None if priv.d_eval_orig_A is None else priv.d_eval_orig_A[:, s0:s1]
    met = evaluate_multiband_active_metrics(
        p_off_B=priv.d_eval_off[:, s0:s1],
        p_on_C=priv.p_eval_on[:, s0:s1],
        eval_coords=evaluator._eval_coords,
        room_dims=evaluator._room_dims,
        fs_hz=float(priv.fs_hz),
        q_weights=evaluator._q_weights,
        p_orig_A=p_orig_A,
    )
    met["passive_vs_active_separation_enforced"] = bool(p_orig_A is not None)
    si_audit = check_channel_si_bounds(
        priv.u_applied, priv.x_cone_m, priv.p_elec_w, plant.channel_specs, eval_start_sample=s0,
    )
    return {
        "mode": controller.mode,
        "dtype": str(controller.dtype),
        "metrics": met,
        "u_peak_v": si_audit["u_peak_v"],
        "x_peak_mm": si_audit["x_peak_mm"],
        "p_avg_max_w": si_audit["p_avg_max_w"],
        "within_si_bounds": si_audit["within_si_bounds"],
        "si_feasibility_status": si_audit["si_feasibility_status"],
        "si_per_channel": si_audit["per_channel"],
        "ff_mimo_gm_db": controller.ff_stability["mimo_gain_margin_db"],
        "fb_mimo_gm_db": None if controller.fb_stability is None else controller.fb_stability["mimo_gain_margin_db"],
        "qp_projected_pct": controller.si_projector.summary()["projected_sample_pct"],
        "illegal_truth_accesses": evaluator.illegal_access_count,
        "private_state": priv,
    }


def design_controllers_e(
    x_ref_train: np.ndarray,
    d_ctrl_hat_train: np.ndarray,
    d_mon_meas_train: np.ndarray,
    pub: ControllerPublicModel,
    channel_specs: Sequence[ChannelActuatorSpec],
    fs_hz: int = 4000,
    L_w: int = 64,
    L_fb: int = 32,
    enforce_convergence: bool = True,
    max_iter: int = 1000,
) -> dict[str, Any]:
    """
    Design causal closed-loop controllers strictly from commissioned `pub.G_hat_ctrl`,
    `pub.G_hat_mon`, and RMT-reconstructed `d_ctrl_hat_train` (`BUG-053`), enforcing
    `BUG-051` convergence (`<= 1e-5`).
    """
    g_ctrl_hat = pub.G_hat_ctrl
    fit_full = fit_causal_field_fir_d1(
        x_ref_train, d_ctrl_hat_train, g_ctrl_hat,
        fs_hz=fs_hz, L_w=L_w, reg_rel=1e-3, smooth_rel=1e-4,
        objective_mode="balanced_multiband", solver_method="precond_cg",
        tol=1e-6, max_iter=max_iter, enforce_convergence=enforce_convergence,
    )
    fit_low = fit_causal_field_fir_d1(
        x_ref_train, d_ctrl_hat_train, g_ctrl_hat,
        fs_hz=fs_hz, L_w=L_w, reg_rel=1.5e-3, smooth_rel=2e-4,
        objective_mode="balanced_multiband",
        band_weights={"30-80": 0.48, "80-250": 0.48, "250-500": 0.02, "500-1000": 0.02},
        solver_method="precond_cg", tol=1e-6, max_iter=max_iter, enforce_convergence=enforce_convergence,
    )
    u_low_tr = linear_mimo_apply(x_ref_train, fit_low["W_fir"])
    d_rem_tr = d_ctrl_hat_train + linear_mimo_apply(u_low_tr, g_ctrl_hat)
    fit_mid = fit_causal_field_fir_d1(
        x_ref_train, d_rem_tr, g_ctrl_hat,
        fs_hz=fs_hz, L_w=L_w, reg_rel=1.5e-3, smooth_rel=1e-4,
        objective_mode="balanced_multiband",
        band_weights={"30-80": 0.02, "80-250": 0.08, "250-500": 0.45, "500-1000": 0.45},
        solver_method="precond_cg", tol=1e-6, max_iter=max_iter, enforce_convergence=enforce_convergence,
    )

    u_ff_tr = linear_mimo_apply(x_ref_train, fit_full["W_fir"])
    e_ctrl_after_ff = d_ctrl_hat_train + linear_mimo_apply(u_ff_tr, g_ctrl_hat)
    d_mon_del = np.zeros_like(d_mon_meas_train)
    d_mon_del[:, 1:] = d_mon_meas_train[:, :-1]
    fit_fb = fit_causal_field_fir_d1(
        d_mon_del, e_ctrl_after_ff, g_ctrl_hat,
        fs_hz=fs_hz, L_w=L_fb, reg_rel=2e-2, smooth_rel=2e-3,
        objective_mode="balanced_multiband",
        band_weights={"30-80": 0.45, "80-250": 0.50, "250-500": 0.04, "500-1000": 0.01},
        solver_method="precond_cg", tol=1e-6, max_iter=max_iter, enforce_convergence=enforce_convergence,
    )
    W_fb = 0.35 * fit_fb["W_fir"]

    return {
        "fullband_balanced": MultibandControllerE(
            pub, channel_specs, W_ff=fit_full["W_fir"], mode="fullband_balanced", fs_hz=fs_hz,
        ),
        "parallel_multiband": MultibandControllerE(
            pub, channel_specs, W_ff=fit_low["W_fir"], W_ff_mid=fit_mid["W_fir"],
            mode="parallel_multiband", fs_hz=fs_hz,
        ),
        "hybrid_ff_fb": MultibandControllerE(
            pub, channel_specs, W_ff=fit_full["W_fir"], W_fb_imc=W_fb,
            mode="hybrid_ff_fb", fs_hz=fs_hz,
        ),
        "solver_audits": {
            "fullband_balanced": fit_full["solver_info"],
            "parallel_low": fit_low["solver_info"],
            "parallel_mid": fit_mid["solver_info"],
            "hybrid_fb": fit_fb["solver_info"],
        },
    }
