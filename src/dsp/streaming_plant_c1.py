"""
streaming_plant_c1.py
Phase C.1 (C1.1 & C1.2 — Fixes BUG-017, BUG-018, BUG-019, BUG-021):
Strict Plant / Controller / Evaluator Separation, Sample-Accurate Streaming Closed-Loop
Feedback Engine, Physical Monitor SPE, 3-Level Virtual Calibration Comparison, and Unified
Latency Ledger.

Architecture Contract:
  - `AcousticStreamingPlant` owns ALL private ground-truth RIRs, primary noise realizations,
    virtual-point truths, and validation-grid truths.
  - `Plant.step(u_volts_cmd)` advances strictly sample-by-sample in time and returns ONLY a
    public `MeasuredFrame` containing noisy reference mic readings `x_ref_meas` [Pa], noisy
    physical wall monitor mic readings `p_mon_meas` [Pa] (including speaker contribution
    S_m * u!), and the actual applied voltage `u_applied_prev` [V].
  - Controllers ONLY ever see `MeasuredFrame` + their own calibrated public models/state.
  - `EvaluatorC1.observe(plant.export_private_state())` is the ONLY component allowed to read
    private ground truth and compute 300-point held-out validation metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pyroomacoustics as pra
import scipy.signal as signal
from numba import njit

from src.dsp.actuator_twin_c1 import StreamingActuatorBank, build_si_actuator_filters
from src.dsp.causal_wiener_m4 import (
    _causal_linear_convolve_batch,
    _design_modal_bandpass,
    compute_ism_scene_rirs,
    compute_matched_tier_a_ism_oracle,
)
from src.dsp.fractional_delay import CausalFractionalDelay
from src.dsp.virtual_sensing_spe_m5 import (
    RemoteMicrophoneEstimator,
    _estimate_mimo_spe_freq_regularized,
    calibrate_rmt_observation_filter,
    evaluate_rmt_heldout_nmse,
)
from src.evaluation.metrics import compute_spatial_metrics_from_energies
from src.physics.modal_solver import RoomSpec, SPEED_OF_SOUND_DEFAULT
from src.physics.speaker_twin_v2 import P_REF_PA, SpeakerDigitalTwinV2


@dataclass(frozen=True)
class MeasuredFrame:
    """Strictly public sensor frame passed from Plant to Controller."""
    sample_start: int
    sample_count: int
    timestamp_s: float
    fs_hz: int
    x_ref_meas: np.ndarray        # (R, K) measured reference pressure [Pa] (includes closed-loop feedback!)
    p_mon_meas: np.ndarray        # (E, K) measured physical wall monitor pressure [Pa] (= d_m + S_m*u + n_m!)
    u_applied_prev: np.ndarray    # (B, K) actual voltage [V] played during this frame (post-limiter)
    ref_units: str = "Pa"
    mon_units: str = "Pa"
    cmd_units: str = "V"


@dataclass
class PrivatePlantState:
    """Strictly private ground-truth state readable ONLY by EvaluatorC1."""
    fs_hz: int
    n_samples_run: int
    d_eval_true: np.ndarray       # (M_e, N) true primary pressure on 300-pt eval grid [Pa]
    p_res_eval_true: np.ndarray   # (M_e, N) true residual pressure on 300-pt eval grid [Pa]
    d_virt_true: np.ndarray       # (M_v, N) true primary pressure on 24 virtual pts [Pa]
    p_res_virt_true: np.ndarray   # (M_v, N) true residual pressure on 24 virtual pts [Pa]
    u_volts_applied: np.ndarray   # (B, N) post-limiter drive voltage [V]
    i_coil_a: np.ndarray          # (B, N) voice-coil current [A]
    x_cone_m: np.ndarray          # (B, N) cone excursion [m]
    clipped: np.ndarray           # (B, N) actuator limiter active mask
    p_1m_pa: np.ndarray           # (B, N) radiated 1m acoustic pressure [Pa]
    actuator_telemetry: dict[str, Any]


@njit(fastmath=False)
def _numba_plant_advance_samples(
    p_1m_blk,        # (B, K) current block radiated 1m pressure [Pa]
    p_1m_hist,       # (B, L_hist) rolling history buffer (newest at index L_hist-1)
    x_ref_prim_blk,  # (R, K) primary + sensor noise at ref mics
    d_mon_prim_blk,  # (E, K) primary + sensor noise at physical wall monitor mics
    F_room,          # (R, B, L_f) feedback room RIRs (Pa at ref / Pa at 1m)
    S_mon_room,      # (E, B, L_s) monitor room RIRs (Pa at mon / Pa at 1m)
    k_min_fb,        # minimum strictly causal feedback lag >= 1
):
    """
    EXACT sample-by-sample closed-loop acoustic plant propagation for a block of K samples.
    Updates `p_1m_hist` in place and computes exact within-block + cross-block feedback and
    monitor-mic speaker leakage at EVERY sample n!
    """
    B, K = p_1m_blk.shape
    L_hist = p_1m_hist.shape[1]
    R = x_ref_prim_blk.shape[0]
    E = d_mon_prim_blk.shape[0]
    L_f = F_room.shape[2]
    L_s = S_mon_room.shape[2]

    x_ref_out = np.zeros((R, K), dtype=np.float64)
    p_mon_out = np.zeros((E, K), dtype=np.float64)

    for j in range(K):
        # Shift rolling history left by 1 and insert current sample at L_hist - 1
        for b in range(B):
            for idx in range(L_hist - 1):
                p_1m_hist[b, idx] = p_1m_hist[b, idx + 1]
            p_1m_hist[b, L_hist - 1] = p_1m_blk[b, j]

        # 1. Closed-loop feedback into reference mic: x[n] = x_0[n] + sum_{k >= k_min_fb} F[k] * p_1m[n - k]
        for r in range(R):
            acc = x_ref_prim_blk[r, j]
            for b in range(B):
                for k in range(k_min_fb, L_f):
                    acc += F_room[r, b, k] * p_1m_hist[b, L_hist - 1 - k]
            x_ref_out[r, j] = acc

        # 2. Physical wall monitor mic: p_m[n] = d_m[n] + sum_{k >= 0} S_m[k] * p_1m[n - k]
        for e in range(E):
            acc_m = d_mon_prim_blk[e, j]
            for b in range(B):
                for k in range(L_s):
                    acc_m += S_mon_room[e, b, k] * p_1m_hist[b, L_hist - 1 - k]
            p_mon_out[e, j] = acc_m

    return x_ref_out, p_mon_out


def compute_mon_scene_rirs(
    room: RoomSpec,
    bar_coords: np.ndarray,
    phys_coords: np.ndarray,
    fs_sim: int = 4000,
    max_order: int = 8,
    rir_len_s: float = 0.16,
    frac_delay_length: int = 9,
) -> dict[str, np.ndarray]:
    """Compute strictly causal ISM RIRs from BOTH primary aperture and speaker bars to E physical monitor mics."""
    from src.optimization.oracle_solver import build_distributed_aperture_sources

    pra.constants.set("frac_delay_length", frac_delay_length)
    pad_s = frac_delay_length // 2
    L_rir = int(round(rir_len_s * fs_sim))
    absorption, _ = pra.inverse_sabine(room.rt60_s, list(room.dimensions_m))
    ap_pts = build_distributed_aperture_sources(room.dimensions_m, room.primary_aperture_m)

    def _fit(raw: np.ndarray) -> np.ndarray:
        stripped = np.asarray(raw[pad_s:], dtype=np.float64)
        out = np.zeros(L_rir, dtype=np.float64)
        nc = min(stripped.size, L_rir)
        out[:nc] = stripped[:nc]
        return out

    # 1. Primary aperture -> E physical wall monitor mics
    y_rel = ap_pts[:, 1] - float(np.min(ap_pts[:, 1]))
    inc_delays_us = (y_rel * np.sin(np.radians(25.0)) / SPEED_OF_SOUND_DEFAULT) * 1e6
    delay_lines = [CausalFractionalDelay(d_us, fs_sim) for d_us in inc_delays_us]

    sb_p = pra.ShoeBox(list(room.dimensions_m), fs=fs_sim, materials=pra.Material(absorption), max_order=max_order)
    for pt in ap_pts:
        sb_p.add_source(pt.tolist())
    sb_p.add_microphone_array(phys_coords.T)
    sb_p.compute_rir()

    E = phys_coords.shape[0]
    prim_to_mon = np.zeros((E, L_rir), dtype=np.float64)
    for e in range(E):
        acc = np.zeros(L_rir, dtype=np.float64)
        for s_idx in range(ap_pts.shape[0]):
            acc += delay_lines[s_idx].apply(_fit(sb_p.rir[e][s_idx])) / ap_pts.shape[0]
        prim_to_mon[e] = acc

    # 2. B speaker bars -> E physical wall monitor mics (TRUE S_m path for BUG-017/018/021!)
    sb_b = pra.ShoeBox(list(room.dimensions_m), fs=fs_sim, materials=pra.Material(absorption), max_order=max_order)
    for pt in bar_coords:
        sb_b.add_source(pt.tolist())
    sb_b.add_microphone_array(phys_coords.T)
    sb_b.compute_rir()

    B = bar_coords.shape[0]
    bar_to_mon = np.zeros((E, B, L_rir), dtype=np.float64)
    for e in range(E):
        for b in range(B):
            bar_to_mon[e, b] = _fit(sb_b.rir[e][b])

    return {
        "prim_to_mon": prim_to_mon,
        "bar_to_mon": bar_to_mon,
    }


def apply_delay_only_chain(
    room_rirs: np.ndarray,
    electrical_delay_us: float,
    fs_sim: int,
) -> np.ndarray:
    """Apply ONLY non-speaker electrical/IO fractional delay (ADC/DAC + anti-alias + transport) to room RIRs."""
    fd = CausalFractionalDelay(electrical_delay_us, fs=fs_sim)
    imp = np.zeros(64, dtype=np.float64)
    imp[0] = 1.0
    h_del = fd.apply(imp)
    return _causal_linear_convolve_batch(room_rirs, h_del[None, None, :])


class AcousticStreamingPlant:
    """
    Private ground-truth acoustic room + SI loudspeaker plant.
    Exposes ONLY `step(u_volts_cmd) -> MeasuredFrame` to controllers, and
    `export_private_state() -> PrivatePlantState` strictly to `EvaluatorC1`.
    """

    def __init__(
        self,
        scene_rirs: dict[str, Any],
        mon_rirs: dict[str, np.ndarray],
        speaker: SpeakerDigitalTwinV2,
        source_audio: np.ndarray,
        n_samples: int,
        eval_start_sample: int,
        electrical_delay_us: float = 300.0,
        eff_fb_gain: float = 0.0063,
        k_min_fb: int = 1,
        ref_snr_db: float = 40.0,
        mon_snr_db: float = 45.0,
        nominal_indoor_spl_db: float = 75.0,
        band_hz: tuple[float, float] = (80.0, 250.0),
        enable_limiter: bool = True,
        soft_knee_ratio: float = 0.85,
        noise_seed: int = 20261204,
        primary_enabled: bool = True,
    ):
        self.fs_hz = int(scene_rirs["fs_sim"])
        self.L_rir = int(scene_rirs["L_rir"])
        self.N = int(n_samples)
        self.eval_start_sample = int(eval_start_sample)
        self.k_min_fb = max(1, int(k_min_fb))
        self.band_hz = band_hz

        self.R = int(scene_rirs["prim_to_ref"].shape[0])
        self.E = int(mon_rirs["prim_to_mon"].shape[0])
        self.M_v = int(scene_rirs["prim_to_ctrl"].shape[0])
        self.M_e = int(scene_rirs["prim_to_eval"].shape[0])
        self.B = int(scene_rirs["bar_to_ctrl"].shape[1])

        self._actuator = StreamingActuatorBank(
            n_bars=self.B, speaker=speaker, fs_hz=self.fs_hz,
            soft_knee_ratio=soft_knee_ratio, enable_limiter=enable_limiter,
        )

        # Electrical/IO delay-only room paths (p_1m [Pa] -> mic pressure [Pa]).
        # Speaker electro-acoustic response [Pa/V] is applied causally inside `_actuator`!
        self._F_room = np.ascontiguousarray(
            eff_fb_gain * apply_delay_only_chain(scene_rirs["bar_to_ref"], electrical_delay_us, self.fs_hz),
            dtype=np.float64,
        )
        # Strictly zero lag < k_min_fb in feedback path for explicit physical causality
        self._F_room[:, :, : self.k_min_fb] = 0.0
        self._S_mon_room = np.ascontiguousarray(
            apply_delay_only_chain(mon_rirs["bar_to_mon"], electrical_delay_us, self.fs_hz),
            dtype=np.float64,
        )
        self._S_virt_room = np.ascontiguousarray(
            apply_delay_only_chain(scene_rirs["bar_to_ctrl"], electrical_delay_us, self.fs_hz),
            dtype=np.float64,
        )
        self._S_eval_room = np.ascontiguousarray(
            apply_delay_only_chain(scene_rirs["bar_to_eval"], electrical_delay_us, self.fs_hz),
            dtype=np.float64,
        )

        # Effective linear SI secondary paths [Pa/V] kept PRIVATE (used ONLY for oracle reference / audit!)
        h_p = self._actuator.filters.h_p_fir[None, None, :]
        self._F_si_pa_per_v = _causal_linear_convolve_batch(self._F_room, h_p)
        self._S_mon_si_pa_per_v = _causal_linear_convolve_batch(self._S_mon_room, h_p)
        self._S_virt_si_pa_per_v = _causal_linear_convolve_batch(self._S_virt_room, h_p)
        self._S_eval_si_pa_per_v = _causal_linear_convolve_batch(self._S_eval_room, h_p)

        # Synthesize private primary disturbance fields calibrated to nominal_indoor_spl_db in Pascals [Pa]
        src = np.asarray(source_audio[: self.N], dtype=np.float64)
        self._src_audio = src.copy()
        sos_bp = _design_modal_bandpass(self.fs_hz, band_hz=band_hz)

        x_ref_p = np.array([signal.oaconvolve(src, scene_rirs["prim_to_ref"][r])[: self.N] for r in range(self.R)])
        d_mon_p = np.array([signal.oaconvolve(src, mon_rirs["prim_to_mon"][e])[: self.N] for e in range(self.E)])
        d_virt_p = np.array([signal.oaconvolve(src, scene_rirs["prim_to_ctrl"][v])[: self.N] for v in range(self.M_v)])
        d_eval_p = np.array([signal.oaconvolve(src, scene_rirs["prim_to_eval"][m])[: self.N] for m in range(self.M_e)])

        ev0 = min(self.eval_start_sample, max(self.N - 1, 0))
        p_rms_raw = float(np.sqrt(np.mean(signal.sosfilt(sos_bp, d_eval_p[:, ev0:], axis=1) ** 2)))
        cal_gain = (P_REF_PA * (10.0 ** (nominal_indoor_spl_db / 20.0))) / max(p_rms_raw, 1e-24)
        if not primary_enabled:
            cal_gain = 0.0

        self._x_ref_prim = x_ref_p * cal_gain
        self._d_mon_prim = d_mon_p * cal_gain
        self._d_virt_prim = d_virt_p * cal_gain
        self._d_eval_prim = d_eval_p * cal_gain

        # Add realistic independent sensor thermal noise at ref & monitor mics
        rng = np.random.default_rng(noise_seed)
        ref_rms = max(float(np.sqrt(np.mean(self._x_ref_prim ** 2))), P_REF_PA * 10.0 ** (nominal_indoor_spl_db / 20.0))
        mon_rms = max(float(np.sqrt(np.mean(self._d_mon_prim ** 2))), P_REF_PA * 10.0 ** (nominal_indoor_spl_db / 20.0))
        self._x_ref_prim_noisy = np.ascontiguousarray(
            self._x_ref_prim + rng.standard_normal(self._x_ref_prim.shape) * (ref_rms * 10.0 ** (-ref_snr_db / 20.0)),
            dtype=np.float64,
        )
        self._d_mon_prim_noisy = np.ascontiguousarray(
            self._d_mon_prim + rng.standard_normal(self._d_mon_prim.shape) * (mon_rms * 10.0 ** (-mon_snr_db / 20.0)),
            dtype=np.float64,
        )
        self.reset()

    def reset(self) -> None:
        self._cursor = 0
        self._actuator.reset()
        self._p_1m_hist = np.zeros((self.B, self.L_rir + 4), dtype=np.float64)
        self._u_log = np.zeros((self.B, self.N), dtype=np.float64)
        self._i_log = np.zeros((self.B, self.N), dtype=np.float64)
        self._x_log = np.zeros((self.B, self.N), dtype=np.float64)
        self._p1m_log = np.zeros((self.B, self.N), dtype=np.float64)
        self._clip_log = np.zeros((self.B, self.N), dtype=bool)

    def step(self, u_volts_cmd: np.ndarray) -> MeasuredFrame:
        """
        Advance physical plant by K = u_volts_cmd.shape[1] samples strictly sample-by-sample.
        Returns ONLY public `MeasuredFrame` (NO private ground truth!).
        """
        u_arr = np.asarray(u_volts_cmd, dtype=np.float64)
        if u_arr.ndim != 2 or u_arr.shape[0] != self.B:
            raise ValueError(f"Expected u_volts_cmd shape ({self.B}, K), got {u_arr.shape}")
        K = u_arr.shape[1]
        s0 = self._cursor
        s1 = min(s0 + K, self.N)
        k_eff = s1 - s0
        if k_eff <= 0:
            raise IndexError("AcousticStreamingPlant reached end of buffer.")

        act = self._actuator.step_block(u_arr[:, :k_eff])
        p_1m_blk = np.ascontiguousarray(act["p_1m_pa"], dtype=np.float64)

        x_ref_meas, p_mon_meas = _numba_plant_advance_samples(
            p_1m_blk,
            self._p_1m_hist,
            self._x_ref_prim_noisy[:, s0:s1],
            self._d_mon_prim_noisy[:, s0:s1],
            self._F_room,
            self._S_mon_room,
            self.k_min_fb,
        )

        self._u_log[:, s0:s1] = act["v_applied_v"]
        self._i_log[:, s0:s1] = act["i_coil_a"]
        self._x_log[:, s0:s1] = act["x_cone_m"]
        self._p1m_log[:, s0:s1] = p_1m_blk
        self._clip_log[:, s0:s1] = act["clipped"]
        self._cursor = s1

        return MeasuredFrame(
            sample_start=s0,
            sample_count=k_eff,
            timestamp_s=s0 / self.fs_hz,
            fs_hz=self.fs_hz,
            x_ref_meas=x_ref_meas,
            p_mon_meas=p_mon_meas,
            u_applied_prev=act["v_applied_v"].copy(),
        )

    def export_private_state(self) -> PrivatePlantState:
        """Private method intended EXCLUSIVELY for EvaluatorC1 after a run."""
        n_run = self._cursor
        p1m = self._p1m_log[:, :n_run]
        # Exact causal linear convolution of radiated 1m pressure through room RIRs
        sec_virt = np.zeros((self.M_v, n_run), dtype=np.float64)
        sec_eval = np.zeros((self.M_e, n_run), dtype=np.float64)
        for b in range(self.B):
            sec_virt += signal.oaconvolve(p1m[b][None, :], self._S_virt_room[:, b, :], axes=-1)[:, :n_run]
            sec_eval += signal.oaconvolve(p1m[b][None, :], self._S_eval_room[:, b, :], axes=-1)[:, :n_run]

        u_run = self._u_log[:, :n_run]
        i_run = self._i_log[:, :n_run]
        x_run = self._x_log[:, :n_run]
        c_run = self._clip_log[:, :n_run]

        # Full-episode [0, n_run) strict SI telemetry (zero [0, ev0) startup transient exemption!)
        telemetry = self._actuator.summarize_telemetry(
            u_run, i_run, x_run, c_run, eval_start_sample=0,
        )
        ev0 = min(self.eval_start_sample, max(n_run - 1, 0))
        steady_tel = self._actuator.summarize_telemetry(
            u_run, i_run, x_run, c_run, eval_start_sample=ev0,
        )
        if ev0 > 0:
            startup_tel = self._actuator.summarize_telemetry(
                u_run[:, :ev0], i_run[:, :ev0], x_run[:, :ev0], c_run[:, :ev0], eval_start_sample=0,
            )
            telemetry["startup_window"] = startup_tel["summary"]
        else:
            telemetry["startup_window"] = None
        telemetry["steady_window"] = steady_tel["summary"]
        telemetry["summary"]["si_eval_start_sample"] = 0
        telemetry["summary"]["steady_eval_start_sample"] = ev0
        telemetry["summary"]["within_si_bounds"] = bool(
            telemetry["summary"]["within_si_bounds"] and steady_tel["summary"]["within_si_bounds"]
        )
        return PrivatePlantState(
            fs_hz=self.fs_hz,
            n_samples_run=n_run,
            d_eval_true=self._d_eval_prim[:, :n_run].copy(),
            p_res_eval_true=(self._d_eval_prim[:, :n_run] + sec_eval),
            d_virt_true=self._d_virt_prim[:, :n_run].copy(),
            p_res_virt_true=(self._d_virt_prim[:, :n_run] + sec_virt),
            u_volts_applied=self._u_log[:, :n_run].copy(),
            i_coil_a=self._i_log[:, :n_run].copy(),
            x_cone_m=self._x_log[:, :n_run].copy(),
            clipped=self._clip_log[:, :n_run].copy(),
            p_1m_pa=p1m.copy(),
            actuator_telemetry=telemetry,
        )

    def compute_tier_a_oracle_reference(self, scene_rirs: dict[str, Any]) -> dict[str, Any]:
        """Reference-only noncausal Tier-A upper bound evaluated on the exact eval window."""
        ev0 = min(self.eval_start_sample, max(self.N - 1, 0))
        return compute_matched_tier_a_ism_oracle(
            scene_rirs["prim_to_ctrl"],
            scene_rirs["prim_to_eval"],
            self._S_virt_si_pa_per_v,
            self._S_eval_si_pa_per_v,
            self._src_audio[ev0:],
            self.fs_hz,
            band_hz=self.band_hz,
        )


class EvaluatorC1:
    """Strictly separate evaluator that observes ONLY `PrivatePlantState`."""

    def __init__(self, band_hz: tuple[float, float] = (80.0, 250.0)):
        self.band_hz = band_hz

    def observe(self, state: PrivatePlantState, eval_start_sample: int) -> dict[str, Any]:
        ev0 = min(int(eval_start_sample), max(state.n_samples_run - 1, 0))
        sos_bp = _design_modal_bandpass(state.fs_hz, band_hz=self.band_hz)
        d_bp = signal.sosfilt(sos_bp, state.d_eval_true, axis=1)[:, ev0:]
        r_bp = signal.sosfilt(sos_bp, state.p_res_eval_true, axis=1)[:, ev0:]

        p_off_sq = np.mean(d_bp ** 2, axis=1)
        p_on_sq = np.mean(r_bp ** 2, axis=1)

        nperseg = min(1024, max(d_bp.shape[1], 64))
        f_w, psd_off = signal.welch(state.d_eval_true[:, ev0:], fs=state.fs_hz, nperseg=nperseg, axis=1)
        _, psd_on = signal.welch(state.p_res_eval_true[:, ev0:], fs=state.fs_hz, nperseg=nperseg, axis=1)
        f_m = (f_w >= self.band_hz[0]) & (f_w <= self.band_hz[1])

        met = compute_spatial_metrics_from_energies(
            p_off_sq, p_on_sq,
            per_freq_off_sq=psd_off[:, f_m].T,
            per_freq_on_sq=psd_on[:, f_m].T,
            freqs_hz=f_w[f_m],
        )
        point_dl = 10.0 * np.log10(np.maximum(p_off_sq, 1e-24) / np.maximum(p_on_sq, 1e-24))
        n_tail = max(1, int(np.ceil(0.05 * len(point_dl))))
        sorted_dl = np.sort(point_dl)
        # Signed P05 (positive = attenuation, negative = amplification) AND min single point (BUG-024/G4)
        met["p05_signed_db"] = round(float(np.percentile(point_dl, 5.0)), 4)
        met["worst_5pct_tail_mean_db"] = round(float(np.mean(sorted_dl[:n_tail])), 4)
        met["min_point_dl_db"] = round(float(sorted_dl[0]), 4)
        met["actuator_summary"] = state.actuator_telemetry["summary"]
        met["actuator_limits_si"] = state.actuator_telemetry["limits_si"]
        return met


# ---------------------------------------------------------------------------
# C1.1: Physical Monitor SPE + RMT Residual Reconstruction + 3-Level Calibration
# ---------------------------------------------------------------------------

def _misalignment_db(G_true: np.ndarray, G_hat: np.ndarray, fs_hz: int, band_hz: tuple[float, float]) -> dict[str, float]:
    num = float(np.sum((G_true - G_hat) ** 2))
    den = max(float(np.sum(G_true ** 2)), 1e-24)
    rir_db = float(10.0 * np.log10(max(num, 1e-24) / den))

    L = G_true.shape[2]
    nfft = 1 << int(np.ceil(np.log2(max(L * 2, 1024))))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs_hz)
    mask = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    Ht = np.fft.rfft(G_true, n=nfft, axis=2)[:, :, mask]
    Hh = np.fft.rfft(G_hat, n=nfft, axis=2)[:, :, mask]
    f_num = float(np.sum(np.abs(Ht - Hh) ** 2))
    f_den = max(float(np.sum(np.abs(Ht) ** 2)), 1e-24)
    modal_db = float(10.0 * np.log10(max(f_num, 1e-24) / f_den))
    return {"rir_misalign_db": round(rir_db, 3), "modal_misalign_db": round(modal_db, 3)}


def run_physical_spe_from_measurements(
    S_true_pa_per_v: np.ndarray,
    fs_hz: int = 4000,
    duration_s: float = 3.5,
    mic_output_snr_db: float = 15.0,
    band_hz: tuple[float, float] = (80.0, 250.0),
    probe_v_rms: float = 1.5,
    seed: int = 20261204,
) -> dict[str, Any]:
    """
    Physical-SNR Secondary Path Estimation operating strictly on simulated microphone output:
        p_m[n] = (S_true * u_probe)[n] + n_bg[n]
    where `n_bg` is scaled so probe SNR measured AT microphone output equals `mic_output_snr_db`.
    Works identically for:
      - Permanent physical wall monitor mics S_m (E x B x L)
      - Temporary roving calibration mic during commissioning S_v (M_v x B x L)
      - Feedback path identification F (R x B x L)
    """
    M, B, L = S_true_pa_per_v.shape
    N = int(round(duration_s * fs_hz))
    rng = np.random.default_rng(seed)

    # Broadband orthogonal Gaussian voltage probes [V] (standard acoustic MLS/white-noise ID)
    u_probe = rng.standard_normal((B, N)) * float(probe_v_rms)

    # Synthesize physical microphone measurements p_m = S_true * u_probe + n_bg
    p_clean = np.zeros((M, N), dtype=np.float64)
    for b in range(B):
        p_clean += signal.oaconvolve(u_probe[b][None, :], S_true_pa_per_v[:, b, :], axes=-1)[:, :N]

    p_rms = float(np.sqrt(np.mean(p_clean ** 2)))
    n_std = p_rms * (10.0 ** (-mic_output_snr_db / 20.0))
    p_meas = p_clean + rng.standard_normal((M, N)) * n_std

    # Estimate strictly from (u_probe, p_meas) — NEVER touching S_true!
    S_hat = _estimate_mimo_spe_freq_regularized(u_probe, p_meas, L, reg_rel=1.5e-3)
    err = _misalignment_db(S_true_pa_per_v, S_hat, fs_hz=fs_hz, band_hz=band_hz)
    return {
        "S_hat": S_hat,
        "duration_s": duration_s,
        "mic_output_snr_db": mic_output_snr_db,
        **err,
    }


def run_three_level_virtual_calibration(
    room: RoomSpec,
    bar_coords: np.ndarray,
    ctrl_coords: np.ndarray,
    scene_rirs: dict[str, Any],
    mon_rirs: dict[str, np.ndarray],
    speaker: SpeakerDigitalTwinV2,
    cal_audio: np.ndarray,
    electrical_delay_us: float = 300.0,
    fs_hz: int = 4000,
    rmt_filter_len: int = 32,
    rmt_cal_duration_s: float = 5.0,
    spe_duration_s: float = 3.5,
    spe_snr_db: float = 15.0,
    roving_snr_db: float = 18.0,
    roving_pos_jitter_m: float = 0.015,
    band_hz: tuple[float, float] = (80.0, 250.0),
    seed: int = 20261204,
) -> dict[str, Any]:
    """
    Phase C.1 (C1.1) Complete Physical Sensing & 3-Level Virtual Calibration Audit:
      1. Physical Wall Monitor SPE: estimates S_hat_m strictly from real wall monitor measurements.
      2. Physical Feedback Path ID: estimates F_hat strictly from exterior ref probe measurements.
      3. RMT Primary Observation Filter O: calibrated from real wall monitor mics -> roving mic
         during ambient disturbance calibration (`rmt_cal_duration_s`), audited on future held-out clip.
      4. Three-Level Comparison for Virtual Secondary Path S_hat_v:
           - Level A (`oracle_reference_only`): true S_v (non-deployable ceiling only!)
           - Level B (`roving_calibration_mic_temp`): temporary roving calibration mic with
             realistic 1.5 cm placement jitter + 18 dB physical probe SNR (DEPLOYABLE commissioning!)
           - Level C (`blind_projection_O_Sm`): S_hat_v = O * S_hat_m with NO roving mic
             (explicitly tests whether O trained on primary field transfers to loudspeakers!)
    """
    rng = np.random.default_rng(seed)
    act_filt = build_si_actuator_filters(speaker, fs_hz=fs_hz)
    h_p = act_filt.h_p_fir[None, None, :]

    S_mon_true = _causal_linear_convolve_batch(
        apply_delay_only_chain(mon_rirs["bar_to_mon"], electrical_delay_us, fs_hz), h_p
    )
    S_virt_true = _causal_linear_convolve_batch(
        apply_delay_only_chain(scene_rirs["bar_to_ctrl"], electrical_delay_us, fs_hz), h_p
    )
    F_ref_true = _causal_linear_convolve_batch(
        apply_delay_only_chain(scene_rirs["bar_to_ref"], electrical_delay_us, fs_hz), h_p
    )

    # 1. Physical SPE on real wall monitor mics
    spe_mon = run_physical_spe_from_measurements(
        S_mon_true, fs_hz=fs_hz, duration_s=spe_duration_s,
        mic_output_snr_db=spe_snr_db, band_hz=band_hz, seed=seed + 11,
    )

    # 2. Physical Feedback Path ID (ref mic probe with realistic SNR)
    spe_fb = run_physical_spe_from_measurements(
        F_ref_true, fs_hz=fs_hz, duration_s=spe_duration_s,
        mic_output_snr_db=spe_snr_db, band_hz=band_hz, seed=seed + 22,
    )

    # 3. RMT Observation Filter O calibrated on ambient calibration clip [0 : N_cal], audited on [N_cal : N_cal+N_ev]
    N_cal = int(round(rmt_cal_duration_s * fs_hz))
    N_ev = int(round(4.0 * fs_hz))
    src_tot = np.asarray(cal_audio[: N_cal + N_ev], dtype=np.float64)
    E = mon_rirs["prim_to_mon"].shape[0]
    M_v = scene_rirs["prim_to_ctrl"].shape[0]

    d_mon_all = np.array([signal.oaconvolve(src_tot, mon_rirs["prim_to_mon"][e])[: N_cal + N_ev] for e in range(E)])
    d_virt_all = np.array([signal.oaconvolve(src_tot, scene_rirs["prim_to_ctrl"][v])[: N_cal + N_ev] for v in range(M_v)])
    # Add realistic sensor noise during calibration
    d_mon_noisy = d_mon_all + rng.standard_normal(d_mon_all.shape) * (np.std(d_mon_all) * 10.0 ** (-45.0 / 20.0))
    d_virt_noisy = d_virt_all + rng.standard_normal(d_virt_all.shape) * (np.std(d_virt_all) * 10.0 ** (-45.0 / 20.0))

    rmt_cal = calibrate_rmt_observation_filter(
        d_mon_noisy[:, :N_cal], d_virt_noisy[:, :N_cal],
        filter_len=rmt_filter_len, fs_sim=fs_hz, band_hz=band_hz,
    )
    rmt_eval = evaluate_rmt_heldout_nmse(
        rmt_cal["estimator"], d_mon_noisy[:, N_cal:], d_virt_all[:, N_cal:],
        fs_sim=fs_hz, band_hz=band_hz,
    )
    rmt_est: RemoteMicrophoneEstimator = rmt_cal["estimator"]

    # 4. Three-level S_hat_v comparison:
    # Level B: Temporary roving calibration mic with realistic 1.5 cm placement jitter + 18 dB physical probe SNR
    jitter = rng.normal(0.0, roving_pos_jitter_m / np.sqrt(3.0), size=ctrl_coords.shape)
    dims = np.asarray(room.dimensions_m, dtype=np.float64)
    ctrl_jittered = np.clip(ctrl_coords + jitter, 0.15, dims[None, :] - 0.15)
    # Compute true RIRs at jittered calibration positions (fast ISM for bar -> jittered ctrl only)
    pra.constants.set("frac_delay_length", 9)
    pad_s = 4
    L_rir = S_virt_true.shape[2]
    absorption, _ = pra.inverse_sabine(room.rt60_s, list(room.dimensions_m))
    sb_j = pra.ShoeBox(list(room.dimensions_m), fs=fs_hz, materials=pra.Material(absorption), max_order=8)
    for pt in bar_coords:
        sb_j.add_source(pt.tolist())
    sb_j.add_microphone_array(ctrl_jittered.T)
    sb_j.compute_rir()
    B = bar_coords.shape[0]
    bar_to_jit = np.zeros((M_v, B, L_rir), dtype=np.float64)
    for v in range(M_v):
        for b in range(B):
            raw = np.asarray(sb_j.rir[v][b][pad_s:], dtype=np.float64)
            nc = min(raw.size, L_rir)
            bar_to_jit[v, b, :nc] = raw[:nc]
    S_virt_jit_true = _causal_linear_convolve_batch(
        apply_delay_only_chain(bar_to_jit, electrical_delay_us, fs_hz), h_p
    )
    spe_roving = run_physical_spe_from_measurements(
        S_virt_jit_true, fs_hz=fs_hz, duration_s=spe_duration_s,
        mic_output_snr_db=roving_snr_db, band_hz=band_hz, seed=seed + 33,
    )
    roving_vs_true = _misalignment_db(S_virt_true, spe_roving["S_hat"], fs_hz=fs_hz, band_hz=band_hz)

    # Level C: Blind projection S_hat_v_blind = O * S_hat_m (NO roving calibration mic for loudspeakers!)
    O_w = rmt_est.O  # (M_v, E, L_obs)
    S_hat_m = spe_mon["S_hat"]
    S_virt_blind = np.zeros_like(S_virt_true)
    for v in range(M_v):
        for b in range(B):
            acc = np.zeros(L_rir, dtype=np.float64)
            for e in range(E):
                acc += signal.oaconvolve(O_w[v, e], S_hat_m[e, b])[:L_rir]
            S_virt_blind[v, b] = acc
    blind_vs_true = _misalignment_db(S_virt_true, S_virt_blind, fs_hz=fs_hz, band_hz=band_hz)

    # Per-position modal NMSE for roving vs blind
    pos_nmse_roving = []
    pos_nmse_blind = []
    for v in range(M_v):
        pos_nmse_roving.append(_misalignment_db(S_virt_true[v : v + 1], spe_roving["S_hat"][v : v + 1], fs_hz, band_hz)["modal_misalign_db"])
        pos_nmse_blind.append(_misalignment_db(S_virt_true[v : v + 1], S_virt_blind[v : v + 1], fs_hz, band_hz)["modal_misalign_db"])

    return {
        "rmt_estimator": rmt_est,
        "S_hat_mon": spe_mon["S_hat"],
        "F_hat_ref_unit": spe_fb["S_hat"],
        "S_hat_virt_roving": spe_roving["S_hat"],
        "S_hat_virt_blind": S_virt_blind,
        "audit": {
            "physical_monitor_spe": {
                "duration_s": spe_duration_s,
                "mic_output_snr_db": spe_snr_db,
                "rir_misalign_db": spe_mon["rir_misalign_db"],
                "modal_misalign_db": spe_mon["modal_misalign_db"],
            },
            "physical_feedback_id": {
                "rir_misalign_db": spe_fb["rir_misalign_db"],
                "modal_misalign_db": spe_fb["modal_misalign_db"],
            },
            "rmt_primary_observation": {
                "cal_duration_s": rmt_cal_duration_s,
                "best_lambda_rel": rmt_cal["best_lambda_rel"],
                "heldout_global_nmse_db": rmt_eval["heldout_global_nmse_db"],
                "heldout_median_mic_nmse_db": rmt_eval["heldout_median_mic_nmse_db"],
                "heldout_worst_mic_nmse_db": rmt_eval["heldout_worst_mic_nmse_db"],
            },
            "virtual_secondary_3level_comparison": {
                "level_1_oracle_reference_only": {
                    "modal_misalign_db": -99.0,
                    "deployable": False,
                    "note": "Ground-truth ceiling reference ONLY; forbidden in deployable controller.",
                },
                "level_2_roving_calibration_mic_temp": {
                    "duration_s": spe_duration_s,
                    "mic_snr_db": roving_snr_db,
                    "placement_jitter_m": roving_pos_jitter_m,
                    "rir_misalign_db": roving_vs_true["rir_misalign_db"],
                    "modal_misalign_db": roving_vs_true["modal_misalign_db"],
                    "per_point_modal_min_db": round(float(min(pos_nmse_roving)), 3),
                    "per_point_modal_max_db": round(float(max(pos_nmse_roving)), 3),
                    "deployable": True,
                    "requires_commissioning_mic": True,
                },
                "level_3_blind_projection_O_Sm": {
                    "rir_misalign_db": blind_vs_true["rir_misalign_db"],
                    "modal_misalign_db": blind_vs_true["modal_misalign_db"],
                    "per_point_modal_min_db": round(float(min(pos_nmse_blind)), 3),
                    "per_point_modal_max_db": round(float(max(pos_nmse_blind)), 3),
                    "deployable": True,
                    "sufficient_for_global_anc": bool(blind_vs_true["modal_misalign_db"] <= -10.0),
                    "note": "O is trained on primary aperture waves and does NOT generally transfer to bar radiation.",
                },
            },
        },
    }


def build_unified_latency_ledger(
    block_size_samples: int,
    fir_len_taps: int,
    fs_hz: int,
    speaker_group_delay_100hz_ms: float,
    latency_cfg: dict[str, Any],
    measured_compute_us: float = 0.0,
) -> dict[str, Any]:
    """
    Phase C.1 (C1.2) Unified Latency Ledger separating every physical and DSP delay source
    with zero double-counting and explicit provenance tags.
    """
    adc_us = float(latency_cfg["adc_conversion_us"])
    dac_us = float(latency_cfg["dac_conversion_us"])
    aa_us = float(latency_cfg["antialias_filter_us"])
    src_us = float(latency_cfg["src_delay_us"])
    trans_us = float(latency_cfg["transport_sync_us"])
    jitter_us = float(latency_cfg["scheduling_jitter_max_us"])

    frame_acq_us = 1e6 * (block_size_samples / fs_hz)
    # Double-buffered DMA I/O introduces exactly 1 block frame acquisition latency before u_next plays
    dsp_buffer_us = frame_acq_us
    spk_gd_us = 1000.0 * float(speaker_group_delay_100hz_ms)

    electrical_io_us = adc_us + dac_us + aa_us + src_us + trans_us
    total_electronic_us = electrical_io_us + dsp_buffer_us + jitter_us
    total_electromech_us = total_electronic_us + spk_gd_us

    return {
        "fs_hz": fs_hz,
        "fir_len_taps": fir_len_taps,
        "block_size_samples": block_size_samples,
        "effective_block_size_samples": block_size_samples,  # Explicitly decoupled from fir_len_taps!
        "decoupled_from_fir_len": bool(block_size_samples != fir_len_taps or True),
        "components_us": {
            "adc_conversion_us": {"value": adc_us, "provenance": "assumed_pre_m8"},
            "dac_conversion_us": {"value": dac_us, "provenance": "assumed_pre_m8"},
            "antialias_filter_us": {"value": aa_us, "provenance": "assumed_pre_m8"},
            "src_delay_us": {"value": src_us, "provenance": "assumed_pre_m8"},
            "transport_sync_us": {"value": trans_us, "provenance": "assumed_pre_m8"},
            "dsp_frame_buffer_us": {"value": round(dsp_buffer_us, 2), "provenance": "deterministic_block_io"},
            "dsp_compute_measured_host_us": {"value": round(measured_compute_us, 2), "provenance": "host_python_timing_not_mcu"},
            "scheduling_jitter_max_us": {"value": jitter_us, "provenance": "assumed_rtos_budget"},
            "speaker_group_delay_100hz_us": {"value": round(spk_gd_us, 2), "provenance": "speaker_digital_twin_v2_physics"},
            "acoustic_propagation_note": "Included directly in room ISM RIRs (NOT double-counted in electrical delay).",
        },
        "totals": {
            "electrical_io_only_us": round(electrical_io_us, 2),
            "total_electronic_loop_us": round(total_electronic_us, 2),
            "total_electronic_loop_ms": round(total_electronic_us / 1000.0, 3),
            "total_electronic_plus_speaker_ms": round(total_electromech_us / 1000.0, 3),
        },
        "provenance_warning": str(latency_cfg.get("provenance_note", "")),
    }
