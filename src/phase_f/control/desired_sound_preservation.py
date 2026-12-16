"""
desired_sound_preservation.py
Phase F (M2 — F3/F4) — Physical Desired Indoor Sound Propagation, Directional p-v_n
Wave Isolation, Subspace/Spectral Preservation Filter, and Preservation Gate Metrics.

Contracts (SPEC.md §2.2, §2.5, §5 M2):
  1. Desired indoor audio (`speech`, `music`, `alarm`) radiates strictly from physical
     interior coordinates via 3D ISM room RIRs with ZERO leakage into exterior `x_ref`.
  2. Supports moving occupant / time-varying desired RIR trajectories (`H_des_t0 -> H_des_t1`).
  3. Directional interface wave separation (`w_out = p_mid + rho0*c0*v_x`, `w_in = p_mid - rho0*c0*v_x`)
     rejects outgoing `-x` indoor speech while sensing incoming `+x` exterior noise.
  4. Desired-sound preservation gates (`configs/benchmarks/phase_f_gates.yaml`):
       - |desired_sound_attenuation_db| <= 1.0 dB
       - desired_sound_distortion_nmse_db <= -20.0 dB
       - speech_band_preservation_pct >= 95.0%
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as signal
import soundfile as sf

from src.evaluation.matched_benchmark import one_sided_psd_from_time
from src.physics.modal_solver import AIR_DENSITY_DEFAULT, SPEED_OF_SOUND_DEFAULT


REPO_ROOT: Path = Path(__file__).resolve().parents[3]
DESIRED_SOUND_CLASSES: tuple[str, ...] = ("speech", "music", "alarm")


def load_or_synthesize_desired_audio(
    desired_class: str,
    *,
    fs_hz: int = 4800,
    n_samples: int = 16800,
    seed: int = 20261216,
    rms_pa: float = 0.08,
) -> np.ndarray:
    """
    Generate a physical desired indoor audio waveform (`speech` | `music` | `alarm`)
    normalized to `rms_pa` [Pa] over active frames, using `data/input/` WAVs when
    decimatable or deterministic spectral/harmonic synthesis otherwise.
    """
    cls = str(desired_class).lower().strip()
    if cls not in DESIRED_SOUND_CLASSES:
        raise ValueError(f"Unsupported desired_class={desired_class!r}; expected {DESIRED_SOUND_CLASSES}")

    rng = np.random.default_rng(int(seed))
    N = int(n_samples)
    t = np.arange(N, dtype=np.float64) / float(fs_hz)

    wav_map = {
        "speech": REPO_ROOT / "data" / "input" / "speech_conversation_48k.wav",
        "music": REPO_ROOT / "data" / "input" / "ambient_acoustic_music_48k.wav",
    }

    if cls in wav_map and wav_map[cls].exists():
        raw, fs_in = sf.read(str(wav_map[cls]))
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1)
        if fs_in != fs_hz:
            if fs_in % fs_hz == 0:
                q = fs_in // fs_hz
                sos_aa = signal.butter(6, 0.85 / float(q), btype="low", output="sos")
                arr = signal.sosfilt(sos_aa, arr)[::q]
            else:
                g = np.gcd(int(fs_in), int(fs_hz))
                arr = signal.resample_poly(arr, int(fs_hz) // g, int(fs_in) // g)
        if arr.size >= N:
            start = int(rng.integers(0, max(1, arr.size - N + 1)))
            sig = arr[start : start + N].copy()
        else:
            reps = int(np.ceil(N / max(arr.size, 1)))
            sig = np.tile(arr, reps)[:N].copy()
        # Ensure speech has strong 300-2200 Hz vocal energy if wav has quiet pauses
        if float(np.std(sig)) < 1e-8:
            sig = np.sin(2.0 * np.pi * 440.0 * t)
    elif cls == "alarm":
        # Pulsed dual-tone safety/intercom alert inside speech/alert band (880 Hz + 1480 Hz)
        gate = ((np.sin(2.0 * np.pi * 2.2 * t) > -0.15).astype(np.float64))
        sos_sm = signal.butter(2, 35.0 / (0.5 * fs_hz), btype="low", output="sos")
        env = signal.sosfilt(sos_sm, gate)
        sig = env * (0.65 * np.sin(2.0 * np.pi * 880.0 * t) + 0.55 * np.sin(2.0 * np.pi * 1480.0 * t))
    else:
        # Fallback deterministic speech/music harmonic synthesis
        f0 = 145.0 if cls == "speech" else 220.0
        sig = (
            0.55 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
            + 0.45 * np.sin(2.0 * np.pi * 3.0 * f0 * t + 0.4)
            + 0.35 * np.sin(2.0 * np.pi * 5.0 * f0 * t + 1.1)
            + 0.20 * np.sin(2.0 * np.pi * 7.0 * f0 * t + 0.7)
        )
        env = 0.6 + 0.4 * np.sin(2.0 * np.pi * 3.1 * t + rng.uniform(0.0, 2.0 * np.pi))
        sig = sig * np.maximum(env, 0.15)

    # High-pass gently at 260 Hz so desired test signal probes the 300-3400 Hz band cleanly
    sos_hp = signal.butter(4, min(260.0, 0.35 * fs_hz) / (0.5 * fs_hz), btype="high", output="sos")
    sig = signal.sosfilt(sos_hp, sig)
    cur_rms = max(float(np.sqrt(np.mean(sig ** 2))), 1e-12)
    return np.ascontiguousarray(sig * (float(rms_pa) / cur_rms), dtype=np.float64)


def propagate_desired_sound_fields(
    s_desired: np.ndarray,
    *,
    H_des_to_eval_rir: np.ndarray,
    H_des_to_ctrl_rir: np.ndarray,
    H_des_to_ifm_rir: np.ndarray,
    H_des_to_ifp_rir: np.ndarray,
    H_des_to_eval_end_rir: np.ndarray | None = None,
    H_des_to_ctrl_end_rir: np.ndarray | None = None,
    H_des_to_ifm_end_rir: np.ndarray | None = None,
    H_des_to_ifp_end_rir: np.ndarray | None = None,
    motion_start_frac: float = 0.35,
    motion_end_frac: float = 0.75,
) -> dict[str, np.ndarray]:
    """
    Propagate 1-D desired indoor audio `s_desired (N,)` through physical 3D ISM RIRs
    (optionally cross-fading between start and end occupant positions for moving-occupant
    time-varying channel tests). Guarantees ZERO leakage into exterior `x_ref`.
    """
    s = np.asarray(s_desired, dtype=np.float64).ravel()
    N = s.size

    def _conv_m(rirs_m_l: np.ndarray) -> np.ndarray:
        rirs = np.asarray(rirs_m_l, dtype=np.float64)
        if rirs.ndim == 3:
            rirs = rirs[:, 0, :]
        M = rirs.shape[0]
        out = np.zeros((M, N), dtype=np.float64)
        for m in range(M):
            out[m] = signal.oaconvolve(s, rirs[m])[:N]
        return out

    d_eval_0 = _conv_m(H_des_to_eval_rir)
    d_ctrl_0 = _conv_m(H_des_to_ctrl_rir)
    d_ifm_0 = _conv_m(H_des_to_ifm_rir)
    d_ifp_0 = _conv_m(H_des_to_ifp_rir)

    if H_des_to_eval_end_rir is not None:
        # Smooth cosine cross-fade simulating physical occupant movement across the room
        t_norm = np.linspace(0.0, 1.0, N, dtype=np.float64)
        alpha = np.clip((t_norm - motion_start_frac) / max(motion_end_frac - motion_start_frac, 1e-6), 0.0, 1.0)
        w1 = 0.5 * (1.0 - np.cos(np.pi * alpha))
        w0 = 1.0 - w1

        d_eval_1 = _conv_m(H_des_to_eval_end_rir)
        d_eval = d_eval_0 * w0[None, :] + d_eval_1 * w1[None, :]

        if H_des_to_ctrl_end_rir is not None:
            d_ctrl = d_ctrl_0 * w0[None, :] + _conv_m(H_des_to_ctrl_end_rir) * w1[None, :]
        else:
            d_ctrl = d_ctrl_0
        if H_des_to_ifm_end_rir is not None and H_des_to_ifp_end_rir is not None:
            d_ifm = d_ifm_0 * w0[None, :] + _conv_m(H_des_to_ifm_end_rir) * w1[None, :]
            d_ifp = d_ifp_0 * w0[None, :] + _conv_m(H_des_to_ifp_end_rir) * w1[None, :]
        else:
            d_ifm, d_ifp = d_ifm_0, d_ifp_0
    else:
        d_eval, d_ctrl, d_ifm, d_ifp = d_eval_0, d_ctrl_0, d_ifm_0, d_ifp_0

    return {
        "d_des_eval": np.ascontiguousarray(d_eval, dtype=np.float64),
        "d_des_ctrl": np.ascontiguousarray(d_ctrl, dtype=np.float64),
        "d_des_ifm": np.ascontiguousarray(d_ifm, dtype=np.float64),
        "d_des_ifp": np.ascontiguousarray(d_ifp, dtype=np.float64),
    }


def compute_directional_pv_waves(
    p_ifm: np.ndarray,
    p_ifp: np.ndarray,
    dx_m: float,
    fs_hz: int,
    *,
    w_reg_hz: float = 8.0,
) -> dict[str, np.ndarray]:
    """
    Causal finite-difference directional wave separation on dual-plane interface mics:
      p_mid = 0.5 * (p_ifp + p_ifm)
      v_x   = bilinear_int(-(p_ifp - p_ifm) / (rho0 * dx_m))
      w_out = p_mid + rho0 * c0 * v_x   (+x incoming exterior wave; rejects -x indoor speech)
      w_in  = p_mid - rho0 * c0 * v_x   (-x outgoing indoor wave; senses interior desired speech)
    """
    p_m = np.asarray(p_ifm, dtype=np.float64)
    p_p = np.asarray(p_ifp, dtype=np.float64)
    w_reg = 2.0 * np.pi * float(w_reg_hz)
    b_int, a_int = signal.bilinear([1.0], [1.0, w_reg], fs=fs_hz)
    vx_num = -(p_p - p_m) / (AIR_DENSITY_DEFAULT * float(dx_m))
    v_x = signal.lfilter(b_int, a_int, vx_num, axis=1)
    p_mid = 0.5 * (p_m + p_p)
    z0_v = (AIR_DENSITY_DEFAULT * SPEED_OF_SOUND_DEFAULT) * v_x
    return {
        "p_mid": p_mid,
        "v_x": v_x,
        "w_out": p_mid + z0_v,
        "w_in": p_mid - z0_v,
    }


@dataclass
class DesiredSoundPreserver:
    """
    Causal desired-sound preservation filter & adaptation gate for hierarchical ANC:
      1. Builds causal low-pass shaping filter (`cutoff_hz <= 230 Hz`) for L3 interior trim
         so `300-3400 Hz` speech/music/alarms experience near-zero gain/phase distortion.
      2. Optional spatial orthogonal-complement projector `P_perp (B, B)` in the speech band
         when desired-source transfer `H_des_eval_f` is known or commissioned.
      3. Real-time directional energy ratio adaptation gate `gamma in [min_gate, 1.0]`
         slowing/freezing online FxLMS updates whenever `-x` outgoing desired speech energy
         (`w_in`) exceeds `+x` incoming exterior disturbance energy (`w_out`).
    """

    fs_hz: int = 4800
    l3_cutoff_hz: float = 220.0
    speech_band_hz: tuple[float, float] = (300.0, 3400.0)
    min_adapt_gate: float = 0.05
    in_out_gate_ratio: float = 1.15
    P_preserve_ch: np.ndarray | None = None

    def __post_init__(self) -> None:
        wn = min(float(self.l3_cutoff_hz) / (0.5 * float(self.fs_hz)), 0.85)
        self._sos_l3_lp = signal.butter(4, wn, btype="low", output="sos")
        sp_lo = min(float(self.speech_band_hz[0]), 0.42 * float(self.fs_hz))
        sp_hi = min(float(self.speech_band_hz[1]), 0.46 * float(self.fs_hz))
        if sp_hi <= sp_lo + 10.0:
            sp_lo = 0.10 * float(self.fs_hz)
            sp_hi = 0.45 * float(self.fs_hz)
        self._sos_speech_bp = signal.butter(
            3, [sp_lo / (0.5 * float(self.fs_hz)), sp_hi / (0.5 * float(self.fs_hz))], btype="band", output="sos"
        )
        self.reset()

    def reset(self) -> None:
        self._zi_l3: np.ndarray | None = None
        self._ema_wout: float = 1e-12
        self._ema_win: float = 1e-12

    def build_l3_sos(self) -> np.ndarray:
        return self._sos_l3_lp.copy()

    def build_speech_band_sos(self) -> np.ndarray:
        return self._sos_speech_bp.copy()

    @staticmethod
    def compute_speech_nullspace_projector(
        G_eval_f: np.ndarray,
        freqs_hz: np.ndarray,
        *,
        speech_band_hz: tuple[float, float] = (300.0, 3400.0),
        n_null_modes: int = 2,
    ) -> np.ndarray:
        """
        Build a symmetric actuator projection matrix `P_null (B, B)` suppressing radiation
        into the dominant interior speech-band acoustic modes while preserving LF channels.
        """
        B = int(G_eval_f.shape[1])
        f_hi = min(float(speech_band_hz[1]), 0.48 * float(np.max(freqs_hz) * 2.0))
        mask = (freqs_hz >= float(speech_band_hz[0])) & (freqs_hz <= f_hi)
        if not np.any(mask) or B <= 2:
            return np.eye(B, dtype=np.float64)
        idxs = np.where(mask)[0]
        pick = idxs[np.linspace(0, len(idxs) - 1, min(8, len(idxs)), dtype=int)]
        G_stack = np.vstack([G_eval_f[:, :, fi] for fi in pick])
        _, _, Vh = np.linalg.svd(G_stack, full_matrices=False)
        k_drop = min(max(int(n_null_modes), 0), max(B - 2, 0))
        if k_drop == 0:
            return np.eye(B, dtype=np.float64)
        V_real, _ = np.linalg.qr(np.real(Vh[:k_drop].conj().T))
        return np.ascontiguousarray(np.eye(B, dtype=np.float64) - V_real @ V_real.T, dtype=np.float64)

    def filter_l3_interior_error(self, e_l3_blk: np.ndarray) -> np.ndarray:
        """Strictly low-pass L3 interior trim error below `l3_cutoff_hz` (<= 220 Hz) to spare speech."""
        arr = np.asarray(e_l3_blk, dtype=np.float64)
        M = arr.shape[0]
        if self._zi_l3 is None or self._zi_l3.shape[1] != M:
            zi_base = signal.sosfilt_zi(self._sos_l3_lp)
            self._zi_l3 = np.zeros((zi_base.shape[0], M, zi_base.shape[1]), dtype=np.float64)
        out, self._zi_l3 = signal.sosfilt(self._sos_l3_lp, arr, axis=1, zi=self._zi_l3)
        return out

    def compute_adaptation_gate(self, w_out_blk: np.ndarray, w_in_blk: np.ndarray) -> float:
        """
        Return adaptation step-size multiplier `gamma in [min_adapt_gate, 1.0]`.
        Drops smoothly toward `min_adapt_gate` when outgoing indoor energy (`w_in`) dominates
        incoming exterior energy (`w_out`), preventing FxLMS from adapting to indoor speech.
        """
        e_out = float(np.mean(np.asarray(w_out_blk, dtype=np.float64) ** 2))
        e_in = float(np.mean(np.asarray(w_in_blk, dtype=np.float64) ** 2))
        self._ema_wout = 0.85 * self._ema_wout + 0.15 * e_out
        self._ema_win = 0.85 * self._ema_win + 0.15 * e_in
        ratio = self._ema_win / max(self._ema_wout, 1e-24)
        if ratio <= self.in_out_gate_ratio:
            return 1.0
        # Smooth inverse roll-off when indoor source dominates
        gamma = self.in_out_gate_ratio / max(ratio, 1e-12)
        return float(np.clip(gamma, self.min_adapt_gate, 1.0))


def compute_desired_sound_preservation_metrics(
    p_des_B_eval: np.ndarray,
    p_des_C_eval: np.ndarray,
    *,
    fs_hz: float,
    q_weights: np.ndarray | None = None,
    speech_band_hz: tuple[float, float] = (300.0, 3400.0),
) -> dict[str, Any]:
    """
    Compute exact desired-sound preservation metrics from matched desired-sound
    pressure fields `p_des_B_eval (M, N)` (ANC OFF) and `p_des_C_eval (M, N)` (ANC ON):
      - `desired_sound_attenuation_db`: 10*log10(E_B / E_C), gate |dL| <= 1.0 dB
      - `desired_sound_distortion_nmse_db`: 10*log10(||p_C - p_B||^2 / ||p_B||^2), gate <= -20.0 dB
      - `speech_band_preservation_pct`: 100 * max(0, 1 - E_err_speech / E_B_speech), gate >= 95.0%
    """
    pb = np.asarray(p_des_B_eval, dtype=np.float64)
    pc = np.asarray(p_des_C_eval, dtype=np.float64)
    if pb.shape != pc.shape or pb.ndim != 2:
        raise ValueError(f"Expected matching (M, N) arrays, got {pb.shape} vs {pc.shape}")

    M, N = pb.shape
    N_even = N - (N % 2)
    pb = pb[:, :N_even]
    pc = pc[:, :N_even]

    if q_weights is None:
        q = np.ones(M, dtype=np.float64) / float(max(M, 1))
    else:
        q = np.asarray(q_weights, dtype=np.float64)
        q = q / max(float(np.sum(q)), 1e-30)

    e_b_time = float(np.sum(q * np.mean(pb ** 2, axis=1)))
    if e_b_time <= 1e-28:
        return {
            "desired_sound_present": False,
            "desired_sound_attenuation_db": 0.0,
            "desired_sound_distortion_nmse_db": -99.0,
            "speech_band_preservation_pct": 100.0,
            "speech_band_energy_ratio_pct": 100.0,
            "speech_band_used_hz": [float(speech_band_hz[0]), float(min(speech_band_hz[1], 0.48 * fs_hz))],
            "gate_passed": True,
        }

    e_c_time = float(np.sum(q * np.mean(pc ** 2, axis=1)))
    err_time = pc - pb
    e_err_time = float(np.sum(q * np.mean(err_time ** 2, axis=1)))

    atten_db = float(10.0 * np.log10(max(e_b_time, 1e-30) / max(e_c_time, 1e-30)))
    nmse_db = float(10.0 * np.log10(max(e_err_time, 1e-30) / max(e_b_time, 1e-30)))

    freqs, Sb = one_sided_psd_from_time(pb, fs_hz)
    _, Sc = one_sided_psd_from_time(pc, fs_hz)
    _, Serr = one_sided_psd_from_time(err_time, fs_hz)
    df = float(fs_hz) / float(max(N_even, 2))

    f_lo = float(speech_band_hz[0])
    f_hi = min(float(speech_band_hz[1]), 0.48 * float(fs_hz))
    mb = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(mb):
        mb = freqs > 0.0

    e_b_sp = float(np.sum(q[:, None] * Sb[:, mb]) * df)
    e_c_sp = float(np.sum(q[:, None] * Sc[:, mb]) * df)
    e_err_sp = float(np.sum(q[:, None] * Serr[:, mb]) * df)

    pres_pct = float(np.clip(100.0 * (1.0 - e_err_sp / max(e_b_sp, 1e-30)), 0.0, 100.0))
    ratio_pct = float(100.0 * e_c_sp / max(e_b_sp, 1e-30))

    gate_ok = bool(abs(atten_db) <= 1.0 and nmse_db <= -20.0 and pres_pct >= 95.0)
    return {
        "desired_sound_present": True,
        "desired_sound_attenuation_db": round(atten_db, 4),
        "desired_sound_distortion_nmse_db": round(nmse_db, 4),
        "speech_band_preservation_pct": round(pres_pct, 4),
        "speech_band_energy_ratio_pct": round(ratio_pct, 4),
        "speech_band_used_hz": [round(f_lo, 2), round(f_hi, 2)],
        "gate_passed": gate_ok,
    }
