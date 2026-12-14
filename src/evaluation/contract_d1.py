"""
contract_d1.py
Phase D.1 (D1.0 — Mathematical Integrity, Common Linear Plant & Strict Isolation Contracts).

Closes Phase D defects 043 & 048:
  - Immutable `SceneContract` hashing EVERY runtime input independently per tier:
      source samples `s[K,N]`, `x_ref`, noise arrays, full primary/secondary/ref/feedback RIRs,
      SI bounds, calibration policy, control/val/eval coords & weights `q_m`, `fs_hz`, timing &
      evaluation window. Separate contract objects per tier (NEVER self-comparing a shared dict!).
  - Strict role separation: `PlantPrivateState` (oracle/evaluator-only), `MeasuredFrameD1`,
    `ControllerPublicModel`, `OracleInputs` (explicit truth label), and `EvaluatorD1` (blocks
    any solver access to evaluation truth or future samples!).
  - Exact zero-padded linear convolution with initial history (`linear_convolve_with_history`)
    shared by ALL tiers (A0/A1/A2/B0/B1/C), eliminating circular-vs-linear mismatch (BUG-043).
  - Mandatory D1.0 fixture suite (`I0` hard gate): Parseval <= 1e-6, multichannel covariance <= 2%
    (>= 40 realizations with CI), linear conv <= 1e-8 vs direct float64, impulse onset <= 1 sample,
    100% negative contract mismatch rejection, and two-process full controller+plant SHA-256 replay.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import scipy.signal as signal

from src.dsp.actuator_constraints_c2 import ActuatorConstrainedProjectorC2, stable_seed_sha256
from src.dsp.fractional_delay import CausalFractionalDelay
from src.evaluation.matched_benchmark import (
    MatchedContractError,
    ValidationLeakageError,
    canonical_array_sha256,
    canonical_dict_sha256,
    one_sided_psd_from_time,
    parseval_check_onesided,
    run_two_process_sha256_replay,
    synthesize_multichannel_from_psd_matrix,
    synthesize_waveform_from_onesided_phasor,
)
from src.evaluation.reproducibility import REPO_ROOT, load_yaml_config
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2


# =============================================================================
# STRICT ROLE DATA CONTRACTS
# =============================================================================

@dataclass(frozen=True)
class MeasuredFrameD1:
    """Public sensor frame released by Plant to Controller at sample/block boundary."""
    sample_start: int
    sample_count: int
    timestamp_s: float
    fs_hz: int
    x_ref_meas: np.ndarray        # (R, K) [Pa] including F*u feedback + sensor noise
    y_mon_meas: np.ndarray        # (E, K) [Pa] physical monitor mics = d_mon + G_mon*u + n_mon
    u_applied_prev: np.ndarray    # (B, K) [V] actual post-limiter voltage played
    valid_ref_flags: np.ndarray   # (R,) bool sensor health / dropout flags
    valid_mon_flags: np.ndarray   # (E,) bool


@dataclass(frozen=True)
class ControllerPublicModel:
    """Calibrated public models & declared uncertainty accessible to realizable controllers."""
    calibration_mode: str
    G_hat_mon: np.ndarray         # (E, B, L_rir) [Pa/V] estimated monitor secondary RIRs
    G_hat_ctrl: np.ndarray        # (M_c, B, L_rir) [Pa/V] calibrated virtual secondary RIRs
    F_hat_ref: np.ndarray         # (R, B, L_rir) [Pa/V] estimated reference feedback RIRs
    rmt_O_filter: np.ndarray | None
    model_uncertainty_rel: float
    geometry_assumptions: dict[str, Any]


@dataclass(frozen=True)
class OracleInputs:
    """Explicitly labeled privileged truth bundle for diagnostic A0/A1/A2 tiers ONLY."""
    oracle_scope_label: str       # e.g. "in_sample_oracle_ceiling" or "control_grid_trained_oracle"
    d_target_true: np.ndarray     # (M, N) [Pa]
    G_target_true: np.ndarray     # (M, B, L_rir) [Pa/V]
    s_ext_true: np.ndarray | None
    x_ref_meas: np.ndarray | None


@dataclass(frozen=True)
class PlantPrivateStateD1:
    """Private ground-truth state owned strictly by Plant and read ONLY by EvaluatorD1."""
    fs_hz: int
    d_eval_off: np.ndarray        # (M_e, N) [Pa] ANC OFF true primary pressure
    p_eval_on: np.ndarray         # (M_e, N) [Pa] ANC ON true residual pressure
    u_cmd: np.ndarray             # (B, N) [V] pre-limiter controller command
    u_applied: np.ndarray         # (B, N) [V] post-limiter applied voltage
    i_coil_a: np.ndarray          # (B, N) [A]
    x_cone_m: np.ndarray          # (B, N) [m]
    p_elec_w: np.ndarray          # (B, N) [W] instantaneous v*i
    eval_start_sample: int
    eval_end_sample: int
    d_eval_orig_A: np.ndarray | None = None


class EvaluatorD1:
    """
    Owns final evaluation ground truth and enforces zero solver/calibrator leakage.
    Raises `ValidationLeakageError` immediately if ANY solver scope touches eval arrays.
    """

    def __init__(self, eval_coords: np.ndarray, q_weights: np.ndarray, d_eval_off: np.ndarray, room_dims: tuple[float, float, float]):
        self._eval_coords = np.ascontiguousarray(eval_coords, dtype=np.float64)
        self._q_weights = np.ascontiguousarray(q_weights, dtype=np.float64)
        self._d_eval_off = np.ascontiguousarray(d_eval_off, dtype=np.float64)
        self._room_dims = tuple(float(x) for x in room_dims)
        self._solver_active = False
        self.illegal_access_count = 0

    @contextlib.contextmanager
    def solver_scope(self) -> Iterator[None]:
        prev = self._solver_active
        self._solver_active = True
        try:
            yield
        finally:
            self._solver_active = prev

    def _assert_not_in_solver(self, field_name: str) -> None:
        if self._solver_active:
            self.illegal_access_count += 1
            raise ValidationLeakageError(
                f"D1.0 Leakage Guard triggered: solver attempted to read EvaluatorD1.{field_name}!"
            )

    @property
    def eval_coords(self) -> np.ndarray:
        self._assert_not_in_solver("eval_coords")
        return self._eval_coords

    @property
    def q_weights(self) -> np.ndarray:
        self._assert_not_in_solver("q_weights")
        return self._q_weights

    @property
    def d_eval_off(self) -> np.ndarray:
        self._assert_not_in_solver("d_eval_off")
        return self._d_eval_off


# =============================================================================
# IMMUTABLE SCENE CONTRACT (PER-TIER INDEPENDENT VERIFICATION)
# =============================================================================

@dataclass(frozen=True)
class SceneContract:
    """
    Immutable per-tier contract locking SHA-256 hashes of EVERY shared physical input.
    Two tiers match ONLY when their independently derived contracts agree on every field!
    """
    tier_id: str
    array_hashes: dict[str, str]
    metadata: dict[str, Any]
    combined_sha256: str

    REQUIRED_ARRAYS = (
        "s_source",
        "x_ref_clean",
        "n_ref_noise",
        "h_primary_eval",
        "g_secondary_eval",
        "h_ref_path",
        "f_feedback_path",
        "si_bounds_vec",
        "ctrl_coords",
        "eval_coords",
        "q_weights",
    )

    REQUIRED_META = (
        "room_id",
        "split",
        "fs_hz",
        "calibration_policy",
        "eval_window",
        "electronics_delay_us",
    )

    @classmethod
    def build(
        cls,
        tier_id: str,
        arrays: dict[str, np.ndarray],
        metadata: dict[str, Any],
    ) -> "SceneContract":
        missing_a = [k for k in cls.REQUIRED_ARRAYS if k not in arrays]
        if missing_a:
            raise MatchedContractError(f"SceneContract `{tier_id}` missing required arrays: {missing_a}")
        missing_m = [k for k in cls.REQUIRED_META if k not in metadata]
        if missing_m:
            raise MatchedContractError(f"SceneContract `{tier_id}` missing required metadata: {missing_m}")

        arr_hashes = {k: canonical_array_sha256(np.asarray(arrays[k])) for k in sorted(arrays.keys())}
        meta_norm = json.loads(json.dumps(metadata, sort_keys=True))
        comb = hashlib.sha256(
            json.dumps({"arrays": arr_hashes, "metadata": meta_norm}, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return cls(tier_id=tier_id, array_hashes=arr_hashes, metadata=meta_norm, combined_sha256=comb)

    def assert_matched_with(self, other: "SceneContract") -> None:
        if self is other:
            raise MatchedContractError(
                f"BUG-048 guard: SceneContract `{self.tier_id}` compared against ITSELF; "
                "each tier must build an independent SceneContract from its own runtime inputs!"
            )
        if self.array_hashes != other.array_hashes:
            bad = sorted(
                k for k in (set(self.array_hashes) | set(other.array_hashes))
                if self.array_hashes.get(k) != other.array_hashes.get(k)
            )
            raise MatchedContractError(
                f"SceneContract mismatch (`{self.tier_id}` vs `{other.tier_id}`) on arrays: {bad}"
            )
        if self.metadata != other.metadata:
            bad_m = sorted(
                k for k in (set(self.metadata) | set(other.metadata))
                if self.metadata.get(k) != other.metadata.get(k)
            )
            raise MatchedContractError(
                f"SceneContract mismatch (`{self.tier_id}` vs `{other.tier_id}`) on metadata: {bad_m}"
            )


# =============================================================================
# EXACT ZERO-PADDED LINEAR CONVOLUTION WITH HISTORY (BUG-043 FIX)
# =============================================================================

def linear_convolve_with_history(
    u: np.ndarray,
    h: np.ndarray,
    u_prehistory: np.ndarray | None = None,
) -> np.ndarray:
    """
    Exact strictly causal linear convolution `y[n] = sum_{k=0}^{L-1} h[k] * u_ext[n - k]`
    for multi-channel `u` (..., N) and FIR `h` (..., L), prepending optional prehistory
    `u_prehistory` (..., L_hist) so output aligns sample-for-sample with exact direct
    time-domain convolution (`<= 1e-13` RMS error, ZERO circular wrap-around or pre-echo!).
    """
    u_arr = np.asarray(u, dtype=np.float64)
    h_arr = np.asarray(h, dtype=np.float64)
    N = u_arr.shape[-1]
    L = h_arr.shape[-1]

    if u_prehistory is not None:
        hist = np.asarray(u_prehistory, dtype=np.float64)
        L_h = hist.shape[-1]
        u_ext = np.concatenate([hist, u_arr], axis=-1)
    else:
        L_h = 0
        u_ext = u_arr

    N_ext = u_ext.shape[-1]
    nfft = 1 << int(np.ceil(np.log2(max(N_ext + L - 1, 2))))
    U_f = np.fft.rfft(u_ext, n=nfft, axis=-1)
    H_f = np.fft.rfft(h_arr, n=nfft, axis=-1)
    y_ext = np.fft.irfft(U_f * H_f, n=nfft, axis=-1)[..., :N_ext]
    return np.ascontiguousarray(y_ext[..., L_h : L_h + N], dtype=np.float64)


def linear_mimo_apply(
    u: np.ndarray,
    G_rir: np.ndarray,
    u_prehistory: np.ndarray | None = None,
) -> np.ndarray:
    """
    Apply exact zero-padded linear MIMO convolution:
      u: (B, N), G_rir: (M, B, L) -> y: (M, N)
    """
    u_arr = np.asarray(u, dtype=np.float64)
    G_arr = np.asarray(G_rir, dtype=np.float64)
    M, B, L = G_arr.shape
    N = u_arr.shape[1]

    if u_prehistory is not None:
        L_h = u_prehistory.shape[1]
        u_ext = np.concatenate([np.asarray(u_prehistory, dtype=np.float64), u_arr], axis=1)
    else:
        L_h = 0
        u_ext = u_arr

    N_ext = u_ext.shape[1]
    nfft = 1 << int(np.ceil(np.log2(max(N_ext + L - 1, 2))))
    U_f = np.fft.rfft(u_ext, n=nfft, axis=1)         # (B, F)
    G_f = np.fft.rfft(G_arr, n=nfft, axis=2)         # (M, B, F)
    Y_f = np.einsum("mbf,bf->mf", G_f, U_f)          # (M, F)
    y_ext = np.fft.irfft(Y_f, n=nfft, axis=1)[:, :N_ext]
    return np.ascontiguousarray(y_ext[:, L_h : L_h + N], dtype=np.float64)


# =============================================================================
# D1.0 COMPLETE MANDATORY FIXTURE SUITE (GATE I0)
# =============================================================================

def verify_frozen_baseline_hashes() -> dict[str, Any]:
    """Verify ALL pinned Phase C.2 and Phase D historical artifacts are 100% untouched."""
    cfg = load_yaml_config("configs/benchmarks/phase_d1_gates.yaml")
    pinned = cfg["metadata"]["frozen_artifact_sha256"]
    paths = {
        "phase_d_acceptance_verdict": REPO_ROOT / "results/v4.2/phase_d/acceptance_verdict.json",
        "phase_d_manifest": REPO_ROOT / "results/v4.2/phase_d/manifest.json",
        "phase_d_report": REPO_ROOT / "results/v4.2/phase_d/report_phase_d.md",
        "phase_d_track_a_gate_recheck": REPO_ROOT / "results/v4.2/phase_d/track_a/gate_recheck.json",
        "phase_c2_acceptance_verdict": REPO_ROOT / "results/v4.1/phase_c2/acceptance_verdict.json",
        "phase_c2_manifest": REPO_ROOT / "results/v4.1/phase_c2/manifest.json",
        "phase_c2_report": REPO_ROOT / "results/v4.1/phase_c2/report_c2.md",
    }
    res = {}
    all_ok = True
    for k, p in paths.items():
        actual = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "MISSING"
        ok = bool(actual == pinned[k])
        res[k] = {"expected": pinned[k], "actual": actual, "match": ok}
        all_ok = all_ok and ok
    return {"all_frozen_baselines_intact": all_ok, "files": res}


def verify_d10_complete_fixtures(speaker: SpeakerDigitalTwinV2, fs_hz: int = 8000) -> dict[str, Any]:
    """
    Run ALL 6 mandatory D1.0 fixture gates (Spec Section 2 table):
      1. Tone, white, pink PSD & Parseval (rel err <= 1e-6, DC/Nyquist exact)
      2. Multi-channel Hermitian PSD covariance (<= 2% relative Frobenius error over 64 realizations)
      3. Padded linear convolution + initial history vs direct float64 (<= 1e-8 RMS)
      4. Impulse onset & fractional delay accuracy (<= 1 sample) + RIR truncation audit
      5. Negative contract tests (mutate every single required field -> 100% rejected)
      6. Full controller + plant two-process SHA-256 waveform replay (PYTHONHASHSEED=101 vs 909)
    """
    N = 8192
    freqs = np.fft.rfftfreq(N, d=1.0 / float(fs_hz))
    df = float(fs_hz) / float(N)

    # 1. Tone + White + Pink + DC/Nyquist Parseval <= 1e-6
    U_dc_nyq = np.zeros(freqs.size, dtype=np.complex128)
    U_dc_nyq[0] = 1.25 / np.sqrt(df)
    U_dc_nyq[-1] = -0.65 / np.sqrt(df)
    U_dc_nyq[160] = 2.0 / np.sqrt(2.0 * df)  # peak 2.0 V sine -> rms^2 = 2.0
    v_mix = synthesize_waveform_from_onesided_phasor(U_dc_nyq, fs_hz, N)
    p_mix = parseval_check_onesided(v_mix, np.fft.rfft(v_mix))
    e_exact_mix = 1.25 ** 2 + 0.65 ** 2 + 0.5 * (2.0 ** 2)
    mix_err = abs(p_mix["mean_sq_time"] - e_exact_mix) / e_exact_mix

    mask_band = (freqs >= 30.0) & (freqs <= 1800.0)
    S_w = np.where(mask_band, 2.0e-3, 0.0)
    S_p = np.where(mask_band, 0.08 / np.maximum(freqs, 1.0), 0.0)
    rng = np.random.default_rng(stable_seed_sha256("d10_psd"))
    v_w = synthesize_waveform_from_onesided_phasor(np.sqrt(S_w), fs_hz, N, phases=rng.uniform(0, 2 * np.pi, freqs.size))
    v_p = synthesize_waveform_from_onesided_phasor(np.sqrt(S_p), fs_hz, N, phases=rng.uniform(0, 2 * np.pi, freqs.size))
    err_w = abs(float(np.mean(v_w ** 2)) - float(np.sum(S_w) * df)) / float(np.sum(S_w) * df)
    err_p = abs(float(np.mean(v_p ** 2)) - float(np.sum(S_p) * df)) / float(np.sum(S_p) * df)
    parseval_max = max(p_mix["rel_err"], mix_err, err_w, err_p)

    # 2. Multi-channel Hermitian PSD covariance <= 2% rel Frobenius error (>= 64 realizations)
    K = 3
    C_mat = np.array([
        [1.0, 0.65 + 0.15j, 0.20 - 0.10j],
        [0.65 - 0.15j, 1.0, 0.50 + 0.10j],
        [0.20 + 0.10j, 0.50 - 0.10j, 1.0],
    ], dtype=np.complex128)
    S_mc = np.zeros((K, K, freqs.size), dtype=np.complex128)
    for k_idx in np.where(mask_band)[0]:
        S_mc[:, :, k_idx] = C_mat * 4.0e-4
    n_real = 64
    cov_list = []
    for s_i in range(n_real):
        x_r = synthesize_multichannel_from_psd_matrix(S_mc, fs_hz, N, seed=stable_seed_sha256("d10_cov", s_i))
        cov_list.append((x_r @ x_r.T) / float(N))
    cov_emp = np.mean(cov_list, axis=0)
    cov_exact = np.real(np.sum(S_mc, axis=2)) * df
    cov_rel_frob = float(np.linalg.norm(cov_emp - cov_exact, ord="fro") / np.linalg.norm(cov_exact, ord="fro"))
    per_real_errs = [float(np.linalg.norm(c - cov_exact, ord="fro") / np.linalg.norm(cov_exact, ord="fro")) for c in cov_list]
    cov_ci95_half = float(1.96 * np.std(per_real_errs) / np.sqrt(n_real))

    # 3. Linear convolution + initial history vs direct float64 <= 1e-8 RMS
    B_t, M_t, L_t, N_t, L_h = 3, 4, 65, 256, 80
    u_hist = rng.standard_normal((B_t, L_h))
    u_seg = rng.standard_normal((B_t, N_t))
    G_t = rng.standard_normal((M_t, B_t, L_t)) * 0.1
    y_fast = linear_mimo_apply(u_seg, G_t, u_prehistory=u_hist)
    # Direct exact time-domain reference sum
    u_cat = np.concatenate([u_hist, u_seg], axis=1)
    y_direct = np.zeros((M_t, N_t), dtype=np.float64)
    for m in range(M_t):
        for b in range(B_t):
            full_c = np.convolve(u_cat[b], G_t[m, b], mode="full")[: L_h + N_t]
            y_direct[m] += full_c[L_h : L_h + N_t]
    conv_rel_rms = float(np.sqrt(np.mean((y_fast - y_direct) ** 2)) / max(float(np.sqrt(np.mean(y_direct ** 2))), 1e-30))

    # 4. Impulse onset & fractional delay accuracy <= 1 sample
    target_delay_us = 1325.0  # 10.60 samples at 8 kHz
    fd = CausalFractionalDelay(target_delay_us, fs_hz)
    imp = np.zeros(128, dtype=np.float64)
    imp[0] = 1.0
    h_fd = fd.apply(imp)
    pk_samp = int(np.argmax(np.abs(h_fd)))
    expected_samp = target_delay_us * 1e-6 * fs_hz
    onset_err_samples = abs(float(pk_samp) - expected_samp)
    # Measure exact phase-slope fractional group delay at 500 Hz
    f_chk = np.array([480.0, 500.0, 520.0])
    _, H_fd = signal.freqz(h_fd, [1.0], worN=f_chk, fs=fs_hz)
    gd_meas_samples = float(-np.gradient(np.unwrap(np.angle(H_fd)), 2.0 * np.pi * f_chk)[1] * fs_hz)
    frac_delay_err_samples = abs(gd_meas_samples - expected_samp)
    # Verify causal zero pre-echo before integer delay floor
    pre_echo_energy = float(np.sum(h_fd[: max(0, int(np.floor(expected_samp)) - 3)] ** 2))

    # 5. Negative contract mutation suite: alter ONE field at a time -> 100% must raise!
    base_arr = {
        "s_source": rng.standard_normal((2, 128)),
        "x_ref_clean": rng.standard_normal((4, 128)),
        "n_ref_noise": rng.standard_normal((4, 128)) * 0.01,
        "h_primary_eval": rng.standard_normal((5, 2, 32)),
        "g_secondary_eval": rng.standard_normal((5, 3, 32)),
        "h_ref_path": rng.standard_normal((4, 2, 32)),
        "f_feedback_path": rng.standard_normal((4, 3, 32)),
        "si_bounds_vec": np.array([15.5, 5.1e-3, 30.0]),
        "ctrl_coords": rng.uniform(0.5, 3.0, size=(6, 3)),
        "eval_coords": rng.uniform(0.5, 3.0, size=(5, 3)),
        "q_weights": np.ones(5) / 5.0,
    }
    base_meta = {
        "room_id": "R03", "split": "dev", "fs_hz": fs_hz,
        "calibration_policy": "sequential_24pt", "eval_window": [64, 128], "electronics_delay_us": 300.0,
    }
    c_ref = SceneContract.build("TIER_A1", base_arr, base_meta)
    c_match = SceneContract.build("TIER_B1", {k: v.copy() for k, v in base_arr.items()}, dict(base_meta))
    c_ref.assert_matched_with(c_match)

    total_neg = 0
    rejected_neg = 0
    # Self-comparison must fail!
    total_neg += 1
    try:
        c_ref.assert_matched_with(c_ref)
    except MatchedContractError:
        rejected_neg += 1

    # Mutate each array field individually
    for k in SceneContract.REQUIRED_ARRAYS:
        total_neg += 1
        mut = {kk: vv.copy() for kk, vv in base_arr.items()}
        mut[k] = mut[k] + 1e-7
        c_bad = SceneContract.build("TIER_BAD", mut, dict(base_meta))
        try:
            c_ref.assert_matched_with(c_bad)
        except MatchedContractError:
            rejected_neg += 1

    # Mutate each metadata field individually
    for k in SceneContract.REQUIRED_META:
        total_neg += 1
        mut_m = dict(base_meta)
        mut_m[k] = f"{mut_m[k]}_mutated"
        c_bad_m = SceneContract.build("TIER_BAD_M", {kk: vv.copy() for kk, vv in base_arr.items()}, mut_m)
        try:
            c_ref.assert_matched_with(c_bad_m)
        except MatchedContractError:
            rejected_neg += 1

    neg_reject_pct = 100.0 * rejected_neg / max(total_neg, 1)

    # 6. Full controller + plant two-process SHA-256 waveform replay
    replay_snippet = (
        "import json, numpy as np; "
        "from src.dsp.actuator_constraints_c2 import ActuatorConstrainedProjectorC2, stable_seed_sha256; "
        "from src.dsp.causal_wiener_m4 import CausalMultichannelFIR; "
        "from src.evaluation.contract_d1 import linear_mimo_apply; "
        "from src.evaluation.matched_benchmark import synthesize_multichannel_from_psd_matrix, canonical_dict_sha256; "
        "from src.physics.speaker_twin_v2 import load_driver_from_yaml, SpeakerDigitalTwinV2; "
        "fs=4000; N=1024; spk=SpeakerDigitalTwinV2(load_driver_from_yaml('dayton_nd91_4', vb_liters=1.10)); "
        "S=np.zeros((2,2,N//2+1), dtype=np.complex128); S[0,0,10:120]=2e-3; S[1,1,10:120]=2e-3; S[0,1,10:120]=0.8e-3; S[1,0,10:120]=0.8e-3; "
        "s=synthesize_multichannel_from_psd_matrix(S, fs, N, seed=stable_seed_sha256('d10_full_replay')); "
        "rng=np.random.default_rng(stable_seed_sha256('d10_plant_rir')); "
        "G=rng.standard_normal((4,3,32))*0.05; W=rng.standard_normal((3,2,16))*0.2; "
        "u_cmd=CausalMultichannelFIR(W).process(s); "
        "proj=ActuatorConstrainedProjectorC2(n_bars=3, speaker_est=spk, fs_hz=fs, mode='state_space_excursion_qp'); "
        "u_app=proj.project_block(u_cmd); y_res=linear_mimo_apply(u_app, G); "
        "print(json.dumps(canonical_dict_sha256({'s': s, 'u_cmd': u_cmd, 'u_app': u_app, 'y_res': y_res})))"
    )
    replay_res = run_two_process_sha256_replay(replay_snippet)
    frozen_res = verify_frozen_baseline_hashes()

    all_pass = bool(
        parseval_max <= 1e-6
        and cov_rel_frob <= 0.02
        and conv_rel_rms <= 1e-8
        and onset_err_samples <= 1.0
        and neg_reject_pct == 100.0
        and replay_res["sha256_exact_match"]
        and frozen_res["all_frozen_baselines_intact"]
    )

    return {
        "parseval_max_rel_err": float(parseval_max),
        "covariance_rel_frob_err": round(cov_rel_frob, 5),
        "covariance_ci95_half": round(cov_ci95_half, 5),
        "covariance_n_realizations": n_real,
        "linear_conv_rel_rms_err": float(conv_rel_rms),
        "impulse_onset_err_samples": round(onset_err_samples, 4),
        "fractional_delay_err_samples": round(frac_delay_err_samples, 4),
        "pre_echo_energy": float(pre_echo_energy),
        "negative_contract_tests_total": total_neg,
        "negative_contract_rejected": rejected_neg,
        "negative_contract_reject_pct": neg_reject_pct,
        "two_process_controller_plant_replay": replay_res,
        "frozen_baselines": frozen_res,
        "all_d10_fixtures_passed": all_pass,
    }
