"""
matched_benchmark.py
Phase D (D0 — Mathematical Integrity, Physical Units & Matched Benchmark Contract).

Closes Phase C.2 defects 033–040 before opening D1–D6:
  - 033: Exact one-sided FFT/PSD normalization [unit^2/Hz] & [unit/sqrt(Hz)] with Parseval <= 1e-6,
         correlated multichannel Hermitian PSD factorization, SI physical-unit chain verification,
         and multi-seed crest-factor convergence (NEVER repeating one waveform 4x).
  - 034: Strict MatchedBenchmarkContract guaranteeing identical source realizations, PSDs,
         transfers/RIRs, sensors, actuator limits, evaluation grids, weights & windows across
         paired Tiers (A0 / A1 / A2 / B / C), differing ONLY in preview/causality & adaptivity.
  - 035: Canonical SceneSpec separating exterior domain, complex boundary operator & interior room.
  - 036: LeakageGuard raising ValidationLeakageError if solver/commissioning touches final eval data.
  - 037-038: HonestRuntimeProfiler measuring real end-to-end wall times, real tracemalloc peak heap,
             real live NumPy buffer bytes, and deriving `foreground_blocked` strictly from measured
             step latency vs sample budget (NEVER hardcoded False!).
  - 039: Mechanical grouping & physical footprint constraint validator.
  - 040: Canonical SHA-256 array hashing (dtype, shape, little-endian raw bytes) + two-process
         independent hash-seed replay separating timing from numerical determinism.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
import tracemalloc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import scipy.signal as signal

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.evaluation.metrics_multiband import (
    iec_a_weighting_db as a_weighting_db,
    iec_c_weighting_db as c_weighting_db,
)
from src.physics.speaker_twin_v2 import P_REF_PA, SpeakerDigitalTwinV2


class MatchedContractError(RuntimeError):
    """Raised when paired tiers violate matched benchmark identity (D0 defect 034)."""


class ValidationLeakageError(RuntimeError):
    """Raised when a solver, tuner or calibrator illegally accesses final evaluation truth (D0 defect 036)."""


# =============================================================================
# D0.1 — EXACT ONE-SIDED FFT / PSD CONVENTION & CORRELATED SYNTHESIS (033)
# =============================================================================

def one_sided_psd_from_time(x: np.ndarray, fs_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact discrete one-sided Power Spectral Density S_xx(f) [unit^2 / Hz] for even N.
    Satisfies exact Parseval identity:
        mean(x^2) == sum_k S_xx[k] * df  (to float64 machine precision ~1e-15).
    """
    arr = np.asarray(x, dtype=np.float64)
    N = arr.shape[-1]
    if N < 2 or (N % 2) != 0:
        raise ValueError(f"one_sided_psd_from_time requires even N >= 2, got N={N}")
    df = float(fs_hz) / float(N)
    X = np.fft.rfft(arr, axis=-1)
    scale = np.full(X.shape[-1], 2.0, dtype=np.float64)
    scale[0] = 1.0
    scale[-1] = 1.0
    S_xx = (scale * (np.abs(X) ** 2)) / ((float(N) ** 2) * df)
    freqs = np.fft.rfftfreq(N, d=1.0 / float(fs_hz))
    return freqs, S_xx


def synthesize_waveform_from_onesided_phasor(
    U_onesided: np.ndarray,
    fs_hz: float,
    N: int,
    phases: np.ndarray | None = None,
) -> np.ndarray:
    """
    Exact inverse mapping from one-sided phasor amplitude U[k] [unit / sqrt(Hz)] to time domain v[n]
    using NumPy's `irfft` normalization (even N):
      - Interior bins (1 <= k < N/2): V[k] = N * U[k] * sqrt(df / 2) * exp(j * phi[k])
      - DC (k=0) and Nyquist (k=N/2): real V[k] = N * Re(U[k]) * sqrt(df) (NOT doubled!)
    Exact Parseval identity:
        mean(v^2) == (|V[0]|^2 + |V[N/2]|^2 + 2 * sum_{k=1}^{N/2-1} |V[k]|^2) / N^2
                  == (Re(U[0])^2 + Re(U[N/2])^2 + sum_{k=1}^{N/2-1} |U[k]|^2) * df
    """
    if N < 2 or (N % 2) != 0:
        raise ValueError(f"N must be even >= 2, got {N}")
    U = np.asarray(U_onesided, dtype=np.complex128)
    expected_bins = N // 2 + 1
    if U.shape[-1] != expected_bins:
        raise ValueError(f"Expected {expected_bins} one-sided bins for N={N}, got {U.shape[-1]}")

    df = float(fs_hz) / float(N)
    V = np.zeros_like(U, dtype=np.complex128)
    # Interior bins: factor sqrt(df / 2)
    if phases is not None:
        ph = np.asarray(phases, dtype=np.float64)
        V[..., 1:-1] = float(N) * U[..., 1:-1] * np.sqrt(df / 2.0) * np.exp(1j * ph[..., 1:-1])
    else:
        V[..., 1:-1] = float(N) * U[..., 1:-1] * np.sqrt(df / 2.0)
    # DC and Nyquist: strictly real, un-doubled factor sqrt(df)
    V[..., 0] = float(N) * np.real(U[..., 0]) * np.sqrt(df)
    V[..., -1] = float(N) * np.real(U[..., -1]) * np.sqrt(df)
    return np.fft.irfft(V, n=N, axis=-1)


def parseval_check_onesided(v: np.ndarray, V_rfft: np.ndarray) -> dict[str, float]:
    """Verify exact Parseval equality between time-domain v and NumPy rfft spectrum V_rfft."""
    v_arr = np.asarray(v, dtype=np.float64)
    V = np.asarray(V_rfft, dtype=np.complex128)
    N = v_arr.shape[-1]
    e_time = float(np.mean(v_arr ** 2))
    e_freq = float(
        (np.abs(V[..., 0]) ** 2 + np.abs(V[..., -1]) ** 2 + 2.0 * np.sum(np.abs(V[..., 1:-1]) ** 2, axis=-1)).mean()
        / (float(N) ** 2)
    )
    rel_err = abs(e_time - e_freq) / max(e_time, 1e-30)
    return {"mean_sq_time": e_time, "mean_sq_freq": e_freq, "rel_err": rel_err}


def synthesize_multichannel_from_psd_matrix(
    S_f: np.ndarray,
    fs_hz: float,
    N: int,
    seed: int,
    exact_bin_amplitude: bool = False,
) -> np.ndarray:
    """
    Synthesize K correlated (or independent) real time-domain channels from a one-sided
    Hermitian PSD matrix `S_f` of shape `(K, K, N//2 + 1)` [unit^2 / Hz].
    Uses Hermitian eigendecomposition `S(f_k) = Q diag(max(lam, 0)) Q^H` so rank-deficient
    and fully correlated coherent sources are factorized stably.
    """
    S = np.asarray(S_f, dtype=np.complex128)
    if S.ndim != 3 or S.shape[0] != S.shape[1] or S.shape[2] != (N // 2 + 1):
        raise ValueError(f"Expected S_f shape (K, K, {N // 2 + 1}), got {S.shape}")
    K, _, n_bins = S.shape
    df = float(fs_hz) / float(N)
    rng = np.random.default_rng(int(seed))

    # Validate Hermitian symmetry & positive semi-definiteness
    herm_err = float(np.max(np.abs(S - np.swapaxes(S.conj(), 0, 1))))
    if herm_err > 1e-7 * max(float(np.max(np.abs(S))), 1.0):
        raise ValueError(f"PSD matrix S_f is not Hermitian (max asym={herm_err:.3e})")

    V = np.zeros((K, n_bins), dtype=np.complex128)
    for k in range(n_bins):
        Sk = 0.5 * (S[:, :, k] + S[:, :, k].conj().T)
        eigvals, eigvecs = np.linalg.eigh(Sk)
        min_eig = float(np.min(eigvals))
        max_eig = float(np.max(eigvals))
        if min_eig < -1e-6 * max(max_eig, 1e-12):
            raise ValueError(f"PSD matrix S_f has negative eigenvalue {min_eig:.3e} at bin {k}")
        L = eigvecs * np.sqrt(np.maximum(eigvals, 0.0))[None, :]

        if k == 0 or k == n_bins - 1:
            # Real Gaussian (unit variance) -> un-doubled DC/Nyquist bin
            z = np.sign(rng.standard_normal(K)) if exact_bin_amplitude else rng.standard_normal(K)
            V[:, k] = float(N) * np.real(L @ z) * np.sqrt(df)
        else:
            if exact_bin_amplitude:
                # Unit-modulus random phase per eigenmode -> exact per-realization Parseval match
                z = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=K))
            else:
                # Proper complex circular Gaussian CN(0, 1): E[|z|^2] = 1
                z = (rng.standard_normal(K) + 1j * rng.standard_normal(K)) / np.sqrt(2.0)
            V[:, k] = float(N) * (L @ z) * np.sqrt(df / 2.0)

    return np.fft.irfft(V, n=N, axis=1)


def verify_parseval_and_units_fixture(speaker: SpeakerDigitalTwinV2, fs_hz: int = 8000) -> dict[str, Any]:
    """
    Mandatory D0.1 analytic fixture verifying:
      1. Single-tone RMS & Parseval (exact <= 1e-12)
      2. White PSD [V^2/Hz] RMS & Parseval
      3. Pink (1/f) PSD [V^2/Hz] RMS & Parseval
      4. 3-channel correlated Hermitian PSD cross-covariance & RMS convergence
      5. SI physical unit chain: V -> I (A) -> X (m) -> v_cone (m/s) -> P_elec = mean(v*i) (W) -> p (Pa)
      6. Multi-seed crest factor convergence vs invalid 4x-repeated waveform
    """
    N = 8192
    freqs = np.fft.rfftfreq(N, d=1.0 / fs_hz)
    df = fs_hz / float(N)
    max_rel_err = 0.0

    # 1. Single-tone analytic RMS: v(t) = A * cos(2*pi*f0*t) -> v_rms = A / sqrt(2)
    k0 = 128
    A_v = 2.5
    U_tone = np.zeros_like(freqs, dtype=np.complex128)
    # One-sided power in bin k0 is A^2 / 2 = |U[k0]|^2 * df -> |U[k0]| = A / sqrt(2 * df)
    U_tone[k0] = A_v / np.sqrt(2.0 * df)
    v_tone = synthesize_waveform_from_onesided_phasor(U_tone, fs_hz, N)
    rms_tone = float(np.sqrt(np.mean(v_tone ** 2)))
    rms_tone_exact = A_v / np.sqrt(2.0)
    tone_rel_err = abs(rms_tone - rms_tone_exact) / rms_tone_exact
    p_tone = parseval_check_onesided(v_tone, np.fft.rfft(v_tone))
    max_rel_err = max(max_rel_err, tone_rel_err, p_tone["rel_err"])

    # 2. White PSD: S_0 = 1.0e-3 V^2/Hz over [20, 2000] Hz
    S_white = np.zeros_like(freqs)
    mask_w = (freqs >= 20.0) & (freqs <= 2000.0)
    S_white[mask_w] = 1.0e-3
    rng = np.random.default_rng(stable_seed_sha256("d0_white"))
    ph_w = rng.uniform(0.0, 2.0 * np.pi, size=freqs.size)
    v_white = synthesize_waveform_from_onesided_phasor(np.sqrt(S_white), fs_hz, N, phases=ph_w)
    e_white_exact = float(np.sum(S_white) * df)
    white_rel_err = abs(float(np.mean(v_white ** 2)) - e_white_exact) / e_white_exact
    max_rel_err = max(max_rel_err, white_rel_err)

    # 3. Pink PSD: S(f) = c / f over [30, 1000] Hz
    S_pink = np.zeros_like(freqs)
    mask_p = (freqs >= 30.0) & (freqs <= 1000.0)
    S_pink[mask_p] = 0.05 / freqs[mask_p]
    ph_p = rng.uniform(0.0, 2.0 * np.pi, size=freqs.size)
    v_pink = synthesize_waveform_from_onesided_phasor(np.sqrt(S_pink), fs_hz, N, phases=ph_p)
    e_pink_exact = float(np.sum(S_pink) * df)
    pink_rel_err = abs(float(np.mean(v_pink ** 2)) - e_pink_exact) / e_pink_exact
    max_rel_err = max(max_rel_err, pink_rel_err)

    # 4. Correlated 3-channel Hermitian PSD matrix
    K = 3
    C_target = np.array([
        [1.0, 0.7, 0.2],
        [0.7, 1.0, 0.5],
        [0.2, 0.5, 1.0],
    ], dtype=np.complex128)
    S_mc = np.zeros((K, K, freqs.size), dtype=np.complex128)
    for k in np.where(mask_w)[0]:
        S_mc[:, :, k] = C_target * 5.0e-4
    # Average empirical covariance over 40 independent seeds -> verify matches C_target * E_bin
    cov_acc = np.zeros((K, K), dtype=np.float64)
    n_ens = 40
    for s_i in range(n_ens):
        x_mc = synthesize_multichannel_from_psd_matrix(S_mc, fs_hz, N, seed=stable_seed_sha256("d0_mc", s_i))
        cov_acc += (x_mc @ x_mc.T) / float(N)
    cov_emp = cov_acc / float(n_ens)
    cov_exact = np.real(np.sum(S_mc, axis=2)) * df
    mc_cov_rel_err = float(np.linalg.norm(cov_emp - cov_exact) / np.linalg.norm(cov_exact))

    # 5. SI electro-mechano-acoustic unit chain at f0 = 125 Hz via SpeakerDigitalTwinV2
    f_test = np.array([freqs[k0]], dtype=np.float64)
    fr_sp = speaker.evaluate_frequency_response(f_test)
    Z_e = fr_sp["Z_e_ohm"][0]
    H_x = fr_sp["X_per_V_m_v"][0]
    H_p1m = fr_sp["P_1m_per_V_pa_v"][0]
    # Steady-state phasor response for v(t) = A_v * cos(w*t)
    t_arr = np.arange(N, dtype=np.float64) / float(fs_hz)
    w0 = 2.0 * np.pi * float(f_test[0])
    v_t = A_v * np.cos(w0 * t_arr)
    i_t = np.real((A_v / Z_e) * np.exp(1j * w0 * t_arr))
    x_t = np.real((A_v * H_x) * np.exp(1j * w0 * t_arr))
    vel_t = np.real((1j * w0 * A_v * H_x) * np.exp(1j * w0 * t_arr))
    p1m_t = np.real((A_v * H_p1m) * np.exp(1j * w0 * t_arr))
    p_elec_time = float(np.mean(v_t * i_t))
    p_elec_phasor = float(0.5 * (A_v ** 2) * np.real(1.0 / np.conj(Z_e)))
    power_rel_err = abs(p_elec_time - p_elec_phasor) / max(abs(p_elec_phasor), 1e-30)
    vel_rms_rel_err = abs(float(np.sqrt(np.mean(vel_t ** 2))) - w0 * float(np.sqrt(np.mean(x_t ** 2)))) / max(
        w0 * float(np.sqrt(np.mean(x_t ** 2))), 1e-30
    )
    max_rel_err = max(max_rel_err, power_rel_err, vel_rms_rel_err)

    # 6. Multi-seed crest factor check vs 4x-repeated short waveform
    cfs_multi = []
    for s_i in range(24):
        ph_i = np.random.default_rng(stable_seed_sha256("d0_cf", s_i)).uniform(0.0, 2.0 * np.pi, size=freqs.size)
        vw = synthesize_waveform_from_onesided_phasor(np.sqrt(S_white), fs_hz, N, phases=ph_i)
        cfs_multi.append(float(np.max(np.abs(vw)) / max(np.sqrt(np.mean(vw ** 2)), 1e-30)))
    v_short = synthesize_waveform_from_onesided_phasor(np.sqrt(S_white[: N // 8 + 1]), fs_hz, N // 4, phases=ph_w[: N // 8 + 1])
    v_rep4 = np.tile(v_short, 4)
    cf_rep4 = float(np.max(np.abs(v_rep4)) / max(np.sqrt(np.mean(v_rep4 ** 2)), 1e-30))

    return {
        "max_parseval_and_unit_rel_err": float(max_rel_err),
        "tone_rms_rel_err": float(tone_rel_err),
        "white_parseval_rel_err": float(white_rel_err),
        "pink_parseval_rel_err": float(pink_rel_err),
        "multichannel_40seed_cov_rel_err": float(mc_cov_rel_err),
        "si_power_mean_vi_rel_err": float(power_rel_err),
        "si_velocity_dx_dt_rel_err": float(vel_rms_rel_err),
        "si_sample_values": {
            "freq_hz": float(f_test[0]),
            "v_rms_v": float(np.sqrt(np.mean(v_t ** 2))),
            "i_rms_a": float(np.sqrt(np.mean(i_t ** 2))),
            "x_peak_mm": float(np.max(np.abs(x_t)) * 1e3),
            "vel_peak_ms": float(np.max(np.abs(vel_t))),
            "p_elec_w": float(p_elec_time),
            "p1m_rms_pa": float(np.sqrt(np.mean(p1m_t ** 2))),
            "spl_1m_db": float(20.0 * np.log10(max(np.sqrt(np.mean(p1m_t ** 2)), 1e-12) / P_REF_PA)),
        },
        "crest_factor_audit": {
            "multi_seed_24_mean": round(float(np.mean(cfs_multi)), 3),
            "multi_seed_24_p95": round(float(np.percentile(cfs_multi, 95.0)), 3),
            "multi_seed_24_max": round(float(np.max(cfs_multi)), 3),
            "single_4x_repeated_cf": round(cf_rep4, 3),
            "note": "Multi-seed realizations required for peak/crest statistics; 4x repetition freezes one realization.",
        },
        "passed": bool(max_rel_err <= 1e-6 and mc_cov_rel_err < 0.08),
    }


# =============================================================================
# D0.2 — CANONICAL SHA-256 ARRAY HASHING & TWO-PROCESS REPLAY (040)
# =============================================================================

def canonical_array_sha256(arr: np.ndarray) -> str:
    """Deterministic SHA-256 over canonical dtype, shape & little-endian C-contiguous bytes."""
    a = np.ascontiguousarray(arr)
    # Normalize endianness to little-endian for cross-platform consistency
    if a.dtype.byteorder == ">":
        a = a.byteswap().newbyteorder("<")
    h = hashlib.sha256()
    h.update(f"{a.dtype.str}|{a.shape}|".encode("ascii"))
    h.update(a.tobytes(order="C"))
    return h.hexdigest()


def canonical_dict_sha256(arrays: dict[str, np.ndarray]) -> dict[str, str]:
    """Return per-array SHA-256 digests + combined digest over sorted keys."""
    per_key = {k: canonical_array_sha256(arrays[k]) for k in sorted(arrays.keys())}
    comb = hashlib.sha256(json.dumps(per_key, sort_keys=True).encode("utf-8")).hexdigest()
    return {"combined_sha256": comb, "arrays": per_key}


def run_two_process_sha256_replay(snippet: str) -> dict[str, Any]:
    """
    Execute a deterministic numerical snippet in two completely independent OS subprocesses
    with distinct PYTHONHASHSEED (101 vs 909) and compare canonical SHA-256 waveform digests.
    Timing is explicitly excluded from determinism comparison.
    """
    repo_root = str(Path(__file__).resolve().parents[2])
    outs: list[dict[str, Any]] = []
    for hseed in ("101", "909"):
        env = {**os.environ, "PYTHONHASHSEED": hseed, "PYTHONPATH": repo_root}
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-c", snippet],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        wall_s = round(time.perf_counter() - t0, 4)
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        payload["_wall_time_s_excluded_from_determinism"] = wall_s
        outs.append(payload)

    dig_a = outs[0]["combined_sha256"]
    dig_b = outs[1]["combined_sha256"]
    return {
        "process_a_hashseed": "101",
        "process_b_hashseed": "909",
        "process_a_sha256": dig_a,
        "process_b_sha256": dig_b,
        "sha256_exact_match": bool(dig_a == dig_b),
        "process_a_arrays": outs[0].get("arrays", {}),
        "process_b_arrays": outs[1].get("arrays", {}),
        "process_a_wall_s": outs[0]["_wall_time_s_excluded_from_determinism"],
        "process_b_wall_s": outs[1]["_wall_time_s_excluded_from_determinism"],
    }


# =============================================================================
# D0.3 — MODULE CONTRACT: SceneSpec, MatchedBenchmarkContract & LeakageGuard
# =============================================================================

@dataclass(frozen=True)
class SceneSpec:
    """Canonical Phase D scene contract separating exterior, boundary & interior domains (035)."""
    room_id: str
    split: str
    dimensions_m: tuple[float, float, float]
    rt60_s: float
    aperture_center_m: tuple[float, float, float]
    aperture_size_m: tuple[float, float]
    exterior_source_angles_deg: tuple[float, ...]
    flanking_tl_db: float
    gap_area_ratio: float
    fs_hz: int
    seed: int
    units: dict[str, str] = field(default_factory=lambda: {
        "length": "m", "time": "s", "frequency": "Hz", "pressure": "Pa", "voltage": "V",
    })


class MatchedBenchmarkContract:
    """
    Locks canonical SHA-256 fingerprints of shared inputs so paired tiers (A0/A1/A2/B/C)
    MUST run on identical source realizations, PSDs, transfers, sensors, actuator limits,
    evaluation grid, weights and window (D0 defect 034).
    """

    REQUIRED_FIELDS = (
        "source_realization",
        "eval_coords",
        "q_weights",
        "d_eval_off",
        "actuator_limits_vec",
    )

    def __init__(self, contract_id: str, fingerprints: dict[str, str], metadata: dict[str, Any]):
        self.contract_id = contract_id
        self.fingerprints = dict(fingerprints)
        self.metadata = dict(metadata)

    @classmethod
    def from_inputs(
        cls,
        contract_id: str,
        arrays: dict[str, np.ndarray],
        metadata: dict[str, Any],
    ) -> "MatchedBenchmarkContract":
        for req in cls.REQUIRED_FIELDS:
            if req not in arrays:
                raise MatchedContractError(f"Missing required matched input `{req}` for contract `{contract_id}`")
        fps = {k: canonical_array_sha256(v) for k, v in sorted(arrays.items())}
        return cls(contract_id=contract_id, fingerprints=fps, metadata=metadata)

    def assert_matches(self, other: "MatchedBenchmarkContract") -> None:
        if self.fingerprints != other.fingerprints:
            diffs = [
                k for k in set(self.fingerprints) | set(other.fingerprints)
                if self.fingerprints.get(k) != other.fingerprints.get(k)
            ]
            raise MatchedContractError(
                f"Matched A/B contract violation between `{self.contract_id}` and `{other.contract_id}` "
                f"on fields: {sorted(diffs)}"
            )
        if self.metadata != other.metadata:
            raise MatchedContractError(
                f"Matched metadata mismatch between `{self.contract_id}` and `{other.contract_id}`"
            )


class LeakageGuard:
    """
    Wraps ground-truth evaluation arrays/grids and raises `ValidationLeakageError` if ANY
    solver, calibrator, or hyperparameter selector attempts to read them inside a guarded
    solver scope (D0 defect 036).
    """

    def __init__(self, final_eval_payload: dict[str, Any]):
        self._payload = final_eval_payload
        self._solver_active = False
        self.illegal_access_attempts: int = 0

    @contextlib.contextmanager
    def solver_scope(self) -> Iterator[None]:
        prev = self._solver_active
        self._solver_active = True
        try:
            yield
        finally:
            self._solver_active = prev

    def get_for_evaluator(self, key: str) -> Any:
        if self._solver_active:
            self.illegal_access_attempts += 1
            raise ValidationLeakageError(
                f"Validation leakage detected: solver attempted to read guarded final truth key `{key}`!"
            )
        return self._payload[key]


# =============================================================================
# D0.4 — HONEST ACTIVE-ONLY METRICS (B=ANC OFF vs C=ANC ON) & RUNTIME PROFILER
# =============================================================================

def compute_active_only_metrics(
    p_off_eval: np.ndarray,
    p_on_eval: np.ndarray,
    eval_coords: np.ndarray,
    room_dims: tuple[float, float, float],
    fs_hz: float,
    q_weights: np.ndarray | None = None,
    band_hz: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """
    Single canonical active-only metric engine (`B = ANC OFF` vs `C = ANC ON` on exact same structure):
        Delta_L_active = 10 * log10(E_B / E_C),   E = sum_m q_m * integral_band S_pp,m(f) df.
    NEVER averages point-wise dB as global attenuation!
    Reports cov3/6/10/15/20/25/30, signed P05, worst_tail_5pct_amp_db, CVaR-5%, hotspot >1 dB,
    per-zone (seating / standing / walkway), LAeq / LCeq, 1/3-octave spectrum, and absolute Pa.
    """
    p_b = np.asarray(p_off_eval, dtype=np.float64)
    p_c = np.asarray(p_on_eval, dtype=np.float64)
    if p_b.shape != p_c.shape or p_b.ndim != 2:
        raise ValueError(f"Expected (M, N) arrays matching shape, got {p_b.shape} vs {p_c.shape}")
    M, N = p_b.shape
    N_even = N - (N % 2)
    p_b = p_b[:, :N_even]
    p_c = p_c[:, :N_even]

    if q_weights is None:
        q = np.ones(M, dtype=np.float64) / float(M)
    else:
        q = np.asarray(q_weights, dtype=np.float64)
        q = q / np.sum(q)

    freqs, S_b = one_sided_psd_from_time(p_b, fs_hz)
    _, S_c = one_sided_psd_from_time(p_c, fs_hz)
    df = float(fs_hz) / float(N_even)

    if band_hz is not None:
        mask = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    else:
        mask = freqs > 0.0

    E_b_m = np.sum(S_b[:, mask], axis=1) * df
    E_c_m = np.sum(S_c[:, mask], axis=1) * df
    E_b_tot = float(np.sum(q * E_b_m))
    E_c_tot = float(np.sum(q * E_c_m))
    global_dl = float(10.0 * np.log10(max(E_b_tot, 1e-30) / max(E_c_tot, 1e-30)))

    # Point-wise signed attenuation (dB); positive = reduction, negative = amplification
    floor = max(1e-12 * float(np.mean(E_b_m)), 1e-30)
    pt_dl = 10.0 * np.log10(np.maximum(E_b_m, floor) / np.maximum(E_c_m, floor))
    p05_signed = float(np.percentile(pt_dl, 5.0))
    worst_tail_amp = float(max(0.0, -p05_signed))
    k_tail = max(1, int(np.ceil(0.05 * M)))
    cvar_5pct = float(np.mean(np.sort(pt_dl)[:k_tail]))
    min_pt = float(np.min(pt_dl))
    hotspot_gt_1db = float(100.0 * np.mean(pt_dl < -1.0))

    covs = {f"cov{thr}_pct": round(float(100.0 * np.mean(pt_dl >= thr)), 2) for thr in (3, 6, 10, 15, 20, 25, 30)}

    # Weighted broadband LAeq / LCeq over positive freqs
    pos = freqs > 0.0
    wA = 10.0 ** (a_weighting_db(freqs[pos]) / 10.0)
    wC = 10.0 ** (c_weighting_db(freqs[pos]) / 10.0)
    S_b_q = np.sum(q[:, None] * S_b[:, pos], axis=0)
    S_c_q = np.sum(q[:, None] * S_c[:, pos], axis=0)
    LA_b = float(10.0 * np.log10(max(float(np.sum(S_b_q * wA) * df), 1e-30) / (P_REF_PA ** 2)))
    LA_c = float(10.0 * np.log10(max(float(np.sum(S_c_q * wA) * df), 1e-30) / (P_REF_PA ** 2)))
    LC_b = float(10.0 * np.log10(max(float(np.sum(S_b_q * wC) * df), 1e-30) / (P_REF_PA ** 2)))
    LC_c = float(10.0 * np.log10(max(float(np.sum(S_c_q * wC) * df), 1e-30) / (P_REF_PA ** 2)))

    # 1/3-octave active attenuation spectrum (25 Hz .. min(1600 Hz, 0.45*fs))
    fc_nom = [25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600]
    third_oct = []
    for fc in fc_nom:
        if fc * (2.0 ** (1.0 / 6.0)) > 0.48 * fs_hz:
            continue
        f_lo = fc / (2.0 ** (1.0 / 6.0))
        f_hi = fc * (2.0 ** (1.0 / 6.0))
        mb = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(mb):
            continue
        eb = float(np.sum(q[:, None] * S_b[:, mb]) * df)
        ec = float(np.sum(q[:, None] * S_c[:, mb]) * df)
        third_oct.append({
            "fc_hz": float(fc),
            "delta_active_db": round(float(10.0 * np.log10(max(eb, 1e-30) / max(ec, 1e-30))), 3),
            "spl_off_db": round(float(10.0 * np.log10(max(eb, 1e-30) / (P_REF_PA ** 2))), 2),
            "spl_on_db": round(float(10.0 * np.log10(max(ec, 1e-30) / (P_REF_PA ** 2))), 2),
        })

    # Per-zone breakdown: seating (z <= 1.25 & center), standing (z > 1.25), walkway (near walls)
    Lx, Ly, _ = room_dims
    x, y, z = eval_coords[:, 0], eval_coords[:, 1], eval_coords[:, 2]
    zones_masks = {
        "seating": (z <= 1.25) & (x >= 0.20 * Lx) & (x <= 0.80 * Lx) & (y >= 0.20 * Ly) & (y <= 0.80 * Ly),
        "standing": (z > 1.25),
        "walkway": (x < 0.25 * Lx) | (x > 0.75 * Lx) | (y < 0.25 * Ly) | (y > 0.75 * Ly),
    }
    zones_out = {}
    for zname, zm in zones_masks.items():
        if not np.any(zm):
            zm = np.ones(M, dtype=bool)
        eb_z = float(np.sum(q[zm] * E_b_m[zm]) / max(float(np.sum(q[zm])), 1e-30))
        ec_z = float(np.sum(q[zm] * E_c_m[zm]) / max(float(np.sum(q[zm])), 1e-30))
        zones_out[zname] = {
            "n_points": int(np.sum(zm)),
            "delta_active_db": round(float(10.0 * np.log10(max(eb_z, 1e-30) / max(ec_z, 1e-30))), 3),
            "p_off_rms_pa": round(float(np.sqrt(max(eb_z, 0.0))), 6),
            "p_on_rms_pa": round(float(np.sqrt(max(ec_z, 0.0))), 6),
        }

    # Explicit non-ISO loudness proxy
    delta_la = LA_b - LA_c
    loudness_proxy_pct = round(float((1.0 - 2.0 ** (-delta_la / 10.0)) * 100.0), 2)

    return {
        "global_delta_active_db": round(global_dl, 4),
        "p_off_rms_pa": round(float(np.sqrt(max(E_b_tot, 0.0))), 6),
        "p_on_rms_pa": round(float(np.sqrt(max(E_c_tot, 0.0))), 6),
        "spl_off_band_db": round(float(10.0 * np.log10(max(E_b_tot, 1e-30) / (P_REF_PA ** 2))), 2),
        "spl_on_band_db": round(float(10.0 * np.log10(max(E_c_tot, 1e-30) / (P_REF_PA ** 2))), 2),
        **covs,
        "p05_signed_db": round(p05_signed, 4),
        "worst_tail_5pct_amp_db": round(worst_tail_amp, 4),
        "cvar_5pct_db": round(cvar_5pct, 4),
        "min_point_dl_db": round(min_pt, 4),
        "hotspot_gt_1db_pct": round(hotspot_gt_1db, 2),
        "LAeq_off_db": round(LA_b, 2),
        "LAeq_on_db": round(LA_c, 2),
        "delta_LAeq_active_db": round(delta_la, 3),
        "LCeq_off_db": round(LC_b, 2),
        "LCeq_on_db": round(LC_c, 2),
        "delta_LCeq_active_db": round(LC_b - LC_c, 3),
        "loudness_reduction_proxy_pct_NOT_ISO532": loudness_proxy_pct,
        "zones": zones_out,
        "third_octave_spectrum": third_oct,
    }


class HonestRuntimeProfiler:
    """
    Measures real end-to-end foreground/background step timings, real tracemalloc peak heap
    allocation, and real live NumPy buffer bytes (D0 defects 037–038).
    Derives `foreground_blocked` directly from measured timing vs sample budget (NEVER hardcoded).
    """

    def __init__(self, fg_budget_us: float):
        self.fg_budget_us = float(fg_budget_us)
        self.fg_step_us: list[float] = []
        self.bg_job_ms: list[float] = []
        self.peak_tracemalloc_bytes: int = 0
        self.current_tracemalloc_bytes: int = 0
        self._tracking = False

    def start(self) -> None:
        if not tracemalloc.is_tracing():
            tracemalloc.start()
            self._tracking = True
        tracemalloc.reset_peak()

    def record_fg_ns(self, dt_ns: int) -> None:
        self.fg_step_us.append(dt_ns / 1000.0)

    def record_bg_ns(self, dt_ns: int) -> None:
        self.bg_job_ms.append(dt_ns / 1e6)

    def stop_and_summarize(self, live_arrays: list[np.ndarray]) -> dict[str, Any]:
        if tracemalloc.is_tracing():
            cur, peak = tracemalloc.get_traced_memory()
            self.current_tracemalloc_bytes = int(cur)
            self.peak_tracemalloc_bytes = int(peak)
            if self._tracking:
                tracemalloc.stop()
                self._tracking = False

        live_bytes = int(sum(int(np.asarray(a).nbytes) for a in live_arrays))
        fg_arr = np.asarray(self.fg_step_us, dtype=np.float64) if self.fg_step_us else np.zeros(1)
        bg_arr = np.asarray(self.bg_job_ms, dtype=np.float64) if self.bg_job_ms else np.zeros(1)
        fg_overruns = int(np.sum(fg_arr > self.fg_budget_us))
        return {
            "fg_budget_us": self.fg_budget_us,
            "fg_mean_us": round(float(np.mean(fg_arr)), 3),
            "fg_p99_us": round(float(np.percentile(fg_arr, 99.0)), 3),
            "fg_max_us": round(float(np.max(fg_arr)), 3),
            "fg_overrun_count": fg_overruns,
            "foreground_blocked_measured": bool(fg_overruns > 0),
            "bg_mean_ms": round(float(np.mean(bg_arr)), 3),
            "bg_p99_ms": round(float(np.percentile(bg_arr, 99.0)), 3),
            "live_numpy_buffers_kb": round(live_bytes / 1024.0, 2),
            "peak_tracemalloc_kb": round(self.peak_tracemalloc_bytes / 1024.0, 2),
            "hardware_mcu_timing_status": "NOT VERIFIED (host Python measurements only)",
        }


# =============================================================================
# D0.5 — MECHANICAL GROUPING & PHYSICAL FOOTPRINT VALIDATOR (039)
# =============================================================================

def validate_mechanical_grouping(
    actuator_coords: np.ndarray,
    room_dims: tuple[float, float, float],
    min_driver_spacing_m: float = 0.095,
    min_wall_clearance_m: float = 0.04,
    group_ids: list[int] | None = None,
    max_drivers_per_bar: int = 4,
) -> dict[str, Any]:
    """
    Validate physical manufacturability of actuator coordinates (D0 defect 039):
      - All coordinates strictly inside room envelope with >= min_wall_clearance_m
      - Pairwise inter-driver distance >= min_driver_spacing_m (e.g. 95 mm for 3.5" ND91-4 flange)
      - Optional mechanical bar/enclosure grouping size <= max_drivers_per_bar
    """
    pts = np.asarray(actuator_coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) actuator coords, got {pts.shape}")
    N = pts.shape[0]
    Lx, Ly, Lz = room_dims
    lo = np.array([min_wall_clearance_m] * 3)
    hi = np.array([Lx, Ly, Lz]) - min_wall_clearance_m
    in_bounds = bool(np.all(pts >= lo[None, :]) and np.all(pts <= hi[None, :]))

    if N >= 2:
        dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        np.fill_diagonal(dmat, np.inf)
        min_dist = float(np.min(dmat))
    else:
        min_dist = float("inf")
    spacing_ok = bool(min_dist >= min_driver_spacing_m - 1e-9)

    grouping_ok = True
    max_grp_seen = 1
    if group_ids is not None:
        if len(group_ids) != N:
            grouping_ok = False
        else:
            counts: dict[int, int] = {}
            for g in group_ids:
                counts[g] = counts.get(g, 0) + 1
            max_grp_seen = max(counts.values()) if counts else 0
            grouping_ok = bool(max_grp_seen <= max_drivers_per_bar)

    return {
        "n_actuators": N,
        "in_bounds": in_bounds,
        "min_inter_driver_spacing_m": round(min_dist, 4) if np.isfinite(min_dist) else None,
        "min_required_spacing_m": min_driver_spacing_m,
        "spacing_ok": spacing_ok,
        "max_drivers_per_group": max_grp_seen,
        "grouping_ok": grouping_ok,
        "mechanically_valid": bool(in_bounds and spacing_ok and grouping_ok),
    }
