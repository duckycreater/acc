"""
reporting_schema.py
Phase F (F0) — Standard Result Row Schema (SPEC §2.6), Benchmark Tier Separation (BUG-060/061),
Linear-Energy Matched A/B/C Metrics Wrapper, and Checkpoint Provenance Validator.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.active_metrics_d1 import (
    D1_ALL_BANDS,
    compute_unclipped_eta,
    evaluate_multiband_active_metrics,
)
from src.evaluation.matched_benchmark import one_sided_psd_from_time


class BenchmarkTier(str, Enum):
    """Strictly disjoint benchmark tiers (BUG-060)."""

    TIER_O_ORACLE_BOUND = "TIER_O_ORACLE_BOUND"
    TIER_S_OFFLINE_SIM = "TIER_S_OFFLINE_SIM"
    TIER_CL_CLOSED_LOOP = "TIER_CL_CLOSED_LOOP"
    TIER_A_ACOUSTIC_FIXTURE = "TIER_A_ACOUSTIC_FIXTURE"


ALLOWED_EXECUTION_STATUSES: frozenset[str] = frozenset(
    {"PASS", "FAIL", "NOT_TESTED", "NOT_VERIFIED", "INVALID", "NOT_APPLICABLE"}
)

ALLOWED_PERMITTED_CONCLUSIONS: tuple[str, ...] = (
    "GO",
    "HOLD",
    "PIVOT_ARCHITECTURE",
    "INSUFFICIENT_OBSERVABILITY",
    "INSUFFICIENT_CONTROLLABILITY",
    "CAUSALITY_LIMITED",
    "ACTUATOR_AUTHORITY_LIMITED",
    "NUMERICALLY_INVALID",
    "PHYSICALLY_UNVERIFIED",
    "COMPUTATION_LIMITED",
    "CONDITIONAL_FEASIBILITY",
)


@dataclass(frozen=True)
class OracleScopeMetadata:
    """
    Mandatory parameterization scope for `TIER_O_ORACLE_BOUND` rows (BUG-061).
    Prevents claiming a finite-window / fixed-grid Oracle bound as universal across
    unmodeled architectures or larger sensor/actuator configurations.
    """

    grid_name: str
    n_eval_points: int
    fir_len_taps: int
    lookahead_taps: int
    n_channels: int
    n_refs: int
    reg_rel: float
    sensor_assumptions: str
    scope_note: str = "Finite parameterized Oracle upper bound; NOT universal across unmodeled architectures."

    def validate(self) -> list[str]:
        errs: list[str] = []
        if not self.grid_name.strip():
            errs.append("OracleScopeMetadata.grid_name must be non-empty")
        if self.n_eval_points <= 0 or self.n_channels <= 0:
            errs.append("OracleScopeMetadata.n_eval_points and n_channels must be > 0")
        if self.fir_len_taps < 0 or self.lookahead_taps < 0:
            errs.append("OracleScopeMetadata.fir_len_taps and lookahead_taps must be >= 0")
        if not math.isfinite(self.reg_rel) or self.reg_rel < 0.0:
            errs.append("OracleScopeMetadata.reg_rel must be finite and >= 0")
        if not self.sensor_assumptions.strip():
            errs.append("OracleScopeMetadata.sensor_assumptions must be non-empty")
        return errs


@dataclass
class StandardResultRow:
    """Mandatory Phase F Result Row matching SPEC §2.6."""

    # Provenance & Identity
    architecture_id: str
    physical_model_version: str
    controller_version: str
    benchmark_tier: str
    dataset_split: str
    room_id: str
    disturbance_realization_id: str
    disturbance_sha256: str
    solver_config_id: str
    evaluation_protocol_version: str
    git_commit_sha: str
    execution_status: str

    # Band & Broadband Acoustic Metrics
    band_hz: str
    delta_active_global_db: float
    delta_active_median_db: float
    delta_active_p05_db: float
    delta_active_p50_db: float
    delta_active_p95_db: float
    delta_passive_A_to_B_db: float
    delta_total_A_to_C_db: float
    cov_3db_pct: float
    cov_6db_pct: float
    cov_10db_pct: float
    cov_15db_pct: float
    cov_20db_pct: float
    cov_25db_pct: float
    cov_30db_pct: float
    residual_rms_pa: float
    baseline_B_rms_pa: float
    LAeq_B_db: float
    LAeq_C_db: float
    delta_LAeq_active_db: float
    LCeq_B_db: float
    LCeq_C_db: float
    delta_LCeq_active_db: float
    band_energy_B_pa2: float
    band_energy_C_pa2: float

    # Spatial Tail & Oracle Retention
    worst_p05_amp_db: float
    cvar_5pct_db: float
    hotspot_gt_1db_pct: float
    max_hotspot_cluster_pct: float
    max_hotspot_amp_db: float
    oracle_retention_eta_pct: float | None
    eta_denominator_valid: bool

    # Source-Specific & Desired Sound
    atten_ext_airborne_db: float
    atten_flanking_db: float
    atten_interior_noise_db: float
    desired_sound_attenuation_db: float
    desired_sound_distortion_nmse_db: float
    speech_band_preservation_pct: float

    # Actuator SI & Numerical Uncertainty
    max_v_peak_v: float
    max_x_peak_mm: float
    max_p_active_w: float
    max_p_window_025s_w: float
    within_full_episode_si_bounds: bool
    si_feasibility_status: str
    numerical_uncertainty_db: float
    solver_normal_rel_residual: float

    # Optional explicit Oracle parameterization scope (REQUIRED for TIER_O_ORACLE_BOUND)
    oracle_scope: OracleScopeMetadata | None = None

    def validate(self) -> list[str]:
        """Validate schema completeness, tier/status enums, A/B/C identity, and finiteness."""
        errors: list[str] = []

        required_strs = (
            "architecture_id",
            "physical_model_version",
            "controller_version",
            "benchmark_tier",
            "dataset_split",
            "room_id",
            "disturbance_realization_id",
            "disturbance_sha256",
            "solver_config_id",
            "evaluation_protocol_version",
            "git_commit_sha",
            "execution_status",
            "band_hz",
            "si_feasibility_status",
        )
        for field_name in required_strs:
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"Field `{field_name}` must be a non-empty string")

        try:
            tier_enum = BenchmarkTier(self.benchmark_tier)
        except ValueError:
            errors.append(
                f"Invalid benchmark_tier={self.benchmark_tier!r}; must be one of {[t.value for t in BenchmarkTier]}"
            )
            tier_enum = None

        if self.execution_status not in ALLOWED_EXECUTION_STATUSES:
            errors.append(
                f"Invalid execution_status={self.execution_status!r}; must be one of {sorted(ALLOWED_EXECUTION_STATUSES)}"
            )

        if tier_enum == BenchmarkTier.TIER_O_ORACLE_BOUND:
            if self.oracle_scope is None:
                errors.append("BUG-061 guard: TIER_O_ORACLE_BOUND row requires explicit `oracle_scope` metadata")
            else:
                errors.extend(self.oracle_scope.validate())

        numeric_fields = (
            "delta_active_global_db",
            "delta_active_median_db",
            "delta_active_p05_db",
            "delta_active_p50_db",
            "delta_active_p95_db",
            "delta_passive_A_to_B_db",
            "delta_total_A_to_C_db",
            "cov_3db_pct",
            "cov_6db_pct",
            "cov_10db_pct",
            "cov_15db_pct",
            "cov_20db_pct",
            "cov_25db_pct",
            "cov_30db_pct",
            "residual_rms_pa",
            "baseline_B_rms_pa",
            "LAeq_B_db",
            "LAeq_C_db",
            "delta_LAeq_active_db",
            "LCeq_B_db",
            "LCeq_C_db",
            "delta_LCeq_active_db",
            "band_energy_B_pa2",
            "band_energy_C_pa2",
            "worst_p05_amp_db",
            "cvar_5pct_db",
            "hotspot_gt_1db_pct",
            "max_hotspot_cluster_pct",
            "max_hotspot_amp_db",
            "atten_ext_airborne_db",
            "atten_flanking_db",
            "atten_interior_noise_db",
            "desired_sound_attenuation_db",
            "desired_sound_distortion_nmse_db",
            "speech_band_preservation_pct",
            "max_v_peak_v",
            "max_x_peak_mm",
            "max_p_active_w",
            "max_p_window_025s_w",
            "numerical_uncertainty_db",
            "solver_normal_rel_residual",
        )
        for nf in numeric_fields:
            val = getattr(self, nf)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                errors.append(f"Numeric field `{nf}` must be finite float, got {val!r}")

        if self.eta_denominator_valid:
            if self.oracle_retention_eta_pct is None or not math.isfinite(float(self.oracle_retention_eta_pct)):
                errors.append("`oracle_retention_eta_pct` must be finite when `eta_denominator_valid` is True")

        if all(
            isinstance(getattr(self, k), (int, float)) and math.isfinite(float(getattr(self, k)))
            for k in ("delta_total_A_to_C_db", "delta_passive_A_to_B_db", "delta_active_global_db")
        ):
            diff = abs(
                float(self.delta_total_A_to_C_db)
                - (float(self.delta_passive_A_to_B_db) + float(self.delta_active_global_db))
            )
            if diff > 1e-2:
                errors.append(
                    f"Matched A/B/C identity violated: delta_total ({self.delta_total_A_to_C_db}) != "
                    f"delta_passive ({self.delta_passive_A_to_B_db}) + delta_active ({self.delta_active_global_db})"
                )

        return errors

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.oracle_scope is not None:
            d["oracle_scope"] = asdict(self.oracle_scope)
        return d


def compute_linear_energy_abc_metrics(
    p_orig_A: np.ndarray,
    p_off_B: np.ndarray,
    p_on_C: np.ndarray,
    eval_coords: np.ndarray,
    room_dims: tuple[float, float, float],
    fs_hz: float,
    q_weights: np.ndarray | None = None,
    near_zero_floor_ratio: float = 1e-10,
    oracle_a1_bands_db: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Canonical Phase F linear-energy A/B/C active-only metrics wrapper.
    Never credits passive attenuation (A -> B) toward active attenuation (B -> C),
    and never averages point-wise dB as global attenuation.
    """
    pa = np.asarray(p_orig_A, dtype=np.float64)
    pb = np.asarray(p_off_B, dtype=np.float64)
    pc = np.asarray(p_on_C, dtype=np.float64)
    if pa.shape != pb.shape or pb.shape != pc.shape or pb.ndim != 2:
        raise ValueError(f"Expected matching (M, N) arrays for A/B/C, got {pa.shape}, {pb.shape}, {pc.shape}")

    M, N = pb.shape
    N_even = N - (N % 2)
    pa = pa[:, :N_even]
    pb = pb[:, :N_even]
    pc = pc[:, :N_even]
    if q_weights is None:
        q = np.ones(M, dtype=np.float64) / float(M)
    else:
        q = np.asarray(q_weights, dtype=np.float64)
        q = q / np.sum(q)

    base = evaluate_multiband_active_metrics(
        p_off_B=pb,
        p_on_C=pc,
        eval_coords=eval_coords,
        room_dims=room_dims,
        fs_hz=fs_hz,
        q_weights=q,
        p_orig_A=pa,
        near_zero_floor_ratio=near_zero_floor_ratio,
    )

    freqs, Sb = one_sided_psd_from_time(pb, fs_hz)
    _, Sc = one_sided_psd_from_time(pc, fs_hz)
    df = float(fs_hz) / float(N_even)

    enriched_bands: dict[str, dict[str, Any]] = {}
    for b_name, f_lo, f_hi, _ in D1_ALL_BANDS:
        if b_name not in base["bands"]:
            continue
        b_dict = dict(base["bands"][b_name])
        mb = (freqs >= f_lo) & (freqs <= f_hi)
        Eb_m = np.sum(Sb[:, mb], axis=1) * df
        Ec_m = np.sum(Sc[:, mb], axis=1) * df
        Eb_tot = float(np.sum(q * Eb_m))
        Ec_tot = float(np.sum(q * Ec_m))
        floor_e = max(near_zero_floor_ratio * float(np.mean(Eb_m)), 1e-30)
        pt_dl = 10.0 * np.log10(np.maximum(Eb_m, floor_e) / np.maximum(Ec_m, floor_e))

        eta_info = (
            compute_unclipped_eta(b_dict["delta_active_db"], float(oracle_a1_bands_db[b_name]))
            if (oracle_a1_bands_db is not None and b_name in oracle_a1_bands_db)
            else {"eta_pct": None, "valid_denominator": False, "reason": "no_oracle_a1_supplied"}
        )

        enriched_bands[b_name] = {
            **b_dict,
            "delta_active_global_db": b_dict["delta_active_db"],
            "delta_active_median_db": round(float(np.median(pt_dl)), 4),
            "delta_active_p05_db": round(float(np.percentile(pt_dl, 5.0)), 4),
            "delta_active_p50_db": round(float(np.percentile(pt_dl, 50.0)), 4),
            "delta_active_p95_db": round(float(np.percentile(pt_dl, 95.0)), 4),
            "max_hotspot_amp_db": round(float(max(0.0, -float(np.min(pt_dl)))), 4),
            "band_energy_B_pa2": Eb_tot,
            "band_energy_C_pa2": Ec_tot,
            "oracle_retention_eta_pct": eta_info["eta_pct"],
            "eta_denominator_valid": bool(eta_info["valid_denominator"]),
            "eta_reason": eta_info["reason"],
        }

    return {
        "bands": enriched_bands,
        "broadband": dict(base["broadband"]),
    }


@dataclass(frozen=True)
class CheckpointProvenance:
    """Mandatory 5-tuple provenance key for all Phase F jsonl checkpoints (SPEC §1.3)."""

    git_commit_sha: str
    config_sha256: str
    room_id: str
    arch_id: str
    seed: int

    def key_tuple(self) -> tuple[str, str, str, str, int]:
        return (self.git_commit_sha, self.config_sha256, self.room_id, self.arch_id, int(self.seed))


def validate_checkpoint_record(
    record: dict[str, Any],
    *,
    expected_git_commit_sha: str | None = None,
    expected_config_sha256: str | None = None,
) -> tuple[bool, str]:
    """
    Validate that a jsonl checkpoint record carries all 5 provenance keys
    `(git_commit_sha, config_sha256, room_id, arch_id, seed)` and is not stale.
    """
    required = ("git_commit_sha", "config_sha256", "room_id", "arch_id", "seed")
    for k in required:
        if k not in record or record[k] is None or (isinstance(record[k], str) and not record[k].strip()):
            return False, f"missing_provenance_key:{k}"
    if isinstance(record["seed"], bool) or not isinstance(record["seed"], int):
        return False, "invalid_seed_type"
    if expected_git_commit_sha is not None and record["git_commit_sha"] != expected_git_commit_sha:
        return False, "stale_git_commit_sha"
    if expected_config_sha256 is not None and record["config_sha256"] != expected_config_sha256:
        return False, "stale_config_sha256"
    return True, "ok"


def filter_valid_checkpoints(
    jsonl_path: str | Path,
    *,
    expected_git_commit_sha: str,
    expected_config_sha256: str,
) -> tuple[dict[tuple[str, str, str, str, int], dict[str, Any]], int]:
    """
    Load valid checkpoint records keyed by `(git_commit_sha, config_sha256, room_id, arch_id, seed)`,
    automatically invalidating/skipping any stale or malformed entries.
    """
    p = Path(jsonl_path)
    valid: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    stale_count = 0
    if not p.exists():
        return valid, stale_count

    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            stale_count += 1
            continue
        if not isinstance(rec, dict):
            stale_count += 1
            continue
        ok, _ = validate_checkpoint_record(
            rec,
            expected_git_commit_sha=expected_git_commit_sha,
            expected_config_sha256=expected_config_sha256,
        )
        if not ok:
            stale_count += 1
            continue
        prov = CheckpointProvenance(
            git_commit_sha=str(rec["git_commit_sha"]),
            config_sha256=str(rec["config_sha256"]),
            room_id=str(rec["room_id"]),
            arch_id=str(rec["arch_id"]),
            seed=int(rec["seed"]),
        )
        valid[prov.key_tuple()] = rec
    return valid, stale_count
