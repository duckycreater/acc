"""
pro3_protocol_audit.py
Phase F (M3 / Integrity) — AirPods Pro 3 Active-Only Benchmark Protocol Audit,
Published Literature Verification, Three-State Fixture Validator, and Ear-Canal vs Room Physics Analysis.

Contracts:
  - Strictly retains `PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED` (`DependencyStatus.NOT_VERIFIED`)
    unless verified raw SHA-256 3-state open/OFF/ON fixture data satisfying all protocol criteria exists.
  - Zero physical testing performed (simulation & protocol audit only).
  - Zero hardcoded Windows drive/user path literals.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.matched_benchmark import one_sided_psd_from_time
from src.phase_f.integrity.dependency_graph import DependencyStatus
from src.phase_f.integrity.reporting_schema import BenchmarkTier
from src.physics.modal_solver import SPEED_OF_SOUND_DEFAULT

REPO_ROOT: Path = Path(__file__).resolve().parents[3]

PRO3_ACTIVE_ONLY_STATUS: str = "PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED"

PHASE_F_PRO3_BANDS: tuple[tuple[str, float, float, bool], ...] = (
    ("20-30", 20.0, 30.0, True),
    ("30-80", 30.0, 80.0, False),
    ("80-250", 80.0, 250.0, False),
    ("250-500", 250.0, 500.0, False),
    ("500-1000", 500.0, 1000.0, False),
    ("1000-2000", 1000.0, 2000.0, True),
)

IEC_ONE_THIRD_OCTAVE_CENTERS_HZ: tuple[float, ...] = (
    25.0,
    31.5,
    40.0,
    50.0,
    63.0,
    80.0,
    100.0,
    125.0,
    160.0,
    200.0,
    250.0,
    315.0,
    400.0,
    500.0,
    630.0,
    800.0,
    1000.0,
    1250.0,
    1600.0,
    2000.0,
)

PRO3_PROTOCOL_CRITERIA: dict[str, Any] = {
    "min_diffuse_loudspeakers": 4,
    "max_chamber_uniformity_db": 1.5,
    "require_multi_azimuth_plane_wave_check": True,
    "min_refits": 5,
    "max_refit_passive_std_50_200hz_db": 2.0,
    "min_active_only_snr_db": 15.0,
    "snr_check_band_hz": [30.0, 1000.0],
    "require_three_state_open_off_on": True,
    "require_unweighted_linear_energy_bands": True,
    "require_one_third_octave_spectrum": True,
    "require_sha256_manifest": True,
}


@dataclass(frozen=True)
class PublishedSourceEvidence:
    """Structured audit record for published third-party AirPods Pro 3 fixture claims."""

    source_id: str
    publisher: str
    fixture_type: str
    reported_passive_summary: str
    reported_total_anc_summary: str
    has_raw_wav_sha256: bool
    has_three_state_open_off_on_separation: bool
    has_multi_refit_ci: bool
    has_snr_floor_mask: bool
    has_diffuse_vs_planewave_check: bool
    has_unweighted_4band_energy: bool
    has_digital_provenance_manifest: bool
    notes: str = ""

    def missing_requirements(self) -> list[str]:
        checks = {
            "raw_wav_sha256": self.has_raw_wav_sha256,
            "three_state_open_off_on_separation": self.has_three_state_open_off_on_separation,
            "multi_refit_ge5_ci_and_seal_log": self.has_multi_refit_ci,
            "active_only_snr_ge15db_floor_mask": self.has_snr_floor_mask,
            "diffuse_vs_planewave_incidence_check": self.has_diffuse_vs_planewave_check,
            "unweighted_linear_energy_4band_table": self.has_unweighted_4band_energy,
            "digital_provenance_sha256_manifest": self.has_digital_provenance_manifest,
        }
        return [k for k, ok in checks.items() if not ok]

    def is_protocol_compliant(self) -> bool:
        return len(self.missing_requirements()) == 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["missing_requirements"] = self.missing_requirements()
        d["protocol_compliant"] = self.is_protocol_compliant()
        return d


def default_published_pro3_sources() -> list[PublishedSourceEvidence]:
    """
    Catalog of independent published AirPods Pro 3 evaluations audited against
    `docs/pro3_active_only_benchmark_protocol.md` (without physical testing).
    """
    return [
        PublishedSourceEvidence(
            source_id="PUB_SOUNDGUYS_BK5128",
            publisher="SoundGuys",
            fixture_type="Bruel & Kjaer Type 5128 HATS (IEC 60318-4/-7 compliant)",
            reported_passive_summary="~0-10 dB (<200 Hz), ~10-20 dB (200-2000 Hz), ~30-40 dB (>2 kHz) with foam-infused silicone tips",
            reported_total_anc_summary="~30-40 dB (<300 Hz), ~35-40 dB (300-2000 Hz), ~40 dB (~90% perceived loudness reduction) combined total",
            has_raw_wav_sha256=False,
            has_three_state_open_off_on_separation=False,
            has_multi_refit_ci=False,
            has_snr_floor_mask=False,
            has_diffuse_vs_planewave_check=False,
            has_unweighted_4band_energy=False,
            has_digital_provenance_manifest=False,
            notes="Reports combined ANC ON isolation curves and Acoustic Seal Test fit guidance; lacks raw SHA-256 3-state open/OFF/ON waveforms and linear-energy active-only band separation.",
        ),
        PublishedSourceEvidence(
            source_id="PUB_RTINGS_HATS_ANC",
            publisher="RTINGS",
            fixture_type="HATS / IEC 60318-4 ear simulator",
            reported_passive_summary="Passive attenuation concentrated above ~200 Hz (~10-20 dB mid, ~30-40 dB high)",
            reported_total_anc_summary="~30-40 dB low/mid combined attenuation; ~40 dB overall broadband reduction",
            has_raw_wav_sha256=False,
            has_three_state_open_off_on_separation=False,
            has_multi_refit_ci=False,
            has_snr_floor_mask=False,
            has_diffuse_vs_planewave_check=False,
            has_unweighted_4band_energy=False,
            has_digital_provenance_manifest=False,
            notes="Publishes summary bass/mid/treble attenuation charts rather than raw SHA-256 3-state time series, multi-refit seal variance, or >=15 dB self-noise SNR floor masks.",
        ),
        PublishedSourceEvidence(
            source_id="PUB_IN_EAR_ACTIVE_ONLY_GAP",
            publisher="Phase F Literature & Fixture Audit",
            fixture_type="IEC 60318-4 / B&K 5128 generic published summaries",
            reported_passive_summary="Passive seal dominates >=1 kHz; low-frequency (<200 Hz) passive isolation depends heavily on airtight seal",
            reported_total_anc_summary="Combined total ~30-40 dB cannot be attributed purely to active-only Delta_active without matched State 1 (ANC OFF) baseline",
            has_raw_wav_sha256=False,
            has_three_state_open_off_on_separation=False,
            has_multi_refit_ci=False,
            has_snr_floor_mask=False,
            has_diffuse_vs_planewave_check=False,
            has_unweighted_4band_energy=False,
            has_digital_provenance_manifest=False,
            notes="No public dataset provides SHA-256-verified 3-state open/OFF/ON fixture recordings matching Phase F linear-energy bands.",
        ),
    ]


def audit_published_pro3_claims(
    sources: list[PublishedSourceEvidence] | None = None,
) -> dict[str, Any]:
    """
    Audit published third-party AirPods Pro 3 evaluations against the Phase F protocol.
    Never defaults to PASS or VERIFIED when raw 3-state SHA-256 fixture data is absent.
    """
    items = sources if sources is not None else default_published_pro3_sources()
    audited = [s.to_dict() for s in items]
    compliant_count = sum(1 for item in audited if item["protocol_compliant"])
    verified = len(audited) > 0 and compliant_count > 0

    dep_status = DependencyStatus.PASS if verified else DependencyStatus.NOT_VERIFIED
    return {
        "schema_version": "5.0.0",
        "benchmark_tier": BenchmarkTier.TIER_A_ACOUSTIC_FIXTURE.value,
        "pro3_benchmark_status": (
            "PRO3_ACTIVE_ONLY_BENCHMARK = VERIFIED" if verified else PRO3_ACTIVE_ONLY_STATUS
        ),
        "dependency_status": dep_status.value,
        "n_sources_audited": len(audited),
        "n_protocol_compliant_sources": compliant_count,
        "north_star_target_status_label": (
            "NORTH_STAR_TARGET_PRO3_VERIFIED"
            if verified
            else "NORTH_STAR_TARGET_PRO3_NOT_VERIFIED"
        ),
        "sources": audited,
        "verdict_rationale": (
            "Verified independent 3-state SHA-256 fixture dataset satisfies protocol."
            if verified
            else (
                "Published SoundGuys / RTINGS / B&K 5128 evaluations report combined passive+active attenuation "
                "(passive ~0-10 dB <200 Hz, ~10-20 dB 200-2000 Hz, ~30-40 dB >2 kHz; total ~30-40 dB <300 Hz, "
                "~35-40 dB 300-2000 Hz, ~40 dB broadband), but omit raw SHA-256-verified 3-state open/OFF/ON "
                "waveforms, multi-refit seal-leakage repeatability, >=15 dB SNR floor masking, and unweighted "
                "4-band linear-energy tables. Strictly retain PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED."
            )
        ),
    }


def validate_three_state_fixture_submission(
    *,
    p_open: np.ndarray,
    p_off: np.ndarray,
    p_on: np.ndarray,
    p_noise_on: np.ndarray,
    fs_hz: float,
    refit_passive_50_200_db_trials: list[float] | np.ndarray,
    chamber_uniformity_max_dev_db: float,
    n_diffuse_loudspeakers: int,
    has_multi_azimuth_pw_check: bool,
    artifact_sha256_manifest: dict[str, str] | None,
) -> dict[str, Any]:
    """
    Quantitative validator for any future `TIER_A_ACOUSTIC_FIXTURE` 3-state submission.
    Checks:
      1. Linear-energy 3-state identity: Delta_total == Delta_passive + Delta_active
      2. Active-only SNR floor >= 15 dB over `30-1000 Hz` and 1/3-octave spectrum
      3. Multi-refit repeatability (`N_refit >= 5`, passive 50-200 Hz std <= 2.0 dB)
      4. Diffuse chamber (`>= 4` speakers, `<= 1.5 dB` uniformity) + multi-azimuth check
      5. Non-empty SHA-256 digital provenance manifest
    """
    pa = np.asarray(p_open, dtype=np.float64).ravel()
    pb = np.asarray(p_off, dtype=np.float64).ravel()
    pc = np.asarray(p_on, dtype=np.float64).ravel()
    pn = np.asarray(p_noise_on, dtype=np.float64).ravel()

    if not (pa.shape == pb.shape == pc.shape == pn.shape) or pa.size < 64:
        return {
            "status": DependencyStatus.INVALID.value,
            "reason": "Shape mismatch or insufficient samples across (p_open, p_off, p_on, p_noise_on)",
        }
    if not (
        np.all(np.isfinite(pa))
        and np.all(np.isfinite(pb))
        and np.all(np.isfinite(pc))
        and np.all(np.isfinite(pn))
    ):
        return {
            "status": DependencyStatus.INVALID.value,
            "reason": "Non-finite NaN/Inf values detected in fixture waveforms",
        }

    n_even = pa.size - (pa.size % 2)
    pa = pa[:n_even]
    pb = pb[:n_even]
    pc = pc[:n_even]
    pn = pn[:n_even]

    freqs, Sa = one_sided_psd_from_time(pa[None, :], fs_hz)
    _, Sb = one_sided_psd_from_time(pb[None, :], fs_hz)
    _, Sc = one_sided_psd_from_time(pc[None, :], fs_hz)
    _, Sn = one_sided_psd_from_time(pn[None, :], fs_hz)
    df = float(fs_hz) / float(n_even)

    band_results: dict[str, dict[str, Any]] = {}
    core_snr_ok = True
    identity_max_err = 0.0
    eps = 1e-30

    for b_name, f_lo, f_hi, is_exploratory in PHASE_F_PRO3_BANDS:
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(mask):
            continue
        ea = max(float(np.sum(Sa[0, mask]) * df), eps)
        eb = max(float(np.sum(Sb[0, mask]) * df), eps)
        ec = max(float(np.sum(Sc[0, mask]) * df), eps)
        en = max(float(np.sum(Sn[0, mask]) * df), eps)

        dl_passive = float(10.0 * np.log10(ea / eb))
        dl_active = float(10.0 * np.log10(eb / ec))
        dl_total = float(10.0 * np.log10(ea / ec))
        id_err = abs(dl_total - (dl_passive + dl_active))
        identity_max_err = max(identity_max_err, id_err)
        snr_active_db = float(10.0 * np.log10(ec / en))
        snr_ok = snr_active_db >= PRO3_PROTOCOL_CRITERIA["min_active_only_snr_db"]
        if (not is_exploratory) and (not snr_ok):
            core_snr_ok = False

        band_results[b_name] = {
            "exploratory": is_exploratory,
            "delta_passive_db": round(dl_passive, 4),
            "delta_active_db": round(dl_active, 4),
            "delta_total_db": round(dl_total, 4),
            "identity_err_db": id_err,
            "active_snr_db": round(snr_active_db, 3),
            "snr_ge_15db": bool(snr_ok),
        }

    third_octave: list[dict[str, Any]] = []
    factor = 2.0 ** (1.0 / 6.0)
    for fc in IEC_ONE_THIRD_OCTAVE_CENTERS_HZ:
        mask = (freqs >= fc / factor) & (freqs <= fc * factor)
        if not np.any(mask):
            continue
        ea = max(float(np.sum(Sa[0, mask]) * df), eps)
        eb = max(float(np.sum(Sb[0, mask]) * df), eps)
        ec = max(float(np.sum(Sc[0, mask]) * df), eps)
        en = max(float(np.sum(Sn[0, mask]) * df), eps)
        third_octave.append(
            {
                "fc_hz": fc,
                "delta_passive_db": round(float(10.0 * np.log10(ea / eb)), 4),
                "delta_active_db": round(float(10.0 * np.log10(eb / ec)), 4),
                "delta_total_db": round(float(10.0 * np.log10(ea / ec)), 4),
                "active_snr_db": round(float(10.0 * np.log10(ec / en)), 3),
            }
        )

    refits = np.asarray(refit_passive_50_200_db_trials, dtype=np.float64)
    n_refits = int(refits.size)
    refit_std = float(np.std(refits, ddof=1)) if n_refits >= 2 else float("inf")
    refit_ok = bool(
        n_refits >= PRO3_PROTOCOL_CRITERIA["min_refits"]
        and math.isfinite(refit_std)
        and refit_std <= PRO3_PROTOCOL_CRITERIA["max_refit_passive_std_50_200hz_db"]
    )
    chamber_ok = bool(
        int(n_diffuse_loudspeakers) >= PRO3_PROTOCOL_CRITERIA["min_diffuse_loudspeakers"]
        and math.isfinite(chamber_uniformity_max_dev_db)
        and float(chamber_uniformity_max_dev_db) <= PRO3_PROTOCOL_CRITERIA["max_chamber_uniformity_db"]
        and bool(has_multi_azimuth_pw_check)
    )
    manifest_ok = bool(
        isinstance(artifact_sha256_manifest, dict)
        and len(artifact_sha256_manifest) >= 4
        and all(isinstance(v, str) and len(v) == 64 for v in artifact_sha256_manifest.values())
    )

    all_pass = bool(core_snr_ok and refit_ok and chamber_ok and manifest_ok and identity_max_err <= 1e-9)
    return {
        "benchmark_tier": BenchmarkTier.TIER_A_ACOUSTIC_FIXTURE.value,
        "status": DependencyStatus.PASS.value if all_pass else DependencyStatus.FAIL.value,
        "identity_max_err_db": identity_max_err,
        "core_30_1000hz_snr_ge_15db": core_snr_ok,
        "n_refits": n_refits,
        "refit_passive_50_200hz_std_db": round(refit_std, 4) if math.isfinite(refit_std) else None,
        "refit_repeatability_ok": refit_ok,
        "chamber_and_incidence_ok": chamber_ok,
        "sha256_manifest_ok": manifest_ok,
        "bands": band_results,
        "third_octave": third_octave,
    }


def compute_ear_canal_vs_room_physics_comparison(
    *,
    ear_canal_length_m: float = 0.022,
    ear_canal_volume_m3: float = 1.5e-6,
    ear_mic_spacing_m: float = 0.008,
    room_dims_m: tuple[float, float, float] = (5.20, 3.96, 2.82),
    room_rt60_s: float = 0.56,
    room_sensor_spacing_m: float = 0.70,
    room_flanking_ratio_db: float = -22.5,
    c0_m_s: float = SPEED_OF_SOUND_DEFAULT,
) -> dict[str, Any]:
    """
    Quantify the fundamental acoustic scaling gap between occluded ear-canal ANC
    (~1.5 cm^3 0D lumped cavity) and room-scale active-only ANC (PF_DEV_02 reference room).
    """
    lx, ly, lz = room_dims_m
    v_room = float(lx * ly * lz)
    s_room = 2.0 * (lx * ly + ly * lz + lx * lz)
    l_edge = 4.0 * (lx + ly + lz)

    vol_ratio = v_room / float(ear_canal_volume_m3)
    # First longitudinal half-wave resonance of occluded ear canal vs room Schroeder frequency
    ec_halfwave_hz = float(c0_m_s) / (2.0 * float(ear_canal_length_m))
    ec_quarterwave_hz = float(c0_m_s) / (4.0 * float(ear_canal_length_m))
    room_schroeder_hz = 2000.0 * math.sqrt(float(room_rt60_s) / v_room)

    # Spatial Nyquist f_Nyq = c0 / (2 * d)
    ec_spatial_nyq_hz = float(c0_m_s) / (2.0 * float(ear_mic_spacing_m))
    room_spatial_nyq_hz = float(c0_m_s) / (2.0 * float(room_sensor_spacing_m))

    # Cumulative room eigenmodes up to f_max = 1000 Hz (Weyl asymptotic formula)
    def _weyl_mode_count(f_hz: float) -> float:
        return (
            (4.0 * math.pi * v_room * (f_hz ** 3)) / (3.0 * (c0_m_s ** 3))
            + (math.pi * s_room * (f_hz ** 2)) / (4.0 * (c0_m_s ** 2))
            + (l_edge * f_hz) / (8.0 * c0_m_s)
        )

    n_modes_250hz = _weyl_mode_count(250.0)
    n_modes_1000hz = _weyl_mode_count(1000.0)

    # Unobservable flanking energy ceiling: Delta_max = -10 * log10(r_unobs)
    r_unobs = 10.0 ** (float(room_flanking_ratio_db) / 10.0)
    single_aperture_ceiling_db = -10.0 * math.log10(r_unobs)

    return {
        "ear_canal": {
            "volume_m3": float(ear_canal_volume_m3),
            "length_m": float(ear_canal_length_m),
            "quarter_wave_hz": round(ec_quarterwave_hz, 1),
            "half_wave_hz": round(ec_halfwave_hz, 1),
            "lumped_0d_valid_below_hz": round(0.5 * ec_halfwave_hz, 1),
            "spatial_nyquist_hz": round(ec_spatial_nyq_hz, 1),
            "modes_below_1000hz": 0,
            "sealed_flanking_bypass_db": "Physically sealed by ear-tip (when Acoustic Seal Test passes)",
        },
        "occupied_room_reference": {
            "room_id": "PF_DEV_02",
            "dimensions_m": list(room_dims_m),
            "volume_m3": round(v_room, 2),
            "rt60_s": float(room_rt60_s),
            "schroeder_freq_hz": round(room_schroeder_hz, 1),
            "spatial_nyquist_hz_sparse_070m": round(room_spatial_nyq_hz, 1),
            "weyl_modes_below_250hz": round(n_modes_250hz, 1),
            "weyl_modes_below_1000hz": round(n_modes_1000hz, 1),
            "unobservable_flanking_ratio_db": float(room_flanking_ratio_db),
            "single_aperture_flanking_ceiling_db": round(single_aperture_ceiling_db, 2),
        },
        "scaling_ratios": {
            "room_to_ear_canal_volume_ratio": round(vol_ratio, 1),
            "spatial_nyquist_ratio_ec_over_room": round(ec_spatial_nyq_hz / room_spatial_nyq_hz, 2),
        },
    }


def audit_protocol_document(protocol_path: Path | None = None) -> dict[str, Any]:
    """Verify `docs/pro3_active_only_benchmark_protocol.md` contains all strengthened clauses."""
    p = protocol_path or (REPO_ROOT / "docs" / "pro3_active_only_benchmark_protocol.md")
    if not p.is_file():
        return {"exists": False, "passed": False, "missing_clauses": ["protocol_file_missing"]}

    txt = p.read_text(encoding="utf-8")
    required_clauses = {
        "status_not_verified": "PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED" in txt,
        "diffuse_4_speakers_1_5db": ("4 uncorrelated loudspeakers" in txt and "1.5 dB" in txt),
        "multi_azimuth_plane_wave": "Multi-Azimuth Plane-Wave" in txt,
        "multi_refit_ge_5": ("N_refit >= 5" in txt and "2.0 dB" in txt),
        "snr_floor_15db": (("15.0" in txt or "15 dB" in txt) and ("30–1000 Hz" in txt or "30-1000 Hz" in txt)),
        "third_octave_and_4band": ("1/3-Octave" in txt and "30–80 Hz" in txt and "500–1000 Hz" in txt and "1000–2000 Hz" in txt),
        "sha256_provenance": ("SHA-256" in txt and "artifact_hashes.json" in txt),
        "published_review_soundguys_rtings": ("SoundGuys" in txt and "RTINGS" in txt and "5128" in txt),
        "ear_canal_vs_room_physics": ("Ear-Canal Occlusion" in txt and "Schroeder" in txt and "flanking" in txt.lower()),
    }
    missing = [k for k, ok in required_clauses.items() if not ok]
    doc_sha = hashlib.sha256(p.read_bytes()).hexdigest()
    return {
        "exists": True,
        "path": p.relative_to(REPO_ROOT).as_posix() if p.is_relative_to(REPO_ROOT) else p.as_posix(),
        "sha256": doc_sha,
        "missing_clauses": missing,
        "passed": len(missing) == 0,
    }


def run_pro3_protocol_audit(out_json_path: Path | None = None) -> dict[str, Any]:
    """Execute complete Pro3 protocol, published-literature, and physical-scaling audit."""
    pub = audit_published_pro3_claims()
    doc = audit_protocol_document()
    phys = compute_ear_canal_vs_room_physics_comparison()
    report = {
        "schema_version": "5.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_criteria": PRO3_PROTOCOL_CRITERIA,
        "protocol_document_audit": doc,
        "published_claims_audit": pub,
        "ear_canal_vs_room_physics": phys,
        "pro3_benchmark_status": pub["pro3_benchmark_status"],
        "dependency_status": pub["dependency_status"],
    }
    if out_json_path is not None:
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
