"""
base.py
Phase D (D3): Canonical Architecture Model Card & Common Active-Only (B=OFF vs C=ON) Evaluator.

Enforces D3.1 & D3.2 fairness guarantees:
  - Every family explicitly declares its passive OFF baseline B (vs original room A) so
    passive upgrades are NEVER attributed to active ANC.
  - Active-only attenuation is ALWAYS computed strictly as Delta_L_active = 10*log10(E_B / E_C)
    with identical room, sources, flanking, and occupancy weights q_m.
  - Hybrid combinations (A+E, D+E, C+E, A+B) solve the coupled multi-layer control problem
    jointly (NEVER adding independent single-layer dBs!).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.optimization.field_limits import PHASE_D_BANDS, _hermitian_sqrt, _solve_svd_pinv, _solve_tikhonov
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2


@dataclass(frozen=True)
class ArchitectureModelCard:
    family_id: str
    name: str
    inputs: str
    outputs: str
    off_state_definition: str
    boundary_conditions: str
    parameter_provenance: str
    fidelity_level: str
    validity_range: str
    counterexamples_and_limits: str

    def to_markdown(self) -> str:
        return "\n".join([
            f"# Architecture Model Card — `{self.family_id}` ({self.name})",
            "",
            f"- **Inputs:** {self.inputs}",
            f"- **Outputs:** {self.outputs}",
            f"- **Passive OFF State (`Baseline B`):** {self.off_state_definition}",
            f"- **Boundary Conditions:** {self.boundary_conditions}",
            f"- **Parameter Provenance / Assumptions:** {self.parameter_provenance}",
            f"- **Fidelity Level:** {self.fidelity_level}",
            f"- **Validity Range:** {self.validity_range}",
            f"- **Known Counterexamples & Physical Limits:** {self.counterexamples_and_limits}",
        ])


def evaluate_architecture_active_bands(
    freqs_hz: np.ndarray,
    H_s_off_B: np.ndarray,
    H_s_orig_A: np.ndarray,
    G_act: np.ndarray,
    S_ss: np.ndarray,
    speaker: SpeakerDigitalTwinV2,
    q_weights: np.ndarray | None = None,
    reg_rel: float = 1e-4,
    v_limit_scale: float = 1.0,
    crest_factor: float = 3.5,
) -> dict[str, Any]:
    """
    Evaluate pure projection (A0), regularized Oracle, and SI-constrained (A1) active-only
    attenuation (B -> C) plus separate passive structural delta (A -> B) and total (A -> C)
    across all Phase D bands.
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    F = f.size
    df = float(f[1] - f[0]) if F >= 2 else 1.0
    M = H_s_off_B.shape[0]
    B_ch = G_act.shape[1]

    if q_weights is None:
        q = np.ones(M, dtype=np.float64) / float(M)
    else:
        q = np.asarray(q_weights, dtype=np.float64)
        q = q / np.sum(q)
    q_sqrt = np.sqrt(q)

    lim = speaker.compute_physical_limits(f)
    v_lim_pk = np.asarray(lim["v_lim_peak_v"], dtype=np.float64) * float(v_limit_scale)
    active_bw = max(float(np.sum((f >= 20.0) & (f <= 2000.0)) * df), 1.0)
    v_psd_ceil = (v_lim_pk / max(crest_factor, 1.5)) ** 2 / active_bw

    E_A_f = np.zeros(F, dtype=np.float64)
    E_B_f = np.zeros(F, dtype=np.float64)
    E_C_proj_f = np.zeros(F, dtype=np.float64)
    E_C_si_f = np.zeros(F, dtype=np.float64)
    effort_v2_f = np.zeros(F, dtype=np.float64)
    # Per-point band energies for coverage & hotspot calculation
    E_B_pt_f = np.zeros((M, F), dtype=np.float64)
    E_C_si_pt_f = np.zeros((M, F), dtype=np.float64)

    for k in range(F):
        S_half = _hermitian_sqrt(S_ss[:, :, k])
        DA = q_sqrt[:, None] * (H_s_orig_A[:, :, k] @ S_half)
        DB_raw = H_s_off_B[:, :, k] @ S_half
        DB = q_sqrt[:, None] * DB_raw
        A_mat = q_sqrt[:, None] * G_act[:, :, k]

        E_A_f[k] = float(np.sum(np.abs(DA) ** 2))
        E_B_f[k] = float(np.sum(np.abs(DB) ** 2))
        E_B_pt_f[:, k] = np.sum(np.abs(DB_raw) ** 2, axis=1)
        if E_B_f[k] <= 1e-30:
            continue

        A_pinv, _ = _solve_svd_pinv(A_mat, rcond=1e-10)
        U_proj = -A_pinv @ DB
        E_C_proj_f[k] = float(np.sum(np.abs(DB + A_mat @ U_proj) ** 2))

        U_reg = -_solve_tikhonov(A_mat, DB, reg_rel=reg_rel)
        u_psd = np.sum(np.abs(U_reg) ** 2, axis=1)
        max_u = float(np.max(u_psd)) if u_psd.size > 0 else 0.0
        if max_u > v_psd_ceil[k] and max_u > 0.0:
            U_si = float(np.sqrt(v_psd_ceil[k] / max_u)) * U_reg
        else:
            U_si = U_reg
        effort_v2_f[k] = float(np.sum(np.abs(U_si) ** 2))
        R_si_raw = DB_raw + G_act[:, :, k] @ U_si
        E_C_si_pt_f[:, k] = np.sum(np.abs(R_si_raw) ** 2, axis=1)
        E_C_si_f[k] = float(np.sum(q * E_C_si_pt_f[:, k]))

    bands_out: dict[str, dict[str, float]] = {}
    for b_name, f_lo, f_hi in PHASE_D_BANDS:
        mb = (f >= f_lo) & (f <= f_hi)
        if not np.any(mb):
            continue
        ea = float(np.sum(E_A_f[mb]) * df)
        eb = float(np.sum(E_B_f[mb]) * df)
        ec_p = float(np.sum(E_C_proj_f[mb]) * df)
        ec_si = float(np.sum(E_C_si_f[mb]) * df)
        eb_pt = np.sum(E_B_pt_f[:, mb], axis=1) * df
        ec_pt = np.sum(E_C_si_pt_f[:, mb], axis=1) * df
        floor = max(1e-12 * float(np.mean(eb_pt)), 1e-30)
        pt_dl = 10.0 * np.log10(np.maximum(eb_pt, floor) / np.maximum(ec_pt, floor))
        p05 = float(np.percentile(pt_dl, 5.0))
        bands_out[b_name] = {
            "delta_passive_A_to_B_db": round(float(10.0 * np.log10(max(ea, 1e-30) / max(eb, 1e-30))), 3),
            "active_proj_A0_B_to_C_db": round(float(10.0 * np.log10(max(eb, 1e-30) / max(ec_p, 1e-30))), 3),
            "active_si_A1_B_to_C_db": round(float(10.0 * np.log10(max(eb, 1e-30) / max(ec_si, 1e-30))), 3),
            "total_si_A_to_C_db": round(float(10.0 * np.log10(max(ea, 1e-30) / max(ec_si, 1e-30))), 3),
            "cov10_pct": round(float(100.0 * np.mean(pt_dl >= 10.0)), 2),
            "cov15_pct": round(float(100.0 * np.mean(pt_dl >= 15.0)), 2),
            "cov20_pct": round(float(100.0 * np.mean(pt_dl >= 20.0)), 2),
            "p05_signed_db": round(p05, 3),
            "worst_p05_amp_db": round(max(0.0, -p05), 3),
            "hotspot_gt_1db_pct": round(float(100.0 * np.mean(pt_dl < -1.0)), 2),
        }

    total_effort_v2 = float(np.sum(effort_v2_f) * df)
    return {
        "n_channels": int(B_ch),
        "total_effort_vrms2": round(total_effort_v2, 4),
        "bands": bands_out,
    }
