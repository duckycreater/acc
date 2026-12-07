"""
volumetric.py
Phase D (D3 — Family E: Volumetric Interior MIMO + Joint Coupled Hybrid Ablations A+E, D+E, C+E, A+B).

Family E places distributed interior loudspeakers across multiple room boundaries (side walls,
ceiling perimeter, rear wall) to control room acoustic modes & flanking paths directly inside
the living volume.

Also provides `run_d3_architecture_comparison`, which evaluates all 5 standalone families
(A, B, C, D, E) AND coupled multi-layer hybrids (A+E, D+E, C+E, A+B) strictly on the same
scene by solving the JOINT coupled transfer matrix `[G_1, G_2]` (NEVER adding single-layer dBs!).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.physics.architectures.base import ArchitectureModelCard, evaluate_architecture_active_bands
from src.physics.architectures.boundary import MODEL_CARD_A, evaluate_family_a_boundary
from src.physics.architectures.cavity import MODEL_CARD_D, evaluate_family_d_cavity
from src.physics.architectures.impedance import MODEL_CARD_B, evaluate_family_b_impedance
from src.physics.architectures.structural import MODEL_CARD_C, evaluate_family_c_structural
from src.physics.coupled_field import compute_interior_ism_tf
from src.physics.modal_solver import RoomSpec
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2

MODEL_CARD_E = ArchitectureModelCard(
    family_id="E_volumetric_mimo",
    name="Volumetric Interior MIMO Array (Distributed Room-Mode Control)",
    inputs="Voltage vector u_vol(f) [V] driving B_E distributed interior speakers along walls/ceiling.",
    outputs="Global living-zone sound pressure p(f) [Pa], spatial coverage, effort, hotspot & flanking control.",
    off_state_definition="Unmodified room (Baseline A == Baseline B: 0 dB passive upgrade claimed).",
    boundary_conditions="L2 interior ShoeBox ISM Green function driven by distributed wall/ceiling loudspeakers; cancels both aperture transmission AND independent flanking H_flank.",
    parameter_provenance="Dayton ND91-4 SI driver twin (Vb=1.10 L); distributed non-overlapping perimeter + ceiling grid.",
    fidelity_level="L2 Interior Room ISM + SI Actuator Twin",
    validity_range="20–500 Hz strong whole-room modal controllability; above 500 Hz wavelength shrinks (< 0.68 m) requiring very high channel density to avoid spatial aliasing.",
    counterexamples_and_limits="Requires interior wall/ceiling mounting footprint; above Schroeder/mid frequencies (>500 Hz) global cancellation degrades rapidly unless actuators sit within lambda/2 of the source or listener.",
)


def build_volumetric_actuator_coords(
    room: RoomSpec,
    n_channels: int = 16,
) -> np.ndarray:
    """Distribute `n_channels` non-overlapping interior actuators along side walls, rear wall & ceiling."""
    Lx, Ly, Lz = room.dimensions_m
    pts = []
    # Split ~50% along side/rear walls at ear/upper-wall height and ~50% on ceiling perimeter
    n_wall = n_channels // 2
    n_ceil = n_channels - n_wall

    # Side walls (y = 0.08 and y = Ly - 0.08) + rear wall (x = Lx - 0.08)
    n_side = max(1, n_wall // 2)
    xs_s = np.linspace(0.22 * Lx, 0.85 * Lx, max(1, (n_side + 1) // 2))
    zs_s = [0.42 * Lz, 0.72 * Lz]
    for y_w in (0.08, Ly - 0.08):
        for x_w in xs_s:
            for z_w in zs_s:
                pts.append([float(x_w), float(y_w), float(z_w)])
    pts = pts[:n_wall]

    # Ceiling grid (z = Lz - 0.08)
    nx_c = max(2, int(round(np.sqrt(n_ceil * (Lx / max(Ly, 0.5))))))
    ny_c = max(2, int(np.ceil(n_ceil / nx_c)))
    xc = np.linspace(0.20 * Lx, 0.82 * Lx, nx_c)
    yc = np.linspace(0.18 * Ly, 0.82 * Ly, ny_c)
    ceil_pts = [[float(x), float(y), float(Lz - 0.08)] for x in xc for y in yc]
    pts.extend(ceil_pts[:n_ceil])

    return np.asarray(pts[:n_channels], dtype=np.float64)


def evaluate_family_e_volumetric(
    room: RoomSpec,
    base_scene: dict[str, Any],
    eval_coords: np.ndarray,
    speaker: SpeakerDigitalTwinV2,
    n_channels: int = 16,
    max_order: int = 8,
) -> dict[str, Any]:
    """Evaluate Family E (Volumetric MIMO) on the exact shared base_scene."""
    f = base_scene["freqs_hz"]
    act_coords = build_volumetric_actuator_coords(room, n_channels=n_channels)
    H_act, _ = compute_interior_ism_tf(room, act_coords, eval_coords, f, fs_ism=8000, max_order=max_order)
    fr_spk = speaker.evaluate_frequency_response(f)
    G_E = H_act * ((4.0 * np.pi) * fr_spk["P_1m_per_V_pa_v"])[None, None, :]

    ev = evaluate_architecture_active_bands(
        f, H_s_off_B=base_scene["H_s_eval"], H_s_orig_A=base_scene["H_s_eval"],
        G_act=G_E, S_ss=base_scene["S_ss"], speaker=speaker,
    )
    return {
        "family_id": MODEL_CARD_E.family_id,
        "variant": f"volumetric_mimo_{n_channels}ch",
        "actuator_coords": act_coords,
        "G_eval": G_E,
        "H_s_off_B": base_scene["H_s_eval"],
        "metrics": ev,
    }


def run_d3_architecture_comparison(
    room: RoomSpec,
    base_scene: dict[str, Any],
    eval_coords: np.ndarray,
    speaker: SpeakerDigitalTwinV2,
    aperture_size_m: tuple[float, float] = (1.20, 1.80),
    matched_budget_ch: int = 16,
    max_order: int = 8,
) -> dict[str, Any]:
    """
    Fairly benchmark ALL 5 standalone families (A, B, C, D, E) AND 4 coupled hybrids
    (A+E, D+E, C+E, A+B) on the EXACT same `base_scene` & matched channel budget!
    Hybrids concatenate `[G_1, G_2]` and solve jointly (NEVER adding single-layer dBs!).
    """
    f = base_scene["freqs_hz"]
    half_ch = max(4, matched_budget_ch // 2)

    # Standalone matched-budget evaluations
    res_A_frame = evaluate_family_a_boundary(room, base_scene, eval_coords, speaker, aperture_size_m, n_channels=matched_budget_ch, frame_only=True, max_order=max_order)
    res_A_screen = evaluate_family_a_boundary(room, base_scene, eval_coords, speaker, aperture_size_m, n_channels=matched_budget_ch, frame_only=False, max_order=max_order)
    res_B = evaluate_family_b_impedance(room, base_scene, eval_coords, speaker, aperture_size_m, n_cells=matched_budget_ch, max_order=max_order)
    res_C = evaluate_family_c_structural(room, base_scene, eval_coords, speaker, aperture_size_m, n_shakers=min(matched_budget_ch, 12), max_order=max_order)
    res_D = evaluate_family_d_cavity(room, base_scene, eval_coords, speaker, aperture_size_m, n_cavity_ch=matched_budget_ch, max_order=max_order)
    res_E = evaluate_family_e_volumetric(room, base_scene, eval_coords, speaker, n_channels=matched_budget_ch, max_order=max_order)

    # Half-channel building blocks for MATCHED-BUDGET coupled hybrid ablations (total channels == matched_budget_ch!)
    res_A_half = evaluate_family_a_boundary(room, base_scene, eval_coords, speaker, aperture_size_m, n_channels=half_ch, frame_only=False, max_order=max_order)
    res_B_half = evaluate_family_b_impedance(room, base_scene, eval_coords, speaker, aperture_size_m, n_cells=half_ch, max_order=max_order)
    res_C_half = evaluate_family_c_structural(room, base_scene, eval_coords, speaker, aperture_size_m, n_shakers=half_ch, max_order=max_order)
    res_D_half = evaluate_family_d_cavity(room, base_scene, eval_coords, speaker, aperture_size_m, n_cavity_ch=half_ch, max_order=max_order)
    res_E_half = evaluate_family_e_volumetric(room, base_scene, eval_coords, speaker, n_channels=half_ch, max_order=max_order)

    def _eval_coupled_hybrid(name: str, r1: dict[str, Any], r2: dict[str, Any], H_off_B: np.ndarray) -> dict[str, Any]:
        G_joint = np.concatenate([r1["G_eval"], r2["G_eval"]], axis=1)
        ev_j = evaluate_architecture_active_bands(
            f, H_s_off_B=H_off_B, H_s_orig_A=base_scene["H_s_eval"],
            G_act=G_joint, S_ss=base_scene["S_ss"], speaker=speaker,
        )
        return {
            "family_id": name,
            "variant": f"coupled_joint_{G_joint.shape[1]}ch",
            "metrics": ev_j,
        }

    hyb_AE = _eval_coupled_hybrid("Hybrid_A_plus_E", res_A_half, res_E_half, base_scene["H_s_eval"])
    hyb_DE = _eval_coupled_hybrid("Hybrid_D_plus_E", res_D_half, res_E_half, res_D_half["H_s_off_B"])
    hyb_CE = _eval_coupled_hybrid("Hybrid_C_plus_E", res_C_half, res_E_half, res_C_half["H_s_off_B"])
    hyb_AB = _eval_coupled_hybrid("Hybrid_A_plus_B", res_A_half, res_B_half, res_B_half["H_s_off_B"])

    all_entries = [
        ("A_boundary_frame", res_A_frame),
        ("A_boundary_screen", res_A_screen),
        ("B_active_impedance", res_B),
        ("C_structural_asac", res_C),
        ("D_active_cavity", res_D),
        ("E_volumetric_mimo", res_E),
        ("Hybrid_A_plus_E", hyb_AE),
        ("Hybrid_D_plus_E", hyb_DE),
        ("Hybrid_C_plus_E", hyb_CE),
        ("Hybrid_A_plus_B", hyb_AB),
    ]

    ablation_rows: list[dict[str, Any]] = []
    for label, entry in all_entries:
        b = entry["metrics"]["bands"]
        ablation_rows.append({
            "room_id": room.room_id,
            "architecture": label,
            "variant": entry["variant"],
            "n_channels": entry["metrics"]["n_channels"],
            "passive_A_to_B_80_250_db": b["80-250"]["delta_passive_A_to_B_db"],
            "active_A0_30_80_db": b["30-80"]["active_proj_A0_B_to_C_db"],
            "active_A1_30_80_db": b["30-80"]["active_si_A1_B_to_C_db"],
            "active_A0_80_250_db": b["80-250"]["active_proj_A0_B_to_C_db"],
            "active_A1_80_250_db": b["80-250"]["active_si_A1_B_to_C_db"],
            "active_A1_250_500_db": b["250-500"]["active_si_A1_B_to_C_db"],
            "active_A1_500_1000_db": b["500-1000"]["active_si_A1_B_to_C_db"],
            "total_A_to_C_80_250_db": b["80-250"]["total_si_A_to_C_db"],
            "cov10_80_250_pct": b["80-250"]["cov10_pct"],
            "worst_p05_amp_80_250_db": b["80-250"]["worst_p05_amp_db"],
            "total_effort_vrms2": entry["metrics"]["total_effort_vrms2"],
        })

    # Rank strictly by active-only (B -> C) SI-constrained performance across 30-1000 Hz!
    def _active_score(row: dict[str, Any]) -> float:
        return (
            0.25 * row["active_A1_30_80_db"]
            + 0.40 * row["active_A1_80_250_db"]
            + 0.25 * row["active_A1_250_500_db"]
            + 0.10 * row["active_A1_500_1000_db"]
        )

    ranked = sorted(ablation_rows, key=_active_score, reverse=True)
    top_3 = [r["architecture"] for r in ranked[:3]]

    # Incremental benefit audit: compare Hybrid_A_plus_E vs best of standalone A_screen & E
    a_best_80 = res_A_screen["metrics"]["bands"]["80-250"]["active_si_A1_B_to_C_db"]
    e_best_80 = res_E["metrics"]["bands"]["80-250"]["active_si_A1_B_to_C_db"]
    ae_80 = hyb_AE["metrics"]["bands"]["80-250"]["active_si_A1_B_to_C_db"]
    d_80 = res_D["metrics"]["bands"]["80-250"]["active_si_A1_B_to_C_db"]
    de_80 = hyb_DE["metrics"]["bands"]["80-250"]["active_si_A1_B_to_C_db"]

    return {
        "ablation_rows": ablation_rows,
        "ranked_top_3_dev_val": top_3,
        "incremental_benefit_audit": {
            "A_plus_E_vs_max_standalone_80_250_db": round(ae_80 - max(a_best_80, e_best_80), 3),
            "D_plus_E_vs_max_standalone_80_250_db": round(de_80 - max(d_80, e_best_80), 3),
            "C_structural_high_order_spillover_pct": res_C["modal_spillover_high_order_pct"],
            "D_cavity_mass_air_mass_resonance_hz": res_D["mass_air_mass_resonance_hz"],
            "B_impedance_min_passive_re_z_rayl": res_B["passivity_min_re_z_rayl"],
        },
        "model_cards": [MODEL_CARD_A, MODEL_CARD_B, MODEL_CARD_C, MODEL_CARD_D, MODEL_CARD_E],
    }
