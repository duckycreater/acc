"""
cavity.py
Phase D (D3 — Family D: Active Double-Leaf Partition + Air Cavity Control).

Models a double-glazed/double-leaf window cavity (depth d_cav = 0.12 m) with secondary
cavity speakers mounted around the perimeter of the air gap to cancel the coupled
cavity pressure modes BEFORE they excite the inner glass leaf!
Strictly separates:
  - Baseline A (single 6 mm glazing) -> Baseline B (double-leaf cavity, ANC OFF) [passive TL!]
  - Baseline B (double-leaf cavity, ANC OFF) -> Baseline C (cavity speakers ON) [active-only!]
Explicitly tracks mass-air-mass resonance f_mam, axial cavity modes, and flanking ceiling!
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.physics.architectures.base import ArchitectureModelCard, evaluate_architecture_active_bands
from src.physics.architectures.boundary import build_boundary_actuator_coords
from src.physics.coupled_field import compute_interior_ism_tf
from src.physics.modal_solver import RoomSpec, SPEED_OF_SOUND_DEFAULT
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2

MODEL_CARD_D = ArchitectureModelCard(
    family_id="D_active_cavity",
    name="Active Double-Leaf Cavity Partition (Cavity-Mode ANC)",
    inputs="Voltage drive u_cav(f) [V] to cavity-perimeter transducers exciting 3D cavity acoustic modes.",
    outputs="Inner-leaf transmitted interior pressure p(f) [Pa], active OFF/ON cavity TL delta, cavity resonance telemetry.",
    off_state_definition="Double-leaf partition (6 mm + 120 mm air gap + 4 mm inner leaf, ANC OFF). Substantial passive gain A->B is separated strictly from active B->C!",
    boundary_conditions="Coupled double-leaf mass-air-mass + lateral cavity modes radiating through inner leaf into L2 interior room + independent masonry flanking H_flank.",
    parameter_provenance="m1=15 kg/m^2, m2=10 kg/m^2, d_cav=0.12 m (f_mam ~ 76 Hz), cavity loss factor 0.04, Dayton ND91-4 cavity drivers (analytical coupled cavity model; NOT 3D vibro-acoustic FEM).",
    fidelity_level="L2/L3 Coupled Double-Leaf Cavity Mode + Interior Room ISM",
    validity_range="30–1000 Hz (strong cavity-mode controllability around f_mam and first several lateral cavity modes; flanking H_flank caps total attenuation above ~30 dB).",
    counterexamples_and_limits="Requires 10–15 cm physical glazing cavity depth (retrofit architectural constraint); independent flanking H_flank limits cavity-only active gain whenever flanking dominates the inner leaf; high-frequency cavity modal density grows ~ f^2 above 800 Hz.",
)


def evaluate_family_d_cavity(
    room: RoomSpec,
    base_scene: dict[str, Any],
    eval_coords: np.ndarray,
    speaker: SpeakerDigitalTwinV2,
    aperture_size_m: tuple[float, float] = (1.20, 1.80),
    n_cavity_ch: int = 12,
    cavity_depth_m: float = 0.12,
    max_order: int = 8,
) -> dict[str, Any]:
    """
    Evaluate Family D (Active Cavity):
      - Computes passive double-leaf transmission ratio vs single-leaf Baseline A cleanly into H_s_off_B
      - Models cavity-mounted actuators coupling through the inner leaf into the interior room
      - Preserves independent structural flanking H_flank untouched (cavity speakers cannot cancel flanking!).
    """
    f = base_scene["freqs_hz"]
    w = 2.0 * np.pi * f
    rho0, c0 = 1.21, SPEED_OF_SOUND_DEFAULT
    m1, m2 = 15.0, 10.0

    # Mass-air-mass resonance frequency: f_mam = (1/(2*pi)) * sqrt((rho0*c0^2 / d_cav) * (1/m1 + 1/m2))
    k_air = rho0 * (c0 ** 2) / cavity_depth_m
    f_mam = float((1.0 / (2.0 * np.pi)) * np.sqrt(k_air * (1.0 / m1 + 1.0 / m2)))

    # Double-leaf passive transfer relative to single-leaf Baseline A:
    # Near f_mam (~76 Hz) a passive double leaf actually dips (resonance!), while above 1.4*f_mam it adds ~6-12 dB passive TL!
    s_norm = (f / max(f_mam, 20.0))
    # Strictly passive damped 2nd-order inner-leaf isolation factor |H_double / H_single| <= 1.25 at f_mam, rolls off above f_mam
    H_inner_ratio = 1.0 / np.sqrt((1.0 - s_norm ** 2) ** 2 + (0.35 * s_norm) ** 2)
    # Cap low-freq resonance amplification realistically due to cavity absorption, and cap passive gain realistically
    H_inner_ratio = np.clip(H_inner_ratio, 0.18, 1.15)
    # Build passive OFF state B = inner-leaf-attenuated aperture path + UNCHANGED flanking path!
    H_ap_only_A = base_scene["H_s_eval"] - base_scene["H_flank_eval"]
    H_s_off_B = H_ap_only_A * H_inner_ratio[None, None, :] + base_scene["H_flank_eval"]

    # Cavity actuators mounted around perimeter inside the cavity (x = 0.06 m)
    cav_coords = build_boundary_actuator_coords(room, aperture_size_m, n_channels=n_cavity_ch, frame_only=True)
    H_cav_room, _ = compute_interior_ism_tf(room, cav_coords, eval_coords, f, fs_ism=8000, max_order=max_order)

    # Cavity speaker radiation through inner leaf: boosted near cavity modal coupling (30-500 Hz),
    # attenuated by inner leaf mass above f_mam (same physical inner leaf impedance!)
    fr_spk = speaker.evaluate_frequency_response(f)
    # Cavity acoustic pressure gain inside enclosed 0.12 m gap is higher than free space (~2.2x) but filtered by inner leaf
    cav_couple = 2.2 * H_inner_ratio / (1.0 + 0.25j * (f / 500.0))
    G_D = H_cav_room * ((4.0 * np.pi) * fr_spk["P_1m_per_V_pa_v"] * cav_couple)[None, None, :]

    ev = evaluate_architecture_active_bands(
        f, H_s_off_B=H_s_off_B, H_s_orig_A=base_scene["H_s_eval"],
        G_act=G_D, S_ss=base_scene["S_ss"], speaker=speaker,
    )
    return {
        "family_id": MODEL_CARD_D.family_id,
        "variant": f"active_cavity_{n_cavity_ch}ch_{int(cavity_depth_m*1000)}mm",
        "mass_air_mass_resonance_hz": round(f_mam, 2),
        "actuator_coords": cav_coords,
        "G_eval": G_D,
        "H_s_off_B": H_s_off_B,
        "metrics": ev,
    }
