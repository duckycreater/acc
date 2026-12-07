"""
boundary.py
Phase D (D3 — Family A: Active Boundary Control at the Facade Aperture).

Places independent secondary sources directly across/around the facade aperture plane
(x = 0.08 m) to cancel transmitted pressure & normal volume velocity BEFORE waves fill
the interior room. Reports transmitted boundary power balance alongside living-zone metrics.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.physics.architectures.base import ArchitectureModelCard, evaluate_architecture_active_bands
from src.physics.coupled_field import compute_interior_ism_tf
from src.physics.modal_solver import RoomSpec
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2

MODEL_CARD_A = ArchitectureModelCard(
    family_id="A_active_boundary",
    name="Active Boundary Array (Aperture Plane / Perimeter Control)",
    inputs="Complex voltage vector u(f) [V] driving B_A secondary aperture transducers; exterior field H_ext(f) s(f).",
    outputs="Interior sound pressure p(f) [Pa] and net active transmitted boundary power [W].",
    off_state_definition="Standard single-glazed facade (Baseline A == Baseline B: 0 dB passive upgrade claimed).",
    boundary_conditions="Interior ShoeBox ISM room (L2) coupled to 9-patch complex mass-law/gap aperture + independent flanking H_flank.",
    parameter_provenance="Dayton ND91-4 SI driver twin (Vb=1.10 L); 6 mm glass mass-law (15 kg/m^2, f_c=2100 Hz); flanking 32 dB (analytical).",
    fidelity_level="L2 Coupled ISM + Complex Boundary Transmission",
    validity_range="20–1000 Hz well-resolved; 1000–2000 Hz exploratory (requires dense aperture spacing <= lambda/2 = 8.6 cm).",
    counterexamples_and_limits="Cannot cancel independent structural flanking bypass H_flank; spatial aliasing rises above f_alias = c/(2*d_act); aperture obstruction limits dense grids over transparent windows.",
)


def build_boundary_actuator_coords(
    room: RoomSpec,
    aperture_size_m: tuple[float, float],
    n_channels: int = 16,
    frame_only: bool = False,
) -> np.ndarray:
    """Place `n_channels` boundary actuators across or around the facade aperture at x = 0.08 m."""
    _, cy, cz = room.primary_aperture_m
    wy, wz = aperture_size_m
    _, Ly, Lz = room.dimensions_m
    x_pos = 0.08

    if frame_only:
        # Perimeter frame around window (leaves glass transparent)
        n_side = max(2, n_channels // 4)
        pts = []
        # Left & right vertical mullions
        for y_s in (cy - 0.52 * wy, cy + 0.52 * wy):
            for z_s in np.linspace(cz - 0.48 * wz, cz + 0.48 * wz, n_side):
                pts.append([x_pos, float(np.clip(y_s, 0.08, Ly - 0.08)), float(np.clip(z_s, 0.12, Lz - 0.12))])
        # Top & bottom horizontal lintels
        rem = max(0, n_channels - len(pts))
        if rem > 0:
            n_top = rem // 2
            n_bot = rem - n_top
            for y_s in np.linspace(cy - 0.38 * wy, cy + 0.38 * wy, max(1, n_top)):
                pts.append([x_pos, float(np.clip(y_s, 0.08, Ly - 0.08)), float(np.clip(cz + 0.52 * wz, 0.12, Lz - 0.12))])
            for y_s in np.linspace(cy - 0.38 * wy, cy + 0.38 * wy, max(1, n_bot)):
                pts.append([x_pos, float(np.clip(y_s, 0.08, Ly - 0.08)), float(np.clip(cz - 0.52 * wz, 0.12, Lz - 0.12))])
        return np.asarray(pts[:n_channels], dtype=np.float64)

    # Full aperture-plane 2D active screen array (highest boundary controllability)
    n_y = max(2, int(round(np.sqrt(n_channels * (wy / max(wz, 0.5))))))
    n_z = max(2, int(np.ceil(n_channels / n_y)))
    ys = np.linspace(cy - 0.48 * wy, cy + 0.48 * wy, n_y)
    zs = np.linspace(cz - 0.48 * wz, cz + 0.48 * wz, n_z)
    pts = [
        [x_pos, float(np.clip(y, 0.08, Ly - 0.08)), float(np.clip(z, 0.12, Lz - 0.12))]
        for z in zs for y in ys
    ]
    return np.asarray(pts[:n_channels], dtype=np.float64)


def evaluate_family_a_boundary(
    room: RoomSpec,
    base_scene: dict[str, Any],
    eval_coords: np.ndarray,
    speaker: SpeakerDigitalTwinV2,
    aperture_size_m: tuple[float, float] = (1.20, 1.80),
    n_channels: int = 16,
    frame_only: bool = True,
    max_order: int = 8,
) -> dict[str, Any]:
    """Evaluate Family A (Active Boundary) on the exact shared base_scene."""
    f = base_scene["freqs_hz"]
    act_coords = build_boundary_actuator_coords(room, aperture_size_m, n_channels=n_channels, frame_only=frame_only)
    H_act, _ = compute_interior_ism_tf(room, act_coords, eval_coords, f, fs_ism=8000, max_order=max_order)
    fr_spk = speaker.evaluate_frequency_response(f)
    G_A = H_act * ((4.0 * np.pi) * fr_spk["P_1m_per_V_pa_v"])[None, None, :]

    ev = evaluate_architecture_active_bands(
        f, H_s_off_B=base_scene["H_s_eval"], H_s_orig_A=base_scene["H_s_eval"],
        G_act=G_A, S_ss=base_scene["S_ss"], speaker=speaker,
    )
    return {
        "family_id": MODEL_CARD_A.family_id,
        "variant": "perimeter_frame" if frame_only else "full_aperture_screen",
        "actuator_coords": act_coords,
        "G_eval": G_A,
        "H_s_off_B": base_scene["H_s_eval"],
        "metrics": ev,
    }
