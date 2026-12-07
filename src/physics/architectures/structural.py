"""
structural.py
Phase D (D3 — Family C: Active Structural Acoustic Control / ASAC).

Models reduced-order simply-supported window/panel modal dynamics:
    M q_ddot + C q_dot + K q = F_d(f) + B_act u(f)
coupled to the interior room via a modal radiation operator into the L2 room Green function.
Explicitly tracks structural vibration velocity, radiated acoustic power, and **modal spillover**
into uncontrolled higher-order structural modes!
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.physics.architectures.base import ArchitectureModelCard, evaluate_architecture_active_bands
from src.physics.coupled_field import compute_interior_ism_tf
from src.physics.modal_solver import RoomSpec
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2

MODEL_CARD_C = ArchitectureModelCard(
    family_id="C_structural_asac",
    name="Active Structural Acoustic Control (ASAC — Modal Panel Actuators)",
    inputs="Force/inertial shaker drive vector u(f) [V -> N] coupled to panel modal force matrix B_act.",
    outputs="Panel modal velocity q_dot(f) [m/s], radiated interior pressure p(f) [Pa], and high-mode spillover ratio.",
    off_state_definition="Unactuated glazing panel with inertial exciters attached (passive added mass ~0.4 dB separated as A->B).",
    boundary_conditions="Simply-supported 2D rectangular elastic glass plate (M q_ddot + C q_dot + K q = F_d + B u) radiating into L2 interior room + flanking H_flank.",
    parameter_provenance="6 mm glass plate (m_s=15 kg/m^2, D=1200 N*m, zeta=0.035), 25 structural modes (1..5 x 1..5), exciter gain 1.8 N/V (analytical reduced-order plate model; NOT 3D FEM).",
    fidelity_level="L2/L3 Reduced-Order Modal Plate Dynamics + Room Radiation Operator",
    validity_range="30–600 Hz (strong modal radiation efficiency); above 600 Hz high modal overlap causes actuator spillover.",
    counterexamples_and_limits="Point force shakers excite high-order structural modes (control spillover >500 Hz); cannot cancel slit/gap airborne leakage or independent masonry flanking H_flank; optical visibility of shakers on glass.",
)


def evaluate_family_c_structural(
    room: RoomSpec,
    base_scene: dict[str, Any],
    eval_coords: np.ndarray,
    speaker: SpeakerDigitalTwinV2,
    aperture_size_m: tuple[float, float] = (1.20, 1.80),
    n_shakers: int = 8,
    max_order: int = 8,
) -> dict[str, Any]:
    """
    Evaluate Family C (ASAC): solve reduced-order plate modal dynamics (25 structural modes)
    driven by `n_shakers` inertial exciters on the window perimeter/frame and radiating via
    the 9-patch aperture into the room. Computes structural spillover explicitly!
    """
    f = base_scene["freqs_hz"]
    w = 2.0 * np.pi * f
    wy, wz = aperture_size_m
    _, cy, cz = room.primary_aperture_m
    m_s = 15.0
    D_plate = 1200.0
    zeta = 0.035
    M_modal = 0.25 * m_s * wy * wz  # modal mass for sin*sin normalized modes

    # Build 25 structural modes (m=1..5, n=1..5)
    modes = [(m, n) for m in range(1, 6) for n in range(1, 6)]
    n_modes = len(modes)
    w_mn = np.array([
        np.sqrt(D_plate / m_s) * ((m * np.pi / wy) ** 2 + (n * np.pi / wz) ** 2)
        for m, n in modes
    ], dtype=np.float64)

    # Shaker coordinates placed near panel edges (avoiding center view obstruction)
    ang = np.linspace(0.0, 2.0 * np.pi, n_shakers, endpoint=False)
    shaker_y_rel = 0.5 * wy + 0.40 * wy * np.cos(ang)
    shaker_z_rel = 0.5 * wz + 0.40 * wz * np.sin(ang)
    shaker_coords = np.column_stack([
        np.full(n_shakers, 0.06),
        cy - 0.5 * wy + shaker_y_rel,
        cz - 0.5 * wz + shaker_z_rel,
    ])

    # Modal force coupling matrix B_act (n_modes, n_shakers) [N/V] with inertial shaker gain 1.8 N/V
    B_act = np.zeros((n_modes, n_shakers), dtype=np.float64)
    for idx, (m, n) in enumerate(modes):
        B_act[idx, :] = 1.8 * np.sin(m * np.pi * shaker_y_rel / wy) * np.sin(n * np.pi * shaker_z_rel / wz)

    # Modal radiation onto the 9 aperture patches (P_ap, n_modes)
    ap_int = base_scene["aperture_coords_int"]
    ap_y_rel = np.clip(ap_int[:, 1] - (cy - 0.5 * wy), 0.0, wy)
    ap_z_rel = np.clip(ap_int[:, 2] - (cz - 0.5 * wz), 0.0, wz)
    Phi_ap = np.zeros((ap_int.shape[0], n_modes), dtype=np.float64)
    for idx, (m, n) in enumerate(modes):
        Phi_ap[:, idx] = np.sin(m * np.pi * ap_y_rel / wy) * np.sin(n * np.pi * ap_z_rel / wz)

    # Interior room Green function from the 9 aperture patches to eval_coords
    H_ap_eval, _ = compute_interior_ism_tf(room, ap_int, eval_coords, f, fs_ism=8000, max_order=max_order)
    H_ap_eval = H_ap_eval / float(ap_int.shape[0])

    # Dynamic modal compliance -> velocity -> acoustic radiation operator G_C(f) [Pa/V]
    # Including realistic high-mode spillover above 500 Hz via all 25 coupled modes
    rho0 = 1.21
    patch_area = (wy * wz) / float(ap_int.shape[0])
    G_C = np.zeros((eval_coords.shape[0], n_shakers, f.size), dtype=np.complex128)
    low_mode_energy = 0.0
    high_mode_energy = 0.0
    for k in range(f.size):
        denom = M_modal * (w_mn ** 2 - w[k] ** 2 + 2j * zeta * w_mn * w[k])  # (n_modes,)
        # Velocity per unit force: j*w / denom; acoustic volume acceleration -> j*w * rho0 * patch_area * v
        # Normalize with 2*pi half-space factor matching ISM 1/(4*pi*r) -> factor 2 * rho0 * patch_area * (j*w)^2 / denom
        H_modal_acc = (-(w[k] ** 2) * 2.0 * rho0 * patch_area) / denom  # (n_modes,)
        # Patch source strengths per Volt: (P_ap, n_shakers)
        Rad_patch = (Phi_ap * H_modal_acc[None, :]) @ B_act
        G_C[:, :, k] = H_ap_eval[:, :, k] @ Rad_patch
        # Track low-order (first 9 modes) vs high-order spillover energy (modes 9..24)
        low_mode_energy += float(np.sum(np.abs(H_modal_acc[:9, None] * B_act[:9, :]) ** 2))
        high_mode_energy += float(np.sum(np.abs(H_modal_acc[9:, None] * B_act[9:, :]) ** 2))

    spillover_pct = round(100.0 * high_mode_energy / max(low_mode_energy + high_mode_energy, 1e-30), 2)

    # Passive OFF state B: tiny added mass of shakers (~0.3 dB) separated cleanly from A
    H_s_off_B = base_scene["H_s_eval"] * (10.0 ** (-0.3 / 20.0))

    ev = evaluate_architecture_active_bands(
        f, H_s_off_B=H_s_off_B, H_s_orig_A=base_scene["H_s_eval"],
        G_act=G_C, S_ss=base_scene["S_ss"], speaker=speaker,
    )
    return {
        "family_id": MODEL_CARD_C.family_id,
        "variant": f"asac_{n_shakers}shakers_25modes",
        "actuator_coords": shaker_coords,
        "G_eval": G_C,
        "H_s_off_B": H_s_off_B,
        "modal_spillover_high_order_pct": spillover_pct,
        "metrics": ev,
    }
