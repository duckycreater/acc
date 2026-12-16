"""
Phase F Acoustic Physics & Interface Architecture (`src/phase_f/physics/`).

Exports physically consistent 3D ISM/Helmholtz Monte Carlo disturbance modeling
and Huygens interface basis feasibility & derivation tools.
"""

from src.phase_f.physics.physical_mc_disturbance import (
    ALL_8_NOISE_CLASSES,
    MonteCarloRoomSpec,
    Physical3DISMDisturbancePlant,
    _apply_secondary_path_mismatch,
    _bootstrap_ci95,
    _classify_failure_cluster,
    _compute_nonuniform_materials,
    _lhs_unit,
    build_perturbed_speaker_twin,
    build_physical_3d_ism_disturbance_plant,
    compute_mc_scene_and_mon_rirs,
    compute_physical_disturbance_rirs,
    evaluate_full_episode_si_bounds,
    generate_monte_carlo_rooms,
    verify_3d_spatial_coherence,
)

__all__ = [
    "ALL_8_NOISE_CLASSES",
    "MonteCarloRoomSpec",
    "Physical3DISMDisturbancePlant",
    "_apply_secondary_path_mismatch",
    "_bootstrap_ci95",
    "_classify_failure_cluster",
    "_compute_nonuniform_materials",
    "_lhs_unit",
    "build_perturbed_speaker_twin",
    "build_physical_3d_ism_disturbance_plant",
    "compute_mc_scene_and_mon_rirs",
    "compute_physical_disturbance_rirs",
    "evaluate_full_episode_si_bounds",
    "generate_monte_carlo_rooms",
    "verify_3d_spatial_coherence",
]
