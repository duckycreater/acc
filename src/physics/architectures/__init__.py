"""Phase D (D3) 5-Family Active Acoustic Architecture Suite."""

from src.physics.architectures.base import ArchitectureModelCard, evaluate_architecture_active_bands
from src.physics.architectures.boundary import MODEL_CARD_A, build_boundary_actuator_coords, evaluate_family_a_boundary
from src.physics.architectures.cavity import MODEL_CARD_D, evaluate_family_d_cavity
from src.physics.architectures.impedance import MODEL_CARD_B, evaluate_family_b_impedance
from src.physics.architectures.structural import MODEL_CARD_C, evaluate_family_c_structural
from src.physics.architectures.volumetric import (
    MODEL_CARD_E,
    build_volumetric_actuator_coords,
    evaluate_family_e_volumetric,
    run_d3_architecture_comparison,
)

__all__ = [
    "ArchitectureModelCard",
    "MODEL_CARD_A",
    "MODEL_CARD_B",
    "MODEL_CARD_C",
    "MODEL_CARD_D",
    "MODEL_CARD_E",
    "build_boundary_actuator_coords",
    "build_volumetric_actuator_coords",
    "evaluate_architecture_active_bands",
    "evaluate_family_a_boundary",
    "evaluate_family_b_impedance",
    "evaluate_family_c_structural",
    "evaluate_family_d_cavity",
    "evaluate_family_e_volumetric",
    "run_d3_architecture_comparison",
]
