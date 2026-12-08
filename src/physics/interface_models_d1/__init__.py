"""
Phase D.1 (D1.5) Physical Interface & Coupled Multi-Fidelity Architecture Models.
"""

from src.physics.interface_models_d1.device_twins_d1 import (
    ImpedanceCellTwinD1,
    StructuralExciterTwinD1,
    load_d15_device_twins,
)
from src.physics.interface_models_d1.fem_primary_skfem import (
    Helmholtz2DFEMSkfem,
    run_skfem_mesh_convergence_audit,
)
from src.physics.interface_models_d1.ref_solver_numpy import (
    Helmholtz2DFDReferenceNumpy,
    cross_verify_skfem_vs_numpy_reference,
)
from src.physics.interface_models_d1.families_d1 import (
    run_d15_architecture_benchmark,
)

__all__ = [
    "ImpedanceCellTwinD1",
    "StructuralExciterTwinD1",
    "load_d15_device_twins",
    "Helmholtz2DFEMSkfem",
    "run_skfem_mesh_convergence_audit",
    "Helmholtz2DFDReferenceNumpy",
    "cross_verify_skfem_vs_numpy_reference",
    "run_d15_architecture_benchmark",
]
