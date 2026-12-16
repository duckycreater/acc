"""Phase F (M1/M3) Evaluation, EXP-01/EXP-03, Pareto Frontier, and Pro3 Protocol Audit."""

from src.phase_f.eval.exp01_decomposition import run_exp01_decomposition
from src.phase_f.eval.exp03_architectures import run_exp03_architectures
from src.phase_f.eval.independent_verifier import run_independent_verification
from src.phase_f.eval.pareto_frontier import build_pareto_frontier_entries, run_pareto_frontier
from src.phase_f.eval.pro3_protocol_audit import (
    PRO3_ACTIVE_ONLY_STATUS,
    PublishedSourceEvidence,
    audit_protocol_document,
    audit_published_pro3_claims,
    compute_ear_canal_vs_room_physics_comparison,
    run_pro3_protocol_audit,
    validate_three_state_fixture_submission,
)
from src.phase_f.eval.runner_phase_f import run_stage

__all__ = [
    "PRO3_ACTIVE_ONLY_STATUS",
    "PublishedSourceEvidence",
    "audit_protocol_document",
    "audit_published_pro3_claims",
    "build_pareto_frontier_entries",
    "compute_ear_canal_vs_room_physics_comparison",
    "run_exp01_decomposition",
    "run_exp03_architectures",
    "run_independent_verification",
    "run_pareto_frontier",
    "run_pro3_protocol_audit",
    "run_stage",
    "validate_three_state_fixture_submission",
]
