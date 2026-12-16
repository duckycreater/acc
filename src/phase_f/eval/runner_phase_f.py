"""
runner_phase_f.py
Phase F — Canonical CLI Reproducibility Entrypoint (`REPRODUCE_PHASE_F.md`).

Usage:
  python -m src.phase_f.eval.runner_phase_f --stage <f0|exp01|exp02|exp03|f1_f3|f4|m3|verify|all>
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from src.utils.env_setup import configure_e_drive_env, enforce_torch_single_thread


STAGES: tuple[str, ...] = ("f0", "exp01", "exp02", "exp03", "f1_f3", "f4", "m3", "verify", "all")


def run_stage(stage: str) -> dict[str, Any]:
    """Dispatch a single Phase F milestone stage or full verification pipeline."""
    configure_e_drive_env(force=True, create_dirs=True)
    enforce_torch_single_thread()

    if stage == "f0":
        from src.phase_f.integrity.f0_audit import run_f0_integrity_audit
        return run_f0_integrity_audit()
    if stage == "exp01":
        from src.phase_f.eval.exp01_decomposition import run_exp01_decomposition
        return run_exp01_decomposition()
    if stage == "exp02":
        from src.phase_f.physics.huygens_basis import run_exp02_huygens_feasibility
        return run_exp02_huygens_feasibility()
    if stage == "exp03":
        from src.phase_f.eval.exp03_architectures import run_exp03_architectures
        return run_exp03_architectures()
    if stage == "f1_f3":
        from src.phase_f.physics.f1_f3_discovery import run_m2_f1_f3_discovery
        return run_m2_f1_f3_discovery()
    if stage == "f4":
        from src.phase_f.control.f4_streaming_anc import run_f4_occupied_room_study
        return run_f4_occupied_room_study()
    if stage == "m3":
        from src.phase_f.eval.independent_verifier import run_independent_verification
        from src.phase_f.eval.pareto_frontier import run_pareto_frontier
        from src.phase_f.eval.pro3_protocol_audit import run_pro3_protocol_audit

        pareto = run_pareto_frontier()
        pro3 = run_pro3_protocol_audit()
        ver = run_independent_verification(require_f4=True, require_pareto=True)
        return {"pareto": pareto, "pro3": pro3, "verification": ver}
    if stage == "verify":
        from src.phase_f.eval.independent_verifier import run_independent_verification
        return run_independent_verification(require_f4=True, require_pareto=True)
    if stage == "all":
        results: dict[str, Any] = {}
        for sub in ("f0", "exp01", "exp02", "exp03", "f1_f3", "f4", "m3"):
            results[sub] = run_stage(sub)
        return results
    raise ValueError(f"Unsupported Phase F stage: {stage!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AAS-Bar V5.0 Phase F Reproducibility Runner")
    parser.add_argument("--stage", required=True, choices=STAGES, help="Phase F stage to execute")
    args = parser.parse_args(argv)
    out = run_stage(args.stage)
    print(json.dumps(out, indent=2, default=str)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
