"""
gates.py
Evidence-driven acceptance gate engine for AAS-Bar V4.1 (Roadmap Section 02 & 11).

Rules:
  - Never hardcode PASS or GO.
  - Any NaN/Inf or malformed evidence -> INVALID.
  - Any mandatory FAIL -> overall NO-GO.
  - Any missing/unrun mandatory gate -> NOT VERIFIED.
  - All mandatory PASS -> GO FOR <NEXT_STAGE> (never PCB sign-off from Phase A oracle).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

GateStatus = Literal["PASS", "FAIL", "NOT_TESTED", "NOT VERIFIED", "INVALID"]


@dataclass
class GateResult:
    gate_id: str
    description: str
    mandatory: bool
    status: GateStatus
    measured_value: float | str | None
    threshold: str
    evidence_ref: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_valid_number(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        f = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f)


def evaluate_min_threshold_gate(
    gate_id: str,
    description: str,
    value: Any,
    min_required: float,
    unit: str,
    evidence_ref: str,
    mandatory: bool = True,
    notes: str = "",
) -> GateResult:
    """Evaluate a `value >= min_required` gate with strict INVALID/NOT VERIFIED handling."""
    if value is None:
        return GateResult(
            gate_id=gate_id,
            description=description,
            mandatory=mandatory,
            status="NOT VERIFIED",
            measured_value=None,
            threshold=f">= {min_required} {unit}",
            evidence_ref=evidence_ref,
            notes=notes or "Missing measurement / test not executed",
        )
    if not _is_valid_number(value):
        return GateResult(
            gate_id=gate_id,
            description=description,
            mandatory=mandatory,
            status="INVALID",
            measured_value=str(value),
            threshold=f">= {min_required} {unit}",
            evidence_ref=evidence_ref,
            notes=notes or "Non-finite (NaN/Inf) or non-numeric measurement",
        )
    val_f = float(value)
    status: GateStatus = "PASS" if val_f >= min_required else "FAIL"
    return GateResult(
        gate_id=gate_id,
        description=description,
        mandatory=mandatory,
        status=status,
        measured_value=round(val_f, 4),
        threshold=f">= {min_required} {unit}",
        evidence_ref=evidence_ref,
        notes=notes,
    )


def evaluate_max_threshold_gate(
    gate_id: str,
    description: str,
    value: Any,
    max_allowed: float,
    unit: str,
    evidence_ref: str,
    mandatory: bool = True,
    notes: str = "",
) -> GateResult:
    """Evaluate a `value <= max_allowed` gate with strict INVALID/NOT VERIFIED handling."""
    if value is None:
        return GateResult(
            gate_id=gate_id,
            description=description,
            mandatory=mandatory,
            status="NOT VERIFIED",
            measured_value=None,
            threshold=f"<= {max_allowed} {unit}",
            evidence_ref=evidence_ref,
            notes=notes or "Missing measurement / test not executed",
        )
    if not _is_valid_number(value):
        return GateResult(
            gate_id=gate_id,
            description=description,
            mandatory=mandatory,
            status="INVALID",
            measured_value=str(value),
            threshold=f"<= {max_allowed} {unit}",
            evidence_ref=evidence_ref,
            notes=notes or "Non-finite (NaN/Inf) or non-numeric measurement",
        )
    val_f = float(value)
    status: GateStatus = "PASS" if val_f <= max_allowed else "FAIL"
    return GateResult(
        gate_id=gate_id,
        description=description,
        mandatory=mandatory,
        status=status,
        measured_value=round(val_f, 4),
        threshold=f"<= {max_allowed} {unit}",
        evidence_ref=evidence_ref,
        notes=notes,
    )


def evaluate_boolean_gate(
    gate_id: str,
    description: str,
    passed: bool | None,
    evidence_ref: str,
    mandatory: bool = True,
    notes: str = "",
) -> GateResult:
    """Evaluate a boolean verification gate (None -> NOT VERIFIED)."""
    if passed is None:
        status: GateStatus = "NOT VERIFIED"
        val_repr: str | None = None
    elif not isinstance(passed, bool):
        status = "INVALID"
        val_repr = str(passed)
    else:
        status = "PASS" if passed else "FAIL"
        val_repr = "PASS" if passed else "FAIL"
    return GateResult(
        gate_id=gate_id,
        description=description,
        mandatory=mandatory,
        status=status,
        measured_value=val_repr,
        threshold="PASS",
        evidence_ref=evidence_ref,
        notes=notes,
    )


def evaluate_tri_state_gate(
    gate_id: str,
    description: str,
    status_or_bool: bool | str | None,
    evidence_ref: str,
    mandatory: bool = True,
    notes: str = "",
) -> GateResult:
    """
    Evaluate a tri/multi-state verification gate (BUG-052 fix):
      - True / "PASS" -> "PASS"
      - False / "FAIL" -> "FAIL"
      - None / "NOT_TESTED" -> "NOT_TESTED"
      - "NOT VERIFIED" -> "NOT VERIFIED"
      - Anything else -> "INVALID"
    """
    if status_or_bool is None or status_or_bool == "NOT_TESTED":
        status: GateStatus = "NOT_TESTED"
        val_repr: str | None = "NOT_TESTED"
    elif status_or_bool == "NOT VERIFIED":
        status = "NOT VERIFIED"
        val_repr = "NOT VERIFIED"
    elif isinstance(status_or_bool, bool):
        status = "PASS" if status_or_bool else "FAIL"
        val_repr = status
    elif status_or_bool in ("PASS", "FAIL", "INVALID"):
        status = status_or_bool  # type: ignore[assignment]
        val_repr = str(status_or_bool)
    else:
        status = "INVALID"
        val_repr = str(status_or_bool)
    return GateResult(
        gate_id=gate_id,
        description=description,
        mandatory=mandatory,
        status=status,
        measured_value=val_repr,
        threshold="PASS",
        evidence_ref=evidence_ref,
        notes=notes,
    )


def compute_overall_verdict(
    gates: list[GateResult],
    pass_verdict: str = "GO FOR M3/M4 RESEARCH",
) -> dict[str, Any]:
    """
    Deterministic gate aggregation (Roadmap Section 02 + BUG-052):
      1. Any mandatory INVALID -> INVALID
      2. Any mandatory FAIL -> NO-GO
      3. Empty mandatory or any mandatory NOT VERIFIED -> NOT VERIFIED
      4. Any mandatory NOT_TESTED -> NOT_TESTED
      5. Otherwise -> pass_verdict
    """
    mandatory = [g for g in gates if g.mandatory]
    advisory = [g for g in gates if not g.mandatory]

    if any(g.status == "INVALID" for g in mandatory):
        overall = "INVALID"
    elif any(g.status == "FAIL" for g in mandatory):
        overall = "NO-GO"
    elif not mandatory or any(g.status == "NOT VERIFIED" for g in mandatory):
        overall = "NOT VERIFIED"
    elif any(g.status == "NOT_TESTED" for g in mandatory):
        overall = "NOT_TESTED"
    elif any(g.status != "PASS" for g in mandatory):
        overall = "NOT VERIFIED"
    else:
        overall = pass_verdict

    return {
        "overall": overall,
        "mandatory_summary": {
            "total": len(mandatory),
            "pass": sum(1 for g in mandatory if g.status == "PASS"),
            "fail": sum(1 for g in mandatory if g.status == "FAIL"),
            "not_tested": sum(1 for g in mandatory if g.status == "NOT_TESTED"),
            "not_verified": sum(1 for g in mandatory if g.status == "NOT VERIFIED"),
            "invalid": sum(1 for g in mandatory if g.status == "INVALID"),
        },
        "advisory_summary": {
            "total": len(advisory),
            "pass": sum(1 for g in advisory if g.status == "PASS"),
            "fail": sum(1 for g in advisory if g.status == "FAIL"),
            "not_tested": sum(1 for g in advisory if g.status == "NOT_TESTED"),
            "not_verified": sum(1 for g in advisory if g.status == "NOT VERIFIED"),
            "invalid": sum(1 for g in advisory if g.status == "INVALID"),
        },
        "gates": [g.to_dict() for g in gates],
    }
