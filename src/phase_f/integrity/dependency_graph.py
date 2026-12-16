"""
dependency_graph.py
Phase F (F0, BUG-062) — Machine-Readable 6-State Dependency Graph & Failure Propagation Engine.

6-State Status Enum:
  `PASS` | `FAIL` | `NOT_TESTED` | `NOT_VERIFIED` | `INVALID` | `NOT_APPLICABLE`

Rules:
  - Normalizes legacy `"NOT VERIFIED"` (with space, from frozen `src/evaluation/gates.py`)
    to `"NOT_VERIFIED"` at ingestion.
  - Missing (`None`) or unrecognized evidence NEVER defaults to `PASS` (`None -> NOT_TESTED`,
    malformed/NaN -> `INVALID`).
  - Deterministic topological propagation: upstream `INVALID` > `FAIL` > `NOT_VERIFIED` > `NOT_TESTED`
    propagates downstream; a node is `PASS` if and only if its own status is `PASS` and all
    upstream dependencies are `PASS` (or `NOT_APPLICABLE`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any


class DependencyStatus(str, Enum):
    """Canonical 6-state Phase F dependency and gate status enum."""

    PASS = "PASS"
    FAIL = "FAIL"
    NOT_TESTED = "NOT_TESTED"
    NOT_VERIFIED = "NOT_VERIFIED"
    INVALID = "INVALID"
    NOT_APPLICABLE = "NOT_APPLICABLE"


_STATUS_SEVERITY: dict[DependencyStatus, int] = {
    DependencyStatus.INVALID: 5,
    DependencyStatus.FAIL: 4,
    DependencyStatus.NOT_VERIFIED: 3,
    DependencyStatus.NOT_TESTED: 2,
    DependencyStatus.PASS: 1,
    DependencyStatus.NOT_APPLICABLE: 0,
}


def normalize_status(raw_status: Any) -> DependencyStatus:
    """
    Normalize arbitrary status/bool/None inputs into the canonical 6-state DependencyStatus.
    Legacy `"NOT VERIFIED"` -> `DependencyStatus.NOT_VERIFIED`.
    `None` -> `DependencyStatus.NOT_TESTED` (NEVER `PASS`).
    """
    if raw_status is None:
        return DependencyStatus.NOT_TESTED
    if isinstance(raw_status, DependencyStatus):
        return raw_status
    if isinstance(raw_status, bool):
        return DependencyStatus.PASS if raw_status else DependencyStatus.FAIL
    if isinstance(raw_status, (int, float)):
        if isinstance(raw_status, float) and not math.isfinite(raw_status):
            return DependencyStatus.INVALID
        return DependencyStatus.INVALID
    if isinstance(raw_status, str):
        cleaned = raw_status.strip().upper().replace("-", "_").replace(" ", "_")
        if cleaned in ("PASS", "PASSED", "OK", "TRUE"):
            return DependencyStatus.PASS
        if cleaned in ("FAIL", "FAILED", "NO_GO", "FALSE"):
            return DependencyStatus.FAIL
        if cleaned in ("NOT_TESTED", "UNTESTED", "NOT_RUN"):
            return DependencyStatus.NOT_TESTED
        if cleaned in ("NOT_VERIFIED", "UNVERIFIED"):
            return DependencyStatus.NOT_VERIFIED
        if cleaned in ("NOT_APPLICABLE", "N_A", "NA"):
            return DependencyStatus.NOT_APPLICABLE
        if cleaned in ("INVALID", "NAN", "INF", "ERROR"):
            return DependencyStatus.INVALID
        return DependencyStatus.INVALID
    return DependencyStatus.INVALID


@dataclass
class DependencyNode:
    """Single node in the machine-readable verification dependency graph."""

    node_id: str
    description: str
    raw_status: DependencyStatus
    depends_on: list[str] = field(default_factory=list)
    evidence_ref: str = ""
    category: str = "integrity"
    notes: str = ""
    effective_status: DependencyStatus = DependencyStatus.NOT_TESTED
    blocked_by: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["raw_status"] = self.raw_status.value
        d["effective_status"] = self.effective_status.value
        return d


class DependencyGraph:
    """Deterministic DAG with upstream failure/unverified/invalid propagation."""

    def __init__(self, graph_id: str = "phase_f_dependency_graph") -> None:
        self.graph_id = graph_id
        self.nodes: dict[str, DependencyNode] = {}

    def add_node(
        self,
        node_id: str,
        description: str,
        raw_status: Any,
        *,
        depends_on: list[str] | tuple[str, ...] = (),
        evidence_ref: str = "",
        category: str = "integrity",
        notes: str = "",
    ) -> DependencyNode:
        norm = normalize_status(raw_status)
        node = DependencyNode(
            node_id=str(node_id),
            description=str(description),
            raw_status=norm,
            depends_on=[str(d) for d in depends_on],
            evidence_ref=str(evidence_ref),
            category=str(category),
            notes=str(notes),
            effective_status=norm,
        )
        self.nodes[node.node_id] = node
        return node

    def _topological_order(self) -> list[str]:
        visited: dict[str, int] = {}  # 0=visiting, 1=done
        order: list[str] = []

        def _dfs(nid: str) -> None:
            state = visited.get(nid)
            if state == 1:
                return
            if state == 0:
                raise ValueError(f"Cycle detected in dependency graph involving `{nid}`")
            if nid not in self.nodes:
                raise KeyError(f"Missing upstream dependency node `{nid}`")
            visited[nid] = 0
            for parent_id in self.nodes[nid].depends_on:
                _dfs(parent_id)
            visited[nid] = 1
            order.append(nid)

        for nid in sorted(self.nodes.keys()):
            _dfs(nid)
        return order

    def propagate(self) -> dict[str, DependencyStatus]:
        """Propagate upstream failures/untested/unverified/invalid states deterministically."""
        order = self._topological_order()
        for nid in order:
            node = self.nodes[nid]
            if node.raw_status == DependencyStatus.NOT_APPLICABLE:
                node.effective_status = DependencyStatus.NOT_APPLICABLE
                node.blocked_by = []
                continue

            worst_status = node.raw_status
            blockers: list[str] = []
            for pid in node.depends_on:
                p_eff = self.nodes[pid].effective_status
                if p_eff in (DependencyStatus.PASS, DependencyStatus.NOT_APPLICABLE):
                    continue
                blockers.append(f"{pid}:{p_eff.value}")
                if _STATUS_SEVERITY[p_eff] > _STATUS_SEVERITY[worst_status]:
                    worst_status = p_eff

            node.effective_status = worst_status
            node.blocked_by = blockers
        return {nid: self.nodes[nid].effective_status for nid in order}

    def summary_counts(self) -> dict[str, int]:
        self.propagate()
        counts = {s.value: 0 for s in DependencyStatus}
        for node in self.nodes.values():
            counts[node.effective_status.value] += 1
        counts["total_nodes"] = len(self.nodes)
        return counts

    def to_dict(self) -> dict[str, Any]:
        self.propagate()
        return {
            "schema_version": "5.0.0",
            "graph_id": self.graph_id,
            "allowed_statuses": [s.value for s in DependencyStatus],
            "summary_counts": self.summary_counts(),
            "nodes": [self.nodes[nid].to_dict() for nid in sorted(self.nodes.keys())],
        }

    def save_json(self, out_path: str | Path) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return p
