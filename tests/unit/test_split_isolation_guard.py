"""
test_split_isolation_guard.py
Unit & adversarial tests for `src/evaluation/split_guard.py` (BUG-056).
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from src.evaluation.reproducibility import REPO_ROOT, load_yaml_config
from src.evaluation.split_guard import (
    SplitIsolationGuard,
    SplitIsolationViolationError,
    assert_room_ids_allowed,
    export_split_audit,
)


def test_split_guard_blocks_all_file_open_paths_on_sealed_splits() -> None:
    sealed_rel = "configs/rooms/phase_d1_splits.yaml"
    sealed_abs = REPO_ROOT / sealed_rel

    with SplitIsolationGuard(mode="m6_development") as guard:
        with pytest.raises(SplitIsolationViolationError):
            with open(sealed_abs, "r", encoding="utf-8"):
                pass

        with pytest.raises(SplitIsolationViolationError):
            with io.open(sealed_abs, "r", encoding="utf-8"):
                pass

        with pytest.raises(SplitIsolationViolationError):
            with sealed_abs.open("r", encoding="utf-8"):
                pass

        with pytest.raises(SplitIsolationViolationError):
            sealed_abs.read_text(encoding="utf-8")

        with pytest.raises(SplitIsolationViolationError):
            sealed_abs.read_bytes()

        with pytest.raises(SplitIsolationViolationError):
            load_yaml_config(sealed_rel)

        assert guard.phase_d1_splits_yaml_opened is True
        assert guard.violation_count == 6
        audit = guard.to_audit_dict()
        assert audit["guard_verified"] is False


def test_split_guard_blocks_sealed_room_ids_and_allows_dev_val_regression() -> None:
    with SplitIsolationGuard(mode="m6_development") as guard:
        allowed = assert_room_ids_allowed(["R03", "R07", "T01", "U04", "V01", "W06"])
        assert allowed == ["R03", "R07", "T01", "U04", "V01", "W06"]

        for bad_id in ("Y01", "Y12", "YA01", "YA06", "X01", "X12", "XA01", "XA06", "FINAL_TEST", "RESERVE"):
            with pytest.raises(SplitIsolationViolationError):
                assert_room_ids_allowed([bad_id])

        assert guard.violation_count == 10
        assert set(guard.sealed_ids_touched) == {"Y01", "Y12", "YA01", "YA06", "X01", "X12", "XA01", "XA06", "FINAL_TEST", "RESERVE"}


def test_split_guard_audits_allowed_configs_and_exports_json(tmp_path: Path) -> None:
    with SplitIsolationGuard(mode="m6_development") as guard:
        cfg = load_yaml_config("configs/benchmarks/track_a_m6_gates.yaml")
        assert cfg["metadata"]["milestone"] == "M6.0"
        assert_room_ids_allowed(["R03", "W01"])

        out_json = tmp_path / "split_isolation_audit.json"
        audit = export_split_audit(out_json, guard)
        assert out_json.exists()
        assert audit["guard_verified"] is True
        assert audit["phase_d1_splits_yaml_opened"] is False
        assert audit["violation_count"] == 0
        assert "configs/benchmarks/track_a_m6_gates.yaml" in audit["opened_config_paths"]
        assert audit["loaded_room_ids"] == ["R03", "W01"]
