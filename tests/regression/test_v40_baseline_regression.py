"""Regression tests guaranteeing historical V4.0 baseline immutability and truthful gate catching."""

from __future__ import annotations

import hashlib
import json
import subprocess

from src.evaluation.reproducibility import DATA_DIR, REPO_ROOT, RESULTS_V41_DIR


def test_committed_v40_json_not_mutated():
    v40_path = DATA_DIR / "output" / "v4_quantitative_results.json"
    assert v40_path.exists()

    # Compare exact normalized bytes and parsed JSON against baseline commit 6ec8503 in git
    committed_bytes = subprocess.check_output(
        ["git", "show", "6ec8503778455c38c42ebe63f4817aac9f206493:data/output/v4_quantitative_results.json"],
        cwd=str(REPO_ROOT),
    ).replace(b"\r\n", b"\n")
    disk_bytes = v40_path.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(disk_bytes).hexdigest() == hashlib.sha256(committed_bytes).hexdigest()
    assert json.loads(disk_bytes.decode("utf-8")) == json.loads(committed_bytes.decode("utf-8"))


def test_v41_baseline_repro_verdict_if_generated():
    b_path = RESULTS_V41_DIR / "baseline_results.json"
    if not b_path.exists():
        # Allowed before pipeline has been executed; full check runs after pipeline execution
        return
    data = json.loads(b_path.read_text(encoding="utf-8"))
    assert data["historical_v40_snapshot"]["reported_p0_anc_status"] == "NO-GO"
    assert data["v40_corrected_verdict"]["overall"] == "NO-GO"
    assert data["v40_recomputed_v41_metrics"]["traffic"]["modal_80_250_hz"]["status"] == "VALID"
