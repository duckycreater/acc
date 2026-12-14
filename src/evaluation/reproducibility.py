"""
reproducibility.py
Path resolution, YAML config loading, cryptographic dataset/config hashing,
and full provenance manifest capture for AAS-Bar Acoustic Research V4.1.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

# Resolve repository root dynamically — zero hardcoded OS paths
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
CONFIGS_DIR: Path = REPO_ROOT / "configs"
DATA_DIR: Path = REPO_ROOT / "data"
RESULTS_V41_DIR: Path = REPO_ROOT / "results" / "v4.1"


def resolve_repo_path(rel_path: str | Path) -> Path:
    """Resolve a path relative to REPO_ROOT (or pass through if already absolute)."""
    p = Path(rel_path)
    return p if p.is_absolute() else (REPO_ROOT / p)


def load_yaml_config(rel_path: str | Path) -> dict[str, Any]:
    """Load and parse a YAML configuration file relative to REPO_ROOT."""
    full_path = resolve_repo_path(rel_path)
    if "phase_d1_splits.yaml" in full_path.as_posix().lower():
        from src.evaluation.split_audit import (
            get_active_split_guard,
            is_authorized_splits_read_active,
        )

        guard = get_active_split_guard()
        if guard is not None and not is_authorized_splits_read_active():
            guard._record_violation(
                f"Direct load_yaml_config('{rel_path}') blocked; use SplitAccessGuard.load_authorized_splits()"
            )
    if not full_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {full_path}")
    with full_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of {full_path}, got {type(data).__name__}")
    return data


def file_sha256(path: str | Path) -> str:
    """Return hex SHA-256 checksum of a file."""
    p = resolve_repo_path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_git(args: list[str]) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", *args],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return None


def collect_run_manifest(
    seed: int,
    config_paths: list[str | Path] | None = None,
    dataset_paths: list[str | Path] | None = None,
    eval_window: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture complete run provenance for reproducibility audit."""
    pkgs = [
        "numpy",
        "scipy",
        "matplotlib",
        "pyroomacoustics",
        "soundfile",
        "numba",
        "PyYAML",
        "pytest",
    ]
    pkg_versions: dict[str, str] = {}
    for pkg in pkgs:
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = "not_installed"

    cfg_hashes: dict[str, str] = {}
    for cp in (config_paths or []):
        p = resolve_repo_path(cp)
        rel = p.relative_to(REPO_ROOT).as_posix() if p.is_relative_to(REPO_ROOT) else p.as_posix()
        cfg_hashes[rel] = file_sha256(p) if p.exists() else "MISSING"

    ds_hashes: dict[str, str] = {}
    for dp in (dataset_paths or []):
        p = resolve_repo_path(dp)
        rel = p.relative_to(REPO_ROOT).as_posix() if p.is_relative_to(REPO_ROOT) else p.as_posix()
        ds_hashes[rel] = file_sha256(p) if p.exists() else "MISSING"

    status_porcelain = _run_git(["status", "--porcelain"]) or ""
    cc_porcelain = _run_git(["status", "--porcelain", "--", "src", "configs", "tests", "data"]) or ""
    git_tree_sha = {
        sub: (_run_git(["rev-parse", f"HEAD:{sub}"]) or "unknown")
        for sub in ("src", "configs", "tests", "data")
    }
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _run_git(["rev-parse", "HEAD"]) or "unknown",
        "git_branch": _run_git(["rev-parse", "--abbrev-ref", "HEAD"]) or "unknown",
        "git_dirty": bool(status_porcelain.strip()),
        "code_and_config_dirty": bool(cc_porcelain.strip()),
        "git_tree_sha": git_tree_sha,
        "random_seed": int(seed),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "package_versions": pkg_versions,
        "config_sha256": cfg_hashes,
        "dataset_sha256": ds_hashes,
        "eval_window": eval_window or {},
    }


def save_json(data: Any, path: str | Path) -> Path:
    """Write deterministic indented JSON with UTF-8 encoding."""
    out = resolve_repo_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    return out
