"""Environment redirection and single-thread BLAS/OMP/Torch enforcement for drive E:."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import threading
from typing import Any
import uuid

DEFAULT_CACHE_ROOT = "E:/acoustic_cache"
DEFAULT_PIP_CACHE_DIR = "E:/PythonCache/pip"
SINGLE_THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
REQUIRED_CACHE_ENV_VARS: tuple[str, ...] = (
    "TEMP",
    "TMP",
    "TMPDIR",
    "NUMBA_CACHE_DIR",
    "MPLCONFIGDIR",
    "TORCH_HOME",
    "XDG_CACHE_HOME",
    "PIP_CACHE_DIR",
    "ACOUSTIC_CACHE_DIR",
    "ACOUSTIC_SCHEDULER_DIR",
)


def enforce_torch_single_thread() -> bool:
    """Enforce single-thread CPU execution in PyTorch if installed."""
    try:
        import torch  # noqa: WPS433 — intentional lazy import
    except ImportError:
        return False

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch raises RuntimeError if interop threads are changed after init.
        pass
    return True


def _is_valid_e_drive_dir(path_value: str) -> bool:
    if not path_value:
        return False
    try:
        if not _is_on_e_drive(path_value):
            return False
        p = Path(path_value)
        if p.exists() and not p.is_dir():
            return False
        for parent in p.parents:
            if parent.exists() and not parent.is_dir():
                return False
        return True
    except (OSError, ValueError):
        return False


def configure_e_drive_env(
    cache_root: str | Path | None = None,
    pip_cache_dir: str | Path | None = None,
    force: bool = True,
    create_dirs: bool = True,
) -> dict[str, str]:
    """Configure temp, cache, and single-thread BLAS/OMP env vars on drive E:.

    Must be called before importing matplotlib, numba, or torch when possible.
    """
    root_path = Path(cache_root) if cache_root is not None else Path(DEFAULT_CACHE_ROOT)
    pip_path = Path(pip_cache_dir) if pip_cache_dir is not None else Path(DEFAULT_PIP_CACHE_DIR)

    existing_sched = os.environ.get("ACOUSTIC_SCHEDULER_DIR", "").strip()
    preserve_sched = _is_valid_e_drive_dir(existing_sched)

    dir_mapping: dict[str, Path] = {
        "TEMP": root_path / "tmp",
        "TMP": root_path / "tmp",
        "TMPDIR": root_path / "tmp",
        "NUMBA_CACHE_DIR": root_path / "numba",
        "MPLCONFIGDIR": root_path / "mpl",
        "TORCH_HOME": root_path / "torch",
        "XDG_CACHE_HOME": root_path,
        "ACOUSTIC_CACHE_DIR": root_path,
        "ACOUSTIC_SCHEDULER_DIR": Path(existing_sched) if preserve_sched else (root_path / "scheduler"),
        "PIP_CACHE_DIR": pip_path,
    }

    if create_dirs:
        for path in dir_mapping.values():
            path.mkdir(parents=True, exist_ok=True)

    desired: dict[str, str] = {key: str(path) for key, path in dir_mapping.items()}
    if preserve_sched:
        desired["ACOUSTIC_SCHEDULER_DIR"] = existing_sched
    desired["PIP_CONFIG_FILE"] = "NUL"
    desired["PYTHONNOUSERSITE"] = "1"
    desired["PYTHONDONTWRITEBYTECODE"] = "1"
    for var in SINGLE_THREAD_ENV_VARS:
        desired[var] = "1"

    applied: dict[str, str] = {}
    for key, val in desired.items():
        if force:
            os.environ[key] = val
            applied[key] = val
        else:
            applied[key] = os.environ.setdefault(key, val)

    # Clear cached tempdir so tempfile.gettempdir() re-reads TEMP/TMP.
    tempfile.tempdir = None

    if "torch" in sys.modules:
        enforce_torch_single_thread()

    return applied


def _is_on_e_drive(path_value: str) -> bool:
    if not path_value or not str(path_value).strip():
        return False
    p = Path(path_value)
    return bool(p.drive.upper() == "E:" and p.root in ("\\", "/"))


def verify_e_drive_env(
    require_e_drive: bool = True,
    check_writable: bool = True,
) -> dict[str, Any]:
    """Verify cache/temp redirection and single-thread environment settings."""
    violations: list[str] = []
    env_snapshot: dict[str, str] = {}

    for var in REQUIRED_CACHE_ENV_VARS:
        val = os.environ.get(var, "")
        env_snapshot[var] = val
        if not val:
            violations.append(f"{var} is not set")
            continue
        if require_e_drive and not _is_on_e_drive(val):
            violations.append(f"{var} does not resolve to drive E: ({val})")
        path = Path(val)
        if check_writable:
            if not path.exists() or not path.is_dir():
                violations.append(f"{var} directory does not exist: {val}")
            else:
                probe = path / f".env_probe_{os.getpid()}_{threading.get_ident()}_{uuid.uuid4().hex[:6]}"
                try:
                    probe.write_text("ok", encoding="utf-8")
                    probe.unlink()
                except OSError as exc:
                    violations.append(f"{var} is not writable ({val}): {exc}")

    for var in SINGLE_THREAD_ENV_VARS:
        val = os.environ.get(var, "")
        env_snapshot[var] = val
        if val != "1":
            violations.append(f"{var} expected '1', got '{val}'")

    py_no_user = os.environ.get("PYTHONNOUSERSITE", "")
    env_snapshot["PYTHONNOUSERSITE"] = py_no_user
    if py_no_user != "1":
        violations.append(f"PYTHONNOUSERSITE expected '1', got '{py_no_user}'")

    tempfile.tempdir = None
    tempdir = tempfile.gettempdir()
    if require_e_drive and not _is_on_e_drive(tempdir):
        violations.append(f"tempfile.gettempdir() is not on drive E: ({tempdir})")

    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "env": env_snapshot,
        "tempdir": tempdir,
    }
