"""
split_audit.py
Phase E0 (BUG-056 Fix) — Programmatic Split-Access Audit Guard, Full SHA-256 Manifest,
and Clean Git Freeze Verification.

Guarantees:
  - Sealed reserve splits (Y01-Y12, YA01-YA06, FINAL_TEST, RESERVE) are programmatically
    blocked during development and never returned by `load_authorized_splits`.
  - In `development` mode, `X01-X12` and `XA01-XA06` are also blocked from opening/loading.
  - Registers a single global `sys.addaudithook` dispatcher that enforces `phase_d1_splits.yaml`
    isolation whenever a `SplitAccessGuard` context is active.
  - Verifies full SHA-256 hashes of all configs, YAMLs, datasets, shortlist, and Git trees,
    and requires `git_dirty == False` at freeze and final evaluation.
  - ZERO hardcoded Windows drive/user path literals (per `test_metrics_and_gates.py`).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

import yaml


REPO_ROOT: Path = Path(__file__).resolve().parents[2]

SEALED_RESERVE_IDS: frozenset[str] = frozenset(
    [f"Y{i:02d}" for i in range(1, 13)] + [f"YA{i:02d}" for i in range(1, 7)]
)
SEALED_RESERVE_TAGS: frozenset[str] = frozenset({"FINAL_TEST", "RESERVE"})
FINAL_TEST_IDS: frozenset[str] = frozenset(
    [f"X{i:02d}" for i in range(1, 13)] + [f"XA{i:02d}" for i in range(1, 7)]
)

DEFAULT_CONFIG_FILES: tuple[str, ...] = (
    "configs/benchmarks/phase_d1_gates.yaml",
    "configs/benchmarks/phase_e_gates.yaml",
    "configs/rooms/phase_d1_splits.yaml",
    "configs/rooms/benchmark_10_rooms.yaml",
    "configs/physics/phase_d1_architectures.yaml",
    "configs/physics/transmission_models.yaml",
    "configs/speakers/drivers.yaml",
)

DEFAULT_DATASET_FILES: tuple[str, ...] = (
    "data/input/traffic_urban_noise_48k.wav",
    "data/input/construction_site_48k.wav",
    "data/input/nature_rain_stream_48k.wav",
    "data/input/karaoke_neighbor_48k.wav",
    "data/input/speech_conversation_48k.wav",
    "data/input/ambient_acoustic_music_48k.wav",
)

_SEALED_FILENAME_RE = re.compile(
    r"(?:^|[\\/._-])(y(?:0[1-9]|1[0-2])|ya0[1-6]|reserve)(?:[\\/. _-]|$)",
    re.IGNORECASE,
)
_FINAL_FILENAME_RE = re.compile(
    r"(?:^|[\\/._-])(x(?:0[1-9]|1[0-2])|xa0[1-6]|final_test)(?:[\\/. _-]|$)",
    re.IGNORECASE,
)


class SplitIsolationError(RuntimeError):
    """Raised when unauthorized split or sealed reserve data access is attempted."""


class FreezeIntegrityError(RuntimeError):
    """Raised when freeze manifest, SHA-256 verification, or clean-tree check fails."""


_ACTIVE_GUARDS: list["SplitAccessGuard"] = []
_ALLOW_AUTHORIZED_SPLITS_READ: int = 0
_HOOK_INSTALLED: bool = False


def _split_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if not _ACTIVE_GUARDS or event != "open" or not args:
        return
    target = args[0]
    if not isinstance(target, (str, os.PathLike)):
        return
    path_str = os.fspath(target)
    if not isinstance(path_str, str):
        return
    norm = path_str.replace("\\", "/")
    lower = norm.lower()
    guard = _ACTIVE_GUARDS[-1]

    if "phase_d1_splits.yaml" in lower:
        if _ALLOW_AUTHORIZED_SPLITS_READ <= 0:
            guard._record_violation(f"Direct open() of phase_d1_splits.yaml outside load_authorized_splits: {norm}")
        return

    # Only inspect project data/results/config file opens (do not interfere with Python stdlib / site-packages / src / tests)
    is_project_data = any(seg in lower for seg in ("/data/", "/results/", "/configs/"))
    if is_project_data:
        if _SEALED_FILENAME_RE.search(lower):
            guard._record_violation(f"Sealed reserve file open blocked in `{guard.integrity_mode}`: {norm}")
        elif guard.integrity_mode == "development" and _FINAL_FILENAME_RE.search(lower):
            guard._record_violation(f"Final-test file open blocked in `development` mode: {norm}")


def _ensure_audit_hook_installed() -> None:
    global _HOOK_INSTALLED
    if not _HOOK_INSTALLED:
        sys.addaudithook(_split_audit_hook)
        _HOOK_INSTALLED = True


def get_active_split_guard() -> "SplitAccessGuard | None":
    return _ACTIVE_GUARDS[-1] if _ACTIVE_GUARDS else None


def is_authorized_splits_read_active() -> bool:
    return _ALLOW_AUTHORIZED_SPLITS_READ > 0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_git(args: list[str], repo_root: Path = REPO_ROOT) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", *args],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return None


def get_runtime_cache_dir() -> Path:
    """Return runtime cache directory outside the git repo (driven by env var, zero drive literals)."""
    env_dir = os.environ.get("ACOUSTIC_CACHE_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
    else:
        p = Path(tempfile.gettempdir()) / "acoustic_cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


class SplitAccessGuard:
    """
    Programmatic split-isolation guard and audit ledger (`BUG-056`).
    Replaces hardcoded `I3_UNOPENED_RESERVE_ISOLATION = True`.
    """

    def __init__(
        self,
        integrity_mode: Literal["development", "frozen_final"] = "development",
        log_path: str | Path | None = None,
        repo_root: Path = REPO_ROOT,
    ):
        if integrity_mode not in ("development", "frozen_final"):
            raise ValueError(f"Unsupported integrity_mode={integrity_mode!r}")
        self.integrity_mode: Literal["development", "frozen_final"] = integrity_mode
        self.repo_root = Path(repo_root)
        self.log_path = Path(log_path) if log_path is not None else None
        self.executed: bool = False
        self.authorized_splits: list[str] = []
        self.room_ids_accessed: list[str] = []
        self.yaml_reads: list[dict[str, Any]] = []
        self.unauthorized_attempts: list[dict[str, Any]] = []
        self.disjointness_verified: bool = True

    def __enter__(self) -> "SplitAccessGuard":
        _ensure_audit_hook_installed()
        self.executed = True
        _ACTIVE_GUARDS.append(self)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if _ACTIVE_GUARDS and _ACTIVE_GUARDS[-1] is self:
            _ACTIVE_GUARDS.pop()
        elif self in _ACTIVE_GUARDS:
            _ACTIVE_GUARDS.remove(self)

    def _record_violation(self, reason: str) -> None:
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "reason": reason,
            "integrity_mode": self.integrity_mode,
        }
        self.unauthorized_attempts.append(entry)
        if self.log_path is not None:
            self.write_audit_report(self.log_path)
        raise SplitIsolationError(reason)

    @staticmethod
    def _extract_room_ids(raw_items: Any) -> list[str]:
        ids: list[str] = []
        if not isinstance(raw_items, list):
            return ids
        for item in raw_items:
            if isinstance(item, str):
                ids.append(item)
            elif isinstance(item, dict):
                if "room_id" in item:
                    ids.append(str(item["room_id"]))
                elif "id" in item:
                    ids.append(str(item["id"]))
        return ids

    def load_authorized_splits(
        self,
        splits_rel_path: str | Path = "configs/rooms/phase_d1_splits.yaml",
    ) -> dict[str, Any]:
        """
        The ONLY whitelisted reader of `phase_d1_splits.yaml`.
        Verifies split disjointness, NEVER exposes `Y01-Y12` / `YA01-YA06`,
        and in `development` mode returns ONLY `dev` and `val`.
        """
        global _ALLOW_AUTHORIZED_SPLITS_READ
        self.executed = True
        p = Path(splits_rel_path)
        full_path = p if p.is_absolute() else (self.repo_root / p)
        if not full_path.exists():
            raise FileNotFoundError(f"Splits config not found: {full_path}")

        _ALLOW_AUTHORIZED_SPLITS_READ += 1
        try:
            with full_path.open("r", encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh)
            splits_sha256 = _sha256_file(full_path)
        finally:
            _ALLOW_AUTHORIZED_SPLITS_READ -= 1

        if not isinstance(cfg, dict):
            raise ValueError(f"Expected dict in {full_path}")

        splits = cfg.get("splits", {})
        dev_raw = cfg.get("dev_d1_rooms", splits.get("dev", []))
        val_raw = cfg.get("val_d1_rooms", splits.get("val", []))
        final_d1_raw = cfg.get("final_test_d1_rooms", splits.get("final_d1", []))
        final_ta_raw = cfg.get("final_test_track_a_rooms", splits.get("final_track_a", []))
        res_d1_ids = self._extract_room_ids(splits.get("reserve_unopened_d1", []))
        res_ta_ids = self._extract_room_ids(splits.get("reserve_unopened_track_a", []))

        dev_ids = set(self._extract_room_ids(dev_raw))
        val_ids = set(self._extract_room_ids(val_raw))
        fin_d1_ids = set(self._extract_room_ids(final_d1_raw))
        fin_ta_ids = set(self._extract_room_ids(final_ta_raw))
        reserve_ids = set(res_d1_ids) | set(res_ta_ids) | SEALED_RESERVE_IDS

        # Verify pairwise disjointness across dev, val, final_d1/track_a, and reserve
        non_reserve_union = dev_ids | val_ids | fin_d1_ids | fin_ta_ids
        overlap_reserve = non_reserve_union & reserve_ids
        overlap_dev_val = dev_ids & val_ids
        overlap_dev_fin = (dev_ids | val_ids) & (fin_d1_ids | fin_ta_ids)
        self.disjointness_verified = bool(
            not overlap_reserve and not overlap_dev_val and not overlap_dev_fin
        )
        if not self.disjointness_verified:
            self._record_violation(
                f"Split disjointness violated: reserve_overlap={sorted(overlap_reserve)}, "
                f"dev_val={sorted(overlap_dev_val)}, dev_fin={sorted(overlap_dev_fin)}"
            )

        rel_str = (
            full_path.relative_to(self.repo_root).as_posix()
            if full_path.is_relative_to(self.repo_root)
            else full_path.as_posix()
        )
        self.yaml_reads.append(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "path": rel_str,
                "sha256": splits_sha256,
                "integrity_mode": self.integrity_mode,
            }
        )

        if self.integrity_mode == "development":
            self.authorized_splits = ["dev", "val"]
            return {
                "integrity_mode": self.integrity_mode,
                "dev": list(dev_raw),
                "val": list(val_raw),
                "splits_sha256": self.yaml_reads[-1]["sha256"],
                "disjointness_verified": self.disjointness_verified,
            }

        self.authorized_splits = ["dev", "val", "final_d1", "final_track_a"]
        return {
            "integrity_mode": self.integrity_mode,
            "dev": list(dev_raw),
            "val": list(val_raw),
            "final_d1": list(final_d1_raw),
            "final_track_a": list(final_ta_raw),
            "splits_sha256": self.yaml_reads[-1]["sha256"],
            "disjointness_verified": self.disjointness_verified,
        }

    def load_post_freeze_e7_y_split(
        self,
        freeze_manifest_path: str | Path,
        splits_rel_path: str | Path = "configs/rooms/phase_d1_splits.yaml",
    ) -> list[Any]:
        """
        Audited single-shot E7 post-freeze unsealing of `Y01-Y12` ONLY (keeping `YA01-YA06` sealed!).
        Requires `integrity_mode == 'frozen_final'` and an existing freeze manifest on disk.
        """
        global _ALLOW_AUTHORIZED_SPLITS_READ
        if self.integrity_mode != "frozen_final":
            self._record_violation("Attempted E7 Y01-Y12 unseal outside frozen_final mode")
        fm_path = Path(freeze_manifest_path)
        if not fm_path.is_file():
            self._record_violation(f"Missing freeze manifest for E7 Y01-Y12 unseal: {fm_path}")
        p = Path(splits_rel_path)
        full_path = p if p.is_absolute() else (self.repo_root / p)
        _ALLOW_AUTHORIZED_SPLITS_READ += 1
        try:
            with full_path.open("r", encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh)
            splits_sha256 = _sha256_file(full_path)
        finally:
            _ALLOW_AUTHORIZED_SPLITS_READ -= 1
        splits = cfg.get("splits", {})
        y_raw = cfg.get("reserve_unopened_d1_rooms", splits.get("reserve_unopened_d1", []))
        self.authorized_splits = list(dict.fromkeys([*self.authorized_splits, "e7_post_freeze_y01_y12"]))
        self.yaml_reads.append({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "path": full_path.relative_to(self.repo_root).as_posix() if full_path.is_relative_to(self.repo_root) else full_path.as_posix(),
            "sha256": splits_sha256,
            "integrity_mode": "frozen_final_e7_y_unseal",
            "freeze_manifest_sha256": _sha256_file(fm_path),
        })
        return list(y_raw)

    def assert_room_authorized(self, room_id: str) -> None:
        """Log room_id and block any sealed reserve (or final test in development mode)."""
        self.executed = True
        rid = str(room_id).strip()
        rid_up = rid.upper()
        if rid not in self.room_ids_accessed:
            self.room_ids_accessed.append(rid)

        if rid_up in SEALED_RESERVE_IDS or rid_up in SEALED_RESERVE_TAGS:
            self._record_violation(f"Sealed reserve room/tag `{rid}` accessed in `{self.integrity_mode}` mode")
        if self.integrity_mode == "development" and rid_up in FINAL_TEST_IDS:
            self._record_violation(f"Final-test room `{rid}` accessed in `development` mode")

    def to_audit_dict(self) -> dict[str, Any]:
        accessed_up = {r.upper() for r in self.room_ids_accessed}
        reserve_untouched = not bool(accessed_up & (SEALED_RESERVE_IDS | SEALED_RESERVE_TAGS))
        if self.integrity_mode == "development":
            final_untouched_in_dev = not bool(accessed_up & FINAL_TEST_IDS)
        else:
            final_untouched_in_dev = True

        passed = bool(
            self.executed
            and len(self.unauthorized_attempts) == 0
            and reserve_untouched
            and final_untouched_in_dev
            and self.disjointness_verified
        )
        return {
            "executed": self.executed,
            "integrity_mode": self.integrity_mode,
            "authorized_splits": list(self.authorized_splits),
            "room_ids_accessed": list(self.room_ids_accessed),
            "yaml_reads": list(self.yaml_reads),
            "unauthorized_attempts": list(self.unauthorized_attempts),
            "unauthorized_count": len(self.unauthorized_attempts),
            "reserve_ids_untouched": reserve_untouched,
            "final_ids_untouched_in_dev": final_untouched_in_dev,
            "disjointness_verified": self.disjointness_verified,
            "passed": passed,
        }

    def write_audit_report(self, out_path: str | Path) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_audit_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return p


def evaluate_i3_reserve_isolation(audit_report: dict[str, Any] | None) -> str:
    """Return 'PASS', 'FAIL', or 'NOT_TESTED' for I3 split isolation gate."""
    if not audit_report or not audit_report.get("executed", False):
        return "NOT_TESTED"
    if (
        int(audit_report.get("unauthorized_count", 1)) == 0
        and bool(audit_report.get("reserve_ids_untouched", False))
        and bool(audit_report.get("final_ids_untouched_in_dev", False))
        and bool(audit_report.get("disjointness_verified", False))
        and bool(audit_report.get("passed", False))
    ):
        return "PASS"
    return "FAIL"


def compute_git_tree_shas(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    trees: dict[str, str] = {}
    for sub in ("src", "configs", "tests", "data"):
        sha = _run_git(["rev-parse", f"HEAD:{sub}"], repo_root=repo_root)
        trees[sub] = sha or "unknown"
    return trees


def compute_code_and_config_dirty(repo_root: Path = REPO_ROOT) -> bool:
    status = _run_git(["status", "--porcelain", "--", "src", "configs", "tests", "data"], repo_root=repo_root)
    if status is None:
        return True
    return bool(status.strip())


def compute_full_freeze_manifest(
    shortlist_path: str | Path | None = None,
    config_paths: tuple[str, ...] | list[str] = DEFAULT_CONFIG_FILES,
    dataset_paths: tuple[str, ...] | list[str] = DEFAULT_DATASET_FILES,
    eval_window: dict[str, Any] | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Build complete freeze manifest with full config, dataset, shortlist, and Git tree SHA-256s."""
    cfg_hashes: dict[str, str] = {}
    for cp in config_paths:
        p = Path(cp)
        fp = p if p.is_absolute() else (repo_root / p)
        rel = fp.relative_to(repo_root).as_posix() if fp.is_relative_to(repo_root) else fp.as_posix()
        cfg_hashes[rel] = _sha256_file(fp) if fp.exists() else "MISSING"

    ds_hashes: dict[str, str] = {}
    for dp in dataset_paths:
        p = Path(dp)
        fp = p if p.is_absolute() else (repo_root / p)
        rel = fp.relative_to(repo_root).as_posix() if fp.is_relative_to(repo_root) else fp.as_posix()
        ds_hashes[rel] = _sha256_file(fp) if fp.exists() else "MISSING"

    shortlist_sha: str | None = None
    if shortlist_path is not None:
        sp = Path(shortlist_path)
        fp = sp if sp.is_absolute() else (repo_root / sp)
        shortlist_sha = _sha256_file(fp) if fp.exists() else "MISSING"

    raw_status = _run_git(["status", "--porcelain"], repo_root=repo_root) or ""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_at_freeze": _run_git(["rev-parse", "HEAD"], repo_root=repo_root) or "unknown",
        "git_branch": _run_git(["rev-parse", "--abbrev-ref", "HEAD"], repo_root=repo_root) or "unknown",
        "git_dirty_at_freeze": bool(raw_status.strip()),
        "code_and_config_dirty_at_freeze": compute_code_and_config_dirty(repo_root=repo_root),
        "git_tree_sha": compute_git_tree_shas(repo_root=repo_root),
        "shortlist_path": str(shortlist_path) if shortlist_path is not None else None,
        "shortlist_sha256": shortlist_sha,
        "config_sha256": cfg_hashes,
        "dataset_sha256": ds_hashes,
        "eval_window": eval_window or {},
    }


def verify_freeze_manifest(
    frozen_manifest_path: str | Path,
    allow_dirty: bool = False,
    repo_root: Path = REPO_ROOT,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """
    Verify frozen manifest integrity (`BUG-056`):
      1. `git_dirty_at_freeze` is False (unless `allow_dirty=True`).
      2. Current repo `git_dirty` and `code_and_config_dirty` are False (unless `allow_dirty=True`).
      3. `shortlist_sha256`, every `config_sha256`, every `dataset_sha256`, and `git_tree_sha` match.
    """
    mp = Path(frozen_manifest_path)
    full_mp = mp if mp.is_absolute() else (repo_root / mp)
    if not full_mp.exists():
        raise FileNotFoundError(f"Frozen manifest not found: {full_mp}")
    manifest = json.loads(full_mp.read_text(encoding="utf-8"))

    errors: list[str] = []
    if not allow_dirty and manifest.get("git_dirty_at_freeze", True) is not False:
        errors.append(f"git_dirty_at_freeze is {manifest.get('git_dirty_at_freeze')!r} (must be False)")

    raw_dirty = bool((_run_git(["status", "--porcelain"], repo_root=repo_root) or "").strip())
    cc_dirty = compute_code_and_config_dirty(repo_root=repo_root)
    if not allow_dirty and (raw_dirty or cc_dirty):
        errors.append(f"Working tree is dirty: git_dirty={raw_dirty}, code_and_config_dirty={cc_dirty}")

    # Shortlist SHA check
    sl_path = manifest.get("shortlist_path")
    sl_exp = manifest.get("shortlist_sha256")
    if sl_path is not None:
        fp = Path(sl_path) if Path(sl_path).is_absolute() else (repo_root / sl_path)
        actual_sl = _sha256_file(fp) if fp.exists() else "MISSING"
        if actual_sl != sl_exp:
            errors.append(f"shortlist_sha256 mismatch: expected={sl_exp}, actual={actual_sl}")

    # Config SHA checks
    cfg_map = manifest.get("config_sha256", {})
    if not cfg_map:
        errors.append("config_sha256 map is empty")
    for rel, exp in cfg_map.items():
        fp = repo_root / rel
        act = _sha256_file(fp) if fp.exists() else "MISSING"
        if act != exp:
            errors.append(f"config_sha256 mismatch for {rel}: expected={exp}, actual={act}")

    # Dataset SHA checks
    ds_map = manifest.get("dataset_sha256", {})
    if not ds_map:
        errors.append("dataset_sha256 map is empty")
    for rel, exp in ds_map.items():
        fp = repo_root / rel
        act = _sha256_file(fp) if fp.exists() else "MISSING"
        if act != exp:
            errors.append(f"dataset_sha256 mismatch for {rel}: expected={exp}, actual={act}")

    # Git tree SHA checks
    tree_exp = manifest.get("git_tree_sha", {})
    tree_act = compute_git_tree_shas(repo_root=repo_root)
    for k, exp in tree_exp.items():
        if tree_act.get(k) != exp:
            errors.append(f"git_tree_sha mismatch for {k}: expected={exp}, actual={tree_act.get(k)}")

    result = {
        "verified": len(errors) == 0,
        "errors": errors,
        "git_dirty_current": raw_dirty,
        "code_and_config_dirty_current": cc_dirty,
        "n_configs_checked": len(cfg_map),
        "n_datasets_checked": len(ds_map),
    }
    if errors and raise_on_error:
        raise FreezeIntegrityError("; ".join(errors))
    return result
