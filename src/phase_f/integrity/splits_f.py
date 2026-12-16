"""
splits_f.py
Phase F (F0) — Programmatic Split-Isolation Guard (`PhaseFSplitGuard`),
One-Shot Unseal Lock (`phase_f_unseal_lock.json`), and Fixed Freeze Manifest Verifier.

Fixes legacy Phase E defects without mutating frozen `src/evaluation/split_audit.py`:
  - Resolves `open()` paths via `os.path.abspath(...)` BEFORE checking `/data/`, `/results/`,
    `/configs/` so relative paths (e.g., `open("data/ya01.wav")`) cannot bypass the hook.
  - Permanently blocks `YA01–YA06` (`0` reads EVER) in all modes.
  - Blocks `PF_FINAL` (`PF_FINAL_01..12`) and `PF_RESERVE` (`PF_RESERVE_01..06`) in `development`
    mode, and authorizes at most one post-freeze unseal per split via `phase_f_unseal_lock.json`.
  - Fixes `verify_e7_freeze_integrity` key-mismatch bug (`phase_e7_benchmark.py:179`) by
    checking `config_sha256`, `dataset_sha256`, `shortlist_sha256`, and `git_tree_sha`.
  - Zero hardcoded Windows drive/user path literals.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from typing import Any, Literal

import yaml

REPO_ROOT: Path = Path(__file__).resolve().parents[3]

PF_DEV: tuple[str, ...] = tuple(f"PF_DEV_{i:02d}" for i in range(1, 7))
PF_VAL: tuple[str, ...] = tuple(f"PF_VAL_{i:02d}" for i in range(1, 7))
PF_FINAL: tuple[str, ...] = tuple(f"PF_FINAL_{i:02d}" for i in range(1, 13))
PF_RESERVE: tuple[str, ...] = tuple(f"PF_RESERVE_{i:02d}" for i in range(1, 7))

PF_DEV_IDS: frozenset[str] = frozenset(PF_DEV)
PF_VAL_IDS: frozenset[str] = frozenset(PF_VAL)
PF_FINAL_IDS: frozenset[str] = frozenset(PF_FINAL)
PF_RESERVE_IDS: frozenset[str] = frozenset(PF_RESERVE)

YA_PERMANENTLY_SEALED_IDS: frozenset[str] = frozenset(f"YA{i:02d}" for i in range(1, 7))
SEALED_RESERVE_TAGS: frozenset[str] = frozenset({"FINAL_TEST", "RESERVE", "PF_FINAL", "PF_RESERVE"})

HISTORICAL_OBSERVED_IDS: frozenset[str] = frozenset(
    [f"R{i:02d}" for i in range(1, 11)]
    + [f"T{i:02d}" for i in range(1, 5)]
    + [f"U{i:02d}" for i in range(1, 5)]
    + [f"V{i:02d}" for i in range(1, 5)]
    + [f"W{i:02d}" for i in range(1, 7)]
    + [f"VAL_D1_{i:02d}" for i in range(1, 5)]
    + [f"X{i:02d}" for i in range(1, 13)]
    + [f"XA{i:02d}" for i in range(1, 7)]
    + [f"Y{i:02d}" for i in range(1, 13)]
)

PHASE_F_DEFAULT_CONFIG_FILES: tuple[str, ...] = (
    "configs/benchmarks/phase_f_gates.yaml",
    "configs/rooms/phase_f_splits.yaml",
    "configs/rooms/benchmark_10_rooms.yaml",
    "configs/physics/phase_d1_architectures.yaml",
    "configs/physics/transmission_models.yaml",
    "configs/speakers/drivers.yaml",
)

PHASE_F_DEFAULT_DATASET_FILES: tuple[str, ...] = (
    "data/input/traffic_urban_noise_48k.wav",
    "data/input/construction_site_48k.wav",
    "data/input/nature_rain_stream_48k.wav",
    "data/input/karaoke_neighbor_48k.wav",
    "data/input/speech_conversation_48k.wav",
    "data/input/ambient_acoustic_music_48k.wav",
)

DEFAULT_UNSEAL_LOCK_REL_PATH: str = "results/v5.0/phase_f/phase_f_unseal_lock.json"

_YA_SEALED_RE = re.compile(
    r"(?:^|[\\/._-])(ya0[1-6])(?:[\\/. _-]|$)",
    re.IGNORECASE,
)
_PF_SEALED_RE = re.compile(
    r"(?:^|[\\/._-])(pf_final(?:_\d+)?|pf_reserve(?:_\d+)?)(?:[\\/. _-]|$)",
    re.IGNORECASE,
)


class SplitIsolationError(RuntimeError):
    """Raised when unauthorized split, permanently sealed YA01-YA06, or repeated unseal is attempted."""


class FreezeIntegrityError(RuntimeError):
    """Raised when freeze manifest, SHA-256 verification, or clean-tree check fails."""


_GUARD_LOCK = threading.RLock()
_HOOK_STATE = threading.local()
_ACTIVE_F_GUARDS: list["PhaseFSplitGuard"] = []
_ALLOW_PHASE_F_SPLITS_READ: int = 0
_ALLOW_PHASE_F_UNSEALED_SPLIT: str | None = None
_PHASE_F_HOOK_INSTALLED: bool = False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_room_spec_sha256(room_dict: dict[str, Any]) -> str:
    payload = {k: v for k, v in room_dict.items() if k != "spec_sha256"}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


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


def _is_frozen_split_audit_read_active() -> bool:
    try:
        from src.evaluation.split_audit import is_authorized_splits_read_active

        return bool(is_authorized_splits_read_active())
    except Exception:
        return False


def _phase_f_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if event != "open" or not args:
        return
    if getattr(_HOOK_STATE, "in_hook", False):
        return

    target = args[0]
    if isinstance(target, int) or not isinstance(target, (str, os.PathLike)):
        return

    with _GUARD_LOCK:
        if not _ACTIVE_F_GUARDS:
            return
        guard = _ACTIVE_F_GUARDS[-1]
        allow_splits = _ALLOW_PHASE_F_SPLITS_READ
        unlocked_in_session = frozenset(guard._unlocked_splits_in_session)

    try:
        raw_path = os.fspath(target)
    except TypeError:
        return
    if isinstance(raw_path, bytes):
        raw_path = raw_path.decode("utf-8", errors="replace")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return

    # Security fix: resolve relative paths via os.path.abspath BEFORE segment matching!
    abs_norm = os.path.abspath(raw_path).replace("\\", "/")
    lower = abs_norm.lower()

    if "phase_d1_splits.yaml" in lower:
        if not _is_frozen_split_audit_read_active():
            guard._record_violation(
                f"Direct open() of frozen phase_d1_splits.yaml blocked by PhaseFSplitGuard: {abs_norm}"
            )
        return

    if "phase_f_splits.yaml" in lower:
        if allow_splits <= 0:
            guard._record_violation(
                f"Direct open() of phase_f_splits.yaml outside PhaseFSplitGuard.load_authorized_splits(): {abs_norm}"
            )
        return

    is_project_data = any(seg in lower for seg in ("/data/", "/results/", "/configs/"))
    if not is_project_data:
        return

    # Permanent block on YA01-YA06 in ALL modes
    if _YA_SEALED_RE.search(lower):
        guard._record_violation(
            f"Permanently sealed YA01-YA06 file open blocked in `{guard.integrity_mode}`: {abs_norm}"
        )
        return

    # Block PF_FINAL / PF_RESERVE in development mode (or unless explicitly inside authorized unseal_once)
    pf_match = _PF_SEALED_RE.search(lower)
    if pf_match:
        token = pf_match.group(1).upper()
        if guard.integrity_mode == "development":
            guard._record_violation(
                f"Sealed Phase F file open blocked in `development` mode: {abs_norm}"
            )
            return
        if not any(token.startswith(s) for s in unlocked_in_session):
            guard._record_violation(
                f"Unsealed Phase F file open blocked without active one-shot unseal (`{token}`): {abs_norm}"
            )
            return

    # Record SHA-256 of opened .yaml/.yml config files on read
    mode_arg = str(args[1]) if len(args) > 1 and isinstance(args[1], str) else "r"
    if (lower.endswith(".yaml") or lower.endswith(".yml")) and ("r" in mode_arg or mode_arg == ""):
        _HOOK_STATE.in_hook = True
        try:
            p = Path(abs_norm)
            if p.is_file():
                rel = (
                    p.relative_to(guard.repo_root).as_posix()
                    if p.is_relative_to(guard.repo_root)
                    else p.as_posix()
                )
                guard._record_yaml_read(rel, _sha256_file(p))
        except OSError:
            pass
        finally:
            _HOOK_STATE.in_hook = False


def _ensure_phase_f_audit_hook() -> None:
    global _PHASE_F_HOOK_INSTALLED
    with _GUARD_LOCK:
        if not _PHASE_F_HOOK_INSTALLED:
            sys.addaudithook(_phase_f_audit_hook)
            _PHASE_F_HOOK_INSTALLED = True


def get_active_phase_f_guard() -> "PhaseFSplitGuard | None":
    with _GUARD_LOCK:
        return _ACTIVE_F_GUARDS[-1] if _ACTIVE_F_GUARDS else None


def assert_room_ids_allowed(
    room_ids: list[str] | tuple[str, ...] | set[str],
    *,
    integrity_mode: Literal["development", "frozen_final"] = "development",
    allow_unsealed_split: str | None = None,
) -> None:
    """
    Standalone fallback validator ensuring YA01-YA06 are NEVER allowed and
    PF_FINAL / PF_RESERVE are blocked in `development` mode even outside a context manager.
    """
    active = get_active_phase_f_guard()
    if active is not None:
        for rid in room_ids:
            active.assert_room_authorized(rid)
        return

    for raw_id in room_ids:
        rid = str(raw_id).strip().upper()
        if rid in YA_PERMANENTLY_SEALED_IDS:
            raise SplitIsolationError(f"Permanently sealed YA01-YA06 room `{raw_id}` is forbidden (0 reads EVER).")
        if integrity_mode == "development" and (rid in PF_FINAL_IDS or rid in PF_RESERVE_IDS or rid in SEALED_RESERVE_TAGS):
            raise SplitIsolationError(f"Sealed Phase F room/tag `{raw_id}` blocked in `development` mode.")
        if integrity_mode == "frozen_final":
            if rid in PF_FINAL_IDS and allow_unsealed_split != "PF_FINAL":
                raise SplitIsolationError(f"PF_FINAL room `{raw_id}` requires single-shot unseal_once('PF_FINAL', ...).")
            if rid in PF_RESERVE_IDS and allow_unsealed_split != "PF_RESERVE":
                raise SplitIsolationError(f"PF_RESERVE room `{raw_id}` requires single-shot unseal_once('PF_RESERVE', ...).")


class PhaseFSplitGuard:
    """
    Programmatic Phase F Split-Isolation Guard, YA01-YA06 permanent blocker,
    and single-shot PF_FINAL / PF_RESERVE unseal lock manager.
    """

    def __init__(
        self,
        integrity_mode: Literal["development", "frozen_final"] = "development",
        log_path: str | Path | None = None,
        repo_root: Path = REPO_ROOT,
        unseal_lock_path: str | Path | None = None,
    ):
        if integrity_mode not in ("development", "frozen_final"):
            raise ValueError(f"Unsupported integrity_mode={integrity_mode!r}")
        self.integrity_mode: Literal["development", "frozen_final"] = integrity_mode
        self.repo_root = Path(repo_root)
        self.log_path = Path(log_path) if log_path is not None else None
        self.unseal_lock_path = (
            Path(unseal_lock_path)
            if unseal_lock_path is not None
            else (self.repo_root / DEFAULT_UNSEAL_LOCK_REL_PATH)
        )
        self.executed: bool = False
        self.authorized_splits: list[str] = []
        self.room_ids_accessed: list[str] = []
        self.yaml_reads: list[dict[str, Any]] = []
        self.unauthorized_attempts: list[dict[str, Any]] = []
        self.disjointness_verified: bool = True
        self._unlocked_splits_in_session: set[str] = set()

    def __enter__(self) -> "PhaseFSplitGuard":
        _ensure_phase_f_audit_hook()
        with _GUARD_LOCK:
            self.executed = True
            _ACTIVE_F_GUARDS.append(self)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        global _ALLOW_PHASE_F_UNSEALED_SPLIT
        with _GUARD_LOCK:
            if _ACTIVE_F_GUARDS and _ACTIVE_F_GUARDS[-1] is self:
                _ACTIVE_F_GUARDS.pop()
            elif self in _ACTIVE_F_GUARDS:
                _ACTIVE_F_GUARDS.remove(self)
            if not _ACTIVE_F_GUARDS:
                _ALLOW_PHASE_F_UNSEALED_SPLIT = None
            else:
                parent = _ACTIVE_F_GUARDS[-1]
                if len(parent._unlocked_splits_in_session) == 1:
                    _ALLOW_PHASE_F_UNSEALED_SPLIT = next(iter(parent._unlocked_splits_in_session))
                else:
                    _ALLOW_PHASE_F_UNSEALED_SPLIT = None

    def _record_yaml_read(self, rel_path: str, sha256_hex: str) -> None:
        with _GUARD_LOCK:
            for item in self.yaml_reads:
                if item.get("path") == rel_path and item.get("sha256") == sha256_hex:
                    return
            self.yaml_reads.append(
                {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "path": rel_path,
                    "sha256": sha256_hex,
                    "integrity_mode": self.integrity_mode,
                }
            )

    def _record_violation(self, reason: str) -> None:
        with _GUARD_LOCK:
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
                ids.append(item.strip())
            elif isinstance(item, dict):
                if "id" in item:
                    ids.append(str(item["id"]).strip())
                elif "room_id" in item:
                    ids.append(str(item["room_id"]).strip())
        return ids

    def _read_phase_f_splits_yaml(self, splits_rel_path: str | Path) -> tuple[dict[str, Any], Path, str]:
        global _ALLOW_PHASE_F_SPLITS_READ
        p = Path(splits_rel_path)
        full_path = p if p.is_absolute() else (self.repo_root / p)
        if not full_path.exists():
            raise FileNotFoundError(f"Phase F splits config not found: {full_path}")

        with _GUARD_LOCK:
            _ALLOW_PHASE_F_SPLITS_READ += 1
        try:
            with full_path.open("r", encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh)
            splits_sha256 = _sha256_file(full_path)
        finally:
            with _GUARD_LOCK:
                _ALLOW_PHASE_F_SPLITS_READ -= 1

        if not isinstance(cfg, dict):
            raise ValueError(f"Expected dict at root of {full_path}")

        rel_str = (
            full_path.relative_to(self.repo_root).as_posix()
            if full_path.is_relative_to(self.repo_root)
            else full_path.as_posix()
        )
        self._record_yaml_read(rel_str, splits_sha256)
        return cfg, full_path, splits_sha256

    def _verify_splits_disjointness_and_hashes(self, cfg: dict[str, Any]) -> None:
        dev_raw = cfg.get("PF_DEV", [])
        val_raw = cfg.get("PF_VAL", [])
        fin_raw = cfg.get("PF_FINAL", [])
        res_raw = cfg.get("PF_RESERVE", [])

        dev_ids = set(self._extract_room_ids(dev_raw))
        val_ids = set(self._extract_room_ids(val_raw))
        fin_ids = set(self._extract_room_ids(fin_raw))
        res_ids = set(self._extract_room_ids(res_raw))

        all_pf = dev_ids | val_ids | fin_ids | res_ids
        overlaps = [
            dev_ids & val_ids,
            dev_ids & fin_ids,
            dev_ids & res_ids,
            val_ids & fin_ids,
            val_ids & res_ids,
            fin_ids & res_ids,
            all_pf & YA_PERMANENTLY_SEALED_IDS,
            all_pf & HISTORICAL_OBSERVED_IDS,
        ]
        if any(overlaps):
            self.disjointness_verified = False
            self._record_violation(f"Phase F split disjointness violated: overlaps={[sorted(o) for o in overlaps if o]}")

        # Verify each room's spec_sha256 matches its parameters
        for split_key, raw_list in (("PF_DEV", dev_raw), ("PF_VAL", val_raw), ("PF_FINAL", fin_raw), ("PF_RESERVE", res_raw)):
            for item in raw_list:
                if isinstance(item, dict) and "spec_sha256" in item:
                    expected_sha = str(item["spec_sha256"]).strip()
                    actual_sha = _canonical_room_spec_sha256(item)
                    if expected_sha != actual_sha:
                        self.disjointness_verified = False
                        self._record_violation(
                            f"Room spec_sha256 mismatch for {split_key}/{item.get('id')}: expected={expected_sha}, actual={actual_sha}"
                        )
        self.disjointness_verified = True

    def load_authorized_splits(
        self,
        splits_rel_path: str | Path = "configs/rooms/phase_f_splits.yaml",
    ) -> dict[str, Any]:
        """
        The ONLY authorized reader of `configs/rooms/phase_f_splits.yaml` for PF_DEV / PF_VAL.
        In `development` mode (and before explicit `unseal_once`), returns ONLY `PF_DEV` and `PF_VAL`.
        Never returns `YA01-YA06`, `PF_FINAL`, or `PF_RESERVE` here!
        """
        self.executed = True
        cfg, _, splits_sha256 = self._read_phase_f_splits_yaml(splits_rel_path)
        self._verify_splits_disjointness_and_hashes(cfg)

        self.authorized_splits = list(dict.fromkeys([*self.authorized_splits, "PF_DEV", "PF_VAL"]))
        return {
            "integrity_mode": self.integrity_mode,
            "PF_DEV": list(cfg.get("PF_DEV", [])),
            "PF_VAL": list(cfg.get("PF_VAL", [])),
            "splits_sha256": splits_sha256,
            "disjointness_verified": self.disjointness_verified,
            "ya01_ya06_sealed": True,
        }

    def unseal_once(
        self,
        split_name: Literal["PF_FINAL", "PF_RESERVE"],
        freeze_manifest_path: str | Path,
        splits_rel_path: str | Path = "configs/rooms/phase_f_splits.yaml",
    ) -> list[dict[str, Any]]:
        """
        Immutable one-shot post-freeze unsealing of `PF_FINAL` or `PF_RESERVE`.
        Requires:
          1. `integrity_mode == 'frozen_final'`
          2. Valid `verify_phase_f_freeze_manifest(...)` (`git_dirty == False`, matching SHA-256s)
          3. `split_name` has NEVER been unsealed previously in `phase_f_unseal_lock.json`
        """
        global _ALLOW_PHASE_F_SPLITS_READ, _ALLOW_PHASE_F_UNSEALED_SPLIT
        self.executed = True
        target = str(split_name).strip().upper()
        if target not in ("PF_FINAL", "PF_RESERVE"):
            raise ValueError(f"unseal_once only supports 'PF_FINAL' or 'PF_RESERVE', got {split_name!r}")
        if self.integrity_mode != "frozen_final":
            self._record_violation(f"Attempted unseal_once('{target}') outside `frozen_final` mode")

        fm_path = Path(freeze_manifest_path)
        full_fm = fm_path if fm_path.is_absolute() else (self.repo_root / fm_path)
        if not full_fm.is_file():
            self._record_violation(f"Missing freeze manifest for unseal_once('{target}'): {full_fm}")

        with _GUARD_LOCK:
            _ALLOW_PHASE_F_SPLITS_READ += 1
        try:
            freeze_chk = verify_phase_f_freeze_manifest(
                full_fm,
                allow_dirty=False,
                repo_root=self.repo_root,
                raise_on_error=True,
            )
        except FreezeIntegrityError as exc:
            self._record_violation(f"Freeze verification failed before unseal_once('{target}'): {exc}")
            raise
        finally:
            with _GUARD_LOCK:
                _ALLOW_PHASE_F_SPLITS_READ -= 1

        freeze_manifest_sha = _sha256_file(full_fm)
        freeze_data = json.loads(full_fm.read_text(encoding="utf-8"))

        with _GUARD_LOCK:
            lock_data: dict[str, Any] = {"schema_version": "5.0.0", "unsealed_splits": {}}
            if self.unseal_lock_path.exists():
                try:
                    lock_data = json.loads(self.unseal_lock_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    self._record_violation(f"Corrupted unseal lock file {self.unseal_lock_path}: {exc}")

            unsealed = lock_data.get("unsealed_splits", {})
            if target in unsealed:
                prev = unsealed[target]
                self._record_violation(
                    f"One-shot unseal already consumed for `{target}` at {prev.get('timestamp_utc')} "
                    f"(freeze_sha={prev.get('freeze_manifest_sha256')}); second unseal forbidden."
                )

            cfg, _, splits_sha256 = self._read_phase_f_splits_yaml(splits_rel_path)
            self._verify_splits_disjointness_and_hashes(cfg)
            rows = list(cfg.get(target, []))

            lock_entry = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "split_name": target,
                "freeze_manifest_path": (
                    full_fm.relative_to(self.repo_root).as_posix()
                    if full_fm.is_relative_to(self.repo_root)
                    else full_fm.as_posix()
                ),
                "freeze_manifest_sha256": freeze_manifest_sha,
                "git_commit_at_freeze": freeze_data.get("git_commit_at_freeze", "unknown"),
                "shortlist_sha256": freeze_data.get("shortlist_sha256"),
                "config_sha256": freeze_data.get("config_sha256", {}),
                "dataset_sha256": freeze_data.get("dataset_sha256", {}),
                "git_tree_sha": freeze_data.get("git_tree_sha", {}),
                "phase_f_splits_sha256": splits_sha256,
                "room_ids": self._extract_room_ids(rows),
                "verified_details": freeze_chk,
            }
            unsealed[target] = lock_entry
            lock_data["unsealed_splits"] = unsealed
            self.unseal_lock_path.parent.mkdir(parents=True, exist_ok=True)
            self.unseal_lock_path.write_text(
                json.dumps(lock_data, indent=2, sort_keys=True, ensure_ascii=False),
                encoding="utf-8",
            )
            self._unlocked_splits_in_session.add(target)
            self.authorized_splits = list(dict.fromkeys([*self.authorized_splits, target]))
            _ALLOW_PHASE_F_UNSEALED_SPLIT = target
        return rows

    def assert_room_authorized(self, room_id: str) -> None:
        """Record room_id and enforce YA01-YA06 permanent block + PF_FINAL/PF_RESERVE governance."""
        self.executed = True
        rid = str(room_id).strip()
        rid_up = rid.upper()
        if rid not in self.room_ids_accessed:
            self.room_ids_accessed.append(rid)

        if rid_up in YA_PERMANENTLY_SEALED_IDS:
            self._record_violation(
                f"Permanently sealed historical room `{rid}` accessed (0 reads EVER allowed)."
            )
        if self.integrity_mode == "development" and (
            rid_up in PF_FINAL_IDS or rid_up in PF_RESERVE_IDS or rid_up in SEALED_RESERVE_TAGS
        ):
            self._record_violation(
                f"Sealed Phase F room/tag `{rid}` accessed in `development` mode."
            )
        if self.integrity_mode == "frozen_final":
            if rid_up in PF_FINAL_IDS and "PF_FINAL" not in self._unlocked_splits_in_session:
                self._record_violation(
                    f"PF_FINAL room `{rid}` accessed without active unseal_once('PF_FINAL', ...)."
                )
            if rid_up in PF_RESERVE_IDS and "PF_RESERVE" not in self._unlocked_splits_in_session:
                self._record_violation(
                    f"PF_RESERVE room `{rid}` accessed without active unseal_once('PF_RESERVE', ...)."
                )

    def to_audit_dict(self) -> dict[str, Any]:
        accessed_up = {r.upper() for r in self.room_ids_accessed}
        ya_untouched = not bool(accessed_up & YA_PERMANENTLY_SEALED_IDS)
        pf_final_untouched_in_dev = (
            not bool(accessed_up & (PF_FINAL_IDS | PF_RESERVE_IDS | SEALED_RESERVE_TAGS))
            if self.integrity_mode == "development"
            else True
        )
        passed = bool(
            self.executed
            and len(self.unauthorized_attempts) == 0
            and ya_untouched
            and pf_final_untouched_in_dev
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
            "ya01_ya06_untouched": ya_untouched,
            "pf_final_and_reserve_untouched_in_dev": pf_final_untouched_in_dev,
            "disjointness_verified": self.disjointness_verified,
            "unseal_lock_path": str(self.unseal_lock_path),
            "unseal_lock_exists": self.unseal_lock_path.exists(),
            "passed": passed,
        }

    def write_audit_report(self, out_path: str | Path) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_audit_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return p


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


def compute_phase_f_freeze_manifest(
    shortlist_path: str | Path | None = None,
    config_paths: tuple[str, ...] | list[str] = PHASE_F_DEFAULT_CONFIG_FILES,
    dataset_paths: tuple[str, ...] | list[str] = PHASE_F_DEFAULT_DATASET_FILES,
    eval_window: dict[str, Any] | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """
    Build Phase F freeze manifest with uniform canonical keys:
      `config_sha256`, `dataset_sha256`, `shortlist_sha256`, `git_tree_sha`.
    """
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
        "schema_version": "5.0.0",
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


def verify_phase_f_freeze_manifest(
    frozen_manifest_path: str | Path,
    allow_dirty: bool = False,
    repo_root: Path = REPO_ROOT,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """
    Fixed Phase F freeze verifier (resolving `phase_e7_benchmark.py:179` key mismatch):
      1. Verifies `git_dirty_at_freeze == False` and current clean tree (unless `allow_dirty=True`).
      2. Verifies `shortlist_sha256` against disk.
      3. Verifies every entry in `config_sha256` (non-empty) against disk.
      4. Verifies every entry in `dataset_sha256` (non-empty) against disk.
      5. Verifies every entry in `git_tree_sha` (non-empty) against Git HEAD tree SHAs.
    """
    mp = Path(frozen_manifest_path)
    full_mp = mp if mp.is_absolute() else (repo_root / mp)
    if not full_mp.exists():
        raise FileNotFoundError(f"Phase F freeze manifest not found: {full_mp}")
    manifest = json.loads(full_mp.read_text(encoding="utf-8"))

    errors: list[str] = []
    if not allow_dirty and manifest.get("git_dirty_at_freeze", True) is not False:
        errors.append(f"git_dirty_at_freeze is {manifest.get('git_dirty_at_freeze')!r} (must be False)")

    raw_dirty = bool((_run_git(["status", "--porcelain"], repo_root=repo_root) or "").strip())
    cc_dirty = compute_code_and_config_dirty(repo_root=repo_root)
    if not allow_dirty and (raw_dirty or cc_dirty):
        errors.append(f"Working tree is dirty: git_dirty={raw_dirty}, code_and_config_dirty={cc_dirty}")

    sl_path = manifest.get("shortlist_path")
    sl_exp = manifest.get("shortlist_sha256")
    if sl_path is not None:
        fp = Path(sl_path) if Path(sl_path).is_absolute() else (repo_root / sl_path)
        actual_sl = _sha256_file(fp) if fp.exists() else "MISSING"
        if actual_sl != sl_exp:
            errors.append(f"shortlist_sha256 mismatch: expected={sl_exp}, actual={actual_sl}")

    cfg_map = manifest.get("config_sha256", {})
    if not isinstance(cfg_map, dict) or not cfg_map:
        errors.append("config_sha256 map is empty or invalid")
    else:
        for rel, exp in cfg_map.items():
            fp = repo_root / rel
            act = _sha256_file(fp) if fp.exists() else "MISSING"
            if act != exp:
                errors.append(f"config_sha256 mismatch for {rel}: expected={exp}, actual={act}")

    ds_map = manifest.get("dataset_sha256", {})
    if not isinstance(ds_map, dict) or not ds_map:
        errors.append("dataset_sha256 map is empty or invalid")
    else:
        for rel, exp in ds_map.items():
            fp = repo_root / rel
            act = _sha256_file(fp) if fp.exists() else "MISSING"
            if act != exp:
                errors.append(f"dataset_sha256 mismatch for {rel}: expected={exp}, actual={act}")

    tree_exp = manifest.get("git_tree_sha", {})
    if not isinstance(tree_exp, dict) or not tree_exp:
        errors.append("git_tree_sha map is empty or invalid")
    else:
        tree_act = compute_git_tree_shas(repo_root=repo_root)
        for k, exp in tree_exp.items():
            if tree_act.get(k) != exp:
                errors.append(f"git_tree_sha mismatch for {k}: expected={exp}, actual={tree_act.get(k)}")

    result = {
        "verified": len(errors) == 0,
        "errors": errors,
        "git_dirty_current": raw_dirty,
        "code_and_config_dirty_current": cc_dirty,
        "n_configs_checked": len(cfg_map) if isinstance(cfg_map, dict) else 0,
        "n_datasets_checked": len(ds_map) if isinstance(ds_map, dict) else 0,
        "n_git_trees_checked": len(tree_exp) if isinstance(tree_exp, dict) else 0,
    }
    if errors and raise_on_error:
        raise FreezeIntegrityError("; ".join(errors))
    return result
