"""
split_guard.py
Programmatic Split-Isolation & File-Access Audit Guard (closes BUG-056).

Replaces hardcoded `I3_UNOPENED_RESERVE_ISOLATION = True` with runtime interception
of `builtins.open`, `io.open`, `Path.open`, `Path.read_text`, `Path.read_bytes`,
and `src.evaluation.reproducibility.load_yaml_config`, plus explicit room-ID checks
(`assert_room_ids_allowed`) and JSON audit export (`export_split_audit`).
"""

from __future__ import annotations

import builtins
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import threading
from typing import Any, Iterable

from src.evaluation.matched_benchmark import ValidationLeakageError
from src.evaluation.reproducibility import REPO_ROOT


class SplitIsolationViolationError(ValidationLeakageError):
    """Raised immediately when sealed splits or forbidden room IDs are accessed."""


_FORBIDDEN_ROOM_RE_DEV = re.compile(
    r"^(?:Y(?:0[1-9]|1[0-2])|YA0[1-6]|X(?:0[1-9]|1[0-2])|XA0[1-6]|FINAL_TEST|RESERVE)$",
    re.IGNORECASE,
)
_FORBIDDEN_ROOM_RE_FROZEN = re.compile(
    r"^(?:Y(?:0[1-9]|1[0-2])|YA0[1-6]|FINAL_TEST|RESERVE)$",
    re.IGNORECASE,
)

# Path checks target configs/data/split artifacts without false-blocking test files or
# historical `results/` hash verification.
_FORBIDDEN_SPLITS_FILE_RE = re.compile(r"(?:^|[\\/])phase_d1_splits\.yaml$", re.IGNORECASE)
_FORBIDDEN_PATH_TOKENS_DEV_RE = re.compile(
    r"(?:^|[\\/._-])(?:final_test|reserve|ya0[1-6]|y(?:0[1-9]|1[0-2])|xa0[1-6]|x(?:0[1-9]|1[0-2]))(?:$|[\\/._-])",
    re.IGNORECASE,
)
_FORBIDDEN_PATH_TOKENS_FROZEN_RE = re.compile(
    r"(?:^|[\\/._-])(?:final_test|reserve|ya0[1-6]|y(?:0[1-9]|1[0-2]))(?:$|[\\/._-])",
    re.IGNORECASE,
)

_GUARD_LOCK = threading.RLock()
_ACTIVE_GUARD: SplitIsolationGuard | None = None
_TLS = threading.local()


def _normalize_path_str(raw: Any, repo_root: Path) -> tuple[str, Path | None]:
    if isinstance(raw, int):
        return f"<fd:{raw}>", None
    try:
        p = Path(os_fspath(raw))
    except TypeError:
        return str(raw), None
    try:
        resolved = p.resolve()
    except OSError:
        resolved = p
    try:
        rel = resolved.relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        rel = resolved.as_posix()
    return rel, resolved


def os_fspath(raw: Any) -> str | Path:
    if isinstance(raw, (str, Path)):
        return raw
    if hasattr(raw, "__fspath__"):
        return raw.__fspath__()
    raise TypeError(f"Not a path-like object: {type(raw).__name__}")


def _sha256_safe(path: Path) -> str | None:
    try:
        if not path.is_file():
            return None
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


class SplitIsolationGuard:
    """
    Context manager & process-wide runtime guard enforcing sealed split isolation.
    """

    def __init__(
        self,
        mode: str = "m6_development",
        repo_root: Path | None = None,
        allow_phase_d1_splits_in_frozen: bool = False,
    ) -> None:
        if mode not in ("m6_development", "frozen_eval"):
            raise ValueError(f"Unknown SplitIsolationGuard mode: {mode!r}")
        self.mode = mode
        self.repo_root = (repo_root or REPO_ROOT).resolve()
        self.allow_phase_d1_splits_in_frozen = bool(allow_phase_d1_splits_in_frozen)

        self.access_log: list[dict[str, Any]] = []
        self.opened_config_paths: dict[str, str] = {}
        self.loaded_room_ids: list[str] = []
        self.violations: list[dict[str, Any]] = []
        self.violation_count: int = 0
        self.phase_d1_splits_yaml_opened: bool = False
        self.sealed_ids_touched: list[str] = []
        self._installed: bool = False
        self._originals: dict[str, Any] = {}

    def _is_forbidden_path(self, rel_path: str, resolved: Path | None) -> tuple[bool, str | None]:
        norm = rel_path.replace("\\", "/")
        if _FORBIDDEN_SPLITS_FILE_RE.search(norm):
            if self.mode == "frozen_eval" and self.allow_phase_d1_splits_in_frozen:
                return False, None
            self.phase_d1_splits_yaml_opened = True
            return True, "phase_d1_splits.yaml is sealed"

        # Check config/data paths (excluding test scripts and historical results hash checks)
        is_repo_cfg_or_data = False
        if resolved is not None:
            try:
                rel_repo = resolved.relative_to(self.repo_root).as_posix()
                if rel_repo.startswith(("configs/", "data/")):
                    is_repo_cfg_or_data = True
            except ValueError:
                rel_repo = norm
        else:
            rel_repo = norm

        if is_repo_cfg_or_data:
            pat = _FORBIDDEN_PATH_TOKENS_DEV_RE if self.mode == "m6_development" else _FORBIDDEN_PATH_TOKENS_FROZEN_RE
            if pat.search(rel_repo):
                return True, f"forbidden sealed config/data path: {rel_repo}"
        return False, None

    def _should_log_path(self, rel_path: str, resolved: Path | None) -> bool:
        if resolved is None:
            return False
        try:
            rel_repo = resolved.relative_to(self.repo_root).as_posix()
        except ValueError:
            return False
        if "__pycache__" in rel_repo or rel_repo.endswith(".pyc"):
            return False
        return rel_repo.startswith(("configs/", "data/", "results/"))

    def audit_path_access(self, raw_path: Any, op: str) -> None:
        if getattr(_TLS, "in_internal", False):
            return
        rel_path, resolved = _normalize_path_str(raw_path, self.repo_root)
        forbidden, reason = self._is_forbidden_path(rel_path, resolved)

        depth = getattr(_TLS, "depth", 0)
        if forbidden:
            self.violation_count += 1
            rec = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "op": op,
                "path": rel_path,
                "allowed": False,
                "reason": reason,
            }
            self.violations.append(rec)
            self.access_log.append(rec)
            raise SplitIsolationViolationError(
                f"SplitIsolationGuard ({self.mode}) blocked `{op}` on `{rel_path}`: {reason}"
            )

        if depth == 0 and self._should_log_path(rel_path, resolved):
            self.access_log.append({
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "op": op,
                "path": rel_path,
                "allowed": True,
            })
            if resolved is not None and resolved.suffix.lower() in (".yaml", ".yml"):
                if rel_path not in self.opened_config_paths:
                    _TLS.in_internal = True
                    try:
                        digest = _sha256_safe(resolved)
                    finally:
                        _TLS.in_internal = False
                    if digest is not None:
                        self.opened_config_paths[rel_path] = digest

    def check_room_ids(self, room_ids: Iterable[str]) -> list[str]:
        pat = _FORBIDDEN_ROOM_RE_DEV if self.mode == "m6_development" else _FORBIDDEN_ROOM_RE_FROZEN
        accepted: list[str] = []
        for raw_id in room_ids:
            rid = str(raw_id).strip()
            if pat.match(rid):
                self.violation_count += 1
                if rid not in self.sealed_ids_touched:
                    self.sealed_ids_touched.append(rid)
                rec = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "op": "load_room_id",
                    "room_id": rid,
                    "allowed": False,
                    "reason": f"sealed room_id `{rid}` forbidden in mode `{self.mode}`",
                }
                self.violations.append(rec)
                raise SplitIsolationViolationError(
                    f"SplitIsolationGuard ({self.mode}) blocked sealed room_id `{rid}`"
                )
            if rid not in self.loaded_room_ids:
                self.loaded_room_ids.append(rid)
            accepted.append(rid)
        return accepted

    def install_hooks(self) -> SplitIsolationGuard:
        global _ACTIVE_GUARD
        with _GUARD_LOCK:
            if self._installed:
                return self
            if _ACTIVE_GUARD is not None and _ACTIVE_GUARD is not self:
                raise RuntimeError("Another SplitIsolationGuard is already installed in this process.")

            guard = self
            orig_builtin_open = builtins.open
            orig_io_open = io.open
            orig_path_open = Path.open
            orig_path_read_text = Path.read_text
            orig_path_read_bytes = Path.read_bytes
            import src.evaluation.reproducibility as repro_mod
            orig_load_yaml = repro_mod.load_yaml_config

            self._originals = {
                "builtins_open": orig_builtin_open,
                "io_open": orig_io_open,
                "path_open": orig_path_open,
                "path_read_text": orig_path_read_text,
                "path_read_bytes": orig_path_read_bytes,
                "load_yaml_config": orig_load_yaml,
            }

            def _wrapped_builtin_open(file: Any, *args: Any, **kwargs: Any) -> Any:
                guard.audit_path_access(file, "builtins.open")
                _TLS.depth = getattr(_TLS, "depth", 0) + 1
                try:
                    return orig_builtin_open(file, *args, **kwargs)
                finally:
                    _TLS.depth -= 1

            def _wrapped_io_open(file: Any, *args: Any, **kwargs: Any) -> Any:
                guard.audit_path_access(file, "io.open")
                _TLS.depth = getattr(_TLS, "depth", 0) + 1
                try:
                    return orig_io_open(file, *args, **kwargs)
                finally:
                    _TLS.depth -= 1

            def _wrapped_path_open(self_path: Path, *args: Any, **kwargs: Any) -> Any:
                guard.audit_path_access(self_path, "Path.open")
                _TLS.depth = getattr(_TLS, "depth", 0) + 1
                try:
                    return orig_path_open(self_path, *args, **kwargs)
                finally:
                    _TLS.depth -= 1

            def _wrapped_path_read_text(self_path: Path, *args: Any, **kwargs: Any) -> str:
                guard.audit_path_access(self_path, "Path.read_text")
                _TLS.depth = getattr(_TLS, "depth", 0) + 1
                try:
                    return orig_path_read_text(self_path, *args, **kwargs)
                finally:
                    _TLS.depth -= 1

            def _wrapped_path_read_bytes(self_path: Path, *args: Any, **kwargs: Any) -> bytes:
                guard.audit_path_access(self_path, "Path.read_bytes")
                _TLS.depth = getattr(_TLS, "depth", 0) + 1
                try:
                    return orig_path_read_bytes(self_path, *args, **kwargs)
                finally:
                    _TLS.depth -= 1

            def _wrapped_load_yaml(rel_path: str | Path) -> dict[str, Any]:
                guard.audit_path_access(repro_mod.resolve_repo_path(rel_path), "load_yaml_config")
                _TLS.depth = getattr(_TLS, "depth", 0) + 1
                try:
                    return orig_load_yaml(rel_path)
                finally:
                    _TLS.depth -= 1

            builtins.open = _wrapped_builtin_open  # type: ignore[assignment]
            io.open = _wrapped_io_open  # type: ignore[assignment]
            Path.open = _wrapped_path_open  # type: ignore[method-assign]
            Path.read_text = _wrapped_path_read_text  # type: ignore[method-assign]
            Path.read_bytes = _wrapped_path_read_bytes  # type: ignore[method-assign]
            repro_mod.load_yaml_config = _wrapped_load_yaml

            self._installed = True
            _ACTIVE_GUARD = self
            return self

    def uninstall_hooks(self) -> None:
        global _ACTIVE_GUARD
        with _GUARD_LOCK:
            if not self._installed:
                return
            import src.evaluation.reproducibility as repro_mod

            builtins.open = self._originals["builtins_open"]
            io.open = self._originals["io_open"]
            Path.open = self._originals["path_open"]
            Path.read_text = self._originals["path_read_text"]
            Path.read_bytes = self._originals["path_read_bytes"]
            repro_mod.load_yaml_config = self._originals["load_yaml_config"]
            self._originals.clear()
            self._installed = False
            if _ACTIVE_GUARD is self:
                _ACTIVE_GUARD = None

    def __enter__(self) -> SplitIsolationGuard:
        return self.install_hooks()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.uninstall_hooks()

    @classmethod
    def install(
        cls,
        mode: str = "m6_development",
        repo_root: Path | None = None,
        allow_phase_d1_splits_in_frozen: bool = False,
    ) -> SplitIsolationGuard:
        """Install process-wide guard (used in worker initializers)."""
        global _ACTIVE_GUARD
        with _GUARD_LOCK:
            if _ACTIVE_GUARD is not None:
                if _ACTIVE_GUARD.mode != mode:
                    raise RuntimeError(
                        f"Active SplitIsolationGuard has mode={_ACTIVE_GUARD.mode!r}, requested {mode!r}"
                    )
                return _ACTIVE_GUARD
            return cls(
                mode=mode,
                repo_root=repo_root,
                allow_phase_d1_splits_in_frozen=allow_phase_d1_splits_in_frozen,
            ).install_hooks()

    def to_audit_dict(self) -> dict[str, Any]:
        verified = bool(
            self.violation_count == 0
            and not self.phase_d1_splits_yaml_opened
            and len(self.sealed_ids_touched) == 0
        )
        return {
            "mode": self.mode,
            "forbidden_patterns": [
                "configs/rooms/phase_d1_splits.yaml",
                "Y01-Y12",
                "YA01-YA06",
                "FINAL_TEST",
                "RESERVE",
                *(["X01-X12", "XA01-XA06"] if self.mode == "m6_development" else []),
            ],
            "n_files_opened_audited": len(self.access_log),
            "opened_config_paths": dict(sorted(self.opened_config_paths.items())),
            "loaded_room_ids": list(self.loaded_room_ids),
            "violation_count": int(self.violation_count),
            "violations": list(self.violations),
            "phase_d1_splits_yaml_opened": bool(self.phase_d1_splits_yaml_opened),
            "sealed_ids_touched": list(self.sealed_ids_touched),
            "guard_verified": verified,
            "access_log_sample": self.access_log[:100],
        }


def get_active_split_guard() -> SplitIsolationGuard | None:
    return _ACTIVE_GUARD


def assert_room_ids_allowed(room_ids: Iterable[str], mode: str = "m6_development") -> list[str]:
    guard = _ACTIVE_GUARD
    if guard is not None:
        return guard.check_room_ids(room_ids)
    pat = _FORBIDDEN_ROOM_RE_DEV if mode == "m6_development" else _FORBIDDEN_ROOM_RE_FROZEN
    out: list[str] = []
    for raw_id in room_ids:
        rid = str(raw_id).strip()
        if pat.match(rid):
            raise SplitIsolationViolationError(f"Sealed room_id `{rid}` forbidden in mode `{mode}`")
        out.append(rid)
    return out


def export_split_audit(out_path: str | Path, guard: SplitIsolationGuard | None = None) -> dict[str, Any]:
    g = guard if guard is not None else _ACTIVE_GUARD
    if g is None:
        raise RuntimeError("No SplitIsolationGuard provided or active to export.")
    payload = g.to_audit_dict()
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    _TLS.in_internal = True
    try:
        dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        _TLS.in_internal = False
    return payload
