"""Cross-process, cross-worktree RAM-aware compute scheduler for drive E:.

Coordinates heavy simulation, optimization, FEM/BEM, and Monte Carlo tasks
between Track A and Track B under a shared 24 GB host RAM envelope:
- Soft target: < 19.0 GB system RAM used
- Hard ceiling: 21.42 GB (< 90% of 23.80 GB usable RAM)
- Priority: Track A (priority=1) preempts Track B (priority=2)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import threading
import time
from typing import Any, Callable, Literal
import uuid

import psutil

from src.utils.env_setup import configure_e_drive_env, enforce_torch_single_thread

if os.name == "nt":
    import msvcrt
else:  # pragma: no cover - non-Windows fallback
    import fcntl

DEFAULT_SCHEDULER_DIR = "E:/acoustic_cache/scheduler"
DEFAULT_TARGET_USED_GB = 19.0
DEFAULT_HARD_CEILING_GB = 21.42
DEFAULT_MAX_RAM_PERCENT = 90.0
DEFAULT_TRACK_PRIORITIES: dict[str, int] = {
    "track_a": 1,
    "track_b": 2,
}


class ResourceSchedulerTimeoutError(TimeoutError):
    """Raised when a compute slot cannot be acquired within timeout_s."""


@dataclass(frozen=True)
class RamSnapshot:
    """Point-in-time host RAM snapshot in GiB."""

    total_gb: float
    available_gb: float
    used_gb: float
    percent: float
    timestamp_utc: str


@dataclass
class SchedulerConfig:
    """Configuration for cross-process RAM-aware compute scheduling."""

    scheduler_dir: Path | str | None = None
    target_used_gb: float = DEFAULT_TARGET_USED_GB
    hard_ceiling_gb: float = DEFAULT_HARD_CEILING_GB
    max_ram_percent: float = DEFAULT_MAX_RAM_PERCENT
    poll_interval_s: float = 1.0
    mutex_timeout_s: float = 10.0
    lease_ttl_s: float = 120.0
    heartbeat_interval_s: float = 30.0
    allow_serial_above_target: bool = True
    max_workers_cap: int = 14
    enforce_env: bool = True
    enforce_torch: bool = True

    def resolved_scheduler_dir(self) -> Path:
        if self.scheduler_dir is not None:
            return Path(self.scheduler_dir)
        env_dir = os.environ.get("ACOUSTIC_SCHEDULER_DIR", "").strip()
        if env_dir:
            return Path(env_dir)
        return Path(DEFAULT_SCHEDULER_DIR)


def _utc_iso(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc)
    return dt.isoformat()


def get_ram_snapshot() -> RamSnapshot:
    """Read live system virtual memory usage via psutil."""
    vm = psutil.virtual_memory()
    gib = float(1024 ** 3)
    total_gb = vm.total / gib
    available_gb = vm.available / gib
    used_gb = max(0.0, (vm.total - vm.available) / gib)
    return RamSnapshot(
        total_gb=total_gb,
        available_gb=available_gb,
        used_gb=used_gb,
        percent=float(vm.percent),
        timestamp_utc=_utc_iso(),
    )


def _default_rss_gb(pid: int) -> float | None:
    try:
        proc = psutil.Process(pid)
        return float(proc.memory_info().rss) / float(1024 ** 3)
    except (psutil.Error, OSError):
        return None


def _default_pid_create_time(pid: int) -> float | None:
    try:
        return float(psutil.Process(pid).create_time())
    except (psutil.Error, OSError):
        return None


def _detect_worktree_label() -> str:
    return Path(__file__).resolve().parents[2].name


@dataclass
class SlotHandle:
    """Context-managed handle representing an active compute slot lease."""

    slot_id: str
    track: str
    priority: int
    est_ram_gb: float
    pid: int
    scheduler_dir: Path
    acquired_at_utc: str
    ram_snapshot: RamSnapshot
    recommended_workers: int
    throttled_mode: bool = False
    released: bool = False
    _scheduler: ResourceScheduler | None = field(default=None, repr=False, compare=False)
    _stop_event: threading.Event = field(default_factory=threading.Event, repr=False, compare=False)
    _heartbeat_thread: threading.Thread | None = field(default=None, repr=False, compare=False)

    def start_heartbeat(self, interval_s: float) -> None:
        if interval_s <= 0 or self._scheduler is None or self._heartbeat_thread is not None:
            return

        def _beat() -> None:
            while not self._stop_event.wait(interval_s):
                if self.released:
                    break
                try:
                    self._scheduler.heartbeat(self.slot_id)
                except OSError:
                    break

        t = threading.Thread(
            target=_beat,
            name=f"scheduler-hb-{self.slot_id}",
            daemon=True,
        )
        self._heartbeat_thread = t
        t.start()

    def heartbeat(self) -> bool:
        if self.released or self._scheduler is None:
            return False
        return self._scheduler.heartbeat(self.slot_id)

    def release(self) -> None:
        if self.released:
            return
        self.released = True
        self._stop_event.set()
        if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
            self._heartbeat_thread.join(timeout=1.0)
        if self._scheduler is not None:
            self._scheduler.release_slot(self.slot_id)

    def __enter__(self) -> SlotHandle:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()


class ResourceScheduler:
    """Cross-process RAM-aware compute scheduler backed by E: lock/state files."""

    _PROCESS_RLOCK = threading.RLock()

    def __init__(
        self,
        config: SchedulerConfig | None = None,
        *,
        ram_provider: Callable[[], RamSnapshot] | None = None,
        rss_provider: Callable[[int], float | None] | None = None,
        pid_exists_fn: Callable[[int], bool] | None = None,
        pid_create_time_fn: Callable[[int], float | None] | None = None,
        wall_clock_fn: Callable[[], float] | None = None,
        mono_clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.config = config or SchedulerConfig()
        self.scheduler_dir = self.config.resolved_scheduler_dir()
        self.mutex_path = self.scheduler_dir / "mutex.lock"
        self.state_path = self.scheduler_dir / "state.json"

        self._ram_provider = ram_provider or get_ram_snapshot
        self._rss_provider = rss_provider or _default_rss_gb
        self._pid_exists = pid_exists_fn or psutil.pid_exists
        self._pid_create_time = pid_create_time_fn or _default_pid_create_time
        self._wall_clock = wall_clock_fn or time.time
        self._mono_clock = mono_clock_fn or time.monotonic
        self._sleep = sleep_fn or time.sleep

    def _ensure_dir(self) -> None:
        self.scheduler_dir.mkdir(parents=True, exist_ok=True)

    def _with_mutex(self, fn: Callable[[dict[str, Any]], tuple[dict[str, Any], Any]]) -> Any:
        self._ensure_dir()
        deadline = self._mono_clock() + self.config.mutex_timeout_s

        with self._PROCESS_RLOCK:
            fd = os.open(str(self.mutex_path), os.O_CREAT | os.O_RDWR)
            locked = False
            try:
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"\0")
                while True:
                    try:
                        if os.name == "nt":
                            os.lseek(fd, 0, os.SEEK_SET)
                            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                        else:  # pragma: no cover - non-Windows fallback
                            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        locked = True
                        break
                    except OSError:
                        if self._mono_clock() >= deadline:
                            raise ResourceSchedulerTimeoutError(
                                f"Timed out acquiring scheduler mutex {self.mutex_path}"
                            )
                        time.sleep(random.uniform(0.005, 0.02))

                state = self._read_state_unlocked()
                new_state, result = fn(state)
                if new_state is not None:
                    self._write_state_unlocked(new_state)
                return result
            finally:
                if locked:
                    try:
                        if os.name == "nt":
                            os.lseek(fd, 0, os.SEEK_SET)
                            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                        else:  # pragma: no cover - non-Windows fallback
                            fcntl.flock(fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
                os.close(fd)

    def _read_state_unlocked(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {"schema_version": 1, "active_slots": [], "wait_queue": []}
        try:
            raw = self.state_path.read_text(encoding="utf-8")
            if not raw.strip():
                return {"schema_version": 1, "active_slots": [], "wait_queue": []}
            data = json.loads(raw)
        except (OSError, json.JSONDecodeError):
            return {"schema_version": 1, "active_slots": [], "wait_queue": []}
        return {
            "schema_version": 1,
            "active_slots": list(data.get("active_slots", [])),
            "wait_queue": list(data.get("wait_queue", [])),
        }

    def _write_state_unlocked(self, state: dict[str, Any]) -> None:
        tmp_path = self.scheduler_dir / f"state.{os.getpid()}.{threading.get_ident()}.tmp"
        payload = json.dumps(state, indent=2, sort_keys=True)
        tmp_path.write_text(payload, encoding="utf-8")
        last_exc: OSError | None = None
        for _ in range(5):
            try:
                os.replace(str(tmp_path), str(self.state_path))
                return
            except PermissionError as exc:
                last_exc = exc
                time.sleep(0.005)
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        if last_exc is not None:
            raise last_exc

    def _is_entry_alive(self, entry: dict[str, Any], wall_now: float) -> bool:
        pid = int(entry["pid"])
        if not self._pid_exists(pid):
            return False
        recorded_ct = entry.get("pid_create_time")
        if recorded_ct is not None:
            current_ct = self._pid_create_time(pid)
            if current_ct is not None and abs(float(current_ct) - float(recorded_ct)) > 2.0:
                return False
        lease_ttl = float(entry.get("lease_ttl_s", self.config.lease_ttl_s))
        heartbeat_at = float(entry.get("heartbeat_at", entry.get("enqueued_at", wall_now)))
        if (wall_now - heartbeat_at) > lease_ttl:
            return False
        return True

    def _reap_state(self, state: dict[str, Any], wall_now: float) -> tuple[dict[str, Any], int]:
        active = state.get("active_slots", [])
        queue = state.get("wait_queue", [])
        kept_active = [e for e in active if self._is_entry_alive(e, wall_now)]
        kept_queue = [e for e in queue if self._is_entry_alive(e, wall_now)]
        reaped = (len(active) - len(kept_active)) + (len(queue) - len(kept_queue))
        kept_queue.sort(key=lambda e: (int(e["priority"]), float(e["enqueued_at"]), str(e["slot_id"])))
        return (
            {"schema_version": 1, "active_slots": kept_active, "wait_queue": kept_queue},
            reaped,
        )

    def _unmaterialized_reserved_gb(self, active_slots: list[dict[str, Any]]) -> float:
        total = 0.0
        for slot in active_slots:
            est = max(0.0, float(slot.get("est_ram_gb", 0.0)))
            rss_acq = slot.get("rss_at_acquire_gb")
            rss_now = self._rss_provider(int(slot["pid"]))
            if rss_now is not None and rss_acq is not None:
                materialized = max(0.0, float(rss_now) - float(rss_acq))
                total += max(0.0, est - materialized)
            else:
                total += est
        return total

    def reap_stale_entries(self) -> int:
        """Remove dead-PID, PID-reused, or expired-lease entries from state."""
        wall_now = self._wall_clock()

        def _op(state: dict[str, Any]) -> tuple[dict[str, Any], int]:
            return self._reap_state(state, wall_now)

        return int(self._with_mutex(_op))

    def get_status(self) -> dict[str, Any]:
        """Return reaped scheduler state plus live RAM and reservation totals."""
        wall_now = self._wall_clock()
        ram = self._ram_provider()

        def _op(state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
            clean_state, reaped = self._reap_state(state, wall_now)
            reserved_unmat = self._unmaterialized_reserved_gb(clean_state["active_slots"])
            effective_used = ram.used_gb + reserved_unmat
            info = {
                "ram": ram,
                "active_slots": clean_state["active_slots"],
                "wait_queue": clean_state["wait_queue"],
                "reserved_unmaterialized_gb": reserved_unmat,
                "effective_used_gb": effective_used,
                "reaped": reaped,
            }
            return clean_state, info

        return dict(self._with_mutex(_op))

    def compute_worker_cap(
        self,
        per_worker_ram_gb: float,
        cpu_phys: int | None = None,
        *,
        requested_max: int | None = None,
        reserved_gb: float | None = None,
        active_count_override: int | None = None,
    ) -> int:
        """Dynamically compute safe worker count from live RAM and active slots."""
        if per_worker_ram_gb <= 0:
            raise ValueError(f"per_worker_ram_gb must be > 0, got {per_worker_ram_gb}")

        ram = self._ram_provider()
        if reserved_gb is None or active_count_override is None:
            status = self.get_status()
            reserved_val = (
                float(reserved_gb)
                if reserved_gb is not None
                else float(status["reserved_unmaterialized_gb"])
            )
            active_count = (
                int(active_count_override)
                if active_count_override is not None
                else len(status["active_slots"])
            )
        else:
            reserved_val = float(reserved_gb)
            active_count = int(active_count_override)

        effective_used = ram.used_gb + max(0.0, reserved_val)
        if (
            ram.percent >= self.config.max_ram_percent
            or ram.used_gb >= self.config.hard_ceiling_gb
            or effective_used >= self.config.hard_ceiling_gb
            or (effective_used + per_worker_ram_gb) >= self.config.hard_ceiling_gb
        ):
            return 0

        if effective_used >= self.config.target_used_gb:
            if self.config.allow_serial_above_target and active_count <= 1:
                return 1
            return 0

        soft_headroom = max(0.0, self.config.target_used_gb - effective_used)
        hard_headroom = max(0.0, self.config.hard_ceiling_gb - effective_used - 1e-6)
        usable_headroom = min(soft_headroom, hard_headroom)
        ram_cap = int(usable_headroom // max(per_worker_ram_gb, 1e-6))

        if ram_cap < 1:
            if (
                self.config.allow_serial_above_target
                and active_count <= 1
                and (effective_used + per_worker_ram_gb) < self.config.hard_ceiling_gb
            ):
                return 1
            return 0

        detected_phys = (
            cpu_phys
            or psutil.cpu_count(logical=False)
            or max(1, (os.cpu_count() or 2) // 2)
        )
        cap = min(int(detected_phys), int(self.config.max_workers_cap), ram_cap)
        if requested_max is not None:
            cap = min(cap, int(requested_max))
        return max(1, cap)

    def acquire_compute_slot(
        self,
        track: Literal["track_a", "track_b"],
        est_ram_gb: float,
        priority: int | None = None,
        *,
        workers: int = 1,
        label: str = "",
        worktree: str | None = None,
        timeout_s: float | None = None,
        poll_interval_s: float | None = None,
    ) -> SlotHandle:
        """Acquire a cross-process RAM-gated compute slot."""
        if track not in DEFAULT_TRACK_PRIORITIES:
            raise ValueError(f"Unsupported track '{track}'; expected 'track_a' or 'track_b'")
        if est_ram_gb < 0.0 or est_ram_gb >= self.config.hard_ceiling_gb:
            raise ValueError(
                f"est_ram_gb must be in [0, {self.config.hard_ceiling_gb}), got {est_ram_gb}"
            )

        if self.config.enforce_env:
            configure_e_drive_env(force=True, create_dirs=True)
        if self.config.enforce_torch:
            enforce_torch_single_thread()

        resolved_priority = DEFAULT_TRACK_PRIORITIES[track] if priority is None else int(priority)
        pid = os.getpid()
        pid_ct = self._pid_create_time(pid)
        slot_id = f"{track}-{pid}-{uuid.uuid4().hex[:8]}"
        enqueued_at = self._wall_clock()
        wt_name = worktree or _detect_worktree_label()
        poll_s = self.config.poll_interval_s if poll_interval_s is None else float(poll_interval_s)
        deadline = None if timeout_s is None else (self._mono_clock() + float(timeout_s))

        waiter_entry = {
            "slot_id": slot_id,
            "track": track,
            "priority": resolved_priority,
            "pid": pid,
            "pid_create_time": pid_ct,
            "est_ram_gb": float(est_ram_gb),
            "workers": int(workers),
            "worktree": wt_name,
            "label": label,
            "enqueued_at": enqueued_at,
            "heartbeat_at": enqueued_at,
            "lease_ttl_s": float(self.config.lease_ttl_s),
        }

        def _enqueue(state: dict[str, Any]) -> tuple[dict[str, Any], None]:
            clean, _ = self._reap_state(state, self._wall_clock())
            clean["wait_queue"].append(dict(waiter_entry))
            clean["wait_queue"].sort(
                key=lambda e: (int(e["priority"]), float(e["enqueued_at"]), str(e["slot_id"]))
            )
            return clean, None

        self._with_mutex(_enqueue)
        acquired = False
        try:
            while True:
                wall_now = self._wall_clock()
                ram = self._ram_provider()

                def _try_admit(state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
                    clean, _ = self._reap_state(state, wall_now)
                    queue = clean["wait_queue"]
                    active = clean["active_slots"]

                    me = None
                    for item in queue:
                        if item["slot_id"] == slot_id:
                            item["heartbeat_at"] = wall_now
                            me = item
                            break
                    if me is None:
                        me = dict(waiter_entry)
                        me["heartbeat_at"] = wall_now
                        queue.append(me)

                    queue.sort(
                        key=lambda e: (int(e["priority"]), float(e["enqueued_at"]), str(e["slot_id"]))
                    )

                    # Strict head-of-line priority: Track A (priority=1) preempts Track B (priority=2).
                    if queue[0]["slot_id"] != slot_id:
                        return clean, None

                    reserved_unmat = self._unmaterialized_reserved_gb(active)
                    effective_used = ram.used_gb + reserved_unmat
                    projected_used = effective_used + float(est_ram_gb)

                    if (
                        ram.percent >= self.config.max_ram_percent
                        or ram.used_gb >= self.config.hard_ceiling_gb
                        or effective_used >= self.config.hard_ceiling_gb
                        or projected_used >= self.config.hard_ceiling_gb
                    ):
                        return clean, None

                    throttled_mode = False
                    if projected_used >= self.config.target_used_gb:
                        if len(active) > 0 or not self.config.allow_serial_above_target:
                            return clean, None
                        throttled_mode = True

                    # Admit slot
                    rss_acq = self._rss_provider(pid)
                    clean["wait_queue"] = [w for w in queue if w["slot_id"] != slot_id]
                    active_entry = {
                        "slot_id": slot_id,
                        "track": track,
                        "priority": resolved_priority,
                        "pid": pid,
                        "pid_create_time": pid_ct,
                        "est_ram_gb": float(est_ram_gb),
                        "rss_at_acquire_gb": rss_acq,
                        "workers": 1 if throttled_mode else int(workers),
                        "worktree": wt_name,
                        "label": label,
                        "enqueued_at": enqueued_at,
                        "acquired_at": wall_now,
                        "heartbeat_at": wall_now,
                        "lease_ttl_s": float(self.config.lease_ttl_s),
                    }
                    clean["active_slots"].append(active_entry)
                    return clean, {
                        "throttled_mode": throttled_mode,
                        "reserved_after": reserved_unmat + float(est_ram_gb),
                        "active_count": len(clean["active_slots"]),
                    }

                admitted = self._with_mutex(_try_admit)
                if admitted is not None:
                    acquired = True
                    if admitted["throttled_mode"]:
                        rec_workers = 1
                    else:
                        per_w = max(float(est_ram_gb) / max(1, int(workers)), 0.25)
                        rec_workers = self.compute_worker_cap(
                            per_worker_ram_gb=per_w,
                            requested_max=max(1, int(workers)),
                            reserved_gb=admitted["reserved_after"],
                            active_count_override=admitted["active_count"],
                        )
                        rec_workers = max(1, rec_workers)
                    handle = SlotHandle(
                        slot_id=slot_id,
                        track=track,
                        priority=resolved_priority,
                        est_ram_gb=float(est_ram_gb),
                        pid=pid,
                        scheduler_dir=self.scheduler_dir,
                        acquired_at_utc=_utc_iso(wall_now),
                        ram_snapshot=ram,
                        recommended_workers=rec_workers,
                        throttled_mode=bool(admitted["throttled_mode"]),
                        _scheduler=self,
                    )
                    handle.start_heartbeat(self.config.heartbeat_interval_s)
                    return handle

                if deadline is not None and self._mono_clock() >= deadline:
                    raise ResourceSchedulerTimeoutError(
                        f"Timed out waiting for compute slot ({track}, est_ram_gb={est_ram_gb:.2f}, "
                        f"used_gb={ram.used_gb:.2f}/{self.config.hard_ceiling_gb:.2f})"
                    )
                self._sleep(poll_s)
        finally:
            if not acquired:
                self._remove_waiter(slot_id)

    def _remove_waiter(self, slot_id: str) -> None:
        def _op(state: dict[str, Any]) -> tuple[dict[str, Any], None]:
            state["wait_queue"] = [w for w in state.get("wait_queue", []) if w["slot_id"] != slot_id]
            return state, None

        try:
            self._with_mutex(_op)
        except OSError:
            pass

    def heartbeat(self, slot_id: str) -> bool:
        """Update heartbeat timestamp for an active slot."""
        wall_now = self._wall_clock()

        def _op(state: dict[str, Any]) -> tuple[dict[str, Any], bool]:
            clean, _ = self._reap_state(state, wall_now)
            found = False
            for slot in clean["active_slots"]:
                if slot["slot_id"] == slot_id:
                    slot["heartbeat_at"] = wall_now
                    found = True
                    break
            return clean, found

        return bool(self._with_mutex(_op))

    def release_slot(self, slot_id: str) -> None:
        """Release an active slot (or waiter) from scheduler state."""
        wall_now = self._wall_clock()

        def _op(state: dict[str, Any]) -> tuple[dict[str, Any], None]:
            clean, _ = self._reap_state(state, wall_now)
            clean["active_slots"] = [s for s in clean["active_slots"] if s["slot_id"] != slot_id]
            clean["wait_queue"] = [w for w in clean["wait_queue"] if w["slot_id"] != slot_id]
            return clean, None

        self._with_mutex(_op)


def acquire_compute_slot(
    track: Literal["track_a", "track_b"],
    est_ram_gb: float,
    priority: int | None = None,
    *,
    scheduler_dir: str | Path | None = None,
    target_used_gb: float = DEFAULT_TARGET_USED_GB,
    hard_ceiling_gb: float = DEFAULT_HARD_CEILING_GB,
    max_ram_percent: float = DEFAULT_MAX_RAM_PERCENT,
    poll_interval_s: float = 1.0,
    timeout_s: float | None = None,
    workers: int = 1,
    label: str = "",
    allow_serial_above_target: bool = True,
    enforce_env: bool = True,
    enforce_torch: bool = True,
) -> SlotHandle:
    """Module-level convenience entrypoint matching PROJECT.md Interface Contracts."""
    cfg = SchedulerConfig(
        scheduler_dir=scheduler_dir,
        target_used_gb=target_used_gb,
        hard_ceiling_gb=hard_ceiling_gb,
        max_ram_percent=max_ram_percent,
        poll_interval_s=poll_interval_s,
        allow_serial_above_target=allow_serial_above_target,
        enforce_env=enforce_env,
        enforce_torch=enforce_torch,
    )
    scheduler = ResourceScheduler(cfg)
    return scheduler.acquire_compute_slot(
        track=track,
        est_ram_gb=est_ram_gb,
        priority=priority,
        workers=workers,
        label=label,
        timeout_s=timeout_s,
        poll_interval_s=poll_interval_s,
    )


def compute_worker_cap(
    per_worker_ram_gb: float,
    cpu_phys: int | None = None,
    *,
    scheduler_dir: str | Path | None = None,
    target_used_gb: float = DEFAULT_TARGET_USED_GB,
    hard_ceiling_gb: float = DEFAULT_HARD_CEILING_GB,
    max_ram_percent: float = DEFAULT_MAX_RAM_PERCENT,
    requested_max: int | None = None,
    reserved_gb: float | None = None,
    allow_serial_above_target: bool = True,
) -> int:
    """Compute safe parallel worker count from live RAM and active reservations."""
    cfg = SchedulerConfig(
        scheduler_dir=scheduler_dir,
        target_used_gb=target_used_gb,
        hard_ceiling_gb=hard_ceiling_gb,
        max_ram_percent=max_ram_percent,
        allow_serial_above_target=allow_serial_above_target,
        enforce_env=False,
        enforce_torch=False,
    )
    scheduler = ResourceScheduler(cfg)
    return scheduler.compute_worker_cap(
        per_worker_ram_gb=per_worker_ram_gb,
        cpu_phys=cpu_phys,
        requested_max=requested_max,
        reserved_gb=reserved_gb,
    )


def compute_safe_worker_count(
    per_worker_ram_gb: float,
    requested_max: int | None = None,
    target_used_gb: float = DEFAULT_TARGET_USED_GB,
    hard_ceiling_gb: float = DEFAULT_HARD_CEILING_GB,
    reserve_ram_gb: float = 0.0,
    scheduler_dir: str | Path | None = None,
) -> int:
    """Compatibility alias for dynamic worker cap computation."""
    return compute_worker_cap(
        per_worker_ram_gb=per_worker_ram_gb,
        requested_max=requested_max,
        target_used_gb=target_used_gb,
        hard_ceiling_gb=hard_ceiling_gb,
        reserved_gb=reserve_ram_gb if reserve_ram_gb > 0.0 else None,
        scheduler_dir=scheduler_dir,
    )


def worker_initializer() -> None:
    """Drop-in ProcessPoolExecutor initializer enforcing E: caches & 1-thread BLAS/Torch."""
    configure_e_drive_env(force=True, create_dirs=False)
    enforce_torch_single_thread()
