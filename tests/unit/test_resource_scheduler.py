"""Unit and multi-process tests for E: environment isolation and RAM-aware scheduler."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

import psutil
import pytest

from src.evaluation.reproducibility import REPO_ROOT
from src.utils.env_setup import (
    SINGLE_THREAD_ENV_VARS,
    _is_on_e_drive,
    configure_e_drive_env,
    enforce_torch_single_thread,
    verify_e_drive_env,
)
from src.utils.resource_scheduler import (
    RamSnapshot,
    ResourceScheduler,
    ResourceSchedulerTimeoutError,
    SchedulerConfig,
    acquire_compute_slot,
    compute_safe_worker_count,
    compute_worker_cap,
    worker_initializer,
)


def _snap(used_gb: float, total_gb: float = 23.80, percent: float | None = None) -> RamSnapshot:
    avail = max(0.0, total_gb - used_gb)
    pct = (used_gb / total_gb * 100.0) if percent is None else percent
    return RamSnapshot(
        total_gb=total_gb,
        available_gb=avail,
        used_gb=used_gb,
        percent=pct,
        timestamp_utc="2026-12-11T00:00:00+00:00",
    )


def test_configure_and_verify_e_drive_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cache_root = tmp_path / "acoustic_cache"
    pip_dir = tmp_path / "pip_cache"

    for var in ("TEMP", "TMP", "NUMBA_CACHE_DIR", "MPLCONFIGDIR", "TORCH_HOME", "PIP_CACHE_DIR"):
        monkeypatch.setenv(var, "C:/stale_dir")

    applied = configure_e_drive_env(cache_root=cache_root, pip_cache_dir=pip_dir, force=True, create_dirs=True)
    assert Path(applied["TEMP"]) == cache_root / "tmp"
    assert Path(applied["TMP"]) == cache_root / "tmp"
    assert Path(applied["NUMBA_CACHE_DIR"]) == cache_root / "numba"
    assert Path(applied["MPLCONFIGDIR"]) == cache_root / "mpl"
    assert Path(applied["TORCH_HOME"]) == cache_root / "torch"
    assert Path(applied["PIP_CACHE_DIR"]) == pip_dir
    assert applied["PIP_CONFIG_FILE"] == "NUL"
    assert applied["PYTHONNOUSERSITE"] == "1"
    for var in SINGLE_THREAD_ENV_VARS:
        assert os.environ[var] == "1"

    assert Path(tempfile.gettempdir()) == cache_root / "tmp"

    report_local = verify_e_drive_env(require_e_drive=False, check_writable=True)
    assert report_local["ok"] is True, report_local["violations"]

    monkeypatch.setenv("TEMP", "C:/non_e_temp")
    report_e = verify_e_drive_env(require_e_drive=True, check_writable=False)
    assert report_e["ok"] is False
    assert any("TEMP" in v for v in report_e["violations"])


def test_utils_package_avoids_eager_heavy_imports():
    code = (
        "import sys, src.utils; "
        "loaded = [m for m in ('numba', 'matplotlib', 'torch') if m in sys.modules]; "
        "assert not loaded, f'Heavy modules eagerly imported: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_slot_acquire_release_and_stale_reclamation(tmp_path: Path):
    sched_dir = tmp_path / "scheduler"
    now = [1000.0]
    alive_pids = {os.getpid()}
    create_times = {os.getpid(): 500.0, 22222: 100.0}

    cfg = SchedulerConfig(
        scheduler_dir=sched_dir,
        lease_ttl_s=30.0,
        heartbeat_interval_s=0.0,
        enforce_env=False,
        enforce_torch=False,
    )
    sched = ResourceScheduler(
        cfg,
        ram_provider=lambda: _snap(12.0),
        rss_provider=lambda _pid: 0.2,
        pid_exists_fn=lambda pid: pid in alive_pids,
        pid_create_time_fn=lambda pid: create_times.get(pid),
        wall_clock_fn=lambda: now[0],
        mono_clock_fn=lambda: now[0],
        sleep_fn=lambda _dt: None,
    )

    # Seed 3 stale slots: dead PID, reused PID create_time mismatch, and expired lease.
    alive_pids.add(22222)  # alive PID but create_time will mismatch (100.0 vs 200.0)
    alive_pids.add(33333)  # alive PID but lease expired
    create_times[33333] = 300.0
    sched_dir.mkdir(parents=True, exist_ok=True)
    (sched_dir / "state.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "active_slots": [
                    {
                        "slot_id": "dead-1",
                        "track": "track_b",
                        "priority": 2,
                        "pid": 999999,
                        "pid_create_time": 10.0,
                        "est_ram_gb": 5.0,
                        "heartbeat_at": 995.0,
                        "lease_ttl_s": 30.0,
                    },
                    {
                        "slot_id": "reused-2",
                        "track": "track_b",
                        "priority": 2,
                        "pid": 22222,
                        "pid_create_time": 200.0,
                        "est_ram_gb": 5.0,
                        "heartbeat_at": 995.0,
                        "lease_ttl_s": 30.0,
                    },
                    {
                        "slot_id": "expired-3",
                        "track": "track_b",
                        "priority": 2,
                        "pid": 33333,
                        "pid_create_time": 300.0,
                        "est_ram_gb": 5.0,
                        "heartbeat_at": 900.0,
                        "lease_ttl_s": 30.0,
                    },
                ],
                "wait_queue": [],
            }
        ),
        encoding="utf-8",
    )

    reaped = sched.reap_stale_entries()
    assert reaped == 3

    with sched.acquire_compute_slot("track_a", est_ram_gb=2.0, label="unit") as handle:
        status = sched.get_status()
        assert len(status["active_slots"]) == 1
        assert status["active_slots"][0]["slot_id"] == handle.slot_id
        assert handle.throttled_mode is False

    status_after = sched.get_status()
    assert status_after["active_slots"] == []
    assert status_after["wait_queue"] == []


def test_hard_ceiling_blocks_and_recovers(tmp_path: Path):
    sched_dir = tmp_path / "scheduler"
    current_snap = [_snap(21.42, percent=90.0)]
    mono = [0.0]

    def fake_sleep(dt: float) -> None:
        mono[0] += dt

    cfg = SchedulerConfig(
        scheduler_dir=sched_dir,
        poll_interval_s=0.02,
        heartbeat_interval_s=0.0,
        enforce_env=False,
        enforce_torch=False,
    )
    sched = ResourceScheduler(
        cfg,
        ram_provider=lambda: current_snap[0],
        rss_provider=lambda _pid: None,
        mono_clock_fn=lambda: mono[0],
        sleep_fn=fake_sleep,
    )

    assert sched.compute_worker_cap(0.5, cpu_phys=8) == 0
    with pytest.raises(ResourceSchedulerTimeoutError):
        sched.acquire_compute_slot("track_a", est_ram_gb=0.5, timeout_s=0.05)

    # Also test high percent even if used_gb is slightly under 21.42
    current_snap[0] = _snap(20.5, percent=90.1)
    assert sched.compute_worker_cap(0.5, cpu_phys=8) == 0
    with pytest.raises(TimeoutError):
        sched.acquire_compute_slot("track_b", est_ram_gb=0.5, timeout_s=0.05)

    # Wait queue must be clean after timeouts
    assert sched.get_status()["wait_queue"] == []

    # Drop RAM below soft target -> acquisition succeeds
    current_snap[0] = _snap(10.0, percent=42.0)
    with sched.acquire_compute_slot("track_a", est_ram_gb=1.0, timeout_s=0.1) as slot:
        assert slot.recommended_workers >= 1


def test_soft_target_serial_fallback_and_stacking_prevention(tmp_path: Path):
    sched_dir = tmp_path / "scheduler"
    mono = [0.0]

    def fake_sleep(dt: float) -> None:
        mono[0] += dt

    cfg = SchedulerConfig(
        scheduler_dir=sched_dir,
        poll_interval_s=0.02,
        heartbeat_interval_s=0.0,
        allow_serial_above_target=True,
        enforce_env=False,
        enforce_torch=False,
    )
    sched = ResourceScheduler(
        cfg,
        ram_provider=lambda: _snap(20.2, percent=84.9),
        rss_provider=lambda _pid: None,
        mono_clock_fn=lambda: mono[0],
        sleep_fn=fake_sleep,
    )

    # In [19.0, 21.42) with 0 active slots: serial fallback yields 1 worker & 1 slot.
    assert sched.compute_worker_cap(0.5, cpu_phys=8) == 1
    with sched.acquire_compute_slot("track_a", est_ram_gb=0.5, workers=4, timeout_s=0.1) as first:
        assert first.throttled_mode is True
        assert first.recommended_workers == 1
        # A second concurrent slot must NOT stack in the soft-target zone.
        with pytest.raises(ResourceSchedulerTimeoutError):
            sched.acquire_compute_slot("track_b", est_ram_gb=0.2, timeout_s=0.05)

    # With allow_serial_above_target=False, even the first slot is blocked above 19.0 GB.
    strict_cfg = SchedulerConfig(
        scheduler_dir=tmp_path / "scheduler_strict",
        poll_interval_s=0.02,
        heartbeat_interval_s=0.0,
        allow_serial_above_target=False,
        enforce_env=False,
        enforce_torch=False,
    )
    strict_sched = ResourceScheduler(
        strict_cfg,
        ram_provider=lambda: _snap(19.5, percent=81.9),
        rss_provider=lambda _pid: None,
        mono_clock_fn=lambda: mono[0],
        sleep_fn=fake_sleep,
    )
    assert strict_sched.compute_worker_cap(0.5, cpu_phys=8) == 0
    with pytest.raises(ResourceSchedulerTimeoutError):
        strict_sched.acquire_compute_slot("track_a", est_ram_gb=0.5, timeout_s=0.05)


def test_rss_adjusted_reservation_prevents_double_counting_and_overshoot(tmp_path: Path):
    sched_dir = tmp_path / "scheduler"
    used_gb = [16.5]
    rss_by_pid = {os.getpid(): 0.5}
    mono = [0.0]

    def fake_sleep(dt: float) -> None:
        mono[0] += dt

    cfg = SchedulerConfig(
        scheduler_dir=sched_dir,
        poll_interval_s=0.02,
        heartbeat_interval_s=0.0,
        enforce_env=False,
        enforce_torch=False,
    )
    sched = ResourceScheduler(
        cfg,
        ram_provider=lambda: _snap(used_gb[0]),
        rss_provider=lambda pid: rss_by_pid.get(pid),
        mono_clock_fn=lambda: mono[0],
        sleep_fn=fake_sleep,
    )

    with sched.acquire_compute_slot("track_a", est_ram_gb=2.0, timeout_s=0.1):
        # Unmaterialized = 2.0 => effective_used = 18.5. Second 3.0 GB slot would hit 21.5 >= 21.42 -> blocked.
        with pytest.raises(ResourceSchedulerTimeoutError):
            sched.acquire_compute_slot("track_b", est_ram_gb=3.0, timeout_s=0.05)

        # Now Slot 1 materializes all 2.0 GB into RSS and system used rises to 18.0.
        # Unmaterialized drops to 0.0 -> effective_used stays 18.0 (NOT 20.0!).
        rss_by_pid[os.getpid()] = 2.5
        used_gb[0] = 18.0
        status = sched.get_status()
        assert status["reserved_unmaterialized_gb"] == pytest.approx(0.0)
        assert status["effective_used_gb"] == pytest.approx(18.0)

        with sched.acquire_compute_slot("track_b", est_ram_gb=0.5, timeout_s=0.1) as second:
            assert second.throttled_mode is False


def test_track_a_preempts_track_b_on_contention(tmp_path: Path):
    sched_dir = tmp_path / "scheduler"
    cfg = SchedulerConfig(
        scheduler_dir=sched_dir,
        poll_interval_s=0.01,
        heartbeat_interval_s=0.0,
        enforce_env=False,
        enforce_torch=False,
    )
    # Host RAM in soft-target zone (20.0 GB) so only 1 slot can run at a time.
    sched = ResourceScheduler(
        cfg,
        ram_provider=lambda: _snap(20.0, percent=84.0),
        rss_provider=lambda _pid: None,
    )

    order: list[str] = []
    order_lock = threading.Lock()
    b_acquired = threading.Event()

    def _run_track(track_name: str, hold_for_event: threading.Event | None = None) -> None:
        with sched.acquire_compute_slot(track_name, est_ram_gb=0.5, timeout_s=5.0):
            with order_lock:
                order.append(track_name)
            if hold_for_event is not None:
                hold_for_event.wait(timeout=5.0)

    # Holder takes the single slot first.
    holder = sched.acquire_compute_slot("track_b", est_ram_gb=0.5, timeout_s=1.0)
    try:
        # Enqueue Track B BEFORE Track A while holder is active.
        t_b = threading.Thread(target=_run_track, args=("track_b", b_acquired))
        t_b.start()
        deadline = time.monotonic() + 2.0
        while len(sched.get_status()["wait_queue"]) < 1 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert len(sched.get_status()["wait_queue"]) == 1

        t_a = threading.Thread(target=_run_track, args=("track_a", None))
        t_a.start()
        deadline = time.monotonic() + 2.0
        while len(sched.get_status()["wait_queue"]) < 2 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert len(sched.get_status()["wait_queue"]) == 2
        # Track A must be at index 0 of wait_queue ahead of Track B.
        assert sched.get_status()["wait_queue"][0]["track"] == "track_a"
    finally:
        holder.release()

    b_acquired.set()
    t_a.join(timeout=5.0)
    t_b.join(timeout=5.0)
    assert order == ["track_a", "track_b"]


def test_compute_worker_cap_scales_with_ram(tmp_path: Path):
    snap = [_snap(10.0, percent=42.0)]
    cfg = SchedulerConfig(
        scheduler_dir=tmp_path / "scheduler",
        max_workers_cap=14,
        enforce_env=False,
        enforce_torch=False,
    )
    sched = ResourceScheduler(cfg, ram_provider=lambda: snap[0], rss_provider=lambda _pid: None)

    # 9.0 GB soft headroom / 2.0 GB per worker = 4 workers (< cpu_phys=14)
    assert sched.compute_worker_cap(2.0, cpu_phys=14) == 4
    # 11.0 GB soft headroom / 0.5 GB per worker = 22 -> capped to cpu_phys=14
    snap[0] = _snap(8.0, percent=33.6)
    assert sched.compute_worker_cap(0.5, cpu_phys=14) == 14
    # Requested max respected
    assert sched.compute_worker_cap(0.5, cpu_phys=14, requested_max=3) == 3
    # Soft-target zone [19.0, 21.42) -> 1 worker
    snap[0] = _snap(20.0, percent=84.0)
    assert sched.compute_worker_cap(0.5, cpu_phys=14) == 1
    # Over ceiling -> 0 workers
    snap[0] = _snap(21.5, percent=90.3)
    assert sched.compute_worker_cap(0.5, cpu_phys=14) == 0


def test_worker_initializer_and_torch_single_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ACOUSTIC_CACHE_DIR", str(tmp_path))
    for var in SINGLE_THREAD_ENV_VARS:
        monkeypatch.setenv(var, "8")
    configure_e_drive_env(cache_root=tmp_path, pip_cache_dir=tmp_path / "pip", force=True, create_dirs=True)
    for var in SINGLE_THREAD_ENV_VARS:
        assert os.environ[var] == "1"

    applied = enforce_torch_single_thread()
    if applied:
        import torch

        assert torch.get_num_threads() == 1

    # worker_initializer must succeed cleanly
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    worker_initializer()
    assert os.environ["OMP_NUM_THREADS"] == "1"


def test_utils_no_hardcoded_windows_paths():
    utils_files = list((REPO_ROOT / "src" / "utils").glob("*.py"))
    assert utils_files, "Expected files under src/utils/"
    forbidden = ["C:\\Users\\", "C:/Users/", "E:\\"]
    for fp in utils_files:
        text = fp.read_text(encoding="utf-8")
        for pat in forbidden:
            assert pat not in text, f"Forbidden hardcoded path '{pat}' found in {fp}"


def test_multiprocess_mutual_exclusion_and_abrupt_kill_recovery(tmp_path: Path):
    sched_dir = tmp_path / "mp_scheduler"
    log_file = tmp_path / "events.log"

    child_script = f"""
import sys, time
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT)!r})
from src.utils.resource_scheduler import ResourceScheduler, SchedulerConfig

tag = sys.argv[1]
hold_s = float(sys.argv[2])
cfg = SchedulerConfig(
    scheduler_dir=Path({str(sched_dir)!r}),
    target_used_gb=0.0,
    hard_ceiling_gb=100.0,
    max_ram_percent=99.9,
    poll_interval_s=0.02,
    heartbeat_interval_s=0.0,
    allow_serial_above_target=True,
    enforce_env=False,
    enforce_torch=False,
)
sched = ResourceScheduler(cfg)
with sched.acquire_compute_slot("track_a", est_ram_gb=0.1, label=tag, timeout_s=15.0):
    with open({str(log_file)!r}, "a", encoding="utf-8") as fh:
        fh.write(f"ENTER {{tag}}\\n")
    time.sleep(hold_s)
    with open({str(log_file)!r}, "a", encoding="utf-8") as fh:
        fh.write(f"EXIT {{tag}}\\n")
"""

    p1 = subprocess.Popen([sys.executable, "-c", child_script, "p1", "0.25"], cwd=str(REPO_ROOT))
    p2 = subprocess.Popen([sys.executable, "-c", child_script, "p2", "0.25"], cwd=str(REPO_ROOT))
    rc1 = p1.wait(timeout=20)
    rc2 = p2.wait(timeout=20)
    assert rc1 == 0
    assert rc2 == 0

    lines = [ln.strip() for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 4
    # Strict mutual exclusion: whichever entered first must exit before the second enters.
    assert lines[0].startswith("ENTER ")
    assert lines[1].startswith("EXIT ")
    assert lines[0].split()[1] == lines[1].split()[1]
    assert lines[2].startswith("ENTER ")
    assert lines[3].startswith("EXIT ")
    assert lines[2].split()[1] == lines[3].split()[1]

    # Abrupt termination test: kill child while holding slot, verify parent reaps and acquires.
    victim = subprocess.Popen([sys.executable, "-c", child_script, "victim", "30.0"], cwd=str(REPO_ROOT))
    deadline = time.monotonic() + 10.0
    parent_cfg = SchedulerConfig(
        scheduler_dir=sched_dir,
        target_used_gb=0.0,
        hard_ceiling_gb=100.0,
        max_ram_percent=99.9,
        poll_interval_s=0.02,
        heartbeat_interval_s=0.0,
        allow_serial_above_target=True,
        enforce_env=False,
        enforce_torch=False,
    )
    parent_sched = ResourceScheduler(parent_cfg)
    victim_slot_pid = None
    while time.monotonic() < deadline:
        st = parent_sched.get_status()
        matches = [s for s in st["active_slots"] if s.get("label") == "victim"]
        if matches:
            victim_slot_pid = int(matches[0]["pid"])
            break
        time.sleep(0.02)
    else:
        victim.kill()
        pytest.fail("Victim child process never acquired slot")

    # On Windows venvs, Scripts/python.exe is a launcher parent; kill the actual worker PID.
    psutil.Process(victim_slot_pid).kill()
    victim.wait(timeout=10)

    with parent_sched.acquire_compute_slot("track_a", est_ram_gb=0.1, timeout_s=5.0) as recovered:
        assert recovered.pid == os.getpid()


def test_corrupt_state_json_and_malformed_entries_resilience(tmp_path: Path):
    sched_dir = tmp_path / "corrupt_scheduler"
    sched_dir.mkdir(parents=True, exist_ok=True)
    now = 1000.0
    cfg = SchedulerConfig(
        scheduler_dir=sched_dir,
        lease_ttl_s=30.0,
        heartbeat_interval_s=0.0,
        enforce_env=False,
        enforce_torch=False,
    )
    sched = ResourceScheduler(
        cfg,
        ram_provider=lambda: _snap(10.0, percent=42.0),
        rss_provider=lambda _pid: 0.2,
        pid_exists_fn=lambda pid: pid == os.getpid(),
        pid_create_time_fn=lambda _pid: 500.0,
        wall_clock_fn=lambda: now,
        mono_clock_fn=lambda: now,
        sleep_fn=lambda _dt: None,
    )

    corrupt_payloads = (
        b"",
        b"   \n\t ",
        b'{"schema_version": 1, "active_slots": [',
        b"null",
        b"[]",
        b"123",
        b'{"active_slots": null, "wait_queue": []}',
        b'{"active_slots": [], "wait_queue": null}',
        b'{"active_slots": [{}], "wait_queue": []}',
        b"\xff\xfe\x00\x01corrupt",
    )
    state_path = sched_dir / "state.json"
    for payload in corrupt_payloads:
        state_path.write_bytes(payload)
        status = sched.get_status()
        assert status["active_slots"] == []
        assert status["wait_queue"] == []
        with sched.acquire_compute_slot("track_a", est_ram_gb=0.5, timeout_s=0.1) as slot:
            assert slot.recommended_workers >= 1

    valid_slot = {
        "slot_id": "valid-active",
        "track": "track_a",
        "priority": 1,
        "pid": os.getpid(),
        "pid_create_time": 500.0,
        "est_ram_gb": 1.0,
        "heartbeat_at": now,
        "enqueued_at": now - 1.0,
        "lease_ttl_s": 30.0,
    }
    valid_waiter = {
        "slot_id": "valid-waiter",
        "track": "track_b",
        "priority": 2,
        "pid": os.getpid(),
        "pid_create_time": 500.0,
        "est_ram_gb": 1.0,
        "heartbeat_at": now,
        "enqueued_at": now,
        "lease_ttl_s": 30.0,
    }
    malformed_entries = [
        "not-a-dict",
        123,
        {},
        {"slot_id": "", "pid": os.getpid(), "priority": 1, "enqueued_at": now, "est_ram_gb": 1.0, "heartbeat_at": now, "lease_ttl_s": 30.0},
        {"slot_id": "bad-bool-pid", "pid": True, "priority": 1, "enqueued_at": now, "est_ram_gb": 1.0, "heartbeat_at": now, "lease_ttl_s": 30.0},
        {"slot_id": "bad-str-pid", "pid": "999", "priority": 1, "enqueued_at": now, "est_ram_gb": 1.0, "heartbeat_at": now, "lease_ttl_s": 30.0},
        {"slot_id": "bad-nan-prio", "pid": os.getpid(), "priority": float("nan"), "enqueued_at": now, "est_ram_gb": 1.0, "heartbeat_at": now, "lease_ttl_s": 30.0},
        {"slot_id": "bad-inf-enq", "pid": os.getpid(), "priority": 1, "enqueued_at": float("inf"), "est_ram_gb": 1.0, "heartbeat_at": now, "lease_ttl_s": 30.0},
        {"slot_id": "bad-neg-ram", "pid": os.getpid(), "priority": 1, "enqueued_at": now, "est_ram_gb": -0.5, "heartbeat_at": now, "lease_ttl_s": 30.0},
        {"slot_id": "bad-hb", "pid": os.getpid(), "priority": 1, "enqueued_at": now, "est_ram_gb": 1.0, "heartbeat_at": "bad", "lease_ttl_s": 30.0},
        {"slot_id": "bad-ttl", "pid": os.getpid(), "priority": 1, "enqueued_at": now, "est_ram_gb": 1.0, "heartbeat_at": now, "lease_ttl_s": 0.0},
    ]
    mixed_payload = json.dumps(
        {
            "schema_version": 1,
            "active_slots": malformed_entries + [valid_slot],
            "wait_queue": malformed_entries + [valid_waiter],
        },
        allow_nan=True,
    )
    state_path.write_text(mixed_payload, encoding="utf-8")
    status = sched.get_status()
    assert [s["slot_id"] for s in status["active_slots"]] == ["valid-active"]
    assert [w["slot_id"] for w in status["wait_queue"]] == ["valid-waiter"]


def test_nan_inf_and_invalid_numeric_validation(tmp_path: Path):
    sched_dir = tmp_path / "nan_scheduler"
    cfg = SchedulerConfig(
        scheduler_dir=sched_dir,
        heartbeat_interval_s=0.0,
        enforce_env=False,
        enforce_torch=False,
    )
    sched = ResourceScheduler(
        cfg,
        ram_provider=lambda: _snap(10.0, percent=42.0),
        rss_provider=lambda _pid: 0.2,
    )

    for bad_ram in (float("nan"), float("inf"), float("-inf"), -0.001, 21.42, 25.0):
        with pytest.raises(ValueError):
            sched.acquire_compute_slot("track_a", est_ram_gb=bad_ram)
        status = sched.get_status()
        assert status["active_slots"] == []
        assert status["wait_queue"] == []

    for bad_val in (float("nan"), float("inf"), float("-inf"), -0.1):
        with pytest.raises(ValueError):
            sched.acquire_compute_slot("track_a", est_ram_gb=0.5, timeout_s=bad_val)
        with pytest.raises(ValueError):
            sched.acquire_compute_slot("track_a", est_ram_gb=0.5, poll_interval_s=bad_val)

    for bad_pw in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            sched.acquire_compute_slot("track_a", est_ram_gb=0.5, per_worker_ram_gb=bad_pw)
        with pytest.raises(ValueError):
            sched.compute_worker_cap(per_worker_ram_gb=bad_pw, cpu_phys=8)

    for bad_res in (float("nan"), float("inf"), float("-inf"), -0.5):
        with pytest.raises(ValueError):
            sched.compute_worker_cap(per_worker_ram_gb=1.0, cpu_phys=8, reserved_gb=bad_res)
        with pytest.raises(ValueError):
            compute_safe_worker_count(
                per_worker_ram_gb=1.0,
                reserve_ram_gb=bad_res,
                scheduler_dir=sched_dir,
            )

    bad_ttl_sched = ResourceScheduler(
        SchedulerConfig(
            scheduler_dir=sched_dir,
            lease_ttl_s=float("nan"),
            enforce_env=False,
            enforce_torch=False,
        ),
        ram_provider=lambda: _snap(10.0, percent=42.0),
    )
    with pytest.raises(ValueError):
        bad_ttl_sched.acquire_compute_slot("track_a", est_ram_gb=0.5)
    assert sched.get_status()["active_slots"] == []
    assert sched.get_status()["wait_queue"] == []


def test_acoustic_scheduler_dir_preserved_on_e_drive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_root = tmp_path / "cache_root"
    pip_dir = tmp_path / "pip_cache"

    # Unset, empty, or non-E: values must reset to cache_root / "scheduler".
    monkeypatch.delenv("ACOUSTIC_SCHEDULER_DIR", raising=False)
    applied_unset = configure_e_drive_env(
        cache_root=cache_root, pip_cache_dir=pip_dir, force=True, create_dirs=True
    )
    assert Path(applied_unset["ACOUSTIC_SCHEDULER_DIR"]) == cache_root / "scheduler"

    monkeypatch.setenv("ACOUSTIC_SCHEDULER_DIR", "C:/invalid_sched_dir")
    applied_c = configure_e_drive_env(
        cache_root=cache_root, pip_cache_dir=pip_dir, force=True, create_dirs=True
    )
    assert Path(applied_c["ACOUSTIC_SCHEDULER_DIR"]) == cache_root / "scheduler"
    assert Path(os.environ["ACOUSTIC_SCHEDULER_DIR"]) == cache_root / "scheduler"

    # Valid E: directory must be preserved across repeated acquire_compute_slot(enforce_env=True).
    e_tmp_base = Path("E:/acoustic_cache/tmp")
    e_tmp_base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(e_tmp_base)) as custom_sched_dir:
        monkeypatch.setenv("ACOUSTIC_SCHEDULER_DIR", custom_sched_dir)
        monkeypatch.setattr(
            "src.utils.resource_scheduler.get_ram_snapshot",
            lambda: _snap(12.0, percent=50.0),
        )
        with acquire_compute_slot("track_a", est_ram_gb=0.1, enforce_env=True, enforce_torch=False) as h1:
            assert h1.scheduler_dir == Path(custom_sched_dir)
            assert os.environ["ACOUSTIC_SCHEDULER_DIR"] == custom_sched_dir
        with acquire_compute_slot("track_a", est_ram_gb=0.1, enforce_env=True, enforce_torch=False) as h2:
            assert h2.scheduler_dir == Path(custom_sched_dir)
            assert os.environ["ACOUSTIC_SCHEDULER_DIR"] == custom_sched_dir


def test_verify_e_drive_env_concurrent_thread_safety_and_recommended_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_root = tmp_path / "concurrent_cache"
    pip_dir = tmp_path / "concurrent_pip"
    for var in ("TEMP", "TMP", "NUMBA_CACHE_DIR", "MPLCONFIGDIR", "TORCH_HOME", "PIP_CACHE_DIR"):
        monkeypatch.setenv(var, str(cache_root / var.lower()))
    monkeypatch.setenv("ACOUSTIC_SCHEDULER_DIR", str(cache_root / "scheduler"))
    configure_e_drive_env(cache_root=cache_root, pip_cache_dir=pip_dir, force=True, create_dirs=True)

    num_threads = 10
    barrier = threading.Barrier(num_threads)
    failures: list[str] = []
    lock = threading.Lock()

    def _probe_worker() -> None:
        barrier.wait(timeout=5.0)
        for _ in range(10):
            rep = verify_e_drive_env(require_e_drive=False, check_writable=True)
            if not rep["ok"]:
                with lock:
                    failures.extend(rep["violations"])

    threads = [threading.Thread(target=_probe_worker) for _ in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()
    assert failures == []

    # Verify recommended_workers does not under-allocate near target_used_gb.
    sched_dir = tmp_path / "worker_sizing_sched"
    cfg = SchedulerConfig(
        scheduler_dir=sched_dir,
        heartbeat_interval_s=0.0,
        enforce_env=False,
        enforce_torch=False,
    )
    sched = ResourceScheduler(
        cfg,
        ram_provider=lambda: _snap(15.0, percent=63.0),
        rss_provider=lambda _pid: None,
    )
    with sched.acquire_compute_slot("track_a", est_ram_gb=3.0, workers=4, timeout_s=0.5) as handle:
        assert handle.throttled_mode is False
        assert handle.recommended_workers == 4

    # Also verify with an existing concurrent slot holding 1.0 GB unmaterialized reservation.
    sched2 = ResourceScheduler(
        SchedulerConfig(
            scheduler_dir=tmp_path / "worker_sizing_sched2",
            heartbeat_interval_s=0.0,
            enforce_env=False,
            enforce_torch=False,
        ),
        ram_provider=lambda: _snap(14.0, percent=58.8),
        rss_provider=lambda _pid: None,
    )
    with sched2.acquire_compute_slot("track_b", est_ram_gb=1.0, workers=1, timeout_s=0.5):
        with sched2.acquire_compute_slot("track_a", est_ram_gb=3.0, workers=4, timeout_s=0.5) as h2:
            assert h2.throttled_mode is False
            assert h2.recommended_workers == 4


def test_tmpdir_env_override_and_drive_relative_guard(monkeypatch: pytest.MonkeyPatch):
    # Drive-relative paths like "E:relative_dir" or "E:" must be rejected, while rooted E: passes.
    assert _is_on_e_drive("E:relative_dir") is False
    assert _is_on_e_drive("E:") is False
    assert _is_on_e_drive("") is False
    assert _is_on_e_drive("C:/Users/hostile") is False
    assert _is_on_e_drive("E:/acoustic_cache/tmp") is True
    assert _is_on_e_drive("E:\\acoustic_cache\\tmp") is True

    e_tmp_base = Path("E:/acoustic_cache/tmp")
    e_tmp_base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(e_tmp_base)) as e_sandbox:
        sandbox = Path(e_sandbox)
        cache_root = sandbox / "cache"
        pip_dir = sandbox / "pip"

        # Pre-seed hostile TMPDIR on C: plus drive-relative ACOUSTIC_SCHEDULER_DIR on E:.
        monkeypatch.setenv("TMPDIR", "C:/Users/hostile/AppData/Local/Temp")
        monkeypatch.setenv("TEMP", str(cache_root / "tmp"))
        monkeypatch.setenv("TMP", str(cache_root / "tmp"))
        monkeypatch.setenv("ACOUSTIC_SCHEDULER_DIR", "E:relative_dir")

        # Before configure_e_drive_env, verify_e_drive_env must flag non-E: TMPDIR and drive-relative var.
        pre_report = verify_e_drive_env(require_e_drive=True, check_writable=False)
        assert pre_report["ok"] is False
        assert any("TMPDIR" in v for v in pre_report["violations"])
        assert any("ACOUSTIC_SCHEDULER_DIR" in v for v in pre_report["violations"])

        applied = configure_e_drive_env(
            cache_root=cache_root, pip_cache_dir=pip_dir, force=True, create_dirs=True
        )
        assert Path(applied["TMPDIR"]) == cache_root / "tmp"
        assert Path(os.environ["TMPDIR"]) == cache_root / "tmp"
        assert Path(os.environ["ACOUSTIC_SCHEDULER_DIR"]) == cache_root / "scheduler"
        assert Path(tempfile.gettempdir()) == cache_root / "tmp"

        # Ensure TMPDIR takes precedence in Python's tempfile if it remained on another dir;
        # after configure_e_drive_env(force=True), tempfile.tempdir is reset and points to E:.
        alt_tmp = sandbox / "alt_tmp"
        alt_tmp.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("TMPDIR", str(alt_tmp))
        tempfile.tempdir = None
        assert Path(tempfile.gettempdir()) == alt_tmp

        configure_e_drive_env(
            cache_root=cache_root, pip_cache_dir=pip_dir, force=True, create_dirs=True
        )
        post_report = verify_e_drive_env(require_e_drive=True, check_writable=True)
        assert post_report["ok"] is True, post_report["violations"]
        assert Path(post_report["tempdir"]) == cache_root / "tmp"
        assert Path(post_report["env"]["TMPDIR"]) == cache_root / "tmp"


def test_config_limits_nan_inf_and_requested_max_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sched_dir = tmp_path / "config_limit_sched"
    monkeypatch.setattr(
        "src.utils.resource_scheduler.get_ram_snapshot",
        lambda: _snap(10.0, percent=42.0),
    )

    for bad_pct in (float("nan"), float("inf"), float("-inf"), 0.0, -5.0, 100.1):
        bad_sched = ResourceScheduler(
            SchedulerConfig(
                scheduler_dir=sched_dir,
                max_ram_percent=bad_pct,
                enforce_env=False,
                enforce_torch=False,
            ),
            ram_provider=lambda: _snap(10.0, percent=95.0),
        )
        with pytest.raises(ValueError, match="max_ram_percent"):
            bad_sched.acquire_compute_slot("track_a", est_ram_gb=0.5)
        with pytest.raises(ValueError, match="max_ram_percent"):
            bad_sched.compute_worker_cap(per_worker_ram_gb=1.0, cpu_phys=8)
        with pytest.raises(ValueError, match="max_ram_percent"):
            acquire_compute_slot(
                "track_a",
                est_ram_gb=0.5,
                scheduler_dir=sched_dir,
                max_ram_percent=bad_pct,
                enforce_env=False,
                enforce_torch=False,
            )
        with pytest.raises(ValueError, match="max_ram_percent"):
            compute_worker_cap(
                per_worker_ram_gb=1.0,
                scheduler_dir=sched_dir,
                max_ram_percent=bad_pct,
            )

    for bad_ceil in (float("nan"), float("inf"), float("-inf"), 0.0, -2.0):
        bad_ceil_sched = ResourceScheduler(
            SchedulerConfig(
                scheduler_dir=sched_dir,
                hard_ceiling_gb=bad_ceil,
                enforce_env=False,
                enforce_torch=False,
            ),
            ram_provider=lambda: _snap(10.0, percent=42.0),
        )
        with pytest.raises(ValueError, match="hard_ceiling_gb"):
            bad_ceil_sched.compute_worker_cap(per_worker_ram_gb=1.0, cpu_phys=8)
        with pytest.raises(ValueError, match="hard_ceiling_gb"):
            compute_worker_cap(
                per_worker_ram_gb=1.0,
                scheduler_dir=sched_dir,
                hard_ceiling_gb=bad_ceil,
            )

    for bad_target in (float("nan"), float("inf"), float("-inf"), -1.0):
        bad_target_sched = ResourceScheduler(
            SchedulerConfig(
                scheduler_dir=sched_dir,
                target_used_gb=bad_target,
                enforce_env=False,
                enforce_torch=False,
            ),
            ram_provider=lambda: _snap(10.0, percent=42.0),
        )
        with pytest.raises(ValueError, match="target_used_gb"):
            bad_target_sched.compute_worker_cap(per_worker_ram_gb=1.0, cpu_phys=8)
        with pytest.raises(ValueError, match="target_used_gb"):
            compute_worker_cap(
                per_worker_ram_gb=1.0,
                scheduler_dir=sched_dir,
                target_used_gb=bad_target,
            )

    ok_sched = ResourceScheduler(
        SchedulerConfig(
            scheduler_dir=sched_dir,
            enforce_env=False,
            enforce_torch=False,
        ),
        ram_provider=lambda: _snap(10.0, percent=42.0),
        rss_provider=lambda _pid: 0.2,
    )
    assert ok_sched.compute_worker_cap(0.5, cpu_phys=8, requested_max=0) == 0
    assert compute_worker_cap(0.5, cpu_phys=8, scheduler_dir=sched_dir, requested_max=0) == 0

    # Validation still takes precedence over requested_max=0.
    nan_sched = ResourceScheduler(
        SchedulerConfig(
            scheduler_dir=sched_dir,
            max_ram_percent=float("nan"),
            enforce_env=False,
            enforce_torch=False,
        ),
        ram_provider=lambda: _snap(10.0, percent=42.0),
    )
    with pytest.raises(ValueError, match="max_ram_percent"):
        nan_sched.compute_worker_cap(0.5, cpu_phys=8, requested_max=0)


def test_is_on_e_drive_rejects_driveless_relative_paths_even_when_cwd_on_e(
    monkeypatch: pytest.MonkeyPatch,
):
    e_tmp_base = Path("E:/acoustic_cache/tmp")
    e_tmp_base.mkdir(parents=True, exist_ok=True)
    orig_cwd = os.getcwd()
    with tempfile.TemporaryDirectory(dir=str(e_tmp_base)) as e_sandbox:
        try:
            os.chdir(e_sandbox)

            rejected_paths = (
                "rel_no_drive",
                ".",
                "sched",
                "nested/rel_sched",
                "E:relative_bad",
                "E:foo",
                "E:",
                "",
                "   ",
                "\\\\server\\share\\dir",
                "/acoustic_cache/scheduler",
                "C:/Users/hostile/sched",
                "D:/acoustic_cache/scheduler",
            )
            for bad in rejected_paths:
                assert _is_on_e_drive(bad) is False, f"Expected False for {bad!r}"

            for good in (
                "E:\\acoustic_cache\\scheduler",
                "E:/acoustic_cache/scheduler",
                "e:/acoustic_cache/tmp",
            ):
                assert _is_on_e_drive(good) is True, f"Expected True for {good!r}"

            expected_sched = str(Path("E:/acoustic_cache/scheduler"))
            for rel_val in ("rel_no_drive", "."):
                monkeypatch.setenv("ACOUSTIC_SCHEDULER_DIR", rel_val)
                applied = configure_e_drive_env(force=True, create_dirs=False)
                assert applied["ACOUSTIC_SCHEDULER_DIR"] == expected_sched
                assert os.environ["ACOUSTIC_SCHEDULER_DIR"] == expected_sched
        finally:
            os.chdir(orig_cwd)


def test_acquire_compute_slot_enforce_env_sanitizes_hostile_scheduler_dir(
    monkeypatch: pytest.MonkeyPatch,
):
    e_tmp_base = Path("E:/acoustic_cache/tmp")
    e_tmp_base.mkdir(parents=True, exist_ok=True)
    expected_dir = Path("E:/acoustic_cache/scheduler")

    orig_mkdir = Path.mkdir
    c_drive_mkdirs: list[str] = []

    def _guarded_mkdir(self: Path, *args, **kwargs) -> None:
        if os.path.splitdrive(str(self))[0].upper() == "C:":
            c_drive_mkdirs.append(str(self))
            raise AssertionError(f"Refusing mkdir on drive C: {self}")
        return orig_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", _guarded_mkdir)
    monkeypatch.setattr(
        "src.utils.resource_scheduler.get_ram_snapshot",
        lambda: _snap(12.0, percent=50.0),
    )

    orig_cwd = os.getcwd()
    with tempfile.TemporaryDirectory(dir=str(e_tmp_base)) as e_sandbox_str:
        try:
            e_sandbox = Path(e_sandbox_str)
            os.chdir(e_sandbox)

            reg_file = e_sandbox / "hostile_sched_file.txt"
            reg_file.write_text("not a directory", encoding="utf-8")
            nested_under_file = reg_file / "subdir"

            hostile_values = (
                str(reg_file),
                str(nested_under_file),
                "E:relative_bad",
                "rel_no_drive",
                "C:/Users/hostile/sched",
            )

            for hostile in hostile_values:
                # 1. Module-level acquire_compute_slot(..., enforce_env=True)
                monkeypatch.setenv("ACOUSTIC_SCHEDULER_DIR", hostile)
                with acquire_compute_slot(
                    "track_a",
                    est_ram_gb=0.1,
                    timeout_s=0.5,
                    poll_interval_s=0.02,
                    enforce_env=True,
                    enforce_torch=False,
                ) as h_mod:
                    assert h_mod.scheduler_dir == expected_dir
                    assert Path(os.environ["ACOUSTIC_SCHEDULER_DIR"]) == expected_dir

                # 2. Class-level ResourceScheduler with hostile env present at __init__
                monkeypatch.setenv("ACOUSTIC_SCHEDULER_DIR", hostile)
                sched_init = ResourceScheduler(
                    SchedulerConfig(enforce_env=True, enforce_torch=False),
                    ram_provider=lambda: _snap(12.0, percent=50.0),
                    rss_provider=lambda _pid: 0.2,
                )
                assert sched_init.scheduler_dir == expected_dir
                with sched_init.acquire_compute_slot(
                    "track_a", est_ram_gb=0.1, timeout_s=0.5, poll_interval_s=0.02
                ) as h_cls_init:
                    assert h_cls_init.scheduler_dir == expected_dir
                    assert Path(os.environ["ACOUSTIC_SCHEDULER_DIR"]) == expected_dir

                # 3. Class-level ResourceScheduler when env is mutated to hostile AFTER __init__
                sched_late = ResourceScheduler(
                    SchedulerConfig(enforce_env=True, enforce_torch=False),
                    ram_provider=lambda: _snap(12.0, percent=50.0),
                    rss_provider=lambda _pid: 0.2,
                )
                monkeypatch.setenv("ACOUSTIC_SCHEDULER_DIR", hostile)
                with sched_late.acquire_compute_slot(
                    "track_a", est_ram_gb=0.1, timeout_s=0.5, poll_interval_s=0.02
                ) as h_cls_late:
                    assert h_cls_late.scheduler_dir == expected_dir
                    assert Path(os.environ["ACOUSTIC_SCHEDULER_DIR"]) == expected_dir

            assert c_drive_mkdirs == []
            assert reg_file.is_file()
            assert not (e_sandbox / "rel_no_drive").exists()
            assert not (e_sandbox / "relative_bad").exists()
            assert not Path("E:relative_bad").exists()
        finally:
            os.chdir(orig_cwd)


def test_cold_start_concurrent_mutex_initialization_no_permission_error(tmp_path: Path):
    sched_dir = tmp_path / "cold_start_scheduler"
    sched_dir.mkdir(parents=True, exist_ok=True)
    mutex_path = sched_dir / "mutex.lock"
    state_path = sched_dir / "state.json"

    n_workers = 5
    n_rounds = 3

    for round_idx in range(n_rounds):
        mutex_path.unlink(missing_ok=True)
        state_path.unlink(missing_ok=True)
        assert not mutex_path.exists()

        ready_dir = tmp_path / f"ready_{round_idx}"
        ready_dir.mkdir(parents=True, exist_ok=True)
        go_file = tmp_path / f"go_{round_idx}"
        log_file = tmp_path / f"events_{round_idx}.log"

        child_script = f"""
import sys, time
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT)!r})
from src.utils.resource_scheduler import ResourceScheduler, SchedulerConfig

idx = sys.argv[1]
cfg = SchedulerConfig(
    scheduler_dir=Path({str(sched_dir)!r}),
    target_used_gb=0.0,
    hard_ceiling_gb=100.0,
    max_ram_percent=99.9,
    poll_interval_s=0.02,
    heartbeat_interval_s=0.0,
    allow_serial_above_target=True,
    enforce_env=False,
    enforce_torch=False,
)
sched = ResourceScheduler(cfg)
(Path({str(ready_dir)!r}) / f"{{idx}}.ready").write_text("1", encoding="utf-8")
go_path = Path({str(go_file)!r})
wait_deadline = time.monotonic() + 15.0
while not go_path.exists():
    if time.monotonic() > wait_deadline:
        raise TimeoutError("Timed out waiting for go signal")
    time.sleep(0.001)

track = "track_a" if int(idx) % 2 == 0 else "track_b"
with sched.acquire_compute_slot(track, est_ram_gb=0.1, label=f"r{round_idx}-w{{idx}}", timeout_s=20.0):
    with open({str(log_file)!r}, "a", encoding="utf-8") as fh:
        fh.write(f"ENTER {{idx}}\\n")
        fh.flush()
    time.sleep(0.02)
    with open({str(log_file)!r}, "a", encoding="utf-8") as fh:
        fh.write(f"EXIT {{idx}}\\n")
        fh.flush()
"""

        procs = [
            subprocess.Popen(
                [sys.executable, "-c", child_script, str(idx)],
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for idx in range(n_workers)
        ]

        ready_deadline = time.monotonic() + 15.0
        while time.monotonic() < ready_deadline:
            if len(list(ready_dir.glob("*.ready"))) == n_workers:
                break
            if any(p.poll() is not None for p in procs):
                break
            time.sleep(0.005)
        else:
            for p in procs:
                p.kill()
            pytest.fail(f"Round {round_idx}: workers failed to signal readiness")

        go_file.write_text("go", encoding="utf-8")

        results: list[tuple[int, str, str]] = []
        for p in procs:
            stdout, stderr = p.communicate(timeout=30)
            results.append((p.returncode, stdout, stderr))

        for idx, (rc, stdout, stderr) in enumerate(results):
            assert "PermissionError" not in stderr, f"Round {round_idx} worker {idx} PermissionError: {stderr}"
            assert "PermissionError" not in stdout, f"Round {round_idx} worker {idx} PermissionError: {stdout}"
            assert rc == 0, f"Round {round_idx} worker {idx} exited with {rc}: {stderr or stdout}"

        lines = [ln.strip() for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 2 * n_workers
        seen_workers: set[str] = set()
        for pair_idx in range(0, len(lines), 2):
            enter_parts = lines[pair_idx].split()
            exit_parts = lines[pair_idx + 1].split()
            assert enter_parts[0] == "ENTER"
            assert exit_parts[0] == "EXIT"
            assert enter_parts[1] == exit_parts[1]
            seen_workers.add(enter_parts[1])
        assert seen_workers == {str(i) for i in range(n_workers)}

        assert mutex_path.exists()
        assert state_path.exists()
        final_state = json.loads(state_path.read_text(encoding="utf-8"))
        assert final_state["active_slots"] == []
        assert final_state["wait_queue"] == []
