"""Lightweight utility package for drive-E isolation and RAM-aware scheduling.

This module intentionally avoids importing heavy scientific libraries
(numba, matplotlib, torch) at import time so environment configuration
can take effect before library initialization.
"""

from __future__ import annotations

from src.utils.env_setup import (
    DEFAULT_CACHE_ROOT,
    DEFAULT_PIP_CACHE_DIR,
    SINGLE_THREAD_ENV_VARS,
    configure_e_drive_env,
    enforce_torch_single_thread,
    verify_e_drive_env,
)
from src.utils.resource_scheduler import (
    DEFAULT_HARD_CEILING_GB,
    DEFAULT_MAX_RAM_PERCENT,
    DEFAULT_SCHEDULER_DIR,
    DEFAULT_TARGET_USED_GB,
    DEFAULT_TRACK_PRIORITIES,
    RamSnapshot,
    ResourceScheduler,
    ResourceSchedulerTimeoutError,
    SchedulerConfig,
    SlotHandle,
    acquire_compute_slot,
    compute_safe_worker_count,
    compute_worker_cap,
    get_ram_snapshot,
    worker_initializer,
)

__all__ = [
    "DEFAULT_CACHE_ROOT",
    "DEFAULT_HARD_CEILING_GB",
    "DEFAULT_MAX_RAM_PERCENT",
    "DEFAULT_PIP_CACHE_DIR",
    "DEFAULT_SCHEDULER_DIR",
    "DEFAULT_TARGET_USED_GB",
    "DEFAULT_TRACK_PRIORITIES",
    "RamSnapshot",
    "ResourceScheduler",
    "ResourceSchedulerTimeoutError",
    "SINGLE_THREAD_ENV_VARS",
    "SchedulerConfig",
    "SlotHandle",
    "acquire_compute_slot",
    "compute_safe_worker_count",
    "compute_worker_cap",
    "configure_e_drive_env",
    "enforce_torch_single_thread",
    "get_ram_snapshot",
    "verify_e_drive_env",
    "worker_initializer",
]
