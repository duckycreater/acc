# Independent Review of Milestone M2 (`F4`: Occupied-Room Causal Streaming ANC & 7-Dimension Verdict)

- **Reviewer:** Agent 1 (Scientific Integrity & Mathematical Bounds)
- **Primary Author Reviewed:** Agent 3 (Causality & Control)
- **Review Timestamp (UTC):** `2026-12-16T17:58:00Z`
- **Repository / Branch:** `E:\acoustic_wt_phase_f` (`research/acoustic-v50-phase-f`, base `4b9a8a58d9a34488a8f75a5d1eaa73ba2a682e74`)
- **Verdict:** **`APPROVED`** (`section_15_conclusion = CAUSALITY_LIMITED`, with 3 non-blocking notes `M2-F4-A1-01..M2-F4-A1-03`)

---

## Executive Summary

Agent 3's M2 `F4` deliverables (`src/phase_f/control/{hierarchical_cell_controller,desired_sound_preservation,f4_streaming_anc}.py`, `tests/unit/test_phase_f_control.py`, and `results/v5.0/phase_f/f4_occupied_room/*`, protocol `v5.0_f4_rev2`) have been independently audited against `SPEC.md`, `StandardResultRow`, `[0, N)` SI bounds, split-isolation contracts, and Section 15 stopping rules.

**Verdict is `APPROVED`**: the 7-dimension acceptance verdict honestly rates scientific feasibility and robustness as `FAIL` (`CAUSALITY_LIMITED`), numerical/causal simulation/physical implementation feasibility as `PASS` (`100%` SI compliance and desired-sound preservation), and experimental validation / product readiness as `NOT_VERIFIED` (`NO-GO` for hardware/PCB, `PRO3_ACTIVE_ONLY_BENCHMARK = NOT_VERIFIED`).

---

## 1. Hashes, Manifest, Checkpoints, & RAM (`PASS`)

- **`artifact_hashes.json`:** `9/9` listed hashes (`10/10` files in `results/v5.0/phase_f/f4_occupied_room/`) verified against disk SHA-256 (`0` mismatches).
- **`manifest.json`:** `4/4` `config_sha256` (`phase_f_splits.yaml`, `phase_f_gates.yaml`, `phase_d1_architectures.yaml`, `drivers.yaml`) and `1/1` `dataset_sha256` (`traffic_urban_noise_48k.wav`) match disk (`0` mismatches).
- **Resource Envelope:** `peak_rss_gb = 0.482 GB <= 21.42 GB`, `peak_tracemalloc_mb = 1585.98 MB < 4096 MB`, `wall_time_s = 132.381 s`.
- **`f4_checkpoints.jsonl`:** `12/12` valid room checkpoints (`PF_DEV_01..06`, `PF_VAL_01..06`), `0` stale or malformed records.

---

## 2. `f4_results.csv` (`144` rows — `PASS`)

- **`StandardResultRow.validate()`:** `0` errors across all `144/144` rows (`72` `bounded_occupied` + `72` `unconstrained_moving`).
- **Matched A/B/C Identity:** `0` mismatches (`|delta_total - (delta_passive + delta_active)| <= 1e-3`).
- **Convergence Gate (`<= 1e-5`):** `144/144` rows have `execution_status == "PASS"` and `solver_normal_rel_residual <= 1e-5` (`max = 3.990e-06`, `0` invalid rows).
- **Full-Episode `[0, N)` SI Bounds:** `144/144` (`100.0%`) compliant.
- **Tier & Pro3 Status:** `144/144` rows carry `benchmark_tier == "TIER_CL_CLOSED_LOOP"`; `pro3_benchmark_status == "NOT_VERIFIED"`.

---

## 3. Desired-Sound Preservation, Regime Matrix, & `heapq` Scheduler (`PASS`)

- **`f4_desired_sound_preservation.csv` (`30` rows):** `30/30` pass all three gates (`max |desired_sound_attenuation_db| = 0.0053 dB <= 1.0 dB`, `max desired_sound_distortion_nmse_db = -32.1759 dB <= -20.0 dB`, `min speech_band_preservation_pct = 99.9944% >= 95.0%`), evaluated via matched closed-loop nuisance+desired vs nuisance-only trajectories (`hierarchical_cell_controller.py:1196-1207`).
- **`f4_regime_matrix.csv` (`112` rows):** Covers all `8` noise classes (`ALL_8_NOISE_CLASSES`), all `3` desired classes (`speech`, `music`, `alarm`), moving occupant trajectories, and `K_io in {1, 2, 4}`, with `112/112` (`100%`) `[0, N)` SI compliance and `112/112` desired-sound preservation pass.
- **`heapq` FG/BG Scheduler:** Verified (`n_samples_run = 2400`, `mean_step_compute_us = 129.816`, `p99_step_compute_us = 286.623`, `fg_overruns = 0` vs `1000 us` budget, `bg_jobs_launched = 37`, `bg_commits = 36`, `bg_deadline_misses = 0`, `bg_mean_ms = 0.57 ms`, `streaming_ram_bytes = 451752`).

---

## 4. 7-Dimension Verdict (`f4_acceptance_verdict.json`) & Section 15 (`PASS`)

- **Independent 7-Dimension Ratings (6-state enum, zero collapsed `PASS`):**
  - `Scientific feasibility`: **`FAIL`** (screening targets missed; `80-250 Hz` bounded mean `4.493 dB`, max airborne `8.36 dB < 20 dB`, `max_worst_p05_amp_db = 11.742 dB > 1.0 dB`)
  - `Numerical verification`: **`PASS`** (`max_solver_rel_residual = 3.990e-06 <= 1e-5`, finite, A/B/C exact)
  - `Causal simulation`: **`PASS`** (`100%` `[0, N)` SI bounds, `heapq` FG/BG verified)
  - `Robustness`: **`FAIL`** (unconstrained moving-occupant screening missed, `max_worst_p05_amp_db = 11.742 dB > 1.0 dB`)
  - `Physical implementation feasibility`: **`PASS`** (all 44 ND91-4 drivers have verified `Xmax/Vmax/Pmax`, `100%` SI compliant, `heapq` memory `451.8 KB`)
  - `Experimental validation`: **`NOT_VERIFIED`**
  - `Product readiness`: **`NOT_VERIFIED`** (`hardware_readiness = NO-GO`)
- **Section 15 Conclusion:** **`CAUSALITY_LIMITED`** (`pro3_benchmark_status = NOT_VERIFIED`). All `screening_stats_bounded` and `screening_stats_unconstrained` numbers match `f4_results.csv` exactly.

---

## 5. Split Isolation, Frozen Phase E, Portability, & Unit Tests (`PASS`)

- **Split Isolation:** `0` reads of `YA01–YA06`, `PF_FINAL`, or `PF_RESERVE`; `phase_f_unseal_lock.json` absent.
- **Frozen Phase E:** `git diff` across `src/evaluation`, `src/physics`, `src/dsp`, `src/optimization`, `configs/rooms/phase_d1_splits.yaml`, `test_metrics_and_gates.py`, and `test_phase_e0_integrity.py` is **`0 bytes`**.
- **Path Portability & Imports:** `0` hardcoded `C:\Users\`, `E:\`, or `D:\` path literals and `0` AST imports of `split_guard`, `split_audit`, or `track_a_m6_gates` across `src/phase_f/control/*.py`.
- **Unit Tests:** `pytest -q tests/unit/test_phase_f_control.py` -> **`22 passed in 7.61s`**.

---

## Non-Blocking Notes for M3 Disclosure

1. **`M2-F4-A1-01` (`desired_sound_preservation.py:361-363`):** At `fs_hz = 4800 Hz`, `speech_band_preservation_pct` evaluates over `speech_band_used_hz = [300.0, 2304.0] Hz` (`0.48 * fs_hz` Nyquist cap) rather than `300–3400 Hz`.
2. **`M2-F4-A1-02` (`f4_streaming_anc.py:1388`):** `heapq` telemetry uses Python/Numba harness `fg_budget_us = 1000.0 us` (`p99 = 286.623 us` vs `208.33 us` real-time sample period at `4800 Hz`), and does not imply verified bare-metal MCU cycle timing (`HARDWARE_MCU_TIMING = NOT_VERIFIED`).
3. **`M2-F4-A1-03` (`manifest.json`):** `git_dirty` / `code_and_config_dirty` are `true` prior to committing M2 F4 deliverables.
