# Independent Review of Milestone M0 (F0 Hard Integrity Gate)

- **Reviewer:** Agent 4 (Integration & Independent Evaluation)
- **Primary Author Reviewed:** Agent 1 (Scientific Integrity & Mathematical Bounds)
- **Review Timestamp (UTC):** `2026-12-16T04:44:30Z`
- **Repository / Branch:** `E:\acoustic_wt_phase_f` (`research/acoustic-v50-phase-f`, base `c3e5c39fa17af0eeb29bd69894e1a7e3bf885029`)
- **Verdict:** **`APPROVED`** (with 4 minor tracked findings/caveats `M0-02`, `M0-03`, `M0-05`, `M0-06`)

---

## Executive Summary

Agent 1's M0 F0 implementation (`src/phase_f/integrity/{splits_f.py, reporting_schema.py, dependency_graph.py, bug_audits.py, tf_uncertainty.py, f0_audit.py}`), Phase F split/gate configs (`configs/rooms/phase_f_splits.yaml`, `configs/benchmarks/phase_f_gates.yaml`), generated F0 deliverables (`results/v5.0/phase_f/f0_integrity/*`, `failure_ledger/failure_ledger_phase_f.md`), and regression/fixture test suite (`tests/unit/test_phase_f_m0_integrity.py`) have been independently audited and verified.

**Verdict is `APPROVED` to proceed to Milestone M1 (`EXP-01`, `EXP-02`, `EXP-03`)**, subject to tracking four minor cleanups/disclosures (`M0-02`, `M0-03`, `M0-05`, `M0-06`) that do not invalidate F0's mathematical, numerical, or split-isolation guarantees.

---

## Audit Against the 5 Mandatory Verification Questions

### 1. `BUG-057..063`, `1.5 cm / 300–400 Hz` TF Uncertainty, and 12 Integrity Checks
- **Independent Re-execution:** Running `run_f0_integrity_audit()` into an isolated temporary directory reproduced `F0_INTEGRITY_GATE_PASS` (`peak_rss_gb = 0.3635 GB`, `wall_time_s = 10.181 s`) with **exact bit-for-bit equality** across `F0_M01..F0_M11`, `f0_tf_uncertainty_analysis.csv`, and `f0_reproduced_failures.csv`.
- **12 Checks (`F0_M01..F0_M12`):** `F0_M01..F0_M10` and `F0_M12` execute genuine mathematical, DSP, `[0, N)` SI-projector, MIMO Nyquist (`8.14 dB >= 6 dB`), `ExactFilteredXOperator` adjoint (`1.366e-15`) & CG convergence (`8.243e-6 <= 1e-5`), split-isolation, and RAM checks. `F0_M11` executes real static path-portability scanning (`0` hardcoded Windows drive/user paths across 8 files) alongside a static `pre_edit_baseline_pytest_unit` reference dict (`M0-02`).
- **`BUG-057..063` & Legacy Phase E Defects:** Verified directly against `E:\acoustic_wt_track_a_m6` and `src/evaluation/` / `src/dsp/`:
  - `BUG-057`: Confirms `block_size_samples=4` (M6.1) vs `1` (M6.2/M6.3) and reproduces paired causal FIR collapse (`25.645 -> 1.729 -> -0.749 dB`, `-26.394 dB` across `K_io in {1, 2, 4, 8, 16}`).
  - `BUG-058`: Confirms `w_eval`/`w_virt`/`w_mon = rng.normal(...)` in `track_a_m61_montecarlo.py:521-523` and reproduces spatial coherence loss (`0.0195` i.i.d. vs `0.9965` 3D monopole / `0.992` `sinc(kr)` at `8 cm`, `150 Hz`).
  - `BUG-059`: Confirms `A0` (`1.3803 dB` on 108 MC rooms) vs `A6` (`5.276 dB` on 11 historical rooms, `M7 = NO-GO`).
  - `BUG-060`–`BUG-063`: Verified tier rejection, finite Oracle sensitivity (`15.338` vs `16.915 dB`, `+1.577 dB`), `"NOT VERIFIED"` -> `"NOT_VERIFIED"` + DAG propagation, `StandardResultRow` coverage/unclipped `eta` fields, `DEF-E7-FREEZE`, `DEF-E5-IFACE`, and `DEF-E0-RELPATH`.
- **`1.5 cm / 300–400 Hz` TF Uncertainty (`tf_uncertainty.py`):**
  - Free-field geometric shift (`4.72° @ 300 Hz`, `6.30° @ 400 Hz`, `15.74° @ 1000 Hz`), 3D ISM modal gradient across 4 `RT60 = 0.35..0.80 s` rooms (`P95 = 10.33° @ 300 Hz`, `10.08° @ 400 Hz`, `61.96° @ 1000 Hz`), clock offset (`9.00° @ 400 Hz`), orientation (`0.6 dB`), and SNR (`18 dB`) are genuinely computed.
  - *Caveat (`M0-03`):* `rmt_aliasing_phase_p95_deg` (`45.12° @ 400 Hz`) and `rmt_alias_rel_err` (`tf_uncertainty.py:198-203`) are parametric scaling curves (`4.5 + 72.0 * alias_ratio**1.25`) above `f_Nyq = 245.0 Hz` rather than an actual 24-pt RMT fit residual on the 3D ISM field.
- **Unit Test & Fixture Suite (`tests/unit/test_phase_f_m0_integrity.py`):** Independently executed `pytest -q tests/unit/test_phase_f_m0_integrity.py` -> **`18 passed in 6.23s`** (including clean-tree temp git repo `unseal_once` & permanent second-unseal rejection).

### 2. Manifest & Artifact SHA-256 Verification
- **PASS:** All `10/10` files in `results/v5.0/phase_f/f0_integrity/` and `2/2` files in `results/v5.0/phase_f/failure_ledger/` match `artifact_hashes.json` with zero mismatches.
- **PASS:** Both `manifest.json` files match `configs/benchmarks/phase_f_gates.yaml` and `configs/rooms/phase_f_splits.yaml` SHA-256s; all `30/30` room `spec_sha256` entries in `configs/rooms/phase_f_splits.yaml` match their canonical JSON hashes.

### 3. `YA01–YA06`, `PF_FINAL`, and `PF_RESERVE` Isolation
- **PASS:** `split_isolation_audit.json` confirms `ya01_ya06_untouched = true` (`0` reads), `pf_final_and_reserve_untouched_in_dev = true`, `disjointness_verified = true`, and `unseal_lock_exists = false` (`phase_f_unseal_lock.json` does not exist). Only `PF_DEV_01..06` and `PF_VAL_01..06` were accessed.
- *Minor Defect (`M0-05`):* `_phase_f_audit_hook` in `splits_f.py:155-157, 206` checks module-global `_ALLOW_PHASE_F_UNSEALED_SPLIT` instead of `guard._unlocked_splits_in_session` and `__exit__` does not reset it (requiring explicit monkeypatch cleanup in `test_phase_f_m0_integrity.py:346,378,394`). `assert_room_authorized` remains per-instance safe.

### 4. Frozen Phase E Modules Untouched
- **PASS:** `git diff c3e5c39fa17af0eeb29bd69894e1a7e3bf885029 -- src/evaluation src/physics src/dsp src/optimization configs/rooms/phase_d1_splits.yaml` is **0 bytes** with **0 untracked files**.
- Fast legacy integrity spot-check (`test_metrics_and_gates.py`, `test_resource_scheduler.py`, `test_phase_e0_integrity.py -k "not causal_bounds_e"`) passed (`28 passed, 1 deselected in 7.35s`).

### 5. Unresolved Defects & `NOT_VERIFIED` / `NO-GO` Boundaries
- **PASS:** `failure_ledger_phase_f.md`, `f0_unresolved_defects.md`, `f0_integrity_verdict.json`, and `f0_dependency_graph.json` accurately keep open:
  - `PRO3_ACTIVE_ONLY_BENCHMARK = NOT_VERIFIED`
  - `TRACK_A_M7_READINESS = FAIL / NO-GO`
  - `HARDWARE_MCU_TIMING = NOT_VERIFIED`
  - `THERMAL_TRANSIENT_MODEL = NOT_VERIFIED`
  - `ASAC_DAEX32EP_4_XMAX = NOT_VERIFIED`
  - `EXPERIMENTAL_LAB_VALIDATION = NOT_VERIFIED`
  - `PCB_OR_PRODUCT_READINESS = NO-GO`
  - Open Phase F remediation targets: `BUG-057`, `BUG-058`, `BUG-059`, `DEF-E5-IFACE`.

---

## Tracked Minor Findings (Non-Blocking for M1 Entry; Clean Up Before Freeze/M3)

1. **`M0-02` (`f0_audit.py:639-644`):** `pre_edit_baseline_pytest_unit` is a static reference dict rather than read from a pytest report; tag explicitly as historical reference metadata and log live Phase F pytest results.
2. **`M0-03` (`tf_uncertainty.py:198-203`):** `rmt_aliasing_phase_p95_deg` / `rmt_alias_rel_err` are parametric curves above `f_Nyq = 245.0 Hz`; disclose explicitly as a parametric spatial-aliasing model in M3 reports (or replace with a 24-pt RMT interpolation residual on the 3D ISM fields).
3. **`M0-05` (`splits_f.py:155-157, 206, 311-316`):** Bind `_phase_f_audit_hook` unseal authorization to `guard._unlocked_splits_in_session` and reset `_ALLOW_PHASE_F_UNSEALED_SPLIT` in `__exit__` before any post-freeze `PF_FINAL` unsealing.
4. **`M0-06` (`manifest.json`):** Commit and push M0 deliverables on `research/acoustic-v50-phase-f` per R1.
