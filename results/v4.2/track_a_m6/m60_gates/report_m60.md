# Track A — M6.0 Regression & Gate Restoration Report

- **Verdict:** `M6.0 MANDATORY GATES FAIL (13/15 PASSED)`
- **Mandatory Gates Passed:** `13 / 15`

## Mandatory Gates (`M60_G0..M60_G14`)

| Gate ID | Status | Measured | Threshold | Notes |
|---|---|---|---|---|
| `M60_G0_SPLIT_ISOLATION_AND_HASHES` | **PASS** | `PASS` | `PASS` | git_dirty=True, allow_dirty=True, violations=0 |
| `M60_G1_STREAMING_CAUSALITY_AND_ISOLATION` | **PASS** | `PASS` | `PASS` |  |
| `M60_G2_TWO_PROCESS_SHA256_REPLAY` | **PASS** | `PASS` | `PASS` | sha256_a=930b023d5fc8e928 |
| `M60_G3_RMT_VIRTUAL_SENSING` | **PASS** | `-13.257` | `<= -6.0 dB` | mean_rmt_db=-19.441 |
| `M60_G4_PHYSICAL_SPE_BOTH_PATHS` | **PASS** | `-20.648` | `<= -15.0 dB` | worst_wall_monitor=-25.045 dB, worst_roving=-20.648 dB |
| `M60_G5_COMMISSIONING_TIME_AND_PROBE` | **PASS** | `3.29` | `<= 5.0 min` | max_probe_s_per_pt=3.100, g5_both_ok=True |
| `M60_G6_TRAFFIC_GLOBAL_AND_COVERAGE` | **FAIL** | `FAIL` | `PASS` | overall=(dl=5.130, cov3=92.1%, cov6=28.5%), min_suite=(dl=4.779, cov3=88.5%, cov6=17.0%) |
| `M60_G7_RAIN_AND_ALL_8_NOISE_CLASSES` | **PASS** | `PASS` | `PASS` | min_suite_rain_dl=3.822, seen_classes=8/8 |
| `M60_G8_WORST_P05_AMPLIFICATION` | **FAIL** | `2.346` | `<= 1.0 dB` |  |
| `M60_G9_FULL_EPISODE_SI_ACTUATOR_BOUNDS` | **PASS** | `PASS` | `PASS` | n_si_checked=109, n_failed=0, u04_4b_ok=True |
| `M60_G10_WATCHDOG_DROPOUT_DIVERGENCE_CLIP` | **PASS** | `PASS` | `PASS` |  |
| `M60_G11_FEEDBACK_DRIFT_AND_HF_UNCERTAINTY` | **PASS** | `PASS` | `PASS` |  |
| `M60_G12_CALIBRATION_DRIFT_AR2` | **PASS** | `PASS` | `PASS` | recal_12pt_dl=4.843 dB |
| `M60_G13_V01_PAIRED_ABLATION_REGRESSION` | **PASS** | `PASS` | `PASS` | c2_qp=0.685 dB, aw_qp=5.679 dB |
| `M60_G14_HEAPQ_DEADLINE_MISS_BEHAVIOR` | **PASS** | `PASS` | `PASS` | tight_misses=375, stale_steps=23909, fg_overruns_tight=7571 |

## Stretch Targets (Tracked Separately)

| Stretch Target | Status | Measured | Threshold |
|---|---|---|---|
| `STRETCH_SPE_LE_MINUS20DB` | `PASS` | `-20.648` | `<= -20.0 dB` |
| `STRETCH_COMM_LE_4MIN` | `PASS` | `3.29` | `<= 4.0 min` |
| `STRETCH_TRAFFIC_DL_GE_6DB` | `FAIL` | `5.13` | `>= 6.0 dB` |
| `STRETCH_TRAFFIC_COV3_GE_95PCT` | `FAIL` | `92.08` | `>= 95.0 %` |
| `STRETCH_TRAFFIC_COV6_GE_50PCT` | `FAIL` | `28.52` | `>= 50.0 %` |
| `STRETCH_RAIN_PER_ROOM_GE_3DB` | `PASS` | `3.351` | `>= 3.0 dB` |
| `STRETCH_WORST_P05_LE_0DB` | `FAIL` | `2.346` | `<= 0.0 dB` |

## NOT VERIFIED Boundaries

- **`PRO3_ACTIVE_ONLY_BENCHMARK`** (`NOT VERIFIED`): No verified controlled fixture ON/OFF active-only dataset for AirPods Pro 3 available locally.
- **`REAL_RECORDING_GENERALIZATION`** (`NOT VERIFIED`): Local repository holds 1 base WAV per noise class; stimuli are synthetic_surrogate and procedural signals.
- **`THERMAL_TRANSIENT_MODEL`** (`NOT VERIFIED`): Voice-coil transient thermal Rth/Cth model requires independent bench validation.
- **`HARDWARE_MCU_TIMING`** (`NOT VERIFIED`): Host Python timing, tracemalloc, and psutil RSS only; embedded target MCU/DSP profiling deferred to M6.3.

## Failure Ledger & Per-Suite Diagnostics

All metrics below are taken directly from `gate_verdict.json`, `per_room_noise_results.csv`, and `commissioning_audit.csv`. See `failure_ledger_m60.md` for full diagnostics; **both failures are genuine frozen D.1 baseline behaviors (0 M6.0 code bugs)** tracked for M6.1 multi-seed commissioning coverage and M6.2 controller remediation.

### Per-Suite Summary (`6B boundary_frame_asym`, from `gate_verdict.json`)

| Suite (`room_id`s) | Traffic `mean_dl_db` (Req >= 3.0) | Traffic `mean_cov3_pct` (Req >= 60.0%) | Traffic `mean_cov6_pct` (Req >= 20.0%) | Rain `mean_dl_db` (Req >= 3.0) | `min_suite` Status |
|---|---|---|---|---|---|
| `dev` (`R03`) | `5.963` | `96.33%` | `52.67%` | `4.840` | Not in `eval_suites` (PASS) |
| `val` (`R07`) | `4.772` | `92.33%` | `17.67%` | `3.467` | Not in `eval_suites` (`cov6 < 20%` observed) |
| **`regression_c1` (`U01–U04`)** | `4.779` | `91.00%` | **`17.00%`** | `3.822` | **FAIL (`M60_G6`: `17.00% < 20.0%`)** |
| `regression_c2` (`V01–V04`) | `5.018` | `88.50%` | `27.50%` | `3.908` | PASS |
| `regression_d` (`W01–W06`) | `5.359` | `94.44%` | `34.67%` | `4.575` | PASS |
| **Overall (`16` traffic / `16` rain)** | `5.130` | `92.08%` | `28.52%` | `4.167` | Overall PASS (`min_suite` FAILS `M60_G6`) |

- **`M60_G6` (`regression_c1` `U01–U04` & `val` `R07`) per-room `traffic` `cov6_pct`:** `U01 = 12.00%` (`dl = 4.683 dB`), `U02 = 16.33%` (`dl = 4.504 dB`), `U03 = 18.00%` (`dl = 5.111 dB`), `U04 = 21.67%` (`dl = 4.818 dB`), and `R07 = 17.67%` (`dl = 4.772 dB`). Individual `< 20%` rooms in passing suites: `V02 = 18.67%`, `V03 = 3.33%`, `W06 = 13.33%`.

### `M60_G8` Root-Cause Summary (`W05` `hvac`)

- **Sole Failing Episode (`1 / 93` in `per_room_noise_results.csv`):** `W05` (`regression_d`, `boundary_frame_asym`, 6 bars, `noise_type = hvac`, line 83): `global_dl_db = 0.111 dB`, `cov3_pct = 69.67%`, `cov6_pct = 26.33%`, `p05_signed_db = -2.346 dB`, **`worst_p05_amp_db = 2.346 dB > 1.0 dB`**, `cvar_5pct_db = -9.395 dB`, `hotspot_gt_1db_pct = 7.0%`, `within_full_episode_si_bounds = True` (`max_v_peak_v = 7.8691 V`, `max_x_peak_mm = 3.3308 mm`, `max_p_active_w = 0.2583 W`, `min_mimo_gm_db = 14.3 dB`).
- **Context & Mechanism:** Across the other `92 / 93` episodes, `91` have `worst_p05_amp_db = 0.0 dB` and `1` (`U04`, 4B `boundary_array`, `traffic`) has `0.286 dB`. In `W05`, all 7 other noise classes pass `worst_p05_amp_db = 0.0 dB` (with `0.67%–1.0%` baseline hotspots), while `W05` has the worst RMT held-out NMSE (`-13.257 dB`, `commissioning_audit.csv:16`). Diagnostic isolation confirmed `near0 = 0` and showed `W05 hvac` is sensitive to within-spec `M3_multisine_bayesian_rir` commissioning seed variance (`S_hat_mon` / `S_hat_virt_seq` swap restores `dl = 6.433–6.750 dB`, `p05_amp = 0.000 dB`) interacting with `100/150/200 Hz` tones under frozen D.1's `cvar_tail_weight = 0.0` (setting `cvar_tail_weight = 0.45` reduces `p05_amp` to `1.001 dB` and raises `dl` to `1.493 dB`). Both `M60_G6` and `M60_G8` are deferred as frozen D.1 baseline limitations for **M6.2** controller remediation (and **M6.1** multi-seed commissioning coverage).
