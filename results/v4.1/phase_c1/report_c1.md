# AAS-Bar Acoustic Research V4.1 — Phase C.1 Realizability & Streaming Report

**Code Commit:** `203ab0f2efb35f6238207ac831aaf37a78e2b157` (`research/acoustic-v41-c1`, `git_dirty=False`)  
**Frozen Phase C Baseline:** `9b2386d2a4b413cdeda46d0c5627aec5f7ec4ce5`  
**Generated (UTC):** `2026-12-04T20:42:08.737052+00:00`  
**Phase C.1 Verdict:** **`NO-GO FOR M6 (MANDATORY PHASE C.1 GATE FAILED — SEE GATE LEDGER)`**  
**Separate 4-Bar Entry SKU Gate:** **`FAIL`** (`2.753 dB`)  
**PCB / Hardware Sign-Off:** **`NO-GO (Requires M6 Monte Carlo, M7 Five Modes & M8 Bench Validation)`**

## 1. Phase C.1 Acceptance Gates (`C1-G0 .. C1-G6`)

| Gate ID | Scope | Measured | Threshold | Status |
|---|---|---|---|---|
| `C1_G0_ISOLATION_AND_FIXTURES` | `Mandatory` | `PASS` | `PASS` | **PASS** |
| `C1_G1_STREAMING_TIMING_AND_FEEDBACK` | `Mandatory` | `PASS` | `PASS` | **PASS** |
| `C1_G2_RMT_VIRTUAL_SENSING_NMSE` | `Mandatory` | `-19.528` | `<= -6.0 dB` | **PASS** |
| `C1_G2_PHYSICAL_SPE_MISALIGN` | `Mandatory` | `-15.913` | `<= -15.0 dB` | **PASS** |
| `C1_G3_6B_TRAFFIC_GLOBAL_DL` | `Mandatory` | `3.826` | `>= 3.0 dB` | **PASS** |
| `C1_G3_6B_TRAFFIC_COV3` | `Mandatory` | `79.25` | `>= 60.0 %` | **PASS** |
| `C1_G3_6B_TRAFFIC_COV6` | `Mandatory` | `6.16` | `>= 20.0 %` | **FAIL** |
| `C1_G3_6B_RAIN_NO_ZERO_COLLAPSE` | `Mandatory` | `3.018` | `>= 3.0 dB` | **PASS** |
| `C1_G4_NO_UNHANDLED_DIVERGENCE_AND_WATCHDOG` | `Mandatory` | `PASS` | `PASS` | **PASS** |
| `C1_G4_WORST_P05_AMPLIFICATION` | `Mandatory` | `0.267` | `<= 1.0 dB` | **PASS** |
| `C1_G5_SI_ACTUATOR_BOUNDS` | `Mandatory` | `FAIL` | `PASS` | **FAIL** |
| `C1_G6_CLEAN_COMMIT_REPRODUCIBILITY` | `Mandatory` | `PASS` | `PASS` | **PASS** |
| `C1_SEPARATE_4B_ENTRY_SKU_GLOBAL_DL` | `Advisory` | `2.753` | `>= 3.0 dB` | **FAIL** |
| `C1_G5_THERMAL_TRANSIENT_MODEL` | `Advisory` | `None` | `PASS` | **NOT VERIFIED** |
| `FUTURE_M6_MONTECARLO_100_ROOMS` | `Advisory` | `None` | `PASS` | **NOT VERIFIED** |
| `FUTURE_M7_FIVE_MODES_INTEGRATION` | `Advisory` | `None` | `PASS` | **NOT VERIFIED** |
| `FUTURE_M8_MCU_BENCH_VALIDATION` | `Advisory` | `None` | `PASS` | **NOT VERIFIED** |

## 2. C1.1 — Physical Monitor SPE & 3-Level Virtual Calibration Audit

| Room | Split | Wall Monitor SPE (15 dB) | RMT Held-Out NMSE | Level 2: Roving Mic (+1.5 cm jitter) | Level 3: Blind `O*S_m` (Sufficient?) |
|---|---|---|---|---|---|
| `R03` | `dev` | `-18.43 dB` | `-25.73 dB` | `-17.20 dB` | `+8.02 dB` (`False`) |
| `R07` | `val` | `-17.76 dB` | `-17.08 dB` | `-14.98 dB` | `+10.69 dB` (`False`) |
| `T01` | `regression` | `-17.94 dB` | `-22.54 dB` | `-17.27 dB` | `+8.35 dB` (`False`) |
| `U01` | `final_test_c1` | `-18.22 dB` | `-22.77 dB` | `-16.66 dB` | `+8.15 dB` (`False`) |
| `U02` | `final_test_c1` | `-17.85 dB` | `-21.61 dB` | `-15.40 dB` | `+5.26 dB` (`False`) |
| `U03` | `final_test_c1` | `-16.78 dB` | `-18.03 dB` | `-16.03 dB` | `+6.62 dB` (`False`) |
| `U04` | `final_test_c1` | `-17.24 dB` | `-15.70 dB` | `-15.56 dB` | `+8.61 dB` (`False`) |

## 3. C1.2 — Dual-Rate Foreground DMA Latency Sweep (`R03 DEV`, `L_w = 64` Decoupled)

| `K_io` (samples) | DMA Buffer Latency | Total Electronic Loop | Global ΔL | Cov ≥3 dB | Cov ≥6 dB | Signed P05 | Host FG Compute | Streaming RAM |
|---|---|---|---|---|---|---|---|---|
| `1` | `0.25 ms` | `0.57 ms` | **`+4.80 dB`** | `85.0%` | `30.7%` | `+1.96 dB` | `77.7 µs` | `3944 KB` |
| `4` | `1.00 ms` | `1.32 ms` | **`+3.93 dB`** | `74.0%` | `12.0%` | `+1.40 dB` | `207.9 µs` | `3944 KB` |
| `8` | `2.00 ms` | `2.33 ms` | **`+2.83 dB`** | `47.3%` | `0.3%` | `+0.33 dB` | `230.1 µs` | `3944 KB` |
| `16` | `4.00 ms` | `4.33 ms` | **`+2.05 dB`** | `21.7%` | `0.0%` | `-0.30 dB` | `218.3 µs` | `3944 KB` |
| `32` | `8.00 ms` | `8.32 ms` | **`+1.56 dB`** | `1.0%` | `0.0%` | `+0.01 dB` | `261.8 µs` | `3944 KB` |
| `64` | `16.00 ms` | `16.32 ms` | **`+0.99 dB`** | `0.3%` | `0.0%` | `-0.31 dB` | `301.1 µs` | `3945 KB` |

## 4. C1.5 — Rain `0.00 dB` Diagnostic Waterfall (`T01 Regression`, 6B Boundary)

- **Legacy Phase C PBFDAF (`T01 Rain`):** `u_rms = 0.0`, `zero_frac = 100.0%`, `failsafe_triggered = True` (at `1.264 s`).
- **Fixed Phase C.1 Dual-Rate Block-RLS (`T01 Rain`):** Global ΔL = **`+3.75 dB`** (`Cov ≥ 3 dB = 79.3%`, `P05 signed = +2.10 dB`, `V_peak = 6.45 V`, watchdog events = `0`).
- **D5 Batch vs Block-RLS Fixture Error:** `0.00114` (`PASS`).

## 5. C1.6 — Unseen `FINAL_TEST_C1 (U01–U04)` Per-Room & Per-Source Results (Frozen DEV/VAL Controller)

| Room | Topology | Source | Controller | Tier-A Ref | **Global ΔL** | Cov ≥3 dB | Cov ≥6 dB | Signed P05 | Min Pt | Min MIMO GM | V_pk (V) | P_act (W) | X_pk (mm) | Watchdog |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `U01` | `boundary_array_4B` | `traffic` | `dual_rate_block_rls` | `+7.27` | **`+3.45 dB`** | `68.7%` | `3.7%` | `+1.62` | `-5.83` | `21.6 dB` | `10.98` | `1.20` | `5.02` | `0` |
| `U01` | `hybrid_4B` | `traffic` | `dual_rate_block_rls` | `+4.64` | **`+2.79 dB`** | `56.3%` | `0.3%` | `-0.27` | `-6.02` | `20.4 dB` | `10.12` | `0.99` | `4.57` | `0` |
| `U01` | `boundary_array_6B` | `traffic` | `dual_rate_block_rls` | `+10.15` | **`+4.91 dB`** | `95.7%` | `20.3%` | `+3.07` | `-0.87` | `20.8 dB` | `6.41` | `0.37` | `2.79` | `0` |
| `U01` | `boundary_array_6B` | `traffic` | `streaming_global_fxnlms_ref` | `+10.15` | **`+0.58 dB`** | `0.3%` | `0.0%` | `-0.53` | `-1.17` | `48.6 dB` | `0.49` | `0.00` | `0.19` | `0` |
| `U01` | `boundary_array_6B` | `karaoke` | `dual_rate_block_rls` | `+13.89` | **`+7.27 dB`** | `98.7%` | `86.0%` | `+4.54` | `-4.43` | `21.7 dB` | `5.28` | `0.11` | `2.05` | `0` |
| `U01` | `boundary_array_6B` | `construction` | `dual_rate_block_rls` | `+11.36` | **`+5.52 dB`** | `95.3%` | `34.3%` | `+3.13` | `-2.69` | `21.4 dB` | `6.58` | `0.38` | `3.04` | `0` |
| `U01` | `boundary_array_6B` | `rain` | `dual_rate_block_rls` | `+8.64` | **`+3.88 dB`** | `83.3%` | `4.7%` | `+2.09` | `-0.92` | `21.0 dB` | `6.25` | `0.32` | `2.52` | `0` |
| `U01` | `boundary_frame_asym_6B` | `traffic` | `dual_rate_block_rls` | `+12.84` | **`+5.12 dB`** | `95.0%` | `24.3%` | `+3.01` | `+0.99` | `24.0 dB` | `9.67` | `0.96` | `4.78` | `0` |
| `U02` | `boundary_array_4B` | `traffic` | `dual_rate_block_rls` | `+5.60` | **`+2.95 dB`** | `57.7%` | `0.0%` | `+1.14` | `-3.08` | `22.6 dB` | `6.86` | `0.51` | `3.21` | `0` |
| `U02` | `hybrid_4B` | `traffic` | `dual_rate_block_rls` | `+4.12` | **`+2.65 dB`** | `46.3%` | `1.7%` | `+0.86` | `-6.16` | `27.7 dB` | `8.47` | `0.73` | `3.97` | `0` |
| `U02` | `boundary_array_6B` | `traffic` | `dual_rate_block_rls` | `+8.60` | **`+3.40 dB`** | `69.0%` | `2.0%` | `+1.28` | `-0.46` | `23.9 dB` | `6.73` | `0.45` | `3.02` | `0` |
| `U02` | `boundary_array_6B` | `karaoke` | `dual_rate_block_rls` | `+11.04` | **`+5.96 dB`** | `91.7%` | `54.0%` | `+1.55` | `-1.49` | `20.4 dB` | `4.58` | `0.15` | `2.03` | `0` |
| `U02` | `boundary_array_6B` | `construction` | `dual_rate_block_rls` | `+10.52` | **`+4.60 dB`** | `83.7%` | `19.3%` | `+1.68` | `+0.02` | `24.1 dB` | `6.65` | `0.24` | `3.00` | `0` |
| `U02` | `boundary_array_6B` | `rain` | `dual_rate_block_rls` | `+7.37` | **`+2.66 dB`** | `42.0%` | `0.3%` | `+1.13` | `-0.76` | `25.3 dB` | `6.22` | `0.39` | `2.63` | `0` |
| `U02` | `boundary_frame_asym_6B` | `traffic` | `dual_rate_block_rls` | `+12.23` | **`+4.02 dB`** | `80.0%` | `7.0%` | `+1.90` | `-0.76` | `21.4 dB` | `6.31` | `0.45` | `2.71` | `0` |
| `U03` | `boundary_array_4B` | `traffic` | `dual_rate_block_rls` | `+6.09` | **`+2.70 dB`** | `48.7%` | `0.0%` | `+1.03` | `-4.64` | `24.6 dB` | `5.46` | `0.23` | `2.33` | `0` |
| `U03` | `hybrid_4B` | `traffic` | `dual_rate_block_rls` | `+5.79` | **`+3.27 dB`** | `66.0%` | `0.3%` | `+1.29` | `-2.33` | `21.4 dB` | `6.79` | `0.42` | `3.18` | `0` |
| `U03` | `boundary_array_6B` | `traffic` | `dual_rate_block_rls` | `+8.83` | **`+3.53 dB`** | `81.7%` | `0.0%` | `+1.88` | `+0.60` | `26.4 dB` | `7.53` | `0.29` | `3.23` | `0` |
| `U03` | `boundary_array_6B` | `karaoke` | `dual_rate_block_rls` | `+11.54` | **`+5.04 dB`** | `95.0%` | `33.7%` | `+3.03` | `-2.09` | `26.1 dB` | `4.04` | `0.08` | `1.75` | `0` |
| `U03` | `boundary_array_6B` | `construction` | `dual_rate_block_rls` | `+10.20` | **`+4.42 dB`** | `90.7%` | `1.7%` | `+2.76` | `+1.61` | `25.2 dB` | `6.14` | `0.16` | `2.81` | `0` |
| `U03` | `boundary_array_6B` | `rain` | `dual_rate_block_rls` | `+7.25` | **`+2.71 dB`** | `43.3%` | `0.0%` | `+1.57` | `+0.14` | `30.0 dB` | `7.42` | `0.30` | `3.03` | `0` |
| `U03` | `boundary_frame_asym_6B` | `traffic` | `dual_rate_block_rls` | `+11.74` | **`+4.57 dB`** | `93.3%` | `1.7%` | `+2.75` | `-1.39` | `22.2 dB` | `6.72` | `0.40` | `3.16` | `0` |
| `U04` | `boundary_array_4B` | `traffic` | `dual_rate_block_rls` | `+2.70` | **`+1.91 dB`** | `26.3%` | `0.0%` | `-0.19` | `-1.14` | `23.7 dB` | `11.45` | `0.87` | `5.30` | `0` |
| `U04` | `hybrid_4B` | `traffic` | `dual_rate_block_rls` | `+4.32` | **`+2.33 dB`** | `32.3%` | `0.0%` | `-0.05` | `-2.26` | `19.0 dB` | `9.26` | `0.69` | `4.48` | `0` |
| `U04` | `boundary_array_6B` | `traffic` | `dual_rate_block_rls` | `+6.16` | **`+3.47 dB`** | `70.7%` | `2.3%` | `+1.54` | `-0.33` | `23.0 dB` | `7.90` | `0.47` | `3.83` | `0` |
| `U04` | `boundary_array_6B` | `karaoke` | `dual_rate_block_rls` | `+12.00` | **`+6.70 dB`** | `96.0%` | `63.7%` | `+3.48` | `+0.57` | `27.8 dB` | `8.21` | `0.35` | `3.34` | `0` |
| `U04` | `boundary_array_6B` | `construction` | `dual_rate_block_rls` | `+8.80` | **`+5.03 dB`** | `88.3%` | `33.7%` | `+2.25` | `+0.27` | `22.5 dB` | `8.01` | `0.31` | `3.76` | `0` |
| `U04` | `boundary_array_6B` | `rain` | `dual_rate_block_rls` | `+5.21` | **`+2.82 dB`** | `50.7%` | `0.0%` | `+1.04` | `-0.87` | `23.9 dB` | `7.93` | `0.57` | `2.69` | `0` |
| `U04` | `boundary_frame_asym_6B` | `traffic` | `dual_rate_block_rls` | `+11.64` | **`+5.05 dB`** | `93.0%` | `27.7%` | `+2.76` | `+0.50` | `24.8 dB` | `9.85` | `0.73` | `4.80` | `0` |

### 5.1 Per-Room & Per-Source Honesty Notes (No Mean Masking)
- **6-Bar SI Bounds:** `20/20` unseen `U01–U04` 6-bar runs stayed strictly inside `Vmax`, `Xmax`, and steady `Pmax` limits.
- **4-Bar SI Bounds Exceedances:** `U04 boundary_array_4B (103.84% Xmax)` (proves voltage-only rail limiting does not prevent low-frequency cone excursion overshoot on 4-bar arrays at 75 dB SPL).
- **Per-Room Rain `< 3.0 dB` (even when mean ≥ 3 dB):** `U02 (+2.66 dB), U03 (+2.71 dB), U04 (+2.82 dB)`.

## 6. Visual Evidence

- [C1.1–C1.2 Dual-Rate Latency Sweep & 3-Level Calibration](plots/c1_latency_and_3level_calibration.png)
- [C1.4–C1.6 Unseen FINAL_TEST_C1 (U01–U04) & SI Actuator Utilization](plots/c1_final_test_u01_u04_and_actuators.png)