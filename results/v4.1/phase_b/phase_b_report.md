# AAS-Bar Acoustic Research V4.1 — Phase B Report (M3 Topology & M4 Causal Control)

**Phase A Frozen Base:** `3d5c0c6` (`research/acoustic-v41`)  
**Generated (UTC):** `2026-12-03T12:24:15.092861+00:00`  
**Phase B Verdict (6B Priority Config on Unseen FINAL_TEST `T01–T04`):** **`NO-GO`**  
**Separate 4-Bar Gate (`B5`):** **`PASS`**  
**PCB / Hardware Sign-Off:** **`NO-GO (Requires M5-M8 Adaptive, Robustness, Five Modes & Bench Validation)`**

> **Scope & Honesty Note:** All latency values (`12 µs .. 10 ms`) are simulation parameters (plus explicit `250 µs` ADC/DAC/anti-alias ledger), NOT bench measurements of ADAU1777. Driver parameters remain `published_unverified_local_pdf`. No gate is hardcoded.

## 1. Phase B Acceptance Gates (`B0–B5`)

| Gate ID | Scope | Measured | Threshold | Status |
|---|---|---|---|---|
| `B0_PARSEVAL_SI_UNIT_AUDIT` | `Mandatory` | `PASS` | `PASS` | **PASS** |
| `B0_PREFIX_INVARIANCE_CAUSALITY` | `Mandatory` | `PASS` | `PASS` | **PASS** |
| `B1_MULTIPATH_L1_L2_ALIGNMENT` | `Mandatory` | `0.8486` | `>= 0.7 Pearson r` | **PASS** |
| `B2_CAUSAL_6B_FINALTEST_GLOBAL_DL` | `Mandatory` | `-10.149` | `>= 3.0 dB` | **FAIL** |
| `B2_CAUSAL_6B_FINALTEST_COV3` | `Mandatory` | `73.0` | `>= 60.0 %` | **PASS** |
| `B2_CAUSAL_6B_FINALTEST_COV6` | `Mandatory` | `45.0` | `>= 20.0 %` | **PASS** |
| `B2_CAUSAL_6B_FINALTEST_P05_AMP` | `Mandatory` | `15.999` | `<= 1.0 dB` | **FAIL** |
| `B3_ORACLE_RETENTION_6B_FINALTEST` | `Advisory` | `-20069042.93` | `>= 60.0 %` | **FAIL** |
| `B4_ROBUSTNESS_NO_DIVERGENCE_6B` | `Mandatory` | `-53.305` | `>= -3.0 dB` | **FAIL** |
| `B5_SEPARATE_4BAR_FINALTEST_GLOBAL_DL` | `Advisory` | `4.568` | `>= 3.0 dB` | **PASS** |
| `FUTURE_M5_ADAPTIVE_GLOBAL_CONTROLLER` | `Advisory` | `None` | `PASS` | **NOT VERIFIED** |
| `FUTURE_M6_FULL_ROBUSTNESS_MONTECARLO` | `Advisory` | `None` | `PASS` | **NOT VERIFIED** |
| `FUTURE_M7_FIVE_MODES_INTEGRATION` | `Advisory` | `None` | `PASS` | **NOT VERIFIED** |
| `FUTURE_M8_HARDWARE_WORKLOAD_BENCH` | `Advisory` | `None` | `PASS` | **NOT VERIFIED** |

---
## 2. Red-Team RT-01: Parseval SI Audit & SPL Constraint Onset (`R03`)

- **Parseval Time-vs-Frequency Relative Error:** `4.65e-16` (**PASS**)
- **Multi-Path L1 Modal vs L2 ISM (4 paths on R03):** Mean log-mag Pearson $r = 0.8486$, mean complex cosine similarity = `0.9346`, mean 640-tap energy lost = `81.13%` vs 4096-tap = `4.43%`.

### SPL Actuator Stress Sweep (`6B Boundary`, `Dayton ND91-4`, `1.10 L`, Crest Factor `3.0`)

| Indoor Modal SPL | Uncon ΔL (dB) | Con ΔL (dB) | Linear Pred Power (W) | Actual Con Power (W) | Peak $X$ (mm) | $X_{\max}$ Util | Active Limit |
|---|---|---|---|---|---|---|---|
| `75 dB` | `+10.72` | `+10.72` | `0.102` | `0.102` | `0.63` | `12.3%` | `none` |
| `85 dB` | `+10.72` | `+10.72` | `1.02` | `1.0198` | `1.98` | `38.8%` | `none` |
| `95 dB` | `+10.72` | `+10.55` | `10.2` | `7.2938` | `4.44` | `87.2%` | `rail_vmax` |
| `100 dB` | `+10.72` | `+8.12` | `32.2552` | `8.5628` | `4.45` | `87.2%` | `rail_vmax` |
| `105 dB` | `+10.72` | `+4.42` | `102.0` | `8.002` | `4.50` | `88.2%` | `rail_vmax` |

---
## 3. M3 — Multi-Scenario Topology Shortlist (5 Acoustic Scenarios × 14 Rooms)

Scenarios: `aperture_az25_coh`, `aperture_az60_coh`, `aperture_diffuse_incoh`, `dual_entry_door_window`, `flanking_uncorrelated_15pct`. Selection performed strictly on `DEV (R01–R06)`.

| Shortlisted Config | Role | DEV 5-Scen Mean ΔL | VAL 5-Scen Mean ΔL | **FINAL_TEST 5-Scen Mean ΔL** | FINAL_TEST Cov ≥3 dB | FINAL_TEST P05 (signed) |
|---|---|---|---|---|---|---|
| `boundary_array (4B)` | `cost_entry_4b_boundary` | `+5.89 dB` | `+4.16 dB` | **`+5.21 dB`** | `88.1%` | `+2.58 dB` |
| `hybrid (4B)` | `cost_entry_4b_hybrid_surround_balance` | `+5.29 dB` | `+4.12 dB` | **`+4.87 dB`** | `85.8%` | `+2.33 dB` |
| `boundary_array (6B)` | `priority_6b_boundary_candidate` | `+9.01 dB` | `+6.52 dB` | **`+7.96 dB`** | `99.1%` | `+5.48 dB` |
| `boundary_array (8B)` | `upper_reference_8b_boundary` | `+9.61 dB` | `+6.84 dB` | **`+8.49 dB`** | `99.4%` | `+5.82 dB` |
| `boundary_frame_asym (6B)` | `best_dev_asymmetric_frame_6b` | `+10.77 dB` | `+9.80 dB` | **`+10.35 dB`** | `99.6%` | `+7.03 dB` |

---
## 4. M4 — Tier-B Causal Multichannel Wiener FIR vs Matched Tier-A ISM Oracle

Configuration: `fs_sim = 4000 Hz`, `RIR = 160 ms` (`>99%` energy retained), `FIR = 64 taps`, `DSP delay = 100.0 µs` + `ADC/DAC/AA = 250.0 µs`, Realistic Ref = `SNR 40.0 dB + 5% residual feedback`.

### 4.1 Unseen FINAL_TEST Rooms (`T01–T04`, Traffic `80–250 Hz`)

| Config | Tier-A ISM Oracle (dB) | Tier-B Clean Ref (dB) | **Tier-B Realistic (dB)** | **Retention η (%)** | Cov ≥3 dB | Cov ≥6 dB | Signed P05 (dB) | Worst-5% Amp | Mean Power (W) |
|---|---|---|---|---|---|---|---|---|---|
| `boundary_array (4B)` | `+7.07` | `+4.63` | **`+4.57`** | **`81.17%`** | `81.5%` | `24.9%` | `+1.71` | `0.00` | `10.177` |
| `hybrid (4B)` | `+6.44` | `+4.38` | **`-39.02`** | **`-31460453.26%`** | `21.3%` | `0.8%` | `-43.86` | `44.33` | `28691991.430` |
| `boundary_array (6B)` | `+9.96` | `+6.24` | **`-10.15`** | **`-20069042.93%`** | `73.0%` | `45.0%` | `-13.40` | `16.00` | `25732747.232` |
| `boundary_array (8B)` | `+10.13` | `+6.24` | **`-10.39`** | **`-23884770.51%`** | `72.4%` | `44.6%` | `-13.69` | `16.19` | `27529192.900` |
| `boundary_frame_asym (6B)` | `+13.66` | `+7.35` | **`-25.82`** | **`-50116124.24%`** | `49.7%` | `41.4%` | `-29.67` | `32.16` | `35223649.390` |

### 4.2 Gate B4 Stress Tests (`R03`, Traffic, Pre-Trained Nominal Weights)

| Config | Nominal (dB) | Plant Mismatch ±2 dB / ±500 µs | Bar-0 Dropout | High Feedback (15%) + SNR 30 dB |
|---|---|---|---|---|
| `boundary_array_4bars` | `+5.11` | `+4.56 dB` | `+2.67 dB` | `-55.86 dB` |
| `hybrid_4bars` | `-51.97` | `-52.69 dB` | `-48.84 dB` | `-57.73 dB` |
| `boundary_array_6bars` | `+6.37` | `+5.93 dB` | `+5.60 dB` | `-53.30 dB` |
| `boundary_array_8bars` | `+6.58` | `+5.96 dB` | `+5.09 dB` | `-57.93 dB` |

### 4.3 Visual Evidence

- [M4 Latency Sweep & Retention η](spatial_maps/v41_m4_latency_sweep.png)
- [Tier-A vs Tier-B Across VAL & Unseen FINAL_TEST](spatial_maps/v41_m4_tier_a_vs_tier_b_splits.png)
