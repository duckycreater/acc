# AAS-Bar Acoustic Research V4.1 — Phase A Report (M0 → M1 → M2)

**Commit Base:** `6ec8503778455c38c42ebe63f4817aac9f206493` (`research/acoustic-v41`)  
**Generated (UTC):** `2026-12-02T13:48:24.269405+00:00`  
**Phase A Gate Verdict:** **`GO FOR M3/M4 RESEARCH (NOT PCB)`**  
**PCB / Hardware Sign-Off:** **`NO-GO (Requires M3-M8 Causal, Adaptive, Robustness & Bench Validation)`**

> **Disclaimer (Roadmap Principle):** All thresholds are internal R&D targets, not commercial commitments or WHO/IEC certifications. Every metric below is generated directly from executed Phase A code.

## 1. Automated Acceptance Gate Summary

| Gate ID | Mandatory | Measured | Threshold | Status |
|---|---|---|---|---|
| `M0_TRUTHFUL_BASELINE_AUDIT` | `YES` | `PASS` | `PASS` | **PASS** |
| `M1_ISM_DIRECT_DELAY` | `YES` | `0.3582` | `<= 1.0 samples` | **PASS** |
| `M1_L1_L2_MODAL_ALIGNMENT` | `YES` | `0.9288` | `>= 0.7 Pearson r` | **PASS** |
| `M2_ORACLE_HELDOUT_GLOBAL_MODAL` | `YES` | `8.316` | `>= 3.0 dB` | **PASS** |
| `M2_ORACLE_HELDOUT_COV_3DB` | `YES` | `99.17` | `>= 60.0 %` | **PASS** |
| `M2_ORACLE_HELDOUT_COV_6DB` | `YES` | `81.44` | `>= 20.0 %` | **PASS** |
| `M2_ORACLE_HELDOUT_PEAK_MODE` | `YES` | `27.45` | `>= 8.0 dB` | **PASS** |
| `M2_ORACLE_HELDOUT_WORST_TAIL_5PCT` | `YES` | `0.0` | `<= 1.0 dB` | **PASS** |
| `M2_BENCHMARK_ROOM_COUNT` | `YES` | `10.0` | `>= 10 rooms` | **PASS** |
| `ADVISORY_4BAR_HELDOUT_GLOBAL_MODAL` | `Advisory` | `4.895` | `>= 3.0 dB` | **PASS** |
| `FUTURE_M4_CAUSAL_LIMITS` | `Advisory` | `None` | `PASS` | **NOT VERIFIED** |
| `FUTURE_M5_ADAPTIVE_GLOBAL_CONTROLLER` | `Advisory` | `None` | `PASS` | **NOT VERIFIED** |

---
## 2. M0 — Historical V4.0 Baseline Re-Evaluation (Canonical Energy-Weighted Metric)

- **Committed V4.0 JSON SHA-256:** `08d97a200136094c...` (untouched)
- **V4.0 Reported Verdict:** `CONDITIONAL GO (Proceed to KiCad V4.0 Hardware w/ Tight Door Seal + 4-to-6 Bar Architecture)` (despite `P0_ANC_Out_To_In = NO-GO`)
- **V4.1 Corrected Verdict on V4.0:** **`NO-GO`**

| Source (4 Bars, V4.0 FxLMS) | Error Mic ΔL (dB) | Global Energy ΔL 80–250 Hz (dB) | Legacy Point Mean (dB) | Median (dB) | P05 (dB) | Worst-5% Amp (dB) | Cov ≥3 dB |
|---|---|---|---|---|---|---|---|
| **Traffic** | `+1.97` | `+1.23` | `+0.94` | `+1.09` | `-2.36` | `2.36` | `11.7%` |
| **Karaoke** | `+0.81` | `-3.46` | `-3.97` | `-3.97` | `-7.63` | `7.63` | `0.0%` |
| **Construction** | `+0.43` | `-0.20` | `-0.75` | `-0.51` | `-3.83` | `3.83` | `0.3%` |
| **Rain** | `+0.08` | `-0.21` | `-0.30` | `-0.25` | `-1.57` | `1.57` | `0.0%` |

---
## 3. M1 — Acoustic Physics Engine V2 & Speaker Digital Twin V2

- **ISM Direct-Path Delay Check (`R03`, Bar 1 → Center, `d = 1.9105 m`):** expected `5.57 ms`, measured `5.5625 ms` (error `-0.358` samples, padding `8` samples).
- **Level 1 Modal vs Level 2 ISM Cross-Validation (`50–250 Hz`, `order=15`):** log-magnitude Pearson $r = 0.9288$, median peak error `1.465 Hz`.

### RIR Truncation Audit (`R03`, Bar 1 → Center, `RT60 = 0.52 s`)

| FIR Length (taps) | Duration (ms) | Energy Lost (%) | Modal NMSE (dB) | Modal Phase Mean Error (deg) |
|---|---|---|---|---|
| `640` | `13.33` | `81.084%` | `-0.41` | `67.28°` |
| `1024` | `21.33` | `64.109%` | `-0.942` | `54.64°` |
| `2048` | `42.67` | `33.491%` | `-5.77` | `22.77°` |
| `4096` | `85.33` | `5.162%` | `-12.155` | `14.59°` |
| `8192` | `170.67` | `0.01%` | `-34.065` | `1.22°` |
| `16384` | `341.33` | `0.0%` | `-267.953` | `0.0°` |

### Speaker Digital Twin V2 — Rev 1.3 (`1.10 L`) Comparison Across Drivers

| Driver | Provenance Confidence | $F_c$ (Hz) | $Q_{tc}$ | Max SPL@1m (80 Hz) | Max SPL@1m (100 Hz) | 80 Hz Limit Regime | Group Delay 100 Hz (ms) |
|---|---|---|---|---|---|---|---|
| `v40_reference` | `assumed_synthetic` | `89.81` | `0.738` | `84.45 dB` | `88.31 dB` | `excursion_xmax` | `2.37` |
| `dayton_nd91_4` | `published_unverified_local_pdf` | `95.59` | `0.631` | `88.28 dB` | `92.14 dB` | `excursion_xmax` | `2.051` |
| `tang_band_w3_1876s` | `published_unverified_local_pdf` | `77.25` | `0.536` | `86.54 dB` | `88.46 dB` | `rail_vmax` | `1.839` |

---
## 4. M2 — Tier-A Global Oracle & 4-Topology Benchmark (`80–250 Hz`)

Primary constrained driver: **`dayton_nd91_4`** (`Vb = 1.1 L`, indoor reference `75.0 dB SPL`, `R01–R06` Dev vs `R07–R10` Held-Out, strictly evaluated on `330`-point 3-height validation grid).

### 4.1 Per-Bar Scaled Power Regime (`30 W/bar` limit)

| Topology | Bars | Dev Uncon ΔL (dB) | Dev Con ΔL (dB) | Dev Cov ≥3 dB | Dev Tail-5% Amp | **Held-Out Con ΔL (dB)** | **Held-Out Cov ≥3 dB** | **Held-Out Cov ≥6 dB** | **Held-Out Tail-5% Amp** |
|---|---|---|---|---|---|---|---|---|---|
| `distributed_wall` | `2` | `+3.78` | `+3.78` | `63.7%` | `0.00` | **`+3.56`** | **`62.9%`** | **`8.5%`** | **`0.00`** |
| `distributed_wall` | `4` | `+4.83` | `+4.83` | `82.1%` | `0.00` | **`+4.07`** | **`74.1%`** | **`13.7%`** | **`0.00`** |
| `distributed_wall` | `6` | `+6.43` | `+6.43` | `94.1%` | `0.00` | **`+4.90`** | **`87.2%`** | **`28.0%`** | **`0.00`** |
| `distributed_wall` | `8` | `+7.19` | `+7.19` | `97.7%` | `0.00` | **`+5.05`** | **`88.5%`** | **`30.4%`** | **`0.00`** |
| `boundary_array` | `2` | `+5.77` | `+5.77` | `88.0%` | `0.00` | **`+3.79`** | **`63.9%`** | **`13.9%`** | **`0.01`** |
| `boundary_array` | `4` | `+6.98` | `+6.98` | `93.3%` | `0.00` | **`+4.89`** | **`75.5%`** | **`32.8%`** | **`0.00`** |
| `boundary_array` | `6` | `+11.05` | `+11.05` | `100.0%` | `0.00` | **`+7.93`** | **`98.2%`** | **`78.0%`** | **`0.00`** |
| `boundary_array` | `8` | `+11.92` | `+11.92` | `100.0%` | `0.00` | **`+8.32`** | **`99.2%`** | **`81.4%`** | **`0.00`** |
| `hybrid` | `2` | `+3.99` | `+3.99` | `70.5%` | `0.00` | **`+3.87`** | **`71.2%`** | **`9.5%`** | **`0.00`** |
| `hybrid` | `4` | `+6.19` | `+6.19` | `93.3%` | `0.00` | **`+4.91`** | **`84.3%`** | **`27.2%`** | **`0.00`** |
| `hybrid` | `6` | `+6.38` | `+6.38` | `95.9%` | `0.00` | **`+5.56`** | **`93.9%`** | **`39.3%`** | **`0.00`** |
| `hybrid` | `8` | `+8.54` | `+8.54` | `99.1%` | `0.00` | **`+5.78`** | **`89.5%`** | **`45.1%`** | **`0.00`** |
| `corner_oriented` | `2` | `+2.02` | `+2.02` | `25.1%` | `0.56` | **`+1.53`** | **`4.5%`** | **`0.0%`** | **`0.33`** |
| `corner_oriented` | `4` | `+3.17` | `+3.17` | `53.7%` | `0.10` | **`+2.47`** | **`30.9%`** | **`0.0%`** | **`0.07`** |
| `corner_oriented` | `6` | `+3.59` | `+3.59` | `61.1%` | `0.02` | **`+2.96`** | **`44.4%`** | **`0.5%`** | **`0.00`** |
| `corner_oriented` | `8` | `+3.95` | `+3.95` | `65.0%` | `0.01` | **`+3.41`** | **`59.2%`** | **`8.0%`** | **`0.00`** |

### 4.2 Equal Total Power Regime (`30 W` shared across all bars)

| Topology | Bars | Dev Con ΔL (dB) | Dev Cov ≥3 dB | Dev Mean Power (W) | **Held-Out Con ΔL (dB)** | **Held-Out Cov ≥3 dB** | **Held-Out Tail-5% Amp** |
|---|---|---|---|---|---|---|---|
| `distributed_wall` | `2` | `+3.78` | `63.7%` | `0.05` | **`+3.56`** | **`62.9%`** | **`0.00`** |
| `distributed_wall` | `4` | `+4.83` | `82.1%` | `0.06` | **`+4.07`** | **`74.1%`** | **`0.00`** |
| `distributed_wall` | `6` | `+6.43` | `94.1%` | `0.09` | **`+4.90`** | **`87.2%`** | **`0.00`** |
| `distributed_wall` | `8` | `+7.19` | `97.7%` | `0.10` | **`+5.05`** | **`88.5%`** | **`0.00`** |
| `boundary_array` | `2` | `+5.77` | `88.0%` | `0.10` | **`+3.79`** | **`63.9%`** | **`0.01`** |
| `boundary_array` | `4` | `+6.98` | `93.3%` | `0.12` | **`+4.89`** | **`75.5%`** | **`0.00`** |
| `boundary_array` | `6` | `+11.05` | `100.0%` | `0.13` | **`+7.93`** | **`98.2%`** | **`0.00`** |
| `boundary_array` | `8` | `+11.92` | `100.0%` | `0.14` | **`+8.32`** | **`99.2%`** | **`0.00`** |
| `hybrid` | `2` | `+3.99` | `70.5%` | `0.06` | **`+3.87`** | **`71.2%`** | **`0.00`** |
| `hybrid` | `4` | `+6.19` | `93.3%` | `0.09` | **`+4.91`** | **`84.3%`** | **`0.00`** |
| `hybrid` | `6` | `+6.38` | `95.9%` | `0.08` | **`+5.56`** | **`93.9%`** | **`0.00`** |
| `hybrid` | `8` | `+8.54` | `99.1%` | `0.12` | **`+5.78`** | **`89.5%`** | **`0.00`** |
| `corner_oriented` | `2` | `+2.02` | `25.1%` | `0.04` | **`+1.53`** | **`4.5%`** | **`0.33`** |
| `corner_oriented` | `4` | `+3.17` | `53.7%` | `0.05` | **`+2.47`** | **`30.9%`** | **`0.07`** |
| `corner_oriented` | `6` | `+3.59` | `61.1%` | `0.06` | **`+2.96`** | **`44.4%`** | **`0.00`** |
| `corner_oriented` | `8` | `+3.95` | `65.0%` | `0.06` | **`+3.41`** | **`59.2%`** | **`0.00`** |

### 4.3 Driver Sensitivity Sweep on `R03` (`1.10 L` Rev 1.3 Enclosure)

| Driver | `distributed_wall` 4B ΔL | `hybrid` 4B ΔL | `corner_oriented` 4B ΔL | `corner_oriented` 8B ΔL | Max Xmax Util (4B corner) |
|---|---|---|---|---|---|
| `dayton_nd91_4` | `+5.34 dB` | `+6.84 dB` | `+4.28 dB` | `+5.36 dB` | `7.7%` (none) |
| `tang_band_w3_1876s` | `+5.34 dB` | `+6.84 dB` | `+4.28 dB` | `+5.36 dB` | `7.1%` (none) |
| `v40_reference` | `+5.34 dB` | `+6.84 dB` | `+4.28 dB` | `+5.36 dB` | `12.0%` (none) |

### 4.4 Diagnostic: Single-Point Pinhole vs Realistic 9-Pt Distributed Door/Window Aperture (`R03`, 4 Bars)

> Why Phase A uses a **9-point distributed aperture (`1.1 m × 1.8 m`, 25° oblique incidence)** for primary gating: a single point monopole at `(0.08, 0.50*Ly, 0.50*Lz)` sits only `12 cm` (`λ/28` @ 100 Hz) from `distributed_wall` Bar 1, producing an unrealistic colocated-dipole artifact (`+24 dB`). The distributed aperture eliminates this artifact.

| Topology (4 Bars on R03) | Min Bar-to-Aperture-Center Dist (m) | Single-Point Pinhole ΔL (dB) | **Realistic 9-Pt Distributed Aperture ΔL (dB)** |
|---|---|---|---|
| `distributed_wall` | `0.120` | `+24.03` | **`+5.34`** |
| `boundary_array` | `0.998` | `+2.74` | **`+7.20`** |
| `hybrid` | `0.539` | `+4.18` | **`+6.84`** |
| `corner_oriented` | `1.728` | `+2.43` | **`+4.28`** |

### 4.5 Spatial Heat-Maps & Pareto Visuals

- [Topology & Pareto Comparison](spatial_maps/v41_topology_pareto_comparison.png)
- [v41_oracle_R03_distributed_wall_4bars_val.png](spatial_maps/v41_oracle_R03_distributed_wall_4bars_val.png)
- [v41_oracle_R03_distributed_wall_8bars_val.png](spatial_maps/v41_oracle_R03_distributed_wall_8bars_val.png)
- [v41_oracle_R03_boundary_array_4bars_val.png](spatial_maps/v41_oracle_R03_boundary_array_4bars_val.png)
- [v41_oracle_R03_boundary_array_8bars_val.png](spatial_maps/v41_oracle_R03_boundary_array_8bars_val.png)
- [v41_oracle_R03_hybrid_4bars_val.png](spatial_maps/v41_oracle_R03_hybrid_4bars_val.png)
- [v41_oracle_R03_hybrid_8bars_val.png](spatial_maps/v41_oracle_R03_hybrid_8bars_val.png)
- [v41_oracle_R03_corner_oriented_4bars_val.png](spatial_maps/v41_oracle_R03_corner_oriented_4bars_val.png)
- [v41_oracle_R03_corner_oriented_8bars_val.png](spatial_maps/v41_oracle_R03_corner_oriented_8bars_val.png)
