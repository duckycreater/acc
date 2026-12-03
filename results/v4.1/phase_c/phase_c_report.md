# AAS-Bar Acoustic Research V4.1 — Phase C Report (M4.5 Nyquist Feedback Stabilizer & M5 Adaptive Global MIMO)

**Phase B Base:** `2479f38` (`research/acoustic-v41`)  
**Generated (UTC):** `2026-12-03T15:15:58.023758+00:00`  
**Phase C Verdict:** **`GO FOR M6/M7 ROBUSTNESS & FIVE-MODES RESEARCH (NOT PCB)`**  
**Separate 4-Bar Adaptive Gate (`C5`):** **`PASS`**  
**PCB / Hardware Sign-Off:** **`NO-GO (Requires M6 Monte Carlo, M7 Five Modes & M8 Bench Validation)`**

## 1. Phase C Acceptance Gates (`C0–C5`)

| Gate ID | Scope | Measured | Threshold | Status |
|---|---|---|---|---|
| `C0_FXLMS_GRADIENT_FINITE_DIFF` | `Mandatory` | `PASS` | `PASS` | **PASS** |
| `C1_M45_6B_MIMO_GAIN_MARGIN` | `Mandatory` | `8.19` | `>= 6.0 dB` | **PASS** |
| `C1_M45_6B_EXTERIOR_GLOBAL_DL` | `Mandatory` | `6.086` | `>= 3.0 dB` | **PASS** |
| `C1_M45_6B_HIGH_FB_15PCT_NO_HOWLING` | `Mandatory` | `3.598` | `>= 0.0 dB` | **PASS** |
| `C2_RMT_VIRTUAL_SENSING_NMSE` | `Mandatory` | `-21.3985` | `<= -6.0 dB` | **PASS** |
| `C2_ONLINE_SPE_PHYSICAL_SNR_MISALIGN` | `Mandatory` | `-17.257` | `<= -15.0 dB` | **PASS** |
| `C3_M5_ADAPTIVE_6B_FINALTEST_GLOBAL_DL` | `Mandatory` | `4.837` | `>= 3.0 dB` | **PASS** |
| `C3_M5_ADAPTIVE_6B_FINALTEST_COV3` | `Mandatory` | `86.75` | `>= 60.0 %` | **PASS** |
| `C3_M5_ADAPTIVE_6B_FINALTEST_COV6` | `Mandatory` | `28.33` | `>= 20.0 %` | **PASS** |
| `C3_M5_ADAPTIVE_6B_FINALTEST_P05_AMP` | `Mandatory` | `0.0` | `<= 1.0 dB` | **PASS** |
| `C5_SEPARATE_4BAR_ADAPTIVE_GLOBAL_DL` | `Advisory` | `3.411` | `>= 3.0 dB` | **PASS** |
| `FUTURE_M6_FULL_ROBUSTNESS_MONTECARLO` | `Advisory` | `None` | `PASS` | **NOT VERIFIED** |
| `FUTURE_M7_FIVE_MODES_INTEGRATION` | `Advisory` | `None` | `PASS` | **NOT VERIFIED** |
| `FUTURE_M8_HARDWARE_WORKLOAD_BENCH` | `Advisory` | `None` | `PASS` | **NOT VERIFIED** |

---
## 2. M4.5 — MIMO Nyquist Feedback Stabilization (Unlocking 6B/8B/Hybrid)

| Config (Unseen `FINAL_TEST T01–T04`) | Tier-A ISM | Interior 5% FB Stabilized ΔL (Min MIMO GM) | **Exterior 18 dB Glass + 5% FBN ΔL (Min MIMO GM)** | Exterior Cov ≥3 dB | Exterior P05 Amp | R03 Stress: Interior 15% FB + SNR 30 dB |
|---|---|---|---|---|---|---|
| `boundary_array_4bars` | `+6.52 dB` | `+4.04 dB` (`8.0 dB`) | **`+4.38 dB`** (`13.9 dB`) | `75.8%` | `0.00 dB` | `+3.04 dB` (GM `9.4 dB`) |
| `hybrid_4bars` | `+5.89 dB` | `+3.59 dB` (`8.1 dB`) | **`+4.18 dB`** (`9.2 dB`) | `79.5%` | `0.00 dB` | `+2.67 dB` (GM `10.6 dB`) |
| `boundary_array_6bars` | `+9.74 dB` | `+5.37 dB` (`8.2 dB`) | **`+6.09 dB`** (`16.2 dB`) | `96.0%` | `0.00 dB` | `+3.60 dB` (GM `9.4 dB`) |
| `boundary_array_8bars` | `+9.23 dB` | `+5.57 dB` (`8.1 dB`) | **`+6.17 dB`** (`13.8 dB`) | `95.6%` | `0.00 dB` | `+3.68 dB` (GM `10.3 dB`) |
| `boundary_frame_asym_6bars` | `+12.68 dB` | `+5.78 dB` (`8.8 dB`) | **`+6.95 dB`** (`10.6 dB`) | `97.6%` | `0.00 dB` | `+4.99 dB` (GM `8.8 dB`) |

---
## 3. M5 — Virtual Sensing (RMT) & Physical-SNR Online SPE

- **RMT Virtual Sensing (`8` real physical wall mics → `24` virtual living-zone sensors):** Mean held-out NMSE on unseen `FINAL_TEST (T01–T04)` = **`-21.40 dB`**.
- **Physical-SNR Online SPE (`15 dB` SNR measured AT mic output, `160 ms` full RIR, `R03 6B`):** RIR misalignment = **`-16.22 dB`**, modal frequency misalignment = **`-17.26 dB`**.
- **Mid-Run Drift Recovery (`+2 dB` + `250 µs` shift on even bars):** Pre-reacq `-2.49 dB` → Post-reacq **`-16.81 dB`** (`recovered=True`).


---
## 4. M5 — Tier-A vs Tier-B vs Tier-C Controller Benchmark (`FINAL_TEST T01–T04`, Traffic)

| Config | Tier-A ISM | Tier-B M4.5 | **Tier-C Global FxNLMS (RMT)** | **Tier-C PBFDAF (RMT)** | Gap A→B | Gap B→C (TD) | TD MAC/s | PBFDAF MAC/s (Speedup) |
|---|---|---|---|---|---|---|---|---|
| `boundary_array_4bars` | `+6.43 dB` | `+4.38 dB` | **`+1.36 dB`** (Cov3 `1%`) | **`+3.41 dB`** (Cov3 `63%`) | `+2.06` | `+3.02` | `542.7M` | `90.3M` (`6.0x`) |
| `hybrid_4bars` | `+5.73 dB` | `+4.18 dB` | **`+1.65 dB`** (Cov3 `4%`) | **`+3.38 dB`** (Cov3 `65%`) | `+1.55` | `+2.53` | `542.7M` | `90.3M` (`6.0x`) |
| `boundary_array_6bars` | `+9.61 dB` | `+6.09 dB` | **`+1.67 dB`** (Cov3 `3%`) | **`+4.84 dB`** (Cov3 `87%`) | `+3.52` | `+4.41` | `814.1M` | `153.2M` (`5.3x`) |
| `boundary_frame_asym_6bars` | `+12.59 dB` | `+6.95 dB` | **`+1.76 dB`** (Cov3 `2%`) | **`+5.41 dB`** (Cov3 `92%`) | `+5.64` | `+5.19` | `814.1M` | `153.2M` (`5.3x`) |

### 4.1 Multi-Source Tier-C Benchmark (`T01` Unseen Final-Test Room, `6B Boundary`)

| Source | Tier-A ISM | Tier-B M4.5 | Tier-C Global FxNLMS | Tier-C PBFDAF | Fail-Safe |
|---|---|---|---|---|---|
| **Traffic** | `+10.47 dB` | `+6.61 dB` | `+2.00 dB` | `+5.42 dB` | `none` |
| **Karaoke** | `+12.23 dB` | `+8.09 dB` | `+2.34 dB` | `+5.89 dB` | `none` |
| **Construction** | `+12.04 dB` | `+8.16 dB` | `+3.23 dB` | `+6.42 dB` | `none` |
| **Rain** | `+8.24 dB` | `+5.98 dB` | `+1.29 dB` | `+0.00 dB` | `none` |

### 4.2 Visual Evidence

- [M4.5 MIMO Nyquist Feedback Stabilization](spatial_maps/v41_m45_feedback_stability.png)
- [M5 Tier A vs B vs C & Adaptive Convergence](spatial_maps/v41_m5_tier_abc_convergence.png)
