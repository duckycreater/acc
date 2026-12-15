# AAS-Bar Track A — M6 Engineering Validation Final Report

- **Explicit M7 Decision:** **`NO-GO`**
- **Rationale:** Critical safety, SI actuator bound, split isolation, or embedded feasibility requirement failed.
- **Mandatory Gates Passed:** `4 / 6`
- **Stretch Objectives Passed (Tracked Separately):** `1 / 7`
- **Selected Controller Candidate:** `A6_m62_extended_fir_robust` (Architecture preserved: 6-bar `boundary_frame_asym`, `dayton_nd91_4`, `M3_multisine_bayesian_rir`)
- **Hardware Readiness / PCB Claim:** **NONE** (simulation & software engineering validation only; no chipset locked).

## 1. Mandatory Gate Matrix (Zero Lowered Thresholds)

| Gate ID | Status | Measured Evidence | Threshold |
|---|:---:|---|---|
| `M64_M1_M60_SAFETY_AND_INTEGRITY_13_GATES` | **PASS** | 13/13 | 13/13 PASS |
| `M64_M2_M60_G6_U01_U04_TRAFFIC_COV6_GE_20PCT` | **PASS** | D.1_baseline=17.00%, M6.2(A6_m62_extended_fir_robust)=30.5% | >= 20.0% across all evaluated suites |
| `M64_M3_M60_G8_WORST_P05_AMP_LE_1DB` | **PASS** | D.1_baseline=2.346 dB, M6.2(A6_m62_extended_fir_robust)=0.792 dB | <= 1.0 dB across all episodes |
| `M64_M4_M61_100PLUS_ROOMS_ALL_8_CLASSES_SI_100PCT` | **FAIL** | rooms=108, classes=8/8, SI=99.07% | >=100 rooms, 8/8 classes, 100% SI & finite |
| `M64_M5_M61_MC_ROBUSTNESS_P05_AND_ATTEN_TAIL` | **FAIL** | p05<=1dB=93.06%, MC_traffic_mean=1.3803 dB | MC p05<=1dB >= 95% AND MC traffic mean >= 3.0 dB |
| `M64_M6_M63_EMBEDDED_FEASIBILITY_AND_DEADLINE_RECOVERY` | **PASS** | feasible_mcus=1/5, fp32_si=True, deadline_ok=True | >=1 comfortable MCU/DSP family (unlocked), 100% SI under FP32 & deadline misses |

## 2. Stretch Objectives (Reported Separately from Mandatory Gates)

| Stretch Objective | Status | Measured Evidence | Target |
|---|:---:|---|---|
| `STRETCH_WORST_ROOM_SPE_LE_MINUS20DB` | `FAIL` | M6.0_worst=-20.648 dB, M6.1_MC_worst=-12.438 dB (median=-19.5115 dB) | <= -20.0 dB |
| `STRETCH_MEAN_TRAFFIC_ATTEN_GE_6DB` | `FAIL` | M6.2(A6_m62_extended_fir_robust)=5.276 dB, M6.1_MC=1.3803 dB | >= 6.0 dB |
| `STRETCH_TRAFFIC_COV3_GE_95PCT` | `FAIL` | M6.2(A6_m62_extended_fir_robust)=94.82%, M6.1_MC=15.5031% | >= 95.0% |
| `STRETCH_TRAFFIC_COV6_GE_50PCT` | `FAIL` | M6.2(A6_m62_extended_fir_robust)=33.61%, M6.1_MC=0.3053% | >= 50.0% |
| `STRETCH_COMMISSIONING_LE_4MIN` | `PASS` | M6.1_MC_max=3.29 min | <= 4.0 min |
| `STRETCH_NO_SPATIAL_AMPLIFICATION_P05_LE_0DB` | `FAIL` | M6.2(A6_m62_extended_fir_robust)_worst=0.792 dB, M6.1_MC_max=3.228 dB | <= 0.0 dB |
| `STRETCH_ZERO_ACTUATOR_VIOLATIONS` | `FAIL` | M6.0=109/109, M6.1=99.07%, M6.2=True, M6.3=True | 0 violations across [0, N) |

## 3. Evidence Summary Across M6.0 – M6.3

- **M6.0 (Gate Restoration):** `13/15` mandatory gates passed on frozen D.1 (`109/109` full-episode SI `[0, N)` pass, `0` sealed accesses); exposed 2 honest frozen-D.1 failures (`M60_G6` `U01–U04 cov6=17.0%`, `M60_G8` `W05 hvac P05=2.346 dB`).
- **M6.1 (Monte Carlo Robustness):** `108` independent rooms × `216` episodes across `8/8` noise classes and all 11 perturbation axes. Traffic mean `1.3803 dB` (`95% CI [1.2738, 1.4917]`), full-episode SI pass `99.07%`, P05<=1 dB `93.06%`.
- **M6.2 (Robust Controller Ablations):** Paired ablations across 6 variants; `A6_m62_extended_fir_robust` achieved traffic mean `5.276 dB` (`+0.232 dB` vs D.1), `U01–U04 cov6=30.5%`, `W05 hvac P05=0.792 dB`, worst P05 across all episodes `0.792 dB` with `100%` SI bounds.
- **M6.3 (Embedded Feasibility):** Partitioned convolution FP32 requires `319.731 MMACS/s` and `1020.88 KB` SRAM (`0.55 ms` electronic I/O budget @ `K_io=1`, `4 kHz`); multiple MCU/DSP families show comfortable projected headroom (no chipset locked; `HARDWARE_MCU_TIMING = NOT VERIFIED`).

## 4. NOT VERIFIED Boundaries

- `PRO3_ACTIVE_ONLY_BENCHMARK`: `NOT VERIFIED`
- `HARDWARE_MCU_TIMING`: `NOT VERIFIED` (cycle-model datasheet projections only)
- `REAL_RECORDING_GENERALIZATION`: `NOT VERIFIED`
- `THERMAL_TRANSIENT_MODEL`: `NOT VERIFIED`
