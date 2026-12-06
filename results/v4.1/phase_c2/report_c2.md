# AAS-Bar Acoustic Research V4.1 — Phase C.2 Dual-Track Report

**Code Commit:** `85802489d6606269677bbc2a33481e17b454f8a5` (`research/acoustic-v41-c2`, `git_dirty=False`)  
**Frozen Phase C.1 Baseline:** `32e1a8923e445f4bad74c9dece08b3b13de03271` (code `203ab0f2ef`)  
**Track A Verdict (Realizability Closure):** **`NO-GO FOR M6 ON TRACK A (MANDATORY GATE FAILED — SEE GATE LEDGER)`**  
**Track B Verdict (Hybrid Multiband Research):** **`HOLD COMPLEX MULTIBAND ADAPTIVE (SCREENING GATE NOT MET — REVIEW ORACLE/CAUSAL PARETO)`**  
**PCB / Hardware / Commercial Sign-Off:** **`NO-GO (Software-only; M6–M8 pending)`**

## 1. Dual-Track Acceptance Gate Ledger (`A0–A5` Mandatory/Stretch + `B0–B3` Screening)

| Gate ID | Scope | Measured | Threshold | Status |
|---|---|---|---|---|
| `A0_INTEGRITY_REPLAY_AND_CLEAN_COMMIT` | `Track A Mandatory` | `PASS` | `PASS` | **PASS** |
| `A1_SEQUENTIAL_RMT_NMSE` | `Track A Mandatory` | `-19.331` | `<= -6.0 dB` | **PASS** |
| `A1_WORST_ROOM_PHYSICAL_SPE` | `Track A Mandatory` | `-15.178` | `<= -15.0 dB` | **PASS** |
| `A2_6B_TRAFFIC_GLOBAL_DL` | `Track A Mandatory` | `3.412` | `>= 3.0 dB` | **PASS** |
| `A2_6B_TRAFFIC_COV3` | `Track A Mandatory` | `65.0` | `>= 60.0 %` | **PASS** |
| `A2_6B_TRAFFIC_COV6` | `Track A Mandatory` | `8.25` | `>= 20.0 %` | **FAIL** |
| `A2_6B_RAIN_MEAN_DL` | `Track A Mandatory` | `3.462` | `>= 3.0 dB` | **PASS** |
| `A3_ROBUSTNESS_WATCHDOG_AND_STABILITY` | `Track A Mandatory` | `PASS` | `PASS` | **PASS** |
| `A3_WORST_P05_AMPLIFICATION` | `Track A Mandatory` | `1.892` | `<= 1.0 dB` | **FAIL** |
| `A4_ACTUATOR_SI_BOUNDS_ALL_CONFIGS_AND_U04_CLOSURE` | `Track A Mandatory` | `PASS` | `PASS` | **PASS** |
| `A5_REALTIME_SCHEDULER_AND_PRECISION_PROFILE` | `Track A Mandatory` | `PASS` | `PASS` | **PASS** |
| `A2_STRETCH_6B_TRAFFIC_GLOBAL_DL` | `Advisory / Stretch` | `3.412` | `>= 4.0 dB` | **FAIL** |
| `A2_SEPARATE_4B_ENTRY_SKU_DL` | `Advisory / Stretch` | `3.096` | `>= 3.0 dB` | **PASS** |
| `B0_PHYSICS_AND_ABC_CONSISTENCY` | `Track B Screening` | `PASS` | `PASS` | **PASS** |
| `B1_ORACLE_MULTIBAND_AND_PARETO_COMPLETE` | `Track B Screening` | `PASS` | `PASS` | **PASS** |
| `B2_CAUSAL_16CH_HYBRID_MODAL_80_250` | `Track B Screening` | `0.857` | `>= 6.0 dB` | **FAIL** |
| `B2_CAUSAL_16CH_HYBRID_MIDLOW_250_500` | `Track B Screening` | `0.188` | `>= 3.0 dB` | **FAIL** |
| `C2_REAL_RECORDING_GENERALIZATION` | `Advisory / Stretch` | `None` | `PASS` | **NOT VERIFIED** |
| `C2_THERMAL_TRANSIENT_MODEL` | `Advisory / Stretch` | `None` | `PASS` | **NOT VERIFIED** |
| `FUTURE_M6_MONTECARLO_100_ROOMS` | `Advisory / Stretch` | `None` | `PASS` | **NOT VERIFIED** |
| `FUTURE_M7_FIVE_MODES_INTEGRATION` | `Advisory / Stretch` | `None` | `PASS` | **NOT VERIFIED** |
| `FUTURE_M8_MCU_BENCH_VALIDATION` | `Advisory / Stretch` | `None` | `PASS` | **NOT VERIFIED** |

## 2. Track A Closure — C2.0 Replay, C2.1 Actuator QP (`U04 4B` Fix), C2.3 Commissioning & C2.4 Precision

- **C2.0 Two-Process Determinism Replay (`PYTHONHASHSEED=101` vs `909`):** `bit_exact_match = True` (`diff_dl = 0.0`, `diff_u = 0.0`).
- **C2.1 `U04 4B Boundary` Regression Closure (`103.84% Xmax` in C.1):**

| Constraint Mode (`U04 4B Traffic`) | Global ΔL | V_pk (V) | Rail % | X_pk (mm) | **Xmax %** | P_act (W) | Projected % | SI Bounds |
|---|---|---|---|---|---|---|---|---|
| `voltage_only` | `+2.26 dB` | `14.95` | `96.4%` | `7.64` | **`149.8%`** | `1.44` | `0.01%` | **False** |
| `band_gain_scheduling` | `+1.79 dB` | `9.10` | `58.7%` | `3.93` | **`77.1%`** | `0.40` | `99.31%` | **True** |
| `state_space_excursion_qp` | `+1.84 dB` | `14.53` | `93.7%` | `4.59` | **`90.0%`** | `1.41` | `99.21%` | **True** |

### 2.1 C2.3 Sequential Single-Roving-Mic Commissioning Tradeoff (`R03 DEV`, Honest Total Time)

| Cal Points | **Total Whole-Room Time** | Wall Monitor SPE | Seq. Roving SPE | Seq. RMT NMSE | Downstream Global ΔL | Cov ≥3 dB | Cov ≥6 dB |
|---|---|---|---|---|---|---|---|
| `6` | **`54.5 s (0.91 min)`** | `-17.94 dB` | `-17.16 dB` | `-24.99 dB` | **`+2.96 dB`** | `52.7%` | `2.3%` |
| `12` | **`105.5 s (1.76 min)`** | `-18.41 dB` | `-16.48 dB` | `-24.16 dB` | **`+5.28 dB`** | `88.0%` | `39.0%` |
| `24` | **`207.5 s (3.46 min)`** | `-18.39 dB` | `-16.27 dB` | `-23.63 dB` | **`+5.77 dB`** | `94.3%` | `47.0%` |

### 2.2 C2.4 Precision, Compact RAM & Async Deadline-Miss Profile (`R03 DEV`)

| Profile | Dtype | Control Pts | Streaming RAM | Global ΔL | Cov ≥6 dB | Max R0 Cond | FG p99 (host) | BG p99 (host) |
|---|---|---|---|---|---|---|---|---|
| `float64_24pt_standard` | `float64` | `24` | **`3943.8 KB`** | `+5.77 dB` | `47.0%` | `303.6` | `296.5 µs` | `10.46 ms` |
| `float32_24pt_compact` | `float32` | `24` | **`1119.7 KB`** | `+5.77 dB` | `47.0%` | `303.6` | `306.8 µs` | `10.50 ms` |
| `float32_12pt_compact` | `float32` | `12` | **`657.8 KB`** | `+5.37 dB` | `40.7%` | `274.7` | `302.4 µs` | `7.20 ms` |
- **Tight Deadline Stress (`7.53 ms` BG deadline + `25 µs` jitter):** `51` misses logged & `384` updates committed atomically (`foreground_blocked=False`, `ΔL = +5.75 dB`, `0` watchdog trips).
- **Full-Band `[0, fs/2]` Stability Stress (`+3 dB` FB drift + `0.5 s` ref dropout):** Min full-band MIMO GM = `11.68 dB`, watchdog trips = `1`, finite = `True`, SI bounds = `True`.

## 3. Track A Final Unseen Benchmark (`FINAL_TEST_C2: V01–V04`, Frozen DEV/VAL Controller)

> **Audio Provenance Note (`BUG-029`):** Unseen `V01–V04` clips are phase-randomized `synthetic_surrogate` realizations + procedural `hvac/speech/mixture/transient`; `real_recording_generalization` remains explicitly `NOT VERIFIED`.

| Room | Topology | Source | **Global ΔL** | Cov ≥3 dB | Cov ≥6 dB | Signed P05 | CVaR-5% | Seating / Desk / Walk | Hotspot >1 dB | Xmax % | SI OK |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `V01` | `boundary_array_6B` | `traffic` | **`+5.29 dB`** | `96.0%` | `31.7%` | `+3.16` | `+2.23` | `+6.2/+5.6/+5.5` | `0.0%` | `65.1%` | **True** |
| `V01` | `boundary_array_6B` | `rain` | **`+3.88 dB`** | `79.3%` | `5.0%` | `+2.08` | `+1.00` | `+4.7/+3.9/+3.9` | `0.0%` | `63.1%` | **True** |
| `V01` | `boundary_frame_asym_6B` | `traffic` | **`+0.16 dB`** | `0.0%` | `0.0%` | `-1.89` | `-2.40` | `+0.5/+0.6/-0.2` | `14.3%` | `90.0%` | **True** |
| `V01` | `boundary_frame_asym_6B` | `karaoke` | **`+6.02 dB`** | `93.0%` | `53.3%` | `+2.69` | `+1.48` | `+6.5/+6.6/+6.2` | `0.0%` | `43.4%` | **True** |
| `V01` | `boundary_frame_asym_6B` | `construction` | **`+5.43 dB`** | `92.0%` | `36.3%` | `+2.29` | `+1.55` | `+5.7/+5.9/+5.6` | `0.0%` | `90.0%` | **True** |
| `V01` | `boundary_frame_asym_6B` | `rain` | **`+3.48 dB`** | `64.7%` | `0.3%` | `+1.24` | `+0.45` | `+3.9/+3.8/+3.1` | `0.0%` | `90.0%` | **True** |
| `V01` | `boundary_frame_asym_6B` | `hvac` | **`+9.04 dB`** | `99.7%` | `88.3%` | `+4.41` | `+3.73` | `+8.4/+8.7/+9.5` | `0.0%` | `27.9%` | **True** |
| `V01` | `boundary_frame_asym_6B` | `speech` | **`+4.94 dB`** | `90.7%` | `23.0%` | `+2.39` | `+1.28` | `+5.4/+5.2/+4.1` | `0.0%` | `10.6%` | **True** |
| `V01` | `boundary_frame_asym_6B` | `mixture_traffic_speech` | **`+4.86 dB`** | `88.7%` | `18.3%` | `+2.59` | `+1.67` | `+5.2/+5.2/+4.5` | `0.0%` | `57.9%` | **True** |
| `V01` | `boundary_frame_asym_6B` | `transient_impact` | **`+6.11 dB`** | `96.3%` | `52.0%` | `+3.27` | `+2.62` | `+6.5/+6.5/+5.8` | `0.0%` | `78.4%` | **True** |
| `V01` | `boundary_array_4B` | `traffic` | **`+3.88 dB`** | `76.7%` | `6.0%` | `+1.46` | `+0.25` | `+4.9/+4.0/+4.0` | `0.7%` | `82.9%` | **True** |
| `V01` | `hybrid_4B` | `traffic` | **`+3.61 dB`** | `70.7%` | `2.7%` | `+0.29` | `-0.90` | `+4.1/+4.1/+3.1` | `1.7%` | `90.0%` | **True** |
| `V02` | `boundary_array_6B` | `traffic` | **`+4.12 dB`** | `86.7%` | `4.3%` | `+2.42` | `+1.55` | `+4.5/+4.2/+4.7` | `0.0%` | `60.7%` | **True** |
| `V02` | `boundary_array_6B` | `rain` | **`+2.80 dB`** | `48.3%` | `0.0%` | `+1.24` | `+0.80` | `+3.2/+2.7/+3.3` | `0.0%` | `43.7%` | **True** |
| `V02` | `boundary_frame_asym_6B` | `traffic` | **`+4.53 dB`** | `86.0%` | `11.7%` | `+2.46` | `+2.05` | `+4.4/+4.6/+4.8` | `0.0%` | `57.0%` | **True** |
| `V02` | `boundary_frame_asym_6B` | `karaoke` | **`+5.50 dB`** | `87.3%` | `39.7%` | `+1.55` | `+0.73` | `+6.1/+5.9/+6.1` | `0.0%` | `60.0%` | **True** |
| `V02` | `boundary_frame_asym_6B` | `construction` | **`+4.68 dB`** | `82.3%` | `16.3%` | `+1.84` | `+1.16` | `+4.3/+4.8/+5.0` | `0.0%` | `63.3%` | **True** |
| `V02` | `boundary_frame_asym_6B` | `rain` | **`+3.19 dB`** | `60.3%` | `1.0%` | `+1.51` | `+1.01` | `+3.2/+3.1/+3.4` | `0.0%` | `56.6%` | **True** |
| `V02` | `boundary_frame_asym_6B` | `hvac` | **`+8.57 dB`** | `97.0%` | `81.7%` | `+3.90` | `+2.30` | `+6.6/+8.8/+9.1` | `0.3%` | `19.8%` | **True** |
| `V02` | `boundary_frame_asym_6B` | `speech` | **`+4.01 dB`** | `83.0%` | `2.3%` | `+2.08` | `+1.00` | `+4.0/+4.0/+4.5` | `0.0%` | `9.5%` | **True** |
| `V02` | `boundary_frame_asym_6B` | `mixture_traffic_speech` | **`+4.02 dB`** | `77.7%` | `3.3%` | `+1.95` | `+1.55` | `+3.9/+4.0/+4.3` | `0.0%` | `63.7%` | **True** |
| `V02` | `boundary_frame_asym_6B` | `transient_impact` | **`+4.74 dB`** | `86.0%` | `18.0%` | `+2.44` | `+1.95` | `+4.8/+4.7/+5.1` | `0.0%` | `68.0%` | **True** |
| `V02` | `boundary_array_4B` | `traffic` | **`+3.19 dB`** | `68.3%` | `0.3%` | `+1.17` | `+0.20` | `+3.6/+3.2/+3.6` | `0.3%` | `64.9%` | **True** |
| `V02` | `hybrid_4B` | `traffic` | **`+3.19 dB`** | `65.0%` | `2.0%` | `+1.11` | `-0.73` | `+3.3/+3.5/+3.8` | `2.0%` | `90.0%` | **True** |
| `V03` | `boundary_array_6B` | `traffic` | **`+4.04 dB`** | `79.3%` | `3.0%` | `+2.32` | `+1.95` | `+4.1/+3.6/+4.4` | `0.0%` | `70.9%` | **True** |
| `V03` | `boundary_array_6B` | `rain` | **`+3.37 dB`** | `66.7%` | `0.0%` | `+1.97` | `+1.52` | `+3.6/+3.1/+3.7` | `0.0%` | `57.2%` | **True** |
| `V03` | `boundary_frame_asym_6B` | `traffic` | **`+4.16 dB`** | `85.3%` | `1.3%` | `+2.41` | `+1.95` | `+4.2/+4.0/+4.2` | `0.0%` | `52.4%` | **True** |
| `V03` | `boundary_frame_asym_6B` | `karaoke` | **`+6.60 dB`** | `99.0%` | `65.3%` | `+3.87` | `+3.16` | `+6.2/+6.7/+6.8` | `0.0%` | `30.1%` | **True** |
| `V03` | `boundary_frame_asym_6B` | `construction` | **`+4.60 dB`** | `87.3%` | `7.3%` | `+2.61` | `+1.80` | `+4.5/+4.5/+4.7` | `0.3%` | `90.0%` | **True** |
| `V03` | `boundary_frame_asym_6B` | `rain` | **`+3.50 dB`** | `72.3%` | `0.0%` | `+2.04` | `+1.29` | `+3.6/+3.5/+3.6` | `0.3%` | `49.3%` | **True** |
| `V03` | `boundary_frame_asym_6B` | `hvac` | **`+7.18 dB`** | `97.3%` | `70.0%` | `+3.99` | `+2.19` | `+7.5/+7.1/+7.4` | `0.7%` | `16.3%` | **True** |
| `V03` | `boundary_frame_asym_6B` | `speech` | **`+4.32 dB`** | `91.7%` | `3.7%` | `+2.63` | `+1.39` | `+4.6/+4.5/+4.1` | `0.3%` | `8.4%` | **True** |
| `V03` | `boundary_frame_asym_6B` | `mixture_traffic_speech` | **`+3.94 dB`** | `83.3%` | `0.0%` | `+2.37` | `+1.72` | `+4.0/+3.8/+4.0` | `0.0%` | `56.2%` | **True** |
| `V03` | `boundary_frame_asym_6B` | `transient_impact` | **`+4.43 dB`** | `88.3%` | `1.7%` | `+2.70` | `+2.15` | `+4.4/+4.3/+4.5` | `0.0%` | `46.0%` | **True** |
| `V03` | `boundary_array_4B` | `traffic` | **`+3.12 dB`** | `57.3%` | `0.0%` | `+1.21` | `+0.52` | `+3.5/+2.9/+3.8` | `0.3%` | `82.1%` | **True** |
| `V03` | `hybrid_4B` | `traffic` | **`+2.99 dB`** | `57.7%` | `0.0%` | `+0.71` | `-0.59` | `+3.2/+3.3/+3.1` | `1.3%` | `85.0%` | **True** |
| `V04` | `boundary_array_6B` | `traffic` | **`+3.39 dB`** | `66.0%` | `0.3%` | `+1.24` | `+0.71` | `+4.2/+2.9/+3.1` | `0.0%` | `90.0%` | **True** |
| `V04` | `boundary_array_6B` | `rain` | **`+2.56 dB`** | `45.7%` | `0.0%` | `+0.56` | `+0.11` | `+3.3/+2.3/+2.6` | `0.3%` | `79.0%` | **True** |
| `V04` | `boundary_frame_asym_6B` | `traffic` | **`+4.80 dB`** | `88.7%` | `20.0%` | `+2.17` | `+1.70` | `+5.1/+4.8/+3.9` | `0.0%` | `57.0%` | **True** |
| `V04` | `boundary_frame_asym_6B` | `karaoke` | **`+6.57 dB`** | `88.3%` | `63.3%` | `+1.89` | `+0.75` | `+7.0/+6.5/+5.7` | `0.7%` | `59.1%` | **True** |
| `V04` | `boundary_frame_asym_6B` | `construction` | **`+6.04 dB`** | `94.0%` | `57.3%` | `+2.84` | `+2.21` | `+6.5/+6.1/+5.6` | `0.0%` | `44.1%` | **True** |
| `V04` | `boundary_frame_asym_6B` | `rain` | **`+3.68 dB`** | `73.7%` | `2.3%` | `+1.53` | `+0.85` | `+3.9/+3.8/+3.0` | `0.0%` | `48.2%` | **True** |
| `V04` | `boundary_frame_asym_6B` | `hvac` | **`+7.19 dB`** | `94.3%` | `59.0%` | `+2.87` | `+2.08` | `+8.8/+6.4/+5.2` | `0.0%` | `17.2%` | **True** |
| `V04` | `boundary_frame_asym_6B` | `speech` | **`+3.94 dB`** | `79.0%` | `4.7%` | `+2.00` | `+1.26` | `+4.2/+4.3/+3.4` | `0.0%` | `13.5%` | **True** |
| `V04` | `boundary_frame_asym_6B` | `mixture_traffic_speech` | **`+4.20 dB`** | `83.7%` | `6.7%` | `+1.96` | `+1.52` | `+4.4/+4.3/+3.4` | `0.0%` | `56.9%` | **True** |
| `V04` | `boundary_frame_asym_6B` | `transient_impact` | **`+4.67 dB`** | `88.7%` | `25.3%` | `+1.96` | `+0.48` | `+5.4/+4.7/+4.1` | `0.3%` | `53.5%` | **True** |
| `V04` | `boundary_array_4B` | `traffic` | **`+2.20 dB`** | `37.7%` | `0.0%` | `-0.06` | `-1.28` | `+3.5/+2.0/+2.0` | `2.0%` | `85.5%` | **True** |
| `V04` | `hybrid_4B` | `traffic` | **`+2.25 dB`** | `41.0%` | `0.7%` | `-0.60` | `-2.88` | `+2.3/+2.9/+0.8` | `4.0%` | `89.0%` | **True** |

## 4. Track B — Multiband Hybrid Oracle → Tier-B Causal Pareto (`4 → 32` Independent Channels)

| Room | Candidate (`Bars / Indep. Ch`) | Cost Proxy | SI Active `30–80` | SI Active `80–250` | SI Active `250–500` | SI Active `500–1k` | Passive `ΔLAeq` | Active `ΔLAeq` | **Total `ΔLAeq` (A→C)** | Causal `80–250` (`η%`) | Causal `250–500` | Time SI OK |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `R03` | `boundary_4ch_4bar` (`4B/4ch`) | `$220` | `+8.41` | **`+4.40`** | `+0.34` | `+0.02` | `+11.45` | `+0.36` | **`+11.81 dB`** | `—` | `—` | **True** |
| `R03` | `boundary_6ch_6bar` (`6B/6ch`) | `$320` | `+8.63` | **`+4.33`** | `+0.52` | `+0.01` | `+11.45` | `+0.39` | **`+11.84 dB`** | `—` | `—` | **True** |
| `R03` | `boundary_asym_6ch_6bar` (`6B/6ch`) | `$330` | `+8.70` | **`+5.39`** | `+0.28` | `+0.03` | `+11.45` | `+0.40` | **`+11.85 dB`** | `+0.46 (14.1%)` | `-0.01` | **True** |
| `R03` | `boundary_8ch_8bar` (`8B/8ch`) | `$420` | `+8.72` | **`+5.47`** | `+0.48` | `+0.01` | `+11.45` | `+0.42` | **`+11.88 dB`** | `—` | `—` | **True** |
| `R03` | `hybrid_12ch_6bar_dual` (`6B/12ch`) | `$580` | `+8.57` | **`+5.88`** | `+0.91` | `+0.00` | `+11.45` | `+0.52` | **`+11.97 dB`** | `+1.09 (30.0%)` | `+0.04` | **True** |
| `R03` | `hybrid_16ch_8bar_dual` (`8B/16ch`) | `$760` | `+8.67` | **`+6.72`** | `+0.94` | `+0.00` | `+11.45` | `+0.55` | **`+12.00 dB`** | `+1.22 (31.1%)` | `-0.01` | **True** |
| `R03` | `distributed_24ch_12bar` (`12B/24ch`) | `$1120` | `+8.65` | **`+7.57`** | `+1.34` | `+0.00` | `+11.45` | `+0.64` | **`+12.08 dB`** | `—` | `—` | **True** |
| `R03` | `dense_32ch_16bar` (`16B/32ch`) | `$1480` | `+8.70` | **`+12.85`** | `+7.33` | `+0.82` | `+11.45` | `+1.30` | **`+12.75 dB`** | `—` | `—` | **True** |
| `V01` | `boundary_asym_6ch_6bar` (`6B/6ch`) | `$330` | `+9.03` | **`+5.69`** | `+0.44` | `+0.04` | `+11.43` | `+0.46` | **`+11.89 dB`** | `+0.51 (15.2%)` | `+0.09` | **True** |
| `V01` | `hybrid_12ch_6bar_dual` (`6B/12ch`) | `$580` | `+9.03` | **`+6.08`** | `+1.15` | `+0.00` | `+11.43` | `+0.58` | **`+12.01 dB`** | `+1.11 (29.9%)` | `+0.26` | **True** |
| `V01` | `hybrid_16ch_8bar_dual` (`8B/16ch`) | `$760` | `+9.11` | **`+6.90`** | `+1.04` | `+0.00` | `+11.43` | `+0.60` | **`+12.03 dB`** | `+1.29 (32.4%)` | `+0.30` | **True** |
| `V01` | `distributed_24ch_12bar` (`12B/24ch`) | `$1120` | `+9.04` | **`+7.61`** | `+1.66` | `+0.00` | `+11.43` | `+0.71` | **`+12.14 dB`** | `—` | `—` | **True** |

## 5. Visual Evidence

- [Track A Closure & Sequential Commissioning](maps/c2_track_a_closure_and_commissioning.png)
- [Track B Hybrid 4–32ch Pareto & 3-Baseline A/B/C Multiband](maps/c2_track_b_hybrid_pareto_and_multiband.png)