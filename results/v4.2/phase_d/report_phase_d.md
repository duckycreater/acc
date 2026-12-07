# AAS-Bar Acoustic Research V4.2 — Phase D Technical Report (`D0–D6` + Track A Closure)

**Code Commit:** `31a83f9f0dddca57af9bb264fcf839beac14cd86` (`research/acoustic-v42-phase-d`, `git_dirty=False`)  
**Frozen C.2 Baseline:** `75c322716574261cba2d15de6c2506a9031ea87e` (code `85802489d6`)  
**Phase D Decision (`D0–D6`):** **`PIVOT (Validated D1-D5 physics shows neither causal Tier-B nor practical 32ch Oracle reaches 250-1000 Hz whole-room active screening targets; pivot boundary/interface scope or narrow active band)`**  
**Track A Closure Verdict (`W01–W06`):** **`TRACK A NO-GO FOR M6 (MANDATORY C.2 THRESHOLD FAILED ON UNSEEN W01-W06 — SEE GATE RECHECK)`**  
**PCB / Hardware / Commercial Sign-Off:** **`NO-GO (Software-only research; M6–M8 paused/pending)`**  
**AirPods Pro 3 Active-Only Benchmark:** **`NOT VERIFIED`** *(North Star targets are R&D hypotheses only)*

## 1. Phase D Gate Ledger (`D0–D6` Mandatory + `NOT VERIFIED` Boundaries)

| Gate ID | Measured | Threshold | Status |
|---|---|---|---|
| `D0_INTEGRITY_AND_CLEAN_COMMIT` | `PASS` | `PASS` | **PASS** |
| `D1_COUPLED_FIELD_L0_L3_AND_GRID` | `PASS` | `PASS` | **PASS** |
| `D2_FUNDAMENTAL_LIMITS_DECOMPOSITION` | `PASS` | `PASS` | **PASS** |
| `D3_D4_ARCHITECTURES_AND_FROZEN_SHORTLIST` | `PASS` | `PASS` | **PASS** |
| `D5_MATCHED_CAUSAL_PREFIX_AND_ZERO_LEAKAGE` | `PASS` | `PASS` | **PASS** |
| `D6_SCREEN_B_30_80` | `0.597` | `>= 10.0 dB` | **FAIL** |
| `D6_SCREEN_B_80_250` | `4.734` | `>= 10.0 dB` | **FAIL** |
| `D6_SCREEN_B_250_500` | `2.632` | `>= 6.0 dB` | **FAIL** |
| `D6_SCREEN_B_500_1000` | `0.379` | `>= 3.0 dB` | **FAIL** |
| `D6_SCREEN_COV10_80_250` | `0.0` | `>= 80.0 %` | **FAIL** |
| `D6_SCREEN_ETA_80_250` | `68.21` | `>= 60.0 %` | **PASS** |
| `D6_SCREEN_WORST_P05_AMP` | `0.0` | `<= 1.0 dB` | **PASS** |
| `PRO3_ACTIVE_ONLY_BENCHMARK` | `None` | `PASS` | **NOT VERIFIED** |
| `REAL_RECORDING_GENERALIZATION` | `None` | `PASS` | **NOT VERIFIED** |
| `THERMAL_TRANSIENT_MODEL` | `None` | `PASS` | **NOT VERIFIED** |
| `HARDWARE_MCU_TIMING` | `None` | `PASS` | **NOT VERIFIED** |
| `FUTURE_M6_MONTECARLO_100_ROOMS` | `None` | `PASS` | **NOT VERIFIED** |
| `FUTURE_M7_FIVE_MODES_INTEGRATION` | `None` | `PASS` | **NOT VERIFIED** |
| `FUTURE_M8_BENCH_VALIDATION` | `None` | `PASS` | **NOT VERIFIED** |

## 2. D0–D2 Mathematical Integrity, L0–L3 Coupled Field & Fundamental Limits (`R03 DEV`, `32ch/8ref`)

- **D0 Parseval & SI Unit Fixtures:** max rel err = `6.73e-16` (`<= 1e-6`), frozen C.2 SHA intact = `True`, 2-process SHA-256 replay match = `True`.
- **D1 L0–L3 Coupled Field:** L0 energy balance err = `6.66e-16`, boundary passivity = `True`, L1 vs L2 corr = `0.8179`, direct delay err = `0.03 ms`, L3 panel-cavity convergence `<2%` = `True`.

| Band (Hz) | Exploratory | Pure Proj `A0` | SI Oracle `A1` | Ref-Only Bound | Joint Noncausal `A2` | Flanking Floor | Coherence `γ²` | Eff Rank (`1e-2`) | Dominant Bottleneck |
|---|---|---|---|---|---|---|---|---|---|
| `20-30` | `True` | `+34.07` | `+33.77` | `+45.70` | **`+33.80`** | `+32.51` | `1.0000` | `13.0` | `joint_controllability_and_causality` |
| `30-80` | `False` | `+28.14` | `+27.97` | `+47.34` | **`+28.10`** | `+24.28` | `1.0000` | `18.0` | `joint_controllability_and_causality` |
| `80-250` | `False` | `+23.58` | `+23.40` | `+50.16` | **`+23.57`** | `+20.37` | `1.0000` | `24.43` | `joint_controllability_and_causality` |
| `250-500` | `False` | `+5.21` | `+5.20` | `+44.90` | **`+5.20`** | `+3.86` | `1.0000` | `32.0` | `spatial_controllability_rank_limited` |
| `500-1000` | `False` | `+1.54` | `+1.54` | `+41.01` | **`+1.54`** | `+1.36` | `0.9999` | `32.0` | `spatial_controllability_rank_limited` |
| `1000-2000` | `True` | `+0.74` | `+0.74` | `+34.48` | **`+0.74`** | `+0.44` | `0.9996` | `32.0` | `spatial_controllability_rank_limited` |

## 3. D3 Architecture Discovery (`5 Families A..E` + Coupled Hybrids, `16ch` Matched, `R03 DEV`)

| Architecture | Passive `A→B` (80–250) | Active SI `30–80` | **Active SI `80–250`** | Active SI `250–500` | Active SI `500–1k` | `Cov ≥10 dB` (80–250) | Total `A→C` (80–250) |
|---|---|---|---|---|---|---|---|
| `A_boundary_frame` | `+0.00` | `+29.14` | **`+17.14 dB`** | `+2.30` | `+0.62` | `99.7%` | `+17.14` |
| `A_boundary_screen` | `+0.00` | `+33.22` | **`+21.14 dB`** | `+3.89` | `+0.95` | `100.0%` | `+21.14` |
| `B_active_impedance` | `+0.07` | `+29.61` | **`+17.25 dB`** | `+2.32` | `+0.62` | `99.7%` | `+17.32` |
| `C_structural_asac` | `+0.30` | `+27.40` | **`+20.59 dB`** | `+4.72` | `+1.48` | `100.0%` | `+20.89` |
| `D_active_cavity` | `+0.09` | `+29.31` | **`+20.29 dB`** | `+0.98` | `+0.38` | `96.7%` | `+20.38` |
| `E_volumetric_mimo` | `+0.00` | `+18.21` | **`+13.02 dB`** | `+1.71` | `+0.48` | `75.7%` | `+13.02` |
| `Hybrid_A_plus_E` | `+0.00` | `+29.19` | **`+16.94 dB`** | `+2.51` | `+0.53` | `99.0%` | `+16.94` |
| `Hybrid_D_plus_E` | `+0.09` | `+27.73` | **`+18.09 dB`** | `+1.07` | `+0.35` | `94.3%` | `+18.18` |
| `Hybrid_C_plus_E` | `+0.30` | `+26.01` | **`+20.45 dB`** | `+4.91` | `+1.53` | `100.0%` | `+20.75` |
| `Hybrid_A_plus_B` | `+0.07` | `+27.61` | **`+17.59 dB`** | `+2.56` | `+0.67` | `99.7%` | `+17.66` |

## 4. D4 Joint Topology Scaling (`4 → 128ch`, `R03 DEV`, Control-Grid Solved -> Held-Out Val Grid)

| Channels | Scope Tag | Spacing (m) | Valid 95mm | Val `30–80` | **Val `80–250`** | Val `250–500` | Val `500–1k` | Expl `1–2k` | Effort (`V²`) | SI WF OK |
|---|---|---|---|---|---|---|---|---|---|---|
| `4` | `realizable_candidate` | `1.4453` | `True` | `+20.71` | **`+9.46`** | `+0.10` | `-0.33` | `-0.22` | `0.045` | **True** |
| `6` | `realizable_candidate` | `0.7776` | `True` | `+27.01` | **`+16.78`** | `+0.58` | `-0.52` | `-0.41` | `0.032` | **True** |
| `8` | `realizable_candidate` | `0.7121` | `True` | `+28.78` | **`+19.25`** | `+1.03` | `-0.68` | `-0.58` | `0.027` | **True** |
| `12` | `realizable_candidate` | `0.4747` | `True` | `+29.42` | **`+20.24`** | `+1.29` | `-0.88` | `-0.89` | `0.019` | **True** |
| `16` | `realizable_candidate` | `0.3977` | `True` | `+30.65` | **`+20.58`** | `+1.44` | `-1.25` | `-1.31` | `0.014` | **True** |
| `24` | `realizable_candidate` | `0.2592` | `True` | `+29.76` | **`+20.17`** | `+0.20` | `-2.15` | `-2.31` | `0.010` | **True** |
| `32` | `realizable_candidate` | `0.2374` | `True` | `+29.98` | **`+20.46`** | `-0.25` | `-3.00` | `-3.32` | `0.007` | **True** |
| `48` | `realizable_candidate` | `0.2374` | `True` | `+30.03` | **`+20.63`** | `+0.10` | `-4.75` | `-6.07` | `0.004` | **True** |
| `64` | `bound_research_only` | `0.1296` | `True` | `+30.86` | **`+20.66`** | `+0.27` | `-4.99` | `-6.90` | `0.003` | **True** |
| `96` | `bound_research_only` | `0.1296` | `True` | `+30.89` | **`+20.73`** | `+0.39` | `-4.50` | `-5.05` | `0.002` | **True** |
| `128` | `bound_research_only` | `0.1296` | `True` | `+31.14` | **`+20.70`** | `+0.27` | `-4.38` | `-3.98` | `0.002` | **True** |

## 5. D5 Matched Causal Ladder (`A0 → A1 → A2 → B`) Across Unseen `FINAL_TEST_D (W01–W06)` (`32ch/8ref`)

| Room | Band (Hz) | `A0` Proj | `A1` SI Noncausal | `A2` Ref Noncausal | **`B` Causal FIR** | Unclipped `η` (%) | `Cov ≥10 dB` (`B`) | Worst `P05` Amp (`B`) |
|---|---|---|---|---|---|---|---|---|
| `W01` | `30-80` | `+22.33` | `+21.96` | `+14.79` | **`+0.67 dB`** | `14.38%` | `0.0%` | `0.00 dB` |
| `W01` | `80-250` | `+14.44` | `+14.35` | `+12.31` | **`+4.87 dB`** | `70.01%` | `0.0%` | `0.00 dB` |
| `W01` | `250-500` | `+4.24` | `+4.20` | `+4.01` | **`+2.36 dB`** | `67.64%` | `0.0%` | `0.00 dB` |
| `W01` | `500-1000` | `+1.28` | `+1.24` | `+1.21` | **`+0.32 dB`** | `28.3%` | `0.0%` | `0.09 dB` |
| `W02` | `30-80` | `+23.45` | `+22.46` | `+13.62` | **`+0.46 dB`** | `10.17%` | `0.0%` | `0.00 dB` |
| `W02` | `80-250` | `+16.27` | `+16.11` | `+12.99` | **`+4.46 dB`** | `65.78%` | `0.0%` | `0.00 dB` |
| `W02` | `250-500` | `+4.71` | `+4.67` | `+4.49` | **`+2.32 dB`** | `62.88%` | `0.0%` | `0.00 dB` |
| `W02` | `500-1000` | `+1.52` | `+1.49` | `+1.47` | **`+0.42 dB`** | `31.6%` | `0.0%` | `0.12 dB` |
| `W03` | `30-80` | `+26.55` | `+25.62` | `+19.09` | **`+0.38 dB`** | `8.42%` | `0.0%` | `0.00 dB` |
| `W03` | `80-250` | `+14.41` | `+14.27` | `+11.36` | **`+5.77 dB`** | `76.34%` | `0.0%` | `0.00 dB` |
| `W03` | `250-500` | `+3.66` | `+3.49` | `+3.47` | **`+1.92 dB`** | `64.79%` | `0.0%` | `0.00 dB` |
| `W03` | `500-1000` | `+1.33` | `+1.15` | `+1.25` | **`+0.27 dB`** | `26.28%` | `0.0%` | `0.18 dB` |
| `W04` | `30-80` | `+25.13` | `+24.34` | `+21.41` | **`+0.85 dB`** | `17.82%` | `0.0%` | `0.00 dB` |
| `W04` | `80-250` | `+20.31` | `+20.12` | `+17.76` | **`+3.89 dB`** | `59.77%` | `0.0%` | `0.00 dB` |
| `W04` | `250-500` | `+7.52` | `+7.48` | `+7.18` | **`+4.23 dB`** | `75.77%` | `0.0%` | `0.00 dB` |
| `W04` | `500-1000` | `+2.15` | `+2.09` | `+2.04` | **`+0.96 dB`** | `52.11%` | `0.0%` | `0.00 dB` |
| `W05` | `30-80` | `+21.83` | `+21.22` | `+10.83` | **`+0.66 dB`** | `14.22%` | `0.0%` | `0.00 dB` |
| `W05` | `80-250` | `+13.76` | `+13.65` | `+9.71` | **`+4.76 dB`** | `69.56%` | `0.0%` | `0.00 dB` |
| `W05` | `250-500` | `+3.81` | `+3.79` | `+3.64` | **`+1.91 dB`** | `61.15%` | `0.0%` | `0.00 dB` |
| `W05` | `500-1000` | `+1.06` | `+1.04` | `+0.99` | **`-0.15 dB`** | `-17.07%` | `0.0%` | `0.63 dB` |
| `W06` | `30-80` | `+30.48` | `+29.02` | `+17.60` | **`+0.56 dB`** | `12.09%` | `0.0%` | `0.00 dB` |
| `W06` | `80-250` | `+15.45` | `+15.26` | `+10.17` | **`+4.66 dB`** | `67.8%` | `0.0%` | `0.00 dB` |
| `W06` | `250-500` | `+5.03` | `+5.00` | `+4.71` | **`+3.05 dB`** | `73.79%` | `0.0%` | `0.00 dB` |
| `W06` | `500-1000` | `+1.57` | `+1.54` | `+1.47` | **`+0.45 dB`** | `33.08%` | `0.0%` | `0.13 dB` |

- **D5.3 Honest Event Scheduler Audit (`W01 32ch`, host Python):** FG mean=`55.995 µs`, FG p99=`104.785 µs`, FG budget=`250.0 µs`, `foreground_blocked_measured=False` (`overruns=0`), live NumPy RAM=`386.0 KB`, peak tracemalloc=`289.51 KB`, MCU timing=`NOT VERIFIED (host Python measurements only)`.

## 6. Track A Closure (`A-R1` V01 Regression Ablation + `A-R3` Unseen `W01–W06` Gate Recheck)

### 6.1 `A-R1` Paired Ablation on `V01` (*Regression Target ONLY — NOT Independent Test*)

| Case | Global ΔL | `Cov ≥6 dB` | Worst `P05` Amp | `Xmax %` | `QP Proj %` | SI OK |
|---|---|---|---|---|---|---|
| `1_boundary_array_6B_c2_ref` | **`+5.29 dB`** | `31.7%` | `0.00 dB` | `65.1%` | `99.2%` | **True** |
| `2_asym_6B_voltage_only` | **`+3.65 dB`** | `0.7%` | `0.00 dB` | `153.1%` | `0.0%` | **False** |
| `3_asym_6B_c2_qp_baseline` | **`+0.16 dB`** | `0.0%` | `1.89 dB` | `90.0%` | `93.2%` | **True** |
| `4_asym_6B_cvar_off` | **`+5.68 dB`** | `39.0%` | `0.00 dB` | `69.4%` | `99.2%` | **True** |
| `5_asym_6B_high_reg` | **`+4.84 dB`** | `14.3%` | `0.00 dB` | `76.4%` | `99.2%` | **True** |
| `6_asym_6B_anti_windup_qp` | **`+3.86 dB`** | `0.0%` | `0.00 dB` | `90.0%` | `99.2%` | **True** |
| `7_asym_6B_uniform_anti_windup_qp` | **`+5.68 dB`** | `39.0%` | `0.00 dB` | `69.4%` | `99.2%` | **True** |

### 6.2 `A-R3` Track A Unseen `W01–W06` Gate Recheck (Exact Unchanged C.2 Thresholds)

| Gate ID | Measured | Threshold | Status |
|---|---|---|---|
| `TA_RMT_NMSE_W` | `-20.151` | `<= -6.0 dB` | **PASS** |
| `TA_WORST_SPE_W` | `-14.546` | `<= -15.0 dB` | **FAIL** |
| `TA_6B_TRAFFIC_DL_W` | `5.507` | `>= 3.0 dB` | **PASS** |
| `TA_6B_TRAFFIC_COV3_W` | `94.0` | `>= 60.0 %` | **PASS** |
| `TA_6B_TRAFFIC_COV6_W` | `36.72` | `>= 20.0 %` | **PASS** |
| `TA_6B_RAIN_DL_W` | `4.39` | `>= 3.0 dB` | **PASS** |
| `TA_WORST_P05_AMP_W` | `0.0` | `<= 1.0 dB` | **PASS** |
| `TA_100PCT_SI_BOUNDS_W` | `PASS` | `PASS` | **PASS** |

| Room | Topology | Source | **Global ΔL** | `Cov ≥3` | `Cov ≥6` | Signed `P05` | `CVaR-5%` | `p_off / p_on (Pa)` | `Xmax %` | SI OK |
|---|---|---|---|---|---|---|---|---|---|---|
| `W01` | `boundary_frame_asym_6B` | `traffic` | **`+6.34 dB`** | `98.7%` | `56.3%` | `+3.66` | `+3.03` | `0.1125/0.0542` | `64.5%` | **True** |
| `W01` | `boundary_frame_asym_6B` | `karaoke` | **`+8.63 dB`** | `99.0%` | `87.3%` | `+4.91` | `+3.61` | `0.1125/0.0416` | `28.4%` | **True** |
| `W01` | `boundary_frame_asym_6B` | `construction` | **`+7.30 dB`** | `99.0%` | `74.0%` | `+3.98` | `+3.31` | `0.1124/0.0485` | `75.1%` | **True** |
| `W01` | `boundary_frame_asym_6B` | `rain` | **`+4.95 dB`** | `92.3%` | `24.0%` | `+2.67` | `+2.02` | `0.1125/0.0636` | `55.6%` | **True** |
| `W01` | `boundary_frame_asym_6B` | `hvac` | **`+8.90 dB`** | `99.3%` | `87.3%` | `+4.98` | `+3.97` | `0.1125/0.0404` | `23.0%` | **True** |
| `W01` | `boundary_frame_asym_6B` | `speech` | **`+5.42 dB`** | `94.0%` | `30.0%` | `+2.94` | `+2.00` | `0.1125/0.0603` | `10.2%` | **True** |
| `W01` | `boundary_frame_asym_6B` | `mixture_traffic_speech` | **`+5.62 dB`** | `96.3%` | `41.3%` | `+3.33` | `+2.49` | `0.1125/0.0589` | `45.0%` | **True** |
| `W01` | `boundary_frame_asym_6B` | `transient_impact` | **`+6.58 dB`** | `99.0%` | `67.3%` | `+3.97` | `+3.24` | `0.1126/0.0528` | `54.8%` | **True** |
| `W01` | `boundary_array_6B` | `traffic` | **`+5.32 dB`** | `93.3%` | `34.7%` | `+2.84` | `+2.28` | `0.1125/0.0610` | `69.2%` | **True** |
| `W02` | `boundary_frame_asym_6B` | `traffic` | **`+4.86 dB`** | `94.0%` | `18.7%` | `+2.84` | `+1.16` | `0.1125/0.0642` | `70.8%` | **True** |
| `W02` | `boundary_frame_asym_6B` | `karaoke` | **`+7.44 dB`** | `98.3%` | `83.0%` | `+4.61` | `+2.17` | `0.1125/0.0478` | `33.6%` | **True** |
| `W02` | `boundary_frame_asym_6B` | `construction` | **`+5.78 dB`** | `95.3%` | `53.0%` | `+3.20` | `+1.39` | `0.1125/0.0579` | `66.5%` | **True** |
| `W02` | `boundary_frame_asym_6B` | `rain` | **`+3.79 dB`** | `79.3%` | `2.0%` | `+1.58` | `+0.24` | `0.1126/0.0728` | `59.9%` | **True** |
| `W02` | `boundary_frame_asym_6B` | `hvac` | **`+8.71 dB`** | `96.3%` | `73.3%` | `+3.52` | `+1.57` | `0.1125/0.0413` | `21.6%` | **True** |
| `W02` | `boundary_frame_asym_6B` | `speech` | **`+4.50 dB`** | `87.7%` | `14.0%` | `+2.00` | `+0.98` | `0.1125/0.0670` | `9.4%` | **True** |
| `W02` | `boundary_frame_asym_6B` | `mixture_traffic_speech` | **`+4.36 dB`** | `86.3%` | `7.3%` | `+2.18` | `+0.81` | `0.1125/0.0681` | `55.4%` | **True** |
| `W02` | `boundary_frame_asym_6B` | `transient_impact` | **`+4.85 dB`** | `92.7%` | `17.3%` | `+2.83` | `+1.09` | `0.1125/0.0644` | `70.6%` | **True** |
| `W02` | `boundary_array_6B` | `traffic` | **`+4.15 dB`** | `85.7%` | `3.3%` | `+2.09` | `+1.36` | `0.1125/0.0698` | `75.5%` | **True** |
| `W03` | `boundary_frame_asym_6B` | `traffic` | **`+5.07 dB`** | `91.0%` | `29.3%` | `+2.59` | `+1.90` | `0.1125/0.0628` | `60.5%` | **True** |
| `W03` | `boundary_frame_asym_6B` | `karaoke` | **`+7.12 dB`** | `96.3%` | `67.7%` | `+3.14` | `+2.27` | `0.1125/0.0496` | `88.0%` | **True** |
| `W03` | `boundary_frame_asym_6B` | `construction` | **`+6.26 dB`** | `95.7%` | `57.3%` | `+3.13` | `+2.27` | `0.1126/0.0547` | `53.7%` | **True** |
| `W03` | `boundary_frame_asym_6B` | `rain` | **`+3.91 dB`** | `76.0%` | `4.3%` | `+1.87` | `+1.30` | `0.1126/0.0718` | `52.9%` | **True** |
| `W03` | `boundary_frame_asym_6B` | `hvac` | **`+8.59 dB`** | `95.3%` | `77.3%` | `+3.23` | `+1.39` | `0.1125/0.0419` | `16.5%` | **True** |
| `W03` | `boundary_frame_asym_6B` | `speech` | **`+4.20 dB`** | `83.0%` | `7.3%` | `+1.89` | `+1.49` | `0.1125/0.0694` | `8.6%` | **True** |
| `W03` | `boundary_frame_asym_6B` | `mixture_traffic_speech` | **`+4.30 dB`** | `84.7%` | `13.0%` | `+2.11` | `+1.62` | `0.1125/0.0686` | `53.1%` | **True** |
| `W03` | `boundary_frame_asym_6B` | `transient_impact` | **`+5.17 dB`** | `90.3%` | `30.3%` | `+2.58` | `+1.78` | `0.1127/0.0622` | `56.3%` | **True** |
| `W03` | `boundary_array_6B` | `traffic` | **`+3.28 dB`** | `63.3%` | `4.7%` | `+0.92` | `+0.51` | `0.1125/0.0771` | `50.8%` | **True** |
| `W04` | `boundary_frame_asym_6B` | `traffic` | **`+6.21 dB`** | `95.7%` | `51.7%` | `+3.04` | `+2.38` | `0.1124/0.0550` | `60.7%` | **True** |
| `W04` | `boundary_frame_asym_6B` | `karaoke` | **`+8.09 dB`** | `92.3%` | `69.3%` | `+1.84` | `+0.92` | `0.1125/0.0443` | `33.4%` | **True** |
| `W04` | `boundary_frame_asym_6B` | `construction` | **`+7.18 dB`** | `94.0%` | `61.3%` | `+2.73` | `+2.26` | `0.1125/0.0492` | `54.1%` | **True** |
| `W04` | `boundary_frame_asym_6B` | `rain` | **`+5.26 dB`** | `94.0%` | `34.3%` | `+2.82` | `+2.21` | `0.1126/0.0614` | `75.2%` | **True** |
| `W04` | `boundary_frame_asym_6B` | `hvac` | **`+6.15 dB`** | `96.3%` | `52.0%` | `+3.19` | `+2.31` | `0.1125/0.0555` | `31.4%` | **True** |
| `W04` | `boundary_frame_asym_6B` | `speech` | **`+5.53 dB`** | `95.3%` | `38.7%` | `+3.07` | `+2.06` | `0.1125/0.0595` | `11.1%` | **True** |
| `W04` | `boundary_frame_asym_6B` | `mixture_traffic_speech` | **`+5.74 dB`** | `96.3%` | `48.3%` | `+3.31` | `+2.46` | `0.1124/0.0581` | `66.0%` | **True** |
| `W04` | `boundary_frame_asym_6B` | `transient_impact` | **`+6.53 dB`** | `97.0%` | `60.7%` | `+3.28` | `+2.63` | `0.1125/0.0530` | `52.2%` | **True** |
| `W04` | `boundary_array_6B` | `traffic` | **`+5.65 dB`** | `90.7%` | `46.7%` | `+2.69` | `+1.99` | `0.1124/0.0587` | `78.6%` | **True** |
| `W05` | `boundary_frame_asym_6B` | `traffic` | **`+5.80 dB`** | `96.0%` | `43.0%` | `+3.52` | `+2.36` | `0.1125/0.0577` | `71.7%` | **True** |
| `W05` | `boundary_frame_asym_6B` | `karaoke` | **`+8.00 dB`** | `98.3%` | `85.7%` | `+4.60` | `+3.37` | `0.1125/0.0448` | `38.1%` | **True** |
| `W05` | `boundary_frame_asym_6B` | `construction` | **`+6.62 dB`** | `99.0%` | `63.7%` | `+4.17` | `+3.13` | `0.1126/0.0525` | `53.1%` | **True** |
| `W05` | `boundary_frame_asym_6B` | `rain` | **`+4.39 dB`** | `91.7%` | `6.3%` | `+2.69` | `+1.56` | `0.1125/0.0679` | `35.2%` | **True** |
| `W05` | `boundary_frame_asym_6B` | `hvac` | **`+6.68 dB`** | `96.7%` | `75.0%` | `+3.75` | `+0.91` | `0.1125/0.0522` | `27.5%` | **True** |
| `W05` | `boundary_frame_asym_6B` | `speech` | **`+4.66 dB`** | `93.7%` | `8.0%` | `+2.66` | `+0.92` | `0.1125/0.0658` | `11.0%` | **True** |
| `W05` | `boundary_frame_asym_6B` | `mixture_traffic_speech` | **`+5.00 dB`** | `95.0%` | `18.3%` | `+3.04` | `+1.80` | `0.1125/0.0633` | `45.4%` | **True** |
| `W05` | `boundary_frame_asym_6B` | `transient_impact` | **`+5.89 dB`** | `96.3%` | `43.7%` | `+3.63` | `+2.32` | `0.1126/0.0571` | `71.9%` | **True** |
| `W05` | `boundary_array_6B` | `traffic` | **`+4.13 dB`** | `85.7%` | `5.3%` | `+2.24` | `+1.37` | `0.1125/0.0699` | `90.0%` | **True** |
| `W06` | `boundary_frame_asym_6B` | `traffic` | **`+4.76 dB`** | `88.7%` | `21.3%` | `+2.31` | `+1.42` | `0.1124/0.0650` | `75.7%` | **True** |
| `W06` | `boundary_frame_asym_6B` | `karaoke` | **`+7.41 dB`** | `93.0%` | `65.3%` | `+2.77` | `+1.47` | `0.1125/0.0479` | `31.4%` | **True** |
| `W06` | `boundary_frame_asym_6B` | `construction` | **`+5.69 dB`** | `87.0%` | `43.3%` | `+2.27` | `+1.33` | `0.1125/0.0584` | `63.3%` | **True** |
| `W06` | `boundary_frame_asym_6B` | `rain` | **`+4.04 dB`** | `80.0%` | `5.0%` | `+1.97` | `+1.38` | `0.1127/0.0708` | `62.6%` | **True** |
| `W06` | `boundary_frame_asym_6B` | `hvac` | **`+8.49 dB`** | `97.7%` | `85.3%` | `+4.31` | `+2.32` | `0.1125/0.0423` | `20.3%` | **True** |
| `W06` | `boundary_frame_asym_6B` | `speech` | **`+4.43 dB`** | `92.7%` | `5.3%` | `+2.82` | `+1.94` | `0.1125/0.0675` | `8.9%` | **True** |
| `W06` | `boundary_frame_asym_6B` | `mixture_traffic_speech` | **`+4.35 dB`** | `88.7%` | `8.0%` | `+2.31` | `+1.48` | `0.1124/0.0682` | `65.8%` | **True** |
| `W06` | `boundary_frame_asym_6B` | `transient_impact` | **`+5.01 dB`** | `92.0%` | `25.0%` | `+2.38` | `+1.47` | `0.1127/0.0633` | `70.1%` | **True** |
| `W06` | `boundary_array_6B` | `traffic` | **`+3.58 dB`** | `69.7%` | `1.3%` | `+1.42` | `+0.92` | `0.1124/0.0744` | `90.0%` | **True** |

## 7. Visual Evidence

- [D2 Fundamental Limits & D3 5-Family Architectures](maps/d_limits_and_5family_architecture.png)
- [D4 Channel Scaling Pareto & D5 Matched Causal Ladder on Unseen W01–W06](maps/d_pareto_and_matched_causal_w01_w06.png)
- [Track A V01 Regression Ablation & Unseen W01–W06 Multi-Source Closure](maps/d_track_a_v01_ablation_and_w01_w06.png)