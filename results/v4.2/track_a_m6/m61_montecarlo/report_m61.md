# Track A — M6.1 Monte Carlo Robustness Report

- **Rooms Evaluated:** `108` independent virtual rooms (`MC001..MC108`) across all 11 perturbation axes
- **Total Closed-Loop Streaming Episodes:** `216` covering `8/8` noise classes + `24` multi-seed commissioning replicates
- **Baseline Architecture:** Frozen D.1 (`boundary_frame_asym`, 6 bars, `dayton_nd91_4` + `DualRateAntiWindupBlockRLSD` + `M3_multisine_bayesian_rir`)
- **Wall Time:** `3020.7 s`

## 1. Room-Level Distributions & 95% Bootstrap Confidence Intervals (`traffic`)

| Metric | Mean (95% CI) | Median (IQR) | P05 / P95 | Worst / Best | Pass Rate |
|---|---|---|---|---|---|
| Traffic Global Attenuation (dB) | `1.380` (`[1.274, 1.492]`) | `1.386` (`0.99–1.80`) | `0.42` / `2.40` | `0.08` / `2.98` | `0.0%` (>=3 dB) |
| Traffic Coverage >= 3 dB (%) | `15.50%` (`[13.39, 17.68]`) | `13.00%` (`5.3–22.0`) | `0.7` / `38.1` | `0.0` / `55.7` | `0.0%` (>=60%) |
| Traffic Coverage >= 6 dB (%) | `0.31%` (`[0.19, 0.44]`) | `0.00%` (`0.0–0.3`) | `0.0` / `1.7` | `0.0` / `3.3` | `0.0%` (>=20%) |
| Roving SPE Modal NMSE (dB) | `-19.05` (`[-19.41, -18.70]`) | `-19.51` (`-20.38–-18.14`) | `-21.49` / `-15.27` | `-12.44` (worst) / `-22.25` | `95.4%` (<=-15 dB) |
| RMT Held-out NMSE (dB) | `-27.68` (`[-27.93, -27.43]`) | `-27.74` (`-28.43–-26.83`) | `-30.04` / `-25.57` | `-23.20` (worst) / `-31.02` | — |
| Full-Episode `[0, N)` SI Bounds | — | — | — | — | **`99.07%`** (`214/216`) |
| Worst P05 Amp <= 1.0 dB | — | — | — | max `4.052 dB` | **`93.06%`** (`201/216`) |

## 2. Per-Noise-Class Summary (All 8 Classes)

| Noise Class | Rooms | Mean Atten (95% CI) dB | Median dB | Min dB | Max P05 Amp dB | P05 > 1 dB | SI PASS |
|---|---:|---|---:|---:|---:|---:|---:|
| `traffic` | 108 | `1.38` (`[1.27, 1.50]`) | `1.39` | `0.08` | `3.228` | 8 | 107/108 |
| `karaoke` | 16 | `3.94` (`[3.40, 4.42]`) | `4.21` | `1.30` | `3.933` | 1 | 16/16 |
| `construction` | 16 | `2.46` (`[2.10, 2.88]`) | `2.32` | `1.53` | `0.257` | 0 | 15/16 |
| `rain` | 16 | `0.64` (`[0.36, 0.87]`) | `0.68` | `-0.93` | `4.052` | 4 | 16/16 |
| `hvac` | 15 | `4.50` (`[3.95, 5.12]`) | `4.22` | `2.51` | `0.000` | 0 | 15/15 |
| `speech` | 15 | `2.37` (`[2.13, 2.62]`) | `2.33` | `1.40` | `0.000` | 0 | 15/15 |
| `mixture_traffic_speech` | 15 | `1.03` (`[0.77, 1.30]`) | `1.00` | `0.02` | `2.620` | 2 | 15/15 |
| `transient_impact` | 15 | `1.66` (`[1.37, 1.94]`) | `1.75` | `0.72` | `0.904` | 0 | 15/15 |

## 3. Failure Clusters & Spearman Stress Sensitivities

| Failure Cluster | Episode Count | Share (%) |
|---|---:|---:|
| `high_uncorrelated_flanking_interior` | 112 | `51.85%` |
| `secondary_path_and_clock_drift` | 43 | `19.91%` |
| `passing_nominal` | 21 | `9.72%` |
| `secondary_path_and_clock_mismatch_amp` | 13 | `6.02%` |
| `high_rt60_modal_reverberation` | 9 | `4.17%` |
| `commissioning_spe_degradation` | 8 | `3.70%` |
| `actuator_parameter_spread` | 3 | `1.39%` |
| `uniform_rls_low_cov6_baseline` | 3 | `1.39%` |
| `actuator_si_violation` | 2 | `0.93%` |
| `spatial_tail_amplification_other` | 1 | `0.46%` |
| `tonal_standing_wave_amplification` | 1 | `0.46%` |

### Top Spearman Rank Correlations with Traffic Attenuation & P05 Amplification

| Perturbation Axis | rho vs Traffic dL | rho vs P05 Amp | rho vs Roving SPE |
|---|---:|---:|---:|
| `interior_disturb_ratio` | `-0.4163` | `+0.0928` | `+0.0896` |
| `flanking_energy_ratio` | `-0.2904` | `+0.0173` | `-0.0023` |
| `spatial_coherence` | `+0.2766` | `+0.0472` | `+0.0232` |
| `electrical_delay_us` | `-0.1790` | `+0.2499` | `+0.1023` |
| `rt60_s` | `+0.1733` | `-0.2048` | `-0.2328` |
| `wall_abs_spread` | `+0.1212` | `-0.1636` | `-0.2301` |
| `sec_path_gain_mismatch_pct` | `-0.1210` | `+0.0662` | `-0.0223` |
| `actuator_pos_jitter_m` | `-0.1150` | `+0.0019` | `+0.5742` |
| `driver_bl_delta_pct` | `-0.0831` | `+0.1416` | `-0.0496` |
| `clock_drift_ppm` | `-0.0580` | `+0.0153` | `+0.1920` |
| `sec_path_drift_samples` | `-0.0486` | `+0.0258` | `-0.0425` |
| `source_move_deg` | `-0.0232` | `-0.0819` | `-0.1103` |
| `roving_jitter_m` | `-0.0209` | `+0.0119` | `+0.1594` |
| `mic_pos_jitter_m` | `+0.0048` | `-0.0920` | `+0.2156` |

## 4. Multi-Seed Commissioning & Audio Replicate Variance

- Replicate rooms: `24`
- Mean `|dL_seed2 - dL_seed1|`: `0.097 dB` (P95: `0.203 dB`, Max: `0.350 dB`)
