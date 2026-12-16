# AAS-Bar V5.0 Phase F — EXP-01 Report: 16-Factor Monte Carlo Collapse Decomposition

- **Protocol Version:** `v5.0_exp01_rev2`
- **Anchor Baseline (21 Unperturbed Historical Rooms):** `A0_frozen_d1` mean traffic = `5.162 dB` (95% CI `4.9341..5.4084` dB)
- **Paired CRN LHS MC Suite (`N_mc = 24`):** Nominal D.1 `5.615 dB` -> Full Physical M6.1 `1.251 dB` (`BUG-058` i.i.d. `1.589 dB`, `A6` `1.085 dB`)
- **Matched `N_mc = 108` Validation (`BUG-059`):** `A0 (K_io=4, 3D ISM) = 1.307 dB`, `A6 (K_io=4, 3D ISM) = 1.234 dB`, `A0 (K_io=1, 3D ISM) = 1.885 dB` -> **Track A M7 Readiness = `NO-GO`**
- **Split Isolation:** `YA01–YA06` untouched (`True`), `PF_FINAL` & `PF_RESERVE` untouched (`True`)
- **Host RAM:** peak RSS = `0.4667 GB` (soft `< 19.0 GB`, hard `<= 21.42 GB`), wall time = `4024.6 s`

## 1. Sequential Performance-Loss Waterfall (`D.1 -> M6.1 -> BUG-058 -> A6`)

| Step | Stage | Mean Traffic dL (dB) | Step Delta (dB) | Cov6% | Worst P05 Amp (dB) | SI Pass% |
|---|---|---:|---:|---:|---:|---:|
| `S0_ANCHOR_HIST` | Historical Observed Baseline (21 rooms, A0, K_io=1) | 5.162 | +0.000 | 57.6% | 0.00 | 100.0% |
| `S0_NOMINAL_R03` | Paired CRN Nominal D.1 Baseline (R03 unperturbed) | 5.615 | +0.000 | 70.0% | 0.00 | 100.0% |
| `F01_room_geometry` | Room Geometry (Lx, Ly, Lz) | 4.309 | -1.306 | 42.8% | 2.95 | 100.0% |
| `F02_rt60_and_nonuniform_abs` | RT60 & Non-Uniform Absorption | 4.345 | +0.037 | 40.9% | 1.11 | 100.0% |
| `F03_aperture_geometry` | Aperture Location (y, z) | 4.691 | +0.346 | 46.8% | 0.00 | 100.0% |
| `F04_source_azimuth_and_motion` | Exterior Azimuth & Motion | 4.784 | +0.093 | 49.0% | 0.00 | 100.0% |
| `F05_spatial_coherence_loss` | Exterior Spatial Coherence Loss | 2.700 | -2.084 | 6.3% | 0.29 | 100.0% |
| `F06_flanking_energy` | Structure-Borne Flanking (3D ISM) | 2.144 | -0.556 | 1.5% | 0.45 | 100.0% |
| `F07_interior_disturbance` | Interior Disturbance (3D ISM) | 1.867 | -0.278 | 0.5% | 0.41 | 100.0% |
| `F08_actuator_and_mic_mounting_jitter` | Actuator/Mic Mounting Jitter | 1.839 | -0.027 | 0.5% | 0.81 | 100.0% |
| `F09_roving_comm_jitter_and_seed` | Roving Commissioning Jitter & Seed | 1.849 | +0.010 | 0.5% | 0.66 | 100.0% |
| `F10_sec_path_drift` | Secondary-Path Drift (Phase & Gain) | 1.603 | -0.246 | 0.4% | 5.05 | 100.0% |
| `F11_clock_sync_and_ppm_drift` | Clock Sync Offset & PPM Drift | 1.310 | -0.293 | 0.6% | 14.19 | 100.0% |
| `F12_kio_and_electrical_delay` | K_io=4 Frame Delay & Elec Latency | 0.768 | -0.542 | 0.0% | 14.87 | 100.0% |
| `F13_sensor_dropouts` | Sensor Dropout Bursts | 0.653 | -0.115 | 0.0% | 14.87 | 100.0% |
| `F14_driver_ts_spread` | Driver T/S Spread (Re/Bl/Cms/Rms) | 0.643 | -0.010 | 0.0% | 15.08 | 100.0% |
| `F15_eval_window_and_ism_order` | Eval Window & ISM Order (3 vs 6) | 1.251 | +0.608 | 0.0% | 2.42 | 100.0% |
| `BUG058_IID_ARTIFACT` | Legacy BUG-058 i.i.d. Mixing vs 3D ISM (M6.1 artifact) | 1.589 | +0.338 | 1.7% | 0.66 | 100.0% |
| `F16_CONTROLLER_A6` | Controller Upgrade A6_m62_extended_fir_robust (vs A0, 3D ISM) | 1.085 | -0.166 | 0.0% | 2.83 | 100.0% |

## 2. 16-Factor Paired Sensitivity (`Add-One-In`, `Leave-One-Out`, Spearman, & Grouped Sobol)

| ID | Factor / Group | Add-One-In (dB) | Leave-One-Out (dB) | Spearman rho | Sobol S_i | Sobol S_Ti |
|---|---|---:|---:|---:|---:|---:|
| `F01_room_geometry` | Room Geometry (Lx, Ly, Lz) | -1.306 | -0.189 | +0.430 | — | — |
| `F02_rt60_and_nonuniform_abs` | RT60 & Non-Uniform Absorption | -0.128 | -0.018 | -0.323 | — | — |
| `F03_aperture_geometry` | Aperture Location (y, z) | -1.006 | +0.948 | -0.122 | — | — |
| `F04_source_azimuth_and_motion` | Exterior Azimuth & Motion | -0.209 | -0.004 | +0.424 | — | — |
| `F05_spatial_coherence_loss` | Exterior Spatial Coherence Loss | -2.872 | -0.664 | +0.142 | — | — |
| `F06_flanking_energy` | Structure-Borne Flanking (3D ISM) | -1.869 | -0.395 | -0.265 | — | — |
| `F07_interior_disturbance` | Interior Disturbance (3D ISM) | -1.471 | -0.141 | -0.224 | — | — |
| `F08_actuator_and_mic_mounting_jitter` | Actuator/Mic Mounting Jitter | -0.114 | +0.040 | +0.270 | — | — |
| `F09_roving_comm_jitter_and_seed` | Roving Commissioning Jitter & Seed | -0.070 | -0.006 | -0.186 | — | — |
| `F10_sec_path_drift` | Secondary-Path Drift (Phase & Gain) | -0.230 | -0.086 | -0.102 | — | — |
| `F11_clock_sync_and_ppm_drift` | Clock Sync Offset & PPM Drift | +0.153 | +0.074 | +0.267 | — | — |
| `F12_kio_and_electrical_delay` | K_io=4 Frame Delay & Elec Latency | -1.796 | -0.579 | -0.158 | — | — |
| `F13_sensor_dropouts` | Sensor Dropout Bursts | -0.352 | -0.152 | -0.288 | — | — |
| `F14_driver_ts_spread` | Driver T/S Spread (Re/Bl/Cms/Rms) | -0.053 | -0.011 | -0.264 | — | — |
| `F15_eval_window_and_ism_order` | Eval Window & ISM Order (3 vs 6) | +0.619 | +0.608 | -0.297 | — | — |
| `F16_controller_variant` | Controller Variant (A6 vs A0) | +0.338 | -0.166 | +0.176 | — | — |
| `G1_room_facade` | Grouped Factorial (G1_room_facade) | -0.924 | -0.499 | +0.424 | 0.061 | 0.052 |
| `G2_disturbance_floors` | Grouped Factorial (G2_disturbance_floors) | -3.855 | -1.922 | -0.060 | 0.652 | 0.340 |
| `G3_jitter_comm` | Grouped Factorial (G3_jitter_comm) | -0.105 | +0.101 | -0.008 | 0.003 | 0.036 |
| `G4_drift_kio_latency` | Grouped Factorial (G4_drift_kio_latency) | -1.910 | -0.764 | +0.153 | 0.213 | 0.077 |
| `G5_dropouts_ts_window` | Grouped Factorial (G5_dropouts_ts_window) | +0.285 | +0.483 | +0.228 | 0.071 | 0.495 |

## 3. Matched `N_mc = 108` Comparison (`BUG-057`, `BUG-058`, `BUG-059`)

| Arm | Mean Traffic dL (dB) | 95% CI (dB) | Cov3% | Cov6% | Worst P05 <= 1dB (%) | Full [0,N) SI (%) | M7 Verdict |
|---|---:|---|---:|---:|---:|---:|---|
| `A0_K4_phys3d` | 1.307 | [1.118, 1.475] | 13.6% | 0.2% | 92.6% | 100.0% | `False` |
| `A6_K4_phys3d` | 1.234 | [1.014, 1.437] | 14.1% | 0.2% | 89.8% | 99.5% | `False` |
| `A0_K1_phys3d` | 1.885 | [1.691, 2.077] | 27.2% | 1.0% | 95.4% | 100.0% | `False` |
| `A0_K4_bug058_iid` | 1.493 | [1.312, 1.644] | 26.1% | 2.0% | 95.8% | 99.5% | `False` |
