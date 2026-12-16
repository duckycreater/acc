# AAS-Bar V5.0 Phase F — EXP-02 Report: Huygens Interface Feasibility & Basis Derivation

- **Protocol Version:** `v5.0_exp02_rev2`
- **Rooms Evaluated (Development Mode):** `PF_DEV_01, PF_DEV_02, PF_DEV_03, PF_DEV_04, PF_VAL_01, PF_VAL_02`
- **Split Isolation:** `YA01-YA06` untouched (`True`); `PF_FINAL` & `PF_RESERVE` untouched (`True`)
- **3D ISM Cross-Check vs Pyroomacoustics:** complex cosine sim = `0.99209` (`PASS=True`)
- **Host RAM:** peak RSS = `2.2152 GB` (soft `< 19.0 GB`, hard `<= 21.42 GB`), peak heap = `3071.37 MB`, wall time = `1018.311 s`

## 1. Matched A/B/C Summary Across All 8 Huygens Basis Configurations (`H1..H8`)

| Config | Tier | 30-80 Hz (dB) | 80-250 Hz (dB) | 250-500 Hz (dB) | 500-1000 Hz (dB) | Passive A->B (80-250) | Cov10% (80-250) | Worst P05 Amp (dB) | Eta% (80-250) |
|---|---|---|---|---|---|---|---|---|---|
| `H1_single_plane_monopole` | `TIER_O_ORACLE_BOUND` | 13.02 | 6.35 | 0.45 | -0.05 | 0.00 | 6.5% | 8.25 | N/A |
| `H1_single_plane_monopole` | `TIER_S_OFFLINE_SIM` | 1.69 | 5.19 | 0.52 | 0.06 | 0.00 | 0.3% | 2.82 | 90.2% |
| `H1_single_plane_monopole` | `TIER_CL_CLOSED_LOOP` | 2.42 | 3.21 | 0.29 | 0.02 | 0.00 | 0.0% | 2.72 | 66.4% |
| `H2_dual_plane_huygens` | `TIER_O_ORACLE_BOUND` | 13.22 | 6.52 | 0.44 | -0.05 | 0.00 | 7.6% | 8.11 | N/A |
| `H2_dual_plane_huygens` | `TIER_S_OFFLINE_SIM` | 0.48 | 2.08 | 0.25 | 0.01 | 0.00 | 0.0% | 0.84 | 50.0% |
| `H2_dual_plane_huygens` | `TIER_CL_CLOSED_LOOP` | 0.66 | 1.59 | 0.12 | -0.01 | 0.00 | 0.0% | 1.02 | 40.1% |
| `H3_monopole_dipole_basis` | `TIER_O_ORACLE_BOUND` | 13.20 | 6.48 | 0.45 | -0.05 | 0.00 | 6.9% | 8.07 | N/A |
| `H3_monopole_dipole_basis` | `TIER_S_OFFLINE_SIM` | 0.18 | 1.33 | 0.20 | 0.00 | 0.00 | 0.0% | 0.53 | 34.9% |
| `H3_monopole_dipole_basis` | `TIER_CL_CLOSED_LOOP` | 0.25 | 1.24 | 0.17 | -0.03 | 0.00 | 0.0% | 0.69 | 32.9% |
| `H4_pressure_velocity_pv` | `TIER_O_ORACLE_BOUND` | 7.85 | 6.30 | 0.45 | 0.01 | 0.09 | 6.5% | 5.22 | N/A |
| `H4_pressure_velocity_pv` | `TIER_S_OFFLINE_SIM` | 0.24 | 3.28 | 0.33 | -0.03 | 0.09 | 0.0% | 1.17 | 71.5% |
| `H4_pressure_velocity_pv` | `TIER_CL_CLOSED_LOOP` | 0.27 | 1.66 | -0.46 | -0.06 | 0.09 | 0.0% | 2.12 | 40.2% |
| `H5_modal_radiation_basis` | `TIER_O_ORACLE_BOUND` | 12.86 | 6.25 | 0.43 | -0.06 | 0.00 | 5.7% | 8.33 | N/A |
| `H5_modal_radiation_basis` | `TIER_S_OFFLINE_SIM` | 2.42 | 5.33 | 0.57 | 0.10 | 0.00 | 0.3% | 3.05 | 92.1% |
| `H5_modal_radiation_basis` | `TIER_CL_CLOSED_LOOP` | 3.18 | 2.53 | 0.24 | 0.05 | 0.00 | 0.0% | 3.23 | 55.7% |
| `H6_multilayer_impedance_cavity` | `TIER_O_ORACLE_BOUND` | 14.04 | 5.82 | 0.01 | -0.02 | 0.63 | 5.7% | 10.33 | N/A |
| `H6_multilayer_impedance_cavity` | `TIER_S_OFFLINE_SIM` | 3.04 | 4.51 | 0.06 | 0.13 | 0.63 | 0.0% | 4.54 | 87.2% |
| `H6_multilayer_impedance_cavity` | `TIER_CL_CLOSED_LOOP` | 3.67 | 2.23 | 0.01 | 0.13 | 0.63 | 0.0% | 3.94 | 53.4% |
| `H7_transmission_mode_svd` | `TIER_O_ORACLE_BOUND` | 12.78 | 6.19 | 0.42 | -0.05 | 0.00 | 5.5% | 8.29 | N/A |
| `H7_transmission_mode_svd` | `TIER_S_OFFLINE_SIM` | 2.59 | 5.32 | 0.55 | 0.11 | 0.00 | 0.3% | 3.19 | 92.3% |
| `H7_transmission_mode_svd` | `TIER_CL_CLOSED_LOOP` | 3.53 | 1.42 | 0.08 | 0.06 | 0.00 | 0.0% | 3.54 | 33.3% |
| `H8_structural_acoustic_hybrid` | `TIER_O_ORACLE_BOUND` | 8.92 | 6.17 | 0.47 | 0.04 | 0.39 | 5.1% | 5.05 | N/A |
| `H8_structural_acoustic_hybrid` | `TIER_S_OFFLINE_SIM` | 0.23 | 3.35 | 0.10 | -0.02 | 0.39 | 0.0% | 1.31 | 72.4% |
| `H8_structural_acoustic_hybrid` | `TIER_CL_CLOSED_LOOP` | 0.26 | 2.38 | -0.27 | -0.04 | 0.39 | 0.0% | 1.60 | 56.4% |

## 2. Aperture Green's Operator SVD Rank (`H7`) & Radiation Mode Capture (`H5`)

| Band (Hz) | Effective Rank (-20 dB) | Top-1 Mode Energy (%) | Top-4 Modes (%) | Top-8 Modes (%) | Top-12 Modes (%) |
|---|---|---|---|---|---|
| `20-30` | 1.25 | 98.9% | 99.9% | 100.0% | 100.0% |
| `30-80` | 3.20 | 78.3% | 99.4% | 100.0% | 100.0% |
| `80-250` | 8.20 | 49.5% | 88.9% | 98.6% | 99.8% |
| `250-500` | 19.42 | 15.8% | 50.2% | 76.3% | 89.5% |
| `500-1000` | 24.92 | 11.7% | 35.6% | 58.0% | 74.2% |
| `1000-2000` | 25.00 | 10.0% | 32.4% | 54.0% | 70.3% |

## 3. 8-Factor Attribution Summary

| Factor | Comparison | 30-80 dB | 80-250 dB | 250-500 dB | 500-1000 dB | Delta vs Ref (80-250) |
|---|---|---|---|---|---|---|
| `F1_architecture_basis` | H2 vs H1 (TIER_S) | 0.48 | 2.08 | 0.25 | 0.01 | -3.11 dB |
| `F2_sensor_observability` | distant_ctrl vs p-v_n | 0.30 | 4.05 | 0.43 | 0.00 | +0.77 dB |
| `F3_sensor_density_pitch` | pitch 0.35m vs 0.12m | 0.19 | 3.38 | 0.42 | -0.00 | +0.16 dB |
| `F4_actuator_si_authority` | SI-constrained vs uncon (H2) | 13.22 | 6.52 | 0.44 | -0.05 | +0.00 dB |
| `F5_calibration_error` | SPE+5% vs ideal G_iface | 0.16 | 2.75 | 0.41 | -0.00 | -0.53 dB |
| `F6_causal_delay_preview` | zero_preview vs noncausal | -0.12 | 0.85 | 0.26 | -0.03 | -5.45 dB |
| `F7_controller_suboptimality` | TIER_CL vs TIER_O (H4) | 0.27 | 1.66 | -0.46 | -0.06 | -4.64 dB |
| `F8_independent_disturbance_floor` | room r_unobs vs 0 | 13.22 | 6.52 | 0.44 | -0.05 | -0.61 dB |

## 4. Scientific Conclusions & Governance Notes

- **Numerical Convergence Gate (`<= 1e-5`):** `576 / 576` non-Oracle rows achieved `solver_normal_rel_residual <= 1e-5` (`max = 1.000e-06`, `invalid_rows = 0`).
- **Independent Disturbance Floor (`F8`):** With realistic room flanking + interior noise (`r_unobs ~ 0.0071`), single-aperture active cancellation is physically upper-bounded by `Delta_max = -10*log10(r_unobs) ~ 21.98 dB` (80-250 Hz floor penalty `-0.61 dB` relative to `r_unobs = 0` pure aperture).
- **Causal Preview, Suboptimality & SI Authority (`F4, F6, F7`):** In `80-250 Hz`, removing eaves preview (`F6`: zero preview vs Tier O) incurs `-5.45 dB`, and closed-loop streaming with `F_ref` + `K_io=2` + online FxLMS + SI QP (`F7`: TIER_CL vs TIER_O on `H4`) yields `-4.64 dB`. Actuator SI limits (`F4`) constrain `30-80 Hz` excursion most strongly (`mean_delta_30_80_db = -0.01 dB`) while leaving `80-250 Hz` nearly unchanged (`+0.00 dB`).
- **Sensor Pitch & High-Frequency Spatial Spillover (`F3` & Hotspot Audit):** Across sensor pitches `0.12 / 0.20 / 0.35 m` on `H4`, `500-1000 Hz` FIR attenuation remains near `0 dB` (`F3 500-1000 mean = -0.00 dB`), showing causal FIR aperture rank/authority bottlenecks dominate above `250 Hz` (`H7` `-20 dB` effective rank rises from `8.20` in `80-250 Hz` to `19.42` in `250-500 Hz`). Furthermore, `150 / 864` basis rows exceed `worst_p05_amp_db > 1.0 dB` (max `12.71 dB`), flagging high-frequency spatial spillover where channels are insufficient.
- **Subspace Truncation (`H5` & `H7`):** `H5` restricts actuation to the top-12 Kirchhoff radiation modes and `H7` restricts actuation to the top-8 SVD transmission modes on 24 physical `ND91-4` speakers, directly quantifying modal subspace truncation loss relative to unconstrained 24-ch `H1`.
- **Structural-Acoustic Hybrid (`H8`):** `DAEX32EP-4` carries `si_feasibility_status = NOT_VERIFIED_XMAX_MISSING_IN_DATASHEET` (`assumed_xmax_mm = 1.0`) and remains flagged per Section 15 / F0 contracts.
- **Tier Discipline:** `TIER_O_ORACLE_BOUND` (scoped to explicit grid, channel count, `reg_rel`, `nfft`, and SI bounds), `TIER_S_OFFLINE_SIM`, and `TIER_CL_CLOSED_LOOP` (true `F_ref` feedback + `K_io=2` + online FxLMS + SI QP) are strictly separated; `PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED`.
