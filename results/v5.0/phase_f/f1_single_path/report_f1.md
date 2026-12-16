# AAS-Bar V5.0 Phase F — F1 Report: Single-Path Breakthrough (`r_unobs = 0`)

- **Rooms Evaluated:** `PF_DEV_01, PF_DEV_02, PF_DEV_03, PF_DEV_04, PF_DEV_05, PF_DEV_06, PF_VAL_01, PF_VAL_02, PF_VAL_03, PF_VAL_04, PF_VAL_05, PF_VAL_06` (`12` rooms)
- **F1 Verdict:** `CAUSALITY_AND_AUTHORITY_LIMITED` (`Section 15: INSUFFICIENT_CONTROLLABILITY, CAUSALITY_LIMITED, ACTUATOR_AUTHORITY_LIMITED`)
- **Ideal vs Causal vs 30.0 dB Gate:** Ideal TIER_O max band mean = `27.19 dB` (`met=False`); Causal TIER_S max band mean = `8.03 dB` (`met=False`)
- **Net Power Flux & Stability:** `net_power_flux_reduction_100pct = False`, `max_unstable_modes = 0`
- **Convergence Gate:** `576 / 576` PASS (`max_res = 9.450e-06`)

| Config | Tier | 30-80 dB | 80-250 dB | 250-500 dB | 500-1000 dB |
|---|---|---|---|---|---|
| `F1_L1_archC_24ch_si` | `TIER_O_ORACLE_BOUND` | 10.33 | 13.84 | 3.97 | 1.21 |
| `F1_L1_archC_24ch_si` | `TIER_S_OFFLINE_SIM` | 0.24 | 4.76 | 2.45 | 0.03 |
| `F1_L1_archC_24ch_si` | `TIER_CL_CLOSED_LOOP` | 0.28 | 4.56 | 1.11 | -0.29 |
| `F1_L2_archD_32ch_si` | `TIER_O_ORACLE_BOUND` | 25.59 | 15.81 | 5.65 | 4.09 |
| `F1_L2_archD_32ch_si` | `TIER_S_OFFLINE_SIM` | 0.54 | 3.16 | 1.21 | 0.26 |
| `F1_L2_archD_32ch_si` | `TIER_CL_CLOSED_LOOP` | 0.67 | 2.95 | 0.81 | 0.08 |
| `F1_L3_dense_48ch_si` | `TIER_O_ORACLE_BOUND` | 26.44 | 16.50 | 5.75 | 4.21 |
| `F1_L3_dense_48ch_si` | `TIER_S_OFFLINE_SIM` | 1.86 | 8.03 | 2.56 | 0.39 |
| `F1_L3_dense_48ch_si` | `TIER_CL_CLOSED_LOOP` | 2.06 | 6.89 | 1.87 | 0.12 |
| `F1_L4_dense_96ch_si` | `TIER_O_ORACLE_BOUND` | 27.06 | 17.16 | 6.01 | 4.40 |
| `F1_L4_dense_96ch_si` | `TIER_S_OFFLINE_SIM` | 3.27 | 7.39 | 2.27 | -0.42 |
| `F1_L4_dense_96ch_si` | `TIER_CL_CLOSED_LOOP` | 3.58 | 6.07 | 1.60 | -0.56 |
| `F1_L4_dense_96ch_uncon` | `TIER_O_ORACLE_BOUND` | 27.19 | 17.16 | 6.00 | 4.39 |
