# AAS-Bar V5.0 Phase F — F3 Report: Multi-Surface Disturbance Control & Desired Sound

- **Rooms Evaluated:** `PF_DEV_01, PF_DEV_02, PF_DEV_03, PF_DEV_04, PF_DEV_05, PF_DEV_06, PF_VAL_01, PF_VAL_02, PF_VAL_03, PF_VAL_04, PF_VAL_05, PF_VAL_06` (`12` rooms)
- **Unobservable Floor Law Max Residual:** `0.0000 dB` across `r_unobs in {0.001..0.10}`
- **Desired-Sound Preservation (all architectures):** max `|dL_des| <= 0.0008 dB` (`<= 1.0 dB`), max `NMSE <= -40.44 dB` (`<= -20 dB`), min `speech preservation = 99.99%` (`>= 95%`)
- **Convergence Gate:** `432 / 432` PASS (`max_res = 7.650e-06`)

| Architecture | Tier | 30-80 dB | 80-250 dB | 250-500 dB | 500-1000 dB | Flank Atten (S) | Int Atten (S) |
|---|---|---|---|---|---|---|---|
| `F3_single_aperture_archD` | `TIER_O_ORACLE_BOUND` | 20.79 | 14.12 | 5.11 | 4.12 | 0.00 | 0.00 |
| `F3_single_aperture_archD` | `TIER_S_OFFLINE_SIM` | 0.54 | 3.13 | 1.15 | 0.26 | 0.00 | 0.00 |
| `F3_single_aperture_archD` | `TIER_CL_CLOSED_LOOP` | 0.67 | 2.92 | 0.77 | 0.09 | 0.00 | 0.00 |
| `F3_archE_tx_plus_lf_trim` | `TIER_O_ORACLE_BOUND` | 21.43 | 15.14 | 5.15 | 4.15 | 0.00 | 0.00 |
| `F3_archE_tx_plus_lf_trim` | `TIER_S_OFFLINE_SIM` | 0.59 | 3.23 | 1.05 | 0.14 | 0.00 | 0.00 |
| `F3_archE_tx_plus_lf_trim` | `TIER_CL_CLOSED_LOOP` | 0.71 | 3.04 | 0.69 | -0.01 | 0.00 | 0.00 |
| `F3_archF_multisurface_observed` | `TIER_O_ORACLE_BOUND` | 21.47 | 15.43 | 5.18 | 4.17 | 0.00 | 0.00 |
| `F3_archF_multisurface_observed` | `TIER_S_OFFLINE_SIM` | 5.11 | 7.21 | 3.82 | 1.48 | -1.81 | -1.59 |
| `F3_archF_multisurface_observed` | `TIER_CL_CLOSED_LOOP` | 5.67 | 5.99 | 2.55 | 1.17 | 0.00 | 0.00 |
