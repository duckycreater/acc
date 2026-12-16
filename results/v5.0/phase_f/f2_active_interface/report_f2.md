# AAS-Bar V5.0 Phase F — F2 Report: Complete Active Interface

- **Multiscale Chain Contract:** `passed=True` (`FEM vs FD max diff = 0.41044 dB <= 0.5`, `1D passivity err = 4.44e-16`, `reciprocity = 1.02e-14`, `causal pre-arrival = 2.54e-09`)
- **Ideal vs Causal vs 25.0 dB Gate:** Ideal TIER_O max band mean = `28.34 dB`; Causal TIER_S max band mean = `5.41 dB`; Interface `w_out` causal suppression = `{'F2_L1_local_pv_cell': 0.53, 'F2_L1_L2_aperture_mode_coord': 1.157, 'F2_L1_L2_L3_hierarchical': 1.185}` dB
- **Convergence Gate:** `432 / 432` PASS (`max_res = 1.000e-06`)
- **Full-Spectrum (`20-2000 Hz`) Max Hotspot Amplification:** `27.15 dB` (summary `max_hotspot_amp_db` across all bands including `1000-2000 Hz`; table shows `30-1000 Hz` max).

| Layer | Tier | 30-80 dB | 80-250 dB | 250-500 dB | 500-1000 dB | Max Hotspot Amp (30-1000 Hz, dB) |
|---|---|---|---|---|---|---|
| `F2_L1_local_pv_cell` | `TIER_O_ORACLE_BOUND` | 10.33 | 13.84 | 3.97 | 1.21 | 14.38 |
| `F2_L1_local_pv_cell` | `TIER_S_OFFLINE_SIM` | 0.24 | 4.76 | 2.45 | 0.03 | 5.31 |
| `F2_L1_local_pv_cell` | `TIER_CL_CLOSED_LOOP` | 0.28 | 4.56 | 1.11 | -0.29 | 6.08 |
| `F2_L1_L2_aperture_mode_coord` | `TIER_O_ORACLE_BOUND` | 24.73 | 16.00 | 5.48 | 4.18 | 9.43 |
| `F2_L1_L2_aperture_mode_coord` | `TIER_S_OFFLINE_SIM` | 0.45 | 5.13 | 2.36 | 0.17 | 4.04 |
| `F2_L1_L2_aperture_mode_coord` | `TIER_CL_CLOSED_LOOP` | 0.49 | 4.81 | 1.85 | -0.05 | 4.44 |
| `F2_L1_L2_L3_hierarchical` | `TIER_O_ORACLE_BOUND` | 28.34 | 17.21 | 5.53 | 4.15 | 9.42 |
| `F2_L1_L2_L3_hierarchical` | `TIER_S_OFFLINE_SIM` | 0.52 | 5.41 | 2.23 | 0.16 | 4.24 |
| `F2_L1_L2_L3_hierarchical` | `TIER_CL_CLOSED_LOOP` | 0.56 | 5.05 | 1.76 | -0.06 | 4.63 |
