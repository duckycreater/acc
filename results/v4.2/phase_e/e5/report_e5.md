# Phase E5 — Advanced Distributed Control Report

- **Matched Plant:** `R03`, `G_hierarchical_local_global` (`24 ch`: 18 ND65-4 local impedance cells + 6 ND91-4 global drivers), commissioned via `M3_multisine_bayesian_rir` (zero truth access).
- **ML Residual Probe Decision:** Net incremental gain after 1.0 ms latency penalty = `-0.329 dB` -> **`REJECTED (no net benefit after latency/robustness penalty)`**.

| Controller | Extra Lat (ms) | 30–80 | 80–250 | 250–500 | 500–1000 | Broadband Active | Worst P05 | SI OK |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `C1_local_impedance_pv` | `0.00` | `0.42` | `2.56` | `-0.39` | `-0.04` | `0.03` | `1.09` | `PASS` |
| `C2_centralized_mimo_fir` | `0.00` | `2.64` | `2.54` | `-0.47` | `-0.04` | `0.10` | `1.20` | `PASS` |
| `C3_decentralized_block_mimo` | `0.00` | `0.34` | `2.41` | `-0.09` | `-0.01` | `0.11` | `0.20` | `PASS` |
| `C4_hierarchical_local_global` | `0.00` | `1.57` | `1.92` | `-1.07` | `-0.28` | `-0.19` | `2.02` | `PASS` |
| `C5_robust_hinf_minimax` | `0.00` | `2.30` | `1.97` | `-0.37` | `-0.03` | `0.07` | `0.89` | `PASS` |
| `C6_constrained_mpc` | `0.25` | `1.79` | `1.91` | `-0.41` | `-0.03` | `0.06` | `1.15` | `PASS` |
| `C7_multirate_hybrid_ff_fb` | `0.00` | `1.62` | `2.00` | `-1.07` | `-0.28` | `-0.19` | `2.04` | `PASS` |
| `C8_admm_consensus_distributed` | `0.25` | `0.82` | `-4.79` | `-0.40` | `-0.07` | `-0.53` | `6.21` | `PASS` |
| `C9_ml_residual_probe` | `1.00` | `1.52` | `-0.64` | `-1.21` | `-0.29` | `-0.52` | `2.12` | `PASS` |
| `C10_transmission_first_colocated_iface` | `0.00` | `2.39` | `3.15` | `0.27` | `-0.06` | `0.26` | `0.21` | `PASS` |
