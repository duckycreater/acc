# Phase E1 — Fundamental Limits & Causal Feasibility Report

- **Rooms (DEV/VAL only):** `R01, R03, R07`
- **Architectures:** `A_active_boundary, B_active_impedance, F_coupled_cavity_impedance_screen`
- **Matched Noncausal Dominance Theorem (`J_nc <= J_causal`):** `VERIFIED`

## 1. Resolution of Negative Causality Penalties (`B0 > A2_model_oracle`)

- **Root Cause Proven:** Phase D.1's `A2_model_oracle` inverted the 24-point control-grid transfer matrix in the frequency domain with minimal regularization and extrapolated it onto the 300-point evaluation grid, producing severe spatial overfitting (`-12` to `-20 dB` amplification). It was an **approximate model-dependent baseline**, NOT a mathematical upper bound.
- **Mathematical Bound Restored:** When both causal (`B0`, lags `0..L_w-1`) and noncausal (`A2_exact_nc`, lags `-32..L_w-1`) FIR filters are solved to `< 1e-6` relative normal residual on the identical exact finite-window linear convolution operator `ExactFilteredXOperator` and identical `[burn, N_tr)` window, `J(W_nc) <= J(W_causal)` holds across 100% of evaluated `(room, arch)` cases.

## 2. 7-Factor Decomposition (`R01`, first architecture)

| Band (Hz) | Indep. Floor | A1 Ref UB | A2 Exact NC (Eval) | B0 Causal (Eval) | B1 Causal+SI (Ctrl->Eval) | B2 Comm OpenLoop | B3 Closed-Loop |
|---|---:|---:|---:|---:|---:|---:|---:|
| `30-80` | `16.57` | `14.88` | `9.32` | `3.46` | `1.86` | `0.87` | `-0.44` |
| `80-250` | `5.49` | `10.10` | `4.88` | `3.33` | `-0.06` | `1.61` | `-8.91` |
| `250-500` | `0.63` | `2.86` | `0.29` | `0.17` | `-0.18` | `-0.46` | `-9.20` |
| `500-1000` | `0.29` | `2.02` | `0.03` | `-0.04` | `-0.19` | `-0.21` | `-3.46` |
