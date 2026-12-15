# Phase E3 — Multiscale Multiphysics Validation Report

- **All 6 Multiscale Tiers Verified:** `FAIL`
- **Scope Disclaimer:** Cross-solver agreement (1D analytical, 3D modal, 2D FD, 2D `skfem` FEM) constitutes numerical verification ONLY and does NOT substitute for experimental hardware validation.
- **Tier 1 (1D Analytical & FD):** Max energy conservation error `|R|^2 + |T|^2 + alpha - 1` = `4.44e-16`; empirical 1D FD convergence order = **`2.007`** (2nd order verified).
- **Tier 2 (3D Modal Solver):** `251` 3D eigenmodes <= 350 Hz; exact Green's reciprocity error = `0.00e+00`.
- **Tiers 3–4 (2D FEM vs 2D FD Mesh Refinement on `R03`):** At finest mesh `h = 0.04 m`, flux diff = `0.0980 dB`, `T_if` diff = `0.1800 dB`, reciprocity `< 1e-14`, OFF-state passivity `True`.

## Tiers 5–6: End-to-End Interface Physics Propagation to Closed-Loop Evaluator

| Arch | FEM DOFs | FEM Passive Flux Red (dB) | Passivity | Pre-Arrival Ratio | Uncoupled 80–250 (dB) | FEM-Coupled 80–250 (dB) | Delta (dB) |
|---|---:|---:|:---:|---:|---:|---:|---:|
| `B_active_impedance` | 6035 | `5.308` | `PASS` | `1.96e-07` | `3.93` | `-0.00` | `-3.93` |
| `F_coupled_cavity_impedance_screen` | 6035 | `5.308` | `PASS` | `1.04e-06` | `3.24` | `1.00` | `-2.24` |
| `G_hierarchical_local_global` | 6035 | `5.308` | `PASS` | `1.72e-04` | `3.98` | `1.29` | `-2.69` |
| `H_hybrid_impedance_interior_trim` | 6035 | `5.308` | `PASS` | `1.72e-04` | `1.07` | `-0.55` | `-1.62` |
