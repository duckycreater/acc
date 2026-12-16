# AAS-Bar V5.0 Phase F — EXP-03 Report: Matched Transmission-First vs Room-Field-First Architectures `A–F`

- **Protocol Version:** `v5.0_exp03_rev2`
- **Rooms Evaluated (`PF_DEV` + `PF_VAL`):** `PF_DEV_01, PF_DEV_02, PF_DEV_03, PF_DEV_04, PF_VAL_01, PF_VAL_02`
- **Split Isolation:** `YA01–YA06` untouched (`True`); `PF_FINAL` & `PF_RESERVE` untouched (`True`)
- **M1 Stage Gate Overall Decision:** **`GO_TO_M2_F1_F3_WITH_SECTION_15_CONSTRAINTS`**
- **Authorized F1–F2 Pure-Aperture:** `Arch_C_single_plane_tx_first, Arch_D_dual_plane_huygens_tx_first`
- **Authorized F3–F4 Multi-Surface/Hybrid:** `Arch_E_hybrid_tx_plus_lf_trim, Arch_F_multisurface_volumetric_hybrid`
- **Pruned Architectures:** `Arch_A_boundary_field_first, Arch_B_impedance_field_first`
- **Host RAM:** peak RSS = `1.795 GB`, wall time = `1926.661 s`

## 1. Matched Performance Across Architectures `A–F` (`80-250 Hz` & Multi-Band `R5 TIER_CL`)

| Architecture | R1 Tier O (80-250) | R1 Tier S (80-250) | R2 Ext-Only | R3 Ext+Iface | R4 Ext+Iface+Int | R5 CL (30-80 / 80-250 / 250-500 / 500-1000) | Max P05 Amp | Sec-15 Verdict |
|---|---:|---:|---:|---:|---:|---|---:|---|
| `Arch_A_boundary_field_first` | 5.94 | 5.15 | 5.15 | 5.15 | 5.15 | 4.73 / 4.17 / 0.09 / 0.14 | 2.94 | `PIVOT_ARCHITECTURE` |
| `Arch_B_impedance_field_first` | 6.30 | 5.07 | 5.07 | 5.07 | 5.07 | 0.72 / 4.73 / 0.35 / -0.00 | 1.97 | `PIVOT_ARCHITECTURE` |
| `Arch_C_single_plane_tx_first` | 6.30 | 3.50 | 5.07 | 3.50 | 3.50 | 0.30 / 1.87 / -0.46 / -0.07 | 2.07 | `CONDITIONAL_FEASIBILITY` |
| `Arch_D_dual_plane_huygens_tx_first` | 6.52 | 2.20 | 5.45 | 2.20 | 2.20 | 0.65 / 1.70 / 0.07 / 0.00 | 1.00 | `GO` |
| `Arch_E_hybrid_tx_plus_lf_trim` | 6.49 | 3.92 | 4.84 | 3.50 | 3.92 | 1.21 / 3.15 / -0.06 / -0.14 | 2.74 | `INSUFFICIENT_OBSERVABILITY` |
| `Arch_F_multisurface_volumetric_hybrid` | 6.58 | 3.91 | 4.87 | 3.69 | 3.91 | 1.44 / 3.23 / -0.15 / -0.17 | 2.94 | `INSUFFICIENT_OBSERVABILITY` |

## 2. Numerical Convergence, Spatial Safety & Tier Separation

- **Convergence Gate (`<= 1e-5`):** `1080 / 1080` non-Oracle rows achieved `solver_normal_rel_residual <= 1e-5` (`max = 1.000e-06`, `invalid_rows = 0`).
- **Hotspot Tail Audit:** `209 / 1296` rows exceed `worst_p05_amp_db > 1.0 dB` (max `9.71 dB`).
- **Tier Separation:** `R1..R4` causal runs are `TIER_S_OFFLINE_SIM` (full `[0, N)` SI check); `R5` is `TIER_CL_CLOSED_LOOP` (physical `F_ref` feedback, commissioned `F_hat` residual, `k_io_cl=2` streaming delay, online leaky FxLMS, and per-sample causal SI QP over `[0, N)`).
