# Phase E4 — Joint Physical & Computational Pareto Optimization Report

- **Total Screened Configurations:** `24` (`20` Mechanically Realizable `<= 64 ch`, `3` Research-Only Upper Bounds `> 128 ch`).
- **Pareto-Optimal Realizable IDs:** `E4_03, E4_01, E4_11, E4_21`

| ID | Arch | Ch | Refs | L_w | Tier | Cost Index | FG MMACS/s | 30–80 | 80–250 | 250–500 | 500–1000 | Mean 4-Band | Worst P05 |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E4_01` | `A_active_boundary` | 16 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `1131` | `24.6` | `2.93` | `3.66` | `-0.23` | `-0.35` | **`1.50`** | `0.96` |
| `E4_02` | `A_active_boundary` | 32 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `1963` | `49.1` | `3.15` | `2.17` | `-1.36` | `-1.10` | **`0.71`** | `3.38` |
| `E4_03` | `B_active_impedance` | 16 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `948` | `24.6` | `0.89` | `4.79` | `-0.21` | `-0.31` | **`1.29`** | `0.85` |
| `E4_04` | `B_active_impedance` | 32 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `1597` | `49.1` | `0.95` | `3.96` | `-1.33` | `-0.94` | **`0.66`** | `3.26` |
| `E4_05` | `B_active_impedance` | 64 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `2886` | `98.3` | `0.92` | `2.69` | `-2.25` | `-2.74` | **`-0.34`** | `5.16` |
| `E4_06` | `D_active_cavity` | 16 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `1292` | `24.6` | `3.36` | `1.89` | `-0.69` | `-0.33` | **`1.06`** | `4.35` |
| `E4_07` | `E_volumetric_mimo` | 16 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `1269` | `24.6` | `2.18` | `2.49` | `-0.22` | `-0.16` | **`1.07`** | `0.52` |
| `E4_08` | `E_volumetric_mimo` | 32 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `2110` | `49.1` | `2.10` | `2.60` | `-1.61` | `-0.70` | **`0.60`** | `2.92` |
| `E4_09` | `F_coupled_cavity_impedance_screen` | 32 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `1753` | `49.1` | `5.93` | `2.89` | `-0.92` | `-0.60` | **`1.82`** | `3.39` |
| `E4_10` | `F_coupled_cavity_impedance_screen` | 64 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `3051` | `98.3` | `7.24` | `3.03` | `-3.18` | `-2.24` | **`1.21`** | `7.03` |
| `E4_11` | `G_hierarchical_local_global` | 24 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `1277` | `36.9` | `4.41` | `3.98` | `-0.52` | `-0.61` | **`1.81`** | `1.56` |
| `E4_12` | `G_hierarchical_local_global` | 48 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `2246` | `73.7` | `5.70` | `2.02` | `-2.08` | `-2.15` | **`0.88`** | `4.88` |
| `E4_13` | `G_hierarchical_local_global` | 64 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `2886` | `98.3` | `6.70` | `2.77` | `-2.66` | `-2.58` | **`1.06`** | `6.01` |
| `E4_14` | `H_hybrid_impedance_interior_trim` | 24 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `1397` | `36.9` | `2.93` | `3.44` | `-0.58` | `-0.58` | **`1.30`** | `1.59` |
| `E4_15` | `H_hybrid_impedance_interior_trim` | 48 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `2366` | `73.7` | `3.49` | `3.09` | `-1.71` | `-2.12` | **`0.69`** | `3.85` |
| `E4_16` | `H_hybrid_impedance_interior_trim` | 64 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `3006` | `98.3` | `3.45` | `2.74` | `-2.41` | `-2.93` | **`0.21`** | `5.17` |
| `E4_17` | `H_hybrid_impedance_interior_trim` | 128 | 6 | 48 | `HIGH_CHANNEL_PROTOTYPE` | `5584` | `147.5` | `2.86` | `2.13` | `-2.58` | `-2.80` | **`-0.10`** | `4.84` |
| `E4_18` | `I_coplanar_huygens_metasurface` | 24 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `1565` | `36.9` | `4.12` | `5.91` | `0.48` | `0.15` | **`2.67`** | `0.00` |
| `E4_19` | `I_coplanar_huygens_metasurface` | 36 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `2198` | `55.3` | `5.33` | `6.03` | `0.49` | `0.15` | **`3.00`** | `0.00` |
| `E4_20` | `I_coplanar_huygens_metasurface` | 48 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `2822` | `73.7` | `5.50` | `5.95` | `0.49` | `0.14` | **`3.02`** | `0.00` |
| `E4_21` | `I_coplanar_huygens_metasurface` | 24 | 6 | 64 | `MECHANICALLY_REALIZABLE` | `1565` | `36.9` | `4.19` | `8.40` | `4.13` | `2.52` | **`4.81`** | `0.00` |
| `E4_22` | `G_hierarchical_local_global` | 144 | 6 | 48 | `RESEARCH_ONLY_UPPER_BOUND` | `6095` | `165.9` | `5.41` | `3.93` | `-1.52` | `-2.25` | **`1.39`** | `4.09` |
| `E4_23` | `H_hybrid_impedance_interior_trim` | 160 | 6 | 48 | `RESEARCH_ONLY_UPPER_BOUND` | `6873` | `184.3` | `2.79` | `1.44` | `-3.37` | `-3.00` | **`-0.53`** | `5.48` |
| `E4_24` | `I_coplanar_huygens_metasurface` | 144 | 6 | 48 | `RESEARCH_ONLY_UPPER_BOUND` | `7823` | `165.9` | `5.41` | `5.70` | `0.43` | `0.13` | **`2.92`** | `0.00` |
