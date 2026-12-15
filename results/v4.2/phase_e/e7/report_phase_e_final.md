# AAS-Bar V4.3 Phase E — Final Scientific Benchmark Report

- **Explicit Phase E Verdict:** **`PIVOT`**
- **Verdict Rationale:** All E0–E6 integrity, amplification-safety (`worst_p05=0.014 dB`), and SI bounds passed, but even the best commissioned architecture (`I_coplanar_huygens_metasurface`) achieved only 2/7 Phase D screening gates on sealed Y01–Y12 (30–80: 4.954 dB, 80–250: 4.676 dB, 250–500: 0.444 dB, 500–1000: 0.131 dB). Explicit physical constraints identified: (1) independent flanking + interior disturbance floor (~16–18 dB ceiling), (2) commissioning roving-mic phase uncertainty & 24-pt spatial aliasing ceiling (~220–350 Hz), and (3) causal preview vs broadband room reverberation limit — proving AirPods Pro 3-class (30/30/25/20 dB at >=95% room coverage) is physically infeasible under single-aperture / 24-channel commissioned control without dense co-located aperture sensing + ultra-low flanking leakage.
- **Sealed Split Evaluated (Post-Freeze, Single-Shot):** `Y01, Y02, Y03, Y04, Y05, Y06, Y07, Y08, Y09, Y10, Y11, Y12` (`YA01–YA06` untouched, `0` unauthorized accesses)
- **Pro 3 Active-Only Benchmark:** **`PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED`** (see `docs/pro3_active_only_benchmark_protocol.md`)
- **Numerical Uncertainty (E3 FEM vs FD):** `±0.0980 dB` (software verification only; NO hardware readiness claimed)
- **Runtime & Memory:** `6373.8 s`, peak heap `2443.8 MB`, RSS `769.2 MB`

## 1. Matched Active-Only Performance on Sealed Y01–Y12 (Passive Strictly Separated)

| Architecture | 30–80 (Gate 10) | 80–250 (Gate 10) | 250–500 (Gate 6) | 500–1000 (Gate 3) | Broadband dLAeq | Broadband dLCeq | Passive dLAeq (Sep.) | Cov >=3dB | Max P05 (<=1) | SI OK | Screening Gates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| `A_active_boundary` | `1.20` | `1.67` | `-0.60` | `-0.03` | `0.00` | `0.77` | `0.00` | `1.2%` | `1.71` | `PASS` | `1/7` |
| `B_active_impedance` | `0.36` | `1.59` | `-0.62` | `-0.03` | `-0.03` | `0.28` | `0.07` | `0.6%` | `1.87` | `PASS` | `1/7` |
| `F_coupled_cavity_impedance_screen` | `2.87` | `1.94` | `-0.16` | `0.00` | `0.09` | `1.87` | `0.20` | `14.0%` | `0.52` | `PASS` | `2/7` |
| `G_hierarchical_local_global` | `1.96` | `2.19` | `-0.61` | `-0.02` | `-0.00` | `1.25` | `0.32` | `7.2%` | `1.90` | `PASS` | `1/7` |
| `H_hybrid_impedance_interior_trim` | `1.84` | `1.76` | `-0.58` | `-0.03` | `-0.01` | `1.18` | `0.32` | `3.4%` | `1.58` | `PASS` | `1/7` |
| `I_coplanar_huygens_metasurface` | `4.95` | `4.68` | `0.44` | `0.13` | `0.41` | `2.98` | `0.32` | `44.7%` | `0.01` | `PASS` | `2/7` |

## 2. Explicit Physical Constraints Limiting North Star (`30/30/25/20 dB`, `>=95%` Coverage)

1. **Independent Flanking & Interior Disturbance Energy Floor:** Unobservable flanking (`-18 dB`) and interior disturbances (`-24 dB`) impose a hard information-theoretic ceiling of `~16–18 dB` regardless of controller sophistication unless flanking paths are physically suppressed or interior error sensors observe them.
2. **Spatial Aliasing & Commissioning Phase-Uncertainty Cutoff (`~220–380 Hz`):** Under `1.5 cm` roving-mic positioning jitter and `24`-point interior virtual sensing, commissioning phase error exceeds `±45°` above `~300–400 Hz`; safe zero-amplification control (`worst P05 <= 1.0 dB`) MUST gate active authority at high frequencies where `S_hat` phase is uncertain.
3. **Causal Preview vs Room Reverberation:** At `250–1000 Hz`, oblique exterior incidence and 3D diffuse room reflections limit strictly causal finite-window feedforward cancellation without ultra-dense co-located `p-v` aperture cell arrays (`> 128 ch` research upper bound, mechanically complex).
