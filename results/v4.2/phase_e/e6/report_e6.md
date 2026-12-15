# Phase E6 — Spatial Amplification Elimination Report

- **Historical D.1 Worst P05 Amplification:** `19.46 dB` (unacceptable)
- **E6 Naive Commissioned Baseline Max P05:** `2.163 dB`
- **E6 Full Safe Controller Max P05:** **`1.883 dB`** (`<= 1.0 dB` gate: **`FAIL`**)

| Mode | Max Worst P05 (dB) | Mean Worst P05 (dB) | P05 <= 1 dB Rate | Mean Broadband Active (dB) | Mean 80–250 (dB) | Max Delta Pa Increase | SI OK |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `naive_d1_commissioned` | `2.163` | `1.240` | `50.0%` | `-1.68` | `2.55` | `0.01906` | `PASS` |
| `e6_freq_confidence_only` | `1.375` | `0.851` | `66.7%` | `0.04` | `1.73` | `-0.00042` | `PASS` |
| `e6_tail_minimax_only` | `2.702` | `1.639` | `25.0%` | `-0.31` | `2.75` | `0.00413` | `PASS` |
| `e6_full_safe` | `1.883` | `1.030` | `66.7%` | `0.04` | `1.71` | `-0.00079` | `PASS` |
