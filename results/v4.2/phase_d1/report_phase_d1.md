# AAS-Bar V4.2 — Phase D.1 Final Scientific Report (`D1.0–D1.6 + Track A Closure`)

- **Phase D.1 Architecture Decision:** **`PIVOT`** (`I0–I4`: `5/5`, `P1–P7`: `1/7`)
- **Track A Closure Decision (`XA01–XA06`):** **`GO`** (`9/9`, worst SPE = `-21.882 dB`, mean SPE = `-22.206 dB`, max commissioning = `3.29 min`)
- **Hardware / PCB Sign-Off:** **`NO-GO`** (software simulation phase only)
- **Git Commit:** `01927379ec3248643ec3159a064955328745ae2d` (`git_dirty=False`)
- **Reserve Splits Unopened:** `Y01–Y12`, `YA01–YA06` (100% locked & untouched)

## 1. Defects Closed (`BUG-041–048`)
- `BUG-041`: Replaced Phase D's `alpha=0.94` pre-emphasis (which starved 30–80 Hz bass) with offline band-normalized multi-band objective $J(W)$ adding zero real-time inference delay.
- `BUG-042`: Replaced 55-iter Toeplitz CG with exact finite-window matrix-free `ExactFilteredXOperator` + preconditioned CG/LSQR matching dense QR (`<= 1e-6`) with exact adjoint (`<= 1e-12`).
- `BUG-043`: Replaced circular FFT wrap-around evaluation with exact zero-padded linear convolution with history (`linear_convolve_with_history`, `<= 1e-8`).
- `BUG-044`: Closed-loop `FieldStreamingPlantD1` actively propagates `x_meas = x_primary + F*u + n_ref` sample-by-sample with verified step==chunk equivalence and full-loop prefix invariance.
- `BUG-045`: Full-Nyquist MIMO small-gain stability (`>= 6 dB` margin) enforced across FF neutralization and low-frequency IMC feedback branches.
- `BUG-046`: Replaced dummy weight blend with true `heapq` discrete-event FG/BG scheduler executing real BG CG jobs, honest deadline-miss stale-weight holds, `tracemalloc`, and `psutil` RSS.
- `BUG-047`: Explicit source separation `s = [s_ext, s_flank_ind, s_internal]` with zero leakage of unobserved flanking/internal noise into `x_ref`.
- `BUG-048`: Distinct verified manufacturer SI twins (`ND91-4`, `ND65-4`, `DAEX32EP-4` with `Xmax = NOT SPECIFIED` sensitivity + `NOT VERIFIED` tag, `TEAX32C30-4/B`) and per-tier `SceneContract` anti-self-comparison guard.

## 2. Exclusive Final Test Results — `X01–X12` (3 Seeds × 8 Exterior Regimes, Closed-Loop Tier C)
| Architecture | 30–80 Hz (dB) [95% CI] | 80–250 Hz (dB) [95% CI] | 250–500 Hz (dB) [95% CI] | 500–1000 Hz (dB) [95% CI] | Cov>=10dB (%) | Retention eta (%) | Worst P05 Amp (dB) | SI 100% |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `AE_coupled_boundary_volumetric` | `4.52` [3.89, 5.00] | `2.85` [2.48, 3.24] | `-2.13` [-2.28, -1.98] | `-1.62` [-1.69, -1.56] | `0.2%` | `63.7%` | `19.46` | `True` |
| `B_active_impedance` | `4.22` [3.73, 4.72] | `1.91` [1.37, 2.39] | `-2.33` [-2.50, -2.17] | `-1.70` [-1.75, -1.66] | `0.0%` | `59.5%` | `19.59` | `True` |

## 3. Track A Exclusive Final Closure — `XA01–XA06`
- Frozen SPE method (selected strictly on DEV/VAL): `M3_multisine_bayesian_rir`
- Worst roving modal SPE across `XA01–XA06`: **`-21.882 dB`** (gate `<= -15.0 dB`, stretch `<= -20.0 dB`: `True`)
- Max whole-room commissioning time: **`3.29 min`** (target `<= 4.0 min`, hard cap `<= 5.0 min`)

| Room | SPE Modal (dB) | RMT NMSE (dB) | Comm Time (min) | Traffic Active (dB) | Cov>=3dB (%) | Cov>=6dB (%) | Rain Active (dB) | Worst P05 Amp (dB) | SI OK |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `XA01` | `-22.70` | `-25.79` | `3.29` | `6.38` | `98.3%` | `59.3%` | `5.17` | `0.00` | `True` |
| `XA02` | `-21.88` | `-18.24` | `3.29` | `4.70` | `91.0%` | `21.0%` | `3.82` | `0.00` | `True` |
| `XA03` | `-21.95` | `-19.82` | `3.29` | `5.40` | `94.0%` | `37.3%` | `4.10` | `0.00` | `True` |
| `XA04` | `-22.20` | `-25.56` | `3.29` | `6.46` | `98.3%` | `61.7%` | `5.43` | `0.00` | `True` |
| `XA05` | `-22.42` | `-14.74` | `3.29` | `5.40` | `95.3%` | `35.3%` | `4.42` | `0.00` | `True` |
| `XA06` | `-22.09` | `-18.47` | `3.29` | `4.94` | `93.7%` | `24.3%` | `4.10` | `0.00` | `True` |

## 4. Explicit `NOT VERIFIED` Boundaries
- `PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED` (no controlled AirPods Pro 3 ON/OFF fixture dataset).
- `REAL_RECORDING_GENERALIZATION = NOT VERIFIED` (`synthetic_surrogate` / procedural audio only).
- `THERMAL_TRANSIENT_MODEL = NOT VERIFIED` (no bench-measured Rth/Cth).
- `HARDWARE_MCU_TIMING = NOT VERIFIED` (host Python timing, tracemalloc & RSS only).
- `ASAC_DAEX32EP_4_SI_FEASIBILITY = NOT VERIFIED` (manufacturer datasheet omits linear Xmax).
- `PCB / HARDWARE / COMMERCIAL SIGN-OFF = NO-GO`; `M6–M8 = NOT VERIFIED`.
