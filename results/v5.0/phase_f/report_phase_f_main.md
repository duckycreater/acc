# AAS-Bar V5.0 Phase F — Main Scientific & Engineering Report

**Program:** AAS-Bar V5.0 Phase F (Physical Feasibility, Architectural Pareto Frontier & Honest Causality Audit)  
**Branch:** `research/acoustic-v50-phase-f`  
**Verified Baseline Commits:** Base Phase E `c3e5c39fa17af0eeb29bd69894e1a7e3bf885029` (frozen, `0` bytes diff) -> M0+M1 `4b9a8a58d9a34488a8f75a5d1eaa73ba2a682e74` -> M2 `d72d8024e86331cdec25a519ff03fba4df8f6fb4`  
**Split Governance:** Discovery/evaluation executed strictly on `PF_DEV` and `PF_VAL` (`0` reads of `YA01–YA06`, `PF_FINAL`, and `PF_RESERVE`).  

---

## 1. Executive Verdict

1. **Overall Scientific Verdict (`Section 15`):** **`CAUSALITY_LIMITED`** (`Scientific feasibility = FAIL` on occupied multi-surface evaluation `F4`). Non-causal/previewed `TIER_O_ORACLE_BOUND` models establish that **20–28.34 dB** interior quiet-zone cancellation is mathematically achievable across large apertures/multi-surface control, **but** realistic causal online streaming (`TIER_CL_CLOSED_LOOP` with `k_io >= 2` delay, physical secondary-path feedback, commissioned drift, and per-sample saturation/energy SI constraints) drops occupied-room mean reduction to **`4.493 dB` (`80–250 Hz`)** and **`0.599 dB` (`250–500 Hz`)**, with worst-case `p05` local amplification reaching **`11.742 dB`** (`> 1.0 dB` robustness limit).
2. **Final & Reserve Splits (`PF_FINAL`, `PF_RESERVE`) Intentionally Sealed:** In strict compliance with `SPEC.md` Section 15 stopping rules, `PF_FINAL` and `PF_RESERVE` remain untouched and sealed (`phase_f_unseal_lock.json` absent; `0` reads). Because `F1–F4` on `PF_DEV + PF_VAL` already prove `CAUSALITY_LIMITED` and `Scientific feasibility = FAIL`, consuming the final/reserve holdouts would violate scientific split discipline without altering the negative feasibility boundary.
3. **Track A M7 & Product Readiness Verdict:** **`NO-GO`** (matched 108-room Monte Carlo physical evaluation yields `1.3067 dB` for `A0_K4_phys3d` and `1.2342 dB` for `A6_K4_phys3d` on `80–250 Hz`, with `p05 <= 1.0 dB` pass rates of `92.59%` and `89.81%` respectively — failing Track A's `>= 95.0%` M7 gate, with `7.41%` and `10.19%` `> 1.0 dB` failure rates).
4. **Hardware / PCB / Benchmark Disclaimers:**
   - **No PCB or physical hardware claim** is made (`hardware_readiness = NO-GO`, `HARDWARE_MCU_TIMING = NOT_VERIFIED`, `chipset_locked = False`). All DSP estimates (`1038.417 MMACS/s`, `1094.5 KB` SRAM on a modeled `B=8` TDM bank) are analytic/simulation workload counts, not measured silicon timing.
   - **`PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED`** (`0/3` audited literature sources satisfy the AAS-Bar multi-path room active-only benchmark protocol; ear-canal ANC at `1.5e-6 m^3` with `0` modes `< 1 kHz` cannot substitute for a `58.07 m^3` room with `6,665` Weyl modes `< 1 kHz` and `f_Nyq = 245 Hz` at `0.7 m` spacing).

---

## 2. F0 Integrity Gate & Legacy Defect Closure

`F0` (`results/v5.0/phase_f/f0_integrity/`) passed `12/12` gate checks (`f0_verdict = F0_INTEGRITY_GATE_PASS`, `peak_rss_gb = 0.3666`, `wall_time_s = 17.554`). All frozen Phase E modules (`src/evaluation`, `src/physics`, `src/dsp`, `src/optimization`, `configs/rooms/phase_d1_splits.yaml`) show `0` bytes `git diff`.

- **`BUG-057` (M6.1 vs M6.2/M6.3 `K_io` Block-Delay Discrepancy):** M6.1 used `block_size_samples=4` while M6.2/6.3 used `1`. Paired `K_io = {1, 2, 4, 8, 16}` at `fs = 4000 Hz` drops `25.645 dB` (`K_io=1`) -> `1.729 dB` (`K_io=4`) -> `-0.749 dB` (`K_io=16`), a `-26.394 dB` collapse.
- **`BUG-058` (`PerturbedMonteCarloPlant` Uncorrelated Perturbation):** `track_a_m61_montecarlo.py:513-526` generated i.i.d. perturbations across `w_eval`/`w_virt`/`w_mon`, giving spatial correlation `0.0195` at `8 cm, 150 Hz` versus `0.9965` (3D ISM) and `0.992` (`sinc(kr)`), inflating apparent robustness.
- **`BUG-059` (Evaluation Set Mismatch):** `A0_frozen_d1` (`1.3803 dB` on 108 MC rooms) vs `A6_m62_extended_fir_robust` (`5.276 dB` on 11 historical rooms) compared unequal room ensembles rather than controller gain.
- **`BUG-060..063` & Legacy Phase E Containment:** Strict 3-tier separation (`TIER_O`, `TIER_S`, `TIER_CL`), finite vs expanded Oracle gap (`15.338` vs `16.915 dB`, `+1.577 dB`), 6-state dependency DAG (`27` nodes), and restored full `cov3..cov30` / unclipped `eta` (`E7` `I_coplanar` `cov3 = 44.71%`). Legacy defects `DEF-E7-FREEZE` (`phase_e7_benchmark.py:179`), `DEF-E5-IFACE` (`phase_e5_transmission_first.py:196,238`), and `DEF-E0-RELPATH` (`split_audit.py`) are bypassed/fixed inside `src/phase_f/` without modifying frozen Phase E files.
- **Physical `1.5 cm / 300–400 Hz` Phase-Uncertainty Audit (`f0_tf_uncertainty_summary.json`):** Free-field `1.5 cm` displacement produces only `4.72 deg` (`300 Hz`) and `6.30 deg` (`400 Hz`) — far below `45 deg`. 3D ISM `P95` reaches `8.48 deg` (`300 Hz`) and `10.17 deg` (`400 Hz`); `+-0.25`-sample clock jitter adds `6.75–9.00 deg`; `18 dB` multisine probe noise adds `2.94 deg` (`7.18 deg` raw). The large error comes instead from sparse `24-pt` RMT spatial interpolation (`d ~ 0.7 m`, `f_Nyq = 245.0 Hz`), yielding parametric `45.12 deg` (`47.22 deg` combined) and empirical 3D ISM `P95 = 173.60 deg` (`300 Hz`) / `177.46 deg` (`400 Hz`, `178.01 deg` combined).

---

## 3. Baseline Decomposition (`EXP-01`), Huygens Feasibility (`EXP-02`), and Matched Architectures (`EXP-03`)

### 3.1 `EXP-01`: Historical Anchor to Physical Monte Carlo (`v5.0_exp01_rev2`)
- **Telemetry:** `wall_time_s = 4024.6`, `peak_rss_gb = 0.4667`.
- **21 Historical Anchors (`A0`, `K_io=1`):** Mean `5.1615 dB` (`95% CI [4.9341, 5.4084] dB`, `cov6 = 57.6%`, `SI = 100%`).
- **Paired-24 Common-Random-Number (CRN) Waterfall:** `S0_NOMINAL_R03 = 5.6151 dB` -> `S1_PHYSICAL = 1.2510 dB` (`BUG-058` i.i.d. surrogate = `1.5886 dB`, `+0.3376 dB` artificial boost; `A6` = `1.0846 dB`). Dominant cumulative steps: `F05_spatial_coherence_loss` (`-2.084 dB`), `F01_room_geometry` (`-1.306 dB`), `F06_flanking_energy` (`-0.556 dB`), `F12_kio_and_electrical_delay` (`-0.542 dB`), `F11_clock` (`-0.293 dB`), `F07_interior` (`-0.278 dB`), `F10_sec_path_drift` (`-0.246 dB`), `F13_dropouts` (`-0.115 dB`), and `F15_window` (`+0.608 dB`).
- **Grouped Attribution (Normalized Mean-Squared Shares):** `G2_disturbance_floors` (`AOI = -3.855 dB`, `LOO = -1.922 dB`, `S_i = 0.652`, `S_Ti = 0.340`), `G4_drift_kio_latency` (`AOI = -1.910 dB`, `LOO = -0.764 dB`, `S_i = 0.213`), `G1_room_facade` (`AOI = -0.924 dB`, `S_i = 0.061`), and `G5` (`S_Ti = 0.495`).
- **`K_io` Sweep (`N_mc = 24`):** `K_io = 1 -> 1.7355 dB`, `2 -> 1.5764 dB`, `4 -> 1.2510 dB`, `8 -> 0.5034 dB`, `16 -> 0.1834 dB`.
- **Matched `N_mc = 108` Comparison (`BUG-059` Resolved):** `A0_K4_phys3d = 1.3067 dB` (`95% CI [1.1181, 1.4747] dB`, `cov3 = 13.57%`, `cov6 = 0.17%`, `p05 <= 1.0 dB` pass rate = `92.59%` / `7.41%` failure, `SI = 100.0%`), `A6_K4_phys3d = 1.2342 dB` (`[1.0145, 1.4374]`, `cov3 = 14.10%`, `cov6 = 0.16%`, `p05 <= 1.0 dB` pass rate = `89.81%` / `10.19%` failure, `SI = 99.54%`), `A0_K1_phys3d = 1.8849 dB`, `A0_K4_bug058_iid = 1.4928 dB` (`cov3 = 26.14%`). **Track A M7 verdict = `NO-GO`.**

### 3.2 `EXP-02`: Huygens Boundary & 8-Factor Attribution (`v5.0_exp02_rev2`)
- **Telemetry:** `6` rooms (`PF_DEV_01..04`, `PF_VAL_01..02`), `576/576` causal rows `solver_normal_rel_residual <= 1e-5` (max `1.0e-6`, `0` invalid), `peak_rss_gb = 2.2152`, `peak_tracemalloc_mb = 3071.37 MB`, `wall_time_s = 1018.311`.
- **Physics Checks:** PRA 3D ISM cosine similarity = `0.99209`; mean `r_unobs_room = 0.00714` (`mean_delta_max_floor_db = 21.98 dB`). `H7` SVD `-20 dB` effective rank scales steeply with frequency: `1.25` (`20–30 Hz`), `3.20` (`30–80 Hz`), `8.20` (`80–250 Hz`), `19.42` (`250–500 Hz`), `24.92` (`500–1000 Hz`), `25.00` (`1000–2000 Hz`).
- **`80–250 Hz` (`TIER_O / TIER_S / TIER_CL` dB):** `H1` (`6.35 / 5.19 / 3.21`), `H2` (`6.52 / 2.08 / 1.59`), `H3` (`6.48 / 1.33 / 1.24`), `H4` (`6.30 / 3.28 / 1.66`), `H5` (`6.25 / 5.33 / 2.53`), `H6` (`5.82 / 4.51 / 2.23`, `0.63 dB` passive), `H7` (`6.19 / 5.32 / 1.42`), `H8` (`6.17 / 3.35 / 2.38`, `0.39 dB` passive, `Xmax NOT_VERIFIED`).
- **8-Factor Attribution (`80–250 Hz`):** `F6_causal_delay_preview` (`zero_preview` = `0.85 dB`, `-5.45 dB` vs `TIER_O`) and `F7_controller_suboptimality` (`TIER_CL` = `1.66 dB`, `-4.64 dB` vs `TIER_O`) dominate over `F5_calibration` (`-0.53 dB`) and `F8_disturbance_floor` (`-0.61 dB`). Across `864` `exp02_huygens_basis.csv` basis rows, `150` show `worst_p05_amp_db > 1.0 dB` (up to `12.71 dB`), while `exp02_factor_attribution.csv` has `78/672` rows `> 1.0 dB` (max `8.88 dB`).

### 3.3 `EXP-03`: Matched Architectural Comparison (`v5.0_exp03_rev2`)
- **Telemetry:** `1,296` rows, `1,080/1,080` causal rows `<= 1e-5` (max `9.989e-7`, `0` invalid), `100%` full `[0, N)` SI compliance, `peak_rss_gb = 1.795`, `wall_time_s = 1926.661`.
- **`R5_realistically_calibrated` `TIER_CL` (`80–250 Hz` / `max_p05` / Stage Gate):**
  - `Arch_A` (`4.170 / 2.937 dB` -> pruned `PIVOT_ARCHITECTURE`)
  - `Arch_B` (`4.733 / 1.970 dB` -> pruned `PIVOT_ARCHITECTURE`)
  - `Arch_C` (`1.868 / 2.070 dB` -> `CONDITIONAL_FEASIBILITY`)
  - `Arch_D` (`1.701 / 0.996 dB` -> `GO` to F1–F2 envelope tests)
  - `Arch_E` (`3.149 / 2.740 dB` -> `INSUFFICIENT_OBSERVABILITY`)
  - `Arch_F` (`3.231 / 2.937 dB` -> `INSUFFICIENT_OBSERVABILITY`)

---

## 4. Deep Discovery (`F1–F3`) & Occupied-Room Evaluation (`F4`)

All `F1–F3` runs (`v5.0_m2_f1_f3_rev2`, `12` rooms `PF_DEV_01..06, PF_VAL_01..06`, `peak_rss_gb = 2.4889`, `peak_tracemalloc_mb = 2883.85 MB`, `wall_time_s = 415.334`) and `F4` (`v5.0_f4_rev2`, `44 ch` `F3_archF_multisurface_observed`, `peak_rss_gb = 0.482`, `peak_tracemalloc_mb = 1585.98 MB`, `wall_time_s = 132.381`) passed `100%` of numerical convergence (`<= 1e-5`) and full `[0, N)` SI bounds (`0` constrained SI failures).

| Discovery Stage | Key Architecture / Scope | Non-Causal `TIER_O` | Causal `TIER_S` | Closed-Loop `TIER_CL` | Physics / Section 15 Diagnosis |
|---|---|---|---|---|---|
| **`F1` Single-Path Authority** (`936` rows, `576/576 <= 9.45e-6`) | `24 -> 96 ch` aperture ladder | `27.192 dB` max (`96 ch` `30–80`: `27.064 dB`) | `8.034 dB` (`48 ch`), `7.391 dB` (`96 ch` `80–250`) | — | `48/48` `TIER_S` net power flux reduced, `0` unstable modes -> **`CAUSALITY_AND_AUTHORITY_LIMITED`** |
| **`F2` Active Interface** (`648` rows, `432/432 <= 1.00e-6`) | `F2_L1_L2_L3_hierarchical` (`56 ch`) | `28.339 dB` (`30–80 >= 25 dB` met) | `5.405 dB` (`80–250 Hz`) | `5.046 dB` (`80–250 Hz`) | Multiscale chain `passed=True` (`1d_passivity=4.44e-16`, `reciprocity=1.021e-14`, `fem_fd_max_diff=0.41044 dB <= 0.5` via `skfem_12.0.2`, `pre_arrival=2.539e-9`) -> **`CAUSALITY_LIMITED`** |
| **`F3` Multi-Surface Budget** (`648` rows, `432/432 <= 7.65e-6`) | `Arch_F` (`44 ch` observed) | `21.47 dB` (`>= 20 dB`) | `7.207 dB` (`80–250 Hz`) | `5.990 dB` (`80–250 Hz`) | Floor law $\Delta_{\max}=-10\log_{10}(r_{\text{unobs}})$ exact (`60` rows `max_residual=0.0000 dB`), desired sound `|dL_des|<=0.0008 dB`, `NMSE<=-40.4357 dB`, `speech>=99.993%` -> **`CONDITIONAL_FEASIBILITY`** |
| **`F4` Occupied Room** (`144` std + `30` desired + `112` regime) | `44 ch` `F3_archF` in occupied/moving/door scenarios | — | Bounded `80–250 Hz` gap vs `TIER_CL` | Bounded (`30–80 / 80–250 / 250–500 / 500–1000`): `2.040 / 4.493 / 0.599 / 0.187 dB` | `cov_target = 0.0 / 1.82 / 0.02 / 1.19%`, `max_ext_airborne = 8.36 dB < 20 dB`, `max_worst_p05_amp_db = 11.742 dB`; unconstrained moving: `2.426 / 3.411 / -0.593 / -0.622 dB`; `K_io` (`80–250`): `1.972 / 1.991 / 1.628 dB` (`1/2/4`) -> **`CAUSALITY_LIMITED`** |

**`F4` 7-Dimension Acceptance Verdict (`f4_acceptance_verdict.json`):**
1. **Scientific feasibility:** `FAIL` (`80–250 Hz` bounded mean `4.493 dB`, `cov_target <= 1.82%`, max `TIER_CL` exterior-to-interior `8.36 dB < 20 dB`)
2. **Numerical verification:** `PASS` (`max_res = 3.990e-6 <= 1e-5`)
3. **Causal simulation:** `PASS` (`100%` `[0, N)` SI compliance; simulated Python `heapq` scheduler: `mean = 129.816 us`, `p99 = 286.623 us`, `0` FG/BG overruns vs `fg_budget_us=1000`, `451,752 B` RAM)
4. **Robustness:** `FAIL` (`max_worst_p05_amp_db = 11.742 dB > 1.0 dB`)
5. **Physical implementation feasibility:** `PASS` (for channel-limited `F4` DSP mapping; desired-sound preservation `max |dL_des| = 0.0053 dB`, `max NMSE = -32.1759 dB`, `min speech = 99.9944%`)
6. **Experimental validation:** `NOT_VERIFIED`
7. **Product readiness:** `NOT_VERIFIED` (`hardware_readiness = NO-GO`, `section_15_conclusion = CAUSALITY_LIMITED`)

---

## 5. Three-Tier Architectural Pareto Frontier (`architecture_pareto/`, `v5.0_m3_pareto_rev1`)

Generated via `src/phase_f/eval/pareto_frontier.py` across `155` architectural entries (`EXP-02`, `EXP-03`, `F1`, `F2`, `F3`, `F4`), strictly separating mathematical upper bounds from physically causal and prototype-feasible regimes:

1. **`MATHEMATICAL_UPPER_BOUND` (`TIER_O_ORACLE_BOUND`):** `25` entries (`21` nondominated), max `80–250 Hz = 17.2134 dB`, max 4-band average = `13.8061 dB`. Requires non-causal preview (`lookahead_taps > 0`, idealized regularization) and **cannot** be realized in real time.
2. **`PHYSICALLY_PLAUSIBLE_RESEARCH` (SI-verified causal `TIER_S` / `TIER_CL`, `<= 64–128 ch`):** `68` entries (`30` nondominated), max `80–250 Hz = 8.0339 dB`, max 4-band average = `4.4059 dB`. Bounded by acoustic propagation time vs `k_io`, residual unobservable flanking `r_unobs`, and secondary-path mismatch.
3. **`POTENTIAL_ENGINEERING_PROTOTYPE` (mechanically realizable `<= 32–48 ch`, embedded DSP feasible):** `62` entries (`28` nondominated), max `80–250 Hz = 8.0339 dB`, max 4-band average = `4.4059 dB`. Referencing M6.3 DSP sizing (`B=8` TDM bank, `R=4, E=4, M_v=16, L_w=48, fs=4800 Hz, k_io=2`): `18.47 FG + 1019.95 BG = 1038.417 MMACS/s` and `1094.5 KB` SRAM (`ADSP-21569`: `65.8%` SRAM, `86.5%` CPU `TIGHT_SRAM_OR_CPU`); full-array `24–44 ch` (`R=4..7`) centralized FG is `55.027–171.830 MMACS/s`, whereas dense centralized `M_v=60` RLS requires `17,368–152,320.062 MMACS/s` and `11.16–76.06 MB` SRAM up to `(B=44, R=7)` (with `(B=44, R=4)` at `100.723 MMACS/s` FG / `52,648 MMACS/s` RLS / `28.30 MB` SRAM, `INSUFFICIENT`). Note that `pareto_frontier_tiers.csv` `max_worst_p05_amp_db` aggregates the 4 priority bands (`30–1000 Hz`; e.g., `5.1637 dB` for `F4`), whereas `f2_summary.json` (`27.149 dB`) and `f4_acceptance_verdict.json` (`11.742 dB`) include the exploratory `1000–2000 Hz` band. **`HARDWARE_MCU_TIMING = NOT_VERIFIED` and `chipset_locked = False`.**

---

## 6. Tracked Non-Blocking Caveats & Explicit Disclosures

All cross-agent non-blocking findings are disclosed verbatim alongside the primary results:
- **`M0-02`:** `f0_audit.py` records a static pre-edit `106/106` pytest reference dictionary (live Phase F unit suites grew afterward and must be run independently).
- **`M0-03`:** In `tf_uncertainty.py`, empirical 3D ISM spatial interpolation across `d ~ 0.7 m` (`24-pt` RMT) hits `177.46 deg` `P95` phase wrap at `400 Hz` compared with the `45.12 deg` parametric envelope.
- **`M0-05 / M0-06`:** `splits_f.py` global-state caching note and pre-commit `git_dirty=true` flags during initial M0 generation.
- **`M1-A1-01`:** `EXP-01` grouped `S_i` / `S_Ti` shares are normalized mean-squared shares (not zero-based variance shares), and `MC024` exhibits an elevated `loo_F15` window-duration outlier.
- **`M1-A1-02`:** `EXP-01` paired-24 runs used `short_window=True` evaluation windows (`F15_window = +0.608 dB` step captures the full-vs-short offset).
- **`M1-A1-03`:** In `EXP-03`, `R1_S == R4_S` and `Arch_A/B` `R1..R4` share identical calibration assumptions where geometry/calibration parameters coincide.
- **`M1-A1-04`:** Pre-commit `git_dirty=true` recorded in `M1` manifests prior to `4b9a8a5`.
- **`M2-F1F3-02`:** `F3_archF` isolated slice rows show `-1.81 / -1.59 dB` despite net `30–250 Hz` gain from full `44 ch` joint MIMO coupling.
- **`M2-F1F3-03`:** The `27.149 dB` hotspot reported in `f2_summary.json` occurs in the exploratory `1000–2000 Hz` `TIER_O` regime on `F2_L1` (`PF_VAL_01`), not in causal `TIER_CL`.
- **`M2-F4-A1-01`:** In `F4`, `speech_band_preservation_pct` (`99.9944%`) is evaluated over `[300, 2304] Hz` (`0.48 * fs` at `fs = 4800 Hz`).
- **`M2-F4-A1-02`:** `F4` `heapq` timing (`mean = 129.816 us`, `p99 = 286.623 us`) reflects the host Python simulator against a `fg_budget_us = 1000` harness (note `286.6 us > 208.3 us` real-time sample period at `4800 Hz`, reinforcing `HARDWARE_MCU_TIMING = NOT_VERIFIED`).
- **`M2-F4-A1-03`:** Pre-commit `git_dirty=true` recorded in `F4` manifest prior to `d72d802`.
