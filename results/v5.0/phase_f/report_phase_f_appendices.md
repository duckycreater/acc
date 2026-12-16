# AAS-Bar V5.0 Phase F — Appendices: Section 18 (15 Mandatory Scientific Questions)

**Branch:** `research/acoustic-v50-phase-f`  
**Verified Commits:** Base Phase E (frozen, `0` bytes diff) `c3e5c39fa17af0eeb29bd69894e1a7e3bf885029` | M0+M1 `4b9a8a58d9a34488a8f75a5d1eaa73ba2a682e74` | M2 `d72d8024e86331cdec25a519ff03fba4df8f6fb4`  
**Split Governance:** All discovery/evaluation runs strictly used `PF_DEV` and `PF_VAL` (`0` reads of `YA01–YA06`, `PF_FINAL`, `PF_RESERVE`; final/reserve splits remain sealed under Section 15).

---

### Q1 (Integrity & `BUG-057..063`)
**Question:** What exact defects existed in Phase D.1, Track A M6, and Phase E (`BUG-057..063`, `verify_e7_freeze_integrity`, `PerturbedMonteCarloPlant`), and what changed once every integrity defect was fixed and independently verified?

**Direct Quantitative Answer:**
1. **`BUG-057` (`K_io` Block-Size Latency Mismatch):** Track A M6.1 used `block_size_samples=4` while M6.2/M6.3 evaluated `block_size_samples=1`. On paired evaluation across `K_io = {1, 2, 4, 8, 16}` at `fs = 4000 Hz`, attenuation collapses from **`25.645 dB` (`K_io=1`)** to **`1.729 dB` (`K_io=4`)** and **`-0.749 dB` (`K_io=16`)** — a **`-26.394 dB`** total drop.
2. **`BUG-058` (`PerturbedMonteCarloPlant` Uncorrelated Perturbation):** `track_a_m61_montecarlo.py:513-526` applied independent i.i.d. complex perturbations across `w_eval`, `w_virt`, and `w_mon`, creating an unphysical spatial correlation of **`0.0195`** at `8 cm, 150 Hz` versus physical **`0.9965`** (3D ISM) and **`0.992`** (`sinc(kr)`). Replacing i.i.d. perturbations with spatially correlated 3D ISM physics removes `+0.3376 dB` artificial gain in paired-24 (`1.5886` -> `1.2510 dB`) and drops 108-room `cov3` from **`26.14%` (`A0_K4_bug058_iid`, `1.4928 dB`)** to **`13.57%` (`A0_K4_phys3d`, `1.3067 dB`)**.
3. **`BUG-059` (Unequal Benchmark Room Sets):** Comparing `A0_frozen_d1` (`1.3803 dB` on 108 MC stress rooms) against `A6_m62_extended_fir_robust` (`5.276 dB` on 11 historical anchor rooms) confounded controller performance with ensemble difficulty. On the matched 108-room suite, `A0_K4_phys3d` (`1.3067 dB`) and `A6_K4_phys3d` (`1.2342 dB`) behave nearly identically.
4. **`BUG-060..063` & Legacy Phase E Containment:** Enforced strict 3-tier oracle/causal separation (`TIER_O` vs `TIER_S` vs `TIER_CL`), quantified finite vs expanded Oracle bias (**`15.338` vs `16.915 dB`**, `+1.577 dB`), established a 6-state dependency DAG (`27` nodes), and restored unclipped `cov3..cov30` and `eta` (`E7` `I_coplanar` `cov3 = 44.71%`). Legacy Phase E defects `DEF-E7-FREEZE` (`phase_e7_benchmark.py:179`), `DEF-E5-IFACE` (`phase_e5_transmission_first.py:196,238`), and `DEF-E0-RELPATH` (`split_audit.py`) were resolved cleanly in `src/phase_f/` with `0` bytes `git diff` across all frozen Phase E files.
5. **Verification & Tracked Caveats (`M0-02`, `M0-05`, `M0-06`):** `F0` passed `12/12` checks (`f0_verdict = F0_INTEGRITY_GATE_PASS`, `peak_rss_gb = 0.3666`, `wall_time_s = 17.554`). Caveats: static `106/106` pytest count in `f0_audit.py` (`M0-02`), `splits_f.py` global var note (`M0-05`), pre-commit `git_dirty=true` prior to `4b9a8a5` (`M0-06`).

**Evidence Paths:** `results/v5.0/phase_f/f0_integrity/{f0_integrity_verdict.json,f0_bug_057_063_audit.md,f0_dependency_graph.json}`, `results/v5.0/phase_f/independent_review/review_by_agent4_m0.{md,json}`.

---

### Q2 (`1.5 cm / 300–400 Hz` TF Uncertainty)
**Question:** What fraction of secondary-path transfer-function phase/magnitude error comes from pure `1.5 cm` geometric displacement ($\Delta\phi \approx 6.3^\circ$ at $400\text{ Hz}$) vs reverberant modal gradients, 24-pt spatial aliasing ($f_{\text{Nyq}} \approx 245\text{ Hz}$), RMT estimation error, clock jitter, and SNR?

**Direct Quantitative Answer:**
Pure `1.5 cm` geometric path displacement is **not** the source of `>= 45 deg` secondary-path phase error:
- **Free-Field `1.5 cm` Geometric Shift:** **`4.72 deg`** (`300 Hz`), **`6.30 deg`** (`400 Hz`), **`15.74 deg`** (`1000 Hz`).
- **3D ISM Reverberant Modal Gradients (`P95` at `1.5 cm`):** **`8.48 deg`** (`300 Hz`), **`10.17 deg`** (`400 Hz`), **`26.30 deg`** (`1000 Hz`).
- **Clock Jitter (`+-0.25 sample = 62.5 us` at `4000 Hz`):** **`6.75 deg`** (`300 Hz`), **`9.00 deg`** (`400 Hz`).
- **Commissioning Probe Noise (`18 dB` SNR):** **`2.94 deg`** (multisine), **`7.18 deg`** (raw FFT).
- **24-Point Sparse RMT Spatial Aliasing (`d ~ 0.7 m`, $f_{\text{Nyq}} = 245.0\text{ Hz}$):** Parametric aliasing envelope reaches **`15.63 deg`** (`300 Hz`) and **`45.12 deg`** (`400 Hz`, **`47.22 deg`** combined RSS), while empirical 3D ISM spatial interpolation `P95` exhibits full phase wrap at **`173.60 deg`** (`300 Hz`) and **`177.46 deg`** (`400 Hz`, **`178.01 deg`** combined) (`M0-03`). Thus, sparse RMT aliasing above `245 Hz` + reverberant interpolation dominates `300–400 Hz` TF error by nearly an order of magnitude over `1.5 cm` displacement.

**Evidence Paths:** `results/v5.0/phase_f/f0_integrity/f0_tf_uncertainty_summary.json`, `results/v5.0/phase_f/independent_review/review_by_agent4_m0.md` (`M0-03`).

---

### Q3 (`EXP-01` 16-Factor Collapse)
**Question:** Across the 16 factors, how many dB of the D.1 (`~5.55 dB`) to M6.1 (`1.38 dB`) collapse come from acoustic disturbance floors (`flanking`, `interior`, `coherence`), `BUG-058` artifact, `K_io=4` latency (`BUG-057`), secondary-path/clock drift, commissioning jitter, driver spread, and controller design?

**Direct Quantitative Answer (`v5.0_exp01_rev2`, `wall_time_s = 4024.6`, `peak_rss_gb = 0.4667`):**
- **Historical Anchor (`A0`, `21` rooms, `K_io=1`):** **`5.1615 dB`** (`95% CI [4.9341, 5.4084] dB`, `cov6 = 57.6%`, `SI = 100%`).
- **Paired-24 CRN Waterfall (`S0_NOMINAL_R03 = 5.6151 dB` -> `S1_PHYSICAL = 1.2510 dB`, total collapse `-4.3641 dB`):**
  - `F05_spatial_coherence_loss`: **`-2.084 dB`**
  - `F01_room_geometry`: **`-1.306 dB`**
  - `F06_flanking_energy`: **`-0.556 dB`**
  - `F12_kio_and_electrical_delay` (`K_io=4` vs `1`): **`-0.542 dB`** (full `K_io` sweep on 24 rooms: `1 -> 1.7355`, `2 -> 1.5764`, `4 -> 1.2510`, `8 -> 0.5034`, `16 -> 0.1834 dB`)
  - `F11_clock`: **`-0.293 dB`**
  - `F07_interior`: **`-0.278 dB`**
  - `F10_sec_path_drift`: **`-0.246 dB`**
  - `F13_dropouts`: **`-0.115 dB`**
  - `F15_window` (`short_window=True` offset, `M1-A1-02`): **`+0.608 dB`**
- **`BUG-058` Artifact vs Physical 3D:** Paired-24 `BUG-058` i.i.d. surrogate gives `1.5886 dB` vs `1.2510 dB` physical (**`+0.3376 dB`** artificial inflation).
- **Grouped Attribution (Normalized Mean-Squared Shares, `M1-A1-01`):** `G2_disturbance_floors` (`AOI = -3.855 dB`, `LOO = -1.922 dB`, `S_i = 0.652`, `S_Ti = 0.340`), `G4_drift_kio_latency` (`AOI = -1.910 dB`, `LOO = -0.764 dB`, `S_i = 0.213`), `G1_room_facade` (`AOI = -0.924 dB`, `S_i = 0.061`), `G5` (`S_Ti = 0.495`). Controller choice (`A6 = 1.0846 dB` vs `A0 = 1.2510 dB` on paired-24) is minor compared with disturbance floors and latency.

**Evidence Paths:** `results/v5.0/phase_f/exp01_montecarlo_decomposition/{exp01_summary.json,exp01_waterfall.csv,exp01_paired_16factor.csv,exp01_sensitivity.csv,report_exp01.md}`.

---

### Q4 (Matched `A6` vs `D.1` MC)
**Question:** When `A6_m62_extended_fir_robust` and `A0_frozen_d1` are evaluated on the exact same physically consistent Monte Carlo stress suite (`BUG-059`), does `A6` close Track A's `M64_M4`/`M64_M5` failures, or does Track A remain `NO-GO` for M7?

**Direct Quantitative Answer (`N_mc = 108` Matched Stress Suite):**
**No — `A6` fails to close `M64_M4`/`M64_M5`, and Track A remains decisively `NO-GO` for M7:**
- **`A0_K4_phys3d`:** Mean **`1.3067 dB`** (`95% CI [1.1181, 1.4747] dB`), `cov3 = 13.57%`, `cov6 = 0.17%`, `p05 <= 1.0 dB` **pass rate = `92.59%`** (failing the `>= 95.0%` M7 gate; `7.41%` failure rate `> 1.0 dB`), `SI = 100.0%`.
- **`A6_K4_phys3d`:** Mean **`1.2342 dB`** (`95% CI [1.0145, 1.4374] dB`), `cov3 = 14.10%`, `cov6 = 0.16%`, `p05 <= 1.0 dB` **pass rate = `89.81%`** (failing the `>= 95.0%` M7 gate; `10.19%` failure rate `> 1.0 dB`), `SI = 99.54%`.
- **Latency & `BUG-058` Reference Points (`N_mc = 108`):** `A0_K1_phys3d = 1.8849 dB`; `A0_K4_bug058_iid = 1.4928 dB` (`cov3 = 26.14%`).
- Controller tuning (`A6` extended FIR) yields zero statistical improvement over `A0` once evaluated on identical 3D physical realizations (`1.2342` vs `1.3067 dB`).

**Evidence Paths:** `results/v5.0/phase_f/exp01_montecarlo_decomposition/{exp01_a6_vs_d1_mc.csv,exp01_summary.json,report_exp01.md}`.

---

### Q5 (`EXP-02` Huygens Basis Feasibility)
**Question:** Which physical Huygens basis (single-plane, dual-plane, monopole/dipole, $p\text{-}v_n$, modal, multilayer, SVD transmission, structural-acoustic) achieves wave-splitting/transmission cancellation, and at what sensor density, actuator count, and causal preview margin?

**Direct Quantitative Answer (`v5.0_exp02_rev2`, `6` rooms `PF_DEV_01..04, PF_VAL_01..02`, `576/576` causal rows `<= 1e-6`, `peak_rss_gb = 2.2152`):**
- **Physics Agreement:** PRA 3D ISM cosine similarity = **`0.99209`**; mean `r_unobs_room = 0.00714` (`mean_delta_max_floor_db = 21.98 dB`).
- **`80–250 Hz` Attenuation Across `H1..H8` (`TIER_O / TIER_S / TIER_CL` dB):**
  - `H1`: `6.35 / 5.19 / 3.21`
  - `H2`: `6.52 / 2.08 / 1.59`
  - `H3`: `6.48 / 1.33 / 1.24`
  - `H4`: `6.30 / 3.28 / 1.66`
  - `H5`: `6.25 / 5.33 / 2.53`
  - `H6`: `5.82 / 4.51 / 2.23` (`0.63 dB` passive)
  - `H7` (SVD transmission): `6.19 / 5.32 / 1.42`
  - `H8` (structural-acoustic): `6.17 / 3.35 / 2.38` (`0.39 dB` passive; `Xmax = NOT_VERIFIED`)
- **Degrees of Freedom (`H7` `-20 dB` SVD Rank):** Grows from `1.25` (`20–30 Hz`) -> `3.20` (`30–80 Hz`) -> `8.20` (`80–250 Hz`) -> `19.42` (`250–500 Hz`) -> `24.92` (`500–1000 Hz`) -> `25.00` (`1000–2000 Hz`), showing spatial channel saturation above `250 Hz`.
- **Causal Preview & Controller Bottleneck (`8-factor`, `80–250 Hz`):** `F6_causal_delay_preview` (`zero_preview = 0.85 dB`, **`-5.45 dB`** vs `TIER_O`) and `F7_controller_suboptimality` (`TIER_CL = 1.66 dB`, **`-4.64 dB`** vs `TIER_O`) dominate `F5_calibration` (`-0.53 dB`) and `F8_disturbance_floor` (`-0.61 dB`). Amplification `worst_p05_amp_db > 1.0 dB` occurs in `150/864` `exp02_huygens_basis.csv` basis rows (max `12.71 dB`) and `78/672` `exp02_factor_attribution.csv` rows (max `8.88 dB`).

**Evidence Paths:** `results/v5.0/phase_f/exp02_huygens_feasibility/{exp02_huygens_basis.csv,exp02_factor_attribution.csv,exp02_summary.json,report_exp02.md}`.

---

### Q6 (`EXP-03` Transmission-First vs Room-Field-First)
**Question:** Across `Architectures A–F` and the 5 observability/calibration regimes, where does transmission-first dominate room-field-first, and when does interior/flanking noise require hybrid interior trim?

**Direct Quantitative Answer (`v5.0_exp03_rev2`, `1,296` rows, `1,080/1,080 <= 9.989e-7`, `100%` `[0, N)` SI compliance, `peak_rss_gb = 1.795`):**
- Under realistic commissioned closed-loop streaming (`R5_realistically_calibrated` `TIER_CL`, `80–250 Hz` / `max_p05` / Stage Gate decision):
  - **`Arch_A` (boundary field-first):** `4.170 dB` mean, `max_p05 = 2.937 dB` -> pruned (**`PIVOT_ARCHITECTURE`**)
  - **`Arch_B` (impedance field-first):** `4.733 dB` mean, `max_p05 = 1.970 dB` -> pruned (**`PIVOT_ARCHITECTURE`**)
  - **`Arch_C` (single-plane transmission-first):** `1.868 dB` mean, `max_p05 = 2.070 dB` -> **`CONDITIONAL_FEASIBILITY`**
  - **`Arch_D` (dual-plane Huygens + eaves preview):** `1.701 dB` mean, **`max_p05 = 0.996 dB <= 1.0 dB`** -> **`GO`** to F1–F2 envelope testing (sole architecture meeting the `<= 1.0 dB` amplification bound in `EXP-03`)
  - **`Arch_E` (hybrid tx + LF trim):** `3.149 dB` mean, `max_p05 = 2.740 dB` -> **`INSUFFICIENT_OBSERVABILITY`**
  - **`Arch_F` (multi-surface volumetric hybrid):** `3.231 dB` mean, `max_p05 = 2.937 dB` -> **`INSUFFICIENT_OBSERVABILITY`** (escalated in `F3` with multi-surface flanking sensors)
- **Caveat (`M1-A1-03`):** Disclosed that `R1_S == R4_S` and `Arch_A/B R1..R4` share matching observability/calibration rows where interface-only sensors are absent.

**Evidence Paths:** `results/v5.0/phase_f/exp03_matched_architectures/{exp03_matched_results.csv,exp03_stage_gate.json,exp03_summary.json,report_exp03.md}`.

---

### Q7 (`F1` Single-Path Breakthrough)
**Question:** On a single primary transmission path with zero flanking floor, can causal active control achieve `>= 30 dB` suppression with verified net acoustic power reduction and no unstable modes, and what is the irreducible causal vs noncausal gap?

**Direct Quantitative Answer (`v5.0_m2_f1_f3_rev2`, `F1`, `936` rows, `576/576 <= 9.45e-6`, `0` constrained SI failures):**
**No — causal control does not reach `30 dB` even with zero flanking floor and up to `96 ch`:**
- **Non-Causal `TIER_O` Upper Bound:** Approaches `30 dB` with `ideal_tier_o_max = 27.192 dB` (`96 ch` `SI` `30–80 Hz = 27.064 dB`).
- **Causal `TIER_S` Ceiling:** Peaks at **`8.034 dB` (`48 ch`)** and **`7.391 dB` (`96 ch` `80–250 Hz` SI)** — an irreducible **~`19.2–19.7 dB` causal vs non-causal gap**.
- **Power Flux & Stability Invariants:** `48/48` `TIER_S` runs exhibit verified reduction of net transmitted acoustic power flux $P_{\text{net}} = \int_\Gamma I_n\,dA$ with **`0` unstable modes**.
- **Section 15 Verdict:** **`CAUSALITY_AND_AUTHORITY_LIMITED`**.

**Evidence Paths:** `results/v5.0/phase_f/f1_single_path/{f1_results.csv,f1_physics_diagnostics.csv,f1_summary.json,report_f1.md}`.

---

### Q8 (`F2` Complete Interface & 3-Layer Cell)
**Question:** Does the 3-layer hierarchical cell architecture + multiscale FEM/FD/Modal solver chain eliminate transmission hotspots (`>= 25 dB` interface suppression), and what is the numerical discretization uncertainty?

**Direct Quantitative Answer (`v5.0_m2_f1_f3_rev2`, `F2`, `648` rows, `432/432 <= 1.00e-6`, `648/648` `[0, N)` SI compliant):**
- **Multiscale Cross-Validation Uncertainty (`f2_multiscale_validation.json`):** `passed = True`, `fem_fd_max_diff_db = 0.41044 dB <= 0.5 dB` (`skfem_12.0.2`), `1d_passivity_err = 4.44e-16`, `max_reciprocity_rel_err = 1.021e-14`, `causal_ir_pre_arrival_ratio = 2.539e-9 <= 1e-6`.
- **Suppression Results (`F2_L1_L2_L3_hierarchical`, `56 ch`):** Non-causal `TIER_O` satisfies the `>= 25 dB` ideal gate at **`28.339 dB` (`30–80 Hz`)** (note `M2-F1F3-03`: the `27.149 dB` hotspot noted in `f2_summary.json` is in exploratory `1000–2000 Hz` `TIER_O` on `F2_L1` `PF_VAL_01`). However, causal attenuation drops to **`5.405 dB` (`TIER_S`, `80–250 Hz`)** and **`5.046 dB` (`TIER_CL`, `80–250 Hz`)**.
- **Section 15 Verdict:** **`CAUSALITY_LIMITED`**.

**Evidence Paths:** `results/v5.0/phase_f/f2_active_interface/{f2_results.csv,f2_multiscale_validation.json,f2_multiscale_comparison.csv,f2_summary.json,report_f2.md}`.

---

### Q9 (`F3` Multi-Surface Control & $\Delta_{\max}$ Law)
**Question:** Under realistic flanking and interior noise (`r_unobs`), how closely does achievable attenuation follow $\Delta_{\max} = -10\log_{10}(r_{\text{unobs}})$, and what multi-surface sensing/actuation is required to clear `>= 20 dB`?

**Direct Quantitative Answer (`v5.0_m2_f1_f3_rev2`, `F3`, `648` rows, `432/432 <= 7.65e-6`, `648/648` SI compliant):**
- **Exact Floor-Law Verification (`f3_path_budget.csv`):** Across all `60` audited path-budget conditions, predicted $\Delta_{\max} = -10\log_{10}(r_{\text{unobs}})$ matches solved upper bounds with **`max_residual = 0.0000 dB <= 0.25 dB`**.
- **Multi-Surface Architecture (`Arch_F`, `44 ch` observed across aperture + flanking + volumetric trim):**
  - Ideal non-causal `TIER_O` reaches **`21.47 dB`** (`>= 20 dB` ideal target) while preserving desired interior sound (`max |dL_des| <= 0.0008 dB`, `max NMSE <= -40.4357 dB`, `min speech >= 99.993%`). (Caveat `M2-F1F3-02`: isolated slice rows show `-1.81 / -1.59 dB` whereas full 44-ch joint MIMO gives net `30–250 Hz` gain.)
  - Causal performance drops to **`7.207 dB` (`TIER_S`, `80–250 Hz`)** and **`5.990 dB` (`TIER_CL`, `80–250 Hz`)**.
- **Section 15 Verdict:** **`CONDITIONAL_FEASIBILITY`** (requires multi-surface flanking + interior sensors to satisfy the observability floor, and causal performance stays below `8 dB`).

**Evidence Paths:** `results/v5.0/phase_f/f3_multisurface/{f3_results.csv,f3_path_budget.csv,f3_summary.json,report_f3.md}`.

---

### Q10 (`F4` Occupied-Room Causal Streaming & Desired Sound)
**Question:** In an occupied, time-varying room with mixed external nuisance and desired indoor speech/music/alarms, what active-only attenuation and desired-sound preservation are achieved causally in closed loop (`Tier CL`)?

**Direct Quantitative Answer (`v5.0_f4_rev2`, `44 ch` `F3_archF_multisurface_observed`, `144` std + `30` desired-sound + `112` regime rows, `peak_rss_gb = 0.482`):**
- **Closed-Loop `TIER_CL` Attenuation (`30–80 / 80–250 / 250–500 / 500–1000 Hz`):**
  - **Bounded Occupied Room:** **`2.040 / 4.493 / 0.599 / 0.187 dB`** (`cov_target = 0.0 / 1.82 / 0.02 / 1.19%`; `max_ext_airborne = 8.36 dB < 20 dB`).
  - **Unconstrained Moving Occupants/Sources:** **`2.426 / 3.411 / -0.593 / -0.622 dB`** (high-frequency amplification above `250 Hz` when tracking non-stationary movement).
  - **`K_io` Sensitivity (`80–250 Hz`):** `K_io = 1 -> 1.972 dB`, `2 -> 1.991 dB`, `4 -> 1.628 dB`.
- **Desired Indoor Speech/Music/Alarm Preservation (`30` rows):** **`max |dL_des| = 0.0053 dB <= 1.0 dB`**, **`max NMSE = -32.1759 dB <= -20.0 dB`**, **`min speech_band_preservation = 99.9944% >= 95.0%`** (disclosed per `M2-F4-A1-01`: evaluated over `[300, 2304] Hz` at `fs = 4800 Hz`).
- **`F4` Verdict:** `Scientific feasibility = FAIL`, `section_15_conclusion = CAUSALITY_LIMITED`.

**Evidence Paths:** `results/v5.0/phase_f/f4_occupied_room/{f4_results.csv,f4_desired_sound_preservation.csv,f4_summary.json,f4_acceptance_verdict.json,report_f4.md}`.

---

### Q11 (Amplification Safety & Actuator SI Bounds)
**Question:** Can worst-5% spatial amplification (`P05 <= 1.0 dB`) and `[0, N)` SI actuator limits (`Vmax`, `Xmax`, `Pmax`) be guaranteed simultaneously across all 8 noise classes without collapsing high-frequency cancellation?

**Direct Quantitative Answer:**
**SI bounds can be guaranteed `100%`, but `P05 <= 1.0 dB` amplification safety is NOT simultaneously guaranteed in realistic occupied closed-loop operation:**
- **`[0, N)` SI Compliance:** `100%` of causal runs in `EXP-03` (`1,296` rows), `F1–F3` (`0` constrained SI failures across `2,232` rows), and `F4` (`144` rows) remain strictly within actuator `Vmax/Xmax/Pmax` limits over the full `[0, N)` episode.
- **Spatial Amplification (`P05 <= 1.0 dB`):**
  - Only `Arch_D` (`EXP-03`, `R5 TIER_CL`) satisfied `max_p05 = 0.996 dB <= 1.0 dB`, at only `1.701 dB` mean (`80–250 Hz`).
  - Across `EXP-02` (`150/864` `exp02_huygens_basis.csv` basis rows `> 1.0 dB`, max `12.71 dB`; `78/672` `exp02_factor_attribution.csv` rows `> 1.0 dB`, max `8.88 dB`) and `F4` (`max_worst_p05_amp_db = 11.742 dB` including exploratory `1000–2000 Hz`, or `5.1637 dB` across the 4 priority bands `30–1000 Hz` aggregated in `pareto_frontier_tiers.csv`; `Robustness = FAIL`), spatial spill and non-stationary tracking produce severe out-of-zone amplification above `250 Hz` (`-0.593 / -0.622 dB` mean in moving scenarios).

**Evidence Paths:** `results/v5.0/phase_f/f4_occupied_room/f4_acceptance_verdict.json`, `results/v5.0/phase_f/exp03_matched_architectures/exp03_stage_gate.json`, `results/v5.0/phase_f/exp02_huygens_feasibility/exp02_summary.json`.

---

### Q12 (AirPods Pro 3 Verification Status)
**Question:** What is the exact verification status of AirPods Pro 3 active-only attenuation (`PRO3_ACTIVE_ONLY_BENCHMARK`), what published literature gaps exist, and why does ear-canal occlusion fundamentally differ from room-scale free-field cancellation?

**Direct Quantitative Answer (`pro3_protocol_audit_summary.json`):**
- **Verification Status:** **`PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED`**.
- **Literature Audit Gaps:** **`0/3`** audited literature/third-party sources meet the strengthened `docs/pro3_active_only_benchmark_protocol.md` (which requires diffuse-vs-anechoic incidence check, seal-leakage repeatability criterion, active-only SNR floor, 1/3-octave + 4-band reporting, and raw ON/OFF digital provenance).
- **Physical Scaling Contrast (Ear Canal vs `PF_DEV_02` Room):**
  - **Occluded Ear Canal (`1.5e-6 m^3`):** Half-wave resonance `f_half = 7,795.5 Hz`, **`0` modal resonances `< 1 kHz`**, spatial Nyquist across driver-to-eardrum distance `f_Nyq = 21,437.5 Hz` (compact 1D plane-wave cavity with passive seal decoupling).
  - **`PF_DEV_02` Room (`58.07 m^3`, `3.87e7x` larger volume):** Schroeder frequency `f_S = 196.4 Hz`, **`6,665` Weyl modes `< 1 kHz`**, and `24-pt` RMT spatial Nyquist `f_Nyq = 245.0 Hz` (`87.5x` lower spatial bandwidth than the ear canal). Thus ear-canal ANC cannot validate room-scale free-field cancellation.

**Evidence Paths:** `docs/pro3_active_only_benchmark_protocol.md`, `src/phase_f/eval/pro3_protocol_audit.py`, `results/v5.0/phase_f/architecture_pareto/pro3_protocol_audit_summary.json`.

---

### Q13 (Pareto Frontier Across 3 Tiers)
**Question:** What is the quantitative cost/channel/latency vs attenuation/coverage Pareto frontier separating mathematical upper bounds, physically plausible research, and engineering prototypes?

**Direct Quantitative Answer (`results/v5.0/phase_f/architecture_pareto/`, `v5.0_m3_pareto_rev1`, `155` entries):**
1. **`MATHEMATICAL_UPPER_BOUND` (`TIER_O_ORACLE_BOUND`):** `25` entries (`21` nondominated), max `80–250 Hz = 17.2134 dB`, max 4-band mean = `13.8061 dB`. (Unachievable in causal closed loop because of positive lookahead/oracle preview.)
2. **`PHYSICALLY_PLAUSIBLE_RESEARCH` (SI-verified causal `<= 64–128 ch`):** `68` entries (`30` nondominated), max `80–250 Hz = 8.0339 dB`, max 4-band mean = `4.4059 dB`.
3. **`POTENTIAL_ENGINEERING_PROTOTYPE` (mechanically realizable `<= 32–48 ch`, embedded DSP feasible):** `62` entries (`28` nondominated), max `80–250 Hz = 8.0339 dB`, max 4-band mean = `4.4059 dB`.
No causal architecture in Tiers 2 or 3 approaches `10 dB` mean `80–250 Hz` or `>= 80%` `cov_target`. Note that `pareto_frontier_tiers.csv` `max_worst_p05_amp_db` aggregates the 4 priority bands (`30–1000 Hz`), whereas `f2_summary.json` (`27.149 dB`) and `f4_acceptance_verdict.json` (`11.742 dB`) include exploratory `1000–2000 Hz`.

**Evidence Paths:** `results/v5.0/phase_f/architecture_pareto/{pareto_frontier_tiers.csv,pareto_summary.json,pareto_frontier.png}`.

---

### Q14 (Embedded DSP & Hardware Readiness)
**Question:** What are the real-time MMACS/s, SRAM, `K_io` I/O latency, and fixed-point precision margins of the leading Phase F controller, and why is PCB/hardware sign-off still `NO-GO` / `NOT_VERIFIED`?

**Direct Quantitative Answer:**
- **M6.3 / Phase F Partitioned TDM DSP Workload (`B=8` bank, `R=4, E=4, M_v=16, L_w=48, fs=4800 Hz, k_io=2`):**
  - **`18.47 FG + 1,019.95 BG = 1,038.417 MMACS/s`** and **`1,094.5 KB` SRAM** -> `ADSP-21569` utilization **`65.8%` SRAM** and **`86.5%` CPU** (`TIGHT_SRAM_OR_CPU`).
  - Full-array `24–44 ch` (`R=4..7`) centralized foreground scales to `55.027–171.830 MMACS/s`, while dense centralized `M_v = 60` RLS explodes to **`17,368–152,320.062 MMACS/s`** and **`11.16–76.06 MB` SRAM** up to `(B=44, R=7)` (note `(B=44, R=4)` is `100.723 MMACS/s` FG / `52,648 MMACS/s` RLS / `28.30 MB` SRAM, all `INSUFFICIENT`).
- **`F4` Simulated Scheduler (`heapq`, `M2-F4-A1-02`):** `mean = 129.816 us`, **`p99 = 286.623 us`** (`> 208.3 us` real-time sample period at `4800 Hz`), `0` overruns vs `fg_budget_us = 1000` harness, `451,752 B` RAM.
- **Why Hardware/PCB Sign-Off is `NO-GO` / `NOT_VERIFIED`:** (i) **`HARDWARE_MCU_TIMING = NOT_VERIFIED`** and **`chipset_locked = False`** (no DMA/ISR measurements on real DSP silicon); (ii) `286.6 us` host `p99` already exceeds `1/4800 s`; (iii) `K_io` latency sensitivity collapses `80–250 Hz` performance above `k_io = 2`; and (iv) scientific feasibility failed (`4.493 dB` occupied `80–250 Hz`), eliminating justification for PCB spin.

**Evidence Paths:** `results/v5.0/phase_f/f4_occupied_room/{f4_acceptance_verdict.json,f4_summary.json}`, `results/v5.0/phase_f/architecture_pareto/{pareto_summary.json,manifest.json}`.

---

### Q15 (Final Program Verdict)
**Question:** Under what exact physical, architectural, sensing, and disturbance-floor conditions (if any) can room-scale active-only ANC approach `30/30/25/20 dB` at `>= 95%` coverage, and what is the definitive Phase F recommendation (`GO` / `CONDITIONAL_FEASIBILITY` / `PIVOT_ARCHITECTURE` / `HOLD`)?

**Direct Quantitative Answer:**
1. **Exact Conditions Required for `20–28 dB` (Even Mathematically):** Non-causal preview (`lookahead_taps > 0`), observable multi-surface flanking/interior floors bounded strictly by $r_{\text{unobs}} \le 0.01$ ($\Delta_{\max} \ge 20\text{ dB}$; $r_{\text{unobs}} \le 0.001$ for `30 dB`), zero secondary-path phase aliasing (`d < lambda/2`), and high-authority `44–96 ch` aperture + multi-surface actuators — yielding `27.192 dB` (`F1`), `28.339 dB` (`F2`), and `21.47 dB` (`F3`) **only** in non-causal `TIER_O`.
2. **Occupied Causal Reality (`TIER_CL`):** Under realistic causal closed-loop streaming (`k_io >= 2`, commissioned drift, `[0, N)` SI limits), attenuation hits a wall at **`4.493 dB` (`80–250 Hz`)** and **`0.599 dB` (`250–500 Hz`)** with `cov_target <= 1.82%` and `max_worst_p05_amp_db = 11.742 dB`.
3. **Definitive Phase F Recommendation:** **`CAUSALITY_LIMITED` / `HOLD` (with `PIVOT_ARCHITECTURE` for any narrow future R&D and Track A M7 = `NO-GO`)**. `PF_FINAL` and `PF_RESERVE` remain intentionally sealed under Section 15 stopping rules. Any further physical-acoustics research must abandon purely reactive/room-field active cancellation and pivot to **passive-active acoustic metamaterial transmission barriers paired with ultra-low-latency exterior/eaves lookahead sensors**, before reconsidering real-time DSP prototyping.

**Evidence Paths:** `results/v5.0/phase_f/report_phase_f_main.md`, `results/v5.0/phase_f/f4_occupied_room/f4_acceptance_verdict.json`, `results/v5.0/phase_f/architecture_pareto/pareto_summary.json`.
