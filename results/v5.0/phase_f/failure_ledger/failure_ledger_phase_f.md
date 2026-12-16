# AAS-Bar V5.0 Phase F — Consolidated Failure, Defect, & Stopping-Boundary Ledger (`M0–M2`)

Records all historical failures carried forward (`BUG-001..BUG-063`, `FL-M60`, `FL-M61`, `FL-E0..E7`), M0 forensic resolutions (`F0_INTEGRITY_GATE_PASS`), M1 decision-experiment verdicts (`EXP-01..EXP-03`), M2 physics/control stopping boundaries (`F1–F4`), sealed-split preservation (`PF_FINAL`/`PF_RESERVE`), permanent/open `NOT_VERIFIED` boundaries, and non-blocking review disclosures without omission.

---

## 1. Historical Continuity (`BUG-001..BUG-056`, Track A M6, & Phase E)

- **Historical Bug Continuity (`BUG-001..BUG-056`):** Carried forward from `results/v4.2/phase_d1/failure_ledger.json`, `results/v4.2/phase_e/failure_ledger_phase_e.md`, and Track A M6 ledgers (`failure_ledger_m60.md`, `failure_ledger_m61.md`), preserving frozen Phase E/D.1 modules (`0` bytes `git diff` across `src/evaluation/*`, `src/physics/*`, `src/dsp/*`, `src/optimization/*`, and `configs/rooms/phase_d1_splits.yaml`).
- **Track A M6 (`M64_M4=FAIL`, `M64_M5=FAIL`, `M7=NO-GO`):** Historical `A0_frozen_d1` on 108 MC rooms yielded `1.3803 dB` mean traffic attenuation (`SI=99.07% < 100%`, `p05<=1dB=93.06% < 95%`, `cov6=0.31%`), while `A6_m62_extended_fir_robust` was evaluated only on 11 unperturbed historical rooms (`5.276 dB`).
- **Phase E3 (`FL-E3-01`):** Frozen `arch_bundle_e.py` Family `F` exhibited pre-arrival causality `1.044e-6 > 1e-6` due to frozen liner truncation; Phase F enforces Kramers-Kronig minimum-phase causal cepstral liners (`<= 1e-6` verified in F0).
- **Phase E7 (`Verdict=PIVOT`, `2/7` screening gates on `Y01–Y12`):** Best commissioned architecture `I_coplanar_huygens_metasurface` achieved `4.95/4.68/0.44/0.13 dB` (`worst_p05=0.014 dB`, `SI=100%`) against `10/10/6/3 dB` screening due to `-18 dB` flanking + `-24 dB` interior noise floors and causal/aperture bandwidth limits.

---

## 2. M0 Forensic Resolution (`F0_INTEGRITY_GATE_PASS`)

All M0 checks (`F0_M01..F0_M12`) passed under `src/phase_f/integrity/*` (`18/18` unit tests in `tests/unit/test_phase_f_m0_integrity.py`; reviewed `APPROVED` in `review_by_agent4_m0.{md,json}`):

- **`BUG-057..BUG-063` Forensic Reproduction & Remediation:**
  - `BUG-057`: Isolated `K_io in {1, 2, 4, 8, 16}` (`block_size_samples`, `io_delay_samples`, `electrical_delay_us`) in `src/phase_f/control/kio_latency_controller.py`.
  - `BUG-058`: Replaced Track A `PerturbedMonteCarloPlant` (`track_a_m61_montecarlo.py:513-526`) i.i.d. random mixing (`w_eval`/`w_virt`/`w_mon`, coherence `0.0195`) with physically consistent 3D ISM/Helmholtz disturbance propagation (`src/phase_f/physics/physical_mc_disturbance.py`, spatial coherence `>= 0.992`).
  - `BUG-059`: Established matched paired `A0` vs `A6` MC evaluation harness (`src/phase_f/control/paired_mc_controllers.py`).
  - `BUG-060`: Enforced disjoint `BenchmarkTier` enum (`TIER_O_ORACLE_BOUND`, `TIER_S_OFFLINE_SIM`, `TIER_CL_CLOSED_LOOP`, `TIER_A_ACOUSTIC_FIXTURE`) in `reporting_schema.py`.
  - `BUG-061`: Mandated explicit `OracleScopeMetadata` on every `TIER_O_ORACLE_BOUND` row (`grid_name`, `n_eval_points`, `fir_len_taps`, `lookahead_taps`, `n_channels`, `n_refs`, `reg_rel`, `sensor_assumptions`).
  - `BUG-062`: Implemented 6-state `DependencyStatus` enum (`PASS`, `FAIL`, `NOT_TESTED`, `NOT_VERIFIED`, `INVALID`, `NOT_APPLICABLE`) in `dependency_graph.py`, normalizing legacy `"NOT VERIFIED"` -> `"NOT_VERIFIED"` without defaulting missing evidence to `PASS`.
  - `BUG-063`: Enforced full band-specific coverage (`cov_3/6/10/15/20/25/30db_pct`) and unclipped `oracle_retention_eta_pct` in `StandardResultRow`.
- **Legacy Phase E Integrity Defects Remediated Without Mutating Frozen Files (`src/phase_f/integrity/splits_f.py`):**
  - `DEF-E7-FREEZE`: Resolved `phase_e7_benchmark.py:179` key mismatch (`verify_phase_f_freeze_manifest` checks `config_sha256`, `dataset_sha256`, `shortlist_sha256`, and `git_tree_sha`).
  - `DEF-E0-RELPATH`: Resolved `split_audit.py` relative-path bypass via `os.path.abspath(...)` normalization before `/data/`, `/results/`, `/configs/` matching, permanently blocking `YA01–YA06` (`0` reads) and blocking `PF_FINAL`/`PF_RESERVE` in `development` mode with one-shot `unseal_once` lock governance.
  - `DEF-E5-IFACE`: Logged frozen `phase_e5_transmission_first.py:196,238` defect (`d_iface_clean` omitting flanking/interior; `enforce_convergence=False`) and enforced full disturbance + `solver_normal_rel_residual <= 1e-5` across all Phase F physics/control solvers.
- **`1.5 cm / 300–400 Hz` TF Uncertainty (`tf_uncertainty.py`):** Proved free-field `1.5 cm` displacement alone produces only `4.72°` (`300 Hz`) / `6.30°` (`400 Hz`) / `15.74°` (`1000 Hz`); `±45°` phase uncertainty above `245–400 Hz` arises from the combination of 3D reverberant modal spatial gradients (ISM P95 `8.5–10.2°`), sparse 24-pt spatial aliasing above `f_Nyq = 245.0 Hz` + RMT extrapolation error, `±0.25 sample` clock offset (`9.00° @ 400 Hz`), `0.6 dB` orientation, and `18 dB` probe SNR.

---

## 3. Milestone M1 Findings (`EXP-01`, `EXP-02`, `EXP-03` + Stage Gate)

- **`EXP-01` (`v5.0_exp01_rev2` — `Track A M7 = NO-GO`):**
  - **21-Room Historical Anchor (`A0`, `K_io=1`):** `5.1615 dB` mean traffic attenuation (95% CI `[4.9341, 5.4084] dB`).
  - **16-Factor Paired CRN (`N_mc = 24`):** Nominal D.1 `5.6151 dB` -> Full physical M6.1 `1.2510 dB` (`-4.3642 dB` sum of `F01..F15` waterfall deltas), with dominant losses from spatial coherence (`-2.084 dB` seq / `-2.872 dB` AOI), `K_io=4` & electrical delay (`-0.542 dB` seq / `-1.796 dB` AOI), room geometry (`-1.306 dB`), and flanking/interior disturbance (`-0.556` / `-0.278 dB` seq). Paired `K_io in {1,2,4,8,16}` sweep (`BUG-057`): `1.7355 -> 1.5764 -> 1.2510 -> 0.5034 -> 0.1834 dB`. `BUG-058` i.i.d. mixing artifact inflated `N_mc=24` by `+0.3376 dB` (`1.5886` vs `1.2510 dB`).
  - **Matched `N_mc = 108` (`BUG-059`, `864` rows):** `A0_K4_phys3d = 1.3067 dB` (`SI=100.0%`), `A6_K4_phys3d = 1.2342 dB` (`SI=99.54%`, `MC076` `max_x_peak_mm=5.1917`), `A0_K1_phys3d = 1.8849 dB` (`SI=100.0%`), `A0_K4_bug058_iid = 1.4928 dB` (`SI=99.54%`, `MC030` `max_x_peak_mm=5.1111`). All 4 arms fail M7 gates -> **`Track A M7 = NO-GO`**.
- **`EXP-02` (`v5.0_exp02_rev2` — `M1-01..M1-07` Resolved):**
  - Prior review findings `M1-01..M1-07` resolved and verified (`review_by_agent3_m1.{md,json}`): `576/576` non-Oracle rows `<= 1e-5` (`max = 9.984e-7`), `54/54` attribution runs `<= 1e-5`, genuine closed-loop `TIER_CL` with `[0, N)` SI bounds (`864/864 = 100%`), `OracleScopeMetadata` (`reg_rel=1e-5`, `lookahead_taps=32768`), chunked RAM discipline (`peak_tracemalloc_mb = 3071.37 < 4096 MB`, `peak_rss_gb = 2.2152 GB`).
  - Quantified irreducible unobservable flanking/interior floor across `PF_DEV_01..04, PF_VAL_01..02`: `mean_r_unobs_room = 0.00714`, `mean_delta_max_floor_db = 21.98 dB` (`19.40..26.56 dB`), plus F6/F7 causal delay & controller losses (`-5.45` / `-4.64 dB` at `80–250 Hz`).
- **`EXP-03` (`v5.0_exp03_rev2` + `exp03_stage_gate.json`):**
  - Evaluated `Arch_A..Arch_F` across `R1..R5` (`1296/1296` rows valid, `1080/1080 <= 1e-5`, `100%` SI).
  - **Pruned (`PIVOT_ARCHITECTURE`):** `Arch_A_boundary_field_first` (`R5 80-250 = 4.170 dB`, `max_p05 = 2.937 dB`) and `Arch_B_impedance_field_first` (`R5 80-250 = 4.733 dB`, `max_p05 = 1.970 dB`).
  - **Authorized for M2 under Section 15 constraints (`GO_TO_M2_F1_F3_WITH_SECTION_15_CONSTRAINTS`):** `Arch_C` (`CONDITIONAL_FEASIBILITY`) & `Arch_D` (`GO`) for pure-aperture `F1–F2`; `Arch_E` & `Arch_F` (`INSUFFICIENT_OBSERVABILITY`) escalated for `F3` flanking observability.

---

## 4. Milestone M2 Physical Stopping Boundaries (`F1–F4`, Commit `d72d802`)

- **M2 Review Findings Resolved (`M2-F1F3-01..03`):**
  - `M2-F1F3-01`: Fixed `PF_DEV_05` ND65-4 `TIER_O` SI excursion overshoot via 0.02 HF weight floor + iterative `1.02` backoff (`864/864` constrained F1, `648/648` F2, `648/648` F3 pass `[0, N)` SI bounds).
  - `M2-F1F3-02`: Removed premature `del dense_d` in `elif spec_src == 'h2':` branch of `f1_f3_discovery.py`.
  - `M2-F1F3-03`: Reconciled `report_f2.md` hotspot band scope (`27.149 dB` in exploratory `1000–2000 Hz` `TIER_O` vs `<= 14.38 dB` priority `TIER_O` and `<= 6.08 dB` `TIER_S/CL`) and unified `evaluation_protocol_version = v5.0_m2_f1_f3_rev2`.
- **`F1` — Single-Path Breakthrough (`CAUSALITY_AND_AUTHORITY_LIMITED`):**
  - Even with zero flanking/interior floor (`r_unobs = 0`), `30 dB` target is missed: ideal `TIER_O` peaks at `27.192 dB` (`30–80 Hz`, `96 ch`), `17.165 dB` (`80–250 Hz`), `6.006 dB` (`250–500 Hz`), `4.398 dB` (`500–1000 Hz`); causal `TIER_S` peaks at `8.034 dB` (`80–250 Hz`, `48 ch`) and `3.268 dB` (`30–80 Hz`, `96 ch`) (`576/576` `<= 1e-5`, `0` unstable modes).
- **`F2` — Complete Active Interface (`CAUSALITY_LIMITED`):**
  - Multiscale solver chain verified (`FEM/FD max diff = 0.4104 dB <= 0.5 dB`, `1D passivity err = 4.44e-16`, `reciprocity err = 1.02e-14`, `causal pre-arrival ratio = 2.54e-9`).
  - Ideal `TIER_O` clears `25 dB` at `30–80 Hz` (`28.339 dB`, `F2_L1_L2_L3_hierarchical`), whereas causal `TIER_S` reaches at most `5.405 dB` (`80–250 Hz`) and `1.185 dB` interface `w_out` attenuation (`432/432` `<= 1e-5`, `648/648` SI compliant; exploratory `1000–2000 Hz` `TIER_O` hotspot `27.149 dB`).
- **`F3` — Multi-Surface Disturbance Control (`CONDITIONAL_FEASIBILITY`):**
  - Exact floor law `Delta_max = -10*log10(r_unobs)` verified across 60 rows (`max residual = 0.0 dB`).
  - Ideal `TIER_O` reaches `21.470 dB` (`30–80 Hz`, `>= 20 dB`), whereas causal `TIER_S` reaches `7.207 dB` (`80–250 Hz`) / `5.110 dB` (`30–80 Hz`), and `TIER_CL` reaches `5.990 dB` (`80–250 Hz`) / `5.666 dB` (`30–80 Hz`) (`432/432` `<= 1e-5`, `648/648` SI compliant). Desired-sound preservation passes (`max |dL| = 0.0008 dB`, `NMSE = -40.4357 dB`, `speech = 99.993%`), while cross-channel MIMO coupling leaves isolated `mean_atten_flanking = -1.806 dB` and `mean_atten_interior = -1.594 dB`.
- **`F4` — Occupied-Room Causal Streaming ANC (`CAUSALITY_LIMITED`):**
  - 7-Dimension Verdict (`f4_acceptance_verdict.json`, `144` rows `TIER_CL_CLOSED_LOOP`, `30` desired-preservation rows, `112` regime-matrix rows):
    - `Scientific feasibility`: **`FAIL`** (`80–250 Hz` bounded mean `4.493 dB`, max airborne `8.36 dB < 20 dB`, `max_worst_p05_amp_db = 11.742 dB > 1.0 dB` in `1000–2000 Hz`; screening targets missed in both bounded and unconstrained regimes)
    - `Numerical verification`: **`PASS`** (`144/144 <= 1e-5`, `max = 3.990e-6`, `0` A/B/C mismatches)
    - `Causal simulation`: **`PASS`** (`144/144` `[0, N)` SI = `100%`, `heapq` FG/BG `0` overruns / `0` BG deadline misses, desired-sound `max |dL|=0.0053 dB`, `NMSE <= -32.18 dB`, `speech >= 99.994%`)
    - `Robustness`: **`FAIL`** (unconstrained moving-occupant screening missed, `80–250 Hz` `3.411 dB`, `max_worst_p05_amp_db = 11.742 dB`)
    - `Physical implementation feasibility`: **`PASS`** (`44` ND91-4 drivers with verified `Xmax/Vmax/Pmax`, `100%` SI, `451.8 KB` streaming RAM)
    - `Experimental validation`: **`NOT_VERIFIED`**
    - `Product readiness`: **`NOT_VERIFIED`** (`hardware_readiness = NO-GO`)
- **Why `PF_FINAL` & `PF_RESERVE` Remain Sealed (`0` Reads, `phase_f_unseal_lock.json` Absent):**
  - Under `SPEC.md` §2.3 & §5 M2, `PF_FINAL` (`PF_FINAL_01..12`) and `PF_RESERVE` (`PF_RESERVE_01..06`) are reserved strictly for **one-shot post-freeze confirmatory evaluation** after a candidate architecture clears `PF_DEV`/`PF_VAL` feasibility gates.
  - Because `F1–F4` hit Section 15 stopping boundaries on `PF_DEV_01..06` and `PF_VAL_01..06` (`Scientific feasibility = FAIL`, `CAUSALITY_LIMITED`), unsealing `PF_FINAL` or `PF_RESERVE` is neither justified nor permitted; preserving both seals keeps the confirmatory splits uncontaminated (`0` reads across `YA01–YA06`, `PF_FINAL`, and `PF_RESERVE`).

---

## 5. Permanent & Open `NOT_VERIFIED` Boundaries (Strict Retention Policy)

- `PRO3_ACTIVE_ONLY_BENCHMARK = NOT_VERIFIED` (`NOT VERIFIED` in frozen `gates.py`; no independent controlled-fixture ON/OFF dataset meeting `docs/pro3_active_only_benchmark_protocol.md`)
- `HARDWARE_MCU_TIMING = NOT_VERIFIED` (cycle-model projection only; zero bare-metal MCU/DSP timing measurements)
- `EXPERIMENTAL_LAB_VALIDATION = NOT_VERIFIED` (simulation-only study; zero physical room/anechoic/impedance-tube testing)
- `THERMAL_TRANSIENT_MODEL = NOT_VERIFIED` (steady-state `Pmax` and `0.25s` window enforced; voice-coil thermal transient model unverified)
- `ASAC_DAEX32EP_4_XMAX = NOT_VERIFIED` (missing in manufacturer datasheet; exploratory `1.0 mm` assumption flagged in `H8`)
- `PCB_OR_PRODUCT_READINESS = NO-GO` (`chipset_locked = False`; Track A `M7 = NO-GO`; `F4 Product readiness = NOT_VERIFIED`)

---

## 6. Tracked Non-Blocking Disclosures (From Independent Reviews `M0–M2`)

- **M0 (`review_by_agent4_m0`):**
  - `M0-02`: `f0_audit.py` `pre_edit_baseline_pytest_unit` is a static historical reference dict (`106/106` pre-edit baseline).
  - `M0-03`: `tf_uncertainty.py` `rmt_aliasing_phase_p95_deg` (`45.12° @ 400 Hz`) is a parametric aliasing envelope above `f_Nyq = 245.0 Hz` alongside empirical 3D ISM gradients (`10.08° P95`) and empirical 24-pt RMT residual (`173.6–177.5°`).
  - `M0-05`: `splits_f.py` `_phase_f_audit_hook` uses `_ALLOW_PHASE_F_UNSEALED_SPLIT` module state (per-instance `assert_room_authorized` enforces `_unlocked_splits_in_session`; `PF_FINAL`/`PF_RESERVE` remain sealed).
- **M1 (`review_by_agent1_m1`):**
  - `M1-A1-01`: `exp01_sensitivity.csv` `sobol_first_order`/`sobol_total_order` are normalized grouped AOI/LOO mean-squared shares (`sum=1.0`), not Saltelli variance ratios (`G2` `S_Ti < S_i`; `G5` `S_Ti=0.4951` driven by `MC024` `loo_F15=+12.17 dB`).
  - `M1-A1-02`: `EXP-01` paired-24 ablations use `short_window=True` (`4.5/6.0 s`, `ism_order=3/5`) vs `14.0 s / order 6` (anchor) and `6.5 s / order 3` (`N_mc=108`).
  - `M1-A1-03`: `EXP-03` `R1_S == R4_S` (`r4_s = r1_s`), `Arch_A/B` `R1_S == R2 == R3 == R4`, `209/1296` rows `worst_p05_amp_db > 1.0 dB` (properly scoped by `exp03_stage_gate.json`).
  - `M1-A1-04`: `M0/M1` manifests recorded `git_dirty=true` prior to commit `4b9a8a5`.
- **M2 (`review_by_agent4_m2_f1_f3`, `review_by_agent1_m2_f4`):**
  - `M2-F1F3-02` & `M2-F1F3-03` (non-blocking notes): `F3_archF` cross-channel MIMO coupling causes isolated `x_fl`/`x_in` reference slices (`-1.806`/`-1.594 dB`) to differ from total attenuation (`5.11`/`7.21 dB`); `f2_summary.json` `max_hotspot_amp_db = 27.149` originates in exploratory `1000–2000 Hz` `TIER_O`.
  - `M2-F4-A1-01`: F4 `speech_band_preservation_pct` evaluates over `[300.0, 2304.0] Hz` (`0.48 * fs_hz` Nyquist cap at `fs=4800 Hz`).
  - `M2-F4-A1-02`: `heapq` `fg_budget_us = 1000.0 us` reflects Python/Numba harness timing (`p99 = 286.623 us` vs `208.33 us` native sample period at `4800 Hz`; `HARDWARE_MCU_TIMING = NOT_VERIFIED`).
  - `M2-F4-A1-03`: `f4_occupied_room/manifest.json` recorded `git_dirty=true` prior to M2 commit `d72d802`.
