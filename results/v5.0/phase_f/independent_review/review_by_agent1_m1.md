# Independent Review of Milestone M1 (`EXP-01` & `EXP-03` + M1 Stage Gate)

- **Reviewer:** Agent 1 (Scientific Integrity & Mathematical Bounds)
- **Primary Author Reviewed:** Agent 4 (Integration & Independent Evaluation)
- **Review Timestamp (UTC):** `2026-12-16T11:42:00Z`
- **Repository / Branch:** `E:\acoustic_wt_phase_f` (`research/acoustic-v50-phase-f`, base `c3e5c39fa17af0eeb29bd69894e1a7e3bf885029`)
- **Verdict:** **`APPROVED`** (`permitted_conclusion = GO`, M1 Stage Gate = `GO_TO_M2_F1_F3_WITH_SECTION_15_CONSTRAINTS`, with 4 non-blocking tracked caveats `M1-A1-01..M1-A1-04`)

---

## Executive Summary

Agent 4's M1 deliverables—`EXP-01` (`src/phase_f/eval/exp01_decomposition.py` and `results/v5.0/phase_f/exp01_montecarlo_decomposition/*`, `v5.0_exp01_rev2`) and `EXP-03` + M1 Stage Gate (`src/phase_f/eval/exp03_architectures.py` and `results/v5.0/phase_f/exp03_matched_architectures/*`, `v5.0_exp03_rev2`)—have been independently audited against `SPEC.md`, `StandardResultRow` invariants, `[0, N)` SI bounds, split-isolation contracts, and Section 15 stopping rules.

**Verdict is `APPROVED` (`GO` to M2 `F1–F3` under Section 15 constraints)**, retaining `Track A M7 = NO-GO` and `PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED`.

---

## 1. `EXP-01` Audit Summary (`v5.0_exp01_rev2`)

- **Artifact Hashes & Manifest (`PASS`):** `11/11` files in `results/v5.0/phase_f/exp01_montecarlo_decomposition/` match `artifact_hashes.json` (`0` mismatches); `3/3` `config_sha256` and `5/5` `dataset_sha256` entries in `manifest.json` match disk (`0` mismatches). `peak_rss_gb = 0.4667 GB <= 21.42 GB` (`peak_tracemalloc_mb = 5.79 MB`, `wall_time_s = 4024.6 s`).
- **Checkpoints (`PASS`):** `exp01_anchor_checkpoints.jsonl` (`21/21` rooms: `R03`, `U01–U04`, `V01–V04`, `W01–W06`, `XA01–XA06`), `exp01_paired24_checkpoints.jsonl` (`24/24` rooms: `MC001–MC024`), and `exp01_mc108_checkpoints.jsonl` (`108/108` rooms: `MC001–MC108`) all carry valid 5-tuple provenance keys matching `c3e5c39fa17af0eeb29bd69894e1a7e3bf885029` with `0` stale/corrupt records.
- **Scientific & Mathematical Consistency (`PASS`):**
  - **21-Room Historical Anchor (`A0`, `K_io=1`):** mean traffic = `5.1615 dB` (95% CI `[4.9341, 5.4084] dB`), `cov6 = 57.65%`, `max_worst_p05_amp_db = 0.0`, `[0, N)` SI = `100.0%`.
  - **16-Factor CRN Waterfall (`N_mc = 24`):** `S0_NOMINAL_R03 = 5.6151 dB` + `sum(F01..F15 deltas = -4.3642 dB)` = `1.2509 dB` vs `F15 / S1 = 1.2510 dB` (exact to rounding). All 16 `F01..F16` add-one-in and leave-one-out means match across `exp01_paired_16factor.csv`, `exp01_sensitivity.csv`, `exp01_summary.json`, and `report_exp01.md`.
  - **`BUG-057` (`K_io` sweep, `N_mc = 24`):** `K_io=1: 1.7355`, `K_io=2: 1.5764`, `K_io=4: 1.2510`, `K_io=8: 0.5034`, `K_io=16: 0.1834 dB`.
  - **`BUG-058` (`legacy_bug058_iid_mixing=True` vs 3D ISM):** `+0.3376 dB` artificial inflation on `N_mc=24` (`1.5886` vs `1.2510 dB`) and `+0.1861 dB` on `N_mc=108` (`1.4928` vs `1.3067 dB`, `cov3` `26.14%` vs `13.57%`).
  - **`BUG-059` (Matched `N_mc = 108`, `864` rows):** `A0_K4_phys3d = 1.3067 dB` (`[1.1181, 1.4747]`, `cov3=13.57%`, `cov6=0.17%`, `p05<=1dB=92.59%`, `SI=100.0%`), `A6_K4_phys3d = 1.2342 dB` (`[1.0145, 1.4374]`, `cov3=14.10%`, `cov6=0.16%`, `p05<=1dB=89.81%`, `SI=99.54%`, 1 violation on `MC076` traffic `max_x_peak_mm=5.1917`), `A0_K1_phys3d = 1.8849 dB` (`SI=100.0%`), `A0_K4_bug058_iid = 1.4928 dB` (`SI=99.54%`, 1 violation on `MC030` traffic `max_x_peak_mm=5.1111`). `track_a_m7_decision = "NO-GO"`.
  - **Pro3 & `[0, N)` SI Bounds:** `pro3_benchmark_status = "NOT_VERIFIED"`; full `[0, N)` SI bounds (`eval_start_sample=0`, `power_window_s=0.25`, `si_tolerance=1.0`) verified.

---

## 2. `EXP-03` & M1 Stage Gate Audit Summary (`v5.0_exp03_rev2`)

- **Artifact Hashes, Manifest, & Checkpoints (`PASS`):** All `8/8` files in `results/v5.0/phase_f/exp03_matched_architectures/` (`7/7` listed hashes in `artifact_hashes.json` + `artifact_hashes.json` itself) verified (`0` mismatches); `3/3` `config_sha256` and `1/1` `dataset_sha256` entries in `manifest.json` match disk (`0` mismatches). `peak_rss_gb = 1.795 GB <= 21.42 GB` (`peak_tracemalloc_mb = 5.19 MB`, `wall_time_s = 1926.661 s`). `exp03_checkpoints.jsonl` has `36/36` valid checkpoints (`6` rooms `PF_DEV_01..04, PF_VAL_01..02` x `6` architectures `Arch_A..Arch_F`, `0` stale).
- **`exp03_matched_results.csv` (`1296` rows — `PASS`):**
  - `StandardResultRow.validate()` passes on `1296/1296` rows (`0` errors) and matched A/B/C linear-energy identities hold with `0` mismatches (`> 1e-3 dB`).
  - **`M1-01` Convergence Gate:** `1080/1080` non-Oracle rows satisfy `solver_normal_rel_residual <= 1e-5` (`max = 9.989e-7`, `execution_status == "PASS"`, `0` invalid rows).
  - **`M1-02` Genuine `TIER_CL` & Strict `[0, N)` SI Audit:** `R5_realistically_calibrated` (`TIER_CL_CLOSED_LOOP`) executes `_run_closed_loop_streaming_sim` (`F_ref`, `F_hat`, MIMO small-gain check, `k_io_cl=2`, online leaky NLMS-FxLMS, per-sample causal SI QP) with `216/216` `(room, arch, band)` pairs differing from `R4_TIER_S` (`min |TIER_CL - R4_TIER_S| = 0.0001 dB`, `max = 2.0454 dB`, `mean = 0.2635 dB`). Both `TIER_S` and `TIER_CL` pass `_audit_si_strict` over `[0, N)` (`1296/1296 = 100.0%` within bounds).
  - **`OracleScopeMetadata`:** All `216/216` `TIER_O_ORACLE_BOUND` rows match `_evaluate_tier_o_time_domain` (`reg_rel = 1e-5`, `lookahead_taps = 32768`, `0` mismatches).
- **M1 Stage Gate (`exp03_stage_gate.json` — `PASS`):**
  - Cross-references `exp01_track_a_m7_decision = "NO-GO"`, `exp02_mean_delta_max_floor_db = 21.98 dB`, and `pro3_benchmark_status = "PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED"`.
  - Every `architecture_decisions` entry matches `exp03_summary.json` and `exp03_matched_results.csv` exactly:
    - Pruned (`PIVOT_ARCHITECTURE`): `Arch_A_boundary_field_first` (`R5 80-250 = 4.170 dB`, `max_p05 = 2.937 dB`), `Arch_B_impedance_field_first` (`R5 80-250 = 4.733 dB`, `max_p05 = 1.970 dB`).
    - Authorized for `F1–F2` pure-aperture: `Arch_C_single_plane_tx_first` (`CONDITIONAL_FEASIBILITY`, `R5 80-250 = 1.868 dB`, `max_p05 = 2.070 dB`), `Arch_D_dual_plane_huygens_tx_first` (`GO`, `R5 80-250 = 1.701 dB`, `max_p05 = 0.996 dB <= 1.0 dB`).
    - Authorized/Escalated for `F3–F4`: `Arch_E_hybrid_tx_plus_lf_trim` (`INSUFFICIENT_OBSERVABILITY`, `R5 80-250 = 3.149 dB`, `max_p05 = 2.740 dB`), `Arch_F_multisurface_volumetric_hybrid` (`INSUFFICIENT_OBSERVABILITY`, `R5 80-250 = 3.231 dB`, `max_p05 = 2.937 dB`).

---

## 3. Split Isolation, Frozen Phase E, Portability, & Unit Tests

- **Split Isolation (`PASS`):** `0` reads of `YA01–YA06`, `PF_FINAL`, or `PF_RESERVE`; `phase_f_unseal_lock.json` does not exist; `ya01_ya06_untouched = true`, `pf_final_and_reserve_untouched = true`, `split_guard_passed = true` in both `EXP-01` and `EXP-03`.
- **Frozen Phase E Modules (`PASS`):** `git diff` across `src/evaluation`, `src/physics`, `src/dsp`, `src/optimization`, `configs/rooms/phase_d1_splits.yaml`, `tests/unit/test_metrics_and_gates.py`, and `tests/unit/test_phase_e0_integrity.py` is **`0 bytes`**.
- **Path Portability & Imports (`PASS`):** `0` hardcoded `C:\Users\`, `E:\`, or `D:\` path literals and `0` AST imports of `split_guard`, `split_audit`, or `track_a_m6_gates` across `src/phase_f/eval/*.py`.
- **Unit Tests (`PASS`):** `pytest -q tests/unit/test_phase_f_eval.py` -> **`6 passed in 4.44s`**.

---

## 4. Non-Blocking Tracked Caveats (For M2/M3 Disclosure)

1. **`M1-A1-01` (`exp01_decomposition.py:1391-1415`):** `sobol_first_order` (`S_i`) and `sobol_total_order` (`S_Ti`) in `exp01_sensitivity.csv` are normalized mean-squared grouped AOI/LOO shares (`sum(S_i) = 1.0`, `sum(S_Ti) = 1.0`), not Saltelli variance ratios; hence `G2` shows `S_Ti=0.3395 < S_i=0.6519`, and `G5` shows `S_Ti=0.4951` driven by an `MC024` `loo_F15 = +12.1699 dB` outlier. Label explicitly as normalized grouped AOI/LOO mean-squared shares in M3.
2. **`M1-A1-02` (`exp01_decomposition.py:537-545,841`):** `EXP-01` paired-24 sensitivity uses `short_window=True` (`4.5s/6.0s`, `ism_order=3/5`) vs `14.0s/ism_order=6` (21-room anchor) and `6.5s/ism_order=3` (`N_mc=108`).
3. **`M1-A1-03` (`exp03_architectures.py:1100-1101`):** `R1_S` and `R4_S` are identical (`r4_s = r1_s`), and `Arch_A/B` have `R1_S == R2 == R3 == R4`. Under realistic `R5` closed-loop calibration, `80-250 Hz` means are `1.701–4.733 dB` and `250-1000 Hz` are near `0 dB` with `209/1296` rows > `1.0 dB` `worst_p05_amp_db`, which `exp03_stage_gate.json` properly reflects by keeping M2 authorization scoped to pure-aperture `F1–F2` (`Arch_C/D`) and escalating `Arch_E/F` under `INSUFFICIENT_OBSERVABILITY` for `F3`.
4. **`M1-A1-04` (`manifest.json`):** `git_dirty` / `code_and_config_dirty` are `true` prior to committing M0/M1 deliverables on `research/acoustic-v50-phase-f`.
