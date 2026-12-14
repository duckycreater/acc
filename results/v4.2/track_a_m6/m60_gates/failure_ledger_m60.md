# Track A — M6.0 Failure Ledger (`results/v4.2/track_a_m6/m60_gates/`)

- **Baseline Under Evaluation:** Frozen Phase D.1 architecture (`boundary_frame_asym`, 6 bars, `dayton_nd91_4`) + `DualRateAntiWindupBlockRLSD` (`cvar_tail_weight=0.0`, `reg_lambda_rel=0.0035`) + `M3_multisine_bayesian_rir` commissioning
- **Run Provenance (`manifest.json` & `gate_verdict.json`):** `git_sha=240268e07daf79eb8f63e21f364be824880b57e6`, `random_seed=20261212`, `smoke_mode=false`, `n_workers_used=1`, `wall_time_s=5586.89`, `system_ram_used_gb=17.092`
- **Overall M6.0 Verdict:** `M6.0 MANDATORY GATES FAIL (13/15 PASSED)` — **0 M6.0 code bugs**; both mandatory failures (`M60_G6`, `M60_G8`) are genuine frozen D.1 baseline limitations exposed by M6.0 gate restoration and logged as primary remediation targets for **M6.1** (multi-seed commissioning coverage) and **M6.2** (robust controller research).
- **Split Isolation:** `0` sealed split accesses (`configs/rooms/phase_d1_splits.yaml`, `Y01–Y12`, `YA01–YA06`, `X01–X12`, `XA01–XA06`, `FINAL_TEST`, `RESERVE` untouched).

---

## 1. Failure Entry `FL-M60-01`: `M60_G6_TRAFFIC_GLOBAL_AND_COVERAGE` (`FAIL`)

### 1.1 Measured Evidence (`gate_verdict.json`, `per_room_noise_results.csv`)
- **Gate Rule:** Overall 6B `boundary_frame_asym` `traffic` mean AND every evaluated regression suite (`regression_c1` `U01–U04`, `regression_c2` `V01–V04`, `regression_d` `W01–W06`) must achieve `mean_dl_db >= 3.0 dB`, `mean_cov3_pct >= 60.0%`, and `mean_cov6_pct >= 20.0%`.
- **Overall (`16` 6B `boundary_frame_asym` traffic episodes):** `global_dl_db = 5.130 dB`, `cov3_pct = 92.08%`, `cov6_pct = 28.52%` (PASS overall).
- **Failing Suite (`regression_c1`, `U01–U04`):** `mean_dl_db = 4.779 dB`, `mean_cov3_pct = 91.00%`, **`mean_cov6_pct = 17.00% < 20.0%` (FAIL)**.
- **Additional Non-Gated Suite Observation (`val`, `R07`):** `mean_dl_db = 4.772 dB`, `mean_cov3_pct = 92.33%`, **`mean_cov6_pct = 17.67% < 20.0%`** (excluded from `eval_suites` in `track_a_m6_gates.py:284`, documented here for transparency).

### 1.2 Per-Suite & Per-Room `traffic` Breakdown (6B `boundary_frame_asym`)

| Suite | Rooms | Mean `global_dl_db` (Req >= 3.0) | Mean `cov3_pct` (Req >= 60.0%) | Mean `cov6_pct` (Req >= 20.0%) | Included in `min_suite`? | Status |
|---|---|---|---|---|---|---|
| `dev` | `R03` | `5.963` | `96.33%` | `52.67%` | No | PASS |
| `val` | `R07` | `4.772` | `92.33%` | `17.67%` | No | `< 20.0%` observed |
| **`regression_c1`** | **`U01–U04`** | `4.779` | `91.00%` | **`17.00%`** | **Yes** | **FAIL** |
| `regression_c2` | `V01–V04` | `5.018` | `88.50%` | `27.50%` | Yes | PASS |
| `regression_d` | `W01–W06` | `5.359` | `94.44%` | `34.67%` | Yes | PASS |
| **Overall** | **All 16 rooms** | `5.130` | `92.08%` | `28.52%` | Overall check | PASS (`min_suite` FAILS) |

Per-room `traffic` metrics for `regression_c1` (`U01–U04`), `val` (`R07`), and `< 20%` rooms in passing suites (`per_room_noise_results.csv`):
- `U01` (`regression_c1`): `global_dl_db = 4.683 dB`, `cov3_pct = 90.00%`, **`cov6_pct = 12.00%`**
- `U02` (`regression_c1`): `global_dl_db = 4.504 dB`, `cov3_pct = 87.33%`, **`cov6_pct = 16.33%`**
- `U03` (`regression_c1`): `global_dl_db = 5.111 dB`, `cov3_pct = 95.67%`, **`cov6_pct = 18.00%`**
- `U04` (`regression_c1`): `global_dl_db = 4.818 dB`, `cov3_pct = 91.00%`, `cov6_pct = 21.67%`
- `R07` (`val`): `global_dl_db = 4.772 dB`, `cov3_pct = 92.33%`, **`cov6_pct = 17.67%`**
- Passing-suite rooms with individual `cov6_pct < 20%`: `V02` (`18.67%`), `V03` (`3.33%`), `W06` (`13.33%`).

### 1.3 Root Cause & Remediation Plan
- **Root Cause:** Historical Phase C.2 (`V01–V04`) and Phase D (`W01–W06`) did not evaluate the frozen D.1 controller (`DualRateAntiWindupBlockRLSD` + `boundary_frame_asym` 6B) on `U01–U04`. Diagnostic verification confirmed `boundary_frame_asym` 6B (`cov6 = 17.00%`) outperforms `boundary_array` 6B (`cov6 = 7.09%`) on `U01–U04`, proving the shortfall is a genuine spatial-coverage limitation of the uniform-weighted, fixed-regularization frozen D.1 controller rather than a topology or runner regression.
- **M6.2 Remediation Target:** Frequency-dependent regularization, constrained filtered-X optimization, and confidence-aware virtual sensing to raise `>= 6 dB` spatial coverage across `U01–U04` (`regression_c1`) and `R07` (`val`) without violating `[0, N)` SI bounds.

---

## 2. Failure Entry `FL-M60-02`: `M60_G8_WORST_P05_AMPLIFICATION` (`FAIL`)

### 2.1 Measured Evidence (`gate_verdict.json`, `per_room_noise_results.csv`, `commissioning_audit.csv`)
- **Gate Rule:** `worst_p05_amp_db <= 1.0 dB` across all 93 evaluated `(room, topology, noise_type)` episodes.
- **Distribution Across 93 Episodes:**
  - `91 / 92` `boundary_frame_asym` 6B episodes: `worst_p05_amp_db = 0.000 dB` (`p05_signed_db` between `+1.454 dB` and `+5.695 dB`).
  - `1 / 1` `boundary_array` 4B episode (`U04`, `traffic`): `worst_p05_amp_db = 0.286 dB` (`p05_signed_db = -0.2859 dB`, PASS).
  - **Sole Failing Episode (`1 / 93`):** **`W05` (`regression_d`, `boundary_frame_asym`, 6 bars, `noise_type = hvac`)** (`per_room_noise_results.csv:83`):
    - `global_dl_db = 0.111 dB` (vs `7.601–9.224 dB` for `hvac` in `W01–W04, W06`)
    - `cov3_pct = 69.67%`, `cov6_pct = 26.33%`
    - `p05_signed_db = -2.346 dB` -> **`worst_p05_amp_db = 2.346 dB > 1.0 dB` (FAIL)**
    - `cvar_5pct_db = -9.395 dB`, `hotspot_gt_1db_pct = 7.0%` (`21 / 300` validation points amplified `> +1 dB`)
    - `max_v_peak_v = 7.8691 V`, `max_x_peak_mm = 3.3308 mm` (`65.31%` `Xmax`), `max_p_active_w = 0.2583 W`, `max_p_window_025s_peak_w = 0.6188 W`, `within_full_episode_si_bounds = True`, `min_mimo_gm_db = 14.3 dB`.
- **Supporting `W05` Context:**
  - All 7 other `W05` noise classes pass `worst_p05_amp_db = 0.0 dB`, but all 7 show nonzero `hotspot_gt_1db_pct` (`0.67%` for `speech`; `1.0%` for `traffic`, `karaoke`, `construction`, `rain`, `mixture_traffic_speech`, `transient_impact`).
  - `W05` has the worst RMT held-out NMSE of all 16 rooms (`commissioning_audit.csv:16`: `sequential_rmt_heldout_nmse_db = -13.257 dB`, `sequential_rmt_worst_mic_nmse_db = -9.368 dB`) while passing both SPE gates (`wall_monitor_spe_modal_db = -25.247 dB`, `sequential_roving_spe_modal_db = -22.761 dB`).

### 2.2 Root Cause: Commissioning-Seed Sensitivity + `cvar_tail_weight=0.0` Mechanism
Read-only diagnostic isolation (`teamwork_explorer_m60_r3_diag/handoff.md`) established:
1. **Not a near-zero denominator artifact:** `near0 = 0`; the worst-5 validation points in `W05 hvac` have baseline pressures `p_off_rms = [0.0825, 0.0707, 0.1020, 0.0706, 0.1449] Pa` (median `0.1006 Pa`) amplified to `p_on_rms = [0.7799, 0.6324, 0.7319, 0.3697, 0.5212] Pa` (`point_dl_db = [-19.51, -19.04, -17.11, -14.38, -11.12] dB`).
2. **Within-spec commissioning variance sensitivity:** Swapping the `M3_multisine_bayesian_rir` commissioning realization (`cal_d1_phd` vs `cal_d1_m60`) on the exact same `M60` audio and episode seed shifts `W05 hvac` from `(dl=0.111 dB, p05_amp=2.346 dB, cvar=-9.395 dB, hotspot=7.0%)` to `(dl=6.750 dB, p05_amp=0.000 dB, cvar=0.973 dB, hotspot=1.0%)`. Component swaps show `S_hat_mon` alone restores `dl=6.433 dB, p05_amp=0.000 dB`, and `S_hat_virt_seq` restores `dl=2.724 dB, p05_amp=0.000 dB`.
3. **`cvar_tail_weight=0.0` tonal standing-wave fragility:** Under stationary `100/150/200 Hz` `hvac` tones in reverberant `W05`, frozen D.1's uniform Block-RLS (`cvar_tail_weight=0.0`, fixed `reg_lambda_rel=0.0035`, anti-windup inactive because `x_util_ema=0.349 < 0.72`) over-drives modes sensitive to `S_hat_mon`/`S_hat_virt_seq` estimation error, creating a 7.0% standing-wave hotspot. Enabling `cvar_tail_weight=0.45` reduces `p05_amp` (`2.346 -> 1.001 dB`) and improves `dl` (`0.111 -> 1.493 dB`), confirming spatial-tail fragility as a controller limitation.

### 2.3 Remediation Plan (M6.1 & M6.2)
- **M6.1:** Explicitly vary commissioning realization seeds across rooms/noise classes in the `>=100`-room Monte Carlo benchmark so commissioning-induced variance (`> 6 dB` single-episode swing) is systematically measured.
- **M6.2:** Investigate robust spatial tail optimization (fixing `cvar_tail_weight=0.0` tonal amplification without re-introducing `V01` QP windup collapse), frequency-dependent regularization, and online / uncertainty-robust secondary-path regularization in paired ablations against frozen D.1.
