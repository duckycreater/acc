# Independent Review of Milestone M1 — `EXP-02` (`v5.0_exp02_rev2`) & `physical_mc_disturbance.py`

- **Reviewer:** Agent 3 (Causality & Control)
- **Primary Author Reviewed:** Agent 2 (Physics, Huygens & Plant Fidelity)
- **Re-Review Timestamp (UTC):** `2026-12-16T11:03:32Z` (supersedes prior `HOLD` review at `2026-12-16T06:49:25Z`)
- **Repository / Branch:** `E:\acoustic_wt_phase_f` (`research/acoustic-v50-phase-f`, base `c3e5c39fa17af0eeb29bd69894e1a7e3bf885029`)
- **Protocol Version:** `v5.0_exp02_rev2`
- **Verdict:** **`APPROVED`** (`GO` — all `7` prior findings `M1-01..M1-07` verified resolved; `0` blocking or moderate findings remain)

---

## Executive Summary

Independent re-review of Agent 2's updated `src/phase_f/physics/huygens_basis.py`, `src/phase_f/physics/physical_mc_disturbance.py`, and regenerated `results/v5.0/phase_f/exp02_huygens_feasibility/*` (`v5.0_exp02_rev2`) confirms that **all 7 findings (`M1-01..M1-07`) from the prior `HOLD` review are fully resolved**:

1. **`M1-01` (Solver Convergence Gate `<= 1e-5`) — RESOLVED:** `_evaluate_causal_fir_tiers` uses `precond_cg` (`tol=1e-6`, `max_iter=500`) with `exact_lsqr` fallback (`tol=1e-7`, `max_iter >= 800`) and rejects non-converged runs (`INVALID`). Across `exp02_huygens_basis.csv`, **`576 / 576`** non-Oracle rows (`TIER_S_OFFLINE_SIM` + `TIER_CL_CLOSED_LOOP`) pass `solver_normal_rel_residual <= 1e-5` (min `6.785e-7`, max `9.984e-7`, `0` invalid, `576/576` `execution_status == PASS`). In `exp02_summary.json` (`convergence_gate_summary`), all `54 / 54` attribution FIR runs also pass (`max = 1e-6`, `0` invalid).
2. **`M1-02` (`TIER_CL_CLOSED_LOOP` Fidelity & `[0, N)` SI Bounds) — RESOLVED:** `_run_closed_loop_streaming_sim` + `_numba_closed_loop_stream_core` execute genuine sample-by-sample closed-loop streaming with physical `F_ref` feedback (driver-class- and basis-consistent), commissioned `F_hat` (~5% gain mismatch) + MIMO Nyquist small-gain enforcement (`peak_sv <= 0.50`), `k_io_cl = 2` streaming I/O delay, online leaky NLMS-FxLMS (`mu=0.025`, `leak=0.002`, `G_if_hat` ~3% mismatch), and per-sample causal `_numba_hetero_excursion_qp_core`. Both `TIER_S` and `TIER_CL` enforce strict `[0, N)` SI auditing (`_audit_si_strict`, `864/864` `within_full_episode_si_bounds = True`). `TIER_CL` now differs meaningfully from `TIER_S` (priority-band `max |TIER_S - TIER_CL| = 5.4819 dB`, `80–250 Hz` mean `1.7672 dB`, overall mean `0.6311 dB`).
3. **`M1-03` (`OracleScopeMetadata` Alignment) — RESOLVED:** All `288 / 288` `TIER_O_ORACLE_BOUND` rows record `OracleScopeMetadata.reg_rel == 1e-5` and `lookahead_taps == 32768`, matching `_evaluate_tier_o_time_domain`.
4. **`M1-04` (Scientific Claims & Hotspot Audit) — RESOLVED:** `report_exp02.md` §4 accurately matches `exp02_factor_attribution.csv` (`672` rows; `F3` `500–1000 Hz` mean `-0.00 dB`, explaining causal FIR aperture rank/authority bottlenecks above `250 Hz` and `H7` `-20 dB` effective rank `8.20 -> 19.42`) and `hotspot_audit` (`150 / 864 > 1.0 dB`, max `12.7055 dB`).
5. **`M1-05` (Subspace Truncation & `F4`/`F8` Attribution) — RESOLVED:** `H5` projects onto the top-12 Kirchhoff radiation modes and `H7` projects onto the top-8 SVD transmission modes on 24 physical `ND91-4` speakers; `F4` reports both `mean_delta_30_80_db = -0.009` and `mean_delta_80_250_db = 0.0`; `F8` reports `bands_ref_zero_floor_db` (`30–80: 14.365`, `80–250: 7.13`, `250–500: 0.51`, `500–1000: -0.07`).
6. **`M1-06` (RAM & Heap Discipline) — RESOLVED:** Chunked Gram/rhs accumulation (`m_chunk=22`) in `_evaluate_tier_o_time_domain` and `_linear_mimo_apply_chunked` reduced `peak_tracemalloc_mb` from `15,345.27 MB` to **`3071.37 MB`** (`< 4096 MB`), with `peak_rss_gb = 2.2152 GB <= 21.42 GB` (soft `< 19.0 GB`, `wall_time_s = 1018.311 s`).
7. **`M1-07` (Airborne Attenuation, `w_out` Secondary Interface & Provenance) — RESOLVED:** Per-band airborne attenuation (`_compute_airborne_ext_atten_by_band`) and consistent `w_out` secondary interface operator (`sec_if` via `_compute_pv_wout_time`) are verified. All `7/7` SHA-256 hashes in `artifact_hashes.json`, `4/4` `config_sha256` and `1/1` `dataset_sha256` in `manifest.json`, and `48/48` valid `rev2` checkpoints (`+48` invalidated legacy checkpoints) in `exp02_checkpoints.jsonl` pass with `0` mismatches. *(Informational note: `manifest.json` records `git_dirty=true` prior to final M1 git commit.)*

---

## Independent Verification Evidence (`v5.0_exp02_rev2`)

### 1. Schema, Linear-Energy A/B/C, Tier Separation & `M1-01..M1-05`
- **`exp02_huygens_basis.csv` (`864` rows = `6` rooms × `8` configs × `3` tiers × `6` bands):**
  - `StandardResultRow.validate()`: `864 / 864` valid (`0` schema errors).
  - Exact A/B/C identities: `0` mismatches on `delta_passive_A_to_B_db + delta_active_global_db == delta_total_A_to_C_db`; `0` mismatches on `10*log10(band_energy_B_pa2 / band_energy_C_pa2) == delta_active_global_db`.
  - Solver gate (`M1-01`): `576 / 576` non-Oracle rows `<= 1e-5` (min `6.785e-7`, max `9.984e-7`, `execution_status == PASS`); `54 / 54` attribution runs `<= 1e-5` (`max = 1e-6`).
  - `TIER_S` vs `TIER_CL` separation (`M1-02`): `max |TIER_S - TIER_CL| = 5.4819 dB` (`H7` 80–250 Hz), `mean = 0.6311 dB` overall (`1.7672 dB` in `80–250 Hz`). Per-config priority-band max/mean `|TIER_S - TIER_CL|` (dB): `H1: 2.5086 / 0.7435`, `H2: 0.8039 / 0.2045`, `H3: 0.1762 / 0.0554`, `H4: 2.0995 / 0.6181`, `H5: 3.7356 / 0.9826`, `H6: 3.3877 / 0.7559`, `H7: 5.4819 / 1.3392`, `H8: 1.3448 / 0.3496`.
  - `OracleScopeMetadata` (`M1-03`): `288 / 288` `TIER_O` rows have `reg_rel == 1e-5` and `lookahead_taps == 32768`.
  - `H8` & `PRO3` governance: `108 / 108` `H8` rows carry `si_feasibility_status = NOT_VERIFIED_XMAX_MISSING_IN_DATASHEET`; `756 / 756` remaining rows carry `SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED`; `864 / 864` rows have `within_full_episode_si_bounds = True`; `exp02_summary.json` records `pro3_benchmark_status = NOT_VERIFIED`.
- **`exp02_factor_attribution.csv` (`672` rows) & `report_exp02.md` §4 (`M1-04`, `M1-05`):**
  - `F3` (`500–1000 Hz`): `d=0.12 m: -0.021 dB`, `d=0.20 m: +0.001 dB`, `d=0.35 m: -0.004 dB` (matches `report_exp02.md` §4).
  - `F4`: `mean_delta_30_80_db = -0.009 dB`, `mean_delta_80_250_db = 0.000 dB`.
  - `F6`: `zero_preview_colocated_kio1` vs `tier_o_noncausal` (`80–250 Hz` delta `-5.446 dB`).
  - `F7`: `TIER_CL_CLOSED_LOOP` vs `TIER_O_ORACLE_BOUND` on `H4` (`80–250 Hz` delta `-4.637 dB`).
  - `F8`: `r_unobs_0_pure_aperture` (`30–80: 14.365`, `80–250: 7.130`, `250–500: 0.510`, `500–1000: -0.070 dB`) vs `room_r_unobs_*` (`80–250 Hz` delta `-0.609 dB`).
  - `hotspot_audit`: `150 / 864` rows `> 1.0 dB`, `max_worst_p05_amp_db = 12.7055 dB`.

### 2. Integrity, Split Isolation, Frozen Phase E & Unit Tests (`M1-07`)
- **Hashes & Checkpoints:** `7 / 7` SHA-256 hashes in `artifact_hashes.json` match; `4 / 4` `config_sha256` and `1 / 1` `dataset_sha256` in `manifest.json` match; `48 / 48` valid `rev2` checkpoints (`+48` stale invalidated) in `exp02_checkpoints.jsonl`.
- **Split Isolation & Frozen Phase E:** Only `PF_DEV_01..04` and `PF_VAL_01..02` appear (`0` reads of `YA01–YA06`, `PF_FINAL`, `PF_RESERVE`). `git diff c3e5c39fa17af0eeb29bd69894e1a7e3bf885029` across frozen Phase E paths (`src/evaluation`, `src/physics`, `src/dsp`, `src/optimization`, `configs/rooms/phase_d1_splits.yaml`, `tests/unit/test_metrics_and_gates.py`, `tests/unit/test_phase_e0_integrity.py`) is `0` bytes.
- **Path & Import Scan (`src/phase_f/physics/*.py`):** `0` hardcoded Windows drive/user paths; `0` AST imports of `split_guard` or `track_a_m6_gates`.
- **Unit Tests:** `pytest -q tests/unit/test_phase_f_physics.py tests/unit/test_phase_f_control.py` → **`24 passed in 14.34s`**.
