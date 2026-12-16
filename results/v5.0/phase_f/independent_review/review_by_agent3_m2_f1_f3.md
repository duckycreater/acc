# Independent Re-Review — Milestone M2 (`F1–F3`: Staged Physics-First Discovery)

- **Reviewer:** Agent 3 (Causality & Control)
- **Author Reviewed:** Agent 2 (Physics, Huygens & Plant Fidelity)
- **Re-Review Timestamp (UTC):** `2026-12-16T18:14:37Z`
- **Branch / Base Commit:** `research/acoustic-v50-phase-f` / `4b9a8a58d9a34488a8f75a5d1eaa73ba2a682e74`
- **Protocol Version:** `v5.0_m2_f1_f3_rev2`
- **Verdict:** **`APPROVED`** (`GO` — all prior findings `M2-F1F3-01..03` verified `CLOSED`)

---

## 1. Resolution Verification of Prior Findings (`M2-F1F3-01..03`)

1. **`M2-F1F3-01` (`CLOSED` — `[0, N)` Full-Episode SI Bounds):**
   - `src/phase_f/physics/f1_f3_discovery.py:396-437` (`_evaluate_tier_o_with_waveform`) now applies a `0.02` frequency weight floor above `80 Hz`, iteratively backs off gain by `1.02` (up to 48 steps) until `_audit_si_strict` confirms `Vmax`, `Xmax`, and `0.25 s` `Pmax` satisfaction (`within_si == True`), and raises `RuntimeError` if still violated.
   - Independently verified across all CSVs: `864/864` (F1 constrained), `648/648` (F2), and `648/648` (F3) rows satisfy `within_full_episode_si_bounds == True` (`100%`). On `PF_DEV_05` (`F1_L1_archC_24ch_si` & `F2_L1_local_pv_cell` `TIER_O`), ND65-4 excursion now holds at `max_x_peak_mm = 2.9687 <= 2.975 mm` (`max_v_peak_v = 7.7922 <= 9.35 V`).
2. **`M2-F1F3-02` (`CLOSED` — `h2` Branch Cleanliness):**
   - `src/phase_f/physics/f1_f3_discovery.py:612-629` (`elif spec_src == "h2":`) no longer contains `del dense_d`.
   - Regression test `test_m2_tier_o_si_excursion_fallback_and_h2_branch_clean` passes cleanly.
3. **`M2-F1F3-03` (`CLOSED` — Report & Protocol Metadata Consistency):**
   - `report_f2.md` explicitly states `Full-Spectrum (20-2000 Hz) Max Hotspot Amplification: 27.15 dB` matching `f2_summary.json` (`27.149 dB`) and labels the table column `Max Hotspot Amp (30-1000 Hz, dB)`.
   - All rows in `f1_results.csv`, `f2_results.csv`, and `f3_results.csv` carry `evaluation_protocol_version == "v5.0_m2_f1_f3_rev2"`.

---

## 2. Updated Artifact, Numerical, Isolation & Test Checks

- **Hashes, Manifests & Checkpoints:** `artifact_hashes.json` `7/7` (F1), `8/8` (F2), `7/7` (F3) SHA-256 verified; `manifest.json` (`4/4` configs, `1/1` dataset, `peak_rss_gb = 2.4889 <= 21.42`, `peak_tracemalloc_mb = 2883.85 < 4096`, `wall_time_s = 415.334`); checkpoints valid `60/65` (F1), `36/39` (F2), `36/39` (F3).
- **Schema, A/B/C & Convergence:** `StandardResultRow.validate()` reports `0` errors across `936 + 648 + 648` rows; matched A/B/C identity `<= 1.00e-04 dB`, energy-ratio identity `<= 5.00e-05 dB`; convergence gate `<= 1e-5` passes `576/576` (`9.455e-06`), `432/432` (`9.993e-07`), `432/432` (`7.645e-06`), `0` invalid; `OracleScopeMetadata` (`reg_rel=1e-5`, `lookahead_taps=16384`) on all `TIER_O` rows; `PRO3_ACTIVE_ONLY_BENCHMARK = NOT_VERIFIED`.
- **Isolation & Frozen Phase E:** Rooms strictly `PF_DEV_01..06` and `PF_VAL_01..06` (`0` `YA01–YA06`, `PF_FINAL`, `PF_RESERVE`); `git diff --stat c3e5c39fa17af0eeb29bd69894e1a7e3bf885029` across frozen Phase E paths is `0` bytes; `0` AST forbidden imports; `0` hardcoded Windows paths.
- **Unit Suite:** `pytest -q tests/unit/test_phase_f_physics.py` -> **`9 passed in 13.77s`** (`0` failures, `0` skips).
