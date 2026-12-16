# AAS-Bar V5.0 Phase F (F0) — Forensic Audit of `BUG-057..BUG-063` & Legacy Phase E Defects

- **Audit Timestamp (UTC):** `2026-12-16T04:46:32.292721+00:00`
- **Overall Audit Status:** **`PASS`**

## 1. Summary Table (`BUG-057..BUG-063` + Legacy Phase E Defects)

| Defect ID | Category | Reproduced? | Key Forensic Measurement | Phase F Remediation / Governance | Status |
|---|---|---:|---|---|---|
| `BUG-057` | `causality_latency` | `True` | `dl_collapse_k1_to_k16_db = 26.394` | Paired K_io={1,2,4,8,16} evaluation separating block_size/io_delay/elec_delay | **`PASS`** |
| `BUG-058` | `spatial_physics` | `True` | `adjacent_8cm_spatial_corr_iid_vs_3d = 0.0195 vs 0.9965` | sinc(kr) >= 0.95 spatial coherence at 8 cm / 150 Hz | **`PASS`** |
| `BUG-059` | `benchmark_matching` | `True` | `a0_mc108_vs_a6_hist11_traffic_db = 1.3803 vs 5.276` | Matched MC comparison on identical 108 rooms & perturbations | **`PASS`** |
| `BUG-060` | `tier_governance` | `True` | `invalid_tier_rejected = True` | Strict O / S / CL / A separation; PRO3 = NOT_VERIFIED | **`PASS`** |
| `BUG-061` | `oracle_scope` | `True` | `finite_vs_expanded_oracle_gap_db = 1.577` | Mandatory OracleScopeMetadata on all TIER_O_ORACLE_BOUND rows | **`PASS`** |
| `BUG-062` | `dependency_propagation` | `True` | `upstream_fail_propagated = FAIL` | 6-state enum + deterministic DAG propagation (never default PASS) | **`PASS`** |
| `BUG-063` | `coverage_and_retention` | `True` | `e7_best_cov3_pct = 44.71` | Band-specific cov3..cov30 + unclipped eta with valid flag | **`PASS`** |
| `DEF-E7-FREEZE` | `freeze_integrity` | `True` | `phase_f_caught_tampered_config = True` | Verify config_sha256, dataset_sha256, shortlist_sha256, git_tree_sha | **`PASS`** |
| `DEF-E5-IFACE` | `interface_physics` | `True` | `d_iface_clean_and_enforce_false_detected = True` | Include flanking/interior on interface plane & enforce convergence <= 1e-5 | **`PASS`** |
| `DEF-E0-RELPATH` | `split_isolation` | `True` | `phase_f_blocked_relative_ya01 = True` | os.path.abspath resolution before segment check in audit hook | **`PASS`** |

## 2. Detailed Forensic Reproduction Findings

### `BUG-057` — Paired `K_io = {1, 2, 4, 8, 16}` Latency Confounding
- **Track A Evidence:** `track_a_m61_montecarlo.py` ran `['block_size_samples=4']`, whereas `track_a_m62_controllers.py` ran `['block_size_samples=1']` and `track_a_m63_embedded.py` ran `['block_size_samples=1']` (`confounded=True`).
- **Paired Sweep Reproduction (`fs=4000 Hz`, `electrical_delay=250 us`):** `K_io=1` achieved `25.645 dB`, `K_io=4` dropped to `1.729 dB` (`-23.916 dB`), and `K_io=16` collapsed to `-0.749 dB` (`-26.394 dB`).

### `BUG-058` — Unphysical I.I.D. Spatial Mixing in `PerturbedMonteCarloPlant`
- **Legacy Code (`track_a_m61_montecarlo.py:513-526`):** `legacy_iid_code_found=True` (`w_eval`, `w_virt`, `w_mon` drawn i.i.d. Gaussian).
- **Coherence Reproduction (`d = 0.08 m`, `f = 150.0 Hz`):** Expected diffuse coherence `sinc(kr) = 0.992` and 3D monopole coherence = `0.9965`, whereas `BUG-058` i.i.d. mixing yielded `0.0195` (destroying spatial correlation across 8 cm).

### `BUG-059` — Unmatched M6.2 `A6` vs M6.1 `A0` Monte Carlo Comparison
- **Unmatched Datasets:** `A0_frozen_d1` in M6.1 scored `1.3803 dB` on `108` perturbed MC rooms (`MC001..MC108`), while `A6_m62_extended_fir_robust` in M6.2 scored `5.276 dB` ONLY on `11` unperturbed historical rooms (`R03, R07, U01, U02, U03, U04, V01, V03, W01, W05, W06`). Track A M6.4 remains **`NO-GO`**.

### `BUG-060` & `BUG-061` — Disjoint Benchmark Tiers & Finite Oracle Scope
- **Tiers Enforced:** `TIER_O_ORACLE_BOUND, TIER_S_OFFLINE_SIM, TIER_CL_CLOSED_LOOP, TIER_A_ACOUSTIC_FIXTURE`; invalid tier rejected = `True`; `PRO3_ACTIVE_ONLY_BENCHMARK` retained as `NOT_VERIFIED` (`legacy='PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED'`).
- **Finite Oracle Sensitivity (`BUG-061`):** Finite-window noncausal bound (`L_w=64, lookahead=32, reg=1e-3`) gave `15.338 dB` vs `16.915 dB` at `(L_w=128, lookahead=64, reg=1e-5)` (`+1.577 dB`), proving universal claims from finite parameterizations are invalid without `OracleScopeMetadata` (`unscoped_rejected=True`).

### `BUG-062` & `BUG-063` — 6-State Dependency Graph & Restored Coverage / Unclipped `eta`
- **6-State Enum (`BUG-062`):** Legacy `gates.py:19` used `"NOT VERIFIED"` and omitted `NOT_APPLICABLE`. `dependency_graph.py` normalizes `"NOT VERIFIED" -> "NOT_VERIFIED"` and propagates `FAIL`/`INVALID`/`NOT_VERIFIED`/`NOT_TESTED` deterministically (`child_from_fail=FAIL`).
- **Coverage & `eta` (`BUG-063`):** Phase E7 summary only aggregated `mean_cov3_pct` (`44.71%` for `I_coplanar_huygens_metasurface`) and omitted band-specific `cov10..cov30` and unclipped `eta`. `StandardResultRow` restores all 7 coverage gates (`3/6/10/15/20/25/30 dB`) and `oracle_retention_eta_pct` + `eta_denominator_valid`.

### Legacy Phase E Defects (`DEF-E7-FREEZE`, `DEF-E5-IFACE`, `DEF-E0-RELPATH`)
- **`verify_e7_freeze_integrity` Key Mismatch (`phase_e7_benchmark.py:179`):** Legacy verifier silently returned `freeze_verified=True` on tampered `config_sha256` (`reproduced=True`); fixed `verify_phase_f_freeze_manifest` caught tampering (`caught=True`).
- **`phase_e5_transmission_first.py:196,238`:** Confirmed `d_iface_clean` omits flanking/interior energy (`True`) and Stage 1 sets `enforce_convergence=False` (`True`).
- **`split_audit.py` Relative-Path Bypass:** Reproduced relative `open('data/ya01_probe.wav')` bypassing legacy `SplitAccessGuard` (`bypassed=True`), and verified `PhaseFSplitGuard` blocks it via `os.path.abspath` (`blocked=True`).

## 3. Transfer-Function Uncertainty Audit (`1.5 cm / 300–400 Hz` Claim)
- Free-field 1.5 cm geometric positioning error produces only 4.72 deg at 300 Hz, 6.30 deg at 400 Hz, and 15.74 deg at 1000 Hz, so free-field displacement ALONE cannot explain a +-45 deg phase-uncertainty cutoff at 300-400 Hz. Instead, +-45 deg commissioning phase uncertainty above ~245-400 Hz arises from the COMBINATION of: (1) 3D reverberant modal spatial phase gradients near anti-resonances (ISM P95 ~8.5-10.2 deg at 300-400 Hz), (2) sparse 24-pt spatial aliasing above f_Nyq=245.0 Hz + RMT extrapolation error (empirical 3D ISM interpolation P95 173.6-177.5 deg; parametric envelope 15.6-45.1 deg), (3) +-0.25 sample clock offset (9.00 deg @ 400 Hz), and (4) 0.6 dB orientation + 18 dB probe SNR.
