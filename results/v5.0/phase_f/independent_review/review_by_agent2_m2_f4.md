# Independent Physics & Architecture Co-Review: Milestone M2 F4 (by Agent 2)

- **Reviewer:** Agent 2 (Acoustic Physics & Interface Architecture)
- **Target Scope:** `src/phase_f/control/{hierarchical_cell_controller,desired_sound_preservation,f4_streaming_anc}.py` & `results/v5.0/phase_f/f4_occupied_room/*`
- **Protocol Version:** `v5.0_f4_rev2`
- **Verdict:** **`APPROVED`**

## 1. Physics & Topology Consistency (Aligned with F1–F3)
1. **3-Surface Plant & Sensor Topology (`build_f4_occupied_room_scene`):**
   - Uses 44 heterogeneous-SI `ND91-4` channels (`32` dual-plane Huygens aperture at `x = 0.05, 0.14 m` + `4` flanking-junction + `8` interior trim) with `7` reference microphones (`4` exterior standoff mics at `1.50 m` + `2` local flanking mics + `1` interior noise mic), directly extending `F3_archF_multisurface_observed` into occupied closed-loop streaming.
   - `F_ref_true` models both exterior acoustic feedback (`F_ext_f` through `bnd["t_eff_diag"]` + `elec_phase`) and interior/flanking feedback (`G_flk_mic_f`, `G_int_mic_f`) with `F_ref_rir[:, :, 0] = 0.0` strict causality.
2. **Physical Desired Sound Propagation & Directional Isolation (`desired_sound_preservation.py`):**
   - `load_or_synthesize_desired_audio` + `propagate_desired_sound_fields` propagate `speech`, `music`, and `alarm` (`~65 dB SPL`) strictly through physical 3D ISM room RIRs, including cosine-crossfaded moving-occupant RIR trajectories (`motion_start_frac=0.35` to `motion_end_frac=0.75` plus `0.98–1.02` occupant-induced `G_eval_end_rir` perturbation).
   - Exterior reference leakage `x_ref_des_leak[:4, :]` is identically zero (`np.zeros_like(x_ref_ext)`). Any `-18 dB` / `-12 dB` speech coupling onto interior auxiliary refs (`r >= 4`, `aux_ref_start_idx=4`) and L3 monitor mics is strictly low-passed below `l3_cutoff_hz = 220.0 Hz` via 4th-order Butterworth SOS inside `_numba_hierarchical_stream_core`.
   - Dual-mic $p\text{-}v_n$ separation (`compute_directional_pv_waves`, `dx=0.03 m`, `w_reg=8 Hz` bilinear integrator) separates incoming `+x` (`w_out`) vs outgoing `-x` (`w_in`), feeding the desired-sound adaptation gate (`gamma in [0.05, 1.0]`).
   - Desired-sound preservation gates pass 100% across all `30` preservation rows (`f4_desired_sound_preservation.csv`): max `|dL_des| = 0.0053 dB <= 1.0`, max `NMSE = -32.1759 dB <= -20.0`, min `speech_band_preservation = 99.9944% >= 95.0%`.
3. **Closed-Loop `[0, N)` SI Bounds, Latency & Spillover:**
   - Strict `[0, N)` full-episode SI audit (`audit_si_strict_full_episode`) passes **`144 / 144` (`100%`)** across both `bounded_occupied` (`K_io=2`) and `unconstrained_moving` (`K_io=4`).
   - Latency sensitivity (`f4_regime_matrix.csv`, `80-250 Hz` mean): `K_io=1 -> 1.972 dB`, `K_io=2 -> 1.991 dB`, `K_io=4 -> 1.628 dB`, confirming graceful causal degradation alongside `F1–F3` findings (`CAUSALITY_LIMITED`).
   - Spatial amplification spillover reaches `worst_p05_amp_db = 11.742 dB` (`max_hotspot_amp_db = 13.8624 dB`), transparently driving `FAIL` in `Scientific feasibility` and `Robustness` and `hardware_readiness = "NO-GO"`.

## 2. Deliverables, Integrity & Test Verification
- **`pytest -q tests/unit/test_phase_f_control.py`:** `22 passed in 7.44s` (`0` failures, `0` skips).
- **Artifact Inventory & SHA-256 (`artifact_hashes.json`):** `9 / 9` files verified (`f4_results.csv` `144` rows, `f4_desired_sound_preservation.csv` `30` rows, `f4_regime_matrix.csv` `112` rows, `f4_checkpoints.jsonl` `12` records, `f4_acceptance_verdict.json`, `f4_summary.json`, `manifest.json`, `f4_occupied_room.png`, `report_f4.md`).
- **Convergence & Linear Energy:** `144 / 144` rows `PASS` with `max_solver_res = 3.990e-6 <= 1e-5`; `A/B/C` additive residual error = `0.000000 dB`.
- **`heapq` FG/BG Scheduler:** `fg_overruns = 0`, `bg_deadline_misses = 0`, `bg_commits = 36`, `mean_step_compute_us = 129.816`, `p99_step_compute_us = 286.623`.
- **Host RAM & Split Isolation:** `peak_rss_gb = 0.482 GB` (`<= 21.42 GB`), `peak_tracemalloc_mb = 1585.98 MB`; strictly `PF_DEV_01..06` + `PF_VAL_01..06` (`YA01–YA06`, `PF_FINAL`, `PF_RESERVE` untouched); `0` hardcoded Windows paths in `src/phase_f/control/*.py`.
- **7-Dimension Verdict (`f4_acceptance_verdict.json`):** `Numerical verification = PASS`, `Causal simulation = PASS`, `Physical implementation feasibility = PASS`, `Scientific feasibility = FAIL`, `Robustness = FAIL`, `Experimental validation = NOT_VERIFIED`, `Product readiness = NOT_VERIFIED`, `section_15_conclusion = CAUSALITY_LIMITED`, `pro3_benchmark_status = NOT_VERIFIED`, `hardware_readiness = NO-GO`.

## 3. Minor Non-Blocking Notes
- F4 uses `44` `ND91-4` channels (`32` dual-plane + `4` flanking + `8` interior) compared with `52` channels (`32 + 12 + 8`) in `F3_archF_multisurface_observed`; both represent the same 3-surface `aperture + flanking + interior` architecture and are cleanly documented.
- `f4_results.csv` records `flank_atten_by_band` clamped `>= 0.0` and `atten_interior_noise_db = 0.0`, while net room-wide spillover and total attenuation are accurately captured by `delta_active_global_db` and `worst_p05_amp_db`.
