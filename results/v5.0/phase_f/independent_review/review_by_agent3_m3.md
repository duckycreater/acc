# Independent Causality & Control Review: Milestone M3 (Pareto Frontier & Final Reports)

- **Reviewer:** Agent 3 (Causality & Control)
- **Primary Author Reviewed:** Agent 4 (Integration & Independent Evaluation)
- **Review Timestamp (UTC):** `2026-12-16T18:52:00Z`
- **Repository / Branch:** `E:\acoustic_wt_phase_f` (`research/acoustic-v50-phase-f`, base commit `d72d8024e86331cdec25a519ff03fba4df8f6fb4` + M3 fixes)
- **Verdict:** **`APPROVED`** *(All prior blocking and minor findings `M3-A3-01..M3-A3-03` verified resolved; `architecture_pareto/*` regenerated and `5/5` SHA-256 hashes verified)*

---

## 1. Executive Summary

Following Agent 4's targeted repairs to `report_phase_f_main.md`, `report_phase_f_appendices.md`, and `src/phase_f/eval/pareto_frontier.py:280` (with regenerated `architecture_pareto/*`), an independent re-review confirms **all** M3 deliverables pass Agent 3's Causality & Control audit:

1. **`M3-A3-01` Resolved (`PASS`):** `report_phase_f_main.md:14,41` and `report_phase_f_appendices.md:65–66` (`Q4`) now accurately state `p05 <= 1.0 dB` **pass rates** of `92.59%` (`A0_K4_phys3d`, `200/216`) and `89.81%` (`A6_K4_phys3d`, `194/216`), failing Track A's `>= 95.0%` M7 gate with `7.41%` and `10.19%` `> 1.0 dB` failure rates (`Track A M7 = NO-GO`).
2. **`M3-A3-02` Resolved (`PASS`):** `report_phase_f_main.md:89` and `report_phase_f_appendices.md:214` (`Q14`) now pair `(B=24..44, R=4..7)` centralized FG (`55.027–171.830 MMACS/s`) with the exact `(B=44, R=7)` centralized `M_v=60` RLS upper bounds (`17,368–152,320.062 MMACS/s`, `11.16–76.06 MB` SRAM), while explicitly noting `(B=44, R=4)` (`100.723 MMACS/s` FG / `52,648 MMACS/s` RLS / `28.30 MB` SRAM).
3. **`M3-A3-03` Resolved (`PASS`):**
   - `pareto_frontier.py:280` now uses `np.max(np.abs(...))`, producing exact worst-case `max_abs_desired_atten_db` values in `pareto_frontier_tiers.csv`: `0.0053 dB` (`F4 unconstrained_moving`), `0.0035 dB` (`F4 bounded_occupied`), and `0.0008 dB` (`F3_archF` `TIER_S` / `TIER_CL`).
   - `report_phase_f_appendices.md:163` (`Q10`) now cites `f4_desired_sound_preservation.csv`.
   - `report_phase_f_main.md:47` and `report_phase_f_appendices.md:89,175` (`Q5`, `Q11`) distinguish `150/864` `exp02_huygens_basis.csv` basis rows (`max 12.71 dB`) from `78/672` `exp02_factor_attribution.csv` rows (`max 8.88 dB`).
   - `report_phase_f_main.md:89` and `report_phase_f_appendices.md:175,202` (`Q11`, `Q13`) explicitly disclose the 4-band (`30–1000 Hz`, `5.1637 dB` for `F4`) vs 6-band (`1000–2000 Hz`, `11.742 dB` for `F4`, `27.149 dB` for `F2`) `worst_p05` scope.
4. **`architecture_pareto/*` SHA-256 & Invariants (`PASS`):** `5/5` files in `architecture_pareto/artifact_hashes.json` verified (`0` mismatches); `155` rows strictly separated (`25 / 68 / 62`); `HARDWARE_MCU_TIMING = NOT_VERIFIED`, `chipset_locked = False`, `PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED`, and `NO` PCB/hardware readiness claim preserved everywhere.

---

## 2. Verified Ground-Truth Summary

### 2.1 `F4` Occupied-Room Causal Streaming (`Q10`, `Q11`, `Q15`, Main §4)

| Check | Ground Truth (`f4_occupied_room/*`) | Report & Pareto Representation | Status |
|---|---|---|---|
| Full `[0, N)` SI Bounds | `144/144` rows `within_full_episode_si_bounds = True` | `100%` SI in `Q11`, Main §4, `pareto_frontier_tiers.csv` (`si_pass_pct = 100.0`) | `PASS` |
| Desired-Sound Preservation (`30` rows) | `30/30` `gate_passed = True`; max `\|dL_des\| = 0.0053 dB`, max `NMSE = -32.1759 dB`, min `speech = 99.9944%` (`[300, 2304] Hz`) | Exact match in Main §4, `Q10` (`f4_desired_sound_preservation.csv`), and `pareto_frontier_tiers.csv` (`0.0053 / 0.0035 dB`) | `PASS` |
| `bounded_occupied` (`TIER_CL`, `12` rooms) | `30–80`: `2.0396`, `80–250`: `4.4930`, `250–500`: `0.5990`, `500–1000`: `0.1872 dB` (`cov_target = 0.0 / 1.82 / 0.02 / 1.19%`, `max_ext_airborne = 8.3596 dB`) | `2.040 / 4.493 / 0.599 / 0.187 dB` in Main §4, `Q10`, `Q15`, `pareto_frontier_tiers.csv` | `PASS` |
| `unconstrained_moving` (`TIER_CL`, `12` rooms) | `30–80`: `2.4259`, `80–250`: `3.4110`, `250–500`: `-0.5934`, `500–1000`: `-0.6220 dB` | `2.426 / 3.411 / -0.593 / -0.622 dB` in Main §4, `Q10`, `Q11`, `pareto_frontier_tiers.csv` | `PASS` |
| `F4` `K_io` Sweep (`80–250 Hz`) | `K_io = 1 -> 1.9721`, `2 -> 1.9907`, `4 -> 1.6282 dB` (`f4_regime_matrix.csv`) | `1.972 / 1.991 / 1.628 dB` in Main §4 & `Q10` | `PASS` |
| `heapq` FG/BG Scheduler Telemetry | `2,400` samples: `mean = 129.816 us`, `p99 = 286.623 us`, `fg_overruns = 0`, `bg_jobs_launched = 37`, `bg_commits = 36`, `bg_deadline_misses = 0`, `streaming_ram_bytes = 451,752` | Accurately reported in Main §4, `Q14`, and caveat `M2-F4-A1-02` (`286.6 us > 208.3 us` at `4800 Hz`) | `PASS` |
| Spatial Tail & 7-Dim Verdict | `max_worst_p05_amp_db = 11.742 dB` (6-band incl. `1000–2000 Hz`; `4.8712 / 5.1637 dB` across 4 priority bands); `Scientific feasibility = FAIL`, `Robustness = FAIL`, `Numerical/Causal/Physical = PASS`, `Experimental/Product = NOT_VERIFIED`, `CAUSALITY_LIMITED`, `hardware_readiness = NO-GO` | Accurately reflected in Main §1/§4/§5 & `Q10`/`Q11`/`Q13`/`Q15` | `PASS` |

### 2.2 `EXP-01` `K_io` Sweep (`BUG-057`), Matched `A6` vs `D.1` (`BUG-059`), & Embedded DSP (`Q14`)

- **`BUG-057` (`K_io` Sweep):** `F0` paired sweep (`25.645 -> 1.729 -> -0.749 dB`, `-26.394 dB` collapse) and `EXP-01` paired-24 `K_io` sweep (`1.7355 / 1.5764 / 1.2510 / 0.5034 / 0.1834 dB`, `F12 = -0.5425 dB`) match `f0_bug_057_063_audit.md` and `exp01_summary.json`.
- **Matched `N_mc = 108` `A6` vs `D.1` (`BUG-059`):** `A0_K4_phys3d` (`1.3067 dB`, `p05 <= 1.0 dB` pass rate `92.59%`, failure rate `7.41%`, `SI = 100.0%`) vs `A6_K4_phys3d` (`1.2342 dB`, `p05 <= 1.0 dB` pass rate `89.81%`, failure rate `10.19%`, `SI = 99.54%`) accurately reported with `Track A M7 = NO-GO`.
- **`POTENTIAL_ENGINEERING_PROTOTYPE` DSP/MCU (`Q14`, Main §5):** `B=8` TDM bank (`18.47 FG + 1,019.947 BG = 1,038.417 MMACS/s`, `1,094.5 KB` SRAM; `ADSP-21569` = `65.8%` SRAM, `86.5%` CPU `TIGHT_SRAM_OR_CPU`) vs centralized `(B=24, R=4)` (`55.027 FG / 17,368.267 RLS / 11.16 MB`), `(B=44, R=4)` (`100.723 FG / 52,647.739 RLS / 28.30 MB`), and `(B=44, R=7)` (`171.830 FG / 152,320.062 RLS / 76.06 MB`) all verified exact, strictly preserving `HARDWARE_MCU_TIMING = NOT_VERIFIED`, `chipset_locked = False`, and `NO` PCB/hardware readiness claim.
