# Phase A Review & Red-Team Closure Report (`audit_phase_a.md`)

**Phase A Frozen Commit:** `3d5c0c6` (`research/acoustic-v41`, built on V4.0 baseline `6ec8503`)
**Review Date:** 2026-12-02
**Purpose:** Close all 4 Red-Team items (`RT-01`–`RT-04`) raised in the 02 Dec 2026 Phase A Technical Review prior to drawing M4 causal conclusions.

---

## Red-Team Closure Matrix (`RT-01` → `RT-04`)

| Red-Team ID | Issue Raised in Technical Review | Quantitative Closure Implemented in Phase B | Evidence Artifact |
|---|---|---|---|
| **RT-01** | Unconstrained & constrained oracle matched at 75 dB SPL (`0.13 W` for 6B Boundary); must verify full SI chain, Parseval identity, and exact SPL constraint onset. | Built `src/evaluation/unit_power_audit.py`: exact multi-tone time-vs-frequency Parseval verification (`<1e-10` relative error on $V_{\text{rms}}$, $P_{\text{elec}}$, $X_{\text{rms}}$, $p_{1\text{m}}$) + SPL stress sweep `75 -> 105 dB` confirming exact linear scaling $P(L)=P(75)\cdot 10^{(L-75)/10}$ until $X_{\max}$ / $V_{\max}$ activation + multi-path L1/L2 complex correlation & matrix-wide RIR truncation check. | `results/v4.1/phase_b/unit_power_audit.json` |
| **RT-02** | Single 9-pt coherent 25°-azimuth aperture is only one acoustic field; must diversify incidence angle, spatial coherence, multi-entry, and uncorrelated structure-borne flanking. | Built 5-scenario acoustic input suite in `src/optimization/topology_optimizer_m3.py`: (1) `aperture_az25_coh`, (2) `aperture_az60_coh`, (3) `aperture_diffuse_incoh`, (4) `dual_entry_door_window`, (5) `flanking_uncorrelated_15pct` (explicitly isolating unobservable structure-borne floor). | `results/v4.1/phase_b/topology_pareto.csv` |
| **RT-03** | Do not tune/select on `R07–R10` and call it independent final test; tag every gate with topology/driver/room-set/metric ID/power regime; explain 4B Boundary `4.895 dB` vs Hybrid `4.91 dB` discrepancy; report signed P05, worst point, worst-5% mean, and exact peak mode frequency. | Created strict 3-way split in `configs/rooms/phase_b_rooms.yaml`: `DEV` (`R01–R06`, tuning only), `VAL` (`R07–R10`, Pareto validation), `FINAL_TEST` (`T01–T04`, 4 brand-new unseen rooms, read-only). Every gate in `acceptance_verdict.json` carries full metadata tags; 4B is gated separately from 6B/8B (`B5`). Phase A 4B discrepancy explained: Phase A selected `best_dev_4bar` by DEV mean (`Boundary 4B = +6.98 dB > Hybrid 4B = +6.19 dB`), then reported its Held-Out score (`+4.895 dB`), whereas Hybrid 4B happened to score `+4.91 dB` on Held-Out! | `configs/rooms/phase_b_rooms.yaml`, `results/v4.1/phase_b/acceptance_verdict.json` |
| **RT-04** | Freeze Phase A SHA, configs, seeds, raw CSV/JSON, checksums, dependency versions, failure cases, and unrun tests as `NOT VERIFIED`. | Frozen Phase A commit `3d5c0c6` recorded in all manifests; full SHA-256 config & dataset hashes, per-room/per-source raw CSVs, failure-case logs, and explicit `NOT VERIFIED` status for unexecuted M5–M8 gates. | `results/v4.1/phase_b/acceptance_verdict.json`, `results/v4.1/phase_b/per_room_results.csv` |

---

## Resolution of Phase A Review Notes

1. **Why 4B Advisory Gate showed `4.895 dB` while Hybrid 4B was `4.91 dB`:**
   - Phase A strictly avoided peeking at Held-Out rooms during selection: `best_dev_4bar` was chosen on `DEV (R01–R06)` where `boundary_array 4B` (`+6.98 dB`) beat `hybrid 4B` (`+6.19 dB`). When evaluated blindly on `R07–R10`, `boundary_array 4B` scored `+4.895 dB` while `hybrid 4B` scored `+4.91 dB`. Phase B now tags every gate explicitly with selection split, evaluation split, topology, driver, and metric ID.
2. **RIR Truncation Scope:**
   - Phase A audited `Bar 1 -> Center` (`81.1%` energy lost at 640 taps). Phase B audits all 4 distinct `bar -> receiver` paths (`center`, `corner`, `desk`, `sofa`) in `unit_power_audit.json`, confirming `>= 4096 taps @ 48 kHz` (equivalently `>= 640 taps @ 4 kHz`, `160 ms`) is required across the full secondary matrix to hold tail energy loss `< 5%` and modal phase error low.
3. **Driver Provenance:**
   - `dayton_nd91_4` and `tang_band_w3_1876s` remain explicitly tagged `published_unverified_local_pdf` in all Phase B outputs until verified against manufacturer PDFs and physical Klippel/impedance bench measurements.
