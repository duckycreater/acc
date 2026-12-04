# Phase C.1 Baseline Freeze & Bug Remediation Audit (`BUG-017–025`)

- **Frozen Phase C Baseline Commit:** `9b2386d2a4b413cdeda46d0c5627aec5f7ec4ce5` (`research/acoustic-v41`)
- **Phase C.1 Branch / Code Commit:** `research/acoustic-v41-c1` · `203ab0f2efb35f6238207ac831aaf37a78e2b157` (`git_dirty=False`)

## Frozen Phase C Artifact SHA-256 Hashes
| Artifact | SHA-256 |
|---|---|
| `results/v4.1/phase_c/phase_c_report.md` | `3e5b3d7b1f31bb36cbf4056094c97984a0b102c91a59b72e5a1f36e3f56c305d` |
| `results/v4.1/phase_c/acceptance_verdict.json` | `f1f0f99c64514a4863297cd4b55de3890cab43577ccdc815d6de4611687b9a8a` |
| `results/v4.1/phase_c/controller_benchmark.csv` | `96abd6d0f44ca9aea56ef72eb0f21f083ebe0a1215f4dfb51a13991f9a1c94df` |
| `configs/benchmarks/phase_c_gates.yaml` | `3d9e258fde30aaf003a68bfdd17e89f1ae14914f3af70970ec015dd78cab1a93` |

## Bug Remediation Matrix (`BUG-017–025`)
| Bug ID | Phase C Defect | Phase C.1 Architectural Fix | Verification |
|---|---|---|---|
| `BUG-017, 018, 021` | Controller received `G_virt_true`, `bar_to_ctrl`, and speaker-free `d_phys` | Strict `AcousticStreamingPlant` (private) vs `MeasuredFrame` (public) vs `EvaluatorC1`; physical monitor SPE `S_hat_m` + `d_hat_m = p_m - S_hat_m*u` + roving commissioning mic `S_hat_v` | `test_c1_isolation_*`, `sensing_results.json` |
| `BUG-019` | Block feedback used prior-block tail only, omitting within-block feedback & DMA buffering latency | Exact sample-by-sample `_numba_plant_advance_samples` + Dual-Rate `K_io` sweep `[1, 4, 8, 16, 32, 64]` decoupled from `L_w=64` + Unified Latency Ledger | `test_c1_sample_vs_block_*`, `latency_ledger.json` |
| `BUG-020` | M5 weights unprojected during adaptation; M4.5 margin did not cover time-varying updates | `OnlineSmallGainProjector` enforces `sigma_max(F_hat W)*(1+0.25) <= 0.50` at EVERY update + `IndependentWatchdogMonitor` | `stability_trace.csv`, `failsafe_events.json` |
| `BUG-022` | `T01` Rain collapsed to `0.00 dB`; precomputed feedback-free `xf_virt`; full-N tensor | `D1–D6` diagnostic waterfall in `rain_debug.json`; closed-loop streaming Filtered-X from measured `x_ref_meas`; compact ring buffers | `rain_debug.json`, `workload_profile.json` |
| `BUG-023` | Arbitrary `u_clip = 50.0` without SI voltage/current/excursion/power chain | Exact bilinear `SpeakerDigitalTwinV2` (`V -> I, X, P_1m, v(t)i(t)`) + soft-knee rail limiter (`15.5 V`) | `actuator_telemetry.csv` |
| `BUG-024, 025` | Controller picked on `T01-T04`; `git_dirty=true` with Phase B SHA | `T01-T04` frozen as regression; brand-new unseen `FINAL_TEST_C1 (U01-U04)` + split-independent recordings; frozen DEV/VAL controller run from clean commit | `manifest.json`, `acceptance_verdict.json` |