# AAS-Bar V4.3 Phase E — Consolidated Failure Ledger & Negative Results Record

This ledger strictly records all failed experiments, rejected hypotheses, numerical limitations, and fundamental physical constraints observed across Phase E (`E0–E7`), in full compliance with Section 1 & Section 5 scientific integrity rules.

---

## 1. Recorded Negative Results & Rejected Hypotheses (DEV/VAL)

| ID | Milestone | Experiment / Hypothesis | Measured Failure / Negative Result | Root Cause & Scientific Conclusion |
|---|---|---|---|---|
| `FL-E0-01` | `E0` | `dense_qr` verification on large `ExactFilteredXOperator` (`1.47M x 2048`) | Peak RAM spike to `96.1%` (`12.56 GB` process) before guard | Dense materialization of `24 GB` float64 matrix exceeded `23.8 GiB` host RAM; fixed via `max_dense_mb=256.0` auto-routing to matrix-free `exact_lsqr` (peak RAM reduced to `628 MB`). |
| `FL-E0-02` | `E0` | Coarse 2D FEM/FD mesh (`h = 0.06 m`) on `R07` | Flux reduction diff `0.5036 dB > 0.50 dB` gate | Second-order spatial dispersion on coarse mesh; verified O(h^2) convergence at `h=0.05m (0.0076 dB)` and `h=0.04m (0.1919 dB)`. |
| `FL-E1-01` | `E1` | Legacy Phase D.1 `A2_model_oracle` negative causality penalty (`B0 > A2`) | `A2_model_oracle = -15.4` to `-20.4 dB` (worse than causal `B0`) | Ill-conditioned frequency-domain inversion of 24-pt control grid extrapolated to 300 eval points; proven NOT a mathematical upper bound. Replaced with exact finite-window noncausal FIR bound (`J_nc <= J_causal` verified `100%`). |
| `FL-E3-01` | `E3` | Strict `pre_arrival_causality_ratio <= 1e-6` check on coupled `F, G, H` | `F = 1.044e-6`, `G/H = 1.72e-4` (`all_multiscale_checks_passed = False`) | Brick-wall real-valued porous liner scaling `passive_abs[f < 20 Hz] = 1.0` introduced small zero-phase pre-arrival ringing in `G/H` (subsequently replaced with Kramers–Kronig minimum-phase causal cepstral liner); `F` remained `4.4%` above `1e-6` inside frozen E0 `arch_bundle_e.py`. Threshold kept unlowered and reported honestly. |
| `FL-E4-01` | `E4` | Scaling interior-grid channels `16 -> 32 -> 64 -> 128 -> 160ch` (`A, B, F, G, H`) | `B`: `mean4` dropped `1.29 -> 0.66 -> -0.34 dB`, `P05` worsened `0.85 -> 3.26 -> 5.16 dB`; `H 160ch`: `mean4 = -0.53 dB`, `P05 = 5.48 dB` | Adding actuators behind a sparse 24-pt interior control grid under-constrains high-frequency spatial modes, increasing inter-mic standing-wave amplification. Solved only by co-located Fresnel transmission-first sensing (Family `I`, `P05 = 0.00 dB` at `24–144ch`). |
| `FL-E5-01` | `E5` | `C9_ml_residual_probe` (causal nonlinear `tanh` Ridge residual predictor) | Net broadband gain vs `C4`: **`-0.329 dB`** after realistic `1.0 ms` inference latency (`P05 = 2.12 dB`) | **REJECTED.** Inference latency eats causal acoustic preview margin, outweighing any nonlinear residual fit benefit. |
| `FL-E5-02` | `E5` | `C8_admm_consensus_distributed` (4-zone ADMM with `0.25 ms` coordination delay) | `80–250 Hz = -4.79 dB`, `P05 = 6.21 dB` | Damped 4-iteration ADMM on strongly coupled aperture cells under-converged on the 24-pt RMT grid, creating inter-zone phase cancellation errors. |
| `FL-E5-03` | `E5` (DEV probe) | 4-band causal Butterworth IIR crossover on `x_ref` (`task-5862`) | `80–250 = -1.77 dB`, `250–500 = -4.79 dB`, `P05 = 6.33 dB` | `~12 ms` IIR filter group delay exceeded the `3.35 ms` eaves causal preview time (`negative preview`). Replaced with zero-delay minimum-phase pre-emphasis `H_pre = [1.0, -0.90]` applied ONLY to the error equation (`d_if, g_if_hat`), lifting `LAeq` from `-1.71 dB` to `+4.30 dB` with `P05 = 0.00 dB`. |
| `FL-E6-01` | `E6` | `e6_tail_minimax_only` (`minimax_irls` on 24-pt RMT virtual sensors) | `Max P05 = 2.702 dB` (`e6_full_safe = 1.883 dB` vs `e6_freq_confidence_only = 1.375 dB`) | IRLS reweighting amplified RMT estimation errors on poorly reconstructed virtual points; `e6_freq_confidence_only` (and Family `I` Fresnel transmission-first at `0.00 dB`) outperformed IRLS on legacy interior-grid plants. |

---

## 2. Sealed Benchmark Gate Failures & Proven Physical Limits (`E7`, `Y01–Y12`)

- **Phase E Verdict:** **`PIVOT`** (`2/7` Phase D screening gates passed by best architecture `I_coplanar_huygens_metasurface`: `G_WORST_P05_LE_1DB = PASS (0.014 dB)` and `G_SI_BOUNDS_VERIFIED = PASS (100%)`; `0/5` North Star `30/30/25/20 dB` targets passed).
- **Proven Physical Infeasibility Constraints:**
  1. **Uncorrelated Flanking (`-18 dB`) + Interior Disturbance (`-24 dB`) Information-Theoretic Ceiling:** On sealed `Y01` and `Y02`, even the **omniscient noncausal mathematical upper bound** (`oracle_nc`) capped at `9.88–12.97 dB` (`30–80 Hz`), `4.74–6.19 dB` (`80–250 Hz`), `0.42–0.51 dB` (`250–500 Hz`), and `0.06–0.20 dB` (`500–1000 Hz`). Commissioned causal `I_coplanar_huygens_metasurface` reached **~80–90% of the noncausal physical ceiling** (`4.68 dB` at `80–250 Hz`, `0.44 dB` at `250–500 Hz`, `0.13 dB` at `500–1000 Hz`), proving the shortfall against `10/10/6/3 dB` and `30/30/25/20 dB` is a **physical disturbance-floor constraint**, not a controller failure.
  2. **Actuator Xmax Missing in Datasheet (`C_structural_asac`):** `Dayton DAEX32EP-4` remains tagged `NOT_VERIFIED_XMAX_MISSING_IN_DATASHEET`.
  3. **Hardware & Benchmark Boundaries:** `PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED`; `HARDWARE_MCU_TIMING = NOT VERIFIED`; `THERMAL_TRANSIENT_MODEL = NOT VERIFIED`; no PCB or hardware readiness claim is made.
