# Reproduction Guide — Track A: M6 Engineering Validation (`research/acoustic-v42-track-a-m6`)

## 1. Environment & Resource Constraints
- **OS / Shell:** Windows PowerShell 5.1, strictly Drive `E:` (`E:\acoustic_venv`, caches in `E:\acoustic_cache\*`).
- **RAM Discipline:** Always dot-source `.\scripts\env_e_drive.ps1` (sets BLAS/OMP/MKL/NumExpr/Torch threads `=1`, keeping RAM `< 90%`).
- **Frozen Baseline Commit:** `706c5086087ebff8adcef21e642113312b053301`
- **Preserved Architecture:** D.1 six-bar asymmetric (`boundary_frame_asym`, `n_bars=6`, `dayton_nd91_4`) + `M3_multisine_bayesian_rir` commissioning.

```powershell
cd E:\acoustic_wt_track_a_m6
. .\scripts\env_e_drive.ps1
```

## 2. Unit, Integration & Adversarial Test Verification
```powershell
pytest tests/unit/test_track_a_m60_gates.py tests/unit/test_track_a_m61_montecarlo.py tests/unit/test_track_a_m62_m63_m64.py -q
```

## 3. Milestone-by-Milestone Reproduction (`M6.0` through `M6.4`)
```powershell
# M6.0: Full Gate Restoration (15 mandatory gates, 109/109 full-episode [0, N) SI audit)
python src/run_pipeline_track_a_m6.py --stage m60 --workers 1

# M6.1: 108-Room Monte Carlo Robustness (216 episodes, 11 perturbation axes, 8 noise classes, 24 replicates)
python src/run_pipeline_track_a_m6.py --stage m61

# M6.2: Robust Controller Research & Paired Ablations (A0..A6 vs Frozen D.1 at exact ism_order=8 parity)
python src/run_pipeline_track_a_m6.py --stage m62

# M6.3: Embedded DSP Feasibility (FP64/FP32/Q15-Q31, partitioned conv, heapq deadline recovery, unlocked MCUs)
python src/run_pipeline_track_a_m6.py --stage m63

# M6.4: Mandatory vs Stretch Acceptance Matrix & Evidence-Based M7 GO/HOLD/NO-GO Decision
python src/run_pipeline_track_a_m6.py --stage m64
```

## 4. Artifact Verification & SHA-256 Provenance
- Each milestone folder under `results/v4.2/track_a_m6/{m60_gates,m61_montecarlo,m62_controllers,m63_embedded,m64_acceptance}/` stores `manifest.json`, `split_isolation_audit.json` (`0` sealed accesses), `artifact_hashes.json`, plots (`*.png`), tables (`*.csv`/`*.json`), and markdown reports.
- Failure ledgers: `results/v4.2/track_a_m6/m60_gates/failure_ledger_m60.md` and `results/v4.2/track_a_m6/m61_montecarlo/failure_ledger_m61.md`.
- Final verdict: `results/v4.2/track_a_m6/m64_acceptance/report_m6_final.md` (`NO-GO` for M7; no chipset locked; `HARDWARE_MCU_TIMING = NOT VERIFIED`).
