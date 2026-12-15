# Reproduction Guide — Track B: V4.3 Phase E (`research/acoustic-v43-phase-e`)

## 1. Environment & Resource Constraints
- **OS / Shell:** Windows PowerShell 5.1, strictly Drive `E:` (`E:\acoustic_venv`, caches in `E:\acoustic_cache\*`).
- **RAM Discipline:** Always dot-source `.\scripts\env_e_drive.ps1` to enforce single-threaded BLAS/OMP/MKL/NumExpr/Torch (`=1`) and keep host RAM well below `90%` (`< 21.4 GiB` on 24 GB RAM hosts).
- **Frozen Baseline Commit:** `706c5086087ebff8adcef21e642113312b053301`

```powershell
cd E:\acoustic_wt_phase_e
. .\scripts\env_e_drive.ps1
```

## 2. Unit, Integration & Adversarial Test Verification
```powershell
pytest tests/unit/test_phase_e0_integrity.py tests/unit/test_phase_e1_to_e7.py -q
```

## 3. Milestone-by-Milestone Reproduction (`E0` through `E7`)
```powershell
# E0: Hard Integrity Gate (BUG-049..056) — 7/7 mandatory gates
python src/run_pipeline_phase_e.py --e0 --workers 1

# E1: Fundamental Limits, Noncausal Dominance Proof, 5-Axis Convergence Sweeps
python src/run_pipeline_phase_e.py --stage e1

# E2: 9 Distributed Active Acoustic Interface Families (A-I) & Model Cards
python src/run_pipeline_phase_e.py --stage e2

# E3: 6-Tier Multiscale Multiphysics (1D, 3D Modal, 2D FD, 2D skfem FEM, Coupled)
python src/run_pipeline_phase_e.py --stage e3

# E4: 24-Config Joint Physical & Computational Pareto Optimization (16-160 ch)
python src/run_pipeline_phase_e.py --stage e4

# E5: 10-Controller Matched Comparison (C1-C10 incl. Transmission-First & ML Audit)
python src/run_pipeline_phase_e.py --stage e5

# E6: Spatial Amplification Elimination (19.46 dB -> <= 1.0 dB target audit)
python src/run_pipeline_phase_e.py --stage e6

# E7: Freeze Manifest BEFORE Single-Shot Unseal of Y01-Y12 (YA01-YA06 untouched!)
python src/run_pipeline_phase_e.py --stage e7-freeze
python src/run_pipeline_phase_e.py --stage e7-eval
```

## 4. Artifact Verification & SHA-256 Provenance
- Every stage directory under `results/v4.2/phase_e/e{0..7}/` contains:
  - `manifest.json` (git SHA, config paths, deterministic seeds, eval windows)
  - `split_access_audit.json` (verifying `0` unauthorized split accesses and `YA01–YA06` untouched)
  - `artifact_hashes.json` (SHA-256 digest of every generated CSV, JSON, PNG, and MD deliverable)
- Pre-unseal freeze manifest: `results/v4.2/phase_e/e7/phase_e_freeze_manifest.json`
- AirPods Pro 3 ANC ON/OFF protocol: `docs/pro3_active_only_benchmark_protocol.md` (`PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED`)
