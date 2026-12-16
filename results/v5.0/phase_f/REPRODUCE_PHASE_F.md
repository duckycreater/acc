# AAS-Bar V5.0 Phase F — Reproducibility Guide (`REPRODUCE_PHASE_F.md`)

**Branch:** `research/acoustic-v50-phase-f`  
**Workspace Root:** `E:\acoustic_wt_phase_f`  
**Operating System & Shell:** Windows 10/11, Windows PowerShell 5.1 (use `;` instead of `&&`)  

---

## 1. Environment & Drive `E:` Isolation Setup

All caches, temporary directories, Torch/BLAS single-thread caps, and Python artifacts must reside on Drive `E:` to protect `C:` and enforce the host memory envelope (`< 19.0 GB` target, `<= 21.42 GB` hard ceiling on `24 GB` physical RAM).

In PowerShell 5.1, initialize the environment at the start of every session:

```powershell
cd E:\acoustic_wt_phase_f
. .\scripts\env_e_drive.ps1 -Quiet
```

Verify active branch, clean frozen Phase E diff (`0` bytes), and Drive `E:` environment:

```powershell
git rev-parse --abbrev-ref HEAD
git diff c3e5c39fa17af0eeb29bd69894e1a7e3bf885029 -- src/evaluation src/physics src/dsp src/optimization configs/rooms/phase_d1_splits.yaml
```

---

## 2. Canonical Stage-by-Stage Execution (`runner_phase_f.py`)

`python -m src.phase_f.eval.runner_phase_f --stage <stage>` automatically invokes `configure_e_drive_env(force=True, create_dirs=True)` and `enforce_torch_single_thread()`.

Supported stages: `f0`, `exp01`, `exp02`, `exp03`, `f1_f3`, `f4`, `m3`, `verify`, `all`.

### Milestone M0 — Hard Integrity Gate (`F0`)
```powershell
python -m src.phase_f.eval.runner_phase_f --stage f0
```
- **Observed Telemetry:** `wall_time_s = 17.554`, `peak_rss_gb = 0.3666`, `12/12` checks PASS (`F0_INTEGRITY_GATE_PASS`).
- **Outputs:** `results/v5.0/phase_f/f0_integrity/*`.

### Milestone M1 — Baseline Decomposition & Matched Architectures (`EXP-01..03`)
```powershell
python -m src.phase_f.eval.runner_phase_f --stage exp01
python -m src.phase_f.eval.runner_phase_f --stage exp02
python -m src.phase_f.eval.runner_phase_f --stage exp03
```
- **Observed Telemetry:**
  - `exp01`: `wall_time_s = 4024.6`, `peak_rss_gb = 0.4667` -> `results/v5.0/phase_f/exp01_montecarlo_decomposition/`
  - `exp02` (`v5.0_exp02_rev2`): `wall_time_s = 1018.311`, `peak_rss_gb = 2.2152`, `peak_tracemalloc_mb = 3071.37` -> `results/v5.0/phase_f/exp02_huygens_feasibility/`
  - `exp03` (`v5.0_exp03_rev2`): `wall_time_s = 1926.661`, `peak_rss_gb = 1.795` -> `results/v5.0/phase_f/exp03_matched_architectures/`

### Milestone M2 — Deep Physics & Occupied-Room Streaming (`F1–F4`)
```powershell
python -m src.phase_f.eval.runner_phase_f --stage f1_f3
python -m src.phase_f.eval.runner_phase_f --stage f4
```
- **Observed Telemetry:**
  - `f1_f3` (`v5.0_m2_f1_f3_rev2`): `wall_time_s = 415.334`, `peak_rss_gb = 2.4889`, `peak_tracemalloc_mb = 2883.85` -> `results/v5.0/phase_f/{f1_single_path,f2_active_interface,f3_multisurface}/`
  - `f4` (`v5.0_f4_rev2`): `wall_time_s = 132.381`, `peak_rss_gb = 0.482`, `peak_tracemalloc_mb = 1585.98` -> `results/v5.0/phase_f/f4_occupied_room/`

### Milestone M3 — 3-Tier Pareto Frontier, Pro3 Audit & End-to-End Independent Verification
```powershell
python -m src.phase_f.eval.runner_phase_f --stage m3
python -m src.phase_f.eval.runner_phase_f --stage verify
```
- **Observed Telemetry (`m3`):** `peak_rss_gb = 0.3127`, `155` Pareto rows across 3 strictly separated tiers + `pro3_protocol_audit_summary.json` -> `results/v5.0/phase_f/architecture_pareto/`.
- **`--stage verify` Checks:** SHA-256 verification of every `artifact_hashes.json`, `manifest.json` RAM/config/dataset checks, `StandardResultRow.validate()`, matched A/B/C identities, `solver_normal_rel_residual <= 1e-5`, full `[0, N)` SI compliance, `YA01–YA06`/`PF_FINAL`/`PF_RESERVE` split isolation, live `DependencyGraph` checks, `0`-byte frozen Phase E diff, and zero hardcoded workspace paths.

### Full Pipeline Execution (Optional Fresh Run)
```powershell
python -m src.phase_f.eval.runner_phase_f --stage all
```
> **Note on Checkpoints:** `exp01`, `exp02`, `exp03`, and `f1_f3` write provenance-keyed `.jsonl` checkpoints (`git_head`, `protocol_version`, `config_sha256`, `dataset_sha256`) so interrupted runs resume automatically when code and HEAD match.

---

## 3. Unit Test Verification

Run all Phase F unit test suites (after `. .\scripts\env_e_drive.ps1 -Quiet`):

```powershell
pytest -q tests/unit
```

Or run per-milestone suites independently:

```powershell
pytest -q tests/unit/test_phase_f_m0_integrity.py
pytest -q tests/unit/test_phase_f_physics.py
pytest -q tests/unit/test_phase_f_control.py
pytest -q tests/unit/test_phase_f_eval.py
```

---

## 4. Memory Envelope & Split Governance Constraints

1. **Memory Envelope (`24 GB` Host):** Target `< 19.0 GB`, hard limit `<= 21.42 GB` across all stages (`max` observed single-stage RSS across `F0..M3` was `2.4889 GB`, well below the ceiling). Never run `exp01`, `exp02`, `exp03`, `f1_f3`, or `f4` concurrently in overlapping heavy processes.
2. **Split Governance (`YA01–YA06`, `PF_FINAL`, `PF_RESERVE`):**
   - `YA01–YA06` are legacy sealed holdouts and must **never** be read (`0` reads).
   - `PF_FINAL` and `PF_RESERVE` require an explicit protocol-freeze unseal lock (`phase_f_unseal_lock.json`) and remain **intentionally sealed/untouched** because `PF_DEV + PF_VAL` already trigger Section 15 stopping rule **`CAUSALITY_LIMITED`** (`Scientific feasibility = FAIL`).
3. **Claims Discipline:** Retain `PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED`, `HARDWARE_MCU_TIMING = NOT_VERIFIED`, `chipset_locked = False`, and `Track A M7 = NO-GO` on all derived artifacts.
