# AAS-Bar V5.0 Phase F — F4 Report: Occupied-Room Causal Streaming ANC & 7-Dimension Verdict

- **Protocol Version:** `v5.0_f4_rev2`
- **Architecture Mode:** `F3_archF_multisurface_observed`
- **Rooms Evaluated (Development Mode):** `PF_DEV_01, PF_DEV_02, PF_DEV_03, PF_DEV_04, PF_DEV_05, PF_DEV_06, PF_VAL_01, PF_VAL_02, PF_VAL_03, PF_VAL_04, PF_VAL_05, PF_VAL_06`
- **Split Isolation:** `YA01-YA06` untouched (`True`); `PF_FINAL` & `PF_RESERVE` untouched (`True`)
- **Host RAM:** peak RSS = `0.482 GB` (`<= 21.42 GB`), peak heap = `1585.98 MB`, wall time = `132.381 s`

## 1. 7-Dimension Acceptance Verdict (`f4_acceptance_verdict.json`)

- **Section 15 Conclusion:** `CAUSALITY_LIMITED`
- **Pro3 Active-Only Benchmark:** `NOT_VERIFIED`
- **Hardware / PCB Readiness:** `NO-GO`

| Dimension | 6-State Status |
|---|---|
| Scientific feasibility | `FAIL` |
| Numerical verification | `PASS` |
| Causal simulation | `PASS` |
| Robustness | `FAIL` |
| Physical implementation feasibility | `PASS` |
| Experimental validation | `NOT_VERIFIED` |
| Product readiness | `NOT_VERIFIED` |

## 2. Quantitative Gate Audit

- **Solver Gate (`<= 1e-5`):** max residual = `3.990e-06`, passed = `True`
- **Full-Episode `[0, N)` SI Bounds:** `100%` compliant = `True`
- **Spatial Amplification (`worst_p05_amp_db <= 1.0 dB`):** bounded max = `11.742 dB`, overall max = `11.742 dB`
- **Desired-Sound Preservation (`|dL| <= 1.0 dB`, `NMSE <= -20 dB`, `Speech >= 95%`):** bounded = `True`, all = `True`
- **`heapq` FG/BG Scheduler:** `True`

## 3. Priority-Band Closed-Loop Summary (`TIER_CL_CLOSED_LOOP`)

| Regime | Band (Hz) | Mean Active (dB) | Mean Airborne Ext (dB) | Mean Cov Target (%) | Target Met |
|---|---|---|---|---|---|
| `bounded_occupied` | `30-80` | 2.04 | 2.04 | 0.0% | `False` |
| `bounded_occupied` | `80-250` | 4.49 | 4.53 | 1.8% | `False` |
| `bounded_occupied` | `250-500` | 0.60 | 0.60 | 0.0% | `False` |
| `bounded_occupied` | `500-1000` | 0.19 | 0.17 | 1.2% | `False` |
| `unconstrained_moving` | `30-80` | 2.43 | 2.48 | 0.0% | `False` |
| `unconstrained_moving` | `80-250` | 3.41 | 3.56 | 0.7% | `False` |
| `unconstrained_moving` | `250-500` | -0.59 | -0.65 | 0.0% | `False` |
| `unconstrained_moving` | `500-1000` | -0.62 | -0.69 | 3.4% | `False` |
