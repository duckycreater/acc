# AAS-Bar V5.0 Phase F — Consolidated Failure & Integrity Ledger

Records all historical failures carried forward (`BUG-001..063`, `FL-M60`, `FL-M61`, `FL-E0..E7`) and all M0 forensic findings without omission.

## 1. Historical Track A M6 & Phase E Failures Carried Into Phase F
- **Track A M6 (`M64_M4=FAIL`, `M64_M5=FAIL`, `M7=NO-GO`):** `A0_frozen_d1` on 108 MC rooms achieved `1.3803 dB` mean traffic attenuation (`SI=99.07% < 100%`, `p05<=1dB=93.06% < 95%`, `cov6=0.31%`).
- **Phase E7 (`Verdict=PIVOT`, `2/7` screening gates on `Y01–Y12`):** Best commissioned architecture `I_coplanar_huygens_metasurface` achieved `4.95/4.68/0.44/0.13 dB` (`worst_p05=0.014 dB`, `SI=100%`) against `10/10/6/3 dB` screening due to `-18 dB` flanking + `-24 dB` interior noise floors and sparse/causal bandwidth limits.
- **Phase E3 (`FL-E3-01`):** Frozen `arch_bundle_e.py` Family `F` pre-arrival causality `1.044e-6 > 1e-6` due to frozen liner truncation; Phase F uses Kramers-Kronig minimum-phase causal cepstral liners (`<= 1e-6` verified in F0).

## 2. F0 Reproduced Defects & Root-Cause Findings
- **`BUG-057..BUG-063`:** All 7 reproduced and governed under `src/phase_f/integrity/` (see `f0_integrity/f0_bug_057_063_audit.md` and `f0_integrity/f0_reproduced_failures.csv`).
- **Legacy Phase E Integrity Defects:** `verify_e7_freeze_integrity` key mismatch (`DEF-E7-FREEZE`), `phase_e5_transmission_first.py` `d_iface_clean`/`enforce_convergence=False` (`DEF-E5-IFACE`), and `split_audit.py` relative-path bypass (`DEF-E0-RELPATH`) reproduced and remediated inside `src/phase_f/`.
- **`1.5 cm / 300–400 Hz` TF Uncertainty:** Free-field 1.5 cm geometric positioning error produces only 4.72 deg at 300 Hz, 6.30 deg at 400 Hz, and 15.74 deg at 1000 Hz, so free-field displacement ALONE cannot explain a +-45 deg phase-uncertainty cutoff at 300-400 Hz. Instead, +-45 deg commissioning phase uncertainty above ~245-400 Hz arises from the COMBINATION of: (1) 3D reverberant modal spatial phase gradients near anti-resonances (ISM P95 ~8.5-10.2 deg at 300-400 Hz), (2) sparse 24-pt spatial aliasing above f_Nyq=245.0 Hz + RMT extrapolation error (empirical 3D ISM interpolation P95 173.6-177.5 deg; parametric envelope 15.6-45.1 deg), (3) +-0.25 sample clock offset (9.00 deg @ 400 Hz), and (4) 0.6 dB orientation + 18 dB probe SNR.

## 3. Unverified External Boundaries (Mandatory `NOT_VERIFIED`)
- `PRO3_ACTIVE_ONLY_BENCHMARK = NOT_VERIFIED`
- `HARDWARE_MCU_TIMING = NOT_VERIFIED`
- `THERMAL_TRANSIENT_MODEL = NOT_VERIFIED`
- `ASAC_DAEX32EP_4_XMAX = NOT_VERIFIED` (missing in manufacturer datasheet)
- `EXPERIMENTAL_LAB_VALIDATION = NOT_VERIFIED`
- `PCB_OR_PRODUCT_READINESS = NO-GO`
