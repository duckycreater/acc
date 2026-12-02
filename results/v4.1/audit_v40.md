# AAS-Bar V4.0 Codebase Audit Report (`audit_v40.md`)

**Audited Baseline Commit:** `6ec8503778455c38c42ebe63f4817aac9f206493` (`main`)
**Audit Branch:** `research/acoustic-v41`
**Decision on V4.0 Baseline:** **NO-GO for PCB / KiCad Hardware** (V4.0 global attenuation is negative across 4–8 bars; verdict was hardcoded). Project remains **OPEN for V4.1 Physics & Oracle Validation (M0–M2)**.

---

## 1. Complete Audit Issue Register (IDs 001–018)

| ID | Severity | File & Line (`6ec8503`) | Verified Defect / Root Cause | Impact | V4.1 Remediation |
|---|---|---|---|---|---|
| **001** | **Critical** | `src/run_pipeline_v4.py:55-91` | `overall = "CONDITIONAL GO (Proceed to KiCad...)"` is hardcoded on line 90 even though `P0_ANC_Out_To_In` evaluated to `"NO-GO"` (`v4_quantitative_results.json:267`). `P3_App_Control_API` (line 88) is hardcoded `"GO"` without schema validation; 4 other gates cannot emit `FAIL`. | False positive hardware recommendation contradicting measured failure. | **M0:** Deterministic `src/evaluation/gates.py` (`FAIL -> NO-GO`, missing -> `NOT VERIFIED`, NaN/Inf -> `INVALID`). |
| **002** | **Critical** | `src/fxlms_adaptive_v4.py:210-250` | Adaptive MIMO FxLMS minimizes error solely at near-bar mics (`ALL_ERROR_MICS`, 15–28 cm from speakers). | Global room modal mean degrades from `+0.59 dB` (2 bars) to `-0.23 dB` (4 bars), `-1.76 dB` (6 bars), `-3.08 dB` (8 bars). | **M2 / M5:** Global living-zone pressure matching oracle (M2), then virtual-sensing global controller (M5). |
| **003** | **Critical** | `src/scenario_tests_v4.py:213-216` | Privacy boundary cancellation subtracts a hardcoded synthetic fraction `sp_corr - 0.38 * signal.lfilter(b_bp, a_bp, sp_corr)` instead of propagating Bar 1 through `bar_1_to_corridor`. | Non-physical privacy attenuation claim. | **M1 / M7:** Replace with physical `bar -> corridor` transfer path and separate containment vs masking. |
| **004** | **High** | `src/fxlms_adaptive_v4.py:301,327` | `delay_samp = int(round(self.loop_delay_us * 1e-6 * self.fs))` rounds `12 us` @ `48 kHz` (`0.576` samples) to `1 sample = 20.83 us` (+73.6% latency error). | ADAU1777 `12 us` claim was never actually simulated in the time-domain loop. | **M1 / M4:** Fractional-delay FIR/Farrow filter verified in magnitude & phase; full latency budget breakdown. |
| **005** | **High** | `src/speaker_model_v4.py:21-32,110` | Assumed T/S parameters; soft limiter `v_sat * np.tanh(y / v_sat)` with dimensionless `v_sat=0.85` has zero link to $X_{\max}$ (m), rail voltage $V_{\max}$ (V), or thermal power $P_{\max}$ (W). | Cannot verify physical excursion or SPL headroom. | **M1:** SI-unit `src/physics/speaker_twin_v2.py` with `configs/speakers/drivers.yaml` (`Dayton ND91-4`, `Tang Band W3-1876S`, Rev 1.3 `1.10 L` + `0.5–2.0 L` sweep). |
| **006** | **High** | `src/fxlms_adaptive_v4.py:268,296` | Secondary path `G_room` truncated to `sec_len = 640` taps (`13.33 ms`) inside a room with `RT60 = 520 ms`. | Unmeasured tail energy loss and phase distortion in modal band. | **M1:** Explicit RIR truncation energy & phase audit in `src/physics/ism_engine.py`. |
| **007** | **High** | `src/room_physics_v4.py:67`, `src/fxlms_adaptive_v4.py:330` | Single reference microphone (`REF_MIC`) with zero acoustic feedback path (`bar -> ref_mic`). | Unrealistic feedforward isolation; ignores howling/feedback instability and multi-entry incoherence. | **M1 / M4:** Multi-entry transmission model & multi-reference / acoustic feedback benchmark. |
| **008** | **High** | `src/fxlms_adaptive_v4.py:314-317` | Online SPE runs only during 0.6 s pre-calibration, never tracks room changes during ANC operation. | Fails to test plant drift / freeze / reacquire. | **M5 / M6:** Separate calibration vs online tracking with plant perturbation stress tests. |
| **009** | **High** | `src/fxlms_adaptive_v4.py:53-55` | `ambient = rng.standard_normal(...) * (0.05 * 10**(snr_probe_db/20))` scales ambient against probe level *before* secondary path attenuation `G_eff_true`. | Misdefined physical SNR at error microphone. | **M5:** Redefine probe SNR directly at microphone output after secondary path gain. |
| **010** | **High** | `src/scenario_tests_v4.py:402-411` | Dynamic movement slices 3 static tracks with instantaneous hard cuts (comment on line 402 claims "smooth 0.5s crossfade", which is absent in code). | Non-physical step discontinuity; does not test moving listener acoustics. | **M5 / M6:** Continuous spatial trajectory interpolation / time-varying transfer evaluation. |
| **011** | **High** | `src/dataset_generator_v4.py` | Purely synthetic audio dataset (sinusoids + filtered noise bursts); no licensed real-world recordings or train/dev/test split. | Synthetic overfitting risk. | **M0 / M6:** Retain synthetic for unit tests; add manifest & held-out real recordings in subsequent milestone. |
| **012** | **High** | `src/room_physics_v4.py:24` | Single hardcoded room geometry (`4.2 x 3.5 x 2.8 m`, `RT60 = 0.52 s`). | Zero generalization evidence across residential/office room geometries. | **M1 / M2:** 10-room benchmark (`configs/rooms/benchmark_10_rooms.yaml`, `R01–R06` dev, `R07–R10` held-out). |
| **013** | **High** | `src/scenario_tests_v4.py:45-74`, `src/noise_map_v4.py:95,160` | Incompatible metrics mixed across tables: 1/3-octave bin dB mean (`np.mean(delta[modal_idx])`), spatial point dB mean (`np.mean(dL_modal)`), and error-mic MSE dB. | Numbers across tables are mathematically incomparable and hide high-energy amplification spots. | **M0:** Canonical energy-weighted global metric `src/evaluation/metrics.py` + P05/P10/median/P90/P95 + worst-5% tail. |
| **014** | **High** | `src/speaker_model_v4.py:21-32`, `src/scenario_tests_v4.py:539` | Assumed chip/driver/enclosure specs (`1.0 L` vs Rev 1.3 `1.10 L`; unverified ADAU1777 channel count vs actual MAC/s). | Hardware conclusions premature. | **M1 / M8:** Provenance-tagged driver YAML (`drivers.yaml`) and full workload profiling in M8. |
| **015** | **High** | `src/scenario_tests_v4.py:39`, `src/noise_map_v4.py:23`, `src/fxlms_adaptive_v4.py:403` | Hardcoded absolute Windows path `C:\Users\MINHDUC\.gemini\antigravity\scratch\acoustic_sim_v31`. | Non-portable across OS/CI environments. | **M0:** `pathlib.Path` relative to `REPO_ROOT` (`src/evaluation/reproducibility.py`). |
| **016** | **High** | Repository root | Zero automated unit, physics, or regression tests. | Silent regressions and math bugs undetected. | **M0–M2:** Full `pytest` suite under `tests/{unit,physics,regression}/`. |
| **017** | **Medium** *(new)* | `src/run_pipeline_v4.py:132` vs `data/output/v4_quantitative_results.json:98` | Markdown report hardcodes SPE misalignment as `"-33 dB"` in prose while the actual measured JSON value is `-19.86 dB`. | Report contradicts raw JSON data. | **M0 / M2:** All V4.1 report figures populated strictly from measured JSON artifacts. |
| **018** | **Medium** *(new)* | `src/scenario_tests_v4.py:315` vs `468` | Test C runs 4-bar traffic with `max_order=6, 20s` (Center Modal = `+1.06 dB`), whereas Test E runs 4-bar traffic with `max_order=5, 14s` (Center Modal = `-0.77 dB`). | Conflicting numbers for the same configuration within one report. | **M0–M2:** Unified config-driven evaluation windows and order specifications. |

---

## 2. Historical V4.0 Numbers Preserved (Read-Only Reference)

From `data/output/v4_quantitative_results.json` (commit `6ec8503`):
- **Test C (4 Bars, 20 s, Center Modal 80–250 Hz 1/3-oct bin mean):** Traffic `+1.06 dB`, Karaoke `-3.32 dB`, Construction `-0.39 dB`, Rain `+0.91 dB`.
- **Test E (Traffic, 14 s, 20×15 Heatmap Mean Modal dB / Cov≥3 dB):**
  - 2 Bars: `+0.59 dB` / `0.67%`
  - 4 Bars: `-0.23 dB` / `0%`
  - 6 Bars: `-1.76 dB` / `0%`
  - 8 Bars: `-3.08 dB` / `0%`
- **Corrected Baseline Re-Evaluation:** Generated automatically into `results/v4.1/baseline_results.json` by `src/evaluation/baseline_repro.py` without altering any V4.0 files.
