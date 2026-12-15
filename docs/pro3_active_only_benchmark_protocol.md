# Reproducible Protocol — AirPods Pro 3 Active-Only ANC ON/OFF Benchmark

- **Current Benchmark Status:** `PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED`
- **Reason:** No verified, independent controlled-fixture acoustic dataset separating AirPods Pro 3 passive ear-tip isolation (`ANC OFF`) from active-only cancellation (`ANC ON - ANC OFF`) exists in this repository.

## 1. Objective
Establish a repeatable laboratory protocol to measure the **active-only** frequency-dependent noise cancellation transfer function $\Delta L_{\text{active}}(f)$ of AirPods Pro 3 (or any reference in-ear ANC device) strictly separated from passive ear-tip seal attenuation, so that the Phase E "AirPods Pro 3-class" North Star research hypotheses (`30/30/25/20 dB` across `30–80 / 80–250 / 250–500 / 500–1000 Hz`) can eventually be audited against real fixture measurements.

## 2. Acoustic Test Fixture & Instrumentation
1. **Coupler / HATS:** Calibrated ITU-T P.58 Head and Torso Simulator (e.g., GRAS 45BC/45CA or Brüel & Kjær 5128) equipped with IEC 60318-4 / 60318-7 ear simulators (10 Hz–10 kHz flat calibration traceable to NIST/PTB).
2. **Sound Field Chamber:** Reverberant / multi-speaker diffuse-field test chamber (minimum 4 uncorrelated loudspeakers at $\pm 45^\circ, \pm 135^\circ$ azimuth) capable of uniform $\pm 1.5\text{ dB}$ field over `25–4000 Hz` at `65`, `75`, and `85 dBA` SPL.
3. **Stimuli (Matched to AAS-Bar Noise Classes):**
   - Pink noise (`20–4000 Hz`, 60 s steady)
   - Urban road traffic recording (`75 dBA` & `85 dBA`, 60 s)
   - Stationary tonal HVAC (`50/100/150/200 Hz` + broadband floor)
   - Impulse / transient impact (`85 dBC` peak)

## 3. Strictly Separated Three-State Measurement Procedure
For each of **at least $N_{\text{refit}} = 5$ independent ear-tip re-insertions** (recording seal-check leakage each time):
1. **State 0 — Open Ear (`P_open`):** Measure eardrum-reference PSD $S_{\text{open}}(f)$ without earbuds inserted.
2. **State 1 — Fitted Passive Seal (`P_off`):** Insert earbuds with ANC **explicitly OFF** (Transparency OFF, Adaptive Audio OFF); measure $S_{\text{off}}(f)$ under identical calibrated chamber stimulus.
   - Passive isolation: $\Delta L_{\text{passive}}(f) = 10 \log_{10}\!\left(S_{\text{open}}(f) / S_{\text{off}}(f)\right)$.
3. **State 2 — Fitted Active ANC (`P_on`):** Without touching or moving the earbud fit, enable **ANC ON** via Bluetooth; wait 10 s for adaptive convergence; measure $S_{\text{on}}(f)$ over identical 60 s stimulus.
   - **Active-only ANC:** $\Delta L_{\text{active}}(f) = 10 \log_{10}\!\left(S_{\text{off}}(f) / S_{\text{on}}(f)\right)$ (strictly excluding $\Delta L_{\text{passive}}$!).

## 4. Reporting & Verification Criteria
- Report 1/3-octave and 4-band energy-averaged $\Delta L_{\text{active}}(f)$ across `30–80`, `80–250`, `250–500`, `500–1000 Hz`, median and 95% CI across $\ge 5$ refits, self-noise floor check (`SNR >= 15 dB` above ear-simulator noise floor), and raw WAV/CSV SHA-256 hashes.
- Until such an independent dataset is acquired and archived with full provenance, retain `PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED`.
