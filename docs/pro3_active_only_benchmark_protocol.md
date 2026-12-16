# Reproducible Protocol — AirPods Pro 3 Active-Only ANC ON/OFF Benchmark (`TIER_A_ACOUSTIC_FIXTURE`)

- **Current Benchmark Status:** `PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED`
- **Phase F Dependency Graph Status:** `NOT_VERIFIED` (`BenchmarkTier = TIER_A_ACOUSTIC_FIXTURE`)
- **Reason:** No verified, independent controlled-fixture acoustic dataset separating AirPods Pro 3 passive ear-tip isolation (`ANC OFF`) from active-only cancellation (`ANC ON - ANC OFF`) with raw SHA-256-verified 3-state waveforms, multi-refit seal-leakage repeatability, and self-noise floor masking exists in this repository or in public third-party reviews.

---

## 1. Objective & Benchmark Tier Governance

Establish a repeatable, audit-grade laboratory protocol to measure the **active-only** frequency-dependent noise cancellation $\Delta L_{\text{active}}(f)$ of AirPods Pro 3 (or any reference in-ear ANC device) strictly separated from passive ear-tip seal isolation $\Delta L_{\text{passive}}(f)$. This protocol governs whether the Phase F provisional "AirPods Pro 3-class" North Star targets (`30 / 30 / 25 / 20 dB` across `30–80 / 80–250 / 250–500 / 500–1000 Hz` at `>= 95%` coverage) can ever be promoted from aspirational research hypotheses (`NORTH_STAR_TARGET_PRO3_NOT_VERIFIED`) to a verified `TIER_A_ACOUSTIC_FIXTURE` reference.

- **Strict Tier Separation (`BUG-060`):** `TIER_A_ACOUSTIC_FIXTURE` measurements MUST NEVER be mixed with `TIER_O_ORACLE_BOUND`, `TIER_S_OFFLINE_SIM`, or `TIER_CL_CLOSED_LOOP` simulation rows.
- **No Passive Credit Rule:** Passive ear-tip attenuation (`State 0 -> State 1`) MUST NEVER be credited toward active-only cancellation (`State 1 -> State 2`).

---

## 2. Acoustic Test Fixture, Chamber Uniformity & Incidence Checks

1. **Coupler / HATS:** Calibrated ITU-T P.58 Head and Torso Simulator (e.g., GRAS 45BC/45CA or Brüel & Kjær Type 5128) equipped with IEC 60318-4 / 60318-7 occluded-ear simulators (`10 Hz–10 kHz` flat response, calibration traceable to NIST/PTB with documented coupler transfer function).
2. **Diffuse-Field vs Multi-Azimuth Plane-Wave Incidence Check:**
   - **Diffuse Field:** Reverberant / multi-loudspeaker diffuse-field chamber with **at least 4 uncorrelated loudspeakers** (`>= 4` channels at $\pm 45^\circ, \pm 135^\circ$ azimuth, or an 8-channel 3D ring) driven by mutually uncorrelated stationary excitations, verified via free-space microphone survey around the HATS head position to achieve **`<= ±1.5 dB` spatial uniformity** across `25–4000 Hz` at `65`, `75`, and `85 dBA` SPL.
   - **Multi-Azimuth Plane-Wave Cross-Check:** In an anechoic or free-field-gated setup, repeat the 3-state measurement at discrete horizontal incidence angles $\theta \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ, 180^\circ\}$ to quantify directional feedforward-beamformer sensitivity and report the diffuse-vs-plane-wave discrepancy $\Delta_{\text{inc}}(f) = \Delta L_{\text{active,diffuse}}(f) - \Delta L_{\text{active,pw}}(f,\theta)$.
3. **Standardized Acoustic Stimuli (Matched to Phase F Noise Classes):**
   - Broadband pink noise (`20–4000 Hz`, `60 s` steady-state)
   - Urban road traffic recording (`75 dBA` and `85 dBA`, `60 s`)
   - Stationary tonal + broadband HVAC (`50/100/150/200 Hz` harmonics + floor, `60 s`)
   - Transient / impulsive disturbance (`85 dBC` peak)
   - Speech-in-noise reference (`300–3400 Hz`, verifying Transparency/Adaptive modes remain explicitly OFF during ANC-only benchmark)

---

## 3. Strictly Separated Three-State Measurement & Multi-Refit Seal-Leakage Repeatability

### 3.1 Three-State Matched Measurement Sequence
For each independent ear-tip insertion (left and right ears recorded simultaneously, `24-bit / 48 kHz` minimum uncompressed PCM):

1. **State 0 — Unoccluded Open Ear (`P_open`):** Measure eardrum-reference PSD $S_{\text{open}}(f)$ on the bare HATS ear simulator without earbuds inserted.
2. **State 1 — Fitted Passive Seal (`P_off`):** Insert earbuds with **ANC explicitly OFF** (Transparency OFF, Adaptive Audio OFF, Conversation Awareness OFF); record $S_{\text{off}}(f)$ under the exact identical calibrated stimulus realization:
   $$\Delta L_{\text{passive}}(\text{band}) = 10 \log_{10}\!\left(\frac{\int_{\text{band}} S_{\text{open}}(f)\,df}{\int_{\text{band}} S_{\text{off}}(f)\,df}\right)$$
3. **State 2 — Fitted Active ANC (`P_on`):** **Without touching, bumping, or moving the earbud fit**, enable **ANC ON** remotely via Bluetooth; wait `>= 10 s` for adaptive filter convergence; record $S_{\text{on}}(f)$ over an identical `60 s` stimulus window:
   $$\Delta L_{\text{active}}(\text{band}) = 10 \log_{10}\!\left(\frac{\int_{\text{band}} S_{\text{off}}(f)\,df}{\int_{\text{band}} S_{\text{on}}(f)\,df}\right)$$
   $$\Delta L_{\text{total}}(\text{band}) = 10 \log_{10}\!\left(\frac{\int_{\text{band}} S_{\text{open}}(f)\,df}{\int_{\text{band}} S_{\text{on}}(f)\,df}\right) = \Delta L_{\text{passive}}(\text{band}) + \Delta L_{\text{active}}(\text{band})$$

### 3.2 Multi-Refit Seal-Leakage Repeatability Criterion
Because in-ear ANC relies critically on viscoelastic ear-tip sealing (`BUG`/fit-sensitivity), single-fit or cherry-picked best-seal curves are invalid:
- **Minimum Refit Count:** Perform **`N_refit >= 5` independent complete removals and re-insertions** per ear-tip size (with documented tip size and insertion depth jig).
- **Seal-Leakage Verification & Logging:** Before and after each `State 1 -> State 2` pair, log:
  1. Low-frequency passive seal ratio $\Delta L_{\text{passive}}(50\text{–}200\text{ Hz})$ and acoustic seal-impedance check (plus the device's built-in Acoustic Seal Test pass/fail status).
  2. Repeatability criterion: across the `N_refit >= 5` trials, report **all** trials (never discarding outliers silently), compute median, IQR, min/max, and 95% bootstrap CI, and flag any refit exhibiting `> 2.0 dB` low-frequency seal drop relative to the median passive baseline as a documented leaky-seal sub-regime.

---

## 4. Active-Only SNR Floor & Ear-Simulator Self-Noise Check

In high-attenuation bands (`30–40 dB` active + `10–35 dB` passive), eardrum sound pressure during `State 2` can approach the electronic noise floor of the IEC 60318-4 microphone preamplifier or the earbud's own internal DAC/amplifier self-noise:
- **Zero-Stimulus Self-Noise Floor (`S_noise`):** Record `60 s` in the silent chamber (`<= 15 dBA` ambient floor) with earbuds fitted in both `ANC OFF` (`S_noise_off`) and `ANC ON` (`S_noise_on`).
- **Mandatory `>= 15 dB` SNR Floor Criterion:** For every reported 1/3-octave band and Phase F core band across **`30–1000 Hz`**, verify:
  $$\text{SNR}_{\text{active}}(f) = 10 \log_{10}\!\left(\frac{E_{\text{on}}(f)}{E_{\text{noise,on}}(f)}\right) \ge 15.0\text{ dB}$$
- Any band where $\text{SNR}_{\text{active}}(f) < 15.0\text{ dB}$ MUST be explicitly flagged as `SNR_FLOOR_LIMITED` (dynamic-range ceiling of the fixture/earbud self-noise), rather than misinterpreted as true physical cancellation saturation.

---

## 5. Reporting Schema & Digital Provenance Manifest Rules

### 5.1 Frequency Bands & Linear-Energy Integration
All acoustic attenuation metrics MUST use **unweighted linear-energy PSD integration** (never point-wise dB averaging and never A-weighted masking of low-frequency error):
- **1/3-Octave Spectrum:** Standard IEC 61260 center frequencies from `25 Hz` to `2000 Hz` (`25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000 Hz`).
- **4 Mandatory Phase F Core Bands:**
  - `30–80 Hz` (Low Bass)
  - `80–250 Hz` (Primary Room Modal Band)
  - `250–500 Hz` (Mid-Low Transition)
  - `500–1000 Hz` (Midband)
- **Exploratory Extensions (Reported Separately):** `20–30 Hz` and `1000–2000 Hz`, plus broadband `LAeq` and `LCeq` residuals.

### 5.2 Digital Provenance & SHA-256 Hash Manifest
Any candidate `TIER_A_ACOUSTIC_FIXTURE` dataset submitted to elevate `PRO3_ACTIVE_ONLY_BENCHMARK` from `NOT_VERIFIED` MUST include:
1. Raw `24-bit / 48 kHz` uncompressed WAV files for `P_open`, `P_off`, `P_on`, `S_noise_off`, `S_noise_on`, and chamber reference `S_stim` across all `N_refit >= 5` trials.
2. Calibration certificate metadata, coupler sensitivity (`mV/Pa`), and chamber spatial uniformity survey CSV (`<= ±1.5 dB`).
3. `manifest.json` (sampling rate, firmware version, ear-tip size, seal-test log, timestamp, instrument chain) and `artifact_hashes.json` containing **SHA-256 checksums of every raw WAV, CSV, and JSON file**.

---

## 6. Independent Published Measurement Review (Literature & Lab Tests)

Independent third-party laboratory evaluations of Apple AirPods Pro 3 (including *SoundGuys* and *RTINGS* evaluations using IEC 60318-4 / Brüel & Kjær Type 5128 head-and-torso simulators) provide useful qualitative context on in-ear ANC performance, but **do not satisfy this protocol**:

- **Published Passive Ear-Tip Isolation (Foam-Infused Silicone Tips):**
  - `< 200 Hz`: `~0–10 dB` (highly sensitive to airtight ear-canal seal)
  - `200–2000 Hz`: `~10–20 dB`
  - `> 2000 Hz`: `~30–40 dB`
- **Published Combined Total Attenuation (`ANC ON` vs Open Ear):**
  - `< 300 Hz`: `~30–40 dB` (dominated by active cancellation)
  - `300–2000 Hz`: `~35–40 dB` (combined passive + active)
  - Broadband overall reduction: `~40 dB` (~90% perceived loudness reduction when properly sealed)

### Why `PRO3_ACTIVE_ONLY_BENCHMARK` Remains Strictly `NOT VERIFIED`
Auditing those published reviews against Sections 2–5 reveals 7 unresolved evidence gaps:
1. **No raw SHA-256-verified 3-state (`P_open` / `P_off` / `P_on`) fixture WAVs or transfer functions** are published.
2. **Incomplete Active-Only Separation:** Published headlines emphasize combined total attenuation (`State 0 -> State 2`) or smoothed graphical overlays rather than exact linear-energy `Delta_active = 10 log10(E_off / E_on)` across all bands without passive credit.
3. **No Multi-Refit Seal-Leakage Repeatability Dataset:** Individual `N_refit >= 5` curves, seal-check impedance logs, and 95% confidence intervals are not available in raw machine-readable form.
4. **No Active-Only Self-Noise / `>= 15 dB` SNR Floor Mask** per 1/3-octave band over `30–1000 Hz`.
5. **No Verified Diffuse-vs-Multi-Azimuth Plane-Wave Uniformity Audit (`±1.5 dB`, `>= 4` speakers)** paired with raw curves.
6. **No Unweighted 4-Band (`30–80`, `80–250`, `250–500`, `500–1000 Hz`) Linear-Energy Tables** matching Phase F's unweighted energy metric.
7. **No Reproducible Digital Provenance Manifest** (`manifest.json` + `artifact_hashes.json`).

Accordingly, **`PRO3_ACTIVE_ONLY_BENCHMARK = NOT VERIFIED`** (`NOT_VERIFIED` in `f0_dependency_graph.json`) is strictly retained until a compliant, SHA-256-verified dataset is obtained (no physical testing is conducted in simulation-only Phase F).

---

## 7. Fundamental Physical Difference: Ear-Canal Occlusion vs Room-Scale Active-Only Cancellation

Treating AirPods Pro 3 (`30–40 dB` in-ear attenuation) as a direct performance template for room-scale active-only ANC without physical scaling obscures five fundamental acoustic-physics differences:

| Physical Dimension | In-Ear Occluded Ear Canal (AirPods Pro 3) | Room-Scale Active-Only Cancellation (AAS-Bar Phase F) |
|---|---|---|
| **Controlled Volume & Modal Density** | `~1–2 cm³` closed cavity (`L ≈ 2.2 cm`). First longitudinal half-wave resonance lies around `~7.8 kHz` (`c0 / 2L`). Below `~4 kHz`, the acoustic field is spatially **uniform (0D lumped compliance, 1 DOF)** at the tympanic membrane. | `~30–90 m³` 3D enclosure (`~10^7×` larger volume). Schroeder frequency `~190–230 Hz`; hundreds of overlapping 3D eigenmodes exist inside `30–1000 Hz`, requiring global multi-point volumetric control. |
| **Passive Boundary & Flanking** | Viscoelastic ear tip physically seals the canal, delivering `10–40 dB` passive isolation above `200 Hz` and sealing off secondary flanking paths when properly fitted. | Occupants wear **no device** and the room remains open/habitable. Uncontrolled structural flanking and interior noise create an irreducible floor $\Delta_{\max} = -10\log_{10}(r_{\text{unobs}})$ independent of primary aperture control. |
| **Spatial Aliasing & Commissioning Error** | Feedback/feedforward MEMS mics sit within `< 1 cm` of the eardrum (`f_Nyq > 17 kHz`). Virtually zero spatial aliasing or modal positioning sensitivity below `4 kHz`. | Sparse room/aperture grids (`d ≈ 0.20–0.70 m`) suffer spatial Nyquist aliasing above `245–850 Hz`, plus reverberant modal phase gradients (`±45°` commissioning uncertainty above `~245–400 Hz` when combined with clock/RMT error). |
| **Causality & Acoustic Preview** | Feedback mic is co-located directly at the error target (`~10–15 µs` travel); shell-to-ear path has negligible reverberation tail, enabling high-gain feedback + short feedforward filters. | Multi-meter room impulse responses (`RT60 = 0.35–0.80 s`), `K_io` DMA/ADC latency (`0.25–4.0 ms`), and oblique exterior incidence limit causal acoustic preview and require directional Huygens/transmission-first sensing. |
| **Actuator Radiation Impedance & Desired Sound** | Micro-driver sees closed `1.5 cm³` cavity compliance (high acoustic impedance load; small diaphragm displacement produces `> 100 dB SPL`). Desired audio is injected electrically inside the sealed canal. | Room speakers radiate into open 3D room impedance under `Vmax / Xmax / Pmax` SI limits while simultaneously preserving desired indoor speech, music, and alarms (`|ΔL_des| <= 1 dB`, `NMSE <= -20 dB`). |
