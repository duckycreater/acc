# Track A — M6.2 Robust Controller Research & Paired Ablation Report

- **Rooms Evaluated (Non-Sealed Only):** `R03, R07, U01, U02, U03, U04, V01, V03, W01, W05, W06`
- **Selected Best Candidate:** `A6_m62_extended_fir_robust`
- **Wall Time:** `3995.0 s`

## Paired Ablation Summary vs Frozen D.1 (`A0_frozen_d1`)

| Variant | Traffic dL (dB) | Delta dL | Traffic Cov6 (%) | U01–U04 Cov6 (%) | W05 HVAC P05 Amp (dB) | V01 Traffic dL (dB) | Worst P05 All (dB) | Full SI OK |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `A0_frozen_d1` | `5.044` | `+0.000` | `25.54%` | `15.50%` | `2.197` | `6.135` | `2.197` | `PASS` |
| `A1_freq_dep_reg` | `4.630` | `-0.414` | `14.85%` | `10.92%` | `2.679` | `5.306` | `2.679` | `PASS` |
| `A2_safe_spatial_tail` | `5.015` | `-0.029` | `25.36%` | `16.33%` | `0.000` | `6.195` | `0.000` | `PASS` |
| `A3_conf_virtual_sensing` | `5.081` | `+0.037` | `27.39%` | `18.25%` | `2.178` | `6.190` | `2.178` | `PASS` |
| `A4_online_sp_and_fb` | `4.645` | `-0.399` | `13.70%` | `7.16%` | `0.705` | `5.361` | `0.705` | `PASS` |
| `A5_m62_full_robust` | `4.546` | `-0.498` | `11.67%` | `6.17%` | `0.000` | `5.284` | `0.000` | `PASS` |
| `A6_m62_extended_fir_robust` | `5.276` | `+0.232` | `33.61%` | `30.50%` | `0.792` | `6.327` | `0.792` | `PASS` |
