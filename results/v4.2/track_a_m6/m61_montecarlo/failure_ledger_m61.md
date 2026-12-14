# Track A — M6.1 Monte Carlo Failure Ledger

- **Episodes with SI violations:** `2/216`
- **Episodes with `worst_p05_amp_db > 1.0 dB`:** `15/216`
- **Traffic rooms with `global_dl_db < 3.0 dB`:** `108/108`
- **Traffic rooms with `cov6_pct < 20.0%`:** `108/108`

## Top 10 Worst Traffic Rooms (by Global Attenuation)

| Room | Archetype | dL (dB) | Cov3 (%) | Cov6 (%) | P05 Amp (dB) | SPE (dB) | Cluster |
|---|---|---:|---:|---:|---:|---:|---|
| `MC013` | `compact_bedroom` | `0.082` | `1.3` | `0.0` | `1.712` | `-19.39` | `secondary_path_and_clock_mismatch_amp` |
| `MC045` | `living_room` | `0.137` | `4.7` | `0.0` | `2.678` | `-20.21` | `secondary_path_and_clock_mismatch_amp` |
| `MC043` | `compact_bedroom` | `0.145` | `9.3` | `0.0` | `3.228` | `-19.93` | `secondary_path_and_clock_mismatch_amp` |
| `MC034` | `studio_loft` | `0.191` | `0.3` | `0.0` | `0.883` | `-19.55` | `high_uncorrelated_flanking_interior` |
| `MC073` | `compact_bedroom` | `0.321` | `2.3` | `0.0` | `1.701` | `-20.87` | `secondary_path_and_clock_mismatch_amp` |
| `MC016` | `studio_loft` | `0.402` | `3.3` | `0.0` | `1.539` | `-14.16` | `spatial_tail_amplification_other` |
| `MC063` | `living_room` | `0.455` | `1.7` | `0.0` | `0.999` | `-19.72` | `high_uncorrelated_flanking_interior` |
| `MC061` | `compact_bedroom` | `0.484` | `2.7` | `0.0` | `0.465` | `-19.30` | `high_uncorrelated_flanking_interior` |
| `MC097` | `compact_bedroom` | `0.570` | `2.7` | `0.0` | `0.368` | `-18.06` | `high_uncorrelated_flanking_interior` |
| `MC081` | `living_room` | `0.602` | `2.0` | `0.0` | `0.235` | `-17.06` | `high_uncorrelated_flanking_interior` |

## Top 10 Worst P05 Amplification Episodes

| Room | Noise | dL (dB) | P05 Amp (dB) | Hotspot >1dB (%) | SPE (dB) | Cluster |
|---|---|---:|---:|---:|---:|---|
| `MC045` | `rain` | `-0.930` | `4.052` | `29.7` | `-20.21` | `secondary_path_and_clock_mismatch_amp` |
| `MC043` | `karaoke` | `1.296` | `3.933` | `14.7` | `-19.93` | `tonal_standing_wave_amplification` |
| `MC043` | `traffic` | `0.145` | `3.228` | `22.0` | `-19.93` | `secondary_path_and_clock_mismatch_amp` |
| `MC045` | `traffic` | `0.137` | `2.678` | `12.7` | `-20.21` | `secondary_path_and_clock_mismatch_amp` |
| `MC062` | `mixture_traffic_speech` | `0.518` | `2.620` | `16.0` | `-17.23` | `secondary_path_and_clock_mismatch_amp` |
| `MC059` | `rain` | `-0.033` | `2.599` | `17.3` | `-21.68` | `secondary_path_and_clock_mismatch_amp` |
| `MC013` | `mixture_traffic_speech` | `0.017` | `1.994` | `11.0` | `-19.39` | `secondary_path_and_clock_mismatch_amp` |
| `MC013` | `traffic` | `0.082` | `1.712` | `8.7` | `-19.39` | `secondary_path_and_clock_mismatch_amp` |
| `MC073` | `traffic` | `0.321` | `1.701` | `10.0` | `-20.87` | `secondary_path_and_clock_mismatch_amp` |
| `MC093` | `traffic` | `0.844` | `1.639` | `9.3` | `-14.31` | `secondary_path_and_clock_mismatch_amp` |
