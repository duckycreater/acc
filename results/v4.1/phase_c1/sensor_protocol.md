# Phase C.1 Physical Sensor & Commissioning Protocol (`C1.1`)

## Deployed Hardware Sensors (Runtime)
1. **Exterior Reference Microphones (`R = 2`):** Glass-isolated exterior sensors (`18 dB` glass TL + `5%` residual FBN, `40 dB` sensor SNR).
2. **Permanent Wall/Frame Monitor Microphones (`E = 8`):** Mounted on perimeter frame/walls (`45 dB` sensor SNR); measure `p_m[n] = d_m[n] + (S_m * u)[n] + n_m[n]`.
3. **NO Permanent Living-Zone Microphones:** Virtual living-zone control points (`M_v = 24`) are NEVER read during runtime; estimated strictly via `d_hat_m = p_m - S_hat_m*u`, `d_hat_v = O*d_hat_m`, `e_hat_v = d_hat_v + S_hat_v*u`.

## Commissioning / Calibration Procedure (Required Before First Use)
- **Step 1 — Wall Monitor & Feedback SPE (`3.5 s`):** Orthogonal broadband voltage probes (`1.5 V rms`, `15.0 dB` physical mic-output SNR) identify `S_hat_m` and `F_hat_ref`.
- **Step 2 — Temporary Roving Calibration Mic (`3.5 s` SPE + `5.0 s` ambient RMT):** A temporary roving calibration mic visits the living zone (`18.0 dB` SNR, modeled with `1.5 cm` hand-held placement jitter) to identify `S_hat_v` and `O`.
- **Why Blind `O * S_hat_m` (Level 3) Is Rejected:** Across all rooms in `sensing_results.json`, projecting loudspeaker paths through primary-field filter `O` produces **`> +5 dB` modal misalignment** (`sufficient_for_global_anc = False`). Therefore, **temporary roving commissioning is an explicit physical product requirement**, NOT hidden as automatic calibration.