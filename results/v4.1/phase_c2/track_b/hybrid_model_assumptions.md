# Track B Hybrid Multiband Physics Assumptions & Limitations (`C2-B.2`)

- **Three-Baseline Separation:** Baseline A = Original room; Baseline B = Upgraded passive envelope (`ANC OFF`); Baseline C = Hybrid (`ANC ON`). All metrics computed strictly on linear energy.
- **Passive Envelope Model:** Frequency-dependent Transmission Loss (`30 Hz–16 kHz`) with structural flanking ceiling at `32 dB` (`sensitivity ±3 dB`). Lumped aperture + flanking approximation (NOT 3D FEM structural vibro-acoustics).
- **Active Simulation Band (`30–1000 Hz` @ `fs = 4 kHz`):** Multi-source incoherent exterior aperture (`K_s = 3` independent sub-sources). Frequencies `> 1000 Hz` are explicitly passive-only (`ΔL_active = 0 dB`).
- **L1 vs L2 Transfer Cross-Check (`R03`):** Magnitude correlation `50–300 Hz` = `0.8075`; RIR energy retained: `100.0%` (`160 ms`) vs `100.0%` (`250 ms`).
- **Spatial Grid Wavelength Limitation:** Standard `10×10×3` grid meets `>= 4 pts/lambda` at `80 Hz` (`10.2 pts/λ`) and marginal at `250 Hz` (`3.3 pts/λ`), and is explicitly undersampled at `500–1000 Hz` (`0.8–1.6 pts/λ`). High-frequency active numbers above 500 Hz must be treated as coarse screening only.