# Architecture Model Card — `A_active_boundary` (Active Boundary Array (Aperture Plane / Perimeter Control))

- **Inputs:** Complex voltage vector u(f) [V] driving B_A secondary aperture transducers; exterior field H_ext(f) s(f).
- **Outputs:** Interior sound pressure p(f) [Pa] and net active transmitted boundary power [W].
- **Passive OFF State (`Baseline B`):** Standard single-glazed facade (Baseline A == Baseline B: 0 dB passive upgrade claimed).
- **Boundary Conditions:** Interior ShoeBox ISM room (L2) coupled to 9-patch complex mass-law/gap aperture + independent flanking H_flank.
- **Parameter Provenance / Assumptions:** Dayton ND91-4 SI driver twin (Vb=1.10 L); 6 mm glass mass-law (15 kg/m^2, f_c=2100 Hz); flanking 32 dB (analytical).
- **Fidelity Level:** L2 Coupled ISM + Complex Boundary Transmission
- **Validity Range:** 20–1000 Hz well-resolved; 1000–2000 Hz exploratory (requires dense aperture spacing <= lambda/2 = 8.6 cm).
- **Known Counterexamples & Physical Limits:** Cannot cancel independent structural flanking bypass H_flank; spatial aliasing rises above f_alias = c/(2*d_act); aperture obstruction limits dense grids over transparent windows.