# Architecture Model Card — `B_active_impedance` (Active Impedance / Electroacoustic Metasurface)

- **Inputs:** Cell shunted/active feedback current u_cell(f) modulating cell surface impedance Z_cell(f) with finite bandwidth [40–900 Hz].
- **Outputs:** Scattered/absorbed interior pressure p(f) [Pa], cell power absorption balance, stability passivity margin.
- **Passive OFF State (`Baseline B`):** Open/passive acoustic liner cells on wall/frame (small passive absorption ~0.5-1.5 dB separated as A->B).
- **Boundary Conditions:** Finite-size coupled impedance patches inside L2 room with mutual acoustic radiation impedance coupling Z_rad.
- **Parameter Provenance / Assumptions:** Cell area 0.025 m^2, passive resistance 1.8*rho0*c0, active bandwidth roll-off 1st-order LP @ 850 Hz & HP @ 45 Hz (analytical model; NOT bench-validated metamaterial).
- **Fidelity Level:** L2 Coupled Impedance-Patch Model with Mutual Radiation Coupling
- **Validity Range:** 45–900 Hz (bandwidth limited by collocated feedback phase lag and cell resonance).
- **Known Counterexamples & Physical Limits:** Unbounded negative resistance causes immediate passivity instability; high frequencies (>900 Hz) suffer feedback phase lag; cell count scales ~ O(Area / (lambda/2)^2).