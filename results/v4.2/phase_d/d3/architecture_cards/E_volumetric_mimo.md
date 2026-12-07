# Architecture Model Card — `E_volumetric_mimo` (Volumetric Interior MIMO Array (Distributed Room-Mode Control))

- **Inputs:** Voltage vector u_vol(f) [V] driving B_E distributed interior speakers along walls/ceiling.
- **Outputs:** Global living-zone sound pressure p(f) [Pa], spatial coverage, effort, hotspot & flanking control.
- **Passive OFF State (`Baseline B`):** Unmodified room (Baseline A == Baseline B: 0 dB passive upgrade claimed).
- **Boundary Conditions:** L2 interior ShoeBox ISM Green function driven by distributed wall/ceiling loudspeakers; cancels both aperture transmission AND independent flanking H_flank.
- **Parameter Provenance / Assumptions:** Dayton ND91-4 SI driver twin (Vb=1.10 L); distributed non-overlapping perimeter + ceiling grid.
- **Fidelity Level:** L2 Interior Room ISM + SI Actuator Twin
- **Validity Range:** 20–500 Hz strong whole-room modal controllability; above 500 Hz wavelength shrinks (< 0.68 m) requiring very high channel density to avoid spatial aliasing.
- **Known Counterexamples & Physical Limits:** Requires interior wall/ceiling mounting footprint; above Schroeder/mid frequencies (>500 Hz) global cancellation degrades rapidly unless actuators sit within lambda/2 of the source or listener.