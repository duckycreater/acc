# Architecture Model Card — `D_active_cavity` (Active Double-Leaf Cavity Partition (Cavity-Mode ANC))

- **Inputs:** Voltage drive u_cav(f) [V] to cavity-perimeter transducers exciting 3D cavity acoustic modes.
- **Outputs:** Inner-leaf transmitted interior pressure p(f) [Pa], active OFF/ON cavity TL delta, cavity resonance telemetry.
- **Passive OFF State (`Baseline B`):** Double-leaf partition (6 mm + 120 mm air gap + 4 mm inner leaf, ANC OFF). Substantial passive gain A->B is separated strictly from active B->C!
- **Boundary Conditions:** Coupled double-leaf mass-air-mass + lateral cavity modes radiating through inner leaf into L2 interior room + independent masonry flanking H_flank.
- **Parameter Provenance / Assumptions:** m1=15 kg/m^2, m2=10 kg/m^2, d_cav=0.12 m (f_mam ~ 76 Hz), cavity loss factor 0.04, Dayton ND91-4 cavity drivers (analytical coupled cavity model; NOT 3D vibro-acoustic FEM).
- **Fidelity Level:** L2/L3 Coupled Double-Leaf Cavity Mode + Interior Room ISM
- **Validity Range:** 30–1000 Hz (strong cavity-mode controllability around f_mam and first several lateral cavity modes; flanking H_flank caps total attenuation above ~30 dB).
- **Known Counterexamples & Physical Limits:** Requires 10–15 cm physical glazing cavity depth (retrofit architectural constraint); independent flanking H_flank limits cavity-only active gain whenever flanking dominates the inner leaf; high-frequency cavity modal density grows ~ f^2 above 800 Hz.