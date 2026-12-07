# Architecture Model Card — `C_structural_asac` (Active Structural Acoustic Control (ASAC — Modal Panel Actuators))

- **Inputs:** Force/inertial shaker drive vector u(f) [V -> N] coupled to panel modal force matrix B_act.
- **Outputs:** Panel modal velocity q_dot(f) [m/s], radiated interior pressure p(f) [Pa], and high-mode spillover ratio.
- **Passive OFF State (`Baseline B`):** Unactuated glazing panel with inertial exciters attached (passive added mass ~0.4 dB separated as A->B).
- **Boundary Conditions:** Simply-supported 2D rectangular elastic glass plate (M q_ddot + C q_dot + K q = F_d + B u) radiating into L2 interior room + flanking H_flank.
- **Parameter Provenance / Assumptions:** 6 mm glass plate (m_s=15 kg/m^2, D=1200 N*m, zeta=0.035), 25 structural modes (1..5 x 1..5), exciter gain 1.8 N/V (analytical reduced-order plate model; NOT 3D FEM).
- **Fidelity Level:** L2/L3 Reduced-Order Modal Plate Dynamics + Room Radiation Operator
- **Validity Range:** 30–600 Hz (strong modal radiation efficiency); above 600 Hz high modal overlap causes actuator spillover.
- **Known Counterexamples & Physical Limits:** Point force shakers excite high-order structural modes (control spillover >500 Hz); cannot cancel slit/gap airborne leakage or independent masonry flanking H_flank; optical visibility of shakers on glass.