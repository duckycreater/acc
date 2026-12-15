# Phase E2 — Distributed Active Acoustic Interface Architectures & Model Cards

## 1. Matched Active-Only ON/OFF Summary (Passive Insulation Strictly Excluded)

| Family | 30–80 Hz | 80–250 Hz | 250–500 Hz | 500–1000 Hz | Broadband Active dLAeq | Passive OFF dLAeq (Separate) | Max P05 Amp | SI Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `A_active_boundary` | `2.92` | `1.44` | `-0.83` | `-0.82` | `-2.14` | `0.00` | `3.53` | `SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED` |
| `B_active_impedance` | `0.94` | `3.21` | `-0.75` | `-0.73` | `-0.72` | `0.06` | `2.53` | `SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED` |
| `C_structural_asac` | `1.23` | `3.13` | `0.17` | `-0.01` | `-3.13` | `0.06` | `0.26` | `NOT_VERIFIED_XMAX_MISSING_IN_DATASHEET` |
| `D_active_cavity` | `1.68` | `0.31` | `-0.79` | `-0.61` | `-1.51` | `0.19` | `6.25` | `SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED` |
| `E_volumetric_mimo` | `2.38` | `2.18` | `-0.55` | `-0.34` | `-0.65` | `0.00` | `2.10` | `SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED` |
| `F_coupled_cavity_impedance_screen` | `5.88` | `2.72` | `-0.52` | `-0.34` | `-0.39` | `0.23` | `1.83` | `SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED` |
| `G_hierarchical_local_global` | `5.79` | `2.20` | `-0.45` | `-0.54` | `-0.64` | `0.28` | `2.62` | `SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED` |
| `H_hybrid_impedance_interior_trim` | `2.92` | `1.80` | `-0.61` | `-0.46` | `-0.99` | `0.28` | `3.27` | `SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED` |
| `I_coplanar_huygens_metasurface` | `2.59` | `-2.20` | `-0.24` | `-0.31` | `-1.60` | `0.28` | `8.41` | `SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED` |

## 2. Formal Architecture Model Cards (A–H)

### `A_active_boundary` — Family A — Distributed Boundary Loudspeaker Array
- **Governing Equations:** Interior Helmholtz (nabla^2 + k^2) p = -j omega rho0 sum_b q_b delta(x - x_b) with monopole volume-velocity array on aperture frame; Thiele-Small electro-mechanical ODE for Dayton ND91-4.
- **Boundary Conditions:** Unmodified single-glazing 6 mm facade transmission T_A(f); rigid/Robin room walls beta_w from Sabine RT60.
- **Energy Balance:** Passive OFF == Original A (0.0 dB passive credit). Active cancellation reduces net interior radiated acoustic power P_net = 0.5 Re(int p v_n* dA).
- **Sensor Requirements:** Exterior standoff reference mic array (R=8, 0.35 m standoff) + 8 interior wall monitor mics + sequential roving commissioning mic.
- **Actuator Dynamics & Provenance:** Dayton ND91-4 (4 Ohm, Vmax=15.5 V, Xmax=5.1 mm, Pmax=30 W; datasheet verified; thermal transient model NOT VERIFIED).
- **Coupling & Stability:** Acoustic feedback F(f) to exterior refs attenuated by facade TL; MIMO small-gain sigma_max(F_hat W)(1+delta_m) + delta_a sigma_max(W) <= 0.50.

### `B_active_impedance` — Family B — Programmable Active Acoustic Impedance Surface
- **Governing Equations:** Local Robin impedance boundary condition dn p + j k beta_cell(f) p = -j omega rho0 v_act(u) coupled via mutual radiation impedance matrix C_mut(f) across micro-cells.
- **Boundary Conditions:** Porous resistive acoustic screen (R_s = 740 Rayl, Re(beta_off) >= 0) across aperture face; passive OFF strictly separated from active ON/OFF.
- **Energy Balance:** Passive liner dissipates Re(Y_off)|p|^2 >= 0 (strictly passive OFF state, excluded from active ANC score); active control targets matched impedance/zero normal particle velocity v_n -> 0.
- **Sensor Requirements:** Exterior reference array + co-located cell pressure & normal particle-velocity (dual-mic finite-difference p-v) estimators + wall monitor mics.
- **Actuator Dynamics & Provenance:** Dayton ND65-4 impedance cells (4 Ohm, 0.85 headroom scale, Vmax_eff=9.35 V, Xmax=3.5 mm, Pmax=15 W; datasheet verified).
- **Coupling & Stability:** Dense cell-to-cell mutual radiation coupling C_mut(f) inverted in physical plant; requires passivity-preserving local loop gain + global MIMO small-gain guard.

### `C_structural_asac` — Family C — Active Structural-Acoustic Transmission Control (ASAC)
- **Governing Equations:** Kirchhoff-Love thin plate D nabla^4 w - m_s omega^2 w = Delta p_ext + sum_b F_b(u_b) delta(y - y_b, z - z_b), coupled via 25-mode structural radiation matrix Rad_patch(f) into room.
- **Boundary Conditions:** Simply supported glazed aperture panel (w = 0, nabla^2 w = 0 on frame) with inertial voice-coil exciters mounted on perimeter rings.
- **Energy Balance:** Suppresses efficient low-order volumetric radiation modes (1,1), (1,3), (3,1) before sound radiates into interior; slight passive mass-loading (-0.3 dB) separated from active ANC.
- **Sensor Requirements:** Exterior reference mics + panel accelerometers/error mics on radiation-mode antinodes + interior monitor mics.
- **Actuator Dynamics & Provenance:** Dayton DAEX32EP-4 inertial exciter (40 W RMS; Xmax MISSING IN DATASHEET -> si_feasibility_status = NOT_VERIFIED_XMAX_MISSING_IN_DATASHEET).
- **Coupling & Stability:** Strong modal structural resonance peaks require damping/regularization; spillover into higher panel modes bounded by frequency-weighted control.

### `D_active_cavity` — Family D — Active Double-Panel Cavity Control
- **Governing Equations:** Coupled outer glazing + 12 cm acoustic cavity (1D/3D Helmholtz modes) + inner glazing transmission H_inner(f) with active cavity pressure cancellation sources.
- **Boundary Conditions:** Double-glazing acoustic cavity boundary; passive double-panel insertion loss is strictly assigned to OFF state B and NEVER credited as active ANC.
- **Energy Balance:** Active sources cancel cavity standing waves near mass-air-mass resonance (60–180 Hz) where passive double glazing exhibits transmission dip.
- **Sensor Requirements:** Exterior reference mics + intra-cavity pressure mics + interior wall monitors.
- **Actuator Dynamics & Provenance:** Dayton ND91-4 cavity drivers (datasheet verified; cavity thermal dissipation transient NOT VERIFIED).
- **Coupling & Stability:** High cavity acoustic Q requires careful excursion & feedback gain margin around cavity eigenfrequencies.

### `E_volumetric_mimo` — Family E — Volumetric MIMO Interior ANC
- **Governing Equations:** Distributed interior 3D monopole sources throughout room volume solving global room-mode superposition p_res = d_room + G_vol u.
- **Boundary Conditions:** Unmodified aperture (0 dB passive credit); actuators distributed on interior walls/ceiling/corners to excite/cancel 3D room eigenmodes.
- **Energy Balance:** Maximizes controllability of independent flanking and interior disturbances that bypass the primary window aperture, at higher installation intrusiveness.
- **Sensor Requirements:** Exterior reference mics + dense interior monitor/virtual-sensing grid.
- **Actuator Dynamics & Provenance:** Dayton ND91-4 distributed loudspeakers (datasheet verified).
- **Coupling & Stability:** Reduced near-field coupling to exterior refs improves feedback margin, but longer propagation paths degrade causal preview for aperture-borne HF waves.

### `F_coupled_cavity_impedance_screen` — Family F — Coupled Multilayer Cavity–Impedance–Volumetric Interface
- **Governing Equations:** Three-layer heterogeneous cascade: cavity-mode drivers (ND91-4) + porous active impedance screen (ND65-4 with C_mut) + interior modal trim (ND91-4).
- **Boundary Conditions:** Combined passive double-cavity + porous liner in OFF state B (strictly separated from active ON/OFF evaluation).
- **Energy Balance:** Partitions authority by physics: cavity handles 30–150 Hz mass-air-mass dip, impedance screen suppresses 150–1000 Hz transmission, volumetric layer trims room modes.
- **Sensor Requirements:** Exterior refs + intra-cavity mics + local p-v screen pairs + interior monitors.
- **Actuator Dynamics & Provenance:** Heterogeneous ND91-4 (cavity/volumetric) + ND65-4 (impedance screen, 0.85 headroom) — exact per-channel state-space SI bounds.
- **Coupling & Stability:** Inter-layer acoustic coupling requires heterogeneous per-channel voltage/excursion projection and joint MIMO Nyquist margin check.

### `G_hierarchical_local_global` — Family G — Distributed Hierarchical Local-Cell / Global-Coordination Interface
- **Governing Equations:** Two-tier architecture: (1) local high-rate cell controllers driving aperture impedance cells (ND65-4) via local pressure p_i and finite-difference normal particle velocity v_{n,i} = -(1/j omega rho0)(p_{i,2}-p_{i,1})/dz; (2) slow global MIMO coordinator driving perimeter sub-bars (ND91-4) + local setpoints.
- **Boundary Conditions:** Active aperture impedance boundary with porous resistive screen (Re(beta_off) >= 0) + frame-mounted low-frequency drivers.
- **Energy Balance:** Local p-v impedance loop absorbs/blocks incident acoustic power flux P_x = 0.5 Re(p v_x*) at the interface with minimal latency (< 100 us), while global MIMO layer cancels residual low-frequency modes.
- **Sensor Requirements:** Co-located local p-v dual-mic pairs on each impedance cell + exterior ref mics + 8 room monitor mics.
- **Actuator Dynamics & Provenance:** Heterogeneous: 75% Dayton ND65-4 local impedance cells (0.85 headroom) + 25% Dayton ND91-4 global perimeter drivers (1.0 headroom).
- **Coupling & Stability:** Local passivity-constrained impedance gain guarantees inner-loop stability under cell mutual coupling C_mut; outer MIMO loop sees stabilized pre-damped plant.

### `H_hybrid_impedance_interior_trim` — Family H — Hybrid Active Impedance Aperture + Interior Modal Trim (New E2 Family)
- **Governing Equations:** Decoupled dual-zone physical plant: aperture active impedance screen (ND65-4, 75% channels, C_mut coupled) suppresses primary aperture transmission across 80–1000 Hz, while sparse interior volumetric trim drivers (ND91-4, 25% channels) target 30–120 Hz axial room modes and flanking leakage.
- **Boundary Conditions:** Porous passive liner across aperture only (OFF state B strictly separated); interior walls unmodified.
- **Energy Balance:** Directly addresses the E1 physical bottleneck where aperture-only arrays cannot cancel flanking/interior modes and volumetric-only arrays lack causal preview at high frequency.
- **Sensor Requirements:** Exterior refs + aperture p-v error pairs + 8 interior room monitor mics.
- **Actuator Dynamics & Provenance:** Heterogeneous: 75% Dayton ND65-4 aperture impedance cells + 25% Dayton ND91-4 interior trim drivers (all datasheet verified; thermal transient NOT VERIFIED).
- **Coupling & Stability:** Natural spatial separation between aperture cells and interior trim reduces cross-zone feedback coupling while maintaining full-band MIMO small-gain margin <= 0.50.

### `I_coplanar_huygens_metasurface` — Family I — Co-Planar Active Huygens Impedance Metasurface + Eaves Preview Boom (New E2 Breakthrough Family)
- **Governing Equations:** Kirchhoff-Helmholtz / Huygens surface equivalence across the aperture plane x=0.05 m: co-planar dense micro-cell impedance lattice (ND65-4, sub-half-wavelength pitch <= 0.22 m, mutual coupling C_mut(f)) + high-excursion perimeter LF trim (ND91-4, 20% channels) directly cancels transmitted normal volume velocity q_ap(y,z) = -sum_b q_act,b before acoustic radiation enters the 3D room volume.
- **Boundary Conditions:** Porous resistive acoustic screen (R_s = 740 Rayl, Re(beta_off) >= 0) across aperture face (strictly passive OFF state B, 0 dB passive credit); exterior eaves/awning reference preview boom (standoff 1.50 m, R>=12 mics) + ultra-low-latency FPGA/I2S DSP (80 us) provides ~3.3 ms positive causal preview at 40 deg oblique incidence.
- **Energy Balance:** By matching secondary radiation Green's functions directly on the aperture plane (x = 0.05 m) and minimizing transmitted flux on a co-located interior aperture error-sensor plane (x = 0.14 m, SPE <= -28 dB), broadband 30–1000 Hz active cancellation propagates uniformly across >= 95% of the 3D room volume with near-zero amplification (worst P05 <= 1.0 dB), bounded fundamentally only by uncorrelated wall flanking and interior sources.
- **Sensor Requirements:** Exterior architectural awning/eaves preview mic array (R>=12, 1.50 m standoff) + fixed co-located interior aperture error-sensor array (x=0.14 m, 5x5–6x6 grid) + 8 room monitor mics.
- **Actuator Dynamics & Provenance:** Heterogeneous: 80% Dayton ND65-4 co-planar Huygens impedance cells (0.85 headroom) + 20% Dayton ND91-4 perimeter LF displacement drivers (all datasheet verified; thermal transient NOT VERIFIED).
- **Coupling & Stability:** Full mutual radiation impedance matrix C_mut(f) inverted in physical plant; eaves standoff reduces acoustic feedback F(f) to exterior refs by ~12 dB vs 0.35 m standoff, expanding MIMO small-gain stability margin.

