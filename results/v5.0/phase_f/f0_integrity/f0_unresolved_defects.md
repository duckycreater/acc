# AAS-Bar V5.0 Phase F (F0) — Unresolved Defects & Open Boundaries Ledger

| ID | Scope | Current Status | Blocking Impact on Phase F | Owner / Target Milestone |
|---|---|---|---|---|
| `BUG-057` | Track A M6 `K_io=1` vs `K_io=4` confounding | Reproduced in F0 (`PASS` audit); full paired Track A MC decomposition pending | Requires paired `K_io={1,2,4,8,16}` evaluation in EXP-01 & F4 | Agent 4 (`EXP-01`), Agent 3 (`F4`) |
| `BUG-058` | Track A `PerturbedMonteCarloPlant` i.i.d. random spatial mixing | Reproduced in F0; frozen in historical Track A branch | Must be replaced by 3D ISM/Helmholtz `physical_mc_disturbance.py` in M1/EXP-01 | Agent 2 (`physics`), Agent 4 (`EXP-01`) |
| `BUG-059` | Track A M6.2 `A6` not evaluated on 108 MC rooms | Reproduced in F0 (`A6` 11 hist vs `A0` 108 MC); Track A remains `NO-GO` for M7 | Paired `A6` vs `A0` on matched 108 MC suite scheduled in EXP-01 | Agent 4 (`EXP-01`), Agent 3 (`paired_mc_controllers.py`) |
| `DEF-E5-IFACE` | Frozen `phase_e5_transmission_first.py:196,238` (`d_iface_clean`, `enforce_convergence=False`) | Logged in F0; frozen Phase E file untouched | Phase F physics/control (`F1-F4`) must include flanking/interior on interface & enforce `rel_res <= 1e-5` | Agent 2 (`F1-F3`), Agent 3 (`F4`) |
| `UNVERIFIED-PRO3` | `PRO3_ACTIVE_ONLY_BENCHMARK` | `NOT_VERIFIED` | No independent ON/OFF acoustic fixture dataset; North Star remains aspirational | Agent 4 (`M3` literature/protocol audit) |
| `UNVERIFIED-HW` | `HARDWARE_MCU_TIMING`, `DAEX32EP-4 Xmax`, `THERMAL_TRANSIENT_MODEL` | `NOT_VERIFIED` | Simulation & software discovery only; zero PCB/hardware readiness claim | All Agents (`M0-M3` policy) |
