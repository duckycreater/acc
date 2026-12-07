# Phase D3 — Architecture Modeling Assumptions & Fairness Rules

- **Active-Only Separation (`B -> C`):** Every family declares its passive OFF baseline `B` separately from original room `A`. Passive insulation gains (`A -> B`) are NEVER credited as active ANC.
- **Coupled Hybrid Evaluation:** Multi-layer hybrids (`A+E`, `D+E`, `C+E`, `A+B`) solve the joint coupled matrix `[G_1, G_2]` at matched total channel budget; independent dBs are NEVER summed.
- **Fidelity Scope:** Analytical coupled L2 ISM + reduced-order L3 panel/cavity modal models (NOT commercial full-room 3D structural FEM).