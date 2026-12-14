# Tier 3 — Multi-Fidelity Active DMTA & Real Physics MD/FEP Grounding

- **Scope**: Evaluates `cat-to-prism` conformal 3-Zone uncertainty routing, `PRISM` explicit-solvent MD and closed-cycle 21-window RBFE FEP (`GROMACS 2026.1 CUDA` + `prism/physics_readout.py`), and intra-campaign `prism-to-cat` falsification & premise retirement cascades across 12 experimental crystal + ΔG congeneric families (6 Group A evolution families + 6 strictly sealed Blind Group B families) on 8x RTX PRO 6000 Blackwell GPUs.
- **Primary Runners**:
  - `run_tier3_docked_feedback.py`: Blind docked-pose active DMTA with real PAINS-free cross-family drug-like decoys, aqueous-dielectric MMFF94s conformational strain, and Round-2 intra-campaign `PRISM -> MolCat` feedback & alternate-pose rescue (`C0 / C1 / C2 / C3` Pareto accounting).
  - `run_tier3_rbfe_fep.py`: 21-window coupled soft-core closed-cycle RBFE FEP (`MBAR_alchemlyb`) with Boresch-Karplus topology L0 audit, phase-space overlap, forward/backward hysteresis, and exact thermodynamic cycle closure.
  - `run_tier3_active_dmta.py` / `run_tier0_tyk2_smoke.py`: Tier-0 preflight and baseline active DMTA runner.
- **Protocol**: See [`../NMI_EXPERIMENTAL_PROTOCOL.md`](../NMI_EXPERIMENTAL_PROTOCOL.md).
