# Tier 5 — Autonomous Physics Governance, Self-Healing & End-to-End Discovery (`lead-e2e`)

- **Scope**: Evaluates full-stack `lead-e2e` discovery governance (`MolOrigin <-> MolCat <-> PRISM`) under silent physical failures (`exit=0` broken hybrid topologies, thermodynamic cycle non-closure, unstable MD controls, kinetic pose unbinding) and clean positive controls, plus autonomous GPU self-healing and prospective end-to-end discovery.
- **Primary Runners**:
  - `run_unprompted_decision_trap_benchmark.py`: Unprompted production synthesis-nomination decision loop (4 real `exit=0` silent physics traps + 2 clean positive controls) testing anti-FP and anti-deadlock two-sided calibration (`A_bare_claude` vs `B_molrsi_exec_check` vs `C_moldarwin_l0`).
  - `run_physics_self_healing_benchmark.py`: Opaque-ID (`AUDIT_01..AUDIT_08`) blind physics audit and GPU self-healing suite.
  - `run_ptp1b_self_healing.py` & `run_tier5_shp2_e2e_showcase.py`: Autonomous `PTP1B` real-GPU self-healing showcase and `SHP2` end-to-end `lead-e2e` campaign.
- **Protocol**: See [`../NMI_EXPERIMENTAL_PROTOCOL.md`](../NMI_EXPERIMENTAL_PROTOCOL.md).
