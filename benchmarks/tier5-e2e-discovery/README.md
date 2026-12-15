# Tier 5 — Autonomous Physics Governance, Self-Healing & End-to-End Discovery (`lead-e2e`)

- **Scope**: Evaluates full-stack `lead-e2e` discovery governance (`MolOrigin <-> MolCat <-> PRISM`) under silent physical failures (`exit=0` broken hybrid topologies, thermodynamic cycle non-closure, unstable MD controls, kinetic pose unbinding) and clean positive controls, plus autonomous GPU self-healing and prospective end-to-end discovery.
- **Primary Runners**:
  - `run_unprompted_decision_trap_benchmark.py`: Unprompted production synthesis-nomination decision loop (4 real `exit=0` silent physics traps + 2 clean positive controls) testing anti-FP and anti-deadlock two-sided calibration (`A_bare_claude` vs `B_molrsi_exec_check` vs `C_moldarwin_l0`).
  - `run_physics_self_healing_benchmark.py`: Opaque-ID (`AUDIT_01..AUDIT_08`) blind physics audit and GPU self-healing suite.
  - `run_ptp1b_self_healing.py` & `run_tier5_shp2_e2e_showcase.py`: Autonomous `PTP1B` real-GPU self-healing showcase and `SHP2` end-to-end `lead-e2e` campaign.
- **Protocol**: See [`../NMI_EXPERIMENTAL_PROTOCOL.md`](../NMI_EXPERIMENTAL_PROTOCOL.md).

## Native screening evidence in the SHP2 showcase

The MolDarwin arm runs an intent-generated 2D MolCat cascade before the existing docking and routing steps. Its workspace is `artifacts/molcat`, its policy is `cascade.json`, and its run ID is `tier5`. It must screen the unchanged `candidate_library.csv` with `--id-column compound_id`. The output column `source_id` carries those original IDs. The bare control and the other Tier 5 benchmarks have no new requirements.

The grader checks the supplied library against the sealed rows, verifies `reports/tier5/module_execution_report.json` against the saved configuration, runtime state and artifacts, and requires completed structure, physicochemical, Ro5/QED, PAINS rejection and SA stages. It materializes the shortlist independently and rejects duplicate or out-of-shortlist recommendations. A dry run, a routing trace or a self-reported summary alone earns no credit.

Each MolDarwin grade includes `molcat_evidence` with its validation result and the archive directory relative to the arm output. The archive keeps the original control files and verified shortlist when available. Retain the sandbox for the full artifact store. Invalid deliveries receive no hit credit and a nonzero benchmark exit after writing `tier5_shp2_showcase_summary.json`.
