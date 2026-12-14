# Tier 2 — Multi-Engine Virtual Screening, Property-Shortcut Audit & Uncertainty Calibration

- **Scope**: Evaluates `MolOrigin -> md-bridge origin-to-cat -> MolCat` (batched UniDock 1.2.0 + GNINA 1.3.3 + PoseBusters + `challenge-consensus` property-shortcut auditing) on unbiased experimental HTS benchmarks (LIT-PCBA) for active enrichment, 3D pose physical validity, shortcut-bias mitigation, and uncertainty calibration.
- **Ablation Arms**: `B0` UniDock-Only -> `B1` GNINA-Only -> `B2` Naive Mean Consensus -> `B3` Full `MolOrigin + MolCat` (holo crystal selection, PoseBusters gate, conditional shortcut debiasing, and ensemble uncertainty).
- **Protocol**: See [`../NMI_EXPERIMENTAL_PROTOCOL.md`](../NMI_EXPERIMENTAL_PROTOCOL.md).
