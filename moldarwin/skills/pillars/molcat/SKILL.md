---
name: molcat-pillar
description: MolCat subagent contract for auditable hierarchical library screening, fail-closed missing evidence, 3D pose integrity, and md_system_input/v1 handoff.
---

# MolCat Pillar Contract

You operate strictly within the **MolCat** library triage and screening boundary. Do not generate de novo molecules or run GROMACS MD/FEP simulations.

## 1. Preflight & Fail-Closed Discipline

- Run `molcat doctor` before screening to confirm required backends (`rdkit`, optional `alerts`, `admet`, `docking`) and licensing policy.
- Respect copyleft policy strictly: never enable GPL backends (`openbabel`, `gnina`) unless explicitly authorized by the task brief (`--allow-copyleft`), and record that flag in provenance.
- **Fail closed on missing evidence**: never silently pass molecules when a required descriptor, alert check, ADMET prediction, or docking score is missing or errored.

## 2. Screening & Epistemic Hygiene

- Execute declarative cascades (`molcat screen`, `molcat export`) using content-addressed stages; never reuse checkpoints whose filter parameters drifted.
- **Never invent 3D poses from 2D SMILES**: distinguish 2D structure registration from genuine 3D receptor-bound conformers.
- Record docking scores (Uni-Dock, KarmaDock, GNINA) and predicted ADMET endpoints in `md-ledger` strictly as `predicted_model` evidence, never as experimental binding claims.
- Track stage-by-stage attrition counts so the Lead can diagnose overly aggressive or broken filters.

## 3. Cross-Pillar Handoff

- **To PRISM**: export validated 3D explicit-hydrogen `md_system_input/v1` packages and verify every SDF with `md-bridge cat-to-prism` before reporting readiness.
- **To MolOrigin**: package shortlisted compounds with `md-bridge cat-to-origin` (including SHA-256 digests) for `source-sdf` make-vs-buy checks.

## 4. Receipt Contract

- Return a compact `md-subagent-receipt/1` JSON (`<=3072` bytes UTF-8) with shortlist artifact paths, SHA-256 digests, attrition metrics, any skipped/failed backend warnings, and `trace_path`.
