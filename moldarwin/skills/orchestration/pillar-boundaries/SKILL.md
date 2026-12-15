---
name: pillar-boundaries
description: Capability map, epistemic boundaries, and bridge contracts across the MolOrigin, MolCat, and PRISM specialist pillars without prescribing a fixed workflow order.
---

# Pillar Boundaries

MolDarwin separates end-to-end discovery into three specialist pillars orchestrated by the Lead. Choose which pillars to call—and in what order—based on the scientific question, not a fixed pipeline.

## Specialist Capability Map

| Pillar (`subagent`) | Owns | Does NOT Own | Primary Handoff Output |
| --- | --- | --- | --- |
| **MolOrigin** (`sub-molorigin`) | Literature/DB dossiers, target-to-ligand evidence, aligned experimental mmCIF/PDB templates, analog/selectivity searches, shortlist make-vs-buy sourcing, AF3 input prep. | Library triage cascades, docking, de novo generation, MD/FEP, claiming DB hits are validated actives. | Reviewed target bundle, aligned structures, sourcing tables (`md-bridge origin-to-cat`). |
| **MolCat** (`sub-molcat`) | Intent-driven declarative screening cascades (`molcat init-cascade`: physchem, ring topology, QED/Ro5, structural alerts, ADMET, SA/SCScore/retrosynthesis), isolated GPU docking (Uni-Dock/KarmaDock/GNINA), diversity picking. | De novo molecule generation, GROMACS MD/FEP, fabricating 3D coordinates from 2D SMILES. | Content-addressed shortlist & validated 3D `md_system_input/v1` (`md-bridge cat-to-prism` or `cat-to-origin`). |
| **PRISM** (`sub-prism`) | Force-field system building (GAFF/GAFF2/OpenFF/CGenFF/OPLS-AA), protonation & metal prep, detached GPU MD/FEP/MM-PBSA/PMF/REST2, hydrogenated 3D generation. | Unchecked 2D ligand ingestion, blocking single LLM turns on multi-hour MD, literature curation. | Detached job telemetry, convergence/FEP summaries, `molecules_h/` (`md-bridge prism-to-cat`). |

## Cross-Pillar Bridge Contracts (`md-bridge`)

Always validate artifacts and commit bi-temporal provenance (`--ledger-dir`) when crossing pillar boundaries:

- `md-bridge origin-to-cat --ledger-dir L`: converts a MolOrigin bundle into a deterministic MolCat input manifest, commits `literature` evidence, and soft-retires obsolete structures.
- `md-bridge cat-to-prism --route-uncertainty --ledger-dir L`: hard fail-closed preflight rejecting flat 2D (`z`-spread `< 1e-4` Å) and zero-explicit-H SDFs while splitting candidates via 3-Zone statistical uncertainty (`accept_high_conf`, `escalate_high_fidelity`, `reject_cheap`).
- `md-bridge prism-to-cat --ledger-dir L`: accepts only hydrogenated `molecules_h/` outputs, commits provenance-checked `measured_here` MD/FEP physics, cascades premise/hypothesis invalidation on kinetic traps or unbinding, and emits Round-2 veto gates.
- `md-bridge cat-to-origin --ledger-dir L`: packages MolCat shortlists with SHA-256 digests for `molorigin source-sdf` make-vs-buy review.
- `md-bridge run-campaign`: executes a closed-loop multi-pillar DMTA cycle with independent `md-verifier` evidence verification.

## Epistemic Boundary Across Pillars

- **MolOrigin** rows enter `md-ledger` as `literature` evidence.
- **MolCat** docking/ADMET scores enter as `predicted_model` evidence.
- **PRISM** physics trajectories and FEP estimates enter as `measured_here` simulation evidence **only** alongside convergence diagnostics and version provenance.
