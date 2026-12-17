---
name: pillar-boundaries
description: Capability map, epistemic boundaries, and bridge contracts across the MolOrigin, MolCat, and PRISM specialist pillars without prescribing a fixed workflow order.
---

# Pillar Boundaries

The Lead chooses specialists based on the scientific question and available evidence. Run `md-harness capabilities --json` to see the registered roles, mounted skills, commands and live inventories. Use `--role molorigin`, `--role molcat` or `--role prism` to query one. An unavailable command requires an environment check. A successful inventory still requires method-specific checks for local executables, assets, licenses and hardware.

## Specialist Capability Map

| Pillar (`subagent`) | Owns | Does NOT Own | Primary Handoff Output |
| --- | --- | --- | --- |
| **MolOrigin** (`sub-molorigin`) | Literature/DB dossiers, target-to-ligand evidence, aligned experimental mmCIF/PDB templates, analog/selectivity searches, shortlist sourcing, AF3 input prep and independent feedback review. | Library triage cascades, docking, de novo generation, MD/FEP, claiming DB hits are validated actives. | Reviewed target bundle, aligned structures, sourcing tables (`md-bridge origin-to-cat`). |
| **MolCat** (`sub-molcat`) | Intent-driven declarative screening cascades (`md-harness call molcat init-cascade`: physchem, ring topology, QED/Ro5, structural alerts, ADMET, SA/SCScore/retrosynthesis), isolated GPU docking (Uni-Dock/KarmaDock/GNINA), diversity picking and feedback-aware repeat screens. | De novo molecule generation, GROMACS MD/FEP, fabricating 3D coordinates from 2D SMILES. | Content-addressed shortlist & validated 3D `md_system_input/v1` (`md-bridge cat-to-prism` or `cat-to-origin`). |
| **PRISM** (`sub-prism`) | Use `md-harness call prism capabilities` to inspect system builds, MD, FEP (standard or repex), MM/PBSA, PMF, REST2 and hydrogenated 3D generation. Native `prism` also handles membrane systems and PTMs. OpenMM/PLUMED use the Python API. | Unchecked 2D input, treating job launch or setup as a completed simulation, literature curation. | Job receipts, method-specific readouts with diagnostics, and hydrogenated `molecules_h/` outputs via `md-bridge prism-to-cat`. |

## Cross-Pillar Bridge Contracts (`md-bridge`)

Always validate artifacts and commit bi-temporal provenance (`--ledger-dir`) when crossing pillar boundaries:

- `md-bridge origin-to-cat --ledger-dir L`: converts a MolOrigin bundle into a deterministic MolCat input manifest, commits `literature` evidence, and soft-retires obsolete structures.
- `md-bridge cat-to-prism --route-uncertainty --ledger-dir L`: hard fail-closed preflight rejecting flat 2D (`z`-spread `< 1e-4` Å) and zero-explicit-H SDFs while splitting candidates via 3-Zone statistical uncertainty (`accept_high_conf`, `escalate_high_fidelity`, `reject_cheap`).
- Use `md-bridge prism-to-cat --summary prism_summary.json --output feedback.json --ledger-dir L` to preserve qualified MD/FEP evidence and diagnostics. Keep MM/PBSA scores, PMF profiles and REST2 sampling diagnostics distinct from binding verdicts. Return `feedback.json` to the Lead for review and dispatch. For generation runs, accept only hydrogenated `molecules_h/` outputs.
- `md-bridge cat-to-origin --ledger-dir L`: packages verified MolCat shortlists with SHA-256 digests. Supply `--sourcing-out-dir DIR` and use the returned `managed_command` for an authorized SDF sourcing request.
- `md-bridge run-campaign`: rechecks supplied candidates against the current feedback and verifies the deliverable. Check `round2_retriage` before reporting results. A fresh MolCat execution needs its own run and module report.

## Epistemic Boundary Across Pillars

- **MolOrigin** rows enter `md-ledger` as `literature` evidence.
- **MolCat** docking/ADMET scores enter as `predicted_model` evidence.
- **PRISM** physics trajectories and FEP estimates enter as `measured_here` simulation evidence **only** alongside convergence diagnostics and version provenance.

## Choose a PRISM task

Ask the PRISM specialist to inspect `md-harness call prism capabilities --task TASK --json`. State the question, expected evidence and budget. Check equilibration in the selected driver. Request short MD (`pose-check`) first if stability is uncertain. Avoid duplicating relaxation already performed by a method.

- For a medium-cost pass after docking, use MM/PBSA. Choose `endpoint-score` for one equilibrated frame or `ensemble-score` for a short trajectory. Require comparable protocols. Use the resulting shortlist order to allocate more expensive follow-up work.
- Use `relative-affinity` for a mapped FEP pair. Preserve the reference and edge direction. Use `lambda-exchange` when exchange between compatible lambda windows is required.
- When relative FEP mapping is in doubt, ask PRISM for `affinity-alternative` with the actual mapping, path, reference and sampling conditions. A reliable mapping favors FEP. If mapping is unreliable, matched paths and comparable reference states allow PMF. Pause for review when these conditions are unresolved.
- Use `path-profile` for a PMF along a justified coordinate. Review window coverage and overlap. Use `enhanced-sampling` for REST2 conformational exploration and inspect replica mixing.
- A stable pose supports pose retention only. Endpoint scores, relative energy estimates, profiles and sampling diagnostics answer different questions. Preserve the method and its limits.
