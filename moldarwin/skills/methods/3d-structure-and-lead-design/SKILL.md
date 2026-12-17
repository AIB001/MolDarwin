---
name: 3d-structure-and-lead-design
description: Ground 3D pocket mapping, scaffold hopping, multi-objective lead optimization, and fragment design in target biochemistry, exact receptor-frame geometry, and on-demand atomic tools.
---

# 3D Structure & Lead Design

Use on demand for 3D pocket pharmacophores, scaffold hopping, multi-objective lead optimization, or fragment linking/growing.

## 1. Combine Target Biochemistry with 3D Geometry

- Identify the protein family, conserved active-site/cofactor motifs, electrostatic complementarity, and key reference contacts (`md-complex interactions --engine auto`) alongside accessible pocket geometry (`md-pocket`, `md-fragment`).
- For 3D pocket pharmacophores, use `md-pocket cavity` as a steric-clearance, multi-chain conservation, and salt-bridge verifier (`salt_bridge_gate_summary` distinguishes uncompensated vs intramolecularly neutralized charges)—never a blind argmax. Anchor points on distinct, spatially separated (`>= 3.5 Å`) conserved binding sub-sites around the binding core rather than stacking redundant points on one ion/residue or drifting to distant surface grooves.

## 2. Atomic CLI Instruments Strictly on Demand

- **Pre-screen 3D candidates cheaply (`<= 30s`)**: Use `md-chem profile` for hard chemistry/alerts/MCS, `md-fragment screen` for constrained 3D fragment-anchored strain/clash/contact pre-screening, and `md-complex screen-hops` for rigid 3D pharmacophore alignment + local Jaccard pre-screening before spending GPU/assay calls.
- **Contact preservation**: Use `md-complex diff --engine auto` and judge by **Jaccard/Tanimoto** (`|Ref ∩ Cand| / |Ref ∪ Cand|`) across the ensemble; never early-stop when `EXTRA_CONTACTS_PENALTY` fires—prune `top_extra_contacts` and prefer conformationally constrained cores over floppy acyclic openings.
- **Fragment pose retention**: Use `md-complex pose-rmsd --pocket-pdb` in the receptor pocket Cα frame and keep `distinct_substructure_matches == 1` (avoid duplicating a small reference ring in a linker when a heteroaromatic ring removes match ambiguity).
- **Multi-objective optimization**: Separate buried potency anchors from solvent-exposed tunable vectors; check core-edit affinity early before spending remaining assay calls, and use `md-chem mmp` (2-/3-site Pareto combinations) + `md-chem scorecard` to identify additive multi-site combinations.
