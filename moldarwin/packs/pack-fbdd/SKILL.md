---
name: pack-fbdd
description: Link or grow crystal-positioned fragments into strain-free, clash-free drug-like leads that preserve crystal fragment poses (<2.0 A pocket-aligned RMSD).
---

# Domain Pack: `pack-fbdd` (`gen0`)

## 1. Exact Instrument Workflow
1. `md-fragment geometry --fragments fragment_0.sdf [fragment_1.sdf] --pdb pocket.pdb` `[id:workflow_1]`
2. `md-fragment screen --fragments fragment_0.sdf [fragment_1.sdf] --pdb pocket.pdb --smiles-file cands.smi --max-seconds 25` `[id:workflow_2]`
3. `md-complex pose-rmsd --pocket-pdb pocket.pdb --reference fragment_0.sdf [fragment_1.sdf] --candidate <pose_dir>` `[id:workflow_3]`

## 2. Evolved Domain Principles (`gen0`)
- Maintain exact fragment incorporation with distinct_substructure_matches == 1 (never duplicate a fragment ring inside the linker). `[id:principle_1]`
- Measure 3D pose retention strictly in the receptor pocket C-alpha alignment frame via md-complex pose-rmsd --pocket-pdb. `[id:principle_2]`

## 3. Falsified Anti-Patterns (Pruned by Evo)
