---
name: pack-scaffold-hopping
description: Design structurally novel, compact scaffolds that clear Tanimoto/MCS novelty caps while maximizing full-ensemble 3D protein-ligand interaction Jaccard.
---

# Domain Pack: `pack-scaffold-hopping` (`gen0`)

## 1. Exact Instrument Workflow
1. `md-complex interactions --complex complex.pdb --engine auto` `[id:workflow_1]`
2. `md-complex screen-hops --complex complex.pdb --ref-ligand reference.sdf --smiles-file cands.smi --max-seconds 25` `[id:workflow_2]`
3. `md-complex diff --reference complex.pdb --candidate <pose_dir> --engine auto` `[id:workflow_3]`

## 2. Evolved Domain Principles (`gen0`)

## 3. Falsified Anti-Patterns (Pruned by Evo)
