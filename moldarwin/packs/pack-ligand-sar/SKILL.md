---
name: pack-ligand-sar
description: Synthesize generalizable, recall-and-specificity-balanced 2D chemotype pharmacophore classifiers from small multi-scaffold active/inactive panels.
---

# Domain Pack: `pack-ligand-sar` (`gen0`)

## 1. Exact Instrument Workflow
1. `md-sar contrast --actives actives.smi --inactives inactives.smi` `[id:workflow_1]`
2. `md-sar benchmark --actives actives.smi --inactives inactives.smi` `[id:workflow_2]`
3. `md-sar validate --solution solution.py --fn check_pharmacophore --actives actives.smi --inactives inactives.smi` `[id:workflow_3]`

## 2. Evolved Domain Principles (`gen0`)
- Normalize inputs defensively inside standalone solution.py (strip salts, largest fragment, invalid SMILES -> False). `[id:principle_1]`

## 3. Falsified Anti-Patterns (Pruned by Evo)
