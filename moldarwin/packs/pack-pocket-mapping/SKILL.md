---
name: pack-pocket-mapping
description: Identify conserved, biochemically complementary 3D pharmacophore anchor points inside receptor binding pockets.
---

# Domain Pack: `pack-pocket-mapping` (`gen0`)

## 1. Exact Instrument Workflow
1. `md-pocket cavity --pdb receptor.pdb --center X,Y,Z --radius R` `[id:workflow_1]`
2. `Verify pairwise separations >= 3.5 A and steric clearance >= 2.2 A across chains by Python` `[id:workflow_2]`
3. `Check salt_bridge_gate_summary before assigning any formal Cation or Anion feature` `[id:workflow_3]`

## 2. Evolved Domain Principles (`gen0`)
- Combine target family catalytic/hinge/cofactor biochemistry with md-pocket cavity steric clearance and multi-chain conservation. `[id:principle_1]`
- Assign formal Cation/Anion only when salt_bridge_gate_summary confirms an uncompensated, cavity-facing Asp/Glu or Arg/Lys sidechain. `[id:principle_2]`

## 3. Falsified Anti-Patterns (Pruned by Evo)
