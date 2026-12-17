---
name: pack-lead-optimization
description: Optimize coupled ADMET and potency objectives under strict hold-constant and hard chemistry gates via orthogonal MMP Pareto combination.
---

# Domain Pack: `pack-lead-optimization` (`gen0`)

## 1. Exact Instrument Workflow
1. `md-chem profile --smiles '<CAND>' --reference reference.sdf` `[id:workflow_1]`
2. `md-chem scorecard --rules .md_harness/scorecard_rules.json --candidates measured.json` `[id:workflow_2]`
3. `md-chem mmp --rules .md_harness/scorecard_rules.json --candidates measured.json --reference reference.sdf --max-combo-size 3` `[id:workflow_3]`

## 2. Evolved Domain Principles (`gen0`)
- Verify every hard chemistry/similarity gate locally via md-chem profile (--reference reference.sdf) before spending any assay call. `[id:principle_1]`
- Track all measured candidates in a JSON ledger and run md-chem scorecard + md-chem mmp (--max-combo-size 3) after round-1 orthogonal probes. `[id:principle_2]`
- Verify 3D binding affinity/probability early once a candidate clears or nearly clears ADMET gates; never overlap blocking 3D folding with ADMET calls. `[id:principle_3]`

## 3. Falsified Anti-Patterns (Pruned by Evo)
