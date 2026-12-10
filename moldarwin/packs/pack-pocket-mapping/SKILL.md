---
name: pack-pocket-mapping
description: ACE atomic playbook for 3D pocket pharmacophore mapping anchored on verified salt-bridge gating and protein-family biochemistry.
---

# Domain Pack: `pack-pocket-mapping` (`gen0_stable`)

## 1. Exact Instrument Workflow
1. **Map cavity & electrostatics**: `md-pocket cavity --pdb receptor.pdb --center X,Y,Z --radius R` (inspect `hotspots_by_type`, `chain_consensus`, `metals_detected`, `inferred_unmodeled_metal_sites`, and `salt_bridge_gate_summary`). `[id:wf_cavity]` `[wiki:pw_pocket_electrostatic_neutralization_redline,pw_pocket_voxel_argmax_clustering_regime]`
2. **Anchor on target biochemistry**: Identify the protein family and catalytic/hinge/cofactor binding sub-sites directly from pocket-lining residues before picking coordinates. `[id:wf_biochem]`
3. **Verify final CSV by code**: Check distance to `pocket_center` (`< radius`), pairwise separations (`>= 3.5 A`), steric clearance (`>= 2.2 A` across homologous chains), exact row count, and valid type spelling. `[id:wf_verify_csv]` `[wiki:pw_pocket_interaction_distance_boundary]`

## 2. Evolved Domain Principles (`gen0_stable`)
- **Strict formal-charge gate**: Assign `Cation`/`Anion` only when `salt_bridge_gate_summary` confirms an exposed, cavity-facing, intramolecularly uncompensated `Asp/Glu` or `Arg/Lys`; treat neutralized catalytic pairs as neutral `Donor`/`Acceptor`. `[id:pr_salt_bridge_gate] `(+5/-0)`` `[wiki:pw_pocket_electrostatic_neutralization_redline]`
- **Conserved distinct sub-sites**: Place each anchor point in a separate functional sub-pocket (`>= 3.5 A` apart, `copy_fraction == 1.0` across homologous chains) around the binding core at ideal interaction geometry (H-bond `2.8-3.1 A`, pi-stack `3.6-4.0 A`, hydrophobic `3.6-4.2 A`). `[id:pr_subsite_diversity] `(+3/-0)`` `[wiki:pw_pocket_voxel_argmax_clustering_regime,pw_pocket_interaction_distance_boundary]`

## 3. Falsified Anti-Patterns (Pruned by Evo)
- **Do NOT** take raw top-3 global cavity argmax voxels or pipe output to `jq`—blind argmax stacks redundant points on one residue or drifts to peripheral grooves. `[id:ap_blind_argmax]` `[wiki:pw_pocket_voxel_argmax_clustering_regime]`

## 4. Falsifiable Domain Contracts
- `wf_cavity`: **When** Receptor PDB/mmCIF and pocket center/radius are specified -> **Verify** Connected cavity hotspots, metal sites, and salt_bridge_gate_summary are extracted before selecting anchors `[wiki:pw_pocket_electrostatic_neutralization_redline,pw_pocket_voxel_argmax_clustering_regime]`
- `wf_verify_csv`: **When** Candidate 3D pharmacophore rows are assembled for solution.csv -> **Verify** All points satisfy distance_to_center < radius, pairwise distance >= 3.5 A, and receptor clearance >= 2.2 A `[wiki:pw_pocket_interaction_distance_boundary]`
- `pr_salt_bridge_gate`: **When** Evaluating any Cation or Anion pharmacophore feature candidate -> **Verify** Nearest ionizable receptor residue is absent from neutralized_receptor_anions and neutralized_receptor_cations `[wiki:pw_pocket_electrostatic_neutralization_redline]`
