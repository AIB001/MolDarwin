---
name: pack-fbdd
description: ACE atomic playbook for fragment linking/growing using constrained 3D pre-screening, unique substructure hygiene, and pocket-aligned RMSD verification.
---

# Domain Pack: `pack-fbdd` (`gen1`)

## 1. Exact Instrument Workflow
1. **Measure exit vectors & gaps**: `md-fragment geometry --fragments fragment_0.sdf [fragment_1.sdf] --pdb pocket.pdb` (plus `md-fragment check-incorporation --fragments ... --smiles-file cands.smi`). `[id:wf_geom_inc]` `[wiki:pw_fbdd_duplicate_substructure_regime]`
2. **Local constrained 3D pre-screen (`<= 25s`)**: Rank 30-150 linked/grown SMILES (pre-checked via `md-chem profile`) using `md-fragment screen --fragments fragment_0.sdf [fragment_1.sdf] --pdb pocket.pdb --smiles-file cands.smi --max-seconds 25`; advance only `passes_hard_gates == True`, `duplicate_match_risk == False`, `clash_count == 0`, low `strain_kcal_mol`. `[id:wf_screen_3d]` `[wiki:pw_fbdd_duplicate_substructure_regime,pw_fbdd_linker_strain_gap_boundary]`
3. **Pocket-aligned 3D pose & clash audit**: Run `md-complex pose-rmsd --pocket-pdb pocket.pdb --reference fragment_0.sdf [fragment_1.sdf] --candidate <pose_dir>` (and `md-complex counterexamples` on clashes) to verify C-alpha pocket-aligned fragment RMSD `< 2.0 A`. `[id:wf_pose_rmsd]` `[wiki:pw_fbdd_pocket_frame_superposition_redline,pw_fbdd_linker_strain_gap_boundary]`

## 2. Evolved Domain Principles (`gen1`)
- **Geometry-matched rigid linkers**: Match linker span tightly to `gap_distance_A` and exit-vector dihedral; never duplicate a reference fragment ring inside the linker (`distinct_substructure_matches == 1`). `[id:pr_rigid_unique_linker] `(+3/-0)`` `[wiki:pw_fbdd_duplicate_substructure_regime,pw_fbdd_linker_strain_gap_boundary]`
- **Wall-clock & fidelity discipline**: Keep local scripts `<= 60s`; on large proteins (`> 350` AA) screen initial linkers at `num_samples=4-5` and confirm the best `< 2.0 A` RMSD finalist at `num_samples=10`. `[id:pr_adaptive_boltz] `(+3/-0)``

## 3. Falsified Anti-Patterns (Pruned by Evo)
- **Do NOT** run unbounded conformer loops, blind `num_samples=10` on huge targets, or accept ligand-only RMSD without `--pocket-pdb`. `[id:ap_timeout_or_dup]` `[wiki:pw_fbdd_pocket_frame_superposition_redline]`

## 4. Falsifiable Domain Contracts
- `wf_geom_inc`: **When** Placed crystal fragment SDF(s) and pocket.pdb are loaded -> **Verify** gap_distance_A, exit vectors, and distinct_substructure_matches == 1 are verified `[wiki:pw_fbdd_duplicate_substructure_regime]`
- `wf_screen_3d`: **When** Candidate linked/grown SMILES list is prepared before 3D co-folding -> **Verify** Shortlisted molecules satisfy passes_hard_gates == True, duplicate_match_risk == False, and clash_count == 0 `[wiki:pw_fbdd_duplicate_substructure_regime,pw_fbdd_linker_strain_gap_boundary]`
- `wf_pose_rmsd`: **When** Co-folded 3D complex pose(s) are produced for a linked/grown candidate -> **Verify** Receptor pocket-aligned max_fragment_rmsd_A < 2.0 A with zero severe steric clashes (< 2.2 A) `[wiki:pw_fbdd_pocket_frame_superposition_redline,pw_fbdd_linker_strain_gap_boundary]`
