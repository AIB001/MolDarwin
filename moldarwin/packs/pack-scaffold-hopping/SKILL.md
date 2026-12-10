---
name: pack-scaffold-hopping
description: Co-evolved 3D scaffold hopping playbook with strict >0.75 Jaccard boundary enforcement, rigid CrippenO3A pre-screening, and extra-contact counterexample pruning.
---

# Domain Pack: `pack-scaffold-hopping` (`v2_strict_gt075`)

## 1. Exact Instrument Workflow
1. **Map reference contacts**: `md-complex interactions --complex complex.pdb --engine auto` to extract exact reference PLIP/3D contacts. `[id:wf_ref_ifp]`
2. **Pre-screen 30-100 compact hops locally (`<= 25s`)**: `md-complex screen-hops --complex complex.pdb --ref-ligand reference.sdf --smiles-file cands.smi --max-tanimoto 0.50 --max-mcs 0.65 --max-seconds 25` (plus `md-chem profile --smiles ... --reference reference.sdf`). `[id:wf_screen_hops]` `[wiki:pw_hop_rigid_o3a_cofold_regime]`
3. **Audit every 3D co-fold ensemble**: Run `md-complex diff --reference complex.pdb --candidate <pose_dir> --engine auto` and `md-complex counterexamples --reference complex.pdb --candidate <pose_dir>` to inspect `median_tanimoto`, `frac_models_gt_075`, `STRICT_GT_075_BOUNDARY`, `EXTRA_CONTACTS_PENALTY`, and steric clashes. `[id:wf_diff_audit]` `[wiki:pw_hop_jaccard_dilution_redline,pw_hop_strict_gt075_rational_boundary]`

## 2. Evolved Domain Principles (`v2_strict_gt075`)
- **Strict >0.75 boundary margin**: Exact `0.750` (e.g. `3/4` or `6/8` Jaccard) **FAILS** strict `> 0.75`! Never stop when `STRICT_GT_075_BOUNDARY` fires or `median_tanimoto <= 0.75`; always push for `>= 0.80` (`frac_models_gt_075 >= 0.70`) by recovering 1 lost anchor or trimming 1 extra contact. `[id:pr_strict_gt075] `(+3/-0)`` `[wiki:pw_hop_strict_gt075_rational_boundary]`
- **Compact rigid cores beat extra bulk**: Because `Jaccard = |Ref ∩ Cand| / |Ref ∪ Cand|`, keep heavy-atom count close to or leaner than the reference with rigid bioisosteric cores (low rotatable bonds) and trim groups creating `top_extra_contacts`. `[id:pr_compact_rigid] `(+5/-0)`` `[wiki:pw_hop_jaccard_dilution_redline]`
- **Adaptive fidelity**: On large proteins (`> 350` AA), screen early scaffolds at `num_samples=5`, then confirm the finalist (`> 0.78` Jaccard) at full `num_samples=10`. `[id:pr_adaptive_fidelity] `(+4/-0)``

## 3. Falsified Anti-Patterns (Pruned by Evo)
- **Do NOT** stop on `tanimoto == 0.750` or high recall when `STRICT_GT_075_BOUNDARY` / `EXTRA_CONTACTS_PENALTY` fires—exact rational `3/4` or `6/8` Jaccard (`0.7500`) deterministically fails strict `> 0.75` verification. `[id:ap_stop_at_075]` `[wiki:pw_hop_strict_gt075_rational_boundary]`

## 4. Falsifiable Domain Contracts
- `wf_screen_hops`: **When** Candidate scaffold hop pool is enumerated prior to 3D co-folding -> **Verify** All advanced candidates satisfy 2D Tanimoto/MCS novelty caps with clash_count == 0 and compact rotatable bond count `[wiki:pw_hop_rigid_o3a_cofold_regime]`
- `wf_diff_audit`: **When** 3D co-folding pose ensemble is generated for a candidate scaffold -> **Verify** clash_count == 0, EXTRA_CONTACTS_PENALTY is False, and ensemble median_tanimoto >= 0.80 `[wiki:pw_hop_jaccard_dilution_redline,pw_hop_strict_gt075_rational_boundary]`
- `pr_strict_gt075`: **When** Evaluating stopping criterion on co-folded interaction similarity -> **Verify** STRICT_GT_075_BOUNDARY is inactive and frac_models_gt_075 >= 0.70 `[wiki:pw_hop_strict_gt075_rational_boundary]`
