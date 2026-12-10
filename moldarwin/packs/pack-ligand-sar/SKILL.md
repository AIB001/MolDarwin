---
name: pack-ligand-sar
description: GEPA Pareto-crossed 2D chemotype pharmacophore playbook combining specificity discipline with bounded bioisosteric recall breadth.
---

# Domain Pack: `pack-ligand-sar` (`v3_xover`)

## 1. Exact Instrument Workflow
1. **Cluster & contrast first**: `md-sar contrast --actives actives.smi --inactives inactives.smi` to inspect active chemotype series, shared vs discriminating motifs, and pharmacophore distance pairs. `[id:wf_contrast]`
2. **Establish OOF reference**: `md-sar benchmark --actives actives.smi --inactives inactives.smi` for true refitted LOSO CV reference metrics (avoid embedding raw reference-SMILES k-NN on panels `< 30` compounds). `[id:wf_benchmark]` `[wiki:pw_sar_knn_small_panel_regime]`
3. **Verify strictly before delivery**: `md-sar validate --solution solution.py --fn check_pharmacophore --actives actives.smi --inactives inactives.smi` (isolated execution + 4 bioisosteric perturbation probes + 65-drug decoy panel). `[id:wf_validate]` `[wiki:pw_sar_electronic_protonation_redline,pw_sar_decoy_pareto_band]`

## 2. Evolved Domain Principles (`v3_xover`)
- **Mechanistic chemotypes with bounded bioisosteric breadth**: Partition actives into 2-4 distinct conserved pharmacophore series (never memorize singletons). Keep electronic exclusions (`!$(N-a)`, `!$(N-C=[O,S,N])`) demanded by `inactives.smi`, while generalizing only non-discriminating local qualifiers (amine H-count `H0,H1,H2`, heteroaromatic `[a]`, `+/-1` bond linker span) and re-checking decoy FP after each relaxation. `[id:pr_chemotype_breadth] `(+5/-1)`` `[wiki:pw_sar_electronic_protonation_redline]`
- **Balanced Pareto operating point (SkillAdam damped midpoint)**: Target `active_recall >= 0.92`, `inactive_specificity >= 0.90`, `perturbation_recall >= 0.85` (zero `BRITTLE_RULE_WARNING`), and **65-drug `decoy_specificity` strictly inside `0.89-0.94`** (never drop below `0.88`, and never over-tighten to `0.98` while clipping perturbation recall). `[id:pr_damped_sweetspot] `(+4/-0)`` `[wiki:pw_sar_decoy_pareto_band]`
- **Defensive standalone normalization**: Strip salts (keep largest heavy-atom fragment), avoid protonation-fragile SMARTS, and return `False` cleanly on empty or malformed SMILES. `[id:pr_defensive_io] `(+6/-0)`` `[wiki:pw_sar_electronic_protonation_redline]`

## 3. Falsified Anti-Patterns (Pruned by Evo)
- **Do NOT** embed hardcoded training SMILES with fingerprint k-NN on small panels—`gen0` proved this collapses unseen specificity (`0.748`). `[id:ap_knn_collapse]` `[wiki:pw_sar_knn_small_panel_regime]`
- **Do NOT** swing to either extreme: locking `[N;H2]`/`r6` crushed recall (`gen1` `0.50-0.77`), while letting 65-drug decoy specificity slip to `0.85` dipped unseen specificity to `0.76-0.78` (`gen2`). `[id:ap_over_tight_or_loose]` `[wiki:pw_sar_decoy_pareto_band]`

## 4. Falsifiable Domain Contracts
- `wf_benchmark`: **When** Active training panel has N < 30 ligands across >= 2 Murcko scaffolds -> **Verify** Classifier encodes mechanistic SMARTS/descriptor rules with zero memorized training SMILES `[wiki:pw_sar_knn_small_panel_regime]`
- `wf_validate`: **When** Candidate solution.py classifier is drafted or updated -> **Verify** md-sar validate reports 0 edge-case crashes, active_recall >= 0.92, and decoy_specificity in [0.89, 0.94] `[wiki:pw_sar_electronic_protonation_redline,pw_sar_decoy_pareto_band]`
- `pr_damped_sweetspot`: **When** Tuning SMARTS specificity versus bioisosteric recall breadth -> **Verify** perturbation_recall >= 0.85 with zero BRITTLE_RULE_WARNING and decoy_specificity in [0.89, 0.94] `[wiki:pw_sar_decoy_pareto_band]`
