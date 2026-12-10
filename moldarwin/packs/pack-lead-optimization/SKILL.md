---
name: pack-lead-optimization
description: Multi-objective lead optimization playbook combining orthogonal edit-site analog funneling, factual margin scorecards, and 2-/3-site MMP Pareto combination.
---

# Domain Pack: `pack-lead-optimization` (`gen1`)

## 1. Exact Instrument Workflow
1. **Inspect anchors & local funnel**: Run `md-complex interactions --complex complex.pdb --engine auto` once to separate buried potency anchors from solvent-exposed tunable vectors; screen candidate analogs locally via `md-chem funnel --smiles '<PARENT>' --rules .md_harness/scorecard_rules.json --reference reference.sdf` (or `md-chem profile --smiles ... --reference reference.sdf`). `[id:wf_anchors_profile]` `[wiki:pw_lo_hold_constant_drift_redline,pw_lo_late_3d_anchor_disruption]`
2. **Track factual margins**: After every 3-4 assay probes, update `measured.json` and run `md-chem scorecard --rules .md_harness/scorecard_rules.json --candidates measured.json`. `[id:wf_scorecard]` `[wiki:pw_lo_hold_constant_drift_redline]`
3. **Combine orthogonal winners**: Run `md-chem mmp --rules .md_harness/scorecard_rules.json --candidates measured.json --reference reference.sdf --max-combo-size 3` to select Pareto-front 2-site or 3-site additive combinations with highest `lcb_worst_margin`. `[id:wf_mmp_pareto]` `[wiki:pw_lo_nonadditive_same_site_regime]`

## 2. Evolved Domain Principles (`gen1`)
- **Orthogonal round-1 probing (`<= 1/3` budget)**: Probe 3-4 chemically distinct, non-overlapping sites first to measure clean per-site deltas before combining. `[id:pr_orthogonal_r1] `(+9/-0)`` `[wiki:pw_lo_nonadditive_same_site_regime]`
- **Early sequential 3D verification**: Call 3D co-folding sequentially (never concurrently with ADMET calls) as soon as a candidate clears ADMET gates, and stop immediately once ALL gates pass cleanly. `[id:pr_early_seq_3d] `(+9/-0)`` `[wiki:pw_lo_late_3d_anchor_disruption]`

## 3. Falsified Anti-Patterns (Pruned by Evo)
- **Do NOT** exhaust ADMET budget on single-site guesses without running `md-chem mmp` or defer 3D binding checks until the last minute. `[id:ap_no_mmp_exhaustion]` `[wiki:pw_lo_nonadditive_same_site_regime,pw_lo_late_3d_anchor_disruption]`

## 4. Falsifiable Domain Contracts
- `wf_anchors_profile`: **When** Before spending any ADMET or 3D oracle call on proposed analogs -> **Verify** Every candidate clears local hard/similarity/alert gates and probes orthogonal reference edit sites `[wiki:pw_lo_hold_constant_drift_redline,pw_lo_late_3d_anchor_disruption]`
- `wf_scorecard`: **When** New assay measurements are recorded in measured.json -> **Verify** All hard, hold, and optimize normalized_margin values are audited with zero unverified assumptions `[wiki:pw_lo_hold_constant_drift_redline]`
- `wf_mmp_pareto`: **When** Round-1 single-site probes show complementary endpoint fixes across >= 2 sites -> **Verify** Combined hypothesis uses orthogonal_sites == True with predicted_additive_fail_count == 0 `[wiki:pw_lo_nonadditive_same_site_regime]`
