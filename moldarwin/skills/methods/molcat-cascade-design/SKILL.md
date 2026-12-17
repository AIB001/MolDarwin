---
name: molcat-cascade-design
description: Translate screening requirements into MolCat catalogue options, tier decisions, endpoint gates and a verified feedback-aware cascade.
---

# MolCat cascade design

Read `md-harness call molcat capabilities --json` first. Use `options` for catalogue choices, `plugins` for the settings supported by each versioned backend, and `counts` for their distinct totals. An option with `enable: null` has no registered adapter. Check local readiness separately with `md-harness call molcat doctor --json`, `md-harness call molcat assets list --json` and validation of the specific plan.

## Choose a plan

Start with `balanced`, `oral-admet`, `cns`, `affinity-first` or `synth-first`. Presets adjust settings and suggest modules. The generated plan depends on installed packages, assets and engines. For a required option use one `--enable ID` per request and inspect the resulting criterion and gate. For a 2D-only screen use `--no-docking`. For docking without independent redocking use `--no-redock`.

```bash
md-harness call molcat init-cascade --preset balanced --no-docking --output cascade.json --json
md-harness call molcat validate cascade.json --json
```

Use `--set TARGET.KEY=VALUE` for criterion settings, `--set TARGET.gate.KEY=VALUE` for a separate numeric gate, and `--set TIER.mode=all` when the task requires every arm of a tier to pass. Use the criterion IDs in `active_tiers` or the explicit option names supplied to `--enable`. Review `intent_enabled`, `intent_disabled`, `intent_omitted`, `unavailable_optional_backends` and all validation diagnostics before execution. Asset and engine readiness can still block a structurally valid cascade.

## Native option map

| Screening question | Option IDs for `--enable` | What to check |
| --- | --- | --- |
| Registration and structural integrity | `rdkit_hard_gate`, `chembl_structure_pipeline` | Terminal hard exclusions and separate ChEMBL quality decisions |
| Physical properties and ring topology | `rdkit_property_range`, `mordred_descriptor_window`, `rdkit_ring_topology` | Property windows, descriptor and ring limits |
| Drug-likeness | `rdkit_drug_likeness`, `medchem_rules` | The starter `druglike_ro5_qed` criterion has `minimum_qed`, Rule of Five violations and `failure_action` |
| Structural alerts | `rdkit_structural_alerts`, `medchem_common_alerts`, `rd_filters`, `lilly_medchem` | Check PAINS and individual alert actions. Eli Lilly uses the medchem rule files plus separate Lilly executables and records demerits and rejections |
| Synthetic accessibility | `rdkit_sa_score`, `scscore` | SA and SCScore use separate evidence. Their default two-arm tier accepts either passing result |
| Retrosynthesis | `aizynthfinder` | Explicit late route search requires its executable, configuration and stocks. Inspect the route result separately from SA and SCScore |
| Reference similarity | `rdkit_reference_similarity`, `fpsim2` | Reference input, similarity metric and actual filtering mode |
| ADMET rules | `medchem_admet_rules` | Separate rule tier and combination policy |
| ADMET predictions | `admet_ai_v2`, `openadmet`, `chemprop_checkpoint` | Inspect endpoint coverage, model identity, units, gate and tier mode |
| Project model | `custom_onnx_bundle` | Validated ONNX bundle, digest and compatible endpoint gate |
| Ligand preparation and docking | `rdkit_etkdgv3`, `unidock`, `karmadock` | Receptor, site, pose provenance, engine-specific score kind and direction |
| Pose and target checks | `unidock_redock`, `mmff94s_local`, `native_normalized_score`, `unidock_panel` | Independent redocking, strain, size normalization, specificity panel and evidence source |
| Rescoring and affinity | `gnina`, `boltz2_affinity` | GNINA requires copyleft opt-in. Boltz-2 requires the target sequence and model environment |
| MD handoff | `molcat_handoff`, `molcat_handoff_conformer` | Docked pose versus conformer provenance, explicit hydrogens, receptor and handoff gate |

Use `rascore` and `syba` for proxy scores only. RAscore needs explicit model trust and SYBA needs copyleft opt-in. Use `syntheseus` for a bounded search with local inventory, executable and model files. Its binary score reports whether a solution was found within the budget. For `custom_affinity_bundle`, pin the ONNX bundle digest and match the endpoint and threshold to the model. Check dependencies and run a plan before screening.

ADMET-AI declares 24 default outputs across absorption, distribution, metabolism, clearance and toxicity. The starter gate uses `herg_blocking` probability. OpenADMET uses `herg_pic50` with a different scale. When both starter arms are active the default `t6_admet` join accepts either passing result. A recorded endpoint only affects the decision if a gate consumes it. Check `default_endpoints` and `default_gate_endpoint` against the generated settings. A Chemprop checkpoint requires a compatible project bundle and its own gate. Use `molcat pins admet-ai --json` and `molcat model-bundle BUNDLE --json` for model identity checks.

## Reuse one campaign's feedback

Pass `--prism-feedback FILE` to `md-harness call molcat init-cascade`. Accepted inputs are a PRISM bridge report, a DMTA campaign report, a single-campaign Physics RSI report or standalone `dmta_feedback`. Use the campaign-specific output if an aggregate report contains a null feedback section.

Prefer the complete campaign report when available. It keeps later vetoes in force by restricting priority to survivors marked in `round2_retriage.priority_review_ids`. This review order alone does not run a new MolCat cascade. Retain the original MolCat shortlist with `parent_id` and `source_id` to trace both positive and excluded candidates back to MolOrigin.

- Check `prism_feedback.applied_overrides` and `unapplied_overrides`. An explicit `--set` wins. A pose-strain ceiling can affect the matching kcal/mol gate. Trajectory drift and occupancy stay with MD review.
- `excluded_parent_ids` uses exact registered identity at the hard gate. A conflicting exclusion blocks positive priority. Each ID in `positive_parent_ids` needs a matching positive `candidate_feedback` row with a sourced, finite observation. Survivor and FEP winner lists alone confer no priority.
- Priority breaks seeded ties among surviving parents within a scaffold and within the same selection round. Scores, gate decisions, `finalize.target_count` and `finalize.shortlist_select.max_per_scaffold` still apply. Use `--set 'finalize.shortlist_select.priority_parent_ids=[]'` to disable priority.
- Use `mmpbsa_scores` to reorder scored positions after stronger priorities and before the budget cut. For a common protocol, lower PB totals in kcal/mol rank first. Check the source hashes and number of unique observations. Inspect `mmpbsa_selection` for selected, unselected and unmatched parents. A missing score leaves that slot unchanged. To disable rescoring explicitly use `--set 'finalize.shortlist_select.mmpbsa_scores=[]'`.
- After screening, reconcile `parent_exclusions` and `priority_selection` in the module execution report. Report unmatched IDs and eligible parents left out by quotas. Check actual stage statuses and decision counts before claiming a module ran. Never loosen a failed threshold solely to fill a shortlist.
