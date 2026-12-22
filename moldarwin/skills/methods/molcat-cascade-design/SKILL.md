---
name: molcat-cascade-design
description: Design MolCat cascades, recover whole-pool score inputs and terminal exits from verified stage artifacts, and apply feedback on repeat screens.
---

# MolCat cascade design

Read `molcat capabilities --json` first. Use `options` for catalogue choices, `plugins` for the settings supported by each versioned backend, and `counts` for their distinct totals. An option with `enable: null` has no registered adapter. Check local readiness separately with `molcat doctor --json`, `molcat assets list --json` and validation of the specific plan.

## Choose a plan

Start with `balanced`, `oral-admet`, `cns`, `affinity-first` or `synth-first`. Presets adjust settings and suggest modules. The generated plan depends on installed packages, assets and engines. For a required option use one `--enable ID` per request and inspect the resulting criterion and gate. For a 2D-only screen use `--no-docking`. For docking without independent redocking use `--no-redock`.

This 2D example provides filters, not docking scores:

```bash
molcat init-cascade --preset balanced --no-docking --output cascade.json --json
molcat validate cascade.json --json
```

Use `--set TARGET.KEY=VALUE` for criterion settings, `--set TARGET.gate.KEY=VALUE` for a separate numeric gate, and `--set TIER.mode=all` when the task requires every arm of a tier to pass. Use the criterion IDs in `active_tiers` or the explicit option names supplied to `--enable`. Review `intent_enabled`, `intent_disabled`, `intent_omitted`, `unavailable_optional_backends` and all validation diagnostics before execution. Asset and engine readiness can still block a structurally valid cascade.

## Whole-pool plan

Lock the gates, engines, pose rule, score units, missing-data policy and any blind PRISM checks before screening. Set `N` to the actual number of input parents in this run. Apply the locked global percentile only at freeze, after merging shards. For the starter scaffold selector make both `finalize.target_count` and `finalize.shortlist_select.max_per_scaffold` nonbinding. Example when Uni-Dock is required and available:

```bash
molcat init-cascade --preset balanced --enable unidock --target-count "$N" \
  --set "finalize.shortlist_select.max_per_scaffold=$N" --output blind.json --json
molcat validate blind.json --json
```

Check each backend's `max_molecules` where applicable. Use disjoint shards under the same protocol to respect backend limits and the 1,000,000 scaffold cap limit. Never take a top list per shard, engine or scaffold.

Verify the effective selector settings and `selection_decision/v1`: require `selected=true` for every parent entering `shortlist_select`. A budget or scaffold omission is **not** a chemical rejection. If a cap binds, recover **all** eligible IDs and evidence before selection from the stage artifacts; block if unavailable. Do not use the selector's `global_rank` as the screen rank.

## Read the run

Use `molcat trace` and its `index.csv` to locate stage survivor CSVs and available evidence columns. `molcat decisions` counts findings and samples IDs, not one outcome per parent. For complete evidence read the committed Parquet ports, including side outputs, in the installed MolCat environment. Match the run and revision to `module_execution_report.json` first.

```python
from molcat.artifacts import LocalArtifactStore
from molcat.io.parquet import iter_parquet_batches
from molcat.runtime.runner import read_run_state

def evidence(workspace, run_id, contracts):
    store = LocalArtifactStore(workspace, create=False)
    for stage in read_run_state(workspace, run_id).stages:
        if stage.output_ref is None:
            continue
        manifest = store.verify(stage.output_ref.artifact_id)
        for port in manifest.outputs:
            if port.contract_id not in contracts:
                continue
            ref = manifest.dataset_ref(port.port)
            root = store.resolve_dataset(ref)
            for path in ref.file_paths:
                for batch in iter_parquet_batches(root / path, batch_size=4096):
                    yield stage.stage_id, stage.plugin_key, ref.contract_id, batch
```

Pass a set of contract IDs, e.g. `evidence("workspace", "blind-01", {"decision/v1", "docking_score/v1"})`. Use `batch.to_pylist()` per batch. Keep stage and artifact IDs; do not scan unrelated cached runs.

1. **Identity.** `--id-column parent_id` carries the pool ID as `source_candidate_id` in `raw_molecule/v1` or `raw_molecule/v2`. Join on `source_record_id` through `parent_source_map/v1` to MolCat's internal `parent_id`. Check the trace `source_id` against this map. Registration policies can differ; require a one-to-one mapping, not string equality or row order. Stop on collisions, ambiguous mappings or unexplained losses.
2. **Terminal exits.** Compare entering and surviving `parent/v1` ID sets along the cascade. Match each first actual loss to `decision/v1` (`outcome=REJECT`, `entity_kind`, `entity_id`, `stage_id`, `reason_code`, `detail`). Resolve `SOURCE_RECORD` against raw records and `PARENT` through the map. For serial gates check the criterion or `__gate`; for parallel arms check `__policy` for `POLICY_JOIN_REJECT` and retain contributing branch reasons. A `WARN` or one losing arm of a passing tier is not an exit. Use `molcat explain blind-01 --workspace workspace --parent-id INTERNAL_ID --json` for spot checks only.
3. **Exit file.** Write one JSON object per terminal loss before final scoring to `exits.jsonl`: `entity_id` = pool ID, `stage` = actual stage ID, `tool_used` = plugin or failing tool, `reason` = blind reason code and cause, `decision` = `rejected` for a substantive gate or `failed` for a documented preparation, missing-score or backend failure. For example, distinguish `DOCKING_SCORE_ABOVE_MAXIMUM` from `DOCKING_SCORE_MISSING`. Keep raw diagnostics separate. A run error or absent row alone does not prove individual outcomes; report unresolved IDs and block the freeze.

## Build score rows

- For every eligible parent **before** shortlist selection, join `docking_score/v1` by internal ID and the predeclared stage, `engine_id`, `receptor_id`, `method_id` and `pose_rank` (0 is best retained). Keep raw scores for later gate losses as evidence, not as a way to restore them. On a successful untruncated run, `molcat export` JSON also exposes `docking.best_pose_path` (`best-pose.parquet`, one rank-zero row per shortlisted parent and scoring stage) and `docking.engine_files` when docking ran. These are **shortlist-only**. Check coverage; the SMILES export and selection ranks are not scores.
- Pivot finite `score` values by engine, checking `score_kind` and `direction`. For the default audit use `unidock_score` for Uni-Dock Vina (`VINA_KCAL_MOL`, `LOWER_STRONGER`) and `gnina_cnn_affinity` for GNINA (`CNN_AFFINITY`, `HIGHER_STRONGER`, raw pK). Do not double-count redocks, poses or secondary scores. `gnina_vina_score` is not a default contributor. Never substitute CNN pose scores, KarmaDock MDN, ADMET or gate outcomes for kcal/mol.
- Combine all shards into `rows.json`, a JSON array with one unique `candidate_id` = pool `parent_id` per scored parent. Require at least one finite configured score or a real predeclared lower-is-better kcal/mol fallback `score` (no engine attribution). Do not impute. Preserve finite nonnegative `uncertainty` when available, and `mw` and `clogp` from `property/v1`. Only include `pains_alert`, `posebusters_valid` and `pose_3d_explicit_h_valid` as observed JSON booleans; omit unknowns. Missing required checks block promotion.
- Follow `molcat-pillar` for blind checks and the final global audit. Preserve the extraction logic, input hashes and parent-level evidence alongside the report.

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

The catalogue also lists `rascore`, `syba`, `syntheseus` and `custom_affinity_bundle` as research options without adapters. Check the installed inventory before promising any backend.

ADMET-AI declares 24 default outputs across absorption, distribution, metabolism, clearance and toxicity. The starter gate uses `herg_blocking` probability. OpenADMET uses `herg_pic50` with a different scale. When both starter arms are active the default `t6_admet` join accepts either passing result. A recorded endpoint only affects the decision if a gate consumes it. Check `default_endpoints` and `default_gate_endpoint` against the generated settings. A Chemprop checkpoint requires a compatible project bundle and its own gate. Use `molcat pins admet-ai --json` and `molcat model-bundle BUNDLE --json` for model identity checks.

## Reuse one campaign's feedback

For a separate repeat screen, pass `--prism-feedback FILE` to `molcat init-cascade`. Accepted inputs are a PRISM bridge report, a DMTA campaign report, a single-campaign Physics RSI report or standalone `dmta_feedback`. Use the campaign-specific output if an aggregate report contains a null feedback section. Do not import historical feedback into a blind first screen.

Prefer the complete campaign report when available. It keeps later vetoes in force by restricting priority to survivors marked in `round2_retriage.priority_review_ids`. This review order alone does not run a new MolCat cascade. Retain the original MolCat shortlist with `parent_id` and `source_id` to trace both positive and excluded candidates back to MolOrigin.

- Check `prism_feedback.applied_overrides` and `unapplied_overrides`. An explicit `--set` wins. A pose-strain ceiling can affect the matching kcal/mol gate. Trajectory drift and occupancy stay with MD review.
- `excluded_parent_ids` uses exact registered identity at the hard gate. A conflicting exclusion blocks positive priority. Each ID in `positive_parent_ids` needs a matching positive `candidate_feedback` row with a sourced, finite observation. Survivor and FEP winner lists alone confer no priority.
- Priority breaks seeded ties among surviving parents within a scaffold and within the same selection round. Scores, gate decisions, `finalize.target_count` and `finalize.shortlist_select.max_per_scaffold` still apply. Use `--set 'finalize.shortlist_select.priority_parent_ids=[]'` to disable priority.
- Use `mmpbsa_scores` to reorder scored positions after stronger priorities and before the budget cut. For a common protocol, lower PB totals in kcal/mol rank first. Check the source hashes and number of unique observations. Inspect `mmpbsa_selection` for selected, unselected and unmatched parents. A missing score leaves that slot unchanged. To disable rescoring explicitly use `--set 'finalize.shortlist_select.mmpbsa_scores=[]'`.
- After screening, reconcile `parent_exclusions` and `priority_selection` in the module execution report. Report unmatched IDs and eligible parents left out by quotas. Check actual stage statuses and decision counts before claiming a module ran. Never loosen a failed threshold solely to fill a shortlist.
