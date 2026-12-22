---
name: molcat-pillar
description: Screen a blinded whole pool with MolCat, freeze a global Top 20% or tighter shortlist and a complete trace, or review repeat screens and validated 3D handoffs.
---

# MolCat pillar

Work inside the campaign workspace. Keep de novo generation and molecular dynamics in their assigned pillars. Use the installed `molcat` CLI to author and inspect cascades. Use `molcat-runner` with the sibling `md-harness` package for a bounded dispatch receipt.

## Plan and screen

1. Read `molcat capabilities --json` for option IDs, plugin versions, endpoint names and accepted settings. `molcat plugins --json` lists individual adapters, including readers, gates and exporters. Check local dependencies with `molcat doctor --json` and assets with `molcat assets list --json`. A registered option may still need a license, engine executable, verified asset, reference file or project model.
2. Follow `molcat-cascade-design` to choose the preset, requested modules, overrides and optional prior feedback. Use `molcat init-cascade` and `molcat validate cascade.json --json`. Report unresolved requirements. Required modules must fail closed on missing dependencies or evidence. Only pass `--allow-copyleft` when the task authorizes it, separately at generation, validation and execution.
3. For GPU docking first run `md-gpu plan --workload docking --json`. Preserve the source ID column and the mapping to registered parent IDs. The runner accepts a native version 2 cascade JSON. For a blind first screen use the round-one procedure below. This example is for an ordinary validated CSV plan.

```bash
molcat-runner --spec cascade.json --library library.csv --workspace workspace \
  --run-id review-01 --extra-arg=--id-column=id --export-output shortlist.smi --json
```

For direct execution use `molcat screen --config cascade.json --library library.csv --workspace workspace --run-id review-01 --id-column id --json` followed by `molcat export review-01 --workspace workspace --output shortlist.smi --json`. Pass the appropriate target options for docking. Use a distinct run ID for a changed plan. Use `--resume` for a verified restart of the same run.

For a machine resource report use `molcat env`. `molcat generate config` creates the offline builder. `molcat run` accepts a pipeline configuration. Use `molcat cite` for catalogue references and report only the methods supported by execution evidence.

## Round-one blind handoff

Use a fresh ranker session and isolated workspace with only the locked protocol, independent target inputs and `pool.csv` (`parent_id,smiles`, at least 50,000 distinct registered parents before gates). Use the ranker's own `.md_harness/ledger`; never mount a curator, generator or grader ledger. Stop and record exposure to lab labels, the private panel, source maps, generator outputs or prior grading context. Never infer membership from order or IDs, use known-panel recall, or treat semi-decoys as confirmed negatives.

Rebuild features and poses uniformly. Follow the **Whole-pool plan** in `molcat-cascade-design` for `blind.json`; do not truncate per shard, scaffold or engine. Example for an approved receptor and pocket:

```bash
molcat screen --config blind.json --library pool.csv --id-column parent_id \
  --receptor receptor.pdb --pocket pocket.pdb --workspace workspace --run-id blind-01 --json
molcat trace blind-01 --workspace workspace --output stages-01 --json
molcat decisions blind-01 --workspace workspace --json
molcat export blind-01 --workspace workspace --output survivors.smi --json
```

For bounded dispatch use `molcat-runner` instead of `molcat screen`, passing `--extra-arg=--id-column=parent_id --extra-arg=--receptor=receptor.pdb --extra-arg=--pocket=pocket.pdb`. Retain each run's `workspace/reports/blind-01/module_execution_report.json`, raw traces, decisions and digests. Export only on success. An export is neither a ranking nor a record of the rejected parents.

Use the cascade skill's **Read the run** and **Build score rows** procedures. Join all shards before scoring. Build `rows.json` from actual engine outputs (`candidate_id` = pool `parent_id`) and `exits.jsonl` from actual terminal losses. Do not impute missing scores. Keep only blind score inputs and observed checks: the native scorer copies extra fields into `ranked`. Keep the ID crosswalk, provenance and failure diagnostics separately.

### Budgeted PRISM checks

- If specified by the locked protocol, use a preliminary whole-pool audit to identify ambiguous survivors (e.g. `escalate_high_fidelity`). Apply the same predeclared uncertainty rule and budget across shards. Retain this audit separately. Do not request all-parent MD/FEP or select checks by suspected origin.
- Take the chosen receptor-frame `pose_molblock` from the matching docking stage, not a SMILES depiction or generation pose. Verify parent, receptor, method and pose hashes; a repaired pose is not automatically rescored. Prepare an explicit-H 3D SDF with the blind pool ID as `MOLCAT_PARENT_ID`. Run `md-bridge cat-to-prism checks.sdf --receptor receptor.pdb --output checked.json --ledger-dir .md_harness/ledger --json`. Verify accepted IDs; only send validated records and approved target inputs via the Lead to a blind PRISM specialist.
- Require completed method readouts. Use `md-bridge prism-to-cat --summary prism_summary.json --output feedback.json --ledger-dir .md_harness/ledger --json` on the blind summary. Check `ok`, `summary_provenance`, hashes, exact IDs, controls, convergence, uncertainty and `dmta_feedback.candidate_feedback`. A launch, failed control, missing result, receptor drift or diagnostic-only observation is not a binding verdict. Log skipped, failed and inconclusive checks separately; stop if required evidence is unresolved.
- For a predeclared PRISM veto require `direction=negative` with matching `measured_here` evidence and the same ID in `dmta_feedback.molcat_veto_gates.excluded_parent_ids`. Remove that parent from the final `rows.json`, record its PRISM gate, tool and reason as one `rejected` exit and retain the preliminary scores separately. Recompute globally from the remaining raw inputs. Otherwise keep checks advisory. Never encode physics as a docking score, PoseBusters flag or bonus. MM/PBSA can prioritize comparable follow-up checks, not override the frozen rank. Neither the audit nor the freeze automatically applies PRISM feedback.

### Freeze once

Lock the score columns with one `--require-engine` per engine on `molcat audit-scores` (for example `--require-engine unidock_score --require-engine gnina_cnn_affinity`). Partial vectors remain diagnostic. The freeze records them as `failed` with missing engine names, even if a fallback is favorable. Do not submit a duplicate exit.

Require a disjoint, exact partition of pool IDs: one final score row or one early exit with exactly `entity_id` (pool ID), `decision` (`rejected` or `failed`), `stage`, `tool_used` and `reason` as nonempty blind strings. Keep scored vetoes in the audit, not in both files. Omit `--exits` only for complete score coverage. In a fresh attempt directory, coordinate one freeze with the Lead:

```bash
molcat audit-scores rows.json --require-engine unidock_score \
  --require-engine gnina_cnn_affinity --json > scores.json
md-bridge freeze-screen --pool pool.csv --scores scores.json --exits exits.jsonl --top-percent 20 \
  --output-dir artifacts/molcat/round1 --ledger-dir .md_harness/ledger --json
```

Check the full native `molcat-screening-engine/1` report before freezing. Keep `ranked`, `trace_rows`, `score_sources`, uncertainty, probes and `engine_coverage` intact. Check `active_engine_weights` and `l2_calibrated`; a configured weight does not prove coverage or calibration. For predeclared independent calibration use `molcat.screening_engine.score_and_route_library` with `router_calibration` on all final inputs and serialize the entire result instead. Never concatenate shard reports, edit ranks or use trace order.

Use the predeclared `--top-percent` (default 20, e.g. 10 or 5 for a tighter screen). The cutoff is `floor(original_pool_size * top_percent / 100)`. Hard chemistry vetoes, failed PoseBusters checks and `reject_cheap` receive no rank. Rank globally by `accept_high_conf` then `escalate_high_fidelity`, ascending `calibrated_score_kcal`, then pool ID. Preserve every `outside_top_k` rank. Check that `selected`, `outside_top_k`, `rejected` and `failed` counts sum to the pool size. Return `shortlist.csv`, `funnel_trace.jsonl` and `receipt.json` together with `sha256.trace`. Use the frozen trace as `trace_path`, not the runner log. Keep failed attempts; never overwrite a freeze. Leave lab recall pending for independent offline grading.

## Verify the run

- Check `module_execution_report.json`, its SHA-256 digest, run and revision, per-stage status, settings and row counts. Separate successful, cached, skipped, pending and failed stages. A dry run only checks the plan. Look at threshold and tier decisions to identify what removed records. Inspect `molcat status`, `molcat decisions`, `molcat explain`, `molcat trace` or `molcat report` as needed.
- Inspect stereochemistry assigned during embedding with `molcat stereo`. Use `molcat recall` only for a separate, authorized nonblind review.
- For a repeat screen, provide a PRISM handoff, a DMTA campaign report or a single-campaign Physics RSI file to `molcat init-cascade --prism-feedback`. Check applied and skipped requests, then compare actual exclusions and shortlist priorities with the feedback. Keep unmatched IDs visible.
- On repeat screens, use PRISM MM/PBSA as an intermediate ranking step. Compare only `mmpbsa_scores` from the same protocol. Preserve exclusions, stronger review priorities and all unscored positions. Verify `mmpbsa_selection` and the selected parent IDs in the execution report before claiming that the rank affected selection.
- `molcat audit-scores ROWS --json` reviews existing scores. It launches no screening adapters. Keep source attribution, partial coverage and missing checks visible. Record ADMET, docking and affinity predictions as `predicted_model` with content-addressed provenance.
- For pose reviews use batched multi-record SDF processing where supported. Keep the audited and unaudited cohorts separate. Inspect the native `shortcut_audit` for automatic correction. For an independent challenge use `md-verifier challenge-consensus --mode docking_shortcut --records ROWS --json` on comparable `score`, `mw` and `clogp` records. Do not correct twice or tune the locked rule.

## Return results

Forward only eligible survivors for downstream work; retain the full audit trail. Keep 2D registration, embedded conformers and docked poses distinct. Supply validated 3D explicit-hydrogen records to `md-bridge cat-to-prism`, including `--router-calibration` only when authorized and compatible. Outside the blind screen use `md-bridge cat-to-origin` for source and procurement review. With authorized review memory mounted, attach `--review-report REPORT` to a supported bridge or use `md-bridge review molcat REPORT --json` on a native score report. Preserve failed controls and verifier decisions.

Return a `md-subagent-receipt/1` of at most 3072 UTF-8 bytes with the shortlist, module report, SHA-256 digests, attrition counts, skipped or failed backend warnings and trace path. Use `--ledger-dir DIR` to record the receipt.
