---
name: molcat-pillar
description: Use MolCat to screen registered libraries, inspect module execution, apply campaign feedback and export verified shortlists or 3D handoffs.
---

# MolCat pillar

Work inside the campaign workspace. Keep de novo generation and molecular dynamics in their assigned pillars. Use `md-harness call molcat plan --spec cascade.json --library library.csv --workspace workspace` for a plan. Use `md-harness call molcat screen` for a bounded dispatch receipt.

Use `md-harness call molcat OPERATION` for a single supported command. For repeated computations, use one process with `"$MOLDARWIN_PYTHON_BIN"` (or the Python executable beside `md-harness`), import `invoke` from `md_harness.dispatch.pillars` and call `invoke("molcat", "audit-scores", [json.dumps(rows), "--json"])` for each input. Preserve every result in order in an artifact or one JSON object per line. Keep bridge checks, permissions and job supervision in effect.

## Plan and screen

1. Read `md-harness call molcat capabilities --json` for option IDs, plugin versions, endpoint names and accepted settings. `md-harness call molcat plugins --json` lists individual adapters, including readers, gates and exporters. Managed screen runs doctor in preflight. For separate dependency checks use `md-harness call molcat doctor --json`. Inspect assets with `md-harness call molcat assets list --json`. A registered option may still need a license, engine executable, verified asset, reference file or project model.
2. Follow `molcat-cascade-design` to choose the preset, requested modules, overrides and optional prior feedback. Use `md-harness call molcat init-cascade` and `md-harness call molcat validate cascade.json --json`. Report unresolved requirements. Required modules must fail closed on missing dependencies or evidence. Only pass `--allow-copyleft` when the task authorizes it, separately at generation, validation and execution.
3. For GPU docking first run `md-gpu plan --workload docking --json`. Preserve the source ID column and the mapping to registered parent IDs. The runner accepts a native version 2 cascade JSON. An example for an already validated CSV plan follows.

```bash
md-harness call molcat screen --spec cascade.json --library library.csv --workspace workspace \
  --run-id review-01 --id-column id --export-output shortlist.smi --json
```

Pass the appropriate target options for docking. Use a distinct run ID for a changed plan. Use `--resume` for a verified restart of the same run.

For a machine resource report use `molcat env`. `molcat generate config` creates the offline builder. `molcat run` accepts a pipeline configuration. Use `molcat cite` for catalogue references and report only the methods supported by execution evidence.

## Verify the run

- Check `module_execution_report.json`, its SHA-256 digest, run and revision, per-stage status, settings and row counts. Separate successful, cached, skipped, pending and failed stages. A dry run only checks the plan. Look at threshold and tier decisions to identify what removed records. Inspect `md-harness call molcat status`, `molcat decisions`, `molcat explain`, `molcat trace` or `molcat report` as needed.
- Inspect stereochemistry assigned during embedding with `molcat stereo`. Use `molcat recall` when a known-compound panel is available.
- For a repeat screen, provide a PRISM handoff, a DMTA campaign report or a single-campaign Physics RSI file to `md-harness call molcat init-cascade --prism-feedback`. Check applied and skipped requests, then compare actual exclusions and shortlist priorities with the feedback. Keep unmatched IDs visible.
- Use PRISM MM/PBSA as an intermediate ranking step. Compare only `mmpbsa_scores` from the same protocol. Preserve exclusions, stronger review priorities and all unscored positions. Verify `mmpbsa_selection` and the selected parent IDs in the execution report before claiming that the rank affected selection.
- `md-harness call molcat audit-scores ROWS --json` reviews existing scores from a JSON array or file. For the default two-engine audit provide top-level `unidock_score` and `gnina_cnn_affinity` fields in native units, with a `candidate_id`. Inspect `engine_coverage` and `trace_rows` for fallback scores. Use one managed `screen` with batched inputs per model and device. Pin the bundle digest from `md-harness call molcat model-bundle DIR --json`. The audit launches no screening adapters. Keep source attribution, partial coverage and missing checks visible. Record ADMET, docking and affinity predictions as `predicted_model` with content-addressed provenance.
- For pose reviews use batched multi-record SDF processing where supported. Keep the audited and unaudited cohorts separate. Apply shortcut correction only if `md-verifier challenge-consensus --mode docking_shortcut --records ROWS --json` flags a challenge.

## Return results

Forward exported survivors only. Keep 2D registration, embedded conformers and docked poses distinct. Supply validated 3D explicit-hydrogen records to `md-bridge cat-to-prism`, including `--router-calibration` when available. Use `md-bridge cat-to-origin` for source and procurement review. With review memory mounted, attach `--review-report REPORT` to a supported bridge or use `md-bridge review molcat REPORT --json` on a native score report. Preserve failed controls and verifier decisions.

Return a `md-subagent-receipt/1` of at most 3072 UTF-8 bytes with the shortlist, module report, SHA-256 digests, attrition counts, skipped or failed backend warnings and trace path. Use `--ledger-dir DIR` to record the receipt.

For ADMET-AI, verify the pinned model identity and leave checkpoint trust to the operator. Group related rows in a single screen and verify parent IDs, endpoint values and stage status.
