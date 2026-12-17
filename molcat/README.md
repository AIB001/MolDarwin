# MolCat (Pillar 2: Standalone Declarative Screening & Multi-Engine GPU Docking Subsystem)

- **100% Standalone & Installable**: Self-contained `pyproject.toml`, `src/molcat/` (63 built-in plugins, declarative `cascade/` funnel, `chemistry/`, `backends/`, content-addressed `artifacts/`, and `ui/`), `tests/`, and the MolDarwin thin runner ([`runner.py`](runner.py)). Operates cleanly with zero `etalon/` runtime dependency.
- **MolDarwin Native Domain Engine ([`src/molcat/screening_engine.py`](src/molcat/screening_engine.py))**:
  - Content-addressed screening cache keyed on `(receptor_sha256, ligand_sha256, protocol_sha256)` for zero duplicate docking work.
  - Batched multi-ligand SDF `gnina --minimize` and batched PoseBusters validation contracts.
  - Symmetric Top-K PoseBusters tiering and conditional property-shortcut debiasing (activated only when `md-verifier` flags MW/cLogP shortcut bias).
  - L2 engine reliability weighting and conformal 3-Zone uncertainty routing.
  - Ranked rows and traces list actual finite contributors in `score_sources`. The report's `engine_coverage` counts single-source, fallback and partial rows. A finite generic `score` has no engine attribution. Missing all score inputs raises `ValueError`.
  - [Native review](src/molcat/evidence_contracts.py) and decision signals share a coverage check. When traces are included, their identities, zones and source attribution must match the ranked rows, independent of order. Legacy reports may omit traces. Coverage measures the availability of score inputs.
  - Evidence atoms include only explicitly observed boolean quality checks. Missing or null checks stay absent. Text and numeric stand-ins for flags are rejected. `review_details` returns only aggregate facts for the requested skills.
  - Per-molecule `funnel_trace.jsonl` emission (consumed by `md-verifier path-diff` for causal RSI path auditing) and `EvidenceAtom` emission directly into `UnifiedEpistemicVerifier`.
- **Install**: `pip install -e ./molcat`

`molcat audit-scores ROWS --json` reads a local JSON array of existing scores with unique `candidate_id` values and emits the native report on stdout. No backend jobs are launched.

For repeated audits in one interpreter, pass an inline JSON array string or file path string to `molcat.offline_audit.invoke([rows, "--json"])`. For the default weights, supply top-level `unidock_score` and `gnina_cnn_affinity` values in the native units of each engine. Check `engine_coverage.partial_rows`, `engine_coverage.fallback_rows` and the individual `trace_rows`. An aggregate fallback score supplies no second engine observation. In a managed screen, check the model digest and prediction rows separately. The custom ONNX plugin reuses sessions within a worker and records `inference_batch_count` in artifact response metadata. A cached artifact describes its producing run.

## Tool discovery

`molcat capabilities --json` reports the built-in registry, runner arguments, backend probes, cascade options and MCP registrations. Use `alias_options` to resolve an enable alias to its catalogue option. Check `adapter_registered` and `selection_checks_passed` separately. Entries without an adapter cannot be enabled directly. Install `molcat[mcp]` to use `molcat-mcp` over stdio. The `molcat_capabilities` tool returns the same inventory.

## Native cascade and execution evidence

Run `molcat capabilities --json` to see which catalogue options have registered adapters, their enable names, tier placement, model endpoints and plugin settings. Use `molcat doctor --json` and `molcat validate` for local checks. The option count differs from the plugin count because the registry also includes input readers, gates, exporters and multiple plugin versions.

Use an external working directory for a run. The same version 2 JSON works with both the standalone CLI and the MolDarwin runner.

```bash
molcat init-cascade --preset balanced --no-docking --output cascade.json --json
molcat validate cascade.json --json
molcat screen --config cascade.json --library library.csv --id-column id \
  --workspace workspace --run-id review --json
molcat export review --workspace workspace --output shortlist.smi --json
```

Add repeatable `--enable` options during generation. For example, `--enable reference_similarity --set reference_similarity.reference_path=references.csv` inserts an annotation stage. The names can be active criterion IDs, catalogue criteria, option IDs, aliases or unambiguous versioned plugin references. Use the criterion ID or option ID for overrides. Each request is required and appears once in `intent_enabled`. Unsatisfied dependencies, invalid settings and conflicting requests stop generation. Optional omissions and explicit removals appear in `unavailable_optional_backends` and `intent_disabled`. Check the actual stages as well as the preflight diagnostics. Each invocation needs independent permission for copyleft backends.

For a bounded receipt, install the sibling `md-harness` package and run the following command using a fresh run ID. The source entry point `molcat/runner.py` invokes the same implementation.

```bash
molcat-runner --spec cascade.json --library library.csv \
  --workspace workspace --run-id review-adapter --extra-arg=--id-column=id \
  --export-output adapter-shortlist.smi --json
```

A completed cascade writes `reports/<run_id>/module_execution_report.json` in the workspace. Screen JSON includes the absolute path and SHA-256 digest. The runner checks the report against the CLI result and includes a hashed reference in the receipt. Keep the workspace for independent verification.

For a repeat screen, add `--prism-feedback feedback.json` to `molcat init-cascade`. Supply a PRISM bridge report, a DMTA campaign report, a single-campaign Physics RSI report or its standalone `dmta_feedback`. Review `prism_feedback.applied_overrides` and `unapplied_overrides`. The hard gate rejects exact registered parent IDs in `excluded_parent_ids`. Explicit `positive_parent_ids` can win a seeded tie within a scaffold or among scaffolds in the same round. The selector preserves the per-scaffold cap, budget, scores and all upstream filters. A survivor alone earns no priority. Check `parent_exclusions` and `priority_selection` in the execution report for actual matches. Use `--set 'finalize.shortlist_select.priority_parent_ids=[]'` to turn priority off.

Optional `mmpbsa_scores` rank surviving parents from one protocol. Lower kcal/mol ranks first among scored slots at the same priority, first within each scaffold and then within each round. Unscored slots stay fixed. The execution report's `mmpbsa_selection` records matches, reassigned slots and selected IDs in rank order. Selection decisions retain the raw kcal/mol value in `priority_score`. Use `--set 'finalize.shortlist_select.mmpbsa_scores=[]'` to disable this ranking.

The report lists each stage, its effective settings, output reference, row counts and runtime status. Read the separate threshold stage for a gated prediction and the tier decision for parallel criteria. A cache hit has status `CACHED`. Unknown counts stay null. Failed executions retain the reported error and pending stages when durable state is available. Configuration validation and dry runs cannot provide execution evidence. A routing trace alone covers scoring only.

### ADMET-AI

Verify the pinned code and model digests and obtain explicit trust before loading executable checkpoints. A worker reuses its model across shards of one verified snapshot. Separate screens have independent workers. Compare input and output IDs, including the final batch, and check the stage report for cache hits.
