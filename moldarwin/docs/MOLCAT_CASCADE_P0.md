# MolCat integration repair plan

## Scope and order

The three changes share one contract. A version 2 CascadeConfig describes the plan. MolCat lowers that plan into stages, then the runtime records the stages it completed. The benchmark grades the recorded work. A compiled plan alone cannot earn execution credit.

### 1. Make the runner consume native cascades

- In the MolCat runner, validate native input with CascadeConfig, preserve the source bytes and digest, and keep legacy filter translation separate. Keep GSR summaries out of the strict native schema.
- Inspect enabled backends and finalization steps for GPU requests. Keep the existing lease, trace, bounded receipt and ledger interfaces. The source entry point and packaged runner must use one implementation.
- Pass the same configuration, library, workspace and run ID to the actual CLI. Honor failed status and native export output. Treat dry runs as plans. For completed native screens, validate the execution report against the CLI response and return its path and SHA-256 digest in the receipt.
- Verify with the actual init-cascade and screen parsers, a temporary CPU workspace, and malformed configuration, argument collision and mismatched report cases. Keep legacy runner tests green.

### 2. Insert explicitly requested criteria

- In molcat/cascade/intent.py, resolve active IDs, aliases, catalogue IDs, backend option IDs and unambiguous plugin references. Use the native catalogue builder, including its defaults, settings and gates. Do not accept arbitrary Python modules.
- Insert each missing criterion once in dependency order. Reuse or create its tier without combining unrelated criteria into one permissive vote. Apply preset settings and user overrides to the resulting criteria. Reject contradictory enable/disable and 2D/3D selections.
- Compile through the native lowering and compiler. Check explicitly requested packages, commands, paths, model bundles and resources. Preserve license checks. Missing optional defaults may be omitted with a reason. An explicit request must succeed or return a configuration error.
- Verify alias deduplication, new and existing tiers, synthesis routes, independent ADMET methods, missing dependencies, parameter overrides, serialization and all five presets.

### 3. Prove execution and grade the Tier 5 discovery arm

- On a real native cascade screen, write an atomic reports/<run_id>/module_execution_report.json under the workspace. Include run and revision identity, configuration and library digests, tier attrition, stage settings, output references, cached results, failures, disabled criteria and known omissions. Preserve unknown counts. Dry runs produce no execution report.
- In the Tier 5 SHP2 showcase, require the MolDarwin arm to run an intent-generated 2D cascade on the supplied CSV before existing docking and routing. Preserve compound IDs and only forward survivors. Keep the bare control and the separate physics-only benchmarks unchanged.
- Grade from the saved configuration, input, run state, revision, checked artifacts and native report. Reject absent or edited evidence, a different input, incomplete runs, missing core criteria or recommendations outside the surviving set. Archive the evidence and expose failure reasons and a nonzero benchmark exit on invalid delivery.
- Use small offline CLI fixtures for positive and negative checks. Confirm that cache reuse is labeled, a failed run cannot earn credit, and a bare baseline still grades without MolCat. Keep all runtime files outside this repository.

## Release checks

Run focused MolCat and harness tests, then broader available CPU tests and diff checks. Record any dependency, hardware or service gaps separately. No live campaign, model downloads, remote deployment or changes to scientific defaults are needed to validate these interfaces.

## Implementation and verification record

| Area | Source | Acceptance tests |
| --- | --- | --- |
| Runner | `molcat/src/molcat/runner.py` and the compatibility entry point `molcat/runner.py` | `molcat/tests/test_native_runner.py`, `moldarwin/tests/test_pillar_runners.py` |
| Dynamic criteria | `molcat/src/molcat/cascade/intent.py`, `cascade/availability.py` and `molcat/src/molcat/cli.py` | `molcat/tests/test_intent_enable.py` and `test_intent_cascade.py` |
| Runtime evidence | `molcat/src/molcat/cascade/execution.py` and the CLI screen and verification functions | `molcat/tests/test_execution_report.py` |
| Independent grading | `benchmarks/tier5-e2e-discovery/run_tier5_shp2_e2e_showcase.py` | `molcat/tests/test_tier5_cascade.py` |

The runner test uses a real child CLI, a dynamically added reference-similarity stage and an export. The evidence verifier checks the saved audit trail, revision, invocation cache keys, artifact contents, input snapshot and report. The Tier 5 grader additionally checks the blinded CSV against the sealed rows, requires the core 2D stages and reconstructs source IDs from the verified shortlist. The fixed run ID and core stage list belong only to the benchmark.

Local CPU checks after integrating upstream commit `ed548cd` produced these results.

- MolCat passed all 78 tests, including the native ADMET-AI smoke test. The backend emitted two Lightning warnings. The CLI keeps backend progress off JSON stdout.
- The full harness suite reported 384 passed and one skipped. Upstream restored the PRISM modeling module missing in the initial `5516ddb` checkout.
- Explicit requests for Lilly, SCScore, OpenADMET and AiZynthFinder reported missing local resources. Success-path adapter tests for external tools use controlled fixtures. No GPU campaign or remote benchmark was launched.
- The optional Lilly stage is omitted with a diagnostic when its commands are missing. Explicit selection still requires the commands. Scientific thresholds in the starter presets are unchanged.

Run the checks from the repository root with the project dependencies installed.

```bash
export PYTHONPATH="$PWD/molcat/src:$PWD/moldarwin/src:$PWD/molorigin/src:$PWD/prism:$PWD"
python -m pytest -q molcat/tests
python -m pytest -q moldarwin/tests/test_host_installer.py moldarwin/tests/test_pillar_runners.py moldarwin/tests/test_e2e_through_wiring.py
python -m pytest -q moldarwin/tests
git diff --check
```
