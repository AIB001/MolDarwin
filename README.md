# MolDarwin

MolDarwin coordinates MolOrigin, MolCat and PRISM through a shared evidence ledger, isolated workspaces and native specialist calls. This standalone distribution contains the four installable packages, host profiles, skills, domain pack templates and the contract synchronization tool.

[Installation](START_HERE.md) · [Architecture](moldarwin/docs/MOLDARWIN_ARCHITECTURE_DESIGN.md) · [Execution memory](moldarwin/docs/EXECUTION_MEMORY.md) · [Review memory](moldarwin/docs/PILLAR_REVIEW_MEMORY.md)

Keep project inputs, outputs and learned state in separate workspaces. The five domain packs start with their declared workflows and no prior campaign observations. When updating skills, use a writable copy outside the installation.

## Architecture Overview

| Directory | Role | Capabilities |
| :--- | :--- | :--- |
| [`moldarwin/`](moldarwin/pyproject.toml) | **Thin Epistemic Harness (`md-harness`)** | Versioned scientific object ledger & 4-zone campaign layout (`ledger/`), transparent `PreToolUse` + bounded GSR `Stop` guards & Workspace Jail (`guards/`), hardware-adaptive GPU planner & bounded-receipt (`<= 3072` bytes) subagent dispatcher (`dispatch/`), fail-closed cross-pillar bridges & 3-Zone conformal router (`bridges/`), unified `O(E)` epistemic verifier & `<50 ms` Micro-Gandalf (`verifier/`), stateless medicinal-chemistry instruments (`instruments/`), tri-host compiler (`host/`), and multi-level `L0 -> L3` Physics-RSI (`rsi/`, `evo/`). |
| [`molorigin/`](molorigin/README.md) | [MolOrigin specialist](moldarwin/skills/pillars/molorigin/SKILL.md) | Source discovery, evidence dossiers, assay conflict review, experimental templates, compound sourcing and independent review of physics feedback. |
| [`molcat/`](molcat/README.md) | [MolCat specialist](moldarwin/skills/pillars/molcat/SKILL.md) | Registration, selectable filtering and prediction modules, docking, diversity selection, module execution evidence and feedback-aware repeat screens. |
| [`prism/`](prism/README.md) | [PRISM specialist](moldarwin/skills/pillars/prism/SKILL.md) | System preparation, MD, standard or replica-exchange FEP, MM/PBSA, PMF, REST2, diagnostics and molecular generation. Inspect the inventory for native CLI, Python and MCP capabilities. |

---

## Intermediate ranking and method choice

For a medium-cost comparison after docking, request matched PRISM MM/PBSA estimates. Use a single equilibrated frame or a short trajectory. The following commands replay existing comparable calculations in one workspace.

```bash
md-harness call prism readout --mmpbsa-dir A=DIR1 --mmpbsa-dir B=DIR2 --mmpbsa-protocol LABEL --output-dir OUT
md-bridge prism-to-cat --summary OUT/prism_summary.json --ledger-dir L --output feedback.json
molcat init-cascade --prism-feedback feedback.json --output next.json --json
```

Use registered parent IDs in place of A and B. Share a protocol label only for matching receptors, settings and sampling. The bridge takes the median of distinct PB reports per parent and withholds scores across incompatible protocols. Lower scores rank first among scored slots of equal priority. Existing exclusions, unscored slots and scaffold caps stay in force. Check `mmpbsa_selection` after executing the next cascade. These scores confer no binding verdict or tool reward.

Use `md-harness call prism capabilities --task affinity-alternative --json` for the decision criteria. Supply the actual mapping, path and reference conditions to select FEP, PMF or review. PMF can address a comparison with unreliable alchemical mapping if defensible physical paths and reference states are available. The readout separates well depth and barrier height. Neither alone is a relative binding free energy.

## Calling the installed specialists

Install the harness and all three specialist packages in the same Python environment. Run the following examples from an external workspace. The tool inventory reports registration and prerequisites. A plan checks inputs. Only a completed job and its verified artifacts can supply execution evidence.

```bash
md-harness call molorigin capabilities
md-harness call molcat capabilities
md-harness call molcat plan --spec policy.yaml --library molecules.csv --workspace screening --device cpu
md-harness call molcat screen --spec policy.yaml --library molecules.csv --workspace screening --device cpu --dry-run
md-harness call prism capabilities --task fep-graph
md-harness call prism native weights --params '{"models":["targetdiff"],"verify":true}'
md-harness call prism native mlip-backends
```

The Lead and `md-subagent` can reuse installed Python APIs. **Direct API calls reuse the calling interpreter.** Starting `md-harness call` repeatedly from a shell starts Python each time. For many requests, use a single script or submit a task array to `md-subagent run --spec tasks.json --parallel 4 --json`. The latter keeps individual workspaces, receipts and deadlines. Inspect `pillar_calls` in each trace to see the chosen path and PID. See [dispatch rules, costs and verification](moldarwin/docs/MOLDARWIN_ARCHITECTURE_DESIGN.md#34-local-dispatch-and-verification).

`moldarwin start` launches an external host with the installed instructions. The host chooses the tools it calls. Reinstall the profile in an existing workspace to refresh generated instructions. Use a persistent Codex session for named delegation. An ephemeral parent can lack the thread history needed to spawn agents. Host discovery does not check inference quota. Use `md-harness capabilities --check-tools` to compare native and CLI results and `--check-mcp` for the optional MCP transport.

For repeated local computations, use the Python interpreter beside `md-harness` (available to child processes as `MOLDARWIN_PYTHON_BIN`). The example reads an array of request objects in an external workspace and emits one complete JSON object per request. Use a persistent MCP session for clients in another process. Keep jobs and GPU leases under supervision.

```python
import json
from pathlib import Path
from md_harness.dispatch.pillars import invoke

for request in json.loads(Path("graph_requests.json").read_text()):
    result = invoke("prism", "native", ["fep-graph", "--params", json.dumps(request)])
    print(json.dumps(result, allow_nan=False), flush=True)
```

A script using `invoke` calls the specialist directly. It receives the native payload and must check failures, preserve request order and verify output counts. When the script runs under `md-subagent`, open the receipt's `trace_path` for full results. A successful dispatch alone establishes neither model execution nor scientific acceptance.

Use `audit-evidence ENTITY RECORDS` for MolOrigin and `audit-scores ROWS --json` for MolCat. Both accept a JSON array or a file. Keep inputs under the workspace and use absolute paths for isolated tasks or supply `--source-workspace` with relative audit paths. Check `engine_coverage` for fallback rows. Send a model one library with native batches and review the model ID, digest and `inference_batch_count` in the prediction artifact. Sessions are local to workers. Separate screen jobs may load the model again.

- Check `md-harness call molcat assets status --deep` in the intended runtime. A source checkout uses its `vendor` directory. Wheels use the user data directory unless `MOLCAT_ASSET_ROOT` selects a provisioned asset directory. Keep that directory outside the development repository for agent runs.
- MolCat shares compilation, target resolution, license policy, device selection and execution reports between clients. Check `intent_omitted` before relying on pose strain or redock gates. Explicitly enabled backends must pass preflight.
- PRISM task entries give a `local_call` template. The native adapter accepts named parameters as a JSON object. It restricts functions to the catalog. For `physics-audit` supply an advertised `action`. Hardware patch actions modify files. PMF analysis accepts a `pmf_dir` and `action`. NAMD summary parsing takes `fepout_file` and `cache_dir`. Trajectory analysis needs topology, trajectory and output paths.
- The managed `generate --dry-run` stages a plan in an empty directory and checks configured artifacts and commands. Inspect every model status and command. A planned model has produced no candidates. Use `--resume` with matching inputs to execute that plan.
- A MolCat 3D SDF or JSON handoff can supply the ligands directly. Use `md --handoff FILE --parent-id ID` or `fep --handoff FILE --from-id A --to-id B` with the receptor and output directory. Every selected ID must uniquely identify an accepted structure. Explicit ligand files retain precedence.
- `openmm --gmx-dir SYSTEM --output-dir JOB --params JSON` checks an existing system. The native simulation writes into SYSTEM. Add `--execute-driver` only for a supervised run. A requested bias or ML potential requires the associated plugin.
- For detached work, use the returned job ID with `status` or `wait`. A successful command exit can describe a plan or a job submission. Inspect the status, quality flags and result files before consuming measurements.

## Multi-Level Physics-Grounded RSI (`L0 -> L3`)

Run `md-harness capabilities --json` on the target installation. The Lead queries the three native inventories independently. Use `--role prism` to restrict the query. The field `all_available` describes responses to discovery queries. Check `all_cli_present` for the profile commands on PATH. For an installation check, use `md-harness capabilities --check-tools --json`. This checks package entry points, the active environment and CLI help, returning a nonzero exit on failure.

For optional MCP support install all four extras in the same environment. `--check-mcp` includes the CLI checks, opens temporary local stdio sessions and compares tool, resource and prompt names against each native inventory. It calls only the three offline capability queries and checks their responses against the CLI reports. It does not run a screen or simulation, contact data providers or edit any client configuration.

```bash
python -m pip install './moldarwin[mcp]' './molorigin[mcp]' './molcat[mcp]' './prism[mcp]'
md-harness capabilities --check-mcp --json
```

Use the installed `molorigin-mcp`, `molcat-mcp` and `prism-mcp` entry points in a stdio client. Specify absolute paths if the client starts outside the environment. The read-only discovery tools are `molorigin_capabilities`, `molcat_capabilities` and `prism_capabilities`. Check local executables, model files and scientific prerequisites separately.

Use the [Lead dispatch guide](moldarwin/skills/orchestration/parallel-dispatch-and-arbitration/SKILL.md) and [method selection guide](moldarwin/skills/orchestration/pillar-boundaries/SKILL.md) to choose the next task. The example uses an existing verified campaign, the original MolOrigin bundle and the full parent-to-source mapping, including removed candidates.

```bash
md-evo physics-rsi --campaign CAMPAIGN --output-dir physics --json
molcat init-cascade --prism-feedback physics/dmta_feedback.json --output next.json --json
molorigin review-feedback BUNDLE --prism-feedback physics/dmta_feedback.json --shortlist SHORTLIST.tsv --output queue.json
```

For multiple campaigns, select the appropriate file from the index in `physics/dmta_feedback.json`. Use a separate run ID to execute a validated new cascade. A review queue leaves the source dossier unchanged.

1. L0 retains individual observations, checks provenance and quality, and separates supportive, adverse and unresolved evidence. A failed control, an inconclusive run or inconsistent repeats cannot earn a positive decision. MM/PBSA contributes intermediate scores, PMF provides path-specific evidence and REST2 provides sampling diagnostics.
2. L1 proposes reusable findings and playbook changes from recurring evidence. Persistence requires an explicit request.
3. L2 exports tool rewards and checks whether available score pairs support router calibration. Review the calibration before using it with `md-bridge cat-to-prism --route-uncertainty --router-calibration`.
4. L3 evaluates proposed verifier changes against regression anchors. Review the resulting graph before adoption.

---

## License

See [LICENSE](LICENSE) and the licenses under [molcat/vendor](molcat/vendor).
