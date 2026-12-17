# MolDarwin architecture for CADD and AIDD

## 1. Design scope and ownership

MolDarwin coordinates evidence, handoffs and reuse across computer-aided and AI-assisted drug discovery tasks. Transfer should survive changes in target, compound series, data provider and report format while preserving the meaning of each observation. A file format, task identity or benchmark label is insufficient evidence of comparable conditions.

Each package remains independently installable. Each specialist owns the semantics of its native reports and their interpretation. MolDarwin owns decisions that span packages. No package requires the read-only upstream reference at runtime.

| Owner | Native responsibilities | Integration boundary |
| --- | --- | --- |
| MolOrigin | Source independence, assay context, conflicts and missing citations | `evidence_engine.py` emits the audit and evidence atom. `evidence_contracts.py` owns the context vocabulary. `evidence_signals.py` exposes supported fractions. |
| MolCat | Contributors, per-row coverage, routing counts, trace consistency and reported quality checks | `screening_engine.py` produces rows and traces. Native review and decision features share the same coverage accounting. Missing flags remain unknown. |
| PRISM | Reported controls, convergence, topology checks and estimator provenance | `physics_readout.py` preserves failure states. Review and feature extraction use the same native checks. Coverage describes what was reported. |
| MolDarwin | Installation, shared ledger, handoff order, review receipts, independent verification and admission of reusable experience | `bridges/` dispatches by schema. `verifier/` uses frozen owner contracts. `dispatch/` consumes installed policies. `rsi/` manages their offline history. |

## 2. Audit of the decision path

| Priority | Failure mode | Change and remaining boundary |
| --- | --- | --- |
| P0 | Different interpretations of the same source or assay at intake and verification | The bridge and independent critic share publication and context normalization. An explicit context takes precedence. A generic value requires an explicit unit for concentration comparison. Unknown context stays visible. |
| P0 | A claim could borrow a value from another entity, premise or retired record | The auditor checks declared identities, source, units, premise scope and retirement. It checks the same fields on proxy evidence. Missing metadata cannot support a more specific claim. |
| P0 | Replayed observations narrowed uncertainty or incompatible claims entered fusion | The verifier checks entity and claim dimension before pooling. An identical attributed replay contributes once. This does not establish independence between different artifacts. |
| P0 | Producer and reviewer disagreed on partial coverage, conflicting flags or failed controls | Each owner validates its own report. Required findings block the reviewed handoff. Blocked PRISM summaries retain identifiers and reasons for diagnostics without contributing measurements. |
| P1 | A directional bridge could see an installed review policy while a full campaign skipped it | Both use the same receipts. Campaigns inspect attached owner reports and typed PRISM summaries before stages run. The ledger preserves receipts for independent checks and later adjudication. |
| P1 | Task scripts could encourage transfer based on an apparent match without adequate evidence | In a declared native sequence, only owner measurements from the reviewed input enter the adaptive state. The decision interface, implementation and objective bound reuse. Incomplete state leaves the default path in place for automatic selection. |

The build freezes literal report schema identifiers and contract cards with `scripts/sync_pillar_contracts.py`. This lets the verifier read domain definitions without loading scientific packages. Native report inspection still needs the matching installed owner. Edit the owner, regenerate the snapshot and check it with `python scripts/sync_pillar_contracts.py --check`.

## 3. Core architectural subsystems

### 3.1 Task evidence and verification

The host compiler installs a profile, skills and guards in an external workspace. The shared `WorkspaceLedger` records hypotheses, measurements, retirements, artifacts and events. The optional four-zone layout separates the index, working state, append-only provenance and bulk artifacts. Task artifacts stay outside the development tree.

The entity verifier in `verifier/unified_engine.py` checks native contracts and evidence scope before producing a verdict. The independent auditor in `verifier/critic.py` reads the delivered bytes and checks references against the ledger and optional proxy log. An advisory review cannot clear a veto or establish a scientific result.

### 3.2 Full campaigns and staged execution

`md-bridge run-campaign` coordinates existing artifacts and handoffs. It does not infer which separate report belongs to a given artifact. Attach a MolOrigin or MolCat report explicitly. Typed PRISM summaries are inspected automatically and the exact input bytes are checked again at handoff. The campaign records an empty review list and a null review status when no reports were reviewed. See [review memory](PILLAR_REVIEW_MEMORY.md).

`md-subagent sequence` is the separate execution path for declared choices. A native stage verifies the owner report, observes admitted review traits and computes declared aggregate features before selecting an eligible action. The caller supplies the available actions, budget and fallback. A review attached to a campaign does not activate an execution policy. See [execution memory](EXECUTION_MEMORY.md).

### 3.3 Cross-task knowledge

The offline transfer bank retains separately validated review skills, execution recipes, table transformations and decision policies. Installation projects a scoped snapshot into a workspace. The lead can use all three owners. A pillar profile receives its own scope. Native checks remain active without learned rules. A revision mismatch requires revalidation of affected releases. History remains available for audit and rollback.

Keep task-local evidence, offline admission and the physics feedback pipeline distinct. `evo/physics_rsi.py` separates diagnostics from admissible observations. A failed report can explain a rejection. It cannot become a positive or negative training measurement through the rejection count. A successful software check alone supplies no independent outcome label.

### 3.4 Local dispatch and verification

`moldarwin start` launches a host. The host may delegate to named agents, run shell commands or submit isolated tasks. For `md-subagent` tasks, `SubagentRunner` applies native command routing only to the script host. A registered command or a successful host probe gives no evidence that a particular model ran.

| Request | Where it runs | What to inspect |
| --- | --- | --- |
| Repeated `md_harness.dispatch.pillars.invoke` calls in a Python script | Current interpreter, with specialist runners for managed jobs | Native payloads, input IDs, output count and any job receipt |
| Eligible script command in `run`, `batch`, a preparation or a sequence | Dispatcher thread, recorded as `native` | `trace.json` → `pillar_calls`, PID and `parsed_output` |
| Recognized command requiring isolation | A separate `native_worker` with its own working directory and environment | Worker PID, arguments, exit status, artifacts and hashes |
| Explicit executable path, other installation or external host | Original command | Host or process trace. A Python script can call the API internally even with no top-level pillar route. |
| Managed MolCat screen | Local preflight when eligible, then a supervised screen process | Runner steps and prediction artifact metadata, including model digest and `inference_batch_count` for the custom ONNX plugin |

**Eligibility.** [PillarCall.inline_safe](../src/md_harness/dispatch/pillars.py) allows catalogues and a small set of read-only computations. For the computations, the argument strings may total at most 262,144 characters. Place the JSON array in the positional input slot before options for `audit-evidence` or `audit-scores`. File inputs and `--trace-out` use a worker. For PRISM, `native fep-graph --params JSON` accepts up to 32 string ligand IDs and a nonempty list of precomputed pair scores on this path. Automatic mapping, GPU leases, prepared tables and custom task environments retain isolation. Empty GPU masks and sequence metadata are allowed. Command line length limits can be lower than the dispatcher limit. Use files for large audits.

**Deadlines.** The dispatcher stops waiting at the deadline. A queued call can be cancelled. An already running Python thread may finish later and its result is discarded. The warning `native_call_still_running` identifies that case. Interpreter shutdown can wait for active threads. For tasks that require termination at timeout, pass the absolute path of the installed executable to `md-subagent` to force a separate process group. A direct API call has no dispatcher deadline. MolCat screen requests with explicit worker timeouts, custom executables or leased GPU IDs retain isolated preflight.

**Batch settings.** See the [execution contract](EXECUTION_MEMORY.md#runtime-contract) for shared settings and per-task overrides. Give each task its own role, command and output paths. A concurrent batch returns receipts in input order.

**Evidence.** A script can print one JSON object per line. The [dispatcher](../src/md_harness/dispatch/subagent_runner.py) keeps a single object unchanged and groups multiple results under `md-call-results/1`. Check `result_count`, ordered IDs and individual statuses against the requests. A malformed object fails delivery. An entirely absent line requires a count or ID check. Send progress to stderr. A receipt is limited to 3,072 UTF-8 bytes and may report `receipt_truncated_see_trace`. Use the trace for full stdout, returned data and warnings. For large results write checked artifacts and return their paths and digests. A script's `native_calls.jsonl` is diagnostic. A recorded return says nothing about acceptance. Use the owner report and independent verifier for that decision.

**Performance.** Measure process startup, preflight, model loading, inference and ledger writes separately. Compare like inputs and worker settings, report cold and warm times separately, and count child processes. Reusing a Python interpreter avoids repeated imports. Measure JSON and trace I/O separately. Model sessions belong to a worker. A new job can load weights again. Count actual forward calls on a cache miss when measuring inference. Compare the same IDs, parameters, units and results across paths, excluding only documented volatile fields such as fresh audit timestamps. A faster graph plan does not predict simulation throughput.
