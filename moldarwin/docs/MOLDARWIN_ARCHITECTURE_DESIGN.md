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

## 4. Engineering quality gates

| Check | Coverage |
| --- | --- |
| Frozen contract drift | `python scripts/sync_pillar_contracts.py --check` |
| Package and integration regression | `pytest -q moldarwin/tests molorigin/tests molcat/tests prism/tests` with all four local packages on the import path and temporary files outside the development tree |
| Handoff and feedback | `test_review_transfer.py`, `test_native_decisions.py`, `test_report_signals.py` and the owner report tests |
| Independent audit | `test_verifier.py` and the campaign integration tests |
| Repository hygiene | English source documentation, lazy scientific imports, no benchmark-specific runtime rules, no runtime dependency on the read-only reference |

Software tests establish control flow and evidence handling. Estimates of precision, transfer gains and generalization require independent task outcomes and comparable baselines.
