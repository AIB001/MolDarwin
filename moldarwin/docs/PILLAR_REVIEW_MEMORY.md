# Pillar contracts and cross-task review memory

Each specialist owns the meaning of its reports. MolDarwin controls which review skills a new workspace can use. A learned review skill can flag a report for attention. It cannot change a measurement, override a contract, rank a candidate or authorize a job. The separate [execution policy](EXECUTION_MEMORY.md) selects verified tool sequences before dispatch.

| Package | Authority | Standalone entry point |
| --- | --- | --- |
| MolOrigin | Source independence and evidence context | `molorigin.evidence_contracts.inspect_report` on `audit_assay_evidence` output |
| MolCat | Screening coverage, engine representation and routing accounting | `molcat.evidence_contracts.inspect_report` on `score_and_route_library` output |
| PRISM | Control and convergence reporting, physics cards and metric projections | `prism.evidence_contracts.inspect_report` on `compile_prism_bridge_summary` output |
| MolDarwin | Shared verifier, dispatch, admission, lineage, installation and rollback | `md-bridge review`, `md-rsi transfer`, `md-harness init --transfer-bank` |

## Changing a contract

Each pillar defines its own `CONTRACT_CARDS` and `REPORT_SCHEMA` as literal data in `evidence_contracts.py`. The shared verifier evaluates those declarations without importing a scientific package. After editing the owner module, run the following from the development root.

```sh
python scripts/sync_pillar_contracts.py
python scripts/sync_pillar_contracts.py --check
```

The generator parses literal data without importing the owner. It writes only the bundled verifier snapshot. Edit the owning module to change a default. An owner with different cards cannot serve report reviews under an incompatible verifier. Domain normalization uses frozen projections. Custom node lists continue to use their report type's native projection.

A pillar implements `inspect_report(report) -> (required, signals)` as a read-only function. It rejects malformed or incompatible input. Required findings always demand attention. Signals are stable keys in that pillar's `REVIEW_SKILLS` dictionary. Only installed owner code supplies instructions. The reviewer cannot upload shell commands, arbitrary prompts or module paths through the bank.

For a match, the same owner supplies `review_details(report, matched)`. The receipt contains only aggregate counts and flags for the selected signals, plus their native guidance. The receipt has a 3 KiB limit. MolOrigin resolves publication aliases and counts repeated cited readouts. MolCat records actual score contributors and flags partial coverage. PRISM checks paired replica evidence and preserves failed convergence and control states.

## Transfer and trust boundaries

```text
Native report + independent review
    -> offline proposal -> validation against the current release
    -> owner journal -> scoped snapshot at installation
    -> native report review -> attributed feedback -> retain or roll back
```

The offline supervisor owns a SQLite file outside both the repository and the discovery workspace. Keep source reports, review records and evaluator data in offline storage. Restrict write access to trusted reviewers. SHA-256 journal links and install checksums detect accidental drift. They do not authenticate an evaluator or defend against a writer replacing an entire store.

Supply existing adjudications to the offline CLI as a JSON array. Each task contributes one row per owner.

| Field | Meaning |
| --- | --- |
| `task_id`, `review_id` | Stable nonempty task and adjudication identities |
| `split` | `dev`, `validation` or `feedback` |
| `verified` | Boolean true supplied by the trusted reviewer after checking provenance |
| `report` | Original native JSON report from the named owner |
| `needs_review` | Independent boolean label indicating whether this report required attention |
| `receipt` | For feedback, the exact JSON returned by the deployed `md-bridge review` command, including `ok` |

Keep the original reports immutable. The bank stores task, review and report fingerprints, aggregated counts by native signal set and verdict, decisions, version hashes and enabled keys. It does not store report bodies or free-text case notes. An exact development replay adds no support. Partial reuse or relabeling is rejected. Reviewers must also check that differently named tasks are truly independent.

```sh
md-rsi transfer propose  --owner "$OWNER" --bank "$BANK" --reviews "$DEV" --json
md-rsi transfer validate --owner "$OWNER" --bank "$BANK" --id "$PROPOSAL_ID" --reviews "$VALIDATION" --json
md-rsi transfer history  --owner "$OWNER" --bank "$BANK" --json
```

- Proposal pools verified development and feedback counts for one owner and one code revision. Required findings never train the optional policy. A verified false alarm rules out each condition present on that report. Validation contributes no training counts.
- A condition uses one registered signal or an alphabetically ordered pair such as `context_missing&single_source`. Both signals must occur on the same report. A proposal requires at least three distinct missed reviews, a negative control and zero observed false alarms. Higher support wins, then single signals, then alphabetical order. The `accumulate` action records evidence without proposing a release. Only `propose` returns an ID suitable for validation. A new journal event supersedes any pending proposal.
- Validation freezes the proposal ID, parent and owner source digest. It compares the existing and proposed decisions on the same fresh records. The initial release policy requires a negative control, zero losses and an exact two-sided McNemar value at most 0.05. A regression rejects the proposal. Insufficient evidence defers it. Each completed decision consumes its validation set. Rejection and deferral return exit code 1 without changing the active skills.
- These are software release defaults for review accuracy. They provide no performance guarantee for scientific outcomes. Each addition needs its own evidence. Native checks remain available with an empty bank.

## Installation and use

The supervisor can pass `--transfer-bank "$BANK"` to the existing `md-harness init` command when installing a new external workspace. The lead profile `lead-e2e` receives all three owner slots and the `review-memory` meta skill. Each `sub-*` profile receives only its own slot. Other profiles cannot import this memory. Installation is opt-in across Claude, Codex and Antigravity.

The review portion of `.md_harness/review-skills.json` contains validated skill identifiers, owner names, proposal hashes and owner code digests. Admitted execution rules occupy a separate optional section. The snapshot appears in the install manifest. No runtime connection to the bank is needed. Installing again without the option clears managed snapshots. The Codex global skills directory never receives workspace-specific skills.

Use existing native reports whenever available. To summarize local JSON arrays, use `molorigin audit-evidence ENTITY_ID RECORDS` for one entity or `molcat audit-scores ROWS --json` for precomputed score rows. Save stdout as the report. PRISM already emits a bridge summary. These checks require no new backend jobs.

From the workspace, invoke `md-bridge review OWNER REPORT --json`. The receipt distinguishes native `required` findings and enabled `matched` advice. Only the offline supervisor sees inactive signals. Exit code 1 with `needs_review=true` requests attention. An `error` denotes a failed check. A clean receipt cannot replace scientific verification.

Alternatively pass `--review-report REPORT` to `origin-to-cat`, `cat-to-origin`, `cat-to-prism` or `prism-to-cat`. The source pillar is selected automatically. Malformed reports and required findings stop the handoff before artifact processing. Learned advice appears in `review` and leaves the bridge verdict unchanged. Supply the report for the actual handoff. Its digest identifies the reviewed JSON but cannot establish that a separately supplied artifact belongs to the same task.

Both paths accept `--ledger-dir DIR` to save the exact receipt in a `pillar_review` event. Use that event's payload or the handoff's `review` field as the feedback receipt. Keep the independent label and original report outside the runtime snapshot.

### Campaign integration

On `md-bridge run-campaign`, repeat `--review-report FILE` for the actual MolOrigin and MolCat reports. The Python equivalent is `review_reports=[...]`. The native schema selects the owner. The campaign also inspects typed `--prism-summary FILE` inputs automatically. It checks the bytes again before importing them. Unknown typed summaries fail. Untyped legacy summaries remain readable without a native receipt. The operator must still establish the association between separate reports and artifacts.

The campaign resolves the pinned snapshot from the calling and output workspaces. Conflicting snapshots, incompatible providers and malformed reports stop processing. Repeated copies of the same reviewed JSON produce one receipt. A required finding blocks the campaign before any stage. A blocked PRISM summary with parent identifiers produces a local diagnostic event without recording measurements. Matched advice remains visible in `reviews` and `needs_review`. An empty list and null status indicate that no native report was inspected.

Each receipt is recorded as a `pillar_review` ledger event and can be replayed through the existing feedback interface. A completed deliverable is independently checked against those events. Campaign review does not change the ranking or start a new job.

## Feedback and reversal

```sh
md-rsi transfer feedback --owner "$OWNER" --bank "$BANK" --reviews "$FEEDBACK" --json
md-rsi transfer rollback --owner "$OWNER" --bank "$BANK" --id "$ADMISSION_ID" --json
```

Use feedback after an independent reviewer adjudicates a new report. Replay must reproduce the original receipt against the active release. A false alarm attributable to a learned signal rolls back to the most recent ancestor without any implicated signals. This also removes descendants that depended on the reverted release. Native findings cannot be removed by feedback. Manual rollback requires the current admission event ID, distinct from its proposal ID.

Rollback affects future installs. A pinned workspace retains its snapshot. If the owner's implementation changes, old approvals become incompatible. Roll back stale releases or start a separate bank for the new implementation and retain the old journal for audit.
