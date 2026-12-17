---
name: parallel-dispatch-and-arbitration
description: Dispatch specialist subagents concurrently with isolated workspaces, consume bounded <=3 KB receipts, manage GPU leases, and arbitrate conflicting cross-pillar evidence.
---

# Parallel Dispatch and Arbitration

Use `md-subagent`, `md-gpu`, and `md-job` to parallelize independent discovery workstreams while keeping Lead context lean and evidence auditable.

## 1. When to Parallelize

Use each specialist's capability report to select commands. For repeated local calls, use `md_harness.dispatch.pillars.invoke(role, operation, argv)` in one script. Check IDs, counts and statuses against the requests. Use the full trace when a receipt is truncated. Use a separate worker when a deadline must terminate the computation.

Dispatch specialist subagents concurrently (`md-subagent run|batch --parallel`) when workstreams are genuinely independent:

- Orthogonal evidence gathering (e.g., `molorigin` retrieving crystal templates and counter-screen literature while `molcat` runs initial library sanitization/alert triage).
- Evaluating distinct chemical series or receptor conformations in isolated per-run workspaces.
- Preparing independent PRISM simulation setups while checking shortlist sourcing (`molorigin source-sdf`).

Do **not** parallelize dependent handoffs before upstream bridge validation passes (e.g., never launch PRISM builds before `md-bridge cat-to-prism` validates explicit-H 3D SDFs).

## 2. Autonomous GPU Topology Planning & Lifecycle Governance

- **Always run `md-gpu plan --workload <md|fep|mmpbsa|pmf|rest2|docking> --n-tasks <N> --json` first** so MolDarwin autonomously detects GPU count, free VRAM, utilization, CPU cores, and Blackwell `sm_120` architecture—computing optimal `slots_per_gpu` (e.g., 2 concurrent MD trajectories per 48–96 GB GPU), `omp_threads_per_job`, CPU-GPU pipeline overlap, and safe GROMACS/FEP/docking flags without manual tuning.
- Give each job one GPU lease owner. Use `md-gpu lease` for direct GPU commands and release the lease on completion. When `prism-runner` manages the lease, avoid reserving the same slots in `md-subagent`.
- Use `md-harness call prism capabilities` to select the interface. For a detached PRISM simulation, request `--execute-driver` and preserve the job ID and jobs directory. A successful launch with `status=running` still needs `md-harness call prism status JOB_ID` or `md-harness call prism wait JOB_ID` and a verified method readout before interpretation.
- Keep agent turns lean and high-leverage: use atomic tools (`md-sar triage`, batched SDF docking) rather than multi-turn ad-hoc boilerplate scripts, and never micromanage adaptive exploration with rigid fixed round counts.

## 3. Bounded Receipt Consumption (`<=3 KB`)

- For local script workflows, declare `workflow.require` and `workflow.outputs` before dispatch. Require an artifact for file deliveries. Set `workflow.native_report` to the expected owner report filename in that list. Preserve the owner's mandatory findings.
- For a sequence, apply `require` to every terminal branch. Keep a capable general fallback and gate specialized branches with `decision.requires`. Use only verified observations for these prerequisites. Always validate an optional `prepare_table` result in the original command.
- Compare one decision at a time against the same inputs and installed policy. Retain the independent final outcome, elapsed time and failed attempts. Do not credit a recovered delivery to the original choice.
- Every subagent returns a compact `md-subagent-receipt/1` JSON (`<=3072` bytes UTF-8) containing `role`, `run_id`, `status`, `summary`, `artifacts`, `metrics`, `warnings`, and `trace_path`.
- Record receipts and artifact SHA-256 hashes in `md-ledger` directly; open the full `trace_path` only when debugging a failure, warning, or cross-pillar conflict.

## 4. Arbitrating Conflicting Evidence (`md-verifier`)

When literature, docking/ADMET, and physics simulations disagree:

1. Preserve original measurements, methods, controls, scope, candidate IDs and source hashes. Keep incompatible observations separate.
2. Use `md-verifier resolve-disagreement` and `md-verifier challenge-consensus` to identify conflicts and common blind spots. Check for assay mismatch, protonation, metal coordination and drift. A simulation cannot replace experimental evidence.
3. Run `md-verifier audit-evidence` before delivery. Retain the independent verdict and include unresolved questions.

## 5. Return Physics RSI results to both specialists

Use one authoritative input per campaign. Prefer `md-evo physics-rsi --campaign CAMPAIGN --output-dir physics --json` for a completed campaign. For an isolated handoff substitute `--handoff feedback.json`, or use `--ledger-dir L` for a dedicated ledger. Keep campaign IDs distinct. Check the L0 review reasons before using any decision.

- L0 checks evidence and classifies support, falsification and unresolved results. L1 proposes recurring findings and playbook changes. Review them before applying any update.
- L2 produces tool rewards and router calibration from eligible observations. Check sample sufficiency and score conventions before supplying `--route-uncertainty --router-calibration physics/router_calibration.json` to `md-bridge cat-to-prism`. L3 evaluates proposed verifier changes. A report alone changes no installed policy.
- Send `physics/dmta_feedback.json` to both specialists. For multiple campaigns select only the matching file from `campaign_files`. Retain the full parent-to-source mapping, including vetoed candidates.
- Ask MolCat to run `md-harness call molcat init-cascade --prism-feedback FILE --output next.json --json`. Inspect exclusions and post-gate tie breaks. When `mmpbsa_scores` are available, compare `round2_retriage.mmpbsa_scored_ids` and the next run's `mmpbsa_selection` with the budget and scaffold caps. Resolve `incompatible_protocols` by separating the input cohorts. Validate the plan and verify the next run separately.
- Ask MolOrigin to run `md-harness call molorigin review-feedback BUNDLE --prism-feedback FILE --shortlist SHORTLIST.tsv --output queue.json`. Check counterevidence for positive signals, recheck reported support for negative signals and resolve unknown identities or protocols. Review the queue before changing any dossier.
