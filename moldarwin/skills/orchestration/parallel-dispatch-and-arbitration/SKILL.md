---
name: parallel-dispatch-and-arbitration
description: Dispatch specialist subagents concurrently with isolated workspaces, consume bounded <=3 KB receipts, manage GPU leases, and arbitrate conflicting cross-pillar evidence.
---

# Parallel Dispatch and Arbitration

Use `md-subagent`, `md-gpu`, and `md-job` to parallelize independent discovery workstreams while keeping Lead context lean and evidence auditable.

## 1. When to Parallelize

Dispatch specialist subagents concurrently (`md-subagent run|batch --parallel`) when workstreams are genuinely independent:

- Orthogonal evidence gathering (e.g., `molorigin` retrieving crystal templates and counter-screen literature while `molcat` runs initial library sanitization/alert triage).
- Evaluating distinct chemical series or receptor conformations in isolated per-run workspaces.
- Preparing independent PRISM simulation setups while checking shortlist sourcing (`molorigin source-sdf`).

Do **not** parallelize dependent handoffs before upstream bridge validation passes (e.g., never launch PRISM builds before `md-bridge cat-to-prism` validates explicit-H 3D SDFs).

## 2. Autonomous GPU Topology Planning & Lifecycle Governance

- **Always run `md-gpu plan --workload <md|fep|docking> --n-tasks <N> --json` first** so MolDarwin autonomously detects GPU count, free VRAM, utilization, CPU cores, and Blackwell `sm_120` architecture—computing optimal `slots_per_gpu` (e.g., 2 concurrent MD trajectories per 48–96 GB GPU), `omp_threads_per_job`, CPU-GPU pipeline overlap, and safe GROMACS/FEP/docking flags without manual tuning.
- Allocate GPU slots via `md-gpu lease --slots-per-gpu auto --workload <md|fep|docking>` before launching GPU docking (`molcat`) or dynamics (`prism`), and release leases cleanly on completion.
- Run multi-hour PRISM MD/FEP drivers detached via `md-job launch|status|wait` so long compute never blocks or times out an interactive agent turn.
- Keep agent turns lean and high-leverage: use atomic tools (`md-sar triage`, batched SDF docking) rather than multi-turn ad-hoc boilerplate scripts, and never micromanage adaptive exploration with rigid fixed round counts.

## 3. Bounded Receipt Consumption (`<=3 KB`)

- For local script workflows, declare `workflow.require` and `workflow.outputs` before dispatch. Require an artifact for file deliveries. Set `workflow.native_report` to the expected owner report filename in that list. Preserve the owner's mandatory findings.
- For a sequence, apply `require` to every terminal branch. Keep a capable general fallback and gate specialized branches with `decision.requires`. Use only verified observations for these prerequisites. Always validate an optional `prepare_table` result in the original command.
- Compare one decision at a time against the same inputs and installed policy. Retain the independent final outcome, elapsed time and failed attempts. Do not credit a recovered delivery to the original choice.
- Every subagent returns a compact `md-subagent-receipt/1` JSON (`<=3072` bytes UTF-8) containing `role`, `run_id`, `status`, `summary`, `artifacts`, `metrics`, `warnings`, and `trace_path`.
- Record receipts and artifact SHA-256 hashes in `md-ledger` directly; open the full `trace_path` only when debugging a failure, warning, or cross-pillar conflict.

## 4. Arbitrating Conflicting Evidence (`md-verifier`)

When literature, docking/ADMET, and physics simulations disagree:

1. **Preserve the conflict**: never silently overwrite prior measurements or average incompatible scores across evidence classes.
2. **Rank by physical fidelity & provenance**: run `md-verifier resolve-disagreement` (converged `measured_here` FEP/MD > validated experimental crystal/assay provenance > `predicted_model` docking/ADMET > unreviewed `literature`) and `md-verifier challenge-consensus` to expose shared shortcut/literature/convergence blind spots.
3. **Inspect failure modes & cascade premises**: check protonation state, tautomer, metal coordination, pose drift, or assay mismatch; retire falsified premises in `md-ledger` so dependent hypotheses cascade cleanly.
4. **Verify final deliverables**: run `md-verifier audit-evidence` before concluding so every claimed metric carries a hash-verified disk/ledger evidence receipt.
