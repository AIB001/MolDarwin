---
name: offline-evolution-review
description: Offline asynchronous 3-track RSI evolution review protocol enforcing claim-vs-grader differential audits, skill-first/rule-of-three anti-bloat discipline, and blind single-shot held-out McNemar ratcheting.
---

# Offline Evolution Review (3-Track RSI Ratchet)

This skill is mounted **strictly offline and asynchronously** in `rsi-reviewer`. Never invoke or mount it during active benchmark or discovery episodes.

## 1. Inputs: Dev Traces vs Blind Held-Out Episodes

- Diagnose exclusively on `dev` episode bundles (`md-episode/1` + compressed trace summaries + `grade_receipt`); keep the blind held-out set physically unseen during diagnosis.
- Start every review with a **Claim-vs-Grader Differential Audit** (comparing what the agent claimed passed against what the grader measured) and cross-task failure clustering (`md-rsi summarize-episodes`).

### Blind retrieval episodes

- An independent curator runs `md-rsi prepare-screen --lab lab.csv --library library.csv --generation-manifest RUN/manifest.json --seed SEED --output-dir PRIVATE --json` outside the screening workspace. Both CSV inputs use `smiles`. Repeat `--generation-manifest` for additional batches. Require at least 50,000 distinct registered parents after deduplication and at least two PRISM models each contributing at least 1% exclusively. Pin `panel_sha256` before scoring. Release only `pool.csv` and permitted target inputs to the ranker.
- For paired comparisons run `md-rsi preregister-screen` before generation. Supply the lab CSV for one split, `--split dev` or `--split held_out`, a private `--series-split` CSV covering both, `--budget-sha256` and each PRISM dry-run `--generation-plan`. Pin the returned digest and pass `--preregistration` and `--preregistration-sha256` to `prepare-screen` with matching inputs and thresholds. Keep held-out labels inaccessible to reflection. Never promote from an exploratory run or a looser cutoff. Require paired grade digests and signed admission for the proposed mutation.
- After `md-bridge freeze-screen`, the independent evaluator checks the ledger and runs `md-rsi grade-screen --panel PRIVATE/panel.json --panel-sha256 PANEL_DIGEST --screen-dir ROUND1 --trace-sha256 TRACE_DIGEST --task-id TASK --output-dir REVIEW --json`. Never send the panel, grades or source mapping back to the live ranker.
- Use `md-rsi summarize-episodes REVIEW/episode.json` for both passed and failed attempts. Default gate: Recall@20% >= 50% of all registered lab parents, including vetoes and failures in the denominator. Only the predeclared cutoff and recall threshold determine `passed`. Inspect `grade_receipt.json` and `graded_trace.jsonl` on dev only: compare `recall_by_top_percent`, outside-cutoff ranks, vetoes and failures even within successful episodes. Use the same frozen panel and policy for `md-verifier path-diff`; `correct` denotes lab retrieval only. Never infer activity, inactivity or physics rewards from selection or source. Keep failed attempts separate from reruns.

### Physics evidence in frozen episodes

When a development episode includes PRISM outputs, inspect the stored L0 bundle and campaign-specific `dmta_feedback.json`. Check the identity mapping, per-repeat convergence and final vetoes against the original observations. Check that failed controls, diagnostic methods and inconsistent repeats stayed out of tool rewards. Verify both positive and negative outcomes against MolCat decisions and MolOrigin review tasks. Keep later manual interventions separate from measured results.

Use `md-evo physics-rsi --campaign CAMPAIGN --output-dir REVIEW_DIR --json` for offline replay on an isolated copy. Inspect L1 proposals, L2 calibration support and L3 regression anchors independently. Preserve the frozen pack and original inputs.

## 2. Three Tracks & Anti-Bloat Hierarchy (Skill-First, Tool-Last)

Classify every proposal into one track while enforcing strict anti-bloat discipline:

- **Track A — `code_instrument`**: fix verified deterministic bugs or measurement blind spots (`<= 40 LOC` per bugfix, unit-tested). Promote recurring scripts into deterministic SOP subcommands (`md-evo extract-sop`) only when AST-deduplicated patterns recur across multiple tasks within `MCP-GRANITE` parameter caps (`<= 6` args) and pass counterfactual `LOTS` attribution (`md-evo sleep-gc`).
- **Track B — `conditional_skill`**: distill failures into boundary-heavy `physics_wiki.json` (`md-evo wiki`) before mutating `playbook.json` (`md-evo evolve`, gated by mandatory `VerMem` and `SIM` `casebook.jsonl` pre-checks). Prefer falsifiable domain contracts (`< 35` lines) with zero benchmark/target names.
- **Track C — `boundary_hardening`**: co-evolve rubrics (`md-verifier evolve-rubric`) against false-pass escapes while verifying two-sided `Gandalf` anchor calibration (`md-verifier gandalf-eval`: `FPR <= 0.05` and `TPR >= 0.80` anti-deadlock floor), and probe weak boundaries via `md-evo sesa-challenge` & `md-evo eval-stream`.
- **Mandatory pruning**: audit and delete any prior rule, clamp, or unused code falsified by blind held-out runs before adding new lines, and promote `exploration` bullets to `exploitation` (`md-evo promote-pool`) only after held-out admission.

## 3. Single-Shot Blind Held-Out Ratchet (No Survivorship Bias)

- **Forbid cumulative failed-only merges**: never claim promotion by merging failed-only reruns onto previously passed dev episodes (`pass@k` survivorship inflation).
- Verify tests/linters (`pytest`, `ruff`, hygiene checks), then run **single-shot fresh paired evaluation** on blind held-out tasks (`md-rsi check-ratchet`) checking both pass-rate gain (`gain > loss`) and wall-time/cost ratio (`--max-cost-ratio`).
- Enforce fail-closed verdicts (`reject` on regression, unvalidated claims, or cost blowup; `defer` on neutral/underpowered; `admit` only on verified blind net gain or lossless cost win) and log every verdict with `md-rsi record-decision`.

## Native review memory

Use `md-rsi transfer` only in the offline reviewer environment. Start with independently adjudicated development reports. The `accumulate` action saves counts only. Validate a `propose` event once on fresh reviews. Publish only admitted skill identifiers through the host compiler. Use the exact `pillar_review` event payload and a new adjudication for feedback. A report-review improvement is evidence about review accuracy alone. Do not substitute it for an outcome evaluation.

## Execution memory

Use `md-rsi execution propose` on independently judged, paired episode exports with execution traces. Preserve the original tool bindings and input traits. Validate the frozen sequence on fresh pairs with `md-rsi execution validate`. Check task gains, losses, time ratio, false blocks and false passes separately. Install admitted procedures through the existing transfer bank. Use `md-rsi execution feedback` to attribute regressions against the parent. Keep the evaluation labels, task IDs and raw commands offline.

For local table transformations, use `md-rsi tool propose` on paired input and output artifacts. Validate exact outputs on separate tasks before installation. Submit receipts and corrections through `md-rsi tool feedback`. To evaluate a `route-` decision, pair complete sequence traces and judge the terminal delivery. Keep the rest of the plan fixed. Use `md-rsi execution history` to inspect retained contexts after a rollback.
