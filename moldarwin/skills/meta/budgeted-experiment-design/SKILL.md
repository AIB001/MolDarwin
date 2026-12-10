---
name: budgeted-experiment-design
description: Adapt screening fidelity to measured wall-time physics, run counterfactual orthogonal experiments with falsification pivots, and stop cleanly on sufficient margin.
---

# Budgeted Experiment Design (Adaptive Counterfactual Loop)

Treat every costly evaluation as an information-maximizing experiment governed by measured latency, falsification triggers, and marginal Expected Value of Information (EVOI).

## 1. Measure-Then-Adapt Latency & Fidelity Physics

- Screen deterministic chemistry, alerts, similarity/MCS, and 3D steric clearance locally before spending evaluation budget.
- **Local script wall-clock guardrail**: Cap every local conformer generation, 3D alignment, or enumeration script at `<= 90s` wall time (and bound any 3D enumeration that could exceed `60s` via `--max-seconds` or candidate limits) so expensive evaluation budget is never starved by runaway local pre-screening.
- After Experiment #1, compute `feasible_calls ≈ remaining_wall_s / call_wall_s`. If full sampling fidelity on a large target threatens the deadline, adaptively use faster coarse screening (`num_samples=4–5`) for early exploration and reserve full evaluation fidelity (`num_samples=10`) to verify the finalist.
- Keep shell/CLI usage concise and purposeful—avoid repetitive tool churn or duplicate queries on identical inputs.

## 2. Orthogonal Probing, Falsification Pivots & Additive Combination

- Probe distinct orthogonal axes with `<= 1/3` of the initial budget so you observe per-axis gradients before committing.
- **Falsification pivot**: If 2 probes on the same axis/vector fail the same physical gate (e.g., repeated pose flip, zero progress on a `> 0.3` deficit, or repeating a failed substituent class), declare that axis falsified and **pivot to an orthogonal axis** instead of tweaking peripheral tails.
- **Additive combination**: When distinct orthogonal axes improve complementary endpoints (one wins objectives while drifting a hold gate, another fixes that hold gate), **combine them** (2-site or 3-site additivity via `md-chem mmp`) rather than continuing single-axis probes.

## 3. EVOI Stopping Rule

- Rank candidates factually by constraint margins (`md-chem scorecard`). Once a verified candidate clears ALL gates with clean ensemble or out-of-fold stability, **stop spending budget and wall time**—spend remaining calls only to fix a failing gate or shore up a genuinely fragile margin.
