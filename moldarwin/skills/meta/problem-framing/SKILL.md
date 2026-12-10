---
name: problem-framing
description: Derive a problem-specific scientific model—metric algebra, proxy-vs-evaluator gaps, orthogonal search axes, and latency/budget physics—before acting.
---

# Problem Framing (Emergent Task Self-Modeling)

Rather than executing a fixed recipe, derive a concise **Task Physics Model** from the brief and workspace inputs before proposing molecules, rules, or coordinates:

## 1. Metric Algebra & Proxy-vs-Evaluator Gaps

- **Derive the exact scoring math**: Note what each gate mathematically rewards and penalizes (e.g., Jaccard `|A∩B|/|A∪B|` penalizes *both* missing and extra elements; symmetric recall/specificity gates under distribution shift demand balanced margins; 3D RMSD depends on alignment frame and unique substructure matching; signed hold tolerances define a feasible polytope).
- **Anticipate local-proxy divergence**: Identify upfront how a fast local check can disagree with an independent grader (in-sample fit vs out-of-fold refitting; ligand-only vs receptor-frame alignment; duplicate ring matches; stochastic sampling variance).

## 2. Orthogonal Degrees of Freedom & On-Demand Method Skill

- Partition the problem into independent levers before Experiment #1 (e.g., target biochemistry vs 3D cavity geometry; buried core/anchor vs linker/exit vector vs solvent-exposed property substituent).
- Read **only** the mounted method skill matching the active task (`2d-sar-modeling` for ligand-based classifiers, or `3d-structure-and-lead-design` for 3D pockets, scaffold hopping, lead optimization, or fragment design).

## 3. Budget, Wall-Time & Epistemic Hygiene

- Separate zero-cost deterministic checks from scarce evaluations, check deliverable schema and deadline upfront, and never confuse `predicted_model` or `literature` with `measured_here`.
