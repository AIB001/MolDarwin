---
name: falsification-and-delivery
description: Run an adversarial evaluator simulation on the final artifact—verifying every numeric claim by code and checking distribution-shift or stochastic failure modes—before delivering.
---

# Falsification and Delivery (Adversarial Evaluator Audit)

A candidate is only as strong as the hardest independent check it survives. Before finishing, run a brief **Adversarial Evaluator Audit** directly on the deliverable written to disk:

## 1. Verify Every Quantitative Claim by Code

- Never eyeball distances, counts, thresholds, or set overlaps—re-compute every constraint directly from the saved deliverable file (`solution.py`, `solution.csv`, `solution.smi`) using the exact mathematical definition implied by the brief.

## 2. Stress-Test the #1 Blind-Evaluation Failure Mode

- **2D classifiers**: Check true out-of-fold scaffold-refit balance (`min(recall, specificity)`), peripheral analog `perturbation_recall`, generic-drug decoy sanity, and malformed/salt inputs in an isolated directory (`md-sar validate`).
- **3D co-folded ligands**: Check full-ensemble metrics (top-confidence, median, pass fraction) under the exact interaction formula (Jaccard, not recall alone) or receptor pocket Cα alignment frame (`distinct_substructure_matches == 1`) at full evaluation sampling fidelity.
- **3D pocket points**: Verify exact distances to `pocket_center`, pairwise separations, steric clearance across homologous chains, and biochemical complementarity.

## 3. Anytime Valid Delivery

- Prioritize `measured_here` over `predicted_model`, `literature`, or `convention`; never claim an unmeasured gate holds.
- Write a schema-valid deliverable as soon as a qualified candidate exists and overwrite it only when new measured evidence strictly improves compliance or safety margin.
