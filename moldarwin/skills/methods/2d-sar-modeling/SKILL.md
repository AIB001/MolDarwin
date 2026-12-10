---
name: 2d-sar-modeling
description: Build unbiased, generalizable 2D pharmacophore and ligand-based classifiers from small multi-scaffold panels using true out-of-fold scaffold validation.
---

# 2D SAR Modeling

Use on demand when building a standalone 2D active/inactive classifier from labeled SMILES.

## 1. Anchor on True Out-of-Fold Refitted Scaffold CV

- Run `md-sar benchmark` (true out-of-fold refitted LOSO CV) and `md-sar contrast` first to establish an honest generalization baseline.
- Remember `md-sar validate`'s `scaffold_cv` re-scores a *fixed* rule and is optimistic whenever you inspected the panel to author it; only replace a benchmarked continuous model when your alternative beats it under **true refitted** scaffold CV.

## 2. Dual-Channel Objective Selection & Unbiased Thresholds

- Evaluate **both** candidate families strictly under nested out-of-fold refitted LOSO CV (`md-sar benchmark`): (a) sparse interpretable pharmacophore SMARTS / topological-pair rules, and (b) continuous regularized L2 / asymmetric pharmacophore-fingerprint models. Select the objective winner by `min(OOF recall, OOF specificity)`—never reject a clean structural motif a priori, and never adopt singleton-memorizing Boolean `if/elif` chains.
- **Specificity & decoy gate**: Calibrate the operating threshold strictly on out-of-fold scores to **maximize `min(OOF recall, OOF specificity)`** subject to generic-drug decoy specificity `>= 0.85` (decoy FP `<= 0.15`). Never push the threshold downward at the expense of specificity.
- Normalize inputs defensively inside the standalone script: strip salts (retain largest heavy-atom fragment), avoid protonation-fragile SMARTS, and return `False` cleanly on empty or invalid SMILES.
