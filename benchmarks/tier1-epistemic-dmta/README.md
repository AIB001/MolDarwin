# Tier 1 — Epistemic Harness, External Verifier & Multi-Target Wet-Lab DMTA Replay

- **Scope**: CPU-only, high-signal, high-statistical-power benchmark (`N = 20` real ChEMBL wet-lab medicinal chemistry projects + `N = 36` adversarial epistemic/arbitration/Gandalf calibration scenarios) isolating the causal value of the MolDarwin control plane (`md-ledger`, `md-guard --evidence-first`, `md-verifier` Unified/GSR/Sauron/Gandalf, `md-chem`, and `md-sar triage`).
- **Ablation Arms**: `A0` Bare Claude Code -> `A1` Tools-Only -> `A2` Harness w/o Evidence-First Critic -> `A3` Full Epistemic Harness.
- **Protocol**: See [`../NMI_EXPERIMENTAL_PROTOCOL.md`](../NMI_EXPERIMENTAL_PROTOCOL.md).
