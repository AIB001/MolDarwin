# Benchmarks — MolDarwin Layered Evaluation Suite

This directory hosts the **five-tier progressive experimental suite**, fully decoupled from the thin harness ([`../moldarwin/`](../moldarwin/pyproject.toml)) and the three standalone pillar engines (`molorigin/`, `molcat/`, `prism/`).

For full experimental design, ablation arms, zero-leakage cross-family splits, and 8x RTX PRO 6000 compute scheduling, see [`NMI_EXPERIMENTAL_PROTOCOL.md`](NMI_EXPERIMENTAL_PROTOCOL.md). Use [`aggregate_nmi_results.py`](aggregate_nmi_results.py) to compile code-verified JSON summaries from frozen vault run receipts, and [`../scripts/run_prism_rsi_master_queue.sh`](../scripts/run_prism_rsi_master_queue.sh) for reboot-idempotent multi-GPU execution.

| Tier | Directory | Primary Scientific Objective | Key Scripts & Modules |
| --- | --- | --- | --- |
| **Tier 0** | Infrastructure & Physics Calibration | 8x RTX PRO 6000 + GROMACS 2026.1 + UniDock 1.2.0 + GNINA 1.3.3 + PRISM 1.2.0 preflight | `tier3-physics-fep/run_tier0_tyk2_smoke.py`, `md-harness doctor`, `md-gpu plan` |
| **Tier 1** | [`tier1-epistemic-dmta/`](tier1-epistemic-dmta/README.md) | Epistemic isolation, provenance ledger, external verifier, and multi-target wet-lab ChEMBL DMTA replay | `run_tier1_chembl_dmta.py`, `run_tier1b_adversarial_suite.py` |
| **Tier 2** | [`tier2-virtual-screening/`](tier2-virtual-screening/README.md) | Multi-engine GPU virtual screening enrichment, property-shortcut auditing, and uncertainty calibration (LIT-PCBA) | `run_tier2_litpcba_eval.py`, `rescore_tier2_litpcba_v2.py` |
| **Tier 3** | [`tier3-physics-fep/`](tier3-physics-fep/README.md) | 12-family explicit-solvent docked-pose MD active feedback (128 trajectories) and 12-family 21-window RBFE cycles (36 edges) with L0 topology/overlap/closure audits | `run_tier3_docked_feedback.py`, `run_tier3_rbfe_fep.py`, `run_tier3_active_dmta.py` |
| **Tier 4** | [`tier4-physics-rsi/`](tier4-physics-rsi/README.md) | **PRISM-Empowered Multi-Round Physics-RSI (`6 Train -> 6 Blind`, zero wet-lab labels in training)**: 8-arm `L0 -> L1 / L2 / L3` ablation, 4-level causal verification (`Path-Diff`, `Micro-Gandalf`, `Shuffled-Label Placebo`, `Anytime e-value`), and real-agent compiled-skill transfer (`n=6` unseen families × 4 arms) | `run_prism_empowered_rsi_benchmark.py`, `run_prism_skill_agent_eval.py`, `run_tier4b_open_llm_rsi.py` |
| **Tier 5** | [`tier5-e2e-discovery/`](tier5-e2e-discovery/README.md) | Unprompted production decision-trap benchmark (4 silent physics traps + 2 clean controls), blind physics self-healing, and end-to-end prospective discovery | `run_unprompted_decision_trap_benchmark.py`, `run_physics_self_healing_benchmark.py`, `run_tier5_shp2_e2e_showcase.py` |
