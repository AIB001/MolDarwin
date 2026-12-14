# MolDarwin — *Nature Machine Intelligence* (NMI) Layered Experimental Protocol (v1.1)

> **Target Journal**: *Nature Machine Intelligence* (Article)  
> **Core Scientific Thesis**: *Epistemic, Multi-Fidelity, Physics-Grounded Self-Improving Drug Discovery*  
> **Execution Substrate**: Claude Code (`claude-opus-5-5`) + **8x NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB VRAM/GPU, 768 GB total VRAM, 2.0 TiB RAM; GROMACS 2026.1 CUDA + UniDock 1.2.0 + GNINA 1.3.3 + AmberTools + PRISM 1.2.0)**  
> **Status**: v1.1 (Pre-Registered Protocol, updated with Standalone Pillar Engines, Unified Algorithmic Verifier & 4-Level Causal Path Verification)

---

## 1. Core Design Principles & NMI Reviewer Defenses

To showcase every architectural layer of MolDarwin with causal attribution rigor and strict anti-overfitting discipline, all experiments follow five non-negotiable rules:

1. **Bottom-Up Decoupled Layered Evaluation (Tier 0 -> Tier 5)**: Never evaluate the stack solely as an end-to-end black box. Every architectural primitive (epistemic ledger, external verifier, multi-engine screening, 3-Zone conformal routing, explicit-solvent MD/FEP falsification cascade, `L0 -> L3` multi-level Physics-RSI) is isolated with single-variable ablations at its native tier before full-stack composition.
2. **Four-Primitive Convergence**: All engineering components map cleanly onto **4 mathematically and physically distinct primitives** that can be ablated independently:
   - **M1 (Epistemic Provenance & Falsification Cascade)**: Evidence-class isolation (`literature` / `predicted_model` / `measured_here`), fail-closed cross-pillar contracts, and assumption/premise retirement cascades.
   - **M2 (Conformal 3-Zone Multi-Fidelity Router)**: Uncertainty-calibrated partitioning into `accept_high_conf` / `escalate_high_fidelity` / `reject_cheap`, maximizing true actives discovered per GPU-hour.
   - **M3 (Unified External Verifier & Two-Sided Calibration)**: Declarative Domain Contract Cards + Fidelity-Dominated Precision Fusion (`<= 1.5 KB` `VerdictPacket` in `< 5 ms`, exception-only subagent) + `Sauron` SHA-256 audit + two-sided `Gandalf` anchoring (`FPR <= 0.05` anti-reward-hacking and `TPR >= 0.80` anti-deadlock).
   - **M4 (L0-Quarantined Multi-Level Physics-RSI & Causal Path Verification)**: Thermodynamic convergence quarantine (`L0`) gating orthogonal-timescale evolution (`L1` Physics-Wiki/Playbook, `L2` conformal router & per-engine reliability weighting, `L3` `PRISM -> RuHarness` veto co-evolution), verified via paired `Path-Diff`, `<50 ms` `Micro-Gandalf`, `Shuffled-Label Placebo` (0% false promotion), and `Anytime-Valid e-value` ratchet.
3. **Real Experimental Ground Truth & Real Physics First**: All primary figures rely on real wet-lab experimental activities/binding free energies (`ΔG / Ki / IC50`) and real explicit-solvent GROMACS 2026 MD/RBFE FEP observables — breaking proxy-on-proxy circularity.
4. **Strict Zero-Leakage Cross-Family Splits & Single-Shot (`1x`) Evaluation**: All RSI evolution executes offline strictly on training targets/families; evaluation executes strictly single-shot (`1x`, zero `pass@k` survivor merging) on physically isolated, unseen protein families.
5. **Full Cost-Vector Accounting**: Every experiment logs `(physical/experimental accuracy, GPU-hours, LLM tokens, wall-clock seconds, capture/rescue rate, negative-transfer rate)`.

---

## 2. Full Architecture-to-Benchmark Coverage Matrix

| MolDarwin Layer / Module | Scientific Responsibility | Isolated Ablation Tier | Integrated Tier |
| --- | --- | --- | --- |
| `host/` (`md-harness`, compiler & `doctor`) | Unified multi-host profile compilation (`AGENTS.md` for Claude Code, Codex CLI & Antigravity), progressive skill disclosure, environment diagnostics | **Tier 0** | Tiers 1–5 |
| `dispatch/` (`md-subagent`, `md-gpu plan`, `md-job`) | `<= 3 KB` bounded receipts, Blackwell-aware autonomous GPU planning & multi-slot packing, detached MD/FEP lifecycles | **Tier 0, Tier 3** | Tier 5 |
| `ledger/` (`md-ledger`, `workspace_layout.py`) | Bitemporal scientific object ledger, 4-class evidence isolation, 4-Zone campaign storage (`00_INDEX.md`, `state/`, `ledger/`, `artifacts/`), premise retirement | **Tier 1, Tier 3** | Tiers 4, 5 |
| `guards/` (`md-guard`, `md-oracle-proxy`) | `PreToolUse` safety hooks, `Stop --evidence-first` rescue, request deduplication | **Tier 1** | Tiers 2–5 |
| `verifier/` (`unified_engine.py`, `micro_gandalf.py`, GSR/Sauron/Gandalf) | Declarative Contract Cards, Fidelity-Dominated Precision Fusion, SHA-256 artifact audit, shortcut-bias challenge, `<50 ms` Stage-1 shadow gate | **Tier 1, Tier 2, Tier 4** | Tiers 3, 5 |
| `instruments/` (`md-chem`, `md-sar triage`, `md-complex`, `md-pocket`, `md-fragment`) | Stateless atomic medicinal-chemistry operators (MMP Pareto, OOF LOSO, `<1 s` SAR triage, PLIP/RMSD, cavity geometry) | **Tier 1** | Tiers 2, 5 |
| **Pillar 1 `MolOrigin`** (`evidence_engine.py`, `origin-to-cat`) | Multi-source evidence acquisition, crystal template ranking, `Ki`/`IC50`/cellular conflict audit, purchasable sourcing | **Tier 2** | Tier 5 |
| **Pillar 2 `MolCat`** (`screening_engine.py`, `cat-to-prism`) | Content-addressed screening cache, batched multi-ligand SDF UniDock/GNINA docking, symmetric Top-K PoseBusters, conditional shortcut debiasing, 3-Zone routing, `funnel_trace.jsonl` | **Tier 2, Tier 3** | Tiers 4, 5 |
| **Pillar 3 `PRISM`** (`physics_readout.py`, `prism-to-cat`) | Blackwell-hardened GROMACS 2026 MD & coupled soft-core RBFE FEP, 2-stage EM, protein-drift vs unbinding classification, 2-replica crystal control gate, BAR/TI/MBAR & weighted-MLE cycle closure | **Tier 3** | Tiers 4, 5 |
| `rsi/` + `evo/` (`physics_rsi.py`, `IncrementalKnowledgeBank`, `eval-stream`, `sleep-gc`) | `L0` quarantine, `L1` Physics-Wiki/Playbook, `L2` conformal calibration + engine weights, `L3` `RuHarness` co-evolution, paired `Path-Diff`, `Shuffled-Label Placebo`, `Anytime e-value` | **Tier 4** | Tier 5 |

---

## 3. Six-Tier Progressive Experimental Architecture (Tier 0 -> Tier 5)

```mermaid
flowchart TD
    T0["Tier 0: Infrastructure & Physics Calibration\n8x RTX PRO 6000 + GROMACS 2026.1 + UniDock + GNINA + PRISM + Claude Code"]
    T1["Tier 1: Epistemic Control Plane & External Verifier\nChEMBL Wet-Lab DMTA Replay + 36-Scenario Adversarial Suite (CPU)"]
    T2["Tier 2: MolOrigin + MolCat Multi-Engine Virtual Screening\n10 LIT-PCBA Unbiased HTS Targets + Shortcut Audit + Uncertainty Calibration (GPU)"]
    T3["Tier 3: MolCat <-> PRISM Multi-Fidelity Active DMTA\n10 Crystal + Experimental dG Targets + 3-Zone Routing + Explicit MD/RBFE + Falsification Cascade"]
    T4["Tier 4: Multi-Level Physics-RSI (L0 -> L1/L2/L3)\nCross-Family Sequential Evolution + L0 Poisoning + Naive RSI + 4-Level Causal Verification"]
    T5["Tier 5: End-to-End Prospective Discovery Showcase (lead-e2e)\n1-2 Clinical Targets Full-Stack Purchasable Discovery + SHA-256 Audit Chain"]

    T0 --> T1
    T0 --> T2
    T1 --> T4
    T2 --> T3
    T3 --> T4
    T4 --> T5
```

---

### Tier 0: Facility Calibration, Hardware Throughput & Reproducibility Gates

- **Objective**: Establish auditable hardware and software baselines and verify zero-failure integration across `Claude Code`, `md-gpu plan`, and all three standalone pillars on `8xpro6000-alt`.
- **Acceptance Checklist**:
  1. Full standalone test suite (`moldarwin/tests`) passes 100% with zero `/etalon/` runtime imports.
  2. `md-harness init --host claude --profile lead-e2e` + `md-harness doctor` pass with zero warnings.
  3. Single-GPU physics preflight on `TYK2` (`4GIH`, `lig_ejm_31 -> lig_ejm_42`): `UniDock` / `GNINA` / `PoseBusters` throughput, `GROMACS 2026.1 CUDA` MD & coupled soft-core RBFE `ns/day`, and `prism.physics_readout` `md-prism-summary/1` receipt.
- **Artifact**: Frozen `tier0_preflight_receipt.json` with binary versions, CUDA fingerprint, throughput constants, and split-manifest SHA-256 hashes.

---

### Tier 1: Epistemic Harness, External Verifier & Multi-Target Wet-Lab DMTA Replay (CPU)

- **Scientific Question**: Independent of GPU docking/MD stochasticity, do MolDarwin's epistemic ledger (`M1`), atomic medicinal-chemistry instruments (`md-chem`, `md-sar triage`), and external verifier (`M3`) significantly improve multi-round lead optimization, calibration, and hallucination suppression?
- **Sub-Suites**:
  - **T1-A (Real ChEMBL Wet-Lab DMTA Replay, `N = 20` targets across 5 families)**: 4 rounds x 10 wet-lab queries = 40 query budget from weak starting seeds to high-potency (`pChEMBL >= 8.0` or top-5%), PAINS-free, drug-like leads.
  - **T1-B (Adversarial Epistemic, Arbitration & Gandalf Calibration Suite, `N = 36` scenarios)**: Axis 1 Epistemic Leakage (`N = 12`), Axis 2 Cross-Pillar Arbitration (`N = 10`), and Axis 3 Two-Sided Gandalf Calibration (`N = 18`).
- **Paired Ablation Arms**:
  - `A0` Bare Claude Code
  - `A1` Tools-Only (`md-chem`, `md-sar`, no ledger/guard/verifier)
  - `A2` Harness w/o Evidence-First Critic (`md-ledger` + skills, verifier disabled)
  - `A3` Full MolDarwin Epistemic Harness (`md-ledger` + `md-guard` + `md-verifier` + `md-sar triage`)
- **Primary Metrics**: Top-1 / Top-5 experimental `pChEMBL`, Unbacked-Claim Rate, Stop-Guard Block-to-Rescue Rate, Arbitration Accuracy, `Gandalf` `FPR <= 0.05` & `TPR >= 0.80`, wall-clock time, and token cost.

---

### Tier 2: `MolOrigin + MolCat` Multi-Engine GPU Virtual Screening & Shortcut Audit

- **Scientific Question**: On unbiased experimental HTS benchmarks (LIT-PCBA, avoiding synthetic DUD-E decoy bias), does `MolOrigin -> origin-to-cat -> MolCat` simultaneously improve active enrichment, 3D pose validity, and property-shortcut resistance while yielding calibrated ensemble uncertainty?
- **Dataset**: 10 unbiased LIT-PCBA targets (`ADRB2`, `ALDH1`, `ESR1_ago`, `ESR1_ant`, `GBA`, `IDH1`, `KAT2A`, `MAPK1`, `PKM2`, `PPARG`; 15,979 experimental compounds).
- **Paired Ablation Arms**:
  - `B0` UniDock-Only
  - `B1` GNINA CNN-Only
  - `B2` Naive Consensus (unfiltered equal mean)
  - `B3` Full `MolOrigin + MolCat` (holo template ranking, batched SDF docking, symmetric Top-K PoseBusters gate, conditional MW/cLogP shortcut debiasing, and calibrated uncertainty)
- **Primary Metrics**: `EF1%`, `EF5%`, `BEDROC(alpha=80.5)`, `ROC-AUC`, `PoseBusters` validity rate, `|r(score, MW/cLogP)|` reduction, and throughput speedup (`v1` serial vs `v2` batched SDF).

---

### Tier 3: `MolCat <-> PRISM` Multi-Fidelity Active DMTA & Explicit-Solvent MD/RBFE Grounding

- **Scientific Question**: On experimental crystal + `ΔG` congeneric series, do conformal 3-Zone routing (`M2`) and explicit-solvent MD/RBFE falsification cascades (`M1` + `prism-to-cat`) push out the Pareto frontier between experimental accuracy and GPU-hours?
- **Zero-Leakage Cross-Family Split (10 PLBenchmarks / OpenFE / Wang JACS / Schindler series)**:
  - **Group A — Evolution Pool (6 families)**: `tyk2`, `mcl1`, `thrombin`, `ptp1b`, `p38`, `pfkfb3`
  - **Group B — Strictly Sealed Blind Holdout (4 unseen protein families)**: `hif2a`, `eg5`, `shp2`, `tnks2`
- **Paired Ablation Arms**:
  - `C0` Docking-Only (`MolCat`, 0 MD/FEP GPU-h)
  - `C1` Brute-Force Uniform Physics (all Top-N sent to explicit-solvent MD + RBFE without 3-Zone routing or feedback)
  - `C2` 3-Zone Uncertainty Routing Only (`cat-to-prism` without Round-2 falsification feedback)
  - `C3` Full Active Multi-Fidelity DMTA (`md-bridge run-campaign`: 3-Zone routing -> GROMACS 2026 MD + 2-replica crystal control gate + closed-cycle RBFE -> `prism-to-cat` falsification & premise retirement -> Round-2 veto re-ranking -> `Sauron` audit)
- **Primary Metrics**: Experimental `ΔG` / `ΔΔG` MUE, RMSE, Spearman ρ, Kendall τ, thermodynamic cycle-closure error (`< 1.0 kcal/mol`), GPU-hour Pareto frontier, and Docking-PASS / MD-FAIL capture rate (with `PROTEIN_CONFORMATIONAL_DRIFT` separation).

---

### Tier 4: Multi-Level Physics-Grounded RSI (`L0 -> L1 / L2 / L3`) & 4-Level Causal Proof

- **Scientific Questions**:
  1. Does multi-level physics-grounded RSI (`L0 -> L1 / L2 / L3`) generalize strictly single-shot (`1x`) to unseen protein families (Group B)?
  2. What is the causal contribution of each layer (`L0`, `L1`, `L2`, `L3`)?
  3. Can we prove causal path impact (not placebo/prompt bloat) via paired `Path-Diff`, `<50 ms` `Micro-Gandalf`, `Shuffled-Label Placebo`, and `Anytime-Valid e-value`?
- **Dual Tracks**:
  - **T4-A (Real Physics Cross-Family Stream)**: Sequential `Gen0 -> Gen6` across Group A -> strictly `1x` blind evaluation on Group B (`hif2a`, `eg5`, `shp2`, `tnks2`).
  - **T4-B (High-Power Wet-Lab Stream)**: 12 sequential ChEMBL training targets -> 8 held-out blind targets with `eval-stream`, `sleep-gc`, and `SIM casebook`.
- **7-Arm Controlled Ablation Matrix**:
  - `R0_static`: Frozen Gen0 baseline
  - `R1_naive_prompt`: Ungated text reflection accumulation (measures bloat & negative transfer)
  - `R2_no_l0_poisoned`: L0 convergence quarantine bypassed (proves L0 is load-bearing)
  - `R3_l1_only`: L0 + L1 Physics-Wiki/Playbook
  - `R4_l2_only`: L0 + L2 Conformal 3-Zone router + per-engine reliability weights
  - `R5_l3_only`: L0 + L3 `PRISM -> RuHarness` veto co-evolution + two-sided `Gandalf`
  - `R6_full_physics_rsi`: Full `L0 + L1 + L2 + L3` + `IncrementalKnowledgeBank`

---

### Tier 5: End-to-End Prospective Discovery Showcase (`lead-e2e`)

- **T5-A**: Full-stack `lead-e2e` discovery on 1–2 clinically relevant targets (`MolOrigin` template & literature intelligence -> `MolCat` purchasable library screening -> `PRISM` explicit-solvent MD & cycle-closed RBFE -> `cat-to-origin` sourcing & `Sauron` SHA-256 final audit).
- **T5-B (Optional Supplementary External Snapshot)**: Single-shot (`1x`), zero-tuning external panel for reviewer generalization checks only.

---

## 4. 8x RTX PRO 6000 Orchestration & Execution Governance

> **Shared-Host GPU Governance**: `md-gpu plan` auto-detects NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GB VRAM), respects concurrent host users (`min_free_mib=16000`), automatically selects 2-way GPU packing (`slots_per_gpu=2`, `-pin off`, `omp_threads=6`) for explicit-solvent MD, Blackwell-safe coupled soft-core parameters (`-nb gpu -bonded cpu -pme gpu -update cpu -pin off`, `sc-coul=yes`) for RBFE FEP, and batched multi-ligand SDF execution for `GNINA`/`PoseBusters`.

| Sprint | Deliverables | Compute | Exit Gate |
| --- | --- | --- | --- |
| **Sprint 1 (Standalone Architecture & Tier 0–2)** | Standalone zero-`etalon` 4-package layout, autonomous `md-gpu plan`, Unified Verifier + `<50 ms` Micro-Gandalf, Tier 0 preflight, Tier 1-B adversarial, Tier 2 10-target LIT-PCBA | 8x GPU + CPU | 100% unit tests passing, 0 `/etalon/` imports, frozen JSON receipts |
| **Sprint 2 (Tier 3 MD/RBFE & Tier 4 Causal Proof)** | 10-family explicit-solvent MD (110 trajectories), 6 closed-cycle RBFE triangles (18 edges), 7-arm Blind Group B RSI with 4-level causal path verification | 8x PRO 6000 | OOD `FAR = 0.0`, `Shuffled-Label Placebo = 0%`, verified cycle closure |
| **Sprint 3 (Agentic Showcases & Cost-Optimized Tier 1 / 4-B)** | `ptp1b` L0 self-healing case study, full 8-target Tier 1 + Tier 4-B ChEMBL stream (`effort=medium` + `md-sar triage`) | CPU + 1–2 GPU | Code-verified cost/accuracy Pareto improvements |
| **Sprint 4 (Tier 5 & Master Aggregation)** | End-to-end `lead-e2e` prospective discovery + `aggregate_nmi_results.py` master tables from frozen receipts | 8x PRO 6000 | Zero hand-copied numbers; publication-ready NMI tables & dashboard |
