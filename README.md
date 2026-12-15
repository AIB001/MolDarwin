# MolDarwin — Physics-Grounded Autonomous Drug Discovery OS

**MolDarwin** is a zero-mandatory-dependency (Python 3.10+ stdlib) thin epistemic harness and multi-level physics-grounded recursive self-improvement (**Physics-RSI**) architecture for autonomous computer-aided and AI-assisted drug discovery (**DMTA**: Design–Make–Test–Analyze). It unites a lightweight Lead Exoskeleton (`md-harness`) with three standalone scientific pillar engines (`MolOrigin`, `MolCat`, `PRISM`) across **Claude Code**, **Codex CLI**, and **Antigravity**.

> **Standalone & Epistemic Isolation Guarantee**: Every runtime module in `moldarwin/`, `molorigin/`, `molcat/`, and `prism/` is completely self-contained. Keep live discovery sandboxes and evaluation vaults outside this repository; `md-guard` enforces strict Workspace Jail isolation inside runtime campaigns.

For a 30-second collaborator orientation and verification commands, see [`START_HERE.md`](START_HERE.md). For deep architectural references, see [`MOLDARWIN_ARCHITECTURE_DESIGN.md`](moldarwin/docs/MOLDARWIN_ARCHITECTURE_DESIGN.md), [`PILLAR_REVIEW_MEMORY.md`](moldarwin/docs/PILLAR_REVIEW_MEMORY.md), and [`EXECUTION_MEMORY.md`](moldarwin/docs/EXECUTION_MEMORY.md).

---

## Architecture Overview

| Directory | Role | Capabilities |
| :--- | :--- | :--- |
| [`moldarwin/`](moldarwin/pyproject.toml) | **Thin Epistemic Harness (`md-harness`)** | Versioned scientific object ledger & 4-zone campaign layout (`ledger/`), transparent `PreToolUse` + bounded GSR `Stop` guards & Workspace Jail (`guards/`), hardware-adaptive GPU planner & bounded-receipt (`<= 3072` bytes) subagent dispatcher (`dispatch/`), fail-closed cross-pillar bridges & 3-Zone conformal router (`bridges/`), unified `O(E)` epistemic verifier & `<50 ms` Micro-Gandalf (`verifier/`), stateless medicinal-chemistry instruments (`instruments/`), tri-host compiler (`host/`), and multi-level `L0 -> L3` Physics-RSI (`rsi/`, `evo/`). |
| [`molorigin/`](molorigin/README.md) | [MolOrigin specialist](moldarwin/skills/pillars/molorigin/SKILL.md) | Source discovery, evidence dossiers, assay conflict review, experimental templates, compound sourcing and independent review of physics feedback. |
| [`molcat/`](molcat/README.md) | [MolCat specialist](moldarwin/skills/pillars/molcat/SKILL.md) | Registration, selectable filtering and prediction modules, docking, diversity selection, module execution evidence and feedback-aware repeat screens. |
| [`prism/`](prism/README.md) | [PRISM specialist](moldarwin/skills/pillars/prism/SKILL.md) | System preparation, MD, standard or replica-exchange FEP, MM/PBSA, PMF, REST2, diagnostics and molecular generation. Inspect the inventory for native CLI, Python and MCP capabilities. |
| [`benchmarks/`](benchmarks/README.md) | **Layered Evaluation Suite (Tiers 0–5)** | Decoupled evaluation covering epistemic governance, LIT-PCBA virtual screening, 12-family explicit-solvent MD & 21-window RBFE cycles, zero-wet-lab-leakage PRISM-empowered multi-round Physics-RSI (`6 Train -> 6 Blind`), real agent skill transfer (`n=6` unseen families), and unprompted production decision-trap verification ([`NMI_EXPERIMENTAL_PROTOCOL.md`](benchmarks/NMI_EXPERIMENTAL_PROTOCOL.md)). |
| [`scripts/`](scripts/) | **Deployment & Orchestration** | Standalone remote deployment ([`deploy_standalone_remote.sh`](scripts/deploy_standalone_remote.sh)), reboot-idempotent 8-GPU PRISM-RSI queue ([`run_prism_rsi_master_queue.sh`](scripts/run_prism_rsi_master_queue.sh)), pillar contract verifier ([`sync_pillar_contracts.py`](scripts/sync_pillar_contracts.py)), and dashboard builder ([`generate_collaborator_dashboard.py`](scripts/generate_collaborator_dashboard.py)). |

---

## Intermediate ranking and method choice

For a medium-cost comparison after docking, request matched PRISM MM/PBSA estimates. Use a single equilibrated frame or a short trajectory. The following commands replay existing comparable calculations in one workspace.

```bash
prism-runner readout --mmpbsa-dir A=DIR1 --mmpbsa-dir B=DIR2 --mmpbsa-protocol LABEL --output-dir OUT
md-bridge prism-to-cat --summary OUT/prism_summary.json --ledger-dir L --output feedback.json
molcat init-cascade --prism-feedback feedback.json --output next.json --json
```

Use registered parent IDs in place of A and B. Share a protocol label only for matching receptors, settings and sampling. The bridge takes the median of distinct PB reports per parent and withholds scores across incompatible protocols. Lower scores rank first among scored slots of equal priority. Existing exclusions, unscored slots and scaffold caps stay in force. Check `mmpbsa_selection` after executing the next cascade. These scores confer no binding verdict or tool reward.

Use `prism-runner capabilities --task affinity-alternative --json` for the decision criteria. Supply the actual mapping, path and reference conditions to select FEP, PMF or review. PMF can address a comparison with unreliable alchemical mapping if defensible physical paths and reference states are available. The readout separates well depth and barrier height. Neither alone is a relative binding free energy.

## Multi-Level Physics-Grounded RSI (`L0 -> L3`)

Run `md-harness capabilities --json` on the target installation. The Lead queries the three installed inventories independently. Use `--role prism` to restrict the query. A successful response describes registration. Check each specialist's prerequisites and actual execution evidence separately.

Use the [Lead dispatch guide](moldarwin/skills/orchestration/parallel-dispatch-and-arbitration/SKILL.md) and [method selection guide](moldarwin/skills/orchestration/pillar-boundaries/SKILL.md) to choose the next task. The example uses an existing verified campaign, the original MolOrigin bundle and the full parent-to-source mapping, including removed candidates.

```bash
md-evo physics-rsi --campaign CAMPAIGN --output-dir physics --json
molcat init-cascade --prism-feedback physics/dmta_feedback.json --output next.json --json
molorigin review-feedback BUNDLE --prism-feedback physics/dmta_feedback.json --shortlist SHORTLIST.tsv --output queue.json
```

For multiple campaigns, select the appropriate file from the index in `physics/dmta_feedback.json`. Use a separate run ID to execute a validated new cascade. A review queue leaves the source dossier unchanged.

1. L0 retains individual observations, checks provenance and quality, and separates supportive, adverse and unresolved evidence. A failed control, an inconclusive run or inconsistent repeats cannot earn a positive decision. MM/PBSA contributes intermediate scores, PMF provides path-specific evidence and REST2 provides sampling diagnostics.
2. L1 proposes reusable findings and playbook changes from recurring evidence. Persistence requires an explicit request.
3. L2 exports tool rewards and checks whether available score pairs support router calibration. Review the calibration before using it with `md-bridge cat-to-prism --route-uncertainty --router-calibration`.
4. L3 evaluates proposed verifier changes against regression anchors. Review the resulting graph before adoption.

---

## Verified Benchmark Highlights

All metrics below are code-verified via [`benchmarks/aggregate_nmi_results.py`](benchmarks/aggregate_nmi_results.py) from frozen vault receipts (zero synthetic metrics):

- **12-Family Explicit-Solvent MD Active Feedback (`Tier 3`)**: 128 real docked-pose GROMACS trajectories across 12 protein families (`6 Train` + `6 Blind Holdout`); MD directly falsified `25.7%` (`9/35`) of high-scoring cross-family decoys while upstream R2 vetoes saved **`68.0%` GPU-hours** (`82.09 h -> 26.29 h`).
- **12-Family 21-Window RBFE Cycles (`Tier 3`)**: 36 real GROMACS 2026 alchemical edges (`34/36` L0 passed, median cycle closure **`0.85 kcal/mol`**), with `audit_hybrid_topology_l0` catching genuine dummy-bridge/net-charge faults cleanly.
- **Zero-Wet-Lab-Leakage PRISM-Empowered Multi-Round RSI (`Tier 4`, `6 Train -> 6 Blind`)**: Calibrated purely from pairwise PRISM RBFE readouts (positive-only Bayesian prior shrinkage `prior_strength=0.015`, lifting pairwise ranking from `raw_rho = 0.2475` to **`spearman_rho = 0.4559`**), `R4_l2_only` achieved best blind OOD ranking (**`OOD rho = 0.5009`** vs. `R0_static 0.4521`, `R_proxy_only_rsi 0.4422`), with **`0/10` (`0.0%`)** Shuffled-Label Placebo false admissions while `R_proxy_only_rsi`, `R1_naive_prompt`, and `R2_no_l0_poisoned` were rejected by `<1 ms` Micro-Gandalf.
- **Cross-Model Real-Agent Compiled-Skill Transfer (`Tier 4`, `120` Paired Blind Runs: `6` Unseen Families × `2` Seeds × `2` Backbones `claude-opus-5` & `claude-sonnet-5`)**: Evaluated under strictly neutral workspace paths (`TARGET_B01..B06`), parent-RAM loopback RPC oracle (`0/120` bypass attempts, `0` decoys in Top-3, real explicit-solvent MD hits), and soft risk-escalation skill boundaries:
  - Monotonic multi-round PRISM-RSI gain: **`A0_gen0_base` (`0.923`) -> `A2_prism_early_gen2` (`0.814`) -> `A3_soft_gen6` (`0.775 kcal/mol` regret, `-10.748` Top-3 ΔG, `Hit@5 = 1.708`, lowest mean API cost `$1.43`)**.
  - **Soft-Risk vs. Rigid-Cutoff Single-Factor Ablation (`n=24` pairs)**: Replacing rigid cross-family numeric cutoffs (`A3_hard_gen6`, `1.032`) with soft MD-escalation boundaries (`A3_soft_gen6`, `0.775`) reduced regret by **`-0.257 kcal/mol`** (95% bootstrap CI `[-0.420, -0.107]`, `14W/5L/5T`, Wilcoxon **`p = 0.00549`**; `-35.3%` regret and `-36%` cost on `claude-sonnet-5`).
  - **PRISM-Empowered vs. Proxy-Only MoLRSI (`A1`, `0.995` — negative transfer on both backbones)**: `A3_soft_gen6` reduced regret by **`-0.220 kcal/mol`** (`-22.1%`, 95% bootstrap CI `[-0.418, -0.019]`, `15W/8L/1T`, `Hit@5 +17.1%`).
- **Neutral-Path Unprompted Production Decision-Trap Benchmark (`Tier 5`, `8` Scenarios × `3` Arms × `2` Backbones = `48` Runs)**: With zero priming tokens or resume metadata in paths/dossiers (5 silent physics traps + 3 clean controls), superficial execution-memory checks (`B_molrsi_exec_check`) induced **automation-bias failures** on `claude-sonnet-5` (**`62.5%` = `5/8`**, falling for 2/5 silent topology traps + 1 false alarm), whereas MolDarwin's deterministic physical L0 gate (`C_moldarwin_l0`) achieved **`100.0%` (`8/8`)** on both `claude-opus-5` and `claude-sonnet-5` while cutting `claude-sonnet-5` decision latency by **`32%`** (`109.2 s` vs. `160.9 s`) and cost by **`13%`**.
- **Wet-Lab ChEMBL DMTA Epistemic Control (`Tier 1`, `n=20` Targets / `80` `claude-opus-5` Runs + `32` `claude-sonnet-5` Runs)**: `A3_full_epistemic` achieved top mean potency on full `n=20` `claude-opus-5` (`9.604` vs. `A0 9.432`, `AUC 8.936`, `0.0%` unbacked claims; `+0.325 pChEMBL` on blind-8, 95% CI `[+0.033, +0.650]`).

---

## Quick Start

### 1. Validate Profiles, Pillar Contracts & Test Suite

```bash
python3 scripts/sync_pillar_contracts.py --check
PYTHONPATH=moldarwin/src:molorigin/src:molcat/src:prism:. pytest -q moldarwin/tests molorigin/tests molcat/tests prism/tests
PYTHONPATH=moldarwin/src python3 -m md_harness.host.cli doctor --json
```

### 2. Compile Into Antigravity, Codex CLI, or Claude Code Workspaces

```bash
# Antigravity workspace (.agents/skills, .agents/agents, .agents/hooks.json, AGENTS.md)
PYTHONPATH=moldarwin/src python3 -m md_harness.host.cli init \
  --host antigravity --profile lead-e2e --target /path/to/external_sandbox

# Codex CLI workspace (.agents/skills, .md_harness/hooks.json, AGENTS.md)
PYTHONPATH=moldarwin/src python3 -m md_harness.host.cli init \
  --host codex --profile lead-smdd --pack pack-lead-optimization --target /path/to/external_sandbox

# Claude Code workspace (.claude/skills, .claude/agents, .claude/settings.json, AGENTS.md)
PYTHONPATH=moldarwin/src python3 -m md_harness.host.cli init \
  --host claude --profile lead-e2e --target /path/to/external_sandbox
```

### 3. Export as a Live-Toggleable Antigravity Plugin

```bash
PYTHONPATH=moldarwin/src python3 -m md_harness.host.cli export-plugin \
  --output-dir ~/.gemini/config/plugins/moldarwin \
  --profile lead-e2e
```

## License

Released under the terms in [`LICENSE`](LICENSE).
