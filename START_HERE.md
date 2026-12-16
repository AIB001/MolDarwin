# MolDarwin (`mol-lab`) — Collaborator Start Guide

**Self-contained, zero-`etalon`-dependency autonomous scientific discovery OS** combining three complete deterministic pillar engines (`MolOrigin`, `MolCat`, `PRISM`) under one epistemic harness (`MolDarwin`: `M1` Provenance/Falsification, `M2` Conformal Multi-Fidelity Routing, `M3` Unified External Verifier & Micro-Gandalf, `M4` Multi-Level Physics-RSI).

> **Standalone Guarantee**: Every runtime module in `moldarwin/`, `molorigin/`, `molcat/`, and `prism/` is completely self-contained and installable (`pip install -e ./moldarwin ./molorigin ./molcat ./prism`). Removing `etalon/` does not affect any CLI, engine, or test.

For installation, host verification and launch, see the [Quick Start](README.md#quick-start). Use `moldarwin init ~/MolDarwin-projects/demo` to create an external dual-host workspace. Run `moldarwin start ~/MolDarwin-projects/demo` to open it.

---

## 1. Repository Map (30-Second Orientation)

| Directory | Role | Key Modules |
| :--- | :--- | :--- |
| **`moldarwin/`** | Epistemic Harness, GPU Planner, Unified Verifier, Meta-Evolution & RSI | `dispatch/gpu_lease.py` (`md-gpu plan`), `bridges/` (`cat-to-prism`, `prism-to-cat`), `verifier/unified_engine.py`, `verifier/micro_gandalf.py`, `evo/physics_rsi.py`, `ledger/workspace_layout.py`, `instruments/sar.py` (`md-sar triage`) |
| **`molorigin/`** | **Pillar 1**: Target Evidence, Crystal Templates & Sourcing (standalone `0.5.0`) | `src/molorigin/` (18 biomedical providers, 10 workflows, MCP server), `src/molorigin/evidence_engine.py` (crystal ranking, `Ki`/`IC50` conflict auditor, `EvidenceAtom` emitter), `runner.py` |
| **`molcat/`** | **Pillar 2**: Hierarchical Library Screening & Multi-Engine Docking (standalone `0.1.0`) | `src/molcat/` (59 plugins, declarative `cascade/` funnel, `chemistry/`, `backends/`, `artifacts/`), `src/molcat/screening_engine.py` (content-addressed cache, batched SDF, L2 weights, conditional shortcut debiasing, `funnel_trace.jsonl`), `runner.py` |
| **`prism/`** | **Pillar 3**: Explicit-Solvent MD & Alchemical RBFE FEP (standalone `1.2.0`) | `prism/` (system builder & GROMACS generator), `physics_readout.py` (Blackwell `sm_120` coupled soft-core FEP, 2-stage EM, protein-drift vs unbinding guard, BAR/TI/MBAR, cycle closure, 2-replica control gate), `runner.py` |
| **`benchmarks/`** | Layered NMI Experimental Suite (Tiers 1–5) & Master Aggregator | `NMI_EXPERIMENTAL_PROTOCOL.md`, `gpu_queue_scheduler.py`, `aggregate_nmi_results.py`, `tier1-epistemic-dmta/`, `tier2-virtual-screening/`, `tier3-physics-fep/`, `tier4-physics-rsi/`, `tier5-e2e-discovery/` |
| **`knowledge_bank/`** | Global Cross-Campaign Compound RSI Assets (versioned, rollback-safe) | `l0_quarantine.jsonl`, `l1_physics_wiki.json`, `l2_router_posteriors.json`, `l3_verifier_contracts/`, `lineage.jsonl` |

---

## 2. Three-Zone Physical Isolation & Unified `AGENTS.md`

- **Dev Repo (`mol-lab/` locally, `/data3/zx/mol-lab-vnext/` remotely)**: Source packages, unit tests, and developer `AGENTS.md`. Never create live agent workspaces inside the Dev Repo.
- **Evaluator Vault (`/data3/zx/mol-lab-vault/`)**: Frozen benchmark datasets (`datasets/`) and verified run receipts (`runs/LATEST_DASHBOARD.md`). Invisible to isolated discovery agents.
- **Isolated Runtime Sandboxes (`../mol-lab-sandboxes/` locally, `/data3/zx/mol-lab-sandboxes/` remotely)**: Sibling root where `md-harness init --host <claude|codex|both|antigravity> --profile lead-e2e --target <sandbox>` compiles the unified runtime `AGENTS.md` + `.claude`/`.agents` skills + `md-guard` Workspace Jail (`WORKSPACE_JAIL_ESCAPE_BLOCKED`).

### 4-Zone Campaign Storage Contract (Inside Each Sandbox Campaign)

Every discovery campaign follows one clean cold/hot storage layout (`md_harness.ledger.workspace_layout`):
- `00_INDEX.md` — Auto-refreshed 1-page dashboard (`<= 2 KB`) readable by humans and agents.
- `state/` — Hot working memory (`campaign_state.json`, `active_shortlist.jsonl`, `receipts/` `<= 3 KB`). Agents read ONLY here.
- `ledger/` — Immutable append-only provenance (`events.jsonl`, `artifacts.jsonl`, `verdicts/` `<= 1.5 KB` `VerdictPacket`s). Only L0-verified `ledger/` entries feed `knowledge_bank/`.
- `artifacts/` — Cold large files (`molorigin/`, `molcat/`, `prism/`). Never dumped raw into LLM context.

---

## 3. Quick Verification Commands

```bash
# 1. Verify standalone imports (zero etalon dependency) & full MolDarwin test suite
pytest -q moldarwin/tests

# 2. Autonomous hardware-adaptive GPU planning (Blackwell sm_120, 2-way MD packing, FEP flags)
md-gpu plan --workload md --n-tasks 16 --json
md-gpu plan --workload fep --n-tasks 6 --json

# 3. Unified O(E) Verifier (<5ms) & Stage-1 Micro-Gandalf (<50ms) & Causal Path-Diff
md-verifier verify-unified --atoms <atoms.json> --json
md-verifier path-diff --baseline-trace <gen0.jsonl> --evolved-trace <genk.jsonl> --json
md-verifier micro-gandalf --graph <gsr.json> --families tyk2 mcl1 --json
```
