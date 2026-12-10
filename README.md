# MolDarwin (vNext)

**MolDarwin** is a zero-mandatory-dependency (Python 3.10+ stdlib) thin scientific harness and multi-level physics-grounded evolving agent architecture for autonomous drug discovery (**DMTA**: Design–Make–Test–Analyze), uniting a lightweight Lead Exoskeleton (`md-harness`) with three specialist scientific pillars (`MolOrigin`, `MolCat`, `PRISM`) across **Claude Code**, **Codex CLI**, and **Antigravity**.

## Architecture Overview

| Directory | Role | Capabilities |
| :--- | :--- | :--- |
| `moldarwin/` | **Lead Thin Harness (`md-harness`)** | Content-addressed `WorkspaceLedger` (`ledger/`), transparent `PreToolUse` + bounded GSR `Stop` guards (`guards/`), parallel multi-host subagent launcher with `<= 3072`-byte receipts (`dispatch/`), cross-pillar contract bridges & 3-Zone conformal router (`bridges/`), stateless scientific instruments (`instruments/`), tri-host profile/plugin compiler (`host/`), and `L0 -> L3` physics-grounded RSI (`rsi/`, `evo/`). |
| `molorigin/` | **Pillar 1: MolOrigin** | Target evidence dossier compilation, literature bioactivity triage, crystal/apo template preparation, and purchasable library curation (`molorigin/runner.py`). |
| `molcat/` | **Pillar 2: MolCat** | Molecule standardization, multiparameter ADMET & hard-veto filtering, structure-based docking/interaction profiling, and lead optimization (`molcat/runner.py`). |
| `prism/` | **Pillar 3: PRISM** | GROMACS 2026 explicit-solvent MD & RBFE/FEP system building, V2000/V3000 SDF hygiene & dummy-mass GPU hardening, and pure-stdlib BAR/TI/cycle-closure physics readouts (`prism/runner.py`, `prism/physics_readout.py`). |

## Multi-Level Physics-Grounded RSI (`L0 -> L3`)

MolDarwin closes the loop from explicit-solvent physics back into outer-loop agent evolution without weight updates:

1. **L0 (Campaign & Artifact Ledger)**: Provenance-verified `PRISM -> MolCat` readout ingestion with crystal-control gates (`>= 2` converged replicas), BAR/TI hysteresis & overlap checks, and cycle-closure validation (`md-bridge run-campaign`).
2. **L1 (Episodic Memory & Autonomous Playbook Evolution)**: Cross-campaign `Physics Wiki` (`min_support >= 2`) and `VerMem`/`SIM`-verified playbook delta synthesis (`md-evo physics-rsi`).
3. **L2 (Routing & Executor Calibration)**: Split-conformal 3-Zone (`SKIP_PHYSICS` / `BOUNDARY_MD` / `FULL_FEP`) uncertainty router calibration (`md-router-calibration/1`), physics-backed UCB1 tool rewards, and online `EASE` executor behavioral profiling (`md-evo calibrate-executor`).
4. **L3 (Meta-Harness & Critic Co-Evolution)**: Upstream `RuHarness` `VETO_GATE` counterexample synthesis from systematic 2D-surrogate vs. 3D-FEP disagreements, verified against dynamic `Gandalf` true-positive/true-negative regression anchors.

## Quick Start

### 1. Validate Profiles, Domain Packs & Run Test Suite

```bash
cd moldarwin
PYTHONPATH=src python3 -m md_harness.host.cli doctor
PYTHONPATH=src pytest tests -q
```

### 2. Compile Into Claude Code, Codex CLI, or Antigravity Workspaces

```bash
# Antigravity workspace (.agents/skills, .agents/agents, .agents/hooks.json, AGENTS.md)
PYTHONPATH=moldarwin/src python3 -m md_harness.host.cli init \
  --host antigravity --profile lead-e2e --target /path/to/campaign_ws

# Codex CLI workspace (.agents/skills, .md_harness/hooks.json, AGENTS.md)
PYTHONPATH=moldarwin/src python3 -m md_harness.host.cli init \
  --host codex --profile lead-smdd --pack pack-lead-optimization --target /path/to/campaign_ws

# Claude Code workspace (.claude/skills, .claude/agents, .claude/settings.json, CLAUDE.md)
PYTHONPATH=moldarwin/src python3 -m md_harness.host.cli init \
  --host claude --profile lead-e2e --target /path/to/campaign_ws
```

### 3. Export as a Live-Toggleable Antigravity Plugin

```bash
PYTHONPATH=moldarwin/src python3 -m md_harness.host.cli export-plugin \
  --output-dir ~/.gemini/config/plugins/moldarwin \
  --profile lead-e2e
```

## License

Released under the terms in [LICENSE](LICENSE).
