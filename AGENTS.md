# MolDarwin (`mol-lab`) — Development Repository Guide (`AGENTS.md`)

> **Zone**: **Development Repository (Dev Zone)** — for developing, testing, and packaging MolDarwin and its three standalone pillar engines.  
> **Hard Boundary**: NEVER create runtime discovery sandboxes, live campaign workspaces, or benchmark outputs inside this repository tree. Always run isolated agent campaigns in a separate sibling root (e.g., `../mol-lab-sandboxes/` locally or `/data3/zx/mol-lab-sandboxes/` on GPU hosts) where `md-harness init` compiles a dedicated runtime `AGENTS.md`.

---

## 1. Standalone Four-Package Layout (Zero `etalon/` Runtime Dependency)

| Package | Path | Role |
| --- | --- | --- |
| **`moldarwin`** (`md-harness`) | `moldarwin/src/md_harness/` | Epistemic ledger, 4-Zone campaign layout, PreToolUse/Stop guards & Workspace Jail, `md-gpu plan`, cross-pillar bridges, Unified Epistemic Verifier, `<50 ms` Micro-Gandalf, atomic instruments (`md-chem`, `md-sar`, `md-complex`, `md-pocket`, `md-fragment`), and Multi-Level Physics-RSI (`L0 -> L3`). |
| **`molorigin`** (`0.5.0`) | `molorigin/src/molorigin/` | Pillar 1: 18 biomedical data providers, 10 workflows, crystal template ranking, `Ki`/`IC50`/cellular conflict audit (`evidence_engine.py`), and bounded runner (`runner.py`). |
| **`molcat`** (`0.1.0`) | `molcat/src/molcat/` | Pillar 2: 59 screening plugins, cascade funnel, content-addressed cache, batched SDF docking, conditional shortcut debiasing, L2 routing, and `funnel_trace.jsonl` (`screening_engine.py`, `runner.py`). |
| **`prism`** (`1.2.0`) | `prism/prism/` & `prism/physics_readout.py` | Pillar 3: GROMACS 2026 system builder, Blackwell `sm_120`-hardened coupled soft-core RBFE FEP & explicit-solvent MD (`physics_readout.py`), protein-drift vs unbinding defense, 2-replica control gate, and BAR/TI/MBAR cycle closure. |

Supporting directories:
- `benchmarks/`: Decoupled Tiers 0–5 evaluation scripts and manifests (`NMI_EXPERIMENTAL_PROTOCOL.md`).
- `scripts/`: Standalone deployment (`deploy_standalone_remote.sh`) and dashboard generator (`generate_collaborator_dashboard.py`).
- `etalon/`: **Strictly read-only upstream reference** (NEVER modify or import at runtime).

---

## 2. Repository Engineering Invariants

1. **All-English Policy**: All `AGENTS.md`, `SKILL.md`, `README.md`, architecture docs, and code comments/docstrings outside read-only `etalon/` and `archive/` MUST be 100% English (zero CJK characters).
2. **Unified `AGENTS.md` Entry Contract**: `md-harness init` emits `AGENTS.md` across all hosts (`claude`, `codex`, `antigravity`). Never add stray `CLAUDE.md` files inside this repository.
3. **Strict Dev vs Sandbox Isolation**:
   - This root `AGENTS.md` governs **development** only.
   - Runtime agent workspaces MUST be created outside this repo via `md-harness init --host <claude|codex|antigravity> --profile <profile> --target <external_sandbox_dir>`.
   - Inside runtime sandboxes, `md-guard pre-tool` enforces **Workspace Jail** (`WORKSPACE_JAIL_ESCAPE_BLOCKED`) blocking escapes back into dev source repos or evaluator truth vaults.
4. **Core Hygiene & Lazy Dependencies**:
   - Zero benchmark-specific hardcoding inside `moldarwin/src/md_harness/` or `moldarwin/skills/`.
   - Zero top-level heavy scientific imports (`rdkit`, `numpy`, `scipy`, etc.) in `moldarwin/src/md_harness/instruments/*.py` (use lazy `importlib` loading).
   - Keep `etalon/` 100% untouched (`git -C etalon status` must remain clean).

---

## 3. Standard Verification Commands

```bash
# Run full unit + end-to-end standalone test suite
PYTHONPATH=moldarwin/src pytest -q moldarwin/tests

# Verify CLI doctor & hardware-adaptive GPU execution planner
md-harness doctor --json
md-gpu plan --workload md --n-tasks 16 --json

# Deploy standalone packages onto remote GPU host (zero /etalon/ imports)
bash scripts/deploy_standalone_remote.sh /data3/zx/mol-lab-vnext
```
