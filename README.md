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

## Blinded first screen

The default `lead-e2e` [screening protocol](moldarwin/skills/orchestration/pillar-boundaries/SKILL.md) requires **Recall@20% >= 50%**. With 50,000 distinct registered parents and 100 real lab parents, at least 50 of those 100 must rank in the first 10,000. Rejected and failed lab parents count as misses. A generated semi-decoy is an unlabeled competitor, not an experimentally confirmed negative. This is a retrieval test, not evidence of binding.

Lock both percentages before screening. `--top-percent` (integer 1-20) defines `K = floor(original_pool_size * top_percent / 100)` before any gates. Set it to 10 or 5 on both preparation and freeze for a tighter cutoff. `--min-lab-recall-percent` (integer 50-100) sets the minimum fraction of **all distinct registered lab parents** that must rank within K. The required hit count rounds up. Grading cannot override either threshold.

1. **Independent curator, outside the screening workspace.** Reserve the lab panel before generation. Use independent pocket inputs and verified PRISM checkpoints. Keep the generation manifests, hydrogenated files and QC records. Both CSVs need a `smiles` column. `--library` is optional; repeat `--generation-manifest` for additional batches. After QC and parent deduplication, require at least two PRISM models each contributing at least 1% of the entire pool exclusively (500 each at 50,000). Lab, library and cross-model overlaps do not count toward these quotas. This example is an exploratory screen:

```bash
md-rsi prepare-screen --lab lab.csv --library library.csv \
    --top-percent 20 --min-lab-recall-percent 50 \
    --generation-manifest generation/manifest.json --seed 42 --output-dir private --json
```

2. **Blind ranker.** Pin `panel_sha256` offline. Release only `pool.csv` and approved target inputs to a fresh external screening workspace. Run the [MolCat cascade](moldarwin/skills/pillars/molcat/SKILL.md) with `--id-column parent_id`. Combine shards into a JSON array of actual score rows (`candidate_id` = pool `parent_id`). Each parent without a score needs one early-exit JSONL row with `entity_id`, `stage`, `tool_used`, `decision` (`rejected` or `failed`) and `reason`. Omit `--exits` if all parents were scored.

```bash
molcat audit-scores rows.json --require-engine unidock_score \
    --require-engine gnina_cnn_affinity --json > scores.json
md-bridge freeze-screen --pool pool.csv --scores scores.json --exits exits.jsonl \
    --top-percent 20 --output-dir round1 --ledger-dir .md_harness/ledger --json
```

3. **Independent evaluator.** Pin `sha256.trace` from the freeze receipt before grading. Preserve `shortlist.csv`, `funnel_trace.jsonl` and `receipt.json` together. A successful grading command means evaluation completed; `passed` reports whether `lab_recall` meets the locked threshold. `recall_by_top_percent` also reports recall at 20%, 10%, 5% and 1% for diagnosis. Keep `grade_receipt.json`, `graded_trace.jsonl` and `episode.json` offline for both passes and failures. Use a new directory per attempt.

```bash
md-rsi grade-screen --panel private/panel.json --panel-sha256 "$PANEL_SHA256" \
    --screen-dir round1 --trace-sha256 "$TRACE_SHA256" --task-id "$TASK_ID" --output-dir review --json
md-rsi summarize-episodes review/ --json
```

Pin the actual scoring columns with repeated `--require-engine` flags. A partial score vector is logged as `failed` with the missing engines, not as a chemical rejection. An incomplete freeze records `screen_freeze_failed` in the specified ledger, not a graded miss. Compare methods on the same development panel with identical thresholds using `md-verifier path-diff --baseline-trace baseline/graded_trace.jsonl --evolved-trace candidate/graded_trace.jsonl --json`. Only lab retrieval changes count as help or harm. Keep held-out reviews unavailable during RSI development.

### Preregistering a paired screen

Use separate lab CSVs for `dev` and `held_out`, and a single private `parent_id,series_id,split` CSV covering both. Never split a chemical series between the two. Before generation, pin the budget digest and the PRISM dry-run manifests. Retain the original plans privately. The actual run must start after registration and match the planned request. Repeat the plan and manifest flags for multiple batches.

```bash
md-rsi preregister-screen --lab lab-dev.csv --library library.csv --seed 42 \
    --split dev --series-split series.csv --budget-sha256 "$BUDGET_SHA256" \
    --generation-plan plans/manifest.json --output-dir lock-dev --json

# After generation, use the preregistration_sha256 pinned by the curator.
md-rsi prepare-screen --lab lab-dev.csv --library library.csv --seed 42 \
    --preregistration lock-dev/preregistration.json --preregistration-sha256 "$LOCK_SHA256" \
    --generation-manifest generation/manifest.json --output-dir private-dev --json
```

The grade reports a size-only descriptor baseline for preregistered panels, a parent-level interval, enrichment and the uniform-random pass probability. Unregistered panels, panels with fewer than 20 lab parents or five lab series, and unreachable thresholds are exploratory. For example, 50 hits among 100 lab parents at the default cutoff meets the retrieval gate, but without preregistration the result is still ineligible for promotion.

An independent evaluator compares baseline and candidate on identical panels, thresholds and budgets; provide `--evidence baseline:<grade_receipt_sha256>` and `--evidence candidate:<grade_receipt_sha256>` per held-out pair. Production playbook updates require development evidence and a signed `--admission-receipt` for the exact proposed change. Keep `MD_RSI_SIGNING_KEY` out of ranker workspaces.

## Intermediate ranking and method choice

For network FEP, declare `prism-runner readout --anchor-ligand ID` with the directed edge inputs. An implicit reference gives diagnostic contrasts only. Review each leg's time drift, uncertainty, repeat identity and overlap separately from reverse measurements and cycle closure. A tree has no closure test. Do not reuse stale protocol artifacts or rescale historical estimates globally: reanalyze identified raw data with verified temperature and units. Build completion does not validate an endpoint.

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

### 1. Install and start a project

Install and sign in to [Codex CLI](https://developers.openai.com/codex/cli/) or [Claude Code](https://code.claude.com/docs/en/quickstart) separately. Use Python 3.11+ for all four packages. From the checkout on Linux, macOS or WSL, run the following commands.

```bash
python3.12 -m venv ~/.venvs/moldarwin
source ~/.venvs/moldarwin/bin/activate
python -m pip install ./moldarwin ./molorigin ./molcat ./prism

moldarwin init ~/MolDarwin-projects/demo
cd ~/MolDarwin-projects/demo
moldarwin doctor
moldarwin capabilities
moldarwin start
```

Use a project directory outside the source checkout. The default `lead-e2e` profile installs both hosts. With no directory argument, `init` and `start` use the current directory. For later sessions, activate the environment, enter the project and run `moldarwin start`. The launcher prefers Codex when both CLIs are installed. Use `moldarwin start --host claude` or `moldarwin start --host codex` to choose one explicitly. Pass host options after `--`.

Inspect project files before granting trust. In Codex, review the project and approve the two `md-guard` commands in [`/hooks`](https://developers.openai.com/codex/hooks/). Codex tracks project trust and hook approval separately. Keep the environment active so both hosts can find `md-guard`. Installation leaves your host authentication and trust settings alone.

### 2. Check host discovery

```bash
# Check both installed CLIs or just the one you use
moldarwin doctor --live
moldarwin doctor --live --host claude --json
moldarwin doctor --live --host codex --json
```

The ordinary doctor verifies the installation on disk. The live check queries local host binaries against isolated copies of the installed declarations. It omits credentials, unrelated project settings and custom hook commands. It checks the Lead entry, skills, agent definitions and hooks without starting a model turn, running a scientific job or approving hooks. Use `--host` if only one CLI is installed. A missing CLI or an absent declaration fails the selected probe. A Codex result of `requires_trust` describes the test copy. Review the real project's trust in Codex. A successful load leaves hook execution and real model delegation unverified.

| Project surface | Codex | Claude Code |
| --- | --- | --- |
| Lead instructions | `AGENTS.md` and an existing `AGENTS.override.md` | `.claude/CLAUDE.md` imports `@../AGENTS.md` |
| Skills | `.agents/skills/` | `.claude/skills/` |
| Native specialists | `.codex/agents/*.toml` | `.claude/agents/*.md` with skill bindings |
| PreToolUse and Stop | `.codex/hooks.json` | `.claude/settings.json` |

The default profile installs five Lead skills and four specialist skills shared by MolOrigin, MolCat and PRISM. The CLI also keeps Markdown definitions under `.agents/agents/` for `md-subagent` and the legacy Codex wrapper manifest under `.md_harness/`. `moldarwin capabilities` queries the three engines separately. Optional engines, models and simulation tools require their own dependencies.

### 3. Update or customize a workspace

Run `moldarwin init --host both` in an existing project after upgrading. Repeat any custom `--profile`, `--pack`, executor and transfer options you need. Selecting a single host replaces the active host set and removes obsolete managed files. Use `--host both` to keep both hosts.

Keep project instructions outside the marked MolDarwin section. Initialization preserves root `CLAUDE.md`, merges project hook groups, and backs up edits to managed files under `.md_harness/backups/`. Invalid settings or conflicting user-owned skill or agent files stop installation before the workspace is updated.

```bash
moldarwin init ~/MolDarwin-projects/optimization \
    --host codex --profile lead-smdd --pack pack-lead-optimization
md-harness init --host antigravity --profile lead-e2e --target ~/MolDarwin-projects/agy
```

The original `md-harness` CLI remains available. To validate the source checkout, run the following commands from the repository root.

```bash
python3 scripts/sync_pillar_contracts.py --check
PYTHONPATH=moldarwin/src:molorigin/src:molcat/src:prism:. pytest -q moldarwin/tests molorigin/tests molcat/tests prism/tests
```


### 4. Export as a Live-Toggleable Antigravity Plugin

```bash
PYTHONPATH=moldarwin/src python3 -m md_harness.host.cli export-plugin \
  --output-dir ~/.gemini/config/plugins/moldarwin \
  --profile lead-e2e
```

## License

Released under the terms in [`LICENSE`](LICENSE).
