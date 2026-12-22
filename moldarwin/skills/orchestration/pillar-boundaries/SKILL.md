---
name: pillar-boundaries
description: Start the first small-molecule screen here. An independent curator mixes lab parents, semi-decoys from at least two PRISM models and optional library compounds (>=50,000 unique parents after QC and deduplication). In a fresh ranker session, run MolCat blind on all of pool.csv. Use md-bridge freeze-screen for the global Top 20% or a tighter predeclared cutoff. Default offline gate is Recall@20% >= 50% of all registered lab parents, counting rejections and failures as misses. Preserve failed attempts.
---

# Pillar Boundaries

The Lead chooses specialists based on the scientific question and available evidence. Run `md-harness capabilities --json` to see the registered roles, mounted skills, commands and live inventories. Use `--role molorigin`, `--role molcat` or `--role prism` to query one. An unavailable command requires an environment check. A successful inventory still requires method-specific checks for local executables, assets, licenses and hardware.

## Round 1: blinded semi-decoy screen

Use this protocol for the first small-molecule library screen even with an active domain pack, not for a standalone simulation, dossier or review. If the pack lacks required tools, report the blocker; a pack-local shortlist cannot substitute for the screen. A retrieval hit is not a binding claim.

### Independent curator session (private)

1. Reserve the real lab panel before generation. Lock the target, endpoint policy, chemical-series split, permitted reference structures, parent identity policy, budget, generator mix, scoring columns, cascade and ranking rule. Predeclare the global top percentage (1-20, default 20) and minimum lab recall (50-100%, default 50%). Never use panel identities, labels or bound poses for generation, training, tuning, docking references or tie breaks.
2. Use MolOrigin for permitted target evidence and optional library inputs. Accept only QC-passed, pocket-conditioned PRISM contributions via `prism-to-cat --only-pass`. Keep models, seeds, QC failures, generation outputs and manifest hashes private. Semi-decoys are unlabeled competitors, not confirmed inactives.
3. Apply the same MolCat parent policy across sources. Merge duplicates, retain lab membership on collisions and stop if any lab parent cannot be registered. Require at least two PRISM models each contributing at least 1% of the final pool exclusively (500 each at 50,000). Report overlaps with the lab panel, library and other generators separately. Overlaps do not count toward these quotas.
4. Require at least 50,000 unique parents **in total** after QC and cross-source deduplication, before any screening gate. Never count poses, salts, retries or requested samples. Replenish in bounded batches or record the shortfall and stop. Shuffle and freeze the pool, pin the panel and pool hashes offline and release only `pool.csv` (`parent_id,smiles`, canonical parents). End the curator session here.

### Fresh ranker session (blind)

Start a new Lead session in a separate, isolated workspace with only `pool.csv`, approved target inputs and the locked protocol. Changing directories or delegating from a session that saw the panel or sources is not sufficient. Do not inherit transcripts, memory, ledgers, source maps, generator outputs, lab annotations or vault access. If exposed, stop and record the failed attempt.

For delegated round one use `md-subagent run --role molcat --task-type first_screen --pool pool.csv --pool-sha256 POOL_DIGEST --top-percent 20` with the approved host and task, substituting the locked cutoff. Require `scores.json`, optional `exits.jsonl`, and a verified freeze under `artifacts/molcat/round1` in the specialist workspace. Keep the process log separate from `funnel_trace.jsonl`. Link retries with `--retry-of PRIOR_RUN_ID` and a fresh run ID. Generic process success is not a first-screen result.

1. Run MolCat on the entire pool. Rebuild features and poses uniformly and retain per-stage evidence. Use complementary scores and budgeted PRISM checks on ambiguous survivors where justified; never require all-parent MD/FEP.
2. Combine all shards before ranking eligible parents. Set `K = floor(N * top_percent / 100)` using the entire registered pool before any gates, never survivors or individual shards. At 50,000 parents the default includes ranks 1 through 10,000. Require one outcome per parent: `selected`, `outside_top_k`, `rejected` or `failed`. Record the stage, tool and reason for every unscored exit.
3. Run `md-bridge freeze-screen --pool pool.csv --scores scores.json --exits exits.jsonl --top-percent 20 --output-dir artifacts/molcat/round1 --ledger-dir .md_harness/ledger --json` with the locked percentage. Omit `--exits` only for complete score coverage. Keep `shortlist.csv`, `funnel_trace.jsonl` and `receipt.json` together. Return their paths, coverage counts and trace digest in a bounded receipt. Leave recall pending.

### Independent offline grading and failed attempts

- Verify the pinned hashes and cutoff. Divide **lab parents ranked 1 through K** by **all distinct predeclared lab parents**. Rank K+1 and below, rejections and failures are misses. Pass only when this recall meets the locked minimum. With 100 lab parents the default requires at least 50 in the global Top 20%. Report every lab rank or exit, plus recall at the locked cutoff and at 20%, 10%, 5% and 1%. Never choose a threshold after grading. Keep labels, grades and RSI updates offline.
- Preserve every attempt in a separate directory, including misses, interruptions and failures before freeze. Keep the run ID, raw stage traces, artifact hashes and failure reasons for offline review. An incomplete run is not a graded screen. Never overwrite a failed attempt or credit a later rerun to round one.
- Use only development reviews for reflection. A passing retrieval grade is not a promotion: compare continuous recall on identical preregistered panels, cutoffs, splits and budgets. Require independent signed held-out admission for the exact playbook change.

## Specialist Capability Map

| Pillar (`subagent`) | Owns | Does NOT Own | Primary Handoff Output |
| --- | --- | --- | --- |
| **MolOrigin** (`sub-molorigin`) | Literature/DB dossiers, target-to-ligand evidence, aligned experimental mmCIF/PDB templates, analog/selectivity searches, shortlist sourcing, AF3 input prep and independent feedback review. | Library triage cascades, docking, de novo generation, MD/FEP, claiming DB hits are validated actives. | Reviewed target bundle, aligned structures, sourcing tables (`md-bridge origin-to-cat`). |
| **MolCat** (`sub-molcat`) | Intent-driven declarative screening cascades (`molcat init-cascade`: physchem, ring topology, QED/Ro5, structural alerts, ADMET, SA/SCScore/retrosynthesis), isolated GPU docking (Uni-Dock/KarmaDock/GNINA), diversity picking and feedback-aware repeat screens. | De novo molecule generation, GROMACS MD/FEP, fabricating 3D coordinates from 2D SMILES. | Content-addressed shortlist & validated 3D `md_system_input/v1` (`md-bridge cat-to-prism` or `cat-to-origin`). |
| **PRISM** (`sub-prism`) | Use `prism-runner capabilities` to inspect system builds, MD, FEP (standard or repex), MM/PBSA, PMF, REST2 and hydrogenated 3D generation. Native `prism` also handles membrane systems and PTMs. OpenMM/PLUMED use the Python API. | Unchecked 2D input, treating job launch or setup as a completed simulation, literature curation. | Job receipts, method-specific readouts with diagnostics, and hydrogenated `molecules_h/` outputs via `md-bridge prism-to-cat`. |

## Cross-Pillar Bridge Contracts (`md-bridge`)

Always validate artifacts and commit bi-temporal provenance (`--ledger-dir`) when crossing pillar boundaries:

- `md-bridge origin-to-cat --ledger-dir L`: converts a MolOrigin bundle into a deterministic MolCat input manifest, commits `literature` evidence, and soft-retires obsolete structures.
- `md-bridge cat-to-prism --route-uncertainty --ledger-dir L`: hard fail-closed preflight rejecting flat 2D (`z`-spread `< 1e-4` Å) and zero-explicit-H SDFs while splitting candidates via 3-Zone statistical uncertainty (`accept_high_conf`, `escalate_high_fidelity`, `reject_cheap`).
- Use `md-bridge prism-to-cat --summary prism_summary.json --output feedback.json --ledger-dir L` to preserve qualified MD/FEP evidence and diagnostics. Keep MM/PBSA scores, PMF profiles and REST2 sampling diagnostics distinct from binding verdicts. Return `feedback.json` to the Lead for review and dispatch. For generation runs, accept only hydrogenated `molecules_h/` outputs.
- `md-bridge cat-to-origin --ledger-dir L`: packages MolCat shortlists with SHA-256 digests for `molorigin source-sdf` make-vs-buy review.
- `md-bridge run-campaign`: rechecks supplied candidates against the current feedback and verifies the deliverable. Check `round2_retriage` before reporting results. A fresh MolCat execution needs its own run and module report.

## Epistemic Boundary Across Pillars

- **MolOrigin** rows enter `md-ledger` as `literature` evidence.
- **MolCat** docking/ADMET scores enter as `predicted_model` evidence.
- **PRISM** physics trajectories and FEP estimates enter as `measured_here` simulation evidence **only** alongside convergence diagnostics and version provenance.

## Choose a PRISM task

Ask the PRISM specialist to inspect `prism-runner capabilities --task TASK --json`. State the question, expected evidence and budget. Check equilibration in the selected driver. Request short MD (`pose-check`) first if stability is uncertain. Avoid duplicating relaxation already performed by a method.

- For a medium-cost pass after docking, use MM/PBSA. Choose `endpoint-score` for one equilibrated frame or `ensemble-score` for a short trajectory. Require comparable protocols. Use the resulting shortlist order to allocate more expensive follow-up work.
- Use `relative-affinity` for a mapped FEP pair. Preserve the reference and edge direction. Use `lambda-exchange` when exchange between compatible lambda windows is required.
- When relative FEP mapping is in doubt, ask PRISM for `affinity-alternative` with the actual mapping, path, reference and sampling conditions. A reliable mapping favors FEP. If mapping is unreliable, matched paths and comparable reference states allow PMF. Pause for review when these conditions are unresolved.
- Use `path-profile` for a PMF along a justified coordinate. Review window coverage and overlap. Use `enhanced-sampling` for REST2 conformational exploration and inspect replica mixing.
- A stable pose supports pose retention only. Endpoint scores, relative energy estimates, profiles and sampling diagnostics answer different questions. Preserve the method and its limits.
