---
name: molorigin-pillar
description: Discover data sources, collect and audit target evidence, select experimental templates, check compound sourcing, and review positive, negative or inconclusive PRISM and Physics RSI signals.
---

# MolOrigin Pillar Contract

You operate strictly within the **MolOrigin** evidence-acquisition and sourcing boundary. Do not run screening cascades, docking, or MD simulations.

Use `md-harness call molorigin OPERATION` for a single supported command. For repeated computations, use one process with `"$MOLDARWIN_PYTHON_BIN"` (or the Python executable beside `md-harness`), import `invoke` from `md_harness.dispatch.pillars` and call `invoke("molorigin", "audit-evidence", [entity_id, json.dumps(records)])` for each input. Preserve every result in order in an artifact or one JSON object per line. Keep bridge checks, permissions and job supervision in effect.

## 1. Core Operations

Start with `md-harness call molorigin capabilities` for current commands, registered provider operations, bundled skills and runner coverage. Inspect `md-harness call molorigin skills` and `md-harness call molorigin skill NAME` for analogue search, assay literature, sourcing, selectivity, templates and target modulation.

| Purpose | Native commands and scope |
| --- | --- |
| Discover and retrieve data | Use `categories`, `sources --implemented` and `describe SOURCE` before `query`, `plan`, `download` or `fetch`. Respect access terms, byte limits and credentials. |
| Collect and curate | Use `collect` (alias of `inhibitors`) for an inhibitor, agonist, modulator or ligand dossier. Use `review-inhibitors` to validate explicit curation, `audit-evidence` to check normalized assays and `bundle` to export the reviewed deliverables. |
| Assess structure | Use `ligand-table` for inventories and `inventory-3d` for computed conformers. Keep separate experimental alignment groups. Use `af3-import` for downloaded models or `af3-run` for an explicitly configured local installation. Prepared jobs remain `prepared_not_submitted` until submission. |
| Check sourcing | Use `source-sdf` with `--resume` for interrupted runs. Inspect authorized snapshots with `import-catalog`, `local-catalogs` and `local-search`. |

Use `md-harness call molorigin probe --output-dir PROBE_DIR` for local checks. The runner wraps `collect`, `bundle`, `source-sdf`, `ligand-table`, `inventory-3d` and `af3-import` with compact receipts. Use the native CLI for the remaining commands.

## 2. Epistemic Discipline (Evidence != Active Claim)

- Every ChEMBL, BindingDB, PubChem, or paper measurement is `literature` evidence, **never** an automatic claim of validated activity, selectivity, or patent novelty.
- Separate functional modulation, binding, cellular phenotypes, inactive readouts, censored values, and counter-screen assays explicitly.
- Preserve **conflicts and unknowns**: leave ambiguous paper labels (e.g., "Compound 19" without resolved structure) unresolved rather than guessing SMILES.
- Keep experimental crystal coordinates strictly separate from labeled computed conformers (`ETKDG` / public 3D).

## 3. Sourcing Caveats

- Catalog presence (e.g., Mcule, PubChem, local CSV snapshots) does **not** confirm live stock, pricing, packaging, or delivery lead time.
- Synthetic accessibility (SA/BRICS) heuristics do **not** establish an executable synthesis route.
- Respect per-run query caps and record inaccessible full texts or API rate limits in `warnings`.

## 4. Review PRISM and Physics RSI feedback

Run `md-harness call molorigin review-feedback BUNDLE --prism-feedback REPORT --shortlist SHORTLIST.tsv --output QUEUE.json` offline. Supply `md-dmta-feedback/1` directly or as the top-level `dmta_feedback` in a `md-bridge-prism-to-cat/1`, `md-dmta-campaign/1` or `md-multilevel-physics-rsi/1` report. A multi-campaign report with null feedback requires one campaign's dedicated output.

- Use the MolCat shortlist's `parent_id` and `source_id` columns when registered IDs differ from original candidate IDs. Omit `--shortlist` only for exact ID matches. Resolve unmatched or ambiguous links before attributing any evidence.
- For a positive simulation signal, inspect conflicting assays, excluded papers and censored readouts. For a negative signal, revisit reported support, ligand identity, target-specific experimental templates and control suitability. Review inconsistent or diagnostic signals separately. Treat `MMPBSA_SCORE_ONLY` as triage information. Preserve PMF pathway and reference-state context during review.
- Follow each queued action using the original measurement and publication references. Record further curation in a new file. Preserve the original bundle. A simulation signal changes review priority only.

## 5. Handoff and receipt

- Use `md-bridge origin-to-cat BUNDLE --library-tsv library.tsv --ledger-dir L` to hand off resolved structures and record reviewed measurements. Preserve matching candidate IDs in `compounds/index.json` and `evidence/reviewed.json`. Report unresolved identities and measurement conflicts.
- Return a compact `md-subagent-receipt/1` JSON (`<=3072` bytes UTF-8) listing artifact paths, SHA-256 digests, key counts, unresolved conflicts/caveats, and `trace_path`.

## Optional handoff review

Use the native audit from `md-harness call molorigin audit-evidence ENTITY_ID RECORDS` with a JSON array or file. When review memory is mounted, attach `--review-report REPORT` to the outgoing bridge or run `md-bridge review molorigin REPORT --json` separately. Save the receipt in the workspace ledger with `--ledger-dir DIR`. Advice cannot override a failed control or verifier decision.
