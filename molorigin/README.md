# MolOrigin target evidence, experimental templates and sourcing

Install with `python -m pip install -e ./molorigin`. Run `molorigin capabilities` to list registered provider operations, native commands, bundled skills and the subset covered by the [runner](src/molorigin/runner.py). This offline inventory does not test remote availability. Use `molorigin-runner probe --output-dir PROBE_DIR` for local checks with `md-harness` installed. The optional `molorigin-mcp` server requires `molorigin[mcp]`. Its `molorigin_capabilities` tool shares the offline CLI inventory and groups tools by their access requirements.
- **MolDarwin Native Domain Engine ([`src/molorigin/evidence_engine.py`](src/molorigin/evidence_engine.py))**:
  - `rank_crystal_templates`: Ranks experimental structures by resolution, co-crystallized positive-control ligand, missing pocket residues, ligand similarity, and bridging waters while soft-retiring stale/apo templates.
  - `audit_assay_evidence`: Detects biochemical `Ki`/`Kd` vs cellular `IC50`/phenotypic assay conflicts and single-source amplification risks, emitting SHA-256 provenance-tagged `EvidenceAtom`s directly into `UnifiedEpistemicVerifier`.
  - `package_sourcing_receipt`: Produces SHA-256 verifiable in-stock catalog and make-vs-buy sourcing receipts.

## Review PRISM and Physics RSI signals

```bash
molorigin review-feedback BUNDLE --prism-feedback REPORT --shortlist SHORTLIST.tsv --output QUEUE.json
```

Use a reviewed MolOrigin bundle or a standalone `reviewed.json`. Supply `md-dmta-feedback/1` directly or in the top-level `dmta_feedback` field of a `md-bridge-prism-to-cat/1`, `md-dmta-campaign/1` or `md-multilevel-physics-rsi/1` report. For a multi-campaign report, provide the dedicated feedback for one campaign.

The optional MolCat TSV maps registered `parent_id` values to original `source_id` values. Without that file the command accepts only an exact candidate ID match. It reports ambiguous and missing links without guessing. Positive signals prioritize possible counterevidence. Negative signals prioritize the publications supporting the original claim. Contradictions and inconclusive results stay in review.

The command runs offline. It preserves censored measurements, carries out the native assay audit on exact, normalized potency values, and ranks templates linked by experimental alignments when a bundle is available. The resulting `molorigin-feedback-review/1` queue records input hashes and keeps the simulation evidence separate from literature. It creates a new output file and leaves the reviewed bundle unchanged.

## Native review

`molorigin audit-evidence ENTITY_ID RECORDS` reads a local JSON array of records for one entity and emits the native audit on stdout. This command does not open a provider client. Pass the JSON array inline or use its file path. For repeated local calls use `molorigin.offline_audit.invoke([entity_id, records])` with string arguments. The CLI and Python binding accept the same `--potency-boundary-pchembl` and `--conflict-spread-pchembl` options. Check the reported conflicts and evidence verdict even when the audit itself succeeded.

`audit_assay_evidence` links co-reported publication identifiers before counting independent sources. Its digest binds each cited value to its endpoint, source aliases and context. The `repeated_readout_count` field flags extra occurrences of the same cited value, endpoint and context for review. Every measurement still contributes to the summary because matching values can represent distinct observations.

Use `molorigin.evidence_contracts.inspect_report` for required findings and available signals. Pass the selected signals to `review_details(report, matched)` for aggregate counts without publication or entity identifiers.

The audit reports coverage separately for sources and assay contexts. A numeric row without a source raises `missing_source` and makes the aggregate ineligible for reuse, even if other rows have citations. The `uncited_record_count` field counts those rows. A missing context triggers the optional `context_missing` signal, even when the same report contains known contexts. The `missing_context_count` field preserves the size of that gap. A context conflict on either the summary or its evidence atom always requires review.
