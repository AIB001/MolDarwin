# MolOrigin (Pillar 1: Standalone Target Evidence, Crystal Template & Sourcing Subsystem)

- **100% Standalone & Installable**: Self-contained `pyproject.toml`, `src/molorigin/` (18 biomedical data providers including ChEMBL, RCSB PDB, UniProt, AlphaFold, PubChem, OpenTargets, EuropePMC, FDA, Patents, and Mcule + 10 standard workflows + native MCP server), `scripts/`, `skills/`, and the MolDarwin thin runner ([`runner.py`](runner.py)). Operates cleanly with zero `etalon/` runtime dependency.
- **MolDarwin Native Domain Engine ([`src/molorigin/evidence_engine.py`](src/molorigin/evidence_engine.py))**:
  - `rank_crystal_templates`: Ranks experimental structures by resolution, co-crystallized positive-control ligand, missing pocket residues, ligand similarity, and bridging waters while soft-retiring stale/apo templates.
  - `audit_assay_evidence`: Detects biochemical `Ki`/`Kd` vs cellular `IC50`/phenotypic assay conflicts and single-source amplification risks, emitting SHA-256 provenance-tagged `EvidenceAtom`s directly into `UnifiedEpistemicVerifier`.
  - `package_sourcing_receipt`: Produces SHA-256 verifiable in-stock catalog and make-vs-buy sourcing receipts.
- **Install**: `pip install -e ./molorigin`

## Native review

`molorigin audit-evidence ENTITY_ID RECORDS` reads a local JSON array of records for one entity and emits the native audit on stdout. This command does not open a provider client.

`audit_assay_evidence` links co-reported publication identifiers before counting independent sources. Its digest binds each cited value to its endpoint, source aliases and context. The `repeated_readout_count` field flags extra occurrences of the same cited value, endpoint and context for review. Every measurement still contributes to the summary because matching values can represent distinct observations.

Use `molorigin.evidence_contracts.inspect_report` for required findings and available signals. Pass the selected signals to `review_details(report, matched)` for aggregate counts without publication or entity identifiers.

The audit reports coverage separately for sources and assay contexts. A numeric row without a source raises `missing_source` and makes the aggregate ineligible for reuse, even if other rows have citations. The `uncited_record_count` field counts those rows. A missing context triggers the optional `context_missing` signal, even when the same report contains known contexts. The `missing_context_count` field preserves the size of that gap. A context conflict on either the summary or its evidence atom always requires review.
