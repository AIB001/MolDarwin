# MolCat (Pillar 2: Standalone Declarative Screening & Multi-Engine GPU Docking Subsystem)

- **100% Standalone & Installable**: Self-contained `pyproject.toml`, `src/molcat/` (59 built-in plugins, declarative `cascade/` funnel, `chemistry/`, `backends/`, content-addressed `artifacts/`, and `ui/`), `tests/`, and the MolDarwin thin runner ([`runner.py`](runner.py)). Operates cleanly with zero `etalon/` runtime dependency.
- **MolDarwin Native Domain Engine ([`src/molcat/screening_engine.py`](src/molcat/screening_engine.py))**:
  - Content-addressed screening cache keyed on `(receptor_sha256, ligand_sha256, protocol_sha256)` for zero duplicate docking work.
  - Batched multi-ligand SDF `gnina --minimize` and batched PoseBusters validation contracts.
  - Symmetric Top-K PoseBusters tiering and conditional property-shortcut debiasing (activated only when `md-verifier` flags MW/cLogP shortcut bias).
  - L2 engine reliability weighting and conformal 3-Zone uncertainty routing.
  - Ranked rows and traces list actual finite contributors in `score_sources`. The report's `engine_coverage` counts single-source, fallback and partial rows. A finite generic `score` has no engine attribution. Missing all score inputs raises `ValueError`.
  - [Native review](src/molcat/evidence_contracts.py) and decision signals share a coverage check. When traces are included, their identities, zones and source attribution must match the ranked rows, independent of order. Legacy reports may omit traces. Coverage measures the availability of score inputs.
  - Evidence atoms include only explicitly observed boolean quality checks. Missing or null checks stay absent. Text and numeric stand-ins for flags are rejected. `review_details` returns only aggregate facts for the requested skills.
  - Per-molecule `funnel_trace.jsonl` emission (consumed by `md-verifier path-diff` for causal RSI path auditing) and `EvidenceAtom` emission directly into `UnifiedEpistemicVerifier`.
- **Install**: `pip install -e ./molcat`

`molcat audit-scores ROWS --json` reads a local JSON array of existing scores with unique `candidate_id` values and emits the native report on stdout. No backend jobs are launched.
