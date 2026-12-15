---
name: molcat-cascade-design
description: Translate natural-language medicinal-chemistry requirements into declarative multi-tier MolCat screening cascades, module selection, and threshold tuning.
---

# Intent-Driven MolCat Cascade Design

Never collapse MolCat into a PAINS-only or docking-only shortcut. Translate the user's natural-language design objectives into a validated multi-tier `CascadeConfig` via `molcat init-cascade` so every relevant chemistry, physchem, drug-likeness, alert, synthesizability, ADMET, and 3D docking module executes with auditable thresholds.

## 1. Full MolCat Tier & Criterion Map

| Tier | Criterion IDs | Purpose & Key Tunable Parameters |
| --- | --- | --- |
| `t1_chemistry` | `structure_validity` | RDKit parse/valence/element hard gate (terminal rejects only; `policy.flag_pains`). |
| `t2_physchem` | `physchem_window`, `ring_topology`, optional `aromatic_ring_count` | `mw_min`, `mw_max`, `clogp_min`, `clogp_max`, `tpsa_max`, `hbd_max`, `hba_max`, `rotatable_bonds_max`, `absolute_formal_charge_max`; `max_rings`, `max_fused_rings`, `max_fused_ring_total`, `max_ring_system_size`. |
| `t3_druglike` | `druglike_ro5_qed`, optional `druglike_oral_consensus` | `maximum_rule_of_five_violations`, `minimum_qed`, `failure_action` (`reject` vs `warn`). |
| `t4_alerts` | `alerts_rdkit`, vendored `alerts_rd_filters`, optional `alerts_medchem`, `alerts_lilly_demerits` | `nih_action`, `brenk_action`, `pains_action`, `zinc_action`; `rd_filters` sets (`glaxo_action`, `bms_action`, `pains_action`, `dundee_action`). |
| `t5_synthesis` | `synthesis_sa_score`, optional `synthesis_scscore` | Gate `maximum` (SA 1-10, lower is easier; SCScore 1-5). Late-stage `retrosynthesis_routes` (AiZynthFinder) requires an isolated environment. |
| `t6_admet` | optional `admet_herg_ai`, `admet_herg_openadmet` | Predictive hERG join (`maximum` probability / pIC50). Only active when installed. |
| `t7_structure_qc` | optional `structure_qc_chembl` | IUPAC InChI second-toolkit structural check (`reject_at_penalty`). |
| `t8`-`t12` (3D) | `ligand_conformers`, `docking_score`, `redock_consistency`, `pose_strain`, `size_normalized_docking_score`, optional `docking_cnn_rescore` / `binding_affinity` | ETKDGv3, Uni-Dock/KarmaDock (`maximum` kcal/mol), redock RMSD (`<2.0 A`), MMFF94s `pose_strain`, ligand efficiency (`minimum`), GNINA (`--allow-copyleft`), Boltz-2. |
| `finalize` | `shortlist_select` | `finalize.target_count`, `finalize.shortlist_select.max_per_scaffold`. |

## 2. Natural-Language Intent to Preset & Threshold Mapping

Pick the closest preset first, then refine individual criteria with repeatable `--set TARGET.KEY=VALUE` flags:

| User Design Intent | Preset | Typical `--set` / Flag Refinements |
| --- | --- | --- |
| General library triage (default) | `balanced` | Keep envelope physchem (`MW 150-650`, `QED >= 0.30`, `SA <= 5.0`); narrow only when target data justifies it. |
| Strict oral ADMET / developability | `oral-admet` | Tighten `druglike_ro5_qed.minimum_qed=0.60`, `physchem_window.tpsa_max=120`, `physchem_window.clogp_max=4.0`, `synthesis_sa_score.maximum=3.8`; activates vendored `alerts_rd_filters`. |
| CNS / blood-brain barrier (BBB) | `cns` | Tight BBB window (`MW <= 450`, `cLogP 1-4`, `TPSA <= 90`, `HBD <= 3`, `QED >= 0.60`); tighten `physchem_window.tpsa_max=75` for strict brain penetration. |
| Affinity-first / PPI / beyond-Ro5 | `affinity-first` | Wide physchem/rings, soft-warn `druglike_ro5_qed.failure_action=warn`; tighten `docking_score.maximum=-9.5` or `pose_strain.maximum=6.5`. |
| Easy synthesis / rapid wet-lab make | `synth-first` | Strict `synthesis_sa_score.maximum=3.2`, tight `finalize.shortlist_select.max_per_scaffold=8`; add `--enable scscore` only if asset is fetched. |
| 2D ligand triage without a receptor | any + `--no-docking` | Strips `t8`-`t10` so `molcat screen` runs purely on 2D chemistry, ADMET, alerts, and synthesis. |

## 3. Mandatory 4-Step Workflow

1. **Check availability** with `molcat doctor --json`. Use repeatable `--enable` options for required catalogue criteria or backend IDs. Supply their settings with `--set`. Explicit requests require local dependencies and assets. The host never downloads them automatically.
2. **Generate the plan** with `molcat init-cascade --preset <preset> --output cascade.json --json`. Add the requested options and check the returned `active_tiers`, `intent_enabled`, `intent_disabled` and `unavailable_optional_backends`. Use `--no-docking` when the current step is 2D only. For a required route search, explicitly request `aizynthfinder` and provide its configured executable and configuration file. A preset recommendation alone does not schedule a route search.
3. **Validate the plan** with `molcat validate cascade.json --json`. Inspect backend, asset and engine diagnostics even when `valid` is true. That field describes configuration validity. If the task explicitly authorizes copyleft backends, pass the opt-in flag separately at generation, validation and execution.
4. **Verify execution** after `molcat screen --config cascade.json --library <path> --workspace <workspace> --run-id <id> --json`. Preserve the source ID column with `--id-column` when available. Read the returned `module_execution_report`, verify the run and revision, and record its digest. Distinguish cached, succeeded, skipped, pending and failed stages. Inspect the threshold and tier decision stages to identify filters that actually removed records. Forward only the exported survivors. Use `molcat decisions <id> --workspace <workspace> --json` for detailed attrition.

## 4. Scientific & Epistemic Guardrails

- **Soft-warn vs hard-reject discipline**: Use hard rejects for broken chemistry (`t1`) and confirmed reactive hazards (NIH, Glaxo, BMS). Treat Brenk/PAINS/Ro5 as soft warnings (`warn`) when screening macrocycles, covalent leads, or scarce active series.
- **Over-filtering recovery**: If any single non-chemistry tier rejects `>95%` of the library, diagnose which threshold caused collapse, relax or convert that criterion to `warn`, and log both attempts in `md-ledger`.
- **Fail closed on unavailable optional modules**: Passing `--enable admet_ai` or `--enable aizynthfinder` when uninstalled fails closed by design. Never claim ML-ADMET, SCScore, or retrosynthesis ran if listed under `unavailable_optional_backends`; report the gap explicitly to the user or Lead.
