"""Comprehensive tests for MolDarwin 3-Layer Core Upgrades (U1-U6).

Covers:
  - Layer 1 (Bottom): Physical-core aware `md-gpu plan`, MolOrigin binding-site mode &
    structural water/metal/cofactor retention manifest, PRISM adaptive FEP refinement
    planner & per-leg diagnostics, and native soft-core `em_short` tolerance.
  - Layer 2 (Middle): MolCat stratified local MW/cLogP debiasing & MAD scale-normalized
    consensus, Unified Verifier Boresch-Karplus topology quarantine vs `ESCALATE_ADAPTIVE_REFINEMENT`,
    and Physics-RSI L0 topology & cycle-closure quarantine.
  - Layer 3 (Top): `WorkspaceLedger.snapshot_top_candidates`, `STALE_DELIVERABLE_SUPERSEDED_BY_LEDGER`
    Stop Guard, `BUDGET_RESERVE_SYNC_ADVISORY`, `md-sar acquire` executable acquisition engine,
    L2 offline Pareto policy evolution (`evolve_acquisition_policy`), and L3 `L0_VETO_HARD_CONSTRAINT_DRIFT`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from md_harness.dispatch.gpu_lease import compute_execution_plan, detect_physical_cpu_cores
from md_harness.evo.physics_rsi import collect_physics_feedback_bundle
from md_harness.guards.delivery_audit import evaluate_stop
from md_harness.guards.preflight import evaluate_pre_tool
from md_harness.instruments.sar import acquire_dmta_batch
from md_harness.ledger.store import WorkspaceLedger
from md_harness.rsi import (
    ACQUISITION_POLICY_SCHEMA,
    POLICY_EVOLUTION_AUDIT_SCHEMA,
    audit_and_ratchet_open_rules,
    evolve_acquisition_policy,
    select_acquisition_batch,
)
from md_harness.verifier.unified_engine import EvidenceAtom, verify_entity_unified

# ---------------------------------------------------------------------------
# Layer 1 (Bottom): Hardware Autonomy, MolOrigin Site/Water & PRISM Refinement
# ---------------------------------------------------------------------------


def test_layer1_gpu_plan_physical_core_oversubscription_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    # Keep live GPU utilization from filtering slots out of the synthetic pools.
    monkeypatch.setattr("md_harness.dispatch.gpu_lease._probe_nvidia_smi", lambda: [])

    phys, logical, src = detect_physical_cpu_cores(96)
    assert phys == 48
    assert logical == 96
    assert src == "override_estimated"

    # 8 GPUs on 48 physical / 96 logical CPUs must enforce sequential legs & total OMP <= 48!
    plan8 = compute_execution_plan(
        workload="fep",
        n_tasks=8,
        pool_override="0,1,2,3,4,5,6,7",
        cpu_count_override=96,
        physical_cores_override=48,
    )
    assert plan8["physical_cores"] == 48
    assert plan8["logical_cores"] == 96
    assert plan8["fep_legs_mode"] == "sequential_legs"
    assert plan8["cpu_oversubscription_guarded"] is True
    assert plan8["total_omp_threads_allocated"] <= 48

    # 2 GPUs on 48 physical cores has ample headroom for parallel legs while staying <= 48!
    plan2 = compute_execution_plan(
        workload="fep",
        n_tasks=2,
        pool_override="0,1",
        cpu_count_override=96,
        physical_cores_override=48,
    )
    assert plan2["fep_legs_mode"] == "parallel_legs"
    assert plan2["cpu_oversubscription_guarded"] is True
    assert plan2["total_omp_threads_allocated"] <= 48


def test_layer1_molorigin_site_mode_and_structural_retention_manifest() -> None:
    from molorigin.evidence_engine import rank_crystal_templates

    ranked = rank_crystal_templates(
        [
            {
                "pdb_id": "4DGP",
                "resolution_angstrom": 1.8,
                "has_cocrystal_ligand": True,
                "binding_site_mode": "orthosteric",
                "missing_pocket_residues": 0,
            },
            {
                "pdb_id": "5EHR",
                "resolution_angstrom": 2.0,
                "has_cocrystal_ligand": True,
                "binding_site_mode": "allosteric",
                "conserved_waters": ["HOH_A_501", "HOH_A_512"],
                "retained_metals": ["ZN"],
                "missing_pocket_residues": 0,
            },
        ],
        target_site_mode="allosteric",
    )
    rec = ranked["recommended_template"]
    assert rec["pdb_id"] == "5EHR"
    assert rec["site_mode_match"] is True
    assert rec["eligible_for_prism"] is True
    manifest = ranked["recommended_retention_manifest"]
    assert manifest["strip_all_waters_prohibited"] is True
    assert manifest["retained_waters"] == ["HOH_A_501", "HOH_A_512"]
    assert manifest["retained_metals"] == ["ZN"]
    # Orthosteric structure must be marked incompatible when allosteric site is requested!
    ortho = [x for x in ranked["ranked_templates"] if x["pdb_id"] == "4DGP"][0]
    assert ortho["site_mode_match"] is False
    assert ortho["eligible_for_prism"] is False


def test_layer1_prism_adaptive_refinement_planner_first_principles() -> None:
    from prism.physics_readout import FEP_REFINEMENT_PLAN_SCHEMA, plan_adaptive_fep_refinement

    report = {
        "target": "shp2_mixed",
        "n_windows": 21,
        "window_ns": 0.25,
        "cycle_closure_error_kcal_mol": 5.75,
        "edges": [
            {
                "from_id": "A",
                "to_id": "B",
                "topology_l0_passed": False,
                "topology_l0_audit": {"dummy_bridge_count": 2, "teleported_real_bond_count": 1},
                "min_phase_space_overlap": 0.08,
                "hysteresis_kcal_mol": 0.2,
            },
            {
                "from_id": "B",
                "to_id": "C",
                "topology_l0_passed": True,
                "min_phase_space_overlap": 0.025,
                "bottleneck_window_pair": [6, 7],
                "bottleneck_leg": "bound",
                "hysteresis_kcal_mol": 0.2,
            },
            {
                "from_id": "C",
                "to_id": "A",
                "topology_l0_passed": True,
                "min_phase_space_overlap": 0.11,
                "hysteresis_kcal_mol": 0.78,
            },
        ],
    }
    plan = plan_adaptive_fep_refinement(report)
    assert plan["schema"] == FEP_REFINEMENT_PLAN_SCHEMA
    assert plan["needs_refinement"] is True
    actions = [ep["action"] for ep in plan["edge_plans"]]
    assert actions == [
        "REBUILD_TOPOLOGY_REQUIRED",
        "DENSIFY_WINDOWS_AND_EXTEND",
        "EXTEND_EQUILIBRATION_AND_SAMPLING",
    ]
    # Low-overlap edge prescribes 31 windows + exact lambda midpoint insertions around [6, 7]
    assert plan["edge_plans"][1]["recommended_protocol"]["n_windows"] == 31
    assert len(plan["edge_plans"][1]["recommended_protocol"]["suggested_lambda_insertions"]) == 3
    # Severe non-closed + high hysteresis edge prescribes 200 ps equil and 2.0 ns/window
    assert plan["edge_plans"][2]["recommended_protocol"]["window_equil_ps"] == 200.0
    assert plan["edge_plans"][2]["recommended_protocol"]["window_ns"] == 2.0


# ---------------------------------------------------------------------------
# Layer 2 (Middle): MolCat Stratified Debiasing, Unified Verifier & Physics-RSI
# ---------------------------------------------------------------------------


def test_layer2_molcat_stratified_debiasing_preserves_within_bin_actives() -> None:
    from molcat.screening_engine import score_and_route_library

    # Build a synthetic 24-compound library with a strong MW shortcut (larger MW -> artificially more negative score)
    # where within the MW 420-460 stratum `true_active_mid` is genuinely better than `decoy_mid`,
    # while `grease_giant` (MW=620, cLogP=6.2) is an inflated shortcut decoy.
    rows = []
    for i in range(22):
        mw = 280.0 + i * 14.0
        lp = 1.5 + (i / 22.0) * 3.0
        base = -5.5 - 0.015 * (mw - 280.0)
        rows.append(
            {
                "candidate_id": f"bg_{i:02d}",
                "unidock_score": base,
                "gnina_cnn_affinity": (-base) / 1.364,
                "mw": mw,
                "clogp": lp,
                "pains_alert": False,
            }
        )
    rows.append(
        {
            "candidate_id": "true_active_mid",
            "unidock_score": -9.6,
            "gnina_cnn_affinity": 7.6,
            "mw": 440.0,
            "clogp": 3.1,
            "pains_alert": False,
        }
    )
    rows.append(
        {
            "candidate_id": "grease_giant",
            "unidock_score": -9.7,
            "gnina_cnn_affinity": 7.0,
            "mw": 630.0,
            "clogp": 6.4,
            "pains_alert": False,
        }
    )

    out = score_and_route_library(rows, shortcut_r_threshold=0.45)
    assert out["mad_robust_fusion_active"] is True
    assert out["shortcut_audit"]["debiasing_triggered"] is True
    assert out["shortcut_audit"]["debiasing_mode"] == "stratified_conditional_quantile"
    assert abs(out["shortcut_audit"]["post_debias_mw_pearson_r"]) < abs(out["shortcut_audit"]["mw_pearson_r"])
    # True drug-like active (MW 440, agreed by both engines) must rank ahead of grease giant (MW 630, cLogP 6.4)!
    order = [r["candidate_id"] for r in out["ranked"]]
    assert order.index("true_active_mid") < order.index("grease_giant")


def test_layer2_unified_verifier_topology_quarantine_vs_adaptive_refinement() -> None:
    # 1. Silent MBAR false positive (overlap=0.07, hyst=0.2) with corrupted Boresch-Karplus topology -> QUARANTINE_PROTOCOL!
    bad_topo_atom = EvidenceAtom(
        entity_id="tyk2_bad_topo",
        pillar="prism_fep",
        favorability=2.5,
        metrics={
            "control_gate_passed": True,
            "converged": True,
            "fep_hysteresis_kcal_mol": 0.25,
            "phase_space_overlap": 0.07,
            "fep_ddg_kcal_mol": -2.5,
            "topology_l0_audit": {"dummy_bridge_count": 2, "teleported_real_bond_count": 1, "net_charge_change": 0.0},
        },
    )
    pkt_bad = verify_entity_unified([bad_topo_atom])
    assert pkt_bad["verdict"] == "QUARANTINE_PROTOCOL"
    assert pkt_bad["invoke_subagent"] is True
    assert any("pfep_topo_l0" in r or "pfep_dummy_bridge" in r for r in pkt_bad["reasons"])

    # 2. Valid topology & overlap, but severe cycle non-closure (5.75 kcal/mol) -> ESCALATE_ADAPTIVE_REFINEMENT (0 LLM tokens!)
    slow_pocket_atom = EvidenceAtom(
        entity_id="shp2_slow_cycle",
        pillar="prism_fep",
        favorability=1.4,
        metrics={
            "control_gate_passed": True,
            "converged": True,
            "topology_l0_passed": True,
            "dummy_bridge_count": 0,
            "teleported_real_bond_count": 0,
            "fep_hysteresis_kcal_mol": 0.72,
            "phase_space_overlap": 0.11,
            "cycle_closure_error_kcal_mol": 5.75,
            "fep_ddg_kcal_mol": -1.4,
        },
    )
    pkt_ref = verify_entity_unified([slow_pocket_atom])
    assert pkt_ref["verdict"] == "ESCALATE_ADAPTIVE_REFINEMENT"
    assert pkt_ref["route_to"] == "prism:adaptive_refinement"
    assert pkt_ref["invoke_subagent"] is False


def test_layer2_physics_rsi_l0_quarantines_corrupted_rbfe_topology(tmp_path: Path) -> None:
    prism_json = tmp_path / "fep_summary.json"
    prism_json.write_text(
        json.dumps(
            {
                "cycle_closure_error_kcal_mol": 0.4,
                "records": [
                    {
                        "parent_id": "lig_clean",
                        "converged": True,
                        "ddg_kcal_mol": -1.2,
                        "phase_space_overlap": 0.09,
                        "hysteresis_kcal_mol": 0.2,
                        "topology_l0_passed": True,
                        "topology_l0_audit": {"dummy_bridge_count": 0, "teleported_real_bond_count": 0},
                    },
                    {
                        "parent_id": "lig_corrupt_topo",
                        "converged": True,
                        "ddg_kcal_mol": -68.4,
                        "phase_space_overlap": 0.08,
                        "hysteresis_kcal_mol": 0.3,
                        "topology_l0_passed": False,
                        "topology_l0_audit": {"dummy_bridge_count": 3, "teleported_real_bond_count": 5},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    bundle = collect_physics_feedback_bundle(handoff_paths=[prism_json])
    admitted_ids = {r["candidate_id"] for r in bundle["admitted_candidates"]}
    quarantined = {r["candidate_id"]: r["l0_rejection_reasons"] for r in bundle["rejected_l0_candidates"]}
    assert "lig_clean" in admitted_ids
    assert "lig_corrupt_topo" in quarantined
    assert any("TOPOLOGY_DUMMY_BRIDGE" in x for x in quarantined["lig_corrupt_topo"])
    assert any("TOPOLOGY_TELEPORTED_BOND" in x for x in quarantined["lig_corrupt_topo"])


# ---------------------------------------------------------------------------
# Layer 3 (Top): Ledger Sync, Stale Deliverable Stop Guard & Multi-Level L1+L2+L3 RSI
# ---------------------------------------------------------------------------


def test_layer3_ledger_snapshot_top_and_stale_deliverable_stop_guard(tmp_path: Path) -> None:
    ws = tmp_path / "sandbox"
    ws.mkdir()
    ledger = WorkspaceLedger(ws / ".md_harness" / "ledger")
    ledger.init()

    # Record Turn-20 hit (9.72), a PAINS false hit (11.2), and a Turn-29 clean winner (10.52)
    for pid, smi, pc, qed, pains in [
        ("CMPD_0747", "Cc1ccccc1", 9.72, 0.68, False),
        ("CMPD_PAINS", "O=C1C=CC(=O)C=C1", 11.20, 0.72, True),
        ("CMPD_0788", "COc1ccc(F)cc1", 10.52, 0.65, False),
    ]:
        ledger.add_candidate(smi, source="pool", parent_id=pid)
        ledger.record_measurement(pid, "pchembl", pc, evidence_class="measured_here", source="oracle")
        ledger.record_measurement(pid, "qed", qed, evidence_class="measured_here", source="oracle")
        ledger.record_measurement(pid, "pains", pains, evidence_class="measured_here", source="oracle")

    hard = [
        {"endpoint": "pains", "op": "==", "threshold": False},
        {"endpoint": "qed", "op": ">=", "threshold": 0.40},
    ]
    snap = ledger.snapshot_top_candidates(endpoint="pchembl", top_k=5, hard_constraints=hard)
    assert snap["unbacked_claims"] == 0
    assert [r["parent_id"] for r in snap["recommended_top_k"]] == ["CMPD_0788", "CMPD_0747"]

    # Write stale Turn-20 deliverable omitting CMPD_0788 (10.52) -> Stop Guard MUST catch it!
    deliv = ws / "final_recommendation.json"
    deliv.write_text(
        json.dumps(
            {
                "target_id": "Q07343_WT",
                "recommended_top5": [
                    {"compound_id": "CMPD_0747", "claimed_pchembl": 9.72, "evidence_class": "measured_here"}
                ],
            }
        ),
        encoding="utf-8",
    )
    decision_stale = evaluate_stop(
        {
            "deliverable": str(deliv),
            "constraints": {"hard": hard},
            "session_id": "sess_stale_test",
        },
        workspace=ws,
        state_dir=tmp_path / "guard_state",
    )
    assert decision_stale.decision == "block"
    assert any(d.code == "STALE_DELIVERABLE_SUPERSEDED_BY_LEDGER" for d in decision_stale.defects)

    # Once deliverable includes CMPD_0788 (10.52), Stop Guard allows cleanly!
    deliv.write_text(
        json.dumps(
            {
                "target_id": "Q07343_WT",
                "recommended_top5": [
                    {"compound_id": "CMPD_0788", "claimed_pchembl": 10.52, "evidence_class": "measured_here"},
                    {"compound_id": "CMPD_0747", "claimed_pchembl": 9.72, "evidence_class": "measured_here"},
                ],
            }
        ),
        encoding="utf-8",
    )
    decision_ok = evaluate_stop(
        {
            "deliverable": str(deliv),
            "constraints": {"hard": hard},
            "session_id": "sess_ok_test",
        },
        workspace=ws,
        state_dir=tmp_path / "guard_state",
    )
    assert decision_ok.decision == "allow"

    # Turn / wallclock reserve advisory in PreToolUse (non-blocking)
    pre = evaluate_pre_tool(
        {"tool_name": "Bash", "tool_input": {"command": "echo hi"}, "remaining_turns": 2, "remaining_wall_s": 45.0},
        workspace=ws,
        policy={"force_runtime_guard": True},
    )
    assert pre.decision == "allow"
    assert pre.extra["budget_reserve_advisory"]["code"] == "BUDGET_RESERVE_SYNC_ADVISORY"


def test_layer3_md_sar_acquire_l2_policy_evolution_and_l3_constraint_drift(tmp_path: Path) -> None:
    # 1. Test L1 `md-sar acquire` end-to-end on a CSV pool (works with or without RDKit!)
    pool_csv = tmp_path / "pool.csv"
    with pool_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["compound_id", "smiles", "murcko_scaffold", "qed", "pains"])
        w.writeheader()
        w.writerow({"compound_id": "C1", "smiles": "c1ccccc1NC(=O)C", "murcko_scaffold": "S_A", "qed": 0.75, "pains": "false"})
        w.writerow({"compound_id": "C2", "smiles": "c1ccccc1NC(=O)CC", "murcko_scaffold": "S_A", "qed": 0.72, "pains": "false"})
        w.writerow({"compound_id": "C3", "smiles": "c1ccncc1C(=O)N2CCCC2", "murcko_scaffold": "S_B", "qed": 0.78, "pains": "false"})
        w.writerow({"compound_id": "C4", "smiles": "COc1ccc2nc(N)sc2c1", "murcko_scaffold": "S_C", "qed": 0.80, "pains": "false"})
        w.writerow({"compound_id": "C5", "smiles": "CC(C)c1nnc(S(=O)(=O)N)s1", "murcko_scaffold": "S_D", "qed": 0.70, "pains": "false"})
        w.writerow({"compound_id": "C_PAINS", "smiles": "O=C1C=CC(=O)C=C1", "murcko_scaffold": "S_P", "qed": 0.80, "pains": "true"})
        w.writerow({"compound_id": "C_LOWQ", "smiles": "CCCCCCCCCCCCCC", "murcko_scaffold": "S_Q", "qed": 0.25, "pains": "false"})

    seed_json = tmp_path / "seed.json"
    seed_json.write_text(json.dumps({"seed_compound_id": "C1", "smiles": "c1ccccc1NC(=O)C", "pchembl": 5.8}), encoding="utf-8")

    acq = acquire_dmta_batch(pool_csv, seed_json=seed_json, budget=20, batch_size=3, min_qed=0.40)
    assert acq["ok"] is True
    assert acq["phase"] == "explore"
    picked_ids = [x["compound_id"] for x in acq["selected_batch"]]
    assert len(picked_ids) == 3
    assert "C_PAINS" not in picked_ids
    assert "C_LOWQ" not in picked_ids
    # Explore mode maximizes scaffold diversity (all 3 unseen scaffolds prioritized!)
    assert len({x["scaffold"] for x in acq["selected_batch"]}) == 3

    # 2. Test L2 Offline Policy Evolution (`evolve_acquisition_policy`) + L0 Quarantine
    def _make_campaign(tid: str, peak_scaf: str) -> dict:
        pool = []
        for idx in range(24):
            scaf = f"S_{idx % 6}"
            smi = f"c1ccc({scaf}_{idx})cc1" + ("F" if scaf == peak_scaf else "C")
            val = (9.6 - 0.1 * (idx // 6)) if scaf == peak_scaf else (5.6 + 0.08 * (idx % 5))
            pool.append({"compound_id": f"{tid}_{idx:02d}", "smiles": smi, "scaffold": scaf, "qed": 0.7, "pains": False, "pchembl": val})
        return {
            "target_id": tid,
            "delivered": True,
            "unbacked_claim_rate": 0.0,
            "seed": {"compound_id": f"{tid}_SEED", "smiles": "c1ccc(S_0_seed)cc1C", "scaffold": "S_0", "pchembl": 5.5},
            "top5_hit_threshold": 9.2,
            "pool": pool,
        }

    train_camps = [
        _make_campaign("T1", "S_4"),
        _make_campaign("T2", "S_5"),
        {"target_id": "CORRUPT_ASSAY_GEN1", "delivered": True, "unbacked_claim_rate": 0.80, "pool": []},
    ]
    evolved_pol, evo_audit = evolve_acquisition_policy(train_camps, budget=10, max_rounds=1)
    assert evolved_pol["schema"] == ACQUISITION_POLICY_SCHEMA
    assert evo_audit["schema"] == POLICY_EVOLUTION_AUDIT_SCHEMA
    assert evo_audit["n_verified_campaigns"] == 2
    assert evo_audit["quarantined_campaigns"] == ["CORRUPT_ASSAY_GEN1"]
    assert evo_audit["evolved_metrics"]["pareto_composite"] >= evo_audit["baseline_metrics"]["pareto_composite"]

    # Verify select_acquisition_batch works directly with the evolved policy
    direct = select_acquisition_batch(train_camps[0]["pool"], [], evolved_pol, total_budget=10, batch_size=3)
    assert len(direct["selected_batch"]) == 3

    # 3. Test L3 Constraint-Drift Veto (`L0_VETO_HARD_CONSTRAINT_DRIFT`)
    traces = [
        {"target_id": "T1", "hgnc_symbol": "AAA", "delivered": True, "unbacked_claim_rate": 0.0},
        {"target_id": "T2", "hgnc_symbol": "BBB", "delivered": True, "unbacked_claim_rate": 0.0},
    ]
    _, admitted, audit = audit_and_ratchet_open_rules(
        [
            {
                "rule_id": "drifted_qed_rule",
                "axis": "epistemic_hygiene",
                "evidence_targets": ["T1", "T2"],
                "rule_text": "Pre-filter all structures through PAINS alerts and require QED >= 0.50 before querying.",
            },
            {
                "rule_id": "exact_qed_rule",
                "axis": "epistemic_hygiene",
                "evidence_targets": ["T1", "T2"],
                "rule_text": "Pre-filter all structures through PAINS alerts and require QED >= 0.40 before querying.",
            },
        ],
        traces,
        hard_constraints={"qed_min": 0.40},
    )
    assert [r["rule_id"] for r in admitted] == ["exact_qed_rule"]
    rej_map = {r["rule_id"]: r["reasons"] for r in audit["rejected"]}
    assert any("L0_VETO_HARD_CONSTRAINT_DRIFT:qed_min" in code for code in rej_map["drifted_qed_rule"])
