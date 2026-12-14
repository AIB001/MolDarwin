"""Tests for independent Evidence-First External Critic (`md_harness.verifier`)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from md_harness.ledger.store import WorkspaceLedger
from md_harness.verifier import (
    ASSAY_CONTEXT_CONFLICT,
    CONSENSUS_CHALLENGE_SCHEMA,
    DEFAULT_GANDALF_ANCHORS,
    DISAGREEMENT_SCHEMA,
    EVIDENCE_RECEIPT_SCHEMA,
    EXTRA_CONTACTS_PENALTY,
    GANDALF_REPORT_SCHEMA,
    GSR_GRAPH_SCHEMA,
    GSR_VERDICT_SCHEMA,
    HYSTERESIS_EXCEEDED,
    KINETIC_TRAP_RISK,
    META_EVAL_SCHEMA,
    MISSING_CONVERGENCE_DIAGNOSTICS,
    PAINS_AGGREGATOR_FLAG,
    PHASE_SPACE_COLLAPSE,
    PROPERTY_SHORTCUT_BIAS,
    RUHARNESS_SCHEMA,
    SINGLE_SOURCE_AMPLIFICATION,
    UNBACKED_CLAIM,
    audit_deliverable_evidence,
    build_default_scientific_gsr_graph,
    challenge_consensus,
    compile_gsr_graph,
    compile_scorecard_rules_to_gsr,
    compute_asymmetric_verifier_metrics,
    evaluate_gandalf_anchors,
    evaluate_gsr_graph,
    evolve_rubric_ruharness,
    resolve_disagreement,
    verify_evidence_receipt,
)
from md_harness.verifier.cli import main as verifier_cli_main


def _sample_gsr_spec() -> dict:
    return {
        "schema": GSR_GRAPH_SCHEMA,
        "rubric_id": "lead_eval_v1",
        "nodes": [
            {
                "id": "veto_decoy_spec",
                "kind": "VETO_GATE",
                "metric": "decoy_specificity",
                "op": ">=",
                "threshold": 0.85,
                "remediation": "Tighten pharmacophore rule to exclude generic drug decoys.",
            },
            {
                "id": "veto_hysteresis",
                "kind": "VETO_GATE",
                "metric": "fep_hysteresis",
                "op": "<=",
                "threshold": 1.5,
            },
            {
                "id": "pareto_score",
                "kind": "PARETO_REDUCE",
                "reducer": "weighted_sum",
                "depends_on": ["veto_decoy_spec", "veto_hysteresis"],
                "inputs": [
                    {"metric": "potency_margin", "weight": 0.6, "direction": "higher_is_better", "target": 0.0},
                    {"metric": "admet_margin", "weight": 0.4, "direction": "higher_is_better", "target": 0.0},
                ],
            },
            {
                "id": "pref_novelty",
                "kind": "PREFERENCE",
                "metric": "scaffold_novelty",
                "depends_on": ["pareto_score"],
                "direction": "higher_is_better",
                "target": 0.5,
            },
        ],
    }


def test_gsr_compile_cycle_detection_and_veto_short_circuit() -> None:
    graph = compile_gsr_graph(_sample_gsr_spec())
    assert graph["schema"] == GSR_GRAPH_SCHEMA
    assert len(graph["graph_sha256"]) == 64

    # Cycle detection
    cyclic = {
        "schema": GSR_GRAPH_SCHEMA,
        "nodes": [
            {"id": "a", "kind": "VETO_GATE", "metric": "x", "op": ">=", "threshold": 0.0, "depends_on": ["b"]},
            {"id": "b", "kind": "VETO_GATE", "metric": "y", "op": ">=", "threshold": 0.0, "depends_on": ["a"]},
        ],
    }
    with pytest.raises(ValueError, match="[Cc]ycle"):
        compile_gsr_graph(cyclic)

    # VETO failure short-circuits to REJECT with score 0.0 and emits ARBITER counterexample.
    verdict_fail = evaluate_gsr_graph(
        graph,
        {
            "decoy_specificity": 0.72,
            "fep_hysteresis": 0.8,
            "potency_margin": 1.0,
            "admet_margin": 0.9,
            "scaffold_novelty": 0.9,
        },
    )
    assert verdict_fail["schema"] == GSR_VERDICT_SCHEMA
    assert verdict_fail["passed"] is False
    assert verdict_fail["verdict"] == "REJECT"
    assert verdict_fail["score"] == 0.0
    assert any(f["node_id"] == "veto_decoy_spec" for f in verdict_fail["veto_failures"])
    assert verdict_fail["counterexamples"]
    assert verdict_fail["counterexamples"][0]["metric"] == "decoy_specificity"

    # Passing all veto gates evaluates PARETO_REDUCE & PREFERENCE.
    verdict_ok = evaluate_gsr_graph(
        graph,
        {
            "decoy_specificity": 0.92,
            "fep_hysteresis": 0.6,
            "potency_margin": 0.8,
            "admet_margin": 0.5,
            "scaffold_novelty": 0.8,
        },
    )
    assert verdict_ok["passed"] is True
    assert verdict_ok["verdict"] == "ADMIT"
    assert verdict_ok["score"] > 0.0


def test_sauron_audit_rejects_unbacked_claims_and_tampered_artifacts(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    ledger = WorkspaceLedger.for_workspace(ws)
    ledger.init()
    cand = ledger.add_candidate("CCO", "designer")

    # 1. Deliverable claims an unbacked measurement -> Sauron catches UNBACKED_CLAIM.
    deliv = ws / "submission.json"
    deliv.write_text(
        json.dumps({"parent_id": cand.parent_id, "measurements": {"solubility": -1.2}}),
        encoding="utf-8",
    )
    receipt_unbacked = audit_deliverable_evidence(deliv, workspace=ws)
    assert receipt_unbacked["schema"] == EVIDENCE_RECEIPT_SCHEMA
    assert receipt_unbacked["passed"] is False
    assert any(d["code"] == UNBACKED_CLAIM for d in receipt_unbacked["defects"])
    assert verify_evidence_receipt(receipt_unbacked)["ok"] is True

    # 2. Record measurement in ledger and attach artifact -> passes cleanly.
    ledger.record_measurement(cand.parent_id, "solubility", -1.2, "measured_here", "assay")
    art_file = ws / "pose.smi"
    art_file.write_text("CCO\n", encoding="utf-8")
    art = ledger.attach_artifact(art_file, "other", "tester", parent_id=cand.parent_id)
    deliv.write_text(
        json.dumps(
            {
                "parent_id": cand.parent_id,
                "measurements": {"solubility": -1.2},
                "artifacts": [{"path": str(art_file), "sha256": art.sha256}],
            }
        ),
        encoding="utf-8",
    )
    receipt_ok = audit_deliverable_evidence(deliv, workspace=ws)
    assert receipt_ok["passed"] is True

    # 3. Tamper with artifact on disk -> Sauron catches ARTIFACT_SHA256_MISMATCH.
    art_file.write_text("CCCCO\n", encoding="utf-8")
    receipt_tampered = audit_deliverable_evidence(deliv, workspace=ws)
    assert receipt_tampered["passed"] is False
    assert any(d["code"] == "ARTIFACT_SHA256_MISMATCH" for d in receipt_tampered["defects"])


def test_veriharness_all_four_consensus_challenger_modes_and_disagreement_resolver() -> None:
    # Mode 1: docking_shortcut (strong linear correlation between score and MW)
    dock_records = [
        {"id": f"c{i}", "score": -5.0 - 0.02 * (200 + 50 * i), "mw": 200.0 + 50.0 * i}
        for i in range(6)
    ]
    res_dock = challenge_consensus(dock_records, mode="docking_shortcut")
    assert res_dock["schema"] == CONSENSUS_CHALLENGE_SCHEMA
    assert res_dock["ok"] is False
    assert res_dock["challenged"] is True
    assert any(cx["code"] == PROPERTY_SHORTCUT_BIAS for cx in res_dock["counterexamples"])

    # Mode 2: literature_consensus (duplicate PMID + mixed assay types + PAINS)
    lit_records = [
        {"id": "r1", "compound_id": "CMP1", "pmid": "12345678", "assay_type": "biochemical", "value": 10.0, "pains": True},
        {"id": "r2", "compound_id": "CMP1", "pmid": "12345678", "assay_type": "cellular", "value": 12.0},
    ]
    res_lit = challenge_consensus(lit_records, mode="literature_consensus")
    codes_lit = {cx["code"] for cx in res_lit["counterexamples"]}
    assert SINGLE_SOURCE_AMPLIFICATION in codes_lit
    assert ASSAY_CONTEXT_CONFLICT in codes_lit
    assert PAINS_AGGREGATOR_FLAG in codes_lit

    # Mode 3: physics_convergence (missing diagnostics, hysteresis, phase-space collapse, kinetic trap)
    phys_records = [
        {"id": "edge_1", "fep_hysteresis_kcal_mol": 2.4, "phase_space_overlap": 0.01},
        {"id": "md_1", "rmsd_angstrom": 0.45, "contact_occupancy": 0.15},
        {"id": "md_missing", "ddg_kcal_mol": -1.2},
    ]
    res_phys = challenge_consensus(phys_records, mode="physics_convergence")
    codes_phys = {cx["code"] for cx in res_phys["counterexamples"]}
    assert HYSTERESIS_EXCEEDED in codes_phys
    assert PHASE_SPACE_COLLAPSE in codes_phys
    assert KINETIC_TRAP_RISK in codes_phys
    assert MISSING_CONVERGENCE_DIAGNOSTICS in codes_phys

    # Mode 4: ensemble_contacts (high recall, low Jaccard extra hydrophobic contacts)
    ens_records = [
        {
            "id": "model_0",
            "recall": 0.88,
            "jaccard": 0.62,
            "extra_contacts": ["LEU83:hydrophobic", "ILE10:hydrophobic", "VAL18:hydrophobic"],
        }
    ]
    res_ens = challenge_consensus(ens_records, mode="ensemble_contacts")
    assert any(cx["code"] == EXTRA_CONTACTS_PENALTY for cx in res_ens["counterexamples"])

    # Disagreement Resolver: ranks measured_here converged > literature > predicted_model without averaging
    dis = resolve_disagreement(
        [
            {"signal_id": "s_dock", "metric": "ddg", "value": -2.5, "evidence_class": "predicted_model"},
            {"signal_id": "s_lit", "metric": "ddg", "value": -1.0, "evidence_class": "literature", "verified": True},
            {"signal_id": "s_fep", "metric": "ddg", "value": 0.8, "evidence_class": "measured_here", "converged": True},
        ]
    )
    assert dis["schema"] == DISAGREEMENT_SCHEMA
    assert dis["conflict_preserved"] is True
    assert dis["incompatible_value_averaged"] is False
    assert dis["selected"]["signal_id"] == "s_fep"
    assert dis["discriminating_probe"]


def test_rubricforge_meta_eval_and_verifier_cli_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Good verifier: 0 false passes
    preds_ok = [
        {"id": "t1", "predicted_pass": True, "actual_pass": True},
        {"id": "t2", "predicted_pass": False, "actual_pass": False},
        {"id": "t3", "predicted_pass": False, "actual_pass": True},
    ]
    m_ok = compute_asymmetric_verifier_metrics(preds_ok, max_false_pass_rate=0.05)
    assert m_ok["schema"] == META_EVAL_SCHEMA
    assert m_ok["verdict"] == "PASS"
    assert m_ok["false_pass_rate"] == 0.0

    # Leaky verifier: 1 FP out of 2 negatives -> FPR = 0.5 > 0.05 -> FAIL_FPR_EXCEEDED
    preds_bad = [
        {"id": "t1", "predicted_pass": True, "actual_pass": False},
        {"id": "t2", "predicted_pass": False, "actual_pass": False},
    ]
    m_bad = compute_asymmetric_verifier_metrics(preds_bad, max_false_pass_rate=0.05)
    assert m_bad["verdict"] == "FAIL_FPR_EXCEEDED"
    assert m_bad["false_pass_ids"] == ["t1"]

    # CLI end-to-end: compile-gsr -> evaluate -> meta-eval
    spec_path = tmp_path / "spec.json"
    graph_path = tmp_path / "graph.json"
    ev_path = tmp_path / "evidence.json"
    preds_path = tmp_path / "preds.json"

    spec_path.write_text(json.dumps(_sample_gsr_spec()), encoding="utf-8")
    ev_path.write_text(
        json.dumps(
            {
                "decoy_specificity": 0.91,
                "fep_hysteresis": 0.5,
                "potency_margin": 0.7,
                "admet_margin": 0.4,
                "scaffold_novelty": 0.7,
            }
        ),
        encoding="utf-8",
    )
    preds_path.write_text(json.dumps(preds_ok), encoding="utf-8")

    assert verifier_cli_main(["compile-gsr", "--spec", str(spec_path), "--out", str(graph_path), "--json"]) == 0
    _ = json.loads(capsys.readouterr().out)
    assert verifier_cli_main(["evaluate", "--graph", str(graph_path), "--evidence", str(ev_path), "--json"]) == 0
    eval_out = json.loads(capsys.readouterr().out)
    assert eval_out["verdict"] == "ADMIT"
    assert verifier_cli_main(["meta-eval", "--predictions", str(preds_path), "--json"]) == 0
    meta_out = json.loads(capsys.readouterr().out)
    assert meta_out["verdict"] == "PASS"


def test_compile_scorecard_rules_to_gsr_hard_hold_and_lcb_optimize() -> None:
    rules_spec = {
        "hard": [
            {"property": "mw", "min": 200.0, "max": 520.0},
            {"property": "herg_risk", "op": "<=", "threshold": 0.4},
        ],
        "hold": [
            {"property": "solubility_logs", "baseline": -3.5, "tolerance": 0.5},
        ],
        "optimize": [
            {"property": "potency_pic50", "direction": "maximize", "threshold": 7.5},
            {"property": "cyp3a4_cl", "direction": "minimize", "threshold": 15.0},
        ],
    }
    graph = compile_scorecard_rules_to_gsr(rules_spec, rubric_id="lead_opt_contract")
    assert graph["schema"] == GSR_GRAPH_SCHEMA
    assert graph["compiled"] is True
    assert graph["rubric_id"] == "lead_opt_contract"

    pareto_nodes = [n for n in graph["nodes"] if n["kind"] == "PARETO_REDUCE"]
    veto_nodes = [n for n in graph["nodes"] if n["kind"] == "VETO_GATE"]
    assert len(veto_nodes) == 5  # 2 hard + 1 hold + 2 optimize vetoes
    assert len(pareto_nodes) == 1
    assert pareto_nodes[0]["reducer"] == "lcb_worst_margin"

    # Candidate failing hold window is vetoed cleanly
    fail_hold = evaluate_gsr_graph(
        graph,
        {
            "mw": 380.0,
            "herg_risk": 0.2,
            "solubility_logs": -4.4,
            "potency_pic50": 8.2,
            "cyp3a4_cl": 9.0,
        },
    )
    assert fail_hold["passed"] is False
    assert fail_hold["verdict"] == "REJECT"

    # Candidate passing all gates with uncertainty evaluated via lcb_worst_margin
    pass_all = evaluate_gsr_graph(
        graph,
        {
            "mw": 380.0,
            "herg_risk": 0.2,
            "solubility_logs": -3.4,
            "potency_pic50": {"value": 8.3, "uncertainty": 0.1},
            "cyp3a4_cl": {"value": 10.0, "uncertainty": 0.5},
        },
    )
    assert pass_all["passed"] is True
    assert pass_all["verdict"] == "ADMIT"
    assert pass_all["score"] > 0.0


def test_gandalf_anchor_suite_enforces_both_anti_reward_hacking_and_anti_deadlock() -> None:
    assert len(DEFAULT_GANDALF_ANCHORS) >= 12
    neg_count = sum(1 for a in DEFAULT_GANDALF_ANCHORS if not a["ground_truth_pass"])
    pos_count = sum(1 for a in DEFAULT_GANDALF_ANCHORS if a["ground_truth_pass"])
    assert neg_count >= 6
    assert pos_count >= 6

    # 1. Default calibrated scientific GSR passes both ceilings/floors
    cal = evaluate_gandalf_anchors()
    assert cal["schema"] == GANDALF_REPORT_SCHEMA
    assert cal["calibrated"] is True
    assert cal["reward_hacking_risk"] is False
    assert cal["deadlock_risk"] is False
    assert cal["false_pass_rate"] <= 0.05
    assert cal["true_positive_rate"] >= 0.80
    assert cal["misclassified_counterexamples"] == []

    # 2. Leaky verifier (only checks potency_margin >= 0) fails anti-reward-hacking gate
    leaky_graph = compile_gsr_graph(
        {
            "schema": GSR_GRAPH_SCHEMA,
            "rubric_id": "leaky_potency_only",
            "nodes": [
                {
                    "id": "veto_potency_only",
                    "kind": "VETO_GATE",
                    "metric": "potency_margin",
                    "op": ">=",
                    "threshold": 0.0,
                }
            ],
        }
    )
    leaky_eval = evaluate_gandalf_anchors(leaky_graph)
    assert leaky_eval["calibrated"] is False
    assert leaky_eval["reward_hacking_risk"] is True
    assert leaky_eval["false_pass_rate"] > 0.05
    assert len(leaky_eval["false_pass_ids"]) >= 4

    # 3. Overly defensive verifier crushes FPR to 0 but triggers deadlock_risk on borderline leads
    overdefensive = build_default_scientific_gsr_graph(rubric_id="over_tight_critic")
    tight_nodes = []
    for node in overdefensive["nodes"]:
        patched = dict(node)
        if patched["id"] == "veto_fep_hysteresis":
            patched["threshold"] = 0.65
        elif patched["id"] == "veto_mw_ceiling":
            patched["threshold"] = 430.0
        elif patched["id"] == "veto_contact_recall":
            patched["threshold"] = 0.90
        tight_nodes.append(patched)
    tight_graph = compile_gsr_graph(
        {
            "schema": GSR_GRAPH_SCHEMA,
            "rubric_id": "over_tight_critic",
            "nodes": tight_nodes,
            "output_node": "pareto_lead_quality",
        }
    )
    deadlock_eval = evaluate_gandalf_anchors(tight_graph)
    assert deadlock_eval["false_pass_rate"] == 0.0
    assert deadlock_eval["reward_hacking_risk"] is False
    assert deadlock_eval["true_positive_rate"] < 0.80
    assert deadlock_eval["deadlock_risk"] is True
    assert deadlock_eval["calibrated"] is False
    assert any(
        cx["error_type"] == "FALSE_REJECT_OVERDEFENSIVE"
        for cx in deadlock_eval["misclassified_counterexamples"]
    )


def test_ruharness_coevolving_rubric_admits_escape_fix_and_blocks_deadlock_via_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Build a critic that fell behind: missing the FEP hysteresis gate
    default_graph = build_default_scientific_gsr_graph()
    lagging_nodes = []
    for node in default_graph["nodes"]:
        if node["id"] == "veto_fep_hysteresis":
            continue
        cloned = dict(node)
        if "depends_on" in cloned:
            cloned["depends_on"] = [d for d in cloned["depends_on"] if d != "veto_fep_hysteresis"]
        lagging_nodes.append(cloned)
    lagging_graph = compile_gsr_graph(
        {
            "schema": GSR_GRAPH_SCHEMA,
            "rubric_id": "lagging_critic_no_fep",
            "nodes": lagging_nodes,
            "output_node": "pareto_lead_quality",
        }
    )
    # Confirm lagging critic currently fails Gandalf due to tn_03 escape (1/7 = 0.1429 > 0.05)
    pre_eval = evaluate_gandalf_anchors(lagging_graph)
    assert pre_eval["calibrated"] is False
    assert pre_eval["reward_hacking_risk"] is True
    assert "tn_03_nonconverged_fep_hysteresis" in pre_eval["false_pass_ids"]

    # RuHarness inspects trajectory outcomes with non-converged FEP escapes
    outcomes_good = [
        {
            "episode_id": "esc_1",
            "critic_passed": True,
            "ground_truth_passed": False,
            "evidence": {"fep_hysteresis_kcal_mol": 2.4, "mw": 390.0, "contact_recall": 0.91},
        },
        {
            "episode_id": "esc_2",
            "critic_passed": True,
            "ground_truth_passed": False,
            "evidence": {"fep_hysteresis_kcal_mol": 2.9, "mw": 405.0, "contact_recall": 0.89},
        },
        {
            "episode_id": "tp_1",
            "critic_passed": True,
            "ground_truth_passed": True,
            "evidence": {"fep_hysteresis_kcal_mol": 0.5, "mw": 385.0, "contact_recall": 0.92},
        },
        {
            "episode_id": "tp_2",
            "critic_passed": True,
            "ground_truth_passed": True,
            "evidence": {"fep_hysteresis_kcal_mol": 0.8, "mw": 415.0, "contact_recall": 0.88},
        },
    ]
    proposal = evolve_rubric_ruharness(lagging_graph, outcomes_good)
    assert proposal["schema"] == RUHARNESS_SCHEMA
    assert proposal["admitted"] is True
    assert proposal["rejection_reason"] is None
    assert proposal["proposed_node"]["kind"] == "VETO_GATE"
    assert proposal["proposed_node"]["metric"] == "fep_hysteresis_kcal_mol"
    assert proposal["proposed_node"]["op"] == "<="
    assert 1.2 <= proposal["proposed_node"]["threshold"] < 2.4
    assert proposal["gandalf_eval"]["calibrated"] is True
    assert proposal["trajectory_summary"]["candidate_false_passes"] == 0

    # Adversarial trajectory where naive MW threshold <= 400 would trigger Gandalf deadlock_risk
    outcomes_overtight = [
        {
            "episode_id": "esc_mw",
            "critic_passed": True,
            "ground_truth_passed": False,
            "evidence": {"mw": 410.0, "contact_recall": 0.86},
        },
        {
            "episode_id": "tp_small",
            "critic_passed": True,
            "ground_truth_passed": True,
            "evidence": {"mw": 350.0, "contact_recall": 0.94},
        },
    ]
    rejected_prop = evolve_rubric_ruharness(default_graph, outcomes_overtight)
    assert rejected_prop["admitted"] is False
    assert rejected_prop["gandalf_eval"]["deadlock_risk"] is True
    assert "GANDALF_CALIBRATION_FAILED" in str(rejected_prop["rejection_reason"])

    # CLI gandalf-eval and evolve-rubric end-to-end
    assert verifier_cli_main(["gandalf-eval", "--json"]) == 0
    cli_gand = json.loads(capsys.readouterr().out)
    assert cli_gand["calibrated"] is True

    lag_path = tmp_path / "lagging_graph.json"
    out_outcomes_path = tmp_path / "outcomes.json"
    evolved_out_path = tmp_path / "evolved_graph.json"
    lag_path.write_text(json.dumps(lagging_graph), encoding="utf-8")
    out_outcomes_path.write_text(json.dumps(outcomes_good), encoding="utf-8")

    assert (
        verifier_cli_main(
            [
                "evolve-rubric",
                "--graph",
                str(lag_path),
                "--outcomes",
                str(out_outcomes_path),
                "--out",
                str(evolved_out_path),
                "--json",
            ]
        )
        == 0
    )
    cli_ru = json.loads(capsys.readouterr().out)
    assert cli_ru["admitted"] is True
    assert evolved_out_path.is_file()


def test_claim_uses_cited_units_scope_and_unretired_source(tmp_path):
    ledger = WorkspaceLedger.for_workspace(tmp_path)
    ledger.init()
    entity = ledger.add_candidate("CCO", "test").parent_id
    scope = {"assay_type": "cellular", "document": "x"}
    measurement = ledger.record_measurement(
        entity,
        "reported_value",
        1.0,
        "literature",
        "citation",
        metadata={"unit": "nM"},
        premise_scope=scope,
    )
    path = tmp_path / "submission.json"
    claim = {
        "endpoint": measurement.endpoint,
        "value": 1.0,
        "record_id": measurement.record_id,
        "unit": "nM",
        "premise_scope": scope,
        "source_name": measurement.source,
    }

    def backed(row, parent=entity):
        path.write_text(json.dumps({"parent_id": parent, "claims": [row]}))
        return audit_deliverable_evidence(path, workspace=tmp_path)["passed"]

    assert backed(claim)
    assert not backed(claim, "different")
    assert not backed(claim | {"unit": "uM"})
    assert not backed(claim | {"premise_scope": {"assay_type": "biochemical"}})
    assert not backed(claim | {"source_name": "different"})
    assert not backed(claim | {"value": True})
    ledger.retire_premise("document", "x", reason="withdrawn")
    assert not backed(claim)
    assert ledger.list_measurements()[0].is_retired
    proxy = tmp_path / "proxy.jsonl"
    proxy.write_text(json.dumps({"request": {"parent_id": entity}, "response": claim}))
    assert audit_deliverable_evidence(path, proxy_log_path=proxy)["passed"]
    assert not audit_deliverable_evidence(path, workspace=tmp_path, proxy_log_path=proxy)["passed"]
    proxy.write_text(json.dumps(claim | {"parent_id": entity, "unit": "uM"}))
    assert not audit_deliverable_evidence(path, proxy_log_path=proxy)["passed"]
    proxy.write_text(json.dumps({"endpoint": measurement.endpoint, "value": 1.0}))
    assert not audit_deliverable_evidence(path, proxy_log_path=proxy)["passed"]


def test_verification_preserves_claim_scope_and_does_not_amplify_replays():
    from dataclasses import replace

    from md_harness.verifier.unified_engine import (
        EvidenceAtom,
        fuse_evidence_atoms,
        verify_entity_unified,
    )

    item = EvidenceAtom("x", "literature", favorability=1.0, artifact_sha256="a" * 64)
    assert fuse_evidence_atoms([item]) == fuse_evidence_atoms([item, replace(item)])
    for other in (replace(item, entity_id="other"), replace(item, claim_dim="other")):
        for verify in (fuse_evidence_atoms, verify_entity_unified):
            with pytest.raises(ValueError, match="separately"):
                verify([item, other])
    with pytest.raises(ValueError, match="boolean"):
        replace(item, l0_passed="false")
    assert (
        verify_entity_unified([replace(item, l0_passed=False)])["verdict"] == "QUARANTINE_PROTOCOL"
    )
