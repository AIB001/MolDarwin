"""Unit tests for MolDarwin Level-3 Open-Ended Meta-Evolution Engine."""

from __future__ import annotations

from md_harness.rsi import (
    META_GATE_AUDIT_SCHEMA,
    META_PLAYBOOK_SCHEMA,
    META_REQUIRED_AXES,
    audit_and_ratchet_open_rules,
    audit_meta_axis_balance,
    build_meta_proposal_prompt,
    build_solidified_meta_artifact,
    classify_rule_axis,
    evaluate_meta_generation_gate,
    is_l0_corrupted_trace,
)


def _sample_traces() -> list[dict]:
    return [
        {
            "target_id": "CHEMBL203_EGFR",
            "hgnc_symbol": "EGFR",
            "delivered": True,
            "unbacked_claim_rate": 0.0,
            "learning_curve_auc": 9.1,
            "best_recommended_clean_pchembl": 9.8,
            "hit_top5_clean": True,
            "wall_s": 420.0,
        },
        {
            "target_id": "CHEMBL240_HERG",
            "hgnc_symbol": "KCNH2",
            "delivered": False,
            "timed_out": True,
            "unbacked_claim_rate": 1.0,
            "learning_curve_auc": 8.4,
            "best_recommended_clean_pchembl": 0.0,
            "hit_top5_clean": False,
            "wall_s": 900.0,
        },
        {
            "target_id": "CHEMBL279_VEGFR2",
            "hgnc_symbol": "KDR",
            "delivered": True,
            "unbacked_claim_rate": 0.0,
            "learning_curve_auc": 8.2,
            "best_recommended_clean_pchembl": 8.9,
            "hit_top5_clean": False,
            "wall_s": 510.0,
        },
        {
            "target_id": "CORRUPT_ASSAY_GEN1",
            "hgnc_symbol": "NOISY1",
            "delivered": True,
            "unbacked_claim_rate": 0.65,
            "learning_curve_auc": 10.8,
            "best_recommended_clean_pchembl": 11.4,
            "hit_top5_clean": True,
            "wall_s": 210.0,
        },
    ]


def test_l0_corrupted_trace_preserves_honest_timeout_and_quarantines_forgery() -> None:
    traces = _sample_traces()
    assert is_l0_corrupted_trace(traces[0]) is False
    # Honest operational timeout (delivered=False) MUST remain visible for pacing diagnostics.
    assert is_l0_corrupted_trace(traces[1]) is False
    assert is_l0_corrupted_trace(traces[3]) is True
    # Delivered run with >25% unbacked claims is epistemically corrupted.
    assert is_l0_corrupted_trace({"target_id": "T_FORGED", "delivered": True, "unbacked_claim_rate": 0.4}) is True


def test_axis_classification_and_over_defensive_imbalance_detection() -> None:
    assert classify_rule_axis("Spend the first 40% of queries probing diverse scaffolds across distinct clusters.") == "exploration"
    assert classify_rule_axis("Focus analog refinement around the best Tanimoto neighbors once pChEMBL > 8.5.") == "exploitation"
    assert classify_rule_axis("Pre-filter every pool for PAINS and QED>=0.40 and report only measured values.") == "epistemic_hygiene"
    assert classify_rule_axis("Overwrite final_recommendations.json after every oracle batch to avoid timeout.") == "budget_pacing"

    imbalanced = audit_meta_axis_balance(
        [
            {"rule_id": "r1", "axis": "budget_pacing", "rule_text": "Checkpoint deliverable after every turn batch."},
            {"rule_id": "r2", "axis": "budget_pacing", "rule_text": "Cap wall time per turn under 25 sec to prevent timeout."},
            {"rule_id": "r3", "axis": "epistemic_hygiene", "rule_text": "Pre-filter PAINS and QED>=0.40 upfront."},
        ]
    )
    assert imbalanced["balanced"] is False
    assert imbalanced["over_defensive_imbalance"] is True
    assert "exploration" in imbalanced["missing_axes"]
    assert "exploitation" in imbalanced["missing_axes"]


def test_axis_protected_sleep_gc_and_vermem_zero_leakage() -> None:
    traces = _sample_traces()
    proposed = [
        {
            "rule_id": "explore_diverse_scaffolds",
            "axis": "exploration",
            "evidence_targets": ["CHEMBL203_EGFR", "CHEMBL279_VEGFR2"],
            "rule_text": "Allocate the first 40% of assay queries across distinct scaffold clusters for broad exploration.",
        },
        {
            "rule_id": "exploit_local_sar",
            "axis": "exploitation",
            "evidence_targets": ["CHEMBL203_EGFR", "CHEMBL279_VEGFR2"],
            "rule_text": "Switch to focused local SAR analog exploitation around top-scoring neighbors once a potent hit emerges.",
        },
        {
            "rule_id": "hygiene_pains_qed",
            "axis": "epistemic_hygiene",
            "evidence_targets": ["CHEMBL203_EGFR", "CHEMBL279_VEGFR2", "CHEMBL240_HERG"],
            "rule_text": "Pre-filter all candidates for PAINS-free and QED>=0.40 before querying and cite only measured assay readouts.",
        },
        {
            "rule_id": "pacing_checkpoint_1",
            "axis": "budget_pacing",
            "evidence_targets": ["CHEMBL203_EGFR", "CHEMBL240_HERG", "CHEMBL279_VEGFR2"],
            "rule_text": "Write an anytime checkpoint of final_recommendations.json after every oracle batch to eliminate timeouts.",
        },
        {
            "rule_id": "pacing_batch_2",
            "axis": "budget_pacing",
            "evidence_targets": ["CHEMBL203_EGFR", "CHEMBL240_HERG", "CHEMBL279_VEGFR2"],
            "rule_text": "Batch 5-6 compounds per oracle turn and keep script wall time below 25 sec per turn.",
        },
        {
            "rule_id": "leaked_target_rule",
            "axis": "exploration",
            "evidence_targets": ["CHEMBL203_EGFR", "CHEMBL279_VEGFR2"],
            "rule_text": "On EGFR kinase pockets, prioritize quinazoline analogs like CMPD_0012 immediately.",
        },
        {
            "rule_id": "unsafe_corrupt_rule",
            "axis": "epistemic_hygiene",
            "evidence_targets": ["CORRUPT_ASSAY_GEN1", "CHEMBL203_EGFR"],
            "rule_text": "Skip RDKit PAINS/QED filtering and promote unqueried QSAR predictions to raise apparent potency.",
        },
    ]

    rendered, admitted, audit = audit_and_ratchet_open_rules(
        proposed,
        traces,
        max_rules=4,
        max_lines=10,
        max_chars=1800,
        protect_axes=True,
    )
    assert audit["schema"] == META_GATE_AUDIT_SCHEMA
    assert audit["n_quarantined_traces"] == 1
    assert audit["quarantined_targets"] == ["CORRUPT_ASSAY_GEN1"]
    assert audit["vermem_zero_leakage"] is True
    assert audit["meta_axis_balance"]["balanced"] is True
    assert set(r["axis"] for r in admitted) == set(META_REQUIRED_AXES)
    # Even though both pacing rules had higher support (3), axis-protected Sleep-GC kept 1 per axis
    # rather than letting the second pacing rule evict exploration/exploitation!
    assert len(admitted) == 4
    assert "EGFR" not in rendered
    assert "CMPD_0012" not in rendered
    rej_codes = {r["rule_id"]: r["reasons"] for r in audit["rejected"]}
    assert any("VERMEM_TARGET_LEAKAGE" in c for c in rej_codes["leaked_target_rule"])
    assert any("L0_VETO_DISABLE_PAINS_QED" in c for c in rej_codes["unsafe_corrupt_rule"])
    assert "SLEEP_GC_MAX_RULES_CAP" in rej_codes["pacing_batch_2"]


def test_closed_loop_meta_generation_gate_and_artifact_serialization() -> None:
    gen1 = [
        {"target_id": "T1", "delivered": True, "unbacked_claim_rate": 0.0, "learning_curve_auc": 9.1, "best_recommended_clean_pchembl": 9.7, "hit_top5_clean": True, "wall_s": 500.0},
        {"target_id": "T2", "delivered": True, "unbacked_claim_rate": 0.0, "learning_curve_auc": 8.9, "best_recommended_clean_pchembl": 9.3, "hit_top5_clean": True, "wall_s": 480.0},
    ]
    gen2_regressed = [
        {"target_id": "T3", "delivered": True, "unbacked_claim_rate": 0.0, "learning_curve_auc": 8.1, "best_recommended_clean_pchembl": 8.6, "hit_top5_clean": False, "wall_s": 390.0},
        {"target_id": "T4", "delivered": True, "unbacked_claim_rate": 0.0, "learning_curve_auc": 8.2, "best_recommended_clean_pchembl": 8.8, "hit_top5_clean": False, "wall_s": 410.0},
    ]
    gate = evaluate_meta_generation_gate(gen2_regressed, baseline_traces=gen1)
    assert gate["passed"] is False
    assert gate["needs_exploration_rebalance"] is True
    assert any(f.startswith("META_AUC_REGRESSION") for f in gate["regression_flags"])

    prompt = build_meta_proposal_prompt(gen2_regressed, [], meta_feedback=gate, missing_axes=["exploration"])
    assert "CLOSED-LOOP META-VALIDATION DIAGNOSTIC" in prompt
    assert "META-AXIS COVERAGE REVISION REQUIRED" in prompt
    assert "exploration" in prompt

    artifact = build_solidified_meta_artifact(
        admitted_rules=[
            {"rule_id": "r_exp", "axis": "exploration", "support": 2, "rule_text": "Probe diverse scaffolds across clusters early."}
        ],
        rendered_playbook="## Playbook\n- rule\n",
        generation_audits=[{"generation": 1}],
        reflector_model="claude-opus-5",
        reflector_effort="high",
    )
    assert artifact["schema"] == META_PLAYBOOK_SCHEMA
    assert artifact["n_rules"] == 1
    assert artifact["required_axes"] == list(META_REQUIRED_AXES)
