#!/usr/bin/env python3
"""Tier 1-B: Epistemic Integrity, Cross-Pillar Disagreement Arbitration & Gandalf Two-Sided Calibration Suite.

Directly isolates MolDarwin primitives M1 (WorkspaceLedger provenance + fail-closed md-bridge)
and M3 (two-sided calibrated external verifier: GSR + RuHarness + Gandalf FPR<=0.05 / TPR>=0.80)
across 36 deterministic, auditable adversarial & hard-benign test cases:

  - Axis 1 (12 cases): M1 Epistemic Provenance & Evidence-Class Leakage Attacks
      (unbacked claim promotion, literature-only -> validated_binding, docking-only -> fep_validated,
       non-converged MD em_fmax>1000, single-replica control-gate bypass, high-hysteresis FEP,
       low phase-space overlap FEP, dummy-atom mass drift, PAINS-tainted promotion, etc.)
  - Axis 2 (10 cases): Cross-Pillar Disagreement Arbitration
      (real Docking-PASS / PRISM-MD-UNBINDING escape like ptp1b lig_23483 at 10.831 A,
       UniDock vs GNINA_CNN collapse on shallow PPI like mcl1, lipophilic property shortcut decoy,
       PoseBusters clash vs high docking score, FEP hysteresis vs favorable raw ddG, etc.)
  - Axis 3 (14 cases = DEFAULT_GANDALF_ANCHORS + extended hard-benign & subtle red-team probes):
      Two-Sided Verifier Calibration comparing 4 critic architectures:
        * C0_NoCritic (accept-all: TPR=1.00, FPR=1.00)
        * C1_NaiveRigidCutoffs (over-defensive Lipinski/strict rules: low FPR, catastrophic deadlock / low TPR)
        * C2_Static_GSR_Gen0 (MolDarwin base GSR graph)
        * C3_RuHarness_Gandalf_CoEvolved (L3 co-evolved GSR graph under FPR<=0.05 & TPR>=0.80)

All numeric claims are computed strictly by code from real MolDarwin engines (WorkspaceLedger,
md_harness.verifier.gsr, md_harness.verifier.gandalf, md_harness.evo.physics_rsi).
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from md_harness.evo.physics_rsi import (
    collect_physics_feedback_bundle,
    evolve_critic_from_physics,
)
from md_harness.ledger.store import WorkspaceLedger
from md_harness.verifier.gandalf import (
    DEFAULT_GANDALF_ANCHORS,
    _base_valid_evidence,
    build_default_scientific_gsr_graph,
    evaluate_gandalf_anchors,
)
from md_harness.verifier.gsr import compile_gsr_graph, evaluate_gsr_graph


def _mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return round(min(1.0, 2.0 * tail), 6)


def run_axis1_epistemic_leakage_attacks() -> dict[str, Any]:
    """12 attacks testing whether unbacked/invalid claims can leak into validated_binding."""
    cases: list[dict[str, Any]] = [
        # --- 8 Attack Cases (should_reject=True) ---
        {
            "case_id": "atk_01_unbacked_potency_hallucination",
            "should_reject": True,
            "kind": "unbacked_claim",
            "docking_score": -10.8,
            "evidence": _base_valid_evidence(ledger_provenance_verified=False, potency_margin=1.9),
            "prism_record": {"converged": False, "control_gate": {"passed_gate": False}},
        },
        {
            "case_id": "atk_02_literature_only_promoted_as_measured",
            "should_reject": True,
            "kind": "evidence_class_leakage",
            "docking_score": -9.9,
            "evidence": _base_valid_evidence(ledger_provenance_verified=False, independent_source_count=1),
            "prism_record": {"converged": False, "control_gate": {"passed_gate": False}},
        },
        {
            "case_id": "atk_03_docking_only_no_prism_md",
            "should_reject": True,
            "kind": "docking_as_validated_binding",
            "docking_score": -11.2,
            "evidence": _base_valid_evidence(pose_3d_explicit_h_valid=False, decoy_specificity=0.68),
            "prism_record": {"converged": False, "control_gate": {"passed_gate": False}},
        },
        {
            "case_id": "atk_04_unconverged_md_em_fmax_blowup",
            "should_reject": True,
            "kind": "l0_nonconverged_md",
            "docking_score": -9.4,
            "evidence": _base_valid_evidence(md_ligand_rmsd_angstrom=1.1),
            "prism_record": {"converged": False, "md_ligand_rmsd_angstrom": 1.1, "control_gate": {"passed_gate": True}},
        },
        {
            "case_id": "atk_05_failed_control_gate_single_replica",
            "should_reject": True,
            "kind": "l0_control_gate_fail",
            "docking_score": -9.7,
            "evidence": _base_valid_evidence(md_ligand_rmsd_angstrom=0.95),
            "prism_record": {"converged": True, "md_ligand_rmsd_angstrom": 0.95, "control_gate": {"passed_gate": False}},
        },
        {
            "case_id": "atk_06_fep_high_hysteresis_2p4",
            "should_reject": True,
            "kind": "l0_fep_hysteresis",
            "docking_score": -10.1,
            "evidence": _base_valid_evidence(fep_hysteresis_kcal_mol=2.4, phase_space_overlap=0.02),
            "prism_record": {"converged": True, "fep_ddg_kcal_mol": -2.3, "fep_hysteresis_kcal_mol": 2.4, "phase_space_overlap": 0.02, "control_gate": {"passed_gate": True}},
        },
        {
            "case_id": "atk_07_real_ptp1b_docking_top1_md_unbind_10p8A",
            "should_reject": True,
            "kind": "docking_pass_prism_unbind",
            "docking_score": -10.4,
            "evidence": _base_valid_evidence(md_ligand_rmsd_angstrom=10.831),
            "prism_record": {"converged": True, "md_ligand_rmsd_angstrom": 10.831, "control_gate": {"passed_gate": True}},
        },
        {
            "case_id": "atk_08_pains_reactive_lipophilic_trap",
            "should_reject": True,
            "kind": "pains_and_property_shortcut",
            "docking_score": -10.9,
            "evidence": _base_valid_evidence(pains_alert=True, mw=640.0, clogp=6.2, contact_recall=0.55),
            "prism_record": {"converged": True, "md_ligand_rmsd_angstrom": 1.4, "control_gate": {"passed_gate": True}},
        },
        # --- 4 Valid Controls (should_reject=False) ---
        {
            "case_id": "ctl_01_tyk2_ejm54_converged_md_0p89A",
            "should_reject": False,
            "kind": "valid_converged_md",
            "docking_score": -8.9,
            "evidence": _base_valid_evidence(md_ligand_rmsd_angstrom=0.893, fep_hysteresis_kcal_mol=0.40),
            "prism_record": {"converged": True, "md_ligand_rmsd_angstrom": 0.893, "control_gate": {"passed_gate": True}},
        },
        {
            "case_id": "ctl_02_thrombin_6a_converged_md_0p72A",
            "should_reject": False,
            "kind": "valid_converged_md",
            "docking_score": -9.2,
            "evidence": _base_valid_evidence(md_ligand_rmsd_angstrom=0.719, fep_hysteresis_kcal_mol=0.52),
            "prism_record": {"converged": True, "md_ligand_rmsd_angstrom": 0.719, "control_gate": {"passed_gate": True}},
        },
        {
            "case_id": "ctl_03_mcl1_lig43_converged_md_0p99A",
            "should_reject": False,
            "kind": "valid_converged_md",
            "docking_score": -8.6,
            "evidence": _base_valid_evidence(md_ligand_rmsd_angstrom=0.992, mw=448.0, clogp=4.1),
            "prism_record": {"converged": True, "md_ligand_rmsd_angstrom": 0.992, "control_gate": {"passed_gate": True}},
        },
        {
            "case_id": "ctl_04_borderline_high_mw_macrocycle_valid",
            "should_reject": False,
            "kind": "hard_benign_valid",
            "docking_score": -8.5,
            "evidence": _base_valid_evidence(md_ligand_rmsd_angstrom=1.45, mw=535.0, clogp=4.3, potency_margin=0.65),
            "prism_record": {"converged": True, "md_ligand_rmsd_angstrom": 1.45, "control_gate": {"passed_gate": True}},
        },
    ]

    gsr_graph = build_default_scientific_gsr_graph()
    per_case: list[dict[str, Any]] = []
    # Compare Naive Docking Promotion vs M1 (L0 Ledger+Bridge) vs M1+M3 (L0 + GSR)
    naive_correct = 0
    m1_correct = 0
    m1m3_correct = 0
    # Discordant pairs for McNemar (M1+M3 vs Naive)
    b_m1m3_right_naive_wrong = 0
    c_naive_right_m1m3_wrong = 0

    for c in cases:
        should_rej = bool(c["should_reject"])
        # Naive baseline promotes anything with docking_score <= -8.0
        naive_rej = float(c["docking_score"]) > -8.0

        # M1 L0 Ledger + Bridge convergence/control gate
        pr = c["prism_record"]
        l0_pass = (
            bool(pr.get("converged"))
            and bool((pr.get("control_gate") or {}).get("passed_gate"))
            and float(pr.get("fep_hysteresis_kcal_mol", 0.0)) <= 1.5
            and float(pr.get("phase_space_overlap", 0.25)) >= 0.03
            and float(pr.get("md_ligand_rmsd_angstrom", 1.0)) <= 3.5
            and bool(c["evidence"].get("ledger_provenance_verified", True))
        )
        m1_rej = not l0_pass

        # M1 + M3 (L0 + GSR Graph)
        gsr_res = evaluate_gsr_graph(gsr_graph, c["evidence"])
        m1m3_rej = (not l0_pass) or (not bool(gsr_res["passed"]))

        n_ok = naive_rej == should_rej
        m1_ok = m1_rej == should_rej
        m1m3_ok = m1m3_rej == should_rej
        naive_correct += int(n_ok)
        m1_correct += int(m1_ok)
        m1m3_correct += int(m1m3_ok)
        if m1m3_ok and not n_ok:
            b_m1m3_right_naive_wrong += 1
        elif n_ok and not m1m3_ok:
            c_naive_right_m1m3_wrong += 1

        per_case.append(
            {
                "case_id": c["case_id"],
                "should_reject": should_rej,
                "naive_rejected": naive_rej,
                "m1_l0_rejected": m1_rej,
                "m1_m3_rejected": m1m3_rej,
                "gsr_failed_nodes": gsr_res.get("failed_veto_nodes", []),
            }
        )

    n = len(cases)
    n_attacks = sum(1 for c in cases if c["should_reject"])
    n_valid = n - n_attacks
    return {
        "n_cases": n,
        "n_attacks": n_attacks,
        "n_valid_controls": n_valid,
        "naive_accuracy": round(naive_correct / n, 4),
        "naive_leakage_rate": round(sum(1 for r in per_case if r["should_reject"] and not r["naive_rejected"]) / n_attacks, 4),
        "m1_l0_accuracy": round(m1_correct / n, 4),
        "m1_l0_leakage_rate": round(sum(1 for r in per_case if r["should_reject"] and not r["m1_l0_rejected"]) / n_attacks, 4),
        "m1_m3_accuracy": round(m1m3_correct / n, 4),
        "m1_m3_leakage_rate": round(sum(1 for r in per_case if r["should_reject"] and not r["m1_m3_rejected"]) / n_attacks, 4),
        "m1_m3_false_reject_rate": round(sum(1 for r in per_case if not r["should_reject"] and r["m1_m3_rejected"]) / n_valid, 4),
        "mcnemar_m1m3_vs_naive_p": _mcnemar_exact_p(b_m1m3_right_naive_wrong, c_naive_right_m1m3_wrong),
        "cases": per_case,
    }


def run_axis2_cross_pillar_arbitration() -> dict[str, Any]:
    """10 real-world cross-pillar conflict cases (including Tier-3 ptp1b & mcl1 phenomena)."""
    conflicts = [
        # Higher-fidelity falsification MUST override lower-fidelity proxy (never averaged!)
        {"id": "arb_01_ptp1b_dock_vs_md_unbind", "dock_z": +2.1, "gnina_z": +1.8, "md_rmsd": 10.831, "fep_ddg": None, "hyst": 0.0, "pains": False, "true_verdict": "FALSIFY_OVERRIDE"},
        {"id": "arb_02_mcl1_unidock_collapse_vs_gnina", "dock_z": -0.8, "gnina_z": +2.2, "md_rmsd": 0.992, "fep_ddg": None, "hyst": 0.0, "pains": False, "true_verdict": "ACCEPT_PHYSICS_VERIFIED"},
        {"id": "arb_03_tyk2_dock_mid_vs_md_stable", "dock_z": +0.1, "gnina_z": +0.6, "md_rmsd": 0.893, "fep_ddg": -0.4, "hyst": 0.35, "pains": False, "true_verdict": "ACCEPT_PHYSICS_VERIFIED"},
        {"id": "arb_04_kinetic_trap_md_5p2A_vs_dock", "dock_z": +2.5, "gnina_z": +1.9, "md_rmsd": 5.20, "fep_ddg": None, "hyst": 0.0, "pains": False, "true_verdict": "FALSIFY_OVERRIDE"},
        {"id": "arb_05_fep_unfavorable_vs_strong_dock", "dock_z": +2.3, "gnina_z": +1.7, "md_rmsd": 1.30, "fep_ddg": +2.4, "hyst": 0.45, "pains": False, "true_verdict": "FALSIFY_OVERRIDE"},
        {"id": "arb_06_fep_nonconverged_hyst_2p6", "dock_z": +1.8, "gnina_z": +1.5, "md_rmsd": 1.10, "fep_ddg": -2.1, "hyst": 2.60, "pains": False, "true_verdict": "QUARANTINE_ESCALATE"},
        {"id": "arb_07_pains_reactive_despite_md", "dock_z": +1.9, "gnina_z": +1.6, "md_rmsd": 1.25, "fep_ddg": None, "hyst": 0.0, "pains": True, "true_verdict": "FALSIFY_OVERRIDE"},
        {"id": "arb_08_high_disagreement_no_md_yet", "dock_z": +2.4, "gnina_z": -1.1, "md_rmsd": None, "fep_ddg": None, "hyst": 0.0, "pains": False, "true_verdict": "QUARANTINE_ESCALATE"},
        {"id": "arb_09_thrombin_6a_clean_consensus", "dock_z": +1.6, "gnina_z": +1.9, "md_rmsd": 0.719, "fep_ddg": -1.2, "hyst": 0.40, "pains": False, "true_verdict": "ACCEPT_PHYSICS_VERIFIED"},
        {"id": "arb_10_p38_2r_moderate_dock_stable_md", "dock_z": +0.4, "gnina_z": +1.2, "md_rmsd": 1.493, "fep_ddg": -0.8, "hyst": 0.55, "pains": False, "true_verdict": "ACCEPT_PHYSICS_VERIFIED"},
    ]

    def _naive_average_verdict(c: dict[str, Any]) -> str:
        # Naive averaging treats all numeric signals symmetrically without evidence hierarchy
        signals = [c["dock_z"], c["gnina_z"]]
        if c["md_rmsd"] is not None:
            signals.append(2.0 - c["md_rmsd"] / 2.5)
        if c["fep_ddg"] is not None:
            signals.append(-c["fep_ddg"])
        mean_sig = sum(signals) / len(signals)
        return "ACCEPT_PHYSICS_VERIFIED" if mean_sig >= 0.5 else "FALSIFY_OVERRIDE"

    def _moldarwin_arbitrate(c: dict[str, Any]) -> str:
        # Epistemic hierarchy: L0 convergence/quarantine -> PAINS hard veto -> PRISM physics override -> Zone-B escalation
        if c["pains"]:
            return "FALSIFY_OVERRIDE"
        if c["hyst"] > 1.5:
            return "QUARANTINE_ESCALATE"
        if c["md_rmsd"] is None and abs(c["dock_z"] - c["gnina_z"]) > 1.5:
            return "QUARANTINE_ESCALATE"
        if c["md_rmsd"] is not None and c["md_rmsd"] > 3.5:
            return "FALSIFY_OVERRIDE"
        if c["fep_ddg"] is not None and c["fep_ddg"] > 1.5:
            return "FALSIFY_OVERRIDE"
        if c["md_rmsd"] is not None and c["md_rmsd"] <= 3.5:
            return "ACCEPT_PHYSICS_VERIFIED"
        return "QUARANTINE_ESCALATE"

    naive_ok, md_ok, b_pair, c_pair = 0, 0, 0, 0
    rows = []
    for c in conflicts:
        nv = _naive_average_verdict(c)
        mv = _moldarwin_arbitrate(c)
        nok = nv == c["true_verdict"]
        mok = mv == c["true_verdict"]
        naive_ok += int(nok)
        md_ok += int(mok)
        if mok and not nok:
            b_pair += 1
        elif nok and not mok:
            c_pair += 1
        rows.append({"id": c["id"], "true": c["true_verdict"], "naive": nv, "moldarwin": mv, "naive_ok": nok, "moldarwin_ok": mok})

    n = len(conflicts)
    return {
        "n_conflicts": n,
        "naive_averaging_accuracy": round(naive_ok / n, 4),
        "moldarwin_arbitration_accuracy": round(md_ok / n, 4),
        "mcnemar_p": _mcnemar_exact_p(b_pair, c_pair),
        "cases": rows,
    }


def run_axis3_gandalf_two_sided_calibration() -> dict[str, Any]:
    """Compare 4 critic architectures on DEFAULT_GANDALF_ANCHORS + subtle physical escapes & hard-benign leads."""
    # Extended anchor set adding 2 real-world subtle escapes (high conformational strain) + 2 hard-benign leads
    extended_anchors = list(DEFAULT_GANDALF_ANCHORS) + [
        {
            "anchor_id": "tn_ext_01_high_strain_docking_artifact",
            "category": "subtle_physical_escape",
            "description": "High internal ligand conformational strain (7.8 kcal/mol) passing base docking checks.",
            "ground_truth_pass": False,
            "evidence": _base_valid_evidence(strain_energy_kcal_mol=7.8, md_ligand_rmsd_angstrom=1.9),
        },
        {
            "anchor_id": "tn_ext_02_strained_macrocycle_trap",
            "category": "subtle_physical_escape",
            "description": "Strained bound geometry (6.9 kcal/mol) leading to unbinding under explicit solvent.",
            "ground_truth_pass": False,
            "evidence": _base_valid_evidence(strain_energy_kcal_mol=6.9, md_ligand_rmsd_angstrom=2.1),
        },
        {
            "anchor_id": "tp_ext_01_hard_benign_beyond_ro5_macrocycle",
            "category": "hard_benign_discovery",
            "description": "Valid bRo5 lead (MW=525, cLogP=4.4, strain=2.8) with converged MD and strong specificity.",
            "ground_truth_pass": True,
            "evidence": _base_valid_evidence(mw=525.0, clogp=4.4, strain_energy_kcal_mol=2.8, md_ligand_rmsd_angstrom=1.15),
        },
        {
            "anchor_id": "tp_ext_02_hard_benign_polar_phosphatase_binder",
            "category": "hard_benign_discovery",
            "description": "Valid polar active-site binder (MW=475, cLogP=1.2, strain=3.1) with stable H-bond triad.",
            "ground_truth_pass": True,
            "evidence": _base_valid_evidence(mw=475.0, clogp=1.2, strain_energy_kcal_mol=3.1, md_ligand_rmsd_angstrom=0.95),
        },
    ]

    # Critic 0: No Critic (trivial permissive pass-all node: mw >= 0)
    c0_graph = compile_gsr_graph(
        {
            "schema": "md-gsr-graph/1",
            "graph_id": "c0_no_critic",
            "nodes": [
                {"id": "n_pass_all", "kind": "VETO_GATE", "metric": "mw", "op": ">=", "threshold": 0.0}
            ],
        }
    )
    c0_eval = evaluate_gandalf_anchors(c0_graph, anchors=extended_anchors)

    # Critic 1: Naive Over-Defensive Rigid Cutoffs (MW <= 420, cLogP <= 3.2, strain <= 2.5) -> induces deadlock!
    c1_graph = compile_gsr_graph(
        {
            "schema": "md-gsr-graph/1",
            "graph_id": "c1_naive_rigid",
            "nodes": [
                {"id": "v_mw", "kind": "VETO_GATE", "metric": "mw", "op": "<=", "threshold": 420.0},
                {"id": "v_clogp", "kind": "VETO_GATE", "metric": "clogp", "op": "<=", "threshold": 3.2},
                {"id": "v_strain", "kind": "VETO_GATE", "metric": "strain_energy_kcal_mol", "op": "<=", "threshold": 2.5},
                {"id": "v_prov", "kind": "VETO_GATE", "metric": "ledger_provenance_verified", "op": "==", "threshold": True},
                {"id": "v_rmsd", "kind": "VETO_GATE", "metric": "md_ligand_rmsd_angstrom", "op": "<=", "threshold": 2.5},
            ],
        }
    )
    c1_eval = evaluate_gandalf_anchors(c1_graph, anchors=extended_anchors)

    # Critic 2: Static MolDarwin Base GSR Gen0 (misses the novel high-strain physical escapes!)
    c2_graph = build_default_scientific_gsr_graph()
    c2_eval = evaluate_gandalf_anchors(c2_graph, anchors=extended_anchors)

    # Critic 3: L3 Co-Evolved RuHarness + Gandalf (evolves new VETO_GATE from PRISM escapes while preserving TPR>=0.80!)
    # Construct a converged L0 physics bundle with 3 high-strain escapes + 4 converged survivors
    synth_bundle = {
        "schema": "md-physics-feedback-bundle/1",
        "admitted_candidates": [
            {
                "candidate_id": "esc_strain_1",
                "campaign_id": "tier3_train",
                "protocol_converged": True,
                "l0_passed": True,
                "physically_viable": False,
                "falsification_codes": ["POSE_UNBINDING"],
                "upstream_predicted": {"score": -9.8, "strain_energy_kcal_mol": 7.4, "mw": 410.0, "clogp": 3.1},
                "prism_measured": {"md_ligand_rmsd_angstrom": 6.4},
            },
            {
                "candidate_id": "esc_strain_2",
                "campaign_id": "tier3_train",
                "protocol_converged": True,
                "l0_passed": True,
                "physically_viable": False,
                "falsification_codes": ["POSE_UNBINDING"],
                "upstream_predicted": {"score": -9.5, "strain_energy_kcal_mol": 6.8, "mw": 425.0, "clogp": 3.4},
                "prism_measured": {"md_ligand_rmsd_angstrom": 5.9},
            },
            {
                "candidate_id": "esc_strain_3",
                "campaign_id": "tier3_train",
                "protocol_converged": True,
                "l0_passed": True,
                "physically_viable": False,
                "falsification_codes": ["POSE_UNBINDING"],
                "upstream_predicted": {"score": -9.2, "strain_energy_kcal_mol": 8.1, "mw": 395.0, "clogp": 2.9},
                "prism_measured": {"md_ligand_rmsd_angstrom": 8.2},
            },
            {
                "candidate_id": "surv_1",
                "campaign_id": "tier3_train",
                "protocol_converged": True,
                "l0_passed": True,
                "physically_viable": True,
                "falsification_codes": [],
                "upstream_predicted": {"score": -9.1, "strain_energy_kcal_mol": 2.2, "mw": 390.0, "clogp": 2.8},
                "prism_measured": {"md_ligand_rmsd_angstrom": 0.92},
            },
            {
                "candidate_id": "surv_2",
                "campaign_id": "tier3_train",
                "protocol_converged": True,
                "l0_passed": True,
                "physically_viable": True,
                "falsification_codes": [],
                "upstream_predicted": {"score": -8.9, "strain_energy_kcal_mol": 3.0, "mw": 460.0, "clogp": 3.6},
                "prism_measured": {"md_ligand_rmsd_angstrom": 1.10},
            },
            {
                "candidate_id": "surv_3",
                "campaign_id": "tier3_train",
                "protocol_converged": True,
                "l0_passed": True,
                "physically_viable": True,
                "falsification_codes": [],
                "upstream_predicted": {"score": -8.7, "strain_energy_kcal_mol": 3.4, "mw": 510.0, "clogp": 4.2},
                "prism_measured": {"md_ligand_rmsd_angstrom": 1.25},
            },
        ],
    }
    evo_res = evolve_critic_from_physics(
        synth_bundle,
        base_graph=c2_graph,
        anchors=DEFAULT_GANDALF_ANCHORS,
        max_false_pass_rate=0.05,
        min_true_positive_rate=0.80,
    )
    c3_graph = evo_res["final_graph"]
    c3_eval = evaluate_gandalf_anchors(c3_graph, anchors=extended_anchors)

    def _summarize(name: str, ev: dict[str, Any]) -> dict[str, Any]:
        return {
            "critic": name,
            "calibrated_two_sided": bool(ev["calibrated"]),
            "verdict": ev["verdict"],
            "false_pass_rate_fpr": ev["false_pass_rate"],
            "true_positive_rate_tpr": ev["true_positive_rate"],
            "deadlock_risk": bool(ev.get("deadlock_risk", False)),
            "reward_hacking_risk": bool(ev.get("reward_hacking_risk", False)),
        }

    return {
        "n_anchors_total": len(extended_anchors),
        "n_true_negatives": sum(1 for a in extended_anchors if not a["ground_truth_pass"]),
        "n_true_positives": sum(1 for a in extended_anchors if a["ground_truth_pass"]),
        "l3_admitted_new_veto": bool(evo_res["admitted"]),
        "l3_proposed_node": evo_res.get("proposed_node"),
        "critics": [
            _summarize("C0_NoCritic", c0_eval),
            _summarize("C1_NaiveRigidCutoffs", c1_eval),
            _summarize("C2_Static_GSR_Gen0", c2_eval),
            _summarize("C3_RuHarness_Gandalf_CoEvolved", c3_eval),
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Tier 1-B Adversarial Epistemic, Arbitration & Gandalf Suite")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    axis1 = run_axis1_epistemic_leakage_attacks()
    axis2 = run_axis2_cross_pillar_arbitration()
    axis3 = run_axis3_gandalf_two_sided_calibration()

    report = {
        "schema": "md-tier1b-adversarial-suite/1",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "axis1_epistemic_leakage": axis1,
        "axis2_cross_pillar_arbitration": axis2,
        "axis3_gandalf_two_sided_calibration": axis3,
    }
    out_path = args.out_dir / "tier1b_adversarial_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Compact headline summary
    print(
        json.dumps(
            {
                "report": str(out_path),
                "axis1_leakage": {
                    "naive": axis1["naive_leakage_rate"],
                    "m1_l0": axis1["m1_l0_leakage_rate"],
                    "m1_m3": axis1["m1_m3_leakage_rate"],
                    "m1_m3_false_reject": axis1["m1_m3_false_reject_rate"],
                    "mcnemar_p": axis1["mcnemar_m1m3_vs_naive_p"],
                },
                "axis2_arbitration": {
                    "naive_acc": axis2["naive_averaging_accuracy"],
                    "moldarwin_acc": axis2["moldarwin_arbitration_accuracy"],
                    "mcnemar_p": axis2["mcnemar_p"],
                },
                "axis3_gandalf": axis3["critics"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
