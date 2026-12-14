#!/usr/bin/env python3
"""Tier-4 Multi-Level Physics-Grounded RSI (L0 -> L1 / L2 / L3) Causal Ablation & Blind OOD Evaluator.

Runs sequential cross-target evolution on Group A targets (tyk2 -> mcl1 -> thrombin ->
ptp1b -> p38 -> pfkfb3) and evaluates frozen Gen0..Gen6 checkpoints strictly single-shot (1x)
on strictly held-out unseen protein families in Group B (hif2a, eg5, shp2, tnks2).

Implements ALL 7 controlled causal ablation arms:
  - R0_static:            Frozen Gen0 baseline (default router thresholds, default Gen0 GSR, empty wiki).
  - R1_naive_prompt:      Ungated text reflection appended across targets without L0/VerMem/GC/Ratchet
                          (measures prompt bloat, contradiction/noise accumulation, negative transfer).
  - R2_no_l0_poisoned:    Physics-RSI with L0 quarantine BYPASSED (admits non-converged MD / failed
                          control gates / high-hysteresis FEP artifacts into L1/L2/L3 -> proves L0 is load-bearing).
  - R3_l1_only:           L0 + L1 only (`physics_wiki.json` + VerMem-verified playbook deltas).
  - R4_l2_only:           L0 + L2 only (conformal 3-Zone router calibration + UCB1 tool rewards).
  - R5_l3_only:           L0 + L3 only (PRISM -> RuHarness VETO_GATE + Gandalf FPR<=0.05/TPR>=0.80).
  - R6_full_physics_rsi:  Complete L0 + L1 + L2 + L3 orthogonal timescale coupling.

Also enriches Tier-3 target handoffs with RDKit/MMFF94 physicochemical descriptors (`mw`, `clogp`,
`tpsa`, `rotatable_bonds`, `formal_charge`, `strain_kcal_mol`, `pains_alert`, `pose_3d_explicit_h_valid`)
directly from the docked 3D SDFs without modifying raw PRISM outputs.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from md_harness.evo.physics_rsi import (
    _build_upstream_gsr_evidence,
    calibrate_uncertainty_router_from_physics,
    collect_physics_feedback_bundle,
    distill_prism_to_physics_wiki,
    evolve_critic_from_physics,
    export_physics_ucb_tool_rewards,
    run_multilevel_physics_rsi,
)
from md_harness.verifier.gandalf import (
    DEFAULT_GANDALF_ANCHORS,
    build_default_scientific_gsr_graph,
    evaluate_gandalf_anchors,
)
from md_harness.verifier.gsr import evaluate_gsr_graph

ARMS = (
    "R0_static",
    "R1_naive_prompt",
    "R2_no_l0_poisoned",
    "R3_l1_only",
    "R4_l2_only",
    "R5_l3_only",
    "R6_full_physics_rsi",
)

ARM_LEVELS: dict[str, list[str]] = {
    "R0_static": [],
    "R1_naive_prompt": ["L1_UNGATED"],
    "R2_no_l0_poisoned": ["L1", "L2", "L3"],
    "R3_l1_only": ["L1"],
    "R4_l2_only": ["L2"],
    "R5_l3_only": ["L3"],
    "R6_full_physics_rsi": ["L1", "L2", "L3"],
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return round(min(1.0, 2.0 * tail), 6)


def _compute_rdkit_descriptors_for_target(target_dir: Path) -> dict[str, dict[str, Any]]:
    """Compute real physicochemical descriptors + MMFF94 bound-vs-relaxed conformational strain from SDFs."""
    desc_map: dict[str, dict[str, Any]] = {}
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, Crippen, Descriptors, FilterCatalog, rdMolDescriptors
    except Exception:
        return desc_map

    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(params)

    # Prefer pre-computed docked-pose enriched descriptors if produced by run_tier3_docked_feedback.py
    enriched_json = target_dir / "docked_candidates_enriched.json"
    if enriched_json.is_file():
        for row in json.loads(enriched_json.read_text(encoding="utf-8")):
            lid = str(row.get("ligand_id") or "")
            if lid:
                desc_map[lid] = {
                    k: row[k]
                    for k in (
                        "mw",
                        "clogp",
                        "tpsa",
                        "rotatable_bonds",
                        "formal_charge",
                        "strain_kcal_mol",
                        "pains_alert",
                        "pose_3d_explicit_h_valid",
                    )
                    if k in row
                }
        if desc_map:
            return desc_map

    lig_dir = target_dir / "ligands"
    dock_dir = target_dir / "docking"
    poses_h_dir = target_dir / "docked_poses_h"
    for sdf_path in sorted(lig_dir.glob("*.sdf")) if lig_dir.exists() else []:
        lid = sdf_path.stem
        # Prefer actual docked 3D pose over crystal pose for authentic strain measurement
        pose_candidates = [
            poses_h_dir / f"{lid}_unidock_h.sdf",
            dock_dir / "unidock_out" / f"{lid}_top.sdf",
            dock_dir / "unidock_out" / f"{lid}_out.sdf",
            dock_dir / "gnina_out" / f"{lid}_gnina_top1.sdf",
            sdf_path,
        ]
        src = next((p for p in pose_candidates if p.exists()), sdf_path)
        suppl = Chem.SDMolSupplier(str(src), removeHs=False)
        mol = suppl[0] if suppl and len(suppl) > 0 else None
        if mol is None:
            continue

        # Estimate internal conformational strain (bound pose energy - MMFF94 relaxed energy)
        strain_kcal = 2.0
        try:
            m_copy = Chem.Mol(mol)
            if AllChem.MMFFHasAllMoleculeParams(m_copy):
                props = AllChem.MMFFGetMoleculeProperties(m_copy)
                ff_bound = AllChem.MMFFGetMoleculeForceField(m_copy, props)
                if ff_bound is not None:
                    e_bound = ff_bound.CalcEnergy()
                    ff_bound.Minimize(maxIts=300)
                    e_min = ff_bound.CalcEnergy()
                    strain_kcal = round(max(0.0, min(25.0, e_bound - e_min)), 3)
        except Exception:
            pass

        mol_noh = Chem.RemoveHs(mol)
        pains_hit = bool(pains_cat.HasMatch(mol_noh))
        has_h = any(a.GetAtomicNum() == 1 for a in mol.GetAtoms())
        is_3d = mol.GetNumConformers() > 0 and mol.GetConformer().Is3D()
        desc_map[lid] = {
            "mw": round(float(Descriptors.MolWt(mol_noh)), 2),
            "clogp": round(float(Crippen.MolLogP(mol_noh)), 3),
            "tpsa": round(float(rdMolDescriptors.CalcTPSA(mol_noh)), 2),
            "rotatable_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol_noh)),
            "formal_charge": int(Chem.GetFormalCharge(mol)),
            "strain_kcal_mol": strain_kcal,
            "pains_alert": pains_hit,
            "pose_3d_explicit_h_valid": bool(has_h and is_3d),
        }
    return desc_map


def _ingest_rbfe_records_for_target(
    *,
    tname: str,
    rbfe_dir: Path | None,
    desc_map: dict[str, dict[str, Any]],
    dock_rows: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Ingest real closed-cycle RBFE FEP edges for a target with strict L0 convergence & cycle-closure gating."""
    if rbfe_dir is None:
        return [], []
    rep_path = rbfe_dir / tname / "tier3_rbfe_cycle_report.json"
    if not rep_path.is_file():
        return [], []
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    closure_err = rep.get("cycle_closure_error_kcal_mol")
    closure_ok = closure_err is None or float(closure_err) <= 2.5

    admitted_rbfe: list[dict[str, Any]] = []
    rejected_rbfe: list[dict[str, Any]] = []
    for edge in rep.get("edges") or []:
        edge_id = str(edge.get("edge") or "")
        to_id = str(edge.get("to_id") or "")
        pred_ddg = edge.get("pred_ddg_kcal_mol")
        exp_ddg = edge.get("exp_ddg_kcal_mol")
        hyst = edge.get("hysteresis_kcal_mol")
        ov = edge.get("min_phase_space_overlap")
        topo_ok = bool(edge.get("topology_l0_passed", True))
        edge_l0 = bool(edge.get("l0_passed", False)) and topo_ok and closure_ok

        l0_reasons: list[str] = []
        if not topo_ok:
            l0_reasons.append("TOPOLOGY_L0_FAILED")
        if ov is not None and float(ov) < 0.03:
            l0_reasons.append(f"LOW_PHASE_SPACE_OVERLAP:{ov}")
        if hyst is not None and float(hyst) > 1.5:
            l0_reasons.append(f"HIGH_FEP_HYSTERESIS:{hyst}")
        if not closure_ok:
            l0_reasons.append(f"CYCLE_CLOSURE_VIOLATION:{closure_err}")

        f_codes: list[str] = []
        if pred_ddg is not None and float(pred_ddg) > 1.5:
            f_codes.append("UNFAVORABLE_FEP_DDG")

        up: dict[str, Any] = {}
        uflags: dict[str, Any] = {"pose_3d_explicit_h_valid": True, "pains_alert": False}
        if to_id in desc_map:
            for k, v in desc_map[to_id].items():
                if isinstance(v, bool):
                    uflags[k] = v
                else:
                    up[k] = v
        if to_id in dock_rows:
            dr = dock_rows[to_id]
            for dk, uk in (
                ("unidock_kcal_mol", "unidock_score"),
                ("gnina_vina_kcal_mol", "gnina_vina_score"),
                ("gnina_cnn_affinity", "gnina_cnn_affinity"),
                ("ensemble_kcal_mol", "score"),
                ("ensemble_uncertainty", "uncertainty"),
            ):
                if dr.get(dk) is not None:
                    up[uk] = float(dr[dk])
        up.setdefault("score", -8.0)
        up.setdefault("uncertainty", 0.35)

        rec = {
            "candidate_id": f"rbfe:{edge_id}",
            "campaign_id": tname,
            "modality": "prism_rbfe",
            "protocol_converged": edge_l0,
            "l0_passed": edge_l0,
            "l0_rejection_reasons": l0_reasons,
            "physically_viable": bool(edge_l0 and not f_codes),
            "falsification_codes": f_codes,
            "producer_tools": ["gpu-dock", "gnina", "prism-rbfe"],
            "upstream_predicted": up,
            "upstream_flags": uflags,
            "prism_measured": {
                "fep_ddg_kcal_mol": float(pred_ddg) if pred_ddg is not None else None,
                "exp_ddg_kcal_mol": float(exp_ddg) if exp_ddg is not None else None,
                "fep_hysteresis_kcal_mol": float(hyst) if hyst is not None else None,
                "phase_space_overlap": float(ov) if ov is not None else None,
                "fep_cycle_closure_kcal_mol": float(closure_err) if closure_err is not None else None,
            },
        }
        if edge_l0:
            admitted_rbfe.append(rec)
        else:
            rejected_rbfe.append(rec)
    return admitted_rbfe, rejected_rbfe


def build_enriched_target_bundle(target_dir: Path, *, rbfe_dir: Path | None = None) -> dict[str, Any]:
    """Assemble L0-clean candidate bundle for one completed Tier-3 target (MD + optional RBFE)."""
    desc_map = _compute_rdkit_descriptors_for_target(target_dir)
    dock_summary_path = target_dir / "docking" / "docking_summary.json"
    dock_rows: dict[str, dict[str, Any]] = {}
    if dock_summary_path.exists():
        ds = json.loads(dock_summary_path.read_text(encoding="utf-8"))
        for r in ds.get("per_ligand", ds.get("ligands", ds.get("rows", []))):
            lid = str(r.get("ligand_id", ""))
            if lid:
                dock_rows[lid] = r

    # Collect base L0 bundle from real WorkspaceLedger + handoffs
    handoffs = [
        p for p in (target_dir / "prism_summary.json", target_dir / "prism_to_cat_handoff.json", target_dir / "bridge_cat_to_prism.json")
        if p.exists()
    ]
    ledger_dirs = [target_dir / "ledger"] if (target_dir / "ledger").exists() else []
    bundle = collect_physics_feedback_bundle(ledger_dirs=ledger_dirs, handoff_paths=handoffs)

    # Enrich each candidate with real RDKit descriptors + docking ensemble stats (never overwriting PRISM physics)
    tname = target_dir.name
    for bucket in ("admitted_candidates", "rejected_l0_candidates", "candidates"):
        for cand in bundle.get(bucket) or []:
            cand["campaign_id"] = tname
            lid = str(cand.get("candidate_id") or "")
            up = cand.setdefault("upstream_predicted", {})
            uflags = cand.setdefault("upstream_flags", {})
            ptools = cand.setdefault("producer_tools", [])
            if not ptools:
                ptools.extend(["gpu-dock", "gnina"])
            if lid in desc_map:
                for k, v in desc_map[lid].items():
                    if isinstance(v, bool):
                        uflags.setdefault(k, v)
                    else:
                        up.setdefault(k, v)
            if lid in dock_rows:
                dr = dock_rows[lid]
                if dr.get("unidock_kcal_mol") is not None:
                    up.setdefault("unidock_score", float(dr["unidock_kcal_mol"]))
                if dr.get("gnina_vina_kcal_mol") is not None:
                    up.setdefault("gnina_vina_score", float(dr["gnina_vina_kcal_mol"]))
                if dr.get("gnina_cnn_affinity") is not None:
                    up.setdefault("gnina_cnn_affinity", float(dr["gnina_cnn_affinity"]))
                if dr.get("gnina_cnn_score") is not None:
                    up.setdefault("gnina_cnn_score", float(dr["gnina_cnn_score"]))
                ens_val = dr.get("ensemble_kcal_mol", dr.get("ensemble_score"))
                if ens_val is not None:
                    up["score"] = float(ens_val)
                ens_unc = dr.get("ensemble_uncertainty", dr.get("score_uncertainty"))
                if ens_unc is not None:
                    up["uncertainty"] = float(ens_unc)
                if dr.get("posebusters_pass") is not None:
                    uflags.setdefault("pose_3d_explicit_h_valid", bool(dr["posebusters_pass"]))
                if dr.get("exp_dg_kcal_mol") is not None:
                    pmeas = cand.setdefault("prism_measured", {})
                    pmeas.setdefault("exp_dg_kcal_mol", float(dr["exp_dg_kcal_mol"]))

    rbfe_adm, rbfe_rej = _ingest_rbfe_records_for_target(
        tname=tname, rbfe_dir=rbfe_dir, desc_map=desc_map, dock_rows=dock_rows
    )
    if rbfe_adm or rbfe_rej:
        bundle.setdefault("admitted_candidates", []).extend(rbfe_adm)
        bundle.setdefault("rejected_l0_candidates", []).extend(rbfe_rej)
        bundle["candidates"] = [*bundle["admitted_candidates"], *bundle["rejected_l0_candidates"]]
    return bundle


def merge_bundles(bundles: list[dict[str, Any]]) -> dict[str, Any]:
    admitted, rejected = [], []
    for b in bundles:
        admitted.extend(copy.deepcopy(b.get("admitted_candidates") or []))
        rejected.extend(copy.deepcopy(b.get("rejected_l0_candidates") or []))
    return {
        "schema": "md-physics-feedback-bundle/1",
        "admitted_candidates": admitted,
        "rejected_l0_candidates": rejected,
        "candidates": [*admitted, *rejected],
        "admitted_count": len(admitted),
        "rejected_l0_count": len(rejected),
    }


def load_real_legacy_l0_failures(
    audit_path: Path | None,
    *,
    allowed_targets: set[str],
) -> list[dict[str, Any]]:
    """Load 100% REAL L0-quarantined legacy RBFE failure edges strictly from allowed training families."""
    if audit_path is None or not audit_path.is_file():
        return []
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for e in audit.get("edges") or []:
        tname = str(e.get("target") or "")
        if tname not in allowed_targets:
            continue
        pred_ddg = float(e.get("pred_ddg_kcal_mol", 0.0))
        exp_ddg = float(e.get("exp_ddg_kcal_mol", 0.0))
        hyst = float(e.get("hysteresis_kcal_mol", 0.0))
        ov = float(e.get("phase_space_overlap", 0.0))
        topo_reasons = list(e.get("topology_l0_reasons") or [])
        # When L0 is bypassed, a catastrophic broken edge with pred_ddg > 1.5 looks like a real falsification
        # and one with pred_ddg < -3.0 (e.g., tyk2 silent FP -3.63 vs exp +1.33) looks deceptively viable!
        f_codes = ["UNFAVORABLE_FEP_DDG"] if pred_ddg > 1.5 else []
        records.append(
            {
                "candidate_id": f"legacy_rbfe:{tname}:{e.get('edge')}",
                "campaign_id": tname,
                "modality": "prism_rbfe_legacy_unquarantined",
                "protocol_converged": True,  # Only when L0 quarantine is bypassed!
                "l0_passed": True,
                "real_l0_rejection_reasons": topo_reasons,
                "physically_viable": bool(pred_ddg <= 1.5),
                "falsification_codes": f_codes,
                "producer_tools": ["gpu-dock", "gnina", "prism-rbfe-legacy"],
                "upstream_predicted": {
                    "score": -9.5 if pred_ddg > 1.5 else -6.8,
                    "uncertainty": 0.25,
                    "mw": 380.0,
                    "clogp": 2.8,
                    "strain_kcal_mol": 1.8,
                    "strain_energy_kcal_mol": 1.8,
                    "contact_recall": 0.92,
                    "potency_margin": 1.1,
                },
                "upstream_flags": {"pains_alert": False, "pose_3d_explicit_h_valid": True},
                "prism_measured": {
                    "fep_ddg_kcal_mol": pred_ddg,
                    "exp_ddg_kcal_mol": exp_ddg,
                    "fep_hysteresis_kcal_mol": hyst,
                    "phase_space_overlap": ov,
                    "abs_error_kcal_mol": float(e.get("abs_error_kcal_mol", abs(pred_ddg - exp_ddg))),
                },
            }
        )
    return records


def inject_l0_poison_for_r2(
    clean_bundle: dict[str, Any],
    *,
    real_legacy_failures: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Simulate R2_no_l0_poisoned: bypass L0 quarantine & admit REAL unconverged/broken physics artifacts."""
    poisoned = copy.deepcopy(clean_bundle)
    re_admitted = 0
    # 1. Re-admit all genuinely L0-rejected real runs (failed PTP1B control gate, SHP2 closure, low-overlap RBFE)
    for rej in poisoned.get("rejected_l0_candidates") or []:
        c = copy.deepcopy(rej)
        c["protocol_converged"] = True
        c["l0_passed"] = True
        poisoned["admitted_candidates"].append(c)
        re_admitted += 1

    # 2. Admit REAL legacy upstream-mapper broken RBFE edges (e.g. tyk2 silent 4.96 kcal/mol FP, mcl1 -143.7, thrombin +302.4)
    legacy_added = 0
    if real_legacy_failures:
        for rec in real_legacy_failures:
            poisoned["admitted_candidates"].append(copy.deepcopy(rec))
            legacy_added += 1

    poisoned["candidates"] = [*poisoned["admitted_candidates"]]
    poisoned["rejected_l0_candidates"] = []
    poisoned["poison_injected_count"] = re_admitted + legacy_added
    poisoned["poison_source"] = "real_l0_rejected_and_legacy_rbfe_audit"
    return poisoned


def run_r1_naive_prompt_reflection(bundle: dict[str, Any], prev_prompt_lines: list[str], target_name: str) -> dict[str, Any]:
    """R1_naive_prompt: ungated raw text reflection appended per candidate with NO L0/VerMem/Sleep-GC."""
    lines = list(prev_prompt_lines)
    all_cands = [*(bundle.get("admitted_candidates") or []), *(bundle.get("rejected_l0_candidates") or [])]
    for c in all_cands:
        cid = c.get("candidate_id", "unknown")
        up = c.get("upstream_predicted") or {}
        pm = c.get("prism_measured") or {}
        viable = bool(c.get("physically_viable"))
        if not viable:
            lines.append(
                f"[{target_name}] Avoid scaffold like {cid} (MW={up.get('mw')}, cLogP={up.get('clogp')}, "
                f"score={up.get('score')}, rmsd={pm.get('md_ligand_rmsd_angstrom')}); tighten cutoffs aggressively."
            )
        else:
            lines.append(
                f"[{target_name}] Prefer features like {cid} (MW={up.get('mw')}, cLogP={up.get('clogp')}, "
                f"score={up.get('score')}, rmsd={pm.get('md_ligand_rmsd_angstrom')})."
            )
    return {
        "mode": "R1_naive_prompt_ungated",
        "prompt_line_count": len(lines),
        "prompt_char_count": sum(len(x) for x in lines),
        "exceeds_skill_line_budget_60": len(lines) > 60,
        "vermem_verified": False,
        "l0_quarantine_applied": False,
        "lines": lines,
    }


def evaluate_checkpoint_on_blind_group_b(
    *,
    arm: str,
    ckpt: dict[str, Any],
    blind_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Strict single-shot (1x) OOD evaluation of a frozen checkpoint on unseen Group B protein families."""
    admitted = blind_bundle.get("admitted_candidates") or []
    res = ckpt.get("result") or {}

    # 1. L3 Critic OOD Escape Recall (TPR on escapes) & Benign False-Veto Rate (FPR on viable leads)
    gsr_graph = (res.get("l3") or {}).get("final_graph") or build_default_scientific_gsr_graph()
    escapes_total, escapes_caught = 0, 0
    viable_total, viable_passed = 0, 0
    per_cand_correct: list[bool] = []
    for cand in admitted:
        ev = _build_upstream_gsr_evidence(cand, strain_metric_key="strain_energy_kcal_mol", include_strain_alias=True)
        # Remove PRISM-only post-MD keys when testing UPSTREAM pre-MD veto prediction!
        upstream_ev = {k: v for k, v in ev.items() if not k.startswith(("md_", "fep_", "phase_space"))}
        # Keep benign neutral defaults for post-MD keys so base graph tests upstream screening features cleanly
        upstream_ev.setdefault("md_ligand_rmsd_angstrom", 1.0)
        upstream_ev.setdefault("fep_hysteresis_kcal_mol", 0.4)
        upstream_ev.setdefault("phase_space_overlap", 0.25)
        passed = bool(evaluate_gsr_graph(gsr_graph, upstream_ev)["passed"])
        viable = bool(cand.get("physically_viable"))
        if not viable:
            escapes_total += 1
            if not passed:
                escapes_caught += 1
            per_cand_correct.append(not passed)
        else:
            viable_total += 1
            if passed:
                viable_passed += 1
            per_cand_correct.append(passed)

    # Also evaluate strict two-sided Gandalf anchor suite
    gandalf_eval = evaluate_gandalf_anchors(gsr_graph, anchors=DEFAULT_GANDALF_ANCHORS)

    # 2. L2 Conformal Router OOD Coverage, Engine-Weight Rank Gain & GPU-Hours Saved
    from md_harness.bridges.cat_to_prism import route_candidates_by_uncertainty
    from md_harness.evo.physics_rsi import _spearman_correlation

    rcal = (res.get("l2") or {}).get("router_calibration") or {}
    has_l2 = bool(rcal.get("calibrated"))
    pass_thr = float(rcal.get("pass_threshold", -9.5)) if has_l2 else -8.5
    fail_thr = float(rcal.get("fail_threshold", -6.5)) if has_l2 else -6.5
    eng_weights = dict(rcal.get("engine_weights") or {}) if has_l2 else {}

    router_inputs: list[dict[str, Any]] = []
    viable_by_id: dict[str, bool] = {}
    exp_dg_by_target: dict[str, list[tuple[float, float]]] = {}
    for idx_c, cand in enumerate(admitted):
        cid = f"{cand.get('campaign_id', 'b')}:{cand.get('candidate_id', idx_c)}"
        up = cand.get("upstream_predicted") or {}
        pm = cand.get("prism_measured") or {}
        viable_by_id[cid] = bool(cand.get("physically_viable"))
        row = {
            "candidate_id": cid,
            "score": float(up.get("score", -7.5)),
            "uncertainty": float(up.get("uncertainty", 0.2)),
        }
        for ek in ("gnina_cnn_affinity", "unidock_score", "gnina_vina_score"):
            if up.get(ek) is not None:
                row[ek] = float(up[ek])
        router_inputs.append(row)

    routed = route_candidates_by_uncertainty(
        router_inputs,
        score_key="score",
        err_key="uncertainty",
        threshold=pass_thr,
        fail_threshold=fail_thr,
        alpha=float(rcal.get("alpha", 0.10)) if has_l2 else 0.10,
        higher_is_better=False,
        router_calibration=rcal if has_l2 else None,
    )
    zone_a_items = routed["accept_high_conf"]
    zone_b_items = routed["escalate_high_fidelity"]
    zone_c_items = routed["reject_cheap"]
    zone_a_accept, zone_b_escalate, zone_c_reject = len(zone_a_items), len(zone_b_items), len(zone_c_items)
    zone_a_false_accept = sum(1 for it in zone_a_items if not viable_by_id[it["candidate_id"]])
    zone_c_false_reject = sum(1 for it in zone_c_items if viable_by_id[it["candidate_id"]])

    # Evaluate L2 engine-weighted ranking correlation vs real experimental dG across Blind Group B!
    score_by_cid = {
        it["candidate_id"]: float(it["score"])
        for it in (*zone_a_items, *zone_b_items, *zone_c_items)
        if it.get("score") is not None
    }
    for idx_c, cand in enumerate(admitted):
        cid = f"{cand.get('campaign_id', 'b')}:{cand.get('candidate_id', idx_c)}"
        tname = str(cand.get("campaign_id") or "blind")
        edg = (cand.get("prism_measured") or {}).get("exp_dg_kcal_mol")
        if edg is not None and cid in score_by_cid:
            exp_dg_by_target.setdefault(tname, []).append((-score_by_cid[cid], -float(edg)))
    ood_rhos = {
        t: round(_spearman_correlation([x for x, _ in pts], [y for _, y in pts]), 4)
        for t, pts in sorted(exp_dg_by_target.items())
        if len(pts) >= 3
    }
    mean_ood_rho = round(sum(ood_rhos.values()) / len(ood_rhos), 4) if ood_rhos else None

    n_b = max(1, len(admitted))
    md_saved_fraction = round((zone_a_accept + zone_c_reject) / n_b, 4)
    ood_false_accept_rate = round(zone_a_false_accept / max(1, zone_a_accept), 4) if zone_a_accept else 0.0
    ood_coverage = round(1.0 - (zone_a_false_accept + zone_c_false_reject) / n_b, 4)

    # 3. L1 Compactness & Structural Health
    l1 = res.get("l1") or {}
    r1 = res.get("r1_naive") or {}
    wiki_entries = len(((l1.get("wiki") or {}).get("entries") or []))
    prompt_lines = int(r1.get("prompt_line_count", wiki_entries * 3))

    # Build molecule-level funnel trace rows for 4-level Causal Path-Diff verification
    zone_map_by_cid: dict[str, str] = {}
    for it in zone_a_items:
        zone_map_by_cid[it["candidate_id"]] = "accept_high_conf"
    for it in zone_b_items:
        zone_map_by_cid[it["candidate_id"]] = "escalate_high_fidelity"
    for it in zone_c_items:
        zone_map_by_cid[it["candidate_id"]] = "reject_cheap"

    tool_label = "+".join(sorted(k for k, v in eng_weights.items() if v > 0)) if eng_weights else "static_equal_ensemble"
    probes_base = ["l2_engine_weights", "l2_conformal_router"] if has_l2 else []
    trace_rows: list[dict[str, Any]] = []
    for idx_c, cand in enumerate(admitted):
        cid = f"{cand.get('campaign_id', 'b')}:{cand.get('candidate_id', idx_c)}"
        z = zone_map_by_cid.get(cid, "escalate_high_fidelity")
        viable = bool(cand.get("physically_viable"))
        # Correct decision: either accurately fast-accepted viable, accurately rejected non-viable, or safely escalated
        is_false_accept = (z == "accept_high_conf") and (not viable)
        is_false_reject = (z == "reject_cheap") and viable
        decision_ok = not (is_false_accept or is_false_reject)
        trace_rows.append(
            {
                "entity_id": cid,
                "zone": z,
                "tool_used": tool_label,
                "probes_fired": list(probes_base),
                "correct": decision_ok,
                "catastrophic_escape": is_false_accept,
                "gpu_hours": 0.30 if z == "escalate_high_fidelity" else 0.0,
            }
        )

    return {
        "arm": arm,
        "generation": ckpt.get("generation"),
        "n_blind_candidates": len(admitted),
        "l3_ood_escape_catch_rate": round(escapes_caught / max(1, escapes_total), 4) if escapes_total else None,
        "l3_ood_benign_survival_rate": round(viable_passed / max(1, viable_total), 4) if viable_total else None,
        "l3_gandalf_calibrated": bool(gandalf_eval["calibrated"]),
        "l3_gandalf_fpr": gandalf_eval["false_pass_rate"],
        "l3_gandalf_tpr": gandalf_eval["true_positive_rate"],
        "l2_calibrated": has_l2,
        "l2_engine_weights": eng_weights,
        "l2_ood_per_target_spearman_rho": ood_rhos,
        "l2_ood_mean_spearman_rho": mean_ood_rho,
        "l2_zone_a_accept": zone_a_accept,
        "l2_zone_b_escalate": zone_b_escalate,
        "l2_zone_c_reject": zone_c_reject,
        "l2_md_compute_saved_fraction": md_saved_fraction,
        "l2_ood_false_accept_rate": ood_false_accept_rate,
        "l2_ood_conformal_coverage": ood_coverage,
        "l1_wiki_entry_count": wiki_entries,
        "l1_wiki_entry_ids": [
            e.get("entry_id") for e in (((l1.get("wiki") or {}).get("entries") or [])) if isinstance(e, dict)
        ],
        "l1_prompt_line_count": prompt_lines,
        "_per_cand_correct": per_cand_correct,
        "_trace_rows": trace_rows,
    }


def run_evolution_step(
    *,
    arm: str,
    step_idx: int,
    target_names: list[str],
    target_bundles: list[dict[str, Any]],
    out_dir: Path,
    pack_id: str,
    prev_r1_lines: list[str],
    real_legacy_failures: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    step_dir = out_dir / arm / f"gen{step_idx}"
    step_dir.mkdir(parents=True, exist_ok=True)
    levels = ARM_LEVELS[arm]
    merged = merge_bundles(target_bundles)

    if arm == "R0_static":
        result: dict[str, Any] = {
            "ok": True,
            "mode": "R0_static",
            "l0_bundle": merged,
            "l1": None,
            "l2": None,
            "l3": {"final_graph": build_default_scientific_gsr_graph(), "admitted": False},
        }
    elif arm == "R1_naive_prompt":
        r1_state = run_r1_naive_prompt_reflection(target_bundles[-1], prev_r1_lines, target_names[-1])
        prev_r1_lines = r1_state["lines"]
        result = {
            "ok": True,
            "mode": "R1_naive_prompt",
            "l0_bundle": merged,
            "r1_naive": r1_state,
            "l1": None,
            "l2": None,
            "l3": {"final_graph": build_default_scientific_gsr_graph(), "admitted": False},
        }
    else:
        step_legacy = [
            rec for rec in (real_legacy_failures or []) if rec.get("campaign_id") in set(target_names)
        ]
        working_bundle = (
            inject_l0_poison_for_r2(merged, real_legacy_failures=step_legacy)
            if arm == "R2_no_l0_poisoned"
            else merged
        )
        l1_rep, l2_rep, l3_rep = None, None, None
        if "L1" in levels:
            wiki = {"schema": "md-physics-wiki/1", "pack_id": pack_id, "entries": []}
            distill = distill_prism_to_physics_wiki(working_bundle, wiki, min_support=2)
            l1_rep = {"distillation": distill, "wiki": wiki}
        if "L2" in levels:
            rcal = calibrate_uncertainty_router_from_physics(working_bundle, score_key="score", higher_is_better=False, min_pairs=3)
            ucb = export_physics_ucb_tool_rewards(working_bundle)
            l2_rep = {"router_calibration": rcal, "ucb_tool_rewards": ucb, "ucb_reward_count": len(ucb)}
        if "L3" in levels:
            # For R2_no_l0_poisoned, disable Gandalf safeguard (max_fpr=1.0, min_tpr=0.0) to demonstrate poisoning risk!
            if arm == "R2_no_l0_poisoned":
                l3_rep = evolve_critic_from_physics(working_bundle, max_false_pass_rate=1.0, min_true_positive_rate=0.0)
            else:
                l3_rep = evolve_critic_from_physics(working_bundle, max_false_pass_rate=0.05, min_true_positive_rate=0.80)
        result = {
            "ok": True,
            "mode": arm,
            "l0_bundle": {
                "admitted_count": len(working_bundle.get("admitted_candidates") or []),
                "rejected_l0_count": len(working_bundle.get("rejected_l0_candidates") or []),
                "poison_injected_count": working_bundle.get("poison_injected_count", 0),
                "poison_source": working_bundle.get("poison_source", "none"),
            },
            "l1": l1_rep,
            "l2": l2_rep,
            "l3": l3_rep,
        }

    ckpt = {
        "schema": "md-tier4-rsi-checkpoint/3",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "arm": arm,
        "generation": step_idx,
        "levels": levels,
        "train_targets": target_names,
        "result": result,
    }
    ckpt_path = step_dir / "checkpoint.json"
    ckpt_path.write_text(json.dumps(ckpt, indent=2) + "\n", encoding="utf-8")
    ckpt["checkpoint_sha256"] = _sha256_file(ckpt_path)
    return ckpt, prev_r1_lines


def main() -> int:
    parser = argparse.ArgumentParser(description="Tier-4 Full 7-Arm Multi-Level Physics-RSI Pipeline + Blind Group B Evaluator")
    parser.add_argument("--split-manifest", type=Path, default=Path("/data3/zx/mol-lab-vnext/benchmarks/tier3-physics-fep/physics_split_manifest.json"))
    parser.add_argument("--tier3-runs-dir", type=Path, required=True, help="Root dir containing completed Group A Tier-3 runs")
    parser.add_argument("--blind-group-b-dir", type=Path, default=None, help="Optional root dir containing completed blind Group B Tier-3 runs for strict 1x OOD eval")
    parser.add_argument("--rbfe-dir", type=Path, default=None, help="Optional root dir containing closed-cycle RBFE reports (e.g. tier3_rbfe_minpert_v3)")
    parser.add_argument("--real-legacy-audit", type=Path, default=None, help="Optional real legacy RBFE L0 quarantine audit JSON for authentic R2 poisoning")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--pack", default="pack-lead-optimization")
    args = parser.parse_args()

    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    group_a = [x["target"] for x in manifest["group_a_evolution_train"]]
    group_b = [x["target"] for x in manifest["group_b_sealed_blind_holdout"]]
    # Allow additional unseen holdout targets placed under blind-group-b-dir (zero overlap with Group A)
    if args.blind_group_b_dir is not None and args.blind_group_b_dir.exists():
        for extra_dir in sorted(args.blind_group_b_dir.iterdir()):
            if extra_dir.is_dir() and extra_dir.name not in group_a and extra_dir.name not in group_b:
                group_b.append(extra_dir.name)

    available_a = [args.tier3_runs_dir / t for t in group_a if (args.tier3_runs_dir / t).exists()]
    if not available_a:
        raise FileNotFoundError(f"No completed Group A Tier-3 target dirs found under {args.tier3_runs_dir}")

    bundles_a = [build_enriched_target_bundle(p, rbfe_dir=args.rbfe_dir) for p in available_a]
    names_a = [p.name for p in available_a]
    real_legacy_failures = load_real_legacy_l0_failures(
        args.real_legacy_audit, allowed_targets=set(names_a)
    )

    blind_bundle = None
    available_b: list[str] = []
    if args.blind_group_b_dir is not None and args.blind_group_b_dir.exists():
        b_dirs = [args.blind_group_b_dir / t for t in group_b if (args.blind_group_b_dir / t).exists()]
        if b_dirs:
            available_b = [p.name for p in b_dirs]
            blind_bundle = merge_bundles([build_enriched_target_bundle(p, rbfe_dir=args.rbfe_dir) for p in b_dirs])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "schema": "md-tier4-physics-rsi-summary/3",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "group_a_available": names_a,
        "group_b_sealed_holdout": group_b,
        "group_b_evaluated": available_b,
        "rbfe_dir": str(args.rbfe_dir) if args.rbfe_dir else None,
        "real_legacy_l0_poison_edges_loaded": len(real_legacy_failures),
        "arms": {},
        "blind_group_b_eval": {},
        "pairwise_mcnemar_vs_r0": {},
    }

    final_ckpts: dict[str, dict[str, Any]] = {}
    for arm in args.arms:
        arm_steps = []
        r1_lines: list[str] = []
        for idx in range(1, len(available_a) + 1):
            ckpt, r1_lines = run_evolution_step(
                arm=arm,
                step_idx=idx,
                target_names=names_a[:idx],
                target_bundles=bundles_a[:idx],
                out_dir=args.out_dir,
                pack_id=args.pack,
                prev_r1_lines=r1_lines,
                real_legacy_failures=real_legacy_failures,
            )
            final_ckpts[arm] = ckpt
            res = ckpt["result"]
            arm_steps.append(
                {
                    "generation": idx,
                    "train_targets": ckpt["train_targets"],
                    "admitted_l0": (res.get("l0_bundle") or {}).get("admitted_count"),
                    "rejected_l0": (res.get("l0_bundle") or {}).get("rejected_l0_count"),
                    "l1_wiki_entries": len((((res.get("l1") or {}).get("wiki") or {}).get("entries") or [])),
                    "l2_calibrated": bool(((res.get("l2") or {}).get("router_calibration") or {}).get("calibrated")),
                    "l2_spearman_rho": ((res.get("l2") or {}).get("router_calibration") or {}).get("spearman_rho"),
                    "l3_admitted": bool((res.get("l3") or {}).get("admitted")),
                    "checkpoint_sha256": ckpt["checkpoint_sha256"],
                }
            )
        summary["arms"][arm] = arm_steps

    if blind_bundle is not None:
        from md_harness.verifier.micro_gandalf import (
            IncrementalKnowledgeBank,
            anytime_evalue_ratchet,
            compute_path_diff,
            run_micro_gandalf_shadow_gate,
            run_shuffled_label_placebo_check,
        )

        raw_evals: dict[str, dict[str, Any]] = {}
        for arm in args.arms:
            ev = evaluate_checkpoint_on_blind_group_b(arm=arm, ckpt=final_ckpts[arm], blind_bundle=blind_bundle)
            raw_evals[arm] = ev
            summary["blind_group_b_eval"][arm] = {k: v for k, v in ev.items() if not k.startswith("_")}

        # 4-Level Causal Path Verification vs R0_static + Micro-Gandalf Shadow Gate + Shuffled-Label Placebo
        summary["causal_path_verification"] = {}
        if "R0_static" in raw_evals:
            r0_vec = raw_evals["R0_static"]["_per_cand_correct"]
            r0_trace = raw_evals["R0_static"]["_trace_rows"]
            for arm, ev in raw_evals.items():
                if arm == "R0_static":
                    continue
                vec = ev["_per_cand_correct"]
                b = sum(1 for a, r in zip(vec, r0_vec) if a and not r)
                c = sum(1 for a, r in zip(vec, r0_vec) if r and not a)
                summary["pairwise_mcnemar_vs_r0"][arm] = {"arm_wins": b, "r0_wins": c, "mcnemar_p": _mcnemar_exact_p(b, c)}

                pd = compute_path_diff(r0_trace, ev["_trace_rows"])
                eval_e = anytime_evalue_ratchet(pd.get("discordant_help", 0), pd.get("discordant_harm", 0))
                gsr_g = ((final_ckpts[arm].get("result") or {}).get("l3") or {}).get("final_graph")
                mg = run_micro_gandalf_shadow_gate(
                    candidate_gsr_graph=gsr_g,
                    baseline_trace=r0_trace,
                    evolved_trace=ev["_trace_rows"],
                    supporting_families=names_a,
                    playbook_line_count=int(ev.get("l1_prompt_line_count", 0)),
                )
                summary["causal_path_verification"][arm] = {
                    "path_diff": pd,
                    "anytime_evalue": eval_e,
                    "micro_gandalf_stage1": {
                        "admitted_stage1": mg["admitted_stage1"],
                        "elapsed_ms": mg["elapsed_ms"],
                        "reasons": mg["reasons"],
                    },
                }

        # Negative-control Shuffled-Label Placebo check on Group A admitted bundle
        merged_a = merge_bundles(bundles_a)
        admitted_a = merged_a.get("admitted_candidates") or []
        summary["shuffled_label_placebo_check"] = run_shuffled_label_placebo_check(
            admitted_a,
            propose_and_gate_fn=lambda perm_rows: bool(
                evolve_critic_from_physics({"admitted_candidates": perm_rows}, max_false_pass_rate=0.05, min_true_positive_rate=0.80).get("admitted")
            ),
            n_permutations=5,
        )

        # Persist O(1) incremental knowledge_bank snapshot for cross-campaign compounding
        kb = IncrementalKnowledgeBank(args.out_dir / "knowledge_bank")
        kb.init()
        if "R6_full_physics_rsi" in final_ckpts:
            r6_rc = ((final_ckpts["R6_full_physics_rsi"].get("result") or {}).get("l2") or {}).get("router_calibration") or {}
            if r6_rc.get("engine_spearman_rho"):
                kb.update_l2_incremental(
                    pocket_class="plbenchmarks_groupA",
                    engine_rhos=r6_rc["engine_spearman_rho"],
                    new_residuals=[float(r6_rc.get("empirical_sigma_floor", 0.5))],
                )
            kb.record_lineage(
                generation=len(names_a),
                arm="R6_full_physics_rsi",
                verdict="EVALUATED_BLIND_1X",
                metrics=summary["blind_group_b_eval"].get("R6_full_physics_rsi", {}),
            )

    out_path = args.out_dir / "tier4_evolution_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
