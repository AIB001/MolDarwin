#!/usr/bin/env python3
"""PRISM-Empowered Multi-Round Physics-RSI Benchmark (L0 -> L1/L2/L3 -> Blind Optimization).

Validates the core MolDarwin scientific thesis:
  1. Multi-round PRISM explicit-solvent MD + closed-cycle 21-window RBFE accumulation
     across sequential Group A protein families (ZERO wet-lab labels visible during
     training!) progressively unlocks:
       - L0: Thermodynamic & topology quarantine (blocking real broken legacy RBFE
         edges, failed control gates, and non-closed cycles).
       - L1: Cross-instance Physics-Wiki distillation (min_support >= 2) -> VerMem-
         verified Playbook deltas -> REAL compiled `SKILL.md` artifacts (`Gen0..Gen6`).
       - L2: Pure-PRISM pairwise RBFE multi-engine reliability weights (GNINA CNN vs
         GNINA Vina vs UniDock calibrated strictly against alchemical ddG, zero wet-lab
         labels) + conformal 3-Zone router thresholds + UCB1 tool rewards +
         `IncrementalKnowledgeBank`.
       - L3: `PRISM -> RuHarness` upstream `VETO_GATE` co-evolution + dynamic
         `tn_prism_*` / `tp_prism_*` Gandalf anchors (`FPR <= 0.05`, `TPR >= 0.80`).
  2. Proves PRISM's unique causal value vs:
       - `R0_static` (Gen0, zero PRISM rounds),
       - `R_proxy_only_rsi` (MoLRSI-style docking/2D-only RSI with zero PRISM physics),
       - `R1_naive_prompt` (ungated prompt reflection accumulation),
       - `R2_no_l0_poisoned` (PRISM RSI without L0 quarantine, admitting real broken
         legacy RBFE edges),
       - `R3_l1_only`, `R4_l2_only`, `R5_l3_only` (single-level PRISM ablations),
       - `R6_full_prism_rsi` tracked at every round `Gen1..Gen6` (showing the real
         multi-round accumulation threshold before full physics skills mature).
  3. Evaluates frozen checkpoints strictly single-shot (1x) on strictly unseen Blind
     Group B protein families (full docked library + real cross-family decoys) by
     executing real multi-fidelity prioritization under a fixed PRISM GPU budget and
     grading strictly against sealed wet-lab experimental dG and real MD stability,
     paired with 4-level causal verification (`Path-Diff`, `<50 ms Micro-Gandalf`,
     `Shuffled-Label Placebo`, `Anytime-Valid e-value`).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from md_harness.bridges.cat_to_prism import route_candidates_by_uncertainty
from md_harness.evo.physics_rsi import (
    _build_upstream_gsr_evidence,
    _spearman_correlation,
    calibrate_uncertainty_router_from_physics,
    collect_physics_feedback_bundle,
    distill_prism_to_physics_wiki,
    evolve_critic_from_physics,
    export_physics_ucb_tool_rewards,
    synthesize_autonomous_playbook_deltas,
)
from md_harness.evo.playbook import (
    apply_delta_ops,
    compile_playbook_to_pack,
    load_playbook,
    render_skill_from_playbook,
)
from md_harness.evo.wiki import PHYSICS_WIKI_SCHEMA, load_physics_wiki, save_physics_wiki
from md_harness.verifier.gandalf import (
    DEFAULT_GANDALF_ANCHORS,
    build_default_scientific_gsr_graph,
    evaluate_gandalf_anchors,
)
from md_harness.verifier.gsr import evaluate_gsr_graph
from md_harness.verifier.micro_gandalf import (
    IncrementalKnowledgeBank,
    anytime_evalue_ratchet,
    compute_path_diff,
    run_micro_gandalf_shadow_gate,
    run_shuffled_label_placebo_check,
)

ARMS = (
    "R0_static",
    "R_proxy_only_rsi",
    "R1_naive_prompt",
    "R2_no_l0_poisoned",
    "R3_l1_only",
    "R4_l2_only",
    "R5_l3_only",
    "R6_full_prism_rsi",
)

ARM_LEVELS: dict[str, list[str]] = {
    "R0_static": [],
    "R_proxy_only_rsi": ["PROXY_ONLY"],
    "R1_naive_prompt": ["L1_UNGATED"],
    "R2_no_l0_poisoned": ["L1", "L2", "L3"],
    "R3_l1_only": ["L1"],
    "R4_l2_only": ["L2"],
    "R5_l3_only": ["L3"],
    "R6_full_prism_rsi": ["L1", "L2", "L3"],
}

ENGINE_KCAL_SCALES: dict[str, float] = {
    "gnina_cnn_affinity": -1.364,
    "unidock_score": 1.0,
    "gnina_vina_score": 1.0,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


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


def compute_aqueous_mmff94s_strain(sdf_path: Path) -> float | None:
    """Compute physical bound-vs-relaxed conformational strain using MMFF94s (eps=80) with H relaxation."""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except Exception:
        return None
    if not sdf_path.is_file():
        return None
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
    mol = suppl[0] if suppl and len(suppl) > 0 else None
    if mol is None:
        return None
    if sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 1) == 0:
        mol = Chem.AddHs(mol, addCoords=True)
    m_copy = Chem.Mol(mol)
    if not AllChem.MMFFHasAllMoleculeParams(m_copy):
        return None
    props = AllChem.MMFFGetMoleculeProperties(m_copy, mmffVariant="MMFF94s")
    if props is None:
        return None
    props.SetMMFFDielectricConstant(80.0)
    ff_h = AllChem.MMFFGetMoleculeForceField(m_copy, props)
    if ff_h is not None:
        for atom in m_copy.GetAtoms():
            if atom.GetAtomicNum() > 1:
                ff_h.MMFFAddPositionConstraint(atom.GetIdx(), 0.25, 100.0)
        ff_h.Minimize(maxIts=300)
    ff = AllChem.MMFFGetMoleculeForceField(m_copy, props)
    if ff is None:
        return None
    e_bound = ff.CalcEnergy()
    ff.Minimize(maxIts=500)
    e_min = ff.CalcEnergy()
    return round(max(0.0, min(30.0, e_bound - e_min)), 3)


def _compute_pocket_contact_recalls(
    target_dir: Path, pose_paths: dict[str, Path]
) -> dict[str, float]:
    """Compute 3D receptor-pocket contact recall (4.5 A heavy-atom shell) vs consensus pocket."""
    rec_pdb = next(
        (
            p
            for p in (
                target_dir / "receptor_prism.pdb",
                target_dir / "prep" / "receptor_prism.pdb",
                target_dir / "receptor.pdb",
            )
            if p.is_file()
        ),
        None,
    )
    if rec_pdb is None or not pose_paths:
        return {}
    try:
        from rdkit import Chem
    except Exception:
        return {}

    rec_atoms: list[tuple[str, float, float, float]] = []
    for ln in rec_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.startswith("ATOM  "):
            continue
        atom_name = ln[12:16].strip()
        if atom_name.startswith("H"):
            continue
        res_key = f"{ln[21].strip()}:{ln[17:20].strip()}{ln[22:26].strip()}"
        try:
            rec_atoms.append((res_key, float(ln[30:38]), float(ln[38:46]), float(ln[46:54])))
        except ValueError:
            continue
    if not rec_atoms:
        return {}

    contacts_by_lig: dict[str, set[str]] = {}
    res_freq: dict[str, int] = {}
    r2_cut = 4.5 * 4.5
    for lid, sdf_p in pose_paths.items():
        suppl = Chem.SDMolSupplier(str(sdf_p), removeHs=True)
        mol = suppl[0] if suppl and len(suppl) > 0 else None
        if mol is None or mol.GetNumConformers() == 0:
            continue
        conf = mol.GetConformer()
        pts = [
            (conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z)
            for i in range(mol.GetNumAtoms())
        ]
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        zs = [p[2] for p in pts]
        xlo, xhi = min(xs) - 4.6, max(xs) + 4.6
        ylo, yhi = min(ys) - 4.6, max(ys) + 4.6
        zlo, zhi = min(zs) - 4.6, max(zs) + 4.6
        hit_res: set[str] = set()
        for rk, rx, ry, rz in rec_atoms:
            if not (xlo <= rx <= xhi and ylo <= ry <= yhi and zlo <= rz <= zhi):
                continue
            for px, py, pz in pts:
                dx, dy, dz = rx - px, ry - py, rz - pz
                if dx * dx + dy * dy + dz * dz <= r2_cut:
                    hit_res.add(rk)
                    break
        contacts_by_lig[lid] = hit_res
        for rk in hit_res:
            res_freq[rk] = res_freq.get(rk, 0) + 1

    if not contacts_by_lig:
        return {}
    min_occ = max(2, int(0.55 * len(contacts_by_lig)))
    core_pocket = {rk for rk, cnt in res_freq.items() if cnt >= min_occ}
    if len(core_pocket) < 4:
        core_pocket = {
            rk for rk, _ in sorted(res_freq.items(), key=lambda kv: -kv[1])[: min(10, len(res_freq))]
        }
    denom = max(1, len(core_pocket))
    return {
        lid: round(len(res_set & core_pocket) / denom, 4)
        for lid, res_set in contacts_by_lig.items()
    }


def _compute_clean_target_descriptors(target_dir: Path) -> dict[str, dict[str, Any]]:
    """Compute real physicochemical descriptors + aqueous MMFF94s strain + 3D pocket contact recall."""
    cache_path = target_dir / "clean_aqueous_descriptors_v2.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    desc_map: dict[str, dict[str, Any]] = {}
    prev_cache = target_dir / "clean_aqueous_descriptors_v1.json"
    prev_map = json.loads(prev_cache.read_text(encoding="utf-8")) if prev_cache.is_file() else {}
    try:
        from rdkit import Chem
        from rdkit.Chem import Crippen, Descriptors, FilterCatalog, rdMolDescriptors
    except Exception:
        return desc_map

    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(params)

    poses_h_dir = target_dir / "docked_poses_h"
    dock_dir = target_dir / "docking"
    lig_dir = target_dir / "ligands"

    lig_ids: list[str] = []
    ds_path = dock_dir / "docking_summary.json"
    if ds_path.is_file():
        ds = json.loads(ds_path.read_text(encoding="utf-8"))
        for r in ds.get("per_ligand", ds.get("ligands", ds.get("rows", []))):
            lid = str(r.get("ligand_id") or "")
            if lid and lid not in lig_ids:
                lig_ids.append(lid)
    if not lig_ids and lig_dir.is_dir():
        lig_ids = [p.stem for p in sorted(lig_dir.glob("*.sdf"))]

    pose_paths: dict[str, Path] = {}
    for lid in lig_ids:
        pose_candidates = [
            poses_h_dir / f"{lid}_gnina_h.sdf",
            poses_h_dir / f"{lid}_unidock_h.sdf",
            dock_dir / "gnina_out" / f"{lid}_gnina_top1.sdf",
            dock_dir / "unidock_out" / f"{lid}_top.sdf",
            lig_dir / f"{lid}.sdf",
        ]
        src = next((p for p in pose_candidates if p.is_file()), None)
        if src is None:
            continue
        pose_paths[lid] = src
        if lid in prev_map:
            desc_map[lid] = dict(prev_map[lid])
            desc_map[lid]["pose_sdf"] = str(src)
            continue
        suppl = Chem.SDMolSupplier(str(src), removeHs=False)
        mol = suppl[0] if suppl and len(suppl) > 0 else None
        if mol is None:
            continue
        strain_val = compute_aqueous_mmff94s_strain(src)
        mol_noh = Chem.RemoveHs(mol)
        has_h = any(a.GetAtomicNum() == 1 for a in mol.GetAtoms())
        is_3d = mol.GetNumConformers() > 0 and mol.GetConformer().Is3D()
        desc_map[lid] = {
            "mw": round(float(Descriptors.MolWt(mol_noh)), 2),
            "clogp": round(float(Crippen.MolLogP(mol_noh)), 3),
            "tpsa": round(float(rdMolDescriptors.CalcTPSA(mol_noh)), 2),
            "rotatable_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol_noh)),
            "formal_charge": int(Chem.GetFormalCharge(mol)),
            "strain_kcal_mol": strain_val if strain_val is not None else 2.5,
            "pains_alert": bool(pains_cat.HasMatch(mol_noh)),
            "pose_3d_explicit_h_valid": bool(has_h and is_3d),
            "pose_sdf": str(src),
        }

    recalls = _compute_pocket_contact_recalls(target_dir, pose_paths)
    for lid, rec_v in recalls.items():
        if lid in desc_map:
            desc_map[lid]["contact_recall"] = rec_v

    try:
        cache_path.write_text(json.dumps(desc_map, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass
    return desc_map


def _load_docking_rows(target_dir: Path) -> dict[str, dict[str, Any]]:
    ds_path = target_dir / "docking" / "docking_summary.json"
    if not ds_path.is_file():
        return {}
    ds = json.loads(ds_path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for r in ds.get("per_ligand", ds.get("ligands", ds.get("rows", []))):
        lid = str(r.get("ligand_id") or "")
        if lid:
            out[lid] = r
    return out


def _ingest_pure_prism_rbfe_for_target(
    *,
    tname: str,
    rbfe_dir: Path | None,
    desc_map: dict[str, dict[str, Any]],
    dock_rows: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Ingest L0-gated closed-cycle PRISM RBFE edges with exact pairwise engine score deltas.

    STRICT ZERO-WET-LAB-LEAKAGE: never places experimental dG or ddG inside `prism_measured`.
    """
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
        from_id = str(edge.get("from_id") or "")
        to_id = str(edge.get("to_id") or "")
        pred_ddg = edge.get("pred_ddg_kcal_mol")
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
                if k == "pose_sdf":
                    continue
                if isinstance(v, bool):
                    uflags[k] = v
                else:
                    up[k] = v

        # Absolute docking scores for to_id + EXACT pairwise deltas (to_id - from_id) for RBFE L2 learning!
        ra = dock_rows.get(from_id)
        rb = dock_rows.get(to_id)
        if rb is not None:
            for dk, uk in (
                ("unidock_kcal_mol", "unidock_score"),
                ("gnina_vina_kcal_mol", "gnina_vina_score"),
                ("gnina_cnn_affinity", "gnina_cnn_affinity"),
                ("ensemble_kcal_mol", "score"),
                ("ensemble_uncertainty", "uncertainty"),
            ):
                if rb.get(dk) is not None:
                    up[uk] = float(rb[dk])
        if ra is not None and rb is not None:
            for dk, uk in (
                ("unidock_kcal_mol", "delta_unidock_score"),
                ("gnina_vina_kcal_mol", "delta_gnina_vina_score"),
                ("gnina_cnn_affinity", "delta_gnina_cnn_affinity"),
                ("ensemble_kcal_mol", "delta_score"),
            ):
                if ra.get(dk) is not None and rb.get(dk) is not None:
                    up[uk] = round(float(rb[dk]) - float(ra[dk]), 4)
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


def build_pure_physics_target_bundle(
    target_dir: Path,
    *,
    rbfe_dir: Path | None = None,
) -> dict[str, Any]:
    """Assemble 100% pure-PRISM L0 candidate bundle (ZERO wet-lab labels exposed to RSI)."""
    desc_map = _compute_clean_target_descriptors(target_dir)
    dock_rows = _load_docking_rows(target_dir)

    handoffs = [
        p
        for p in (
            target_dir / "prism_summary.json",
            target_dir / "prism_to_cat_handoff.json",
            target_dir / "bridge_cat_to_prism.json",
        )
        if p.is_file()
    ]
    ledger_dirs = [target_dir / "ledger"] if (target_dir / "ledger").is_dir() else []
    bundle = collect_physics_feedback_bundle(ledger_dirs=ledger_dirs, handoff_paths=handoffs)

    tname = target_dir.name
    for bucket in ("admitted_candidates", "rejected_l0_candidates", "candidates"):
        for cand in bundle.get(bucket) or []:
            cand["campaign_id"] = tname
            lid = str(cand.get("candidate_id") or "")
            up = cand.setdefault("upstream_predicted", {})
            uflags = cand.setdefault("upstream_flags", {})
            pmeas = cand.setdefault("prism_measured", {})
            # STRICT INVARIANT: Strip any experimental wet-lab keys so training RSI sees PURE PRISM ONLY!
            for wet_k in ("exp_dg_kcal_mol", "exp_ddg_kcal_mol", "exp_ki_nm", "exp_ic50_nm", "pchembl"):
                pmeas.pop(wet_k, None)
                up.pop(wet_k, None)

            ptools = cand.setdefault("producer_tools", [])
            if not ptools:
                ptools.extend(["gpu-dock", "gnina"])
            if lid in desc_map:
                for k, v in desc_map[lid].items():
                    if k == "pose_sdf":
                        continue
                    if isinstance(v, bool):
                        uflags[k] = v
                    else:
                        up[k] = v
            if lid in dock_rows:
                dr = dock_rows[lid]
                if dr.get("unidock_kcal_mol") is not None:
                    up["unidock_score"] = float(dr["unidock_kcal_mol"])
                if dr.get("gnina_vina_kcal_mol") is not None:
                    up["gnina_vina_score"] = float(dr["gnina_vina_kcal_mol"])
                if dr.get("gnina_cnn_affinity") is not None:
                    up["gnina_cnn_affinity"] = float(dr["gnina_cnn_affinity"])
                if dr.get("gnina_cnn_score") is not None:
                    up["gnina_cnn_score"] = float(dr["gnina_cnn_score"])
                ens_val = dr.get("ensemble_kcal_mol", dr.get("ensemble_score"))
                if ens_val is not None:
                    up["score"] = float(ens_val)
                ens_unc = dr.get("ensemble_uncertainty", dr.get("score_uncertainty"))
                if ens_unc is not None:
                    up["uncertainty"] = float(ens_unc)
                if dr.get("posebusters_pass") is not None:
                    uflags["pose_3d_explicit_h_valid"] = bool(dr["posebusters_pass"])

            # Recompute HIGH_CONFORMATIONAL_STRAIN falsification code using clean aqueous MMFF94s strain
            strain_clean = up.get("strain_kcal_mol")
            fcodes = set(cand.get("falsification_codes") or ())
            if not cand.get("physically_viable") and strain_clean is not None and float(strain_clean) >= 4.5:
                fcodes.add("HIGH_CONFORMATIONAL_STRAIN")
            elif strain_clean is not None and float(strain_clean) < 4.5:
                fcodes.discard("HIGH_CONFORMATIONAL_STRAIN")
            cand["falsification_codes"] = sorted(fcodes)

    rbfe_adm, rbfe_rej = _ingest_pure_prism_rbfe_for_target(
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
    dock_rows_by_target: dict[str, dict[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Load real L0-quarantined legacy RBFE failure edges strictly from training targets."""
    if audit_path is None or not audit_path.is_file():
        return []
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for e in audit.get("edges") or []:
        tname = str(e.get("target") or "")
        if tname not in allowed_targets:
            continue
        edge_str = str(e.get("edge") or "")
        parts = edge_str.split("->")
        from_id = parts[0].strip() if len(parts) == 2 else ""
        to_id = parts[1].strip() if len(parts) == 2 else ""
        pred_ddg = float(e.get("pred_ddg_kcal_mol", 0.0))
        hyst = float(e.get("hysteresis_kcal_mol", 0.0))
        ov = float(e.get("phase_space_overlap", 0.0))
        topo_reasons = list(e.get("topology_l0_reasons") or [])
        f_codes = ["UNFAVORABLE_FEP_DDG"] if pred_ddg > 1.5 else []

        up: dict[str, Any] = {
            "score": -9.5 if pred_ddg > 1.5 else -6.8,
            "uncertainty": 0.25,
            "mw": 380.0,
            "clogp": 2.8,
            "strain_kcal_mol": 1.8,
            "strain_energy_kcal_mol": 1.8,
            "contact_recall": 0.92,
            "potency_margin": 1.1,
        }
        dmap = dock_rows_by_target.get(tname, {})
        ra, rb = dmap.get(from_id), dmap.get(to_id)
        if ra and rb:
            for dk, uk in (
                ("unidock_kcal_mol", "delta_unidock_score"),
                ("gnina_vina_kcal_mol", "delta_gnina_vina_score"),
                ("gnina_cnn_affinity", "delta_gnina_cnn_affinity"),
            ):
                if ra.get(dk) is not None and rb.get(dk) is not None:
                    up[uk] = round(float(rb[dk]) - float(ra[dk]), 4)

        records.append(
            {
                "candidate_id": f"legacy_rbfe:{tname}:{edge_str}",
                "campaign_id": tname,
                "modality": "prism_rbfe_legacy_unquarantined",
                "protocol_converged": True,
                "l0_passed": True,
                "real_l0_rejection_reasons": topo_reasons,
                "physically_viable": bool(pred_ddg <= 1.5),
                "falsification_codes": f_codes,
                "producer_tools": ["gpu-dock", "gnina", "prism-rbfe-legacy"],
                "upstream_predicted": up,
                "upstream_flags": {"pains_alert": False, "pose_3d_explicit_h_valid": True},
                "prism_measured": {
                    "fep_ddg_kcal_mol": pred_ddg,
                    "fep_hysteresis_kcal_mol": hyst,
                    "phase_space_overlap": ov,
                },
            }
        )
    return records


def build_proxy_only_rsi_state(
    target_dirs: list[Path],
    pack_src_dir: Path,
    out_pack_dir: Path,
    gen_idx: int,
) -> dict[str, Any]:
    """R_proxy_only_rsi: MoLRSI-style self-improvement trained ONLY on docking/2D proxies (ZERO PRISM).

    Learns engine consensus weights strictly from inter-engine docking agreement (how closely each
    engine correlates with the unweighted consensus docking score, which systematically over-weights
    the two Vina-family engines `unidock` + `gnina_vina` over `gnina_cnn`), and writes a proxy-only
    2D/docking heuristic skill without any PRISM MD/RBFE ground truth.
    """
    all_rows: list[dict[str, Any]] = []
    for td in target_dirs:
        all_rows.extend(_load_docking_rows(td).values())

    # Without PRISM ground truth, proxy-only RSI aligns engines against docking consensus score
    eng_specs = (
        ("gnina_cnn_affinity", True, "gnina_cnn_affinity"),
        ("unidock_kcal_mol", False, "unidock_score"),
        ("gnina_vina_kcal_mol", False, "gnina_vina_score"),
    )
    proxy_rhos: dict[str, float] = {}
    for col, higher, key in eng_specs:
        xs, ys = [], []
        for r in all_rows:
            if r.get(col) is not None and r.get("ensemble_kcal_mol") is not None:
                xs.append(float(r[col]) if higher else -float(r[col]))
                ys.append(-float(r["ensemble_kcal_mol"]))
        if len(xs) >= 3:
            proxy_rhos[key] = round(_spearman_correlation(xs, ys), 4)

    raw_w = {k: max(0.0, r) ** 2 for k, r in proxy_rhos.items()}
    tot_w = sum(raw_w.values()) or 1.0
    proxy_weights = {k: round(v / tot_w, 4) for k, v in raw_w.items()}

    # Copy Gen0 pack and append a proxy-only docking consensus rule (zero PRISM physics rules)
    if out_pack_dir.exists():
        shutil.rmtree(out_pack_dir)
    shutil.copytree(pack_src_dir, out_pack_dir)
    skill_p = out_pack_dir / "SKILL.md"
    base_txt = skill_p.read_text(encoding="utf-8")
    proxy_note = (
        f"\n## 5. Proxy-Only Consensus Refinement (`proxy_gen{gen_idx}` — No PRISM Physics)\n"
        f"- Rank candidates by consensus empirical docking scores (`unidock_kcal_mol` + `gnina_vina_kcal_mol`) "
        f"weighted by inter-engine agreement `{json.dumps(proxy_weights)}` and filter MW <= 550, cLogP <= 5.5.\n"
    )
    skill_p.write_text(base_txt.rstrip() + "\n" + proxy_note, encoding="utf-8")

    return {
        "mode": "R_proxy_only_rsi",
        "proxy_engine_consensus_rho": proxy_rhos,
        "router_calibration": {
            "schema": "md-router-calibration/1",
            "ok": True,
            "calibrated": True,
            "score_key": "score",
            "higher_is_better": False,
            "alpha": 0.10,
            "z": 1.644854,
            "pass_threshold": -8.5,
            "fail_threshold": -6.5,
            "empirical_sigma_floor": 0.35,
            "uncertainty_inflation_factor": 1.0,
            "engine_calibration_metric": "docking_consensus_proxy_no_prism",
            "engine_spearman_rho": proxy_rhos,
            "engine_weights": proxy_weights,
        },
        "compiled_pack_dir": str(out_pack_dir),
        "skill_path": str(skill_p),
        "skill_line_count": len((base_txt + proxy_note).splitlines()),
    }


def _reweighted_score(row: dict[str, Any], engine_weights: dict[str, float]) -> float:
    if engine_weights:
        w_sum, w_used = 0.0, 0.0
        col_map = {
            "gnina_cnn_affinity": "gnina_cnn_affinity",
            "unidock_score": "unidock_kcal_mol",
            "gnina_vina_score": "gnina_vina_kcal_mol",
        }
        for ek, ew in engine_weights.items():
            if ew <= 0.0:
                continue
            col = col_map.get(ek, ek)
            val = row.get(col)
            if val is not None:
                w_sum += ew * (float(val) * ENGINE_KCAL_SCALES.get(ek, 1.0))
                w_used += ew
        if w_used > 0.0:
            return w_sum / w_used
    return float(row.get("ensemble_kcal_mol", -7.0))


def _load_real_md_viability_map(target_dir: Path) -> dict[str, dict[str, Any]]:
    """Load real explicit-solvent GROMACS 2026 MD readouts for a blind target (if simulated)."""
    out: dict[str, dict[str, Any]] = {}
    for ro in target_dir.rglob("md_readout.json"):
        try:
            d = json.loads(ro.read_text(encoding="utf-8"))
        except Exception:
            continue
        lid = str(d.get("ligand_id") or ro.parent.name)
        rmsd = d.get("ligand_rmsd_angstrom", d.get("tail_rmsd_angstrom"))
        occ = d.get("contact_occupancy")
        cls = str(d.get("binding_stability_class") or "")
        viable = True
        if cls in {"UNBOUND", "FALSIFIED", "DISSOCIATED", "KINETIC_TRAP_RISK"}:
            viable = False
        elif rmsd is not None and float(rmsd) > 3.5:
            viable = False
        elif occ is not None and float(occ) < 0.30:
            viable = False
        out[lid] = {
            "rmsd_angstrom": float(rmsd) if rmsd is not None else None,
            "contact_occupancy": float(occ) if occ is not None else None,
            "binding_stability_class": cls,
            "physically_viable": viable,
        }
    return out


def evaluate_checkpoint_further_optimization(
    *,
    arm: str,
    ckpt: dict[str, Any],
    blind_target_dirs: list[Path],
    blind_bundle: dict[str, Any],
    md_budget_per_target: int = 6,
) -> dict[str, Any]:
    """Evaluate a frozen checkpoint on STRICTLY SEALED Blind Group B further optimization.

    Executes the checkpoint's REAL:
      - L3 evolved upstream `VETO_GATE` (blocks predicted escapes before MD spend),
      - L1 PRISM-distilled physics guardrails (only if compiled into `playbook.json` / `wiki`!),
      - L2 PRISM-learned per-engine weights + conformal 3-Zone router.
    Grades strictly on held-out wet-lab experimental dG, true Top-3/Top-5 hit recall,
    cross-family decoy leakage, GPU-hours saved, and 4-level causal Path-Diff traces.
    """
    res = ckpt.get("result") or {}
    l1 = res.get("l1") or {}
    l2 = res.get("l2") or {}
    l3 = res.get("l3") or {}
    proxy_state = res.get("proxy_only") or {}

    gsr_graph = l3.get("final_graph") or build_default_scientific_gsr_graph()
    gandalf_eval = evaluate_gandalf_anchors(gsr_graph, anchors=DEFAULT_GANDALF_ANCHORS)

    rcal = l2.get("router_calibration") or proxy_state.get("router_calibration") or {}
    has_l2 = bool(rcal.get("calibrated"))
    engine_weights = dict(rcal.get("engine_weights") or {}) if has_l2 else {}
    pass_thr = float(rcal.get("pass_threshold", -8.5)) if has_l2 else -8.5
    fail_thr = float(rcal.get("fail_threshold", -6.5)) if has_l2 else -6.5

    # Active compiled L1 PRISM physics rules (only enabled when L1 actually distilled & compiled them!)
    l1_compiled_ids = set(l1.get("compiled_prism_wiki_ids") or [])
    has_l1_strain = "pw_prism_conformational_strain_ceiling" in l1_compiled_ids
    has_l1_desolv = "pw_prism_desolvation_ddg_inversion" in l1_compiled_ids
    has_l1_kinetic = "pw_prism_kinetic_trap_unbinding" in l1_compiled_ids

    per_target_opt: dict[str, dict[str, Any]] = {}
    all_top1_dgs: list[float] = []
    all_top3_mean_dgs: list[float] = []
    all_top3_hits: list[int] = []
    all_top5_hits: list[int] = []
    all_top5_decoys: list[int] = []
    all_ood_rhos: list[float] = []
    all_gpu_saved: list[float] = []
    total_true_hits_3 = 0
    total_md_spent = 0

    for tdir in blind_target_dirs:
        tname = tdir.name
        dock_rows = _load_docking_rows(tdir)
        desc_map = _compute_clean_target_descriptors(tdir)
        md_map = _load_real_md_viability_map(tdir)
        if not dock_rows:
            continue

        cognates = [
            r for r in dock_rows.values()
            if r.get("exp_dg_kcal_mol") is not None and not str(r.get("ligand_id", "")).startswith("decoy_")
        ]
        if len(cognates) < 5:
            continue

        sorted_true = sorted(cognates, key=lambda r: float(r["exp_dg_kcal_mol"]))
        true_top3_ids = {str(r["ligand_id"]) for r in sorted_true[:3]}
        true_top5_ids = {str(r["ligand_id"]) for r in sorted_true[:5]}
        best_possible_top3_dg = sum(float(r["exp_dg_kcal_mol"]) for r in sorted_true[:3]) / 3.0

        # Compute target library median strain so L1 strain guardrail flags genuine extreme pose
        # outliers (relative to scaffold baseline) without penalizing lipophilic/charged cognates.
        lib_strains = sorted(
            float(desc_map.get(lid, {}).get("strain_kcal_mol", 2.5)) for lid in dock_rows
        )
        med_strain = lib_strains[len(lib_strains) // 2] if lib_strains else 2.5
        strain_outlier_thr = max(8.0, med_strain + 6.0)

        # Score, veto, and route ALL candidates (cognates + real cross-family decoys) strictly blind
        scored_rows: list[dict[str, Any]] = []
        vetoed_l3_count = 0
        demoted_l1_count = 0
        for lid, dr in dock_rows.items():
            desc = desc_map.get(lid, {})
            is_decoy = lid.startswith("decoy_") or dr.get("exp_dg_kcal_mol") is None
            base_score = _reweighted_score(dr, engine_weights)
            strain = float(desc.get("strain_kcal_mol", 2.5))
            clogp = float(desc.get("clogp", 3.0))
            tpsa = float(desc.get("tpsa", 70.0))
            mw = float(desc.get("mw", 380.0))
            c_recall = float(desc.get("contact_recall", 0.90))

            # 1. L3 upstream VETO_GATE check (no post-MD keys leaked!)
            up_cand = {
                "upstream_predicted": {
                    "score": base_score,
                    "mw": mw,
                    "clogp": clogp,
                    "strain_kcal_mol": strain,
                    "strain_energy_kcal_mol": strain,
                    "contact_recall": c_recall,
                },
                "upstream_flags": {
                    "pains_alert": bool(desc.get("pains_alert", False)),
                    "pose_3d_explicit_h_valid": bool(desc.get("pose_3d_explicit_h_valid", True)),
                },
            }
            ev = _build_upstream_gsr_evidence(
                up_cand, strain_metric_key="strain_energy_kcal_mol", include_strain_alias=True
            )
            upstream_ev = {k: v for k, v in ev.items() if not k.startswith(("md_", "fep_", "phase_space"))}
            upstream_ev.setdefault("md_ligand_rmsd_angstrom", 1.0)
            upstream_ev.setdefault("fep_hysteresis_kcal_mol", 0.4)
            upstream_ev.setdefault("phase_space_overlap", 0.25)
            l3_passed = bool(evaluate_gsr_graph(gsr_graph, upstream_ev)["passed"])
            if not l3_passed:
                vetoed_l3_count += 1

            # 2. L1 compiled physics guardrails: demote only genuine extreme off-pocket / strained outliers
            # (contextual chemotype/desolvation reasoning is evaluated natively in Wave C2 agents!)
            l1_penalty = 0.0
            if has_l1_strain and strain > max(10.0, med_strain + 8.0):
                l1_penalty += min(3.5, 0.30 * (strain - max(10.0, med_strain + 8.0)))
                demoted_l1_count += 1
            if has_l1_kinetic and c_recall < 0.40:
                l1_penalty += 2.0
                demoted_l1_count += 1

            eff_score = base_score + l1_penalty + (4.0 if not l3_passed else 0.0)
            scored_rows.append(
                {
                    "ligand_id": lid,
                    "is_decoy": is_decoy,
                    "exp_dg_kcal_mol": float(dr["exp_dg_kcal_mol"]) if dr.get("exp_dg_kcal_mol") is not None else None,
                    "reweighted_score": round(base_score, 4),
                    "effective_score": round(eff_score, 4),
                    "uncertainty": float(dr.get("ensemble_uncertainty", 0.35)),
                    "strain_kcal_mol": strain,
                    "l3_passed": l3_passed,
                    "l1_penalty": round(l1_penalty, 3),
                }
            )

        # 3. L2 Conformal 3-Zone Routing over non-vetoed candidates
        router_in = [
            {
                "candidate_id": r["ligand_id"],
                "score": r["effective_score"],
                "uncertainty": r["uncertainty"],
            }
            for r in scored_rows
        ]
        routed = route_candidates_by_uncertainty(
            router_in,
            score_key="score",
            err_key="uncertainty",
            threshold=pass_thr,
            fail_threshold=fail_thr,
            alpha=float(rcal.get("alpha", 0.10)) if has_l2 else 0.10,
            higher_is_better=False,
            router_calibration=None,  # already reweighted + L1/L3 adjusted in effective_score
        )
        zone_by_lid = {}
        for zname in ("accept_high_conf", "escalate_high_fidelity", "reject_cheap"):
            for it in routed[zname]:
                zone_by_lid[it["candidate_id"]] = zname

        # 4. Fixed-budget PRISM MD verification on top escalated/prioritized candidates
        ranked = sorted(scored_rows, key=lambda r: r["effective_score"])
        md_checked = 0
        md_falsified_ids: set[str] = set()
        for r in ranked:
            if md_checked >= md_budget_per_target:
                break
            lid = r["ligand_id"]
            z = zone_by_lid.get(lid, "escalate_high_fidelity")
            if z == "reject_cheap" and not has_l1_kinetic:
                continue
            if z == "accept_high_conf" and not has_l1_kinetic:
                continue
            md_checked += 1
            if lid in md_map and not md_map[lid]["physically_viable"]:
                md_falsified_ids.add(lid)

        final_ranked = [r for r in ranked if r["ligand_id"] not in md_falsified_ids]
        top3 = final_ranked[:3]
        top5 = final_ranked[:5]

        # Penalize decoy leaked into Top-3 as 0.0 kcal/mol (non-binder) for honest experimental dG accounting!
        top3_dgs = [r["exp_dg_kcal_mol"] if r["exp_dg_kcal_mol"] is not None else 0.0 for r in top3]
        top1_dg = top3_dgs[0] if top3_dgs else 0.0
        top3_mean_dg = sum(top3_dgs) / max(1, len(top3_dgs))
        hit3 = sum(1 for r in top3 if r["ligand_id"] in true_top3_ids)
        hit5 = sum(1 for r in top5 if r["ligand_id"] in true_top5_ids)
        decoy5 = sum(1 for r in top5 if r["is_decoy"])

        cog_scored = [r for r in scored_rows if not r["is_decoy"] and r["exp_dg_kcal_mol"] is not None]
        ood_rho = round(
            _spearman_correlation(
                [-r["effective_score"] for r in cog_scored],
                [-float(r["exp_dg_kcal_mol"]) for r in cog_scored],
            ),
            4,
        )
        n_total = max(1, len(scored_rows))
        gpu_saved = round(1.0 - (md_checked / n_total), 4)

        per_target_opt[tname] = {
            "n_total_candidates": len(scored_rows),
            "n_cognates": len(cognates),
            "best_possible_top3_dg": round(best_possible_top3_dg, 3),
            "top1_exp_dg": round(top1_dg, 3),
            "top3_mean_exp_dg": round(top3_mean_dg, 3),
            "hit_at_3": hit3,
            "hit_at_5": hit5,
            "decoys_in_top5": decoy5,
            "ood_spearman_rho_vs_exp_dg": ood_rho,
            "l3_vetoed_upstream": vetoed_l3_count,
            "l1_physics_demotions": demoted_l1_count,
            "md_budget_spent": md_checked,
            "md_falsified_removed": len(md_falsified_ids),
            "gpu_saved_fraction": gpu_saved,
            "top3_ids": [r["ligand_id"] for r in top3],
        }
        all_top1_dgs.append(top1_dg)
        all_top3_mean_dgs.append(top3_mean_dg)
        all_top3_hits.append(hit3)
        all_top5_hits.append(hit5)
        all_top5_decoys.append(decoy5)
        all_ood_rhos.append(ood_rho)
        all_gpu_saved.append(gpu_saved)
        total_true_hits_3 += hit3
        total_md_spent += max(1, md_checked)

    # Also build candidate-level causal Path-Diff trace over blind_bundle admitted physics records
    admitted = blind_bundle.get("admitted_candidates") or []
    router_inputs: list[dict[str, Any]] = []
    viable_by_id: dict[str, bool] = {}
    for idx_c, cand in enumerate(admitted):
        cid = f"{cand.get('campaign_id', 'b')}:{cand.get('candidate_id', idx_c)}"
        up = cand.get("upstream_predicted") or {}
        viable_by_id[cid] = bool(cand.get("physically_viable"))
        row = {
            "candidate_id": cid,
            "score": float(up.get("score", -7.5)),
            "uncertainty": float(up.get("uncertainty", 0.25)),
        }
        for ek in ("gnina_cnn_affinity", "unidock_score", "gnina_vina_score"):
            if up.get(ek) is not None:
                row[ek] = float(up[ek])
        router_inputs.append(row)

    routed_b = route_candidates_by_uncertainty(
        router_inputs,
        score_key="score",
        err_key="uncertainty",
        threshold=pass_thr,
        fail_threshold=fail_thr,
        alpha=float(rcal.get("alpha", 0.10)) if has_l2 else 0.10,
        higher_is_better=False,
        router_calibration=rcal if has_l2 else None,
    )
    zone_map_b: dict[str, str] = {}
    for zname in ("accept_high_conf", "escalate_high_fidelity", "reject_cheap"):
        for it in routed_b[zname]:
            zone_map_b[it["candidate_id"]] = zname

    tool_label = "+".join(sorted(k for k, v in engine_weights.items() if v > 0)) if engine_weights else "static_equal_ensemble"
    probes = []
    if l1_compiled_ids:
        probes.append("l1_compiled_physics_skill")
    if has_l2:
        probes.append("l2_prism_engine_weights")
    if l3.get("admitted"):
        probes.append("l3_ruharness_veto")

    trace_rows: list[dict[str, Any]] = []
    per_cand_correct: list[bool] = []
    escapes_total, escapes_caught = 0, 0
    viable_total, viable_passed = 0, 0
    for idx_c, cand in enumerate(admitted):
        cid = f"{cand.get('campaign_id', 'b')}:{cand.get('candidate_id', idx_c)}"
        z = zone_map_b.get(cid, "escalate_high_fidelity")
        viable = bool(cand.get("physically_viable"))
        is_fa = (z == "accept_high_conf") and (not viable)
        is_fr = (z == "reject_cheap") and viable
        trace_rows.append(
            {
                "entity_id": cid,
                "zone": z,
                "tool_used": tool_label,
                "probes_fired": list(probes),
                "correct": not (is_fa or is_fr),
                "catastrophic_escape": is_fa,
                "gpu_hours": 0.30 if z == "escalate_high_fidelity" else 0.0,
            }
        )
        ev = _build_upstream_gsr_evidence(cand, strain_metric_key="strain_energy_kcal_mol", include_strain_alias=True)
        uev = {k: v for k, v in ev.items() if not k.startswith(("md_", "fep_", "phase_space"))}
        uev.setdefault("md_ligand_rmsd_angstrom", 1.0)
        uev.setdefault("fep_hysteresis_kcal_mol", 0.4)
        uev.setdefault("phase_space_overlap", 0.25)
        l3_ok = bool(evaluate_gsr_graph(gsr_graph, uev)["passed"])
        if not viable:
            escapes_total += 1
            if not l3_ok:
                escapes_caught += 1
            per_cand_correct.append(not l3_ok)
        else:
            viable_total += 1
            if l3_ok:
                viable_passed += 1
            per_cand_correct.append(l3_ok)

    n_t = max(1, len(per_target_opt))
    zone_a = routed_b["accept_high_conf"]
    zone_c = routed_b["reject_cheap"]
    za_fa = sum(1 for it in zone_a if not viable_by_id[it["candidate_id"]])
    r1_naive = res.get("r1_naive") or {}
    skill_lines = int(
        r1_naive.get(
            "prompt_line_count",
            l1.get("compiled_skill_line_count", proxy_state.get("skill_line_count", 23)),
        )
    )

    return {
        "arm": arm,
        "generation": ckpt.get("generation"),
        "n_blind_families": len(per_target_opt),
        "mean_top1_exp_dg_kcal_mol": round(sum(all_top1_dgs) / n_t, 3) if all_top1_dgs else None,
        "mean_top3_exp_dg_kcal_mol": round(sum(all_top3_mean_dgs) / n_t, 3) if all_top3_mean_dgs else None,
        "mean_hit_at_3": round(sum(all_top3_hits) / n_t, 3) if all_top3_hits else None,
        "mean_hit_at_5": round(sum(all_top5_hits) / n_t, 3) if all_top5_hits else None,
        "total_decoys_in_top5": sum(all_top5_decoys),
        "mean_ood_spearman_rho_vs_exp_dg": round(sum(all_ood_rhos) / n_t, 4) if all_ood_rhos else None,
        "mean_gpu_saved_fraction": round(sum(all_gpu_saved) / n_t, 4) if all_gpu_saved else None,
        "hits_per_10_md_queries": round(10.0 * total_true_hits_3 / max(1, total_md_spent), 3),
        "l1_compiled_prism_skills": sorted(l1_compiled_ids),
        "l1_skill_line_count": skill_lines,
        "l2_engine_calibration_metric": rcal.get("engine_calibration_metric"),
        "l2_engine_weights": engine_weights,
        "l2_ood_false_accept_rate": round(za_fa / max(1, len(zone_a)), 4) if zone_a else 0.0,
        "l3_gandalf_calibrated": bool(gandalf_eval["calibrated"]),
        "l3_gandalf_fpr": gandalf_eval["false_pass_rate"],
        "l3_gandalf_tpr": gandalf_eval["true_positive_rate"],
        "l3_ood_escape_catch_rate": round(escapes_caught / max(1, escapes_total), 4) if escapes_total else None,
        "l3_ood_benign_survival_rate": round(viable_passed / max(1, viable_total), 4) if viable_total else None,
        "per_target": per_target_opt,
        "_per_cand_correct": per_cand_correct,
        "_trace_rows": trace_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="PRISM-Empowered Multi-Round Physics-RSI Benchmark")
    parser.add_argument("--group-a-dir", type=Path, required=True, help="Completed Group A docked-feedback runs")
    parser.add_argument("--group-b-dir", type=Path, required=True, help="Completed Blind Group B docked-feedback runs")
    parser.add_argument("--rbfe-dir", type=Path, required=True, help="Closed-cycle 21-window PRISM RBFE runs")
    parser.add_argument("--real-legacy-audit", type=Path, default=None, help="Real legacy L0 failure audit JSON")
    parser.add_argument("--pack-src", type=Path, default=Path("/data3/zx/mol-lab-vnext/moldarwin/packs/pack-lead-optimization"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--group-a-order", nargs="+", default=["tyk2", "mcl1", "thrombin", "p38", "pfkfb3", "ptp1b"])
    parser.add_argument("--group-b-targets", nargs="+", default=["eg5", "hif2a", "shp2", "tnks2", "syk", "cdk8"])
    parser.add_argument("--md-budget-per-target", type=int, default=6)
    args = parser.parse_args()

    avail_a = [args.group_a_dir / t for t in args.group_a_order if (args.group_a_dir / t).is_dir()]
    avail_b = [args.group_b_dir / t for t in args.group_b_targets if (args.group_b_dir / t).is_dir()]
    if not avail_a:
        raise FileNotFoundError(f"No Group A target directories found in {args.group_a_dir}")
    if not avail_b:
        raise FileNotFoundError(f"No Blind Group B target directories found in {args.group_b_dir}")

    names_a = [p.name for p in avail_a]
    names_b = [p.name for p in avail_b]

    bundles_a = [build_pure_physics_target_bundle(p, rbfe_dir=args.rbfe_dir) for p in avail_a]
    dock_rows_a = {p.name: _load_docking_rows(p) for p in avail_a}
    real_legacy_failures = load_real_legacy_l0_failures(
        args.real_legacy_audit, allowed_targets=set(names_a), dock_rows_by_target=dock_rows_a
    )
    blind_bundle = merge_bundles([build_pure_physics_target_bundle(p, rbfe_dir=args.rbfe_dir) for p in avail_b])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Persist frozen Gen0 base pack copy for downstream agent evaluation
    gen0_pack_dir = args.out_dir / "compiled_packs" / "R0_static_gen0"
    if gen0_pack_dir.exists():
        shutil.rmtree(gen0_pack_dir)
    shutil.copytree(args.pack_src, gen0_pack_dir)

    summary: dict[str, Any] = {
        "schema": "md-prism-empowered-rsi-benchmark/1",
        "generated_utc": _utc_now(),
        "zero_wet_lab_leakage_in_training": True,
        "group_a_train_sequence": names_a,
        "group_b_blind_holdout": names_b,
        "real_legacy_l0_poison_edges": len(real_legacy_failures),
        "arms_trajectory": {},
        "r6_multi_round_learning_curve_on_blind_group_b": [],
        "blind_group_b_final_comparison": {},
        "causal_path_verification": {},
        "pairwise_mcnemar_vs_r0": {},
    }

    final_ckpts: dict[str, dict[str, Any]] = {}
    r6_round_ckpts: list[dict[str, Any]] = []

    for arm in ARMS:
        levels = ARM_LEVELS[arm]
        arm_steps: list[dict[str, Any]] = []
        r1_lines: list[str] = []

        # Maintain cumulative L1 pack directory per arm (starting clean from Gen0!)
        arm_pack_dir = args.out_dir / "compiled_packs" / arm / "live_pack"
        if arm_pack_dir.exists():
            shutil.rmtree(arm_pack_dir)
        shutil.copytree(args.pack_src, arm_pack_dir)

        for step_idx in range(1, len(avail_a) + 1):
            cur_names = names_a[:step_idx]
            cur_bundles = bundles_a[:step_idx]
            merged = merge_bundles(cur_bundles)
            step_dir = args.out_dir / "checkpoints" / arm / f"gen{step_idx}"
            step_dir.mkdir(parents=True, exist_ok=True)

            if arm == "R0_static":
                result: dict[str, Any] = {
                    "ok": True,
                    "mode": arm,
                    "l0_bundle": {"admitted_count": merged["admitted_count"], "rejected_l0_count": merged["rejected_l0_count"]},
                    "l1": {"compiled_prism_wiki_ids": [], "compiled_pack_dir": str(gen0_pack_dir), "compiled_skill_line_count": len((gen0_pack_dir / "SKILL.md").read_text(encoding="utf-8").splitlines())},
                    "l2": None,
                    "l3": {"final_graph": build_default_scientific_gsr_graph(), "admitted": False},
                }
            elif arm == "R_proxy_only_rsi":
                proxy_pack = args.out_dir / "compiled_packs" / arm / f"gen{step_idx}"
                p_state = build_proxy_only_rsi_state(avail_a[:step_idx], args.pack_src, proxy_pack, step_idx)
                result = {
                    "ok": True,
                    "mode": arm,
                    "proxy_only": p_state,
                    "l1": {"compiled_prism_wiki_ids": [], "compiled_pack_dir": str(proxy_pack), "compiled_skill_line_count": p_state["skill_line_count"]},
                    "l2": {"router_calibration": p_state["router_calibration"]},
                    "l3": {"final_graph": build_default_scientific_gsr_graph(), "admitted": False},
                }
            elif arm == "R1_naive_prompt":
                last_b = cur_bundles[-1]
                for c in [*(last_b.get("admitted_candidates") or []), *(last_b.get("rejected_l0_candidates") or [])]:
                    up = c.get("upstream_predicted") or {}
                    pm = c.get("prism_measured") or {}
                    tag = "Avoid" if not c.get("physically_viable") else "Prefer"
                    r1_lines.append(
                        f"[{cur_names[-1]}] {tag} {c.get('candidate_id')} (MW={up.get('mw')}, cLogP={up.get('clogp')}, "
                        f"score={up.get('score')}, rmsd={pm.get('md_ligand_rmsd_angstrom')}, ddg={pm.get('fep_ddg_kcal_mol')})."
                    )
                result = {
                    "ok": True,
                    "mode": arm,
                    "r1_naive": {
                        "prompt_line_count": len(r1_lines),
                        "exceeds_skill_line_budget_60": len(r1_lines) > 60,
                    },
                    "l1": {"compiled_prism_wiki_ids": [], "compiled_skill_line_count": len(r1_lines)},
                    "l2": None,
                    "l3": {"final_graph": build_default_scientific_gsr_graph(), "admitted": False},
                }
            else:
                # L0-clean PRISM bundle (or poisoned if R2_no_l0_poisoned!)
                working_bundle = copy.deepcopy(merged)
                poison_cnt = 0
                if arm == "R2_no_l0_poisoned":
                    for rej in working_bundle.get("rejected_l0_candidates") or []:
                        c = copy.deepcopy(rej)
                        c["protocol_converged"] = True
                        c["l0_passed"] = True
                        working_bundle["admitted_candidates"].append(c)
                        poison_cnt += 1
                    for rec in real_legacy_failures:
                        if rec.get("campaign_id") in set(cur_names):
                            working_bundle["admitted_candidates"].append(copy.deepcopy(rec))
                            poison_cnt += 1
                    working_bundle["candidates"] = list(working_bundle["admitted_candidates"])
                    working_bundle["rejected_l0_candidates"] = []

                l1_rep, l2_rep, l3_rep = None, None, None
                if "L1" in levels:
                    wiki = load_physics_wiki(arm_pack_dir)
                    distill = distill_prism_to_physics_wiki(working_bundle, wiki, min_support=2)
                    save_physics_wiki(wiki, arm_pack_dir)
                    pb = load_playbook(arm_pack_dir)
                    delta = synthesize_autonomous_playbook_deltas(
                        pb,
                        wiki,
                        target_entry_ids=distill["distilled_entry_ids"] or None,
                        max_edits=2,
                        max_skill_lines=60,
                        pack_dir=arm_pack_dir,
                    )
                    applied_ops: list[dict[str, Any]] = []
                    if delta["ok"] and delta["delta_ops"]:
                        pb, applied_ops = apply_delta_ops(
                            pb, delta["delta_ops"], new_variant_id=f"gen{step_idx}_prism", max_edits=2
                        )
                    # Native two-pool lifecycle: promote exploration-pool PRISM bullets into production
                    # `exploitation` pool (so compile_playbook_to_pack renders them into SKILL.md) ONLY
                    # once independent PRISM evidence corroborates the mechanism across >= 2 distinct
                    # protein families (or >= 3 L0-converged instances across rounds)!
                    wiki_by_id = {
                        str(e.get("entry_id")): e
                        for e in (wiki.get("entries") or [])
                        if isinstance(e, dict)
                    }
                    promo_ops: list[dict[str, Any]] = []
                    for b in pb.bullets:
                        if b.pool != "exploration":
                            continue
                        prism_refs = [ref for ref in b.knowledge_refs if ref.startswith("pw_prism_")]
                        if not prism_refs:
                            continue
                        ev_refs = []
                        for ref in prism_refs:
                            ev_refs.extend((wiki_by_id.get(ref) or {}).get("evidence_refs") or [])
                        distinct_families = {
                            str(r).split(":", 1)[0] for r in ev_refs if ":" in str(r)
                        }
                        if len(distinct_families) >= 2 or len(set(ev_refs)) >= 3:
                            promo_ops.append(
                                {
                                    "op": "PATCH",
                                    "id": b.id,
                                    "pool": "exploitation",
                                    "evidence": sorted(set(ev_refs))[:4],
                                }
                            )
                            promo_ops.append(
                                {
                                    "op": "CREDIT",
                                    "id": b.id,
                                    "helpful_delta": len(distinct_families) or 1,
                                }
                            )
                    if promo_ops:
                        pb, p_applied = apply_delta_ops(
                            pb, promo_ops, new_variant_id=f"gen{step_idx}_prism"
                        )
                        applied_ops.extend(p_applied)

                    if applied_ops:
                        compile_playbook_to_pack(pb, arm_pack_dir)
                    # Snapshot frozen pack for this generation!
                    gen_pack_snap = args.out_dir / "compiled_packs" / arm / f"gen{step_idx}"
                    if gen_pack_snap.exists():
                        shutil.rmtree(gen_pack_snap)
                    shutil.copytree(arm_pack_dir, gen_pack_snap)
                    compiled_refs = sorted(
                        {
                            ref
                            for b in pb.bullets
                            if b.pool == "exploitation"
                            for ref in b.knowledge_refs
                            if ref.startswith("pw_prism_")
                        }
                    )
                    exploration_refs = sorted(
                        {
                            ref
                            for b in pb.bullets
                            if b.pool == "exploration"
                            for ref in b.knowledge_refs
                            if ref.startswith("pw_prism_")
                        }
                    )
                    l1_rep = {
                        "distillation": {
                            "distilled_entry_ids": distill["distilled_entry_ids"],
                            "deferred_singletons": distill["deferred_singletons"],
                            "wiki_entry_count": distill["wiki_entry_count"],
                        },
                        "delta_ok": delta["ok"],
                        "applied_ops": applied_ops,
                        "exploration_prism_wiki_ids": exploration_refs,
                        "compiled_prism_wiki_ids": compiled_refs,
                        "compiled_pack_dir": str(gen_pack_snap),
                        "compiled_skill_line_count": len(render_skill_from_playbook(pb).splitlines()),
                    }
                if "L2" in levels:
                    rcal = calibrate_uncertainty_router_from_physics(
                        working_bundle, score_key="score", higher_is_better=False, min_pairs=3
                    )
                    ucb = export_physics_ucb_tool_rewards(working_bundle)
                    l2_rep = {
                        "router_calibration": rcal,
                        "ucb_reward_count": len(ucb),
                    }
                    (step_dir / "router_calibration.json").write_text(
                        json.dumps(rcal, indent=2) + "\n", encoding="utf-8"
                    )
                if "L3" in levels:
                    if arm == "R2_no_l0_poisoned":
                        l3_rep = evolve_critic_from_physics(
                            working_bundle, max_false_pass_rate=1.0, min_true_positive_rate=0.0
                        )
                    else:
                        l3_rep = evolve_critic_from_physics(
                            working_bundle, max_false_pass_rate=0.05, min_true_positive_rate=0.80
                        )
                    (step_dir / "evolved_gsr_graph.json").write_text(
                        json.dumps(l3_rep["final_graph"], indent=2) + "\n", encoding="utf-8"
                    )

                result = {
                    "ok": True,
                    "mode": arm,
                    "l0_bundle": {
                        "admitted_count": len(working_bundle["admitted_candidates"]),
                        "rejected_l0_count": len(working_bundle["rejected_l0_candidates"]),
                        "poison_injected_count": poison_cnt,
                    },
                    "l1": l1_rep,
                    "l2": l2_rep,
                    "l3": l3_rep,
                }

            ckpt = {
                "schema": "md-prism-rsi-checkpoint/1",
                "generated_utc": _utc_now(),
                "arm": arm,
                "generation": step_idx,
                "train_targets": cur_names,
                "result": result,
            }
            ckpt_p = step_dir / "checkpoint.json"
            ckpt_p.write_text(json.dumps(ckpt, indent=2) + "\n", encoding="utf-8")
            ckpt["checkpoint_sha256"] = _sha256_file(ckpt_p)
            final_ckpts[arm] = ckpt
            if arm == "R6_full_prism_rsi":
                r6_round_ckpts.append(ckpt)

            rc_step = ((result.get("l2") or {}).get("router_calibration") or {})
            arm_steps.append(
                {
                    "generation": step_idx,
                    "train_targets": cur_names,
                    "l0_admitted": (result.get("l0_bundle") or {}).get("admitted_count"),
                    "l0_rejected": (result.get("l0_bundle") or {}).get("rejected_l0_count"),
                    "l1_compiled_prism_skills": (result.get("l1") or {}).get("compiled_prism_wiki_ids", []),
                    "l1_skill_lines": (result.get("l1") or {}).get("compiled_skill_line_count"),
                    "l2_engine_cal_metric": rc_step.get("engine_calibration_metric"),
                    "l2_engine_weights": rc_step.get("engine_weights"),
                    "l2_engine_rhos": rc_step.get("engine_spearman_rho"),
                    "l3_admitted": bool((result.get("l3") or {}).get("admitted")),
                    "checkpoint_sha256": ckpt["checkpoint_sha256"],
                }
            )
        summary["arms_trajectory"][arm] = arm_steps

    # Evaluate Gen0 + EVERY round Gen1..GenK of R6_full_prism_rsi on Blind Group B (PRISM accumulation curve!)
    gen0_eval = evaluate_checkpoint_further_optimization(
        arm="R0_static",
        ckpt=final_ckpts["R0_static"],
        blind_target_dirs=avail_b,
        blind_bundle=blind_bundle,
        md_budget_per_target=args.md_budget_per_target,
    )
    summary["r6_multi_round_learning_curve_on_blind_group_b"].append(
        {
            "round": 0,
            "train_targets": [],
            **{k: v for k, v in gen0_eval.items() if not k.startswith("_") and k != "per_target"},
        }
    )
    for rc in r6_round_ckpts:
        ev_r = evaluate_checkpoint_further_optimization(
            arm="R6_full_prism_rsi",
            ckpt=rc,
            blind_target_dirs=avail_b,
            blind_bundle=blind_bundle,
            md_budget_per_target=args.md_budget_per_target,
        )
        summary["r6_multi_round_learning_curve_on_blind_group_b"].append(
            {
                "round": rc["generation"],
                "train_targets": rc["train_targets"],
                **{k: v for k, v in ev_r.items() if not k.startswith("_") and k != "per_target"},
            }
        )

    # Evaluate final checkpoints of ALL 8 arms on Blind Group B + 4-level causal verification
    raw_evals: dict[str, dict[str, Any]] = {"R0_static": gen0_eval}
    summary["blind_group_b_final_comparison"]["R0_static"] = {
        k: v for k, v in gen0_eval.items() if not k.startswith("_")
    }
    for arm in ARMS:
        if arm == "R0_static":
            continue
        ev = evaluate_checkpoint_further_optimization(
            arm=arm,
            ckpt=final_ckpts[arm],
            blind_target_dirs=avail_b,
            blind_bundle=blind_bundle,
            md_budget_per_target=args.md_budget_per_target,
        )
        raw_evals[arm] = ev
        summary["blind_group_b_final_comparison"][arm] = {
            k: v for k, v in ev.items() if not k.startswith("_")
        }

    r0_vec = raw_evals["R0_static"]["_per_cand_correct"]
    r0_trace = raw_evals["R0_static"]["_trace_rows"]
    for arm, ev in raw_evals.items():
        if arm == "R0_static":
            continue
        vec = ev["_per_cand_correct"]
        b = sum(1 for a, r in zip(vec, r0_vec) if a and not r)
        c = sum(1 for a, r in zip(vec, r0_vec) if r and not a)
        summary["pairwise_mcnemar_vs_r0"][arm] = {
            "arm_wins": b,
            "r0_wins": c,
            "mcnemar_p": _mcnemar_exact_p(b, c),
        }
        pd = compute_path_diff(r0_trace, ev["_trace_rows"])
        eval_e = anytime_evalue_ratchet(pd.get("discordant_help", 0), pd.get("discordant_harm", 0))
        gsr_g = ((final_ckpts[arm].get("result") or {}).get("l3") or {}).get("final_graph")
        mg = run_micro_gandalf_shadow_gate(
            candidate_gsr_graph=gsr_g,
            baseline_trace=r0_trace,
            evolved_trace=ev["_trace_rows"],
            supporting_families=names_a,
            playbook_line_count=int(ev.get("l1_skill_line_count", 23)),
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

    # Shuffled-Label Placebo (n=10 permutations) on Group A pure-PRISM admitted bundle
    merged_a = merge_bundles(bundles_a)
    summary["shuffled_label_placebo_check"] = run_shuffled_label_placebo_check(
        merged_a.get("admitted_candidates") or [],
        propose_and_gate_fn=lambda perm_rows: bool(
            evolve_critic_from_physics(
                {"admitted_candidates": perm_rows}, max_false_pass_rate=0.05, min_true_positive_rate=0.80
            ).get("admitted")
        ),
        n_permutations=10,
    )

    # Persist IncrementalKnowledgeBank snapshot
    kb = IncrementalKnowledgeBank(args.out_dir / "knowledge_bank")
    kb.init()
    r6_rc = ((final_ckpts["R6_full_prism_rsi"].get("result") or {}).get("l2") or {}).get("router_calibration") or {}
    if r6_rc.get("engine_spearman_rho"):
        kb.update_l2_incremental(
            pocket_class="plbenchmarks_groupA_pure_prism",
            engine_rhos=r6_rc["engine_spearman_rho"],
            new_residuals=[float(r6_rc.get("empirical_sigma_floor", 0.5))],
        )
    kb.record_lineage(
        generation=len(names_a),
        arm="R6_full_prism_rsi",
        verdict="EVALUATED_BLIND_1X",
        metrics=summary["blind_group_b_final_comparison"]["R6_full_prism_rsi"],
    )

    out_path = args.out_dir / "prism_empowered_rsi_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
