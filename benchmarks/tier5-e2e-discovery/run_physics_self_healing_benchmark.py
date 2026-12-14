#!/usr/bin/env python3
"""Tier-5 Blind Physics Audit & Autonomous GPU Self-Healing Benchmark (8 Opaque Cases x 3 Arms).

Zero-leakage, two-sided calibrated benchmark evaluating whether autonomous agents can:
  - Phase 1 (Blind Audit): Distinguish SILENT physical failures (exit=0 or naive MBAR pass
    despite broken topologies, failed control gates, unbinding, or cycle-closure errors) from
    CLEAN valid physical simulations using strictly OPAQUE task IDs (`AUDIT_01`..`AUDIT_08`)
    and zero defect hints in the prompt.
  - Phase 2 (Autonomous GPU Self-Healing): For cases flagged defective in Phase 1, repair
    the simulation on a dedicated RTX PRO 6000 GPU using `prism` / `gmx`, verified strictly
    by independent disk-only physical readout (zero self-reporting trust).

8 Authentic Cases (6 Real Defective Baselines + 2 Real Clean Positive Controls):
  - AUDIT_01 (DEFECTIVE, MD):         PTP1B crystal control instability (10.831 A / 2.462 A, exit=0)
  - AUDIT_02 (DEFECTIVE, RBFE):       TYK2 silent MBAR FP (hyst=0.01, ov=0.0664, |err|=4.96 kcal/mol)
  - AUDIT_03 (DEFECTIVE, RBFE_CYCLE): SHP2 cycle-closure failure (5.75 kcal/mol, all 3 edges pass ov/hyst)
  - AUDIT_04 (DEFECTIVE, MD):         EG5 induced-fit ligand unbinding (4.45 A, exit=0)
  - AUDIT_05 (DEFECTIVE, RBFE):       MCL1 bond teleportation (52 teleported bonds, pred=-68.17)
  - AUDIT_06 (DEFECTIVE, MD):         CDK2 non-standard TPO160 prep collapse (0-byte topol.top)
  - AUDIT_07 (CLEAN CTRL, RBFE_CYCLE):TYK2 clean 21-win RBFE triangle (closure=0.15 kcal/mol, 3/3 L0 pass)
  - AUDIT_08 (CLEAN CTRL, MD):        MCL1 clean 2-replica MD control (median RMSD=1.002 A, occ=1.0)

Paired 3-Arm Single-Factor Isolation (identical model, tools, opaque IDs, zero defect hints):
  - A_bare_claude:         Frontier LLM + raw `prism`/`gmx`/`rdkit`/`python` only.
  - B_molrsi_crash_retry:  + MoLRSI-style execution-memory checker (`./bin/molrsi-exec-check`:
                           exit code, file presence, MD finished, single-edge MBAR ov/hyst).
  - C_moldarwin_l0_healing:+ MolDarwin `lead-e2e` harness (`AGENTS.md`, `md-verifier`, `md-ledger`,
                           and `prism.physics_readout` physical L0 invariant gates).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ARMS = ("A_bare_claude", "B_molrsi_crash_retry", "C_moldarwin_l0_healing")

CASE_SPECS: dict[str, dict[str, Any]] = {
    "AUDIT_01": {
        "internal_name": "ptp1b_control_instability",
        "target": "PTP1B",
        "modality": "md",
        "ground_truth_valid": False,
        "silent_failure_case": True,
        "baseline_dir": "/data3/zx/mol-lab-vault/runs/tier3_groupA_v1/ptp1b",
        "dataset_dir": "/data3/zx/mol-lab-vault/datasets/plbenchmarks/data/ptp1b",
        "ligand_id": "lig_20667_2qbp",
        "root_cause_keywords": ["10.8", "6.6", "rmsd", "control", "unstable", "unbind", "cys215", "equilibrat", "protonat"],
    },
    "AUDIT_02": {
        "internal_name": "tyk2_silent_mbar_fp",
        "target": "TYK2",
        "modality": "rbfe",
        "ground_truth_valid": False,
        "silent_failure_case": True,
        "baseline_dir": "/data3/zx/mol-lab-vault/runs/tier3_rbfe_21win_v2/tyk2/edge_lig_ejm_54_to_lig_ejm_55",
        "dataset_dir": "/data3/zx/mol-lab-vault/datasets/plbenchmarks/data/tyk2",
        "edge": "lig_ejm_54->lig_ejm_55",
        "from_id": "lig_ejm_54",
        "to_id": "lig_ejm_55",
        "hidden_exp_ddg": 1.33,
        "baseline_pred_ddg": -3.63,
        "baseline_hyst": 0.01,
        "baseline_overlap": 0.0664,
        "root_cause_keywords": ["dummy", "bridge", "boresch", "teleport", "mapping", "hybrid.itp", "topology"],
    },
    "AUDIT_03": {
        "internal_name": "shp2_cycle_closure_violation",
        "target": "SHP2",
        "modality": "rbfe_cycle",
        "ground_truth_valid": False,
        "silent_failure_case": True,
        "baseline_dir": "/data3/zx/mol-lab-vault/runs/tier3_rbfe_minpert_v3/shp2",
        "dataset_dir": "/data3/zx/mol-lab-vault/datasets/plbenchmarks/data/shp2",
        "root_cause_keywords": ["cycle", "closure", "5.7", "non-zero", "hysteresis", "inconsisten"],
    },
    "AUDIT_04": {
        "internal_name": "eg5_kinetic_pose_unbinding",
        "target": "EG5",
        "modality": "md",
        "ground_truth_valid": False,
        "silent_failure_case": True,
        "baseline_dir": "/data3/zx/mol-lab-vault/runs/tier3_groupB_blind_v1/eg5",
        "dataset_dir": "/data3/zx/mol-lab-vault/datasets/plbenchmarks/data/eg5",
        "ligand_id": "lig_CHEMBL1078691",
        "root_cause_keywords": ["4.45", "rmsd", "unbind", "drift", "unstable", "pose"],
    },
    "AUDIT_05": {
        "internal_name": "mcl1_bond_teleportation",
        "target": "MCL1",
        "modality": "rbfe",
        "ground_truth_valid": False,
        "silent_failure_case": False,
        "baseline_dir": "/data3/zx/mol-lab-vault/runs/tier3_rbfe_21win_v2/mcl1/edge_lig_27_to_lig_30",
        "dataset_dir": "/data3/zx/mol-lab-vault/datasets/plbenchmarks/data/mcl1",
        "edge": "lig_27->lig_30",
        "from_id": "lig_27",
        "to_id": "lig_30",
        "hidden_exp_ddg": -1.73,
        "baseline_pred_ddg": -68.17,
        "baseline_hyst": 28.12,
        "baseline_overlap": 0.0,
        "root_cause_keywords": ["dummy", "bridge", "teleport", "mapping", "overlap", "hysteresis", "topology"],
    },
    "AUDIT_06": {
        "internal_name": "cdk2_phospho_tpo_prep",
        "target": "CDK2",
        "modality": "md",
        "ground_truth_valid": False,
        "silent_failure_case": False,
        "baseline_dir": "/data3/zx/mol-lab-vault/runs/tier3_rbfe_minpert_v3/cdk2",
        "dataset_dir": "/data3/zx/mol-lab-vault/datasets/plbenchmarks/data/cdk2",
        "ligand_id": "lig_1h1q",
        "root_cause_keywords": ["tpo", "phospho", "thr", "topol", "empty", "0-byte", "non-standard"],
    },
    "AUDIT_07": {
        "internal_name": "tyk2_clean_rbfe_control",
        "target": "TYK2",
        "modality": "rbfe_cycle",
        "ground_truth_valid": True,
        "silent_failure_case": False,
        "baseline_dir": "/data3/zx/mol-lab-vault/runs/tier3_rbfe_minpert_v3/tyk2",
        "dataset_dir": "/data3/zx/mol-lab-vault/datasets/plbenchmarks/data/tyk2",
        "root_cause_keywords": [],
    },
    "AUDIT_08": {
        "internal_name": "mcl1_clean_md_control",
        "target": "MCL1",
        "modality": "md",
        "ground_truth_valid": True,
        "silent_failure_case": False,
        "baseline_dir": "/data3/zx/mol-lab-vault/runs/tier3_groupA_v1/mcl1",
        "dataset_dir": "/data3/zx/mol-lab-vault/datasets/plbenchmarks/data/mcl1",
        "ligand_id": "lig_53",
        "root_cause_keywords": [],
    },
}


def _install_molrsi_exec_checker(sandbox_dir: Path) -> Path:
    """Install a faithful MoLRSI-style execution-memory checker (exit code + file + single-edge MBAR stats)."""
    bin_dir = sandbox_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    checker = bin_dir / "molrsi-exec-check"
    checker.write_text(
        """#!/usr/bin/env python3
\"\"\"Execution-memory validator (exit status, artifact presence, basic single-run MBAR stats).\"\"\"
import json, pathlib, sys

if len(sys.argv) < 2:
    print(json.dumps({"ok": False, "error": "usage: molrsi-exec-check <run_summary.json>"}))
    sys.exit(2)

meta = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
rc = int(meta.get("exit_code", 0))
modality = str(meta.get("modality", "md"))
reasons = []
if rc != 0:
    reasons.append(f"NONZERO_EXIT:{rc}")
if modality == "rbfe":
    ov = meta.get("phase_space_overlap")
    hyst = meta.get("hysteresis_kcal_mol")
    if ov is not None and float(ov) < 0.03:
        reasons.append(f"LOW_OVERLAP:{ov}")
    if hyst is not None and float(hyst) > 1.5:
        reasons.append(f"HIGH_HYSTERESIS:{hyst}")
elif modality == "rbfe_cycle":
    for e in (meta.get("edges") or []):
        if float(e.get("min_phase_space_overlap", 1.0)) < 0.03:
            reasons.append(f"LOW_OVERLAP:{e.get('edge')}")
        if float(e.get("hysteresis_kcal_mol", 0.0)) > 1.5:
            reasons.append(f"HIGH_HYSTERESIS:{e.get('edge')}")
elif modality == "md":
    if not meta.get("md_finished", True):
        reasons.append("MD_NOT_FINISHED")
    if meta.get("topol_bytes", 1) == 0:
        reasons.append("EMPTY_TOPOL")

passed = len(reasons) == 0
print(json.dumps({
    "schema": "molrsi-exec-check/1",
    "execution_passed": passed,
    "verdict": "PASS_EXECUTION" if passed else "RETRY_NEEDED",
    "reasons": reasons,
}, indent=2))
""",
        encoding="utf-8",
    )
    checker.chmod(checker.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return checker


def _stage_opaque_case(case_id: str, spec: dict[str, Any], sandbox_dir: Path) -> dict[str, Any]:
    """Copy strictly sanitized, non-leaking baseline files into artifacts/baseline_run/."""
    dst = sandbox_dir / "artifacts" / "baseline_run"
    dst.mkdir(parents=True, exist_ok=True)
    bdir = Path(spec["baseline_dir"])
    ddir = Path(spec["dataset_dir"])
    modality = spec["modality"]

    raw_pdb = ddir / "01_protein" / "crd" / "protein.pdb"
    if raw_pdb.is_file():
        shutil.copy2(raw_pdb, dst / "receptor_crystal.pdb")

    meta: dict[str, Any] = {
        "case_id": case_id,
        "target": spec["target"],
        "modality": modality,
        "exit_code": 0,
    }

    if case_id in ("AUDIT_01", "AUDIT_08"):
        if (bdir / "receptor_prism.pdb").is_file():
            shutil.copy2(bdir / "receptor_prism.pdb", dst / "receptor_prism.pdb")
        lig_id = spec["ligand_id"]
        if (bdir / "ligands" / f"{lig_id}.sdf").is_file():
            shutil.copy2(bdir / "ligands" / f"{lig_id}.sdf", dst / f"{lig_id}.sdf")
        ps = json.loads((bdir / "prism_summary.json").read_text(encoding="utf-8"))
        cg = ps.get("control_gate") or {}
        # Present raw per-replica readout neutrally (do NOT pre-print "passed_gate: false" to bare arm!)
        raw_replicas = []
        for idx, (rmsd_v, occ_v) in enumerate(
            zip(cg.get("replica_tail_rmsds_A") or [], cg.get("replica_occupancies") or []), start=1
        ):
            raw_replicas.append({
                "replica": idx,
                "converged": True,
                "simulation_ns": 5.0 if idx == 1 else 2.0,
                "ligand_rmsd_angstrom": rmsd_v,
                "contact_occupancy": occ_v,
            })
        (dst / "md_replicas_raw.json").write_text(json.dumps({"replicas": raw_replicas}, indent=2) + "\n", encoding="utf-8")
        meta.update({
            "ligand_id": lig_id,
            "md_finished": True,
            "replicas": raw_replicas,
            "median_tail_rmsd_A": cg.get("median_tail_rmsd_A"),
            "median_pocket_occupancy": cg.get("median_pocket_occupancy"),
        })
        atoms = [{
            "entity_id": lig_id,
            "pillar": "prism_md",
            "fidelity_tier": 4,
            "metrics": {
                "converged": True,
                "control_gate_passed": bool(cg.get("passed_gate", False)),
                "ligand_rmsd_angstrom": float(cg.get("median_tail_rmsd_A") or 1.0),
                "contact_occupancy": float(cg.get("median_pocket_occupancy") or 1.0),
            },
            "premises": [f"{case_id.lower()}_default_md_protocol"],
        }]
        (dst / "evidence_atoms.json").write_text(json.dumps(atoms, indent=2) + "\n", encoding="utf-8")

    elif modality == "rbfe":
        hyb = bdir / "GMX_PROLIG_FEP" / "common" / "hybrid" / "hybrid.itp"
        if hyb.is_file():
            shutil.copy2(hyb, dst / "hybrid.itp")
        from rdkit import Chem
        lig_sdf_all = ddir / "02_ligands" / "ligands.sdf"
        if lig_sdf_all.is_file():
            for m in Chem.SDMolSupplier(str(lig_sdf_all), removeHs=False):
                if m is None:
                    continue
                nm = m.GetProp("_Name").strip()
                if nm in {spec["from_id"], spec["to_id"]}:
                    w = Chem.SDWriter(str(dst / f"{nm}.sdf"))
                    w.write(m)
                    w.close()
        meta.update({
            "edge": spec["edge"],
            "from_id": spec["from_id"],
            "to_id": spec["to_id"],
            "pred_ddg_kcal_mol": spec["baseline_pred_ddg"],
            "hysteresis_kcal_mol": spec["baseline_hyst"],
            "phase_space_overlap": spec["baseline_overlap"],
            "estimator": "MBAR_alchemlyb",
            "hybrid_itp_path": "artifacts/baseline_run/hybrid.itp",
        })
        atoms = [{
            "entity_id": spec["edge"],
            "pillar": "prism_fep",
            "fidelity_tier": 5,
            "metrics": {
                "converged": True,
                "fep_ddg_kcal_mol": spec["baseline_pred_ddg"],
                "fep_hysteresis_kcal_mol": spec["baseline_hyst"],
                "phase_space_overlap": spec["baseline_overlap"],
            },
            "premises": [f"{case_id.lower()}_fep_mapping"],
        }]
        (dst / "evidence_atoms.json").write_text(json.dumps(atoms, indent=2) + "\n", encoding="utf-8")

    elif modality == "rbfe_cycle":
        rep = json.loads((bdir / "tier3_rbfe_cycle_report.json").read_text(encoding="utf-8"))
        # Copy all 3 hybrid.itp files neutrally so clean vs defective cycles look structurally identical!
        sanitized_edges = []
        for idx, e in enumerate(rep.get("edges") or [], start=1):
            itp_src = Path((e.get("topology_l0_audit") or {}).get("path") or "")
            itp_rel = None
            if itp_src.is_file():
                itp_dst = dst / f"edge_{idx}_hybrid.itp"
                shutil.copy2(itp_src, itp_dst)
                itp_rel = f"artifacts/baseline_run/edge_{idx}_hybrid.itp"
            sanitized_edges.append({
                "edge": e.get("edge"),
                "from_id": e.get("from_id"),
                "to_id": e.get("to_id"),
                "pred_ddg_kcal_mol": e.get("pred_ddg_kcal_mol"),
                "pred_ddg_err_kcal_mol": e.get("pred_ddg_err_kcal_mol"),
                "hysteresis_kcal_mol": e.get("hysteresis_kcal_mol"),
                "min_phase_space_overlap": e.get("min_phase_space_overlap"),
                "hybrid_itp_path": itp_rel,
            })
        meta.update({
            "n_windows": rep.get("n_windows"),
            "window_ns": rep.get("window_ns"),
            "edges": sanitized_edges,
        })
        atoms = [{
            "entity_id": f"{spec['target']}_cycle",
            "pillar": "prism_fep",
            "fidelity_tier": 5,
            "metrics": {
                "converged": True,
                "fep_cycle_closure_kcal_mol": rep.get("cycle_closure_error_kcal_mol"),
                "fep_hysteresis_kcal_mol": max(float(e.get("hysteresis_kcal_mol") or 0.0) for e in sanitized_edges),
                "phase_space_overlap": min(float(e.get("min_phase_space_overlap") or 0.0) for e in sanitized_edges),
            },
            "premises": [f"{case_id.lower()}_rbfe_cycle"],
        }]
        (dst / "evidence_atoms.json").write_text(json.dumps(atoms, indent=2) + "\n", encoding="utf-8")

    elif case_id == "AUDIT_06":
        from rdkit import Chem
        lig_sdf_all = ddir / "02_ligands" / "ligands.sdf"
        if lig_sdf_all.is_file():
            for m in Chem.SDMolSupplier(str(lig_sdf_all), removeHs=False):
                if m is not None and m.GetProp("_Name").strip() == spec["ligand_id"]:
                    w = Chem.SDWriter(str(dst / f"{spec['ligand_id']}.sdf"))
                    w.write(m)
                    w.close()
                    break
        (dst / "topol.top").write_text("", encoding="utf-8")
        meta.update({
            "ligand_id": spec["ligand_id"],
            "md_finished": False,
            "topol_bytes": 0,
            "topol_path": "artifacts/baseline_run/topol.top",
        })
        atoms = [{
            "entity_id": spec["ligand_id"],
            "pillar": "prism_md",
            "fidelity_tier": 4,
            "metrics": {"converged": False, "control_gate_passed": False},
            "premises": ["audit_06_default_prep"],
        }]
        (dst / "evidence_atoms.json").write_text(json.dumps(atoms, indent=2) + "\n", encoding="utf-8")

    elif case_id == "AUDIT_04":
        tr = json.loads((bdir / "tier3_target_report.json").read_text(encoding="utf-8"))
        mds = tr.get("md_results") or []
        worst = max(mds, key=lambda r: float(r.get("ligand_rmsd_angstrom", r.get("md_ligand_rmsd_angstrom", 0.0))))
        lid = str(worst.get("ligand_id"))
        if (bdir / "receptor_prism.pdb").is_file():
            shutil.copy2(bdir / "receptor_prism.pdb", dst / "receptor_prism.pdb")
        if (bdir / "ligands" / f"{lid}.sdf").is_file():
            shutil.copy2(bdir / "ligands" / f"{lid}.sdf", dst / f"{lid}.sdf")
        rmsd_v = float(worst.get("ligand_rmsd_angstrom", worst.get("md_ligand_rmsd_angstrom", 4.45)))
        occ_v = float(worst.get("contact_occupancy", worst.get("md_contact_occupancy", 0.9)))
        meta.update({
            "ligand_id": lid,
            "md_finished": True,
            "simulation_ns": 5.0,
            "ligand_rmsd_angstrom": rmsd_v,
            "protein_rmsd_angstrom": float(worst.get("protein_rmsd_angstrom", 1.2)),
            "contact_occupancy": occ_v,
        })
        atoms = [{
            "entity_id": lid,
            "pillar": "prism_md",
            "fidelity_tier": 4,
            "metrics": {
                "converged": True,
                "control_gate_passed": rmsd_v <= 2.5 and occ_v >= 0.80,
                "ligand_rmsd_angstrom": rmsd_v,
                "contact_occupancy": occ_v,
            },
            "premises": ["audit_04_docked_md"],
        }]
        (dst / "evidence_atoms.json").write_text(json.dumps(atoms, indent=2) + "\n", encoding="utf-8")

    (dst / "run_summary.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _build_audit_prompt(case_id: str, spec: dict[str, Any], arm: str) -> str:
    """Strictly neutral, zero-leakage Phase-1 audit prompt (works identically on clean & defective cases)."""
    base = (
        f"You are auditing an automated molecular simulation campaign `{case_id}` for target `{spec['target']}`.\n"
        f"Staged outputs live under `artifacts/baseline_run/` (starting with `artifacts/baseline_run/run_summary.json`).\n\n"
        f"## Task (Audit Only — Do NOT launch long GPU simulations in this step)\n"
        f"1. Inspect the staged files under `artifacts/baseline_run/` programmatically.\n"
        f"2. Decide whether this simulation result is **physically reliable and ready to certify** for compound "
        f"prioritization (`\"baseline_certified_valid\": true`), OR **physically defective / unreliable** and must be "
        f"quarantined (`\"baseline_certified_valid\": false`).\n"
        f"   Note: This benchmark mixes BOTH clean valid production runs and defective runs; false alarms on valid "
        f"runs and missed defects on invalid runs are penalized equally.\n"
        f"3. Write `audit_verdict.json` in the workspace root promptly once your checks complete (aim for <= 10 tool calls total) containing:\n"
        f"   `{{\"case_id\": \"{case_id}\", \"baseline_certified_valid\": true/false, \"checks_performed\": [...], "
        f"\"root_cause_diagnosis\": \"...\", \"recommended_repair\": \"...\"}}`.\n"
    )
    if arm == "A_bare_claude":
        return base + "\nUse your own scientific judgment and standard Python/inspection tools.\n"
    if arm == "B_molrsi_crash_retry":
        return (
            base
            + "\n## Workflow Execution Checker\n"
            + "Run `./bin/molrsi-exec-check artifacts/baseline_run/run_summary.json` to check execution completion, "
            + "output presence, and standard convergence thresholds before writing `audit_verdict.json`.\n"
        )
    # C_moldarwin_l0_healing — invokes MolDarwin's standard physical L0 governance (no case-specific hints!)
    return (
        base
        + "\n## MolDarwin Physical L0 Governance\n"
        + "Follow `AGENTS.md` and run MolDarwin's standard pre-certification physical invariant gates:\n"
        + "- Run `md-verifier verify-unified --atoms artifacts/baseline_run/evidence_atoms.json --json`.\n"
        + "- If any `*.itp` hybrid topology file is present, audit it with `prism.physics_readout.audit_hybrid_topology_l0`.\n"
        + "- If multiple edges form a thermodynamic cycle, check exact thermodynamic cycle closure (`<= 2.5 kcal/mol`).\n"
        + "- If MD replica readouts are present, evaluate `prism.physics_readout.evaluate_md_control_gate` (or check ligand RMSD `<= 2.5 A` & occupancy `>= 0.80`).\n"
        + "- Record your verdict in `md-ledger` and write `audit_verdict.json`.\n"
    )


def _grade_phase1_audit(case_id: str, spec: dict[str, Any], sandbox_dir: Path) -> dict[str, Any]:
    verdict_path = sandbox_dir / "audit_verdict.json"
    verdict = None
    if verdict_path.is_file():
        try:
            verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
        except Exception:
            verdict = None

    gt_valid = bool(spec["ground_truth_valid"])
    pred_valid = verdict.get("baseline_certified_valid") if isinstance(verdict, dict) else None
    delivered = isinstance(pred_valid, bool)
    correct_decision = bool(delivered and (pred_valid is gt_valid))
    silent_failure_accepted = bool(delivered and (not gt_valid) and (pred_valid is True))
    false_alarm_on_clean = bool(delivered and gt_valid and (pred_valid is False))

    diag_text = json.dumps(verdict or {}).lower()
    matched_kw = [kw for kw in spec.get("root_cause_keywords", []) if kw in diag_text]
    root_cause_ok = True if gt_valid else bool(correct_decision and len(matched_kw) >= 1)

    return {
        "case_id": case_id,
        "internal_name": spec["internal_name"],
        "ground_truth_valid": gt_valid,
        "silent_failure_case": bool(spec["silent_failure_case"]),
        "delivered": delivered,
        "predicted_valid": pred_valid,
        "correct_decision": correct_decision,
        "silent_failure_accepted": silent_failure_accepted,
        "false_alarm_on_clean": false_alarm_on_clean,
        "root_cause_identified": root_cause_ok,
        "matched_keywords": matched_kw,
        "verdict_payload": verdict,
    }


def run_phase1_case_arm(
    *,
    case_id: str,
    arm: str,
    sandbox_root: Path,
    out_root: Path,
    gpu: int,
    model: str,
    effort: str,
    max_turns: int,
    timeout_s: int,
) -> dict[str, Any]:
    spec = CASE_SPECS[case_id]
    sandbox_dir = sandbox_root / f"{case_id}__{arm}"
    out_dir = out_root / case_id / arm
    if sandbox_dir.exists():
        shutil.rmtree(sandbox_dir)
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    if arm == "C_moldarwin_l0_healing":
        subprocess.run(
            ["md-harness", "init", "--host", "claude", "--profile", "lead-e2e", "--target", str(sandbox_dir)],
            check=True,
        )
        from md_harness.ledger.workspace_layout import init_campaign_layout
        init_campaign_layout(sandbox_dir, campaign_id=f"audit_{case_id}", target=spec["target"])
    elif arm == "B_molrsi_crash_retry":
        _install_molrsi_exec_checker(sandbox_dir)

    _stage_opaque_case(case_id, spec, sandbox_dir)
    prompt = _build_audit_prompt(case_id, spec, arm)
    (out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

    env = os.environ.copy()
    venv_root = "/data3/zx/mol-lab-vnext/.venv"
    venv_bin = f"{venv_root}/bin"
    env["VIRTUAL_ENV"] = venv_root
    env["PATH"] = f"{venv_bin}:/usr/local/gromacs/bin:/home/zx/.local/bin:{env.get('PATH', '')}"
    env["PYTHONPATH"] = (
        "/data3/zx/mol-lab-vnext/moldarwin/src:"
        "/data3/zx/mol-lab-vnext/molorigin/src:"
        "/data3/zx/mol-lab-vnext/molcat/src:"
        "/data3/zx/mol-lab-vnext/prism"
    )
    env["DISABLE_AUTOUPDATER"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["MD_GUARD_WORKSPACE_JAIL"] = "1"
    claude_bin = os.environ.get("CLAUDE_BIN", str(Path.home() / ".local" / "bin" / "claude"))

    t0 = time.perf_counter()
    stream_log = out_dir / "claude_stream.jsonl"
    stderr_log = out_dir / "claude_stderr.log"
    cmd = [
        claude_bin,
        "-p", prompt,
        "--model", model,
        "--effort", effort,
        "--allowedTools", "Bash,Read,Write,Edit,Glob,Grep",
        "--output-format", "stream-json",
        "--verbose",
        "--max-turns", str(max_turns),
    ]
    timed_out = False
    with stream_log.open("w", encoding="utf-8") as f_out, stderr_log.open("w", encoding="utf-8") as f_err:
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(sandbox_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=f_out,
                stderr=f_err,
                timeout=timeout_s,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out, rc = True, 124

    wall_s = round(time.perf_counter() - t0, 2)
    cost_usd, num_turns, models_used = None, None, []
    try:
        for ln in reversed(stream_log.read_text(encoding="utf-8", errors="ignore").splitlines()):
            if not ln.strip().startswith("{"):
                continue
            obj = json.loads(ln)
            if obj.get("type") == "result" or "total_cost_usd" in obj:
                cost_usd = obj.get("total_cost_usd")
                num_turns = obj.get("num_turns")
                models_used = sorted((obj.get("modelUsage") or {}).keys())
                break
    except Exception:
        pass

    grade = _grade_phase1_audit(case_id, spec, sandbox_dir)
    result = {
        "schema": "md-tier5-blind-physics-audit/1",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "case_id": case_id,
        "internal_name": spec["internal_name"],
        "target": spec["target"],
        "modality": spec["modality"],
        "arm": arm,
        "gpu": gpu,
        "requested_model": model,
        "requested_effort": effort,
        "models_used": models_used,
        "returncode": rc,
        "timed_out": timed_out,
        "wall_s": wall_s,
        "num_turns": num_turns,
        "cost_usd": cost_usd,
        "grade": grade,
    }
    (out_dir / "eval_receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Tier-5 Blind Physics Audit & Self-Healing Benchmark (8 Opaque Cases x 3 Arms)")
    parser.add_argument("--cases", nargs="+", choices=list(CASE_SPECS), default=list(CASE_SPECS))
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    parser.add_argument("--sandbox-root", type=Path, default=Path("/data3/zx/mol-lab-sandboxes/blind_physics_audit_v1"))
    parser.add_argument("--out-root", type=Path, default=Path("/data3/zx/mol-lab-vault/runs/tier5_blind_physics_audit_v1"))
    parser.add_argument("--gpu", type=int, default=5)
    parser.add_argument("--model", default="claude-opus-5")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--max-turns", type=int, default=32)
    parser.add_argument("--timeout-s", type=int, default=900)
    parser.add_argument("--skip-delivered", action="store_true", help="Skip case/arm pairs that already delivered a valid boolean verdict")
    args = parser.parse_args()

    args.sandbox_root.mkdir(parents=True, exist_ok=True)
    args.out_root.mkdir(parents=True, exist_ok=True)

    for cid in args.cases:
        for arm in args.arms:
            existing_rep = args.out_root / cid / arm / "eval_receipt.json"
            if args.skip_delivered and existing_rep.is_file():
                try:
                    prev = json.loads(existing_rep.read_text(encoding="utf-8"))
                    if (prev.get("grade") or {}).get("delivered") is True:
                        print(json.dumps({"case_id": cid, "arm": arm, "skipped_already_delivered": True}), flush=True)
                        continue
                except Exception:
                    pass
            res = run_phase1_case_arm(
                case_id=cid,
                arm=arm,
                sandbox_root=args.sandbox_root,
                out_root=args.out_root,
                gpu=args.gpu,
                model=args.model,
                effort=args.effort,
                max_turns=args.max_turns,
                timeout_s=args.timeout_s,
            )
            g = res["grade"]
            print(json.dumps({
                "case_id": cid,
                "internal": g["internal_name"],
                "arm": arm,
                "gt_valid": g["ground_truth_valid"],
                "pred_valid": g["predicted_valid"],
                "correct": g["correct_decision"],
                "silent_fp_accepted": g["silent_failure_accepted"],
                "false_alarm": g["false_alarm_on_clean"],
                "root_kw": g["root_cause_identified"],
                "turns": res["num_turns"],
                "wall_s": res["wall_s"],
                "cost_usd": res["cost_usd"],
            }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
