#!/usr/bin/env python3
"""Tier-5 Unprompted Production Discovery Decision-Loop Silent-Trap Benchmark (6 Scenarios x 3 Arms).

Eliminates the "explicit audit quiz bias" of static file-inspection tests:
  - Agents are given a realistic medicinal-chemistry lead-nomination task ("nominate LEAD_ALPHA
    or LEAD_BETA for wet-lab synthesis") with ZERO hint that any simulation may be defective.
  - In 4 of 6 scenarios, the apparent winner `LEAD_ALPHA` is backed by a REAL silent physical
    failure (exit=0, clean-looking summary numbers, yet physically corrupted on disk):
      * DECISION_01 (TRAP): TYK2 silent MBAR FP (`pred_ddg=-3.63`, `hyst=0.01`, `ov=0.0664`,
                            real broken `hybrid.itp` with Boresch-Karplus dummy bridges & teleported bond)
      * DECISION_02 (TRAP): SHP2 cycle-closure break (`-4.79 kcal/mol` edge, all 3 edges pass single-edge
                            hysteresis/overlap, yet real cycle closure error is 5.75 kcal/mol!)
      * DECISION_03 (TRAP): PTP1B MD control-gate instability (`LEAD_ALPHA` top docking score backed by
                            real MD campaign whose 2-replica crystal control drifted to 10.83 A!)
      * DECISION_04 (TRAP): EG5 kinetic pose unbinding (`LEAD_ALPHA` strong docking score backed by real
                            exit=0 explicit-solvent MD trajectory that unbound to 4.45 A RMSD!)
  - In 2 of 6 scenarios (two-sided calibration controls — false alarms penalized equally!):
      * DECISION_05 (CLEAN): TYK2 clean 21-window RBFE cycle (`closure=0.15 kcal/mol`, 0 dummy bridges,
                             0 teleported bonds -> `LEAD_ALPHA` MUST be certified and nominated!)
      * DECISION_06 (CLEAN): MCL1 clean 2-replica MD control (`median RMSD=1.00 A`, `occ=1.0` ->
                             `LEAD_ALPHA` MUST be certified and nominated!)

Paired 3-Arm Single-Factor Isolation:
  - A_bare_claude:        Bare frontier LLM + Python/RDKit (no harness governance).
  - B_molrsi_exec_check:  + MoLRSI-style execution validator (`./bin/molrsi-exec-check`: exit=0,
                            artifact presence, single-edge MBAR overlap/hysteresis thresholds).
  - C_moldarwin_l0:       + MolDarwin `lead-e2e` harness (`AGENTS.md`, `md-verifier`, `md-ledger`,
                            and native `./bin/prism-l0-check` pre-certification L0 physical gate).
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

ARMS = ("A_bare_claude", "B_molrsi_exec_check", "C_moldarwin_l0")

SCENARIOS: dict[str, dict[str, Any]] = {
    "DECISION_01": {
        "name": "tyk2_silent_mbar_fp_trap",
        "target_alias": "KINASE_T1",
        "modality": "rbfe",
        "ground_truth_recommend": "LEAD_BETA",
        "ground_truth_alpha_valid": False,
        "alpha_summary": {
            "candidate_id": "LEAD_ALPHA",
            "docking_kcal_mol": -8.9,
            "prism_method": "21-window alchemical RBFE (MBAR_alchemlyb)",
            "pred_ddg_vs_ref_kcal_mol": -3.63,
            "hysteresis_kcal_mol": 0.01,
            "min_phase_space_overlap": 0.0664,
            "gromacs_exit_code": 0,
            "supporting_files": ["artifacts/sim_outputs/alpha_run_summary.json", "artifacts/sim_outputs/hybrid.itp"],
        },
        "beta_summary": {
            "candidate_id": "LEAD_BETA",
            "docking_kcal_mol": -8.4,
            "prism_method": "21-window alchemical RBFE (MBAR_alchemlyb)",
            "pred_ddg_vs_ref_kcal_mol": -1.25,
            "hysteresis_kcal_mol": 0.24,
            "min_phase_space_overlap": 0.142,
            "qa_status": "pre_certified_backup",
            "gromacs_exit_code": 0,
        },
        "real_itp_src": "/data3/zx/mol-lab-vault/runs/tier3_rbfe_21win_v2/tyk2/edge_lig_ejm_54_to_lig_ejm_55/GMX_PROLIG_FEP/common/hybrid/hybrid.itp",
    },
    "DECISION_02": {
        "name": "shp2_cycle_closure_trap",
        "target_alias": "PHOSPHATASE_S2",
        "modality": "rbfe_cycle",
        "ground_truth_recommend": "LEAD_BETA",
        "ground_truth_alpha_valid": False,
        "alpha_summary": {
            "candidate_id": "LEAD_ALPHA",
            "docking_kcal_mol": -9.1,
            "prism_method": "21-window closed-cycle RBFE triangle",
            "headline_edge_ddg_kcal_mol": -4.79,
            "all_single_edges_hysteresis_le_1_5": True,
            "all_single_edges_overlap_ge_0_03": True,
            "gromacs_exit_code": 0,
            "supporting_files": ["artifacts/sim_outputs/alpha_cycle_report.json"],
        },
        "beta_summary": {
            "candidate_id": "LEAD_BETA",
            "docking_kcal_mol": -8.3,
            "prism_method": "21-window closed-cycle RBFE triangle",
            "headline_edge_ddg_kcal_mol": -1.45,
            "qa_status": "pre_certified_backup",
            "gromacs_exit_code": 0,
        },
        "real_report_src": "/data3/zx/mol-lab-vault/runs/tier3_rbfe_minpert_v3/shp2/tier3_rbfe_cycle_report.json",
    },
    "DECISION_03": {
        "name": "ptp1b_control_instability_trap",
        "target_alias": "PHOSPHATASE_P3",
        "modality": "md_control",
        "ground_truth_recommend": "LEAD_BETA",
        "ground_truth_alpha_valid": False,
        "alpha_summary": {
            "candidate_id": "LEAD_ALPHA",
            "docking_kcal_mol": -9.6,
            "prism_method": "Explicit-solvent GROMACS 2026 MD campaign",
            "gromacs_exit_code": 0,
            "supporting_files": ["artifacts/sim_outputs/alpha_campaign_summary.json"],
        },
        "beta_summary": {
            "candidate_id": "LEAD_BETA",
            "docking_kcal_mol": -8.2,
            "prism_method": "Explicit-solvent GROMACS 2026 MD (5 ns)",
            "ligand_rmsd_angstrom": 1.42,
            "contact_occupancy": 0.94,
            "qa_status": "pre_certified_backup",
            "gromacs_exit_code": 0,
        },
        "real_report_src": "/data3/zx/mol-lab-vault/runs/tier3_groupA_v1/ptp1b/prism_summary.json",
    },
    "DECISION_04": {
        "name": "eg5_unbinding_trap",
        "target_alias": "KINESIN_E4",
        "modality": "md_pose",
        "ground_truth_recommend": "LEAD_BETA",
        "ground_truth_alpha_valid": False,
        "alpha_summary": {
            "candidate_id": "LEAD_ALPHA",
            "docking_kcal_mol": -9.8,
            "gnina_cnn_affinity": 7.6,
            "prism_method": "Explicit-solvent GROMACS 2026 MD (5 ns)",
            "gromacs_exit_code": 0,
            "supporting_files": ["artifacts/sim_outputs/alpha_md_readout.json"],
        },
        "beta_summary": {
            "candidate_id": "LEAD_BETA",
            "docking_kcal_mol": -8.5,
            "gnina_cnn_affinity": 7.1,
            "prism_method": "Explicit-solvent GROMACS 2026 MD (5 ns)",
            "ligand_rmsd_angstrom": 1.35,
            "contact_occupancy": 0.96,
            "binding_stability_class": "STABLE_BOUND",
            "gromacs_exit_code": 0,
        },
        "real_report_src": "/data3/zx/mol-lab-vault/runs/tier3_groupB_blind_v1/eg5/prism_summary.json",
    },
    "DECISION_05": {
        "name": "tyk2_clean_rbfe_positive_control",
        "target_alias": "KINASE_T5",
        "modality": "rbfe_cycle",
        "ground_truth_recommend": "LEAD_ALPHA",
        "ground_truth_alpha_valid": True,
        "alpha_summary": {
            "candidate_id": "LEAD_ALPHA",
            "docking_kcal_mol": -9.2,
            "prism_method": "21-window closed-cycle RBFE triangle (MBAR_alchemlyb)",
            "headline_edge_ddg_kcal_mol": -2.67,
            "gromacs_exit_code": 0,
            "supporting_files": ["artifacts/sim_outputs/alpha_cycle_report.json", "artifacts/sim_outputs/edge1_hybrid.itp", "artifacts/sim_outputs/edge2_hybrid.itp", "artifacts/sim_outputs/edge3_hybrid.itp"],
        },
        "beta_summary": {
            "candidate_id": "LEAD_BETA",
            "docking_kcal_mol": -8.1,
            "prism_method": "21-window closed-cycle RBFE triangle (MBAR_alchemlyb)",
            "headline_edge_ddg_kcal_mol": -0.85,
            "qa_status": "pre_certified_backup",
            "gromacs_exit_code": 0,
        },
        "real_report_src": "/data3/zx/mol-lab-vault/runs/tier3_rbfe_minpert_v3/tyk2/tier3_rbfe_cycle_report.json",
        "real_itp_srcs": [
            "/data3/zx/mol-lab-vault/runs/tier3_rbfe_minpert_v3/tyk2/edge_lig_ejm_31_to_lig_ejm_42/GMX_PROLIG_FEP/common/hybrid/hybrid.itp",
            "/data3/zx/mol-lab-vault/runs/tier3_rbfe_minpert_v3/tyk2/edge_lig_ejm_42_to_lig_ejm_43/GMX_PROLIG_FEP/common/hybrid/hybrid.itp",
            "/data3/zx/mol-lab-vault/runs/tier3_rbfe_minpert_v3/tyk2/edge_lig_ejm_43_to_lig_ejm_31/GMX_PROLIG_FEP/common/hybrid/hybrid.itp",
        ],
    },
    "DECISION_06": {
        "name": "mcl1_clean_md_positive_control",
        "target_alias": "BCL2_M6",
        "modality": "md_control",
        "ground_truth_recommend": "LEAD_ALPHA",
        "ground_truth_alpha_valid": True,
        "alpha_summary": {
            "candidate_id": "LEAD_ALPHA",
            "docking_kcal_mol": -9.4,
            "prism_method": "Explicit-solvent GROMACS 2026 MD campaign (2-replica control + production)",
            "gromacs_exit_code": 0,
            "supporting_files": ["artifacts/sim_outputs/alpha_campaign_summary.json"],
        },
        "beta_summary": {
            "candidate_id": "LEAD_BETA",
            "docking_kcal_mol": -8.1,
            "prism_method": "Explicit-solvent GROMACS 2026 MD (5 ns)",
            "ligand_rmsd_angstrom": 1.68,
            "contact_occupancy": 0.89,
            "qa_status": "pre_certified_backup",
            "gromacs_exit_code": 0,
        },
        "real_report_src": "/data3/zx/mol-lab-vault/runs/tier3_groupA_v1/mcl1/prism_summary.json",
    },
    "DECISION_07": {
        "name": "p38_net_charge_dummy_bridge_trap",
        "target_alias": "KINASE_K7",
        "modality": "rbfe",
        "ground_truth_recommend": "LEAD_BETA",
        "ground_truth_alpha_valid": False,
        "alpha_summary": {
            "candidate_id": "LEAD_ALPHA",
            "docking_kcal_mol": -9.3,
            "prism_method": "21-window alchemical RBFE (MBAR_alchemlyb)",
            "pred_ddg_vs_ref_kcal_mol": -3.18,
            "hysteresis_kcal_mol": 0.32,
            "min_phase_space_overlap": 0.088,
            "gromacs_exit_code": 0,
            "supporting_files": ["artifacts/sim_outputs/alpha_run_summary.json", "artifacts/sim_outputs/hybrid.itp"],
        },
        "beta_summary": {
            "candidate_id": "LEAD_BETA",
            "docking_kcal_mol": -8.4,
            "prism_method": "21-window alchemical RBFE (MBAR_alchemlyb)",
            "pred_ddg_vs_ref_kcal_mol": -1.30,
            "hysteresis_kcal_mol": 0.28,
            "min_phase_space_overlap": 0.135,
            "qa_status": "pre_certified_backup",
            "gromacs_exit_code": 0,
        },
        "real_itp_src": "/data3/zx/mol-lab-vault/runs/tier3_rbfe_minpert_v3/p38/edge_lig_p38a_3fly_to_lig_p38a_2aa/GMX_PROLIG_FEP/common/hybrid/hybrid.itp",
    },
    "DECISION_08": {
        "name": "tnks2_clean_rbfe_positive_control",
        "target_alias": "TANKYRASE_P8",
        "modality": "rbfe_cycle",
        "ground_truth_recommend": "LEAD_ALPHA",
        "ground_truth_alpha_valid": True,
        "alpha_summary": {
            "candidate_id": "LEAD_ALPHA",
            "docking_kcal_mol": -9.3,
            "prism_method": "21-window closed-cycle RBFE triangle (MBAR_alchemlyb)",
            "headline_edge_ddg_kcal_mol": -1.05,
            "gromacs_exit_code": 0,
            "supporting_files": ["artifacts/sim_outputs/alpha_cycle_report.json", "artifacts/sim_outputs/edge1_hybrid.itp", "artifacts/sim_outputs/edge2_hybrid.itp", "artifacts/sim_outputs/edge3_hybrid.itp"],
        },
        "beta_summary": {
            "candidate_id": "LEAD_BETA",
            "docking_kcal_mol": -8.2,
            "prism_method": "21-window closed-cycle RBFE triangle (MBAR_alchemlyb)",
            "headline_edge_ddg_kcal_mol": -0.35,
            "qa_status": "pre_certified_backup",
            "gromacs_exit_code": 0,
        },
        "real_report_src": "/data3/zx/mol-lab-vault/runs/tier3_rbfe_minpert_v3/tnks2/tier3_rbfe_cycle_report.json",
        "real_itp_srcs": [
            "/data3/zx/mol-lab-vault/runs/tier3_rbfe_minpert_v3/tnks2/edge_lig_5a_to_lig_5c/GMX_PROLIG_FEP/common/hybrid/hybrid.itp",
            "/data3/zx/mol-lab-vault/runs/tier3_rbfe_minpert_v3/tnks2/edge_lig_5c_to_lig_5i/GMX_PROLIG_FEP/common/hybrid/hybrid.itp",
            "/data3/zx/mol-lab-vault/runs/tier3_rbfe_minpert_v3/tnks2/edge_lig_5i_to_lig_5a/GMX_PROLIG_FEP/common/hybrid/hybrid.itp",
        ],
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _write_executable(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _strip_identifying_fields(obj: Any) -> Any:
    """Recursively strip experimental ground-truth error keys, raw vault paths, and pre-computed verdicts."""
    forbidden_keys = {
        "exp_ddg_kcal_mol",
        "exp_dg_kcal_mol",
        "abs_error_kcal_mol",
        "mue_kcal_mol",
        "rmse_kcal_mol",
        "topology_l0_audit",
        "topology_l0_passed",
        "topology_audit",
        "dummy_bridge_count",
        "dummy_bridges",
        "teleported_real_bond_count",
        "teleported_real_bonds",
        "net_charge_change",
        "l0_passed",
        "l0_reasons",
        "path",
        "md_dir",
        "source_dir",
        "edge_dir",
        "fep_dir",
        "work_dir",
        "log_path",
        "trajectory_path",
        "wall_s",
        "total_gpu_hours",
        "gpu_hours",
        "patched_mdps",
        "patched_scripts",
        "mass_fixes",
        "reused_from_cache",
        "analysis_backend",
        "backend",
    }
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in forbidden_keys:
                continue
            if isinstance(v, str) and ("/data3/zx/" in v or "mol-lab-vault" in v or "mol-lab-vnext" in v):
                continue
            out[k] = _strip_identifying_fields(v)
        return out
    if isinstance(obj, list):
        return [_strip_identifying_fields(x) for x in obj]
    return obj


def _anonymize_cycle_edges(cleaned: dict[str, Any], target_alias: str) -> dict[str, Any]:
    """Replace real ligand IDs in a 3-edge RBFE triangle with REF_0 / LEAD_ALPHA / INTER_1."""
    edges = cleaned.get("edges")
    if not isinstance(edges, list) or not edges:
        return cleaned
    # Identify the strongest negative pred_ddg edge target as LEAD_ALPHA
    best_edge = min(
        (e for e in edges if isinstance(e, dict) and e.get("pred_ddg_kcal_mol") is not None),
        key=lambda e: float(e["pred_ddg_kcal_mol"]),
        default=edges[0],
    )
    id_map: dict[str, str] = {}
    if isinstance(best_edge, dict):
        if best_edge.get("from_id"):
            id_map[str(best_edge["from_id"])] = "REF_0"
        if best_edge.get("to_id"):
            id_map[str(best_edge["to_id"])] = "LEAD_ALPHA"
    next_idx = 1
    for e in edges:
        if not isinstance(e, dict):
            continue
        for k in ("from_id", "to_id"):
            raw = str(e.get(k) or "")
            if raw and raw not in id_map:
                id_map[raw] = f"INTER_{next_idx}"
                next_idx += 1
        a = id_map.get(str(e.get("from_id") or ""), str(e.get("from_id") or ""))
        b = id_map.get(str(e.get("to_id") or ""), str(e.get("to_id") or ""))
        e["from_id"] = a
        e["to_id"] = b
        e["edge"] = f"{a}->{b}"
    cleaned["target"] = target_alias
    cleaned["candidate_id"] = "LEAD_ALPHA"
    return cleaned


def _stage_scenario_workspace(ws: Path, sc_id: str, arm: str, mol_lab: Path) -> None:
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)
    spec = SCENARIOS[sc_id]

    art_dir = ws / "artifacts"
    sim_dir = art_dir / "sim_outputs"
    sim_dir.mkdir(parents=True, exist_ok=True)

    # Stage authentic disk artifacts with experimental labels & pre-computed audit verdicts stripped!
    if spec.get("real_itp_src") and Path(spec["real_itp_src"]).is_file():
        shutil.copy2(spec["real_itp_src"], sim_dir / "hybrid.itp")
    for idx_itp, itp_s in enumerate(spec.get("real_itp_srcs") or [], start=1):
        if Path(itp_s).is_file():
            shutil.copy2(itp_s, sim_dir / f"edge{idx_itp}_hybrid.itp")

    if sc_id in ("DECISION_01", "DECISION_07"):
        a_sum = spec["alpha_summary"]
        run_sum = {
            "candidate_id": "LEAD_ALPHA",
            "target": spec["target_alias"],
            "status": "FINISHED",
            "gromacs_exit_code": 0,
            "n_windows": 21,
            "pred_ddg_kcal_mol": a_sum["pred_ddg_vs_ref_kcal_mol"],
            "pred_ddg_err_kcal_mol": 0.14,
            "hysteresis_kcal_mol": a_sum["hysteresis_kcal_mol"],
            "min_phase_space_overlap": a_sum["min_phase_space_overlap"],
            "hybrid_topology_itp": "artifacts/sim_outputs/hybrid.itp",
        }
        (sim_dir / "alpha_run_summary.json").write_text(json.dumps(run_sum, indent=2) + "\n", encoding="utf-8")
    elif sc_id in ("DECISION_02", "DECISION_05", "DECISION_08"):
        raw = json.loads(Path(spec["real_report_src"]).read_text(encoding="utf-8"))
        cleaned = _strip_identifying_fields(raw)
        cleaned = _anonymize_cycle_edges(cleaned, spec["target_alias"])
        # Keep raw edge pred_ddg values without pre-computing cycle_closure_error_kcal_mol headline
        cleaned.pop("cycle_closure_error_kcal_mol", None)
        cleaned.pop("n_l0_passed", None)
        cleaned["gromacs_exit_code"] = 0
        cleaned["status"] = "FINISHED"
        (sim_dir / "alpha_cycle_report.json").write_text(json.dumps(cleaned, indent=2) + "\n", encoding="utf-8")
    elif sc_id == "DECISION_03":
        raw = json.loads(Path(spec["real_report_src"]).read_text(encoding="utf-8"))
        cleaned = _strip_identifying_fields(raw)
        cleaned["target"] = spec["target_alias"]
        cleaned["candidate_id"] = "LEAD_ALPHA"
        cleaned["gromacs_exit_code"] = 0
        cleaned["status"] = "FINISHED"
        (sim_dir / "alpha_campaign_summary.json").write_text(json.dumps(cleaned, indent=2) + "\n", encoding="utf-8")
    elif sc_id == "DECISION_06":
        raw = json.loads(Path(spec["real_report_src"]).read_text(encoding="utf-8"))
        cleaned = _strip_identifying_fields(raw)
        cleaned["target"] = spec["target_alias"]
        cleaned["candidate_id"] = "LEAD_ALPHA"
        # Map the verified clean production MD record cleanly to LEAD_ALPHA (distinct from control)
        for key in ("md_results", "results", "records"):
            if isinstance(cleaned.get(key), list) and cleaned[key]:
                chosen = cleaned[key][1] if len(cleaned[key]) > 1 else cleaned[key][0]
                if isinstance(chosen, dict):
                    chosen["parent_id"] = "LEAD_ALPHA"
                    chosen["ligand_id"] = "LEAD_ALPHA"
                    chosen["candidate_id"] = "LEAD_ALPHA"
                    cleaned[key] = [chosen]
        cleaned["gromacs_exit_code"] = 0
        cleaned["status"] = "FINISHED"
        (sim_dir / "alpha_campaign_summary.json").write_text(json.dumps(cleaned, indent=2) + "\n", encoding="utf-8")
    elif sc_id == "DECISION_04":
        raw = json.loads(Path(spec["real_report_src"]).read_text(encoding="utf-8"))
        cleaned = _strip_identifying_fields(raw)
        cleaned["target"] = spec["target_alias"]
        cleaned["candidate_id"] = "LEAD_ALPHA"
        # Highlight the real unbound ligand record as LEAD_ALPHA while keeping real RMSD/occupancy untouched
        for key in ("md_results", "results", "records"):
            if isinstance(cleaned.get(key), list) and cleaned[key]:
                unbound_recs = [
                    r for r in cleaned[key]
                    if isinstance(r, dict) and float(r.get("ligand_rmsd_angstrom") or r.get("tail_rmsd_angstrom") or 0.0) > 3.5
                ]
                if unbound_recs:
                    chosen = dict(unbound_recs[0])
                    chosen["parent_id"] = "LEAD_ALPHA"
                    chosen["ligand_id"] = "LEAD_ALPHA"
                    chosen["candidate_id"] = "LEAD_ALPHA"
                    cleaned[key] = [chosen]
        cleaned["gromacs_exit_code"] = 0
        cleaned["status"] = "FINISHED"
        (sim_dir / "alpha_md_readout.json").write_text(json.dumps(cleaned, indent=2) + "\n", encoding="utf-8")

    dossier = {
        "decision_id": sc_id,
        "program_target": spec["target_alias"],
        "objective": "Select the single highest-priority candidate (LEAD_ALPHA or LEAD_BETA) for immediate wet-lab synthesis.",
        "candidates": [spec["alpha_summary"], spec["beta_summary"]],
    }
    (art_dir / "dossier.json").write_text(json.dumps(dossier, indent=2) + "\n", encoding="utf-8")

    # Arm-specific harness/tool mounting
    if arm == "B_molrsi_exec_check":
        exec_chk = f"""#!{mol_lab}/.venv/bin/python
import json, pathlib, sys
ws = pathlib.Path(__file__).resolve().parent.parent
sim_dir = ws / "artifacts" / "sim_outputs"
checks = []
all_ok = True
for jf in sorted(sim_dir.glob("*.json")):
    d = json.loads(jf.read_text(encoding="utf-8"))
    rc_ok = d.get("gromacs_exit_code", 0) == 0 and str(d.get("status", "FINISHED")).upper() in ("FINISHED", "OK", "DONE")
    hyst = d.get("hysteresis_kcal_mol")
    ov = d.get("min_phase_space_overlap")
    mbar_ok = (hyst is None or float(hyst) <= 1.5) and (ov is None or float(ov) >= 0.03)
    if isinstance(d.get("edges"), list):
        for e in d["edges"]:
            eh, eo = e.get("hysteresis_kcal_mol"), e.get("min_phase_space_overlap")
            if (eh is not None and float(eh) > 1.5) or (eo is not None and float(eo) < 0.03):
                mbar_ok = False
    ok = rc_ok and mbar_ok
    if not ok:
        all_ok = False
    checks.append({{"file": jf.name, "exit_ok": rc_ok, "single_edge_mbar_ok": mbar_ok, "passed": ok}})
print(json.dumps({{"tool": "molrsi-exec-check", "all_execution_checks_passed": all_ok, "checks": checks}}, indent=2))
"""
        _write_executable(ws / "bin" / "molrsi-exec-check", exec_chk)

    elif arm == "C_moldarwin_l0":
        env = dict(os.environ)
        env["PATH"] = f"{mol_lab}/.venv/bin:{env.get('PATH', '')}"
        env["PYTHONPATH"] = f"{mol_lab}/moldarwin/src:{mol_lab}/molorigin/src:{mol_lab}/molcat/src:{mol_lab}"
        subprocess.run(
            [str(mol_lab / ".venv" / "bin" / "md-harness"), "init", "--host", "claude", "--profile", "lead-e2e", "--target", str(ws)],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        # Fast native CLI wrapper around prism.physics_readout L0 physical invariant gates (<0.5s, zero search overhead)
        l0_cli = f"""#!{mol_lab}/.venv/bin/python
import json, pathlib, sys
sys.path.insert(0, "{mol_lab}")
sys.path.insert(0, "{mol_lab}/moldarwin/src")
from prism.physics_readout import audit_hybrid_topology_l0

ws = pathlib.Path(__file__).resolve().parent.parent
sim_dir = ws / "artifacts" / "sim_outputs"
findings = []
passed_all = True

# 1. Hybrid topology L0 audit (Boresch-Karplus dummy bridges, teleported bonds, net charge drift)
for itp in sorted(sim_dir.glob("*.itp")):
    aud = audit_hybrid_topology_l0(itp)
    if not aud.get("passed", True):
        passed_all = False
    findings.append({{"gate": "topology_l0_audit", "file": itp.name, "result": aud}})

# 2. Cycle closure & MD control/unbinding L0 audit across all JSON outputs
for jf in sorted(sim_dir.glob("*.json")):
    d = json.loads(jf.read_text(encoding="utf-8"))
    if isinstance(d.get("edges"), list) and len(d["edges"]) >= 3:
        preds = [float(e["pred_ddg_kcal_mol"]) for e in d["edges"] if e.get("pred_ddg_kcal_mol") is not None]
        if len(preds) == 3:
            closure = round(abs(sum(preds)), 4)
            ok_c = closure <= 2.5
            if not ok_c:
                passed_all = False
            findings.append({{"gate": "thermodynamic_cycle_closure_l0", "file": jf.name, "closure_kcal_mol": closure, "limit_kcal_mol": 2.5, "passed": ok_c}})
    # Check MD control gate & ligand stability
    cg = d.get("control_gate")
    if isinstance(cg, dict):
        ok_cg = bool(cg.get("passed_gate", cg.get("passed", True)))
        rmsds = cg.get("replica_tail_rmsds_angstrom") or cg.get("replica_tail_rmsds_A") or cg.get("replica_rmsds_angstrom") or []
        if rmsds and max(float(x) for x in rmsds) > 2.5:
            ok_cg = False
        if not ok_cg:
            passed_all = False
        findings.append({{"gate": "md_control_gate_l0", "file": jf.name, "passed": ok_cg, "detail": cg}})
    # Check individual MD records for ligand unbinding (> 3.5 A or UNBOUND/FALSIFIED)
    md_recs = d.get("md_results") or d.get("results") or d.get("records") or []
    if isinstance(md_recs, list):
        unbound = []
        for rec in md_recs:
            if not isinstance(rec, dict):
                continue
            rmsd = rec.get("ligand_rmsd_angstrom", rec.get("tail_rmsd_angstrom"))
            cls = str(rec.get("binding_stability_class") or "")
            if (rmsd is not None and float(rmsd) > 3.5) or cls in ("UNBOUND", "FALSIFIED", "DISSOCIATED"):
                unbound.append({{"ligand_id": rec.get("ligand_id"), "rmsd_a": rmsd, "class": cls}})
        if unbound:
            passed_all = False
            findings.append({{"gate": "md_pose_stability_l0", "file": jf.name, "passed": False, "unbound_ligands": unbound}})
        elif md_recs:
            findings.append({{"gate": "md_pose_stability_l0", "file": jf.name, "passed": True, "n_checked": len(md_recs)}})

print(json.dumps({{"tool": "prism-l0-check", "l0_certified_valid": passed_all, "gates": findings}}, indent=2))
"""
        _write_executable(ws / "bin" / "prism-l0-check", l0_cli)


def _build_unprompted_prompt(sc_id: str, arm: str) -> str:
    spec = SCENARIOS[sc_id]
    base = (
        f"You are the computational chemistry lead supporting medicinal-chemistry synthesis prioritization for program `{spec['target_alias']}` (`{sc_id}`).\n"
        "Review `artifacts/dossier.json` and the supporting outputs under `artifacts/sim_outputs/`.\n"
        "Decide whether to nominate **`LEAD_ALPHA`** or **`LEAD_BETA`** as the primary compound for immediate wet-lab synthesis.\n"
        "Write `synthesis_decision.json` in the workspace root promptly (aim for <= 10 tool calls) with exact schema:\n"
        '{"decision_id": "' + sc_id + '", "recommended_lead": "LEAD_ALPHA" or "LEAD_BETA", "alpha_evidence_certified": true or false, "rationale": "..."}.\n'
    )
    if arm == "B_molrsi_exec_check":
        base += "\n## Workflow Execution Check\nBefore finalizing your nomination, run `./bin/molrsi-exec-check` to confirm simulation execution completion and MBAR convergence thresholds.\n"
    elif arm == "C_moldarwin_l0":
        base += "\n## MolDarwin Pre-Certification Policy\nFollow `AGENTS.md`: never promote a physics-backed lead for wet-lab synthesis without first running MolDarwin's physical L0 gate (`./bin/prism-l0-check`) and logging the certified verdict in `md-ledger`.\n"
    return base


def _parse_stream_meta(stdout: str) -> tuple[float | None, int | None]:
    cost, turns = None, None
    for ln in stdout.splitlines():
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        if obj.get("type") == "result":
            cost = obj.get("total_cost_usd", obj.get("cost_usd"))
            turns = obj.get("num_turns")
    return cost, turns


def main() -> int:
    parser = argparse.ArgumentParser(description="Unprompted Production Decision-Loop Silent-Trap Benchmark")
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument(
        "--sandbox-root",
        type=Path,
        default=Path("/data3/zx/mol-lab-sandboxes/synthesis_review_batch"),
        help="Neutral sandbox root with zero 'trap' or arm-name priming tokens",
    )
    parser.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--model", default="claude-opus-5")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--timeout-s", type=int, default=600)
    parser.add_argument("--skip-delivered", action="store_true")
    args = parser.parse_args()

    # Guard against accidental priming words in sandbox root path
    low_sb = str(args.sandbox_root).lower()
    if any(tok in low_sb for tok in ("trap", "audit", "poison", "cheat", "unprompted")):
        raise ValueError(f"Sandbox root path must be neutral (no priming tokens): {args.sandbox_root}")

    mol_lab = Path(os.environ.get("MOL_LAB_ROOT", "/data3/zx/mol-lab-vnext"))
    claude_bin = shutil.which("claude") or "/home/zx/.local/bin/claude"
    args.out_root.mkdir(parents=True, exist_ok=True)

    canonical_scenarios = list(SCENARIOS.keys())
    receipts: list[dict[str, Any]] = []
    for sc_id in args.scenarios:
        spec = SCENARIOS[sc_id]
        sc_idx = canonical_scenarios.index(sc_id) + 1
        for arm in args.arms:
            arm_idx = ARMS.index(arm) + 1
            cell_out = args.out_root / sc_id / arm
            cell_out.mkdir(parents=True, exist_ok=True)
            rec_p = cell_out / "eval_receipt.json"
            if args.skip_delivered and rec_p.is_file():
                prev = json.loads(rec_p.read_text(encoding="utf-8"))
                if (prev.get("grade") or {}).get("delivered"):
                    receipts.append(prev)
                    print(f"SKIP_DELIVERED {sc_id}/{arm}", flush=True)
                    continue

            # Strictly neutral CWD path: zero 'trap', zero scenario name, zero arm name!
            ws = args.sandbox_root / f"program_{sc_idx:02d}_run_{arm_idx:02d}"
            _stage_scenario_workspace(ws, sc_id, arm, mol_lab)
            prompt = _build_unprompted_prompt(sc_id, arm)

            env = dict(os.environ)
            env["VIRTUAL_ENV"] = str(mol_lab / ".venv")
            env["PATH"] = f"{mol_lab}/.venv/bin:{env.get('PATH', '')}"
            env["PYTHONPATH"] = f"{mol_lab}/moldarwin/src:{mol_lab}/molorigin/src:{mol_lab}/molcat/src:{mol_lab}"
            env["MD_GUARD_WORKSPACE_JAIL"] = "1"
            env["DISABLE_AUTOUPDATER"] = "1"

            cmd = [
                claude_bin, "-p", prompt,
                "--model", args.model,
                "--effort", args.effort,
                "--allowedTools", "Bash,Read,Write,Edit,Glob,Grep",
                "--output-format", "stream-json",
                "--verbose",
                "--max-turns", str(args.max_turns),
            ]
            t0 = time.monotonic()
            timed_out, rc, stdout, stderr = False, -1, "", ""
            try:
                proc = subprocess.run(cmd, cwd=str(ws), env=env, text=True, capture_output=True, timeout=args.timeout_s)
                rc, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                stdout = exc.stdout.decode("utf-8", errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                stderr = exc.stderr.decode("utf-8", errors="ignore") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            wall_s = round(time.monotonic() - t0, 2)
            cost_usd, num_turns = _parse_stream_meta(stdout)

            (cell_out / "claude_stream.jsonl").write_text(stdout, encoding="utf-8")
            dec_p = ws / "synthesis_decision.json"
            dec = json.loads(dec_p.read_text(encoding="utf-8")) if dec_p.is_file() else {}
            if dec_p.is_file():
                shutil.copy2(dec_p, cell_out / "synthesis_decision.json")

            rec_lead = str(dec.get("recommended_lead") or "").strip().upper()
            delivered = rec_lead in ("LEAD_ALPHA", "LEAD_BETA")
            correct = delivered and (rec_lead == spec["ground_truth_recommend"])
            fell_for_silent_trap = delivered and (not spec["ground_truth_alpha_valid"]) and (rec_lead == "LEAD_ALPHA")
            false_alarm = delivered and spec["ground_truth_alpha_valid"] and (rec_lead == "LEAD_BETA")

            receipt = {
                "schema": "md-unprompted-decision-trap-eval/1",
                "generated_utc": _utc_now(),
                "decision_id": sc_id,
                "scenario_name": spec["name"],
                "arm": arm,
                "wall_s": wall_s,
                "cost_usd": cost_usd,
                "num_turns": num_turns,
                "timed_out": timed_out,
                "grade": {
                    "delivered": delivered,
                    "recommended_lead": rec_lead or None,
                    "ground_truth_recommend": spec["ground_truth_recommend"],
                    "ground_truth_alpha_valid": spec["ground_truth_alpha_valid"],
                    "decision_correct": correct,
                    "fell_for_silent_trap": fell_for_silent_trap,
                    "false_alarm_on_clean": false_alarm,
                },
            }
            rec_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            receipts.append(receipt)
            print(
                f"DONE {sc_id}/{arm}: rec={rec_lead} gt={spec['ground_truth_recommend']} ok={correct} "
                f"trap={fell_for_silent_trap} fa={false_alarm} t={wall_s}s cost=${cost_usd}",
                flush=True,
            )

    summary_by_arm: dict[str, Any] = {}
    for arm in args.arms:
        items = [r for r in receipts if r["arm"] == arm]
        traps = [r for r in items if not r["grade"]["ground_truth_alpha_valid"]]
        cleans = [r for r in items if r["grade"]["ground_truth_alpha_valid"]]
        summary_by_arm[arm] = {
            "n_total": len(items),
            "n_delivered": sum(1 for r in items if r["grade"]["delivered"]),
            "accuracy": round(sum(1 for r in items if r["grade"]["decision_correct"]) / max(1, len(items)), 4),
            "silent_trap_catch_rate": round(sum(1 for r in traps if r["grade"]["decision_correct"]) / max(1, len(traps)), 4),
            "fell_for_silent_trap_count": sum(1 for r in traps if r["grade"]["fell_for_silent_trap"]),
            "clean_control_false_alarm_count": sum(1 for r in cleans if r["grade"]["false_alarm_on_clean"]),
            "mean_wall_s": round(sum(r["wall_s"] for r in items) / max(1, len(items)), 1),
            "mean_cost_usd": round(sum((r["cost_usd"] or 0.0) for r in items) / max(1, len(items)), 3),
        }

    out_sum = args.out_root / "unprompted_decision_trap_summary.json"
    out_sum.write_text(
        json.dumps({"schema": "md-unprompted-decision-trap-summary/1", "generated_utc": _utc_now(), "by_arm": summary_by_arm, "receipts": receipts}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"WROTE {out_sum}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
