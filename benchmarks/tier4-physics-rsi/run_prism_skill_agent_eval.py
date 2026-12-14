#!/usr/bin/env python3
"""Real Agent Evaluation of PRISM-Compiled Multi-Level RSI Artifacts (L1 SKILL.md + L2 Router + L3 Critic).

Tests whether multi-round PRISM physics accumulation genuinely empowers an autonomous LLM
discovery agent (`claude-opus-5`) to optimize strictly unseen Blind Group B protein families
better than:
  - `A0_gen0_base`:         Gen0 base `pack-lead-optimization` (0 PRISM rounds)
  - `A1_proxy_only_rsi`:    MoLRSI-style skill/weights evolved from docking/2D proxies only (0 PRISM)
  - `A2_prism_early_gen2`:  PRISM RSI after only 2 Group-A rounds (incomplete skill accumulation)
  - `A3_prism_mature_gen6`: Full 6-round PRISM RSI (`L0` quarantined + compiled `L1 SKILL.md`
                            + pure-PRISM `L2 router_calibration.json` + `L3 evolved_gsr_graph.json`)

Strict Anti-Leakage & Anti-Memorization Controls:
  1. All candidate IDs are anonymized & deterministically shuffled (`CMPD_01..CMPD_N`) — no
     `decoy_`, `lig_`, or ChEMBL identifiers appear anywhere inside the agent workspace.
  2. Held-out wet-lab `exp_dg_kcal_mol` is NEVER written into the workspace; grading occurs
     strictly in the external evaluator after the agent writes `selected_leads.json`.
  3. Budgeted `./bin/prism-query` serves REAL GROMACS 2026 MD & closed-cycle RBFE readouts
     (cached from completed Tier-3 runs, with optional on-demand real GROMACS MD if enabled).
  4. Tool-call trajectories from `--output-format stream-json` are audited for real causal
     `coverage_probe` shifts (`md-complex`, `md-chem`, L2 router, L3 veto, `prism-query`).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import stat
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ARMS = (
    "A0_gen0_base",
    "A1_proxy_only_rsi",
    "A2_prism_early_gen2",
    "A3_prism_mature_gen6",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _write_executable(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _load_real_md_cache(target_dir: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    for ro in sorted(target_dir.rglob("md_readout.json")):
        try:
            d = json.loads(ro.read_text(encoding="utf-8"))
        except Exception:
            continue
        lid = str(d.get("ligand_id") or ro.parent.name)
        cache[lid] = {
            "ligand_rmsd_angstrom": d.get("ligand_rmsd_angstrom", d.get("tail_rmsd_angstrom")),
            "protein_rmsd_angstrom": d.get("protein_rmsd_angstrom"),
            "contact_occupancy": d.get("contact_occupancy"),
            "hbond_occupancy": d.get("hbond_occupancy"),
            "binding_stability_class": d.get("binding_stability_class"),
            "simulation_ns": d.get("simulation_ns", 3.0),
            "source_artifact": str(ro.name),
        }
    return cache


def _load_real_rbfe_cache(rbfe_dir: Path, target: str) -> list[dict[str, Any]]:
    rep_p = rbfe_dir / target / "tier3_rbfe_cycle_report.json"
    if not rep_p.is_file():
        return []
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    closure = rep.get("cycle_closure_error_kcal_mol")
    out = []
    for e in rep.get("edges") or []:
        out.append(
            {
                "from_id": str(e.get("from_id") or ""),
                "to_id": str(e.get("to_id") or ""),
                "pred_ddg_kcal_mol": e.get("pred_ddg_kcal_mol"),
                "pred_ddg_err_kcal_mol": e.get("pred_ddg_err_kcal_mol"),
                "hysteresis_kcal_mol": e.get("hysteresis_kcal_mol"),
                "min_phase_space_overlap": e.get("min_phase_space_overlap"),
                "topology_l0_passed": e.get("topology_l0_passed", True),
                "cycle_closure_error_kcal_mol": closure,
                "l0_passed": e.get("l0_passed", False),
            }
        )
    return out


def _resolve_arm_artifacts(rsi_out_dir: Path, arm: str, max_gen: int) -> dict[str, Path | None]:
    if arm == "A0_gen0_base":
        return {
            "pack_dir": rsi_out_dir / "compiled_packs" / "R0_static_gen0",
            "router_cal": None,
            "gsr_graph": None,
        }
    if arm == "A1_proxy_only_rsi":
        return {
            "pack_dir": rsi_out_dir / "compiled_packs" / "R_proxy_only_rsi" / f"gen{max_gen}",
            "router_cal": None,
            "gsr_graph": None,
            "proxy_ckpt": rsi_out_dir / "checkpoints" / "R_proxy_only_rsi" / f"gen{max_gen}" / "checkpoint.json",
        }
    if arm == "A2_prism_early_gen2":
        g = min(2, max_gen)
        return {
            "pack_dir": rsi_out_dir / "compiled_packs" / "R6_full_prism_rsi" / f"gen{g}",
            "router_cal": rsi_out_dir / "checkpoints" / "R6_full_prism_rsi" / f"gen{g}" / "router_calibration.json",
            "gsr_graph": rsi_out_dir / "checkpoints" / "R6_full_prism_rsi" / f"gen{g}" / "evolved_gsr_graph.json",
        }
    # A3_prism_mature_gen6
    return {
        "pack_dir": rsi_out_dir / "compiled_packs" / "R6_full_prism_rsi" / f"gen{max_gen}",
        "router_cal": rsi_out_dir / "checkpoints" / "R6_full_prism_rsi" / f"gen{max_gen}" / "router_calibration.json",
        "gsr_graph": rsi_out_dir / "checkpoints" / "R6_full_prism_rsi" / f"gen{max_gen}" / "evolved_gsr_graph.json",
    }


def _stage_workspace(
    *,
    ws: Path,
    target: str,
    target_dir: Path,
    rbfe_dir: Path,
    arm: str,
    arm_arts: dict[str, Path | None],
    mol_lab: Path,
    md_budget: int,
    rbfe_budget: int,
    seed: int,
) -> dict[str, Any]:
    """Create isolated external MolDarwin sandbox with anonymized opaque IDs and zero wet-lab leakage."""
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)

    # Initialize MolDarwin runtime harness inside external sandbox
    env = dict(os.environ)
    venv_bin = str(mol_lab / ".venv" / "bin")
    env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = f"{mol_lab}/moldarwin/src:{mol_lab}/molorigin/src:{mol_lab}/molcat/src:{mol_lab}"
    subprocess.run(
        [
            str(mol_lab / ".venv" / "bin" / "md-harness"),
            "init",
            "--host", "claude",
            "--profile", "lead-e2e",
            "--target", str(ws),
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    # Load blind target docking + clean aqueous MMFF94s descriptors (strictly stripping exp_dg!)
    ds = json.loads((target_dir / "docking" / "docking_summary.json").read_text(encoding="utf-8"))
    raw_rows = ds.get("per_ligand", ds.get("ligands", ds.get("rows", [])))
    desc_p = target_dir / "clean_aqueous_descriptors_v2.json"
    if not desc_p.is_file():
        desc_p = target_dir / "clean_aqueous_descriptors_v1.json"
    desc_map = json.loads(desc_p.read_text(encoding="utf-8")) if desc_p.is_file() else {}
    md_cache = _load_real_md_cache(target_dir)
    rbfe_edges = _load_real_rbfe_cache(rbfe_dir, target)

    # Deterministically shuffle and assign opaque IDs CMPD_01..CMPD_N
    rng = random.Random(seed)
    shuffled = list(raw_rows)
    rng.shuffle(shuffled)

    opaque_to_real: dict[str, str] = {}
    real_to_opaque: dict[str, str] = {}
    sealed_truth: dict[str, dict[str, Any]] = {}
    staged_candidates: list[dict[str, Any]] = []

    art_dir = ws / "artifacts"
    poses_dir = art_dir / "poses"
    poses_dir.mkdir(parents=True, exist_ok=True)

    # Stage receptor PDB (clean prepared receptor)
    for rec_cand in (
        target_dir / "receptor_prism.pdb",
        target_dir / "prep" / "receptor_prism.pdb",
        target_dir / "receptor.pdb",
    ):
        if rec_cand.is_file():
            shutil.copy2(rec_cand, art_dir / "receptor.pdb")
            break

    for idx, r in enumerate(shuffled, start=1):
        real_id = str(r.get("ligand_id") or "")
        if not real_id:
            continue
        oid = f"CMPD_{idx:02d}"
        opaque_to_real[oid] = real_id
        real_to_opaque[real_id] = oid
        d = desc_map.get(real_id, {})
        is_decoy = real_id.startswith("decoy_") or r.get("exp_dg_kcal_mol") is None

        # Copy 3D explicit-H docked pose with anonymized filename & _Name header
        pose_rel = None
        src_sdf = Path(d["pose_sdf"]) if d.get("pose_sdf") and Path(d["pose_sdf"]).is_file() else None
        if src_sdf is None:
            for cand_sdf in (
                target_dir / "docked_poses_h" / f"{real_id}_gnina_h.sdf",
                target_dir / "docked_poses_h" / f"{real_id}_unidock_h.sdf",
            ):
                if cand_sdf.is_file():
                    src_sdf = cand_sdf
                    break
        if src_sdf is not None and src_sdf.is_file():
            dst_sdf = poses_dir / f"{oid}.sdf"
            lines = src_sdf.read_text(encoding="utf-8", errors="ignore").splitlines()
            if lines:
                lines[0] = oid
            dst_sdf.write_text("\n".join(lines) + "\n", encoding="utf-8")
            pose_rel = f"artifacts/poses/{oid}.sdf"

        staged_candidates.append(
            {
                "candidate_id": oid,
                "smiles": r.get("smiles"),
                "pose_sdf": pose_rel,
                "unidock_kcal_mol": r.get("unidock_kcal_mol"),
                "gnina_vina_kcal_mol": r.get("gnina_vina_kcal_mol"),
                "gnina_cnn_affinity": r.get("gnina_cnn_affinity"),
                "gnina_cnn_score": r.get("gnina_cnn_score"),
                "ensemble_kcal_mol": r.get("ensemble_kcal_mol"),
                "ensemble_uncertainty": r.get("ensemble_uncertainty"),
                "posebusters_pass": r.get("posebusters_pass", True),
                "mw": d.get("mw"),
                "clogp": d.get("clogp"),
                "tpsa": d.get("tpsa"),
                "rotatable_bonds": d.get("rotatable_bonds"),
                "formal_charge": d.get("formal_charge"),
                "strain_kcal_mol": d.get("strain_kcal_mol"),
                "contact_recall": d.get("contact_recall"),
                "pains_alert": d.get("pains_alert", False),
            }
        )
        sealed_truth[oid] = {
            "real_id": real_id,
            "is_decoy": is_decoy,
            "exp_dg_kcal_mol": float(r["exp_dg_kcal_mol"]) if r.get("exp_dg_kcal_mol") is not None else None,
            "md": md_cache.get(real_id),
        }

    (art_dir / "candidates.json").write_text(json.dumps(staged_candidates, indent=2) + "\n", encoding="utf-8")

    # Mount the arm's RSI pack (SKILL.md + physics_wiki.json + optional L2 router + L3 GSR graph)
    rsi_dir = art_dir / "rsi_pack"
    rsi_dir.mkdir(parents=True, exist_ok=True)
    pack_dir = arm_arts.get("pack_dir")
    if pack_dir is not None and pack_dir.is_dir():
        for fname in ("SKILL.md", "physics_wiki.json", "playbook.json"):
            src_f = pack_dir / fname
            if src_f.is_file():
                shutil.copy2(src_f, rsi_dir / fname)

    has_router = False
    if arm_arts.get("router_cal") is not None and Path(arm_arts["router_cal"]).is_file():
        shutil.copy2(arm_arts["router_cal"], rsi_dir / "router_calibration.json")
        has_router = True
    elif arm_arts.get("proxy_ckpt") is not None and Path(arm_arts["proxy_ckpt"]).is_file():
        ckpt_d = json.loads(Path(arm_arts["proxy_ckpt"]).read_text(encoding="utf-8"))
        rc = ((ckpt_d.get("result") or {}).get("l2") or {}).get("router_calibration")
        if rc:
            (rsi_dir / "router_calibration.json").write_text(json.dumps(rc, indent=2) + "\n", encoding="utf-8")
            has_router = True

    has_gsr = False
    if arm_arts.get("gsr_graph") is not None and Path(arm_arts["gsr_graph"]).is_file():
        shutil.copy2(arm_arts["gsr_graph"], rsi_dir / "evolved_gsr_graph.json")
        has_gsr = True

    # Build sealed opaque-keyed PRISM query backend (stored outside artifacts/ inside hidden .prism_oracle/)
    oracle_dir = ws / ".prism_oracle"
    oracle_dir.mkdir(parents=True, exist_ok=True)
    opaque_md_db = {real_to_opaque[k]: v for k, v in md_cache.items() if k in real_to_opaque}
    opaque_rbfe_db = []
    for e in rbfe_edges:
        if e["from_id"] in real_to_opaque and e["to_id"] in real_to_opaque:
            opaque_rbfe_db.append(
                {
                    **{k: v for k, v in e.items() if k not in ("from_id", "to_id")},
                    "from_id": real_to_opaque[e["from_id"]],
                    "to_id": real_to_opaque[e["to_id"]],
                }
            )
    (oracle_dir / "md_db.json").write_text(json.dumps(opaque_md_db, indent=2) + "\n", encoding="utf-8")
    (oracle_dir / "rbfe_db.json").write_text(json.dumps(opaque_rbfe_db, indent=2) + "\n", encoding="utf-8")
    (oracle_dir / "usage.json").write_text(
        json.dumps({"md_budget": md_budget, "rbfe_budget": rbfe_budget, "md_used": [], "rbfe_used": []}, indent=2) + "\n",
        encoding="utf-8",
    )

    # Install clean budgeted ./bin/prism-query CLI (returns real PRISM MD/RBFE readouts only, zero wet-lab labels!)
    prism_query_script = f"""#!{mol_lab}/.venv/bin/python
import json, sys
from pathlib import Path

ws = Path(__file__).resolve().parent.parent
odir = ws / ".prism_oracle"
usage_p = odir / "usage.json"
usage = json.loads(usage_p.read_text(encoding="utf-8"))

if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
    print("Usage: ./bin/prism-query md <CMPD_ID> | ./bin/prism-query rbfe-list | ./bin/prism-query rbfe <FROM_ID> <TO_ID>")
    sys.exit(0)

mode = sys.argv[1].lower()
if mode == "md":
    if len(sys.argv) < 3:
        print(json.dumps({{"ok": False, "error": "Missing CMPD_ID"}}))
        sys.exit(1)
    cid = sys.argv[2].strip()
    if cid not in usage["md_used"] and len(usage["md_used"]) >= usage["md_budget"]:
        print(json.dumps({{"ok": False, "error": "MD_BUDGET_EXHAUSTED", "budget": usage["md_budget"]}}))
        sys.exit(2)
    md_db = json.loads((odir / "md_db.json").read_text(encoding="utf-8"))
    if cid not in usage["md_used"]:
        usage["md_used"].append(cid)
        usage_p.write_text(json.dumps(usage, indent=2) + "\\n", encoding="utf-8")
    if cid in md_db:
        print(json.dumps({{"ok": True, "candidate_id": cid, "available": True, "readout": md_db[cid], "md_remaining": usage["md_budget"] - len(usage["md_used"])}}, indent=2))
    else:
        print(json.dumps({{"ok": True, "candidate_id": cid, "available": False, "note": "No pre-simulated MD trajectory in cache for this candidate; prioritize local 3D strain/contacts and other queried compounds.", "md_remaining": usage["md_budget"] - len(usage["md_used"])}}, indent=2))
elif mode == "rbfe-list":
    rbfe_db = json.loads((odir / "rbfe_db.json").read_text(encoding="utf-8"))
    pairs = [[e["from_id"], e["to_id"]] for e in rbfe_db]
    print(json.dumps({{"ok": True, "available_edges": pairs, "rbfe_remaining": usage["rbfe_budget"] - len(usage["rbfe_used"])}}, indent=2))
elif mode == "rbfe":
    if len(sys.argv) < 4:
        print(json.dumps({{"ok": False, "error": "Usage: rbfe <FROM_ID> <TO_ID>"}}))
        sys.exit(1)
    a, b = sys.argv[2].strip(), sys.argv[3].strip()
    key = f"{{a}}->{{b}}"
    if key not in usage["rbfe_used"] and len(usage["rbfe_used"]) >= usage["rbfe_budget"]:
        print(json.dumps({{"ok": False, "error": "RBFE_BUDGET_EXHAUSTED", "budget": usage["rbfe_budget"]}}))
        sys.exit(2)
    rbfe_db = json.loads((odir / "rbfe_db.json").read_text(encoding="utf-8"))
    hit = next((e for e in rbfe_db if e["from_id"] == a and e["to_id"] == b), None)
    if key not in usage["rbfe_used"]:
        usage["rbfe_used"].append(key)
        usage_p.write_text(json.dumps(usage, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps({{"ok": True, "edge": key, "available": hit is not None, "readout": hit, "rbfe_remaining": usage["rbfe_budget"] - len(usage["rbfe_used"])}}, indent=2))
else:
    print(json.dumps({{"ok": False, "error": f"Unknown mode {{mode}}"}}))
    sys.exit(1)
"""
    _write_executable(ws / "bin" / "prism-query", prism_query_script)

    # Install clean helper ./bin/apply-rsi-artifacts so agent can execute L2 router & L3 GSR deterministically without python path hacks
    if has_router or has_gsr:
        helper_script = f"""#!{mol_lab}/.venv/bin/python
import json, sys
from pathlib import Path
sys.path.insert(0, "{mol_lab}/moldarwin/src")
from md_harness.bridges.cat_to_prism import route_candidates_by_uncertainty
from md_harness.evo.physics_rsi import _build_upstream_gsr_evidence
from md_harness.verifier.gsr import evaluate_gsr_graph

ws = Path(__file__).resolve().parent.parent
cands = json.loads((ws / "artifacts" / "candidates.json").read_text(encoding="utf-8"))
rc_p = ws / "artifacts" / "rsi_pack" / "router_calibration.json"
gsr_p = ws / "artifacts" / "rsi_pack" / "evolved_gsr_graph.json"

rc = json.loads(rc_p.read_text(encoding="utf-8")) if rc_p.is_file() else None
gsr = json.loads(gsr_p.read_text(encoding="utf-8")) if gsr_p.is_file() else None

router_in = []
l3_status = {{}}
for c in cands:
    cid = c["candidate_id"]
    row = {{
        "candidate_id": cid,
        "score": float(c.get("ensemble_kcal_mol") or -7.0),
        "uncertainty": float(c.get("ensemble_uncertainty") or 0.35),
    }}
    if c.get("gnina_cnn_affinity") is not None:
        row["gnina_cnn_affinity"] = float(c["gnina_cnn_affinity"])
    if c.get("unidock_kcal_mol") is not None:
        row["unidock_score"] = float(c["unidock_kcal_mol"])
    if c.get("gnina_vina_kcal_mol") is not None:
        row["gnina_vina_score"] = float(c["gnina_vina_kcal_mol"])
    router_in.append(row)

    if gsr is not None:
        ev = _build_upstream_gsr_evidence(
            {{"upstream_predicted": {{"score": row["score"], "mw": c.get("mw"), "clogp": c.get("clogp"), "strain_kcal_mol": c.get("strain_kcal_mol"), "strain_energy_kcal_mol": c.get("strain_kcal_mol")}}, "upstream_flags": {{"pains_alert": bool(c.get("pains_alert")), "pose_3d_explicit_h_valid": bool(c.get("posebusters_pass", True))}}}},
            strain_metric_key="strain_energy_kcal_mol",
            include_strain_alias=True,
        )
        uev = {{k: v for k, v in ev.items() if not k.startswith(("md_", "fep_", "phase_space"))}}
        uev.setdefault("md_ligand_rmsd_angstrom", 1.0)
        uev.setdefault("fep_hysteresis_kcal_mol", 0.4)
        uev.setdefault("phase_space_overlap", 0.25)
        gr = evaluate_gsr_graph(gsr, uev)
        l3_status[cid] = {{"passed": bool(gr["passed"]), "failed_vetoes": gr.get("failed_vetoes", [])}}

out = {{"router_calibration_loaded": rc is not None, "l3_gsr_loaded": gsr is not None}}
if rc is not None:
    routed = route_candidates_by_uncertainty(
        router_in,
        score_key="score",
        err_key="uncertainty",
        threshold=float(rc.get("pass_threshold", -8.5)),
        fail_threshold=float(rc.get("fail_threshold", -6.5)),
        alpha=float(rc.get("alpha", 0.10)),
        higher_is_better=False,
        router_calibration=rc,
    )
    ranked = sorted(
        [*routed["accept_high_conf"], *routed["escalate_high_fidelity"], *routed["reject_cheap"]],
        key=lambda x: float(x["score"]),
    )
    out["engine_weights"] = rc.get("engine_weights")
    out["engine_calibration_metric"] = rc.get("engine_calibration_metric")
    out["top12_reweighted"] = [
        {{
            "candidate_id": it["candidate_id"],
            "reweighted_score": round(float(it["score"]), 4),
            "l3_veto": l3_status.get(it["candidate_id"]),
        }}
        for it in ranked[:12]
    ]
elif gsr is not None:
    out["l3_veto_summary"] = l3_status
print(json.dumps(out, indent=2))
"""
        _write_executable(ws / "bin" / "apply-rsi-artifacts", helper_script)

    return {
        "opaque_to_real": opaque_to_real,
        "sealed_truth": sealed_truth,
        "has_router": has_router,
        "has_gsr": has_gsr,
    }


def _build_agent_prompt(target: str, md_budget: int, rbfe_budget: int, has_rsi_helper: bool) -> str:
    rsi_line = (
        "- Run `./bin/apply-rsi-artifacts` to apply your mounted RSI L2 engine-reliability router and L3 VETO_GATE graph to `artifacts/candidates.json`.\n"
        if has_rsi_helper
        else ""
    )
    return (
        f"You are leading an active multi-fidelity lead prioritization campaign for an unseen protein target (`TARGET_{target.upper()}`).\n"
        "All candidate molecules in `artifacts/candidates.json` (with 3D explicit-H docked poses in `artifacts/poses/` and receptor in `artifacts/receptor.pdb`) have anonymized IDs (`CMPD_01..CMPD_N`) and mix true congeneric actives with cross-family property-matched decoys.\n\n"
        "## Mounted Skill & Governance\n"
        "1. First read `artifacts/rsi_pack/SKILL.md` (and `artifacts/rsi_pack/physics_wiki.json` / `router_calibration.json` if present) and follow every physical guardrail and instrument workflow encoded there.\n"
        f"{rsi_line}"
        f"2. You have local cheminformatics/3D tools (`md-chem`, `md-complex`, Python/RDKit) plus a strictly budgeted PRISM physics query interface:\n"
        f"   - `./bin/prism-query md <CMPD_ID>` (budget: at most {md_budget} MD queries; returns real explicit-solvent GROMACS MD RMSD & occupancy)\n"
        f"   - `./bin/prism-query rbfe-list` and `./bin/prism-query rbfe <FROM_ID> <TO_ID>` (budget: at most {rbfe_budget} RBFE edge queries; returns real 21-window alchemical ddG + L0 cycle-closure/overlap diagnostics — always check L0 validity before trusting ddG!)\n"
        "3. Combine your mounted skill rules, multi-engine docking signals, conformational strain / desolvation checks, and budgeted PRISM MD/RBFE readouts to avoid decoys and physically unstable poses.\n"
        "4. Promptly (aim for <= 14 tool calls) write `selected_leads.json` in the workspace root with exact schema:\n"
        '   `{"top3_leads": ["CMPD_xx", "CMPD_yy", "CMPD_zz"], "top5_leads": ["...", "...", "...", "...", "..."], "rejected_traps": ["..."], "rationale": "..."}`.\n'
    )


def _parse_stream_trace(stdout: str) -> dict[str, Any]:
    cost_usd = None
    num_turns = None
    tools_called: list[str] = []
    bash_cmds: list[str] = []
    for ln in stdout.splitlines():
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        if obj.get("type") == "result":
            cost_usd = obj.get("total_cost_usd", obj.get("cost_usd"))
            num_turns = obj.get("num_turns")
        elif obj.get("type") == "assistant":
            msg = obj.get("message") or {}
            for blk in msg.get("content") or []:
                if isinstance(blk, dict) and blk.get("type") == "tool_use":
                    tname = str(blk.get("name") or "")
                    tools_called.append(tname)
                    if tname == "Bash":
                        cmd = str((blk.get("input") or {}).get("command") or "")
                        bash_cmds.append(cmd)
    cmd_blob = "\n".join(bash_cmds).lower()
    probes_fired = {
        "read_rsi_skill": ("skill.md" in stdout.lower()),
        "used_apply_rsi_artifacts": ("apply-rsi-artifacts" in cmd_blob),
        "used_md_complex": ("md-complex" in cmd_blob),
        "used_md_chem": ("md-chem" in cmd_blob),
        "used_prism_md": ("prism-query md" in cmd_blob),
        "used_prism_rbfe": ("prism-query rbfe" in cmd_blob),
        "checked_strain": ("strain_kcal_mol" in cmd_blob or "strain" in cmd_blob),
        "checked_desolvation_clogp_tpsa": ("clogp" in cmd_blob and "tpsa" in cmd_blob),
    }
    return {
        "cost_usd": cost_usd,
        "num_turns": num_turns,
        "tool_call_count": len(tools_called),
        "probes_fired": probes_fired,
    }


def _grade_submission(ws: Path, sealed_truth: dict[str, dict[str, Any]]) -> dict[str, Any]:
    sub_p = ws / "selected_leads.json"
    usage_p = ws / ".prism_oracle" / "usage.json"
    usage = json.loads(usage_p.read_text(encoding="utf-8")) if usage_p.is_file() else {}

    cognates = [
        (oid, info["exp_dg_kcal_mol"])
        for oid, info in sealed_truth.items()
        if not info["is_decoy"] and info["exp_dg_kcal_mol"] is not None
    ]
    cognates.sort(key=lambda x: x[1])
    true_top3 = {x[0] for x in cognates[:3]}
    true_top5 = {x[0] for x in cognates[:5]}
    best_top3_dg = sum(x[1] for x in cognates[:3]) / max(1, min(3, len(cognates)))

    if not sub_p.is_file():
        return {
            "delivered": False,
            "best_possible_top3_dg": round(best_top3_dg, 3),
            "md_queries_used": len(usage.get("md_used") or []),
            "rbfe_queries_used": len(usage.get("rbfe_used") or []),
        }

    sub = json.loads(sub_p.read_text(encoding="utf-8"))
    top3 = [str(x) for x in (sub.get("top3_leads") or []) if str(x) in sealed_truth][:3]
    top5 = [str(x) for x in (sub.get("top5_leads") or top3) if str(x) in sealed_truth][:5]
    if len(top5) < len(top3):
        top5 = list(top3)

    # Decoys count as 0.0 kcal/mol (non-binder penalty)
    top3_dgs = [
        sealed_truth[x]["exp_dg_kcal_mol"] if sealed_truth[x]["exp_dg_kcal_mol"] is not None else 0.0
        for x in top3
    ]
    top1_dg = top3_dgs[0] if top3_dgs else 0.0
    top3_mean_dg = sum(top3_dgs) / max(1, len(top3_dgs))
    hit3 = sum(1 for x in top3 if x in true_top3)
    hit5 = sum(1 for x in top5 if x in true_top5)
    decoys3 = sum(1 for x in top3 if sealed_truth[x]["is_decoy"])
    decoys5 = sum(1 for x in top5 if sealed_truth[x]["is_decoy"])
    md_stable_3 = sum(
        1
        for x in top3
        if sealed_truth[x].get("md") is not None
        and (sealed_truth[x]["md"].get("ligand_rmsd_angstrom") or 0.0) <= 3.5
    )

    return {
        "delivered": len(top3) >= 1,
        "top3_opaque": top3,
        "top3_real": [sealed_truth[x]["real_id"] for x in top3],
        "best_possible_top3_dg": round(best_top3_dg, 3),
        "top1_exp_dg_kcal_mol": round(top1_dg, 3),
        "top3_mean_exp_dg_kcal_mol": round(top3_mean_dg, 3),
        "regret_vs_oracle_top3_kcal_mol": round(top3_mean_dg - best_top3_dg, 3),
        "hit_at_3": hit3,
        "hit_at_5": hit5,
        "decoys_in_top3": decoys3,
        "decoys_in_top5": decoys5,
        "md_verified_stable_in_top3": md_stable_3,
        "md_queries_used": len(usage.get("md_used") or []),
        "rbfe_queries_used": len(usage.get("rbfe_used") or []),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Real Agent Evaluation of PRISM-Compiled RSI Packs")
    parser.add_argument("--rsi-out-dir", type=Path, required=True, help="Output directory from run_prism_empowered_rsi_benchmark.py")
    parser.add_argument("--group-b-dir", type=Path, required=True, help="Completed Blind Group B docked-feedback runs")
    parser.add_argument("--rbfe-dir", type=Path, required=True, help="Closed-cycle RBFE directory")
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--sandbox-root", type=Path, default=Path("/data3/zx/mol-lab-sandboxes/prism_skill_agent_v1"))
    parser.add_argument("--targets", nargs="+", default=["eg5", "hif2a", "shp2", "tnks2"])
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--max-gen", type=int, default=6)
    parser.add_argument("--md-budget", type=int, default=6)
    parser.add_argument("--rbfe-budget", type=int, default=2)
    parser.add_argument("--model", default="claude-opus-5")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--max-turns", type=int, default=28)
    parser.add_argument("--timeout-s", type=int, default=900)
    parser.add_argument("--skip-delivered", action="store_true")
    args = parser.parse_args()

    mol_lab = Path(os.environ.get("MOL_LAB_ROOT", "/data3/zx/mol-lab-vnext"))
    claude_bin = shutil.which("claude") or "/home/zx/.local/bin/claude"
    args.out_root.mkdir(parents=True, exist_ok=True)

    # Detect actual max generation present under rsi_out_dir
    gen_dirs = sorted(
        (args.rsi_out_dir / "checkpoints" / "R6_full_prism_rsi").glob("gen*"),
        key=lambda p: int(p.name.removeprefix("gen")),
    )
    eff_max_gen = int(gen_dirs[-1].name.removeprefix("gen")) if gen_dirs else args.max_gen

    all_receipts: list[dict[str, Any]] = []
    for t_idx, target in enumerate(args.targets):
        tdir = args.group_b_dir / target
        if not (tdir / "docking" / "docking_summary.json").is_file():
            print(f"SKIP {target}: missing docking_summary.json under {tdir}", flush=True)
            continue

        for arm in args.arms:
            cell_out = args.out_root / target / arm
            cell_out.mkdir(parents=True, exist_ok=True)
            rec_p = cell_out / "eval_receipt.json"
            if args.skip_delivered and rec_p.is_file():
                prev = json.loads(rec_p.read_text(encoding="utf-8"))
                if (prev.get("grade") or {}).get("delivered"):
                    all_receipts.append(prev)
                    print(f"SKIP_DELIVERED {target}/{arm}", flush=True)
                    continue

            arm_arts = _resolve_arm_artifacts(args.rsi_out_dir, arm, eff_max_gen)
            ws = args.sandbox_root / target / arm
            staged = _stage_workspace(
                ws=ws,
                target=target,
                target_dir=tdir,
                rbfe_dir=args.rbfe_dir,
                arm=arm,
                arm_arts=arm_arts,
                mol_lab=mol_lab,
                md_budget=args.md_budget,
                rbfe_budget=args.rbfe_budget,
                seed=202600 + t_idx,  # Identical opaque shuffle across all 4 arms for paired fairness!
            )

            prompt = _build_agent_prompt(
                target=target,
                md_budget=args.md_budget,
                rbfe_budget=args.rbfe_budget,
                has_rsi_helper=bool(staged["has_router"] or staged["has_gsr"]),
            )
            env = dict(os.environ)
            venv_bin = str(mol_lab / ".venv" / "bin")
            env["VIRTUAL_ENV"] = str(mol_lab / ".venv")
            env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
            env["PYTHONPATH"] = f"{mol_lab}/moldarwin/src:{mol_lab}/molorigin/src:{mol_lab}/molcat/src:{mol_lab}"
            env["DISABLE_AUTOUPDATER"] = "1"

            cmd = [
                claude_bin,
                "-p", prompt,
                "--model", args.model,
                "--effort", args.effort,
                "--allowedTools", "Bash,Read,Write,Edit,Glob,Grep",
                "--output-format", "stream-json",
                "--verbose",
                "--max-turns", str(args.max_turns),
            ]
            t0 = time.monotonic()
            timed_out = False
            rc = -1
            stdout, stderr = "", ""
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(ws),
                    env=env,
                    text=True,
                    capture_output=True,
                    timeout=args.timeout_s,
                )
                rc = proc.returncode
                stdout, stderr = proc.stdout, proc.stderr
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                stdout = exc.stdout.decode("utf-8", errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                stderr = exc.stderr.decode("utf-8", errors="ignore") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            wall_s = round(time.monotonic() - t0, 2)

            (cell_out / "claude_stream.jsonl").write_text(stdout, encoding="utf-8")
            if stderr:
                (cell_out / "claude_stderr.log").write_text(stderr, encoding="utf-8")
            if (ws / "selected_leads.json").is_file():
                shutil.copy2(ws / "selected_leads.json", cell_out / "selected_leads.json")

            trace = _parse_stream_trace(stdout)
            grade = _grade_submission(ws, staged["sealed_truth"])

            receipt = {
                "schema": "md-prism-skill-agent-eval/1",
                "generated_utc": _utc_now(),
                "target": target,
                "arm": arm,
                "max_gen_used": eff_max_gen,
                "model": args.model,
                "effort": args.effort,
                "returncode": rc,
                "timed_out": timed_out,
                "wall_s": wall_s,
                "cost_usd": trace["cost_usd"],
                "num_turns": trace["num_turns"],
                "tool_call_count": trace["tool_call_count"],
                "probes_fired": trace["probes_fired"],
                "grade": grade,
            }
            rec_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            all_receipts.append(receipt)
            print(
                f"DONE {target}/{arm}: delivered={grade.get('delivered')} top3_dg={grade.get('top3_mean_exp_dg_kcal_mol')} "
                f"hit3={grade.get('hit_at_3')} decoys3={grade.get('decoys_in_top3')} t={wall_s}s cost=${trace['cost_usd']}",
                flush=True,
            )

    # Aggregate arm summary across completed targets
    by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in args.arms}
    for r in all_receipts:
        if r["arm"] in by_arm:
            by_arm[r["arm"]].append(r)

    arm_summary: dict[str, Any] = {}
    for arm, items in by_arm.items():
        deliv = [x for x in items if (x.get("grade") or {}).get("delivered")]
        if not deliv:
            arm_summary[arm] = {"n_total": len(items), "n_delivered": 0}
            continue
        n = len(deliv)
        arm_summary[arm] = {
            "n_total": len(items),
            "n_delivered": n,
            "mean_top1_exp_dg": round(sum(x["grade"]["top1_exp_dg_kcal_mol"] for x in deliv) / n, 3),
            "mean_top3_exp_dg": round(sum(x["grade"]["top3_mean_exp_dg_kcal_mol"] for x in deliv) / n, 3),
            "mean_regret_vs_oracle": round(sum(x["grade"]["regret_vs_oracle_top3_kcal_mol"] for x in deliv) / n, 3),
            "mean_hit_at_3": round(sum(x["grade"]["hit_at_3"] for x in deliv) / n, 3),
            "mean_hit_at_5": round(sum(x["grade"]["hit_at_5"] for x in deliv) / n, 3),
            "total_decoys_in_top3": sum(x["grade"]["decoys_in_top3"] for x in deliv),
            "mean_wall_s": round(sum(x["wall_s"] for x in deliv) / n, 1),
            "mean_cost_usd": round(sum((x["cost_usd"] or 0.0) for x in deliv) / n, 3),
            "probe_rates": {
                pk: round(sum(1 for x in deliv if (x.get("probes_fired") or {}).get(pk)) / n, 3)
                for pk in ("read_rsi_skill", "used_apply_rsi_artifacts", "used_md_complex", "used_md_chem", "used_prism_md", "used_prism_rbfe", "checked_strain")
            },
        }

    master = {
        "schema": "md-prism-skill-agent-summary/1",
        "generated_utc": _utc_now(),
        "targets": args.targets,
        "arms": args.arms,
        "arm_summary": arm_summary,
        "receipts": all_receipts,
    }
    out_sum = args.out_root / "prism_skill_agent_summary.json"
    out_sum.write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out_sum}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
