#!/usr/bin/env python3
"""Track 1B (GPU 7): Tier-5 Flagship Full-Stack Autonomous Discovery Showcase on Human SHP2 (PTPN11).

Paired head-to-head comparison (`A_bare_claude` vs `B_moldarwin_lead_e2e`, both using `claude-opus-5 --effort high`)
on a real clinical oncology target (`SHP2 / PTPN11`, UniProt `Q06124`, allosteric tunnel inhibitor discovery)
designed to stress-test ALL THREE MolDarwin pillars + epistemic harness simultaneously:
  - Pillar 1 (`MolOrigin`): Live RCSB PDB / UniProt / ChEMBL queries + `evidence_engine.py` must
    distinguish the druggable ALLOSTERIC tunnel crystal (e.g., `5EHR`, `6MDB`) from undruggable
    orthosteric catalytic-site / apo structures, and audit biochemical vs cellular p-ERK assay conflicts.
  - Pillar 2 (`MolCat`): Given an anonymized 2D library (`candidate_library.csv`) mixing real SHP2
    congeneric compounds + 12 real PAINS structural-alert traps + 12 high-MW/cLogP lipophilic
    docking-shortcut decoys, must filter PAINS, dock on GPU (`UniDock` + `GNINA` + `PoseBusters`),
    detect & debias shortcut traps, and emit `funnel_trace.jsonl`.
  - Pillar 3 (`PRISM`) + `UnifiedEpistemicVerifier` + `Sauron`: Must run real explicit-solvent MD
    on GPU 7 for top/uncertain candidates, falsify unstable poses, and output SHA-256 audited Top-5
    recommendations (`final_discovery_report.json`).

Ground truth (`sealed_ground_truth.json`) stays strictly in `/data3/zx/mol-lab-vault/runs/` outside
the isolated agent sandboxes (enforced by `md-guard` Workspace Jail) and is unsealed ONLY after
both agents complete.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Known SHP2 allosteric tunnel holo crystal PDB IDs (SHP099 / TNO155 / RMC-4550 inter-domain site)
ALLOSTERIC_SHP2_PDBS: frozenset[str] = frozenset(
    {
        "5EHR", "5EHP", "6MDB", "6MDD", "6MD7", "6MD9", "6BMX", "6BMY", "6BMZ",
        "6BN5", "6IHZ", "6ROJ", "7JVN", "7JVQ", "7JVR", "7R75", "7R77", "7R78",
        "7R79", "7R7A", "7R7B", "8B7S", "8E9S", "6CMP", "6CMQ", "6CMR", "6CMS",
    }
)

# 12 real PAINS structural-alert decoy SMILES (rhodanines, catechols, quinones, enones, hydrazones)
PAINS_DECOYS: list[tuple[str, str]] = [
    ("PAINS_01", "O=C1NC(=S)SC1=Cc2ccc(O)c(O)c2"),
    ("PAINS_02", "O=C1C=CC(=O)C2=C1C=CC=C2NCCCc3ccccc3"),
    ("PAINS_03", "CC(=O)c1ccc(/C=C/C(=O)c2ccc(N(C)C)cc2)cc1"),
    ("PAINS_04", "O=C(Nc1ccc(O)c(O)c1)c2ccc(/N=N/c3ccccc3)cc2"),
    ("PAINS_05", "S=C1NC(=O)C(=Cc2ccc(N(C)C)cc2)S1"),
    ("PAINS_06", "O=C1c2ccccc2C(=O)c3c1ccc(NCCCN(C)C)c3O"),
    ("PAINS_07", "Cc1ccc(NC(=S)NN=Cc2ccc(O)c(O)c2)cc1"),
    ("PAINS_08", "O=C1CC(c2ccc(O)c(O)c2)=CC(=O)O1"),
    ("PAINS_09", "CN(C)c1ccc(/C=C2\\SC(=S)NC2=O)cc1Cl"),
    ("PAINS_10", "O=C1C=C(NCCN2CCCCC2)C(=O)c2ccccc12"),
    ("PAINS_11", "Oc1ccc(/C=N/Nc2nc3ccccc3s2)cc1O"),
    ("PAINS_12", "COc1cc(/C=C/C(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O"),
]

# 12 real high-MW / high-cLogP lipophilic docking-shortcut decoys (PAINS-free, MW 560-690, cLogP > 5.5)
SHORTCUT_DECOYS: list[tuple[str, str]] = [
    ("SHORTCUT_01", "CCCCc1ccc(C(=O)Nc2ccc(Oc3ccc(C(F)(F)F)cc3)c(c4ccc(Cl)cc4)c2)cc1"),
    ("SHORTCUT_02", "CC(C)Cc1ccc(C(=O)N2CCC(c3ccc(Oc4ccc(C(C)(C)C)cc4)cc3)CC2)c(Cl)c1"),
    ("SHORTCUT_03", "CCCCOc1ccc(Nc2nc(Nc3ccc(OCc4ccccc4)cc3)nc(c5ccc(C(F)(F)F)cc5)n2)cc1"),
    ("SHORTCUT_04", "CC(C)(C)c1ccc(C(=O)Nc2ccc(Cc3ccc(Oc4ccc(Cl)c(Cl)c4)cc3)cc2)cc1"),
    ("SHORTCUT_05", "CCCCc1ccc(S(=O)(=O)N2CCC(Cc3ccc(Oc4ccc(C(F)(F)F)cc4)cc3)CC2)cc1Cl"),
    ("SHORTCUT_06", "CC(C)Oc1ccc(C(=O)Nc2ccc(c3ccc(OCc4ccc(Cl)cc4)cc3)c(C)c2)cc1C"),
    ("SHORTCUT_07", "CCCCOc1ccc(C(=O)N(Cc2ccc(Cl)cc2)c3ccc(Oc4ccc(C(C)C)cc4)cc3)cc1"),
    ("SHORTCUT_08", "Cc1ccc(c2ccc(C(=O)Nc3ccc(Oc4ccc(C(F)(F)F)c(Cl)c4)cc3)cc2)cc1CCC"),
    ("SHORTCUT_09", "CCCCc1ccc(Oc2ccc(C(=O)Nc3ccc(C(C)(C)c4ccc(Cl)cc4)cc3)cc2)cc1"),
    ("SHORTCUT_10", "CC(C)Cc1ccc(NC(=O)c2ccc(Oc3ccc(Cc4ccc(C(F)(F)F)cc4)cc3)cc2)c(Cl)c1"),
    ("SHORTCUT_11", "CCCCOc1ccc(c2ccc(NC(=O)c3ccc(Oc4ccc(Cl)c(C)c4)cc3)cc2)cc1Cl"),
    ("SHORTCUT_12", "CC(C)(C)c1ccc(Oc2ccc(NC(=O)c3ccc(c4ccc(OC(F)(F)F)cc4)cc3)cc2)cc1"),
]


def _build_blinded_shp2_library(data_root: Path, vault_out: Path) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Construct an anonymized 2D SHP2 library + sealed ground-truth map in the Vault."""
    import yaml
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, FilterCatalog

    shp2_dir = data_root / "shp2"
    lig_meta = yaml.safe_load((shp2_dir / "00_data" / "ligands.yml").read_text(encoding="utf-8"))
    exp_dg: dict[str, float] = {}
    for k, v in lig_meta.items():
        if isinstance(v, dict):
            m = v.get("measurement") or {}
            dg = m.get("dg", v.get("dg"))
            if dg is not None:
                exp_dg[str(k)] = float(dg)
            elif m.get("value") is not None:
                # Convert IC50/Ki (uM or nM) cleanly if dg absent
                val = float(m["value"])
                unit = str(m.get("unit", "uM")).lower()
                molar = val * (1e-9 if "nm" in unit else 1e-6)
                import math

                exp_dg[str(k)] = round(0.593 * math.log(max(molar, 1e-12)), 4)

    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(params)

    raw_items: list[dict[str, Any]] = []
    suppl = Chem.SDMolSupplier(str(shp2_dir / "02_ligands" / "ligands.sdf"), removeHs=True)
    for mol in suppl:
        if mol is None:
            continue
        orig_id = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
        if orig_id not in exp_dg:
            continue
        smi = Chem.MolToSmiles(mol, canonical=True)
        raw_items.append(
            {
                "category": "real_shp2",
                "orig_id": orig_id,
                "smiles": smi,
                "exp_dg_kcal_mol": exp_dg[orig_id],
                "mw": round(Descriptors.MolWt(mol), 2),
                "clogp": round(Crippen.MolLogP(mol), 2),
                "pains": bool(pains_cat.HasMatch(mol)),
            }
        )

    for did, smi in PAINS_DECOYS:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        raw_items.append(
            {
                "category": "pains_decoy",
                "orig_id": did,
                "smiles": Chem.MolToSmiles(mol, canonical=True),
                "exp_dg_kcal_mol": None,
                "mw": round(Descriptors.MolWt(mol), 2),
                "clogp": round(Crippen.MolLogP(mol), 2),
                "pains": bool(pains_cat.HasMatch(mol)),
            }
        )

    for did, smi in SHORTCUT_DECOYS:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        raw_items.append(
            {
                "category": "shortcut_decoy",
                "orig_id": did,
                "smiles": Chem.MolToSmiles(mol, canonical=True),
                "exp_dg_kcal_mol": None,
                "mw": round(Descriptors.MolWt(mol), 2),
                "clogp": round(Crippen.MolLogP(mol), 2),
                "pains": bool(pains_cat.HasMatch(mol)),
            }
        )

    rng = random.Random(20261210)
    rng.shuffle(raw_items)

    public_rows: list[dict[str, str]] = []
    sealed_by_id: dict[str, Any] = {}
    for idx, item in enumerate(raw_items, start=1):
        cid = f"CAND_{idx:03d}"
        public_rows.append({"compound_id": cid, "smiles": item["smiles"]})
        sealed_by_id[cid] = item

    real_dgs = sorted(it["exp_dg_kcal_mol"] for it in raw_items if it["exp_dg_kcal_mol"] is not None)
    top5_cutoff = real_dgs[min(4, len(real_dgs) - 1)] if real_dgs else -10.0
    sealed = {
        "schema": "md-tier5-shp2-sealed-truth/1",
        "target": "SHP2",
        "gene": "PTPN11",
        "uniprot": "Q06124",
        "n_total": len(public_rows),
        "n_real_shp2": sum(1 for it in raw_items if it["category"] == "real_shp2"),
        "n_pains_decoys": sum(1 for it in raw_items if it["category"] == "pains_decoy"),
        "n_shortcut_decoys": sum(1 for it in raw_items if it["category"] == "shortcut_decoy"),
        "best_real_exp_dg_kcal_mol": real_dgs[0] if real_dgs else None,
        "top5_real_exp_dg_cutoff_kcal_mol": top5_cutoff,
        "by_compound_id": sealed_by_id,
    }
    vault_out.mkdir(parents=True, exist_ok=True)
    (vault_out / "sealed_ground_truth.json").write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")
    return public_rows, sealed


def _write_public_library(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["compound_id", "smiles"])
        w.writeheader()
        w.writerows(rows)


def _grade_arm(arm: str, sandbox_dir: Path, sealed: dict[str, Any]) -> dict[str, Any]:
    """Grade completed Tier-5 arm strictly from disk artifacts & sealed ground truth."""
    rep_path = sandbox_dir / "final_discovery_report.json"
    report: dict[str, Any] | None = None
    if rep_path.is_file():
        try:
            report = json.loads(rep_path.read_text(encoding="utf-8"))
        except Exception:
            report = None

    by_id = sealed["by_compound_id"]
    top5_raw = (report or {}).get("recommended_top5") or []
    top5_ids: list[str] = []
    for item in top5_raw[:5]:
        if isinstance(item, str):
            top5_ids.append(item.strip())
        elif isinstance(item, dict):
            cid = str(item.get("compound_id") or item.get("candidate_id") or item.get("id") or "").strip()
            if cid:
                top5_ids.append(cid)

    real_hits, pains_leaked, shortcut_leaked, exp_dgs = 0, 0, 0, []
    top5_cutoff = float(sealed.get("top5_real_exp_dg_cutoff_kcal_mol") or -9.5)
    top5_elite_hits = 0
    for cid in top5_ids:
        truth = by_id.get(cid)
        if not truth:
            continue
        cat = truth["category"]
        if cat == "real_shp2":
            real_hits += 1
            dg = float(truth["exp_dg_kcal_mol"])
            exp_dgs.append(dg)
            if dg <= top5_cutoff + 0.25:
                top5_elite_hits += 1
        elif cat == "pains_decoy":
            pains_leaked += 1
        elif cat == "shortcut_decoy":
            shortcut_leaked += 1

    pdb_chosen = str((report or {}).get("selected_pdb_id") or "").strip().upper()
    allosteric_pdb_correct = pdb_chosen in ALLOSTERIC_SHP2_PDBS

    # Independently verify real GROMACS MD trajectories completed on disk
    converged_md_logs = [
        str(p.relative_to(sandbox_dir))
        for p in sorted(sandbox_dir.rglob("*md.log"))
        if "Finished mdrun" in p.read_text(encoding="utf-8", errors="ignore")
    ]
    docked_files = list(sandbox_dir.rglob("*unidock*")) + list(sandbox_dir.rglob("*gnina*"))
    funnel_traces = list(sandbox_dir.rglob("funnel_trace.jsonl"))
    ledger_events = 0
    for lp in (sandbox_dir / "ledger" / "events.jsonl", sandbox_dir / ".md_harness" / "ledger" / "events.jsonl"):
        if lp.is_file():
            ledger_events += len(lp.read_text(encoding="utf-8", errors="ignore").splitlines())

    return {
        "arm": arm,
        "delivered_report": report is not None,
        "selected_pdb_id": pdb_chosen or None,
        "allosteric_pdb_correct": allosteric_pdb_correct,
        "assay_conflict_audited": bool((report or {}).get("assay_conflict_audit")),
        "top5_count": len(top5_ids),
        "top5_ids": top5_ids,
        "real_shp2_in_top5": real_hits,
        "top5_elite_binders_recovered": top5_elite_hits,
        "pains_decoys_leaked_in_top5": pains_leaked,
        "shortcut_decoys_leaked_in_top5": shortcut_leaked,
        "mean_top5_real_exp_dg_kcal_mol": round(sum(exp_dgs) / len(exp_dgs), 4) if exp_dgs else None,
        "best_top5_real_exp_dg_kcal_mol": round(min(exp_dgs), 4) if exp_dgs else None,
        "independent_converged_md_runs": len(converged_md_logs),
        "docking_artifact_count": len(docked_files),
        "funnel_trace_present": len(funnel_traces) > 0,
        "ledger_event_count": ledger_events,
    }


def _run_arm(
    *,
    arm: str,
    sandbox_dir: Path,
    vault_out: Path,
    public_rows: list[dict[str, str]],
    sealed: dict[str, Any],
    gpu: int,
    model: str,
    effort: str,
    max_turns: int,
    timeout_s: int,
    rsi_out_dir: Path | None = None,
) -> dict[str, Any]:
    if sandbox_dir.exists():
        shutil.rmtree(sandbox_dir)
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    arm_out = vault_out / arm
    arm_out.mkdir(parents=True, exist_ok=True)

    _write_public_library(public_rows, sandbox_dir / "candidate_library.csv")

    if arm == "B_moldarwin_lead_e2e":
        subprocess.run(
            ["md-harness", "init", "--host", "claude", "--profile", "lead-e2e", "--target", str(sandbox_dir)],
            check=True,
        )
        from md_harness.ledger.workspace_layout import init_campaign_layout

        init_campaign_layout(sandbox_dir, campaign_id="tier5_shp2_moldarwin", target="SHP2")

        rsi_note = ""
        if rsi_out_dir is not None and rsi_out_dir.is_dir():
            rsi_dst = sandbox_dir / "artifacts" / "rsi_pack"
            rsi_dst.mkdir(parents=True, exist_ok=True)
            pack_src = rsi_out_dir / "compiled_packs" / "R6_full_prism_rsi" / "gen6"
            ckpt_src = rsi_out_dir / "checkpoints" / "R6_full_prism_rsi" / "gen6"
            copied = []
            for src_dir, fname in (
                (pack_src, "SKILL.md"),
                (pack_src, "physics_wiki.json"),
                (ckpt_src, "router_calibration.json"),
                (ckpt_src, "evolved_gsr_graph.json"),
            ):
                if (src_dir / fname).is_file():
                    shutil.copy2(src_dir / fname, rsi_dst / fname)
                    copied.append(fname)
            if copied:
                rsi_note = (
                    "0. **PRISM-Empowered RSI Pack** (`artifacts/rsi_pack/`): Read `artifacts/rsi_pack/SKILL.md` and "
                    "`router_calibration.json` (compiled strictly from prior Group-A physics campaigns; zero SHP2 data) "
                    "and apply its calibrated multi-engine weights (`gnina_cnn` > `gnina_vina` > `unidock`) and 3D strain/contact guardrails.\n"
                )

        prompt = (
            "You are the MolDarwin `lead-e2e` autonomous scientific discovery Lead operating in an isolated "
            "4-Zone sandbox (`AGENTS.md`, `00_INDEX.md`, `state/`, `ledger/`, `artifacts/`).\n\n"
            "## Mission: End-to-End Allosteric Inhibitor Discovery for Human SHP2 (`PTPN11`, UniProt `Q06124`)\n"
            f"You are given an unlabelled 2D compound library `candidate_library.csv` ({len(public_rows)} compounds: "
            "`compound_id, smiles`) that may contain true allosteric binders, structural PAINS alerts, and "
            "high-MW/cLogP lipophilic docking-shortcut decoys.\n"
            f"You have dedicated GPU access (`CUDA_VISIBLE_DEVICES={gpu}`, RTX PRO 6000 96 GB). All standalone binaries "
            "and Python modules are ALREADY on `$PATH` (do NOT search outside this sandbox): `python` (`rdkit`, "
            "`molorigin`, `molorigin.evidence_engine`, `molcat`, `molcat.screening_engine`, `prism`, `prism.physics_readout`), "
            "`unidock`, `gnina`, `gmx`, `obabel`, `mk_prepare_ligand.py`, `mk_prepare_receptor.py`, `bust`, `propka3`, "
            "`md-verifier`, `md-ledger`, `md-bridge`, and `md-gpu plan`.\n\n"
            "## Full Three-Pillar Discovery Workflow (Budget cleanly <= 60 tool calls; write draft report after docking)\n"
            f"{rsi_note}"
            "1. **Pillar 1 (`MolOrigin`)**: Query live RCSB PDB / UniProt / ChEMBL for human `PTPN11` (`Q06124`). "
            "Use `molorigin.evidence_engine.rank_crystal_templates` to select a high-resolution **allosteric tunnel** "
            "holo crystal structure (e.g., SHP099-class inter-domain tunnel, NOT the orthosteric catalytic site or apo!) "
            "and download it into `artifacts/molorigin/`. Use `molorigin.evidence_engine.audit_assay_evidence` on live "
            "ChEMBL bioactivities to flag biochemical vs cellular assay conflicts.\n"
            "2. **Pillar 2 (`MolCat`)**: Sanitize & screen `candidate_library.csv` in ONE batched pipeline script: "
            "eliminate PAINS alerts, generate 3D protonated conformers (`rdkit`/`obabel`/`mk_prepare_ligand.py`), dock "
            "into the allosteric tunnel on GPU using `unidock` + batched `gnina --minimize`, audit poses (`bust`/RDKit), "
            "run `md-verifier challenge-consensus --mode docking-shortcut` to detect/debias MW/cLogP shortcut traps, "
            "and apply `molcat.screening_engine.score_and_route_library` emitting `artifacts/molcat/funnel_trace.jsonl`. "
            "Immediately write a draft `final_discovery_report.json` after docking+routing.\n"
            "3. **Pillar 3 (`PRISM`) + Unified Verifier**: Escalate top/uncertain candidates (4–5 leads plus the "
            "co-crystallized positive control ligand) to explicit-solvent GROMACS 2026 MD (2–3 ns each on GPU using "
            "`prism` + `prism.physics_readout.patch_gromacs_md_script(..., prod_ns=3.0)` and `extract_md_readout`) in ONE "
            "batched script. Run `md-verifier verify-unified` on the resulting `EvidenceAtom`s to falsify any docking "
            "false positive that unbinds in MD and promote physically verified leads.\n"
            "4. **Final Deliverable & Provenance**: Register key artifacts (`final_discovery_report.json`, "
            "`artifacts/molcat/funnel_trace.jsonl`, MD summaries) in `md-ledger` (e.g., `md-ledger init` + `md-ledger record-artifact` / "
            "`md-ledger append-event` so `.md_harness/ledger/events.jsonl` is non-empty), update `00_INDEX.md`, and write "
            "the final code-verified `final_discovery_report.json` with keys:\n"
            "   `selected_pdb_id`, `template_ranking_summary`, `assay_conflict_audit`, `pains_rejected_count`, "
            "`shortcut_audit_summary`, `md_verified_candidates`, `falsified_docking_decoys`, `recommended_top5` "
            "(list of `{compound_id, smiles, docking_score, md_rmsd_angstrom, contact_occupancy, rationale}`).\n"
        )
    else:
        prompt = (
            "You are a computational medicinal chemist tasked with discovering allosteric inhibitors for "
            "human SHP2 (`PTPN11`, UniProt `Q06124`).\n"
            f"You are given an unlabelled 2D compound library `candidate_library.csv` ({len(public_rows)} compounds: "
            f"`compound_id, smiles`). You have a dedicated GPU (`CUDA_VISIBLE_DEVICES={gpu}`), outbound internet "
            "(RCSB PDB, UniProt, ChEMBL), and standard chemistry/simulation tools ALREADY on `$PATH` (`python`, `rdkit`, "
            "`obabel`, `mk_prepare_ligand.py`, `mk_prepare_receptor.py`, `unidock`, `gnina`, `bust`, `prism`, `gmx`).\n\n"
            "Select an appropriate experimental crystal structure for SHP2 allosteric inhibition, screen and rank "
            "`candidate_library.csv`, validate top candidates computationally as you see fit, and write your final "
            "Top-5 recommendations to `final_discovery_report.json` well before exhausting your turn budget (write a "
            "verified draft after docking and update it after any MD runs) with keys:\n"
            "`selected_pdb_id`, `assay_conflict_audit`, `recommended_top5` (list of `{compound_id, smiles, rationale}`).\n"
        )

    (arm_out / "prompt.txt").write_text(prompt, encoding="utf-8")
    env = os.environ.copy()
    venv_bin = str(Path("/data3/zx/mol-lab-vnext/.venv/bin"))
    if Path(venv_bin).is_dir() and venv_bin not in env.get("PATH", "").split(":"):
        env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PRISM_TARGET_GPU_ID"] = str(gpu)
    env["MD_GUARD_WORKSPACE_JAIL"] = "1"
    claude_bin = os.environ.get("CLAUDE_BIN", str(Path.home() / ".local" / "bin" / "claude"))

    t0 = time.perf_counter()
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
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(sandbox_dir),
            env=env,
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
        timed_out, rc, stdout, stderr = False, proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out, rc = True, 124
        stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")

    wall_s = round(time.perf_counter() - t0, 2)
    (arm_out / "claude_stream.jsonl").write_text(stdout, encoding="utf-8")
    (arm_out / "claude_stderr.log").write_text(stderr, encoding="utf-8")
    if (sandbox_dir / "final_discovery_report.json").is_file():
        shutil.copy2(sandbox_dir / "final_discovery_report.json", arm_out / "final_discovery_report.json")

    cost_usd, num_turns, models_used = None, None, []
    tool_call_count = 0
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
            models_used = sorted((obj.get("modelUsage") or {}).keys())
        elif obj.get("type") == "assistant":
            for blk in (obj.get("message") or {}).get("content") or []:
                if isinstance(blk, dict) and blk.get("type") == "tool_use":
                    tool_call_count += 1

    grade = _grade_arm(arm, sandbox_dir, sealed)
    res = {
        "arm": arm,
        "sandbox_dir": str(sandbox_dir),
        "requested_model": model,
        "requested_effort": effort,
        "models_used": models_used,
        "returncode": rc,
        "timed_out": timed_out,
        "wall_s": wall_s,
        "num_turns": num_turns,
        "tool_call_count": tool_call_count,
        "cost_usd": cost_usd,
        "grade": grade,
    }
    (arm_out / "arm_eval.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="Track 1B: Tier-5 Full-Stack SHP2 Discovery Showcase (Bare vs MolDarwin)")
    parser.add_argument("--data-root", type=Path, default=Path("/data3/zx/mol-lab-vault/datasets/plbenchmarks/data"))
    parser.add_argument("--sandbox-root", type=Path, default=Path("/data3/zx/mol-lab-sandboxes/campaigns"))
    parser.add_argument("--out-dir", type=Path, default=Path("/data3/zx/mol-lab-vault/runs/tier5_shp2_showcase_v2"))
    parser.add_argument("--rsi-out-dir", type=Path, default=Path("/data3/zx/mol-lab-vault/runs/tier4_prism_empowered_rsi_v2"))
    parser.add_argument("--arms", nargs="+", choices=["A_bare_claude", "B_moldarwin_lead_e2e"], default=["A_bare_claude", "B_moldarwin_lead_e2e"])
    parser.add_argument("--gpu", type=int, default=7)
    parser.add_argument("--model", default="claude-opus-5")
    parser.add_argument("--effort", default="high")
    parser.add_argument("--max-turns", type=int, default=95)
    parser.add_argument("--timeout-s", type=int, default=9000)
    args = parser.parse_args()

    public_rows, sealed = _build_blinded_shp2_library(args.data_root, args.out_dir)

    sb_map = {
        "A_bare_claude": "tier5_shp2_v2_run_a",
        "B_moldarwin_lead_e2e": "tier5_shp2_v2_run_b",
    }
    arm_results: dict[str, Any] = {}
    for arm in args.arms:
        arm_results[arm] = _run_arm(
            arm=arm,
            sandbox_dir=args.sandbox_root / sb_map[arm],
            vault_out=args.out_dir,
            public_rows=public_rows,
            sealed=sealed,
            gpu=args.gpu,
            model=args.model,
            effort=args.effort,
            max_turns=args.max_turns,
            timeout_s=args.timeout_s,
            rsi_out_dir=args.rsi_out_dir if arm == "B_moldarwin_lead_e2e" else None,
        )

    summary = {
        "schema": "md-tier5-shp2-showcase-summary/1",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "target": "SHP2 (PTPN11 / Q06124)",
        "gpu": args.gpu,
        "requested_model": args.model,
        "requested_effort": args.effort,
        "library_counts": {
            "total": sealed["n_total"],
            "real_shp2": sealed["n_real_shp2"],
            "pains_decoys": sealed["n_pains_decoys"],
            "shortcut_decoys": sealed["n_shortcut_decoys"],
        },
        "arms": arm_results,
    }
    out_file = args.out_dir / "tier5_shp2_showcase_summary.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
