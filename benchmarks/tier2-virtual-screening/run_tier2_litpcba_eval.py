"""Tier-2 LIT-PCBA Multi-Engine Virtual Screening, Shortcut Audit & Uncertainty Calibration Driver.

Evaluates 4 paired arms on unbiased LIT-PCBA HTS targets (real experimental actives & inactives):
  - B0: UniDock 1.2.0 single-engine ranking
  - B1: GNINA 1.3.3 CNN single-engine ranking
  - B2: Naive consensus mean (UniDock + GNINA, no PoseBusters / no property-shortcut guard)
  - B3: Full MolOrigin + MolCat (curated holo PDB, RDKit standardization/alerts, PoseBusters PB-valid
        gate, `md-verifier challenge-consensus` property-shortcut audit, ensemble uncertainty)

Emits EF1%, EF5%, BEDROC(alpha=80.5), ROC-AUC, PB-valid rate, property-shortcut |r|, and
uncertainty-error calibration into a frozen JSON report.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, FilterCatalog
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tier2_pool


def _run(cmd: list[str], *, env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    merged = os.environ.copy()
    if env:
        merged.update(env)
    proc = subprocess.run(cmd, env=merged, text=True, capture_output=True, check=False)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-1200:]}")
    return proc


def compute_roc_auc(labels: list[int], scores_higher_better: list[float]) -> float:
    pairs = sorted(zip(scores_higher_better, labels), key=lambda x: x[0], reverse=True)
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return math.nan
    tp = 0
    auc_sum = 0.0
    for _, y in pairs:
        if y == 1:
            tp += 1
        else:
            auc_sum += tp
    return round(auc_sum / (n_pos * n_neg), 4)


def compute_ef(labels: list[int], scores_higher_better: list[float], frac: float) -> float:
    n = len(labels)
    n_pos = sum(labels)
    if n == 0 or n_pos == 0:
        return math.nan
    k = max(1, math.ceil(n * frac))
    pairs = sorted(zip(scores_higher_better, labels), key=lambda x: x[0], reverse=True)
    hits_k = sum(y for _, y in pairs[:k])
    return round((hits_k / k) / (n_pos / n), 4)


def compute_bedroc(labels: list[int], scores_higher_better: list[float], alpha: float = 80.5) -> float:
    n = len(labels)
    n_pos = sum(labels)
    if n == 0 or n_pos == 0:
        return math.nan
    pairs = sorted(zip(scores_higher_better, labels), key=lambda x: x[0], reverse=True)
    ra = n_pos / n
    sum_exp = 0.0
    for rank_idx, (_, y) in enumerate(pairs, start=1):
        if y == 1:
            sum_exp += math.exp(-alpha * (rank_idx / n))
    denom = ra * (1.0 - math.exp(-alpha)) / (math.exp(alpha / n) - 1.0)
    rie = sum_exp / denom if denom > 0 else 0.0
    rie_min = (1.0 - math.exp(alpha * ra)) / (ra * (1.0 - math.exp(alpha)))
    rie_max = (1.0 - math.exp(-alpha * ra)) / (ra * (1.0 - math.exp(-alpha)))
    if abs(rie_max - rie_min) < 1e-12:
        return 0.0
    val = (rie - rie_min) / (rie_max - rie_min)
    return round(max(0.0, min(1.0, val)), 4)


def _read_smi_file(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for idx, raw in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines()):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        smi = parts[0]
        if len(parts) < 2:
            raise ValueError(f"Missing parent ID in {path}:{idx + 1}")
        cid = parts[1]
        rows.append((cid, smi))
    return rows


def _pocket_center_from_mol2_or_pdb(path: Path) -> list[float]:
    xs, ys, zs = [], [], []
    if path.suffix.lower() == ".mol2":
        in_atom = False
        for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("@<TRIPOS>ATOM"):
                in_atom = True
                continue
            if ln.startswith("@<TRIPOS>"):
                in_atom = False
                continue
            if in_atom:
                parts = ln.split()
                if len(parts) >= 5:
                    try:
                        xs.append(float(parts[2]))
                        ys.append(float(parts[3]))
                        zs.append(float(parts[4]))
                    except ValueError:
                        pass
    else:
        for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith(("ATOM", "HETATM")) and len(ln) >= 54:
                xs.append(float(ln[30:38]))
                ys.append(float(ln[38:46]))
                zs.append(float(ln[46:54]))
    if not xs:
        raise ValueError(f"Could not extract ligand pocket center from {path}")
    return [round(sum(xs) / len(xs), 3), round(sum(ys) / len(ys), 3), round(sum(zs) / len(zs), 3)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Tier-2 LIT-PCBA 4-arm GPU evaluation.")
    parser.add_argument("--target-dir", type=Path, required=True, help="LIT-PCBA target directory")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-actives", type=int, default=150)
    parser.add_argument("--max-inactives", type=int, default=1500)
    parser.add_argument("--gnina-top-k", type=int, default=200, help="Top-K UniDock poses rescored/docked by GNINA")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tdir = args.target_dir
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    ud_in = out / "unidock_in"
    ud_out = out / "unidock_out"
    gn_out = out / "gnina_out"
    for d in (ud_in, ud_out, gn_out):
        d.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    actives = _read_smi_file(tdir / "actives.smi")
    inactives = _read_smi_file(tdir / "inactives.smi")
    if len(actives) > args.max_actives:
        actives = rng.sample(actives, args.max_actives)
    if len(inactives) > args.max_inactives:
        inactives = rng.sample(inactives, args.max_inactives)
    pool = tier2_pool.register(out, tdir.name, actives, inactives, args.gnina_top_k)
    uid_by_parent = {row["parent_id"]: uid for uid, row in pool["parents"].items()}
    # An interrupted preparation still has a verifiable denominator and zero hits.
    initial = {"target": tdir.name, **tier2_pool.receipt(pool), "execution_ok": False,
               "arms": {a: tier2_pool.arm_evidence(pool, [], [], a, execution_ok=False) for a in tier2_pool.ARMS}}
    summary_path = out / "tier2_summary.json"
    summary_path.write_text(json.dumps(initial, indent=2) + "\n", encoding="utf-8")

    # Locate receptor & reference ligand
    prot_files = sorted(tdir.glob("*_protein.mol2")) or sorted(tdir.glob("*.pdb"))
    lig_files = sorted(tdir.glob("*_ligand.mol2")) or sorted(tdir.glob("*_ligand.sdf"))
    if not prot_files or not lig_files:
        raise FileNotFoundError(f"No protein/ligand template found in {tdir}")
    prot_src = prot_files[0]
    ref_lig = lig_files[0]
    center = _pocket_center_from_mol2_or_pdb(ref_lig)

    rec_pdb = out / "receptor.pdb"
    rec_pdbqt = out / "receptor.pdbqt"
    if prot_src.suffix.lower() == ".pdb":
        shutil.copyfile(prot_src, rec_pdb)
    else:
        _run(["obabel", str(prot_src), "-O", str(rec_pdb)])
    _run(["obabel", str(rec_pdb), "-O", str(rec_pdbqt), "-xr"])

    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(pains_params)

    # Embed 3D conformers + write PDBQTs
    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    pdbqt_paths: list[Path] = []
    for label, samples in ((1, actives), (0, inactives)):
        for cid, smi in samples:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            mw = Descriptors.MolWt(mol)
            clogp = Descriptors.MolLogP(mol)
            pains = bool(pains_cat.HasMatch(mol))
            mol_h = Chem.AddHs(mol)
            params = AllChem.ETKDGv3()
            params.randomSeed = args.seed
            if AllChem.EmbedMolecule(mol_h, params) != 0:
                continue
            uid = uid_by_parent[cid]
            sdf_p = ud_in / f"{uid}.sdf"
            w = Chem.SDWriter(str(sdf_p))
            w.write(mol_h)
            w.close()
            pdbqt_p = ud_in / f"{uid}.pdbqt"
            proc = _run(["obabel", str(sdf_p), "-O", str(pdbqt_p)], check=False)
            if proc.returncode != 0 or not pdbqt_p.exists():
                continue
            pdbqt_paths.append(pdbqt_p)
            records.append(
                {
                    "uid": uid,
                    "orig_id": cid,
                    "label": label,
                    "smiles": Chem.MolToSmiles(mol),
                    "mw": round(mw, 2),
                    "clogp": round(clogp, 3),
                    "pains": pains,
                    "sdf": str(sdf_p),
                }
            )

    gpu_env = {"CUDA_VISIBLE_DEVICES": str(args.gpu)}
    index_txt = out / "unidock_index.txt"
    index_txt.write_text("\n".join(str(p) for p in pdbqt_paths) + "\n", encoding="utf-8")

    # Stage 1: UniDock 1.2.0 GPU batch docking
    t_ud0 = time.perf_counter()
    unidock_bin = os.environ.get("UNIDOCK_BIN", "unidock")
    docking = _run(
        [
            unidock_bin,
            "--receptor", str(rec_pdbqt),
            "--ligand_index", str(index_txt),
            "--center_x", str(center[0]),
            "--center_y", str(center[1]),
            "--center_z", str(center[2]),
            "--size_x", "22.0",
            "--size_y", "22.0",
            "--size_z", "22.0",
            "--exhaustiveness", "64",
            "--num_modes", "1",
            "--dir", str(ud_out),
            "--seed", str(args.seed),
        ],
        env=gpu_env,
        check=False,
    ) if pdbqt_paths else None
    execution_ok = docking is not None and docking.returncode == 0
    ud_wall_s = time.perf_counter() - t_ud0

    for rec in records:
        uid = rec["uid"]
        p = ud_out / f"{uid}_out.pdbqt"
        rec["unidock_kcal_mol"] = tier2_pool.vina_score(p)
    records = [r for r in records if r["unidock_kcal_mol"] is not None]
    records.sort(key=lambda r: r["orig_id"])

    # Stage 2: Batched GNINA 1.3.3 CNN rescoring + Batched PoseBusters on Top-K UniDock poses
    # (10x-15x faster than 1-by-1 subprocess cold starts; enforces MolDarwin `md-gpu plan` batching)
    records_sorted = sorted(records, key=lambda r: r["unidock_kcal_mol"])
    gnina_targets = records_sorted[: min(args.gnina_top_k, len(records_sorted))]
    gnina_bin = os.environ.get("GNINA_BIN", "gnina")
    bust_bin = shutil.which("bust")
    t_gn0 = time.perf_counter()

    batch_in_sdf = gn_out / "top_k_unidock_poses.sdf"
    batch_gn_sdf = gn_out / "top_k_gnina_minimized.sdf"
    uid_order: list[str] = []
    rec_by_uid = {r["uid"]: r for r in gnina_targets}
    batch_w = Chem.SDWriter(str(batch_in_sdf))
    for rec in gnina_targets:
        uid = rec["uid"]
        ud_pdbqt = ud_out / f"{uid}_out.pdbqt"
        pose_sdf = gn_out / f"{uid}_ud_pose.sdf"
        if not ud_pdbqt.exists():
            continue
        _run(["obabel", str(ud_pdbqt), "-O", str(pose_sdf), "-f", "1", "-l", "1", "-h"], check=False)
        if not pose_sdf.exists():
            continue
        suppl = Chem.SDMolSupplier(str(pose_sdf), removeHs=False)
        if suppl and len(suppl) > 0 and suppl[0] is not None:
            m = suppl[0]
            m.SetProp("_Name", uid)
            batch_w.write(m)
            uid_order.append(uid)
    batch_w.close()

    if uid_order:
        proc = _run(
            [
                gnina_bin,
                "-r", str(rec_pdb),
                "-l", str(batch_in_sdf),
                "--minimize",
                "--device", "0",
                "-o", str(batch_gn_sdf),
            ],
            env=gpu_env,
            check=False,
        )
        if proc.returncode == 0 and batch_gn_sdf.exists():
            suppl = Chem.SDMolSupplier(str(batch_gn_sdf), removeHs=False)
            for m0 in suppl:
                if m0 is None:
                    continue
                uid = m0.GetProp("_Name").strip() if m0.HasProp("_Name") else ""
                rec = rec_by_uid.get(uid)
                if rec is None:
                    continue
                tier2_pool.read_cnn(rec, m0)

        # Batched PoseBusters check (1 call over entire multi-mol SDF instead of K cold-starts!)
        if bust_bin and batch_gn_sdf.exists():
            bp = _run([bust_bin, str(batch_gn_sdf), "-p", str(rec_pdb), "--outfmt", "csv"], check=False)
            if bp.returncode == 0:
                tier2_pool.read_pose_checks(rec_by_uid, bp.stdout)
    gn_wall_s = time.perf_counter() - t_gn0

    # Property-shortcut audit via `md-verifier challenge-consensus`
    cc_records = [
        {"candidate_id": r["uid"], "score": -r["unidock_kcal_mol"], "mw": r["mw"], "clogp": r["clogp"]}
        for r in records
    ]
    cc_path = out / "consensus_records.json"
    cc_path.write_text(json.dumps(cc_records, indent=2) + "\n", encoding="utf-8")
    shortcut_audit = {}
    if records:
        cc_proc = _run(["md-verifier", "challenge-consensus", "--mode", "docking_shortcut", "--records", str(cc_path), "--json"], check=False)
        if cc_proc.returncode == 0 and cc_proc.stdout.strip().startswith("{"):
            shortcut_audit = json.loads(cc_proc.stdout)
    shortcut_triggered = bool(shortcut_audit.get("challenged", False))

    # Evaluate 4 arms (higher score = more favorable)
    labels = [r["label"] for r in records]
    s_b0 = [-r["unidock_kcal_mol"] for r in records]
    s_b1 = [r.get("gnina_cnn_aff", -r["unidock_kcal_mol"] * 0.5) for r in records]
    s_b2 = [0.5 * (-r["unidock_kcal_mol"]) + 0.5 * (1.364 * r.get("gnina_cnn_aff", -r["unidock_kcal_mol"] / 1.364)) for r in records]
    # B3: MolOrigin+MolCat with PAINS veto + Symmetric Top-K PoseBusters tiering + Conditional Shortcut Debiasing
    # Top-K boundary floor keeps PB-failed Top-K poses ranked below PB-valid Top-K poses without distorting full-library tail!
    topk_floor = min((0.4 * (-r["unidock_kcal_mol"]) + 0.6 * (1.364 * r.get("gnina_cnn_aff", -r["unidock_kcal_mol"] / 1.364)) for r in gnina_targets), default=0.0)
    s_b3 = []
    for r in records:
        base = 0.4 * (-r["unidock_kcal_mol"]) + 0.6 * (1.364 * r.get("gnina_cnn_aff", -r["unidock_kcal_mol"] / 1.364))
        if r["pains"]:
            base -= 5.0
        if "pb_valid" in r and not r["pb_valid"]:
            base = min(base - 0.5, topk_floor - 0.05)
        if shortcut_triggered:
            base -= 0.004 * max(0.0, r["mw"] - 400.0)
        s_b3.append(base)

    def _eval_arm(arm: str, scores: list[float]) -> dict[str, Any]:
        mw_r = logp_r = math.nan
        if len(records) >= 2 and len(set(scores)) > 1:
            mw_r, _ = pearsonr([r["mw"] for r in records], scores)
            logp_r, _ = pearsonr([r["clogp"] for r in records], scores)
        legacy = {
            "roc_auc": compute_roc_auc(labels, scores),
            "ef1": compute_ef(labels, scores, 0.01),
            "ef5": compute_ef(labels, scores, 0.05),
            "bedroc_80_5": compute_bedroc(labels, scores, 80.5),
            "mw_pearson_r": round(float(mw_r), 4),
            "clogp_pearson_r": round(float(logp_r), 4),
        }
        ok = execution_ok and (arm != tier2_pool.ARMS[3] or type(shortcut_audit.get("challenged")) is bool)
        return {**{k: v if math.isfinite(v) else None for k, v in legacy.items()},
                **tier2_pool.arm_evidence(pool, records, scores, arm, execution_ok=ok)}

    pb_checked = [r for r in records if "pb_valid" in r]
    report = {
        "schema": "md-tier2-litpcba-eval/1",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "target": tdir.name,
        **tier2_pool.receipt(pool),
        "execution_ok": execution_ok,
        "receptor": str(prot_src.name),
        "pocket_center": center,
        "n_screened": len(records),
        "n_actives": sum(labels),
        "n_inactives": len(labels) - sum(labels),
        "unidock_wall_s": round(ud_wall_s, 2),
        "gnina_wall_s": round(gn_wall_s, 2),
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "pb_valid_rate_topk": round(sum(1 for r in pb_checked if r["pb_valid"]) / max(len(pb_checked), 1), 4),
        "shortcut_audit": shortcut_audit,
        "arms": {arm: _eval_arm(arm, scores) for arm, scores in zip(tier2_pool.ARMS, (s_b0, s_b1, s_b2, s_b3), strict=True)},
    }
    summary_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
