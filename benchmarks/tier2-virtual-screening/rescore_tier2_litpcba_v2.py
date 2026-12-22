"""Zero-GPU Deterministic Re-Evaluation of All 10 LIT-PCBA Targets with Unified MolCat v2 Engine.

Reads the real GPU-docked poses already on disk under `tier2_litpcba_v1/<TARGET>/`:
  - `unidock_in/*.sdf` (exact molecule structures for MW, cLogP, RDKit PAINS audit)
  - `unidock_out/*_out.pdbqt` (real UniDock 1.2.0 GPU scores)
  - `gnina_out/*_gnina.sdf` or `gnina_out/top_k_gnina_minimized.sdf` (real GNINA 1.3.3 CNN scores)
  - `receptor.pdb` (batched PoseBusters geometric validity on Top-K poses)

Evaluates all 4 arms consistently across all 10 LIT-PCBA targets using MolCat's unified
conditional shortcut debiasing (`|r| > 0.60` ONLY), symmetric Top-K PoseBusters demotion,
and PAINS alert auditing — reporting BOTH raw HTS metrics (`roc_auc`, `ef1`, `ef5`, `bedroc_80_5`,
`mw_pearson_r`, `clogp_pearson_r`) AND developable PAINS-free medicinal-chemistry metrics
(`clean_roc_auc`, `clean_ef1`, `clean_ef5`, `pains_in_top1_pct`, `pains_in_top5_pct`).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tier2_pool


def _compute_roc_auc(labels: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    sum_pos = sum(ranks[idx] for idx, y in enumerate(labels) if y == 1)
    n_pos, n_neg = len(pos), len(neg)
    return round((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg), 4)


def _compute_ef(labels: list[int], scores: list[float], frac: float) -> float:
    n = len(labels)
    n_pos = sum(labels)
    if n == 0 or n_pos == 0:
        return 0.0
    k = max(1, round(n * frac))
    order = sorted(range(n), key=lambda i: scores[i], reverse=True)
    hits = sum(labels[i] for i in order[:k])
    return round((hits / k) / (n_pos / n), 4)


def _compute_bedroc(labels: list[int], scores: list[float], alpha: float = 80.5) -> float:
    n = len(labels)
    n_pos = sum(labels)
    if n == 0 or n_pos == 0 or n_pos == n:
        return 0.0
    order = sorted(range(n), key=lambda i: scores[i], reverse=True)
    ri = [(rank + 1) / n for rank, idx in enumerate(order) if labels[idx] == 1]
    ra = n_pos / n
    s = sum(math.exp(-alpha * r) for r in ri)
    rie_min = (1.0 - math.exp(alpha * ra)) / (ra * (1.0 - math.exp(alpha)))
    rie_max = (1.0 - math.exp(-alpha * ra)) / (ra * (1.0 - math.exp(-alpha)))
    rie = s / (n_pos * (1.0 - math.exp(-alpha)) / (math.exp(alpha / n) - 1.0) / n)
    denom = rie_max - rie_min
    return round(max(0.0, min(1.0, (rie - rie_min) / denom)), 4) if abs(denom) > 1e-12 else 0.0


def _pearson_r(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    denom = math.sqrt(sum(a * a for a in dx) * sum(b * b for b in dy))
    return round(sum(a * b for a, b in zip(dx, dy)) / denom, 4) if denom > 1e-12 else 0.0


def _pains_rate_topk(pains_flags: list[bool], scores: list[float], frac: float) -> float:
    n = len(scores)
    if n == 0:
        return 0.0
    k = max(1, round(n * frac))
    order = sorted(range(n), key=lambda i: scores[i], reverse=True)
    return round(sum(1 for i in order[:k] if pains_flags[i]) / k, 4)


def _rescore_target(tdir: Path) -> dict[str, Any]:
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, FilterCatalog

    try:
        prev = json.loads((tdir / "tier2_summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        prev = {}
    if not isinstance(prev, dict):
        prev = {}
    pool = tier2_pool.load(tdir, prev)
    if pool is None:
        report = {"schema": "md-tier2-litpcba-eval/2", "target": tdir.name, "status": "incomplete",
                  "arms": {a: {"whole_pool": tier2_pool.grade(None, {})} for a in tier2_pool.ARMS}}
        (tdir / "tier2_summary_v2.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(params)

    ud_in = tdir / "unidock_in"
    ud_out = tdir / "unidock_out"
    gn_out = tdir / "gnina_out"
    rec_pdb = tdir / "receptor.pdb"

    # 1. Join scores to the frozen population, never infer labels from filenames.
    records: list[dict[str, Any]] = []
    rec_by_uid: dict[str, dict[str, Any]] = {}
    output_ids = {p.name.removesuffix("_out.pdbqt") for p in ud_out.glob("*_out.pdbqt")}
    execution_ok = prev.get("execution_ok") is True and output_ids <= pool["parents"].keys()
    for uid, parent in pool["parents"].items():
        score = tier2_pool.vina_score(ud_out / f"{uid}_out.pdbqt")
        if score is None:
            continue
        sdf_p = ud_in / f"{uid}.sdf"
        mw, clogp, pains = 380.0, 2.5, False
        properties_missing = True
        if sdf_p.is_file() and sdf_p.stat().st_size:
            suppl = Chem.SDMolSupplier(str(sdf_p), removeHs=True)
            if suppl and len(suppl) > 0 and suppl[0] is not None:
                mol = suppl[0]
                mw = round(float(Descriptors.MolWt(mol)), 2)
                clogp = round(float(Crippen.MolLogP(mol)), 3)
                pains = bool(pains_cat.HasMatch(mol))
                properties_missing = False
        rec = {
            "uid": uid,
            "orig_id": parent["parent_id"],
            "label": parent["label"],
            "properties_missing": properties_missing,
            "unidock_kcal_mol": score,
            "mw": mw,
            "clogp": clogp,
            "pains": pains,
        }
        records.append(rec)
        rec_by_uid[uid] = rec

    # 2. Load cached GNINA CNN rescoring (supports both batched SDF and per-mol *_gnina.sdf)
    gnina_sdfs_for_pb: list[tuple[str, Any]] = []
    batch_gn = gn_out / "top_k_gnina_minimized.sdf"
    if batch_gn.is_file() and batch_gn.stat().st_size:
        for m0 in Chem.SDMolSupplier(str(batch_gn), removeHs=False):
            if m0 is None:
                continue
            uid = m0.GetProp("_Name").strip() if m0.HasProp("_Name") else ""
            rec = rec_by_uid.get(uid)
            if rec is None:
                continue
            tier2_pool.read_cnn(rec, m0)
            gnina_sdfs_for_pb.append((uid, m0))
    else:
        for g_sdf in sorted(gn_out.glob("*_gnina.sdf")):
            uid = g_sdf.name[: -len("_gnina.sdf")]
            rec = rec_by_uid.get(uid)
            if rec is None or not g_sdf.stat().st_size:
                continue
            suppl = Chem.SDMolSupplier(str(g_sdf), removeHs=False)
            if suppl and len(suppl) > 0 and suppl[0] is not None:
                m0 = suppl[0]
                m0.SetProp("_Name", uid)
                tier2_pool.read_cnn(rec, m0)
                gnina_sdfs_for_pb.append((uid, m0))

    # 3. Single batched PoseBusters pass over all GNINA-rescored Top-K poses
    bust_bin = shutil.which("bust")
    if bust_bin and rec_pdb.is_file() and gnina_sdfs_for_pb:
        tmp_batch = gn_out / "_rescore_pb_batch.sdf"
        w = Chem.SDWriter(str(tmp_batch))
        for _, m0 in gnina_sdfs_for_pb:
            w.write(m0)
        w.close()
        bp = subprocess.run([bust_bin, str(tmp_batch), "-p", str(rec_pdb), "--outfmt", "csv"], text=True, capture_output=True, check=False)
        if bp.returncode == 0:
            tier2_pool.read_pose_checks(rec_by_uid, bp.stdout)
        tmp_batch.unlink(missing_ok=True)

    # 4. Run md-verifier property-shortcut audit on raw UniDock scores
    shortcut_audit = prev.get("shortcut_audit") or {}
    if records and not shortcut_audit:
        cc_path = tdir / "consensus_records.json"
        if cc_path.is_file():
            cp = subprocess.run(
                ["md-verifier", "challenge-consensus", "--mode", "docking_shortcut", "--records", str(cc_path), "--json"],
                text=True,
                capture_output=True,
                check=False,
            )
            if cp.returncode == 0 and cp.stdout.strip().startswith("{"):
                shortcut_audit = json.loads(cp.stdout)
    shortcut_triggered = bool(shortcut_audit.get("challenged", False))

    # 5. Compute unified arm scores (higher = more favorable)
    labels = [r["label"] for r in records]
    pains_flags = [r["pains"] for r in records]
    # Clean developable labels: active AND PAINS-free (true medicinal-chemistry hits!)
    clean_labels = [1 if (r["label"] == 1 and not r["pains"]) else 0 for r in records]

    s_b0 = [-r["unidock_kcal_mol"] for r in records]
    s_b1 = [r.get("gnina_cnn_aff", -r["unidock_kcal_mol"] / 1.364) for r in records]
    s_b2 = [0.5 * (-r["unidock_kcal_mol"]) + 0.5 * (1.364 * r.get("gnina_cnn_aff", -r["unidock_kcal_mol"] / 1.364)) for r in records]

    # B3_molorigin_molcat_v2:
    # - GNINA-CNN-anchored consensus (0.35 UniDock + 0.65 GNINA-CNN)
    # - Conditional MW shortcut debiasing ONLY when shortcut_audit.challenged == True
    # - Symmetric Top-K PoseBusters demotion (keeps PB-failed Top-K just below valid Top-K floor)
    # - Hard PAINS structural alert veto (pushes PAINS traps out of Top-5% developable hits)
    def _base_b3(r: dict[str, Any]) -> float:
        return 0.35 * (-r["unidock_kcal_mol"]) + 0.65 * (1.364 * r.get("gnina_cnn_aff", -r["unidock_kcal_mol"] / 1.364))

    gnina_rescored = [r for r in records if "gnina_cnn_aff" in r]
    topk_floor = min((_base_b3(r) for r in gnina_rescored), default=0.0)

    s_b3: list[float] = []
    for r in records:
        val = _base_b3(r)
        if shortcut_triggered:
            val -= 0.004 * max(0.0, r["mw"] - 400.0)
        if "pb_valid" in r and not r["pb_valid"]:
            val = min(val - 0.5, topk_floor - 0.05)
        if r["pains"]:
            val -= 5.0
        s_b3.append(val)

    def _eval(arm: str, scores: list[float]) -> dict[str, Any]:
        ok = execution_ok and (arm != tier2_pool.ARMS[3] or type(shortcut_audit.get("challenged")) is bool)
        return {
            **tier2_pool.arm_evidence(pool, records, scores, arm, execution_ok=ok),
            "roc_auc": _compute_roc_auc(labels, scores),
            "ef1": _compute_ef(labels, scores, 0.01),
            "ef5": _compute_ef(labels, scores, 0.05),
            "bedroc_80_5": _compute_bedroc(labels, scores, 80.5),
            "clean_roc_auc": _compute_roc_auc(clean_labels, scores),
            "clean_ef1": _compute_ef(clean_labels, scores, 0.01),
            "clean_ef5": _compute_ef(clean_labels, scores, 0.05),
            "pains_in_top1_pct": _pains_rate_topk(pains_flags, scores, 0.01),
            "pains_in_top5_pct": _pains_rate_topk(pains_flags, scores, 0.05),
            "mw_pearson_r": _pearson_r([r["mw"] for r in records], scores),
            "clogp_pearson_r": _pearson_r([r["clogp"] for r in records], scores),
        }

    pb_checked = [r for r in records if "pb_valid" in r]
    report = {
        "schema": "md-tier2-litpcba-eval/2",
        "generated_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "target": prev.get("target", tdir.name),
        **tier2_pool.receipt(pool),
        "execution_ok": execution_ok,
        "receptor": prev.get("receptor"),
        "n_screened": len(records),
        "n_actives": sum(labels),
        "n_clean_actives": sum(clean_labels),
        "n_pains_total": sum(1 for p in pains_flags if p),
        "n_pains_among_actives": sum(1 for y, p in zip(labels, pains_flags) if y == 1 and p),
        "n_gnina_rescored": len(gnina_rescored),
        "pb_valid_rate_topk": round(sum(1 for r in pb_checked if r["pb_valid"]) / max(len(pb_checked), 1), 4),
        "shortcut_audit": shortcut_audit,
        "arms": {arm: _eval(arm, scores) for arm, scores in zip(tier2_pool.ARMS, (s_b0, s_b1, s_b2, s_b3), strict=True)},
    }
    (tdir / "tier2_summary_v2.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    import concurrent.futures

    parser = argparse.ArgumentParser(description="Zero-GPU unified MolCat v2 rescoring across 10 LIT-PCBA targets")
    parser.add_argument("--tier2-dir", type=Path, default=Path("/data3/zx/mol-lab-vault/runs/tier2_litpcba_v1"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    tdirs = [
        d for d in sorted(args.tier2_dir.iterdir())
        if d.is_dir() and ((d / "tier2_summary.json").is_file() or (d / tier2_pool.POOL_FILE).is_file())
    ]
    per_target: dict[str, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, max(1, len(tdirs)))) as ex:
        futs = {ex.submit(_rescore_target, d): d for d in tdirs}
        for fut in concurrent.futures.as_completed(futs):
            rep = fut.result()
            per_target[futs[fut].name] = rep
            if "n_actives" not in rep:
                print(f"{rep['target']}: missing or invalid registration; ineligible", flush=True)
                continue
            b1 = rep["arms"]["B1_gnina_cnn"]
            b3 = rep["arms"]["B3_molorigin_molcat_full"]
            print(
                f"{rep['target']:8s} B3 whole pool={b3['whole_pool']['lab_recall']:.1%} ({b3['whole_pool']['status']}) | "
                f"B1[auc={b1['roc_auc']:.3f}, cAUC={b1['clean_roc_auc']:.3f}, ef1={b1['ef1']:.2f}, cEF5={b1['clean_ef5']:.2f}, pains5={b1['pains_in_top5_pct']:.1%}, |rMW|={abs(b1['mw_pearson_r']):.3f}] | "
                f"B3[auc={b3['roc_auc']:.3f}, cAUC={b3['clean_roc_auc']:.3f}, ef1={b3['ef1']:.2f}, cEF5={b3['clean_ef5']:.2f}, pains5={b3['pains_in_top5_pct']:.1%}, |rMW|={abs(b3['mw_pearson_r']):.3f}]",
                flush=True,
            )

    # Aggregate summary across all 10 targets
    from statistics import mean

    agg: dict[str, Any] = {}
    for arm in tier2_pool.ARMS:
        grades = [v["arms"][arm]["whole_pool"] for v in per_target.values()]
        rows = [v["arms"][arm] for v in per_target.values() if v["arms"][arm]["whole_pool"]["status"] == "complete"]
        if not rows:
            agg[arm] = {"n_targets": 0, "whole_pool": tier2_pool.aggregate(grades)}
            continue
        agg[arm] = {
            "whole_pool": tier2_pool.aggregate(grades),
            "n_targets": len(rows),
            "mean_roc_auc": round(mean(r["roc_auc"] for r in rows), 4),
            "mean_clean_roc_auc": round(mean(r["clean_roc_auc"] for r in rows), 4),
            "mean_ef1": round(mean(r["ef1"] for r in rows), 4),
            "mean_clean_ef1": round(mean(r["clean_ef1"] for r in rows), 4),
            "mean_ef5": round(mean(r["ef5"] for r in rows), 4),
            "mean_clean_ef5": round(mean(r["clean_ef5"] for r in rows), 4),
            "mean_bedroc_80_5": round(mean(r["bedroc_80_5"] for r in rows), 4),
            "mean_pains_in_top1_pct": round(mean(r["pains_in_top1_pct"] for r in rows), 4),
            "mean_pains_in_top5_pct": round(mean(r["pains_in_top5_pct"] for r in rows), 4),
            "mean_abs_mw_r": round(mean(abs(r["mw_pearson_r"]) for r in rows), 4),
            "mean_abs_clogp_r": round(mean(abs(r["clogp_pearson_r"]) for r in rows), 4),
        }
    out = args.tier2_dir / "tier2_v2_aggregate.json"
    out.write_text(json.dumps({"schema": "md-tier2-litpcba-agg/2", "aggregate_by_arm": agg}, indent=2) + "\n", encoding="utf-8")
    print("\n=== TIER-2 V2 10-TARGET AGGREGATE ===")
    for arm, m in agg.items():
        if not m["n_targets"]:
            print(f"  {arm:26s}: no complete targets")
            continue
        print(
            f"  {arm:26s}: auc={m['mean_roc_auc']:.4f} cAUC={m['mean_clean_roc_auc']:.4f} "
            f"ef1={m['mean_ef1']:.3f} cEF1={m['mean_clean_ef1']:.3f} ef5={m['mean_ef5']:.3f} cEF5={m['mean_clean_ef5']:.3f} "
            f"pains5={m['mean_pains_in_top5_pct']:.2%} |rMW|={m['mean_abs_mw_r']:.4f} |rcLogP|={m['mean_abs_clogp_r']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
