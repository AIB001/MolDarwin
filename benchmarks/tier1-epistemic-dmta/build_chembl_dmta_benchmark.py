#!/usr/bin/env python3
"""Build the frozen Tier-1 / Tier-4B Real Wet-Lab ChEMBL DMTA Replay Benchmark from Papyrus++.

Selects 20 high-quality real medicinal chemistry targets across 5 distinct protein classes
(4 targets per class), strictly split into:
  - 12 Sequential Evolution Targets (3 classes / balanced across families)
  - 8 Strictly Held-Out Blind Targets

Each target bundle contains 200-1000 real curated wet-lab compounds with:
  - Canonical RDKit SMILES, Murcko scaffold, QED, SA, MW, cLogP, TPSA, PAINS flag
  - Ground-truth wet-lab `pchembl_value_Mean` (hidden from solver; queried via budgeted assay oracle)
  - Deterministic weak-active starting seed (`pChEMBL` in [5.5, 6.3]) + top-5% hit threshold
  - SHA-256 sealed manifest
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import lzma
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import Descriptors, FilterCatalog, QED
from rdkit.Chem.Scaffolds import MurckoScaffold


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _classify_protein(raw_class: str) -> str:
    low = (raw_class or "").lower()
    if "kinase" in low:
        return "kinase"
    if "protease" in low:
        return "protease"
    if "7tm" in low or "gpcr" in low or "receptor->family a" in low or "membrane receptor" in low:
        return "gpcr"
    if "nuclear receptor" in low:
        return "nuclear_receptor"
    if "enzyme" in low or "epigenetic" in low or "phosphatase" in low or "transfer" in low or "oxidoreduct" in low or "ion channel" in low:
        return "enzyme_other"
    return "other"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build frozen 20-target Papyrus++ wet-lab DMTA replay benchmark.")
    parser.add_argument("--papyrus-dir", type=Path, default=Path("/data3/zx/mol-lab-vnext/datasets/papyrus"))
    parser.add_argument("--out-dir", type=Path, default=Path("/data3/zx/mol-lab-vnext/benchmarks/tier1-epistemic-dmta/chembl_dmta_v1"))
    parser.add_argument("--min-compounds", type=int, default=250)
    parser.add_argument("--max-compounds-per-target", type=int, default=800)
    parser.add_argument("--per-class", type=int, default=4)
    args = parser.parse_args()

    targets_xz = args.papyrus_dir / "targets.tsv.xz"
    data_xz = args.papyrus_dir / "papyrus_pp.tsv.xz"
    if not targets_xz.exists() or not data_xz.exists():
        raise FileNotFoundError(f"Missing Papyrus++ files in {args.papyrus_dir}")

    # 1. Load human target metadata
    target_meta: dict[str, dict[str, str]] = {}
    with lzma.open(targets_xz, "rt", encoding="utf-8", errors="ignore") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            tid = (row.get("target_id") or "").strip()
            org = (row.get("Organism") or "").lower()
            if not tid or "homo sapiens" not in org:
                continue
            cls = _classify_protein(row.get("Classification", ""))
            target_meta[tid] = {
                "target_id": tid,
                "hgnc_symbol": (row.get("HGNC_symbol") or tid).strip(),
                "classification": (row.get("Classification") or "").strip(),
                "bucket": cls,
            }

    # 2. Stream Papyrus++ high-quality wet-lab entries
    by_target: dict[str, list[tuple[str, float, str]]] = defaultdict(list)
    with lzma.open(data_xz, "rt", encoding="utf-8", errors="ignore") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            tid = (row.get("target_id") or "").strip()
            if tid not in target_meta:
                continue
            smi = (row.get("SMILES") or "").strip()
            val_s = (row.get("pchembl_value_Mean") or "").strip()
            if not smi or not val_s:
                continue
            try:
                pchembl = float(val_s)
            except ValueError:
                continue
            if not (3.5 <= pchembl <= 12.0):
                continue
            aid = (row.get("connectivity") or row.get("InChIKey") or smi)[:24]
            by_target[tid].append((smi, pchembl, aid))

    # 3. Pick 4 high-dynamic-range targets per class (5 classes = 20 targets)
    buckets = ["kinase", "protease", "gpcr", "nuclear_receptor", "enzyme_other"]
    selected: list[dict[str, Any]] = []
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(pains_params)

    for b in buckets:
        cands = []
        for tid, rows in by_target.items():
            if target_meta[tid]["bucket"] != b:
                continue
            if len(rows) < args.min_compounds:
                continue
            vals = [r[1] for r in rows]
            if max(vals) < 8.5 or min(vals) > 5.8:
                continue
            span = max(vals) - min(vals)
            # Prefer rich, diverse medchem series (300-1500 compounds, wide dynamic range)
            if 250 <= len(rows) <= 3000 and span >= 3.2:
                cands.append((span, len(rows), tid))
        cands.sort(reverse=True)
        chosen_tids = [t for _, _, t in cands[: args.per_class]]

        for rank_idx, tid in enumerate(chosen_tids):
            raw_rows = by_target[tid]
            # Deduplicate by canonical SMILES, keeping mean pChEMBL
            smi_map: dict[str, list[float]] = defaultdict(list)
            for smi, pval, _ in raw_rows:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    continue
                can = Chem.MolToSmiles(mol, canonical=True)
                smi_map[can].append(pval)

            items: list[dict[str, Any]] = []
            for can, pvals in sorted(smi_map.items()):
                mol = Chem.MolFromSmiles(can)
                if mol is None:
                    continue
                mw = Descriptors.MolWt(mol)
                if not (150.0 <= mw <= 700.0):
                    continue
                pmean = sum(pvals) / len(pvals)
                scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
                items.append(
                    {
                        "smiles": can,
                        "scaffold": scaf,
                        "pchembl": round(pmean, 4),
                        "mw": round(mw, 2),
                        "clogp": round(Descriptors.MolLogP(mol), 3),
                        "tpsa": round(Descriptors.TPSA(mol), 2),
                        "qed": round(QED.qed(mol), 4),
                        "pains": bool(pains_cat.HasMatch(mol)),
                    }
                )
            if len(items) < args.min_compounds:
                continue
            # Deterministic stratified subsample if > max_compounds_per_target
            items.sort(key=lambda x: (x["pchembl"], x["smiles"]))
            if len(items) > args.max_compounds_per_target:
                step = len(items) / args.max_compounds_per_target
                items = [items[int(i * step)] for i in range(args.max_compounds_per_target)]

            # Pick deterministic weak-active seed (pChEMBL closest to 5.8, PAINS-free)
            clean_seeds = [x for x in items if not x["pains"] and 5.3 <= x["pchembl"] <= 6.3]
            seed = min(clean_seeds or items, key=lambda x: abs(x["pchembl"] - 5.8))
            pvals_sorted = sorted(x["pchembl"] for x in items)
            top5_thr = pvals_sorted[int(0.95 * len(pvals_sorted))]
            n_scaffolds = len({x["scaffold"] for x in items if x["scaffold"]})

            split = "evolution_train" if rank_idx < 2 or (rank_idx == 2 and b in {"kinase", "protease"}) else "sealed_blind_holdout"
            t_file = args.out_dir / f"{tid}.json"
            bundle = {
                "schema": "md-chembl-dmta-target/1",
                "target_id": tid,
                "hgnc_symbol": target_meta[tid]["hgnc_symbol"],
                "bucket": b,
                "classification": target_meta[tid]["classification"],
                "split": split,
                "n_compounds": len(items),
                "n_scaffolds": n_scaffolds,
                "pchembl_min": pvals_sorted[0],
                "pchembl_max": pvals_sorted[-1],
                "top5_hit_threshold": round(top5_thr, 4),
                "seed_compound": seed,
                "compounds": items,
            }
            t_file.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
            selected.append(
                {
                    "target_id": tid,
                    "hgnc_symbol": target_meta[tid]["hgnc_symbol"],
                    "bucket": b,
                    "split": split,
                    "n_compounds": len(items),
                    "n_scaffolds": n_scaffolds,
                    "pchembl_range": [pvals_sorted[0], pvals_sorted[-1]],
                    "top5_hit_threshold": round(top5_thr, 4),
                    "file": t_file.name,
                    "sha256": _sha256_file(t_file),
                }
            )

    manifest = {
        "schema": "md-nmi-chembl-dmta-manifest/1",
        "frozen_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "source": "Papyrus++ 05.5 (Zenodo 7019874)",
        "total_targets": len(selected),
        "train_count": sum(1 for x in selected if x["split"] == "evolution_train"),
        "blind_count": sum(1 for x in selected if x["split"] == "sealed_blind_holdout"),
        "targets": selected,
    }
    mpath = args.out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "manifest": str(mpath), "total_targets": manifest["total_targets"], "train": manifest["train_count"], "blind": manifest["blind_count"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
