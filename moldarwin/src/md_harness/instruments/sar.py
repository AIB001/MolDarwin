"""``md-sar`` -- Isolated classifier validation and RDKit SAR feature-contrast CLI.

Subcommands:
  - ``validate``: executes a standalone Python classifier script inside an
    isolated temporary directory subprocess against active/inactive SMILES files,
    reporting recall, specificity, F1, balanced accuracy, MCC, edge-case safety,
    and held-out scaffold-split CV metrics (pure-Python stdlib fallback when
    RDKit is absent).
  - ``contrast``: active vs inactive physicochemical/pharmacophore contrast and
    Bemis-Murcko scaffold diversity summary (loads RDKit lazily).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ._common import (
    emit_json,
    missing_dependency_payload,
    parse_smiles_lines,
    try_import_rdkit,
)

# General medicinal-chemistry pharmacophore SMARTS primitives (lazy RDKit use only)
_PHARM_SMARTS: dict[str, tuple[str, ...]] = {
    "HBD": ("[!#6;!H0]",),
    "HBA": (
        "[$([O,S;H1;v2]-[!$(*=[O,N,P,S])])]",
        "[$([O,S;H0;v2])]",
        "[$([O,S;-])]",
        "[$([N;v3;!$(N-*=!@[O,N,P,S])])]",
        "[nH0,o,s;+0]",
    ),
    "Aromatic": ("a1aaaa1", "a1aaaaa1"),
    "Hydrophobe": ("[#6;+0;!$([#6]~[#7,#8,#9]);!$([#6]=[O,N,S])]",),
    "BasicN": ("[NX3,NX4+;!$(NC=O);!$(NS=O);!$(N=C-N);!$([n])]",),
    "Acidic": (
        "[CX3](=O)[OX2H1,OX1-]",
        "[SX4](=O)(=O)[OX2H1,OX1-]",
        "[PX4](=O)([OX2H1,OX1-])",
    ),
    "Carbonyl": ("[CX3]=[OX1]",),
    "Amide": ("[CX3](=[OX1])[NX3]",),
    "Sulfonyl": ("[SX4](=[OX1])(=[OX1])",),
    "Halogen": ("[F,Cl,Br,I]",),
    "FusedRing": ("[R2]",),
    "HeteroAromN": ("[nX2H0]",),
}

_PAIR_PHARM_FEATURES: tuple[str, ...] = (
    "HBD",
    "HBA",
    "Aromatic",
    "Hydrophobe",
    "BasicN",
    "Acidic",
    "Carbonyl",
    "Sulfonyl",
    "Halogen",
    "HeteroAromN",
)

_DIST_BINS: tuple[tuple[int, int, str], ...] = (
    (2, 3, "2-3"),
    (4, 5, "4-5"),
    (6, 7, "6-7"),
    (8, 10, "8-10"),
    (11, 14, "11-14"),
)

# Diverse approved small-molecule negative-control panel to catch over-permissive 2D rules
_GENERIC_DRUG_DECOYS: tuple[tuple[str, str], ...] = (
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
    ("acetaminophen", "CC(=O)Nc1ccc(O)cc1"),
    ("caffeine", "Cn1c(=O)c2c(ncn2C)n(C)c1=O"),
    ("metformin", "CN(C)C(=N)NC(=N)N"),
    ("naproxen", "COc1ccc2cc(C(C)C(=O)O)ccc2c1"),
    ("lidocaine", "CCN(CC)CC(=O)Nc1c(C)cccc1C"),
    ("procaine", "CCN(CC)CCOC(=O)c1ccc(N)cc1"),
    ("atenolol", "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1"),
    ("propranolol", "CC(C)NCC(O)COc1cccc2ccccc12"),
    ("fluoxetine", "CNCCC(Oc1ccc(C(F)(F)F)cc1)c1ccccc1"),
    ("omeprazole", "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1"),
    ("ciprofloxacin", "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O"),
    ("sulfamethoxazole", "Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1"),
    ("trimethoprim", "COc1cc(Cc2cnc(N)nc2N)cc(OC)c1OC"),
    ("furosemide", "NS(=O)(=O)c1cc(C(=O)O)c(NCc2ccco2)cc1Cl"),
    ("hydrochlorothiazide", "NS(=O)(=O)c1cc2c(cc1Cl)NCNS2(=O)=O"),
    ("diazepam", "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21"),
    ("carbamazepine", "NC(=O)N1c2ccccc2C=Cc2ccccc21"),
    ("warfarin", "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"),
    ("fluconazole", "OC(Cn1cncn1)(Cn1cncn1)c1ccc(F)cc1F"),
    ("metronidazole", "Cc1ncc([N+](=O)[O-])n1CCO"),
    ("isoniazid", "NNC(=O)c1ccncc1"),
    ("allopurinol", "O=c1[nH]cnc2[nH]ncc12"),
    ("salbutamol", "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1"),
    # Expanded diverse FDA-approved drugs (kinases, GPCRs, proteases, heterocycles, basic amines, nucleosides, ureas)
    ("imatinib", "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"),
    ("gefitinib", "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"),
    ("erlotinib", "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC"),
    ("sorafenib", "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"),
    ("sunitinib", "CCN(CC)CCNC(=O)c1c(C)[nH]c(/C=C2\\C(=O)Nc3ccc(F)cc32)c1C"),
    ("dasatinib", "Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N2CCN(CCO)CC2)n1"),
    ("celecoxib", "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1"),
    ("losartan", "CCCCc1nc(Cl)c(CO)n1Cc1ccc(-c2ccccc2-c2nnn[nH]2)cc1"),
    ("atorvastatin", "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CC[C@@H](O)C[C@@H](O)CC(=O)O"),
    ("sildenafil", "CCCc1nn(C)c2c(=O)[nH]c(-c3cc(S(=O)(=O)N4CCN(C)CC4)ccc3OCC)nc12"),
    ("clopidogrel", "COC(=O)[C@H](c1ccccc1Cl)N1CCc2sccc2C1"),
    ("sitagliptin", "N[C@@H](CC(=O)N1CCn2c(nnc2C(F)(F)F)C1)Cc1cc(F)c(F)cc1F"),
    ("rivaroxaban", "O=C(NC[C@H]1CN(c2ccc(N3CCOCC3=O)cc2)C(=O)O1)c1ccc(Cl)s1"),
    ("apixaban", "COc1ccc(-n2nc(C(N)=O)c3c2C(=O)N(c2ccc(N4CCCCC4=O)cc2)CC3)cc1"),
    ("haloperidol", "O=C(CCCN1CCC(O)(c2ccc(Cl)cc2)CC1)c1ccc(F)cc1"),
    ("clozapine", "CN1CCN(C2=Nc3cc(Cl)ccc3Nc3ccccc32)CC1"),
    ("olanzapine", "Cc1cc2c(s1)Nc1ccccc1N=C2N1CCN(C)CC1"),
    ("risperidone", "Cc1nc2n(c(=O)c1CCN1CCC(c3noc4cc(F)ccc34)CC1)CCCC2"),
    ("sertraline", "CN[C@H]1CC[C@@H](c2ccc(Cl)c(Cl)c2)c2ccccc21"),
    ("venlafaxine", "COc1ccc(C(CN(C)C)C2(O)CCCCC2)cc1"),
    ("duloxetine", "CNCC[C@H](Oc1cccc2ccccc12)c1cccs1"),
    ("amitriptyline", "CN(C)CCC=C1c2ccccc2CCc2ccccc21"),
    ("diphenhydramine", "CN(C)CCOC(c1ccccc1)c1ccccc1"),
    ("cetirizine", "O=C(O)COCCN1CCN(C(c2ccccc2)c2ccc(Cl)cc2)CC1"),
    ("loratadine", "CCOC(=O)N1CCC(=C2c3ccc(Cl)cc3CCc3cccnc32)CC1"),
    ("acyclovir", "Nc1nc2c(ncn2COCCO)c(=O)[nH]1"),
    ("zidovudine", "Cc1cn([C@H]2C[C@H](N=[N+]=[N-])[C@@H](CO)O2)c(=O)[nH]c1=O"),
    ("lamivudine", "Nc1ccn([C@@H]2CS[C@H](CO)O2)c(=O)n1"),
    ("ribavirin", "NC(=O)c1ncn([C@@H]2O[C@H](CO)[C@@H](O)[C@H]2O)n1"),
    ("methotrexate", "CN(Cc1cnc2nc(N)nc(N)c2n1)c1ccc(C(=O)N[C@@H](CCC(=O)O)C(=O)O)cc1"),
    ("tamoxifen", "CC/C(=C(\\c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1"),
    ("raloxifene", "O=C(c1ccc(OCCN2CCCCC2)cc1)c1c(-c2ccc(O)cc2)sc2cc(O)ccc12"),
    ("bicalutamide", "CC(O)(CS(=O)(=O)c1ccc(F)cc1)C(=O)Nc1ccc(C#N)c(C(F)(F)F)c1"),
    ("captopril", "C[C@H](CS)C(=O)N1CCC[C@H]1C(=O)O"),
    ("enalapril", "CCOC(=O)[C@H](CCc1ccccc1)N[C@@H](C)C(=O)N1CCC[C@H]1C(=O)O"),
    ("amlodipine", "CCOC(=O)C1=C(COCCN)NC(C)=C(C(=O)OC)C1c1ccccc1Cl"),
    ("verapamil", "COc1ccc(CCN(C)CCCC(C#N)(c2ccc(OC)c(OC)c2)C(C)C)cc1OC"),
    ("diltiazem", "COc1ccc([C@@H]2Sc3ccccc3N(CCN(C)C)C(=O)[C@@H]2OC(C)=O)cc1"),
    ("piroxicam", "CN1C(=C(O)c2ccccc2S1(=O)=O)C(=O)Nc1ccccn1"),
    ("indomethacin", "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1"),
)

_ISOLATED_RUNNER_SCRIPT = r'''
import importlib.util
import json
import sys
from pathlib import Path

payload = json.loads(sys.stdin.read())
sol_path = Path(payload["solution"])
fn_name = payload["fn_name"]
actives = payload["actives"]
inactives = payload["inactives"]
decoys = payload.get("decoys", [])
perturbed = payload.get("perturbed_actives", [])
edge_inputs = payload["edge_inputs"]

spec = importlib.util.spec_from_file_location("md_sar_candidate", str(sol_path))
if spec is None or spec.loader is None:
    print(json.dumps({"ok": False, "error": "LOAD_FAILED", "detail": f"Cannot load {sol_path}"}))
    sys.exit(0)

mod = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(mod)
except Exception as exc:
    print(json.dumps({"ok": False, "error": "IMPORT_ERROR", "detail": f"{type(exc).__name__}: {exc}"}))
    sys.exit(0)

fn = getattr(mod, fn_name, None)
if not callable(fn):
    print(json.dumps({"ok": False, "error": "MISSING_FUNCTION", "detail": f"Callable '{fn_name}' not found"}))
    sys.exit(0)

def _run_list(items):
    preds = []
    errors = []
    for idx, smi in enumerate(items):
        try:
            raw = fn(smi)
            preds.append(bool(raw))
        except Exception as exc:
            preds.append(None)
            errors.append({"index": idx, "smiles": smi, "error": f"{type(exc).__name__}: {exc}"})
    return preds, errors

act_preds, act_errs = _run_list(actives)
inact_preds, inact_errs = _run_list(inactives)
decoy_preds, decoy_errs = _run_list([s for _, s in decoys]) if decoys else ([], [])
pert_preds, pert_errs = _run_list([s for _, s in perturbed]) if perturbed else ([], [])

edge_results = []
for label, smi in edge_inputs:
    try:
        val = fn(smi)
        edge_results.append({"case": label, "input": smi, "crashed": False, "prediction": bool(val)})
    except Exception as exc:
        edge_results.append({"case": label, "input": smi, "crashed": True, "error": f"{type(exc).__name__}: {exc}"})

print(json.dumps({
    "ok": True,
    "active_preds": act_preds,
    "inactive_preds": inact_preds,
    "decoy_preds": decoy_preds,
    "perturbed_preds": pert_preds,
    "active_errors": act_errs,
    "inactive_errors": inact_errs,
    "decoy_errors": decoy_errs,
    "perturbed_errors": pert_errs,
    "edge_cases": edge_results,
}))
'''


def _pure_python_scaffold_key(smiles: str) -> str:
    """Deterministic pure-Python fallback scaffold key when RDKit is unavailable.

    Extracts the ring-system core token (strips stereochemistry, charges, and
    simple terminal branch substituents) so related analogs cluster together.
    """
    s = smiles.split(".")[0].strip()
    if not s:
        return "EMPTY"
    # Remove stereochemistry markers and explicit brackets around simple atoms
    s = re.sub(r"[/\\@]", "", s)
    # Remove simple single-atom / short terminal parenthesized branches like (F), (Cl), (C), (O), (=O), (OC)
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\((?:=?[A-Za-z][a-z]?(?:[A-Za-z][a-z]?)?)\)", "", s)
    # If ring digits exist, keep span from first ring-opening atom to last ring-closing digit
    ring_digits = [m.start() for m in re.finditer(r"[0-9]", s)]
    if len(ring_digits) >= 2:
        start = max(0, ring_digits[0] - 1)
        end = ring_digits[-1] + 1
        core = s[start:end]
        if core:
            return core
    return s


def _safe_murcko_smiles(rdk: dict[str, Any], smiles: str) -> str:
    chem = rdk["Chem"]
    murcko = rdk["MurckoScaffold"]
    mol = chem.MolFromSmiles(smiles)
    if mol is None:
        return _pure_python_scaffold_key(smiles)
    frags = chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if frags:
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    try:
        scaf = murcko.GetScaffoldForMol(mol)
    except Exception:
        rw = chem.RWMol(mol)
        while True:
            drop = [a.GetIdx() for a in rw.GetAtoms() if not a.IsInRing() and a.GetDegree() <= 1]
            if not drop:
                break
            for idx in sorted(drop, reverse=True):
                rw.RemoveAtom(idx)
        scaf = rw.GetMol()
        with contextlib.suppress(Exception):
            chem.SanitizeMol(scaf)
    smi = chem.MolToSmiles(scaf, canonical=True) if scaf is not None and scaf.GetNumAtoms() > 0 else ""
    return smi or "ACYCLIC"


def _assign_scaffolds(
    rows: list[tuple[str, str | None]],
) -> tuple[list[str], str]:
    """Assign scaffold IDs using input column, RDKit Murcko, or pure-Python skeleton."""
    if rows and all(scaf is not None for _, scaf in rows):
        return [str(scaf) for _, scaf in rows], "input_column"
    rdk = try_import_rdkit()
    if rdk is not None:
        return [_safe_murcko_smiles(rdk, smi) for smi, _ in rows], "rdkit_murcko"
    return [_pure_python_scaffold_key(smi) for smi, _ in rows], "pure_python_skeleton"


def _classification_metrics(
    labels: list[bool],
    preds: list[bool | None],
) -> dict[str, Any]:
    tp = fp = tn = fn = errors = 0
    for y_true, y_pred in zip(labels, preds, strict=True):
        if y_pred is None:
            errors += 1
            # Treat crashed predictions as incorrect for conservative recall/specificity
            if y_true:
                fn += 1
            else:
                fp += 1
        elif y_true and y_pred:
            tp += 1
        elif y_true and not y_pred:
            fn += 1
        elif not y_true and y_pred:
            fp += 1
        else:
            tn += 1

    n_pos = tp + fn
    n_neg = tn + fp
    recall = tp / n_pos if n_pos > 0 else None
    specificity = tn / n_neg if n_neg > 0 else None
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    if recall is not None and precision is not None and (recall + precision) > 0:
        f1 = 2.0 * recall * precision / (recall + precision)
    elif n_pos > 0:
        f1 = 0.0
    else:
        f1 = None
    if recall is not None and specificity is not None:
        bal_acc = 0.5 * (recall + specificity)
    else:
        bal_acc = None
    total = n_pos + n_neg
    acc = (tp + tn) / total if total > 0 else None
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0 else 0.0

    def _r(v: float | None) -> float | None:
        return None if v is None else round(v, 4)

    return {
        "n_actives": n_pos,
        "n_inactives": n_neg,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "error_count": errors,
        "recall": _r(recall),
        "specificity": _r(specificity),
        "precision": _r(precision),
        "f1": _r(f1),
        "balanced_accuracy": _r(bal_acc),
        "accuracy": _r(acc),
        "mcc": round(mcc, 4),
    }


def _compute_scaffold_cv(
    labels: list[bool],
    preds: list[bool | None],
    scaffolds: list[str],
    *,
    n_folds: int = 5,
) -> dict[str, Any]:
    """Compute leave-one-scaffold-out and k-fold scaffold-grouped held-out metrics."""
    by_scaf: dict[str, list[int]] = defaultdict(list)
    for idx, sc in enumerate(scaffolds):
        by_scaf[sc].append(idx)

    loso_folds: list[dict[str, Any]] = []
    for sc in sorted(by_scaf, key=lambda k: (-len(by_scaf[k]), k)):
        idxs = by_scaf[sc]
        m = _classification_metrics([labels[i] for i in idxs], [preds[i] for i in idxs])
        loso_folds.append({"scaffold": sc, "size": len(idxs), **m})

    # Balanced k-fold grouped scaffold split (each scaffold assigned atomically to 1 fold)
    k = min(max(2, n_folds), len(by_scaf)) if len(by_scaf) >= 2 else 1
    fold_bins: list[list[int]] = [[] for _ in range(k)]
    fold_scafs: list[list[str]] = [[] for _ in range(k)]
    for sc in sorted(by_scaf, key=lambda key: (-len(by_scaf[key]), key)):
        target_bin = min(range(k), key=lambda b: (len(fold_bins[b]), b))
        fold_bins[target_bin].extend(by_scaf[sc])
        fold_scafs[target_bin].append(sc)

    grouped_folds: list[dict[str, Any]] = []
    for f_idx, idxs in enumerate(fold_bins):
        m = _classification_metrics([labels[i] for i in idxs], [preds[i] for i in idxs])
        grouped_folds.append(
            {
                "fold": f_idx + 1,
                "scaffolds": fold_scafs[f_idx],
                "size": len(idxs),
                **m,
            }
        )

    def _mean_min(items: list[dict[str, Any]], key: str) -> tuple[float | None, float | None]:
        vals = [it[key] for it in items if it[key] is not None]
        if not vals:
            return None, None
        return round(sum(vals) / len(vals), 4), round(min(vals), 4)

    loso_rec_mean, loso_rec_min = _mean_min(loso_folds, "recall")
    loso_spec_mean, loso_spec_min = _mean_min(loso_folds, "specificity")
    loso_ba_mean, loso_ba_min = _mean_min(loso_folds, "balanced_accuracy")
    loso_f1_mean, loso_f1_min = _mean_min(loso_folds, "f1")

    kf_rec_mean, kf_rec_min = _mean_min(grouped_folds, "recall")
    kf_spec_mean, kf_spec_min = _mean_min(grouped_folds, "specificity")
    kf_ba_mean, kf_ba_min = _mean_min(grouped_folds, "balanced_accuracy")
    kf_f1_mean, kf_f1_min = _mean_min(grouped_folds, "f1")

    return {
        "n_scaffolds": len(by_scaf),
        "note": "Static rule re-scoring (not refitted out-of-fold); compare against md-sar benchmark true refitted LOSO CV before trusting high training accuracy.",
        "leave_one_scaffold_out": {
            "n_folds": len(loso_folds),
            "mean_recall": loso_rec_mean,
            "min_recall": loso_rec_min,
            "mean_specificity": loso_spec_mean,
            "min_specificity": loso_spec_min,
            "mean_f1": loso_f1_mean,
            "min_f1": loso_f1_min,
            "mean_balanced_accuracy": loso_ba_mean,
            "min_balanced_accuracy": loso_ba_min,
            "per_scaffold": loso_folds[:25],
        },
        "grouped_kfold": {
            "k": k,
            "mean_recall": kf_rec_mean,
            "min_recall": kf_rec_min,
            "mean_specificity": kf_spec_mean,
            "min_specificity": kf_spec_min,
            "mean_f1": kf_f1_mean,
            "min_f1": kf_f1_min,
            "mean_balanced_accuracy": kf_ba_mean,
            "min_balanced_accuracy": kf_ba_min,
            "folds": grouped_folds,
        },
    }


def _generate_perturbed_actives(
    rdk: dict[str, Any] | None,
    act_smiles: list[str],
    *,
    max_parents: int = 30,
) -> list[tuple[str, str]]:
    """Generate gentle peripheral-substituent active analogs to detect brittle over-conjunctive rules."""
    if rdk is None:
        return []
    chem = rdk["Chem"]
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw_smi in act_smiles[:max_parents]:
        mol = chem.MolFromSmiles(raw_smi)
        if mol is None:
            continue
        frags = chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if frags:
            mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
        parent_can = chem.MolToSmiles(mol, canonical=True)
        seen.add(parent_can)

        # 1. Strip all terminal halogens on one halogen-bearing substituent/ring (catches -CF3 / aryl-Cl overfit)
        hal_idxs = [
            atom.GetIdx()
            for atom in mol.GetAtoms()
            if atom.GetAtomicNum() in (9, 17, 35, 53) and atom.GetDegree() == 1
        ]
        if hal_idxs:
            rw = chem.RWMol(mol)
            for idx_h in sorted(hal_idxs, reverse=True):
                rw.RemoveAtom(idx_h)
            try:
                m2 = rw.GetMol()
                chem.SanitizeMol(m2)
                can = chem.MolToSmiles(m2, canonical=True)
                if can not in seen:
                    seen.add(can)
                    out.append(("strip_halogens", can))
            except Exception:
                pass

        # 2. Add a benign peripheral -OH on an unsubstituted C-H (tests brittle HBD upper cutoffs)
        ch_candidates = [
            a.GetIdx()
            for a in mol.GetAtoms()
            if a.GetAtomicNum() == 6 and a.GetTotalNumHs() >= 1 and a.GetIsAromatic()
        ] or [
            a.GetIdx()
            for a in mol.GetAtoms()
            if a.GetAtomicNum() == 6 and a.GetTotalNumHs() >= 2
        ]
        for target_idx in ch_candidates[:2]:
            rw = chem.RWMol(mol)
            new_o = rw.AddAtom(chem.Atom(8))
            rw.AddBond(target_idx, new_o, chem.BondType.SINGLE)
            try:
                m2 = rw.GetMol()
                chem.SanitizeMol(m2)
                can = chem.MolToSmiles(m2, canonical=True)
                if can not in seen:
                    seen.add(can)
                    out.append(("add_peripheral_oh", can))
                    break
            except Exception:
                continue

        # 3. Swap one unsubstituted aromatic cH -> pyridine n (tests rigid exact-phenyl SMARTS memorization)
        arom_ch = [
            a.GetIdx()
            for a in mol.GetAtoms()
            if a.GetAtomicNum() == 6 and a.GetIsAromatic() and a.GetTotalNumHs() >= 1 and a.GetDegree() == 2
        ]
        for target_idx in arom_ch[:2]:
            rw = chem.RWMol(mol)
            rw.GetAtomWithIdx(target_idx).SetAtomicNum(7)
            try:
                m2 = rw.GetMol()
                chem.SanitizeMol(m2)
                can = chem.MolToSmiles(m2, canonical=True)
                if can not in seen:
                    seen.add(can)
                    out.append(("aryl_ch_to_n", can))
                    break
            except Exception:
                continue

        # 4. N-methylate an aliphatic non-amide basic amine (catches overly rigid H2/H1 SMARTS degree locks)
        basic_n = []
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() != 7 or atom.GetIsAromatic() or atom.GetTotalNumHs() < 1:
                continue
            nbrs = atom.GetNeighbors()
            is_amide_or_aryl = any(
                nb.GetIsAromatic()
                or (
                    nb.GetAtomicNum() in (6, 16, 15)
                    and any(
                        b.GetBondTypeAsDouble() >= 2.0 and b.GetOtherAtom(nb).GetAtomicNum() in (7, 8, 16)
                        for b in nb.GetBonds()
                    )
                )
                for nb in nbrs
            )
            if not is_amide_or_aryl:
                basic_n.append(atom.GetIdx())
        for target_idx in basic_n[:1]:
            rw = chem.RWMol(mol)
            new_c = rw.AddAtom(chem.Atom(6))
            rw.AddBond(target_idx, new_c, chem.BondType.SINGLE)
            try:
                m2 = rw.GetMol()
                chem.SanitizeMol(m2)
                can = chem.MolToSmiles(m2, canonical=True)
                if can not in seen:
                    seen.add(can)
                    out.append(("n_methylate_basic_amine", can))
            except Exception:
                pass
    return out


def validate_classifier(
    solution_path: str | Path,
    actives_path: str | Path,
    inactives_path: str | Path,
    *,
    fn_name: str = "predict",
    timeout: float = 15.0,
    cv_folds: int = 5,
    decoy_check: bool = True,
) -> dict[str, Any]:
    """Execute a standalone classifier in an isolated tempdir subprocess and score it."""
    sol = Path(solution_path).resolve()
    if not sol.is_file():
        raise FileNotFoundError(f"Solution file not found: {sol}")

    act_rows = parse_smiles_lines(actives_path)
    inact_rows = parse_smiles_lines(inactives_path)
    if not act_rows and not inact_rows:
        raise ValueError("Both actives and inactives files are empty.")

    all_rows = act_rows + inact_rows
    act_smiles = [s for s, _ in act_rows]
    inact_smiles = [s for s, _ in inact_rows]
    act_set = set(act_smiles)
    rdk_opt = try_import_rdkit()
    if rdk_opt is not None:
        chem_d = rdk_opt["Chem"]
        for s in act_smiles:
            m = chem_d.MolFromSmiles(s)
            if m is not None:
                act_set.add(chem_d.MolToSmiles(m, canonical=True))
    decoy_items: list[tuple[str, str]] = []
    if decoy_check:
        for dname, dsmi in _GENERIC_DRUG_DECOYS:
            dkey = dsmi
            if rdk_opt is not None:
                dm = rdk_opt["Chem"].MolFromSmiles(dsmi)
                if dm is not None:
                    dkey = rdk_opt["Chem"].MolToSmiles(dm, canonical=True)
            if dsmi not in act_set and dkey not in act_set:
                decoy_items.append((dname, dsmi))
    perturbed_items = _generate_perturbed_actives(rdk_opt, act_smiles)

    edge_inputs = [
        ("empty_string", ""),
        ("invalid_smiles", "not_a_valid_smiles_$$$"),
    ]

    with tempfile.TemporaryDirectory(prefix="md_sar_isolated_") as tmpd:
        tmp = Path(tmpd)
        copied_sol = tmp / "solution_under_test.py"
        shutil.copy2(sol, copied_sol)
        runner = tmp / "_isolated_runner.py"
        runner.write_text(_ISOLATED_RUNNER_SCRIPT, encoding="utf-8")

        # Sanitized environment: strip PYTHONPATH so workspace modules cannot leak
        clean_env: dict[str, str] = {"PYTHONDONTWRITEBYTECODE": "1"}
        for key in ("PATH", "HOME", "TMPDIR", "TEMP", "TMP", "VIRTUAL_ENV", "CONDA_PREFIX", "LANG", "LC_ALL"):
            if key in os.environ:
                clean_env[key] = os.environ[key]

        stdin_payload = json.dumps(
            {
                "solution": str(copied_sol),
                "fn_name": fn_name,
                "actives": act_smiles,
                "inactives": inact_smiles,
                "decoys": decoy_items,
                "perturbed_actives": perturbed_items,
                "edge_inputs": edge_inputs,
            }
        )
        try:
            proc = subprocess.run(
                [sys.executable, str(runner)],
                input=stdin_payload,
                cwd=str(tmp),
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "error": "SUBPROCESS_TIMEOUT",
                "detail": f"Isolated classifier execution exceeded {timeout}s timeout.",
            }

        if proc.returncode != 0:
            return {
                "ok": False,
                "error": "SUBPROCESS_FAILED",
                "returncode": proc.returncode,
                "stderr": proc.stderr.strip()[-1000:],
            }
        stdout_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if not stdout_lines:
            return {
                "ok": False,
                "error": "EMPTY_SUBPROCESS_OUTPUT",
                "stderr": proc.stderr.strip()[-1000:],
            }
        sub_out = json.loads(stdout_lines[-1])
        if not sub_out.get("ok"):
            return {
                "ok": False,
                "error": sub_out.get("error", "EXECUTION_ERROR"),
                "detail": sub_out.get("detail", ""),
            }

    act_preds: list[bool | None] = sub_out["active_preds"]
    inact_preds: list[bool | None] = sub_out["inactive_preds"]
    labels = [True] * len(act_smiles) + [False] * len(inact_smiles)
    preds = act_preds + inact_preds

    metrics = _classification_metrics(labels, preds)
    scaffolds, scaffold_method = _assign_scaffolds(all_rows)
    scaffold_cv = _compute_scaffold_cv(labels, preds, scaffolds, n_folds=cv_folds)

    decoy_summary: dict[str, Any] | None = None
    if decoy_check and decoy_items:
        dpreds: list[bool | None] = sub_out.get("decoy_preds", [])
        flagged = [
            decoy_items[i][0]
            for i, p in enumerate(dpreds)
            if p is True and i < len(decoy_items)
        ]
        fp_n = len(flagged)
        n_dec = len(decoy_items)
        fp_rate = fp_n / n_dec if n_dec > 0 else 0.0
        decoy_summary = {
            "n_decoys": n_dec,
            "false_positives": fp_n,
            "decoy_fp_rate": round(fp_rate, 4),
            "decoy_specificity": round(1.0 - fp_rate, 4),
            "flagged_decoys": flagged[:15],
            "note": "0.05-0.25 decoy FP rate is normal for generalizable 2D pharmacophore rules; avoid over-tightening to 0.0 at the cost of recall.",
        }

    pert_summary: dict[str, Any] | None = None
    if perturbed_items:
        ppreds: list[bool | None] = sub_out.get("perturbed_preds", [])
        by_edit_hits: dict[str, list[bool]] = defaultdict(list)
        all_hits: list[bool] = []
        for (edit_type, _), pred in zip(perturbed_items, ppreds, strict=False):
            hit = pred is True
            by_edit_hits[edit_type].append(hit)
            all_hits.append(hit)
        p_rec = sum(all_hits) / len(all_hits) if all_hits else 0.0
        by_edit_stats = {
            et: {"n": len(vals), "recall": round(sum(vals) / len(vals), 4)}
            for et, vals in sorted(by_edit_hits.items())
        }
        weak_edits = [
            f"{et}={st['recall']}"
            for et, st in by_edit_stats.items()
            if st["n"] >= 3 and st["recall"] < 0.80
        ]
        overfit_warn = None
        if (metrics.get("recall") or 0.0) >= 0.85 and (p_rec < 0.85 or weak_edits):
            detail = f" (weak edits: {', '.join(weak_edits)})" if weak_edits else ""
            overfit_warn = (
                f"BRITTLE_RULE_WARNING: train recall={metrics['recall']} drops to "
                f"perturbation_recall={round(p_rec, 3)}{detail} under gentle bioisosteric/peripheral edits; "
                "generalize non-essential SMARTS locks (e.g. amine H-count, exact ring size r6, or fixed linker length)."
            )
        pert_summary = {
            "n_perturbed": len(all_hits),
            "perturbation_recall": round(p_rec, 4),
            "by_edit_type": by_edit_stats,
            "overfit_warning": overfit_warn,
        }

    missed_actives = [i for i, p in enumerate(act_preds) if p is not True][:10]
    fp_inactives = [i for i, p in enumerate(inact_preds) if p is True][:10]

    return {
        "ok": True,
        "schema": "md-sar-validate/1",
        "solution": str(sol),
        "fn_name": fn_name,
        "isolated_execution": True,
        "scaffold_method": scaffold_method,
        "metrics": metrics,
        "scaffold_cv": scaffold_cv,
        "decoy_check": decoy_summary,
        "perturbation_stress": pert_summary,
        "missed_active_indices": missed_actives,
        "false_positive_inactive_indices": fp_inactives,
        "edge_cases": sub_out.get("edge_cases", []),
        "errors": (sub_out.get("active_errors", []) + sub_out.get("inactive_errors", []))[:20],
    }


def _roc_auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    wins = 0.0
    for pv in pos:
        for nv in neg:
            if pv > nv:
                wins += 1.0
            elif pv == nv:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def _cohens_d(a: list[float], b: list[float]) -> float | None:
    if len(a) < 2 or len(b) < 2:
        return None
    ma = statistics.mean(a)
    mb = statistics.mean(b)
    va = statistics.variance(a)
    vb = statistics.variance(b)
    pooled = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / max(len(a) + len(b) - 2, 1))
    if pooled <= 1e-12:
        return 0.0
    return round((ma - mb) / pooled, 4)


def contrast_sar_panel(
    actives_path: str | Path,
    inactives_path: str | Path,
) -> dict[str, Any]:
    """Compute RDKit active vs inactive descriptor/pharmacophore contrast and scaffold diversity."""
    rdk = try_import_rdkit()
    if rdk is None:
        return missing_dependency_payload(
            package="rdkit",
            command="md-sar contrast",
            detail="RDKit is required for SMARTS pharmacophore and physicochemical SAR contrast.",
        )

    chem = rdk["Chem"]
    desc = rdk["Descriptors"]
    rdmd = rdk["rdMolDescriptors"]

    compiled = {
        name: [q for q in (chem.MolFromSmarts(s) for s in smarts) if q is not None]
        for name, smarts in _PHARM_SMARTS.items()
    }

    def _featurize(rows: list[tuple[str, str | None]]) -> tuple[list[dict[str, Any]], int]:
        out: list[dict[str, Any]] = []
        invalid = 0
        seen: set[str] = set()
        for smi, _ in rows:
            mol = chem.MolFromSmiles(smi)
            if mol is None:
                invalid += 1
                continue
            frags = chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
            if frags:
                mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
            can = chem.MolToSmiles(mol, canonical=True)
            if can in seen:
                continue
            seen.add(can)
            scaf = _safe_murcko_smiles(rdk, can)
            dvals = {
                "MW": float(desc.MolWt(mol)),
                "cLogP": float(desc.MolLogP(mol)),
                "TPSA": float(rdmd.CalcTPSA(mol)),
                "HBD": float(rdmd.CalcNumHBD(mol)),
                "HBA": float(rdmd.CalcNumHBA(mol)),
                "RotBonds": float(rdmd.CalcNumRotatableBonds(mol)),
                "HeavyAtoms": float(mol.GetNumHeavyAtoms()),
                "AromaticRings": float(rdmd.CalcNumAromaticRings(mol)),
                "RingCount": float(rdmd.CalcNumRings(mol)),
                "Fsp3": float(rdmd.CalcFractionCSP3(mol)),
                "QED": float(desc.qed(mol)),
            }
            pcounts: dict[str, int] = {}
            feat_anchors: dict[str, set[int]] = {}
            for pname, queries in compiled.items():
                anchors: set[int] = set()
                for q in queries:
                    for m in mol.GetSubstructMatches(q):
                        anchors.add(m[0])
                pcounts[pname] = len(anchors)
                if pname in _PAIR_PHARM_FEATURES and anchors:
                    feat_anchors[pname] = anchors

            # 2D topological pharmacophore feature-pair distance bins (scaffold-agnostic)
            pair_bins: set[tuple[str, str, str]] = set()
            if feat_anchors:
                dmat = chem.GetDistanceMatrix(mol)
                present_feats = sorted(feat_anchors)
                for i_f, fa in enumerate(present_feats):
                    atoms_a = feat_anchors[fa]
                    for fb in present_feats[i_f:]:
                        atoms_b = feat_anchors[fb]
                        for ua in atoms_a:
                            for ub in atoms_b:
                                if ua == ub:
                                    continue
                                dist_b = int(dmat[ua][ub])
                                for lo, hi, blabel in _DIST_BINS:
                                    if lo <= dist_b <= hi:
                                        pair_bins.add((fa, fb, blabel))
                                        break

            out.append(
                {
                    "smiles": can,
                    "scaffold": scaf,
                    "desc": dvals,
                    "pharm": pcounts,
                    "pharm_pairs": pair_bins,
                }
            )
        return out, invalid

    act_data, act_inv = _featurize(parse_smiles_lines(actives_path))
    inact_data, inact_inv = _featurize(parse_smiles_lines(inactives_path))
    if not act_data or not inact_data:
        raise ValueError("Need at least one valid active and one valid inactive SMILES.")

    act_scafs = Counter(r["scaffold"] for r in act_data)
    inact_scafs = Counter(r["scaffold"] for r in inact_data)
    shared_scafs = sorted(set(act_scafs) & set(inact_scafs))

    desc_contrast: dict[str, dict[str, Any]] = {}
    for dname in act_data[0]["desc"]:
        av = [r["desc"][dname] for r in act_data]
        iv = [r["desc"][dname] for r in inact_data]
        desc_contrast[dname] = {
            "active_mean": round(statistics.mean(av), 3),
            "active_median": round(statistics.median(av), 3),
            "active_min": round(min(av), 3),
            "active_max": round(max(av), 3),
            "inactive_mean": round(statistics.mean(iv), 3),
            "inactive_median": round(statistics.median(iv), 3),
            "inactive_min": round(min(iv), 3),
            "inactive_max": round(max(iv), 3),
            "delta_mean": round(statistics.mean(av) - statistics.mean(iv), 3),
            "cohens_d": _cohens_d(av, iv),
            "roc_auc": _roc_auc(av, iv),
        }

    pharm_contrast: list[dict[str, Any]] = []
    for pname in _PHARM_SMARTS:
        ac = [r["pharm"][pname] for r in act_data]
        ic = [r["pharm"][pname] for r in inact_data]
        act_prev = sum(1 for v in ac if v > 0) / len(ac)
        inact_prev = sum(1 for v in ic if v > 0) / len(ic)
        enrichment = (act_prev + 0.01) / (inact_prev + 0.01)
        pharm_contrast.append(
            {
                "feature": pname,
                "active_mean_count": round(statistics.mean(ac), 3),
                "inactive_mean_count": round(statistics.mean(ic), 3),
                "active_prevalence": round(act_prev, 4),
                "inactive_prevalence": round(inact_prev, 4),
                "prevalence_enrichment": round(enrichment, 3),
                "roc_auc": _roc_auc([float(v) for v in ac], [float(v) for v in ic]),
            }
        )
    pharm_contrast.sort(key=lambda item: -abs(item["active_prevalence"] - item["inactive_prevalence"]))

    # 2D topological pharmacophore feature-pair contrast across actives vs inactives
    all_pairs: set[tuple[str, str, str]] = set()
    for r in act_data:
        all_pairs.update(r["pharm_pairs"])
    for r in inact_data:
        all_pairs.update(r["pharm_pairs"])

    pair_contrast: list[dict[str, Any]] = []
    n_act = len(act_data)
    n_inact = len(inact_data)
    for fa, fb, blabel in sorted(all_pairs):
        a_hit = sum(1 for r in act_data if (fa, fb, blabel) in r["pharm_pairs"])
        i_hit = sum(1 for r in inact_data if (fa, fb, blabel) in r["pharm_pairs"])
        a_prev = a_hit / n_act
        i_prev = i_hit / n_inact
        delta = a_prev - i_prev
        if abs(delta) < 0.10:
            continue
        enr = (a_prev + 0.01) / (i_prev + 0.01)
        pair_contrast.append(
            {
                "pair": f"{fa}--{fb}",
                "bond_distance_bin": blabel,
                "active_prevalence": round(a_prev, 4),
                "inactive_prevalence": round(i_prev, 4),
                "delta_prevalence": round(delta, 4),
                "prevalence_enrichment": round(enr, 3),
                "direction": "active_enriched" if delta >= 0 else "inactive_enriched",
            }
        )
    pair_contrast.sort(
        key=lambda item: (-abs(item["delta_prevalence"]), -item["active_prevalence"], item["pair"])
    )

    return {
        "ok": True,
        "schema": "md-sar-contrast/1",
        "counts": {
            "unique_valid_actives": len(act_data),
            "unique_valid_inactives": len(inact_data),
            "invalid_actives": act_inv,
            "invalid_inactives": inact_inv,
        },
        "scaffold_diversity": {
            "unique_active_scaffolds": len(act_scafs),
            "unique_inactive_scaffolds": len(inact_scafs),
            "active_scaffold_diversity_ratio": round(len(act_scafs) / len(act_data), 4),
            "inactive_scaffold_diversity_ratio": round(len(inact_scafs) / len(inact_data), 4),
            "shared_scaffold_count": len(shared_scafs),
            "shared_scaffolds": shared_scafs[:20],
            "top_active_scaffolds": [{"scaffold": s, "count": c} for s, c in act_scafs.most_common(10)],
            "top_inactive_scaffolds": [{"scaffold": s, "count": c} for s, c in inact_scafs.most_common(10)],
        },
        "descriptor_contrast": desc_contrast,
        "pharmacophore_contrast": pharm_contrast,
        "pharmacophore_pair_contrast": pair_contrast[:25],
    }


def _top_k_mean_sim(
    ds_mod: Any,
    query_fp: Any,
    ref_fps: list[Any],
    *,
    k: int = 3,
) -> float:
    if not ref_fps:
        return 0.0
    sims = sorted((float(ds_mod.TanimotoSimilarity(query_fp, rfp)) for rfp in ref_fps), reverse=True)
    top = sims[: max(1, min(k, len(sims)))]
    return sum(top) / len(top)


def _calibrate_oof_threshold(
    labels: list[bool],
    scores: list[float],
    *,
    decoy_scores: list[float] | None = None,
    min_decoy_specificity: float = 0.85,
) -> dict[str, Any]:
    """Select threshold maximizing min(recall, specificity) on OOF scores, respecting decoy specificity gate."""
    pos_scores = [s for y, s in zip(labels, scores, strict=True) if y]
    neg_scores = [s for y, s in zip(labels, scores, strict=True) if not y]
    auc = _roc_auc(pos_scores, neg_scores)

    uniq = sorted(set(scores))
    if not uniq:
        return {
            "threshold": 0.0,
            "oof_roc_auc": auc,
            "oof_recall": 0.0,
            "oof_specificity": 0.0,
            "oof_balanced_accuracy": 0.0,
            "oof_min_rec_spec": 0.0,
        }
    cands = [uniq[0] - 1e-6]
    for i in range(len(uniq) - 1):
        cands.append(0.5 * (uniq[i] + uniq[i + 1]))
    cands.append(uniq[-1] + 1e-6)

    n_pos = max(len(pos_scores), 1)
    n_neg = max(len(neg_scores), 1)
    n_dec = len(decoy_scores) if decoy_scores else 0

    best_key: tuple[Any, ...] = (-1, -1.0, -1.0, -1.0, -1e9)
    best_stats: dict[str, Any] = {}
    for thr in cands:
        tp = sum(1 for s in pos_scores if s >= thr)
        tn = sum(1 for s in neg_scores if s < thr)
        rec = tp / n_pos
        spec = tn / n_neg
        ba = 0.5 * (rec + spec)
        if n_dec > 0 and decoy_scores is not None:
            dec_spec = sum(1 for s in decoy_scores if s < thr) / n_dec
            dec_ok = 1 if dec_spec >= min_decoy_specificity else 0
        else:
            dec_spec = 1.0
            dec_ok = 1
        key = (dec_ok, min(rec, spec), ba, dec_spec, -abs(thr))
        if key > best_key:
            best_key = key
            best_stats = {
                "threshold": round(thr, 5),
                "oof_roc_auc": auc,
                "oof_recall": round(rec, 4),
                "oof_specificity": round(spec, 4),
                "oof_balanced_accuracy": round(ba, 4),
                "oof_min_rec_spec": round(min(rec, spec), 4),
            }
    return best_stats


def _extract_topological_pharm_pairs(
    chem_mod: Any,
    mol: Any,
    compiled_pharm: dict[str, list[Any]],
) -> set[str]:
    """Extract binned 2D topological pharmacophore distance pairs (featA|featB|bin)."""
    dmat = chem_mod.GetDistanceMatrix(mol)
    anchors_by_feat: dict[str, list[int]] = {}
    for pname, queries in compiled_pharm.items():
        idxs: set[int] = set()
        for q in queries:
            for m in mol.GetSubstructMatches(q):
                idxs.add(int(m[0]))
        if idxs:
            anchors_by_feat[pname] = sorted(idxs)

    feat_names = sorted(anchors_by_feat)
    pairs: set[str] = set()
    for i, fa in enumerate(feat_names):
        for j in range(i, len(feat_names)):
            fb = feat_names[j]
            for ai in anchors_by_feat[fa]:
                for bi in anchors_by_feat[fb]:
                    if fa == fb and bi <= ai:
                        continue
                    dist = int(round(float(dmat[ai][bi])))
                    if dist <= 0:
                        continue
                    if dist <= 2:
                        b = "1-2"
                    elif dist <= 4:
                        b = "3-4"
                    elif dist <= 6:
                        b = "5-6"
                    elif dist <= 9:
                        b = "7-9"
                    else:
                        b = "10+"
                    pairs.add(f"{fa}|{fb}|{b}")
    return pairs


def _fit_sparse_pharm_pair_weights(
    train_pairs: list[set[str]],
    train_labels: list[bool],
    *,
    max_pairs: int = 8,
) -> dict[str, float]:
    """Fit sparse log-odds weights for top discriminative 2D pharmacophore distance pairs."""
    n_pos = sum(1 for y in train_labels if y)
    n_neg = sum(1 for y in train_labels if not y)
    if n_pos == 0 or n_neg == 0:
        return {}
    pos_counts: Counter[str] = Counter()
    neg_counts: Counter[str] = Counter()
    for pset, y in zip(train_pairs, train_labels, strict=True):
        target = pos_counts if y else neg_counts
        for pk in pset:
            target[pk] += 1

    scored_pairs: list[tuple[float, str, float]] = []
    for pk in set(pos_counts) | set(neg_counts):
        p_rate = (pos_counts[pk] + 0.5) / (n_pos + 1.0)
        n_rate = (neg_counts[pk] + 0.5) / (n_neg + 1.0)
        j_diff = (pos_counts[pk] / n_pos) - (neg_counts[pk] / n_neg)
        log_odds = math.log(p_rate / n_rate)
        if abs(j_diff) >= 0.20:
            scored_pairs.append((abs(j_diff) * abs(log_odds), pk, round(log_odds, 4)))

    scored_pairs.sort(key=lambda x: (-x[0], x[1]))
    return {pk: w for _, pk, w in scored_pairs[: max(1, max_pairs)]}


def _score_sparse_pharm_pairs(query_pairs: set[str], weights: dict[str, float]) -> float:
    if not weights:
        return 0.0
    total = sum(w for pk, w in weights.items() if pk in query_pairs)
    denom = sum(abs(w) for w in weights.values()) or 1.0
    return total / denom


def benchmark_sar_models(
    actives_path: str | Path,
    inactives_path: str | Path,
    *,
    top_k: int = 3,
) -> dict[str, Any]:
    """Run true out-of-fold refitted Leave-One-Scaffold-Out CV over continuous 2D pharmacophore models."""
    rdk = try_import_rdkit()
    if rdk is None:
        return missing_dependency_payload(
            package="rdkit",
            command="md-sar benchmark",
            detail="RDKit is required for 2D pharmacophore fingerprint LOSO benchmarking.",
        )

    chem = rdk["Chem"]
    allchem = rdk["AllChem"]
    desc = rdk["Descriptors"]
    ds = rdk["DataStructs"]
    rdmd = rdk["rdMolDescriptors"]
    maccs_mod = importlib.import_module("rdkit.Chem.MACCSkeys")

    pharm2d_gen: Any = None
    pharm2d_factory: Any = None
    with contextlib.suppress(Exception):
        pharm2d_gen = importlib.import_module("rdkit.Chem.Pharm2D.Generate")
        pharm2d_factory = importlib.import_module("rdkit.Chem.Pharm2D.Gobbi_Pharm2D").factory

    compiled_pharm = {
        name: [q for q in (chem.MolFromSmarts(s) for s in smarts) if q is not None]
        for name, smarts in _PHARM_SMARTS.items()
    }
    pharm_names = sorted(compiled_pharm)

    def _featurize_mol(mol: Any) -> dict[str, Any]:
        fcfp4 = allchem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024, useFeatures=True)
        maccs = maccs_mod.GenMACCSKeys(mol)
        p2d = None
        if pharm2d_gen is not None and pharm2d_factory is not None:
            with contextlib.suppress(Exception):
                p2d = pharm2d_gen.Gen2DFingerprint(mol, pharm2d_factory)
        dvec = [
            float(desc.MolWt(mol)),
            float(desc.MolLogP(mol)),
            float(rdmd.CalcTPSA(mol)),
            float(rdmd.CalcNumHBD(mol)),
            float(rdmd.CalcNumHBA(mol)),
            float(rdmd.CalcNumRotatableBonds(mol)),
            float(mol.GetNumHeavyAtoms()),
            float(rdmd.CalcNumAromaticRings(mol)),
            float(rdmd.CalcNumRings(mol)),
            float(rdmd.CalcFractionCSP3(mol)),
            float(desc.qed(mol)),
        ]
        pvec: list[float] = []
        for pname in pharm_names:
            anchors: set[int] = set()
            for q in compiled_pharm[pname]:
                for m in mol.GetSubstructMatches(q):
                    anchors.add(m[0])
            pvec.append(float(len(anchors)))
        topo_pairs = _extract_topological_pharm_pairs(chem, mol, compiled_pharm)
        return {
            "fcfp4": fcfp4,
            "maccs": maccs,
            "pharm2d": p2d,
            "desc": dvec,
            "pharm_vec": pvec,
            "topo_pairs": topo_pairs,
        }

    def _load_set(path: str | Path, is_active: bool) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        seen: set[str] = set()
        for smi, _ in parse_smiles_lines(path):
            mol = chem.MolFromSmiles(smi)
            if mol is None:
                continue
            frags = chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
            if frags:
                mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
            can = chem.MolToSmiles(mol, canonical=True)
            if can in seen:
                continue
            seen.add(can)
            feats = _featurize_mol(mol)
            items.append(
                {
                    "smiles": can,
                    "active": is_active,
                    "scaffold": _safe_murcko_smiles(rdk, can),
                    **feats,
                }
            )
        return items

    act_items = _load_set(actives_path, True)
    inact_items = _load_set(inactives_path, False)
    if len(act_items) < 2 or len(inact_items) < 2:
        raise ValueError("Need at least 2 valid actives and 2 valid inactives for LOSO benchmark.")

    dataset = act_items + inact_items
    labels = [r["active"] for r in dataset]
    act_cans = {r["smiles"] for r in act_items}

    # Group by Murcko scaffold (if > 20 scaffolds, pack into 10 balanced scaffold-grouped folds)
    by_scaf: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(dataset):
        by_scaf[r["scaffold"]].append(idx)
    if len(by_scaf) <= 20:
        folds = [idxs for _, idxs in sorted(by_scaf.items(), key=lambda kv: (-len(kv[1]), kv[0]))]
        cv_mode = "leave_one_scaffold_out"
    else:
        n_f = 10
        folds = [[] for _ in range(n_f)]
        for _, idxs in sorted(by_scaf.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            tgt = min(range(n_f), key=lambda b: (len(folds[b]), b))
            folds[tgt].extend(idxs)
        cv_mode = "grouped_10fold_scaffold"

    decoy_feats: list[tuple[str, dict[str, Any]]] = []
    for dname, dsmi in _GENERIC_DRUG_DECOYS:
        dm = chem.MolFromSmiles(dsmi)
        if dm is None:
            continue
        dcan = chem.MolToSmiles(dm, canonical=True)
        if dcan in act_cans:
            continue
        decoy_feats.append((dname, _featurize_mol(dm)))

    has_p2d = all(r["pharm2d"] is not None for r in dataset)

    def _score_tanimoto_model(
        fp_key: str,
        train_idx: list[int],
        query_feat: dict[str, Any],
        *,
        alpha: float = 0.5,
    ) -> float:
        t_act = [dataset[i][fp_key] for i in train_idx if dataset[i]["active"]]
        t_inact = [dataset[i][fp_key] for i in train_idx if not dataset[i]["active"]]
        return _top_k_mean_sim(ds, query_feat[fp_key], t_act, k=top_k) - alpha * _top_k_mean_sim(
            ds, query_feat[fp_key], t_inact, k=top_k
        )

    def _score_hybrid(train_idx: list[int], query_feat: dict[str, Any]) -> float:
        s_fcfp = _score_tanimoto_model("fcfp4", train_idx, query_feat, alpha=0.5)
        s_maccs = _score_tanimoto_model("maccs", train_idx, query_feat, alpha=0.5)
        if has_p2d and query_feat["pharm2d"] is not None:
            s_p2d = _score_tanimoto_model("pharm2d", train_idx, query_feat, alpha=0.5)
            return 0.40 * s_fcfp + 0.35 * s_maccs + 0.25 * s_p2d
        return 0.55 * s_fcfp + 0.45 * s_maccs

    model_specs: list[tuple[str, str, Any]] = [
        ("fcfp4_asym_tanimoto", "RDKit FCFP4 (useFeatures=True) asymmetric top-k margin (sim_act - 0.5*sim_inact)", lambda ti, q: _score_tanimoto_model("fcfp4", ti, q, alpha=0.5)),
        ("maccs_asym_tanimoto", "RDKit MACCS 166-key asymmetric top-k margin (sim_act - 0.5*sim_inact)", lambda ti, q: _score_tanimoto_model("maccs", ti, q, alpha=0.5)),
        ("hybrid_pharm_tanimoto", "Weighted blend of FCFP4 + MACCS + Gobbi_Pharm2D asymmetric top-k margins (alpha=0.5)", _score_hybrid),
    ]
    if has_p2d:
        model_specs.insert(
            2,
            ("pharm2d_asym_tanimoto", "RDKit Gobbi_Pharm2D asymmetric top-k margin (sim_act - 0.5*sim_inact)", lambda ti, q: _score_tanimoto_model("pharm2d", ti, q, alpha=0.5)),
        )

    n_all = len(dataset)
    all_indices = list(range(n_all))
    model_reports: list[dict[str, Any]] = []

    def _append_report(
        mname: str,
        mdesc: str,
        oof_scores: list[float],
        decoy_scores: list[float],
        cal: dict[str, Any],
        *,
        channel: str = "continuous_model",
        fitted_params: dict[str, Any] | None = None,
    ) -> None:
        thr = cal["threshold"]
        d_fp = sum(1 for s in decoy_scores if s >= thr)
        d_rate = round(d_fp / max(len(decoy_scores), 1), 4) if decoy_scores else 0.0
        pos_oof = [s for y, s in zip(labels, oof_scores, strict=True) if y]
        neg_oof = [s for y, s in zip(labels, oof_scores, strict=True) if not y]
        rep: dict[str, Any] = {
            "model": mname,
            "channel": channel,
            "description": mdesc,
            **cal,
            "active_oof_median": round(statistics.median(pos_oof), 4) if pos_oof else None,
            "inactive_oof_median": round(statistics.median(neg_oof), 4) if neg_oof else None,
            "decoy_score_median": round(statistics.median(decoy_scores), 4) if decoy_scores else None,
            "decoy_fp_rate": d_rate,
            "decoy_specificity": round(1.0 - d_rate, 4),
            "passes_decoy_gate": (1.0 - d_rate) >= 0.85,
        }
        if fitted_params is not None:
            rep["fitted_params"] = fitted_params
        if d_rate > 0.15:
            rep["warning"] = "HIGH_DECOY_FP_RATE"
        model_reports.append(rep)

    # Channel A: Sparse interpretable 2D topological pharmacophore distance-pair rule (true OOF refit)
    oof_sparse = [0.0] * n_all
    for test_idx in folds:
        test_set = set(test_idx)
        train_idx = [i for i in all_indices if i not in test_set]
        fold_w = _fit_sparse_pharm_pair_weights(
            [dataset[i]["topo_pairs"] for i in train_idx],
            [labels[i] for i in train_idx],
            max_pairs=8,
        )
        for ti in test_idx:
            oof_sparse[ti] = _score_sparse_pharm_pairs(dataset[ti]["topo_pairs"], fold_w)
    full_sparse_w = _fit_sparse_pharm_pair_weights(
        [r["topo_pairs"] for r in dataset],
        labels,
        max_pairs=8,
    )
    d_scores_sparse = [_score_sparse_pharm_pairs(df["topo_pairs"], full_sparse_w) for _, df in decoy_feats]
    cal_sparse = _calibrate_oof_threshold(labels, oof_sparse, decoy_scores=d_scores_sparse, min_decoy_specificity=0.85)
    _append_report(
        "sparse_pharm_pair_rule",
        "Sparse 2D topological pharmacophore distance-pair log-odds rule (top-8 pairs, true OOF LOSO refit)",
        oof_sparse,
        d_scores_sparse,
        cal_sparse,
        channel="sparse_rule",
        fitted_params={"pair_weights": full_sparse_w, "threshold": cal_sparse["threshold"]},
    )

    # Channel B: Continuous asymmetric pharmacophore-fingerprint models
    for mname, mdesc, scorer in model_specs:
        oof = [0.0] * n_all
        for test_idx in folds:
            test_set = set(test_idx)
            train_idx = [i for i in all_indices if i not in test_set]
            for ti in test_idx:
                oof[ti] = scorer(train_idx, dataset[ti])
        d_scores = [scorer(all_indices, df) for _, df in decoy_feats]
        cal = _calibrate_oof_threshold(labels, oof, decoy_scores=d_scores, min_decoy_specificity=0.85)
        _append_report(mname, mdesc, oof, d_scores, cal, channel="continuous_model")

    # Optional L2-regularized Logistic Regression models if sklearn installed
    try:
        np = importlib.import_module("numpy")
        sk_lm = importlib.import_module("sklearn.linear_model")
        sk_prep = importlib.import_module("sklearn.preprocessing")
        LogisticRegression = sk_lm.LogisticRegression
        StandardScaler = sk_prep.StandardScaler

        y_all = np.asarray([1 if y else 0 for y in labels], dtype=np.int32)

        # 1. Low-dimensional scaffold-agnostic pharmacophore counts (12) + descriptors (11)
        x_pd_all = np.vstack(
            [np.asarray(r["pharm_vec"] + r["desc"], dtype=np.float32) for r in dataset]
        )
        oof_pd = [0.0] * n_all
        for test_idx in folds:
            test_set = set(test_idx)
            train_idx = [i for i in all_indices if i not in test_set]
            if len({int(y_all[i]) for i in train_idx}) < 2:
                continue
            sc = StandardScaler()
            x_tr = sc.fit_transform(x_pd_all[train_idx])
            x_te = sc.transform(x_pd_all[test_idx])
            clf = LogisticRegression(C=0.25, class_weight="balanced", max_iter=500, random_state=0)
            clf.fit(x_tr, y_all[train_idx])
            probs = clf.predict_proba(x_te)[:, 1]
            for pos_i, ti in enumerate(test_idx):
                oof_pd[ti] = float(probs[pos_i])
        sc_pd_f = StandardScaler()
        x_pd_full = sc_pd_f.fit_transform(x_pd_all)
        clf_pd_f = LogisticRegression(C=0.25, class_weight="balanced", max_iter=500, random_state=0)
        clf_pd_f.fit(x_pd_full, y_all)
        d_scores_pd: list[float] = []
        if decoy_feats:
            x_pd_dec = sc_pd_f.transform(
                np.vstack([np.asarray(df["pharm_vec"] + df["desc"], dtype=np.float32) for _, df in decoy_feats])
            )
            d_scores_pd = [float(p) for p in clf_pd_f.predict_proba(x_pd_dec)[:, 1]]
        cal_pd = _calibrate_oof_threshold(labels, oof_pd, decoy_scores=d_scores_pd, min_decoy_specificity=0.85)
        _append_report(
            "pharm_desc_logreg",
            "L2 LogisticRegression (C=0.25) over 12 SMARTS pharmacophore counts + 11 standardized descriptors",
            oof_pd,
            d_scores_pd,
            cal_pd,
            channel="continuous_model",
        )

        # 2. High-dimensional FCFP4 + MACCS + standardized descriptors
        def _row_vec(feat: dict[str, Any]) -> Any:
            a1 = np.zeros((1024,), dtype=np.float32)
            a2 = np.zeros((167,), dtype=np.float32)
            ds.ConvertToNumpyArray(feat["fcfp4"], a1)
            ds.ConvertToNumpyArray(feat["maccs"], a2)
            return np.concatenate([a1, a2, np.asarray(feat["desc"], dtype=np.float32)])

        x_all = np.vstack([_row_vec(r) for r in dataset])
        oof_lr = [0.0] * n_all
        for test_idx in folds:
            test_set = set(test_idx)
            train_idx = [i for i in all_indices if i not in test_set]
            if len({int(y_all[i]) for i in train_idx}) < 2:
                continue
            scaler = StandardScaler()
            x_tr = x_all[train_idx].copy()
            x_te = x_all[test_idx].copy()
            x_tr[:, -11:] = scaler.fit_transform(x_tr[:, -11:])
            x_te[:, -11:] = scaler.transform(x_te[:, -11:])
            clf = LogisticRegression(C=0.25, class_weight="balanced", max_iter=500, random_state=0)
            clf.fit(x_tr, y_all[train_idx])
            probs = clf.predict_proba(x_te)[:, 1]
            for pos_i, ti in enumerate(test_idx):
                oof_lr[ti] = float(probs[pos_i])
        scaler_f = StandardScaler()
        x_full = x_all.copy()
        x_full[:, -11:] = scaler_f.fit_transform(x_full[:, -11:])
        clf_f = LogisticRegression(C=0.25, class_weight="balanced", max_iter=500, random_state=0)
        clf_f.fit(x_full, y_all)
        d_scores_lr: list[float] = []
        if decoy_feats:
            x_dec = np.vstack([_row_vec(df) for _, df in decoy_feats])
            x_dec[:, -11:] = scaler_f.transform(x_dec[:, -11:])
            d_scores_lr = [float(p) for p in clf_f.predict_proba(x_dec)[:, 1]]
        cal_lr = _calibrate_oof_threshold(labels, oof_lr, decoy_scores=d_scores_lr, min_decoy_specificity=0.85)
        _append_report(
            "fcfp4_maccs_desc_logreg",
            "L2 LogisticRegression (C=0.25) over FCFP4 + MACCS + standardized descriptors",
            oof_lr,
            d_scores_lr,
            cal_lr,
            channel="continuous_model",
        )
    except Exception:
        pass

    model_reports.sort(
        key=lambda m: (
            0 if bool(m.get("passes_decoy_gate")) else 1,
            -float(m.get("oof_min_rec_spec") or 0.0),
            -float(m.get("oof_roc_auc") or 0.0),
            float(m.get("decoy_fp_rate") if m.get("decoy_fp_rate") is not None else 1.0),
        )
    )

    return {
        "ok": True,
        "schema": "md-sar-benchmark/1",
        "cv_mode": cv_mode,
        "n_folds": len(folds),
        "n_actives": len(act_items),
        "n_inactives": len(inact_items),
        "n_unique_scaffolds": len(by_scaf),
        "top_k": top_k,
        "gobbi_pharm2d_available": has_p2d,
        "decoy_specificity_gate": 0.85,
        "best_model": model_reports[0] if model_reports else None,
        "models": model_reports,
        "note": (
            "Dual-channel true out-of-fold refitted scaffold CV comparing sparse 2D pharmacophore "
            "distance-pair rules against continuous fingerprint/L2 models under a >=0.85 generic-drug "
            "decoy specificity gate (65 approved drugs). Caution: on small panels (<30 compounds), "
            "reference-SMILES fingerprint k-NN models can over-predict on unseen chemical space; prefer "
            "mechanistic chemotype-level pharmacophore SMARTS whenever they pass active recall, "
            "inactive specificity, perturbation recall, and >=0.90 65-drug decoy specificity."
        ),
    }


def triage_dmta_pool(
    pool_csv: str | Path,
    *,
    measured_path: str | Path | None = None,
    seed_json: str | Path | None = None,
    top_k: int = 12,
    min_qed: float = 0.40,
    exclude_pains: bool = True,
) -> dict[str, Any]:
    """Atomic DMTA triage CLI: PAINS/QED pre-gating + Murcko diversity + Tanimoto SAR + MMP cliff neighbors.

    Compresses multi-turn ad-hoc screening scripts into one bounded JSON call (`md-sar triage`),
    surfacing both high-predicted exploitation leads and untested activity-cliff / scaffold-hop probes.
    """
    import csv

    rdkit_mod = try_import_rdkit()
    if rdkit_mod is None:
        return missing_dependency_payload("rdkit", "md-sar triage requires RDKit")
    Chem = rdkit_mod["Chem"]
    DataStructs = rdkit_mod["DataStructs"]
    AllChem = rdkit_mod["AllChem"]
    Descriptors = rdkit_mod["Descriptors"]
    FilterCatalog = importlib.import_module("rdkit.Chem.FilterCatalog")
    QED = importlib.import_module("rdkit.Chem.QED")

    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(pains_params)

    # Load measured points (JSONL, JSON list, or seed.json)
    measured: dict[str, float] = {}
    measured_smiles: list[tuple[str, str, float]] = []
    if seed_json is not None and Path(seed_json).is_file():
        sd = json.loads(Path(seed_json).read_text(encoding="utf-8"))
        scid = str(sd.get("seed_compound_id") or "SEED")
        if sd.get("smiles") and sd.get("pchembl") is not None:
            measured[scid] = float(sd["pchembl"])
            measured_smiles.append((scid, str(sd["smiles"]), float(sd["pchembl"])))

    if measured_path is not None and Path(measured_path).is_file():
        raw_txt = Path(measured_path).read_text(encoding="utf-8").strip()
        rows_m: list[dict[str, Any]] = []
        if raw_txt.startswith("["):
            rows_m = json.loads(raw_txt)
        else:
            for ln in raw_txt.splitlines():
                if ln.strip():
                    rows_m.append(json.loads(ln))
        for r in rows_m:
            cid = str(r.get("compound_id") or r.get("id") or "").strip()
            val = r.get("pchembl", r.get("value", r.get("score")))
            if cid and val is not None:
                measured[cid] = float(val)
                if r.get("smiles"):
                    measured_smiles.append((cid, str(r["smiles"]), float(val)))

    # Parse pool CSV & pre-gate clean compounds
    pool_rows: list[dict[str, Any]] = []
    n_total = 0
    n_pains_filtered = 0
    n_qed_filtered = 0
    with Path(pool_csv).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            n_total += 1
            cid = str(row.get("compound_id") or row.get("id") or f"ROW_{n_total}").strip()
            smi = str(row.get("smiles") or "").strip()
            scaf = str(row.get("murcko_scaffold") or row.get("scaffold") or "").strip()
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            pains = bool(pains_cat.HasMatch(mol))
            qed = float(QED.qed(mol))
            if cid in measured and not any(x[0] == cid for x in measured_smiles):
                measured_smiles.append((cid, smi, measured[cid]))
            if cid in measured:
                continue
            if exclude_pains and pains:
                n_pains_filtered += 1
                continue
            if qed < float(min_qed):
                n_qed_filtered += 1
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            pool_rows.append(
                {
                    "compound_id": cid,
                    "smiles": smi,
                    "scaffold": scaf,
                    "qed": round(qed, 3),
                    "mw": round(float(Descriptors.MolWt(mol)), 1),
                    "fp": fp,
                }
            )

    # Build measured fingerprint table
    meas_fps: list[tuple[str, Any, float]] = []
    seen_m: set[str] = set()
    for cid, smi, val in measured_smiles:
        if cid in seen_m:
            continue
        seen_m.add(cid)
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            meas_fps.append((cid, AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048), val))
    meas_fps.sort(key=lambda x: -x[2])

    # Score unmeasured clean candidates via similarity-weighted k-NN SAR + diversity distance
    scored: list[dict[str, Any]] = []
    for item in pool_rows:
        fp = item["fp"]
        if meas_fps:
            sims = [DataStructs.TanimotoSimilarity(fp, mfp) for _, mfp, _ in meas_fps]
            max_sim = max(sims)
            top_hit_sim = sims[0]
            # Weighted average potency emphasizing close neighbors (power 3)
            weights = [(s + 1e-4) ** 3 for s in sims]
            pred_val = sum(w * v for w, (_, _, v) in zip(weights, meas_fps)) / sum(weights)
            # Uncertainty proxy: higher when far from measured chemical space
            uncertainty = round(1.0 - max_sim, 3)
            nearest_id = meas_fps[sims.index(max_sim)][0]
        else:
            max_sim = 0.0
            top_hit_sim = 0.0
            pred_val = 0.0
            uncertainty = 1.0
            nearest_id = None
        scored.append(
            {
                "compound_id": item["compound_id"],
                "scaffold": item["scaffold"][:64],
                "qed": item["qed"],
                "mw": item["mw"],
                "pred_pchembl": round(pred_val, 3),
                "max_sim_measured": round(max_sim, 3),
                "sim_to_best_hit": round(top_hit_sim, 3),
                "uncertainty": uncertainty,
                "nearest_measured": nearest_id,
            }
        )

    k_exp = max(1, int(top_k))
    exploit_top = sorted(scored, key=lambda x: (-x["pred_pchembl"], -x["sim_to_best_hit"]))[:k_exp]

    # Untested close analogs / MMP-like cliff probes around current best hit (0.55 <= sim <= 0.92)
    cliff_probes = sorted(
        [x for x in scored if 0.55 <= x["sim_to_best_hit"] <= 0.95],
        key=lambda x: (-x["sim_to_best_hit"], -x["pred_pchembl"]),
    )[: max(1, k_exp // 2)]

    # Diverse Murcko scaffold exploration (1 highest-QED/predicted representative per unseen scaffold)
    seen_scafs: set[str] = set()
    diverse_explore: list[dict[str, Any]] = []
    for x in sorted(scored, key=lambda r: (-r["uncertainty"], -r["pred_pchembl"], -r["qed"])):
        sc = x["scaffold"] or x["compound_id"]
        if sc in seen_scafs:
            continue
        seen_scafs.add(sc)
        diverse_explore.append(x)
        if len(diverse_explore) >= max(1, k_exp // 2):
            break

    return {
        "ok": True,
        "schema": "md-sar-triage/1",
        "pool_total": n_total,
        "measured_count": len(meas_fps),
        "best_measured": (
            {"compound_id": meas_fps[0][0], "pchembl": round(meas_fps[0][2], 3)}
            if meas_fps
            else None
        ),
        "clean_unmeasured_count": len(scored),
        "filtered_pains": n_pains_filtered,
        "filtered_low_qed": n_qed_filtered,
        "top_exploit": exploit_top,
        "mmp_cliff_probes": cliff_probes,
        "diverse_scaffold_explore": diverse_explore,
    }


def acquire_dmta_batch(
    pool_csv: str | Path,
    *,
    measured_path: str | Path | None = None,
    seed_json: str | Path | None = None,
    policy_json: str | Path | None = None,
    budget: int = 30,
    batch_size: int | None = None,
    min_qed: float | None = None,
    exclude_pains: bool = True,
) -> dict[str, Any]:
    """L1 Executable Active-Discovery Acquisition Engine (`md-sar acquire`).

    Consumes a portable L2 `md-acquisition-policy/1` JSON (or defaults), pre-filters PAINS/QED,
    computes fingerprints (lazy RDKit Morgan with deterministic pure-Python fallback), and runs
    MolDarwin's shared `select_acquisition_batch` kernel (zero train/serve skew with L2 evolution).
    """
    import csv

    from md_harness.rsi.policy_evolution import (
        normalize_acquisition_policy,
        select_acquisition_batch,
        smiles_shingle_fp,
    )

    raw_pol: dict[str, Any] = {}
    if policy_json is not None and Path(policy_json).is_file():
        raw_pol = json.loads(Path(policy_json).read_text(encoding="utf-8"))
    if min_qed is not None:
        raw_pol["qed_floor"] = float(min_qed)
    if not exclude_pains:
        raw_pol["exclude_pains"] = False
    pol = normalize_acquisition_policy(raw_pol)

    rdkit_mod = try_import_rdkit()
    use_rdkit = rdkit_mod is not None
    Chem = rdkit_mod["Chem"] if use_rdkit else None
    AllChem = rdkit_mod["AllChem"] if use_rdkit else None
    Descriptors = rdkit_mod["Descriptors"] if use_rdkit else None
    pains_cat = None
    QED = None
    if use_rdkit:
        FilterCatalog = importlib.import_module("rdkit.Chem.FilterCatalog")
        QED = importlib.import_module("rdkit.Chem.QED")
        pains_params = FilterCatalog.FilterCatalogParams()
        pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
        pains_cat = FilterCatalog.FilterCatalog(pains_params)

    def _featurize(smi: str) -> tuple[Any, bool, float, float | None]:
        if use_rdkit and Chem is not None and AllChem is not None and QED is not None and Descriptors is not None:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                return None, False, 0.0, None
            pains = bool(pains_cat.HasMatch(mol)) if pains_cat is not None else False
            qed = float(QED.qed(mol))
            mw = round(float(Descriptors.MolWt(mol)), 1)
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            return fp, pains, qed, mw
        return smiles_shingle_fp(smi), False, 0.65, None

    # Load seed and measured observations preserving order for plateau detection
    observed: list[dict[str, Any]] = []
    obs_by_id: dict[str, dict[str, Any]] = {}
    if seed_json is not None and Path(seed_json).is_file():
        sd = json.loads(Path(seed_json).read_text(encoding="utf-8"))
        scid = str(sd.get("seed_compound_id") or sd.get("compound_id") or "SEED").strip()
        ssmi = str(sd.get("smiles") or "").strip()
        sval = sd.get("pchembl", sd.get("value"))
        if scid and sval is not None:
            sfp, spains, sqed, _ = _featurize(ssmi) if ssmi else (None, False, 0.65, None)
            item = {
                "compound_id": scid,
                "smiles": ssmi,
                "value": float(sval),
                "fp": sfp,
                "scaffold": str(sd.get("murcko_scaffold") or sd.get("scaffold") or _pure_python_scaffold_key(ssmi)),
                "clean": (not spains) and sqed >= float(pol["qed_floor"]),
                "is_seed": True,
            }
            observed.append(item)
            obs_by_id[scid] = item

    if measured_path is not None and Path(measured_path).is_file():
        raw_txt = Path(measured_path).read_text(encoding="utf-8").strip()
        rows_m: list[dict[str, Any]] = []
        if raw_txt.startswith("["):
            rows_m = json.loads(raw_txt)
        else:
            for ln in raw_txt.splitlines():
                if ln.strip():
                    rows_m.append(json.loads(ln))
        for r in rows_m:
            cid = str(r.get("compound_id") or r.get("parent_id") or r.get("id") or "").strip()
            val = r.get("pchembl", r.get("value", r.get("score")))
            if not cid or val is None or cid in obs_by_id:
                continue
            smi = str(r.get("smiles") or "").strip()
            fp, pains, qed, _ = _featurize(smi) if smi else (None, bool(r.get("pains", False)), float(r.get("qed", 0.65)), None)
            if r.get("pains") is not None:
                pains = bool(r["pains"])
            if r.get("qed") is not None:
                qed = float(r["qed"])
            item = {
                "compound_id": cid,
                "smiles": smi,
                "value": float(val),
                "fp": fp,
                "scaffold": str(r.get("murcko_scaffold") or r.get("scaffold") or (_pure_python_scaffold_key(smi) if smi else "")),
                "clean": (not pains) and qed >= float(pol["qed_floor"]),
                "is_seed": False,
            }
            observed.append(item)
            obs_by_id[cid] = item

    # Parse pool CSV & backfill fingerprints/scaffolds for measured IDs that omitted SMILES
    pool_items: list[dict[str, Any]] = []
    n_total = 0
    with Path(pool_csv).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            n_total += 1
            cid = str(row.get("compound_id") or row.get("id") or f"ROW_{n_total}").strip()
            smi = str(row.get("smiles") or "").strip()
            scaf = str(row.get("murcko_scaffold") or row.get("scaffold") or _pure_python_scaffold_key(smi)).strip()
            fp, pains, qed, mw = _featurize(smi)
            if fp is None:
                continue
            if row.get("pains") is not None and str(row["pains"]).strip() != "":
                pains = str(row["pains"]).strip().lower() in {"1", "true", "yes"}
            if row.get("qed") is not None and str(row["qed"]).strip() != "":
                with contextlib.suppress(ValueError):
                    qed = float(row["qed"])
            if cid in obs_by_id:
                if obs_by_id[cid]["fp"] is None:
                    obs_by_id[cid]["fp"] = fp
                if not obs_by_id[cid]["scaffold"]:
                    obs_by_id[cid]["scaffold"] = scaf
                continue
            pool_items.append(
                {
                    "compound_id": cid,
                    "smiles": smi,
                    "scaffold": scaf,
                    "pains": pains,
                    "qed": qed,
                    "mw": mw,
                    "fp": fp,
                }
            )

    res = select_acquisition_batch(
        pool_items,
        observed,
        pol,
        total_budget=int(budget),
        batch_size=batch_size,
    )
    res["pool_total"] = n_total
    res["fingerprint_backend"] = "rdkit_morgan_2048" if use_rdkit else "pure_python_shingle_fallback"
    return res


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="md-sar",
        description="Isolated standalone classifier validation, SAR contrast, and true OOF LOSO benchmarking CLI.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_val = sub.add_parser("validate", help="Validate a standalone Python classifier in an isolated tempdir subprocess.")
    p_val.add_argument("--solution", required=True, help="Path to standalone classifier Python file.")
    p_val.add_argument("--fn", default="predict", help="Function name to invoke in solution (default: predict).")
    p_val.add_argument("--actives", required=True, help="Active SMILES file (.smi/.txt/.csv/.tsv/.json).")
    p_val.add_argument("--inactives", required=True, help="Inactive SMILES file (.smi/.txt/.csv/.tsv/.json).")
    p_val.add_argument("--timeout", type=float, default=15.0, help="Subprocess timeout in seconds (default: 15.0).")
    p_val.add_argument("--cv-folds", type=int, default=5, help="Grouped scaffold CV fold count (default: 5).")
    p_val.add_argument("--no-decoy-check", action="store_true", help="Disable diverse generic drug negative-control specificity check.")
    p_val.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    p_con = sub.add_parser("contrast", help="Active vs inactive RDKit descriptor/pharmacophore & scaffold contrast.")
    p_con.add_argument("--actives", required=True, help="Active SMILES file.")
    p_con.add_argument("--inactives", required=True, help="Inactive SMILES file.")
    p_con.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    p_ben = sub.add_parser("benchmark", help="True out-of-fold refitted LOSO CV benchmark of continuous 2D pharmacophore models.")
    p_ben.add_argument("--actives", required=True, help="Active SMILES file.")
    p_ben.add_argument("--inactives", required=True, help="Inactive SMILES file.")
    p_ben.add_argument("--top-k", type=int, default=3, help="Top-k prototypes for Tanimoto margin models (default: 3).")
    p_ben.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    p_tri = sub.add_parser("triage", help="Atomic DMTA pool triage: PAINS/QED pre-gating, Tanimoto SAR, MMP cliff probes & Murcko diversity.")
    p_tri.add_argument("--pool", required=True, help="Unlabelled candidate pool CSV (`compound_id,smiles,murcko_scaffold`).")
    p_tri.add_argument("--measured", default=None, help="Optional measured JSON/JSONL file (`compound_id,pchembl`).")
    p_tri.add_argument("--seed", default=None, help="Optional `seed.json` file.")
    p_tri.add_argument("--top-k", type=int, default=12, help="Number of exploit candidates to return.")
    p_tri.add_argument("--min-qed", type=float, default=0.40, help="Minimum QED threshold (default 0.40).")
    p_tri.add_argument("--include-pains", action="store_true", help="Do not filter PAINS compounds.")
    p_tri.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    p_acq = sub.add_parser("acquire", help="L1/L2 Policy-driven budgeted active-learning batch acquisition engine.")
    p_acq.add_argument("--pool", required=True, help="Unlabelled candidate pool CSV (`compound_id,smiles,murcko_scaffold`).")
    p_acq.add_argument("--measured", default=None, help="Optional measured JSON/JSONL file (`compound_id,pchembl`).")
    p_acq.add_argument("--seed", default=None, help="Optional `seed.json` file.")
    p_acq.add_argument("--policy", default=None, help="Optional evolved `md-acquisition-policy/1` JSON path.")
    p_acq.add_argument("--budget", type=int, default=30, help="Total campaign query budget (default 30).")
    p_acq.add_argument("--batch-size", type=int, default=None, help="Override batch size (default from policy).")
    p_acq.add_argument("--min-qed", type=float, default=None, help="Override minimum QED hard floor.")
    p_acq.add_argument("--include-pains", action="store_true", help="Do not filter PAINS compounds.")
    p_acq.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.subcommand == "validate":
            result = validate_classifier(
                args.solution,
                args.actives,
                args.inactives,
                fn_name=args.fn,
                timeout=args.timeout,
                cv_folds=args.cv_folds,
                decoy_check=not args.no_decoy_check,
            )
        elif args.subcommand == "contrast":
            result = contrast_sar_panel(args.actives, args.inactives)
        elif args.subcommand == "benchmark":
            result = benchmark_sar_models(args.actives, args.inactives, top_k=args.top_k)
        elif args.subcommand == "triage":
            result = triage_dmta_pool(
                args.pool,
                measured_path=args.measured,
                seed_json=args.seed,
                top_k=args.top_k,
                min_qed=args.min_qed,
                exclude_pains=not args.include_pains,
            )
        elif args.subcommand == "acquire":
            result = acquire_dmta_batch(
                args.pool,
                measured_path=args.measured,
                seed_json=args.seed,
                policy_json=args.policy,
                budget=args.budget,
                batch_size=args.batch_size,
                min_qed=args.min_qed,
                exclude_pains=not args.include_pains,
            )
        else:
            result = {"ok": False, "error": "UNKNOWN_SUBCOMMAND", "subcommand": args.subcommand}
    except Exception as exc:
        emit_json({"ok": False, "error": type(exc).__name__, "detail": str(exc)})
        return 1

    emit_json(result)
    if result.get("ok"):
        return 0
    return 2 if result.get("error") == "MISSING_DEPENDENCY" else 1


if __name__ == "__main__":
    sys.exit(main())
