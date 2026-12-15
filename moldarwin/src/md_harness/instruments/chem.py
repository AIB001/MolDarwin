"""``md-chem`` -- Pure-math constraint scorecard, RDKit molecular profiler, and analog enumerator.

Subcommands:
  - ``scorecard``: pure-Python factual constraint & hold-constant margin calculator
    evaluating caller-supplied ``{optimize, hold, hard}`` JSON rules against measured
    candidate records. Reports factual pass/fail/missing counts and worst normalized
    margins only (never emits prescriptive action directives).
  - ``profile``: RDKit validity, descriptors, PAINS/Brenk alerts, Morgan Tanimoto,
    and Bemis-Murcko scaffold MCS vs an optional reference SMILES (lazy RDKit).
  - ``analogs``: pure-SMILES medicinal-chemistry bioisostere/analog enumerator
    returning candidate SMILES and property deltas only (lazy RDKit).
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ._common import (
    emit_json,
    missing_dependency_payload,
    parse_smiles_lines,
    try_import_rdkit,
)

# Curated medicinal-chemistry SMARTS reaction transforms for pure-SMILES analog enumeration
_ANALOG_TRANSFORMS: tuple[tuple[str, str, str], ...] = (
    ("aryl_h_to_f", "halogenation", "[cH:1]>>[c:1]F"),
    ("aryl_h_to_cl", "halogenation", "[cH:1]>>[c:1]Cl"),
    ("aryl_h_to_me", "methylation", "[cH:1]>>[c:1]C"),
    ("aryl_h_to_ome", "alkoxy", "[cH:1]>>[c:1]OC"),
    ("aryl_h_to_cn", "polar_ewg", "[cH:1]>>[c:1]C#N"),
    ("aryl_h_to_cf3", "fluoroalkyl", "[cH:1]>>[c:1]C(F)(F)F"),
    ("aryl_h_to_oh", "hydroxylation", "[cH:1]>>[c:1]O"),
    ("aryl_cl_to_f", "halogen_swap", "[c:1]Cl>>[c:1]F"),
    ("aryl_f_to_cl", "halogen_swap", "[c:1]F>>[c:1]Cl"),
    ("aryl_br_to_cl", "halogen_swap", "[c:1]Br>>[c:1]Cl"),
    ("aryl_cl_to_cn", "bioisostere", "[c:1]Cl>>[c:1]C#N"),
    ("aryl_cl_to_cf3", "bioisostere", "[c:1]Cl>>[c:1]C(F)(F)F"),
    ("phenyl_to_pyridine", "ring_bioisostere", "[c:1]1[cH:2][c:3][c:4][c:5][c:6]1>>[c:1]1[n:2][c:3][c:4][c:5][c:6]1"),
    ("methoxy_to_oh", "demethylation", "[c:1]O[CH3]>>[c:1]O"),
    ("methoxy_to_ethoxy", "homologation", "[c:1]O[CH3]>>[c:1]OCC"),
    ("methoxy_to_ochf2", "fluoroalkoxy", "[c:1]O[CH3]>>[c:1]OC(F)F"),
    ("methyl_to_cyclopropyl", "ring_bioisostere", "[*:1][CH3]>>[*:1]C1CC1"),
    ("methyl_to_ch2oh", "polarity", "[c:1][CH3]>>[c:1]CO"),
    ("amide_reverse", "amide_bioisostere", "[c:1]C(=O)[NH:2][c:3]>>[c:1][NH:2]C(=O)[c:3]"),
    ("ester_to_amide", "bioisostere", "[*:1]C(=O)O[C:2]>>[*:1]C(=O)N[C:2]"),
    ("acid_to_carboxamide", "bioisostere", "[*:1]C(=O)[OH]>>[*:1]C(=O)N"),
    ("acid_to_tetrazole", "acid_bioisostere", "[*:1]C(=O)[OH]>>[*:1]c1nnn[nH]1"),
    ("piperidine_to_morpholine", "ring_bioisostere", "[N:1]1[CH2:2][CH2:3][CH2][CH2:5][CH2:6]1>>[N:1]1[CH2:2][CH2:3]O[CH2:5][CH2:6]1"),
    ("morpholine_to_piperazine", "ring_bioisostere", "[N:1]1[CH2:2][CH2:3]O[CH2:5][CH2:6]1>>[N:1]1[CH2:2][CH2:3]N[CH2:5][CH2:6]1"),
)


def _normalize_rule_list(raw_section: Any, category: str) -> list[dict[str, Any]]:
    """Normalize rule lists or endpoint-keyed rule dicts into canonical rule dicts."""
    rules: list[dict[str, Any]] = []
    if raw_section is None:
        return rules
    if isinstance(raw_section, dict):
        for endpoint, spec in raw_section.items():
            if isinstance(spec, dict):
                item = dict(spec)
                item.setdefault("endpoint", str(endpoint))
            else:
                item = {"endpoint": str(endpoint), "threshold": spec}
            item["category"] = category
            rules.append(item)
    elif isinstance(raw_section, list):
        for entry in raw_section:
            if not isinstance(entry, dict):
                continue
            item = dict(entry)
            endpoint = (
                item.get("endpoint")
                or item.get("property")
                or item.get("metric")
                or item.get("name")
            )
            if not endpoint:
                continue
            item["endpoint"] = str(endpoint)
            item["category"] = category
            rules.append(item)
    return rules


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def _evaluate_single_rule(rule: dict[str, Any], raw_val: Any) -> dict[str, Any]:
    """Compute factual pass/fail/missing status and signed normalized margin for one rule.

    Convention:
      - ``normalized_margin > 0``: passing with positive safety cushion.
      - ``normalized_margin == 0``: exactly on boundary.
      - ``normalized_margin < 0``: failing (magnitude = normalized deficit).
    """
    category = rule["category"]
    endpoint = rule["endpoint"]
    val = _to_float(raw_val)
    if val is None:
        return {
            "category": category,
            "endpoint": endpoint,
            "status": "missing",
            "value": None,
            "raw_margin": None,
            "normalized_margin": None,
        }

    scale_override = _to_float(rule.get("scale"))
    low = _to_float(rule.get("min") if "min" in rule else rule.get("lower"))
    high = _to_float(rule.get("max") if "max" in rule else rule.get("upper"))
    op = str(rule.get("op") or rule.get("operator") or "").strip().lower()
    direction = str(rule.get("direction") or rule.get("goal") or "").strip().lower()
    threshold = _to_float(
        rule.get("threshold") if "threshold" in rule else (rule.get("target") if "target" in rule else rule.get("value"))
    )
    baseline = _to_float(
        rule.get("baseline") if "baseline" in rule else rule.get("reference")
    )
    tol = _to_float(
        rule.get("tolerance") if "tolerance" in rule else (rule.get("delta") if "delta" in rule else rule.get("max_delta"))
    )
    rel_tol = _to_float(rule.get("rel_tolerance"))

    passed: bool
    raw_margin: float
    denom: float

    # Case 1: Explicit range [min, max]
    if low is not None and high is not None:
        raw_margin = min(val - low, high - val)
        denom = scale_override or max((high - low) / 2.0, 1e-9)
        passed = low <= val <= high
    # Case 2: Hold-constant rule (baseline +/- tolerance or directional hold)
    elif category == "hold":
        ref = baseline if baseline is not None else threshold
        if ref is None and low is not None:
            raw_margin = val - low
            denom = scale_override or max(abs(low), 1.0)
            passed = val >= low
        elif ref is None and high is not None:
            raw_margin = high - val
            denom = scale_override or max(abs(high), 1.0)
            passed = val <= high
        elif ref is None:
            return {
                "category": category,
                "endpoint": endpoint,
                "status": "invalid_rule",
                "value": val,
                "raw_margin": None,
                "normalized_margin": None,
            }
        else:
            band = abs(tol) if tol is not None else (abs(ref) * abs(rel_tol) if rel_tol is not None else 0.0)
            if op in (">=", "ge", "gte", "min"):
                bound = ref - band
                raw_margin = val - bound
                denom = scale_override or max(band, abs(ref), 1.0)
                passed = val >= bound
            elif op in ("<=", "le", "lte", "max"):
                bound = ref + band
                raw_margin = bound - val
                denom = scale_override or max(band, abs(ref), 1.0)
                passed = val <= bound
            else:
                raw_margin = band - abs(val - ref)
                denom = scale_override or max(band, 1e-9 if band > 0 else max(abs(ref), 1.0))
                passed = abs(val - ref) <= band + 1e-12
    # Case 3: Optimize objective
    elif category == "optimize":
        is_min = direction in ("minimize", "min", "down", "lower", "decrease") or op in ("<=", "<", "le", "lt")
        target = threshold if threshold is not None else (high if is_min else low)
        if target is not None:
            raw_margin = (target - val) if is_min else (val - target)
            if scale_override is not None:
                denom = scale_override
            elif baseline is not None and abs(target - baseline) > 1e-9:
                denom = abs(target - baseline)
            else:
                denom = max(abs(target), 1.0)
            passed = (val <= target) if is_min else (val >= target)
        elif baseline is not None:
            raw_margin = (baseline - val) if is_min else (val - baseline)
            denom = scale_override or max(abs(baseline), 1.0)
            passed = (val < baseline) if is_min else (val > baseline)
        else:
            return {
                "category": category,
                "endpoint": endpoint,
                "status": "observed",
                "value": val,
                "raw_margin": None,
                "normalized_margin": None,
            }
    # Case 4: Hard constraint (inequality / bound / equality)
    else:
        if low is not None and high is None:
            raw_margin = val - low
            denom = scale_override or max(abs(low), 1.0)
            passed = val >= low
        elif high is not None and low is None:
            raw_margin = high - val
            denom = scale_override or max(abs(high), 1.0)
            passed = val <= high
        elif threshold is not None:
            if op in (">=", "ge", "gte"):
                raw_margin = val - threshold
                denom = scale_override or max(abs(threshold), 1.0)
                passed = val >= threshold
            elif op in (">", "gt"):
                raw_margin = val - threshold
                denom = scale_override or max(abs(threshold), 1.0)
                passed = val > threshold
            elif op in ("<=", "le", "lte"):
                raw_margin = threshold - val
                denom = scale_override or max(abs(threshold), 1.0)
                passed = val <= threshold
            elif op in ("<", "lt"):
                raw_margin = threshold - val
                denom = scale_override or max(abs(threshold), 1.0)
                passed = val < threshold
            elif op in ("==", "=", "eq"):
                band = abs(tol) if tol is not None else 0.0
                raw_margin = band - abs(val - threshold)
                denom = scale_override or max(band, abs(threshold), 1.0)
                passed = abs(val - threshold) <= band + 1e-12
            else:
                # Default to <= if unspecified
                raw_margin = threshold - val
                denom = scale_override or max(abs(threshold), 1.0)
                passed = val <= threshold
        else:
            return {
                "category": category,
                "endpoint": endpoint,
                "status": "invalid_rule",
                "value": val,
                "raw_margin": None,
                "normalized_margin": None,
            }

    norm_margin = raw_margin / max(denom, 1e-9)
    return {
        "category": category,
        "endpoint": endpoint,
        "status": "pass" if passed else "fail",
        "value": round(val, 6),
        "raw_margin": round(raw_margin, 6),
        "normalized_margin": round(norm_margin, 6),
    }


def _load_candidates_json(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if p.suffix.lower() == ".jsonl":
        return [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for key in ("candidates", "records", "molecules", "rows"):
            if isinstance(data.get(key), list):
                return [item for item in data[key] if isinstance(item, dict)]
        return [data]
    raise ValueError(f"Unsupported candidates JSON structure in {p}")


def evaluate_scorecard(
    rules_spec: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Pure-math factual constraint & hold-constant margin evaluator."""
    rules: list[dict[str, Any]] = []
    rules.extend(_normalize_rule_list(rules_spec.get("hard"), "hard"))
    rules.extend(_normalize_rule_list(rules_spec.get("hold"), "hold"))
    rules.extend(_normalize_rule_list(rules_spec.get("optimize"), "optimize"))

    evaluated_candidates: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        cid = str(cand.get("id") or cand.get("parent_id") or cand.get("name") or f"cand_{idx + 1}")
        smiles = cand.get("smiles")
        # Extract measured endpoints from nested dict or top-level keys
        meas: dict[str, Any] = {}
        for k, v in cand.items():
            if k not in ("id", "parent_id", "name", "smiles", "measurements", "properties", "metrics"):
                meas[k] = v
        for container_key in ("properties", "metrics", "measurements"):
            sub = cand.get(container_key)
            if isinstance(sub, dict):
                meas.update(sub)

        rule_results: list[dict[str, Any]] = []
        counts = {
            "hard": {"pass": 0, "fail": 0, "missing": 0},
            "hold": {"pass": 0, "fail": 0, "missing": 0},
            "optimize": {"pass": 0, "fail": 0, "missing": 0},
        }
        missing_endpoints: list[str] = []
        worst_margin: float | None = None
        worst_rule: str | None = None

        for rule in rules:
            res = _evaluate_single_rule(rule, meas.get(rule["endpoint"]))
            rule_results.append(res)
            cat = res["category"]
            st = res["status"]
            if st in ("pass", "fail", "missing"):
                counts[cat][st] += 1
            if st == "missing":
                missing_endpoints.append(res["endpoint"])
            nm = res["normalized_margin"]
            if nm is not None and (worst_margin is None or nm < worst_margin):
                worst_margin = nm
                worst_rule = f"{cat}:{res['endpoint']}"

        passed_total = sum(c["pass"] for c in counts.values())
        failed_total = sum(c["fail"] for c in counts.values())
        missing_total = sum(c["missing"] for c in counts.values())
        total_rules = len(rules)
        all_measured_pass = total_rules > 0 and failed_total == 0 and missing_total == 0
        hard_and_hold_pass = (
            counts["hard"]["fail"] == 0
            and counts["hard"]["missing"] == 0
            and counts["hold"]["fail"] == 0
            and counts["hold"]["missing"] == 0
        )

        evaluated_candidates.append(
            {
                "id": cid,
                "smiles": smiles,
                "total_rules": total_rules,
                "passed_count": passed_total,
                "failed_count": failed_total,
                "missing_count": missing_total,
                "all_measured_pass": all_measured_pass,
                "hard_and_hold_pass": hard_and_hold_pass,
                "by_category": counts,
                "worst_normalized_margin": worst_margin,
                "worst_rule": worst_rule,
                "missing_endpoints": missing_endpoints,
                "rule_results": rule_results,
            }
        )

    evaluated_candidates.sort(
        key=lambda c: (
            0 if c["all_measured_pass"] else 1,
            c["failed_count"],
            c["missing_count"],
            -(c["worst_normalized_margin"] if c["worst_normalized_margin"] is not None else -1e9),
            c["id"],
        )
    )

    return {
        "ok": True,
        "schema": "md-chem-scorecard/1",
        "rule_counts": {
            "hard": sum(1 for r in rules if r["category"] == "hard"),
            "hold": sum(1 for r in rules if r["category"] == "hold"),
            "optimize": sum(1 for r in rules if r["category"] == "optimize"),
            "total": len(rules),
        },
        "candidate_count": len(evaluated_candidates),
        "passing_all_count": sum(1 for c in evaluated_candidates if c["all_measured_pass"]),
        "candidates": evaluated_candidates,
    }


def _safe_murcko_mol(rdk: dict[str, Any], mol: Any) -> Any:
    chem = rdk["Chem"]
    murcko = rdk["MurckoScaffold"]
    try:
        return murcko.GetScaffoldForMol(mol)
    except Exception:
        rw = chem.RWMol(mol)
        while True:
            drop = [a.GetIdx() for a in rw.GetAtoms() if not a.IsInRing() and a.GetDegree() <= 1]
            if not drop:
                break
            for idx in sorted(drop, reverse=True):
                rw.RemoveAtom(idx)
        out = rw.GetMol()
        with contextlib.suppress(Exception):
            chem.SanitizeMol(out)
        return out


def _resolve_reference_mol(rdk: dict[str, Any], reference: str) -> Any | None:
    """Parse a reference ligand from either a SMILES string or an .sdf/.mol/.pdb/.smi file path."""
    chem = rdk["Chem"]
    ref_str = reference.strip()
    p = Path(ref_str)
    if p.is_file():
        suf = p.suffix.lower()
        if suf in (".sdf", ".mol"):
            sup = chem.SDMolSupplier(str(p), removeHs=True, sanitize=True)
            if len(sup) > 0 and sup[0] is not None:
                return sup[0]
        elif suf == ".pdb":
            mol = chem.MolFromPDBFile(str(p), removeHs=True, sanitize=True)
            if mol is not None:
                return mol
        else:
            parsed = parse_smiles_lines(p)
            if parsed:
                mol = chem.MolFromSmiles(parsed[0][0])
                if mol is not None:
                    return mol
    return chem.MolFromSmiles(ref_str)


def profile_molecules(
    smiles_list: list[str],
    *,
    reference_smiles: str | None = None,
) -> dict[str, Any]:
    """Compute RDKit validity, descriptors, PAINS/Brenk alerts, Tanimoto & scaffold MCS."""
    rdk = try_import_rdkit()
    if rdk is None:
        return missing_dependency_payload(
            package="rdkit",
            command="md-chem profile",
            detail="RDKit is required for molecular descriptor, PAINS, Tanimoto, and Murcko MCS profiling.",
        )

    chem = rdk["Chem"]
    allchem = rdk["AllChem"]
    desc = rdk["Descriptors"]
    ds = rdk["DataStructs"]
    rdmd = rdk["rdMolDescriptors"]
    fc = rdk["FilterCatalog"]
    rdfmcs = rdk["rdFMCS"]

    params = fc.FilterCatalogParams()
    params.AddCatalog(fc.FilterCatalogParams.FilterCatalogs.PAINS)
    params.AddCatalog(fc.FilterCatalogParams.FilterCatalogs.BRENK)
    if hasattr(fc.FilterCatalogParams.FilterCatalogs, "NIH"):
        params.AddCatalog(fc.FilterCatalogParams.FilterCatalogs.NIH)
    catalog = fc.FilterCatalog(params)

    sascorer_mod: Any = None
    with contextlib.suppress(Exception):
        rdconfig = importlib.import_module("rdkit.RDConfig")
        sa_dir = str(Path(rdconfig.RDContribDir) / "SA_Score")
        if sa_dir not in sys.path and Path(sa_dir).is_dir():
            sys.path.append(sa_dir)
        sascorer_mod = importlib.import_module("sascorer")

    ref_mol = None
    ref_fp = None
    ref_scaf = None
    ref_scaf_fp = None
    ref_scaf_smi = ""
    if reference_smiles:
        ref_mol = _resolve_reference_mol(rdk, reference_smiles)
        if ref_mol is None:
            raise ValueError(f"Invalid --reference SMILES: {reference_smiles!r}")
        ref_fp = allchem.GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=2048)
        ref_scaf = _safe_murcko_mol(rdk, ref_mol)
        if ref_scaf is not None and ref_scaf.GetNumAtoms() > 0:
            ref_scaf_fp = allchem.GetMorganFingerprintAsBitVect(ref_scaf, 2, nBits=2048)
            ref_scaf_smi = chem.MolToSmiles(ref_scaf, canonical=True)

    profiles: list[dict[str, Any]] = []
    for raw_smi in smiles_list:
        mol = chem.MolFromSmiles(raw_smi)
        if mol is None:
            profiles.append({"input_smiles": raw_smi, "valid": False})
            continue
        can = chem.MolToSmiles(mol, canonical=True)
        scaf = _safe_murcko_mol(rdk, mol)
        scaf_smi = chem.MolToSmiles(scaf, canonical=True) if scaf is not None and scaf.GetNumAtoms() > 0 else ""

        alerts = [entry.GetDescription() for entry in catalog.GetMatches(mol)]
        pains = [a for a in alerts if "PAINS" in a.upper() or "pains" in a.lower()]

        sa_val: float | None = None
        if sascorer_mod is not None:
            with contextlib.suppress(Exception):
                sa_val = round(float(sascorer_mod.calculateScore(mol)), 4)

        item: dict[str, Any] = {
            "input_smiles": raw_smi,
            "valid": True,
            "canonical_smiles": can,
            "formula": rdmd.CalcMolFormula(mol),
            "murcko_scaffold": scaf_smi,
            "num_fragments": len(chem.GetMolFrags(mol)),
            "radical_electrons": sum(int(a.GetNumRadicalElectrons()) for a in mol.GetAtoms()),
            "descriptors": {
                "MW": round(float(desc.MolWt(mol)), 3),
                "ExactMolWt": round(float(desc.ExactMolWt(mol)), 4),
                "cLogP": round(float(desc.MolLogP(mol)), 3),
                "TPSA": round(float(rdmd.CalcTPSA(mol)), 3),
                "HBD": int(rdmd.CalcNumHBD(mol)),
                "HBA": int(rdmd.CalcNumHBA(mol)),
                "RotatableBonds": int(rdmd.CalcNumRotatableBonds(mol)),
                "FormalCharge": int(chem.GetFormalCharge(mol)),
                "HeavyAtoms": int(mol.GetNumHeavyAtoms()),
                "RingCount": int(rdmd.CalcNumRings(mol)),
                "AromaticRings": int(rdmd.CalcNumAromaticRings(mol)),
                "Fsp3": round(float(rdmd.CalcFractionCSP3(mol)), 4),
                "QED": round(float(desc.qed(mol)), 4),
                "SA_Score": sa_val,
            },
            "alert_count": len(alerts),
            "pains_count": len(pains),
            "alerts": alerts,
        }

        if ref_mol is not None and ref_fp is not None:
            fp = allchem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            sim: dict[str, Any] = {
                "morgan_r2_tanimoto": round(float(ds.TanimotoSimilarity(fp, ref_fp)), 4),
            }
            if ref_scaf is not None and ref_scaf_fp is not None and scaf is not None and scaf.GetNumAtoms() > 0:
                if scaf_smi and scaf_smi == ref_scaf_smi:
                    sim["scaffold_tanimoto"] = 1.0
                    ref_n = int(ref_scaf.GetNumAtoms())
                    sim["scaffold_mcs_atoms"] = ref_n
                    sim["scaffold_mcs_coverage"] = 1.0
                    sim["scaffold_mcs_max_ratio"] = 1.0
                else:
                    scaf_fp = allchem.GetMorganFingerprintAsBitVect(scaf, 2, nBits=2048)
                    sim["scaffold_tanimoto"] = round(float(ds.TanimotoSimilarity(scaf_fp, ref_scaf_fp)), 4)
                    if rdfmcs is not None:
                        mcs = rdfmcs.FindMCS([ref_scaf, scaf], timeout=1)
                        ref_n = max(ref_scaf.GetNumAtoms(), 1)
                        max_n = max(ref_scaf.GetNumAtoms(), scaf.GetNumAtoms(), 1)
                        sim["scaffold_mcs_atoms"] = int(mcs.numAtoms)
                        sim["scaffold_mcs_coverage"] = round(mcs.numAtoms / ref_n, 4)
                        sim["scaffold_mcs_max_ratio"] = round(mcs.numAtoms / max_n, 4)
            else:
                sim["scaffold_tanimoto"] = 0.0
                sim["scaffold_mcs_atoms"] = 0
                sim["scaffold_mcs_coverage"] = 0.0
                sim["scaffold_mcs_max_ratio"] = 0.0
            item["reference_similarity"] = sim

        profiles.append(item)

    return {
        "ok": True,
        "schema": "md-chem-profile/1",
        "count": len(profiles),
        "valid_count": sum(1 for p in profiles if p["valid"]),
        "reference_smiles": reference_smiles,
        "profiles": profiles,
    }


def enumerate_analogs(
    parent_smiles: str,
    *,
    transforms: list[str] | None = None,
    max_analogs: int = 50,
) -> dict[str, Any]:
    """Pure-SMILES medicinal-chemistry analog / bioisostere enumerator (lazy RDKit)."""
    rdk = try_import_rdkit()
    if rdk is None:
        return missing_dependency_payload(
            package="rdkit",
            command="md-chem analogs",
            detail="RDKit is required for SMARTS bioisostere and analog enumeration.",
        )

    chem = rdk["Chem"]
    allchem = rdk["AllChem"]
    desc = rdk["Descriptors"]
    ds = rdk["DataStructs"]
    rdmd = rdk["rdMolDescriptors"]
    rxn_mod = importlib.import_module("rdkit.Chem.rdChemReactions")

    parent = chem.MolFromSmiles(parent_smiles)
    if parent is None:
        raise ValueError(f"Invalid parent SMILES: {parent_smiles!r}")
    parent_can = chem.MolToSmiles(parent, canonical=True)
    parent_fp = allchem.GetMorganFingerprintAsBitVect(parent, 2, nBits=2048)
    parent_mw = float(desc.MolWt(parent))
    parent_logp = float(desc.MolLogP(parent))
    parent_tpsa = float(rdmd.CalcTPSA(parent))

    selected_filter = set(transforms) if transforms else None
    seen: dict[str, dict[str, Any]] = {}

    for tname, tcat, smarts in _ANALOG_TRANSFORMS:
        if selected_filter is not None and tname not in selected_filter and tcat not in selected_filter:
            continue
        rxn = rxn_mod.ReactionFromSmarts(smarts)
        if rxn is None:
            continue
        try:
            products = rxn.RunReactants((parent,))
        except Exception:
            continue
        for prod_tuple in products:
            if not prod_tuple:
                continue
            pmol = prod_tuple[0]
            try:
                chem.SanitizeMol(pmol)
                can = chem.MolToSmiles(pmol, canonical=True)
            except Exception:
                continue
            if can == parent_can or can in seen:
                continue
            fp = allchem.GetMorganFingerprintAsBitVect(pmol, 2, nBits=2048)
            seen[can] = {
                "smiles": can,
                "transform": tname,
                "category": tcat,
                "tanimoto_to_parent": round(float(ds.TanimotoSimilarity(fp, parent_fp)), 4),
                "delta_mw": round(float(desc.MolWt(pmol)) - parent_mw, 2),
                "delta_clogp": round(float(desc.MolLogP(pmol)) - parent_logp, 3),
                "delta_tpsa": round(float(rdmd.CalcTPSA(pmol)) - parent_tpsa, 2),
            }
            if len(seen) >= max_analogs:
                break
        if len(seen) >= max_analogs:
            break

    analogs = sorted(seen.values(), key=lambda x: (-x["tanimoto_to_parent"], x["transform"], x["smiles"]))
    return {
        "ok": True,
        "schema": "md-chem-analogs/1",
        "parent_smiles": parent_can,
        "analog_count": len(analogs),
        "analogs": analogs[:max_analogs],
    }


def _extract_cand_meas(cand: dict[str, Any]) -> dict[str, float]:
    meas: dict[str, Any] = {}
    for k, v in cand.items():
        if k not in ("id", "parent_id", "name", "smiles", "measurements", "properties", "metrics", "is_baseline"):
            meas[k] = v
    for container_key in ("properties", "metrics", "measurements"):
        sub = cand.get(container_key)
        if isinstance(sub, dict):
            meas.update(sub)
    out: dict[str, float] = {}
    for k, v in meas.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            out[k] = float(v)
    return out


def _ref_edit_site_atoms(rdk: dict[str, Any], ref_mol: Any, cand_smi: str) -> set[int] | None:
    """Return reference heavy-atom indices modified/attached in candidate via RDKit MCS."""
    chem = rdk["Chem"]
    rdfmcs = rdk.get("rdFMCS")
    if rdfmcs is None or not cand_smi:
        return None
    cmol = chem.MolFromSmiles(cand_smi)
    if cmol is None:
        return None
    mcs = rdfmcs.FindMCS([ref_mol, cmol], timeout=1, ringMatchesRingOnly=True, completeRingsOnly=False)
    if mcs.numAtoms == 0:
        return None
    q = chem.MolFromSmarts(mcs.smartsString)
    if q is None:
        return None
    rmatch = ref_mol.GetSubstructMatch(q)
    if not rmatch:
        return None
    matched = set(rmatch)
    all_ref = set(range(ref_mol.GetNumAtoms()))
    removed = all_ref - matched
    # Include reference atoms whose degree changed (attachment points of new substituents)
    cmatch = cmol.GetSubstructMatch(q)
    changed_attach: set[int] = set()
    if cmatch and len(cmatch) == len(rmatch):
        for r_idx, c_idx in zip(rmatch, cmatch, strict=True):
            if ref_mol.GetAtomWithIdx(r_idx).GetDegree() != cmol.GetAtomWithIdx(c_idx).GetDegree():
                changed_attach.add(r_idx)
    return removed | changed_attach


def _predict_free_wilson_combo(
    combo_rows: list[dict[str, Any]],
    baselines: dict[str, float],
    rules: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute Free-Wilson additive profile, uncertainty-weighted LCB margin, and orthogonality."""
    k = len(combo_rows)
    all_eps: set[str] = set()
    for r in combo_rows:
        all_eps.update(r["measurements"])

    pred_meas: dict[str, float] = {}
    ep_uncertainties: dict[str, float] = {}
    for ep in sorted(all_eps):
        have_deltas = [r["deltas_from_baseline"][ep] for r in combo_rows if ep in r["deltas_from_baseline"]]
        if ep in baselines and len(have_deltas) == k:
            pred_meas[ep] = round(baselines[ep] + sum(have_deltas), 4)
            # Non-additivity uncertainty grows with sqrt(k-1) and magnitude of combined edits
            delta_scale = math.sqrt(sum(d * d for d in have_deltas))
            ep_uncertainties[ep] = round(0.15 * math.sqrt(max(1, k - 1)) * delta_scale, 4)
        else:
            vals = [r["measurements"][ep] for r in combo_rows if ep in r["measurements"]]
            pred_meas[ep] = round(sum(vals) / len(vals), 4) if vals else 0.0
            ep_uncertainties[ep] = 0.0

    pred_pass = 0
    pred_fail = 0
    pred_failed_eps: list[str] = []
    norm_margins: list[float] = []
    lcb_margins: list[float] = []

    if rules:
        for rule in rules:
            ep = rule["endpoint"]
            rr = _evaluate_single_rule(rule, pred_meas.get(ep))
            if rr["status"] == "pass":
                pred_pass += 1
            elif rr["status"] == "fail":
                pred_fail += 1
                pred_failed_eps.append(ep)
            nm = rr.get("normalized_margin")
            if isinstance(nm, (int, float)):
                nm_f = float(nm)
                norm_margins.append(nm_f)
                # Propagate normalized additive uncertainty into conservative LCB margin
                denom = max(abs(float(rule.get("scale") or rule.get("tolerance") or rule.get("threshold") or 1.0)), 1.0)
                norm_unc = ep_uncertainties.get(ep, 0.0) / denom
                lcb_margins.append(nm_f - 0.5 * norm_unc)

    worst_margin = round(min(norm_margins), 4) if norm_margins else None
    lcb_worst_margin = round(min(lcb_margins), 4) if lcb_margins else None
    mean_margin = round(sum(norm_margins) / len(norm_margins), 4) if norm_margins else None
    total_unc = round(math.sqrt(sum(u * u for u in ep_uncertainties.values())), 4) if ep_uncertainties else 0.0

    # Pairwise edit-site disjointness
    edit_sets = [r["edit_site_atoms"] for r in combo_rows]
    if all(es is not None for es in edit_sets) and any(edit_sets):
        disjoint = True
        for i in range(k):
            for j in range(i + 1, k):
                if set(edit_sets[i]) & set(edit_sets[j]):
                    disjoint = False
                    break
            if not disjoint:
                break
        sites_disjoint: bool | None = disjoint
    else:
        sites_disjoint = None

    return {
        "members": [r["id"] for r in combo_rows],
        "combo_size": k,
        "orthogonal_sites": sites_disjoint,
        "predicted_additive_pass_count": pred_pass,
        "predicted_additive_fail_count": pred_fail,
        "predicted_additive_failed_endpoints": pred_failed_eps,
        "predicted_worst_margin": worst_margin,
        "predicted_mean_margin": mean_margin,
        "additive_uncertainty": total_unc,
        "lcb_worst_margin": lcb_worst_margin,
        "predicted_additive_profile": pred_meas,
    }


def _mark_pareto_front(combos: list[dict[str, Any]]) -> None:
    """Mark non-dominated combinations over (fewest fails, highest LCB worst margin, lowest uncertainty)."""
    for i, ci in enumerate(combos):
        dominated = False
        fi = ci["predicted_additive_fail_count"]
        li = ci["lcb_worst_margin"] if ci["lcb_worst_margin"] is not None else -1e9
        ui = ci["additive_uncertainty"]
        for j, cj in enumerate(combos):
            if i == j:
                continue
            fj = cj["predicted_additive_fail_count"]
            lj = cj["lcb_worst_margin"] if cj["lcb_worst_margin"] is not None else -1e9
            uj = cj["additive_uncertainty"]
            if fj <= fi and lj >= li and uj <= ui and (fj < fi or lj > li or uj < ui):
                dominated = True
                break
        ci["pareto_front"] = not dominated


def analyze_mmp_sar(
    candidates: list[dict[str, Any]],
    *,
    rules_spec: dict[str, Any] | None = None,
    reference_smiles: str | None = None,
    max_combo_size: int = 3,
    top: int = 15,
) -> dict[str, Any]:
    """Matched Molecular Pair (MMP) delta attribution & 2-/3-site orthogonal Pareto combination finder."""
    rules: list[dict[str, Any]] = []
    baselines: dict[str, float] = {}
    if rules_spec:
        rules.extend(_normalize_rule_list(rules_spec.get("hard"), "hard"))
        rules.extend(_normalize_rule_list(rules_spec.get("hold"), "hold"))
        rules.extend(_normalize_rule_list(rules_spec.get("optimize"), "optimize"))
        for r in rules:
            b = r.get("baseline")
            if isinstance(b, (int, float)) and not isinstance(b, bool):
                baselines[r["endpoint"]] = float(b)

    # Also absorb baseline from any explicit baseline candidate row
    active_cands: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        cid = str(cand.get("id") or cand.get("parent_id") or cand.get("name") or f"cand_{idx + 1}")
        if cand.get("is_baseline") or cid.lower() in ("baseline", "reference", "parent"):
            for k, v in _extract_cand_meas(cand).items():
                baselines.setdefault(k, v)
            if reference_smiles is None and isinstance(cand.get("smiles"), str):
                reference_smiles = cand["smiles"]
            continue
        active_cands.append(cand)
    if not active_cands:
        active_cands = list(candidates)

    rdk = try_import_rdkit() if reference_smiles else None
    ref_mol = None
    ref_fp = None
    if rdk is not None and reference_smiles:
        ref_mol = _resolve_reference_mol(rdk, reference_smiles)
        if ref_mol is not None:
            ref_fp = rdk["AllChem"].GetMorganFingerprintAsBitVect(ref_mol, 2, nBits=2048)

    sc_by_id: dict[str, dict[str, Any]] = {}
    if rules_spec and active_cands:
        sc = evaluate_scorecard(rules_spec, active_cands)
        sc_by_id = {c["id"]: c for c in sc["candidates"]}

    rows: list[dict[str, Any]] = []
    for idx, cand in enumerate(active_cands):
        cid = str(cand.get("id") or cand.get("parent_id") or cand.get("name") or f"cand_{idx + 1}")
        smi = str(cand.get("smiles") or "")
        meas = _extract_cand_meas(cand)
        deltas = {ep: round(meas[ep] - baselines[ep], 4) for ep in sorted(meas) if ep in baselines}
        edit_atoms = _ref_edit_site_atoms(rdk, ref_mol, smi) if (rdk is not None and ref_mol is not None) else None
        tanimoto_to_ref: float | None = None
        if rdk is not None and ref_fp is not None and smi:
            cmol = rdk["Chem"].MolFromSmiles(smi)
            if cmol is not None:
                cfp = rdk["AllChem"].GetMorganFingerprintAsBitVect(cmol, 2, nBits=2048)
                tanimoto_to_ref = round(float(rdk["DataStructs"].TanimotoSimilarity(ref_fp, cfp)), 4)

        sc_rec = sc_by_id.get(cid)
        passed_eps = set()
        failed_eps = set()
        if sc_rec is not None:
            for rr in sc_rec["rule_results"]:
                if rr["status"] == "pass":
                    passed_eps.add(rr["endpoint"])
                elif rr["status"] == "fail":
                    failed_eps.add(rr["endpoint"])

        row_entry: dict[str, Any] = {
            "id": cid,
            "smiles": smi,
            "measurements": meas,
            "deltas_from_baseline": deltas,
            "passed_endpoints": sorted(passed_eps),
            "failed_endpoints": sorted(failed_eps),
            "failed_count": len(failed_eps),
            "edit_site_atoms": sorted(edit_atoms) if edit_atoms is not None else None,
        }
        if tanimoto_to_ref is not None:
            row_entry["tanimoto_to_ref"] = tanimoto_to_ref
        rows.append(row_entry)

    # 1. Identify complementary 2-site orthogonal pairs (preserved for backward compatibility)
    orthogonal_pairs: list[dict[str, Any]] = []
    for i in range(len(rows)):
        a = rows[i]
        pa, fa = set(a["passed_endpoints"]), set(a["failed_endpoints"])
        for j in range(i + 1, len(rows)):
            b = rows[j]
            pb, fb = set(b["passed_endpoints"]), set(b["failed_endpoints"])
            a_fixes_b = sorted(pa & fb)
            b_fixes_a = sorted(pb & fa)
            if not (a_fixes_b and b_fixes_a):
                continue
            pred = _predict_free_wilson_combo([a, b], baselines, rules)
            orthogonal_pairs.append(
                {
                    "pair": [a["id"], b["id"]],
                    "a_fixes_b_failures": a_fixes_b,
                    "b_fixes_a_failures": b_fixes_a,
                    **pred,
                }
            )

    # 2. Identify 3-site orthogonal combinations (when max_combo_size >= 3 and >= 3 rows)
    orthogonal_triples: list[dict[str, Any]] = []
    if max_combo_size >= 3 and len(rows) >= 3:
        # Cap candidate pool for triples to top 16 best individual performers to stay sub-second
        ranked_for_triples = sorted(rows, key=lambda r: (r["failed_count"], r["id"]))[:16]
        for a, b, c in itertools.combinations(ranked_for_triples, 3):
            # Require strict complementarity: each member fixes at least one failure of the others
            sets_p = [set(x["passed_endpoints"]) for x in (a, b, c)]
            sets_f = [set(x["failed_endpoints"]) for x in (a, b, c)]
            union_pass = sets_p[0] | sets_p[1] | sets_p[2]
            best_single_fails = min(x["failed_count"] for x in (a, b, c))
            if not all(sets_p[idx] & (sets_f[(idx + 1) % 3] | sets_f[(idx + 2) % 3]) for idx in range(3)):
                continue
            pred = _predict_free_wilson_combo([a, b, c], baselines, rules)
            # Only surface triples that strictly improve predicted fails over best single member
            if pred["predicted_additive_fail_count"] < best_single_fails or (
                pred["predicted_additive_fail_count"] == 0 and len(union_pass) > max(len(s) for s in sets_p)
            ):
                orthogonal_triples.append(pred)

    all_combos = list(orthogonal_pairs) + list(orthogonal_triples)
    _mark_pareto_front(all_combos)

    def _combo_sort_key(p: dict[str, Any]) -> tuple[Any, ...]:
        lcb = p["lcb_worst_margin"] if p["lcb_worst_margin"] is not None else -1e9
        return (
            p["predicted_additive_fail_count"],
            0 if p.get("pareto_front") else 1,
            0 if p["orthogonal_sites"] is True else 1,
            -lcb,
            p["combo_size"],
            -p["predicted_additive_pass_count"],
            p["members"],
        )

    orthogonal_pairs.sort(key=_combo_sort_key)
    all_combos.sort(key=_combo_sort_key)
    limit = max(1, int(top))

    return {
        "ok": True,
        "schema": "md-chem-mmp/1",
        "baseline": baselines,
        "candidate_count": len(rows),
        "candidates": rows,
        "orthogonal_combination_pairs": orthogonal_pairs[:limit],
        "orthogonal_combinations": all_combos[:limit],
        "pareto_front_count": sum(1 for c in all_combos if c.get("pareto_front")),
    }


def _load_funnel_candidate_pool(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    suf = p.suffix.lower()
    if suf in (".json", ".jsonl"):
        text = p.read_text(encoding="utf-8").strip()
        if not text:
            return []
        if suf == ".jsonl":
            rows: list[dict[str, Any]] = []
            for idx, ln in enumerate(text.splitlines()):
                if not ln.strip():
                    continue
                parsed = json.loads(ln)
                if isinstance(parsed, str):
                    rows.append({"id": f"pool_{idx + 1}", "smiles": parsed})
                elif isinstance(parsed, dict):
                    rows.append(parsed)
            return rows
        raw = json.loads(text)
        if isinstance(raw, list):
            out: list[dict[str, Any]] = []
            for idx, item in enumerate(raw):
                if isinstance(item, str):
                    out.append({"id": f"pool_{idx + 1}", "smiles": item})
                elif isinstance(item, dict):
                    out.append(item)
            return out
        return _load_candidates_json(p)

    parsed_lines = parse_smiles_lines(p)
    return [
        {
            "id": label or f"pool_{idx + 1}",
            "smiles": smi,
            "transform": "candidate_pool",
            "category": "external_pool",
        }
        for idx, (smi, label) in enumerate(parsed_lines)
    ]


_SHORTHAND_FUNNEL_RULES: tuple[tuple[str, str, str], ...] = (
    ("min_tanimoto", "tanimoto_similarity", ">="),
    ("max_tanimoto", "tanimoto_similarity", "<="),
    ("max_mcs", "scaffold_mcs_max_ratio", "<="),
    ("min_mcs", "scaffold_mcs_max_ratio", ">="),
    ("max_mw", "MW", "<="),
    ("min_mw", "MW", ">="),
    ("max_clogp", "cLogP", "<="),
    ("min_clogp", "cLogP", ">="),
    ("max_tpsa", "TPSA", "<="),
    ("min_tpsa", "TPSA", ">="),
    ("max_rotatable_bonds", "RotatableBonds", "<="),
    ("max_hbd", "HBD", "<="),
    ("max_hba", "HBA", "<="),
    ("max_sa_score", "SA_Score", "<="),
    ("max_pains", "pains_count", "<="),
    ("max_alerts", "alert_count", "<="),
    ("min_qed", "QED", ">="),
)


def _extract_funnel_rules(rules_spec: dict[str, Any]) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    rules.extend(_normalize_rule_list(rules_spec.get("hard"), "hard"))
    rules.extend(_normalize_rule_list(rules_spec.get("hold"), "hold"))
    rules.extend(_normalize_rule_list(rules_spec.get("optimize"), "optimize"))

    for key, endpoint, op in _SHORTHAND_FUNNEL_RULES:
        val = _to_float(rules_spec.get(key))
        if val is not None:
            rules.append(
                {
                    "category": "hard",
                    "endpoint": endpoint,
                    "op": op,
                    "threshold": val,
                }
            )
    return rules


def _build_local_funnel_measurements(
    prof: dict[str, Any],
    extra_meas: dict[str, float],
) -> tuple[dict[str, float], dict[str, float]]:
    """Build exact and lowercased local measurement maps for flexible rule-endpoint resolution."""
    desc_map = prof.get("descriptors") or {}
    exact: dict[str, float] = {}
    for k, v in desc_map.items():
        fv = _to_float(v)
        if fv is not None:
            exact[k] = fv

    exact["alert_count"] = float(prof.get("alert_count", 0))
    exact["pains_count"] = float(prof.get("pains_count", 0))
    exact["num_fragments"] = float(prof.get("num_fragments", 1))
    exact["radical_electrons"] = float(prof.get("radical_electrons", 0))

    aliases: dict[str, str] = {
        "mw": "MW",
        "molwt": "MW",
        "molecular_weight": "MW",
        "exact_mw": "ExactMolWt",
        "clogp": "cLogP",
        "logp": "cLogP",
        "mollogp": "cLogP",
        "tpsa": "TPSA",
        "hbd": "HBD",
        "num_hbd": "HBD",
        "hba": "HBA",
        "num_hba": "HBA",
        "rotatable_bonds": "RotatableBonds",
        "rot_bonds": "RotatableBonds",
        "formal_charge": "FormalCharge",
        "charge": "FormalCharge",
        "heavy_atoms": "HeavyAtoms",
        "ring_count": "RingCount",
        "rings": "RingCount",
        "aromatic_rings": "AromaticRings",
        "fsp3": "Fsp3",
        "qed": "QED",
        "sa_score": "SA_Score",
        "sa": "SA_Score",
        "synthetic_accessibility": "SA_Score",
        "pains": "pains_count",
        "alerts": "alert_count",
        "structural_alerts": "alert_count",
        "fragments": "num_fragments",
    }
    for alias_k, target_k in aliases.items():
        if target_k in exact:
            exact.setdefault(alias_k, exact[target_k])

    sim = prof.get("reference_similarity")
    if isinstance(sim, dict):
        tan = _to_float(sim.get("morgan_r2_tanimoto"))
        if tan is not None:
            for tk in (
                "morgan_r2_tanimoto",
                "tanimoto",
                "tanimoto_similarity",
                "morgan_tanimoto",
                "similarity_to_reference",
                "tanimoto_to_reference",
                "tanimoto_to_ref",
            ):
                exact[tk] = tan
        scaf_tan = _to_float(sim.get("scaffold_tanimoto"))
        if scaf_tan is not None:
            exact["scaffold_tanimoto"] = scaf_tan
        mcs_atoms = _to_float(sim.get("scaffold_mcs_atoms"))
        if mcs_atoms is not None:
            exact["scaffold_mcs_atoms"] = mcs_atoms
            exact["mcs_atoms"] = mcs_atoms
        mcs_cov = _to_float(sim.get("scaffold_mcs_coverage"))
        if mcs_cov is not None:
            exact["scaffold_mcs_coverage"] = mcs_cov
            exact["mcs_coverage"] = mcs_cov
        mcs_max = _to_float(sim.get("scaffold_mcs_max_ratio"))
        if mcs_max is not None:
            for mk in ("scaffold_mcs_max_ratio", "mcs_ratio", "mcs_fraction", "murcko_mcs"):
                exact[mk] = mcs_max

    # Caller-supplied measured values take precedence over defaults
    for k, v in extra_meas.items():
        exact[k] = v

    lower_lookup = {k.lower(): v for k, v in exact.items()}
    return exact, lower_lookup


def screen_analog_funnel(
    parent_smiles: str = "",
    *,
    rules_spec: dict[str, Any],
    candidate_pool: list[str | dict[str, Any]] | None = None,
    reference_smiles: str | None = None,
    max_analogs: int = 40,
    top: int = 6,
    transforms: list[str] | None = None,
) -> dict[str, Any]:
    """Compiled medicinal-chemistry SOP funnel: enumerate/load -> gate -> cluster orthogonal sites -> Top-K + ARBITER counterexamples."""
    rdk = try_import_rdkit()
    if rdk is None:
        return missing_dependency_payload(
            package="rdkit",
            command="md-chem funnel",
            detail="RDKit is required for analog enumeration, local gate profiling, and orthogonal edit-site clustering.",
        )

    parent_clean = str(parent_smiles or "").strip()
    if not parent_clean and not candidate_pool:
        raise ValueError("Provide a non-empty --smiles parent and/or --candidates pool.")

    chem = rdk["Chem"]
    raw_entries: list[dict[str, Any]] = []
    parent_can: str | None = None

    if parent_clean:
        enum_res = enumerate_analogs(
            parent_clean,
            transforms=transforms,
            max_analogs=max(1, int(max_analogs)),
        )
        parent_can = enum_res.get("parent_smiles")
        for idx, ana in enumerate(enum_res.get("analogs") or []):
            raw_entries.append(
                {
                    "id": f"ana_{idx + 1}",
                    "smiles": ana["smiles"],
                    "transform": ana["transform"],
                    "category": ana["category"],
                    "source": "enumerated_analog",
                    "extra_meas": {},
                }
            )

    for idx, item in enumerate(candidate_pool or []):
        if isinstance(item, str):
            s_clean = item.strip()
            if s_clean:
                raw_entries.append(
                    {
                        "id": f"pool_{idx + 1}",
                        "smiles": s_clean,
                        "transform": "candidate_pool",
                        "category": "external_pool",
                        "source": "candidate_pool",
                        "extra_meas": {},
                    }
                )
        elif isinstance(item, dict):
            s_clean = str(item.get("smiles") or "").strip()
            if not s_clean:
                continue
            raw_entries.append(
                {
                    "id": str(item.get("id") or item.get("name") or f"pool_{idx + 1}"),
                    "smiles": s_clean,
                    "transform": str(item.get("transform") or "candidate_pool"),
                    "category": str(item.get("category") or "external_pool"),
                    "source": "candidate_pool",
                    "extra_meas": _extract_cand_meas(item),
                }
            )

    effective_ref = (reference_smiles or "").strip() or (parent_can or parent_clean or None)
    ref_mol = None
    ref_sym_ranks: list[int] | None = None
    if effective_ref:
        ref_mol = _resolve_reference_mol(rdk, effective_ref)
        if ref_mol is None:
            raise ValueError(f"Invalid --reference molecule: {effective_ref!r}")
        ref_sym_ranks = [int(r) for r in chem.CanonicalRankAtoms(ref_mol, breakTies=False)]

    rules = _extract_funnel_rules(rules_spec)
    profile_res = profile_molecules(
        [entry["smiles"] for entry in raw_entries],
        reference_smiles=effective_ref,
    )
    profiles = profile_res["profiles"]

    seen_can: set[str] = set()
    passing: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    gate_fail_counts: Counter[str] = Counter()
    transform_fail_buckets: dict[tuple[str, str], dict[str, Any]] = {}

    def _record_rejection(
        entry: dict[str, Any],
        can_smi: str,
        failed_rules: list[dict[str, Any]],
    ) -> None:
        worst_r = min(
            failed_rules,
            key=lambda r: float(r["normalized_margin"])
            if isinstance(r.get("normalized_margin"), (int, float))
            else -1e9,
        )
        failed_gates = [f"{r['category']}:{r['endpoint']}" for r in failed_rules]
        for fg in failed_gates:
            gate_fail_counts[fg] += 1
            key = (entry["transform"], fg)
            tb = transform_fail_buckets.setdefault(
                key,
                {
                    "transform": entry["transform"],
                    "category": entry["category"],
                    "failed_gate": fg,
                    "count": 0,
                    "worst_normalized_margin": None,
                    "counterexample_smiles": can_smi,
                    "observed_value": None,
                },
            )
            tb["count"] += 1
        wm = worst_r.get("normalized_margin")
        wkey = (entry["transform"], f"{worst_r['category']}:{worst_r['endpoint']}")
        wtb = transform_fail_buckets[wkey]
        if wtb["worst_normalized_margin"] is None or (
            isinstance(wm, (int, float)) and float(wm) < float(wtb["worst_normalized_margin"])
        ):
            wtb["worst_normalized_margin"] = wm
            wtb["counterexample_smiles"] = can_smi
            wtb["observed_value"] = worst_r.get("value")

        rejected.append(
            {
                "id": entry["id"],
                "smiles": can_smi,
                "transform": entry["transform"],
                "category": entry["category"],
                "failed_gates": failed_gates,
                "worst_gate": f"{worst_r['category']}:{worst_r['endpoint']}",
                "worst_normalized_margin": wm,
                "observed_value": worst_r.get("value"),
            }
        )

    evaluated_unique = 0
    for entry, prof in zip(raw_entries, profiles, strict=True):
        if not prof.get("valid"):
            evaluated_unique += 1
            _record_rejection(
                entry,
                entry["smiles"],
                [
                    {
                        "category": "hard",
                        "endpoint": "valid_smiles",
                        "status": "fail",
                        "value": 0.0,
                        "raw_margin": -1.0,
                        "normalized_margin": -1.0,
                    }
                ],
            )
            continue

        can_smi = str(prof["canonical_smiles"])
        if can_smi in seen_can or (parent_can and can_smi == parent_can and entry["source"] == "enumerated_analog"):
            continue
        seen_can.add(can_smi)
        evaluated_unique += 1

        sanity_failures: list[dict[str, Any]] = []
        if int(prof.get("num_fragments", 1)) > 1:
            sanity_failures.append(
                {
                    "category": "hard",
                    "endpoint": "single_fragment",
                    "status": "fail",
                    "value": float(prof["num_fragments"]),
                    "raw_margin": float(1 - int(prof["num_fragments"])),
                    "normalized_margin": float(1 - int(prof["num_fragments"])),
                }
            )
        if int(prof.get("radical_electrons", 0)) > 0:
            sanity_failures.append(
                {
                    "category": "hard",
                    "endpoint": "no_radicals",
                    "status": "fail",
                    "value": float(prof["radical_electrons"]),
                    "raw_margin": -float(prof["radical_electrons"]),
                    "normalized_margin": -float(prof["radical_electrons"]),
                }
            )

        exact_meas, lower_meas = _build_local_funnel_measurements(prof, entry["extra_meas"])
        rule_results: list[dict[str, Any]] = list(sanity_failures)
        for rule in rules:
            ep = rule["endpoint"]
            val = exact_meas.get(ep)
            if val is None:
                val = lower_meas.get(ep.lower())
            rule_results.append(_evaluate_single_rule(rule, val))

        failed_local = [r for r in rule_results if r["status"] == "fail"]
        if failed_local:
            _record_rejection(entry, can_smi, failed_local)
            continue

        evaluated_local = [r for r in rule_results if r["status"] == "pass"]
        pending_oracle = [r["endpoint"] for r in rule_results if r["status"] == "missing"]
        margins = [
            float(r["normalized_margin"])
            for r in evaluated_local
            if isinstance(r.get("normalized_margin"), (int, float))
        ]
        qed_val = float(prof["descriptors"]["QED"])
        sa_val = _to_float(prof["descriptors"].get("SA_Score"))
        worst_margin = round(min(margins), 6) if margins else round(qed_val, 6)
        worst_rule = (
            min(
                (r for r in evaluated_local if isinstance(r.get("normalized_margin"), (int, float))),
                key=lambda r: float(r["normalized_margin"]),
            )
            if margins
            else None
        )

        edit_atoms = (
            _ref_edit_site_atoms(rdk, ref_mol, can_smi)
            if ref_mol is not None
            else None
        )
        if edit_atoms and ref_sym_ranks is not None:
            sym_site = sorted({ref_sym_ranks[i] for i in edit_atoms if 0 <= i < len(ref_sym_ranks)})
            cluster_id = f"ref_site:{','.join(str(x) for x in sym_site)}"
        elif edit_atoms:
            cluster_id = f"ref_atoms:{','.join(str(x) for x in sorted(edit_atoms))}"
        else:
            scaf = prof.get("murcko_scaffold") or can_smi
            cluster_id = f"scaffold:{scaf}|cat:{entry['category']}"

        tan_ref = None
        if isinstance(prof.get("reference_similarity"), dict):
            tan_ref = prof["reference_similarity"].get("morgan_r2_tanimoto")

        passing.append(
            {
                "id": entry["id"],
                "smiles": can_smi,
                "transform": entry["transform"],
                "category": entry["category"],
                "source": entry["source"],
                "edit_site_cluster": cluster_id,
                "edit_site_atoms": sorted(edit_atoms) if edit_atoms is not None else None,
                "murcko_scaffold": prof.get("murcko_scaffold", ""),
                "tanimoto_to_reference": tan_ref,
                "worst_normalized_margin": worst_margin,
                "worst_gate": f"{worst_rule['category']}:{worst_rule['endpoint']}" if worst_rule else None,
                "evaluated_gate_count": len(evaluated_local),
                "pending_oracle_endpoints": pending_oracle,
                "descriptors": prof["descriptors"],
                "alert_count": prof["alert_count"],
                "pains_count": prof["pains_count"],
                "_sort_sa": sa_val if sa_val is not None else 99.0,
            }
        )

    # Cluster passing candidates by orthogonal edit sites and sort within each cluster by margin headroom
    clusters_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cand in passing:
        clusters_map[cand["edit_site_cluster"]].append(cand)

    for clist in clusters_map.values():
        clist.sort(
            key=lambda c: (
                -float(c["worst_normalized_margin"]),
                -float(c["descriptors"]["QED"]),
                float(c["_sort_sa"]),
                c["smiles"],
            )
        )

    ordered_cluster_ids = sorted(
        clusters_map.keys(),
        key=lambda cid: (
            -float(clusters_map[cid][0]["worst_normalized_margin"]),
            -float(clusters_map[cid][0]["descriptors"]["QED"]),
            cid,
        ),
    )

    limit = max(1, int(top))
    selected: list[dict[str, Any]] = []
    round_idx = 0
    while len(selected) < limit:
        added_in_round = False
        for cid in ordered_cluster_ids:
            members = clusters_map[cid]
            if round_idx < len(members):
                picked = dict(members[round_idx])
                picked.pop("_sort_sa", None)
                picked["cluster_rank"] = round_idx + 1
                selected.append(picked)
                added_in_round = True
                if len(selected) >= limit:
                    break
        if not added_in_round:
            break
        round_idx += 1

    for cand in passing:
        cand.pop("_sort_sa", None)

    cluster_summaries = [
        {
            "cluster_id": cid,
            "passing_count": len(clusters_map[cid]),
            "top_candidate_id": clusters_map[cid][0]["id"],
            "top_smiles": clusters_map[cid][0]["smiles"],
            "top_transform": clusters_map[cid][0]["transform"],
            "top_worst_normalized_margin": clusters_map[cid][0]["worst_normalized_margin"],
            "transforms_in_cluster": sorted({m["transform"] for m in clusters_map[cid]}),
        }
        for cid in ordered_cluster_ids
    ]

    transform_regimes = sorted(
        transform_fail_buckets.values(),
        key=lambda item: (-int(item["count"]), item["transform"], item["failed_gate"]),
    )
    rejected.sort(
        key=lambda r: (
            float(r["worst_normalized_margin"])
            if isinstance(r.get("worst_normalized_margin"), (int, float))
            else -1e9,
            r["smiles"],
        )
    )

    return {
        "ok": True,
        "schema": "md-chem-funnel/1",
        "parent_smiles": parent_can or (parent_clean or None),
        "reference": effective_ref,
        "input_count": len(raw_entries),
        "evaluated_count": evaluated_unique,
        "passing_count": len(passing),
        "rejected_count": len(rejected),
        "orthogonal_cluster_count": len(ordered_cluster_ids),
        "top_k": limit,
        "shortlist": selected,
        "top_k_for_oracle": selected,
        "clusters": cluster_summaries,
        "arbiter_counterexamples": {
            "rejected_count": len(rejected),
            "failure_counts_by_gate": dict(gate_fail_counts),
            "transform_failure_regimes": transform_regimes[:15],
            "counterexamples": rejected[:15],
        },
    }


def protonate_smiles_at_ph(
    smiles_list: list[str],
    *,
    ph: float = 7.4,
    ph_tolerance: float = 0.5,
    max_variants: int = 8,
) -> dict[str, Any]:
    """Audit and enumerate physiological pH protonation microspecies via lazy Dimorphite-DL/RDKit."""
    rdk = try_import_rdkit()
    if rdk is None:
        return missing_dependency_payload(package="rdkit", command="md-chem protonate")
    Chem = importlib.import_module("rdkit.Chem")

    dimorphite = None
    backend = "rdkit_fallback"
    try:
        dimorphite = importlib.import_module("dimorphite_dl")
        if hasattr(dimorphite, "protonate_smiles") or hasattr(dimorphite, "DimorphiteDL"):
            backend = "dimorphite_dl"
    except Exception:
        dimorphite = None

    min_ph = round(float(ph) - float(ph_tolerance), 3)
    max_ph = round(float(ph) + float(ph_tolerance), 3)
    records: list[dict[str, Any]] = []
    mismatch_count = 0

    for idx, raw in enumerate(smiles_list):
        smi = str(raw or "").strip()
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            records.append({"index": idx, "input_smiles": smi, "valid": False, "error": "INVALID_SMILES"})
            continue
        can_in = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        q_in = int(Chem.GetFormalCharge(mol))
        raw_vars: list[str] = []
        if dimorphite is not None:
            try:
                if hasattr(dimorphite, "protonate_smiles"):
                    raw_vars = list(
                        dimorphite.protonate_smiles(
                            can_in,
                            ph_min=min_ph,
                            ph_max=max_ph,
                            max_variants=int(max_variants),
                            precision=0.5,
                        )
                        or []
                    )
                elif hasattr(dimorphite, "DimorphiteDL"):
                    runner = dimorphite.DimorphiteDL(
                        min_ph=min_ph,
                        max_ph=max_ph,
                        max_variants=int(max_variants),
                        pka_precision=0.5,
                    )
                    raw_vars = list(runner.protonate(can_in) or [])
            except Exception:
                raw_vars = []

        variants: list[dict[str, Any]] = []
        seen: set[str] = set()
        for v in raw_vars or [can_in]:
            vm = Chem.MolFromSmiles(str(v))
            if vm is None:
                continue
            vcan = Chem.MolToSmiles(vm, isomericSmiles=True, canonical=True)
            if vcan in seen:
                continue
            seen.add(vcan)
            variants.append({"smiles": vcan, "formal_charge": int(Chem.GetFormalCharge(vm))})
        if not variants:
            variants = [{"smiles": can_in, "formal_charge": q_in}]

        valid_charges = {v["formal_charge"] for v in variants}
        if q_in in valid_charges:
            dominant = next(v for v in variants if v["formal_charge"] == q_in)
            mismatch = False
        else:
            dominant = variants[0]
            mismatch = True
            mismatch_count += 1

        records.append(
            {
                "index": idx,
                "input_smiles": can_in,
                "valid": True,
                "input_formal_charge": q_in,
                "dominant_smiles": dominant["smiles"],
                "dominant_formal_charge": dominant["formal_charge"],
                "charge_mismatch": mismatch,
                "variants": variants,
            }
        )

    return {
        "ok": True,
        "schema": "md-chem-protonate/1",
        "backend": backend,
        "ph": float(ph),
        "ph_range": [min_ph, max_ph],
        "count": len(records),
        "charge_mismatch_count": mismatch_count,
        "records": records,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="md-chem",
        description="Stateless constraint scorecard, RDKit molecular profiler, MMP SAR delta analyzer, analog enumerator, and SOP funnel.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_sc = sub.add_parser("scorecard", help="Pure-math factual constraint & hold-constant margin scorecard.")
    p_sc.add_argument("--rules", required=True, help="JSON file defining {optimize, hold, hard} rules.")
    p_sc.add_argument("--candidates", required=True, help="JSON/JSONL file of measured candidate records.")
    p_sc.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    p_mmp = sub.add_parser("mmp", help="Matched Molecular Pair delta attribution & 2-/3-site Pareto combination finder.")
    p_mmp.add_argument("--candidates", required=True, help="JSON/JSONL file of measured candidate records.")
    p_mmp.add_argument("--rules", default=None, help="Optional JSON rules file for pass/fail and additive prediction.")
    p_mmp.add_argument("--reference", default=None, help="Optional parent/reference SMILES for MCS edit-site orthogonality.")
    p_mmp.add_argument("--max-combo-size", type=int, default=3, choices=(2, 3), help="Max orthogonal edit combination size (2 or 3, default: 3).")
    p_mmp.add_argument("--top", type=int, default=15, help="Max ranked combinations to return (default: 15).")
    p_mmp.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    p_prof = sub.add_parser("profile", help="RDKit validity, descriptors, PAINS/Brenk alerts, and reference similarity.")
    p_prof.add_argument("--smiles", nargs="*", default=[], help="One or more SMILES strings.")
    p_prof.add_argument("--input", default=None, help="Optional file of SMILES (.smi/.txt/.csv/.tsv/.json).")
    p_prof.add_argument("--reference", default=None, help="Optional reference SMILES for Tanimoto & Murcko scaffold MCS.")
    p_prof.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    p_ana = sub.add_parser("analogs", help="Pure-SMILES medicinal-chemistry analog / bioisostere enumerator.")
    p_ana.add_argument("--smiles", required=True, help="Parent SMILES string.")
    p_ana.add_argument("--transforms", default=None, help="Comma-separated transform names or categories (default: all).")
    p_ana.add_argument("--max-analogs", type=int, default=50, help="Maximum unique analogs to return (default: 50).")
    p_ana.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    p_fun = sub.add_parser(
        "funnel",
        help="Compiled SOP funnel: enumerate/load analogs, filter hard gates, cluster orthogonal edit sites, and emit ARBITER counterexamples.",
    )
    p_fun.add_argument("--smiles", default="", help="Parent SMILES string (or empty string when screening --candidates).")
    p_fun.add_argument("--candidates", default=None, help="Optional candidate pool file (.json/.jsonl/.smi/.txt/.csv).")
    p_fun.add_argument("--rules", required=True, help="JSON rules file defining local hard/hold/optimize gates.")
    p_fun.add_argument("--reference", default=None, help="Optional reference SDF/PDB/SMI/SMILES for Tanimoto & MCS edit-site clustering.")
    p_fun.add_argument("--max-analogs", type=int, default=40, help="Maximum analogs to enumerate from --smiles (default: 40).")
    p_fun.add_argument("--top", type=int, default=6, help="Maximum orthogonal-site diverse winners to shortlist (default: 6).")
    p_fun.add_argument("--transforms", default=None, help="Optional comma-separated transform names or categories.")
    p_fun.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    p_prot = sub.add_parser(
        "protonate",
        help="Audit and enumerate physiological pH protonation microspecies via lazy Dimorphite-DL.",
    )
    p_prot.add_argument("--smiles", nargs="*", default=[], help="One or more SMILES strings.")
    p_prot.add_argument("--input", default=None, help="Optional file of SMILES (.smi/.txt/.csv/.tsv/.json).")
    p_prot.add_argument("--ph", type=float, default=7.4, help="Target physiological pH (default: 7.4).")
    p_prot.add_argument("--ph-tolerance", type=float, default=0.5, help="Half-width of pH window (default: 0.5).")
    p_prot.add_argument("--max-variants", type=int, default=8, help="Max protonation variants per molecule (default: 8).")
    p_prot.add_argument("--json", action="store_true", help="Emit JSON output (always enabled).")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.subcommand == "scorecard":
            rules_spec = json.loads(Path(args.rules).read_text(encoding="utf-8"))
            candidates = _load_candidates_json(args.candidates)
            result = evaluate_scorecard(rules_spec, candidates)
        elif args.subcommand == "mmp":
            rules_spec = json.loads(Path(args.rules).read_text(encoding="utf-8")) if args.rules else None
            candidates = _load_candidates_json(args.candidates)
            result = analyze_mmp_sar(
                candidates,
                rules_spec=rules_spec,
                reference_smiles=args.reference,
                max_combo_size=args.max_combo_size,
                top=args.top,
            )
        elif args.subcommand == "profile":
            smis = list(args.smiles or [])
            if args.input:
                smis.extend(s for s, _ in parse_smiles_lines(args.input))
            if not smis:
                raise ValueError("Provide at least one SMILES via --smiles or --input.")
            result = profile_molecules(smis, reference_smiles=args.reference)
        elif args.subcommand == "analogs":
            tlist = [t.strip() for t in args.transforms.split(",") if t.strip()] if args.transforms else None
            result = enumerate_analogs(args.smiles, transforms=tlist, max_analogs=args.max_analogs)
        elif args.subcommand == "funnel":
            rules_spec = json.loads(Path(args.rules).read_text(encoding="utf-8"))
            pool = _load_funnel_candidate_pool(args.candidates) if args.candidates else None
            tlist = [t.strip() for t in args.transforms.split(",") if t.strip()] if args.transforms else None
            result = screen_analog_funnel(
                args.smiles,
                rules_spec=rules_spec,
                candidate_pool=pool,
                reference_smiles=args.reference,
                max_analogs=args.max_analogs,
                top=args.top,
                transforms=tlist,
            )
        elif args.subcommand == "protonate":
            smis = list(args.smiles or [])
            if args.input:
                smis.extend(s for s, _ in parse_smiles_lines(args.input))
            if not smis:
                raise ValueError("Provide at least one SMILES via --smiles or --input.")
            result = protonate_smiles_at_ph(
                smis,
                ph=args.ph,
                ph_tolerance=args.ph_tolerance,
                max_variants=args.max_variants,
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
