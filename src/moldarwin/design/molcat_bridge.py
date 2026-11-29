"""Permanent cross-pillar MolCat -> Design Brain execution bridge.

Connects real installed MolCat-tier chemistry, ADMET, medicinal-chemistry alert, and
purchasable-catalog similarity backends directly into ``moldarwin.design.dmta`` so
autonomous drug-design agents leverage trained models and verified supplier catalogs by
default instead of falling back to crude 2D heuristics:

  1. ``admet-ai`` (41 TDC endpoints: hERG, AqSolDB solubility, Caco-2, DILI, AMES, CYP,
     BBB, clearance, half-life) executed either in-process or via an isolated worker venv
     (``MOLDARWIN_ADMET_PYTHON`` / ``<runtime>/admet-venv/bin/python``) on CPU by default
     so PyTorch never conflicts with PRISM/OpenMM/GROMACS or steals training GPUs.
  2. ``medchem`` & ``chembl_structure_pipeline`` for industrial-grade medicinal-chemistry
     structural alerts and parent standardization.
  3. Local SQLite building-block catalog (+ optional ``FPSim2`` HDF5 index) for exact
     catalog verification AND purchasable nearest-neighbor rescue.
  4. Honest degradation (Hard Constraint 7): absent packages are reported explicitly as
     ``unavailable`` and never fabricated.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from moldarwin.design.dmta import score_drug_design_mpo
from moldarwin.evolve.catalog import lookup_exact_smiles, search_similar_in_catalog
from moldarwin.runtime.environment import (
    discover_capability_assets,
    resolve_admet_python,
)

MOLCAT_BRIDGE_SCHEMA = "moldarwin-molcat-profile/1"
ADMET_AI_SCHEMA = "moldarwin-admet-ai/1"
MEDCHEM_BATCH_SCHEMA = "moldarwin-medchem-batch/1"

#: Canonical ADMET-AI endpoint column names -> concise MolDarwin keys (Evidence: literature / TDC).
_ADMET_AI_KEY_MAP: dict[str, str] = {
    "hERG": "herg_prob",
    "Solubility_AqSolDB": "solubility_aqsoldb",
    "Caco2_Wang": "caco2_wang",
    "BBB_Martins": "bbb_martins",
    "DILI": "dili_prob",
    "AMES": "ames_prob",
    "CYP3A4_Veith": "cyp3a4_inhib_prob",
    "CYP2D6_Veith": "cyp2d6_inhib_prob",
    "CYP2C9_Veith": "cyp2c9_inhib_prob",
    "Half_Life_Obach": "half_life_obach_h",
    "Clearance_Hepatocyte_AZ": "clearance_hep_az",
    "Bioavailability_Ma": "bioavailability_ma_prob",
}

#: One-shot isolated subprocess worker script for ADMET-AI (reads JSON SMILES array on stdin).
_ADMET_WORKER_CODE = r"""
import importlib.metadata, json, sys
from admet_ai import ADMETModel

payload = json.loads(sys.stdin.read())
smiles = payload.get("smiles", [])
if not smiles:
    print(json.dumps({"version": importlib.metadata.version("admet_ai"), "rows": []}))
    sys.exit(0)
model = ADMETModel()
df = model.predict(smiles=smiles)
rows = []
for smi in smiles:
    if smi in df.index:
        raw = df.loc[smi]
        if hasattr(raw, "iloc") and getattr(raw, "ndim", 1) > 1:
            raw = raw.iloc[0]
        rec = {str(k): (float(v) if isinstance(v, (int, float)) else None) for k, v in raw.to_dict().items()}
    else:
        rec = {}
    rows.append(rec)
print(json.dumps({"version": importlib.metadata.version("admet_ai"), "rows": rows}))
"""


def probe_molcat_backends(
    *,
    admet_python: str | Path | None = None,
    catalog_db: str | Path | None = None,
) -> dict[str, Any]:
    """Return an honest readiness summary of live MolCat-tier design backends."""
    return discover_capability_assets(admet_python=admet_python, catalog_db=catalog_db)


def _normalize_admet_row(raw_row: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for col, key in _ADMET_AI_KEY_MAP.items():
        if col in raw_row and raw_row[col] is not None:
            out[key] = round(float(raw_row[col]), 4)
    return out


def run_admet_ai_predictions(
    smiles_list: Sequence[str],
    *,
    admet_python: str | Path | None = None,
    timeout_s: int = 300,
    allow_gpu: bool = False,
) -> dict[str, Any]:
    """Predict 41 TDC ADMET endpoints via in-process ``admet_ai`` or an isolated worker venv.

    Defaults to ``CUDA_VISIBLE_DEVICES=""`` in isolated worker mode so CPU batch ADMET
    inference never interferes with training or MD/FEP GPUs.
    """
    clean_smiles = [str(s) for s in smiles_list]
    if not clean_smiles:
        return {
            "schema": ADMET_AI_SCHEMA,
            "status": "ran",
            "mode": "empty",
            "version": None,
            "predictions": [],
        }

    # Mode 1: In-process when admet_ai is directly installed and no explicit isolated python overrides it.
    if admet_python is None and importlib.util.find_spec("admet_ai") is not None:
        try:
            from admet_ai import ADMETModel

            model = ADMETModel()
            df = model.predict(smiles=clean_smiles)
            preds: list[dict[str, Any]] = []
            for smi in clean_smiles:
                if smi in df.index:
                    row_obj = df.loc[smi]
                    if hasattr(row_obj, "iloc") and getattr(row_obj, "ndim", 1) > 1:
                        row_obj = row_obj.iloc[0]
                    raw_dict = {
                        str(k): (float(v) if isinstance(v, (int, float)) else None)
                        for k, v in row_obj.to_dict().items()
                    }
                else:
                    raw_dict = {}
                preds.append({
                    "smiles": smi,
                    "endpoints": _normalize_admet_row(raw_dict),
                    "raw_endpoint_count": len(raw_dict),
                })
            return {
                "schema": ADMET_AI_SCHEMA,
                "status": "ran",
                "mode": "in_process",
                "version": importlib.metadata.version("admet_ai"),
                "predictions": preds,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "schema": ADMET_AI_SCHEMA,
                "status": "failed",
                "mode": "in_process",
                "reason": f"{type(exc).__name__}: {exc}",
                "predictions": [],
            }

    # Mode 2: Isolated worker venv subprocess (zero torch pollution of core GROMACS/PRISM env).
    worker_py = resolve_admet_python(admet_python)
    if worker_py is None:
        return {
            "schema": ADMET_AI_SCHEMA,
            "status": "unavailable",
            "mode": "unavailable",
            "reason": (
                "admet_ai not installed in current interpreter and no isolated worker found "
                "(set MOLDARWIN_ADMET_PYTHON or install into <runtime>/admet-venv)."
            ),
            "predictions": [],
        }

    env = dict(os.environ)
    if not allow_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""

    try:
        proc = subprocess.run(
            [worker_py, "-c", _ADMET_WORKER_CODE],
            input=json.dumps({"smiles": clean_smiles}),
            capture_output=True,
            text=True,
            env=env,
            timeout=max(10, int(timeout_s)),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "schema": ADMET_AI_SCHEMA,
            "status": "failed",
            "mode": "isolated_worker",
            "worker_python": worker_py,
            "reason": f"ADMET-AI worker timed out after {timeout_s}s",
            "predictions": [],
        }

    if proc.returncode != 0:
        return {
            "schema": ADMET_AI_SCHEMA,
            "status": "failed",
            "mode": "isolated_worker",
            "worker_python": worker_py,
            "reason": (proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}")[-400:],
            "predictions": [],
        }

    # Parse last JSON line cleanly (libraries like chemprop/torch may print startup notices on stdout).
    raw_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not raw_lines:
        return {
            "schema": ADMET_AI_SCHEMA,
            "status": "failed",
            "mode": "isolated_worker",
            "worker_python": worker_py,
            "reason": f"worker emitted no JSON payload: {proc.stdout[:200]!r}",
            "predictions": [],
        }
    data = json.loads(raw_lines[-1])
    rows = data.get("rows") or []
    preds = [
        {
            "smiles": smi,
            "endpoints": _normalize_admet_row(raw_row if isinstance(raw_row, Mapping) else {}),
            "raw_endpoint_count": len(raw_row) if isinstance(raw_row, Mapping) else 0,
        }
        for smi, raw_row in zip(clean_smiles, rows, strict=False)
    ]
    return {
        "schema": ADMET_AI_SCHEMA,
        "status": "ran",
        "mode": "isolated_worker",
        "worker_python": worker_py,
        "version": data.get("version"),
        "predictions": preds,
    }


_MEDCHEM_WORKER_CODE = r"""
import importlib.util, json, sys
from collections.abc import Mapping, Sequence
from rdkit import Chem

payload = json.loads(sys.stdin.read())
smiles = payload.get("smiles", [])
mols = [Chem.MolFromSmiles(s) for s in smiles]

chembl_status = "unavailable"
chembl_results = []
if importlib.util.find_spec("chembl_structure_pipeline") is not None:
    try:
        from chembl_structure_pipeline import standardizer

        chembl_status = "ran"
        for mol in mols:
            if mol is None:
                chembl_results.append({"valid": False, "parent_smiles": None, "salt_stripped": False})
                continue
            std_mol = standardizer.standardize_mol(mol)
            parent_mol, exclude = standardizer.get_parent_mol(std_mol)
            orig_can = Chem.MolToSmiles(mol, canonical=True)
            parent_can = Chem.MolToSmiles(parent_mol, canonical=True)
            chembl_results.append({
                "valid": True,
                "parent_smiles": parent_can,
                "salt_stripped": parent_can != orig_can,
                "excluded_inorganic": bool(exclude),
            })
    except Exception as exc:
        chembl_status = f"failed:{type(exc).__name__}"

medchem_status = "unavailable"
medchem_alerts = [[] for _ in smiles]
if importlib.util.find_spec("medchem") is not None:
    try:
        from medchem.structural import CommonAlertsFilters

        filt = CommonAlertsFilters()
        valid_pairs = [(i, m) for i, m in enumerate(mols) if m is not None]
        if valid_pairs:
            df = filt(mols=[m for _, m in valid_pairs], n_jobs=1, progress=False)
            for row_pos, (orig_idx, _) in enumerate(valid_pairs):
                row = df.iloc[row_pos]
                raw_reasons = row.get("reasons") if hasattr(row, "get") else None
                if raw_reasons is None or (isinstance(raw_reasons, float) and raw_reasons != raw_reasons):
                    reasons = []
                elif isinstance(raw_reasons, str):
                    reasons = [r.strip() for r in raw_reasons.split(";") if r.strip()]
                elif isinstance(raw_reasons, Sequence):
                    reasons = [str(r) for r in raw_reasons if str(r)]
                else:
                    reasons = [str(raw_reasons)]
                passed = bool(row.get("pass_filter", True)) if hasattr(row, "get") else True
                if not passed and not reasons:
                    reasons = ["common_alerts_triggered"]
                medchem_alerts[orig_idx] = reasons
        medchem_status = "ran"
    except Exception as exc:
        medchem_status = f"failed:{type(exc).__name__}"

print(json.dumps({
    "chembl_standardize_status": chembl_status,
    "medchem_alerts_status": medchem_status,
    "records": [
        {
            "smiles": smi,
            "chembl": chembl_results[i] if i < len(chembl_results) else None,
            "medchem_alerts": medchem_alerts[i],
        }
        for i, smi in enumerate(smiles)
    ],
}))
"""


def run_medchem_and_standardize(
    smiles_list: Sequence[str],
    *,
    worker_python: str | Path | None = None,
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Run real ``chembl_structure_pipeline`` and ``medchem`` structural alerts (in-process or isolated worker)."""
    from rdkit import Chem

    clean_smiles = [str(s) for s in smiles_list]
    has_chembl = importlib.util.find_spec("chembl_structure_pipeline") is not None
    has_medchem = importlib.util.find_spec("medchem") is not None

    if not has_chembl and not has_medchem:
        iso_py = resolve_admet_python(worker_python)
        if iso_py is not None and clean_smiles:
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            try:
                proc = subprocess.run(
                    [iso_py, "-c", _MEDCHEM_WORKER_CODE],
                    input=json.dumps({"smiles": clean_smiles}),
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=max(10, int(timeout_s)),
                    check=False,
                )
                if proc.returncode == 0:
                    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
                    if lines:
                        data = json.loads(lines[-1])
                        return {
                            "schema": MEDCHEM_BATCH_SCHEMA,
                            "mode": "isolated_worker",
                            "chembl_standardize_status": data.get("chembl_standardize_status", "unavailable"),
                            "medchem_alerts_status": data.get("medchem_alerts_status", "unavailable"),
                            "records": data.get("records") or [],
                        }
            except (OSError, subprocess.TimeoutExpired, ValueError):
                pass

    mols = [Chem.MolFromSmiles(s) for s in clean_smiles]

    # 1. ChEMBL structure standardization
    chembl_status = "unavailable"
    chembl_results: list[dict[str, Any]] = []
    if has_chembl:
        try:
            from chembl_structure_pipeline import standardizer

            chembl_status = "ran"
            for mol in mols:
                if mol is None:
                    chembl_results.append({"valid": False, "parent_smiles": None, "salt_stripped": False})
                    continue
                std_mol = standardizer.standardize_mol(mol)
                parent_mol, exclude = standardizer.get_parent_mol(std_mol)
                orig_can = Chem.MolToSmiles(mol, canonical=True)
                parent_can = Chem.MolToSmiles(parent_mol, canonical=True)
                chembl_results.append({
                    "valid": True,
                    "parent_smiles": parent_can,
                    "salt_stripped": parent_can != orig_can,
                    "excluded_inorganic": bool(exclude),
                })
        except Exception as exc:  # noqa: BLE001
            chembl_status = f"failed:{type(exc).__name__}"

    # 2. Industrial medchem alerts (Datamol/MedChem CommonAlertsFilters)
    medchem_status = "unavailable"
    medchem_alerts_per_mol: list[list[str]] = [[] for _ in clean_smiles]
    if has_medchem:
        try:
            from medchem.structural import CommonAlertsFilters

            filt = CommonAlertsFilters()
            valid_pairs = [(i, m) for i, m in enumerate(mols) if m is not None]
            if valid_pairs:
                df = filt(mols=[m for _, m in valid_pairs], n_jobs=1, progress=False)
                for row_pos, (orig_idx, _) in enumerate(valid_pairs):
                    row = df.iloc[row_pos]
                    raw_reasons = row.get("reasons") if hasattr(row, "get") else None
                    if raw_reasons is None or (isinstance(raw_reasons, float) and raw_reasons != raw_reasons):
                        reasons = []
                    elif isinstance(raw_reasons, str):
                        reasons = [r.strip() for r in raw_reasons.split(";") if r.strip()]
                    elif isinstance(raw_reasons, Sequence):
                        reasons = [str(r) for r in raw_reasons if str(r)]
                    else:
                        reasons = [str(raw_reasons)]
                    passed = bool(row.get("pass_filter", True)) if hasattr(row, "get") else True
                    if not passed and not reasons:
                        reasons = ["common_alerts_triggered"]
                    medchem_alerts_per_mol[orig_idx] = reasons
            medchem_status = "ran"
        except Exception as exc:  # noqa: BLE001
            medchem_status = f"failed:{type(exc).__name__}"

    return {
        "schema": MEDCHEM_BATCH_SCHEMA,
        "mode": "in_process",
        "chembl_standardize_status": chembl_status,
        "medchem_alerts_status": medchem_status,
        "records": [
            {
                "smiles": smi,
                "chembl": chembl_results[i] if i < len(chembl_results) else None,
                "medchem_alerts": medchem_alerts_per_mol[i],
            }
            for i, smi in enumerate(clean_smiles)
        ],
    }


def _resolve_catalog_db(catalog_db: str | Path | None) -> Path | None:
    if catalog_db is None:
        return None
    if isinstance(catalog_db, str) and catalog_db.strip().lower() == "auto":
        default_db = discover_capability_assets().get("default_catalog_db")
        return Path(default_db).resolve() if default_db else None
    p = Path(catalog_db).resolve()
    return p if p.is_file() else None


def find_purchasable_analogs(
    smiles_list: Sequence[str],
    *,
    catalog_db: str | Path | None = "auto",
    fpsim2_index: str | Path | None = None,
    min_tanimoto: float = 0.55,
    top_k: int = 3,
    worker_python: str | Path | None = None,
) -> dict[str, Any]:
    """Check exact catalog availability and retrieve closest purchasable structural analogs."""
    resolved_db = _resolve_catalog_db(catalog_db)
    if resolved_db is None:
        return {
            "status": "unavailable",
            "reason": "no local building-block SQLite catalog configured (set MOLDARWIN_CATALOG_DB)",
            "results": [],
        }

    exact_map = lookup_exact_smiles(resolved_db, smiles_list)
    results: list[dict[str, Any]] = []
    for smi in smiles_list:
        sim = search_similar_in_catalog(
            resolved_db,
            smi,
            fpsim2_index=fpsim2_index,
            min_tanimoto=min_tanimoto,
            top_k=top_k,
            worker_python=worker_python,
        )
        # Ensure canonical exact_supplier_ids matches batch lookup cleanly
        if not sim["exact_supplier_ids"] and sim["query_smiles"] in exact_map:
            sim["exact_supplier_ids"] = exact_map[sim["query_smiles"]]
            sim["exact_match"] = bool(sim["exact_supplier_ids"])
        results.append(sim)

    return {
        "status": "ran",
        "catalog_db": str(resolved_db),
        "results": results,
    }


def profile_candidates_with_molcat(
    candidates: Sequence[str | Mapping[str, Any]],
    *,
    mpo_profile: str = "oral",
    catalog_db: str | Path | None = "auto",
    fpsim2_index: str | Path | None = None,
    admet_python: str | Path | None = None,
    run_admet: bool = True,
    run_medchem: bool = True,
    find_purchasable: bool = True,
    min_tanimoto: float = 0.55,
    top_k_analogs: int = 3,
    allow_admet_gpu: bool = False,
) -> dict[str, Any]:
    """One-call cross-pillar MolCat + catalog profiler wired directly into ``score_drug_design_mpo``.

    Accepts either plain SMILES strings or candidate dicts (``{"id", "smiles",
    "target_dg_kcal", "offtarget_dg_kcal", "catalog_verified_partners", ...}``). Runs all
    available real backends in a single batch and returns enriched, EHVI-ready records.
    """
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(candidates):
        if isinstance(item, str):
            normalized.append({"id": f"cand_{idx + 1}", "smiles": item})
        else:
            row = dict(item)
            row.setdefault("id", str(row.get("candidate_id") or f"cand_{idx + 1}"))
            normalized.append(row)

    smiles_list = [str(r["smiles"]) for r in normalized]

    admet_batch = (
        run_admet_ai_predictions(smiles_list, admet_python=admet_python, allow_gpu=allow_admet_gpu)
        if run_admet
        else {"schema": ADMET_AI_SCHEMA, "status": "not_run", "predictions": []}
    )
    medchem_batch = (
        run_medchem_and_standardize(smiles_list, worker_python=admet_python)
        if run_medchem
        else {
            "schema": MEDCHEM_BATCH_SCHEMA,
            "chembl_standardize_status": "not_run",
            "medchem_alerts_status": "not_run",
            "records": [],
        }
    )
    purch_batch = (
        find_purchasable_analogs(
            smiles_list,
            catalog_db=catalog_db,
            fpsim2_index=fpsim2_index,
            min_tanimoto=min_tanimoto,
            top_k=top_k_analogs,
            worker_python=admet_python,
        )
        if find_purchasable
        else {"status": "not_run", "results": []}
    )

    admet_preds = admet_batch.get("predictions") or []
    mc_records = medchem_batch.get("records") or []
    purch_results = purch_batch.get("results") or []

    profiled: list[dict[str, Any]] = []
    for i, base in enumerate(normalized):
        annotations: dict[str, Any] = dict(base.get("molcat_annotations") or {})
        if admet_batch.get("status") == "ran" and i < len(admet_preds):
            ep = admet_preds[i].get("endpoints") or {}
            annotations.update(ep)
            annotations["admet_source"] = "admet_ai"
            annotations["admet_ai_version"] = admet_batch.get("version")
        if i < len(mc_records):
            if mc_records[i].get("chembl") is not None:
                annotations["chembl_standardization"] = mc_records[i]["chembl"]
            if medchem_batch.get("medchem_alerts_status") == "ran":
                annotations["medchem_alerts"] = mc_records[i].get("medchem_alerts", [])
        if purch_batch.get("status") == "ran" and i < len(purch_results):
            pr = purch_results[i]
            annotations["catalog_exact_match"] = pr["exact_match"]
            annotations["catalog_exact_supplier_ids"] = pr["exact_supplier_ids"]
            annotations["nearest_purchasable"] = pr["nearest_purchasable"]
            annotations["catalog_search_backend"] = pr["backend"]
        if base.get("catalog_verified_partners") is not None:
            annotations["catalog_verified_partners"] = int(base["catalog_verified_partners"])

        mpo = score_drug_design_mpo(
            str(base["smiles"]),
            profile=mpo_profile,
            target_dg_kcal=base.get("target_dg_kcal"),
            offtarget_dg_kcal=base.get("offtarget_dg_kcal"),
            molcat_annotations=annotations or None,
        )
        profiled.append({
            "id": base["id"],
            "smiles": mpo["smiles"],
            "mpo": mpo,
            "mpo_score": mpo["mpo_score"],
            "herg_risk": mpo["herg_risk"],
            "herg_source": mpo["herg_source"],
            "solubility_source": mpo["solubility_source"],
            "catalog_verified_partners": base.get("catalog_verified_partners"),
            "catalog_exact_match": annotations.get("catalog_exact_match"),
            "nearest_purchasable": annotations.get("nearest_purchasable", []),
            "medchem_alerts": annotations.get("medchem_alerts"),
        })

    return {
        "schema": MOLCAT_BRIDGE_SCHEMA,
        "mpo_profile": mpo_profile,
        "candidate_count": len(profiled),
        "backend_status": {
            "admet_ai": admet_batch.get("status"),
            "admet_ai_mode": admet_batch.get("mode"),
            "admet_ai_version": admet_batch.get("version"),
            "chembl_standardize": medchem_batch.get("chembl_standardize_status"),
            "medchem_alerts": medchem_batch.get("medchem_alerts_status"),
            "purchasable_catalog": purch_batch.get("status"),
            "catalog_db": purch_batch.get("catalog_db"),
        },
        "candidates": profiled,
    }


__all__ = [
    "ADMET_AI_SCHEMA",
    "MEDCHEM_BATCH_SCHEMA",
    "MOLCAT_BRIDGE_SCHEMA",
    "find_purchasable_analogs",
    "probe_molcat_backends",
    "profile_candidates_with_molcat",
    "run_admet_ai_predictions",
    "run_medchem_and_standardize",
]
