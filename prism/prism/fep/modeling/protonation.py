#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Physiological pH 7.4 protonation and tautomer audit for PRISM-FEP ligands.

Uses ``dimorphite_dl`` lazily when installed (with a clean RDKit formal-charge
fallback) so benchmark and discovery campaigns detect protonation mismatches
before spending GPU hours on mis-protonated charged states.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any


def _load_rdkit_mol(ligand_input: str | Path) -> tuple[Any | None, str | None, str | None]:
    """Load an RDKit Mol from SMILES or a ``.sdf``/``.mol2``/``.pdb`` path."""
    try:
        Chem = importlib.import_module("rdkit.Chem")
    except Exception:
        return (None, None, "rdkit_unavailable")

    raw = str(ligand_input).strip()
    path = Path(raw)
    mol = None
    if path.is_file():
        suf = path.suffix.lower()
        if suf in {".sdf", ".sd", ".mol"}:
            suppl = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
            mol = next((m for m in suppl if m is not None), None)
        elif suf == ".mol2":
            mol = Chem.MolFromMol2File(str(path), removeHs=False, sanitize=True)
        elif suf == ".pdb":
            mol = Chem.MolFromPDBFile(str(path), removeHs=False, sanitize=True)
        else:
            txt = path.read_text(encoding="utf-8", errors="ignore").strip().splitlines()
            if txt:
                mol = Chem.MolFromSmiles(txt[0].split()[0])
    else:
        mol = Chem.MolFromSmiles(raw)

    if mol is None:
        return (None, None, "mol_parse_failed")
    try:
        smi = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True, canonical=True)
    except Exception:
        smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    return (mol, smi, None)


def audit_ligand_protonation_ph(
    ligand_input: str | Path,
    *,
    ph: float = 7.4,
    ph_tolerance: float = 0.5,
    max_variants: int = 8,
) -> dict[str, Any]:
    """Audit a single ligand's protonation state against physiological pH via Dimorphite-DL."""
    mol, input_smi, err = _load_rdkit_mol(ligand_input)
    if mol is None or input_smi is None:
        return {
            "ok": False,
            "input": str(ligand_input),
            "error": err or "parse_failed",
            "ph": float(ph),
            "ph_tolerance": float(ph_tolerance),
            "backend": "none",
        }

    Chem = importlib.import_module("rdkit.Chem")
    input_q = int(Chem.GetFormalCharge(mol))
    min_ph = round(float(ph) - float(ph_tolerance), 3)
    max_ph = round(float(ph) + float(ph_tolerance), 3)

    variants: list[str] = []
    backend = "rdkit_fallback"
    try:
        dimorphite = importlib.import_module("dimorphite_dl")
        if hasattr(dimorphite, "protonate_smiles"):
            raw_vars = dimorphite.protonate_smiles(
                input_smi,
                ph_min=min_ph,
                ph_max=max_ph,
                max_variants=int(max_variants),
                precision=0.5,
            )
        elif hasattr(dimorphite, "DimorphiteDL"):
            runner = dimorphite.DimorphiteDL(
                min_ph=min_ph,
                max_ph=max_ph,
                max_variants=int(max_variants),
                pka_precision=0.5,
            )
            raw_vars = runner.protonate(input_smi)
        else:
            raw_vars = []
        seen: set[str] = set()
        for v in raw_vars or []:
            vm = Chem.MolFromSmiles(str(v))
            if vm is None:
                continue
            can = Chem.MolToSmiles(vm, isomericSmiles=True, canonical=True)
            if can not in seen:
                seen.add(can)
                variants.append(can)
        if variants:
            backend = "dimorphite_dl"
    except Exception:
        variants = []

    if not variants:
        variants = [input_smi]

    variant_records: list[dict[str, Any]] = []
    for smi in variants:
        vm = Chem.MolFromSmiles(smi)
        vq = int(Chem.GetFormalCharge(vm)) if vm is not None else input_q
        variant_records.append({"smiles": smi, "formal_charge": vq})

    # Prefer the input charge if it is among valid pH 7.4 microspecies; otherwise flag mismatch
    matching_charges = {r["formal_charge"] for r in variant_records}
    if input_q in matching_charges:
        dominant = next(r for r in variant_records if r["formal_charge"] == input_q)
        charge_mismatch = False
    else:
        dominant = variant_records[0]
        charge_mismatch = True

    return {
        "ok": True,
        "input": str(ligand_input),
        "input_smiles": input_smi,
        "input_formal_charge": input_q,
        "ph": float(ph),
        "ph_range": [min_ph, max_ph],
        "backend": backend,
        "variants": variant_records,
        "dominant_smiles": dominant["smiles"],
        "dominant_formal_charge": int(dominant["formal_charge"]),
        "charge_mismatch": bool(charge_mismatch),
    }


def audit_fep_pair_protonation(
    ligand_a: str | Path,
    ligand_b: str | Path,
    *,
    ph: float = 7.4,
    ph_tolerance: float = 0.5,
) -> dict[str, Any]:
    """Audit protonation consistency across an RBFE ligand pair at physiological pH."""
    rep_a = audit_ligand_protonation_ph(ligand_a, ph=ph, ph_tolerance=ph_tolerance)
    rep_b = audit_ligand_protonation_ph(ligand_b, ph=ph, ph_tolerance=ph_tolerance)
    qa_in = rep_a.get("input_formal_charge")
    qb_in = rep_b.get("input_formal_charge")
    qa_ph = rep_a.get("dominant_formal_charge")
    qb_ph = rep_b.get("dominant_formal_charge")
    dq_in = (int(qb_in) - int(qa_in)) if (qa_in is not None and qb_in is not None) else None
    dq_ph = (int(qb_ph) - int(qa_ph)) if (qa_ph is not None and qb_ph is not None) else None
    warnings: list[str] = []
    if rep_a.get("charge_mismatch"):
        warnings.append(
            f"Ligand A input charge ({qa_in:+d}) differs from pH {ph} microspecies ({qa_ph:+d})"
        )
    if rep_b.get("charge_mismatch"):
        warnings.append(
            f"Ligand B input charge ({qb_in:+d}) differs from pH {ph} microspecies ({qb_ph:+d})"
        )
    if dq_in is not None and abs(dq_in) > 0:
        warnings.append(f"Charge-changing perturbation (delta_q={dq_in:+d}): alchemical co-ion required")

    return {
        "ok": bool(rep_a.get("ok") and rep_b.get("ok")),
        "ph": float(ph),
        "backend": rep_a.get("backend") if rep_a.get("backend") == rep_b.get("backend") else f"{rep_a.get('backend')}/{rep_b.get('backend')}",
        "ligand_a": rep_a,
        "ligand_b": rep_b,
        "delta_q_input": dq_in,
        "delta_q_ph": dq_ph,
        "requires_coion": bool(dq_in is not None and abs(dq_in) > 0),
        "any_charge_mismatch": bool(rep_a.get("charge_mismatch") or rep_b.get("charge_mismatch")),
        "warnings": warnings,
    }
