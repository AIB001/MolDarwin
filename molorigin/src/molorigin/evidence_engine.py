"""MolOrigin Native Evidence Engine: Crystal Template Ensemble Selection, Assay-Context
Conflict Auditing (Ki vs IC50 vs Cellular), Purchasable Sourcing & EvidenceAtom Emission.

Completes MolOrigin as a first-class deterministic scientific subsystem directly coupled to:
  - `md-verifier verify-unified` (emits standardized `EvidenceAtom` records with provenance)
  - `md-bridge origin-to-cat` (passes selected holo receptor, positive crystal control, and
    clean experimental assay anchors with zero silent unit mixing)

Pure Python 3.10+ stdlib only.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .evidence_contracts import CONTRACT_CARDS
from .evidence_contracts import REPORT_SCHEMA as EVIDENCE_ENGINE_SCHEMA

_CONTEXTS = CONTRACT_CARDS["molorigin"]["assay_contexts"]


def _utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _finite(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    return None


def classify_assay_context(assay_type: str, description: str = "") -> str:
    """Classify an experimental readout into biochemical | cellular | in_vivo | unknown."""
    label = assay_type.strip().casefold().replace("-", "_").replace(" ", "_")
    for context, names in _CONTEXTS.items():
        if label in names:
            return context
    # Single-letter provider codes apply only to a complete field, never to prose.
    text = f"{assay_type} {description}".casefold().replace("-", "_")
    text = text.replace("in vivo", "in_vivo").replace("cell free", "cell_free")
    words = set(text.replace("/", " ").split())
    for context, names in _CONTEXTS.items():
        if any(name in words for name in names if len(name) > 1):
            return context
    return "unknown"


STRUCTURAL_RETENTION_SCHEMA = "molorigin-structural-retention/1"

_CANONICAL_SITE_MODES: dict[str, str] = {
    "allosteric": "allosteric",
    "tunnel": "allosteric",
    "cryptic": "allosteric",
    "orthosteric": "orthosteric",
    "catalytic": "orthosteric",
    "active_site": "orthosteric",
    "atp_site": "orthosteric",
    "dfg_in": "dfg_in",
    "dfg-in": "dfg_in",
    "dfg_out": "dfg_out",
    "dfg-out": "dfg_out",
    "type_i": "dfg_in",
    "type_ii": "dfg_out",
    "covalent": "covalent",
    "ppi": "ppi",
}


def _normalize_site_mode(raw: Any) -> str | None:
    if raw is None:
        return None
    tok = str(raw).strip().lower().replace(" ", "_")
    if not tok:
        return None
    return _CANONICAL_SITE_MODES.get(tok, tok)


def build_structural_retention_manifest(structure: Mapping[str, Any]) -> dict[str, Any]:
    """Build a portable manifest of conserved pocket waters, metals, and cofactors for MolCat/PRISM.

    Prevents downstream receptor cleaning from accidentally stripping catalytically or
    thermodynamically essential bridging waters, catalytic metals (Zn2+/Mg2+), or cofactors.
    """
    pdb_id = str(structure.get("pdb_id") or structure.get("id") or "UNKNOWN").upper()
    waters = [str(w).strip() for w in (structure.get("conserved_waters") or structure.get("retained_waters") or []) if str(w).strip()]
    metals = [str(m).strip().upper() for m in (structure.get("retained_metals") or structure.get("pocket_metals") or []) if str(m).strip()]
    cofactors = [str(c).strip().upper() for c in (structure.get("retained_cofactors") or structure.get("pocket_cofactors") or []) if str(c).strip()]
    has_bridging = bool(structure.get("has_bridging_waters", False) or waters)
    site_mode = _normalize_site_mode(structure.get("binding_site_mode") or structure.get("site_mode") or structure.get("conformation_state"))
    return {
        "schema": STRUCTURAL_RETENTION_SCHEMA,
        "pdb_id": pdb_id,
        "binding_site_mode": site_mode,
        "has_bridging_waters": has_bridging,
        "retained_waters": waters,
        "retained_metals": metals,
        "retained_cofactors": cofactors,
        "strip_all_waters_prohibited": bool(waters or has_bridging),
        "prism_prep_directives": (
            (["retain_conserved_waters"] if (waters or has_bridging) else [])
            + ([f"retain_metals:{','.join(metals)}"] if metals else [])
            + ([f"retain_cofactors:{','.join(cofactors)}"] if cofactors else [])
        ),
    }


def rank_crystal_templates(
    structures: Sequence[Mapping[str, Any]],
    *,
    max_resolution_A: float = 3.0,
    target_site_mode: str | None = None,
) -> dict[str, Any]:
    """Score & rank experimental PDB receptor templates for docking + PRISM MD/FEP.

    Prefers:
      - High X-ray/cryo-EM resolution (<= 2.5 A ideal, fail-closed warning > `max_resolution_A`)
      - Holo co-crystallized small-molecule ligand present (enables positive crystal control gate!)
      - Exact binding-site / conformational-state match (`allosteric` vs `orthosteric`, `dfg_in` vs `dfg_out`)
      - Minimal missing pocket residues / alternate conformations
      - High ligand similarity to query chemical series (when `ligand_tanimoto` supplied)
      - Conserved bridging pocket waters / metals / cofactors annotated into `structural_retention_manifest`
    """
    req_mode = _normalize_site_mode(target_site_mode)
    scored: list[dict[str, Any]] = []
    for raw in structures:
        pdb_id = str(raw.get("pdb_id") or raw.get("id") or "UNKNOWN").upper()
        res_A = _finite(raw.get("resolution_angstrom", raw.get("resolution")))
        holo = bool(raw.get("has_cocrystal_ligand", raw.get("holo", False)))
        missing_pocket = int(raw.get("missing_pocket_residues", 0) or 0)
        sim = float(_finite(raw.get("ligand_tanimoto")) or 0.0)
        retention = build_structural_retention_manifest(raw)
        waters = retention["has_bridging_waters"]
        site_mode = retention["binding_site_mode"]
        r_free = _finite(raw.get("r_free"))

        warnings: list[str] = []
        if res_A is None:
            res_score = 0.0
            warnings.append("MISSING_RESOLUTION")
        elif res_A > max_resolution_A:
            res_score = max(0.0, 1.0 - (res_A - max_resolution_A) * 0.5)
            warnings.append(f"LOW_RESOLUTION:{res_A:.2f}A>{max_resolution_A:.1f}A")
        else:
            res_score = max(0.0, (max_resolution_A + 0.5 - res_A) / (max_resolution_A + 0.5))

        if not holo:
            warnings.append("APO_NO_POSITIVE_CONTROL_LIGAND")
        if missing_pocket > 0:
            warnings.append(f"MISSING_POCKET_RESIDUES:{missing_pocket}")

        site_mode_match: bool | None = None
        site_bonus = 0.0
        if req_mode is not None:
            if site_mode is None:
                warnings.append(f"UNANNOTATED_SITE_MODE:expected_{req_mode}")
                site_bonus = -0.5
            elif site_mode == req_mode:
                site_mode_match = True
                site_bonus = 2.5
            else:
                site_mode_match = False
                warnings.append(f"SITE_MODE_MISMATCH:{site_mode}!=expected_{req_mode}")
                site_bonus = -4.0

        composite = (
            3.0 * res_score
            + (2.0 if holo else 0.0)
            + 1.5 * sim
            + (0.4 if waters else 0.0)
            + site_bonus
            - 0.6 * missing_pocket
            - (1.0 * max(0.0, (r_free - 0.25)) if r_free is not None else 0.0)
        )
        site_ok = site_mode_match is not False
        eligible = bool(res_A is not None and res_A <= max_resolution_A and missing_pocket == 0 and site_ok)
        scored.append(
            {
                "pdb_id": pdb_id,
                "resolution_angstrom": res_A,
                "has_cocrystal_ligand": holo,
                "missing_pocket_residues": missing_pocket,
                "ligand_tanimoto": round(sim, 3),
                "binding_site_mode": site_mode,
                "site_mode_match": site_mode_match,
                "has_bridging_waters": waters,
                "structural_retention_manifest": retention,
                "template_score": round(composite, 4),
                "eligible_for_prism": eligible and holo,
                "warnings": warnings,
            }
        )

    scored.sort(key=lambda x: (0 if x["eligible_for_prism"] else 1, -x["template_score"], x["pdb_id"]))
    rec = scored[0] if scored else None
    return {
        "ok": True,
        "schema": EVIDENCE_ENGINE_SCHEMA,
        "target_site_mode": req_mode,
        "template_count": len(scored),
        "recommended_template": rec,
        "recommended_retention_manifest": rec["structural_retention_manifest"] if rec else None,
        "ranked_templates": scored,
    }


def _source_keys(row: Mapping[str, Any]) -> tuple[str, ...]:
    """Keep publication aliases together and use provider IDs only as a fallback."""
    doc = str(row.get("document_id") or row.get("document_chembl_id") or "").strip().casefold()
    pmid = str(row.get("pmid") or row.get("pubmed_id") or "").strip().lower()
    pmid = pmid.removeprefix("pmid:").strip()
    doi = str(row.get("doi") or "").strip().casefold()
    doi = doi.removeprefix("doi:").strip().removeprefix("https://doi.org/")
    publication = (("doc", doc), ("pmid", pmid), ("doi", doi))
    keys = tuple(f"{kind}:{value}" for kind, value in publication if value)
    if keys:
        return keys
    source_id = str(row.get("source_id") or "").strip()
    provider = str(row.get("source") or "").strip().casefold()
    if source_id:
        return (f"source_id:{source_id}",)
    return (f"provider:{provider}",) if provider else ()


def audit_assay_evidence(
    entity_id: str,
    records: Sequence[Mapping[str, Any]],
    *,
    potency_boundary_pchembl: float = 7.0,
    conflict_spread_pchembl: float = 1.5,
) -> dict[str, Any]:
    """Audit experimental literature/ChEMBL assay records for unit/context mixing and source count,
    emitting a standardized `EvidenceAtom` dict directly consumable by `UnifiedEpistemicVerifier`.
    """
    valid_vals: list[float] = []
    known_contexts: set[str] = set()
    missing_context = 0
    types_seen: set[str] = set()
    rows: list[tuple[tuple[str, ...], str, str, float]] = []
    aliases: dict[str, str] = {}

    def source_group(key: str) -> str:
        while aliases[key] != key:
            aliases[key] = aliases[aliases[key]]
            key = aliases[key]
        return key

    warnings: list[str] = []

    for r in records:
        p = _finite(r.get("pchembl", r.get("p_activity")))
        if p is None:
            continue
        valid_vals.append(p)
        atype = str(
            r.get("standard_type") or r.get("endpoint") or r.get("assay_type") or ""
        ).strip().upper()
        types_seen.add(atype)
        ctx = classify_assay_context(
            str(r.get("assay_context") or r.get("assay_type") or r.get("assay_format")
                or r.get("assay_category") or r.get("context") or atype),
            str(r.get("assay_description") or ""),
        )
        if ctx == "unknown":
            missing_context += 1
        else:
            known_contexts.add(ctx)
        keys = _source_keys(r)
        rows.append((keys, atype, ctx, p))
        for key in keys:
            aliases.setdefault(key, key)
            aliases[source_group(key)] = source_group(keys[0])

    if not rows:
        return {
            "ok": False,
            "entity_id": entity_id,
            "reason": "NO_NUMERIC_ASSAY_RECORDS",
            "evidence_atom": {
                "entity_id": entity_id,
                "pillar": "molorigin",
                "favorability": 0.0,
                "sigma": 2.0,
                "provenance_ok": False,
                "l0_passed": False,
                "metrics": {
                    "provenance_sha256_valid": False,
                    "independent_source_count": 0,
                    "assay_context_conflict": True,
                },
            },
        }

    # Resolve aliases after all records, since a later row can link earlier citations.
    sources = {source_group(key) for key in aliases}
    cited = [(source_group(keys[0]), t, ctx, p) for keys, t, ctx, p in rows if keys]
    uncited = len(rows) - len(cited)
    contexts = sorted(known_contexts)
    repeated = len(cited) - len(set(cited))
    if repeated:
        warnings.append("REPEATED_CITED_READOUT")
    spread = max(valid_vals) - min(valid_vals)
    mixed_contexts = len(contexts) > 1
    mixed_ki_ic50 = ("KI" in types_seen and "IC50" in types_seen and spread >= 1.0)
    assay_conflict = bool(
        (mixed_contexts and spread >= 1.0) or mixed_ki_ic50 or spread >= conflict_spread_pchembl
    )

    if missing_context:
        warnings.append("MISSING_ASSAY_CONTEXT")
    if mixed_contexts:
        warnings.append(f"MIXED_ASSAY_CONTEXTS:{contexts}")
    if mixed_ki_ic50:
        warnings.append("MIXED_KI_AND_IC50_WITH_SPREAD")
    if uncited:
        warnings.append("MISSING_SOURCE_EVIDENCE")
    if len(sources) == 1:
        warnings.append("SINGLE_SOURCE_EVIDENCE")

    median_p = statistics.median(valid_vals)
    sigma = max(0.35, statistics.pstdev(valid_vals) if len(valid_vals) >= 2 else 0.75)
    if assay_conflict:
        sigma = max(sigma, 0.5 * spread)

    prov_hash = hashlib.sha256(
        json.dumps({"entity_id": entity_id, "rows": sorted(rows)}, sort_keys=True).encode()
    ).hexdigest()

    summary = {
        "assay_context_conflict": assay_conflict,
        "independent_source_count": len(sources),
        "median_pchembl": round(median_p, 3),
        "pchembl_spread": round(spread, 3),
    }
    # Every numeric row contributes to the summary, including uncited observations.
    provenance_ok = not uncited
    l0_passed = provenance_ok and not assay_conflict
    atom = {
        "entity_id": entity_id,
        "pillar": "molorigin",
        "claim_dim": "experimental_potency",
        "favorability": round(median_p - potency_boundary_pchembl, 4),
        "sigma": round(sigma, 4),
        "fidelity_tier": 3 if l0_passed and len(sources) >= 2 else 2,
        "provenance_ok": provenance_ok,
        "l0_passed": l0_passed,
        "premises": [f"molorigin_assay:{entity_id}:{'|'.join(contexts) or 'untyped'}"],
        "artifact_sha256": prov_hash,
        "metrics": {"provenance_sha256_valid": provenance_ok, **summary},
    }
    return {
        "ok": True,
        "schema": EVIDENCE_ENGINE_SCHEMA,
        "entity_id": entity_id,
        "n_records": len(rows),
        "uncited_record_count": uncited,
        "missing_context_count": missing_context,
        "repeated_readout_count": repeated,
        "contexts": contexts,
        **summary,
        "warnings": warnings,
        "evidence_atom": atom,
    }


def package_sourcing_receipt(
    shortlist: Sequence[Mapping[str, Any]],
    *,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a SHA-256 verifiable make-vs-buy sourcing summary for shortlisted compounds."""
    rows: list[dict[str, Any]] = []
    purchasable = 0
    for item in shortlist:
        in_stock = bool(item.get("in_stock", item.get("purchasable", False)))
        if in_stock:
            purchasable += 1
        rows.append(
            {
                "compound_id": str(item.get("compound_id") or item.get("entity_id") or "unknown"),
                "smiles": str(item.get("smiles") or ""),
                "purchasable": in_stock,
                "vendor": str(item.get("vendor") or ("catalog" if in_stock else "custom_synthesis")),
                "lead_time_days": item.get("lead_time_days"),
            }
        )
    receipt = {
        "ok": True,
        "schema": "molorigin-sourcing-receipt/1",
        "generated_utc": _utc_iso(),
        "total_compounds": len(rows),
        "purchasable_count": purchasable,
        "make_count": len(rows) - purchasable,
        "items": rows,
    }
    receipt["receipt_sha256"] = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
