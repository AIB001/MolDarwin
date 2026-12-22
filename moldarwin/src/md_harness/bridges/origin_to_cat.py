"""MolOrigin -> MolCat bridge: validate target bundle, challenge literature consensus, and emit deterministic MolCat manifest."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from md_harness.ledger.models import canonical_json_bytes
from md_harness.ledger.store import WorkspaceLedger, resolve_ledger_dir
from md_harness.verifier.critic import assay_context, publication_id

from .cat_to_prism import (
    DEFAULT_MIN_Z_SPREAD,
    attach_artifact_idempotent,
    parse_molblock,
    register_candidate_idempotent,
    sha256_file,
    split_sdf_records,
    utc_iso,
    validate_pdb_file,
)

BRIDGE_SCHEMA = "md-bridge-origin-to-cat/1"
DEFAULT_POTENCY_SPREAD_FOLD = 10.0

_UNRESOLVED_IDENTITY_MARKERS = frozenset(
    {
        "unresolved",
        "unknown",
        "ambiguous",
        "local_label_only",
        "missing",
        "unmatched",
        "unassigned",
        "conflict",
        "identity_conflict",
        "structure_unavailable",
        "error",
        "rdkit_error",
    }
)
_UNRESOLVED_STRUCTURE_STATUSES = frozenset(
    {
        "unalignable",
        "no_mapped_coordinates",
        "mmcif_only",
        "limited",
        "failed",
        "error",
        "pending",
    }
)
_RETIRED_STRUCTURE_MARKERS = frozenset(
    {
        "obsolete",
        "superseded",
        "retracted",
        "deprecated",
        "withdrawn",
    }
)

_NM_FIELDS = ("ic50_nm", "ki_nm", "kd_nm", "ec50_nm", "potency_nm", "value_nm", "activity_nm")
_LOG_FIELDS = ("pchembl_value", "pic50", "pki", "pkd", "pec50")
_UNIT_TO_NM: dict[str, float] = {
    "fm": 1e-6,
    "pm": 1e-3,
    "nm": 1.0,
    "um": 1e3,
    "µm": 1e3,
    "μm": 1e3,
    "mm": 1e6,
    "m": 1e9,
    "mol/l": 1e9,
    "nmol/l": 1.0,
    "umol/l": 1e3,
    "mmol/l": 1e6,
}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _extract_potency_nm(row: Mapping[str, Any]) -> float | None:
    # Preserve censored observations in the ledger without treating bounds as exact values.
    if str(row.get("relation") or row.get("standard_relation") or "=").strip() != "=":
        return None
    # Direct nM keys.
    for key in _NM_FIELDS:
        val = row.get(key)
        if _is_finite_number(val) and float(val) > 0:
            return float(val)

    # Generic value + unit keys.
    for val_key in ("standard_value", "potency", "value", "ic50", "ki", "kd", "ec50"):
        val = row.get(val_key)
        if _is_finite_number(val) and float(val) > 0:
            unit_raw = str(row.get("standard_units") or row.get("units") or row.get("unit") or "").strip().lower()
            scale = _UNIT_TO_NM.get(unit_raw)
            if scale is not None:
                return float(val) * scale

    # Negative log10 molar potency keys (pIC50, pKi, pKd, pEC50, pChEMBL).
    for pkey in _LOG_FIELDS:
        val = row.get(pkey)
        if _is_finite_number(val):
            pval = float(val)
            if 0.0 < pval < 20.0:
                return float(10.0 ** (9.0 - pval))
    return None


def _compound_id(row: Mapping[str, Any]) -> str | None:
    ids = {
        str(row[k]).strip() for k in ("parent_id", "candidate_id", "compound_id")
        if row.get(k) is not None
    }
    if not ids and row.get("id") is not None:
        ids.add(str(row["id"]).strip())
    if len(ids) > 1 or "" in ids:
        raise ValueError(f"Conflicting or blank compound IDs: {sorted(ids)}")
    return next(iter(ids), None)


def _index_candidates(
    rows: Sequence[Mapping[str, Any]], *, allow_generated: bool = False
) -> dict[str, Mapping[str, Any]]:
    indexed = {}
    for idx, row in enumerate(rows):
        cid = _compound_id(row)
        if not cid:
            if not allow_generated:
                raise ValueError("Missing reviewed candidate ID")
            cid = f"cand_{idx:04d}"
        if cid in indexed:
            raise ValueError(f"Duplicate compound ID: {cid}")
        indexed[cid] = {**row, "candidate_id": cid}
    return indexed


def _extract_compound_group_key(row: Mapping[str, Any], fallback_id: str | None = None) -> str | None:
    if cid := _compound_id(row):
        return cid
    for key in ("inchikey", "InChIKey", "smiles", "label"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return fallback_id


def _target_scope(row: Mapping[str, Any]) -> tuple[str, ...]:
    accessions = row.get("target_accessions", [])
    if not isinstance(accessions, list) or not all(isinstance(a, str) and a.strip() for a in accessions):
        raise ValueError("Expected a list of non-empty target accessions")
    declared = {a.strip() for a in accessions}
    explicit = {
        str(row[k]).strip() for k in ("target_id", "target", "accession")
        if row.get(k) and row[k] != "unspecified"
    }
    if len(explicit) > 1 or (declared and not explicit <= declared):
        raise ValueError(f"Conflicting measurement targets: {sorted(explicit | declared)}")
    return tuple(sorted(explicit or declared))


def _flatten_potency_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    flattened: list[dict[str, Any]] = []
    for idx, row in enumerate(records):
        if not isinstance(row, Mapping):
            continue
        parent_id = _compound_id(row)
        nested_found = False
        for nested_key in ("measurements", "activities", "bioactivities", "potency_records", "evidence"):
            nested = row.get(nested_key)
            if isinstance(nested, list):
                nested_found = True
                parent_targets = _target_scope(row)
                for sub_idx, item in enumerate(nested):
                    if not isinstance(item, Mapping):
                        continue
                    merged = dict(item)
                    if parent_id:
                        if _compound_id(item) not in (None, parent_id):
                            raise ValueError(f"Nested measurement contradicts compound ID {parent_id}")
                        merged["parent_id"] = parent_id
                    elif _extract_compound_group_key(item) is None:
                        for key in ("inchikey", "InChIKey", "smiles", "label"):
                            if row.get(key):
                                merged[key] = row[key]
                    targets = _target_scope(item) or parent_targets
                    if parent_targets and not set(targets).issubset(parent_targets):
                        raise ValueError(f"Measurement outside target scope of {parent_id}")
                    if targets:
                        merged["target_accessions"] = list(targets)
                    # The reviewed schema cites the individual readout in a nested reference.
                    # A compound-level PMID list can describe other readouts entirely.
                    ref = merged.get("reference")
                    if isinstance(ref, Mapping) and ref.get("source") == "europepmc":
                        rid = str(ref.get("record_id") or "").strip()
                        if rid and not publication_id(merged):
                            merged["pmid" if rid.isdigit() else "publication_id"] = rid
                    merged.setdefault("_row_index", f"{idx}.{sub_idx}")
                    flattened.append(merged)
        if not nested_found:
            item_copy = dict(row)
            item_copy.setdefault("_row_index", idx)
            flattened.append(item_copy)
    return flattened


def challenge_literature_consensus(
    records: Sequence[Mapping[str, Any]],
    *,
    spread_fold_threshold: float = DEFAULT_POTENCY_SPREAD_FOLD,
) -> dict[str, Any]:
    """VeriHarness Literature Consensus Challenger emitting ARBITER conflict counterexamples.

    Detects:
      - ``SINGLE_SOURCE_AMPLIFICATION``: multiple potency rows for one compound tracing to a single PMID/DOI.
      - ``ASSAY_CONTEXT_CONFLICT``: incompatible assay contexts (e.g. biochemical vs cellular) mixed for one compound.
      - ``POTENCY_SPREAD_CONFLICT``: >``spread_fold_threshold`` (default 10x) potency spread across records.
    """
    if not math.isfinite(spread_fold_threshold) or spread_fold_threshold <= 1.0:
        raise ValueError(f"spread_fold_threshold must be finite and > 1.0, got {spread_fold_threshold}")

    flat = _flatten_potency_records(records)
    grouped: dict[tuple[str, tuple[str, ...]], list[dict[str, Any]]] = {}
    for idx, row in enumerate(flat):
        comp_id = _extract_compound_group_key(row, fallback_id=f"compound_{idx}")
        if comp_id is None:
            continue
        pub_id = publication_id(row)
        assay_ctx = assay_context(row)
        potency_nm = _extract_potency_nm(row)
        # Keep rows that carry at least one potency, publication, or assay-context signal.
        if pub_id is None and assay_ctx is None and potency_nm is None:
            continue
        targets = _target_scope(row)
        grouped.setdefault((comp_id, targets), []).append(
            {
                "row_index": row.get("_row_index", idx),
                "compound_id": comp_id,
                "target_accessions": list(targets),
                "publication_id": pub_id,
                "assay_context": assay_ctx,
                "potency_nm": round(potency_nm, 6) if potency_nm is not None else None,
                "assay_id": row.get("assay_id"),
            }
        )

    conflict_counterexamples: list[dict[str, Any]] = []
    for (comp_id, targets), rows in sorted(grouped.items()):
        if len(rows) < 2:
            continue

        # 1. Single-source amplification check (multiple potency/evidence rows from one PMID/DOI).
        pub_rows = [r for r in rows if r["publication_id"] is not None]
        if len(pub_rows) >= 2:
            distinct_pubs = sorted({str(r["publication_id"]) for r in pub_rows})
            if len(distinct_pubs) == 1:
                conflict_counterexamples.append(
                    {
                        "kind": "ARBITER_LITERATURE_CONFLICT",
                        "code": "SINGLE_SOURCE_AMPLIFICATION",
                        "severity": "warning",
                        "compound_id": comp_id,
                        "target_accessions": list(targets),
                        "record_count": len(pub_rows),
                        "distinct_sources": distinct_pubs,
                        "message": (
                            f"All {len(pub_rows)} potency records for {comp_id} "
                            f"trace to a single source ({distinct_pubs[0]})."
                        ),
                        "remediation": "require_independent_replication_or_downweight_consensus",
                        "evidence_rows": pub_rows[:10],
                    }
                )

        # 2. Incompatible assay-context mixing check (biochemical vs cellular vs in_vivo).
        ctx_rows = [r for r in rows if r["assay_context"] is not None]
        distinct_contexts = sorted({str(r["assay_context"]) for r in ctx_rows})
        incompatible_pair = (
            ("biochemical" in distinct_contexts and "cellular" in distinct_contexts)
            or ("in_vivo" in distinct_contexts and len(distinct_contexts) > 1)
        )
        if incompatible_pair:
            conflict_counterexamples.append(
                {
                    "kind": "ARBITER_LITERATURE_CONFLICT",
                    "code": "ASSAY_CONTEXT_CONFLICT",
                    "severity": "error",
                    "compound_id": comp_id,
                    "target_accessions": list(targets),
                    "record_count": len(ctx_rows),
                    "assay_contexts": distinct_contexts,
                    "message": (
                        f"Incompatible assay contexts mixed for {comp_id}: "
                        f"{', '.join(distinct_contexts)}."
                    ),
                    "remediation": "stratify_by_assay_context_before_sar_or_ranking",
                    "evidence_rows": ctx_rows[:10],
                }
            )

        # 3. >10x potency spread check.
        potency_rows = [r for r in rows if r["potency_nm"] is not None and r["potency_nm"] > 0]
        if len(potency_rows) >= 2:
            vals = [float(r["potency_nm"]) for r in potency_rows]
            min_v = min(vals)
            max_v = max(vals)
            fold_spread = max_v / min_v
            if fold_spread > spread_fold_threshold:
                conflict_counterexamples.append(
                    {
                        "kind": "ARBITER_LITERATURE_CONFLICT",
                        "code": "POTENCY_SPREAD_CONFLICT",
                        "severity": "error",
                        "compound_id": comp_id,
                        "target_accessions": list(targets),
                        "record_count": len(potency_rows),
                        "min_nm": round(min_v, 6),
                        "max_nm": round(max_v, 6),
                        "fold_spread": round(fold_spread, 3),
                        "threshold_fold": spread_fold_threshold,
                        "message": (
                            f"Potency spread {fold_spread:.2f}x exceeds {spread_fold_threshold:g}x "
                            f"threshold for {comp_id} ({min_v:g}–{max_v:g} nM)."
                        ),
                        "remediation": "audit_assay_protocol_stereochemistry_and_outliers",
                        "evidence_rows": potency_rows[:10],
                    }
                )

    return {
        "ok": len(conflict_counterexamples) == 0,
        "compound_count": len({cid for cid, _ in grouped}),
        "record_count": sum(len(v) for v in grouped.values()),
        "spread_fold_threshold": spread_fold_threshold,
        "conflict_count": len(conflict_counterexamples),
        "conflict_codes": sorted({c["code"] for c in conflict_counterexamples}),
        "conflict_counterexamples": conflict_counterexamples,
    }


def _detect_retired_structure_marker(row: Mapping[str, Any]) -> str | None:
    """Detect MemStrata obsolete/superseded/retracted markers on a structure index row."""
    for flag in ("obsolete", "superseded", "retracted"):
        if row.get(flag) is True:
            return flag
    if row.get("superseded_by") or row.get("replaced_by"):
        return "superseded"
    for field in ("status", "pdb_status", "rcsb_status", "lifecycle_status", "memstrata_status"):
        val = row.get(field)
        if isinstance(val, str):
            norm = val.strip().lower()
            if norm in _RETIRED_STRUCTURE_MARKERS:
                return norm
            for marker in ("obsolete", "superseded", "retracted"):
                if marker in norm:
                    return marker
    return None


def _verify_bundle_manifest(bundle_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        return {"present": False, "verified_files": 0, "checked_files": 0}, []
    errors: list[dict[str, Any]] = []
    try:
        manifest = _read_json(manifest_path)
    except (OSError, json.JSONDecodeError) as exc:
        return (
            {"present": True, "verified_files": 0, "checked_files": 0},
            [{"code": "INVALID_BUNDLE_MANIFEST", "message": f"Invalid manifest.json: {exc}"}],
        )
    files = manifest.get("files") if isinstance(manifest, Mapping) else None
    if not isinstance(files, list):
        return (
            {"present": True, "verified_files": 0, "checked_files": 0},
            [{"code": "INVALID_BUNDLE_MANIFEST", "message": "manifest.json missing 'files' list"}],
        )
    checked = 0
    verified = 0
    for entry in files:
        if not isinstance(entry, Mapping) or not entry.get("path"):
            continue
        rel = str(entry["path"])
        target = (bundle_dir / rel).resolve()
        try:
            target.relative_to(bundle_dir)
        except ValueError:
            errors.append(
                {
                    "code": "MANIFEST_PATH_ESCAPE",
                    "message": f"Manifest path escapes bundle directory: {rel}",
                    "path": rel,
                }
            )
            continue
        checked += 1
        if not target.is_file():
            errors.append(
                {
                    "code": "MANIFEST_FILE_MISSING",
                    "message": f"Manifest file missing on disk: {rel}",
                    "path": rel,
                }
            )
            continue
        expected_hash = entry.get("sha256")
        if expected_hash:
            actual_hash, _ = sha256_file(target)
            if actual_hash != str(expected_hash):
                errors.append(
                    {
                        "code": "MANIFEST_CHECKSUM_MISMATCH",
                        "message": f"SHA-256 mismatch for {rel}",
                        "path": rel,
                        "expected_sha256": str(expected_hash),
                        "actual_sha256": actual_hash,
                    }
                )
                continue
        verified += 1
    return {"present": True, "checked_files": checked, "verified_files": verified}, errors


def _extract_smiles(row: Mapping[str, Any]) -> str:
    for key in ("smiles_rdkit", "rdkit_smiles", "canonical_smiles", "smiles", "smiles_source", "source_smiles"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _resolve_sdf_candidates(
    compounds_dir: Path,
    row: Mapping[str, Any],
    sdf_index_by_id: Mapping[str, list[Mapping[str, Any]]],
    candidate_id: str,
) -> list[tuple[Path, Any]]:
    found: list[tuple[Path, Any]] = []
    seen: set[Path] = set()
    for item in sdf_index_by_id.get(candidate_id, []):
        if item.get("status") == "written" and item.get("file"):
            p = (compounds_dir / str(item["file"])).resolve()
            if p not in seen:
                seen.add(p)
                found.append((p, item.get("origin")))
    raw_sdf_files = row.get("sdf_files") or row.get("sdf_path") or ""
    if isinstance(raw_sdf_files, str) and raw_sdf_files.strip():
        for part in raw_sdf_files.split(";"):
            token = part.strip()
            if not token:
                continue
            p = Path(token)
            if not p.is_absolute():
                p = (compounds_dir / token).resolve()
            if p not in seen:
                seen.add(p)
                found.append((p, row.get("origin")))
    return found


def _compound_aliases(row: Mapping[str, Any]) -> set[tuple[str, str]]:
    aliases = {
        ("label", str(row.get("label") or "").strip()),
        ("smiles", _extract_smiles(row)),
        ("inchikey", str(row.get("inchikey") or row.get("InChIKey") or "").strip()),
    }
    return {alias for alias in aliases if alias[1]}


def _collect_bundle_evidence_rows(
    root: Path,
    compounds: Mapping[str, Mapping[str, Any]],
    reviews: Mapping[str, Mapping[str, Any]],
    targets: Sequence[str],
    warnings: list[str],
) -> list[dict[str, Any]]:
    # Native bundles separate structure identity (compounds/index.json) from
    # the curated measurements (evidence/reviewed.json). Join by ID, never by
    # display label. Do not count the index's summary PMID as another readout.
    aliases: dict[tuple[str, str], set[str]] = defaultdict(set)
    candidate_targets: dict[str, tuple[str, ...]] = {}
    evidence_rows: list[Mapping[str, Any]] = []
    for cid, row in compounds.items():
        for alias in _compound_aliases(row):
            aliases[alias].add(cid)
        review = reviews.get(cid, {})
        declared, reviewed = _target_scope(row), _target_scope(review)
        if declared and reviewed and not set(reviewed).issubset(declared):
            raise ValueError(f"Review contradicts target scope of {cid}")
        candidate_targets[cid] = reviewed or declared
        if review and review.get("measurements"):
            combined = dict(row)
            combined["measurements"] = list(review["measurements"])
            if review.get("target_accessions"):
                combined["target_accessions"] = review["target_accessions"]
            for item in row.get("measurements") or []:
                if item not in combined["measurements"]:
                    combined["measurements"].append(item)
            evidence_rows.append(combined)
        else:
            evidence_rows.append(row)
    scopes: dict[tuple[str, str], set[str]] = {}
    for rel in (
        "evidence/activities.json",
        "evidence/measurements.json",
        "evidence/potency.json",
        "dossier.json",
        "evidence/collection/dossier.json",
    ):
        path = root / rel
        if not path.is_file():
            continue
        data = _read_json(path)
        if isinstance(data, list):
            evidence_rows.extend(item for item in data if isinstance(item, Mapping))
        elif isinstance(data, Mapping):
            if path.name == "dossier.json" and data.get("targets") and isinstance(data["targets"][0], Mapping):
                # Recheck native bundles (including older reviews) against the
                # actual collection. Legacy flat exports need no MolOrigin import.
                from molorigin.workflows.review import reference_target_index

                scopes = reference_target_index(data)
                if not targets:
                    targets = [t["accession"] for t in data["targets"]]
            for key in ("activities", "measurements", "potency_records", "bioactivities", "records"):
                val = data.get(key)
                if isinstance(val, list):
                    evidence_rows.extend(item for item in val if isinstance(item, Mapping))

    def source_targets(ref: Mapping[str, Any], declared: tuple[str, ...]) -> tuple[str, ...]:
        key = (ref.get("source"), str(ref.get("record_id") or ""))
        scope = scopes.get(key)
        if scope is None and (key[0] == "bindingdb" or (key[0] == "chembl" and key[1].isdigit())):
            raise ValueError(f"Missing target provenance for {key[0]}:{key[1]}")
        if scope is None:
            return declared
        matched = scope.intersection(declared) if declared else scope
        if not matched:
            raise ValueError(f"Target mismatch for {key[0]}:{key[1]}: {declared}")
        return tuple(sorted(matched))

    for cid, scope in candidate_targets.items():
        if targets and not set(scope).issubset(targets):
            raise ValueError(f"Candidate {cid} is outside the bundle target scope")
        for ref in reviews.get(cid, {}).get("references", []):
            source_targets(ref, scope)

    resolved = []
    for row in _flatten_potency_records(evidence_rows):
        cid = _compound_id(row)
        if cid is None:
            matches = set()
            for alias in _compound_aliases(row):
                owners = aliases.get(alias, set())
                if owners and alias[1] in compounds and alias[1] not in owners:
                    raise ValueError(f"Compound alias collides with ID: {alias[1]}")
                matches.update(owners)
            if len(matches) > 1:
                raise ValueError(f"Ambiguous compound aliases for {sorted(matches)}")
            cid = next(iter(matches), None)
        if cid is None:
            continue
        if cid not in compounds:
            warnings.append(f"unknown_evidence_compound_id:{cid}")
            continue
        row["parent_id"] = cid
        declared = candidate_targets[cid]
        scope = _target_scope(row) or declared
        if declared and not set(scope).issubset(declared):
            raise ValueError(f"Measurement outside target scope of {cid}")
        if row.get("reference") is not None:
            scope = source_targets(row["reference"], scope)
        if row.get("source") and row.get("record_id") is not None:
            scope = source_targets(row, scope)
        if targets and not set(scope).issubset(targets):
            raise ValueError(f"Measurement for {cid} is outside the bundle target scope")
        if scope:
            row["target_accessions"] = list(scope)
            row["target_id"] = scope[0] if len(scope) == 1 else "unspecified"
        resolved.append(row)
    return resolved


def _extract_literature_measurements_from_row(
    row: Mapping[str, Any],
) -> list[tuple[str, float, str | None]]:
    """Extract (endpoint, value, unit) literature activity/affinity tuples from a bundle row."""
    extracted: list[tuple[str, float, str | None]] = []

    raw_ep = row.get("endpoint")
    if isinstance(raw_ep, str) and raw_ep.strip() and _is_finite_number(row.get("value")):
        unit_raw = row.get("unit") or row.get("units") or row.get("standard_units")
        extracted.append(
            (
                raw_ep.strip(),
                float(row["value"]),
                str(unit_raw).strip() if unit_raw else None,
            )
        )

    for nm_key in _NM_FIELDS:
        val = row.get(nm_key)
        if _is_finite_number(val) and float(val) > 0.0:
            extracted.append((nm_key, float(val), "nM"))

    for log_key in _LOG_FIELDS:
        val = row.get(log_key)
        if _is_finite_number(val) and 0.0 < float(val) < 20.0:
            extracted.append((log_key, float(val), "log10_M"))

    for dg_key in (
        "dg_kcal_mol",
        "ddg_kcal_mol",
        "affinity_kcal_mol",
        "binding_dg_kcal_mol",
        "delta_g_kcal_mol",
    ):
        val = row.get(dg_key)
        if _is_finite_number(val):
            extracted.append((dg_key, float(val), "kcal/mol"))

    if not extracted:
        potency_nm = _extract_potency_nm(row)
        if potency_nm is not None:
            std_type = row.get("standard_type")
            if isinstance(std_type, str) and std_type.strip():
                ep_name = f"{std_type.strip().lower()}_nm"
            else:
                ep_name = "potency_nm"
                for k in ("ic50", "ki", "kd", "ec50"):
                    if _is_finite_number(row.get(k)):
                        ep_name = f"{k}_nm"
                        break
            extracted.append((ep_name, float(potency_nm), "nM"))

    return extracted


_READOUT_FIELDS = (
    "assay", "context", "comparison_group", "reference", "relation", "error", "target_accessions",
)


def _measurement_provenance(row: Mapping[str, Any]) -> bytes:
    """Keep distinct readouts at the same value while making replay idempotent."""
    data = {key: row[key] for key in _READOUT_FIELDS if row.get(key) is not None}
    if row.get("assay_id") is not None:
        data["assay_id"] = str(row["assay_id"])
    return canonical_json_bytes(data)


def _commit_origin_to_cat_to_ledger(
    ledger_dir: str | Path,
    *,
    bundle_root: Path,
    targets: Sequence[str],
    receptors: Sequence[Mapping[str, Any]],
    compounds: Sequence[Mapping[str, Any]],
    retired_structures: Sequence[Mapping[str, Any]],
    evidence_rows: Sequence[Mapping[str, Any]],
    conflicts: Sequence[Mapping[str, Any]],
    library_tsv_info: Mapping[str, Any] | None,
) -> dict[str, Any]:
    ledger = WorkspaceLedger(resolve_ledger_dir(ledger_dir=ledger_dir))
    ledger.init()

    attached_artifacts: list[Any] = []
    for rel_name in (
        "dossier.json",
        "manifest.json",
        "compounds/index.json",
        "evidence/reviewed.json",
        "evidence/collection/dossier.json",
    ):
        candidate_file = bundle_root / rel_name
        if candidate_file.is_file():
            art = attach_artifact_idempotent(
                ledger, candidate_file, kind="other", producer="molorigin"
            )
            attached_artifacts.append(art)

    for rec in receptors:
        rec_path = Path(str(rec["path"]))
        if rec_path.is_file():
            art = attach_artifact_idempotent(ledger, rec_path, kind="pdb", producer="molorigin")
            attached_artifacts.append(art)

    if isinstance(library_tsv_info, Mapping) and library_tsv_info.get("path"):
        tsv_path = Path(str(library_tsv_info["path"]))
        if tsv_path.is_file():
            art = attach_artifact_idempotent(ledger, tsv_path, kind="other", producer="molorigin")
            attached_artifacts.append(art)

    candidates_added = 0
    candidates_existing = 0
    candidate_conflicts: list[str] = []
    registered_ids: set[str] = set()
    compound_origin_struct: dict[str, str] = {}

    for comp in compounds:
        pid = str(comp["parent_id"])
        smiles = str(comp["smiles"])
        _, c_status = register_candidate_idempotent(
            ledger, parent_id=pid, smiles=smiles, source="molorigin"
        )
        if c_status == "added":
            candidates_added += 1
        elif c_status == "existing":
            candidates_existing += 1
        elif c_status == "conflict":
            candidate_conflicts.append(pid)
            continue
        else:
            continue
        registered_ids.add(pid)

        if comp.get("sdf_path"):
            sdf_p = Path(str(comp["sdf_path"]))
            if sdf_p.is_file():
                art = attach_artifact_idempotent(
                    ledger, sdf_p, kind="sdf", producer="molorigin", parent_id=pid
                )
                attached_artifacts.append(art)

        orig = comp.get("origin")
        if isinstance(orig, Mapping):
            orig_sid = orig.get("structure_id") or orig.get("pdb_id")
            if isinstance(orig_sid, str) and orig_sid.strip():
                compound_origin_struct[pid] = orig_sid.strip()

    default_target = str(targets[0]) if len(targets) == 1 else "unspecified"
    existing_lit = {
        (
            m.parent_id,
            m.endpoint,
            m.source,
            m.metadata.get("unit"),
            m.value if _is_finite_number(m.value) else str(m.value),
            str(m.premise_scope.get("target_id", "")),
            str(m.premise_scope.get("assay_type", "")),
            str(m.premise_scope.get("structure_id", "")),
            _measurement_provenance(m.metadata),
        )
        for m in ledger.list_measurements(evidence_class="literature", view="all")
    }

    recorded_measurement_ids: list[str] = []
    for row in evidence_rows:
        parent_id = row["parent_id"]
        if parent_id not in registered_ids:
            continue

        extracted_items = _extract_literature_measurements_from_row(row)
        if not extracted_items:
            continue

        pub_id = publication_id(row)
        assay_type = str(
            assay_context(row) or row.get("assay_type") or "unspecified"
        ).strip()
        target_id = str(
            row.get("target_id")
            or row.get("target")
            or row.get("accession")
            or default_target
        ).strip()
        raw_struct = row.get("structure_id") or row.get("pdb_id")
        if isinstance(raw_struct, str) and raw_struct.strip():
            structure_id = raw_struct.strip()
        elif parent_id in compound_origin_struct:
            structure_id = compound_origin_struct[parent_id]
        else:
            structure_id = "unspecified"

        premise_scope = {
            "target_id": target_id or "unspecified",
            "assay_type": assay_type or "unspecified",
            "structure_id": structure_id or "unspecified",
        }
        ref = row.get("reference")
        source_tag = f"molorigin:{pub_id}" if pub_id else "molorigin:bundle"
        if not pub_id and isinstance(ref, Mapping) and ref.get("source") and ref.get("record_id"):
            source_tag = f"molorigin:{ref['source']}:{ref['record_id']}"

        for ep_name, ep_val, ep_unit in extracted_items:
            dedup_sig = (
                parent_id,
                ep_name,
                source_tag,
                ep_unit,
                ep_val,
                premise_scope["target_id"],
                premise_scope["assay_type"],
                premise_scope["structure_id"],
                _measurement_provenance(row),
            )
            if dedup_sig in existing_lit:
                continue
            existing_lit.add(dedup_sig)

            meta: dict[str, Any] = {"bundle_dir": str(bundle_root)}
            for key in _READOUT_FIELDS:
                if row.get(key) is not None:
                    meta[key] = row[key]
            if pub_id:
                meta["publication_id"] = pub_id
            if ep_unit:
                meta["unit"] = ep_unit
            if row.get("assay_id") is not None:
                meta["assay_id"] = str(row["assay_id"])

            meas = ledger.record_measurement(
                parent_id=parent_id,
                endpoint=ep_name,
                value=ep_val,
                evidence_class="literature",
                source=source_tag,
                metadata=meta,
                premise_scope=premise_scope,
            )
            recorded_measurement_ids.append(meas.record_id)

    recorded_conflicts = 0
    if conflicts:
        existing_conflicts = {
            canonical_json_bytes(event.payload)
            for event in ledger.list_events(kind="literature_conflict")
        }
        for conflict in conflicts:
            payload = {"bundle_dir": str(bundle_root), **conflict}
            signature = canonical_json_bytes(payload)
            if signature not in existing_conflicts:
                ledger.append_event("literature_conflict", payload)
                existing_conflicts.add(signature)
                recorded_conflicts += 1

    already_retired = {
        (r.premise_key, str(r.premise_value)) for r in ledger.list_retirements()
    }
    retired_premise_results: list[dict[str, Any]] = []
    for entry in retired_structures:
        sid = str(entry.get("pdb_id") or entry.get("accession") or "").strip()
        if not sid or sid == "unknown":
            continue
        active_for_sid = ledger.list_measurements(
            view="active", premise_filter={"structure_id": sid}
        )
        if ("structure_id", sid) in already_retired and not active_for_sid:
            continue
        ret_res = ledger.retire_premise(
            "structure_id",
            sid,
            reason=str(entry.get("reason") or f"MemStrata retired structure ({entry.get('marker')})"),
            superseded_by=(
                str(entry["superseded_by"]) if entry.get("superseded_by") else None
            ),
        )
        already_retired.add(("structure_id", sid))
        retired_premise_results.append(ret_res)

    return {
        "ledger_dir": str(ledger.root),
        "artifacts_attached": len(attached_artifacts),
        "artifact_ids": [a.artifact_id for a in attached_artifacts],
        "candidates_added": candidates_added,
        "candidates_existing": candidates_existing,
        "candidate_conflicts": candidate_conflicts,
        "literature_measurements_recorded": len(recorded_measurement_ids),
        "literature_conflicts_recorded": recorded_conflicts,
        "measurement_ids": recorded_measurement_ids,
        "retired_premise_count": len(retired_premise_results),
        "retired_premises": retired_premise_results,
    }


def build_origin_to_cat_manifest(
    bundle_dir: str | Path,
    *,
    strict: bool = False,
    library_tsv_out: str | Path | None = None,
    spread_fold_threshold: float = DEFAULT_POTENCY_SPREAD_FOLD,
    ledger_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate a MolOrigin bundle and emit a deterministic MolCat input manifest.

    Flags unknown/unresolved structures and compounds rather than guessing from local labels,
    quarantines MemStrata retired (obsolete/superseded/retracted) structures, challenges
    literature potency consensus for amplification, assay mixing, and >10x spread conflicts,
    and optionally commits artifacts, candidates, literature measurements, and retired
    structure premises directly into ``WorkspaceLedger``.
    """
    root = Path(bundle_dir).expanduser().resolve()
    errors: list[dict[str, Any]] = []
    warnings: list[str] = []
    receptors: list[dict[str, Any]] = []
    unresolved_structures: list[dict[str, Any]] = []
    retired_structures: list[dict[str, Any]] = []
    compounds: list[dict[str, Any]] = []
    unresolved_compounds: list[dict[str, Any]] = []

    if not root.is_dir():
        return {
            "schema": BRIDGE_SCHEMA,
            "ok": False,
            "bundle_dir": str(root),
            "targets": [],
            "mode": None,
            "manifest_integrity": {"present": False, "checked_files": 0, "verified_files": 0},
            "receptors": [],
            "compounds": [],
            "unresolved_structures": [],
            "retired_structure_count": 0,
            "retired_structures": [],
            "unresolved_compounds": [],
            "conflict_counterexamples": [],
            "literature_consensus": {
                "ok": True,
                "compound_count": 0,
                "record_count": 0,
                "spread_fold_threshold": spread_fold_threshold,
                "conflict_count": 0,
                "conflict_codes": [],
                "conflict_counterexamples": [],
            },
            "warnings": [],
            "errors": [
                {
                    "code": "MISSING_BUNDLE_DIR",
                    "message": f"MolOrigin bundle directory does not exist: {root}",
                }
            ],
            "ledger_commit": None,
            "created_utc": utc_iso(),
        }

    manifest_integrity, manifest_errors = _verify_bundle_manifest(root)
    errors.extend(manifest_errors)

    run_meta: dict[str, Any] = {}
    run_json_path = root / "run.json"
    if run_json_path.is_file():
        try:
            loaded = _read_json(run_json_path)
            if isinstance(loaded, dict):
                run_meta = loaded
        except (OSError, json.JSONDecodeError) as exc:
            errors.append({"code": "INVALID_RUN_JSON", "message": f"Invalid run.json: {exc}"})

    # 1. Validate experimental & aligned structures (quarantining MemStrata retired structures).
    struct_root = root / "structures" / "experimental"
    struct_index_path = struct_root / "index.json"
    seen_receptor_paths: set[str] = set()
    res_by_pdb: dict[str, Any] = {}
    retired_pdb_ids: dict[str, tuple[str, Any]] = {}
    retired_seen: set[tuple[str, str | None, str]] = set()

    def _quarantine_retired(
        *,
        pdb_id: str | None,
        accession: str | None,
        marker: str,
        status: str,
        superseded_by: Any,
        reason: str | None,
    ) -> None:
        pid = pdb_id or "unknown"
        dedup_key = (pid, accession, marker)
        if dedup_key not in retired_seen:
            retired_seen.add(dedup_key)
            retired_structures.append(
                {
                    "pdb_id": pid,
                    "accession": accession,
                    "marker": marker,
                    "status": status,
                    "superseded_by": str(superseded_by) if superseded_by else None,
                    "reason": str(
                        reason
                        or f"MemStrata retired structure ({marker}); quarantined rather than passing to MolCat."
                    ),
                }
            )
            warnings.append(f"retired_structure_quarantined:{pid}:{marker}")

    if struct_index_path.is_file():
        try:
            struct_index = _read_json(struct_index_path)
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(
                {
                    "code": "INVALID_STRUCTURES_INDEX",
                    "message": f"Invalid structures/experimental/index.json: {exc}",
                }
            )
            struct_index = {}

        site_mode_by_pdb: dict[str, Any] = {}
        retention_by_pdb: dict[str, dict[str, Any]] = {}
        for srow in struct_index.get("structures") or []:
            if not isinstance(srow, Mapping):
                continue
            pdb_id = str(srow.get("pdb_id", ""))
            status = str(srow.get("status", "unknown"))
            res_by_pdb[pdb_id] = srow.get("resolution_angstrom")
            if pdb_id:
                s_mode = srow.get("binding_site_mode") or srow.get("site_mode") or srow.get("conformation_state")
                if s_mode:
                    site_mode_by_pdb[pdb_id] = str(s_mode).strip().lower()
                if isinstance(srow.get("structural_retention_manifest"), Mapping):
                    retention_by_pdb[pdb_id] = dict(srow["structural_retention_manifest"])
                elif any(srow.get(k) for k in ("conserved_waters", "retained_waters", "retained_metals", "retained_cofactors", "has_bridging_waters")):
                    retention_by_pdb[pdb_id] = {
                        "pdb_id": pdb_id.upper(),
                        "binding_site_mode": site_mode_by_pdb.get(pdb_id),
                        "has_bridging_waters": bool(srow.get("has_bridging_waters") or srow.get("conserved_waters") or srow.get("retained_waters")),
                        "retained_waters": list(srow.get("conserved_waters") or srow.get("retained_waters") or []),
                        "retained_metals": list(srow.get("retained_metals") or []),
                        "retained_cofactors": list(srow.get("retained_cofactors") or []),
                    }
            retired_marker = _detect_retired_structure_marker(srow)
            if retired_marker is not None:
                superseded_by = srow.get("superseded_by") or srow.get("replaced_by")
                if pdb_id:
                    retired_pdb_ids[pdb_id] = (retired_marker, superseded_by)
                _quarantine_retired(
                    pdb_id=pdb_id,
                    accession=None,
                    marker=retired_marker,
                    status=status,
                    superseded_by=superseded_by,
                    reason=srow.get("reason"),
                )
                continue
            if status != "pdb_written":
                unresolved_structures.append(
                    {
                        "pdb_id": pdb_id,
                        "accession": None,
                        "status": status,
                        "reason": str(srow.get("reason") or f"structure status={status}"),
                    }
                )

        aligned_records = struct_index.get("alignments") or []
        for arow in aligned_records:
            if not isinstance(arow, Mapping):
                continue
            status = str(arow.get("status", "unknown"))
            pdb_id = str(arow.get("pdb_id", "")) or None
            accession = str(arow.get("accession", "")) or None

            retired_marker = _detect_retired_structure_marker(arow)
            if retired_marker is None and pdb_id and pdb_id in retired_pdb_ids:
                retired_marker, inherited_sup = retired_pdb_ids[pdb_id]
                superseded_by = arow.get("superseded_by") or arow.get("replaced_by") or inherited_sup
            else:
                superseded_by = arow.get("superseded_by") or arow.get("replaced_by")
            if retired_marker is not None:
                _quarantine_retired(
                    pdb_id=pdb_id,
                    accession=accession,
                    marker=retired_marker,
                    status=status,
                    superseded_by=superseded_by,
                    reason=arow.get("reason"),
                )
                continue

            if status in _UNRESOLVED_STRUCTURE_STATUSES or status not in {"aligned", "reference"}:
                unresolved_structures.append(
                    {
                        "pdb_id": pdb_id,
                        "accession": accession,
                        "status": status,
                        "reason": str(arow.get("reason") or f"alignment status={status}"),
                    }
                )
                continue
            rel_file = arow.get("file")
            if not rel_file:
                unresolved_structures.append(
                    {
                        "pdb_id": pdb_id,
                        "accession": accession,
                        "status": "missing_file_field",
                        "reason": "Alignment record missing 'file' path",
                    }
                )
                continue
            pdb_path = (struct_root / str(rel_file)).resolve()
            check = validate_pdb_file(pdb_path)
            if not check.get("ok"):
                unresolved_structures.append(
                    {
                        "pdb_id": pdb_id,
                        "accession": accession,
                        "status": check.get("code", "INVALID_PDB"),
                        "reason": check.get("error", "PDB validation failed"),
                    }
                )
                continue
            if arow.get("high_rmsd"):
                warnings.append(
                    f"high_alignment_rmsd:{pdb_id or pdb_path.name}:{arow.get('rmsd_angstrom')}"
                )
            seen_receptor_paths.add(str(pdb_path))
            rec_entry = {
                "pdb_id": pdb_id or pdb_path.stem,
                "accession": accession,
                "path": str(pdb_path),
                "sha256": check["sha256"],
                "atom_count": check["atom_count"],
                "chains": check["chains"],
                "aligned": True,
                "status": status,
                "rmsd_angstrom": arow.get("rmsd_angstrom"),
                "high_rmsd": bool(arow.get("high_rmsd", False)),
                "resolution_angstrom": res_by_pdb.get(pdb_id or ""),
            }
            if site_mode_by_pdb.get(pdb_id or ""):
                rec_entry["binding_site_mode"] = site_mode_by_pdb[pdb_id or ""]
            if retention_by_pdb.get(pdb_id or ""):
                rec_entry["structural_retention_manifest"] = retention_by_pdb[pdb_id or ""]
            receptors.append(rec_entry)

        # Fallback: include non-aligned pdb_written structures if no alignments were produced.
        if not receptors:
            for srow in struct_index.get("structures") or []:
                if not isinstance(srow, Mapping) or srow.get("status") != "pdb_written":
                    continue
                if _detect_retired_structure_marker(srow) is not None:
                    continue
                pdb_id_raw = str(srow.get("pdb_id") or "")
                if pdb_id_raw and pdb_id_raw in retired_pdb_ids:
                    continue
                rel_pdb = srow.get("pdb_file")
                if not rel_pdb:
                    continue
                pdb_path = (struct_root / str(rel_pdb)).resolve()
                if str(pdb_path) in seen_receptor_paths:
                    continue
                check = validate_pdb_file(pdb_path)
                if check.get("ok"):
                    seen_receptor_paths.add(str(pdb_path))
                    unaligned_entry = {
                        "pdb_id": str(srow.get("pdb_id") or pdb_path.stem),
                        "accession": None,
                        "path": str(pdb_path),
                        "sha256": check["sha256"],
                        "atom_count": check["atom_count"],
                        "chains": check["chains"],
                        "aligned": False,
                        "status": "pdb_written_unaligned",
                        "rmsd_angstrom": None,
                        "high_rmsd": False,
                        "resolution_angstrom": srow.get("resolution_angstrom"),
                    }
                    if site_mode_by_pdb.get(pdb_id_raw):
                        unaligned_entry["binding_site_mode"] = site_mode_by_pdb[pdb_id_raw]
                    if retention_by_pdb.get(pdb_id_raw):
                        unaligned_entry["structural_retention_manifest"] = retention_by_pdb[pdb_id_raw]
                    receptors.append(unaligned_entry)
                else:
                    unresolved_structures.append(
                        {
                            "pdb_id": str(srow.get("pdb_id") or pdb_path.stem),
                            "accession": None,
                            "status": check.get("code", "INVALID_PDB"),
                            "reason": check.get("error", "PDB validation failed"),
                        }
                    )
    else:
        # Directory scan fallback when structures/experimental/index.json is absent.
        aligned_dir = struct_root / "aligned"
        if aligned_dir.is_dir():
            for pdb_path in sorted(aligned_dir.rglob("*.pdb")):
                check = validate_pdb_file(pdb_path)
                if check.get("ok"):
                    receptors.append(
                        {
                            "pdb_id": pdb_path.stem,
                            "accession": pdb_path.parent.parent.name
                            if pdb_path.parent.parent != aligned_dir
                            else None,
                            "path": str(pdb_path.resolve()),
                            "sha256": check["sha256"],
                            "atom_count": check["atom_count"],
                            "chains": check["chains"],
                            "aligned": True,
                            "status": "aligned_scanned",
                            "rmsd_angstrom": None,
                            "high_rmsd": False,
                            "resolution_angstrom": None,
                        }
                    )
                else:
                    unresolved_structures.append(
                        {
                            "pdb_id": pdb_path.stem,
                            "accession": None,
                            "status": check.get("code", "INVALID_PDB"),
                            "reason": check.get("error", "PDB validation failed"),
                        }
                    )

    # 2. Validate reviewed compounds & SDFs (never guessing unknown structures).
    compounds_dir = root / "compounds"
    compounds_index_path = compounds_dir / "index.json"
    reviewed_path = root / "evidence" / "reviewed.json"

    raw_compounds: list[Mapping[str, Any]] = []
    reviewed_candidates: list[Mapping[str, Any]] = []
    reviewed_conflicts: list[Mapping[str, Any]] = []
    sdf_index_by_id: dict[str, list[Mapping[str, Any]]] = {}

    if compounds_index_path.is_file():
        try:
            comp_index = _read_json(compounds_index_path)
            if isinstance(comp_index, Mapping):
                raw_compounds = [
                    row for row in (comp_index.get("compounds") or []) if isinstance(row, Mapping)
                ]
                for sdf_entry in comp_index.get("sdf") or []:
                    if isinstance(sdf_entry, Mapping) and sdf_entry.get("candidate_id"):
                        cid = str(sdf_entry["candidate_id"]).strip()
                        sdf_index_by_id.setdefault(cid, []).append(sdf_entry)
                        if sdf_entry.get("status") != "written":
                            warnings.append(
                                f"sdf_preparation_issue:{cid}:{sdf_entry.get('status')}"
                            )
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(
                {
                    "code": "INVALID_COMPOUNDS_INDEX",
                    "message": f"Invalid compounds/index.json: {exc}",
                }
            )
    if reviewed_path.is_file():
        try:
            reviewed_data = _read_json(reviewed_path)
            if not isinstance(reviewed_data, Mapping):
                raise ValueError("Expected an object")
            reviewed_candidates = reviewed_data.get("candidates", [])
            reviewed_conflicts = reviewed_data.get("conflicts", [])
            for rows in (reviewed_candidates, reviewed_conflicts):
                if not isinstance(rows, list) or not all(isinstance(row, Mapping) for row in rows):
                    raise ValueError("Expected an array of objects")
            if not compounds_index_path.is_file():
                raw_compounds = reviewed_candidates
        except (OSError, ValueError) as exc:
            reviewed_candidates, reviewed_conflicts = [], []
            errors.append(
                {
                    "code": "INVALID_REVIEWED_JSON",
                    "message": f"Invalid evidence/reviewed.json: {exc}",
                }
            )

    targets_list = [str(t) for t in (run_meta.get("targets") or [])]
    try:
        indexed = _index_candidates(raw_compounds, allow_generated=True)
        reviews = _index_candidates(reviewed_candidates)
        evidence_rows = _collect_bundle_evidence_rows(
            root, indexed, reviews, targets_list, warnings
        )
    except (OSError, ImportError, KeyError, TypeError, ValueError) as exc:
        errors.append({"code": "INVALID_EVIDENCE_IDENTITY", "message": str(exc)})
        indexed, evidence_rows = {}, []

    for candidate_id, row in indexed.items():
        label = str(row.get("label") or candidate_id)
        identity_status = str(row.get("identity_status") or "").strip().lower()
        smiles = _extract_smiles(row)
        inchikey = str(row.get("inchikey") or row.get("InChIKey") or "").strip() or None

        chemical_status = str(row.get("chemical_status") or "").strip().lower()
        reason = None
        if chemical_status in _UNRESOLVED_IDENTITY_MARKERS or chemical_status == "no_verified_structure":
            # MolOrigin may already have populated SMILES before a failed identity check.
            reason = f"chemical_status={chemical_status}"
        elif identity_status in _UNRESOLVED_IDENTITY_MARKERS:
            reason = f"identity_status={identity_status}"
        elif not smiles:
            reason = "missing_smiles_structure"
        if reason:
            unresolved_compounds.append(
                {
                    "candidate_id": candidate_id,
                    "label": label,
                    "identity_status": identity_status or "missing",
                    "reason": (
                        f"Unresolved chemical structure ({reason}); excluded rather than "
                        "guessing structure from local label."
                    ),
                }
            )
            continue

        sdf_refs = _resolve_sdf_candidates(compounds_dir, row, sdf_index_by_id, candidate_id)
        sdf_path_str: str | None = None
        sdf_sha256: str | None = None
        has_3d: bool | None = None
        hydrogen_count: int | None = None
        origin: Any = row.get("origin")

        for sdf_path, sdf_origin in sdf_refs:
            if not sdf_path.is_file():
                warnings.append(f"missing_sdf:{candidate_id}:{sdf_path.name}")
                continue
            fhash, fsize = sha256_file(sdf_path)
            if fsize == 0:
                warnings.append(f"empty_sdf:{candidate_id}:{sdf_path.name}")
                continue
            blocks = split_sdf_records(sdf_path.read_text(encoding="utf-8", errors="replace"))
            if not blocks:
                warnings.append(f"unreadable_sdf:{candidate_id}:{sdf_path.name}")
                continue
            parsed = parse_molblock(blocks[0])
            if parsed.parse_error is not None:
                warnings.append(f"unreadable_sdf:{candidate_id}:{parsed.parse_error}")
                continue
            sdf_path_str = str(sdf_path)
            sdf_sha256 = fhash
            has_3d = parsed.finite_coordinates and parsed.z_spread >= DEFAULT_MIN_Z_SPREAD
            hydrogen_count = parsed.hydrogen_count
            if sdf_origin is not None:
                origin = sdf_origin
            break

        compounds.append(
            {
                "parent_id": candidate_id,
                "candidate_id": candidate_id,
                "label": label,
                "smiles": smiles,
                "inchikey": inchikey,
                "identity_status": identity_status or "resolved",
                "sdf_path": sdf_path_str,
                "sdf_sha256": sdf_sha256,
                "has_3d": has_3d,
                "hydrogen_count": hydrogen_count,
                "origin": origin,
            }
        )

    # 3. VeriHarness Literature Consensus Challenger.
    consensus_report = challenge_literature_consensus(
        evidence_rows,
        spread_fold_threshold=spread_fold_threshold,
    )
    conflict_counterexamples = consensus_report["conflict_counterexamples"]
    # Keep MolOrigin's adjudication and the original comparison group even if
    # the caller selects a different threshold for the independent check.
    by_scope = {
        (finding["compound_id"], tuple(finding["target_accessions"])): finding
        for finding in conflict_counterexamples
        if finding["code"] == "POTENCY_SPREAD_CONFLICT"
    }
    for conflict in reviewed_conflicts:
        try:
            cid = _compound_id(conflict)
            if cid not in indexed:
                raise ValueError(f"Unknown conflict compound ID: {cid}")
            scope = _target_scope(conflict) or _target_scope(reviews.get(cid, indexed[cid]))
        except ValueError as exc:
            errors.append({"code": "INVALID_EVIDENCE_IDENTITY", "message": str(exc)})
            continue
        if (cid, scope) not in by_scope:
            finding = {
                "kind": "ARBITER_LITERATURE_CONFLICT",
                "code": "MOLORIGIN_REVIEW_CONFLICT",
                "severity": "warning",
                "compound_id": cid,
                "target_accessions": list(scope),
                "message": "MolOrigin review flagged conflicting measurements.",
            }
            conflict_counterexamples.append(finding)
            by_scope[cid, scope] = finding
        by_scope[cid, scope].setdefault("reviewed_conflicts", []).append(conflict)
    if reviewed_conflicts:
        consensus_report.update(
            ok=not conflict_counterexamples,
            conflict_count=len(conflict_counterexamples),
            conflict_codes=sorted({ce["code"] for ce in conflict_counterexamples}),
        )
    for ce in conflict_counterexamples:
        warnings.append(f"literature_conflict:{ce['code'].lower()}:{ce['compound_id']}")

    # Deterministic sorting across all lists.
    receptors.sort(key=lambda r: (str(r.get("accession") or ""), str(r["pdb_id"]), str(r["path"])))
    compounds.sort(key=lambda c: (str(c["parent_id"]), str(c["smiles"])))
    unresolved_structures.sort(
        key=lambda u: (str(u.get("accession") or ""), str(u.get("pdb_id") or ""), str(u["status"]))
    )
    retired_structures.sort(
        key=lambda u: (str(u.get("accession") or ""), str(u.get("pdb_id") or ""), str(u["marker"]))
    )
    unresolved_compounds.sort(key=lambda u: (str(u["candidate_id"]), str(u["label"])))
    warnings = sorted(set(warnings))

    if not receptors and not compounds and not errors:
        errors.append(
            {
                "code": "EMPTY_MOLORIGIN_BUNDLE",
                "message": "Bundle contains zero validated receptors and zero resolved compounds.",
            }
        )

    elif not compounds and (library_tsv_out is not None or raw_compounds or reviewed_candidates):
        errors.append(
            {
                "code": "NO_RESOLVED_COMPOUNDS",
                "message": "No resolved compounds are available for the MolCat library.",
            }
        )

    strict_block = strict and (bool(unresolved_structures) or bool(unresolved_compounds))
    ok = not errors and not strict_block
    library_tsv_info: dict[str, Any] | None = None
    if ok and library_tsv_out is not None and compounds:
        tsv_path = Path(library_tsv_out).expanduser().resolve()
        tsv_path.parent.mkdir(parents=True, exist_ok=True)
        with tsv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["parent_id", "smiles", "inchikey", "sdf_path", "has_3d"],
                delimiter="\t",
            )
            writer.writeheader()
            for comp in compounds:
                writer.writerow(
                    {
                        "parent_id": comp["parent_id"],
                        "smiles": comp["smiles"],
                        "inchikey": comp["inchikey"] or "",
                        "sdf_path": comp["sdf_path"] or "",
                        "has_3d": "" if comp["has_3d"] is None else str(comp["has_3d"]).lower(),
                    }
                )
        tsv_hash, tsv_bytes = sha256_file(tsv_path)
        library_tsv_info = {"path": str(tsv_path), "sha256": tsv_hash, "bytes": tsv_bytes}

    ledger_commit: dict[str, Any] | None = None
    if ok and ledger_dir is not None:
        ledger_commit = _commit_origin_to_cat_to_ledger(
            ledger_dir,
            bundle_root=root,
            targets=targets_list,
            receptors=receptors,
            compounds=compounds,
            retired_structures=retired_structures,
            evidence_rows=evidence_rows,
            conflicts=conflict_counterexamples,
            library_tsv_info=library_tsv_info,
        )

    return {
        "schema": BRIDGE_SCHEMA,
        "ok": ok,
        "strict": strict,
        "bundle_dir": str(root),
        "targets": list(run_meta.get("targets") or []),
        "mode": run_meta.get("mode"),
        "manifest_integrity": manifest_integrity,
        "receptor_count": len(receptors),
        "compound_count": len(compounds),
        "unresolved_structure_count": len(unresolved_structures),
        "retired_structure_count": len(retired_structures),
        "unresolved_compound_count": len(unresolved_compounds),
        "receptors": receptors,
        "compounds": compounds,
        "unresolved_structures": unresolved_structures,
        "retired_structures": retired_structures,
        "unresolved_compounds": unresolved_compounds,
        "conflict_counterexamples": conflict_counterexamples,
        "literature_consensus": consensus_report,
        "library_tsv": library_tsv_info,
        "ledger_commit": ledger_commit,
        "warnings": warnings,
        "errors": errors,
        "created_utc": utc_iso(),
    }
