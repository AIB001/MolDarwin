"""MolCat -> MolOrigin bridge: package shortlisted SMILES/SDF into a source-sdf manifest with SHA-256."""

from __future__ import annotations

import csv
import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from md_harness.ledger.models import ARTIFACT_KINDS
from md_harness.ledger.store import WorkspaceLedger, resolve_ledger_dir

from .cat_to_prism import (
    DEFAULT_MIN_Z_SPREAD,
    _source_fields,
    attach_artifact_idempotent,
    conflicting_parent_ids,
    parse_molblock,
    register_candidate_idempotent,
    sha256_bytes,
    sha256_file,
    split_sdf_records,
    utc_iso,
)

BRIDGE_SCHEMA = "md-bridge-cat-to-origin/1"


def _record_hash(record: str, source: Mapping[str, str]) -> str:
    if source:
        record += "\t" + source["source_id"]
    return sha256_bytes(record.encode())


def _pick_column(header: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {col.strip().lower(): col for col in header}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _parse_delimited_shortlist(
    path: Path,
    delimiter: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        fieldnames = list(reader.fieldnames or [])
        smiles_col = _pick_column(
            fieldnames, ("molcat_parent_smiles", "parent_smiles", "canonical_smiles", "smiles", "smi")
        )
        id_col = _pick_column(
            fieldnames,
            ("molcat_parent_id", "parent_id", "candidate_id", "source_candidate_id", "molecule_id", "id", "name"),
        )
        ik_col = _pick_column(fieldnames, ("inchikey", "standard_inchi_key", "inchi_key"))
        if smiles_col is None:
            return [], [
                {
                    "record_index": 0,
                    "code": "MISSING_SMILES_COLUMN",
                    "detail": f"No SMILES column found in header {fieldnames!r}",
                }
            ]
        for idx, row in enumerate(reader):
            smiles = str(row.get(smiles_col) or "").strip()
            pid = (
                str(row.get(id_col) or "").strip()
                if id_col is not None
                else f"cand_{idx + 1:05d}"
            )
            if conflicting_parent_ids(row):
                rejected.append({"record_index": idx, "parent_id": pid, "code": "CONFLICTING_PARENT_ID"})
                continue
            if not pid:
                pid = f"cand_{idx + 1:05d}"
            if not smiles or any(ch in smiles for ch in ("\r", "\n", "\x00")):
                rejected.append(
                    {
                        "record_index": idx,
                        "parent_id": pid,
                        "code": "EMPTY_OR_INVALID_SMILES",
                        "detail": "Row has empty or invalid SMILES string.",
                    }
                )
                continue
            inchikey = str(row.get(ik_col) or "").strip() if ik_col is not None else ""
            source = _source_fields(row)
            candidates.append(
                {
                    "index": idx,
                    "parent_id": pid,
                    **source,
                    "smiles": smiles,
                    "inchikey": inchikey or None,
                    "has_3d": None,
                    "hydrogen_count": None,
                    "record_sha256": _record_hash(f"{pid}\t{smiles}\t{inchikey}", source),
                }
            )
    return candidates, rejected


def _parse_smi_shortlist(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for idx, raw_line in enumerate(path.read_text(encoding="utf-8-sig").splitlines()):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        # MolCat's .smi is a TSV, optionally with a header and original library ID.
        # Preserve whitespace inside source IDs, including on headerless exports.
        tabular = "\t" in raw_line
        parts = [part.strip() for part in raw_line.split("\t")] if tabular else stripped.split()
        if not candidates and [part.lower() for part in parts[:2]] == ["smiles", "parent_id"]:
            continue
        smiles = parts[0]
        pid = parts[1] if len(parts) >= 2 and parts[1] else f"cand_{idx + 1:05d}"
        source = {"source_id": parts[2]} if tabular and len(parts) >= 3 and parts[2] else {}
        if not smiles:
            rejected.append(
                {
                    "record_index": idx,
                    "parent_id": pid,
                    "code": "EMPTY_OR_INVALID_SMILES",
                    "detail": "Empty SMILES line.",
                }
            )
            continue
        candidates.append(
            {
                "index": idx,
                "parent_id": pid,
                **source,
                "smiles": smiles,
                "inchikey": None,
                "has_3d": None,
                "hydrogen_count": None,
                "record_sha256": _record_hash(f"{pid}\t{smiles}", source),
            }
        )
    return candidates, rejected


def _parse_json_shortlist(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    text = path.read_text(encoding="utf-8")
    rows: list[Mapping[str, Any]] = []
    if path.suffix.lower() == ".jsonl":
        for line in text.splitlines():
            s = line.strip()
            if s:
                obj = json.loads(s)
                if isinstance(obj, Mapping):
                    rows.append(obj)
    else:
        data = json.loads(text)
        if isinstance(data, list):
            rows = [item for item in data if isinstance(item, Mapping)]
        elif isinstance(data, Mapping):
            for key in ("candidates", "shortlist", "molecules", "rows", "records"):
                if isinstance(data.get(key), list):
                    rows = [item for item in data[key] if isinstance(item, Mapping)]
                    break

    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        pid = str(
            row.get("MOLCAT_PARENT_ID")
            or row.get("parent_id")
            or row.get("candidate_id")
            or row.get("id")
            or row.get("name")
            or f"cand_{idx + 1:05d}"
        ).strip()
        if conflicting_parent_ids(row):
            rejected.append({"record_index": idx, "parent_id": pid, "code": "CONFLICTING_PARENT_ID"})
            continue
        smiles = str(
            row.get("MOLCAT_PARENT_SMILES")
            or row.get("parent_smiles")
            or row.get("canonical_smiles")
            or row.get("smiles")
            or ""
        ).strip()
        inchikey = str(row.get("inchikey") or row.get("InChIKey") or "").strip() or None
        if not smiles:
            rejected.append(
                {
                    "record_index": idx,
                    "parent_id": pid,
                    "code": "EMPTY_OR_INVALID_SMILES",
                    "detail": "JSON shortlist entry missing SMILES.",
                }
            )
            continue
        source = _source_fields(row)
        candidates.append(
            {
                "index": idx,
                "parent_id": pid,
                **source,
                "smiles": smiles,
                "inchikey": inchikey,
                "has_3d": None,
                "hydrogen_count": None,
                "record_sha256": _record_hash(f"{pid}\t{smiles}\t{inchikey or ''}", source),
            }
        )
    return candidates, rejected


def _parse_sdf_shortlist(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks = split_sdf_records(text)
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for idx, block in enumerate(blocks):
        parsed = parse_molblock(block)
        pid = (
            parsed.properties.get("MOLCAT_PARENT_ID")
            or parsed.properties.get("parent_id")
            or parsed.properties.get("candidate_id")
            or parsed.name
            or f"cand_{idx + 1:05d}"
        )
        if parsed.parent_id_conflict or conflicting_parent_ids(parsed.properties):
            rejected.append({"record_index": idx, "parent_id": pid, "code": "CONFLICTING_PARENT_ID"})
            continue
        if parsed.parse_error is not None or parsed.atom_count <= 0:
            rejected.append(
                {
                    "record_index": idx,
                    "parent_id": pid,
                    **_source_fields(parsed.properties),
                    "code": "UNREADABLE_SDF",
                    "detail": parsed.parse_error or "Zero atoms in SDF record.",
                }
            )
            continue
        smiles = (
            parsed.properties.get("MOLCAT_PARENT_SMILES")
            or parsed.properties.get("parent_smiles")
            or parsed.properties.get("canonical_smiles")
            or parsed.properties.get("SMILES")
            or parsed.properties.get("smiles")
            or None
        )
        inchikey = (
            parsed.properties.get("InChIKey")
            or parsed.properties.get("inchikey")
            or None
        )
        candidates.append(
            {
                "index": idx,
                "parent_id": pid,
                **_source_fields(parsed.properties),
                "name": parsed.name or pid,
                "smiles": smiles,
                "inchikey": inchikey,
                "atom_count": parsed.atom_count,
                "heavy_atom_count": parsed.heavy_atom_count,
                "hydrogen_count": parsed.hydrogen_count,
                "has_3d": parsed.finite_coordinates and parsed.z_spread >= DEFAULT_MIN_Z_SPREAD,
                "record_sha256": parsed.molblock_sha256,
            }
        )
    return candidates, rejected


def build_cat_to_origin_manifest(
    shortlist_path: str | Path,
    *,
    package_dir: str | Path | None = None,
    output_dir_hint: str | Path | None = None,
    max_mcule_queries: int = 20,
    ledger_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Package a MolCat shortlist (SDF/SMILES/TSV/CSV/JSON) into a MolOrigin source-sdf manifest."""
    path = Path(shortlist_path).expanduser().resolve()
    if not path.is_file():
        return {
            "schema": BRIDGE_SCHEMA,
            "ok": False,
            "input_path": str(path),
            "input_format": None,
            "input_sha256": None,
            "record_count": 0,
            "candidates": [],
            "rejected": [],
            "ledger_commit": None,
            "warnings": [],
            "errors": [
                {
                    "code": "MISSING_SHORTLIST_FILE",
                    "message": f"Shortlist file does not exist: {path}",
                }
            ],
            "created_utc": utc_iso(),
        }

    file_hash, file_bytes = sha256_file(path)
    if file_bytes == 0:
        return {
            "schema": BRIDGE_SCHEMA,
            "ok": False,
            "input_path": str(path),
            "input_format": path.suffix.lower().lstrip(".") or "unknown",
            "input_sha256": file_hash,
            "input_bytes": 0,
            "record_count": 0,
            "candidates": [],
            "rejected": [],
            "ledger_commit": None,
            "warnings": [],
            "errors": [
                {
                    "code": "EMPTY_SHORTLIST",
                    "message": f"Shortlist file is empty: {path}",
                }
            ],
            "created_utc": utc_iso(),
        }

    suffix = path.suffix.lower()
    errors: list[dict[str, Any]] = []
    warnings: list[str] = []
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    input_format = suffix.lstrip(".") or "unknown"

    try:
        if suffix in {".sdf", ".mol"}:
            input_format = "sdf"
            candidates, rejected = _parse_sdf_shortlist(path)
        elif suffix in {".smi", ".smiles"}:
            input_format = "smi"
            candidates, rejected = _parse_smi_shortlist(path)
        elif suffix == ".tsv":
            input_format = "tsv"
            candidates, rejected = _parse_delimited_shortlist(path, "\t")
        elif suffix == ".csv":
            input_format = "csv"
            candidates, rejected = _parse_delimited_shortlist(path, ",")
        elif suffix in {".json", ".jsonl"}:
            input_format = suffix.lstrip(".")
            candidates, rejected = _parse_json_shortlist(path)
        else:
            errors.append(
                {
                    "code": "UNSUPPORTED_SHORTLIST_FORMAT",
                    "message": f"Unsupported shortlist file extension: {suffix!r}",
                }
            )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        errors.append(
            {
                "code": "SHORTLIST_PARSE_ERROR",
                "message": f"Failed to parse shortlist {path}: {exc}",
            }
        )

    if not candidates and not errors:
        errors.append(
            {
                "code": "EMPTY_SHORTLIST",
                "message": f"No valid shortlist molecules extracted from {path}",
            }
        )

    seen_ids: set[str] = set()
    dup_ids: set[str] = set()
    for cand in candidates:
        pid = str(cand["parent_id"])
        if pid in seen_ids:
            dup_ids.add(pid)
        seen_ids.add(pid)
    for pid in sorted(dup_ids):
        warnings.append(f"duplicate_parent_id:{pid}")

    packaged_sdf_path: str | None = None
    packaged_sdf_sha256: str | None = None
    packaged_smiles_path: str | None = None
    packaged_smiles_sha256: str | None = None
    needs_sdf_conversion = input_format != "sdf"

    ok = not errors and bool(candidates) and not rejected
    if package_dir is not None and ok:
        pkg_root = Path(package_dir).expanduser().resolve()
        pkg_root.mkdir(parents=True, exist_ok=True)
        if input_format == "sdf":
            dest_sdf = pkg_root / "shortlist.sdf"
            if dest_sdf.resolve() != path:
                shutil.copyfile(path, dest_sdf)
            packaged_sdf_path = str(dest_sdf)
            packaged_sdf_sha256, _ = sha256_file(dest_sdf)
        else:
            dest_tsv = pkg_root / "shortlist_smiles.tsv"
            with dest_tsv.open("w", encoding="utf-8", newline="") as handle:
                fields = ["parent_id", "smiles", "inchikey", "record_sha256"]
                if any(c.get("source_id") for c in candidates):
                    fields.append("source_id")
                writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
                writer.writeheader()
                for cand in candidates:
                    writer.writerow({key: cand.get(key) for key in fields})
            packaged_smiles_path = str(dest_tsv)
            packaged_smiles_sha256, _ = sha256_file(dest_tsv)
            warnings.append("smiles_only_requires_sdf_conversion_before_molorigin_source_sdf")
    elif input_format == "sdf" and ok:
        packaged_sdf_path = str(path)
        packaged_sdf_sha256 = file_hash

    out_hint = str(Path(output_dir_hint).expanduser().resolve()) if output_dir_hint else "<sourcing_out_dir>"
    molorigin_command = (
        [
            "molorigin",
            "source-sdf",
            packaged_sdf_path,
            "--output-dir",
            out_hint,
            "--max-mcule-queries",
            str(max_mcule_queries),
        ]
        if packaged_sdf_path is not None
        else None
    )

    ledger_commit: dict[str, Any] | None = None
    if ledger_dir is not None and ok:
        ledger = WorkspaceLedger(resolve_ledger_dir(ledger_dir=ledger_dir))
        ledger.init()
        shortlist_target = Path(
            packaged_sdf_path or packaged_smiles_path or str(path)
        ).resolve()
        target_sha, _ = sha256_file(shortlist_target)
        ledger_kind = (
            "sourcing_shortlist"
            if "sourcing_shortlist" in ARTIFACT_KINDS
            else ("sdf" if shortlist_target.suffix.lower() in {".sdf", ".mol"} else "other")
        )
        shortlist_art = attach_artifact_idempotent(
            ledger,
            shortlist_target,
            kind=ledger_kind,
            producer="molcat",
            artifact_id=f"art_sourcing_shortlist_{target_sha[:16]}",
        )
        candidates_registered = 0
        for cand in candidates:
            c_smiles = str(cand.get("smiles") or "").strip()
            if c_smiles:
                _, c_status = register_candidate_idempotent(
                    ledger,
                    parent_id=str(cand["parent_id"]),
                    smiles=c_smiles,
                    source="molcat",
                )
                if c_status == "added":
                    candidates_registered += 1
        event = ledger.append_event(
            "sourcing_handoff_packaged",
            {
                "artifact_id": shortlist_art.artifact_id,
                "kind": "sourcing_shortlist",
                "ledger_artifact_kind": shortlist_art.kind,
                "producer": "molcat",
                "path": shortlist_art.path,
                "sha256": shortlist_art.sha256,
                "record_count": len(candidates),
                "candidate_ids": [str(c["parent_id"]) for c in candidates],
                "needs_sdf_conversion": needs_sdf_conversion,
            },
        )
        ledger_commit = {
            "ledger_dir": str(ledger.root),
            "artifact_id": shortlist_art.artifact_id,
            "kind": "sourcing_shortlist",
            "ledger_artifact_kind": shortlist_art.kind,
            "sha256": shortlist_art.sha256,
            "candidates_added": candidates_registered,
            "event_id": event.event_id,
            "event_kind": event.kind,
        }

    manifest: dict[str, Any] = {
        "schema": BRIDGE_SCHEMA,
        "ok": ok,
        "input_path": str(path),
        "input_format": input_format,
        "input_sha256": file_hash,
        "input_bytes": file_bytes,
        "record_count": len(candidates),
        "rejected_count": len(rejected),
        "needs_sdf_conversion": needs_sdf_conversion,
        "packaged_sdf_path": packaged_sdf_path,
        "packaged_sdf_sha256": packaged_sdf_sha256,
        "packaged_smiles_path": packaged_smiles_path,
        "packaged_smiles_sha256": packaged_smiles_sha256,
        "molorigin_command": molorigin_command,
        "managed_command": (
            ["md-harness", "call", *molorigin_command]
            if molorigin_command and output_dir_hint else None
        ),
        "candidates": candidates,
        "rejected": rejected,
        "ledger_commit": ledger_commit,
        "warnings": warnings,
        "errors": errors,
        "created_utc": utc_iso(),
    }

    if package_dir is not None and ok:
        manifest_path = Path(package_dir).expanduser().resolve() / "source_sdf_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        manifest["manifest_path"] = str(manifest_path)

    return manifest
