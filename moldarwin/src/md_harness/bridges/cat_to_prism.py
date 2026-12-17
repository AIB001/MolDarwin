"""MolCat -> PRISM bridge: fail-closed 3D & explicit-H SDF/handoff preflight with SHA-256 provenance."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
from typing import Any

from md_harness.ledger.models import ARTIFACT_KINDS
from md_harness.ledger.store import WorkspaceLedger, resolve_ledger_dir
from md_harness.physics_feedback import ENGINE_KCAL_SCALES

BRIDGE_SCHEMA = "md-bridge-cat-to-prism/1"
DEFAULT_MIN_Z_SPREAD = 1e-4

_HYDROGEN_SYMBOLS = frozenset({"H", "D", "T"})
_SD_PROP_RE = re.compile(r"^>\s*<([^>]+)>")
_SMILES_PROP_KEYS = (
    "MOLCAT_PARENT_SMILES",
    "parent_smiles",
    "canonical_smiles",
    "rdkit_smiles",
    "SMILES",
    "smiles",
    "smi",
)
_NON_MEASUREMENT_PROP_KEYS = frozenset(
    {
        "parent_id",
        "molcat_parent_id",
        "molcat_parent_smiles",
        "molcat_source_id",
        "source_id",
        "source_candidate_id",
        "candidate_id",
        "ligand_id",
        "ligand",
        "id",
        "name",
        "smiles",
        "parent_smiles",
        "canonical_smiles",
        "rdkit_smiles",
        "source_smiles",
        "smi",
        "inchikey",
        "inchi",
        "standard_inchi_key",
        "inchi_key",
        "protonation_state_id",
        "receptor_id",
        "pose_cluster",
        "structure_id",
        "coordinate_source",
        "hydrogens",
        "status",
    }
)


# Vendor SDF fields include numeric IDs, flags, internal energies and labels.
# Only declared screening endpoints and the configured score are evidence.
_SCREENING_ENDPOINTS = frozenset({
    *ENGINE_KCAL_SCALES, "score", "docking_score", "affinity", "vina_score",
    "ensemble_kcal_mol", "gnina_cnn_score", "strain_kcal_mol", "pose_strain", "strain_energy_kcal_mol",
    "mw", "molecular_weight", "clogp", "logp", "tpsa", "qed", "rotatable_bonds",
    "hbd", "hba", "formal_charge", "sa_score", "binding_probability",
})


def _parent_smiles(props: Mapping[str, Any]) -> str:
    for key in _SMILES_PROP_KEYS:
        value = _lookup_prop_case_insensitive(props, key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def infer_ledger_artifact_kind(path: Path, *, fallback: str = "other") -> str:
    """Map a file path suffix onto a valid WorkspaceLedger ARTIFACT_KINDS token."""
    suffix = path.suffix.lower()
    if suffix == ".pdb":
        candidate = "pdb"
    elif suffix in {".sdf", ".mol", ".sd"}:
        candidate = "sdf"
    elif suffix in {".cif", ".mmcif"}:
        candidate = "cif"
    elif suffix == ".parquet":
        candidate = "parquet"
    else:
        candidate = fallback
    return candidate if candidate in ARTIFACT_KINDS else "other"


def attach_artifact_idempotent(
    ledger: WorkspaceLedger,
    path: Path,
    *,
    kind: str | None = None,
    producer: str,
    parent_id: str | None = None,
    artifact_id: str | None = None,
) -> Any:
    """Attach an existing file to WorkspaceLedger idempotently by (path, sha256, producer)."""
    resolved = path.expanduser().resolve()
    file_hash, _ = sha256_file(resolved)
    resolved_kind = kind if (kind in ARTIFACT_KINDS) else infer_ledger_artifact_kind(resolved)
    for existing in ledger.list_artifacts(producer=producer):
        if existing.sha256 == file_hash and Path(existing.path).resolve() == resolved:
            if parent_id is None or existing.parent_id == parent_id:
                return existing
    return ledger.attach_artifact(
        resolved,
        kind=resolved_kind,
        producer=producer,
        parent_id=parent_id,
        artifact_id=artifact_id,
    )


def register_candidate_idempotent(
    ledger: WorkspaceLedger,
    *,
    parent_id: str,
    smiles: str,
    source: str,
) -> tuple[Any | None, str]:
    """Register candidate SMILES in WorkspaceLedger, skipping if already present with same SMILES."""
    cleaned_smiles = smiles.strip()
    cleaned_id = parent_id.strip()
    if not cleaned_smiles or not cleaned_id:
        return None, "skipped_empty"
    existing = ledger.get_candidate(cleaned_id)
    if existing is not None:
        if existing.smiles == cleaned_smiles:
            return existing, "existing"
        return existing, "conflict"
    created = ledger.add_candidate(cleaned_smiles, source=source, parent_id=cleaned_id)
    return created, "added"


def _parse_numeric_value(raw: Any) -> float | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        numeric = float(raw)
        return numeric if math.isfinite(numeric) else None
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return None
        try:
            numeric = float(stripped)
        except ValueError:
            return None
        return numeric if math.isfinite(numeric) else None
    return None


def _parse_numeric_samples(raw: Any) -> list[float] | None:
    if isinstance(raw, (list, tuple)):
        vals = [v for v in (_parse_numeric_value(x) for x in raw) if v is not None]
        return vals if vals else None
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return None
        if stripped.startswith("["):
            try:
                loaded = json.loads(stripped)
            except json.JSONDecodeError:
                loaded = None
            if isinstance(loaded, list):
                vals = [v for v in (_parse_numeric_value(x) for x in loaded) if v is not None]
                return vals if vals else None
        tokens = [tok for tok in re.split(r"[\s,;]+", stripped) if tok]
        if len(tokens) >= 2:
            parsed: list[float] = []
            for tok in tokens:
                num = _parse_numeric_value(tok)
                if num is None:
                    return None
                parsed.append(num)
            return parsed
    return None


def _lookup_prop_case_insensitive(props: Mapping[str, Any], key: str) -> Any:
    if key in props:
        return props[key]
    target = key.strip().lower()
    for k, v in props.items():
        if str(k).strip().lower() == target:
            return v
    return None


def _source_fields(props: Mapping[str, Any]) -> dict[str, str]:
    """Keep the original library ID separate from the standardized parent ID."""
    for key in ("MOLCAT_SOURCE_ID", "source_id", "source_candidate_id"):
        value = _lookup_prop_case_insensitive(props, key)
        if isinstance(value, (str, int)) and not isinstance(value, bool) and str(value).strip():
            return {"source_id": str(value).strip()}
    return {}


def utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> tuple[str, int]:
    """Return ``(sha256_hex, size_bytes)`` for ``path``."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


@dataclass(frozen=True)
class ParsedMolRecord:
    """Pure-Python geometry and hydrogen inspection of one SDF/MOL block."""

    name: str
    format_version: str
    atom_count: int
    heavy_atom_count: int
    hydrogen_count: int
    z_min: float
    z_max: float
    z_spread: float
    x_spread: float
    y_spread: float
    finite_coordinates: bool
    properties: dict[str, str]
    molblock_sha256: str
    parse_error: str | None = None
    parent_id_conflict: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def split_sdf_records(text: str) -> list[str]:
    """Split an SDF text stream into raw per-molecule blocks (including single MOL files)."""
    if not text.strip():
        return []
    blocks: list[str] = []
    current: list[str] = []
    saw_delimiter = False
    for line in text.splitlines():
        if line.strip() == "$$$$":
            saw_delimiter = True
            block = "\n".join(current)
            if block.strip():
                blocks.append(block)
            current = []
        else:
            current.append(line)
    tail = "\n".join(current)
    if tail.strip():
        blocks.append(tail)
    elif not saw_delimiter:
        return []
    return blocks


def _extract_sd_properties(lines: Sequence[str]) -> tuple[dict[str, str], bool]:
    props: dict[str, str] = {}
    conflict = False
    idx = 0
    total = len(lines)
    while idx < total:
        match = _SD_PROP_RE.match(lines[idx])
        if not match:
            idx += 1
            continue
        key = match.group(1).strip()
        idx += 1
        values: list[str] = []
        while idx < total and lines[idx].strip() != "":
            values.append(lines[idx].strip())
            idx += 1
        value = "\n".join(values)
        if key.lower() in {"parent_id", "molcat_parent_id"} and key in props and props[key] != value:
            conflict = True
        props[key] = value
    return props, conflict


def _parse_v3000_atoms(lines: Sequence[str]) -> tuple[list[tuple[str, float, float, float]], str | None]:
    atoms: list[tuple[str, float, float, float]] = []
    in_atom_block = False
    found_block = False
    for line in lines:
        stripped = line.strip()
        if stripped == "M  V30 BEGIN ATOM":
            in_atom_block = True
            found_block = True
            continue
        if stripped == "M  V30 END ATOM":
            in_atom_block = False
            break
        if in_atom_block and stripped.startswith("M  V30"):
            tokens = stripped.split()
            # M V30 <index> <symbol> <x> <y> <z> <aamap> ...
            if len(tokens) < 7:
                return [], f"Malformed V3000 atom line: {stripped!r}"
            symbol = tokens[3]
            try:
                x, y, z = float(tokens[4]), float(tokens[5]), float(tokens[6])
            except ValueError as exc:
                return [], f"Invalid V3000 coordinates in {stripped!r}: {exc}"
            atoms.append((symbol, x, y, z))
    if not found_block:
        return [], "V3000 molblock missing 'M  V30 BEGIN ATOM'"
    return atoms, None


def _parse_v2000_atoms(lines: Sequence[str]) -> tuple[list[tuple[str, float, float, float]], str | None]:
    if len(lines) < 4:
        return [], "Molblock has fewer than 4 header/counts lines"
    counts_line = lines[3]
    atom_count: int | None = None
    try:
        atom_count = int(counts_line[0:3].strip())
    except ValueError:
        parts = counts_line.split()
        if parts:
            try:
                atom_count = int(parts[0])
            except ValueError:
                atom_count = None
    if atom_count is None or atom_count <= 0:
        return [], f"Invalid V2000 atom count in counts line: {counts_line!r}"
    if len(lines) < 4 + atom_count:
        return [], f"Molblock truncated: expected {atom_count} atom lines, found {len(lines) - 4}"

    atoms: list[tuple[str, float, float, float]] = []
    for offset, line in enumerate(lines[4 : 4 + atom_count], start=1):
        try:
            if len(line) >= 34:
                x = float(line[0:10].strip())
                y = float(line[10:20].strip())
                z = float(line[20:30].strip())
                symbol = line[31:34].strip()
                if not symbol:
                    tokens = line[30:].split()
                    symbol = tokens[0] if tokens else ""
            else:
                tokens = line.split()
                if len(tokens) < 4:
                    return [], f"Malformed V2000 atom line #{offset}: {line!r}"
                x, y, z = float(tokens[0]), float(tokens[1]), float(tokens[2])
                symbol = tokens[3]
        except ValueError as exc:
            return [], f"Invalid coordinates on V2000 atom line #{offset}: {exc}"
        if not symbol:
            return [], f"Missing element symbol on V2000 atom line #{offset}"
        atoms.append((symbol, x, y, z))
    return atoms, None


def parse_molblock(molblock: str) -> ParsedMolRecord:
    """Parse a V2000 or V3000 SDF/MOL block without external chemistry libraries."""
    normalized = molblock.replace("\r\n", "\n").replace("\r", "\n")
    digest = sha256_bytes(normalized.encode("utf-8"))
    lines = normalized.splitlines()
    name = lines[0].strip() if lines else ""
    props, conflict = _extract_sd_properties(lines)

    if len(lines) < 4:
        return ParsedMolRecord(
            name=name,
            format_version="UNKNOWN",
            atom_count=0,
            heavy_atom_count=0,
            hydrogen_count=0,
            z_min=0.0,
            z_max=0.0,
            z_spread=0.0,
            x_spread=0.0,
            y_spread=0.0,
            finite_coordinates=False,
            properties=props,
            parent_id_conflict=conflict,
            molblock_sha256=digest,
            parse_error="Molblock has fewer than 4 lines",
        )

    counts_line = lines[3]
    is_v3000 = "V3000" in counts_line or any(
        line.strip() == "M  V30 BEGIN ATOM" for line in lines
    )
    fmt = "V3000" if is_v3000 else "V2000"
    atoms, err = _parse_v3000_atoms(lines) if is_v3000 else _parse_v2000_atoms(lines)
    if err is not None or not atoms:
        return ParsedMolRecord(
            name=name,
            format_version=fmt,
            atom_count=0,
            heavy_atom_count=0,
            hydrogen_count=0,
            z_min=0.0,
            z_max=0.0,
            z_spread=0.0,
            x_spread=0.0,
            y_spread=0.0,
            finite_coordinates=False,
            properties=props,
            parent_id_conflict=conflict,
            molblock_sha256=digest,
            parse_error=err or "Molblock contains zero atoms",
        )

    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    h_count = 0
    heavy_count = 0
    finite = True
    for symbol, x, y, z in atoms:
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            finite = False
        else:
            xs.append(x)
            ys.append(y)
            zs.append(z)
        if symbol in _HYDROGEN_SYMBOLS:
            h_count += 1
        else:
            heavy_count += 1

    z_min = min(zs) if zs else 0.0
    z_max = max(zs) if zs else 0.0
    z_spread = (z_max - z_min) if zs else 0.0
    x_spread = (max(xs) - min(xs)) if xs else 0.0
    y_spread = (max(ys) - min(ys)) if ys else 0.0

    return ParsedMolRecord(
        name=name,
        format_version=fmt,
        atom_count=len(atoms),
        heavy_atom_count=heavy_count,
        hydrogen_count=h_count,
        z_min=round(z_min, 6),
        z_max=round(z_max, 6),
        z_spread=round(z_spread, 6),
        x_spread=round(x_spread, 6),
        y_spread=round(y_spread, 6),
        finite_coordinates=finite,
        properties=props,
        parent_id_conflict=conflict,
        molblock_sha256=digest,
        parse_error=None,
    )


def validate_pdb_file(path: Path) -> dict[str, Any]:
    """Validate that a PDB file exists, is non-empty, and carries ATOM/HETATM coordinates."""
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        return {
            "ok": False,
            "path": str(resolved),
            "code": "MISSING_RECEPTOR_PDB",
            "error": f"Receptor PDB file does not exist: {resolved}",
        }
    file_hash, size_bytes = sha256_file(resolved)
    if size_bytes == 0:
        return {
            "ok": False,
            "path": str(resolved),
            "sha256": file_hash,
            "bytes": 0,
            "code": "EMPTY_RECEPTOR_PDB",
            "error": f"Receptor PDB file is empty: {resolved}",
        }
    atom_count = 0
    hetatm_count = 0
    chains: set[str] = set()
    try:
        text = resolved.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {
            "ok": False,
            "path": str(resolved),
            "code": "UNREADABLE_RECEPTOR_PDB",
            "error": str(exc),
        }
    for line in text.splitlines():
        rec = line[:6].strip()
        if rec in {"ATOM", "HETATM"} and len(line) >= 54:
            try:
                x = float(line[30:38].strip())
                y = float(line[38:46].strip())
                z = float(line[46:54].strip())
            except ValueError:
                continue
            if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
                if rec == "ATOM":
                    atom_count += 1
                else:
                    hetatm_count += 1
                chain_id = line[21:22].strip()
                if chain_id:
                    chains.add(chain_id)
    if atom_count == 0:
        return {
            "ok": False,
            "path": str(resolved),
            "sha256": file_hash,
            "bytes": size_bytes,
            "code": "NO_PROTEIN_ATOMS",
            "error": f"Receptor PDB contains zero valid ATOM coordinate lines: {resolved}",
        }
    return {
        "ok": True,
        "path": str(resolved),
        "sha256": file_hash,
        "bytes": size_bytes,
        "atom_count": atom_count,
        "hetatm_count": hetatm_count,
        "chains": sorted(chains),
    }


def _merge_extra_properties(
    sd_props: Mapping[str, str],
    extra_row: Mapping[str, Any] | None,
) -> dict[str, Any]:
    merged: dict[str, Any] = dict(sd_props)
    if not isinstance(extra_row, Mapping):
        return merged
    for nested_key in ("properties", "metrics", "scores"):
        nested = extra_row.get(nested_key)
        if isinstance(nested, Mapping):
            for k, v in nested.items():
                if v is not None and str(k) not in merged:
                    merged[str(k)] = v
    skip_row_keys = {
        "molblock",
        "sdf_path",
        "properties",
        "metrics",
        "scores",
        "errors",
        "details",
    }
    for k, v in extra_row.items():
        if k in skip_row_keys or v is None:
            continue
        if isinstance(v, (str, int, float, list, tuple)) and not isinstance(v, bool):
            merged.setdefault(str(k), v)
    return merged


def conflicting_parent_ids(*records: Mapping[str, Any] | None) -> bool:
    """Compare explicit parent tags across envelopes. Titles and source IDs are independent."""
    values = {
        str(value).strip()
        for record in records if record
        for key, value in record.items()
        if str(key).strip().lower() in {"molcat_parent_id", "parent_id"}
        and value is not None and str(value).strip()
    }
    return len(values) > 1


def _evaluate_record(
    *,
    molblock: str | None,
    record_index: int,
    source_path: str,
    file_sha256: str,
    declared_parent_id: str | None = None,
    declared_coordinate_source: str | None = None,
    declared_hydrogens: str | None = None,
    declared_status: str | None = None,
    declared_protonation_state_id: str | None = None,
    declared_receptor_id: str | None = None,
    extra_properties: Mapping[str, Any] | None = None,
    min_z_spread: float = DEFAULT_MIN_Z_SPREAD,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    errors: list[dict[str, Any]] = []

    if declared_status in {"NO_GEOMETRY", "UNREADABLE"} or not molblock or not molblock.strip():
        code = "NO_GEOMETRY" if declared_status == "NO_GEOMETRY" else "UNREADABLE_MOLBLOCK"
        errors.append(
            {
                "code": code,
                "message": (
                    "Record carries no 3D molblock geometry; refusing to synthesize "
                    "coordinates from SMILES before PRISM parameterization."
                ),
                "details": {"declared_status": declared_status},
            }
        )
        return None, {
            "record_index": record_index,
            "name": declared_parent_id or f"record_{record_index}",
            "parent_id": declared_parent_id,
            **_source_fields(extra_properties or {}),
            "source_path": source_path,
            "file_sha256": file_sha256,
            "errors": errors,
        }

    parsed = parse_molblock(molblock)
    merged_props = _merge_extra_properties(parsed.properties, extra_properties)
    # Older batch writers named these fields after the unit instead of the engine.
    for old, key in (("gnina_vina_kcal_mol", "gnina_vina_score"), ("unidock_kcal_mol", "unidock_score")):
        value = _lookup_prop_case_insensitive(merged_props, old)
        if value is not None and _lookup_prop_case_insensitive(merged_props, key) is None:
            merged_props[key] = value
    parent_id = str(
        declared_parent_id
        or merged_props.get("MOLCAT_PARENT_ID")
        or merged_props.get("parent_id")
        or merged_props.get("candidate_id")
        or parsed.name
        or f"record_{record_index}"
    )
    parent_id = parent_id.strip()
    nested = (extra_properties or {}).get("properties")
    if not parent_id or parsed.parent_id_conflict or conflicting_parent_ids(
        parsed.properties, merged_props, extra_properties,
        nested if isinstance(nested, Mapping) else None, {"parent_id": declared_parent_id},
    ):
        errors.append({"code": "CONFLICTING_PARENT_ID", "message": "Conflicting or empty parent IDs."})
    name = parsed.name or parent_id

    if parsed.parse_error is not None:
        errors.append(
            {
                "code": "UNREADABLE_MOLBLOCK",
                "message": parsed.parse_error,
                "details": {"format_version": parsed.format_version},
            }
        )
    else:
        if not parsed.finite_coordinates:
            errors.append(
                {
                    "code": "NON_FINITE_COORDINATES",
                    "message": "Molblock contains NaN or Inf atomic coordinates.",
                    "details": {"atom_count": parsed.atom_count},
                }
            )
        if parsed.heavy_atom_count <= 0:
            errors.append(
                {
                    "code": "NO_HEAVY_ATOMS",
                    "message": "Molblock contains zero heavy atoms.",
                    "details": {"atom_count": parsed.atom_count},
                }
            )
        if parsed.z_spread < min_z_spread:
            errors.append(
                {
                    "code": "FLAT_2D_SDF",
                    "message": (
                        f"Flat 2D coordinates rejected before PRISM force-field build: "
                        f"z_spread={parsed.z_spread:.6g} < {min_z_spread:g}."
                    ),
                    "details": {
                        "z_min": parsed.z_min,
                        "z_max": parsed.z_max,
                        "z_spread": parsed.z_spread,
                        "min_z_spread": min_z_spread,
                        "atom_count": parsed.atom_count,
                    },
                }
            )
        if parsed.hydrogen_count == 0:
            errors.append(
                {
                    "code": "NO_EXPLICIT_HYDROGENS",
                    "message": (
                        "Zero explicit hydrogens found in SDF; PRISM force-field build "
                        "would silently generate a hydrogen-free topology."
                    ),
                    "details": {
                        "heavy_atom_count": parsed.heavy_atom_count,
                        "hydrogen_count": parsed.hydrogen_count,
                    },
                }
            )

    if declared_coordinate_source == "TWO_D_DEPICTION" and not any(
        e["code"] == "FLAT_2D_SDF" for e in errors
    ):
        errors.append(
            {
                "code": "FLAT_2D_SDF",
                "message": "Handoff declares coordinate_source=TWO_D_DEPICTION.",
                "details": {"coordinate_source": declared_coordinate_source},
            }
        )
    if declared_coordinate_source == "NONE" and not any(
        e["code"] == "NO_GEOMETRY" for e in errors
    ):
        errors.append(
            {
                "code": "NO_GEOMETRY",
                "message": "Handoff declares coordinate_source=NONE.",
                "details": {"coordinate_source": declared_coordinate_source},
            }
        )
    if declared_hydrogens == "IMPLICIT" and not any(
        e["code"] == "NO_EXPLICIT_HYDROGENS" for e in errors
    ):
        errors.append(
            {
                "code": "NO_EXPLICIT_HYDROGENS",
                "message": "Handoff declares hydrogens=IMPLICIT.",
                "details": {"hydrogens": declared_hydrogens},
            }
        )

    if errors:
        return None, {
            "record_index": record_index,
            "name": name,
            "parent_id": parent_id,
            **_source_fields(merged_props),
            "source_path": source_path,
            "file_sha256": file_sha256,
            "molblock_sha256": parsed.molblock_sha256,
            "heavy_atom_count": parsed.heavy_atom_count,
            "hydrogen_count": parsed.hydrogen_count,
            "z_spread": parsed.z_spread,
            "errors": errors,
        }

    prot_raw = declared_protonation_state_id or merged_props.get("protonation_state_id")
    rec_raw = declared_receptor_id or merged_props.get("receptor_id")
    return (
        {
            "record_index": record_index,
            "name": name,
            "parent_id": parent_id,
            **_source_fields(merged_props),
            "source_path": source_path,
            "file_sha256": file_sha256,
            "molblock_sha256": parsed.molblock_sha256,
            "format_version": parsed.format_version,
            "atom_count": parsed.atom_count,
            "heavy_atom_count": parsed.heavy_atom_count,
            "hydrogen_count": parsed.hydrogen_count,
            "z_min": parsed.z_min,
            "z_max": parsed.z_max,
            "z_spread": parsed.z_spread,
            "coordinate_source": declared_coordinate_source or "SDF_3D",
            "protonation_state_id": str(prot_raw) if prot_raw else "UNSPECIFIED_EXPLICIT_H",
            "receptor_id": str(rec_raw) if rec_raw else None,
            "properties": merged_props,
        },
        None,
    )


def _load_handoff_json_rows(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        rows: list[dict[str, Any]] = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if isinstance(item, dict):
                rows.append(item)
        return rows
    data = json.loads(text)
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    if isinstance(data, dict):
        for key in ("records", "rows", "ligands", "candidates"):
            if isinstance(data.get(key), list):
                return [row for row in data[key] if isinstance(row, dict)]
        if "molblock" in data or "parent_id" in data:
            return [data]
    raise ValueError(f"Unsupported JSON handoff structure in {path}")


def stage_handoff_ligands(
    handoff: Path, accepted: Sequence[Mapping[str, Any]], destination: Path,
    roles: Mapping[str, str | None],
) -> dict[str, tuple[str, Path]]:
    """Select validated structures by parent ID, never by docking rank or file order."""
    source = handoff.expanduser().resolve()
    records = [row for row in accepted if row["source_path"] == str(source)]
    if not records:
        raise ValueError("No validated handoff records")
    if len(roles) > 1 and (not all(roles.values()) or len(set(roles.values())) != len(roles)):
        raise ValueError("Handoff FEP requires distinct --from-id and --to-id")
    if source.suffix.lower() in {".json", ".jsonl"}:
        rows = _load_handoff_json_rows(source)
    else:
        rows = [{"molblock": block} for block in split_sdf_records(source.read_text(encoding="utf-8"))]
    selected = {}
    for role, requested in roles.items():
        matches = [row for row in records if requested is None or row["parent_id"] == requested]
        if len(matches) != 1:
            raise ValueError(f"Select exactly one handoff record for {role}, found {len(matches)}")
        verified = matches[0]
        row = rows[verified["record_index"]]
        block = row.get("molblock")
        if not block and row.get("sdf_path"):
            block = (source.parent / row["sdf_path"]).read_text(encoding="utf-8", errors="replace")
        if not block or parse_molblock(block).molblock_sha256 != verified["molblock_sha256"]:
            raise ValueError("Handoff coordinates changed after preflight")
        parts = split_sdf_records(block)
        if len(parts) != 1:
            raise ValueError("Each selected parent needs a single structure")
        parent = verified["parent_id"]
        if any(c in parent for c in "\r\n") or "$$$$" in parent:
            raise ValueError("Invalid parent ID for SDF output")
        text = parts[0].rstrip("\r\n") + "\n"
        if "MOLCAT_PARENT_ID" not in parse_molblock(text).properties:
            text += f"\n>  <MOLCAT_PARENT_ID>\n{parent}\n\n"
        text += "$$$$\n"
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / (sha256_bytes(text.encode("utf-8")) + ".sdf")
        if path.is_symlink():
            raise ValueError("Refusing to follow a staged ligand symlink")
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(text)
        except FileExistsError:
            if path.read_text(encoding="utf-8") != text:
                raise ValueError("Staged handoff file differs from its digest") from None
        selected[role] = (parent, path)
    return selected


def _extract_candidate_for_router(
    rec: Mapping[str, Any],
    *,
    score_key: str,
    uncertainty_key: str,
    samples_key: str,
) -> dict[str, Any]:
    props = rec.get("properties")
    prop_map = props if isinstance(props, Mapping) else {}
    raw_score = _lookup_prop_case_insensitive(prop_map, score_key)
    raw_err = _lookup_prop_case_insensitive(prop_map, uncertainty_key)
    raw_samples = _lookup_prop_case_insensitive(prop_map, samples_key)
    if raw_samples is None and samples_key != "samples":
        raw_samples = _lookup_prop_case_insensitive(prop_map, "samples")

    score_num = _parse_numeric_value(raw_score)
    err_num = _parse_numeric_value(raw_err)
    samples_list = _parse_numeric_samples(raw_samples)

    entry: dict[str, Any] = {
        "candidate_id": str(rec["parent_id"]),
        "parent_id": str(rec["parent_id"]),
    }
    for key in ENGINE_KCAL_SCALES:
        engine_value = _parse_numeric_value(_lookup_prop_case_insensitive(prop_map, key))
        if engine_value is not None:
            entry[key] = engine_value
    if score_num is not None:
        entry[score_key] = score_num
    if err_num is not None:
        entry[uncertainty_key] = err_num
    if samples_list is not None:
        entry[samples_key] = samples_list
        entry["samples"] = samples_list
    return entry


def _commit_cat_to_prism_to_ledger(
    ledger_dir: str | Path,
    *,
    file_provenance: Sequence[Mapping[str, Any]],
    receptor_info: Mapping[str, Any] | None,
    accepted: Sequence[Mapping[str, Any]],
    score_key: str,
    uncertainty_key: str,
    samples_key: str,
) -> dict[str, Any]:
    ledger = WorkspaceLedger(resolve_ledger_dir(ledger_dir=ledger_dir))
    ledger.init()

    with ledger.batch_write():
        return _commit_cat_to_prism_to_ledger_batched(
            ledger,
            file_provenance=file_provenance,
            receptor_info=receptor_info,
            accepted=accepted,
            score_key=score_key,
            uncertainty_key=uncertainty_key,
            samples_key=samples_key,
        )


def _commit_cat_to_prism_to_ledger_batched(
    ledger: WorkspaceLedger,
    *,
    file_provenance: Sequence[Mapping[str, Any]],
    receptor_info: Mapping[str, Any] | None,
    accepted: Sequence[Mapping[str, Any]],
    score_key: str,
    uncertainty_key: str,
    samples_key: str,
) -> dict[str, Any]:

    # Validate the entire batch under the ledger lock before appending anything.
    parents: dict[str, str] = {}
    conflicts: set[str] = set()
    missing: set[str] = set()
    for rec in accepted:
        pid = str(rec["parent_id"])
        smiles = _parent_smiles(rec.get("properties") or {})
        previous = ledger.get_candidate(pid)
        known = previous.smiles if previous else parents.get(pid)
        if known and smiles and smiles != known:
            conflicts.add(pid)
        if smiles or known:
            parents[pid] = smiles or known
        else:
            missing.add(pid)
    missing.difference_update(parents)
    if conflicts or missing:
        return {
            "ledger_dir": str(ledger.root), "candidates_added": 0, "candidates_existing": 0,
            "candidate_conflicts": sorted(conflicts), "missing_candidate_ids": sorted(missing),
            "artifacts_attached": 0, "artifact_ids": [], "predicted_measurements_recorded": 0,
            "measurement_ids": [], "pose_hypotheses_created": 0, "hypothesis_ids": [],
            "existing_hypothesis_ids": [],
        }

    attached_artifacts: list[Any] = []
    art_id_by_path: dict[str, str] = {}
    if isinstance(receptor_info, Mapping) and receptor_info.get("ok") and receptor_info.get("path"):
        rec_path = Path(str(receptor_info["path"]))
        if rec_path.is_file():
            rec_art = attach_artifact_idempotent(
                ledger, rec_path, kind="pdb", producer="molcat"
            )
            attached_artifacts.append(rec_art)
            art_id_by_path[str(rec_path.resolve())] = rec_art.artifact_id

    for fp in file_provenance:
        fpath = Path(str(fp["path"]))
        if fpath.is_file() and int(fp.get("bytes", 0)) > 0:
            art = attach_artifact_idempotent(ledger, fpath, producer="molcat")
            attached_artifacts.append(art)
            art_id_by_path[str(fpath.resolve())] = art.artifact_id

    candidates_added = 0
    candidates_existing = 0
    recorded_measurement_ids: list[str] = []
    created_hypothesis_ids: list[str] = []
    existing_hypothesis_ids: list[str] = []

    err_keys_lower = {
        uncertainty_key.strip().lower(),
        samples_key.strip().lower(),
        "uncertainty",
        "err",
        "std",
        "sem",
        "samples",
        "score_samples",
    }

    previous_scores = {
        (r.parent_id, r.endpoint, r.metadata.get("artifact_sha256"), r.metadata.get("molblock_sha256"))
        for r in ledger.list_measurements() if r.source.startswith("molcat:")
    }
    for rec in accepted:
        parent_id = str(rec["parent_id"])
        props = rec.get("properties")
        prop_map = props if isinstance(props, Mapping) else {}

        _, status = register_candidate_idempotent(
            ledger, parent_id=parent_id, smiles=parents[parent_id], source="molcat"
        )
        if status not in {"added", "existing"}:
            raise ValueError(f"Unexpected registration status for {parent_id}: {status}")
        candidates_added += status == "added"
        candidates_existing += status == "existing"

        premise_scope: dict[str, Any] = {
            "protonation_state_id": str(rec.get("protonation_state_id") or "UNSPECIFIED_EXPLICIT_H"),
            "receptor_id": str(rec.get("receptor_id") or "default"),
        }
        pose_cluster = _lookup_prop_case_insensitive(prop_map, "pose_cluster")
        if isinstance(pose_cluster, str) and pose_cluster.strip():
            premise_scope["pose_cluster"] = pose_cluster.strip()

        global_err = _parse_numeric_value(
            _lookup_prop_case_insensitive(prop_map, uncertainty_key)
        )
        source_sha = str(rec.get("file_sha256") or "")
        source_tag = f"molcat:{source_sha[:12]}" if source_sha else "molcat"
        source_art_id = art_id_by_path.get(str(Path(str(rec["source_path"])).resolve()))

        rec_meas_ids: list[str] = []
        for raw_k in sorted(prop_map):
            key_str = str(raw_k).strip()
            key_lower = key_str.lower()
            if (
                not key_str
                or key_lower in _NON_MEASUREMENT_PROP_KEYS
                or (key_lower not in _SCREENING_ENDPOINTS and key_lower != score_key.strip().lower())
                or key_lower in err_keys_lower
                or key_lower.endswith(("_err", "_std", "_sem", "_uncertainty", "_samples"))
            ):
                continue
            num_val = _parse_numeric_value(prop_map[raw_k])
            if num_val is None:
                continue

            specific_err: float | None = None
            for suffix_tok in ("_uncertainty", "_err", "_std", "_sem"):
                cand_err = _parse_numeric_value(
                    _lookup_prop_case_insensitive(prop_map, f"{key_str}{suffix_tok}")
                )
                if cand_err is not None:
                    specific_err = cand_err
                    break
            if specific_err is None and key_lower in {"score", "docking_score", "affinity"}:
                specific_err = global_err

            meta: dict[str, Any] = {
                "source_path": str(rec["source_path"]),
                **_source_fields(rec),
                "artifact_sha256": source_sha,
                "molblock_sha256": str(rec.get("molblock_sha256") or ""),
            }
            if specific_err is not None:
                meta["uncertainty"] = specific_err

            if key_lower == "gnina_cnn_affinity":
                meta["unit"] = "pK"
            elif key_lower in ENGINE_KCAL_SCALES or key_lower.endswith("_kcal_mol"):
                meta["unit"] = "kcal/mol"
            identity = (parent_id, key_str, source_sha, meta["molblock_sha256"])
            if identity in previous_scores:
                continue
            previous_scores.add(identity)
            meas_rec = ledger.record_measurement(
                parent_id=parent_id,
                endpoint=key_str,
                value=num_val,
                evidence_class="predicted_model",
                source=source_tag,
                metadata=meta,
                premise_scope=premise_scope,
            )
            rec_meas_ids.append(meas_rec.record_id)
            recorded_measurement_ids.append(meas_rec.record_id)

        hyp_id = f"hyp_pose_{parent_id}"
        existing_hyp = ledger.get_hypothesis(hyp_id)
        if existing_hyp is None:
            used_ids = [source_art_id] if source_art_id else []
            ledger.add_hypothesis(
                claim=(
                    f"3D explicit-H binding pose for {parent_id} "
                    f"(protonation_state_id={premise_scope['protonation_state_id']}, "
                    f"receptor_id={premise_scope['receptor_id']}) is physically stable."
                ),
                hypothesis_id=hyp_id,
                status="active",
                relied_on_ids=rec_meas_ids,
                used_ids=used_ids,
                notes="Auto-registered by cat-to-prism bridge preflight.",
            )
            created_hypothesis_ids.append(hyp_id)
        else:
            existing_hypothesis_ids.append(hyp_id)

    return {
        "ledger_dir": str(ledger.root),
        "artifacts_attached": len(attached_artifacts),
        "artifact_ids": [a.artifact_id for a in attached_artifacts],
        "candidates_added": candidates_added,
        "candidates_existing": candidates_existing,
        "candidate_conflicts": [],
        "missing_candidate_ids": [],
        "predicted_measurements_recorded": len(recorded_measurement_ids),
        "measurement_ids": recorded_measurement_ids,
        "pose_hypotheses_created": len(created_hypothesis_ids),
        "hypothesis_ids": created_hypothesis_ids,
        "existing_hypothesis_ids": existing_hypothesis_ids,
    }


def _resolve_router_calibration(
    router_calibration: Mapping[str, Any] | str | Path | None,
    *,
    ledger_dir: str | Path | None = None,
    auto_discover: bool = False,
) -> dict[str, Any] | None:
    """Load or auto-discover an L2 conformal router_calibration.json mapping."""
    source_label = "in_memory"
    raw_cal: Any = router_calibration
    if raw_cal is None and auto_discover and ledger_dir is not None:
        raw_ld = Path(ledger_dir).expanduser().resolve()
        res_ld = resolve_ledger_dir(ledger_dir=ledger_dir)
        for cand_path in (raw_ld / "router_calibration.json", res_ld / "router_calibration.json"):
            if cand_path.is_file():
                raw_cal = cand_path
                break

    if raw_cal is None:
        return None

    if isinstance(raw_cal, (str, Path)):
        cal_path = Path(raw_cal).expanduser().resolve()
        if not cal_path.is_file():
            raise ValueError(f"Router calibration file does not exist: {cal_path}")
        try:
            raw_cal = json.loads(cal_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid router calibration JSON {cal_path}: {exc}") from exc
        source_label = str(cal_path)

    if not isinstance(raw_cal, Mapping):
        raise ValueError("router_calibration must be a JSON object/mapping")

    if raw_cal.get("calibrated") is False or raw_cal.get("ok") is False:
        return None

    inflation_raw = _parse_numeric_value(raw_cal.get("uncertainty_inflation_factor"))
    sigma_raw = _parse_numeric_value(raw_cal.get("empirical_sigma_floor"))
    cal_pass = _parse_numeric_value(
        raw_cal.get("pass_threshold", raw_cal.get("threshold"))
    )
    cal_fail = _parse_numeric_value(raw_cal.get("fail_threshold"))
    cal_hib = (
        bool(raw_cal["higher_is_better"])
        if isinstance(raw_cal.get("higher_is_better"), bool)
        else None
    )

    weights = raw_cal.get("engine_weights", {})
    if not isinstance(weights, Mapping) or any(
        key not in ENGINE_KCAL_SCALES or _parse_numeric_value(value) is None or float(value) < 0
        for key, value in weights.items()
    ):
        raise ValueError("Expected finite nonnegative weights for recognized docking engines")
    return {
        "source": source_label,
        "engine_weights": dict(weights),
        "uncertainty_inflation_factor": max(1.0, inflation_raw if inflation_raw is not None else 1.0),
        "empirical_sigma_floor": max(0.0, sigma_raw if sigma_raw is not None else 0.0),
        "pass_threshold": cal_pass,
        "fail_threshold": cal_fail,
        "higher_is_better": cal_hib,
        "spearman_rho": _parse_numeric_value(raw_cal.get("spearman_rho")),
        "low_correlation_widening_applied": bool(
            raw_cal.get("low_correlation_widening_applied", False)
        ),
    }


def validate_cat_to_prism(
    inputs: Sequence[str | Path],
    *,
    receptor_pdb: str | Path | None = None,
    min_z_spread: float = DEFAULT_MIN_Z_SPREAD,
    allow_partial: bool = False,
    ledger_dir: str | Path | None = None,
    route_uncertainty: bool = False,
    score_key: str = "score",
    uncertainty_key: str = "uncertainty",
    samples_key: str = "score_samples",
    pass_threshold: float | None = None,
    fail_threshold: float | None = None,
    alpha: float = 0.10,
    higher_is_better: bool = True,
    router_calibration: Mapping[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """Validate MolCat SDF or ``md_system_input/v1`` JSON handoff inputs for PRISM.

    Rejects flat 2D SDFs (``z_spread < 1e-4``) and zero-explicit-H SDFs with
    structured fail-closed errors and SHA-256 provenance. Optionally routes
    accepted records across 3 uncertainty zones and commits artifacts,
    ``predicted_model`` measurements, and ``hyp_pose_<parent_id>`` binding
    hypotheses directly into ``WorkspaceLedger``.
    """
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    file_provenance: list[dict[str, Any]] = []
    top_errors: list[dict[str, Any]] = []

    if not inputs:
        top_errors.append(
            {
                "code": "NO_INPUTS",
                "message": "At least one SDF or md_system_input JSON file is required.",
            }
        )

    receptor_info: dict[str, Any] | None = None
    if receptor_pdb is not None:
        receptor_info = validate_pdb_file(Path(receptor_pdb))
        if not receptor_info.get("ok"):
            top_errors.append(
                {
                    "code": receptor_info.get("code", "INVALID_RECEPTOR"),
                    "message": receptor_info.get("error", "Receptor PDB validation failed"),
                    "path": receptor_info.get("path"),
                }
            )

    for raw_input in inputs:
        path = Path(raw_input).expanduser().resolve()
        if not path.is_file():
            top_errors.append(
                {
                    "code": "MISSING_INPUT_FILE",
                    "message": f"Input file does not exist: {path}",
                    "path": str(path),
                }
            )
            continue

        file_hash, size_bytes = sha256_file(path)
        file_provenance.append(
            {
                "path": str(path),
                "sha256": file_hash,
                "bytes": size_bytes,
                "suffix": path.suffix.lower(),
            }
        )
        if size_bytes == 0:
            rejected.append(
                {
                    "record_index": 0,
                    "name": path.stem,
                    "parent_id": path.stem,
                    "source_path": str(path),
                    "file_sha256": file_hash,
                    "errors": [
                        {
                            "code": "EMPTY_SDF",
                            "message": f"Input file is empty: {path}",
                            "details": {"bytes": 0},
                        }
                    ],
                }
            )
            continue

        suffix = path.suffix.lower()
        if suffix in {".json", ".jsonl"}:
            try:
                rows = _load_handoff_json_rows(path)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                top_errors.append(
                    {
                        "code": "INVALID_HANDOFF_JSON",
                        "message": f"Failed to parse handoff JSON {path}: {exc}",
                        "path": str(path),
                    }
                )
                continue
            if not rows:
                rejected.append(
                    {
                        "record_index": 0,
                        "name": path.stem,
                        "parent_id": path.stem,
                        "source_path": str(path),
                        "file_sha256": file_hash,
                        "errors": [
                            {
                                "code": "EMPTY_HANDOFF",
                                "message": f"Handoff JSON contains zero records: {path}",
                                "details": {},
                            }
                        ],
                    }
                )
                continue
            for idx, row in enumerate(rows):
                molblock = row.get("molblock")
                if not molblock and row.get("sdf_path"):
                    ref_sdf = Path(str(row["sdf_path"]))
                    if not ref_sdf.is_absolute():
                        ref_sdf = (path.parent / ref_sdf).resolve()
                    if ref_sdf.is_file():
                        molblock = ref_sdf.read_text(encoding="utf-8", errors="replace")
                acc, rej = _evaluate_record(
                    molblock=str(molblock) if isinstance(molblock, str) else None,
                    record_index=idx,
                    source_path=str(path),
                    file_sha256=file_hash,
                    declared_parent_id=(
                        str(row["parent_id"]) if row.get("parent_id") is not None else None
                    ),
                    declared_coordinate_source=(
                        str(row["coordinate_source"])
                        if row.get("coordinate_source") is not None
                        else None
                    ),
                    declared_hydrogens=(
                        str(row["hydrogens"]) if row.get("hydrogens") is not None else None
                    ),
                    declared_status=str(row["status"]) if row.get("status") is not None else None,
                    declared_protonation_state_id=(
                        str(row["protonation_state_id"])
                        if row.get("protonation_state_id") is not None
                        else None
                    ),
                    declared_receptor_id=(
                        str(row["receptor_id"]) if row.get("receptor_id") is not None else None
                    ),
                    extra_properties=row,
                    min_z_spread=min_z_spread,
                )
                if acc is not None:
                    accepted.append(acc)
                if rej is not None:
                    rejected.append(rej)
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
            blocks = split_sdf_records(text)
            if not blocks:
                rejected.append(
                    {
                        "record_index": 0,
                        "name": path.stem,
                        "parent_id": path.stem,
                        "source_path": str(path),
                        "file_sha256": file_hash,
                        "errors": [
                            {
                                "code": "EMPTY_SDF",
                                "message": f"No SDF molecule records found in {path}",
                                "details": {},
                            }
                        ],
                    }
                )
                continue
            for idx, block in enumerate(blocks):
                acc, rej = _evaluate_record(
                    molblock=block,
                    record_index=idx,
                    source_path=str(path),
                    file_sha256=file_hash,
                    min_z_spread=min_z_spread,
                )
                if acc is not None:
                    accepted.append(acc)
                if rej is not None:
                    rejected.append(rej)

    uncertainty_routing: dict[str, Any] | None = None
    prism_escalation_ids: list[str] = []
    should_route = bool(
        route_uncertainty
        or pass_threshold is not None
        or fail_threshold is not None
        or router_calibration is not None
    )
    if should_route:
        try:
            cal_obj = _resolve_router_calibration(
                router_calibration,
                ledger_dir=ledger_dir,
                auto_discover=bool(route_uncertainty and router_calibration is None),
            )
            effective_hib = bool(higher_is_better)
            if cal_obj is not None:
                if (
                    pass_threshold is None
                    and fail_threshold is None
                    and cal_obj["pass_threshold"] is not None
                ):
                    resolved_pass = float(cal_obj["pass_threshold"])
                    resolved_fail = (
                        float(cal_obj["fail_threshold"])
                        if cal_obj["fail_threshold"] is not None
                        else resolved_pass
                    )
                    if cal_obj["higher_is_better"] is not None and (
                        (effective_hib and resolved_pass < resolved_fail)
                        or (not effective_hib and resolved_pass > resolved_fail)
                    ):
                        effective_hib = bool(cal_obj["higher_is_better"])
                elif pass_threshold is None and cal_obj["pass_threshold"] is not None:
                    resolved_pass = float(cal_obj["pass_threshold"])
                    resolved_fail = (
                        float(fail_threshold)
                        if fail_threshold is not None
                        else resolved_pass
                    )
                elif fail_threshold is None and cal_obj["fail_threshold"] is not None:
                    resolved_pass = (
                        float(pass_threshold) if pass_threshold is not None else 0.0
                    )
                    resolved_fail = float(cal_obj["fail_threshold"])
                else:
                    resolved_pass = (
                        float(pass_threshold)
                        if pass_threshold is not None
                        else (float(fail_threshold) if fail_threshold is not None else 0.0)
                    )
                    resolved_fail = (
                        float(fail_threshold) if fail_threshold is not None else resolved_pass
                    )
            else:
                resolved_pass = (
                    float(pass_threshold)
                    if pass_threshold is not None
                    else (float(fail_threshold) if fail_threshold is not None else 0.0)
                )
                resolved_fail = (
                    float(fail_threshold) if fail_threshold is not None else resolved_pass
                )

            router_inputs = [
                _extract_candidate_for_router(
                    rec,
                    score_key=score_key,
                    uncertainty_key=uncertainty_key,
                    samples_key=samples_key,
                )
                for rec in accepted
            ]
            routed = route_candidates_by_uncertainty(
                router_inputs,
                score_key=score_key,
                err_key=uncertainty_key,
                threshold=resolved_pass,
                fail_threshold=resolved_fail,
                samples_key=samples_key,
                alpha=alpha,
                higher_is_better=effective_hib,
                router_calibration=cal_obj,
            )
            prism_escalation_ids = [
                str(item["candidate_id"]) for item in routed["escalate_high_fidelity"]
            ]
            uncertainty_routing = {
                **routed,
                "calibration_applied": bool(cal_obj is not None),
                "pass_threshold": resolved_pass,
                "fail_threshold": resolved_fail,
                "prism_escalation_ids": prism_escalation_ids,
                "accept_high_conf_ids": [
                    str(item["candidate_id"]) for item in routed["accept_high_conf"]
                ],
                "reject_cheap_ids": [
                    str(item["candidate_id"]) for item in routed["reject_cheap"]
                ],
            }
            if cal_obj is not None:
                uncertainty_routing["calibration_source"] = cal_obj["source"]
        except ValueError as exc:
            top_errors.append(
                {
                    "code": "INVALID_UNCERTAINTY_ROUTING_PARAMS",
                    "message": str(exc),
                }
            )

    error_code_counts: dict[str, int] = {}
    for item in rejected:
        for err in item.get("errors", []):
            code = str(err["code"])
            error_code_counts[code] = error_code_counts.get(code, 0) + 1
    for err in top_errors:
        code = str(err["code"])
        error_code_counts[code] = error_code_counts.get(code, 0) + 1

    ok = (
        len(top_errors) == 0
        and len(accepted) > 0
        and (allow_partial or len(rejected) == 0)
    )

    ledger_commit: dict[str, Any] | None = None
    if ledger_dir is not None and ok:
        ledger_commit = _commit_cat_to_prism_to_ledger(
            ledger_dir,
            file_provenance=file_provenance,
            receptor_info=receptor_info,
            accepted=accepted,
            score_key=score_key,
            uncertainty_key=uncertainty_key,
            samples_key=samples_key,
        )

        for key, code in (("candidate_conflicts", "CANDIDATE_ID_CONFLICT"), ("missing_candidate_ids", "MISSING_PARENT_SMILES")):
            if ledger_commit[key]:
                ok = False
                top_errors.append({"code": code, "parent_ids": ledger_commit[key]})
                error_code_counts[code] = len(ledger_commit[key])

    result: dict[str, Any] = {
        "schema": BRIDGE_SCHEMA,
        "ok": ok,
        "min_z_spread": min_z_spread,
        "allow_partial": allow_partial,
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "error_code_counts": error_code_counts,
        "accepted": accepted,
        "rejected": rejected,
        "errors": top_errors,
        "receptor": receptor_info,
        "provenance": {
            "files": file_provenance,
            "validated_utc": utc_iso(),
        },
        "uncertainty_routing": uncertainty_routing,
        "ledger_commit": ledger_commit,
    }
    if uncertainty_routing is not None:
        result["prism_escalation_ids"] = prism_escalation_ids
    return result


def summarize_rejection_codes(report: Mapping[str, Any]) -> list[str]:
    """Return sorted distinct rejection error codes from a cat-to-prism report."""
    codes: set[str] = set()
    for err in report.get("errors", []):
        if isinstance(err, Mapping) and err.get("code"):
            codes.add(str(err["code"]))
    for item in report.get("rejected", []):
        if isinstance(item, Mapping):
            for err in item.get("errors", []):
                if isinstance(err, Mapping) and err.get("code"):
                    codes.add(str(err["code"]))
    return sorted(codes)


UNCERTAINTY_ROUTER_SCHEMA = "md-bridge-uncertainty-router/1"
UNCERTAINTY_ZONES = ("reject_cheap", "accept_high_conf", "escalate_high_fidelity")


def _normal_two_sided_z(alpha: float) -> float:
    """Return the two-sided standard-normal critical value for a confidence level."""
    value = float(alpha)
    if not 0.0 < value < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    return NormalDist().inv_cdf(1.0 - value / 2.0)


def _finite_float(value: Any) -> float | None:
    return _parse_numeric_value(value)


def _bootstrap_mean_ci(
    samples: Sequence[Any],
    *,
    alpha: float,
    seed: int,
) -> tuple[float, float, float] | None:
    """Deterministic percentile bootstrap CI over the mean of ``samples``."""
    values = [numeric for numeric in (_finite_float(s) for s in samples) if numeric is not None]
    if not values:
        return None
    rng = random.Random(seed)
    size = len(values)
    resamples = min(max(256, size * 32), 4096)
    means: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(size):
            total += values[rng.randrange(size)]
        means.append(total / size)
    means.sort()
    last = len(means) - 1
    lo_index = max(0, min(last, int(math.floor((alpha / 2.0) * len(means)))))
    hi_index = max(0, min(last, int(math.ceil((1.0 - alpha / 2.0) * len(means))) - 1))
    return means[lo_index], means[hi_index], sum(values) / size


def _router_candidate_id(candidate: Mapping[str, Any], index: int) -> str:
    for key in ("candidate_id", "parent_id", "ligand_id", "ligand", "id", "name"):
        value = candidate.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return f"candidate_{index}"


def route_candidates_by_uncertainty(
    candidates: Sequence[Mapping[str, Any]],
    *,
    score_key: str,
    err_key: str,
    threshold: float,
    fail_threshold: float | None = None,
    samples_key: str = "samples",
    alpha: float = 0.05,
    higher_is_better: bool = False,
    router_calibration: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """3-zone uncertainty router: cheap reject / high-confidence accept / escalate.

    Each candidate is scored against ``threshold`` (and optional ``fail_threshold``)
    using a confidence interval ``[score - z*err, score + z*err]`` (or a
    deterministic bootstrap CI when the candidate carries a ``samples`` list).
    A candidate whose entire interval sits below ``fail_threshold`` (for
    ``higher_is_better=True``; or above ``fail_threshold`` for
    ``higher_is_better=False``) is rejected cheaply; one whose entire interval
    clears ``threshold`` is accepted with high confidence; anything in between or
    straddling either boundary is escalated to high-fidelity PRISM evaluation.
    """
    if not isinstance(score_key, str) or not score_key.strip():
        raise ValueError("score_key must be a non-empty string")
    if not isinstance(err_key, str) or not err_key.strip():
        raise ValueError("err_key must be a non-empty string")
    pass_t = float(threshold)
    fail_t = float(fail_threshold) if fail_threshold is not None else pass_t
    if not math.isfinite(pass_t) or not math.isfinite(fail_t):
        raise ValueError("threshold and fail_threshold must be finite numbers")
    if higher_is_better and pass_t < fail_t:
        raise ValueError(
            f"For higher_is_better=True, pass_threshold ({pass_t}) must be >= fail_threshold ({fail_t})"
        )
    if not higher_is_better and pass_t > fail_t:
        raise ValueError(
            f"For higher_is_better=False, pass_threshold ({pass_t}) must be <= fail_threshold ({fail_t})"
        )
    z_value = _normal_two_sided_z(alpha)

    calibration_active = bool(
        isinstance(router_calibration, Mapping)
        and router_calibration.get("calibrated", True) is not False
        and router_calibration.get("ok", True) is not False
    )
    inflation_factor = (
        max(
            1.0,
            float(
                _finite_float(router_calibration.get("uncertainty_inflation_factor")) or 1.0
            ),
        )
        if calibration_active and isinstance(router_calibration, Mapping)
        else 1.0
    )
    empirical_sigma_floor = (
        max(
            0.0,
            float(_finite_float(router_calibration.get("empirical_sigma_floor")) or 0.0),
        )
        if calibration_active and isinstance(router_calibration, Mapping)
        else 0.0
    )
    engine_weights: dict[str, float] = (
        {
            str(k): float(v)
            for k, v in (router_calibration.get("engine_weights") or {}).items()
            if _finite_float(v) is not None and float(v) > 0.0
        }
        if calibration_active and isinstance(router_calibration, Mapping)
        else {}
    )
    unsupported = engine_weights.keys() - ENGINE_KCAL_SCALES.keys()
    if unsupported:
        raise ValueError(f"No energy scale for engine(s): {sorted(unsupported)}")

    zones: dict[str, list[dict[str, Any]]] = {zone: [] for zone in UNCERTAINTY_ZONES}
    for index, candidate in enumerate(candidates or []):
        if not isinstance(candidate, Mapping):
            zones["escalate_high_fidelity"].append(
                {
                    "candidate_id": f"candidate_{index}",
                    "zone": "escalate_high_fidelity",
                    "reason": "ROW_NOT_OBJECT",
                    "ci_source": None,
                    "ci_low": None,
                    "ci_high": None,
                }
            )
            continue

        candidate_id = _router_candidate_id(candidate, index)
        score = _finite_float(candidate.get(score_key))
        # Apply learned L2 engine-reliability weights when candidate provides per-engine scores
        if engine_weights and not higher_is_better:
            weighted_sum = 0.0
            w_used = 0.0
            for ek, ew in engine_weights.items():
                ev = _finite_float(candidate.get(ek))
                if ev is not None:
                    weighted_sum += ew * (ev * ENGINE_KCAL_SCALES[ek])
                    w_used += ew
            if w_used > 0.0:
                score = weighted_sum / w_used
        samples = candidate.get(samples_key)
        if samples is None and samples_key != "samples":
            samples = candidate.get("samples")
        if isinstance(samples, str):
            samples = _parse_numeric_samples(samples)
        ci_source = "analytic"
        interval: tuple[float, float] | None = None
        center = score

        raw_err = _finite_float(candidate.get(err_key))
        base_err = raw_err if (raw_err is not None and raw_err >= 0.0) else 0.0
        eff_err = (
            max(base_err * inflation_factor, empirical_sigma_floor)
            if calibration_active
            else base_err
        )

        if isinstance(samples, (list, tuple)) and samples:
            boot = _bootstrap_mean_ci(samples, alpha=alpha, seed=7919 + index)
            if boot is not None:
                ci_low, ci_high, boot_mean = boot
                if calibration_active:
                    mid = 0.5 * (ci_low + ci_high)
                    half_w = max(0.0, 0.5 * (ci_high - ci_low))
                    widened_half = max(
                        half_w * inflation_factor, z_value * empirical_sigma_floor
                    )
                    ci_low = mid - widened_half
                    ci_high = mid + widened_half
                interval = (ci_low, ci_high)
                ci_source = "bootstrap"
                if center is None:
                    center = boot_mean

        if interval is None:
            if score is None or (raw_err is None and not empirical_sigma_floor) or (
                raw_err is not None and raw_err < 0
            ):
                zones["escalate_high_fidelity"].append(
                    {
                        "candidate_id": candidate_id,
                        "zone": "escalate_high_fidelity",
                        "reason": "MISSING_SCORE" if score is None else "UNRESOLVED_UNCERTAINTY",
                        "score": score,
                        "err": None,
                        "ci_source": None,
                        "ci_low": None,
                        "ci_high": None,
                    }
                )
                continue
            interval = (score - z_value * eff_err, score + z_value * eff_err)

        ci_low, ci_high = interval
        err = eff_err
        if higher_is_better:
            if ci_low >= pass_t:
                zone = "accept_high_conf"
            elif ci_high < fail_t:
                zone = "reject_cheap"
            else:
                zone = "escalate_high_fidelity"
        else:
            if ci_high <= pass_t:
                zone = "accept_high_conf"
            elif ci_low > fail_t:
                zone = "reject_cheap"
            else:
                zone = "escalate_high_fidelity"

        zones[zone].append(
            {
                "candidate_id": candidate_id,
                "zone": zone,
                "score": None if center is None else float(center),
                "err": err,
                "ci_low": float(ci_low),
                "ci_high": float(ci_high),
                "ci_source": ci_source,
            }
        )

    candidate_count = sum(len(items) for items in zones.values())
    escalated = len(zones["escalate_high_fidelity"])
    high_fidelity_fraction = (escalated / candidate_count) if candidate_count else 0.0
    out: dict[str, Any] = {
        "schema": UNCERTAINTY_ROUTER_SCHEMA,
        "score_key": score_key,
        "err_key": err_key,
        "threshold": pass_t,
        "fail_threshold": fail_t,
        "alpha": alpha,
        "z": round(z_value, 6),
        "higher_is_better": bool(higher_is_better),
        "candidate_count": candidate_count,
        "reject_cheap": zones["reject_cheap"],
        "accept_high_conf": zones["accept_high_conf"],
        "escalate_high_fidelity": zones["escalate_high_fidelity"],
        "rejected_cheap_count": len(zones["reject_cheap"]),
        "accepted_high_conf_count": len(zones["accept_high_conf"]),
        "escalated_count": escalated,
        "high_fidelity_fraction": high_fidelity_fraction,
        "summary": {
            "candidate_count": candidate_count,
            "reject_cheap": len(zones["reject_cheap"]),
            "accept_high_conf": len(zones["accept_high_conf"]),
            "escalate_high_fidelity": escalated,
            "high_fidelity_fraction": high_fidelity_fraction,
        },
    }
    if calibration_active:
        out["calibration_applied"] = True
        out["empirical_sigma_floor"] = empirical_sigma_floor
        out["uncertainty_inflation_factor"] = inflation_factor
    return out
