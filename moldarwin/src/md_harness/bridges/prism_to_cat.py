"""PRISM -> MolCat/Ledger bridge: enforce hydrogenated molecules_h/ candidates & normalize MD/FEP measurements."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from md_harness.ledger.models import MeasurementRecord
from md_harness.ledger.store import WorkspaceLedger, resolve_ledger_dir
from md_harness.mmpbsa import score_input
from md_harness.physics_feedback import (
    ENGINE_KCAL_SCALES,
    FEP_CLOSURE_FIELDS,
    FEP_CYCLE_CLOSURE_MAX_KCAL_MOL,
    FEP_HYSTERESIS_LIMIT_KCAL_MOL,
    KINETIC_TRAP_CONTACT_OCCUPANCY,
    KINETIC_TRAP_RMSD_ANGSTROM,
    MIN_PHASE_SPACE_OVERLAP,
    POSE_UNBINDING_RMSD_ANGSTROM,
    PRISM_METRIC_MAP,
    UNFAVORABLE_FEP_DDG_KCAL_MOL,
    UNFAVORABLE_FEP_DG_KCAL_MOL,
    candidate_feedback,
    evidence_item,
    feedback_fields,
    failed_execution_audits,
    topology_rejections,
)
from md_harness.verifier._pillar_cards import REPORT_SCHEMAS
from md_harness.verifier.critic import resolve_disagreement

from .cat_to_prism import (
    DEFAULT_MIN_Z_SPREAD,
    attach_artifact_idempotent,
    parse_molblock,
    register_candidate_idempotent,
    sha256_bytes,
    sha256_file,
    split_sdf_records,
    utc_iso,
)

BRIDGE_SCHEMA = "md-bridge-prism-to-cat/1"
DMTA_FEEDBACK_SCHEMA = "md-dmta-feedback/1"
EVIDENCE_CLASS_MEASURED = "measured_here"
EVIDENCE_CLASS_PREDICTED = "predicted_model"
DEFAULT_MAX_STRAIN_KCAL_MOL = 8.0
TIGHTENED_MAX_STRAIN_KCAL_MOL = 4.5
DEFAULT_MAX_POSE_RMSD_ANGSTROM = 3.5
TIGHTENED_MAX_POSE_RMSD_ANGSTROM = 2.0
DEFAULT_MIN_CONTACT_OCCUPANCY = 0.30
TIGHTENED_MIN_CONTACT_OCCUPANCY = 0.50

_PLACEHOLDER_PREMISE_VALUES = frozenset(
    {
        "",
        "unspecified_explicit_h",
        "inherited_from_standardizer",
        "prism_molecules_h",
        "unspecified",
        "default",
        "unknown",
        "none",
    }
)

# Known PRISM MD/FEP/MM-PBSA metric keys mapped to standardized endpoint names and optional error keys.
_QUALITY_FIELDS = (
    "method", "result_type", "quality_passed", "diagnostic_only", "control_gate_passed",
    "topology_l0_passed", "convergence_unreported", "converged", "status",
    "trajectory_audit", "run_protocol", "divergence_codes",
    "binding_stability_class", "l0_plus_passed", "topology_l0_audit", "physics_l0_plus_audit",
    *FEP_CLOSURE_FIELDS,
)

_NON_ENDPOINT_META_KEYS = frozenset(
    {
        *_QUALITY_FIELDS,
        "parent_id",
        "candidate_id",
        "seed", "repeat", "replica_id", "run_id", "source_id", "row_index",
        "temperature", "temperature_K", "temp_k", "n_frames", "window_index",
        "ligand_id",
        "ligand",
        "edge_id",
        "ligand_a",
        "ligand_b",
        "name",
        "id",
        "endpoint",
        "value",
        "unit",
        "units",
        "uncertainty",
        "err",
        "std",
        "sem",
        "engine",
        "backend",
        "estimator",
        "notes",
        "metadata",
        "metrics",
        "evidence_class",
        "source",
        "recorded_utc",
        "premise_scope",
        "protonation_state_id",
        "pose_cluster",
        "receptor_id",
        "structure_id",
    }
)


def _is_under_molecules_h(path: Path) -> bool:
    return "molecules_h" in path.parts


def _is_under_raw_molecules(path: Path) -> bool:
    return "molecules" in path.parts and "molecules_h" not in path.parts


def validate_prism_generation(
    manifest_or_dir: str | Path,
    *,
    models: Sequence[str] | None = None,
    only_pass: bool = False,
    min_z_spread: float = DEFAULT_MIN_Z_SPREAD,
) -> dict[str, Any]:
    """Validate PRISM generation manifest.json, accepting ONLY hydrogenated ``molecules_h/`` SDFs."""
    target = Path(manifest_or_dir).expanduser().resolve()
    manifest_path = (target / "manifest.json") if target.is_dir() else target
    errors: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    if not manifest_path.is_file():
        return {
            "ok": False,
            "manifest_path": str(manifest_path),
            "manifest_sha256": None,
            "accepted": [],
            "rejected": [],
            "errors": [
                {
                    "code": "NO_GENERATION_MANIFEST",
                    "message": f"PRISM generation manifest not found: {manifest_path}",
                }
            ],
        }

    manifest_hash, _ = sha256_file(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "ok": False,
            "manifest_path": str(manifest_path),
            "manifest_sha256": manifest_hash,
            "accepted": [],
            "rejected": [],
            "errors": [
                {
                    "code": "INVALID_GENERATION_MANIFEST",
                    "message": f"Invalid JSON in {manifest_path}: {exc}",
                }
            ],
        }

    if not isinstance(manifest, Mapping) or not isinstance(manifest.get("models"), Mapping):
        return {
            "ok": False,
            "manifest_path": str(manifest_path),
            "manifest_sha256": manifest_hash,
            "accepted": [],
            "rejected": [],
            "errors": [
                {
                    "code": "INVALID_GENERATION_MANIFEST",
                    "message": f"{manifest_path} missing 'models' mapping.",
                }
            ],
        }

    wanted_models = {m.strip().lower() for m in models} if models else None
    run_root = manifest_path.parent

    for model_name in sorted(manifest["models"]):
        model_block = manifest["models"][model_name] or {}
        if not isinstance(model_block, Mapping):
            continue
        for rec in model_block.get("candidates") or []:
            if not isinstance(rec, Mapping):
                continue
            cand_id = str(rec.get("candidate_id") or "")
            status = str(rec.get("audit_status") or "NOT_CHECKED")

            if wanted_models is not None and model_name.lower() not in wanted_models:
                rejected.append(
                    {
                        "candidate_id": cand_id,
                        "model": model_name,
                        "audit_status": status,
                        "code": "MODEL_NOT_SELECTED",
                        "detail": f"model {model_name!r} excluded by filter",
                    }
                )
                continue

            if status.startswith("FAIL"):
                rejected.append(
                    {
                        "candidate_id": cand_id,
                        "model": model_name,
                        "audit_status": status,
                        "code": "FAILED_QC",
                        "detail": "PRISM generation QC rejected this candidate",
                    }
                )
                continue

            if only_pass and status != "PASS":
                rejected.append(
                    {
                        "candidate_id": cand_id,
                        "model": model_name,
                        "audit_status": status,
                        "code": "NOT_PASS",
                        "detail": f"audit_status={status} (only_pass=True)",
                    }
                )
                continue

            hydro_raw = rec.get("hydrogenated_path")
            raw_fallback = rec.get("raw_path") or rec.get("ligand_path") or rec.get("path")
            if not hydro_raw:
                code = (
                    "RAW_HEAVY_ATOM_OUTPUT"
                    if raw_fallback and _is_under_raw_molecules(Path(str(raw_fallback)))
                    else "NO_HYDROGENATED_PATH"
                )
                rejected.append(
                    {
                        "candidate_id": cand_id,
                        "model": model_name,
                        "audit_status": status,
                        "code": code,
                        "detail": (
                            "No hydrogenated_path under molecules_h/; raw heavy-atom outputs "
                            "cannot be accepted."
                        ),
                        "raw_path": str(raw_fallback) if raw_fallback else None,
                    }
                )
                continue

            source = Path(str(hydro_raw))
            if not source.is_absolute():
                source = (run_root / source).resolve()
            else:
                source = source.resolve()

            if not _is_under_molecules_h(source):
                rejected.append(
                    {
                        "candidate_id": cand_id,
                        "model": model_name,
                        "audit_status": status,
                        "code": "RAW_HEAVY_ATOM_OUTPUT",
                        "detail": (
                            f"Candidate path {source} is not inside molecules_h/; "
                            "only hydrogenated molecules_h/ outputs are accepted."
                        ),
                        "path": str(source),
                    }
                )
                continue

            if not source.is_file():
                rejected.append(
                    {
                        "candidate_id": cand_id,
                        "model": model_name,
                        "audit_status": status,
                        "code": "MISSING_HYDROGENATED_FILE",
                        "detail": f"Hydrogenated SDF missing on disk: {source}",
                        "path": str(source),
                    }
                )
                continue

            sdf_hash, sdf_bytes = sha256_file(source)
            blocks = split_sdf_records(source.read_text(encoding="utf-8", errors="replace"))
            if not blocks:
                rejected.append(
                    {
                        "candidate_id": cand_id,
                        "model": model_name,
                        "audit_status": status,
                        "code": "UNREADABLE_SDF",
                        "detail": f"Empty or unreadable SDF: {source}",
                        "path": str(source),
                    }
                )
                continue

            parsed = parse_molblock(blocks[0])
            if parsed.parse_error is not None:
                rejected.append(
                    {
                        "candidate_id": cand_id,
                        "model": model_name,
                        "audit_status": status,
                        "code": "UNREADABLE_SDF",
                        "detail": parsed.parse_error,
                        "path": str(source),
                    }
                )
                continue
            if not parsed.finite_coordinates:
                rejected.append(
                    {
                        "candidate_id": cand_id,
                        "model": model_name,
                        "audit_status": status,
                        "code": "NON_FINITE_COORDINATES",
                        "detail": f"Non-finite coordinates in {source}",
                        "path": str(source),
                    }
                )
                continue
            if parsed.hydrogen_count == 0:
                rejected.append(
                    {
                        "candidate_id": cand_id,
                        "model": model_name,
                        "audit_status": status,
                        "code": "NO_EXPLICIT_HYDROGENS",
                        "detail": f"{source} carries 0 explicit hydrogens.",
                        "path": str(source),
                    }
                )
                continue
            if parsed.z_spread < min_z_spread:
                rejected.append(
                    {
                        "candidate_id": cand_id,
                        "model": model_name,
                        "audit_status": status,
                        "code": "FLAT_2D_SDF",
                        "detail": f"{source} has flat 2D z_spread={parsed.z_spread:.6g}",
                        "path": str(source),
                    }
                )
                continue

            accepted.append(
                {
                    "parent_id": cand_id or f"{model_name}_{source.stem}",
                    "candidate_id": cand_id or f"{model_name}_{source.stem}",
                    "model": model_name,
                    "path": str(source),
                    "sha256": sdf_hash,
                    "bytes": sdf_bytes,
                    "audit_status": status,
                    "heavy_atom_count": parsed.heavy_atom_count,
                    "hydrogen_count": parsed.hydrogen_count,
                    "z_spread": parsed.z_spread,
                    "canonical_smiles": str(rec.get("canonical_smiles") or ""),
                    "quality_flags": list(rec.get("quality_flags") or []),
                }
            )

    accepted.sort(key=lambda c: (c["model"], c["candidate_id"]))
    return {
        "ok": len(errors) == 0 and len(accepted) > 0,
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_hash,
        "protein": (manifest.get("request") or {}).get("protein")
        if isinstance(manifest.get("request"), Mapping)
        else None,
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "accepted": accepted,
        "rejected": rejected,
        "errors": errors,
    }


def _extract_parent_id(row: Mapping[str, Any]) -> str | None:
    for key in ("parent_id", "candidate_id", "ligand_id", "ligand", "edge_id", "id"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    if row.get("ligand_a") and row.get("ligand_b"):
        return f"{row['ligand_a']}->{row['ligand_b']}"
    return None


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _coerce_falsey_flag(val: Any) -> bool:
    """Return True only when ``val`` explicitly signals a non-converged/failed state."""
    if val is False or val == 0:
        return True
    if isinstance(val, str):
        return val.strip().lower() in {"false", "0", "no", "failed", "diverged", "not_converged"}
    return False


def _gate_number(source: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    for key in keys:
        raw = source.get(key)
        if isinstance(raw, (list, tuple)):
            candidates = [c for c in (_to_float(item) for item in raw) if c is not None]
            if candidates:
                return min(candidates)
            continue
        numeric = _to_float(raw)
        if numeric is not None:
            return numeric
    return None


def _to_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    numeric = float(val)
    return numeric if math.isfinite(numeric) else None


def _is_method_diagnostic(source: Mapping[str, Any]) -> bool:
    """Recognize method labels and raw metric aliases even in older summaries."""
    for key in ("method", "result_type"):
        label = "".join(c for c in str(source.get(key, "")).lower() if c.isalnum())
        if label.removeprefix("prism") in {"pmf", "rest2", "mmpbsa", "mmgbsa"}:
            return True
    for key in (*source, source.get("endpoint", "")):
        metric = str(key).lower().removeprefix("prism_")
        if metric == "delta_g_bind_kcal_mol" or metric.partition("_")[0] in {"pmf", "rest2", "mmpbsa", "mmgbsa"}:
            return True
    return False


def _evaluate_convergence_gate(
    row: Mapping[str, Any], inherited: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """VeriHarness thermodynamic convergence + kinetic-trap gate for one summary row."""
    sources = [
        s for s in (inherited, row.get("metadata"), row.get("prism_measured"), row.get("metrics"), row)
        if isinstance(s, Mapping)
    ]
    source = {key: value for s in sources for key, value in s.items()}
    if "endpoint" in row and "value" in row:
        source[str(row["endpoint"])] = row["value"]

    warnings: list[str] = []
    downgrade = False
    if any(
        _is_method_diagnostic(s)
        or s.get("diagnostic_only") is True
        or s.get("evidence_class") == EVIDENCE_CLASS_PREDICTED
        for s in sources
    ):
        warnings.append("method_diagnostic_only")
        downgrade = True
    for s in sources:
        gate = s.get("control_gate")
        if isinstance(gate, Mapping) and isinstance(gate.get("checks"), Mapping) and any(
            value is not True for value in gate["checks"].values()
        ):
            warnings.append("control_gate_passed=false")
            downgrade = True
            break
        if gate is False or (isinstance(gate, Mapping) and any(
            gate.get(k) is False for k in ("ok", "passed", "passed_gate")
        )):
            warnings.append("control_gate_passed=false")
            downgrade = True
            break
    is_fep = source.get("result_type") == "prism_fep" or any(
        PRISM_METRIC_MAP[k][0].startswith("fep_") or PRISM_METRIC_MAP[k][0] == "phase_space_overlap"
        for k in source if k in PRISM_METRIC_MAP
    )
    if is_fep:
        # A valid aggregate cannot clear a failed repeat or a larger residual
        # in an upstream receipt. Keep independent MD records separate.
        checks = list(sources)
        for entry in sources:
            network = entry.get("fep_network")
            if network is not None:
                if not isinstance(network, Mapping):
                    warnings.append("invalid_closure")
                    downgrade = True
                    continue
                checks.append(network)
                audits = network.get("repeat_audits", [])
                if isinstance(audits, list) and all(isinstance(a, Mapping) for a in audits):
                    checks.extend(audits)
                else:
                    warnings.append("invalid_closure")
                    downgrade = True
        for entry in checks:
            if (entry.get("network_converged", True) is not True
                    or any(entry.get(k) for k in (
                        "protocol_errors", "repeat_errors", "n_edges_failed", "cycles_exceeding_limit", "flagged_edges",
                    ))):
                warnings.append("network_converged=false")
                downgrade = True
            for key in FEP_CLOSURE_FIELDS:
                value = entry.get(key)
                if value is None:
                    continue
                if not _is_finite_number(value):
                    warnings.append("invalid_closure")
                    downgrade = True
                elif abs(value) >= FEP_CYCLE_CLOSURE_MAX_KCAL_MOL:
                    warnings.append("cycle_non_closure")
                    downgrade = True
    for metric, (endpoint, errors, _) in PRISM_METRIC_MAP.items():
        if metric not in source or endpoint not in ("fep_ddg_kcal_mol", "fep_dg_kcal_mol"):
            continue
        reported = [source[k] for k in errors if source.get(k) is not None]
        if any(not _is_finite_number(v) or v <= 0 for v in reported):
            warnings.append("invalid_energy_uncertainty")
            downgrade = True
    for key in ("quality_passed", "control_gate_passed", "topology_l0_passed", "l0_plus_passed"):
        if any(_coerce_falsey_flag(s.get(key)) for s in sources):
            warnings.append(f"{key}=false")
            downgrade = True
    if any(s.get("convergence_unreported") is True for s in sources):
        warnings.append("convergence_unreported")
        downgrade = True
    for s in sources:
        status = str(s.get("status", "")).strip().lower()
        if status in {
            "protocol_control_failed", "failed_quality", "failed", "diverged", "unverified",
            "not_converged", "error", "incomplete", "running", "insufficient_frames",
        }:
            warnings.append(f"status={status}")
            downgrade = True
            break

    for entry in sources:
        for key in ("fep_hysteresis_kcal_mol", "hysteresis_kcal_mol", "hysteresis",
                    "bound_hysteresis_kcal_mol", "unbound_hysteresis_kcal_mol"):
            value = entry.get(key)
            if value is not None and (not _is_finite_number(value) or not 0 <= value <= FEP_HYSTERESIS_LIMIT_KCAL_MOL):
                warnings.append(f"fep_hysteresis_kcal_mol={value} outside [0, {FEP_HYSTERESIS_LIMIT_KCAL_MOL:g}]")
                downgrade = True
        for key in ("phase_space_overlap", "min_phase_space_overlap", "lambda_overlap", "phase_overlap",
                    "phase_space_overlaps", "overlap_min", "bound_min_overlap", "unbound_min_overlap"):
            value = entry.get(key)
            if value is None:
                continue
            values = value if isinstance(value, (list, tuple)) else [value]
            if not values or any(not _is_finite_number(v) or not MIN_PHASE_SPACE_OVERLAP <= v <= 1 for v in values):
                warnings.append(f"phase_space_overlap={value} outside [{MIN_PHASE_SPACE_OVERLAP:g}, 1]")
                downgrade = True

    if any(_coerce_falsey_flag(s.get("converged")) for s in sources):
        warnings.append("converged=false")
        downgrade = True

    for s in sources:
        for failure in sorted(failed_execution_audits(s)):
            warnings.append(f"{failure}=failed")
            downgrade = True
        reasons = topology_rejections(s)
        if reasons:
            warnings.extend(sorted(reasons))
            downgrade = True
        audit = s.get("physics_l0_plus_audit")
        if isinstance(audit, Mapping) and audit.get("passed") is False:
            warnings.append("physics_l0_plus_audit=failed")
            downgrade = True
    rmsd = _gate_number(
        source, ("md_ligand_rmsd_angstrom", "ligand_rmsd_angstrom", "ligand_rmsd", "rmsd_angstrom")
    )
    rmsd_nm = _gate_number(source, ("md_ligand_rmsd_nm", "ligand_rmsd_nm", "rmsd_nm"))
    if rmsd_nm is not None:
        if rmsd is not None and not math.isclose(rmsd, 10.0 * rmsd_nm, abs_tol=0.005):
            warnings.append("inconsistent_rmsd_units")
            downgrade = True
        rmsd = 10.0 * rmsd_nm
    occupancy = _gate_number(source, ("md_contact_occupancy", "contact_occupancy"))
    protein_rmsd = _gate_number(source, ("md_protein_rmsd_angstrom", "protein_rmsd_angstrom"))
    if (
        any(val is not None and val < 0 for val in (rmsd, protein_rmsd))
        or (occupancy is not None and not 0 <= occupancy <= 1)
    ):
        warnings.append("invalid_md_metric_range")
        downgrade = True
    if source.get("binding_stability_class") == "PROTEIN_CONFORMATIONAL_DRIFT" or (
        rmsd is not None
        and rmsd > POSE_UNBINDING_RMSD_ANGSTROM
        and protein_rmsd is not None
        and protein_rmsd > 3.0
        and occupancy is not None
        and occupancy >= 0.70
    ):
        warnings.append("PROTEIN_CONFORMATIONAL_DRIFT")
        downgrade = True
    kinetic_trap = (
        rmsd is not None
        and occupancy is not None
        and rmsd < KINETIC_TRAP_RMSD_ANGSTROM
        and occupancy < KINETIC_TRAP_CONTACT_OCCUPANCY
    )
    if kinetic_trap:
        warnings.append(
            "KINETIC_TRAP_RISK:"
            f"rmsd={rmsd:g}<{KINETIC_TRAP_RMSD_ANGSTROM:g},"
            f"occupancy={occupancy:g}<{KINETIC_TRAP_CONTACT_OCCUPANCY:g}"
        )

    return {
        "warnings": list(dict.fromkeys(warnings)),
        "downgrade": downgrade,
        "kinetic_trap": kinetic_trap,
    }


def _summary_rows(data: Any) -> list[Mapping[str, Any]]:
    if isinstance(data, list):
        return [item for item in data if isinstance(item, Mapping)]
    if isinstance(data, Mapping):
        if data.get("schema") == REPORT_SCHEMAS["prism"]:
            # The reviewer checks records. A different alias must never take precedence.
            rows = data.get("records")
            return [r for r in rows if isinstance(r, Mapping)] if isinstance(rows, list) else []
        for container_key in (
            "measurements",
            "results",
            "records",
            "ligands",
            "edges",
            "candidates",
            "simulations",
        ):
            val = data.get(container_key)
            if isinstance(val, list):
                return [item for item in val if isinstance(item, Mapping)]
        if _extract_parent_id(data) is not None or ("endpoint" in data and "value" in data):
            return [data]
    return []


def _normalize_unit(value: Any) -> str:
    token = str(value).strip().lower().replace(" ", "")
    return {"å": "angstrom", "a": "angstrom", "kcalmol^-1": "kcal/mol", "kcalmol-1": "kcal/mol"}.get(token, token)


def extract_prism_measurements(summary_path: str | Path) -> dict[str, Any]:
    """Convert PRISM MD/FEP summary JSON into standard ledger measurement records."""
    path = Path(summary_path).expanduser().resolve()
    if not path.is_file():
        return {
            "ok": False,
            "summary_path": str(path),
            "summary_sha256": None,
            "measurements": [],
            "rejected": [],
            "errors": [
                {
                    "code": "MISSING_SUMMARY_FILE",
                    "message": f"PRISM summary file does not exist: {path}",
                }
            ],
        }

    file_hash = None
    try:
        raw = path.read_bytes()
        file_hash, file_bytes = sha256_bytes(raw), len(raw)
        data = json.loads(raw)
    except (OSError, ValueError) as exc:
        return {
            "ok": False,
            "summary_path": str(path),
            "summary_sha256": file_hash,
            "measurements": [],
            "rejected": [],
            "errors": [
                {
                    "code": "INVALID_SUMMARY_JSON",
                    "message": f"Invalid JSON in PRISM summary {path}: {exc}",
                }
            ],
        }

    rows = _summary_rows(data)
    if not rows:
        return {
            "ok": False,
            "summary_path": str(path),
            "summary_sha256": file_hash,
            "measurements": [],
            "rejected": [],
            "errors": [
                {
                    "code": "EMPTY_SUMMARY",
                    "message": f"No recognizable PRISM MD/FEP records found in {path}",
                }
            ],
        }

    top_meta: dict[str, Any] = {}
    top_scope: dict[str, Any] = {}
    if isinstance(data, Mapping):
        if isinstance(data.get("metadata"), Mapping):
            top_meta.update({k: data["metadata"][k] for k in _QUALITY_FIELDS if k in data["metadata"]})
        for k in (*_QUALITY_FIELDS, "engine", "backend", "estimator", "forcefield", "ligand_forcefield", "run_id"):
            if data.get(k) is not None:
                top_meta[k] = data[k]
        if isinstance(data.get("premise_scope"), Mapping):
            for sk, sv in data["premise_scope"].items():
                if sv is not None:
                    top_scope[str(sk)] = sv
        for sk in ("protonation_state_id", "pose_cluster", "receptor_id", "structure_id"):
            if data.get(sk) is not None and str(data[sk]).strip():
                top_scope[sk] = str(data[sk]).strip()

    recorded_utc = utc_iso()
    source_tag = f"prism:{file_hash[:12]}"
    measurements: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    row_gates: dict[int, dict[str, Any]] = {}

    for idx, row in enumerate(rows):
        parent_id = _extract_parent_id(row)
        if not parent_id:
            rejected.append(
                {
                    "record_index": idx,
                    "code": "MISSING_PARENT_ID",
                    "detail": "PRISM summary entry missing parent_id / candidate_id / ligand_id.",
                }
            )
            continue

        row_base_meta: dict[str, Any] = {
            **top_meta,
            "summary_path": str(path),
            "summary_sha256": file_hash,
            "artifact_sha256": file_hash,
            "summary_bytes": file_bytes,
        }
        if isinstance(row.get("metrics"), Mapping):
            row_base_meta.update({k: row["metrics"][k] for k in _QUALITY_FIELDS if k in row["metrics"]})
        for mk in (*_QUALITY_FIELDS, "engine", "backend", "estimator", "ligand_a", "ligand_b"):
            if row.get(mk) is not None:
                row_base_meta[mk] = row[mk]
        if isinstance(row.get("metadata"), Mapping):
            row_base_meta.update(dict(row["metadata"]))

        row_base_meta.update(row_index=idx, summary_sha256=file_hash, artifact_sha256=file_hash)
        row_scope: dict[str, Any] = dict(top_scope)
        if isinstance(row.get("premise_scope"), Mapping):
            for sk, sv in row["premise_scope"].items():
                if sv is not None:
                    row_scope[str(sk)] = sv
        for sk in ("protonation_state_id", "pose_cluster", "receptor_id", "structure_id"):
            if row.get(sk) is not None and str(row[sk]).strip():
                row_scope[sk] = str(row[sk]).strip()

        inherited = {**data, **top_meta} if isinstance(data, Mapping) else top_meta
        # Do not silently reinterpret a dimensional mismatch as a valid observation.
        raw_endpoint = str(row.get("endpoint", "")).strip()
        expected = PRISM_METRIC_MAP.get(raw_endpoint, (None, (), None))[2]
        sources = [source for source in (
            inherited, inherited.get("metadata"), row.get("metadata"), row.get("prism_measured"),
            row.get("metrics"), row,
        ) if isinstance(source, Mapping)]
        declared_units = [source[k] for source in sources for k in ("unit", "units")
                          if isinstance(source.get(k), str) and source[k].strip()]
        declared = declared_units[-1] if declared_units else None
        metric_units = {PRISM_METRIC_MAP[key][2] for source in (row, row.get("metrics"), row.get("prism_measured"))
                        if isinstance(source, Mapping) for key in source if key in PRISM_METRIC_MAP}
        primary_unit = expected or ("kcal/mol" if "kcal/mol" in metric_units else
                                    next(iter(metric_units)) if len(metric_units) == 1 else None)
        if primary_unit == "kcal/mol":
            declared_units.extend(source["energy_unit"] for source in sources if source.get("energy_unit"))
        conflicts = [u for u in declared_units if primary_unit and _normalize_unit(u) != primary_unit]
        row_gates[idx] = _evaluate_convergence_gate(row, inherited)
        row_base_meta.pop("mmpbsa_score_input", None)
        if conflicts:
            # A diagnostic method may still be reviewed in its original units.
            # Its numeric value must never be consumed as a canonical energy.
            if raw_endpoint or primary_unit != "kcal/mol" or not any(_is_method_diagnostic(s) for s in sources):
                rejected.append({"record_index": idx, "parent_id": parent_id, "code": "INCONSISTENT_METRIC_UNIT",
                                 "detail": "Normalize PRISM values and uncertainties to the declared endpoint units."})
                continue
            row_gates[idx]["warnings"].append("inconsistent_metric_unit")
            row_gates[idx]["downgrade"] = True
            row_base_meta["declared_units"] = list(dict.fromkeys(map(str, declared_units)))
        score = None if conflicts else score_input(row, inherited, row_gates[idx]["warnings"], file_hash)
        if score is not None:
            row_base_meta["mmpbsa_score_input"] = score
        if "control_gate_passed=false" in row_gates[idx]["warnings"]:
            row_base_meta["control_gate_passed"] = False

        # Case 1: explicit (endpoint, value) measurement record.
        if "endpoint" in row and "value" in row:
            ep = str(row["endpoint"]).strip()
            if ep in PRISM_METRIC_MAP:
                ep = PRISM_METRIC_MAP[ep][0]
            val = row["value"]
            if not ep:
                rejected.append(
                    {
                        "record_index": idx,
                        "parent_id": parent_id,
                        "code": "MISSING_ENDPOINT",
                        "detail": "Empty endpoint name.",
                    }
                )
                continue
            if not _is_finite_number(val):
                rejected.append(
                    {
                        "record_index": idx,
                        "parent_id": parent_id,
                        "endpoint": ep,
                        "code": "NON_FINITE_VALUE",
                        "detail": f"Measurement value for {ep!r} is not a finite number: {val!r}",
                    }
                )
                continue
            meta = dict(row_base_meta)
            if expected or declared:
                meta["unit"] = expected or declared
            for err_key in ("uncertainty", "err", "std", "sem"):
                if _is_finite_number(row.get(err_key)):
                    meta["uncertainty"] = float(row[err_key])
                    break
            meas_entry: dict[str, Any] = {
                "_row_index": idx,
                "parent_id": parent_id,
                "endpoint": ep,
                "value": float(val),
                "evidence_class": EVIDENCE_CLASS_MEASURED,
                "source": source_tag,
                "recorded_utc": recorded_utc,
                "metadata": meta,
            }
            if row_scope:
                meas_entry["premise_scope"] = dict(row_scope)
            measurements.append(meas_entry)
            continue

        # Case 2: PRISM MD/FEP summary dict with one or more metric keys.
        metric_sources: dict[str, Any] = {}
        for k, v in row.items():
            if k not in _NON_ENDPOINT_META_KEYS:
                metric_sources[k] = v
        for nested in ("prism_measured", "metrics"):
            if isinstance(row.get(nested), Mapping):
                for k, v in row[nested].items():
                    if k not in _NON_ENDPOINT_META_KEYS or k in ("uncertainty", "err", "std", "sem"):
                        metric_sources.setdefault(str(k), v)

        consumed_err_keys: set[str] = set()
        for raw_key, (_, err_keys, _) in PRISM_METRIC_MAP.items():
            if raw_key in metric_sources:
                consumed_err_keys.update(err_keys)

        extracted_any = False
        for raw_key, raw_val in sorted(metric_sources.items()):
            if raw_key in consumed_err_keys or raw_key.endswith(("_err", "_std", "_sem")):
                continue
            if raw_key in PRISM_METRIC_MAP:
                endpoint_name, err_keys, unit = PRISM_METRIC_MAP[raw_key]
            else:
                if not isinstance(raw_val, (int, float)) or isinstance(raw_val, bool):
                    continue
                endpoint_name = f"prism_{raw_key}"
                err_keys = (f"{raw_key}_err", f"{raw_key}_std", f"{raw_key}_sem")
                unit = None

            if not _is_finite_number(raw_val):
                rejected.append(
                    {
                        "record_index": idx,
                        "parent_id": parent_id,
                        "endpoint": endpoint_name,
                        "code": "NON_FINITE_VALUE",
                        "detail": f"Metric {raw_key!r} has non-finite or non-numeric value: {raw_val!r}",
                    }
                )
                continue

            meta = dict(row_base_meta)
            if conflicts and unit == "kcal/mol":
                meta["original_metric"] = raw_key
                endpoint_name = "prism_unconverted_" + raw_key.removesuffix("_kcal_mol")
                unit = conflicts[-1] if len({_normalize_unit(u) for u in declared_units}) == 1 else "ambiguous"
            if unit is not None:
                meta["unit"] = unit
            for ek in err_keys:
                ev = row.get(ek) if ek in row else metric_sources.get(ek)
                if _is_finite_number(ev):
                    meta["uncertainty"] = float(ev)
                    break

            meas_entry = {
                "_row_index": idx,
                "parent_id": parent_id,
                "endpoint": endpoint_name,
                "value": float(raw_val),
                "evidence_class": EVIDENCE_CLASS_MEASURED,
                "source": source_tag,
                "recorded_utc": recorded_utc,
                "metadata": meta,
            }
            if row_scope:
                meas_entry["premise_scope"] = dict(row_scope)
            measurements.append(meas_entry)
            extracted_any = True

        if not extracted_any:
            rejected.append(
                {
                    "record_index": idx,
                    "parent_id": parent_id,
                    "code": "NO_NUMERIC_METRICS",
                    "detail": "No numeric PRISM metrics found in summary row.",
                }
            )

    # VeriHarness gate: downgrade non-converged measurements and flag kinetic traps.
    for measurement in measurements:
        gate = row_gates.get(measurement.pop("_row_index", -1))
        if gate is None:
            continue
        gate_warnings = gate.get("warnings") or []
        if gate_warnings:
            measurement["convergence_warnings"] = list(gate_warnings)
            measurement["metadata"]["convergence_warnings"] = list(gate_warnings)
        if gate.get("downgrade"):
            measurement["evidence_class"] = EVIDENCE_CLASS_PREDICTED
            measurement["metadata"]["diagnostic_only"] = True
        if gate.get("kinetic_trap"):
            measurement["metadata"]["kinetic_trap_risk"] = True

    return {
        "ok": len(measurements) > 0 and len(rejected) == 0,
        "summary_path": str(path),
        "summary_sha256": file_hash,
        "measurement_count": len(measurements),
        "rejected_count": len(rejected),
        "measurements": measurements,
        "rejected": rejected,
        "errors": [],
    }


def _is_explicit_premise_id(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    return value.strip().lower() not in _PLACEHOLDER_PREMISE_VALUES


def _detect_parent_falsifications(
    parent_measurements: Sequence[Mapping[str, Any]],
) -> tuple[list[str], list[str]]:
    """Return (codes, reasons) for PRISM physics falsification events on one parent_id."""
    codes: list[str] = []
    reasons: list[str] = []

    kinetic_trap = False
    hysteresis_bad = False
    phase_collapse = False
    max_rmsd_a: float | None = None
    worst_ddg: float | None = None
    worst_dg: float | None = None

    for m in parent_measurements:
        ep = str(m.get("endpoint") or "")
        val = _to_float(m.get("value"))
        meta = m.get("metadata") if isinstance(m.get("metadata"), Mapping) else {}
        warnings = [str(w) for w in (m.get("convergence_warnings") or meta.get("convergence_warnings") or [])]

        if meta.get("kinetic_trap_risk") is True or any(
            w.startswith("KINETIC_TRAP_RISK") for w in warnings
        ):
            kinetic_trap = True
        if (ep == "fep_hysteresis_kcal_mol" and val is not None and val > FEP_HYSTERESIS_LIMIT_KCAL_MOL) or any(
            w.startswith("fep_hysteresis_kcal_mol=") for w in warnings
        ):
            hysteresis_bad = True
        if any(w.startswith("phase_space_overlap=") for w in warnings):
            phase_collapse = True

        if val is not None:
            if ep == "md_ligand_rmsd_angstrom":
                max_rmsd_a = val if max_rmsd_a is None else max(max_rmsd_a, val)
            elif ep == "md_ligand_rmsd_nm":
                rmsd_a = val * 10.0
                max_rmsd_a = rmsd_a if max_rmsd_a is None else max(max_rmsd_a, rmsd_a)
            elif ep == "fep_ddg_kcal_mol":
                worst_ddg = val if worst_ddg is None else max(worst_ddg, val)
            elif ep == "fep_dg_kcal_mol":
                worst_dg = val if worst_dg is None else max(worst_dg, val)

    if kinetic_trap:
        codes.append("KINETIC_TRAP_RISK")
        reasons.append(
            f"Kinetic trap detected (RMSD < {KINETIC_TRAP_RMSD_ANGSTROM:g} A with "
            f"contact occupancy < {KINETIC_TRAP_CONTACT_OCCUPANCY:g})"
        )
    if hysteresis_bad:
        codes.append("HYSTERESIS_EXCEEDED")
        reasons.append(
            f"FEP cycle hysteresis exceeds {FEP_HYSTERESIS_LIMIT_KCAL_MOL:g} kcal/mol"
        )
    if phase_collapse:
        codes.append("PHASE_SPACE_COLLAPSE")
        reasons.append(
            f"FEP phase-space overlap below {MIN_PHASE_SPACE_OVERLAP:g}"
        )
    if max_rmsd_a is not None and max_rmsd_a > POSE_UNBINDING_RMSD_ANGSTROM:
        codes.append("POSE_UNBINDING_RMSD")
        reasons.append(
            f"Pose unbinding detected (md_ligand_rmsd_angstrom={max_rmsd_a:.2f} > "
            f"{POSE_UNBINDING_RMSD_ANGSTROM:g} A)"
        )
    if worst_ddg is not None and worst_ddg > UNFAVORABLE_FEP_DDG_KCAL_MOL:
        codes.append("UNFAVORABLE_FEP_DDG")
        reasons.append(
            f"Unfavorable relative binding free energy (fep_ddg_kcal_mol={worst_ddg:+.2f} > "
            f"{UNFAVORABLE_FEP_DDG_KCAL_MOL:g} kcal/mol)"
        )
    elif worst_dg is not None and worst_dg > UNFAVORABLE_FEP_DG_KCAL_MOL:
        codes.append("UNFAVORABLE_FEP_DG")
        reasons.append(
            f"Unfavorable absolute binding free energy (fep_dg_kcal_mol={worst_dg:+.2f} > 0 kcal/mol)"
        )

    return codes, reasons


def _classify_binding_favorability(
    endpoint: str,
    raw_value: Any,
    *,
    evidence_class: str,
    is_falsified_pose: bool = False,
) -> str | None:
    """Compare directions only. RMSD, bioactivity, pK and free energy have different units."""
    val = _to_float(raw_value)
    if val is None:
        return None
    ep = endpoint.strip().lower()
    if evidence_class == EVIDENCE_CLASS_MEASURED:
        if ep in {"fep_ddg_kcal_mol", "fep_dg_kcal_mol", "mmpbsa_kcal_mol", "mmgbsa_kcal_mol"}:
            return "unfavorable" if is_falsified_pose or val > 0 else "favorable"
        if ep in {"md_ligand_rmsd_angstrom", "md_ligand_rmsd_nm"} and val >= 0:
            rmsd_a = val * 10.0 if ep.endswith("_nm") else val
            return "unfavorable" if is_falsified_pose or rmsd_a > POSE_UNBINDING_RMSD_ANGSTROM else "favorable"
        return None
    if ep in ENGINE_KCAL_SCALES:
        return "favorable" if val * ENGINE_KCAL_SCALES[ep] < 0 else "unfavorable"
    if ep in {
        "dock", "docking_score", "vina", "vina_score", "gnina_vina_kcal_mol",
        "unidock_kcal_mol", "ensemble_kcal_mol", "affinity_kcal_mol",
        "dg_kcal_mol", "binding_energy_kcal_mol", "free_energy_kcal_mol",
    } or (ep == "score" and val < 0):
        return "favorable" if val < 0 else "unfavorable"
    if ep in {"ic50_nm", "ki_nm", "kd_nm", "ec50_nm", "potency_nm", "value_nm", "activity_nm"} and val > 0:
        return "favorable" if val < 10000.0 else "unfavorable"
    if ep in {"pchembl", "pchembl_value", "pic50", "pki", "pkd", "pec50"}:
        return "favorable" if val > 5.0 else "unfavorable"
    if ep in {"score", "boltz_score", "confidence", "p_bind", "binding_probability"}:
        return "favorable" if val >= 0.5 else "unfavorable"
    return None


def screening_limits(
    all_codes: set[str], falsified_strains: Sequence[float], has_measured: bool
) -> dict[str, Any]:
    """Apply identical physical limits to bridge and per-campaign feedback."""
    has_pose_or_energy_falsification = bool(
        all_codes
        & {
            "POSE_UNBINDING_RMSD",
            "KINETIC_TRAP_RISK",
            "UNFAVORABLE_FEP_DDG",
            "UNFAVORABLE_FEP_DG",
        }
    )
    max_strain = DEFAULT_MAX_STRAIN_KCAL_MOL
    if has_pose_or_energy_falsification:
        max_strain = TIGHTENED_MAX_STRAIN_KCAL_MOL
        elevated_strains = [s for s in falsified_strains if s >= 3.0]
        if elevated_strains:
            max_strain = round(max(2.5, min(max_strain, min(elevated_strains) - 0.5)), 3)

    max_pose_rmsd = (
        TIGHTENED_MAX_POSE_RMSD_ANGSTROM
        if bool(all_codes & {"POSE_UNBINDING_RMSD", "KINETIC_TRAP_RISK"})
        else DEFAULT_MAX_POSE_RMSD_ANGSTROM
    )
    min_occupancy = (
        TIGHTENED_MIN_CONTACT_OCCUPANCY
        if bool(all_codes & {"POSE_UNBINDING_RMSD", "KINETIC_TRAP_RISK"})
        else DEFAULT_MIN_CONTACT_OCCUPANCY
    )

    cascade_overrides: list[str] = []
    if has_pose_or_energy_falsification:
        cascade_overrides.append("finalize.shortlist_select.max_per_scaffold=8")
    if max_strain < DEFAULT_MAX_STRAIN_KCAL_MOL:
        cascade_overrides.append(f"pose_strain.gate.maximum={max_strain}")
    # Keep trajectory drift and contact occupancy in the handoff for MD review.
    # Independent redocking and static contacts do not measure those quantities.

    return {
            "max_strain_kcal_mol": max_strain if has_measured else None,
            "max_pose_rmsd_angstrom": max_pose_rmsd if has_measured else None,
            "min_contact_occupancy": min_occupancy if has_measured else None,
            "cascade_overrides": cascade_overrides,
    }


def _synthesize_dmta_feedback_and_commit(
    *,
    ledger_dir: str | Path | None,
    auto_retire_falsified: bool,
    gen_report: Mapping[str, Any] | None,
    summary_provenance: Sequence[Mapping[str, Any]],
    all_measurements: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    by_parent: dict[str, list[Mapping[str, Any]]] = {}
    for m in all_measurements:
        by_parent.setdefault(str(m["parent_id"]), []).append(m)

    # Keep raw observations available for review. Recompute the decision using
    # only eligible rows, including when a parent has both good and failed runs.
    raw_falsifications: dict[str, dict[str, list[str]]] = {}
    actionable: dict[str, tuple[list[str], list[str]]] = {}
    decisions = []
    for pid in sorted(by_parent):
        codes, reasons = _detect_parent_falsifications(by_parent[pid])
        if codes:
            raw_falsifications[pid] = {"codes": codes, "reasons": reasons}
        eligible = [m for m in by_parent[pid] if m["evidence_class"] == EVIDENCE_CLASS_MEASURED]
        codes, reasons = _detect_parent_falsifications(eligible)
        observations = [
            evidence_item(
                m["endpoint"], m["value"], m["source"], m["metadata"],
                m["evidence_class"] == EVIDENCE_CLASS_MEASURED,
            )
            for m in by_parent[pid]
        ]
        decision = candidate_feedback(pid, observations, codes)
        decisions.append(decision)
        if decision["direction"] == "negative":
            actionable[pid] = (codes, reasons)
    has_measured = any(row["direction"] != "review" for row in decisions)

    ledger: WorkspaceLedger | None = None
    attached_artifacts: list[Any] = []
    candidates_added = 0
    prior_by_parent: dict[str, list[MeasurementRecord]] = {}
    inherited_scope_by_parent: dict[str, dict[str, Any]] = {}
    falsified_strains: list[float] = []

    if ledger_dir is not None:
        ledger = WorkspaceLedger(resolve_ledger_dir(ledger_dir=ledger_dir))
        ledger.init()

        for prior in ledger.list_measurements(view="all"):
            if (prior.metadata or {}).get("diagnostic_only"):
                continue
            if prior.evidence_class in {"literature", "predicted_model"}:
                prior_by_parent.setdefault(prior.parent_id, []).append(prior)
            if not prior.is_retired and prior.premise_scope:
                bucket = inherited_scope_by_parent.setdefault(prior.parent_id, {})
                for sk in ("protonation_state_id", "pose_cluster", "receptor_id", "structure_id"):
                    if sk in prior.premise_scope and sk not in bucket:
                        bucket[sk] = prior.premise_scope[sk]
            if (
                prior.parent_id in actionable
                and "strain" in prior.endpoint.lower()
                and _to_float(prior.value) is not None
            ):
                falsified_strains.append(float(prior.value))

        # 1) Attach every summary JSON and accepted hydrogenated molecules_h/ SDF FIRST!
        if isinstance(gen_report, Mapping):
            gen_manifest_path = gen_report.get("manifest_path")
            if gen_manifest_path and Path(str(gen_manifest_path)).is_file():
                attached_artifacts.append(
                    attach_artifact_idempotent(
                        ledger, Path(str(gen_manifest_path)), kind="other", producer="prism"
                    )
                )
            for cand in gen_report.get("accepted") or []:
                if not isinstance(cand, Mapping):
                    continue
                cand_path = Path(str(cand["path"]))
                if cand_path.is_file():
                    attached_artifacts.append(
                        attach_artifact_idempotent(
                            ledger,
                            cand_path,
                            kind="sdf",
                            producer="prism",
                            parent_id=str(cand["parent_id"]),
                        )
                    )
                c_smiles = str(cand.get("canonical_smiles") or "").strip()
                if c_smiles:
                    _, c_status = register_candidate_idempotent(
                        ledger,
                        parent_id=str(cand["parent_id"]),
                        smiles=c_smiles,
                        source="prism",
                    )
                    if c_status == "added":
                        candidates_added += 1

        for sp_entry in summary_provenance:
            sp_path = Path(str(sp_entry["path"]))
            if sp_path.is_file() and sp_entry.get("sha256"):
                attached_artifacts.append(
                    attach_artifact_idempotent(
                        ledger, sp_path, kind="other", producer="prism"
                    )
                )

    committed_measured_ids: list[str] = []
    committed_diagnostic_ids: list[str] = []
    prism_records_by_parent: dict[str, list[MeasurementRecord]] = {}
    resolved_prot_by_parent: dict[str, str | None] = {}
    resolved_cluster_by_parent: dict[str, str | None] = {}

    for m in all_measurements:
        pid = str(m["parent_id"])
        explicit_scope = dict(m.get("premise_scope") or {})
        inherited_scope = inherited_scope_by_parent.get(pid, {})
        prot_id = str(
            explicit_scope.get("protonation_state_id")
            or inherited_scope.get("protonation_state_id")
            or ""
        ).strip() or None
        pose_cluster = str(
            explicit_scope.get("pose_cluster")
            or inherited_scope.get("pose_cluster")
            or ""
        ).strip() or None
        receptor_id = str(
            explicit_scope.get("receptor_id")
            or inherited_scope.get("receptor_id")
            or "default"
        ).strip()
        structure_id = str(
            explicit_scope.get("structure_id")
            or inherited_scope.get("structure_id")
            or ""
        ).strip() or None

        if m["evidence_class"] == EVIDENCE_CLASS_MEASURED:
            if prot_id and resolved_prot_by_parent.get(pid) is None:
                resolved_prot_by_parent[pid] = prot_id
            if pose_cluster and resolved_cluster_by_parent.get(pid) is None:
                resolved_cluster_by_parent[pid] = pose_cluster

        meta = dict(m.get("metadata") or {})
        if not meta.get("artifact_sha256") and meta.get("summary_sha256"):
            meta["artifact_sha256"] = meta["summary_sha256"]

        is_falsified = pid in actionable and m["evidence_class"] == EVIDENCE_CLASS_MEASURED
        commit_scope: dict[str, Any] = {"receptor_id": receptor_id}
        if structure_id:
            commit_scope["structure_id"] = structure_id
        if is_falsified and auto_retire_falsified:
            if prot_id:
                meta["tested_protonation_state_id"] = prot_id
            if pose_cluster:
                meta["tested_pose_cluster"] = pose_cluster
        else:
            if prot_id:
                commit_scope["protonation_state_id"] = prot_id
            if pose_cluster:
                commit_scope["pose_cluster"] = pose_cluster

        if ledger is not None:
            if m["evidence_class"] == EVIDENCE_CLASS_MEASURED:
                rec = ledger.record_measurement(
                    parent_id=pid,
                    endpoint=str(m["endpoint"]),
                    value=m["value"],
                    evidence_class=EVIDENCE_CLASS_MEASURED,
                    source=str(m["source"]),
                    metadata=meta,
                    recorded_utc=str(m["recorded_utc"]),
                    premise_scope=commit_scope,
                    require_provenance=True,
                )
                committed_measured_ids.append(rec.record_id)
            else:
                meta["diagnostic_only"] = True
                rec = ledger.record_measurement(
                    parent_id=pid,
                    endpoint=str(m["endpoint"]),
                    value=m["value"],
                    evidence_class=EVIDENCE_CLASS_PREDICTED,
                    source=str(m["source"]),
                    metadata=meta,
                    recorded_utc=str(m["recorded_utc"]),
                    premise_scope=commit_scope,
                    require_provenance=False,
                )
                committed_diagnostic_ids.append(rec.record_id)
            prism_records_by_parent.setdefault(pid, []).append(rec)
        else:
            derived = MeasurementRecord.from_dict(
                {
                    **dict(m),
                    "metadata": meta,
                    "premise_scope": commit_scope,
                }
            )
            prism_records_by_parent.setdefault(pid, []).append(derived)

    falsification_events: list[dict[str, Any]] = []
    retired_premises: list[dict[str, Any]] = []
    falsified_hypotheses: list[dict[str, Any]] = []
    cascaded_hypothesis_ids: set[str] = set()
    excluded_parent_ids: set[str] = set()
    retired_protonation_state_ids: set[str] = set()
    retired_pose_clusters: set[str] = set()
    retired_premise_pairs_seen: set[tuple[str, str]] = set()

    for pid in sorted(actionable):
        codes, reasons = actionable[pid]
        ev_ids = [
            r.record_id for r in prism_records_by_parent.get(pid, [])
            if r.evidence_class == EVIDENCE_CLASS_MEASURED
        ]
        prot_id = resolved_prot_by_parent.get(pid)
        pose_cluster = resolved_cluster_by_parent.get(pid)
        excluded_parent_ids.add(pid)
        if _is_explicit_premise_id(prot_id):
            retired_protonation_state_ids.add(str(prot_id))
        if _is_explicit_premise_id(pose_cluster):
            retired_pose_clusters.add(str(pose_cluster))

        falsification_events.append(
            {
                "parent_id": pid,
                "codes": codes,
                "reasons": reasons,
                "evidence_record_ids": ev_ids,
                "protonation_state_id": prot_id,
                "pose_cluster": pose_cluster,
            }
        )

        if ledger is not None and auto_retire_falsified:
            reason_summary = f"PRISM physics falsification ({', '.join(codes)}): {'; '.join(reasons)}"
            hyp_id = f"hyp_pose_{pid}"
            existing_hyp = ledger.get_hypothesis(hyp_id)
            if existing_hyp is not None and existing_hyp.status != "falsified":
                f_res = ledger.falsify_hypothesis(
                    hyp_id,
                    falsifying_evidence_ids=ev_ids,
                    reason=reason_summary,
                )
                falsified_hypotheses.append(f_res)
                cascaded_hypothesis_ids.update(f_res["cascaded_hypothesis_ids"])

            if _is_explicit_premise_id(pose_cluster):
                p_val = str(pose_cluster)
                if ("pose_cluster", p_val) not in retired_premise_pairs_seen:
                    retired_premise_pairs_seen.add(("pose_cluster", p_val))
                    r_res = ledger.retire_premise(
                        "pose_cluster",
                        p_val,
                        reason=f"{pid}: {reason_summary}",
                    )
                    retired_premises.append(r_res)
                    cascaded_hypothesis_ids.update(r_res["cascaded_hypothesis_ids"])

            if _is_explicit_premise_id(prot_id):
                prot_val = str(prot_id)
                if ("protonation_state_id", prot_val) not in retired_premise_pairs_seen:
                    retired_premise_pairs_seen.add(("protonation_state_id", prot_val))
                    r_res = ledger.retire_premise(
                        "protonation_state_id",
                        prot_val,
                        reason=f"{pid}: {reason_summary}",
                    )
                    retired_premises.append(r_res)
                    cascaded_hypothesis_ids.update(r_res["cascaded_hypothesis_ids"])

    disagreement_resolutions: list[dict[str, Any]] = []
    if ledger is not None:
        for decision in decisions:
            if decision["direction"] == "review":
                continue
            pid = decision["parent_id"]
            priors = prior_by_parent.get(pid, [])
            if not priors:
                continue
            measured_prism = [
                r
                for r in prism_records_by_parent[pid]
                if r.evidence_class == EVIDENCE_CLASS_MEASURED
            ]
            if not measured_prism:
                continue

            is_falsified = pid in actionable
            prism_classified: list[tuple[MeasurementRecord, str]] = []
            for m_rec in measured_prism:
                cls_res = _classify_binding_favorability(
                    m_rec.endpoint,
                    m_rec.value,
                    evidence_class=EVIDENCE_CLASS_MEASURED,
                    is_falsified_pose=is_falsified,
                )
                if cls_res is not None:
                    prism_classified.append((m_rec, cls_res))
            if not prism_classified:
                continue

            prior_classified: list[tuple[MeasurementRecord, str]] = []
            for p_rec in priors:
                cls_res = _classify_binding_favorability(
                    p_rec.endpoint,
                    p_rec.value,
                    evidence_class=p_rec.evidence_class,
                    is_falsified_pose=False,
                )
                if cls_res is not None:
                    prior_classified.append((p_rec, cls_res))
            if not prior_classified:
                continue

            # Primary PRISM verdict (prefer FEP/free-energy endpoint over RMSD if both exist).
            prism_classified.sort(
                key=lambda item: (0 if "fep" in item[0].endpoint else 1, item[0].endpoint)
            )
            primary_prism, prism_fav = prism_classified[0]
            disagreeing_priors = [
                item for item in prior_classified if item[1] != prism_fav
            ]
            if not disagreeing_priors:
                continue

            signals: list[dict[str, Any]] = [
                {
                    "signal_id": primary_prism.record_id,
                    "metric": "binding_favorability_direction",
                    "value": 1 if prism_fav == "favorable" else -1,
                    "raw_endpoint": primary_prism.endpoint,
                    "raw_value": primary_prism.value,
                    "evidence_class": EVIDENCE_CLASS_MEASURED,
                    "converged": True,
                    "verified": True,
                    "raw_uncertainty": _to_float(primary_prism.metadata.get("uncertainty")),
                    "source": primary_prism.source,
                }
            ]
            for p_rec, direction in disagreeing_priors:
                signals.append(
                    {
                        "signal_id": p_rec.record_id,
                        "metric": "binding_favorability_direction",
                        "value": 1 if direction == "favorable" else -1,
                        "raw_endpoint": p_rec.endpoint,
                        "raw_value": p_rec.value,
                        "evidence_class": p_rec.evidence_class,
                        "converged": False,
                        "verified": bool(
                            p_rec.evidence_class == "literature"
                            and p_rec.metadata.get("publication_id")
                        ),
                        "raw_uncertainty": _to_float(p_rec.metadata.get("uncertainty")),
                        "source": p_rec.source,
                    }
                )
            resolution = resolve_disagreement(signals)
            disagreement_resolutions.append({"parent_id": pid, **resolution})

    all_codes = {code for codes, _ in actionable.values() for code in codes}
    validated_survivor_ids = [r["parent_id"] for r in decisions if r["direction"] == "positive"]

    validated_fep_winners = [
        r["parent_id"] for r in decisions if r["direction"] == "positive" and "FAVORABLE_FEP_DDG" in r["codes"]
    ]
    conserved_contact_residues: set[str] = set()
    water_bridge_residues: set[str] = set()
    for pid, recs in prism_records_by_parent.items():
        if pid not in validated_survivor_ids:
            continue
        for r in recs:
            if r.evidence_class != EVIDENCE_CLASS_MEASURED:
                continue
            meta = r.metadata if isinstance(r.metadata, Mapping) else {}
            for key in ("contact_residues", "hbond_residues", "conserved_contact_residues"):
                vals = meta.get(key)
                if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                    conserved_contact_residues.update(str(v).strip() for v in vals if str(v).strip())
            for key in ("water_bridge_residues", "pocket_water_residues"):
                vals = meta.get(key)
                if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                    water_bridge_residues.update(str(v).strip() for v in vals if str(v).strip())

    dmta_feedback: dict[str, Any] = {
        "schema": DMTA_FEEDBACK_SCHEMA,
        **feedback_fields(decisions),
        "auto_retire_falsified": auto_retire_falsified,
        "raw_falsifications": raw_falsifications,
        "falsified_count": len(falsification_events),
        "falsification_codes": sorted(all_codes),
        "falsification_events": falsification_events,
        "retired_premises": retired_premises,
        "falsified_hypotheses": falsified_hypotheses,
        "cascaded_hypothesis_ids": sorted(cascaded_hypothesis_ids),
        "disagreement_resolutions": disagreement_resolutions,
        "validated_survivor_ids": validated_survivor_ids,
        "validated_fep_winners": sorted(validated_fep_winners),
        "molcat_veto_gates": {
            "excluded_parent_ids": sorted(excluded_parent_ids),
            "retired_protonation_state_ids": sorted(retired_protonation_state_ids),
            "retired_pose_clusters": sorted(retired_pose_clusters),
            **screening_limits(all_codes, falsified_strains, has_measured),
            "conserved_contact_residues": sorted(conserved_contact_residues),
            "water_bridge_residues": sorted(water_bridge_residues),
            "require_explicit_3d_h": has_measured or bool(gen_report and gen_report.get("ok")),
        },
    }

    ledger_commit: dict[str, Any] | None = None
    if ledger is not None:
        if falsification_events or disagreement_resolutions:
            ledger.append_event(
                "dmta_falsification_feedback",
                {
                    "falsified_count": len(falsification_events),
                    "excluded_parent_ids": sorted(excluded_parent_ids),
                    "retired_protonation_state_ids": sorted(retired_protonation_state_ids),
                    "retired_pose_clusters": sorted(retired_pose_clusters),
                    "cascaded_hypothesis_ids": sorted(cascaded_hypothesis_ids),
                    "disagreement_count": len(disagreement_resolutions),
                },
            )
        ledger_commit = {
            "ledger_dir": str(ledger.root),
            "artifacts_attached": len(attached_artifacts),
            "artifact_ids": [a.artifact_id for a in attached_artifacts],
            "candidates_added": candidates_added,
            "measured_here_recorded": len(committed_measured_ids),
            "measured_here_ids": committed_measured_ids,
            "diagnostic_recorded": len(committed_diagnostic_ids),
            "diagnostic_ids": committed_diagnostic_ids,
            "retired_premise_count": len(retired_premises),
            "falsified_hypothesis_count": len(falsified_hypotheses),
            "cascaded_hypothesis_ids": sorted(cascaded_hypothesis_ids),
            "disagreement_count": len(disagreement_resolutions),
        }

    return dmta_feedback, ledger_commit


def build_prism_to_cat_handoff(
    *,
    generation_manifest: str | Path | None = None,
    summary_paths: Sequence[str | Path] = (),
    expected_summary_hashes: Mapping[Path, str] | None = None,
    models: Sequence[str] | None = None,
    only_pass: bool = False,
    strict: bool = False,
    ledger_dir: str | Path | None = None,
    auto_retire_falsified: bool = True,
) -> dict[str, Any]:
    """Validate PRISM generation outputs and/or convert PRISM MD/FEP summaries into measurements.

    When ``ledger_dir`` is provided, attaches provenance artifacts FIRST, commits
    VerMem-verified ``measured_here`` physics records (keeping non-converged/diagnostic
    records as ``predicted_model``), falsifies invalidated poses and premises with
    dependency cascades, resolves cross-class disagreements via ``resolve_disagreement``,
    and emits ``dmta_feedback`` (``md-dmta-feedback/1``) Round-2 MolCat veto gates.
    """
    if generation_manifest is None and not summary_paths:
        return {
            "schema": BRIDGE_SCHEMA,
            "ok": False,
            "generation": None,
            "measurements": [],
            "rejected_measurements": [],
            "dmta_feedback": None,
            "ledger_commit": None,
            "errors": [
                {
                    "code": "NO_INPUTS",
                    "message": "Provide --generation-manifest/--run-dir and/or --summary.",
                }
            ],
            "created_utc": utc_iso(),
        }

    errors: list[dict[str, Any]] = []
    gen_report: dict[str, Any] | None = None
    if generation_manifest is not None:
        gen_report = validate_prism_generation(
            generation_manifest,
            models=models,
            only_pass=only_pass,
        )
        errors.extend(gen_report.get("errors") or [])

    all_measurements: list[dict[str, Any]] = []
    all_rejected_meas: list[dict[str, Any]] = []
    summary_provenance: list[dict[str, Any]] = []

    for sp in summary_paths:
        sres = extract_prism_measurements(sp)
        if expected_summary_hashes is not None and (
            not sres["summary_sha256"]
            or expected_summary_hashes.get(Path(sres["summary_path"])) != sres["summary_sha256"]
        ):
            errors.append({"code": "SUMMARY_CHANGED", "message": "Summary changed after review"})
            continue
        summary_provenance.append(
            {
                "path": sres["summary_path"],
                "sha256": sres["summary_sha256"],
                "measurement_count": len(sres["measurements"]),
                "rejected_count": len(sres["rejected"]),
            }
        )
        errors.extend(sres.get("errors") or [])
        all_measurements.extend(sres["measurements"])
        all_rejected_meas.extend(sres["rejected"])

    gen_ok = True
    if gen_report is not None:
        gen_ok = bool(gen_report["ok"]) and (not strict or gen_report["rejected_count"] == 0)

    summary_ok = True
    if summary_paths:
        summary_ok = len(all_measurements) > 0 and len(all_rejected_meas) == 0

    dmta_feedback: dict[str, Any] | None = None
    ledger_commit: dict[str, Any] | None = None
    if not errors and gen_ok and summary_ok and (all_measurements or (gen_report is not None and gen_report.get("ok"))):
        dmta_feedback, ledger_commit = _synthesize_dmta_feedback_and_commit(
            ledger_dir=ledger_dir,
            auto_retire_falsified=auto_retire_falsified,
            gen_report=gen_report,
            summary_provenance=summary_provenance,
            all_measurements=all_measurements,
        )

    ok = len(errors) == 0 and gen_ok and summary_ok
    return {
        "schema": BRIDGE_SCHEMA,
        "ok": ok,
        "strict": strict,
        "generation": gen_report,
        "measurement_count": len(all_measurements),
        "measurements": all_measurements,
        "rejected_measurements": all_rejected_meas,
        "summary_provenance": summary_provenance,
        "dmta_feedback": dmta_feedback,
        "ledger_commit": ledger_commit,
        "errors": errors,
        "created_utc": utc_iso(),
    }
