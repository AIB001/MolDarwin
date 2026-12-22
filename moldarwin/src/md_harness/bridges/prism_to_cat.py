"""PRISM -> MolCat/Ledger bridge: enforce hydrogenated molecules_h/ candidates & normalize MD/FEP measurements."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from md_harness.ledger.models import MeasurementRecord, RetirementRecord, derive_retirement_id
from md_harness.ledger.store import WorkspaceLedger, resolve_ledger_dir
from md_harness.mmpbsa import score_input
from md_harness.physics_feedback import (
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
    topology_rejections,
)
from md_harness.verifier._pillar_cards import REPORT_SCHEMAS
from md_harness.verifier.critic import resolve_disagreement

from .cat_to_prism import (
    DEFAULT_MIN_Z_SPREAD,
    POSE_SCOPE_FIELDS,
    PoseKey,
    PoseScope,
    attach_artifact_idempotent,
    measurement_scope,
    parse_molblock,
    pose_fields,
    pose_retirement_keys,
    pose_scope,
    register_candidate_idempotent,
    registered_poses,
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
    "binding_stability_class", "l0_plus_passed", "topology_l0_audit", "physics_l0_plus_audit",
)

_NON_ENDPOINT_META_KEYS = frozenset(
    {
        *_QUALITY_FIELDS,
        "parent_id",
        "candidate_id",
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
        *POSE_SCOPE_FIELDS,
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
    manifest_hash: str | None = None

    def invalid(message: str, code: str = "INVALID_GENERATION_MANIFEST") -> dict[str, Any]:
        return {
            "ok": False,
            "manifest_path": str(manifest_path),
            "manifest_sha256": manifest_hash,
            "protein": None,
            "accepted_count": 0,
            "rejected_count": 0,
            "accepted": [],
            "rejected": [],
            "errors": [{"code": code, "message": message}],
        }

    if not manifest_path.is_file():
        return invalid(f"PRISM generation manifest not found: {manifest_path}", "NO_GENERATION_MANIFEST")
    try:
        raw = manifest_path.read_bytes()
        manifest_hash = sha256_bytes(raw)
        manifest = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError) as exc:
        return invalid(f"Cannot read PRISM generation manifest {manifest_path}: {exc}")

    model_results = manifest.get("models") if isinstance(manifest, Mapping) else None
    if not isinstance(model_results, Mapping) or not model_results:
        return invalid(f"{manifest_path} requires a nonempty 'models' mapping.")
    request = manifest.get("request", {})
    if not isinstance(request, Mapping) or request.get("dry_run", False) is not False:
        return invalid(f"Invalid or dry-run generation request in {manifest_path}")

    # PRISM v2 can finish below the requested sample count. Legacy manifests
    # used COMPLETED or omitted run and model statuses entirely.
    finished = ("SUCCEEDED", "PARTIAL", "COMPLETED")
    default_status = None if manifest.get("schema_version") == 2 else "COMPLETED"
    run_status = manifest.get("status", default_status)
    if run_status not in finished:
        return invalid(f"PRISM generation not completed: status={run_status!r}")

    wanted_models = {m.strip().lower() for m in models} if models else None
    run_root = manifest_path.parent
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for model_name, model_block in sorted(model_results.items()):
        if not model_name.strip() or not isinstance(model_block, Mapping):
            return invalid(f"Invalid PRISM model entry: {model_name!r}")
        if model_block.get("model", model_name) != model_name:
            return invalid(f"Model name does not match models.{model_name}.")
        candidates = model_block.get("candidates")
        if not isinstance(candidates, list):
            return invalid(f"Model {model_name!r} requires a 'candidates' list.")
        generated = model_block.get("generated", len(candidates))
        if type(generated) is not int or generated != len(candidates):
            return invalid(f"models.{model_name}.generated does not match the candidate list.")
        model_status = model_block.get("status", default_status)
        # A mixed run retains failed models, but they cannot supply candidates.
        if run_status == "PARTIAL" and model_status == "FAILED" and not candidates:
            continue
        if model_status not in finished or not candidates:
            return invalid(f"No completed results for model {model_name!r}: status={model_status!r}")
        for index, rec in enumerate(candidates):
            location = f"models.{model_name}.candidates[{index}]"
            if not isinstance(rec, Mapping):
                return invalid(f"{location} must be an object.")
            if rec.get("model", model_name) != model_name:
                return invalid(f"{location}.model does not match {model_name!r}.")
            cand_id = rec.get("candidate_id")
            if not isinstance(cand_id, str) or not cand_id.strip():
                return invalid(f"{location} requires a nonempty candidate_id.")
            status = rec.get("audit_status", "NOT_CHECKED")
            if not isinstance(status, str):
                return invalid(f"{location}.audit_status must be a string.")
            flags = rec.get("quality_flags", [])
            if not isinstance(flags, list) or not all(isinstance(flag, str) for flag in flags):
                return invalid(f"{location}.quality_flags must be a list of strings.")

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
            if hydro_raw is not None and not isinstance(hydro_raw, str):
                return invalid(f"{location}.hydrogenated_path must be a string or null.")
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

            try:
                source = (run_root / hydro_raw).resolve()
            except (OSError, RuntimeError, ValueError) as exc:
                return invalid(f"Invalid {location}.hydrogenated_path: {exc}")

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
                    "parent_id": cand_id,
                    "candidate_id": cand_id,
                    "model": model_name,
                    "path": str(source),
                    "sha256": sdf_hash,
                    "bytes": sdf_bytes,
                    "audit_status": status,
                    "heavy_atom_count": parsed.heavy_atom_count,
                    "hydrogen_count": parsed.hydrogen_count,
                    "z_spread": parsed.z_spread,
                    "canonical_smiles": str(rec.get("canonical_smiles") or ""),
                    "quality_flags": flags,
                }
            )

    total = len(accepted) + len(rejected)
    declared = manifest.get("candidate_count", total)
    if type(declared) is not int or declared != total:
        return invalid(f"candidate_count does not match the {total} generation candidates.")
    if not total:
        return invalid(f"No generation candidates in {manifest_path}")
    accepted.sort(key=lambda c: (c["model"], c["candidate_id"]))
    return {
        "ok": bool(accepted),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_hash,
        "protein": request.get("protein"),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "accepted": accepted,
        "rejected": rejected,
        "errors": [],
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
        if gate is False or (isinstance(gate, Mapping) and any(
            gate.get(k) is False for k in ("ok", "passed", "passed_gate")
        )):
            warnings.append("control_gate_passed=false")
            downgrade = True
            break
    network = source.get("fep_network")
    if isinstance(network, Mapping) and network.get("network_converged") is False and any(
        k.startswith("fep_") or k in ("ddg", "dg", "ddg_kcal_mol", "dg_kcal_mol", "delta_delta_g")
        for k in source if k != "fep_network"
    ):
        warnings.append("network_converged=false")
        downgrade = True
    for metric, (endpoint, errors, _) in PRISM_METRIC_MAP.items():
        if metric not in source or endpoint not in ("fep_ddg_kcal_mol", "fep_dg_kcal_mol"):
            continue
        error = next((source[k] for k in errors if source.get(k) is not None), None)
        if error is not None and (not _is_finite_number(error) or error < 0):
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
            "not_converged", "error", "incomplete", "running",
        }:
            warnings.append(f"status={status}")
            downgrade = True
            break

    hysteresis = _gate_number(
        source, ("fep_hysteresis_kcal_mol", "hysteresis_kcal_mol", "hysteresis")
    )
    if hysteresis is not None and abs(hysteresis) > FEP_HYSTERESIS_LIMIT_KCAL_MOL:
        warnings.append(
            f"fep_hysteresis_kcal_mol={hysteresis:g}>{FEP_HYSTERESIS_LIMIT_KCAL_MOL:g}"
        )
        downgrade = True

    overlap = _gate_number(
        source, ("phase_space_overlap", "min_phase_space_overlap", "lambda_overlap", "phase_overlap", "phase_space_overlaps")
    )
    if overlap is not None and overlap < MIN_PHASE_SPACE_OVERLAP:
        warnings.append(f"phase_space_overlap={overlap:g}<{MIN_PHASE_SPACE_OVERLAP:g}")
        downgrade = True

    if any(_coerce_falsey_flag(s.get("converged")) for s in sources):
        warnings.append("converged=false")
        downgrade = True

    for s in sources:
        reasons = topology_rejections(s)
        if reasons:
            warnings.extend(sorted(reasons))
            downgrade = True
        audit = s.get("physics_l0_plus_audit")
        if isinstance(audit, Mapping) and audit.get("passed") is False:
            warnings.append("physics_l0_plus_audit=failed")
            downgrade = True
    cycle = _gate_number(source, ("cycle_closure_error_kcal_mol", "max_cycle_closure_abs_kcal_mol"))
    if cycle is not None and abs(cycle) > 2.5:
        warnings.append("cycle_non_closure")
        downgrade = True

    rmsd = _gate_number(
        source, ("md_ligand_rmsd_angstrom", "ligand_rmsd_angstrom", "ligand_rmsd", "rmsd_angstrom")
    )
    if rmsd is None:
        rmsd_nm = _gate_number(source, ("md_ligand_rmsd_nm", "ligand_rmsd_nm", "rmsd_nm"))
        if rmsd_nm is not None:
            rmsd = 10.0 * rmsd_nm
    occupancy = _gate_number(source, ("md_contact_occupancy", "contact_occupancy"))
    protein_rmsd = _gate_number(source, ("md_protein_rmsd_angstrom", "protein_rmsd_angstrom"))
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
        "warnings": warnings,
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
        top_scope.update(pose_fields(data))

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
        row_scope.update(pose_fields(row))

        inherited = {**data, **top_meta} if isinstance(data, Mapping) else top_meta
        row_gates[idx] = _evaluate_convergence_gate(row, inherited)
        row_base_meta.pop("mmpbsa_score_input", None)
        score = score_input(row, inherited, row_gates[idx]["warnings"], file_hash)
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
            if row.get("unit") or row.get("units"):
                meta["unit"] = row.get("unit") or row.get("units")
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
            f"FEP time-split drift exceeds {FEP_HYSTERESIS_LIMIT_KCAL_MOL:g} kcal/mol"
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
) -> tuple[str, float] | None:
    """Classify a measurement into ('favorable'|'unfavorable', signed_kcal_equiv).

    Negative signed_kcal_equiv denotes favorable binding; positive denotes unfavorable.
    """
    val = _to_float(raw_value)
    if val is None:
        return None
    ep = endpoint.strip().lower()
    non_binding_tokens = (
        "mw",
        "molecular_weight",
        "clogp",
        "logp",
        "tpsa",
        "hbd",
        "hba",
        "rotatable",
        "strain",
        "simulation_ns",
        "protein_rmsd",
        "hysteresis",
        "phase_space",
        "overlap",
    )
    if any(tok in ep for tok in non_binding_tokens):
        return None

    if evidence_class == EVIDENCE_CLASS_MEASURED:
        if ep in {"fep_ddg_kcal_mol", "fep_dg_kcal_mol", "mmpbsa_kcal_mol", "mmgbsa_kcal_mol"}:
            if is_falsified_pose and val <= 0.0:
                # Kinetically trapped or unbound pose even if apparent energy looked negative.
                return ("unfavorable", round(abs(val) + 1.0, 4))
            return ("unfavorable", round(val, 4)) if val > 0.0 else ("favorable", round(val, 4))
        if ep in {"md_ligand_rmsd_angstrom", "md_ligand_rmsd_nm"}:
            rmsd_a = val * 10.0 if ep.endswith("_nm") else val
            if rmsd_a > POSE_UNBINDING_RMSD_ANGSTROM:
                return ("unfavorable", round(rmsd_a - POSE_UNBINDING_RMSD_ANGSTROM, 4))
            if is_falsified_pose:
                return ("unfavorable", 1.5)
            return ("favorable", round(rmsd_a - POSE_UNBINDING_RMSD_ANGSTROM, 4))
        return None

    # Prior literature or predicted_model signals.
    if any(
        tok in ep
        for tok in (
            "dock",
            "vina",
            "gnina",
            "ddg",
            "dg",
            "affinity_kcal",
            "free_energy",
            "binding_energy",
            "mmpbsa",
            "mmgbsa",
        )
    ) or (ep == "score" and val < 0.0):
        return ("favorable", round(val, 4)) if val < 0.0 else ("unfavorable", round(val, 4))

    if (
        ep in {"ic50_nm", "ki_nm", "kd_nm", "ec50_nm", "potency_nm", "value_nm", "activity_nm"}
        or (ep.endswith("_nm") and "rmsd" not in ep)
    ) and val > 0.0:
        # Free energy relative to a 10 uM (10,000 nM) activity threshold at 298.15 K.
        equiv = round(0.59248 * math.log(val / 10000.0), 4)
        return ("favorable", equiv) if equiv < 0.0 else ("unfavorable", equiv)

    if ep in {"pchembl_value", "pic50", "pki", "pkd", "pec50", "p_value"}:
        equiv = round(-1.36426 * (val - 5.0), 4)
        return ("favorable", equiv) if equiv < 0.0 else ("unfavorable", equiv)

    if ep in {"score", "boltz_score", "confidence", "p_bind", "binding_probability"}:
        if 0.0 <= val <= 1.0:
            equiv = round(-(val - 0.5) * 4.0, 4)
            return ("favorable", equiv) if equiv <= 0.0 else ("unfavorable", equiv)
        if val > 1.0:
            return ("favorable", round(-val, 4))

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


def _retire_pose_premise(
    ledger: WorkspaceLedger, key: str, value: str, scope: PoseScope, ids: list[str], reason: str,
) -> dict[str, Any]:
    """Retire only the matched records under the enclosing ledger batch lock."""
    # retire_premise(label, value) would invalidate every receptor forever. Use
    # the ledger's record-ID retirement path and a scope-qualified replay key.
    now = utc_iso()
    cascaded = ledger._cascade_hypotheses_unlocked(
        set(ids), cascade_status="gated", reason=reason, now_utc=now,
    )
    retirement = RetirementRecord(
        retirement_id=derive_retirement_id(key, value, reason, now),
        premise_key=key, premise_value=value, reason=reason, retired_utc=now,
        retired_measurement_ids=ids,
        cascaded_hypothesis_ids=[h.hypothesis_id for h in cascaded],
    )
    ledger._append_jsonl(ledger.retirements_path, retirement.to_dict())
    payload = {**retirement.to_dict(), "premise_scope": dict(scope)}
    ledger.append_event("premise_retired", payload)
    return {**payload, "retired_count": len(ids), "cascaded_count": len(cascaded)}


def _synthesize_dmta_feedback_and_commit(
    *,
    ledger: WorkspaceLedger | None,
    auto_retire_falsified: bool,
    gen_report: Mapping[str, Any] | None,
    summary_provenance: Sequence[Mapping[str, Any]],
    all_measurements: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    # The ledger's active view collapses different scopes of the same endpoint.
    # Filter materialized history before indexing or deriving any priors.
    history = ledger.list_measurements(view="all") if ledger else []
    poses = registered_poses(ledger, history) if ledger else {}
    retirements = ledger.list_retirements() if ledger else []
    scopes_by_parent: dict[str, list[PoseScope]] = {}
    for (pid, scope), hyp in poses.items():
        if hyp.status == "active":
            scopes_by_parent.setdefault(pid, []).append(scope)
    priors_by_pose: dict[PoseKey, list[MeasurementRecord]] = {}
    ids_by_scope: dict[PoseScope, list[str]] = {}
    for prior in history:
        if prior.is_retired or prior.metadata.get("diagnostic_only"):
            continue
        scope = measurement_scope(prior)
        ids_by_scope.setdefault(scope, []).append(prior.record_id)
        if prior.evidence_class in {"literature", "predicted_model"}:
            priors_by_pose.setdefault((prior.parent_id, scope), []).append(prior)

    by_pose: dict[PoseKey, list[dict[str, Any]]] = {}
    for m in all_measurements:
        pid = str(m["parent_id"])
        explicit = pose_fields(m.get("premise_scope") or {})
        # Inherit a single whole registration, never a patchwork of prior fields.
        matches = [s for s in scopes_by_parent.get(pid, ()) if explicit.items() <= dict(s).items()]
        scope = matches[0] if len(matches) == 1 else pose_scope(explicit)
        m["premise_scope"] = {**m.get("premise_scope", {}), **dict(scope)}
        keys = {**m["premise_scope"], **pose_retirement_keys(scope)}
        rejected = None
        if len(matches) > 1:
            rejected = "AMBIGUOUS_PREMISE_SCOPE"
        elif any(r.premise_key in keys and keys[r.premise_key] == r.premise_value for r in retirements):
            rejected = "RETIRED_PREMISE"
        if rejected:
            m["evidence_class"] = EVIDENCE_CLASS_PREDICTED
            m["metadata"].update(diagnostic_only=True, scope_rejection=rejected)
            m["metadata"].pop("mmpbsa_score_input", None)
        by_pose.setdefault((pid, scope), []).append(m)

    # Keep raw observations available for review. Recompute the decision using
    # only eligible rows, including when a parent has both good and failed runs.
    raw_falsifications: dict[str, dict[str, list[str]]] = {}
    actionable: dict[PoseKey, tuple[list[str], list[str]]] = {}
    decisions_by_pose = {}
    for key, rows in sorted(by_pose.items()):
        pid, scope = key
        codes, reasons = _detect_parent_falsifications(rows)
        if codes:
            raw = raw_falsifications.setdefault(pid, {"codes": [], "reasons": []})
            raw["codes"].extend(codes)
            raw["reasons"].extend(reasons)
        eligible = [m for m in rows if m["evidence_class"] == EVIDENCE_CLASS_MEASURED]
        codes, reasons = _detect_parent_falsifications(eligible)
        observations = [
            evidence_item(
                m["endpoint"], m["value"], m["source"], m["metadata"],
                m["evidence_class"] == EVIDENCE_CLASS_MEASURED,
            )
            for m in rows
        ]
        rejected = [m["metadata"]["scope_rejection"] for m in rows if m["metadata"].get("scope_rejection")]
        decision = candidate_feedback(pid, observations, codes, rejected=() if eligible else rejected)
        decision["premise_scope"] = dict(scope)
        decisions_by_pose[key] = decision
        if decision["direction"] == "negative":
            actionable[key] = (codes, reasons)

    attached_artifacts: list[Any] = []
    candidates_added = 0

    if ledger is not None:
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
    prism_records_by_pose: dict[PoseKey, list[MeasurementRecord]] = {}

    for m in all_measurements:
        pid = str(m["parent_id"])
        commit_scope = m["premise_scope"]
        key = (pid, pose_scope(commit_scope))

        meta = dict(m.get("metadata") or {})
        if not meta.get("artifact_sha256") and meta.get("summary_sha256"):
            meta["artifact_sha256"] = meta["summary_sha256"]

        measured = m["evidence_class"] == EVIDENCE_CLASS_MEASURED
        if key in actionable and measured and auto_retire_falsified:
            for label in ("protonation_state_id", "pose_cluster"):
                if label in commit_scope:
                    meta[f"tested_{label}"] = commit_scope[label]

        if ledger is not None:
            if not measured:
                meta["diagnostic_only"] = True
            rec = ledger.record_measurement(
                parent_id=pid,
                endpoint=str(m["endpoint"]),
                value=m["value"],
                evidence_class=m["evidence_class"],
                source=str(m["source"]),
                metadata=meta,
                recorded_utc=str(m["recorded_utc"]),
                premise_scope=commit_scope,
                require_provenance=measured,
            )
            (committed_measured_ids if measured else committed_diagnostic_ids).append(rec.record_id)
        else:
            rec = MeasurementRecord.from_dict({**m, "metadata": meta})
        prism_records_by_pose.setdefault(key, []).append(rec)

    falsification_events: list[dict[str, Any]] = []
    retired_premises: list[dict[str, Any]] = []
    falsified_hypotheses: list[dict[str, Any]] = []
    cascaded_hypothesis_ids: set[str] = set()
    excluded_parent_ids: set[str] = set()
    retired_protonation_state_ids: set[str] = set()
    retired_pose_clusters: set[str] = set()
    pending_retirements: dict[PoseScope, str] = {}

    for key, (codes, reasons) in actionable.items():
        pid, scope = key
        ev_ids = [
            r.record_id for r in prism_records_by_pose[key]
            if r.evidence_class == EVIDENCE_CLASS_MEASURED
        ]
        prot_id = dict(scope).get("protonation_state_id")
        pose_cluster = dict(scope).get("pose_cluster")
        excluded_parent_ids.add(pid)
        if _is_explicit_premise_id(prot_id):
            retired_protonation_state_ids.add(str(prot_id))
        if _is_explicit_premise_id(pose_cluster):
            retired_pose_clusters.add(str(pose_cluster))

        falsification_events.append(
            {
                "parent_id": pid,
                "premise_scope": dict(scope),
                "codes": codes,
                "reasons": reasons,
                "evidence_record_ids": ev_ids,
                "protonation_state_id": prot_id,
                "pose_cluster": pose_cluster,
            }
        )

        if ledger is not None and auto_retire_falsified:
            reason_summary = f"PRISM physics falsification ({', '.join(codes)}): {'; '.join(reasons)}"
            existing_hyp = poses.get(key)
            if existing_hyp is not None and existing_hyp.status == "active":
                f_res = ledger.falsify_hypothesis(
                    existing_hyp.hypothesis_id,
                    falsifying_evidence_ids=ev_ids,
                    reason=reason_summary,
                )
                falsified_hypotheses.append(f_res)
                cascaded_hypothesis_ids.update(f_res["cascaded_hypothesis_ids"])

            pending_retirements.setdefault(scope, f"{pid}: {reason_summary}")

    # Direct falsifications precede sibling cascades. Only retire the pre-run
    # snapshot, not the observations that disproved it.
    if ledger is not None:
        for scope, reason in pending_retirements.items():
            for label, value in pose_retirement_keys(scope).items():
                if not _is_explicit_premise_id(value):
                    continue
                r_res = _retire_pose_premise(ledger, label, value, scope, ids_by_scope.pop(scope, []), reason)
                retired_premises.append(r_res)
                cascaded_hypothesis_ids.update(r_res["cascaded_hypothesis_ids"])

    disagreement_resolutions: list[dict[str, Any]] = []
    if ledger is not None:
        for key, decision in decisions_by_pose.items():
            if decision["direction"] == "review":
                continue
            pid = decision["parent_id"]
            priors = priors_by_pose.get(key, [])
            if not priors:
                continue
            measured_prism = [
                r
                for r in prism_records_by_pose[key]
                if r.evidence_class == EVIDENCE_CLASS_MEASURED
            ]
            if not measured_prism:
                continue

            is_falsified = key in actionable
            prism_classified: list[tuple[MeasurementRecord, str, float]] = []
            for m_rec in measured_prism:
                cls_res = _classify_binding_favorability(
                    m_rec.endpoint,
                    m_rec.value,
                    evidence_class=EVIDENCE_CLASS_MEASURED,
                    is_falsified_pose=is_falsified,
                )
                if cls_res is not None:
                    prism_classified.append((m_rec, cls_res[0], cls_res[1]))
            if not prism_classified:
                continue

            prior_classified: list[tuple[MeasurementRecord, str, float]] = []
            for p_rec in priors:
                cls_res = _classify_binding_favorability(
                    p_rec.endpoint,
                    p_rec.value,
                    evidence_class=p_rec.evidence_class,
                    is_falsified_pose=False,
                )
                if cls_res is not None:
                    prior_classified.append((p_rec, cls_res[0], cls_res[1]))
            if not prior_classified:
                continue

            # Primary PRISM verdict (prefer FEP/free-energy endpoint over RMSD if both exist).
            prism_classified.sort(
                key=lambda item: (0 if "fep" in item[0].endpoint else 1, item[0].endpoint)
            )
            primary_prism, prism_fav, prism_equiv = prism_classified[0]
            disagreeing_priors = [
                item for item in prior_classified if item[1] != prism_fav
            ]
            if not disagreeing_priors:
                continue

            signals: list[dict[str, Any]] = [
                {
                    "signal_id": primary_prism.record_id,
                    "metric": "binding_favorability_kcal_equiv",
                    "value": prism_equiv,
                    "raw_endpoint": primary_prism.endpoint,
                    "raw_value": primary_prism.value,
                    "evidence_class": EVIDENCE_CLASS_MEASURED,
                    "converged": True,
                    "verified": True,
                    "uncertainty": _to_float(primary_prism.metadata.get("uncertainty")),
                    "source": primary_prism.source,
                }
            ]
            for p_rec, _, p_equiv in disagreeing_priors:
                signals.append(
                    {
                        "signal_id": p_rec.record_id,
                        "metric": "binding_favorability_kcal_equiv",
                        "value": p_equiv,
                        "raw_endpoint": p_rec.endpoint,
                        "raw_value": p_rec.value,
                        "evidence_class": p_rec.evidence_class,
                        "converged": False,
                        "verified": bool(
                            p_rec.evidence_class == "literature"
                            and p_rec.metadata.get("publication_id")
                        ),
                        "uncertainty": _to_float(p_rec.metadata.get("uncertainty")),
                        "source": p_rec.source,
                    }
                )
            resolution = resolve_disagreement(signals)
            disagreement_resolutions.append({"parent_id": pid, "premise_scope": dict(key[1]), **resolution})

    all_codes = {code for codes, _ in actionable.values() for code in codes}
    falsified_strains = [
        value for key in actionable for prior in priors_by_pose.get(key, ())
        if "strain" in prior.endpoint.lower() and (value := _to_float(prior.value)) is not None
    ]
    decisions = list(decisions_by_pose.values())
    # A flat campaign gate cannot encode different receptors or two poses of
    # one parent. Keep the scoped decisions but withhold cross-scope vetoes.
    decided = [key for key, row in decisions_by_pose.items() if row["direction"] != "review"]
    contexts = {
        tuple((k, v) for k, v in scope if k.startswith(("target", "structure", "receptor", "protocol")))
        for _, scope in decided
    }
    mixed = len(contexts) > 1 or len({pid for pid, _ in decided}) < len(decided)
    has_measured = bool(decided) and not mixed
    if mixed:
        excluded_parent_ids.clear()
        retired_protonation_state_ids.clear()
        retired_pose_clusters.clear()
    fields = feedback_fields(decisions)
    if mixed:
        fields["positive_parent_ids"] = []
        fields["review_parent_ids"] = sorted({r["parent_id"] for r in decisions})
    validated_survivor_ids = fields["positive_parent_ids"]

    validated_fep_winners = [
        r["parent_id"] for r in decisions
        if not mixed and r["direction"] == "positive" and "FAVORABLE_FEP_DDG" in r["codes"]
    ]
    conserved_contact_residues: set[str] = set()
    water_bridge_residues: set[str] = set()
    for pose, recs in prism_records_by_pose.items():
        if mixed or decisions_by_pose[pose]["direction"] != "positive":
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
        **fields,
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
            **screening_limits(set() if mixed else all_codes, falsified_strains, has_measured),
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
        ledger = WorkspaceLedger(resolve_ledger_dir(ledger_dir=ledger_dir)) if ledger_dir is not None else None
        with ledger.batch_write() if ledger else nullcontext():
            dmta_feedback, ledger_commit = _synthesize_dmta_feedback_and_commit(
                ledger=ledger,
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
