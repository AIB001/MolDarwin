"""Independent evidence auditor (Sauron), consensus challenger, and disagreement resolver.

This module implements three complementary verification surfaces:

* :func:`audit_deliverable_evidence` independently re-inspects a deliverable on
  disk (SHA-256, SDF geometry/hydrogens, SMILES, JSON/Python/CSV validity),
  cross-checks claimed metrics and artifacts against a :class:`WorkspaceLedger`
  and an optional immutable proxy JSONL log, optionally evaluates a compiled
  Graph-Structured Rubric (GSR), and emits a self-hashed
  ``md-evidence-receipt/1`` receipt.
* :func:`challenge_consensus` is the VeriHarness Consensus Challenger.  It
  emits exact ARBITER-style counterexamples for shortcut bias, literature
  amplification, non-converged physics, and contact-recall dilution.
* :func:`resolve_disagreement` preserves cross-class conflicts and ranks
  evidence strictly by physical fidelity instead of averaging incompatible
  evidence.

Pure Python 3.10+ stdlib only.
"""

from __future__ import annotations

import ast
import csv
import io
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from md_harness.guards.preflight import inspect_sdf_file, inspect_smiles
from md_harness.ledger.models import (
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
    utc_now_iso,
)
from md_harness.ledger.store import WorkspaceLedger, resolve_ledger_dir
from md_harness.verifier.gsr import evaluate_gsr_graph

EVIDENCE_RECEIPT_SCHEMA = "md-evidence-receipt/1"
CONSENSUS_CHALLENGE_SCHEMA = "md-consensus-challenge/1"
DISAGREEMENT_SCHEMA = "md-disagreement-resolution/1"

UNBACKED_CLAIM = "UNBACKED_CLAIM"
ARTIFACT_SHA256_MISMATCH = "ARTIFACT_SHA256_MISMATCH"
PROPERTY_SHORTCUT_BIAS = "PROPERTY_SHORTCUT_BIAS"
SINGLE_SOURCE_AMPLIFICATION = "SINGLE_SOURCE_AMPLIFICATION"
ASSAY_CONTEXT_CONFLICT = "ASSAY_CONTEXT_CONFLICT"
PAINS_AGGREGATOR_FLAG = "PAINS_AGGREGATOR_FLAG"
MISSING_CONVERGENCE_DIAGNOSTICS = "MISSING_CONVERGENCE_DIAGNOSTICS"
HYSTERESIS_EXCEEDED = "HYSTERESIS_EXCEEDED"
PHASE_SPACE_COLLAPSE = "PHASE_SPACE_COLLAPSE"
KINETIC_TRAP_RISK = "KINETIC_TRAP_RISK"
EXTRA_CONTACTS_PENALTY = "EXTRA_CONTACTS_PENALTY"

CONSENSUS_MODES: frozenset[str] = frozenset(
    {"docking_shortcut", "literature_consensus", "physics_convergence", "ensemble_contacts"}
)

_BIOCHEMICAL_TOKENS = frozenset(
    {
        "b",
        "biochemical",
        "enzymatic",
        "enzyme",
        "binding",
        "radioligand",
        "spr",
        "itc",
        "fp",
        "htrf",
        "tr-fret",
        "tr_fret",
        "kinome",
        "cell-free",
        "cell_free",
        "isolated",
        "recombinant",
        "protein",
        "kd",
        "ki",
    }
)
_CELLULAR_TOKENS = frozenset(
    {
        "f",
        "cellular",
        "cell",
        "cell-based",
        "cell_based",
        "phenotypic",
        "proliferation",
        "viability",
        "growth",
        "in_cell",
        "in-cell",
        "live_cell",
        "live-cell",
        "functional",
        "cytotoxicity",
        "reporter",
    }
)
_IN_VIVO_TOKENS = frozenset(
    {
        "a",
        "t",
        "in_vivo",
        "in-vivo",
        "invivo",
        "animal",
        "mouse",
        "rat",
        "xenograft",
        "organism",
        "pk",
        "pd",
    }
)

_CLAIM_CONTAINER_KEYS: tuple[str, ...] = (
    "claims",
    "measurements",
    "metrics",
    "reported_metrics",
    "evidence",
    "gsr_evidence",
)
_STRUCTURAL_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "parent_id",
        "candidate_id",
        "compound_id",
        "record_id",
        "artifact_id",
        "source",
        "evidence_class",
        "recorded_utc",
        "created_utc",
        "path",
        "artifact_path",
        "sha256",
        "artifact_sha256",
        "deliverable_sha256",
        "smiles",
        "artifacts",
        "artifact",
        "claims",
        "measurements",
        "metrics",
        "reported_metrics",
        "evidence",
        "gsr_evidence",
        "description",
        "name",
        "kind",
        "producer",
        "metadata",
        "premise_scope",
    }
)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _values_equal(left: Any, right: Any) -> bool:
    if _is_finite_number(left) and _is_finite_number(right):
        return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-12)
    return left == right


def _as_float(value: Any) -> float | None:
    if _is_finite_number(value):
        return float(value)
    if isinstance(value, str):
        try:
            parsed = float(value.strip())
        except ValueError:
            return None
        return parsed if math.isfinite(parsed) else None
    return None


def _defect(code: str, message: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"code": code, "message": message, "details": dict(details or {})}


def _counterexample(
    code: str,
    message: str,
    *,
    kind: str,
    record_ids: Sequence[str] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "kind": kind,
        "code": code,
        "message": message,
        "record_ids": [str(x) for x in (record_ids or [])],
    }
    out.update(extra)
    return out


def _sanitize_for_json(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(k): _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_sanitize_for_json(v) for v in value]
    return value


def _stable_unique(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[bytes] = set()
    out: list[dict[str, Any]] = []
    for item in items:
        try:
            key = canonical_json_bytes(_sanitize_for_json(item))
        except (TypeError, ValueError):
            key = repr(item).encode("utf-8")
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _lookup(
    record: Mapping[str, Any],
    keys: Sequence[str],
    *,
    nested_keys: Sequence[str] = ("descriptors", "properties", "features", "metrics"),
) -> tuple[str | None, Any]:
    """Return ``(matched_key, value)`` using direct, case-insensitive, then nested lookup."""
    for key in keys:
        if key in record:
            return key, record[key]
    lowered = {str(k).lower(): k for k in record}
    for key in keys:
        actual = lowered.get(key.lower())
        if actual is not None:
            return str(actual), record[actual]
    for nested_key in nested_keys:
        nested = record.get(nested_key)
        if isinstance(nested, Mapping):
            for key in keys:
                if key in nested:
                    return key, nested[key]
            nested_lowered = {str(k).lower(): k for k in nested}
            for key in keys:
                actual = nested_lowered.get(key.lower())
                if actual is not None:
                    return str(actual), nested[actual]
    return None, None


def _record_id(record: Mapping[str, Any], index: int) -> str:
    for key in (
        "record_id",
        "id",
        "candidate_id",
        "compound_id",
        "parent_id",
        "label",
        "smiles",
    ):
        value = record.get(key)
        if isinstance(value, (str, int, float)) and str(value).strip():
            return str(value).strip()
    return f"record_{index}"


def _inspect_deliverable_file(
    path: Path, *, required_3d_h: bool
) -> tuple[dict[str, Any], list[dict[str, Any]], Any]:
    """Independently inspect a deliverable file; return (info, defects, parsed_payload)."""
    suffix = path.suffix.lower()
    info: dict[str, Any] = {
        "path": str(path),
        "exists": False,
        "is_file": False,
        "size_bytes": None,
        "sha256": None,
        "format": suffix.lstrip(".") or "unknown",
    }
    defects: list[dict[str, Any]] = []

    if not path.exists():
        defects.append(
            _defect(
                "MISSING_DELIVERABLE",
                f"Declared deliverable does not exist: {path}",
                {"path": str(path)},
            )
        )
        return info, defects, None
    if not path.is_file():
        defects.append(
            _defect(
                "MISSING_DELIVERABLE",
                f"Declared deliverable is not a regular file: {path}",
                {"path": str(path)},
            )
        )
        return info, defects, None

    info["exists"] = True
    info["is_file"] = True
    try:
        info["size_bytes"] = path.stat().st_size
    except OSError as exc:
        defects.append(
            _defect(
                "MALFORMED_DELIVERABLE",
                f"Cannot stat deliverable {path}: {exc}",
                {"path": str(path)},
            )
        )
        return info, defects, None

    if info["size_bytes"] == 0:
        defects.append(
            _defect(
                "EMPTY_DELIVERABLE",
                f"Declared deliverable is empty (0 bytes): {path}",
                {"path": str(path)},
            )
        )
        return info, defects, None

    try:
        info["sha256"] = sha256_file(path)
    except OSError as exc:
        defects.append(
            _defect(
                "MALFORMED_DELIVERABLE",
                f"Cannot hash deliverable {path}: {exc}",
                {"path": str(path)},
            )
        )

    if suffix in {".sdf", ".mol"}:
        inspection = inspect_sdf_file(path)
        info["sdf"] = inspection.to_dict()
        if not inspection.ok:
            defects.append(
                _defect(
                    "MALFORMED_DELIVERABLE",
                    f"Deliverable SDF/MOL failed inspection ({path.name}): "
                    + "; ".join(inspection.errors),
                    {"path": str(path), **inspection.to_dict()},
                )
            )
        if required_3d_h:
            if inspection.is_flat_2d:
                defects.append(
                    _defect(
                        "SDF_NOT_3D",
                        f"Deliverable SDF/MOL is flat 2D but 3D geometry is required: {path}",
                        {"path": str(path), "is_flat_2d": True},
                    )
                )
            if not inspection.has_explicit_hydrogens:
                defects.append(
                    _defect(
                        "SDF_MISSING_EXPLICIT_HYDROGENS",
                        f"Deliverable SDF/MOL lacks explicit hydrogens: {path}",
                        {
                            "path": str(path),
                            "explicit_h_count": inspection.explicit_h_count,
                        },
                    )
                )
        return info, defects, None

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        defects.append(
            _defect(
                "MALFORMED_DELIVERABLE",
                f"Cannot read deliverable {path}: {exc}",
                {"path": str(path)},
            )
        )
        return info, defects, None

    if not text.strip():
        defects.append(
            _defect(
                "EMPTY_DELIVERABLE",
                f"Deliverable contains only whitespace: {path}",
                {"path": str(path)},
            )
        )
        return info, defects, None

    payload: Any = None
    if suffix == ".json":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            defects.append(
                _defect(
                    "MALFORMED_DELIVERABLE",
                    f"Deliverable JSON is malformed ({path.name}): {exc}",
                    {"path": str(path), "line": exc.lineno, "column": exc.colno},
                )
            )
            return info, defects, None
        if payload in ({}, [], None, ""):
            defects.append(
                _defect(
                    "EMPTY_DELIVERABLE",
                    f"Deliverable JSON payload is empty: {path}",
                    {"path": str(path)},
                )
            )
        return info, defects, payload

    if suffix == ".py":
        try:
            ast.parse(text, filename=str(path))
        except SyntaxError as exc:
            defects.append(
                _defect(
                    "MALFORMED_DELIVERABLE",
                    f"Deliverable Python file has a syntax error ({path.name}): "
                    f"{exc.msg} (line {exc.lineno})",
                    {"path": str(path), "line": exc.lineno, "offset": exc.offset},
                )
            )
        return info, defects, payload

    if suffix == ".csv":
        try:
            rows = [
                row
                for row in csv.reader(io.StringIO(text), strict=True)
                if any(cell.strip() for cell in row)
            ]
        except csv.Error as exc:
            defects.append(
                _defect(
                    "MALFORMED_DELIVERABLE",
                    f"Deliverable CSV is malformed ({path.name}): {exc}",
                    {"path": str(path)},
                )
            )
            return info, defects, None
        if not rows:
            defects.append(
                _defect(
                    "EMPTY_DELIVERABLE",
                    f"Deliverable CSV contains no data rows: {path}",
                    {"path": str(path)},
                )
            )
            return info, defects, None
        width = len(rows[0])
        if any(len(row) != width for row in rows[1:]):
            defects.append(
                _defect(
                    "MALFORMED_DELIVERABLE",
                    f"Deliverable CSV has inconsistent column counts ({path.name})",
                    {"path": str(path), "header_width": width},
                )
            )
        header = [cell.strip() for cell in rows[0]]
        csv_claims: list[dict[str, Any]] = []
        for row in rows[1:]:
            item = {header[i] if i < len(header) else f"col_{i}": cell for i, cell in enumerate(row)}
            csv_claims.append(item)
        payload = {"claims": csv_claims}
        return info, defects, payload

    if suffix in {".smi", ".smiles"}:
        first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
        token = first_line.split()[0] if first_line else ""
        ok_smiles, error = inspect_smiles(token)
        info["smiles"] = token
        if not ok_smiles:
            defects.append(
                _defect(
                    "INVALID_SMILES",
                    f"Deliverable SMILES is malformed ({path.name}): {error}",
                    {"path": str(path), "smiles": token},
                )
            )
    return info, defects, payload


def _coerce_claim(
    item: Any,
    *,
    container_key: str | None = None,
    source: str,
) -> dict[str, Any] | None:
    if isinstance(item, Mapping):
        endpoint = None
        for key in ("endpoint", "metric", "property", "name", "key"):
            raw = item.get(key)
            if isinstance(raw, str) and raw.strip():
                endpoint = raw.strip()
                break
        value_present = False
        value: Any = None
        for key in ("value", "claimed_value", "reported_value", "result", "estimate", "mean"):
            if key in item:
                value = item[key]
                value_present = True
                break
        if endpoint is None and value_present:
            scalar_keys = [
                str(k)
                for k, v in item.items()
                if str(k) not in _STRUCTURAL_KEYS and _is_finite_number(v)
            ]
            if len(scalar_keys) == 1:
                endpoint = scalar_keys[0]
                value = item[scalar_keys[0]]
        if endpoint is None:
            scalar_keys = [
                str(k)
                for k, v in item.items()
                if str(k) not in _STRUCTURAL_KEYS and _is_finite_number(v)
            ]
            if len(scalar_keys) == 1:
                endpoint = scalar_keys[0]
                value = item[scalar_keys[0]]
                value_present = True
        if endpoint is None:
            return None
        claim: dict[str, Any] = {
            "endpoint": endpoint,
            "value": value if value_present else None,
            "has_value": value_present,
            "source": source,
        }
        for key in (
            "parent_id",
            "candidate_id",
            "compound_id",
            "record_id",
            "evidence_class",
            "source_name",
            "unit",
        ):
            raw = item.get(key)
            if raw is not None:
                claim[key] = raw
        if "source" in item and isinstance(item["source"], str):
            claim["source_name"] = item["source"]
        return claim

    if container_key is not None and _is_finite_number(item):
        return {
            "endpoint": str(container_key),
            "value": item,
            "has_value": True,
            "source": source,
        }
    return None


def _normalize_claims(payload: Any) -> list[dict[str, Any]]:
    claims: list[dict[str, Any]] = []

    if isinstance(payload, list):
        for item in payload:
            claim = _coerce_claim(item, source="deliverable_list")
            if claim is not None:
                claims.append(claim)
        return _dedupe_claims(claims)

    if not isinstance(payload, Mapping):
        return []

    explicit_container = False
    for container_key in _CLAIM_CONTAINER_KEYS:
        if container_key not in payload:
            continue
        container = payload[container_key]
        if isinstance(container, list):
            explicit_container = True
            for item in container:
                claim = _coerce_claim(item, source=f"deliverable.{container_key}")
                if claim is not None:
                    claims.append(claim)
        elif isinstance(container, Mapping):
            explicit_container = True
            for key, value in container.items():
                if isinstance(value, Mapping) and any(
                    k in value
                    for k in ("value", "claimed_value", "reported_value", "result", "estimate")
                ):
                    merged = dict(value)
                    merged.setdefault("endpoint", key)
                    claim = _coerce_claim(merged, source=f"deliverable.{container_key}")
                else:
                    claim = _coerce_claim(
                        value,
                        container_key=key,
                        source=f"deliverable.{container_key}",
                    )
                if claim is not None:
                    claims.append(claim)
        elif _is_finite_number(container):
            explicit_container = True
            claim = _coerce_claim(
                container,
                container_key=container_key,
                source=f"deliverable.{container_key}",
            )
            if claim is not None:
                claims.append(claim)

    if not explicit_container:
        for key, value in payload.items():
            if key in _STRUCTURAL_KEYS or not _is_finite_number(value):
                continue
            claims.append(
                {
                    "endpoint": str(key),
                    "value": value,
                    "has_value": True,
                    "source": "deliverable_top_level",
                }
            )
    return _dedupe_claims(claims)


def _dedupe_claims(claims: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for claim in claims:
        key = canonical_json_bytes(_sanitize_for_json(claim)).decode("utf-8")
        if key in seen:
            continue
        seen.add(key)
        out.append(claim)
    return out


def _resolve_artifact_path(
    raw: str,
    *,
    deliverable_path: Path,
    workspace: Path | None,
) -> Path:
    candidate = Path(raw).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    beside_deliverable = (deliverable_path.parent / candidate).resolve()
    if beside_deliverable.exists():
        return beside_deliverable
    if workspace is not None:
        in_workspace = (workspace / candidate).resolve()
        if in_workspace.exists():
            return in_workspace
    return beside_deliverable


def _extract_artifacts(
    payload: Any,
    *,
    deliverable_path: Path,
    workspace: Path | None,
) -> list[dict[str, Any]]:
    if not isinstance(payload, Mapping):
        return []
    raw_artifacts: list[Any] = []
    if isinstance(payload.get("artifacts"), list):
        raw_artifacts.extend(payload["artifacts"])
    elif isinstance(payload.get("artifacts"), Mapping):
        for path_key, value in payload["artifacts"].items():
            if isinstance(value, Mapping):
                merged = dict(value)
                merged.setdefault("path", path_key)
                raw_artifacts.append(merged)
            else:
                raw_artifacts.append({"path": path_key, "sha256": value})
    if payload.get("artifact") is not None:
        raw_artifacts.append(payload["artifact"])

    out: list[dict[str, Any]] = []
    for raw in raw_artifacts:
        if isinstance(raw, str):
            item = {"path": raw}
        elif isinstance(raw, Mapping):
            item = dict(raw)
        else:
            continue
        raw_path = item.get("path") or item.get("artifact_path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            continue
        resolved = _resolve_artifact_path(
            raw_path.strip(), deliverable_path=deliverable_path, workspace=workspace
        )
        claimed_sha = item.get("sha256") or item.get("artifact_sha256")
        out.append(
            {
                "path": resolved,
                "raw_path": raw_path,
                "claimed_sha256": str(claimed_sha).strip().lower()
                if isinstance(claimed_sha, str)
                else None,
                "kind": item.get("kind"),
                "artifact_id": item.get("artifact_id"),
            }
        )
    return out


def _claimed_deliverable_sha(payload: Any) -> str | None:
    if not isinstance(payload, Mapping):
        return None
    for key in ("sha256", "artifact_sha256", "deliverable_sha256"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    return None


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    entries: list[dict[str, Any]] = []
    errors: list[str] = []
    if not path.is_file():
        return entries, [f"file does not exist: {path}"]
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return entries, [f"unreadable file {path}: {exc}"]
    for lineno, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            item = json.loads(stripped)
        except json.JSONDecodeError as exc:
            errors.append(f"line {lineno}: {exc}")
            continue
        if not isinstance(item, dict):
            errors.append(f"line {lineno}: expected JSON object")
            continue
        entries.append(item)
    return entries, errors


def _verify_proxy_chain(entries: Sequence[Mapping[str, Any]]) -> tuple[bool | None, list[dict[str, Any]]]:
    """Verify an optional ``entry_sha256``/``prev_sha256`` hash chain in a proxy log."""
    checked = any("entry_sha256" in entry or "prev_sha256" in entry for entry in entries)
    if not checked:
        return None, []

    problems: list[dict[str, Any]] = []
    previous_hash: str | None = None
    for index, entry in enumerate(entries):
        entry_hash = entry.get("entry_sha256")
        body = {key: value for key, value in entry.items() if key != "entry_sha256"}
        try:
            computed = sha256_bytes(canonical_json_bytes(_sanitize_for_json(body)))
        except (TypeError, ValueError) as exc:
            problems.append({"index": index, "reason": "unhasheable_entry", "error": str(exc)})
            continue
        if entry_hash is not None:
            if not isinstance(entry_hash, str) or entry_hash.lower() != computed:
                problems.append(
                    {
                        "index": index,
                        "reason": "entry_sha256_mismatch",
                        "expected": computed,
                        "observed": entry_hash,
                    }
                )
            previous_hash = str(entry_hash).lower()
        else:
            previous_hash = computed
        if "prev_sha256" in entry:
            raw_prev = entry.get("prev_sha256")
            if index == 0:
                if raw_prev not in (None, "", "0" * 64):
                    problems.append(
                        {
                            "index": index,
                            "reason": "unexpected_genesis_prev_sha256",
                            "observed": raw_prev,
                        }
                    )
            elif raw_prev != previous_hash:
                problems.append(
                    {
                        "index": index,
                        "reason": "prev_sha256_mismatch",
                        "expected": previous_hash,
                        "observed": raw_prev,
                    }
                )
    return not problems, problems


def _normalize_proxy_measurements(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    measurements: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        candidates: list[Mapping[str, Any]] = [entry]
        for nested_key in ("result", "response", "payload", "data", "measurement"):
            nested = entry.get(nested_key)
            if isinstance(nested, Mapping):
                candidates.append(nested)
        for candidate in candidates:
            endpoint_key, endpoint = _lookup(
                candidate,
                ("endpoint", "metric", "property"),
                nested_keys=("result", "response", "payload", "data", "measurement"),
            )
            if not isinstance(endpoint, str) or not endpoint.strip():
                continue
            value_key, value = _lookup(
                candidate,
                ("value", "measured_value", "result_value", "estimate", "mean"),
                nested_keys=("result", "response", "payload", "data", "measurement"),
            )
            if value_key is None:
                continue
            parent_key, parent_id = _lookup(
                candidate,
                ("parent_id", "candidate_id", "compound_id"),
                nested_keys=("request", "payload", "data"),
            )
            record_key, record_id = _lookup(
                candidate,
                ("record_id",),
                nested_keys=("request", "payload", "data"),
            )
            measurements.append(
                {
                    "proxy_index": index,
                    "endpoint": endpoint.strip(),
                    "value": value,
                    "parent_id": parent_id if isinstance(parent_id, str) else None,
                    "record_id": record_id if isinstance(record_id, str) else None,
                }
            )
            _ = parent_key, record_key
    return measurements


def _build_gsr_evidence(payload: Any, claims: Sequence[dict[str, Any]]) -> dict[str, Any]:
    evidence: dict[str, Any] = {}
    if isinstance(payload, Mapping):
        for key in ("evidence", "gsr_evidence"):
            nested = payload.get(key)
            if isinstance(nested, Mapping):
                evidence.update(nested)
        for key, value in payload.items():
            if key in _STRUCTURAL_KEYS:
                continue
            if _is_finite_number(value):
                evidence.setdefault(str(key), value)
    for claim in claims:
        endpoint = claim.get("endpoint")
        if not isinstance(endpoint, str) or not claim.get("has_value"):
            continue
        evidence.setdefault(endpoint, claim.get("value"))
    return evidence


def _match_measurements(
    measurements: Sequence[Any],
    claim: Mapping[str, Any],
) -> list[Any]:
    endpoint = claim.get("endpoint")
    parent_id = claim.get("parent_id") or claim.get("candidate_id") or claim.get("compound_id")
    record_id = claim.get("record_id")
    evidence_class = claim.get("evidence_class")
    source_name = claim.get("source_name")
    matches: list[Any] = []
    for record in measurements:
        if record.endpoint != endpoint:
            continue
        if isinstance(parent_id, str) and record.parent_id != parent_id:
            continue
        if isinstance(record_id, str) and record.record_id != record_id:
            continue
        if isinstance(evidence_class, str) and record.evidence_class != evidence_class:
            continue
        if isinstance(source_name, str) and record.source != source_name:
            continue
        matches.append(record)
    return matches


def _match_proxy(
    proxy_measurements: Sequence[Mapping[str, Any]],
    claim: Mapping[str, Any],
) -> list[Mapping[str, Any]]:
    endpoint = claim.get("endpoint")
    parent_id = claim.get("parent_id") or claim.get("candidate_id") or claim.get("compound_id")
    record_id = claim.get("record_id")
    matches: list[Mapping[str, Any]] = []
    for record in proxy_measurements:
        if record.get("endpoint") != endpoint:
            continue
        if isinstance(parent_id, str) and record.get("parent_id") not in (None, parent_id):
            continue
        if isinstance(record_id, str) and record.get("record_id") not in (None, record_id):
            continue
        matches.append(record)
    return matches


def _ledger_artifact_path(artifact: Any, ledger_dir: Path | None) -> Path:
    path = Path(artifact.path).expanduser()
    if path.is_absolute():
        return path.resolve()
    if ledger_dir is not None:
        return (ledger_dir / path).resolve()
    return path.resolve()


def _check_artifact(
    *,
    path: Path,
    expected_sha256: str | None,
    source: str,
    kind: str | None = None,
    artifact_id: str | None = None,
    claimed_sha256: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    defects: list[dict[str, Any]] = []
    record: dict[str, Any] = {
        "path": str(path),
        "kind": kind,
        "source": source,
        "artifact_id": artifact_id,
        "expected_sha256": expected_sha256,
        "claimed_sha256": claimed_sha256,
        "actual_sha256": None,
        "ok": False,
        "reason": None,
    }

    if not path.is_file():
        record["reason"] = "missing"
        defects.append(
            _defect(
                ARTIFACT_SHA256_MISMATCH,
                f"Artifact recorded/claimed on disk is missing: {path}",
                {
                    "path": str(path),
                    "expected_sha256": expected_sha256,
                    "source": source,
                    "reason": "missing",
                },
            )
        )
        return record, defects

    try:
        actual = sha256_file(path)
    except OSError as exc:
        record["reason"] = "unreadable"
        defects.append(
            _defect(
                ARTIFACT_SHA256_MISMATCH,
                f"Artifact cannot be hashed: {path}: {exc}",
                {"path": str(path), "expected_sha256": expected_sha256, "source": source},
            )
        )
        return record, defects

    record["actual_sha256"] = actual
    expected_norm = expected_sha256.lower() if isinstance(expected_sha256, str) else None
    if expected_norm is not None and actual.lower() != expected_norm:
        record["reason"] = "sha256_mismatch"
        defects.append(
            _defect(
                ARTIFACT_SHA256_MISMATCH,
                f"Artifact SHA-256 disagrees with ledger/claim: {path}",
                {
                    "path": str(path),
                    "expected_sha256": expected_norm,
                    "actual_sha256": actual,
                    "source": source,
                },
            )
        )
        return record, defects

    record["ok"] = True
    record["reason"] = "ok"
    return record, defects


def audit_deliverable_evidence(
    deliverable_path: str | Path,
    *,
    workspace: str | Path | None = None,
    ledger_dir: str | Path | None = None,
    proxy_log_path: str | Path | None = None,
    gsr_graph: dict[str, Any] | None = None,
    required_3d_h: bool = False,
) -> dict[str, Any]:
    """Independently audit a deliverable and emit a self-hashed evidence receipt.

    The auditor never trusts claims embedded in the deliverable.  It re-hashes
    files, re-parses structures, and cross-checks every claimed metric and
    artifact against the ledger and optional proxy log.  Any disagreement is
    reported as ``UNBACKED_CLAIM`` or ``ARTIFACT_SHA256_MISMATCH``.
    """
    deliverable = Path(deliverable_path).expanduser()
    workspace_path = Path(workspace).expanduser().resolve() if workspace is not None else None

    defects: list[dict[str, Any]] = []
    counterexamples: list[dict[str, Any]] = []
    checked_artifacts: list[dict[str, Any]] = []
    checked_claims: list[dict[str, Any]] = []

    info, inspection_defects, payload = _inspect_deliverable_file(
        deliverable, required_3d_h=required_3d_h
    )
    defects.extend(inspection_defects)

    claims = _normalize_claims(payload)
    declared_artifacts = _extract_artifacts(
        payload, deliverable_path=deliverable, workspace=workspace_path
    )

    # The deliverable's own claimed digest must match the bytes independently hashed here.
    claimed_deliverable_sha = _claimed_deliverable_sha(payload)
    if claimed_deliverable_sha is not None and info.get("sha256") is not None:
        if str(info["sha256"]).lower() != claimed_deliverable_sha:
            defects.append(
                _defect(
                    ARTIFACT_SHA256_MISMATCH,
                    f"Deliverable self-claimed SHA-256 disagrees with disk: {deliverable}",
                    {
                        "path": str(deliverable),
                        "expected_sha256": claimed_deliverable_sha,
                        "actual_sha256": info["sha256"],
                        "source": "deliverable_self",
                    },
                )
            )
            checked_artifacts.append(
                {
                    "path": str(deliverable),
                    "kind": "deliverable",
                    "source": "deliverable_self",
                    "expected_sha256": claimed_deliverable_sha,
                    "actual_sha256": info["sha256"],
                    "ok": False,
                    "reason": "sha256_mismatch",
                }
            )

    # Resolve ledger and proxy inputs.
    ledger: WorkspaceLedger | None = None
    ledger_path: Path | None = None
    if ledger_dir is not None:
        ledger_path = Path(ledger_dir).expanduser().resolve()
    elif workspace_path is not None:
        ledger_path = resolve_ledger_dir(workspace=workspace_path)
    if ledger_path is not None:
        ledger = WorkspaceLedger(ledger_path)

    measurements: list[Any] = []
    artifacts: list[Any] = []
    ledger_error: str | None = None
    if ledger is not None:
        try:
            measurements = ledger.list_measurements(view="all")
            artifacts = ledger.list_artifacts()
        except (OSError, ValueError, KeyError) as exc:
            ledger_error = str(exc)
            defects.append(
                _defect(
                    "MALFORMED_LEDGER",
                    f"Cannot read workspace ledger at {ledger_path}: {exc}",
                    {"ledger_dir": str(ledger_path)},
                )
            )

    # Proxy log: parse, verify optional hash chain, and extract measurement entries.
    proxy_info: dict[str, Any] = {
        "path": str(proxy_log_path) if proxy_log_path is not None else None,
        "present": False,
        "sha256": None,
        "entry_count": 0,
        "chain_checked": False,
        "chain_ok": None,
    }
    proxy_measurements: list[dict[str, Any]] = []
    if proxy_log_path is not None:
        proxy_path = Path(proxy_log_path).expanduser()
        if not proxy_path.is_file():
            defects.append(
                _defect(
                    "MISSING_PROXY_LOG",
                    f"Proxy log does not exist: {proxy_path}",
                    {"path": str(proxy_path)},
                )
            )
        else:
            proxy_info["present"] = True
            try:
                proxy_info["sha256"] = sha256_file(proxy_path)
            except OSError as exc:
                defects.append(
                    _defect(
                        "MALFORMED_PROXY_LOG",
                        f"Cannot hash proxy log {proxy_path}: {exc}",
                        {"path": str(proxy_path)},
                    )
                )
            entries, errors = _read_jsonl(proxy_path)
            proxy_info["entry_count"] = len(entries)
            if errors:
                defects.append(
                    _defect(
                        "MALFORMED_PROXY_LOG",
                        f"Proxy log contains malformed JSONL: {proxy_path}",
                        {"path": str(proxy_path), "errors": errors[:20]},
                    )
                )
            chain_ok, chain_problems = _verify_proxy_chain(entries)
            proxy_info["chain_checked"] = chain_ok is not None
            proxy_info["chain_ok"] = chain_ok
            if chain_problems:
                defects.append(
                    _defect(
                        "PROXY_LOG_TAMPERED",
                        f"Proxy log hash chain is broken: {proxy_path}",
                        {"path": str(proxy_path), "problems": chain_problems[:20]},
                    )
                )
            proxy_measurements = _normalize_proxy_measurements(entries)

    # Cross-check every claimed metric against ledger measurements and the proxy log.
    for claim in claims:
        record: dict[str, Any] = {
            "endpoint": claim.get("endpoint"),
            "claimed_value": claim.get("value"),
            "has_value": bool(claim.get("has_value")),
            "source": claim.get("source"),
            "status": "not_checked",
            "ledger_record_ids": [],
            "proxy_indices": [],
        }
        if not claim.get("has_value"):
            checked_claims.append(record)
            continue

        ledger_matches = _match_measurements(measurements, claim)
        record["ledger_record_ids"] = [m.record_id for m in ledger_matches]
        proxy_matches = _match_proxy(proxy_measurements, claim)
        record["proxy_indices"] = [m.get("proxy_index") for m in proxy_matches]

        ledger_equal = any(_values_equal(m.value, claim.get("value")) for m in ledger_matches)
        proxy_equal = any(_values_equal(m.get("value"), claim.get("value")) for m in proxy_matches)
        ledger_conflict = bool(ledger_matches) and not ledger_equal
        proxy_conflict = bool(proxy_matches) and not proxy_equal

        if ledger_conflict or proxy_conflict:
            record["status"] = "unbacked"
            observed_ledger = [
                {"record_id": m.record_id, "value": m.value, "evidence_class": m.evidence_class}
                for m in ledger_matches
            ]
            observed_proxy = [
                {"proxy_index": m.get("proxy_index"), "value": m.get("value")}
                for m in proxy_matches
            ]
            defects.append(
                _defect(
                    UNBACKED_CLAIM,
                    f"Claim '{claim.get('endpoint')}' disagrees with independent evidence on disk.",
                    {
                        "endpoint": claim.get("endpoint"),
                        "claimed_value": claim.get("value"),
                        "ledger_values": observed_ledger,
                        "proxy_values": observed_proxy,
                        "parent_id": claim.get("parent_id"),
                    },
                )
            )
        elif ledger_equal or proxy_equal:
            record["status"] = "backed"
        else:
            record["status"] = "unbacked"
            defects.append(
                _defect(
                    UNBACKED_CLAIM,
                    f"Claim '{claim.get('endpoint')}' has no matching measurement in the "
                    "workspace ledger or proxy log.",
                    {
                        "endpoint": claim.get("endpoint"),
                        "claimed_value": claim.get("value"),
                        "parent_id": claim.get("parent_id"),
                        "ledger_dir": str(ledger_path) if ledger_path is not None else None,
                        "proxy_log": proxy_info["path"],
                    },
                )
            )
        checked_claims.append(record)

    # Cross-check all artifacts declared by the deliverable.
    ledger_key_to_artifact: dict[tuple[str, str], Any] = {}
    for artifact in artifacts:
        artifact_path = _ledger_artifact_path(artifact, ledger_path)
        ledger_key_to_artifact[(str(artifact_path), artifact.sha256)] = artifact
    checked_ledger_keys: set[str] = set()

    for declared in declared_artifacts:
        path: Path = declared["path"]
        ledger_match = None
        if declared.get("artifact_id"):
            ledger_match = next(
                (a for a in artifacts if a.artifact_id == declared["artifact_id"]), None
            )
        if ledger_match is None:
            ledger_match = next(
                (
                    a
                    for a in artifacts
                    if str(_ledger_artifact_path(a, ledger_path)) == str(path)
                ),
                None,
            )
        expected = declared.get("claimed_sha256")
        if expected is None and ledger_match is not None:
            expected = ledger_match.sha256
        if expected is None and declared.get("artifact_id"):
            expected = None

        if ledger_match is not None:
            checked_ledger_keys.add(str(_ledger_artifact_path(ledger_match, ledger_path)))
        record, artifact_defects = _check_artifact(
            path=path,
            expected_sha256=expected,
            source="deliverable",
            kind=declared.get("kind") or (ledger_match.kind if ledger_match else None),
            artifact_id=declared.get("artifact_id")
            or (ledger_match.artifact_id if ledger_match else None),
            claimed_sha256=declared.get("claimed_sha256"),
        )
        checked_artifacts.append(record)
        defects.extend(artifact_defects)

        if ledger_match is None:
            defects.append(
                _defect(
                    UNBACKED_CLAIM,
                    f"Declared artifact is not recorded in the workspace ledger: {path}",
                    {
                        "path": str(path),
                        "claimed_sha256": declared.get("claimed_sha256"),
                        "artifact_id": declared.get("artifact_id"),
                        "ledger_dir": str(ledger_path) if ledger_path is not None else None,
                    },
                )
            )

    # Independently verify every ledger artifact on disk (tamper / deletion detection).
    for artifact in artifacts:
        artifact_path = _ledger_artifact_path(artifact, ledger_path)
        if str(artifact_path) in checked_ledger_keys:
            continue
        record, artifact_defects = _check_artifact(
            path=artifact_path,
            expected_sha256=artifact.sha256,
            source="ledger",
            kind=artifact.kind,
            artifact_id=artifact.artifact_id,
        )
        checked_artifacts.append(record)
        defects.extend(artifact_defects)

    # Optionally evaluate a compiled GSR graph against independently assembled evidence.
    gsr_verdict: dict[str, Any] | None = None
    if gsr_graph is not None:
        evidence = _build_gsr_evidence(payload, claims)
        try:
            gsr_verdict = evaluate_gsr_graph(gsr_graph, evidence)
        except (TypeError, ValueError, KeyError) as exc:
            defects.append(
                _defect(
                    "INVALID_GSR_GRAPH",
                    f"GSR graph could not be evaluated: {exc}",
                    {"error": str(exc)},
                )
            )
        else:
            if not gsr_verdict.get("passed", False):
                defects.append(
                    _defect(
                        "GSR_REJECTED",
                        "Compiled GSR rubric rejected the deliverable evidence.",
                        {
                            "rubric_id": gsr_verdict.get("rubric_id"),
                            "verdict": gsr_verdict.get("verdict"),
                            "veto_failures": gsr_verdict.get("veto_failures", []),
                        },
                    )
                )
            for item in gsr_verdict.get("counterexamples", []) or []:
                counterexamples.append(dict(item))

    counterexamples = _stable_unique(counterexamples)
    for defect in defects:
        if defect["code"] in {UNBACKED_CLAIM, ARTIFACT_SHA256_MISMATCH}:
            details = defect.get("details") or {}
            counterexamples.append(
                {
                    "kind": "ARBITER_EVIDENCE_CONFLICT",
                    "code": defect["code"],
                    "message": defect["message"],
                    "record_ids": _counterexample_record_ids(details),
                    **details,
                }
            )
    counterexamples = _stable_unique(counterexamples)

    defects = _stable_unique(defects)
    passed = not defects

    body: dict[str, Any] = {
        "schema": EVIDENCE_RECEIPT_SCHEMA,
        "created_utc": utc_now_iso(),
        "deliverable": info,
        "passed": passed,
        "defects": defects,
        "counterexamples": counterexamples,
        "checked_artifacts": _stable_unique(checked_artifacts),
        "claims": checked_claims,
        "ledger": {
            "ledger_dir": str(ledger_path) if ledger_path is not None else None,
            "present": bool(ledger_path is not None and ledger_path.exists()),
            "measurement_count": len(measurements),
            "artifact_count": len(artifacts),
            "error": ledger_error,
        },
        "proxy_log": proxy_info,
        "gsr": gsr_verdict,
    }
    body = _sanitize_for_json(body)
    receipt_sha256 = sha256_bytes(canonical_json_bytes(body))
    return {**body, "receipt_sha256": receipt_sha256}


def _counterexample_record_ids(details: Mapping[str, Any]) -> list[str]:
    ids: list[str] = []
    for key in ("record_id", "record_ids", "artifact_id", "path", "endpoint"):
        raw = details.get(key)
        if isinstance(raw, str) and raw.strip():
            ids.append(raw.strip())
        elif isinstance(raw, list):
            ids.extend(str(item) for item in raw if str(item).strip())
    for item in details.get("ledger_values", []) or []:
        if isinstance(item, Mapping) and item.get("record_id"):
            ids.append(str(item["record_id"]))
    return _dedupe_strings(ids)


def _dedupe_strings(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def verify_evidence_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Verify the self-hash on an ``md-evidence-receipt/1`` receipt."""
    if not isinstance(receipt, Mapping):
        raise ValueError("receipt must be a dict")
    if receipt.get("schema") != EVIDENCE_RECEIPT_SCHEMA:
        raise ValueError(
            f"Unsupported receipt schema {receipt.get('schema')!r}; "
            f"expected {EVIDENCE_RECEIPT_SCHEMA!r}"
        )
    actual = receipt.get("receipt_sha256")
    body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    expected = sha256_bytes(canonical_json_bytes(_sanitize_for_json(body)))
    return {
        "ok": isinstance(actual, str) and actual == expected,
        "expected_sha256": expected,
        "actual_sha256": actual,
    }


def _validate_records(records: Any) -> list[dict[str, Any]]:
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise ValueError("records must be a sequence of dicts")
    out: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"records[{index}] must be a dict")
        out.append(dict(record))
    return out


def _extract_docking_score(record: Mapping[str, Any]) -> tuple[str | None, float | None]:
    key, value = _lookup(
        record,
        ("score", "docking_score", "binding_score", "affinity", "predicted_score"),
        nested_keys=("metrics", "scores", "properties", "results"),
    )
    return key, _as_float(value)


_DOCKING_PROPERTY_ALIASES: dict[str, tuple[str, ...]] = {
    "mw": ("mw", "mol_weight", "molecular_weight", "molecular_weight_da", "mwt"),
    "clogp": ("clogp", "logp", "mol_logp", "clogp_value"),
    "formal_charge": ("formal_charge", "charge", "net_charge", "formalcharge"),
    "heavy_atoms": ("heavy_atoms", "heavy_atom_count", "num_heavy_atoms", "nheavy"),
}


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    count = len(xs)
    mean_x = sum(xs) / count
    mean_y = sum(ys) / count
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    sum_sq_x = sum((x - mean_x) ** 2 for x in xs)
    sum_sq_y = sum((y - mean_y) ** 2 for y in ys)
    denominator = math.sqrt(sum_sq_x * sum_sq_y)
    if denominator <= 0.0:
        return None
    return numerator / denominator


def _challenge_docking_shortcut(
    records: Sequence[dict[str, Any]], *, shortcut_r_threshold: float
) -> list[dict[str, Any]]:
    counterexamples: list[dict[str, Any]] = []
    for property_name, aliases in _DOCKING_PROPERTY_ALIASES.items():
        xs: list[float] = []
        ys: list[float] = []
        pairs: list[dict[str, Any]] = []
        property_key: str | None = None
        score_key: str | None = None
        for index, record in enumerate(records):
            found_score_key, score = _extract_docking_score(record)
            found_property_key, raw_property = _lookup(
                record,
                aliases,
                nested_keys=("descriptors", "properties", "features", "metrics"),
            )
            property_value = _as_float(raw_property)
            if score is None or property_value is None:
                continue
            score_key = score_key or found_score_key
            property_key = property_key or found_property_key
            xs.append(score)
            ys.append(property_value)
            pairs.append(
                {
                    "record_id": _record_id(record, index),
                    "score": score,
                    property_name: property_value,
                }
            )
        r = _pearson(xs, ys)
        if r is None:
            continue
        if abs(r) <= shortcut_r_threshold:
            continue
        counterexamples.append(
            {
                "kind": "ARBITER_SHORTCUT_BIAS",
                "code": PROPERTY_SHORTCUT_BIAS,
                "severity": "error",
                "property": property_name,
                "score_key": score_key,
                "property_key": property_key,
                "r": round(r, 6),
                "pearson_r": r,
                "correlation": round(r, 6),
                "abs_r": round(abs(r), 6),
                "threshold": shortcut_r_threshold,
                "n": len(pairs),
                "record_ids": [pair["record_id"] for pair in pairs],
                "pairs": pairs,
                "message": (
                    f"Docking score is correlated with {property_name} at r={r:.4f} "
                    f"(|r| > {shortcut_r_threshold:g}); the score may be a property shortcut."
                ),
                "remediation": (
                    "Regress out the property or add a property-matched decoy panel before "
                    "claiming target-specific docking signal."
                ),
            }
        )
    return counterexamples


def _compound_key(record: Mapping[str, Any], index: int) -> str:
    for key in (
        "parent_id",
        "candidate_id",
        "compound_id",
        "inchikey",
        "InChIKey",
        "smiles",
        "label",
        "id",
    ):
        value = record.get(key)
        if isinstance(value, (str, int, float)) and str(value).strip():
            return str(value).strip()
    return f"__unkeyed_{index}"


def _publication_id(record: Mapping[str, Any]) -> str | None:
    for key in ("pmid", "doi", "publication_id", "document_id", "paper_id", "citation_id"):
        value = record.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            continue
        lowered = text.lower()
        if key == "pmid" and not lowered.startswith(("pmid:", "pmid")):
            return f"pmid:{lowered}"
        if key == "doi" and not lowered.startswith("doi:"):
            return f"doi:{lowered}"
        return lowered
    return None


def _classify_assay_context(record: Mapping[str, Any]) -> str | None:
    for key in ("assay_type", "assay_context", "assay_format", "assay_category", "context"):
        raw = record.get(key)
        if not isinstance(raw, str) or not raw.strip():
            continue
        normalized = raw.strip().lower()
        if normalized in _BIOCHEMICAL_TOKENS:
            return "biochemical"
        if normalized in _CELLULAR_TOKENS:
            return "cellular"
        if normalized in _IN_VIVO_TOKENS:
            return "in_vivo"
        if any(
            token in normalized
            for token in ("biochem", "enzym", "cell-free", "cell_free", "binding", "recombinant")
        ):
            return "biochemical"
        if any(
            token in normalized
            for token in ("cell", "phenotyp", "viabil", "proliferat", "cytotox")
        ):
            return "cellular"
        if any(
            token in normalized
            for token in ("in vivo", "in_vivo", "in-vivo", "xenograft", "mouse", "rat")
        ):
            return "in_vivo"
        return normalized
    return None


def _pains_aggregator_flags(record: Mapping[str, Any]) -> list[str]:
    flags: list[str] = []
    for key in (
        "pains",
        "is_pains",
        "pains_flag",
        "pains_alert",
        "aggregator",
        "is_aggregator",
        "aggregation_flag",
        "aggregator_flag",
        "colloidal_aggregation",
    ):
        value = record.get(key)
        if value is True:
            flags.append(key)
        elif isinstance(value, str) and value.strip().lower() in {"true", "yes", "pains", "aggregator"}:
            flags.append(f"{key}={value.strip().lower()}")
    pains_count = record.get("pains_count")
    if _is_finite_number(pains_count) and float(pains_count) > 0:
        flags.append(f"pains_count={int(float(pains_count))}")
    for list_key in ("alerts", "filter_alerts", "flags", "structural_alerts"):
        raw = record.get(list_key)
        if not isinstance(raw, (list, tuple, set)):
            continue
        for alert in raw:
            text = str(alert)
            lowered = text.lower()
            if "pains" in lowered or "aggregat" in lowered:
                flags.append(f"{list_key}:{text}")
    return _dedupe_strings(flags)


def _challenge_literature_consensus(
    records: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, record in enumerate(records):
        grouped.setdefault(_compound_key(record, index), []).append((index, record))

    counterexamples: list[dict[str, Any]] = []
    for compound_id in sorted(grouped):
        rows = grouped[compound_id]
        record_ids = [_record_id(record, index) for index, record in rows]

        by_publication: dict[str, list[str]] = {}
        contexts: dict[str, list[str]] = {}
        pains_rows: list[dict[str, Any]] = []
        for index, record in rows:
            record_id = _record_id(record, index)
            publication = _publication_id(record)
            if publication is not None:
                by_publication.setdefault(publication, []).append(record_id)
            context = _classify_assay_context(record)
            if context is not None:
                contexts.setdefault(context, []).append(record_id)
            flags = _pains_aggregator_flags(record)
            if flags:
                pains_rows.append({"record_id": record_id, "flags": flags})

        for publication, publication_record_ids in sorted(by_publication.items()):
            if len(publication_record_ids) < 2:
                continue
            counterexamples.append(
                {
                    "kind": "ARBITER_LITERATURE_CONFLICT",
                    "code": SINGLE_SOURCE_AMPLIFICATION,
                    "severity": "warning",
                    "compound_id": compound_id,
                    "publication_id": publication,
                    "record_count": len(publication_record_ids),
                    "distinct_sources": [publication],
                    "record_ids": publication_record_ids,
                    "evidence_rows": publication_record_ids,
                    "message": (
                        f"All {len(publication_record_ids)} evidence rows for {compound_id} "
                        f"trace to a single source ({publication})."
                    ),
                    "remediation": "require_independent_replication_or_downweight_consensus",
                }
            )

        distinct_contexts = sorted(contexts)
        incompatible = (
            ("biochemical" in contexts and "cellular" in contexts)
            or ("in_vivo" in contexts and len(distinct_contexts) > 1)
        )
        if incompatible:
            counterexamples.append(
                {
                    "kind": "ARBITER_LITERATURE_CONFLICT",
                    "code": ASSAY_CONTEXT_CONFLICT,
                    "severity": "error",
                    "compound_id": compound_id,
                    "assay_contexts": distinct_contexts,
                    "context_record_ids": contexts,
                    "record_count": sum(len(ids) for ids in contexts.values()),
                    "record_ids": _dedupe_strings(
                        [rid for ids in contexts.values() for rid in ids]
                    ),
                    "message": (
                        f"Incompatible assay contexts mixed for {compound_id}: "
                        f"{', '.join(distinct_contexts)}."
                    ),
                    "remediation": "stratify_by_assay_context_before_sar_or_ranking",
                }
            )

        if pains_rows:
            counterexamples.append(
                {
                    "kind": "ARBITER_LITERATURE_CONFLICT",
                    "code": PAINS_AGGREGATOR_FLAG,
                    "severity": "error",
                    "compound_id": compound_id,
                    "record_ids": [row["record_id"] for row in pains_rows],
                    "flag_details": pains_rows,
                    "record_count": len(pains_rows),
                    "message": (
                        f"PAINS/aggregator liability flags present for {compound_id}; "
                        "potency claims may be assay artifacts."
                    ),
                    "remediation": "run_detergent_control_and_orthogonal_biophysical_assay",
                }
            )
        _ = record_ids
    return counterexamples


_PHYSICS_DIAGNOSTIC_KEYS: tuple[str, ...] = (
    "fep_hysteresis_kcal_mol",
    "hysteresis_kcal_mol",
    "hysteresis",
    "free_energy_hysteresis",
    "phase_space_overlap",
    "phase_overlap",
    "overlap",
    "md_ligand_rmsd_angstrom",
    "rmsd_angstrom",
    "rmsd",
    "rmsd_a",
    "md_contact_occupancy",
    "contact_occupancy",
    "occupancy",
    "contact_occupancy_fraction",
    "converged",
    "convergence",
    "block_average",
    "block_averaged",
    "sem",
    "standard_error",
    "energy_drift",
    "ess",
    "effective_sample_size",
    "autocorrelation_time",
)


def _physics_value(
    record: Mapping[str, Any], aliases: Sequence[str]
) -> tuple[str | None, Any]:
    return _lookup(
        record,
        aliases,
        nested_keys=("diagnostics", "convergence", "metrics", "md", "physics"),
    )


def _challenge_physics_convergence(
    records: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    counterexamples: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        record_id = _record_id(record, index)
        has_diagnostics = any(
            _physics_value(record, (key,))[0] is not None for key in _PHYSICS_DIAGNOSTIC_KEYS
        )
        if not has_diagnostics:
            counterexamples.append(
                {
                    "kind": "ARBITER_PHYSICS_CONVERGENCE",
                    "code": MISSING_CONVERGENCE_DIAGNOSTICS,
                    "severity": "error",
                    "record_ids": [record_id],
                    "message": (
                        f"Record {record_id} lacks convergence diagnostics "
                        "(hysteresis, phase-space overlap, RMSD, contact occupancy, or SEM)."
                    ),
                    "remediation": "rerun_with_block_averaging_and_report_convergence_diagnostics",
                }
            )
            continue

        hysteresis_key, hysteresis_raw = _physics_value(
            record, ("fep_hysteresis_kcal_mol", "hysteresis_kcal_mol", "hysteresis", "free_energy_hysteresis")
        )
        hysteresis = _as_float(hysteresis_raw)
        if hysteresis is not None and hysteresis > 1.5:
            counterexamples.append(
                {
                    "kind": "ARBITER_PHYSICS_CONVERGENCE",
                    "code": HYSTERESIS_EXCEEDED,
                    "severity": "error",
                    "record_ids": [record_id],
                    "metric": hysteresis_key,
                    "observed": hysteresis,
                    "threshold": 1.5,
                    "message": (
                        f"Free-energy hysteresis for {record_id} is {hysteresis:g} kcal/mol "
                        "(> 1.5); forward/reverse paths disagree."
                    ),
                    "remediation": "extend_sampling_or_increase_replicas_until_hysteresis_below_1.5",
                }
            )

        phase_key, phase_raw = _physics_value(
            record, ("phase_space_overlap", "phase_overlap", "overlap")
        )
        phase_overlap = _as_float(phase_raw)
        if phase_overlap is not None and phase_overlap < 0.03:
            counterexamples.append(
                {
                    "kind": "ARBITER_PHYSICS_CONVERGENCE",
                    "code": PHASE_SPACE_COLLAPSE,
                    "severity": "error",
                    "record_ids": [record_id],
                    "metric": phase_key,
                    "observed": phase_overlap,
                    "threshold": 0.03,
                    "message": (
                        f"Phase-space overlap for {record_id} is {phase_overlap:g} (< 0.03); "
                        "the sampled states are disconnected."
                    ),
                    "remediation": "add_restraints_or_bridge_sampling_between_phase_regions",
                }
            )

        rmsd_key, rmsd_raw = _physics_value(record, ("md_ligand_rmsd_angstrom", "rmsd_angstrom", "rmsd", "rmsd_a"))
        occupancy_key, occupancy_raw = _physics_value(
            record, ("md_contact_occupancy", "contact_occupancy", "occupancy", "contact_occupancy_fraction")
        )
        rmsd = _as_float(rmsd_raw)
        occupancy = _as_float(occupancy_raw)
        if rmsd is not None and occupancy is not None and rmsd < 0.8 and occupancy < 0.3:
            counterexamples.append(
                {
                    "kind": "ARBITER_PHYSICS_CONVERGENCE",
                    "code": KINETIC_TRAP_RISK,
                    "severity": "error",
                    "record_ids": [record_id],
                    "rmsd_angstrom": rmsd,
                    "contact_occupancy": occupancy,
                    "rmsd_metric": rmsd_key,
                    "occupancy_metric": occupancy_key,
                    "thresholds": {"rmsd_angstrom": 0.8, "contact_occupancy": 0.3},
                    "message": (
                        f"Record {record_id} is suspiciously frozen (RMSD {rmsd:g} A) while "
                        f"contact occupancy is low ({occupancy:g}); likely a kinetic trap."
                    ),
                    "remediation": "seed_from_multiple_initial_poses_and_check_state_residence_times",
                }
            )
    return counterexamples


def _normalize_contact_list(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, (list, tuple, set)):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, str):
            out.append({"contact": item, "count": 1, "fraction": 1.0})
        elif isinstance(item, Mapping):
            contact = None
            for key in ("contact", "key", "id", "name", "residue"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    contact = value.strip()
                    break
            if contact is None:
                continue
            count = item.get("count", item.get("frequency", 1))
            fraction = item.get("fraction", item.get("frac", 1.0))
            out.append(
                {
                    "contact": contact,
                    "count": int(float(count)) if _is_finite_number(count) else 1,
                    "fraction": float(fraction) if _is_finite_number(fraction) else 1.0,
                }
            )
    return out


def _top_extra_contacts(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    for key in ("top_extra_contacts", "extra_contacts", "gained", "gained_contacts", "extra"):
        raw = record.get(key)
        contacts = _normalize_contact_list(raw)
        if contacts:
            return contacts[:10]

    reference = None
    candidate = None
    for key in ("reference_contacts", "reference_fingerprint", "reference_ifp"):
        if isinstance(record.get(key), (list, tuple, set)):
            reference = {str(item) for item in record[key]}
            break
    for key in ("candidate_contacts", "candidate_fingerprint", "candidate_ifp", "fingerprint"):
        if isinstance(record.get(key), (list, tuple, set)):
            candidate = {str(item) for item in record[key]}
            break
    if reference is not None and candidate is not None:
        gained = [contact for contact in candidate if contact not in reference]
        return [{"contact": contact, "count": 1, "fraction": 1.0} for contact in gained[:10]]
    return []


def _rank_contacts(contacts: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: Counter[str] = Counter()
    first_seen: dict[str, int] = {}
    fractions: dict[str, float] = {}
    for index, item in enumerate(contacts):
        contact = str(item["contact"])
        counts[contact] += int(item.get("count", 1))
        if contact not in first_seen:
            first_seen[contact] = index
        fractions[contact] = max(
            fractions.get(contact, 0.0), float(item.get("fraction", 1.0))
        )
    ordered = sorted(counts, key=lambda contact: (-counts[contact], first_seen[contact]))
    return [
        {"contact": contact, "count": counts[contact], "fraction": fractions[contact]}
        for contact in ordered[:10]
    ]


def _challenge_ensemble_contacts(
    records: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    counterexamples: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        record_id = _record_id(record, index)
        recall_key, recall_raw = _lookup(
            record,
            ("recall", "reference_contact_recall", "mean_recall", "contact_recall"),
            nested_keys=("ensemble", "contacts", "metrics", "summary"),
        )
        jaccard_key, jaccard_raw = _lookup(
            record,
            (
                "jaccard",
                "jaccard_similarity",
                "tanimoto",
                "tanimoto_similarity",
                "median_tanimoto",
                "mean_tanimoto",
            ),
            nested_keys=("ensemble", "contacts", "metrics", "summary"),
        )
        recall = _as_float(recall_raw)
        jaccard = _as_float(jaccard_raw)
        if recall is None or jaccard is None:
            continue
        if recall < 0.80 or jaccard >= 0.75:
            continue
        top_contacts = _rank_contacts(_top_extra_contacts(record))
        counterexamples.append(
            {
                "kind": "ARBITER_ENSEMBLE_CONTACTS",
                "code": EXTRA_CONTACTS_PENALTY,
                "severity": "error",
                "record_ids": [record_id],
                "recall": recall,
                "jaccard": jaccard,
                "recall_metric": recall_key,
                "jaccard_metric": jaccard_key,
                "thresholds": {"recall": 0.80, "jaccard": 0.75},
                "extra_contact_count": len(top_contacts),
                "top_extra_contacts": top_contacts,
                "message": (
                    f"Record {record_id} preserves recall {recall:g} but only Jaccard "
                    f"{jaccard:g} (< 0.75); extra contacts dilute the ensemble match."
                ),
                "remediation": (
                    "Prune or constrain the top extra contacts, then rerun an independent "
                    "co-fold ensemble before early stopping."
                ),
            }
        )
    return counterexamples


def challenge_consensus(
    records: list[dict],
    *,
    mode: str,
    shortcut_r_threshold: float = 0.60,
) -> dict:
    """VeriHarness Consensus Challenger.

    Modes:
      * ``docking_shortcut``: Pearson correlation of docking score against
        MW / cLogP / formal charge / heavy atoms.
      * ``literature_consensus``: single-source amplification, assay-context
        mixing, and PAINS/aggregator liabilities.
      * ``physics_convergence``: missing diagnostics, hysteresis, phase-space
        collapse, and frozen-RMSD kinetic traps.
      * ``ensemble_contacts``: high recall with low Jaccard (extra contacts).
    """
    if mode not in CONSENSUS_MODES:
        raise ValueError(f"Unsupported consensus mode {mode!r}; expected one of {sorted(CONSENSUS_MODES)}")
    if not _is_finite_number(shortcut_r_threshold) or not (
        0.0 <= float(shortcut_r_threshold) <= 1.0
    ):
        raise ValueError("shortcut_r_threshold must be a finite float in [0.0, 1.0]")

    normalized = _validate_records(records)
    counterexamples: list[dict[str, Any]] = []
    if mode == "docking_shortcut":
        counterexamples = _challenge_docking_shortcut(
            normalized, shortcut_r_threshold=float(shortcut_r_threshold)
        )
    elif mode == "literature_consensus":
        counterexamples = _challenge_literature_consensus(normalized)
    elif mode == "physics_convergence":
        counterexamples = _challenge_physics_convergence(normalized)
    else:
        counterexamples = _challenge_ensemble_contacts(normalized)

    counterexamples = _stable_unique(counterexamples)
    return {
        "schema": CONSENSUS_CHALLENGE_SCHEMA,
        "mode": mode,
        "ok": len(counterexamples) == 0,
        "challenged": bool(counterexamples),
        "record_count": len(normalized),
        "shortcut_r_threshold": float(shortcut_r_threshold),
        "defect_count": len(counterexamples),
        "defect_codes": sorted({item["code"] for item in counterexamples}),
        "defects": counterexamples,
        "counterexamples": counterexamples,
    }


_EVIDENCE_CLASS_ALIASES: dict[str, str] = {
    "measured_here": "measured_here",
    "measured": "measured_here",
    "measurement": "measured_here",
    "experiment": "measured_here",
    "experimental": "measured_here",
    "in_house": "measured_here",
    "literature": "literature",
    "lit": "literature",
    "paper": "literature",
    "publication": "literature",
    "predicted_model": "predicted_model",
    "predicted": "predicted_model",
    "prediction": "predicted_model",
    "model": "predicted_model",
    "in_silico": "predicted_model",
    "convention": "convention",
    "assumption": "convention",
    "default": "convention",
    "heuristic": "convention",
}


def _normalize_evidence_class(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        return "unknown"
    key = raw.strip().lower().replace("-", "_").replace(" ", "_")
    return _EVIDENCE_CLASS_ALIASES.get(key, key)


def _as_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return bool(raw)
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "y", "converged", "verified"}
    return False


def _normalize_signal(raw: Mapping[str, Any], index: int) -> dict[str, Any]:
    signal_id = None
    for key in ("signal_id", "id", "record_id", "source_id", "candidate_id"):
        value = raw.get(key)
        if isinstance(value, (str, int, float)) and str(value).strip():
            signal_id = str(value).strip()
            break
    if signal_id is None:
        signal_id = f"signal_{index}"

    metric = None
    for key in ("metric", "endpoint", "property", "observable", "name"):
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            metric = value.strip()
            break
    if metric is None:
        metric = "unspecified"

    value = None
    for key in ("value", "estimate", "mean", "score", "measurement", "observed"):
        if key in raw:
            value = raw[key]
            break

    evidence_class = "unknown"
    for key in ("evidence_class", "class", "evidence_type", "fidelity_class"):
        if key in raw:
            evidence_class = _normalize_evidence_class(raw[key])
            break

    converged = False
    for key in ("converged", "is_converged", "convergence_ok", "converged_flag"):
        if key in raw:
            converged = _as_bool(raw[key])
            break
    verified = False
    for key in ("verified", "is_verified", "validated", "peer_reviewed", "replicated"):
        if key in raw:
            verified = _as_bool(raw[key])
            break
    uncertainty = None
    for key in ("uncertainty", "sigma", "sem", "std", "standard_error", "stderr"):
        if key in raw and _is_finite_number(raw[key]) and float(raw[key]) >= 0.0:
            uncertainty = float(raw[key])
            break

    return {
        "signal_id": signal_id,
        "metric": metric,
        "value": value,
        "evidence_class": evidence_class,
        "converged": converged,
        "verified": verified,
        "uncertainty": uncertainty,
        "source": raw.get("source"),
        "original_index": index,
        "original": dict(raw),
    }


def _fidelity_level(signal: Mapping[str, Any]) -> float:
    evidence_class = signal.get("evidence_class")
    if evidence_class == "measured_here":
        return 4.0 if signal.get("converged") else 2.5
    if evidence_class == "literature":
        return 3.0 if signal.get("verified") else 2.0
    if evidence_class == "predicted_model":
        return 2.0
    if evidence_class == "convention":
        return 1.0
    return 0.0


def _signal_sort_key(signal: Mapping[str, Any]) -> tuple[float, float, int]:
    uncertainty = signal.get("uncertainty")
    uncertainty_key = float(uncertainty) if _is_finite_number(uncertainty) else float("inf")
    return (-_fidelity_level(signal), uncertainty_key, int(signal.get("original_index", 0)))


def _probe_recommendation(metric: str, evidence_classes: Sequence[str]) -> dict[str, Any]:
    lowered = metric.lower()
    if any(
        token in lowered
        for token in ("dock", "bind", "affin", "poten", "ic50", "ki", "kd", "ec50", "pic50")
    ):
        probe = (
            "Isothermal titration calorimetry (ITC) plus surface plasmon resonance (SPR) "
            "dose-response on the same protein construct and buffer, with three independent replicates."
        )
        rationale = "Direct label-free binding thermodynamics discriminates docking/model scores."
    elif any(
        token in lowered
        for token in (
            "rmsd",
            "hysteresis",
            "phase",
            "energy",
            "free",
            "converg",
            "occupancy",
            "md",
        )
    ):
        probe = (
            "Three independent seeds x 100 ns MD replicates with block-averaged free-energy "
            "estimates, reporting hysteresis, phase-space overlap, RMSD, and contact occupancy."
        )
        rationale = "Independent-seed MD exposes non-converged or kinetically trapped states."
    elif any(
        token in lowered
        for token in ("contact", "jaccard", "ensemble", "pose", "tanimoto", "cofold", "co_fold")
    ):
        probe = (
            "Eight independent co-fold/pose ensembles scored against the same reference contacts, "
            "reporting per-model Jaccard, reference-contact recall, and top extra contacts."
        )
        rationale = "Independent ensembles separate true contact preservation from recall dilution."
    elif any(
        token in lowered
        for token in ("logp", "logd", "solub", "permeab", "clearance", "half_life", "half-life")
    ):
        probe = (
            "Shake-flask thermodynamic solubility (HPLC) and experimental logD7.4 on the same batch."
        )
        rationale = "Direct physical ADME measurements replace model-derived property estimates."
    elif any(token in lowered for token in ("mw", "mass", "charge", "atom", "formula")):
        probe = "Orthogonal analytical characterization (HRMS and NMR) of the same batch."
        rationale = "Accurate mass and NMR resolve composition/charge disagreements."
    else:
        probe = (
            "A same-construct orthogonal measurement with at least three independent replicates "
            "and pre-registered acceptance criteria."
        )
        rationale = "An orthogonal physical measurement breaks the tie without averaging evidence classes."

    return {
        "kind": "discriminating_physical_probe",
        "target_metric": metric,
        "discriminates_evidence_classes": list(evidence_classes),
        "probe": probe,
        "rationale": rationale,
    }


def resolve_disagreement(signals: list[dict]) -> dict:
    """Preserve cross-class conflicts and rank evidence by physical fidelity.

    Ranking (highest first): converged ``measured_here`` > verified ``literature``
    > ``predicted_model`` > ``convention``.  Values from incompatible evidence
    classes are never averaged; the conflict is preserved explicitly and one
    concrete discriminating physical probe is recommended.
    """
    if not isinstance(signals, Sequence) or isinstance(signals, (str, bytes)):
        raise ValueError("signals must be a sequence of dicts")
    normalized: list[dict[str, Any]] = []
    for index, signal in enumerate(signals):
        if not isinstance(signal, Mapping):
            raise ValueError(f"signals[{index}] must be a dict")
        normalized.append(_normalize_signal(signal, index))

    ranked = sorted(normalized, key=_signal_sort_key)
    ranking = [
        {
            "rank": rank,
            "signal_id": signal["signal_id"],
            "metric": signal["metric"],
            "value": signal["value"],
            "evidence_class": signal["evidence_class"],
            "converged": signal["converged"],
            "verified": signal["verified"],
            "uncertainty": signal["uncertainty"],
            "fidelity_level": _fidelity_level(signal),
        }
        for rank, signal in enumerate(ranked, start=1)
    ]

    groups: dict[str, list[dict[str, Any]]] = {}
    for signal in ranked:
        groups.setdefault(str(signal["metric"]), []).append(signal)

    conflicts: list[dict[str, Any]] = []
    selections: dict[str, dict[str, Any]] = {}
    consensus_values: dict[str, Any] = {}
    for metric in sorted(groups):
        group = groups[metric]
        selections[metric] = group[0]
        representative = group[0]["value"]
        distinct_values: list[Any] = []
        for signal in group:
            if not any(_values_equal(signal["value"], value) for value in distinct_values):
                distinct_values.append(signal["value"])
        evidence_classes = _dedupe_strings([signal["evidence_class"] for signal in group])

        if len(distinct_values) > 1:
            incompatibility = len(evidence_classes) > 1
            conflicts.append(
                {
                    "metric": metric,
                    "preserved": True,
                    "incompatible_evidence_classes": incompatibility,
                    "evidence_classes": evidence_classes,
                    "distinct_value_count": len(distinct_values),
                    "values": [
                        {
                            "signal_id": signal["signal_id"],
                            "evidence_class": signal["evidence_class"],
                            "value": signal["value"],
                            "converged": signal["converged"],
                            "verified": signal["verified"],
                        }
                        for signal in group
                    ],
                    "selected_signal_id": group[0]["signal_id"],
                    "selected_value": representative,
                    "resolution": (
                        "RANKED_BY_FIDELITY" if incompatibility else "INTRA_CLASS_DISAGREEMENT"
                    ),
                    "note": "No cross-class average is computed.",
                }
            )
        else:
            consensus_values[metric] = representative

    conflict_preserved = bool(conflicts)
    incompatible_classes = _dedupe_strings(
        [
            evidence_class
            for conflict in conflicts
            if conflict["incompatible_evidence_classes"]
            for evidence_class in conflict["evidence_classes"]
        ]
    )

    if conflicts:
        probe_metric = sorted(conflict["metric"] for conflict in conflicts)[0]
        probe_classes = next(
            conflict["evidence_classes"]
            for conflict in conflicts
            if conflict["metric"] == probe_metric
        )
    elif ranked:
        probe_metric = str(ranked[0]["metric"])
        probe_classes = _dedupe_strings([signal["evidence_class"] for signal in ranked])
    else:
        probe_metric = "unspecified"
        probe_classes = []

    recommended_probe = _probe_recommendation(probe_metric, probe_classes)
    selected_signal = None
    if ranked:
        selected_signal = {
            "signal_id": ranked[0]["signal_id"],
            "metric": ranked[0]["metric"],
            "value": ranked[0]["value"],
            "evidence_class": ranked[0]["evidence_class"],
            "converged": ranked[0]["converged"],
            "verified": ranked[0]["verified"],
        }

    if not normalized:
        resolution = "NO_SIGNALS"
    elif conflict_preserved:
        resolution = "CONFLICT_PRESERVED"
    elif len(groups) == 1:
        resolution = "CONSISTENT"
    else:
        resolution = "MULTI_METRIC_CONSISTENT"

    return {
        "schema": DISAGREEMENT_SCHEMA,
        "ok": not conflict_preserved,
        "conflict_preserved": conflict_preserved,
        "resolution": resolution,
        "signal_count": len(normalized),
        "incompatible_evidence_classes": incompatible_classes,
        "ranking": ranking,
        "selections": {
            metric: {
                "signal_id": signal["signal_id"],
                "value": signal["value"],
                "evidence_class": signal["evidence_class"],
            }
            for metric, signal in selections.items()
        },
        "selected": selected_signal,
        "consensus_value": (
            consensus_values[sorted(consensus_values)[0]]
            if len(consensus_values) == 1 and not conflict_preserved
            else None
        ),
        "consensus_values": consensus_values,
        "conflicts": conflicts,
        "incompatible_value_averaged": False,
        "recommended_probe": recommended_probe,
        "discriminating_probe": recommended_probe["probe"],
    }
