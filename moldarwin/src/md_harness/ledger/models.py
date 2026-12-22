"""Data models and schema validation for the MolDarwin Shared Scientific Object Ledger."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RECEIPT_SCHEMA = "md-subagent-receipt/1"
EPISODE_SCHEMA = "md-episode/1"
SCREEN_TRACE_SCHEMA = "md-screen-trace/1"
LEDGER_MANIFEST_SCHEMA = "md-ledger-manifest/1"
EVALUATION_CONTRACT_SCHEMA = "md-evaluation-contract/1"
MAX_RECEIPT_BYTES = 3072

EVIDENCE_CLASSES: frozenset[str] = frozenset(
    {"measured_here", "predicted_model", "literature", "convention"}
)
ARTIFACT_KINDS: frozenset[str] = frozenset(
    {"pdb", "sdf", "cif", "parquet", "receipt", "other"}
)
HYPOTHESIS_STATUSES: frozenset[str] = frozenset(
    {"active", "falsified", "superseded", "gated"}
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 Z format (Python 3.10+ compatible)."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def valid_screen_sources(tags: object) -> bool:
    """Check the private source tags used in panel joins and paired screen comparisons."""
    if not isinstance(tags, list) or not tags:
        return False
    for tag in tags:
        if not isinstance(tag, str):
            return False
        if tag not in ("lab", "library") and not (tag.startswith("prism:") and tag[6:].strip()):
            return False
    return len(tags) == len(set(tags))


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize an object to deterministic UTF-8 JSON bytes (rejecting NaN/Infinity)."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Return lowercase hex SHA-256 digest of a file on disk."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Artifact file does not exist: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as stream:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def derive_parent_id(smiles: str) -> str:
    """Derive a deterministic content-addressed candidate ID from SMILES."""
    cleaned = smiles.strip()
    if not cleaned:
        raise ValueError("smiles must be a non-empty string")
    return f"cand_{sha256_bytes(cleaned.encode('utf-8'))[:16]}"


def derive_artifact_id(digest: str, kind: str) -> str:
    """Derive a deterministic content-addressed artifact ID from SHA-256 digest and kind."""
    if kind not in ARTIFACT_KINDS:
        raise ValueError(f"Invalid artifact kind {kind!r}; expected one of {sorted(ARTIFACT_KINDS)}")
    _validate_sha256(digest)
    return f"art_{kind}_{digest[:16]}"


def derive_measurement_id(
    parent_id: str,
    endpoint: str,
    value: Any,
    evidence_class: str,
    source: str,
    recorded_utc: str,
    metadata: dict[str, Any] | None = None,
    premise_scope: dict[str, Any] | None = None,
) -> str:
    """Derive a deterministic content-addressed measurement ID (`meas_<sha256[:16]>`)."""
    seed = canonical_json_bytes(
        {
            "parent_id": parent_id,
            "endpoint": endpoint,
            "value": value,
            "evidence_class": evidence_class,
            "source": source,
            "recorded_utc": recorded_utc,
            "metadata": dict(metadata or {}),
            "premise_scope": dict(premise_scope or {}),
        }
    )
    return f"meas_{sha256_bytes(seed)[:16]}"


def derive_hypothesis_id(claim: str, created_utc: str = "") -> str:
    """Derive a deterministic content-addressed hypothesis ID (`hyp_<sha256[:16]>`)."""
    cleaned = _require_non_empty_str(claim, "claim")
    seed = canonical_json_bytes({"claim": cleaned, "created_utc": created_utc})
    return f"hyp_{sha256_bytes(seed)[:16]}"


def derive_retirement_id(
    premise_key: str,
    premise_value: Any,
    reason: str,
    retired_utc: str,
) -> str:
    """Derive a deterministic content-addressed retirement event ID (`ret_<sha256[:16]>`)."""
    seed = canonical_json_bytes(
        {
            "premise_key": premise_key,
            "premise_value": premise_value,
            "reason": reason,
            "retired_utc": retired_utc,
        }
    )
    return f"ret_{sha256_bytes(seed)[:16]}"


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _optional_non_empty_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string or None")
    cleaned = value.strip()
    return cleaned if cleaned else None


def _clean_id_list(values: Any, field_name: str) -> list[str]:
    if not isinstance(values, list):
        raise ValueError(f"{field_name} must be a list of strings")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        tok = _require_non_empty_str(item, f"{field_name}[]")
        if tok not in seen:
            seen.add(tok)
            cleaned.append(tok)
    return cleaned


def _validate_sha256(digest: Any, field_name: str = "sha256") -> str:
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError(f"{field_name} must be a 64-character hex string")
    lower = digest.lower()
    if any(ch not in "0123456789abcdef" for ch in lower):
        raise ValueError(f"{field_name} must contain only hexadecimal characters")
    return lower


def _validate_json_value(value: Any, field_name: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field_name} must not contain NaN or Infinity")
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be strictly JSON-serializable: {exc}") from exc


def validate_receipt_size(payload: dict[str, Any], max_bytes: int = MAX_RECEIPT_BYTES) -> int:
    """Validate that a receipt dictionary encodes to <= max_bytes UTF-8 JSON bytes."""
    encoded = canonical_json_bytes(payload)
    size = len(encoded)
    if size > max_bytes:
        raise ValueError(
            f"Subagent receipt exceeds maximum size: {size} bytes > {max_bytes} bytes UTF-8 limit"
        )
    return size


@dataclass(frozen=True)
class CandidateRecord:
    """Append-only candidate molecule entry."""

    parent_id: str
    smiles: str
    source: str
    created_utc: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        object.__setattr__(self, "parent_id", _require_non_empty_str(self.parent_id, "parent_id"))
        object.__setattr__(self, "smiles", _require_non_empty_str(self.smiles, "smiles"))
        object.__setattr__(self, "source", _require_non_empty_str(self.source, "source"))
        object.__setattr__(
            self, "created_utc", _require_non_empty_str(self.created_utc, "created_utc")
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_id": self.parent_id,
            "smiles": self.smiles,
            "source": self.source,
            "created_utc": self.created_utc,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateRecord:
        return cls(
            parent_id=data["parent_id"],
            smiles=data["smiles"],
            source=data["source"],
            created_utc=data.get("created_utc") or utc_now_iso(),
        )


@dataclass(frozen=True)
class MeasurementRecord:
    """Append-only bi-temporal measurement record preserving provenance and evidence class."""

    parent_id: str
    endpoint: str
    value: Any
    evidence_class: str
    source: str
    recorded_utc: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)
    premise_scope: dict[str, Any] = field(default_factory=dict)
    valid_from_utc: str = ""
    retired_utc: str | None = None
    retired_reason: str | None = None
    superseded_by: str | None = None
    record_id: str = ""
    _record_id_explicit: bool = field(default=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "parent_id", _require_non_empty_str(self.parent_id, "parent_id"))
        object.__setattr__(self, "endpoint", _require_non_empty_str(self.endpoint, "endpoint"))
        if self.evidence_class not in EVIDENCE_CLASSES:
            raise ValueError(
                f"Invalid evidence_class {self.evidence_class!r}; "
                f"expected one of {sorted(EVIDENCE_CLASSES)}"
            )
        object.__setattr__(self, "source", _require_non_empty_str(self.source, "source"))
        object.__setattr__(
            self, "recorded_utc", _require_non_empty_str(self.recorded_utc, "recorded_utc")
        )
        _validate_json_value(self.value, "value")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dict")
        _validate_json_value(self.metadata, "metadata")
        if not isinstance(self.premise_scope, dict):
            raise ValueError("premise_scope must be a dict")
        _validate_json_value(self.premise_scope, "premise_scope")
        if not isinstance(self.valid_from_utc, str):
            raise ValueError("valid_from_utc must be a string")
        resolved_valid_from = self.valid_from_utc.strip() or self.recorded_utc
        object.__setattr__(self, "valid_from_utc", resolved_valid_from)
        object.__setattr__(
            self, "retired_utc", _optional_non_empty_str(self.retired_utc, "retired_utc")
        )
        object.__setattr__(
            self, "retired_reason", _optional_non_empty_str(self.retired_reason, "retired_reason")
        )
        object.__setattr__(
            self, "superseded_by", _optional_non_empty_str(self.superseded_by, "superseded_by")
        )
        if not isinstance(self.record_id, str):
            raise ValueError("record_id must be a string")
        record_id_provided = bool(self.record_id.strip())
        resolved_record_id = self.record_id.strip() or derive_measurement_id(
            parent_id=self.parent_id,
            endpoint=self.endpoint,
            value=self.value,
            evidence_class=self.evidence_class,
            source=self.source,
            recorded_utc=self.recorded_utc,
            metadata=self.metadata,
            premise_scope=self.premise_scope,
        )
        object.__setattr__(self, "record_id", resolved_record_id)
        if record_id_provided:
            object.__setattr__(self, "_record_id_explicit", True)

    @property
    def is_retired(self) -> bool:
        return self.retired_utc is not None

    def with_retirement(
        self,
        *,
        retired_utc: str,
        reason: str,
        superseded_by: str | None = None,
        explicit_record_id: bool | None = None,
    ) -> MeasurementRecord:
        """Return a copy marked deterministically retired without mutating history."""
        resolved_explicit = (
            self._record_id_explicit if explicit_record_id is None else bool(explicit_record_id)
        )
        return MeasurementRecord(
            parent_id=self.parent_id,
            endpoint=self.endpoint,
            value=self.value,
            evidence_class=self.evidence_class,
            source=self.source,
            recorded_utc=self.recorded_utc,
            metadata=dict(self.metadata),
            premise_scope=dict(self.premise_scope),
            valid_from_utc=self.valid_from_utc,
            retired_utc=retired_utc,
            retired_reason=reason,
            superseded_by=superseded_by,
            record_id=self.record_id,
            _record_id_explicit=resolved_explicit,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "parent_id": self.parent_id,
            "endpoint": self.endpoint,
            "value": self.value,
            "evidence_class": self.evidence_class,
            "source": self.source,
            "recorded_utc": self.recorded_utc,
            "metadata": dict(self.metadata),
        }
        if self.premise_scope:
            out["premise_scope"] = dict(self.premise_scope)
        if self.valid_from_utc != self.recorded_utc:
            out["valid_from_utc"] = self.valid_from_utc
        if self.retired_utc is not None:
            out["retired_utc"] = self.retired_utc
        if self.retired_reason is not None:
            out["retired_reason"] = self.retired_reason
        if self.superseded_by is not None:
            out["superseded_by"] = self.superseded_by
        if self._record_id_explicit or self.premise_scope or self.is_retired:
            out["record_id"] = self.record_id
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MeasurementRecord:
        recorded_utc = data.get("recorded_utc") or utc_now_iso()
        raw_record_id = data.get("record_id")
        return cls(
            parent_id=data["parent_id"],
            endpoint=data["endpoint"],
            value=data["value"],
            evidence_class=data["evidence_class"],
            source=data["source"],
            recorded_utc=recorded_utc,
            metadata=dict(data.get("metadata") or {}),
            premise_scope=dict(data.get("premise_scope") or {}),
            valid_from_utc=str(data.get("valid_from_utc") or ""),
            retired_utc=data.get("retired_utc"),
            retired_reason=data.get("retired_reason"),
            superseded_by=data.get("superseded_by"),
            record_id=str(raw_record_id or ""),
            _record_id_explicit=bool(isinstance(raw_record_id, str) and raw_record_id.strip()),
        )


@dataclass(frozen=True)
class ArtifactRecord:
    """Content-addressed artifact manifest entry."""

    artifact_id: str
    kind: str
    path: str
    sha256: str
    parent_id: str | None
    producer: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "artifact_id", _require_non_empty_str(self.artifact_id, "artifact_id")
        )
        if self.kind not in ARTIFACT_KINDS:
            raise ValueError(
                f"Invalid artifact kind {self.kind!r}; expected one of {sorted(ARTIFACT_KINDS)}"
            )
        object.__setattr__(self, "path", _require_non_empty_str(self.path, "path"))
        object.__setattr__(self, "sha256", _validate_sha256(self.sha256, "sha256"))
        if self.parent_id is not None:
            cleaned = str(self.parent_id).strip()
            object.__setattr__(self, "parent_id", cleaned if cleaned else None)
        object.__setattr__(self, "producer", _require_non_empty_str(self.producer, "producer"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "kind": self.kind,
            "path": self.path,
            "sha256": self.sha256,
            "parent_id": self.parent_id,
            "producer": self.producer,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArtifactRecord:
        return cls(
            artifact_id=data["artifact_id"],
            kind=data["kind"],
            path=data["path"],
            sha256=data["sha256"],
            parent_id=data.get("parent_id"),
            producer=data["producer"],
        )


@dataclass(frozen=True)
class SubagentReceipt:
    """Bounded (<=3072 bytes UTF-8) subagent handoff receipt."""

    role: str
    run_id: str
    status: str
    summary: str
    artifacts: list[Any] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    trace_path: str = ""
    warnings: list[str] = field(default_factory=list)
    schema: str = RECEIPT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != RECEIPT_SCHEMA:
            raise ValueError(f"Invalid receipt schema {self.schema!r}; expected {RECEIPT_SCHEMA!r}")
        object.__setattr__(self, "role", _require_non_empty_str(self.role, "role"))
        object.__setattr__(self, "run_id", _require_non_empty_str(self.run_id, "run_id"))
        object.__setattr__(self, "status", _require_non_empty_str(self.status, "status"))
        if not isinstance(self.summary, str):
            raise ValueError("summary must be a string")
        if not isinstance(self.artifacts, list):
            raise ValueError("artifacts must be a list")
        if not isinstance(self.metrics, dict):
            raise ValueError("metrics must be a dict")
        if not isinstance(self.trace_path, str):
            raise ValueError("trace_path must be a string")
        if not isinstance(self.warnings, list) or not all(
            isinstance(w, str) for w in self.warnings
        ):
            raise ValueError("warnings must be a list of strings")
        payload = self.to_dict()
        _validate_json_value(payload, "receipt")
        validate_receipt_size(payload, MAX_RECEIPT_BYTES)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "role": self.role,
            "run_id": self.run_id,
            "status": self.status,
            "summary": self.summary,
            "artifacts": list(self.artifacts),
            "metrics": dict(self.metrics),
            "trace_path": self.trace_path,
            "warnings": list(self.warnings),
        }

    def byte_size(self) -> int:
        """Return canonical UTF-8 JSON byte length of this receipt."""
        return len(canonical_json_bytes(self.to_dict()))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SubagentReceipt:
        return cls(
            schema=data.get("schema", RECEIPT_SCHEMA),
            role=data["role"],
            run_id=data["run_id"],
            status=data["status"],
            summary=data.get("summary", ""),
            artifacts=list(data.get("artifacts") or []),
            metrics=dict(data.get("metrics") or {}),
            trace_path=str(data.get("trace_path") or ""),
            warnings=list(data.get("warnings") or []),
        )


@dataclass(frozen=True)
class EpisodeRecord:
    """Frozen episode export bundle (schema md-episode/1)."""

    episode_id: str
    harness_version: str
    profile: str
    task_id: str
    status: str
    passed: bool
    cost: dict[str, Any] = field(default_factory=dict)
    deliverable_sha256: str | None = None
    failures: list[str] = field(default_factory=list)
    trace_path: str = ""
    schema: str = EPISODE_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != EPISODE_SCHEMA:
            raise ValueError(f"Invalid episode schema {self.schema!r}; expected {EPISODE_SCHEMA!r}")
        object.__setattr__(
            self, "episode_id", _require_non_empty_str(self.episode_id, "episode_id")
        )
        object.__setattr__(
            self,
            "harness_version",
            _require_non_empty_str(self.harness_version, "harness_version"),
        )
        object.__setattr__(self, "profile", _require_non_empty_str(self.profile, "profile"))
        object.__setattr__(self, "task_id", _require_non_empty_str(self.task_id, "task_id"))
        object.__setattr__(self, "status", _require_non_empty_str(self.status, "status"))
        if not isinstance(self.passed, bool):
            raise ValueError("passed must be a boolean")
        if not isinstance(self.cost, dict):
            raise ValueError("cost must be a dict")
        _validate_json_value(self.cost, "cost")
        if self.deliverable_sha256 is not None:
            cleaned = self.deliverable_sha256.strip()
            object.__setattr__(
                self,
                "deliverable_sha256",
                _validate_sha256(cleaned, "deliverable_sha256") if cleaned else None,
            )
        if not isinstance(self.failures, list) or not all(
            isinstance(item, str) for item in self.failures
        ):
            raise ValueError("failures must be a list of strings")
        if not isinstance(self.trace_path, str):
            raise ValueError("trace_path must be a string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "episode_id": self.episode_id,
            "harness_version": self.harness_version,
            "profile": self.profile,
            "task_id": self.task_id,
            "status": self.status,
            "passed": self.passed,
            "cost": dict(self.cost),
            "deliverable_sha256": self.deliverable_sha256,
            "failures": list(self.failures),
            "trace_path": self.trace_path,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EpisodeRecord:
        return cls(
            schema=data.get("schema", EPISODE_SCHEMA),
            episode_id=data["episode_id"],
            harness_version=data["harness_version"],
            profile=data["profile"],
            task_id=data["task_id"],
            status=data["status"],
            passed=data["passed"],
            cost=dict(data.get("cost") or {}),
            deliverable_sha256=data.get("deliverable_sha256"),
            failures=list(data.get("failures") or []),
            trace_path=str(data.get("trace_path") or ""),
        )


@dataclass(frozen=True)
class EventRecord:
    """Append-only audit event entry for events.jsonl."""

    event_id: str
    kind: str
    recorded_utc: str
    payload: dict[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "event_id", _require_non_empty_str(self.event_id, "event_id"))
        object.__setattr__(self, "kind", _require_non_empty_str(self.kind, "kind"))
        object.__setattr__(
            self, "recorded_utc", _require_non_empty_str(self.recorded_utc, "recorded_utc")
        )
        if not isinstance(self.payload, dict):
            raise ValueError("payload must be a dict")
        _validate_json_value(self.payload, "payload")

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "kind": self.kind,
            "recorded_utc": self.recorded_utc,
            "payload": dict(self.payload),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EventRecord:
        return cls(
            event_id=data["event_id"],
            kind=data["kind"],
            recorded_utc=data.get("recorded_utc") or utc_now_iso(),
            payload=dict(data.get("payload") or {}),
        )


@dataclass(frozen=True)
class HypothesisRecord:
    """Append-only hypothesis state entry tracking relied-on vs used provenance."""

    hypothesis_id: str
    claim: str
    status: str = "active"
    relied_on_ids: list[str] = field(default_factory=list)
    used_ids: list[str] = field(default_factory=list)
    falsifying_evidence_ids: list[str] = field(default_factory=list)
    created_utc: str = field(default_factory=utc_now_iso)
    updated_utc: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "hypothesis_id", _require_non_empty_str(self.hypothesis_id, "hypothesis_id")
        )
        object.__setattr__(self, "claim", _require_non_empty_str(self.claim, "claim"))
        if self.status not in HYPOTHESIS_STATUSES:
            raise ValueError(
                f"Invalid hypothesis status {self.status!r}; "
                f"expected one of {sorted(HYPOTHESIS_STATUSES)}"
            )
        object.__setattr__(
            self, "relied_on_ids", _clean_id_list(self.relied_on_ids, "relied_on_ids")
        )
        object.__setattr__(self, "used_ids", _clean_id_list(self.used_ids, "used_ids"))
        object.__setattr__(
            self,
            "falsifying_evidence_ids",
            _clean_id_list(self.falsifying_evidence_ids, "falsifying_evidence_ids"),
        )
        object.__setattr__(
            self, "created_utc", _require_non_empty_str(self.created_utc, "created_utc")
        )
        if not isinstance(self.updated_utc, str):
            raise ValueError("updated_utc must be a string")
        resolved_updated = self.updated_utc.strip() or self.created_utc
        object.__setattr__(self, "updated_utc", resolved_updated)
        if not isinstance(self.notes, str):
            raise ValueError("notes must be a string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "claim": self.claim,
            "status": self.status,
            "relied_on_ids": list(self.relied_on_ids),
            "used_ids": list(self.used_ids),
            "falsifying_evidence_ids": list(self.falsifying_evidence_ids),
            "created_utc": self.created_utc,
            "updated_utc": self.updated_utc,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HypothesisRecord:
        created_utc = data.get("created_utc") or utc_now_iso()
        return cls(
            hypothesis_id=data["hypothesis_id"],
            claim=data["claim"],
            status=data.get("status", "active"),
            relied_on_ids=list(data.get("relied_on_ids") or []),
            used_ids=list(data.get("used_ids") or []),
            falsifying_evidence_ids=list(data.get("falsifying_evidence_ids") or []),
            created_utc=created_utc,
            updated_utc=str(data.get("updated_utc") or ""),
            notes=str(data.get("notes") or ""),
        )


@dataclass(frozen=True)
class RetirementRecord:
    """Append-only deterministic soft-retirement record for retirements.jsonl."""

    retirement_id: str
    premise_key: str
    premise_value: Any
    reason: str
    retired_utc: str = field(default_factory=utc_now_iso)
    superseded_by: str | None = None
    retired_measurement_ids: list[str] = field(default_factory=list)
    cascaded_hypothesis_ids: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "retirement_id", _require_non_empty_str(self.retirement_id, "retirement_id")
        )
        object.__setattr__(
            self, "premise_key", _require_non_empty_str(self.premise_key, "premise_key")
        )
        _validate_json_value(self.premise_value, "premise_value")
        object.__setattr__(self, "reason", _require_non_empty_str(self.reason, "reason"))
        object.__setattr__(
            self, "retired_utc", _require_non_empty_str(self.retired_utc, "retired_utc")
        )
        object.__setattr__(
            self, "superseded_by", _optional_non_empty_str(self.superseded_by, "superseded_by")
        )
        object.__setattr__(
            self,
            "retired_measurement_ids",
            _clean_id_list(self.retired_measurement_ids, "retired_measurement_ids"),
        )
        object.__setattr__(
            self,
            "cascaded_hypothesis_ids",
            _clean_id_list(self.cascaded_hypothesis_ids, "cascaded_hypothesis_ids"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "retirement_id": self.retirement_id,
            "premise_key": self.premise_key,
            "premise_value": self.premise_value,
            "reason": self.reason,
            "retired_utc": self.retired_utc,
            "superseded_by": self.superseded_by,
            "retired_measurement_ids": list(self.retired_measurement_ids),
            "cascaded_hypothesis_ids": list(self.cascaded_hypothesis_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RetirementRecord:
        retired_utc = data.get("retired_utc") or utc_now_iso()
        rid = str(data.get("retirement_id") or "").strip() or derive_retirement_id(
            premise_key=data["premise_key"],
            premise_value=data["premise_value"],
            reason=data["reason"],
            retired_utc=retired_utc,
        )
        return cls(
            retirement_id=rid,
            premise_key=data["premise_key"],
            premise_value=data["premise_value"],
            reason=data["reason"],
            retired_utc=retired_utc,
            superseded_by=data.get("superseded_by"),
            retired_measurement_ids=list(data.get("retired_measurement_ids") or []),
            cascaded_hypothesis_ids=list(data.get("cascaded_hypothesis_ids") or []),
        )
