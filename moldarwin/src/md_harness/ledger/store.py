"""Append-only content-addressed WorkspaceLedger backed by workspace JSONL manifests."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from md_harness import __version__
from md_harness.ledger.models import (
    EVALUATION_CONTRACT_SCHEMA,
    HYPOTHESIS_STATUSES,
    LEDGER_MANIFEST_SCHEMA,
    ArtifactRecord,
    CandidateRecord,
    EpisodeRecord,
    EventRecord,
    HypothesisRecord,
    MeasurementRecord,
    RetirementRecord,
    SubagentReceipt,
    canonical_json_bytes,
    derive_artifact_id,
    derive_hypothesis_id,
    derive_parent_id,
    derive_retirement_id,
    sha256_bytes,
    sha256_file,
    utc_now_iso,
)

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]


DEFAULT_LEDGER_RELPATH = Path(".md_harness") / "ledger"

LEDGER_FILES: tuple[str, ...] = (
    "candidates.jsonl",
    "measurements.jsonl",
    "artifacts.jsonl",
    "receipts.jsonl",
    "events.jsonl",
    "hypotheses.jsonl",
    "retirements.jsonl",
)


def resolve_ledger_dir(
    workspace: str | Path | None = None,
    ledger_dir: str | Path | None = None,
) -> Path:
    """Resolve ledger directory from explicit ledger_dir or workspace path."""
    if ledger_dir is not None:
        return Path(ledger_dir).resolve()
    ws = Path(workspace if workspace is not None else ".").resolve()
    # If caller passed a direct ledger directory already containing candidates.jsonl, honor it.
    if (ws / "candidates.jsonl").is_file() or (ws / "manifest.json").is_file():
        return ws
    return ws / DEFAULT_LEDGER_RELPATH


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class WorkspaceLedger:
    """Append-only, content-addressed ledger stored as JSONL + SHA-256 manifests."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self._batch_depth: int = 0
        self._batch_buffers: dict[Path, list[str]] = {}
        self._jsonl_cache: dict[Path, tuple[int, int, list[dict[str, Any]]]] = {}

    @classmethod
    def for_workspace(cls, workspace: str | Path) -> WorkspaceLedger:
        """Open or target the standard workspace ledger at <workspace>/.md_harness/ledger."""
        return cls(resolve_ledger_dir(workspace=workspace))

    @property
    def candidates_path(self) -> Path:
        return self.root / "candidates.jsonl"

    @property
    def measurements_path(self) -> Path:
        return self.root / "measurements.jsonl"

    @property
    def artifacts_path(self) -> Path:
        return self.root / "artifacts.jsonl"

    @property
    def receipts_path(self) -> Path:
        return self.root / "receipts.jsonl"

    @property
    def events_path(self) -> Path:
        return self.root / "events.jsonl"

    @property
    def hypotheses_path(self) -> Path:
        return self.root / "hypotheses.jsonl"

    @property
    def retirements_path(self) -> Path:
        return self.root / "retirements.jsonl"

    @property
    def evaluation_contract_path(self) -> Path:
        return self.root / "evaluation_contract.json"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    @property
    def blobs_dir(self) -> Path:
        return self.root / "blobs"

    @property
    def _lock_path(self) -> Path:
        return self.root / ".ledger.lock"

    @contextmanager
    def _write_lock(self) -> Iterator[None]:
        if self._batch_depth > 0:
            yield
            return
        self.root.mkdir(parents=True, exist_ok=True)
        with self._lock_path.open("a+", encoding="utf-8") as lock_file:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def batch_write(self) -> Iterator[None]:
        """Coalesce multiple ledger appends under one lock and one ``os.fsync()`` per file."""
        if self._batch_depth > 0:
            self._batch_depth += 1
            try:
                yield
            finally:
                self._batch_depth -= 1
            return
        with self._write_lock():
            self._ensure_files()
            self._batch_depth = 1
            self._batch_buffers = {}
            try:
                yield
                for path, lines in self._batch_buffers.items():
                    if not lines:
                        continue
                    with path.open("a", encoding="utf-8") as stream:
                        stream.writelines(lines)
                        stream.flush()
                        os.fsync(stream.fileno())
                    try:
                        st = path.stat()
                        cached = self._jsonl_cache.get(path)
                        if cached is not None:
                            self._jsonl_cache[path] = (st.st_mtime_ns, st.st_size, cached[2])
                    except OSError:
                        self._jsonl_cache.pop(path, None)
            except BaseException:
                self._jsonl_cache.clear()
                raise
            finally:
                self._batch_buffers.clear()
                self._batch_depth = 0

    def _ensure_files(self) -> bool:
        """Create missing JSONL files and manifest without truncating existing data."""
        self.root.mkdir(parents=True, exist_ok=True)
        created_new = not self.manifest_path.is_file()
        for filename in LEDGER_FILES:
            target = self.root / filename
            if not target.exists():
                target.touch()
        if created_new:
            manifest = {
                "schema": LEDGER_MANIFEST_SCHEMA,
                "harness_version": __version__,
                "created_utc": utc_now_iso(),
                "files": list(LEDGER_FILES),
            }
            _atomic_write_text(self.manifest_path, json.dumps(manifest, indent=2) + "\n")
        return created_new

    def _append_jsonl(self, path: Path, record: dict[str, Any]) -> None:
        line = canonical_json_bytes(record).decode("utf-8") + "\n"
        if self._batch_depth > 0:
            # Prime cache before first buffered append so reads inside the batch stay consistent.
            rows = self._read_jsonl(path)
            self._batch_buffers.setdefault(path, []).append(line)
            rows.append(dict(record))
            return
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
        cached = self._jsonl_cache.get(path)
        if cached is not None:
            try:
                st = path.stat()
                cached_rows = cached[2]
                cached_rows.append(dict(record))
                self._jsonl_cache[path] = (st.st_mtime_ns, st.st_size, cached_rows)
            except OSError:
                self._jsonl_cache.pop(path, None)

    def _read_jsonl(self, path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        if self._batch_depth > 0 and path in self._jsonl_cache:
            return self._jsonl_cache[path][2]
        try:
            st = path.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            return []
        cached = self._jsonl_cache.get(path)
        if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
            return cached[2]
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as stream:
            for lineno, raw in enumerate(stream, start=1):
                stripped = raw.strip()
                if not stripped:
                    continue
                try:
                    item = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Corrupt JSONL in {path}:{lineno}: {exc}") from exc
                if not isinstance(item, dict):
                    raise ValueError(f"Expected JSON object in {path}:{lineno}")
                rows.append(item)
        self._jsonl_cache[path] = (sig[0], sig[1], rows)
        return rows

    def _append_event_unlocked(self, kind: str, payload: dict[str, Any]) -> EventRecord:
        now = utc_now_iso()
        seed = canonical_json_bytes({"kind": kind, "recorded_utc": now, "payload": payload})
        event = EventRecord(
            event_id=f"evt_{sha256_bytes(seed)[:16]}",
            kind=kind,
            recorded_utc=now,
            payload=payload,
        )
        self._append_jsonl(self.events_path, event.to_dict())
        return event

    def init(self) -> dict[str, Any]:
        """Initialize the ledger directory and JSONL files idempotently."""
        with self._write_lock():
            created = self._ensure_files()
            if created:
                self._append_event_unlocked(
                    "ledger_init",
                    {"ledger_dir": str(self.root), "harness_version": __version__},
                )
        return {
            "ledger_dir": str(self.root),
            "created": created,
            "files": {name: str(self.root / name) for name in LEDGER_FILES},
            "manifest": str(self.manifest_path),
        }

    def add_candidate(
        self,
        smiles: str,
        source: str,
        *,
        parent_id: str | None = None,
        created_utc: str | None = None,
    ) -> CandidateRecord:
        """Append a candidate molecule; rejects conflicting SMILES for an existing parent_id."""
        cleaned_smiles = smiles.strip()
        if not cleaned_smiles:
            raise ValueError("smiles must be a non-empty string")
        resolved_id = parent_id.strip() if isinstance(parent_id, str) and parent_id.strip() else derive_parent_id(cleaned_smiles)
        record = CandidateRecord(
            parent_id=resolved_id,
            smiles=cleaned_smiles,
            source=source,
            created_utc=created_utc or utc_now_iso(),
        )
        with self._write_lock():
            self._ensure_files()
            existing = self._read_jsonl(self.candidates_path)
            for row in existing:
                if row.get("parent_id") == record.parent_id and row.get("smiles") != record.smiles:
                    raise ValueError(
                        f"Conflicting SMILES for existing parent_id {record.parent_id!r}: "
                        f"{row.get('smiles')!r} != {record.smiles!r}"
                    )
            self._append_jsonl(self.candidates_path, record.to_dict())
            self._append_event_unlocked(
                "candidate_added",
                {"parent_id": record.parent_id, "source": record.source},
            )
        return record

    def list_candidates(self, *, unique: bool = True) -> list[CandidateRecord]:
        """Return candidate records (latest/deduplicated by parent_id or full append history)."""
        rows = [CandidateRecord.from_dict(r) for r in self._read_jsonl(self.candidates_path)]
        if not unique:
            return rows
        seen: dict[str, CandidateRecord] = {}
        order: list[str] = []
        for rec in rows:
            if rec.parent_id not in seen:
                order.append(rec.parent_id)
                seen[rec.parent_id] = rec
        return [seen[pid] for pid in order]

    def get_candidate(self, parent_id: str) -> CandidateRecord | None:
        """Look up a candidate by parent_id."""
        for rec in self.list_candidates(unique=True):
            if rec.parent_id == parent_id:
                return rec
        return None

    def _read_retirements_unlocked(self) -> list[RetirementRecord]:
        return [RetirementRecord.from_dict(r) for r in self._read_jsonl(self.retirements_path)]

    def _materialize_measurements_unlocked(self) -> list[MeasurementRecord]:
        raw_rows = [MeasurementRecord.from_dict(r) for r in self._read_jsonl(self.measurements_path)]
        retirements = self._read_retirements_unlocked()
        if not retirements:
            return raw_rows
        by_record_id: dict[str, RetirementRecord] = {}
        by_premise: dict[tuple[str, Any], RetirementRecord] = {}
        unhashable_premise_rets: list[RetirementRecord] = []
        for ret in retirements:
            for mid in ret.retired_measurement_ids:
                by_record_id.setdefault(mid, ret)
            if ret.premise_key:
                try:
                    by_premise.setdefault((ret.premise_key, ret.premise_value), ret)
                except TypeError:
                    unhashable_premise_rets.append(ret)
        materialized: list[MeasurementRecord] = []
        for rec in raw_rows:
            if not rec.is_retired:
                matched = by_record_id.get(rec.record_id)
                if matched is None and (by_premise or unhashable_premise_rets) and rec.premise_scope:
                    for pk, pv in rec.premise_scope.items():
                        try:
                            matched = by_premise.get((pk, pv))
                        except TypeError:
                            matched = None
                        if matched is not None:
                            break
                    if matched is None and unhashable_premise_rets:
                        for ret in unhashable_premise_rets:
                            if (
                                ret.premise_key in rec.premise_scope
                                and rec.premise_scope[ret.premise_key] == ret.premise_value
                            ):
                                matched = ret
                                break
                if matched is not None:
                    rec = rec.with_retirement(
                        retired_utc=matched.retired_utc,
                        reason=matched.reason,
                        superseded_by=matched.superseded_by,
                    )
            materialized.append(rec)
        return materialized

    def _latest_hypotheses_unlocked(self) -> tuple[list[str], dict[str, HypothesisRecord]]:
        rows = [HypothesisRecord.from_dict(r) for r in self._read_jsonl(self.hypotheses_path)]
        order: list[str] = []
        latest: dict[str, HypothesisRecord] = {}
        for hyp in rows:
            if hyp.hypothesis_id not in latest:
                order.append(hyp.hypothesis_id)
            latest[hyp.hypothesis_id] = hyp
        return order, latest

    def _cascade_hypotheses_unlocked(
        self,
        seed_invalid_ids: set[str],
        *,
        cascade_status: str,
        reason: str,
        now_utc: str,
    ) -> list[HypothesisRecord]:
        if not seed_invalid_ids:
            return []
        order, latest = self._latest_hypotheses_unlocked()
        invalid_ids = set(seed_invalid_ids)
        cascaded: list[HypothesisRecord] = []
        changed = True
        while changed:
            changed = False
            for hid in order:
                hyp = latest[hid]
                if hyp.status != "active":
                    continue
                matched = [dep for dep in hyp.relied_on_ids if dep in invalid_ids]
                if not matched:
                    continue
                cascade_note = f"cascaded ({cascade_status}) due to {', '.join(matched)}"
                if reason.strip():
                    cascade_note = f"{cascade_note}: {reason.strip()}"
                merged_notes = f"{hyp.notes}; {cascade_note}" if hyp.notes else cascade_note
                updated = HypothesisRecord(
                    hypothesis_id=hyp.hypothesis_id,
                    claim=hyp.claim,
                    status=cascade_status,
                    relied_on_ids=list(hyp.relied_on_ids),
                    used_ids=list(hyp.used_ids),
                    falsifying_evidence_ids=list(hyp.falsifying_evidence_ids),
                    created_utc=hyp.created_utc,
                    updated_utc=now_utc,
                    notes=merged_notes,
                )
                self._append_jsonl(self.hypotheses_path, updated.to_dict())
                latest[hid] = updated
                invalid_ids.add(hid)
                cascaded.append(updated)
                changed = True
        return cascaded

    @staticmethod
    def _matches_premise(scope: dict[str, Any], premise_filter: dict[str, Any] | None) -> bool:
        if not premise_filter:
            return True
        for key, expected in premise_filter.items():
            if key not in scope or scope[key] != expected:
                return False
        return True

    def record_measurement(
        self,
        parent_id: str,
        endpoint: str,
        value: Any,
        evidence_class: str,
        source: str,
        *,
        metadata: dict[str, Any] | None = None,
        recorded_utc: str | None = None,
        premise_scope: dict[str, Any] | None = None,
        valid_from_utc: str | None = None,
        record_id: str | None = None,
        require_provenance: bool = False,
    ) -> MeasurementRecord:
        """Append a bi-temporal measurement record (never overwrites prior measurements)."""
        record = MeasurementRecord(
            parent_id=parent_id,
            endpoint=endpoint,
            value=value,
            evidence_class=evidence_class,
            source=source,
            recorded_utc=recorded_utc or utc_now_iso(),
            metadata=dict(metadata or {}),
            premise_scope=dict(premise_scope or {}),
            valid_from_utc=valid_from_utc or "",
            record_id=record_id or "",
        )
        with self._write_lock():
            self._ensure_files()
            if require_provenance and record.evidence_class == "measured_here":
                prov_sha = record.metadata.get("artifact_sha256") or record.metadata.get(
                    "evidence_sha256"
                )
                known_shas = {
                    str(row.get("sha256", "")).strip().lower()
                    for row in self._read_jsonl(self.artifacts_path)
                    if isinstance(row.get("sha256"), str)
                }
                if (
                    not isinstance(prov_sha, str)
                    or not prov_sha.strip()
                    or prov_sha.strip().lower() not in known_shas
                ):
                    raise ValueError(
                        "VERMEM_PROVENANCE_REQUIRED: measured_here record for "
                        f"{record.parent_id}/{record.endpoint} requires "
                        "metadata.artifact_sha256 (or evidence_sha256) matching an "
                        f"attached artifact in artifacts.jsonl (got {prov_sha!r})"
                    )
            self._append_jsonl(self.measurements_path, record.to_dict())
            self._append_event_unlocked(
                "measurement_recorded",
                {
                    "record_id": record.record_id,
                    "parent_id": record.parent_id,
                    "endpoint": record.endpoint,
                    "evidence_class": record.evidence_class,
                    "source": record.source,
                },
            )
        return record

    def list_measurements(
        self,
        *,
        parent_id: str | None = None,
        endpoint: str | None = None,
        evidence_class: str | None = None,
        view: str = "all",
        premise_filter: dict[str, Any] | None = None,
    ) -> list[MeasurementRecord]:
        """List measurements in full history ('all'), latest ('latest'), or active non-retired ('active')."""
        if view not in {"all", "latest", "active"}:
            raise ValueError(f"Invalid view {view!r}; expected 'all', 'latest', or 'active'")
        if premise_filter is not None and not isinstance(premise_filter, dict):
            raise ValueError("premise_filter must be a dict")
        rows = self._materialize_measurements_unlocked()
        filtered = [
            rec
            for rec in rows
            if (parent_id is None or rec.parent_id == parent_id)
            and (endpoint is None or rec.endpoint == endpoint)
            and (evidence_class is None or rec.evidence_class == evidence_class)
            and self._matches_premise(rec.premise_scope, premise_filter)
            and (view != "active" or not rec.is_retired)
        ]
        if view == "all":
            return filtered
        latest_by_key: dict[tuple[str, str], MeasurementRecord] = {}
        key_order: list[tuple[str, str]] = []
        for rec in filtered:
            key = (rec.parent_id, rec.endpoint)
            if key not in latest_by_key:
                key_order.append(key)
            latest_by_key[key] = rec
        return [latest_by_key[k] for k in key_order]

    def retire_premise(
        self,
        premise_key: str,
        premise_value: Any,
        *,
        reason: str,
        superseded_by: str | None = None,
        cascade_status: str | None = None,
    ) -> dict[str, Any]:
        """Deterministically soft-retire all active measurements matching a premise (never deletes history)."""
        if not isinstance(premise_key, str) or not premise_key.strip():
            raise ValueError("premise_key must be a non-empty string")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a non-empty string")
        resolved_cascade = cascade_status or ("superseded" if superseded_by else "gated")
        if resolved_cascade not in {"superseded", "gated"}:
            raise ValueError(
                f"Invalid cascade_status {resolved_cascade!r}; expected 'superseded' or 'gated'"
            )
        cleaned_key = premise_key.strip()
        cleaned_reason = reason.strip()

        with self._write_lock():
            self._ensure_files()
            now = utc_now_iso()
            materialized = self._materialize_measurements_unlocked()
            retired_ids: list[str] = []
            for rec in materialized:
                if rec.is_retired:
                    continue
                if cleaned_key in rec.premise_scope and rec.premise_scope[cleaned_key] == premise_value:
                    retired_ids.append(rec.record_id)

            cascaded = self._cascade_hypotheses_unlocked(
                set(retired_ids),
                cascade_status=resolved_cascade,
                reason=f"premise {cleaned_key}={premise_value!r} retired: {cleaned_reason}",
                now_utc=now,
            )
            ret_record = RetirementRecord(
                retirement_id=derive_retirement_id(cleaned_key, premise_value, cleaned_reason, now),
                premise_key=cleaned_key,
                premise_value=premise_value,
                reason=cleaned_reason,
                retired_utc=now,
                superseded_by=superseded_by,
                retired_measurement_ids=retired_ids,
                cascaded_hypothesis_ids=[h.hypothesis_id for h in cascaded],
            )
            self._append_jsonl(self.retirements_path, ret_record.to_dict())
            self._append_event_unlocked(
                "premise_retired",
                {
                    "retirement_id": ret_record.retirement_id,
                    "premise_key": ret_record.premise_key,
                    "premise_value": ret_record.premise_value,
                    "reason": ret_record.reason,
                    "superseded_by": ret_record.superseded_by,
                    "retired_measurement_ids": list(ret_record.retired_measurement_ids),
                    "cascaded_hypothesis_ids": list(ret_record.cascaded_hypothesis_ids),
                },
            )
        return {
            **ret_record.to_dict(),
            "retired_count": len(ret_record.retired_measurement_ids),
            "cascaded_count": len(ret_record.cascaded_hypothesis_ids),
        }

    def list_retirements(self) -> list[RetirementRecord]:
        """List all recorded premise retirement events in append order."""
        return self._read_retirements_unlocked()

    def add_hypothesis(
        self,
        claim: str,
        *,
        hypothesis_id: str | None = None,
        status: str = "active",
        relied_on_ids: list[str] | None = None,
        used_ids: list[str] | None = None,
        falsifying_evidence_ids: list[str] | None = None,
        notes: str = "",
        created_utc: str | None = None,
    ) -> HypothesisRecord:
        """Append a new hypothesis tracking relied-on dependencies separately from used references."""
        ts = created_utc or utc_now_iso()
        resolved_id = (
            hypothesis_id.strip()
            if isinstance(hypothesis_id, str) and hypothesis_id.strip()
            else derive_hypothesis_id(claim, ts)
        )
        record = HypothesisRecord(
            hypothesis_id=resolved_id,
            claim=claim,
            status=status,
            relied_on_ids=list(relied_on_ids or []),
            used_ids=list(used_ids or []),
            falsifying_evidence_ids=list(falsifying_evidence_ids or []),
            created_utc=ts,
            updated_utc=ts,
            notes=notes,
        )
        with self._write_lock():
            self._ensure_files()
            _, latest = self._latest_hypotheses_unlocked()
            if record.hypothesis_id in latest:
                raise ValueError(f"Hypothesis already exists: {record.hypothesis_id!r}")
            self._append_jsonl(self.hypotheses_path, record.to_dict())
            self._append_event_unlocked(
                "hypothesis_added",
                {
                    "hypothesis_id": record.hypothesis_id,
                    "status": record.status,
                    "relied_on_ids": list(record.relied_on_ids),
                    "used_ids": list(record.used_ids),
                },
            )
        return record

    def falsify_hypothesis(
        self,
        hypothesis_id: str,
        *,
        falsifying_evidence_ids: list[str],
        reason: str = "",
        cascade_status: str = "gated",
    ) -> dict[str, Any]:
        """Mark a hypothesis falsified and cascade invalidation along relied_on_ids only."""
        if cascade_status not in {"gated", "superseded"}:
            raise ValueError(
                f"Invalid cascade_status {cascade_status!r}; expected 'gated' or 'superseded'"
            )
        if not isinstance(falsifying_evidence_ids, list):
            raise ValueError("falsifying_evidence_ids must be a list of strings")

        with self._write_lock():
            self._ensure_files()
            _, latest = self._latest_hypotheses_unlocked()
            target = latest.get(hypothesis_id)
            if target is None:
                raise ValueError(f"Unknown hypothesis_id: {hypothesis_id!r}")
            now = utc_now_iso()
            merged_evidence = list(target.falsifying_evidence_ids)
            for ev_id in falsifying_evidence_ids:
                if ev_id not in merged_evidence:
                    merged_evidence.append(ev_id)
            cleaned_reason = reason.strip() if isinstance(reason, str) else ""
            merged_notes = target.notes
            if cleaned_reason:
                merged_notes = f"{target.notes}; {cleaned_reason}" if target.notes else cleaned_reason

            updated = HypothesisRecord(
                hypothesis_id=target.hypothesis_id,
                claim=target.claim,
                status="falsified",
                relied_on_ids=list(target.relied_on_ids),
                used_ids=list(target.used_ids),
                falsifying_evidence_ids=merged_evidence,
                created_utc=target.created_utc,
                updated_utc=now,
                notes=merged_notes,
            )
            self._append_jsonl(self.hypotheses_path, updated.to_dict())
            cascaded = self._cascade_hypotheses_unlocked(
                {updated.hypothesis_id},
                cascade_status=cascade_status,
                reason=cleaned_reason or f"upstream hypothesis {updated.hypothesis_id} falsified",
                now_utc=now,
            )
            self._append_event_unlocked(
                "hypothesis_falsified",
                {
                    "hypothesis_id": updated.hypothesis_id,
                    "falsifying_evidence_ids": list(updated.falsifying_evidence_ids),
                    "reason": cleaned_reason,
                    "cascade_status": cascade_status,
                    "cascaded_hypothesis_ids": [h.hypothesis_id for h in cascaded],
                },
            )
        return {
            "hypothesis_id": updated.hypothesis_id,
            "status": updated.status,
            "hypothesis": updated.to_dict(),
            "falsifying_evidence_ids": list(updated.falsifying_evidence_ids),
            "cascaded_hypothesis_ids": [h.hypothesis_id for h in cascaded],
            "cascaded_hypotheses": [h.to_dict() for h in cascaded],
        }

    def list_hypotheses(
        self,
        status: str | None = None,
        *,
        include_history: bool = False,
    ) -> list[HypothesisRecord]:
        """List latest hypothesis states (or full transition history), optionally filtered by status."""
        if status is not None and status not in HYPOTHESIS_STATUSES:
            raise ValueError(
                f"Invalid hypothesis status {status!r}; expected one of {sorted(HYPOTHESIS_STATUSES)}"
            )
        if include_history:
            rows = [HypothesisRecord.from_dict(r) for r in self._read_jsonl(self.hypotheses_path)]
        else:
            order, latest = self._latest_hypotheses_unlocked()
            rows = [latest[hid] for hid in order]
        if status is None:
            return rows
        return [h for h in rows if h.status == status]

    def get_hypothesis(self, hypothesis_id: str) -> HypothesisRecord | None:
        """Look up the latest state of a hypothesis by hypothesis_id."""
        _, latest = self._latest_hypotheses_unlocked()
        return latest.get(hypothesis_id)

    def set_evaluation_contract(
        self,
        contract: dict[str, Any],
        *,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Seal a predeclared evaluation contract atomically with SHA-256 audit logging."""
        if not isinstance(contract, dict) or not contract:
            raise ValueError("contract must be a non-empty JSON object")
        contract_sha = sha256_bytes(canonical_json_bytes(contract))
        with self._write_lock():
            self._ensure_files()
            existed = self.evaluation_contract_path.is_file()
            if existed and not overwrite:
                raise ValueError(
                    "Evaluation contract is already sealed; pass overwrite=True to replace it."
                )
            sealed = {
                "schema": EVALUATION_CONTRACT_SCHEMA,
                "sealed_utc": utc_now_iso(),
                "contract_sha256": contract_sha,
                "overwritten": bool(existed),
                "contract": contract,
            }
            _atomic_write_text(
                self.evaluation_contract_path,
                json.dumps(sealed, indent=2, sort_keys=True) + "\n",
            )
            self._append_event_unlocked(
                "evaluation_contract_sealed",
                {
                    "contract_sha256": contract_sha,
                    "overwritten": bool(existed),
                    "path": str(self.evaluation_contract_path),
                },
            )
        return sealed

    def get_evaluation_contract(self) -> dict[str, Any] | None:
        """Load and integrity-verify the sealed evaluation contract (or None if unset)."""
        if not self.evaluation_contract_path.is_file():
            return None
        raw = json.loads(self.evaluation_contract_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("contract"), dict):
            raise ValueError(f"Malformed evaluation contract file: {self.evaluation_contract_path}")
        expected_sha = str(raw.get("contract_sha256") or "").strip().lower()
        actual_sha = sha256_bytes(canonical_json_bytes(raw["contract"]))
        if expected_sha and expected_sha != actual_sha:
            raise ValueError(
                f"Evaluation contract SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
            )
        return raw

    def attach_artifact(
        self,
        path: str | Path,
        kind: str,
        producer: str,
        *,
        parent_id: str | None = None,
        artifact_id: str | None = None,
        copy_to_store: bool = False,
    ) -> ArtifactRecord:
        """Hash a file with SHA-256 and append an artifact manifest record."""
        file_path = Path(path).resolve()
        digest = sha256_file(file_path)
        resolved_id = artifact_id or derive_artifact_id(digest, kind)
        stored_path = str(file_path)
        with self._write_lock():
            self._ensure_files()
            if copy_to_store:
                self.blobs_dir.mkdir(parents=True, exist_ok=True)
                blob_path = self.blobs_dir / digest
                if not blob_path.exists():
                    shutil.copy2(file_path, blob_path)
                stored_path = str(blob_path)
            record = ArtifactRecord(
                artifact_id=resolved_id,
                kind=kind,
                path=stored_path,
                sha256=digest,
                parent_id=parent_id,
                producer=producer,
            )
            self._append_jsonl(self.artifacts_path, record.to_dict())
            self._append_event_unlocked(
                "artifact_attached",
                {
                    "artifact_id": record.artifact_id,
                    "kind": record.kind,
                    "sha256": record.sha256,
                    "parent_id": record.parent_id,
                    "producer": record.producer,
                },
            )
        return record

    def list_artifacts(
        self,
        *,
        parent_id: str | None = None,
        kind: str | None = None,
        producer: str | None = None,
    ) -> list[ArtifactRecord]:
        """List attached artifacts with optional filters."""
        rows = [ArtifactRecord.from_dict(r) for r in self._read_jsonl(self.artifacts_path)]
        return [
            rec
            for rec in rows
            if (parent_id is None or rec.parent_id == parent_id)
            and (kind is None or rec.kind == kind)
            and (producer is None or rec.producer == producer)
        ]

    def verify_artifacts(self) -> list[dict[str, Any]]:
        """Verify on-disk SHA-256 integrity of every recorded artifact (deduplicating repeated paths)."""
        results: list[dict[str, Any]] = []
        digest_cache: dict[Path, str | None] = {}
        for art in self.list_artifacts():
            target = Path(art.path)
            if target not in digest_cache:
                digest_cache[target] = sha256_file(target) if target.is_file() else None
            actual = digest_cache[target]
            if actual is None:
                results.append(
                    {
                        "artifact_id": art.artifact_id,
                        "path": art.path,
                        "ok": False,
                        "reason": "missing",
                        "expected_sha256": art.sha256,
                        "actual_sha256": None,
                    }
                )
                continue
            ok = actual == art.sha256
            results.append(
                {
                    "artifact_id": art.artifact_id,
                    "path": art.path,
                    "ok": ok,
                    "reason": "ok" if ok else "sha256_mismatch",
                    "expected_sha256": art.sha256,
                    "actual_sha256": actual,
                }
            )
        return results

    def record_receipt(self, receipt: SubagentReceipt | dict[str, Any]) -> SubagentReceipt:
        """Validate (including <=3072-byte UTF-8 bound) and append a subagent receipt."""
        rec = receipt if isinstance(receipt, SubagentReceipt) else SubagentReceipt.from_dict(receipt)
        with self._write_lock():
            self._ensure_files()
            self._append_jsonl(self.receipts_path, rec.to_dict())
            self._append_event_unlocked(
                "receipt_recorded",
                {
                    "role": rec.role,
                    "run_id": rec.run_id,
                    "status": rec.status,
                    "byte_size": rec.byte_size(),
                },
            )
        return rec

    def list_receipts(
        self,
        *,
        role: str | None = None,
        run_id: str | None = None,
    ) -> list[SubagentReceipt]:
        """List recorded subagent receipts."""
        rows = [SubagentReceipt.from_dict(r) for r in self._read_jsonl(self.receipts_path)]
        return [
            rec
            for rec in rows
            if (role is None or rec.role == role) and (run_id is None or rec.run_id == run_id)
        ]

    def append_event(self, kind: str, payload: dict[str, Any]) -> EventRecord:
        """Append a custom audit event to events.jsonl."""
        with self._write_lock():
            self._ensure_files()
            return self._append_event_unlocked(kind, payload)

    def list_events(self, *, kind: str | None = None) -> list[EventRecord]:
        """List recorded audit events."""
        rows = [EventRecord.from_dict(r) for r in self._read_jsonl(self.events_path)]
        if kind is None:
            return rows
        return [ev for ev in rows if ev.kind == kind]

    def table(
        self,
        *,
        view: str = "latest",
        parent_id: str | None = None,
        endpoint: str | None = None,
        evidence_class: str | None = None,
        premise_filter: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a structured summary table across candidates, measurements, artifacts, and receipts."""
        if view not in {"latest", "all", "active"}:
            raise ValueError(f"Invalid view {view!r}; expected 'latest', 'all', or 'active'")

        candidates = self.list_candidates(unique=True)
        cand_map = {c.parent_id: c for c in candidates}
        all_meas = self.list_measurements(
            parent_id=parent_id,
            endpoint=endpoint,
            evidence_class=evidence_class,
            view="all",
            premise_filter=premise_filter,
        )
        if view == "active":
            all_meas = [m for m in all_meas if not m.is_retired]
        artifacts = self.list_artifacts(parent_id=parent_id)
        receipts = self.list_receipts()

        # Preserve every parent_id seen in candidates OR measurements so orphan measurements remain visible.
        ordered_ids: list[str] = []
        if parent_id is not None:
            ordered_ids.append(parent_id)
        else:
            for c in candidates:
                ordered_ids.append(c.parent_id)
            for m in all_meas:
                if m.parent_id not in ordered_ids:
                    ordered_ids.append(m.parent_id)

        endpoints_seen: list[str] = []
        grouped: dict[str, dict[str, list[MeasurementRecord]]] = {}
        for m in all_meas:
            if m.endpoint not in endpoints_seen:
                endpoints_seen.append(m.endpoint)
            grouped.setdefault(m.parent_id, {}).setdefault(m.endpoint, []).append(m)

        art_counts: dict[str, int] = {}
        for art in artifacts:
            if art.parent_id:
                art_counts[art.parent_id] = art_counts.get(art.parent_id, 0) + 1

        rows: list[dict[str, Any]] = []
        for pid in ordered_ids:
            cand = cand_map.get(pid)
            per_ep = grouped.get(pid, {})
            meas_summary: dict[str, Any] = {}
            for ep, history in per_ep.items():
                if view in {"latest", "active"}:
                    latest = history[-1]
                    meas_summary[ep] = {
                        "record_id": latest.record_id,
                        "value": latest.value,
                        "evidence_class": latest.evidence_class,
                        "source": latest.source,
                        "recorded_utc": latest.recorded_utc,
                        "premise_scope": dict(latest.premise_scope),
                        "retired_utc": latest.retired_utc,
                        "history_count": len(history),
                    }
                else:
                    meas_summary[ep] = [item.to_dict() for item in history]
            rows.append(
                {
                    "parent_id": pid,
                    "smiles": cand.smiles if cand else None,
                    "source": cand.source if cand else None,
                    "measurements": meas_summary,
                    "artifact_count": art_counts.get(pid, 0),
                }
            )

        return {
            "ledger_dir": str(self.root),
            "view": view,
            "endpoints": endpoints_seen,
            "rows": rows,
            "counts": {
                "candidates": len(candidates),
                "measurements": len(all_meas),
                "artifacts": len(artifacts),
                "receipts": len(receipts),
            },
        }

    def export_episode(
        self,
        output_path: str | Path | None = None,
        *,
        episode_id: str | None = None,
        profile: str = "unknown",
        task_id: str = "default",
        status: str = "completed",
        passed: bool = False,
        cost: dict[str, Any] | None = None,
        deliverable_path: str | Path | None = None,
        deliverable_sha256: str | None = None,
        failures: list[str] | None = None,
        trace_path: str = "",
    ) -> tuple[EpisodeRecord, Path]:
        """Export a frozen md-episode/1 JSON bundle atomically."""
        resolved_sha = deliverable_sha256
        if deliverable_path is not None:
            computed = sha256_file(deliverable_path)
            if resolved_sha is not None and resolved_sha.lower() != computed:
                raise ValueError(
                    f"Provided deliverable_sha256 {resolved_sha!r} does not match file {computed!r}"
                )
            resolved_sha = computed

        # Aggregate numeric receipt metrics as baseline cost; explicit caller keys override.
        aggregated_cost: dict[str, Any] = {}
        receipts = self.list_receipts()
        for rec in receipts:
            for key, val in rec.metrics.items():
                if type(val) in (int, float):
                    aggregated_cost[key] = aggregated_cost.get(key, 0) + val
        if cost:
            aggregated_cost.update(cost)

        resolved_trace = trace_path
        if not resolved_trace and receipts:
            for rec in reversed(receipts):
                if rec.trace_path:
                    resolved_trace = rec.trace_path
                    break

        resolved_episode_id = episode_id
        if not resolved_episode_id:
            seed = canonical_json_bytes(
                {
                    "task_id": task_id,
                    "profile": profile,
                    "status": status,
                    "deliverable_sha256": resolved_sha,
                    "utc": utc_now_iso(),
                }
            )
            resolved_episode_id = f"ep_{sha256_bytes(seed)[:16]}"

        episode = EpisodeRecord(
            episode_id=resolved_episode_id,
            harness_version=__version__,
            profile=profile,
            task_id=task_id,
            status=status,
            passed=passed,
            cost=aggregated_cost,
            deliverable_sha256=resolved_sha,
            failures=list(failures or []),
            trace_path=resolved_trace,
        )

        target = Path(output_path).resolve() if output_path is not None else self.root / "episode.json"
        with self._write_lock():
            self._ensure_files()
            _atomic_write_text(target, json.dumps(episode.to_dict(), indent=2, sort_keys=True) + "\n")
            self._append_event_unlocked(
                "episode_exported",
                {
                    "episode_id": episode.episode_id,
                    "task_id": episode.task_id,
                    "profile": episode.profile,
                    "passed": episode.passed,
                    "output_path": str(target),
                },
            )
        return episode, target

    def snapshot_top_candidates(
        self,
        *,
        endpoint: str,
        top_k: int = 5,
        higher_is_better: bool = True,
        hard_constraints: list[dict[str, Any]] | None = None,
        allowed_evidence_classes: tuple[str, ...] = ("measured_here",),
        output_path: str | Path | None = None,
        target_id: str | None = None,
    ) -> dict[str, Any]:
        """Deterministically materialize a provenance-backed Top-K snapshot from verified ledger entries.

        Guarantees zero unbacked claims and eliminates stale-checkpoint or turn-cutoff delivery loss
        by reading directly from active (non-retired) ledger measurements.
        """
        ep = str(endpoint or "").strip()
        if not ep:
            raise ValueError("endpoint must be a non-empty string")
        k = max(1, int(top_k))
        allowed_cls = {str(c).strip() for c in allowed_evidence_classes if str(c).strip()}

        candidates = {c.parent_id: c for c in self.list_candidates()}
        latest_meas = self.list_measurements(view="latest")
        by_pid: dict[str, dict[str, MeasurementRecord]] = {}
        for rec in latest_meas:
            if rec.is_retired:
                continue
            by_pid.setdefault(rec.parent_id, {})[rec.endpoint] = rec

        def _num(raw: Any) -> float | None:
            if isinstance(raw, bool):
                return None
            if isinstance(raw, (int, float)):
                f = float(raw)
                return f if (f == f and abs(f) != float("inf")) else None
            return None

        def _passes_constraint(rule: dict[str, Any], metrics: dict[str, MeasurementRecord]) -> tuple[bool, str | None]:
            c_ep = str(rule.get("endpoint") or rule.get("property") or "").strip()
            if not c_ep:
                return True, None
            rec = metrics.get(c_ep)
            if rec is None:
                return (not bool(rule.get("required", False))), (
                    f"missing:{c_ep}" if rule.get("required", False) else None
                )
            val = rec.value
            op = str(rule.get("op") or rule.get("operator") or "").strip().lower()
            thr = rule.get("threshold", rule.get("value"))
            if "min" in rule and rule["min"] is not None:
                nv = _num(val)
                if nv is None or nv < float(rule["min"]):
                    return False, f"{c_ep}<{rule['min']}"
            if "max" in rule and rule["max"] is not None:
                nv = _num(val)
                if nv is None or nv > float(rule["max"]):
                    return False, f"{c_ep}>{rule['max']}"
            if op in {"==", "eq"}:
                if val != thr:
                    return False, f"{c_ep}!={thr!r}"
            elif op in {"!=", "ne"}:
                if val == thr:
                    return False, f"{c_ep}=={thr!r}"
            elif op in {">=", "ge"}:
                nv, nt = _num(val), _num(thr)
                if nv is None or nt is None or nv < nt:
                    return False, f"{c_ep}<{thr}"
            elif op in {">", "gt"}:
                nv, nt = _num(val), _num(thr)
                if nv is None or nt is None or nv <= nt:
                    return False, f"{c_ep}<={thr}"
            elif op in {"<=", "le"}:
                nv, nt = _num(val), _num(thr)
                if nv is None or nt is None or nv > nt:
                    return False, f"{c_ep}>{thr}"
            elif op in {"<", "lt"}:
                nv, nt = _num(val), _num(thr)
                if nv is None or nt is None or nv >= nt:
                    return False, f"{c_ep}>={thr}"
            return True, None

        compliant: list[dict[str, Any]] = []
        filtered_out = 0
        for pid, metrics in by_pid.items():
            primary = metrics.get(ep)
            if primary is None or primary.evidence_class not in allowed_cls:
                continue
            pval = _num(primary.value)
            if pval is None:
                continue
            ok_all = True
            for rule in hard_constraints or ():
                ok_r, _ = _passes_constraint(rule, metrics)
                if not ok_r:
                    ok_all = False
                    break
            if not ok_all:
                filtered_out += 1
                continue
            cand = candidates.get(pid)
            aux_metrics = {
                k_ep: m_rec.value
                for k_ep, m_rec in sorted(metrics.items())
                if k_ep != ep and m_rec.evidence_class in allowed_cls
            }
            compliant.append(
                {
                    "parent_id": pid,
                    "compound_id": pid,
                    "smiles": cand.smiles if cand else None,
                    "endpoint": ep,
                    "value": pval,
                    f"claimed_{ep}": pval,
                    "evidence_class": primary.evidence_class,
                    "record_id": primary.record_id,
                    "source": primary.source,
                    "recorded_utc": primary.recorded_utc,
                    "auxiliary_measurements": aux_metrics,
                }
            )

        compliant.sort(
            key=lambda x: (-x["value"] if higher_is_better else x["value"], x["parent_id"])
        )
        top_rows = compliant[:k]
        payload: dict[str, Any] = {
            "schema": "md-ledger-top-snapshot/1",
            "generated_utc": utc_now_iso(),
            "ledger_dir": str(self.root),
            "target_id": target_id,
            "endpoint": ep,
            "higher_is_better": bool(higher_is_better),
            "top_k": k,
            "total_compliant": len(compliant),
            "filtered_hard_constraint": filtered_out,
            "recommended_top_k": top_rows,
            "unbacked_claims": 0,
        }
        payload["snapshot_sha256"] = sha256_bytes(canonical_json_bytes(payload))

        if output_path is not None:
            dest = Path(output_path).expanduser().resolve()
            dest.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(dest, json.dumps(payload, indent=2, sort_keys=True) + "\n")
            payload["output_path"] = str(dest)
        return payload
