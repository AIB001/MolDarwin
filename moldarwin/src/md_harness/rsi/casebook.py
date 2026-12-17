"""Hash-chained SIM second-order evolution casebook indexed by problem class."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CASEBOOK_SCHEMA = "md-rsi-casebook/1"
VALID_CASE_VERDICTS = frozenset({"ADMIT", "REJECT", "DEFER"})

_REQUIRED_FIELDS = (
    "case_id",
    "problem_class",
    "pack_id",
    "model",
    "harness_version",
    "hypothesis",
    "track",
    "mutation_summary",
    "expected_delta",
    "observed_delta",
    "verdict",
    "falsification_lesson",
    "eval_context",
    "prev_hash",
    "record_hash",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_case_hash(record: Mapping[str, Any]) -> str:
    """Compute deterministic SHA-256 over a case record excluding record_hash."""
    body = {k: v for k, v in record.items() if k != "record_hash"}
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


def _load_case_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in casebook {path}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"Casebook record in {path} must be a JSON object")
        records.append(parsed)
    return records


def verify_casebook_chain(path: str | Path) -> dict[str, Any]:
    """Verify schema, previous-hash linkage, and per-record integrity of casebook.jsonl."""
    case_path = Path(path).expanduser()
    if not case_path.is_file():
        return {"ok": True, "valid": True, "count": 0, "head_hash": None, "errors": []}
    try:
        records = _load_case_records(case_path)
    except ValueError as exc:
        return {"ok": False, "valid": False, "count": 0, "head_hash": None, "errors": [str(exc)]}

    errors: list[str] = []
    prev_hash: str | None = None
    for idx, record in enumerate(records):
        case_id = record.get("case_id", f"record[{idx}]")
        if record.get("schema") != CASEBOOK_SCHEMA:
            errors.append(f"{case_id}: unexpected schema {record.get('schema')!r}")
        missing = [name for name in _REQUIRED_FIELDS if name not in record]
        if missing:
            errors.append(f"{case_id}: missing fields {missing}")
        if record.get("prev_hash") != prev_hash:
            errors.append(
                f"{case_id}: prev_hash mismatch (expected {prev_hash!r}, "
                f"got {record.get('prev_hash')!r})"
            )
        recomputed = compute_case_hash(record)
        if record.get("record_hash") != recomputed:
            errors.append(
                f"{case_id}: record_hash mismatch (stored {record.get('record_hash')!r}, "
                f"recomputed {recomputed!r})"
            )
        prev_hash = record.get("record_hash")
    valid = len(errors) == 0
    return {
        "ok": valid,
        "valid": valid,
        "count": len(records),
        "head_hash": prev_hash,
        "errors": errors,
    }


def _require_text(name: str, value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"record_case requires non-empty {name!r}")
    return text


def record_case(
    path: str | Path,
    *,
    problem_class: str,
    pack_id: str,
    model: str,
    harness_version: str,
    hypothesis: str,
    track: str,
    mutation_summary: Any,
    expected_delta: Any,
    observed_delta: Any,
    verdict: str,
    falsification_lesson: str = "",
    eval_context: Mapping[str, Any] | None = None,
    case_id: str | None = None,
) -> dict[str, Any]:
    """Append one validated, hash-chained case to ``casebook.jsonl``."""
    case_path = Path(path).expanduser()
    chain = verify_casebook_chain(case_path)
    if not chain["valid"]:
        raise ValueError(f"Refusing to append to corrupted casebook chain: {chain['errors']}")

    verdict_norm = _require_text("verdict", verdict).upper()
    if verdict_norm not in VALID_CASE_VERDICTS:
        raise ValueError(
            f"verdict must be one of {sorted(VALID_CASE_VERDICTS)}, got {verdict_norm!r}"
        )
    if isinstance(expected_delta, (int, float)) and not isinstance(expected_delta, bool):
        expected_delta = float(expected_delta)
    if isinstance(observed_delta, (int, float)) and not isinstance(observed_delta, bool):
        observed_delta = float(observed_delta)

    record: dict[str, Any] = {
        "schema": CASEBOOK_SCHEMA,
        "case_id": str(case_id or f"case-{uuid.uuid4().hex[:12]}").strip(),
        "problem_class": _require_text("problem_class", problem_class),
        "pack_id": _require_text("pack_id", pack_id),
        "model": _require_text("model", model),
        "harness_version": _require_text("harness_version", harness_version),
        "hypothesis": _require_text("hypothesis", hypothesis),
        "track": _require_text("track", track),
        "mutation_summary": mutation_summary,
        "expected_delta": expected_delta,
        "observed_delta": observed_delta,
        "verdict": verdict_norm,
        "falsification_lesson": str(falsification_lesson or ""),
        "eval_context": dict(eval_context or {}),
        "recorded_utc": _utc_now_iso(),
        "prev_hash": chain["head_hash"],
    }
    record["record_hash"] = compute_case_hash(record)

    case_path.parent.mkdir(parents=True, exist_ok=True)
    with case_path.open("a", encoding="utf-8") as fh:
        fh.write(_canonical_json(record) + "\n")
    return record


def query_casebook(
    path: str | Path,
    *,
    problem_class: str | None = None,
    pack_id: str | None = None,
    model: str | None = None,
    verdict: str | None = None,
) -> list[dict[str, Any]]:
    """Return casebook entries matching optional problem-class/pack/model/verdict filters."""
    records = _load_case_records(Path(path).expanduser())
    filters = {
        "problem_class": problem_class.strip().lower() if problem_class else None,
        "pack_id": pack_id.strip().lower() if pack_id else None,
        "model": model.strip().lower() if model else None,
        "verdict": verdict.strip().upper() if verdict else None,
    }
    out: list[dict[str, Any]] = []
    for record in records:
        if filters["problem_class"] is not None and str(
            record.get("problem_class", "")
        ).lower() != filters["problem_class"]:
            continue
        if filters["pack_id"] is not None and str(record.get("pack_id", "")).lower() != filters["pack_id"]:
            continue
        if filters["model"] is not None and str(record.get("model", "")).lower() != filters["model"]:
            continue
        if filters["verdict"] is not None and str(record.get("verdict", "")).upper() != filters["verdict"]:
            continue
        out.append(record)
    return out


def build_casebook_index(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Index case records by problem_class for fast SIM lookup."""
    index: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        key = str(record.get("problem_class", "")).strip().lower()
        index.setdefault(key, []).append(record)
    return index
