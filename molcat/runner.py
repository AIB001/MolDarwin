"""Thin MolCat pillar runner: compile declarative filter spec -> cascade, run doctor/screen/export, emit <=3072B receipt."""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROLE = "molcat"
ENV_MOLCAT_BIN = "MOLCAT_BIN"
ENV_MOLDARWIN_LEDGER_DIR = "MOLDARWIN_LEDGER_DIR"

_GPU_PLUGIN_TOKENS = ("gpu", "dock", "diffdock", "vina", "gnina", "boltz")
_ALLOWED_GATE_DIRECTIONS = frozenset(
    {
        "higher_better",
        "lower_better",
        "window",
        "eq",
        "in",
        "not_in",
        "exclude",
        "include",
        "veto",
        "score",
    }
)
_SCORE_GATE_KEYS = ("score", "weight", "rank", "rank_by", "scoring")
_QUARANTINE_FILENAME = "quarantined_records.json"
_RESULT_FILE_CANDIDATES = (
    "results.json",
    "screen_results.json",
    "screen_output.json",
    "screen/results.json",
)


def _load_harness_dispatch() -> tuple[Any, Any, Any]:
    try:
        from md_harness.dispatch.subagent_runner import (
            build_bounded_receipt,
            sha256_file,
            write_receipt,
        )
    except ImportError:
        harness_src = Path(__file__).resolve().parent.parent / "moldarwin" / "src"
        if str(harness_src) not in sys.path:
            sys.path.insert(0, str(harness_src))
        from md_harness.dispatch.subagent_runner import (
            build_bounded_receipt,
            sha256_file,
            write_receipt,
        )
    return build_bounded_receipt, sha256_file, write_receipt


def _load_gpu_lease() -> tuple[Any, Any]:
    try:
        from md_harness.dispatch.gpu_lease import GpuLeaseError, GpuLeaseManager
    except ImportError:
        harness_src = Path(__file__).resolve().parent.parent / "moldarwin" / "src"
        if str(harness_src) not in sys.path:
            sys.path.insert(0, str(harness_src))
        from md_harness.dispatch.gpu_lease import GpuLeaseError, GpuLeaseManager
    return GpuLeaseError, GpuLeaseManager


def _load_harness_ledger() -> tuple[Any, Any, Any]:
    try:
        from md_harness.ledger.models import ARTIFACT_KINDS
        from md_harness.ledger.store import WorkspaceLedger, resolve_ledger_dir
    except ImportError:
        harness_src = Path(__file__).resolve().parent.parent / "moldarwin" / "src"
        if str(harness_src) not in sys.path:
            sys.path.insert(0, str(harness_src))
        from md_harness.ledger.models import ARTIFACT_KINDS
        from md_harness.ledger.store import WorkspaceLedger, resolve_ledger_dir
    return ARTIFACT_KINDS, WorkspaceLedger, resolve_ledger_dir


def _infer_artifact_kind(path: Path, raw_kind: Any, allowed_kinds: Any) -> str:
    if isinstance(raw_kind, str) and raw_kind in allowed_kinds:
        return raw_kind
    suffix = path.suffix.lower()
    if suffix == ".pdb" and "pdb" in allowed_kinds:
        return "pdb"
    if suffix in {".sdf", ".mol", ".sd"} and "sdf" in allowed_kinds:
        return "sdf"
    if suffix in {".cif", ".mmcif"} and "cif" in allowed_kinds:
        return "cif"
    if suffix == ".parquet" and "parquet" in allowed_kinds:
        return "parquet"
    return "other"


def _commit_receipt_to_ledger(
    receipt: Mapping[str, Any],
    ledger_dir_raw: str | Path | None,
) -> None:
    resolved_raw = ledger_dir_raw
    if resolved_raw is None or (isinstance(resolved_raw, str) and not resolved_raw.strip()):
        env_val = os.environ.get(ENV_MOLDARWIN_LEDGER_DIR, "").strip()
        resolved_raw = env_val or None
    if resolved_raw is None:
        return

    allowed_kinds, ledger_cls, resolve_fn = _load_harness_ledger()
    ledger = ledger_cls(resolve_fn(ledger_dir=Path(resolved_raw).expanduser()))
    ledger.init()
    ledger.record_receipt(dict(receipt))

    existing_paths = {
        str(Path(a.path).resolve()) for a in ledger.list_artifacts(producer=ROLE)
    }
    for item in receipt.get("artifacts") or []:
        if isinstance(item, Mapping):
            raw_path = item.get("path")
            raw_kind = item.get("kind")
        elif isinstance(item, str):
            raw_path = item
            raw_kind = None
        else:
            continue
        if not raw_path or not str(raw_path).strip():
            continue
        art_path = Path(str(raw_path)).expanduser()
        if not art_path.is_file():
            continue
        resolved_art = str(art_path.resolve())
        if resolved_art in existing_paths:
            continue
        kind = _infer_artifact_kind(art_path, raw_kind, allowed_kinds)
        ledger.attach_artifact(art_path, kind=kind, producer=ROLE)
        existing_paths.add(resolved_art)


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _try_parse_json(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        return None
    return None


def _criterion_is_score(criterion: Mapping[str, Any]) -> bool:
    for key in _SCORE_GATE_KEYS:
        if key in criterion and criterion.get(key) is not None:
            return True
    config = criterion.get("config")
    if isinstance(config, Mapping):
        if any(key in config for key in _SCORE_GATE_KEYS):
            return True
    gate = criterion.get("gate")
    if isinstance(gate, Mapping):
        for key in ("kind", "type", "mode"):
            raw = gate.get(key)
            if isinstance(raw, str) and raw.strip().lower() in {"score", "soft", "rank", "ranking"}:
                return True
    return False


def _normalize_gate_kind(criterion: Mapping[str, Any]) -> str:
    gate = criterion.get("gate")
    explicit: str | None = None
    if isinstance(gate, Mapping):
        for key in ("kind", "type"):
            raw = gate.get(key)
            if isinstance(raw, str) and raw.strip():
                explicit = raw.strip().lower()
                break
    if explicit in {"score", "soft", "rank", "ranking", "weight"}:
        return "score"
    if explicit in {"veto", "hard", "gate", "cutoff", "filter", "include", "exclude"}:
        return "veto"
    return "score" if _criterion_is_score(criterion) else "veto"


def _validate_and_tag_funnel(
    cascade: dict[str, Any], *, enforce_nonempty: bool
) -> dict[str, Any]:
    """GSR funnel validation: reject empty/invalid tiers and tag veto vs score gates."""
    tiers = cascade.get("tiers")
    if not tiers:
        if enforce_nonempty:
            raise ValueError("GSR funnel requires at least one non-empty tier")
        cascade["funnel"] = {
            "schema": "gsr-funnel/1",
            "tiers": 0,
            "veto_gates": 0,
            "score_gates": 0,
        }
        return cascade
    if not isinstance(tiers, list):
        raise ValueError("Cascade 'tiers' must be a list")

    total_veto = 0
    total_score = 0
    for tier_index, tier in enumerate(tiers):
        if not isinstance(tier, Mapping):
            raise ValueError(f"Tier #{tier_index} must be a JSON object")
        tier_id = str(tier.get("id") or f"tier_{tier_index + 1}")
        criteria = tier.get("criteria")
        if criteria is None:
            raise ValueError(f"Tier {tier_id!r} is missing a 'criteria' list")
        if not isinstance(criteria, list):
            raise ValueError(f"Tier {tier_id!r} 'criteria' must be a list")
        if not criteria:
            raise ValueError(f"Tier {tier_id!r} has empty criteria; GSR funnel rejects it")
        veto_count = 0
        score_count = 0
        for crit_index, criterion in enumerate(criteria):
            if not isinstance(criterion, Mapping):
                raise ValueError(
                    f"Tier {tier_id!r} criterion #{crit_index} must be a JSON object"
                )
            crit_id = str(criterion.get("id") or f"criterion_{crit_index + 1}")
            plugin = criterion.get("plugin")
            if not isinstance(plugin, str) or not plugin.strip():
                raise ValueError(
                    f"Tier {tier_id!r} criterion {crit_id!r} requires a non-empty 'plugin'"
                )
            gate = criterion.get("gate")
            if gate is not None and not isinstance(gate, Mapping):
                raise ValueError(
                    f"Tier {tier_id!r} criterion {crit_id!r} 'gate' must be a JSON object"
                )
            if isinstance(gate, Mapping):
                direction = gate.get("direction")
                if direction is not None:
                    normalized = str(direction).strip().lower()
                    if normalized not in _ALLOWED_GATE_DIRECTIONS:
                        raise ValueError(
                            f"Tier {tier_id!r} criterion {crit_id!r} gate direction "
                            f"{direction!r} is invalid"
                        )
                for label in ("min", "max"):
                    bound = gate.get(label)
                    if bound is None:
                        continue
                    if isinstance(bound, bool) or not isinstance(bound, (int, float)):
                        raise ValueError(
                            f"Tier {tier_id!r} criterion {crit_id!r} gate {label} must be numeric"
                        )
                    if not math.isfinite(float(bound)):
                        raise ValueError(
                            f"Tier {tier_id!r} criterion {crit_id!r} gate {label} must be finite"
                        )
                lower = gate.get("min")
                upper = gate.get("max")
                if lower is not None and upper is not None and float(lower) > float(upper):
                    raise ValueError(
                        f"Tier {tier_id!r} criterion {crit_id!r} gate min>max "
                        f"({lower} > {upper})"
                    )
            gate_kind = _normalize_gate_kind(criterion)
            criterion["gate_kind"] = gate_kind
            if gate_kind == "veto":
                veto_count += 1
            else:
                score_count += 1
        tier["gate_summary"] = {
            "id": tier_id,
            "veto": veto_count,
            "score": score_count,
            "total": veto_count + score_count,
        }
        total_veto += veto_count
        total_score += score_count

    cascade["funnel"] = {
        "schema": "gsr-funnel/1",
        "tiers": len(tiers),
        "veto_gates": total_veto,
        "score_gates": total_score,
    }
    return cascade


def cascade_requires_gpu(cascade: Mapping[str, Any]) -> list[str]:
    """Return reasons a compiled cascade needs GPU leasable slots."""
    reasons: list[str] = []

    def _scan_steps(steps: Any, where: str) -> None:
        if not isinstance(steps, list):
            return
        for step in steps:
            if not isinstance(step, Mapping):
                continue
            plugin = str(step.get("plugin") or "").lower()
            if any(token in plugin for token in _GPU_PLUGIN_TOKENS):
                reasons.append(f"{where}:{plugin}")
            if step.get("requires_gpu") is True:
                reasons.append(f"{where}:requires_gpu")

    for tier in cascade.get("tiers") or []:
        if not isinstance(tier, Mapping):
            continue
        _scan_steps(tier.get("criteria"), "criterion")
    finalize = cascade.get("finalize")
    if isinstance(finalize, Mapping):
        _scan_steps(finalize.get("steps"), "finalize")
    metadata = cascade.get("metadata")
    if isinstance(metadata, Mapping) and metadata.get("requires_gpu") is True:
        reasons.append("metadata:requires_gpu")
    if cascade.get("requires_gpu") is True:
        reasons.append("cascade:requires_gpu")
    return sorted(dict.fromkeys(reasons))


def _slice_library(library_path: Path, scratch_path: Path, *, limit: int = 5) -> int:
    """Stream up to ``limit`` molecules from ``library_path`` into ``scratch_path`` without loading the full file."""
    suffix = library_path.suffix.lower()
    scratch_path.parent.mkdir(parents=True, exist_ok=True)
    cap = max(0, int(limit))
    if suffix in {".sdf", ".mol", ".sd"}:
        selected: list[str] = []
        current: list[str] = []
        with library_path.open("r", encoding="utf-8", errors="replace") as handle:
            for raw_line in handle:
                line = raw_line.rstrip("\r\n")
                if line.strip() == "$$$$":
                    if current:
                        selected.append("\n".join(current))
                        current = []
                        if len(selected) >= cap:
                            break
                else:
                    current.append(line)
        if len(selected) < cap and current and "\n".join(current).strip():
            selected.append("\n".join(current))
        scratch_path.write_text(
            "".join(f"{block}\n$$$$\n" for block in selected[:cap]), encoding="utf-8"
        )
        return len(selected[:cap])

    header: list[str] = []
    data_lines: list[str] = []
    with library_path.open("r", encoding="utf-8", errors="replace") as handle:
        first_seen = False
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            if not first_seen:
                first_seen = True
                lower = line.lower()
                if "smiles" in lower or "parent_id" in lower or "candidate_id" in lower:
                    header.append(line)
                    continue
            if line.strip():
                data_lines.append(line)
                if len(data_lines) >= cap:
                    break
    scratch_path.write_text(
        "\n".join([*header, *data_lines]) + ("\n" if (header or data_lines) else ""),
        encoding="utf-8",
    )
    return len(data_lines)


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _iter_quarantine_scalars(row: Mapping[str, Any]) -> list[tuple[str, Any]]:
    scalars: list[tuple[str, Any]] = []
    for key, value in row.items():
        if isinstance(value, Mapping):
            for sub_key, sub_val in value.items():
                scalars.append((f"{key}.{sub_key}", sub_val))
        else:
            scalars.append((str(key), value))
    return scalars


def _row_quarantine_reasons(row: Any) -> list[dict[str, str]]:
    if not isinstance(row, Mapping):
        return [
            {
                "code": "ROW_NOT_OBJECT",
                "field": None,
                "detail": f"expected JSON object, got {type(row).__name__}",
            }
        ]
    reasons: list[dict[str, str]] = []
    for field_name, value in _iter_quarantine_scalars(row):
        if isinstance(value, float) and not math.isfinite(value):
            reasons.append(
                {
                    "code": "NON_FINITE_VALUE",
                    "field": field_name,
                    "detail": f"{field_name}={value}",
                }
            )
        elif isinstance(value, str) and value.strip().lower() in {
            "nan",
            "inf",
            "-inf",
            "infinity",
            "-infinity",
        }:
            reasons.append(
                {
                    "code": "NON_FINITE_VALUE",
                    "field": field_name,
                    "detail": f"{field_name}={value!r}",
                }
            )
    status = row.get("status")
    if isinstance(status, str) and status.strip().lower() in {
        "failed",
        "error",
        "blocked",
        "invalid",
        "rejected",
        "nan",
    }:
        reasons.append(
            {"code": "FAILED_STATUS", "field": "status", "detail": f"status={status!r}"}
        )
    if row.get("valid") is False or row.get("ok") is False:
        reasons.append(
            {"code": "MARKED_INVALID", "field": "valid", "detail": "row flagged invalid"}
        )
    identity_keys = ("parent_id", "candidate_id", "id", "smiles", "molecule", "molblock")
    if not any(
        isinstance(row.get(key), str) and row.get(key).strip() for key in identity_keys
    ):
        reasons.append(
            {
                "code": "MISSING_IDENTITY",
                "field": "identity",
                "detail": "no parent_id/candidate_id/smiles present",
            }
        )
    return reasons


def _load_result_rows(path: Path) -> list[Any] | None:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, Mapping):
        for key in ("records", "results", "molecules", "compounds", "rows", "candidates"):
            rows = data.get(key)
            if isinstance(rows, list):
                return rows
    return None


def quarantine_malformed_records(
    run_dir: Path, *, result_candidates: Sequence[str] = _RESULT_FILE_CANDIDATES
) -> dict[str, Any]:
    """Isolate malformed/NaN screening rows into ``quarantined_records.json``."""
    source_path: Path | None = None
    for candidate in result_candidates:
        path = run_dir / candidate
        if path.is_file():
            source_path = path
            break
    if source_path is None:
        return {
            "quarantined_count": 0,
            "source_path": None,
            "quarantine_path": None,
            "reason_counts": {},
            "checked": False,
        }

    quarantine_path = run_dir / _QUARANTINE_FILENAME
    quarantined: list[dict[str, Any]] = []
    try:
        rows = _load_result_rows(source_path)
    except (OSError, json.JSONDecodeError) as exc:
        quarantined.append(
            {
                "record_index": 0,
                "reason_codes": ["UNPARSEABLE_RESULTS_JSON"],
                "reasons": [
                    {
                        "code": "UNPARSEABLE_RESULTS_JSON",
                        "field": None,
                        "detail": str(exc),
                    }
                ],
                "record": None,
            }
        )
        rows = []
    for index, row in enumerate(rows or []):
        reasons = _row_quarantine_reasons(row)
        if not reasons:
            continue
        quarantined.append(
            {
                "record_index": index,
                "reason_codes": [reason["code"] for reason in reasons],
                "reasons": reasons,
                "record": _json_safe(row),
            }
        )

    reason_counts: dict[str, int] = {}
    for item in quarantined:
        for code in item["reason_codes"]:
            reason_counts[code] = reason_counts.get(code, 0) + 1
    payload = {
        "schema": "md-molcat-quarantine/1",
        "source_path": str(source_path),
        "quarantined_count": len(quarantined),
        "reason_counts": reason_counts,
        "records": quarantined,
    }
    quarantine_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "quarantined_count": len(quarantined),
        "source_path": str(source_path),
        "quarantine_path": str(quarantine_path),
        "reason_counts": reason_counts,
        "checked": True,
    }


def compile_filter_spec_to_cascade(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Compile a declarative JSON filter spec into a MolCat v2 CascadeConfig JSON."""
    if spec.get("kind") == "cascade" and spec.get("schema_version") == 2:
        name = str(spec.get("name") or "").strip()
        if not name:
            raise ValueError("Cascade config 'name' must be non-empty")
        cascade = dict(spec)
        if isinstance(spec.get("tiers"), list):
            cascade["tiers"] = [
                (
                    {
                        **dict(tier),
                        "criteria": [
                            dict(crit) if isinstance(crit, Mapping) else crit
                            for crit in (tier.get("criteria") or [])
                        ],
                    }
                    if isinstance(tier, Mapping)
                    else tier
                )
                for tier in spec["tiers"]
            ]
        return _validate_and_tag_funnel(cascade, enforce_nonempty="tiers" in spec)

    name = str(spec.get("name") or "").strip()
    if not name:
        raise ValueError("Declarative filter spec requires a non-empty 'name'")

    raw_lib = spec.get("library")
    library_cfg: dict[str, Any] = {"format": "auto"}
    if isinstance(raw_lib, Mapping):
        for key in (
            "path",
            "format",
            "smiles_column",
            "id_column",
            "delimiter",
            "has_header",
            "sheet_name",
            "skip_rows",
            "batch_size",
        ):
            if raw_lib.get(key) is not None:
                library_cfg[key] = raw_lib[key]
    elif isinstance(raw_lib, str) and raw_lib.strip():
        library_cfg["path"] = str(Path(raw_lib).expanduser().resolve())

    ingest_cfg = dict(
        spec.get("ingest")
        or {
            "id": "ingest_library",
            "plugin": "ingest.delimited_smiles@0.1.0",
            "config": {},
        }
    )
    standardize_cfg = spec.get("standardize")
    if standardize_cfg is None and spec.get("enable_standardize", True):
        standardize_cfg = {
            "id": "standardize_parents",
            "plugin": "standardize.rdkit_parent@0.1.0",
            "config": {},
        }

    tiers: list[dict[str, Any]] = []
    tier_declared = isinstance(spec.get("tiers"), list) or isinstance(spec.get("filters"), list)
    if isinstance(spec.get("tiers"), list):
        for idx, tier in enumerate(spec["tiers"]):
            if not isinstance(tier, Mapping):
                raise ValueError(f"Tier #{idx} must be a JSON object")
            tiers.append(
                {
                    **dict(tier),
                    "criteria": [
                        dict(crit) if isinstance(crit, Mapping) else crit
                        for crit in (tier.get("criteria") or [])
                    ],
                }
            )
    elif isinstance(spec.get("filters"), list):
        raw_filters = spec["filters"]
        criteria: list[dict[str, Any]] = []
        for idx, flt in enumerate(raw_filters):
            if not isinstance(flt, Mapping):
                raise ValueError(f"Filter #{idx} must be a JSON object")
            cid = str(flt.get("id") or f"filter_{idx + 1}")
            plugin = str(flt.get("plugin") or "").strip()
            if not plugin:
                raise ValueError(f"Filter {cid!r} requires a 'plugin' identifier")
            crit: dict[str, Any] = {
                "id": cid,
                "plugin": plugin,
                "enabled": bool(flt.get("enabled", True)),
                "config": dict(flt.get("config") or flt.get("params") or {}),
            }
            if isinstance(flt.get("gate"), Mapping):
                crit["gate"] = dict(flt["gate"])
            elif any(k in flt for k in ("min", "max", "direction", "column")):
                gate: dict[str, Any] = {}
                if flt.get("column"):
                    gate["column"] = flt["column"]
                if flt.get("direction"):
                    gate["direction"] = flt["direction"]
                elif flt.get("min") is not None and flt.get("max") is not None:
                    gate["direction"] = "window"
                elif flt.get("min") is not None:
                    gate["direction"] = "higher_better"
                elif flt.get("max") is not None:
                    gate["direction"] = "lower_better"
                if flt.get("min") is not None:
                    gate["min"] = flt["min"]
                if flt.get("max") is not None:
                    gate["max"] = flt["max"]
                crit["gate"] = gate
            criteria.append(crit)
        if criteria:
            tiers.append(
                {
                    "id": str(spec.get("tier_id") or "tier_filters"),
                    "mode": str(spec.get("mode") or "serial"),
                    "enabled": True,
                    "criteria": criteria,
                }
            )

    finalize_raw = spec.get("finalize")
    if isinstance(finalize_raw, Mapping) and isinstance(finalize_raw.get("steps"), list):
        finalize_cfg: dict[str, Any] = dict(finalize_raw)
    else:
        steps: list[dict[str, Any]] = []
        fin_opts = finalize_raw if isinstance(finalize_raw, Mapping) else {}
        if fin_opts.get("include_md_handoff", False):
            steps.append(
                {
                    "id": "finalize_md_handoff",
                    "plugin": "handoff.md_system_input@0.1.0",
                    "enabled": True,
                    "config": dict(fin_opts.get("md_handoff_config") or {}),
                }
            )
        export_step_cfg: dict[str, Any] = {
            "format": str(fin_opts.get("export_format") or "sdf"),
        }
        if fin_opts.get("top_n") is not None:
            export_step_cfg["top_n"] = int(fin_opts["top_n"])
        steps.append(
            {
                "id": "finalize_shortlist_export",
                "plugin": "export.shortlist@0.1.0",
                "enabled": True,
                "config": export_step_cfg,
            }
        )
        finalize_cfg = {"steps": steps}

    if not tiers and not finalize_cfg.get("steps"):
        raise ValueError("Filter spec must produce at least one tier or finalize step")

    cascade: dict[str, Any] = {
        "schema_version": 2,
        "kind": "cascade",
        "name": name,
        "description": spec.get("description"),
        "library": library_cfg,
        "ingest": ingest_cfg,
        "standardize": standardize_cfg,
        "tiers": tiers,
        "finalize": finalize_cfg,
        "metadata": {
            **dict(spec.get("metadata") or {}),
            "compiled_by": "molcat-runner/1",
            "compiled_utc": _utc_iso(),
        },
    }
    if isinstance(spec.get("target"), Mapping):
        target = dict(spec["target"])
        for path_key in (
            "receptor_path",
            "reference_ligand_path",
            "pocket_path",
            "receptor_pdbqt_path",
            "pocket_pdb_path",
        ):
            if target.get(path_key):
                target[path_key] = str(Path(str(target[path_key])).expanduser().resolve())
        cascade["target"] = target
    return _validate_and_tag_funnel(cascade, enforce_nonempty=tier_declared)


def _run_step(
    cmd: list[str], *, timeout_s: float, env: Mapping[str, str] | None = None
) -> dict[str, Any]:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=dict(env) if env is not None else None,
            check=False,
        )
        return {
            "command": cmd,
            "exit_code": proc.returncode,
            "timed_out": False,
            "duration_s": round(time.monotonic() - t0, 4),
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "parsed": _try_parse_json(proc.stdout),
        }
    except subprocess.TimeoutExpired as exc:
        raw_out = exc.stdout
        raw_err = exc.stderr
        return {
            "command": cmd,
            "exit_code": 124,
            "timed_out": True,
            "duration_s": round(time.monotonic() - t0, 4),
            "stdout": raw_out.decode("utf-8", errors="replace") if isinstance(raw_out, bytes) else (raw_out or ""),
            "stderr": raw_err.decode("utf-8", errors="replace") if isinstance(raw_err, bytes) else (raw_err or ""),
            "parsed": None,
        }
    except OSError as exc:
        return {
            "command": cmd,
            "exit_code": 127,
            "timed_out": False,
            "duration_s": round(time.monotonic() - t0, 4),
            "stdout": "",
            "stderr": str(exc),
            "parsed": None,
        }


def _resolve_library_path(args: argparse.Namespace, compiled: Mapping[str, Any]) -> Path | None:
    if getattr(args, "library", None):
        return Path(args.library).expanduser().resolve()
    library = compiled.get("library")
    if isinstance(library, Mapping) and library.get("path"):
        return Path(str(library["path"])).expanduser().resolve()
    return None


def _screen_command(
    cli_tokens: Sequence[str],
    compiled_path: Path,
    library_path: Path,
    workspace: Path,
    run_id: str,
    args: argparse.Namespace,
) -> list[str]:
    cmd = [
        *cli_tokens,
        "screen",
        "--config",
        str(compiled_path),
        "--library",
        str(library_path),
        "--workspace",
        str(workspace),
        "--run-id",
        run_id,
        "--json",
    ]
    if args.dry_run:
        cmd.append("--dry-run")
    if args.resume:
        cmd.append("--resume")
    for extra in args.extra_arg:
        cmd.append(extra)
    return cmd


def run_molcat(args: argparse.Namespace) -> dict[str, Any]:
    """Compile spec, lease GPUs, run microprobe/doctor/screen/export, quarantine faults, emit receipt."""
    build_bounded_receipt, sha256_file, write_receipt = _load_harness_dispatch()
    GpuLeaseError, GpuLeaseManager = _load_gpu_lease()
    run_id = args.run_id or f"molcat-{uuid.uuid4().hex[:10]}"
    workspace = Path(args.workspace).expanduser().resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    run_dir = workspace / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    trace_path = (
        Path(args.trace_path).expanduser().resolve()
        if args.trace_path
        else (run_dir / "trace.json")
    )
    receipt_path = (
        Path(args.receipt_path).expanduser().resolve()
        if args.receipt_path
        else (run_dir / "receipt.json")
    )
    compiled_path = run_dir / "compiled_cascade.json"
    cli_tokens = shlex.split(args.cli_bin or os.environ.get(ENV_MOLCAT_BIN) or "molcat")
    timeout_s = max(0.1, float(args.timeout))
    microprobe_timeout = max(0.1, float(getattr(args, "microprobe_timeout", 30.0) or 30.0))

    started = time.monotonic()
    start_utc = _utc_iso()
    steps: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    warnings: list[str] = []
    status = "ok"
    error_summary = ""
    compiled: dict[str, Any] | None = None

    gpu_mgr: Any = None
    lease_id: str | None = None
    gpu_ids: list[str] = []
    gpu_reasons: list[str] = []
    gpu_dry_run = bool(getattr(args, "dry_run_gpu", False))
    microprobe_info: dict[str, Any] = {"attempted": False, "ok": None, "sampled_count": 0}
    quarantine_info: dict[str, Any] = {
        "quarantined_count": 0,
        "source_path": None,
        "quarantine_path": None,
        "reason_counts": {},
        "checked": False,
    }

    spec_path = Path(args.spec).expanduser().resolve()
    try:
        raw_spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if not isinstance(raw_spec, Mapping):
            raise ValueError("Filter spec JSON must be an object")
        compiled = compile_filter_spec_to_cascade(raw_spec)
        compiled_path.write_text(
            json.dumps(compiled, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        artifacts.append(
            {
                "path": str(compiled_path),
                "kind": "other",
                "sha256": sha256_file(compiled_path),
            }
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        status = "error"
        error_summary = f"Failed to compile filter spec {spec_path.name}: {exc}"

    # GPU leasing: explicit --gpu-count>0 or GPU docking/Boltz tiers in the cascade.
    if status == "ok" and compiled is not None:
        requested = max(0, int(getattr(args, "gpu_count", 0) or 0))
        gpu_reasons = cascade_requires_gpu(compiled)
        if requested > 0 or gpu_reasons:
            lease_count = requested if requested > 0 else 1
            state_dir = (
                Path(args.gpu_state_dir).expanduser().resolve()
                if getattr(args, "gpu_state_dir", None)
                else (run_dir / ".gpu_leases")
            )
            gpu_mgr = GpuLeaseManager(state_dir=state_dir, pool=getattr(args, "gpu_pool", None))
            try:
                lease_res = gpu_mgr.lease(
                    count=lease_count, owner=run_id, dry_run=gpu_dry_run
                )
                lease = lease_res["lease"]
                lease_id = lease["lease_id"]
                gpu_ids = list(lease["gpu_ids"])
                if lease.get("dry_run"):
                    warnings.append("gpu_dry_run_mode")
            except GpuLeaseError as exc:
                status = "error"
                error_summary = f"molcat GPU lease failed ({exc.code}): {exc.message}"
                warnings.append(exc.code.lower())
                gpu_mgr = None

    child_env = dict(os.environ)
    child_env["MOLDARWIN_RUN_ID"] = run_id
    child_env["MOLDARWIN_ROLE"] = ROLE
    child_env["MOLDARWIN_WORKSPACE"] = str(workspace)
    if gpu_ids:
        child_env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
        child_env["MOLDARWIN_GPU_IDS"] = ",".join(gpu_ids)

    screen_succeeded = False
    try:
        # 1. Preflight molcat doctor
        if status == "ok" and not args.skip_doctor:
            doctor_cmd = [*cli_tokens, "doctor", "--json"]
            doc_res = _run_step(doctor_cmd, timeout_s=min(timeout_s, 120.0), env=child_env)
            doc_res["step"] = "doctor"
            steps.append(doc_res)
            doc_parsed = doc_res.get("parsed")
            doctor_bad = (
                doc_res["exit_code"] != 0
                or doc_res["timed_out"]
                or (isinstance(doc_parsed, Mapping) and doc_parsed.get("ok") is False)
            )
            if doctor_bad:
                status = "timeout" if doc_res["timed_out"] else "error"
                error_summary = (
                    f"molcat doctor preflight failed (exit={doc_res['exit_code']}): "
                    f"{(doc_res['stderr'] or doc_res['stdout']).strip()[:160]}"
                )

        # 2. Grounding microprobe: slice <=5 molecules and run a fast bounded screen.
        if status == "ok" and getattr(args, "microprobe", False) and compiled is not None:
            library_path = _resolve_library_path(args, compiled)
            microprobe_info["attempted"] = True
            microprobe_info["timeout_s"] = microprobe_timeout
            if library_path is None or not library_path.is_file():
                status = "error"
                error_summary = f"Microprobe library missing or unspecified: {library_path}"
                microprobe_info["ok"] = False
            else:
                suffix = library_path.suffix or ".smi"
                scratch_path = run_dir / f"microprobe_library{suffix}"
                sampled = _slice_library(library_path, scratch_path, limit=5)
                microprobe_info["sampled_count"] = sampled
                microprobe_info["scratch_path"] = str(scratch_path)
                if sampled == 0:
                    status = "error"
                    error_summary = (
                        f"Microprobe could not slice molecules from {library_path.name}"
                    )
                    microprobe_info["ok"] = False
                else:
                    mp_cmd = _screen_command(
                        cli_tokens,
                        compiled_path,
                        scratch_path,
                        workspace,
                        f"{run_id}-microprobe",
                        args,
                    )
                    mp_res = _run_step(mp_cmd, timeout_s=microprobe_timeout, env=child_env)
                    mp_res["step"] = "microprobe"
                    steps.append(mp_res)
                    microprobe_ok = mp_res["exit_code"] == 0 and not mp_res["timed_out"]
                    microprobe_info["ok"] = microprobe_ok
                    microprobe_info["exit_code"] = mp_res["exit_code"]
                    microprobe_info["timed_out"] = mp_res["timed_out"]
                    if not microprobe_ok:
                        status = "timeout" if mp_res["timed_out"] else "error"
                        error_summary = (
                            f"molcat microprobe preflight failed "
                            f"(exit={mp_res['exit_code']}, timeout={microprobe_timeout}s)"
                        )
                        warnings.append("microprobe_failed")

        # 3. Run molcat screen
        if status == "ok" and compiled is not None:
            library_path = _resolve_library_path(args, compiled)
            if library_path is None or not library_path.is_file():
                status = "error"
                error_summary = f"Library file missing or unspecified: {library_path}"
            else:
                screen_cmd = _screen_command(
                    cli_tokens, compiled_path, library_path, workspace, run_id, args
                )
                scr_res = _run_step(screen_cmd, timeout_s=timeout_s, env=child_env)
                scr_res["step"] = "screen"
                steps.append(scr_res)
                if scr_res["timed_out"]:
                    status = "timeout"
                    error_summary = f"molcat screen timed out after {timeout_s}s"
                elif scr_res["exit_code"] != 0:
                    status = "error"
                    error_summary = (
                        f"molcat screen failed (exit={scr_res['exit_code']}): "
                        f"{(scr_res['stderr'] or scr_res['stdout']).strip()[:160]}"
                    )
                else:
                    screen_succeeded = True

        # 4. Fault quarantine: isolate malformed/NaN rows, never silently pass them.
        if screen_succeeded:
            quarantine_info = quarantine_malformed_records(run_dir)
            quarantine_path = quarantine_info.get("quarantine_path")
            if quarantine_path and Path(str(quarantine_path)).is_file():
                artifacts.append(
                    {
                        "path": str(quarantine_path),
                        "kind": "other",
                        "sha256": sha256_file(Path(str(quarantine_path))),
                    }
                )
            if quarantine_info["quarantined_count"] > 0:
                warnings.append(f"quarantined_records:{quarantine_info['quarantined_count']}")
                for code in sorted(quarantine_info.get("reason_counts") or {}):
                    warnings.append(f"quarantine_reason:{code}")

        # 5. Optional molcat export
        if status == "ok" and args.export_output is not None and not args.dry_run:
            export_target = Path(args.export_output).expanduser().resolve()
            export_cmd = [
                *cli_tokens,
                "export",
                run_id,
                "--workspace",
                str(workspace),
                "--output",
                str(export_target),
                "--json",
            ]
            if args.overwrite:
                export_cmd.append("--overwrite")
            exp_res = _run_step(export_cmd, timeout_s=timeout_s, env=child_env)
            exp_res["step"] = "export"
            steps.append(exp_res)
            if exp_res["timed_out"]:
                status = "timeout"
                error_summary = f"molcat export timed out after {timeout_s}s"
            elif exp_res["exit_code"] != 0:
                status = "error"
                error_summary = (
                    f"molcat export failed (exit={exp_res['exit_code']}): "
                    f"{(exp_res['stderr'] or exp_res['stdout']).strip()[:160]}"
                )
            elif export_target.is_file():
                kind = "sdf" if export_target.suffix.lower() == ".sdf" else "other"
                artifacts.append(
                    {
                        "path": str(export_target),
                        "kind": kind,
                        "sha256": sha256_file(export_target),
                    }
                )
    finally:
        if gpu_mgr is not None and lease_id is not None and not gpu_dry_run:
            try:
                gpu_mgr.release(lease_id=lease_id)
            except Exception:
                warnings.append("gpu_lease_release_failed")

    duration_s = round(time.monotonic() - started, 4)
    trace_payload = {
        "schema": "md-pillar-trace/1",
        "role": ROLE,
        "run_id": run_id,
        "spec_path": str(spec_path),
        "compiled_cascade_path": str(compiled_path) if compiled_path.is_file() else None,
        "workspace": str(workspace),
        "start_utc": start_utc,
        "end_utc": _utc_iso(),
        "duration_s": duration_s,
        "status": status,
        "gpu_ids": gpu_ids,
        "gpu_lease_id": lease_id,
        "gpu_reasons": gpu_reasons,
        "microprobe": microprobe_info,
        "quarantine": quarantine_info,
        "steps": steps,
    }
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text(
        json.dumps(trace_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    metrics: dict[str, Any] = {
        "duration_s": duration_s,
        "steps_run": len(steps),
        "exit_code": steps[-1]["exit_code"] if steps else (0 if status == "ok" else 1),
        "quarantined_count": quarantine_info.get("quarantined_count", 0),
    }
    if gpu_ids:
        metrics["gpu_ids"] = gpu_ids
    if microprobe_info.get("attempted"):
        metrics["microprobe_ok"] = microprobe_info.get("ok")
        metrics["microprobe_sampled"] = microprobe_info.get("sampled_count", 0)
    for st in steps:
        parsed = st.get("parsed")
        if isinstance(parsed, Mapping):
            for key in ("passed_count", "row_count", "input_count", "output_count"):
                if isinstance(parsed.get(key), (int, float)):
                    metrics[key] = parsed[key]

    summary = (
        f"molcat run '{run_id}' completed ({len(steps)} step(s), {len(artifacts)} artifact(s))."
        if status == "ok"
        else error_summary
    )
    receipt = build_bounded_receipt(
        role=ROLE,
        run_id=run_id,
        status=status,
        summary=summary,
        artifacts=artifacts,
        metrics=metrics,
        trace_path=str(trace_path),
        warnings=warnings,
    )
    write_receipt(receipt_path, receipt)
    _commit_receipt_to_ledger(receipt, getattr(args, "ledger_dir", None))
    return receipt


def build_parser() -> argparse.ArgumentParser:
    default_ledger = (
        Path(os.environ[ENV_MOLDARWIN_LEDGER_DIR])
        if os.environ.get(ENV_MOLDARWIN_LEDGER_DIR, "").strip()
        else None
    )
    parser = argparse.ArgumentParser(
        prog="molcat-runner",
        description="Thin MolCat pillar wrapper: declarative spec compiler + doctor/screen/export + <=3072B receipt.",
    )
    parser.add_argument("--spec", type=Path, required=True, help="Declarative JSON filter spec or cascade JSON")
    parser.add_argument("--library", type=Path, help="Molecule library path (overrides spec.library.path)")
    parser.add_argument("--workspace", type=Path, required=True, help="MolCat workspace directory")
    parser.add_argument("--run-id", help="Explicit run identifier")
    parser.add_argument("--export-output", type=Path, help="Optional shortlist export destination path")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting export output")
    parser.add_argument("--dry-run", action="store_true", help="Run molcat screen with --dry-run")
    parser.add_argument("--resume", action="store_true", help="Pass --resume to molcat screen")
    parser.add_argument("--skip-doctor", action="store_true", help="Skip molcat doctor preflight")
    parser.add_argument("--gpu-count", type=int, default=0, help="Optional GPU slots to lease")
    parser.add_argument("--gpu-pool", help="Optional GPU pool override")
    parser.add_argument("--gpu-state-dir", type=Path, help="Optional GPU lease state directory")
    parser.add_argument(
        "--dry-run-gpu",
        action="store_true",
        help="Acquire a zero-GPU dry-run lease when GPU slots are required",
    )
    parser.add_argument(
        "--microprobe",
        action="store_true",
        help="Run a bounded 5-molecule grounding preflight before full library screening",
    )
    parser.add_argument(
        "--microprobe-timeout",
        type=float,
        default=30.0,
        help="Timeout in seconds for the grounding microprobe (default: 30)",
    )
    parser.add_argument("--cli-bin", help="Override molcat executable (default: MOLCAT_BIN or 'molcat')")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--trace-path", type=Path)
    parser.add_argument("--receipt-path", type=Path)
    parser.add_argument(
        "--ledger-dir",
        type=Path,
        default=default_ledger,
        help="Optional WorkspaceLedger directory (defaults to MOLDARWIN_LEDGER_DIR if set)",
    )
    parser.add_argument("--extra-arg", action="append", default=[])
    parser.add_argument("--json", action="store_true", dest="json_output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    receipt = run_molcat(args)
    print(
        json.dumps(
            receipt,
            ensure_ascii=False,
            indent=2 if args.json_output else None,
            sort_keys=True,
        )
    )
    return 0 if receipt["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
