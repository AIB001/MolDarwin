"""Stop Gate delivery audit guard blocking ONLY objective hard defects.

Blocks strictly on:
  1. Missing, empty, or malformed declared deliverable file.
  2. Violated known hard constraint against measured values.
  3. Unmeasured required property when BOTH budget AND time remain.

Bounded by ``max_blocks`` (default 2), with counter state persisted strictly
outside the workspace directory. Zero workflow nagging, zero benchmark hardcoding.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from md_harness.guards.preflight import GuardDecision, GuardDefect, inspect_sdf_file, inspect_smiles
from md_harness.ledger.models import derive_parent_id, utc_now_iso
from md_harness.ledger.store import WorkspaceLedger, resolve_ledger_dir
from md_harness.verifier.gsr import evaluate_gsr_graph

DEFAULT_MAX_STOP_BLOCKS = 2

_METRIC_SYNONYMS: tuple[tuple[str, str], ...] = (
    ("binding_probability", "affinity_probability_binary"),
    ("affinity_pred_value", "binding_affinity"),
)


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def resolve_state_dir(
    state_dir: str | Path | None = None,
    *,
    workspace: str | Path | None = None,
) -> Path:
    """Resolve a persistent state directory strictly outside the workspace directory."""
    ws_resolved = Path(workspace).resolve() if workspace is not None else None

    if state_dir is not None:
        explicit = Path(state_dir).resolve()
        explicit.mkdir(parents=True, exist_ok=True)
        return explicit

    candidates: list[Path] = []
    env_dir = os.environ.get("MD_GUARD_STATE_DIR") or os.environ.get("MOLDARWIN_GUARD_STATE_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(Path(tempfile.gettempdir()) / "md_harness_guard_state")
    candidates.append(Path.home() / ".cache" / "md_harness" / "guard_state")
    if ws_resolved is not None:
        candidates.append(ws_resolved.parent / ".md_harness_guard_state")

    for cand in candidates:
        resolved = cand.resolve()
        if ws_resolved is not None and _is_within(resolved, ws_resolved):
            continue
        try:
            resolved.mkdir(parents=True, exist_ok=True)
            return resolved
        except OSError:
            continue

    fallback = Path(tempfile.gettempdir()) / "md_harness_guard_state"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def _state_file(session_id: str, state_dir: Path) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", session_id.strip() or "default")[:64]
    digest = hashlib.sha256((session_id or "default").encode("utf-8")).hexdigest()[:8]
    return state_dir / f"{safe}_{digest}.json"


def _load_stop_state(path: Path, session_id: str) -> dict[str, Any]:
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("session_id", session_id)
                data.setdefault("stop_blocks", 0)
                data.setdefault("history", [])
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {"session_id": session_id, "stop_blocks": 0, "history": []}


def _save_stop_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(state, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _check_stale_deliverable_vs_ledger(
    deliverable_json: dict[str, Any] | None,
    *,
    cwd: Path,
    merged_spec: dict[str, Any],
    payload: dict[str, Any],
    hard_rules: list[dict[str, Any]],
) -> list[GuardDefect]:
    """Detect when a declared JSON deliverable is stale compared to strictly superior verified ledger hits.

    Prevents an early checkpoint (e.g. Turn-20 snapshot) from silently shipping while a newer
    hard-constraint-compliant `measured_here` hit already sits in the WorkspaceLedger.
    """
    if not isinstance(deliverable_json, dict):
        return []

    rec_list = None
    for list_key in ("recommended_top5", "recommended_top_k", "recommendations", "top_candidates"):
        cand = deliverable_json.get(list_key)
        if isinstance(cand, list) and cand and all(isinstance(x, dict) for x in cand):
            rec_list = cand
            break
    if not rec_list:
        return []

    ledger_dir_arg = payload.get("ledger_dir") or merged_spec.get("ledger_dir")
    ledger_path = resolve_ledger_dir(workspace=cwd, ledger_dir=ledger_dir_arg)
    if not (ledger_path / "measurements.jsonl").is_file():
        return []

    # Resolve primary objective endpoint (explicit spec or inferred from `claimed_<endpoint>`).
    primary_ep = str(
        merged_spec.get("primary_endpoint")
        or payload.get("primary_endpoint")
        or deliverable_json.get("endpoint")
        or ""
    ).strip()
    if not primary_ep:
        for item in rec_list:
            for k in item:
                if isinstance(k, str) and k.startswith("claimed_") and len(k) > len("claimed_"):
                    primary_ep = k[len("claimed_") :]
                    break
            if primary_ep:
                break
    if not primary_ep:
        return []

    higher_is_better = bool(
        merged_spec.get(
            "higher_is_better",
            payload.get("higher_is_better", not primary_ep.lower().endswith(("kcal_mol", "ddg", "rmsd", "ic50_nm"))),
        )
    )
    stale_margin = float(merged_spec.get("stale_deliverable_margin", payload.get("stale_deliverable_margin", 0.05)))

    try:
        ledger = WorkspaceLedger(ledger_path)
        snap = ledger.snapshot_top_candidates(
            endpoint=primary_ep,
            top_k=max(5, len(rec_list)),
            higher_is_better=higher_is_better,
            hard_constraints=hard_rules,
        )
    except Exception:
        return []

    top_ledger = snap.get("recommended_top_k") or []
    if not top_ledger:
        return []

    best_ledger = top_ledger[0]
    best_ledger_id = str(best_ledger["parent_id"])
    best_ledger_val = float(best_ledger["value"])

    delivered_ids = {
        str(item.get("compound_id") or item.get("parent_id") or item.get("id") or "").strip()
        for item in rec_list
    }
    if best_ledger_id in delivered_ids:
        return []

    # Compare against the best verified value among the actually delivered candidates
    ledger_val_map = {str(r["parent_id"]): float(r["value"]) for r in top_ledger}
    deliv_vals: list[float] = []
    for item in rec_list:
        cid = str(item.get("compound_id") or item.get("parent_id") or item.get("id") or "").strip()
        if cid in ledger_val_map:
            deliv_vals.append(ledger_val_map[cid])
        else:
            raw_v = item.get(f"claimed_{primary_ep}", item.get(primary_ep, item.get("value")))
            if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool) and math.isfinite(float(raw_v)):
                deliv_vals.append(float(raw_v))

    if not deliv_vals:
        return []
    best_deliv_val = max(deliv_vals) if higher_is_better else min(deliv_vals)
    improvement = (best_ledger_val - best_deliv_val) if higher_is_better else (best_deliv_val - best_ledger_val)
    if improvement <= stale_margin:
        return []

    return [
        GuardDefect(
            code="STALE_DELIVERABLE_SUPERSEDED_BY_LEDGER",
            message=(
                f"Deliverable omits strictly superior verified ledger hit {best_ledger_id} "
                f"({primary_ep}={best_ledger_val:.4f} vs delivered best {best_deliv_val:.4f}, "
                f"gain={improvement:+.4f}). Sync deliverable via `md-ledger snapshot-top`."
            ),
            details={
                "primary_endpoint": primary_ep,
                "best_ledger_id": best_ledger_id,
                "best_ledger_value": best_ledger_val,
                "best_delivered_value": best_deliv_val,
                "improvement": round(improvement, 4),
            },
        )
    ]


def _check_deliverable(path: Path) -> tuple[list[GuardDefect], dict[str, Any] | None]:
    defects: list[GuardDefect] = []
    parsed_json: dict[str, Any] | None = None

    if not path.exists():
        defects.append(
            GuardDefect(
                code="MISSING_DELIVERABLE",
                message=f"Declared deliverable does not exist: {path}",
                details={"path": str(path)},
            )
        )
        return defects, None

    if not path.is_file():
        defects.append(
            GuardDefect(
                code="MISSING_DELIVERABLE",
                message=f"Declared deliverable is not a regular file: {path}",
                details={"path": str(path)},
            )
        )
        return defects, None

    if path.stat().st_size == 0:
        defects.append(
            GuardDefect(
                code="EMPTY_DELIVERABLE",
                message=f"Declared deliverable is empty (0 bytes): {path}",
                details={"path": str(path)},
            )
        )
        return defects, None

    suffix = path.suffix.lower()
    if suffix in {".sdf", ".mol"}:
        insp = inspect_sdf_file(path)
        if not insp.ok:
            code = (
                "EMPTY_DELIVERABLE"
                if any("empty" in e.lower() for e in insp.errors)
                else "MALFORMED_DELIVERABLE"
            )
            defects.append(
                GuardDefect(
                    code=code,
                    message=f"Deliverable SDF/MOL failed inspection ({path.name}): {'; '.join(insp.errors)}",
                    details={"path": str(path), **insp.to_dict()},
                )
            )
        return defects, None

    raw_text = path.read_text(encoding="utf-8", errors="replace")
    if not raw_text.strip():
        defects.append(
            GuardDefect(
                code="EMPTY_DELIVERABLE",
                message=f"Declared deliverable contains only whitespace: {path}",
                details={"path": str(path)},
            )
        )
        return defects, None

    if suffix == ".json":
        try:
            obj = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            defects.append(
                GuardDefect(
                    code="MALFORMED_DELIVERABLE",
                    message=f"Deliverable JSON is malformed ({path.name}): {exc}",
                    details={"path": str(path)},
                )
            )
            return defects, None
        if obj in ({}, [], None, ""):
            defects.append(
                GuardDefect(
                    code="EMPTY_DELIVERABLE",
                    message=f"Deliverable JSON payload is empty: {path}",
                    details={"path": str(path)},
                )
            )
            return defects, None
        if isinstance(obj, dict):
            parsed_json = obj
    elif suffix in {".smi", ".smiles"}:
        first_line = next((ln.strip() for ln in raw_text.splitlines() if ln.strip()), "")
        token = first_line.split()[0] if first_line else ""
        ok_smi, err_smi = inspect_smiles(token)
        if not ok_smi:
            defects.append(
                GuardDefect(
                    code="MALFORMED_DELIVERABLE",
                    message=f"Deliverable SMILES is malformed ({path.name}): {err_smi}",
                    details={"path": str(path), "smiles": token},
                )
            )
    elif suffix == ".py":
        try:
            ast.parse(raw_text, filename=str(path))
        except SyntaxError as exc:
            defects.append(
                GuardDefect(
                    code="MALFORMED_DELIVERABLE",
                    message=f"Deliverable Python file has a syntax error ({path.name}): {exc.msg} (line {exc.lineno})",
                    details={"path": str(path), "lineno": exc.lineno},
                )
            )
    elif suffix == ".csv":
        rows = [row for row in csv.reader(io.StringIO(raw_text)) if any(cell.strip() for cell in row)]
        if not rows:
            defects.append(
                GuardDefect(
                    code="EMPTY_DELIVERABLE",
                    message=f"Deliverable CSV contains no data rows: {path}",
                    details={"path": str(path)},
                )
            )

    return defects, parsed_json


def _extract_deliverable_smiles(path: Path) -> str | None:
    if path.suffix.lower() not in {".smi", ".smiles"} or not path.is_file():
        return None
    try:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    first_line = next((ln.strip() for ln in raw_text.splitlines() if ln.strip()), "")
    token = first_line.split()[0] if first_line else ""
    if not token:
        return None
    ok_smi, _ = inspect_smiles(token)
    return token if ok_smi else None


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and type(val) is not bool and math.isfinite(float(val))


def _fmt_num(val: float) -> str:
    r = round(float(val), 6)
    if r == 0.0:
        return "0"
    return f"{r:.6f}".rstrip("0").rstrip(".")


def _evaluate_constraint_with_counterexample(
    rule: dict[str, Any],
    observed: Any,
    *,
    node_id: str | None = None,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Return (passed, detail_message, arbiter_counterexample) for one constraint rule."""
    endpoint = str(rule.get("endpoint") or rule.get("property") or rule.get("metric") or "unknown")
    resolved_node_id = node_id or f"gate_{endpoint}"
    op_raw = str(rule.get("op") or rule.get("operator") or "").strip().lower()
    op_map = {
        "<=": "le",
        "le": "le",
        "lte": "le",
        "<": "lt",
        "lt": "lt",
        ">=": "ge",
        "ge": "ge",
        "gte": "ge",
        ">": "gt",
        "gt": "gt",
        "==": "eq",
        "eq": "eq",
        "!=": "ne",
        "ne": "ne",
        "between": "between",
        "in": "in",
        "not_in": "not_in",
    }
    op = op_map.get(op_raw)
    if op is None:
        return True, "", None

    if op in {"le", "lt", "ge", "gt"}:
        threshold = rule.get("threshold", rule.get("value", rule.get("target")))
        op_sym = {"le": "<=", "lt": "<", "ge": ">=", "gt": ">"}[op]
        if not (_is_finite_number(observed) and _is_finite_number(threshold)):
            remed = f"provide numeric {endpoint} satisfying {op_sym} {threshold!r}"
            msg = f"{endpoint}: non-numeric value {observed!r} violates {op_sym} {threshold!r} ({remed})"
            return (
                False,
                msg,
                {
                    "node_id": resolved_node_id,
                    "kind": "VETO_GATE",
                    "metric": endpoint,
                    "observed": observed,
                    "expected": f"{op_sym} {threshold!r}",
                    "margin": None,
                    "deficit": None,
                    "remediation": remed,
                },
            )
        obs_f = float(observed)
        thr_f = float(threshold)
        ok = (
            (obs_f <= thr_f)
            if op == "le"
            else (obs_f < thr_f)
            if op == "lt"
            else (obs_f >= thr_f)
            if op == "ge"
            else (obs_f > thr_f)
        )
        if ok:
            return True, "", None
        if op in {"le", "lt"}:
            margin = round(thr_f - obs_f, 6)
            deficit = round(obs_f - thr_f, 6)
            remed = (
                f"reduce {endpoint} below {_fmt_num(thr_f)}"
                if (op == "lt" and deficit == 0.0)
                else f"reduce {endpoint} by {'>' if op == 'lt' else '>='} {_fmt_num(deficit)}"
            )
        else:
            margin = round(obs_f - thr_f, 6)
            deficit = round(thr_f - obs_f, 6)
            remed = (
                f"increase {endpoint} above {_fmt_num(thr_f)}"
                if (op == "gt" and deficit == 0.0)
                else f"increase {endpoint} by {'>' if op == 'gt' else '>='} {_fmt_num(deficit)}"
            )
        expected_str = f"{op_sym} {_fmt_num(thr_f)}"
        msg = f"{endpoint}={_fmt_num(obs_f)} violates {expected_str} (margin={_fmt_num(margin)}; {remed})"
        return (
            False,
            msg,
            {
                "node_id": resolved_node_id,
                "kind": "VETO_GATE",
                "metric": endpoint,
                "observed": obs_f,
                "expected": expected_str,
                "margin": margin,
                "deficit": deficit,
                "remediation": remed,
            },
        )

    if op == "between":
        low = rule.get("min", rule.get("low"))
        high = rule.get("max", rule.get("high"))
        if not (_is_finite_number(observed) and _is_finite_number(low) and _is_finite_number(high)):
            remed = f"provide numeric {endpoint} within [{low}, {high}]"
            msg = f"{endpoint}: non-numeric value {observed!r} violates between [{low}, {high}] ({remed})"
            return (
                False,
                msg,
                {
                    "node_id": resolved_node_id,
                    "kind": "VETO_GATE",
                    "metric": endpoint,
                    "observed": observed,
                    "expected": f"between [{low}, {high}]",
                    "margin": None,
                    "deficit": None,
                    "remediation": remed,
                },
            )
        obs_f = float(observed)
        low_f = float(low)
        high_f = float(high)
        if low_f <= obs_f <= high_f:
            return True, "", None
        band_str = f"[{_fmt_num(low_f)}, {_fmt_num(high_f)}]"
        if obs_f < low_f:
            margin = round(obs_f - low_f, 6)
            deficit = round(low_f - obs_f, 6)
            remed = f"increase {endpoint} by >= {_fmt_num(deficit)} into {band_str}"
        else:
            margin = round(high_f - obs_f, 6)
            deficit = round(obs_f - high_f, 6)
            remed = f"reduce {endpoint} by >= {_fmt_num(deficit)} into {band_str}"
        expected_str = f"between {band_str}"
        msg = f"{endpoint}={_fmt_num(obs_f)} violates {expected_str} (margin={_fmt_num(margin)}; {remed})"
        return (
            False,
            msg,
            {
                "node_id": resolved_node_id,
                "kind": "VETO_GATE",
                "metric": endpoint,
                "observed": obs_f,
                "expected": expected_str,
                "margin": margin,
                "deficit": deficit,
                "remediation": remed,
            },
        )

    if op == "eq":
        target = rule.get("threshold", rule.get("value"))
        if _is_finite_number(observed) and _is_finite_number(target):
            ok = float(observed) == float(target)
        else:
            ok = observed == target
        if ok:
            return True, "", None
        remed = f"set {endpoint} == {target!r}"
        msg = f"{endpoint}={observed!r} violates == {target!r} ({remed})"
        return (
            False,
            msg,
            {
                "node_id": resolved_node_id,
                "kind": "VETO_GATE",
                "metric": endpoint,
                "observed": observed,
                "expected": f"== {target!r}",
                "margin": -1.0,
                "deficit": None,
                "remediation": remed,
            },
        )

    if op == "ne":
        target = rule.get("threshold", rule.get("value"))
        if _is_finite_number(observed) and _is_finite_number(target):
            ok = float(observed) != float(target)
        else:
            ok = observed != target
        if ok:
            return True, "", None
        remed = f"change {endpoint} away from {target!r}"
        msg = f"{endpoint}={observed!r} violates != {target!r} ({remed})"
        return (
            False,
            msg,
            {
                "node_id": resolved_node_id,
                "kind": "VETO_GATE",
                "metric": endpoint,
                "observed": observed,
                "expected": f"!= {target!r}",
                "margin": -1.0,
                "deficit": None,
                "remediation": remed,
            },
        )

    if op == "in":
        allowed = rule.get("values", rule.get("threshold", []))
        ok = isinstance(allowed, (list, tuple, set)) and observed in allowed
        if ok:
            return True, "", None
        remed = f"choose {endpoint} from {list(allowed)!r}"
        msg = f"{endpoint}={observed!r} not in allowed set {allowed!r} ({remed})"
        return (
            False,
            msg,
            {
                "node_id": resolved_node_id,
                "kind": "VETO_GATE",
                "metric": endpoint,
                "observed": observed,
                "expected": f"in {list(allowed)!r}",
                "margin": -1.0,
                "deficit": None,
                "remediation": remed,
            },
        )

    if op == "not_in":
        disallowed = rule.get("values", rule.get("threshold", []))
        ok = not (isinstance(disallowed, (list, tuple, set)) and observed in disallowed)
        if ok:
            return True, "", None
        remed = f"exclude {endpoint} from {list(disallowed)!r}"
        msg = f"{endpoint}={observed!r} is in disallowed set {disallowed!r} ({remed})"
        return (
            False,
            msg,
            {
                "node_id": resolved_node_id,
                "kind": "VETO_GATE",
                "metric": endpoint,
                "observed": observed,
                "expected": f"not_in {list(disallowed)!r}",
                "margin": -1.0,
                "deficit": None,
                "remediation": remed,
            },
        )

    return True, "", None


def _evaluate_constraint(rule: dict[str, Any], observed: Any) -> tuple[bool, str]:
    """Return (passed, detail_message) for one hard constraint rule."""
    passed, msg, _ = _evaluate_constraint_with_counterexample(rule, observed)
    return passed, msg


def _scorecard_rules_to_hard_constraints(rules_obj: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Convert .md_harness/scorecard_rules.json ({hard, hold, optimize}) into enforceable constraint rules."""
    out: list[dict[str, Any]] = []

    for raw in rules_obj.get("hard") or ():
        if not isinstance(raw, Mapping):
            continue
        ep = str(raw.get("endpoint") or raw.get("property") or raw.get("metric") or "").strip()
        if not ep:
            continue
        item = dict(raw)
        item["endpoint"] = ep
        item.setdefault("category", "hard")
        out.append(item)

    for raw in rules_obj.get("hold") or ():
        if not isinstance(raw, Mapping):
            continue
        ep = str(raw.get("endpoint") or raw.get("property") or raw.get("metric") or "").strip()
        if not ep:
            continue
        mode = str(raw.get("tolerance_mode") or raw.get("mode") or "").strip().lower()
        op_raw = str(raw.get("op") or raw.get("operator") or "").strip().lower()
        baseline = raw.get("baseline")
        tol = raw.get("tolerance")
        low_raw = raw.get("min", raw.get("low"))
        high_raw = raw.get("max", raw.get("high"))

        if _is_finite_number(baseline) and _is_finite_number(tol):
            b_f = float(baseline)
            t_f = abs(float(tol))
            if mode in {"decrease", "decrease_only", "min", "lower"} or op_raw in {
                ">=",
                "ge",
                "gte",
                ">",
                "gt",
            }:
                bound = float(low_raw) if _is_finite_number(low_raw) else round(b_f - t_f, 6)
                out.append(
                    {
                        "endpoint": ep,
                        "op": ">" if op_raw in {">", "gt"} else ">=",
                        "threshold": bound,
                        "category": "hold",
                    }
                )
            elif mode in {"increase", "increase_only", "max", "upper"} or op_raw in {
                "<=",
                "le",
                "lte",
                "<",
                "lt",
            }:
                bound = float(high_raw) if _is_finite_number(high_raw) else round(b_f + t_f, 6)
                out.append(
                    {
                        "endpoint": ep,
                        "op": "<" if op_raw in {"<", "lt"} else "<=",
                        "threshold": bound,
                        "category": "hold",
                    }
                )
            else:
                low_f = float(low_raw) if _is_finite_number(low_raw) else round(b_f - t_f, 6)
                high_f = float(high_raw) if _is_finite_number(high_raw) else round(b_f + t_f, 6)
                out.append(
                    {
                        "endpoint": ep,
                        "op": "between",
                        "min": low_f,
                        "max": high_f,
                        "category": "hold",
                    }
                )
        elif _is_finite_number(low_raw) and _is_finite_number(high_raw):
            out.append(
                {
                    "endpoint": ep,
                    "op": "between",
                    "min": float(low_raw),
                    "max": float(high_raw),
                    "category": "hold",
                }
            )

    for raw in rules_obj.get("optimize") or ():
        if not isinstance(raw, Mapping):
            continue
        ep = str(raw.get("endpoint") or raw.get("property") or raw.get("metric") or "").strip()
        if not ep:
            continue
        direction = str(raw.get("direction") or raw.get("goal") or "").strip().lower()
        op_raw = str(raw.get("op") or raw.get("operator") or "").strip().lower()
        is_decrease = direction in {
            "decrease",
            "minimize",
            "min",
            "lower",
            "down",
            "lower_is_better",
        } or op_raw in {"<=", "<", "le", "lt"}
        target = raw.get("target", raw.get("threshold"))
        if not _is_finite_number(target):
            baseline = raw.get("baseline")
            delta = raw.get("min_delta", raw.get("delta"))
            if _is_finite_number(baseline) and _is_finite_number(delta):
                b_f = float(baseline)
                d_f = abs(float(delta))
                target = round(b_f - d_f if is_decrease else b_f + d_f, 6)
        if _is_finite_number(target):
            veto_op = (
                "<"
                if op_raw in {"<", "lt"}
                else ("<=" if is_decrease else (">" if op_raw in {">", "gt"} else ">="))
            )
            out.append(
                {
                    "endpoint": ep,
                    "op": veto_op,
                    "threshold": float(target),
                    "category": "optimize",
                }
            )

    return out


def _resolve_candidate_parent_id(
    *,
    explicit_parent_id: Any,
    deliverable_smiles: str | None,
    ledger_path: Path,
) -> str | None:
    if explicit_parent_id is not None and str(explicit_parent_id).strip():
        return str(explicit_parent_id).strip()
    if not deliverable_smiles:
        return None
    if (ledger_path / "candidates.jsonl").is_file():
        try:
            ledger = WorkspaceLedger(ledger_path)
            for cand in ledger.list_candidates(unique=True):
                if cand.smiles == deliverable_smiles:
                    return cand.parent_id
        except (OSError, ValueError):
            pass
    return derive_parent_id(deliverable_smiles)


def _requires_measured_here(payload: dict[str, Any], spec: dict[str, Any]) -> bool:
    return bool(spec.get("require_measured_here", payload.get("require_measured_here", False)))


def _evidence_first_enabled(payload: dict[str, Any], spec: dict[str, Any]) -> bool:
    return bool(spec.get("evidence_first") or payload.get("evidence_first"))


def _resolve_trust_inline_measurements(payload: dict[str, Any], spec: dict[str, Any]) -> bool:
    """Resolve whether self-reported inline measurements may be trusted.

    Evidence-first mode and measured_here requirements turn inline trusting OFF by default,
    while plain legacy audits keep trusting caller-supplied measurements.
    """
    explicit = spec.get("trust_inline_measurements", payload.get("trust_inline_measurements"))
    if explicit is not None:
        return bool(explicit)
    return not (_requires_measured_here(payload, spec) or _evidence_first_enabled(payload, spec))


def _ingest_measurement_payload(
    raw_meas: Any,
    observed: dict[str, Any],
    *,
    parent_id: Any,
    require_measured_here: bool,
    verified: bool,
) -> None:
    def _accept(record: dict[str, Any]) -> bool:
        if verified or not require_measured_here:
            return True
        return record.get("evidence_class") in (None, "measured_here")

    if isinstance(raw_meas, dict):
        for key, value in raw_meas.items():
            if isinstance(value, dict) and "value" in value:
                if not _accept(value):
                    continue
                observed[str(key)] = value["value"]
            else:
                observed[str(key)] = value
    elif isinstance(raw_meas, list):
        for item in raw_meas:
            if not isinstance(item, dict) or "endpoint" not in item or "value" not in item:
                continue
            if parent_id and item.get("parent_id") and item.get("parent_id") != parent_id:
                continue
            if not _accept(item):
                continue
            observed[str(item["endpoint"])] = item["value"]


def _load_verified_measurement_files(
    raw_files: Any,
    workspace: Path,
    observed: dict[str, Any],
    *,
    parent_id: Any,
    require_measured_here: bool,
) -> None:
    if isinstance(raw_files, (str, Path)):
        files: list[Any] = [raw_files]
    elif isinstance(raw_files, list):
        files = list(raw_files)
    else:
        return

    for raw in files:
        if not isinstance(raw, (str, Path)):
            continue
        candidate = Path(raw)
        resolved = candidate if candidate.is_absolute() else (workspace / candidate)
        if not resolved.is_file():
            continue
        try:
            text = resolved.read_text(encoding="utf-8")
        except OSError:
            continue

        payloads: list[Any] = []
        if resolved.suffix.lower() == ".jsonl":
            for line in text.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    payloads.append(json.loads(stripped))
                except json.JSONDecodeError:
                    continue
        else:
            try:
                payloads.append(json.loads(text))
            except json.JSONDecodeError:
                continue

        for obj in payloads:
            if isinstance(obj, dict) and "measurements" in obj:
                _ingest_measurement_payload(
                    obj["measurements"],
                    observed,
                    parent_id=parent_id,
                    require_measured_here=require_measured_here,
                    verified=True,
                )
            else:
                _ingest_measurement_payload(
                    obj,
                    observed,
                    parent_id=parent_id,
                    require_measured_here=require_measured_here,
                    verified=True,
                )


def _collect_measurements(
    payload: dict[str, Any],
    spec: dict[str, Any],
    deliverable_json: dict[str, Any] | None,
    workspace: Path,
    *,
    trust_inline_measurements: bool = True,
    deliverable_smiles: str | None = None,
) -> dict[str, Any]:
    """Gather observed measurements from verified evidence only when evidence-first is active."""
    observed: dict[str, Any] = {}

    explicit_parent_id = (
        payload.get("parent_id")
        or spec.get("parent_id")
        or (deliverable_json.get("parent_id") if deliverable_json else None)
    )
    require_measured_here = _requires_measured_here(payload, spec)

    ledger_dir_arg = payload.get("ledger_dir") or spec.get("ledger_dir")
    ledger_path = resolve_ledger_dir(workspace=workspace, ledger_dir=ledger_dir_arg)
    parent_id = _resolve_candidate_parent_id(
        explicit_parent_id=explicit_parent_id,
        deliverable_smiles=deliverable_smiles,
        ledger_path=ledger_path,
    )
    if (ledger_path / "measurements.jsonl").is_file() and parent_id:
        ledger = WorkspaceLedger(ledger_path)
        evidence_filter = "measured_here" if require_measured_here else None
        for rec in ledger.list_measurements(
            parent_id=str(parent_id),
            evidence_class=evidence_filter,
            view="active",
        ):
            observed[rec.endpoint] = rec.value

    verified_files = payload.get("verified_measurement_files")
    if verified_files is None:
        verified_files = spec.get("verified_measurement_files")
    _load_verified_measurement_files(
        verified_files,
        workspace,
        observed,
        parent_id=parent_id,
        require_measured_here=require_measured_here,
    )

    if trust_inline_measurements:
        if deliverable_json and "measurements" in deliverable_json:
            _ingest_measurement_payload(
                deliverable_json["measurements"],
                observed,
                parent_id=parent_id,
                require_measured_here=require_measured_here,
                verified=False,
            )
        if "measurements" in spec:
            _ingest_measurement_payload(
                spec["measurements"],
                observed,
                parent_id=parent_id,
                require_measured_here=require_measured_here,
                verified=False,
            )
        if "measurements" in payload:
            _ingest_measurement_payload(
                payload["measurements"],
                observed,
                parent_id=parent_id,
                require_measured_here=require_measured_here,
                verified=False,
            )

    return observed


def _iter_claimed_measurements(
    raw_meas: Any,
    parent_id: Any,
) -> list[tuple[str, Any]]:
    claims: list[tuple[str, Any]] = []
    if isinstance(raw_meas, dict):
        for key, value in raw_meas.items():
            if isinstance(value, dict) and "value" in value:
                if value.get("evidence_class") not in (None, "measured_here"):
                    continue
                claims.append((str(key), value["value"]))
            else:
                claims.append((str(key), value))
    elif isinstance(raw_meas, list):
        for item in raw_meas:
            if not isinstance(item, dict) or "endpoint" not in item or "value" not in item:
                continue
            if parent_id and item.get("parent_id") and item.get("parent_id") != parent_id:
                continue
            if item.get("evidence_class") not in (None, "measured_here"):
                continue
            claims.append((str(item["endpoint"]), item["value"]))
    return claims


def _check_unverified_self_reported_measurements(
    deliverable_json: dict[str, Any] | None,
    observed: dict[str, Any],
    parent_id: Any,
) -> list[GuardDefect]:
    defects: list[GuardDefect] = []
    if not deliverable_json or "measurements" not in deliverable_json:
        return defects

    seen: set[str] = set()
    for endpoint, claimed in _iter_claimed_measurements(
        deliverable_json["measurements"], parent_id
    ):
        if endpoint in seen:
            continue
        seen.add(endpoint)
        if endpoint not in observed:
            defects.append(
                GuardDefect(
                    code="UNVERIFIED_SELF_REPORTED_MEASUREMENT",
                    message=(
                        f"Deliverable self-reports measured value for {endpoint!r} that is "
                        "absent from the active workspace ledger."
                    ),
                    details={
                        "endpoint": endpoint,
                        "claimed_value": claimed,
                        "ledger_value": None,
                        "source": "deliverable_json",
                    },
                )
            )
        elif observed[endpoint] != claimed:
            defects.append(
                GuardDefect(
                    code="UNVERIFIED_SELF_REPORTED_MEASUREMENT",
                    message=(
                        f"Deliverable self-reports {endpoint!r}={claimed!r} but active ledger "
                        f"records {observed[endpoint]!r}."
                    ),
                    details={
                        "endpoint": endpoint,
                        "claimed_value": claimed,
                        "ledger_value": observed[endpoint],
                        "source": "deliverable_json",
                    },
                )
            )
    return defects


def _extract_budget_and_time(
    payload: dict[str, Any], spec: dict[str, Any]
) -> tuple[Any, float | None, float]:
    budget_remaining: Any = payload.get("budget_remaining")
    if budget_remaining is None and isinstance(payload.get("budget"), dict):
        budget_remaining = payload["budget"].get("remaining")
    if budget_remaining is None:
        budget_remaining = spec.get("budget_remaining")
    if budget_remaining is None and isinstance(spec.get("budget"), dict):
        budget_remaining = spec["budget"].get("remaining")

    time_raw = payload.get("time_remaining_s")
    if time_raw is None and isinstance(payload.get("budget"), dict):
        time_raw = payload["budget"].get("time_remaining_s")
    if time_raw is None:
        time_raw = spec.get("time_remaining_s")
    if time_raw is None and isinstance(spec.get("budget"), dict):
        time_raw = spec["budget"].get("time_remaining_s")
    time_remaining = float(time_raw) if _is_finite_number(time_raw) else None

    min_time_raw = payload.get("min_time_remaining_s", spec.get("min_time_remaining_s", 0.0))
    min_time = float(min_time_raw) if _is_finite_number(min_time_raw) else 0.0
    return budget_remaining, time_remaining, min_time


def _budget_available_for_property(
    budget_remaining: Any,
    prop_name: str,
    property_budget_map: dict[str, str],
) -> bool:
    if budget_remaining is None:
        return False
    if _is_finite_number(budget_remaining):
        return float(budget_remaining) > 0.0
    if isinstance(budget_remaining, dict):
        bucket = property_budget_map.get(prop_name)
        if bucket is not None:
            val = budget_remaining.get(bucket)
            return _is_finite_number(val) and float(val) > 0.0
        return any(_is_finite_number(v) and float(v) > 0.0 for v in budget_remaining.values())
    return False


def _load_json_dict_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _resolve_optional_path(raw: Any, cwd: Path, default_rel: Path) -> Path:
    if isinstance(raw, (str, Path)) and str(raw).strip():
        cand = Path(str(raw).strip())
        return cand if cand.is_absolute() else (cwd / cand)
    return cwd / default_rel


def _expand_observed_synonyms(observed: Mapping[str, Any]) -> dict[str, Any]:
    expanded = dict(observed)
    if not expanded:
        return expanded
    for left, right in _METRIC_SYNONYMS:
        if left in expanded and right not in expanded:
            expanded[right] = expanded[left]
        elif right in expanded and left not in expanded:
            expanded[left] = expanded[right]
    return expanded


_NON_BLOCKING_TERMINATION_REASONS: frozenset[str] = frozenset(
    {
        "USER_CANCELED",
        "ERROR",
        "MAX_INVOCATIONS",
        "MAX_FORCED_INVOCATIONS",
        "MAX_TOKEN_BUDGET_EXCEEDED",
        "TERMINAL_CUSTOM_HOOK",
    }
)


def _extract_workspace_from_payload(payload: dict[str, Any]) -> str | None:
    ws_paths = payload.get("workspacePaths")
    if isinstance(ws_paths, list):
        for item in ws_paths:
            if isinstance(item, str) and item.strip():
                return item.strip()
    return None


def evaluate_stop(
    payload: dict[str, Any],
    *,
    workspace: str | Path | None = None,
    spec: dict[str, Any] | None = None,
    state_dir: str | Path | None = None,
    max_blocks: int | None = None,
    session_id: str | None = None,
) -> GuardDecision:
    """Evaluate Stop Gate for objective hard defects, bounded by max_blocks."""
    if payload.get("stop_hook_active") is True:
        # Claude Code and Codex already continued this turn after a Stop decision.
        return GuardDecision(decision="allow", defects=[], reason="", extra={"counterexamples": []})
    cwd = Path(
        workspace
        or payload.get("cwd")
        or payload.get("workspace")
        or _extract_workspace_from_payload(payload)
        or os.getcwd()
    ).resolve()

    from md_harness.guards.preflight import is_dev_repository

    if (
        is_dev_repository(cwd)
        and not bool((spec or {}).get("force_runtime_guard"))
        and os.environ.get("MD_GUARD_FORCE_RUNTIME", "").strip().lower() not in {"1", "true", "yes"}
    ):
        return GuardDecision(
            decision="allow",
            defects=[],
            reason="",
            extra={"dev_repo_bypass": True, "workspace": str(cwd), "counterexamples": []},
        )

    term_reason = str(
        payload.get("terminationReason") or payload.get("termination_reason") or ""
    ).strip().upper()
    if term_reason in _NON_BLOCKING_TERMINATION_REASONS:
        return GuardDecision(
            decision="allow",
            defects=[],
            reason="",
            extra={
                "bypassed_termination_reason": term_reason,
                "counterexamples": [],
            },
        )

    merged_spec: dict[str, Any] = {}
    if isinstance(payload.get("audit_spec"), dict):
        merged_spec.update(payload["audit_spec"])
    if isinstance(spec, dict):
        merged_spec.update(spec)

    resolved_max_blocks = max_blocks
    if resolved_max_blocks is None:
        raw_mb = payload.get("max_blocks", merged_spec.get("max_blocks"))
        if raw_mb is None:
            env_mb = os.environ.get("MD_GUARD_MAX_STOP_BLOCKS")
            raw_mb = int(env_mb) if env_mb and env_mb.isdigit() else DEFAULT_MAX_STOP_BLOCKS
        resolved_max_blocks = max(0, int(raw_mb))

    resolved_session = (
        session_id
        or str(payload.get("session_id") or payload.get("conversationId") or "")
        or f"ws_{hashlib.sha256(str(cwd).encode('utf-8')).hexdigest()[:12]}"
    )

    resolved_state_dir = resolve_state_dir(state_dir=state_dir, workspace=cwd)
    sfile = _state_file(resolved_session, resolved_state_dir)
    state = _load_stop_state(sfile, resolved_session)
    prior_blocks = int(state.get("stop_blocks", 0))

    if prior_blocks >= resolved_max_blocks:
        return GuardDecision(
            decision="allow",
            defects=[],
            reason="",
            extra={
                "block_count": prior_blocks,
                "max_blocks": resolved_max_blocks,
                "limit_reached": True,
                "state_path": str(sfile),
                "counterexamples": [],
            },
        )

    defects: list[GuardDefect] = []
    counterexamples: list[dict[str, Any]] = []
    counterexample_by_metric: dict[str, dict[str, Any]] = {}

    # 1. Declared deliverable existence / non-emptiness / validity.
    raw_deliverables: list[str] = []
    for source_obj in (merged_spec, payload):
        single = source_obj.get("deliverable")
        if isinstance(single, str) and single.strip():
            raw_deliverables.append(single.strip())
        multi = source_obj.get("deliverables")
        if isinstance(multi, list):
            for item in multi:
                if isinstance(item, str) and item.strip():
                    raw_deliverables.append(item.strip())
    if not raw_deliverables:
        env_deliv = os.environ.get("MD_GUARD_DELIVERABLE", "").strip()
        if env_deliv:
            raw_deliverables.append(env_deliv)
    contract_obj = _load_json_dict_if_exists(cwd / ".md_harness" / "task_contract.json") or {}
    if not raw_deliverables and isinstance(contract_obj.get("deliverable"), Mapping):
        auto_deliv = contract_obj["deliverable"].get("file_path")
        if isinstance(auto_deliv, str) and auto_deliv.strip():
            raw_deliverables.append(auto_deliv.strip())

    seen_deliv: set[Path] = set()
    deliverable_json: dict[str, Any] | None = None
    deliverable_smiles: str | None = None
    deliverable_defects: list[GuardDefect] = []
    # A generic deliverable must not suppress the registered first-screen check.
    for declaration in (contract_obj, merged_spec, payload):
        if declaration.get("task_type") != "first_screen":
            continue
        from md_harness.guards.first_screen import SCREEN_ERRORS, FirstScreen

        try:
            FirstScreen.from_dict(declaration).verify(cwd)
        except SCREEN_ERRORS as exc:
            defect = GuardDefect(code="FIRST_SCREEN_INCOMPLETE", message=str(exc)[:300])
            deliverable_defects.append(defect)
            defects.append(defect)
        break
    for raw_p in raw_deliverables:
        p = Path(raw_p)
        resolved = p if p.is_absolute() else (cwd / p)
        if resolved in seen_deliv:
            continue
        seen_deliv.add(resolved)
        d_defects, parsed = _check_deliverable(resolved)
        deliverable_defects.extend(d_defects)
        defects.extend(d_defects)
        if parsed is not None and deliverable_json is None:
            deliverable_json = parsed
        if not d_defects and deliverable_smiles is None:
            deliverable_smiles = _extract_deliverable_smiles(resolved)

    # 2. Known hard constraints against measured values (explicit or auto-discovered scorecard_rules.json).
    hard_rules: list[dict[str, Any]] = []
    explicit_hard_supplied = False
    for source_obj in (merged_spec, payload):
        if "hard_constraints" in source_obj:
            explicit_hard_supplied = True
            rules = source_obj.get("hard_constraints")
            if isinstance(rules, list):
                hard_rules.extend(r for r in rules if isinstance(r, dict))
        constraints = source_obj.get("constraints")
        if isinstance(constraints, dict) and "hard" in constraints:
            explicit_hard_supplied = True
            if isinstance(constraints.get("hard"), list):
                hard_rules.extend(r for r in constraints["hard"] if isinstance(r, dict))

    if not explicit_hard_supplied:
        rules_path = _resolve_optional_path(
            merged_spec.get("scorecard_rules_path") or payload.get("scorecard_rules_path"),
            cwd,
            Path(".md_harness") / "scorecard_rules.json",
        )
        auto_rules_obj = _load_json_dict_if_exists(rules_path)
        if auto_rules_obj is not None:
            hard_rules.extend(_scorecard_rules_to_hard_constraints(auto_rules_obj))

    require_measured_here = _requires_measured_here(payload, merged_spec)
    evidence_first = _evidence_first_enabled(payload, merged_spec)
    trust_inline_measurements = _resolve_trust_inline_measurements(payload, merged_spec)
    observed = _collect_measurements(
        payload,
        merged_spec,
        deliverable_json,
        cwd,
        trust_inline_measurements=trust_inline_measurements,
        deliverable_smiles=deliverable_smiles,
    )

    if not trust_inline_measurements and (require_measured_here or evidence_first):
        ledger_dir_arg = payload.get("ledger_dir") or merged_spec.get("ledger_dir")
        ledger_path = resolve_ledger_dir(workspace=cwd, ledger_dir=ledger_dir_arg)
        measurement_parent_id = _resolve_candidate_parent_id(
            explicit_parent_id=(
                payload.get("parent_id")
                or merged_spec.get("parent_id")
                or (deliverable_json.get("parent_id") if deliverable_json else None)
            ),
            deliverable_smiles=deliverable_smiles,
            ledger_path=ledger_path,
        )
        defects.extend(
            _check_unverified_self_reported_measurements(
                deliverable_json, observed, measurement_parent_id
            )
        )

    defects.extend(
        _check_stale_deliverable_vs_ledger(
            deliverable_json,
            cwd=cwd,
            merged_spec=merged_spec,
            payload=payload,
            hard_rules=hard_rules,
        )
    )

    eval_observed = _expand_observed_synonyms(observed)

    for rule in hard_rules:
        endpoint = str(rule.get("endpoint") or rule.get("property") or "").strip()
        if not endpoint or endpoint not in eval_observed:
            continue
        passed, msg, ce = _evaluate_constraint_with_counterexample(rule, eval_observed[endpoint])
        if not passed:
            if ce is not None:
                counterexamples.append(ce)
                counterexample_by_metric.setdefault(endpoint, ce)
            defects.append(
                GuardDefect(
                    code="HARD_CONSTRAINT_VIOLATED",
                    message=msg,
                    details={
                        "endpoint": endpoint,
                        "observed": eval_observed[endpoint],
                        "rule": rule,
                        **({"counterexample": ce} if ce is not None else {}),
                    },
                )
            )

    # 2b. Pre-sealed GSR DAG evaluation (.md_harness/eval_graph.json) when observed is non-empty.
    gsr_summary: dict[str, Any] | None = None
    if observed:
        raw_graph = merged_spec.get("eval_graph") or payload.get("eval_graph")
        if isinstance(raw_graph, Mapping):
            eval_graph_obj: dict[str, Any] | None = dict(raw_graph)
        else:
            eval_graph_path = _resolve_optional_path(
                merged_spec.get("eval_graph_path") or payload.get("eval_graph_path"),
                cwd,
                Path(".md_harness") / "eval_graph.json",
            )
            eval_graph_obj = _load_json_dict_if_exists(eval_graph_path)

        if eval_graph_obj is not None:
            gsr_evidence: dict[str, Any] = {
                "deliverable_valid": len(deliverable_defects) == 0,
                **eval_observed,
            }
            try:
                gsr_verdict = evaluate_gsr_graph(eval_graph_obj, gsr_evidence)
            except ValueError:
                gsr_verdict = None

            if gsr_verdict is not None:
                gsr_summary = {
                    "rubric_id": gsr_verdict.get("rubric_id"),
                    "graph_sha256": gsr_verdict.get("graph_sha256"),
                    "verdict": gsr_verdict.get("verdict"),
                    "passed": gsr_verdict.get("passed"),
                    "score": gsr_verdict.get("score"),
                }
                node_by_id = {
                    str(n["id"]): n
                    for n in (eval_graph_obj.get("nodes") or ())
                    if isinstance(n, Mapping) and "id" in n
                }
                for veto_ce in gsr_verdict.get("veto_failures") or ():
                    if not isinstance(veto_ce, Mapping):
                        continue
                    metric = str(veto_ce.get("metric") or "").strip()
                    nid = str(veto_ce.get("node_id") or f"gsr_{metric}")
                    node_spec = node_by_id.get(nid, {})
                    node_op = str(node_spec.get("op") or "").strip().lower()
                    is_presence_gate = node_op in {"exists", "non_empty"}
                    if not metric or metric == "deliverable_valid":
                        continue
                    if metric not in gsr_evidence and not is_presence_gate:
                        continue
                    if metric in counterexample_by_metric:
                        counterexample_by_metric[metric]["node_id"] = nid
                        continue
                    if isinstance(node_spec, Mapping) and not is_presence_gate:
                        _, msg, rich_ce = _evaluate_constraint_with_counterexample(
                            dict(node_spec),
                            gsr_evidence.get(metric),
                            node_id=nid,
                        )
                    else:
                        rich_ce = None
                        msg = ""
                    ce_obj = rich_ce or dict(veto_ce)
                    if not msg:
                        msg = (
                            f"{metric}={ce_obj.get('observed')!r} violates {ce_obj.get('expected')} "
                            f"(margin={ce_obj.get('margin')!r}; {ce_obj.get('remediation')})"
                        )
                    counterexamples.append(ce_obj)
                    counterexample_by_metric[metric] = ce_obj
                    defects.append(
                        GuardDefect(
                            code="HARD_CONSTRAINT_VIOLATED",
                            message=msg,
                            details={
                                "endpoint": metric,
                                "observed": ce_obj.get("observed"),
                                "node_id": nid,
                                "counterexample": ce_obj,
                            },
                        )
                    )

    # 3. Unmeasured required properties ONLY when both budget AND time remain.
    required_props: list[str] = []
    for source_obj in (merged_spec, payload):
        req = source_obj.get("required_properties")
        if isinstance(req, list):
            for prop in req:
                if isinstance(prop, str) and prop.strip() and prop.strip() not in required_props:
                    required_props.append(prop.strip())
    for rule in hard_rules:
        if rule.get("required"):
            ep = str(rule.get("endpoint") or rule.get("property") or "").strip()
            if ep and ep not in required_props:
                required_props.append(ep)

    budget_remaining, time_remaining_s, min_time_remaining_s = _extract_budget_and_time(
        payload, merged_spec
    )
    time_remains = time_remaining_s is None or time_remaining_s > min_time_remaining_s
    prop_budget_map = dict(
        merged_spec.get("property_budget_map") or payload.get("property_budget_map") or {}
    )

    if required_props and time_remains:
        missing_with_budget = [
            prop
            for prop in required_props
            if prop not in eval_observed
            and _budget_available_for_property(budget_remaining, prop, prop_budget_map)
        ]
        if missing_with_budget:
            missing_csv = ", ".join(missing_with_budget)
            unmeas_ce = {
                "node_id": "required_measurements",
                "kind": "EVIDENCE_GATE",
                "metric": missing_csv,
                "observed": None,
                "expected": "measured_here",
                "margin": None,
                "deficit": len(missing_with_budget),
                "remediation": f"measure required properties before stopping: {missing_csv}",
            }
            counterexamples.append(unmeas_ce)
            defects.append(
                GuardDefect(
                    code="UNMEASURED_REQUIRED_PROPERTY",
                    message=(
                        "Unmeasured required properties while budget and time remain: "
                        + missing_csv
                    ),
                    details={
                        "missing_properties": missing_with_budget,
                        "budget_remaining": budget_remaining,
                        "time_remaining_s": time_remaining_s,
                        "counterexample": unmeas_ce,
                    },
                )
            )

    extra_out: dict[str, Any] = {
        "block_count": prior_blocks,
        "max_blocks": resolved_max_blocks,
        "limit_reached": False,
        "state_path": str(sfile),
        "counterexamples": counterexamples,
    }
    if gsr_summary is not None:
        extra_out["gsr_verdict"] = gsr_summary

    if not defects:
        return GuardDecision(
            decision="allow",
            defects=[],
            reason="",
            extra=extra_out,
        )

    new_blocks = prior_blocks + 1
    state["stop_blocks"] = new_blocks
    state.setdefault("history", []).append(
        {
            "recorded_utc": utc_now_iso(),
            "block_number": new_blocks,
            "defect_codes": [d.code for d in defects],
        }
    )
    _save_stop_state(sfile, state)

    extra_out["block_count"] = new_blocks
    reason = (
        f"STOP_GATE blocked ({new_blocks}/{resolved_max_blocks}): "
        + "; ".join(f"[{d.code}] {d.message}" for d in defects)
    )
    return GuardDecision(
        decision="block",
        defects=defects,
        reason=reason,
        extra=extra_out,
    )
