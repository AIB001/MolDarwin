"""Replay the same RBFE evidence gates at readout, resume and aggregation."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

MAX_DRIFT = 1.5
MIN_OVERLAP = 0.03
MAX_UNCERTAINTY = 1.0
MAX_CLOSURE = 1.0
PENDING = ".rbfe_readout_pending"


def _number(value: Any) -> float | None:
    if type(value) not in (int, float):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:
        return None


def _unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON key")
    return obj


def _record(summary: dict[str, Any]) -> dict[str, Any]:
    # PRISM emits matching records and results aliases. Never pick a favorable
    # first observation from a multi-edge, ambiguous or conflicting summary.
    entries = [summary[k] for k in ("records", "results", "fep_results", "fep") if k in summary]
    if not entries:
        return summary
    for rows in entries:
        if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
            raise ValueError("expected one FEP record")
        if json.dumps(rows, sort_keys=True) != json.dumps(entries[0], sort_keys=True):
            raise ValueError("conflicting summary aliases")
    return entries[0][0]


def validate_edge(
    row: dict[str, Any], *, start: str, end: str, experimental: float | None,
    summary: dict[str, Any] | None = None, expected_cofactor: bool = False,
) -> dict[str, Any]:
    """Require affirmative physical diagnostics, not just a cached pass bit."""
    missing: list[str] = []
    failed: list[str] = []
    meta = row.get("metadata", {})
    if not isinstance(meta, dict):
        meta = {}
        missing.append("metadata")
    source = row
    if "edge_sources" in meta:
        sources = meta["edge_sources"]
        if not isinstance(sources, list) or len(sources) != 1 or not isinstance(sources[0], dict):
            missing.append("unique_edge_source")
        else:
            source = sources[0]

    def metric(*keys: str) -> float | None:
        values = [_number(obj[k]) for obj in (row, meta, source) for k in keys if k in obj]
        if not values or None in values:
            missing.append(keys[0])
            return None
        if len(set(values)) > 1:
            failed.append("conflicting_" + keys[0])
        return values[0]

    if not start.strip() or not end.strip() or start == end or source.get("from_id") != start or source.get("to_id") != end:
        missing.append("directed_edge_identity")
    envelope = summary or {}
    for obj in (envelope, row, meta, source, envelope.get("metadata", {}), source.get("metadata", {})):
        if not isinstance(obj, dict):
            missing.append("metadata")
            continue
        for key, expected in (("from_id", start), ("to_id", end), ("anchor_ligand", start),
                              ("parent_id", end), ("edge", f"{start}->{end}"), ("edge_id", f"{start}->{end}")):
            if key in obj and obj[key] != expected:
                failed.append("conflicting_" + key)
        if obj.get("status", "ok") != "ok" or obj.get("result_type", "prism_fep") != "prism_fep":
            failed.append("readout_status")
        if summary is not None and obj.get("validated", True) is not True:
            failed.append("validated")
        for key in ("converged", "quality_passed", "l0_passed", "control_gate_passed", "topology_l0_passed",
                    "l0_plus_passed", "network_converged", "reference_declared", "completed", "time_split_passed",
                    "physics_l0_plus_passed", "passed"):
            if obj.get(key, True) is not True:
                failed.append(key)
        gate = obj.get("control_gate")
        if gate is not None and (not isinstance(gate, dict) or gate.get("passed_gate") is not True):
            failed.append("control_gate")
        patch = obj.get("patch_info", {})
        if not isinstance(patch, dict) or patch.get("topology_l0_passed", True) is not True:
            failed.append("topology_l0_passed")
        for key in ("preflight_audit", "protonation_audit"):
            audit = obj.get(key)
            if audit is not None and (not isinstance(audit, dict) or audit.get("ok", True) is not True
                                      or audit.get("any_charge_mismatch", False) is not False):
                failed.append(key)
        for key in ("diagnostic_only", "convergence_unreported"):
            if obj.get(key, False) is not False:
                failed.append(key)
        for key in ("topology_l0_audit", "physics_l0_plus_audit", "physics_l0_plus_recheck"):
            if key in obj:
                audit = obj[key]
                if not isinstance(audit, dict) or type(audit.get("passed")) is not bool:
                    missing.append(key)
                elif not audit["passed"]:
                    failed.append(key)
                elif "charge_audit" in audit and (
                    not isinstance(audit["charge_audit"], dict) or audit["charge_audit"].get("passed") is not True
                ):
                    failed.append("charge_audit")
        if obj.get("estimator") == "mixed":
            failed.append("mixed_estimators")
        if "leg_estimators" in obj:
            legs = obj["leg_estimators"]
            if not isinstance(legs, dict) or not legs.get("bound") or legs.get("bound") != legs.get("unbound"):
                failed.append("mixed_estimators")

    network = envelope.get("fep_network")
    if network is not None and (
        not isinstance(network, dict) or network.get("network_converged") is not True
        or network.get("reference_declared") is not True or network.get("anchor_ligand") != start
        or network.get("n_edges_total") != 1 or network.get("n_edges_valid") != 1
        or network.get("failed_edges") or network.get("flagged_edges") or network.get("cycles_exceeding_limit")
    ):
        failed.append("fep_network")
    for obj in (envelope, row, meta, source, network if isinstance(network, dict) else {}):
        for key in ("replicate_consistency", "forward_reverse_consistency", "cycle_closure"):
            check = obj.get(key)
            if check is None:
                continue
            if not isinstance(check, dict):
                failed.append(key)
                continue
            field = "max_abs_kcal_mol" if key == "cycle_closure" else "max_disagreement_kcal_mol"
            if check.get("passed") is None and check.get(field) is None:
                continue
            value = _number(check.get(field))
            if check.get("passed") is not True or value is None or not 0 <= value <= MAX_CLOSURE:
                failed.append(key)
    if type(row.get("converged")) is not bool or type(source.get("converged")) is not bool:
        missing.append("converged")
    topo = row.get("topology_l0_audit")
    physics = row.get("physics_l0_plus_audit")
    if not isinstance(topo, dict):
        missing.append("topology_l0_audit")
    elif topo.get("dummy_bridge_count", 0) != 0 or topo.get("teleported_real_bond_count", 0) != 0:
        failed.append("topology_l0_audit")
    if not isinstance(physics, dict):
        missing.append("physics_l0_plus_audit")
    elif expected_cofactor and physics.get("cofactor_present") is not True:
        failed.append("missing_expected_cofactor")

    pred = metric("pred_ddg_kcal_mol", "ddg_kcal_mol", "delta_delta_g_kcal_mol")
    sigma = metric("pred_ddg_err_kcal_mol", "ddg_err_kcal_mol", "ddg_std_kcal_mol", "uncertainty_kcal_mol")
    if sigma is not None and not 0 < sigma <= MAX_UNCERTAINTY:
        failed.append("uncertainty")
    overlap = metric("min_phase_space_overlap", "phase_space_overlap", "overlap_min")
    bound_overlap = metric("bound_min_overlap")
    unbound_overlap = metric("unbound_min_overlap")
    if any(v is not None and not MIN_OVERLAP <= v <= 1 for v in (overlap, bound_overlap, unbound_overlap)):
        failed.append("overlap")
    if None not in (overlap, bound_overlap, unbound_overlap) and overlap != min(bound_overlap, unbound_overlap):
        failed.append("inconsistent_min_overlap")

    drift = metric("time_split_drift_kcal_mol", "hysteresis_kcal_mol")
    bound = metric("bound_hysteresis_kcal_mol", "bound_time_split_drift_kcal_mol")
    unbound = metric("unbound_hysteresis_kcal_mol", "unbound_time_split_drift_kcal_mol")
    for leg, value in (("bound", bound), ("unbound", unbound), ("relative", drift)):
        if value is not None and abs(value) > MAX_DRIFT:
            failed.append(leg + "_time_split_drift")

    exp = _number(experimental)
    if exp is None:
        missing.append("experimental_reference")
    error = _number(abs(pred - exp)) if pred is not None and exp is not None else None
    if error is None:
        missing.append("abs_error_kcal_mol")
    passed = not missing and not failed
    return {
        "edge": f"{start}->{end}", "from_id": start, "to_id": end,
        "pred_ddg_kcal_mol": pred, "pred_ddg_err_kcal_mol": sigma, "exp_ddg_kcal_mol": exp,
        "abs_error_kcal_mol": round(error, 4) if error is not None else None,
        "min_phase_space_overlap": overlap, "bound_min_overlap": bound_overlap, "unbound_min_overlap": unbound_overlap,
        "hysteresis_kcal_mol": drift, "time_split_drift_kcal_mol": drift,
        "bound_hysteresis_kcal_mol": bound, "unbound_hysteresis_kcal_mol": unbound,
        "time_split_passed": None if None in (drift, bound, unbound) else max(map(abs, (drift, bound, unbound))) <= MAX_DRIFT,
        "topology_l0_audit": topo, "physics_l0_plus_audit": physics,
        "topology_l0_passed": isinstance(topo, dict) and topo.get("passed") is True
        and not {"topology_l0_passed", "topology_l0_audit"}.intersection(failed + missing),
        "converged": row.get("converged") is True and "converged" not in failed + missing,
        "completed": pred is not None, "l0_passed": passed, "quality_passed": passed,
        "validation_status": "incomplete" if missing else "rejected" if failed else "validated",
        "missing_diagnostics": sorted(set(missing)), "rejection_reasons": sorted(set(failed)),
    }


def read_edge(path: Path, start: str, end: str, experimental: float | None, *, resumed: bool,
              expected_cofactor: bool = False) -> dict[str, Any]:
    try:
        if (path.parent / PENDING).exists():
            raise ValueError("unfinished readout")
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing or unsafe summary")
        summary = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
        if not isinstance(summary, dict):
            raise TypeError("invalid summary")
        json.dumps(summary, allow_nan=False)
        result = validate_edge(_record(summary), start=start, end=end, experimental=experimental,
                               summary=summary, expected_cofactor=expected_cofactor)
        if result["l0_passed"] and (path.parent / "GMX_PROLIG_FEP").is_dir():
            from prism.physics_readout import audit_fep_physics_l0_plus

            audit = audit_fep_physics_l0_plus(path.parent, expected_cofactor=expected_cofactor)
            result["physics_l0_plus_recheck"] = audit
            if audit.get("passed") is not True:
                result.update(quality_passed=False, l0_passed=False, validation_status="rejected")
                result["rejection_reasons"].append("physics_l0_plus_recheck")
    except (OSError, TypeError, ValueError, RuntimeError, ImportError) as exc:
        result = validate_edge({}, start=start, end=end, experimental=experimental)
        result["rejection_reasons"].append(f"invalid_summary: {exc}")
    return {**result, "summary_path": str(path), "resumed_from_summary": resumed, "wall_s": 0.0}


def error_stats(errors: list[float]) -> tuple[float | None, float | None]:
    if not errors:
        return None, None
    return round(sum(v / len(errors) for v in errors), 4), round(math.hypot(*errors) / math.sqrt(len(errors)), 4)


def evaluate_edges(rows: list[Any], *, expected_cofactor: bool = False) -> dict[str, Any]:
    """Count every attempt. A completed estimate can still lack validation evidence."""
    from prism.physics_readout import analyze_fep_network, solve_cycle_closure_mle

    edges = []
    for raw in rows:
        row = raw if isinstance(raw, dict) else {}
        start, end = row.get("from_id"), row.get("to_id")
        # A network veto also sets the legacy L0 bit. Replay its measurements
        # separately, retaining the original veto for the final decision below.
        local = dict(row)
        if row.get("network_vetoes") and row.get("validated") is False:
            local.pop("l0_passed", None)
        edge = validate_edge(local, start=start if isinstance(start, str) else "",
                             end=end if isinstance(end, str) else "", experimental=row.get("exp_ddg_kcal_mol"),
                             expected_cofactor=expected_cofactor)
        for key in ("missing_diagnostics", "rejection_reasons"):
            old = row.get(key)
            if isinstance(old, list):
                edge[key] = sorted(set(edge[key]).union(map(str, old)))
        if edge["missing_diagnostics"] or edge["rejection_reasons"]:
            edge["quality_passed"] = edge["l0_passed"] = False
        edges.append({**row, **edge})

    # Re-reading one cached calculation cannot constitute an independent repeat.
    def observation(e: dict[str, Any]) -> str:
        return str(e.get("summary_path") or e.get("run_id") or e["edge"])

    counts = Counter(map(observation, edges))
    observations = []
    for edge in edges:
        if counts[observation(edge)] > 1:
            edge["quality_passed"] = edge["l0_passed"] = False
            edge["rejection_reasons"].append("duplicate_observation")
        if edge["quality_passed"]:
            observations.append({
                "from_id": edge["from_id"], "to_id": edge["to_id"], "converged": True,
                "ddg_kcal_mol": edge["pred_ddg_kcal_mol"], "ddg_err_kcal_mol": edge["pred_ddg_err_kcal_mol"],
                "phase_space_overlap": edge["min_phase_space_overlap"],
                "hysteresis_kcal_mol": edge["time_split_drift_kcal_mol"],
            })

    network = analyze_fep_network(observations, cycle_closure_limit_kcal=MAX_CLOSURE)
    # Two-edge loops are already evaluated by the independent pair tests.
    cycles = [c for c in network["cycles"] if c["length"] >= 3]
    closure = max((abs(c["closure_residual_kcal_mol"]) for c in cycles), default=None)
    checks = {k: network[k] for k in ("replicate_consistency", "forward_reverse_consistency")}
    checks["cycle_closure"] = {
        "cycles_checked": len(cycles), "max_abs_kcal_mol": closure,
        "passed": all(c["within_limit"] for c in cycles) if cycles else None,
    }
    vetoes = [k for k, check in checks.items() if check["passed"] is False]
    if observations and network["network_converged"] is not True and not vetoes:
        vetoes.append("network_unverified")
    for edge in edges:
        edge["validated"] = edge["quality_passed"] and not vetoes and edge.get("validated", True) is True
        edge["l0_passed"] = edge["validated"]
        edge["network_vetoes"] = vetoes
        edge["validation_status"] = ("incomplete" if edge["missing_diagnostics"] else
                                     "validated" if edge["validated"] else "rejected")

    valid = [e for e in edges if e["validated"]]
    fit = solve_cycle_closure_mle(valid)
    mue, rmse = error_stats([e["abs_error_kcal_mol"] for e in valid])
    mle_mue, mle_rmse = error_stats([
        abs(estimate["mle_ddg_kcal_mol"] - edge["exp_ddg_kcal_mol"])
        for edge, estimate in zip(valid, fit["edges"]) if fit["ok"]
    ])
    return {
        "n_edges": len(edges), "n_attempted": len(edges), "n_completed": sum(e["completed"] for e in edges),
        "n_validated": len(valid), "n_rejected": len(edges) - len(valid),
        "n_incomplete": sum(e["validation_status"] == "incomplete" for e in edges),
        "n_l0_passed": len(valid), "n_local_quality_passed": sum(e["quality_passed"] for e in edges),
        "mue_kcal_mol": mue, "rmse_kcal_mol": rmse, "mle_mue_kcal_mol": mle_mue, "mle_rmse_kcal_mol": mle_rmse,
        "cycle_closure_error_kcal_mol": closure, "cycle_closure_mle": fit, **checks, "edges": edges,
    }
