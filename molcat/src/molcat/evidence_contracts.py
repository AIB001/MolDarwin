"""Native evidence contracts and read-only report diagnostics."""

from __future__ import annotations

import math
from collections.abc import Mapping

CONTRACT_CARDS = {
    "molcat": {
        "schema": "md-domain-contract-card/1",
        "pillar": "molcat",
        # The CNN affinity scale at 298 K is a ranking proxy, never a measured free energy.
        "engine_kcal_scales": {"gnina_cnn_affinity": -1.364, "unidock_score": 1.0, "gnina_vina_score": 1.0},
        "protocol_gate_metrics": [],
        "nodes": [
            {
                "id": "mc_3d_h",
                "kind": "VETO_GATE",
                "metric": "pose_3d_explicit_h_valid",
                "op": "==",
                "threshold": True,
            },
            {
                "id": "mc_pains",
                "kind": "VETO_GATE",
                "metric": "pains_alert",
                "op": "==",
                "threshold": False,
            },
            {
                "id": "mc_pb",
                "kind": "VETO_GATE",
                "metric": "posebusters_valid",
                "op": "==",
                "threshold": True,
            },
        ],
    },
}

REPORT_SCHEMA = "molcat-screening-engine/1"
REVIEW_SKILLS = {
    "single_engine": "Distinguish a single engine result from independent consensus.",
    "partial_coverage": "Check which rows lacked configured scores before citing consensus.",
    "routing_saturated": "Report full deferral and compare actual resource use.",
    "uncalibrated": "Label the reported intervals as uncalibrated in the handoff.",
}


def finite_score(value: object) -> float | None:
    """Use identical numeric presence rules for native output and review."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def observed_checks(row: Mapping[str, object]) -> dict[str, bool]:
    """Only explicit boolean observations can support a quality check."""
    checks = {}
    for key in ("pose_3d_explicit_h_valid", "pains_alert", "posebusters_valid"):
        value = row.get(key)
        if value is None:
            continue
        if type(value) is not bool:
            raise ValueError(f"Invalid quality flag: {key}")
        checks[key] = value
    return checks


def engine_coverage(
    ranked: list[dict], weights: dict, *, traces: dict[str, dict] | None = None
) -> dict[str, int]:
    """Count contributors per row. A supplied fallback score has no engine attribution."""
    if any(not isinstance(k, str) or not k.strip() or k == "score" for k in weights):
        raise ValueError("Expected named engines separate from the fallback score")
    observed = set()
    single = fallback = partial = 0
    for row in ranked:
        sources = sorted(key for key in weights if finite_score(row.get(key)) is not None)
        if "score_sources" in row and row["score_sources"] != sources:
            raise ValueError("Reported score sources disagree with observed engine values")
        if not sources and finite_score(row.get("score")) is None:
            raise ValueError("Missing finite engine result or fallback score")
        if traces is not None:
            trace = traces.get(row["candidate_id"])
            if not trace or trace.get("zone") != row["zone"]:
                raise ValueError("Trace identity or zone disagrees with ranked rows")
            tool = "+".join(sources) or "fallback_score"
            if trace.get("score_sources", sources) != sources or trace.get("tool_used") != tool:
                raise ValueError("Trace sources disagree with observed engine values")
        observed.update(sources)
        single += len(sources) == 1
        fallback += not sources
        partial += len(sources) < len(weights)
    return {
        "configured": len(weights),
        "observed": len(observed),
        "single_rows": single,
        "fallback_rows": fallback,
        "partial_rows": partial,
    }


def report_coverage(report: dict) -> dict[str, int] | None:
    """Validate native accounting once. Empty screens have no measurable coverage."""
    if (
        not isinstance(report, dict)
        or report.get("schema") != REPORT_SCHEMA
        or report.get("ok") is not True
    ):
        raise ValueError("Expected a successful MolCat screening report")
    n, ranked = report.get("candidate_count"), report.get("ranked")
    if type(n) is not int or n < 0 or not isinstance(ranked, list) or len(ranked) != n:
        raise ValueError("Inconsistent candidate count")
    if not n:
        return None
    counts = report.get("zone_counts")
    weights = report.get("active_engine_weights")
    if not isinstance(counts, dict) or not isinstance(weights, dict) or not weights:
        raise ValueError("Missing routing counts or engine weights")
    if any(finite_score(v) is None or v <= 0 for v in weights.values()):
        raise ValueError("Invalid engine weight")
    if type(report.get("l2_calibrated")) is not bool:
        raise ValueError("Missing calibration status")
    actual = dict.fromkeys(("accept_high_conf", "reject_cheap", "escalate_high_fidelity"), 0)
    ids = set()
    for row in ranked:
        if not isinstance(row, dict) or row.get("zone") not in tuple(actual):
            raise ValueError("Invalid routing row")
        cid = row.get("candidate_id")
        if not isinstance(cid, str) or not cid.strip() or cid in ids:
            raise ValueError("Missing or duplicate candidate identifier")
        observed_checks(row)
        ids.add(cid)
        actual[row["zone"]] += 1
    if any(type(v) is not int for v in counts.values()) or counts != actual:
        raise ValueError("Routing totals disagree with ranked rows")
    traces = None
    if "trace_rows" in report:
        rows = report["trace_rows"]
        if not isinstance(rows, list) or len(rows) != n:
            raise ValueError("Inconsistent trace count")
        traces = {}
        for trace in rows:
            cid = trace.get("entity_id") if isinstance(trace, dict) else None
            if not isinstance(cid, str) or cid not in ids or cid in traces:
                raise ValueError("Unknown or duplicate trace identifier")
            traces[cid] = trace
    coverage = engine_coverage(ranked, weights, traces=traces)
    provided = report.get("engine_coverage", coverage)
    if provided != coverage or any(type(v) is not int for v in provided.values()):
        raise ValueError("Engine coverage disagrees with ranked rows")
    return coverage


def inspect_report(report: dict) -> tuple[set[str], set[str]]:
    """Translate verified report facts into required and optional review signals."""
    coverage = report_coverage(report)
    if coverage is None:
        return {"empty_screen"}, set()
    signals = set()
    if coverage["single_rows"]:
        signals.add("single_engine")
    if coverage["partial_rows"]:
        signals.add("partial_coverage")
    if report["zone_counts"]["escalate_high_fidelity"] == report["candidate_count"]:
        signals.add("routing_saturated")
    if not report["l2_calibrated"]:
        signals.add("uncalibrated")
    return set(), signals


def review_details(report: dict, matched: list[str]) -> dict:
    """Return bounded audit facts for the selected review skills only."""
    if not matched:
        return {}
    coverage = report_coverage(report)
    if coverage is None:
        return {}
    n = report["candidate_count"]
    details = {
        "single_engine": {"single_rows": coverage["single_rows"], "total": n},
        "partial_coverage": coverage,
        "routing_saturated": {
            "deferred": report["zone_counts"]["escalate_high_fidelity"],
            "total": n,
        },
        "uncalibrated": {"calibrated": report["l2_calibrated"], "total": n},
    }
    return {key: details[key] for key in matched if key in details}
