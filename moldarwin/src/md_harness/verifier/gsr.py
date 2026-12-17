"""Graph-Structured Rubrics (GSR) engine and RubricForge asymmetric meta-evaluation.

Implements:
  - Precompiled, SHA-256 content-addressed evaluation DAGs (`schema: "md-gsr-graph/1"`).
  - Typed nodes:
      * `VETO_GATE`: hard boolean/numeric predicate; any failure short-circuits
        overall verdict to `REJECT` (`passed=False`, `score=0.0`) and emits a
        minimal executable ARBITER counterexample.
      * `PARETO_REDUCE`: combines numeric child/metric margins via `weighted_sum`,
        `min_margin`, or `lcb_worst_margin`, emitting a continuous score and the
        tightest bottleneck counterexample.
      * `PREFERENCE`: calibrated soft tie-breaker evaluated strictly after all
        `VETO_GATE` nodes pass.
  - Asymmetric false-pass-rate meta-evaluation (`compute_asymmetric_verifier_metrics`)
    prioritizing `false_pass_rate = FP / (FP + TN)` against `max_false_pass_rate`.

Pure Python 3.10+ stdlib only.
"""

from __future__ import annotations

import heapq
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from md_harness.ledger.models import canonical_json_bytes, sha256_bytes

GSR_GRAPH_SCHEMA = "md-gsr-graph/1"
GSR_VERDICT_SCHEMA = "md-gsr-verdict/1"
META_EVAL_SCHEMA = "md-verifier-meta-eval/1"

NODE_KINDS: frozenset[str] = frozenset({"VETO_GATE", "PARETO_REDUCE", "PREFERENCE"})
_KIND_PRIORITY: dict[str, int] = {
    "VETO_GATE": 0,
    "PARETO_REDUCE": 1,
    "PREFERENCE": 2,
}

PREDICATE_OPS: frozenset[str] = frozenset(
    {"<=", "<", ">=", ">", "==", "!=", "between", "in", "not_in", "exists", "non_empty"}
)
_OP_ALIASES: dict[str, str] = {
    "<=": "<=",
    "le": "<=",
    "lte": "<=",
    "<": "<",
    "lt": "<",
    ">=": ">=",
    "ge": ">=",
    "gte": ">=",
    ">": ">",
    "gt": ">",
    "==": "==",
    "eq": "==",
    "!=": "!=",
    "ne": "!=",
    "between": "between",
    "in": "in",
    "not_in": "not_in",
    "exists": "exists",
    "non_empty": "non_empty",
}

REDUCE_MODES: frozenset[str] = frozenset({"weighted_sum", "min_margin", "lcb_worst_margin"})
_DIRECTION_ALIASES: dict[str, str] = {
    "higher_is_better": "higher_is_better",
    "maximize": "higher_is_better",
    "max": "higher_is_better",
    "higher": "higher_is_better",
    "lower_is_better": "lower_is_better",
    "minimize": "lower_is_better",
    "min": "lower_is_better",
    "lower": "lower_is_better",
}

_MISSING = object()


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _canonical_op(raw: Any, node_id: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Node {node_id!r}: 'op' must be a non-empty string")
    key = raw.strip().lower()
    canonical = _OP_ALIASES.get(key)
    if canonical is None:
        raise ValueError(
            f"Node {node_id!r}: unsupported op {raw!r}; expected one of {sorted(PREDICATE_OPS)}"
        )
    return canonical


def _canonical_direction(raw: Any, node_id: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Node {node_id!r}: 'direction' must be a non-empty string")
    canonical = _DIRECTION_ALIASES.get(raw.strip().lower())
    if canonical is None:
        raise ValueError(
            f"Node {node_id!r}: unsupported direction {raw!r}; "
            "expected 'higher_is_better' or 'lower_is_better'"
        )
    return canonical


def _resolve_metric(evidence: Mapping[str, Any], metric: str) -> Any:
    """Resolve a metric key or dotted path against an evidence mapping."""
    if metric in evidence:
        return evidence[metric]
    if "." in metric:
        cur: Any = evidence
        for part in metric.split("."):
            if isinstance(cur, Mapping) and part in cur:
                cur = cur[part]
            else:
                return _MISSING
        return cur
    return _MISSING


def _extract_numeric_and_sigma(raw: Any) -> tuple[float | None, float]:
    """Extract (value, uncertainty_sigma) from a scalar or structured uncertainty dict."""
    if _is_finite_number(raw):
        return float(raw), 0.0
    if isinstance(raw, Mapping):
        val = None
        for key in ("value", "mean", "estimate", "score"):
            if key in raw and _is_finite_number(raw[key]):
                val = float(raw[key])
                break
        sigma = 0.0
        for skey in ("uncertainty", "sem", "std", "sigma", "se", "error"):
            if skey in raw and _is_finite_number(raw[skey]) and float(raw[skey]) >= 0.0:
                sigma = float(raw[skey])
                break
        return val, sigma
    return None, 0.0


def _normalize_depends_on(raw: Any, node_id: str) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list) or not all(isinstance(x, str) and x.strip() for x in raw):
        raise ValueError(f"Node {node_id!r}: 'depends_on' must be a list of non-empty node IDs")
    seen: list[str] = []
    for dep in raw:
        cleaned = dep.strip()
        if cleaned == node_id:
            raise ValueError(f"Cycle detected in GSR rubric graph: self-dependency on {node_id!r}")
        if cleaned not in seen:
            seen.append(cleaned)
    return seen


def _normalize_predicate_params(raw_node: Mapping[str, Any], node_id: str, op: str) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if op in {"<=", "<", ">=", ">"}:
        thr = raw_node.get("threshold", raw_node.get("value", _MISSING))
        if thr is _MISSING or not _is_finite_number(thr):
            raise ValueError(
                f"Node {node_id!r}: numeric op {op!r} requires a finite numeric 'threshold'"
            )
        params["threshold"] = float(thr)
    elif op in {"==", "!="}:
        thr = raw_node.get("threshold", raw_node.get("value", _MISSING))
        if thr is _MISSING:
            raise ValueError(f"Node {node_id!r}: op {op!r} requires 'threshold' or 'value'")
        params["threshold"] = thr
    elif op == "between":
        low = raw_node.get("min", raw_node.get("low", _MISSING))
        high = raw_node.get("max", raw_node.get("high", _MISSING))
        if (low is _MISSING or high is _MISSING) and isinstance(
            raw_node.get("threshold"), (list, tuple)
        ):
            bounds = raw_node["threshold"]
            if len(bounds) == 2:
                low, high = bounds[0], bounds[1]
        if not (_is_finite_number(low) and _is_finite_number(high)):
            raise ValueError(
                f"Node {node_id!r}: op 'between' requires finite numeric 'min' and 'max'"
            )
        low_f, high_f = float(low), float(high)
        if low_f > high_f:
            raise ValueError(
                f"Node {node_id!r}: op 'between' requires min ({low_f}) <= max ({high_f})"
            )
        params["min"] = low_f
        params["max"] = high_f
    elif op in {"in", "not_in"}:
        raw_vals = raw_node.get("values", raw_node.get("threshold", raw_node.get("value", _MISSING)))
        if not isinstance(raw_vals, (list, tuple, set)):
            raise ValueError(f"Node {node_id!r}: op {op!r} requires a list in 'values'")
        params["values"] = list(raw_vals)
    # exists / non_empty require no extra threshold params
    return params


def _normalize_veto_node(raw_node: Mapping[str, Any], node_id: str, deps: list[str]) -> dict[str, Any]:
    metric = raw_node.get("metric")
    if not isinstance(metric, str) or not metric.strip():
        raise ValueError(f"VETO_GATE node {node_id!r}: requires non-empty string 'metric'")
    op = _canonical_op(raw_node.get("op"), node_id)
    params = _normalize_predicate_params(raw_node, node_id, op)

    scale = raw_node.get("scale", 1.0)
    if not _is_finite_number(scale) or float(scale) <= 0.0:
        raise ValueError(f"VETO_GATE node {node_id!r}: 'scale' must be a finite number > 0")

    remediation = raw_node.get("remediation")
    if remediation is not None and not isinstance(remediation, str):
        raise ValueError(f"VETO_GATE node {node_id!r}: 'remediation' must be a string")

    out: dict[str, Any] = {
        "id": node_id,
        "kind": "VETO_GATE",
        "metric": metric.strip(),
        "op": op,
        "scale": float(scale),
        "depends_on": deps,
        **params,
    }
    if remediation is not None and remediation.strip():
        out["remediation"] = remediation.strip()
    return out


def _normalize_pareto_node(raw_node: Mapping[str, Any], node_id: str, deps: list[str]) -> dict[str, Any]:
    raw_mode = raw_node.get("reducer", raw_node.get("mode", "weighted_sum"))
    if not isinstance(raw_mode, str) or raw_mode.strip() not in REDUCE_MODES:
        raise ValueError(
            f"PARETO_REDUCE node {node_id!r}: unsupported reducer {raw_mode!r}; "
            f"expected one of {sorted(REDUCE_MODES)}"
        )
    reducer = raw_mode.strip()

    lcb_z = raw_node.get("lcb_z", raw_node.get("z", 1.96))
    if not _is_finite_number(lcb_z) or float(lcb_z) < 0.0:
        raise ValueError(f"PARETO_REDUCE node {node_id!r}: 'lcb_z' must be a finite number >= 0")

    missing_penalty = raw_node.get("missing_penalty", -1.0)
    if not _is_finite_number(missing_penalty):
        raise ValueError(f"PARETO_REDUCE node {node_id!r}: 'missing_penalty' must be finite")

    raw_inputs = raw_node.get(
        "inputs",
        raw_node.get("terms", raw_node.get("metrics", raw_node.get("children"))),
    )
    if raw_inputs is None and deps:
        raw_inputs = [{"node_id": dep, "weight": 1.0} for dep in deps]
    if not isinstance(raw_inputs, list) or not raw_inputs:
        raise ValueError(
            f"PARETO_REDUCE node {node_id!r}: requires non-empty 'inputs' (or 'depends_on')"
        )

    normalized_inputs: list[dict[str, Any]] = []
    extra_deps: list[str] = list(deps)
    for idx, item in enumerate(raw_inputs):
        if isinstance(item, str) and item.strip():
            item_map: Mapping[str, Any] = {"node_id": item.strip()}
        elif isinstance(item, Mapping):
            item_map = item
        else:
            raise ValueError(
                f"PARETO_REDUCE node {node_id!r}: input[{idx}] must be a dict or node_id string"
            )

        ref_node = item_map.get("node_id")
        ref_metric = item_map.get("metric")
        if ref_node is not None:
            if not isinstance(ref_node, str) or not ref_node.strip():
                raise ValueError(
                    f"PARETO_REDUCE node {node_id!r}: input[{idx}].node_id must be a non-empty string"
                )
            ref_node_clean = ref_node.strip()
            if ref_node_clean == node_id:
                raise ValueError(
                    f"Cycle detected in GSR rubric graph: self-reference on {node_id!r}"
                )
            if ref_node_clean not in extra_deps:
                extra_deps.append(ref_node_clean)
        elif not isinstance(ref_metric, str) or not ref_metric.strip():
            raise ValueError(
                f"PARETO_REDUCE node {node_id!r}: input[{idx}] must specify 'metric' or 'node_id'"
            )

        weight = item_map.get("weight", 1.0)
        if not _is_finite_number(weight) or float(weight) <= 0.0:
            raise ValueError(
                f"PARETO_REDUCE node {node_id!r}: input[{idx}].weight must be a finite number > 0"
            )

        scale = item_map.get("scale", 1.0)
        if not _is_finite_number(scale) or float(scale) <= 0.0:
            raise ValueError(
                f"PARETO_REDUCE node {node_id!r}: input[{idx}].scale must be a finite number > 0"
            )

        direction = _canonical_direction(item_map.get("direction", "higher_is_better"), node_id)
        target = item_map.get("target", item_map.get("threshold", 0.0))
        if not _is_finite_number(target):
            raise ValueError(
                f"PARETO_REDUCE node {node_id!r}: input[{idx}].target must be a finite number"
            )

        term_z = item_map.get("z", float(lcb_z))
        if not _is_finite_number(term_z) or float(term_z) < 0.0:
            raise ValueError(
                f"PARETO_REDUCE node {node_id!r}: input[{idx}].z must be a finite number >= 0"
            )

        norm_term: dict[str, Any] = {
            "weight": float(weight),
            "scale": float(scale),
            "direction": direction,
            "target": float(target),
            "z": float(term_z),
        }
        if ref_node is not None:
            norm_term["node_id"] = ref_node.strip()
        if isinstance(ref_metric, str) and ref_metric.strip():
            norm_term["metric"] = ref_metric.strip()
        unc_metric = item_map.get("uncertainty_metric")
        if unc_metric is not None:
            if not isinstance(unc_metric, str) or not unc_metric.strip():
                raise ValueError(
                    f"PARETO_REDUCE node {node_id!r}: input[{idx}].uncertainty_metric must be a non-empty string"
                )
            norm_term["uncertainty_metric"] = unc_metric.strip()
        if isinstance(item_map.get("remediation"), str) and item_map["remediation"].strip():
            norm_term["remediation"] = item_map["remediation"].strip()
        normalized_inputs.append(norm_term)

    remediation = raw_node.get("remediation")
    if remediation is not None and not isinstance(remediation, str):
        raise ValueError(f"PARETO_REDUCE node {node_id!r}: 'remediation' must be a string")

    out: dict[str, Any] = {
        "id": node_id,
        "kind": "PARETO_REDUCE",
        "reducer": reducer,
        "lcb_z": float(lcb_z),
        "missing_penalty": float(missing_penalty),
        "normalize_weights": bool(raw_node.get("normalize_weights", True)),
        "inputs": normalized_inputs,
        "depends_on": extra_deps,
    }
    if remediation is not None and remediation.strip():
        out["remediation"] = remediation.strip()
    return out


def _normalize_preference_node(
    raw_node: Mapping[str, Any], node_id: str, deps: list[str]
) -> dict[str, Any]:
    metric = raw_node.get("metric")
    if not isinstance(metric, str) or not metric.strip():
        raise ValueError(f"PREFERENCE node {node_id!r}: requires non-empty string 'metric'")

    weight = raw_node.get("weight", 0.1)
    if not _is_finite_number(weight) or float(weight) < 0.0:
        raise ValueError(f"PREFERENCE node {node_id!r}: 'weight' must be a finite number >= 0")

    scale = raw_node.get("scale", 1.0)
    if not _is_finite_number(scale) or float(scale) <= 0.0:
        raise ValueError(f"PREFERENCE node {node_id!r}: 'scale' must be a finite number > 0")

    out: dict[str, Any] = {
        "id": node_id,
        "kind": "PREFERENCE",
        "metric": metric.strip(),
        "weight": float(weight),
        "scale": float(scale),
        "depends_on": deps,
    }

    if "op" in raw_node and raw_node["op"] is not None:
        op = _canonical_op(raw_node["op"], node_id)
        out["op"] = op
        out.update(_normalize_predicate_params(raw_node, node_id, op))
    else:
        direction = _canonical_direction(raw_node.get("direction", "higher_is_better"), node_id)
        target = raw_node.get("target", raw_node.get("threshold", 0.0))
        if not _is_finite_number(target):
            raise ValueError(f"PREFERENCE node {node_id!r}: 'target' must be a finite number")
        out["direction"] = direction
        out["target"] = float(target)

    remediation = raw_node.get("remediation")
    if remediation is not None:
        if not isinstance(remediation, str):
            raise ValueError(f"PREFERENCE node {node_id!r}: 'remediation' must be a string")
        if remediation.strip():
            out["remediation"] = remediation.strip()
    return out


def _find_cycle_path(node_ids: Sequence[str], edges: Mapping[str, Sequence[str]]) -> list[str]:
    """Return an explicit directed cycle path [a, b, ..., a] for error reporting."""
    # edges maps node -> list of dependencies (edges in dependency direction)
    color: dict[str, int] = {nid: 0 for nid in node_ids}
    stack: list[str] = []
    pos: dict[str, int] = {}

    def dfs(u: str) -> list[str] | None:
        color[u] = 1
        pos[u] = len(stack)
        stack.append(u)
        for v in edges.get(u, ()):
            if color[v] == 1:
                cycle = stack[pos[v] :] + [v]
                return list(reversed(cycle))
            if color[v] == 0:
                found = dfs(v)
                if found is not None:
                    return found
        stack.pop()
        del pos[u]
        color[u] = 2
        return None

    for nid in node_ids:
        if color[nid] == 0:
            found = dfs(nid)
            if found is not None:
                return found
    return []


def _ancestors_of(target_ids: Sequence[str], dep_map: Mapping[str, Sequence[str]]) -> set[str]:
    visited: set[str] = set()
    stack = list(target_ids)
    while stack:
        cur = stack.pop()
        for dep in dep_map.get(cur, ()):
            if dep not in visited:
                visited.add(dep)
                stack.append(dep)
    return visited


def compile_gsr_graph(spec: dict[str, Any]) -> dict[str, Any]:
    """Validate and compile a Graph-Structured Rubric (GSR) DAG prior to seeing any candidate.

    Validates schema, node declarations, edge references, acyclicity, and the invariant
    that no `VETO_GATE` depends on a `PREFERENCE` node. Returns a deterministic compiled
    graph dictionary tagged with `graph_sha256`.
    """
    if not isinstance(spec, Mapping):
        raise ValueError("GSR spec must be a JSON object/dict")

    schema = spec.get("schema", GSR_GRAPH_SCHEMA)
    if schema != GSR_GRAPH_SCHEMA:
        raise ValueError(f"Unsupported GSR schema {schema!r}; expected {GSR_GRAPH_SCHEMA!r}")

    rubric_id = str(spec.get("rubric_id") or "default").strip() or "default"
    description = str(spec.get("description") or "").strip()

    raw_nodes = spec.get("nodes")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise ValueError("GSR spec must define a non-empty 'nodes' list")

    normalized_nodes: list[dict[str, Any]] = []
    node_by_id: dict[str, dict[str, Any]] = {}
    orig_index: dict[str, int] = {}

    for idx, raw_node in enumerate(raw_nodes):
        if not isinstance(raw_node, Mapping):
            raise ValueError(f"GSR node at index {idx} must be a dict")
        raw_id = raw_node.get("id", raw_node.get("node_id"))
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError(f"GSR node at index {idx} requires a non-empty string 'id'")
        node_id = raw_id.strip()
        if node_id in node_by_id:
            raise ValueError(f"Duplicate GSR node id: {node_id!r}")

        kind = raw_node.get("kind")
        if not isinstance(kind, str) or kind not in NODE_KINDS:
            raise ValueError(
                f"Node {node_id!r}: invalid kind {kind!r}; expected one of {sorted(NODE_KINDS)}"
            )

        deps = _normalize_depends_on(raw_node.get("depends_on"), node_id)
        if kind == "VETO_GATE":
            node = _normalize_veto_node(raw_node, node_id, deps)
        elif kind == "PARETO_REDUCE":
            node = _normalize_pareto_node(raw_node, node_id, deps)
        else:
            node = _normalize_preference_node(raw_node, node_id, deps)

        normalized_nodes.append(node)
        node_by_id[node_id] = node
        orig_index[node_id] = idx

    # Verify all referenced dependencies exist.
    dep_map: dict[str, list[str]] = {}
    children_map: dict[str, list[str]] = {nid: [] for nid in node_by_id}
    in_degree: dict[str, int] = {nid: 0 for nid in node_by_id}

    for node in normalized_nodes:
        nid = node["id"]
        deps = node["depends_on"]
        for dep in deps:
            if dep not in node_by_id:
                raise ValueError(f"Node {nid!r}: references unknown dependency node {dep!r}")
            children_map[dep].append(nid)
            in_degree[nid] += 1
        dep_map[nid] = list(deps)

    output_node = spec.get("output_node")
    if output_node is not None:
        if not isinstance(output_node, str) or output_node.strip() not in node_by_id:
            raise ValueError(f"Unknown output_node {output_node!r}")
        output_node = output_node.strip()

    # Deterministic priority-queued Kahn's topological sort: VETO_GATE -> PARETO_REDUCE -> PREFERENCE.
    heap: list[tuple[int, int, str]] = []
    for nid, deg in in_degree.items():
        if deg == 0:
            heapq.heappush(heap, (_KIND_PRIORITY[node_by_id[nid]["kind"]], orig_index[nid], nid))

    topo_order: list[str] = []
    while heap:
        _, _, nid = heapq.heappop(heap)
        topo_order.append(nid)
        for child in children_map[nid]:
            in_degree[child] -= 1
            if in_degree[child] == 0:
                heapq.heappush(
                    heap,
                    (_KIND_PRIORITY[node_by_id[child]["kind"]], orig_index[child], child),
                )

    if len(topo_order) != len(normalized_nodes):
        cycle = _find_cycle_path(list(node_by_id.keys()), dep_map)
        cycle_str = " -> ".join(cycle) if cycle else "unknown cycle"
        raise ValueError(f"Cycle detected in GSR rubric graph: {cycle_str}")

    # Enforce strict GSR invariant: no VETO_GATE may depend on a PREFERENCE node.
    veto_ids = [n["id"] for n in normalized_nodes if n["kind"] == "VETO_GATE"]
    veto_ancestors = _ancestors_of(veto_ids, dep_map)
    illegal_prefs = sorted(
        anc for anc in veto_ancestors if node_by_id[anc]["kind"] == "PREFERENCE"
    )
    if illegal_prefs:
        raise ValueError(
            "VETO_GATE nodes cannot depend on PREFERENCE nodes: " + ", ".join(illegal_prefs)
        )

    canonical_body: dict[str, Any] = {
        "schema": GSR_GRAPH_SCHEMA,
        "rubric_id": rubric_id,
        "description": description,
        "nodes": [node_by_id[nid] for nid in topo_order],
        "topological_order": topo_order,
        "output_node": output_node,
    }
    graph_sha256 = sha256_bytes(canonical_json_bytes(canonical_body))

    return {
        **canonical_body,
        "compiled": True,
        "graph_sha256": graph_sha256,
    }


def _expected_string(node: Mapping[str, Any]) -> str:
    op = node["op"]
    if op in {"<=", "<", ">=", ">", "==", "!="}:
        return f"{op} {node['threshold']!r}"
    if op == "between":
        return f"between [{node['min']}, {node['max']}]"
    if op in {"in", "not_in"}:
        return f"{op} {node['values']!r}"
    return str(op)


def _default_veto_remediation(
    metric: str,
    op: str,
    observed: Any,
    expected: str,
    margin: float | None,
) -> str:
    if observed is None:
        return f"Measure or provide non-missing evidence for '{metric}' to satisfy {expected}."
    if margin is not None and op in {"<=", "<"}:
        return f"Reduce '{metric}' by at least {abs(margin):.4g} to satisfy {expected}."
    if margin is not None and op in {">=", ">"}:
        return f"Increase '{metric}' by at least {abs(margin):.4g} to satisfy {expected}."
    return f"Adjust '{metric}' (observed={observed!r}) to satisfy {expected}."


def _eval_predicate(node: Mapping[str, Any], raw_val: Any) -> tuple[bool, float | None, Any]:
    """Evaluate a predicate node returning (passed, signed_margin, observed_value)."""
    op = node["op"]
    scale = float(node.get("scale", 1.0))

    if op == "exists":
        passed = raw_val is not _MISSING and raw_val is not None
        return passed, (1.0 if passed else -1.0), (None if raw_val is _MISSING else raw_val)

    if op == "non_empty":
        if raw_val is _MISSING or raw_val is None:
            return False, -1.0, None
        if isinstance(raw_val, str):
            passed = bool(raw_val.strip())
        elif isinstance(raw_val, (list, dict, tuple, set)):
            passed = len(raw_val) > 0
        else:
            passed = True
        return passed, (1.0 if passed else -1.0), raw_val

    if raw_val is _MISSING:
        return False, None, None

    if op in {"<=", "<", ">=", ">"}:
        obs_num, _ = _extract_numeric_and_sigma(raw_val)
        if obs_num is None:
            return False, None, raw_val
        thr = float(node["threshold"])
        if op == "<=":
            passed = obs_num <= thr
            margin = (thr - obs_num) / scale
        elif op == "<":
            passed = obs_num < thr
            margin = (thr - obs_num) / scale
        elif op == ">=":
            passed = obs_num >= thr
            margin = (obs_num - thr) / scale
        else:
            passed = obs_num > thr
            margin = (obs_num - thr) / scale
        return passed, round(margin, 6), obs_num

    if op == "between":
        obs_num, _ = _extract_numeric_and_sigma(raw_val)
        if obs_num is None:
            return False, None, raw_val
        low = float(node["min"])
        high = float(node["max"])
        passed = low <= obs_num <= high
        margin = min(obs_num - low, high - obs_num) / scale
        return passed, round(margin, 6), obs_num

    if op == "==":
        target = node["threshold"]
        if _is_finite_number(raw_val) and _is_finite_number(target):
            passed = float(raw_val) == float(target)
        else:
            passed = raw_val == target
        return passed, (1.0 if passed else -1.0), raw_val

    if op == "!=":
        target = node["threshold"]
        if _is_finite_number(raw_val) and _is_finite_number(target):
            passed = float(raw_val) != float(target)
        else:
            passed = raw_val != target
        return passed, (1.0 if passed else -1.0), raw_val

    if op == "in":
        passed = raw_val in node["values"]
        return passed, (1.0 if passed else -1.0), raw_val

    if op == "not_in":
        passed = raw_val not in node["values"]
        return passed, (1.0 if passed else -1.0), raw_val

    raise ValueError(f"Unsupported predicate op: {op!r}")


def _verify_or_compile(graph: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(graph, Mapping):
        raise ValueError("graph must be a dict")
    if graph.get("compiled") and "graph_sha256" in graph:
        canonical_body = {
            "schema": graph.get("schema"),
            "rubric_id": graph.get("rubric_id"),
            "description": graph.get("description"),
            "nodes": graph.get("nodes"),
            "topological_order": graph.get("topological_order"),
            "output_node": graph.get("output_node"),
        }
        expected_sha = sha256_bytes(canonical_json_bytes(canonical_body))
        if expected_sha != graph["graph_sha256"]:
            raise ValueError(
                f"Compiled GSR graph integrity check failed: "
                f"expected graph_sha256={graph['graph_sha256']!r}, computed {expected_sha!r}"
            )
        return dict(graph)
    return compile_gsr_graph(dict(graph))


def _evaluate_pareto_node(
    node: Mapping[str, Any],
    evidence: Mapping[str, Any],
    node_results: Mapping[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    node_id = node["id"]
    reducer = node["reducer"]
    missing_penalty = float(node.get("missing_penalty", -1.0))
    normalize_weights = bool(node.get("normalize_weights", True))

    term_records: list[dict[str, Any]] = []
    for term in node["inputs"]:
        weight = float(term["weight"])
        scale = float(term["scale"])
        direction = term["direction"]
        target = float(term["target"])
        z = float(term["z"])

        sigma = 0.0
        missing = False
        observed: Any = None
        expected_str = ""
        metric_label = ""

        if "node_id" in term:
            ref_id = term["node_id"]
            metric_label = term.get("metric") or f"node:{ref_id}"
            upstream = node_results.get(ref_id)
            if upstream is None or not upstream.get("evaluated"):
                missing = True
                raw_margin = missing_penalty
                expected_str = f"upstream {ref_id} evaluated"
            else:
                up_margin = upstream.get("margin")
                if up_margin is None:
                    up_margin = upstream.get("score")
                if _is_finite_number(up_margin):
                    observed = float(up_margin)
                    raw_margin = (
                        (observed - target) / scale
                        if direction == "higher_is_better"
                        else (target - observed) / scale
                    )
                    expected_str = (
                        f">= {target}" if direction == "higher_is_better" else f"<= {target}"
                    )
                else:
                    missing = True
                    raw_margin = missing_penalty
                    expected_str = f"numeric margin from {ref_id}"
        else:
            metric_label = term["metric"]
            raw_val = _resolve_metric(evidence, metric_label)
            obs_num, inline_sigma = _extract_numeric_and_sigma(raw_val)
            expected_str = f">= {target}" if direction == "higher_is_better" else f"<= {target}"
            if obs_num is None:
                missing = True
                observed = None if raw_val is _MISSING else raw_val
                raw_margin = missing_penalty
            else:
                observed = obs_num
                sigma = inline_sigma / scale
                raw_margin = (
                    (obs_num - target) / scale
                    if direction == "higher_is_better"
                    else (target - obs_num) / scale
                )

        if "uncertainty_metric" in term:
            raw_unc = _resolve_metric(evidence, term["uncertainty_metric"])
            unc_num, _ = _extract_numeric_and_sigma(raw_unc)
            if unc_num is not None and unc_num >= 0.0:
                sigma = unc_num / scale

        effective_margin = raw_margin - (z * sigma) if reducer == "lcb_worst_margin" else raw_margin
        term_records.append(
            {
                "metric": metric_label,
                "observed": observed,
                "expected": expected_str,
                "weight": weight,
                "raw_margin": round(raw_margin, 6),
                "sigma": round(sigma, 6),
                "effective_margin": round(effective_margin, 6),
                "missing": missing,
                "remediation": term.get("remediation"),
            }
        )

    if reducer == "weighted_sum":
        total_w = sum(t["weight"] for t in term_records)
        weighted_total = sum(t["weight"] * t["effective_margin"] for t in term_records)
        score = (weighted_total / total_w) if (normalize_weights and total_w > 0.0) else weighted_total
    elif reducer == "min_margin":
        score = min(t["effective_margin"] for t in term_records)
    else:  # lcb_worst_margin
        score = min(t["effective_margin"] for t in term_records)

    bottleneck = min(term_records, key=lambda t: t["effective_margin"])
    remediation = (
        bottleneck.get("remediation")
        or node.get("remediation")
        or (
            f"Tightest Pareto bottleneck in '{node_id}' is '{bottleneck['metric']}' "
            f"(observed={bottleneck['observed']!r}, margin={bottleneck['effective_margin']:.4f}); "
            f"improve '{bottleneck['metric']}' toward {bottleneck['expected']}."
        )
    )
    bottleneck_ce: dict[str, Any] = {
        "node_id": node_id,
        "kind": "PARETO_REDUCE",
        "metric": bottleneck["metric"],
        "observed": bottleneck["observed"],
        "expected": bottleneck["expected"],
        "margin": bottleneck["effective_margin"],
        "remediation": remediation,
    }

    result = {
        "node_id": node_id,
        "kind": "PARETO_REDUCE",
        "reducer": reducer,
        "status": "evaluated",
        "evaluated": True,
        "passed": True,
        "score": round(score, 6),
        "margin": round(score, 6),
        "terms": term_records,
        "bottleneck": bottleneck_ce,
    }
    return result, bottleneck_ce


def _evaluate_preference_node(
    node: Mapping[str, Any], evidence: Mapping[str, Any]
) -> dict[str, Any]:
    node_id = node["id"]
    metric = node["metric"]
    weight = float(node.get("weight", 0.1))
    scale = float(node.get("scale", 1.0))
    raw_val = _resolve_metric(evidence, metric)

    if "op" in node:
        passed, margin, observed = _eval_predicate(node, raw_val)
        bonus = weight if passed else 0.0
        return {
            "node_id": node_id,
            "kind": "PREFERENCE",
            "metric": metric,
            "status": "evaluated",
            "evaluated": True,
            "passed": passed,
            "observed": observed,
            "expected": _expected_string(node),
            "margin": margin,
            "score": round(bonus, 6),
            "weight": weight,
        }

    direction = node["direction"]
    target = float(node["target"])
    obs_num, _ = _extract_numeric_and_sigma(raw_val)
    if obs_num is None:
        return {
            "node_id": node_id,
            "kind": "PREFERENCE",
            "metric": metric,
            "status": "evaluated",
            "evaluated": True,
            "passed": False,
            "observed": None if raw_val is _MISSING else raw_val,
            "expected": f">= {target}" if direction == "higher_is_better" else f"<= {target}",
            "margin": None,
            "score": 0.0,
            "weight": weight,
        }

    margin = (
        (obs_num - target) / scale
        if direction == "higher_is_better"
        else (target - obs_num) / scale
    )
    bonus = weight * math.tanh(margin)
    return {
        "node_id": node_id,
        "kind": "PREFERENCE",
        "metric": metric,
        "status": "evaluated",
        "evaluated": True,
        "passed": margin >= 0.0,
        "observed": obs_num,
        "expected": f">= {target}" if direction == "higher_is_better" else f"<= {target}",
        "margin": round(margin, 6),
        "score": round(bonus, 6),
        "weight": weight,
    }


def evaluate_gsr_graph(graph: dict[str, Any], evidence: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a compiled (or raw) GSR DAG against verified evidence in topological order.

    Short-circuits immediately to `REJECT` (`passed=False`, `score=0.0`) on any
    `VETO_GATE` failure, preventing evaluation of `PREFERENCE` nodes and downstream
    `PARETO_REDUCE` nodes, while emitting structured ARBITER counterexamples.
    """
    compiled = _verify_or_compile(graph)
    if not isinstance(evidence, Mapping):
        raise ValueError("evidence must be a mapping/dict")

    node_by_id = {n["id"]: n for n in compiled["nodes"]}
    topo_order: list[str] = list(compiled["topological_order"])

    dep_map = {nid: list(node_by_id[nid].get("depends_on", [])) for nid in topo_order}
    veto_ids = [nid for nid in topo_order if node_by_id[nid]["kind"] == "VETO_GATE"]
    veto_ancestors = _ancestors_of(veto_ids, dep_map)

    node_results: dict[str, dict[str, Any]] = {}
    veto_failures: list[dict[str, Any]] = []
    veto_counterexamples: list[dict[str, Any]] = []
    pareto_counterexamples: list[dict[str, Any]] = []

    veto_failed_any = False

    for nid in topo_order:
        node = node_by_id[nid]
        kind = node["kind"]
        deps = dep_map[nid]

        # Check if any direct dependency failed or was skipped.
        dep_blocked = any(
            (not node_results[d].get("evaluated", False))
            or (node_results[d]["kind"] == "VETO_GATE" and not node_results[d]["passed"])
            for d in deps
        )

        if kind == "PREFERENCE":
            if veto_failed_any or dep_blocked:
                node_results[nid] = {
                    "node_id": nid,
                    "kind": kind,
                    "status": "skipped",
                    "evaluated": False,
                    "passed": False,
                    "score": 0.0,
                    "reason": "short_circuited_by_veto_failure",
                }
                continue
            node_results[nid] = _evaluate_preference_node(node, evidence)
            continue

        if kind == "PARETO_REDUCE":
            # Once any veto gate fails, short-circuit all PARETO_REDUCE nodes.
            if veto_failed_any or dep_blocked:
                node_results[nid] = {
                    "node_id": nid,
                    "kind": kind,
                    "status": "skipped",
                    "evaluated": False,
                    "passed": False,
                    "score": 0.0,
                    "reason": "short_circuited_by_veto_failure",
                }
                continue
            # Only evaluate PARETO_REDUCE now if either all vetoes already passed or
            # this PARETO_REDUCE is an ancestor of a downstream VETO_GATE.
            res, bottleneck_ce = _evaluate_pareto_node(node, evidence, node_results)
            node_results[nid] = res
            pareto_counterexamples.append(bottleneck_ce)
            continue

        # kind == "VETO_GATE"
        if dep_blocked:
            veto_failed_any = True
            node_results[nid] = {
                "node_id": nid,
                "kind": kind,
                "status": "skipped",
                "evaluated": False,
                "passed": False,
                "score": 0.0,
                "reason": "upstream_dependency_failed",
            }
            continue

        metric = node["metric"]
        raw_val = _resolve_metric(evidence, metric)
        passed, margin, observed = _eval_predicate(node, raw_val)
        expected = _expected_string(node)
        result_entry: dict[str, Any] = {
            "node_id": nid,
            "kind": "VETO_GATE",
            "metric": metric,
            "op": node["op"],
            "status": "passed" if passed else "failed",
            "evaluated": True,
            "passed": passed,
            "observed": observed,
            "expected": expected,
            "margin": margin,
            "score": 1.0 if passed else 0.0,
        }
        if not passed:
            veto_failed_any = True
            remediation = node.get("remediation") or _default_veto_remediation(
                metric, node["op"], observed, expected, margin
            )
            counterexample: dict[str, Any] = {
                "node_id": nid,
                "kind": "VETO_GATE",
                "metric": metric,
                "observed": observed,
                "expected": expected,
                "margin": margin,
                "remediation": remediation,
            }
            result_entry["counterexample"] = counterexample
            veto_failures.append(counterexample)
            veto_counterexamples.append(counterexample)
        node_results[nid] = result_entry

    # Note: veto_ancestors is used for clarity; verify invariant that no PREFERENCE evaluated on veto failure.
    _ = veto_ancestors

    if veto_failed_any:
        return {
            "schema": GSR_VERDICT_SCHEMA,
            "rubric_id": compiled["rubric_id"],
            "graph_sha256": compiled["graph_sha256"],
            "passed": False,
            "verdict": "REJECT",
            "score": 0.0,
            "veto_failures": veto_failures,
            "counterexamples": veto_counterexamples,
            "node_results": node_results,
        }

    # Compute overall continuous score from output_node / sink PARETO_REDUCE nodes + PREFERENCE tie-breakers.
    referenced_as_dep: set[str] = set()
    for deps in dep_map.values():
        referenced_as_dep.update(deps)

    output_node = compiled.get("output_node")
    pref_bonus = sum(
        float(node_results[nid]["score"])
        for nid in topo_order
        if node_by_id[nid]["kind"] == "PREFERENCE" and node_results[nid].get("evaluated")
    )

    if output_node is not None and output_node in node_results:
        base_score = float(node_results[output_node]["score"])
        total_score = (
            base_score
            if node_by_id[output_node]["kind"] == "PREFERENCE"
            else base_score + pref_bonus
        )
    else:
        pareto_nodes = [
            nid
            for nid in topo_order
            if node_by_id[nid]["kind"] == "PARETO_REDUCE" and node_results[nid].get("evaluated")
        ]
        sink_pareto = [
            nid
            for nid in pareto_nodes
            if not any(
                node_by_id[child]["kind"] == "PARETO_REDUCE"
                for child in topo_order
                if nid in dep_map[child]
            )
        ]
        chosen_pareto = sink_pareto or pareto_nodes
        if chosen_pareto:
            base_score = sum(float(node_results[nid]["score"]) for nid in chosen_pareto) / len(
                chosen_pareto
            )
        else:
            base_score = 1.0
        total_score = base_score + pref_bonus

    return {
        "schema": GSR_VERDICT_SCHEMA,
        "rubric_id": compiled["rubric_id"],
        "graph_sha256": compiled["graph_sha256"],
        "passed": True,
        "verdict": "ADMIT",
        "score": round(total_score, 6),
        "veto_failures": [],
        "counterexamples": pareto_counterexamples,
        "node_results": node_results,
    }


def _coerce_pass_bool(raw: Any, field_name: str, index: int) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        norm = raw.strip().upper()
        if norm in {"ADMIT", "PASS", "PASSED", "TRUE", "1", "ACCEPT", "ALLOW"}:
            return True
        if norm in {"REJECT", "FAIL", "FAILED", "FALSE", "0", "DENY", "BLOCK"}:
            return False
    raise ValueError(
        f"Prediction[{index}].{field_name}: cannot coerce {raw!r} to boolean pass/reject"
    )


def compute_asymmetric_verifier_metrics(
    predictions: Sequence[dict[str, Any]],
    *,
    max_false_pass_rate: float = 0.05,
    fp_cost_weight: float = 10.0,
) -> dict[str, Any]:
    """Compute RubricForge / Gandalf asymmetric verifier meta-evaluation metrics.

    Prioritizes False-Pass Rate (`false_pass_rate = FP / (FP + TN)`) against
    `max_false_pass_rate` (default `0.05`), returning `PASS` or `FAIL_FPR_EXCEEDED`.
    """
    if not isinstance(predictions, Sequence) or isinstance(predictions, (str, bytes)):
        raise ValueError("predictions must be a sequence of prediction dicts")
    if len(predictions) == 0:
        raise ValueError("predictions must be non-empty")
    if not _is_finite_number(max_false_pass_rate) or not (0.0 <= float(max_false_pass_rate) <= 1.0):
        raise ValueError("max_false_pass_rate must be a finite float in [0.0, 1.0]")

    tp = fp = tn = fn = 0
    false_pass_ids: list[str] = []
    false_reject_ids: list[str] = []

    for idx, row in enumerate(predictions):
        if not isinstance(row, Mapping):
            raise ValueError(f"Prediction at index {idx} must be a dict")

        pred_raw = _MISSING
        for pkey in ("predicted_pass", "pred_pass", "predicted", "pred", "verdict"):
            if pkey in row:
                pred_raw = row[pkey]
                break
        if pred_raw is _MISSING:
            raise ValueError(
                f"Prediction[{idx}] missing predicted outcome key "
                "(expected 'predicted_pass', 'pred_pass', 'predicted', or 'verdict')"
            )

        actual_raw = _MISSING
        for akey in (
            "actual_pass",
            "true_pass",
            "expected_pass",
            "ground_truth",
            "actual",
            "expected",
            "label",
        ):
            if akey in row:
                actual_raw = row[akey]
                break
        if actual_raw is _MISSING:
            raise ValueError(
                f"Prediction[{idx}] missing ground-truth key "
                "(expected 'actual_pass', 'true_pass', 'expected_pass', 'ground_truth', or 'label')"
            )

        pred = _coerce_pass_bool(pred_raw, "predicted", idx)
        actual = _coerce_pass_bool(actual_raw, "actual", idx)
        rec_id = str(row.get("id") or row.get("task_id") or row.get("candidate_id") or f"item_{idx}")

        if pred and actual:
            tp += 1
        elif pred and not actual:
            fp += 1
            false_pass_ids.append(rec_id)
        elif not pred and not actual:
            tn += 1
        else:
            fn += 1
            false_reject_ids.append(rec_id)

    total = tp + fp + tn + fn
    negatives = fp + tn
    positives = tp + fn

    false_pass_rate = (fp / negatives) if negatives > 0 else 0.0
    false_reject_rate = (fn / positives) if positives > 0 else 0.0
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (tp / positives) if positives > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / total
    asymmetric_cost = ((float(fp_cost_weight) * fp) + fn) / total

    warnings: list[str] = []
    if negatives == 0:
        warnings.append("no_negative_examples_to_measure_false_pass_rate")
    if positives == 0:
        warnings.append("no_positive_examples_to_measure_recall")

    passed = false_pass_rate <= float(max_false_pass_rate)
    verdict = "PASS" if passed else "FAIL_FPR_EXCEEDED"

    return {
        "schema": META_EVAL_SCHEMA,
        "verdict": verdict,
        "passed": passed,
        "max_false_pass_rate": float(max_false_pass_rate),
        "false_pass_rate": round(false_pass_rate, 6),
        "false_reject_rate": round(false_reject_rate, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "accuracy": round(accuracy, 6),
        "asymmetric_cost": round(asymmetric_cost, 6),
        "counts": {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "total": total,
        },
        "false_pass_ids": false_pass_ids,
        "false_reject_ids": false_reject_ids,
        "warnings": warnings,
    }


def _slug_node_token(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", raw.strip()).strip("_").lower()
    return cleaned or "metric"


def _unique_node_id(base: str, used: set[str]) -> str:
    if base not in used:
        used.add(base)
        return base
    idx = 2
    while f"{base}_{idx}" in used:
        idx += 1
    candidate = f"{base}_{idx}"
    used.add(candidate)
    return candidate


def _opt_rule_float(rule: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    for key in keys:
        if key not in rule:
            continue
        raw = rule[key]
        if _is_finite_number(raw):
            return float(raw)
    return None


def _normalize_scorecard_section(raw_section: Any, category: str) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    if raw_section is None:
        return rules
    if isinstance(raw_section, Mapping):
        for endpoint, spec in raw_section.items():
            if isinstance(spec, Mapping):
                item = dict(spec)
                item.setdefault("endpoint", str(endpoint))
            else:
                item = {"endpoint": str(endpoint), "threshold": spec}
            item["category"] = category
            rules.append(item)
    elif isinstance(raw_section, Sequence) and not isinstance(raw_section, (str, bytes)):
        for entry in raw_section:
            if not isinstance(entry, Mapping):
                raise ValueError(f"Scorecard {category!r} rule entry must be a mapping")
            item = dict(entry)
            endpoint = (
                item.get("endpoint")
                or item.get("property")
                or item.get("metric")
                or item.get("name")
            )
            if not isinstance(endpoint, str) or not endpoint.strip():
                raise ValueError(
                    f"Scorecard {category!r} rule requires non-empty 'endpoint'/'property'/'metric'"
                )
            item["endpoint"] = endpoint.strip()
            item["category"] = category
            rules.append(item)
    else:
        raise ValueError(
            f"Scorecard section {category!r} must be a list or mapping, got {type(raw_section).__name__}"
        )
    return rules


def compile_scorecard_rules_to_gsr(
    rules_spec: Mapping[str, Any],
    *,
    rubric_id: str = "scorecard_contract",
) -> dict[str, Any]:
    """Compile a structured scorecard rules dict (`hard`/`hold`/`optimize`) into a validated GSR DAG.

    Mapping semantics:
      - `hard` / `hold` -> `VETO_GATE` nodes
      - `optimize` -> `VETO_GATE` nodes + downstream `PARETO_REDUCE` (`lcb_worst_margin`)
    """
    if not isinstance(rules_spec, Mapping):
        raise ValueError("rules_spec must be a mapping/dict")

    hard_rules = _normalize_scorecard_section(rules_spec.get("hard"), "hard")
    hold_rules = _normalize_scorecard_section(rules_spec.get("hold"), "hold")
    opt_rules = _normalize_scorecard_section(rules_spec.get("optimize"), "optimize")

    if not hard_rules and not hold_rules and not opt_rules:
        raise ValueError(
            "rules_spec must define at least one rule in 'hard', 'hold', or 'optimize'"
        )

    used_ids: set[str] = set()
    nodes: list[dict[str, Any]] = []
    veto_ids: list[str] = []
    pareto_inputs: list[dict[str, Any]] = []

    for rule in hard_rules:
        metric = str(rule["endpoint"]).strip()
        nid = _unique_node_id(f"veto_hard_{_slug_node_token(metric)}", used_ids)
        low = _opt_rule_float(rule, ("min", "lower"))
        high = _opt_rule_float(rule, ("max", "upper"))
        thr = _opt_rule_float(rule, ("threshold", "target", "value"))
        tol = _opt_rule_float(rule, ("tolerance", "delta", "max_delta"))
        scale = _opt_rule_float(rule, ("scale",))
        raw_op = str(rule.get("op") or rule.get("operator") or "").strip().lower()

        node: dict[str, Any] = {"id": nid, "kind": "VETO_GATE", "metric": metric}
        if low is not None and high is not None:
            node.update(
                {
                    "op": "between",
                    "min": low,
                    "max": high,
                    "scale": scale if (scale and scale > 0.0) else max((high - low) / 2.0, 1.0),
                }
            )
        elif raw_op in ("in", "not_in"):
            raw_vals = rule.get("values", rule.get("threshold", rule.get("value")))
            if not isinstance(raw_vals, (list, tuple, set)):
                raise ValueError(f"Hard rule {metric!r} with op {raw_op!r} requires list 'values'")
            node.update({"op": raw_op, "values": list(raw_vals), "scale": scale or 1.0})
        elif raw_op in ("exists", "non_empty"):
            node.update({"op": raw_op, "scale": scale or 1.0})
        elif raw_op in ("==", "=", "eq", "!=", "ne"):
            canon_eq = "==" if raw_op in ("==", "=", "eq") else "!="
            if canon_eq == "==" and thr is not None and tol is not None and abs(tol) > 0.0:
                band = abs(tol)
                node.update(
                    {
                        "op": "between",
                        "min": thr - band,
                        "max": thr + band,
                        "scale": scale if (scale and scale > 0.0) else max(band, abs(thr), 1.0),
                    }
                )
            else:
                raw_target = rule.get("threshold", rule.get("value", rule.get("target", _MISSING)))
                if raw_target is _MISSING:
                    raise ValueError(f"Hard rule {metric!r} with op {canon_eq!r} requires 'threshold'")
                node.update({"op": canon_eq, "threshold": raw_target, "scale": scale or 1.0})
        elif low is not None:
            op = ">" if raw_op in (">", "gt") else ">="
            node.update(
                {
                    "op": op,
                    "threshold": low,
                    "scale": scale if (scale and scale > 0.0) else max(abs(low), 1.0),
                }
            )
        elif high is not None:
            op = "<" if raw_op in ("<", "lt") else "<="
            node.update(
                {
                    "op": op,
                    "threshold": high,
                    "scale": scale if (scale and scale > 0.0) else max(abs(high), 1.0),
                }
            )
        elif thr is not None:
            canon_op = _OP_ALIASES.get(raw_op, "<=") if raw_op else "<="
            if canon_op not in {"<=", "<", ">=", ">", "==", "!="}:
                canon_op = "<="
            node.update(
                {
                    "op": canon_op,
                    "threshold": thr,
                    "scale": scale if (scale and scale > 0.0) else max(abs(thr), 1.0),
                }
            )
        else:
            raise ValueError(f"Hard rule for {metric!r} requires bounds or numeric threshold")

        if isinstance(rule.get("remediation"), str) and rule["remediation"].strip():
            node["remediation"] = rule["remediation"].strip()
        nodes.append(node)
        veto_ids.append(nid)

    for rule in hold_rules:
        metric = str(rule["endpoint"]).strip()
        nid = _unique_node_id(f"veto_hold_{_slug_node_token(metric)}", used_ids)
        low = _opt_rule_float(rule, ("min", "lower"))
        high = _opt_rule_float(rule, ("max", "upper"))
        ref = _opt_rule_float(rule, ("baseline", "reference", "threshold", "target", "value"))
        tol = _opt_rule_float(rule, ("tolerance", "delta", "max_delta"))
        rel_tol = _opt_rule_float(rule, ("rel_tolerance",))
        scale = _opt_rule_float(rule, ("scale",))
        raw_op = str(rule.get("op") or rule.get("operator") or "").strip().lower()

        node = {"id": nid, "kind": "VETO_GATE", "metric": metric}
        if low is not None and high is not None:
            node.update(
                {
                    "op": "between",
                    "min": low,
                    "max": high,
                    "scale": scale if (scale and scale > 0.0) else max((high - low) / 2.0, 1.0),
                }
            )
        elif ref is None and low is not None:
            node.update(
                {
                    "op": ">=",
                    "threshold": low,
                    "scale": scale if (scale and scale > 0.0) else max(abs(low), 1.0),
                }
            )
        elif ref is None and high is not None:
            node.update(
                {
                    "op": "<=",
                    "threshold": high,
                    "scale": scale if (scale and scale > 0.0) else max(abs(high), 1.0),
                }
            )
        elif ref is not None:
            band = (
                abs(tol)
                if tol is not None
                else (abs(ref) * abs(rel_tol) if rel_tol is not None else 0.0)
            )
            eff_scale = scale if (scale and scale > 0.0) else max(band, abs(ref), 1.0)
            if raw_op in (">=", "ge", "gte", "min"):
                node.update({"op": ">=", "threshold": ref - band, "scale": eff_scale})
            elif raw_op in (">", "gt"):
                node.update({"op": ">", "threshold": ref - band, "scale": eff_scale})
            elif raw_op in ("<=", "le", "lte", "max"):
                node.update({"op": "<=", "threshold": ref + band, "scale": eff_scale})
            elif raw_op in ("<", "lt"):
                node.update({"op": "<", "threshold": ref + band, "scale": eff_scale})
            elif band > 0.0:
                node.update(
                    {
                        "op": "between",
                        "min": ref - band,
                        "max": ref + band,
                        "scale": scale if (scale and scale > 0.0) else max(band, 1.0),
                    }
                )
            else:
                node.update({"op": "==", "threshold": ref, "scale": eff_scale})
        else:
            raise ValueError(f"Hold rule for {metric!r} requires baseline, threshold, or bounds")

        if isinstance(rule.get("remediation"), str) and rule["remediation"].strip():
            node["remediation"] = rule["remediation"].strip()
        nodes.append(node)
        veto_ids.append(nid)

    for rule in opt_rules:
        metric = str(rule["endpoint"]).strip()
        nid = _unique_node_id(f"veto_opt_{_slug_node_token(metric)}", used_ids)
        low = _opt_rule_float(rule, ("min", "lower"))
        high = _opt_rule_float(rule, ("max", "upper"))
        thr = _opt_rule_float(rule, ("threshold", "target", "value"))
        baseline = _opt_rule_float(rule, ("baseline", "reference"))
        scale = _opt_rule_float(rule, ("scale",))
        weight = _opt_rule_float(rule, ("weight",))
        term_z = _opt_rule_float(rule, ("z", "lcb_z"))
        raw_op = str(rule.get("op") or rule.get("operator") or "").strip().lower()
        raw_dir = str(rule.get("direction") or rule.get("goal") or "").strip().lower()

        is_min = raw_dir in (
            "minimize",
            "min",
            "down",
            "lower",
            "decrease",
            "lower_is_better",
        ) or raw_op in ("<=", "<", "le", "lte", "lt")
        gsr_dir = "lower_is_better" if is_min else "higher_is_better"

        node = {"id": nid, "kind": "VETO_GATE", "metric": metric}
        if low is not None and high is not None:
            eff_scale = scale if (scale and scale > 0.0) else max((high - low) / 2.0, 1.0)
            node.update({"op": "between", "min": low, "max": high, "scale": eff_scale})
            target_val = high if is_min else low
        elif thr is not None:
            canon_op = _OP_ALIASES.get(raw_op) if raw_op in _OP_ALIASES else None
            veto_op = (
                canon_op
                if canon_op in ("<=", "<", ">=", ">")
                else ("<=" if is_min else ">=")
            )
            if scale and scale > 0.0:
                eff_scale = scale
            elif baseline is not None and abs(thr - baseline) > 1e-9:
                eff_scale = abs(thr - baseline)
            else:
                eff_scale = max(abs(thr), 1.0)
            node.update({"op": veto_op, "threshold": thr, "scale": eff_scale})
            target_val = thr
        elif high is not None or low is not None:
            if is_min and high is not None:
                bound = high
                veto_op = "<="
                gsr_dir = "lower_is_better"
            elif low is not None:
                bound = low
                veto_op = ">="
                gsr_dir = "higher_is_better"
            else:
                assert high is not None
                bound = high
                veto_op = "<="
                gsr_dir = "lower_is_better"
            eff_scale = scale if (scale and scale > 0.0) else max(abs(bound), 1.0)
            node.update({"op": veto_op, "threshold": bound, "scale": eff_scale})
            target_val = bound
        elif baseline is not None:
            canon_op = _OP_ALIASES.get(raw_op) if raw_op in _OP_ALIASES else None
            veto_op = (
                canon_op
                if canon_op in ("<=", "<", ">=", ">")
                else ("<" if is_min else ">")
            )
            eff_scale = scale if (scale and scale > 0.0) else max(abs(baseline), 1.0)
            node.update({"op": veto_op, "threshold": baseline, "scale": eff_scale})
            target_val = baseline
        else:
            eff_scale = scale if (scale and scale > 0.0) else 1.0
            node.update({"op": "exists", "scale": eff_scale})
            target_val = 0.0

        if isinstance(rule.get("remediation"), str) and rule["remediation"].strip():
            node["remediation"] = rule["remediation"].strip()
        nodes.append(node)
        veto_ids.append(nid)

        term: dict[str, Any] = {
            "metric": metric,
            "direction": gsr_dir,
            "target": target_val,
            "scale": eff_scale,
            "weight": weight if (weight and weight > 0.0) else 1.0,
        }
        if term_z is not None and term_z >= 0.0:
            term["z"] = term_z
        unc_metric = rule.get("uncertainty_metric")
        if isinstance(unc_metric, str) and unc_metric.strip():
            term["uncertainty_metric"] = unc_metric.strip()
        if isinstance(rule.get("remediation"), str) and rule["remediation"].strip():
            term["remediation"] = rule["remediation"].strip()
        pareto_inputs.append(term)

    output_node: str | None = None
    if pareto_inputs:
        pareto_id = _unique_node_id("pareto_optimize", used_ids)
        lcb_z_raw = rules_spec.get("lcb_z", 1.96)
        lcb_z = float(lcb_z_raw) if _is_finite_number(lcb_z_raw) and float(lcb_z_raw) >= 0.0 else 1.96
        nodes.append(
            {
                "id": pareto_id,
                "kind": "PARETO_REDUCE",
                "reducer": "lcb_worst_margin",
                "lcb_z": lcb_z,
                "depends_on": list(veto_ids),
                "inputs": pareto_inputs,
            }
        )
        output_node = pareto_id

    spec: dict[str, Any] = {
        "schema": GSR_GRAPH_SCHEMA,
        "rubric_id": str(rubric_id or "scorecard_contract").strip() or "scorecard_contract",
        "description": str(
            rules_spec.get("description")
            or "Compiled scorecard rules contract (hard/hold -> VETO_GATE, optimize -> VETO_GATE + PARETO_REDUCE lcb_worst_margin)"
        ),
        "nodes": nodes,
        "output_node": output_node,
    }
    return compile_gsr_graph(spec)
