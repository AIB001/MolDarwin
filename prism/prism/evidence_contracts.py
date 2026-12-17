"""Native evidence contracts and read-only report diagnostics."""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping

CONTRACT_CARDS = {
    "prism_mmpbsa": {
        "schema": "md-domain-contract-card/1",
        "pillar": "prism_mmpbsa",
        "diagnostic_only": True,
        "protocol_gate_metrics": ["quality_passed"],
        "required_finite_metrics": ["mmpbsa_kcal_mol"],
        "nodes": [
            {
                "id": "mmpbsa_quality_passed",
                "kind": "VETO_GATE",
                "metric": "quality_passed",
                "op": "==",
                "threshold": True,
            }
        ],
    },
    "prism_pmf": {
        "schema": "md-domain-contract-card/1",
        "pillar": "prism_pmf",
        "diagnostic_only": True,
        "protocol_gate_metrics": ["quality_passed", "pmf_bins", "pmf_windows", "pmf_min_overlap", "pmf_span_kcal_mol"],
        "required_finite_metrics": ["pmf_bins", "pmf_windows", "pmf_min_overlap", "pmf_span_kcal_mol"],
        "nodes": [
            {
                "id": "pmf_quality_passed",
                "kind": "VETO_GATE",
                "metric": "quality_passed",
                "op": "==",
                "threshold": True,
            },
            {"id": "pmf_bins", "kind": "VETO_GATE", "metric": "pmf_bins", "op": ">=", "threshold": 2},
            {"id": "pmf_windows", "kind": "VETO_GATE", "metric": "pmf_windows", "op": ">=", "threshold": 2},
            {"id": "pmf_min_overlap", "kind": "VETO_GATE", "metric": "pmf_min_overlap", "op": ">", "threshold": 0},
            {"id": "pmf_min_overlap_max", "kind": "VETO_GATE", "metric": "pmf_min_overlap", "op": "<=", "threshold": 1},
            {"id": "pmf_span_kcal_mol", "kind": "VETO_GATE", "metric": "pmf_span_kcal_mol", "op": ">=", "threshold": 0},
        ],
    },
    "prism_rest2": {
        "schema": "md-domain-contract-card/1",
        "pillar": "prism_rest2",
        "diagnostic_only": True,
        "protocol_gate_metrics": ["quality_passed", "rest2_replicas", "rest2_exchange_events", "rest2_accepted_swaps"],
        "required_finite_metrics": ["rest2_replicas", "rest2_exchange_events", "rest2_accepted_swaps"],
        "nodes": [
            {
                "id": "rest2_quality_passed",
                "kind": "VETO_GATE",
                "metric": "quality_passed",
                "op": "==",
                "threshold": True,
            },
            {"id": "rest2_replicas", "kind": "VETO_GATE", "metric": "rest2_replicas", "op": ">=", "threshold": 2},
            {
                "id": "rest2_exchange_events",
                "kind": "VETO_GATE",
                "metric": "rest2_exchange_events",
                "op": ">=",
                "threshold": 1,
            },
            {
                "id": "rest2_accepted_swaps",
                "kind": "VETO_GATE",
                "metric": "rest2_accepted_swaps",
                "op": ">=",
                "threshold": 1,
            },
        ],
    },
    "prism_md": {
        "schema": "md-domain-contract-card/1",
        "pillar": "prism_md",
        "protocol_gate_metrics": ["control_gate_passed", "converged"],
        "projection": {
            "numeric_aliases": {
                "md_contact_occupancy": ["contact_occupancy"],
                "md_protein_rmsd_angstrom": ["protein_rmsd_angstrom"],
                "md_ligand_rmsd_angstrom": ["ligand_rmsd_angstrom"],
            },
            "derived": {
                "md_effective_rmsd_angstrom": {
                    "from": "md_ligand_rmsd_angstrom",
                    "override": 2.0,
                    "when": [
                        ["md_protein_rmsd_angstrom", ">", 3.0],
                        ["md_contact_occupancy", ">=", 0.70],
                    ],
                }
            },
        },
        "nodes": [
            {
                "id": "pmd_ctrl",
                "kind": "VETO_GATE",
                "metric": "control_gate_passed",
                "op": "==",
                "threshold": True,
            },
            {
                "id": "pmd_conv",
                "kind": "VETO_GATE",
                "metric": "converged",
                "op": "==",
                "threshold": True,
            },
            {
                "id": "pmd_occ",
                "kind": "VETO_GATE",
                "metric": "md_contact_occupancy",
                "op": ">=",
                "threshold": 0.30,
            },
            {
                "id": "pmd_rmsd",
                "kind": "VETO_GATE",
                "metric": "md_effective_rmsd_angstrom",
                "op": "<=",
                "threshold": 3.5,
            },
        ],
    },
    "prism_fep": {
        "schema": "md-domain-contract-card/1",
        "pillar": "prism_fep",
        "closure_fields": [
            "cycle_closure_error_kcal_mol", "max_cycle_closure_abs_kcal_mol",
            "max_cycle_closure_kcal_mol", "max_repeat_closure_abs_kcal_mol",
        ],
        "protocol_gate_metrics": [
            "control_gate_passed",
            "converged",
            "fep_hysteresis_kcal_mol",
            "phase_space_overlap",
        ],
        "projection": {
            "counts": {
                "source": "topology_l0_audit",
                "fields": ["dummy_bridge_count", "teleported_real_bond_count", "zero_length_vanishing_bond_count"],
                "all_zero_flag": "topology_l0_passed",
            },
            "absolute": {
                "abs_net_charge_change": [
                    "topology_l0_audit.net_charge_change",
                    "net_charge_change",
                ],
            },
        },
        "refinement_recipient": "prism:adaptive_refinement",
        "optional_protocol_gate_metrics": [
            "topology_l0_passed",
            "dummy_bridge_count",
            "teleported_real_bond_count",
            "zero_length_vanishing_bond_count",
            "abs_net_charge_change",
        ],
        "adaptive_refinement_metrics": [
            "cycle_closure_error_kcal_mol",
        ],
        "nodes": [
            {
                "id": "pfep_ctrl",
                "kind": "VETO_GATE",
                "metric": "control_gate_passed",
                "op": "==",
                "threshold": True,
            },
            {
                "id": "pfep_conv",
                "kind": "VETO_GATE",
                "metric": "converged",
                "op": "==",
                "threshold": True,
            },
            {
                "id": "pfep_topo_l0",
                "kind": "VETO_GATE",
                "metric": "topology_l0_passed",
                "op": "==",
                "threshold": True,
            },
            {
                "id": "pfep_dummy_bridge",
                "kind": "VETO_GATE",
                "metric": "dummy_bridge_count",
                "op": "==",
                "threshold": 0,
            },
            {
                "id": "pfep_teleported_bond",
                "kind": "VETO_GATE",
                "metric": "teleported_real_bond_count",
                "op": "==",
                "threshold": 0,
            },
            {
                "id": "pfep_vanishing_bond",
                "kind": "VETO_GATE",
                "metric": "zero_length_vanishing_bond_count",
                "op": "==",
                "threshold": 0,
            },
            {
                "id": "pfep_charge_cons",
                "kind": "VETO_GATE",
                "metric": "abs_net_charge_change",
                "op": "<=",
                "threshold": 0.001,
            },
            {
                "id": "pfep_hyst",
                "kind": "VETO_GATE",
                "metric": "fep_hysteresis_kcal_mol",
                "op": "<=",
                "threshold": 1.5,
            },
            {
                "id": "pfep_ovlp",
                "kind": "VETO_GATE",
                "metric": "phase_space_overlap",
                "op": ">=",
                "threshold": 0.03,
            },
            {
                "id": "pfep_cycle_closure",
                "kind": "VETO_GATE",
                "metric": "cycle_closure_error_kcal_mol",
                "op": "<",
                "threshold": 1.0,
            },
            {
                "id": "pfep_ddg",
                "kind": "VETO_GATE",
                "metric": "fep_ddg_kcal_mol",
                "op": "<=",
                "threshold": 1.5,
            },
        ],
    },
}

REPORT_SCHEMA = "md-prism-summary/1"
REVIEW_SKILLS = {
    "control_unreported": "Check whether the report requires a separate control receipt.",
    "convergence_unreported": "Identify records with unknown convergence before citing the summary.",
    "control_evidence_incomplete": "Check paired replica counts and the original control gate receipt.",
    "mixed_estimators": "Report estimator provenance separately for each group of records.",
}


def _method_quality(row: dict) -> bool:
    """Check specialized diagnostics without assuming convergence or binding."""
    result = row.get("result_type")
    method = row.get("method")
    expected = f"prism_{method}"
    card = CONTRACT_CARDS.get(expected, {})
    metrics = row.get("metrics")
    if not card.get("diagnostic_only"):
        if result is not None and result not in ("prism_md", "prism_fep"):
            return False
        # Reject re-labelled diagnostic metrics even if both labels were stripped.
        if isinstance(metrics, dict) and any(
            key in metrics for other in CONTRACT_CARDS.values() for key in other.get("required_finite_metrics", ())
        ):
            return False
        return True
    if result != expected or row.get("quality_passed") is not True:
        return False
    meta = row.get("metadata")
    if not isinstance(metrics, dict) or not isinstance(meta, dict) or meta.get("diagnostic_only") is not True:
        return False
    for key in card["required_finite_metrics"]:
        value = metrics.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            return False
    artifacts = meta.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        return False
    paths = set()
    for entry in artifacts:
        if not isinstance(entry, dict) or not entry.get("path"):
            return False
        path = entry["path"]
        if not isinstance(path, str) or path in paths:
            return False
        paths.add(path)
        digest = entry.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64 or set(digest) - set("0123456789abcdef"):
            return False
    if method == "pmf" and len(paths) < 2:
        return False
    if method == "rest2" and len(paths) < metrics["rest2_replicas"]:
        return False
    for node in card["nodes"]:
        if node["metric"] == "quality_passed":
            continue
        val = metrics[node["metric"]]
        limit = node["threshold"]
        if not {">": val > limit, ">=": val >= limit, "<=": val <= limit}[node["op"]]:
            return False
    if "mmpbsa_std" in metrics:
        sd = metrics["mmpbsa_std"]
        if type(sd) not in (int, float) or not math.isfinite(sd) or sd < 0:
            return False
    return True


_FEP_LIMITS = {node["metric"]: node["threshold"] for node in CONTRACT_CARDS["prism_fep"]["nodes"]}
CLOSURE_FIELDS = tuple(CONTRACT_CARDS["prism_fep"]["closure_fields"])


def failed_execution_audits(source: Mapping) -> set[str]:
    """Preserve negative or incomplete execution evidence even with a stale success flag."""
    failures = set()
    for key in ("trajectory_audit", "run_protocol"):
        if key not in source:
            continue
        audit = source[key]
        if not isinstance(audit, Mapping) or audit.get("passed") is not True or audit.get("errors") != []:
            failures.add(key)
            continue
        if key == "trajectory_audit" and "terminal_snapshot" in audit:
            endpoint = audit["terminal_snapshot"]
            if not isinstance(endpoint, Mapping) or endpoint.get("passed") is not True:
                failures.add(key)
    if source.get("binding_stability_class") == "INDETERMINATE" or source.get("divergence_codes"):
        failures.add("trajectory_audit")
    return failures


def topology_failed(source: Mapping) -> bool:
    """Respect observed violations even when a stored pass flag is stale."""
    if source.get("topology_l0_passed", True) is not True:
        return True
    audit = source.get("topology_l0_audit")
    if audit is None:
        return False
    if not isinstance(audit, Mapping) or audit.get("passed", True) is not True or audit.get("reasons"):
        return True
    for key in ("dummy_bridge_count", "teleported_real_bond_count", "zero_length_vanishing_bond_count"):
        count = audit.get(key, 0)
        if type(count) is not int or count != 0:
            return True
    delta = audit.get("net_charge_change", 0.0)
    return (type(delta) not in (int, float) or not math.isfinite(delta)
            or abs(delta) > _FEP_LIMITS["abs_net_charge_change"])


def network_failed(network: Mapping) -> bool:
    """Review all reported raw residuals before using a fitted network."""
    repeats = network.get("repeat_audits", [])
    if not isinstance(repeats, list):
        return True
    for entry in (network, *repeats):
        if (not isinstance(entry, Mapping) or entry.get("network_converged", True) is not True
                or any(entry.get(k) for k in (
                    "protocol_errors", "repeat_errors", "n_edges_failed", "cycles_exceeding_limit", "flagged_edges",
                ))):
            return True
        for key in CLOSURE_FIELDS:
            value = entry.get(key)
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)
                                      or abs(value) >= _FEP_LIMITS["cycle_closure_error_kcal_mol"]):
                return True
    return False


def _review(report: dict) -> tuple[set[str], dict, dict[str, float]]:
    """Keep all evidence checks local and expose only aggregate diagnostic facts."""
    if not isinstance(report, dict) or report.get("schema") != REPORT_SCHEMA:
        raise ValueError("Expected a PRISM bridge summary")
    records = report.get("records")
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError("Missing PRISM records")
    if "results" in report and report["results"] != records:
        raise ValueError("Conflicting PRISM record aliases")
    required, details = set(), {}
    if not records:
        required.add("empty_summary")
    gate = report.get("control_gate")
    if gate is None:
        details["control_unreported"] = {"records": len(records)}
    elif not isinstance(gate, dict) or type(gate.get("passed_gate")) is not bool:
        raise ValueError("Invalid control gate")
    else:
        if not gate["passed_gate"]:
            required.add("control_failed")
        checks = gate.get("checks", {})
        if not isinstance(checks, dict) or any(type(v) is not bool for v in checks.values()):
            raise ValueError("Invalid control checks")
        if not all(checks.values()):
            required.add("control_failed")
        n = gate.get("replicas_evaluated", 0)
        if type(n) is not int or not 0 <= n <= sys.maxsize:
            raise ValueError("Invalid control replica count")
        rmsds, occs = gate.get("replica_tail_rmsds_A", []), gate.get("replica_occupancies", [])
        if not isinstance(rmsds, list) or not isinstance(occs, list):
            raise ValueError("Invalid replica arrays")
        if any(
            type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= limit
            for values, limit in ((rmsds, math.inf), (occs, 1))
            for v in values
        ):
            required.add("invalid_control_readout")
        mismatch = len(rmsds) != n or len(occs) != n or ("replicas_evaluated" in gate and not n)
        if not n or not checks or mismatch or checks.get("complete_pairs") is False:
            details["control_evidence_incomplete"] = {"evaluated": n, "rmsds": len(rmsds), "occupancies": len(occs)}
            if mismatch:
                required.add("control_pair_mismatch")
    network = report.get("fep_network")
    if network is not None:
        if not isinstance(network, dict) or type(network.get("network_converged", True)) is not bool:
            raise ValueError("Invalid network flag")
        if network_failed(network):
            required.add("failed_network_convergence")

    missing = named = 0
    estimators = set()
    for row in records:
        if not _method_quality(row):
            required.add("invalid_method_quality")
        meta = row.get("metadata", {})
        if not isinstance(meta, dict):
            raise ValueError("Invalid PRISM record metadata")
        for source in (row, meta):
            for key in ("converged", "topology_l0_passed", "control_gate_passed"):
                if key in source and type(source[key]) is not bool:
                    raise ValueError(f"Invalid flag {key}")
                if source.get(key) is False:
                    required.add(f"failed_{key}")
            for failure in failed_execution_audits(source):
                required.add(f"failed_{failure}")
            if str(source.get("status", "ok")).lower() != "ok":
                required.add("failed_status")
            audit = source.get("topology_l0_audit")
            if audit is not None:
                if not isinstance(audit, dict) or type(audit.get("passed", True)) is not bool:
                    raise ValueError("Invalid topology audit")
                if topology_failed(source):
                    required.add("failed_topology_l0_passed")
            if any(k in source for k in CLOSURE_FIELDS) and network_failed(source):
                required.add("failed_network_convergence")
        unreported = meta.get("convergence_unreported", False)
        if type(unreported) is not bool:
            raise ValueError("Invalid flag convergence_unreported")
        if "converged" not in row or unreported:
            missing += 1
        name = row.get("estimator")
        sources = meta.get("estimator_sources", [])
        if not isinstance(sources, list) or not all(isinstance(s, str) and s.strip() for s in sources):
            raise ValueError("Invalid estimator sources")
        if sources:
            if name is not None:
                raise ValueError("Ambiguous estimator provenance")
            estimators.update(s.strip() for s in sources)
        elif isinstance(name, str) and name.strip():
            estimators.add(name.strip())
            named += 1
    if missing:
        details["convergence_unreported"] = {"missing": missing, "records": len(records)}
    if len(estimators) > 1:
        details["mixed_estimators"] = {"distinct": len(estimators), "records": len(records)}
    if required:
        return required, details, {}
    return (
        required,
        details,
        {
            "convergence_coverage": (len(records) - missing) / len(records),
            "estimator_coverage": named / len(records),
        },
    )


def inspect_report(report: dict) -> tuple[set[str], set[str]]:
    """Inspect a PRISM bridge summary without importing a simulation backend."""
    required, details, _ = _review(report)
    return required, set(details)


def review_details(report: dict, matched: list[str]) -> dict:
    """Return counts only for enabled skills that apply to this report."""
    if not matched:
        return {}
    _, details, _ = _review(report)
    return {key: details[key] for key in sorted(set(matched).intersection(details))}
