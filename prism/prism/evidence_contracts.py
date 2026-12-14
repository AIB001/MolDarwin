"""Native evidence contracts and read-only report diagnostics."""

from __future__ import annotations

import math
import sys

CONTRACT_CARDS = {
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
        "protocol_gate_metrics": [
            "control_gate_passed",
            "converged",
            "fep_hysteresis_kcal_mol",
            "phase_space_overlap",
        ],
        "projection": {
            "counts": {
                "source": "topology_l0_audit",
                "fields": ["dummy_bridge_count", "teleported_real_bond_count"],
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
                "op": "<=",
                "threshold": 1.5,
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
        if network.get("network_converged") is False:
            required.add("failed_network_convergence")

    missing = named = 0
    estimators = set()
    for row in records:
        meta = row.get("metadata", {})
        if not isinstance(meta, dict):
            raise ValueError("Invalid PRISM record metadata")
        for source in (row, meta):
            for key in ("converged", "topology_l0_passed", "control_gate_passed"):
                if key in source and type(source[key]) is not bool:
                    raise ValueError(f"Invalid flag {key}")
                if source.get(key) is False:
                    required.add(f"failed_{key}")
            if str(source.get("status", "ok")).lower() != "ok":
                required.add("failed_status")
            audit = source.get("topology_l0_audit")
            if audit is not None:
                if not isinstance(audit, dict) or type(audit.get("passed", True)) is not bool:
                    raise ValueError("Invalid topology audit")
                if audit.get("passed") is False:
                    required.add("failed_topology_l0_passed")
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
