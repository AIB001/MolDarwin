"""Native evidence contracts and read-only report diagnostics."""

from __future__ import annotations

from sys import maxsize

CONTRACT_CARDS = {
    "molorigin": {
        "schema": "md-domain-contract-card/1",
        "pillar": "molorigin",
        "assay_contexts": {
            "in_vivo": [
                "a", "t", "in_vivo", "invivo", "animal", "mouse", "rat", "xenograft",
                "organism", "pk", "pd",
            ],
            "cellular": [
                "f", "cellular", "cell", "cell_based", "phenotypic", "proliferation",
                "viability", "growth", "in_cell", "live_cell", "functional", "cytotoxicity",
                "reporter",
            ],
            "biochemical": [
                "b", "biochemical", "enzymatic", "enzyme", "binding", "radioligand", "spr",
                "itc", "fp", "htrf", "tr_fret", "kinome", "cell_free", "isolated",
                "recombinant", "protein", "kd", "ki",
            ],
        },
        "protocol_gate_metrics": ["provenance_sha256_valid"],
        "nodes": [
            {
                "id": "mo_prov",
                "kind": "VETO_GATE",
                "metric": "provenance_sha256_valid",
                "op": "==",
                "threshold": True,
            },
            {
                "id": "mo_assay_conflict",
                "kind": "VETO_GATE",
                "metric": "assay_context_conflict",
                "op": "==",
                "threshold": False,
            },
            {
                "id": "mo_sources",
                "kind": "VETO_GATE",
                "metric": "independent_source_count",
                "op": ">=",
                "threshold": 1,
            },
            {
                "id": "mo_res",
                "kind": "VETO_GATE",
                "metric": "crystal_resolution_angstrom",
                "op": "<=",
                "threshold": 3.5,
            },
        ],
    },
}

REPORT_SCHEMA = "molorigin-evidence-engine/1"
REVIEW_SKILLS = {
    "single_source": "Check whether repeated measurements cite the same underlying source.",
    "context_missing": "Request the original assay context before comparing measurements.",
    "mixed_contexts": "Separate evidence by assay context and retain the source of each claim.",
    "repeated_readout": "Check repeated cited values against the original measurement records.",
}


def _inspect(report: dict) -> tuple[set[str], dict[str, dict[str, int]]]:
    """Keep optional findings and their aggregate details together."""
    if (
        not isinstance(report, dict)
        or report.get("schema") != REPORT_SCHEMA
        or report.get("ok") is not True
    ):
        raise ValueError("Expected a successful MolOrigin evidence audit")
    n = report.get("independent_source_count")
    contexts = report.get("contexts")
    conflict = report.get("assay_context_conflict")
    if type(n) is not int or n < 0 or not isinstance(contexts, list) or type(conflict) is not bool:
        raise ValueError("Incomplete source or context evidence")
    if not all(isinstance(c, str) and c.strip() for c in contexts):
        raise ValueError("Invalid context")
    labels = {c.strip().casefold() for c in contexts}
    known = len(labels - {"unknown"})
    total = report.get("n_records", maxsize)
    uncited = report.get("uncited_record_count", 0)
    missing = report.get("missing_context_count", 0)
    repeated = report.get("repeated_readout_count", 0)
    if type(total) is not int or not n <= total <= maxsize:
        raise ValueError("Invalid record count")
    if type(uncited) is not int or not 0 <= uncited <= total - n:
        raise ValueError("Invalid uncited record count")
    if type(missing) is not int or not 0 <= missing <= total - known:
        raise ValueError("Invalid missing context count")
    if (missing or uncited) and "n_records" not in report:
        raise ValueError("Missing record count")
    if (
        type(repeated) is not int
        or not 0 <= repeated <= total - n - uncited
        or (repeated and (not n or "n_records" not in report))
    ):
        raise ValueError("Inconsistent repeated readout count")

    required: set[str] = set()
    if not n or uncited:
        required.add("missing_source")
    # Legacy summaries may omit the atom. A present atom can never lose a veto.
    if "evidence_atom" in report:
        atom = report["evidence_atom"]
        metrics = atom.get("metrics") if isinstance(atom, dict) else None
        if (
            not isinstance(metrics, dict)
            or atom.get("pillar") != "molorigin"
            or atom.get("entity_id") != report.get("entity_id")
            or type(metrics.get("independent_source_count")) is not int
            or metrics["independent_source_count"] != n
            or type(metrics.get("assay_context_conflict")) is not bool
        ):
            raise ValueError("Inconsistent MolOrigin evidence atom")
        conflict = conflict or metrics["assay_context_conflict"]
        if (
            atom.get("provenance_ok") is not True
            or metrics.get("provenance_sha256_valid") is not True
        ):
            required.add("missing_source")
        if atom.get("l0_passed") is not True and not (required or conflict):
            raise ValueError("Unexplained MolOrigin evidence veto")
    if conflict:
        required.add("context_conflict")

    details: dict[str, dict[str, int]] = {}
    if repeated:
        details["repeated_readout"] = {"repeated": repeated}
    if n == 1:
        details["single_source"] = {"sources": n}
    if not known or "unknown" in labels or missing:
        details["context_missing"] = {"known_contexts": known}
        if missing:
            details["context_missing"]["missing"] = missing
    if known > 1:
        details["mixed_contexts"] = {"known_contexts": known}
    return required, details


def inspect_report(report: dict) -> tuple[set[str], set[str]]:
    """Return unconditional review reasons and optional signals from audit_assay_evidence."""
    required, details = _inspect(report)
    return required, set(details)


def review_details(report: dict, matched: list[str]) -> dict:
    """Return only aggregate evidence for the selected, triggered review skills."""
    if not matched:
        return {}
    _, details = _inspect(report)
    if not set(matched) <= details.keys():
        raise ValueError("Unmatched evidence review skill")
    return {key: {"records": report.get("n_records"), **details[key]} for key in sorted(matched)}
