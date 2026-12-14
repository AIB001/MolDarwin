"""Read-only input statistics for evidence reports."""

from __future__ import annotations

from .evidence_contracts import inspect_report


def report_signals(report: dict) -> dict[str, float]:
    """Expose only source and context fractions supported by explicit counts."""
    required, _ = inspect_report(report)
    if required:
        raise ValueError("MolOrigin report requires review")
    if "n_records" not in report:
        return {}
    total = report["n_records"]
    values = {"source_fraction": report["independent_source_count"] / total}
    if "repeated_readout_count" in report:
        values["repeat_fraction"] = report["repeated_readout_count"] / total
    if "missing_context_count" in report:
        known = total - report["missing_context_count"]
        labels = {label.strip().casefold() for label in report["contexts"]}
        if bool(known) == bool(labels - {"unknown"}) and ("unknown" not in labels or known < total):
            values["context_coverage"] = known / total
    return values
