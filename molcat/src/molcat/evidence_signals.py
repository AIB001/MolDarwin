"""Read-only input statistics for scored tables."""

from __future__ import annotations

from .evidence_contracts import report_coverage


def report_signals(report: dict) -> dict[str, float]:
    """Measure row coverage and deferral, without interpreting them as accuracy."""
    counts = report_coverage(report)
    if counts is None:
        raise ValueError("MolCat report requires review")
    n = report["candidate_count"]
    return {
        "full_coverage": (n - counts["partial_rows"]) / n,
        "fallback_fraction": counts["fallback_rows"] / n,
        "deferred_fraction": report["zone_counts"]["escalate_high_fidelity"] / n,
    }
