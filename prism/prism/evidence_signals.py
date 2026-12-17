"""Read-only metadata coverage for existing summary records."""

from __future__ import annotations

from .evidence_contracts import _review


def report_signals(report: dict) -> dict[str, float]:
    """Count explicitly reported flags and named estimators, excluding unknowns."""
    required, _, coverage = _review(report)
    if required:
        raise ValueError("PRISM report requires review")
    return coverage
