"""Project bounded pre-decision measurements from installed report owners."""

from __future__ import annotations

from importlib import import_module

from .review import provider

_FIELDS = {
    "molorigin": {"source_fraction", "repeat_fraction", "context_coverage"},
    "molcat": {"full_coverage", "fallback_fraction", "deferred_fraction"},
    "prism": {"convergence_coverage", "estimator_coverage"},
}


def report_signals(owner: str, report: dict) -> dict[str, float]:
    """Expose only registered numeric aggregates. Call after installed review."""
    provider(owner)
    try:
        native = import_module(f"{owner}.evidence_signals")
    except ImportError as exc:
        raise ValueError(f"Missing {owner} report signals provider") from exc
    extract = getattr(native, "report_signals", None)
    if not callable(extract):
        raise ValueError(f"Incompatible {owner} report signals provider")
    values = extract(report)
    if (
        not isinstance(values, dict)
        or not values.keys() <= _FIELDS[owner]
        or any(type(v) is not float or not 0 <= v <= 1 for v in values.values())
    ):
        raise ValueError("Invalid native report signals")
    return values
