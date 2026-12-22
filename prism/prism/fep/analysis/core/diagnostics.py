"""JSON-compatible diagnostic contracts shared by both FEP analyzers."""

import math
from numbers import Real
from typing import Any, TypedDict

from .units import AnalysisDataError, valid_error


class TimePoint(TypedDict):
    frac: float
    dg: float
    err: float | None


class TimeConvergence(TypedDict):
    bound: list[TimePoint]
    unbound: list[TimePoint]


class Bootstrap(TypedDict):
    bound_dgs: list[float]
    unbound_dgs: list[float]
    ddG_values: list[float]
    ddG_mean: float
    ddG_std: float | None
    ddG_stderr: float | None
    n_bootstrap: int


def _finite(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _fractions(points: list[TimePoint]) -> set[float]:
    if not isinstance(points, list):
        raise AnalysisDataError("Expected a list of time convergence points per leg")
    fractions = set()
    for point in points:
        if not isinstance(point, dict) or not TimePoint.__required_keys__ <= point.keys():
            raise AnalysisDataError("Time convergence point requires frac, dg and err")
        frac = point["frac"]
        if not _finite(frac) or not 0 < frac <= 1 or frac in fractions or not _finite(point["dg"]):
            raise AnalysisDataError(f"Invalid or duplicate time convergence point: {point}")
        if point["err"] is not None and valid_error(point["err"]) is None:
            raise AnalysisDataError("Invalid time convergence uncertainty")
        fractions.add(frac)
    return fractions


def build_convergence_summary(time: TimeConvergence | None, bootstrap: Bootstrap | None) -> dict[str, Any]:
    """Validate the raw data before mapping it to the public summary fields."""
    summary: dict[str, Any] = {
        "time_convergence_performed": time is not None,
        "bootstrap_performed": bootstrap is not None,
    }
    if time is not None:
        if not isinstance(time, dict) or not TimeConvergence.__required_keys__ <= time.keys():
            raise AnalysisDataError("Time convergence requires bound and unbound points")
        bound = _fractions(time["bound"])
        unbound = _fractions(time["unbound"])
        if not bound and not unbound:
            raise AnalysisDataError("Time convergence contains no observations")
        summary["time_convergence"] = {
            "n_points": len(bound & unbound),
            "bound_points": len(bound),
            "unbound_points": len(unbound),
            "converged": None,  # The time series does not define a pass/fail criterion.
        }
    if bootstrap is not None:
        if not isinstance(bootstrap, dict) or not Bootstrap.__required_keys__ <= bootstrap.keys():
            raise AnalysisDataError("Incomplete bootstrap diagnostics")
        n = bootstrap["n_bootstrap"]
        if type(n) is not int or n < 1 or not _finite(bootstrap["ddG_mean"]):
            raise AnalysisDataError("Invalid bootstrap count or mean")
        for values in (bootstrap["bound_dgs"], bootstrap["unbound_dgs"], bootstrap["ddG_values"]):
            if not isinstance(values, list) or len(values) != n or not all(map(_finite, values)):
                raise AnalysisDataError("Invalid bootstrap samples or count mismatch")
        for error in (bootstrap["ddG_std"], bootstrap["ddG_stderr"]):
            if (error is not None and valid_error(error) is None) or (n == 1 and error is not None):
                raise AnalysisDataError("Invalid bootstrap uncertainty")
        summary["bootstrap"] = {
            "n_bootstrap": n,
            "mean_delta_g": bootstrap["ddG_mean"],
            "stderr_delta_g": bootstrap["ddG_stderr"],
        }
    return summary
