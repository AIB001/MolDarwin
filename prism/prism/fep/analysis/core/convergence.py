"""Window-stratified time convergence and bootstrap estimates in kcal/mol."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import logging
import math
from typing import Any

import numpy as np

from prism.energy_units import fitted_free_energy_kcal

from .estimators import fit_windows, _mean_uncertainty

logger = logging.getLogger(__name__)


def _leg_estimate(
    repeats: list[list], estimator: Any, fraction: float, *, resample: bool
) -> tuple[float, float | None]:
    """Preserve each window's frame count and the analyzer's equal weighting of repeats."""
    estimates = []
    for windows in repeats:
        frames = []
        for frame in windows:
            count = max(1, int(len(frame) * fraction))
            frames.append(frame.sample(n=count, replace=True) if resample else frame.iloc[:count])
        fit = fit_windows(estimator, frames)
        estimates.append(fitted_free_energy_kcal(fit, temperature=frames[0].attrs["temperature"]))
    mean = math.fsum(dg for dg, _ in estimates) / len(estimates)
    return mean, _mean_uncertainty([err for _, err in estimates])


def time_drift(points: list[dict]) -> float | None:
    """Compare the actual 50% and 100% estimates, including sparse fit results."""
    values = {point["frac"]: point["dg"] for point in points}
    if 0.5 not in values or 1.0 not in values:
        return None
    return abs(values[1.0] - values[0.5])


def compute_time_convergence(
    bound_data_list: list[list],
    unbound_data_list: list[list],
    estimator_class: Any,
    n_points: int = 10,
) -> dict | None:
    """Fit cumulative fractions separately within every window of each repeat."""
    if not bound_data_list:
        return None
    result = {"bound": [], "unbound": []}
    for leg, repeats in [("bound", bound_data_list), ("unbound", unbound_data_list)]:
        if not repeats:
            continue
        for index in range(1, n_points + 1):
            fraction = index / n_points
            try:
                dg, err = _leg_estimate(repeats, estimator_class, fraction, resample=False)
                result[leg].append({"frac": fraction, "dg": dg, "err": err})
            except Exception as exc:
                logger.debug("Time convergence point %.2f failed for %s: %s", fraction, leg, exc)
    if not any(result.values()):
        return None
    return result


def _bootstrap_worker(args: tuple) -> tuple[float, float] | None:
    """Reject a failed draw as a pair. Never combine different successful draw indices."""
    bound, unbound, estimator, fraction = args
    try:
        b, _ = _leg_estimate(bound, estimator, fraction, resample=True)
        u, _ = _leg_estimate(unbound, estimator, fraction, resample=True)
        return b, u
    except Exception as exc:
        logger.debug("Bootstrap iteration failed: %s", exc)
        return None


def compute_bootstrap(
    bound_data_list: list[list],
    unbound_data_list: list[list],
    estimator_class: Any,
    n_bootstrap: int = 50,
    fraction: float = 0.8,
    n_jobs: int = 1,
) -> dict | None:
    """Resample with replacement per lambda window and return paired ΔΔG statistics."""
    if not bound_data_list or not unbound_data_list or n_bootstrap < 2:
        return None
    if not 0 < fraction <= 1:
        raise ValueError("Bootstrap fraction must be in (0, 1]")
    tasks = [(bound_data_list, unbound_data_list, estimator_class, fraction)] * n_bootstrap
    if n_jobs == 1:
        draws = list(map(_bootstrap_worker, tasks))
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as pool:
            draws = list(pool.map(_bootstrap_worker, tasks))

    pairs = [pair for pair in draws if pair is not None]
    if len(pairs) < 2:
        logger.warning("Fewer than two usable bootstrap estimates")
        return None
    values = [b - u for b, u in pairs]
    std = float(np.std(values, ddof=1))
    return {
        "bound_dgs": [b for b, _ in pairs],
        "unbound_dgs": [u for _, u in pairs],
        "ddG_values": values,
        "ddG_mean": float(np.mean(values)),
        "ddG_std": std,
        "ddG_stderr": std / math.sqrt(len(pairs)),
        "n_bootstrap": len(pairs),
    }
