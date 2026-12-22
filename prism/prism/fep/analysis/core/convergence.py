"""Time convergence and resampling diagnostics for FEP calculations."""

import logging
import math
from concurrent.futures import ProcessPoolExecutor
from itertools import chain, repeat
from multiprocessing import get_context
from typing import Any

import numpy as np
import pandas as pd

from .diagnostics import Bootstrap, TimeConvergence
from .estimators import fit_alchemlyb
from .units import AnalysisDataError, validate_legs

logger = logging.getLogger(__name__)


def compute_time_convergence(
    bound_data_list: list[list[pd.DataFrame]],
    unbound_data_list: list[list[pd.DataFrame]],
    estimator_class: Any,
    n_points: int = 10,
) -> TimeConvergence | None:
    """Fit increasing fractions of each window, reporting energies and errors in kcal/mol."""
    if not bound_data_list:
        return None
    validate_legs(bound_data_list, unbound_data_list)
    result: TimeConvergence = {"bound": [], "unbound": []}
    for leg, repeats in (("bound", bound_data_list), ("unbound", unbound_data_list)):
        windows = list(chain.from_iterable(repeats))
        if not windows:
            continue
        for i in range(1, n_points + 1):
            frac = i / n_points
            subset = [frame.iloc[: max(1, int(len(frame) * frac))] for frame in windows]
            try:
                dg, error, _ = fit_alchemlyb(estimator_class, subset)
            except AnalysisDataError:
                raise
            except Exception as exc:
                logger.debug("Time convergence point %.2f failed for %s: %s", frac, leg, exc)
                continue
            result[leg].append({"frac": frac, "dg": dg, "err": error})
    return result if result["bound"] or result["unbound"] else None


def _bootstrap_worker(
    args: tuple[list[pd.DataFrame], list[pd.DataFrame], float, Any],
) -> tuple[float, float] | None:
    """Fit a paired draw. A failed leg invalidates only this iteration."""
    bound, unbound, fraction, estimator_class = args

    def draw(windows: list[pd.DataFrame]) -> float:
        subset = [frame.sample(n=max(1, int(len(frame) * fraction))) for frame in windows]
        dg, _, _ = fit_alchemlyb(estimator_class, subset, sort_index=True)
        return dg

    try:
        return draw(bound), draw(unbound)
    except AnalysisDataError:
        raise
    except Exception as exc:
        logger.debug("Bootstrap iteration failed: %s", exc)
        return None


def compute_bootstrap(
    bound_data_list: list[list[pd.DataFrame]],
    unbound_data_list: list[list[pd.DataFrame]],
    estimator_class: Any,
    n_bootstrap: int = 50,
    fraction: float = 0.8,
    n_jobs: int = 1,
) -> Bootstrap | None:
    """Resample frames within each window and summarize paired differences in kcal/mol."""
    bound = list(chain.from_iterable(bound_data_list))
    unbound = list(chain.from_iterable(unbound_data_list))
    if not bound or not unbound:
        return None
    validate_legs(bound_data_list, unbound_data_list)
    tasks = repeat((bound, unbound, fraction, estimator_class), n_bootstrap)
    if n_jobs == 1:
        draws = list(map(_bootstrap_worker, tasks))
    else:
        # Avoid forking a process with an initialized JAX runtime.
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=get_context("spawn")) as executor:
            draws = list(executor.map(_bootstrap_worker, tasks))

    pairs = [pair for pair in draws if pair is not None]
    n = len(pairs)
    if not n:
        return None
    differences = [b - u for b, u in pairs]
    std = float(np.std(differences, ddof=1)) if n > 1 else None
    return {
        "bound_dgs": [b for b, _ in pairs],
        "unbound_dgs": [u for _, u in pairs],
        "ddG_values": differences,
        "ddG_mean": float(np.mean(differences)),
        "ddG_std": std,
        "ddG_stderr": std / math.sqrt(n) if std is not None else None,
        "n_bootstrap": n,
    }
