#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Free Energy Estimators

BAR and MBAR estimators for calculating free energy differences from FEP data.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
import logging
import math
import re
import subprocess

import pandas as pd

from .units import (
    AnalysisDataError,
    EnergyMetadata,
    energy_metadata,
    fitted_frames,
    format_error,
    valid_error,
    validate_temperature,
)


def fit_alchemlyb(
    estimator_cls: Any, datasets: List[pd.DataFrame], *, sort_index: bool = False
) -> tuple[float, float | None, Any]:
    """Fit full or resampled windows without changing the fitted model's units."""
    source = energy_metadata(datasets)
    combined = pd.concat(datasets)
    if sort_index:
        combined = combined.sort_index()
    # Unrelated attributes (e.g. window IDs) can cause pandas to drop all attrs.
    combined.attrs.update(energy_unit=source.energy_unit, temperature=source.temperature)
    fitted = estimator_cls().fit(combined)
    units = energy_metadata(fitted_frames(fitted))
    if units != source:
        raise AnalysisDataError(f"Fitted energy_unit or temperature differs from input: {units} vs {source}")
    dg = units.to_kcal(fitted.delta_f_.iloc[0, -1])
    errors = getattr(fitted, "d_delta_f_", None)
    error = None if errors is None else units.error_kcal(errors.iloc[0, -1])
    return dg, error, fitted


def compute_free_energy_alchemlyb(
    estimator_cls: Any, datasets: List[pd.DataFrame], logger: logging.Logger
) -> Tuple[float, Optional[float], Any, Optional[Any]]:
    """Fit an alchemlyb estimator and return ΔG/error in kcal/mol.

    Returns
    -------
    Tuple[float, Optional[float], Any, Optional[Any]]
        (delta_g_kcal, error_kcal, fitted_estimator, overlap_matrix)
    """
    delta_g_kcal, error_kcal, fitted = fit_alchemlyb(estimator_cls, datasets)
    if error_kcal is None:
        logger.warning("Error estimate not available for this estimator")
    return delta_g_kcal, error_kcal, fitted, getattr(fitted, "overlap_matrix", None)


def compute_free_energy_gmx_bar(
    leg_dir: Path, leg_name: str, temperature: float, logger: logging.Logger
) -> Tuple[float, Optional[float]]:
    """Run gmx bar and parse the reported ΔG/error in kcal/mol."""
    from .xvg_parser import find_xvg_file

    temperature = validate_temperature(temperature)
    xvg_files = []
    for window_dir in sorted(leg_dir.glob("window_*")):
        try:
            xvg_files.append(str(find_xvg_file(window_dir)))
        except FileNotFoundError:
            continue

    if not xvg_files:
        raise FileNotFoundError(f"No dhdl.xvg files found in {leg_dir}")

    logger.info(f"Found {len(xvg_files)} XVG files for {leg_name} leg")

    output_file = leg_dir / f"bar_{leg_name}.xvg"
    cmd = [
        "gmx",
        "bar",
        "-f",
        *xvg_files,
        "-o",
        str(output_file),
        "-temp",
        str(temperature),
        "-prec",
        "6",
    ]

    logger.info(f"Running: gmx bar -f ... -o {output_file}")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        # Only the final table reports the total. The detailed table and -o
        # file contain individual transitions and can use different units.
        recorded = re.search(r"Temperature:\s+(\S+)\s+K\b", result.stdout)
        if recorded and not math.isclose(float(recorded[1]), temperature, rel_tol=5e-6):
            raise AnalysisDataError(f"gmx bar temperature {recorded[1]} K differs from {temperature} K")
        header = re.search(r"Final results in ([^:\s]+):", result.stdout)
        if not header:
            raise AnalysisDataError("Missing final energy unit in gmx bar output")
        units = EnergyMetadata(header[1], temperature)
        total = re.search(r"(?m)^\s*total\b.*?\bDG\s+(\S+)(?:\s+\+/-\s+(\S+))?\s*$", result.stdout[header.end() :])
        if not total:
            raise AnalysisDataError("Missing final total in gmx bar output")
        delta_g_kcal = units.to_kcal(float(total[1]))
        error_kcal = units.error_kcal(float(total[2]) if total[2] is not None else None)
        logger.info(f"gmx bar result: {delta_g_kcal:.2f} ± {format_error(error_kcal)} kcal/mol")
        return delta_g_kcal, error_kcal
    except subprocess.CalledProcessError as exc:
        logger.error(f"gmx bar failed: {exc}")
        logger.error(f"stderr: {exc.stderr}")
        raise RuntimeError(f"gmx bar command failed: {exc}")


def _mean_error(errors: list[float | None]) -> float | None:
    known = [value for error in errors if (value := valid_error(error)) is not None]
    return math.hypot(*known) / len(errors) if len(known) == len(errors) else None


def summarize_repeat_results(
    bound_results: List[Tuple[float, Optional[float]]],
    unbound_results: List[Tuple[float, Optional[float]]],
) -> Dict[str, Any]:
    """Summarize per-repeat ΔG values and aggregate statistics."""
    repeat_results: List[Dict[str, float]] = []
    repeat_statistics: Dict[str, Optional[float]] = {}
    n_repeats = 1

    if len(bound_results) != len(unbound_results):
        raise ValueError("Bound/unbound repeat counts do not match")
    if not bound_results:
        raise ValueError("No repeat results supplied")

    delta_g_bound_values = [result[0] for result in bound_results]
    error_bound_values = [result[1] for result in bound_results]
    delta_g_unbound_values = [result[0] for result in unbound_results]
    error_unbound_values = [result[1] for result in unbound_results]

    delta_g_bound = float(pd.Series(delta_g_bound_values).mean())
    error_bound = _mean_error(error_bound_values)
    delta_g_unbound = float(pd.Series(delta_g_unbound_values).mean())
    error_unbound = _mean_error(error_unbound_values)
    delta_g_error = None if error_bound is None or error_unbound is None else math.hypot(error_bound, error_unbound)

    if len(bound_results) > 1:
        n_repeats = len(bound_results)
        for index, (bound_result, unbound_result) in enumerate(zip(bound_results, unbound_results), start=1):
            ddg = bound_result[0] - unbound_result[0]
            repeat_results.append(
                {
                    "repeat": index,
                    "bound": bound_result[0],
                    "unbound": unbound_result[0],
                    "ddG": ddg,
                }
            )

        ddg_values = pd.Series([result["ddG"] for result in repeat_results])
        bound_series = pd.Series(delta_g_bound_values)
        unbound_series = pd.Series(delta_g_unbound_values)
        repeat_statistics = {
            "bound_mean": float(bound_series.mean()),
            "bound_stderr": _compute_stderr(bound_series),
            "unbound_mean": float(unbound_series.mean()),
            "unbound_stderr": _compute_stderr(unbound_series),
            "ddG_mean": float(ddg_values.mean()),
            "ddG_stderr": _compute_stderr(ddg_values),
        }

    return {
        "delta_g_error": delta_g_error,
        "delta_g_bound": delta_g_bound,
        "error_bound": error_bound,
        "delta_g_unbound": delta_g_unbound,
        "error_unbound": error_unbound,
        "repeat_results": repeat_results,
        "repeat_statistics": repeat_statistics,
        "n_repeats": n_repeats,
        "delta_g_bound_values": delta_g_bound_values,
        "delta_g_unbound_values": delta_g_unbound_values,
    }


def _compute_stderr(values: pd.Series) -> float | None:
    """A single repeat cannot estimate between-repeat variation."""
    return valid_error(values.sem(skipna=False)) if len(values) > 1 else None


class FEstimator:
    """
    Free energy estimator for FEP calculations

    Supports both BAR (Bennett Acceptance Ratio) and MBAR
    (Multistate Bennett Acceptance Ratio) methods.

    Notes
    -----
    BAR is suitable for adjacent λ window pairs
    MBAR uses all λ windows simultaneously for better statistical efficiency
    """

    def __init__(self):
        self.delta_g = None
        self.error = None

    def bar(self, data: Dict) -> Tuple[float, float]:
        """
        Calculate free energy difference using BAR

        Parameters
        ----------
        data : Dict
            Dictionary containing:
            - 'forward_work': Work values from forward perturbations
            - 'reverse_work': Work values from reverse perturbations
            - 'temperatures': Temperature information

        Returns
        -------
        Tuple[float, float]
            (delta_g, error) - Free energy difference and error estimate

        Raises
        ------
        NotImplementedError
            To be implemented in next phase (or use alchemlyb/pymbar)
        """
        raise NotImplementedError("BAR calculation to be implemented (consider using alchemlyb)")

    def mbar(self, data: Dict) -> Tuple[float, float]:
        """
        Calculate free energy difference using MBAR

        Parameters
        ----------
        data : Dict
            Dictionary containing:
            - 'energy_matrix': Energy matrix for all λ windows
            - 'samples': Number of samples per window
            - 'temperatures': Temperature information

        Returns
        -------
        Tuple[float, float]
            (delta_g, error) - Free energy difference and error estimate

        Raises
        ------
        NotImplementedError
            To be implemented in next phase (or use pymbar/alchemlyb)
        """
        raise NotImplementedError("MBAR calculation to be implemented (consider using pymbar/alchemlyb)")

    def compute_convergence(self, data: Dict) -> Dict:
        """
        Compute convergence diagnostics for FEP calculations

        Parameters
        ----------
        data : Dict
            Time series data of free energy estimates

        Returns
        -------
        Dict
            Convergence metrics:
            - 'converged': Boolean indicating convergence
            - 'hysteresis': Cycle closure hysteresis
            - 'time_convergence': Time series convergence info
        """
        raise NotImplementedError("Convergence computation to be implemented")
