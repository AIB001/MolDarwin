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

import numpy as np
import pandas as pd

from prism.energy_units import fitted_free_energy_kcal, kcal_scale, kelvin

from .xvg_parser import leg_xvg_files


def fit_windows(estimator_cls: Any, datasets: List[pd.DataFrame]) -> Any:
    """Validate reduced inputs before pandas can drop inconsistent window metadata."""
    if not datasets or any(frame.empty for frame in datasets):
        raise ValueError("Each lambda window needs samples")
    reference = datasets[0].attrs
    for frame in datasets:
        attrs = frame.attrs
        if attrs.get("energy_unit") != "kT":
            raise ValueError("alchemlyb requires reduced input energies in kT")
        if kelvin(attrs.get("temperature")) != kelvin(reference.get("temperature")):
            raise ValueError("Mixed lambda-window temperatures")
    combined = pd.concat(datasets)
    combined.attrs.update(temperature=reference["temperature"], energy_unit="kT")
    return estimator_cls().fit(combined)


def compute_free_energy_alchemlyb(
    estimator_cls: Any, datasets: List[pd.DataFrame], logger: logging.Logger
) -> Tuple[float, Optional[float], Any, Optional[Any]]:
    """Fit reduced potentials and return ΔG, optional error (kcal/mol), fit and overlap."""
    fitted = fit_windows(estimator_cls, datasets)
    delta_g, error = fitted_free_energy_kcal(fitted, temperature=datasets[0].attrs["temperature"])
    if error is None:
        logger.warning("No endpoint error estimate available for this estimator")
    return delta_g, error, fitted, getattr(fitted, "overlap_matrix", None)


_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"


def _parse_gmx_bar(stdout: str, temperature: float) -> Tuple[float, Optional[float]]:
    """Read the final total, never a per-window estimate or a plot coordinate."""
    unit = None
    for line in stdout.splitlines():
        header = re.search(r"Final results in\s+(\S+?)\s*:", line, re.I)
        if header:
            unit = header[1]
        elif line.strip().lower().startswith("total "):
            # gmx bar prints intermediate work values in kT and final totals in kJ/mol.
            result = re.search(rf"\bDG\s+({_NUMBER})(?:\s*\+/-\s*({_NUMBER}))?\s*$", line)
            if result:
                scale = kcal_scale(unit or "kJ/mol", temperature)
                error = float(result[2]) * scale if result[2] else None
                value = float(result[1]) * scale
                if not math.isfinite(value) or (error is not None and (not math.isfinite(error) or error < 0)):
                    raise ValueError("Invalid gmx bar total")
                return value, error
    raise ValueError("Could not parse the gmx bar total")


def compute_free_energy_gmx_bar(
    leg_dir: Path, leg_name: str, temperature: float, logger: logging.Logger
) -> Tuple[float, Optional[float]]:
    """Run gmx bar and return ΔG and its optional uncertainty in kcal/mol."""
    xvg_files = leg_xvg_files(leg_dir, temperature)
    logger.info(f"Found {len(xvg_files)} XVG files for {leg_name} leg")
    output_file = leg_dir / f"bar_{leg_name}.xvg"
    cmd = ["gmx", "bar", "-f", *map(str, xvg_files), "-o", str(output_file), "-temp", str(temperature), "-prec", "6"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"gmx bar command failed: {exc.stderr}") from exc
    return _parse_gmx_bar(result.stdout, temperature)


def _mean_uncertainty(errors: List[Optional[float]]) -> Optional[float]:
    """An unavailable endpoint error cannot establish a zero-error mean."""
    if not all(error is not None and math.isfinite(error) and error >= 0 for error in errors):
        return None
    return math.hypot(*errors) / len(errors)


def summarize_repeat_results(
    bound_results: List[Tuple[float, Optional[float]]],
    unbound_results: List[Tuple[float, Optional[float]]],
) -> Dict[str, Any]:
    """Summarize paired runs without treating a missing uncertainty as zero."""
    from prism.fep_repeats import repeat_statistics

    if not bound_results or len(bound_results) != len(unbound_results):
        raise ValueError("Bound/unbound repeat counts do not match")
    n = len(bound_results)
    b, eb = zip(*bound_results, strict=True)
    u, eu = zip(*unbound_results, strict=True)
    dg = [a - c for a, c in zip(b, u, strict=True)]
    err = [math.hypot(a, c) if a is not None and c is not None and a >= 0 and c >= 0 else None
           for a, c in zip(eb, eu, strict=True)]
    bound = repeat_statistics(b, eb)
    unbound = repeat_statistics(u, eu)
    ddg = repeat_statistics(dg, err)
    stats = {}
    if n > 1:
        for key, row in (("bound", bound), ("unbound", unbound), ("ddG", ddg)):
            stats[key + "_mean"] = row["mean"]
            stats[key + "_stderr"] = row["sem"]
            stats[key + "_sd"] = row["sd"]
            stats[key + "_propagated"] = row["propagated"]
    return {
        "delta_g_bound": bound["mean"],
        "error_bound": bound["uncertainty"],
        "delta_g_unbound": unbound["mean"],
        "error_unbound": unbound["uncertainty"],
        "delta_g_error": ddg["uncertainty"],
        "repeat_results": [
            {"repeat": i + 1, "bound": b[i], "unbound": u[i], "ddG": dg[i]} for i in range(n)
        ] if n > 1 else [],
        "repeat_statistics": stats,
        "n_repeats": n,
        "delta_g_bound_values": list(b),
        "delta_g_unbound_values": list(u),
    }


class FEstimator:
    """Public raw-work interface for isothermal PyMBAR 4 calculations.

    Both estimators require an explicit energy_unit (kT, kJ/mol or kcal/mol)
    and temperatures (one K value or a uniform sequence). The returned free
    energy difference and its standard error are always in kcal/mol.
    """

    def __init__(self):
        self.delta_g = None
        self.error = None

    @staticmethod
    def _scales(data: Dict) -> Tuple[float, float]:
        temps = np.atleast_1d(np.asarray(data["temperatures"], dtype=float))
        if temps.ndim != 1 or not temps.size or not np.all(temps == temps[0]):
            raise ValueError("A single common simulation temperature is required")
        temperature = kelvin(temps[0])
        rt = kcal_scale("kT", temperature)
        return kcal_scale(data.get("energy_unit"), temperature) / rt, rt

    def _record(self, delta_f: float, error: float, rt: float) -> Tuple[float, float]:
        value, uncertainty = float(delta_f) * rt, float(error) * rt
        if not math.isfinite(value) or not math.isfinite(uncertainty) or uncertainty < 0:
            raise ValueError("Invalid PyMBAR free energy or uncertainty")
        self.delta_g, self.error = value, uncertainty
        return value, uncertainty

    def bar(self, data: Dict) -> Tuple[float, float]:
        """Use forward_work (A→B) and reverse_work (B→A) vectors."""
        from pymbar import bar

        scale, rt = self._scales(data)
        work = [np.asarray(data[key], dtype=float) * scale for key in ("forward_work", "reverse_work")]
        if any(w.ndim != 1 or not w.size or not np.isfinite(w).all() for w in work):
            raise ValueError("BAR requires finite nonempty forward and reverse work vectors")
        result = bar(*work)
        return self._record(result["Delta_f"], result["dDelta_f"], rt)

    def mbar(self, data: Dict) -> Tuple[float, float]:
        """Use a K-by-N energy_matrix and K integer samples counts in state order."""
        from pymbar import MBAR

        scale, rt = self._scales(data)
        matrix = np.asarray(data["energy_matrix"], dtype=float) * scale
        samples = np.asarray(data["samples"])
        if (
            samples.ndim != 1
            or samples.size < 2
            or samples.dtype.kind not in "iu"
            or np.any(samples < 0)
            or samples.sum() == 0
            or matrix.shape != (len(samples), samples.sum())
            or not np.isfinite(matrix).all()
        ):
            raise ValueError("Expected a finite K-by-N energy matrix and K sample counts totaling N")
        result = MBAR(matrix, samples).compute_free_energy_differences()
        return self._record(result["Delta_f"][0, -1], result["dDelta_f"][0, -1], rt)

    def compute_convergence(self, data: Dict) -> Dict:
        """Assess native time-convergence output, with optional independent network evidence.

        Half-to-full trajectory drift is distinct from cycle closure. A time
        series alone cannot establish a cycle-closure residual.
        """
        from .convergence import time_drift

        points = data.get("time_convergence", data)
        drifts = [time_drift(points.get(leg, [])) for leg in ("bound", "unbound")]
        network = data.get("fep_network") or {}
        return {
            "converged": all(drift is not None and drift <= 0.5 for drift in drifts)
            and network.get("network_converged", True) is True,
            "hysteresis": network.get("max_cycle_closure_abs_kcal_mol"),
            "time_convergence": points,
        }
